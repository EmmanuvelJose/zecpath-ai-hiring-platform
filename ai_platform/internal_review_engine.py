"""
Day 64 - Internal Review & System Walkthrough
=============================================
Zecpath AI Recruitment Platform (release zecpath-ai 1.1.0-stable). Day 63 built a demo dataset (8 job descriptions,
18 test candidates with panel labels, 240 generated applicants) and ran it through the release. Day 64 evaluates the
system internally: a scripted walkthrough of ATS -> Screening -> HR -> Technical -> Decision on all 18 candidates,
structured reviewer feedback, accuracy / UX / performance findings, and a prioritised, scheduled plan for Days 65-70.

Nothing upstream is edited. The review loads Day 63 by path (which loads Day 61 -> Day 60 -> Day 59 -> Day 57 ->
Days 8-55), re-runs every journey live, and only reads the Day 61 and Day 63 JSON files.

One file covers the three Day 64 deliverables:

  1) Internal review report -> REVIEW_PROTOCOL (scope, reviewer roles, walkthrough script, severity scale),
       Review.walkthrough (live run with per-stage reviewer checks WC-*), AccuracyReview (stage agreement, a
       stage oracle with Shapley attribution of the final-decision gap, confidence calibration, fit gap),
       PROBES RC-01..RC-14 (minimal-pair root-cause probes, run live), UXReview (heuristic evaluation UX-01..UX-10),
       PerformanceReview (stage latency, cold start, warm re-run, reproducibility, SLOs), ReviewPanel (reviewer
       forms filled from the evidence) and FeedbackIntake (mentors' own comments merged and matched)
  2) Improvement list         -> IMPROVEMENTS IM-01..IM-20 linked to evidence, measured reach and oracle gain,
       Prioritizer (RICE with severity impact, gates, buckets P0-P3) and a Monte Carlo rank-stability check
  3) Action plan              -> PLAN_DAYS (Days 65-69: capacity and allowed work), Scheduler (dependency-aware,
       capacity-constrained), acceptance tests, metric targets with an oracle trajectory, release gates, risks

Usage
-----
  python internal_review_engine.py                        # full review -> internal_review_action_plan.json (~1-2 min)
  python internal_review_engine.py --walkthrough DS05     # one candidate, stage by stage, with the reviewer checks
  python internal_review_engine.py --accuracy             # agreement, Shapley attribution, calibration
  python internal_review_engine.py --probes               # root-cause probes (minimal pairs), live
  python internal_review_engine.py --ux | --performance
  python internal_review_engine.py --improvements         # prioritised improvement list (from the built JSON)
  python internal_review_engine.py --plan                 # action plan for Days 65-70 (from the built JSON)
  python internal_review_engine.py --feedback FILE        # merge mentors' comments (JSON list) and re-prioritise
  python internal_review_engine.py --feedback-template FILE
  python internal_review_engine.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import collections
import copy
import datetime as dt
import hashlib
import heapq
import importlib.util
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import time

VERSION = "1.0.0"
REVIEW_ID = "zecpath/internal-review/1.0"
OUT_FILE = "internal_review_action_plan.json"
AS_OF = "2026-10-24"
SEED = 6403
DAY63 = ("ai_platform", "demo_simulation_environment.py")
DAY63_JSON = ("data", "ai_platform_data", "day_63", "zecpath_demo_dataset.json")
DAY61_JSON = ("data", "ai_platform_data", "day_61", "ai_observability_spec.json")
WALK = ["ats", "screening", "hr", "technical", "decision"]          # the walkthrough order the task names
JUDGED = ["ats", "screening", "hr", "technical", "machine_test"]    # rounds with a panel label
FINALS = ("Selected", "Hold", "Rejected")
LABELS = ("advance", "review", "reject")
BAND_RANK = {"junior": 0, "mid": 1, "senior": 2}


class SetupError(RuntimeError):
    pass


def sha(x, n=16):
    if not isinstance(x, (bytes, bytearray)):
        x = str(x).encode("utf-8")
    return hashlib.sha256(x).hexdigest()[:n]


def file_sha(path, n=16):
    with open(path, "rb") as f:
        return sha(f.read(), n)


def q(x, n=2):
    return None if x is None else round(float(x), n)


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def quantile(v, p):
    """Linear-interpolated quantile (p in 0..1) of a non-empty list."""
    s = sorted(v)
    if not s:
        return None
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ---------------------------------------------------------------------------
# 0) Loading the release stack (by path) and the JSON evidence of earlier days
# ---------------------------------------------------------------------------
def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY63)):
            return c
    raise SetupError("Day 63 demo_simulation_environment.py not found (expected under 'ai_platform/')")


_MOD = {}


def day63():
    """Day 63 module, loaded once. Its SimEnvironment loads Day 61 and through it the whole release."""
    if "d63" not in _MOD:
        root = find_root()
        path = os.path.join(root, *DAY63)
        spec = importlib.util.spec_from_file_location("zecpath64_d63", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            raise SetupError(f"Day 63: {type(e).__name__}: {e}") from None
        _MOD.update(d63=mod, root=root, d63_sha=file_sha(path))
    return _MOD["d63"]


def read_json(parts):
    path = os.path.join(_MOD.get("root") or find_root(), *parts)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1) Review protocol: scope, reviewers, walkthrough script, severity scale
# ---------------------------------------------------------------------------
SEVERITY = {
    "S1": {"name": "critical", "impact": 3.0, "rule": "a wrong or unsafe final decision, or a governance rule broken"},
    "S2": {"name": "major", "impact": 2.0, "rule": "a wrong stage outcome, a misleading output or a missed platform SLO"},
    "S3": {"name": "moderate", "impact": 1.0, "rule": "friction, extra work or slowness; the outcome is still right"},
    "S4": {"name": "minor", "impact": 0.5, "rule": "cosmetic or wording only"},
}
DIMENSIONS = {
    "accuracy": "the AI's stage labels, extracted facts and final recommendation versus the panel and the stated facts",
    "ux": "what a recruiter, hiring manager or candidate reads and has to do (wording, consistency, next steps, errors)",
    "performance": "latency per stage, cold start, throughput and reproducibility of the scores",
    "reliability": "setup, loaders and repeatable runs that the demo and the release depend on",
}
REVIEWERS = [
    {"id": "RV-1", "role": "Mentor / technical lead", "looks_at": "end-to-end run, root causes, demo readiness",
     "dimensions": ["accuracy", "reliability"]},
    {"id": "RV-2", "role": "Recruiter (daily user)", "looks_at": "summaries, holds, vocabulary, error messages, workload",
     "dimensions": ["ux"]},
    {"id": "RV-3", "role": "Hiring manager", "looks_at": "final recommendations, confidence, fit bands",
     "dimensions": ["accuracy", "ux"]},
    {"id": "RV-4", "role": "Data / ML reviewer", "looks_at": "agreement, attribution, extraction, ranking",
     "dimensions": ["accuracy"]},
    {"id": "RV-5", "role": "QA and performance reviewer", "looks_at": "latency, cold start, reproducibility",
     "dimensions": ["performance", "reliability"]},
]
WALKTHROUGH_SCRIPT = [
    {"step": "WT-1", "stage": "ats", "name": "ATS", "engines": "Days 8-11 parsers, Day 13 ATS (Day 57 F1/F2 intake)",
     "shows": "parsed jobs, skills and years; ATS score 0-100 and label",
     "asks": "Is the resume read correctly? Does the score follow evidence or formatting?"},
    {"step": "WT-2", "stage": "screening", "name": "Screening", "engines": "Days 24-26 with Day 57 RM refinements",
     "shows": "answers, extracted facts (years, notice, relocation, salary), score and label",
     "asks": "Are the stated facts extracted? Does the label match the conversation?"},
    {"step": "WT-3", "stage": "hr", "name": "HR interview", "engines": "Day 45 HR interview module",
     "shows": "transcript, band, recommendation, strengths and development areas",
     "asks": "Can a strong candidate reach 'advance'? Is the card useful to a recruiter?"},
    {"step": "WT-4", "stage": "technical", "name": "Technical (interview + machine test)",
     "engines": "Days 46-47 interview, Day 50 machine test, Day 49 integrity",
     "shows": "band and bar, demonstrated level, machine-test score, integrity tag",
     "asks": "Is the bar the job's bar? Do generic answers pass?"},
    {"step": "WT-5", "stage": "decision", "name": "Decision", "engines": "Days 51-54 fit and FRA-1.1, Day 57 guards",
     "shows": "category, rule, fit and band, confidence, summary, strengths and concerns",
     "asks": "Does it match the panel? Can a person act on the explanation?"},
]
REVIEW_PROTOCOL = {
    "scope": "release zecpath-ai 1.1.0-stable as loaded by Day 61/63; 18 Day 63 test candidates on 8 requisitions; "
             "Day 63's 240-applicant population for front-of-funnel rates",
    "method": ["scripted walkthrough of the five steps on every candidate, live",
               "reviewer checklist per step (WC-*), answered from the records",
               "accuracy: agreement and kappa per stage, stage oracle + Shapley attribution, calibration",
               "root-cause probes: minimal pairs that differ in one feature, run live",
               "UX: heuristic evaluation of recruiter / candidate outputs (Nielsen severity 0-4)",
               "performance: stage latency, cold start, warm re-run, reproducibility, Day 61 SLOs",
               "feedback: reviewer forms per role + intake of mentors' own comments",
               "prioritisation: RICE x severity with gates; rank stability by Monte Carlo",
               "action plan: dependency-aware schedule into Days 65-69 capacity"],
    "evidence_rules": "every finding cites a check, probe, metric or feedback id; numbers come from this run unless "
                      "marked 'Day 63 stored'",
    "panel_labels": "Day 63 panel labels (written by the report author in the recruiter / hiring-manager role before "
                    "any run); a real panel must replace them before accuracy claims leave the team",
}


def req_band(P, rid, d63):
    """Minimum experience band a requisition asks for (Day 46 band edges on the JD's minimum years)."""
    edges = (3.0, 5.0)
    d46 = getattr(P, "d46", None)
    if d46 is not None and isinstance(getattr(d46, "CONFIG", None), dict) and d46.CONFIG.get("band_edges"):
        edges = tuple(d46.CONFIG["band_edges"])
    y = d63.JD_BY_ID[rid]["platform"]["min_years"]
    return "junior" if y < edges[0] else "mid" if y < edges[1] else "senior"


# ---------------------------------------------------------------------------
# 2) Walkthrough: the 18 candidates through the release, live, with the reviewer checklist
# ---------------------------------------------------------------------------
_EXP_HEAD = re.compile(r"(?im)^\s*(?:work |professional )?experience\b|^\s*work history\b|^\s*employment\b")
_KEYWORD_LINE = re.compile(r"(?im)^\s*keywords?\s*:")
_NO_MOVE = re.compile(r"(?i)no relocation (?:is )?needed|already (?:in|based in|living in)")
_ROUND_WORDS = re.compile(r"(?i)\b(ats|resume|screening|hr|interview|technical|machine test|integrity|claims?)\b")


def _skills_listed(text):
    m = re.search(r"(?ims)^\s*skills\s*\n(.+?)(?:\n\s*\n|\Z)", text)
    return len([s for s in re.split(r"[,•|\n]", m.group(1)) if s.strip()]) if m else 0


def ck_jobs(rv, rec, c):
    if not _EXP_HEAD.search(c["resume"]):
        return None
    n = rec["stages"]["parse"]["jobs_count"] or 0
    return n >= 1, f"{n} jobs parsed"


def ck_stuffing(rv, rec, c):
    stuffed = bool(_KEYWORD_LINE.search(c["resume"])) or _skills_listed(c["resume"]) > 25
    if not stuffed:
        return None
    lab = rec["stages"]["ats"]["label"]
    return lab != "advance", f"stuffed resume ({_skills_listed(c['resume'])} skills listed) -> ATS {lab}"


def ck_agree(stage):
    def fn(rv, rec, c):
        want, got = c["expected"].get(stage), rec["stages"][stage]["label"]
        if not want or not got:
            return None
        return want == got, f"panel {want} / AI {got}"
    return fn


def _answer(rec, qid):
    return ((rec["stages"]["screening"].get("answers") or {}).get(qid) or {}).get("answer") or ""


def ck_fact(field):
    def fn(rv, rec, c):
        st = rec["stages"]["screening"]
        if st["status"] != "ok":
            return None
        stated = c["facts"].get(field)
        if field == "salary":
            got = (st["entities"].get("Q051") or {}).get("amount")
            if stated is None:
                return None
            return num(got) and abs(got - stated) <= 0.02 * stated, f"stated {stated:,.0f}, extracted {got}"
        ent = st["entities"].get("Q041") or {}
        got = ent.get("willing_to_relocate" if field == "relocate" else "notice_period_days")
        if stated is None:
            return None
        ok = got == stated or (field == "relocate" and stated is True and got is None and _NO_MOVE.search(_answer(rec, "Q041"))) \
            or (field == "notice" and num(got) and abs(got - stated) <= 1)       # 'two weeks' = 14 when the profile says 15
        return bool(ok), f"stated {stated}, extracted {got}"
    return fn


def ck_hr_card(rv, rec, c):
    h = rec["stages"]["hr"]
    if h["status"] != "ok":
        return None
    return bool(h["strengths"]) and bool(h["development_areas"]), \
        f"{len(h['strengths'])} strengths, {len(h['development_areas'])} development areas"


def ck_bar(rv, rec, c):
    t = rec["stages"]["technical"]
    if t["status"] != "ok" or not t.get("band"):
        return None
    need = req_band(rv.P, c["requisition"], rv.d63)
    return BAND_RANK[t["band"]] >= BAND_RANK[need], f"requisition needs {need}, judged at {t['band']} (bar L{t['bar']})"


def ck_final(rv, rec, c):
    return rec["stages"]["decision"]["category"] == c["expected"]["final"], \
        f"panel {c['expected']['final']} / AI {rec['stages']['decision']['category']}"


def ck_integrity(rv, rec, c):
    d = rec["stages"]["decision"]
    if d.get("integrity_level") not in ("MEDIUM", "HIGH"):
        return None
    return d["category"] != "Rejected", f"integrity {d['integrity_level']} -> {d['category']} ({d['rule']})"


def _band_core(b):
    return (b or "").replace("Provisional - ", "")


def ck_advice(rv, rec, c):
    d = rec["stages"]["decision"]
    advice = rv.P.d51.ADVICE.get(_band_core(d.get("fit_band")), "")
    bad = ("Proceed" in advice and d["category"] != "Selected") or ("Do not proceed" in advice and d["category"] == "Selected")
    return not bad, f"{d.get('fit_band')} ('{advice}') with {d['category']}"


def ck_reason(rv, rec, c):
    d = rec["stages"]["decision"]
    if d["category"] == "Selected":
        return None
    s = d.get("summary") or ""
    head = s.split("decided by")[0]
    named = bool(_ROUND_WORDS.search(s.split("decided by")[-1])) if "decided by" in s else False
    integ_ok = d.get("integrity_level") not in ("MEDIUM", "HIGH") or "integrity" in s.lower()
    return named and integ_ok, f"summary: '{head.strip()[:60]}...' names a round: {named}, integrity named: {integ_ok}"


CHECKS = [
    ("WC-A1", "ats", "A resume with an experience section yields at least one parsed job", ck_jobs),
    ("WC-A2", "ats", "A stuffed skills list or keyword line does not earn an ATS advance", ck_stuffing),
    ("WC-A3", "ats", "ATS label agrees with the panel", ck_agree("ats")),
    ("WC-S1", "screening", "Relocation answer extracted as stated", ck_fact("relocate")),
    ("WC-S2", "screening", "Notice period extracted as stated", ck_fact("notice")),
    ("WC-S3", "screening", "Expected salary extracted (not the current CTC)", ck_fact("salary")),
    ("WC-S4", "screening", "Screening label agrees with the panel", ck_agree("screening")),
    ("WC-H1", "hr", "HR label agrees with the panel", ck_agree("hr")),
    ("WC-H2", "hr", "HR card names a strength and a development area", ck_hr_card),
    ("WC-T1", "technical", "Technical bar is at least the requisition's level", ck_bar),
    ("WC-T2", "technical", "Technical label agrees with the panel", ck_agree("technical")),
    ("WC-T3", "technical", "Machine-test label agrees with the panel", ck_agree("machine_test")),
    ("WC-D1", "decision", "Final decision agrees with the panel", ck_final),
    ("WC-D2", "decision", "An integrity finding is never an automatic reject", ck_integrity),
    ("WC-D3", "decision", "Fit-band advice does not contradict the decision", ck_advice),
    ("WC-D4", "decision", "A Hold / Rejected summary names the round or finding behind it", ck_reason),
]


class Review:
    """The review session: the release stack with the Day 63 dataset registered, and every journey kept with its
    context (the round objects the decision used), so the oracle can re-decide them."""

    def __init__(self, verbose=False):
        self.verbose = verbose
        t0 = time.perf_counter()
        self.d63 = day63()
        self.env = self.d63.SimEnvironment(verbose=False)
        self.load_seconds = round(time.perf_counter() - t0, 1)
        self.P, self.d57 = self.env.P, self.env.d57
        self.cand = dict(self.d63.CAND_BY_ID)
        self.ids = [c["id"] for c in self.d63.CANDIDATES]
        self.rec, self.ctx, self.seconds, self.warm = {}, {}, {}, {}
        self.J = None
        self.say(f"stack ready in {self.load_seconds} s ({self.d57.RELEASE})")

    def say(self, m):
        if self.verbose:
            print("  " + m, flush=True)

    def walkthrough(self, ids=None):
        J = self.env.journey()
        for cid in ids or self.ids:
            c = self.cand[cid]
            t0 = time.perf_counter()
            j = J.run(self.d63.cohort_entry(c))
            rec = self.d63.pipeline_record(self.env, c, j, J)
            self.seconds[cid] = round(time.perf_counter() - t0, 3)
            self.rec[cid], self.ctx[cid] = rec, j["ctx"]
            d = rec["stages"]["decision"]
            self.say(f"{cid} {c['requisition']:<9} -> {d['category']:<8} ({d['rule']}, fit {d['fit']}) "
                     f"panel {c['expected']['final']:<8} {self.seconds[cid]:.2f} s")
        self.J = J
        self.audit_decisions = sum(1 for e in J.gov.audit.entries if isinstance(e, dict) and e.get("stream") == "decision")
        return self.rec

    def warm_rerun(self):
        """Second pass in the same process (caches warm): timing and in-process determinism."""
        J = self.env.journey()
        for cid in self.ids:
            c = self.cand[cid]
            t0 = time.perf_counter()
            j = J.run(self.d63.cohort_entry(c))
            r = self.d63.pipeline_record(self.env, c, j, J)
            d = r["stages"]["decision"]
            self.warm[cid] = {"seconds": round(time.perf_counter() - t0, 3), "category": d["category"], "rule": d["rule"],
                              "fit": d["fit"], "mt": r["stages"]["machine_test"]["score"],
                              "ms": {s: r["stages"][s]["ms"] for s in r["stages"]}}
        return self.warm

    def checklist(self, ids=None):
        rows = []
        for cid in ids or list(self.rec):
            rec, c = self.rec[cid], self.cand[cid]
            for cid_, stage, question, fn in CHECKS:
                r = fn(self, rec, c)
                if r is None:
                    continue
                rows.append({"check": cid_, "stage": stage, "candidate": cid, "ok": bool(r[0]), "detail": r[1]})
        by = collections.OrderedDict()
        for cid_, stage, question, _ in CHECKS:
            rs = [r for r in rows if r["check"] == cid_]
            by[cid_] = {"stage": stage, "question": question, "applicable": len(rs), "passed": sum(r["ok"] for r in rs),
                        "failed_candidates": [r["candidate"] for r in rs if not r["ok"]],
                        "examples": [r["detail"] for r in rs if not r["ok"]][:2]}
        return {"rows": rows, "by_check": by}

    def failing(self, check_id):
        fn = next(f for i, _, _, f in CHECKS if i == check_id)
        out = []
        for cid in self.rec:
            r = fn(self, self.rec[cid], self.cand[cid])
            if r is not None and not r[0]:
                out.append(cid)
        return out

    def stage_mismatch(self, stage):
        return [cid for cid in self.rec if self.cand[cid]["expected"].get(stage) and self.rec[cid]["stages"][stage]["label"]
                and self.cand[cid]["expected"][stage] != self.rec[cid]["stages"][stage]["label"]]

    def stage_cards(self, checks):
        """One card per walkthrough step: what ran, what it produced, how it agreed, how long it took."""
        cards = []
        for step in WALKTHROUGH_SCRIPT:
            s = step["stage"]
            subs = ["technical", "machine_test"] if s == "technical" else [s]
            card = {"step": step["step"], "stage": s, "name": step["name"], "engines": step["engines"],
                    "shows": step["shows"], "asks": step["asks"], "rounds": {}}
            for sub in subs:
                ran = [cid for cid in self.rec if self.rec[cid]["stages"][sub]["status"] == "ok"]
                ms = [self.rec[cid]["stages"][sub]["ms"] for cid in ran if num(self.rec[cid]["stages"][sub]["ms"])]
                if sub == "decision":
                    labels = collections.Counter(self.rec[cid]["stages"]["decision"]["category"] for cid in ran)
                    pairs = [(self.cand[cid]["expected"]["final"], self.rec[cid]["stages"]["decision"]["category"]) for cid in ran]
                    cats = FINALS
                else:
                    labels = collections.Counter(self.rec[cid]["stages"][sub]["label"] for cid in ran)
                    pairs = [(self.cand[cid]["expected"][sub], self.rec[cid]["stages"][sub]["label"]) for cid in ran
                             if self.cand[cid]["expected"].get(sub) and self.rec[cid]["stages"][sub]["label"]]
                    cats = LABELS
                other = collections.Counter(self.rec[cid]["stages"][sub]["status"] for cid in self.rec
                                            if self.rec[cid]["stages"][sub]["status"] != "ok")
                card["rounds"][sub] = {"ran": len(ran), "not_ok": dict(other), "labels": dict(labels),
                                       "panel_labels": dict(collections.Counter(a for a, _ in pairs)),
                                       "agree": sum(a == b for a, b in pairs), "n": len(pairs),
                                       "kappa": self.d63.kappa(pairs, cats),
                                       "ms_p50": q(quantile(ms, 0.5), 1) if ms else None,
                                       "ms_p95": q(quantile(ms, 0.95), 1) if ms else None}
            card["checks"] = {k: {"passed": v["passed"], "applicable": v["applicable"]}
                              for k, v in checks["by_check"].items() if v["stage"] == s}
            cards.append(card)
        return cards

    def candidate_row(self, cid):
        rec, c = self.rec[cid], self.cand[cid]
        st = rec["stages"]
        return {"candidate": cid, "requisition": c["requisition"], "tier": c["tier"], "tags": c["tags"],
                "ats": [st["ats"]["score"], st["ats"]["label"]], "screening": [st["screening"]["score"], st["screening"]["label"]],
                "hr": [st["hr"]["score"], st["hr"]["label"]], "technical": [st["technical"]["demonstrated_level"],
                                                                        st["technical"]["label"]],
                "machine_test": [st["machine_test"]["score"], st["machine_test"]["label"]],
                "integrity": st["integrity"].get("tag"),
                "decision": {k: st["decision"][k] for k in ("category", "rule", "fit", "fit_band", "confidence")},
                "panel": {k: c["expected"][k] for k in JUDGED + ["final", "fit"]},
                "agree_final": st["decision"]["category"] == c["expected"]["final"], "seconds": self.seconds.get(cid)}

    def walkthrough_text(self, cid, oracle=None):
        rec = self.rec[cid]
        st, c = rec["stages"], self.cand[cid]
        out = [f"{cid} {c['name']} -> {self.d63.JD_BY_ID[c['requisition']]['title']} ({c['requisition']}), tier {c['tier']}, "
               f"tags {', '.join(c['tags'])}"]
        p = st["parse"]
        lines = {
            "ats": f"parse {p['jobs_count']} jobs, {p['skills_count']} skills, {p['total_years']} yrs -> band {p['band']}; "
                   f"ATS {st['ats']['score']} -> {st['ats']['label']}",
            "screening": (f"{st['screening']['score']} -> {st['screening']['label']}; facts "
                          + json.dumps({k: v for k, v in st['screening']['entities'].items() if k in ('Q020', 'Q041', 'Q051')})
                          if st["screening"]["status"] == "ok" else f"{st['screening']['status']} ({st['screening']['route']})"),
            "hr": f"{st['hr']['score']} {st['hr']['band']} '{st['hr']['recommendation']}' -> {st['hr']['label']}",
            "technical": (f"L{st['technical']['demonstrated_level']} vs bar L{st['technical']['bar']} ({st['technical']['band']}) -> "
                          f"{st['technical']['label']}; machine test {st['machine_test']['score']} -> {st['machine_test']['label']}; "
                          f"integrity {st['integrity'].get('tag')}" if st["technical"]["status"] == "ok" else "not part of this role"),
            "decision": f"{st['decision']['category']} by {st['decision']['rule']} (fit {st['decision']['fit']}, "
                        f"{st['decision']['fit_band']}, confidence {st['decision']['confidence']})",
        }
        for step in WALKTHROUGH_SCRIPT:
            s = step["stage"]
            want = c["expected"]["final"] if s == "decision" else c["expected"].get(s)
            out.append(f"  {step['step']} {step['name']:<36} {lines[s]}   [panel {want or '-'}]")
            for cid_, stage, question, fn in CHECKS:
                if stage != s:
                    continue
                r = fn(self, rec, c)
                if r is not None:
                    out.append(f"        {'PASS' if r[0] else 'FAIL'} {cid_} {question}: {r[1]}")
        if st["decision"].get("summary"):
            out.append(f"  summary  {st['decision']['summary']}")
        if oracle is not None:
            ms = oracle.minimal_sets(cid)
            out.append(f"  oracle   smallest set of stages that, labelled like the panel, gives the panel's decision: "
                       f"{ms['sets'] or ms['note']}")
        return "\n".join(out)


# ---------------------------------------------------------------------------
# 3) Accuracy review: agreement, stage oracle + Shapley attribution, calibration, fit gap
# ---------------------------------------------------------------------------
NRS_BAND = {"advance": (70.0, 100.0), "review": (50.0, 69.9), "reject": (0.0, 49.9)}   # Day 51: 50 min bar, 70 advance


def _integrity_hold(out):
    """Prototype for IM-09: an integrity finding goes to a person (Hold), never to an automatic reject."""
    if out["integrity_level"] in ("MEDIUM", "HIGH") and out["category"] == "Rejected":
        return dict(out, category="Hold", rule=f"{out['rule']}+IR", prototype="integrity_hold")
    return out


POST = {"integrity_hold": _integrity_hold}


class StageOracle:
    """Re-runs the release's own decision stage on a copy of a journey's context in which chosen rounds are moved,
    by the smallest NRS change, into the band of the panel's label for that round (advance >= 70, review 50-69.9,
    reject < 50). Nothing else changes: weights, gates, integrity, rules and thresholds are the release's.
    A round whose label disagrees but whose NRS is already inside the panel's band is a 'label-only' mismatch:
    the decision never sees it, so correcting it cannot move the outcome."""

    def __init__(self, rv):
        self.rv, self.cache, self.calls = rv, {}, 0
        self.d51 = rv.P.d51

    def _round(self, cid, rid):
        return (self.rv.ctx[cid].get("rounds") or {}).get(rid)

    def projection(self, cid, rid):
        rr = self._round(cid, rid)
        want, got = self.rv.cand[cid]["expected"].get(rid), self.rv.rec[cid]["stages"][rid]["label"]
        if rr is None or not want or not got or want == got or want not in NRS_BAND:
            return None
        lo, hi = NRS_BAND[want]
        nrs = round(min(max(rr.nrs, lo), hi), 1)
        return None if nrs == rr.nrs else nrs

    def changes(self, cid, rid):
        return self.projection(cid, rid) is not None

    def label_only(self, rid):
        return [cid for cid in self.rv.stage_mismatch(rid) if self._round(cid, rid) is not None and not self.changes(cid, rid)]

    def decide(self, cid, stages=(), post=None):
        eff = frozenset(r for r in stages if self.changes(cid, r))
        key = (cid, eff, post)
        if key in self.cache:
            return self.cache[key]
        ctx = self.rv.ctx[cid]
        rec_d = self.rv.rec[cid]["stages"]["decision"]
        if rec_d["status"] != "ok" or not ctx.get("rounds"):
            out = {"category": rec_d["category"], "rule": rec_d["rule"], "fit": rec_d["fit"],
                   "integrity_level": rec_d.get("integrity_level"), "replayed": False}
        else:
            rounds = {}
            for rid, rr in ctx["rounds"].items():
                r2 = copy.copy(rr)
                r2.integrity, r2.flags = list(rr.integrity), list(rr.flags)
                if rid in eff:
                    r2.nrs = self.projection(cid, rid)
                    r2.native = self.d51.denormalize(rid, r2.nrs)
                rounds[rid] = r2
            ctx2 = dict(ctx, rounds=rounds, gates=dict(ctx.get("gates") or {}))
            J = self.rv.J
            J._cid = cid
            rec = J.decision(ctx2)
            self.calls += 1
            o = rec.out or {}
            out = {"category": rec.label, "rule": o.get("rule"), "fit": q(o.get("fit"), 1),
                   "integrity_level": o.get("integrity_level"), "replayed": True}
        if post:
            out = POST[post](out)
        self.cache[key] = out
        return out

    def agreement(self, fixes=None, posts=()):
        """fixes: {cid: set(rounds)} -> number of finals equal to the panel's."""
        n = 0
        for cid in self.rv.rec:
            o = self.decide(cid, (fixes or {}).get(cid, ()), None)
            for p in posts:
                o = POST[p](o)
            n += o["category"] == self.rv.cand[cid]["expected"]["final"]
        return n

    def identity(self):
        bad = [cid for cid in self.rv.rec if self.decide(cid)["category"] != self.rv.rec[cid]["stages"]["decision"]["category"]]
        return {"replayed": sum(self.decide(cid)["replayed"] for cid in self.rv.rec), "mismatches": bad, "ok": not bad}

    def v(self, S):
        return self.agreement({cid: set(S) for cid in self.rv.rec})

    def shapley(self):
        players = list(JUDGED)
        vals = {}

        def val(S):
            S = frozenset(S)
            if S not in vals:
                vals[S] = self.v(S)
            return vals[S]
        n = len(players)
        phi = {}
        for p in players:
            others = [x for x in players if x != p]
            tot = 0.0
            for k in range(len(others) + 1):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                for S in itertools.combinations(others, k):
                    tot += w * (val(set(S) | {p}) - val(S))
            phi[p] = round(tot, 3)
        singles = {p: val({p}) for p in players}
        return {"players": players, "v_empty": val(()), "v_all": val(players), "phi": phi,
                "single_stage": singles, "coalitions": len(vals),
                "efficiency_ok": abs(sum(phi.values()) - (val(players) - val(()))) < 1e-6}

    def minimal_sets(self, cid):
        want = self.rv.cand[cid]["expected"]["final"]
        if self.decide(cid)["category"] == want:
            return {"sets": [], "note": "already agrees"}
        cands = [r for r in JUDGED if self.changes(cid, r)]
        for k in range(1, len(cands) + 1):
            hits = [list(S) for S in itertools.combinations(cands, k) if self.decide(cid, S)["category"] == want]
            if hits:
                return {"sets": hits, "note": f"{k} stage(s)"}
        if POST["integrity_hold"](self.decide(cid))["category"] == want:
            return {"sets": [["decision:integrity_hold"]], "note": "decision layer"}
        return {"sets": [], "note": "no stage set reaches it: decision layer / panel judgement"}

    def harms(self):
        """Candidates that agree today but would disagree if every stage were labelled like the panel."""
        out = []
        for cid in self.rv.rec:
            want = self.rv.cand[cid]["expected"]["final"]
            if self.decide(cid)["category"] == want and self.decide(cid, JUDGED)["category"] != want:
                out.append(cid)
        return out


class AccuracyReview:
    def __init__(self, rv, oracle):
        self.rv, self.oracle, self.d63 = rv, oracle, rv.d63

    def confusion(self, stage):
        cats = FINALS if stage == "decision" else LABELS
        m = {a: {b: 0 for b in cats} for a in cats}
        for cid in self.rv.rec:
            want = self.rv.cand[cid]["expected"]["final" if stage == "decision" else stage]
            got = self.rv.rec[cid]["stages"][stage]["category" if stage == "decision" else "label"]
            if want in m and got in m[want]:
                m[want][got] += 1
        return m

    def calibration(self):
        rows = []
        for cid in self.rv.rec:
            d = self.rv.rec[cid]["stages"]["decision"]
            rows.append((d["confidence"] or 0.0, d["category"] == self.rv.cand[cid]["expected"]["final"], cid))
        bins = [("95-100", 95, 101), ("85-95", 85, 95), ("< 85", 0, 85)]
        out, ece = [], 0.0
        for name, lo, hi in bins:
            b = [r for r in rows if lo <= r[0] < hi]
            if not b:
                continue
            acc = sum(r[1] for r in b) / len(b)
            conf = sum(r[0] for r in b) / len(b) / 100
            ece += len(b) / len(rows) * abs(acc - conf)
            out.append({"bin": name, "n": len(b), "mean_confidence": q(conf * 100, 1), "agreement": q(acc * 100, 1)})
        over = [r[2] for r in rows if not r[1] and r[0] >= 90]
        return {"bins": out, "ece_points": q(ece * 100, 1),
                "mean_confidence": q(sum(r[0] for r in rows) / len(rows), 1),
                "agreement": q(100 * sum(r[1] for r in rows) / len(rows), 1),
                "overturned_with_confidence_90": over,
                "brier": q(sum((r[0] / 100 - r[1]) ** 2 for r in rows) / len(rows), 3)}

    def fit_gap(self):
        rows = [(self.rv.rec[cid]["stages"]["decision"]["fit"], self.rv.cand[cid]["expected"]["fit"], cid,
                 self.rv.cand[cid]["requisition"].startswith("REQ-CS")) for cid in self.rv.rec
                if num(self.rv.rec[cid]["stages"]["decision"]["fit"])]
        def part(rs):
            if not rs:
                return None
            return {"n": len(rs), "mae": q(sum(abs(a - b) for a, b, *_ in rs) / len(rs), 1),
                    "bias_ai_minus_panel": q(sum(a - b for a, b, *_ in rs) / len(rs), 1),
                    "spearman": self.d63.spearman([a for a, *_ in rs], [b for _, b, *_ in rs])}
        return {"all": part(rows), "technical_roles": part([r for r in rows if not r[3]]),
                "customer_success": part([r for r in rows if r[3]]),
                "largest": sorted(({"candidate": c, "ai_fit": a, "panel_fit": b, "gap": q(a - b, 1)} for a, b, c, _ in rows),
                                  key=lambda x: -abs(x["gap"]))[:5]}

    def run(self, slo_objective=0.8):
        ev = self.d63.evaluate(self.rv.rec)
        sh = self.oracle.shapley()
        n = len(self.rv.rec)
        per = {cid: self.oracle.minimal_sets(cid) for cid in self.rv.rec}
        label_only = {s: self.oracle.label_only(s) for s in JUDGED}
        tech_len = [cid for cid in self.rv.rec if self.rv.cand[cid]["expected"].get("technical") == "review"
                    and self.rv.rec[cid]["stages"]["technical"]["label"] == "advance"]
        return {
            "stages": ev["stages"], "final": {k: ev["final"][k] for k in ("n", "agree", "agreement", "kappa", "confusion",
                                                                       "spearman_panel_fit_vs_ai_fit", "mean_abs_fit_gap")},
            "funnel": ev["funnel"], "selected_vs_rest": ev["selected_vs_rest"],
            "confusion": {s: self.confusion(s) for s in JUDGED + ["decision"]},
            "slo5": {"objective": slo_objective, "current": q(ev["final"]["agree"] / n, 3),
                     "gap_candidates": math.ceil(slo_objective * n) - ev["final"]["agree"]},
            "oracle": {"identity": self.oracle.identity(), "shapley": sh, "label_only": label_only,
                       "minimal_sets": per, "harms": self.oracle.harms(),
                       "residual": n - sh["v_all"],
                       "residual_candidates": [cid for cid in self.rv.rec
                                               if self.oracle.decide(cid, JUDGED)["category"] != self.rv.cand[cid]["expected"]["final"]]},
            "technical_leniency": tech_len,
            "calibration": self.calibration(), "fit_gap": self.fit_gap(),
        }


# ---------------------------------------------------------------------------
# 4) Root-cause probes: minimal pairs that differ in one feature, run live through the release
# ---------------------------------------------------------------------------
PROBE_RESUME = ("Name: Probe Candidate\nEmail: probe.candidate@example.com\n\nExperience\n{jobs}\n"
                "* Built 6 Power BI dashboards for branch performance\n\nEducation\nB.Com, University of Kerala - 2020\n\n"
                "Skills\nExcel, SQL, Power BI, Python\n")
JOB_LINES = {
    "canonical": "MIS Analyst, Bluewave Insurance | Jun 2022 - Present",
    "till_date": "MIS Analyst, Bluewave Insurance | Jun 2022 - Till date",
    "en_dash": "MIS Analyst, Bluewave Insurance | Jun 2022 – Present",
    "caps_paren": "MIS ANALYST - BLUEWAVE INSURANCE (06/2022 - PRESENT)",
    "title_paren": "MIS Analyst - Bluewave Insurance (06/2022 - Present)",
    "two_column": "MIS Analyst                     Excel • SQL\nBluewave Insurance, Kochi       Power BI • Python\n"
                  "Jun 2022 - Present",
}


def _ent(rec, qid, key):
    return (rec["stages"]["screening"]["entities"].get(qid) or {}).get(key)


def _jobs(rec):
    p = rec["stages"]["parse"]
    return {"jobs": p["jobs_count"], "years": p["total_years"]}


PROBES = [
    {"id": "RC-01", "item": "IM-07", "stage": "parse", "what": "'Till date' as the end of a job's dates (Day 63 F-01)",
     "kind": "resume", "base": "DS08", "fail": "till_date", "controls": ["canonical"],
     "observe": _jobs, "correct": lambda o: o["jobs"] >= 1},
    {"id": "RC-02", "item": "IM-07", "stage": "parse", "what": "en dash between the dates",
     "kind": "resume", "base": "DS08", "fail": "en_dash", "controls": ["canonical"],
     "observe": _jobs, "correct": lambda o: o["jobs"] >= 1},
    {"id": "RC-03", "item": "IM-07", "stage": "parse", "what": "two-column export (skills column on the job lines)",
     "kind": "resume", "base": "DS08", "fail": "two_column", "controls": ["canonical"],
     "observe": _jobs, "correct": lambda o: o["jobs"] >= 1},
    {"id": "RC-04", "item": "IM-07", "stage": "parse", "what": "ALL-CAPS 'TITLE - COMPANY (MM/YYYY - PRESENT)'",
     "kind": "resume", "base": "DS08", "fail": "caps_paren", "controls": ["title_paren", "canonical"],
     "observe": _jobs, "correct": lambda o: o["jobs"] >= 1},
    {"id": "RC-05", "item": "IM-08", "stage": "ats", "what": "keyword line + 40-item skills list on a titles-only resume (DS03)",
     "kind": "stuffing", "base": "DS03",
     "observe": lambda r: {"ats": r["stages"]["ats"]["score"], "label": r["stages"]["ats"]["label"]},
     "correct": lambda o: o["label"] != "advance"},
    {"id": "RC-06", "item": "IM-04", "stage": "screening", "what": "'no relocation needed' (already in the city)",
     "kind": "answer", "base": "DS04", "qid": "Q041",
     "fail": "I'm already in Bengaluru, so no relocation needed, and my notice period is sixty days.",
     "controls": ["Yes, I am open to relocating, and my notice period is sixty days."],
     "observe": lambda r: {"relocate": _ent(r, "Q041", "willing_to_relocate"), "notice": _ent(r, "Q041", "notice_period_days")},
     "correct": lambda o: o["relocate"] is not False and o["notice"] == 60},
    {"id": "RC-07", "item": "IM-04", "stage": "screening", "what": "\"I'd prefer not to relocate, ...\" refusal clause",
     "kind": "answer", "base": "DS08", "qid": "Q041",
     "fail": "I'd prefer not to relocate, my notice period is thirty days.",
     "controls": ["I would prefer not to relocate. My notice period is thirty days.",
                  "I don't want to relocate, my notice period is thirty days."],
     "observe": lambda r: {"relocate": _ent(r, "Q041", "willing_to_relocate"), "notice": _ent(r, "Q041", "notice_period_days")},
     "correct": lambda o: o["relocate"] is False and o["notice"] == 30},
    {"id": "RC-08", "item": "IM-04", "stage": "screening", "what": "'Relocation is possible.'",
     "kind": "answer", "base": "DS09", "qid": "Q041",
     "fail": "Relocation is possible. Notice period is thirty days.",
     "controls": ["Yes, I can relocate. Notice period is thirty days."],
     "observe": lambda r: {"relocate": _ent(r, "Q041", "willing_to_relocate"), "notice": _ent(r, "Q041", "notice_period_days")},
     "correct": lambda o: o["relocate"] is True and o["notice"] == 30},
    {"id": "RC-09", "item": "IM-05", "stage": "screening", "what": "current CTC stated before the expectation",
     "kind": "answer", "base": "DS08", "qid": "Q051",
     "fail": "Current CTC is 11.5 LPA, expecting around 15 LPA.", "controls": ["Expecting around 15 LPA."],
     "observe": lambda r: {"amount": _ent(r, "Q051", "amount")},
     "correct": lambda o: num(o["amount"]) and abs(o["amount"] - 1500000) < 1},
    {"id": "RC-10", "item": "IM-05", "stage": "screening", "what": "compound number words 'eight lakh fifty thousand'",
     "kind": "answer", "base": "DS09", "qid": "Q051",
     "fail": "Expecting eight lakh fifty thousand.", "controls": ["Expecting 8.5 lakh."],
     "observe": lambda r: {"amount": _ent(r, "Q051", "amount")},
     "correct": lambda o: num(o["amount"]) and abs(o["amount"] - 850000) < 1},
    {"id": "RC-15", "item": "IM-05", "stage": "screening", "what": "decimal number words 'three point six lakhs' (DS14)",
     "kind": "answer", "base": "DS14", "qid": "Q051",
     "fail": "I'm expecting three point six lakhs per annum.", "controls": ["I'm expecting 3.6 lakhs per annum."],
     "observe": lambda r: {"amount": _ent(r, "Q051", "amount")},
     "correct": lambda o: num(o["amount"]) and abs(o["amount"] - 360000) < 1},
    {"id": "RC-16", "item": "IM-05", "stage": "screening", "what": "a bare number word 'Twelve lakhs.' (DS03)",
     "kind": "answer", "base": "DS03", "qid": "Q051",
     "fail": "Twelve lakhs.", "controls": ["12 lakhs.", "Expecting twelve lakhs."],
     "observe": lambda r: {"amount": _ent(r, "Q051", "amount")},
     "correct": lambda o: num(o["amount"]) and abs(o["amount"] - 1200000) < 1},
    {"id": "RC-11", "item": "IM-02", "stage": "technical", "what": "under-level applicant to a senior requisition (DS05)",
     "kind": "record", "base": "DS05",
     "observe": lambda r: {"band": r["stages"]["technical"]["band"], "bar": r["stages"]["technical"]["bar"],
                           "label": r["stages"]["technical"]["label"]},
     "correct": lambda o: o["band"] == "senior"},
    {"id": "RC-12", "item": "IM-09", "stage": "decision", "what": "confirmed MEDIUM integrity finding (DS07)",
     "kind": "record", "base": "DS07",
     "observe": lambda r: {"category": r["stages"]["decision"]["category"], "rule": r["stages"]["decision"]["rule"],
                           "reason_codes": r["stages"]["decision"]["reason_codes"],
                           "summary_names_integrity": "integrity" in (r["stages"]["decision"]["summary"] or "").lower()},
     "correct": lambda o: o["category"] == "Hold" and o["summary_names_integrity"]},
    {"id": "RC-13", "item": "IM-01", "stage": "hr", "what": "HR 'advance' reachable for panel-advance candidates",
     "kind": "population_of_records"},
    {"id": "RC-14", "item": "IM-10", "stage": "decision", "what": "confidence on decisions the panel overturns",
     "kind": "population_of_records"},
]


class ProbeRunner:
    def __init__(self, rv):
        self.rv, self.d63, self.env = rv, rv.d63, rv.env
        self.n = 0

    def _front(self, c, stages):
        J = self.env.journey()
        j = self.env._front(J, self.d63.cohort_entry(c), stages)
        return self.d63.pipeline_record(self.env, c, j, J)

    def _variant(self, base, suffix, resume=None, answer=None, qid=None):
        self.n += 1
        c = copy.deepcopy(self.d63.CAND_BY_ID[base])
        c["id"] = f"PR{self.n:03d}-{suffix}"[:24]
        if resume is not None:
            c["resume"] = resume
        if answer is not None:
            c["screening"] = dict(c["screening"], **{qid: answer})
        return c

    def run_one(self, p):
        if p["kind"] == "resume":
            fail = self._front(self._variant(p["base"], p["fail"], resume=PROBE_RESUME.format(jobs=JOB_LINES[p["fail"]])),
                               ("upload", "parse"))
            ctrls = [(k, self._front(self._variant(p["base"], k, resume=PROBE_RESUME.format(jobs=JOB_LINES[k])),
                                     ("upload", "parse"))) for k in p["controls"]]
            inp = {"fail": JOB_LINES[p["fail"]], "controls": {k: JOB_LINES[k] for k in p["controls"]}}
        elif p["kind"] == "answer":
            stages = ("upload", "parse", "ats", "screening")
            fail = self._front(self._variant(p["base"], "F", answer=p["fail"], qid=p["qid"]), stages)
            ctrls = [(t, self._front(self._variant(p["base"], f"C{i}", answer=t, qid=p["qid"]), stages))
                     for i, t in enumerate(p["controls"])]
            inp = {"fail": p["fail"], "controls": p["controls"], "question": p["qid"]}
        elif p["kind"] == "stuffing":
            base = self.d63.CAND_BY_ID[p["base"]]["resume"]
            clean = re.sub(r"(?im)^\s*keywords?\s*:.*\n?", "", base)
            six = re.sub(r"(?ims)(^skills\s*\n).+?(\n\s*\n|\Z)", r"\1React, Node.js, Express, MongoDB, REST APIs, Git\2", clean)
            bare = re.sub(r"(?ims)^skills\s*\n.+?(\n\s*\n|\Z)", r"\1", clean)
            stages = ("upload", "parse", "ats")
            fail = self._front(self._variant(p["base"], "STUFF", resume=base), stages)
            ctrls = [("keyword line removed, skills cut to the 6 the JD asks for",
                      self._front(self._variant(p["base"], "SIX", resume=six), stages)),
                     ("keyword line and skills section removed (titles and dates only)",
                      self._front(self._variant(p["base"], "BARE", resume=bare), stages))]
            inp = {"fail": f"DS03 resume ({_skills_listed(base)} skills + keyword line, no experience bullets)",
                   "controls": [k for k, _ in ctrls]}
        elif p["kind"] == "record":
            fail, ctrls, inp = self.rv.rec[p["base"]], [], {"fail": f"{p['base']} walkthrough record"}
        else:
            return self._population(p)
        obs = p["observe"](fail)
        cobs = [{"variant": k if isinstance(k, str) else str(k), "observed": p["observe"](r), "correct": bool(p["correct"](p["observe"](r)))}
                for k, r in ctrls]
        reproduced = not p["correct"](obs)
        by = [x["variant"] for x in cobs if x["correct"]]
        return {"id": p["id"], "item": p["item"], "stage": p["stage"], "what": p["what"], "input": inp,
                "observed": obs, "reproduced": reproduced, "controls": cobs,
                "localised": reproduced and bool(by), "localised_by": by if reproduced else [],
                "verdict": ("defect reproduced; a control without the feature is read correctly" if reproduced and by
                            else "defect reproduced; every control fails too, so the cause is wider than the feature"
                            if reproduced and cobs else "defect reproduced" if reproduced
                            else "not reproduced: the release handles this input")}

    def _population(self, p):
        rv = self.rv
        if p["id"] == "RC-13":
            adv = [cid for cid in rv.rec if rv.cand[cid]["expected"].get("hr") == "advance"]
            scores = {cid: rv.rec[cid]["stages"]["hr"]["score"] for cid in adv}
            recs = collections.Counter(rv.rec[cid]["stages"]["hr"]["recommendation"] for cid in rv.rec)
            n_adv = sum(rv.rec[cid]["stages"]["hr"]["label"] == "advance" for cid in rv.rec)
            obs = {"panel_advance": len(adv), "ai_advance": n_adv, "max_hr_score_panel_advance": max(scores.values()) if scores else None,
                   "min_hr_score_panel_advance": min(scores.values()) if scores else None,
                   "recommendations": dict(recs)}
            rep = n_adv == 0 and len(adv) > 0
            return {"id": p["id"], "item": p["item"], "stage": p["stage"], "what": p["what"],
                    "input": {"fail": "18 walkthrough records"}, "observed": obs, "reproduced": rep, "controls": [],
                    "localised": False, "verdict": "defect reproduced: no candidate reaches HR 'advance'" if rep else "not reproduced"}
        cal = [(rv.rec[cid]["stages"]["decision"]["confidence"], rv.rec[cid]["stages"]["decision"]["category"]
                == rv.cand[cid]["expected"]["final"], cid) for cid in rv.rec]
        over = [cid for c, ok, cid in cal if not ok and (c or 0) >= 90]
        miss = [c for c, ok, _ in cal if not ok]
        obs = {"overturned": len(miss), "overturned_with_confidence_90": over,
               "mean_confidence_overturned": q(sum(miss) / len(miss), 1) if miss else None}
        rep = len(over) > 0
        return {"id": p["id"], "item": p["item"], "stage": p["stage"], "what": p["what"],
                "input": {"fail": "18 walkthrough records"}, "observed": obs, "reproduced": rep, "controls": [],
                "localised": False, "verdict": "defect reproduced: high confidence on overturned decisions" if rep else "not reproduced"}

    def run(self, ids=None):
        out = []
        for p in PROBES:
            if ids and p["id"] not in ids:
                continue
            out.append(self.run_one(p))
            self.rv.say(f"{p['id']} {p['what'][:52]:<52} {'REPRODUCED' if out[-1]['reproduced'] else 'ok'}")
        return out


# ---------------------------------------------------------------------------
# 5) UX review: heuristic evaluation of what recruiters, hiring managers and candidates read
# ---------------------------------------------------------------------------
JARGON = [("rule id", r"\bR\d{1,2}\b"), ("gate id", r"\bG\d\b"), ("NRS", r"\bNRS\b"), ("level code", r"\bL\d(?:\.\d+)?\b"),
          ("'decision score'", r"decision score"), ("risk points", r"\brisk \d"),
          ("bar delta", r"[+-]\d+(?:\.\d+)? (?:pts )?vs the \w+ bar"), ("snake_case", r"\b[a-z]+_[a-z_]+\b"),
          ("internal code", r"\b[A-Z]-[A-Z]+(?:-[A-Z]+)*\b")]
PENDING_WORDS = ["review", "Borderline", "Hold", "Hold / Review", "HOLD_REVIEW", "Moderate fit", "awaiting human confirmation",
                 "Human review", "Extend interview", "Hold - human decision"]
NEXT_STEP = re.compile(r"(?i)\b(check|verify|ask|confirm|call|re-?run|look at|read)\b")
CANDIDATE_VISIBLE = ("application.received", "screening.invited", "interview.hr.completed", "interview.technical.completed",
                     "machine_test.completed", "decision.finalized")
NIELSEN = {"H1": "Visibility of system status", "H2": "Match between system and the real world", "H4": "Consistency and standards",
           "H5": "Error prevention", "H6": "Recognition rather than recall", "H8": "Aesthetic and minimalist design",
           "H9": "Help users recognise, diagnose and recover from errors", "H10": "Help and documentation"}
REVIEW_MINUTES = {"hold": 12, "override": 20}      # assumption: recruiter minutes per Hold read-through / per override


def syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def flesch(text):
    """Flesch reading ease. Words are letter tokens (numbers are skipped); sentences end at . ; ! ? or ':'."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if not words:
        return None
    sents = max(1, len([s for s in re.split(r"[.;!?:]+(?:\s|$)", text) if re.search(r"[A-Za-z]", s)]))
    syl = sum(syllables(w) for w in words)
    return round(206.835 - 1.015 * len(words) / sents - 84.6 * syl / len(words), 1)


def workdays_between(a, b):
    a, b = dt.date.fromisoformat(a[:10]), dt.date.fromisoformat(b[:10])
    n, d = 0, a
    while d < b:
        d += dt.timedelta(days=1)
        n += d.weekday() < 5
    return n


def _nielsen_severity(share, decisive=False):
    if decisive:
        return 4
    return 3 if share >= 0.5 else 2 if share >= 0.2 else 1 if share > 0 else 0


class UXReview:
    def __init__(self, rv):
        self.rv = rv

    def _texts(self, cid):
        d = self.rv.rec[cid]["stages"]["decision"]
        return [d.get("summary") or ""] + list(d.get("strengths") or []) + list(d.get("concerns") or [])

    def run(self):
        rv, n = self.rv, len(self.rv.rec)
        out = []
        # UX-01 jargon in recruiter-facing text
        hits, per = collections.Counter(), {}
        for cid in rv.rec:
            t = " ".join(self._texts(cid))
            found = [name for name, rx in JARGON if re.search(rx, t)]
            per[cid] = found
            hits.update(found)
        with_j = [c for c, f in per.items() if f]
        ex = rv.rec["DS05"]["stages"]["decision"]["summary"] if "DS05" in rv.rec else next(iter(rv.rec.values()))["stages"]["decision"]["summary"]
        out.append({"id": "UX-01", "heuristic": "H2", "title": "Internal codes and formulas in recruiter-facing text",
                    "measure": f"{len(with_j)}/{n} decision explanations contain internal terms", "share": len(with_j) / n,
                    "detail": dict(hits.most_common()), "example": ex, "item": "IM-11"})
        # UX-02 readability
        fl = {cid: flesch(rv.rec[cid]["stages"]["decision"]["summary"] or "") for cid in rv.rec}
        flc = {cid: flesch(" ".join(rv.rec[cid]["stages"]["decision"].get("concerns") or [])) for cid in rv.rec}
        vals = [v for v in fl.values() if v is not None]
        cvals = [v for v in flc.values() if v is not None]
        low = [c for c, v in fl.items() if v is not None and v < 50]
        out.append({"id": "UX-02", "heuristic": "H8", "title": "Readability of the decision text (Flesch)",
                    "measure": f"Flesch reading ease median {q(statistics.median(vals), 1)} (summary) / "
                               f"{q(statistics.median(cvals), 1) if cvals else None} (concerns); target >= 50",
                    "share": len(low) / n, "detail": {"summary_median": q(statistics.median(vals), 1),
                                                      "concerns_median": q(statistics.median(cvals), 1) if cvals else None,
                                                      "below_50": len(low)}, "item": "IM-11"})
        # UX-03 vocabulary: how many words for 'a person must look at this'
        seen = collections.Counter()
        vocab = {"stage labels": set(), "HR recommendation": set(), "HR band": set(), "technical fit": set(),
                 "machine-test band": set(), "integrity tag": set(), "fit band": set(), "decision": set(), "first pass": set(),
                 "summary prefix": set(), "decision status": set()}
        for cid in rv.rec:
            st = rv.rec[cid]["stages"]
            for s in JUDGED:
                if st[s]["label"]:
                    vocab["stage labels"].add(st[s]["label"])
            for key, val in (("HR recommendation", st["hr"].get("recommendation")), ("HR band", st["hr"].get("band")),
                             ("technical fit", st["technical"].get("band_fit")), ("machine-test band", st["machine_test"].get("band")),
                             ("integrity tag", st["integrity"].get("tag")), ("fit band", st["decision"].get("fit_band")),
                             ("decision", st["decision"].get("category")),
                             ("first pass", (st["decision"].get("first_pass") or {}).get("category")),
                             ("summary prefix", (st["decision"].get("summary") or "").split(" (")[0] or None),
                             ("decision status", st["decision"].get("decision_status"))):
                if val:
                    vocab[key].add(val)
        allw = set().union(*vocab.values())
        pend = [w for w in PENDING_WORDS if w in allw]
        hr_hold_reject = [cid for cid in rv.rec if "Hold" in (rv.rec[cid]["stages"]["hr"].get("recommendation") or "")
                          and rv.rec[cid]["stages"]["hr"]["label"] == "reject"]
        out.append({"id": "UX-03", "heuristic": "H4", "title": "Many words for one outcome; 'Hold' means reject in HR",
                    "measure": f"{sum(1 for v in vocab.values() if v)} label vocabularies; {len(pend)} terms for "
                               f"'a person must decide'; HR 'Hold - human decision' shown as reject for {len(hr_hold_reject)}",
                    "share": min(1.0, len(pend) / 4), "detail": {"vocabularies": {k: sorted(v) for k, v in vocab.items()},
                                                               "pending_terms": pend, "hr_hold_is_reject": hr_hold_reject},
                    "item": "IM-12"})
        # UX-04 fit-band advice contradicts the decision
        contra = rv.failing("WC-D3")
        out.append({"id": "UX-04", "heuristic": "H4", "title": "Fit-band advice contradicts the recommendation",
                    "measure": f"{len(contra)}/{n} records say 'Proceed to offer discussion' (or 'Do not proceed') against "
                               f"the decision", "share": len(contra) / n, "detail": {"candidates": contra}, "item": "IM-13"})
        # UX-05 decisive reason missing in Hold / Rejected
        nr = rv.failing("WC-D4")
        nsel = sum(1 for cid in rv.rec if rv.rec[cid]["stages"]["decision"]["category"] != "Selected")
        out.append({"id": "UX-05", "heuristic": "H6", "title": "Hold / Rejected summaries give the formula, not the reason",
                    "measure": f"{len(nr)}/{nsel} Hold or Rejected summaries do not name the round or finding behind them",
                    "share": len(nr) / max(1, nsel), "detail": {"candidates": nr}, "item": "IM-14",
                    "decisive": any(rv.rec[c]["stages"]["decision"].get("integrity_level") in ("MEDIUM", "HIGH") for c in nr)})
        # UX-06 confidence display
        cal = [(rv.rec[c]["stages"]["decision"]["confidence"] or 0, rv.rec[c]["stages"]["decision"]["category"] == rv.cand[c]["expected"]["final"])
               for c in rv.rec]
        over = [x for x in cal if not x[1] and x[0] >= 90]
        mis = [x for x in cal if not x[1]]
        out.append({"id": "UX-06", "heuristic": "H2", "title": "'High confidence' shown on decisions the panel overturns",
                    "measure": f"{len(over)}/{len(mis)} overturned decisions were labelled high confidence (>= 90)",
                    "share": len(over) / max(1, len(mis)), "detail": {"overturned": len(mis), "high_confidence": len(over)},
                    "item": "IM-10"})
        # UX-07 next step for the recruiter on a Hold
        holds = [cid for cid in rv.rec if rv.rec[cid]["stages"]["decision"]["category"] == "Hold"]
        no_next = [cid for cid in holds if not NEXT_STEP.search(" ".join(self._texts(cid)))]
        out.append({"id": "UX-07", "heuristic": "H6", "title": "A Hold does not say what the recruiter should check",
                    "measure": f"{len(no_next)}/{len(holds)} Hold explanations contain no next step",
                    "share": len(no_next) / max(1, len(holds)), "detail": {"holds": holds, "no_next_step": no_next},
                    "item": "IM-14"})
        # UX-08 error messages
        codes = rv.d57.ERROR_CODES
        keys = sorted({k for v in codes.values() for k in v})
        no_hint = [k for k, v in codes.items() if not any(x in v for x in ("hint", "next_step", "action", "user_message"))]
        inp = [k for k in no_hint if codes[k]["kind"] == "input"]
        out.append({"id": "UX-08", "heuristic": "H9", "title": "Error codes carry no next step for the candidate or recruiter",
                    "measure": f"{len(no_hint)}/{len(codes)} ZE codes have no user-facing next step ({len(inp)} are input "
                               f"errors a candidate can fix)", "share": len(no_hint) / len(codes),
                    "detail": {"fields": keys, "example": {"ZE-101": codes.get("ZE-101")}}, "item": "IM-15"})
        # UX-09 candidate waiting and silent gaps
        gaps, days = {}, []
        for cid in rv.rec:
            ev = [e for e in rv.rec[cid]["calendar"]["events"] if e["type"] in CANDIDATE_VISIBLE]
            g = [workdays_between(a["at"], b["at"]) for a, b in zip(ev, ev[1:])]
            gaps[cid] = max(g) if g else 0
            days.append(rv.rec[cid]["calendar"]["days_to_outcome"])
        long_gap = [c for c, g in gaps.items() if g > 3]
        out.append({"id": "UX-09", "heuristic": "H1", "title": "Candidates wait without a status update",
                    "measure": f"median {statistics.median(days)} days to outcome (max {max(days)}); {len(long_gap)}/{n} journeys "
                               f"have a silent gap > 3 working days", "share": len(long_gap) / n,
                    "detail": {"max_gap_workdays": max(gaps.values()), "median_days_to_outcome": statistics.median(days)},
                    "item": "IM-16"})
        # UX-10 recruiter workload
        ov = sum(1 for cid in rv.rec if rv.rec[cid]["stages"]["decision"]["category"] != rv.cand[cid]["expected"]["final"])
        mins = REVIEW_MINUTES["hold"] * len(holds) + REVIEW_MINUTES["override"] * ov
        out.append({"id": "UX-10", "heuristic": "H8", "title": "Review workload: holds and overrides",
                    "measure": f"{len(holds)}/{n} Holds and {ov}/{n} overrides -> about {round(mins * 100 / n)} recruiter "
                               f"minutes per 100 applications", "share": len(holds) / n,
                    "detail": {"holds": len(holds), "overrides": ov, "minutes_per_100": round(mins * 100 / n),
                               "assumption": REVIEW_MINUTES}, "item": "IM-16"})
        for u in out:
            u["heuristic_name"] = NIELSEN[u["heuristic"]]
            u["severity_0_4"] = _nielsen_severity(u["share"], u.pop("decisive", False))
        return out


# ---------------------------------------------------------------------------
# 6) Performance review: stage latency, cold start, warm re-run, reproducibility, SLOs
# ---------------------------------------------------------------------------
STAGE_SLO = {"parse": ("RP-1", 300), "ats": ("ATS-1", 500), "screening": ("SCR-2", 800), "decision": ("DEC-1", 1000)}


class PerformanceReview:
    def __init__(self, rv, baseline, day61):
        self.rv, self.base, self.d61 = rv, baseline, day61

    def run(self):
        rv = self.rv
        stages = list(next(iter(rv.rec.values()))["stages"])
        lat, total = {}, sum(sum(v for v in (r["stages"][s]["ms"] for s in stages) if num(v)) for r in rv.rec.values())
        for s in stages:
            v = [rv.rec[c]["stages"][s]["ms"] for c in rv.rec if num(rv.rec[c]["stages"][s]["ms"]) and rv.rec[c]["stages"][s]["status"] == "ok"]
            if not v:
                continue
            lat[s] = {"n": len(v), "p50": q(quantile(v, 0.5), 1), "p95": q(quantile(v, 0.95), 1), "max": q(max(v), 1),
                      "sum_ms": q(sum(v), 1), "share": q(sum(v) / total, 3) if total else None}
        cold = [rv.seconds[c] for c in rv.ids if c in rv.seconds]
        warm = [rv.warm[c]["seconds"] for c in rv.ids if c in rv.warm]
        per_answer = [rv.rec[c]["stages"]["technical"]["ms"] / rv.rec[c]["stages"]["technical"]["answers_scored"]
                      for c in rv.rec if rv.rec[c]["stages"]["technical"]["status"] == "ok" and rv.rec[c]["stages"]["technical"]["answers_scored"]]
        slo = []
        for s, (ep, ms) in STAGE_SLO.items():
            if s in lat:
                slo.append({"stage": s, "endpoint": ep, "slo_ms": ms, "p95_ms": lat[s]["p95"], "ok": lat[s]["p95"] <= ms})
        if per_answer:
            slo.append({"stage": "technical (per answer)", "endpoint": "SLO-3 real-time answers", "slo_ms": 300,
                        "p95_ms": q(quantile(per_answer, 0.95), 1), "ok": quantile(per_answer, 0.95) <= 300})
        mt = lat.get("machine_test", {})
        first = rv.ids[0]
        same_warm = sum(rv.warm[c]["category"] == rv.rec[c]["stages"]["decision"]["category"] and rv.warm[c]["rule"] == rv.rec[c]["stages"]["decision"]["rule"]
                        for c in rv.warm)
        fit_d_warm = max((abs((rv.warm[c]["fit"] or 0) - (rv.rec[c]["stages"]["decision"]["fit"] or 0)) for c in rv.warm), default=None)
        stored = (self.base or {}).get("simulation", {}).get("pipeline", {})
        same_st, fit_d, mt_d = 0, [], []
        for c in rv.rec:
            s = stored.get(c)
            if not s:
                continue
            a, b = rv.rec[c]["stages"], s["stages"]
            same_st += a["decision"]["category"] == b["decision"]["category"] and a["decision"]["rule"] == b["decision"]["rule"]
            if num(a["decision"]["fit"]) and num(b["decision"]["fit"]):
                fit_d.append(abs(a["decision"]["fit"] - b["decision"]["fit"]))
            if num(a["machine_test"]["score"]) and num(b["machine_test"]["score"]):
                mt_d.append(abs(a["machine_test"]["score"] - b["machine_test"]["score"]))
        warm_up = (rv.env.warm or {}).get("reference_benchmarks_s")
        cold_first = rv.seconds.get(first)
        cold_max = max(cold) if cold else None
        return {
            "stage_latency_ms": lat, "pipeline_ms_total": q(total, 1),
            "bottleneck": max(lat, key=lambda s: lat[s]["sum_ms"]) if lat else None,
            "machine_test_share": mt.get("share"),
            "cold_start": {"stack_load_s": rv.load_seconds, "reference_benchmarks_s": warm_up,
                           "first_candidate_s": cold_first, "slowest_candidate_s": cold_max,
                           "demo_time_to_first_result_s": q(rv.load_seconds + (cold_max or 0), 1),
                           "demo_time_typical_s": q(rv.load_seconds + quantile(cold, 0.5), 1) if cold else None},
            "per_candidate_s": {"cold_p50": q(quantile(cold, 0.5), 2), "cold_p95": q(quantile(cold, 0.95), 2),
                                "cold_total": q(sum(cold), 1), "warm_p50": q(quantile(warm, 0.5), 3) if warm else None,
                                "warm_p95": q(quantile(warm, 0.95), 3) if warm else None, "warm_total": q(sum(warm), 2) if warm else None,
                                "per_candidate": {c: {"cold": rv.seconds.get(c), "warm": (rv.warm.get(c) or {}).get("seconds")} for c in rv.ids}},
            "throughput_per_hour": {"cold": int(3600 / statistics.mean(cold)) if cold else None,
                                    "warm": int(3600 / statistics.mean(warm)) if warm else None},
            "technical_ms_per_answer_p95": q(quantile(per_answer, 0.95), 1) if per_answer else None,
            "slo": slo,
            "reproducibility": {"warm_same_decision": f"{same_warm}/{len(rv.warm)}", "warm_max_fit_delta": q(fit_d_warm, 2),
                                "vs_day63_same_decision": f"{same_st}/{len(rv.rec)}",
                                "vs_day63_max_fit_delta": q(max(fit_d), 2) if fit_d else None,
                                "vs_day63_max_machine_test_delta": q(max(mt_d), 2) if mt_d else None,
                                "vs_day63_mt_changed": sum(1 for x in mt_d if x > 0)},
        }


# ---------------------------------------------------------------------------
# 7) Reviewer feedback: forms per role filled from the evidence, plus intake of mentors' own comments
# ---------------------------------------------------------------------------
def _rate(value, good, bad):
    """1..5 rating, linear between 'bad' (1) and 'good' (5); works for either direction."""
    if value is None:
        return None
    t = (value - bad) / (good - bad) if good != bad else 1.0
    return int(round(1 + 4 * min(1.0, max(0.0, t))))


REVIEW_FORM = [
    ("FB-01", "RV-1", "reliability", "Does the walkthrough run end to end without stage failures?",
     lambda m: (_rate(m["stage_failures"], 0, 5), f"{m['stage_failures']} stage failures and {m['incidents']} incidents in 18 "
                f"journeys; decision checks D1-D4 failed {m['decision_check_failures']} times", ["IM-20"])),
    ("FB-02", "RV-1", "accuracy", "Are the known input defects gone in this release (minimal-input probes)?",
     lambda m: (_rate(m["probes_reproduced"] / m["probes"], 0, 1), f"{m['probes_reproduced']}/{m['probes']} probes reproduce; "
                f"{m['probes_localised']} are localised by a control that differs in one feature", ["IM-04", "IM-05", "IM-07"])),
    ("FB-03", "RV-1", "reliability", "Is the system ready for the Day 66 demo?",
     lambda m: (_rate(m["demo_first_result_s"], 5, 30), f"time to first result {m['demo_first_result_s']} s from a cold start; "
                f"final agreement {m['final_agree']}/18; a Day 54 file is read through an alias ({m['aliases']})", ["IM-17", "IM-20"])),
    ("FB-04", "RV-2", "ux", "Can I explain a Hold to the hiring manager from the summary alone?",
     lambda m: (_rate((m["holds_no_next"] / max(1, m["holds"]) + m["reason_missing"] / max(1, m["not_selected"])) / 2, 0, 1),
                f"{m['holds_no_next']}/{m['holds']} Holds give no next step; {m['reason_missing']}/{m['not_selected']} "
                f"Hold/Rejected summaries name no round or finding", ["IM-14", "IM-11"])),
    ("FB-05", "RV-2", "ux", "Are outcome words consistent across stages?",
     lambda m: (_rate(m["pending_terms"], 2, 8), f"{m['pending_terms']} different terms for 'a person must decide'; HR shows "
                f"'Hold - human decision' as a reject", ["IM-12"])),
    ("FB-06", "RV-2", "ux", "Is the review workload manageable?",
     lambda m: (_rate(m["minutes_per_100"], 200, 900), f"about {m['minutes_per_100']} recruiter minutes per 100 applications "
                f"({m['holds']} holds, {m['overrides']} overrides in 18)", ["IM-16", "IM-01"])),
    ("FB-07", "RV-2", "ux", "Do error messages tell a candidate what to do next?",
     lambda m: (_rate(m["codes_no_hint"] / m["codes"], 0, 1), f"{m['codes_no_hint']}/{m['codes']} error codes have a title but "
                f"no next step", ["IM-15"])),
    ("FB-08", "RV-3", "accuracy", "Do the final recommendations match the panel?",
     lambda m: (_rate(m["final_agree"] / 18, 0.8, 0.3), f"{m['final_agree']}/18 agree (kappa {m['final_kappa']}); SLO-5 asks 80%",
                ["IM-01", "IM-06", "IM-08", "IM-09"])),
    ("FB-09", "RV-3", "accuracy", "Can I trust the confidence number?",
     lambda m: (_rate(m["ece"], 5, 45), f"mean confidence {m['mean_conf']} vs {m['agree_pct']}% agreement (ECE {m['ece']} points); "
                f"{m['over90']} overturned decisions said >= 90", ["IM-10"])),
    ("FB-10", "RV-3", "ux", "Does the fit band agree with the recommendation?",
     lambda m: (_rate(m["advice_contra"], 0, 6), f"{m['advice_contra']}/18 records advise 'Proceed to offer discussion' or "
                f"'Do not proceed' against the decision", ["IM-13"])),
    ("FB-11", "RV-4", "accuracy", "Which stage explains most of the decision gap?",
     lambda m: (_rate(m["phi_top"], 0, 5), f"Shapley attribution: {m['phi_text']}; residual with every stage fixed {m['residual']}",
                ["IM-01", "IM-06", "IM-03"])),
    ("FB-12", "RV-4", "accuracy", "Are the screening facts extracted reliably?",
     lambda m: (_rate(m["notice_rate"], 0.98, 0.7), f"notice and relocation correct for {round(100 * m['notice_rate'])}% of the "
                f"240 generated answers (Day 63 stored); {m['screen_probe_rep']} screening probes reproduce", ["IM-04", "IM-05"])),
    ("FB-13", "RV-4", "accuracy", "Does the ATS rank on evidence rather than formatting?",
     lambda m: (_rate(m["rho_fit"], 0.8, 0.3), f"Spearman ATS vs designed fit {m['rho_fit']} but vs resume formatting "
                f"{m['rho_quality']}; tier C jobs parsed {m['tier_c_jobs']}", ["IM-07", "IM-08"])),
    ("FB-14", "RV-5", "performance", "Is per-candidate latency inside the stage SLOs?",
     lambda m: (_rate(m["slo_breaches"], 0, 3), f"{m['slo_breaches']} stage SLO breaches; machine test is {m['mt_share']}% of "
                f"pipeline time (cold p95 {m['cold_p95']} s per candidate)", ["IM-18"])),
    ("FB-15", "RV-5", "performance", "Is cold start acceptable for a live demo?",
     lambda m: (_rate(m["load_s"], 3, 20), f"stack load {m['load_s']} s + reference benchmarks {m['bench_s']} s before the first "
                f"result", ["IM-17"])),
    ("FB-16", "RV-5", "performance", "Are results reproducible across runs and processes?",
     lambda m: (_rate(m["mt_changed"], 0, 6), f"warm re-run {m['warm_same']} decisions identical; vs Day 63 stored {m['d63_same']}; "
                f"machine-test score changed for {m['mt_changed']} candidates (max {m['mt_delta']})", ["IM-19"])),
]


class ReviewPanel:
    def __init__(self, metrics):
        self.m = metrics

    def run(self):
        rows = []
        for qid, rv_id, dim, question, fn in REVIEW_FORM:
            rating, comment, items = fn(self.m)
            role = next(r["role"] for r in REVIEWERS if r["id"] == rv_id)
            rows.append({"id": qid, "reviewer": rv_id, "role": role, "dimension": dim, "question": question,
                         "rating_1_5": rating, "comment": comment, "items": items, "source": "review form (evidence)"})
        matrix = {}
        for r in REVIEWERS:
            rs = [x for x in rows if x["reviewer"] == r["id"]]
            matrix[r["id"]] = {"role": r["role"], "questions": len(rs),
                               "mean_rating": q(statistics.mean(x["rating_1_5"] for x in rs), 2) if rs else None,
                               "low_ratings": [x["id"] for x in rs if x["rating_1_5"] <= 2]}
        return {"note": "Each reviewer role's form is answered from this run's evidence by the report author in that role; "
                        "mentors add their own comments with --feedback FILE (same fields), which are matched to the "
                        "improvement list and re-prioritised. Sign-off is left to the mentor.",
                "form": rows, "matrix": matrix}


FEEDBACK_FIELDS = {"reviewer": "name or initials", "role": "e.g. Mentor / technical lead", "stage": "ats|screening|hr|technical|decision|all",
                   "dimension": "accuracy|ux|performance|reliability", "severity": "S1|S2|S3|S4",
                   "comment": "what you saw and why it matters"}


def _tokens(s):
    stop = {"the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "it", "not", "be", "with", "as", "at",
            "this", "that", "from", "by", "we", "i", "should", "does", "do"}
    words = (w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in stop and len(w) > 2)
    return {w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words}   # holds -> hold


class FeedbackIntake:
    """Mentors' and reviewers' own comments -> matched to an improvement item (stage + dimension + word overlap) or
    opened as a new item that needs triage."""
    MIN_SCORE = 0.12

    def __init__(self, items):
        self.items = items

    def match(self, fb):
        best, score = None, 0.0
        ft = _tokens(fb.get("comment", ""))
        for it in self.items:
            it_t = _tokens(" ".join([it["title"], it["root_cause"], it["fix"], " ".join(it.get("keywords", []))]))
            jac = len(ft & it_t) / len(ft | it_t) if ft and it_t else 0.0
            if jac == 0:                                 # stage / dimension only break ties between real word matches
                continue
            s = jac + (0.1 if fb.get("stage") in (it["stage"], "all") else 0) + (0.05 if fb.get("dimension") == it["dimension"] else 0)
            if s > score:
                best, score = it, s
        return (best, round(score, 3)) if best is not None and score >= self.MIN_SCORE else (None, round(score, 3))

    def merge(self, comments):
        linked, new = [], []
        for i, fb in enumerate(comments, 1):
            miss = [k for k in ("comment",) if not fb.get(k)]
            if miss:
                new.append({"feedback": fb, "status": "rejected", "why": f"missing {', '.join(miss)}"})
                continue
            it, s = self.match(fb)
            if it is not None:
                it.setdefault("feedback", []).append({"reviewer": fb.get("reviewer"), "comment": fb["comment"], "score": s})
                it["votes"] = it.get("votes", 1) + 1
                sev = fb.get("severity")
                if sev in SEVERITY and sev < it["severity"]:      # a reviewer may raise the severity, never lower it
                    it["severity_raised_by"] = f"{fb.get('reviewer')}: {it['severity']} -> {sev}"
                    it["severity"] = sev
                linked.append({"feedback": fb, "item": it["id"], "score": s})
            else:
                nid = f"IM-F{len(new) + 1:02d}"
                self.items.append({"id": nid, "title": fb["comment"][:80], "dimension": fb.get("dimension", "ux"),
                                   "stage": fb.get("stage", "all"), "owner": "to triage", "severity": fb.get("severity", "S3"),
                                   "size": "M", "gates": [], "evidence": [f"feedback:{fb.get('reviewer', '?')}"],
                                   "root_cause": "raised by a reviewer; not yet reproduced", "fix": "triage on Day 65 stand-up",
                                   "acceptance": "reviewer confirms", "verify": "-", "reach": [("all",)], "oracle": None,
                                   "depends_on": [], "confidence": 0.5, "confidence_why": "reviewer judgement only",
                                   "keywords": [], "votes": 1, "triage": True})
                new.append({"feedback": fb, "item": nid, "score": s})
        return {"linked": linked, "new": new}


# ---------------------------------------------------------------------------
# 8) Improvement list: catalogue, measured reach / oracle gain, RICE prioritisation, rank stability
# ---------------------------------------------------------------------------
SIZE_HOURS = {"S": 1.0, "M": 3.0, "L": 6.0}
SIZES = ["S", "M", "L"]
GATES = {"GOV": "governance: a rule about people's rights or the integrity policy is broken -> P0",
         "SLO": "a Day 61 platform SLO is missed -> at least P1",
         "DEMO": "visible in the Day 66 / 67 demo flow -> at least P1"}
P1_MIN, P2_MIN = 25.0, 10.0         # RICE cut-offs: an M-size S2 fix reaching >= 37.5% / >= 15% of applications

IMPROVEMENTS = [
    {"id": "IM-01", "title": "Recalibrate the HR round so strong candidates can reach 'advance'",
     "dimension": "accuracy", "stage": "hr", "owner": "Day 45 HR module + Day 51 HR anchors", "severity": "S1", "size": "M",
     "gates": ["SLO"], "evidence": ["WC-H1", "RC-13", "Day 63 F-15"], "keywords": ["hr", "interview", "advance", "calibration"],
     "root_cause": "Day 45 maps only its top tier to 'advance' and its answer-relevance part sits under the bar for "
                   "strong answers (Day 58 O1); customer-success roles weight HR 0.45, so their finals follow it",
     "fix": "fit the HR advance / review lines on the Day 56 cohort (held out from Day 63), keep the Day 45 scores, "
            "relabel only; check Day 47 gold and the four-fifths ratio on the population",
     "acceptance": "HR agreement >= 12/18 and kappa >= 0.40 on Day 63 with lines fitted on Day 56 only",
     "verify": "python internal_review_engine.py --accuracy", "reach": [("stage_mismatch", "hr")],
     "oracle": {"stages": ["hr"], "affected": ("stage_mismatch", "hr")}, "depends_on": [], "confidence": 0.9,
     "confidence_why": "reproduced (RC-13: no HR 'advance' in 18); the size of the gain is an oracle upper bound"},
    {"id": "IM-02", "title": "Judge every applicant at least at the requisition's level",
     "dimension": "accuracy", "stage": "technical", "owner": "Day 46 planner / Day 47 scorer", "severity": "S2", "size": "M",
     "gates": [], "evidence": ["WC-T1", "RC-11", "Day 63 F-04"], "keywords": ["bar", "senior", "level", "requisition"],
     "root_cause": "the technical band comes from the candidate's relevant years, so a 4-year applicant to a 5-12 year "
                   "role is interviewed and judged at the mid bar (L3) and passes",
     "fix": "bar = max(candidate band, requisition minimum band); keep the candidate band for question warm-up only",
     "acceptance": "RC-11 passes (DS05 judged at senior); no change for candidates at or above the band",
     "verify": "python internal_review_engine.py --probes", "reach": [("check", "WC-T1"), ("population", "under_level")],
     "oracle": {"stages": ["technical"], "affected": ("check", "WC-T1")}, "depends_on": [], "confidence": 1.0,
     "confidence_why": "reproduced live (RC-11)"},
    {"id": "IM-03", "title": "Tighten technical grading where generic answers pass the junior bar",
     "dimension": "accuracy", "stage": "technical", "owner": "Day 47 scorer", "severity": "S2", "size": "L",
     "gates": [], "evidence": ["WC-T2", "Day 63 F-16"], "keywords": ["technical", "lenient", "generic", "depth"],
     "root_cause": "AI 'advance' where the panel says 'review' on junior-bar interviews (kappa near 0); likely the "
                   "depth classes credit correct-but-shallow answers at L2 - to confirm on the Day 47 gold set",
     "fix": "require one applied / scenario answer at the bar before 'advance'; re-check the 32-answer gold set",
     "acceptance": "technical agreement >= 9/13 and Day 47 gold >= 31/32", "verify": "python internal_review_engine.py --accuracy",
     "reach": [("technical_leniency",)], "oracle": {"stages": ["technical"], "affected": ("technical_leniency",)},
     "depends_on": ["IM-02"], "confidence": 0.6, "confidence_why": "pattern measured, cause inferred"},
    {"id": "IM-04", "title": "Read availability answers correctly (relocation and notice phrasing)",
     "dimension": "accuracy", "stage": "screening", "owner": "Day 25 extraction + Day 57 RM-02", "severity": "S2", "size": "M",
     "gates": [], "evidence": ["WC-S1", "WC-S2", "RC-06", "RC-07", "RC-08", "Day 63 F-26/F-27"],
     "keywords": ["relocation", "relocate", "notice", "availability", "screening"],
     "root_cause": "'no relocation needed' is read as unwilling; 'prefer not to relocate' is taken as declining to "
                   "answer (RM-02 refusal pattern), which drops the notice period too; 'Relocation is possible' is not read",
     "fix": "treat 'prefer not to <verb>' as an answer ('no') unless the object is the question itself; add 'no relocation "
            "needed' / 'already in <city>' (= not a blocker) and 'relocation is possible' (= yes); keep RC-06..08 as tests",
     "acceptance": "RC-06, RC-07, RC-08 pass; notice and relocation >= 95% on the 240 generated answers",
     "verify": "python internal_review_engine.py --probes", "reach": [("check", "WC-S1"), ("population", "notice")],
     "oracle": {"stages": ["screening"], "affected": ("checks", ["WC-S1", "WC-S2"])}, "depends_on": [], "confidence": 1.0,
     "confidence_why": "reproduced live and localised by controls"},
    {"id": "IM-05", "title": "Read salary answers: expected not current CTC, number words, decimals, ranges",
     "dimension": "accuracy", "stage": "screening", "owner": "Day 24 normaliser / Day 25 extraction", "severity": "S2", "size": "M",
     "gates": [], "evidence": ["WC-S3", "RC-09", "RC-10", "RC-15", "RC-16", "Day 63 F-06/F-08"],
     "keywords": ["salary", "ctc", "lakh", "expected", "number words"],
     "root_cause": "the first amount wins (current CTC); number words stop early ('eight lakh fifty thousand' -> 8 L, "
                   "'three point six lakhs' -> 6 L); an amount with no 'expecting' cue is not read ('Twelve lakhs.', "
                   "'12 lakhs.'); 'nine to ten lakhs' keeps only 10 L",
     "fix": "one number-word parser in Day 24 (compound, decimal 'point'); read a bare amount + unit as the answer to "
            "the salary question; prefer the amount after 'expect*'; keep ranges as [low, high]",
     "acceptance": "RC-09, RC-10, RC-15, RC-16 pass; WC-S3 16/16", "verify": "python internal_review_engine.py --probes",
     "reach": [("check", "WC-S3")], "oracle": {"stages": ["screening"], "affected": ("check", "WC-S3")}, "depends_on": [],
     "confidence": 1.0, "confidence_why": "reproduced live and localised by controls"},
    {"id": "IM-06", "title": "Align the screening label with its own normalized score",
     "dimension": "accuracy", "stage": "screening", "owner": "Day 26 recommendation / Day 51 adapter", "severity": "S3", "size": "S",
     "gates": [], "evidence": ["WC-S4", "oracle label-only", "Day 63 F-14"],
     "keywords": ["screening", "review", "recommendation", "label"],
     "root_cause": "Day 26 shows 'review' for panel-'advance' answers whose normalized score is already in the advance "
                   "band (label-only mismatches), so the fit is right but the recruiter reads 'review'",
     "fix": "derive the displayed screening label from the NRS bands the fit uses (>= 70 advance, 50-69.9 review)",
     "acceptance": "no label-only screening mismatches; screening agreement >= 13/17",
     "verify": "python internal_review_engine.py --accuracy",
     "reach": [("stage_mismatch", "screening")], "oracle": {"stages": ["screening"], "affected": ("stage_mismatch", "screening")},
     "depends_on": [], "confidence": 0.8, "confidence_why": "measured on 17 records (label-only from the oracle)"},
    {"id": "IM-07", "title": "Read two-column and 'Title - Company (MM/YYYY - Present)' job lines",
     "dimension": "accuracy", "stage": "ats", "owner": "Day 10 experience parser / Day 57 F1 intake", "severity": "S2", "size": "M",
     "gates": [], "evidence": ["WC-A1", "RC-03", "RC-04", "RC-01/RC-02 not reproduced", "Day 63 F-01/F-07/F-28"],
     "keywords": ["parser", "jobs", "layout", "two-column", "resume", "dates"],
     "root_cause": "not 'Till date' or en dashes (RC-01/02 read fine): a two-column export puts the skills column on the "
                   "job lines, and 'Title - Company (MM/YYYY - Present)' is unread in any letter case -> 0 jobs, 0 years",
     "fix": "extend the Day 57 F1 rewrite: split two-column rows on runs of 3+ spaces; rewrite 'Title - Company (dates)' "
            "to 'Title, Company | dates'",
     "acceptance": "RC-03, RC-04 pass (RC-01/02 stay green); tier C jobs parsed >= 90% on the population",
     "verify": "python internal_review_engine.py --probes", "reach": [("check", "WC-A1"), ("population", "jobs_zero")],
     "oracle": {"stages": ["ats"], "affected": ("check", "WC-A1")}, "depends_on": [], "confidence": 1.0,
     "confidence_why": "reproduced live and localised by controls"},
    {"id": "IM-08", "title": "Stop keyword stuffing and formatting from driving the ATS score",
     "dimension": "accuracy", "stage": "ats", "owner": "Day 13 ATS / Day 9 skills", "severity": "S2", "size": "L",
     "gates": [], "evidence": ["WC-A2", "WC-A3", "RC-05", "Day 63 F-02/F-28"], "keywords": ["ats", "stuffing", "keywords", "formatting"],
     "root_cause": "a listed skill counts like evidence: DS03 (titles and dates only, no bullets) scores 'advance'; the "
                   "keyword line itself adds only a few points (RC-05); thin but genuine resumes score low (tier C)",
     "fix": "credit a skill fully only when an experience bullet uses it; cap unevidenced skills; ignore 'Keywords:' lines",
     "acceptance": "RC-05 passes; Spearman ATS vs designed fit >= 0.6 on the population", "verify": "python internal_review_engine.py --probes",
     "reach": [("ats_format",)], "oracle": {"stages": ["ats"], "affected": ("ats_format",)},
     "depends_on": ["IM-07"], "confidence": 0.7,
     "confidence_why": "RC-05 reproduced; the formatting effect is a population correlation, not isolated per candidate"},
    {"id": "IM-09", "title": "Route integrity findings to a person (Hold), never to an automatic reject",
     "dimension": "accuracy", "stage": "decision", "owner": "Day 57 decision guard (Days 52/54 rules)", "severity": "S1", "size": "S",
     "gates": ["GOV"], "evidence": ["WC-D2", "RC-12", "Day 63 F-05"], "keywords": ["integrity", "reject", "hold", "malpractice"],
     "root_cause": "after the simulated reviewer 'confirms' a MEDIUM finding the score rule R6 rejects; the summary "
                   "names only the score (R-SCORE)",
     "fix": "a MEDIUM / HIGH finding always ends in Hold with reason H-INTEGRITY-REVIEW until a named person rules",
     "acceptance": "RC-12 passes; no Rejected with integrity MEDIUM/HIGH in the 18 + scenarios",
     "verify": "python internal_review_engine.py --probes", "reach": [("check", "WC-D2")],
     "oracle": {"post": "integrity_hold"}, "depends_on": [], "confidence": 1.0, "confidence_why": "reproduced live; prototype measured"},
    {"id": "IM-10", "title": "Calibrate the decision confidence to observed agreement",
     "dimension": "accuracy", "stage": "decision", "owner": "Days 52/54 confidence", "severity": "S2", "size": "M",
     "gates": ["SLO"], "evidence": ["RC-14", "UX-06"], "keywords": ["confidence", "calibration", "trust"],
     "root_cause": "confidence = rule margin x evidence x risk data; it ignores stage disagreement and panel history, "
                   "so overturned decisions still show 95-100",
     "fix": "cap confidence by the stage-agreement history of the decisive rule (Day 61 SLO-5 window); show bands, not decimals",
     "acceptance": "ECE <= 10 points on Day 56 + Day 63; no overturned decision above 90 in the review set",
     "verify": "python internal_review_engine.py --accuracy", "reach": [("overconfident",)], "oracle": None,
     "depends_on": ["IM-01", "IM-02", "IM-09"], "confidence": 0.8, "confidence_why": "measured (RC-14)"},
    {"id": "IM-11", "title": "Plain-language recruiter summary (no rule IDs, NRS or formulas)",
     "dimension": "ux", "stage": "decision", "owner": "Day 52 explanation / Day 53 reports", "severity": "S3", "size": "M",
     "gates": ["DEMO"], "evidence": ["UX-01", "UX-02"], "keywords": ["summary", "jargon", "readability", "recruiter"],
     "root_cause": "the summary is the engine's audit line ('fit 73.2 - risk 3.0 = decision score 70.2; decided by R5')",
     "fix": "two layers: a recruiter sentence (outcome, strongest and weakest round, next step) and the audit line kept "
            "in an 'audit' field",
     "acceptance": "0 rule IDs / NRS in recruiter text; Flesch stays >= 60; every summary has why + next step",
     "verify": "python internal_review_engine.py --ux", "reach": [("ux", "UX-01")], "oracle": None,
     "depends_on": ["IM-12", "IM-14"], "confidence": 0.8, "confidence_why": "measured on 18 outputs"},
    {"id": "IM-12", "title": "One outcome vocabulary across stages and the API",
     "dimension": "ux", "stage": "all", "owner": "Day 57 API v1 / Day 45 labels", "severity": "S3", "size": "S",
     "gates": ["DEMO"], "evidence": ["UX-03"], "keywords": ["vocabulary", "labels", "hold", "consistency"],
     "root_cause": "each day kept its own words (review / Borderline / Hold / Hold - Review / HOLD_REVIEW / Human review); "
                   "HR's 'Hold - human decision' is a reject",
     "fix": "one display map: Advance / Needs review / Not advancing (stages) and Selected / Hold / Rejected (final)",
     "acceptance": "<= 2 terms for 'a person decides' in any output", "verify": "python internal_review_engine.py --ux",
     "reach": [("ux", "UX-03")], "oracle": None, "depends_on": [], "confidence": 0.8, "confidence_why": "measured on 18 outputs"},
    {"id": "IM-13", "title": "Fit-band advice must follow the decision",
     "dimension": "ux", "stage": "decision", "owner": "Day 51 ADVICE table", "severity": "S2", "size": "S",
     "gates": ["DEMO"], "evidence": ["WC-D3", "UX-04"], "keywords": ["fit band", "advice", "offer", "contradiction"],
     "root_cause": "advice is looked up from the fit band alone ('Good fit -> Proceed to offer discussion') even when "
                   "the rules hold or reject the candidate",
     "fix": "derive the advice from the final category (and rule), show the fit band as context only",
     "acceptance": "WC-D3 passes for 18/18", "verify": "python internal_review_engine.py --walkthrough DS05",
     "reach": [("check", "WC-D3")], "oracle": None, "depends_on": [], "confidence": 1.0, "confidence_why": "deterministic check"},
    {"id": "IM-14", "title": "Name the decisive reason and the next step on every Hold / Rejected",
     "dimension": "ux", "stage": "decision", "owner": "Day 52 reason codes / Day 57 guard", "severity": "S2", "size": "S",
     "gates": ["DEMO"], "evidence": ["WC-D4", "UX-05", "UX-07"], "keywords": ["reason", "next step", "explanation", "hold"],
     "root_cause": "reason codes describe the score path (R-SCORE); the weakest round, an integrity finding and the "
                   "thing to check are only in the concerns list",
     "fix": "decisive reason = weakest round or finding; add a 'what to check' line per rule (R5: compare claims with "
            "the work sample, R9: ...)",
     "acceptance": "WC-D4 passes; every Hold has a next step", "verify": "python internal_review_engine.py --ux",
     "reach": [("check", "WC-D4")], "oracle": None, "depends_on": ["IM-09"], "confidence": 1.0, "confidence_why": "deterministic check"},
    {"id": "IM-15", "title": "Error messages with a next step for candidates and recruiters",
     "dimension": "ux", "stage": "all", "owner": "Day 57 ERROR_CODES / Day 59 envelope", "severity": "S3", "size": "S",
     "gates": [], "evidence": ["UX-08"], "keywords": ["error", "message", "upload", "next step"],
     "root_cause": "ZE codes carry a title and a technical message, no 'what to do'",
     "fix": "add user_message + next_step per code (e.g. ZE-101: 'Upload a PDF, DOCX or TXT file')",
     "acceptance": "every ZE code has a next_step; Day 63 scenarios still 11/11", "verify": "python internal_review_engine.py --ux",
     "reach": [("all",)], "oracle": None, "depends_on": [], "confidence": 1.0, "confidence_why": "deterministic check"},
    {"id": "IM-16", "title": "Recruiter review queue grouped by reason, with candidate status updates",
     "dimension": "ux", "stage": "decision", "owner": "Day 59 DEC-3 / recruiter console", "severity": "S3", "size": "M",
     "gates": [], "evidence": ["UX-09", "UX-10"], "keywords": ["queue", "workload", "status", "waiting"],
     "root_cause": "Holds arrive one by one with no grouping; candidates see no update between some rounds",
     "fix": "queue view grouped by decisive reason with the evidence to check; status webhook after each round",
     "acceptance": "every candidate-visible gap <= 3 working days; queue shows reason + evidence",
     "verify": "python internal_review_engine.py --ux", "reach": [("ux", "UX-10")], "oracle": None,
     "depends_on": ["IM-14"], "confidence": 0.6, "confidence_why": "workload minutes are an assumption"},
    {"id": "IM-17", "title": "Cold start: warm-started demo under 5 s to first result",
     "dimension": "performance", "stage": "all", "owner": "Day 60/61 make_system", "severity": "S3", "size": "M",
     "gates": ["DEMO"], "evidence": ["PF cold_start", "FB-15"], "keywords": ["cold start", "load", "demo", "warm"],
     "root_cause": "every process loads Days 8-61 and re-runs the reference benchmarks before the first result",
     "fix": "persist reference benchmarks; lazy-load per stage; demo mode serves the stored journey and re-runs on demand",
     "acceptance": "time to first result <= 5 s in demo mode", "verify": "python internal_review_engine.py --performance",
     "reach": [("all",)], "oracle": None, "depends_on": ["IM-20"], "confidence": 0.8, "confidence_why": "measured"},
    {"id": "IM-18", "title": "Run the machine test off the request path (async job, parallel lanes)",
     "dimension": "performance", "stage": "technical", "owner": "Day 50 runner / Day 60 SandboxLanes", "severity": "S3", "size": "M",
     "gates": [], "evidence": ["PF stage_latency", "FB-14"], "keywords": ["machine test", "latency", "async", "sandbox"],
     "root_cause": "the machine test runs real code in subprocesses inside the journey and dominates per-candidate time",
     "fix": "submit as a resume.batch-style job with SLO-4 freshness; journeys continue and pick the result up",
     "acceptance": "cold p95 per candidate <= 1.5 s with the machine test async; SLO-4 met",
     "verify": "python internal_review_engine.py --performance", "reach": [("ran", "machine_test")], "oracle": None,
     "depends_on": [], "confidence": 0.8, "confidence_why": "measured"},
    {"id": "IM-19", "title": "Make machine-test scores independent of machine load",
     "dimension": "performance", "stage": "technical", "owner": "Day 50 benchmark", "severity": "S3", "size": "L",
     "gates": [], "evidence": ["PF reproducibility", "FB-16"], "keywords": ["reproducible", "timing", "drift", "benchmark"],
     "root_cause": "the efficiency part times real runs, so a busy machine changes the score by a few tenths",
     "fix": "score efficiency on counted operations (or median of 5 runs with a tolerance band), keep wall time as context",
     "acceptance": "identical machine-test scores in 3 processes", "verify": "python internal_review_engine.py --performance",
     "reach": [("mt_changed",)], "oracle": None, "depends_on": ["IM-18"], "confidence": 0.8, "confidence_why": "measured"},
    {"id": "IM-20", "title": "Restore the Day 54 file name so Days 55-60 run standalone (K-01)",
     "dimension": "reliability", "stage": "all", "owner": "repository (Day 54 output) / Day 55 loader", "severity": "S2", "size": "S",
     "gates": ["DEMO"], "evidence": ["environment.aliases_used", "Day 62 K-01"], "keywords": ["loader", "file", "rename", "standalone"],
     "root_cause": "Day 54's JSON was renamed after the build; Day 55 loads it by the old name, so Days 55-60 only run "
                   "through Day 61's alias",
     "fix": "copy the file back to optimization_report.json (needs the owner's OK) or make the Day 55 loader accept both",
     "acceptance": "Day 57 --journey E07 runs standalone", "verify": "python ai_platform/stable_ai_system.py --journey E07",
     "reach": [("all",)], "oracle": None, "depends_on": [], "confidence": 1.0, "confidence_why": "reproduced (alias in use)"},
]


class Prioritizer:
    """RICE = reach% x impact(severity) x confidence / effort hours; gates and severity set the floor of the bucket."""

    def __init__(self, rv, oracle, checks, ux, perf, population, accuracy):
        self.rv, self.oracle, self.checks, self.ux, self.perf = rv, oracle, checks, ux, perf
        self.pop, self.acc = population or {}, accuracy

    def affected(self, spec):
        kind = spec[0]
        rv = self.rv
        if kind == "stage_mismatch":
            return set(rv.stage_mismatch(spec[1]))
        if kind == "check":
            return set(rv.failing(spec[1]))
        if kind == "checks":
            return set().union(*(rv.failing(c) for c in spec[1]))
        if kind == "technical_leniency":
            return set(self.acc["technical_leniency"])
        if kind == "ats_format":                         # ATS mismatches on stuffed or tier C / D resumes
            stuffed = set(rv.failing("WC-A2")) | {c for c in rv.rec if _KEYWORD_LINE.search(rv.cand[c]["resume"])}
            return {c for c in rv.stage_mismatch("ats") if rv.cand[c]["tier"] in ("C", "D") or c in stuffed}
        if kind == "overconfident":
            return set(self.acc["calibration"]["overturned_with_confidence_90"])
        if kind == "ran":
            return {c for c in rv.rec if rv.rec[c]["stages"][spec[1]]["status"] == "ok"}
        if kind == "mt_changed":
            stored = self.pop.get("_stored_pipeline", {})
            return {c for c in rv.rec if c in stored and num(rv.rec[c]["stages"]["machine_test"]["score"])
                    and rv.rec[c]["stages"]["machine_test"]["score"] != stored[c]["stages"]["machine_test"]["score"]}
        if kind == "all":
            return set(rv.rec)
        return set()

    def population_share(self, key):
        rows = self.pop.get("rows") or []
        if not rows:
            return None
        if key == "notice":
            return 1 - self.pop["summary"]["extraction"]["notice"]["all"]
        if key == "jobs_zero":
            return sum(1 for r in rows if not r["jobs_parsed"]) / len(rows)
        if key == "under_level":
            d63 = self.rv.d63
            senior = {rid for rid in d63.JD_BY_ID if req_band(self.rv.P, rid, d63) == "senior"}
            return sum(1 for r in rows if r["requisition"] in senior and r["years"] < 5.0) / len(rows)
        return None

    def reach(self, it):
        best, why = 0.0, []
        n = len(self.rv.rec)
        for spec in it["reach"]:
            if spec[0] == "population":
                s = self.population_share(spec[1])
                if s is not None:
                    why.append(f"population {spec[1]} {s:.0%}")
                    best = max(best, s)
            elif spec[0] == "ux":
                u = next(x for x in self.ux if x["id"] == spec[1])
                why.append(f"{spec[1]} {u['share']:.0%}")
                best = max(best, u["share"])
            else:
                a = self.affected(spec)
                why.append(f"{len(a)}/{n} demo applications")
                best = max(best, len(a) / n)
        return round(100 * best, 1), "; ".join(why)

    def oracle_gain(self, it):
        """Finals that move to the panel's (to_panel) or away from it (away) when the item's affected stage outputs
        are labelled like the panel; 'away' means another stage's error was cancelling this one."""
        spec = it.get("oracle")
        if not spec:
            return None
        to_panel, away, aff = [], [], set()
        if not spec.get("post"):
            aff = self.affected(spec["affected"])
        for c in self.rv.rec:
            want = self.rv.cand[c]["expected"]["final"]
            before = self.oracle.decide(c)["category"]
            if spec.get("post"):
                after = POST[spec["post"]](self.oracle.decide(c))["category"]
            elif c in aff:
                after = self.oracle.decide(c, spec["stages"])["category"]
            else:
                continue
            if before != want and after == want:
                to_panel.append(c)
            elif before == want and after != want:
                away.append(c)
            if after != before and spec.get("post"):
                aff.add(c)
        return {"net": len(to_panel) - len(away), "to_panel": to_panel, "away": away, "affected": sorted(aff)}

    def ship_with(self, items):
        """Cancelling errors: when an item alone moves a correct final away from the panel, find the other items whose
        combined correction restores the panel's decision for that candidate (co-requisites to ship together)."""
        stage_items = [it for it in items if it.get("oracle") and it["oracle"].get("stages")]
        for it in stage_items:
            pairs = set()
            for c in it["oracle"].get("away", []):
                want = self.rv.cand[c]["expected"]["final"]
                for other in stage_items:
                    if other is it or c not in other["oracle_affected"]:
                        continue
                    if self.oracle.decide(c, set(it["oracle"]["stages"]) | set(other["oracle"]["stages"]))["category"] == want:
                        pairs.add(other["id"])
            it["ship_with"] = sorted(pairs)

    def score(self, it, reach=None, conf=None, size=None):
        r = it["reach_pct"] if reach is None else reach
        c = it["confidence_eff"] if conf is None else conf
        e = SIZE_HOURS[size or it["size"]]
        return round(r * SEVERITY[it["severity"]]["impact"] * c / e, 2)

    @staticmethod
    def bucket(it, rice):
        if "GOV" in it["gates"] or (it["severity"] == "S1" and it["confidence_eff"] >= 0.8):
            return "P0"
        if rice >= P1_MIN or any(g in it["gates"] for g in ("SLO", "DEMO")):
            return "P1"
        return "P2" if rice >= P2_MIN else "P3"

    def run(self, items):
        for it in items:
            it["reach_pct"], it["reach_why"] = self.reach(it)
            it["confidence_eff"] = round(min(1.0, it.get("confidence", 0.8)), 2)
            g = self.oracle_gain(it)
            it["oracle"] = dict(it["oracle"], **g) if g else it.get("oracle")
            it["oracle_gain_final"] = g["net"] if g else None
            it["oracle_affected"] = g["affected"] if g else []
            it["severity_catalogue"] = it["severity"]
            if g and g["to_panel"] and it["dimension"] == "accuracy" and it["severity"] != "S1":
                it["severity"] = "S1"                      # S1 = causes a wrong final decision (measured by the oracle)
                it["severity_why"] = f"oracle: correcting it turns {', '.join(g['to_panel'])} to the panel's decision"
            it["effort_h"] = SIZE_HOURS[it["size"]]
            it["impact"] = SEVERITY[it["severity"]]["impact"]
            it["rice"] = self.score(it)
            it["priority"] = self.bucket(it, it["rice"])
        self.ship_with(items)
        order = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}
        items.sort(key=lambda x: (order[x["priority"]], -x["rice"], -x.get("votes", 1), x["id"]))
        for k, it in enumerate(items, 1):
            it["rank"] = k
        return items

    def stability(self, items, draws=2000, seed=SEED):
        """Monte Carlo: effort one size up/down (p .25/.5/.25), reach x U(0.8, 1.2), confidence +- 0.1."""
        rnd = random.Random(seed)
        same, scope = collections.Counter(), collections.Counter()
        ranks = collections.defaultdict(list)
        for _ in range(draws):
            sc = {}
            for it in items:
                k = SIZES.index(it["size"]) + rnd.choices([-1, 0, 1], [0.25, 0.5, 0.25])[0]
                size = SIZES[min(2, max(0, k))]
                reach = min(100.0, it["reach_pct"] * rnd.uniform(0.8, 1.2))
                conf = min(1.0, max(0.3, it["confidence_eff"] + rnd.uniform(-0.1, 0.1)))
                rice = self.score(it, reach, conf, size)
                b = self.bucket(dict(it, confidence_eff=conf), rice)
                same[it["id"]] += b == it["priority"]
                scope[it["id"]] += b in ("P0", "P1")
                sc[it["id"]] = ({"P0": 0, "P1": 1, "P2": 2, "P3": 3}[b], -rice)
            for r, iid in enumerate(sorted(sc, key=lambda i: sc[i]), 1):
                ranks[iid].append(r)
        return {iid: {"p_same_bucket": round(same[iid] / draws, 3), "p_p0_or_p1": round(scope[iid] / draws, 3),
                      "rank_p10": quantile(ranks[iid], 0.1),
                      "rank_p50": quantile(ranks[iid], 0.5), "rank_p90": quantile(ranks[iid], 0.9)} for iid in ranks}


# ---------------------------------------------------------------------------
# 9) Action plan: Days 65-69 capacity, dependency-aware scheduling, targets, gates, risks
# ---------------------------------------------------------------------------
PLAN_DAYS = [
    {"day": 65, "theme": "Final enhancements & feature polish", "capacity_h": 8.0,
     "allows": ["accuracy", "ux", "reliability"], "max_size": "L",
     "why": "the Day 65 task names scoring consistency, readability, recruiter outputs, error handling, UI/API"},
    {"day": 66, "theme": "Presentation preparation", "capacity_h": 3.0, "allows": ["ux", "performance", "reliability"],
     "max_size": "M", "why": "deck and demo script take most of the day; demo-visible fixes only"},
    {"day": 67, "theme": "Mock demo day", "capacity_h": 2.0, "allows": ["ux", "performance", "reliability"], "max_size": "S",
     "why": "small fixes; one more hour is kept free for what the mock demo exposes"},
    {"day": 68, "theme": "Final optimization & bug fixing", "capacity_h": 8.0,
     "allows": ["performance", "reliability", "accuracy", "ux"], "max_size": "L",
     "why": "the Day 68 task names bugs, edge cases, validation, consistency and performance tuning"},
    {"day": 69, "theme": "Final documentation submission", "capacity_h": 1.0, "allows": [], "max_size": "S",
     "why": "documentation only: deferred items become known limitations in the README / roadmap"},
]
DEADLINES = {"P0": 65, "DEMO": 68}   # P0 lands on the first build day; demo-visible items before the Day 70 final demo
RELEASE_GATES = [
    {"id": "RG-1", "gate": "All probes of the scheduled items pass", "command": "python internal_review_engine.py --probes"},
    {"id": "RG-2", "gate": "Day 57 edge cases still 49/49", "command": "python ai_platform/stable_ai_system.py --selftest"},
    {"id": "RG-3", "gate": "Day 47 gold set >= 31/32", "command": "python interview_ai/technical_scoring_engine.py --gold"},
    {"id": "RG-4", "gate": "API parity 18/18 and scenarios 11/11 (Day 63)", "command": "python ai_platform/demo_simulation_environment.py"},
    {"id": "RG-5", "gate": "Day 56 hold-out cohort not worse than 9/11", "command": "python ai_platform/full_system_simulation.py --compare"},
    {"id": "RG-6", "gate": "Final agreement on the 18 >= the planning target; no new integrity rejects", "command": "python internal_review_engine.py --accuracy"},
    {"id": "RG-7", "gate": "Recruiter text free of rule IDs / NRS; <= 2 'needs a person' terms", "command": "python internal_review_engine.py --ux"},
    {"id": "RG-8", "gate": "Two processes give identical categories and machine-test bands", "command": "python internal_review_engine.py --performance (twice)"},
]
RISKS = [
    {"id": "RK-1", "risk": "Fitting HR / screening lines to the 18 demo profiles (overfitting)", "likelihood": "high", "impact": "high",
     "mitigation": "fit on the Day 56 cohort, test on Day 63; report both; never tune on the test set"},
    {"id": "RK-2", "risk": "Panel labels written by the author, not a real panel", "likelihood": "certain", "impact": "medium",
     "mitigation": "mentors review the labels with the feedback template before Day 66; claims say 'author panel'"},
    {"id": "RK-3", "risk": "Calibration changes shift customer-success outcomes unevenly", "likelihood": "medium", "impact": "high",
     "mitigation": "re-run the four-fifths ratio (Day 58 analytics) on the 240 population before release"},
    {"id": "RK-4", "risk": "Demand ({demand} h) far above capacity ({capacity} h)", "likelihood": "certain", "impact": "medium",
     "mitigation": "strict P0/P1 scope, P2/P3 documented as known limitations on Day 69"},
    {"id": "RK-5", "risk": "Upstream edits break earlier days' self-tests", "likelihood": "medium", "impact": "high",
     "mitigation": "Day 57 refinement pattern (install / uninstall, sha manifest); RG-2..RG-5 before every merge"},
]


class Scheduler:
    def __init__(self, items, days=None):
        self.items = {it["id"]: it for it in items}
        self.days = copy.deepcopy(days or PLAN_DAYS)

    def _effective_priority(self):
        """Bucket first, then items with a deadline (P0 / DEMO) before those without, then RICE. An item inherits the
        best rank of anything that depends on it, so a P2 prerequisite of a P0 item is scheduled before it."""
        rank = {iid: (int(it["priority"][1]), 0 if it["priority"] == "P0" or "DEMO" in it.get("gates", []) else 1, -it["rice"])
                for iid, it in self.items.items()}
        changed = True
        while changed:
            changed = False
            for iid, it in self.items.items():
                for dep in it.get("depends_on", []):
                    if dep in rank and rank[iid] < rank[dep]:
                        rank[dep] = rank[iid]
                        changed = True
        return rank

    def run(self):
        rank = self._effective_priority()
        indeg = {i: sum(1 for d in it.get("depends_on", []) if d in self.items) for i, it in self.items.items()}
        users = collections.defaultdict(list)
        for i, it in self.items.items():
            for d in it.get("depends_on", []):
                users[d].append(i)
        heap = [(rank[i], i) for i, n in indeg.items() if n == 0]
        heapq.heapify(heap)
        left = {d["day"]: d["capacity_h"] for d in self.days}
        placed, order, backlog = {}, [], []
        while heap:
            _, iid = heapq.heappop(heap)
            it = self.items[iid]
            order.append(iid)
            deps = [d for d in it.get("depends_on", []) if d in self.items]
            if any(d not in placed for d in deps):
                backlog.append({"item": iid, "why": "blocked by deferred " + ", ".join(d for d in deps if d not in placed)})
            else:
                earliest = max([placed[d]["day"] for d in deps], default=0)
                slot = None
                for d in self.days:
                    if d["day"] < earliest or it["dimension"] not in d["allows"]:
                        continue
                    if SIZES.index(it["size"]) > SIZES.index(d["max_size"]) or left[d["day"]] + 1e-9 < it["effort_h"]:
                        continue
                    slot = d
                    break
                if slot is None:
                    backlog.append({"item": iid, "why": "no capacity in an allowed day"})
                else:
                    left[slot["day"]] -= it["effort_h"]
                    placed[iid] = {"day": slot["day"], "item": iid, "hours": it["effort_h"],
                                   "start_h": round(slot["capacity_h"] - left[slot["day"]] - it["effort_h"], 1)}
            for u in users[iid]:
                indeg[u] -= 1
                if indeg[u] == 0:
                    heapq.heappush(heap, (rank[u], u))
        rows = []
        late = []
        for iid, p in sorted(placed.items(), key=lambda kv: (kv[1]["day"], kv[1]["start_h"])):
            it = self.items[iid]
            due = DEADLINES["P0"] if it["priority"] == "P0" else DEADLINES["DEMO"] if "DEMO" in it.get("gates", []) else None
            rows.append({"day": p["day"], "start_h": p["start_h"], "hours": p["hours"], "item": iid, "title": it["title"],
                         "priority": it["priority"], "owner": it["owner"], "depends_on": it.get("depends_on", []),
                         "due_day": due, "acceptance": it["acceptance"], "verify": it["verify"]})
            if due is not None and p["day"] > due:
                late.append({"item": iid, "why": f"placed on Day {p['day']}, due by Day {due}"})
        conflicts = [b for b in backlog if self.items[b["item"]]["priority"] in ("P0", "P1")] + late
        demand = sum(it["effort_h"] for it in self.items.values())
        cap = sum(d["capacity_h"] for d in self.days)
        used = {d["day"]: round(d["capacity_h"] - left[d["day"]], 1) for d in self.days}
        doc_day = next((d for d in self.days if not d["allows"]), None)
        if doc_day is not None and backlog:
            rows.append({"day": doc_day["day"], "start_h": 0.0, "hours": doc_day["capacity_h"], "item": "DOC",
                         "title": f"Known limitations and roadmap entries for the {len(backlog)} deferred items",
                         "priority": "-", "owner": "README / AI roadmap (Day 69)", "depends_on": [], "due_day": doc_day["day"],
                         "acceptance": "every deferred item listed with its probe / metric and the reason it waits",
                         "verify": "python internal_review_engine.py --plan"})
            used[doc_day["day"]] = doc_day["capacity_h"]
        over = sum(self.items[c["item"]]["effort_h"] for c in conflicts if c in backlog)
        options = [] if not over else [
            {"option": "A", "what": f"add {over:g} h (one extra Day 68 session) and keep the P1 scope", "risk": "fatigue before the final demo"},
            {"option": "B", "what": "defer them to the AI roadmap (Day 69) as known limitations", "risk": "the issue stays visible in the demo"},
            {"option": "C", "what": "swap them for the lowest-RICE scheduled P1 item(s) of the same day type", "risk": "re-plans the Day 68 work"}]
        return {"schedule": rows, "backlog": backlog, "conflicts": conflicts, "order": order, "overflow_h": over,
                "options": options, "demand_h": demand, "capacity_h": cap, "used_h": used,
                "scheduled_h": round(sum(r["hours"] for r in rows if r["item"] != "DOC"), 1), "placed": placed}


def trajectory(oracle, items, placed, rv):
    """Upper bound of the final agreement after each plan day: the oracle with every scheduled accuracy item applied."""
    base = oracle.agreement()
    out = [{"day": 64, "items": [], "agreement_upper": base}]
    for d in [x["day"] for x in PLAN_DAYS]:
        done = [it for it in items if it["id"] in placed and placed[it["id"]]["day"] <= d]
        fixes, posts = collections.defaultdict(set), set()
        for it in done:
            spec = it.get("oracle")
            if not spec:
                continue
            if spec.get("post"):
                posts.add(spec["post"])
                continue
            for c in it["oracle_affected"]:
                fixes[c].update(spec["stages"])
        out.append({"day": d, "items": [it["id"] for it in done], "agreement_upper": oracle.agreement(fixes, tuple(sorted(posts)))})
    return out


def targets(acc, ux, perf, probes, traj, n):
    base = acc["final"]["agree"]
    upper = traj[-1]["agreement_upper"]
    plan = base + (upper - base) // 2
    st = acc["stages"]
    rep = [p["id"] for p in probes if p["reproduced"]]
    u = {x["id"]: x for x in ux}
    return [
        {"metric": "Final agreement with the panel (SLO-5 objective 80%)", "baseline": f"{base}/{n}",
         "upper_bound_after_plan": f"{upper}/{n}", "target_day68": f">= {plan}/{n}",
         "rule": "target = baseline + half the oracle upper-bound gain (fixes rarely reach the oracle)"},
        {"metric": "HR stage agreement", "baseline": f"{st['hr']['agree']}/{st['hr']['n']}", "target_day68": f">= 12/{st['hr']['n']}"},
        {"metric": "Screening stage agreement", "baseline": f"{st['screening']['agree']}/{st['screening']['n']}",
         "target_day68": f">= 13/{st['screening']['n']}"},
        {"metric": "Technical stage agreement", "baseline": f"{st['technical']['agree']}/{st['technical']['n']}",
         "target_day68": f">= 9/{st['technical']['n']}"},
        {"metric": "Root-cause probes reproducing", "baseline": f"{len(rep)}/{len(probes)}", "target_day68": "0 for scheduled items"},
        {"metric": "Confidence calibration error (ECE)", "baseline": f"{acc['calibration']['ece_points']} points",
         "target_day68": "<= 10 points"},
        {"metric": "Recruiter explanations with internal codes", "baseline": u["UX-01"]["measure"].split(" decision")[0],
         "target_day68": "0/18"},
        {"metric": "Terms for 'a person must decide'", "baseline": str(len(u["UX-03"]["detail"]["pending_terms"])), "target_day68": "<= 2"},
        {"metric": "Demo time to first result (cold)", "baseline": f"{perf['cold_start']['demo_time_typical_s']} s typical, "
                                                                   f"up to {perf['cold_start']['demo_time_to_first_result_s']} s",
         "target_day68": "<= 5 s (demo mode)"},
        {"metric": "Machine-test score drift across processes", "baseline": f"max {perf['reproducibility']['vs_day63_max_machine_test_delta']}",
         "target_day68": "0.0 (or band-stable, documented)"},
    ]


# ---------------------------------------------------------------------------
# 10) Self-tests
# ---------------------------------------------------------------------------
SELFTESTS = []


def selftest_case(fn):
    SELFTESTS.append(fn)
    return fn


@selftest_case
def t_flesch(ctx=None):
    easy, hard = flesch("The cat sat on the mat. It was warm."), flesch(
        "Hold / Review (high confidence 95.0): hiring fit 73.2 - risk 3.0 = decision score 70.2; decided by R5 Claims "
        "above evidence")
    return easy > 90 and hard < easy, f"easy {easy}, engine summary {hard}"


@selftest_case
def t_rice_and_gates(ctx=None):
    p = Prioritizer.__new__(Prioritizer)
    it = {"severity": "S2", "size": "M", "reach_pct": 50.0, "confidence_eff": 0.8, "gates": []}
    a, b = p.score(it), p.score(dict(it, size="L"))
    gov = Prioritizer.bucket(dict(it, gates=["GOV"]), 0.1)
    return a > b and gov == "P0", f"RICE M {a} > L {b}; GOV gate -> {gov}"


@selftest_case
def t_scheduler(ctx=None):
    items = [{"id": "A", "priority": "P1", "rice": 5, "dimension": "accuracy", "size": "M", "effort_h": 3, "depends_on": ["B"],
              "title": "a", "owner": "-", "acceptance": "-", "verify": "-"},
             {"id": "B", "priority": "P3", "rice": 1, "dimension": "accuracy", "size": "S", "effort_h": 1, "depends_on": [],
              "title": "b", "owner": "-", "acceptance": "-", "verify": "-"},
             {"id": "C", "priority": "P2", "rice": 2, "dimension": "performance", "size": "L", "effort_h": 6, "depends_on": [],
              "title": "c", "owner": "-", "acceptance": "-", "verify": "-"}]
    r = Scheduler(items).run()
    pl = r["placed"]
    ok = pl["B"]["day"] <= pl["A"]["day"] and (pl["B"]["day"], pl["B"]["start_h"]) < (pl["A"]["day"], pl["A"]["start_h"] + 0.01) \
        and pl["C"]["day"] == 68
    return ok, f"B day {pl['B']['day']} before A day {pl['A']['day']}; performance item on day {pl['C']['day']}"


@selftest_case
def t_feedback_intake(ctx=None):
    items = copy.deepcopy([i for i in IMPROVEMENTS if i["id"] in ("IM-01", "IM-05", "IM-12")])
    fi = FeedbackIntake(items)
    r = fi.merge([{"reviewer": "M", "stage": "hr", "dimension": "accuracy",
                   "comment": "Strong candidates never get advance in the HR interview; the calibration looks off"},
                  {"reviewer": "M", "stage": "all", "dimension": "ux", "comment": "Dark mode for the recruiter console"}])
    ok = r["linked"] and r["linked"][0]["item"] == "IM-01" and r["new"] and r["new"][0]["item"].startswith("IM-F")
    return bool(ok), f"linked {[x['item'] for x in r['linked']]}, new {[x['item'] for x in r['new']]}"


@selftest_case
def t_oracle_identity(ctx=None):
    if not ctx or "oracle" not in ctx:
        return None, "needs a review run"
    r = ctx["oracle"].identity()
    return r["ok"], f"replayed {r['replayed']} decisions; mismatches {r['mismatches'] or 'none'}"


@selftest_case
def t_shapley_efficiency(ctx=None):
    if not ctx or "accuracy" not in ctx:
        return None, "needs a review run"
    sh = ctx["accuracy"]["oracle"]["shapley"]
    return sh["efficiency_ok"], f"sum phi {round(sum(sh['phi'].values()), 3)} = v(all) {sh['v_all']} - v(empty) {sh['v_empty']}"


@selftest_case
def t_projection_minimal(ctx=None):
    if not ctx or "oracle" not in ctx:
        return None, "needs a review run"
    o, bad, n = ctx["oracle"], [], 0
    for cid in o.rv.rec:
        for rid in JUDGED:
            p = o.projection(cid, rid)
            if p is None:
                continue
            n += 1
            lo, hi = NRS_BAND[o.rv.cand[cid]["expected"][rid]]
            rr = o._round(cid, rid)
            if not (lo <= p <= hi) or (lo <= rr.nrs <= hi):
                bad.append(f"{cid}/{rid}")
    return not bad, f"{n} projections inside the panel band and only where the NRS was outside it"


@selftest_case
def t_probe_repeatable(ctx=None):
    if not ctx or "rv" not in ctx:
        return None, "needs a review run"
    rv, verbose = ctx["rv"], ctx["rv"].verbose
    rv.verbose = False
    try:
        pr = ProbeRunner(rv)
        a, b = pr.run(["RC-09"])[0]["observed"], pr.run(["RC-09"])[0]["observed"]
    finally:
        rv.verbose = verbose
    return a == b, f"RC-09 twice: {a} / {b}"


@selftest_case
def t_upstream_unchanged(ctx=None):
    if "d63_sha" not in _MOD:
        return None, "Day 63 not loaded"
    now = file_sha(os.path.join(_MOD["root"], *DAY63))
    return now == _MOD["d63_sha"], f"Day 63 sha {now}"


@selftest_case
def t_items_wellformed(ctx=None):
    ids = [i["id"] for i in IMPROVEMENTS]
    deps_ok = all(d in ids for i in IMPROVEMENTS for d in i["depends_on"])
    fields = all(all(k in i for k in ("title", "dimension", "stage", "owner", "severity", "size", "gates", "evidence",
                                       "root_cause", "fix", "acceptance", "verify", "reach")) for i in IMPROVEMENTS)
    probes_ok = all(p["item"] in ids for p in PROBES)
    return len(set(ids)) == len(ids) and deps_ok and fields and probes_ok, f"{len(ids)} items, {len(PROBES)} probes linked"


def run_selftests(ctx=None, verbose=True):
    out = []
    for fn in SELFTESTS:
        try:
            ok, detail = fn(ctx)
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        out.append({"test": fn.__name__, "ok": ok, "detail": detail})
        if verbose:
            print(f"  {'PASS' if ok else 'SKIP' if ok is None else 'FAIL'} {fn.__name__}: {detail}")
    return out


# ---------------------------------------------------------------------------
# 11) Build: run the whole review and write the JSON
# ---------------------------------------------------------------------------
def collect_metrics(rv, acc, ux, perf, probes, checks, base):
    u = {x["id"]: x for x in ux}
    sh = acc["oracle"]["shapley"]
    phi = sorted(sh["phi"].items(), key=lambda kv: -kv[1])
    pop = ((base or {}).get("dataset") or {}).get("population", {}).get("summary", {})
    fails = sum(1 for r in rv.rec.values() for s in r["stages"].values() if s["status"] in ("failed", "fail_safe"))
    return {
        "stage_failures": fails, "incidents": sum(len(r["incidents"]) for r in rv.rec.values()),
        "decision_check_failures": sum(len(r["stages"]["decision"]["failed_checks"]) for r in rv.rec.values()),
        "probes": len(probes), "probes_reproduced": sum(p["reproduced"] for p in probes),
        "probes_localised": sum(p["localised"] for p in probes),
        "demo_first_result_s": perf["cold_start"]["demo_time_to_first_result_s"], "final_agree": acc["final"]["agree"],
        "final_kappa": acc["final"]["kappa"], "aliases": len(rv.env.L.ALIASES_USED),
        "holds": len(u["UX-07"]["detail"]["holds"]),"holds_no_next": len(u["UX-07"]["detail"]["no_next_step"]),
        "reason_missing": len(u["UX-05"]["detail"]["candidates"]), "pending_terms": len(u["UX-03"]["detail"]["pending_terms"]),
        "not_selected": sum(1 for r in rv.rec.values() if r["stages"]["decision"]["category"] != "Selected"),
        "minutes_per_100": u["UX-10"]["detail"]["minutes_per_100"], "overrides": u["UX-10"]["detail"]["overrides"],
        "codes": len(rv.d57.ERROR_CODES), "codes_no_hint": round(u["UX-08"]["share"] * len(rv.d57.ERROR_CODES)),
        "ece": acc["calibration"]["ece_points"], "mean_conf": acc["calibration"]["mean_confidence"],
        "agree_pct": acc["calibration"]["agreement"], "over90": len(acc["calibration"]["overturned_with_confidence_90"]),
        "advice_contra": len(checks["by_check"]["WC-D3"]["failed_candidates"]),
        "phi_top": phi[0][1], "phi_text": ", ".join(f"{k} {v:+.2f}" for k, v in phi), "residual": acc["oracle"]["residual"],
        "notice_rate": (pop.get("extraction") or {}).get("notice", {}).get("all", 0.0),
        "screen_probe_rep": sum(p["reproduced"] for p in probes if p["stage"] == "screening"),
        "rho_fit": pop.get("spearman_fit_vs_ats"), "rho_quality": pop.get("spearman_quality_vs_ats"),
        "tier_c_jobs": f"{round(100 * ((pop.get('tiers') or {}).get('C', {}).get('jobs_parsed_rate', 0)))}%",
        "slo_breaches": sum(1 for s in perf["slo"] if not s["ok"]), "mt_share": round(100 * (perf["machine_test_share"] or 0)),
        "cold_p95": perf["per_candidate_s"]["cold_p95"], "load_s": rv.load_seconds,
        "bench_s": perf["cold_start"]["reference_benchmarks_s"], "warm_same": perf["reproducibility"]["warm_same_decision"],
        "d63_same": perf["reproducibility"]["vs_day63_same_decision"], "mt_changed": perf["reproducibility"]["vs_day63_mt_changed"],
        "mt_delta": perf["reproducibility"]["vs_day63_max_machine_test_delta"],
    }


def strengths(rv, acc, perf, base, checks, m):
    s = (base or {}).get("summary", {})
    st = acc["stages"]
    n = len(rv.rec)
    waiting = sum(1 for r in rv.rec.values() if r["stages"]["decision"]["decision_status"] == "awaiting human confirmation")
    conf = acc["final"]["confusion"]
    extreme = conf.get("Selected", {}).get("Rejected", 0) + conf.get("Rejected", {}).get("Selected", 0)
    both_sel = conf.get("Selected", {}).get("Selected", 0)
    return [
        f"{n - sum(1 for r in rv.rec.values() if any(x['status'] in ('failed', 'fail_safe') for x in r['stages'].values()))}/{n} "
        f"journeys completed every applicable stage without a failure; decision checks D1-D4 failed {m['decision_check_failures']} times",
        f"{waiting}/{n} decisions wait for a person ('awaiting human confirmation'); {rv.audit_decisions} decision audit entries",
        f"machine test is the most reliable round: {st['machine_test']['agree']}/{st['machine_test']['n']} (kappa {st['machine_test']['kappa']})",
        f"decisions reproduce: warm re-run {perf['reproducibility']['warm_same_decision']}, vs Day 63 stored "
        f"{perf['reproducibility']['vs_day63_same_decision']}",
        f"Day 63 stored: API parity {s.get('api_parity')}, scenarios {s.get('scenarios_passed')}/{s.get('scenarios')}, "
        f"self-tests {s.get('selftests')}",
        f"in-process stage latency is far inside the Day 61 endpoint SLOs ({sum(x['ok'] for x in perf['slo'])}/{len(perf['slo'])})",
        f"no extreme errors: {extreme} candidates went Selected <-> Rejected against the panel; every disagreement is one "
        f"step (to or from Hold); {both_sel} panel-Selected candidates were also Selected by the AI",
    ]


def build(path=None, write=True, verbose=True, feedback=None):
    t0 = time.perf_counter()
    say = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    say("Day 64 internal review")
    rv = Review(verbose=verbose)
    base, d61 = read_json(DAY63_JSON), read_json(DAY61_JSON)
    slo5 = next((s["objective"] for s in ((d61 or {}).get("observability_plan") or {}).get("slos", []) if s["id"] == "SLO-5"), 0.8)
    say("  walkthrough: 18 candidates, ATS -> Screening -> HR -> Technical -> Decision (cold) ...")
    tw = time.perf_counter()
    rv.walkthrough()
    walk_s = round(time.perf_counter() - tw, 1)
    say("  warm re-run ...")
    rv.warm_rerun()
    checks = rv.checklist()
    cards = rv.stage_cards(checks)
    say("  accuracy: agreement, stage oracle, Shapley attribution ...")
    oracle = StageOracle(rv)
    acc = AccuracyReview(rv, oracle).run(slo5)
    say(f"    final {acc['final']['agree']}/18; Shapley {acc['oracle']['shapley']['phi']}; residual {acc['oracle']['residual']}")
    say("  root-cause probes ...")
    probes = ProbeRunner(rv).run()
    ux = UXReview(rv).run()
    perf = PerformanceReview(rv, base, d61).run()
    metrics = collect_metrics(rv, acc, ux, perf, probes, checks, base)
    panel = ReviewPanel(metrics).run()
    items = copy.deepcopy(IMPROVEMENTS)
    for fb in panel["form"]:                      # reviewer votes: every form answer rated <= 3 supports its items
        if fb["rating_1_5"] is not None and fb["rating_1_5"] <= 3:
            for iid in fb["items"]:
                it = next(i for i in items if i["id"] == iid)
                it["votes"] = it.get("votes", 1) + 1
                it.setdefault("raised_by", []).append(fb["reviewer"])
    intake = FeedbackIntake(items).merge(feedback) if feedback else {"linked": [], "new": []}
    pop = dict(((base or {}).get("dataset") or {}).get("population") or {})
    pop["_stored_pipeline"] = ((base or {}).get("simulation") or {}).get("pipeline", {})
    pri = Prioritizer(rv, oracle, checks, ux, perf, pop, acc)
    items = pri.run(items)
    stab = pri.stability(items)
    for it in items:
        it["stability"] = stab[it["id"]]
    say("  action plan ...")
    sched = Scheduler(items).run()
    traj = trajectory(oracle, items, sched["placed"], rv)
    tg = targets(acc, ux, perf, probes, traj, len(rv.rec))
    ctx = {"rv": rv, "oracle": oracle, "accuracy": acc}
    tests = run_selftests(ctx, verbose=verbose)
    buckets = collections.Counter(it["priority"] for it in items)
    by_dim = collections.Counter(it["dimension"] for it in items)
    summary = {
        "candidates": len(rv.rec), "requisitions": len({c["requisition"] for c in rv.cand.values()}),
        "walkthrough_seconds": walk_s, "stack_load_seconds": rv.load_seconds,
        "checks_passed": f"{sum(r['ok'] for r in checks['rows'])}/{len(checks['rows'])}",
        "final_agreement": f"{acc['final']['agree']}/{acc['final']['n']}", "final_kappa": acc["final"]["kappa"],
        "slo5_objective": slo5, "stage_agreement": {s: f"{acc['stages'][s]['agree']}/{acc['stages'][s]['n']}" for s in JUDGED},
        "shapley": acc["oracle"]["shapley"]["phi"], "oracle_all_stages": acc["oracle"]["shapley"]["v_all"],
        "probes_reproduced": f"{metrics['probes_reproduced']}/{len(probes)}", "ux_issues": sum(1 for u in ux if u["severity_0_4"] >= 2),
        "ece_points": acc["calibration"]["ece_points"], "bottleneck": perf["bottleneck"],
        "machine_test_share": perf["machine_test_share"], "demo_time_to_first_result_s": perf["cold_start"]["demo_time_to_first_result_s"],
        "improvements": len(items), "buckets": dict(sorted(buckets.items())), "by_dimension": dict(by_dim),
        "scheduled": f"{sum(r['item'] != 'DOC' for r in sched['schedule'])}/{len(items)}", "scheduled_hours": sched["scheduled_h"],
        "p1_overflow_hours": sched["overflow_h"],
        "capacity_hours": sched["capacity_h"], "demand_hours": sched["demand_h"],
        "agreement_upper_after_plan": traj[-1]["agreement_upper"],
        "selftests": f"{sum(t['ok'] is True for t in tests)}/{sum(t['ok'] is not None for t in tests)}",
        "reviewer_comments": len(panel["form"]) + len(feedback or []),
    }
    out = {
        "schema": REVIEW_ID, "version": VERSION, "as_of": AS_OF, "generated_by": "internal_review_engine.py",
        "builds_on": {"day63_module": _MOD.get("d63_sha"), "day63_dataset": (base or {}).get("dataset_fingerprint"),
                      "release": rv.d57.RELEASE, "aliases_used": list(rv.env.L.ALIASES_USED)},
        "summary": summary,
        "deliverables": {"internal_review_report": "review_protocol + internal_review_report",
                         "improvement_list": "improvement_list (IM-01..IM-20 with evidence, RICE, bucket, stability)",
                         "action_plan": "action_plan (schedule Days 65-69, targets, trajectory, gates, risks)"},
        "review_protocol": dict(REVIEW_PROTOCOL, reviewers=REVIEWERS, walkthrough_script=WALKTHROUGH_SCRIPT,
                                severity=SEVERITY, dimensions=DIMENSIONS,
                                checks=[{"id": i, "stage": s, "question": qn} for i, s, qn, _ in CHECKS]),
        "internal_review_report": {
            "environment": {"release": rv.d57.RELEASE, "load_seconds": rv.load_seconds, "python": sys.version.split()[0],
                            "performance_patches": list(rv.env.patches.installed), "warm_up": rv.env.warm,
                            "readiness": rv.env.S.readiness(), "aliases_used": list(rv.env.L.ALIASES_USED)},
            "walkthrough": {"steps": cards, "candidates": [rv.candidate_row(c) for c in rv.ids]},
            "checklist": checks["by_check"], "accuracy": acc, "probes": probes, "ux": ux, "performance": perf,
            "feedback": dict(panel, intake=intake, template=FEEDBACK_FIELDS),
            "strengths": strengths(rv, acc, perf, base, checks, metrics),
            "metrics": metrics,
        },
        "improvement_list": {
            "method": {"rice": "reach % x impact (S1 3, S2 2, S3 1, S4 0.5) x confidence / effort hours (S 1, M 3, L 6)",
                       "gates": GATES, "buckets": {"P0": "GOV gate, or S1 with confidence >= 0.8",
                                                   "P1": f"RICE >= {P1_MIN} or an SLO / DEMO gate",
                                                   "P2": f"RICE >= {P2_MIN}", "P3": "the rest"},
                       "votes": "+0.05 confidence per extra reviewer who raised the item",
                       "oracle_gain": "finals that move to the panel's when the item's affected stage outputs are "
                                      "labelled like the panel (upper bound)",
                       "stability": "2000 draws: effort +-1 size, reach x U(0.8,1.2), confidence +-0.1"},
            "items": items},
        "action_plan": {"days": PLAN_DAYS, "schedule": sched["schedule"], "backlog": sched["backlog"],
                        "conflicts": sched["conflicts"], "overflow_h": sched["overflow_h"], "options": sched["options"],
                        "capacity_h": sched["capacity_h"], "demand_h": sched["demand_h"],
                        "used_h": sched["used_h"], "trajectory": traj, "targets": tg, "release_gates": RELEASE_GATES,
                        "risks": [dict(r, risk=r["risk"].format(demand=round(sched["demand_h"]), capacity=round(sched["capacity_h"])))
                                  for r in RISKS], "raci": {"responsible": "intern (Emmanuvel Jose)", "accountable": "mentor",
                                                 "consulted": "the reviewer role that raised the item",
                                                 "informed": "recruiting team (demo audience)"}},
        "selftest": tests,
    }
    out["build_seconds"] = round(time.perf_counter() - t0, 1)
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_64"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False, allow_nan=False, default=str)
        say(f"  wrote {path} ({os.path.getsize(path) // 1024} KiB) in {out['build_seconds']} s")
    say(f"  final {summary['final_agreement']} (kappa {summary['final_kappa']}), checks {summary['checks_passed']}, probes "
        f"{summary['probes_reproduced']} reproduced, items {summary['buckets']}, scheduled {summary['scheduled']} "
        f"({summary['scheduled_hours']} of {summary['capacity_hours']} h), self-tests {summary['selftests']}")
    return out


def _load_built():
    path = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_64"), OUT_FILE)
    if not os.path.isfile(path):
        raise SetupError(f"{OUT_FILE} not built yet: run 'python internal_review_engine.py' first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 64 internal review & system walkthrough")
    ap.add_argument("--walkthrough")
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--probes", action="store_true")
    ap.add_argument("--ux", action="store_true")
    ap.add_argument("--performance", action="store_true")
    ap.add_argument("--improvements", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--feedback")
    ap.add_argument("--feedback-template")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.feedback_template:
            tpl = [{k: f"<{v}>" for k, v in FEEDBACK_FIELDS.items()}]
            with open(a.feedback_template, "w", encoding="utf-8") as f:
                json.dump(tpl, f, indent=1)
            print(f"wrote {a.feedback_template}: fill one object per comment, then run --feedback {a.feedback_template}")
            return 0
        if a.improvements or a.plan:
            d = _load_built()
            if a.improvements:
                for it in d["improvement_list"]["items"]:
                    print(f"{it['rank']:>2} {it['priority']} {it['id']} RICE {it['rice']:>6} {it['severity']} {it['size']} "
                          f"gain {it['oracle_gain_final'] if it['oracle_gain_final'] is not None else '-':>2}  {it['title']}")
            if a.plan:
                for r in d["action_plan"]["schedule"]:
                    print(f"Day {r['day']} +{r['start_h']:>3}h {r['hours']:>3}h {r['priority']} {r['item']} {r['title']}")
                for b in d["action_plan"]["backlog"]:
                    print(f"backlog {b['item']}: {b['why']}")
            return 0
        if a.selftest:
            print("Day 64 self-test")
            rv = Review()
            rv.walkthrough()
            oracle = StageOracle(rv)
            acc = AccuracyReview(rv, oracle).run()
            res = run_selftests({"rv": rv, "oracle": oracle, "accuracy": acc})
            return 0 if all(t["ok"] is not False for t in res) else 1
        if a.walkthrough or a.accuracy or a.probes or a.ux or a.performance:
            rv = Review(verbose=True)
            if a.walkthrough and not (a.accuracy or a.probes or a.ux or a.performance):
                rv.walkthrough([a.walkthrough.upper()])
                print(rv.walkthrough_text(a.walkthrough.upper(), StageOracle(rv)))
                return 0
            rv.walkthrough()
            if a.walkthrough:
                print(rv.walkthrough_text(a.walkthrough.upper(), StageOracle(rv)))
            if a.accuracy:
                acc = AccuracyReview(rv, StageOracle(rv)).run()
                for s in JUDGED:
                    print(f"  {s:<13} {acc['stages'][s]['agree']:>2}/{acc['stages'][s]['n']:<2} kappa {acc['stages'][s]['kappa']}")
                print(f"  final         {acc['final']['agree']}/{acc['final']['n']} kappa {acc['final']['kappa']}")
                sh = acc["oracle"]["shapley"]
                print(f"  Shapley (finals gained if the stage were right): {sh['phi']}; all stages -> {sh['v_all']}/18")
                print(f"  calibration: {acc['calibration']}")
            if a.probes:
                bad = [p for p in ProbeRunner(rv).run() if p["reproduced"]]
                for p in bad:
                    print(f"  {p['id']}: {p['observed']} | controls {[c['observed'] for c in p['controls']]}")
            if a.ux:
                for u in UXReview(rv).run():
                    print(f"  {u['id']} sev {u['severity_0_4']} {u['heuristic']} {u['title']}: {u['measure']}")
            if a.performance:
                rv.warm_rerun()
                p = PerformanceReview(rv, read_json(DAY63_JSON), read_json(DAY61_JSON)).run()
                print(json.dumps({k: p[k] for k in ("stage_latency_ms", "cold_start", "throughput_per_hour", "slo", "reproducibility")}, indent=1))
            return 0
        fb = None
        if a.feedback:
            with open(a.feedback, encoding="utf-8") as f:
                fb = json.load(f)
        out = build(a.out, feedback=fb)
        return 0 if all(t["ok"] is not False for t in out["selftest"]) else 1
    except SetupError as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
