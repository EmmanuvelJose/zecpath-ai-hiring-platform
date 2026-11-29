"""
Day 65 - Final Enhancements & Feature Polish
============================================
Zecpath AI Recruitment Platform. Day 64 reviewed release zecpath-ai 1.1.0-stable on the Day 63 demo dataset and
scheduled the Day 65 work: recalibrate the HR round (IM-01), route integrity findings to a person (IM-09), judge
every applicant at the requisition's level (IM-02) and the K-01 loader issue (IM-20). The Day 65 brief also asks for
scoring consistency, readable outputs, clear reports, fewer usability issues, better recruiter outputs, better error
handling and final UI/API adjustments, so the recruiter-facing items of the Day 64 plan (IM-06, IM-10..IM-15) are
pulled forward and done here as well.

This file is the production layer of release zecpath-ai 1.2.0-rc1. It loads Day 64 by path (which loads Day 63 ->
Day 61 -> Day 60 -> Day 59 -> Day 57 -> Days 8-55), installs the enhancements in memory (install / uninstall with a
sha manifest, the Day 57 refinement pattern) and never edits an earlier day's file.

One file covers the three Day 65 deliverables:

  1) Production-ready AI system -> ENHANCEMENTS EN-01..EN-14 installed by Enhancements: one score scale (every
       stage label is the band of the score the decision uses), HR lines fitted on the Day 56 cohort (HRLineFit,
       tested on Day 63), requisition-level technical bar, integrity findings always go to a person (Hold),
       confidence shown as High / Medium / Low with the reason, an error guide for every ZE code, a fail-safe card,
       and ProductionAPI (v1 kept, v2 recruiter endpoints with one envelope)
  2) Feature enhancement report -> Verifier: the same 18 Day 63 candidates and 11 Day 56 candidates before and
       after, measured with the Day 64 instruments (checklist WC-*, stage agreement, stage oracle, root-cause
       probes, UX heuristics), ablation per enhancement, release gates RG-1..RG-8 (Day 57 edge cases, Day 47 gold
       set, Day 60 gateway parity, Day 63 scenarios, determinism)
  3) Final polished outputs     -> RecruiterView (plain-language card: outcome, why, next step, owner, rounds,
       checks, candidate message, audit block), requisition shortlists, an HTML recruiter console export, the
       error catalogue and API v2 samples

Usage
-----
  python production_ai_system.py                     # full build -> feature_enhancement_report.json (~3-5 min)
  python production_ai_system.py --card DS05         # recruiter card for one candidate (release 1.2.0-rc1)
  python production_ai_system.py --card DS05 --before   # the same candidate on release 1.1.0-stable
  python production_ai_system.py --shortlist REQ-T02 # one requisition's shortlist
  python production_ai_system.py --compare           # before / after table (from the built JSON)
  python production_ai_system.py --calibrate         # HR line fit on the Day 56 cohort (live)
  python production_ai_system.py --errors            # error catalogue: user message + next step per code
  python production_ai_system.py --api-demo          # v2 calls and their envelopes
  python production_ai_system.py --serve [--port 8065]
  python production_ai_system.py --export DIR        # HTML recruiter console + text cards (from the built JSON)
  python production_ai_system.py --doctor            # environment and loader checks (K-01)
  python production_ai_system.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import collections
import copy
import hashlib
import html
import importlib.util
import inspect
import json
import math
import os
import re
import statistics
import sys
import textwrap
import time

VERSION = "1.2.0"
RELEASE = "zecpath-ai 1.2.0-rc1"
BASE_RELEASE = "zecpath-ai 1.1.0-stable"
REPORT_ID = "zecpath/feature-enhancement-report/1.0"
CARD_SCHEMA_ID = "zecpath/recruiter-card/1.0"
API_V2 = "v2"
OUT_FILE = "feature_enhancement_report.json"
AS_OF = "2026-10-24"
DAY64 = ("ai_platform", "internal_review_engine.py")
DAY54_OLD = ("data", "scoring_data", "day_54", "optimization_report.json")
DAY54_NEW = ("data", "scoring_data", "day_54", "optimization_refinement_report.json")
JUDGED = ["ats", "screening", "hr", "technical", "machine_test"]
FINALS = ("Selected", "Hold", "Rejected")
TECH_ROLES = ("mern_fullstack", "java_backend", "devops_engineer", "data_analyst", "frontend_react")
BAND_RANK = {"junior": 0, "mid": 1, "senior": 2}


class SetupError(RuntimeError):
    pass


def sha(x, n=16):
    if not isinstance(x, (bytes, bytearray)):
        x = str(x).encode("utf-8")
    return hashlib.sha256(x).hexdigest()[:n]


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def q(x, n=2):
    return None if x is None else round(float(x), n)


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


# ---------------------------------------------------------------------------
# 0) Loading the release stack (by path)
# ---------------------------------------------------------------------------
def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY64)):
            return c
    raise SetupError("Day 64 internal_review_engine.py not found (expected under 'ai_platform/')")


_MOD = {}


def day64():
    """Day 64 module, loaded once. Its Review loads Day 63 and through it the whole release."""
    if "d64" not in _MOD:
        root = find_root()
        path = os.path.join(root, *DAY64)
        spec = importlib.util.spec_from_file_location("zecpath65_d64", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            raise SetupError(f"Day 64: {type(e).__name__}: {e}") from None
        with open(path, "rb") as f:
            _MOD.update(d64=mod, root=root, d64_sha=sha(f.read()))
    return _MOD["d64"]


# ---------------------------------------------------------------------------
# 1) Enhancement catalogue (what Day 65 changes, why, and how it is accepted)
# ---------------------------------------------------------------------------
TASKS = {
    "T1": "Improve scoring consistency", "T2": "Improve output readability", "T3": "Improve report clarity",
    "T4": "Fix usability issues", "T5": "Enhance recruiter-facing outputs", "T6": "Improve error handling",
    "T7": "Final UI/API adjustments",
}
ENHANCEMENTS = [
    {"id": "EN-01", "task": "T1", "item": "IM-01", "title": "HR lines fitted on the Day 56 cohort",
     "where": "Day 51 HR anchors (NRS) + HR stage label", "kind": "scoring",
     "what": "the HR review / advance lines are fitted on the 11 Day 56 candidates (max agreement, then max margin) "
             "and used for both the HR label and the HR score in the fit; Day 45 scores are unchanged",
     "accept": "HR agreement >= 12/18 and kappa >= 0.40 on Day 63 (never tuned on it); RC-13 passes"},
    {"id": "EN-02", "task": "T1", "item": "IM-02", "title": "Technical bar at least the requisition's level",
     "where": "parse -> Day 46 plan / Day 47 bar", "kind": "scoring",
     "what": "band = max(candidate band, requisition band from its minimum years); the floor is recorded on the parse "
             "output so a recruiter sees why",
     "accept": "RC-11 passes (DS05 judged at senior); candidates at or above the band unchanged"},
    {"id": "EN-03", "task": "T1", "item": "IM-09", "title": "Integrity findings go to a person, never an automatic reject",
     "where": "decision (after Days 52/54 rules)", "kind": "scoring",
     "what": "a MEDIUM / HIGH finding that would end in Rejected becomes Hold (R1) with reason H-INTEGRITY-REVIEW, "
             "owner integrity reviewer + hiring manager, 24 h",
     "accept": "RC-12 passes; no Rejected with integrity MEDIUM / HIGH in the 18 + 11 + scenarios"},
    {"id": "EN-04", "task": "T1", "item": "IM-07 (guard)", "title": "Unread job history goes to a person, never an automatic outcome",
     "where": "decision (after EN-03)", "kind": "scoring",
     "what": "when the parser read 0 jobs from a resume with an experience section (check P2), the years and so the "
             "technical bar may be wrong: Selected / Rejected becomes Hold (R2, H-DATA-QUALITY) with 'check the job "
             "history by hand'; the mirror of the Day 57 RM-11 rule for stage rejects",
     "accept": "no Selected / Rejected on an unread job history; candidates with a read resume unchanged"},
    {"id": "EN-05", "task": "T1", "item": "IM-06", "title": "One score scale: every stage label is the band of its score",
     "where": "screening and HR stage labels", "kind": "consistency",
     "what": "label = advance if NRS >= 70, review if >= 50, else reject; two documented exceptions: X1 data-quality "
             "(reject -> review, Day 57 RM-11) and X2 claims gap (advance -> review, Day 56 F7)",
     "accept": "0 stage labels that disagree with their score without a documented exception"},
    {"id": "EN-06", "task": "T1", "item": "IM-10 (display)", "title": "Confidence shown as High / Medium / Low with the reason",
     "where": "recruiter card", "kind": "display",
     "what": "High needs engine confidence >= 90, a stable decision and rounds that agree; rounds that straddle the "
             "bars, a claims gap, an open integrity point or an unread resume cap it at Medium; a boundary decision is Low",
     "accept": "no overturned decision shown as High (engine number kept in the audit block)"},
    {"id": "EN-07", "task": "T2", "item": "IM-12", "title": "One outcome vocabulary",
     "where": "recruiter card, shortlist, API v2", "kind": "display",
     "what": "stages: Advance / Needs review / Not advancing; final: Selected / Hold / Rejected; engine words kept "
             "only in the audit block",
     "accept": "<= 2 terms for 'a person decides' in what a recruiter reads"},
    {"id": "EN-08", "task": "T3", "item": "IM-11", "title": "Plain-language summary with the audit line kept",
     "where": "decision explanation", "kind": "display",
     "what": "summary = outcome, what decided it, next step; no rule ids, NRS, formulas or snake_case; the engine "
             "line moves to explanation.audit_summary",
     "accept": "0/18 recruiter texts with internal codes; Flesch median >= 60"},
    {"id": "EN-09", "task": "T4", "item": "IM-14", "title": "Decisive reason and next step on every Hold / Rejected",
     "where": "recruiter card", "kind": "display",
     "what": "'Decided by' names the round or finding behind the rule; a 'what to check' line per rule with an "
             "owner and a due time",
     "accept": "every Hold / Rejected names its round or finding; every Hold has a next step"},
    {"id": "EN-10", "task": "T4", "item": "IM-13", "title": "Advice follows the decision",
     "where": "recruiter card", "kind": "display",
     "what": "advice comes from the final outcome; the fit band is context only",
     "accept": "0 contradictions between advice and outcome"},
    {"id": "EN-11", "task": "T5", "item": "new", "title": "Recruiter card, shortlist and console export",
     "where": "RecruiterView, shortlist(), export_html()", "kind": "output",
     "what": "one card per candidate (rounds, strengths, checks, candidate message, audit), one shortlist per "
             "requisition sorted by outcome and fit, a static HTML console",
     "accept": "every candidate has a schema-valid card; every requisition a shortlist"},
    {"id": "EN-12", "task": "T6", "item": "IM-15", "title": "Error guide: user message and next step for every code",
     "where": "Day 57 ERROR_CODES / ZError, fail-safe decision, view guard", "kind": "errors",
     "what": "audience, user message and next step per ZE code; validation errors in plain words; a failed "
             "presentation step never changes a decision (minimal card + ZE-500 incident)",
     "accept": "17/17 codes with a next step; error drill passes; no stack trace in any response"},
    {"id": "EN-13", "task": "T7", "item": "new", "title": "API v2 recruiter endpoints",
     "where": "ProductionAPI (Day 57 StableAPI, v1 unchanged)", "kind": "api",
     "what": "POST /v2/journeys, GET /v2/candidates/{id}/card, GET /v2/requisitions/{id}/shortlist, POST "
             "/v2/candidates/{id}/review, GET /v2/vocabulary, GET /v2/errors; one envelope, schema-checked",
     "accept": "v2 card outcome = in-process outcome 18/18; v1 still passes its schemas"},
    {"id": "EN-14", "task": "T4", "item": "IM-20", "title": "Loader doctor for the renamed Day 54 file (K-01)",
     "where": "--doctor", "kind": "reliability",
     "what": "detects that Day 54's optimization_report.json was renamed, says which days fail standalone and the "
             "one-line fix; the copy itself needs the owner's OK (Day 65 never writes earlier folders)",
     "accept": "doctor reports the state and the fix"},
]
EN_BY_ID = {e["id"]: e for e in ENHANCEMENTS}
SCORING_GROUPS = ("EN-01", "EN-02", "EN-03", "EN-04")


# ---------------------------------------------------------------------------
# 2) One score scale (EN-05)
# ---------------------------------------------------------------------------
LINES = {"advance": 70.0, "review": 50.0}   # Day 51 NRS: 50 = a round's minimum bar, 70 = its advance bar
LABEL_EXCEPTIONS = {
    "X1": "data quality: the resume or answers could not be fully read, so a 'reject' becomes 'review' (Day 57 RM-11)",
    "X2": "claims gap: the years stated on the call exceed the parsed resume, so 'advance' becomes 'review' (Day 56 F7)",
}


def band(nrs):
    if not num(nrs):
        return None
    return "advance" if nrs >= LINES["advance"] else "review" if nrs >= LINES["review"] else "reject"


def _claims_flag(flags):
    return [f for f in (flags or []) if str(f).startswith("stated ")]


def label_consistency(records):
    """Stage labels against the band of the score the decision uses, per stage, with documented exceptions."""
    out = {}
    for s in JUDGED:
        rows = {"n": 0, "consistent": 0, "exceptions": [], "violations": []}
        for cid, rec in records.items():
            st = rec["stages"][s]
            b = band(st.get("normalized"))
            if b is None:
                continue
            rows["n"] += 1
            lab = st.get("label")
            if lab == b:
                rows["consistent"] += 1
                continue
            dq = bool(rec["stages"]["parse"].get("failed_checks") or st.get("failed_checks"))
            if lab == "review" and b == "reject" and dq:
                rows["exceptions"].append({"candidate": cid, "rule": "X1"})
            elif s == "screening" and lab == "review" and b == "advance" and _claims_flag(st.get("flags")):
                rows["exceptions"].append({"candidate": cid, "rule": "X2"})
            else:
                rows["violations"].append({"candidate": cid, "label": lab, "band": b, "nrs": st.get("normalized")})
        out[s] = rows
    tot = sum(len(v["violations"]) for v in out.values())
    return {"by_stage": out, "violations": tot, "exceptions": sum(len(v["exceptions"]) for v in out.values())}


# ---------------------------------------------------------------------------
# 3) HR lines (EN-01): fitted on the Day 56 cohort, tested on Day 63
# ---------------------------------------------------------------------------
class HRLineFit:
    """Two lines on the Day 45 HR score: review (NRS 50) and advance (NRS 70). Candidate lines are the midpoints
    between neighbouring calibration scores; the pair with the most panel agreements wins, then the largest
    distance from any calibration score to a line, then the pair closest to the old lines (55 / 70)."""
    OLD = {"review": 55.0, "advance": 70.0}

    @staticmethod
    def classify(x, r, a):
        return "advance" if x >= a else "review" if x >= r else "reject"

    def fit(self, rows):
        xs = sorted({x for _, x, _ in rows})
        mids = [round((p + q2) / 2, 2) for p, q2 in zip(xs, xs[1:])]
        cand = sorted(set(mids + [self.OLD["review"], self.OLD["advance"]]))
        best = None
        for r in cand:
            for a in cand:
                if not (r < a <= self.OLD["advance"] and r <= self.OLD["review"]):
                    continue
                agree = sum(self.classify(x, r, a) == y for _, x, y in rows)
                dist = [min(abs(x - r), abs(x - a)) for x in xs]
                key = (agree, round(min(dist), 4), round(sum(sorted(dist)[:2]), 4),
                       -round(abs(r - self.OLD["review"]) + abs(a - self.OLD["advance"]), 4))
                if best is None or key > best[0]:
                    best = (key, r, a)
        if best is None:
            return {"review": self.OLD["review"], "advance": self.OLD["advance"], "agree": None, "n": len(rows), "margin": None}
        (agree, margin, _, _), r, a = best
        return {"review": r, "advance": a, "agree": agree, "n": len(rows), "margin": margin}

    def loo(self, rows):
        hits, detail = 0, []
        for i, (cid, x, y) in enumerate(rows):
            f = self.fit(rows[:i] + rows[i + 1:])
            got = self.classify(x, f["review"], f["advance"])
            hits += got == y
            detail.append({"candidate": cid, "score": x, "panel": y, "predicted": got, "lines": [f["review"], f["advance"]]})
        return {"agree": hits, "n": len(rows), "rows": detail}

    def agreement(self, rows, r, a):
        return sum(self.classify(x, r, a) == y for _, x, y in rows)

    def sweep(self, cal, test, r, lo=50.0, hi=70.0, step=0.5):
        out, a = [], lo
        while a <= hi + 1e-9:
            out.append({"advance_line": round(a, 2), "calibration": self.agreement(cal, r, a) if r < a else None,
                        "test": self.agreement(test, r, a) if r < a else None})
            a += step
        return out

    @staticmethod
    def anchors(lines):
        return [(0, 0), (lines["review"], 50), (lines["advance"], 70), (100, 100)]


def kappa(pairs, cats):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


# ---------------------------------------------------------------------------
# 4) Decision guard (EN-03) and requisition floor (EN-02)
# ---------------------------------------------------------------------------
INTEGRITY_CODE = "H-INTEGRITY-REVIEW"
INTEGRITY_TEXT = "integrity finding (MEDIUM / HIGH): a person decides on the evidence; the AI never rejects on it"


def guard_integrity(o, integ, d52):
    """A MEDIUM / HIGH integrity finding never ends in an automatic reject: Hold (R1) for a named person."""
    lv = (integ or {}).get("level")
    d = o["decision"]
    if lv not in ("MEDIUM", "HIGH") or d["category"] != "REJECTED":
        return o
    owner, sla = d52.HOLD_OWNER.get("R1", ("integrity reviewer + hiring manager", 24))
    d["guard"] = {"id": "EN-03", "from": {"category": d["category"], "rule": d["decisive_rule"]},
                  "why": f"integrity {lv}: a person decides on the evidence"}
    d.update(category="HOLD_REVIEW", label=d52.CATEGORIES["HOLD_REVIEW"]["label"], decisive_rule="R1",
             automation={"level": "review queue", "requires_human_confirmation": True, "owner": owner,
                         "sla_hours": sla, "detail": f"{owner} decides within {sla} h"})
    o["explanation"]["reason_codes"].insert(0, {"code": INTEGRITY_CODE, "text": INTEGRITY_TEXT})
    for r in o.get("rules_fired", []):
        r["decisive"] = False
    o.setdefault("rules_fired", []).append({"rule": "R1", "name": "Integrity finding goes to a person", "kind": "guard",
                                            "decisive": True})
    o["next_actions"] = ["Integrity reviewer opens the session evidence and checklist",
                         "Hiring manager decides with the reviewer; the candidate may explain",
                         f"SLA {sla} h"]
    o["candidate_message"] = dict(o.get("candidate_message") or {}, send_after="human confirmation",
                                  text=d52.CANDIDATE_MESSAGE["HOLD_REVIEW"].format(when="1 business day"))
    return o


DQ_CODE = "H-DATA-QUALITY"
DQ_TEXT = "job history not read from the resume: the years (and so the technical bar) may be wrong; a person checks"


def guard_data_quality(o, issue, d52):
    """No automatic final outcome when the parser could not read the job history (P2)."""
    d = o["decision"]
    if not issue or d["category"] not in ("SELECTED", "REJECTED"):
        return o
    d["guard"] = {"id": "EN-04", "from": {"category": d["category"], "rule": d["decisive_rule"]},
                  "why": f"parse check {issue} failed: job history not read"}
    d.update(category="HOLD_REVIEW", label=d52.CATEGORIES["HOLD_REVIEW"]["label"], decisive_rule="R2",
             automation={"level": "review queue", "requires_human_confirmation": True, "owner": "recruiter",
                         "sla_hours": 24, "detail": "recruiter checks the job history within 24 h"})
    o["explanation"]["reason_codes"].insert(0, {"code": DQ_CODE, "text": DQ_TEXT})
    for r in o.get("rules_fired", []):
        r["decisive"] = False
    o.setdefault("rules_fired", []).append({"rule": "R2", "name": "Unread job history goes to a person", "kind": "guard",
                                            "decisive": True})
    o["next_actions"] = ["Recruiter reads the job history by hand and corrects the years", "Re-run the decision", "SLA 24 h"]
    o["candidate_message"] = dict(o.get("candidate_message") or {}, send_after="human confirmation",
                                  text=d52.CANDIDATE_MESSAGE["HOLD_REVIEW"].format(when="1 business day"))
    return o


def requisition_band(P, rid):
    req = P.d51.REQUISITIONS.get(rid) or {}
    y = req.get("min_years")
    if y is None:
        return None, None
    return P.d46.experience_band(float(y))["band"], float(y)


# ---------------------------------------------------------------------------
# 5) Recruiter view (EN-06..EN-11): vocabulary, plain summary, next step, confidence band, card
# ---------------------------------------------------------------------------
VOCABULARY = {
    "stage": {"advance": "Advance", "review": "Needs review", "reject": "Not advancing"},
    "stage_status": {"not_applicable": "Not part of this role", "routed_human": "Recruiter call",
                     "blocked": "Not run (consent)", "failed": "Not completed", "not_run": "Not run",
                     "fail_safe": "Not completed"},
    "final": {"Selected": "Selected", "Hold": "Hold", "Rejected": "Rejected"},
    "meaning": {
        "Advance": "this round is at or above its advance line",
        "Needs review": "between the minimum and the advance line; a person reads it",
        "Not advancing": "below this round's minimum",
        "Selected": "recommended for the offer stage; a person confirms before anything is sent",
        "Hold": "a person decides; nothing is sent to the candidate until then",
        "Rejected": "not recommended; a person confirms before the candidate is told",
    },
    "native_terms_retired_from_display": ["review", "Borderline", "Hold / Review", "HOLD_REVIEW", "Moderate fit",
                                          "awaiting human confirmation", "Human review", "Extend interview",
                                          "Hold - human decision"],
}
PENDING_TERMS = ("Hold", "Needs review")
ROUND_NAME = {"ats": "Resume match", "screening": "Screening call", "hr": "HR interview",
              "technical": "Technical interview", "machine_test": "Machine test"}
ROUND_NAME_IN_TEXT = {"ats": "resume match", "screening": "screening call", "hr": "HR interview",
                      "technical": "technical interview", "machine_test": "machine test"}
ADVICE = {"Selected": "Proceed to the offer stage once a person confirms.",
          "Hold": "No offer and no rejection until the open point is checked.",
          "Rejected": "Do not proceed unless the panel disagrees."}
NEXT_STEP = {
    "R0": "a hiring manager decides; re-run the decision once the engine is back",
    "R1": "check the integrity evidence (flagged moments and the session replay) with the hiring manager",
    "R2": "schedule the missing rounds, then re-run the decision",
    "R3:Rejected": "confirm the must-pass result; if it stands, send the feedback note",
    "R3:Hold": "read the notes of that round and decide; reject only if the gap is real",
    "DQ": "check the job history by hand, correct the years, then re-run the decision",
    "R4": "check the flagged integrity moments before any offer",
    "R5": "compare the claims with the work sample, and ask one follow-up question on the weakest skill",
    "R6:Hold": "read the notes of the weakest round; a short follow-up call can settle it",
    "R6:Rejected": "confirm, then send the feedback note",
    "R6:Selected": "confirm, then move the candidate to the offer stage",
    "R7": "read the card and decide without the behaviour notes",
    "R8": "read the round notes; the result sits close to a line",
    "R9": "check whether the resume and HR answers undersell the work shown; a short call can confirm it",
}
DEFAULT_OWNER = {"Selected": ("recruiter", 24), "Rejected": ("recruiter", 48), "Hold": ("hiring manager", 48)}
CARD_SCHEMA = {
    "type": "object",
    "required": ["schema", "release", "candidate_id", "requisition", "outcome", "summary", "next_step", "owner",
                 "due_hours", "advice", "fit", "confidence", "rounds", "strengths", "concerns", "checks",
                 "candidate_message", "review", "audit"],
    "properties": {"schema": {"type": "string", "enum": [CARD_SCHEMA_ID]},
                   "outcome": {"type": "string", "enum": list(FINALS)},
                   "summary": {"type": "string", "maxLength": 600}, "next_step": {"type": "string"},
                   "due_hours": {"type": "integer", "minimum": 1, "maximum": 168},
                   "confidence": {"type": "object", "required": ["band", "why"],
                                  "properties": {"band": {"type": "string", "enum": ["High", "Medium", "Low"]}}},
                   "rounds": {"type": "array", "items": {"type": "object", "required": ["round", "name", "status", "score"]}},
                   "strengths": {"type": "array", "items": {"type": "string"}},
                   "concerns": {"type": "array", "items": {"type": "string"}},
                   "checks": {"type": "array", "items": {"type": "string"}},
                   "audit": {"type": "object", "required": ["rule", "reason_codes", "engine_summary"]}}}


def _pts(x):
    return f"{x:.0f}/100" if num(x) else "-"


def _text_name(item):
    """'HR interview: 52/100, needs review' -> 'HR interview'; other round names in lower case."""
    name = item.split(':')[0]
    return next((ROUND_NAME_IN_TEXT[k] for k, v in ROUND_NAME.items() if v == name), name)


def _fit_word(b):
    core = (b or "").replace("Provisional - ", "")
    return (core.lower() + (", provisional" if b and b.startswith("Provisional") else "")) if core else "not computed"


class RecruiterView:
    """Builds the recruiter card from one finished journey (records + context). Display only: it never changes
    the decision, and if it fails the journey keeps its decision and gets a minimal card (EN-12)."""

    def __init__(self, d57, d56, P):
        self.d57, self.d56, self.P = d57, d56, P

    # -- rounds in plain words ------------------------------------------------------------------------
    def _round(self, rid, rec, ctx):
        rr = (ctx.get("rounds") or {}).get(rid)
        if rec is None:
            return None
        o = rec.out or {}
        if rec.status not in ("ok", "routed_human") or rr is None:
            st = VOCABULARY["stage_status"].get(rec.status, rec.status)
            if rec.status == "routed_human" and rr is None:
                st = "Recruiter call (pending)"
            return {"round": rid, "name": ROUND_NAME[rid], "status": st, "score": None, "text": st.lower(),
                    "nrs": None, "label": None}
        lab = rec.label if rec.label in VOCABULARY["stage"] else band(rr.nrs)
        if rid == "technical":
            lvl, bar, bnd = o.get("demonstrated_level"), o.get("bar"), o.get("band") or ctx.get("band")
            d = (lvl - bar) if num(lvl) and num(bar) else None
            where = ("well above" if d >= 0.5 else "at" if d >= -0.25 else "just below" if d >= -1.0 else "below") \
                if d is not None else "against"
            text = f"{where} the {bnd}-level bar (level {lvl:.1f} vs {bar})" if d is not None else "scored"
            score = f"level {lvl:.1f} / bar {bar}" if d is not None else "-"
        else:
            val = rec.native if num(rec.native) else rr.native
            score = _pts(val)
            text = f"{score}" + (" from the recruiter call" if rec.status == "routed_human" else "")
        return {"round": rid, "name": ROUND_NAME[rid], "status": VOCABULARY["stage"].get(lab, "Not completed"),
                "score": score, "text": text, "nrs": q(rr.nrs, 1), "label": lab}

    @staticmethod
    def _describe(r):
        word = {"advance": "strong" if (r["nrs"] or 0) >= 85 else "meets the bar", "review": "needs review",
                "reject": "below the minimum"}.get(r["label"], "")
        if r["round"] == "technical":
            return f"{r['name']}: {r['text']}"
        return f"{r['name']}: {r['score']}, {word}"

    # -- findings a recruiter should check --------------------------------------------------------------
    def _checks(self, recs, ctx, dec_out):
        out = []
        p = recs.get("parse")
        failed = [k["id"] for k in (p.checks if p else []) if not k["ok"]]
        if "P2" in failed:
            out.append("Resume: the job history could not be read from this layout; check the years by hand.")
        elif "P1" in failed:
            out.append("Resume: no skills were read; check the skills section by hand.")
        s = recs.get("screening")
        rr = (ctx.get("rounds") or {}).get("screening")
        if s is not None and s.status == "routed_human":
            out.append("Screening: the candidate chose a recruiter call instead of the AI call; the recruiter's score is used.")
        claims = _claims_flag(getattr(rr, "flags", []) if rr is not None else [])
        if claims:
            m = re.search(r"stated ([\d.]+) yrs vs resume ([\d.]+) yrs", claims[0])
            if m:
                out.append(f"Experience: the call says {float(m.group(1)):g} years, the resume shows {float(m.group(2)):g}; "
                           "ask which is right.")
        if "G3" in (dec_out.get("gates") or []):
            out.append("Claims vs evidence: the resume and call are well above what the interviews showed.")
        lv = dec_out.get("integrity_level")
        rv = dec_out.get("integrity_review") or {}
        if lv in ("MEDIUM", "HIGH"):
            out.append(f"Integrity: {lv.lower()} risk in the technical interview"
                       + (", confirmed on review" if rv.get("outcome") == "confirmed" else ", not yet reviewed")
                       + "; a person decides on the evidence.")
        elif rv.get("outcome") == "benign":
            out.append("Integrity: a flag was raised and cleared on review (benign); no action.")
        return out

    # -- confidence band (EN-06) --------------------------------------------------------------------------
    @staticmethod
    def confidence_band(engine_conf, stability, rounds, gates, integrity_level, data_issue):
        why = []
        b = "High" if num(engine_conf) and engine_conf >= 90 else "Medium" if num(engine_conf) and engine_conf >= 70 else "Low"
        if not num(engine_conf):
            why.append("no automatic score")
        done = [r for r in rounds if r and r["nrs"] is not None]
        hi = [ROUND_NAME_IN_TEXT[r["round"]] for r in done if r["nrs"] >= LINES["advance"]]
        lo = [ROUND_NAME_IN_TEXT[r["round"]] for r in done if r["nrs"] < LINES["review"]]
        caps = []
        if hi and lo:
            caps.append(f"rounds disagree: {lo[0]} below its minimum, {hi[0]} above the bar")
        if "G3" in (gates or []):
            caps.append("claims are above the evidence")
        if integrity_level in ("MEDIUM", "HIGH"):
            caps.append("an integrity point is open")
        if data_issue:
            caps.append("the resume was not fully read")
        if caps and b == "High":
            b = "Medium"
        why += caps
        if stability == "boundary":
            b = "Low"
            why.append("a small score change would flip the result")
        if not why:
            why.append("rounds agree and the result is not near a line" if b == "High" else
                       f"the automatic result is less certain ({engine_conf:.0f} out of 100)")
        return {"band": b, "why": why}

    # -- the card -------------------------------------------------------------------------------------------
    def build(self, j, J=None):
        recs = {r.stage: r for r in j["records"]}
        ctx = j["ctx"]
        c = ctx["c"]
        rid = c.get("requisition", "")
        req = self.d56.REQUISITIONS.get(rid, {})
        dec = recs.get("decision")
        dout = (dec.out or {}) if dec else {}
        o = ctx.get("decision")
        outcome = dout.get("category") if dout.get("category") in FINALS else ("Hold" if dec else None)
        rounds = [self._round(r, recs.get(r), ctx) for r in JUDGED]
        rounds = [r for r in rounds if r is not None]
        done = sorted([r for r in rounds if r["nrs"] is not None], key=lambda r: -r["nrs"])
        strengths = [self._describe(r) for r in done if r["label"] == "advance"][:2]
        weak = [r for r in reversed(done) if r["label"] != "advance"]
        concerns = [self._describe(r) for r in weak][:2]
        checks = self._checks(recs, ctx, dout)
        rule = dout.get("rule") or "R0"
        fit = dout.get("fit")
        stability = None
        if J is not None and "unified" in ctx:
            stability, _ = self.d57.stability_probe(J, ctx)
        data_issue = any(k.startswith("Resume:") for k in checks)
        conf = self.confidence_band(dout.get("confidence"), stability, rounds, dout.get("gates"),
                                    dout.get("integrity_level"), data_issue)
        guard = ((o or {}).get("decision") or {}).get("guard") or {}
        decided = self.decisive(rule, outcome, rounds, dout, ctx, fit, guard)
        key = "DQ" if guard.get("id") == "EN-04" else f"{rule}:{outcome}" if rule in ("R3", "R6") else rule
        nxt = NEXT_STEP.get(key) or NEXT_STEP.get(rule, "read the card and decide")
        if data_issue and key != "DQ" and outcome != "Rejected":
            nxt += "; check the job history by hand"
        auto = ((o or {}).get("decision") or {}).get("automation") or {}
        owner, due = (auto.get("owner"), auto.get("sla_hours")) if outcome == "Hold" and auto.get("owner") else \
            DEFAULT_OWNER.get(outcome, ("hiring manager", 48))
        if dec is not None and dec.status == "fail_safe":
            fs = dout.get("fail_safe") or {}
            owner, due = fs.get("owner", "hiring manager"), fs.get("sla_hours", 24)
        summary = self.summary(outcome, decided, fit, strengths, concerns, nxt)
        msg = (o or {}).get("candidate_message") or {}
        if not msg:
            msg = {"send_after": "human confirmation",
                   "text": self.P.d52.CANDIDATE_MESSAGE["HOLD_REVIEW"].format(when="1 business day")}
        expl = (o or {}).get("explanation") or {}
        view = {
            "schema": CARD_SCHEMA_ID, "release": RELEASE, "candidate_id": c.get("id"),
            "name": c.get("name") or self._name(c), "requisition": rid, "role_title": req.get("title"),
            "outcome": outcome, "outcome_meaning": VOCABULARY["meaning"].get(outcome), "summary": summary,
            "decided_by": decided, "next_step": nxt[0].upper() + nxt[1:] + ".", "owner": owner, "due_hours": int(due or 48),
            "advice": ADVICE.get(outcome), "fit": {"score": q(fit, 1), "band": dout.get("fit_band"),
                                                     "text": f"{fit:.0f}/100 ({_fit_word(dout.get('fit_band'))})" if num(fit) else "not computed"},
            "confidence": conf,
            "rounds": [{k: r[k] for k in ("round", "name", "status", "score", "text")} for r in rounds],
            "strengths": strengths, "concerns": concerns, "checks": checks,
            "candidate_message": {"send_after": "a person confirms the outcome", "text": msg.get("text")},
            "review": None,
            "audit": {"rule": rule, "reason_codes": list(dout.get("reason_codes") or []),
                      "engine_summary": expl.get("audit_summary") or expl.get("summary"),
                      "fit": q(fit, 1), "decision_score": q(dout.get("decision_score"), 1),
                      "engine_confidence": q(dout.get("confidence"), 1), "gates": list(dout.get("gates") or []),
                      "integrity_level": dout.get("integrity_level"), "stability": stability,
                      "decision_id": (o or {}).get("decision_id"),
                      "stage_labels": {r["round"]: r["label"] for r in rounds},
                      "nrs": {r["round"]: r["nrs"] for r in rounds}, "guard": ((o or {}).get("decision") or {}).get("guard")},
        }
        return view

    @staticmethod
    def _name(c):
        text = c.get("resume") or ""
        m = re.search(r"(?im)^\s*name\s*:\s*(.+)$", text)
        if m:
            return m.group(1).strip()
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        first = re.split(r"\s{2,}|\t", first)[0].strip()          # a two-column header keeps the name on the left
        return first.title() if re.fullmatch(r"[A-Za-z]+(?: [A-Za-z.]+){1,3}", first) else None

    @staticmethod
    def summary(outcome, decided, fit, strengths, concerns, nxt):
        fit_s = f" Fit {fit:.0f} out of 100." if num(fit) else ""
        if outcome == "Selected":
            s = f"Selected.{fit_s}"
            if strengths:
                s += f" Best: {_text_name(strengths[0])}."
            if concerns:
                s += f" Weakest: {_text_name(concerns[0])}."
        elif outcome == "Hold":
            s = f"Hold, decided by {decided}. A person decides before anything is sent."
        else:
            s = f"Rejected, decided by {decided}."
        return s + f" Next step: {nxt}."

    def decisive(self, rule, outcome, rounds, dout, ctx, fit, guard=None):
        done = [r for r in rounds if r["nrs"] is not None]
        if (guard or {}).get("id") == "EN-04":
            return "the resume: its job history could not be read, and the years set the technical bar"
        weakest = min(done, key=lambda r: r["nrs"]) if done else None
        wname = ROUND_NAME_IN_TEXT[weakest["round"]] if weakest else "no round"
        lv = (dout.get("integrity_level") or "").lower()
        if rule == "R0":
            return "an engine error, so no round result could be combined"
        if rule in ("R1", "R4"):
            conf = (dout.get("integrity_review") or {}).get("outcome") == "confirmed"
            return f"the integrity finding in the technical interview ({lv} risk{', confirmed on review' if conf else ''})"
        if rule == "R2":
            pend = [ROUND_NAME_IN_TEXT[r["round"]] for r in rounds if r["nrs"] is None and r["status"] not in ("Not part of this role",)]
            return "missing rounds: " + (", ".join(pend) or "a must-pass round")
        if rule == "R3":
            mp = [r for r in done if r["nrs"] < LINES["review"]]
            r0 = mp[0] if mp else weakest
            if not r0:
                return "a must-pass round"
            near = ", too close to the line to reject automatically" if outcome == "Hold" else ""
            return f"the {ROUND_NAME_IN_TEXT[r0['round']]} ({r0['text']}), a must-pass round below its minimum{near}"
        if rule == "R5":
            claimed = [ROUND_NAME_IN_TEXT[r["round"]] for r in done if r["round"] in ("ats", "screening") and r["nrs"] >= LINES["advance"]]
            return f"claims above the evidence: {' and '.join(claimed) or 'resume and call'} are strong, the {wname} is not"
        if rule == "R9":
            return "work rounds (technical interview and machine test) far above the talk rounds; weakest: " + wname
        if rule == "R8":
            return f"low confidence in the automatic result; weakest: {wname}"
        if rule == "R7":
            return "behaviour notes, which may not decide alone"
        if outcome == "Rejected":
            return f"a low overall fit ({fit:.0f} out of 100); weakest: {wname}" if num(fit) else f"a low overall fit; weakest: {wname}"
        if outcome == "Hold":
            return f"an overall fit between the lines ({fit:.0f} out of 100); weakest: {wname}" if num(fit) else f"weakest: {wname}"
        return f"an overall fit above the select line ({fit:.0f} out of 100)" if num(fit) else "the overall fit"

    def minimal(self, j, err):
        """Fallback card when the view itself fails: the decision stands, the card says so plainly."""
        recs = {r.stage: r for r in j["records"]}
        dec = recs.get("decision")
        dout = (dec.out or {}) if dec else {}
        c = j["ctx"]["c"]
        outcome = dout.get("category") if dout.get("category") in FINALS else "Hold"
        return {"schema": CARD_SCHEMA_ID, "release": RELEASE, "candidate_id": c.get("id"), "name": c.get("name"),
                "requisition": c.get("requisition", ""), "role_title": None, "outcome": outcome,
                "outcome_meaning": VOCABULARY["meaning"].get(outcome),
                "summary": f"{outcome}. The detailed card could not be built; the decision itself is unchanged. "
                           "Next step: open the audit record or re-run the card.",
                "decided_by": None, "next_step": "Open the audit record or re-run the card.", "owner": "recruiter",
                "due_hours": 24, "advice": ADVICE.get(outcome), "fit": {"score": q(dout.get("fit"), 1), "band": dout.get("fit_band"),
                                                                         "text": "-"},
                "confidence": {"band": "Low", "why": ["the card could not be built"]}, "rounds": [], "strengths": [],
                "concerns": [], "checks": [], "candidate_message": {"send_after": "a person confirms the outcome", "text": None},
                "review": None, "audit": {"rule": dout.get("rule"), "reason_codes": list(dout.get("reason_codes") or []),
                                          "engine_summary": None, "error": err}}


def render_card(v, width=96):
    """Fixed-width recruiter card (CLI and report)."""
    w = lambda label, text: textwrap.wrap(str(text), width - 13, initial_indent=f"{label:<12} ",
                                          subsequent_indent=" " * 13) or [f"{label:<12} -"]
    head = f"RECRUITER CARD  {v['candidate_id']} {v.get('name') or ''}  ->  {v.get('role_title') or ''} ({v['requisition']})"
    out = [head[:width], "-" * min(width, max(60, len(head)))]
    out += w("Outcome", f"{v['outcome']}: {v.get('outcome_meaning')}")
    out += w("Why", v["summary"].split(" Next step:")[0])
    out += w("Next step", f"{v['next_step']} [{v['owner']}, within {v['due_hours']} h]")
    out += w("Fit", f"{v['fit']['text']}    Confidence: {v['confidence']['band']} ({'; '.join(v['confidence']['why'])})")
    for i, r in enumerate(v["rounds"]):
        out.append(f"{'Rounds' if i == 0 else '':<12} {r['name']:<20} {r['status']:<22} {r['score'] or '-'}")
    for label, items in (("Strengths", v["strengths"]), ("Concerns", v["concerns"]), ("Check", v["checks"])):
        for i, t in enumerate(items or ["-"]):
            out += w(label if i == 0 else "", t)
    out += w("Advice", v["advice"])
    if v["candidate_message"].get("text"):
        out += w("Message", f"(after a person confirms) {v['candidate_message']['text']}")
    a = v["audit"]
    out += w("Audit", f"rule {a.get('rule')}; codes {', '.join(a.get('reason_codes') or []) or '-'}; fit {a.get('fit')}; "
                      f"engine confidence {a.get('engine_confidence')}; {a.get('stability') or '-'}")
    if v.get("review"):
        r = v["review"]
        out += w("Reviewed", f"{r['action']} by {r['reviewer']}: final {r['final']}" + (f" ({r['note']})" if r.get("note") else ""))
    return "\n".join(out)


ORDER = {"Selected": 0, "Hold": 1, "Rejected": 2}


def shortlist(cards, rid, title=None):
    rows = [v for v in cards if v["requisition"] == rid]
    rows.sort(key=lambda v: (ORDER.get(v["outcome"], 3), -(v["fit"]["score"] or 0), v["candidate_id"]))
    return {"requisition": rid, "title": title or (rows[0]["role_title"] if rows else None),
            "counts": {k: sum(v["outcome"] == k for v in rows) for k in FINALS},
            "rows": [{"rank": i + 1, "candidate": v["candidate_id"], "name": v.get("name"), "outcome": v["outcome"],
                      "fit": v["fit"]["score"], "confidence": v["confidence"]["band"],
                      "why": v["decided_by"] or (v["strengths"][0] if v["strengths"] else v["summary"]),
                      "next_step": v["next_step"], "owner": v["owner"], "due_hours": v["due_hours"]}
                     for i, v in enumerate(rows)]}


def render_shortlist(sl, width=110):
    out = [f"SHORTLIST {sl['requisition']} - {sl['title']}   "
           + "  ".join(f"{k} {n}" for k, n in sl["counts"].items()), "-" * 96]
    for r in sl["rows"]:
        line = f"{r['rank']:>2}. {r['candidate']:<6} {(r['name'] or '')[:18]:<18} {r['outcome']:<9} fit {r['fit'] or 0:>5.1f}  " \
               f"{r['confidence']:<6} {r['owner']}, {r['due_hours']} h"
        out.append(line)
        out.extend(textwrap.wrap("why: " + r["why"], width - 10, initial_indent=" " * 10, subsequent_indent=" " * 15))
        out.extend(textwrap.wrap("next: " + r["next_step"], width - 10, initial_indent=" " * 10, subsequent_indent=" " * 16))
    return "\n".join(out)


def export_html(cards, shortlists, path, before=None):
    """Static recruiter console: one section per requisition, one expandable card per candidate."""
    chip = {"Selected": "#1baf7a", "Hold": "#eb6834", "Rejected": "#8a8780"}
    e = html.escape
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>Zecpath recruiter console</title><style>",
             "body{font-family:Calibri,Segoe UI,Arial,sans-serif;margin:24px;color:#1f2328;background:#fff}",
             "h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:22px 0 6px;border-bottom:2px solid #2a78d6}",
             ".sub{color:#5b6068;font-size:13px}table{border-collapse:collapse;width:100%;font-size:13px}",
             "th,td{text-align:left;padding:5px 8px;border-bottom:1px solid #e3e3e3;vertical-align:top}",
             "th{background:#f3f5f8}.chip{color:#fff;border-radius:10px;padding:1px 9px;font-weight:600;font-size:12px}",
             "td:nth-child(2){min-width:120px}td:last-child{white-space:nowrap}",
             "details{margin:4px 0 10px 0}summary{cursor:pointer;color:#2a78d6}pre{font-size:11.5px;background:#f7f7f5;",
             "padding:8px;border-radius:6px;white-space:pre-wrap}</style></head><body>",
             f"<h1>Zecpath recruiter console</h1><div class='sub'>{e(RELEASE)} &middot; {len(cards)} candidates &middot; "
             f"recommendations wait for a person to confirm</div>"]
    by = {v["candidate_id"]: v for v in cards}
    for sl in shortlists:
        parts.append(f"<h2>{e(sl['requisition'])} &middot; {e(sl['title'] or '')}</h2><div class='sub'>"
                     + " &middot; ".join(f"{k} {n}" for k, n in sl["counts"].items()) + "</div>")
        parts.append("<table><tr><th>#</th><th>Candidate</th><th>Outcome</th><th>Fit</th><th>Confidence</th>"
                     "<th>Why</th><th>Next step</th><th>Owner</th></tr>")
        for r in sl["rows"]:
            parts.append(f"<tr><td>{r['rank']}</td><td>{e(r['candidate'])}<br><span class='sub'>{e(r['name'] or '')}</span></td>"
                         f"<td><span class='chip' style='background:{chip.get(r['outcome'], '#888')}'>{e(r['outcome'])}</span></td>"
                         f"<td>{r['fit'] if r['fit'] is not None else '-'}</td><td>{e(r['confidence'])}</td>"
                         f"<td>{e(r['why'])}</td><td>{e(r['next_step'])}</td><td>{e(r['owner'])}, {r['due_hours']} h</td></tr>")
        parts.append("</table>")
        for r in sl["rows"]:
            parts.append(f"<details><summary>Card {e(r['candidate'])}</summary><pre>{e(render_card(by[r['candidate']]))}</pre></details>")
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path


# ---------------------------------------------------------------------------
# 6) Error guide (EN-12): who reads it, what it means, what to do next
# ---------------------------------------------------------------------------
ERROR_GUIDE = {
    "ZE-101": ("candidate", "We can only read PDF, Word (.docx) or text (.txt) resumes.",
               "Save the resume as PDF, DOCX or TXT and upload it again."),
    "ZE-102": ("candidate", "The file is larger than the 2 MB limit.",
               "Upload a smaller file, for example without photos or scanned pages."),
    "ZE-103": ("candidate", "We could not find any text in this resume.",
               "Upload a file with selectable text (not a scanned image), or paste the resume as text."),
    "ZE-104": ("candidate", "We could not read the text in this file.",
               "Save it again as PDF or UTF-8 text and upload it again."),
    "ZE-105": ("recruiter", "This file was already uploaded for another application.",
               "Check whether both applications belong to the same person before continuing."),
    "ZE-106": ("candidate", "This job is closed or the link is not valid.",
               "Open the job again from the careers page and apply from there."),
    "ZE-107": ("integrator", "Some information in the request is missing or in the wrong format.",
               "Fix the field named in 'field' (see 'details') and send the request again."),
    "ZE-108": ("integrator", "This request key was already used for a different request.",
               "Send a new Idempotency-Key for a new request; reuse a key only to retry the same request."),
    "ZE-109": ("recruiter", "We could not find that candidate or record.",
               "Check the ID; if the journey has not been run yet, run it first."),
    "ZE-110": ("integrator", "This action is not available at this address.",
               "Use one of the methods listed in the message, or see GET /v2/vocabulary for the routes."),
    "ZE-111": ("integrator", "The request is larger than the API limit.",
               "Upload large files through the resume endpoint, or split a batch into smaller parts."),
    "ZE-112": ("recruiter", "This step is not ready yet; an earlier step is still running.",
               "Wait for the earlier step to finish (see the job status), then try again."),
    "ZE-113": ("candidate", "This step needs your consent for AI processing, which was not given.",
               "A recruiter will contact you to continue without AI, or you can give consent in your application."),
    "ZE-304": ("recruiter", "The AI service is busy and is pausing new requests for a moment.",
               "Try again in a minute; nothing was lost."),
    "ZE-305": ("recruiter", "Too many requests are waiting right now, so this one was not queued.",
               "Try again in a few minutes."),
    "ZE-306": ("recruiter", "The AI service is briefly unavailable.",
               "Try again shortly; if it continues, contact support with the request_id."),
    "ZE-401": ("integrator", "Sign-in is missing or not valid.", "Sign in again and send a valid access token."),
    "ZE-402": ("integrator", "The session has expired.", "Sign in again to get a new access token."),
    "ZE-403": ("integrator", "This account does not have permission for this action.",
               "Ask an administrator for the access this action needs."),
    "ZE-429": ("integrator", "Too many requests in a short time.",
               "Wait for the time given in the Retry-After header, then try again."),
    "ZE-201": ("operations", "A round returned a score outside its scale, so it was left out of the fit.",
               "The round stays pending: re-run it or let a recruiter score it by hand."),
    "ZE-202": ("operations", "An output failed its format check, so it was not sent.",
               "Retry once; if it happens again, report the request_id to the AI team."),
    "ZE-203": ("operations", "The decision used a rule the system does not know, so a person decides instead.",
               "A hiring manager decides within 24 h; report the request_id to the AI team."),
    "ZE-301": ("recruiter", "One assessment step failed. The other rounds still count and this one stays pending.",
               "Re-run the step; if it fails again, a recruiter scores that round by hand."),
    "ZE-302": ("recruiter", "A step took too long and was retried.",
               "Wait a minute and try again; nothing needs to be re-entered."),
    "ZE-303": ("operations", "A component is missing on the server.",
               "Operations: install the dependency named in GET /v1/ready, then restart."),
    "ZE-500": ("operations", "Something went wrong on our side. No data was lost.",
               "Try again later and quote the request_id if you contact support."),
}


def explain_validation(msg):
    """Day 57 validator messages ('$.x: ...') in plain words, one per problem."""
    out = []
    for part in [p.strip() for p in str(msg).split(";") if p.strip()]:
        path, _, why = part.partition(": ")
        field = path.replace("$.", "").replace("$", "body") or "body"
        m = re.match(r"missing '([^']+)'", why)
        if m:
            out.append(f"Add the required field '{m.group(1)}'.")
            continue
        m = re.match(r"unexpected field '([^']+)'", why)
        if m:
            out.append(f"Remove the field '{m.group(1)}'; it is not part of this request.")
            continue
        m = re.match(r"expected (.+?), got (\w+)", why)
        if m:
            out.append(f"'{field}' must be {m.group(1).replace('[', '').replace(']', '').replace(chr(39), '')} (got {m.group(2)}).")
            continue
        if "does not match" in why:
            out.append(f"'{field}' contains characters that are not allowed (use letters, digits, '_' and '-').")
            continue
        if " not in " in why:
            opts = why.split(" not in ", 1)[1]
            out.append(f"'{field}' must be one of {opts.replace(chr(39), '')}.")
            continue
        if "longer than" in why:
            out.append(f"'{field}' is too long.")
            continue
        out.append(part[0].upper() + part[1:] + ("" if part.endswith(".") else "."))
    return out


# ---------------------------------------------------------------------------
# 7) Installing the enhancements (in memory, reversible, with a manifest)
# ---------------------------------------------------------------------------
_MISSING = object()
CARD_MS = []          # card build time per journey (ms), to show what the presentation layer costs


class Enhancements:
    """Patches the loaded release in memory. Each patch records its target, the original value and the sha of the
    replacement's source; uninstall() restores every original (state_fingerprint() proves it)."""

    def __init__(self, system, lines, groups=None):
        self.S, self.lines = system, dict(lines)
        self.groups = set(groups) if groups is not None else {e["id"] for e in ENHANCEMENTS}
        self.patches, self.installed = [], False

    def _set_attr(self, obj, attr, value, en):
        if isinstance(obj, type):
            orig = obj.__dict__.get(attr, _MISSING)
        else:
            orig = getattr(obj, attr, _MISSING)
        setattr(obj, attr, value)
        self.patches.append(("attr", obj, attr, orig, en, getattr(obj, "__name__", type(obj).__name__)))

    def _set_key(self, d, key, value, en, where):
        orig = d.get(key, _MISSING)
        d[key] = value
        self.patches.append(("key", d, key, orig, en, where))

    def install(self):
        if self.installed:
            return self
        S = self.S
        d57, d56, P = S.d57, S.d56, S.P
        d51, d52 = P.d51, P.d52
        J = d57.StableJourney
        g = self.groups
        view = RecruiterView(d57, d56, P)

        if "EN-01" in g:
            self._set_key(d51.ROUNDS["hr"], "anchors", HRLineFit.anchors(self.lines), "EN-01", "d51.ROUNDS.hr")
            self._set_key(d51.ROUNDS["hr"], "anchor_source",
                          f"Day 65 EN-01: lines fitted on the Day 56 cohort (review {self.lines['review']}, "
                          f"advance {self.lines['advance']})", "EN-01", "d51.ROUNDS.hr")

        if "EN-01" in g or "EN-05" in g:
            orig_hr = J.hr

            def hr(self, ctx, _orig=orig_hr):
                rec = _orig(self, ctx)
                rr = (ctx.get("rounds") or {}).get("hr")
                if rec.status == "ok" and rr is not None and band(rr.nrs):
                    rec.out = dict(rec.out or {}, label_native=rec.label,
                                   label_policy="EN-05: label = band of the HR score used in the fit")
                    rec.label = band(rr.nrs)
                return rec
            self._set_attr(J, "hr", hr, "EN-01")

        if "EN-05" in g:
            orig_scr = J.screening

            def screening(self, ctx, _orig=orig_scr):
                rec = _orig(self, ctx)
                rr = (ctx.get("rounds") or {}).get("screening")
                if rr is not None and rec.status in ("ok", "routed_human") and band(rr.nrs):
                    lab, pol = band(rr.nrs), "EN-05: label = band of the screening score used in the fit"
                    if lab == "advance" and _claims_flag(rr.flags):
                        lab, pol = "review", "EN-05 exception X2: " + LABEL_EXCEPTIONS["X2"]
                    rec.out = dict(rec.out or {}, label_native=rec.label, label_policy=pol)
                    rec.label = lab
                return rec
            self._set_attr(J, "screening", screening, "EN-05")

        if g & {"EN-02", "EN-04"}:
            orig_parse = J.parse
            floor = "EN-02" in g

            def parse(self, ctx, _orig=orig_parse, _floor=floor):
                rec = _orig(self, ctx)
                if rec.status == "ok":                   # EN-04: remember an unread job history for the decision
                    dq = [k["id"] for k in rec.checks if not k["ok"] and k["id"] == "P2"]
                    if not hasattr(self, "_dq65"):
                        self._dq65 = {}
                    self._dq65[ctx["c"].get("id")] = dq[0] if dq else None
                if not _floor or rec.status != "ok" or ctx.get("role") not in TECH_ROLES:
                    return rec
                need, ymin = requisition_band(self.P, ctx["c"].get("requisition"))
                if need and BAND_RANK[ctx["band"]] < BAND_RANK[need]:
                    old = ctx["band"]
                    ctx["band_years"] = max(ctx.get("band_years") or 0.0, ymin)
                    ctx["band"] = self.P.d46.experience_band(ctx["band_years"])["band"]
                    rec.out = dict(rec.out, band=ctx["band"], band_floor={
                        "from": old, "to": ctx["band"], "requisition_min_years": ymin,
                        "why": "EN-02: judged at least at the requisition's level"})
                return rec
            self._set_attr(J, "parse", parse, "EN-02" if floor else "EN-04")

        if g & {"EN-03", "EN-04"}:
            orig_decide = J._decide
            on = (("EN-03" in g), ("EN-04" in g))

            def _decide(self, u, integ, beh, _orig=orig_decide, _on=on):
                o = _orig(self, u, integ, beh)
                if _on[0]:
                    o = guard_integrity(o, integ, self.P.d52)
                if _on[1]:
                    cid = (u.get("candidate") or {}).get("candidate_id")
                    o = guard_data_quality(o, getattr(self, "_dq65", {}).get(cid), self.P.d52)
                return o
            self._set_attr(J, "_decide", _decide, "EN-03" if on[0] else "EN-04")
            if on[0]:
                self._set_key(d52.REASON_CODES, INTEGRITY_CODE, INTEGRITY_TEXT, "EN-03", "d52.REASON_CODES")
            if on[1]:
                self._set_key(d52.REASON_CODES, DQ_CODE, DQ_TEXT, "EN-04", "d52.REASON_CODES")

        if g & {"EN-06", "EN-07", "EN-08", "EN-09", "EN-10", "EN-11", "EN-12"}:
            orig_run = J.run

            def run(self, c, _orig=orig_run, _view=view):
                j = _orig(self, c)
                dec = next((r for r in j["records"] if r.stage == "decision"), None)
                t0 = time.perf_counter()
                try:
                    v = _view.build(j, self)
                    CARD_MS.append((time.perf_counter() - t0) * 1000)
                except Exception as e:                    # EN-12: presentation never changes a decision
                    err = S.d57.ZError("ZE-500", f"recruiter card: {type(e).__name__}: {e}", "presentation")
                    self.incidents.add(c.get("id"), "presentation", err, 1, "minimal card", S.d57._where(e))
                    v = _view.minimal(j, err.to_dict())
                o = j["ctx"].get("decision")
                if o is not None and "explanation" in o:
                    ex = o["explanation"]
                    ex.setdefault("audit_summary", ex.get("summary"))
                    ex.setdefault("audit_strengths", list(ex.get("strengths") or []))
                    ex.setdefault("audit_concerns", list(ex.get("concerns") or []))
                    ex.update(summary=v["summary"], strengths=v["strengths"], concerns=v["concerns"] + v["checks"],
                              next_step=v["next_step"], advice=v["advice"])
                if dec is not None:
                    dec.out = dict(dec.out or {}, recruiter=v)
                j["view"] = j["ctx"]["view65"] = v
                return j
            self._set_attr(J, "run", run, "EN-08")

        if "EN-12" in g:
            for code, (aud, um, ns) in ERROR_GUIDE.items():
                if code in d57.ERROR_CODES:
                    spec = d57.ERROR_CODES[code]
                    self._set_key(spec, "audience", aud, "EN-12", f"ERROR_CODES.{code}")
                    self._set_key(spec, "user_message", um, "EN-12", f"ERROR_CODES.{code}")
                    self._set_key(spec, "next_step", ns, "EN-12", f"ERROR_CODES.{code}")
            orig_td = d57.ZError.to_dict

            def to_dict(self, _orig=orig_td):
                out = _orig(self)
                spec = d57.ERROR_CODES.get(self.code, {})
                out.update(audience=spec.get("audience"), user_message=spec.get("user_message"),
                           next_step=spec.get("next_step"))
                if self.code == "ZE-107":
                    out["details"] = explain_validation(self.message)
                return out
            self._set_attr(d57.ZError, "to_dict", to_dict, "EN-12")

        if "EN-13" in g:
            for name, sch in V2_REQUEST_SCHEMAS.items():
                self._set_key(d57.REQUEST_SCHEMAS, name, sch, "EN-13", "d57.REQUEST_SCHEMAS")
            for name, sch in V2_RESPONSE_SCHEMAS.items():
                self._set_key(d57.RESPONSE_SCHEMAS, name, sch, "EN-13", "d57.RESPONSE_SCHEMAS")
        self._set_attr(d57, "RELEASE", RELEASE, "release")
        self.installed = True
        return self

    def uninstall(self):
        for kind, obj, key, orig, en, where in reversed(self.patches):
            if kind == "attr":
                if orig is _MISSING:
                    delattr(obj, key)
                else:
                    setattr(obj, key, orig)
            else:
                if orig is _MISSING:
                    obj.pop(key, None)
                else:
                    obj[key] = orig
        self.patches, self.installed = [], False

    def manifest(self):
        rows = []
        for kind, obj, key, orig, en, where in self.patches:
            val = obj.get(key) if kind == "key" else getattr(obj, key, None)
            try:
                src = inspect.getsource(val) if callable(val) else canon(val)
            except (TypeError, OSError):
                src = repr(val)
            rows.append({"enhancement": en, "target": f"{where}.{key}", "kind": kind, "sha256_12": sha(src, 12),
                         "replaces": "new" if orig is _MISSING else "original kept for uninstall"})
        return rows


def state_fingerprint(S):
    """What the enhancements touch, hashed: proves install / uninstall leaves the release as it was."""
    d57, P = S.d57, S.P
    J = d57.StableJourney
    parts = {"anchors": canon(P.d51.ROUNDS["hr"]), "codes": sorted(P.d52.REASON_CODES),
             "errors": canon(d57.ERROR_CODES), "release": d57.RELEASE,
             "methods": {m: J.__dict__.get(m, None) is not None and id(J.__dict__.get(m)) for m in
                         ("hr", "screening", "parse", "_decide", "run")},
             "to_dict": id(d57.ZError.__dict__.get("to_dict")), "schemas": sorted(d57.REQUEST_SCHEMAS) + sorted(d57.RESPONSE_SCHEMAS)}
    return sha(canon(parts))


# ---------------------------------------------------------------------------
# 8) API v2 (EN-13): recruiter endpoints on the Day 57 API, one envelope, v1 unchanged
# ---------------------------------------------------------------------------
_ID = r"[A-Za-z0-9_-]{1,40}"
V2_ROUTES = [
    ("POST", r"/v2/journeys", "v2_run"),
    ("GET", rf"/v2/candidates/(?P<cid>{_ID})/card", "v2_card"),
    ("POST", rf"/v2/candidates/(?P<cid>{_ID})/review", "v2_review"),
    ("GET", rf"/v2/requisitions/(?P<rid>{_ID})/shortlist", "v2_shortlist"),
    ("GET", r"/v2/vocabulary", "v2_vocabulary"),
    ("GET", r"/v2/errors", "v2_errors"),
    ("GET", r"/v2/health", "health"),
]
V2_REQUEST_SCHEMAS = {
    "v2_run": {"type": "object", "additionalProperties": False, "required": ["candidate_id"],
               "properties": {"candidate_id": {"type": "string", "pattern": _ID}, "refresh": {"type": "boolean"}}},
    "v2_review": {"type": "object", "additionalProperties": False, "required": ["action", "reviewer"],
                  "properties": {"action": {"type": "string", "enum": ["confirm", "change"]},
                                 "reviewer": {"type": "string", "maxLength": 80},
                                 "outcome": {"type": "string", "enum": list(FINALS)},
                                 "note": {"type": "string", "maxLength": 500}}},
}
V2_RESPONSE_SCHEMAS = {
    "v2_run": CARD_SCHEMA, "v2_card": CARD_SCHEMA, "v2_review": CARD_SCHEMA,
    "v2_shortlist": {"type": "object", "required": ["requisition", "title", "counts", "rows"],
                     "properties": {"rows": {"type": "array", "items": {"type": "object", "required": [
                         "rank", "candidate", "outcome", "fit", "confidence", "why", "next_step", "owner", "due_hours"]}}}},
    "v2_vocabulary": {"type": "object", "required": ["stage", "final", "meaning", "routes"]},
    "v2_errors": {"type": "object", "required": ["codes"]},
}


def api_class(d57):
    class ProductionAPI(d57.StableAPI):
        """Day 57 StableAPI with the v2 recruiter routes. v1 is unchanged; every error carries the error guide."""
        ROUTES = list(d57.ROUTES) + V2_ROUTES

        def __init__(self, system, view):
            super().__init__(system)
            self.view, self.cards = view, {}

        def _route(self, method, path):
            allowed = []
            for m, rx, name in self.ROUTES:
                mm = re.fullmatch(rx, path)
                if mm:
                    if m == method:
                        return name, mm.groupdict()
                    allowed.append(m)
            if allowed:
                raise d57.ZError("ZE-110", f"{method} not allowed on {path} (allowed: {', '.join(allowed)})", "api")
            raise d57.ZError("ZE-109", f"no route {path}", "api")

        def handle(self, method, path, body=None, headers=None):
            status, env = super().handle(method, path, body, headers)
            if path.startswith("/v2/"):
                env = dict(env, api_version=API_V2, release=RELEASE)
            return status, env

        def v2_run(self, body):
            cid = body["candidate_id"]
            if cid not in d57.d56.COHORT_BY_ID:
                raise d57.ZError("ZE-109", f"candidate {cid} is not registered", "api", "candidate_id")
            if cid in self.cards and not body.get("refresh"):
                return self.cards[cid], [{"code": "stored", "message": "served from the result store"}]
            J = self.S.journey()
            j = J.run(d57.d56.COHORT_BY_ID[cid])
            stab, flips = d57.stability_probe(J, j["ctx"])
            v = j.get("view") or self.view.build(j, J)
            self.store[cid] = {"result": d57.result_of(j, stab), "journey": J, "ctx": j["ctx"], "flips": flips}
            self.cards[cid] = copy.deepcopy(v)
            return self.cards[cid], []

        def v2_card(self, body, cid):
            if cid not in self.cards:
                raise d57.ZError("ZE-109", f"no card for {cid}; POST /v2/journeys first", "api", "cid")
            return self.cards[cid], []

        def v2_review(self, body, cid):
            if cid not in self.cards:
                raise d57.ZError("ZE-109", f"no card for {cid}; POST /v2/journeys first", "api", "cid")
            v = self.cards[cid]
            if body["action"] == "change" and (not body.get("outcome") or not body.get("note")):
                raise d57.ZError("ZE-107", "$: missing 'outcome'; $: missing 'note'" if not body.get("outcome")
                                 else "$: missing 'note'", "api", "outcome" if not body.get("outcome") else "note")
            final = v["outcome"] if body["action"] == "confirm" else body["outcome"]
            v["review"] = {"action": "confirmed" if body["action"] == "confirm" else "changed", "reviewer": body["reviewer"],
                           "final": final, "ai_outcome": v["outcome"], "note": body.get("note")}
            st = self.store.get(cid)
            if st:
                J = st["journey"]
                J.gov.audit.append("decision", "decision_reviewed", "recruiter-console", st["ctx"].get("psn"), {
                    "ai": v["outcome"], "final": final, "action": v["review"]["action"],
                    "note_sha": sha(body.get("note") or "", 12)}, "2026-10-24T10:00:00")
            return v, []

        def v2_shortlist(self, body, rid):
            if rid not in d57.d56.REQUISITIONS:
                raise d57.ZError("ZE-106", f"requisition {rid!r} is not open", "api", "rid")
            sl = shortlist(list(self.cards.values()), rid, d57.d56.REQUISITIONS[rid]["title"])
            warn = [] if sl["rows"] else [{"code": "empty", "message": "no candidates run for this requisition yet"}]
            return sl, warn

        def v2_vocabulary(self, body):
            return {"stage": VOCABULARY["stage"], "final": VOCABULARY["final"], "meaning": VOCABULARY["meaning"],
                    "routes": [f"{m} {rx}" for m, rx, _ in self.ROUTES]}, []

        def v2_errors(self, body):
            return {"codes": error_catalogue(d57)}, []
    return ProductionAPI


def error_catalogue(d57):
    return [{"code": k, "http": v["http"], "kind": v["kind"], "retryable": v["retryable"], "title": v["title"],
             "audience": v.get("audience"), "user_message": v.get("user_message"), "next_step": v.get("next_step")}
            for k, v in sorted(d57.ERROR_CODES.items())]


# ---------------------------------------------------------------------------
# 9) The production system and the before / after verification
# ---------------------------------------------------------------------------
class ProductionSystem:
    def __init__(self, verbose=False):
        self.verbose = verbose
        t0 = time.perf_counter()
        self.d64 = day64()
        self.rv = self.d64.Review(verbose=False)
        self.env, self.P, self.d57, self.d63 = self.rv.env, self.rv.P, self.rv.d57, self.rv.d63
        self.d56 = self.env.d56
        self.enh = None
        self.view = RecruiterView(self.d57, self.d56, self.P)
        self.load_seconds = round(time.perf_counter() - t0, 1)
        self.fp0 = state_fingerprint(self)
        self.say(f"stack ready in {self.load_seconds} s ({BASE_RELEASE} + Day 60 patches)")

    def say(self, m):
        if self.verbose:
            print("  " + m, flush=True)

    def install(self, lines, groups=None):
        if self.enh is not None:
            self.enh.uninstall()
        self.enh = Enhancements(self, lines, groups).install()
        return self.enh

    def uninstall(self):
        if self.enh is not None:
            self.enh.uninstall()
            self.enh = None

    def api(self):
        return api_class(self.d57)(self.env.S, self.view)

    # -- runs ---------------------------------------------------------------------------------------
    def run_cohort56(self):
        """The 11 Day 56 candidates (calibration set + regression gate RG-5)."""
        J = self.env.journey()
        rows = {}
        for c in self.d56.COHORT:
            j = J.run(c)
            recs = {r.stage: r for r in j["records"]}
            hr = recs.get("hr")
            d = (recs["decision"].out or {}) if "decision" in recs else {}
            rows[c["id"]] = {"requisition": c["requisition"], "panel": dict(c["human"]),
                             "hr_native": hr.native if hr is not None and num(hr.native) else None,
                             "labels": {s: (recs[s].label if s in recs and isinstance(recs[s].label, str) else None)
                                        for s in JUDGED},
                             "final": d.get("category"), "rule": d.get("rule"), "fit": q(d.get("fit"), 1),
                             "integrity": d.get("integrity_level"), "view": j.get("view")}
        return rows

    def run_cohort63(self, ids=None):
        rv = self.rv
        rv.rec, rv.ctx, rv.seconds = {}, {}, {}
        rv.walkthrough(ids)
        return rv.rec

    def views63(self):
        return {cid: self.rv.ctx[cid].get("view65") for cid in self.rv.rec}


def snapshot_records(records):
    keep = {}
    for cid, r in records.items():
        st = r["stages"]
        keep[cid] = {"stages": {s: {k: st[s].get(k) for k in ("label", "score", "normalized", "status", "failed_checks",
                                                              "flags", "band", "bar", "demonstrated_level")}
                                for s in JUDGED + ["parse"]},
                     "decision": {k: st["decision"].get(k) for k in ("category", "rule", "fit", "fit_band", "confidence",
                                                                      "summary", "strengths", "concerns", "reason_codes",
                                                                      "integrity_level", "gates")},
                     "seconds": None}
    return keep


class Verifier:
    """Before / after on the same candidates with the Day 64 instruments (and view-based UX where the recruiter
    now reads the card instead of the engine fields)."""

    def __init__(self, system):
        self.S = system
        self.d64 = system.d64

    def accuracy(self):
        rv = self.S.rv
        oracle = self.d64.StageOracle(rv)
        acc = self.d64.AccuracyReview(rv, oracle).run()
        return {"stages": acc["stages"], "final": acc["final"], "calibration": acc["calibration"],
                "fit_gap": acc["fit_gap"]["all"], "shapley": acc["oracle"]["shapley"]["phi"],
                "oracle_all_stages": acc["oracle"]["shapley"]["v_all"],
                "residual_candidates": acc["oracle"]["residual_candidates"],
                "label_only": acc["oracle"]["label_only"], "technical_leniency": acc["technical_leniency"]}

    def checks(self, views=None):
        rv = self.S.rv
        ch = rv.checklist()
        by = ch["by_check"]
        if views:                                       # WC-D3 on what the recruiter reads (EN-10)
            bad = [cid for cid, v in views.items() if v and v["advice"] != ADVICE.get(v["outcome"])]
            by["WC-D3"] = dict(by["WC-D3"], applicable=len(views), passed=len(views) - len(bad), failed_candidates=bad,
                               examples=[], evaluated_on="recruiter card advice")
        return {k: {"passed": v["passed"], "applicable": v["applicable"], "failed": v["failed_candidates"],
                    "question": v["question"], "stage": v["stage"]} for k, v in by.items()}

    def probes(self):
        return [{k: p[k] for k in ("id", "item", "stage", "what", "observed", "reproduced", "verdict")}
                for p in self.d64.ProbeRunner(self.S.rv).run()]

    def ux_before(self):
        ux = self.d64.UXReview(self.S.rv).run()
        rv = self.S.rv
        by = {u["id"]: u for u in ux}
        n = len(rv.rec)
        holds = by["UX-07"]["detail"]["holds"]
        nsel = sum(1 for c in rv.rec if rv.rec[c]["stages"]["decision"]["category"] != "Selected")
        return {"jargon": round(by["UX-01"]["share"] * n), "n": n,
                "flesch_summary": by["UX-02"]["detail"]["summary_median"],
                "pending_terms": len(by["UX-03"]["detail"]["pending_terms"]),
                "pending_list": by["UX-03"]["detail"]["pending_terms"],
                "advice_contradictions": len(by["UX-04"]["detail"]["candidates"]),
                "no_reason": len(by["UX-05"]["detail"]["candidates"]), "not_selected": nsel,
                "overturned_high": by["UX-06"]["detail"]["high_confidence"], "overturned": by["UX-06"]["detail"]["overturned"],
                "holds": len(holds), "holds_no_next": len(by["UX-07"]["detail"]["no_next_step"]),
                "codes_no_next": round(by["UX-08"]["share"] * len(self.S.d57.ERROR_CODES)),
                "codes": len(self.S.d57.ERROR_CODES), "minutes_per_100": by["UX-10"]["detail"]["minutes_per_100"],
                "heuristics": [{k: u[k] for k in ("id", "title", "measure", "severity_0_4", "heuristic_name")} for u in ux]}

    def ux_after(self, views):
        rv, d64 = self.S.rv, self.d64
        ux = d64.UXReview(rv).run()
        by = {u["id"]: u for u in ux}
        n = len(views)
        texts = {cid: " ".join([v["summary"]] + v["strengths"] + v["concerns"] + v["checks"] + [v["next_step"]])
                 for cid, v in views.items()}
        jar = {cid: [name for name, rx in d64.JARGON if re.search(rx, t)] for cid, t in texts.items()}
        fl = [d64.flesch(v["summary"]) for v in views.values()]
        shown = set()
        for v in views.values():
            shown.add(v["outcome"])
            shown.update(r["status"] for r in v["rounds"])
        pend = sorted(t for t in shown if t in PENDING_TERMS or t in d64.PENDING_WORDS)
        contra = [cid for cid, v in views.items() if v["advice"] != ADVICE.get(v["outcome"])]
        not_sel = {cid: v for cid, v in views.items() if v["outcome"] != "Selected"}
        no_reason = [cid for cid, v in not_sel.items() if not v["decided_by"] or not d64._ROUND_WORDS.search(v["decided_by"])
                     or (v["audit"].get("integrity_level") in ("MEDIUM", "HIGH") and "integrity" not in v["summary"].lower())]
        over = [cid for cid, v in views.items() if v["outcome"] != rv.cand[cid]["expected"]["final"]]
        over_high = [cid for cid in over if views[cid]["confidence"]["band"] == "High"]
        holds = [cid for cid, v in views.items() if v["outcome"] == "Hold"]
        no_next = [cid for cid in holds if not d64.NEXT_STEP.search(views[cid]["next_step"])]
        codes = self.S.d57.ERROR_CODES
        no_hint = [k for k, v in codes.items() if not v.get("next_step")]
        return {"jargon": sum(1 for f in jar.values() if f), "jargon_detail": {k: v for k, v in jar.items() if v}, "n": n,
                "flesch_summary": q(statistics.median([x for x in fl if x is not None]), 1),
                "flesch_min": q(min(x for x in fl if x is not None), 1),
                "pending_terms": len(pend), "pending_list": pend, "advice_contradictions": len(contra),
                "no_reason": len(no_reason), "not_selected": len(not_sel), "overturned_high": len(over_high),
                "overturned": len(over), "holds": len(holds), "holds_no_next": len(no_next),
                "codes_no_next": len(no_hint), "codes": len(codes),
                "minutes_per_100": by["UX-10"]["detail"]["minutes_per_100"],
                "heuristics_engine_fields": [{k: u[k] for k in ("id", "title", "measure", "severity_0_4")} for u in ux]}

    def edge_cases(self):
        d57 = self.S.d57
        H = d57.Harness(self.S.P, d57.StableJourney, "after")
        out = {}
        for cid, area, title, expect, fn in d57.EDGE_CASES:
            try:
                ok, obs = fn(H)
            except Exception as e:
                ok, obs = False, f"harness crash {type(e).__name__}: {e}"
            out[cid] = {"area": area, "title": title, "passed": bool(ok), "observed": str(obs)[:160]}
        return out

    def gold47(self):
        P = self.S.P
        g = P.d47.evaluate_gold(P.scorer47)
        return {"agree": sum(r["grade"] == r["expected_grade"] for r in g["rows"]), "n": g["answers"]}

    def error_drill(self, api):
        d57 = self.S.d57
        big = "Name: Big File\n" + "x" * 2_100_000
        calls = [
            ("ED-01", "POST", "/v2/journeys", {}, None, "required field missing"),
            ("ED-02", "POST", "/v2/journeys", {"candidate_id": "NOPE-1"}, None, "unknown candidate"),
            ("ED-03", "POST", "/v2/journeys", {"candidate_id": "DS01", "refresh": "yes"}, None, "wrong type"),
            ("ED-04", "GET", "/v2/requisitions/REQ-XX/shortlist", None, None, "unknown requisition"),
            ("ED-05", "DELETE", "/v2/journeys", None, None, "method not allowed"),
            ("ED-06", "GET", "/v2/nowhere", None, None, "unknown route"),
            ("ED-07", "POST", "/v1/applications", {"candidate_id": "UP1", "requisition": "REQ-T01", "file_name": "cv.exe",
                                                   "resume_text": "Name: A\nSkills\nPython"}, None, "file type"),
            ("ED-08", "POST", "/v1/applications", {"candidate_id": "UP2", "requisition": "REQ-T01", "file_name": "cv.txt",
                                                   "resume_text": "   \n "}, None, "empty resume"),
            ("ED-09", "POST", "/v1/applications", {"candidate_id": "UP3", "requisition": "REQ-T01", "file_name": "cv.txt",
                                                   "resume_text": big}, None, "file too large"),
            ("ED-10", "POST", "/v1/applications", {"candidate_id": "UP4", "requisition": "REQ-ZZ", "file_name": "cv.txt",
                                                   "resume_text": "Name: A"}, None, "closed job"),
            ("ED-11", "POST", "/v2/candidates/DS05/review", {"action": "change", "reviewer": "RV-2"}, None,
             "change without outcome / note"),
            ("ED-12", "POST", "/v2/journeys", {"candidate_id": "DS01", "refresh": False}, {"Idempotency-Key": "ed12-key-0001"},
             "idempotency key reused with another body"),
            ("ED-13", "POST", "/v2/journeys", {"candidate_id": float("nan")}, None, "NaN in the body"),
        ]
        rows = []
        api.handle("POST", "/v2/journeys", {"candidate_id": "DS01"}, {"Idempotency-Key": "ed12-key-0001"})
        for eid, m, path, body, hdr, what in calls:
            status, env = api.handle(m, path, body, hdr)
            err = (env.get("errors") or [{}])[0]
            text = canon(env)
            rows.append({"id": eid, "case": what, "request": f"{m} {path}", "http": status, "code": err.get("code"),
                         "audience": err.get("audience"), "user_message": err.get("user_message"),
                         "next_step": err.get("next_step"), "details": err.get("details"),
                         "request_id": env.get("request_id"),
                         "ok": status >= 400 and bool(err.get("user_message")) and bool(err.get("next_step"))
                         and bool(env.get("request_id")) and "Traceback" not in text and ".py" not in text})
        return rows

    def fail_safe(self):
        """Inject an engine fault in the decision stage: the card must still say what happens next."""
        P = self.S.P
        had = "decide" in vars(P.engine)
        orig = vars(P.engine).get("decide")

        def broken(*a, **k):
            raise RuntimeError("injected engine fault")
        P.engine.decide = broken
        try:
            J = self.S.env.journey()
            j = J.run(self.S.d56.COHORT_BY_ID["DS01"])
        finally:
            if had:
                P.engine.decide = orig
            else:
                del P.engine.decide
        v = j.get("view") or {}
        return {"outcome": v.get("outcome"), "rule": v.get("audit", {}).get("rule"), "summary": v.get("summary"),
                "next_step": v.get("next_step"), "owner": v.get("owner"), "due_hours": v.get("due_hours"),
                "ok": v.get("outcome") == "Hold" and v.get("audit", {}).get("rule") == "R0" and bool(v.get("next_step"))
                and "Traceback" not in canon(v)}

    def view_guard(self):
        """Break the card builder: the decision must stand and a minimal card + ZE-500 incident appear."""
        view = self.S.view
        orig = RecruiterView.build

        def broken(self, j, J=None):
            raise ValueError("injected card fault")
        RecruiterView.build = broken
        try:
            J = self.S.env.journey()
            n0 = len(J.incidents.items)
            j = J.run(self.S.d56.COHORT_BY_ID["DS01"])
        finally:
            RecruiterView.build = orig
        dec = next(r for r in j["records"] if r.stage == "decision")
        v = j.get("view") or {}
        inc = J.incidents.items[n0:]
        return {"decision": dec.out.get("category"), "card_outcome": v.get("outcome"),
                "incident": inc[-1]["code"] if inc else None, "summary": v.get("summary"),
                "ok": dec.out.get("category") == v.get("outcome") and bool(inc) and inc[-1]["code"] == "ZE-500"}


def doctor(root=None):
    """Environment and loader checks; K-01 (Day 54 renamed file) is reported with its one-line fix."""
    root = root or find_root()
    old, new = os.path.join(root, *DAY54_OLD), os.path.join(root, *DAY54_NEW)
    checks = [{"check": "Day 64 module present", "ok": os.path.isfile(os.path.join(root, *DAY64)), "detail": "/".join(DAY64)}]
    k01 = os.path.isfile(old)
    checks.append({"check": "K-01 Day 54 output under its original name", "ok": k01,
                   "detail": ("present" if k01 else
                              f"missing: Day 55 loads '{DAY54_OLD[-1]}', the folder has '{DAY54_NEW[-1]}' "
                              f"({'present' if os.path.isfile(new) else 'also missing'}). Days 55-60 then fail when "
                              "run on their own; Days 61-65 work through the Day 61 alias."),
                   "fix": None if k01 else f'copy "{os.path.join(*DAY54_NEW)}" "{os.path.join(*DAY54_OLD)}"',
                   "needs": None if k01 else "the owner's OK (Day 65 never writes earlier days' folders)"})
    try:
        import sklearn  # noqa: F401
        sk = True
    except Exception:
        sk = False
    checks.append({"check": "scikit-learn installed (else stdlib stand-in)", "ok": sk, "detail": "optional"})
    checks.append({"check": "Python version", "ok": sys.version_info >= (3, 10), "detail": sys.version.split()[0]})
    return checks


# ---------------------------------------------------------------------------
# 10) Self-tests
# ---------------------------------------------------------------------------
SELFTESTS = []


def selftest_case(fn):
    SELFTESTS.append(fn)
    return fn


@selftest_case
def t_band_rule(ctx=None):
    ok = band(70.0) == "advance" and band(69.9) == "review" and band(50.0) == "review" and band(49.9) == "reject" \
        and band(None) is None and band(float("nan")) is None
    return ok, "70 advance / 69.9 review / 49.9 reject / None and NaN -> None"


@selftest_case
def t_line_fit(ctx=None):
    rows = [("a", 40, "reject"), ("b", 52, "review"), ("c", 58, "advance"), ("d", 61, "advance"), ("e", 54, "review")]
    f = HRLineFit().fit(rows)
    return f["agree"] == 5 and 40 < f["review"] <= 52 and 54 < f["advance"] <= 58, f"lines {f['review']} / {f['advance']}, {f['agree']}/5"


@selftest_case
def t_explain_validation(ctx=None):
    out = explain_validation("$: missing 'candidate_id'; $.refresh: expected boolean, got str; $: unexpected field 'x'")
    return out == ["Add the required field 'candidate_id'.", "'refresh' must be boolean (got str).",
                   "Remove the field 'x'; it is not part of this request."], " | ".join(out)


@selftest_case
def t_error_guide_complete(ctx=None):
    if ctx is None:
        return True, "skipped (needs the stack)"
    d57 = ctx.d57
    missing = [k for k in d57.ERROR_CODES if k not in ERROR_GUIDE]
    return not missing, f"{len(d57.ERROR_CODES)} codes, missing guide: {missing or 'none'}"


@selftest_case
def t_install_reversible(ctx=None):
    if ctx is None:
        return True, "skipped (needs the stack)"
    fp0 = state_fingerprint(ctx)
    e = Enhancements(ctx, {"review": 50.25, "advance": 55.15}).install()
    fp1 = state_fingerprint(ctx)
    hr_anchor = ctx.P.d51.normalize("hr", 55.15)
    e.uninstall()
    fp2 = state_fingerprint(ctx)
    return fp0 == fp2 != fp1 and abs(hr_anchor - 70.0) < 0.11, f"pristine {fp0[:8]} installed {fp1[:8]} restored {fp2[:8]}; " \
                                                               f"HR 55.15 -> NRS {hr_anchor}"


@selftest_case
def t_integrity_guard(ctx=None):
    if ctx is None:
        return True, "skipped (needs the stack)"
    d52 = ctx.P.d52
    o = {"decision": {"category": "REJECTED", "label": "Rejected", "decisive_rule": "R6", "automation": {}, "status": "x"},
         "explanation": {"reason_codes": [{"code": "R-SCORE", "text": "t"}]}, "rules_fired": [], "next_actions": [],
         "candidate_message": {}}
    a = guard_integrity(copy.deepcopy(o), {"level": "MEDIUM"}, d52)
    b = guard_integrity(copy.deepcopy(o), {"level": "LOW"}, d52)
    ok = a["decision"]["category"] == "HOLD_REVIEW" and a["decision"]["decisive_rule"] == "R1" \
        and a["explanation"]["reason_codes"][0]["code"] == INTEGRITY_CODE and b["decision"]["category"] == "REJECTED"
    return ok, f"MEDIUM -> {a['decision']['category']} {a['decision']['decisive_rule']}; LOW -> {b['decision']['category']}"


@selftest_case
def t_data_quality_guard(ctx=None):
    if ctx is None:
        return True, "skipped (needs the stack)"
    d52 = ctx.P.d52
    o = {"decision": {"category": "SELECTED", "label": "Selected", "decisive_rule": "R6", "automation": {}, "status": "x"},
         "explanation": {"reason_codes": [{"code": "S-SCORE", "text": "t"}]}, "rules_fired": [], "next_actions": [],
         "candidate_message": {}}
    a = guard_data_quality(copy.deepcopy(o), "P2", d52)
    b = guard_data_quality(copy.deepcopy(o), None, d52)
    h = copy.deepcopy(o)
    h["decision"]["category"] = "HOLD_REVIEW"
    c = guard_data_quality(h, "P2", d52)
    ok = a["decision"]["category"] == "HOLD_REVIEW" and a["decision"]["decisive_rule"] == "R2" \
        and a["explanation"]["reason_codes"][0]["code"] == DQ_CODE and b["decision"]["category"] == "SELECTED" \
        and "guard" not in c["decision"]
    return ok, f"unread -> {a['decision']['category']} {a['decision']['decisive_rule']}; read -> " \
               f"{b['decision']['category']}; an existing Hold is left alone"


@selftest_case
def t_card_plain(ctx=None):
    if ctx is None or not getattr(ctx, "_st_views", None):
        return True, "skipped (needs a run)"
    d64 = ctx.d64
    bad = {cid: [n for n, rx in d64.JARGON if re.search(rx, v["summary"] + " " + " ".join(v["strengths"] + v["concerns"]))]
           for cid, v in ctx._st_views.items()}
    bad = {k: v for k, v in bad.items() if v}
    errs = {cid: d57_validate(ctx, v, CARD_SCHEMA) for cid, v in ctx._st_views.items()}
    errs = {k: v for k, v in errs.items() if v}
    return not bad and not errs, f"{len(ctx._st_views)} cards; internal codes: {bad or 'none'}; schema errors: {errs or 'none'}"


@selftest_case
def t_decisions(ctx=None):
    if ctx is None or not getattr(ctx, "_st_views", None):
        return True, "skipped (needs a run)"
    v = ctx._st_views
    ok = v["DS05"]["audit"]["stage_labels"].get("technical") is not None and v["DS07"]["outcome"] == "Hold" \
        and v["DS07"]["audit"]["rule"] == "R1" and "integrity" in v["DS07"]["summary"].lower()
    return ok, f"DS05 {v['DS05']['outcome']} ({v['DS05']['audit']['rule']}); DS07 {v['DS07']['outcome']} ({v['DS07']['audit']['rule']})"


@selftest_case
def t_api_envelope(ctx=None):
    if ctx is None or not getattr(ctx, "_st_api", None):
        return True, "skipped (needs a run)"
    api = ctx._st_api
    s1, e1 = api.handle("GET", "/v2/candidates/DS07/card")
    s2, e2 = api.handle("POST", "/v2/journeys", {})
    s3, e3 = api.handle("GET", "/v1/health")
    err = e2["errors"][0]
    ok = s1 == 200 and e1["api_version"] == API_V2 and e1["data"]["candidate_id"] == "DS07" and s2 == 422 \
        and err.get("user_message") and err.get("next_step") and err.get("details") and e3["api_version"] == "v1"
    return bool(ok), f"card {s1} {e1['api_version']}; bad request {s2} {err.get('code')} '{(err.get('details') or [''])[0]}'; v1 kept"


def d57_validate(ctx, obj, schema):
    return ctx.d57.validate(obj, schema)


def run_selftests(ctx=None, verbose=True):
    rows = []
    for fn in SELFTESTS:
        try:
            ok, detail = fn(ctx)
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        rows.append({"test": fn.__name__, "ok": bool(ok), "detail": str(detail)[:200]})
        if verbose:
            print(f"  {'PASS' if ok else 'FAIL'} {fn.__name__}: {detail}")
    return rows


# ---------------------------------------------------------------------------
# 11) Build: before -> fit -> install -> after -> ablation -> gates -> polished outputs
# ---------------------------------------------------------------------------
def _stage_agree(rows56, labels_key="labels"):
    out = {}
    for s in JUDGED:
        pairs = [(r["panel"].get(s), r[labels_key].get(s)) for r in rows56.values() if r["panel"].get(s) and r[labels_key].get(s)]
        out[s] = {"agree": sum(a == b for a, b in pairs), "n": len(pairs)}
    return out


def build(path=None, write=True, verbose=True, ablation=True):
    t_start = time.perf_counter()
    S = ProductionSystem(verbose=verbose)
    V = Verifier(S)
    say = S.say

    # 1) before: release 1.1.0-stable as Day 64 reviewed it
    say("before: Day 56 cohort (11) on the release ...")
    r56_before = S.run_cohort56()
    say("before: Day 63 walkthrough (18) ...")
    t0 = time.perf_counter()
    S.run_cohort63()
    sec_before = round(time.perf_counter() - t0, 1)
    rec_before = snapshot_records(S.rv.rec)
    acc_before = V.accuracy()
    checks_before = V.checks()
    probes_before = V.probes()
    ux_before = V.ux_before()
    cons_before = label_consistency(S.rv.rec)
    codes_before = len([k for k, v in S.d57.ERROR_CODES.items() if not v.get("next_step")])
    say(f"before: final {acc_before['final']['agree']}/18, HR {acc_before['stages']['hr']['agree']}/18")

    # 2) HR lines fitted on the Day 56 cohort only, tested on Day 63
    fitter = HRLineFit()
    cal = [(cid, r["hr_native"], r["panel"]["hr"]) for cid, r in r56_before.items() if r["hr_native"] is not None and r["panel"].get("hr")]
    test = [(cid, rec_before[cid]["stages"]["hr"]["score"], S.rv.cand[cid]["expected"]["hr"]) for cid in rec_before
            if rec_before[cid]["stages"]["hr"]["score"] is not None and S.rv.cand[cid]["expected"].get("hr")]
    lines = fitter.fit(cal)
    loo = fitter.loo(cal)
    test_agree = fitter.agreement(test, lines["review"], lines["advance"])
    test_pairs = [(y, fitter.classify(x, lines["review"], lines["advance"])) for _, x, y in test]
    old_pairs = [(y, fitter.classify(x, 55.0, 70.0)) for _, x, y in test]
    calib = {"method": HRLineFit.__doc__.split("\n")[0] + " " + " ".join(l.strip() for l in HRLineFit.__doc__.split("\n")[1:]),
             "calibration_set": "Day 56 cohort E01-E11 (panel HR labels written before any run)",
             "test_set": "Day 63 DS01-DS18 (never used to fit)", "old_lines": HRLineFit.OLD,
             "lines": {"review": lines["review"], "advance": lines["advance"]},
             "anchors": HRLineFit.anchors(lines), "calibration_agree": f"{lines['agree']}/{lines['n']}",
             "calibration_old_agree": f"{fitter.agreement(cal, 55.0, 70.0)}/{len(cal)}",
             "margin_points": lines["margin"], "loo_agree": f"{loo['agree']}/{loo['n']}", "loo_rows": loo["rows"],
             "test_agree": f"{test_agree}/{len(test)}", "test_kappa": kappa(test_pairs, ("advance", "review", "reject")),
             "test_old_agree": f"{sum(a == b for a, b in old_pairs)}/{len(test)}",
             "test_old_kappa": kappa(old_pairs, ("advance", "review", "reject")),
             "sweep": fitter.sweep(cal, test, lines["review"]),
             "points": {"calibration": [{"candidate": c, "score": x, "panel": y} for c, x, y in cal],
                        "test": [{"candidate": c, "score": x, "panel": y} for c, x, y in test]}}
    say(f"HR lines: review {lines['review']} advance {lines['advance']} (Day 56 {lines['agree']}/{lines['n']}, "
        f"LOO {loo['agree']}/{loo['n']}; Day 63 {test_agree}/{len(test)})")

    # 3) ablation: each scoring enhancement alone (which candidate does each one move?)
    abl = {}
    if ablation:
        for en in SCORING_GROUPS:
            S.install(lines, groups={en, "EN-05"} if en == "EN-01" else {en})
            S.run_cohort63()
            abl[en] = {cid: S.rv.rec[cid]["stages"]["decision"]["category"] for cid in S.rv.rec}
            S.uninstall()
            say(f"ablation {en}: final {sum(abl[en][c] == S.rv.cand[c]['expected']['final'] for c in abl[en])}/18")

    # 4) after: everything installed
    enh = S.install(lines)
    manifest = enh.manifest()
    say("after: Day 56 cohort (11) ...")
    r56_after = S.run_cohort56()
    say("after: Day 63 walkthrough (18) ...")
    t0 = time.perf_counter()
    CARD_MS.clear()
    S.run_cohort63()
    sec_after = round(time.perf_counter() - t0, 1)
    card_ms = sorted(CARD_MS)
    card_p50 = q(statistics.median(card_ms), 1) if card_ms else None
    card_p95 = q(card_ms[min(len(card_ms) - 1, int(round(0.95 * (len(card_ms) - 1))))], 1) if card_ms else None
    rec_after = snapshot_records(S.rv.rec)
    views = S.views63()
    acc_after = V.accuracy()
    checks_after = V.checks(views)
    probes_after = V.probes()
    ux_after = V.ux_after(views)
    cons_after = label_consistency(S.rv.rec)
    say(f"after: final {acc_after['final']['agree']}/18, HR {acc_after['stages']['hr']['agree']}/18")

    # 5) release gates
    say("gates: Day 63 scenarios, Day 60 gateway parity, Day 57 edge cases, Day 47 gold, API v2 ...")
    scen = S.env.run_scenarios(base_records=S.rv.rec)
    try:
        replay = S.env.api_replay(S.rv.rec)
    except Exception as e:                              # parity is a gate, not a crash
        replay = {"error": f"{type(e).__name__}: {e}"}
    edges = V.edge_cases()
    gold = V.gold47()
    api = S.api()
    api_rows, cards_api = [], {}
    for cid in S.rv.ids:
        st, env = api.handle("POST", "/v2/journeys", {"candidate_id": cid})
        card = env.get("data") or {}
        cards_api[cid] = card
        api_rows.append({"candidate": cid, "http": st, "api_outcome": card.get("outcome"),
                         "in_process": rec_after[cid]["decision"]["category"],
                         "same": card.get("outcome") == rec_after[cid]["decision"]["category"]})
    sl_api = {}
    for rid in sorted({S.rv.cand[c]["requisition"] for c in S.rv.ids}):
        st, env = api.handle("GET", f"/v2/requisitions/{rid}/shortlist")
        sl_api[rid] = env["data"]
    rev1 = api.handle("POST", "/v2/candidates/DS07/review", {"action": "confirm", "reviewer": "RV-3 hiring manager"})
    rev2 = api.handle("POST", "/v2/candidates/DS14/review", {"action": "change", "reviewer": "RV-2 recruiter",
                                                               "outcome": "Selected",
                                                               "note": "HR answers were specific on the call; panel agrees"})
    drill = V.error_drill(api)
    fs = V.fail_safe()
    vg = V.view_guard()
    # determinism: the 18 again in the same process
    again = {}
    J = S.env.journey()
    for cid in S.rv.ids:
        j = J.run(S.d63.cohort_entry(S.rv.cand[cid]))
        again[cid] = sha(canon({k: j["view"][k] for k in ("outcome", "summary", "next_step", "rounds", "confidence")}))
    first = {cid: sha(canon({k: views[cid][k] for k in ("outcome", "summary", "next_step", "rounds", "confidence")}))
             for cid in views}
    determinism = {"same_cards": sum(first[c] == again[c] for c in first), "n": len(first)}

    # self-tests on the installed system (uses the cards and the API of this run)
    S._st_views, S._st_api = views, api
    sample_run = _sample_env(api, "DS07")                # samples captured while the release is installed
    sample_err = api.handle("POST", "/v2/journeys", {})[1]
    selftests = run_selftests(S, verbose=False)
    S.uninstall()
    restored = state_fingerprint(S) == S.fp0

    # 6) assemble
    cand = S.rv.cand
    rows = []
    for cid in S.rv.ids:
        b, a = rec_before[cid]["decision"], rec_after[cid]["decision"]
        moved_by = [en for en in abl if abl[en][cid] != b["category"]]
        rows.append({"candidate": cid, "requisition": cand[cid]["requisition"], "panel": cand[cid]["expected"]["final"],
                     "before": b["category"], "before_rule": b["rule"], "after": a["category"], "after_rule": a["rule"],
                     "fit_before": b["fit"], "fit_after": a["fit"], "agree_before": b["category"] == cand[cid]["expected"]["final"],
                     "agree_after": a["category"] == cand[cid]["expected"]["final"], "moved_by": moved_by,
                     "hr_before": rec_before[cid]["stages"]["hr"]["label"], "hr_after": rec_after[cid]["stages"]["hr"]["label"],
                     "hr_panel": cand[cid]["expected"].get("hr"), "confidence_band": views[cid]["confidence"]["band"],
                     "engine_confidence": a["confidence"]})
    rows56 = [{"candidate": cid, "requisition": r56_before[cid]["requisition"], "panel": r56_before[cid]["panel"]["final"],
               "before": r56_before[cid]["final"], "before_rule": r56_before[cid]["rule"], "after": r56_after[cid]["final"],
               "after_rule": r56_after[cid]["rule"], "hr_native": r56_before[cid]["hr_native"],
               "hr_before": r56_before[cid]["labels"]["hr"], "hr_after": r56_after[cid]["labels"]["hr"],
               "hr_panel": r56_before[cid]["panel"]["hr"],
               "confidence_band": (r56_after[cid]["view"] or {}).get("confidence", {}).get("band")} for cid in r56_before]
    agree56 = {"before": sum(r["before"] == r["panel"] for r in rows56), "after": sum(r["after"] == r["panel"] for r in rows56),
               "n": len(rows56)}
    integ_rejects = [r["candidate"] for r in rows if r["after"] == "Rejected" and rec_after[r["candidate"]]["decision"]["integrity_level"] in ("MEDIUM", "HIGH")] + \
                    [r["candidate"] for r in rows56 if r["after"] == "Rejected" and r56_after[r["candidate"]]["integrity"] in ("MEDIUM", "HIGH")]
    by_band = {}
    for r in rows + [dict(x, agree_after=x["after"] == x["panel"]) for x in rows56]:
        bnd = r["confidence_band"] or "-"
        by_band.setdefault(bnd, [0, 0])
        by_band[bnd][0] += 1
        by_band[bnd][1] += bool(r["agree_after"])
    conf_bands = {k: {"n": v[0], "agree": v[1], "agreement": pct(v[1], v[0])} for k, v in sorted(by_band.items())}
    pr_b = {p["id"]: p for p in probes_before}
    pr_a = {p["id"]: p for p in probes_after}
    scheduled = ["RC-11", "RC-12", "RC-13"]
    edge_pass = sum(e["passed"] for e in edges.values())
    scen_pass = sum(r["passed"] for r in scen)
    api_same = sum(r["same"] for r in api_rows)
    gw_same = replay.get("same_decision") if isinstance(replay, dict) else None
    gw_n = replay.get("candidates") if isinstance(replay, dict) else None
    gates = [
        {"id": "RG-1", "gate": "Probes of the Day 65 scheduled items pass (RC-11, RC-12, RC-13)",
         "result": ", ".join(f"{p} {'fixed' if not pr_a[p]['reproduced'] else 'still reproduced'}" for p in scheduled),
         "ok": all(not pr_a[p]["reproduced"] for p in scheduled)},
        {"id": "RG-2", "gate": "Day 57 standalone edge cases still pass with Day 65 installed",
         "result": f"{edge_pass}/{len(edges)}", "ok": edge_pass == len(edges)},
        {"id": "RG-3", "gate": "Day 47 gold set >= 31/32 (technical grading untouched)", "result": f"{gold['agree']}/{gold['n']}",
         "ok": gold["agree"] >= 31},
        {"id": "RG-4", "gate": "Day 63 scenarios 11/11; Day 60 gateway and API v2 give the in-process decision",
         "result": f"scenarios {scen_pass}/{len(scen)}; gateway {gw_same}/{gw_n}; v2 {api_same}/{len(api_rows)}",
         "ok": scen_pass == len(scen) and api_same == len(api_rows) and (gw_same == gw_n)},
        {"id": "RG-5", "gate": "Day 56 hold-out cohort not worse than 9/11", "result": f"{agree56['after']}/11 (before {agree56['before']}/11)",
         "ok": agree56["after"] >= 9},
        {"id": "RG-6", "gate": "Final agreement on the 18 improves; no Rejected with an integrity finding",
         "result": f"{acc_before['final']['agree']}/18 -> {acc_after['final']['agree']}/18; integrity rejects: {integ_rejects or 'none'}",
         "ok": acc_after["final"]["agree"] > acc_before["final"]["agree"] and not integ_rejects},
        {"id": "RG-7", "gate": "Recruiter text free of internal codes; <= 2 terms for 'a person decides'",
         "result": f"internal codes {ux_after['jargon']}/18; terms {ux_after['pending_list']}",
         "ok": ux_after["jargon"] == 0 and ux_after["pending_terms"] <= 2},
        {"id": "RG-8", "gate": "Same cards on a second run; install / uninstall leaves the release as it was",
         "result": f"{determinism['same_cards']}/{determinism['n']} identical; restored {restored}",
         "ok": determinism["same_cards"] == determinism["n"] and restored},
    ]
    metrics = [
        ("Final decision = panel (Day 63, 18)", f"{acc_before['final']['agree']}/18", f"{acc_after['final']['agree']}/18", ">= 12/18 by Day 68"),
        ("Final kappa (Day 63)", acc_before["final"]["kappa"], acc_after["final"]["kappa"], "-"),
        ("Final decision = panel (Day 56 hold-out, 11)", f"{agree56['before']}/11", f"{agree56['after']}/11", ">= 9/11"),
        ("HR stage agreement (Day 63)", f"{acc_before['stages']['hr']['agree']}/{acc_before['stages']['hr']['n']}",
         f"{acc_after['stages']['hr']['agree']}/{acc_after['stages']['hr']['n']}", ">= 12/18"),
        ("HR kappa (Day 63)", acc_before["stages"]["hr"]["kappa"], acc_after["stages"]["hr"]["kappa"], ">= 0.40"),
        ("Screening agreement", f"{acc_before['stages']['screening']['agree']}/{acc_before['stages']['screening']['n']}",
         f"{acc_after['stages']['screening']['agree']}/{acc_after['stages']['screening']['n']}", ">= 13/17"),
        ("Technical agreement", f"{acc_before['stages']['technical']['agree']}/{acc_before['stages']['technical']['n']}",
         f"{acc_after['stages']['technical']['agree']}/{acc_after['stages']['technical']['n']}", ">= 9/13"),
        ("Stage labels that disagree with their own score", cons_before["violations"], cons_after["violations"], "0"),
        ("Reviewer checks passed (WC-*)", f"{sum(v['passed'] for v in checks_before.values())}/{sum(v['applicable'] for v in checks_before.values())}",
         f"{sum(v['passed'] for v in checks_after.values())}/{sum(v['applicable'] for v in checks_after.values())}", "-"),
        ("Root-cause probes reproducing", f"{sum(p['reproduced'] for p in probes_before)}/{len(probes_before)}",
         f"{sum(p['reproduced'] for p in probes_after)}/{len(probes_after)}", "0 for scheduled"),
        ("Recruiter texts with internal codes", f"{ux_before['jargon']}/18", f"{ux_after['jargon']}/18", "0/18"),
        ("Flesch reading ease of the summary (median)", ux_before["flesch_summary"], ux_after["flesch_summary"], ">= 60"),
        ("Terms for 'a person decides'", ux_before["pending_terms"], ux_after["pending_terms"], "<= 2"),
        ("Advice contradicting the decision", ux_before["advice_contradictions"], ux_after["advice_contradictions"], "0"),
        ("Hold / Rejected without the deciding round", f"{ux_before['no_reason']}/{ux_before['not_selected']}",
         f"{ux_after['no_reason']}/{ux_after['not_selected']}", "0"),
        ("Holds without a next step", f"{ux_before['holds_no_next']}/{ux_before['holds']}", f"{ux_after['holds_no_next']}/{ux_after['holds']}", "0"),
        ("Overturned decisions shown as high confidence", f"{ux_before['overturned_high']}/{ux_before['overturned']}",
         f"{ux_after['overturned_high']}/{ux_after['overturned']}", "0"),
        ("Error codes without a next step", f"{codes_before}/{ux_before['codes']}", f"{ux_after['codes_no_next']}/{ux_after['codes']}", "0"),
        ("Recruiter minutes per 100 applications (holds + overrides)", ux_before["minutes_per_100"], ux_after["minutes_per_100"], "-"),
        ("Recruiter card build time per candidate (p50 / p95 ms)", "-", f"{card_p50} / {card_p95}", "< 100 ms"),
    ]
    reqs = sorted({cand[c]["requisition"] for c in S.rv.ids})
    cards = [views[c] for c in S.rv.ids]
    shortlists = [shortlist(cards, r, S.d56.REQUISITIONS[r]["title"]) for r in reqs]
    before_cards = {cid: {"category": rec_before[cid]["decision"]["category"], "rule": rec_before[cid]["decision"]["rule"],
                          "summary": rec_before[cid]["decision"]["summary"], "strengths": rec_before[cid]["decision"]["strengths"],
                          "concerns": rec_before[cid]["decision"]["concerns"], "fit_band": rec_before[cid]["decision"]["fit_band"],
                          "advice": S.P.d51.ADVICE.get((rec_before[cid]["decision"]["fit_band"] or "").replace("Provisional - ", "")),
                          "confidence": rec_before[cid]["decision"]["confidence"],
                          "labels": {s: rec_before[cid]["stages"][s]["label"] for s in JUDGED}} for cid in S.rv.ids}
    residual = acc_after["residual_candidates"]
    out = {
        "schema": REPORT_ID, "release": RELEASE, "base_release": BASE_RELEASE, "version": VERSION, "as_of": AS_OF,
        "generated_by": "production_ai_system.py",
        "builds_on": {"day64_module": _MOD.get("d64_sha"), "day64_plan": "internal_review_action_plan.json",
                      "aliases_used": list(S.env.L.ALIASES_USED)},
        "summary": {"enhancements": len(ENHANCEMENTS), "final_before": f"{acc_before['final']['agree']}/18",
                    "final_after": f"{acc_after['final']['agree']}/18", "kappa_before": acc_before["final"]["kappa"],
                    "kappa_after": acc_after["final"]["kappa"], "day56_before": f"{agree56['before']}/11",
                    "day56_after": f"{agree56['after']}/11", "hr_before": f"{acc_before['stages']['hr']['agree']}/18",
                    "hr_after": f"{acc_after['stages']['hr']['agree']}/18", "hr_lines": calib["lines"],
                    "gates_passed": f"{sum(g['ok'] for g in gates)}/{len(gates)}",
                    "selftests": f"{sum(t['ok'] for t in selftests)}/{len(selftests)}",
                    "cards": len(cards), "shortlists": len(shortlists), "error_codes_guided": f"{ux_after['codes'] - ux_after['codes_no_next']}/{ux_after['codes']}",
                    "oracle_upper_after": acc_after["oracle_all_stages"], "residual_after": residual},
        "deliverables": {"production_system": "production_ai_system.py (install over the release, API v2, --serve)",
                         "enhancement_report": "enhancement_report section of this file + Word report",
                         "polished_outputs": "polished_outputs section: recruiter cards, shortlists, messages, error catalogue, API samples"},
        "production_system": {
            "release": RELEASE, "base": BASE_RELEASE, "load_seconds": S.load_seconds,
            "walkthrough_seconds": {"before": sec_before, "after": sec_after,
                                    "note": "after runs with caches warmed by the ablation runs: not a speed comparison"},
            "loader": "Day 64 by path -> Day 63 -> Day 61 -> Day 60 -> Day 59 -> Day 57 -> Days 8-55",
            "enhancements": ENHANCEMENTS, "tasks": TASKS, "manifest": manifest,
            "score_scale": {"lines": LINES, "exceptions": LABEL_EXCEPTIONS,
                            "consistency_before": {"violations": cons_before["violations"],
                                                   "by_stage": {s: len(v["violations"]) for s, v in cons_before["by_stage"].items()},
                                                   "detail": {s: v["violations"] for s, v in cons_before["by_stage"].items() if v["violations"]}},
                            "consistency_after": {"violations": cons_after["violations"], "exceptions":
                                                  {s: v["exceptions"] for s, v in cons_after["by_stage"].items() if v["exceptions"]}}},
            "hr_calibration": calib,
            "requisition_floor": [{"candidate": c, "before": rec_before[c]["stages"]["technical"]["band"],
                                   "after": rec_after[c]["stages"]["technical"]["band"],
                                   "bar_after": rec_after[c]["stages"]["technical"]["bar"],
                                   "label_before": rec_before[c]["stages"]["technical"]["label"],
                                   "label_after": rec_after[c]["stages"]["technical"]["label"]}
                                  for c in S.rv.ids if rec_before[c]["stages"]["technical"]["band"] != rec_after[c]["stages"]["technical"]["band"]],
            "technical_unchanged": sum(1 for c in S.rv.ids if rec_before[c]["stages"]["technical"]["band"] == rec_after[c]["stages"]["technical"]["band"]
                                       and rec_before[c]["stages"]["technical"]["band"] is not None),
            "vocabulary": VOCABULARY, "next_steps": NEXT_STEP, "advice": ADVICE,
            "error_guide": error_catalogue_static(), "api_v2": {"routes": [f"{m} {rx}" for m, rx, _ in V2_ROUTES],
                                                               "request_schemas": V2_REQUEST_SCHEMAS, "card_schema": CARD_SCHEMA},
            "doctor": doctor(_MOD.get("root")),
        },
        "enhancement_report": {
            "metrics": [{"metric": m, "before": b, "after": a, "target": t} for m, b, a, t in metrics],
            "decisions": rows, "decisions_day56": rows56, "ablation": abl,
            "accuracy_before": acc_before, "accuracy_after": acc_after,
            "checks_before": checks_before, "checks_after": checks_after,
            "probes": [{"id": p, "item": pr_b[p]["item"], "what": pr_b[p]["what"], "before": pr_b[p]["reproduced"],
                        "after": pr_a[p]["reproduced"], "observed_before": pr_b[p]["observed"], "observed_after": pr_a[p]["observed"]}
                       for p in pr_b],
            "ux_before": ux_before, "ux_after": {k: v for k, v in ux_after.items() if k != "heuristics_engine_fields"},
            "confidence_bands": conf_bands, "gates": gates, "edge_cases": edges, "gold47": gold,
            "scenarios": [{"id": r["id"], "title": r["title"], "passed": r["passed"], "decision": r["decision"]} for r in scen],
            "gateway_parity": {"same": gw_same, "n": gw_n, "error": replay.get("error") if isinstance(replay, dict) else None},
            "api_parity": api_rows, "error_drill": drill, "fail_safe": fs, "view_guard": vg, "determinism": determinism,
            "selftests": selftests, "restored": restored,
            "remaining": {"residual_candidates": residual, "shapley_after": acc_after["shapley"],
                          "label_only_after": acc_after["label_only"],
                          "not_done_here": ["IM-07 parser layouts (DS02, DS09)", "IM-05 salary words", "IM-04 relocation phrasing",
                                            "IM-03 technical leniency", "IM-08 keyword stuffing", "IM-10 numeric calibration",
                                            "IM-16 review queue", "IM-17 cold start", "IM-18 / IM-19 machine-test timing",
                                            "IM-20 file copy (needs the owner's OK)"]},
        },
        "polished_outputs": {
            "cards": cards, "card_text": {v["candidate_id"]: render_card(v) for v in cards},
            "before_cards": before_cards, "shortlists": shortlists,
            "shortlist_text": {sl["requisition"]: render_shortlist(sl) for sl in shortlists},
            "candidate_messages": [{"candidate": v["candidate_id"], "outcome": v["outcome"], "send_after": v["candidate_message"]["send_after"],
                                    "text": v["candidate_message"]["text"]} for v in cards],
            "error_catalogue": error_catalogue_static(),
            "api_samples": {"run": {"request": "POST /v2/journeys {\"candidate_id\": \"DS07\"}", "response": sample_run},
                            "shortlist": {"request": "GET /v2/requisitions/REQ-T03/shortlist", "response": sl_api.get("REQ-T03")},
                            "review_confirm": {"request": "POST /v2/candidates/DS07/review", "status": rev1[0],
                                               "review": rev1[1]["data"]["review"] if rev1[1].get("data") else rev1[1]["errors"]},
                            "review_change": {"request": "POST /v2/candidates/DS14/review", "status": rev2[0],
                                              "review": rev2[1]["data"]["review"] if rev2[1].get("data") else rev2[1]["errors"]},
                            "error": {"request": "POST /v2/journeys {}", "response": sample_err}},
        },
        "build_seconds": round(time.perf_counter() - t_start, 1),
    }
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_65"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False, default=str)
        say(f"wrote {path} ({os.path.getsize(path) // 1024} KB) in {out['build_seconds']} s")
    return out


def _sample_env(api, cid):
    st, env = api.handle("GET", f"/v2/candidates/{cid}/card")
    return env


def error_catalogue_static():
    return [{"code": k, "audience": a, "user_message": um, "next_step": ns} for k, (a, um, ns) in sorted(ERROR_GUIDE.items())]


def _load_built():
    path = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_65"), OUT_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _lines_for_cli(S):
    built = _load_built()
    if built:
        return built["production_system"]["hr_calibration"]["lines"]
    S.say("no built JSON: fitting the HR lines on the Day 56 cohort first ...")
    r56 = S.run_cohort56()
    return HRLineFit().fit([(c, r["hr_native"], r["panel"]["hr"]) for c, r in r56.items() if r["hr_native"] is not None])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 65 production layer: enhancements, recruiter outputs, API v2")
    ap.add_argument("--card", metavar="CANDIDATE")
    ap.add_argument("--before", action="store_true", help="with --card: show release 1.1.0-stable")
    ap.add_argument("--shortlist", metavar="REQUISITION")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--api-demo", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8065)
    ap.add_argument("--export", metavar="DIR")
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.doctor:
            rows = doctor()
            for r in rows:
                print(f"  {'OK  ' if r['ok'] else 'WARN'} {r['check']}: {r['detail']}")
                if r.get("fix"):
                    print(f"       fix ({r['needs']}): {r['fix']}")
            return 0
        if a.errors:
            for e in error_catalogue_static():
                print(f"{e['code']}  [{e['audience']}]  {e['user_message']}\n         next: {e['next_step']}")
            return 0
        if a.compare:
            b = _load_built()
            if not b:
                print("run the full build first: python production_ai_system.py")
                return 1
            for m in b["enhancement_report"]["metrics"]:
                print(f"  {m['metric'][:56]:<56} {str(m['before']):>9} -> {str(m['after']):<9} target {m['target']}")
            for g in b["enhancement_report"]["gates"]:
                print(f"  {'PASS' if g['ok'] else 'FAIL'} {g['id']} {g['gate']}: {g['result']}")
            return 0
        if a.export:
            b = _load_built()
            if not b:
                print("run the full build first: python production_ai_system.py")
                return 1
            os.makedirs(a.export, exist_ok=True)
            po = b["polished_outputs"]
            export_html(po["cards"], po["shortlists"], os.path.join(a.export, "recruiter_console.html"))
            for cid, t in po["card_text"].items():
                with open(os.path.join(a.export, f"card_{cid}.txt"), "w", encoding="utf-8") as f:
                    f.write(t + "\n")
            with open(os.path.join(a.export, "shortlists.txt"), "w", encoding="utf-8") as f:
                f.write("\n\n".join(po["shortlist_text"].values()) + "\n")
            print(f"wrote {a.export}: recruiter_console.html, {len(po['card_text'])} cards, shortlists.txt")
            return 0
        if a.selftest:
            S = ProductionSystem(verbose=True)
            rows = run_selftests(S)
            lines = {"review": 50.25, "advance": 55.15}
            S.install(lines)
            S.run_cohort63(["DS05", "DS07", "DS01"])
            S._st_views = S.views63()
            S._st_api = S.api()
            for cid in ("DS07", "DS05", "DS01"):
                S._st_api.handle("POST", "/v2/journeys", {"candidate_id": cid})
            rows += run_selftests(S)
            S.uninstall()
            ok = all(r["ok"] for r in rows) and state_fingerprint(S) == S.fp0
            print(f"{sum(r['ok'] for r in rows)}/{len(rows)} checks passed; release restored: {state_fingerprint(S) == S.fp0}")
            return 0 if ok else 1
        if a.card or a.shortlist or a.calibrate or a.api_demo or a.serve:
            S = ProductionSystem(verbose=True)
            if a.calibrate:
                r56 = S.run_cohort56()
                cal = [(c, r["hr_native"], r["panel"]["hr"]) for c, r in r56.items() if r["hr_native"] is not None]
                f = HRLineFit()
                fit, loo = f.fit(cal), f.loo(cal)
                for c, x, y in sorted(cal, key=lambda t: t[1]):
                    print(f"  {c} HR {x:5.1f}  panel {y:<8} -> {f.classify(x, fit['review'], fit['advance'])}")
                print(f"lines: review {fit['review']}, advance {fit['advance']}; {fit['agree']}/{fit['n']} on Day 56 "
                      f"(old lines {f.agreement(cal, 55.0, 70.0)}/{len(cal)}); leave-one-out {loo['agree']}/{loo['n']}")
                return 0
            lines = _lines_for_cli(S)
            if a.card:
                if a.card not in S.rv.cand:
                    print(f"unknown candidate {a.card}; use DS01-DS18")
                    return 1
                if a.before:
                    S.run_cohort63([a.card])
                    S.say(S.rv.walkthrough_text(a.card))
                    d = S.rv.rec[a.card]["stages"]["decision"]
                    print(f"\n{BASE_RELEASE}: {d['category']} by {d['rule']}\n  {d['summary']}\n  + {d['strengths']}\n  - {d['concerns']}")
                    return 0
                S.install(lines)
                S.run_cohort63([a.card])
                print(render_card(S.views63()[a.card]))
                return 0
            if a.shortlist:
                ids = [c for c in S.rv.ids if S.rv.cand[c]["requisition"] == a.shortlist]
                if not ids:
                    print(f"no demo candidates for {a.shortlist}")
                    return 1
                S.install(lines)
                S.run_cohort63(ids)
                v = S.views63()
                print(render_shortlist(shortlist([v[c] for c in ids], a.shortlist, S.d56.REQUISITIONS[a.shortlist]["title"])))
                return 0
            S.install(lines)
            api = S.api()
            if a.api_demo:
                for m, p, body in (("POST", "/v2/journeys", {"candidate_id": "DS07"}), ("GET", "/v2/candidates/DS07/card", None),
                                   ("GET", "/v2/requisitions/REQ-T03/shortlist", None), ("POST", "/v2/journeys", {}),
                                   ("GET", "/v2/requisitions/REQ-XX/shortlist", None)):
                    st, env = api.handle(m, p, body)
                    print(f"\n{m} {p} -> {st}\n" + json.dumps(env, indent=1, ensure_ascii=False)[:1800])
                return 0
            S.d57.serve(api, a.port)
            return 0
        build(path=a.out, verbose=True, ablation=not a.no_ablation)
        return 0
    except SetupError as e:
        print(f"setup error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
