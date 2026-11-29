"""
Day 39 - Interview Summary Generator
====================================
Turns the AI analysis from Days 35-38 into recruiter-ready insight. Single-file
module covering the three Day 39 deliverables:

  1) AI interview report generator  -> SummaryGenerator
       loads the upstream outputs (Day 35 communication, Day 36 confidence and
       stress, Day 37 HR score report, Day 38 aptitude and scenario report),
       fuses them into facet scores with reliability and provenance, then
       derives:
         strengths / weaknesses      (StrengthWeaknessSelector)
         cultural fit indicators     (CultureFitAssessor, values-based)
         risk flags                  (RiskAssessor, taxonomy + severity)
         inconsistencies             (InconsistencyDetector: within interview,
                                      interview vs resume, cross-signal, and
                                      corroboration across modules)
         overall HR performance      (index, band, interval, recommendation)
       and writes a natural-language report (NarrativeGenerator) that is checked
       by NarrativeVerifier: every number must exist in the structured summary,
       every point must carry a citation, and banned terms are rejected.
  2) Sample HR summary reports      -> five demo bundles, JSON + Markdown
  3) Structured summary template    -> TEMPLATE (field spec), exported as JSON
                                       Schema + field guide + blank instance, and
                                       validate_summary() for every output

What this is NOT: it does not decide. Recommendations are "Advance",
"Human review", "Extend interview" or "Hold - human decision". Protected
attributes are never read, and "cultural fit" means alignment with stated work
values shown in job-relevant evidence, never similarity to the current team.

Pure standard library.

Usage
-----
  python interview_summary_generator.py                   # demo, prints one-pagers
  python interview_summary_generator.py --json out.json   # also save the JSON output
  python interview_summary_generator.py --md out_dir      # also save Markdown one-pagers
  python interview_summary_generator.py --selftest        # built-in checks
  python interview_summary_generator.py --template t.json # export the template only
  python interview_summary_generator.py --input b.json    # your own bundles
  python interview_summary_generator.py --root "path/to/zecpath-ai-hiring-platform"

Bundle format (list):
  [{"candidate": "CAND-3901", "role": {"title": "...", "level": "...", "type":
    "analytical|technical|customer_facing|non_technical"},
    "interview": {"date": "2026-09-24", "format": "AI HR interview"},
    "sources": {"day35": "CAND-3501", "day36": "CAND-3601",
                "day37": "CAND-3701", "day38": "CAND-3801"}}]
  Only "candidate" and sources.day37 are required; other sources are optional.

Exit codes: 0 success, 1 a self-test failed, 2 bad input / missing source file.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import re
import statistics
import sys
from datetime import date

VERSION = "1.0.0"
SUMMARY_SCHEMA_ID = "zecpath/interview-summary/1.0"
SOURCE_FILES = {
    "day35": (os.path.join("data", "interview_ai_data", "day_35"), "communication_score_samples.json", "candidates", None),
    "day36": (os.path.join("data", "interview_ai_data", "day_36"), "behavioral_signals_sample.json", "candidates", None),
    "day37": (os.path.join("data", "interview_ai_data", "day_37"), "hr_score_reports.json", "reports", "zecpath/hr-score-report/1.0"),
    "day38": (os.path.join("data", "interview_ai_data", "day_38"), "aptitude_reports.json", "reports", "zecpath/aptitude-report/1.0"),
}
SRC_TAG = {"day35": "D35", "day36": "D36", "day37": "D37", "day38": "D38"}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FACETS = {
    "relevance":            {"label": "Answer relevance", "group": "hr"},
    "communication":        {"label": "Communication", "group": "hr"},
    "confidence":           {"label": "Confidence and composure", "group": "hr"},
    "consistency":          {"label": "Consistency of facts", "group": "hr"},
    "logical_reasoning":    {"label": "Logical reasoning", "group": "cognitive"},
    "reasoning_clarity":    {"label": "Problem-solving clarity", "group": "cognitive"},
    "situational_judgment": {"label": "Situational judgment", "group": "cognitive"},
}
IMPORTANCE = {   # how much each facet matters when ranking strengths and weaknesses
    "default":         {"relevance": 1.0, "communication": 0.9, "confidence": 0.7, "consistency": 0.9,
                        "logical_reasoning": 0.8, "reasoning_clarity": 0.6, "situational_judgment": 0.9},
    "analytical":      {"relevance": 1.0, "communication": 0.8, "confidence": 0.6, "consistency": 0.9,
                        "logical_reasoning": 1.0, "reasoning_clarity": 0.8, "situational_judgment": 0.8},
    "technical":       {"relevance": 1.0, "communication": 0.7, "confidence": 0.6, "consistency": 0.9,
                        "logical_reasoning": 1.0, "reasoning_clarity": 0.8, "situational_judgment": 0.7},
    "customer_facing": {"relevance": 0.9, "communication": 1.0, "confidence": 0.8, "consistency": 0.9,
                        "logical_reasoning": 0.6, "reasoning_clarity": 0.5, "situational_judgment": 1.0},
}
THRESH = {"strength": 75.0, "weakness": 55.0, "min_reliability": 0.5, "max_points": 4}
BANDS = [(80, "Strong"), (65, "Good"), (50, "Borderline"), (0, "Weak")]
OVERALL_WEIGHTS = {"hr": 0.60, "cognitive": 0.40}   # Day 37 HR score vs Day 38 combined index
DECISION = {"advance_lower": 65.0, "hold_upper": 45.0, "min_evidence_reliability": 0.60}
RECOMMENDATIONS = ["Advance", "Human review", "Extend interview", "Hold - human decision"]
SEVERITIES = ["critical", "high", "medium", "low"]
RISK_CATEGORIES = ["conduct", "integrity", "judgment", "performance", "data_consistency",
                   "evidence_quality", "assessment_validity", "availability"]
INCONSISTENCY_TYPES = ["within_interview", "interview_vs_resume", "cross_signal", "measurement"]
VALUES = [
    ("collaboration", "Collaboration and teamwork"),
    ("integrity", "Integrity and honesty"),
    ("ownership", "Ownership and accountability"),
    ("respect", "Respectful communication"),
    ("learning", "Learning orientation"),
    ("customer_focus", "Customer focus"),
]
FIT_LEVELS = ["Aligned", "Partly aligned", "Concern", "Not assessed"]
PROTECTED = {"name", "gender", "sex", "age", "dob", "photo", "accent", "nationality", "religion",
             "caste", "ethnicity", "race", "marital_status", "disability", "institution", "college"}
BANNED_TERMS = re.compile(
    r"\b(gender|female|male|age[sd]?\b|young|old|religio\w*|caste|married|pregnan\w*|accent|"
    r"nationality|ethnic\w*|race|disab\w*|lazy|dishonest|liar|lying|arrogant|stupid|"
    r"one of us|like us|our kind)\b", re.I)
FIT_POLICY = ("Cultural fit = alignment with stated work values (collaboration, integrity, ownership, "
              "respect, learning, customer focus) shown in job-relevant answers and scenarios. It is "
              "never similarity to the current team, and never uses background, accent, hobbies or "
              "any protected attribute. Indicators are reported separately; there is no single fit score.")


def clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def band_of(score):
    for cut, lab in BANDS:
        if score >= cut:
            return lab
    return "Weak"


def pretty(qtype):
    return (qtype or "").replace("_", " ")


def r0(x):
    return None if x is None else int(round(x))


# ---------------------------------------------------------------------------
# Source loading (adapters for the Day 35-38 output files)
# ---------------------------------------------------------------------------
class SourceError(ValueError):
    pass


class SourceCatalog:
    """Loads each upstream output file once and indexes it by candidate id."""

    def __init__(self, root):
        self.root = root
        self.data, self.index, self.fingerprints, self.paths = {}, {}, {}, {}
        for key, (folder, fname, coll, schema) in SOURCE_FILES.items():
            path = os.path.join(root, folder, fname)
            self.paths[key] = path
            if not os.path.exists(path):
                continue
            with open(path, "rb") as fh:
                raw = fh.read()
            self.fingerprints[key] = hashlib.sha256(raw).hexdigest()[:12]
            doc = json.loads(raw.decode("utf-8"))
            rows = doc.get(coll, [])
            for r in rows:
                if schema and r.get("schema") != schema:
                    raise SourceError(f"{path}: record {r.get('candidate')} has schema "
                                      f"{r.get('schema')}, expected {schema}")
            self.data[key] = doc
            self.index[key] = {r["candidate"]: r for r in rows}

    def get(self, key, cid):
        if cid is None:
            return None
        if key not in self.index:
            raise SourceError(f"source file for {key} not found at {self.paths[key]}")
        if cid not in self.index[key]:
            raise SourceError(f"{key}: candidate {cid} not found")
        return self.index[key][cid]

    def describe(self):
        return {k: {"file": os.path.relpath(self.paths[k], self.root),
                    "fingerprint": self.fingerprints.get(k), "records": len(self.index.get(k, {}))}
                for k in SOURCE_FILES}


def strip_protected(obj):
    if isinstance(obj, dict):
        return {k: strip_protected(v) for k, v in obj.items() if k not in PROTECTED}
    if isinstance(obj, list):
        return [strip_protected(v) for v in obj]
    return obj


def ev(source, ref, text):
    return {"source": SRC_TAG.get(source, source), "ref": ref, "text": text}


# ---------------------------------------------------------------------------
# Evidence fusion: facet scores with reliability and provenance
# ---------------------------------------------------------------------------
class EvidenceFuser:
    """One score per facet. When two modules measure the same thing (Day 35 vs
    Day 37 communication, Day 36 vs Day 37 confidence) the specialist module is
    used and the other one is kept as corroboration."""

    def fuse(self, src):
        d35, d36, d37, d38 = (src.get(k) for k in ("day35", "day36", "day37", "day38"))
        f = {}
        rel37 = d37["evidence"]["evidence_reliability"]
        bd = {b["parameter"]: b for b in d37["breakdown"]}
        qs = [q for q in d37["questions"] if not q.get("is_followup")]
        best = max(qs, key=lambda q: q["relevance"])
        worst = min(qs, key=lambda q: q["relevance"])
        f["relevance"] = self._facet("relevance", bd["relevance"]["score"], rel37, ["day37"],
                                     {"best_q": best["id"], "best_type": pretty(best["question_type"]),
                                      "best_relevance": r0(best["relevance"]),
                                      "best_elements": best["elements_found"][:3],
                                      "worst_q": worst["id"], "worst_type": pretty(worst["question_type"]),
                                      "worst_relevance": r0(worst["relevance"]),
                                      "worst_missing": worst["elements_missing"][:3],
                                      "answers": d37["evidence"]["answers"]},
                                     [ev("day37", best["id"], f"best answer: {pretty(best['question_type'])}, "
                                                              f"relevance {r0(best['relevance'])}"),
                                      ev("day37", worst["id"], f"weakest answer: {pretty(worst['question_type'])}, "
                                                               f"relevance {r0(worst['relevance'])}")])
        if bd["consistency"].get("assessable", True):
            cd = d37["consistency_detail"]
            f["consistency"] = self._facet("consistency", bd["consistency"]["score"], rel37, ["day37"],
                                           {"conflicts": len(cd["conflicts"]),
                                            "resume_mismatches": len(cd["profile_mismatches"])},
                                           [ev("day37", "consistency", f"{len(cd['conflicts'])} conflicting "
                                               f"fact(s), {len(cd['profile_mismatches'])} resume mismatch(es)")])
        comm37, conf37 = bd["communication"]["score"], bd["confidence"]["score"]
        proxy37 = {k: "proxy" in (bd[k].get("source") or []) for k in ("communication", "confidence")}
        if d35:
            f["communication"] = self._facet(
                "communication", d35["overall_score"], d35.get("evidence_reliability", 1.0), ["day35"],
                {"components": {k: r0(v) for k, v in d35["component_scores"].items() if v is not None},
                 "d37_value": r0(comm37), "band": d35["band"],
                 "top_strength": (d35["strengths"] or [None])[0],
                 "top_development": (d35["development_areas"] or [None])[0]},
                [ev("day35", "overall", f"communication {r0(d35['overall_score'])} ({d35['band']})")]
                + [ev("day35", "strength", s) for s in d35["strengths"][:2]]
                + [ev("day35", "development", s) for s in d35["development_areas"][:2]])
            if abs(d35["overall_score"] - comm37) <= 10:
                f["communication"]["sources"].append("day37")
        else:
            f["communication"] = self._facet("communication", comm37, rel37 * (0.6 if proxy37["communication"] else 1),
                                             ["day37"], {"proxy": proxy37["communication"]},
                                             [ev("day37", "communication", f"communication {r0(comm37)}"
                                                 + (" (proxy)" if proxy37["communication"] else ""))])
        if d36:
            comp = d36["components"]
            f["confidence"] = self._facet(
                "confidence", d36["behavioral_confidence"], min(1.0, d36["baseline"]["answers"] / 4), ["day36"],
                {"components": {k: r0(v) for k, v in comp.items()}, "d37_value": r0(conf37),
                 "stress_level": d36["stress"]["level"],
                 "lowest_component": min(comp, key=comp.get), "highest_component": max(comp, key=comp.get)},
                [ev("day36", "overall", f"behavioural confidence {r0(d36['behavioral_confidence'])} ({d36['band']})")]
                + [ev("day36", "observation", o) for o in d36.get("observations", [])[:1] if "ask -" not in o])
            if abs(d36["behavioral_confidence"] - conf37) <= 10:
                f["confidence"]["sources"].append("day37")
        else:
            f["confidence"] = self._facet("confidence", conf37, rel37 * (0.6 if proxy37["confidence"] else 1),
                                          ["day37"], {"proxy": proxy37["confidence"]},
                                          [ev("day37", "confidence", f"confidence {r0(conf37)}"
                                              + (" (proxy)" if proxy37["confidence"] else ""))])
        if d38:
            lr, sj = d38["logical_reasoning"], d38["situational_judgment"]
            pc = d38.get("problem_solving_clarity") or {}
            integ = d38["day37_integration"]["parameters"]
            if lr.get("score") is not None:
                f["logical_reasoning"] = self._facet(
                    "logical_reasoning", lr["score"], integ["logical_reasoning"]["reliability"], ["day38"],
                    {"correct": lr["accuracy"]["correct"], "of": lr["accuracy"]["of"],
                     "interval_90": [r0(x) for x in lr["interval_90"]],
                     "process": r0(lr["reasoning_process"]),
                     "gap_accuracy_vs_graded": round(lr["theta_accuracy_only"] - lr["theta"], 2)},
                    [ev("day38", r["item_id"], f"{'correct' if r['correct'] else 'wrong'}"
                        + (f", {r['misconception']}" if r.get("misconception") else "")
                        + (", slip" if "method_sound_result_wrong" in r["flags"] else ""))
                     for r in lr["items"][:6]])
                f["reasoning_clarity"] = self._facet(
                    "reasoning_clarity", pc["score"], integ["logical_reasoning"]["reliability"], ["day38"],
                    {"level": pc["level"], "unsupported": pc["indicators"]["unsupported_answers"],
                     "multiple_answers": pc["indicators"]["multiple_answers"]},
                    [ev("day38", "clarity", f"problem-solving clarity {r0(pc['score'])} ({pc['level']})")])
            if sj.get("score") is not None:
                comps = sj["competencies"]
                bestc = max(comps, key=comps.get)
                worstc = min(comps, key=comps.get)
                f["situational_judgment"] = self._facet(
                    "situational_judgment", sj["score"], integ["situational_judgment"]["reliability"], ["day38"],
                    {"competencies": {k: r0(v) for k, v in comps.items()},
                     "best_competency": pretty(bestc), "best_competency_score": r0(comps[bestc]),
                     "worst_competency": pretty(worstc), "worst_competency_score": r0(comps[worstc])},
                    [ev("day38", s["scenario_id"], f"{pretty(s['competency'])}: {r0(s['score'])} (level {s['level']})")
                     for s in sj["scenarios"]])
        return f

    @staticmethod
    def _facet(fid, score, reliability, sources, data, evidence):
        return {"facet": fid, "label": FACETS[fid]["label"], "group": FACETS[fid]["group"],
                "score": r0(score), "score_exact": round(score, 1), "reliability": round(reliability, 2),
                "sources": list(sources), "band": band_of(score), "data": data, "evidence": evidence}


# ---------------------------------------------------------------------------
# Strengths and weaknesses
# ---------------------------------------------------------------------------
def _join(xs):
    xs = [x for x in xs if x]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


def strength_text(f):
    d, s = f["data"], f["score"]
    t = {
        "relevance": f"Answers stayed on the question (relevance {s}/100); the best, {d.get('best_q')} "
                     f"({d.get('best_type')}), covered {_join(d.get('best_elements', []))}",
        "communication": f"Communicates clearly (communication {s}/100)"
                         + (f"; {d['top_strength'][0].lower() + d['top_strength'][1:]}" if d.get("top_strength") else ""),
        "confidence": f"Speaks with composure and conviction (confidence {s}/100)"
                      + (f", stress level {d['stress_level'].lower()}" if d.get("stress_level") else ""),
        "consistency": f"Facts stayed consistent across answers and with the resume (consistency {s}/100)",
        "logical_reasoning": f"Solves unfamiliar reasoning problems well: {d.get('correct')}/{d.get('of')} "
                             f"correct, reasoning score {s}/100",
        "reasoning_clarity": f"Shows working step by step, easy to follow (problem-solving clarity {s}/100)",
        "situational_judgment": f"Sound judgment in workplace scenarios (situational judgment {s}/100), "
                                f"strongest on {d.get('best_competency')} ({d.get('best_competency_score')})",
    }[f["facet"]]
    return t


def weakness_text(f):
    d, s = f["data"], f["score"]
    t = {
        "relevance": f"Answers often drifted from the question (relevance {s}/100); {d.get('worst_q')} "
                     f"({d.get('worst_type')}) scored {d.get('worst_relevance')}"
                     + (f" and missed {_join(d.get('worst_missing', []))}" if d.get("worst_missing") else ""),
        "communication": f"Communication needs development (communication {s}/100)"
                         + (f"; advice: {d['top_development'][0].lower() + d['top_development'][1:]}"
                            if d.get("top_development") else ""),
        "confidence": f"Delivery was hesitant (confidence {s}/100)"
                      + (f"; lowest component {d['lowest_component']} "
                         f"({d['components'][d['lowest_component']]})" if d.get("lowest_component") else ""),
        "consistency": f"Some facts changed between answers or differ from the resume (consistency {s}/100); "
                       f"see inconsistencies",
        "logical_reasoning": f"Reasoning problems were difficult: {d.get('correct')}/{d.get('of')} correct, "
                             f"reasoning score {s}/100",
        "reasoning_clarity": f"Reasoning was hard to follow or not said aloud (problem-solving clarity {s}/100)",
        "situational_judgment": f"Scenario answers missed key actions (situational judgment {s}/100), "
                                f"weakest on {d.get('worst_competency')} ({d.get('worst_competency_score')})",
    }[f["facet"]]
    return t


class StrengthWeaknessSelector:
    """Strength: score >= 75. Weakness: score < 55. Ranked by distance from the
    threshold x role importance x sqrt(reliability); at most 4 of each.
    Unreliable facets (reliability < 0.5) are never listed."""

    def select(self, facets, role_type):
        imp = IMPORTANCE.get(role_type, IMPORTANCE["default"])
        S, W = [], []
        for f in facets.values():
            if f["reliability"] < THRESH["min_reliability"]:
                continue
            w = imp.get(f["facet"], 0.7) * math.sqrt(f["reliability"])
            if f["score_exact"] >= THRESH["strength"]:
                S.append(((f["score_exact"] - 70) * w, f))
            elif f["score_exact"] < THRESH["weakness"]:
                W.append(((60 - f["score_exact"]) * w, f))
        S.sort(key=lambda x: -x[0])
        W.sort(key=lambda x: -x[0])
        return ([self._point(f, strength_text(f), sal) for sal, f in S[:THRESH["max_points"]]],
                [self._point(f, weakness_text(f), sal) for sal, f in W[:THRESH["max_points"]]])

    @staticmethod
    def _point(f, statement, salience):
        cites = sorted({SRC_TAG[s] for s in f["sources"]})
        return {"facet": f["facet"], "title": f["label"], "statement": statement, "score": f["score"],
                "reliability": f["reliability"], "salience": round(salience, 1),
                "sources": cites, "corroborated": len(cites) > 1, "evidence": f["evidence"][:3]}


# ---------------------------------------------------------------------------
# Cultural fit indicators (values-based)
# ---------------------------------------------------------------------------
class CultureFitAssessor:
    def assess(self, src, role_type):
        d36, d37, d38 = src.get("day36"), src["day37"], src.get("day38")
        qs = d37["questions"]
        sj = (d38 or {}).get("situational_judgment") or {}
        comps = sj.get("competencies") or {}
        scen = {s["competency"]: s for s in sj.get("scenarios", [])}
        sjt_flags = [(s["scenario_id"], f) for s in sj.get("scenarios", []) for f in s["flags"]]
        tone = (d36 or {}).get("sentiment", {}).get("tone_flags", []) if d36 else []
        sig = {v: [] for v, _ in VALUES}     # (score 0-100, weight, evidence)
        neg = {v: [] for v, _ in VALUES}     # (severity text, evidence)

        team_q = [q for q in qs if q["question_type"] == "teamwork_culture_fit"]
        if team_q:
            m = statistics.mean(q["relevance"] for q in team_q)
            sig["collaboration"].append((m, 1.0, ev("day37", ",".join(q["id"] for q in team_q),
                                                    f"teamwork answers relevance {r0(m)}")))
        if "teamwork_conflict" in comps:
            s = scen["teamwork_conflict"]
            sig["collaboration"].append((comps["teamwork_conflict"], 1.0,
                                         ev("day38", s["scenario_id"], f"conflict scenario {r0(s['score'])} (level {s['level']})")))
        for sid, f in sjt_flags:
            if f["id"] in ("blame", "unilateral", "complain_up", "hostile"):
                neg["collaboration"].append(("medium", ev("day38", sid, f"{f['label']}: {f.get('evidence') or ''}".strip())))
            if f["id"] in ("blame", "hostile", "accuse"):
                neg["respect"].append(("medium", ev("day38", sid, f["label"])))
            if f["critical"] and f["id"] in ("ignore", "hide"):
                neg["integrity"].append(("critical", ev("day38", sid, f"{f['label']}: {f.get('evidence') or ''}".strip())))
                neg["ownership"].append(("critical", ev("day38", sid, f["label"])))
        if "integrity" in comps:
            s = scen["integrity"]
            sig["integrity"].append((comps["integrity"], 1.0, ev("day38", s["scenario_id"],
                                                                  f"integrity scenario {r0(s['score'])} (level {s['level']})")))
        for c in ("prioritisation_judgment", "ownership"):
            if c in comps:
                s = scen[c]
                sig["ownership"].append((comps[c], 1.0, ev("day38", s["scenario_id"],
                                                           f"{pretty(c)} scenario {r0(s['score'])} (level {s['level']})")))
        if "customer_focus" in comps:
            s = scen["customer_focus"]
            sig["customer_focus"].append((comps["customer_focus"], 1.0,
                                          ev("day38", s["scenario_id"], f"customer scenario {r0(s['score'])}")))
        sw = [q for q in qs if q["question_type"] == "strengths_weaknesses"]
        for q in sw:
            has = "improvement action" in q["elements_found"]
            sig["learning"].append((80.0 if has else 40.0, 0.8,
                                    ev("day37", q["id"], "names an improvement action" if has
                                       else "no improvement action for the weakness")))
            if "weakness named" in q["elements_found"]:
                sig["ownership"].append((75.0, 0.5, ev("day37", q["id"], "names own weakness")))
        goals = [q for q in qs if q["question_type"] == "career_goals"]
        if goals:
            m = statistics.mean(q["relevance"] for q in goals)
            sig["learning"].append((m, 0.6, ev("day37", goals[0]["id"], f"career goals relevance {r0(m)}")))
        if d36:
            if tone:
                refs = ",".join(re.findall(r"\((Q\d+)\)", " ".join(tone)))
                neg["respect"].append(("medium", ev("day36", refs, f"{len(tone)} answer(s) negative about others")))
                neg["collaboration"].append(("low", ev("day36", refs, "negative tone about colleagues")))
            else:
                sig["respect"].append((75.0, 0.5, ev("day36", "sentiment",
                                                     f"no negative tone about others ({d36['sentiment']['label']})")))

        out = []
        for v, label in VALUES:
            pos, bad = sig[v], neg[v]
            if not pos and not bad:
                out.append({"value": v, "label": label, "level": "Not assessed", "score": None,
                            "confidence": "None", "evidence": [],
                            "note": "no job-relevant evidence in this interview"})
                continue
            score = (sum(s * w for s, w, _ in pos) / sum(w for _, w, _ in pos)) if pos else 50.0
            score -= sum({"low": 5, "medium": 15, "high": 25}.get(sev, 0) for sev, _ in bad)
            if any(sev == "critical" for sev, _ in bad):
                score = min(score, 30.0)
            score = clamp(score)
            level = "Aligned" if score >= 70 else "Partly aligned" if score >= 50 else "Concern"
            note = None
            if level == "Concern" and not bad:
                # a low score from a brief or off-topic answer is missing evidence, not a values problem
                level, note = "Partly aligned", "low scores but no negative behaviour: probe, do not penalise"
            srcs = {e["source"] for _, _, e in pos} | {e["source"] for _, e in bad}
            conf = "High" if len(srcs) >= 2 and len(pos) + len(bad) >= 3 else "Medium" if len(srcs) >= 2 or len(pos) >= 2 else "Low"
            item = {"value": v, "label": label, "level": level, "score": r0(score), "confidence": conf,
                    "evidence": [e for _, _, e in pos] + [e for _, e in bad]}
            if note:
                item["note"] = note
            out.append(item)
        return out


# ---------------------------------------------------------------------------
# Risk flags
# ---------------------------------------------------------------------------
class RiskAssessor:
    """Collects risk signals from every module, maps them to one taxonomy and
    merges duplicates. A risk is a reason to look closer, not a verdict."""

    def assess(self, src, facets):
        d35, d36, d37, d38 = (src.get(k) for k in ("day35", "day36", "day37", "day38"))
        risks = []

        def add(cat, sev, statement, evidence, action, key=None):
            key = key or statement
            for r in risks:
                if r["_key"] == key:
                    r["evidence"] += evidence
                    r["sources"] = sorted(set(r["sources"]) | {e["source"] for e in evidence})
                    r["severity"] = min(r["severity"], sev, key=SEVERITIES.index)
                    return
            risks.append({"_key": key, "category": cat, "severity": sev, "statement": statement,
                          "evidence": evidence, "sources": sorted({e["source"] for e in evidence}),
                          "action": action})

        if d38:
            for s in d38["situational_judgment"].get("scenarios", []):
                for f in s["flags"]:
                    if f["critical"]:
                        cat = "integrity" if f["id"] in ("ignore", "hide") else "conduct"
                        add(cat, "critical", f"{f['label']} in the {pretty(s['competency'])} scenario",
                            [ev("day38", s["scenario_id"], f.get("evidence") or f["label"])],
                            "A person must read the scenario transcript before any decision.")
                other = [f for f in s["flags"] if not f["critical"]]
                if other:
                    judg = all(f["id"] in ("premature_escalation", "decides_before_assessing",
                                           "escalates_before_verifying") for f in other)
                    add("judgment" if judg else "conduct", "medium",
                        f"{_join([other[0]['label']] + [f['label'].lower() for f in other[1:]])} "
                        f"in the {pretty(s['competency'])} scenario",
                        [ev("day38", s["scenario_id"], f.get("evidence") or f["label"]) for f in other[:2]],
                        "Explore with a behavioural follow-up question.")
        for fl in d37.get("flags", []):
            if fl.startswith("Clarify"):
                continue                       # reported as an inconsistency
            if fl.startswith("Consistency below"):
                add("data_consistency", "high", "Factual inconsistencies need clarification",
                    [ev("day37", "flags", fl)],
                    "Ask the clarification questions listed below; do not treat this as dishonesty.",
                    key="consistency")
            elif "below floor" in fl or "below the floor" in fl:
                add("performance", "high", fl, [ev("day37", "flags", fl)],
                    "Check the answers behind this parameter; a strong other parameter cannot compensate.")
            elif "Evidence reliability" in fl:
                add("evidence_quality", "medium", "Too little interview evidence for a reliable score",
                    [ev("day37", "evidence", fl)], "Extend the interview with the missing question types.",
                    key="evidence")
            elif "Proxy signals" in fl:
                add("assessment_validity", "low", "Communication or confidence came from proxy estimates",
                    [ev("day37", "breakdown", fl)], "Re-run the Day 35/36 analysers on the audio.")
            else:
                add("performance", "low", fl, [ev("day37", "flags", fl)], "Review.")
        if d37["consistency_detail"]["conflicts"] or d37["consistency_detail"]["profile_mismatches"]:
            n = len(d37["consistency_detail"]["conflicts"]) + len(d37["consistency_detail"]["profile_mismatches"])
            add("data_consistency", "high" if facets.get("consistency", {}).get("score", 100) < 40 else "medium",
                "Factual inconsistencies need clarification",
                [ev("day37", "consistency", f"{n} conflicting or mismatched fact(s), "
                                            f"consistency {facets['consistency']['score']}")],
                "Ask the clarification questions listed below; do not treat this as dishonesty.",
                key="consistency")
        if d36:
            tone = d36["sentiment"]["tone_flags"]
            if tone:
                add("conduct", "medium", "Spoke negatively about others in several answers",
                    [ev("day36", ",".join(re.findall(r"\((Q\d+)\)", " ".join(tone))), "; ".join(tone))],
                    "Ask how they would handle the same situation again.")
            if d36["contradictions"] and not d37["consistency_detail"]["conflicts"]:
                add("data_consistency", "medium", "Contradictory statements across answers",
                    [ev("day36", "contradictions", f"{len(d36['contradictions'])} contradiction(s)")],
                    "Ask the clarification questions listed below.")
        if d35:
            for rr in d35.get("review_reasons", []):
                add("evidence_quality", "medium", "Too little interview evidence for a reliable score",
                    [ev("day35", "review", rr)], "Extend the interview with the missing question types.",
                    key="evidence")
        notice = [c for c in d37["consistency_detail"]["claims"] if c["slot"] == "notice_period_days"]
        if notice and max(c["value"] for c in notice) > 60:
            c = max(notice, key=lambda c: c["value"])
            add("availability", "low", f"Stated notice period of {r0(c['value'])} days",
                [ev("day37", c["response"], c["evidence"])], "Confirm the joining date with the candidate.")
        for i, r in enumerate(sorted(risks, key=lambda r: SEVERITIES.index(r["severity"])), 1):
            r.pop("_key")
            r["id"] = f"R{i}"
        return sorted(risks, key=lambda r: SEVERITIES.index(r["severity"]))


# ---------------------------------------------------------------------------
# Inconsistencies
# ---------------------------------------------------------------------------
KIND_TO_SLOT = {"experience": "experience_years", "notice": "notice_period_days",
                "relocation": "willing_to_relocate"}
SLOT_QUESTION = {
    "experience_years": "Could you walk me through your total years of experience, role by role?",
    "notice_period_days": "What is your confirmed notice period, and is it negotiable?",
    "willing_to_relocate": "Could you confirm whether you are open to relocating?",
}


CATEGORY_QUESTIONS = {
    "career_journey": "Walk me through your career so far and why you made each move.",
    "strengths_weaknesses": "What is one real weakness you are working on, and what are you doing about it?",
    "availability_commitment": "When could you join, and what would you need to be able to start?",
    "career_goals": "Where do you want your career to be in two to three years, and how does this role fit?",
    "teamwork_culture_fit": "Tell me about a time you disagreed with a teammate. What did you do?",
    "self_introduction": "Please introduce yourself and what draws you to this role.",
}


class InconsistencyDetector:
    def detect(self, src, facets):
        d35, d36, d37, d38 = (src.get(k) for k in ("day35", "day36", "day37", "day38"))
        out = []
        cd = d37["consistency_detail"]
        for c in cd["conflicts"]:
            sev = "high" if c["slot"] == "experience_years" else "medium"
            out.append({"type": "within_interview", "topic": c["slot"], "severity": sev,
                        "statement": f"{c['label'].capitalize()}: {c['a']['response']} says {r0(c['a']['value'])}, "
                                     f"{c['b']['response']} says {r0(c['b']['value'])}",
                        "evidence": [ev("day37", c["a"]["response"], c["a"]["evidence"]),
                                     ev("day37", c["b"]["response"], c["b"]["evidence"])],
                        "clarification_question": SLOT_QUESTION.get(c["slot"], f"Could you clarify your {c['label']}?")})
        for m in cd["profile_mismatches"]:
            out.append({"type": "interview_vs_resume", "topic": m["slot"],
                        "severity": "high" if m["slot"] == "experience_years" else "medium",
                        "statement": f"{m['label'].capitalize()}: stated {r0(m['stated']['value'])} in "
                                     f"{m['stated']['response']}, resume says {r0(m['resume_value'])}",
                        "evidence": [ev("day37", m["stated"]["response"], m["stated"]["evidence"]),
                                     ev("day37", "resume", f"resume value {r0(m['resume_value'])}")],
                        "clarification_question": SLOT_QUESTION.get(m["slot"], "Could you clarify this against your resume?")})
        if d36:
            for c in d36.get("contradictions", []):
                slot = KIND_TO_SLOT.get(c["kind"], c["kind"])
                e = [ev("day36", q, t) for q, t in zip(c["responses"], c["evidence"])]
                same = [o for o in out if o["type"] == "within_interview" and o["topic"] == slot]
                if same:                                   # corroboration across modules
                    same[0]["evidence"] += e
                    continue
                out.append({"type": "within_interview", "topic": slot, "severity": c["severity"],
                            "statement": f"{pretty(c['kind']).capitalize()}: {c['responses'][0]} and "
                                         f"{c['responses'][1]} contradict each other",
                            "evidence": e, "clarification_question": c.get("follow_up")
                            or SLOT_QUESTION.get(slot, "Could you clarify?")})
        # cross-signal rules ------------------------------------------------
        g = lambda k: facets[k]["score"] if k in facets else None
        conf, rel, lr, comm = g("confidence"), g("relevance"), g("logical_reasoning"), g("communication")
        if conf is not None and conf >= 75 and ((rel is not None and rel < 50) or (lr is not None and lr < 40)):
            parts = [f"relevance {rel}" if rel is not None and rel < 50 else None,
                     f"reasoning {lr}" if lr is not None and lr < 40 else None]
            out.append({"type": "cross_signal", "topic": "confidence_vs_substance", "severity": "medium",
                        "statement": f"Delivery is confident (confidence {conf}) but content scores are low "
                                     f"({_join(parts)})",
                        "evidence": facets["confidence"]["evidence"][:1] + facets["relevance"]["evidence"][1:2],
                        "clarification_question": "Could you give one specific example, with your own actions and the result?"})
        if d38:
            sj = d38["situational_judgment"]
            team_q = [q for q in d37["questions"] if q["question_type"] == "teamwork_culture_fit"]
            tscore = statistics.mean(q["relevance"] for q in team_q) if team_q else None
            tc = sj.get("competencies", {}).get("teamwork_conflict")
            tflags = [f for s in sj.get("scenarios", []) if s["competency"] == "teamwork_conflict"
                      for f in s["flags"]]
            if tscore is not None and tscore >= 65 and tc is not None and (tc < 45 or tflags):
                out.append({"type": "cross_signal", "topic": "teamwork_claims_vs_scenario", "severity": "medium",
                            "statement": f"Teamwork answers describe collaboration (relevance {r0(tscore)}) but the "
                                         f"conflict scenario scored {r0(tc)}"
                                         + (f" with {_join([f['label'].lower() for f in tflags])}" if tflags else ""),
                            "evidence": [ev("day37", ",".join(q["id"] for q in team_q), "teamwork answers"),
                                         ev("day38", "SJT-01", f"conflict scenario {r0(tc)}")],
                            "clarification_question": "Tell me about the last time you disagreed with a teammate. What did you do first?"})
            gap = d38["logical_reasoning"]["theta_accuracy_only"] - d38["logical_reasoning"]["theta"]
            if gap > 0.6:
                out.append({"type": "cross_signal", "topic": "accuracy_vs_reasoning", "severity": "low",
                            "statement": "Reasoning answers were mostly correct but the working was rarely said aloud",
                            "evidence": facets["reasoning_clarity"]["evidence"],
                            "clarification_question": "Could you talk me through how you solved one of the reasoning questions?"})
        if d36 and d36["sentiment"]["tone_flags"]:
            team_q = [q for q in d37["questions"] if q["question_type"] == "teamwork_culture_fit"]
            if team_q and statistics.mean(q["relevance"] for q in team_q) >= 60:
                out.append({"type": "cross_signal", "topic": "teamwork_claims_vs_tone", "severity": "low",
                            "statement": "Teamwork answers are on-topic, but the tone about colleagues was negative",
                            "evidence": [ev("day36", "sentiment", "; ".join(d36["sentiment"]["tone_flags"]))],
                            "clarification_question": "What did you learn from working with the colleagues you mentioned?"})
        bd = {b["parameter"]: b["score"] for b in d37["breakdown"]}
        if d35 and abs(d35["overall_score"] - bd["communication"]) > 15:
            out.append({"type": "measurement", "topic": "communication_sources_disagree", "severity": "low",
                        "statement": f"Communication is {r0(d35['overall_score'])} in the Day 35 analysis but "
                                     f"{r0(bd['communication'])} in the Day 37 report",
                        "evidence": [ev("day35", "overall", f"{r0(d35['overall_score'])}"),
                                     ev("day37", "communication", f"{r0(bd['communication'])}")],
                        "clarification_question": None})
        if d36 and abs(d36["behavioral_confidence"] - bd["confidence"]) > 15:
            out.append({"type": "measurement", "topic": "confidence_sources_disagree", "severity": "low",
                        "statement": f"Confidence is {r0(d36['behavioral_confidence'])} in the Day 36 analysis but "
                                     f"{r0(bd['confidence'])} in the Day 37 report",
                        "evidence": [ev("day36", "overall", f"{r0(d36['behavioral_confidence'])}"),
                                     ev("day37", "confidence", f"{r0(bd['confidence'])}")],
                        "clarification_question": None})
        out.sort(key=lambda x: (SEVERITIES.index(x["severity"]), INCONSISTENCY_TYPES.index(x["type"])))
        for i, o in enumerate(out, 1):
            o["id"] = f"I{i}"
            o["sources"] = sorted({e["source"] for e in o["evidence"]})
            o["corroborated"] = len(o["sources"]) > 1 and o["type"] == "within_interview"
        return out


# ---------------------------------------------------------------------------
# Overall HR performance
# ---------------------------------------------------------------------------
class PerformanceSummarizer:
    def summarize(self, src, facets, risks, incons):
        d37, d38 = src["day37"], src.get("day38")
        hr, (hlo, hhi) = d37["hr_score"], d37["score_range_90"]
        parts = {"hr": (hr, (hhi - hlo) / 2)}
        if d38 and d38["combined"].get("index") is not None:
            lo, hi = d38["combined"]["interval_90"]
            parts["cognitive"] = (d38["combined"]["index"], (hi - lo) / 2)
        w = {k: OVERALL_WEIGHTS[k] for k in parts}
        tot = sum(w.values())
        w = {k: v / tot for k, v in w.items()}
        index = sum(w[k] * parts[k][0] for k in parts)
        hw = math.sqrt(sum((w[k] * parts[k][1]) ** 2 for k in parts))
        lo, hi = clamp(index - hw), clamp(index + hw)
        evrel = d37["evidence"]["evidence_reliability"]
        crit = [r for r in risks if r["severity"] == "critical"]
        high = [r for r in risks if r["severity"] == "high"] + [i for i in incons if i["severity"] == "high"]
        thin = evrel < DECISION["min_evidence_reliability"] or any(r["category"] == "evidence_quality" for r in risks)
        reasons = []
        if thin:
            rec = "Extend interview"
            reasons.append(f"evidence reliability {evrel} is below {DECISION['min_evidence_reliability']}: "
                           f"the score may change with more answers")
        elif crit and index < 50 or hi < DECISION["hold_upper"]:
            rec = "Hold - human decision"
            reasons.append(f"overall index {index:.1f} (90% upper bound {hi:.1f})"
                           + (f"; {len(crit)} critical risk flag(s)" if crit else ""))
        elif crit or high:
            rec = "Human review"
            if crit:
                reasons.append(f"{len(crit)} critical risk flag(s) - never auto-advanced")
            if high:
                reasons.append(f"{len(high)} high-severity risk or inconsistency item(s) to resolve")
        elif lo >= DECISION["advance_lower"]:
            rec = "Advance"
            reasons.append(f"lower bound {lo:.1f} is at or above {DECISION['advance_lower']:.0f} and no "
                           f"high or critical flags")
        else:
            rec = "Human review"
            reasons.append(f"interval {lo:.1f}-{hi:.1f} overlaps the review band")
        per_q = [{"id": q["id"], "type": pretty(q["question_type"]), "answer_score": r0(q["answer_score"]),
                  "relevance": r0(q["relevance"]), "followup": q.get("is_followup", False),
                  "note": "; ".join(q.get("notes", []))} for q in d37["questions"]]
        notes = []
        if "relevance" in facets and "confidence" in facets and facets["relevance"]["score"] >= 75 \
                and facets["confidence"]["score"] < 55:
            notes.append(f"Content is stronger than delivery (relevance {facets['relevance']['score']}, "
                         f"confidence {facets['confidence']['score']}); nerves may be hiding ability - "
                         f"a relaxed follow-up conversation is advised.")
        d36 = src.get("day36")
        if d36:
            notes += [o for o in d36.get("observations", []) if "ask -" not in o]
        if d38:
            n_unsup = d38["problem_solving_clarity"]["indicators"]["unsupported_answers"] \
                if d38.get("problem_solving_clarity") else 0
            if n_unsup:
                notes.append(f"{n_unsup} reasoning answer(s) were correct without visible working; "
                             f"use the probes before judging reasoning.")
        return {
            "index": round(index, 1), "interval_90": [round(lo, 1), round(hi, 1)], "band": band_of(index),
            "recommendation": rec, "reasons": reasons,
            "components": {"hr_score": {"value": hr, "interval_90": d37["score_range_90"], "weight": round(w["hr"], 2),
                                        "band": d37["band"], "upstream_decision": d37["recommendation"]["decision"]},
                           "cognitive_situational": ({"value": parts["cognitive"][0],
                                                      "interval_90": d38["combined"]["interval_90"],
                                                      "weight": round(w["cognitive"], 2),
                                                      "upstream_decision": d38["combined"]["recommendation"]}
                                                     if "cognitive" in parts else None)},
            "evidence_reliability": evrel, "per_question": per_q, "interviewer_notes": notes,
        }


# ---------------------------------------------------------------------------
# Natural-language report + verification
# ---------------------------------------------------------------------------
def cite(evidence):
    tags = []
    for e in evidence:
        t = f"{e['source']}:{e['ref']}" if e.get("ref") else e["source"]
        if t not in tags:
            tags.append(t)
    return "[" + ", ".join(tags[:3]) + "]" if tags else ""


class NarrativeGenerator:
    """Deterministic template NLG: content selection -> sentence planning
    (templates, hedging by reliability) -> realisation with citations."""

    REC_PHRASE = {"Advance": "is recommended for the next round",
                  "Human review": "needs a human review before a decision",
                  "Extend interview": "needs a longer interview before a reliable judgment",
                  "Hold - human decision": "is not recommended at this stage; a person must make the final decision"}

    @staticmethod
    def hedge(text, reliability):
        if reliability >= 0.8:
            return text
        if reliability >= 0.6:
            return "Evidence is moderate: " + text[0].lower() + text[1:]
        return "On limited evidence, " + text[0].lower() + text[1:]

    def generate(self, s):
        h, o = s["header"], s["overall"]
        role = h["role"].get("title", "the role")
        sec = {}
        sec["headline"] = (f"{h['candidate']} ({role}): {o['band']} overall, index {o['index']} "
                           f"(90% range {o['interval_90'][0]}-{o['interval_90'][1]}). "
                           f"Recommendation: {o['recommendation']}.")
        n_ans = h["interview"]["answers"]
        n_items = h["interview"]["reasoning_items"]
        n_sc = h["interview"]["scenarios"]
        scope = f"{n_ans} HR answers" + (f", {n_items} reasoning questions and {n_sc} work scenarios"
                                         if n_items else "")
        top_s = s["strengths"][0]["statement"] if s["strengths"] else None
        top_w = s["weaknesses"][0]["statement"] if s["weaknesses"] else None
        ov = f"Across {scope}, the candidate {self.REC_PHRASE[o['recommendation']]}. "
        if top_s:
            ov += f"The clearest strength: {top_s[0].lower() + top_s[1:]}. "
        else:
            ov += "No dimension had both a score of 75 or more and enough evidence (reliability 0.5 or more). "
        if top_w:
            ov += f"The main development area: {top_w[0].lower() + top_w[1:]}. "
        else:
            ov += "No dimension with enough evidence fell below the development threshold of 55. "
        ov += f"Confidence in this summary: {o['summary_confidence'].lower()}."
        sec["overview"] = ov
        sec["strengths"] = [self.hedge(p["statement"], p["reliability"]) + f". {cite(p['evidence'])}"
                            for p in s["strengths"]] or ["No dimension had both a score of 75 or more and "
                                                         "enough evidence (reliability 0.5 or more)."]
        sec["weaknesses"] = [self.hedge(p["statement"], p["reliability"]) + f". {cite(p['evidence'])}"
                             for p in s["weaknesses"]] or ["No dimension with enough evidence fell below the "
                                                          "development threshold of 55."]
        cf = s["cultural_fit"]["indicators"]
        al = [i["label"].lower() for i in cf if i["level"] == "Aligned"]
        pa = [i["label"].lower() for i in cf if i["level"] == "Partly aligned"]
        co = [i for i in cf if i["level"] == "Concern"]
        na = [i["label"].lower() for i in cf if i["level"] == "Not assessed"]
        fit = []
        if al:
            fit.append(f"Evidence of alignment with {_join(al)}.")
        if pa:
            fit.append(f"Partial alignment with {_join(pa)}.")
        for i in co:
            fit.append(f"Concern on {i['label'].lower()} (indicator {i['score']}) {cite(i['evidence'])}.")
        if na:
            fit.append(f"Not assessed in this interview: {_join(na)}.")
        sec["cultural_fit"] = " ".join(fit)
        sec["risks"] = [f"{r['severity'].upper()} - {r['statement']}. Action: {r['action']} {cite(r['evidence'])}"
                        for r in s["risk_flags"]] or ["No risk flags were raised."]
        sec["inconsistencies"] = [f"{i['statement']}" + (" (seen by two modules)" if i["corroborated"] else "")
                                  + (f". Ask: \"{i['clarification_question']}\"" if i["clarification_question"] else ".")
                                  + f" {cite(i['evidence'])}" for i in s["inconsistencies"]] \
            or ["No inconsistencies were found."]
        hp = s["hr_performance"]
        best = max(hp["per_question"], key=lambda q: q["answer_score"])
        worst = min(hp["per_question"], key=lambda q: q["answer_score"])
        perf = (f"HR score {o['components']['hr_score']['value']} ({o['components']['hr_score']['band']}). "
                f"Best answer {best['id']} ({best['type']}, {best['answer_score']}); "
                f"weakest {worst['id']} ({worst['type']}, {worst['answer_score']}).")
        cog = o["components"]["cognitive_situational"]
        if cog:
            perf += f" Reasoning and judgment index {cog['value']}."
        sec["hr_performance"] = perf + (" " + " ".join(hp["interviewer_notes"][:2]) if hp["interviewer_notes"] else "")
        nxt = {"Advance": "Schedule the next round; use the follow-up questions to confirm the open points.",
               "Human review": "A recruiter should review the flagged items and ask the follow-up questions before deciding.",
               "Extend interview": "Run a second, longer HR round covering the missing question types before scoring again.",
               "Hold - human decision": "A person should read the flagged transcripts; do not advance on the AI summary alone."}
        sec["next_step"] = nxt[o["recommendation"]]
        text = self.render(sec)
        return {"sections": sec, "text": text}

    @staticmethod
    def render(sec):
        L = [sec["headline"], "", sec["overview"], "", "Strengths:"]
        L += [f"- {x}" for x in sec["strengths"]]
        L += ["", "Development areas:"] + [f"- {x}" for x in sec["weaknesses"]]
        L += ["", "Cultural fit (values alignment): " + sec["cultural_fit"]]
        L += ["", "Risk flags:"] + [f"- {x}" for x in sec["risks"]]
        L += ["", "Inconsistencies:"] + [f"- {x}" for x in sec["inconsistencies"]]
        L += ["", "Overall HR performance: " + sec["hr_performance"], "", "Next step: " + sec["next_step"]]
        return "\n".join(L)


_NUM_RE = re.compile(r"(?<![\w.\-/:])\d+(?:\.\d+)?(?![\w\-:])")


def _numbers(obj, acc):
    if isinstance(obj, bool):
        return acc
    if isinstance(obj, (int, float)):
        acc.add(float(obj))
    elif isinstance(obj, str):
        for m in _NUM_RE.finditer(obj):
            acc.add(float(m.group(0)))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _numbers(v, acc)
    return acc


class NarrativeVerifier:
    """Guards the generated text: (1) every number is grounded in the structured
    summary (no invented figures), (2) every strength / weakness / risk line has
    a citation, (3) no banned or protected-attribute terms."""

    def verify(self, narrative, summary):
        facts = copy.deepcopy(summary)
        facts.pop("narrative", None)
        grounded = _numbers(facts, set()) | _numbers(THRESH, set())   # config thresholds are facts too
        issues, checked = [], 0
        text = narrative["text"]
        for m in re.finditer(r"(?<![\w.\-/:])(\d+(?:\.\d+)?)(?![\w\-:])", text):
            n = float(m.group(1))
            checked += 1
            if not any(abs(n - g) < 1e-9 or round(g) == n or round(g, 1) == n for g in grounded):
                issues.append(f"ungrounded number {m.group(1)} in: ...{text[max(0, m.start() - 40):m.end() + 10]}...")
        sec = narrative["sections"]
        for key in ("strengths", "weaknesses", "risks"):
            for line in sec[key]:
                if not line.startswith("No ") and not re.search(r"\[D3\d:", line):
                    issues.append(f"{key} line without citation: {line[:60]}")
        b = BANNED_TERMS.search(text)
        if b:
            issues.append(f"banned term '{b.group(0)}'")
        return {"passed": not issues, "issues": issues, "numbers_checked": checked}


def build_llm_prompt(summary):
    """Optional: a grounded prompt for an LLM to polish the wording. The output
    must be passed through NarrativeVerifier before use."""
    facts = copy.deepcopy(summary)
    facts.pop("narrative", None)
    return {
        "system": ("You rewrite interview summaries for recruiters. Use ONLY the facts in the JSON. "
                   "Keep every number and every [citation] exactly. Do not add judgments about personality, "
                   "and never mention protected attributes. Keep the recommendation wording unchanged."),
        "user": "Rewrite this summary in plain, neutral English, max 220 words:\n"
                + summary["narrative"]["text"] + "\n\nFACTS:\n" + json.dumps(facts)[:12000],
    }


# ---------------------------------------------------------------------------
# 3) Structured summary template
# ---------------------------------------------------------------------------
def F(type_, desc="", required=True, enum=None, items=None, fields=None, nullable=False):
    return {"type": type_, "desc": desc, "required": required, "enum": enum, "items": items,
            "fields": fields, "nullable": nullable}


EVID = F("object", "one piece of evidence", fields={
    "source": F("string", "module tag", enum=["D35", "D36", "D37", "D38"]),
    "ref": F("string", "question, item or scenario id"),
    "text": F("string", "short quote or measurement")})
POINT = F("object", "strength or weakness", fields={
    "facet": F("string", "dimension id", enum=list(FACETS)),
    "title": F("string", "dimension label"),
    "statement": F("string", "recruiter-readable sentence with the score"),
    "score": F("integer", "0-100"),
    "reliability": F("number", "0-1"),
    "salience": F("number", "ranking value"),
    "sources": F("array", "modules", items=F("string")),
    "corroborated": F("boolean", "true when 2+ modules agree"),
    "evidence": F("array", "supporting evidence", items=EVID)})
TEMPLATE = F("object", "Structured interview summary", fields={
    "schema": F("string", "template id", enum=[SUMMARY_SCHEMA_ID]),
    "generator": F("object", "producer", fields={"name": F("string"), "version": F("string"),
                                                  "generated": F("string", "ISO date")}),
    "header": F("object", "who, which role, what evidence", fields={
        "candidate": F("string", "pseudonymous id"),
        "role": F("object", "target role", fields={"title": F("string"), "level": F("string", required=False),
                                                   "type": F("string")}),
        "interview": F("object", "interview facts", fields={
            "date": F("string"), "format": F("string"), "answers": F("integer"),
            "reasoning_items": F("integer"), "scenarios": F("integer")}),
        "sources": F("array", "upstream records used", items=F("object", fields={
            "source": F("string", enum=list(SOURCE_FILES)), "id": F("string"),
            "file_fingerprint": F("string", nullable=True)})),
        "missing_sources": F("array", "modules not run for this candidate", items=F("string"))}),
    "overall": F("object", "overall HR performance", fields={
        "index": F("number", "0-100"), "interval_90": F("array", items=F("number")),
        "band": F("string", enum=[b for _, b in BANDS]),
        "recommendation": F("string", enum=RECOMMENDATIONS),
        "reasons": F("array", items=F("string")),
        "summary_confidence": F("string", enum=["High", "Medium", "Low"]),
        "headline": F("string"),
        "components": F("object", "hr_score + cognitive_situational")}),
    "dimension_scores": F("array", "fused facet scores", items=F("object", fields={
        "facet": F("string", enum=list(FACETS)), "label": F("string"), "score": F("integer"),
        "reliability": F("number"), "band": F("string"), "sources": F("array", items=F("string"))})),
    "strengths": F("array", "0-4 points", items=POINT),
    "weaknesses": F("array", "0-4 points", items=POINT),
    "cultural_fit": F("object", "values-based indicators", fields={
        "policy": F("string"),
        "indicators": F("array", items=F("object", fields={
            "value": F("string", enum=[v for v, _ in VALUES]), "label": F("string"),
            "level": F("string", enum=FIT_LEVELS), "score": F("integer", nullable=True),
            "confidence": F("string", enum=["High", "Medium", "Low", "None"]),
            "evidence": F("array", items=EVID)}))}),
    "risk_flags": F("array", "severity-ranked", items=F("object", fields={
        "id": F("string"), "category": F("string", enum=RISK_CATEGORIES),
        "severity": F("string", enum=SEVERITIES), "statement": F("string"),
        "evidence": F("array", items=EVID), "sources": F("array", items=F("string")),
        "action": F("string")})),
    "inconsistencies": F("array", "with clarification questions", items=F("object", fields={
        "id": F("string"), "type": F("string", enum=INCONSISTENCY_TYPES), "topic": F("string"),
        "severity": F("string", enum=SEVERITIES), "statement": F("string"),
        "evidence": F("array", items=EVID), "sources": F("array", items=F("string")),
        "corroborated": F("boolean"), "clarification_question": F("string", nullable=True)})),
    "hr_performance": F("object", "question-level view", fields={
        "per_question": F("array", items=F("object")),
        "interviewer_notes": F("array", items=F("string")),
        "evidence_reliability": F("number")}),
    "follow_up_questions": F("array", "max 6", items=F("object", fields={
        "question": F("string"), "reason": F("string"), "source": F("string")})),
    "narrative": F("object", "natural-language report", fields={
        "text": F("string"), "sections": F("object"),
        "verification": F("object", fields={"passed": F("boolean"), "issues": F("array", items=F("string")),
                                            "numbers_checked": F("integer")})}),
    "governance": F("object", "controls", fields={
        "decision_support_only": F("boolean"), "cultural_fit_policy": F("string"),
        "excluded_attributes": F("array", items=F("string")), "fingerprint": F("string")}),
})
_PYTYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
            "object": dict, "array": list}


def validate_summary(obj, spec=TEMPLATE, path="$"):
    errs = []
    if obj is None:
        return [] if spec["nullable"] else [f"{path}: null not allowed"]
    t = _PYTYPES[spec["type"]]
    if not isinstance(obj, t) or (spec["type"] in ("integer", "number") and isinstance(obj, bool)):
        return [f"{path}: expected {spec['type']}, got {type(obj).__name__}"]
    if spec["enum"] and obj not in spec["enum"]:
        errs.append(f"{path}: '{obj}' not in {spec['enum']}")
    if spec["type"] == "object" and spec["fields"]:
        for k, sub in spec["fields"].items():
            if k not in obj:
                if sub["required"]:
                    errs.append(f"{path}.{k}: missing")
                continue
            errs += validate_summary(obj[k], sub, f"{path}.{k}")
    if spec["type"] == "array" and spec["items"]:
        for i, v in enumerate(obj):
            errs += validate_summary(v, spec["items"], f"{path}[{i}]")
    return errs


def to_json_schema(spec=TEMPLATE, top=True):
    t = {"integer": "integer", "number": "number", "string": "string", "boolean": "boolean",
         "object": "object", "array": "array"}[spec["type"]]
    js = {"type": [t, "null"] if spec["nullable"] else t}
    if spec["desc"]:
        js["description"] = spec["desc"]
    if spec["enum"]:
        js["enum"] = spec["enum"] + ([None] if spec["nullable"] else [])
    if spec["fields"]:
        js["properties"] = {k: to_json_schema(v, False) for k, v in spec["fields"].items()}
        js["required"] = [k for k, v in spec["fields"].items() if v["required"]]
    if spec["items"]:
        js["items"] = to_json_schema(spec["items"], False)
    if top:
        js = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": SUMMARY_SCHEMA_ID,
              "title": "ZecPath interview summary", **js}
    return js


def field_guide(spec=TEMPLATE, path=""):
    rows = []
    for k, sub in (spec["fields"] or {}).items():
        p = f"{path}.{k}" if path else k
        rows.append({"field": p, "type": sub["type"] + ("[]" if sub["type"] == "array" else ""),
                     "required": sub["required"], "description": sub["desc"],
                     "allowed": sub["enum"]})
        if sub["fields"] and p.count(".") < 1:
            rows += field_guide(sub, p)
    return rows


def blank_template(spec=TEMPLATE):
    if spec["type"] == "object":
        return {k: blank_template(v) for k, v in (spec["fields"] or {}).items()}
    if spec["type"] == "array":
        return [blank_template(spec["items"])] if spec["items"] and spec["items"]["type"] == "object" else []
    if spec["enum"]:
        return "|".join(str(e) for e in spec["enum"])
    return {"string": "", "integer": 0, "number": 0.0, "boolean": False}[spec["type"]]


# ---------------------------------------------------------------------------
# 1) The generator
# ---------------------------------------------------------------------------
class SummaryGenerator:
    def __init__(self, catalog):
        self.cat = catalog
        self.fuser, self.sw = EvidenceFuser(), StrengthWeaknessSelector()
        self.fit, self.risk = CultureFitAssessor(), RiskAssessor()
        self.incon, self.perf = InconsistencyDetector(), PerformanceSummarizer()
        self.nlg, self.verifier = NarrativeGenerator(), NarrativeVerifier()

    def load(self, bundle):
        srcs = bundle.get("sources") or {}
        if not srcs.get("day37"):
            raise SourceError(f"{bundle.get('candidate')}: sources.day37 (HR score report) is required")
        return {k: strip_protected(self.cat.get(k, srcs.get(k))) for k in SOURCE_FILES if srcs.get(k)}

    def generate(self, bundle):
        bundle = strip_protected(bundle)
        src = self.load(bundle)
        role = bundle.get("role") or src["day37"].get("role", {})
        rtype = role.get("type", "default")
        facets = self.fuser.fuse(src)
        strengths, weaknesses = self.sw.select(facets, rtype)
        culture = self.fit.assess(src, rtype)
        risks = self.risk.assess(src, facets)
        incons = self.incon.detect(src, facets)
        perf = self.perf.summarize(src, facets, risks, incons)
        d38 = src.get("day38")
        n_items = d38["logical_reasoning"]["accuracy"]["of"] if d38 else 0
        n_sc = len(d38["situational_judgment"]["scenarios"]) if d38 else 0
        missing = [k for k in SOURCE_FILES if k not in src]
        rels = [f["reliability"] for f in facets.values()]
        cov = len(src) / len(SOURCE_FILES)
        conf = ("High" if cov >= 0.75 and statistics.mean(rels) >= 0.8 and perf["evidence_reliability"] >= 0.8
                else "Medium" if cov >= 0.5 and statistics.mean(rels) >= 0.6
                and perf["evidence_reliability"] >= DECISION["min_evidence_reliability"] else "Low")
        fu = []
        for i in incons:
            if i["clarification_question"]:
                fu.append({"question": i["clarification_question"], "reason": i["statement"], "source": i["id"]})
        for r in risks:
            if r["severity"] in ("critical", "high", "medium") and r["category"] in ("conduct", "integrity", "judgment"):
                m = re.search(r"in the (.+?) scenario", r["statement"])
                q = (f"Let's revisit the {m.group(1)} scenario: what would you do first, and why?" if m
                     else "Tell me about a similar situation you handled at work. What did you do, and why?")
                fu.append({"question": q, "reason": r["statement"], "source": r["id"]})
        for cat in src["day37"]["evidence"].get("core_categories_missing", []):
            if cat in CATEGORY_QUESTIONS:
                fu.append({"question": CATEGORY_QUESTIONS[cat], "reason": f"{pretty(cat)} not covered in the interview",
                           "source": "D37:coverage"})
        if d38:
            for p in d38.get("follow_up_probes", [])[:2]:
                fu.append({"question": p["probe"], "reason": f"Day 38 probe for {p['item']}", "source": p["item"]})
        seen, fq = set(), []
        for q in fu:
            if q["question"] not in seen:
                seen.add(q["question"])
                fq.append(q)
        summary = {
            "schema": SUMMARY_SCHEMA_ID,
            "generator": {"name": "interview_summary_generator", "version": VERSION,
                          "generated": date.today().isoformat()},
            "header": {"candidate": bundle["candidate"], "role": role,
                       "interview": {"date": (bundle.get("interview") or {}).get("date", date.today().isoformat()),
                                     "format": (bundle.get("interview") or {}).get("format", "AI HR interview"),
                                     "answers": src["day37"]["evidence"]["answers"],
                                     "reasoning_items": n_items, "scenarios": n_sc},
                       "sources": [{"source": k, "id": bundle["sources"][k],
                                    "file_fingerprint": self.cat.fingerprints.get(k)} for k in src],
                       "missing_sources": missing},
            "overall": {"index": perf["index"], "interval_90": perf["interval_90"], "band": perf["band"],
                        "recommendation": perf["recommendation"], "reasons": perf["reasons"],
                        "summary_confidence": conf, "headline": "", "components": perf["components"]},
            "dimension_scores": [{k: f[k] for k in ("facet", "label", "score", "reliability", "band", "sources")}
                                 for f in facets.values()],
            "strengths": strengths, "weaknesses": weaknesses,
            "cultural_fit": {"policy": FIT_POLICY, "indicators": culture},
            "risk_flags": risks, "inconsistencies": incons,
            "hr_performance": {"per_question": perf["per_question"],
                               "interviewer_notes": perf["interviewer_notes"],
                               "evidence_reliability": perf["evidence_reliability"]},
            "follow_up_questions": fq[:6],
            "governance": {"decision_support_only": True, "cultural_fit_policy": FIT_POLICY,
                           "excluded_attributes": sorted(PROTECTED), "fingerprint": ""},
        }
        nar = self.nlg.generate(summary)
        summary["overall"]["headline"] = nar["sections"]["headline"]
        summary["narrative"] = {"text": nar["text"], "sections": nar["sections"]}
        summary["narrative"]["verification"] = self.verifier.verify(summary["narrative"], summary)
        fp = copy.deepcopy(summary)
        fp["generator"].pop("generated")
        summary["governance"]["fingerprint"] = hashlib.sha256(
            json.dumps(fp, sort_keys=True, default=str).encode()).hexdigest()[:16]
        return summary


def render_markdown(s):
    h, o = s["header"], s["overall"]
    L = [f"# Interview summary - {h['candidate']}",
         f"**Role:** {h['role'].get('title', '-')}  |  **Interview:** {h['interview']['date']}, "
         f"{h['interview']['answers']} HR answers, {h['interview']['reasoning_items']} reasoning items, "
         f"{h['interview']['scenarios']} scenarios  |  **Summary confidence:** {o['summary_confidence']}",
         "", f"## {o['recommendation']} - {o['band']} (index {o['index']}, 90% {o['interval_90'][0]}-{o['interval_90'][1]})",
         "", s["narrative"]["sections"]["overview"], "", "| Dimension | Score | Band | Sources |", "|---|---|---|---|"]
    L += [f"| {d['label']} | {d['score']} | {d['band']} | {', '.join(SRC_TAG[x] for x in d['sources'])} |"
          for d in s["dimension_scores"]]
    sec = s["narrative"]["sections"]
    L += ["", "## Strengths"] + [f"- {x}" for x in sec["strengths"]]
    L += ["", "## Development areas"] + [f"- {x}" for x in sec["weaknesses"]]
    L += ["", "## Cultural fit indicators", "| Value | Level | Indicator | Confidence |", "|---|---|---|---|"]
    L += [f"| {i['label']} | {i['level']} | {i['score'] if i['score'] is not None else '-'} | {i['confidence']} |"
          for i in s["cultural_fit"]["indicators"]]
    L += ["", "## Risk flags"] + [f"- {x}" for x in sec["risks"]]
    L += ["", "## Inconsistencies"] + [f"- {x}" for x in sec["inconsistencies"]]
    L += ["", "## Overall HR performance", sec["hr_performance"]]
    L += ["", "## Follow-up questions"] + ([f"{k}. {q['question']}" for k, q in enumerate(s["follow_up_questions"], 1)]
                                           or ["None - no open points."])
    L += ["", f"**Next step:** {sec['next_step']}", "",
          f"_Decision support only. Generated by interview_summary_generator {VERSION}; "
          f"fingerprint {s['governance']['fingerprint']}; narrative check "
          f"{'passed' if s['narrative']['verification']['passed'] else 'FAILED'}._"]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Demo bundles (synthetic pairings of the Day 35-38 sample outputs)
# ---------------------------------------------------------------------------
DEMO_BUNDLES = [
    {"candidate": "CAND-3901", "label": "Well-rounded, recommended",
     "role": {"title": "Business Analyst", "level": "experienced", "type": "analytical"},
     "interview": {"date": "2026-09-24", "format": "AI HR interview + reasoning + scenarios"},
     "sources": {"day35": "CAND-3501", "day36": "CAND-3601", "day37": "CAND-3701", "day38": "CAND-3801"}},
    {"candidate": "CAND-3902", "label": "Strong substance, nervous delivery",
     "role": {"title": "Software Engineer", "level": "fresher", "type": "technical"},
     "interview": {"date": "2026-09-24", "format": "AI HR interview + reasoning + scenarios"},
     "sources": {"day35": "CAND-3503", "day36": "CAND-3602", "day37": "CAND-3702", "day38": "CAND-3802"}},
    {"candidate": "CAND-3903", "label": "Inconsistent facts, sound method",
     "role": {"title": "Operations Executive", "level": "experienced", "type": "non_technical"},
     "interview": {"date": "2026-09-24", "format": "AI HR interview + reasoning + scenarios"},
     "sources": {"day35": "CAND-3502", "day36": "CAND-3605", "day37": "CAND-3704", "day38": "CAND-3803"}},
    {"candidate": "CAND-3904", "label": "Confident delivery, serious risk flags",
     "role": {"title": "Customer Success Associate", "level": "experienced", "type": "customer_facing"},
     "interview": {"date": "2026-09-24", "format": "AI HR interview + reasoning + scenarios"},
     "sources": {"day35": "CAND-3506", "day36": "CAND-3603", "day37": "CAND-3703", "day38": "CAND-3804"}},
    {"candidate": "CAND-3905", "label": "Too little evidence",
     "role": {"title": "HR Associate", "level": "fresher", "type": "non_technical"},
     "interview": {"date": "2026-09-24", "format": "Short AI HR interview"},
     "sources": {"day35": "CAND-3505", "day37": "CAND-3705"}},
]


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------
def selftest(root, verbose=True):
    cat = SourceCatalog(root)
    gen = SummaryGenerator(cat)
    checks = []

    def ok(name, cond):
        checks.append((name, bool(cond)))

    ok("all four upstream files load with the expected schema", len(cat.index) == 4)
    S = {b["candidate"]: gen.generate(b) for b in DEMO_BUNDLES}
    ok("every summary validates against the template", all(not validate_summary(s) for s in S.values()))
    ok("every narrative passes verification", all(s["narrative"]["verification"]["passed"] for s in S.values()))
    bad = copy.deepcopy(S["CAND-3901"]["narrative"])
    bad["text"] += " The candidate scored 97 on teamwork."
    ok("verifier rejects an invented number", not NarrativeVerifier().verify(bad, S["CAND-3901"])["passed"])
    bad2 = copy.deepcopy(S["CAND-3901"]["narrative"])
    bad2["text"] += " She seems young and energetic."
    ok("verifier rejects a protected-attribute term", not NarrativeVerifier().verify(bad2, S["CAND-3901"])["passed"])
    bad3 = copy.deepcopy(S["CAND-3901"]["narrative"])
    bad3["sections"]["strengths"] = ["Great communicator."]
    ok("verifier rejects a strength without citation", not NarrativeVerifier().verify(bad3, S["CAND-3901"])["passed"])
    a = S["CAND-3901"]
    ok("3901: Advance, no high or critical risk",
       a["overall"]["recommendation"] == "Advance" and not [r for r in a["risk_flags"] if r["severity"] in ("critical", "high")])
    b = S["CAND-3902"]
    ok("3902: nervous delivery is a weakness and an interviewer note, not a risk",
       any(w["facet"] == "confidence" for w in b["weaknesses"])
       and any("Content is stronger than delivery" in n for n in b["hr_performance"]["interviewer_notes"])
       and not any("confiden" in r["statement"].lower() for r in b["risk_flags"]))
    ok("3902: accuracy-vs-reasoning inconsistency detected",
       any(i["topic"] == "accuracy_vs_reasoning" for i in b["inconsistencies"]))
    c = S["CAND-3903"]
    exp = [i for i in c["inconsistencies"] if i["topic"] == "experience_years" and i["type"] == "within_interview"]
    ok("3903: experience conflict corroborated by Day 36 and Day 37", exp and exp[0]["corroborated"])
    ok("3903: interview-vs-resume mismatch detected", any(i["type"] == "interview_vs_resume" for i in c["inconsistencies"]))
    integ = [i for i in c["cultural_fit"]["indicators"] if i["value"] == "integrity"][0]
    ok("3903: factual inconsistency does not lower the integrity indicator", integ["level"] == "Aligned")
    d = S["CAND-3904"]
    ok("3904: critical risks and Hold - human decision",
       d["overall"]["recommendation"] == "Hold - human decision"
       and sum(r["severity"] == "critical" for r in d["risk_flags"]) >= 2)
    ok("3904: confidence-vs-substance inconsistency detected",
       any(i["topic"] == "confidence_vs_substance" for i in d["inconsistencies"]))
    ok("3904: respect and collaboration flagged as concerns",
       {i["value"] for i in d["cultural_fit"]["indicators"] if i["level"] == "Concern"} >= {"respect", "collaboration"})
    e = S["CAND-3905"]
    ok("3905: thin evidence -> Extend interview, missing sources listed",
       e["overall"]["recommendation"] == "Extend interview" and set(e["header"]["missing_sources"]) == {"day36", "day38"})
    ok("3905: values without evidence are 'Not assessed'",
       sum(i["level"] == "Not assessed" for i in e["cultural_fit"]["indicators"]) >= 3)
    ok("at most 4 strengths / weaknesses, each with evidence and a source",
       all(len(s["strengths"]) <= 4 and len(s["weaknesses"]) <= 4
           and all(p["evidence"] and p["sources"] for p in s["strengths"] + s["weaknesses"]) for s in S.values()))
    ok("recommendations stay within decision-support labels",
       all(s["overall"]["recommendation"] in RECOMMENDATIONS for s in S.values()))
    leak = dict(DEMO_BUNDLES[0], name="Test Person", gender="x")
    ok("protected attributes are dropped", "Test Person" not in json.dumps(gen.generate(leak)))
    ok("deterministic fingerprint",
       gen.generate(DEMO_BUNDLES[2])["governance"]["fingerprint"] == S["CAND-3903"]["governance"]["fingerprint"])
    ok("missing day37 is rejected", _raises(lambda: gen.generate({"candidate": "X", "sources": {"day38": "CAND-3801"}})))
    ok("unknown source id is rejected",
       _raises(lambda: gen.generate({"candidate": "X", "sources": {"day37": "CAND-9999"}})))
    ok("template exports as JSON Schema and blank instance",
       to_json_schema()["$id"] == SUMMARY_SCHEMA_ID and "header" in blank_template())
    if verbose:
        for n, v in checks:
            print(f"  [{'PASS' if v else 'FAIL'}] {n}")
        print(f"  {sum(v for _, v in checks)}/{len(checks)} checks passed")
        for s in S.values():
            for i in s["narrative"]["verification"]["issues"]:
                print("   narrative:", s["header"]["candidate"], i)
    return checks


def _raises(fn):
    try:
        fn()
    except (SourceError, ValueError, KeyError):
        return True
    return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def default_root():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here)


def run(args):
    root = args.root or default_root()
    if args.template:
        with open(args.template, "w", encoding="utf-8") as fh:
            json.dump({"json_schema": to_json_schema(), "field_guide": field_guide(),
                       "blank": blank_template()}, fh, indent=2)
        print(f"template written to {args.template}")
        return 0
    cat = SourceCatalog(root)
    gen = SummaryGenerator(cat)
    if args.input:
        with open(args.input, encoding="utf-8") as fh:
            bundles = json.load(fh)
        if not isinstance(bundles, list):
            raise ValueError("input must be a list of bundles")
    else:
        bundles = DEMO_BUNDLES
    summaries = [gen.generate(b) for b in bundles]
    for s in summaries:
        print("=" * 90)
        print(s["narrative"]["text"])
    if args.md:
        os.makedirs(args.md, exist_ok=True)
        for s in summaries:
            with open(os.path.join(args.md, f"{s['header']['candidate']}_summary.md"), "w", encoding="utf-8") as fh:
                fh.write(render_markdown(s))
        print(f"Markdown one-pagers written to {args.md}")
    if args.json:
        checks = selftest(root, verbose=False)
        out = {
            "meta": {"generator": "interview_summary_generator", "version": VERSION, "day": 39,
                     "generated": date.today().isoformat(), "summary_schema": SUMMARY_SCHEMA_ID,
                     "data": "Synthetic: demo bundles pair the Day 35-38 sample outputs, which were created "
                             "independently; the pairings are illustrative. No real candidate data."},
            "config": {"thresholds": THRESH, "importance": IMPORTANCE, "bands": BANDS,
                       "overall_weights": OVERALL_WEIGHTS, "decision": DECISION,
                       "values": dict(VALUES), "fit_policy": FIT_POLICY},
            "sources": cat.describe(),
            "template": {"json_schema": to_json_schema(), "field_guide": field_guide(),
                         "blank": blank_template()},
            "bundles": bundles,
            "summaries": summaries,
            "reports_markdown": {s["header"]["candidate"]: render_markdown(s) for s in summaries},
            "llm_prompt_example": build_llm_prompt(summaries[0]),
            "selftest": {"passed": sum(v for _, v in checks), "total": len(checks),
                         "checks": [{"name": n, "passed": v} for n, v in checks]},
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)
        print(f"JSON written to {args.json}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 39 interview summary generator")
    ap.add_argument("--root", help="project folder that contains data/interview_ai_data/day_35 ... data/interview_ai_data/day_38")
    ap.add_argument("--json", help="write the full JSON output here")
    ap.add_argument("--md", help="write Markdown one-pagers into this folder")
    ap.add_argument("--input", help="bundles (JSON list)")
    ap.add_argument("--template", help="export the summary template and exit")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.selftest:
            checks = selftest(args.root or default_root())
            return 0 if all(v for _, v in checks) else 1
        return run(args)
    except (OSError, SourceError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
