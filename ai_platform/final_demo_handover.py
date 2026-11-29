"""
Day 70 - Final Demo & Handover
==============================
Zecpath AI Recruitment Platform. Day 68 froze release zecpath-ai 1.2.0 (GO on 14/14 gates) and Day 69 compiled
Days 1-68 into a portfolio, a code + documentation package and an AI roadmap. Day 70 delivers the system: a final
live demo (Resume -> ATS -> Screening -> Interview -> Decision) that explains the architecture, the AI models and the
scoring logic on the running release, the knowledge transfer to the team that takes it over, the evidence for the
internship evaluation and the final 70-day submission package.

Nothing upstream is edited. Day 68 is loaded by path (it loads Day 65 -> 64 -> 63 -> 61 -> 60 -> 59 -> 57 -> 56 and
through them the engines of Days 8-55) with its benchmark ledger, so machine-test scores replay exactly. Day 69 is
loaded by path for the inventory, portfolio and package writer; its constants are switched to "70 days built" in
memory only while the package is built.

One file covers the four Day 70 deliverables:

  1) Final AI system demo        -> FinalDemo: live journeys on release 1.2.0 with a stage trace per candidate, the
       architecture (layers checked against the modules the release really loads), the 14 AI models (each module
       loaded and its stage observed), the scoring logic recomputed by hand next to the engine (NRS -> weights ->
       fit -> gates -> risk penalty -> decision score -> FRA-1.1 lines -> rule), all 18 Day 63 candidates against
       the panel and the Day 68 release record, API parity, and a timed scene script with stored fallbacks
  2) Knowledge transfer          -> KnowledgeTransfer: 6 sessions, a code map (stage -> function -> file:line and the
       patch that owns it, read with inspect from the running release), a reading-order walkthrough, 10 hands-on
       exercises run live, a 14-question quiz whose answer key is derived from the system, a handover checklist,
       ownership and runbook; --kt-answers scores a receiver's answers
  3) Internship evaluation       -> InternshipEvaluation: 8 criteria / 20 indicators measured on the artefacts
       (ratings from published cut points, not self-rated), strengths and development areas, growth by phase,
       achievements from the Day 69 results ledger, lessons, questions for the evaluation discussion and a blank
       mentor form; --evaluation FILE merges the mentor's ratings and shows the gaps
  4) Final submission package    -> FinalPackage: Day 69 rebuilt for Days 1-70 (inventory, portfolio, smoke test in a
       temporary copy), handover documents (HANDOVER.md, docs/DEMO_SCRIPT.md, docs/KT_GUIDE.md,
       docs/EVALUATION.md), final checks FS-01..FS-12 and --package DIR / --verify-package DIR

Usage
-----
  python final_demo_handover.py                    # full build -> final_demo_handover.json (~2 min)
  python final_demo_handover.py --no-smoke         # same without the packaged-copy smoke test
  python final_demo_handover.py --demo DS07        # live journey: Resume -> ATS -> Screening -> Interview -> Decision
  python final_demo_handover.py --explain DS07     # scoring logic recomputed by hand next to the engine (live)
  python final_demo_handover.py --demo-all         # 18 Day 63 candidates live vs the panel and the Day 68 record
  python final_demo_handover.py --architecture     # layers, models and the modules the release loads (live)
  python final_demo_handover.py --present          # the final demo scene by scene (Enter between scenes)
  python final_demo_handover.py --kt               # sessions, exercises and completion (built JSON)
  python final_demo_handover.py --code-map         # stage -> function -> file:line in release 1.2.0 (live)
  python final_demo_handover.py --exercise EX-05   # one hands-on exercise, live
  python final_demo_handover.py --quiz             # the KT quiz without answers
  python final_demo_handover.py --kt-answers FILE  # score a receiver's answers {"Q-01": "...", ...}
  python final_demo_handover.py --evaluation [FILE]  # evidence pack (+ mentor ratings {"E-01": {"score": 4}, ...})
  python final_demo_handover.py --package DIR      # write the final 70-day submission package (add --zip)
  python final_demo_handover.py --verify-package DIR
  python final_demo_handover.py --doctor
  python final_demo_handover.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import ast
import collections
import datetime as dt
import hashlib
import importlib.util
import inspect
import json
import os
import re
import statistics
import subprocess
import sys
import textwrap
import time

VERSION = "1.0.0"
SPEC_ID = "zecpath/final-demo-handover/1.0"
OUT_FILE = "final_demo_handover.json"
AS_OF = "2026-11-02"
RELEASE = "zecpath-ai 1.2.0"
BLOCKS = ("1 to 20 Days", "21 to 40 Days", "41 to 60 Days", "61 to 70 Days")
DAY68 = ("ai_platform", "release_ready_system.py")
DAY68_JSON = ("data", "ai_platform_data", "day_68", "bug_fix_validation_report.json")
DAY69 = ("ai_platform", "final_submission_package.py")
DAY69_JSON = ("data", "ai_platform_data", "day_69", "ai_internship_portfolio.json")
DAY67_JSON = ("data", "ai_platform_data", "day_67", "demo_feedback_readiness.json")
DAY57_JSON = ("data", "ai_platform_data", "day_57", "debugging_stabilization_report.json")
PROFILE = {"name": "Emmanuvel Jose", "role": "Data Science Engineer (Intern)", "org": "Zecser Business LLP",
           "product": "ZecPath AI - AI Hiring Platform", "programme": "70-day AI internship"}
TOTAL_DAYS = 70
HEROES = ("DS01", "DS07", "DS03")        # one candidate per outcome: Selected, Hold (integrity), Rejected (stuffing)
STAGES = ("upload", "parse", "ats", "screening", "hr", "technical", "machine_test", "integrity", "decision")
CAT = {"SELECTED": "Selected", "HOLD_REVIEW": "Hold", "REJECTED": "Rejected"}
TOL = {"nrs": 0.11, "points": 0.06, "raw": 0.15, "fit": 0.15, "penalty": 0.01, "score": 0.15, "line": 0.06}


class SetupError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# 0) Paths, hashing, loading by path
# ---------------------------------------------------------------------------------------------------------------------
def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, "utils", "layout.py")) and os.path.isfile(os.path.join(c, *DAY68)):
            return os.path.abspath(c)
    raise SetupError("project root not found (expected utils/layout.py and 'ai_platform/release_ready_system.py')")

_LAYOUT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils", "layout.py")


def _layout():
    """utils/layout.py of this repository: the day of every file and the path it had in the day folders."""
    if "zecpath_layout" not in sys.modules:
        spec = importlib.util.spec_from_file_location("zecpath_layout", _LAYOUT_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["zecpath_layout"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["zecpath_layout"]


def sha16_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def sha16(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def rel(root, path):
    return os.path.relpath(path, root).replace(os.sep, "/")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def q(x, n=2):
    return None if x is None else round(float(x), n)


_MOD = {}


def load_by_path(key, parts, root):
    if key not in _MOD:
        path = os.path.join(root, *parts)
        if not os.path.isfile(path):
            raise SetupError(f"{'/'.join(parts)} not found")
        spec = importlib.util.spec_from_file_location(f"zecpath70_{key}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod            # dataclasses need the module registered before exec_module
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            raise SetupError(f"{'/'.join(parts)}: {type(e).__name__}: {e}") from None
        _MOD[key] = mod
    return _MOD[key]


_DAY_OF = re.compile(r"[\\/](?:Day ?)?(\d{1,2})[\\/][^\\/]+\.py$")


def day_of(path):
    """Day of a module that sat directly in a day folder: through utils/layout.py for this repository's files, else
    read from a day-folder path."""
    legacy = _layout().legacy_path(path) if path else None
    m = _DAY_OF.search("/" + legacy if legacy else (path or ""))
    return int(m.group(1)) if m else None


def material_path(root, parts):
    """A knowledge-transfer material: a file of this repository or (the decks) of the original day folders. A deck
    that was renamed in its day folder is still found when it is that folder's only file of its type."""
    p = os.path.join(root, *parts)
    if not os.path.isfile(p) and parts[0] in BLOCKS:
        ws = _layout().workspace_root()
        if ws:
            p = os.path.join(ws, *parts)
            if not os.path.isfile(p) and os.path.isdir(os.path.dirname(p)):
                ext = os.path.splitext(p)[1].lower()
                same = [f for f in os.listdir(os.path.dirname(p)) if f.lower().endswith(ext) and not f.startswith("~$")]
                if len(same) == 1:
                    p = os.path.join(os.path.dirname(p), same[0])
    return p


def piecewise(anchors, x):
    """Day 51 bar-anchored normalisation: native score -> NRS by straight lines between anchor points."""
    pts = sorted((float(a), float(b)) for a, b in anchors)
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


# ---------------------------------------------------------------------------------------------------------------------
# 1) Final AI system demo: architecture, models, live journeys, scoring logic
# ---------------------------------------------------------------------------------------------------------------------
PIPELINE = [   # the five steps the brief names, mapped to the release's nine stages
    {"step": "Resume", "stages": ["upload", "parse"], "question": "What does the resume say?",
     "output": "sections, skills, jobs, relevant years, role and level"},
    {"step": "ATS", "stages": ["ats"], "question": "How well does the resume match the requisition?",
     "output": "ATS score 0-100 with sub-scores"},
    {"step": "Screening", "stages": ["screening"], "question": "Do the call answers meet the basics?",
     "output": "screening score, intents and entities (years, notice, relocation, salary)"},
    {"step": "Interview", "stages": ["hr", "technical", "machine_test", "integrity"],
     "question": "What can the candidate show, and was it their own work?",
     "output": "HR score, technical level vs bar, machine-test score, integrity tag"},
    {"step": "Decision", "stages": ["decision"], "question": "What happens next, and why?",
     "output": "Selected / Hold / Rejected, rule, confidence and the recruiter card"},
]

ARCHITECTURE = [   # layers; 'days' must be loaded by the running release (checked live)
    {"id": "A1", "layer": "Channels", "parts": "recruiter card / shortlist console (Day 65), voice screening call "
     "flow (Day 29), technical interview plan (Day 46), browser IDE machine test (Day 50)", "days": [29, 46, 50, 65]},
    {"id": "A2", "layer": "API gateway", "parts": "auth, rate limit, schema, idempotency, audit (Day 59), indexes "
     "and caches (Day 60), API v2 with error guide (Day 65)", "days": [59, 60, 65]},
    {"id": "A3", "layer": "Pipeline orchestration", "parts": "Journey (Day 56) -> StableJourney (Day 57) -> "
     "DemoJourney (Day 63) + enhancements EN (Day 65) + fixes FX (Day 68)", "days": [56, 57, 63, 65, 68]},
    {"id": "A4", "layer": "AI engines", "parts": "resume parsing (Days 8-11), ATS (13), screening (25-26), HR "
     "interview (35-45), technical (46-47), behaviour (48), integrity (49), machine test (50)",
     "days": [8, 9, 10, 11, 13, 25, 26, 37, 45, 47, 48, 49, 50]},
    {"id": "A5", "layer": "Decision & explanation", "parts": "cross-round fit (Day 51), FRA rules (Day 52) and "
     "FRA-1.1 lines (Day 54), recruiter view (Day 65)", "days": [51, 52, 54, 65]},
    {"id": "A6", "layer": "Trust & operations", "parts": "consent, hash-chained audit, vault, access control "
     "(Day 55), logs, traces, metrics, alerts (Day 61), fairness checks (Day 15)", "days": [15, 55, 61]},
]

MODELS = [   # the AI models release 1.2.0 runs, in pipeline order; 'mod' = attribute of the loaded Day 56 pipeline
    {"id": "M-01", "stage": "parse", "name": "Resume section classifier", "day": 8, "mod": "d8",
     "kind": "hybrid rules + NLP keyword scoring", "out": "sections (skills, work experience, education, ...)"},
    {"id": "M-02", "stage": "parse", "name": "Skill extraction", "day": 9, "mod": "d9",
     "kind": "skill dictionary, synonyms and fuzzy matching", "out": "normalised skills with match method"},
    {"id": "M-03", "stage": "parse", "name": "Experience engine", "day": 10, "mod": "d10",
     "kind": "date-range parsing + job-family relevance weights", "out": "jobs, total and relevant years"},
    {"id": "M-04", "stage": "parse", "name": "Education & certification parser", "day": 11, "mod": "d11",
     "kind": "patterns + fuzzy certificate matching (PT-01 pre-filter)", "out": "degrees and certifications"},
    {"id": "M-05", "stage": "ats", "name": "ATS scoring engine", "day": 13, "mod": "d13",
     "kind": "configurable weighted formula: skill match, experience relevance, education, semantic similarity",
     "out": "ATS score 0-100 + sub-scores"},
    {"id": "M-06", "stage": "screening", "name": "Answer understanding", "day": 25, "mod": "d25",
     "kind": "intent classification + entity extraction (years, notice, relocation, salary)",
     "out": "intent and entities per answer"},
    {"id": "M-07", "stage": "screening", "name": "Screening scoring engine", "day": 26, "mod": "d26",
     "kind": "weighted answer scoring with hold / advance thresholds", "out": "screening score + recommendation"},
    {"id": "M-08", "stage": "hr", "name": "HR interview AI", "day": 45, "mod": "d45",
     "kind": "relevance, communication, confidence and consistency scoring of the transcript (Days 35-42)",
     "out": "HR score, band and 90% range"},
    {"id": "M-09", "stage": "technical", "name": "Technical skill scoring", "day": 47, "mod": "d47",
     "kind": "rubric (accuracy, depth, reasoning, applicability 0-4) + level posterior over the Day 46 staircase",
     "out": "demonstrated level vs the band bar"},
    {"id": "M-10", "stage": "machine_test", "name": "Machine test AI", "day": 50, "mod": "d50",
     "kind": "real code execution in a sandbox: tests, size-doubling benchmark, AST quality rules, approach, time",
     "out": "session score and band"},
    {"id": "M-11", "stage": "integrity", "name": "Integrity detection", "day": 49, "mod": "d49",
     "kind": "signal thresholds and patterns, noisy-OR risk with gates", "out": "risk 0-100, CLEAR/LOW/MEDIUM/HIGH"},
    {"id": "M-12", "stage": "integrity", "name": "Behaviour analysis (context only)", "day": 48, "mod": "d48",
     "kind": "observable webcam signals -> engagement index; decision weight 0", "out": "behaviour index, never scored"},
    {"id": "M-13", "stage": "decision", "name": "Cross-round aggregation (Hiring Fit)", "day": 51, "mod": "d51",
     "kind": "bar-anchored normalisation (NRS), role weight profiles, gates G1-G4", "out": "hiring fit + 90% interval"},
    {"id": "M-14", "stage": "decision", "name": "Final recommendation FRA-1.1", "day": 54, "mod": "d54",
     "kind": "rules R1-R9 + decision-score bands with margin lines in calibrated sd (Day 52 -> Day 54)",
     "out": "Selected / Hold / Rejected + confidence"},
]

SCENES = [   # the final demo, 25-minute slot (Day 67 v1.1 timing: talk 17:30 + Q&A 7:30 rehearsed)
    {"id": "F0", "title": "Before the audience arrives", "minutes": 0.0, "cmd": "--doctor, then --present",
     "shows": "release loads once (~12 s); every scene is run once to warm it up",
     "fallback": "the stored output in final_demo_handover.json (same build, same text)"},
    {"id": "F1", "title": "Architecture and AI models", "minutes": 3.0, "cmd": "--architecture",
     "shows": "6 layers, 14 models, the modules release 1.2.0 really loads", "fallback": "final_ai_system_demo.architecture"},
    {"id": "F2", "title": "A strong candidate end to end (DS01)", "minutes": 5.0, "cmd": "--demo DS01",
     "shows": "Resume -> ATS -> Screening -> Interview -> Decision with timings and checks",
     "fallback": "final_ai_system_demo.journeys.DS01"},
    {"id": "F3", "title": "Scoring logic on an integrity case (DS07)", "minutes": 4.0, "cmd": "--explain DS07",
     "shows": "NRS, weights, fit, must-pass cap, risk penalty, FRA-1.1 lines, rule R1 -> Hold",
     "fallback": "final_ai_system_demo.journeys.DS07.scoring"},
    {"id": "F4", "title": "A guard that changed an outcome (DS03)", "minutes": 2.5, "cmd": "--exercise EX-05",
     "shows": "keyword stuffing on rc1 vs release 1.2.0 (FX-08)", "fallback": "knowledge_transfer.exercises EX-05"},
    {"id": "F5", "title": "All 18 candidates vs the panel", "minutes": 3.0, "cmd": "--demo-all",
     "shows": "agreement on the never-fitted test set, the 3 known limitations", "fallback": "final_ai_system_demo.cohort"},
    {"id": "F6", "title": "API, errors and audit", "minutes": 2.5, "cmd": "--exercise EX-07 / EX-09 / EX-10",
     "shows": "v2 envelope, ZE error with next step, decision id and reason codes", "fallback": "knowledge_transfer.exercises"},
    {"id": "F7", "title": "Questions and evaluation discussion", "minutes": 5.0, "cmd": "--evaluation",
     "shows": "evidence pack and discussion agenda", "fallback": "internship_evaluation"},
]


def load_release(root, verbose=False):
    """Day 68 module + ReleaseSystem on release 1.2.0, with the Day 68 benchmark ledger (exact machine-test replay)."""
    d68 = load_by_path("d68", DAY68, root)
    doc = load_json(os.path.join(root, *DAY68_JSON))
    t0 = time.perf_counter()
    R = d68.ReleaseSystem(verbose=verbose, ledger=d68.BenchLedger.from_json(doc["benchmark_ledger"]))
    R.install("1.2.0")
    return d68, R, doc, round(time.perf_counter() - t0, 1)


def stage_summary(stage, out):
    """The few fields of a stage output a demo audience reads (no contact details)."""
    o = out or {}
    pick = {
        "upload": lambda: {"bytes": o.get("bytes"), "lines": o.get("lines"), "encoding": o.get("encoding"),
                           "contact_fields": len(o.get("contact_fields") or [])},
        "parse": lambda: {"sections": o.get("sections"), "skills": o.get("skills"), "jobs": len(o.get("jobs") or []),
                          "total_years": o.get("total_years_day10"), "relevant_years": o.get("relevant_years_day46"),
                          "role": o.get("role"), "band": o.get("band"), "education": o.get("education"),
                          "repairs": o.get("job_lines_rewritten")},
        "ats": lambda: {"score": o.get("score"), "sub_scores": o.get("sub_scores"),
                        "matched": f"{len(o.get('matched') or [])}/{len(o.get('required') or [])}"},
        "screening": lambda: {"score": o.get("score"), "recommendation": o.get("recommendation"),
                              "intents": collections.Counter(a.get("intent") for a in o.get("answers") or []),
                              "entities": {k: v for a in o.get("answers") or [] for k, v in (a.get("entities") or {}).items()
                                           if k != "skills"}, "flags": o.get("flags")},
        "hr": lambda: {"score": o.get("score"), "band": o.get("band"), "range_90": o.get("range_90"),
                       "parameters": o.get("parameters"), "turns": o.get("turns")},
        "technical": lambda: {"band": o.get("band"), "bar": o.get("bar"), "level": o.get("demonstrated_level"),
                              "interval80": o.get("interval80"), "recommendation": o.get("recommendation")},
        "machine_test": lambda: {"score": o.get("score"), "band": o.get("band"), "tasks": o.get("tasks"),
                                 "caps": o.get("caps"), "tests_executed": o.get("tests_executed")},
        "integrity": lambda: {"tag": o.get("tag"), "risk": o.get("risk"), "patterns": o.get("patterns"),
                              "behaviour_weight": o.get("behaviour_weight")},
        "decision": lambda: {"fit": o.get("fit"), "category": o.get("category"), "rule": o.get("rule"),
                             "decision_score": o.get("decision_score"), "lines": o.get("lines"),
                             "gates": o.get("gates"), "reason_codes": o.get("reason_codes")},
    }
    try:
        res = pick[stage]()
    except (KeyError, TypeError, AttributeError):
        res = {}
    return json.loads(json.dumps(res, default=str))


def explain_scoring(R, j):
    """Recompute the decision by hand from the unified score object and the decision object, next to the engine."""
    d51, d54 = R.P.d51, R.P.d54
    ctx = j["ctx"]
    u, d = ctx["unified"], ctx["decision"]
    role, band = u["candidate"]["role"], u["candidate"]["experience_band"]
    prof = dict(d51.WEIGHT_PROFILES.get(role, d51.WEIGHT_PROFILES["default"]))
    for src, dst, amt in d51.BAND_SHIFTS.get(band, []):
        if prof[src] > 0 and prof[dst] > 0:            # a shift never moves weight into a round the role skips
            prof[src] = round(prof[src] - amt, 4)
            prof[dst] = round(prof[dst] + amt, 4)
    rows, diffs = [], collections.defaultdict(float)
    for r in u["rounds"]:
        rid, nat = r["round"], (r.get("native") or {}).get("score")
        used = r.get("status") == "completed" and (r.get("weight_applied") or 0) > 0 and nat is not None
        nrs = piecewise(d51.ROUNDS[rid]["anchors"], float(nat)) if nat is not None else None
        row = {"round": rid, "status": r.get("status"), "native": nat, "anchors": d51.ROUNDS[rid]["anchors"],
               "nrs_engine": r.get("normalized"), "nrs_by_hand": q(nrs, 2), "weight_profile": prof.get(rid),
               "weight_engine": r.get("weight_configured"), "weight_applied": r.get("weight_applied"),
               "points_engine": r.get("points"), "used": used}
        if used:
            row["points_by_hand"] = q(r["weight_applied"] * r["normalized"], 2)
            diffs["nrs"] = max(diffs["nrs"], abs(nrs - r["normalized"]))
            diffs["points"] = max(diffs["points"], abs(row["points_by_hand"] - r["points"]))
        diffs["weight"] = max(diffs["weight"], abs((prof.get(rid) or 0) - (r.get("weight_configured") or 0)))
        rows.append(row)
    used = [r for r in rows if r["used"]]
    wsum = sum(r["weight_applied"] for r in used)
    raw = sum(r["weight_applied"] * r["nrs_engine"] for r in used) / wsum if wsum else None
    must = d51.MUST_PASS.get(role, d51.DEFAULT_MUST_PASS)
    below = [r["round"] for r in used if r["round"] in must and r["nrs_engine"] < 50]
    fit = min(raw, d51.MUST_PASS_CAP) if below else raw
    factors = d["risk"]["factors"]
    penalty = min(d["risk"]["penalty_cap"], sum(f.get("penalty") or 0 for f in factors))
    ds = u["hiring_fit"]["score"] - penalty
    sd = d["scores"]["decision_sd"]
    pol = d54.POLICY_V11
    sel = pol["accept_line"] + pol["select_margin_sd"] * sd
    rej = pol["accept_line"] - pol["reject_margin_sd"] * sd
    band_outcome = "Selected" if ds >= sel else "Rejected" if ds < rej else "Hold"
    final = CAT.get(d["decision"]["category"], d["decision"]["category"])
    decisive = d["decision"]["decisive_rule"]
    th = d["scores"]["thresholds"]
    diffs.update(raw=abs(raw - u["hiring_fit"]["raw_weighted"]) if raw is not None else 9,
                 fit=abs(fit - u["hiring_fit"]["score"]) if fit is not None else 9,
                 penalty=abs(penalty - d["scores"]["risk_penalty"]), score=abs(ds - d["scores"]["decision_score"]),
                 line=max(abs(sel - th["select_at"]), abs(rej - th["reject_below"])))
    ok = all(diffs[k] <= TOL[k] for k in TOL) and diffs["weight"] < 1e-6 and (decisive != "R6" or band_outcome == final)
    guard = d["decision"].get("guard")
    return {
        "candidate": u["candidate"]["candidate_id"], "role": role, "band": band, "rounds": rows,
        "weights_source": f"WEIGHT_PROFILES['{role if role in d51.WEIGHT_PROFILES else 'default'}'] + "
                          f"BAND_SHIFTS['{band}'] {d51.BAND_SHIFTS.get(band, [])}",
        "raw_by_hand": q(raw, 2), "raw_engine": u["hiring_fit"]["raw_weighted"],
        "must_pass": must, "must_pass_below_bar": below, "cap": d51.MUST_PASS_CAP if below else None,
        "fit_by_hand": q(fit, 2), "fit_engine": u["hiring_fit"]["score"], "fit_band": u["hiring_fit"]["band"],
        "gates": [{"gate": g["gate"], "effect": g["effect"]} for g in u.get("gates") or []],
        "risk_factors": [{"factor": f["factor"], "level": f.get("level"), "penalty": f.get("penalty")} for f in factors],
        "penalty_by_hand": q(penalty, 2), "penalty_engine": d["scores"]["risk_penalty"],
        "penalty_cap": d["risk"]["penalty_cap"],
        "decision_score_by_hand": q(ds, 2), "decision_score_engine": d["scores"]["decision_score"],
        "decision_sd": sd, "lines_by_hand": {"select_at": q(sel, 2), "reject_below": q(rej, 2)},
        "lines_engine": th, "lines_formula": f"{pol['accept_line']} + {pol['select_margin_sd']} sd / "
                                              f"{pol['accept_line']} - {pol['reject_margin_sd']} sd (Day 54 FRA-1.1)",
        "band_outcome_R6": band_outcome, "rules_fired": [r["rule"] + (" (decisive)" if r.get("decisive") else "")
                                                          for r in d.get("rules_fired") or []],
        "decisive_rule": decisive, "guard": guard and {"id": guard.get("id"), "why": guard.get("why"),
                                                        "from": guard.get("from")},
        "final": final, "max_abs_diff": {k: q(v, 4) for k, v in diffs.items()}, "matches_engine": ok,
    }


class FinalDemo:
    """Live demo on release 1.2.0: stage traces, scoring explanations, cohort run, architecture and API parity."""

    def __init__(self, root, verbose=False):
        self.root = root
        self.d68, self.R, self.d68_doc, self.load_seconds = load_release(root, verbose)
        self.J = self.R.journey()
        self.cache = {}

    def journey(self, cid, fresh=False):
        cid = cid.upper()
        if cid not in self.R.d63.CAND_BY_ID:
            raise SetupError(f"unknown candidate {cid}; known: {', '.join(sorted(self.R.d63.CAND_BY_ID))}")
        if fresh or cid not in self.cache:
            t0 = time.perf_counter()
            j = self.J.run(self.R.d63.cohort_entry(self.R.d63.CAND_BY_ID[cid]))
            self.cache[cid] = (j, (time.perf_counter() - t0) * 1000)
        return self.cache[cid]

    def trace(self, cid):
        j, ms = self.journey(cid)
        recs = {r.stage: r for r in j["records"]}
        steps = []
        for p in PIPELINE:
            st = []
            for s in p["stages"]:
                r = recs.get(s)
                if r is None:
                    st.append({"stage": s, "status": "not run"})
                    continue
                checks = r.checks or []
                st.append({"stage": s, "status": r.status, "ms": q(r.ms, 1), "label": r.label,
                           "native": r.native if not isinstance(r.native, float) else q(r.native, 2),
                           "checks": f"{sum(1 for c in checks if c.get('ok'))}/{len(checks)}",
                           "key": stage_summary(s, r.out)})
            steps.append({"step": p["step"], "question": p["question"], "stages": st})
        v = j["view"]
        return {"candidate": cid, "name": v.get("name"), "requisition": v.get("requisition"),
                "role_title": v.get("role_title"), "design": self.R.d63.CAND_BY_ID[cid].get("persona"),
                "outcome": v.get("outcome"), "summary": v.get("summary"), "fit": v["fit"]["score"],
                "confidence": v["confidence"]["band"], "rule": v["audit"]["rule"],
                "reason_codes": v["audit"]["reason_codes"], "decision_id": v["audit"]["decision_id"],
                "journey_ms": q(ms, 1), "steps": steps, "scoring": explain_scoring(self.R, j),
                "card": self.R.d65.render_card(v)}

    def cohort(self):
        stored = {r["candidate"]: r for r in self.d68_doc["final_system_validation"]["decisions_day63"]}
        rows, stage_ms, entity_findings = [], collections.defaultdict(list), []
        for cid in sorted(self.R.d63.CAND_BY_ID):
            j, ms = self.journey(cid)
            v, s = j["view"], stored.get(cid, {})
            for r in j["records"]:
                stage_ms[r.stage].append(r.ms)
                if r.stage == "screening":      # a skill read as an employer or job title (Day 25 entity extraction)
                    skills = {x.lower() for x in j["ctx"].get("skills") or []}
                    for a in (r.out or {}).get("answers") or []:
                        for k in ("company", "role"):
                            val = (a.get("entities") or {}).get(k)
                            if isinstance(val, str) and val.lower() in skills:
                                entity_findings.append({"candidate": cid, "question": a.get("q"), "entity": k,
                                                        "value": val})
            ex = explain_scoring(self.R, j)
            rows.append({"candidate": cid, "requisition": v["requisition"], "role": j["ctx"]["role"],
                         "band": j["ctx"]["band"], "panel": s.get("panel"), "outcome": v["outcome"],
                         "rule": v["audit"]["rule"], "fit": v["fit"]["score"],
                         "decision_score": j["ctx"]["decision"]["scores"]["decision_score"],
                         "confidence": v["confidence"]["band"], "agree_panel": v["outcome"] == s.get("panel"),
                         "day68_outcome": s.get("v1_2_0"), "day68_fit": s.get("v1_2_0_fit"),
                         "same_as_release_record": v["outcome"] == s.get("v1_2_0")
                         and abs(v["fit"]["score"] - (s.get("v1_2_0_fit") or -1)) <= 0.05,
                         "scoring_recomputed": ex["matches_engine"], "journey_ms": q(ms, 1)})
        n = len(rows)
        agree = sum(r["agree_panel"] for r in rows)
        conf = collections.Counter((r["panel"], r["outcome"]) for r in rows)
        return {"n": n, "agree_panel": agree, "agreement": f"{agree}/{n}",
                "same_as_release_record": f"{sum(r['same_as_release_record'] for r in rows)}/{n}",
                "scoring_recomputed": f"{sum(r['scoring_recomputed'] for r in rows)}/{n}",
                "confusion": [{"panel": p, "ai": a, "n": conf[(p, a)]} for p in CAT.values() for a in CAT.values()],
                "disagreements": [r["candidate"] for r in rows if not r["agree_panel"]],
                "stage_ms_p50": {s: q(statistics.median(stage_ms[s]), 1) for s in STAGES if stage_ms[s]},
                "journey_ms_p50": q(statistics.median(r["journey_ms"] for r in rows), 1), "rows": rows,
                "entity_findings": entity_findings,
                "known_limitations": [{"id": k["id"], "what": k["what"]}
                                      for k in self.d68_doc["release_ready_system"]["known_limitations"]]}

    def architecture(self):
        loaded, base = {}, os.path.normcase(self.root) + os.sep
        for name, mod in list(sys.modules.items()):
            f = getattr(mod, "__file__", None)
            if name.startswith("zecpath") and f and os.path.normcase(os.path.abspath(f)).startswith(base):
                loaded[name] = {"module": name, "file": rel(self.root, f), "day": day_of(f),
                                "lines": sum(1 for _ in open(f, encoding="utf-8", errors="replace")),
                                "sha256_16": sha16_file(f)}
        days = {m["day"] for m in loaded.values()}
        layers = [dict(a, loaded=[d for d in a["days"] if d in days], missing=[d for d in a["days"] if d not in days])
                  for a in ARCHITECTURE]
        P = self.R.P
        observed = collections.defaultdict(set)
        for cid in self.cache:
            for r in self.cache[cid][0]["records"]:
                if r.status == "ok":
                    observed[r.stage].add(cid)
        models = []
        for m in MODELS:
            mod = getattr(P, m["mod"], None)
            f = getattr(mod, "__file__", "") or ""
            doc = [x.strip() for x in (getattr(mod, "__doc__", "") or "").strip().splitlines()
                   if x.strip() and not set(x.strip()) <= set("=-")]
            models.append(dict(m, loaded=mod is not None, file=rel(self.root, f) if f else None,
                               docstring=doc[0][:110] if doc else "", observed_in=sorted(observed[m["stage"]])))
        return {"layers": layers, "models": models, "pipeline": PIPELINE,
                "loaded_modules": sorted(loaded.values(), key=lambda x: (x["day"] or 0, x["module"])),
                "loaded_days": sorted(d for d in days if d), "release": self.R.d65.RELEASE if hasattr(self.R.d65, "RELEASE") else RELEASE}

    def api_parity(self, ids):
        api = self.R.api()
        rows = []
        for cid in ids:
            st, body = api.handle("POST", "/v2/journeys", {"candidate_id": cid})
            data = body.get("data") or {}
            v = self.journey(cid)[0]["view"]
            rows.append({"candidate": cid, "http": st, "status": body.get("status"), "api_version": body.get("api_version"),
                         "outcome_api": data.get("outcome"), "outcome_journey": v["outcome"],
                         "fit_api": (data.get("fit") or {}).get("score"), "fit_journey": v["fit"]["score"],
                         "same": data.get("outcome") == v["outcome"] and (data.get("fit") or {}).get("score") == v["fit"]["score"]})
        return rows


def demo_checks(demo, traces, cohort, arch, api_rows, scene_rows):
    rows = [
        ("DM-01", "Every stage of each demo journey ran (status ok) with its checks passed",
         all(s["status"] == "ok" and s["checks"].split("/")[0] == s["checks"].split("/")[1]
             for t in traces.values() for p in t["steps"] for s in p["stages"]),
         f"{sum(1 for t in traces.values() for p in t['steps'] for s in p['stages'] if s['status'] == 'ok')}"
         f"/{sum(1 for t in traces.values() for p in t['steps'] for s in p['stages'])} stages"),
        ("DM-02", "The three demo candidates show the three outcomes",
         sorted(t["outcome"] for t in traces.values()) == ["Hold", "Rejected", "Selected"],
         ", ".join(f"{c} {t['outcome']} ({t['rule']})" for c, t in traces.items())),
        ("DM-03", "Scoring logic recomputed by hand equals the engine (18 candidates)",
         cohort["scoring_recomputed"] == f"{cohort['n']}/{cohort['n']}", cohort["scoring_recomputed"]),
        ("DM-04", "Live outcomes and fits equal the Day 68 release record",
         cohort["same_as_release_record"] == f"{cohort['n']}/{cohort['n']}", cohort["same_as_release_record"]),
        ("DM-05", "Every architecture layer's days are loaded by the running release",
         all(not a["missing"] for a in arch["layers"]),
         f"{sum(not a['missing'] for a in arch['layers'])}/{len(arch['layers'])} layers; "
         f"{len(arch['loaded_modules'])} modules loaded"),
        ("DM-06", "Every AI model is loaded and its stage observed in the demo",
         all(m["loaded"] and m["observed_in"] for m in arch["models"]),
         f"{sum(m['loaded'] and bool(m['observed_in']) for m in arch['models'])}/{len(arch['models'])}"),
        ("DM-07", "API v2 returns the same outcome and fit as the journey",
         all(r["same"] for r in api_rows), f"{sum(r['same'] for r in api_rows)}/{len(api_rows)}"),
        ("DM-08", "Each live scene computes in under 10% of its time slot",
         all(s["fits"] for s in scene_rows), f"{sum(s['fits'] for s in scene_rows)}/{len(scene_rows)} scenes"),
    ]
    return [{"id": i, "check": c, "ok": bool(ok), "result": r} for i, c, ok, r in rows]


# ---------------------------------------------------------------------------------------------------------------------
# 2) Knowledge transfer: code map, walkthrough, exercises, quiz, checklist
# ---------------------------------------------------------------------------------------------------------------------
KT_SESSIONS = [
    {"id": "KT-1", "title": "System overview and architecture", "minutes": 60, "audience": "whole receiving team",
     "materials": [("data", "ai_platform_data", "day_62", "zecpath_technical_handbook.json"),
                   ("61 to 70 Days", "66", "Emmanuvel Jose Day 66 Demo presentation.pptx"),
                   ("data", "ai_platform_data", "day_69", "ai_internship_portfolio.json")],
     "covers": "pipeline, layers, 14 models, release lineage 1.1.0 -> 1.2.0", "exercises": ["EX-01", "EX-02"],
     "quiz": ["Q-01", "Q-10"]},
    {"id": "KT-2", "title": "Resume intelligence and ATS", "minutes": 45, "audience": "AI team",
     "materials": [("parsers", "resume_classifier.py"), ("ats_engine", "ats_scoring_engine.py"),
                   ("data", "ai_platform_data", "day_68", "bug_fix_validation_report.json")],
     "covers": "parsing (Days 8-11), ATS formula (Day 13), layout repair and stuffing guard (Day 68)",
     "exercises": ["EX-05"], "quiz": ["Q-13"]},
    {"id": "KT-3", "title": "Interview AI: screening, HR, technical, machine test, integrity", "minutes": 60,
     "audience": "AI team",
     "materials": [("screening_ai", "screening_scoring_engine.py"),
                   ("interview_ai", "hr_interview_module.py"),
                   ("interview_ai", "technical_scoring_engine.py"),
                   ("interview_ai", "machine_test_engine.py"),
                   ("interview_ai", "integrity_detection_engine.py")],
     "covers": "what each round measures, its native scale, its bar, and why behaviour is never scored",
     "exercises": ["EX-06"], "quiz": ["Q-07", "Q-14"]},
    {"id": "KT-4", "title": "Scoring and decision logic", "minutes": 60, "audience": "AI team + TA ops",
     "materials": [("scoring", "cross_round_aggregation_engine.py"),
                   ("scoring", "final_recommendation_engine.py"),
                   ("scoring", "optimization_refinement_engine.py"),
                   ("ai_platform", "production_ai_system.py")],
     "covers": "NRS anchors, weight profiles, gates, risk penalty, FRA-1.1 lines, rules, guards, the card",
     "exercises": ["EX-03", "EX-04"], "quiz": ["Q-02", "Q-03", "Q-04", "Q-05", "Q-06", "Q-08"]},
    {"id": "KT-5", "title": "Platform: API, governance, observability", "minutes": 45, "audience": "Platform + Compliance",
     "materials": [("ai_platform", "ai_integration_gateway.py"),
                   ("ai_platform", "ai_governance_security.py"),
                   ("ai_platform", "ai_observability_system.py")],
     "covers": "gateway pipeline, API v2 envelope and ZE errors, audit chain, consent, alerts",
     "exercises": ["EX-07", "EX-09"], "quiz": ["Q-12"]},
    {"id": "KT-6", "title": "Operations: release, verify, rebuild, known limits", "minutes": 45,
     "audience": "AI ops", "materials": [("ai_platform", "release_ready_system.py"),
                                         ("ai_platform", "final_submission_package.py"),
                                         ("ai_platform", "final_demo_handover.py")],
     "covers": "--verify-release, rebuild order, self-tests, benchmark ledger, K-01..K-03 and their owners",
     "exercises": ["EX-08", "EX-10"], "quiz": ["Q-09", "Q-11"]},
]

WALKTHROUGH = [   # reading order for a new engineer; each target is resolved on the running release
    ("W-01", "Start here: the release object", "d68.ReleaseSystem", "loads Day 65 and through it Days 8-64; "
     "install('1.2.0') = rc1 + the Day 68 fixes"),
    ("W-02", "How a fix is installed and removed", "d68.Fixes.install", "each patch keeps the original for uninstall "
     "and is listed with its sha"),
    ("W-03", "The production system", "d65.ProductionSystem", "owns the loaded stack; installs EN-01..EN-14"),
    ("W-04", "One candidate's journey", "@run", "stage order, error policy, the recruiter view at the end"),
    ("W-05", "Resume parsing", "@parse", "layout repair, Days 8-11 extraction, requisition-level band"),
    ("W-06", "ATS", "@ats", "Day 13 score with the keyword-stuffing guard"),
    ("W-07", "Screening call", "@screening", "Day 25 understanding + Day 26 score"),
    ("W-08", "HR interview", "@hr", "Day 45 module on the captured transcript"),
    ("W-09", "Technical interview", "@technical", "Day 46 plan, Day 47 scoring"),
    ("W-10", "Machine test", "@machine_test", "Day 50 sandboxed runs, replayed from the benchmark ledger"),
    ("W-11", "Integrity and behaviour", "@integrity", "Day 49 tag; Day 48 context only"),
    ("W-12", "Decision stage", "@_decide", "Day 51 fit -> Day 54 FRA-1.1 -> Day 65 guards"),
    ("W-13", "Normalisation (NRS)", "d51.normalize", "native score -> 0-100 with 50 = minimum bar, 70 = advance bar"),
    ("W-14", "Hiring fit", "d51.HiringFitCalculator", "weights, gates G1-G4, interval"),
    ("W-15", "Risk penalty", "d52.RiskAssessor", "integrity 0/0/6/12, conflict 3, cap 15; behaviour 0"),
    ("W-16", "Decision rules", "d54.RefinedDecisionEngine", "R1-R9 and the margin lines"),
    ("W-17", "Recruiter card", "d65.RecruiterView", "outcome, why, next step, confidence band"),
    ("W-18", "API v2", "@api.handle", "envelope, schemas, ZE error guide"),
]

QUIZ = [   # (id, question, how the answer key is derived)
    ("Q-01", "Which five rounds feed the Hiring Fit?", "d51.ROUNDS"),
    ("Q-02", "What NRS does a round get when its native score sits exactly on its advance bar?", "d51 anchors"),
    ("Q-03", "What is the fit capped at when a must-pass round is below its minimum bar?", "d51.MUST_PASS_CAP"),
    ("Q-04", "Which rounds are must-pass for a technical role?", "d51.DEFAULT_MUST_PASS"),
    ("Q-05", "What risk penalty does a MEDIUM integrity tag carry?", "d52.INTEGRITY_PENALTY"),
    ("Q-06", "Which rule decides DS07, and what is the outcome?", "live journey"),
    ("Q-07", "How much weight does the behaviour analysis carry in the decision?", "live risk factors"),
    ("Q-08", "Select line for a candidate whose decision sd is 4.0?", "d54.POLICY_V11"),
    ("Q-09", "Which command checks that the files on disk are release 1.2.0?", "Day 68 CLI"),
    ("Q-10", "How many release gates did 1.2.0 pass?", "Day 68 JSON"),
    ("Q-11", "Agreement with the panel on the never-fitted Day 63 test set?", "live cohort"),
    ("Q-12", "Which error code does API v2 return for an unknown candidate?", "live API"),
    ("Q-13", "Which fix stops a keyword line from raising the ATS score?", "Day 68 fix manifest"),
    ("Q-14", "Which file holds the screening stage that release 1.2.0 runs?", "code map"),
]

RUNBOOK = [   # (task, command, typical time, if it fails)
    ("Check the environment", 'python "ai_platform/final_demo_handover.py" --doctor', "15 s",
     "install the packages in requirements.txt; check the code, data and utils folders are side by side"),
    ("Verify the release on disk", 'python "ai_platform/release_ready_system.py" --verify-release', "2 s",
     "a changed file: rebuild Day 68 (python release_ready_system.py) before shipping"),
    ("Recruiter card for one candidate", 'python "ai_platform/release_ready_system.py" --card DS07', "15 s",
     "read the ZE code and its next step (ERROR_GUIDE in Day 65)"),
    ("Live demo", 'python "ai_platform/final_demo_handover.py" --present', "25 min slot",
     "present from final_demo_handover.json (stored output of the same build)"),
    ("Serve the API", 'python "ai_platform/release_ready_system.py" --serve --port 8068', "15 s to start",
     "port in use: pass another --port"),
    ("Rebuild the handover", 'python "ai_platform/final_demo_handover.py"', "2 min",
     "run --doctor; a Day 69 SUB check names the file to fix"),
    ("Write the submission package", 'python "ai_platform/final_demo_handover.py" --package DIR', "1-2 min",
     "DIR must be empty and outside the project folder"),
]

OWNERS = [   # component -> owning team after handover (teams as in the Day 69 roadmap)
    ("Resume parsing + ATS (Days 8-15, Day 68 FX-01/02/08)", "AI team", "Platform"),
    ("Screening, HR, technical, machine test (Days 25-50)", "AI team", "AI ops"),
    ("Integrity and behaviour (Days 48-49)", "AI team", "Compliance"),
    ("Fit, decision rules, recruiter card (Days 51-54, 65)", "AI team", "TA ops"),
    ("API gateway, performance, observability (Days 59-61)", "Platform", "AI ops"),
    ("Governance, consent, audit, retention (Day 55)", "Compliance", "Platform"),
    ("Release, verification, packaging (Days 68-70)", "AI ops", "AI team"),
]

SECRET = re.compile(r"(?i)(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|"
                    r"(?:password|passwd|api[_-]?key|secret)\s*=\s*['\"][^'\"\s]{8,}['\"])")
FIXTURE = re.compile(r"(?i)test|demo|example|dummy|fake")


class KnowledgeTransfer:
    def __init__(self, demo):
        self.demo = demo
        self.R = demo.R
        self.root = demo.root
        self.ns = {"d68": demo.d68, "d65": self.R.d65, "d64": self.R.d64, "d63": self.R.d63, "d57": self.R.d57,
                   "d56": self.R.d56, "d51": self.R.P.d51, "d52": self.R.P.d52, "d54": self.R.P.d54}
        self._results = {}

    # -- code map: what runs where, read from the live objects ---------------------------------------------------------
    def _src(self, obj):
        fn = getattr(obj, "__func__", obj)
        f = inspect.getsourcefile(fn)
        lines, start = inspect.getsourcelines(fn)
        return fn, f, start, len(lines)

    def patch_index(self):
        idx = collections.defaultdict(list)
        for row in (self.R.fixes.manifest() if self.R.fixes else []):
            idx[row["target"].split(".")[-1]].append(row["fix"])
        try:
            for row in self.R.ps.enh.manifest():
                tgt = str(row.get("target") or row.get("attr") or "")
                idx[tgt.split(".")[-1]].append(row.get("en") or row.get("id") or row.get("enhancement"))
        except (AttributeError, TypeError):
            pass
        return idx

    def code_map(self):
        J, idx = self.demo.J, self.patch_index()
        rows = []
        for name in ("run",) + STAGES + ("_decide",):
            fn, f, start, n = self._src(getattr(J, name))
            day = day_of(f)
            q_ = fn.__qualname__
            layer = ("Day 68 fix" if "Fixes.install" in q_ else "Day 65 enhancement" if "Enhancements.install" in q_
                     else f"Day {day} class")
            rows.append({"stage": name, "function": q_.replace(".<locals>", ""), "file": rel(self.root, f),
                         "day": day, "line": start, "lines": n, "layer": layer,
                         "patches": sorted({p for p in idx.get(name, []) if p})})
        return rows

    def resolve(self, target):
        if target == "@api.handle":
            return type(self.R.api()).handle
        if target.startswith("@"):
            return getattr(self.demo.J, target[1:])
        mod, *attrs = target.split(".")
        obj = self.ns[mod]
        for a in attrs:
            obj = getattr(obj, a)
        return obj

    def walkthrough(self):
        rows = []
        for wid, title, target, why in WALKTHROUGH:
            try:
                fn, f, start, n = self._src(self.resolve(target))
                rows.append({"id": wid, "title": title, "target": target.lstrip("@"), "file": rel(self.root, f),
                             "line": start, "lines": n, "day": day_of(f), "why": why, "ok": True})
            except (AttributeError, KeyError, TypeError, OSError) as e:
                rows.append({"id": wid, "title": title, "target": target, "why": why, "ok": False,
                             "error": f"{type(e).__name__}: {e}"})
        return rows

    # -- hands-on exercises, run live ------------------------------------------------------------------------------------
    def _run(self, args, cwd, timeout=300):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        cp = subprocess.run([sys.executable, "-X", "utf8"] + args, cwd=cwd, env=env, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout)
        return cp.returncode, (cp.stdout + cp.stderr).strip().splitlines()

    def ex01(self):
        rc, out = self._run([os.path.join(self.root, *DAY68), "--verify-release"], os.path.join(self.root, *DAY68[:-1]))
        return rc == 0 and any("GO" in x for x in out), {"rc": rc, "output": out[-2:]}

    def ex02(self):
        v = self.demo.journey("DS07")[0]["view"]
        card = self.R.d65.render_card(v)
        line = next((x.strip() for x in card.splitlines() if x.startswith("Audit")), "")
        return "rule R1" in card and v["outcome"] == "Hold", {"outcome": v["outcome"], "audit_line": line}

    def ex03(self):
        ex = explain_scoring(self.R, self.demo.journey("DS01")[0])
        return ex["matches_engine"], {"fit_by_hand": ex["fit_by_hand"], "fit_engine": ex["fit_engine"],
                                      "max_abs_diff": ex["max_abs_diff"]}

    def ex04(self):
        """What-if: move 0.10 of weight from machine test to technical for DevOps roles, re-run DS06, restore."""
        d51 = self.R.P.d51
        before = self.demo.journey("DS06", fresh=True)[0]["ctx"]["unified"]["hiring_fit"]
        saved = dict(d51.WEIGHT_PROFILES["devops_engineer"])
        try:
            d51.WEIGHT_PROFILES["devops_engineer"]["technical"] = round(saved["technical"] + 0.10, 4)
            d51.WEIGHT_PROFILES["devops_engineer"]["machine_test"] = round(saved["machine_test"] - 0.10, 4)
            moved = self.demo.journey("DS06", fresh=True)[0]["ctx"]["unified"]["hiring_fit"]
        finally:
            d51.WEIGHT_PROFILES["devops_engineer"].clear()
            d51.WEIGHT_PROFILES["devops_engineer"].update(saved)
        after = self.demo.journey("DS06", fresh=True)[0]["ctx"]["unified"]["hiring_fit"]
        ok = moved["raw_weighted"] != before["raw_weighted"] and after == before
        return ok, {"raw_before": before["raw_weighted"], "raw_what_if": moved["raw_weighted"],
                    "fit_before": before["score"], "fit_what_if": moved["score"], "restored": after == before}

    def ex05(self):
        """Ablation: DS03 on rc1 (no Day 68 fixes) vs 1.2.0 - the keyword-stuffing guard FX-08. Restored = the same
        fix manifest (targets + patch sha) and the same DS03 result as before the ablation."""
        def state():
            v = self.demo.journey("DS03", fresh=True)[0]["view"]
            return sha16([self.R.fixes.manifest(), v["outcome"], v["fit"]["score"], v["audit"]["rule"]])
        fp0 = state()
        rows = {}
        try:
            for release in ("rc1", "1.2.0"):
                self.R.install(release)
                J = self.R.journey()
                j = J.run(self.R.d63.cohort_entry(self.R.d63.CAND_BY_ID["DS03"]))
                ats = next(r for r in j["records"] if r.stage == "ats")
                rows[release] = {"ats": q(ats.native, 2), "outcome": j["view"]["outcome"], "fit": j["view"]["fit"]["score"]}
        finally:
            self.R.install("1.2.0")
            self.demo.J = self.R.journey()
        restored = self.R.state == "1.2.0" and state() == fp0
        ok = rows["rc1"]["ats"] - rows["1.2.0"]["ats"] >= 30 and restored
        return ok, dict(rows, restored=restored)

    def ex06(self):
        row = next(r for r in self.code_map() if r["stage"] == "screening")
        with open(os.path.join(self.root, *row["file"].split("/")), encoding="utf-8") as f:
            src = f.read().splitlines()
        hit = src[row["line"] - 1].strip()
        return hit.startswith("def screening"), {"file": row["file"], "line": row["line"], "source": hit[:80]}

    def ex07(self):
        api = self.R.api()
        st, body = api.handle("POST", "/v2/journeys", {"candidate_id": "DS01"})
        keys = sorted(body)
        ok = body.get("status") == "ok" and body.get("release") == RELEASE and \
            (body.get("data") or {}).get("outcome") == self.demo.journey("DS01")[0]["view"]["outcome"]
        return ok, {"http": st, "envelope": keys, "outcome": (body.get("data") or {}).get("outcome")}

    def ex08(self):
        sel = load_json(os.path.join(self.root, *DAY69_JSON))["code_documentation_package"]["smoke"]["selection"]
        pick = next((p for p in sel if day_of(p) in (52, 51, 47)), sel[0])
        rc, out = self._run([os.path.join(self.root, *pick.split("/")), "--selftest"],
                            os.path.dirname(os.path.join(self.root, *pick.split("/"))))
        return rc == 0, {"module": pick, "rc": rc, "last_line": (out[-1] if out else "")[:100]}

    def ex09(self):
        st, body = self.R.api().handle("POST", "/v2/journeys", {"candidate_id": "XX99"})
        e = (body.get("errors") or [{}])[0]
        return body.get("status") == "error" and str(e.get("code", "")).startswith("ZE-") and bool(e.get("next_step")), \
            {"http": st, "code": e.get("code"), "title": e.get("title"), "next_step": e.get("next_step")}

    def ex10(self):
        a = self.demo.journey("DS07")[0]["view"]["audit"]
        return bool(a.get("decision_id")) and "H-INTEGRITY-REVIEW" in a.get("reason_codes", []), \
            {"decision_id": a.get("decision_id"), "rule": a.get("rule"), "reason_codes": a.get("reason_codes"),
             "engine_summary": a.get("engine_summary")}

    EXERCISES = [
        ("EX-01", "Verify that the files on disk are release 1.2.0", "ex01", "KT-1"),
        ("EX-02", "Open the recruiter card of DS07 and find the decisive rule", "ex02", "KT-1"),
        ("EX-03", "Recompute DS01's fit and decision score by hand", "ex03", "KT-4"),
        ("EX-04", "What-if: shift 0.10 weight from machine test to technical (DevOps), then restore", "ex04", "KT-4"),
        ("EX-05", "Remove the Day 68 fixes and watch keyword stuffing lift DS03's ATS score", "ex05", "KT-2"),
        ("EX-06", "Find the code that runs the screening stage", "ex06", "KT-3"),
        ("EX-07", "Call API v2 for DS01 and read the envelope", "ex07", "KT-5"),
        ("EX-08", "Run a module self-test from the release chain", "ex08", "KT-6"),
        ("EX-09", "Send a bad request and read the error guide", "ex09", "KT-5"),
        ("EX-10", "Trace DS07's decision in the audit fields", "ex10", "KT-6"),
    ]

    def exercise(self, eid):
        eid = eid.upper()
        row = next((e for e in self.EXERCISES if e[0] == eid), None)
        if row is None:
            raise SetupError(f"unknown exercise {eid}; known: {', '.join(e[0] for e in self.EXERCISES)}")
        t0 = time.perf_counter()
        try:
            ok, obs = getattr(self, row[2])()
        except Exception as e:      # an exercise that crashes is a failed exercise, not a failed build
            ok, obs = False, {"error": f"{type(e).__name__}: {e}"}
        res = {"id": eid, "task": row[1], "session": row[3], "ok": bool(ok), "observed": json.loads(json.dumps(obs, default=str)),
               "seconds": q(time.perf_counter() - t0, 1)}
        self._results[eid] = res
        return res

    # -- quiz: answer key derived from the system -------------------------------------------------------------------------
    def answer_key(self, cohort=None, code_map=None):
        d51, d52, d54 = self.R.P.d51, self.R.P.d52, self.R.P.d54
        at_bar = {q(piecewise(r["anchors"], x), 2) for r in d51.ROUNDS.values() for x, y in r["anchors"] if y == 70}
        adv = at_bar.pop() if len(at_bar) == 1 else None
        j07 = self.demo.journey("DS07")[0]
        beh = next(f for f in j07["ctx"]["decision"]["risk"]["factors"] if f["factor"] == "behaviour")
        cm = code_map or self.code_map()
        fx = sorted({r["fix"] for r in self.R.fixes.manifest() if r["target"].endswith(".ats")})
        api = self.R.api().handle("POST", "/v2/journeys", {"candidate_id": "XX99"})[1]
        g = self.demo.d68_doc["summary"]["gates_passed"]
        pol = d54.POLICY_V11
        key = {
            "Q-01": ", ".join(sorted(d51.ROUNDS, key=lambda r: d51.ROUNDS[r]["order"])),
            "Q-02": None if adv is None else f"{adv:g}",
            "Q-03": str(d51.MUST_PASS_CAP),
            "Q-04": ", ".join(d51.DEFAULT_MUST_PASS),
            "Q-05": str(d52.INTEGRITY_PENALTY["MEDIUM"]),
            "Q-06": f"{j07['view']['audit']['rule']} {j07['view']['outcome']}",
            "Q-07": str(beh.get("penalty")),
            "Q-08": str(q(pol["accept_line"] + pol["select_margin_sd"] * 4.0, 2)),
            "Q-09": "release_ready_system.py --verify-release",
            "Q-10": g,
            "Q-11": cohort["agreement"] if cohort else None,
            "Q-12": (api.get("errors") or [{}])[0].get("code"),
            "Q-13": ", ".join(fx),
            "Q-14": next(f"Day {r['day']} {r['file'].split('/')[-1]}" for r in cm if r["stage"] == "screening"),
        }
        return [{"id": i, "question": t, "source": s, "answer": key[i], "resolved": key[i] not in (None, "")}
                for i, t, s in QUIZ]

    # -- handover checklist ------------------------------------------------------------------------------------------------
    def checklist(self, exercises, quiz, walk, code_map):
        d68 = self.demo.d68_doc
        kl = d68["release_ready_system"]["known_limitations"]
        mats = [m for s in KT_SESSIONS for m in s["materials"]]
        missing = ["/".join(m) for m in mats if not os.path.isfile(material_path(self.root, m))]
        chain = [m for m in self.demo.architecture()["loaded_modules"]]
        secrets, fixtures = [], []
        for m in chain + [{"file": "/".join(DAY68)}, {"file": rel(self.root, os.path.abspath(__file__))}]:
            p = os.path.join(self.root, *m["file"].split("/"))
            with open(p, encoding="utf-8", errors="replace") as f:
                for i, line in enumerate(f, 1):
                    hit = SECRET.search(line)
                    if hit:     # a value that names itself test / demo / example is a fixture, reported, not a secret
                        (fixtures if FIXTURE.search(hit.group(0)) else secrets).append(f"{m['file']}:{i}")
        flags_bad = []
        for task, cmd, _, _ in RUNBOOK:
            m = re.match(r'python "([^"]+)"(.*)', cmd)
            p = os.path.join(self.root, *m.group(1).split("/"))
            src = open(p, encoding="utf-8").read() if os.path.isfile(p) else ""
            for flag in re.findall(r"(--[a-z][a-z-]*)", m.group(2)):
                if f'"{flag}"' not in src:
                    flags_bad.append(f"{task}: {flag}")
        rows = [
            ("HO-01", "Release on disk verified against the Day 68 manifest", exercises["EX-01"]["ok"],
             "GO" if exercises["EX-01"]["ok"] else "changed files"),
            ("HO-02", "KT materials exist for every session", not missing, f"{len(mats) - len(missing)}/{len(mats)}"),
            ("HO-03", "Code walkthrough: every stop resolves to file:line in the running release",
             all(w["ok"] for w in walk), f"{sum(w['ok'] for w in walk)}/{len(walk)}"),
            ("HO-04", "Code map covers every pipeline stage", len(code_map) == len(STAGES) + 2,
             f"{len(code_map)} entries"),
            ("HO-05", "Hands-on exercises all green", all(e["ok"] for e in exercises.values()),
             f"{sum(e['ok'] for e in exercises.values())}/{len(exercises)}"),
            ("HO-06", "Quiz answer key resolves from the system", all(x["resolved"] for x in quiz),
             f"{sum(x['resolved'] for x in quiz)}/{len(quiz)}"),
            ("HO-07", "Runbook: every command's flags are declared by its script", not flags_bad,
             f"{len(RUNBOOK)} commands" + (f"; bad {flags_bad}" if flags_bad else "")),
            ("HO-08", "Known limitations each have a reason and an owner",
             all(k.get("why_not_fixed") and k.get("owner") for k in kl), f"{len(kl)} items"),
            ("HO-09", "No credentials or keys in the release code", not secrets,
             f"{len(chain) + 2} files scanned; {len(secrets)} secrets" + (f"; test fixtures {fixtures}" if fixtures else "")
             + (f"; check {secrets}" if secrets else "")),
            ("HO-10", "Every component has an owner and a backup team", all(o and b for _, o, b in OWNERS),
             f"{len(OWNERS)} components"),
            ("HO-11", "Demo data is synthetic (no real candidate data handed over)",
             all(c.get("tier") and c.get("persona") for c in self.R.d63.CAND_BY_ID.values()),
             f"{len(self.R.d63.CAND_BY_ID)} Day 63 profiles with designed personas"),
            ("HO-12", "Receiver sign-off recorded", False, "pending: --kt-answers FILE + names and date"),
        ]
        return [{"id": i, "item": c, "ok": bool(ok), "result": r, "automated": i != "HO-12"} for i, c, ok, r in rows]


_WORD = re.compile(r"[a-z0-9.]+")


def norm_answer(x):
    return " ".join(_WORD.findall(str(x or "").lower().replace("_", " ").replace("/", " ")))


def answer_matches(given, key):
    """Lenient match: numbers within 0.05, otherwise every key token present in the answer (order-free)."""
    g, k = norm_answer(given), norm_answer(key)
    if not g:
        return False
    try:
        return abs(float(g) - float(k)) <= 0.05
    except ValueError:
        pass
    toks = [t for t in re.split(r"[ ,]+", k) if t]
    return all(t in g.split() or t in g for t in toks)


def score_answers(key_rows, answers, pass_mark=0.8):
    rows = [{"id": r["id"], "given": answers.get(r["id"]), "key": r["answer"],
             "ok": answer_matches(answers.get(r["id"]), r["answer"])} for r in key_rows]
    n_ok = sum(r["ok"] for r in rows)
    return {"rows": rows, "score": f"{n_ok}/{len(rows)}", "pass_mark": pass_mark,
            "passed": n_ok >= pass_mark * len(rows)}


def kt_completion(exercises, quiz, materials_ok, receiver=None):
    rows = []
    for s in KT_SESSIONS:
        ex = [exercises[e]["ok"] for e in s["exercises"]]
        qz = [next(x for x in quiz if x["id"] == i)["resolved"] for i in s["quiz"]]
        mats = all(materials_ok.get("/".join(m)) for m in s["materials"])
        given = None
        if receiver:
            sub = [r for r in receiver["rows"] if r["id"] in s["quiz"]]
            given = f"{sum(r['ok'] for r in sub)}/{len(sub)}"
        done = mats and all(ex) and all(qz)
        rows.append({"session": s["id"], "title": s["title"], "minutes": s["minutes"], "materials": mats,
                     "exercises": f"{sum(ex)}/{len(ex)}", "quiz_key": f"{sum(qz)}/{len(qz)}",
                     "receiver_quiz": given, "giving_side_complete": done,
                     "status": "complete" if done and receiver and receiver["passed"] else
                     "ready for sign-off" if done else "open"})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# 3) Internship evaluation: indicators measured on the artefacts, rated by published cut points
# ---------------------------------------------------------------------------------------------------------------------
def rate(value, cuts, higher_better=True):
    """1 + number of cut points passed (4 cuts -> 1..5)."""
    if value is None:
        return None
    if higher_better:
        return 1 + sum(value >= c for c in cuts)
    return 1 + sum(value <= c for c in cuts)


CRITERIA = [
    ("E-01", "Delivery and reliability"),
    ("E-02", "Technical breadth and depth"),
    ("E-03", "Results against targets"),
    ("E-04", "Quality and testing"),
    ("E-05", "Documentation and communication"),
    ("E-06", "Responsible AI and honesty about limits"),
    ("E-07", "Growth over the internship"),
    ("E-08", "Engineering practice and maintainability"),
]

LESSONS = [
    ("L-1", "Labels first", "Every calibration (HR lines, technical leniency K-01, confidence K-03) is limited by "
     "9 + 13 panel-labelled candidates. Collecting labelled interviews early would have paid back more than any "
     "single model change."),
    ("L-2", "Keep the test set clean", "Day 65 fitted the HR lines on the Day 56 cohort that Days 65-66 called a "
     "hold-out; Day 67 found it. Every cohort now carries its role (test / calibration) in the labels it prints."),
    ("L-3", "Layering by path has a cost", "Loading each day by path kept every earlier day untouched and testable, "
     "but release 1.2.0 now loads a 24-day chain; a package layout is the first maintainability step."),
    ("L-4", "Measure once, replay always", "Machine-test timing made scores drift across processes until the Day 68 "
     "benchmark ledger; non-determinism should be designed out on the day a timing enters a score."),
    ("L-5", "Tests earlier", "Self-tests became routine only from Day 35; earlier ones would have caught defects "
     "such as the Day 30 spell-repair vocabulary (14 keywords corrupted) when they were introduced."),
]

DISCUSSION = [
    "Which of the 8 criteria matter most for the team's next phase, and where do you rate them differently?",
    "Is the evidence pack the right format for future interns, or should evaluation use reviewer rubrics only?",
    "Which roadmap item (Day 69 R-01..R-20) should I own or hand over first, if I stay on?",
    "What would make the knowledge transfer complete for you: more sessions, pairing, or written runbooks?",
    "Feedback on communication: were the daily reports at the right depth for decision makers?",
]


class InternshipEvaluation:
    def __init__(self, root, b69=None):
        self.root = root
        self.p69 = (b69 or load_json(os.path.join(root, *DAY69_JSON)))["internship_portfolio"]
        self.d68 = load_json(os.path.join(root, *DAY68_JSON))
        self.d57 = load_json(os.path.join(root, *DAY57_JSON))

    def indicators(self, demo_summary, kt_summary):
        p, d68 = self.p69, self.d68
        tl = [d for d in p["timeline"] if d["status"] in ("built", "this submission")]
        pages = [d["report_pages"] for d in tl if d.get("report_pages")]
        comp = p["competencies"]
        files = d68["final_system_validation"]["module_validation"]["files"]
        st = [f for f in files if f.get("selftest")]
        first_st = min((f["day"] for f in st), default=None)
        half = [f for f in files if f["day"] > 35]
        prac = p["engineering_practice"]
        ph = {x["id"]: x for x in p["phases"]}
        per_day = lambda x: x["code_lines"] / max(1, x["days_built"])
        early = statistics.mean(per_day(ph[i]) for i in ("P2", "P3"))
        late = statistics.mean(per_day(ph[i]) for i in ("P8", "P9"))
        agree = d68["final_system_validation"]["agreement"]["day63"]
        gold = d68["final_system_validation"]["gold47"]
        bugs = self.d57["summary"]["bugs_fixed"] + int(d68["summary"]["bugs_fixed"].split("/")[0])
        kl = d68["release_ready_system"]["known_limitations"]
        res_ok = sum(r["ok"] for r in p["results"])
        g_ok, g_n = map(int, d68["summary"]["gates_passed"].split("/"))
        rows = [
            ("I-01", "E-01", "Days delivered of 70 (report present)", len([d for d in tl if d.get("report_file")]),
             f"{len([d for d in tl if d.get('report_file')])}/{TOTAL_DAYS}", [42, 53, 63, 69]),
            ("I-02", "E-01", "Reports within the 15-page limit", sum(x <= 15 for x in pages) / max(1, len(pages)),
             f"{sum(x <= 15 for x in pages)}/{len(pages)}", [0.6, 0.75, 0.9, 0.98]),
            ("I-03", "E-02", "Competencies evidenced on 10+ days (of 12)", sum(c["days_evidenced"] >= 10 for c in comp),
             f"{sum(c['days_evidenced'] >= 10 for c in comp)}/{len(comp)}", [4, 6, 8, 10]),
            ("I-04", "E-02", "AI models running in the release, each observed in the demo", demo_summary["models_ok"],
             f"{demo_summary['models_ok']}/{len(MODELS)}", [4, 7, 10, 13]),
            ("I-05", "E-03", "Final AI = panel on the never-fitted test set (SLO 80%)", agree["v1_2_0"] / agree["n"],
             f"{agree['v1_2_0']}/{agree['n']}", [0.5, 0.6, 0.7, 0.8]),
            ("I-06", "E-03", "Technical gold answers graded as the reviewer expects", gold["agree"] / gold["n"],
             f"{gold['agree']}/{gold['n']}", [0.6, 0.75, 0.85, 0.95]),
            ("I-07", "E-03", "Headline results that resolve from their artefacts", res_ok / len(p["results"]),
             f"{res_ok}/{len(p['results'])}", [0.5, 0.7, 0.9, 1.0]),
            ("I-08", "E-04", "Modules with a self-test (Day 68 sweep)", len(st) / len(files), f"{len(st)}/{len(files)}",
             [0.2, 0.35, 0.5, 0.7]),
            ("I-09", "E-04", "Release gates passed (Day 68)", g_ok / g_n, f"{g_ok}/{g_n}", [0.6, 0.8, 0.9, 1.0]),
            ("I-10", "E-04", "Bugs fixed with a regression test (Days 57 + 68)", bugs, str(bugs), [5, 15, 30, 50]),
            ("I-11", "E-05", "Figures per report (mean)", p["totals"]["report_figures"] / max(1, p["totals"]["reports"]),
             f"{p['totals']['report_figures'] / max(1, p['totals']['reports']):.1f}", [2, 4, 6, 9]),
            ("I-12", "E-05", "Docstring coverage of functions and classes (mean)", prac["doc_coverage_mean"],
             f"{prac['doc_coverage_mean']:.0%}", [0.2, 0.4, 0.6, 0.8]),
            ("I-13", "E-05", "Demo scenes live and within their slot (Day 70)", demo_summary["scenes_ok_share"],
             demo_summary["scenes_ok"], [0.5, 0.7, 0.9, 1.0]),
            ("I-14", "E-06", "Known limitations published with reason and owner", sum(bool(k.get("why_not_fixed") and k.get("owner")) for k in kl) / max(1, len(kl)),
             f"{len(kl)} of {len(kl)}", [0.25, 0.5, 0.75, 1.0]),
            ("I-15", "E-06", "Decision guards: behaviour weight 0, integrity never auto-rejects", demo_summary["guards_ok"],
             "yes" if demo_summary["guards_ok"] else "no", [0.25, 0.5, 0.75, 1.0]),
            ("I-16", "E-06", "Regression on the test set disclosed in the release summary",
             1.0 if "->" in d68["summary"]["day63_test_set"] else 0.0, d68["summary"]["day63_test_set"],
             [0.25, 0.5, 0.75, 1.0]),
            ("I-17", "E-07", "Code per built day, late phases (P8-P9) vs early (P2-P3)", late / early,
             f"{late:,.0f} vs {early:,.0f} lines/day", [1.5, 3, 5, 8]),
            ("I-18", "E-07", "Self-tests in modules after Day 35 (first self-test: Day %s)" % first_st,
             sum(f.get("selftest") for f in half) / max(1, len(half)),
             f"{sum(bool(f.get('selftest')) for f in half)}/{len(half)}", [0.3, 0.5, 0.65, 0.8]),
            ("I-19", "E-08", "Modules using only the standard library", prac["stdlib_only"] / prac["modules_scanned"],
             f"{prac['stdlib_only']}/{prac['modules_scanned']}", [0.3, 0.5, 0.7, 0.85]),
            ("I-20", "E-08", "Length of the load-by-path chain (shorter is better)", len(prac["critical_chain_days"]),
             f"{len(prac['critical_chain_days'])} days", [20, 15, 10, 6]),
        ]
        out = []
        for iid, crit, what, val, shown, cuts in rows:
            hb = iid != "I-20"
            out.append({"id": iid, "criterion": crit, "indicator": what, "value": q(val, 3), "shown": shown,
                        "cuts": cuts, "higher_better": hb, "rating": rate(val, cuts, hb)})
        return out

    def build(self, demo_summary, kt_summary):
        ind = self.indicators(demo_summary, kt_summary)
        crit = []
        for cid, name in CRITERIA:
            r = [i["rating"] for i in ind if i["criterion"] == cid and i["rating"] is not None]
            m = statistics.mean(r) if r else None
            crit.append({"id": cid, "criterion": name, "indicators": [i["id"] for i in ind if i["criterion"] == cid],
                         "evidence_rating": None if m is None else round(m * 2) / 2})
        ranked = sorted(ind, key=lambda i: (-i["rating"], i["id"]))
        p = self.p69
        phases = [{"id": x["id"], "name": x["name"], "days": x["days"], "code_lines": x["code_lines"],
                   "modules": x["modules"], "report_pages": x["report_pages"], "figures": x["figures"]}
                  for x in p["phases"]]
        overall = statistics.mean(c["evidence_rating"] for c in crit if c["evidence_rating"] is not None)
        return {
            "nature": "evidence pack for the evaluation discussion: every rating comes from a measured indicator and "
                      "published cut points; it is not a self-rating, and the mentor's evaluation is recorded "
                      "separately (--evaluation FILE)",
            "profile": p["profile"], "totals": p["totals"], "criteria": crit, "indicators": ind,
            "overall_evidence_rating": round(overall, 2),
            "strengths": [{"id": i["id"], "indicator": i["indicator"], "shown": i["shown"]} for i in ranked[:5]],
            "development_areas": [{"id": i["id"], "indicator": i["indicator"], "shown": i["shown"]}
                                  for i in sorted(ind, key=lambda i: (i["rating"], i["id"]))[:4]],
            "growth_by_phase": phases,
            "achievements": [{"id": r["id"], "day": r["day"], "area": r["area"], "text": r["text"]}
                             for r in p["results"] if r["ok"]],
            "lessons": [{"id": a, "title": b, "text": c} for a, b, c in LESSONS],
            "discussion_agenda": DISCUSSION,
            "mentor_form": {"criteria": [{"id": c, "criterion": n, "score_1_5": None, "comment": ""}
                                         for c, n in CRITERIA],
                            "overall": None, "recommendation": "", "evaluator": "", "date": "",
                            "how": "fill and save as JSON, then: final_demo_handover.py --evaluation FILE"},
        }


def merge_mentor(evaluation, mentor):
    rows = []
    for c in evaluation["criteria"]:
        m = mentor.get(c["id"]) or {}
        s = m.get("score") if isinstance(m, dict) else m
        rows.append({"id": c["id"], "criterion": c["criterion"], "evidence": c["evidence_rating"], "mentor": s,
                     "gap": None if s is None or c["evidence_rating"] is None else round(s - c["evidence_rating"], 1),
                     "comment": m.get("comment", "") if isinstance(m, dict) else ""})
    rated = [r for r in rows if r["mentor"] is not None]
    return {"rows": rows, "rated": f"{len(rated)}/{len(rows)}",
            "mentor_mean": round(statistics.mean(r["mentor"] for r in rated), 2) if rated else None,
            "largest_gaps": sorted((r for r in rated if r["gap"] is not None), key=lambda r: -abs(r["gap"]))[:3]}


# ---------------------------------------------------------------------------------------------------------------------
# 4) Final submission package: Day 69 rebuilt for 70 days + handover documents + final checks
# ---------------------------------------------------------------------------------------------------------------------
class FinalPackage:
    """Day 69's builder with LAST_BUILT_DAY = 70 (in memory). Day 69's own JSON becomes an ordinary artefact and this
    day's JSON is the build output that cannot hash itself."""

    def __init__(self, root):
        self.root = root
        self.d69 = load_by_path("d69", DAY69, root)

    def _patched(self):
        d = self.d69
        saved = {k: getattr(d, k) for k in ("LAST_BUILT_DAY", "PLANNED_TITLES", "OUT_FILE", "AS_OF", "smoke_selection")}
        own = os.path.join(os.pardir, "day_70", OUT_FILE)      # from Day 69's data folder: data/ai_platform_data/day_70/OUT_FILE
        orig_sel = d.smoke_selection

        def smoke_selection(root):
            sel, src = orig_sel(root)
            extra = ["/".join(DAY69), "/".join(("ai_platform", os.path.basename(__file__)))]
            return sel + [e for e in extra if e not in sel], src + " + Days 69-70"
        d.LAST_BUILT_DAY, d.PLANNED_TITLES, d.OUT_FILE, d.AS_OF = TOTAL_DAYS, {}, own, AS_OF
        d.smoke_selection = smoke_selection
        return saved

    def _restore(self, saved):
        for k, v in saved.items():
            setattr(self.d69, k, v)

    def build69(self, smoke=True, verbose=False):
        saved = self._patched()
        try:
            b69, inv = self.d69.build(self.root, smoke=smoke, verbose=verbose)
        finally:
            self._restore(saved)
        for c in b69["checks"]:
            c["check"] = c["check"].replace("(1-68)", f"(1-{TOTAL_DAYS})")
        return b69, inv

    def write(self, built70, dest, code_only=False, make_zip=False):
        b69, inv = self.build69(smoke=False)
        saved = dict(self.d69.GENERATED)
        try:
            self.d69.GENERATED.update({name: (lambda _b, fn=fn: fn(built70)) for name, fn in HANDOVER_DOCS.items()})
            return self.d69.write_package(self.root, b69, inv, dest, code_only, make_zip)
        finally:
            self.d69.GENERATED.clear()
            self.d69.GENERATED.update(saved)

    def verify(self, dest):
        return self.d69.verify_package(dest)


def md_table(rows, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |\n" for r in rows)


def handover_md(b):
    s, d = b["summary"], b["final_ai_system_demo"]
    kt, fp = b["knowledge_transfer"], b["final_submission_package"]
    lines = [f"# Zecpath AI - handover ({b['release']})", "",
             f"{PROFILE['name']} - {PROFILE['role']} - {PROFILE['org']} - {AS_OF}", "",
             f"Submission status: **{s['submission_status']}** (final checks {s['final_checks']}).", "",
             "## What is handed over", "",
             f"- Release {b['release']}: GO on {s['release_gates']} gates (Day 68); files on disk verified.",
             f"- Live demo: {s['demo_outcomes']}; scoring recomputed by hand {d['cohort']['scoring_recomputed']}; "
             f"agreement with the panel on the Day 63 test set {d['cohort']['agreement']}.",
             f"- Knowledge transfer: {len(kt['sessions'])} sessions, exercises {s['kt_exercises']}, quiz key "
             f"{s['kt_quiz_key']}; receiver sign-off pending.",
             f"- Package: {fp['portfolio']['days_built']} days, {fp['portfolio']['modules']} modules, "
             f"{fp['portfolio']['report_pages']} report pages; smoke {fp['smoke']}.", "",
             "## Runbook", "", md_table([{"task": t, "command": f"`{c}`", "time": tm, "if it fails": f}
                                         for t, c, tm, f in RUNBOOK], ["task", "command", "time", "if it fails"]),
             "## Owners after handover", "",
             md_table([{"component": c, "owner": o, "backup": bk} for c, o, bk in OWNERS], ["component", "owner", "backup"]),
             "## Open items (known limitations and demo findings)", "",
             md_table(kt.get("open_items") or d["cohort"]["known_limitations"], ["id", "what", "owner"]),
             "## Sign-off", "", "| role | name | date |", "|---|---|---|",
             "| handed over by | Emmanuvel Jose | |", "| received by | | |", "| mentor | | |", ""]
    return "\n".join(lines)


def demo_md(b):
    d = b["final_ai_system_demo"]
    lines = ["# Final demo script (Day 70)", "", f"Release {b['release']}; slot 25 minutes.", "",
             md_table([dict(s, cmd=f"`{s['cmd']}`") for s in d["scenes"]], ["id", "title", "minutes", "cmd", "shows",
                                                                            "fallback"]),
             "## Demo candidates", ""]
    for cid, t in d["journeys"].items():
        lines += [f"### {cid} {t['name']} - {t['outcome']} ({t['rule']})", "", t["summary"], "", "```", t["card"], "```", ""]
    return "\n".join(lines)


def kt_md(b):
    kt = b["knowledge_transfer"]
    lines = ["# Knowledge transfer guide (Day 70)", "", "## Sessions", "",
             md_table(kt["sessions"], ["id", "title", "minutes", "audience", "covers"]),
             "## Code map (release 1.2.0, read from the running objects)", "",
             md_table(kt["code_map"], ["stage", "function", "file", "line", "layer"]),
             "## Reading order", "", md_table(kt["walkthrough"], ["id", "title", "target", "file", "line", "why"]),
             "## Exercises", "", md_table([{"id": e["id"], "task": e["task"], "session": e["session"]}
                                           for e in kt["exercises"]], ["id", "task", "session"]),
             "## Quiz (answers are derived from the system: run --kt-answers FILE)", ""]
    lines += [f"{x['id']}. {x['question']}" for x in kt["quiz"]] + [""]
    return "\n".join(lines)


def evaluation_md(b):
    e = b["internship_evaluation"]
    lines = ["# Internship evaluation - evidence pack (Day 70)", "", e["nature"], "",
             md_table(e["criteria"], ["id", "criterion", "evidence_rating"]),
             md_table(e["indicators"], ["id", "criterion", "indicator", "shown", "rating"]),
             "## Lessons", ""] + [f"- **{x['title']}.** {x['text']}" for x in e["lessons"]] + \
            ["", "## Discussion agenda", ""] + [f"- {x}" for x in e["discussion_agenda"]] + \
            ["", "## Mentor form", "", md_table(e["mentor_form"]["criteria"], ["id", "criterion", "score_1_5", "comment"])]
    return "\n".join(lines)


HANDOVER_DOCS = {"HANDOVER.md": handover_md, "docs/DEMO_SCRIPT.md": demo_md, "docs/KT_GUIDE.md": kt_md,
                 "docs/EVALUATION.md": evaluation_md}


# ---------------------------------------------------------------------------------------------------------------------
# 5) Build
# ---------------------------------------------------------------------------------------------------------------------
def open_items(d68_doc, cohort):
    """What the receiving team inherits: the Day 68 known limitations plus anything today's demo run found."""
    rows = [{"id": k["id"], "what": k["what"], "owner": k.get("owner"), "source": "Day 68"}
            for k in d68_doc["release_ready_system"]["known_limitations"]]
    ef = cohort.get("entity_findings") or []
    if ef:
        ex = ", ".join(f"{f['candidate']} {f['question']} {f['entity']}='{f['value']}'" for f in ef[:4])
        rows.append({"id": "DF-01", "what": f"Day 25 entity extraction reads a skill as an employer or job title in "
                     f"{len(ef)} screening answer(s) ({ex}); 'company' / 'role' are optional fields in the Day 26 "
                     f"completeness score, so such an answer can score slightly higher", "owner": "AI team",
                     "source": "Day 70 demo run"})
    return rows


def run_scenes(demo, kt, traces):
    rows = []
    timers = {"F1": lambda: demo.architecture(), "F2": lambda: (demo.journey("DS01", fresh=True), demo.trace("DS01")),
              "F3": lambda: explain_scoring(demo.R, demo.journey("DS07", fresh=True)[0]), "F4": lambda: None,
              "F5": lambda: None, "F6": lambda: [kt.exercise(e) for e in ("EX-07", "EX-09", "EX-10")]}
    for s in SCENES:
        if s["id"] in ("F0", "F7"):
            continue
        t0 = time.perf_counter()
        timers[s["id"]]()
        sec = time.perf_counter() - t0
        if s["id"] == "F4":
            sec = (kt._results.get("EX-05") or {}).get("seconds") or 0.0
        if s["id"] == "F5":
            sec = sum(r["journey_ms"] for r in demo._cohort["rows"]) / 1000 if getattr(demo, "_cohort", None) else 0.0
        rows.append({"scene": s["id"], "title": s["title"], "slot_s": s["minutes"] * 60, "compute_s": q(sec, 2),
                     "share": q(sec / (s["minutes"] * 60), 3), "fits": sec <= 0.1 * s["minutes"] * 60})
    return rows


def final_checks(b, b69, kt, demo_checks_rows, determinism):
    tl = b69["internship_portfolio"]["timeline"]
    with_report = [d for d in tl if d.get("report_file")]
    sub = b69["checks"]
    sm = b69["code_documentation_package"]["smoke"]
    docs_ok = all(len(fn(b)) > 200 for fn in HANDOVER_DOCS.values())
    rows = [
        ("FS-01", f"All {TOTAL_DAYS} days delivered: task brief and report present",
         len(with_report) == TOTAL_DAYS, f"{len(with_report)}/{TOTAL_DAYS} reports"),
        ("FS-02", "Day 69 submission checks re-run on Days 1-70", all(c["ok"] for c in sub),
         f"{sum(c['ok'] for c in sub)}/{len(sub)}" + ("" if all(c["ok"] for c in sub) else
                                                    " (failed: " + ", ".join(c["id"] for c in sub if not c["ok"]) + ")")),
        ("FS-03", "Release on disk = release 1.2.0 (Day 68 manifest)", kt["exercise_by_id"]["EX-01"]["ok"],
         "GO" if kt["exercise_by_id"]["EX-01"]["ok"] else "NO-GO"),
        ("FS-04", "Final demo checks DM-01..DM-08", all(c["ok"] for c in demo_checks_rows),
         f"{sum(c['ok'] for c in demo_checks_rows)}/{len(demo_checks_rows)}"),
        ("FS-05", "Knowledge transfer exercises green", all(e["ok"] for e in kt["exercises"]),
         f"{sum(e['ok'] for e in kt['exercises'])}/{len(kt['exercises'])}"),
        ("FS-06", "Handover checklist (automated items)", all(c["ok"] for c in kt["checklist"] if c["automated"]),
         f"{sum(c['ok'] for c in kt['checklist'] if c['automated'])}/{sum(c['automated'] for c in kt['checklist'])}"),
        ("FS-07", "Evaluation indicators all resolved from artefacts",
         all(i["rating"] is not None for i in b["internship_evaluation"]["indicators"]),
         f"{sum(i['rating'] is not None for i in b['internship_evaluation']['indicators'])}"
         f"/{len(b['internship_evaluation']['indicators'])}"),
        ("FS-08", "Package smoke test (code + data copied away from the root, self-tests incl. Days 69-70)",
         bool(sm.get("selftests_run")) and sm.get("selftests_passed") == sm.get("selftests_run"),
         "skipped" if sm.get("skipped") else f"{sm.get('selftests_passed')}/{sm.get('selftests_run')}"),
        ("FS-09", "Privacy: no personal document in the package", next(c for c in sub if c["id"] == "SUB-03")["ok"],
         next(c for c in sub if c["id"] == "SUB-03")["result"]),
        ("FS-10", "Handover documents generated (HANDOVER.md, DEMO_SCRIPT, KT_GUIDE, EVALUATION)", docs_ok,
         f"{len(HANDOVER_DOCS)} documents"),
        ("FS-11", "Deterministic: demo outcomes, fits and rules identical on a fresh second run", determinism["same"],
         f"{determinism['a']} / {determinism['b']}"),
        ("FS-12", "Four Day 70 deliverables present in this file", all(k in b for k in (
            "final_ai_system_demo", "knowledge_transfer", "internship_evaluation", "final_submission_package")), "4/4"),
    ]
    return [{"id": i, "check": c, "ok": bool(ok), "result": r} for i, c, ok, r in rows]


def build(smoke=True, verbose=True):
    t0 = time.perf_counter()
    say = (lambda m: print(f"[{time.perf_counter() - t0:5.1f}s] {m}", flush=True)) if verbose else (lambda m: None)
    root = find_root()
    demo = FinalDemo(root)
    say(f"release {RELEASE} loaded in {demo.load_seconds} s")
    traces = {cid: demo.trace(cid) for cid in HEROES}
    say("demo journeys: " + ", ".join(f"{c} {t['outcome']} ({t['rule']})" for c, t in traces.items()))
    cohort = demo.cohort()
    demo._cohort = cohort
    say(f"cohort: panel agreement {cohort['agreement']}, release record {cohort['same_as_release_record']}, "
        f"scoring recomputed {cohort['scoring_recomputed']}")
    arch = demo.architecture()
    api_rows = demo.api_parity(HEROES)
    kt = KnowledgeTransfer(demo)
    code_map, walk = kt.code_map(), kt.walkthrough()
    exercises = {e[0]: kt.exercise(e[0]) for e in kt.EXERCISES}
    say(f"KT exercises {sum(e['ok'] for e in exercises.values())}/{len(exercises)}")
    quiz = kt.answer_key(cohort, code_map)
    scenes = run_scenes(demo, kt, traces)
    dchecks = demo_checks(demo, traces, cohort, arch, api_rows, scenes)
    say(f"demo checks {sum(c['ok'] for c in dchecks)}/{len(dchecks)}")
    mats = {"/".join(m): os.path.isfile(material_path(root, m)) for s in KT_SESSIONS for m in s["materials"]}
    checklist = kt.checklist(exercises, quiz, walk, code_map)
    completion = kt_completion(exercises, quiz, mats)
    # determinism: a fresh run of the three demo candidates against the cached ones
    fp = lambda: sha16([(c, demo.journey(c)[0]["view"]["outcome"], demo.journey(c)[0]["view"]["fit"]["score"],
                         demo.journey(c)[0]["view"]["audit"]["rule"]) for c in HEROES])
    a = fp()
    for c in HEROES:
        demo.journey(c, fresh=True)
    determinism = {"a": a, "b": fp()}
    determinism["same"] = determinism["a"] == determinism["b"]
    say("package: Day 69 rebuilt for 70 days" + (" with the smoke test" if smoke else ""))
    pk = FinalPackage(root)
    b69, inv = pk.build69(smoke=smoke)
    pt = b69["internship_portfolio"]["totals"]
    say(f"package: {pt['days_built']} days, {pt['modules']} modules, {pt['report_pages']} report pages, "
        f"{b69['code_documentation_package']['inventory']['included']} files")
    demo_summary = {"models_ok": sum(m["loaded"] and bool(m["observed_in"]) for m in arch["models"]),
                    "scenes_ok": f"{sum(s['fits'] for s in scenes)}/{len(scenes)}",
                    "scenes_ok_share": sum(s["fits"] for s in scenes) / max(1, len(scenes)),
                    "guards_ok": all(f.get("penalty", 0) == 0 for t in traces.values() for f in
                                     demo.journey(t["candidate"])[0]["ctx"]["decision"]["risk"]["factors"]
                                     if f["factor"] == "behaviour")
                    and traces["DS07"]["outcome"] == "Hold"}
    evaluation = InternshipEvaluation(root, b69).build(demo_summary, {"exercises": exercises})
    pkg = b69["code_documentation_package"]
    built = {
        "schema": SPEC_ID, "version": VERSION, "as_of": AS_OF, "release": RELEASE,
        "generated_by": os.path.basename(__file__),
        "builds_on": {"day68": "/".join(DAY68), "day68_json": "/".join(DAY68_JSON), "day69": "/".join(DAY69),
                      "day67_json": "/".join(DAY67_JSON)},
        "final_ai_system_demo": {
            "load_seconds": demo.load_seconds, "pipeline": PIPELINE, "architecture": arch,
            "journeys": traces, "cohort": cohort, "api_parity": api_rows, "scenes": SCENES, "scene_timing": scenes,
            "checks": dchecks},
        "knowledge_transfer": {
            "sessions": [dict(s, materials=["/".join(m) for m in s["materials"]]) for s in KT_SESSIONS],
            "code_map": code_map, "walkthrough": walk, "exercises": list(exercises.values()),
            "exercise_by_id": exercises,
            "quiz": [{"id": x["id"], "question": x["question"], "source": x["source"]} for x in quiz],
            "answer_key": quiz, "checklist": checklist, "completion": completion,
            "runbook": [{"task": t, "command": c, "time": tm, "if_it_fails": f} for t, c, tm, f in RUNBOOK],
            "owners": [{"component": c, "owner": o, "backup": bk} for c, o, bk in OWNERS],
            "open_items": open_items(demo.d68_doc, cohort),
            "receiver_signoff": {"status": "pending", "how": "--kt-answers FILE, then names and date in HANDOVER.md"}},
        "internship_evaluation": evaluation,
        "final_submission_package": {
            "name": pkg["name"], "portfolio": pt, "phases": b69["internship_portfolio"]["phases"],
            "timeline": [{k: d.get(k) for k in ("day", "phase", "title", "status", "report_pages", "figures",
                                                 "code_lines", "modules", "report_file")}
                         for d in b69["internship_portfolio"]["timeline"]],
            "growth": b69["internship_portfolio"]["growth"],
            "inventory": pkg["inventory"], "excluded_folders": pkg["excluded_folders"], "findings": pkg["findings"],
            "requirements": [{k: r[k] for k in ("package", "kind", "installed", "release_path")}
                             for r in pkg["requirements"]["packages"]],
            "smoke": "skipped" if pkg["smoke"].get("skipped") else
            f"{pkg['smoke']['selftests_passed']}/{pkg['smoke']['selftests_run']}",
            "smoke_runs": pkg["smoke"].get("selftests"), "day69_checks": b69["checks"],
            "roadmap": {k: b69["ai_roadmap"]["schedule"][k] for k in ("finish_week", "finish_date", "critical_path")},
            "generated_docs": list(pkg["generated_docs"]) + [{"path": n} for n in HANDOVER_DOCS],
            "how_to_write": "python final_demo_handover.py --package DIR [--zip]; then --verify-package DIR"},
    }
    built["summary"] = {
        "release": RELEASE, "release_gates": demo.d68_doc["summary"]["gates_passed"],
        "demo_outcomes": ", ".join(f"{c} {t['outcome']} ({t['rule']})" for c, t in traces.items()),
        "cohort_agreement_day63": cohort["agreement"], "same_as_release_record": cohort["same_as_release_record"],
        "scoring_recomputed": cohort["scoring_recomputed"], "journey_ms_p50": cohort["journey_ms_p50"],
        "models": f"{demo_summary['models_ok']}/{len(MODELS)}",
        "modules_loaded_by_release": len(arch["loaded_modules"]),
        "demo_checks": f"{sum(c['ok'] for c in dchecks)}/{len(dchecks)}",
        "kt_sessions": len(KT_SESSIONS), "kt_exercises": f"{sum(e['ok'] for e in exercises.values())}/{len(exercises)}",
        "kt_quiz_key": f"{sum(x['resolved'] for x in quiz)}/{len(quiz)}",
        "kt_checklist": f"{sum(c['ok'] for c in checklist)}/{len(checklist)}",
        "evaluation_overall": evaluation["overall_evidence_rating"],
        "days_delivered": f"{sum(1 for d in b69['internship_portfolio']['timeline'] if d.get('report_file'))}/{TOTAL_DAYS}",
        "package_files": pkg["inventory"]["included"], "package_mb": pkg["inventory"]["included_mb"],
        "final_checks": "pending", "submission_status": "pending",
    }
    built["final_checks"] = final_checks(built, b69, built["knowledge_transfer"], dchecks, determinism)
    ok = sum(c["ok"] for c in built["final_checks"])
    built["summary"].update(final_checks=f"{ok}/{len(built['final_checks'])}",
                            submission_status="READY" if ok == len(built["final_checks"]) else "NOT READY")
    built["deliverables"] = {
        "final_ai_system_demo": "final_ai_system_demo + --demo / --explain / --demo-all / --present",
        "knowledge_transfer_completion": "knowledge_transfer + docs/KT_GUIDE.md; receiver sign-off pending",
        "internship_evaluation": "internship_evaluation + docs/EVALUATION.md + mentor form (--evaluation FILE)",
        "final_submission_package": "final_submission_package + --package DIR (HANDOVER.md and docs included)"}
    built["build_seconds"] = round(time.perf_counter() - t0, 1)
    order = ["schema", "version", "as_of", "release", "generated_by", "builds_on", "summary", "deliverables",
             "final_ai_system_demo", "knowledge_transfer", "internship_evaluation", "final_submission_package",
             "final_checks", "build_seconds"]
    say(f"final checks {built['summary']['final_checks']} -> {built['summary']['submission_status']}")
    return {k: built[k] for k in order}


def out_path():
    return os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_70"), OUT_FILE)


def write_out(built):
    with open(out_path(), "w", encoding="utf-8") as f:
        json.dump(built, f, indent=1, ensure_ascii=False, default=str)


def load_built():
    if not os.path.isfile(out_path()):
        raise SetupError(f"{OUT_FILE} not found: run 'python {os.path.basename(__file__)}' first")
    return load_json(out_path())


# ---------------------------------------------------------------------------------------------------------------------
# 6) Printing
# ---------------------------------------------------------------------------------------------------------------------
def _wrap(text, width=100, indent="    "):
    return "\n".join(textwrap.wrap(str(text), width, initial_indent=indent, subsequent_indent=indent))


def print_trace(t):
    print(f"{t['candidate']} {t['name']} -> {t['role_title']} ({t['requisition']})   journey {t['journey_ms']} ms")
    for p in t["steps"]:
        print(f"  [{p['step']}] {p['question']}")
        for s in p["stages"]:
            key = ", ".join(f"{k}={v}" for k, v in s.get("key", {}).items() if v not in (None, [], {}, ""))
            print(f"    {s['stage']:<13}{s['status']:<4}{str(s.get('ms')) + ' ms':>10}  label {str(s.get('label')):<9}"
                  f" checks {s.get('checks')}")
            print(_wrap(key, 100, "        "))
    print(f"  OUTCOME {t['outcome']} (rule {t['rule']}, fit {t['fit']}, confidence {t['confidence']})")
    print(_wrap(t["summary"], 100, "    "))


def print_scoring(e):
    print(f"Scoring logic for {e['candidate']} ({e['role']}, {e['band']}): weights {e['weights_source']}")
    print(f"  {'round':<13}{'native':>8}{'NRS eng':>9}{'NRS hand':>10}{'weight':>8}{'points':>8}")
    for r in e["rounds"]:
        print(f"  {r['round']:<13}{str(r['native']):>8}{str(r['nrs_engine']):>9}{str(r['nrs_by_hand']):>10}"
              f"{str(r['weight_applied']):>8}{str(r.get('points_engine')):>8}")
    print(f"  raw fit {e['raw_by_hand']} (engine {e['raw_engine']}); must-pass {e['must_pass']} below bar "
          f"{e['must_pass_below_bar'] or 'none'} -> fit {e['fit_by_hand']} (engine {e['fit_engine']}, {e['fit_band']})")
    risk = ", ".join(f"{f['factor']} {f['penalty']}" for f in e["risk_factors"])
    print(f"  risk {risk} -> penalty {e['penalty_by_hand']} (cap {e['penalty_cap']})")
    print(f"  decision score {e['decision_score_by_hand']} (engine {e['decision_score_engine']}); lines "
          f"{e['lines_by_hand']} = {e['lines_formula']}, sd {e['decision_sd']}")
    print(f"  R6 band says {e['band_outcome_R6']}; rules fired {', '.join(e['rules_fired'])}; final {e['final']}"
          + (f" (guard {e['guard']['id']}: {e['guard']['why']})" if e.get("guard") else ""))
    print(f"  matches the engine: {'yes' if e['matches_engine'] else 'NO'}  max diffs {e['max_abs_diff']}")


def print_cohort(c):
    print(f"  {'cand':<6}{'req':<11}{'panel':<10}{'AI':<10}{'rule':<6}{'fit':>6}{'score':>7}  conf    agree  = Day 68")
    for r in c["rows"]:
        print(f"  {r['candidate']:<6}{r['requisition']:<11}{str(r['panel']):<10}{r['outcome']:<10}{r['rule']:<6}"
              f"{r['fit']:>6}{r['decision_score']:>7}  {r['confidence']:<8}{'yes' if r['agree_panel'] else 'NO':<7}"
              f"{'yes' if r['same_as_release_record'] else 'NO'}")
    print(f"  agreement with the panel {c['agreement']}; same as the Day 68 record {c['same_as_release_record']}; "
          f"scoring recomputed {c['scoring_recomputed']}; journey p50 {c['journey_ms_p50']} ms")


def print_architecture(a):
    for l in a["layers"]:
        print(f"  {l['id']} {l['layer']:<24} days {l['days']}  loaded {'all' if not l['missing'] else l['missing']}")
        print(_wrap(l["parts"], 100, "       "))
    for m in a["models"]:
        print(f"  {m['id']} {m['name']:<38} Day {m['day']:<3}{m['stage']:<13}{'loaded' if m['loaded'] else 'MISSING'}"
              f"  seen in {', '.join(m['observed_in']) or '-'}")
    print(f"  release loads {len(a['loaded_modules'])} modules from days {a['loaded_days']}")


def present(demo, kt, wait=True):
    def pause(msg):
        if not wait:
            return
        try:
            input(f"\n  -- Enter for {msg} --")
        except EOFError:
            pass
    pause("F1 architecture")
    print_architecture(demo.architecture())
    pause("F2 DS01 end to end")
    print_trace(demo.trace("DS01"))
    pause("F3 DS07 scoring logic")
    print_scoring(explain_scoring(demo.R, demo.journey("DS07")[0]))
    pause("F4 the stuffing guard on DS03")
    print(json.dumps(kt.exercise("EX-05")["observed"], indent=1))
    pause("F5 all 18 candidates")
    print_cohort(demo.cohort())
    pause("F6 API, errors, audit")
    for e in ("EX-07", "EX-09", "EX-10"):
        r = kt.exercise(e)
        print(f"  {e} {'ok' if r['ok'] else 'FAIL'}  {r['task']}")
        print(_wrap(json.dumps(r["observed"])[:400], 100, "      "))


def doctor():
    rows = []
    try:
        root = find_root()
        rows.append(("project root", True, root))
    except SetupError as e:
        return [("project root", False, str(e))]
    rows.append(("python", sys.version_info >= (3, 10), sys.version.split()[0]))
    for parts in (DAY68, DAY68_JSON, DAY69, DAY69_JSON, DAY67_JSON, DAY57_JSON):
        p = os.path.join(root, *parts)
        rows.append(("/".join(parts), os.path.isfile(p), "present" if os.path.isfile(p) else "missing"))
    for s in KT_SESSIONS:
        miss = [m for m in s["materials"] if not os.path.isfile(material_path(root, m))]
        rows.append((f"{s['id']} materials", not miss, "all present" if not miss else f"missing {miss}"))
    for name in ("numpy", "sklearn", "rapidfuzz", "matplotlib"):
        rows.append((f"package {name}", importlib.util.find_spec(name) is not None, "release path dependency"))
    rows.append((OUT_FILE, os.path.isfile(out_path()), "built" if os.path.isfile(out_path()) else "not built yet"))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# 7) Self-tests (fast, no release load)
# ---------------------------------------------------------------------------------------------------------------------
def selftest():
    res = []

    def t(name, fn):
        try:
            fn()
            res.append((name, True, ""))
        except Exception as e:          # report and continue
            res.append((name, False, f"{type(e).__name__}: {e}"))

    def anchors():
        a = [[0, 0], [52, 50], [72, 70], [100, 100]]
        assert piecewise(a, 72) == 70 and piecewise(a, 52) == 50 and abs(piecewise(a, 87.02) - 86.09) < 0.01
        assert piecewise(a, -5) == 0 and piecewise(a, 120) == 100
        tech = [[-3.0, 0], [-1.0, 50], [-0.25, 70], [0.5, 85], [1.5, 100]]
        assert abs(piecewise(tech, -1.01) - 49.75) < 0.01

    def lines():
        sd = 4.6
        assert abs(65 + 1.0625 * sd - 69.89) < 0.01 and abs(65 - 1.6875 * sd - 57.24) < 0.01

    def rating():
        assert rate(0.72, [0.5, 0.6, 0.7, 0.8]) == 4 and rate(0.8, [0.5, 0.6, 0.7, 0.8]) == 5
        assert rate(24, [20, 15, 10, 6], higher_better=False) == 1 and rate(6, [20, 15, 10, 6], False) == 5
        assert rate(None, [1, 2, 3, 4]) is None

    def answers():
        assert answer_matches("r1, hold", "R1 Hold") and answer_matches("69.25", "69.25")
        assert answer_matches("technical and machine_test", "technical, machine_test")
        assert not answer_matches("", "R1") and not answer_matches("R6 Rejected", "R1 Hold")
        key = [{"id": "Q-01", "answer": "R1 Hold"}, {"id": "Q-02", "answer": "70"}]
        s = score_answers(key, {"Q-01": "R1 hold", "Q-02": "70.0"})
        assert s["score"] == "2/2" and s["passed"]

    def mentor():
        ev = {"criteria": [{"id": "E-01", "criterion": "x", "evidence_rating": 4.0},
                           {"id": "E-02", "criterion": "y", "evidence_rating": 3.0}]}
        m = merge_mentor(ev, {"E-01": {"score": 5, "comment": "ok"}, "E-02": 2})
        assert m["rated"] == "2/2" and m["rows"][0]["gap"] == 1.0 and m["rows"][1]["gap"] == -1.0

    def day_paths():
        assert day_of(os.path.join("x", "41 to 60 Days", "Day 51", "a.py")) == 51
        assert day_of(os.path.join("x", "61 to 70 Days", "68", "b.py")) == 68 and day_of("c.py") is None

    def secrets():
        key_line = "api" + '_key = "zq81mw02xp"'
        assert SECRET.search(key_line) and SECRET.search("AKIA" + "Q" * 16)
        assert not FIXTURE.search(SECRET.search(key_line).group(0))
        assert FIXTURE.search(SECRET.search("rx.sec" + 'ret = "whsec_test"').group(0))
        assert not SECRET.search('password = os.environ["PW"]') and not SECRET.search("token = None")

    def docs():
        b = {"release": RELEASE, "summary": {"submission_status": "READY", "final_checks": "1/1", "release_gates": "14/14",
                                             "demo_outcomes": "x", "kt_exercises": "1/1", "kt_quiz_key": "1/1"},
             "final_ai_system_demo": {"cohort": {"scoring_recomputed": "1/1", "agreement": "1/1",
                                                 "known_limitations": [{"id": "K-01", "what": "w"}]},
                                      "scenes": SCENES, "journeys": {"DS01": {"name": "n", "outcome": "Selected",
                                                                              "rule": "R6", "summary": "s", "card": "c"}}},
             "knowledge_transfer": {"sessions": [dict(s, materials=[]) for s in KT_SESSIONS], "code_map": [],
                                    "walkthrough": [], "exercises": [], "quiz": [{"id": "Q-01", "question": "q"}]},
             "final_submission_package": {"portfolio": {"days_built": 70, "modules": 1, "report_pages": 1}, "smoke": "1/1"},
             "internship_evaluation": {"nature": "n", "criteria": [], "indicators": [], "lessons": [],
                                       "discussion_agenda": [], "mentor_form": {"criteria": []}}}
        for name, fn in HANDOVER_DOCS.items():
            assert len(fn(b)) > 50, name

    for name, fn in [("NRS anchors (Day 51 piecewise)", anchors), ("FRA-1.1 margin lines", lines),
                     ("indicator rating cut points", rating), ("quiz answer matching and scoring", answers),
                     ("mentor rating merge", mentor), ("day folder parsing", day_paths),
                     ("secret scanner", secrets), ("handover documents render", docs)]:
        t(name, fn)
    for name, ok, err in res:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {err}")
    print(f"{sum(ok for _, ok, _ in res)}/{len(res)} self-tests passed")
    return all(ok for _, ok, _ in res)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 70 - final demo, knowledge transfer, evaluation, submission package")
    ap.add_argument("--no-smoke", action="store_true", help="skip the packaged-copy smoke test")
    ap.add_argument("--demo", metavar="CAND", help="live journey with stage trace")
    ap.add_argument("--explain", metavar="CAND", help="scoring logic recomputed by hand (live)")
    ap.add_argument("--demo-all", action="store_true", help="all 18 Day 63 candidates live")
    ap.add_argument("--architecture", action="store_true", help="layers, models, loaded modules (live)")
    ap.add_argument("--present", action="store_true", help="the final demo scene by scene")
    ap.add_argument("--no-wait", action="store_true", help="with --present: do not wait for Enter")
    ap.add_argument("--kt", action="store_true", help="KT sessions, exercises, completion (built JSON)")
    ap.add_argument("--code-map", action="store_true", help="stage -> function -> file:line (live)")
    ap.add_argument("--exercise", metavar="EX", help="run one KT exercise live")
    ap.add_argument("--quiz", action="store_true", help="print the KT quiz without answers")
    ap.add_argument("--kt-answers", metavar="FILE", help="score a receiver's quiz answers (JSON)")
    ap.add_argument("--evaluation", nargs="?", const="", metavar="FILE", help="evidence pack (+ mentor ratings)")
    ap.add_argument("--package", metavar="DIR", help="write the final submission package to DIR")
    ap.add_argument("--zip", action="store_true", help="with --package: also write DIR.zip")
    ap.add_argument("--code-only", action="store_true", help="with --package: code, data and docs only")
    ap.add_argument("--verify-package", metavar="DIR", help="check DIR against its MANIFEST.json")
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.selftest:
            print("Day 70 self-test")
            return 0 if selftest() else 1
        if a.doctor:
            rows = doctor()
            for name, ok, detail in rows:
                print(f"  {'ok ' if ok else 'NO '} {name}: {detail}")
            return 0 if all(ok for name, ok, _ in rows if name != OUT_FILE) else 1
        if a.quiz:
            for i, question, _ in QUIZ:
                print(f"  {i}  {question}")
            print('\n  answer in a JSON file {"Q-01": "...", ...} and run --kt-answers FILE')
            return 0
        if a.kt_answers:
            b = load_built()
            res = score_answers(b["knowledge_transfer"]["answer_key"], load_json(a.kt_answers))
            for r in res["rows"]:
                print(f"  {r['id']} {'ok ' if r['ok'] else 'NO '} given {r['given']!r}  key {r['key']!r}")
            for s in kt_completion(b["knowledge_transfer"]["exercise_by_id"], b["knowledge_transfer"]["answer_key"],
                                   {m: True for s in b["knowledge_transfer"]["sessions"] for m in s["materials"]}, res):
                print(f"  {s['session']} {s['title']:<58} receiver {s['receiver_quiz']}  {s['status']}")
            print(f"  score {res['score']} (pass mark {res['pass_mark']:.0%}) -> {'PASSED' if res['passed'] else 'not yet'}")
            return 0 if res["passed"] else 1
        if a.kt:
            kt = load_built()["knowledge_transfer"]
            for s in kt["completion"]:
                print(f"  {s['session']} {s['title']:<58} {s['minutes']:>3} min  exercises {s['exercises']}  "
                      f"quiz key {s['quiz_key']}  {s['status']}")
            for c in kt["checklist"]:
                print(f"  {c['id']} {'ok ' if c['ok'] else 'NO '} {c['item']}: {c['result']}")
            return 0
        if a.evaluation is not None:
            ev = load_built()["internship_evaluation"]
            for c in ev["criteria"]:
                print(f"  {c['id']} {c['criterion']:<42} evidence {c['evidence_rating']}  ({', '.join(c['indicators'])})")
            print(f"  overall evidence rating {ev['overall_evidence_rating']} / 5")
            if a.evaluation:
                m = merge_mentor(ev, load_json(a.evaluation))
                for r in m["rows"]:
                    print(f"  {r['id']} evidence {r['evidence']}  mentor {r['mentor']}  gap {r['gap']}  {r['comment']}")
                print(f"  mentor rated {m['rated']}, mean {m['mentor_mean']}")
            return 0
        if a.verify_package:
            pk = FinalPackage(find_root())
            res = pk.verify(a.verify_package)
            print(f"  {res['files']} files; changed {res['changed'] or 'none'}; missing {res['missing'] or 'none'}; "
                  f"sealed {res['manifest_sealed']} -> {'OK' if res['ok'] else 'FAILED'}")
            return 0 if res["ok"] else 1
        if a.package:
            built = load_built()
            out = FinalPackage(find_root()).write(built, a.package, a.code_only, a.zip)
            print(f"  wrote {out['files']} files ({out['mb']} MB) to {out['dest']} in {out['seconds']} s; "
                  f"verify {'OK' if out['verify']['ok'] else 'FAILED'}" + (f"; zip {out['zip']}" if out.get("zip") else ""))
            return 0 if out["verify"]["ok"] else 1
        if a.demo or a.explain or a.demo_all or a.architecture or a.present or a.code_map or a.exercise:
            demo = FinalDemo(find_root())
            print(f"  {RELEASE} loaded in {demo.load_seconds} s")
            if a.demo:
                t = demo.trace(a.demo)
                print_trace(t)
                print(t["card"])
            if a.explain:
                print_scoring(explain_scoring(demo.R, demo.journey(a.explain)[0]))
            if a.demo_all:
                print_cohort(demo.cohort())
            if a.architecture:
                for cid in HEROES:
                    demo.journey(cid)
                print_architecture(demo.architecture())
            kt = KnowledgeTransfer(demo) if (a.code_map or a.exercise or a.present) else None
            if a.code_map:
                for r in kt.code_map():
                    print(f"  {r['stage']:<13}{r['function']:<44}{r['file']}:{r['line']}  [{r['layer']}"
                          + (f"; {', '.join(r['patches'])}" if r["patches"] else "") + "]")
            if a.exercise:
                r = kt.exercise(a.exercise)
                print(f"  {r['id']} {'PASS' if r['ok'] else 'FAIL'}  {r['task']}  ({r['seconds']} s)")
                print(json.dumps(r["observed"], indent=1, ensure_ascii=False))
                return 0 if r["ok"] else 1
            if a.present:
                present(demo, kt, wait=not a.no_wait)
            return 0
        built = build(smoke=not a.no_smoke)
        write_out(built)
        print(f"  wrote {OUT_FILE}: {built['summary']['submission_status']} ({built['summary']['final_checks']} final "
              f"checks) in {built['build_seconds']} s")
        for c in built["final_checks"]:
            if not c["ok"]:
                print(f"  open: {c['id']} {c['check']}: {c['result']}")
        return 0
    except SetupError as e:
        print(f"setup error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
