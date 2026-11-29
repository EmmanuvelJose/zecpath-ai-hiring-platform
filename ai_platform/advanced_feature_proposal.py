"""
Zecpath AI - Day 58: Advanced Feature Proposal (AI roadmap, innovation proposal, future architecture)

Day 57 left a stable release (zecpath-ai 1.1.0-stable). Day 58 asks where the system goes next:
improvement areas (AI video analysis, emotion detection, real-time feedback), new features (AI coaching,
candidate improvement suggestions, interview analytics dashboard) and a roadmap for scaling the AI.

A proposal is only as good as its evidence, so every feature here is either a working prototype that runs
on the existing engines or a design that is checked by code:

  1  Baseline        what the system measures today (Days 48/49/55/56/57 outputs, read from their JSON)
  2  Areas           IA-1 video, IA-2 emotion, IA-3 real-time: today, gaps, constraints, position
  3  Catalogue       F-01..F-14 proposed features, RICE priority, risk, launch gates (G-A..G-D)
  4  Coaching        practice mode on the Day 47 technical scorer: feedback, revision, learning plan
  5  Suggestions     candidate-facing improvement suggestions from the stable Day 57 release + content guard
  6  Real time       interviewer co-pilot and candidate cues over a live transcript stream, latency budget
  7  Analytics       interview analytics dashboard: KPI tiles, funnel, agreement, drift (PSI), adverse impact
  8  Firewall        data-lineage graph; no path from inferred affect / practice data / raw biometrics to a decision
  9  Capacity        volume -> workers, concurrent sessions, GPU streams, reviewer hours (Little, Erlang C)
 10  Roadmap         milestones M1-M14, schedule, critical path, phase exit criteria, gate consistency
 11  Architecture    target services, event topics, ADRs, structural checks

Days 46/47 and 57 (-> 56 -> 8..55) are loaded by path and never modified.
Run:   python advanced_feature_proposal.py               -> builds ai_roadmap_innovation_proposal.json
       python advanced_feature_proposal.py --features | --coach JS-301 "answer text" | --suggest E07
       python advanced_feature_proposal.py --realtime | --dashboard | --firewall | --capacity 25000
       python advanced_feature_proposal.py --roadmap | --architecture | --selftest
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict, deque

VERSION = "1.0.0"
OUT_FILE = "ai_roadmap_innovation_proposal.json"
SCHEMA_ID = "zecpath/ai-roadmap-proposal/1.0"
AS_OF = "2026-10-07"
ROADMAP_START = "2026-10-12"            # first Monday after the proposal
DAY47 = ("interview_ai", "technical_scoring_engine.py")
DAY57 = ("ai_platform", "stable_ai_system.py")
EVIDENCE = {"day48": ("data", "interview_ai_data", "day_48", "behavioral_signal_model.json"),
            "day49": ("data", "interview_ai_data", "day_49", "integrity_risk_model.json"),
            "day55": ("data", "ai_platform_data", "day_55", "ai_governance_framework.json"),
            "day56": ("data", "ai_platform_data", "day_56", "end_to_end_test_report.json"),
            "day57": ("data", "ai_platform_data", "day_57", "debugging_stabilization_report.json")}


class SetupError(RuntimeError):
    pass


def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY47)):
            return c
    raise SetupError("project root not found (expected 'interview_ai/technical_scoring_engine.py')")


def _load(name, rel):
    path = os.path.join(find_root(), *rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def file_sha(rel, n=16):
    with open(os.path.join(find_root(), *rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:n]


def r2(x, n=2):
    return None if x is None else round(float(x) + 0.0, n)


class Sources:
    """Upstream evidence (JSON) and engines (Day 47 always; Day 57 stable system on demand: ~6 s)."""

    def __init__(self, with_stable=True):
        self.root = find_root()
        self.ev = {}
        for k, rel in EVIDENCE.items():
            with open(os.path.join(self.root, *rel), encoding="utf-8") as f:
                self.ev[k] = json.load(f)
        self.d47 = _load("zecpath_day47", DAY47)
        self.scorer = self.d47.TechnicalScorer()
        self.d57 = self.stable = None
        if with_stable:
            self.d57 = _load("zecpath_day57", DAY57)
            self.stable = self.d57.StableSystem()

    def fingerprint(self):
        fp = {k: {"file": "/".join(rel), "sha256_16": file_sha(rel)} for k, rel in EVIDENCE.items()}
        fp["day47"] = {"file": "/".join(DAY47), "sha256_16": file_sha(DAY47)}
        fp["day57_module"] = {"file": "/".join(DAY57), "sha256_16": file_sha(DAY57)}
        return fp


# ---------------------------------------------------------------------------
# 1) Baseline: what the release measures today
# ---------------------------------------------------------------------------
def baseline(src):
    e56, e57, e48, e55 = src.ev["day56"], src.ev["day57"], src.ev["day48"], src.ev["day55"]
    s57, perf = e57["summary"], e56["performance"]
    v48 = e48["validation"]["summary"]
    p03 = e48["validation"]["summary"]["by_profile"]["P02"]
    return {
        "release": e57["release"],
        "final_agreement_with_panel": s57["final_agreement_after"],
        "edge_cases": s57["edge_cases_after"], "bugs_fixed": s57["bugs_fixed"],
        "open_issues": [f"{o['id']} {o['title']}" for o in e57["open_issues"]],
        "journey_ms_median": perf["journey_ms"]["median"], "journey_ms_p90": perf["journey_ms"]["p90"],
        "share_of_time": {k: v for k, v in perf["share_of_time"].items() if v >= 0.01},
        "behaviour_weight": 0.0,
        "behaviour_validation": {"sessions": v48["sessions"], "spearman_focus_truth": v48["spearman_focus_truth"],
                                 "spearman_naive_truth": v48["spearman_naive_truth"],
                                 "thinker_naive_focus_error": p03["naive_error"],
                                 "thinker_focus_error": p03["focus_error"]},
        "population_ai": e56["population_study"]["ai"],
        "governance_controls": e55["compliance_design"]["summary"],
        "consent_purposes": {k: v["name"] for k, v in e55["compliance_design"]["purposes"].items()},
    }


# ---------------------------------------------------------------------------
# 2) Improvement areas
# ---------------------------------------------------------------------------
def improvement_areas(B):
    bv = B["behaviour_validation"]
    return [
        {"id": "IA-1", "name": "AI video analysis",
         "today": ["Day 48 behaviour features (gaze, head, presence) computed on-device, decision weight 0",
                   "Day 49 integrity signals S1-S6 (screen, audio, vision) -> CLEAR/LOW/MEDIUM/HIGH, a person rules",
                   f"naive gaze-on-screen 'focus' ranks candidates poorly (Spearman {bv['spearman_naive_truth']}) and "
                   f"penalises thinkers by {abs(bv['thinker_naive_focus_error'])} points; the calibrated Day 48 "
                   f"measure reaches {bv['spearman_focus_truth']}"],
         "gaps": ["video is used only to watch the candidate, not to read the work they show (code, diagrams)",
                  "no captions or accommodations for deaf / hard-of-hearing candidates",
                  "identity continuity (same person through all rounds) is checked by people only"],
         "proposals": ["F-06", "F-07", "F-08"],
         "constraints": ["face and voice templates are biometric data: explicit consent, DPIA, human alternative",
                         "appearance, background, accent and expressions are never features",
                         "on-device extraction; raw video stays out of analytics (Day 55 D05, C4)"],
         "position": "adopt for content and accessibility; identity checks only with consent and human review"},
        {"id": "IA-2", "name": "Emotion detection",
         "today": ["not built; Day 48 lists 'cannot indicate: honesty, confidence, competence'",
                   "Day 55 consent purpose P3 covers behaviour features as context only"],
         "gaps": ["candidates want feedback on delivery (pace, fillers, long pauses) when they practise",
                  "interviewer conduct (interruptions, talk share) is not measured, yet it shapes candidate answers"],
         "proposals": ["F-09", "F-10", "F-11", "F-12"],
         "constraints": ["EU AI Act Art. 5(1)(f): emotion recognition in the workplace (recruitment included) is a "
                         "prohibited practice since 2 Feb 2025",
                         "facial movements do not map reliably to inner emotion across people and cultures "
                         "(Barrett et al. 2019); error falls on neurodivergent and non-native candidates",
                         "Illinois AI Video Interview Act, NYC Local Law 144 bias audits, India DPDP Act 2023 consent"],
         "position": "do not infer candidate emotion for any assessment; offer measurable delivery feedback in "
                     "opt-in practice mode and audit interviewer conduct instead"},
        {"id": "IA-3", "name": "Real-time feedback",
         "today": ["all scoring runs after the session (batch); Day 46 probes are chosen by the FSM, not by evidence",
                   f"technical scoring takes {round(B['share_of_time'].get('technical', 0) * 100)}% of journey time; "
                   f"journey median {B['journey_ms_median']} ms"],
         "gaps": ["interviewers learn they skipped a must-cover skill only after the interview",
                  "a shallow answer is not followed up while the candidate is still there",
                  "candidates get no cue about time left or a muted microphone"],
         "proposals": ["F-04", "F-05"],
         "constraints": ["nudges go to the interviewer; the candidate never sees a grade or score mid-interview",
                         "every nudge is advisory, logged, and the final score is still computed after the session",
                         "end-to-end nudge latency <= 1.5 s or the moment has passed"],
         "position": "adopt: interviewer co-pilot + neutral candidate cues, built on the Day 47 scorer"},
    ]


# ---------------------------------------------------------------------------
# 3) Feature catalogue, priority and launch gates
# ---------------------------------------------------------------------------
IMPACT = {"minimal": 0.25, "low": 0.5, "medium": 1.0, "high": 2.0, "massive": 3.0}
FEATURES = [
    # id, name, area, users, reach (share of candidates touched), impact, confidence, effort (person-weeks)
    dict(id="F-01", name="AI coaching system (practice mode)", area="coaching", users="candidates",
         reach=0.6, impact="high", confidence=0.8, effort=10, reuses=["Day 46", "Day 47"],
         data=["practice answers (new D16)"], purpose="P7 (new: practice and coaching)", touches_decision=False,
         inferred_affect=False, biometric=False, practice_only=True, risk={"legal": 1, "bias": 1, "privacy": 1},
         what="mock interviews from a retired-question pool, Day 47 parameter feedback, revise and re-score, "
              "spaced learning plan"),
    dict(id="F-02", name="Candidate improvement suggestions", area="suggestions", users="candidates",
         reach=0.9, impact="medium", confidence=0.8, effort=5, reuses=["Day 13", "Day 45", "Day 47", "Day 50", "Day 57"],
         data=["D02", "D09", "D10", "D11"], purpose="P1", touches_decision=False, inferred_affect=False,
         biometric=False, practice_only=False, risk={"legal": 1, "bias": 1, "privacy": 1},
         what="after a decision, up to 5 actionable, evidence-backed suggestions from the stable release; "
              "content guard blocks integrity, behaviour, protected attributes and live questions"),
    dict(id="F-03", name="Interview analytics dashboard", area="analytics", users="recruiters, hiring managers, AI ops",
         reach=1.0, impact="high", confidence=1.0, effort=8, reuses=["Day 55", "Day 56", "Day 57"],
         data=["D10", "D11", "D14", "D15"], purpose="P1 / P6 (de-identified)", touches_decision=False,
         inferred_affect=False, biometric=False, practice_only=False, risk={"legal": 0, "bias": 0, "privacy": 1},
         what="funnel, stage pass rates, AI-panel agreement, hold load, drift (PSI), adverse-impact ratio with "
              "minimum group size, consent opt-outs"),
    dict(id="F-04", name="Real-time interviewer co-pilot", area="realtime", users="interviewers",
         reach=0.3, impact="high", confidence=0.5, effort=12, reuses=["Day 46", "Day 47"],
         data=["live transcript (new D18)"], purpose="P1", touches_decision=False, inferred_affect=False,
         biometric=False, practice_only=False, risk={"legal": 1, "bias": 1, "privacy": 1},
         what="coverage of must-cover skills, follow-up suggestions on shallow answers, talk-share and pacing "
              "nudges; advisory only"),
    dict(id="F-05", name="Real-time candidate cues", area="realtime", users="candidates",
         reach=0.5, impact="low", confidence=0.8, effort=3, reuses=["Day 46"], data=["audio level, timer"],
         purpose="P1", touches_decision=False, inferred_affect=False, biometric=False, practice_only=False,
         risk={"legal": 0, "bias": 0, "privacy": 0},
         what="time left, microphone too quiet, 'you can ask to repeat the question' after a long silence; "
              "never a grade"),
    dict(id="F-06", name="Screen and whiteboard capture (code OCR)", area="video", users="interviewers",
         reach=0.15, impact="medium", confidence=0.5, effort=8, reuses=["Day 47", "Day 50"],
         data=["screen share frames (new D17)"], purpose="P1", touches_decision=True, inferred_affect=False,
         biometric=False, practice_only=False, risk={"legal": 1, "bias": 1, "privacy": 1},
         what="reads code and diagrams the candidate shows, adds them as technical evidence"),
    dict(id="F-07", name="Identity continuity across rounds", area="video", users="integrity reviewers",
         reach=0.3, impact="medium", confidence=0.5, effort=10, reuses=["Day 49", "Day 55"],
         data=["face template (new D19, biometric)"], purpose="P4 + explicit biometric consent",
         touches_decision=True, inferred_affect=False, biometric=True, practice_only=False,
         risk={"legal": 2, "bias": 2, "privacy": 3},
         what="same person in screening, HR and technical rounds; a mismatch only opens a human review"),
    dict(id="F-08", name="Live captions and accommodations", area="video", users="candidates",
         reach=0.4, impact="medium", confidence=1.0, effort=4, reuses=["Days 23-25 ASR"], data=["live transcript"],
         purpose="P1", touches_decision=False, inferred_affect=False, biometric=False, practice_only=False,
         risk={"legal": 0, "bias": 0, "privacy": 1},
         what="captions, extra time on request, text-answer option; accommodation never visible to scorers"),
    dict(id="F-09", name="Emotion recognition score in the HR round", area="emotion", users="recruiters",
         reach=0.5, impact="low", confidence=0.5, effort=8, reuses=["Day 48"], data=["face video", "voice"],
         purpose="none possible", touches_decision=True, inferred_affect=True, biometric=True, practice_only=False,
         risk={"legal": 3, "bias": 3, "privacy": 3},
         what="classify candidate emotions (happy, nervous ...) and add them to the HR score"),
    dict(id="F-10", name="Facial-expression 'confidence / enthusiasm' score", area="emotion", users="recruiters",
         reach=0.5, impact="low", confidence=0.5, effort=6, reuses=["Day 48"], data=["face video"],
         purpose="none possible", touches_decision=True, inferred_affect=True, biometric=True, practice_only=False,
         risk={"legal": 3, "bias": 3, "privacy": 3},
         what="rate smiles, eye contact and expressions as confidence"),
    dict(id="F-11", name="Delivery feedback in practice mode", area="emotion", users="candidates",
         reach=0.4, impact="medium", confidence=0.8, effort=4, reuses=["Day 24", "Day 47"],
         data=["practice audio, on-device"], purpose="P7", touches_decision=False, inferred_affect=False,
         biometric=False, practice_only=True, risk={"legal": 0, "bias": 1, "privacy": 1},
         what="speaking pace, filler words, long pauses, answer length: measurable speech features, no emotion "
              "labels, shown only to the candidate"),
    dict(id="F-12", name="Interviewer conduct and consistency analytics", area="emotion", users="TA leads",
         reach=0.3, impact="medium", confidence=0.8, effort=4, reuses=["Day 45", "Day 46"],
         data=["live transcript"], purpose="P1 (+ employee notice)", touches_decision=False, inferred_affect=False,
         biometric=False, practice_only=False, risk={"legal": 1, "bias": 0, "privacy": 2},
         what="interviewer talk share, interruptions, off-plan questions, question-difficulty drift per interviewer"),
    dict(id="F-13", name="Reviewer-label calibration loop and drift alerts", area="scale", users="AI ops",
         reach=1.0, impact="high", confidence=0.8, effort=6, reuses=["Day 45", "Day 54", "Day 56"],
         data=["D11", "reviewer labels"], purpose="P1 / P6", touches_decision=True, inferred_affect=False,
         biometric=False, practice_only=False, risk={"legal": 1, "bias": 1, "privacy": 1},
         what="collect panel decisions, refit anchors (closes O1), PSI drift alarms, shadow then canary"),
    dict(id="F-14", name="Multilingual voice screening", area="scale", users="candidates",
         reach=0.35, impact="high", confidence=0.5, effort=14, reuses=["Days 23-30"],
         data=["D03", "D04"], purpose="P2", touches_decision=True, inferred_affect=False, biometric=False,
         practice_only=False, risk={"legal": 1, "bias": 2, "privacy": 1},
         what="Malayalam, Hindi and Tamil screening calls with per-language extraction accuracy tests"),
]
FEATURE_BY_ID = {f["id"]: f for f in FEATURES}
GATES = {
    "G-A": "inferred affect may never feed an assessment or decision (EU AI Act Art. 5(1)(f), Day 48 finding)",
    "G-B": "biometric data: explicit consent purpose with a human alternative, DPIA, every flag reviewed by a person",
    "G-C": "touches a decision: shadow mode on real candidates + adverse-impact audit (ratio >= 0.8, n >= 30 per "
           "group) before it counts",
    "G-D": "candidate-facing text passes the content guard (no integrity, behaviour, protected attributes, "
           "live question content)",
}
CANDIDATE_FACING = ("candidates",)


def rice(f):
    return round(f["reach"] * 1000 * IMPACT[f["impact"]] * f["confidence"] / f["effort"], 1)


def risk_score(f):
    v = list(f["risk"].values())
    return round(max(v) + 0.5 * sum(v) / len(v), 2)


def gate_status(f):
    """-> (status, gates that apply, reasons). 'blocked' cannot be fixed by mitigation."""
    gates, reasons = [], []
    if f["inferred_affect"] and (f["touches_decision"] or not f["practice_only"]):
        return "blocked", ["G-A"], ["infers candidate emotion for assessment"]
    if f["biometric"]:
        gates.append("G-B"); reasons.append("biometric data")
    if f["touches_decision"]:
        gates.append("G-C"); reasons.append("adds evidence to or changes a hiring decision")
    if any(u in f["users"] for u in CANDIDATE_FACING):
        gates.append("G-D"); reasons.append("candidate-facing text")
    hard = [g for g in gates if g in ("G-B", "G-C")]
    return ("conditional" if hard else "go"), gates, reasons


def prioritise():
    rows = []
    for f in FEATURES:
        st, gates, why = gate_status(f)
        p = round(rice(f) / (1 + risk_score(f)), 1)
        rows.append({"id": f["id"], "name": f["name"], "area": f["area"], "rice": rice(f), "risk": risk_score(f),
                     "priority": p if st != "blocked" else 0.0, "status": st, "gates": gates, "why": why,
                     "effort_pw": f["effort"]})
    live = sorted((r for r in rows if r["status"] != "blocked"), key=lambda r: (-r["priority"], r["id"]))
    for i, r in enumerate(live):
        r["rank"] = i + 1
    first = {}
    for m in MILESTONES:                       # horizon = phase of the first milestone that ships the feature
        for f in m[5]:
            first.setdefault(f, m)
    for r in rows:
        r.setdefault("rank", None)
        m = first.get(r["id"])
        r["horizon"] = {"P1": "Now", "P2": "Next", "P3": "Later"}[m[1]] if m else "Never"
        r["milestone"] = m[0] if m else None
        r["waits_for"] = sorted(ancestors(m[0])) if m else []
    return sorted(rows, key=lambda r: (r["rank"] is None, r["rank"] or 0, r["id"]))


# ---------------------------------------------------------------------------
# 4) AI coaching system (practice mode) on the Day 47 scorer
# ---------------------------------------------------------------------------
PRACTICE_POOL = ["JS-301", "SQ-302", "CI-301", "SD-302", "RE-201", "MO-201", "PY-201", "SQ-201"]
COACH_TIPS = {
    "accuracy": "Name the core ideas first, in one sentence each, before any detail.",
    "depth": "Explain how it works inside and say where it stops working (a limit or an edge case).",
    "reasoning": "Link the points with 'because', 'so', 'unless': what causes what, and the trade-off.",
    "applicability": "Add one real example from your own work with a number, a tool or a short code reference.",
}
DRILLS = {"accuracy": "flash-card the key concepts of the topic, then explain each in one line",
          "depth": "'how does it work' drill: 3 mechanism sentences and 1 limitation",
          "reasoning": "'because / therefore / unless' drill: rewrite the answer as a chain of 4 links",
          "applicability": "STAR-style example drill with one measured outcome"}
LEITNER_DAYS = [1, 3, 7, 14]
ACCURACY_FIRST = 0.5


class CoachingEngine:
    """Practice mode. Unlike a live interview it may show the missed key points, because the practice pool is
    retired from live interviews (see live_exclusion)."""

    def __init__(self, src, pool=PRACTICE_POOL):
        self.src, self.d47, self.S = src, src.d47, src.scorer
        missing = [q for q in pool if q not in self.S.h.questions]
        if missing:
            raise SetupError(f"practice questions not in the Day 46 bank: {missing}")
        self.pool = list(pool)

    def live_exclusion(self):
        return {"retire_from_live_bank": sorted(self.pool),
                "rule": "the Day 46 planner must skip these ids for live interviews (asked set pre-filled)"}

    def practice(self, qid, answer):
        if qid not in self.pool:
            raise ValueError(f"{qid} is not in the practice pool")
        q = self.S.h.questions[qid]
        s = self.S.score(answer, self.S.item_for(qid))
        pts = {k: s.parameters[k]["points"] for k in self.d47.PARAMS}
        weakest = min(self.d47.PARAMS, key=lambda k: (s.parameters[k]["score"], k))
        if s.parameters["accuracy"]["score"] < ACCURACY_FIRST:     # fundamentals before style
            weakest = "accuracy"
        missed = list(s.features["missing"])
        return {"qid": qid, "topic": q.topic, "level": q.level, "quality": s.quality, "grade": s.grade,
                "depth_class": s.depth_class, "points": pts, "weakest": weakest, "tip": COACH_TIPS[weakest],
                "missed_key_points": missed[:4], "engine_hints": s.improve, "words": len(answer.split())}

    def session(self, attempts):
        """attempts: {qid: [answer1, answer2, ...]} -> per question feedback per attempt and the lift."""
        out = []
        for qid, answers in attempts.items():
            fb = [self.practice(qid, a) for a in answers]
            out.append({"qid": qid, "attempts": fb, "lift": r2(fb[-1]["quality"] - fb[0]["quality"], 3),
                        "grades": [f["grade"] for f in fb]})
        return out

    def learning_plan(self, results, start_day=0):
        """Leitner boxes per topic: weak -> box 0 (practise tomorrow), adequate -> box 1, strong -> box 2."""
        box_of = {"no_answer": 0, "weak": 0, "adequate": 1, "strong": 2}
        plan = []
        for r in results:
            last = r["attempts"][-1]
            box = box_of[last["grade"]]
            plan.append({"topic": last["topic"], "qid": r["qid"], "box": box,
                         "next_practice_day": start_day + LEITNER_DAYS[box],
                         "drill": DRILLS[last["weakest"]] if box < 2 else "maintenance: one timed answer",
                         "focus": last["weakest"]})
        return sorted(plan, key=lambda p: (p["next_practice_day"], p["topic"]))


# Practice answers written by the report author: attempt 1 is a typical first try, attempt 2 follows the
# tip the engine gave. They show that the feedback is specific enough to act on, not that people improve.
PRACTICE_DEMO = {
    "JS-301": [
        "The event loop runs callbacks when the code is free. Promises and setTimeout are both asynchronous, so they "
        "run later than the normal code.",
        "JavaScript runs synchronous code on the call stack first. When the stack is empty the event loop takes work "
        "from two queues: the microtask queue, which holds resolved promise then callbacks, and the macrotask queue, "
        "which holds timers such as setTimeout. The loop always drains every microtask before it takes the next "
        "macrotask, so the order is sync code first, then the promise callback, then the setTimeout callback even "
        "with a 0 ms delay. Because of that, a long chain of microtasks can starve timers and rendering. In my last "
        "project a recursive promise loop delayed a 100 ms polling timer by seconds until we yielded with "
        "setTimeout."],
    "SQ-302": [
        "I would look at the query and add an index because it is probably missing one.",
        "First I would run EXPLAIN ANALYZE to read the execution plan and compare it with the old plan. A jump from "
        "50 ms to 8 seconds usually means the plan changed: a sequential scan or full scan replaced an index seek, "
        "because an index was dropped or the query now filters on a column without one. Stale statistics are the "
        "next suspect, since the planner picks a bad join order when row estimates are wrong, so I would run "
        "ANALYZE on the table. I would also check data growth and lock waits, because a table that grew from 1 "
        "million to 40 million rows or a blocking transaction gives the same symptom. In production I compare the "
        "p95 latency on the dashboard before and after the fix."],
    "CI-301": [
        "Rolling updates replace servers, blue-green has two environments and canary is for testing new versions "
        "on some users.",
        "A rolling deployment replaces instances gradually, a few at a time, so it needs no extra capacity but old "
        "and new versions serve traffic together and a rollback is another slow roll. Blue-green keeps two full "
        "environments and switches the load balancer from blue to green at once, so rollback is instant because "
        "you switch back, but it doubles the cost during the release. A canary sends a small percentage, say 5% of "
        "users, to the new version and watches error rate and latency before it widens, so the risk is the lowest "
        "unless the bad behaviour only shows at full load. In my team we used canary with automatic rollback when "
        "the error rate rose above 1%."],
    "SD-302": [
        "I would use Redis as a cache in front of the database and set a TTL.",
        "I would add a cache-aside layer with Redis between the API and the database: the service reads Redis "
        "first and on a miss loads from the database and writes the value back. To avoid stale data each key gets "
        "a TTL, for example 60 seconds for product prices, and every write path invalidates or evicts the key "
        "because waiting for expiry would show old prices. The trade-off is consistency against load: a longer TTL "
        "raises the hit rate but serves older data. I would monitor hit rate and hot keys, since one hot key can "
        "overload a single Redis shard, and in my last project the hit rate went from 60% to 92% after we cached "
        "the product list."],
}
# One diagnostic answer each for the rest of the pool (no revision yet) -> drives the learning plan.
DIAGNOSTIC_DEMO = {
    "RE-201": "useEffect runs after the render and lets you run side effects such as fetching data. You pass a "
              "dependency array so it runs again only when those values change. If you start a subscription or a "
              "setInterval timer you return a cleanup function, otherwise the timer keeps running after the "
              "component unmounts.",
    "MO-201": "Embed related data when it is small and read together, like an address inside a user, because one read "
              "returns everything. Reference it when it is large, one-to-many or unbounded, like comments on a "
              "popular post, since a document has a 16 MB limit and would keep growing. Embedding duplicates data, "
              "so an update must touch many documents, while referencing keeps one copy but needs $lookup or a "
              "second query. In our app we referenced orders from customers because some customers had thousands "
              "of orders.",
    "PY-201": "I use dropna to remove them.",
    "SQ-201": "I would sort by salary with ORDER BY salary DESC and take the second row with LIMIT 1 OFFSET 1 for "
              "each department.",
}


# ---------------------------------------------------------------------------
# 5) Candidate improvement suggestions (stable release evidence) + content guard
# ---------------------------------------------------------------------------
GUARD_TERMS = re.compile(
    r"\b(integrity|cheat\w*|malpractice|proctor\w*|suspicious|gaze|eye contact|head movement|behaviou?r\w*|emotion\w*|"
    r"nervous\w*|facial|expression|gender|age|religion|caste|marital|married|pregnan\w*|disabilit\w*|accent|"
    r"nationality|ethnic\w*|other candidates?|ranked|percentile|threshold|cut-?off|key points?|rubric)\b", re.I)
HR_TIPS = {"Answer relevance": "Answer the question that was asked in the first sentence, then add one example.",
           "Communication": "Keep answers to 3-5 sentences with one idea each; finish with the outcome.",
           "Confidence": "Describe your own part with 'I did' rather than 'we tried', and state results plainly.",
           "Consistency": "Make the dates, numbers and roles you mention match your resume."}
MT_TIPS = {"C1": "practise writing the efficient version after a working one (time complexity)",
           "D1": "practise reading a failing test first, then fixing the smallest cause",
           "F1": "practise file and input handling: missing fields, empty files, encodings",
           "S1": "practise small design tasks (a cache, a queue) with tests for edge cases"}
STAGE_ADVANCE = {"hr": 70.0, "machine_test": 70.0}
SOFT_SKILLS = {"communication", "empathy", "english", "teamwork", "leadership"}
MAX_SUGGESTIONS = 5


def content_guard(text):
    """-> list of violations in a candidate-facing sentence."""
    v = [f"term '{m.group(0)}'" for m in GUARD_TERMS.finditer(text)]
    if re.search(r"\b\d{2,3}(\.\d)?\s*(points?|/100|%)", text):
        v.append("exposes a score")
    if re.search(r"\b[A-Z]{2}-\d{3}\b|\bSC-[A-Z]+-\d\b", text):
        v.append("exposes a question id")
    return v


class SuggestionEngine:
    """Suggestions use evidence from the release that decided (Day 57 stable results). Detail that only exists in
    the Day 56 run (HR parameters, technical level, machine-test tasks) is used only when its stage score matches
    the stable score within 0.5, otherwise that stage gets no suggestion (stale evidence)."""

    def __init__(self, src):
        self.src = src
        self.results = {r["candidate_id"]: r for r in src.ev["day57"]["results"]}
        self.j56 = {j["id"]: j for j in src.ev["day56"]["journeys"]}
        d57 = src.d57
        self.H = d57.Harness(src.stable.P, d57.StableJourney, "after") if d57 else None
        self.d56 = d57.d56 if d57 else None
        self.jd = {k: [s.strip() for s in v["jd"].split(",")] for k, v in src.ev["day56"]["scope"]["requisitions"].items()}
        self.calibration = self.hr_calibration()

    def hr_calibration(self):
        """An HR parameter may drive advice only if it agrees with the panel: among candidates the panel advanced at
        HR, at most half may sit below the advance bar on it. Otherwise the measure, not the candidate, is wrong."""
        panel = {c["id"]: c["panel"]["hr"] for c in self.src.ev["day56"]["cohort"]}
        adv = [self.j56[c]["outputs"]["hr"]["parameters"] for c, lab in panel.items()
               if lab == "advance" and self.j56[c]["outputs"].get("hr")]
        out = {}
        for k in HR_TIPS:
            below = sum(1 for p in adv if p[k] < STAGE_ADVANCE["hr"])
            share = below / len(adv) if adv else 1.0
            out[k] = {"panel_advanced_n": len(adv), "below_bar": below, "share_below": round(share, 3),
                      "usable": share <= 0.5}
        return out

    def _skill_name(self, req, s):
        return next((x for x in self.jd.get(req, []) if x.lower() == s.lower()), s)

    def _front(self, cid):
        recs, _ = self.H.front(self.d56.COHORT_BY_ID[cid])
        return {k: (v.status, v.native, v.out) for k, v in recs.items()}

    def _stage(self, cid, name):
        return next(s for s in self.results[cid]["stages"] if s["stage"] == name)

    def _fresh(self, cid, name, tol=0.5):
        st = self._stage(cid, name)
        old = self.j56[cid]["stages"][name]["native"]
        return st["status"] == "ok" and st["score"] is not None and old is not None and abs(st["score"] - old) <= tol

    def suggest(self, cid):
        res, out = self.results[cid], self.j56[cid]["outputs"]
        sug, skipped = [], []
        front = self._front(cid)
        ats = front["ats"][2] if front["ats"][0] == "ok" else None
        if ats and abs(front["ats"][1] - self._stage(cid, "ats")["score"]) <= 0.5:
            req = res["requisition"]
            missing = [self._skill_name(req, s) for s in ats["required"] if s not in ats["matched"]]
            hard = [s for s in missing if s.lower() not in SOFT_SKILLS]
            soft = [s for s in missing if s.lower() in SOFT_SKILLS]
            ev = f"ATS required {ats['required']}, matched {ats['matched']}"
            if hard:
                sug.append({"stage": "resume", "evidence": ev,
                            "text": "Your resume did not show where you used " + ", ".join(hard[:3]) +
                                    ". If you have this experience, name the project and what you built with it."})
            if soft:
                sug.append({"stage": "resume", "evidence": ev,
                            "text": "Add one short example that shows " + " and ".join(soft[:2]) +
                                    ", for instance a customer situation you resolved and its outcome."})
            if front["parse"][2].get("job_lines_rewritten"):
                sug.append({"stage": "resume", "evidence": "job lines needed rewriting before parsing",
                            "text": "Write each job as 'Title, Company | Mon YYYY - Mon YYYY' so dates are read "
                                    "correctly."})
        else:
            skipped.append("resume: stable ATS result could not be reproduced")
        if self._fresh(cid, "hr") and out.get("hr"):
            low = sorted((v, k) for k, v in out["hr"]["parameters"].items() if v < STAGE_ADVANCE["hr"])
            for v, k in low:
                if not self.calibration[k]["usable"]:
                    skipped.append(f"hr: '{k}' is not calibrated against the panel (open issue O1)")
                    continue
                if sum(1 for s in sug if s["stage"] == "hr interview") < 2:
                    sug.append({"stage": "hr interview", "evidence": f"{k} {v}", "text": HR_TIPS[k]})
        elif out.get("hr"):
            skipped.append("hr: stage score changed in the stable release")
        tech = out.get("technical")
        if tech and self._fresh(cid, "technical", tol=0.05):
            gap = r2(tech["bar"] - tech["demonstrated_level"])
            if gap > 0:
                sug.append({"stage": "technical interview", "evidence": f"level {tech['demonstrated_level']} vs bar "
                            f"{tech['bar']} (gap {gap})",
                            "text": "Your answers named the right ideas but explained less of how they work. "
                                    "Practise explaining the mechanism and a limitation of each concept, with one "
                                    "example from your work."})
        mt = out.get("machine_test")
        if mt and self._fresh(cid, "machine_test", tol=0.6):
            weak = sorted((v, k) for k, v in mt.get("tasks", {}).items() if v < STAGE_ADVANCE["machine_test"])
            if weak:
                sug.append({"stage": "machine test", "evidence": ", ".join(f"{k} {v}" for v, k in weak),
                            "text": "In the coding test, " + "; ".join(MT_TIPS[k] for _, k in weak[:2]) + "."})
        guard = []
        for s in sug:
            s["violations"] = content_guard(s["text"])
            if s["violations"]:
                guard.append(s)
        sug = [s for s in sug if not s["violations"]][:MAX_SUGGESTIONS]
        return {"candidate_id": cid, "decision": res["decision"]["category"], "rule": res["decision"]["rule"],
                "purpose": ("growth areas for onboarding" if res["decision"]["category"] == "Selected"
                            else "how to prepare for a future application"),
                "suggestions": sug, "blocked_by_guard": len(guard), "skipped": skipped,
                "never_included": ["integrity outcome or review", "behaviour features", "scores, thresholds, ranks",
                                   "live question text or key points", "protected attributes"]}

    def all(self):
        return [self.suggest(cid) for cid in sorted(self.results)]


# ---------------------------------------------------------------------------
# 6) Real-time feedback: interviewer co-pilot and candidate cues
# ---------------------------------------------------------------------------
WPS_INTERVIEWER, WPS_CANDIDATE = 2.5, 2.2          # speaking rate, words per second
TALK_SHARE_MAX = 0.35                               # interviewer share of talk over the last 3 exchanges
SILENCE_CUE_S = 20
NUDGE_COOLDOWN_S = 180                              # the same kind of nudge at most once in 3 minutes
DISCUSSION_S = 200                                  # unscored follow-up discussion after each answer
QUIET_DB = -45.0
LATENCY_BUDGET_MS = {"asr_final_segment": 300, "scoring": None, "nudge_compose": None, "network_ui": 150,
                     "total_budget": 1500}
PROBE_FOR = {"depth": "Ask: 'How does that work under the hood?'",
             "reasoning": "Ask: 'Why that choice, and what does it cost?'",
             "applicability": "Ask: 'Where did you use this, and what happened?'",
             "accuracy": "Rephrase the question and ask about the part not covered."}
CANDIDATE_CUE_WORDS = re.compile(r"\b(score|grade|weak|strong|shallow|wrong|correct|good answer|bad)\b", re.I)


def live_stream(d47):
    """A 30-minute technical interview as events. Candidate answers are the Day 47 GOLD texts (real text);
    interviewer filler, timestamps and audio levels are simulated."""
    gold = {g[0]: g for g in d47.GOLD}
    plan = [("JS-201", "G02"), ("SQ-301", "G10"), ("SD-401", "G24"), ("NO-301", "G26"), ("KU-201", "G18")]
    must_cover = ["js.closures", "sql.perf", "sd.async", "node.runtime", "k8s.config", "react.hooks"]
    ev, t = [], 0.0
    ev.append({"t": t, "type": "session_start", "planned_minutes": 30, "must_cover": must_cover})
    for i, (qid, gid) in enumerate(plan):
        ev.append({"t": t, "type": "interviewer", "qid": qid, "words": 22})
        t += 22 / WPS_INTERVIEWER
        if i == 2:                                      # the interviewer tells a long story before listening
            ev.append({"t": t, "type": "interviewer", "qid": None, "words": 260})
            t += 260 / WPS_INTERVIEWER
        silence = 24 if i == 3 else 3
        ev.append({"t": t + silence / 2, "type": "audio_level", "db": -52.0 if i == 1 else -28.0})
        t += silence
        if silence >= SILENCE_CUE_S:
            ev.append({"t": t - 0.1, "type": "silence", "seconds": silence})
        text = gold[gid][4]
        t += len(text.split()) / WPS_CANDIDATE
        ev.append({"t": t, "type": "answer_end", "qid": qid, "gold": gid, "text": text})
        t += DISCUSSION_S
    ev.append({"t": 25.5 * 60, "type": "tick"})
    return sorted(ev, key=lambda e: e["t"])


class RealTimeFeedback:
    def __init__(self, src):
        self.d47, self.S = src.d47, src.scorer

    def topic_of(self, qid):
        return self.S.h.questions[qid].topic

    def run(self, events, repeats=3):
        talk = deque(maxlen=4)                         # (who, words) of the last two exchanges
        last_sent = {}
        covered, nudges, cues, lat = set(), [], [], []
        must, planned = [], 30
        for e in events:
            ty = e["type"]
            if ty == "session_start":
                must, planned = e["must_cover"], e["planned_minutes"]
            elif ty == "interviewer":
                talk.append(("i", e["words"]))
                if e["qid"]:
                    covered.add(self.topic_of(e["qid"]))
                iw = sum(w for who, w in talk if who == "i") / WPS_INTERVIEWER
                cw = sum(w for who, w in talk if who == "c") / WPS_CANDIDATE
                cool = e["t"] - last_sent.get("talk_share", -1e9) >= NUDGE_COOLDOWN_S
                if iw + cw > 60 and iw / (iw + cw) > TALK_SHARE_MAX and cool:
                    last_sent["talk_share"] = e["t"]
                    nudges.append({"t": round(e["t"], 1), "to": "interviewer", "kind": "talk_share",
                                   "text": f"You have spoken {round(100 * iw / (iw + cw))}% of the last exchanges; "
                                           "let the candidate answer."})
            elif ty == "audio_level" and e["db"] < QUIET_DB:
                cues.append({"t": round(e["t"], 1), "to": "candidate", "kind": "audio",
                             "text": "Your microphone sounds quiet. Move closer or check the input level."})
            elif ty == "silence":
                cues.append({"t": round(e["t"], 1), "to": "candidate", "kind": "silence",
                             "text": "Take your time. You can ask the interviewer to repeat the question."})
            elif ty == "answer_end":
                talk.append(("c", len(e["text"].split())))
                item = self.S.item_for(e["qid"])
                best, s = None, None
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    s = self.S.score(e["text"], item)
                    ms = (time.perf_counter() - t0) * 1000
                    best = ms if best is None else min(best, ms)
                t1 = time.perf_counter()
                nd = self._answer_nudge(e, s)
                compose = (time.perf_counter() - t1) * 1000
                lat.append({"qid": e["qid"], "scoring_ms": round(best, 2), "compose_ms": round(compose, 3)})
                if nd:
                    nudges.append(nd)
            elif ty == "tick":
                left = planned - e["t"] / 60
                cues.append({"t": round(e["t"], 1), "to": "candidate", "kind": "time",
                             "text": f"About {round(left)} minutes left in this interview."})
                gap = [m for m in must if m not in covered]
                if gap:
                    nudges.append({"t": round(e["t"], 1), "to": "interviewer", "kind": "coverage",
                                   "text": "Not yet covered: " + ", ".join(gap) + "."})
        for c in cues:
            c["violations"] = [m.group(0) for m in CANDIDATE_CUE_WORDS.finditer(c["text"])]
        sc = [x["scoring_ms"] for x in lat]
        p95 = sorted(sc)[max(0, math.ceil(0.95 * len(sc)) - 1)]
        comp = max(x["compose_ms"] for x in lat)
        total = LATENCY_BUDGET_MS["asr_final_segment"] + p95 + comp + LATENCY_BUDGET_MS["network_ui"]
        return {"nudges": nudges, "candidate_cues": cues, "latency": lat,
                "latency_budget": {"asr_final_segment_ms (assumed)": 300, "scoring_p95_ms (measured)": round(p95, 1),
                                   "nudge_compose_ms (measured)": round(comp, 2), "network_ui_ms (assumed)": 150,
                                   "total_ms": round(total, 1), "budget_ms": LATENCY_BUDGET_MS["total_budget"],
                                   "within_budget": total <= LATENCY_BUDGET_MS["total_budget"]},
                "covered_topics": sorted(covered)}

    def _answer_nudge(self, e, s):
        if s.grade == "strong":
            return {"t": round(e["t"], 1), "to": "interviewer", "kind": "move_on", "qid": e["qid"],
                    "text": "Answer covers the question in depth; move to the next topic.", "basis": s.depth_class}
        weakest = min(self.d47.PARAMS, key=lambda k: (s.parameters[k]["score"], k))
        f = s.to_dict(features=True)["features"]
        miss = f["missing"][:1]
        text = PROBE_FOR[weakest] + (f" Not covered yet: {miss[0]}." if miss else "")
        return {"t": round(e["t"], 1), "to": "interviewer", "kind": "follow_up", "qid": e["qid"], "text": text,
                "basis": f"{s.depth_class}, weakest {weakest}"}


# ---------------------------------------------------------------------------
# 7) Interview analytics dashboard
# ---------------------------------------------------------------------------
STAGES = ["ats", "screening", "hr", "technical", "machine_test", "integrity", "decision"]
PSI_BINS = {"ats": [0, 50, 60, 70, 80, 90, 101], "screening": [0, 50, 60, 70, 80, 90, 101],
            "hr": [0, 50, 60, 70, 80, 90, 101], "machine_test": [0, 50, 60, 70, 80, 90, 101],
            "decision": [0, 50, 60, 70, 80, 90, 101], "technical": [0, 2, 3, 3.5, 4, 4.5, 7]}
MIN_GROUP_N = 30


def psi(expected, actual, bins, eps=0.5):
    def hist(v):
        h = [0] * (len(bins) - 1)
        for x in v:
            for i in range(len(bins) - 1):
                if bins[i] <= x < bins[i + 1]:
                    h[i] += 1
                    break
        n = len(v) + eps * len(h)
        return [(c + eps) / n for c in h]
    e, a = hist(expected), hist(actual)
    return round(sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a)), 3)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def adverse_impact(groups, min_n=MIN_GROUP_N):
    """groups: {name: (selected, total)} -> selection-rate ratios vs the highest rate (four-fifths rule)."""
    rates = {g: (s / n if n else 0.0) for g, (s, n) in groups.items()}
    top = max(rates.values()) if rates else 0
    out = {}
    for g, (s, n) in groups.items():
        ratio = round(rates[g] / top, 3) if top else None
        out[g] = {"selected": s, "n": n, "rate": round(rates[g], 3), "rate_ci95": wilson(s, n), "ratio": ratio,
                  "status": ("insufficient data" if n < min_n else "flag" if ratio is not None and ratio < 0.8
                             else "ok")}
    return out


class AnalyticsDashboard:
    WIDGETS = [
        ("W01", "KPI tiles", "tiles", "candidates, decisions by category, AI-panel agreement, median journey time",
         "recruiter, hiring manager", "C3", 1),
        ("W02", "Stage funnel", "funnel", "candidates advanced at each stage", "recruiter", "C3", 1),
        ("W03", "Score distributions by stage", "strip", "stage scores of the period", "AI ops", "C3", 1),
        ("W04", "AI vs panel agreement by stage", "bars", "share of judgements equal to the reviewer panel",
         "AI ops, TA lead", "C3", 10),
        ("W05", "Drift (PSI) by stage", "bars", "population stability index, current vs reference release",
         "AI ops", "C2", 10),
        ("W06", "Adverse-impact ratio", "table", "selection rate per group / highest group, Wilson CI",
         "compliance", "C2", MIN_GROUP_N),
        ("W07", "Human review load", "tiles", "holds, integrity reviews, reviewer hours", "TA lead", "C3", 1),
        ("W08", "Consent and alternatives", "bars", "AI stages routed to a human alternative, features off",
         "compliance", "C2", 1),
    ]

    def __init__(self, src):
        self.e56, self.e57, self.e55 = src.ev["day56"], src.ev["day57"], src.ev["day55"]

    def build(self):
        res = self.e57["results"]
        cats = Counter(r["decision"]["category"] for r in res)
        coh = self.e57["cohort"]
        funnel = []
        for st in STAGES:
            reached = sum(1 for r in res if any(s["stage"] == st and s["status"] == "ok" for s in r["stages"]))
            adv = sum(1 for r in res for s in r["stages"] if s["stage"] == st and s["status"] == "ok"
                      and (s["label"] in ("advance", "Selected", "CLEAR", "LOW") or
                           (st == "integrity" and (r["decision"].get("integrity_review") or {}).get("outcome")
                            == "benign")))
            funnel.append({"stage": st, "reached": reached, "advanced": adv})
        scores = {st: [s["score"] for r in res for s in r["stages"] if s["stage"] == st and s["score"] is not None]
                  for st in STAGES}
        before = {st: [j["stages"][st]["native"] for j in self.e56["journeys"]
                       if j["stages"].get(st, {}).get("native") is not None]
                  for st in STAGES if st != "integrity"}
        before["decision"] = [j["fit"] for j in self.e56["journeys"] if j.get("fit") is not None]
        drift = {}
        for st, bins in PSI_BINS.items():
            v = psi(before.get(st, []), scores.get(st, []), bins)
            drift[st] = {"psi": v, "n": len(scores.get(st, [])),
                         "status": ("insufficient data" if len(scores.get(st, [])) < 10 else
                                    "major shift - review calibration" if v > 0.25 else
                                    "moderate shift" if v > 0.1 else "stable")}
        req = self.e56["scope"]["requisitions"]
        fam = defaultdict(lambda: [0, 0])
        for r in res:
            g = "engineering" if r["requisition"] in ("REQ-T01", "REQ-T02", "REQ-T03", "REQ-T05") else "business"
            fam[g][1] += 1
            fam[g][0] += r["decision"]["category"] == "Selected"
        ai = adverse_impact({g: tuple(v) for g, v in fam.items()})
        holds = cats.get("HOLD_REVIEW", 0) + cats.get("Hold", 0)
        integ = sum(1 for r in res if r["decision"].get("integrity_review"))
        gate = Counter()
        for g in self.e55["compliance_design"]["gate_summary"]:
            gate[g["route"]] += g["count"]
        tiles = {"candidates": len(res), "decisions": dict(cats),
                 "final_agreement_with_panel": self.e57["summary"]["final_agreement_after"],
                 "stage_agreement": coh["after"]["overall_agreement"], "kappa": coh["after"]["kappa"],
                 "journey_median_ms": self.e56["performance"]["journey_ms"]["median"]}
        return {
            "period": "Day 57 stable cohort (E01-E11) vs Day 56 reference run",
            "widgets": [dict(zip(("id", "title", "type", "metric", "audience", "data_class", "min_n"), w))
                        for w in self.WIDGETS],
            "W01_tiles": tiles, "W02_funnel": funnel,
            "W03_scores": {k: v for k, v in scores.items() if v},
            "W04_agreement": {"before": coh["before"]["stage_agreement"], "after": coh["after"]["stage_agreement"]},
            "W05_drift": drift, "W06_adverse_impact": ai,
            "W07_review_load": {"holds": holds, "integrity_reviews": integ,
                                "reviewer_minutes": holds * 20 + integ * 15,
                                "population_hold_rate": self.e56["population_study"]["ai"]["hold_rate"]},
            "W08_consent": dict(gate),
            "requisitions": {k: v["title"] for k, v in req.items()},
            "notes": ["n = 11 is a demonstration; PSI and adverse impact show 'insufficient data' below their minimum n",
                      "the dashboard reads de-identified rows (Day 55 D15) except for the recruiter's own pipeline"],
        }


# ---------------------------------------------------------------------------
# 8) Decision firewall: data lineage from sources to outputs
# ---------------------------------------------------------------------------
NODE_KIND = {
    "resume": "source", "screening_audio": "source", "interview_transcript": "source", "interview_video": "source",
    "screen_share": "source", "practice_answers": "source", "practice_audio": "source", "reviewer_labels": "source",
    "face_template": "biometric", "behaviour_features": "context", "integrity_signals": "evidence",
    "inferred_affect": "affect", "delivery_features": "practice",
    "ats_score": "score", "screening_score": "score", "hr_score": "score", "technical_score": "score",
    "machine_test_score": "score", "integrity_tag": "evidence", "identity_match_flag": "evidence",
    "human_review": "human", "calibration": "model", "fit": "score", "decision": "decision",
    "coaching_feedback": "output", "suggestions": "output", "dashboard": "output", "copilot_nudges": "output",
}
EDGES_PROPOSED = [
    ("resume", "ats_score"), ("screening_audio", "screening_score"), ("interview_transcript", "hr_score"),
    ("interview_transcript", "technical_score"), ("screen_share", "technical_score"),
    ("interview_video", "behaviour_features"), ("interview_video", "integrity_signals"),
    ("integrity_signals", "integrity_tag"), ("interview_video", "face_template"),
    ("face_template", "identity_match_flag"), ("identity_match_flag", "human_review"),
    ("integrity_tag", "human_review"), ("human_review", "decision"),
    ("ats_score", "fit"), ("screening_score", "fit"), ("hr_score", "fit"), ("technical_score", "fit"),
    ("machine_test_score", "fit"), ("fit", "decision"), ("reviewer_labels", "calibration"),
    ("calibration", "fit"), ("behaviour_features", "dashboard"), ("decision", "suggestions"),
    ("technical_score", "suggestions"), ("hr_score", "suggestions"), ("decision", "dashboard"),
    ("practice_answers", "coaching_feedback"), ("practice_audio", "delivery_features"),
    ("delivery_features", "coaching_feedback"), ("interview_transcript", "copilot_nudges"),
]
EDGES_REJECTED = {"F-09": [("interview_video", "inferred_affect"), ("screening_audio", "inferred_affect"),
                           ("inferred_affect", "hr_score")],
                  "F-10": [("interview_video", "inferred_affect"), ("inferred_affect", "fit")],
                  "shortcut": [("practice_answers", "technical_score"), ("behaviour_features", "hr_score")]}
FIREWALL_RULES = [
    ("FW-1", "affect", "decision", "inferred affect never reaches a decision"),
    ("FW-2", "practice", "decision", "practice-mode data never reaches a decision (separate purpose P7)"),
    ("FW-3", "context", "decision", "behaviour features stay context only (Day 48 weight 0)"),
    ("FW-4", "biometric", "decision", "a biometric signal reaches a decision only through a human review"),
]
PRACTICE_SOURCES = ("practice_answers", "practice_audio")


def lineage_check(edges):
    g = defaultdict(list)
    for a, b in edges:
        g[a].append(b)
    kind = dict(NODE_KIND)
    for s in PRACTICE_SOURCES:
        kind[s] = "practice"

    def paths(start, target):
        out, stack = [], [(start, [start])]
        while stack:
            n, p = stack.pop()
            for m in g.get(n, []):
                if m in p:
                    continue
                if m == target:
                    out.append(p + [m])
                else:
                    stack.append((m, p + [m]))
        return out
    viol = []
    for rid, k, target, why in FIREWALL_RULES:
        for n in sorted(x for x in kind if kind[x] == k):
            for p in paths(n, target):
                if rid == "FW-4" and "human_review" in p:
                    continue
                viol.append({"rule": rid, "path": " -> ".join(p), "why": why})
    return viol


def firewall_report():
    rep = {"rules": [dict(zip(("id", "from_kind", "to", "rule"), r)) for r in FIREWALL_RULES],
           "proposed": {"edges": len(EDGES_PROPOSED), "violations": lineage_check(EDGES_PROPOSED)},
           "rejected_designs": {}}
    for k, extra in EDGES_REJECTED.items():
        v = lineage_check(EDGES_PROPOSED + extra)
        rep["rejected_designs"][k] = {"added_edges": [" -> ".join(e) for e in extra], "violations": v}
    return rep


# ---------------------------------------------------------------------------
# 9) Capacity planning for scale
# ---------------------------------------------------------------------------
ASSUMPTIONS = {
    "funnel_share": {"ats": 1.0, "screening": 0.40, "hr": 0.22, "technical": 0.14, "machine_test": 0.12,
                     "decision": 0.12},
    "session_minutes": {"screening": 8, "hr": 25, "technical": 45, "machine_test": 60},
    "working_days_per_month": 22, "hours_per_day": 9, "peak_hour_factor": 2.0, "cpu_target_utilisation": 0.6,
    "asr_streams_per_gpu": 40, "answers_per_minute_technical": 0.7, "reviewer_minutes_per_hold": 20,
    "reviewer_minutes_per_integrity_review": 15, "integrity_review_share": 0.10, "target_hold_rate": 0.20,
    "min_replicas": 2,
    "note": "planning assumptions, to be replaced by pilot measurements (M1); CPU times are Day 56 p90 per stage",
}


def erlang_c(c, a):
    """P(wait) for c servers and offered load a (Erlangs)."""
    if a >= c:
        return 1.0
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / math.factorial(c) * c / (c - a)
    return top / (s + top)


def servers_for(lam, service_s, target_wait_p=0.01):
    a = lam * service_s
    c = max(1, math.ceil(a))
    while erlang_c(c, a) > target_wait_p:
        c += 1
    return c, round(a, 3)


def capacity(volumes, perf, hold_rate, scoring_ms):
    A = ASSUMPTIONS
    p90 = {k: v["p90_ms"] for k, v in perf["per_stage_warm"].items()}
    p90["machine_test"] = perf["cold_first_run_ms"]["machine_test"]     # every submission runs in a fresh sandbox
    rows = []
    for vol in volumes:
        hours = A["working_days_per_month"] * A["hours_per_day"]
        peak_per_s = vol / hours / 3600 * A["peak_hour_factor"]
        cpu_s = {st: peak_per_s * A["funnel_share"].get(st, A["funnel_share"]["decision"]) * p90[st] / 1000
                 for st in ("parse", "ats", "screening", "hr", "technical", "machine_test", "decision")}
        workers = math.ceil(sum(cpu_s.values()) / A["cpu_target_utilisation"])
        sessions = {st: peak_per_s * A["funnel_share"][st] * m * 60 for st, m in A["session_minutes"].items()}
        streams = sessions["screening"] + sessions["hr"] + sessions["technical"]
        lam_ans = sessions["technical"] * A["answers_per_minute_technical"] / 60
        c, load = servers_for(lam_ans, scoring_ms / 1000)
        c = max(A["min_replicas"], c)
        decided = vol * A["funnel_share"]["decision"]

        def rev_hours(hr):
            return (decided * hr * A["reviewer_minutes_per_hold"] +
                    decided * A["integrity_review_share"] * A["reviewer_minutes_per_integrity_review"]) / 60
        rev_h = rev_hours(hold_rate)
        fte = A["working_days_per_month"] * 7
        rows.append({"applications_per_month": vol, "peak_arrivals_per_hour": round(peak_per_s * 3600, 1),
                     "batch_cpu_seconds_per_second": round(sum(cpu_s.values()), 3),
                     "batch_cpu_workers": max(A["min_replicas"], workers),
                     "reviewer_fte_at_target_hold_rate": round(rev_hours(A["target_hold_rate"]) / fte, 2),
                     "concurrent_sessions_peak": {k: round(v, 1) for k, v in sessions.items()},
                     "asr_streams_peak": round(streams, 1),
                     "asr_gpus": max(1, math.ceil(streams / A["asr_streams_per_gpu"])),
                     "live_scoring_servers": c, "live_scoring_load_erlang": load,
                     "reviewer_hours_per_month": round(rev_h, 1),
                     "reviewer_fte": round(rev_h / fte, 2)})
    return rows


# ---------------------------------------------------------------------------
# 10) Roadmap: milestones, schedule, critical path, gates
# ---------------------------------------------------------------------------
PHASES = {
    "P0": {"name": "Foundation (done)", "window": "Days 1-57 (done)",
           "exit": ["stable release 1.1.0: 49/49 edge cases, 38 bugs fixed, final agreement 9/11"]},
    "P1": {"name": "Pilot and insight",
           "exit": [">= 200 real candidates in shadow mode with panel labels in 2 role families",
                    "AI-panel final agreement >= 80% (Wilson lower bound >= 70%)",
                    "dashboard live with drift and adverse-impact widgets; no group ratio < 0.8 with n >= 30",
                    "suggestion guard: 0 violations in 500 generated texts; coaching beta NPS >= 30"]},
    "P2": {"name": "Assist in real time",
           "exit": ["co-pilot nudge p95 latency <= 1.5 s end to end", "interviewer coverage of must-cover skills "
                    ">= 95% (from baseline)", "calibration loop closes open issue O1; PSI alarms tested",
                    "screen-capture evidence passes shadow audit (G-C)"]},
    "P3": {"name": "Scale",
           "exit": ["100k applications / month at 99.5% availability", "multilingual screening extraction accuracy "
                    ">= 90% per language", "model registry: every model shadowed, then canaried, with rollback < 5 min"]},
}
MILESTONES = [
    # id, phase, name, weeks, deps, features, owner
    ("M1", "P1", "Real-data shadow pilot with panel labels", 10, [], ["F-13"], "TA + AI team"),
    ("M2", "P1", "Analytics dashboard v1", 6, [], ["F-03"], "AI ops"),
    ("M3", "P1", "Candidate improvement suggestions v1", 5, [], ["F-02"], "AI team"),
    ("M4", "P1", "Bias and adverse-impact audit framework", 4, ["M2"], [], "Compliance"),
    ("M5", "P1", "Coaching beta: practice mode + delivery feedback", 8, [], ["F-01", "F-11"], "AI team"),
    ("M6", "P2", "Calibration loop and drift alerts", 6, ["M1", "M4"], ["F-13"], "AI ops"),
    ("M7", "P2", "Event backbone and streaming plane", 10, ["M2"], [], "Platform"),
    ("M8", "P2", "Interviewer co-pilot + conduct analytics", 8, ["M7"], ["F-04", "F-12"], "AI team"),
    ("M9", "P2", "Candidate cues + live captions", 4, ["M7"], ["F-05", "F-08"], "Platform"),
    ("M10", "P2", "Screen and whiteboard capture", 8, ["M7", "M4"], ["F-06"], "AI team"),
    ("M11", "P3", "Multi-tenant scale-out to 100k / month", 12, ["M7"], [], "Platform"),
    ("M12", "P3", "Multilingual voice screening", 14, ["M4", "M7"], ["F-14"], "AI team"),
    ("M13", "P3", "Identity continuity (consent, DPIA, human review)", 8, ["M4", "M11"], ["F-07"], "Security"),
    ("M14", "P3", "Model registry, canary and continuous evaluation", 6, ["M6", "M11"], [], "AI ops"),
]


PLATFORM_MILESTONES = {"M4", "M7", "M11"}      # audit framework, streaming plane, scale-out


def schedule(ms=MILESTONES):
    by = {m[0]: m for m in ms}
    order, seen = [], set()

    def visit(n, stack=()):
        if n in stack:
            raise ValueError("dependency cycle at " + n)
        if n in seen:
            return
        for d in by[n][4]:
            visit(d, stack + (n,))
        seen.add(n)
        order.append(n)
    for m in ms:
        visit(m[0])
    es, ef = {}, {}
    for n in order:
        es[n] = max([ef[d] for d in by[n][4]] or [0])
        ef[n] = es[n] + by[n][3]
    end = max(ef.values())
    lf, ls = {}, {}
    succ = defaultdict(list)
    for m in ms:
        for d in m[4]:
            succ[d].append(m[0])
    for n in reversed(order):
        lf[n] = min([ls[s] for s in succ[n]] or [end])
        ls[n] = lf[n] - by[n][3]
    crit = [n for n in order if ls[n] == es[n]]
    path, cur = [], None
    starts = [n for n in crit if es[n] == 0]
    cur = max(starts, key=lambda n: ef[n]) if starts else None
    while cur:
        path.append(cur)
        nxt = [s for s in succ[cur] if s in crit and es[s] == ef[cur]]
        cur = max(nxt, key=lambda n: ef[n]) if nxt else None
    rows = [{"id": m[0], "phase": m[1], "name": m[2], "weeks": m[3], "deps": m[4], "features": m[5],
             "owner": m[6], "start_week": es[m[0]], "end_week": ef[m[0]], "slack_weeks": ls[m[0]] - es[m[0]]}
            for m in ms]
    return {"start": ROADMAP_START, "end_week": end, "milestones": rows, "critical_path": path}


def ancestors(mid, ms=MILESTONES):
    by = {m[0]: m for m in ms}
    out, st = set(), list(by[mid][4])
    while st:
        n = st.pop()
        if n not in out:
            out.add(n)
            st.extend(by[n][4])
    return out


def roadmap_checks(prio, sched):
    st = {p["id"]: p for p in prio}
    issues = []
    placed = set()
    for m in MILESTONES:
        for f in m[5]:
            placed.add(f)
            if st[f]["status"] == "blocked":
                issues.append(f"{m[0]} schedules blocked feature {f}")
            if "G-C" in st[f]["gates"] and m[0] != "M1" and "M4" not in ancestors(m[0]) and m[0] != "M4":
                if not (f == "F-13" and m[0] == "M1"):
                    issues.append(f"{m[0]} ships decision-touching {f} before the audit framework M4")
    for p in prio:
        if p["status"] != "blocked" and p["id"] not in placed:
            issues.append(f"{p['id']} has no milestone")
        if p["status"] == "go" and p["horizon"] != "Now" and not set(p["waits_for"]) & PLATFORM_MILESTONES:
            issues.append(f"{p['id']} is ready ('go') but scheduled {p['horizon']} without a platform dependency")
    window = {}
    for r in sched["milestones"]:
        lo, hi = window.get(r["phase"], (r["start_week"], r["end_week"]))
        window[r["phase"]] = (min(lo, r["start_week"]), max(hi, r["end_week"]))
    return {"ok": not issues, "issues": issues, "phase_weeks": {k: list(v) for k, v in sorted(window.items())}}


# ---------------------------------------------------------------------------
# 11) Future architecture
# ---------------------------------------------------------------------------
SERVICES = [
    # name, plane, responsibility, scaling, slo, data classes, features, sync calls
    ("api-gateway", "edge", "v1/v2 API, auth, consent gate, rate limits (Day 57 API, Day 55 A1-A8)", "horizontal",
     "99.9%, p95 < 300 ms", ["C3"], ["F-02", "F-03"], ["consent-service"]),
    ("consent-service", "governance", "purposes P1-P7, human alternatives, withdrawal (Day 55)", "horizontal",
     "99.95%", ["C3"], ["F-01", "F-07"], []),
    ("media-gateway", "realtime", "WebRTC SFU, recording on consent, on-device feature relay", "horizontal (rooms)",
     "99.9%, < 250 ms media", ["C4"], ["F-05", "F-06", "F-07", "F-08"], []),
    ("streaming-asr", "realtime", "partial and final transcripts, captions, languages", "GPU pool", "final segment "
     "< 300 ms", ["C4"], ["F-04", "F-08", "F-14"], []),
    ("live-insight", "realtime", "co-pilot nudges and candidate cues on Day 47 scorer (advisory)", "horizontal",
     "nudge p95 < 1.5 s", ["C3"], ["F-04", "F-05", "F-12"], ["scoring-workers"]),
    ("scoring-workers", "assessment", "Days 8-50 engines as stateless workers (parse, ATS, screening, HR, technical)",
     "queue depth autoscale", "batch p95 < 5 s", ["C3", "C4"], ["F-06", "F-14"], []),
    ("sandbox-runners", "assessment", "machine-test execution (Day 50), isolated", "queue depth autoscale",
     "p95 < 60 s per run", ["C3"], [], []),
    ("integrity-service", "assessment", "Day 49 signals, identity continuity, review queue", "horizontal",
     "flag to reviewer < 5 min", ["C4"], ["F-07"], []),
    ("decision-service", "assessment", "Day 51 fit + FRA-1.1 decision, firewall-checked inputs", "horizontal",
     "99.95%", ["C3"], ["F-13"], ["feature-store"]),
    ("coaching-service", "growth", "practice pool, feedback, learning plan; separate tenant and purpose P7",
     "horizontal", "p95 < 2 s", ["C3"], ["F-01", "F-11"], ["scoring-workers"]),
    ("suggestion-service", "growth", "candidate suggestions + content guard (Day 53 reports)", "horizontal",
     "p95 < 2 s", ["C3"], ["F-02"], ["feature-store"]),
    ("event-bus", "data", "topics with outbox pattern, replay, per-topic retention", "partitions", "99.95%",
     ["C3", "C4"], [], []),
    ("feature-store", "data", "decision-eligible and context-only namespaces (firewall)", "horizontal",
     "p95 < 50 ms", ["C3"], ["F-02", "F-13"], []),
    ("model-registry", "ml", "versions, model cards, shadow / canary routing, rollback", "small", "99.9%", ["C2"],
     ["F-13"], []),
    ("evaluation-service", "ml", "panel labels, agreement, PSI drift, adverse impact (Day 56 harness)", "batch",
     "daily", ["C2"], ["F-03", "F-13"], []),
    ("analytics-warehouse", "data", "de-identified facts (Day 55 D15) for the dashboard", "columnar", "hourly",
     ["C2"], ["F-03", "F-12"], []),
    ("audit-log", "governance", "hash-chained WORM log, checkpoints (Day 55)", "append-only", "no loss",
     ["C3"], [], []),
]
TOPICS = ["application.received", "resume.parsed", "stage.scored", "session.started", "transcript.segment",
          "answer.completed", "insight.nudge", "decision.proposed", "decision.confirmed", "review.label",
          "consent.changed", "practice.attempt", "model.promoted", "drift.alert"]
ADRS = [
    ("ADR-01", "Event-driven backbone with a transactional outbox", "stages publish 'stage.scored'; replay rebuilds "
     "any projection; no dual writes"),
    ("ADR-02", "Decision firewall in CI", "the lineage check (FW-1..FW-4) runs on every change to the feature "
     "graph; a violating edge fails the build"),
    ("ADR-03", "Video features extracted on the device", "raw video is not uploaded for analysis; only allow-listed "
     "features (Day 48/49) and, with consent, recordings for human review"),
    ("ADR-04", "Practice data is a separate tenant and purpose (P7)", "coaching cannot read assessment data and "
     "assessment cannot read practice data"),
    ("ADR-05", "Shadow, then canary, then promote", "a model version scores in shadow on real traffic, is compared "
     "with panel labels and adverse impact, then takes 5% -> 25% -> 100%"),
    ("ADR-06", "Stateless scoring workers, autoscaled on queue depth", "Days 8-50 engines run unchanged inside "
     "workers; state lives in the event log and stores"),
    ("ADR-07", "Generative models draft, they do not score", "LLMs may draft co-pilot follow-ups and suggestion "
     "wording grounded in evidence; every score stays with the tested engines"),
    ("ADR-08", "People decide", "all decisions remain 'awaiting human confirmation' (Day 52/57); nudges and "
     "suggestions are advisory and logged"),
]


def architecture_checks():
    names = {s[0] for s in SERVICES}
    issues = []
    g = {s[0]: s[7] for s in SERVICES}
    for s in SERVICES:
        for c in s[7]:
            if c not in names:
                issues.append(f"{s[0]} calls unknown {c}")
    state = {}

    def dfs(n):
        state[n] = 1
        for m in g.get(n, []):
            if state.get(m) == 1:
                issues.append(f"synchronous cycle through {n} -> {m}")
            elif not state.get(m):
                dfs(m)
        state[n] = 2
    for n in g:
        if not state.get(n):
            dfs(n)
    served = {f for s in SERVICES for f in s[6]}
    for f in FEATURES:
        st, _, _ = gate_status(f)
        if st != "blocked" and f["id"] not in served:
            issues.append(f"{f['id']} has no owning service")
        if st == "blocked" and f["id"] in served:
            issues.append(f"blocked {f['id']} is served by a service")
    for s in SERVICES:
        if "C4" in s[5] and s[1] not in ("realtime", "assessment", "data"):
            issues.append(f"{s[0]} holds C4 data outside the restricted planes")
    if "coaching-service" in g and any(c in ("decision-service",) for c in g["coaching-service"]):
        issues.append("coaching-service calls the decision service (ADR-04)")
    return {"ok": not issues, "issues": issues, "services": len(SERVICES), "topics": len(TOPICS)}


# ---------------------------------------------------------------------------
# 12) Self-tests
# ---------------------------------------------------------------------------
def selftest(src=None, built=None):
    T = []

    def t(name, cond, detail=""):
        T.append({"test": name, "passed": bool(cond), "detail": detail})
    t("Erlang C: one server at load 0.5 waits with p = 0.5", abs(erlang_c(1, 0.5) - 0.5) < 1e-9)
    t("Erlang C: more servers never wait more", erlang_c(3, 2) < erlang_c(2, 1.9) or erlang_c(4, 2) < erlang_c(3, 2))
    t("PSI of identical samples is ~0", psi([10, 55, 75, 95], [10, 55, 75, 95], PSI_BINS["ats"]) < 1e-9)
    t("PSI grows with shift", psi([55] * 10, [95] * 10, PSI_BINS["ats"]) > 0.25)
    ai = adverse_impact({"A": (50, 100), "B": (30, 100), "C": (2, 5)})
    t("four-fifths rule: 0.30 / 0.50 = 0.6 -> flag", ai["B"]["status"] == "flag" and ai["B"]["ratio"] == 0.6)
    t("adverse impact: n < 30 -> insufficient data", ai["C"]["status"] == "insufficient data")
    lo, hi = wilson(5, 10)
    t("Wilson interval contains p", lo < 0.5 < hi)
    t("gate G-A blocks emotion scoring", gate_status(FEATURE_BY_ID["F-09"])[0] == "blocked"
      and gate_status(FEATURE_BY_ID["F-10"])[0] == "blocked")
    t("practice-only delivery feedback is not blocked", gate_status(FEATURE_BY_ID["F-11"])[0] == "go")
    t("biometric feature needs G-B", "G-B" in gate_status(FEATURE_BY_ID["F-07"])[1])
    t("content guard catches integrity and score leaks",
      content_guard("Your integrity review flagged gaze; you scored 64 points") != [])
    t("content guard passes a neutral tip", content_guard(HR_TIPS["Communication"]) == [])
    t("firewall: proposed graph has no violation", firewall_report()["proposed"]["violations"] == [])
    fr = firewall_report()["rejected_designs"]
    t("firewall: F-09 / F-10 / shortcuts are caught", all(v["violations"] for v in fr.values()))
    s = schedule()
    t("schedule: critical path starts at week 0 and ends at the last week",
      s["milestones"][0]["start_week"] == 0 and max(m["end_week"] for m in s["milestones"]) == s["end_week"])
    bad = MILESTONES + [("MX", "P3", "loop", 1, ["MY"], [], "x"), ("MY", "P3", "loop", 1, ["MX"], [], "x")]
    try:
        schedule(bad)
        t("schedule: dependency cycle raises", False)
    except ValueError:
        t("schedule: dependency cycle raises", True)
    t("roadmap: every live feature placed, none blocked, audit before decision features",
      roadmap_checks(prioritise(), s)["ok"], "; ".join(roadmap_checks(prioritise(), s)["issues"]))
    t("architecture: no unknown calls, no sync cycles, every live feature owned", architecture_checks()["ok"],
      "; ".join(architecture_checks()["issues"]))
    if src is not None:
        ce = CoachingEngine(src)
        t("practice pool exists in the Day 46 bank and is excluded from live interviews",
          set(ce.live_exclusion()["retire_from_live_bank"]) == set(PRACTICE_POOL))
        fb = ce.practice("JS-301", PRACTICE_DEMO["JS-301"][0])
        t("coaching: a tip and a weakest parameter for every answer", fb["tip"] and fb["weakest"] in COACH_TIPS)
        try:
            ce.practice("JS-201", "x")
            t("coaching: live-bank question refused in practice mode", False)
        except ValueError:
            t("coaching: live-bank question refused in practice mode", True)
    if built:
        co = built["prototypes"]["coaching"]["session"]
        t("coaching demo: every revised answer scores higher", all(r["lift"] > 0 for r in co),
          ", ".join(f"{r['qid']} {r['lift']:+.2f}" for r in co))
        sg = built["prototypes"]["suggestions"]["candidates"]
        t("suggestions: 0 guard violations reach a candidate", all(not s["violations"] for c in sg
                                                                    for s in c["suggestions"]))
        t("suggestions: at most 5 per candidate", all(len(c["suggestions"]) <= MAX_SUGGESTIONS for c in sg))
        rt = built["prototypes"]["realtime"]
        t("real time: no candidate cue carries a grade word", all(not c["violations"] for c in rt["candidate_cues"]))
        t("real time: latency within budget", rt["latency_budget"]["within_budget"],
          f"{rt['latency_budget']['total_ms']} ms")
    return T


# ---------------------------------------------------------------------------
# 13) Build
# ---------------------------------------------------------------------------
def build(src):
    B = baseline(src)
    prio = prioritise()
    ce = CoachingEngine(src)
    sess = ce.session(PRACTICE_DEMO)
    diag = ce.session({q: [a] for q, a in DIAGNOSTIC_DEMO.items()})
    se = SuggestionEngine(src)
    sugg = se.all()
    rtf = RealTimeFeedback(src)
    rt = rtf.run(live_stream(src.d47))
    dash = AnalyticsDashboard(src).build()
    sched = schedule()
    scoring_p95 = rt["latency_budget"]["scoring_p95_ms (measured)"]
    cap = capacity([1000, 10000, 25000, 100000], src.ev["day56"]["performance"],
                   src.ev["day56"]["population_study"]["ai"]["hold_rate"], max(scoring_p95, 1.0))
    built = {
        "schema": SCHEMA_ID, "version": VERSION, "as_of": AS_OF,
        "title": "Zecpath AI - Day 58 advanced feature proposal: AI roadmap, innovation proposal, future architecture",
        "builds_on": B["release"], "sources": src.fingerprint(),
        "baseline": B,
        "improvement_areas": improvement_areas(B),
        "innovation_proposal": {
            "features": [dict({k: v for k, v in f.items()}, rice=rice(f), risk_score=risk_score(f)) for f in FEATURES],
            "gates": GATES, "priority": prio,
            "scoring": "RICE = reach x 1000 x impact x confidence / effort (person-weeks); priority = RICE / (1 + "
                       "risk), risk = max(legal, bias, privacy) + 0.5 x mean; blocked features get priority 0"},
        "prototypes": {
            "coaching": {"pool": PRACTICE_POOL, "live_exclusion": ce.live_exclusion(), "session": sess,
                         "diagnostic": diag, "learning_plan": ce.learning_plan(sess + diag),
                         "note": "practice answers written by the report author; attempt 2 follows the tip given "
                                 "for attempt 1. Scores are real Day 47 engine output."},
            "suggestions": {"candidates": sugg, "hr_parameter_calibration": se.calibration,
                            "guard_terms": GUARD_TERMS.pattern},
            "realtime": dict(rt, stream="5 technical questions; candidate answers = Day 47 GOLD texts; timing, "
                                        "interviewer monologue and audio levels simulated"),
            "dashboard": dash,
            "firewall": firewall_report(),
        },
        "roadmap": {"phases": PHASES, "schedule": sched, "checks": roadmap_checks(prio, sched),
                    "capacity": {"assumptions": ASSUMPTIONS, "scoring_ms_used": scoring_p95, "rows": cap}},
        "architecture": {
            "services": [dict(zip(("name", "plane", "responsibility", "scaling", "slo", "data_classes", "features",
                                   "sync_calls"), s)) for s in SERVICES],
            "topics": TOPICS, "adrs": [dict(zip(("id", "decision", "consequence"), a)) for a in ADRS],
            "checks": architecture_checks()},
    }
    built["selftest"] = selftest(src, built)
    cats = Counter(p["status"] for p in prio)
    built["summary"] = {
        "features": len(FEATURES), "go": cats["go"], "conditional": cats["conditional"], "blocked": cats["blocked"],
        "top3": [p["id"] + " " + p["name"] for p in prio[:3]],
        "coaching_mean_lift": r2(statistics.mean(r["lift"] for r in sess), 3),
        "coaching_grades": {r["qid"]: " -> ".join(r["grades"]) for r in sess},
        "suggestions": sum(len(c["suggestions"]) for c in sugg), "suggestion_guard_blocks": sum(
            c["blocked_by_guard"] for c in sugg),
        "nudges": len(rt["nudges"]), "candidate_cues": len(rt["candidate_cues"]),
        "nudge_latency_ms": rt["latency_budget"]["total_ms"],
        "firewall_violations_proposed": len(built["prototypes"]["firewall"]["proposed"]["violations"]),
        "roadmap_weeks": sched["end_week"], "critical_path": " -> ".join(sched["critical_path"]),
        "selftests": f"{sum(t['passed'] for t in built['selftest'])}/{len(built['selftest'])}",
    }
    return built


def _print(o):
    print(json.dumps(o, indent=2, ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zecpath Day 58 advanced feature proposal")
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--coach", nargs=2, metavar=("QID", "ANSWER"))
    ap.add_argument("--suggest", metavar="CANDIDATE")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--dashboard", action="store_true")
    ap.add_argument("--firewall", action="store_true")
    ap.add_argument("--capacity", type=int, metavar="APPS_PER_MONTH")
    ap.add_argument("--roadmap", action="store_true")
    ap.add_argument("--architecture", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.features:
        for p in prioritise():
            print(f"{str(p['rank'] or '-'):>2} {p['id']} {p['name'][:46]:46} RICE {p['rice']:6} risk {p['risk']:4} "
                  f"prio {p['priority']:5} {p['status']:11} {p['horizon']}")
        return 0
    if a.firewall:
        _print(firewall_report()); return 0
    if a.roadmap:
        s = schedule()
        for m in s["milestones"]:
            print(f"{m['id']:4} {m['phase']} wk {m['start_week']:2}-{m['end_week']:2} slack {m['slack_weeks']:2} "
                  f"{m['name']}")
        print("critical path:", " -> ".join(s["critical_path"]), "| checks:", roadmap_checks(prioritise(), s))
        return 0
    if a.architecture:
        _print(architecture_checks()); return 0
    try:
        src = Sources(with_stable=bool(a.suggest) or not any(
            (a.coach, a.realtime, a.dashboard, a.capacity, a.selftest)))
    except SetupError as e:
        print("setup error:", e)
        return 2
    if a.coach:
        try:
            _print(CoachingEngine(src).practice(a.coach[0], a.coach[1]))
        except ValueError as e:
            print(f"{e}; practice pool: {', '.join(PRACTICE_POOL)}")
            return 2
        return 0
    if a.suggest:
        _print(SuggestionEngine(src).suggest(a.suggest)); return 0
    if a.realtime:
        _print(RealTimeFeedback(src).run(live_stream(src.d47))); return 0
    if a.dashboard:
        _print(AnalyticsDashboard(src).build()); return 0
    if a.capacity:
        rt = RealTimeFeedback(src).run(live_stream(src.d47))
        _print(capacity([a.capacity], src.ev["day56"]["performance"],
                        src.ev["day56"]["population_study"]["ai"]["hold_rate"],
                        rt["latency_budget"]["scoring_p95_ms (measured)"])); return 0
    if a.selftest:
        T = selftest(src)
        for x in T:
            print(("PASS " if x["passed"] else "FAIL ") + x["test"] + (f"  [{x['detail']}]" if x["detail"] else ""))
        return 0 if all(x["passed"] for x in T) else 1
    built = build(src)
    out = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_58"), OUT_FILE)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(built, f, indent=1, ensure_ascii=False)
    _print(built["summary"])
    fails = [x["test"] for x in built["selftest"] if not x["passed"]]
    if fails:
        print("FAILED:", fails)
    print("wrote", out)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
