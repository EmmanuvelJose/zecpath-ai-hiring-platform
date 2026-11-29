"""
Day 52 - Final Recommendation AI
================================
Zecpath AI Recruitment Platform: turns the Day 51 unified candidate score into a hiring outcome -
Selected, Hold / Review or Rejected - with a confidence score, the behaviour and integrity risk factors
that moved it, and an explanation a recruiter and the candidate can read. Rules and score work together:
hard rules decide the cases a score must not decide (integrity, missing evidence, a failed must-pass
round), the risk-adjusted score decides the rest, and guards send fragile decisions to a person.

One file covers the three Day 52 deliverables:

  1) Decision AI engine            -> DecisionEngine.decide(), RiskAssessor, ConfidenceModel, Sources
       Reads the Day 51 unified score object (Day 51 is loaded by path and re-runs Days 13/26 live), the
       Day 48 behaviour report and the Day 49 integrity report for the same candidate, and returns one
       decision object. Also a calculator path (DecisionEngine.decide_scores, CLI --decide) for any
       role / band / round scores / risk inputs.
  2) Recommendation logic          -> CATEGORIES, THRESHOLDS, RULES R1-R8, risk tables, confidence model
       Decision score = Hiring Fit - risk penalty (integrity, behaviour, evidence conflict; capped).
       Rules in priority order: R1 integrity HIGH -> Hold; R2 evidence incomplete -> Hold; R3 must-pass
       round below its bar -> Rejected; R6 score bands (>= 70 Selected, 60-70 Hold, < 60 Rejected);
       caps R4 (integrity MEDIUM) and R5 (claims above evidence) stop a Selected; guards R7 (behaviour
       alone may never decide) and R8 (confidence < 60 -> Hold). Every rule that fired is listed.
  3) Candidate decision output     -> DECISION_SCHEMA, render_card(), apply_review()
       One JSON object per candidate: category, automation level, decision score arithmetic, confidence
       with its components, risk factors with evidence and benign explanations, rules fired, reason codes,
       strengths / concerns, counterfactuals ("what would change this"), next actions, a neutral
       candidate message, the fields that were NOT used, and an audit block. apply_review() records the
       human decision next to the AI one (an override needs a reason).

Evidence: the seven Day 51 demo candidates (T01-T05 technical, C01/C02 customer success) are decided from
real upstream outputs. A seeded population (simulated, labelled as such) built from Day 51's calibration
generator, the Day 49 integrity tag rates and the Day 48 behaviour profiles compares score-only,
Day 51 gates and the hybrid policy, checks confidence calibration and the fairness of selection rates.

Usage
-----
  python final_recommendation_engine.py                    # build -> candidate_decisions.json
  python final_recommendation_engine.py --candidate T05    # decision card
  python final_recommendation_engine.py --decide frontend_react junior ats=60 screening=75 hr=72 technical=0.3 machine_test=85 --integrity MEDIUM --behaviour 78:fading
  python final_recommendation_engine.py --policy | --validate | --selftest

Exit codes: 0 success, 1 a self-test or validation check failed, 2 setup error. Pure standard library.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import textwrap

VERSION = "1.0.0"
OUT_FILE = "candidate_decisions.json"
SCHEMA_ID = "zecpath/candidate-decision/1.0"
MODEL_VERSION = "FRA-1.0"
AS_OF = "2026-10-05"

SRC = {
    "day51": ("scoring", "cross_round_aggregation_engine.py"),
    "day48": ("data", "interview_ai_data", "day_48", "behavioral_signal_model.json"),
    "day49": ("data", "interview_ai_data", "day_49", "integrity_risk_model.json"),
}


class SetupError(RuntimeError):
    pass


def _sha(text, n=16):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def _phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *SRC["day51"])):
            return c
    raise SetupError("Day 51 cross_round_aggregation_engine.py not found (expected under 'scoring/')")


def _load_py(key, root):
    path = os.path.join(root, *SRC[key])
    if not os.path.isfile(path):
        raise SetupError(f"{key}: {path} not found")
    spec = importlib.util.spec_from_file_location(f"zecpath_{key}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"zecpath_{key}"] = mod
    spec.loader.exec_module(mod)
    return mod


class Sources:
    """Day 51 (module, which loads Days 13/26/46 and reads Days 45/47/50) plus the Day 48 / 49 reports."""

    def __init__(self, run_upstream=True):
        self.root = _find_root()
        self.d51 = _load_py("day51", self.root)
        self.data = {}
        for key in ("day48", "day49"):
            path = os.path.join(self.root, *SRC[key])
            if not os.path.isfile(path):
                raise SetupError(f"{key}: {path} not found - run that day's engine first")
            with open(path, encoding="utf-8") as f:
                self.data[key] = json.load(f)
        self.behaviour = {p["candidate"]: p["behavior_report"] for p in self.data["day48"]["demo_packets"]}
        self.integrity = {p["candidate"]: p["integrity_report"] for p in self.data["day49"]["demo_packets"]}
        self.unified, self.d51_src = {}, None
        if run_upstream:
            self.d51_src = self.d51.Sources()
            objs, _, _ = self.d51.build_all(self.d51_src)
            self.unified = {o["candidate"]["candidate_id"]: o for o in objs}

    def fingerprint(self):
        out = {}
        for key, parts in SRC.items():
            with open(os.path.join(self.root, *parts), "rb") as f:
                out[key] = {"file": "/".join(parts), "sha256_16": hashlib.sha256(f.read()).hexdigest()[:16]}
        if self.d51_src is not None:
            out["day51_inputs"] = self.d51_src.fingerprint()
        return out


# ---------------------------------------------------------------------------
# 1) Decision categories and thresholds
# ---------------------------------------------------------------------------
CATEGORIES = {
    "SELECTED": {"label": "Selected", "order": 2,
                 "meaning": "meets the role's bar on demonstrated evidence with no open risk; moves to the offer stage",
                 "human_step": "recruiter approves the offer (high confidence: one-click; medium: checks the card first)"},
    "HOLD_REVIEW": {"label": "Hold / Review", "order": 1,
                    "meaning": "a person must look before any outcome: borderline score, open risk, conflicting or "
                               "missing evidence, or a fragile AI decision",
                    "human_step": "named reviewer decides within the SLA; the candidate hears 'under review'"},
    "REJECTED": {"label": "Rejected", "order": 0,
                 "meaning": "below the role's bar, or a must-pass round below its minimum bar",
                 "human_step": "recruiter confirms before the candidate is told (adverse-action check)"},
}
THRESHOLDS = {"select_at": 70.0, "reject_below": 60.0}   # same lines as Day 51 Good fit / Moderate fit
CONF_BANDS = [(80.0, "high"), (60.0, "medium"), (0.0, "low")]
LOW_CONFIDENCE = 60.0                                     # R8: an automated outcome below this goes to Hold

# ---------------------------------------------------------------------------
# 2) Risk factors: integrity (Day 49 + Day 50 hand-offs), behaviour (Day 48), evidence conflict (Day 51)
# ---------------------------------------------------------------------------
INTEGRITY_LEVELS = ["CLEAR", "LOW", "MEDIUM", "HIGH"]
INTEGRITY_PENALTY = {"CLEAR": 0.0, "LOW": 0.0, "MEDIUM": 6.0, "HIGH": 12.0}   # LOW: 16 of 17 Day 49 LOW tags were honest
BEHAVIOUR_MODE = "context"      # FRA-1.0: behaviour is shown, never scored; "penalty" is the tested ablation
BEHAVIOUR_CAP = 3.0             # behaviour can move the decision score by at most 3 points
CONFLICT_PENALTY = 3.0          # Day 51 G3 claims above evidence / bar straddle
RISK_CAP = 15.0
SOURCE_CONF = {"high": 0.95, "medium": 0.85, "low": 0.70, "none": 0.60}
ROUND_CONF = {"high": 1.0, "medium": 0.95, "low": 0.88}
MISSING_RISK_DATA = {"integrity": 0.92}   # confidence multiplier when no proctored round was integrity-checked


def behaviour_penalty(index, pattern, confidence):
    """Day 48 index 0-100 + attention pattern -> 0..3 points. Not usable (abstain / low confidence) -> 0."""
    if index is None or confidence in ("low", "none", None):
        return 0.0, "not usable (quality gate or low confidence): nothing inferred"
    p = 0.0 if index >= 85 else 1.0 if index >= 70 else 2.0
    why = f"index {index} -> {p:.0f}"
    if pattern in ("fading", "intermittent"):
        p += 1.0
        why += f"; pattern {pattern} +1"
    return min(p, BEHAVIOUR_CAP), why


class RiskAssessor:
    """Builds the risk-factor list from whatever risk inputs exist for the candidate."""

    @staticmethod
    def integrity_input(report=None, machine_items=None):
        if report is None and not machine_items:
            return None
        s = (report or {}).get("summary", {})
        level = s.get("tag", "CLEAR")
        evidence = [s["headline"]] if s.get("headline") else []
        if machine_items:
            evidence += machine_items
            if INTEGRITY_LEVELS.index(level) < INTEGRITY_LEVELS.index("MEDIUM"):
                level = "MEDIUM"               # machine-test hand-offs need a reviewer at least
        flags = sorted({f for fam in (report or {}).get("families", {}).values() for f in fam.get("flags", [])})
        evidence += [f"{f['id']} {f['name']}: {f['evidence']}" for f in (report or {}).get("flags", [])
                     if f.get("kind") == "pattern"][:3]
        benign = [f"{b['flag']}: {b['consider']}" for b in (report or {}).get("benign_explanations", [])][:4]
        return {"level": level, "risk": s.get("risk"), "confidence": s.get("confidence", "medium"),
                "report_id": (report or {}).get("report_id", "machine-test hand-off"), "evidence": evidence,
                "flags": flags, "benign": benign, "checklist": (report or {}).get("reviewer_checklist", []),
                "auto_reject": False}

    @staticmethod
    def behaviour_input(report=None):
        if report is None:
            return None
        s = report["summary"]
        return {"index": s.get("index"), "band": s.get("band"), "confidence": s.get("confidence"),
                "pattern": report.get("pattern", {}).get("pattern"), "report_id": report["report_id"],
                "headline": s.get("headline"),
                "insights": [f"{i['insight']} ({i['is_not']})" for i in report.get("insights", [])
                             if i["id"] in ("I3", "I4", "I7")]}

    def __init__(self, behaviour_mode=BEHAVIOUR_MODE):
        self.behaviour_mode = behaviour_mode

    def assess(self, unified, integrity, behaviour):
        factors = []
        if integrity is None:
            factors.append({"factor": "integrity", "status": "not assessed", "level": None, "penalty": 0.0,
                            "source": "no proctored round for this role", "evidence": [],
                            "note": "confidence reduced; nothing inferred"})
        else:
            factors.append({"factor": "integrity", "status": "assessed", "level": integrity["level"],
                            "risk": integrity["risk"], "penalty": INTEGRITY_PENALTY[integrity["level"]],
                            "confidence": integrity["confidence"], "source": integrity["report_id"],
                            "evidence": integrity["evidence"], "flags": integrity["flags"],
                            "benign_explanations": integrity["benign"],
                            "reviewer_checklist": integrity.get("checklist", []),
                            "note": "never an automatic rejection: HIGH -> R1 hold, MEDIUM -> R4 cap"})
        if behaviour is None:
            factors.append({"factor": "behaviour", "status": "not assessed", "level": None, "penalty": 0.0,
                            "source": "no video interview for this role", "evidence": [],
                            "note": "confidence reduced; nothing inferred"})
        else:
            p, why = behaviour_penalty(behaviour["index"], behaviour["pattern"], behaviour["confidence"])
            scored = self.behaviour_mode == "penalty"
            factors.append({"factor": "behaviour", "status": "assessed" if behaviour["index"] is not None
                            else "not usable", "level": behaviour["band"], "index": behaviour["index"],
                            "pattern": behaviour["pattern"], "penalty": p if scored else 0.0,
                            "penalty_if_scored": p, "mode": self.behaviour_mode,
                            "confidence": behaviour["confidence"],
                            "source": behaviour["report_id"], "evidence": [behaviour["headline"], why] +
                            behaviour["insights"],
                            "note": "context only: shown to the reviewer, adds support actions, never moves the "
                                    "score (R7); nervous gestures / composure are never used" if not scored else
                                    f"ablation: scored, capped at {BEHAVIOUR_CAP:.0f} pts, R7 guard"})
        g3 = [g for g in unified["gates"] if g["gate"] == "G3"]
        factors.append({"factor": "evidence_conflict", "status": "assessed",
                        "level": "conflict" if g3 else "consistent", "penalty": CONFLICT_PENALTY if g3 else 0.0,
                        "source": unified["score_id"], "evidence": g3[0]["why"] if g3 else
                        [f"{c['check']} {c['value']} ({c['status']})" for c in unified["consistency"]][:2],
                        "note": "claims above evidence or a bar straddle -> R5 cap"})
        total = round(min(RISK_CAP, sum(f["penalty"] for f in factors)), 1)
        lv = integrity["level"] if integrity else None
        overall = ("high" if lv == "HIGH" else "elevated" if lv == "MEDIUM" or total >= 6
                   else "low" if total > 0 else "none")
        return factors, total, overall


# ---------------------------------------------------------------------------
# 3) Rules (priority order) - the recommendation logic
# ---------------------------------------------------------------------------
RULES = [
    {"id": "R1", "kind": "override", "name": "Integrity HIGH", "outcome": "HOLD_REVIEW",
     "when": "Day 49 tag HIGH (or a Day 51 G1 hand-off rated HIGH)",
     "why": "an integrity finding is decided by a person on the evidence; never auto-rejected, never selected"},
    {"id": "R2", "kind": "override", "name": "Evidence incomplete", "outcome": "HOLD_REVIEW",
     "when": "Day 51 G4 provisional (coverage < 70%) or a must-pass round not taken",
     "why": "no final outcome on paper rounds alone"},
    {"id": "R3", "kind": "override", "name": "Must-pass round below its minimum bar", "outcome": "REJECTED",
     "when": "Day 51 G2: a must-pass round NRS < 50",
     "why": "the role cannot be done without that skill; the score cannot buy it back"},
    {"id": "R6", "kind": "score", "name": "Decision score bands", "outcome": "by score",
     "when": "decision score = Hiring Fit - risk penalty: >= 70 Selected, 60-70 Hold, < 60 Rejected",
     "why": "the same lines as Day 51 Good fit / Moderate fit"},
    {"id": "R4", "kind": "cap", "name": "Integrity MEDIUM", "outcome": "SELECTED -> HOLD_REVIEW",
     "when": "Day 49 tag MEDIUM, or machine-test integrity items handed off",
     "why": "a reviewer must look at the evidence before an offer"},
    {"id": "R5", "kind": "cap", "name": "Claims above evidence", "outcome": "SELECTED -> HOLD_REVIEW",
     "when": "Day 51 G3 conflict",
     "why": "the panel compares the conflicting rounds before an offer"},
    {"id": "R7", "kind": "guard", "name": "Behaviour may never decide alone", "outcome": "-> HOLD_REVIEW",
     "when": "the outcome without the behaviour penalty differs from the outcome with it",
     "why": "behaviour is context, not ability (Day 48); FRA-1.0 gives it no score weight, so R7 holds by "
            "construction; it fires only in the scored-behaviour ablation"},
    {"id": "R8", "kind": "guard", "name": "Low confidence", "outcome": "SELECTED/REJECTED -> HOLD_REVIEW",
     "when": f"confidence < {LOW_CONFIDENCE:.0f}",
     "why": "fragile automated outcomes go to a person"},
]
RULE_BY_ID = {r["id"]: r for r in RULES}
REASON_CODES = {
    "S-SCORE": "decision score at or above the select bar, no open risk",
    "H-INT-HIGH": "integrity risk HIGH: reviewer decides on the evidence",
    "H-EVIDENCE": "evidence incomplete: must-pass or most of the weighted rounds pending",
    "R-MUSTPASS": "a must-pass round is below its minimum bar",
    "H-BORDER": "decision score between the reject and select bars",
    "R-SCORE": "decision score below the reject bar",
    "H-INT-MED": "integrity risk MEDIUM: a reviewer must check before an offer",
    "H-CONFLICT": "claimed rounds well above demonstrated rounds",
    "H-BEHAVIOUR": "behaviour context alone would have changed the outcome",
    "H-LOWCONF": "AI confidence below 60",
}
HOLD_OWNER = {"R1": ("integrity reviewer + hiring manager", 24), "R2": ("recruiter (schedule pending rounds)", 72),
              "R4": ("integrity reviewer", 48), "R5": ("hiring panel", 48), "R6": ("hiring manager", 48),
              "R7": ("hiring manager", 48), "R8": ("hiring manager", 48)}
CANDIDATE_MESSAGE = {
    "SELECTED": "Thank you for completing every stage. We are pleased to move your application to the offer "
                "stage; a recruiter will contact you shortly.",
    "HOLD_REVIEW": "Thank you for completing the process. Your application is with our hiring team for a final "
                   "review, and we will update you within {when}.",
    "REJECTED": "Thank you for your time and effort. After careful review we will not be moving forward with "
                "this application. You may request feedback on the stages you completed.",
}
NOT_USED = ["nervous gestures and composure (Day 48: context only, never scored)",
            "age, gender, photo, name, address and other protected attributes (never collected by the rounds)",
            "integrity flags that Day 49 marked benign-explained without a pattern (logged only)",
            "the Day 51 reference percentile (shown to the panel, not used to decide)"]


class ConfidenceModel:
    """confidence = 100 x P(outcome holds) x evidence quality x risk-data completeness."""

    @staticmethod
    def margin_p(path, d, sd, extra=None):
        sd = max(sd, 0.5)
        sel, rej = THRESHOLDS["select_at"], THRESHOLDS["reject_below"]
        if path == "score_select":
            return _phi((d - sel) / sd)
        if path == "score_reject":
            return _phi((rej - d) / sd)
        if path == "score_hold":
            return _phi((sel - d) / sd) - _phi((rej - d) / sd)
        if path == "mustpass":            # two reasons to reject: the failed round and the score itself
            nrs, rsd = extra
            return max(_phi((50.0 - nrs) / max(rsd, 0.5)), _phi((rej - d) / sd))
        if path == "integrity":
            return SOURCE_CONF.get(extra, 0.85)
        return 0.95                                                   # R2 / caps / guards: certain to need a person

    @staticmethod
    def evidence_quality(unified):
        rows = [r for r in unified["rounds"] if r["status"] == "completed"]
        q = sum(r["weight_applied"] * ROUND_CONF.get(r["confidence"], ROUND_CONF["medium"]) for r in rows)
        return round(q * min(1.0, unified["hiring_fit"]["coverage"] / 0.85), 4)

    @staticmethod
    def risk_completeness(integrity, behaviour):
        q = 1.0
        if integrity is None:
            q *= MISSING_RISK_DATA["integrity"]
        return q

    def score(self, path, d, sd, unified, integrity, behaviour, extra=None):
        p = self.margin_p(path, d, sd, extra)
        e = 1.0 if path == "evidence" else self.evidence_quality(unified)   # R2 holds because evidence is missing
        q = self.risk_completeness(integrity, behaviour)
        value = round(100 * p * e * q, 1)
        band = next(b for t, b in CONF_BANDS if value >= t)
        return {"score": value, "band": band,
                "components": {"outcome_probability": round(p, 3), "evidence_quality": e,
                               "risk_data_completeness": round(q, 3), "path": path,
                               "formula": "100 x outcome_probability x evidence_quality x risk_data_completeness"}}


# ---------------------------------------------------------------------------
# 4) Decision AI engine
# ---------------------------------------------------------------------------
class DecisionEngine:
    def __init__(self, d51, behaviour_mode=BEHAVIOUR_MODE):
        self.d51 = d51
        self.risk = RiskAssessor(behaviour_mode)
        self.conf = ConfidenceModel()

    # -- core logic -------------------------------------------------------------------------------
    def _logic(self, unified, integrity, behaviour, factors, penalty, ignore_behaviour=False):
        hf = unified["hiring_fit"]
        fit = hf["score"]
        lo, hi = hf["interval90"]
        sd = (hi - lo) / (2 * self.d51.Z90)
        bpen = next(f["penalty"] for f in factors if f["factor"] == "behaviour")
        if ignore_behaviour:
            penalty = round(min(RISK_CAP, sum(f["penalty"] for f in factors if f["factor"] != "behaviour")), 1)
        d = round(fit - penalty, 1)
        gates = {g["gate"]: g for g in unified["gates"]}
        weights = unified["weights"]["configured"]
        rounds = {r["round"]: r for r in unified["rounds"]}
        mp_pending = [r for r in unified["weights"]["must_pass"] if rounds[r]["status"] == "pending"]
        mp_fail = [r for r in unified["weights"]["must_pass"] if rounds[r]["status"] == "completed"
                   and rounds[r]["normalized"] < 50]
        lv = integrity["level"] if integrity else "CLEAR"
        fired, codes = [], []
        if lv == "HIGH":
            cat, path, decisive, extra = "HOLD_REVIEW", "integrity", "R1", integrity["confidence"]
            fired.append("R1")
            codes.append("H-INT-HIGH")
        elif hf["provisional"] or mp_pending:
            cat, path, decisive, extra = "HOLD_REVIEW", "evidence", "R2", None
            fired.append("R2")
            codes.append("H-EVIDENCE")
        elif mp_fail:
            worst = min(mp_fail, key=lambda r: rounds[r]["normalized"])
            cat, path, decisive = "REJECTED", "mustpass", "R3"
            extra = (rounds[worst]["normalized"], rounds[worst]["sd"])
            fired.append("R3")
            codes.append("R-MUSTPASS")
        else:
            extra = None
            decisive = "R6"
            fired.append("R6")
            if d >= THRESHOLDS["select_at"]:
                cat, path = "SELECTED", "score_select"
            elif d >= THRESHOLDS["reject_below"]:
                cat, path = "HOLD_REVIEW", "score_hold"
                codes.append("H-BORDER")
            else:
                cat, path = "REJECTED", "score_reject"
                codes.append("R-SCORE")
            if cat == "SELECTED" and lv == "MEDIUM":
                cat, decisive, path, extra = "HOLD_REVIEW", "R4", "integrity", integrity["confidence"]
                fired.append("R4")
                codes.append("H-INT-MED")
            if cat == "SELECTED" and "G3" in gates:
                cat, decisive, path = "HOLD_REVIEW", "R5", "hold"
                fired.append("R5")
                codes.append("H-CONFLICT")
            if cat == "SELECTED":
                codes.append("S-SCORE")
        return {"category": cat, "path": path, "decisive": decisive, "extra": extra, "fired": fired,
                "codes": codes, "d": d, "sd": sd, "penalty": penalty, "behaviour_penalty": bpen,
                "mp_fail": mp_fail, "mp_pending": mp_pending}

    def decide(self, unified, integrity=None, behaviour=None):
        factors, penalty, overall = self.risk.assess(unified, integrity, behaviour)
        res = self._logic(unified, integrity, behaviour, factors, penalty)
        conf = self.conf.score(res["path"], res["d"], res["sd"], unified, integrity, behaviour, res["extra"])
        guards = []
        if res["behaviour_penalty"] > 0:
            alt = self._logic(unified, integrity, behaviour, factors, penalty, ignore_behaviour=True)
            if alt["category"] != res["category"]:
                guards.append({"rule": "R7", "without_behaviour": alt["category"], "with_behaviour": res["category"]})
                res.update(category="HOLD_REVIEW", decisive="R7")
                res["fired"].append("R7")
                res["codes"].append("H-BEHAVIOUR")
        if res["category"] in ("SELECTED", "REJECTED") and conf["score"] < LOW_CONFIDENCE:
            guards.append({"rule": "R8", "ai_outcome": res["category"], "confidence": conf["score"]})
            res.update(category="HOLD_REVIEW", decisive="R8")
            res["fired"].append("R8")
            res["codes"].append("H-LOWCONF")
            res["codes"] = [c for c in res["codes"] if c != "S-SCORE"]
        if res["decisive"] in ("R7", "R8"):
            conf = self.conf.score("hold", res["d"], res["sd"], unified, integrity, behaviour)
        return self._output(unified, integrity, behaviour, factors, overall, res, conf, guards)

    # -- output object ---------------------------------------------------------------------------
    def _automation(self, cat, conf_band, decisive):
        if cat == "SELECTED":
            if conf_band == "high":
                return {"level": "auto-advance", "requires_human_confirmation": True,
                        "detail": "moves to the offer stage now; the offer itself needs recruiter approval"}
            return {"level": "advance after check", "requires_human_confirmation": True,
                    "detail": "recruiter checks the card, then one click advances"}
        if cat == "REJECTED":
            return {"level": "confirm before notice", "requires_human_confirmation": True,
                    "detail": "queued for recruiter confirmation; nothing is sent to the candidate until then"}
        owner, sla = HOLD_OWNER.get(decisive, ("hiring manager", 48))
        return {"level": "review queue", "requires_human_confirmation": True, "owner": owner, "sla_hours": sla,
                "detail": f"{owner} decides within {sla} h"}

    def _strengths_concerns(self, unified):
        rows = [r for r in unified["rounds"] if r["status"] == "completed"]
        rel = sorted(((round((r["normalized"] - 70) * r["weight_applied"], 1), r) for r in rows),
                     key=lambda x: -x[0])
        strengths = [f"{r['name']}: NRS {r['normalized']} ({r['native']['label']}), {v:+.1f} pts vs the select bar"
                     for v, r in rel[:2] if v > 0]
        concerns = [f"{r['name']}: NRS {r['normalized']} ({r['native']['label']}), {v:+.1f} pts vs the select bar"
                    for v, r in reversed(rel) if v < 0][:2]
        return strengths, concerns

    def _counterfactuals(self, unified, factors, res):
        out = []
        d, cat = res["d"], res["category"]
        rows = {r["round"]: r for r in unified["rounds"] if r["status"] == "completed"}
        integ = next(f for f in factors if f["factor"] == "integrity")
        others = res["penalty"] - integ["penalty"]
        if integ.get("level") in ("HIGH", "MEDIUM"):
            d_clear = round(unified["hiring_fit"]["score"] - others, 1)
            band = ("Selected" if d_clear >= THRESHOLDS["select_at"] and not res["mp_fail"] and
                    not any(g["gate"] == "G3" for g in unified["gates"]) else
                    "Hold / Review" if d_clear >= THRESHOLDS["reject_below"] and not res["mp_fail"] else "Rejected")
            out.append(f"If the integrity review clears the session: decision score {d_clear} -> {band}")
            out.append("If the review confirms malpractice: the panel records Rejected with the evidence "
                       "(a human decision, never automatic)")
        for r in res["mp_fail"]:
            need = self.d51.denormalize(r, 50.0)
            out.append(f"{rows[r]['name']} would need NRS 50 (native {need}) to clear R3; it scored "
                       f"{rows[r]['normalized']}")
        if cat != "SELECTED" and res["decisive"] in ("R6", "R7", "R8") or (res["decisive"] == "R3"):
            gap = round(THRESHOLDS["select_at"] - d, 1)
            if gap > 0 and rows:
                top = max(rows.values(), key=lambda r: r["weight_applied"])
                need = top["normalized"] + gap / top["weight_applied"]
                if need <= 100:
                    out.append(f"{gap} more decision points reach Selected, e.g. {top['name']} NRS {top['normalized']}"
                               f" -> {round(need, 1)} (native {self.d51.denormalize(top['round'], need)})")
                else:
                    out.append(f"{gap} more decision points reach Selected: not reachable through "
                               f"{top['name']} alone")
        if cat == "SELECTED":
            margin = round(d - THRESHOLDS["select_at"], 1)
            out.append(f"Stays Selected unless the decision score falls {margin} pts, or an integrity MEDIUM/HIGH "
                       "or evidence conflict appears (R4/R1/R5)")
        if any(g["rule"] == "R7" for g in res.get("guards", [])):
            out.append("Without the behaviour context the outcome would be "
                       f"{CATEGORIES[res['guards'][0]['without_behaviour']]['label']}; a person decides")
        return out

    def _output(self, unified, integrity, behaviour, factors, overall, res, conf, guards):
        res["guards"] = guards
        cat = res["category"]
        c = unified["candidate"]
        hf = unified["hiring_fit"]
        auto = self._automation(cat, conf["band"], res["decisive"])
        strengths, concerns = self._strengths_concerns(unified)
        concerns += [f"{f['factor']}: {f['level']} (-{f['penalty']} pts)" for f in factors if f["penalty"] > 0]
        dr = RULE_BY_ID[res["decisive"]]
        summary = (f"{CATEGORIES[cat]['label']} ({conf['band']} confidence {conf['score']}): hiring fit "
                   f"{hf['score']} - risk {res['penalty']} = decision score {res['d']}; decided by {dr['id']} "
                   f"{dr['name']}")
        if res["decisive"] == "R6":
            ref = THRESHOLDS["select_at"] if cat == "SELECTED" else THRESHOLDS["reject_below"]
            summary += f" ({res['d'] - ref:+.1f} vs the {'select' if cat == 'SELECTED' else 'reject'} bar)"
        days = max(1, round(auto.get("sla_hours", 48) / 24))
        did = "DEC-" + _sha("|".join([unified["score_id"], MODEL_VERSION, cat, str(res["d"]),
                                      json.dumps([f["penalty"] for f in factors])]), 10).upper()
        obj = {
            "schema": SCHEMA_ID, "decision_id": did, "model_version": MODEL_VERSION, "as_of": AS_OF,
            "candidate": {"candidate_id": c["candidate_id"], "requisition": c["requisition"], "title": c["title"],
                          "role": c["role"], "experience_band": c["experience_band"]},
            "decision": {"category": cat, "label": CATEGORIES[cat]["label"], "decisive_rule": res["decisive"],
                         "automation": auto, "status": "awaiting human confirmation",
                         "decided_by": f"Decision AI {MODEL_VERSION} (recommendation)",
                         "final_owner": "hiring panel (recruiter + hiring manager)"},
            "scores": {"hiring_fit": hf["score"], "hiring_fit_interval90": hf["interval90"],
                       "hiring_fit_band": hf["band"], "risk_penalty": res["penalty"], "decision_score": res["d"],
                       "decision_sd": round(res["sd"], 2), "thresholds": THRESHOLDS,
                       "arithmetic": f"{hf['score']} - {res['penalty']} = {res['d']}"},
            "confidence": conf,
            "risk": {"overall": overall, "penalty_cap": RISK_CAP, "factors": factors},
            "rules_fired": [{"rule": r, "name": RULE_BY_ID[r]["name"], "kind": RULE_BY_ID[r]["kind"],
                             "decisive": r == res["decisive"]} for r in res["fired"]],
            "guards": guards,
            "explanation": {"summary": summary,
                            "reason_codes": [{"code": k, "text": REASON_CODES[k]} for k in res["codes"]],
                            "strengths": strengths, "concerns": concerns,
                            "counterfactuals": self._counterfactuals(unified, factors, res),
                            "gates_from_day51": [f"{g['gate']}: {g['effect']}" for g in unified["gates"]],
                            "not_used": NOT_USED},
            "next_actions": self._next_actions(cat, res, auto) + self._support(cat, factors),
            "candidate_message": {"send_after": "human confirmation",
                                  "text": CANDIDATE_MESSAGE[cat].format(when=f"{days} business day" + ("s" if days > 1 else ""))},
            "review": None,
            "audit": {"unified_score_id": unified["score_id"], "unified_model": unified["model_version"],
                      "risk_sources": {f["factor"]: f["source"] for f in factors},
                      "policy_sha": _sha(json.dumps({"t": THRESHOLDS, "r": [r["id"] for r in RULES],
                                                     "i": INTEGRITY_PENALTY, "b": BEHAVIOUR_CAP,
                                                     "c": CONFLICT_PENALTY, "cap": RISK_CAP})),
                      "engine_version": VERSION},
        }
        return obj

    @staticmethod
    def _support(cat, factors):
        b = next(f for f in factors if f["factor"] == "behaviour")
        if cat != "HOLD_REVIEW" or b.get("pattern") not in ("fading", "intermittent"):
            return []
        return [f"Context for the reviewer (not scored): attention {b['pattern']} - check the setup with the "
                "candidate or offer a short re-sit if more evidence is needed"]

    @staticmethod
    def _next_actions(cat, res, auto):
        if cat == "SELECTED":
            return ["Recruiter approves the offer stage", "Hiring manager prepares the offer and references"]
        if cat == "REJECTED":
            return ["Recruiter confirms the outcome (adverse-action check)",
                    "Send the neutral message; offer stage-level feedback on request"]
        acts = {"R1": ["Integrity reviewer opens the Day 49 evidence and checklist",
                       "Candidate may give an explanation (Day 49 candidate rights)"],
                "R2": ["Recruiter schedules the pending rounds", "Re-run the decision when they are scored"],
                "R4": ["Integrity reviewer checks the flagged moments before an offer"],
                "R5": ["Hiring panel compares the claimed and demonstrated rounds"],
                "R6": ["Hiring manager reviews the borderline card", "Optional: a short follow-up round"],
                "R7": ["Hiring manager decides without the behaviour context"],
                "R8": ["Hiring manager reviews the low-confidence card"]}
        return acts.get(res["decisive"], ["Hiring manager reviews"]) + [f"SLA {auto.get('sla_hours', 48)} h"]

    # -- calculator path -------------------------------------------------------------------------
    def decide_scores(self, role, band, scores, integrity_level=None, behaviour=None, machine_items=None):
        calc = self.d51.HiringFitCalculator()
        unified = calc.calculate(role, band, scores)
        integ = None
        if integrity_level or machine_items:
            integ = {"level": integrity_level or "CLEAR", "risk": None, "confidence": "high",
                     "report_id": "input", "evidence": machine_items or [], "flags": [], "benign": []}
            if machine_items and INTEGRITY_LEVELS.index(integ["level"]) < 2:
                integ["level"] = "MEDIUM"
        beh = None
        if behaviour:
            idx, pat = behaviour
            beh = {"index": idx, "band": None, "confidence": "high", "pattern": pat, "report_id": "input",
                   "headline": f"index {idx}, pattern {pat}", "insights": []}
        return self.decide(unified, integ, beh)


def apply_review(decision, reviewer, outcome, reason=None):
    """Records the human decision. The AI recommendation is kept; an override needs a written reason."""
    if outcome not in CATEGORIES:
        raise ValueError(f"unknown outcome {outcome}")
    override = outcome != decision["decision"]["category"]
    if override and not (reason and reason.strip()):
        raise ValueError("an override needs a reason")
    out = copy.deepcopy(decision)
    out["review"] = {"reviewer": reviewer, "outcome": outcome, "override": override, "reason": reason,
                     "ai_recommendation": decision["decision"]["category"]}
    out["decision"]["status"] = "final"
    return out


# ---------------------------------------------------------------------------
# 5) Output format: schema and text card
# ---------------------------------------------------------------------------
DECISION_SCHEMA = {
    "type": "object",
    "required": ["schema", "decision_id", "model_version", "candidate", "decision", "scores", "confidence", "risk",
                 "rules_fired", "explanation", "next_actions", "candidate_message", "audit"],
    "properties": {
        "schema": {"type": "string", "enum": [SCHEMA_ID]},
        "decision": {"type": "object", "required": ["category", "label", "decisive_rule", "automation", "status"],
                     "properties": {"category": {"type": "string", "enum": list(CATEGORIES)},
                                    "status": {"type": "string", "enum": ["awaiting human confirmation", "final"]}}},
        "scores": {"type": "object", "required": ["hiring_fit", "risk_penalty", "decision_score", "thresholds"],
                   "properties": {"risk_penalty": {"type": "number", "minimum": 0, "maximum": RISK_CAP}}},
        "confidence": {"type": "object", "required": ["score", "band", "components"],
                       "properties": {"score": {"type": "number", "minimum": 0, "maximum": 100},
                                      "band": {"type": "string", "enum": ["high", "medium", "low"]}}},
        "risk": {"type": "object", "required": ["overall", "factors"],
                 "properties": {"factors": {"type": "array", "items": {"type": "object",
                                                                      "required": ["factor", "status", "penalty"]}}}},
        "rules_fired": {"type": "array", "items": {"type": "object", "required": ["rule", "decisive"]}},
        "explanation": {"type": "object", "required": ["summary", "reason_codes", "counterfactuals", "not_used"]},
    }}


def render_card(o):
    W = 96
    c, d, s, k = o["candidate"], o["decision"], o["scores"], o["confidence"]
    out = ["=" * W, f"ZECPATH CANDIDATE DECISION  {o['decision_id']}".ljust(W - 10) + MODEL_VERSION.rjust(10), "=" * W,
           f"{c['candidate_id']} | {c['title']} ({c['requisition']}) | {c['role']} | {c['experience_band']} band",
           f"DECISION: {d['label'].upper()}  | confidence {k['score']} ({k['band']}) | rule {d['decisive_rule']} | "
           f"{d['automation']['level']}",
           f"Score: hiring fit {s['hiring_fit']} [{s['hiring_fit_interval90'][0]}-{s['hiring_fit_interval90'][1]}]"
           f" - risk {s['risk_penalty']} = {s['decision_score']}  (select >= 70, reject < 60)", "-" * W,
           f"{'Risk factor':<20}{'Status':<14}{'Level':<22}{'Penalty':>8}  Source", "-" * W]
    for f in o["risk"]["factors"]:
        out.append(f"{f['factor']:<20}{f['status']:<14}{str(f['level'])[:21]:<22}{f['penalty']:>8.1f}  "
                   f"{str(f['source'])[:28]}")
    def wrap(text, lead="", indent=12):
        return textwrap.wrap(text, W, initial_indent=lead, subsequent_indent=" " * indent)

    out += ["-" * W] + wrap("Rules: " + ", ".join(f"{r['rule']}{'*' if r['decisive'] else ''} {r['name']}"
                                                   for r in o["rules_fired"]), indent=7)
    out += wrap(o["explanation"]["summary"], "Why: ", 5)
    for t in ("strengths", "concerns", "counterfactuals"):
        for x in o["explanation"][t]:
            out += wrap(x, f"  {t[:-1] if t != 'counterfactuals' else 'what-if':<9} ")
    out += wrap("; ".join(o["next_actions"]), "Next: ", 6)
    out += wrap(o["candidate_message"]["text"], "Candidate: ", 11) + ["=" * W]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 6) Population check (simulated) - policies, confidence calibration, fairness
# ---------------------------------------------------------------------------
MALPRACTICE_SHARE = 0.15
CHEAT_LIFT = {"technical": 0.6, "machine_test": 15.0}   # what undetected help adds to the observed scores


def _tag_sampler(day49):
    rows = day49["validation"]["summary"]["by_profile"]
    return {p: [(t, n) for t, n in v["tag_counts"].items() if n] for p, v in rows.items()}


def simulate(src, n=1500, seed=52):
    d51 = src.d51
    rng = random.Random(seed)
    pop = d51.simulate_population(n=n, seed=seed)
    tags = _tag_sampler(src.data["day49"])
    frames = {k: v["frames_profile"] for k, v in src.data["day49"]["profiles"].items()}
    beh = src.data["day48"]["profile_reports"]
    honest = [p for p in tags if p.startswith("H")]
    mal = [p for p in tags if p.startswith("M")]
    for p in pop:
        p["malpractice"] = rng.random() < MALPRACTICE_SHARE
        prof = rng.choice(mal if p["malpractice"] else honest)
        opts = tags[prof]
        x, acc = rng.uniform(0, sum(c for _, c in opts)), 0
        for t, c in opts:
            acc += c
            if x <= acc:
                p["tag"] = t
                break
        b = beh[frames[prof]]
        p["integrity_profile"], p["behaviour_profile"] = prof, frames[prof]
        p["behaviour"] = (b["summary"]["index"], b["pattern"]["pattern"], b["summary"]["confidence"])
        z = p["z"]
        p["truth_scores"] = {"ats": 58 + 10 * z + d51.ATS_BAND_BIAS[p["band"]], "screening": 72 + 8 * z,
                             "hr": 68 + 8 * z, "technical": 0.55 * z, "machine_test": 68 + 13 * z}
        if p["malpractice"]:
            p["technical"] = round(p["technical"] + CHEAT_LIFT["technical"], 2)
            p["machine_test"] = round(min(100.0, p["machine_test"] + CHEAT_LIFT["machine_test"]), 1)
    return pop


def _day51_category(advice):
    if advice.startswith("Proceed"):
        return "SELECTED"
    if advice.startswith("Do not"):
        return "REJECTED"
    return "HOLD_REVIEW"


def evaluate_policies(src, pop, cache=None):
    d51 = src.d51
    calc = d51.HiringFitCalculator()
    eng = DecisionEngine(d51)
    eng_pen = DecisionEngine(d51, behaviour_mode="penalty")
    rows = []
    for p in pop:
        scores = {r: p[r] for r in d51.ROUND_IDS}
        truth = calc.calculate(p["role"], p["band"], {k: round(v, 2) for k, v in p["truth_scores"].items()})
        tf = truth["hiring_fit"]["score"]
        u = calc.calculate(p["role"], p["band"], scores)
        fit = u["hiring_fit"]["score"]
        a = "SELECTED" if fit >= 70 else "HOLD_REVIEW" if fit >= 60 else "REJECTED"
        u_g1 = calc.calculate(p["role"], p["band"], scores,
                              integrity={"technical": ["Day 49 HIGH"]} if p["tag"] == "HIGH" else None)
        b = _day51_category(u_g1["decision"]["ai_recommendation"])
        idx, pat, bc = p["behaviour"]
        integ = {"level": p["tag"], "risk": None, "confidence": "high", "report_id": p["integrity_profile"],
                 "evidence": [], "flags": [], "benign": []}
        bh = {"index": idx, "band": None, "confidence": bc, "pattern": pat, "report_id": p["behaviour_profile"],
              "headline": "", "insights": []}
        o = eng.decide(u, integ, bh)
        od = eng_pen.decide(u, integ, bh)
        if cache is not None:
            cache.append((u, integ, bh))
        rows.append({"id": p["id"], "band": p["band"], "role": p["role"], "mal": p["malpractice"], "tag": p["tag"],
                     "true_fit": tf, "fit": fit, "A": a, "B": b, "C": o["decision"]["category"],
                     "conf": o["confidence"]["score"], "conf_band": o["confidence"]["band"],
                     "rule": o["decision"]["decisive_rule"], "beh_profile": p["behaviour_profile"],
                     "D": od["decision"]["category"], "rule_D": od["decision"]["decisive_rule"],
                     "beh_pen": next(f["penalty_if_scored"] for f in o["risk"]["factors"] if f["factor"] == "behaviour")})
    return rows


def threshold_sweep(src, rows, cache, rejects=(50.0, 55.0, 60.0, 65.0, 68.0)):
    """Width of the Hold band vs workload and accuracy (select bar fixed at 70)."""
    eng = DecisionEngine(src.d51)
    keep = THRESHOLDS["reject_below"]
    out = []
    try:
        for rb in rejects:
            THRESHOLDS["reject_below"] = rb
            cats = [eng.decide(u, i, b)["decision"]["category"] for u, i, b in cache]
            auto = [(r, c) for r, c in zip(rows, cats) if c != "HOLD_REVIEW"]
            out.append({"reject_below": rb, "select_at": THRESHOLDS["select_at"],
                        "hold_rate": round(sum(c == "HOLD_REVIEW" for c in cats) / len(cats), 3),
                        "rejected_precision": round(sum(_correct(r, c) for r, c in auto if c == "REJECTED") /
                                                    max(1, sum(c == "REJECTED" for _, c in auto)), 3),
                        "automated_accuracy": round(sum(_correct(r, c) for r, c in auto) / max(1, len(auto)), 3)})
    finally:
        THRESHOLDS["reject_below"] = keep
    return out


def _correct(row, cat):
    """Selected is right if the hidden fit is >= 65 and the candidate is honest; Rejected is right if the
    hidden fit is < 65 (65 = the middle of the Hold band)."""
    if cat == "SELECTED":
        return row["true_fit"] >= 65 and not row["mal"]
    if cat == "REJECTED":
        return row["true_fit"] < 65
    return None


def policy_metrics(rows):
    out = {}
    names = {"A": "score only (fit bands)", "B": "Day 51 gates + bands", "C": "Day 52 hybrid (FRA-1.0)",
             "D": "ablation: hybrid with behaviour scored (cap 3, R7)"}
    for key, name in names.items():
        sel = [r for r in rows if r[key] == "SELECTED"]
        rej = [r for r in rows if r[key] == "REJECTED"]
        hold = [r for r in rows if r[key] == "HOLD_REVIEW"]
        auto = sel + rej
        mal = [r for r in rows if r["mal"]]
        good = [r for r in rows if r["true_fit"] >= 70 and not r["mal"]]
        out[key] = {"policy": name, "selected": len(sel), "hold": len(hold), "rejected": len(rej),
                    "hold_rate": round(len(hold) / len(rows), 3),
                    "selected_precision": round(sum(_correct(r, "SELECTED") for r in sel) / max(1, len(sel)), 3),
                    "rejected_precision": round(sum(_correct(r, "REJECTED") for r in rej) / max(1, len(rej)), 3),
                    "automated_accuracy": round(sum(_correct(r, r[key]) for r in auto) / max(1, len(auto)), 3),
                    "malpractice_selected_pct": round(100 * sum(r[key] == "SELECTED" for r in mal) / max(1, len(mal)), 1),
                    "good_honest_rejected_pct": round(100 * sum(r[key] == "REJECTED" for r in good) / max(1, len(good)), 1)}
    return out


def tag_evidence(day49):
    """Day 49 validation tags by honest / malpractice: why LOW carries no penalty and MEDIUM/HIGH do."""
    out = {t: {"honest": 0, "malpractice": 0} for t in INTEGRITY_LEVELS}
    for p, v in day49["validation"]["summary"]["by_profile"].items():
        for t, n in v["tag_counts"].items():
            out[t]["malpractice" if p.startswith("M") else "honest"] += n
    return out


def calibration(rows):
    out = {}
    for band in ("high", "medium", "low"):
        auto = [r for r in rows if r["conf_band"] == band and r["C"] in ("SELECTED", "REJECTED")]
        out[band] = {"n": len(auto), "accuracy": round(sum(_correct(r, r["C"]) for r in auto) / len(auto), 3)
                     if auto else None}
    # the score before guards: what accuracy would the low-confidence outcomes have had?
    low = [r for r in rows if r["rule"] == "R8"]
    out["held_by_R8"] = len(low)
    return out


def fairness(rows):
    res = {"selection_rate_by_band": {}, "selection_rate_by_band_at_good_fit": {}}
    for b in ("junior", "mid", "senior"):
        g = [r for r in rows if r["band"] == b]
        gg = [r for r in g if r["true_fit"] >= 70 and not r["mal"]]
        res["selection_rate_by_band"][b] = round(sum(r["C"] == "SELECTED" for r in g) / len(g), 3)
        res["selection_rate_by_band_at_good_fit"][b] = round(sum(r["C"] == "SELECTED" for r in gg) / max(1, len(gg)), 3)
    v = res["selection_rate_by_band_at_good_fit"].values()
    res["adverse_impact_ratio_at_good_fit"] = round(min(v) / max(v), 3)
    honest_good = [r for r in rows if r["true_fit"] >= 70 and not r["mal"]]
    low_eng = [r for r in honest_good if r["beh_pen"] > 0]
    high_eng = [r for r in honest_good if r["beh_pen"] == 0]
    grp = {}
    for key in ("C", "D"):
        sr = lambda g: round(sum(r[key] == "SELECTED" for r in g) / max(1, len(g)), 3)
        grp[key] = {"engaged (penalty 0)": {"n": len(high_eng), "selected": sr(high_eng)},
                    "less engaged (penalty > 0)": {"n": len(low_eng), "selected": sr(low_eng)},
                    "selection_ratio": round(sr(low_eng) / max(1e-9, sr(high_eng)), 3)}
    res["behaviour_groups_good_honest"] = grp
    res["held_by_R7_in_ablation"] = sum(r["rule_D"] == "R7" for r in rows)
    res["decided_by_behaviour_in_FRA"] = sum(r["rule"] == "R7" for r in rows)
    return res


def rule_counts(rows):
    out = {}
    for r in rows:
        out.setdefault(r["rule"], {"n": 0, "SELECTED": 0, "HOLD_REVIEW": 0, "REJECTED": 0})
        out[r["rule"]]["n"] += 1
        out[r["rule"]][r["C"]] += 1
    return dict(sorted(out.items()))


def confidence_curve(rows, step=5):
    """Accuracy of the hybrid's automated outcomes by confidence bucket (for the calibration figure)."""
    out = []
    for lo in range(40, 100, step):
        g = [r for r in rows if lo <= r["conf"] < lo + step and r["C"] in ("SELECTED", "REJECTED")]
        if g:
            out.append({"from": lo, "n": len(g), "accuracy": round(sum(_correct(r, r["C"]) for r in g) / len(g), 3)})
    return out


# ---------------------------------------------------------------------------
# 7) Demo decisions, comparison with Day 51, self-test, build
# ---------------------------------------------------------------------------
def demo_decisions(src):
    eng = DecisionEngine(src.d51)
    out = []
    for cid, u in src.unified.items():
        machine = [i for r in u["rounds"] if r["status"] == "completed" for i in r.get("integrity", [])]
        integ = RiskAssessor.integrity_input(src.integrity.get(cid), machine)
        beh = RiskAssessor.behaviour_input(src.behaviour.get(cid))
        out.append(eng.decide(u, integ, beh))
    return out


def compare_day51(src, decisions):
    rows = []
    for o in decisions:
        cid = o["candidate"]["candidate_id"]
        u = src.unified[cid]
        b = _day51_category(u["decision"]["ai_recommendation"])
        rows.append({"candidate": cid, "day51_advice": u["decision"]["ai_recommendation"], "day51_category": b,
                     "day52_category": o["decision"]["category"], "changed": b != o["decision"]["category"],
                     "why": o["explanation"]["summary"]})
    return rows


def selftest(src=None):
    rows = []

    def t(name, ok, detail=""):
        rows.append({"test": name, "passed": bool(ok), "detail": str(detail)})

    src = src or Sources(run_upstream=False)
    eng = DecisionEngine(src.d51)
    base = {"ats": 75, "screening": 80, "hr": 74, "technical": 0.4, "machine_test": 82}
    t("thresholds ordered: reject bar below select bar", THRESHOLDS["reject_below"] < THRESHOLDS["select_at"])
    t("three categories with labels and a human step",
      set(CATEGORIES) == {"SELECTED", "HOLD_REVIEW", "REJECTED"} and all("human_step" in v for v in CATEGORIES.values()))
    t("rule ids unique and every reason code documented", len({r["id"] for r in RULES}) == len(RULES))
    o = eng.decide_scores("java_backend", "mid", base)
    t("strong clean candidate -> Selected, high confidence", o["decision"]["category"] == "SELECTED" and
      o["confidence"]["band"] == "high", (o["decision"]["category"], o["confidence"]["score"]))
    o = eng.decide_scores("java_backend", "mid", base, integrity_level="HIGH")
    t("integrity HIGH on a strong candidate -> Hold (R1), not Selected", o["decision"]["category"] == "HOLD_REVIEW"
      and o["decision"]["decisive_rule"] == "R1")
    o = eng.decide_scores("java_backend", "mid", {"ats": 40, "screening": 50, "hr": 45, "technical": -1.5,
                                                  "machine_test": 30}, integrity_level="HIGH")
    t("integrity HIGH on a weak candidate -> Hold, never an automatic Rejected", o["decision"]["category"] == "HOLD_REVIEW")
    o = eng.decide_scores("java_backend", "mid", base, integrity_level="MEDIUM")
    t("integrity MEDIUM caps Selected at Hold (R4)", o["decision"]["decisive_rule"] == "R4")
    o = eng.decide_scores("java_backend", "mid", dict(base, technical=-1.6))
    t("must-pass round below bar -> Rejected (R3)", o["decision"]["category"] == "REJECTED" and
      o["decision"]["decisive_rule"] == "R3", o["decision"]["decisive_rule"])
    o = eng.decide_scores("java_backend", "mid", {"ats": 85, "screening": 85})
    t("paper rounds only -> Hold (R2)", o["decision"]["decisive_rule"] == "R2")
    # behaviour guard: just above the bar, behaviour would push it into Hold
    near = None
    for hr in range(60, 90):
        x = eng.decide_scores("frontend_react", "mid", dict(base, hr=hr, ats=60, technical=0.0, machine_test=70))
        if 70.5 <= x["scores"]["hiring_fit"] < 72.5:
            near = dict(base, hr=hr, ats=60, technical=0.0, machine_test=70)
            break
    if near:
        o = eng.decide_scores("frontend_react", "mid", near, behaviour=(60.0, "fading"))
        o0 = eng.decide_scores("frontend_react", "mid", near)
        t("context mode: behaviour never moves the decision score or outcome",
          o["scores"]["decision_score"] == o0["scores"]["decision_score"] and
          o["decision"]["category"] == o0["decision"]["category"],
          (o["scores"]["decision_score"], o0["scores"]["decision_score"], o["decision"]["category"],
           o0["decision"]["category"]))
        o = DecisionEngine(src.d51, "penalty").decide_scores("frontend_react", "mid", near, behaviour=(60.0, "fading"))
        t("behaviour alone never decides (R7 -> Hold)", o["decision"]["decisive_rule"] == "R7" and
          o["guards"][0]["without_behaviour"] == "SELECTED", o["decision"]["decisive_rule"])
    else:
        t("behaviour alone never decides (R7 -> Hold)", False, "no near-bar case found")
    t("behaviour penalty capped at 3", behaviour_penalty(10.0, "fading", "high")[0] == BEHAVIOUR_CAP)
    t("behaviour abstain -> no penalty", behaviour_penalty(None, "insufficient signal", "none")[0] == 0.0)
    o = eng.decide_scores("data_analyst", "mid", base, integrity_level="HIGH", behaviour=(40.0, "fading"),
                          machine_items=["paste"])
    t("risk penalty never above the cap", o["scores"]["risk_penalty"] <= RISK_CAP, o["scores"]["risk_penalty"])
    # monotonic: raising every round never lowers the category
    prev, mono = -1, True
    for nrs in range(30, 100, 2):
        sc = {r: src.d51.denormalize(r, nrs) for r in src.d51.ROUND_IDS}
        cat = eng.decide_scores("mern_fullstack", "mid", sc)["decision"]["category"]
        mono &= CATEGORIES[cat]["order"] >= prev
        prev = CATEGORIES[cat]["order"]
    t("monotonic: better rounds never give a worse outcome", mono)
    o1 = eng.decide_scores("devops_engineer", "senior", base)
    o2 = eng.decide_scores("devops_engineer", "senior", base)
    t("deterministic decision id", o1["decision_id"] == o2["decision_id"])
    t("decision object passes the schema", not src.d51.check_schema(o1, DECISION_SCHEMA),
      src.d51.check_schema(o1, DECISION_SCHEMA))
    t("confidence components multiply to the score",
      abs(100 * o1["confidence"]["components"]["outcome_probability"] * o1["confidence"]["components"]
          ["evidence_quality"] * o1["confidence"]["components"]["risk_data_completeness"] - o1["confidence"]["score"]) < 0.2)
    msgs = " ".join(CANDIDATE_MESSAGE.values()).lower()
    t("candidate messages carry no scores or risk words", not any(w in msgs for w in
                                                                    ("integrity", "risk", "score", "behaviour", "%")))
    t("every outcome needs a human confirmation", all(
        eng.decide_scores("java_backend", "mid", b)["decision"]["automation"]["requires_human_confirmation"]
        for b in (base, dict(base, technical=-1.6), {"ats": 85, "screening": 85})))
    rv = apply_review(o1, "hiring manager", "SELECTED")
    t("review recorded next to the AI recommendation", rv["review"]["override"] is False and
      rv["decision"]["status"] == "final" and o1["review"] is None)
    try:
        apply_review(o1, "hiring manager", "REJECTED")
        t("override without a reason is refused", False)
    except ValueError:
        t("override without a reason is refused", True)
    wide = eng.decide_scores("java_backend", "mid", {"ats": 70, "screening": 70, "hr": 70, "technical": -0.2,
                                                     "machine_test": 66})
    t("near-bar Selected/Rejected never automated with low confidence",
      not (wide["decision"]["category"] in ("SELECTED", "REJECTED") and wide["confidence"]["score"] < LOW_CONFIDENCE),
      (wide["decision"]["category"], wide["confidence"]["score"]))
    t("explanation has a summary, reason codes and counterfactuals",
      o1["explanation"]["summary"] and o1["explanation"]["reason_codes"] and o1["explanation"]["counterfactuals"])
    return rows


def build(path):
    src = Sources()
    decisions = demo_decisions(src)
    pop = simulate(src)
    cache = []
    rows = evaluate_policies(src, pop, cache)
    sweep = threshold_sweep(src, rows, cache)
    eng = DecisionEngine(src.d51)
    examples = []
    for role, band, sc, il, bh in [
            ("frontend_react", "junior", {"ats": 60, "screening": 75, "hr": 72, "technical": 0.3, "machine_test": 85},
             "MEDIUM", (78.0, "fading")),
            ("java_backend", "senior", {"ats": 82, "screening": 80, "hr": 72}, None, None),
            ("devops_engineer", "mid", {"ats": 70, "screening": 74, "hr": 68, "technical": 0.0, "machine_test": 68},
             "CLEAR", (95.0, "steady"))]:
        o = eng.decide_scores(role, band, sc, il, bh)
        examples.append({"role": role, "band": band, "inputs": sc, "integrity": il, "behaviour": bh,
                         "category": o["decision"]["category"], "rule": o["decision"]["decisive_rule"],
                         "confidence": o["confidence"]["score"], "summary": o["explanation"]["summary"]})
    tests = selftest(src)
    errs = {o["candidate"]["candidate_id"]: src.d51.check_schema(o, DECISION_SCHEMA) for o in decisions}
    doc = {
        "schema": "zecpath/final-recommendation/1.0", "version": VERSION, "model_version": MODEL_VERSION,
        "as_of": AS_OF, "sources": src.fingerprint(),
        "recommendation_logic": {
            "categories": CATEGORIES, "thresholds": THRESHOLDS, "rules": RULES, "reason_codes": REASON_CODES,
            "risk_factors": {"integrity_penalty": INTEGRITY_PENALTY, "behaviour_cap": BEHAVIOUR_CAP,
                             "behaviour_rule": "index >= 85 -> 0, 70-85 -> 1, < 70 -> 2; fading/intermittent +1; "
                                               "abstain or low confidence -> 0",
                             "evidence_conflict_penalty": CONFLICT_PENALTY, "risk_cap": RISK_CAP},
            "confidence_model": {"formula": "100 x outcome_probability x evidence_quality x risk_data_completeness",
                                 "bands": CONF_BANDS, "low_confidence_guard": LOW_CONFIDENCE,
                                 "source_confidence": SOURCE_CONF, "round_confidence": ROUND_CONF,
                                 "missing_risk_data": MISSING_RISK_DATA},
            "hold_owners": {k: {"owner": v[0], "sla_hours": v[1]} for k, v in HOLD_OWNER.items()},
            "candidate_messages": CANDIDATE_MESSAGE, "not_used": NOT_USED},
        "decision_schema": DECISION_SCHEMA,
        "decisions": decisions,
        "comparison_with_day51": compare_day51(src, decisions),
        "calculator_examples": examples,
        "validation": {"simulated": True, "n": len(rows), "malpractice_share": MALPRACTICE_SHARE,
                       "cheat_lift": CHEAT_LIFT, "policies": policy_metrics(rows), "calibration": calibration(rows),
                       "confidence_curve": confidence_curve(rows), "fairness": fairness(rows),
                       "threshold_sweep": sweep,
                       "rule_counts": rule_counts(rows), "integrity_tag_evidence": tag_evidence(src.data["day49"]),
                       "schema_errors": errs},
        "selftest": tests,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 52 final recommendation AI")
    ap.add_argument("--candidate")
    ap.add_argument("--decide", nargs="+", metavar="ARG", help="role band round=score ...")
    ap.add_argument("--integrity", choices=INTEGRITY_LEVELS)
    ap.add_argument("--behaviour", help="index[:pattern], e.g. 78:fading")
    ap.add_argument("--policy", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scoring_data", "day_52")
    try:
        if a.selftest:
            rows = selftest()
            for r in rows:
                print(("PASS " if r["passed"] else "FAIL ") + r["test"] + (f"  [{r['detail']}]" if not r["passed"] else ""))
            print(f"{sum(r['passed'] for r in rows)}/{len(rows)} passed")
            return 0 if all(r["passed"] for r in rows) else 1
        if a.policy:
            for r in RULES:
                print(f"{r['id']}  {r['kind']:<9}{r['name']:<40}{r['outcome']}\n      when {r['when']}")
            print(f"thresholds {THRESHOLDS}; integrity penalty {INTEGRITY_PENALTY}; behaviour cap {BEHAVIOUR_CAP}")
            return 0
        if a.decide:
            role, band, *kv = a.decide
            scores = {k: float(v) for k, v in (x.split("=") for x in kv)}
            beh = None
            if a.behaviour:
                idx, _, pat = a.behaviour.partition(":")
                beh = (float(idx), pat or "steady")
            src = Sources(run_upstream=False)
            o = DecisionEngine(src.d51).decide_scores(role, band, scores, a.integrity, beh)
            o["candidate"]["title"] = role
            print(render_card(o))
            return 0
        if a.candidate:
            src = Sources()
            dec = {o["candidate"]["candidate_id"]: o for o in demo_decisions(src)}
            if a.candidate not in dec:
                print(f"unknown candidate {a.candidate}; known: {', '.join(dec)}")
                return 1
            print(render_card(dec[a.candidate]))
            return 0
        doc = build(os.path.join(out_dir, OUT_FILE))
        if a.validate:
            v = doc["validation"]
            print(json.dumps(v["policies"], indent=1))
            print(json.dumps(v["calibration"]))
            print(json.dumps(v["fairness"], indent=1))
            bad = {k: e for k, e in v["schema_errors"].items() if e}
            print("schema errors:", bad or "none")
            return 1 if bad else 0
        for o in doc["decisions"]:
            s, k = o["scores"], o["confidence"]
            print(f"{o['candidate']['candidate_id']}  {o['candidate']['role']:<17}fit {s['hiring_fit']:>5} - risk "
                  f"{s['risk_penalty']:>4} = {s['decision_score']:>5}  {o['decision']['label']:<14}"
                  f"{o['decision']['decisive_rule']}  conf {k['score']:>5} ({k['band']})")
        st = doc["selftest"]
        print(f"self-test {sum(r['passed'] for r in st)}/{len(st)}; wrote {OUT_FILE}")
        return 0 if all(r["passed"] for r in st) else 1
    except SetupError as exc:
        print(f"setup error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
