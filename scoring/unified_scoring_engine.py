"""
Day 41 - Unified Scoring Engine
===============================
Combines the three evaluation rounds built so far (ATS, AI screening call,
AI HR interview) into one hiring intelligence score per candidate and job.
Single file covering the 3  Day 41 deliverables:

  1) Cross-round scoring system     -> round adapters + CrossRoundScorer
       The adapters read each earlier engine's own output, unchanged:
         ATS           Day 20 ATSPipeline record (ScoreCard + Decision) or a
                       Day 13 ScoreResult, plus the Day 21 eligibility tag
         Screening     Day 26 FinalScreeningScore (+ Day 28 report highlights)
         HR interview  Day 39 interview summary (Day 37 HR score + Day 38
                       aptitude) and/or the Day 37 HR score report
       Scale alignment: each round's own reject / pass lines are mapped to
       50 / 70 on one common 0-100 scale, so '70' means 'passes this round's
       bar' in every round. Cross-round weight = role-family base weight x
       level adjustment x evidence reliability, renormalized over the
       completed rounds and held inside guardrails. Output: unified score,
       90% interval, probability of meeting the bar, agreement between rounds,
       a non-compensation floor and six cross-round gates.
  2) Hiring fit calculator          -> HiringFitCalculator
       Signals from all rounds -> 7 hiring dimensions -> attainment of the
       role's target on each (0% at the role's floor, 100% at its target)
       -> role-weighted hiring-fit percentage with a 90% band, fit band,
       confidence, strengths and gaps.
  3) Unified candidate score object -> UnifiedCandidateScore
       One versioned, JSON-ready object per candidate and job: a preview (the
       basic score a recruiter sees before unlocking, PRD Phases 23 / 73),
       every round with its weight lineage and contribution, hiring fit,
       gates, flags, a decision with reasons, a narrative, and fingerprints of
       the inputs and of the configuration that produced it.

Decision support only: the object recommends, a person decides.

The demo cohort is synthetic. Its round payloads are written in the native
formats of Days 13/20/26/28/37/39 and pass through the same adapters as real
outputs; the contract tests also run the adapters on the real Day 13 / Day 20
modules and the Day 26 / 28 / 37 / 39 JSON files when they are found.

Pure standard library. Python 3.10+.

Usage
-----
  python unified_scoring_engine.py                        # demo cohort -> unified_score_reports.json
  python unified_scoring_engine.py --candidate CAND-4102  # full breakdown of one candidate
  python unified_scoring_engine.py --role-matrix          # every candidate under every role family
  python unified_scoring_engine.py --selftest             # property checks + contract tests
  python unified_scoring_engine.py --json out.json        # choose the output file
  python unified_scoring_engine.py --upstream "path/to/zecpath-ai-hiring-platform"   # where Days 13-39 live

Exit codes: 0 success, 1 a self-test failed, 2 setup error.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from datetime import date
from itertools import pairwise
from typing import Any

VERSION = "1.0.0"
OBJECT_SCHEMA_ID = "zecpath/unified-candidate-score/1.0"
REPORT_SCHEMA_ID = "zecpath/unified-score-reports/1.0"
Z90 = 1.6448536269514722          # two-sided 90% interval of a normal error

# ---------------------------------------------------------------------------
# 1) Configuration (every tunable lives here; each object stamps its fingerprint)
# ---------------------------------------------------------------------------
COMMON_LINES = {"reject": 50.0, "pass": 70.0}     # where every round's own lines land

ROUNDS = {
    "ats": {
        "label": "ATS resume score", "short": "ATS", "stage": 1,
        "engine": "Day 13-20 ATS engine (ScoreCard + Decision)",
        "native_lines": {"reject": 58.0, "pass": 67.0},
        "lines_source": "Day 20 tuned thresholds: reject below 58, shortlist at 67",
        "min_margin_90": 8.0,
        "margin_source": "Days 17-20 measured decisions only (accuracy 0.78); floor assumed",
        "required": True,
    },
    "screening": {
        "label": "AI screening call score", "short": "Screening", "stage": 2,
        "engine": "Day 26 screening scoring engine (+ Day 28 highlights)",
        "native_lines": {"reject": 45.0, "pass": 58.0},
        "lines_source": "Day 30 optimized config v2.0: reject below 45, shortlist at 58",
        "min_margin_90": 7.0,
        "margin_source": "Day 30: kappa 0.88 against human decisions; floor assumed",
        "required": True,
    },
    "hr_interview": {
        "label": "AI HR interview score", "short": "HR interview", "stage": 3,
        "engine": "Day 39 summary index (Day 37 HR score + Day 38 aptitude) or Day 37 report",
        "native_lines": {"reject": 55.0, "pass": 70.0},
        "lines_source": "Day 37 decision lines: review at 55, advance at 70",
        "min_margin_90": 10.0,
        "margin_source": "Day 40: HR score vs manual rating RMSE 10.8, MAE 8.4 (12 sessions)",
        "required": True,
    },
}

# Role families: cross-round weights, hiring-fit weights and [floor, target] per
# dimension. Children inherit from 'extends' and override what they name.
ROLE_PROFILES = {
    "default": {
        "description": "Balanced profile for any role",
        "round_weights": {"ats": 0.30, "screening": 0.25, "hr_interview": 0.45},
        "fit_weights": {"skills": 0.20, "experience": 0.15, "substance": 0.15, "communication": 0.15,
                        "composure": 0.10, "reasoning": 0.10, "logistics": 0.15},
        "targets": {"skills": [40, 80], "experience": [35, 80], "substance": [40, 75],
                    "communication": [40, 75], "composure": [40, 75], "reasoning": [40, 75],
                    "logistics": [40, 90]},
    },
    "technical": {
        "extends": "default",
        "description": "Engineering / IT: resume skill evidence weighs most until the technical round exists",
        "round_weights": {"ats": 0.40, "screening": 0.20, "hr_interview": 0.40},
        "fit_weights": {"skills": 0.30, "experience": 0.18, "substance": 0.10, "communication": 0.08,
                        "composure": 0.10, "reasoning": 0.14, "logistics": 0.10},
        "targets": {"skills": [45, 85], "communication": [35, 70], "reasoning": [45, 80]},
    },
    "analytical": {
        "extends": "default",
        "description": "Data / business analysis: skills and reasoning",
        "round_weights": {"ats": 0.35, "screening": 0.20, "hr_interview": 0.45},
        "fit_weights": {"skills": 0.25, "experience": 0.15, "substance": 0.12, "communication": 0.12,
                        "composure": 0.08, "reasoning": 0.18, "logistics": 0.10},
        "targets": {"skills": [45, 82], "reasoning": [45, 82], "communication": [40, 72]},
    },
    "customer_facing": {
        "extends": "default",
        "description": "Sales, support, HR: the conversation is the job",
        "round_weights": {"ats": 0.20, "screening": 0.30, "hr_interview": 0.50},
        "fit_weights": {"skills": 0.10, "experience": 0.10, "substance": 0.18, "communication": 0.25,
                        "composure": 0.17, "reasoning": 0.08, "logistics": 0.12},
        "targets": {"skills": [30, 65], "substance": [40, 78], "communication": [50, 85],
                    "composure": [45, 80]},
    },
    "operations": {
        "extends": "default",
        "description": "Operations / back office: experience, availability and shift terms",
        "round_weights": {"ats": 0.30, "screening": 0.30, "hr_interview": 0.40},
        "fit_weights": {"skills": 0.15, "experience": 0.20, "substance": 0.12, "communication": 0.12,
                        "composure": 0.13, "reasoning": 0.08, "logistics": 0.20},
        "targets": {"skills": [35, 70], "experience": [35, 78], "logistics": [50, 95]},
    },
}

# Role-level adjustments, applied on top of the family (multipliers before normalisation).
LEVEL_ADJUSTMENTS = {
    "fresher": {
        "why": "Thin resumes: potential shows in the conversation, not in keyword matches",
        "round_multipliers": {"ats": 0.6, "screening": 1.0, "hr_interview": 1.25},
        "fit_multipliers": {"experience": 0.4, "reasoning": 1.4, "substance": 1.2},
        "target_overrides": {"experience": [15, 45]},
        "target_shifts": {"skills": -5},
    },
    "experienced": {
        "why": "Family profile as defined",
        "round_multipliers": {}, "fit_multipliers": {}, "target_overrides": {}, "target_shifts": {},
    },
    "senior": {
        "why": "Track record carries weight; a short screening call adds little for senior hires",
        "round_multipliers": {"ats": 1.25, "screening": 0.8, "hr_interview": 1.0},
        "fit_multipliers": {"experience": 1.4, "composure": 1.2, "reasoning": 0.8},
        "target_overrides": {"experience": [50, 88]},
        "target_shifts": {"substance": 5, "communication": 5},
    },
}
WEIGHT_GUARDRAILS = {"min": 0.10, "max": 0.55}    # no round is ignored, none dominates
MISSING_ROUND_SD = 15.0          # extra uncertainty for each required round not yet taken (points)

# Hiring dimensions: which round signals feed each one, and their within-dimension weights.
DIMENSIONS = {
    "skills": {"label": "Skills & qualifications", "signals": [
        ("ats", "skill_match", 0.45), ("ats", "semantic_similarity", 0.15),
        ("ats", "education_alignment", 0.10), ("screening", "skills", 0.30)]},
    "experience": {"label": "Experience", "signals": [
        ("ats", "experience_relevance", 0.60), ("screening", "experience", 0.40)]},
    "substance": {"label": "Answer substance", "signals": [
        ("hr_interview", "relevance", 0.75), ("screening", "completeness", 0.25)]},
    "communication": {"label": "Communication", "signals": [
        ("hr_interview", "communication", 0.75), ("screening", "clarity", 0.25)]},
    "composure": {"label": "Composure & consistency", "signals": [
        ("hr_interview", "confidence", 0.35), ("hr_interview", "consistency", 0.40),
        ("screening", "consistency", 0.25)]},
    "reasoning": {"label": "Reasoning & judgment", "signals": [
        ("hr_interview", "logical_reasoning", 0.55), ("hr_interview", "situational_judgment", 0.45)]},
    "logistics": {"label": "Availability & terms",
                  "facts": ["notice_period_days", "salary_expected", "willing_to_relocate"]},
}
LOGISTICS = {
    "weights": {"notice": 0.4, "salary": 0.4, "location": 0.2},
    "notice_at_max": 60.0,        # terms score when notice equals the job maximum (100 at preferred)
    "salary_zero_at": 1.5,        # expected / budget max at which the salary part reaches 0
    "relocation_refused": 20.0,
    "margin_90": 5.0,             # facts are extracted from speech; small margin
}

GATES = [
    {"id": "G1", "name": "Mandatory skills", "action": "reject", "severity": "critical",
     "rule": "every mandatory skill is on the resume (ATS) or confirmed in the screening call",
     "origin": "Day 21 eligibility hard rule"},
    {"id": "G2", "name": "Facts agree across rounds", "action": "review", "severity": "high",
     "rule": "experience years, notice period, relocation and skills agree between resume, call and interview",
     "origin": "new cross-round check (Day 41)"},
    {"id": "G3", "name": "Notice period", "action": "review", "severity": "medium",
     "rule": "notice period <= the job's maximum", "origin": "Day 21 availability rule, Day 28 highlight"},
    {"id": "G4", "name": "Salary within budget", "action": "review", "severity": "medium",
     "rule": "expected salary <= budget maximum x 1.10", "origin": "Day 28 salary highlight (negotiation: PRD Phase 86)"},
    {"id": "G5", "name": "Seniority gap", "action": "review", "severity": "medium",
     "rule": "resume years < max(2 x band maximum, band maximum + 5); never a score penalty",
     "origin": "Day 40 recommendation R2"},
    {"id": "G6", "name": "Upstream risks", "action": "review", "severity": "high",
     "rule": "no high or critical risk carried from an earlier round", "origin": "Day 26 consistency, Day 39 risk flags"},
]
FACT_TOLERANCE = {"experience_years": {"abs": 1.0, "rel": 0.25}, "notice_period_days": {"abs": 15.0, "rel": 0.0}}
BUDGET_TOLERANCE = 1.10
SENIORITY_RULE = {"multiple": 2.0, "margin_years": 5.0}

DECISION = {
    "labels": {"select": "Selected for next round", "review": "Hold / Review",
               "reject": "Rejected", "pending": "Pending"},
    "select_min_p_bar": 0.80,        # P(unified >= common pass line)
    "select_min_fit": 70.0,          # hiring fit %
    "reject_max_upper_90": 50.0,     # the whole 90% range is below the common reject line
    "round_floor": 40.0,             # a round below this blocks 'Selected': no compensation
    "dimension_floor_weight": 0.10,  # a dimension this important at or below its floor blocks it too
    "disagreement_sd": 12.0,         # weighted SD of round scores that counts as disagreement
    "min_reliability": 0.60,
    "next_steps": {
        "select": "Invite to the next round (technical interview, PRD Part 3)",
        "review": "Recruiter reviews the listed items with the candidate before any decision",
        "reject": "Recruiter confirms, then the polite rejection email (PRD Phase 21)",
        "pending": "Complete the missing round; the object is recomputed automatically",
    },
}
UNIFIED_BANDS = [(80.0, "Strong"), (70.0, "Good"), (50.0, "Borderline"), (0.0, "Weak")]
FIT_BANDS = [(85.0, "Excellent"), (70.0, "Good"), (50.0, "Partial"), (0.0, "Poor")]
FIT_CONFIDENCE = [(0.75, "High"), (0.50, "Medium"), (0.0, "Low")]
SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
DECISION_TIER = {"select": 0, "review": 1, "pending": 2, "reject": 3}

GOVERNANCE = {
    "decision_support_only": True,
    "policy": ("Scores use job-relevant evidence only. Seniority, notice period and salary never lower the "
               "unified score; they route the candidate to a person (gates G3-G5). Terms alignment is shown "
               "as its own hiring-fit dimension. Contradictions are questions to ask, not proof of dishonesty."),
    "excluded_attributes": ["accent", "age", "caste", "college", "disability", "dob", "ethnicity", "gender",
                            "institution", "marital_status", "name", "nationality", "photo", "race",
                            "religion", "sex"],
}


# ---------------------------------------------------------------------------
# 2) Small helpers
# ---------------------------------------------------------------------------
def clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def num(x):
    """A real number or None (bools, strings and NaN are not scores)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return None if math.isnan(x) else float(x)


def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def f1(x):
    """One decimal, taken from the 2-decimal value the JSON stores (text and JSON always agree)."""
    return f"{round(x, 2):.1f}"


def f0(x):
    return f"{round(x, 2):.0f}"


def r1(x):
    """Numeric twin of f1() for JSON fields shown with one decimal."""
    return round(round(x, 2), 1)


def fingerprint(obj, n=12):
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:n]


def band_of(value, bands):
    for lo, name in bands:
        if value >= lo:
            return name
    return bands[-1][1]


def rounded(obj, nd=2):
    """Round every float in a nested structure (for output; the maths keeps full precision)."""
    if isinstance(obj, float):
        return round(obj, nd)
    elif isinstance(obj, dict):
        return {k: rounded(v, nd) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [rounded(v, nd) for v in obj]
    else:
        return obj


def median_or_none(values):
    vals = [num(v) for v in values or []]
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def mode_or_none(values):
    vals = [v for v in values or [] if isinstance(v, bool)]
    return max(set(vals), key=vals.count) if vals else None


def config_fingerprint():
    return fingerprint({"common": COMMON_LINES, "rounds": ROUNDS, "profiles": ROLE_PROFILES,
                        "levels": LEVEL_ADJUSTMENTS, "guardrails": WEIGHT_GUARDRAILS,
                        "missing_sd": MISSING_ROUND_SD, "dimensions": DIMENSIONS, "logistics": LOGISTICS,
                        "gates": GATES, "facts": FACT_TOLERANCE, "budget": BUDGET_TOLERANCE,
                        "seniority": SENIORITY_RULE, "decision": DECISION, "bands": [UNIFIED_BANDS, FIT_BANDS]})


# ---------------------------------------------------------------------------
# 3) Scale alignment: a round's native score -> the common scale
# ---------------------------------------------------------------------------
def check_lines(lines):
    if not 0.0 < lines["reject"] < lines["pass"] < 100.0:
        raise ValueError(f"round lines need 0 < reject < pass < 100, got {lines}")
    return lines


def calibrate(raw, lines, common=COMMON_LINES):
    """Map a round's native 0-100 score onto the common scale.

    Piecewise linear through four anchors: 0 -> 0, the round's reject line -> 50,
    its pass line -> 70, 100 -> 100. The map is continuous and strictly increasing,
    so it never re-orders candidates inside a round; it only makes numbers from
    different rounds mean the same thing ('70' = passes this round's own bar).
    """
    knots = ((0.0, 0.0), (lines["reject"], common["reject"]), (lines["pass"], common["pass"]), (100.0, 100.0))
    x = clamp(raw)
    for (x0, y0), (x1, y1) in pairwise(knots):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return 100.0


def decalibrate(value, lines, common=COMMON_LINES):
    """Inverse of calibrate(): the native score that lands on a common-scale value."""
    knots = ((0.0, 0.0), (common["reject"], lines["reject"]), (common["pass"], lines["pass"]), (100.0, 100.0))
    y = clamp(value)
    for (c0, n0), (c1, n1) in pairwise(knots):
        if y <= c1:
            return n0 + (n1 - n0) * (y - c0) / (c1 - c0)
    return 100.0


# ---------------------------------------------------------------------------
# 4) Data model
# ---------------------------------------------------------------------------
@dataclass
class RoundResult:
    """One round as the unified engine sees it, whatever format it arrived in."""
    round: str
    status: str = "missing"                       # completed | missing
    source_format: str = ""
    raw_score: float | None = None
    native_decision: str = ""
    native_lines: dict = field(default_factory=dict)
    native_margin_90: float | None = None
    margin_90: float | None = None
    calibrated: float | None = None
    calibrated_interval_90: list = field(default_factory=list)
    reliability: float = 0.0
    reliability_basis: str = ""
    signals: dict = field(default_factory=dict)   # name -> {"value": 0-100, "reliability": 0-1 or None}
    facts: dict = field(default_factory=dict)
    risks: list = field(default_factory=list)     # upstream risk flags, carried forward
    input_fingerprint: str = ""
    notes: list = field(default_factory=list)

    @property
    def completed(self):
        return self.status == "completed"

    @property
    def calibrated_sd(self):
        lo, hi = self.calibrated_interval_90
        return max(1e-9, (hi - lo) / (2.0 * Z90))


@dataclass
class WeightLine:
    """How one round's weight was built: base x level x reliability -> normalised -> guardrails."""
    round: str
    base: float
    level_multiplier: float
    reliability: float
    raw: float
    normalized: float
    final: float
    note: str = ""


@dataclass
class GateResult:
    id: str
    name: str
    status: str            # pass | fail | not_assessable
    action: str            # reject | review
    severity: str
    detail: str


@dataclass
class Flag:
    code: str
    severity: str          # info | low | medium | high | critical
    category: str
    statement: str
    sources: list
    action: str


@dataclass
class DimensionFit:
    dimension: str
    label: str
    weight: float
    score: float | None
    floor: float
    target: float
    evidence_attainment: float | None     # from the evidence that exists
    attainment: float                     # blended with 'neutral' for the evidence that is missing
    attainment_interval_90: list
    coverage: float
    reliability: float
    points_lost: float
    status: str            # met | partial | gap | limited_evidence | not_assessed
    signals: list


@dataclass
class HiringFit:
    percentage: float
    interval_90: list
    band: str
    confidence: float
    confidence_label: str
    coverage: float
    dimensions: list
    strengths: list
    gaps: list
    unknown: list
    formula: str = ("fit % = 100 x sum(v_d x a_d); a_d = c_d x clamp((score_d - floor_d) / (target_d - floor_d), 0, 1)"
                    " + (1 - c_d) x 0.5, where c_d is the share of the dimension's evidence available "
                    "(unknown = neutral, with a full-width band)")


@dataclass
class Decision:
    outcome: str
    code: str              # select | review | reject | pending
    reasons: list
    next_step: str
    human_review_required: bool
    note: str = "Decision support only; a person decides."


@dataclass
class UnifiedCandidateScore:
    """Deliverable 3: the single object every downstream consumer reads."""
    candidate_id: str
    job: dict
    status: str                      # complete | provisional
    unified_score: dict
    hiring_fit: HiringFit
    rounds: list                     # RoundResult
    weights: dict
    cross_round: dict
    gates: list                      # GateResult
    flags: list                      # Flag
    decision: Decision
    narrative: str
    provenance: dict
    cohort: dict = field(default_factory=dict)
    schema: str = OBJECT_SCHEMA_ID
    engine_version: str = VERSION
    generated: str = field(default_factory=lambda: date.today().isoformat())

    @property
    def preview(self):
        """What a recruiter sees before unlocking the full report (PRD Phases 23 / 73)."""
        return {"unified_score": r1(self.unified_score["value"]), "band": self.unified_score["band"],
                "hiring_fit": int(f0(self.hiring_fit.percentage)), "status": self.status,
                "decision": self.decision.outcome}

    def round_view(self, rr):
        w = self.weights["final"].get(rr.round, 0.0)
        view = {"round": rr.round, "label": ROUNDS[rr.round]["label"], "status": rr.status,
                "weight": w, "contribution": (w * rr.calibrated) if rr.completed else 0.0}
        if rr.completed:
            view.update({
                "source_format": rr.source_format, "raw_score": rr.raw_score,
                "native_decision": rr.native_decision, "native_lines": rr.native_lines,
                "margin_90": rr.margin_90, "calibrated": rr.calibrated,
                "calibrated_interval_90": rr.calibrated_interval_90,
                "reliability": rr.reliability, "reliability_basis": rr.reliability_basis,
                "signals": {k: v["value"] for k, v in rr.signals.items()},
                "facts": rr.facts, "risks": rr.risks, "input_fingerprint": rr.input_fingerprint,
                "notes": rr.notes})
        return view

    def to_dict(self, view="full"):
        if view == "preview":
            return {"schema": self.schema, "candidate_id": self.candidate_id, "job_id": self.job["job_id"],
                    "role": self.job["title"], "preview": self.preview,
                    "unlock": "Full breakdown after recruiter unlock (PRD Phase 23)"}
        body = {
            "schema": self.schema, "engine_version": self.engine_version, "generated": self.generated,
            "candidate_id": self.candidate_id, "job": self.job, "status": self.status,
            "preview": self.preview, "unified_score": self.unified_score,
            "hiring_fit": asdict(self.hiring_fit),
            "rounds": [self.round_view(rr) for rr in self.rounds],
            "weights": {**{k: v for k, v in self.weights.items() if k != "lines"},
                        "lines": [asdict(w) for w in self.weights["lines"]]},
            "cross_round": self.cross_round,
            "gates": [asdict(g) for g in self.gates], "flags": [asdict(f) for f in self.flags],
            "decision": asdict(self.decision), "narrative": self.narrative,
            "governance": GOVERNANCE, "provenance": self.provenance, "cohort": self.cohort,
        }
        return rounded(body)


# ---------------------------------------------------------------------------
# 5) Round adapters: native output of Days 13-39 -> RoundResult
# ---------------------------------------------------------------------------
class AdapterError(ValueError):
    """The payload is not in a format this adapter knows."""


class RoundAdapter:
    round_id = ""

    def parse(self, payload, job):
        raise NotImplementedError

    def _lines(self, payload, pass_keys=("pass", "shortlist")):
        thr = payload.get("thresholds") or {}
        default = ROUNDS[self.round_id]["native_lines"]
        passed = next((num(thr.get(k)) for k in pass_keys if num(thr.get(k)) is not None), None)
        return {"reject": num(thr.get("reject")) or default["reject"], "pass": passed or default["pass"]}

    def _finish(self, res, raw, lines, native_margin, reliability, basis):
        cfg = ROUNDS[self.round_id]
        res.status = "completed"
        res.raw_score = clamp(raw)
        res.native_lines = check_lines(dict(lines))
        res.native_margin_90 = native_margin
        res.margin_90 = max(native_margin or 0.0, cfg["min_margin_90"])
        res.calibrated = calibrate(res.raw_score, res.native_lines)
        res.calibrated_interval_90 = [calibrate(res.raw_score - res.margin_90, res.native_lines),
                                      calibrate(res.raw_score + res.margin_90, res.native_lines)]
        res.reliability = clamp(reliability, 0.0, 1.0)
        res.reliability_basis = basis
        if native_margin is None or native_margin < cfg["min_margin_90"]:
            res.notes.append(f"margin floor {cfg['min_margin_90']:g} applied ({cfg['margin_source']})")
        return res


class ATSAdapter(RoundAdapter):
    """ATS round: a Day 20 ATSPipeline record or a Day 13 ScoreResult (+ Day 21 eligibility)."""
    round_id = "ats"
    COMPONENTS = ("skill_match", "experience_relevance", "education_alignment", "semantic_similarity")

    def parse(self, payload, job):
        res = RoundResult(self.round_id)
        if not payload:
            return res
        res.input_fingerprint = fingerprint(payload)
        if isinstance(payload.get("scorecard"), dict):              # Day 20: components in [0, 1]
            card = payload["scorecard"]
            res.source_format = "day20_scorecard"
            raw, scale = num(card.get("total")), 100.0
            comps, missing = card.get("components") or {}, list(card.get("missing_data") or [])
            res.native_decision = str((payload.get("decision") or {}).get("verdict") or "")
        elif "final_score" in payload:                              # Day 13: raw scores in [0, 100]
            res.source_format = "day13_score_result"
            raw, scale = num(payload.get("final_score")), 1.0
            comps, missing = payload.get("raw_scores") or {}, list(payload.get("missing_params") or [])
        else:
            raise AdapterError("ATS payload is neither a Day 20 scorecard record nor a Day 13 score result")
        if raw is None:
            raise AdapterError("ATS payload carries no total score")
        for key in self.COMPONENTS:
            value = num(comps.get(key))
            if value is not None and key not in missing:        # a neutral fill-in is not evidence
                res.signals[key] = {"value": clamp(value * scale), "reliability": None}
        parsed, match = payload.get("parsed") or {}, payload.get("match") or {}
        elig = payload.get("eligibility") or {}
        res.facts = {
            "experience_years": num(parsed.get("years_experience")),
            "degree": parsed.get("degree"),
            "skills": sorted({str(s).lower() for s in parsed.get("skills") or []}),
            "matched_required": [str(s).lower() for s in match.get("matched_required") or []],
            "missing_required": [str(s).lower() for s in match.get("missing_required") or []],
            "eligibility_tag": elig.get("tag"),
        }
        if elig.get("note"):
            res.notes.append("Day 21 eligibility: " + elig["note"])
        warnings = parsed.get("parse_warnings") or []
        reliability = max(0.4, 1.0 - 0.15 * len(missing) - (0.10 if warnings else 0.0))
        basis = f"{len(self.COMPONENTS) - len(missing)} of {len(self.COMPONENTS)} components evidenced"
        if warnings:
            basis += "; parse warnings"
        return self._finish(res, raw, self._lines(payload, ("shortlist", "pass")), None, reliability, basis)


class ScreeningAdapter(RoundAdapter):
    """Screening round: a Day 26 FinalScreeningScore, optionally with the Day 28 report highlights.

    The Day 32 composite is not used here: it re-scores the resume (skills, experience,
    education, similarity), so counting it as the screening round would weight the resume twice.
    """
    round_id = "screening"
    PARAMS = ("clarity", "relevance", "completeness", "consistency")

    def parse(self, payload, job):
        res = RoundResult(self.round_id)
        if not payload:
            return res
        res.input_fingerprint = fingerprint(payload)
        score = payload["score"] if isinstance(payload.get("score"), dict) else payload
        if num(score.get("overall_score")) is None:
            raise AdapterError("screening payload has no Day 26 overall_score")
        highlights = payload.get("highlights") or {}
        res.source_format = "day26_final_screening_score" + ("+day28_highlights" if highlights else "")
        res.native_decision = str(score.get("recommendation") or "")
        cats = score.get("category_scores") or {}
        for key in ("skills", "experience"):
            if num(cats.get(key)) is not None:
                res.signals[key] = {"value": clamp(num(cats[key])), "reliability": None}
        questions = score.get("per_question_scores") or []
        for p in self.PARAMS:
            pairs = [(max(1.0, num(q.get("scoring_importance")) or 1.0), num((q.get("parameters") or {}).get(p)))
                     for q in questions]
            pairs = [(w, v) for w, v in pairs if v is not None]
            if pairs:
                value = 100.0 * sum(w * v for w, v in pairs) / sum(w for w, _ in pairs)
                res.signals[p] = {"value": clamp(value), "reliability": None}
        usable = sum(1 for q in questions if (num((q.get("parameters") or {}).get("completeness")) or 0.0) > 0.0)
        review = list(score.get("questions_requiring_review") or [])
        n = len(questions)
        reliability = clamp((usable / n if n else 0.6) - 0.05 * len(review), 0.4, 1.0)
        basis = (f"{usable} of {n} answers usable, {len(review)} flagged for review" if n
                 else "no per-question detail")
        for adj in score.get("consistency_adjustments") or []:
            res.risks.append({"severity": "high", "category": "data_consistency",
                              "statement": adj.get("issue", "inconsistent answers"), "source": "D26"})
        res.facts = self._facts(highlights)
        return self._finish(res, num(score["overall_score"]), self._lines(payload), None, reliability, basis)

    @staticmethod
    def _facts(h):
        exp, av = h.get("experience") or {}, h.get("availability") or {}
        sal, items = h.get("salary") or {}, (h.get("skills") or {}).get("items") or []
        relocate = av.get("willing_to_relocate")
        return {
            "experience_years": num(exp.get("years")),
            "notice_period_days": num(av.get("notice_period_days")),
            "willing_to_relocate": relocate if isinstance(relocate, bool) else None,
            "salary_expected": num(sal.get("annual_amount")) if sal.get("disclosed", True) else None,
            "salary_currency": sal.get("currency"),
            "skills_confirmed": sorted(str(i.get("skill")).lower() for i in items if i.get("status") == "confirmed"),
            "skills_denied": sorted(str(i.get("skill")).lower() for i in items
                                    if i.get("status") in ("denied", "not_confirmed")),
        }


class HRInterviewAdapter(RoundAdapter):
    """HR round: a Day 39 interview summary and/or a Day 37 HR score report.

    The Day 39 index already blends the Day 37 HR score (0.6) with the Day 38
    aptitude index (0.4), so aptitude enters the unified score once, through here.
    """
    round_id = "hr_interview"
    CONFIDENCE = {"High": 0.90, "Medium": 0.75, "Low": 0.55}
    FACT_SLOTS = ("experience_years", "notice_period_days", "willing_to_relocate")

    def parse(self, payload, job):
        res = RoundResult(self.round_id)
        if not payload:
            return res
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else (
            payload if "overall" in payload and "dimension_scores" in payload else None)
        report = payload.get("hr_report") if isinstance(payload.get("hr_report"), dict) else (
            payload if "hr_score" in payload else None)
        if summary is None and report is None:
            raise AdapterError("HR payload is neither a Day 39 summary nor a Day 37 HR score report")
        res.input_fingerprint = fingerprint(payload)
        if summary is not None:
            ov = summary.get("overall") or {}
            raw = num(ov.get("index"))
            interval = ov.get("interval_90") or []
            lo = num(interval[0]) if isinstance(interval, (list, tuple)) and len(interval) > 0 else None
            hi = num(interval[1]) if isinstance(interval, (list, tuple)) and len(interval) > 1 else None
            margin = (hi - lo) / 2.0 if lo is not None and hi is not None else None
            res.native_decision = str(ov.get("recommendation") or "")
            res.source_format = "day39_summary" + ("+day37_report" if report is not None else "")
            for f in summary.get("dimension_scores") or []:
                if num(f.get("score")) is not None and f.get("facet"):
                    rel = num(f.get("reliability"))
                    res.signals[f["facet"]] = {"value": clamp(num(f["score"])),
                                               "reliability": None if rel is None else clamp(rel, 0.0, 1.0)}
            for fl in summary.get("risk_flags") or []:
                res.risks.append({"severity": fl.get("severity", "medium"), "category": fl.get("category", "risk"),
                                  "statement": fl.get("statement", ""), "source": "D39"})
            reliability = self.CONFIDENCE.get(str(ov.get("summary_confidence") or ""), 0.75)
            basis = f"Day 39 summary confidence {ov.get('summary_confidence', 'n/a')}"
        else:
            assert report is not None
            raw = num(report.get("hr_score"))
            margin = num(report.get("margin_90"))
            recommend = report.get("recommendation") or {}
            decision = recommend.get("decision") if isinstance(recommend, dict) else recommend
            res.native_decision = str(decision or "")
            res.source_format = "day37_hr_report"
            reliability, basis = 0.75, "Day 37 report"
        if report is not None:
            ev = report.get("evidence") or {}
            er = num(ev.get("evidence_reliability"))
            if er is not None:
                reliability = er
                basis = f"Day 37 evidence reliability over {ev.get('answers', '?')} answers"
            if summary is None:
                for b in report.get("breakdown") or []:
                    if num(b.get("score")) is not None and b.get("assessable", True):
                        res.signals[b["parameter"]] = {"value": clamp(num(b["score"])), "reliability": er}
            claims = (report.get("consistency_detail") or {}).get("claims") or []
            for slot in self.FACT_SLOTS:
                values = [c.get("value") for c in claims if c.get("slot") == slot]
                if values:
                    res.facts[slot] = values
        if raw is None:
            raise AdapterError("HR payload carries no score")
        return self._finish(res, raw, dict(ROUNDS[self.round_id]["native_lines"]), margin, reliability, basis)


ADAPTERS = {"ats": ATSAdapter(), "screening": ScreeningAdapter(), "hr_interview": HRInterviewAdapter()}


# ---------------------------------------------------------------------------
# 6) Role-based profiles and the cross-round weight system
# ---------------------------------------------------------------------------
def resolve_profile(family, level):
    """Merge a family with its parents, then apply the level adjustment."""
    fam = family if family in ROLE_PROFILES else "default"
    lvl = level if level in LEVEL_ADJUSTMENTS else "experienced"
    chain, name = [], fam
    while name:
        chain.append(name)
        name = ROLE_PROFILES[name].get("extends")
    merged = {"round_weights": {}, "fit_weights": {}, "targets": {}}
    for name in reversed(chain):
        for key in merged:
            merged[key].update(copy.deepcopy(ROLE_PROFILES[name].get(key, {})))
    adj = LEVEL_ADJUSTMENTS[lvl]
    targets = {d: list(v) for d, v in merged["targets"].items()}
    for d, pair in adj["target_overrides"].items():
        targets[d] = list(pair)
    for d, shift in adj["target_shifts"].items():
        targets[d] = [targets[d][0] + shift, targets[d][1] + shift]
    fit = {d: w * adj["fit_multipliers"].get(d, 1.0) for d, w in merged["fit_weights"].items()}
    total = sum(fit.values())
    profile = {"name": f"{fam}/{lvl}", "family": fam, "level": lvl,
               "lineage": list(reversed(chain)) + [f"level:{lvl}"],
               "round_weights": merged["round_weights"], "round_multipliers": dict(adj["round_multipliers"]),
               "fit_weights": {d: w / total for d, w in fit.items()}, "targets": targets,
               "level_reason": adj["why"]}
    profile["fingerprint"] = fingerprint(profile)
    return profile


def apply_guardrails(weights, lo, hi):
    """Hold every weight inside [lo, hi] while the total stays 1.

    The worst side is fixed first: weights above the cap are pinned to it, then
    weights under the floor; the free weights share what is left in proportion to
    their current size. The band is widened to contain 1/n when it cannot be met
    (a single completed round always gets weight 1).
    """
    n = len(weights)
    if n == 0:
        return {}, {}
    lo, hi = min(lo, 1.0 / n), max(hi, 1.0 / n)
    total = sum(weights.values())
    w = {k: (v / total if total > 0 else 1.0 / n) for k, v in weights.items()}
    pinned = {}
    pin_notes = {}
    for _ in range(2 * n + 2):
        free = [k for k in w if k not in pinned]
        if not free:
            break
        mass, share = 1.0 - sum(pinned.values()), sum(w[k] for k in free)
        for k in free:
            w[k] = mass * (w[k] / share if share > 0 else 1.0 / len(free))
        over = [k for k in free if w[k] > hi + 1e-12]
        under = [k for k in free if w[k] < lo - 1e-12]
        if not over and not under:
            break
        for k in over:
            pinned[k] = hi
            w[k] = hi
            pin_notes[k] = "capped"
        for k in under:
            pinned[k] = lo
            w[k] = lo
            pin_notes[k] = "raised to floor"
    return w, pin_notes


def compute_weights(profile, rounds, guardrails=WEIGHT_GUARDRAILS):
    """Cross-round weights: w_r = guardrails(normalize(base_r x level_r x reliability_r))."""
    raw = {}
    for r in ROUNDS:
        rr = rounds[r]
        raw[r] = (profile["round_weights"].get(r, 0.0) * profile["round_multipliers"].get(r, 1.0)
                  * (rr.reliability if rr.completed else 0.0))
    total = sum(raw.values())
    norm = {r: (raw[r] / total if total > 0 else 0.0) for r in ROUNDS}
    live = {r: norm[r] for r in ROUNDS if rounds[r].completed and raw[r] > 0}
    final, pinned = apply_guardrails(live, guardrails["min"], guardrails["max"])
    lines = []
    for r in ROUNDS:
        f = final.get(r, 0.0)
        if not rounds[r].completed:
            note = "round not completed: weight redistributed"
        elif r in pinned:
            note = f"{pinned[r]} ({guardrails['min']:.2f}-{guardrails['max']:.2f})"
        elif abs(f - norm[r]) > 1e-9:
            note = "rescaled after guardrail"
        else:
            note = ""
        lines.append(WeightLine(r, profile["round_weights"].get(r, 0.0), profile["round_multipliers"].get(r, 1.0),
                                rounds[r].reliability if rounds[r].completed else 0.0, raw[r], norm[r], f, note))
    return lines, {r: final.get(r, 0.0) for r in ROUNDS}


def planned_weights(profile):
    """Weights the profile would give with every round completed at full reliability."""
    full = {r: RoundResult(r, status="completed", reliability=1.0) for r in ROUNDS}
    return compute_weights(profile, full)[1]


# ---------------------------------------------------------------------------
# 7) Cross-round scorer: unified score, uncertainty, agreement, gates, flags, decision
# ---------------------------------------------------------------------------
class CrossRoundScorer:
    """Deliverable 1: turns aligned rounds + weights into a unified, explainable verdict."""

    def __init__(self, policy=DECISION):
        self.policy = policy

    @staticmethod
    def unified(rounds, weights, planned):
        done = [r for r in ROUNDS if rounds[r].completed and weights[r] > 0]
        if not done:
            raise ValueError("at least one completed round is needed for a unified score")
        u = sum(weights[r] * rounds[r].calibrated for r in done)
        var = sum((weights[r] * rounds[r].calibrated_sd) ** 2 for r in done)
        missing = [r for r in ROUNDS if ROUNDS[r]["required"] and not rounds[r].completed]
        var += sum((planned[r] * MISSING_ROUND_SD) ** 2 for r in missing)
        sd = math.sqrt(var)
        wsd = math.sqrt(sum(weights[r] * (rounds[r].calibrated - u) ** 2 for r in done))
        gaps = [(a, b, abs(rounds[a].calibrated - rounds[b].calibrated))
                for i, a in enumerate(done) for b in done[i + 1:]]
        widest = max(gaps, key=lambda g: g[2]) if gaps else None
        label = "High" if wsd < 8 else ("Medium" if wsd < DECISION["disagreement_sd"] else "Low")
        return {
            "value": u, "sd": sd, "interval_90": [clamp(u - Z90 * sd), clamp(u + Z90 * sd)],
            "band": band_of(u, UNIFIED_BANDS),
            "p_meets_bar": normal_cdf((u - COMMON_LINES["pass"]) / sd),
            "p_below_reject_line": normal_cdf((COMMON_LINES["reject"] - u) / sd),
            "rounds_completed": len(done), "rounds_planned": len(ROUNDS),
            "evidence_completeness": sum(planned[r] for r in done),
            "contributions": {r: weights[r] * rounds[r].calibrated for r in done},
            "agreement": {"weighted_sd": wsd, "label": label,
                          "widest_gap": None if widest is None else
                          {"rounds": [widest[0], widest[1]], "points": widest[2]}},
            "formula": "U = sum(w_r x C_r); sd_U = sqrt(sum((w_r x sd_r)^2) + sum over missing rounds "
                       f"(planned_w x {MISSING_ROUND_SD:g})^2); P(meets bar) = Phi((U - 70) / sd_U)",
        }

    # -- gates -----------------------------------------------------------------
    @staticmethod
    def _skill_evidence(rounds, job):
        ats, scr = rounds["ats"], rounds["screening"]
        mandatory = [str(s).lower() for s in job.get("mandatory_skills") or []]
        resume_known = ats.completed and bool(ats.facts.get("skills") or ats.facts.get("matched_required")
                                              or ats.facts.get("missing_required"))
        on_resume = (set(ats.facts.get("skills") or []) | set(ats.facts.get("matched_required") or [])) - set(
            ats.facts.get("missing_required") or [])
        confirmed = set(scr.facts.get("skills_confirmed") or []) if scr.completed else set()
        denied = set(scr.facts.get("skills_denied") or []) if scr.completed else set()
        rows = []
        for s in mandatory:
            resume = (s in on_resume) if resume_known else None
            call = True if s in confirmed else (False if s in denied else None)
            if resume is None and call is None:
                state = "unknown"
            elif resume is True and call is False:
                state = "conflict"
            elif resume is True or call is True:
                state = "present"
            else:
                state = "missing"
            rows.append({"skill": s, "resume": resume, "call": call, "state": state})
        return rows

    def gates(self, rounds, job):
        ats, scr, hr = rounds["ats"], rounds["screening"], rounds["hr_interview"]
        spec = {g["id"]: g for g in GATES}
        out = []

        def add(gid, status, detail):
            g = spec[gid]
            out.append(GateResult(gid, g["name"], status, g["action"], g["severity"], detail))

        skills = self._skill_evidence(rounds, job)
        missing = [r["skill"] for r in skills if r["state"] == "missing"]
        unknown = [r["skill"] for r in skills if r["state"] == "unknown"]
        if not skills:
            add("G1", "not_assessable", "no mandatory skills configured for this job")
        elif missing:
            add("G1", "fail", "not on the resume and not confirmed in the screening call: " + ", ".join(missing))
        elif len(unknown) == len(skills):
            add("G1", "not_assessable", "no skill evidence from the resume or the call")
        else:
            add("G1", "pass", "all mandatory skills evidenced" + (f" (no evidence yet: {', '.join(unknown)})"
                                                                   if unknown else ""))

        facts = {
            "experience_years": [("resume", ats.facts.get("experience_years") if ats.completed else None),
                                 ("screening call", scr.facts.get("experience_years") if scr.completed else None),
                                 ("HR interview", median_or_none(hr.facts.get("experience_years")) if hr.completed else None)],
            "notice_period_days": [("screening call", scr.facts.get("notice_period_days") if scr.completed else None),
                                   ("HR interview", median_or_none(hr.facts.get("notice_period_days")) if hr.completed else None)],
            "willing_to_relocate": [("screening call", scr.facts.get("willing_to_relocate") if scr.completed else None),
                                    ("HR interview", mode_or_none(hr.facts.get("willing_to_relocate")) if hr.completed else None)],
        }
        conflicts, compared = [], 0
        for slot, pairs in facts.items():
            vals = [(src, v) for src, v in pairs if v is not None]
            if len(vals) < 2:
                continue
            compared += 1
            label = slot.replace("_", " ")
            if slot == "willing_to_relocate":
                if len({v for _, v in vals}) > 1:
                    conflicts.append(f"{label}: " + ", ".join(f"{s} {'yes' if v else 'no'}" for s, v in vals))
                continue
            top, low = max(v for _, v in vals), min(v for _, v in vals)
            tol = FACT_TOLERANCE[slot]
            if top - low > max(tol["abs"], tol["rel"] * top):
                conflicts.append(f"{label}: " + ", ".join(f"{s} {v:g}" for s, v in vals))
        for r in skills:
            if r["state"] == "conflict":
                compared += 1
                conflicts.append(f"skill '{r['skill']}': on the resume, denied in the screening call")
        if conflicts:
            add("G2", "fail", "; ".join(conflicts))
        elif compared:
            add("G2", "pass", f"{compared} fact(s) compared across rounds, all within tolerance")
        else:
            add("G2", "not_assessable", "fewer than two rounds report the same fact")

        notice = scr.facts.get("notice_period_days") if scr.completed else None
        if notice is None and hr.completed:
            notice = median_or_none(hr.facts.get("notice_period_days"))
        limit = num(job.get("notice_max_days"))
        if notice is None or limit is None:
            add("G3", "not_assessable", "notice period or job limit unknown")
        elif notice > limit:
            add("G3", "fail", f"notice {notice:g} days exceeds the job maximum of {limit:g}")
        else:
            add("G3", "pass", f"notice {notice:g} days within {limit:g}")

        salary = scr.facts.get("salary_expected") if scr.completed else None
        budget = num((job.get("budget") or {}).get("max"))
        if salary is None or budget is None:
            add("G4", "not_assessable", "salary expectation or budget unknown")
        elif salary > budget * BUDGET_TOLERANCE:
            add("G4", "fail", f"expects {salary:,.0f}, {salary / budget - 1:.0%} above the budget maximum {budget:,.0f}")
        else:
            add("G4", "pass", f"expects {salary:,.0f} against a maximum of {budget:,.0f}")

        years = ats.facts.get("experience_years") if ats.completed else None
        band = job.get("band_years")
        if years is None or not band:
            add("G5", "not_assessable", "resume years or the job band unknown")
        else:
            limit = max(SENIORITY_RULE["multiple"] * band[1], band[1] + SENIORITY_RULE["margin_years"])
            if years >= limit:
                add("G5", "fail", f"{years:g} resume years against a {band[0]:g}-{band[1]:g} year band "
                                  f"(flag at {limit:g}): role-fit conversation, no score penalty")
            else:
                add("G5", "pass", f"{years:g} years against a {band[0]:g}-{band[1]:g} year band")

        risks = [(rounds[r], x) for r in ROUNDS if rounds[r].completed for x in rounds[r].risks
                 if SEVERITY_RANK.get(x.get("severity"), 2) >= SEVERITY_RANK["high"]]
        if risks:
            add("G6", "fail", "; ".join(f"{x['source']} {x['severity']}: {x['statement']}" for _, x in risks))
        else:
            add("G6", "pass", "no high or critical upstream risk")
        return out

    # -- flags -----------------------------------------------------------------
    def flags(self, rounds, job, uni, fit, gates, missing):
        P, out = self.policy, []
        done = [r for r in ROUNDS if rounds[r].completed]
        for g in gates:
            if g.status == "fail":
                out.append(Flag(f"gate_{g.id}", g.severity, "gate", f"{g.id} {g.name}: {g.detail}",
                                [g.id], g.action))
        unverified = [s["skill"] for s in self._skill_evidence(rounds, job) if s["state"] == "unknown"]
        if unverified and not any(g.id == "G1" and g.status == "fail" for g in gates):
            out.append(Flag("unverified_skill", "medium", "gate",
                            f"mandatory skill not yet verified by the resume or the call: {', '.join(unverified)}",
                            ["ats", "screening"], "review"))
        for x in fit.dimensions:
            if x.evidence_attainment is not None and x.evidence_attainment <= 0.0 \
                    and x.weight >= P["dimension_floor_weight"]:
                out.append(Flag("dimension_floor", "medium", "hiring_fit",
                                f"{x.label} {f0(x.score)} is at or below the role's floor {x.floor:g}",
                                sorted({s["round"] for s in x.signals}), "review"))
        passing = [r for r in done if rounds[r].calibrated >= COMMON_LINES["pass"]]
        failing = [r for r in done if rounds[r].calibrated < COMMON_LINES["reject"]]
        if passing and failing:
            out.append(Flag("split_verdict", "high", "cross_round",
                            f"{', '.join(ROUNDS[r]['short'] for r in passing)} passed but "
                            f"{', '.join(ROUNDS[r]['short'] for r in failing)} fell below the reject line",
                            passing + failing, "review"))
        for r in done:
            if rounds[r].calibrated < P["round_floor"]:
                out.append(Flag("round_floor", "high", "cross_round",
                                f"{ROUNDS[r]['short']} {f1(rounds[r].calibrated)} is below the floor {P['round_floor']:g}:"
                                " other rounds cannot compensate", [r], "review"))
            if rounds[r].reliability < P["min_reliability"]:
                out.append(Flag("low_evidence", "medium", "evidence",
                                f"{ROUNDS[r]['short']} evidence reliability {rounds[r].reliability:.2f} is below "
                                f"{P['min_reliability']:.2f} ({rounds[r].reliability_basis})", [r], "review"))
        if uni["agreement"]["weighted_sd"] >= P["disagreement_sd"]:
            gap = uni["agreement"]["widest_gap"]
            out.append(Flag("rounds_disagree", "medium", "cross_round",
                            f"rounds disagree (weighted SD {f1(uni['agreement']['weighted_sd'])}; widest gap "
                            f"{f1(gap['points'])} points between {ROUNDS[gap['rounds'][0]]['short']} and "
                            f"{ROUNDS[gap['rounds'][1]]['short']})", gap["rounds"], "review"))
        if missing:
            out.append(Flag("provisional", "info", "evidence",
                            f"not completed yet: {', '.join(ROUNDS[r]['short'] for r in missing)}", missing, "wait"))
        out.sort(key=lambda f: -SEVERITY_RANK[f.severity])
        return out

    # -- decision --------------------------------------------------------------
    def decide(self, status, uni, fit, gates, flags, missing):
        P, L = self.policy, self.policy["labels"]
        hard = [g for g in gates if g.status == "fail" and g.action == "reject"]
        soft = [g for g in gates if g.status == "fail" and g.action == "review"]
        if hard:
            code, reasons = "reject", [f"{g.id} {g.name}: {g.detail}" for g in hard]
        elif status == "provisional":
            code = "pending"
            reasons = [f"{', '.join(ROUNDS[r]['label'] for r in missing)} not completed: provisional score from "
                       f"{uni['rounds_completed']} of {uni['rounds_planned']} rounds "
                       f"({uni['evidence_completeness']:.0%} of the planned evidence)"]
            reasons += [f"also open: {g.id} {g.name}: {g.detail}" for g in soft]
        elif uni["interval_90"][1] < P["reject_max_upper_90"]:
            code = "reject"
            reasons = [f"unified score {f1(uni['value'])} (90% range {f1(uni['interval_90'][0])}-"
                       f"{f1(uni['interval_90'][1])}) is below the common reject line {COMMON_LINES['reject']:g}"]
        else:                                        # most serious blockers first
            blockers = [f.statement for f in flags if f.code in ("split_verdict", "round_floor")]
            blockers += [f"{g.id} {g.name}: {g.detail}" for g in soft]
            blockers += [f.statement for f in flags if f.code in ("unverified_skill", "dimension_floor", "low_evidence")]
            if uni["p_meets_bar"] < P["select_min_p_bar"]:
                blockers.append(f"probability of meeting the bar is {uni['p_meets_bar']:.0%} (needs "
                                f"{P['select_min_p_bar']:.0%}): unified {f1(uni['value'])}, 90% range "
                                f"{f1(uni['interval_90'][0])}-{f1(uni['interval_90'][1])}")
            if fit.percentage < P["select_min_fit"]:
                blockers.append(f"hiring fit {f0(fit.percentage)}% is below {P['select_min_fit']:.0f}%")
            if blockers:
                code, reasons = "review", blockers
            else:
                code = "select"
                reasons = [f"unified {f1(uni['value'])} ({uni['band']}) with a {uni['p_meets_bar']:.0%} probability "
                           f"of meeting the bar; hiring fit {f0(fit.percentage)}% ({fit.band}); all gates passed"]
        return Decision(L[code], code, reasons, P["next_steps"][code], code in ("review", "reject"))


# ---------------------------------------------------------------------------
# 8) Hiring fit calculator
# ---------------------------------------------------------------------------
def ramp(x, floor, target):
    """Attainment of a target: 0 at or below the role's floor, 1 at or above its target."""
    if target <= floor:
        return 1.0 if x >= target else 0.0
    return clamp((x - floor) / (target - floor), 0.0, 1.0)


def logistics_terms(rounds, job):
    """Availability & terms (0-100) from the screening facts (HR claims as fallback) vs the job."""
    scr, hr = rounds["screening"], rounds["hr_interview"]
    parts, sources = {}, set()
    notice = scr.facts.get("notice_period_days") if scr.completed else None
    if notice is not None:
        sources.add("screening")
    elif hr.completed and median_or_none(hr.facts.get("notice_period_days")) is not None:
        notice = median_or_none(hr.facts.get("notice_period_days"))
        sources.add("hr_interview")
    mx = num(job.get("notice_max_days"))
    if notice is not None and mx:
        pref = min(num(job.get("notice_preferred_days")) or mx, mx)
        if notice <= pref:
            parts["notice"] = 100.0
        elif notice <= mx:
            parts["notice"] = 100.0 - (100.0 - LOGISTICS["notice_at_max"]) * (notice - pref) / max(1.0, mx - pref)
        else:
            parts["notice"] = max(0.0, LOGISTICS["notice_at_max"] * (1.0 - (notice - mx) / mx))
    salary = scr.facts.get("salary_expected") if scr.completed else None
    budget = num((job.get("budget") or {}).get("max"))
    if salary is not None and budget:
        ratio = salary / budget
        parts["salary"] = 100.0 if ratio <= 1.0 else max(0.0, 100.0 * (1.0 - (ratio - 1.0) / (LOGISTICS["salary_zero_at"] - 1.0)))
        sources.add("screening")
    relocate = scr.facts.get("willing_to_relocate") if scr.completed else None
    if relocate is None and hr.completed:
        relocate = mode_or_none(hr.facts.get("willing_to_relocate"))
    if job.get("location") and not job.get("remote_ok") and relocate is not None:
        parts["location"] = 100.0 if relocate else LOGISTICS["relocation_refused"]
    if not parts:
        return None
    w = LOGISTICS["weights"]
    value = sum(w[k] * v for k, v in parts.items()) / sum(w[k] for k in parts)
    return value, parts, sorted(sources)


class HiringFitCalculator:
    """Deliverable 2: how much of what this role needs does the evidence show?"""

    def __init__(self, profile):
        self.profile = profile

    def _dimension(self, d, spec, rounds, job):
        floor, target = self.profile["targets"][d]
        weight = self.profile["fit_weights"][d]
        rows = []                                    # (round, signal, value, a, reliability, sd)
        if "facts" in spec:
            terms = logistics_terms(rounds, job)
            total_a = 1.0
            if terms:
                value, parts, sources = terms
                rows.append(("+".join(sources), "terms " + ", ".join(f"{k} {v:.0f}" for k, v in parts.items()),
                             value, 1.0, 1.0, LOGISTICS["margin_90"] / Z90))
        else:
            total_a = sum(a for _, _, a in spec["signals"])
            for r, s, a in spec["signals"]:
                rr = rounds[r]
                if rr.completed and s in rr.signals:
                    rel = rr.signals[s]["reliability"]
                    rows.append((r, s, rr.signals[s]["value"], a, rr.reliability if rel is None else rel,
                                 rr.margin_90 / Z90))
        if not rows:                                 # nothing known: neutral, full-width band
            return DimensionFit(d, spec["label"], weight, None, floor, target, None, 0.5, [0.0, 1.0], 0.0, 0.0,
                                0.0, "not_assessed", [])
        w = [a * max(rel, 0.05) for _, _, _, a, rel, _ in rows]
        wsum = sum(w)
        score = sum(wi * x for wi, (_, _, x, _, _, _) in zip(w, rows)) / wsum
        sd = math.sqrt(sum((wi / wsum) ** 2 * sdi ** 2 for wi, (*_, sdi) in zip(w, rows)))
        att = ramp(score, floor, target)
        c = sum(a for _, _, _, a, _, _ in rows) / total_a
        effective = c * att + (1.0 - c) * 0.5
        band = [c * ramp(score - Z90 * sd, floor, target), c * ramp(score + Z90 * sd, floor, target) + (1.0 - c)]
        reliability = wsum / sum(a for _, _, _, a, _, _ in rows)
        status = ("limited_evidence" if c < 0.5 else
                  "met" if att >= 1.0 - 1e-9 else ("partial" if att >= 0.7 else "gap"))
        signals = [{"round": r, "signal": s, "value": x, "weight": a} for r, s, x, a, _, _ in rows]
        return DimensionFit(d, spec["label"], weight, score, floor, target, att, effective, band, c, reliability,
                            0.0, status, signals)

    def compute(self, rounds, job, agreement_sd=0.0):
        dims = [self._dimension(d, spec, rounds, job) for d, spec in DIMENSIONS.items()]
        coverage = sum(x.weight * x.coverage for x in dims)          # fit weights sum to 1
        if coverage <= 0:
            raise ValueError("no hiring dimension could be assessed")
        pct = 100.0 * sum(x.weight * x.attainment for x in dims)
        lo = 100.0 * sum(x.weight * x.attainment_interval_90[0] for x in dims)
        hi = 100.0 * sum(x.weight * x.attainment_interval_90[1] for x in dims)
        for x in dims:
            x.points_lost = 100.0 * x.weight * (1.0 - x.attainment)
        reliability = sum(x.weight * x.coverage * x.reliability for x in dims) / coverage
        confidence = coverage * reliability * (1.0 - 0.5 * min(1.0, agreement_sd / 25.0))
        assessed = [x for x in dims if x.score is not None]
        strengths = [f"{x.label} {f0(x.score)} (target {x.target:g})"
                     for x in sorted(assessed, key=lambda x: ((x.target - x.score) if x.score is not None else float("inf"), x.label))
                     if x.status == "met" and x.coverage >= 0.5]
        gaps = [{"dimension": x.dimension, "label": x.label, "score": x.score, "target": x.target,
                 "attainment": x.attainment, "points_lost": x.points_lost, "coverage": x.coverage,
                 "drivers": [f"{s['round']} {s['signal']} {f0(s['value'])}" for s in x.signals
                             if s["value"] < x.target]}
                for x in sorted(assessed, key=lambda x: -x.points_lost) if x.status == "gap"]
        unknown = [f"{x.label} ({'no evidence' if x.score is None else f'{x.coverage:.0%} of its evidence'})"
                   for x in dims if x.status in ("not_assessed", "limited_evidence")]
        return HiringFit(pct, [lo, hi], band_of(pct, FIT_BANDS), confidence, band_of(confidence, FIT_CONFIDENCE),
                         coverage, dims, strengths, gaps, unknown)


# ---------------------------------------------------------------------------
# 9) The unified scoring engine (assembles deliverable 3)
# ---------------------------------------------------------------------------
class UnifiedScoringEngine:
    """Adapters -> weights -> unified score -> hiring fit -> gates -> decision -> object."""

    def __init__(self):
        self.scorer = CrossRoundScorer()
        self.config_fingerprint = config_fingerprint()

    @staticmethod
    def parse_rounds(job, payloads):
        payloads = payloads or {}
        return {r: ADAPTERS[r].parse(payloads.get(r), job) for r in ROUNDS}

    def score(self, candidate_id, job, payloads, profile=None):
        return self.assemble(candidate_id, job, self.parse_rounds(job, payloads), profile)

    def assemble(self, candidate_id, job, rounds, profile=None):
        profile = profile or resolve_profile(job.get("family"), job.get("level"))
        lines, weights = compute_weights(profile, rounds)
        planned = planned_weights(profile)
        uni = self.scorer.unified(rounds, weights, planned)
        missing = [r for r in ROUNDS if ROUNDS[r]["required"] and not rounds[r].completed]
        status = "provisional" if missing else "complete"
        fit = HiringFitCalculator(profile).compute(rounds, job, uni["agreement"]["weighted_sd"])
        gates = self.scorer.gates(rounds, job)
        flags = self.scorer.flags(rounds, job, uni, fit, gates, missing)
        decision = self.scorer.decide(status, uni, fit, gates, flags, missing)
        weights_block = {
            "profile": profile["name"], "lineage": profile["lineage"], "level_reason": profile["level_reason"],
            "profile_fingerprint": profile["fingerprint"], "final": weights, "planned": planned,
            "guardrails": dict(WEIGHT_GUARDRAILS), "lines": lines,
            "formula": "w_r = guardrails(normalise(base_r(family) x level_r x reliability_r)) over completed rounds",
            "fit_weights": profile["fit_weights"], "targets": profile["targets"],
        }
        cross = {"agreement": uni["agreement"],
                 "common_lines": dict(COMMON_LINES),
                 "native_bar_for_pass": {r: rounds[r].native_lines.get("pass") for r in ROUNDS if rounds[r].completed},
                 "skill_evidence": self.scorer._skill_evidence(rounds, job)}
        job_view = {k: job.get(k) for k in ("job_id", "title", "family", "level", "band_years")}
        obj = UnifiedCandidateScore(
            candidate_id=candidate_id, job=job_view, status=status, unified_score=uni, hiring_fit=fit,
            rounds=[rounds[r] for r in ROUNDS], weights=weights_block, cross_round=cross, gates=gates,
            flags=flags, decision=decision, narrative="", provenance={})
        obj.narrative = build_narrative(obj, profile)
        obj.provenance = {"engine": "unified_scoring_engine", "version": VERSION,
                          "config_fingerprint": self.config_fingerprint, "profile_fingerprint": profile["fingerprint"],
                          "input_fingerprints": {r: rounds[r].input_fingerprint for r in ROUNDS if rounds[r].completed}}
        payload = obj.to_dict()
        body: dict[str, Any] = dict(payload) if isinstance(payload, dict) else {}
        for key in ("generated", "cohort"):
            body.pop(key, None)
        obj.provenance["object_fingerprint"] = fingerprint(body)
        return obj


def build_narrative(obj, profile):
    u, f, d = obj.unified_score, obj.hiring_fit, obj.decision
    parts = [f"{obj.candidate_id} for {obj.job['title']} ({profile['family'].replace('_', '-')}, {profile['level']}): "
             f"unified score {f1(u['value'])} (90% range {f1(u['interval_90'][0])}-{f1(u['interval_90'][1])}, "
             f"{u['band']}); hiring fit {f0(f.percentage)}% ({f.band}, {f.confidence_label.lower()} confidence). "
             f"Recommendation: {d.outcome}."]
    done = [rr for rr in obj.rounds if rr.completed]
    parts.append("On the common scale: " + ", ".join(
        f"{ROUNDS[rr.round]['short']} {f0(rr.calibrated)} (weight {obj.weights['final'][rr.round]:.0%})"
        for rr in done) + ".")
    if f.strengths:
        parts.append("Meets the role's target on " + "; ".join(f.strengths[:3]) + ".")
    if f.gaps:
        parts.append("Largest gaps: " + "; ".join(f"{g['label']} {f0(g['score'])} vs target {g['target']:g} "
                                                  f"(-{f0(g['points_lost'])} fit points)" for g in f.gaps[:2]) + ".")
    if f.unknown:
        parts.append("Not yet assessed (counted as neutral): " + ", ".join(f.unknown) + ".")
    parts.append("Why: " + "; ".join(d.reasons) + ".")
    return " ".join(parts)


def rank_cohort(objects):
    """Per job: selected first, then review, pending, rejected; unified score, then fit, inside each tier."""
    by_job, ranking = {}, {}
    for o in objects:
        by_job.setdefault(o.job["job_id"], []).append(o)
    for job_id, objs in sorted(by_job.items()):
        objs.sort(key=lambda o: (DECISION_TIER[o.decision.code], -o.unified_score["value"], -o.hiring_fit.percentage))
        ranking[job_id] = []
        for i, o in enumerate(objs, 1):
            o.cohort = {"job_id": job_id, "rank": i, "of": len(objs)}
            ranking[job_id].append({"rank": i, "candidate_id": o.candidate_id, "decision": o.decision.outcome,
                                    "unified_score": r1(o.unified_score["value"]),
                                    "hiring_fit": r1(o.hiring_fit.percentage)})
    return ranking


# ---------------------------------------------------------------------------
# 10) Demo cohort: synthetic round outputs in the native Day 13/20/26/28/37/39 formats
# ---------------------------------------------------------------------------
DAY20_WEIGHTS = {"skill_match": 0.40, "experience_relevance": 0.25, "education_alignment": 0.15,
                 "semantic_similarity": 0.20}
DAY13_WEIGHTS = {"skill_match": 0.30, "experience_relevance": 0.30, "education_alignment": 0.20,
                 "semantic_similarity": 0.20}
DAY26_PARAMS = {"clarity": 0.2, "relevance": 0.3, "completeness": 0.3, "consistency": 0.2}
DAY26_QUESTIONS = [("Q001", "general", 2), ("Q020", "experience", 5), ("Q030", "skills", 4),
                   ("Q041", "availability", 4), ("Q051", "salary", 5)]
DAY37_PROFILES = {"fresher": (0.35, 0.25, 0.15, 0.25), "experienced": (0.40, 0.20, 0.20, 0.20),
                  "customer_facing": (0.30, 0.35, 0.20, 0.15), "technical_role": (0.45, 0.20, 0.15, 0.20)}
DAY37_BANDS = [(80.0, "Strong"), (65.0, "Good"), (50.0, "Borderline"), (0.0, "Weak")]

DEMO_JOBS = {
    "JOB-4101": {"job_id": "JOB-4101", "title": "Backend Software Engineer", "family": "technical",
                 "level": "experienced", "band_years": [3, 8], "mandatory_skills": ["python", "sql", "docker"],
                 "notice_max_days": 60, "notice_preferred_days": 30,
                 "budget": {"min": 1800000, "max": 2600000, "currency": "INR"}, "location": "Bengaluru",
                 "remote_ok": False},
    "JOB-4102": {"job_id": "JOB-4102", "title": "Customer Success Associate", "family": "customer_facing",
                 "level": "fresher", "band_years": [0, 2], "mandatory_skills": ["english", "crm"],
                 "notice_max_days": 30, "notice_preferred_days": 15,
                 "budget": {"min": 350000, "max": 550000, "currency": "INR"}, "location": "Kochi",
                 "remote_ok": False},
    "JOB-4103": {"job_id": "JOB-4103", "title": "Data Analyst", "family": "analytical", "level": "experienced",
                 "band_years": [2, 5], "mandatory_skills": ["sql", "python", "excel"],
                 "notice_max_days": 60, "notice_preferred_days": 30,
                 "budget": {"min": 900000, "max": 1500000, "currency": "INR"}, "location": "Bengaluru",
                 "remote_ok": True},
    "JOB-4104": {"job_id": "JOB-4104", "title": "Operations Executive", "family": "operations",
                 "level": "experienced", "band_years": [1, 4], "mandatory_skills": ["excel", "erp"],
                 "notice_max_days": 30, "notice_preferred_days": 15,
                 "budget": {"min": 450000, "max": 700000, "currency": "INR"}, "location": "Chennai",
                 "remote_ok": False},
}


def ats_day20(cid, job, comps, years, skills, degree="bachelor", missing=(), tag="Eligible", note=None):
    """A Day 20 ATSPipeline record (ScoreCard components in [0, 1]) for one resume."""
    skills = [s.lower() for s in skills]
    components = dict(zip(ATSAdapter.COMPONENTS, comps))
    for m in missing:
        components[m] = 0.5                                    # Day 20 neutral fill-in
    contributions = {k: 100.0 * DAY20_WEIGHTS[k] * v for k, v in components.items()}
    total = round(sum(contributions.values()), 2)
    lo, hi = ROUNDS["ats"]["native_lines"]["reject"], ROUNDS["ats"]["native_lines"]["pass"]
    verdict = "SHORTLIST" if total >= hi else ("REJECT" if total < lo else "MANUAL_REVIEW")
    req = job["mandatory_skills"]
    return {"doc_id": f"RES-{cid}", "job_id": job["job_id"], "status": "COMPLETE",
            "parsed": {"doc_id": f"RES-{cid}", "skills": skills, "years_experience": years, "degree": degree,
                       "parse_warnings": []},
            "match": {"matched_required": [s for s in req if s in skills],
                      "missing_required": [s for s in req if s not in skills]},
            "scorecard": {"total": total, "components": components, "weights": DAY20_WEIGHTS,
                          "contributions": contributions, "missing_data": list(missing)},
            "decision": {"verdict": verdict, "reason": f"score {total:.1f} vs lines {lo:g}/{hi:g}"},
            "thresholds": {"shortlist": hi, "reject": lo},
            "eligibility": {"tag": tag, "note": note}}


def ats_day13(cid, job, raw_scores):
    """A Day 13 ScoreResult (raw scores 0-100, missing parameters re-normalised away)."""
    live = {k: v for k, v in raw_scores.items() if v is not None}
    wsum = sum(DAY13_WEIGHTS[k] for k in live)
    adjusted = {k: DAY13_WEIGHTS[k] / wsum for k in live}
    return {"candidate_name": cid, "role": job["family"],
            "final_score": round(sum(v * adjusted[k] for k, v in live.items()), 2),
            "raw_scores": dict(raw_scores), "configured_weights": DAY13_WEIGHTS,
            "missing_params": [k for k, v in raw_scores.items() if v is None],
            "adjusted_weights": adjusted, "note": None}


def screening_day26(cid, job, params, highlights, review=(), adjustments=()):
    """A Day 26 FinalScreeningScore (+ Day 28 highlights); params: 5 x (clarity, relevance, completeness, consistency)."""
    per_q = []
    for (qid, cat, imp), p in zip(DAY26_QUESTIONS, params):
        values = dict(zip(DAY26_PARAMS, p))
        per_q.append({"question_id": qid, "category": cat, "scoring_importance": imp, "parameters": values,
                      "raw_score": round(100.0 * sum(DAY26_PARAMS[k] * v for k, v in values.items()), 1),
                      "explanations": [], "requires_review": qid in review, "schema_version": "1.0"})
    overall = round(sum(q["scoring_importance"] * q["raw_score"] for q in per_q)
                    / sum(q["scoring_importance"] for q in per_q), 1)
    cats = {}
    for q in per_q:
        cats.setdefault(q["category"], []).append(q["raw_score"])
    lo, hi = ROUNDS["screening"]["native_lines"]["reject"], ROUNDS["screening"]["native_lines"]["pass"]
    rec = "manual_review" if review else ("advance" if overall >= hi else ("reject" if overall < lo else "hold"))
    score = {"candidate_id": cid, "job_id": job["job_id"], "session_id": f"SESS-{job['job_id']}-{cid}",
             "per_question_scores": per_q,
             "category_scores": {k: round(sum(v) / len(v), 1) for k, v in cats.items()},
             "overall_score": overall,
             "consistency_adjustments": [{"question_ids": list(q), "issue": issue, "penalty_applied": 0.6}
                                         for q, issue in adjustments],
             "questions_requiring_review": list(review), "recommendation": rec,
             "explanation_summary": f"Overall score {overall}/100 across {len(per_q)} questions (importance-weighted).",
             "schema_version": "1.0"}
    return {"score": score, "highlights": highlights, "thresholds": {"reject": lo, "pass": hi}}


def day28_highlights(job, years, notice, relocate, salary, confirmed, denied=()):
    b = job["budget"]
    items = ([{"skill": s, "type": "required", "status": "confirmed"} for s in confirmed]
             + [{"skill": s, "type": "required", "status": "not_confirmed"} for s in denied])
    return {"salary": {"disclosed": salary is not None, "annual_amount": salary, "currency": b["currency"],
                       "budget": dict(b), "negotiable": True,
                       "status": "within_budget" if salary is not None and salary <= b["max"] else "above_budget"},
            "availability": {"notice_period_days": notice, "willing_to_relocate": relocate,
                             "status": "meets_requirement" if notice <= job["notice_max_days"] else "exceeds_limit"},
            "experience": {"years": years, "required_years": job["band_years"][0],
                           "status": "meets_requirement" if years >= job["band_years"][0] else "below_requirement"},
            "skills": {"items": items, "required_confirmed": len(confirmed),
                       "required_total": len(job["mandatory_skills"])}}


def day37_profile_name(job):
    if job["family"] == "customer_facing":
        return "customer_facing"
    if job["family"] == "technical" and job["level"] != "fresher":
        return "technical_role"
    return "fresher" if job["level"] == "fresher" else "experienced"


def hr_day37(cid, job, params, margin, reliability, claims=(), answers=8):
    """A Day 37 HR score report (weighted parameters; Day 37 bands and decision lines)."""
    name = day37_profile_name(job)
    w = dict(zip(("relevance", "communication", "confidence", "consistency"), DAY37_PROFILES[name]))
    hr = round(sum(w[k] * params[k] for k in w), 1)
    band = band_of(hr, DAY37_BANDS)
    decision = "Advance" if hr >= 70 else ("Human review" if hr >= 55 else "Hold")
    return {"schema": "zecpath/hr-score-report/1.0", "engine_version": "1.0.0", "candidate": cid,
            "role": {"title": job["title"], "level": job["level"], "type": job["family"]},
            "hr_score": hr, "band": band, "margin_90": margin,
            "score_range_90": [round(hr - margin, 1), round(min(100.0, hr + margin), 1)],
            "recommendation": {"decision": decision, "human_review_required": decision != "Advance",
                               "reasons": [f"HR score {hr} ({band}); advance at 70, review at 55"],
                               "note": "Decision support only; a person decides."},
            "weight_profile": {"name": name, "weights": w},
            "breakdown": [{"parameter": k, "score": params[k], "configured_weight": w[k], "assessable": True}
                          for k in w],
            "consistency_detail": {"claims": [{"slot": s, "value": v, "response": q} for s, v, q in claims],
                                   "conflicts": []},
            "evidence": {"answers": answers, "evidence_reliability": reliability}}


def hr_day39(report, aptitude=None, flags=(), confidence="High", margin=5.0):
    """A Day 39 summary built on a Day 37 report: index = 0.6 HR + 0.4 aptitude (Day 38 0.65 / 0.35)."""
    hr = report["hr_score"]
    rel = report["evidence"]["evidence_reliability"]
    facets = [{"facet": b["parameter"], "score": b["score"], "reliability": rel, "sources": ["day37"]}
              for b in report["breakdown"]]
    components = {"hr_score": {"value": hr, "interval_90": report["score_range_90"], "weight": 1.0}}
    index = hr
    if aptitude:
        lr, sj, rel_lr, rel_sj = aptitude
        cog = 0.65 * lr + 0.35 * sj
        index = 0.6 * hr + 0.4 * cog
        components["hr_score"]["weight"] = 0.6
        components["cognitive_situational"] = {"value": round(cog, 1), "weight": 0.4}
        facets += [{"facet": "logical_reasoning", "score": lr, "reliability": rel_lr, "sources": ["day38"]},
                   {"facet": "situational_judgment", "score": sj, "reliability": rel_sj, "sources": ["day38"]}]
    band = band_of(index, DAY37_BANDS)
    serious = any(SEVERITY_RANK.get(s, 2) >= 3 for _, s, _ in flags)
    rec = ("Advance" if index - margin >= 65 and not serious else
           ("Hold - human decision" if index + margin < 45 else "Human review"))
    return {"schema": "zecpath/interview-summary/1.0",
            "header": {"candidate": report["candidate"], "role": report["role"]},
            "overall": {"index": round(index, 1),
                        "interval_90": [round(index - margin, 1), round(min(100.0, index + margin), 1)],
                        "band": band, "recommendation": rec, "summary_confidence": confidence,
                        "components": components},
            "dimension_scores": facets,
            "risk_flags": [{"category": c, "severity": s, "statement": t} for c, s, t in flags],
            "inconsistencies": []}


def demo_cases():
    J = DEMO_JOBS
    cases = []

    def add(cid, job_id, label, story, ats=None, screening=None, hr=None):
        cases.append({"candidate_id": cid, "job_id": job_id, "label": label, "story": story,
                      "payloads": {"ats": ats, "screening": screening, "hr_interview": hr}})

    j = J["JOB-4101"]
    r = hr_day37("CAND-4101", j, {"relevance": 78, "communication": 82, "confidence": 78, "consistency": 92}, 4.5,
                 0.90, [("experience_years", 6, "Q1"), ("notice_period_days", 30, "Q6")])
    add("CAND-4101", "JOB-4101", "Strong all-round", "Strong in every round; the reference case.",
        ats_day20("CAND-4101", j, (0.85, 0.90, 1.0, 0.70), 6, ["python", "sql", "docker", "aws", "fastapi"]),
        screening_day26("CAND-4101", j, [(.9, .9, .8, 1), (.8, .9, .8, 1), (.8, .8, .7, 1), (.9, .9, .8, 1), (.7, .8, .6, 1)],
                        day28_highlights(j, 6, 30, True, 2300000, ["python", "sql", "docker"])),
        {"summary": hr_day39(r, (80, 76, 0.62, 0.90)), "hr_report": r})

    r = hr_day37("CAND-4102", j, {"relevance": 30, "communication": 70, "confidence": 50, "consistency": 50}, 6.5,
                 0.85, [("experience_years", 7, "Q2")])
    add("CAND-4102", "JOB-4101", "Strong resume, failed interview",
        "Excellent resume and a good call, but the HR interview answers were generic: no compensation.",
        ats_day20("CAND-4102", j, (0.92, 1.0, 1.0, 0.75), 7, ["python", "sql", "docker", "kubernetes", "aws"]),
        screening_day26("CAND-4102", j, [(.9, .9, .8, 1), (.8, .9, .8, 1), (.7, .7, .6, 1), (.9, .9, .8, 1), (.6, .6, .5, 1)],
                        day28_highlights(j, 7, 45, True, 2500000, ["python", "sql", "docker"])),
        {"summary": hr_day39(r, (35, 30, 0.60, 0.90),
                             [("performance", "high", "Answers stayed generic: no own example in 5 of 8 answers")]),
         "hr_report": r})

    r = hr_day37("CAND-4110", j, {"relevance": 70, "communication": 74, "confidence": 72, "consistency": 84}, 5.0,
                 0.90, [("experience_years", 5, "Q1")])
    add("CAND-4110", "JOB-4101", "Mandatory skill missing",
        "Decent scores, but Docker is neither on the resume nor confirmed in the call (hard rule).",
        ats_day20("CAND-4110", j, (0.60, 0.90, 1.0, 0.60), 5, ["python", "sql", "flask", "aws"], tag="Review",
                  note="mandatory skill docker not on the resume; advanced to confirm it in the call"),
        screening_day26("CAND-4110", j, [(.9, .9, .8, 1), (.8, .9, .8, 1), (.7, .8, .6, 1), (.9, .9, .8, 1), (.7, .8, .6, 1)],
                        day28_highlights(j, 5, 30, True, 2200000, ["python", "sql"], ["docker"])),
        {"summary": hr_day39(r, (72, 70, 0.60, 0.90)), "hr_report": r})

    j = J["JOB-4102"]
    r = hr_day37("CAND-4104", j, {"relevance": 72, "communication": 88, "confidence": 82, "consistency": 86}, 5.0,
                 0.92, [("experience_years", 0.5, "Q1"), ("notice_period_days", 0, "Q6")])
    add("CAND-4104", "JOB-4102", "Fresher: thin resume, strong conversation",
        "Keyword-light resume, excellent call and interview; the fresher adjustment matters.",
        ats_day20("CAND-4104", j, (0.55, 0.60, 1.0, 0.50), 0.5, ["english", "crm", "ms office"]),
        screening_day26("CAND-4104", j, [(1, .9, .9, 1), (.9, .9, .6, 1), (.8, .8, .7, 1), (1, 1, .9, 1), (.8, .8, .8, 1)],
                        day28_highlights(j, 0.5, 0, True, 420000, ["english", "crm"])),
        {"summary": hr_day39(r, (62, 80, 0.60, 0.92)), "hr_report": r})

    r = hr_day37("CAND-4105", j, {"relevance": 50, "communication": 66, "confidence": 58, "consistency": 70}, 8.0,
                 0.70, [("experience_years", 1, "Q1")], answers=5)
    add("CAND-4105", "JOB-4102", "Borderline in every round",
        "Middling everywhere; ATS in the Day 13 format and HR as a bare Day 37 report (no aptitude).",
        ats_day13("CAND-4105", j, {"skill_match": 50.0, "experience_relevance": 60.0,
                                   "education_alignment": 100.0, "semantic_similarity": 38.0}),
        screening_day26("CAND-4105", j, [(.8, .8, .7, 1), (.6, .7, .5, 1), (.6, .6, .4, 1), (.7, .8, .6, 1), (.5, .5, .3, 1)],
                        day28_highlights(j, 1, 30, True, 500000, ["english"])),
        {"hr_report": r})

    j = J["JOB-4103"]
    add("CAND-4103", "JOB-4103", "HR interview pending",
        "Two rounds done; the object is provisional until the HR interview is taken.",
        ats_day20("CAND-4103", j, (0.85, 0.90, 1.0, 0.65), 4, ["sql", "python", "excel", "power bi"]),
        screening_day26("CAND-4103", j, [(.9, .9, .8, 1), (.8, .9, .8, 1), (.8, .9, .8, 1), (.9, .9, .8, 1), (.7, .8, .6, 1)],
                        day28_highlights(j, 4, 30, None, 1300000, ["sql", "python", "excel"])),
        None)

    r = hr_day37("CAND-4106", j, {"relevance": 82, "communication": 86, "confidence": 88, "consistency": 90}, 4.0,
                 0.95, [("experience_years", 14, "Q1"), ("notice_period_days", 60, "Q6")])
    add("CAND-4106", "JOB-4103", "Overqualified senior",
        "14 years against a 2-5 year band and far above budget: a role-fit conversation, never a penalty.",
        ats_day20("CAND-4106", j, (0.95, 1.0, 1.0, 0.80), 14, ["sql", "python", "excel", "power bi", "tableau", "spark"],
                  degree="master"),
        screening_day26("CAND-4106", j, [(1, 1, .9, 1), (.9, 1, .9, 1), (.9, .9, .9, 1), (.9, .9, .8, 1), (.8, .9, .8, 1)],
                        day28_highlights(j, 14, 60, None, 2800000, ["sql", "python", "excel"])),
        {"summary": hr_day39(r, (88, 84, 0.65, 0.93), margin=4.5), "hr_report": r})

    r = hr_day37("CAND-4109", j, {"relevance": 74, "communication": 78, "confidence": 75, "consistency": 86}, 5.0,
                 0.90, [("experience_years", 4, "Q1"), ("notice_period_days", 90, "Q6")])
    add("CAND-4109", "JOB-4103", "Notice period beyond the limit",
        "Good in every round, but a 90-day notice against a 60-day maximum.",
        ats_day20("CAND-4109", j, (0.80, 0.90, 1.0, 0.60), 4, ["sql", "python", "excel", "tableau"]),
        screening_day26("CAND-4109", j, [(.9, .9, .8, 1), (.8, .9, .8, 1), (.8, .8, .7, 1), (.8, .9, .7, 1), (.7, .8, .6, 1)],
                        day28_highlights(j, 4, 90, None, 1400000, ["sql", "python", "excel"])),
        {"summary": hr_day39(r, (76, 72, 0.60, 0.90)), "hr_report": r})

    j = J["JOB-4104"]
    r = hr_day37("CAND-4107", j, {"relevance": 72, "communication": 74, "confidence": 70, "consistency": 76}, 5.5,
                 0.88, [("experience_years", 3, "Q1"), ("notice_period_days", 30, "Q6")])
    add("CAND-4107", "JOB-4104", "Facts disagree between rounds",
        "Resume says 5 years, the call says 2, the interview says 3: ask, do not assume.",
        ats_day20("CAND-4107", j, (0.80, 1.0, 1.0, 0.55), 5, ["excel", "erp", "sap", "ms office"]),
        screening_day26("CAND-4107", j, [(.9, .9, .8, 1), (.8, .8, .7, .7), (.8, .8, .7, 1), (.9, .9, .8, 1), (.7, .8, .6, 1)],
                        day28_highlights(j, 2, 30, True, 600000, ["excel", "erp"])),
        {"summary": hr_day39(r, (70, 74, 0.60, 0.90), margin=5.5), "hr_report": r})

    r = hr_day37("CAND-4108", j, {"relevance": 35, "communication": 52, "confidence": 45, "consistency": 60}, 7.0,
                 0.80, [("experience_years", 1.5, "Q1")], answers=7)
    add("CAND-4108", "JOB-4104", "Weak in every round",
        "Below the line in all three rounds; the recruiter had overridden the ATS to allow a call.",
        ats_day20("CAND-4108", j, (0.45, 0.60, 0.65, 0.35), 1.5, ["excel", "ms office"], tag="Review",
                  note="ATS below the Day 21 cutoff; recruiter approved a screening call"),
        screening_day26("CAND-4108", j, [(.5, .5, .5, 1), (.3, .4, .2, .8), (.3, .3, .2, 1), (.5, .5, .4, 1), (.3, .3, 0, 1)],
                        day28_highlights(j, 1.5, 30, True, 650000, ["excel", "erp"]), review=("Q051",)),
        {"hr_report": r})
    return cases


# ---------------------------------------------------------------------------
# 11) Analyses: naive baseline, role matrix, weight robustness
# ---------------------------------------------------------------------------
NAIVE_LINES = {"pass": statistics.fmean(ROUNDS[r]["native_lines"]["pass"] for r in ROUNDS),
               "reject": statistics.fmean(ROUNDS[r]["native_lines"]["reject"] for r in ROUNDS)}


def naive_baseline(objects):
    """What an equal-weight average of raw scores would decide (no alignment, gates or floors)."""
    rows = []
    for o in objects:
        raws = [rr.raw_score for rr in o.rounds if rr.completed]
        mean = statistics.fmean(raws)
        naive = "advance" if mean >= NAIVE_LINES["pass"] else ("reject" if mean < NAIVE_LINES["reject"] else "review")
        mapped = {"select": "advance", "review": "review", "reject": "reject", "pending": "pending"}[o.decision.code]
        rows.append({"candidate_id": o.candidate_id, "naive_mean": mean, "naive_decision": naive,
                     "unified": o.unified_score["value"], "unified_decision": o.decision.outcome,
                     "agree": naive == mapped,
                     "why_different": "" if naive == mapped else o.decision.reasons[0]})
    return {"rule": f"mean of raw round scores; advance >= {NAIVE_LINES['pass']:.1f} (mean of the pass lines), "
                    f"reject < {NAIVE_LINES['reject']:.1f} (mean of the reject lines); rounds not taken are ignored",
            "rows": rows, "agreement": sum(r["agree"] for r in rows) / len(rows)}


def role_matrix(engine, cases):
    """Every candidate re-scored under every role family (keeping the job's level)."""
    out = []
    for case in cases:
        job = DEMO_JOBS[case["job_id"]]
        rounds = engine.parse_rounds(job, case["payloads"])
        row = {"candidate_id": case["candidate_id"], "own_family": job["family"], "level": job["level"],
               "by_family": {}}
        for fam in ROLE_PROFILES:
            o = engine.assemble(case["candidate_id"], job, rounds, resolve_profile(fam, job["level"]))
            row["by_family"][fam] = {"unified": o.unified_score["value"], "fit": o.hiring_fit.percentage,
                                     "decision": o.decision.code}
        out.append(row)
    return out


def weight_robustness(engine, cases, draws=400, spread=0.25, seed=41):
    """Perturb every family's round and fit weights by up to +/-spread; how often does each decision hold?"""
    rng = random.Random(seed)
    parsed = [(c, DEMO_JOBS[c["job_id"]], engine.parse_rounds(DEMO_JOBS[c["job_id"]], c["payloads"])) for c in cases]
    base = {c["candidate_id"]: engine.assemble(c["candidate_id"], job, rounds) for c, job, rounds in parsed}
    stats = {cid: {"same": 0, "u": [], "fit": [], "decisions": {}} for cid in base}
    for _ in range(draws):
        noise = {fam: {"r": {r: rng.uniform(1 - spread, 1 + spread) for r in ROUNDS},
                       "d": {d: rng.uniform(1 - spread, 1 + spread) for d in DIMENSIONS}} for fam in ROLE_PROFILES}
        for c, job, rounds in parsed:
            p = resolve_profile(job["family"], job["level"])
            n = noise[p["family"]]
            p["round_weights"] = {r: w * n["r"][r] for r, w in p["round_weights"].items()}
            fw = {d: w * n["d"][d] for d, w in p["fit_weights"].items()}
            p["fit_weights"] = {d: w / sum(fw.values()) for d, w in fw.items()}
            o = engine.assemble(c["candidate_id"], job, rounds, p)
            s = stats[c["candidate_id"]]
            s["same"] += o.decision.code == base[c["candidate_id"]].decision.code
            s["u"].append(o.unified_score["value"])
            s["fit"].append(o.hiring_fit.percentage)
            s["decisions"][o.decision.outcome] = s["decisions"].get(o.decision.outcome, 0) + 1

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]

    rows = []
    for cid, s in stats.items():
        rows.append({"candidate_id": cid, "baseline_decision": base[cid].decision.outcome,
                     "decision_stability": s["same"] / draws,
                     "unified_p05_p95": [pct(s["u"], 0.05), pct(s["u"], 0.95)],
                     "fit_p05_p95": [pct(s["fit"], 0.05), pct(s["fit"], 0.95)],
                     "decisions": s["decisions"]})
    return {"draws": draws, "spread": spread, "seed": seed, "rows": rows}


# ---------------------------------------------------------------------------
# 12) Object schema (JSON Schema draft-07) and a small validator
# ---------------------------------------------------------------------------
OBJECT_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "$id": "https://zecpath.ai/schemas/unified_candidate_score.json",
    "title": "UnifiedCandidateScore",
    "type": "object",
    "required": ["schema", "engine_version", "candidate_id", "job", "status", "preview", "unified_score",
                 "hiring_fit", "rounds", "weights", "gates", "flags", "decision", "narrative", "provenance"],
    "properties": {
        "schema": {"type": "string", "const": OBJECT_SCHEMA_ID},
        "engine_version": {"type": "string"},
        "candidate_id": {"type": "string", "pattern": "^CAND-[0-9]+$"},
        "job": {"type": "object", "required": ["job_id", "title", "family", "level"]},
        "status": {"type": "string", "enum": ["complete", "provisional"]},
        "preview": {"type": "object", "required": ["unified_score", "band", "hiring_fit", "status", "decision"]},
        "unified_score": {"type": "object",
                          "required": ["value", "interval_90", "band", "p_meets_bar", "evidence_completeness",
                                       "agreement"],
                          "properties": {"value": {"type": "number", "minimum": 0, "maximum": 100},
                                         "interval_90": {"type": "array", "minItems": 2, "maxItems": 2,
                                                         "items": {"type": "number", "minimum": 0, "maximum": 100}},
                                         "p_meets_bar": {"type": "number", "minimum": 0, "maximum": 1},
                                         "band": {"enum": [b for _, b in UNIFIED_BANDS]}}},
        "hiring_fit": {"type": "object",
                       "required": ["percentage", "interval_90", "band", "confidence", "dimensions", "gaps"],
                       "properties": {"percentage": {"type": "number", "minimum": 0, "maximum": 100},
                                      "band": {"enum": [b for _, b in FIT_BANDS]},
                                      "dimensions": {"type": "array", "minItems": len(DIMENSIONS),
                                                     "items": {"type": "object",
                                                               "required": ["dimension", "weight", "status"],
                                                               "properties": {"status": {"enum": [
                                                                   "met", "partial", "gap", "limited_evidence",
                                                                   "not_assessed"]}}}}}},
        "rounds": {"type": "array", "minItems": len(ROUNDS),
                   "items": {"type": "object", "required": ["round", "status", "weight", "contribution"],
                             "properties": {"round": {"enum": list(ROUNDS)},
                                            "status": {"enum": ["completed", "missing"]},
                                            "weight": {"type": "number", "minimum": 0, "maximum": 1}}}},
        "weights": {"type": "object", "required": ["profile", "lines", "final", "formula"]},
        "gates": {"type": "array", "items": {"type": "object", "required": ["id", "status", "action", "detail"],
                                             "properties": {"status": {"enum": ["pass", "fail", "not_assessable"]},
                                                            "action": {"enum": ["reject", "review"]}}}},
        "flags": {"type": "array", "items": {"type": "object", "required": ["code", "severity", "statement"],
                                             "properties": {"severity": {"enum": list(SEVERITY_RANK)}}}},
        "decision": {"type": "object",
                     "required": ["outcome", "code", "reasons", "next_step", "human_review_required"],
                     "properties": {"code": {"enum": list(DECISION_TIER)},
                                    "outcome": {"enum": list(DECISION["labels"].values())}}},
        "narrative": {"type": "string"},
        "provenance": {"type": "object",
                       "required": ["config_fingerprint", "input_fingerprints", "object_fingerprint"]},
    },
}


def validate_schema(value, schema, path="$"):
    """Check a value against the subset of JSON Schema used above; returns a list of problems."""
    errors = []
    types = {"object": dict, "array": list, "string": str, "number": (int, float), "boolean": bool}
    t = schema.get("type")
    if t and not (isinstance(value, types[t]) and not (t == "number" and isinstance(value, bool))):
        return [f"{path}: expected {t}"]
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']}")
    if "pattern" in schema and isinstance(value, str) and not re.match(schema["pattern"], value):
        errors.append(f"{path}: {value!r} does not match {schema['pattern']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > {schema['maximum']}")
    if isinstance(value, dict):
        errors += [f"{path}: missing '{k}'" for k in schema.get("required", []) if k not in value]
        for k, sub in schema.get("properties", {}).items():
            if k in value:
                errors += validate_schema(value[k], sub, f"{path}.{k}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 10 ** 9):
            errors.append(f"{path}: {len(value)} items outside the allowed count")
        for i, item in enumerate(value):
            errors += validate_schema(item, schema.get("items", {}), f"{path}[{i}]")
    return errors


# ---------------------------------------------------------------------------
# 13) Contract tests: the adapters on real outputs of Days 13, 20, 26, 28, 37, 39
# ---------------------------------------------------------------------------
UPSTREAM = {
    "day13_module": ("ats_engine", "ats_scoring_engine.py"),
    "day20_module": ("ats_engine", "ats_production_system.py"),
    "day26_sample": (os.path.join("data", "screening_ai_data", "day_26"), "final_screening_score_sample.json"),
    "day28_report": (os.path.join("data", "screening_ai_data", "day_28"), os.path.join("sample_screening_reports", "screening_report_CAND-004821.json")),
    "day37_reports": (os.path.join("data", "interview_ai_data", "day_37"), "hr_score_reports.json"),
    "day39_summaries": (os.path.join("data", "interview_ai_data", "day_39"), "interview_summary_reports.json"),
}


def locate_upstream(root=None):
    """Find the earlier days' modules and data: in the project folder above this file (or an explicit root)."""
    here = os.path.dirname(os.path.abspath(__file__))
    roots = ([root] if root else []) + [os.path.abspath(os.path.join(here, *[".."] * up)) for up in range(4)]
    found = {}
    for key, (day, rel) in UPSTREAM.items():
        for base in roots:
            if not base or not os.path.isdir(base):
                continue
            options = [os.path.join(base, day, rel)] + [
                os.path.join(base, sub, day, rel) for sub in sorted(os.listdir(base))
                if sub.lower().endswith("days") and os.path.isdir(os.path.join(base, sub))]
            hit = next((p for p in options if os.path.isfile(p)), None)
            if hit:
                found[key] = hit
                break
    return found


def file_fingerprint(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


def load_module(path, name):
    """Import an earlier day's file by path without writing a __pycache__ into its folder."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def run_contract_tests(root=None):
    """Feed real upstream outputs through the adapters; a missing file is reported as skipped."""
    found, results = locate_upstream(root), []
    job = DEMO_JOBS["JOB-4103"]

    def record(source, case, fn):
        path = found.get(source)
        if not path:
            results.append({"source": source, "case": case, "status": "skipped", "detail": "file not found"})
            return
        try:
            rr = fn(path)
            results.append({"source": source, "case": case, "status": "pass", "file_fingerprint": file_fingerprint(path),
                            "format": rr.source_format, "raw_score": rr.raw_score, "calibrated": rr.calibrated,
                            "reliability": rr.reliability, "signals": sorted(rr.signals), "facts": sorted(
                                k for k, v in rr.facts.items() if v not in (None, [], ""))})
        except Exception as exc:                              # noqa: BLE001 - report, don't crash
            results.append({"source": source, "case": case, "status": "fail", "detail": f"{type(exc).__name__}: {exc}"})

    def day13(path):
        m = load_module(path, "day13_ats_scoring_engine")
        engine = m.ATSScoringEngine(m.WeightRegistry())
        cand = m.CandidateProfile(name="probe", candidate_skills=["python", "sql", "aws"],
                                  required_skills=["python", "sql", "docker", "aws"], years_experience=4,
                                  years_experience_required=3, education_level="bachelor",
                                  education_level_required="bachelor",
                                  resume_text="Backend developer with Python, SQL and AWS.",
                                  job_description_text="Backend developer with Python, SQL, Docker and AWS.")
        return ADAPTERS["ats"].parse(asdict(engine.score(cand, "software_engineer")), job)

    def day20(path):
        m = load_module(path, "day20_ats_production_system")
        cfg = m.ATSConfig(shortlist_threshold=67.0, reject_threshold=58.0, semantic_reference=0.1553)
        pipe = m.ATSPipeline(cfg, corpus=[jd.text for jd in m.JOB_DESCRIPTIONS])
        text = ("Probe Candidate\nSKILLS\npython, sql, excel, tableau, statistics\nEXPERIENCE\n"
                "Data Analyst, Test Corp - Jan 2021 - Jan 2025\nEDUCATION\nB.Tech, 2020")
        rec = pipe.process("probe", text, m.JD_BY_ID["JD-DA-02"])
        return ADAPTERS["ats"].parse(asdict(rec), job)

    def day26_28(path):
        with open(path, encoding="utf-8") as fh:
            score = json.load(fh)
        payload = {"score": score}
        if found.get("day28_report"):
            with open(found["day28_report"], encoding="utf-8") as fh:
                payload["highlights"] = json.load(fh).get("highlights") or {}
        return ADAPTERS["screening"].parse(payload, job)

    record("day13_module", "Day 13 ScoreResult from the real module", day13)
    record("day20_module", "Day 20 ATSPipeline record from the real module", day20)
    record("day26_sample", "Day 26 FinalScreeningScore + Day 28 highlights (CAND-004821)", day26_28)
    for source, key, wrap in (("day37_reports", "reports", "hr_report"), ("day39_summaries", "summaries", "summary")):
        path = found.get(source)
        if not path:
            results.append({"source": source, "case": "all", "status": "skipped", "detail": "file not found"})
            continue
        with open(path, encoding="utf-8") as fh:
            items = json.load(fh).get(key) or []
        for item in items:
            cid = item.get("candidate") or (item.get("header") or {}).get("candidate")
            record(source, cid, lambda _p, item=item, wrap=wrap: ADAPTERS["hr_interview"].parse({wrap: item}, job))
    return results


# ---------------------------------------------------------------------------
# 14) Self-tests
# ---------------------------------------------------------------------------
def selftest(engine, cases, objects, contracts, verbose=True):
    results = []

    def check(tid, name, ok, detail=""):
        results.append({"id": tid, "name": name, "passed": bool(ok), "detail": detail})

    ok = all(abs(calibrate(ROUNDS[r]["native_lines"][k], ROUNDS[r]["native_lines"]) - COMMON_LINES[k]) < 1e-9
             for r in ROUNDS for k in COMMON_LINES)
    grid = [i / 2 for i in range(201)]
    mono = all(calibrate(b, ROUNDS[r]["native_lines"]) > calibrate(a, ROUNDS[r]["native_lines"])
               for r in ROUNDS for a, b in zip(grid, grid[1:]))
    ends = all(calibrate(0, ROUNDS[r]["native_lines"]) == 0 and calibrate(100, ROUNDS[r]["native_lines"]) == 100
               for r in ROUNDS)
    check("T01", "Scale alignment: native lines land on 50 / 70, 0 -> 0, 100 -> 100, strictly increasing",
          ok and mono and ends)
    rt = max(abs(decalibrate(calibrate(x, ROUNDS[r]["native_lines"]), ROUNDS[r]["native_lines"]) - x)
             for r in ROUNDS for x in grid)
    check("T02", "decalibrate() inverts calibrate()", rt < 1e-9, f"max round-trip error {rt:.2e}")

    worst, bad = 0.0, []
    subsets = [s for s in range(1, 8)]
    for fam in ROLE_PROFILES:
        for lvl in LEVEL_ADJUSTMENTS:
            p = resolve_profile(fam, lvl)
            for mask in subsets:
                for rel in (0.4, 0.7, 1.0):
                    rounds = {r: RoundResult(r, status="completed" if mask >> i & 1 else "missing", reliability=rel)
                              for i, r in enumerate(ROUNDS)}
                    _, w = compute_weights(p, rounds)
                    live = [w[r] for r in ROUNDS if rounds[r].completed]
                    worst = max(worst, abs(sum(w.values()) - 1.0))
                    if len(live) >= 2 and any(x < WEIGHT_GUARDRAILS["min"] - 1e-9 or x > WEIGHT_GUARDRAILS["max"] + 1e-9
                                              for x in live):
                        bad.append((fam, lvl, mask, rel))
    check("T03", "Weights sum to 1 and respect the guardrails for 15 profiles x 7 round subsets x 3 reliabilities",
          worst < 1e-9 and not bad, f"max |sum-1| {worst:.1e}; guardrail breaches {len(bad)}")

    p = resolve_profile("customer_facing", "experienced")
    p_f = resolve_profile("customer_facing", "fresher")
    full = {r: RoundResult(r, status="completed", reliability=1.0) for r in ROUNDS}
    _, w_exp = compute_weights(p, full)
    _, w_fr = compute_weights(p_f, full)
    check("T04", "Role-level adjustment: fresher lowers the ATS weight and raises the HR weight",
          w_fr["ats"] < w_exp["ats"] and w_fr["hr_interview"] > w_exp["hr_interview"],
          f"ATS {w_exp['ats']:.3f} -> {w_fr['ats']:.3f}; HR {w_exp['hr_interview']:.3f} -> {w_fr['hr_interview']:.3f}")

    case = next(c for c in cases if c["candidate_id"] == "CAND-4101")
    job = DEMO_JOBS[case["job_id"]]
    rng, violations, trials = random.Random(7), 0, 0
    base_rounds = engine.parse_rounds(job, case["payloads"])
    for _ in range(60):
        rounds = copy.deepcopy(base_rounds)
        for rr in rounds.values():
            rr.raw_score = rng.uniform(20, 95)
            rr.calibrated = calibrate(rr.raw_score, rr.native_lines)
            rr.calibrated_interval_90 = [calibrate(rr.raw_score - rr.margin_90, rr.native_lines),
                                         calibrate(rr.raw_score + rr.margin_90, rr.native_lines)]
        before = engine.assemble("CAND-4101", job, rounds)
        for r in ROUNDS:
            bumped = copy.deepcopy(rounds)
            rr = bumped[r]
            rr.raw_score = min(100.0, rr.raw_score + 5)
            rr.calibrated = calibrate(rr.raw_score, rr.native_lines)
            rr.calibrated_interval_90 = [calibrate(rr.raw_score - rr.margin_90, rr.native_lines),
                                         calibrate(rr.raw_score + rr.margin_90, rr.native_lines)]
            for s in rr.signals.values():
                s["value"] = min(100.0, s["value"] + 5)
            after = engine.assemble("CAND-4101", job, bumped)
            trials += 1
            violations += (after.unified_score["value"] < before.unified_score["value"] - 1e-9 or
                           after.hiring_fit.percentage < before.hiring_fit.percentage - 1e-9)
    check("T05", "Monotone: a better round never lowers the unified score or the hiring fit",
          violations == 0, f"{trials} perturbations, {violations} violations")

    bounds = all(0 <= o.unified_score["value"] <= 100 and 0 <= o.hiring_fit.percentage <= 100
                 and o.unified_score["interval_90"][0] <= o.unified_score["value"] <= o.unified_score["interval_90"][1]
                 and o.hiring_fit.interval_90[0] - 1e-9 <= o.hiring_fit.percentage <= o.hiring_fit.interval_90[1] + 1e-9
                 for o in objects)
    check("T06", "Bounds: scores in [0, 100] and inside their own 90% intervals", bounds)

    floor_ok = all(o.decision.code != "select" for o in objects
                   if any(rr.completed and rr.calibrated < DECISION["round_floor"] for rr in o.rounds))
    c2 = next(o for o in objects if o.candidate_id == "CAND-4102")
    check("T07", "Non-compensation: a round below the floor is never 'Selected'",
          floor_ok and c2.decision.code != "select", f"CAND-4102 -> {c2.decision.outcome}")

    c10 = next(o for o in objects if o.candidate_id == "CAND-4110")
    check("T08", "Hard gate G1 (missing mandatory skill) rejects whatever the scores",
          c10.decision.code == "reject" and any(g.id == "G1" and g.status == "fail" for g in c10.gates),
          f"unified {c10.unified_score['value']:.1f} -> {c10.decision.outcome}")

    c7 = next(o for o in objects if o.candidate_id == "CAND-4107")
    c1 = next(o for o in objects if o.candidate_id == "CAND-4101")
    g2 = {o.candidate_id: next(g.status for g in o.gates if g.id == "G2") for o in (c7, c1)}
    check("T09", "Cross-round facts: 5 / 2 / 3 years fails G2; 6 / 6 / 6 passes", g2 == {"CAND-4107": "fail", "CAND-4101": "pass"},
          str(g2))

    c6 = next(o for o in objects if o.candidate_id == "CAND-4106")
    in_band = [o for o in objects if o.candidate_id != "CAND-4106"]
    g5_ok = (any(g.id == "G5" and g.status == "fail" for g in c6.gates)
             and all(next(g.status for g in o.gates if g.id == "G5") != "fail" for o in in_band))
    same_score = abs(c6.unified_score["value"] - sum(c6.weights["final"][rr.round] * rr.calibrated
                                                      for rr in c6.rounds if rr.completed)) < 1e-9
    check("T10", "Seniority gap (Day 40 R2) flags only the overqualified candidate and never changes the score",
          g5_ok and same_score)

    again = engine.score(case["candidate_id"], job, case["payloads"])
    same = again.provenance["object_fingerprint"] == c1.provenance["object_fingerprint"]
    changed = copy.deepcopy(case["payloads"])
    changed["screening"]["score"]["overall_score"] += 1.0
    other = engine.score(case["candidate_id"], job, changed)
    check("T11", "Deterministic and traceable: same input -> same fingerprint; changed input -> new fingerprint",
          same and other.provenance["input_fingerprints"]["screening"] != c1.provenance["input_fingerprints"]["screening"])

    pv = c1.to_dict("preview")
    check("T12", "Preview view exposes only the basic score and status (PRD paid access)",
          set(pv["preview"]) == {"unified_score", "band", "hiring_fit", "status", "decision"}
          and "rounds" not in pv and "hiring_fit" not in pv)

    errors = [e for o in objects for e in validate_schema(json.loads(json.dumps(o.to_dict())), OBJECT_SCHEMA)]
    check("T13", "Every object validates against the JSON schema after a JSON round trip", not errors,
          "; ".join(errors[:3]))

    c3 = next(o for o in objects if o.candidate_id == "CAND-4103")
    prov = (c3.status == "provisional" and c3.decision.code == "pending"
            and abs(sum(c3.weights["final"].values()) - 1) < 1e-9 and c3.weights["final"]["hr_interview"] == 0
            and c3.unified_score["sd"] > next(o for o in objects if o.candidate_id == "CAND-4109").unified_score["sd"])
    check("T14", "Missing round: provisional, weight redistributed, wider interval, decision 'Pending'", prov)

    consistent = all((o.decision.code != "select") or (o.hiring_fit.percentage >= DECISION["select_min_fit"]
                     and o.unified_score["p_meets_bar"] >= DECISION["select_min_p_bar"]
                     and not any(g.status == "fail" for g in o.gates)) for o in objects)
    check("T15", "Every 'Selected' meets the fit, probability and gate conditions", consistent)

    single = {r: RoundResult(r) for r in ROUNDS}
    single["screening"] = copy.deepcopy(c1.rounds[1])
    try:
        o = engine.assemble("CAND-4999", job, single)
        one_ok = abs(o.unified_score["value"] - single["screening"].calibrated) < 1e-9
    except Exception:                                         # noqa: BLE001
        one_ok = False
    try:
        engine.assemble("CAND-4999", job, {r: RoundResult(r) for r in ROUNDS})
        none_ok = False
    except ValueError:
        none_ok = True
    check("T16", "Edge cases: one round -> its own score; no round -> clear error", one_ok and none_ok)

    passed = [c for c in contracts if c["status"] == "pass"]
    failed = [c for c in contracts if c["status"] == "fail"]
    check("T17", "Contract tests: adapters accept the real Day 13/20/26/28/37/39 outputs",
          not failed, f"{len(passed)} passed, {len(failed)} failed, "
                      f"{sum(c['status'] == 'skipped' for c in contracts)} skipped")

    if verbose:
        for t in results:
            print(f"  [{'PASS' if t['passed'] else 'FAIL'}] {t['id']} {t['name']}" + (f"  ({t['detail']})" if t["detail"] else ""))
        print(f"Self-tests: {sum(t['passed'] for t in results)}/{len(results)} passed")
    return {"passed": sum(t["passed"] for t in results), "total": len(results), "results": results}


# ---------------------------------------------------------------------------
# 15) Report assembly and rendering
# ---------------------------------------------------------------------------
def config_view():
    resolved = {}
    for fam in ROLE_PROFILES:
        for lvl in LEVEL_ADJUSTMENTS:
            p: dict[str, str | list[Any] | dict[Any, Any] | dict[str, Any] | dict | dict[str, str] | dict[bytes, bytes] | dict[Any, float | int] | dict[Any, list[Any]] | dict[str, float | int] | dict[str, list[int]] | dict[str, int] | Any] = resolve_profile(fam, lvl)
            resolved[f"{fam}/{lvl}"] = {"planned_round_weights": planned_weights(p), "fit_weights": p["fit_weights"],
                                        "targets": p["targets"], "fingerprint": p["fingerprint"]}
    return {"common_lines": COMMON_LINES, "rounds": ROUNDS, "role_profiles": ROLE_PROFILES,
            "level_adjustments": LEVEL_ADJUSTMENTS, "resolved_profiles": resolved,
            "weight_guardrails": WEIGHT_GUARDRAILS, "missing_round_sd": MISSING_ROUND_SD,
            "dimensions": {d: {"label": s["label"], **({"signals": [{"round": r, "signal": n, "weight": a}
                                                                    for r, n, a in s["signals"]]}
                                                        if "signals" in s else {"facts": s["facts"]})}
                           for d, s in DIMENSIONS.items()},
            "logistics": LOGISTICS, "gates": GATES, "fact_tolerance": FACT_TOLERANCE,
            "budget_tolerance": BUDGET_TOLERANCE, "seniority_rule": SENIORITY_RULE, "decision_policy": DECISION,
            "unified_bands": UNIFIED_BANDS, "fit_bands": FIT_BANDS, "fit_confidence": FIT_CONFIDENCE,
            "governance": GOVERNANCE, "fingerprint": config_fingerprint()}


def build_report(cases, objects, ranking, naive, matrix, robust, contracts, tests):
    story = {c["candidate_id"]: {"label": c["label"], "story": c["story"]} for c in cases}
    return rounded({
        "schema": REPORT_SCHEMA_ID, "generated": date.today().isoformat(),
        "engine": {"name": "unified_scoring_engine", "version": VERSION, "day": 41},
        "data": "Synthetic round outputs in the native Day 13/20/26/28/37/39 formats; no real candidate data.",
        "config": config_view(), "object_schema": OBJECT_SCHEMA, "jobs": DEMO_JOBS,
        "candidates": [{**story[o.candidate_id], **o.to_dict()} for o in objects],
        "previews": [o.to_dict("preview") for o in objects], "ranking": ranking,
        "analysis": {"naive_vs_unified": naive, "role_matrix": matrix, "weight_robustness": robust},
        "contract_tests": contracts, "selftest": tests,
    })


def render_candidate(o):
    d = o.to_dict()
    u, f = d["unified_score"], d["hiring_fit"]
    out = ["=" * 86,
           f"{d['candidate_id']}  |  {d['job']['title']}  |  profile {d['weights']['profile']}  |  {d['status']}",
           "=" * 86,
           f"UNIFIED SCORE  {u['value']:5.1f}/100  90% {u['interval_90'][0]:.1f}-{u['interval_90'][1]:.1f}  "
           f"{u['band']:<10} P(meets bar) {u['p_meets_bar']:.0%}   agreement {u['agreement']['label']}",
           f"HIRING FIT     {f['percentage']:5.1f}%     90% {f['interval_90'][0]:.0f}-{f['interval_90'][1]:.0f}%    "
           f"{f['band']:<10} confidence {f['confidence_label']} ({f['confidence']:.2f})",
           f"DECISION       {d['decision']['outcome']}  ->  {d['decision']['next_step']}"]
    out += [f"   - {r}" for r in d["decision"]["reasons"]]
    out += ["-" * 86, f"{'Round':<13}{'format':<34}{'raw':>6}{'common':>8}{'rel':>6}{'weight':>8}{'points':>8}"]
    for r in d["rounds"]:
        name = ROUNDS[r["round"]]["short"]
        if r["status"] != "completed":
            out.append(f"{name:<13}{'(not completed)':<34}")
            continue
        out.append(f"{name:<13}{r['source_format'][:33]:<34}{r['raw_score']:6.1f}{r['calibrated']:8.1f}"
                   f"{r['reliability']:6.2f}{r['weight']:8.2f}{r['contribution']:8.1f}")
    out += ["-" * 86, "Weight lineage: base x level x reliability -> normalised -> final"]
    for w in d["weights"]["lines"]:
        out.append(f"  {ROUNDS[w['round']]['short']:<13}{w['base']:.2f} x {w['level_multiplier']:.2f} x "
                   f"{w['reliability']:.2f} = {w['raw']:.3f} -> {w['normalised']:.3f} -> {w['final']:.3f}  {w['note']}")
    out += ["-" * 86, f"{'Dimension':<26}{'weight':>7}{'score':>7}{'floor':>7}{'target':>7}{'cover':>7}"
                      f"{'attain':>8}{'lost':>7}  status"]
    for x in f["dimensions"]:
        score = f"{x['score']:7.1f}" if x["score"] is not None else f"{'-':>7}"
        out.append(f"{x['label']:<26}{x['weight']:7.2f}{score}{x['floor']:7.0f}{x['target']:7.0f}{x['coverage']:7.2f}"
                   f"{x['attainment']:8.2f}{x['points_lost']:7.1f}  {x['status'].replace('_', ' ')}")
    out += ["-" * 86, "Gates:"]
    out += [f"  {g['id']} {g['name']:<26}{g['status']:<15}{g['detail']}" for g in d["gates"]]
    if d["flags"]:
        out += ["Flags:"] + [f"  [{x['severity']}] {x['statement']}" for x in d["flags"]]
    out += ["-" * 86, d["narrative"]]
    return "\n".join(out)


def render_summary(objects, ranking, naive, tests):
    out = [f"Day 41 unified scoring engine {VERSION} - {len(objects)} candidates, {len(ranking)} jobs",
           f"{'Candidate':<11}{'Job':<10}{'ATS':>6}{'Scr':>6}{'HR':>6}{'Unified':>9}{'90% range':>13}"
           f"{'Fit%':>6}  Decision"]
    for o in objects:
        raw = {rr.round: rr.raw_score for rr in o.rounds}
        cells = "".join(f"{f1(raw[r]):>6}" if raw[r] is not None else f"{'-':>6}" for r in ROUNDS)
        lo, hi = o.unified_score["interval_90"]
        out.append(f"{o.candidate_id:<11}{o.job['job_id']:<10}{cells}{f1(o.unified_score['value']):>9}"
                   f"{f'{f1(lo)}-{f1(hi)}':>13}{f0(o.hiring_fit.percentage):>6}  {o.decision.outcome}")
    out.append(f"Naive equal-weight average agrees with the unified decision for "
               f"{sum(r['agree'] for r in naive['rows'])}/{len(naive['rows'])} candidates.")
    out.append(f"Self-tests: {tests['passed']}/{tests['total']} passed")
    return "\n".join(out)


def render_role_matrix(matrix):
    fams = list(ROLE_PROFILES)
    out = ["Unified score / hiring fit % under each role family (job level kept; * = the job's own family)",
           f"{'Candidate':<11}" + "".join(f"{f[:15]:>17}" for f in fams)]
    for row in matrix:
        cells = []
        for f in fams:
            v = row["by_family"][f]
            cells.append(f"{('*' if f == row['own_family'] else '') + f1(v['unified'])} / {f0(v['fit'])}%".rjust(17))
        out.append(f"{row['candidate_id']:<11}" + "".join(cells))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 16) Command line
# ---------------------------------------------------------------------------
def run(args):
    engine = UnifiedScoringEngine()
    cases = demo_cases()
    objects = [engine.score(c["candidate_id"], DEMO_JOBS[c["job_id"]], c["payloads"]) for c in cases]
    ranking = rank_cohort(objects)
    if args.candidate:
        o = next((x for x in objects if x.candidate_id == args.candidate.upper()), None)
        if o is None:
            print(f"unknown candidate {args.candidate}; use one of {', '.join(x.candidate_id for x in objects)}")
            return 2
        print(render_candidate(o))
        return 0
    matrix = role_matrix(engine, cases)
    if args.role_matrix:
        print(render_role_matrix(matrix))
        return 0
    contracts = run_contract_tests(args.upstream)
    tests = selftest(engine, cases, objects, contracts, verbose=args.selftest)
    if args.selftest:
        return 0 if tests["passed"] == tests["total"] else 1
    naive = naive_baseline(objects)
    robust = weight_robustness(engine, cases)
    print(render_summary(objects, ranking, naive, tests))
    if not args.no_json:
        out = args.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scoring_data", "day_41"), "unified_score_reports.json")
        report = build_report(cases, objects, ranking, naive, matrix, robust, contracts, tests)
        try:
            with open(out, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=1, ensure_ascii=False)
        except OSError as exc:
            print(f"cannot write {out}: {exc}")
            return 2
        print(f"JSON report written to {out}")
    return 0 if tests["passed"] == tests["total"] else 1


def main(argv=None):
    try:
        stream = sys.stdout
        if stream is not None:
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                reconfigure(errors="replace")
    except (AttributeError, ValueError, OSError):
        pass
    ap = argparse.ArgumentParser(description="Day 41 - unified scoring engine (ATS + screening + HR interview)")
    ap.add_argument("--json", help="output JSON path (default: data/scoring_data/day_41/unified_score_reports.json)")
    ap.add_argument("--no-json", action="store_true", help="do not write the JSON report")
    ap.add_argument("--candidate", help="print the full breakdown of one candidate, e.g. CAND-4102")
    ap.add_argument("--role-matrix", action="store_true", help="re-score every candidate under every role family")
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks and contract tests")
    ap.add_argument("--upstream", help="project folder that holds the Day 13 ... Day 39 modules and data")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except (AdapterError, ValueError) as exc:
        print(f"setup error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
