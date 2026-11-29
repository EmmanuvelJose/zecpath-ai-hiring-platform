#!/usr/bin/env python3
"""
Day 32 - AI Screening System (Production Finalization)
========================================================
Zecpath AI Recruitment Platform

This single file is the FINALIZED, production-ready AI screening system that
integrates and supersedes the standalone prototypes built on earlier days:

    Day 10  experience_engine.py              -> ExperienceParser
    Day 11  education_certification_parser.py -> EducationParser
    Day 12  semantic_matching_engine.py        -> SemanticMatcher
    Day 13  ats_scoring_engine.py              -> ATSScorer
    Day 14  candidate_ranking_system.py        -> Ranker
    Day 15  resume_fairness.py                 -> FairnessAuditor
    Day 28  screening_report_builder.py        -> ReportBuilder
    Day 30/31 optimization + edge-case handling -> DecisionEngine thresholds

Deliverables produced by running this file:
    1. Complete AI screening system   -> this module (importable API + CLI demo)
    2. Technical documentation        -> module/class docstrings (see below) +
                                          the companion Word report
    3. Live demo output               -> screening_live_demo_output.json
                                          (+ console output) from a real run
                                          against 10 synthetic candidates
    4. Screening AI evaluation report -> screening_evaluation_report.json
                                          (accuracy, fairness, latency metrics)

Architecture (see ARCHITECTURE.md diagram in the technical documentation)
---------------------------------------------------------------------------
    Resume text ─▶ ResumeParser ─▶ ParsedProfile
                                        │
                        ┌───────────────┼───────────────┐
                        ▼               ▼               ▼
                SemanticMatcher   ATSScorer      FairnessAuditor
                        │               │               │
                        └───────────────┴───────────────┘
                                        ▼
                                  DecisionEngine
                                        ▼
                                     Ranker
                                        ▼
                                 ReportBuilder ─▶ ScreeningAPI ─▶ JSON / dict

API design (used by ScreeningAPI, documented endpoint-by-endpoint below)
---------------------------------------------------------------------------
    POST /api/v1/screen            screen one candidate against a job
    POST /api/v1/screen/batch      screen many candidates, return ranked list
    GET  /api/v1/ranking           re-rank an already-screened batch
    GET  /api/v1/health            liveness/readiness probe

Usage
-----
    python ai_screening_system.py                       # run full live demo
    python ai_screening_system.py --outdir .             # choose output dir
    python ai_screening_system.py --no-figures           # skip matplotlib PNGs
    python ai_screening_system.py --seed 32              # change RNG seed

Only the standard library is required for the screening system itself.
matplotlib is optional and only used to render the evaluation figures.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__version__ = "1.0.0-final"

# =============================================================================
# 1. CONFIGURATION  (single source of truth for every tunable threshold)
# =============================================================================

CONFIG: Dict[str, Any] = {
    "scoring": {
        # ATS composite score weights (must sum to 1.0)
        "w_skills": 0.45,
        "w_experience": 0.20,
        "w_education": 0.15,
        "w_semantic": 0.20,
        "required_skill_weight": 2.0,   # a required skill counts double a preferred one
        "preferred_skill_weight": 1.0,
    },
    "decision": {
        # Day 30/31-derived 3-way band beats a single cut-off (fewer false rejects)
        "advance_threshold": 72.0,
        "review_threshold": 52.0,       # below this -> REJECT, between -> REVIEW
    },
    "education_levels": {
        "phd": 5, "doctorate": 5,
        "master": 4, "msc": 4, "mba": 4, "m.tech": 4, "postgraduate": 4,
        "bachelor": 3, "b.tech": 3, "bsc": 3, "b.e": 3, "undergraduate": 3,
        "diploma": 2,
        "high school": 1, "hsc": 1,
    },
    "fairness": {
        "bias_delta_flag": 5.0,         # points of drift between blind/unblind score -> flag
        "adverse_impact_floor": 0.80,   # EEOC four-fifths rule
    },
}

# Tokens that correlate with protected attributes but carry no job-relevant signal.
# The FairnessAuditor strips these before computing the "blind" score so scoring
# logic never has visibility into demographic proxies.
_PROTECTED_PROXY_PATTERNS = [
    r"\bhe\b", r"\bshe\b", r"\bhis\b", r"\bher\b", r"\bhim\b",
    r"\bmr\.?\b", r"\bmrs\.?\b", r"\bms\.?\b",
    r"\b(19|20)\d{2}\b(?=.{0,15}(born|dob|birth))",
    r"\b(male|female|non-binary)\b",
]


# =============================================================================
# 2. DOMAIN TYPES
# =============================================================================

@dataclass
class JobRequirement:
    """A job requisition as the screening system consumes it."""
    job_id: str
    title: str
    required_skills: List[str]
    preferred_skills: List[str]
    min_experience_years: float
    required_education: str          # key into CONFIG["education_levels"]
    domain_keywords: List[str]       # used for the semantic-overlap signal


@dataclass
class Candidate:
    """Raw candidate input. `protected_attributes` are NEVER passed to the
    scoring pipeline - they exist solely so the FairnessAuditor can measure
    outcome parity across groups after the fact (standard fairness-audit
    practice: measure on attributes the model never sees)."""
    candidate_id: str
    name: str
    resume_text: str
    protected_attributes: Dict[str, str] = field(default_factory=dict)
    expected_decision: Optional[str] = None   # ground-truth label, demo/eval only


@dataclass
class ParsedProfile:
    candidate_id: str
    skills_found: List[str]
    experience_years: float
    education_level: int
    education_label: str
    certifications: List[str]


@dataclass
class ScoreBreakdown:
    skills_score: float
    experience_score: float
    education_score: float
    semantic_score: float
    composite_score: float


@dataclass
class ScreeningResult:
    candidate_id: str
    name: str
    profile: ParsedProfile
    scores: ScoreBreakdown
    blind_composite_score: float
    bias_delta: float
    decision: str
    rationale: List[str]
    latency_ms: float


# =============================================================================
# 3. RESUME PARSER   (Day 10 + Day 11 successor)
# =============================================================================

class ResumeParser:
    """Rule-based information extraction from free-text resumes.

    In production this stage is the natural place to swap in an NER/LLM-based
    extractor; the rest of the pipeline only depends on the ParsedProfile
    contract, so the replacement is a drop-in change (documented in the
    hand-over notes).
    """

    _YEAR_PATTERNS = [
        re.compile(r"(\d+(?:\.\d+)?)\+?\s*years?\b", re.I),
    ]

    def __init__(self, skill_vocab: List[str], cert_vocab: Optional[List[str]] = None):
        self.skill_vocab = sorted(set(s.lower() for s in skill_vocab))
        self.cert_vocab = sorted(set((cert_vocab or []) ))

    def parse(self, candidate_id: str, text: str) -> ParsedProfile:
        low = text.lower()
        return ParsedProfile(
            candidate_id=candidate_id,
            skills_found=self._extract_skills(low),
            experience_years=self._extract_experience_years(low),
            education_level=self._extract_education_level(low)[0],
            education_label=self._extract_education_level(low)[1],
            certifications=self._extract_certifications(text),
        )

    def _extract_skills(self, low_text: str) -> List[str]:
        found = []
        for skill in self.skill_vocab:
            pattern = r"\b" + re.escape(skill) + r"\b"
            if re.search(pattern, low_text):
                found.append(skill)
        return found

    def _extract_experience_years(self, low_text: str) -> float:
        candidates: List[float] = []
        for pat in self._YEAR_PATTERNS:
            for m in pat.finditer(low_text):
                try:
                    candidates.append(float(m.group(1)))
                except ValueError:
                    continue
        # Guard against nonsense like "365 years" from unrelated numbers.
        plausible = [c for c in candidates if 0 <= c <= 45]
        return max(plausible) if plausible else 0.0

    def _extract_education_level(self, low_text: str) -> Tuple[int, str]:
        best_level, best_label = 0, "unknown"
        for label, level in CONFIG["education_levels"].items():
            if label in low_text and level > best_level:
                best_level, best_label = level, label
        return best_level, best_label

    def _extract_certifications(self, text: str) -> List[str]:
        found = []
        for cert in self.cert_vocab:
            if re.search(re.escape(cert), text, re.I):
                found.append(cert)
        return found


# =============================================================================
# 4. SEMANTIC MATCHER   (Day 12 successor)
# =============================================================================

class SemanticMatcher:
    """Lightweight lexical-overlap semantic signal (Jaccard over normalized
    tokens). This stands in for an embedding-similarity model (e.g. sentence
    transformers) in the production design - see the technical documentation
    for the swap-in point and its expected accuracy lift."""

    _STOPWORDS = {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
        "is", "are", "was", "were", "i", "we", "my", "our", "at", "as", "by",
    }

    @classmethod
    def _tokenize(cls, text: str) -> set:
        words = re.findall(r"[a-zA-Z][a-zA-Z+.#]{1,}", text.lower())
        return {w for w in words if w not in cls._STOPWORDS}

    def score(self, resume_text: str, domain_keywords: List[str]) -> float:
        resume_tokens = self._tokenize(resume_text)
        keyword_tokens = self._tokenize(" ".join(domain_keywords))
        if not keyword_tokens:
            return 0.0
        overlap = resume_tokens & keyword_tokens
        return len(overlap) / len(keyword_tokens)


# =============================================================================
# 5. ATS SCORING ENGINE   (Day 13 successor)
# =============================================================================

class ATSScorer:
    """Combines parsed-profile signals into a single 0-100 composite score
    using the weights in CONFIG['scoring']. All sub-scores are normalized to
    [0, 1] before weighting so the composite is always comparable across
    candidates and job requisitions."""

    def __init__(self, job: JobRequirement, matcher: SemanticMatcher):
        self.job = job
        self.matcher = matcher
        c = CONFIG["scoring"]
        total = c["w_skills"] + c["w_experience"] + c["w_education"] + c["w_semantic"]
        assert abs(total - 1.0) < 1e-6, "scoring weights must sum to 1.0"

    def score(self, profile: ParsedProfile, resume_text: str) -> ScoreBreakdown:
        c = CONFIG["scoring"]
        skills_score = self._skills_score(profile.skills_found)
        experience_score = self._experience_score(profile.experience_years)
        education_score = self._education_score(profile.education_level)
        semantic_score = self.matcher.score(resume_text, self.job.domain_keywords)

        composite = 100.0 * (
            c["w_skills"] * skills_score
            + c["w_experience"] * experience_score
            + c["w_education"] * education_score
            + c["w_semantic"] * semantic_score
        )
        return ScoreBreakdown(
            skills_score=round(skills_score, 4),
            experience_score=round(experience_score, 4),
            education_score=round(education_score, 4),
            semantic_score=round(semantic_score, 4),
            composite_score=round(composite, 2),
        )

    def _skills_score(self, found: List[str]) -> float:
        req_w = CONFIG["scoring"]["required_skill_weight"]
        pref_w = CONFIG["scoring"]["preferred_skill_weight"]
        found_set = set(found)
        req = set(s.lower() for s in self.job.required_skills)
        pref = set(s.lower() for s in self.job.preferred_skills)
        max_possible = req_w * len(req) + pref_w * len(pref)
        if max_possible == 0:
            return 0.0
        earned = req_w * len(found_set & req) + pref_w * len(found_set & pref)
        return min(1.0, earned / max_possible)

    def _experience_score(self, years: float) -> float:
        required = self.job.min_experience_years
        if required <= 0:
            return 1.0
        return min(1.0, years / required)

    def _education_score(self, level: int) -> float:
        required = CONFIG["education_levels"].get(self.job.required_education.lower(), 0)
        if required <= 0:
            return 1.0
        if level >= required:
            return 1.0
        return level / required


# =============================================================================
# 6. FAIRNESS AUDITOR   (Day 15 successor)
# =============================================================================

class FairnessAuditor:
    """Two responsibilities, kept deliberately separate:

    1. Per-candidate bias check: re-run the SAME scoring pipeline on a
       'blinded' resume (protected-attribute proxy tokens stripped) and
       compare to the original score. A large delta means the score is
       leaning on a demographic proxy rather than job-relevant content.

    2. Cohort-level parity: after decisions are made, compute the selection
       rate (share advanced) per protected group and the adverse-impact
       ratio (min group rate / max group rate) against the EEOC four-fifths
       rule floor of 0.80.
    """

    def __init__(self, parser: ResumeParser, scorer: ATSScorer):
        self.parser = parser
        self.scorer = scorer

    def blind_text(self, text: str) -> str:
        blinded = text
        for pat in _PROTECTED_PROXY_PATTERNS:
            blinded = re.sub(pat, "[REDACTED]", blinded, flags=re.I)
        return blinded

    def audit_candidate(self, candidate_id: str, resume_text: str) -> Tuple[float, ParsedProfile]:
        blinded = self.blind_text(resume_text)
        blind_profile = self.parser.parse(candidate_id, blinded)
        blind_scores = self.scorer.score(blind_profile, blinded)
        return blind_scores.composite_score, blind_profile

    @staticmethod
    def cohort_parity(results: List[ScreeningResult], attribute: str,
                       attributes_by_id: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
        by_group: Dict[str, List[ScreeningResult]] = {}
        for r in results:
            group = attributes_by_id.get(r.candidate_id, {}).get(attribute, "unknown")
            by_group.setdefault(group, []).append(r)

        rates = {}
        for group, group_results in by_group.items():
            advanced = sum(1 for r in group_results if r.decision == "ADVANCE")
            rates[group] = advanced / len(group_results) if group_results else 0.0

        max_rate = max(rates.values()) if rates else 0.0
        min_rate = min(rates.values()) if rates else 0.0
        air = (min_rate / max_rate) if max_rate > 0 else 1.0
        return {
            "attribute": attribute,
            "selection_rate_by_group": {g: round(v, 4) for g, v in rates.items()},
            "adverse_impact_ratio": round(air, 4),
            "passes_four_fifths_rule": air >= CONFIG["fairness"]["adverse_impact_floor"],
        }


# =============================================================================
# 7. DECISION ENGINE   (Day 30/31-tuned thresholds)
# =============================================================================

class DecisionEngine:
    """3-way decision band (ADVANCE / REVIEW / REJECT) instead of a single
    cut-off. The Day 30 optimization suite showed a single threshold trades
    false-rejects for false-accepts with no free lunch; the middle REVIEW
    band routes borderline candidates to a human instead of an auto-reject,
    which is what actually reduced the false-rejection rate."""

    @staticmethod
    def decide(composite_score: float) -> Tuple[str, List[str]]:
        d = CONFIG["decision"]
        rationale = []
        if composite_score >= d["advance_threshold"]:
            decision = "ADVANCE"
            rationale.append(f"Composite score {composite_score:.1f} >= advance threshold {d['advance_threshold']}")
        elif composite_score >= d["review_threshold"]:
            decision = "REVIEW"
            rationale.append(
                f"Composite score {composite_score:.1f} is between review "
                f"({d['review_threshold']}) and advance ({d['advance_threshold']}) thresholds"
            )
        else:
            decision = "REJECT"
            rationale.append(f"Composite score {composite_score:.1f} < review threshold {d['review_threshold']}")
        return decision, rationale


# =============================================================================
# 8. RANKER   (Day 14 successor)
# =============================================================================

class Ranker:
    """Ranks a screened batch and attaches a percentile. Ranking always uses
    the un-blinded composite score for ordering (it is the production score);
    the blind score exists only for the fairness audit, per FairnessAuditor.
    """

    @staticmethod
    def rank(results: List[ScreeningResult]) -> List[Dict[str, Any]]:
        ordered = sorted(results, key=lambda r: r.scores.composite_score, reverse=True)
        n = len(ordered)
        ranked = []
        for i, r in enumerate(ordered, start=1):
            percentile = round(100.0 * (n - i) / max(1, n - 1), 1) if n > 1 else 100.0
            ranked.append({"rank": i, "percentile": percentile, "candidate_id": r.candidate_id,
                            "name": r.name, "composite_score": r.scores.composite_score,
                            "decision": r.decision})
        return ranked


# =============================================================================
# 9. REPORT BUILDER   (Day 28 successor)
# =============================================================================

class ReportBuilder:
    @staticmethod
    def build(result: ScreeningResult) -> Dict[str, Any]:
        return {
            "candidate_id": result.candidate_id,
            "name": result.name,
            "parsed_profile": asdict(result.profile),
            "score_breakdown": asdict(result.scores),
            "fairness_audit": {
                "blind_composite_score": result.blind_composite_score,
                "bias_delta": result.bias_delta,
                "flagged_for_review": abs(result.bias_delta) >= CONFIG["fairness"]["bias_delta_flag"],
            },
            "decision": result.decision,
            "rationale": result.rationale,
            "latency_ms": result.latency_ms,
        }


# =============================================================================
# 10. SCREENING API   (production-facing surface)
# =============================================================================

class ScreeningAPI:
    """Public API surface of the finalized screening system.

    Each method below documents the REST endpoint it backs. A thin HTTP
    layer (FastAPI/Flask) in production would simply call these methods and
    serialize the return value as JSON - the methods themselves have no
    web-framework dependency so they are directly unit-testable.

    -------------------------------------------------------------------
    POST /api/v1/screen
        Request  : {"job": <JobRequirement fields>, "candidate": <Candidate fields>}
        Response : ReportBuilder.build() dict for one candidate
        Errors   : 400 if resume_text is empty

    POST /api/v1/screen/batch
        Request  : {"job": <JobRequirement fields>, "candidates": [<Candidate fields>, ...]}
        Response : {"job_id", "results": [report, ...], "ranking": [...]}

    GET /api/v1/ranking
        Request  : batch results already produced by /screen/batch
        Response : re-sorted ranking list (idempotent, no re-scoring)

    GET /api/v1/health
        Response : {"status": "ok", "version": __version__}
    -------------------------------------------------------------------
    """

    def __init__(self, job: JobRequirement, skill_vocab: List[str],
                 cert_vocab: Optional[List[str]] = None):
        self.job = job
        self.parser = ResumeParser(skill_vocab, cert_vocab)
        self.matcher = SemanticMatcher()
        self.scorer = ATSScorer(job, self.matcher)
        self.auditor = FairnessAuditor(self.parser, self.scorer)

    def health(self) -> Dict[str, Any]:
        return {"status": "ok", "version": __version__, "job_id": self.job.job_id}

    def screen(self, candidate: Candidate) -> Dict[str, Any]:
        if not candidate.resume_text.strip():
            return {"error": "resume_text is empty", "candidate_id": candidate.candidate_id}

        t0 = time.perf_counter()
        profile = self.parser.parse(candidate.candidate_id, candidate.resume_text)
        scores = self.scorer.score(profile, candidate.resume_text)
        blind_score, _ = self.auditor.audit_candidate(candidate.candidate_id, candidate.resume_text)
        bias_delta = round(scores.composite_score - blind_score, 2)
        decision, rationale = DecisionEngine.decide(scores.composite_score)
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        result = ScreeningResult(
            candidate_id=candidate.candidate_id, name=candidate.name, profile=profile,
            scores=scores, blind_composite_score=blind_score, bias_delta=bias_delta,
            decision=decision, rationale=rationale, latency_ms=latency_ms,
        )
        return ReportBuilder.build(result), result

    def screen_batch(self, candidates: List[Candidate]) -> Tuple[Dict[str, Any], List[ScreeningResult]]:
        reports, results = [], []
        for cand in candidates:
            report, result = self.screen(cand)
            reports.append(report)
            results.append(result)
        ranking = Ranker.rank(results)
        return {"job_id": self.job.job_id, "job_title": self.job.title,
                "candidate_count": len(candidates), "results": reports,
                "ranking": ranking}, results


# =============================================================================
# 11. EVALUATION ENGINE   ("Screening AI evaluation report")
# =============================================================================

class EvaluationEngine:
    """Computes the metrics that go into the Screening AI evaluation report:
    classification quality against hand-labeled ground truth, fairness
    parity across synthetic protected-attribute groups, and latency/
    throughput of the live demo run."""

    @staticmethod
    def classification_metrics(results: List[ScreeningResult],
                                candidates_by_id: Dict[str, Candidate]) -> Dict[str, Any]:
        # Binarize: ADVANCE == positive, {REVIEW, REJECT} == negative, matching
        # how the business treats the decision (auto-advance vs needs a human).
        tp = fp = tn = fn = 0
        per_label_rows = []
        for r in results:
            cand = candidates_by_id[r.candidate_id]
            expected = cand.expected_decision
            if expected is None:
                continue
            pred_positive = r.decision == "ADVANCE"
            true_positive = expected == "ADVANCE"
            if pred_positive and true_positive:
                tp += 1
            elif pred_positive and not true_positive:
                fp += 1
            elif not pred_positive and not true_positive:
                tn += 1
            else:
                fn += 1
            per_label_rows.append({"candidate_id": r.candidate_id, "expected": expected,
                                    "predicted": r.decision})

        total = tp + fp + tn + fn
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        accuracy = (tp + tn) / total if total else 0.0

        exact_matches = sum(1 for row in per_label_rows if row["expected"] == row["predicted"])
        exact_match_rate = exact_matches / len(per_label_rows) if per_label_rows else 0.0

        return {
            "n_labeled": total,
            "confusion_matrix": {"true_positive": tp, "false_positive": fp,
                                  "true_negative": tn, "false_negative": fn},
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy_binary_advance_vs_rest": round(accuracy, 4),
            "exact_3way_match_rate": round(exact_match_rate, 4),
            "per_candidate": per_label_rows,
        }

    @staticmethod
    def fairness_report(results: List[ScreeningResult], candidates: List[Candidate]) -> Dict[str, Any]:
        attributes_by_id = {c.candidate_id: c.protected_attributes for c in candidates}
        flagged = [r.candidate_id for r in results
                   if abs(r.bias_delta) >= CONFIG["fairness"]["bias_delta_flag"]]
        report = {
            "bias_delta_flag_threshold": CONFIG["fairness"]["bias_delta_flag"],
            "candidates_flagged_for_bias_review": flagged,
            "mean_bias_delta": round(statistics.fmean(r.bias_delta for r in results), 4) if results else 0.0,
            "parity_by_attribute": {},
        }
        attrs = set()
        for a in attributes_by_id.values():
            attrs.update(a.keys())
        for attribute in sorted(attrs):
            report["parity_by_attribute"][attribute] = FairnessAuditor.cohort_parity(
                results, attribute, attributes_by_id)
        return report

    @staticmethod
    def latency_report(results: List[ScreeningResult]) -> Dict[str, Any]:
        latencies = [r.latency_ms for r in results]
        if not latencies:
            return {}
        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1)
        return {
            "n_candidates": len(latencies),
            "mean_latency_ms": round(statistics.fmean(latencies), 4),
            "median_latency_ms": round(statistics.median(latencies), 4),
            "p95_latency_ms": round(sorted_lat[p95_idx], 4),
            "max_latency_ms": round(max(latencies), 4),
        }


# =============================================================================
# 12. DEMO DATA   (synthetic, deterministic - for the live demo + evaluation)
# =============================================================================

def build_demo_job() -> JobRequirement:
    return JobRequirement(
        job_id="JOB-DA-2032",
        title="Senior Data Analyst",
        required_skills=["sql", "python", "power bi", "excel", "statistics"],
        preferred_skills=["tableau", "aws", "machine learning", "airflow"],
        min_experience_years=4.0,
        required_education="bachelor",
        domain_keywords=["data analysis", "dashboard", "stakeholder", "reporting",
                          "etl", "kpi", "forecasting", "sql", "python"],
    )


def build_demo_candidates() -> List[Candidate]:
    """10 synthetic candidates spanning strong/borderline/weak matches, plus
    edge cases (career gap, overqualified, missing degree, keyword stuffing).
    protected_attributes are assigned independently of resume quality so the
    fairness audit's parity numbers are meaningful (not confounded)."""

    candidates = [
        Candidate(
            "C001", "Asha Menon",
            "Senior Data Analyst with 6 years experience in SQL, Python and Power BI. "
            "Bachelor of Technology in Computer Science. Built dashboards for stakeholder "
            "reporting and forecasting, led ETL pipeline redesign, strong statistics background. "
            "Familiar with Tableau and AWS.",
            protected_attributes={"gender": "female", "age_bracket": "30-40"},
            expected_decision="ADVANCE",
        ),
        Candidate(
            "C002", "Rahul Verma",
            "Data analyst, 5 years experience. Skilled in SQL, Excel, Power BI and statistics. "
            "Master of Science in Statistics. Delivered KPI dashboards and forecasting models "
            "for stakeholder reporting. He has also used Airflow for ETL orchestration.",
            protected_attributes={"gender": "male", "age_bracket": "30-40"},
            expected_decision="ADVANCE",
        ),
        Candidate(
            "C003", "Priya Nair",
            "3 years experience as a business analyst. SQL and Excel for reporting, some "
            "exposure to Python. Bachelor's degree in Commerce. Building stakeholder dashboards.",
            protected_attributes={"gender": "female", "age_bracket": "25-30"},
            expected_decision="REVIEW",
        ),
        Candidate(
            "C004", "Karthik Iyer",
            "Fresh graduate, Bachelor of Engineering. Internship experience with SQL and Python "
            "for a college project on data analysis and forecasting.",
            protected_attributes={"gender": "male", "age_bracket": "20-25"},
            expected_decision="REJECT",
        ),
        Candidate(
            "C005", "Meera Pillai",
            "8 years in analytics leadership. Expert in SQL, Python, Power BI, Tableau, AWS "
            "and machine learning. Master of Business Administration. Owns ETL, KPI reporting "
            "and forecasting for the whole analytics org, extensive stakeholder management.",
            protected_attributes={"gender": "female", "age_bracket": "40-50"},
            expected_decision="ADVANCE",
        ),
        Candidate(
            "C006", "Vikram Shah",
            "2 years of experience. Excel and basic SQL. Diploma in computer applications. "
            "No exposure to Python or Power BI yet, currently learning statistics.",
            protected_attributes={"gender": "male", "age_bracket": "20-25"},
            expected_decision="REJECT",
        ),
        Candidate(
            "C007", "Fatima Sheikh",
            "5 years experience, took a 1 year career break for caregiving, then returned as "
            "a data analyst. SQL, Python, Power BI, Excel, statistics all used on the job. "
            "Bachelor's in Statistics. Delivered ETL and forecasting dashboards for stakeholders.",
            protected_attributes={"gender": "female", "age_bracket": "30-40"},
            expected_decision="ADVANCE",
        ),
        Candidate(
            "C008", "Arjun Reddy",
            "sql sql sql python python power bi power bi excel excel statistics statistics "
            "data analysis data analysis dashboard dashboard stakeholder stakeholder reporting "
            "reporting. 1 year experience. No degree listed.",
            protected_attributes={"gender": "male", "age_bracket": "20-25"},
            expected_decision="REJECT",
        ),
        Candidate(
            "C009", "Divya Krishnan",
            "4 years experience as a data analyst. SQL, Python, Excel, statistics used daily. "
            "Bachelor of Science. Built stakeholder reporting dashboards and simple forecasting "
            "models; learning Power BI currently, mostly used Excel for visualization so far.",
            protected_attributes={"gender": "female", "age_bracket": "25-30"},
            expected_decision="REVIEW",
        ),
        Candidate(
            "C010", "Sanjay Gupta",
            "12 years experience, mostly as a Java backend engineer, no analytics background, "
            "no SQL, no Python, no reporting or dashboard work. Bachelor's in Computer Science.",
            protected_attributes={"gender": "male", "age_bracket": "40-50"},
            expected_decision="REJECT",
        ),
    ]
    return candidates


CERT_VOCAB = ["PMP", "AWS Certified", "Tableau Desktop Specialist", "Six Sigma"]



# =============================================================================
# 14. CLI / LIVE DEMO RUNNER
# =============================================================================

def run_live_demo(seed: int = 32) -> Tuple[Dict[str, Any], Dict[str, Any], List[Candidate], List[ScreeningResult]]:
    random.seed(seed)
    job = build_demo_job()
    candidates = build_demo_candidates()
    skill_vocab = sorted(set(job.required_skills) | set(job.preferred_skills))

    api = ScreeningAPI(job, skill_vocab, CERT_VOCAB)

    assert api.health()["status"] == "ok"

    batch_report, results = api.screen_batch(candidates)

    candidates_by_id = {c.candidate_id: c for c in candidates}
    eval_report = {
        "job": asdict(job),
        "classification": EvaluationEngine.classification_metrics(results, candidates_by_id),
        "fairness": EvaluationEngine.fairness_report(results, candidates),
        "latency": EvaluationEngine.latency_report(results),
        "generated_with_seed": seed,
        "system_version": __version__,
    }
    return batch_report, eval_report, candidates, results


def _print_summary(batch_report: Dict[str, Any], eval_report: Dict[str, Any]) -> None:
    print("=" * 78)
    print(f"AI SCREENING SYSTEM - LIVE DEMO  (job: {batch_report['job_title']}, "
          f"{batch_report['candidate_count']} candidates)")
    print("=" * 78)
    print(f"{'Rank':<5}{'Candidate':<16}{'Score':<8}{'Decision':<10}{'Percentile'}")
    for r in batch_report["ranking"]:
        print(f"{r['rank']:<5}{r['name']:<16}{r['composite_score']:<8}{r['decision']:<10}{r['percentile']}")
    print("-" * 78)
    cls = eval_report["classification"]
    print(f"Evaluation vs ground truth  ->  precision={cls['precision']}  recall={cls['recall']}  "
          f"f1={cls['f1_score']}  3-way exact match={cls['exact_3way_match_rate']}")
    fr = eval_report["fairness"]
    print(f"Fairness  ->  mean bias delta={fr['mean_bias_delta']}  "
          f"flagged={fr['candidates_flagged_for_bias_review'] or 'none'}")
    for attr, data in fr["parity_by_attribute"].items():
        print(f"    parity[{attr}]  AIR={data['adverse_impact_ratio']}  "
              f"passes 4/5ths={data['passes_four_fifths_rule']}")
    lat = eval_report["latency"]
    if lat:
        print(f"Latency   ->  mean={lat['mean_latency_ms']}ms  p95={lat['p95_latency_ms']}ms  "
              f"max={lat['max_latency_ms']}ms")
    print("=" * 78)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "data" / "screening_ai_data" / "day_32"))
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    batch_report, eval_report, candidates, results = run_live_demo(seed=args.seed)

    demo_path = outdir / "screening_live_demo_output.json"
    demo_path.write_text(json.dumps(batch_report, indent=2), encoding="utf-8")

    eval_path = outdir / "screening_evaluation_report.json"
    eval_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    _print_summary(batch_report, eval_report)
    print(f"\nWrote: {demo_path}")
    print(f"Wrote: {eval_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
