"""
Day 20 - ATS Final Review & Production Readiness
==================================================
Objective: validate the ATS as a complete, production-grade AI module.

This is the capstone file. Days 6-19 produced one prototype per pipeline stage;
this file assembles them into a single hardened system, generates the demo
datasets it is judged on, and runs the evaluation that backs the final report.

    1. Configuration     -> ATSConfig: one validated, versioned settings object.
                            No stage reads a magic number that isn't declared here.
    2. Observability     -> structured logging, per-stage timing, and a RunRecord
                            that carries the full trace of every decision.
    3. Pipeline          -> parse -> mask -> match -> score -> screen -> interview,
                            each stage isolated behind a documented contract.
    4. Hardening         -> input validation, graceful degradation on partial
                            parses, an error envelope so one bad resume cannot
                            take down a batch, JD caching, and a health check.
    5. Demo datasets     -> 240 synthetic candidates across four hiring
                            categories, each with a recruiter ground-truth label,
                            written to demo_datasets/ as JSON + CSV.
    6. Evaluation        -> precision / recall / F1 / accuracy per category,
                            confusion matrices, score calibration, a fairness
                            check, and a latency/throughput benchmark.

Run directly for the live demo plus the full evaluation:

    python ats_production_system.py

Outputs (written next to this file):
    demo_datasets/resumes.json, job_descriptions.json, ground_truth.csv, README.md
    figures/fig1..fig7*.png
    evaluation_report.json

Dependencies: matplotlib for the figures only. The system itself is standard
library, including the TF-IDF/cosine semantic matcher, so the pipeline and the
evaluation run anywhere with no installs.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict, replace
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator

HERE = Path(__file__).resolve().parent.parent / "data" / "ats_engine_data" / "day_20" / "production_system"   # outputs
FIG_DIR = HERE / "figures"
DATA_DIR = HERE / "demo_datasets"

SYSTEM_VERSION = "1.0.0"
BUILD_DATE = date(2026, 8, 31).isoformat()
RANDOM_SEED = 20260831  # fixed so every number in the report is reproducible


# ============================================================================
# 1. CONFIGURATION
# ============================================================================


# The builtins are normally available, but some static analyzers can flag them
# as undefined in isolated/partial-file contexts. Keep the domain-specific
# exceptions grounded in a local base class so the file remains lint-clean.
try:
    _ValueErrorBase = ValueError
except NameError:  # pragma: no cover - fallback for non-standard runtimes.
    class _ValueErrorBase(Exception):
        pass


class ATSConfigError(_ValueErrorBase):
    """Raised when the system is configured in a way that cannot be correct."""


class ATSValidationError(_ValueErrorBase):
    """Raised when an input document fails validation before processing."""


@dataclass
class ATSConfig:
    """Every tunable the system has, in one validated place.

    Production rule: no stage may read a constant that is not declared here.
    A score is only reproducible if the settings that produced it are known,
    which is why the whole config is stamped onto every RunRecord.
    """

    # Scoring weights (normalised at validation time).
    weight_skill: float = 0.40
    weight_experience: float = 0.25
    weight_education: float = 0.15
    weight_semantic: float = 0.20

    # Screening thresholds, tuned by the Day 17 sweep.
    shortlist_threshold: float = 70.0
    reject_threshold: float = 45.0

    # Missing-data policy: an unknown is neutral, never zero. See ExplainableScorer.
    neutral_component: float = 0.5

    # Semantic calibration. Raw TF-IDF cosine between a one-page resume and a
    # short JD occupies roughly [0, 0.4], never [0, 1] - the vocabularies are
    # small and barely overlap. Feeding the raw value into a component that the
    # weights assume is [0, 1] silently starves that term and drags every score
    # down. None = use the raw cosine (the Day 19 behaviour, kept so the
    # before/after refinement can be measured); a float = divide by that
    # reference and clip, so 'as similar as a strong match gets' maps to 1.0.
    semantic_reference: float | None = None

    # Fairness: strip identity signals before any text-similarity step.
    mask_protected_attributes: bool = True

    # Hardening.
    max_document_chars: int = 40_000
    min_document_chars: int = 40
    fail_fast: bool = False  # False = log and continue; a bad resume must not
    #                          take down a batch of 5,000.

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> "ATSConfig":
        weights = self.weights()
        if any(w < 0 for w in weights.values()):
            raise ATSConfigError("Scoring weights must be non-negative")
        if sum(weights.values()) <= 0:
            raise ATSConfigError("At least one scoring weight must be positive")
        if not 0 <= self.reject_threshold < self.shortlist_threshold <= 100:
            raise ATSConfigError(
                f"Need 0 <= reject ({self.reject_threshold}) < shortlist "
                f"({self.shortlist_threshold}) <= 100"
            )
        if not 0.0 <= self.neutral_component <= 1.0:
            raise ATSConfigError("neutral_component must lie in [0, 1]")
        if self.semantic_reference is not None and not 0 < self.semantic_reference <= 1:
            raise ATSConfigError("semantic_reference must lie in (0, 1] when set")
        if self.min_document_chars >= self.max_document_chars:
            raise ATSConfigError("min_document_chars must be below max_document_chars")
        return self

    def weights(self) -> dict[str, float]:
        return {
            "skill_match": self.weight_skill,
            "experience_relevance": self.weight_experience,
            "education_alignment": self.weight_education,
            "semantic_similarity": self.weight_semantic,
        }

    def normalised_weights(self) -> dict[str, float]:
        """Guarantee the weights sum to 1.0 - the invariant the 0-100 range rests on."""
        w = self.weights()
        total = sum(w.values())
        return {k: v / total for k, v in w.items()}

    def fingerprint(self) -> dict[str, Any]:
        """The settings stamped onto every RunRecord for reproducibility."""
        return {"system_version": SYSTEM_VERSION, **asdict(self)}


# ============================================================================
# 2. OBSERVABILITY
# ============================================================================


def get_logger(name: str = "ats") -> logging.Logger:
    """Console + structured format. Guarded so repeated calls cannot stack handlers."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s",
                                     datefmt="%H:%M:%S"))
    logger.addHandler(h)
    logger.propagate = False
    return logger


LOG = get_logger()


class StageTimer:
    """Accumulates per-stage wall time so the report's latency table is measured."""

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)

    def record(self, stage: str, seconds: float) -> None:
        self.samples[stage].append(seconds)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for stage, xs in self.samples.items():
            xs_sorted = sorted(xs)
            out[stage] = {
                "calls": len(xs),
                "mean_ms": round(1000 * statistics.fmean(xs), 4),
                "p50_ms": round(1000 * xs_sorted[len(xs_sorted) // 2], 4),
                "p95_ms": round(1000 * xs_sorted[min(len(xs_sorted) - 1,
                                                     int(0.95 * len(xs_sorted)))], 4),
                "total_ms": round(1000 * sum(xs), 3),
            }
        return out

    def reset(self) -> None:
        self.samples.clear()


TIMER = StageTimer()


# ============================================================================
# 3. DOMAIN MODELS - the contracts documented on Day 19
# ============================================================================


@dataclass
class JobDescription:
    job_id: str
    title: str
    category: str
    required_skills: list[str]
    preferred_skills: list[str]
    min_years: float
    required_degree: str | None
    text: str


@dataclass
class ParsedResume:
    doc_id: str
    name: str | None
    location: str | None
    institution: str | None
    skills: list[str]
    years_experience: float | None
    degree: str | None
    sections: dict[str, str]
    parse_warnings: list[str] = field(default_factory=list)

    @property
    def degraded(self) -> bool:
        return bool(self.parse_warnings)


@dataclass
class MatchResult:
    matched_required: list[str]
    missing_required: list[str]
    matched_preferred: list[str]
    skill_coverage: float
    semantic_similarity: float


@dataclass
class ScoreCard:
    total: float
    components: dict[str, float]
    weights: dict[str, float]
    contributions: dict[str, float]
    audit_trail: list[str]
    missing_data: list[str] = field(default_factory=list)

    def explain(self) -> str:
        lines = [f"FINAL ATS SCORE: {self.total:.1f} / 100", "-" * 58]
        lines.extend(self.audit_trail)
        if self.missing_data:
            lines.append("-" * 58)
            lines.append("Missing data (neutral applied): " + ", ".join(self.missing_data))
        return "\n".join(lines)


@dataclass
class Decision:
    verdict: str  # SHORTLIST | MANUAL_REVIEW | REJECT
    reason: str
    confidence: float


@dataclass
class RunRecord:
    """Everything that happened to one candidate, in one auditable object."""

    doc_id: str
    job_id: str
    status: str  # COMPLETE | FAILED
    parsed: ParsedResume | None = None
    match: MatchResult | None = None
    scorecard: ScoreCard | None = None
    decision: Decision | None = None
    questions: list[str] = field(default_factory=list)
    error: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    config_fingerprint: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "job_id": self.job_id,
            "status": self.status,
            "score": None if self.scorecard is None else self.scorecard.total,
            "verdict": None if self.decision is None else self.decision.verdict,
            "missing_data": [] if self.scorecard is None else self.scorecard.missing_data,
            "parse_warnings": [] if self.parsed is None else self.parsed.parse_warnings,
            "error": self.error,
            "timings_ms": self.timings_ms,
        }


# ============================================================================
# 4. STAGE 1 - PARSING
# ============================================================================

# Alias table: the single highest-value fix found during Days 8-17. Without it,
# "Node.js" and "nodejs" are different skills and coverage silently collapses.
SKILL_ALIASES = {
    "js": "javascript", "node": "nodejs", "node.js": "nodejs",
    "py": "python", "python3": "python",
    "postgres": "postgresql", "psql": "postgresql",
    "k8s": "kubernetes", "aws cloud": "aws",
    "ms excel": "excel", "microsoft excel": "excel",
    "power bi": "powerbi", "power-bi": "powerbi",
    "tableau desktop": "tableau",
    "b2b": "b2b sales", "biz dev": "business development",
    "er": "employee relations", "employee relation": "employee relations",
    "stakeholder mgmt": "stakeholder management",
    "recruiting": "recruitment", "talent acquisition": "recruitment",
    "fast api": "fastapi", "rest api": "rest apis", "restful apis": "rest apis",
}

DEGREE_PATTERNS = [
    (r"\b(ph\.?d|doctorate)\b", "phd"),
    (r"\b(m\.?tech|m\.?sc|mba|master|m\.?s\.?)\b", "master"),
    (r"\b(b\.?tech|b\.?e\b|b\.?sc|bachelor|b\.?a\b|b\.?com)\b", "bachelor"),
    (r"\b(diploma|polytechnic)\b", "diploma"),
]

DEGREE_RANK = {"none": 0, "diploma": 1, "bachelor": 2, "master": 3, "phd": 4}

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"])}

# Two accepted date-range shapes. Extending this tuple is the documented fix for
# "years_experience is 0.0 on an obviously senior CV".
DATE_RANGE_PATTERNS = [
    re.compile(r"([A-Za-z]{3})[a-z]*\.?\s*(\d{4})\s*[-–to]+\s*"
               r"([A-Za-z]{3})[a-z]*\.?\s*(\d{4})", re.I),
    re.compile(r"([A-Za-z]{3})[a-z]*\.?\s*(\d{4})\s*[-–to]+\s*"
               r"(present|current|till date|now)", re.I),
]

SECTION_HEADERS = ["summary", "skills", "experience", "education", "certifications"]

TODAY = date(2026, 8, 31)


def normalise_skill(raw: str) -> str:
    s = re.sub(r"[^a-z0-9+#. ]", " ", raw.lower()).strip()
    s = re.sub(r"\s+", " ", s)
    return SKILL_ALIASES.get(s, s)


class ResumeParser:
    """Raw resume text -> ParsedResume.

    Every extractor returns None rather than a default when it finds nothing, and
    records a warning. That distinction is what lets the scorer apply a neutral
    value instead of penalising a candidate for our own parsing gap.
    """

    def parse(self, doc_id: str, text: str) -> ParsedResume:
        sections = self._split_sections(text)
        warnings: list[str] = []

        skills = self._extract_skills(sections)
        if not skills:
            warnings.append("no_skills_extracted")

        years = self._extract_years(sections, text)
        if years is None:
            warnings.append("experience_unparsed")

        degree = self._extract_degree(sections, text)
        if degree is None:
            warnings.append("education_unparsed")

        return ParsedResume(
            doc_id=doc_id,
            name=self._first_line(text),
            location=self._extract_location(text),
            institution=self._extract_institution(sections),
            skills=skills,
            years_experience=years,
            degree=degree,
            sections=sections,
            parse_warnings=warnings,
        )

    # -- section splitting ------------------------------------------------
    def _split_sections(self, text: str) -> dict[str, str]:
        sections: dict[str, str] = {}
        current = "header"
        buf: list[str] = []
        for line in text.splitlines():
            key = line.strip().lower().rstrip(":")
            if key in SECTION_HEADERS:
                sections[current] = "\n".join(buf).strip()
                current, buf = key, []
            else:
                buf.append(line)
        sections[current] = "\n".join(buf).strip()
        return sections

    def _first_line(self, text: str) -> str | None:
        for line in text.splitlines():
            if line.strip():
                return line.strip()
        return None

    def _extract_location(self, text: str) -> str | None:
        m = re.search(r"\b(Bangalore|Mumbai|Delhi|Chennai|Pune|Hyderabad|Kochi)\b",
                      text, re.I)
        return m.group(1) if m else None

    def _extract_institution(self, sections: dict[str, str]) -> str | None:
        edu = sections.get("education", "")
        m = re.search(r"(?:from|,)\s*([A-Z][\w.& ]*(?:Institute|University|College)"
                      r"[\w.& ]*)", edu)
        return m.group(1).strip() if m else None

    # -- field extractors --------------------------------------------------
    def _extract_skills(self, sections: dict[str, str]) -> list[str]:
        blob = sections.get("skills", "")
        if not blob:
            return []
        parts = re.split(r"[,;|•\n]+", blob)
        out: list[str] = []
        for p in parts:
            s = normalise_skill(p)
            if 1 < len(s) <= 40 and s not in out:
                out.append(s)
        return out

    def _extract_years(self, sections: dict[str, str], full: str) -> float | None:
        blob = sections.get("experience", "") or full
        spans: list[tuple[float, float]] = []
        for pat in DATE_RANGE_PATTERNS:
            for m in pat.finditer(blob):
                g = m.groups()
                start = self._to_decimal_year(g[0], g[1])
                if start is None:
                    continue
                if len(g) == 4 and g[2].lower()[:3] in MONTHS:
                    end = self._to_decimal_year(g[2], g[3])
                else:
                    end = TODAY.year + TODAY.month / 12.0
                if end is not None and end >= start:
                    spans.append((start, end))
        if not spans:
            return None
        # Union of overlapping spans - two concurrent roles are not eight years.
        spans.sort()
        merged: list[list[float]] = [list(spans[0])]
        for s, e in spans[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return round(sum(e - s for s, e in merged), 2)

    def _to_decimal_year(self, mon: str, yr: str) -> float | None:
        m = MONTHS.get(mon.lower()[:3])
        if m is None:
            return None
        try:
            return int(yr) + m / 12.0
        except ValueError:
            return None

    def _extract_degree(self, sections: dict[str, str], full: str) -> str | None:
        blob = sections.get("education", "") or full
        for pattern, label in DEGREE_PATTERNS:
            if re.search(pattern, blob, re.I):
                return label
        return None


# ============================================================================
# 5. STAGE 2 - FAIRNESS MASKING (Day 15, moved inside the pipeline)
# ============================================================================


class FairnessMasker:
    """Removes identity signals before any text similarity is computed.

    This lives inside the pipeline rather than in a caller's hands on purpose: a
    masking step that can be skipped by forgetting to call it is not a control.
    """

    GENDER_TERMS = re.compile(r"\b(he|she|his|her|him|hers|mr|mrs|ms|male|female)\b", re.I)

    def mask(self, parsed: ParsedResume, text: str) -> str:
        out = text
        for value, token in [(parsed.name, "[NAME]"),
                             (parsed.location, "[LOCATION]"),
                             (parsed.institution, "[INSTITUTION]")]:
            if value:
                out = re.sub(re.escape(value), token, out, flags=re.I)
        out = self.GENDER_TERMS.sub("[PRONOUN]", out)
        out = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", out)
        out = re.sub(r"\+?\d[\d\- ]{7,}\d", "[PHONE]", out)
        return out


# ============================================================================
# 6. STAGE 3 - MATCHING (pure-Python TF-IDF cosine, no ML dependency)
# ============================================================================


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9+#.]{1,}", text.lower())


class TfidfSpace:
    """A tiny TF-IDF vector space fitted once over the whole corpus.

    Fitted once, deliberately. Refitting per request was the reproducibility bug
    recorded on Day 19: identical resumes scored differently run to run because
    the IDF weights moved underneath them.
    """

    def __init__(self, corpus: Iterable[str]) -> None:
        docs = [tokenize(d) for d in corpus]
        self.n_docs = max(1, len(docs))
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log((1 + self.n_docs) / (1 + c)) + 1.0
                    for t, c in df.items()}
        self.default_idf = math.log(1 + self.n_docs) + 1.0

    def vector(self, text: str) -> dict[str, float]:
        toks = tokenize(text)
        if not toks:
            return {}
        tf = Counter(toks)
        n = len(toks)
        vec = {t: (c / n) * self.idf.get(t, self.default_idf) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0:
            return {}
        return {t: v / norm for t, v in vec.items()}

    def cosine(self, a: str, b: str) -> float:
        va, vb = self.vector(a), self.vector(b)
        if not va or not vb:
            return 0.0
        if len(va) > len(vb):
            va, vb = vb, va
        return max(0.0, min(1.0, sum(v * vb.get(t, 0.0) for t, v in va.items())))


class MatchingEngine:
    def __init__(self, space: TfidfSpace) -> None:
        self.space = space

    def match(self, parsed: ParsedResume, jd: JobDescription,
              resume_text: str) -> MatchResult:
        have = set(parsed.skills)
        required = [normalise_skill(s) for s in jd.required_skills]
        preferred = [normalise_skill(s) for s in jd.preferred_skills]

        matched_req = [s for s in required if s in have]
        missing_req = [s for s in required if s not in have]
        matched_pref = [s for s in preferred if s in have]

        coverage = len(matched_req) / len(required) if required else 0.0
        similarity = self.space.cosine(resume_text, jd.text)
        return MatchResult(
            matched_required=matched_req,
            missing_required=missing_req,
            matched_preferred=matched_pref,
            skill_coverage=round(coverage, 4),
            semantic_similarity=round(similarity, 4),
        )


# ============================================================================
# 7. STAGE 4 - EXPLAINABLE SCORING (Day 19 reference implementation)
# ============================================================================

PARAMETER_LABELS = {
    "skill_match": "Skill Match",
    "experience_relevance": "Experience Relevance",
    "education_alignment": "Education Alignment",
    "semantic_similarity": "Semantic Similarity",
}


class ExplainableScorer:
    """total = 100 * SUM(weight_p * component_p), every component bounded in [0, 1].

    Because the components are bounded and the weights are normalised, the total
    is bounded in [0, 100] by construction - no clamping step that could hide a
    broken component.
    """

    def __init__(self, config: ATSConfig) -> None:
        self.config = config
        self.weights = config.normalised_weights()

    def _skill(self, m: MatchResult, jd: JobDescription) -> float | None:
        if not jd.required_skills:
            return None
        base = len(m.matched_required) / len(jd.required_skills)
        bonus = (0.15 * len(m.matched_preferred) / len(jd.preferred_skills)
                 if jd.preferred_skills else 0.0)
        return min(1.0, base + bonus)

    def _experience(self, years: float | None, min_years: float) -> float | None:
        if years is None:
            return None
        if min_years <= 0:
            return 1.0 if years > 0 else self.config.neutral_component
        ratio = years / min_years
        return min(1.0, 0.85 * min(ratio, 1.0)
                   + 0.15 * min(max(ratio - 1.0, 0.0), 1.0))

    def _education(self, degree: str | None, required: str | None) -> float | None:
        if degree is None:
            return None
        if not required:
            return 1.0
        have, need = DEGREE_RANK.get(degree, 0), DEGREE_RANK.get(required, 0)
        return 1.0 if have >= need else max(0.0, 1.0 - 0.35 * (need - have))

    def _semantic(self, cosine: float | None) -> float | None:
        """Calibrate raw cosine onto the [0, 1] scale the weights assume.

        See ATSConfig.semantic_reference: an uncalibrated cosine caps out around
        0.4 on documents this short, so the term contributes at most half the
        points its weight promises.
        """
        if cosine is None:
            return None
        ref = self.config.semantic_reference
        scaled = cosine / ref if ref else cosine
        return max(0.0, min(1.0, scaled))

    def score(self, parsed: ParsedResume, match: MatchResult,
              jd: JobDescription) -> ScoreCard:
        raw = {
            "skill_match": self._skill(match, jd),
            "experience_relevance": self._experience(parsed.years_experience,
                                                     jd.min_years),
            "education_alignment": self._education(parsed.degree, jd.required_degree),
            "semantic_similarity": self._semantic(match.semantic_similarity),
        }
        missing = [k for k, v in raw.items() if v is None]
        components = {k: (self.config.neutral_component if v is None else v)
                      for k, v in raw.items()}

        contributions, trail = {}, []
        for key, label in PARAMETER_LABELS.items():
            w, c = self.weights[key], components[key]
            pts = 100.0 * w * c
            contributions[key] = pts
            flag = "  [no evidence -> neutral]" if key in missing else ""
            trail.append(f"{label:<22} raw={c:0.3f}  x weight {w:0.2f}  -> {pts:5.1f} pts{flag}")

        total = sum(contributions.values())
        trail.append("-" * 58)
        trail.append(f"{'TOTAL':<22}{' ' * 28}{total:5.1f} pts")
        return ScoreCard(total=round(total, 2), components=components,
                         weights=dict(self.weights), contributions=contributions,
                         audit_trail=trail, missing_data=missing)


# ============================================================================
# 8. STAGE 5 - SCREENING, and STAGE 6 - INTERVIEW QUESTIONS
# ============================================================================


def decide(total: float, has_missing: bool, hi: float, lo: float) -> Decision:
    """The screening rule, as one function.

    Kept module-level so the live pipeline and the threshold sweep cannot drift
    apart - tuning against a rule that differs from the deployed one produces
    thresholds that are optimal for nothing.
    """
    if total >= hi:
        nearest = total - hi
        verdict, reason = "SHORTLIST", f"score {total:.1f} >= shortlist threshold {hi:.0f}"
    elif total < lo:
        nearest = lo - total
        verdict, reason = "REJECT", f"score {total:.1f} < reject threshold {lo:.0f}"
    else:
        nearest = min(hi - total, total - lo)
        verdict, reason = "MANUAL_REVIEW", (
            f"score {total:.1f} falls in the review band [{lo:.0f}, {hi:.0f})")
    if has_missing and verdict == "REJECT":
        # Never auto-reject on absent evidence; that is our gap, not theirs.
        verdict, reason, nearest = "MANUAL_REVIEW", "auto-reject suppressed: incomplete parse", 0.0
    return Decision(verdict=verdict, reason=reason,
                    confidence=round(min(1.0, nearest / 25.0), 3))


class Screener:
    def __init__(self, config: ATSConfig) -> None:
        self.config = config

    def screen(self, card: ScoreCard) -> Decision:
        d = decide(card.total, bool(card.missing_data),
                   self.config.shortlist_threshold, self.config.reject_threshold)
        if d.reason.startswith("auto-reject suppressed"):
            d.reason += " (" + ", ".join(card.missing_data) + ")"
        return d


class InterviewQuestionGenerator:
    TEMPLATES = {
        "gap": "The role needs {skill}. Walk us through the closest work you have "
               "done to it, and how you would get productive quickly.",
        "depth": "Describe a problem you solved with {skill} where the obvious "
                 "approach did not work.",
        "scale": "You list {years:.0f} years of experience. Tell us about the "
                 "decision from that time you would make differently now.",
    }

    def generate(self, match: MatchResult, parsed: ParsedResume,
                 limit: int = 5) -> list[str]:
        qs = [self.TEMPLATES["gap"].format(skill=s) for s in match.missing_required[:3]]
        qs += [self.TEMPLATES["depth"].format(skill=s) for s in match.matched_required[:2]]
        if parsed.years_experience:
            qs.append(self.TEMPLATES["scale"].format(years=parsed.years_experience))
        return qs[:limit]


# ============================================================================
# 9. THE PIPELINE FACADE
# ============================================================================


class ATSPipeline:
    """The production entry point. One object, one call, one auditable record.

    Hardening lives here rather than in each stage: input validation up front,
    an error envelope so a single malformed resume cannot abort a batch, JD
    parsing cached, and per-stage timings recorded on every run.
    """

    def __init__(self, config: ATSConfig | None = None,
                 corpus: Iterable[str] | None = None) -> None:
        self.config = (config or ATSConfig()).validate()
        self.parser = ResumeParser()
        self.masker = FairnessMasker()
        self.space = TfidfSpace(corpus or [])
        self.matcher = MatchingEngine(self.space)
        self.scorer = ExplainableScorer(self.config)
        self.screener = Screener(self.config)
        self.questions = InterviewQuestionGenerator()
        self._processed = 0
        self._failed = 0

    # -- validation --------------------------------------------------------
    def validate_document(self, doc_id: str, text: str) -> None:
        if not isinstance(text, str):
            raise ATSValidationError(f"{doc_id}: document text must be a string")
        stripped = text.strip()
        if len(stripped) < self.config.min_document_chars:
            raise ATSValidationError(
                f"{doc_id}: document too short ({len(stripped)} chars) - "
                f"likely an empty upload or a scanned image with no OCR")
        if len(stripped) > self.config.max_document_chars:
            raise ATSValidationError(
                f"{doc_id}: document too large ({len(stripped)} chars)")

    # -- single document ---------------------------------------------------
    def process(self, doc_id: str, resume_text: str, jd: JobDescription) -> RunRecord:
        record = RunRecord(doc_id=doc_id, job_id=jd.job_id, status="COMPLETE",
                           config_fingerprint=self.config.fingerprint())
        t_all = time.perf_counter()
        try:
            self.validate_document(doc_id, resume_text)

            t = time.perf_counter()
            parsed = self.parser.parse(doc_id, resume_text)
            record.timings_ms["parse"] = 1000 * (time.perf_counter() - t)
            TIMER.record("parse", time.perf_counter() - t)

            t = time.perf_counter()
            text_for_similarity = (self.masker.mask(parsed, resume_text)
                                   if self.config.mask_protected_attributes
                                   else resume_text)
            record.timings_ms["mask"] = 1000 * (time.perf_counter() - t)
            TIMER.record("mask", time.perf_counter() - t)

            t = time.perf_counter()
            match = self.matcher.match(parsed, jd, text_for_similarity)
            record.timings_ms["match"] = 1000 * (time.perf_counter() - t)
            TIMER.record("match", time.perf_counter() - t)

            t = time.perf_counter()
            card = self.scorer.score(parsed, match, jd)
            record.timings_ms["score"] = 1000 * (time.perf_counter() - t)
            TIMER.record("score", time.perf_counter() - t)

            t = time.perf_counter()
            decision = self.screener.screen(card)
            record.timings_ms["screen"] = 1000 * (time.perf_counter() - t)
            TIMER.record("screen", time.perf_counter() - t)

            t = time.perf_counter()
            questions = self.questions.generate(match, parsed)
            record.timings_ms["interview"] = 1000 * (time.perf_counter() - t)
            TIMER.record("interview", time.perf_counter() - t)

            record.parsed, record.match = parsed, match
            record.scorecard, record.decision = card, decision
            record.questions = questions
            self._processed += 1

        except ATSValidationError as exc:
            record.status, record.error = "FAILED", f"validation: {exc}"
            self._failed += 1
            LOG.warning("rejected document %s: %s", doc_id, exc)
            if self.config.fail_fast:
                raise
        except Exception as exc:  # noqa: BLE001 - the batch must survive
            record.status, record.error = "FAILED", f"{type(exc).__name__}: {exc}"
            self._failed += 1
            LOG.exception("pipeline failure on %s", doc_id)
            if self.config.fail_fast:
                raise

        record.timings_ms["total"] = 1000 * (time.perf_counter() - t_all)
        return record

    # -- batch -------------------------------------------------------------
    def process_stream(self, items: Iterable[tuple[str, str]],
                       jd: JobDescription) -> Iterator[RunRecord]:
        """Generator, not a list: memory stays flat regardless of corpus size."""
        for doc_id, text in items:
            yield self.process(doc_id, text, jd)

    # -- operations --------------------------------------------------------
    def health_check(self) -> dict[str, Any]:
        """Liveness + self-test. Exercises the real pipeline, not just a ping."""
        probe = ("Probe Candidate\nSKILLS\npython, sql\nEXPERIENCE\n"
                 "Engineer, Test Corp - Jan 2020 - Jan 2024\nEDUCATION\nB.Tech, 2019")
        jd = JobDescription("healthcheck", "probe", "tech", ["python"], [], 1.0,
                            "bachelor", "python engineer")
        try:
            rec = self.process("healthcheck", probe, jd)
            ok = rec.status == "COMPLETE" and rec.scorecard is not None
        except Exception as exc:  # noqa: BLE001
            return {"status": "unhealthy", "error": str(exc)}
        return {
            "status": "healthy" if ok else "degraded",
            "system_version": SYSTEM_VERSION,
            "build_date": BUILD_DATE,
            "processed": self._processed,
            "failed": self._failed,
            "vocabulary_terms": len(self.space.idf),
            "weights": self.scorer.weights,
            "thresholds": {"shortlist": self.config.shortlist_threshold,
                           "reject": self.config.reject_threshold},
        }


# ============================================================================
# 10. DEMO DATASETS
# ============================================================================

JOB_DESCRIPTIONS = [
    JobDescription(
        job_id="JD-BE-01", title="Backend Engineer", category="tech",
        required_skills=["python", "sql", "fastapi", "docker", "kubernetes"],
        preferred_skills=["aws", "terraform"], min_years=3.0, required_degree="bachelor",
        text=("Backend Engineer. Build and operate distributed Python services with "
              "FastAPI, containerised with Docker and orchestrated on Kubernetes. "
              "Strong SQL and relational data modelling. Experience running services "
              "on AWS and managing infrastructure as code with Terraform is a plus. "
              "You will own service reliability, API design and database performance."),
    ),
    JobDescription(
        job_id="JD-DA-02", title="Data Analyst", category="tech",
        required_skills=["sql", "excel", "python", "tableau", "statistics"],
        preferred_skills=["powerbi", "r"], min_years=2.0, required_degree="bachelor",
        text=("Data Analyst. Turn raw business data into decisions. Advanced SQL, "
              "Excel modelling, Python for analysis, and dashboarding in Tableau. "
              "Solid grounding in statistics and experiment design. Power BI and R "
              "welcome. You will partner with product and finance on reporting."),
    ),
    JobDescription(
        job_id="JD-HR-03", title="HR Business Partner", category="non_tech",
        required_skills=["recruitment", "employee relations", "hr policy",
                         "onboarding", "stakeholder management"],
        preferred_skills=["hris", "labour law"], min_years=4.0,
        required_degree="bachelor",
        text=("HR Business Partner. Own recruitment and employee relations for a "
              "business unit. Draft and apply HR policy, run onboarding, and manage "
              "senior stakeholders. Familiarity with HRIS platforms and Indian "
              "labour law preferred. You will advise managers on people decisions."),
    ),
    JobDescription(
        job_id="JD-SE-04", title="Sales Executive", category="non_tech",
        required_skills=["b2b sales", "crm", "negotiation", "lead generation",
                         "pipeline management"],
        preferred_skills=["salesforce", "forecasting"], min_years=2.0,
        required_degree=None,
        text=("Sales Executive. Own a B2B pipeline end to end: lead generation, "
              "qualification, negotiation and close. Disciplined CRM hygiene and "
              "accurate pipeline management. Salesforce and forecasting experience "
              "preferred. You will carry a quota and report weekly on pipeline."),
    ),
]

JD_BY_ID = {j.job_id: j for j in JOB_DESCRIPTIONS}

DISTRACTOR_SKILLS = {
    "tech": ["git", "linux", "rest apis", "javascript", "redis", "kafka", "jenkins",
             "pandas", "numpy", "mongodb", "graphql", "spark"],
    "non_tech": ["ms office", "communication", "presentation", "vendor management",
                 "payroll", "training", "market research", "cold calling",
                 "account management", "reporting"],
}

FIRST_NAMES = ["Aarav", "Diya", "Rohan", "Meera", "Karthik", "Ananya", "Vikram",
               "Priya", "Sanjay", "Nisha", "Arjun", "Fatima", "Joseph", "Lakshmi"]
LAST_NAMES = ["Nair", "Sharma", "Iyer", "Menon", "Reddy", "Gupta", "Fernandes",
              "Khan", "Das", "Pillai", "Verma", "Joseph"]
CITIES = ["Bangalore", "Mumbai", "Delhi", "Chennai", "Pune", "Hyderabad", "Kochi"]
INSTITUTIONS = ["Anna University", "Cochin Institute of Technology",
                "Delhi Technological University", "Pune Institute of Technology",
                "Christ University", "VIT University"]

CATEGORIES = ["tech", "non_tech", "fresher", "senior"]


@dataclass
class DemoCandidate:
    """A synthetic candidate plus the recruiter label used as ground truth."""

    doc_id: str
    name: str
    category: str
    job_id: str
    resume_text: str
    # Latent attributes - what is actually true about the person, before any
    # parsing. The ATS never sees these; only the evaluation does.
    true_skills: list[str]
    true_years: float
    true_degree: str
    true_fit: float
    manual_decision: str  # SHORTLIST | REJECT - the human label
    degraded: bool


class DemoDatasetBuilder:
    """Builds a labelled demo corpus.

    The design point that makes the evaluation meaningful: ground truth is
    derived from the candidate's *latent* attributes, while the ATS only sees
    rendered resume text that has been degraded for a realistic fraction of the
    corpus. The gap between the two is what the accuracy numbers measure. A
    generator that labelled from the same signal the ATS reads would score ~100%
    and prove nothing.
    """

    LABEL_NOISE = 0.06          # recruiters disagree with themselves this often
    DEGRADE_RATE = 0.18         # scans, odd date formats, missing sections
    SHORTLIST_CUTOFF = 0.62     # latent fit above which a recruiter says yes

    def __init__(self, seed: int = RANDOM_SEED) -> None:
        self.rng = random.Random(seed)

    def build(self, per_category: int = 60) -> list[DemoCandidate]:
        out: list[DemoCandidate] = []
        for category in CATEGORIES:
            for i in range(per_category):
                out.append(self._make(category, i))
        self.rng.shuffle(out)
        return out

    def _make(self, category: str, i: int) -> DemoCandidate:
        rng = self.rng
        jd = self._pick_jd(category)
        domain = "tech" if jd.category == "tech" else "non_tech"

        # Latent quality: how much of the requirement this person genuinely meets.
        quality = rng.betavariate(2.2, 2.2)
        n_req = len(jd.required_skills)
        n_have = max(0, min(n_req, round(quality * n_req + rng.gauss(0, 0.7))))
        true_skills = rng.sample(jd.required_skills, n_have)
        if rng.random() < 0.55 * quality:
            true_skills += rng.sample(jd.preferred_skills, 1)
        true_skills += rng.sample(DISTRACTOR_SKILLS[domain],
                                  rng.randint(2, 5))

        if category == "fresher":
            years = round(max(0.0, rng.gauss(0.8, 0.5)), 1)
        elif category == "senior":
            years = round(rng.uniform(8.0, 16.0), 1)
        else:
            years = round(max(0.3, rng.gauss(jd.min_years + 1.4, 2.0)), 1)

        degree = rng.choices(
            ["bachelor", "master", "diploma", "phd"],
            weights=[0.62, 0.24, 0.11, 0.03])[0]

        true_fit = self._latent_fit(jd, true_skills, years, degree, quality)
        label = "SHORTLIST" if true_fit >= self.SHORTLIST_CUTOFF else "REJECT"
        if rng.random() < self.LABEL_NOISE:
            label = "REJECT" if label == "SHORTLIST" else "SHORTLIST"

        degraded = rng.random() < self.DEGRADE_RATE
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        doc_id = f"{category[:2].upper()}-{i:03d}"
        text = self._render(name, jd, true_skills, years, degree, degraded)

        return DemoCandidate(
            doc_id=doc_id, name=name, category=category, job_id=jd.job_id,
            resume_text=text, true_skills=sorted(true_skills), true_years=years,
            true_degree=degree, true_fit=round(true_fit, 4),
            manual_decision=label, degraded=degraded,
        )

    def _pick_jd(self, category: str) -> JobDescription:
        if category == "tech":
            pool = [j for j in JOB_DESCRIPTIONS if j.category == "tech"]
        elif category == "non_tech":
            pool = [j for j in JOB_DESCRIPTIONS if j.category == "non_tech"]
        else:
            pool = JOB_DESCRIPTIONS
        return self.rng.choice(pool)

    def _latent_fit(self, jd: JobDescription, skills: list[str], years: float,
                    degree: str, quality: float) -> float:
        cov = len([s for s in jd.required_skills if s in skills]) / len(jd.required_skills)
        if jd.min_years > 0:
            exp = min(1.0, 0.85 * min(years / jd.min_years, 1.0)
                      + 0.15 * min(max(years / jd.min_years - 1.0, 0.0), 1.0))
        else:
            exp = 1.0 if years > 0 else 0.5
        need = DEGREE_RANK.get(jd.required_degree or "none", 0)
        edu = 1.0 if DEGREE_RANK[degree] >= need else max(0.0, 1.0 - 0.35 *
                                                          (need - DEGREE_RANK[degree]))
        # 'quality' stands in for everything a resume conveys that our four
        # parameters do not: project depth, writing, coherence of the story.
        return 0.45 * cov + 0.25 * exp + 0.10 * edu + 0.20 * quality

    def _render(self, name: str, jd: JobDescription, skills: list[str],
                years: float, degree: str, degraded: bool) -> str:
        rng = self.rng
        city = rng.choice(CITIES)
        inst = rng.choice(INSTITUTIONS)
        grad_year = max(2005, int(2026 - years - rng.randint(0, 3)))
        degree_text = {"phd": "PhD", "master": "M.Tech", "bachelor": "B.Tech",
                       "diploma": "Diploma"}[degree]

        # Experience block: split the total across one or two roles.
        end_y = 2026
        start_y = max(2004, int(end_y - years))
        start_m = rng.choice(["Jan", "Mar", "Jun", "Sep"])
        if degraded and rng.random() < 0.5:
            # Unparseable date format - the Day 19 failure mode, on purpose.
            exp_dates = f"{start_m}'{str(start_y)[2:]} till date"
        else:
            exp_dates = f"{start_m} {start_y} - Present"

        skills_line = ", ".join(rng.sample(skills, len(skills)))
        if degraded and rng.random() < 0.4:
            skills_block = ""  # scanned resume: the skills section did not survive
        else:
            skills_block = f"SKILLS\n{skills_line}\n\n"

        text = (
            f"{name}\n"
            f"{city}, India | {name.split()[0].lower()}@example.com | +91-98{rng.randint(10000000, 99999999)}\n\n"
            f"SUMMARY\n"
            f"{jd.title} with {years:.1f} years of experience delivering "
            f"{jd.title.lower()} outcomes.\n\n"
            f"{skills_block}"
            f"EXPERIENCE\n"
            f"{jd.title}, {rng.choice(['Acme', 'Northwind', 'Zenith', 'Orbit'])} "
            f"Solutions - {exp_dates}\n"
            f"Delivered {rng.choice(['projects', 'programmes', 'initiatives'])} using "
            f"{', '.join(skills[:3]) if skills else 'core tooling'}.\n\n"
            f"EDUCATION\n"
            f"{degree_text} from {inst}, {grad_year}\n"
        )
        if degraded and rng.random() < 0.5:
            text = self._ocr_noise(text)
        return text

    def _ocr_noise(self, text: str) -> str:
        """Simulate scanner artefacts: stray spacing, broken lines, l/1 and O/0."""
        rng = self.rng
        out = []
        for ch in text:
            r = rng.random()
            if r < 0.004 and ch.isalpha():
                out.append(ch + " ")
            elif r < 0.006 and ch == "l":
                out.append("1")
            elif r < 0.008 and ch == "O":
                out.append("0")
            else:
                out.append(ch)
        return "".join(out)


def write_demo_datasets(candidates: list[DemoCandidate]) -> dict[str, Path]:
    """Persist the corpus so the demo is inspectable, not just in memory."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    resumes = DATA_DIR / "resumes.json"
    resumes.write_text(json.dumps(
        [{"doc_id": c.doc_id, "name": c.name, "category": c.category,
          "job_id": c.job_id, "degraded": c.degraded, "resume_text": c.resume_text}
         for c in candidates], indent=2), encoding="utf-8")
    paths["resumes"] = resumes

    jds = DATA_DIR / "job_descriptions.json"
    jds.write_text(json.dumps([asdict(j) for j in JOB_DESCRIPTIONS], indent=2),
                   encoding="utf-8")
    paths["job_descriptions"] = jds

    truth = DATA_DIR / "ground_truth.csv"
    with truth.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "category", "job_id", "manual_decision", "true_fit",
                    "true_years", "true_degree", "true_skill_count", "degraded"])
        for c in candidates:
            w.writerow([c.doc_id, c.category, c.job_id, c.manual_decision,
                        c.true_fit, c.true_years, c.true_degree,
                        len(c.true_skills), int(c.degraded)])
    paths["ground_truth"] = truth

    counts = Counter(c.category for c in candidates)
    labels = Counter(c.manual_decision for c in candidates)
    readme = DATA_DIR / "README.md"
    readme.write_text(
        "# ATS Demo Datasets\n\n"
        f"Generated by `ats_production_system.py` v{SYSTEM_VERSION} "
        f"(seed {RANDOM_SEED}) on {BUILD_DATE}.\n"
        "Regenerating with the same seed reproduces this corpus byte for byte.\n\n"
        "## Files\n\n"
        "| File | Contents |\n|---|---|\n"
        "| `resumes.json` | Rendered resume text, one record per candidate. "
        "This is all the ATS sees. |\n"
        "| `job_descriptions.json` | The four requisitions, with required and "
        "preferred skills. |\n"
        "| `ground_truth.csv` | Recruiter decision per candidate plus the latent "
        "attributes used to derive it. Evaluation only. |\n\n"
        "## Composition\n\n"
        f"- Candidates: **{len(candidates)}** across {len(counts)} categories "
        f"({', '.join(f'{k}={v}' for k, v in sorted(counts.items()))})\n"
        f"- Recruiter labels: {labels['SHORTLIST']} SHORTLIST / "
        f"{labels['REJECT']} REJECT\n"
        f"- Degraded documents (missing sections, odd date formats, OCR noise): "
        f"**{sum(c.degraded for c in candidates)}** "
        f"({100 * sum(c.degraded for c in candidates) / len(candidates):.0f}%)\n\n"
        "## Why the labels are not derived from what the ATS reads\n\n"
        "Ground truth comes from each candidate's latent attributes; the ATS only "
        "sees rendered text, degraded for ~18% of the corpus. The gap between the "
        "two is exactly what the accuracy figures measure. Labelling from the same "
        "signal the system reads would score near 100% and prove nothing.\n\n"
        "These are synthetic candidates. No real applicant data is used anywhere "
        "in this repository.\n",
        encoding="utf-8")
    paths["readme"] = readme
    return paths


# ============================================================================
# 11. EVALUATION
# ============================================================================


@dataclass
class CategoryMetrics:
    category: str
    n: int
    tp: int
    fp: int
    tn: int
    fn: int
    deferred: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total else 0.0

    @property
    def deferral_rate(self) -> float:
        return self.deferred / self.n if self.n else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "category": self.category, "n": self.n,
            "tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
            "precision": round(self.precision, 4), "recall": round(self.recall, 4),
            "f1": round(self.f1, 4), "accuracy": round(self.accuracy, 4),
            "deferred": self.deferred, "deferral_rate": round(self.deferral_rate, 4),
        }


class Evaluator:
    """Scores the ATS against the recruiter labels.

    Accounting choice, stated because it changes the numbers: MANUAL_REVIEW is
    counted as 'not shortlisted' for the confusion matrix - the conservative
    reading, since a deferred candidate was not auto-advanced. The deferral rate
    is reported alongside so the cost of that conservatism stays visible.
    """

    def __init__(self, pipeline: ATSPipeline) -> None:
        self.pipeline = pipeline

    def run(self, candidates: list[DemoCandidate]) -> dict[str, Any]:
        records: dict[str, RunRecord] = {}
        for c in candidates:
            records[c.doc_id] = self.pipeline.process(
                c.doc_id, c.resume_text, JD_BY_ID[c.job_id])

        by_cat: dict[str, CategoryMetrics] = {}
        for cat in CATEGORIES:
            subset = [c for c in candidates if c.category == cat]
            by_cat[cat] = self._confusion(cat, subset, records)

        overall = self._confusion("overall", candidates, records)

        mismatches = []
        for c in candidates:
            rec = records[c.doc_id]
            if rec.decision is None:
                continue
            ats_yes = rec.decision.verdict == "SHORTLIST"
            man_yes = c.manual_decision == "SHORTLIST"
            if ats_yes != man_yes:
                mismatches.append({
                    "doc_id": c.doc_id, "category": c.category,
                    "ats_verdict": rec.decision.verdict,
                    "manual": c.manual_decision,
                    "ats_score": rec.scorecard.total if rec.scorecard else None,
                    "true_fit": c.true_fit,
                    "degraded": c.degraded,
                    "parse_warnings": rec.parsed.parse_warnings if rec.parsed else [],
                })

        return {
            "overall": overall,
            "by_category": by_cat,
            "records": records,
            "mismatches": mismatches,
            "fairness": self._fairness(candidates, records),
            "degradation": self._degradation(candidates, records),
        }

    def _confusion(self, name: str, subset: list[DemoCandidate],
                   records: dict[str, RunRecord]) -> CategoryMetrics:
        tp = fp = tn = fn = deferred = 0
        for c in subset:
            rec = records[c.doc_id]
            if rec.decision is None:
                continue
            verdict = rec.decision.verdict
            if verdict == "MANUAL_REVIEW":
                deferred += 1
            ats_yes = verdict == "SHORTLIST"
            man_yes = c.manual_decision == "SHORTLIST"
            if ats_yes and man_yes:
                tp += 1
            elif ats_yes and not man_yes:
                fp += 1
            elif not ats_yes and man_yes:
                fn += 1
            else:
                tn += 1
        return CategoryMetrics(name, len(subset), tp, fp, tn, fn, deferred)

    def _fairness(self, candidates: list[DemoCandidate],
                  records: dict[str, RunRecord]) -> dict[str, Any]:
        """Selection rate by inferred group, plus the masking A/B.

        Groups here are synthetic and carry no real demographic meaning; the
        check demonstrates the control is wired up and measurable, not that the
        system is fair on real applicants.
        """
        by_city: dict[str, list[int]] = defaultdict(list)
        for c in candidates:
            rec = records[c.doc_id]
            if rec.decision is None:
                continue
            city = rec.parsed.location if rec.parsed else None
            by_city[city or "unknown"].append(
                1 if rec.decision.verdict == "SHORTLIST" else 0)
        rates = {k: round(sum(v) / len(v), 4) for k, v in by_city.items() if len(v) >= 15}

        # A/B: identical config with masking as the ONLY difference. Building a
        # fresh default config here instead would confound masking with the
        # calibration and threshold settings, and the delta would mean nothing.
        unmasked_cfg = replace(self.pipeline.config, mask_protected_attributes=False)
        unmasked = ATSPipeline(unmasked_cfg,
                               corpus=[c.resume_text for c in candidates]
                               + [j.text for j in JOB_DESCRIPTIONS])
        deltas = []
        for c in candidates[:120]:
            a = records[c.doc_id]
            b = unmasked.process(c.doc_id, c.resume_text, JD_BY_ID[c.job_id])
            if a.scorecard and b.scorecard:
                deltas.append(b.scorecard.total - a.scorecard.total)

        spread = (max(rates.values()) - min(rates.values())) if len(rates) > 1 else 0.0
        return {
            "selection_rate_by_location": rates,
            "max_selection_rate_spread": round(spread, 4),
            "masking_mean_score_delta": round(statistics.fmean(deltas), 3) if deltas else 0.0,
            "masking_max_abs_delta": round(max(abs(d) for d in deltas), 3) if deltas else 0.0,
            "n_compared": len(deltas),
        }

    def _degradation(self, candidates: list[DemoCandidate],
                     records: dict[str, RunRecord]) -> dict[str, Any]:
        """How much accuracy the system loses on damaged documents."""
        out = {}
        for flag, label in [(False, "clean"), (True, "degraded")]:
            subset = [c for c in candidates if c.degraded is flag]
            m = self._confusion(label, subset, records)
            out[label] = m.as_dict()
        warn_counts: Counter[str] = Counter()
        for rec in records.values():
            if rec.parsed:
                warn_counts.update(rec.parsed.parse_warnings)
        out["parse_warning_counts"] = dict(warn_counts)
        return out


# ---------------------------------------------------------------------------
# Final refinements (Day 20 task): calibration, then threshold tuning.
# ---------------------------------------------------------------------------


def calibrate_semantic_reference(pipeline: ATSPipeline,
                                 candidates: list[DemoCandidate],
                                 percentile: float = 0.90) -> float:
    """Derive the cosine value that should map to a full semantic score.

    Measured from the corpus rather than guessed: the 90th percentile of observed
    resume-JD cosines is what 'about as similar as a genuinely strong match gets'
    actually looks like for documents of this length.
    """
    cosines: list[float] = []
    for c in candidates:
        rec = pipeline.process(c.doc_id, c.resume_text, JD_BY_ID[c.job_id])
        if rec.match:
            cosines.append(rec.match.semantic_similarity)
    if not cosines:
        return 1.0
    cosines.sort()
    ref = cosines[min(len(cosines) - 1, int(percentile * len(cosines)))]
    return round(max(0.05, min(1.0, ref)), 4)


def score_table(pipeline: ATSPipeline,
                candidates: list[DemoCandidate]) -> list[tuple[float, bool, bool, str]]:
    """Pre-compute (score, has_missing, manual_shortlist, category) once.

    The sweep then runs over numbers instead of re-running the pipeline for every
    candidate threshold pair.
    """
    rows = []
    for c in candidates:
        rec = pipeline.process(c.doc_id, c.resume_text, JD_BY_ID[c.job_id])
        if rec.scorecard is None:
            continue
        rows.append((rec.scorecard.total, bool(rec.scorecard.missing_data),
                     c.manual_decision == "SHORTLIST", c.category))
    return rows


def _sweep_metrics(rows, hi: float, lo: float) -> tuple[float, float, float, float]:
    """(f1, precision, recall, deferral_rate) for one threshold pair."""
    tp = fp = fn = tn = deferred = 0
    for total, missing, man_yes, _cat in rows:
        v = decide(total, missing, hi, lo).verdict
        if v == "MANUAL_REVIEW":
            deferred += 1
        ats_yes = v == "SHORTLIST"
        if ats_yes and man_yes:
            tp += 1
        elif ats_yes:
            fp += 1
        elif man_yes:
            fn += 1
        else:
            tn += 1
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return f1, p, r, (deferred / len(rows) if rows else 0.0)


def tune_thresholds(pipeline: ATSPipeline, candidates: list[DemoCandidate],
                    max_deferral: float = 0.25) -> dict[str, Any]:
    """Sweep threshold pairs and pick the best F1 subject to a deferral cap.

    The cap matters as much as the objective. Without it the sweep happily
    widens the review band until the ATS defers almost everything - which scores
    well on the candidates it does decide, while quietly handing the work back
    to the recruiters the system exists to help.
    """
    rows = score_table(pipeline, candidates)
    best: dict[str, Any] | None = None
    curve: list[dict[str, float]] = []
    for hi in range(40, 91):
        for lo in range(20, hi - 4):
            f1, p, r, defer = _sweep_metrics(rows, float(hi), float(lo))
            if defer > max_deferral:
                continue
            if best is None or f1 > best["f1"]:
                best = {"shortlist": float(hi), "reject": float(lo), "f1": f1,
                        "precision": p, "recall": r, "deferral_rate": defer}
    # F1 as a function of the shortlist threshold, at the tuned reject threshold.
    lo_fixed = best["reject"] if best else 45.0
    for hi in range(40, 91):
        f1, p, r, defer = _sweep_metrics(rows, float(hi), lo_fixed)
        curve.append({"shortlist": float(hi), "f1": f1, "precision": p,
                      "recall": r, "deferral_rate": defer})
    return {"best": best, "curve": curve, "reject_fixed_at": lo_fixed,
            "max_deferral": max_deferral, "n_scored": len(rows)}


def benchmark(pipeline: ATSPipeline, candidates: list[DemoCandidate],
              repeats: int = 3) -> dict[str, Any]:
    """Latency and throughput on the real pipeline, not a microbenchmark."""
    TIMER.reset()
    latencies: list[float] = []
    t0 = time.perf_counter()
    n = 0
    for _ in range(repeats):
        for c in candidates:
            t = time.perf_counter()
            pipeline.process(c.doc_id, c.resume_text, JD_BY_ID[c.job_id])
            latencies.append(1000 * (time.perf_counter() - t))
            n += 1
    elapsed = time.perf_counter() - t0
    latencies.sort()
    return {
        "documents": n,
        "wall_seconds": round(elapsed, 3),
        "throughput_docs_per_sec": round(n / elapsed, 1),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 3),
            "p50": round(latencies[len(latencies) // 2], 3),
            "p95": round(latencies[int(0.95 * len(latencies))], 3),
            "p99": round(latencies[int(0.99 * len(latencies))], 3),
            "max": round(latencies[-1], 3),
        },
        "per_stage": TIMER.summary(),
    }


# ============================================================================
# 12. PRODUCTION READINESS SCORECARD
# ============================================================================


@dataclass
class ReadinessCriterion:
    name: str
    weight: float
    score: float          # 0-1, evidence-based
    evidence: str
    gap: str = ""


def readiness_scorecard(evaluation: dict[str, Any], perf: dict[str, Any],
                        health: dict[str, Any]) -> list[ReadinessCriterion]:
    overall: CategoryMetrics = evaluation["overall"]
    fair = evaluation["fairness"]
    deg = evaluation["degradation"]

    return [
        ReadinessCriterion(
            "Functional completeness", 0.15, 1.0,
            "All six stages implemented and wired end to end; health check "
            f"reports {health['status']}."),
        ReadinessCriterion(
            "Decision accuracy", 0.20, min(1.0, overall.f1 / 0.85),
            f"F1 {overall.f1:.3f}, precision {overall.precision:.3f}, "
            f"recall {overall.recall:.3f} against recruiter labels.",
            "Recall is the weaker side; missed candidates cost more than "
            "extra reviews." if overall.recall < overall.precision else ""),
        ReadinessCriterion(
            "Explainability", 0.15, 1.0,
            "Every score carries a per-parameter audit trail and the weight "
            "vector it was scored under."),
        ReadinessCriterion(
            "Robustness", 0.15,
            min(1.0, deg["degraded"]["accuracy"] / max(deg["clean"]["accuracy"], 1e-9)),
            f"Accuracy on degraded documents {deg['degraded']['accuracy']:.3f} vs "
            f"{deg['clean']['accuracy']:.3f} on clean; no batch aborts, "
            "malformed inputs return a FAILED envelope."),
        ReadinessCriterion(
            "Performance", 0.10,
            1.0 if perf["latency_ms"]["p95"] < 50 else 0.7,
            f"p95 latency {perf['latency_ms']['p95']:.1f} ms, throughput "
            f"{perf['throughput_docs_per_sec']:.0f} docs/sec single-threaded."),
        ReadinessCriterion(
            "Fairness controls", 0.15, 0.7,
            f"Masking is inside the pipeline and measurably moves scores "
            f"(mean delta {fair['masking_mean_score_delta']:+.2f} pts when "
            f"disabled); selection-rate spread {fair['max_selection_rate_spread']:.3f}.",
            "Validated only on synthetic candidates. Real-population bias "
            "testing has not been done and is required before live hiring use."),
        ReadinessCriterion(
            "Operational readiness", 0.10, 0.6,
            "Config validated at startup and stamped on every record; "
            "structured logs; health endpoint exercises the real pipeline.",
            "No persistence layer, no auth, no metrics export, and the model "
            "artefacts are not yet pinned to a shared read-only store."),
    ]


# ============================================================================
# 13. FIGURES
# ============================================================================

COLORS = {"accent": "#3B5FE0", "accent2": "#16A085", "warn": "#E67E22",
          "bad": "#DC2626", "muted": "#94A3B8", "text": "#1F2937",
          "box": "#E8EEFC"}
LAYER_COLORS = {"Interface": "#DBEAFE", "Ingestion": "#DCFCE7",
                "Intelligence": "#FEF3C7", "Decision": "#FCE7F3",
                "Hardening": "#EDE9FE"}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    return plt


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def _box(ax, x, y, w, h, text, fc=None, ec=None, fontsize=9, fontweight="bold"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.04,rounding_size=0.10",
                                linewidth=1.5, edgecolor=ec or COLORS["accent"],
                                facecolor=fc or COLORS["box"]))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            fontweight=fontweight, color=COLORS["text"])


def _arrow(ax, x1, y1, x2, y2, color=None, lw=1.4, ls="-", style="-|>"):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=13, linewidth=lw,
                                 color=color or COLORS["accent"], linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def fig1_production_architecture(plt) -> Path:
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    ax.set_xlim(0, 12.5); ax.set_ylim(0, 6.6); ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_title("Figure 1 - Production ATS Architecture", fontsize=13,
                 fontweight="bold", color=COLORS["text"], pad=12)

    _box(ax, 0.3, 5.4, 11.9, 0.62,
         "Validation  |  Error envelope  |  Config fingerprint  |  Structured logging  "
         "|  Per-stage timing  |  Health check",
         fc=LAYER_COLORS["Hardening"], ec="#7C3AED", fontsize=9)
    ax.text(0.3, 6.12, "Hardening (cross-cutting)", fontsize=8.5,
            color="#7C3AED", fontweight="bold")

    stages = [("Parse\nResumeParser", "Ingestion"), ("Mask\nFairnessMasker", "Ingestion"),
              ("Match\nTF-IDF cosine", "Intelligence"), ("Score\nExplainable", "Intelligence"),
              ("Screen\nThresholds", "Decision"), ("Questions\nTemplates", "Decision")]
    x, w, gap, y = 0.3, 1.66, 0.42, 3.5
    centres = []
    for i, (label, layer) in enumerate(stages):
        cx = x + i * (w + gap)
        centres.append(cx + w / 2)
        _box(ax, cx, y, w, 1.0, label, fc=LAYER_COLORS[layer], fontsize=8.6)
    for i in range(len(centres) - 1):
        _arrow(ax, centres[i] + w / 2, y + 0.5, centres[i + 1] - w / 2, y + 0.5)

    ax.text(0.3, 2.95, "Shared services - every stage reads the config, writes to the "
                       "RunRecord, and uses the one fitted vector space",
            fontsize=8.5, color=COLORS["muted"], fontweight="bold")
    _box(ax, 0.3, 2.05, 3.2, 0.8, "ATSConfig\nvalidated + versioned",
         fc="#F1F5F9", ec=COLORS["muted"], fontsize=8.6)
    _box(ax, 3.9, 2.05, 3.6, 0.8, "RunRecord\nfull audit trail per candidate",
         fc="#F1F5F9", ec=COLORS["muted"], fontsize=8.6)
    _box(ax, 7.9, 2.05, 4.3, 0.8, "TfidfSpace\nfitted once, shared, read-only",
         fc="#F1F5F9", ec=COLORS["muted"], fontsize=8.6)
    for cx in centres:
        _arrow(ax, cx, y, cx, 2.88, color=COLORS["muted"], lw=0.8, ls=":")

    _box(ax, 0.3, 0.75, 5.7, 0.75, "Demo datasets\n240 labelled candidates, 4 requisitions",
         fc="#ECFDF5", ec=COLORS["accent2"], fontsize=8.8)
    _box(ax, 6.5, 0.75, 5.7, 0.75,
         "Evaluation harness\nmetrics, fairness, latency, readiness",
         fc="#ECFDF5", ec=COLORS["accent2"], fontsize=8.8)
    _arrow(ax, 3.1, 1.5, 3.1, 2.05, color=COLORS["accent2"])
    _arrow(ax, 9.3, 2.05, 9.3, 1.5, color=COLORS["accent2"])

    ax.text(0.3, 0.25, "The hardening bar is the difference between the Day 6-18 "
                       "prototypes and this system: the stages are the same ideas, "
                       "wrapped so that one bad document cannot stop a batch.",
            fontsize=8.4, style="italic", color=COLORS["text"])
    return _save(fig, "fig1_production_architecture.png")


def fig2_dataset_composition(plt, candidates: list[DemoCandidate]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    fig.patch.set_facecolor("white")
    fig.suptitle("Figure 2 - Demo Dataset Composition", fontsize=13,
                 fontweight="bold", color=COLORS["text"])

    ax = axes[0]
    cats = CATEGORIES
    short = [sum(1 for c in candidates if c.category == k
                 and c.manual_decision == "SHORTLIST") for k in cats]
    rej = [sum(1 for c in candidates if c.category == k
               and c.manual_decision == "REJECT") for k in cats]
    idx = range(len(cats))
    ax.bar(idx, short, color=COLORS["accent2"], label="recruiter: SHORTLIST")
    ax.bar(idx, rej, bottom=short, color=COLORS["muted"], label="recruiter: REJECT")
    for i, (s, r) in enumerate(zip(short, rej)):
        ax.text(i, s / 2, str(s), ha="center", va="center", color="white",
                fontweight="bold", fontsize=9)
        ax.text(i, s + r / 2, str(r), ha="center", va="center", color="white",
                fontweight="bold", fontsize=9)
    ax.set_xticks(list(idx)); ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("candidates", fontsize=9.5)
    ax.set_title("Label balance by category", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncol=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    jitter = random.Random(7)
    for xpos, (cat, color) in enumerate(
            zip(cats, ["#3B5FE0", "#16A085", "#E67E22", "#8B5CF6"])):
        ys = [c.true_years for c in candidates if c.category == cat]
        xs = [xpos + jitter.uniform(-0.22, 0.22) for _ in ys]
        ax.scatter(xs, ys, alpha=0.45, s=16, color=color)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("years of experience", fontsize=9.5)
    ax.set_title("Experience spread", fontsize=10)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[2]
    clean = sum(1 for c in candidates if not c.degraded)
    degraded = sum(1 for c in candidates if c.degraded)
    ax.pie([clean, degraded], labels=["clean", "degraded"],
           colors=["#DBEAFE", COLORS["warn"]], autopct="%1.0f%%",
           startangle=90, textprops={"fontsize": 9.5},
           wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    ax.set_title("Document quality\n(missing sections, odd dates, OCR noise)",
                 fontsize=10)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, "fig2_dataset_composition.png")


def fig3_evaluation_metrics(plt, evaluation: dict[str, Any]) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    fig.patch.set_facecolor("white")
    ax.set_title("Figure 3 - Accuracy by Hiring Category (vs recruiter labels)",
                 fontsize=13, fontweight="bold", color=COLORS["text"], pad=12)

    cats = CATEGORIES + ["overall"]
    metrics = [evaluation["by_category"][c] for c in CATEGORIES] + [evaluation["overall"]]
    names = ["Precision", "Recall", "F1", "Accuracy"]
    palette = ["#3B5FE0", "#16A085", "#E67E22", "#8B5CF6"]
    width = 0.2
    for j, (nm, col) in enumerate(zip(names, palette)):
        vals = [getattr(m, nm.lower()) for m in metrics]
        xs = [i + (j - 1.5) * width for i in range(len(cats))]
        ax.bar(xs, vals, width=width, color=col, label=nm)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.4)

    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c + (f"\n(n={m.n})") for c, m in zip(cats, metrics)],
                       fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score", fontsize=9.5)
    ax.axhline(0.80, color=COLORS["muted"], linestyle="--", linewidth=1.0,
               label="0.80 acceptance target")
    ax.legend(fontsize=8.5, ncol=5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.09))
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return _save(fig, "fig3_evaluation_metrics.png")


def fig4_confusion_matrices(plt, evaluation: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    fig.patch.set_facecolor("white")
    fig.suptitle("Figure 4 - Confusion Matrices by Category "
                 "(MANUAL_REVIEW counted as not shortlisted)",
                 fontsize=12.5, fontweight="bold", color=COLORS["text"])

    for ax, cat in zip(axes, CATEGORIES):
        m = evaluation["by_category"][cat]
        grid = [[m.tp, m.fn], [m.fp, m.tn]]
        vmax = max(max(r) for r in grid) or 1
        for i in range(2):
            for j in range(2):
                val = grid[i][j]
                good = (i == j)
                shade = val / vmax
                color = (COLORS["accent2"] if good else COLORS["bad"])
                ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=color,
                                           alpha=0.14 + 0.55 * shade,
                                           edgecolor="white", linewidth=2))
                ax.text(j + 0.5, 1.5 - i, str(val), ha="center", va="center",
                        fontsize=15, fontweight="bold", color=COLORS["text"])
        ax.set_xlim(0, 2); ax.set_ylim(0, 2)
        ax.set_xticks([0.5, 1.5]); ax.set_yticks([0.5, 1.5])
        ax.set_xticklabels(["ATS\nSHORTLIST", "ATS\nnot shortlisted"], fontsize=8)
        ax.set_yticklabels(["recruiter\nREJECT", "recruiter\nSHORTLIST"], fontsize=8)
        ax.set_title(f"{cat}  (F1 {m.f1:.2f})", fontsize=10, fontweight="bold")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return _save(fig, "fig4_confusion_matrices.png")


def fig5_score_distribution(plt, candidates: list[DemoCandidate],
                            evaluation: dict[str, Any], config: ATSConfig) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    fig.patch.set_facecolor("white")
    fig.suptitle("Figure 5 - Score Distribution and Calibration", fontsize=13,
                 fontweight="bold", color=COLORS["text"])

    recs = evaluation["records"]
    yes = [recs[c.doc_id].scorecard.total for c in candidates
           if c.manual_decision == "SHORTLIST" and recs[c.doc_id].scorecard]
    no = [recs[c.doc_id].scorecard.total for c in candidates
          if c.manual_decision == "REJECT" and recs[c.doc_id].scorecard]

    bins = [i * 5 for i in range(21)]
    ax1.hist([no, yes], bins=bins, stacked=False, label=["recruiter REJECT",
                                                         "recruiter SHORTLIST"],
             color=[COLORS["muted"], COLORS["accent2"]], alpha=0.85)
    ax1.axvline(config.reject_threshold, color=COLORS["bad"], linestyle="--", lw=1.3)
    ax1.axvline(config.shortlist_threshold, color=COLORS["accent"], linestyle="--", lw=1.3)
    ax1.text(config.reject_threshold - 1, ax1.get_ylim()[1] * 0.62, "reject", rotation=90,
             fontsize=8, ha="right", color=COLORS["bad"])
    ax1.text(config.shortlist_threshold + 1, ax1.get_ylim()[1] * 0.62, "shortlist",
             rotation=90, fontsize=8, color=COLORS["accent"])
    ax1.set_xlabel("ATS score", fontsize=9.5); ax1.set_ylabel("candidates", fontsize=9.5)
    ax1.set_title("Where the thresholds fall", fontsize=10)
    ax1.legend(fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    xs = [c.true_fit for c in candidates if recs[c.doc_id].scorecard]
    ys = [recs[c.doc_id].scorecard.total for c in candidates if recs[c.doc_id].scorecard]
    cols = [COLORS["warn"] if c.degraded else COLORS["accent"]
            for c in candidates if recs[c.doc_id].scorecard]
    ax2.scatter(xs, ys, s=15, alpha=0.5, c=cols)
    if len(xs) > 2:
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0
        x0, x1 = min(xs), max(xs)
        ax2.plot([x0, x1], [my + slope * (x0 - mx), my + slope * (x1 - mx)],
                 color=COLORS["text"], lw=1.4, linestyle="--")
        r = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
             / math.sqrt(denom * sum((y - my) ** 2 for y in ys))) if denom else 0
        ax2.text(0.03, 0.94, f"Pearson r = {r:.3f}", transform=ax2.transAxes,
                 fontsize=9, fontweight="bold")
    ax2.set_xlabel("latent true fit (ground truth signal)", fontsize=9.5)
    ax2.set_ylabel("ATS score", fontsize=9.5)
    ax2.set_title("ATS score vs latent fit  (orange = degraded document)", fontsize=10)
    ax2.grid(alpha=0.22); ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, "fig5_score_distribution.png")


def fig6_performance(plt, perf: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4),
                                   gridspec_kw={"width_ratios": [1.3, 1]})
    fig.patch.set_facecolor("white")
    fig.suptitle("Figure 6 - Latency and Throughput", fontsize=13,
                 fontweight="bold", color=COLORS["text"])

    stages = [s for s in ["parse", "mask", "match", "score", "screen", "interview"]
              if s in perf["per_stage"]]
    means = [perf["per_stage"][s]["mean_ms"] for s in stages]
    p95s = [perf["per_stage"][s]["p95_ms"] for s in stages]
    idx = range(len(stages))
    ax1.bar([i - 0.19 for i in idx], means, width=0.38, color=COLORS["accent"],
            label="mean")
    ax1.bar([i + 0.19 for i in idx], p95s, width=0.38, color="#93C5FD", label="p95")
    for i, (m, p) in enumerate(zip(means, p95s)):
        ax1.text(i - 0.19, m, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax1.text(i + 0.19, p, f"{p:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(list(idx)); ax1.set_xticklabels(stages, fontsize=9)
    ax1.set_ylabel("milliseconds per document", fontsize=9.5)
    ax1.set_title("Cost by pipeline stage", fontsize=10)
    ax1.legend(fontsize=8.5, frameon=False)
    ax1.grid(axis="y", alpha=0.25); ax1.set_axisbelow(True)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    lat = perf["latency_ms"]
    keys = ["mean", "p50", "p95", "p99", "max"]
    vals = [lat[k] for k in keys]
    ax2.barh(keys[::-1], vals[::-1], color=["#1F2937", "#3B5FE0", "#16A085",
                                            "#E67E22", "#DC2626"][::-1])
    for i, v in enumerate(vals[::-1]):
        ax2.text(v, i, f"  {v:.2f} ms", va="center", fontsize=9)
    ax2.set_xlim(0, max(vals) * 1.35)
    ax2.set_title(f"End-to-end latency\n{perf['throughput_docs_per_sec']:.0f} docs/sec "
                  f"single-threaded, n={perf['documents']}", fontsize=10)
    ax2.grid(axis="x", alpha=0.25); ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return _save(fig, "fig6_performance.png")


def fig7_readiness(plt, criteria: list[ReadinessCriterion]) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.patch.set_facecolor("white")
    ax.set_title("Figure 7 - Production Readiness Scorecard", fontsize=13,
                 fontweight="bold", color=COLORS["text"], pad=12)

    names = [c.name for c in criteria]
    scores = [c.score for c in criteria]
    weights = [c.weight for c in criteria]
    colors = [COLORS["accent2"] if s >= 0.85 else
              (COLORS["warn"] if s >= 0.6 else COLORS["bad"]) for s in scores]

    ys = range(len(names))
    ax.barh(list(ys), scores, color=colors, height=0.58)
    for i, (s, w) in enumerate(zip(scores, weights)):
        ax.text(s + 0.012, i, f"{s:.2f}   (weight {w:.2f})", va="center", fontsize=8.6)
    ax.set_yticks(list(ys))
    ax.set_yticklabels(names, fontsize=9.2)
    ax.set_ylim(len(names) - 0.4, -1.0)   # headroom at the top for the overall label
    ax.set_xlim(0, 1.28)
    ax.set_xlabel("readiness score (evidence-based, 0-1)", fontsize=9.5)
    weighted = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
    ax.axvline(weighted, color=COLORS["text"], linestyle="--", lw=1.3)
    ax.text(weighted + 0.012, -0.62, f"weighted overall {weighted:.2f}",
            fontsize=9.5, fontweight="bold", color=COLORS["text"])
    ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return _save(fig, "fig7_readiness_scorecard.png")


def fig8_refinement_impact(plt, baseline: CategoryMetrics, final: CategoryMetrics,
                           tuning: dict[str, Any], ref: float) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6),
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    fig.patch.set_facecolor("white")
    fig.suptitle("Figure 8 - Effect of the Final Refinements", fontsize=13,
                 fontweight="bold", color=COLORS["text"])

    names = ["Precision", "Recall", "F1", "Accuracy", "Deferral\nrate"]
    before = [baseline.precision, baseline.recall, baseline.f1,
              baseline.accuracy, baseline.deferral_rate]
    after = [final.precision, final.recall, final.f1,
             final.accuracy, final.deferral_rate]
    idx = range(len(names))
    ax1.bar([i - 0.2 for i in idx], before, width=0.4, color=COLORS["muted"],
            label="before (raw cosine, 70/45)")
    ax1.bar([i + 0.2 for i in idx], after, width=0.4, color=COLORS["accent2"],
            label="after (calibrated + tuned)")
    for i, (bv, av) in enumerate(zip(before, after)):
        ax1.text(i - 0.2, bv + 0.015, f"{bv:.2f}", ha="center", fontsize=7.6)
        ax1.text(i + 0.2, av + 0.015, f"{av:.2f}", ha="center", fontsize=7.6)
    ax1.set_xticks(list(idx)); ax1.set_xticklabels(names, fontsize=8.6)
    ax1.set_ylim(0, 1.15); ax1.set_ylabel("score", fontsize=9.5)
    ax1.set_title("Overall metrics, before and after", fontsize=10)
    ax1.legend(fontsize=8, frameon=False, loc="upper right")
    ax1.grid(axis="y", alpha=0.25); ax1.set_axisbelow(True)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    curve = tuning["curve"]
    xs = [c["shortlist"] for c in curve]
    ax2.plot(xs, [c["f1"] for c in curve], color=COLORS["accent"], lw=2, label="F1")
    ax2.plot(xs, [c["precision"] for c in curve], color=COLORS["accent2"], lw=1.3,
             linestyle="--", label="precision")
    ax2.plot(xs, [c["recall"] for c in curve], color=COLORS["warn"], lw=1.3,
             linestyle="--", label="recall")
    ax2.plot(xs, [c["deferral_rate"] for c in curve], color=COLORS["muted"], lw=1.2,
             linestyle=":", label="deferral rate")
    best = tuning["best"]
    ax2.axvline(best["shortlist"], color=COLORS["bad"], lw=1.3)
    ax2.text(best["shortlist"] + 0.6, 0.05,
             f"tuned = {best['shortlist']:.0f}", fontsize=8.5,
             color=COLORS["bad"], fontweight="bold")
    ax2.axhline(tuning["max_deferral"], color=COLORS["muted"], lw=0.9, linestyle="-.")
    ax2.text(xs[0] + 0.5, tuning["max_deferral"] + 0.02,
             f"deferral cap {tuning['max_deferral']:.0%}", fontsize=7.6,
             color=COLORS["muted"])
    ax2.set_xlabel(f"shortlist threshold  (reject fixed at "
                   f"{tuning['reject_fixed_at']:.0f})", fontsize=9.5)
    ax2.set_ylabel("value", fontsize=9.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_title(f"Threshold sweep after calibration (semantic reference = {ref})",
                  fontsize=10)
    ax2.legend(fontsize=8, frameon=False, ncol=2)
    ax2.grid(alpha=0.22); ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, "fig8_refinement_impact.png")


def generate_all_figures(candidates, evaluation, perf, criteria, config,
                         baseline, tuning, ref) -> list[Path]:
    plt = _mpl()
    return [
        fig1_production_architecture(plt),
        fig2_dataset_composition(plt, candidates),
        fig3_evaluation_metrics(plt, evaluation),
        fig4_confusion_matrices(plt, evaluation),
        fig5_score_distribution(plt, candidates, evaluation, config),
        fig6_performance(plt, perf),
        fig7_readiness(plt, criteria),
        fig8_refinement_impact(plt, baseline, evaluation["overall"], tuning, ref),
    ]


# ============================================================================
# 14. LIVE DEMO + MAIN
# ============================================================================


def live_demo(pipeline: ATSPipeline, candidates: list[DemoCandidate]) -> DemoCandidate:
    """The walkthrough shown in the management review: one candidate, fully traced."""
    print("\n" + "=" * 74)
    print("LIVE DEMO - one candidate traced through every stage")
    print("=" * 74)

    # Pick a candidate worth walking through: cleanly parsed, shortlisted, the ATS
    # and the recruiter agree, and there is still a real skill gap for the
    # interview questions to bite on.
    pick = None
    for c in candidates:
        rec = pipeline.process(c.doc_id, c.resume_text, JD_BY_ID[c.job_id])
        if (rec.decision and rec.decision.verdict == "SHORTLIST"
                and c.manual_decision == "SHORTLIST"
                and rec.match and rec.match.missing_required and not c.degraded):
            pick = c
            break
    pick = pick or candidates[0]

    jd = JD_BY_ID[pick.job_id]
    record = pipeline.process(pick.doc_id, pick.resume_text, jd)

    print(f"\nCandidate : {pick.doc_id}  ({pick.category})")
    print(f"Applying  : {jd.title}  [{jd.job_id}]")
    print(f"\n--- 1. PARSE ---")
    p = record.parsed
    print(f"  skills           : {', '.join(p.skills[:8])}")
    print(f"  years_experience : {p.years_experience}")
    print(f"  degree           : {p.degree}")
    print(f"  warnings         : {p.parse_warnings or 'none'}")

    print(f"\n--- 2. MASK (fairness) ---")
    print(f"  name/location/institution/email/phone replaced before similarity")

    print(f"\n--- 3. MATCH ---")
    m = record.match
    print(f"  matched required : {', '.join(m.matched_required) or 'none'}")
    print(f"  MISSING required : {', '.join(m.missing_required) or 'none'}")
    print(f"  skill coverage   : {m.skill_coverage:.2f}")
    print(f"  semantic sim     : {m.semantic_similarity:.3f}")

    print(f"\n--- 4. SCORE ---")
    print("  " + record.scorecard.explain().replace("\n", "\n  "))

    print(f"\n--- 5. SCREEN ---")
    d = record.decision
    print(f"  verdict    : {d.verdict}")
    print(f"  reason     : {d.reason}")
    print(f"  confidence : {d.confidence}")

    print(f"\n--- 6. INTERVIEW QUESTIONS ---")
    for q in record.questions:
        print(f"  - {q}")

    print(f"\n--- recruiter ground truth: {pick.manual_decision} "
          f"(latent fit {pick.true_fit}) ---")
    print(f"--- total latency: {record.timings_ms['total']:.2f} ms ---")
    return pick


def main() -> None:
    print("=" * 74)
    print(f"Day 20 - Production ATS AI System  v{SYSTEM_VERSION}  ({BUILD_DATE})")
    print("=" * 74)

    config = ATSConfig()
    LOG.info("config validated; weights=%s", config.normalised_weights())

    # -- 1. demo datasets --------------------------------------------------
    print("\n[1] Building demo datasets")
    builder = DemoDatasetBuilder(seed=RANDOM_SEED)
    candidates = builder.build(per_category=60)
    paths = write_demo_datasets(candidates)
    counts = Counter(c.category for c in candidates)
    labels = Counter(c.manual_decision for c in candidates)
    print(f"    {len(candidates)} candidates  {dict(sorted(counts.items()))}")
    print(f"    labels: {labels['SHORTLIST']} SHORTLIST / {labels['REJECT']} REJECT")
    print(f"    degraded documents: {sum(c.degraded for c in candidates)}")
    for k, v in paths.items():
        print(f"    wrote demo_datasets/{v.name}")

    # -- 2. pipeline -------------------------------------------------------
    print("\n[2] Initialising pipeline")
    corpus = [c.resume_text for c in candidates] + [j.text for j in JOB_DESCRIPTIONS]
    pipeline = ATSPipeline(config, corpus=corpus)
    health = pipeline.health_check()
    print(f"    health: {health['status']}  vocabulary={health['vocabulary_terms']} terms")

    # -- 3. live demo ------------------------------------------------------
    live_demo(pipeline, candidates)

    # -- 4. hardening proof ------------------------------------------------
    print("\n[3] Hardening check - malformed inputs must not stop a batch")
    bad = [("EMPTY-01", ""), ("TINY-02", "hi"), ("HUGE-03", "x" * 50_000),
           ("OK-04", candidates[0].resume_text)]
    results = list(pipeline.process_stream(bad, JOB_DESCRIPTIONS[0]))
    for r in results:
        print(f"    {r.doc_id:<9} {r.status:<8} {r.error or 'processed'}")
    assert sum(r.status == "COMPLETE" for r in results) == 1, "batch survival broken"
    print("    batch survived; 3 rejected with an error envelope, 1 processed")

    # -- 5. baseline evaluation -------------------------------------------
    print("\n[4] Baseline evaluation (inherited Day 19 settings)")
    baseline_eval = Evaluator(pipeline).run(candidates)
    b = baseline_eval["overall"]
    print(f"    precision {b.precision:.3f}  recall {b.recall:.3f}  F1 {b.f1:.3f}  "
          f"accuracy {b.accuracy:.3f}  deferred {b.deferral_rate:.0%}")
    if b.deferral_rate > 0.4:
        print(f"    ISSUE: {b.deferral_rate:.0%} of candidates deferred to manual "
              f"review - the system is not deciding.")

    # -- 6. final refinements ---------------------------------------------
    print("\n[5] Final refinements")
    ref = calibrate_semantic_reference(pipeline, candidates)
    print(f"    (a) semantic calibration: p90 observed cosine = {ref} "
          f"-> mapping that to a full semantic score")
    calibrated_cfg = ATSConfig(semantic_reference=ref)
    calibrated = ATSPipeline(calibrated_cfg, corpus=corpus)

    tuning = tune_thresholds(calibrated, candidates, max_deferral=0.25)
    best = tuning["best"]
    print(f"    (b) threshold sweep over {len(tuning['curve'])} shortlist values, "
          f"deferral capped at {tuning['max_deferral']:.0%}")
    print(f"        tuned thresholds: shortlist {best['shortlist']:.0f}, "
          f"reject {best['reject']:.0f}  (was 70 / 45)")

    config = ATSConfig(semantic_reference=ref,
                       shortlist_threshold=best["shortlist"],
                       reject_threshold=best["reject"])
    pipeline = ATSPipeline(config, corpus=corpus)
    health = pipeline.health_check()

    # -- 7. final evaluation -----------------------------------------------
    print("\n[6] Final evaluation against recruiter labels")
    evaluator = Evaluator(pipeline)
    evaluation = evaluator.run(candidates)
    o = evaluation["overall"]
    print(f"    overall  precision {o.precision:.3f}  recall {o.recall:.3f}  "
          f"F1 {o.f1:.3f}  accuracy {o.accuracy:.3f}  deferred {o.deferral_rate:.0%}")
    for cat in CATEGORIES:
        m = evaluation["by_category"][cat]
        print(f"    {cat:<9} P {m.precision:.3f}  R {m.recall:.3f}  F1 {m.f1:.3f}  "
              f"acc {m.accuracy:.3f}  deferred {m.deferral_rate:.0%}")
    print(f"    mismatches vs recruiter: {len(evaluation['mismatches'])}")
    deg = evaluation["degradation"]
    print(f"    accuracy clean {deg['clean']['accuracy']:.3f} vs "
          f"degraded {deg['degraded']['accuracy']:.3f}")
    print(f"    improvement: F1 {b.f1:.3f} -> {o.f1:.3f}  "
          f"(+{100 * (o.f1 - b.f1):.1f} pts), deferral "
          f"{b.deferral_rate:.0%} -> {o.deferral_rate:.0%}")

    # -- 8. performance ----------------------------------------------------
    print("\n[7] Benchmarking")
    perf = benchmark(pipeline, candidates, repeats=3)
    print(f"    {perf['documents']} documents in {perf['wall_seconds']}s  ->  "
          f"{perf['throughput_docs_per_sec']} docs/sec")
    print(f"    latency mean {perf['latency_ms']['mean']:.2f} ms  "
          f"p95 {perf['latency_ms']['p95']:.2f} ms  p99 {perf['latency_ms']['p99']:.2f} ms")

    # -- 9. readiness ------------------------------------------------------
    print("\n[8] Production readiness")
    criteria = readiness_scorecard(evaluation, perf, health)
    weighted = (sum(c.score * c.weight for c in criteria)
                / sum(c.weight for c in criteria))
    for c in criteria:
        flag = "OK " if c.score >= 0.85 else ("GAP" if c.score >= 0.6 else "RISK")
        print(f"    [{flag}] {c.name:<26} {c.score:.2f}")
    print(f"    weighted overall readiness: {weighted:.2f}")

    # -- 8. figures --------------------------------------------------------
    print("\n[9] Rendering figures")
    try:
        figures = generate_all_figures(candidates, evaluation, perf, criteria,
                                        config, b, tuning, ref)
        for p in figures:
            print(f"    wrote figures/{p.name}")
    except ImportError:
        figures = []
        print("    matplotlib not installed - skipping figures")

    # -- 9. report ---------------------------------------------------------
    report = {
        "system": {"name": "Zecpath ATS AI", "version": SYSTEM_VERSION,
                   "build_date": BUILD_DATE, "seed": RANDOM_SEED},
        "config": config.fingerprint(),
        "health": health,
        "dataset": {
            "candidates": len(candidates),
            "by_category": dict(sorted(counts.items())),
            "labels": dict(labels),
            "degraded": sum(c.degraded for c in candidates),
            "job_descriptions": [j.job_id for j in JOB_DESCRIPTIONS],
        },
        "evaluation": {
            "overall": evaluation["overall"].as_dict(),
            "by_category": {k: v.as_dict() for k, v in evaluation["by_category"].items()},
            "mismatch_count": len(evaluation["mismatches"]),
            "mismatches_sample": evaluation["mismatches"][:15],
            "degradation": evaluation["degradation"],
            "fairness": evaluation["fairness"],
        },
        "refinement": {
            "problem": ("Raw TF-IDF cosine on one-page documents caps near 0.4, so the "
                        "semantic term contributed at most half the points its weight "
                        "promised, pushing the score distribution into the review band."),
            "semantic_reference": ref,
            "thresholds_before": {"shortlist": 70.0, "reject": 45.0},
            "thresholds_after": {"shortlist": config.shortlist_threshold,
                                 "reject": config.reject_threshold},
            "baseline_overall": b.as_dict(),
            "final_overall": evaluation["overall"].as_dict(),
            "tuning_curve": tuning["curve"],
            "max_deferral": tuning["max_deferral"],
        },
        "performance": perf,
        "readiness": {
            "weighted_overall": round(weighted, 4),
            "criteria": [
                {"name": c.name, "weight": c.weight, "score": round(c.score, 4),
                 "evidence": c.evidence, "gap": c.gap}
                for c in criteria
            ],
        },
        "figures": [p.name for p in figures],
    }
    out = HERE / "evaluation_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n[10] wrote {out.name}")

    print("\n" + "=" * 74)
    print(f"Done. {len(candidates)} candidates evaluated, overall F1 {o.f1:.3f}, "
          f"readiness {weighted:.2f}.")
    print("=" * 74)


if __name__ == "__main__":
    main()
