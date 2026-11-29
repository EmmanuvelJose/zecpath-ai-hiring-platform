"""
Day 19 - ATS Documentation & Knowledge Transfer
================================================
Objective: make the ATS maintainable, explainable, and extendable.

This file is the executable companion to the Day 19 write-up. It is both
*documentation* and *a program that generates documentation*:

    1. System model     -> a ModuleSpec / DataContract registry describing every
                           ATS component, its inputs, outputs, owner and failure
                           modes. This registry is the single source of truth
                           that every other section reads from.
    2. Scoring logic    -> ExplainableScorer, a runnable reference implementation
                           of the ATS scoring formula that emits a full audit
                           trail, so "why did this resume score 72?" is always
                           answerable by a recruiter, not just an engineer.
    3. Architecture     -> six diagrams rendered to PNG (context, pipeline,
                           module dependencies, scoring waterfall, request
                           sequence, deployment topology).
    4. Troubleshooting  -> a symptom -> cause -> diagnosis -> fix knowledge base.
    5. Developer guide  -> DEVELOPER_GUIDE.md generated from the same registry,
                           so the guide cannot silently drift from the system.

Run directly to regenerate every artifact used in the report:

    python ats_documentation.py

Outputs (written next to this file):
    figures/fig1_system_context.png
    figures/fig2_pipeline_dataflow.png
    figures/fig3_module_dependencies.png
    figures/fig4_scoring_waterfall.png
    figures/fig5_request_sequence.png
    figures/fig6_deployment_topology.png
    DEVELOPER_GUIDE.md
    documentation_manifest.json

Dependencies: matplotlib (diagrams only). Everything else is standard library,
so the scoring reference and the knowledge base run anywhere with no installs.
"""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "ats_engine_data" / "day_19"
FIG_DIR = OUT_DIR / "figures"

DOC_VERSION = "1.0.0"
DOC_DATE = date(2026, 8, 31).isoformat()


# ============================================================================
# 1. SYSTEM MODEL - the single source of truth
# ============================================================================
# Everything else in this file (diagrams, developer guide, manifest) is derived
# from these two registries. Add a module here and it shows up in the generated
# guide automatically; that is the mechanism that stops the docs going stale.


@dataclass
class DataContract:
    """A structured payload passed between two ATS modules."""

    name: str
    produced_by: str
    consumed_by: list[str]
    fields: dict[str, str]  # field name -> type / meaning
    example: dict[str, Any] = field(default_factory=dict)

    def field_table(self) -> list[tuple[str, str]]:
        return sorted(self.fields.items())


@dataclass
class ModuleSpec:
    """One ATS module: what it owns, what it consumes, what it emits."""

    key: str  # import path fragment, e.g. "ats_engine"
    title: str
    layer: str  # Ingestion | Intelligence | Decision | Interface
    responsibility: str
    inputs: list[str]  # DataContract names
    outputs: list[str]  # DataContract names
    entry_points: list[str]  # public callables / routes
    depends_on: list[str] = field(default_factory=list)
    failure_modes: list[str] = field(default_factory=list)
    extension_point: str = ""

    @property
    def import_path(self) -> str:
        return f"ai_recruitment_system.{self.key}"


# --- Data contracts ---------------------------------------------------------

CONTRACTS: list[DataContract] = [
    DataContract(
        name="RawDocument",
        produced_by="api",
        consumed_by=["parsers"],
        fields={
            "doc_id": "str - UUID assigned at upload",
            "kind": "str - 'resume' | 'job_description'",
            "mime": "str - application/pdf, text/plain, ...",
            "text": "str - extracted UTF-8 text, whitespace normalised",
        },
        example={"doc_id": "3f9c-...", "kind": "resume", "mime": "application/pdf"},
    ),
    DataContract(
        name="ParsedResume",
        produced_by="parsers",
        consumed_by=["ats_engine", "screening_ai", "scoring"],
        fields={
            "doc_id": "str - links back to RawDocument",
            "name": "str | None - masked before scoring (Day 15 fairness rules)",
            "skills": "list[str] - normalised, lower-cased skill tokens",
            "years_experience": "float - derived from date ranges, 0.0 if unknown",
            "education": "list[dict] - {degree, field, institution, year}",
            "sections": "dict[str, str] - raw text per detected section",
        },
        example={"skills": ["python", "sql", "fastapi"], "years_experience": 4.5},
    ),
    DataContract(
        name="ParsedJD",
        produced_by="parsers",
        consumed_by=["ats_engine", "interview_ai", "scoring"],
        fields={
            "job_id": "str - requisition identifier",
            "title": "str - normalised role title",
            "required_skills": "list[str] - must-have skills",
            "preferred_skills": "list[str] - nice-to-have skills",
            "min_years": "float - minimum acceptable experience",
            "required_degree": "str | None - e.g. 'bachelor'",
        },
        example={"title": "backend engineer", "min_years": 3.0},
    ),
    DataContract(
        name="MatchResult",
        produced_by="ats_engine",
        consumed_by=["screening_ai", "scoring", "interview_ai"],
        fields={
            "matched_skills": "list[str] - intersection of resume and JD skills",
            "missing_skills": "list[str] - required skills absent from the resume",
            "skill_coverage": "float 0-1 - matched / required",
            "semantic_similarity": "float 0-1 - cosine similarity, Day 12 engine",
        },
        example={"skill_coverage": 0.8, "semantic_similarity": 0.71},
    ),
    DataContract(
        name="ScoreCard",
        produced_by="scoring",
        consumed_by=["screening_ai", "api"],
        fields={
            "total": "float 0-100 - final weighted ATS score",
            "components": "dict[str, float] - raw 0-1 sub-score per parameter",
            "weights": "dict[str, float] - weights actually applied, sums to 1.0",
            "contributions": "dict[str, float] - points each parameter added",
            "audit_trail": "list[str] - human-readable explanation lines",
        },
        example={"total": 72.4},
    ),
    DataContract(
        name="Decision",
        produced_by="screening_ai",
        consumed_by=["api"],
        fields={
            "verdict": "str - SHORTLIST | MANUAL_REVIEW | REJECT",
            "reason": "str - the rule that fired",
            "confidence": "float 0-1 - distance from the nearest threshold",
        },
        example={"verdict": "MANUAL_REVIEW", "confidence": 0.12},
    ),
]

CONTRACTS_BY_NAME = {c.name: c for c in CONTRACTS}


# --- Modules ----------------------------------------------------------------

MODULES: list[ModuleSpec] = [
    ModuleSpec(
        key="api",
        title="API Layer",
        layer="Interface",
        responsibility=(
            "Accepts resume/JD uploads over HTTP, assigns job ids, dispatches work "
            "to the pipeline asynchronously, and exposes status and result polling."
        ),
        inputs=["multipart upload"],
        outputs=["RawDocument", "ScoreCard", "Decision"],
        entry_points=[
            "POST /api/v1/resumes",
            "GET  /api/v1/resumes/{job_id}/status",
            "POST /api/v1/resumes/{job_id}/score",
            "POST /api/v1/shortlist",
        ],
        depends_on=["parsers", "scoring", "screening_ai"],
        failure_modes=[
            "413 on files above the upload cap - raise MAX_UPLOAD_BYTES in config",
            "job_id stuck in PENDING - the worker died; check logs/ai_system.log",
        ],
        extension_point="Add a route in ats_api.py; keep response schemas versioned under /api/v1.",
    ),
    ModuleSpec(
        key="parsers",
        title="Resume & JD Parsers",
        layer="Ingestion",
        responsibility=(
            "Turn raw document text into ParsedResume / ParsedJD structures: section "
            "detection, skill extraction, experience arithmetic, education parsing."
        ),
        inputs=["RawDocument"],
        outputs=["ParsedResume", "ParsedJD"],
        entry_points=["parse_resume(text) -> ParsedResume", "parse_jd(text) -> ParsedJD"],
        depends_on=["utils"],
        failure_modes=[
            "Empty skills list - the resume is a scanned image; OCR is not wired up yet",
            "years_experience = 0 on a senior CV - unparsed date format, extend DATE_PATTERNS",
        ],
        extension_point=(
            "Swap the regex extractors for spaCy/pdfplumber behind the same function "
            "signature; no downstream module needs to change."
        ),
    ),
    ModuleSpec(
        key="ats_engine",
        title="Matching Engine",
        layer="Intelligence",
        responsibility=(
            "Compare a ParsedResume against a ParsedJD: exact and fuzzy skill matching "
            "plus TF-IDF/SVD semantic similarity over the free-text sections."
        ),
        inputs=["ParsedResume", "ParsedJD"],
        outputs=["MatchResult"],
        entry_points=["match(resume, jd) -> MatchResult"],
        depends_on=["parsers", "utils"],
        failure_modes=[
            "semantic_similarity = 0.0 for every candidate - the vectoriser was fitted "
            "on a single document; fit on the whole corpus instead",
            "Synonyms missed ('js' vs 'javascript') - extend the SKILL_ALIASES table",
        ],
        extension_point="Replace the LSA vectoriser with sentence-transformers; keep the 0-1 output range.",
    ),
    ModuleSpec(
        key="scoring",
        title="Scoring Engine",
        layer="Intelligence",
        responsibility=(
            "Blend the four scoring parameters into a single explainable 0-100 score "
            "using a per-role configurable weight vector, emitting an audit trail."
        ),
        inputs=["MatchResult", "ParsedResume", "ParsedJD"],
        outputs=["ScoreCard"],
        entry_points=["ExplainableScorer.score(...) -> ScoreCard"],
        depends_on=["ats_engine", "utils"],
        failure_modes=[
            "Weights do not sum to 1.0 - WeightConfig.normalised() was not called",
            "Score of 0 for a strong candidate - a component returned None and was "
            "coerced to 0; check the missing-data policy",
        ],
        extension_point=(
            "Add a parameter by registering it in SCORING_PARAMETERS; the weight config, "
            "the waterfall diagram and the audit trail all pick it up automatically."
        ),
    ),
    ModuleSpec(
        key="screening_ai",
        title="Screening & Shortlisting",
        layer="Decision",
        responsibility=(
            "Turn a numeric ScoreCard into a SHORTLIST / MANUAL_REVIEW / REJECT verdict "
            "using tuned thresholds, and record which rule fired."
        ),
        inputs=["ScoreCard"],
        outputs=["Decision"],
        entry_points=["screen(scorecard) -> Decision"],
        depends_on=["scoring"],
        failure_modes=[
            "Everything lands in MANUAL_REVIEW - thresholds too close together; "
            "re-run the Day 17 threshold sweep",
            "Verdict flips between runs - a non-deterministic parser upstream",
        ],
        extension_point="Thresholds live in config, never inline; retune with the Day 17 harness.",
    ),
    ModuleSpec(
        key="interview_ai",
        title="Interview Question Generator",
        layer="Decision",
        responsibility=(
            "Generate role-specific interview questions targeting matched strengths and, "
            "more usefully, the missing_skills gaps found by the matcher."
        ),
        inputs=["MatchResult", "ParsedJD"],
        outputs=["Question list"],
        entry_points=["generate_questions(match, jd) -> list[Question]"],
        depends_on=["ats_engine"],
        failure_modes=["Generic questions only - missing_skills was empty; check the JD parse"],
        extension_point="Swap the template bank for an LLM call behind generate_questions().",
    ),
    ModuleSpec(
        key="utils",
        title="Shared Utilities",
        layer="Ingestion",
        responsibility=(
            "Cross-cutting concerns: the rotating-file logger, and the config module that "
            "resolves every path relative to PROJECT_ROOT."
        ),
        inputs=[],
        outputs=[],
        entry_points=["get_logger(__name__)", "config.PROJECT_ROOT"],
        depends_on=[],
        failure_modes=[
            "Duplicate log lines - get_logger() called twice and handlers stacked; "
            "the guard in logger.py must stay",
            "FileNotFoundError on data/ - a hardcoded path bypassed utils.config",
        ],
        extension_point="Add constants to config.py; never hardcode a path in a module.",
    ),
]

MODULES_BY_KEY = {m.key: m for m in MODULES}


# ============================================================================
# 2. SCORING LOGIC - the explainable reference implementation
# ============================================================================
# The brief asks for the scoring logic to be *documented*. Prose drifts, so the
# documentation here is the running code: every number in the report is produced
# by this class, and every score carries the sentences that justify it.


@dataclass
class ScoringParameter:
    """One term in the ATS scoring formula."""

    key: str
    label: str
    description: str
    default_weight: float
    rationale: str


SCORING_PARAMETERS: list[ScoringParameter] = [
    ScoringParameter(
        key="skill_match",
        label="Skill Match",
        description="Fraction of the JD's required skills evidenced in the resume, "
        "with preferred skills contributing a capped bonus.",
        default_weight=0.40,
        rationale="The strongest single predictor of a passed phone screen; weighted highest.",
    ),
    ScoringParameter(
        key="experience_relevance",
        label="Experience Relevance",
        description="Candidate years of experience measured against the JD minimum, "
        "saturating rather than rewarding indefinitely.",
        default_weight=0.25,
        rationale="Relevant to seniority calibration, but 12 years is not 3x better than 4.",
    ),
    ScoringParameter(
        key="education_alignment",
        label="Education Alignment",
        description="Degree level compared against the JD requirement on an ordinal ladder.",
        default_weight=0.15,
        rationale="Weighted lowest: weakly predictive, and the strongest bias carrier.",
    ),
    ScoringParameter(
        key="semantic_similarity",
        label="Semantic Similarity",
        description="Cosine similarity between resume and JD embeddings (Day 12 engine), "
        "catching relevant experience phrased in unexpected words.",
        default_weight=0.20,
        rationale="Rescues good candidates that pure keyword matching would drop.",
    ),
]

PARAMS_BY_KEY = {p.key: p for p in SCORING_PARAMETERS}

# Ordinal ladder used by the education component.
DEGREE_RANK = {"none": 0, "diploma": 1, "bachelor": 2, "master": 3, "phd": 4}


@dataclass
class WeightConfig:
    """Per-role weights. Roles differ, so the formula must too."""

    weights: dict[str, float]

    @classmethod
    def default(cls) -> "WeightConfig":
        return cls({p.key: p.default_weight for p in SCORING_PARAMETERS})

    @classmethod
    def for_role(cls, role: str) -> "WeightConfig":
        """Documented per-role overrides. Anything absent falls back to default."""
        overrides = {
            # Fresher: no experience to weigh, so redistribute onto education/skills.
            "fresher": {"skill_match": 0.45, "experience_relevance": 0.05,
                        "education_alignment": 0.30, "semantic_similarity": 0.20},
            # Senior: track record dominates, education is nearly irrelevant.
            "senior": {"skill_match": 0.35, "experience_relevance": 0.40,
                       "education_alignment": 0.05, "semantic_similarity": 0.20},
            # Non-tech: fewer hard keywords, so lean on semantics.
            "non_tech": {"skill_match": 0.25, "experience_relevance": 0.30,
                         "education_alignment": 0.15, "semantic_similarity": 0.30},
        }
        cfg = cls.default()
        if role in overrides:
            cfg.weights.update(overrides[role])
        return cfg.normalised()

    def normalised(self) -> "WeightConfig":
        """Guarantee the weights sum to 1.0 - the invariant the whole score rests on."""
        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError("Weight vector must contain at least one positive weight")
        return WeightConfig({k: v / total for k, v in self.weights.items()})


@dataclass
class ScoreCard:
    """The output contract: a score you can defend line by line."""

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
            lines.append("Missing data (neutral 0.5 applied): " + ", ".join(self.missing_data))
        return "\n".join(lines)


class ExplainableScorer:
    """
    The ATS scoring formula, written so that it explains itself.

        total = 100 * SUM_over_parameters( weight_p * component_p )

    Every component returns a value in [0, 1], so the weighted sum is in [0, 1]
    and the final score is in [0, 100] by construction - there is no clamping
    that could silently hide a bug.

    Missing-data policy: a component with no evidence either way returns None
    and is recorded as a neutral 0.5 rather than 0.0. Scoring an unknown as a
    zero punishes candidates for the parser's shortcomings, which is a fairness
    bug, not a scoring decision.
    """

    NEUTRAL = 0.5

    def __init__(self, config: WeightConfig | None = None) -> None:
        self.config = (config or WeightConfig.default()).normalised()

    # -- individual components ------------------------------------------

    def skill_match(self, matched: list[str], required: list[str],
                    preferred: list[str], has_preferred: list[str]) -> float | None:
        if not required:
            return None
        base = len(matched) / len(required)
        bonus = 0.0
        if preferred:
            bonus = 0.15 * (len(has_preferred) / len(preferred))
        return min(1.0, base + bonus)

    def experience_relevance(self, years: float | None, min_years: float) -> float | None:
        if years is None:
            return None
        if min_years <= 0:
            return 1.0 if years > 0 else self.NEUTRAL
        ratio = years / min_years
        # Saturating curve: full marks at the requirement, small credit beyond,
        # hard cap at 1.0 so a 20-year CV cannot buy its way past a skills gap.
        return min(1.0, 0.85 * min(ratio, 1.0) + 0.15 * min(max(ratio - 1.0, 0.0), 1.0))

    def education_alignment(self, candidate_degree: str | None,
                            required_degree: str | None) -> float | None:
        if candidate_degree is None:
            return None
        if not required_degree:
            return 1.0
        have = DEGREE_RANK.get(candidate_degree.lower(), 0)
        need = DEGREE_RANK.get(required_degree.lower(), 0)
        if have >= need:
            return 1.0
        # Partial credit for being one rung short, rather than a cliff to zero.
        return max(0.0, 1.0 - 0.35 * (need - have))

    def semantic_similarity(self, cosine: float | None) -> float | None:
        if cosine is None:
            return None
        return max(0.0, min(1.0, cosine))

    # -- the formula ------------------------------------------------------

    def score(self, *, matched_skills: list[str], required_skills: list[str],
              preferred_skills: list[str], matched_preferred: list[str],
              years_experience: float | None, min_years: float,
              candidate_degree: str | None, required_degree: str | None,
              cosine: float | None) -> ScoreCard:
        raw = {
            "skill_match": self.skill_match(
                matched_skills, required_skills, preferred_skills, matched_preferred),
            "experience_relevance": self.experience_relevance(years_experience, min_years),
            "education_alignment": self.education_alignment(candidate_degree, required_degree),
            "semantic_similarity": self.semantic_similarity(cosine),
        }

        missing = [k for k, v in raw.items() if v is None]
        components = {k: (self.NEUTRAL if v is None else v) for k, v in raw.items()}

        contributions: dict[str, float] = {}
        trail: list[str] = []
        for p in SCORING_PARAMETERS:
            w = self.config.weights[p.key]
            c = components[p.key]
            pts = 100.0 * w * c
            contributions[p.key] = pts
            flag = "  [no evidence -> neutral]" if p.key in missing else ""
            trail.append(
                f"{p.label:<22} raw={c:0.3f}  x weight {w:0.2f}  ->  {pts:5.1f} pts{flag}"
            )

        total = sum(contributions.values())
        trail.append("-" * 58)
        trail.append(f"{'TOTAL':<22} {' ' * 27}{total:5.1f} pts")
        return ScoreCard(total=round(total, 2), components=components,
                         weights=dict(self.config.weights),
                         contributions=contributions, audit_trail=trail,
                         missing_data=missing)


# A worked example carried through the report, the diagram and the guide, so the
# same candidate can be traced end to end.
WORKED_EXAMPLE = dict(
    matched_skills=["python", "sql", "fastapi", "docker"],
    required_skills=["python", "sql", "fastapi", "docker", "kubernetes"],
    preferred_skills=["aws", "terraform"],
    matched_preferred=["aws"],
    years_experience=4.5,
    min_years=3.0,
    candidate_degree="bachelor",
    required_degree="bachelor",
    cosine=0.71,
)


# ============================================================================
# 3. TROUBLESHOOTING KNOWLEDGE BASE
# ============================================================================


@dataclass
class TroubleshootingEntry:
    symptom: str
    module: str
    likely_cause: str
    diagnosis: str
    fix: str
    severity: str  # High | Medium | Low


TROUBLESHOOTING: list[TroubleshootingEntry] = [
    TroubleshootingEntry(
        symptom="Every candidate scores between 45 and 55",
        module="scoring",
        likely_cause="Most components are returning None, so the neutral 0.5 dominates.",
        diagnosis="Inspect ScoreCard.missing_data; if it lists three of four parameters, "
        "the parser is the real culprit, not the scorer.",
        fix="Fix the upstream parse. Never 'fix' this by lowering the neutral value - "
        "that converts a parser bug into a silent candidate rejection.",
        severity="High",
    ),
    TroubleshootingEntry(
        symptom="Scores are not reproducible between two runs on the same input",
        module="ats_engine",
        likely_cause="The TF-IDF/SVD vectoriser is refitted per request, so the latent "
        "space differs run to run.",
        diagnosis="Score one resume three times; if semantic_similarity moves, the "
        "vectoriser is not persisted.",
        fix="Fit the vectoriser once at startup, persist it, and load it read-only. "
        "Pin random_state on TruncatedSVD.",
        severity="High",
    ),
    TroubleshootingEntry(
        symptom="Skill coverage is 0 although the resume clearly lists the skills",
        module="parsers",
        likely_cause="Skill tokens were not normalised: 'Node.js' vs 'nodejs', 'JS' vs "
        "'javascript'.",
        diagnosis="Print ParsedResume.skills; compare against ParsedJD.required_skills "
        "as sets and look at the diff.",
        fix="Extend SKILL_ALIASES and lower-case/strip punctuation on both sides before "
        "comparing. Add a regression test with the failing resume.",
        severity="High",
    ),
    TroubleshootingEntry(
        symptom="years_experience is 0.0 on an obviously senior CV",
        module="parsers",
        likely_cause="The date range uses a format the regex does not cover "
        "(e.g. 'Mar'19 - Present').",
        diagnosis="Run the parser over the raw section text and log the matched spans.",
        fix="Add the pattern to DATE_PATTERNS and treat 'Present'/'Current'/'Till date' "
        "as today. Return None, not 0.0, when nothing parses.",
        severity="High",
    ),
    TroubleshootingEntry(
        symptom="Almost everyone lands in MANUAL_REVIEW",
        module="screening_ai",
        likely_cause="The SHORTLIST and REJECT thresholds sit too close together, so the "
        "middle band swallows the distribution.",
        diagnosis="Histogram the total scores; overlay the two thresholds.",
        fix="Re-run the Day 17 threshold sweep on the labelled set and pick the pair "
        "that maximises F1 while keeping the review band under ~20%.",
        severity="Medium",
    ),
    TroubleshootingEntry(
        symptom="Log file contains every line twice",
        module="utils",
        likely_cause="get_logger() added a second handler to an already-configured logger.",
        diagnosis="Check len(logger.handlers) at startup - it should be 2 (console + file).",
        fix="Keep the 'if logger.handlers: return logger' guard at the top of get_logger().",
        severity="Low",
    ),
    TroubleshootingEntry(
        symptom="FileNotFoundError for data/sample_resume.txt when run from another folder",
        module="utils",
        likely_cause="A module built a relative path instead of going through utils.config.",
        diagnosis="grep for open( and Path( with a literal 'data/' prefix.",
        fix="Resolve everything from config.PROJECT_ROOT. This is why the convention exists.",
        severity="Medium",
    ),
    TroubleshootingEntry(
        symptom="job_id stays PENDING forever",
        module="api",
        likely_cause="The background task raised before writing a result and the exception "
        "was swallowed by the task runner.",
        diagnosis="Search logs/ai_system.log for the job_id; an unhandled traceback will "
        "be the last line for it.",
        fix="Wrap the worker body in try/except, persist a FAILED status with the error, "
        "and surface it on the status endpoint.",
        severity="High",
    ),
    TroubleshootingEntry(
        symptom="A protected-attribute proxy is influencing scores",
        module="scoring",
        likely_cause="Candidate name, address or institution prestige leaked into the "
        "text used for semantic similarity.",
        diagnosis="Re-score with the Day 15 masking enabled and diff the totals; any "
        "systematic shift is the leak.",
        fix="Mask name/gender/location/institution before embedding, not after. Keep the "
        "masking step inside the scorer so it cannot be skipped by a caller.",
        severity="High",
    ),
    TroubleshootingEntry(
        symptom="Throughput collapses on large batches",
        module="ats_engine",
        likely_cause="Documents are fully materialised in a list before processing.",
        diagnosis="tracemalloc peak grows linearly with corpus size.",
        fix="Use the Day 18 streaming generator path and pre-compiled patterns; process "
        "and discard, rather than accumulate.",
        severity="Medium",
    ),
]


# ============================================================================
# 4. ARCHITECTURE DIAGRAMS
# ============================================================================

COLORS = {
    "bg": "#F7F8FA",
    "box": "#E8EEFC",
    "box_edge": "#3B5FE0",
    "accent": "#3B5FE0",
    "accent2": "#16A085",
    "warn": "#E67E22",
    "muted": "#94A3B8",
    "text": "#1F2937",
}

LAYER_COLORS = {
    "Interface": "#DBEAFE",
    "Ingestion": "#DCFCE7",
    "Intelligence": "#FEF3C7",
    "Decision": "#FCE7F3",
}


def _mpl():
    """Import matplotlib lazily so the rest of the file runs without it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    return plt


def _box(ax, x, y, w, h, text, fc=None, ec=None, fontsize=9.5, fontweight="bold"):
    from matplotlib.patches import FancyBboxPatch

    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.6,
        edgecolor=ec or COLORS["box_edge"],
        facecolor=fc or COLORS["box"],
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=COLORS["text"])


def _arrow(ax, x1, y1, x2, y2, color=None, style="-|>", lw=1.5, ls="-", rad=0.0):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
        linewidth=lw, color=color or COLORS["accent"], linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2,
    ))


def _edge_point(cx, cy, w, h, tx, ty):
    """Where the ray from a box centre toward (tx, ty) exits that box.

    Used so dependency arrows start and stop at box borders instead of being
    drawn centre-to-centre straight through the boxes in between.
    """
    dx, dy = tx - cx, ty - cy
    if dx == 0 and dy == 0:
        return cx, cy
    sx = (w / 2) / abs(dx) if dx else float("inf")
    sy = (h / 2) / abs(dy) if dy else float("inf")
    s = min(sx, sy)
    return cx + dx * s, cy + dy * s


def _canvas(plt, w, h, xlim, ylim, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, ylim)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_title(title, fontsize=13, fontweight="bold", color=COLORS["text"], pad=12)
    return fig, ax


def fig1_system_context(plt) -> Path:
    """C4-style context diagram: who talks to the ATS and what crosses the boundary."""
    fig, ax = _canvas(plt, 11, 6.2, 11, 6.2, "Figure 1 - ATS System Context")

    from matplotlib.patches import FancyBboxPatch

    boundary = FancyBboxPatch((3.1, 0.5), 4.8, 5.0,
                              boxstyle="round,pad=0.05,rounding_size=0.15",
                              linewidth=1.8, edgecolor=COLORS["muted"],
                              facecolor=COLORS["bg"], linestyle="--")
    ax.add_patch(boundary)
    ax.text(5.5, 5.25, "ATS System Boundary", ha="center", fontsize=9,
            style="italic", color=COLORS["muted"])

    _box(ax, 0.2, 3.8, 2.5, 0.9, "Recruiter\n(web client)", fc="#FFF7ED", ec=COLORS["warn"])
    _box(ax, 0.2, 2.2, 2.5, 0.9, "Candidate\n(applies)", fc="#FFF7ED", ec=COLORS["warn"])
    _box(ax, 0.2, 0.6, 2.5, 0.9, "HR System\n(external ATS/HRIS)", fc="#FFF7ED", ec=COLORS["warn"])

    _box(ax, 3.4, 4.2, 4.2, 0.8, "API Layer  (FastAPI)", fc=LAYER_COLORS["Interface"])
    _box(ax, 3.4, 3.1, 4.2, 0.8, "Parsing + Matching + Scoring", fc=LAYER_COLORS["Intelligence"])
    _box(ax, 3.4, 2.0, 4.2, 0.8, "Screening + Interview AI", fc=LAYER_COLORS["Decision"])
    _box(ax, 3.4, 0.9, 4.2, 0.8, "Storage  (documents, scorecards, logs)", fc="#F1F5F9",
         ec=COLORS["muted"])

    _box(ax, 8.3, 3.8, 2.5, 0.9, "Reporting\n& dashboards", fc="#ECFDF5", ec=COLORS["accent2"])
    _box(ax, 8.3, 2.2, 2.5, 0.9, "Audit / fairness\nreview", fc="#ECFDF5", ec=COLORS["accent2"])

    _arrow(ax, 2.7, 4.25, 3.4, 4.6)
    _arrow(ax, 2.7, 2.65, 3.4, 4.4)
    _arrow(ax, 2.7, 1.05, 3.4, 1.3, color=COLORS["muted"], style="<|-|>")
    _arrow(ax, 5.5, 4.2, 5.5, 3.9)
    _arrow(ax, 5.5, 3.1, 5.5, 2.8)
    _arrow(ax, 5.5, 2.0, 5.5, 1.7)
    _arrow(ax, 7.6, 4.6, 8.3, 4.25, color=COLORS["accent2"])
    _arrow(ax, 7.6, 2.4, 8.3, 2.65, color=COLORS["accent2"])

    ax.text(3.05, 4.78, "upload / poll", fontsize=7.5, ha="right", color=COLORS["text"])
    ax.text(8.1, 4.85, "scorecards", fontsize=7.5, ha="center", color=COLORS["accent2"])

    return _save(fig, "fig1_system_context.png")


def fig2_pipeline_dataflow(plt) -> Path:
    """The end-to-end pipeline with the data contract that crosses each hop."""
    fig, ax = _canvas(plt, 13, 5.9, 13, 5.9,
                      "Figure 2 - End-to-End Pipeline and Data Contracts")

    stages = [
        ("Upload\n(api)", "Interface"),
        ("Parse\n(parsers)", "Ingestion"),
        ("Match\n(ats_engine)", "Intelligence"),
        ("Score\n(scoring)", "Intelligence"),
        ("Screen\n(screening_ai)", "Decision"),
        ("Interview Qs\n(interview_ai)", "Decision"),
    ]
    contracts = ["RawDocument", "ParsedResume\n+ ParsedJD", "MatchResult",
                 "ScoreCard", "Decision"]

    # Layer legend along the top.
    ax.text(0.35, 5.12, "Layers:", fontsize=8.5, fontweight="bold", color=COLORS["text"])
    for i, (lab, col) in enumerate(LAYER_COLORS.items()):
        _box(ax, 1.35 + i * 2.1, 5.0, 1.9, 0.42, lab, fc=col, fontsize=8)

    x, w, gap, y = 0.35, 1.75, 0.36, 2.9
    centres = []
    for i, (label, layer) in enumerate(stages):
        cx = x + i * (w + gap)
        centres.append(cx + w / 2)
        _box(ax, cx, y, w, 1.0, label, fc=LAYER_COLORS[layer], fontsize=9)

    # The contract crossing each hop, called out above the row so the label has
    # room to breathe; the dotted tick ties it back to its arrow.
    for i, c in enumerate(contracts):
        x1 = centres[i] + w / 2
        x2 = centres[i + 1] - w / 2
        mid = (x1 + x2) / 2
        _arrow(ax, x1, y + 0.5, x2, y + 0.5)
        ax.plot([mid, mid], [y + 1.02, y + 1.26], color=COLORS["accent"],
                linewidth=0.8, linestyle=":")
        ax.text(mid, y + 1.32, c, ha="center", va="bottom",
                fontsize=7, color=COLORS["accent"], fontweight="bold")

    # Cross-cutting concerns sit under everything.
    _box(ax, 0.35, 1.45, centres[-1] + w / 2 - 0.35, 0.65,
         "utils.logger  (rotating file + console)      |      utils.config  (PROJECT_ROOT-relative paths)",
         fc="#F1F5F9", ec=COLORS["muted"], fontsize=8.5, fontweight="normal")
    for cx in centres:
        _arrow(ax, cx, y, cx, 2.1, color=COLORS["muted"], lw=0.9, ls=":", style="-|>")

    ax.text(0.35, 0.85, "Every stage is swappable: the contract above the arrow is the "
                        "only thing a replacement must honour.",
            fontsize=8.5, style="italic", color=COLORS["text"])

    return _save(fig, "fig2_pipeline_dataflow.png")


def fig3_module_dependencies(plt) -> Path:
    """Dependency graph generated from ModuleSpec.depends_on - never hand-drawn."""
    fig, ax = _canvas(plt, 10.5, 7.4, 11.0, 7.4,
                      "Figure 3 - Module Dependency Graph (generated from the registry)")

    # Laid out as a topological spine: the longest dependency chain runs straight
    # down the middle, and the edges that skip levels arc out to the right, so no
    # line is ever drawn through a box it has nothing to do with.
    pos = {
        "api": (3.6, 5.80),
        "screening_ai": (3.6, 4.75),
        "scoring": (3.6, 3.70),
        "ats_engine": (3.6, 2.65),
        "parsers": (3.6, 1.60),
        "utils": (3.6, 0.55),
        "interview_ai": (0.3, 2.65),
    }
    w, h = 2.6, 0.72

    # Edges that skip a level cannot run down the spine without crossing the
    # boxes in between, so each gets its own vertical lane out to the right.
    LANES = {
        ("api", "scoring"): 6.85,
        ("api", "parsers"): 7.55,
        ("scoring", "utils"): 8.25,
        ("ats_engine", "utils"): 8.95,
    }
    right_edge = 3.6 + w

    for key, (px, py) in pos.items():
        m = MODULES_BY_KEY[key]
        label = f"{textwrap.fill(m.title, 20)}\n{m.key}"
        _box(ax, px, py, w, h, label, fc=LAYER_COLORS[m.layer], fontsize=8.5)

    for m in MODULES:
        if m.key not in pos:
            continue
        cx1, cy1 = pos[m.key][0] + w / 2, pos[m.key][1] + h / 2
        for dep in m.depends_on:
            if dep not in pos:
                continue
            cx2, cy2 = pos[dep][0] + w / 2, pos[dep][1] + h / 2
            lane = LANES.get((m.key, dep))
            if lane is not None:
                # Manhattan route: out of the source's right edge, down the lane,
                # back into the target's right edge.
                y_src, y_dst = cy1 + 0.10, cy2 - 0.10
                ax.plot([right_edge, lane], [y_src, y_src],
                        color=COLORS["muted"], linewidth=1.2)
                ax.plot([lane, lane], [y_src, y_dst],
                        color=COLORS["muted"], linewidth=1.2)
                _arrow(ax, lane, y_dst, right_edge, y_dst,
                       color=COLORS["muted"], lw=1.2)
            else:
                # Clip to the box borders so arrows touch edges, not centres.
                sx, sy = _edge_point(cx1, cy1, w, h, cx2, cy2)
                ex, ey = _edge_point(cx2, cy2, w, h, cx1, cy1)
                _arrow(ax, sx, sy, ex, ey, color=COLORS["muted"], lw=1.2)

    ax.text(0.3, 0.05, "Arrows point from a module to what it depends on. The graph is "
                       "acyclic and utils is a leaf -\nthat is the property that keeps "
                       "each module independently testable and replaceable.",
            fontsize=8.5, style="italic", color=COLORS["text"])
    return _save(fig, "fig3_module_dependencies.png")


def fig4_scoring_waterfall(plt, card: ScoreCard) -> Path:
    """How the worked example's 0-100 score is actually assembled."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2),
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor("white")
    fig.suptitle("Figure 4 - Scoring Logic: Weighted Contribution Waterfall",
                 fontsize=13, fontweight="bold", color=COLORS["text"])

    labels = [PARAMS_BY_KEY[p].label for p in card.contributions]
    values = list(card.contributions.values())
    palette = ["#3B5FE0", "#16A085", "#E67E22", "#8B5CF6"]

    running = 0.0
    for i, (lab, val) in enumerate(zip(labels, values)):
        ax1.bar(i, val, bottom=running, color=palette[i], edgecolor="white", width=0.62)
        ax1.text(i, running + val / 2, f"{val:.1f}", ha="center", va="center",
                 color="white", fontweight="bold", fontsize=10)
        running += val
    ax1.bar(len(values), running, color=COLORS["text"], edgecolor="white", width=0.62)
    ax1.text(len(values), running / 2, f"{running:.1f}", ha="center", va="center",
             color="white", fontweight="bold", fontsize=11)

    ax1.set_xticks(range(len(values) + 1))
    ax1.set_xticklabels([textwrap.fill(l, 12) for l in labels] + ["TOTAL"], fontsize=8.5)
    ax1.set_ylabel("Points contributed (of 100)", fontsize=9.5)
    ax1.set_ylim(0, 100)
    ax1.axhline(70, color=COLORS["accent2"], linestyle="--", linewidth=1.2)
    ax1.text(-0.42, 71.5, "SHORTLIST >= 70", fontsize=8,
             color=COLORS["accent2"], ha="left", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_axisbelow(True)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # Right panel: raw component vs applied weight, the two inputs to every bar.
    y = range(len(labels))
    raws = [card.components[p] for p in card.contributions]
    wts = [card.weights[p] for p in card.contributions]
    ax2.barh([i + 0.19 for i in y], raws, height=0.34, color="#93C5FD",
             label="raw sub-score (0-1)")
    ax2.barh([i - 0.19 for i in y], wts, height=0.34, color="#FCA5A5",
             label="applied weight")
    for i, (r, wv) in enumerate(zip(raws, wts)):
        ax2.text(r + 0.02, i + 0.19, f"{r:.2f}", va="center", fontsize=8.5)
        ax2.text(wv + 0.02, i - 0.19, f"{wv:.2f}", va="center", fontsize=8.5)
    ax2.set_yticks(list(y))
    ax2.set_yticklabels([textwrap.fill(l, 16) for l in labels], fontsize=8.5)
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("value", fontsize=9.5)
    ax2.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12),
               ncol=2, frameon=False)
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, "fig4_scoring_waterfall.png")


def fig5_request_sequence(plt) -> Path:
    """Sequence diagram for the async upload -> score -> shortlist round trip."""
    fig, ax = _canvas(plt, 12, 6.6, 12, 6.6,
                      "Figure 5 - Request Sequence (asynchronous scoring)")

    actors = ["Recruiter", "API", "Worker", "Parser", "Matcher+Scorer", "Store"]
    xs = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
    top, bottom = 5.9, 0.6

    for name, x in zip(actors, xs):
        _box(ax, x - 0.78, top, 1.56, 0.5, name, fontsize=8.5)
        ax.plot([x, x], [bottom, top], color=COLORS["muted"], linewidth=1.0,
                linestyle="--", zorder=0)

    steps = [
        (0, 1, 5.45, "POST /resumes (file)"),
        (1, 5, 5.05, "persist RawDocument"),
        (1, 0, 4.65, "202 Accepted {job_id}"),
        (1, 2, 4.25, "dispatch(job_id)"),
        (2, 3, 3.85, "parse_resume / parse_jd"),
        (3, 4, 3.45, "ParsedResume + ParsedJD"),
        (4, 5, 3.05, "write ScoreCard + Decision"),
        (0, 1, 2.55, "GET /resumes/{job_id}/status"),
        (1, 5, 2.15, "read status"),
        (1, 0, 1.75, "200 {status: COMPLETE}"),
        (0, 1, 1.35, "POST /shortlist"),
        (1, 0, 0.95, "200 ranked candidates"),
    ]
    for a, b, y, label in steps:
        x1, x2 = xs[a], xs[b]
        dashed = "Accepted" in label or "200" in label
        _arrow(ax, x1, y, x2, y,
               color=COLORS["accent2"] if dashed else COLORS["accent"],
               ls="--" if dashed else "-", lw=1.3)
        ax.text((x1 + x2) / 2, y + 0.09, label, ha="center", fontsize=7.6,
                color=COLORS["text"])

    ax.text(0.2, 0.25, "Solid = request, dashed = response. The 202 returns immediately; "
                       "scoring happens off the request path, which is why status polling exists.",
            fontsize=8.2, style="italic", color=COLORS["text"])
    return _save(fig, "fig5_request_sequence.png")


def fig6_deployment_topology(plt) -> Path:
    """Where the code runs, and what has to be shared for scores to be reproducible."""
    fig, ax = _canvas(plt, 11.5, 6.5, 11.5, 6.5, "Figure 6 - Deployment Topology")

    from matplotlib.patches import FancyBboxPatch

    for x, w, label, col in [(0.3, 3.1, "Client tier", "#FFF7ED"),
                             (3.7, 4.2, "Application tier", "#EFF6FF"),
                             (8.2, 3.0, "Data tier", "#F1F5F9")]:
        ax.add_patch(FancyBboxPatch((x, 0.62), w, 4.6,
                                    boxstyle="round,pad=0.05,rounding_size=0.15",
                                    linewidth=1.4, edgecolor=COLORS["muted"],
                                    facecolor=col, alpha=0.45, linestyle="--"))
        ax.text(x + w / 2, 5.3, label, ha="center", fontsize=9.5,
                fontweight="bold", color=COLORS["muted"])

    _box(ax, 0.6, 3.9, 2.5, 0.8, "Recruiter browser", fc="#FFEDD5", ec=COLORS["warn"])
    _box(ax, 0.6, 2.5, 2.5, 0.8, "Careers portal", fc="#FFEDD5", ec=COLORS["warn"])

    _box(ax, 4.0, 4.2, 3.6, 0.7, "Load balancer / reverse proxy", fc="#DBEAFE")
    _box(ax, 4.0, 3.1, 1.7, 0.8, "API pod 1", fc="#DBEAFE")
    _box(ax, 5.9, 3.1, 1.7, 0.8, "API pod 2", fc="#DBEAFE")
    _box(ax, 4.0, 1.9, 3.6, 0.8, "Scoring worker pool\n(async, horizontally scaled)",
         fc="#FEF3C7", fontsize=8.5)
    _box(ax, 4.0, 0.8, 3.6, 0.7, "Shared model artefacts\n(vectoriser, weights)",
         fc="#FEF3C7", fontsize=8.5)

    _box(ax, 8.5, 3.9, 2.4, 0.8, "Document store\n(resumes, JDs)", fc="#E2E8F0",
         ec=COLORS["muted"], fontsize=8.5)
    _box(ax, 8.5, 2.6, 2.4, 0.8, "Scorecard DB\n(+ audit trail)", fc="#E2E8F0",
         ec=COLORS["muted"], fontsize=8.5)
    _box(ax, 8.5, 1.3, 2.4, 0.8, "Log store\nai_system.log", fc="#E2E8F0",
         ec=COLORS["muted"], fontsize=8.5)

    _arrow(ax, 3.1, 4.3, 4.0, 4.55)
    _arrow(ax, 3.1, 2.9, 4.0, 4.45)
    _arrow(ax, 5.0, 4.2, 4.85, 3.9)
    _arrow(ax, 6.6, 4.2, 6.75, 3.9)
    _arrow(ax, 5.8, 3.1, 5.8, 2.7)
    _arrow(ax, 5.8, 1.9, 5.8, 1.5, color=COLORS["warn"], style="<|-|>")
    _arrow(ax, 7.6, 2.3, 8.5, 3.0)
    _arrow(ax, 7.6, 2.2, 8.5, 1.7)
    _arrow(ax, 7.6, 3.5, 8.5, 4.3)

    ax.text(0.3, 0.06, "The model artefacts box is the one that bites: if each worker fits "
                       "its own vectoriser, identical resumes\nscore differently depending "
                       "on which pod answered. Fit once, persist, mount read-only.",
            fontsize=8.2, style="italic", color=COLORS["text"])
    return _save(fig, "fig6_deployment_topology.png")


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def generate_all_figures(card: ScoreCard) -> list[Path]:
    plt = _mpl()
    return [
        fig1_system_context(plt),
        fig2_pipeline_dataflow(plt),
        fig3_module_dependencies(plt),
        fig4_scoring_waterfall(plt, card),
        fig5_request_sequence(plt),
        fig6_deployment_topology(plt),
    ]


# ============================================================================
# 5. DEVELOPER GUIDE GENERATION
# ============================================================================


def build_developer_guide() -> str:
    """Render DEVELOPER_GUIDE.md from the registries above."""
    out: list[str] = []
    w = out.append

    w(f"# ATS Developer Guide\n")
    w(f"_Generated by `ats_documentation.py` v{DOC_VERSION} on {DOC_DATE}. "
      f"Do not hand-edit: regenerate instead._\n")

    w("## 1. Getting started\n")
    w("```bash")
    w("cd zepath-ai-recruitment-system/zecpath-ai-recruitment-system/ai_recruitment_system")
    w("python -m venv venv")
    w("venv\\Scripts\\activate          # Windows")
    w("pip install -r requirements.txt")
    w("python main.py                  # sample end-to-end run")
    w("pytest tests/ -v                # full test suite")
    w("```\n")

    w("## 2. Module reference\n")
    for m in MODULES:
        w(f"### `{m.import_path}` - {m.title}\n")
        w(f"- **Layer:** {m.layer}")
        w(f"- **Responsibility:** {m.responsibility}")
        w(f"- **Consumes:** {', '.join(m.inputs) or 'nothing'}")
        w(f"- **Produces:** {', '.join(m.outputs) or 'nothing'}")
        w(f"- **Depends on:** {', '.join(m.depends_on) or 'nothing (leaf)'}")
        w(f"- **Entry points:**")
        for e in m.entry_points:
            w(f"  - `{e}`")
        if m.extension_point:
            w(f"- **How to extend:** {m.extension_point}")
        if m.failure_modes:
            w(f"- **Known failure modes:**")
            for f_ in m.failure_modes:
                w(f"  - {f_}")
        w("")

    w("## 3. Data contracts\n")
    for c in CONTRACTS:
        w(f"### {c.name}\n")
        w(f"Produced by `{c.produced_by}`, consumed by "
          f"{', '.join('`' + x + '`' for x in c.consumed_by)}.\n")
        w("| Field | Type / meaning |")
        w("|---|---|")
        for k, v in c.field_table():
            w(f"| `{k}` | {v} |")
        w("")

    w("## 4. Scoring logic\n")
    w("The score is a weighted sum of four components, each normalised to [0, 1]:\n")
    w("```")
    w("total = 100 * SUM( weight_p * component_p )     for p in SCORING_PARAMETERS")
    w("```\n")
    w("| Parameter | Default weight | What it measures | Why this weight |")
    w("|---|---|---|---|")
    for p in SCORING_PARAMETERS:
        w(f"| {p.label} | {p.default_weight:.2f} | {p.description} | {p.rationale} |")
    w("")
    w("Weights are per-role (`WeightConfig.for_role`) and always normalised to sum to "
      "1.0, so the 0-100 range holds by construction.\n")
    w("**Missing-data policy.** A component with no evidence returns `None` and is "
      "recorded as a neutral `0.5`, not `0.0`. Scoring an unknown as zero punishes the "
      "candidate for a parser shortcoming - a fairness bug rather than a scoring "
      "decision. `ScoreCard.missing_data` always names the affected parameters.\n")

    w("### Adding a scoring parameter\n")
    w("1. Append a `ScoringParameter` to `SCORING_PARAMETERS`.")
    w("2. Add the matching component method on `ExplainableScorer` returning `float | None`.")
    w("3. Compute it in `ExplainableScorer.score()` and add it to the `raw` dict.")
    w("4. Re-run the Day 17 threshold sweep - the score distribution has shifted.")
    w("5. Add a test asserting the new component's boundary values (0, 1 and `None`).\n")
    w("The weight config, the audit trail and Figure 4 all read from the registry, so "
      "they pick the new parameter up with no further changes.\n")

    w("## 5. Conventions\n")
    w("- PEP 8; `snake_case` functions, `PascalCase` classes; docstring on every module "
      "and public function.")
    w("- Single responsibility per module; do not reach across module boundaries.")
    w("- All logging via `utils.logger.get_logger(__name__)` - never bare `print`.")
    w("- All paths resolved from `utils.config.PROJECT_ROOT` - never hardcode.")
    w("- Every new feature ships with a test under `tests/`.\n")

    w("## 6. Troubleshooting\n")
    w("| Symptom | Module | Likely cause | Fix | Severity |")
    w("|---|---|---|---|---|")
    for t in TROUBLESHOOTING:
        w(f"| {t.symptom} | `{t.module}` | {t.likely_cause} | {t.fix} | {t.severity} |")
    w("")

    w("## 7. Knowledge-transfer checklist\n")
    for item in KT_CHECKLIST:
        w(f"- [ ] {item}")
    w("")
    return "\n".join(out)


KT_CHECKLIST = [
    "Clone both repos and run `python main.py` plus `pytest tests/ -v` to a green suite.",
    "Read Figure 2, then trace one resume through the pipeline with a debugger.",
    "Reproduce the worked example score and explain each of the four contributions.",
    "Change one weight in WeightConfig.for_role and observe the shortlist band move.",
    "Break the parser deliberately and confirm ScoreCard.missing_data reports it.",
    "Locate logs/ai_system.log and find a single job_id end to end.",
    "Walk two entries of the troubleshooting table and confirm the diagnosis steps work.",
    "Add a throwaway scoring parameter end to end, then revert it.",
]


# ============================================================================
# 6. MAIN
# ============================================================================


def main() -> None:
    print("=" * 70)
    print("Day 19 - ATS Documentation & Knowledge Transfer")
    print("=" * 70)

    # --- scoring logic, demonstrated on the worked example ---------------
    scorer = ExplainableScorer(WeightConfig.default())
    card = scorer.score(**WORKED_EXAMPLE)
    print("\n[1] Scoring logic - worked example\n")
    print(card.explain())

    print("\n[2] Same candidate under per-role weight profiles\n")
    role_scores = {}
    for role in ("default", "fresher", "senior", "non_tech"):
        cfg = WeightConfig.default() if role == "default" else WeightConfig.for_role(role)
        rc = ExplainableScorer(cfg).score(**WORKED_EXAMPLE)
        role_scores[role] = rc.total
        print(f"    {role:<10} -> {rc.total:5.1f} / 100")
    print("\n    The candidate is unchanged; only the weighting of what we value moved.")
    print("    This is why every scorecard stores the weights it was scored under.")

    # --- architecture diagrams -------------------------------------------
    print("\n[3] Rendering architecture diagrams")
    try:
        figures = generate_all_figures(card)
        for p in figures:
            print(f"    wrote {p.relative_to(OUT_DIR)}")
    except ImportError:
        figures = []
        print("    matplotlib not installed - skipping diagrams "
              "(everything else still runs)")

    # --- developer guide --------------------------------------------------
    print("\n[4] Generating developer guide")
    guide_path = OUT_DIR / "DEVELOPER_GUIDE.md"
    guide_path.write_text(build_developer_guide(), encoding="utf-8")
    print(f"    wrote {guide_path.name} "
          f"({len(guide_path.read_text(encoding='utf-8').splitlines())} lines)")

    # --- manifest ---------------------------------------------------------
    manifest = {
        "document": "Day 19 - ATS Documentation & Knowledge Transfer",
        "version": DOC_VERSION,
        "generated": DOC_DATE,
        "modules": [
            {"key": m.key, "title": m.title, "layer": m.layer,
             "depends_on": m.depends_on, "inputs": m.inputs, "outputs": m.outputs,
             "entry_points": m.entry_points}
            for m in MODULES
        ],
        "data_contracts": [
            {"name": c.name, "produced_by": c.produced_by,
             "consumed_by": c.consumed_by, "field_count": len(c.fields)}
            for c in CONTRACTS
        ],
        "scoring": {
            "formula": "total = 100 * SUM(weight_p * component_p)",
            "parameters": [
                {"key": p.key, "label": p.label, "default_weight": p.default_weight}
                for p in SCORING_PARAMETERS
            ],
            "neutral_value_for_missing_data": ExplainableScorer.NEUTRAL,
            "worked_example": {
                "inputs": {k: v for k, v in WORKED_EXAMPLE.items()},
                "components": card.components,
                "contributions": {k: round(v, 2) for k, v in card.contributions.items()},
                "total": card.total,
                "by_role_profile": role_scores,
            },
        },
        "troubleshooting_entries": len(TROUBLESHOOTING),
        "figures": [p.name for p in figures],
        "artifacts": ["DEVELOPER_GUIDE.md", "documentation_manifest.json"],
    }
    manifest_path = OUT_DIR / "documentation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[5] wrote {manifest_path.name}")

    print("\n" + "=" * 70)
    print(f"Done. {len(MODULES)} modules, {len(CONTRACTS)} data contracts, "
          f"{len(SCORING_PARAMETERS)} scoring parameters,")
    print(f"      {len(TROUBLESHOOTING)} troubleshooting entries, {len(figures)} figures.")
    print("=" * 70)


if __name__ == "__main__":
    main()
