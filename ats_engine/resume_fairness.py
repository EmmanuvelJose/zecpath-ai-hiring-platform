"""
Day 15 - Fairness, Normalization & Bias Reduction
===================================================
Standalone reference implementation for:
    1. Resume normalization (format standardization)
    2. Fair scoring engine (reduced keyword dependence + attribute masking)
    3. Bias indicator evaluation & documentation generator

Run directly to see a demo on a small synthetic dataset:
    python resume_fairness.py
"""

from __future__ import annotations
import re
import json
import hashlib
import math
from dataclasses import dataclass, field, asdict
from typing import Any


# ============================================================================
# 1. NORMALIZATION LOGIC
# ============================================================================

# Canonical section headers a resume can be standardized into
CANONICAL_SECTIONS = [
    "summary", "skills", "experience", "education",
    "certifications", "projects",
]

# Common section-header synonyms -> canonical name
SECTION_ALIASES = {
    "objective": "summary", "profile": "summary", "about me": "summary",
    "technical skills": "skills", "core competencies": "skills",
    "work experience": "experience", "employment history": "experience",
    "professional experience": "experience",
    "academic background": "education", "qualifications": "education",
    "certifates": "certifications", "licenses": "certifications",
}


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace/newlines produced by PDF/DOCX extraction."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_section_header(raw_header: str) -> str:
    """Map a raw, free-text section header to a canonical section name."""
    key = raw_header.strip().lower().rstrip(":")
    if key in CANONICAL_SECTIONS:
        return key
    return SECTION_ALIASES.get(key, key)


def normalize_date(raw_date: str) -> str:
    """
    Normalize varied date formats ('Jan 2021', '01/2021', '2021-01', 'Present')
    into a canonical 'YYYY-MM' (or 'present') string.
    """
    raw_date = raw_date.strip().lower()
    if raw_date in ("present", "current", "ongoing", "till date"):
        return "present"

    months = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05",
        "jun": "06", "jul": "07", "aug": "08", "sep": "09", "oct": "10",
        "nov": "11", "dec": "12",
    }
    m = re.match(r"([a-z]{3,9})\.?\s+(\d{4})", raw_date)
    if m:
        mon = months.get(m.group(1)[:3], "01")
        return f"{m.group(2)}-{mon}"

    m = re.match(r"(\d{1,2})[/-](\d{4})", raw_date)
    if m:
        return f"{m.group(2)}-{int(m.group(1)):02d}"

    m = re.match(r"(\d{4})[/-](\d{1,2})", raw_date)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"

    m = re.match(r"(\d{4})$", raw_date)
    if m:
        return f"{m.group(1)}-01"

    return raw_date  # fall back unchanged if unrecognized


def normalize_skill(raw_skill: str) -> str:
    """Standardize skill spelling/casing so 'JS', 'js', 'Javascript' converge."""
    s = raw_skill.strip().lower()
    canonical_map = {
        "js": "javascript", "ts": "typescript", "py": "python",
        "ml": "machine learning", "ai": "artificial intelligence",
        "sql server": "sql", "ms sql": "sql", "postgres": "postgresql",
        "nlp": "natural language processing",
    }
    s = canonical_map.get(s, s)
    return s.title() if len(s.split()) <= 3 else s.capitalize()


@dataclass
class NormalizedResume:
    candidate_id: str
    summary: str = ""
    skills: list[str] = field(default_factory=list)
    experience: list[dict[str, Any]] = field(default_factory=list)
    education: list[dict[str, Any]] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    total_experience_months: int = 0


def normalize_resume(raw: dict[str, Any]) -> NormalizedResume:
    """
    Convert a loosely-structured raw resume dict (as produced by a
    text/PDF parser) into the canonical NormalizedResume schema.
    """
    skills = sorted({normalize_skill(s) for s in raw.get("skills", [])})

    experience = []
    total_months = 0
    for job in raw.get("experience", []):
        start = normalize_date(job.get("start", ""))
        end = normalize_date(job.get("end", "present"))
        months = _months_between(start, end)
        total_months += months
        experience.append({
            "title": job.get("title", "").strip(),
            "company": job.get("company", "").strip(),
            "start": start,
            "end": end,
            "months": months,
            "description": normalize_whitespace(job.get("description", "")),
        })

    education = [
        {
            "degree": edu.get("degree", "").strip(),
            "institution": edu.get("institution", "").strip(),
            "year": normalize_date(str(edu.get("year", ""))),
        }
        for edu in raw.get("education", [])
    ]

    return NormalizedResume(
        candidate_id=raw.get("candidate_id", "UNKNOWN"),
        summary=normalize_whitespace(raw.get("summary", "")),
        skills=skills,
        experience=experience,
        education=education,
        certifications=[c.strip() for c in raw.get("certifications", [])],
        total_experience_months=total_months,
    )


def _months_between(start: str, end: str) -> int:
    def to_num(d):
        if d == "present":
            return 2026 * 12 + 8  # treated as "now" for the demo
        try:
            y, m = d.split("-")
            return int(y) * 12 + int(m)
        except Exception:
            return 0
    return max(0, to_num(end) - to_num(start))


# ============================================================================
# 2. BIAS-REDUCTION: MASKING NON-ESSENTIAL PERSONAL ATTRIBUTES
# ============================================================================

# Attributes that carry demographic / bias-prone signal and are not
# necessary to judge job competency.
SENSITIVE_FIELDS = ["name", "gender", "age", "photo", "date_of_birth",
                     "marital_status", "nationality", "religion", "address"]


def _anon_id(value: str, salt: str = "day15") -> str:
    h = hashlib.sha256((salt + value).encode()).hexdigest()[:6].upper()
    return f"CAND-{h}"


def mask_personal_attributes(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Return a copy of the raw resume with non-essential, bias-prone personal
    attributes removed or irreversibly pseudonymized. Only job-relevant
    fields are preserved for scoring.
    """
    masked = dict(raw)
    name = masked.get("name", "unknown")
    masked["candidate_id"] = _anon_id(name)

    for field_name in SENSITIVE_FIELDS:
        if field_name in masked:
            if field_name == "address":
                masked[field_name] = _region_only(masked[field_name])
            else:
                masked[field_name] = None  # fully removed from scoring input

    # Company names are generalized so scoring isn't swayed by employer prestige/bias
    for job in masked.get("experience", []):
        if "company" in job:
            job["company"] = _anon_id(job["company"], salt="company")

    return masked


def _region_only(address: str) -> str:
    """Keep only a coarse region signal (useful for logistics, not identity)."""
    parts = [p.strip() for p in address.split(",")]
    return f"Region: {parts[-1]}" if parts else "Region: Unknown"


# ============================================================================
# 3. FAIR SCORING ENGINE (reduced keyword over-dependence)
# ============================================================================

@dataclass
class ScoreBreakdown:
    keyword_match: float
    semantic_relevance: float
    experience_quality: float
    skill_depth: float
    total: float


# Balanced weights: keyword matching capped at 25% (down from a naive ~70%)
FAIR_WEIGHTS = {
    "keyword_match": 0.25,
    "semantic_relevance": 0.30,
    "experience_quality": 0.25,
    "skill_depth": 0.20,
}


def keyword_match_score(resume_skills: list[str], jd_keywords: list[str]) -> float:
    """Simple overlap ratio, capped so keyword-stuffing has diminishing returns."""
    if not jd_keywords:
        return 0.0
    rs = {s.lower() for s in resume_skills}
    jd = {k.lower() for k in jd_keywords}
    overlap = len(rs & jd) / len(jd)
    # Diminishing-returns cap: log-dampen scores above 70% match
    if overlap > 0.7:
        overlap = 0.7 + 0.3 * math.log10(1 + 9 * (overlap - 0.7) / 0.3)
    return round(min(overlap, 1.0) * 100, 1)


def semantic_relevance_score(resume_summary: str, jd_text: str) -> float:
    """
    Lightweight semantic overlap using word-set Jaccard similarity as a
    stand-in for an embedding-based cosine similarity model. Rewards
    conceptual relevance rather than exact keyword hits.
    """
    def tokens(t):
        return {w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 3}
    a, b = tokens(resume_summary), tokens(jd_text)
    if not a or not b:
        return 0.0
    jaccard = len(a & b) / len(a | b)
    return round(jaccard * 100, 1)


def experience_quality_score(total_months: int, relevant_months: int) -> float:
    """Rewards relevant, sustained experience rather than raw years alone."""
    if total_months == 0:
        return 0.0
    relevance_ratio = relevant_months / total_months
    tenure_factor = min(total_months / 60, 1.0)  # saturates at 5 years
    return round((0.6 * relevance_ratio + 0.4 * tenure_factor) * 100, 1)


def skill_depth_score(skills: list[str], jd_keywords: list[str]) -> float:
    """Rewards breadth beyond the minimum required keyword set (real depth)."""
    if not skills:
        return 0.0
    jd = {k.lower() for k in jd_keywords}
    extra_relevant = [s for s in skills if s.lower() not in jd]
    depth = min(len(extra_relevant) / max(len(jd), 1), 1.5)
    return round(min(depth / 1.5, 1.0) * 100, 1)


def compute_fair_score(
    resume: NormalizedResume,
    jd_keywords: list[str],
    jd_text: str,
    relevant_months: int,
    weights: dict[str, float] = FAIR_WEIGHTS,
) -> ScoreBreakdown:
    """Compute the final, weight-balanced fairness-adjusted resume score."""
    kw = keyword_match_score(resume.skills, jd_keywords)
    sem = semantic_relevance_score(resume.summary, jd_text)
    exp = experience_quality_score(resume.total_experience_months, relevant_months)
    depth = skill_depth_score(resume.skills, jd_keywords)

    total = (
        kw * weights["keyword_match"]
        + sem * weights["semantic_relevance"]
        + exp * weights["experience_quality"]
        + depth * weights["skill_depth"]
    )
    return ScoreBreakdown(kw, sem, exp, depth, round(total, 1))


# ============================================================================
# 4. BIAS INDICATOR EVALUATION & DOCUMENTATION
# ============================================================================

def disparate_impact_ratio(group_scores: dict[str, list[float]], threshold: float = 70.0) -> dict[str, float]:
    """
    EEOC-style 4/5ths rule: ratio of each group's pass rate (score >= threshold)
    to the pass rate of the highest-passing group. Ratios below 0.8 flag
    potential adverse impact.
    """
    pass_rates = {}
    for group, scores in group_scores.items():
        if not scores:
            pass_rates[group] = 0.0
            continue
        pass_rates[group] = sum(1 for s in scores if s >= threshold) / len(scores)

    if not pass_rates or max(pass_rates.values()) == 0:
        return {g: 0.0 for g in pass_rates}

    top_rate = max(pass_rates.values())
    return {g: round(r / top_rate, 3) for g, r in pass_rates.items()}


def score_gap_analysis(group_scores: dict[str, list[float]]) -> dict[str, float]:
    """Average score gap of each group relative to the highest-scoring group."""
    means = {g: (sum(s) / len(s) if s else 0.0) for g, s in group_scores.items()}
    top = max(means.values()) if means else 0.0
    return {g: round(top - m, 2) for g, m in means.items()}


def generate_bias_report(group_scores: dict[str, list[float]], threshold: float = 70.0) -> dict[str, Any]:
    """Produce a structured bias-reduction audit report (JSON-serializable)."""
    di_ratios = disparate_impact_ratio(group_scores, threshold)
    gaps = score_gap_analysis(group_scores)
    flagged = [g for g, r in di_ratios.items() if r < 0.8]

    return {
        "pass_threshold": threshold,
        "group_pass_rate_ratio": di_ratios,
        "average_score_gap": gaps,
        "groups_flagged_for_adverse_impact": flagged,
        "overall_status": "REVIEW_REQUIRED" if flagged else "PASS",
    }


def render_bias_report_markdown(report: dict[str, Any]) -> str:
    """Render the bias report as Markdown for inclusion in documentation."""
    lines = [
        "# Bias-Reduction Audit Report",
        f"**Pass threshold:** {report['pass_threshold']}",
        f"**Overall status:** {report['overall_status']}",
        "",
        "| Group | Pass-Rate Ratio (4/5ths rule) | Avg Score Gap |",
        "|---|---|---|",
    ]
    for g in report["group_pass_rate_ratio"]:
        ratio = report["group_pass_rate_ratio"][g]
        gap = report["average_score_gap"][g]
        flag = " ⚠️" if g in report["groups_flagged_for_adverse_impact"] else ""
        lines.append(f"| {g}{flag} | {ratio} | {gap} |")
    if report["groups_flagged_for_adverse_impact"]:
        lines.append("")
        lines.append(
            "> ⚠️ Groups below a 0.8 pass-rate ratio indicate potential "
            "adverse impact under the 4/5ths rule and require manual review."
        )
    return "\n".join(lines)


# ============================================================================
# DEMO
# ============================================================================

if __name__ == "__main__":
    raw_resume = {
        "candidate_id": "raw-001",
        "name": "Aditi Sharma",
        "gender": "Female",
        "age": 27,
        "address": "MG Road, Kochi, Kerala",
        "summary": "Experienced data analyst skilled in python sql and machine learning pipelines",
        "skills": ["Py", "SQL Server", "ml", "Tableau"],
        "experience": [
            {"title": "Data Analyst", "company": "Infosys",
             "start": "Jan 2022", "end": "Present",
             "description": "Built ML pipelines and SQL dashboards."}
        ],
        "education": [{"degree": "B.Tech CSE", "institution": "NIT Calicut", "year": "2021"}],
        "certifications": ["AWS Certified Data Analytics"],
    }

    jd_keywords = ["python", "sql", "machine learning", "tableau", "aws"]
    jd_text = "We need a data analyst with python, sql, and machine learning experience."

    print("=== 1. NORMALIZATION ===")
    masked = mask_personal_attributes(raw_resume)
    normalized = normalize_resume(masked)
    print(json.dumps(asdict(normalized), indent=2))

    print("\n=== 2. FAIR SCORING ===")
    breakdown = compute_fair_score(
        normalized, jd_keywords, jd_text,
        relevant_months=normalized.total_experience_months,
    )
    print(json.dumps(asdict(breakdown), indent=2))

    print("\n=== 3. BIAS-REDUCTION DOCUMENTATION ===")
    synthetic_group_scores = {
        "Group A": [82, 79, 85, 74, 88],
        "Group B": [61, 65, 58, 70, 63],
        "Group C": [78, 80, 75, 82, 77],
        "Group D": [58, 60, 55, 62, 59],
    }
    report = generate_bias_report(synthetic_group_scores)
    print(render_bias_report_markdown(report))
