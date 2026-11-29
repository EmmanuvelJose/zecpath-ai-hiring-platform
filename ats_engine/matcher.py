"""
matcher.py

Core Applicant Tracking System (ATS) logic: compares a parsed candidate
profile against a normalized job description and produces a match report.
"""

from utils.logger import get_logger

logger = get_logger(__name__)


def compute_skill_overlap(candidate_skills: list, required_skills: set, preferred_skills: set) -> dict:
    """Return counts and lists of matched/missing skills."""
    candidate_set = {s.lower() for s in candidate_skills}

    matched_required = candidate_set & required_skills
    missing_required = required_skills - candidate_set
    matched_preferred = candidate_set & preferred_skills

    return {
        "matched_required": sorted(matched_required),
        "missing_required": sorted(missing_required),
        "matched_preferred": sorted(matched_preferred),
        "required_coverage": len(matched_required) / len(required_skills) if required_skills else 1.0,
    }


def match_candidate_to_job(candidate: dict, jd_normalized: dict) -> dict:
    """Produce a full ATS match report for one candidate against one JD."""
    logger.info(
        "Matching candidate=%s against job_id=%s",
        candidate.get("name", "Unknown"),
        jd_normalized.get("job_id"),
    )

    overlap = compute_skill_overlap(
        candidate.get("skills", []),
        jd_normalized.get("required_skills", set()),
        jd_normalized.get("preferred_skills", set()),
    )

    report = {
        "candidate_name": candidate.get("name"),
        "job_id": jd_normalized.get("job_id"),
        "job_title": jd_normalized.get("title"),
        **overlap,
        "is_eligible": overlap["required_coverage"] >= 0.5,
    }

    logger.info("Match result for %s: eligible=%s coverage=%.2f",
                report["candidate_name"], report["is_eligible"], report["required_coverage"])
    return report


if __name__ == "__main__":
    sample_candidate = {"name": "Jordan Lee", "skills": ["Python", "SQL", "Git"]}
    sample_jd = {
        "job_id": "JOB-1001",
        "title": "Backend Software Engineer",
        "required_skills": {"python", "sql", "rest apis", "docker"},
        "preferred_skills": {"machine learning", "aws"},
    }
    print(match_candidate_to_job(sample_candidate, sample_jd))
