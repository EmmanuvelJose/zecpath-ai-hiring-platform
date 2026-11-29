"""
screener.py

Screening AI: takes an ATS match report and candidate profile and decides
whether to advance, reject, or flag-for-review a candidate. This is a
sample rule-based stand-in for a future ML/LLM-based screening model.
"""

from utils.logger import get_logger

logger = get_logger(__name__)

SCREENING_THRESHOLDS = {
    "advance": 0.75,
    "review": 0.5,
}


def screen_candidate(match_report: dict) -> dict:
    """Return a screening decision based on the ATS match report."""
    coverage = match_report.get("required_coverage", 0.0)

    if coverage >= SCREENING_THRESHOLDS["advance"]:
        decision = "ADVANCE"
    elif coverage >= SCREENING_THRESHOLDS["review"]:
        decision = "MANUAL_REVIEW"
    else:
        decision = "REJECT"

    result = {
        "candidate_name": match_report.get("candidate_name"),
        "job_id": match_report.get("job_id"),
        "coverage": coverage,
        "decision": decision,
        "missing_required": match_report.get("missing_required", []),
    }

    logger.info("Screening decision for %s: %s (coverage=%.2f)",
                result["candidate_name"], decision, coverage)
    return result


if __name__ == "__main__":
    sample_report = {
        "candidate_name": "Jordan Lee",
        "job_id": "JOB-1001",
        "required_coverage": 0.8,
        "missing_required": [],
    }
    print(screen_candidate(sample_report))
