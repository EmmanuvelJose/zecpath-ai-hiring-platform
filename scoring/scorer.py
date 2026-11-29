"""
scorer.py

Combines ATS coverage, screening decision, and (optionally) interview
performance into a single weighted candidate score out of 100.
"""

from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_WEIGHTS = {
    "ats_coverage": 0.5,
    "screening": 0.3,
    "interview": 0.2,
}

SCREENING_SCORE_MAP = {
    "ADVANCE": 1.0,
    "MANUAL_REVIEW": 0.6,
    "REJECT": 0.0,
}


def compute_final_score(
    ats_coverage: float,
    screening_decision: str,
    interview_score: float = None,
    weights: dict = None,
) -> dict:
    """
    Compute a weighted final score (0-100).
    interview_score should be 0-1 if provided; if omitted, its weight
    is redistributed proportionally across the other components.
    """
    weights = weights or DEFAULT_WEIGHTS.copy()

    if interview_score is None:
        logger.info("No interview score provided; redistributing weight")
        remaining = weights["ats_coverage"] + weights["screening"]
        weights = {
            "ats_coverage": weights["ats_coverage"] / remaining,
            "screening": weights["screening"] / remaining,
            "interview": 0.0,
        }
        interview_score = 0.0

    screening_component = SCREENING_SCORE_MAP.get(screening_decision, 0.0)

    raw_score = (
        ats_coverage * weights["ats_coverage"]
        + screening_component * weights["screening"]
        + interview_score * weights["interview"]
    )

    final_score = round(raw_score * 100, 2)

    result = {
        "final_score": final_score,
        "components": {
            "ats_coverage": ats_coverage,
            "screening_decision": screening_decision,
            "interview_score": interview_score,
        },
        "weights_used": {name: round(value, 4) for name, value in weights.items()},
    }

    logger.info("Final score computed: %.2f", final_score)
    return result


if __name__ == "__main__":
    print(compute_final_score(ats_coverage=0.8, screening_decision="ADVANCE", interview_score=0.7))
