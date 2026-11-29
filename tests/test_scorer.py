"""Tests for scoring/scorer.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scoring.scorer import compute_final_score


def test_compute_final_score_advance_with_interview():
    result = compute_final_score(ats_coverage=1.0, screening_decision="ADVANCE", interview_score=1.0)
    assert result["final_score"] == 100.0


def test_compute_final_score_reject():
    result = compute_final_score(ats_coverage=0.0, screening_decision="REJECT", interview_score=0.0)
    assert result["final_score"] == 0.0


def test_compute_final_score_without_interview():
    result = compute_final_score(ats_coverage=1.0, screening_decision="ADVANCE")
    assert result["final_score"] == 100.0
    assert result["weights_used"]["interview"] == 0.0


if __name__ == "__main__":
    test_compute_final_score_advance_with_interview()
    test_compute_final_score_reject()
    test_compute_final_score_without_interview()
    print("All scorer tests passed.")
