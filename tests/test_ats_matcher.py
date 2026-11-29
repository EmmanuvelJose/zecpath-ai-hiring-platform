"""Tests for ats_engine/matcher.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ats_engine.matcher import match_candidate_to_job, compute_skill_overlap


def test_compute_skill_overlap_full_match():
    result = compute_skill_overlap(
        candidate_skills=["Python", "SQL"],
        required_skills={"python", "sql"},
        preferred_skills=set(),
    )
    assert result["required_coverage"] == 1.0
    assert result["missing_required"] == []


def test_compute_skill_overlap_partial_match():
    result = compute_skill_overlap(
        candidate_skills=["Python"],
        required_skills={"python", "sql"},
        preferred_skills=set(),
    )
    assert result["required_coverage"] == 0.5
    assert "sql" in result["missing_required"]


def test_match_candidate_to_job_eligibility():
    candidate = {"name": "Test Candidate", "skills": ["Python", "SQL"]}
    jd = {
        "job_id": "JOB-TEST",
        "title": "Test Role",
        "required_skills": {"python", "sql"},
        "preferred_skills": set(),
    }
    report = match_candidate_to_job(candidate, jd)
    assert report["is_eligible"] is True


if __name__ == "__main__":
    test_compute_skill_overlap_full_match()
    test_compute_skill_overlap_partial_match()
    test_match_candidate_to_job_eligibility()
    print("All ats_matcher tests passed.")
