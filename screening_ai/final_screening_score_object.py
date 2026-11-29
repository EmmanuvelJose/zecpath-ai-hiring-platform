"""
Day 26 - Final Screening Score Object
========================================
Deliverable 3 of 3 (Screening Scoring Engine).

Defines the data shape produced once per candidate call: every
per-question breakdown (deliverable 2) rolled up into category scores and
one overall 0-100 screening score, plus any cross-question consistency
findings and the recommendation that follows from them.

Aggregation logic lives in screening_scoring_engine.py (deliverable 1);
this module holds only the shape.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_26")

RECOMMENDATION_THRESHOLDS = {"advance": 75, "hold": 50}   # below "hold" -> reject


@dataclass
class ConsistencyAdjustment:
    """One cross-question contradiction found while aggregating - e.g. a
    skill-specific experience answer claiming more years than the
    candidate's own total-experience answer."""
    question_ids: List[str]
    issue: str
    penalty_applied: float


@dataclass
class FinalScreeningScore:
    """The single object a recruiter or the Day 14 candidate ranking
    system reads to know how a screening call went, with every number
    traceable back to the per-question breakdowns that produced it."""
    candidate_id: str
    job_id: str
    session_id: str
    per_question_scores: List[Dict[str, Any]]     # embedded PerQuestionScoreBreakdown.to_dict()
    category_scores: Dict[str, float]
    overall_score: float
    consistency_adjustments: List[ConsistencyAdjustment] = field(default_factory=list)
    questions_requiring_review: List[str] = field(default_factory=list)
    recommendation: str = "manual_review"
    explanation_summary: str = ""
    schema_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def recommendation_for(overall_score: float, any_requires_review: bool) -> str:
    if any_requires_review:
        return "manual_review"
    if overall_score >= RECOMMENDATION_THRESHOLDS["advance"]:
        return "advance"
    if overall_score >= RECOMMENDATION_THRESHOLDS["hold"]:
        return "hold"
    return "reject"


FINAL_SCREENING_SCORE_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "$id": "https://zecser.ai/schemas/final_screening_score_object.json",
    "title": "FinalScreeningScore",
    "type": "object",
    "required": ["candidate_id", "job_id", "session_id", "per_question_scores",
                 "category_scores", "overall_score", "recommendation", "schema_version"],
    "properties": {
        "schema_version": {"type": "string", "const": "1.0"},
        "candidate_id": {"type": "string", "pattern": r"^CAND-\d{6}$"},
        "job_id": {"type": "string", "pattern": r"^JOB-\d{6}$"},
        "session_id": {"type": "string"},
        "per_question_scores": {
            "type": "array",
            "items": {"$ref": "per_question_score_breakdown.json"},
        },
        "category_scores": {
            "type": "object",
            "additionalProperties": {"type": "number", "minimum": 0, "maximum": 100},
        },
        "overall_score": {"type": "number", "minimum": 0, "maximum": 100},
        "consistency_adjustments": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["question_ids", "issue", "penalty_applied"],
                "properties": {
                    "question_ids": {"type": "array", "items": {"type": "string"}},
                    "issue": {"type": "string"},
                    "penalty_applied": {"type": "number"},
                },
            },
        },
        "questions_requiring_review": {"type": "array", "items": {"type": "string"}},
        "recommendation": {"type": "string", "enum": ["advance", "hold", "reject", "manual_review"]},
        "explanation_summary": {"type": "string"},
    },
}


if __name__ == "__main__":
    with open(os.path.join(OUTPUT_DIR, "final_screening_score_schema.json"), "w", encoding="utf-8") as f:
        json.dump(FINAL_SCREENING_SCORE_SCHEMA, f, indent=2, ensure_ascii=False)
    print("Saved: final_screening_score_schema.json")
    print("Recommendation thresholds:", RECOMMENDATION_THRESHOLDS)
