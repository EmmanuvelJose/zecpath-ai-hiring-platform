"""
Day 26 - Per-Question Score Breakdown
========================================
Deliverable 2 of 3 (Screening Scoring Engine).

Defines the data shape produced for every single screening question: the
four normalized scoring parameters (clarity, relevance, completeness,
consistency), the combined 0-100 score, and the human-readable
explanations that justify it - the "explainable scoring output" the
Day 26 brief asks for.

This module holds only the shape and the fixed weighting scheme; the
functions that actually compute each parameter from a Day 25
UnderstoodAnswer live in screening_scoring_engine.py (deliverable 1).
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_26")

# Fixed weights the four parameters combine with. They sum to 1.0 so the
# resulting raw_score lands on the same 0-100 scale as scoring_importance-
# weighted aggregation expects.
SCORING_WEIGHTS = {
    "clarity": 0.20,
    "relevance": 0.30,
    "completeness": 0.30,
    "consistency": 0.20,
}


@dataclass
class ScoringParameters:
    """The four normalized (0.0-1.0) sub-scores every answer is judged on."""
    clarity: float
    relevance: float
    completeness: float
    consistency: float

    def weighted_sum(self) -> float:
        return round(
            self.clarity * SCORING_WEIGHTS["clarity"]
            + self.relevance * SCORING_WEIGHTS["relevance"]
            + self.completeness * SCORING_WEIGHTS["completeness"]
            + self.consistency * SCORING_WEIGHTS["consistency"],
            4,
        )


@dataclass
class PerQuestionScoreBreakdown:
    """The explainable scoring result for exactly one screening question."""
    question_id: str
    category: str
    scoring_importance: int          # 1-5, from the Day 22 question bank
    parameters: ScoringParameters
    raw_score: float                 # 0-100, parameters.weighted_sum() * 100
    explanations: List[str] = field(default_factory=list)
    requires_review: bool = False
    schema_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


PER_QUESTION_SCORE_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "$id": "https://zecser.ai/schemas/per_question_score_breakdown.json",
    "title": "PerQuestionScoreBreakdown",
    "type": "object",
    "required": ["question_id", "category", "scoring_importance", "parameters",
                 "raw_score", "schema_version"],
    "properties": {
        "schema_version": {"type": "string", "const": "1.0"},
        "question_id": {"type": "string", "pattern": r"^Q\d{3}$"},
        "category": {"type": "string",
                     "enum": ["skills", "experience", "availability", "salary", "general"]},
        "scoring_importance": {"type": "integer", "minimum": 1, "maximum": 5},
        "parameters": {
            "type": "object",
            "required": ["clarity", "relevance", "completeness", "consistency"],
            "properties": {
                "clarity": {"type": "number", "minimum": 0, "maximum": 1},
                "relevance": {"type": "number", "minimum": 0, "maximum": 1},
                "completeness": {"type": "number", "minimum": 0, "maximum": 1},
                "consistency": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
        "raw_score": {"type": "number", "minimum": 0, "maximum": 100},
        "explanations": {"type": "array", "items": {"type": "string"}},
        "requires_review": {"type": "boolean"},
    },
}


if __name__ == "__main__":
    with open(os.path.join(OUTPUT_DIR, "per_question_score_schema.json"), "w", encoding="utf-8") as f:
        json.dump(PER_QUESTION_SCORE_SCHEMA, f, indent=2, ensure_ascii=False)
    print("Saved: per_question_score_schema.json")
    print("Weights:", SCORING_WEIGHTS, "(sum =", sum(SCORING_WEIGHTS.values()), ")")
