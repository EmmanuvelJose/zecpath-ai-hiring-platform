"""
Day 25 - Structured Answer Format
====================================
Deliverable 3 of 3 (Answer Intent & Understanding Engine).

Defines the data model both the Intent Classifier (deliverable 2) and the
Answer Understanding Engine (deliverable 1) build against: the categories
a screening answer can belong to, the per-category vocabulary used for
on-topic scoring, the intent labels an answer can be classified into, and
the UnderstoodAnswer "semantic object" that the pipeline ultimately emits.

This is the schema-only module - no classification or extraction logic
lives here, only the shapes and reference vocabularies everything else is
built on.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List, Optional, Dict, Any

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_25")


# ==========================================================================
# 1. ENUMS
# ==========================================================================

class AnswerCategory(str, Enum):
    SKILLS = "skills"
    EXPERIENCE = "experience"
    AVAILABILITY = "availability"
    SALARY = "salary"
    GENERAL = "general"          # introduction / education / anything uncategorized


class IntentLabel(str, Enum):
    DIRECT_ANSWER = "direct_answer"           # answers the question with usable content
    OFF_TOPIC = "off_topic"                   # doesn't address the question at all
    VAGUE = "vague"                           # hedges, no concrete value
    MISSING = "missing"                       # empty / silence timeout
    REFUSAL = "refusal"                       # explicitly declines to answer
    CLARIFICATION_REQUEST = "clarification_request"   # candidate asks the AI to repeat/clarify


# ==========================================================================
# 2. REFERENCE VOCABULARIES
# ==========================================================================
# Shared by the intent classifier (on-topic scoring) and the understanding
# engine (entity extraction), so both always agree on what belongs to a
# category.

SKILL_VOCAB = [
    "python", "java", "javascript", "typescript", "sql", "nosql", "react",
    "node.js", "django", "flask", "aws", "azure", "gcp", "docker",
    "kubernetes", "machine learning", "deep learning", "nlp", "data analysis",
    "excel", "power bi", "tableau", "git", "communication", "leadership",
    "project management", "problem solving", "c++", "c#", "golang",
]

CATEGORY_KEYWORDS: Dict[AnswerCategory, List[str]] = {
    AnswerCategory.SKILLS: SKILL_VOCAB,
    AnswerCategory.EXPERIENCE: [
        "year", "years", "experience", "worked", "working", "role", "company",
        "project", "team", "position", "job", "background",
    ],
    AnswerCategory.AVAILABILITY: [
        "relocate", "relocation", "notice", "period", "join", "joining",
        "remote", "hybrid", "onsite", "on-site", "location", "available",
        "immediately", "immediate", "days", "weeks", "months",
    ],
    AnswerCategory.SALARY: [
        "salary", "ctc", "lpa", "lakh", "lakhs", "rupees", "rs", "inr",
        "dollar", "dollars", "usd", "pay", "compensation", "expect",
        "expected", "negotiable", "package", "hike",
    ],
    AnswerCategory.GENERAL: [],
}


# ==========================================================================
# 3. PER-CATEGORY EXTRACTED ENTITIES
# ==========================================================================

@dataclass
class SkillsEntities:
    skills: List[str] = field(default_factory=list)


@dataclass
class ExperienceEntities:
    years: Optional[float] = None
    role: Optional[str] = None
    company: Optional[str] = None


@dataclass
class AvailabilityEntities:
    willing_to_relocate: Optional[bool] = None
    notice_period_days: Optional[int] = None
    work_arrangement: Optional[str] = None   # remote | hybrid | onsite


@dataclass
class SalaryEntities:
    amount: Optional[float] = None
    currency: Optional[str] = None           # INR | USD
    period: Optional[str] = None             # annual | monthly
    negotiable: Optional[bool] = None


ENTITY_CLASS_BY_CATEGORY = {
    AnswerCategory.SKILLS: SkillsEntities,
    AnswerCategory.EXPERIENCE: ExperienceEntities,
    AnswerCategory.AVAILABILITY: AvailabilityEntities,
    AnswerCategory.SALARY: SalaryEntities,
}


# ==========================================================================
# 4. THE STRUCTURED ANSWER OBJECT
# ==========================================================================

@dataclass
class UnderstoodAnswer:
    """The semantic object the Answer Understanding Engine produces for one
    candidate turn: what the candidate meant (intent), what they were
    talking about (category), what was actually said (raw/cleaned text),
    and - when the intent allows it - the structured data extracted from
    it (entities)."""
    answer_id: str
    question_id: str
    category: str                     # AnswerCategory value
    intent: str                       # IntentLabel value
    intent_confidence: float
    completeness: str                 # Day 24 CompletionStatus value, passed through
    raw_text: str
    cleaned_text: str
    entities: Dict[str, Any] = field(default_factory=dict)
    topic_score: float = 0.0
    vagueness_flags: List[str] = field(default_factory=list)
    requires_followup: bool = False
    schema_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==========================================================================
# 5. JSON SCHEMA 
# ==========================================================================

STRUCTURED_ANSWER_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "$id": "https://zecser.ai/schemas/structured_answer_format.json",
    "title": "UnderstoodAnswer",
    "type": "object",
    "required": ["answer_id", "question_id", "category", "intent",
                 "intent_confidence", "completeness", "raw_text",
                 "cleaned_text", "schema_version"],
    "properties": {
        "schema_version": {"type": "string", "const": "1.0"},
        "answer_id": {"type": "string"},
        "question_id": {"type": "string", "pattern": r"^Q\d{3}$"},
        "category": {"type": "string", "enum": [c.value for c in AnswerCategory]},
        "intent": {"type": "string", "enum": [i.value for i in IntentLabel]},
        "intent_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "completeness": {"type": "string",
                          "enum": ["complete", "partial", "interrupted", "silence_timeout"]},
        "raw_text": {"type": "string"},
        "cleaned_text": {"type": "string"},
        "topic_score": {"type": "number", "minimum": 0, "maximum": 1},
        "vagueness_flags": {"type": "array", "items": {"type": "string"}},
        "requires_followup": {"type": "boolean"},
        "entities": {
            "type": "object",
            "description": "Shape depends on `category` - see SkillsEntities / "
                            "ExperienceEntities / AvailabilityEntities / SalaryEntities "
                            "below. Empty object when intent != direct_answer or "
                            "category == general.",
            "anyOf": [
                {"additionalProperties": False,
                 "properties": {"skills": {"type": "array", "items": {"type": "string"}}}},
                {"additionalProperties": False, "properties": {
                    "years": {"type": ["number", "null"]},
                    "role": {"type": ["string", "null"]},
                    "company": {"type": ["string", "null"]},
                }},
                {"additionalProperties": False, "properties": {
                    "willing_to_relocate": {"type": ["boolean", "null"]},
                    "notice_period_days": {"type": ["integer", "null"]},
                    "work_arrangement": {"type": ["string", "null"], "enum": ["remote", "hybrid", "onsite", None]},
                }},
                {"additionalProperties": False, "properties": {
                    "amount": {"type": ["number", "null"]},
                    "currency": {"type": ["string", "null"]},
                    "period": {"type": ["string", "null"], "enum": ["annual", "monthly", None]},
                    "negotiable": {"type": ["boolean", "null"]},
                }},
                {"additionalProperties": False, "properties": {}},
            ],
        },
    },
}


if __name__ == "__main__":
    with open(os.path.join(OUTPUT_DIR, "structured_answer_schema.json"), "w", encoding="utf-8") as f:
        json.dump(STRUCTURED_ANSWER_SCHEMA, f, indent=2, ensure_ascii=False)
    print("Saved: structured_answer_schema.json")
    print("Categories:", [c.value for c in AnswerCategory])
    print("Intents:   ", [i.value for i in IntentLabel])
