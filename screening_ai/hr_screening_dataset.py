"""
Day 22 - HR Screening Dataset Creation
========================================
Builds a structured, AI-ready question bank for automated HR screening calls.

This single script produces the three deliverables requested:
    1. HR Screening Question Dataset      -> hr_question_dataset.json
    2. Question Category Mapping          -> question_category_mapping.json
    3. AI Conversation-Ready Question Objects -> ai_conversation_objects.json

Design goals
------------
- Reusable templates (placeholders like {role}, {company}) so the same
  question bank works for any job role.
- Every question is tagged with:
      * category            (Introduction, Education, Experience, ...)
      * expected_answer_type (text / number / boolean / date / enum)
      * mandatory            (True / False)
      * scoring_importance   (1-5, used to weight the candidate's score)
- Multilingual-ready: every question carries a `translations` dict that
  can be extended with new language codes without touching the schema.
- AI conversation-ready objects add what a bot/LLM needs at runtime:
  intent, prompt, follow-up, validation rule, and next-step routing.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_22")

# --------------------------------------------------------------------------
# 1. SCHEMA DEFINITIONS
# --------------------------------------------------------------------------

@dataclass
class Question:
    """A single reusable HR screening question."""
    id: str
    category: str
    template: str                       # e.g. "How many years of experience do you have in {skill}?"
    expected_answer_type: str           # text | number | boolean | date | enum
    mandatory: bool
    scoring_importance: int             # 1 (low) - 5 (critical)
    enum_options: Optional[List[str]] = None
    translations: Dict[str, str] = field(default_factory=dict)

    def render(self, **kwargs) -> str:
        """Fill template placeholders, e.g. render(role='Data Analyst')."""
        try:
            return self.template.format(**kwargs)
        except KeyError:
            return self.template  # leave unresolved placeholders untouched


# --------------------------------------------------------------------------
# 2. QUESTION BANK  (Deliverable 1: HR Screening Question Dataset)
# --------------------------------------------------------------------------

QUESTION_BANK: List[Question] = [

    # ---------------- Introduction ----------------
    Question("Q001", "Introduction",
             "Could you please tell me your full name for our records?",
             "text", True, 2,
             translations={"en": "Could you please tell me your full name?",
                           "hi": "कृपया अपना पूरा नाम बताएं?"}),
    Question("Q002", "Introduction",
             "Thank you {candidate_name}. Are you currently looking for a "
             "new opportunity in the role of {role}?",
             "boolean", True, 3,
             translations={"en": "Are you currently looking for a new opportunity?",
                           "hi": "क्या आप वर्तमान में नए अवसर की तलाश में हैं?"}),

    # ---------------- Education ----------------
    Question("Q010", "Education",
             "What is your highest level of education completed?",
             "enum", True, 3,
             enum_options=["High School", "Diploma", "Bachelor's", "Master's", "PhD"],
             translations={"en": "What is your highest level of education completed?",
                           "hi": "आपकी उच्चतम शिक्षा क्या है?"}),
    Question("Q011", "Education",
             "Which field or specialization did you study, relevant to {role}?",
             "text", True, 3,
             translations={"en": "Which field did you specialize in?",
                           "hi": "आपने किस क्षेत्र में विशेषज्ञता हासिल की?"}),
    Question("Q012", "Education",
             "In which year did you graduate?",
             "number", False, 1,
             translations={"en": "In which year did you graduate?",
                           "hi": "आपने किस वर्ष स्नातक किया?"}),

    # ---------------- Experience ----------------
    Question("Q020", "Experience",
             "How many years of total work experience do you have?",
             "number", True, 5,
             translations={"en": "How many years of total work experience do you have?",
                           "hi": "आपके पास कुल कितने वर्षों का कार्य अनुभव है?"}),
    Question("Q021", "Experience",
             "How many years of experience do you have specifically in {skill}?",
             "number", True, 5,
             translations={"en": "How many years of experience do you have in {skill}?",
                           "hi": "{skill} में आपका कितना अनुभव है?"}),
    Question("Q022", "Experience",
             "What is your current or most recent company and job title?",
             "text", True, 3,
             translations={"en": "What is your current or most recent company and job title?",
                           "hi": "आपकी वर्तमान/पिछली कंपनी और पद क्या है?"}),
    Question("Q023", "Experience",
             "What is your current notice period status - are you actively employed?",
             "boolean", False, 2,
             translations={"en": "Are you currently employed?",
                           "hi": "क्या आप वर्तमान में कार्यरत हैं?"}),

    # ---------------- Skills ----------------
    Question("Q030", "Skills",
             "On a scale of 1 to 5, how would you rate your proficiency in {skill}?",
             "number", True, 4,
             translations={"en": "Rate your proficiency in {skill} (1-5).",
                           "hi": "{skill} में अपनी दक्षता 1-5 में बताएं।"}),
    Question("Q031", "Skills",
             "Do you have hands-on experience with {tool_or_technology}?",
             "boolean", True, 4,
             translations={"en": "Do you have hands-on experience with {tool_or_technology}?",
                           "hi": "क्या आपको {tool_or_technology} का व्यावहारिक अनुभव है?"}),
    Question("Q032", "Skills",
             "Do you hold any certifications relevant to {role}?",
             "text", False, 2,
             translations={"en": "Do you hold any relevant certifications?",
                           "hi": "क्या आपके पास कोई प्रासंगिक प्रमाणपत्र है?"}),

    # ---------------- Location ----------------
    Question("Q040", "Location",
             "Which city are you currently based in?",
             "text", True, 3,
             translations={"en": "Which city are you currently based in?",
                           "hi": "आप वर्तमान में किस शहर में हैं?"}),
    Question("Q041", "Location",
             "Are you willing to relocate to {job_location} for this role?",
             "boolean", True, 4,
             translations={"en": "Are you willing to relocate to {job_location}?",
                           "hi": "क्या आप {job_location} स्थानांतरित होने के इच्छुक हैं?"}),
    Question("Q042", "Location",
             "Are you open to a hybrid or on-site work arrangement in {job_location}?",
             "enum", False, 2,
             enum_options=["Remote only", "Hybrid", "On-site", "Flexible"],
             translations={"en": "What work arrangement do you prefer?",
                           "hi": "आप किस कार्य व्यवस्था को प्राथमिकता देंगे?"}),

    # ---------------- Salary ----------------
    Question("Q050", "Salary",
             "What is your current fixed annual compensation (CTC)?",
             "number", True, 4,
             translations={"en": "What is your current annual compensation?",
                           "hi": "आपका वर्तमान वार्षिक वेतन क्या है?"}),
    Question("Q051", "Salary",
             "What is your expected annual compensation for the {role} position?",
             "number", True, 5,
             translations={"en": "What is your expected annual compensation?",
                           "hi": "आपका अपेक्षित वार्षिक वेतन क्या है?"}),
    Question("Q052", "Salary",
             "Is your expected compensation negotiable?",
             "boolean", False, 1,
             translations={"en": "Is your expected compensation negotiable?",
                           "hi": "क्या आपका अपेक्षित वेतन परक्राम्य है?"}),

    # ---------------- Notice Period ----------------
    Question("Q060", "Notice Period",
             "What is your official notice period at your current organization?",
             "text", True, 5,
             translations={"en": "What is your official notice period?",
                           "hi": "आपकी वर्तमान संस्था में नोटिस अवधि क्या है?"}),
    Question("Q061", "Notice Period",
             "Is there any possibility of negotiating or buying out your notice period?",
             "boolean", False, 2,
             translations={"en": "Can your notice period be negotiated or bought out?",
                           "hi": "क्या नोटिस अवधि को कम या खरीदा जा सकता है?"}),
    Question("Q062", "Notice Period",
             "By what date would you be able to join if selected for {role}?",
             "date", True, 4,
             translations={"en": "By what date would you be able to join?",
                           "hi": "यदि चयनित हुए तो आप किस तारीख से जुड़ सकते हैं?"}),
]


# --------------------------------------------------------------------------
# 3. CATEGORY MAPPING  (Deliverable 2: Question Category Mapping)
# --------------------------------------------------------------------------

def build_category_mapping(bank: List[Question]) -> Dict:
    """
    Groups question IDs by category and attaches category-level metadata:
    order of asking, mandatory count, and average scoring weight.
    Category order reflects the natural flow of a screening call.
    """
    category_order = ["Introduction", "Education", "Experience", "Skills",
                       "Location", "Salary", "Notice Period"]

    mapping = {}
    for idx, cat in enumerate(category_order, start=1):
        qs = [q for q in bank if q.category == cat]
        mandatory_count = sum(1 for q in qs if q.mandatory)
        avg_weight = round(sum(q.scoring_importance for q in qs) / len(qs), 2) if qs else 0
        mapping[cat] = {
            "call_sequence_order": idx,
            "question_ids": [q.id for q in qs],
            "total_questions": len(qs),
            "mandatory_questions": mandatory_count,
            "optional_questions": len(qs) - mandatory_count,
            "average_scoring_weight": avg_weight,
        }
    return mapping


# --------------------------------------------------------------------------
# 4. AI CONVERSATION-READY OBJECTS (Deliverable 3)
# --------------------------------------------------------------------------

def build_ai_conversation_objects(bank: List[Question]) -> List[Dict]:
    """
    Converts each raw Question into an object an AI/LLM voice or chat
    agent can consume directly during a live screening call:
        - intent / slot name to fill
        - the exact prompt to speak
        - a follow-up prompt if the answer is unclear or missing
        - a validation rule for the expected answer type
        - the next question to move to (simple linear routing, can be
          overridden dynamically by the calling engine)
    """
    objects = []
    validation_rules = {
        "text": "non_empty_string",
        "number": "numeric_value",
        "boolean": "yes_no_intent_match",
        "date": "valid_date_format",
        "enum": "must_match_one_of_options",
    }

    for i, q in enumerate(bank):
        next_q = bank[i + 1].id if i + 1 < len(bank) else None
        obj = {
            "object_id": f"AICONV-{q.id}",
            "linked_question_id": q.id,
            "category": q.category,
            "slot_name": q.category.lower().replace(" ", "_") + f"_{q.id.lower()}",
            "intent": f"capture_{q.category.lower().replace(' ', '_')}_info",
            "prompt": {
                "default": q.render(),
                "translations": {
                    lang: text for lang, text in q.translations.items()
                },
            },
            "expected_answer_type": q.expected_answer_type,
            "enum_options": q.enum_options,
            "mandatory": q.mandatory,
            "scoring_importance": q.scoring_importance,
            "validation_rule": validation_rules[q.expected_answer_type],
            "retry_prompt": f"Sorry, I didn't quite catch that. {q.render()}",
            "skip_allowed": not q.mandatory,
            "next_object_id": f"AICONV-{next_q}" if next_q else None,
        }
        objects.append(obj)
    return objects


# --------------------------------------------------------------------------
# 5. DRIVER
# --------------------------------------------------------------------------

def main():
    # Deliverable 1: raw dataset
    dataset = [asdict(q) for q in QUESTION_BANK]
    with open(os.path.join(OUTPUT_DIR, "hr_question_dataset.json"), "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    # Deliverable 2: category mapping
    mapping = build_category_mapping(QUESTION_BANK)
    with open(os.path.join(OUTPUT_DIR, "question_category_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    # Deliverable 3: AI conversation-ready objects
    ai_objects = build_ai_conversation_objects(QUESTION_BANK)
    with open(os.path.join(OUTPUT_DIR, "ai_conversation_objects.json"), "w", encoding="utf-8") as f:
        json.dump(ai_objects, f, indent=2, ensure_ascii=False)

    # Example: render a fully personalized question for a live call
    sample = QUESTION_BANK[6]  # "years of experience in {skill}"
    print("Sample rendered question:")
    print(" ", sample.render(skill="Python"))

    print("\nGenerated files:")
    print("  - hr_question_dataset.json       (", len(dataset), "questions )")
    print("  - question_category_mapping.json (", len(mapping), "categories )")
    print("  - ai_conversation_objects.json   (", len(ai_objects), "objects )")


if __name__ == "__main__":
    main()
