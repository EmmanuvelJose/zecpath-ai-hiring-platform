"""
Day 25 - Answer Understanding Engine
=======================================
Deliverable 1 of 3 (Answer Intent & Understanding Engine).

Orchestrates the Day 25 pipeline: takes a candidate's cleaned answer (the
output of Day 24's Clean Transcript Processor) together with the question
it answers, runs the Intent Classifier (deliverable 2), and - only when
the intent means there is real content to extract - pulls structured
entities out of the text (skills, experience, availability, salary),
returning one UnderstoodAnswer "semantic object" (deliverable 3) per turn.

Pipeline (see figures/understanding_pipeline.png):

    Cleaned Segment (Day 24) + Question (Day 22)
        -> Intent Classifier
        -> [off_topic / vague / missing / refusal / clarification_request]
               -> flagged for human follow-up, no extraction attempted
        -> [direct_answer]
               -> category-specific entity extractor
               -> UnderstoodAnswer
"""

import json
import os
import re
from typing import Dict, Any, Optional

from structured_answer_format import (
    AnswerCategory, IntentLabel, UnderstoodAnswer,
    SkillsEntities, ExperienceEntities, AvailabilityEntities, SalaryEntities,
    SKILL_VOCAB,
)
from intent_classifier import classify, IntentResult

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_25")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

INTENTS_REQUIRING_FOLLOWUP = {
    IntentLabel.OFF_TOPIC.value, IntentLabel.VAGUE.value, IntentLabel.MISSING.value,
    IntentLabel.CLARIFICATION_REQUEST.value,
}

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


# ==========================================================================
# 1. CATEGORY-SPECIFIC ENTITY EXTRACTORS
# ==========================================================================

def _number_from_text(text: str) -> Optional[float]:
    match = re.search(r"\d+(\.\d+)?", text)
    if match:
        return float(match.group())
    for token in re.findall(r"[a-zA-Z]+", text.lower()):
        if token in WORD_NUMBERS:
            return float(WORD_NUMBERS[token])
    return None


def extract_skills(text: str) -> SkillsEntities:
    lower = text.lower()
    found = [skill for skill in SKILL_VOCAB if skill in lower]
    return SkillsEntities(skills=found)


def extract_experience(text: str) -> ExperienceEntities:
    years = None
    years_match = re.search(r"(\d+(\.\d+)?|[a-zA-Z]+)\s*\+?\s*year", text, re.IGNORECASE)
    if years_match:
        years = _number_from_text(years_match.group(1))

    role = None
    role_match = re.search(r"\bas an? ([a-zA-Z ]{3,30}?)(?:\.|,|$| at | for )", text, re.IGNORECASE)
    if role_match:
        role = role_match.group(1).strip().title()

    company = None
    company_match = re.search(r"\bat ([A-Z][a-zA-Z0-9&. ]{1,30})", text)
    if company_match:
        company = company_match.group(1).strip().rstrip(".")

    return ExperienceEntities(years=years, role=role, company=company)


NEGATIVE_AVAILABILITY = re.compile(
    r"\b(not able to relocate|can'?t relocate|cannot relocate|unable to relocate|"
    r"unwilling to relocate|won'?t be able to relocate)\b", re.IGNORECASE)
POSITIVE_AVAILABILITY = re.compile(
    r"\b(willing to relocate|can relocate|open to relocat\w*|happy to relocate|"
    r"yes.{0,15}relocate)\b", re.IGNORECASE)


def extract_availability(text: str) -> AvailabilityEntities:
    willing_to_relocate = None
    if NEGATIVE_AVAILABILITY.search(text):
        willing_to_relocate = False
    elif POSITIVE_AVAILABILITY.search(text):
        willing_to_relocate = True

    notice_period_days = None
    if re.search(r"\bimmediate(ly)?\b", text, re.IGNORECASE):
        notice_period_days = 0
    else:
        np_match = re.search(r"(\d+|[a-zA-Z]+)\s*(day|week|month)s?\s*(notice)?", text, re.IGNORECASE)
        if np_match:
            qty = _number_from_text(np_match.group(1))
            unit = np_match.group(2).lower()
            if qty is not None:
                multiplier = {"day": 1, "week": 7, "month": 30}[unit]
                notice_period_days = int(qty * multiplier)

    work_arrangement = None
    for arrangement in ("remote", "hybrid", "onsite", "on-site"):
        if arrangement in text.lower():
            work_arrangement = "onsite" if arrangement == "on-site" else arrangement
            break

    return AvailabilityEntities(willing_to_relocate=willing_to_relocate,
                                 notice_period_days=notice_period_days,
                                 work_arrangement=work_arrangement)


CURRENCY_PATTERNS = [
    (re.compile(r"\b(rs\.?|rupees?|inr)\b", re.IGNORECASE), "INR"),
    (re.compile(r"\b(\$|usd|dollars?)\b", re.IGNORECASE), "USD"),
]


def extract_salary(text: str) -> SalaryEntities:
    lower = text.lower()

    amount = None
    lakh_match = re.search(r"(\d+(\.\d+)?|[a-zA-Z]+)\s*(lakh|lakhs|lpa)", lower)
    k_match = re.search(r"(\d+(\.\d+)?)\s*k\b", lower)
    plain_match = re.search(r"\b(\d{4,})\b", lower)

    if lakh_match:
        qty = _number_from_text(lakh_match.group(1))
        amount = qty * 100_000 if qty is not None else None
    elif k_match:
        amount = float(k_match.group(1)) * 1_000
    elif plain_match:
        amount = float(plain_match.group(1))

    currency = None
    for pattern, code in CURRENCY_PATTERNS:
        if pattern.search(text):
            currency = code
            break
    if currency is None and lakh_match:
        currency = "INR"   # lakh/LPA is an Indian-currency-specific unit

    period = "monthly" if re.search(r"\b(month|monthly|per month)\b", lower) else (
        "annual" if re.search(r"\b(year|annual|annum|lpa|per year)\b", lower) else None)

    negotiable = True if "negotiable" in lower or "flexible" in lower else (
        False if "not negotiable" in lower or "fixed" in lower else None)

    return SalaryEntities(amount=amount, currency=currency, period=period, negotiable=negotiable)


EXTRACTORS = {
    AnswerCategory.SKILLS: extract_skills,
    AnswerCategory.EXPERIENCE: extract_experience,
    AnswerCategory.AVAILABILITY: extract_availability,
    AnswerCategory.SALARY: extract_salary,
}


# ==========================================================================
# 2. THE ENGINE
# ==========================================================================

class AnswerUnderstandingEngine:
    """Wires the intent classifier and the entity extractors together into
    one call: understand() -> UnderstoodAnswer."""

    def understand(self, answer_id: str, question_id: str, category: str,
                    raw_text: str, cleaned_text: str,
                    completeness: str = "complete") -> UnderstoodAnswer:
        intent_result: IntentResult = classify(cleaned_text, category, completeness)

        entities: Dict[str, Any] = {}
        vagueness_flags = []

        cat_enum = AnswerCategory(category)
        if intent_result.label == IntentLabel.DIRECT_ANSWER.value and cat_enum in EXTRACTORS:
            extracted = EXTRACTORS[cat_enum](cleaned_text)
            entities = extracted.__dict__
            if all(v in (None, [], "") for v in entities.values()):
                vagueness_flags.append("no_concrete_value_extracted")

        if intent_result.label == IntentLabel.VAGUE.value:
            vagueness_flags.append("hedging_language_or_too_short")

        requires_followup = (
            intent_result.label in INTENTS_REQUIRING_FOLLOWUP
            or bool(vagueness_flags)
        )

        return UnderstoodAnswer(
            answer_id=answer_id,
            question_id=question_id,
            category=category,
            intent=intent_result.label,
            intent_confidence=intent_result.confidence,
            completeness=completeness,
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            entities=entities,
            topic_score=intent_result.topic_score,
            vagueness_flags=vagueness_flags,
            requires_followup=requires_followup,
        )


# ==========================================================================
# 3. FIGURES
# ==========================================================================

def generate_pipeline_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.8, 5.9))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(-0.3, 5.6)
    ax.axis("off")

    # top row: input -> classifier
    input_box = FancyBboxPatch((0.2, 3.7), 2.1, 1.3, boxstyle="round,pad=0.05,rounding_size=0.08",
                                linewidth=1.2, edgecolor="#4C72B0", facecolor="#4C72B022")
    ax.add_patch(input_box)
    ax.text(1.25, 4.35, "Cleaned Segment\n(Day 24) + Question\n(Day 22 category)",
            ha="center", va="center", fontsize=8.3, fontweight="bold")

    clf_box = FancyBboxPatch((3.1, 3.7), 2.3, 1.3, boxstyle="round,pad=0.05,rounding_size=0.08",
                              linewidth=1.2, edgecolor="#8172B2", facecolor="#8172B222")
    ax.add_patch(clf_box)
    ax.text(4.25, 4.35, "Intent Classifier\n(rule-based)", ha="center", va="center",
            fontsize=8.6, fontweight="bold")

    ax.add_patch(FancyArrowPatch((2.3, 4.35), (3.1, 4.35), arrowstyle="-|>",
                                  mutation_scale=14, linewidth=1.2, color="#444444"))

    # branch down to two outcome boxes
    followup_box = FancyBboxPatch((3.1, 1.2), 2.3, 1.5, boxstyle="round,pad=0.05,rounding_size=0.08",
                                   linewidth=1.2, edgecolor="#C44E52", facecolor="#C44E5222")
    ax.add_patch(followup_box)
    ax.text(4.25, 1.95, "off_topic / vague /\nmissing / refusal /\nclarification_request",
            ha="center", va="center", fontsize=7.8, fontweight="bold")

    direct_box = FancyBboxPatch((6.4, 3.7), 2.3, 1.3, boxstyle="round,pad=0.05,rounding_size=0.08",
                                 linewidth=1.2, edgecolor="#55A868", facecolor="#55A86822")
    ax.add_patch(direct_box)
    ax.text(7.55, 4.35, "direct_answer\n-> category extractor", ha="center", va="center",
            fontsize=8.3, fontweight="bold")

    ax.add_patch(FancyArrowPatch((4.25, 3.7), (4.25, 2.7), arrowstyle="-|>",
                                  mutation_scale=14, linewidth=1.2, color="#C44E52"))
    ax.add_patch(FancyArrowPatch((5.4, 4.35), (6.4, 4.35), arrowstyle="-|>",
                                  mutation_scale=14, linewidth=1.2, color="#55A868"))

    followup_out = FancyBboxPatch((3.1, -0.15), 2.3, 1.0, boxstyle="round,pad=0.05,rounding_size=0.08",
                                   linewidth=1.2, edgecolor="#DD8452", facecolor="#DD845222")
    ax.add_patch(followup_out)
    ax.text(4.25, 0.35, "requires_followup = True\n(flag for recruiter/AI re-ask)",
            ha="center", va="center", fontsize=7.6, fontweight="bold")
    ax.add_patch(FancyArrowPatch((4.25, 1.2), (4.25, 0.85), arrowstyle="-|>",
                                  mutation_scale=14, linewidth=1.2, color="#C44E52"))

    extractors_box = FancyBboxPatch((6.4, 1.2), 2.3, 1.9, boxstyle="round,pad=0.05,rounding_size=0.08",
                                     linewidth=1.2, edgecolor="#55A868", facecolor="#55A86811")
    ax.add_patch(extractors_box)
    ax.text(7.55, 2.15, "extract_skills\nextract_experience\nextract_availability\nextract_salary",
            ha="center", va="center", fontsize=8.0)
    ax.add_patch(FancyArrowPatch((7.55, 3.7), (7.55, 3.1), arrowstyle="-|>",
                                  mutation_scale=14, linewidth=1.2, color="#55A868"))

    output_box = FancyBboxPatch((9.3, 2.3), 2.2, 1.5, boxstyle="round,pad=0.05,rounding_size=0.08",
                                 linewidth=1.2, edgecolor="#1F3A5F", facecolor="#1F3A5F15")
    ax.add_patch(output_box)
    ax.text(10.4, 3.05, "UnderstoodAnswer\n(structured answer\nformat)", ha="center", va="center",
            fontsize=8.3, fontweight="bold")
    ax.add_patch(FancyArrowPatch((8.7, 2.15), (9.3, 2.9), arrowstyle="-|>",
                                  mutation_scale=14, linewidth=1.2, color="#55A868"))
    ax.add_patch(FancyArrowPatch((5.4, 0.55), (10.4, 2.3), arrowstyle="-|>",
                                  mutation_scale=12, linewidth=1.0, color="#DD8452",
                                  connectionstyle="arc3,rad=0.2", linestyle="--"))

    ax.set_title("Day 25 - Answer Understanding Engine Pipeline", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "understanding_pipeline.png"), dpi=180)
    plt.close(fig)


def generate_intent_distribution_figure(records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import Counter

    os.makedirs(FIGURES_DIR, exist_ok=True)
    counts = Counter(r["intent"] for r in records)
    labels = sorted(counts, key=lambda k: -counts[k])
    values = [counts[l] for l in labels]
    colors_map = {
        "direct_answer": "#55A868", "vague": "#DD8452", "off_topic": "#C44E52",
        "missing": "#777777", "refusal": "#8172B2", "clarification_request": "#4C72B0",
    }
    colors = [colors_map.get(l, "#999999") for l in labels]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(labels, values, color=colors)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05, str(v), ha="center", fontsize=9)
    ax.set_ylabel("Answers classified", fontsize=9.5)
    ax.set_title("Day 25 - Intent Distribution Across Demo Answers", fontsize=11.5, fontweight="bold")
    plt.xticks(rotation=20, ha="right", fontsize=8.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "intent_distribution.png"), dpi=180)
    plt.close(fig)


# ==========================================================================
# 4. DEMO / DRIVER
# ==========================================================================

DEMO_ANSWERS = [
    ("Q021", "skills", "Um I have worked with Python, SQL and AWS quite a lot.",
     "I have worked with Python, SQL and AWS quite a lot.", "complete"),
    ("Q020", "experience", "I have five years of experience as a Data Analyst at Infosys.",
     "I have five years of experience as a Data Analyst at Infosys.", "complete"),
    ("Q020", "experience", "Maybe around three years, not totally sure.",
     "Maybe around three years, not totally sure.", "complete"),
    ("Q041", "availability", "Yes I'm willing to relocate, my notice period is thirty days.",
     "Yes I'm willing to relocate, my notice period is thirty days.", "complete"),
    ("Q041", "availability", "I can't relocate right now, I'd prefer a remote role.",
     "I can't relocate right now, I'd prefer a remote role.", "complete"),
    ("Q051", "salary", "I'm expecting around twelve lakhs per year, it's negotiable.",
     "I'm expecting around twelve lakhs per year, it's negotiable.", "complete"),
    ("Q051", "salary", "I'd rather not disclose my current salary.",
     "I'd rather not disclose my current salary.", "complete"),
    ("Q051", "salary", "I really enjoy hiking on weekends.",
     "I really enjoy hiking on weekends.", "complete"),
    ("Q041", "availability", "Sorry, could you repeat the question?",
     "Sorry, could you repeat the question?", "complete"),
    ("Q020", "experience", "", "", "silence_timeout"),
]


def main():
    engine = AnswerUnderstandingEngine()
    results = []
    for i, (qid, category, raw, cleaned, completeness) in enumerate(DEMO_ANSWERS, start=1):
        answer = engine.understand(
            answer_id=f"UA-{i:03d}", question_id=qid, category=category,
            raw_text=raw, cleaned_text=cleaned, completeness=completeness,
        )
        results.append(answer.to_dict())

    with open(os.path.join(OUTPUT_DIR, "structured_answer_examples.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    generate_pipeline_figure()
    generate_intent_distribution_figure(results)

    print("Answer Understanding Engine - demo\n" + "=" * 60)
    for r in results:
        print(f"[{r['answer_id']}] category={r['category']:<12} intent={r['intent']:<22} "
              f"followup={r['requires_followup']}")
        print(f"    text: {r['cleaned_text']!r}")
        if r["entities"]:
            print(f"    entities: {r['entities']}")
        if r["vagueness_flags"]:
            print(f"    flags: {r['vagueness_flags']}")
        print()

    print("Saved: structured_answer_examples.json, "
          "figures/understanding_pipeline.png, figures/intent_distribution.png")


if __name__ == "__main__":
    main()
