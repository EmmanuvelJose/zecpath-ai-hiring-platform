"""
Day 26 - Screening Scoring Engine
====================================
Deliverable 1 of 3 (Screening Scoring Engine).

Consumes Day 25 UnderstoodAnswer objects (or any dict matching that same
shape - question_id, category, intent, completeness, cleaned_text,
entities, topic_score, vagueness_flags) together with the question's
scoring_importance (1-5, from the Day 22 question bank) and objectively
scores the candidate's screening call.

Four scoring parameters, each normalized to 0.0-1.0 so booleans, numbers
and free text all land on one comparable scale:

    clarity       - how clearly the candidate communicated, from intent
                    and completion state (Day 24 completeness, Day 25
                    vagueness flags)
    relevance     - how on-topic the answer was (Day 25's topic_score)
    completeness  - whether the expected data points were actually given
    consistency   - single-answer plausibility (bounds checks) PLUS a
                    cross-question pass that catches contradictions a
                    single answer alone can never reveal (e.g. a
                    skill-specific experience answer claiming more years
                    than the candidate's own total-experience answer)

Pipeline: see figures/scoring_pipeline.png.
"""

import json
import os
from typing import List, Dict, Any, Tuple

from per_question_score_breakdown import ScoringParameters, PerQuestionScoreBreakdown
from final_screening_score_object import (
    FinalScreeningScore, ConsistencyAdjustment, recommendation_for,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_26")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

CLARITY_BASE_BY_INTENT = {
    "missing": 0.0, "refusal": 0.8, "clarification_request": 0.5,
    "off_topic": 0.6, "vague": 0.4, "direct_answer": 1.0,
}
COMPLETENESS_STATE_PENALTY = {
    "complete": 0.0, "partial": 0.3, "interrupted": 0.35, "silence_timeout": 1.0,
}
CORE_FIELDS_BY_CATEGORY = {
    "skills": ["skills"], "experience": ["years"],
    "availability": ["willing_to_relocate"], "salary": ["amount"], "general": [],
}
OPTIONAL_FIELDS_BY_CATEGORY = {
    "skills": [], "experience": ["role", "company"],
    "availability": ["notice_period_days", "work_arrangement"],
    "salary": ["currency", "period", "negotiable"], "general": [],
}


def _is_filled(value) -> bool:
    return value is not None and value != [] and value != ""


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ==========================================================================
# 1. THE FOUR SCORING PARAMETERS
# ==========================================================================

def compute_clarity(answer: Dict[str, Any]) -> Tuple[float, List[str]]:
    intent = answer["intent"]
    score = CLARITY_BASE_BY_INTENT.get(intent, 0.5)
    explanations = [f"base clarity {score} for intent={intent}"]

    if intent == "direct_answer":
        flag_penalty = 0.15 * len(answer.get("vagueness_flags", []))
        if flag_penalty:
            score -= flag_penalty
            explanations.append(f"-{flag_penalty:.2f} for {len(answer['vagueness_flags'])} vagueness flag(s)")

        state = answer.get("completeness", "complete")
        state_penalty = COMPLETENESS_STATE_PENALTY.get(state, 0.0)
        if state_penalty:
            score -= state_penalty
            explanations.append(f"-{state_penalty} for completion_status={state}")

    return round(clamp(score), 3), explanations


def compute_relevance(answer: Dict[str, Any]) -> Tuple[float, List[str]]:
    score = clamp(answer.get("topic_score", 0.0))
    explanations = [f"topic overlap score = {score} (from Day 25 intent classifier)"]
    if answer["intent"] == "off_topic":
        explanations.append("classified off_topic - answer never touched the question's own vocabulary")
    return round(score, 3), explanations


def compute_completeness(answer: Dict[str, Any]) -> Tuple[float, List[str]]:
    if answer["intent"] != "direct_answer":
        return 0.0, [f"intent={answer['intent']} - no usable data was given"]

    category = answer["category"]
    entities = answer.get("entities", {})
    core = CORE_FIELDS_BY_CATEGORY.get(category, [])
    explanations = []

    if not core:   # e.g. "general" category - no structured fields expected
        score = 1.0 if answer.get("cleaned_text") else 0.0
        explanations.append("general category - completeness based on non-empty response only")
    else:
        core_present = all(_is_filled(entities.get(f)) for f in core)
        optional = OPTIONAL_FIELDS_BY_CATEGORY.get(category, [])
        filled_optional = sum(1 for f in optional if _is_filled(entities.get(f)))

        if core_present:
            score = min(1.0, 0.85 + 0.05 * filled_optional)
            explanations.append(f"core field(s) {core} present" +
                                 (f"; +{filled_optional} optional field(s) filled" if filled_optional else ""))
        else:
            score = min(0.4, 0.1 * filled_optional)
            explanations.append(f"core field(s) {core} MISSING - only optional data present")

    state = answer.get("completeness", "complete")
    if state in ("partial", "interrupted"):
        score *= 0.5
        explanations.append(f"halved: answer was {state} (Day 24)")

    return round(clamp(score), 3), explanations


PLAUSIBILITY_BOUNDS = {
    ("experience", "years"): (0, 45),
    ("availability", "notice_period_days"): (0, 180),
    ("salary", "amount"): (1, 100_000_000),
}


def compute_consistency_base(answer: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Single-answer plausibility: is the extracted value within a sane
    range? Cross-question contradictions are caught separately, in
    detect_cross_question_inconsistencies(), since they require seeing
    every answer at once."""
    if answer["intent"] != "direct_answer":
        return 1.0, ["no extracted value to check - not penalized, not rewarded"]

    category = answer["category"]
    entities = answer.get("entities", {})
    explanations = []
    score = 1.0
    checked_any = False

    for (cat, field), (lo, hi) in PLAUSIBILITY_BOUNDS.items():
        if cat != category:
            continue
        value = entities.get(field)
        if value is None:
            continue
        checked_any = True
        if not (lo <= value <= hi):
            score = 0.2
            explanations.append(f"{field}={value} is outside the plausible range [{lo}, {hi}]")
        else:
            explanations.append(f"{field}={value} within plausible range [{lo}, {hi}]")

    if not checked_any:
        explanations.append(f"no numeric plausibility bounds defined for category={category}")

    return round(score, 3), explanations


# ==========================================================================
# 2. PER-QUESTION SCORING
# ==========================================================================

def score_question(answer: Dict[str, Any], scoring_importance: int) -> PerQuestionScoreBreakdown:
    clarity, exp_c = compute_clarity(answer)
    relevance, exp_r = compute_relevance(answer)
    completeness, exp_p = compute_completeness(answer)
    consistency, exp_k = compute_consistency_base(answer)

    params = ScoringParameters(clarity=clarity, relevance=relevance,
                                completeness=completeness, consistency=consistency)
    raw_score = round(params.weighted_sum() * 100, 2)

    explanations = [f"clarity: {e}" for e in exp_c] + [f"relevance: {e}" for e in exp_r] + \
                   [f"completeness: {e}" for e in exp_p] + [f"consistency: {e}" for e in exp_k]

    requires_review = answer["intent"] in ("off_topic", "vague", "missing") or completeness == 0.0

    return PerQuestionScoreBreakdown(
        question_id=answer["question_id"], category=answer["category"],
        scoring_importance=scoring_importance, parameters=params,
        raw_score=raw_score, explanations=explanations, requires_review=requires_review,
    )


# ==========================================================================
# 3. CROSS-QUESTION CONSISTENCY
# ==========================================================================
# Beyond what a single answer can tell you: does this answer agree with
# what the candidate said elsewhere in the same call? The Day 22 question
# bank asks both a total-experience question (Q020) and a skill-specific
# one (Q021) - a skill-specific figure can never exceed the total.

def detect_cross_question_inconsistencies(
    answers: List[Dict[str, Any]],
    breakdowns: Dict[str, PerQuestionScoreBreakdown],
    experience_scope: Dict[str, str],   # question_id -> "total" | "skill_specific"
) -> List[ConsistencyAdjustment]:
    adjustments: List[ConsistencyAdjustment] = []

    total_years, total_qid = None, None
    skill_entries = []   # (question_id, years)
    for answer in answers:
        if answer["category"] != "experience" or answer["intent"] != "direct_answer":
            continue
        years = answer.get("entities", {}).get("years")
        if years is None:
            continue
        scope = experience_scope.get(answer["question_id"])
        if scope == "total":
            total_years, total_qid = years, answer["question_id"]
        elif scope == "skill_specific":
            skill_entries.append((answer["question_id"], years))

    if total_years is not None:
        for qid, years in skill_entries:
            if years > total_years:
                issue = (f"{qid} claims {years} year(s) of skill-specific experience, which "
                         f"exceeds the {total_years} year(s) of total experience reported in {total_qid}")
                adjustments.append(ConsistencyAdjustment(
                    question_ids=[qid, total_qid], issue=issue, penalty_applied=0.6))
                for affected in (qid, total_qid):
                    if affected in breakdowns:
                        b = breakdowns[affected]
                        b.parameters.consistency = round(clamp(b.parameters.consistency - 0.6), 3)
                        b.raw_score = round(b.parameters.weighted_sum() * 100, 2)
                        b.explanations.append(f"consistency: -0.6 cross-question check - {issue}")
                        b.requires_review = True

    return adjustments


# ==========================================================================
# 4. AGGREGATION
# ==========================================================================

def aggregate_final_score(candidate_id: str, job_id: str, session_id: str,
                           breakdowns: List[PerQuestionScoreBreakdown],
                           consistency_adjustments: List[ConsistencyAdjustment]) -> FinalScreeningScore:
    total_weight = sum(b.scoring_importance for b in breakdowns) or 1
    overall_score = round(sum(b.raw_score * b.scoring_importance for b in breakdowns) / total_weight, 2)

    category_scores: Dict[str, List[float]] = {}
    for b in breakdowns:
        category_scores.setdefault(b.category, []).append(b.raw_score)
    category_scores = {cat: round(sum(v) / len(v), 2) for cat, v in category_scores.items()}

    review_qids = [b.question_id for b in breakdowns if b.requires_review]
    recommendation = recommendation_for(overall_score, bool(review_qids))

    summary = (f"Overall score {overall_score}/100 across {len(breakdowns)} questions "
               f"(importance-weighted). {len(review_qids)} question(s) flagged for review"
               + (f": {', '.join(review_qids)}." if review_qids else "."))
    if consistency_adjustments:
        summary += f" {len(consistency_adjustments)} cross-question inconsistency finding(s) applied."

    return FinalScreeningScore(
        candidate_id=candidate_id, job_id=job_id, session_id=session_id,
        per_question_scores=[b.to_dict() for b in breakdowns],
        category_scores=category_scores, overall_score=overall_score,
        consistency_adjustments=consistency_adjustments,
        questions_requiring_review=review_qids, recommendation=recommendation,
        explanation_summary=summary,
    )





# ==========================================================================
# 6. DEMO / DRIVER
# ==========================================================================
# Answers in this shape are exactly what Day 25's AnswerUnderstandingEngine
# .understand() returns - hand-built here so this file stays self-contained.

QUESTION_META = {
    "Q001": {"category": "general", "scoring_importance": 2},
    "Q030": {"category": "skills", "scoring_importance": 4},
    "Q020": {"category": "experience", "scoring_importance": 5},
    "Q021": {"category": "experience", "scoring_importance": 5},
    "Q041": {"category": "availability", "scoring_importance": 4},
    "Q051": {"category": "salary", "scoring_importance": 5},
}
EXPERIENCE_SCOPE = {"Q020": "total", "Q021": "skill_specific"}

DEMO_ANSWERS = [
    {"question_id": "Q001", "category": "general", "intent": "direct_answer",
     "completeness": "complete", "cleaned_text": "My name is Arjun Mehta.",
     "entities": {}, "topic_score": 1.0, "vagueness_flags": []},

    {"question_id": "Q030", "category": "skills", "intent": "direct_answer",
     "completeness": "complete", "cleaned_text": "I have worked with Python, SQL and AWS quite a lot.",
     "entities": {"skills": ["python", "sql", "aws"]}, "topic_score": 1.0, "vagueness_flags": []},

    {"question_id": "Q020", "category": "experience", "intent": "direct_answer",
     "completeness": "complete", "cleaned_text": "I have two years of total experience.",
     "entities": {"years": 2.0, "role": None, "company": None}, "topic_score": 1.0, "vagueness_flags": []},

    {"question_id": "Q021", "category": "experience", "intent": "direct_answer",
     "completeness": "complete", "cleaned_text": "Specifically in Python, about five years.",
     "entities": {"years": 5.0, "role": None, "company": None}, "topic_score": 1.0, "vagueness_flags": []},
    # ^ deliberately inconsistent with Q020 - triggers the cross-question check

    {"question_id": "Q041", "category": "availability", "intent": "direct_answer",
     "completeness": "complete",
     "cleaned_text": "Yes I'm willing to relocate, my notice period is thirty days.",
     "entities": {"willing_to_relocate": True, "notice_period_days": 30, "work_arrangement": None},
     "topic_score": 1.0, "vagueness_flags": []},

    {"question_id": "Q051", "category": "salary", "intent": "vague",
     "completeness": "complete", "cleaned_text": "Maybe around ten lakhs, not totally sure though.",
     "entities": {}, "topic_score": 0.5, "vagueness_flags": ["hedging_language_or_too_short"]},
]


def main():
    breakdowns_list: List[PerQuestionScoreBreakdown] = []
    for answer in DEMO_ANSWERS:
        meta = QUESTION_META[answer["question_id"]]
        breakdowns_list.append(score_question(answer, meta["scoring_importance"]))

    breakdowns_by_qid = {b.question_id: b for b in breakdowns_list}
    adjustments = detect_cross_question_inconsistencies(DEMO_ANSWERS, breakdowns_by_qid, EXPERIENCE_SCOPE)

    final_score = aggregate_final_score(
        candidate_id="CAND-004821", job_id="JOB-000137", session_id="SESS-JOB-000137-CAND-004821-9f2c1a",
        breakdowns=breakdowns_list, consistency_adjustments=adjustments,
    )

    with open(os.path.join(OUTPUT_DIR, "per_question_score_examples.json"), "w", encoding="utf-8") as f:
        json.dump([b.to_dict() for b in breakdowns_list], f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUTPUT_DIR, "final_screening_score_sample.json"), "w", encoding="utf-8") as f:
        json.dump(final_score.to_dict(), f, indent=2, ensure_ascii=False)

 
    print("Screening Scoring Engine - demo\n" + "=" * 60)
    for b in breakdowns_list:
        print(f"[{b.question_id}] {b.category:<12} raw_score={b.raw_score:<6} "
              f"review={b.requires_review}")
        p = b.parameters
        print(f"    clarity={p.clarity} relevance={p.relevance} "
              f"completeness={p.completeness} consistency={p.consistency}")
    print()
    print("Cross-question findings:")
    for adj in adjustments:
        print(f"  {adj.question_ids}: {adj.issue}")
    print()
    print(f"Overall score: {final_score.overall_score}/100")
    print(f"Category scores: {final_score.category_scores}")
    print(f"Recommendation: {final_score.recommendation}")
    print(f"\n{final_score.explanation_summary}")
    print("\nSaved: per_question_score_examples.json, final_screening_score_sample.json, "
          "figures/scoring_pipeline.png, figures/per_question_breakdown.png")


if __name__ == "__main__":
    main()
