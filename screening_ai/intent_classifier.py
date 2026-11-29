"""
Day 25 - Intent Classifier
=============================
Deliverable 2 of 3 (Answer Intent & Understanding Engine).

Classifies what a candidate's cleaned answer (the output of Day 24's
Clean Transcript Processor) is actually doing, before anything tries to
extract structured data from it:

    direct_answer          - answers the question with usable content
    off_topic               - doesn't address the question at all
    vague                    - hedges, no concrete value given
    missing                  - empty text / a silence timeout
    refusal                  - explicitly declines to answer
    clarification_request    - candidate asks the AI to repeat/clarify

This is a rule-based classifier (keyword + topic-overlap scoring), not a
trained model - consistent with the rest of the pipeline (Day 22-24), it
is fully deterministic and needs no training data or inference service.
Swapping in an ML/LLM classifier later only requires implementing the
same classify() signature.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional

from structured_answer_format import AnswerCategory, IntentLabel, CATEGORY_KEYWORDS

# --------------------------------------------------------------------------
# Marker vocabularies
# --------------------------------------------------------------------------

VAGUE_MARKERS = [
    "not sure", "not certain", "i think", "i guess", "maybe", "probably",
    "i don't know", "i dont know", "hard to say", "depends", "somewhere around",
    "kind of", "sort of", "i suppose", "could be",
]

REFUSAL_PATTERN = re.compile(
    r"\b(?:would\s+)?(?:rather|prefer)\s+not(?:\s+to)?\b|\bcan'?t disclose\b|"
    r"\bnot comfortable sharing\b|\bnot something i want to share\b|\bno comment\b",
    re.IGNORECASE,
)

CLARIFICATION_MARKERS = [
    "can you repeat", "could you repeat", "what do you mean",
    "could you clarify", "can you clarify", "say that again",
    "sorry what was the question", "pardon", "come again",
]

MIN_WORDS_FOR_CONFIDENT_ANSWER = 3
OFF_TOPIC_SCORE_THRESHOLD = 0.0   # zero keyword hits against the question's own category


@dataclass
class IntentResult:
    label: str
    confidence: float
    topic_score: float
    matched_markers: List[str] = field(default_factory=list)
    reason: str = ""


def _contains_any(text: str, phrases: List[str]) -> List[str]:
    lower = text.lower()
    return [p for p in phrases if p in lower]


def topic_overlap_score(text: str, category: str) -> float:
    """Fraction of the category's reference vocabulary that appears in the
    text, capped at 1.0. GENERAL has no vocabulary, so it always scores 1.0
    (no category to be off-topic against)."""
    keywords = CATEGORY_KEYWORDS.get(AnswerCategory(category), [])
    if not keywords:
        return 1.0
    lower = text.lower()
    hits = sum(1 for kw in keywords if kw in lower)
    return round(min(1.0, hits / 2), 3)   # 2+ keyword hits already counts as fully on-topic


def classify(cleaned_text: str, category: str, completeness: str = "complete") -> IntentResult:
    """Applies the classification rules in priority order - the first rule
    that matches wins, so e.g. an empty answer is always MISSING even if it
    would technically also score 0 on topic overlap."""

    text = (cleaned_text or "").strip()

    # 1. MISSING - nothing was said, or Day 24 already flagged a timeout.
    if not text or completeness == "silence_timeout":
        return IntentResult(IntentLabel.MISSING.value, 0.95, 0.0,
                             reason="empty text or silence_timeout from STT stage")

    # 2. REFUSAL - candidate explicitly declines.
    refusal_match = REFUSAL_PATTERN.search(text)
    if refusal_match:
        return IntentResult(IntentLabel.REFUSAL.value, 0.9, topic_overlap_score(text, category),
                             matched_markers=[refusal_match.group(0)], reason="refusal phrase matched")

    # 3. CLARIFICATION_REQUEST - candidate is asking the AI something back.
    clarify_hits = _contains_any(text, CLARIFICATION_MARKERS)
    if clarify_hits:
        return IntentResult(IntentLabel.CLARIFICATION_REQUEST.value, 0.85,
                             topic_overlap_score(text, category),
                             matched_markers=clarify_hits, reason="clarification phrase matched")

    topic_score = topic_overlap_score(text, category)
    vague_hits = _contains_any(text, VAGUE_MARKERS)
    word_count = len(re.findall(r"[A-Za-z0-9']+", text))

    # 4. VAGUE - hedging language present. This is checked regardless of
    #    topic_score: mentioning category keywords ("three years") while
    #    hedging ("not totally sure") is still an unreliable answer, not a
    #    confident one - the words present don't make the claim solid.
    if vague_hits:
        return IntentResult(IntentLabel.VAGUE.value, 0.75, topic_score,
                             matched_markers=vague_hits, reason="hedging language detected")

    # 5. OFF_TOPIC - answer never touches the question's own vocabulary and
    #    isn't just a short/vague reply either.
    if topic_score <= OFF_TOPIC_SCORE_THRESHOLD and word_count >= MIN_WORDS_FOR_CONFIDENT_ANSWER:
        return IntentResult(IntentLabel.OFF_TOPIC.value, 0.7, topic_score,
                             reason="no category keywords found in a substantial answer")

    # 6. VAGUE (fallback) - too short to extract anything reliable, even
    #    without an explicit hedge phrase.
    if word_count < MIN_WORDS_FOR_CONFIDENT_ANSWER and topic_score < 1.0:
        return IntentResult(IntentLabel.VAGUE.value, 0.6, topic_score,
                             reason="answer too short for confident extraction")

    # 7. DIRECT_ANSWER - default: on-topic, substantive, no red flags.
    confidence = round(0.6 + 0.4 * topic_score, 3)
    return IntentResult(IntentLabel.DIRECT_ANSWER.value, confidence, topic_score,
                         reason="on-topic content, no hedge/refusal/clarification markers")


if __name__ == "__main__":
    demo = [
        ("I have five years of experience in Python and AWS.", "experience"),
        ("Maybe around three years, not totally sure.", "experience"),
        ("I really enjoy hiking on weekends.", "salary"),
        ("", "availability"),
        ("I'd rather not disclose my current salary.", "salary"),
        ("Sorry, could you repeat the question?", "availability"),
        ("Yes I'm willing to relocate to Bengaluru.", "availability"),
    ]
    for text, category in demo:
        result = classify(text, category)
        print(f"[{category:<12}] {text!r}")
        print(f"    -> {result.label} (confidence={result.confidence}, topic_score={result.topic_score})")
        print(f"       reason: {result.reason}")
        print()
