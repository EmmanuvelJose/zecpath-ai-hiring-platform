"""
Day 24 - Transcript Normalization Module
==========================================
Deliverable 3 of 3 (Speech-to-Text Integration & Cleaning).

A small set of pure, independently-testable text-cleanup functions used by
the Clean Transcript Processor (clean_transcript_processor.py) to turn a
raw STT string into presentable text:

    - remove_filler_words   : strips "um", "uh", "like", ...
    - normalize_case        : lowercase then re-capitalize sentence starts
    - correct_punctuation   : adds a missing terminal '.' or '?'
    - normalize_numbers     : spelled-out numbers -> digits (extends Day 23)
    - normalize_whitespace  : collapses runs of spaces / stray space-before-punct

Every function is (str -> str) [or (str -> (str, list))] and has no side
effects, so it can be unit-tested and reused anywhere a raw transcript
string needs cleaning - not only inside the processor pipeline.
"""

import re
from typing import List, Tuple

# --------------------------------------------------------------------------
# Vocabularies
# --------------------------------------------------------------------------

FILLER_WORDS = [
    "umm", "um", "uhh", "uh", "you know", "i mean", "so yeah",
    "kind of", "sort of", "basically", "actually", "like",
]

QUESTION_STARTERS = {
    "what", "why", "how", "when", "where", "who", "which",
    "is", "are", "do", "does", "did", "can", "could",
    "will", "would", "should", "have", "has",
}

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20,
}


# --------------------------------------------------------------------------
# Individual cleanup rules
# --------------------------------------------------------------------------

def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and drop spaces stranded before punctuation."""
    text = re.sub(r"\s+([.,?!])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _collapse_stray_punctuation(text: str) -> str:
    """Removing a comma-bounded filler ('I have, like, five') leaves two
    adjacent commas behind ('I have,, five'). Collapse repeats and strip
    leading/orphaned punctuation left over from that removal."""
    text = re.sub(r"\s*,\s*(?=[,.?!])", "", text)   # comma immediately before another mark
    text = re.sub(r"[,]{2,}", ",", text)
    text = re.sub(r"^\s*[,.]+\s*", "", text)
    return normalize_whitespace(text)


def remove_filler_words(text: str) -> Tuple[str, List[str]]:
    """
    Strips filler words/phrases and returns (cleaned_text, removed_list) so
    the caller can keep an audit trail of exactly what was stripped.
    Longest phrases are matched first so "you know" isn't partially eaten
    by a shorter overlapping pattern.
    """
    removed: List[str] = []
    working = text
    for filler in sorted(FILLER_WORDS, key=len, reverse=True):
        pattern = rf"\b{re.escape(filler)}\b"
        matches = re.findall(pattern, working, flags=re.IGNORECASE)
        if matches:
            removed.extend(m.lower() for m in matches)
            working = re.sub(pattern, "", working, flags=re.IGNORECASE)
    return _collapse_stray_punctuation(working), removed


def normalize_case(text: str) -> str:
    """Lowercase everything, then capitalize the first letter of every
    sentence and every standalone 'i'. STT engines commonly return either
    all-lowercase or inconsistently-cased text; this makes it uniform."""
    text = text.lower()
    parts = re.split(r"([.?!]\s*)", text)
    rebuilt = []
    for chunk in parts:
        if chunk and chunk[0].isalpha():
            chunk = chunk[0].upper() + chunk[1:]
        rebuilt.append(chunk)
    result = "".join(rebuilt)
    result = re.sub(r"\bi\b", "I", result)
    return result


def correct_punctuation(text: str) -> str:
    """Adds a missing terminal mark. Uses the sentence's first word to
    decide between '.' and '?' - STT output for a question almost never
    keeps the question mark, since intonation is lost in the transcript."""
    text = normalize_whitespace(text)
    if not text:
        return text
    if text[0].isalpha():
        text = text[0].upper() + text[1:]
    if text[-1] not in ".?!":
        first_word_match = re.match(r"[A-Za-z']+", text)
        first_word = first_word_match.group(0).lower() if first_word_match else ""
        text += "?" if first_word in QUESTION_STARTERS else "."
    return text


def normalize_numbers(text: str) -> str:
    """Replaces standalone spelled-out numbers with digits, e.g.
    'about five years' -> 'about 5 years'. Leaves words that aren't in the
    lookup table (ordinals, larger numbers, etc.) untouched."""
    def repl(match: "re.Match") -> str:
        word = match.group(0).lower()
        return str(WORD_NUMBERS[word]) if word in WORD_NUMBERS else match.group(0)
    return re.sub(r"\b[A-Za-z]+\b", repl, text)


# --------------------------------------------------------------------------
# Composed pipeline (used directly by callers that don't need per-segment
# metadata - the Clean Transcript Processor calls the steps individually
# so it can record silence/interruption alongside them).
# --------------------------------------------------------------------------

def clean_text(raw_text: str) -> Tuple[str, List[str]]:
    """Runs the full normalization pipeline on a single string and returns
    (cleaned_text, filler_words_removed)."""
    text, removed = remove_filler_words(raw_text)
    text = normalize_case(text)
    text = normalize_numbers(text)
    text = correct_punctuation(text)
    return text, removed


if __name__ == "__main__":
    samples = [
        "um so yeah I have, like, five years of experience",
        "uh is that okay for you",
        "three years mostly backend work",
    ]
    for s in samples:
        cleaned, removed = clean_text(s)
        print(f"RAW:     {s}")
        print(f"CLEANED: {cleaned}   (removed: {removed})")
        print()
