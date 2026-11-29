"""
Day 24 - Clean Transcript Processor
=====================================
Deliverable 1 of 3 (Speech-to-Text Integration & Cleaning).

Consumes raw speech-to-text (STT) output - word-level tokens with
timestamps and confidence, the shape returned by any real STT provider -
and turns it into clean, structured segments ready for the Day 23
VoiceTranscript schema.

Pipeline (see figures/stt_cleaning_pipeline.png):

    Audio -> STT Provider(s) -> Raw Word Stream -> Silence Detection ->
    Interruption / Partial-Answer Classification -> Text Cleanup
    (transcript_normalization_module) -> CleanedSegment

Speech-to-text integration is behind a small STTProvider interface so a
real cloud engine (Google/Azure/Whisper/...) can be dropped in later
without changing the cleaning pipeline. MockSTTProvider is a deterministic
stand-in used here and by stt_accuracy_test_report.py (deliverable 2) to
exercise the pipeline across accents and noise levels without a live API.
"""

import json
import os
import random
import re
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List, Optional, Dict, Any

from transcript_normalization_module import (
    remove_filler_words, normalize_case, normalize_numbers,
    correct_punctuation,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_24")

SILENCE_THRESHOLD_SECONDS = 1.2        # gap between words counted as a silence event
MIN_WORDS_FOR_COMPLETE_ANSWER = 2
TRAILING_INCOMPLETE_WORDS = {
    "and", "but", "so", "because", "the", "to", "a", "an", "is", "was", "my", "i",
}


class CompletionStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"               # trailed off / too short
    INTERRUPTED = "interrupted"       # next speaker cut in before a natural end
    SILENCE_TIMEOUT = "silence_timeout"   # no speech captured at all


# ==========================================================================
# 1. RAW STT DATA MODEL
# ==========================================================================

@dataclass
class RawSTTWord:
    word: str
    start_time: float
    end_time: float
    confidence: float


@dataclass
class SilenceEvent:
    after_word_index: int
    start_time: float
    end_time: float
    duration: float


@dataclass
class CleanedSegment:
    segment_id: str
    speaker: str
    start_time: float
    end_time: float
    raw_text: str
    cleaned_text: str
    confidence: float
    completion_status: str
    provider: str
    silence_events: List[SilenceEvent] = field(default_factory=list)
    filler_words_removed: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==========================================================================
# 2. SPEECH-TO-TEXT SERVICE INTEGRATION
# ==========================================================================
# Any real provider (Google Speech-to-Text, Azure Speech, Whisper, ...)
# implements this same three-method interface, so the cleaning pipeline
# below never depends on a specific vendor SDK.

class STTProvider:
    name = "base"

    def transcribe(self, ground_truth_words: List[str], accent: str,
                    noise_level: float, seed: int) -> List[RawSTTWord]:
        raise NotImplementedError


# Accent-specific confusion pairs a real ASR model tends to make -
# used only to make the mock provider's errors representative of real
# accent-driven misrecognitions rather than pure noise.
ACCENT_CONFUSIONS = {
    "indian_en": {"three": "tree", "thirty": "dirty", "very": "wery", "work": "vork"},
    "british_en": {"schedule": "shedule", "data": "dahta", "can't": "cahnt"},
    "neutral_us": {},
    "heavy_noise_channel": {},
}
GENERIC_FILLERS = ["um", "uh", "like"]


class MockSTTProvider(STTProvider):
    """
    Deterministic, seedable STT simulator used for local development and
    testing without calling a paid cloud API. Models three realistic error
    modes at rates scaled by `noise_level` (0.0-1.0):
        - dropped_word_rate : the engine misses a word entirely
        - substitution_rate : the engine mishears a word (accent confusion
                               table first, then a generic letter-swap)
        - filler_insert_rate: the engine surfaces the speaker's own "um"/"uh"
    Returns no punctuation and all-lowercase text, matching real STT output.
    """

    def __init__(self, name: str, dropped_word_rate: float = 0.03,
                 substitution_rate: float = 0.05, filler_insert_rate: float = 0.10):
        self.name = name
        self.dropped_word_rate = dropped_word_rate
        self.substitution_rate = substitution_rate
        self.filler_insert_rate = filler_insert_rate

    def _confuse(self, word: str, accent: str, rng: random.Random) -> str:
        table = ACCENT_CONFUSIONS.get(accent, {})
        if word.lower() in table:
            return table[word.lower()]
        if len(word) > 3:
            i = rng.randint(1, len(word) - 2)
            return word[:i] + word[i + 1] + word[i] + word[i + 2:]
        return word

    def transcribe(self, ground_truth_words: List[str], accent: str,
                    noise_level: float, seed: int) -> List[RawSTTWord]:
        rng = random.Random(seed)
        out: List[RawSTTWord] = []
        t = 0.0
        for word in ground_truth_words:
            if rng.random() < self.dropped_word_rate * (1 + 2 * noise_level):
                continue

            if rng.random() < self.filler_insert_rate:
                filler = rng.choice(GENERIC_FILLERS)
                out.append(RawSTTWord(filler, round(t, 2), round(t + 0.28, 2),
                                       round(rng.uniform(0.45, 0.65), 2)))
                t += 0.35

            token = word
            substituted = False
            if rng.random() < self.substitution_rate * (1 + 2 * noise_level):
                token = self._confuse(word, accent, rng)
                substituted = True

            dur = max(0.2, len(token) * 0.075)
            conf = 0.97 - noise_level * 0.45 - (0.30 if substituted else 0.0)
            conf = round(max(0.15, min(0.99, conf + rng.uniform(-0.05, 0.05))), 2)
            out.append(RawSTTWord(token.lower(), round(t, 2), round(t + dur, 2), conf))
            t += dur + 0.05
        return out


# ==========================================================================
# 3. CLEAN TRANSCRIPT PROCESSOR
# ==========================================================================

class CleanTranscriptProcessor:
    """Turns raw STT word streams into CleanedSegments: detects silence
    gaps, classifies whether an answer landed complete/partial/interrupted,
    then runs the Day 24 normalization module over the text."""

    def __init__(self, silence_threshold: float = SILENCE_THRESHOLD_SECONDS):
        self.silence_threshold = silence_threshold

    def detect_silences(self, words: List[RawSTTWord]) -> List[SilenceEvent]:
        events = []
        for i in range(1, len(words)):
            gap = round(words[i].start_time - words[i - 1].end_time, 2)
            if gap >= self.silence_threshold:
                events.append(SilenceEvent(i - 1, words[i - 1].end_time,
                                            words[i].start_time, gap))
        return events

    def classify_completion(self, words: List[RawSTTWord],
                             interrupted_by_next_speaker: bool = False) -> CompletionStatus:
        if not words:
            return CompletionStatus.SILENCE_TIMEOUT
        if interrupted_by_next_speaker:
            return CompletionStatus.INTERRUPTED
        if len(words) < MIN_WORDS_FOR_COMPLETE_ANSWER:
            return CompletionStatus.PARTIAL
        last_word = re.sub(r"[^\w]", "", words[-1].word.lower())
        if last_word in TRAILING_INCOMPLETE_WORDS:
            return CompletionStatus.PARTIAL
        return CompletionStatus.COMPLETE

    def process_segment(self, segment_id: str, speaker: str, words: List[RawSTTWord],
                         provider: str = "unknown",
                         interrupted_by_next_speaker: bool = False) -> CleanedSegment:
        raw_text = " ".join(w.word for w in words)
        silences = self.detect_silences(words)
        status = self.classify_completion(words, interrupted_by_next_speaker)

        cleaned, removed = remove_filler_words(raw_text)
        cleaned = normalize_case(cleaned)
        cleaned = normalize_numbers(cleaned)
        if status == CompletionStatus.COMPLETE:
            cleaned = correct_punctuation(cleaned)
        elif cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:] + " …"   # trailing ellipsis marks cut-off text

        confidence = round(sum(w.confidence for w in words) / len(words), 3) if words else 0.0

        return CleanedSegment(
            segment_id=segment_id,
            speaker=speaker,
            start_time=words[0].start_time if words else 0.0,
            end_time=words[-1].end_time if words else 0.0,
            raw_text=raw_text,
            cleaned_text=cleaned,
            confidence=confidence,
            completion_status=status.value,
            provider=provider,
            silence_events=silences,
            filler_words_removed=removed,
        )

    def process_call(self, raw_segments: List[Dict[str, Any]]) -> List[CleanedSegment]:
        """raw_segments: ordered list of {segment_id, speaker, words, provider}.
        A candidate segment followed immediately (gap < 0.3s) by an AI
        segment is treated as interrupted - the AI cut in before the
        candidate naturally finished."""
        cleaned: List[CleanedSegment] = []
        for i, seg in enumerate(raw_segments):
            interrupted = False
            if seg["speaker"] == "candidate" and i + 1 < len(raw_segments):
                nxt = raw_segments[i + 1]
                if nxt["speaker"] == "ai" and seg["words"] and nxt["words"]:
                    gap = nxt["words"][0].start_time - seg["words"][-1].end_time
                    if gap < 0.3:
                        interrupted = True
            cleaned.append(self.process_segment(
                seg["segment_id"], seg["speaker"], seg["words"],
                provider=seg.get("provider", "unknown"),
                interrupted_by_next_speaker=interrupted,
            ))
        return cleaned


# ==========================================================================
# 4. DEMO / DRIVER - builds one synthetic call exercising every edge case
# ==========================================================================

def build_demo_call() -> List[Dict[str, Any]]:
    provider = MockSTTProvider("demo-provider", dropped_word_rate=0.0,
                                substitution_rate=0.0, filler_insert_rate=0.0)

    def words_at(sentence: str, start: float, gap_after: float = 0.0) -> List[RawSTTWord]:
        out, t = [], start
        for w in sentence.split():
            dur = max(0.2, len(w) * 0.08)
            out.append(RawSTTWord(w, round(t, 2), round(t + dur, 2), 0.9))
            t += dur + 0.05
        return out

    segments = [
        {"segment_id": "SEG-000", "speaker": "ai", "provider": "n/a",
         "words": words_at("how many years of experience do you have", 0.0)},

        {"segment_id": "SEG-001", "speaker": "candidate", "provider": "demo-provider",
         "words": words_at("um so yeah I have like five years", 4.5)},

        {"segment_id": "SEG-002", "speaker": "ai", "provider": "n/a",
         "words": words_at("are you willing to relocate", 15.0)},

        # long silence before the candidate responds -> silence event
        {"segment_id": "SEG-003", "speaker": "candidate", "provider": "demo-provider",
         "words": words_at("um", 18.5) + words_at("well I would need to", 22.0)},
        # ^ trails off on "to" -> PARTIAL, and has an internal >1.2s silence gap

        {"segment_id": "SEG-004", "speaker": "ai", "provider": "n/a",
         "words": words_at("what is your notice period", 26.0)},

        # candidate starts answering but AI talks over them -> INTERRUPTED
        {"segment_id": "SEG-005", "speaker": "candidate", "provider": "demo-provider",
         "words": words_at("it is about thirty days but", 30.0)},
        {"segment_id": "SEG-006", "speaker": "ai", "provider": "n/a",
         "words": words_at("sorry go ahead please continue", 32.1)},

        # no speech captured at all -> SILENCE_TIMEOUT
        {"segment_id": "SEG-007", "speaker": "candidate", "provider": "demo-provider",
         "words": []},
    ]
    return segments


def main():
    processor = CleanTranscriptProcessor()
    raw_segments = build_demo_call()
    cleaned_segments = processor.process_call(raw_segments)

    out = [s.to_dict() for s in cleaned_segments]
    with open(os.path.join(OUTPUT_DIR, "sample_cleaned_transcript.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Clean Transcript Processor - demo call\n" + "=" * 60)
    for seg in cleaned_segments:
        print(f"[{seg.segment_id}] {seg.speaker:<10} status={seg.completion_status:<16} "
              f"conf={seg.confidence}")
        print(f"    raw:     {seg.raw_text!r}")
        print(f"    cleaned: {seg.cleaned_text!r}")
        if seg.silence_events:
            print(f"    silence: {[e.duration for e in seg.silence_events]} sec gaps")
        print()

    print("Saved: sample_cleaned_transcript.json")


if __name__ == "__main__":
    main()
