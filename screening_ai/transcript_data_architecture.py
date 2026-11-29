"""
Day 23 - Transcript Data Architecture
======================================
Defines how AI voice screening calls are converted into structured,
AI-processable data. Builds directly on the Day 22 HR screening question
bank (hr_question_dataset.json / ai_conversation_objects.json): every
transcript segment and extracted answer produced here links back to a
`question_id` / `object_id` from that dataset.

This single script produces the three deliverables requested:
    1. Voice transcript schema              -> voice_transcript_schema.json
                                                (+ sample_voice_transcript.json)
    2. AI screening data structure           -> ai_screening_data_structure.json
                                                (+ sample_ai_screening_record.json)
    3. Metadata standards documentation      -> metadata_standards.json

It also emits the relational database schema for screening interactions
(screening_interactions_schema.sql) and two architecture figures
(figures/transcript_data_flow.png, figures/screening_er_diagram.png).

Design goals
------------
- Every object that references a candidate, job, question or timestamp
  uses the exact metadata standard defined in section 4 (Metadata
  Standards) - IDs, timestamp format and confidence banding are never
  redefined ad hoc elsewhere in the pipeline.
- The voice transcript schema is ASR-engine agnostic: word-level timing
  and confidence are optional so it accepts output from any speech-to-text
  provider.
- Normalization is a separate, versioned step (raw_text -> normalized_text)
  so the original ASR output is never lost, only annotated.
- The AI screening data structure is downstream-ready: its `overall_score`
  and `category_scores` fields feed directly into the Day 13 ATS scoring
  engine and Day 14 candidate ranking system.
"""

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "screening_ai_data", "day_23")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# ==========================================================================
# 1. METADATA STANDARDS  (Deliverable 3: Metadata standards documentation)
# ==========================================================================
# Every ID / timestamp / confidence value used anywhere in the transcript
# or screening pipeline must conform to one of these standards.

METADATA_STANDARDS: Dict[str, Any] = {
    "version": "1.0",
    "fields": {
        "candidate_id": {
            "format": "CAND-{6 digit zero-padded sequence}",
            "pattern": r"^CAND-\d{6}$",
            "example": "CAND-004821",
            "description": "Stable identifier for a candidate, issued once "
                            "at profile creation and reused across every "
                            "resume, screening call and ranking record.",
            "source_system": "Candidate Profile Service",
        },
        "job_id": {
            "format": "JOB-{6 digit zero-padded sequence}",
            "pattern": r"^JOB-\d{6}$",
            "example": "JOB-000137",
            "description": "Stable identifier for a job requisition.",
            "source_system": "Job Requisition Service",
        },
        "question_id": {
            "format": "Q{3 digit zero-padded code}",
            "pattern": r"^Q\d{3}$",
            "example": "Q021",
            "description": "Identifier of a screening question from the "
                            "Day 22 HR screening question bank. Every "
                            "transcript segment that answers a question "
                            "must carry this exact ID.",
            "source_system": "HR Screening Dataset (Day 22)",
        },
        "session_id": {
            "format": "SESS-{job_id}-{candidate_id}-{6 hex chars}",
            "pattern": r"^SESS-JOB-\d{6}-CAND-\d{6}-[0-9a-f]{6}$",
            "example": "SESS-JOB-000137-CAND-004821-9f2c1a",
            "description": "One AI screening call. All transcript segments "
                            "and screening answers for that call share this "
                            "session_id.",
            "source_system": "Screening Orchestrator",
        },
        "transcript_id": {
            "format": "TRX-{session_id}",
            "pattern": r"^TRX-SESS-.+$",
            "example": "TRX-SESS-JOB-000137-CAND-004821-9f2c1a",
            "description": "Identifier of the transcript document produced "
                            "for a session (1:1 with session_id).",
            "source_system": "Transcript Service",
        },
        "timestamp": {
            "format": "ISO 8601, UTC, millisecond precision",
            "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$",
            "example": "2026-09-16T10:32:07.482Z",
            "description": "All timestamps (call start/end, segment start/"
                            "end) are stored in UTC with a trailing 'Z'. "
                            "Client-local display timezone is applied at "
                            "render time only, never stored.",
            "source_system": "n/a (shared standard)",
        },
        "confidence_level": {
            "format": "float, 0.0-1.0 inclusive",
            "pattern": r"^0(\.\d+)?|1(\.0+)?$",
            "example": 0.93,
            "description": "Model confidence for an ASR transcription or an "
                            "extracted answer. Always the raw model "
                            "probability, never pre-rounded before storage.",
            "bands": {
                "high":   {"min": 0.85, "max": 1.00, "action": "auto_accept"},
                "medium": {"min": 0.60, "max": 0.849, "action": "flag_for_review"},
                "low":    {"min": 0.00, "max": 0.599, "action": "route_to_human_review"},
            },
            "source_system": "ASR Engine / AI Extraction Engine",
        },
    },
    "shared_conventions": {
        "encoding": "UTF-8 everywhere; original-language text is never "
                     "transliterated, only translated in a parallel field.",
        "language_codes": "ISO 639-1 (e.g. 'en', 'hi'), matching the "
                            "`translations` keys used in the Day 22 "
                            "question bank.",
        "schema_versioning": "Every stored document embeds a "
                              "`schema_version` and, where normalization "
                              "is applied, a `normalization_version`, so "
                              "old records remain replayable after rule "
                              "changes.",
        "pii_handling": "raw_text may contain PII (names, phone numbers, "
                          "salary figures). normalized_text and downstream "
                          "AI screening records store extracted structured "
                          "values only; raw audio and raw_text are subject "
                          "to the org's separate retention policy.",
    },
}

CONF_BANDS = METADATA_STANDARDS["fields"]["confidence_level"]["bands"]


def confidence_band(value: float) -> str:
    """Map a raw confidence float to its metadata-standard band name."""
    for name, rule in CONF_BANDS.items():
        if rule["min"] <= value <= rule["max"]:
            return name
    return "low"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + \
        f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"


# ==========================================================================
# 2. TRANSCRIPT NORMALIZATION RULES
# ==========================================================================

FILLER_WORDS = {"um", "uh", "uhh", "umm", "like", "you know", "i mean", "so yeah"}
BOOLEAN_YES = {"yes", "yeah", "yep", "sure", "correct", "affirmative"}
BOOLEAN_NO = {"no", "nope", "not really", "negative"}


def normalize_text(raw_text: str) -> str:
    """Lowercase, strip filler words/punctuation noise, collapse whitespace."""
    text = raw_text.lower().strip()
    text = re.sub(r"[^\w\s.,?'-]", "", text)
    for filler in FILLER_WORDS:
        text = re.sub(rf"\b{re.escape(filler)}\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
}


def normalize_boolean(normalized_text: str) -> Optional[bool]:
    tokens = set(normalized_text.split())
    if tokens & BOOLEAN_YES:
        return True
    if tokens & BOOLEAN_NO:
        return False
    return None


def normalize_number(normalized_text: str) -> Optional[float]:
    match = re.search(r"-?\d+(\.\d+)?", normalized_text)
    if match:
        return float(match.group())
    for token in normalized_text.split():
        if token in WORD_NUMBERS:
            return float(WORD_NUMBERS[token])
    return None


# ==========================================================================
# 3. VOICE TRANSCRIPT SCHEMA  (Deliverable 1)
# ==========================================================================

VOICE_TRANSCRIPT_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "$id": "https://zecser.ai/schemas/voice_transcript_schema.json",
    "title": "VoiceTranscript",
    "type": "object",
    "required": ["transcript_id", "session_id", "candidate_id", "job_id",
                 "started_at", "ended_at", "segments", "transcript_status",
                 "schema_version"],
    "properties": {
        "schema_version": {"type": "string", "const": "1.0"},
        "transcript_id": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["transcript_id"]["pattern"]},
        "session_id": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["session_id"]["pattern"]},
        "candidate_id": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["candidate_id"]["pattern"]},
        "job_id": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["job_id"]["pattern"]},
        "interview_type": {"type": "string", "enum": ["ai_voice_screening", "ai_chat_screening"]},
        "language": {"type": "string", "description": "ISO 639-1 code"},
        "started_at": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["timestamp"]["pattern"]},
        "ended_at": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["timestamp"]["pattern"]},
        "duration_seconds": {"type": "number", "minimum": 0},
        "audio_source": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "enum": ["phone", "app", "web"]},
                "recording_url": {"type": ["string", "null"]},
                "sample_rate_hz": {"type": "integer"},
            },
        },
        "normalization_version": {"type": "string"},
        "transcript_status": {"type": "string", "enum": ["in_progress", "completed", "failed", "partial"]},
        "segments": {
            "type": "array",
            "items": {"$ref": "#/definitions/TranscriptSegment"},
        },
    },
    "definitions": {
        "TranscriptSegment": {
            "type": "object",
            "required": ["segment_id", "sequence", "speaker", "start_time",
                         "end_time", "raw_text", "normalized_text", "confidence"],
            "properties": {
                "segment_id": {"type": "string"},
                "sequence": {"type": "integer", "minimum": 0},
                "speaker": {"type": "string", "enum": ["ai", "candidate"]},
                "question_id": {"type": ["string", "null"], "pattern": METADATA_STANDARDS["fields"]["question_id"]["pattern"]},
                "object_id": {"type": ["string", "null"], "description": "Linked Day 22 AICONV-* object id"},
                "start_time": {"type": "number", "minimum": 0, "description": "seconds from call start"},
                "end_time": {"type": "number", "minimum": 0},
                "raw_text": {"type": "string"},
                "normalized_text": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "confidence_band": {"type": "string", "enum": ["high", "medium", "low"]},
                "sentiment": {"type": ["string", "null"], "enum": ["positive", "neutral", "negative", None]},
                "words": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/TranscriptWord"},
                },
            },
        },
        "TranscriptWord": {
            "type": "object",
            "required": ["word", "start_time", "end_time", "confidence"],
            "properties": {
                "word": {"type": "string"},
                "start_time": {"type": "number"},
                "end_time": {"type": "number"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
    },
}


@dataclass
class TranscriptWord:
    word: str
    start_time: float
    end_time: float
    confidence: float


@dataclass
class TranscriptSegment:
    segment_id: str
    sequence: int
    speaker: str                       # "ai" | "candidate"
    start_time: float
    end_time: float
    raw_text: str
    confidence: float
    question_id: Optional[str] = None
    object_id: Optional[str] = None
    sentiment: Optional[str] = None
    words: List[TranscriptWord] = field(default_factory=list)
    normalized_text: str = field(init=False, default="")
    confidence_band: str = field(init=False, default="")

    def __post_init__(self):
        self.normalized_text = normalize_text(self.raw_text)
        self.confidence_band = confidence_band(self.confidence)


@dataclass
class VoiceTranscript:
    transcript_id: str
    session_id: str
    candidate_id: str
    job_id: str
    started_at: str
    ended_at: str
    duration_seconds: float
    segments: List[TranscriptSegment]
    interview_type: str = "ai_voice_screening"
    language: str = "en"
    transcript_status: str = "completed"
    normalization_version: str = "1.0"
    schema_version: str = "1.0"
    audio_source: Dict[str, Any] = field(default_factory=lambda: {
        "channel": "app", "recording_url": None, "sample_rate_hz": 16000,
    })

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


# ==========================================================================
# 4. AI SCREENING DATA STRUCTURE  (Deliverable 2)
# ==========================================================================

AI_SCREENING_DATA_STRUCTURE_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "$id": "https://zecser.ai/schemas/ai_screening_data_structure.json",
    "title": "AIScreeningInteraction",
    "type": "object",
    "required": ["interaction_id", "transcript_id", "candidate_id", "job_id",
                 "session_summary", "answers", "ai_screening_score", "schema_version"],
    "properties": {
        "schema_version": {"type": "string", "const": "1.0"},
        "interaction_id": {"type": "string"},
        "transcript_id": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["transcript_id"]["pattern"]},
        "candidate_id": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["candidate_id"]["pattern"]},
        "job_id": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["job_id"]["pattern"]},
        "session_summary": {
            "type": "object",
            "properties": {
                "total_questions_asked": {"type": "integer"},
                "mandatory_answered": {"type": "integer"},
                "optional_answered": {"type": "integer"},
                "completion_rate": {"type": "number", "minimum": 0, "maximum": 1},
                "overall_confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
        "answers": {
            "type": "array",
            "items": {"$ref": "#/definitions/ScreeningAnswer"},
        },
        "ai_screening_score": {
            "type": "object",
            "properties": {
                "category_scores": {"type": "object"},
                "overall_score": {"type": "number", "minimum": 0, "maximum": 100},
                "recommendation": {"type": "string", "enum": ["advance", "hold", "reject", "manual_review"]},
            },
        },
        "review_required": {"type": "boolean"},
    },
    "definitions": {
        "ScreeningAnswer": {
            "type": "object",
            "required": ["answer_id", "question_id", "segment_id", "extracted_value",
                         "expected_answer_type", "validation_status", "confidence_level"],
            "properties": {
                "answer_id": {"type": "string"},
                "question_id": {"type": "string", "pattern": METADATA_STANDARDS["fields"]["question_id"]["pattern"]},
                "object_id": {"type": "string", "description": "Day 22 AICONV-* object id"},
                "category": {"type": "string"},
                "segment_id": {"type": "string", "description": "FK -> TranscriptSegment.segment_id"},
                "extracted_value": {},
                "expected_answer_type": {"type": "string", "enum": ["text", "number", "boolean", "date", "enum"]},
                "validation_status": {"type": "string", "enum": ["valid", "invalid", "needs_review"]},
                "confidence_level": {"type": "number", "minimum": 0, "maximum": 1},
                "confidence_band": {"type": "string", "enum": ["high", "medium", "low"]},
                "scoring_importance": {"type": "integer", "minimum": 1, "maximum": 5},
                "flags": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
}


def extract_value(expected_type: str, normalized_text: str) -> Any:
    if expected_type == "boolean":
        return normalize_boolean(normalized_text)
    if expected_type == "number":
        return normalize_number(normalized_text)
    return normalized_text


def build_screening_answer(answer_id: str, question_id: str, object_id: str,
                            category: str, segment: TranscriptSegment,
                            expected_type: str, scoring_importance: int) -> Dict[str, Any]:
    value = extract_value(expected_type, segment.normalized_text)
    flags = []
    if value is None:
        flags.append("extraction_failed")
    if segment.confidence_band == "low":
        flags.append("low_asr_confidence")

    status = "valid"
    if value is None:
        status = "needs_review"
    elif segment.confidence_band == "low":
        status = "needs_review"

    return {
        "answer_id": answer_id,
        "question_id": question_id,
        "object_id": object_id,
        "category": category,
        "segment_id": segment.segment_id,
        "extracted_value": value,
        "expected_answer_type": expected_type,
        "validation_status": status,
        "confidence_level": segment.confidence,
        "confidence_band": segment.confidence_band,
        "scoring_importance": scoring_importance,
        "flags": flags,
    }


def build_ai_screening_interaction(transcript: VoiceTranscript,
                                    answers: List[Dict[str, Any]]) -> Dict[str, Any]:
    mandatory_answered = sum(1 for a in answers if a["validation_status"] == "valid")
    total = len(answers)
    overall_confidence = round(sum(a["confidence_level"] for a in answers) / total, 3) if total else 0.0

    category_scores: Dict[str, float] = {}
    for a in answers:
        cat = a["category"]
        weight = a["scoring_importance"] if a["validation_status"] == "valid" else 0
        category_scores.setdefault(cat, []).append(weight)
    category_scores = {cat: round(sum(w) / len(w) / 5 * 100, 1) for cat, w in category_scores.items()}

    overall_score = round(sum(category_scores.values()) / len(category_scores), 1) if category_scores else 0.0
    review_required = any(a["validation_status"] == "needs_review" for a in answers)
    recommendation = "manual_review" if review_required else (
        "advance" if overall_score >= 70 else "hold" if overall_score >= 45 else "reject"
    )

    return {
        "schema_version": "1.0",
        "interaction_id": f"AISCR-{transcript.session_id}",
        "transcript_id": transcript.transcript_id,
        "candidate_id": transcript.candidate_id,
        "job_id": transcript.job_id,
        "session_summary": {
            "total_questions_asked": total,
            "mandatory_answered": mandatory_answered,
            "optional_answered": total - mandatory_answered,
            "completion_rate": round(mandatory_answered / total, 2) if total else 0.0,
            "overall_confidence": overall_confidence,
        },
        "answers": answers,
        "ai_screening_score": {
            "category_scores": category_scores,
            "overall_score": overall_score,
            "recommendation": recommendation,
        },
        "review_required": review_required,
    }


# ==========================================================================
# 5. RELATIONAL DATABASE SCHEMA FOR SCREENING INTERACTIONS
# ==========================================================================

SCREENING_INTERACTIONS_SQL = """
-- Day 23: Relational schema for AI voice screening interactions.
-- Mirrors the JSON structures above; JSON columns hold nested detail
-- (words, flags) while indexed columns hold everything used for querying.

CREATE TABLE screening_sessions (
    session_id           TEXT PRIMARY KEY,      -- SESS-<job_id>-<candidate_id>-<hex>
    candidate_id          TEXT NOT NULL,          -- CAND-000000
    job_id                TEXT NOT NULL,          -- JOB-000000
    interview_type        TEXT NOT NULL CHECK (interview_type IN ('ai_voice_screening','ai_chat_screening')),
    language              TEXT NOT NULL DEFAULT 'en',
    started_at            TEXT NOT NULL,          -- ISO 8601 UTC
    ended_at              TEXT,
    duration_seconds      REAL,
    transcript_status     TEXT NOT NULL CHECK (transcript_status IN ('in_progress','completed','failed','partial')),
    normalization_version TEXT NOT NULL DEFAULT '1.0',
    schema_version         TEXT NOT NULL DEFAULT '1.0'
);

CREATE TABLE transcript_segments (
    segment_id       TEXT PRIMARY KEY,
    session_id       TEXT NOT NULL REFERENCES screening_sessions(session_id) ON DELETE CASCADE,
    sequence         INTEGER NOT NULL,
    speaker          TEXT NOT NULL CHECK (speaker IN ('ai','candidate')),
    question_id      TEXT,                        -- Q000, nullable for AI prompts w/o a question
    object_id        TEXT,                        -- AICONV-Q000
    start_time       REAL NOT NULL,
    end_time         REAL NOT NULL,
    raw_text         TEXT NOT NULL,
    normalized_text  TEXT NOT NULL,
    confidence       REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    confidence_band  TEXT NOT NULL CHECK (confidence_band IN ('high','medium','low')),
    sentiment        TEXT CHECK (sentiment IN ('positive','neutral','negative') OR sentiment IS NULL),
    UNIQUE (session_id, sequence)
);

CREATE TABLE transcript_words (
    word_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    segment_id   TEXT NOT NULL REFERENCES transcript_segments(segment_id) ON DELETE CASCADE,
    word         TEXT NOT NULL,
    start_time   REAL NOT NULL,
    end_time     REAL NOT NULL,
    confidence   REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1)
);

CREATE TABLE screening_answers (
    answer_id            TEXT PRIMARY KEY,
    session_id           TEXT NOT NULL REFERENCES screening_sessions(session_id) ON DELETE CASCADE,
    question_id          TEXT NOT NULL,
    object_id            TEXT,
    category              TEXT NOT NULL,
    segment_id           TEXT NOT NULL REFERENCES transcript_segments(segment_id),
    extracted_value_json TEXT,                     -- JSON-encoded typed value
    expected_answer_type TEXT NOT NULL CHECK (expected_answer_type IN ('text','number','boolean','date','enum')),
    validation_status    TEXT NOT NULL CHECK (validation_status IN ('valid','invalid','needs_review')),
    confidence_level      REAL NOT NULL CHECK (confidence_level BETWEEN 0 AND 1),
    confidence_band       TEXT NOT NULL CHECK (confidence_band IN ('high','medium','low')),
    scoring_importance    INTEGER NOT NULL CHECK (scoring_importance BETWEEN 1 AND 5),
    flags_json            TEXT                       -- JSON array of flag strings
);

CREATE TABLE ai_screening_scores (
    interaction_id     TEXT PRIMARY KEY,             -- AISCR-<session_id>
    session_id         TEXT NOT NULL UNIQUE REFERENCES screening_sessions(session_id) ON DELETE CASCADE,
    category_scores_json TEXT NOT NULL,
    overall_score      REAL NOT NULL CHECK (overall_score BETWEEN 0 AND 100),
    recommendation      TEXT NOT NULL CHECK (recommendation IN ('advance','hold','reject','manual_review')),
    review_required     INTEGER NOT NULL CHECK (review_required IN (0,1))
);

CREATE TABLE metadata_standards (
    field_name       TEXT PRIMARY KEY,
    format_pattern   TEXT NOT NULL,
    example_value    TEXT,
    description      TEXT
);

CREATE INDEX idx_segments_session   ON transcript_segments(session_id);
CREATE INDEX idx_segments_question  ON transcript_segments(question_id);
CREATE INDEX idx_answers_session    ON screening_answers(session_id);
CREATE INDEX idx_answers_status     ON screening_answers(validation_status);
CREATE INDEX idx_sessions_candidate ON screening_sessions(candidate_id);
CREATE INDEX idx_sessions_job       ON screening_sessions(job_id);
"""


def validate_sql_schema(sql_text: str) -> None:
    """Executes the DDL against an in-memory SQLite DB to prove it is valid."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(sql_text)
    conn.close()


# ==========================================================================
# 6. SAMPLE DATA  (built from a Day 22 style screening call)
# ==========================================================================

def build_sample_transcript() -> VoiceTranscript:
    candidate_id, job_id = "CAND-004821", "JOB-000137"
    session_id = f"SESS-{job_id}-{candidate_id}-9f2c1a"
    transcript_id = f"TRX-{session_id}"

    raw_exchanges = [
        ("ai", None, None, "Could you please tell me your full name for our records?", 0.99),
        ("candidate", "Q001", "AICONV-Q001", "Uh yeah, it's Arjun Mehta.", 0.91),
        ("ai", None, None, "Thanks Arjun. How many years of total work experience do you have?", 0.99),
        ("candidate", "Q020", "AICONV-Q020", "Um, about five years I think.", 0.78),
        ("ai", None, None, "How many years of experience do you have specifically in Python?", 0.99),
        ("candidate", "Q021", "AICONV-Q021", "Three years, mostly backend work.", 0.95),
        ("ai", None, None, "Are you willing to relocate to Bengaluru for this role?", 0.99),
        ("candidate", "Q041", "AICONV-Q041", "Yes, that works for me.", 0.55),
    ]

    segments: List[TranscriptSegment] = []
    t = 0.0
    for i, (speaker, qid, oid, text, conf) in enumerate(raw_exchanges):
        dur = max(1.5, len(text.split()) * 0.35)
        seg = TranscriptSegment(
            segment_id=f"{transcript_id}-SEG-{i:03d}",
            sequence=i,
            speaker=speaker,
            start_time=round(t, 2),
            end_time=round(t + dur, 2),
            raw_text=text,
            confidence=conf,
            question_id=qid,
            object_id=oid,
            sentiment="neutral",
        )
        segments.append(seg)
        t += dur + 0.4

    return VoiceTranscript(
        transcript_id=transcript_id,
        session_id=session_id,
        candidate_id=candidate_id,
        job_id=job_id,
        started_at="2026-09-16T10:30:00.000Z",
        ended_at="2026-09-16T10:34:12.500Z",
        duration_seconds=round(t, 2),
        segments=segments,
    )


CANDIDATE_QUESTION_META = {
    "Q001": ("Introduction", "text", 2),
    "Q020": ("Experience", "number", 5),
    "Q021": ("Experience", "number", 5),
    "Q041": ("Location", "boolean", 4),
}


def build_sample_screening_interaction(transcript: VoiceTranscript) -> Dict[str, Any]:
    answers = []
    n = 0
    for seg in transcript.segments:
        if seg.speaker != "candidate" or not seg.question_id:
            continue
        category, expected_type, weight = CANDIDATE_QUESTION_META[seg.question_id]
        n += 1
        answers.append(build_screening_answer(
            answer_id=f"{transcript.transcript_id}-ANS-{n:03d}",
            question_id=seg.question_id,
            object_id=seg.object_id,
            category=category,
            segment=seg,
            expected_type=expected_type,
            scoring_importance=weight,
        ))
    return build_ai_screening_interaction(transcript, answers)


# ==========================================================================
# 7. FIGURES
# ==========================================================================

def generate_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ---- Figure 1: Data flow diagram --------------------------------
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    stages = [
        "Voice Call\n(AI <-> Candidate)",
        "ASR Engine\n(speech-to-text)",
        "Raw Transcript\n(segments + words)",
        "Normalization\n(Sec. 2 rules)",
        "AI Extraction\n+ Scoring",
        "Screening Data\nStructure",
        "ATS Scoring /\nRanking (Day 13-14)",
    ]
    box_w, box_h, gap = 1.42, 1.5, 0.15
    x = 0.1
    centers = []
    colors = ["#4C72B0", "#4C72B0", "#55A868", "#55A868", "#C44E52", "#C44E52", "#8172B2"]
    for i, label in enumerate(stages):
        box = FancyBboxPatch((x, 1.0), box_w, box_h,
                              boxstyle="round,pad=0.05,rounding_size=0.08",
                              linewidth=1.2, edgecolor=colors[i], facecolor=colors[i] + "22")
        ax.add_patch(box)
        ax.text(x + box_w / 2, 1.0 + box_h / 2, label, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#222222")
        centers.append((x + box_w, 1.0 + box_h / 2))
        x += box_w + gap

    for i in range(len(centers) - 1):
        x0, y0 = centers[i]
        x1, _ = centers[i + 1]
        ax.add_patch(FancyArrowPatch((x0, y0), (x1 - gap, y0),
                                      arrowstyle="-|>", mutation_scale=14,
                                      linewidth=1.2, color="#444444"))

    ax.text(5.5, 0.35,
            "Metadata standard (candidate_id, job_id, question_id, timestamp, confidence_level) "
            "is attached at every stage",
            ha="center", va="center", fontsize=8, style="italic", color="#555555")
    ax.set_title("Day 23 - Transcript Data Flow: Voice Call to Structured Screening Data",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "transcript_data_flow.png"), dpi=180)
    plt.close(fig)

    # ---- Figure 2: ER diagram ----------------------------------------
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    tables = {
        "screening_sessions": (0.4, 6.7, ["session_id (PK)", "candidate_id", "job_id",
                                            "interview_type", "started_at", "ended_at",
                                            "transcript_status"]),
        "transcript_segments": (0.4, 3.1, ["segment_id (PK)", "session_id (FK)", "sequence",
                                             "speaker", "question_id", "raw_text",
                                             "normalized_text", "confidence"]),
        "transcript_words": (0.4, 0.3, ["word_id (PK)", "segment_id (FK)", "word",
                                          "start_time", "end_time", "confidence"]),
        "screening_answers": (5.3, 3.6, ["answer_id (PK)", "session_id (FK)", "question_id",
                                           "segment_id (FK)", "extracted_value_json",
                                           "validation_status", "confidence_level"]),
        "ai_screening_scores": (5.3, 6.9, ["interaction_id (PK)", "session_id (FK, unique)",
                                             "category_scores_json", "overall_score",
                                             "recommendation"]),
        "metadata_standards": (5.3, 0.3, ["field_name (PK)", "format_pattern",
                                            "example_value", "description"]),
    }

    def draw_table(x, y, name, cols):
        w, row_h = 3.7, 0.34
        h = row_h * (len(cols) + 1)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0",
                                     linewidth=1.3, edgecolor="#333333", facecolor="#EEF2FA"))
        ax.add_patch(mpatches.Rectangle((x, y + h - row_h), w, row_h,
                                          facecolor="#4C72B0", edgecolor="#333333", linewidth=1.3))
        ax.text(x + w / 2, y + h - row_h / 2, name, ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")
        for i, col in enumerate(cols):
            cy = y + h - row_h * (i + 2) + row_h / 2
            ax.text(x + 0.12, cy, col, ha="left", va="center", fontsize=7.6, color="#222222")
        return x, y, w, h

    boxes = {name: draw_table(x, y, name, cols) for name, (x, y, cols) in tables.items()}

    def connect(a, b, label=""):
        ax_, ay_, aw, ah = boxes[a]
        bx_, by_, bw, bh = boxes[b]
        start = (ax_ + aw, ay_ + ah - 0.3) if ax_ < bx_ else (ax_, ay_ + ah - 0.3)
        end = (bx_, by_ + bh - 0.3) if ax_ < bx_ else (bx_ + bw, by_ + bh - 0.3)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                      linewidth=1.1, color="#888888", connectionstyle="arc3,rad=0.12"))

    connect("screening_sessions", "transcript_segments")
    connect("screening_sessions", "screening_answers")
    connect("screening_sessions", "ai_screening_scores")
    connect("transcript_segments", "transcript_words")
    connect("transcript_segments", "screening_answers")

    ax.set_title("Day 23 - Screening Interactions: Entity-Relationship Diagram",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "screening_er_diagram.png"), dpi=180)
    plt.close(fig)


# ==========================================================================
# 8. DRIVER
# ==========================================================================

def main():
    # Deliverable 1: Voice transcript schema + a real sample instance
    with open(os.path.join(OUTPUT_DIR, "voice_transcript_schema.json"), "w", encoding="utf-8") as f:
        json.dump(VOICE_TRANSCRIPT_SCHEMA, f, indent=2, ensure_ascii=False)

    sample_transcript = build_sample_transcript()
    with open(os.path.join(OUTPUT_DIR, "sample_voice_transcript.json"), "w", encoding="utf-8") as f:
        json.dump(sample_transcript.to_dict(), f, indent=2, ensure_ascii=False)

    # Deliverable 2: AI screening data structure schema + sample record
    with open(os.path.join(OUTPUT_DIR, "ai_screening_data_structure.json"), "w", encoding="utf-8") as f:
        json.dump(AI_SCREENING_DATA_STRUCTURE_SCHEMA, f, indent=2, ensure_ascii=False)

    sample_interaction = build_sample_screening_interaction(sample_transcript)
    with open(os.path.join(OUTPUT_DIR, "sample_ai_screening_record.json"), "w", encoding="utf-8") as f:
        json.dump(sample_interaction, f, indent=2, ensure_ascii=False)

    # Deliverable 3: Metadata standards documentation
    with open(os.path.join(OUTPUT_DIR, "metadata_standards.json"), "w", encoding="utf-8") as f:
        json.dump(METADATA_STANDARDS, f, indent=2, ensure_ascii=False)

    # Relational DB schema for screening interactions
    validate_sql_schema(SCREENING_INTERACTIONS_SQL)
    with open(os.path.join(OUTPUT_DIR, "screening_interactions_schema.sql"), "w", encoding="utf-8") as f:
        f.write(SCREENING_INTERACTIONS_SQL.strip() + "\n")

    # Figures
    generate_figures()

    print("Generated files:")
    print("  - voice_transcript_schema.json")
    print("  - sample_voice_transcript.json          (", len(sample_transcript.segments), "segments )")
    print("  - ai_screening_data_structure.json")
    print("  - sample_ai_screening_record.json        (", len(sample_interaction["answers"]), "answers, "
          "overall_score =", sample_interaction["ai_screening_score"]["overall_score"], ")")
    print("  - metadata_standards.json")
    print("  - screening_interactions_schema.sql      (validated against SQLite)")
    print("  - figures/transcript_data_flow.png")
    print("  - figures/screening_er_diagram.png")


if __name__ == "__main__":
    main()
