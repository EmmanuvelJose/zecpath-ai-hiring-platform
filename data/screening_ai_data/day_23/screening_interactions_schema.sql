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
