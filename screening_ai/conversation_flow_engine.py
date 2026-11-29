"""
Day 29 - AI Conversation Flow Design
====================================
Single-file module covering the three Day 29 deliverables:

  1) AI call flow logic          -> ConversationEngine, classify / evaluate answers,
                                    follow-up triggers, fallback questions
  2) Conversation state machine  -> STATES + TRANSITIONS (data-driven, validated)
  3) Error-handling flow design  -> ERROR_POLICY, ErrorHandler, RetryPlanner,
                                    silence / confusion / repeated-answer handling

The whole design lives in DEFAULT_CONFIG (states, guarded transitions, questions,
polite messages, limits, retry schedule, error policy). Export it as JSON with
--export-config and edit it without touching the code.

Standard library only.

Usage
-----
  python conversation_flow_engine.py                       # run all demo calls
  python conversation_flow_engine.py --scenario silent_confused
  python conversation_flow_engine.py --validate            # check the state machine
  python conversation_flow_engine.py --mermaid             # print Mermaid state diagram
  python conversation_flow_engine.py --export-config conversation_flow_config.json
  python conversation_flow_engine.py --config my_config.json --results results.json

How one turn works
------------------
  candidate audio/text -> classify() -> EVENT -> guarded transition -> next state
  -> bot speaks (speak states) -> WAIT_ANSWER (the only state that waits for input)
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

# --------------------------------------------------------------------------
# Events that WAIT_ANSWER can receive (every one needs a complete guard chain)
# --------------------------------------------------------------------------
WAIT_EVENTS = (
    "ANSWER_COMPLETE", "ANSWER_VAGUE", "ANSWER_REPEATED", "SILENCE", "CONFUSION",
    "REPEAT_REQUEST", "REFUSAL", "OFF_TOPIC", "ASR_ERROR", "HUMAN_REQUEST",
    "RESCHEDULE_REQUEST", "DECLINE", "DISCONNECT", "TURN_LIMIT", "SYSTEM_FATAL",
)
STATE_KINDS = ("internal", "speak", "wait", "terminal")

# --------------------------------------------------------------------------
# The complete, data-driven design
# --------------------------------------------------------------------------
DEFAULT_CONFIG: dict[str, Any] = {
    "version": "1.0",
    "job": {"title": "Senior Data Analyst", "company": "Zecser"},
    "policies": {
        "silence_prompt_after_sec": 6,
        "max_silence_prompts": 2,
        "max_clarifications": 2,
        "max_follow_ups": 2,
        "max_repeated_answers": 1,
        "max_question_repeats": 2,
        "max_off_topic_redirects": 1,
        "max_asr_errors_per_question": 2,
        "max_asr_errors_per_call": 4,
        "asr_min_confidence": 0.5,
        "max_skipped_required": 2,
        "max_turns": 60,
        "repeat_similarity": 0.85,
    },
    "retry": {
        "max_attempts": 3,
        "schedule_hours": {
            "busy": [2, 24, 72],
            "technical": [0.25, 2, 24],
            "disconnected": [0.1, 2, 24],
            "incomplete": [24, 72, 120],
        },
        "calling_window": {"start": 9, "end": 19},
    },
    "messages": {
        "greeting": "Hello {name}, this is the AI screening assistant from {company}, calling about the "
                    "{job} role. This call is recorded to help our recruiters and takes about five minutes.",
        "silence_1": "Take your time - I'm still here.",
        "silence_2": "I'm not sure I can hear you. Whenever you're ready, the question was: {question}",
        "clarify": "Sorry, let me put that another way. {rephrase}",
        "redirect": "Thanks for sharing. To keep us on track, {rephrase}",
        "asr_1": "Sorry, I didn't catch that. Could you please say it again?",
        "asr_2": "The line seems unclear. Could you repeat that a little slower, please?",
        "repeat_question": "Of course. {question}",
        "repeated_ack": "Thank you, I have noted that already. Could you add something new - {new_angle}?",
        "skip": "No problem, let's move on to the next question.",
        "skip_refusal": "Understood, you don't have to share that. Let's continue.",
        "next_ack": ["Thank you.", "Got it.", "Noted, thanks."],
        "retry_offer": "It looks like now isn't ideal. I'll arrange another call for {when}. Thank you for your time.",
        "retry_technical": "I'm sorry, we are having technical trouble. I'll call you back {when}. Thank you for your patience.",
        "retry_incomplete": "Thanks for your time. I couldn't cover everything, so I'll call again {when} to finish.",
        "transfer": "Of course, I'll connect you with a recruiter now. Please hold.",
        "wrap_up": "That's all my questions. Thank you {name}, our recruiter will review your answers and be in touch soon.",
        "goodbye": "Goodbye and have a great day.",
        "decline_goodbye": "Understood, I won't call again. Thank you for your time and have a good day.",
        "hold": "One moment please.",
    },
    "questions": [
        {"id": "Q000", "kind": "consent", "required": True, "critical": True,
         "text": "Is now a good time to talk for about five minutes?",
         "rephrase": "I have a few short questions about the role. Is this a convenient moment - yes or no?",
         "fallback": None, "new_angle": "", "expects": ["yes_no"], "store_as": {},
         "topic_keywords": [],
         "follow_up_triggers": [
             {"id": "consent_unclear", "type": "missing_expected", "field": "yes_no",
              "ask": "Sorry, just to check - is now a good time, yes or no?"}]},
        {"id": "Q001", "kind": "general", "required": False,
         "text": "Please tell me a little about yourself and your current work.",
         "rephrase": "In a sentence or two, who are you professionally and what do you do?",
         "fallback": "Let's start simpler: what is your current job title, or what did you study?",
         "new_angle": "for example a recent project or your role", "expects": [], "store_as": {},
         "topic_keywords": ["work", "worked", "working", "analyst", "data", "student", "graduate",
                            "experience", "job", "career", "role", "company", "team", "developer",
                            "engineer", "project", "degree", "studied", "business", "analytics", "fresher"],
         "follow_up_triggers": [
             {"id": "too_short", "type": "too_short", "min_words": 6,
              "ask": "Could you tell me a bit more, for example what your day-to-day work involves?"}]},
        {"id": "Q030", "kind": "skills", "required": True,
         "text": "Which tools and technologies do you use in your work?",
         "rephrase": "Which software or programming languages do you use regularly?",
         "fallback": "Just name any tool you are comfortable with, for example Python, SQL or Excel.",
         "new_angle": "such as another tool you use", "expects": ["skills"], "store_as": {},
         "topic_keywords": ["python", "sql", "excel", "tools", "tool", "software", "language", "use", "using"],
         "follow_up_triggers": [
             {"id": "no_skills", "type": "missing_expected", "field": "skills",
              "ask": "Could you name the specific tools, for example Python, SQL or Excel?"}]},
        {"id": "Q020", "kind": "experience", "required": True,
         "text": "How many years of experience do you have in total?",
         "rephrase": "Roughly how long have you worked in data or analytics, in years?",
         "fallback": "Just a number is fine - about how many years have you worked?",
         "new_angle": "such as the companies or roles you had", "expects": ["years"],
         "store_as": {"years": "years_total"},
         "topic_keywords": ["year", "years", "experience", "worked", "fresher", "months"],
         "follow_up_triggers": [
             {"id": "no_years", "type": "missing_expected", "field": "years",
              "ask": "Could you give me the number of years, even roughly?"},
             {"id": "hedged_years", "type": "hedging",
              "ask": "Could you confirm your best estimate in years?"}]},
        {"id": "Q021", "kind": "experience", "required": True,
         "text": "For how long have you used your main skills, in years?",
         "rephrase": "How many years have you worked hands-on with the tools you mentioned?",
         "fallback": "About how many years of hands-on use do you have with your main tool?",
         "new_angle": "such as a specific project", "expects": ["years"],
         "store_as": {"years": "skill_years"},
         "topic_keywords": ["year", "years", "used", "using", "python", "sql", "tools"],
         "follow_up_triggers": [
             {"id": "no_skill_years", "type": "missing_expected", "field": "years",
              "ask": "Could you give me the number of years, even roughly?"},
             {"id": "skill_years_exceed_total", "type": "contradiction", "compare": "years_total",
              "ask": "Earlier you mentioned {years_total:g} years in total. Could you clarify how long you have used these tools?"}]},
        {"id": "Q041", "kind": "availability", "required": True,
         "text": "What is your notice period, and are you willing to relocate?",
         "rephrase": "How soon could you join, and could you move to Bengaluru if needed?",
         "fallback": "How many days of notice do you need to serve?",
         "new_angle": "such as an earlier joining option", "expects": ["notice", "relocate"], "store_as": {},
         "topic_keywords": ["notice", "days", "weeks", "months", "join", "relocate", "immediately", "move"],
         "follow_up_triggers": [
             {"id": "no_notice", "type": "missing_expected", "field": "notice",
              "ask": "How many days is your notice period?"},
             {"id": "no_relocation", "type": "missing_expected", "field": "relocate",
              "ask": "And would you be open to relocating?"}]},
        {"id": "Q051", "kind": "salary", "required": True,
         "text": "What annual salary are you expecting?",
         "rephrase": "What yearly salary would you be comfortable with?",
         "fallback": "Could you share a rough range for your yearly salary expectation?",
         "new_angle": "such as a range", "expects": ["salary"], "store_as": {},
         "topic_keywords": ["lakh", "lakhs", "lpa", "salary", "expect", "expecting", "crore", "thousand", "range"],
         "follow_up_triggers": [
             {"id": "no_salary", "type": "missing_expected", "field": "salary",
              "ask": "Could you give a number, for example in lakhs per year?"}]},
    ],
    "states": {
        "INIT": {"kind": "internal"},
        "GREETING": {"kind": "speak"},
        "ASK_QUESTION": {"kind": "speak"},
        "WAIT_ANSWER": {"kind": "wait"},
        "FOLLOW_UP": {"kind": "speak"},
        "CLARIFY": {"kind": "speak"},
        "SILENCE_PROMPT": {"kind": "speak"},
        "ASR_RECOVERY": {"kind": "speak"},
        "REPEAT_QUESTION": {"kind": "speak"},
        "REPEAT_ACK": {"kind": "speak"},
        "FALLBACK_QUESTION": {"kind": "speak"},
        "SKIP_QUESTION": {"kind": "speak"},
        "NEXT_QUESTION": {"kind": "internal"},
        "RETRY_OFFER": {"kind": "speak"},
        "TRANSFER_HUMAN": {"kind": "speak"},
        "DISCONNECT_HANDLER": {"kind": "internal"},
        "WRAP_UP": {"kind": "speak"},
        "END_COMPLETED": {"kind": "terminal", "say": "goodbye"},
        "END_DECLINED": {"kind": "terminal", "say": "decline_goodbye"},
        "END_RESCHEDULED": {"kind": "terminal", "say": "goodbye"},
        "END_TRANSFERRED": {"kind": "terminal"},
        "END_DISCONNECTED": {"kind": "terminal"},
    },
    # first entry whose guard passes wins; the last entry of every chain is unguarded
    "transitions": [
        {"from": "INIT", "event": "AUTO", "to": "GREETING"},
        {"from": "GREETING", "event": "AUTO", "to": "ASK_QUESTION"},
        {"from": "ASK_QUESTION", "event": "AUTO", "to": "WAIT_ANSWER"},
        {"from": "FOLLOW_UP", "event": "AUTO", "to": "WAIT_ANSWER"},
        {"from": "CLARIFY", "event": "AUTO", "to": "WAIT_ANSWER"},
        {"from": "SILENCE_PROMPT", "event": "AUTO", "to": "WAIT_ANSWER"},
        {"from": "ASR_RECOVERY", "event": "AUTO", "to": "WAIT_ANSWER"},
        {"from": "REPEAT_QUESTION", "event": "AUTO", "to": "WAIT_ANSWER"},
        {"from": "REPEAT_ACK", "event": "AUTO", "to": "WAIT_ANSWER"},
        {"from": "FALLBACK_QUESTION", "event": "AUTO", "to": "WAIT_ANSWER"},
        {"from": "SKIP_QUESTION", "event": "AUTO", "guard": "too_many_skips", "to": "RETRY_OFFER",
         "set": {"retry_reason": "incomplete"}},
        {"from": "SKIP_QUESTION", "event": "AUTO", "to": "NEXT_QUESTION"},
        {"from": "NEXT_QUESTION", "event": "AUTO", "guard": "has_next", "to": "ASK_QUESTION"},
        {"from": "NEXT_QUESTION", "event": "AUTO", "to": "WRAP_UP"},
        {"from": "RETRY_OFFER", "event": "AUTO", "to": "END_RESCHEDULED"},
        {"from": "TRANSFER_HUMAN", "event": "AUTO", "to": "END_TRANSFERRED"},
        {"from": "DISCONNECT_HANDLER", "event": "AUTO", "to": "END_DISCONNECTED"},
        {"from": "WRAP_UP", "event": "AUTO", "to": "END_COMPLETED"},

        {"from": "WAIT_ANSWER", "event": "ANSWER_COMPLETE", "to": "NEXT_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "ANSWER_VAGUE", "guard": "followup_left", "to": "FOLLOW_UP"},
        {"from": "WAIT_ANSWER", "event": "ANSWER_VAGUE", "guard": "is_critical", "to": "RETRY_OFFER",
         "set": {"retry_reason": "busy"}},
        {"from": "WAIT_ANSWER", "event": "ANSWER_VAGUE", "to": "NEXT_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "ANSWER_REPEATED", "guard": "repeat_left", "to": "REPEAT_ACK"},
        {"from": "WAIT_ANSWER", "event": "ANSWER_REPEATED", "to": "NEXT_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "SILENCE", "guard": "silence_left", "to": "SILENCE_PROMPT"},
        {"from": "WAIT_ANSWER", "event": "SILENCE", "guard": "fallback_available", "to": "FALLBACK_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "SILENCE", "guard": "is_critical", "to": "RETRY_OFFER",
         "set": {"retry_reason": "busy"}},
        {"from": "WAIT_ANSWER", "event": "SILENCE", "to": "SKIP_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "CONFUSION", "guard": "clarify_left", "to": "CLARIFY",
         "set": {"clarify_kind": "clarify"}},
        {"from": "WAIT_ANSWER", "event": "CONFUSION", "guard": "fallback_available", "to": "FALLBACK_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "CONFUSION", "guard": "is_critical", "to": "RETRY_OFFER",
         "set": {"retry_reason": "busy"}},
        {"from": "WAIT_ANSWER", "event": "CONFUSION", "to": "SKIP_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "REPEAT_REQUEST", "guard": "question_repeat_left", "to": "REPEAT_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "REPEAT_REQUEST", "guard": "clarify_left", "to": "CLARIFY",
         "set": {"clarify_kind": "clarify"}},
        {"from": "WAIT_ANSWER", "event": "REPEAT_REQUEST", "guard": "fallback_available", "to": "FALLBACK_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "REPEAT_REQUEST", "to": "SKIP_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "REFUSAL", "to": "SKIP_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "OFF_TOPIC", "guard": "redirect_left", "to": "CLARIFY",
         "set": {"clarify_kind": "redirect"}},
        {"from": "WAIT_ANSWER", "event": "OFF_TOPIC", "guard": "fallback_available", "to": "FALLBACK_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "OFF_TOPIC", "to": "SKIP_QUESTION"},
        {"from": "WAIT_ANSWER", "event": "ASR_ERROR", "guard": "asr_left", "to": "ASR_RECOVERY"},
        {"from": "WAIT_ANSWER", "event": "ASR_ERROR", "to": "RETRY_OFFER", "set": {"retry_reason": "technical"}},
        {"from": "WAIT_ANSWER", "event": "HUMAN_REQUEST", "to": "TRANSFER_HUMAN"},
        {"from": "WAIT_ANSWER", "event": "RESCHEDULE_REQUEST", "to": "RETRY_OFFER", "set": {"retry_reason": "busy"}},
        {"from": "WAIT_ANSWER", "event": "DECLINE", "to": "END_DECLINED"},
        {"from": "WAIT_ANSWER", "event": "TURN_LIMIT", "to": "RETRY_OFFER", "set": {"retry_reason": "incomplete"}},
        {"from": "*", "event": "DISCONNECT", "to": "DISCONNECT_HANDLER", "set": {"retry_reason": "disconnected"}},
        {"from": "*", "event": "SYSTEM_FATAL", "to": "RETRY_OFFER", "set": {"retry_reason": "technical"}},
    ],
    # system-side errors: retry with back-off, then degrade gracefully
    "error_policy": {
        "STT_TIMEOUT": {"retries": 2, "backoff_sec": [1, 2], "then": "ask_repeat", "severity": "warning", "speak_on_retry": True,
                        "note": "speech-to-text did not answer in time"},
        "ASR_LOW_CONFIDENCE": {"retries": 0, "backoff_sec": [], "then": "ask_repeat", "severity": "info",
                               "note": "transcript below confidence threshold"},
        "LLM_TIMEOUT": {"retries": 2, "backoff_sec": [0.5, 1.0], "then": "degrade_to_rules",
                        "severity": "warning", "note": "AI model slow or unavailable: use rule-based flow"},
        "TTS_FAILURE": {"retries": 1, "backoff_sec": [0.5], "then": "use_backup_voice", "severity": "error", "speak_on_retry": True,
                        "note": "voice synthesis failed"},
        "NETWORK_DROP": {"retries": 1, "backoff_sec": [20], "then": "checkpoint_and_callback",
                         "severity": "error", "note": "call audio lost"},
        "STORAGE_FAILURE": {"retries": 3, "backoff_sec": [1, 2, 4], "then": "buffer_and_continue",
                            "severity": "warning", "note": "could not save answers: never interrupt the call"},
        "UNKNOWN": {"retries": 1, "backoff_sec": [1], "then": "apologise_and_callback", "severity": "critical", "speak_on_retry": True,
                    "note": "unexpected failure"},
    },
}


# --------------------------------------------------------------------------
# Text understanding helpers (rule-based, no external libraries)
# --------------------------------------------------------------------------
_UNITS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
          "sixteen seventeen eighteen nineteen").split()
NUM_WORDS: dict[str, int] = {w: i + 1 for i, w in enumerate(_UNITS)}
NUM_WORDS["zero"] = 0
NUM_WORDS.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
                  "eighty": 80, "ninety": 90, "hundred": 100})
_NUM = (r"(?:\d+(?:\.\d+)?|(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[ -](?:one|two|three|"
        r"four|five|six|seven|eight|nine))?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|hundred))")
YEARS_RE = re.compile(rf"\b({_NUM})\s*\+?\s*(?:years?|yrs?)\b")
NOTICE_RE = re.compile(rf"\b({_NUM})\s*(days?|weeks?|months?)\b")
LAKH_RE = re.compile(rf"\b({_NUM})\s*(lakhs?|lacs?|lpa|crores?|k|thousand)\b")
SKILL_VOCAB = ("python", "sql", "aws", "excel", "tableau", "power bi", "java", "javascript", "pandas", "spark",
               "azure", "gcp", "looker", "r", "scala", "hadoop", "snowflake", "docker")
SKILL_RE = re.compile(r"\b(" + "|".join(re.escape(s) for s in SKILL_VOCAB) + r")\b")
AFFIRM_RE = re.compile(r"\b(yes|yeah|yep|sure|okay|ok|go ahead|fine|please do|of course|absolutely|good time)\b")
NEGATIVE_RE = re.compile(r"\b(no|nope|not now|not really)\b")
HEDGE_RE = re.compile(r"\b(maybe|perhaps|probably|i think|i guess|not sure|around|roughly|approximately|about)\b")
DECLINE_RE = re.compile(r"not interested|stop calling|do not call|don'?t call (me )?again|remove (my|me)|no thanks?")
HUMAN_RE = re.compile(r"(talk|speak) to (a |an |the )?(human|person|recruiter|someone|real)|real person|human agent")
RESCHEDULE_RE = re.compile(r"call (me )?(back|later|tomorrow|again)|not a good time|bad time|"
                           r"(i'?m|i am) (busy|driving|in a meeting)|in a meeting|busy right now|"
                           r"another time|other time|reschedule")
REPEAT_RE = re.compile(r"(can|could) you (please )?(repeat|say (that|it) again)|say (that|it) again|pardon|"
                       r"come again|didn'?t (hear|catch)|repeat (that|the question)")
CONFUSION_RE = re.compile(r"don'?t understand|do not understand|didn'?t understand|not sure what you mean|"
                          r"what do you mean|confus|unclear|not clear|\bhuh\b|what\?$|what is that")
REFUSAL_RE = re.compile(r"rather not|prefer not|don'?t want to (say|share|disclose|tell)|not comfortable|"
                        r"can'?t share|cannot share|no comment|won'?t (say|share|tell)|confidential")


def to_number(text: str) -> float | None:
    """'5' -> 5.0, 'twenty four' -> 24.0, 'thirty' -> 30.0"""
    text = text.strip().lower()
    try:
        return float(text)
    except ValueError:
        pass
    parts = re.split(r"[ -]", text)
    if all(p in NUM_WORDS for p in parts):
        return float(sum(NUM_WORDS[p] for p in parts))
    return None


def extract_facts(text: str) -> dict[str, Any]:
    """Pull the structured facts the questions ask for out of one answer."""
    low = text.lower()
    facts: dict[str, Any] = {"years": None, "notice_days": None, "salary": None, "relocate": None,
                             "skills": [], "yes_no": None}
    m = YEARS_RE.search(low)
    if m:
        facts["years"] = to_number(m.group(1))
    elif re.search(r"\b(fresher|no experience|less than a year|under a year)\b", low):
        facts["years"] = 0.0
    m = NOTICE_RE.search(low)
    if m:
        unit = {"day": 1, "week": 7, "month": 30}[m.group(2).rstrip("s")]
        value = to_number(m.group(1))
        if value is not None:
            facts["notice_days"] = value * unit
    elif re.search(r"\bimmediate(ly)?\b", low):
        facts["notice_days"] = 0.0
    m = LAKH_RE.search(low)
    if m:
        scale = {"lakh": 1e5, "lac": 1e5, "lpa": 1e5, "crore": 1e7, "k": 1e3, "thousand": 1e3}[m.group(2).rstrip("s")]
        value = to_number(m.group(1))
        if value is not None:
            facts["salary"] = value * scale
    if "relocat" in low:
        facts["relocate"] = not re.search(r"(can'?t|cannot|not|won'?t|unable|no)\b.{0,25}relocat", low)
    facts["skills"] = sorted(set(SKILL_RE.findall(low)))
    if NEGATIVE_RE.search(low) and not AFFIRM_RE.search(low):
        facts["yes_no"] = False
    elif AFFIRM_RE.search(low):
        facts["yes_no"] = True
    return facts


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass
class Turn:
    """One thing that happened on the line while the bot was waiting."""
    text: str = ""
    silence_sec: float = 0.0
    asr_confidence: float = 1.0
    disconnected: bool = False


def _new_question_counters() -> dict[str, Any]:
    return {"silence": 0, "clarify": 0, "follow_ups": 0, "repeated": 0, "q_repeats": 0, "off_topic": 0,
            "asr": 0, "fallback_used": False, "completed": False, "skipped": False,
            "last_text": None, "trigger": None}


@dataclass
class CallSession:
    call_id: str
    candidate: str
    state: str = "INIT"
    q_index: int = 0
    q: dict[str, Any] = field(default_factory=_new_question_counters)
    facts: dict[str, Any] = field(default_factory=dict)
    answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    heard: list[str] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    event_log: list[dict[str, Any]] = field(default_factory=list)
    path: list[str] = field(default_factory=list)
    turns: int = 0
    skipped_required: int = 0
    call_asr_errors: int = 0
    attempts_so_far: int = 0
    last_event: str = ""
    last_text: str = ""
    clarify_kind: str = "clarify"
    retry_reason: str = ""
    retry_plan: dict[str, Any] | None = None
    error_counts: dict[str, int] = field(default_factory=dict)
    degraded: bool = False
    tts_backup: bool = False
    unsaved_buffer: bool = False
    status: str = "in_progress"

    def checkpoint(self) -> dict[str, Any]:
        """Everything needed to resume the call at the same question later."""
        return {"call_id": self.call_id, "candidate": self.candidate, "q_index": self.q_index,
                "answers": copy.deepcopy(self.answers), "facts": dict(self.facts), "status": self.status}


@dataclass
class ErrorDecision:
    error: str
    action: str            # retry | ask_repeat | degrade_to_rules | use_backup_voice | ...
    wait_sec: float
    attempt: int
    severity: str
    note: str = ""


# --------------------------------------------------------------------------
# Error handling
# --------------------------------------------------------------------------
class ErrorHandler:
    """Decides what to do when a *system* component fails: retry with back-off,
    then degrade so the candidate never hears a crash."""

    def __init__(self, policy: dict[str, Any]):
        self.policy = policy

    def decide(self, session: CallSession, error_type: str) -> ErrorDecision:
        rule = self.policy.get(error_type) or self.policy["UNKNOWN"]
        key = error_type if error_type in self.policy else "UNKNOWN"
        session.error_counts[key] = session.error_counts.get(key, 0) + 1
        attempt = session.error_counts[key]
        if attempt <= rule["retries"]:
            wait = rule["backoff_sec"][min(attempt - 1, len(rule["backoff_sec"]) - 1)] if rule["backoff_sec"] else 0
            return ErrorDecision(key, "retry", float(wait), attempt, rule["severity"], rule.get("note", ""))
        return ErrorDecision(key, rule["then"], 0.0, attempt, rule["severity"], rule.get("note", ""))

    def guarded_call(self, session: CallSession, error_type: str, fn: Callable[[], Any],
                     sleep: Callable[[float], None] = lambda s: None) -> tuple[Any, ErrorDecision | None]:
        """Run fn(); on failure follow the retry policy. Returns (result, None) on success
        or (None, final_decision) once retries are exhausted."""
        while True:
            try:
                return fn(), None
            except Exception:  # noqa: BLE001 - any component failure is handled the same way
                decision = self.decide(session, error_type)
                if decision.action != "retry":
                    return None, decision
                sleep(decision.wait_sec)


class RetryPlanner:
    """Polite failure: when a call cannot finish, schedule the next attempt inside calling hours."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg

    def _into_window(self, when: datetime) -> datetime:
        window = self.cfg["calling_window"]
        if when.hour < window["start"]:
            return when.replace(hour=window["start"], minute=0, second=0, microsecond=0)
        if when.hour >= window["end"]:
            nxt = when + timedelta(days=1)
            return nxt.replace(hour=window["start"], minute=0, second=0, microsecond=0)
        return when

    def plan(self, attempts_so_far: int, reason: str, now: datetime, candidate_text: str = "") -> dict[str, Any]:
        if attempts_so_far >= self.cfg["max_attempts"]:
            return {"status": "exhausted", "reason": reason, "attempt": attempts_so_far + 1, "when": None,
                    "action": "stop calling; notify recruiter and send an SMS/e-mail invitation"}
        schedule = self.cfg["schedule_hours"].get(reason, self.cfg["schedule_hours"]["busy"])
        when = now + timedelta(hours=schedule[min(attempts_so_far, len(schedule) - 1)])
        low = candidate_text.lower()
        if "tomorrow" in low:
            base = (now + timedelta(days=1)).replace(minute=0, second=0, microsecond=0)
            hour = 17 if "evening" in low else 15 if "afternoon" in low else 10
            when = base.replace(hour=hour)
        when = self._into_window(when)
        return {"status": "scheduled", "reason": reason, "attempt": attempts_so_far + 1,
                "when": when.isoformat(timespec="minutes"),
                "when_text": when.strftime("%A %d %b at %H:%M"),
                "action": "call again and resume from the saved checkpoint"}


# --------------------------------------------------------------------------
# Config validation (the state machine must be complete and dead-end free)
# --------------------------------------------------------------------------
def validate_config(cfg: dict[str, Any]) -> list[str]:
    """Return a list of problems; an empty list means the design is sound."""
    problems: list[str] = []
    states, transitions = cfg["states"], cfg["transitions"]
    guard_names = set(GUARDS)
    for name, spec in states.items():
        if spec.get("kind") not in STATE_KINDS:
            problems.append(f"state {name}: unknown kind {spec.get('kind')!r}")
        if spec.get("say") and spec["say"] not in cfg["messages"]:
            problems.append(f"state {name}: unknown message key {spec['say']!r}")
    if "INIT" not in states:
        problems.append("missing INIT state")
    outgoing: dict[str, list[dict[str, Any]]] = {}
    for t in transitions:
        for key in ("from", "event", "to"):
            if key not in t:
                problems.append(f"transition {t}: missing '{key}'")
        if t.get("from") not in states and t.get("from") != "*":
            problems.append(f"transition from unknown state {t.get('from')!r}")
        if t.get("to") not in states:
            problems.append(f"transition to unknown state {t.get('to')!r}")
        if t.get("guard") and t["guard"] not in guard_names:
            problems.append(f"transition uses unknown guard {t['guard']!r}")
        outgoing.setdefault(t.get("from", ""), []).append(t)

    def chain(state: str, event: str) -> list[dict[str, Any]]:
        return [t for t in outgoing.get(state, []) + outgoing.get("*", []) if t.get("event") == event]

    for name, spec in states.items():
        kind = spec.get("kind")
        if kind == "terminal":
            if outgoing.get(name):
                problems.append(f"terminal state {name} has outgoing transitions")
            continue
        events = WAIT_EVENTS if kind == "wait" else ("AUTO",)
        for ev in events:
            steps = chain(name, ev)
            if not steps:
                problems.append(f"{name}: no transition for event {ev}")
            elif steps[-1].get("guard"):
                problems.append(f"{name}/{ev}: last transition is guarded (possible dead end)")
    # reachability from INIT and a path to a terminal from everywhere
    forward: dict[str, set[str]] = {s: set() for s in states}
    for t in transitions:
        targets = [t["to"]] if t.get("to") in states else []
        for src in (states if t.get("from") == "*" else [t.get("from")]):
            if src in forward:
                forward[src].update(targets)
    seen, stack = set(), ["INIT"]
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in forward:
            continue
        seen.add(cur)
        stack.extend(forward[cur])
    problems += [f"state {s} is unreachable from INIT" for s in states if s not in seen]
    terminals = {s for s, spec in states.items() if spec.get("kind") == "terminal"}
    for s in states:
        reach, stack = set(), [s]
        while stack:
            cur = stack.pop()
            if cur in reach:
                continue
            reach.add(cur)
            stack.extend(forward.get(cur, ()))
        if not reach & terminals:
            problems.append(f"state {s} cannot reach any terminal state")
    ids = [q["id"] for q in cfg["questions"]]
    if len(ids) != len(set(ids)):
        problems.append("duplicate question ids")
    for key in ("greeting", "silence_1", "silence_2", "clarify", "redirect", "asr_1", "asr_2", "repeat_question",
                "repeated_ack", "skip", "skip_refusal", "next_ack", "retry_offer", "retry_technical",
                "retry_incomplete", "transfer", "wrap_up", "goodbye", "decline_goodbye", "hold"):
        if key not in cfg["messages"]:
            problems.append(f"missing message {key!r}")
    return problems


def to_mermaid(cfg: dict[str, Any]) -> str:
    """Mermaid stateDiagram-v2 text for the configured machine."""
    lines = ["stateDiagram-v2", "    [*] --> INIT"]
    for t in cfg["transitions"]:
        label = t["event"] + (f" [{t['guard']}]" if t.get("guard") else "")
        lines.append(f"    {t['from'] if t['from'] != '*' else 'WAIT_ANSWER'} --> {t['to']}: {label}")
    lines += [f"    {s} --> [*]" for s, spec in cfg["states"].items() if spec["kind"] == "terminal"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Guards (named conditions used by the transition table)
# --------------------------------------------------------------------------
def _question(engine: ConversationEngine, s: CallSession) -> dict[str, Any]:
    return engine.questions[min(s.q_index, len(engine.questions) - 1)]


GUARDS: dict[str, Callable[[ConversationEngine, CallSession], bool]] = {
    "silence_left": lambda e, s: s.q["silence"] < e.pol["max_silence_prompts"],
    "clarify_left": lambda e, s: s.q["clarify"] < e.pol["max_clarifications"],
    "followup_left": lambda e, s: s.q["follow_ups"] < e.pol["max_follow_ups"] and s.q["trigger"] is not None,
    "repeat_left": lambda e, s: s.q["repeated"] < e.pol["max_repeated_answers"],
    "question_repeat_left": lambda e, s: s.q["q_repeats"] < e.pol["max_question_repeats"],
    "redirect_left": lambda e, s: s.q["off_topic"] < e.pol["max_off_topic_redirects"],
    "fallback_available": lambda e, s: bool(_question(e, s).get("fallback")) and not s.q["fallback_used"],
    "asr_left": lambda e, s: (s.q["asr"] < e.pol["max_asr_errors_per_question"]
                              and s.call_asr_errors < e.pol["max_asr_errors_per_call"]),
    "has_next": lambda e, s: s.q_index < len(e.questions),
    "too_many_skips": lambda e, s: s.skipped_required >= e.pol["max_skipped_required"],
    "is_critical": lambda e, s: bool(_question(e, s).get("critical")),
}


class EngineError(RuntimeError):
    """Raised only if the state machine is used incorrectly (validate_config prevents it)."""


# --------------------------------------------------------------------------
# 1) AI call flow logic
# --------------------------------------------------------------------------
class ConversationEngine:
    """Runs one screening call as a guarded state machine.

    engine = ConversationEngine()
    session, bot = engine.start("Aarav")           # bot = what the AI says first
    bot = engine.on_turn(session, Turn(text="Yes"))  # feed each candidate turn
    """

    def __init__(self, config: dict[str, Any] | None = None,
                 llm_hook: Callable[[str, dict[str, Any]], str | None] | None = None,
                 now: datetime | None = None):
        self.cfg = config or copy.deepcopy(DEFAULT_CONFIG)
        problems = validate_config(self.cfg)
        if problems:
            raise EngineError("invalid conversation config: " + "; ".join(problems))
        self.pol = self.cfg["policies"]
        self.questions = self.cfg["questions"]
        self.msg = self.cfg["messages"]
        self.errors = ErrorHandler(self.cfg["error_policy"])
        self.retry = RetryPlanner(self.cfg["retry"])
        self.llm_hook = llm_hook
        self.now = now or datetime.now()
        self.sleep: Callable[[float], None] = lambda seconds: None   # injectable for tests

    # ---- public API -------------------------------------------------------
    def start(self, candidate: str, call_id: str = "CALL-0001", attempts_so_far: int = 0):
        session = CallSession(call_id=call_id, candidate=candidate, attempts_so_far=attempts_so_far)
        session.path.append("INIT")
        out: list[tuple[str, str]] = []
        self._run_auto(session, out)
        return session, self._speak(session, out)

    def on_turn(self, session: CallSession, turn: Turn) -> str:
        if session.status != "in_progress":
            raise EngineError("call already finished")
        if session.state != "WAIT_ANSWER":
            raise EngineError(f"bot is not waiting for input (state {session.state})")
        session.turns += 1
        if turn.text:
            session.transcript.append({"speaker": "candidate", "text": turn.text})
        elif turn.disconnected:
            session.transcript.append({"speaker": "candidate", "text": "[line dropped]"})
        else:
            session.transcript.append({"speaker": "candidate",
                                       "text": f"[silence {turn.silence_sec:g}s]" if turn.silence_sec else "[unclear audio]"})
        event = "TURN_LIMIT" if session.turns > self.pol["max_turns"] else self.classify(session, turn)
        out: list[tuple[str, str]] = []
        self._fire(session, event, out)
        self._run_auto(session, out)
        return self._speak(session, out)

    def on_system_error(self, session: CallSession, error_type: str) -> tuple[ErrorDecision, str]:
        """Report a failing component (STT, TTS, LLM, network, storage) and get the recovery action."""
        decision = self.errors.decide(session, error_type)
        out: list[tuple[str, str]] = []
        session.event_log.append({"turn": session.turns, "state": session.state, "event": f"SYSTEM:{decision.error}",
                                  "action": decision.action, "attempt": decision.attempt})
        if decision.action == "retry":
            if self.cfg["error_policy"].get(decision.error, {}).get("speak_on_retry"):
                out.append((session.state, self.msg["hold"]))
        elif decision.action == "ask_repeat" and session.state == "WAIT_ANSWER":
            self._fire(session, "ASR_ERROR", out)
        elif decision.action == "degrade_to_rules":
            session.degraded = True
        elif decision.action == "use_backup_voice":
            session.tts_backup = True
        elif decision.action == "buffer_and_continue":
            session.unsaved_buffer = True
        elif decision.action == "checkpoint_and_callback" and session.status == "in_progress":
            self._fire(session, "DISCONNECT", out)
        elif decision.action == "apologise_and_callback" and session.status == "in_progress":
            self._fire(session, "SYSTEM_FATAL", out)
        self._run_auto(session, out)
        return decision, self._speak(session, out)

    def summary(self, session: CallSession) -> dict[str, Any]:
        content = [q for q in self.questions if q["kind"] != "consent"]
        status = Counter(session.answers.get(q["id"], {}).get("status", "not_asked") for q in content)
        return {
            "call_id": session.call_id, "candidate": session.candidate, "final_state": session.state,
            "turns": session.turns, "question_status": dict(status), "answers": session.answers,
            "facts": session.facts, "retry_plan": session.retry_plan,
            "event_counts": dict(Counter(e["event"] for e in session.event_log)),
            "path": session.path, "degraded_to_rules": session.degraded,
            "checkpoint": session.checkpoint(),
        }

    # ---- understanding the candidate -------------------------------------
    def classify(self, session: CallSession, turn: Turn) -> str:
        """Turn -> event. Rule-based; an optional LLM hook is tried first and skipped if it keeps failing."""
        q = self.questions[session.q_index]
        text = turn.text.strip()
        low = text.lower()
        if turn.disconnected:
            return "DISCONNECT"
        if not text:
            return "SILENCE" if turn.silence_sec >= self.pol["silence_prompt_after_sec"] else "ASR_ERROR"
        if turn.asr_confidence < self.pol["asr_min_confidence"]:
            return "ASR_ERROR"
        session.last_text = text
        hooked = self._ask_llm(session, text, q)
        if hooked in WAIT_EVENTS and not hooked.startswith("ANSWER"):
            return hooked
        for pattern, event in ((DECLINE_RE, "DECLINE"), (HUMAN_RE, "HUMAN_REQUEST"),
                               (RESCHEDULE_RE, "RESCHEDULE_REQUEST"), (CONFUSION_RE, "CONFUSION"),
                               (REPEAT_RE, "REPEAT_REQUEST"), (REFUSAL_RE, "REFUSAL")):
            if pattern.search(low):
                return event
        facts = extract_facts(text)
        if q["kind"] == "consent" and facts["yes_no"] is False:
            return "RESCHEDULE_REQUEST"
        return self.evaluate(session, q, text, facts)

    def _ask_llm(self, session: CallSession, text: str, q: dict[str, Any]) -> str | None:
        if not self.llm_hook or session.degraded:
            return None
        result, failure = self.errors.guarded_call(session, "LLM_TIMEOUT", lambda: self.llm_hook(text, q), self.sleep)
        if failure:
            session.degraded = True
            session.event_log.append({"turn": session.turns, "state": session.state, "event": "SYSTEM:LLM_TIMEOUT",
                                      "action": failure.action, "attempt": failure.attempt})
        return result

    def evaluate(self, session: CallSession, q: dict[str, Any], text: str, facts: dict[str, Any]) -> str:
        """Decide whether an answer is complete, vague (needs a follow-up) or a repeat."""
        session.q["last_text"] = text
        for key, dest in q.get("store_as", {}).items():
            if facts.get(key) is not None:
                session.facts[dest] = facts[key]
        for field_name in ("notice_days", "salary", "relocate"):
            if facts.get(field_name) is not None:
                session.facts[field_name] = facts[field_name]
        if facts["skills"]:
            session.facts["skills"] = sorted(set(session.facts.get("skills", [])) | set(facts["skills"]))
        words = tokens(text)
        if q["kind"] != "consent" and len(words) >= 3:
            for earlier in session.heard[-4:]:
                if difflib.SequenceMatcher(None, " ".join(words), " ".join(tokens(earlier))).ratio() >= self.pol["repeat_similarity"]:
                    return "ANSWER_REPEATED"
        if q["kind"] != "consent":
            session.heard.append(text)
        if q["kind"] != "consent" and len(words) >= 4 and self._off_topic(q, words, facts):
            return "OFF_TOPIC"
        session.q["trigger"] = None
        for trig in q["follow_up_triggers"]:
            if self._trigger_fires(session, q, trig, words, facts, text):
                session.q["trigger"] = trig
                return "ANSWER_VAGUE"
        session.q["completed"] = True
        return "ANSWER_COMPLETE"

    @staticmethod
    def _off_topic(q: dict[str, Any], words: list[str], facts: dict[str, Any]) -> bool:
        if any(facts.get(k) not in (None, [], False) for k in ("years", "notice_days", "salary", "relocate", "skills")):
            return False
        return bool(q.get("topic_keywords")) and not set(words) & set(q["topic_keywords"])

    def _trigger_fires(self, session: CallSession, q: dict[str, Any], trig: dict[str, Any],
                       words: list[str], facts: dict[str, Any], text: str) -> bool:
        kind = trig["type"]
        if kind == "missing_expected":
            field_name = trig["field"]
            value = {"notice": facts["notice_days"]}.get(field_name, facts.get(field_name))
            return value in (None, [])
        if kind == "hedging":
            return bool(HEDGE_RE.search(text.lower()))
        if kind == "too_short":
            return len(words) < trig["min_words"]
        if kind == "contradiction":
            total, now_value = session.facts.get(trig["compare"]), facts.get("years")
            return total is not None and now_value is not None and now_value > total
        return False

    # ---- state machine plumbing ------------------------------------------
    def _fire(self, session: CallSession, event: str, out: list[tuple[str, str]]) -> None:
        session.last_event = event
        for t in self.cfg["transitions"]:
            if t["from"] not in (session.state, "*") or t["event"] != event:
                continue
            guard = t.get("guard")
            if guard and not GUARDS[guard](self, session):
                continue
            session.event_log.append({"turn": session.turns, "state": session.state, "event": event,
                                      "guard": guard, "to": t["to"]})
            for key, value in t.get("set", {}).items():
                setattr(session, key, value)
            self._enter(session, t["to"], out)
            return
        raise EngineError(f"no transition for {event} in {session.state}")

    def _run_auto(self, session: CallSession, out: list[tuple[str, str]]) -> None:
        guard_rail = 0
        while session.status == "in_progress" and self.cfg["states"][session.state]["kind"] in ("speak", "internal"):
            guard_rail += 1
            if guard_rail > 50:
                raise EngineError("automatic transitions did not settle")
            self._fire(session, "AUTO", out)

    def _speak(self, session: CallSession, out: list[tuple[str, str]]) -> str:
        text = " ".join(t for _, t in out if t)
        if text:
            session.transcript.append({"speaker": "bot", "text": text, "state": session.state})
        return text

    # ---- entering a state: counters, messages, side effects --------------
    def _fmt(self, key: str, session: CallSession, **extra: Any) -> str:
        q = _question(self, session)
        return self.msg[key].format(name=session.candidate, company=self.cfg["job"]["company"],
                                    job=self.cfg["job"]["title"], question=q["text"],
                                    rephrase=q["rephrase"], new_angle=q["new_angle"], **extra)

    def _enter(self, session: CallSession, state: str, out: list[tuple[str, str]]) -> None:
        session.state = state
        session.path.append(state)
        q = _question(self, session)
        say: str | None = None
        if state == "GREETING":
            say = self._fmt("greeting", session)
        elif state == "ASK_QUESTION":
            say = q["text"]
        elif state == "FOLLOW_UP":
            session.q["follow_ups"] += 1
            trigger = session.q["trigger"]
            try:
                say = trigger["ask"].format(**session.facts)
            except (KeyError, IndexError, ValueError):
                say = trigger["ask"]
        elif state == "CLARIFY":
            session.q["clarify" if session.clarify_kind == "clarify" else "off_topic"] += 1
            say = self._fmt("clarify" if session.clarify_kind == "clarify" else "redirect", session)
        elif state == "SILENCE_PROMPT":
            session.q["silence"] += 1
            say = self._fmt("silence_1" if session.q["silence"] == 1 else "silence_2", session)
        elif state == "ASR_RECOVERY":
            session.q["asr"] += 1
            session.call_asr_errors += 1
            say = self.msg["asr_1" if session.q["asr"] == 1 else "asr_2"]
        elif state == "REPEAT_QUESTION":
            session.q["q_repeats"] += 1
            say = self._fmt("repeat_question", session)
        elif state == "REPEAT_ACK":
            session.q["repeated"] += 1
            say = self._fmt("repeated_ack", session)
        elif state == "FALLBACK_QUESTION":
            session.q["fallback_used"] = True
            say = q["fallback"]
        elif state == "SKIP_QUESTION":
            session.q["skipped"] = True
            if q["required"] and not session.q["last_text"]:
                session.skipped_required += 1
            say = self.msg["skip_refusal" if session.last_event == "REFUSAL" else "skip"]
        elif state == "NEXT_QUESTION":
            self._close_question(session, q)
            if session.last_event.startswith("ANSWER"):
                acks = self.msg["next_ack"]
                say = acks[session.q_index % len(acks)]
            session.q_index += 1                       # may equal len(questions): has_next then ends the call
            session.q = _new_question_counters()
        elif state == "RETRY_OFFER":
            self._close_question(session, q)
            plan = self.retry.plan(session.attempts_so_far, session.retry_reason or "busy", self.now, session.last_text)
            session.retry_plan = plan
            key = {"technical": "retry_technical", "incomplete": "retry_incomplete"}.get(session.retry_reason, "retry_offer")
            say = (self.msg[key].format(when=plan["when_text"]) if plan["status"] == "scheduled"
                   else "Thank you for your time. Our recruiter will contact you by message.")
        elif state == "TRANSFER_HUMAN":
            say = self.msg["transfer"]
        elif state == "DISCONNECT_HANDLER":
            self._close_question(session, q)
            session.retry_plan = self.retry.plan(session.attempts_so_far, "disconnected", self.now, "")
        elif state == "WRAP_UP":
            say = self._fmt("wrap_up", session)
        elif self.cfg["states"][state]["kind"] == "terminal":
            session.status = state.removeprefix("END_").lower()
            spec_say = self.cfg["states"][state].get("say")
            say = self.msg[spec_say] if spec_say else None
        if say:
            out.append((state, say))

    def _close_question(self, session: CallSession, q: dict[str, Any]) -> None:
        """Store the outcome of the current question (once)."""
        if q["kind"] == "consent" or q["id"] in session.answers:
            return
        if session.q["completed"]:
            status = "complete"
        elif session.q["last_text"]:
            status = "partial"
        elif session.q["skipped"]:
            status = "skipped"
        else:
            return
        session.answers[q["id"]] = {"status": status, "text": session.q["last_text"], "follow_ups": session.q["follow_ups"],
                                    "clarifications": session.q["clarify"], "silences": session.q["silence"],
                                    "used_fallback": session.q["fallback_used"]}


# --------------------------------------------------------------------------
# Demo calls (candidate personas)
# --------------------------------------------------------------------------
def T(text: str = "", **kw: Any) -> Turn:
    return Turn(text=text, **kw)


SILENT = T(silence_sec=8.0)
SCENARIOS: dict[str, dict[str, Any]] = {
    "cooperative": {
        "title": "Cooperative candidate (vague and inconsistent answers are followed up)",
        "turns": [T("Yes, go ahead."),
                  T("I'm a data analyst with a few years of experience in fintech."),
                  T("I use Python, SQL and AWS every day."),
                  T("Maybe around two years, not sure."),
                  T("It's two years."),
                  T("I have used Python and SQL for five years."),
                  T("Sorry, I meant two years with Python and SQL."),
                  T("My notice period is thirty days and I can relocate."),
                  T("Around twelve lakhs per year.")]},
    "silent_confused": {
        "title": "Silent and confused candidate (silence ladder, clarification, fallback, skip)",
        "turns": [T("Sure."), SILENT, SILENT, SILENT,
                  T("I don't understand the question."),
                  T("I am a fresher, I recently completed my degree."),
                  T("What do you mean?"), T("Sorry, I don't understand."), T("Huh?"),
                  T("I know Python."),
                  SILENT, SILENT, SILENT, T("Um, about one year I think."),
                  T("Still confused, what do you mean?"), T("I don't understand"), T("Not clear"),
                  T("About one year."),
                  T("Sixty days and I cannot relocate."), T("Fifteen lakhs per year.")]},
    "repeater": {
        "title": "Candidate who repeats the same answer and has a bad line",
        "turns": [T("Yes."),
                  T("I am a data analyst working on reports and dashboards."),
                  T("I know Python and SQL."),
                  T("I know Python and SQL.", ),
                  T("I know Python and SQL."),
                  T("kzzt", asr_confidence=0.2),
                  T("about three years", asr_confidence=0.3),
                  T("Three years of experience."),
                  T("Three years with Python."),
                  T("Immediately, and yes I can relocate."),
                  T("I'd rather not share my salary.")]},
    "callback_request": {
        "title": "Candidate is busy and asks for a call tomorrow",
        "turns": [T("I'm in a meeting right now, can you call me tomorrow afternoon?")]},
    "line_drops": {
        "title": "Line drops mid-call (checkpoint and resume later)",
        "turns": [T("Yes."), T("I work as a business analyst on marketing data projects."),
                  T("I use Excel and SQL."), Turn(disconnected=True)]},
    "wants_human": {
        "title": "Candidate asks for a human recruiter",
        "turns": [T("Yes, go on."), T("Can I talk to a real person please?")]},
    "not_interested": {
        "title": "Candidate declines and asks not to be called again",
        "turns": [T("Actually I'm not interested, please stop calling.")]},
    "system_trouble": {
        "title": "System trouble: AI model times out, audio is unclear, storage fails",
        "turns": [T("Yes."), T("I work as a data analyst building weekly reports."),
                  T("Python and SQL mostly."),
                  Turn(text="mumble", asr_confidence=0.1), Turn(text="mumble", asr_confidence=0.2),
                  Turn(text="mumble", asr_confidence=0.2)],
        "system_errors": {2: ["STORAGE_FAILURE"]},
        "flaky_llm": True},
}


def _flaky_llm(_text: str, _q: dict[str, Any]) -> str | None:
    raise TimeoutError("model did not answer in time")


def run_scenario(name: str, config: dict[str, Any] | None = None,
                 now: datetime | None = None) -> tuple[CallSession, dict[str, Any]]:
    spec = SCENARIOS[name]
    engine = ConversationEngine(config, llm_hook=_flaky_llm if spec.get("flaky_llm") else None,
                                now=now or datetime(2026, 9, 21, 11, 0))
    session, _ = engine.start("Aarav", call_id=f"CALL-{name.upper()}")
    for i, turn in enumerate(spec["turns"], 1):
        if session.status != "in_progress":
            break
        engine.on_turn(session, turn)
        for error in spec.get("system_errors", {}).get(i, []):
            engine.on_system_error(session, error)
    return session, engine.summary(session)


def print_transcript(name: str, session: CallSession) -> None:
    print(f"\n=== {name}: {SCENARIOS[name]['title']} ===")
    for line in session.transcript:
        speaker = "AI  " if line["speaker"] == "bot" else "CAND"
        print(f"{speaker}: {line['text']}")
    print(f"--> final state {session.state} | path: {' > '.join(session.path[-6:])}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI conversation flow engine")
    ap.add_argument("--config", help="JSON config to use instead of the built-in design")
    ap.add_argument("--export-config", metavar="PATH", help="write the built-in design as JSON and exit")
    ap.add_argument("--validate", action="store_true", help="validate the state machine and exit")
    ap.add_argument("--mermaid", action="store_true", help="print a Mermaid state diagram and exit")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), help="run one demo call (default: all)")
    ap.add_argument("--results", metavar="PATH", help="save demo call summaries as JSON")
    args = ap.parse_args(argv)

    if args.export_config:
        Path(args.export_config).write_text(json.dumps(DEFAULT_CONFIG, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"design written to {args.export_config}")
        return 0
    cfg = DEFAULT_CONFIG
    if args.config:
        try:
            cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: cannot read {args.config}: {exc}", file=sys.stderr)
            return 1
    if args.validate:
        problems = validate_config(cfg)
        print("state machine is valid: "
              f"{len(cfg['states'])} states, {len(cfg['transitions'])} transitions" if not problems
              else "\n".join(problems))
        return 1 if problems else 0
    if args.mermaid:
        print(to_mermaid(cfg))
        return 0

    results: dict[str, Any] = {}
    for name in ([args.scenario] if args.scenario else list(SCENARIOS)):
        try:
            session, summary = run_scenario(name, copy.deepcopy(cfg))
        except EngineError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print_transcript(name, session)
        results[name] = summary
    if args.results:
        Path(args.results).write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"\nresults written to {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
