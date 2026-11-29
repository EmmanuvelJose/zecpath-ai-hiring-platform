"""
Day 44 - Documentation & API Specification: HR Interview AI Service
===================================================================
Prepares the HR interview AI of Days 33-43 for integration and maintenance.
Single file covering the three Day 44 deliverables:

  1) HR AI architecture document  -> ARCHITECTURE, STAGES, architecture()
       The layers (HTTP transport, router, service, pipeline adapter, the
       Day 43 -> Day 42 -> Day 34-39 engines, stores), the contract of every
       pipeline stage and the module inventory, fingerprinted from the files
       actually loaded.
  2) API specification            -> ROUTES + SCHEMAS -> build_openapi()
       20 versioned endpoints (/v1) served by HRInterviewService through a
       transport-free Router and exposed over HTTP by serve(). Every request
       and response is checked against its JSON Schema; the OpenAPI 3.1
       document is generated from the same route table and its examples are
       recorded from live calls, so the specification cannot drift from the code.
  3) Developer handbook           -> HRInterviewClient, ERRORS, TROUBLESHOOTING,
                                     DOCUMENTED_FACTS, doctor()
       a Python client, the integration flow, an error catalogue (every code is
       triggered by a test), a troubleshooting runbook, an environment doctor
       and a drift check of every number the documents quote against the code.

What the API layer fixes (found while documenting the pipeline)
  * One decision. Day 42 re-decides after Day 39 has written its narrative, so
    the narrative named another recommendation than the report in 7 of the 17
    test sessions. The report re-renders the narrative from the final decision
    and runs the Day 39 verifier on it.
  * Cited risk flags. The Day 42 role-fit and availability flags carry no
    evidence, so their narrative lines fail the Day 39 citation check.
  * An empty answer. An answer with no words after cleaning ('[inaudible]',
    'Um, uh.') crashes Day 39 (relevance None in fuse()). The API keeps the
    question open and asks for a repeat (422 EMPTY_ANSWER).
  * A step-wise interview. The Day 34 state is stored as JSON between requests,
    so an interview survives a restart (file store) and any worker can continue it.
  * Eight integrity checks (I1-I8) on every report, on top of the Day 42 guard.

Days 33-43 files are loaded by path and never modified. Pure standard library.
Requires Python 3.14 (the Day 35/36 modules do).

Usage
-----
  python hr_interview_api.py                     # verify everything, write hr_interview_api_spec.json
  python hr_interview_api.py --serve             # HTTP server on 127.0.0.1:8044 (key: ZECPATH_API_KEY)
  python hr_interview_api.py --serve --data-dir store --port 9000
  python hr_interview_api.py --demo S04          # one interview through the client, question by question
  python hr_interview_api.py --doctor            # installation and environment diagnostics
  python hr_interview_api.py --selftest          # built-in checks
  python hr_interview_api.py --openapi spec.json # write only the OpenAPI document
  python hr_interview_api.py --root "path/to/Zecser Business LLP"
  python hr_interview_api.py --strict            # exit 1 if a verification gate fails

Exit codes: 0 success, 1 a self-test or (with --strict) a gate failed, 2 setup error.
"""
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import os
import re
import secrets
import socket
import statistics
import sys
import tempfile
import threading
import time
import traceback
import types
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.0.0"
API_PREFIX = "/v1"
SPEC_FILE = "hr_interview_api_spec.json"
REPORT_SCHEMA_ID = "zecpath/hr-interview-report/1.0"
HANDOFF_SCHEMA_ID = "zecpath/hr-round-handoff/1.0"

# ---------------------------------------------------------------------------
# Configuration (every limit and default of the API lives here)
# ---------------------------------------------------------------------------
CONFIG = {
    "server": {"host": "127.0.0.1", "port": 8044, "api_key_env": "ZECPATH_API_KEY", "root_env": "ZECPATH_ROOT",
               "data_dir_env": "ZECPATH_DATA_DIR", "max_body_bytes": 262_144, "api_key_header": "X-API-Key"},
    "limits": {"max_answer_chars": 6000, "max_words": 1500, "max_batch_turns": 40, "max_text_chars": 20_000},
    "interview": {"default_jurisdiction": "IN", "audio_features": ["word_timings", "text_only"]},
    "verification": {                       # Day 44 release gates (see gates())
        "latency_p95_ms_max": 500.0,         # any endpoint, in-process
        "parity_score_tol": 0.05,            # API vs direct Day 43 run, sessions without a disclosure
        "redacted_session_tol": 3.0,         # sessions whose disclosure drops one answer's timings
    },
}
PUBLIC_ROUTES = {"health", "openapi"}       # operation ids served without an API key

DAY43_FILE = ("interview_ai", "ethics_compliance_review.py")
DAY41_FILE = ("scoring", "unified_scoring_engine.py")
HR_CATEGORIES = ("self_introduction", "career_journey", "strengths_weaknesses", "teamwork_culture_fit",
                 "career_goals", "availability_commitment")
QUESTION_TYPES = HR_CATEGORIES + ("technical", "general")
FOLLOW_UP_KINDS = ("clarification", "deepening", "example", "scenario")
PURPOSE_IDS = ("ai_interview", "delivery_analysis", "recording_sharing", "talent_pool", "model_improvement",
               "fairness_monitoring")


# ---------------------------------------------------------------------------
# 0) Loading the system: Day 43 and, through it, Day 42 and Days 34-40
# ---------------------------------------------------------------------------
class SetupError(RuntimeError):
    pass


def _load(key, path):
    spec = importlib.util.spec_from_file_location(f"zecpath_{key}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path!r}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # leave the day folders untouched
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    return mod


def _sha(path, n=16):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:n]


def fingerprint(obj, n=16):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:n]


def find_project(root=None):
    """The project folder (interview_ai/ holds Days 34-43). An explicit root (argument or
    ZECPATH_ROOT) must be right: there is no silent fallback to another copy."""
    def ok(p):
        return os.path.isfile(os.path.join(p, *DAY43_FILE)) and os.path.isfile(os.path.join(p, "interview_ai", "hr_interview_simulation.py"))
    root = root or os.environ.get(CONFIG["server"]["root_env"])
    if root:
        if ok(root):
            return os.path.abspath(root)
        raise SetupError(f"root {root!r} does not contain interview_ai/ with Days 34-40 and '{os.path.join(*DAY43_FILE)}' (see T01)")
    here = os.path.dirname(os.path.abspath(__file__))
    for up in range(1, 5):
        c = os.path.abspath(os.path.join(here, *[".."] * up))
        if ok(c):
            return c
    raise SetupError("project folder not found (needs interview_ai/ with Days 34-40 and the Day 43 module); use --root (see T01)")


class Platform:
    """Everything the API runs on, loaded once per process: the Day 43 module and its System
    (the Day 42 pipeline and the Day 34-40 modules). Every file is fingerprinted."""

    def __init__(self, root=None):
        if sys.version_info < (3, 14):
            raise SetupError(f"Python {sys.version.split()[0]} found; the Day 35/36 modules need 3.14 or newer (see T02)")
        t0 = time.perf_counter()
        self.project = find_project(root)
        self.d43_path = os.path.join(self.project, *DAY43_FILE)
        self.d43 = _load("day43", self.d43_path)
        self.system = self.d43.System(self.project)
        self.d42, self.up, self.d40, self.mod = self.system.d42, self.system.up, self.system.d40, self.system.mod
        self.m34, self.m35, self.m36, self.m37, self.m39 = (self.mod[k] for k in ("day34", "day35", "day36", "day37", "day39"))
        self.Stable, self.Ethical = self.d43.make_ethical_pipeline(self.system)
        self.Service = make_service_pipeline(self)
        self.registry = self.m37.WeightRegistry()
        self.d41, self.d41_error = None, None
        p41 = os.path.join(self.project, *DAY41_FILE)
        if os.path.isfile(p41):
            try:
                self.d41 = _load("day41", p41)
            except Exception as e:                         # the hand-off check reports it; the API does not need Day 41
                self.d41_error = f"{type(e).__name__}: {e}"
        self.load_seconds = round(time.perf_counter() - t0, 3)

    def pipeline(self):
        """A fresh Day 43 pipeline instance (its caches and redaction audit start empty)."""
        return self.Service(self.up.sut)

    def inventory(self):
        """Every module the service runs on: path, sha256 prefix, version and role."""
        out = {k: v for k, v in self.system.describe().items() if "error" not in v}
        out["day43"] = {"path": os.path.relpath(self.d43_path, self.project), "sha256": _sha(self.d43_path),
                        "version": self.d43.VERSION, "role": "ethical pipeline: consent gate, redaction, delivery floor, explanations"}
        if self.d41 is not None:
            out["day41"] = {"path": os.path.join(*DAY41_FILE), "sha256": _sha(os.path.join(self.project, *DAY41_FILE)),
                            "version": self.d41.VERSION, "role": "downstream consumer: unified scoring (hand-off contract)"}
        me = os.path.abspath(__file__)
        out["day44"] = {"path": os.path.relpath(me, self.project), "sha256": _sha(me), "version": VERSION,
                        "role": "this API layer"}
        return dict(sorted(out.items()))


def make_service_pipeline(pf):
    """The Day 43 pipeline driven by recorded answers instead of a scripted persona."""

    class ServicePipeline(pf.Ethical):
        """converse() returns the turns the API collected question by question (or the turns of
        a recorded transcript); everything after the conversation is the unchanged Day 43 code
        path: consent gate, redaction, Day 35/36 delivery, refined Day 37 score with the content
        gate and the delivery floor, Day 39 summary, decision policy, ethics record."""

        def converse(self, persona):
            turns, summary = persona["_recorded"]
            return copy.deepcopy(turns), dict(summary)

        def run(self, persona, style="verbatim"):
            if persona.get("_text_only"):          # no word timings: the Day 43 content-only path
                persona = dict(persona, adjustment=True)
            return super().run(persona, style)

        def summarize(self, persona, d35, d36, d37):
            d39 = super().summarize(persona, d35, d36, d37)
            d39["header"]["interview"].update(date=persona.get("interview_date"),
                                              format=f"AI HR interview (Zecpath HR Interview API {API_PREFIX[1:]})")
            return d39

    return ServicePipeline


# ---------------------------------------------------------------------------
# 1) Data formats: JSON Schemas (2020-12 subset) - one source for validation and the spec
# ---------------------------------------------------------------------------
def _o(props, required=(), additional=False, **kw):
    return {"type": "object", "properties": props, "required": list(required), "additionalProperties": additional, **kw}


def _a(items, **kw):
    return {"type": "array", "items": items, **kw}


def _ref(name):
    return {"$ref": f"#/components/schemas/{name}"}


_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_DATE = {"type": "string", "format": "date", "description": "ISO date, YYYY-MM-DD"}
_ID_RE = r"^[A-Za-z0-9_.:\-]{1,64}$"
_ANY_OBJ = {"type": "object"}
_NUM_OR_NULL = {"type": ["number", "null"]}

SCHEMAS = {
    "Error": _o({"error": _o({
        "code": {"type": "string", "description": "Stable machine-readable code (see x-zecpath-errors)"},
        "message": _STR, "status": {"type": "integer"},
        "request_id": {"type": "string", "description": "Echoed in the X-Request-ID header; quote it in support requests"},
        "details": _a({}), "hint": {"type": "string", "description": "Troubleshooting runbook entry (T01-T17)"},
    }, ["code", "message", "status", "request_id"])}, ["error"]),
    "Role": _o({
        "title": {"type": "string", "minLength": 1, "maxLength": 120},
        "level": {"enum": ["fresher", "experienced"]},
        "type": {"enum": ["technical", "non_technical", "customer_facing"]},
        "band": _a({"type": "number", "minimum": 0, "maximum": 60}, minItems=2, maxItems=2,
                   description="Years of experience the role expects [min, max]; used only to route seniority for review"),
    }, ["title", "level", "type"]),
    "Profile": _o({
        "experience_years": {"type": "number", "minimum": 0, "maximum": 60},
        "notice_period_days": {"type": "integer", "minimum": 0, "maximum": 365},
        "willing_to_relocate": _BOOL,
        "graduation_year": {"type": "integer", "minimum": 1950, "maximum": 2100},
    }, description="The four job-related resume facts the consistency check reads. Any other key (name, gender, age, "
                   "photo, institution ...) is rejected: the API never accepts a protected attribute."),
    "WordTiming": _o({"w": {"type": "string", "minLength": 1, "maxLength": 64},
                      "start": {"type": "number", "minimum": 0}, "end": {"type": "number", "minimum": 0}},
                     ["w", "start", "end"], description="One ASR word; seconds from the end of the question audio"),
    "ConsentRequest": _o({
        "candidate_ref": {"type": "string", "pattern": _ID_RE, "description": "Your opaque applicant id (never a name or email)"},
        "jurisdiction": {"enum": ["IN", "EU", "US"]},
        "given_on": _DATE,
        "adult_confirmed": _BOOL,
        "language": {"type": "string", "pattern": r"^[a-z]{2}$"},
        "channel": {"enum": ["voice", "web", "form"]},
        "replies": _o({q: _a({"type": "string", "maxLength": 500}, maxItems=3) for q in ("Q1", "Q2", "Q3", "Q4", "Q5")},
                      ["Q1"], description="What the candidate said to each consent question, in order (a re-ask adds a reply)"),
        "self_identification_form": {"type": ["boolean", "null"]},
    }, ["candidate_ref", "given_on", "adult_confirmed", "replies"]),
    "Gate": _o({
        "ai_interview": _BOOL, "mode": {"enum": ["full", "content_only", "human_interview"]},
        "reason": _STR, "stages": _a(_STR),
        **{p: _BOOL for p in PURPOSE_IDS[1:]},
    }, ["ai_interview", "mode", "reason", "stages"]),
    "ConsentRecord": _o({
        "consent_id": {"type": "string", "pattern": r"^cns_[0-9a-f]{12}$"},
        "candidate_pseudonym": {"type": "string", "pattern": r"^c-[0-9a-f]{12}$"},
        "notice_version": {"type": ["string", "null"]}, "given_on": {"type": ["string", "null"]},
        "purposes": {"type": "object", "additionalProperties": _BOOL},
        "withdrawn": {"type": "object", "additionalProperties": _STR},
        "gate": _ref("Gate"),
        "ledger": _o({"events": {"type": "integer"}, "verified": _BOOL}, ["events", "verified"]),
    }, ["consent_id", "candidate_pseudonym", "purposes", "gate", "ledger"]),
    "WithdrawRequest": _o({"on": _DATE, "purposes": _a({"enum": list(PURPOSE_IDS)}, minItems=1)}, ["on"]),
    "Notice": _o({
        "notice_version": _STR, "jurisdiction": _STR, "script": _STR, "reading_ease": {"type": "number"},
        "optional_questions": {"type": "object", "additionalProperties": _STR},
        "purposes": _a(_o({"id": _STR, "asked_as": _STR, "required": _BOOL, "label": _STR, "if_refused": _STR},
                          ["id", "asked_as", "required", "label", "if_refused"])),
        "delivery_analysis": _STR,
    }, ["notice_version", "jurisdiction", "script", "purposes"]),
    "InterviewCreate": _o({
        "candidate_ref": {"type": "string", "pattern": _ID_RE},
        "consent_id": {"type": "string", "pattern": r"^cns_[0-9a-f]{12}$"},
        "role": _ref("Role"), "profile": _ref("Profile"),
        "jurisdiction": {"enum": ["IN", "EU", "US"]},
        "interview_date": _DATE,
        "audio_features": {"enum": CONFIG["interview"]["audio_features"],
                           "description": "word_timings: every answer carries ASR word timings (full mode possible); "
                                          "text_only: plain transcripts, content-only scoring"},
        "adjustment_requested": {"type": "boolean", "description": "The candidate asked for an adjustment: content-only scoring"},
    }, ["candidate_ref", "consent_id", "role", "interview_date"]),
    "Question": _o({
        "question_id": {"type": "string", "pattern": r"^Q\d{2}$"},
        "text": _STR, "kind": {"enum": ["primary", *FOLLOW_UP_KINDS]},
        "category": {"enum": list(HR_CATEGORIES)}, "phase": {"enum": ["introduction", "core_hr", "closing"]},
        "level": {"type": "integer", "minimum": 1, "maximum": 3}, "template_id": _STR,
        "parent_id": {"type": ["string", "null"]}, "min_words": {"type": "integer"},
    }, ["question_id", "text", "kind", "category", "phase", "level", "template_id", "parent_id"]),
    "Progress": _o({"answered": {"type": "integer"}, "follow_ups": {"type": "integer"}, "phase": {"type": ["string", "null"]},
                    "level": {"type": "integer"}, "follow_up_budget": {"type": "integer"}},
                   ["answered", "follow_ups", "phase", "level"]),
    "InterviewState": _o({
        "interview_id": {"type": "string", "pattern": r"^int_[0-9a-f]{12}$"},
        "status": {"enum": ["awaiting_answer", "ready_to_score", "scored"]},
        "source": {"enum": ["live", "batch"]},
        "candidate_pseudonym": _STR, "role": _ref("Role"), "interview_date": _STR,
        "mode": {"enum": ["full", "content_only"]}, "mode_reasons": _a(_STR),
        "question": {"anyOf": [_ref("Question"), {"type": "null"}]},
        "progress": _ref("Progress"),
        "turns": _a(_o({"question_id": _STR, "kind": _STR, "category": _STR, "question": _STR,
                        "answer_redacted": {"type": ["string", "null"]}}, ["question_id", "kind", "question"])),
        "links": {"type": "object", "additionalProperties": _STR},
    }, ["interview_id", "status", "mode", "question", "progress", "links"]),
    "AnswerSubmit": _o({
        "question_id": {"type": "string", "pattern": r"^Q\d{2}$"},
        "text": {"type": "string", "minLength": 1, "maxLength": CONFIG["limits"]["max_answer_chars"], "pattern": r"\w",
                 "description": "ASR transcript of the answer, at least one letter or digit (speaker labels, timestamps "
                                "and [noise] tags are removed)"},
        "words": _a(_ref("WordTiming"), maxItems=CONFIG["limits"]["max_words"]),
    }, ["question_id", "text"]),
    "AnswerResult": _o({
        "interview_id": _STR,
        "accepted": _o({"question_id": _STR, "personal_details_removed": {"type": "integer"},
                        "timings": {"enum": ["kept", "dropped", "none"]}, "replayed": _BOOL},
                       ["question_id", "personal_details_removed", "timings", "replayed"]),
        "next_action": {"enum": ["follow_up", "next_topic", "complete"]},
        "next_question": {"anyOf": [_ref("Question"), {"type": "null"}]},
        "status": {"enum": ["awaiting_answer", "ready_to_score"]},
        "progress": _ref("Progress"), "warnings": _a(_STR),
    }, ["interview_id", "accepted", "next_action", "next_question", "status", "progress"]),
    "RecordedTurn": _o({
        "question_id": {"type": "string", "pattern": r"^[A-Za-z0-9_\-]{1,16}$"},
        "question": {"type": "string", "minLength": 1, "maxLength": 1000},
        "category": {"enum": list(QUESTION_TYPES)}, "kind": {"enum": ["primary", *FOLLOW_UP_KINDS]},
        "parent_id": {"type": ["string", "null"]},
        "text": {"type": "string", "minLength": 1, "maxLength": CONFIG["limits"]["max_answer_chars"], "pattern": r"\w"},
        "words": _a(_ref("WordTiming"), maxItems=CONFIG["limits"]["max_words"]),
    }, ["question_id", "question", "category", "kind", "text"]),
    "BatchScoreRequest": _o({
        **{k: v for k, v in [("candidate_ref", {"type": "string", "pattern": _ID_RE}),
                             ("consent_id", {"type": "string", "pattern": r"^cns_[0-9a-f]{12}$"}),
                             ("role", _ref("Role")), ("profile", _ref("Profile")), ("jurisdiction", {"enum": ["IN", "EU", "US"]}),
                             ("interview_date", _DATE), ("audio_features", {"enum": CONFIG["interview"]["audio_features"]}),
                             ("adjustment_requested", _BOOL)]},
        "turns": _a(_ref("RecordedTurn"), minItems=1, maxItems=CONFIG["limits"]["max_batch_turns"]),
    }, ["candidate_ref", "consent_id", "role", "interview_date", "turns"]),
    "InterviewReport": _o({
        "schema": {"const": REPORT_SCHEMA_ID}, "interview_id": _STR, "candidate_pseudonym": _STR,
        "role": _ref("Role"), "interview_date": _STR, "source": {"enum": ["live", "batch"]},
        "mode": {"enum": ["full", "content_only"]}, "mode_reasons": _a(_STR),
        "hr_score": _o({"value": {"type": "number", "minimum": 0, "maximum": 100}, "band": {"enum": ["Strong", "Good", "Borderline", "Weak"]},
                        "range_90": _a({"type": "number"}, minItems=2, maxItems=2), "margin_90": {"type": "number"},
                        "weight_profile": _o({"name": _STR, "fingerprint": _STR, "selected_by": _STR}, ["name", "fingerprint"]),
                        "content_gate": _ANY_OBJ, "delivery_floor": {"type": ["object", "null"]}},
                       ["value", "band", "range_90", "weight_profile"]),
        "parameters": _a(_o({"parameter": {"enum": ["relevance", "communication", "confidence", "consistency"]},
                             "label": _STR, "score": _NUM_OR_NULL, "weight": {"type": "number"},
                             "points": _NUM_OR_NULL, "source": _STR}, ["parameter", "score", "weight", "points"]),
                         minItems=4, maxItems=4),
        "decision": _o({"recommendation": {"enum": ["Advance", "Human review", "Extend interview", "Hold - human decision"]},
                        "score_decision": {"enum": ["Advance", "Human review", "Hold - human decision"]},
                        "borderline": _BOOL, "human_review_required": _BOOL, "reasons": _a(_STR, minItems=1),
                        "decision_lines": _ANY_OBJ, "policy": _STR, "note": _STR},
                       ["recommendation", "score_decision", "borderline", "human_review_required", "reasons"]),
        "risk_flags": _a(_o({"category": _STR, "severity": {"enum": ["low", "medium", "high", "critical"]},
                             "statement": _STR, "evidence": _a(_ANY_OBJ, minItems=1), "action": _STR},
                            ["category", "severity", "statement", "evidence"], additional=True)),
        "inconsistencies": _a(_ANY_OBJ), "strengths": _a(_ANY_OBJ), "development_areas": _a(_ANY_OBJ),
        "follow_up_questions": _a(_ANY_OBJ),
        "questions": _a(_o({"id": _STR, "kind": _STR, "category": _STR, "question": _STR, "answer_redacted": _STR,
                            "relevance": _NUM_OR_NULL, "communication": _NUM_OR_NULL, "confidence": _NUM_OR_NULL,
                            "answer_score": _NUM_OR_NULL, "influence": _NUM_OR_NULL},
                           ["id", "kind", "category", "question", "relevance", "answer_score"])),
        "narrative": _o({"text": _STR, "verification": _ANY_OBJ, "regenerated": _BOOL}, ["text", "verification"]),
        "explanation": _o({"recruiter_note": _STR, "candidate_note": _STR, "checks_passed": _BOOL},
                          ["recruiter_note", "candidate_note", "checks_passed"]),
        "ethics": _o({"consent": _ANY_OBJ, "redactions": _ANY_OBJ, "leak_scan": _ANY_OBJ, "profile_keys_dropped": _a(_STR),
                      "adjustment_signal": _BOOL}, ["consent", "redactions", "leak_scan"]),
        "conversation": _ANY_OBJ,
        "integrity": _o({"passed": _BOOL, "checks": _a(_o({"id": _STR, "check": _STR, "passed": _BOOL, "detail": _STR},
                                                          ["id", "check", "passed"])), "anomalies": _a(_ANY_OBJ)},
                        ["passed", "checks", "anomalies"]),
        "provenance": _o({"api_version": _STR, "pipeline": _STR, "modules": _ANY_OBJ, "report_fingerprint": _STR},
                         ["api_version", "pipeline", "modules", "report_fingerprint"]),
    }, ["schema", "interview_id", "mode", "hr_score", "parameters", "decision", "risk_flags", "questions",
        "narrative", "explanation", "ethics", "integrity", "provenance"], additional=False),
    "Explanation": _o({"interview_id": _STR, "audience": {"enum": ["recruiter", "candidate"]}, "note": _STR,
                       "decision": _STR, "borderline": _BOOL, "contributions": _a(_ANY_OBJ), "composition": _a(_ANY_OBJ),
                       "what_would_change": {}, "data_used": _a(_STR), "never_used": _a(_STR),
                       "how_to_contest": _STR, "human_oversight": _STR, "checks_passed": _BOOL},
                      ["interview_id", "audience", "note", "checks_passed"]),
    "Handoff": _o({"schema": {"const": HANDOFF_SCHEMA_ID}, "interview_id": _STR, "consumer": _STR,
                   "summary": _ANY_OBJ, "hr_report": _ANY_OBJ}, ["schema", "interview_id", "summary", "hr_report"]),
    "TextRequest": _o({"text": {"type": "string", "minLength": 1, "maxLength": CONFIG["limits"]["max_text_chars"], "pattern": r"\w"},
                       "question": {"type": "string", "maxLength": 1000}}, ["text"]),
    "CleanResult": _o({"delivery_view": _o({"text": _STR, "ops": _ANY_OBJ, "inaudible": {"type": "integer"}},
                                           ["text", "ops", "inaudible"]),
                       "content_view": _o({"text": _STR, "ops": _ANY_OBJ, "inaudible": {"type": "integer"}},
                                          ["text", "ops", "inaudible"])}, ["delivery_view", "content_view"]),
    "RedactResult": _o({"text": _STR, "changed": _BOOL, "categories": _a(_STR), "rules": _a(_STR)},
                       ["text", "changed", "categories", "rules"]),
    "WeightProfile": _o({"name": _STR, "description": _STR, "fingerprint": _STR, "lineage": _a(_STR),
                         "weights": _ANY_OBJ, "category_weights": _ANY_OBJ, "followup_weight": {"type": "number"},
                         "relevance_subweights": _ANY_OBJ, "consistency_subweights": _ANY_OBJ, "bands": _a(_a({})),
                         "decision": _ANY_OBJ, "shrinkage": _ANY_OBJ, "guardrails": _ANY_OBJ, "selected_for": _a(_ANY_OBJ)},
                        ["name", "fingerprint", "weights", "decision"], additional=True),
    "WeightProfileList": _o({"default_profile": _STR, "selection_rules": _a(_ANY_OBJ),
                             "profiles": _a(_o({"name": _STR, "description": _STR, "fingerprint": _STR, "weights": _ANY_OBJ},
                                               ["name", "fingerprint", "weights"]))}, ["default_profile", "profiles"]),
    "Health": _o({"status": {"enum": ["ok"]}, "version": _STR, "uptime_s": {"type": "number"},
                  "store": _STR, "interviews": {"type": "integer"}}, ["status", "version"]),
    "Version": _o({"api_version": _STR, "report_schema": _STR, "python": _STR, "modules": _ANY_OBJ,
                   "config_fingerprint": _STR}, ["api_version", "report_schema", "modules"]),
    "ErasureReceipt": _o({"candidate_pseudonym": _STR, "erased_on": _STR,
                          "deleted": _o({"interviews": {"type": "integer"}, "reports": {"type": "integer"}},
                                        ["interviews", "reports"]),
                          "kept": _a(_STR)}, ["candidate_pseudonym", "deleted", "kept"]),
}


def _is_type(x, t):
    if t == "object":
        return isinstance(x, dict)
    if t == "array":
        return isinstance(x, list)
    if t == "string":
        return isinstance(x, str)
    if t == "boolean":
        return isinstance(x, bool)
    if t == "integer":
        return isinstance(x, int) and not isinstance(x, bool)
    if t == "number":
        return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x
    if t == "null":
        return x is None
    return False


def _tname(x):
    return {dict: "object", list: "array", str: "string", bool: "boolean", type(None): "null"}.get(
        type(x), "integer" if isinstance(x, int) else "number" if isinstance(x, float) else type(x).__name__)


def validate(inst, schema, path="$", out=None):
    """Errors of `inst` against `schema` (the JSON Schema subset used in SCHEMAS); [] = valid.
    Every error names the JSON path, so a 422 tells the client exactly which field is wrong."""
    out = [] if out is None else out
    if "$ref" in schema:
        return validate(inst, SCHEMAS[schema["$ref"].rsplit("/", 1)[1]], path, out)
    if "anyOf" in schema:
        if not any(not validate(inst, s, path) for s in schema["anyOf"]):
            out.append(f"{path}: does not match any allowed form")
        return out
    t = schema.get("type")
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(_is_type(inst, x) for x in ts):
            out.append(f"{path}: expected {' or '.join(ts)}, got {_tname(inst)}")
            return out
    if "const" in schema and inst != schema["const"]:
        out.append(f"{path}: must be {schema['const']!r}")
    if "enum" in schema and inst not in schema["enum"]:
        out.append(f"{path}: {inst!r} is not one of {schema['enum']}")
    if isinstance(inst, str):
        if len(inst) < schema.get("minLength", 0):
            out.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(inst) > schema["maxLength"]:
            out.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], inst):
            out.append(f"{path}: does not match {schema['pattern']}")
        if schema.get("format") == "date":
            try:
                date.fromisoformat(inst)
            except ValueError:
                out.append(f"{path}: not an ISO date (YYYY-MM-DD)")
    if _is_type(inst, "number"):
        if "minimum" in schema and inst < schema["minimum"]:
            out.append(f"{path}: below the minimum {schema['minimum']}")
        if "maximum" in schema and inst > schema["maximum"]:
            out.append(f"{path}: above the maximum {schema['maximum']}")
    if isinstance(inst, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            if k not in inst:
                out.append(f"{path}: missing required property '{k}'")
        extra = schema.get("additionalProperties", True)
        for k, v in inst.items():
            if k in props:
                validate(v, props[k], f"{path}.{k}", out)
            elif extra is False:
                out.append(f"{path}: property '{k}' is not allowed")
            elif isinstance(extra, dict):
                validate(v, extra, f"{path}.{k}", out)
    if isinstance(inst, list):
        if len(inst) < schema.get("minItems", 0):
            out.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            out.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, v in enumerate(inst):
                validate(v, schema["items"], f"{path}[{i}]", out)
    return out


# ---------------------------------------------------------------------------
# 2) Error catalogue: every error the API returns, why, and what the integrator does
# ---------------------------------------------------------------------------
ERRORS = {   # code: (HTTP status, when it happens, what to do, retry?, runbook entry)
    "INVALID_JSON": (400, "The body is not valid UTF-8 JSON, or not a JSON object.", "Send one JSON object; check the encoding.", False, "T06"),
    "UNAUTHORIZED": (401, "X-API-Key is missing or does not match the server key.",
                     "Send the key in X-API-Key; the server reads it from ZECPATH_API_KEY at start-up.", False, "T03"),
    "CONSENT_REQUIRED": (403, "The consent gate refused: no consent record, another notice version, adult not confirmed, "
                              "consent withdrawn or older than 180 days.",
                         "Read error.details[0].reason; run the consent dialogue again or offer a recruiter-led interview.", False, "T04"),
    "ROUTE_NOT_FOUND": (404, "No endpoint has this path.", "Check the path and the /v1 prefix against the specification.", False, "T06"),
    "INTERVIEW_NOT_FOUND": (404, "No interview has this id (never created, or erased).",
                            "Use the interview_id returned by POST /v1/interviews; a memory store forgets on restart.", False, "T15"),
    "CONSENT_NOT_FOUND": (404, "No consent record has this id.", "Use the consent_id returned by POST /v1/consents.", False, "T04"),
    "CANDIDATE_NOT_FOUND": (404, "Nothing is stored for this candidate_ref.", "Nothing to erase; check the reference.", False, "T06"),
    "PROFILE_NOT_FOUND": (404, "No weight profile has this name.", "GET /v1/weight-profiles lists the names.", False, "T06"),
    "METHOD_NOT_ALLOWED": (405, "The path exists but not with this method.", "Use a method from the Allow header.", False, "T06"),
    "QUESTION_MISMATCH": (409, "The answer is for a question that is not the one awaiting an answer.",
                          "GET the interview, answer `question.question_id`; never skip or reorder questions.", False, "T05"),
    "ANSWER_CONFLICT": (409, "This question was already answered with a different text.",
                        "Answers are final; resend the same text to replay the stored result.", False, "T05"),
    "INTERVIEW_COMPLETE": (409, "The interview has no open question (ready to score or scored).",
                           "POST /v1/interviews/{id}/score, then read the report.", False, "T05"),
    "INTERVIEW_INCOMPLETE": (409, "Scoring was asked before the last question was answered.",
                             "Answer the open question first (the status says awaiting_answer).", False, "T05"),
    "NOT_SCORED": (409, "The report or explanation was asked before scoring.", "POST /v1/interviews/{id}/score first.", False, "T05"),
    "PAYLOAD_TOO_LARGE": (413, "The body is larger than 256 KiB.", "Send one answer per request; batch at most 40 turns.", False, "T06"),
    "UNSUPPORTED_MEDIA_TYPE": (415, "A body was sent without Content-Type: application/json.", "Set the Content-Type header.", False, "T06"),
    "VALIDATION_FAILED": (422, "The body or query does not match the schema (error.details lists every field).",
                          "Fix the listed fields; a profile accepts only the four job-related facts.", False, "T06"),
    "TIMINGS_REQUIRED": (422, "The interview was created with audio_features=word_timings and the answer has no words.",
                         "Send the ASR word timings, or create the interview with audio_features=text_only.", False, "T07"),
    "INVALID_TIMINGS": (422, "Word timings are not in time order or a word ends before it starts.",
                        "Send ASR words in order with start <= end (seconds from the end of the question).", False, "T07"),
    "EMPTY_ANSWER": (422, "Nothing scoreable is left after removing noise tags, fillers and pauses (e.g. '[inaudible]', 'Um, uh.').",
                     "Keep the question open and ask the candidate to repeat; if they decline, send what they said.", False, "T18"),
    "INVALID_TRANSCRIPT": (422, "A recorded transcript is inconsistent: duplicate ids, or a follow-up without an earlier primary.",
                           "Give each turn a unique question_id and every follow-up the id of an earlier primary turn.", False, "T06"),
    "PIPELINE_ERROR": (500, "A scoring stage raised an exception (error.details names the stage).",
                       "Retry once; if it repeats, send the request_id and the stage (runbook T17).", True, "T17"),
    "INTERNAL_ERROR": (500, "An unexpected error outside the scoring stages.", "Retry once; report the request_id.", True, "T17"),
    "RESPONSE_CONTRACT_VIOLATION": (500, "A response did not match its schema (only in contract-check mode).",
                                    "A defect in the API itself: report the request_id; the release gate catches it.", False, "T17"),
}


class ApiError(Exception):
    def __init__(self, code, message=None, details=None, headers=None):
        super().__init__(message or ERRORS[code][1])
        self.code, self.status = code, ERRORS[code][0]
        self.message, self.details, self.headers = message or ERRORS[code][1], details or [], headers or {}


# ---------------------------------------------------------------------------
# 3) Stores: plain JSON documents, so an interview survives a restart
# ---------------------------------------------------------------------------
class MemoryStore:
    """Documents by (kind, id), stored as JSON text so every request round-trips the state
    exactly as a file or database store would (nothing works only because it stayed in memory)."""
    name = "memory"

    def __init__(self):
        self._docs, self._lock = {}, threading.Lock()

    def get(self, kind, key):
        with self._lock:
            s = self._docs.get((kind, key))
        return None if s is None else json.loads(s)

    def put(self, kind, key, doc):
        s = json.dumps(doc, sort_keys=True)
        with self._lock:
            self._docs[(kind, key)] = s

    def delete(self, kind, key):
        with self._lock:
            return self._docs.pop((kind, key), None) is not None

    def keys(self, kind):
        with self._lock:
            return sorted(k for t, k in self._docs if t == kind)


class FileStore(MemoryStore):
    """One JSON file per document under <dir>/<kind>/<id>.json, written atomically (temp file +
    rename). One process per directory: use a database store to run several workers."""
    name = "file"

    def __init__(self, directory):
        super().__init__()
        self.dir = os.path.abspath(directory)
        os.makedirs(self.dir, exist_ok=True)

    def _path(self, kind, key):
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", key):
            raise ValueError(f"unsafe key {key!r}")
        return os.path.join(self.dir, kind, key + ".json")

    def get(self, kind, key):
        try:
            with open(self._path(kind, key), encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError:
            return None

    def put(self, kind, key, doc):
        path = self._path(kind, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, sort_keys=True)
        os.replace(tmp, path)

    def delete(self, kind, key):
        try:
            os.remove(self._path(kind, key))
            return True
        except FileNotFoundError:
            return False

    def keys(self, kind):
        d = os.path.join(self.dir, kind)
        return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []


# ---------------------------------------------------------------------------
# 4) Report assembly: one decision, cited flags, a verified narrative, integrity checks
# ---------------------------------------------------------------------------
INTEGRITY_CHECKS = {
    "I1": "the narrative names the same recommendation as the decision",
    "I2": "the narrative passes the Day 39 verifier (numbers grounded, lines cited, no banned terms)",
    "I3": "every risk flag carries evidence",
    "I4": "parameter points plus the prior add up to the score before the gate and the floor",
    "I5": "no personal disclosure in the report (Day 43 leak scan)",
    "I6": "the explanation passes its Day 43 faithfulness checks",
    "I7": "the Day 42 anomaly guard finds nothing",
    "I8": "the score lies inside its 90% range and matches its band",
}


def _cite_flags(d39, d37, persona):
    """Day 42 adds role-fit and availability flags after Day 39 has run, with no evidence.
    Each gets the fact it rests on, so the narrative line has a citation."""
    claims = (d37.get("consistency_detail") or {}).get("claims", [])
    fixed = 0
    for r in d39["risk_flags"]:
        if r.get("evidence"):
            continue
        if r["category"] == "availability":
            c = next((c for c in claims if c["slot"] == "notice_period_days"), None)
            r["evidence"] = [{"source": "D37", "ref": "consistency", "text": c["evidence"] if c else r["statement"]}]
        elif r["category"] == "role_fit":
            yrs = (persona.get("profile") or {}).get("experience_years")
            r["evidence"] = [{"source": "D37", "ref": "profile",
                              "text": f"resume experience {yrs} years; role band {persona['role'].get('band')}"}]
        else:
            r["evidence"] = [{"source": "D37", "ref": "flags", "text": r["statement"]}]
        fixed += 1
    return fixed


def _rerender_narrative(m39, d39):
    """Day 39 writes the narrative before Day 42 / 43 take the final decision; re-render it from
    the final summary with the Day 39 generator and verifier, then refresh the fingerprint."""
    before = d39["narrative"]["sections"]["headline"]
    nar = m39.NarrativeGenerator().generate(d39)
    d39["overall"]["headline"] = nar["sections"]["headline"]
    d39["narrative"] = {"text": nar["text"], "sections": nar["sections"]}
    d39["narrative"]["verification"] = m39.NarrativeVerifier().verify(d39["narrative"], d39)
    fp = copy.deepcopy(d39)
    fp["generator"].pop("generated", None)
    fp["governance"]["fingerprint"] = ""
    d39["governance"]["fingerprint"] = fingerprint(fp)
    return before != nar["sections"]["headline"]


def _narrative_recommendation(text):
    m = re.search(r"Recommendation: (.+?)\.(?:\n|$)", text)
    return m.group(1) if m else None


def assemble_report(pf, session, persona, run):
    """The public InterviewReport from one Day 43 pipeline run (the run is modified in place:
    flags cited, narrative re-rendered; the hand-off payload is taken from it)."""
    d37, d39, eth = run["d37"], run["d39"], run["ethics"]
    cited = _cite_flags(d39, d37, persona)
    changed = _rerender_narrative(pf.m39, d39)
    anomalies = [{"id": i, "check": pf.d42.AnomalyGuard.CHECKS[i], "detail": d}
                 for i, d in pf.d42.AnomalyGuard().scan(run, seniority=pf.d42.seniority_gap(persona))]
    rec = d39["overall"]["recommendation"]
    exp = eth.get("explanation") or {}
    comp = d37["score_composition"]
    pre_gate = (d37.get("content_gate") or {}).get("uncapped_score", d37["hr_score"])
    pts = round(sum(b["points"] or 0 for b in d37["breakdown"]) + comp["prior_points"], 2)
    lo, hi = d37["score_range_90"]
    checks = [
        ("I1", _narrative_recommendation(d39["narrative"]["text"]) == rec, f"narrative: {_narrative_recommendation(d39['narrative']['text'])}; decision: {rec}"),
        ("I2", d39["narrative"]["verification"]["passed"], "; ".join(d39["narrative"]["verification"]["issues"])[:200]),
        ("I3", all(r.get("evidence") for r in d39["risk_flags"]), f"{cited} Day 42 flag(s) given evidence"),
        ("I4", abs(pts - pre_gate) <= 0.15, f"points + prior {pts} vs {pre_gate}"),
        ("I5", eth["leak_scan"]["clean"], ", ".join(eth["leak_scan"]["categories"])),
        ("I6", bool((exp.get("checks") or {}).get("passed")),
         ", ".join(k for k, v in ((exp.get("checks") or {}).get("items") or {}).items() if not v)),
        ("I7", not anomalies, ", ".join(a["id"] for a in anomalies)),
        ("I8", lo - 0.05 <= d37["hr_score"] <= hi + 0.05 and pf.registry.get(d37["weight_profile"]["name"]).band(d37["hr_score"]) == d37["band"],
         f"{d37['hr_score']} in {lo}-{hi}, {d37['band']}"),
    ]
    integrity = {"passed": all(ok for _, ok, _ in checks),
                 "checks": [{"id": i, "check": INTEGRITY_CHECKS[i], "passed": bool(ok), "detail": det or ""} for i, ok, det in checks],
                 "anomalies": anomalies}
    sources = {"relevance": "Day 37 relevance scorer", "communication": "Day 35 communication model",
               "confidence": "Day 36 confidence model", "consistency": "Day 37 consistency analyser"}
    by_id = {t["id"]: t for t in run["turns"]}
    mode_reasons = list(session.get("mode_reasons", []))
    if eth["mode"] == "content_only" and not mode_reasons:
        mode_reasons = ["delivery analysis not consented"]
    rep = {
        "schema": REPORT_SCHEMA_ID, "interview_id": session["id"], "candidate_pseudonym": session["candidate_pseudonym"],
        "role": session["role"], "interview_date": session["interview_date"], "source": session["source"],
        "mode": eth["mode"], "mode_reasons": mode_reasons if eth["mode"] == "content_only" else [],
        "hr_score": {"value": d37["hr_score"], "band": d37["band"], "range_90": d37["score_range_90"], "margin_90": d37["margin_90"],
                     "weight_profile": {"name": d37["weight_profile"]["name"], "fingerprint": d37["weight_profile"]["fingerprint"],
                                        "selected_by": d37["weight_profile"].get("selected_by", "")},
                     "content_gate": d37.get("content_gate") or {}, "delivery_floor": d37.get("delivery_floor")},
        "parameters": [{"parameter": b["parameter"], "label": b["label"], "score": b["score"], "weight": round(b["effective_weight"], 4),
                        "points": b["points"], "source": sources[b["parameter"]]} for b in d37["breakdown"]],
        "decision": {"recommendation": rec, "score_decision": d37["recommendation"]["decision"],
                     "borderline": bool(d39["overall"].get("borderline")), "human_review_required": True,
                     "reasons": list(d39["overall"]["reasons"]), "decision_lines": eth.get("decision_lines", {}),
                     "policy": d39["overall"].get("policy", "Day 39"),
                     "note": "Decision support only: a person makes and communicates every hiring decision."},
        "risk_flags": [{k: r.get(k) for k in ("category", "severity", "statement", "evidence", "action")} for r in d39["risk_flags"]],
        "inconsistencies": d39["inconsistencies"], "strengths": d39["strengths"], "development_areas": d39["weaknesses"],
        "follow_up_questions": d39["follow_up_questions"],
        "questions": [{"id": q["id"], "kind": by_id[q["id"]]["kind"], "category": q["question_type"], "question": q["question"],
                       "answer_redacted": by_id[q["id"]]["answer_clean"], "relevance": q["relevance"],
                       "communication": q["communication"], "confidence": q["confidence"],
                       "answer_score": q["answer_score"], "influence": q["influence"]} for q in d37["questions"]],
        "narrative": {"text": d39["narrative"]["text"], "verification": d39["narrative"]["verification"], "regenerated": changed},
        "explanation": {"recruiter_note": exp.get("recruiter_note", ""), "candidate_note": exp.get("candidate_note", ""),
                        "checks_passed": bool((exp.get("checks") or {}).get("passed"))},
        "ethics": {k: eth[k] for k in ("consent", "redactions", "leak_scan", "profile_keys_dropped", "adjustment_signal")},
        "conversation": run["conversation"],
        "integrity": integrity,
        "provenance": {"api_version": VERSION, "pipeline": f"Day 43 EthicalHRInterviewAI {pf.d43.VERSION} on Day 42 {pf.d42.VERSION}",
                       "modules": {k: v["sha256"] for k, v in pf.inventory().items() if k != "day44"},
                       "report_fingerprint": ""},
    }
    if not integrity["passed"]:
        rep["decision"]["reasons"].append("integrity check failed (" + ", ".join(c["id"] for c in integrity["checks"] if not c["passed"])
                                          + "): read the report with care")
    rep["provenance"]["report_fingerprint"] = fingerprint({k: v for k, v in rep.items() if k not in ("interview_id", "provenance")})
    return rep


# ---------------------------------------------------------------------------
# 5) The service: one method per endpoint, transport-free
# ---------------------------------------------------------------------------
def _today():
    return date.today().isoformat()


def _random_id(prefix):
    return prefix + secrets.token_hex(6)


class HRInterviewService:
    """Business logic of the API. A method takes path parameters, query and body (already
    validated against its schema) and returns a JSON-ready dict, or raises ApiError.

    Thread model: the Day 34-43 pipeline keeps per-instance caches and patches module-level
    hot paths, so every call into it holds one lock. Throughput scales with processes."""

    def __init__(self, platform, store=None, id_factory=None, clock=None):
        self.pf = platform
        self.store = store or MemoryStore()
        self.new_id = id_factory or _random_id
        self.today = clock or _today
        self.lock = threading.RLock()
        self.pipe = platform.pipeline()
        self.base_cleaner = platform.d42.TranscriptCleaner()
        self.started = time.monotonic()

    # -- helpers ---------------------------------------------------------------------------
    def _session(self, interview_id):
        s = self.store.get("interviews", interview_id) if re.fullmatch(r"int_[0-9a-f]{12}", interview_id or "") else None
        if s is None:
            raise ApiError("INTERVIEW_NOT_FOUND", f"interview {interview_id!r} not found")
        return s

    def _ledger(self):
        led = self.pf.d43.ConsentLedger()
        led.events = self.store.get("ledger", "main") or []
        if not led.verify():
            raise ApiError("INTERNAL_ERROR", "consent ledger hash chain does not verify")
        return led

    def _consent_ref(self, consent_id):
        c = self.store.get("consents", consent_id) if re.fullmatch(r"cns_[0-9a-f]{12}", consent_id or "") else None
        if c is None:
            raise ApiError("CONSENT_NOT_FOUND", f"consent {consent_id!r} not found")
        return c

    def _gate(self, candidate_ref, on):
        state = self._ledger().state(candidate_ref)
        return state, self.pf.d43.ConsentGate().evaluate(state, on)

    def _require_consent(self, session):
        state, gate = self._gate(session["candidate_ref"], session["interview_date"])
        if not gate["ai_interview"]:
            raise ApiError("CONSENT_REQUIRED", f"consent gate: {gate['reason']}", [{"reason": gate["reason"], "mode": gate["mode"]}])
        return state, gate

    def _audit(self, event, subject, **meta):
        log = self.store.get("audit", "main") or []
        log.append({"seq": len(log) + 1, "on": self.today(), "event": event, "subject": subject, **meta})
        self.store.put("audit", "main", log)

    @staticmethod
    def _mode(gate, jurisdiction, text_only, adjustment, delivery_allowed):
        reasons = []
        if not gate.get("delivery_analysis"):
            reasons.append("delivery analysis not consented (consent question Q2)")
        if not delivery_allowed:
            reasons.append(f"jurisdiction {jurisdiction}: delivery analysis is off")
        if adjustment:
            reasons.append("the candidate asked for an adjustment")
        if text_only:
            reasons.append("audio_features=text_only: no word timings")
        return ("content_only" if reasons else "full"), reasons

    @staticmethod
    def _question(state, turn):
        thread = state.thread_of(turn)
        return {"question_id": turn.question_id, "text": turn.text, "kind": turn.kind, "category": turn.category,
                "phase": turn.phase, "level": turn.level, "template_id": turn.template_id,
                "parent_id": None if turn.kind == "primary" else thread.primary_question_id, "min_words": turn.min_words}

    def _progress(self, state):
        return {"answered": sum(1 for t in state.turns if t.response_text is not None), "follow_ups": state.follow_up_total,
                "phase": None if state.completed else state.phase, "level": state.level,
                "follow_up_budget": self.pf.m34.CONFIG["budget"]["max_follow_ups_per_interview"]}

    @staticmethod
    def _links(iid):
        b = f"{API_PREFIX}/interviews/{iid}"
        return {"self": b, "answers": b + "/answers", "score": b + "/score", "report": b + "/report",
                "explanation": b + "/explanation", "handoff": b + "/handoff"}

    @staticmethod
    def _check_words(words, where="$.words"):
        prev = 0.0
        for i, w in enumerate(words):
            if w["end"] < w["start"]:
                raise ApiError("INVALID_TIMINGS", f"{where}[{i}] ends before it starts", [{"index": i}])
            if w["start"] < prev - 1e-9:
                raise ApiError("INVALID_TIMINGS", f"{where}[{i}] starts before the previous word", [{"index": i}])
            prev = w["start"]

    def _capture(self, raw, question, words, text_only):
        """One answer as the pipeline stores it: the delivery view (personal details removed) for
        Day 35 / 36, the content view for Day 34 / 37, the word timings and what was removed."""
        cl = self.pipe.cleaner
        d = cl.delivery(raw)
        hits = cl.audit.get(self.pf.d43._text_key(raw), []) if hasattr(cl, "audit") else []
        c = cl.content(d.text, question)
        if text_only or not words:
            timings, words = "none", []
        elif hits:                                       # timings of the original speech would carry the disclosure
            timings, words = "dropped", []
        else:
            timings = "kept"
        return {"raw": raw, "text": d.text, "clean": c.text, "ops": dict(c.ops), "words": words, "timings": timings,
                "removed": len(hits), "categories": sorted({h["category"] for h in hits})}

    # -- system ------------------------------------------------------------------------------
    def health(self, p, q, body):
        return {"status": "ok", "version": VERSION, "uptime_s": round(time.monotonic() - self.started, 1),
                "store": self.store.name, "interviews": len(self.store.keys("interviews"))}

    def version(self, p, q, body):
        return {"api_version": VERSION, "report_schema": REPORT_SCHEMA_ID, "python": sys.version.split()[0],
                "modules": self.pf.inventory(), "config_fingerprint": fingerprint(CONFIG)}

    def openapi(self, p, q, body):
        return build_openapi(self.pf)

    # -- consent -----------------------------------------------------------------------------
    def notice(self, p, q, body):
        j = q.get("jurisdiction") or CONFIG["interview"]["default_jurisdiction"]
        d43 = self.pf.d43
        script = d43.notice_script(j)
        return {"notice_version": d43.NOTICE_VERSION, "jurisdiction": j, "script": script,
                "reading_ease": round(d43.reading_ease(script), 1), "optional_questions": dict(d43.OPTIONAL_QUESTIONS),
                "purposes": [{k: x[k] for k in ("id", "asked_as", "required", "label", "if_refused")} for x in d43.CONSENT_PURPOSES],
                "delivery_analysis": d43.JURISDICTIONS[j]["delivery_analysis"]}

    def _consent_view(self, consent_id, ref, on, led=None):
        led = led or self._ledger()
        st = led.state(ref)
        gate = self.pf.d43.ConsentGate().evaluate(st, on)
        return {"consent_id": consent_id, "candidate_pseudonym": st["candidate"], "notice_version": st["notice_version"],
                "given_on": st["given_on"], "purposes": st["purposes"], "withdrawn": st["withdrawn"], "gate": gate,
                "ledger": {"events": len(led.events), "verified": led.verify()}}

    def create_consent(self, p, q, body):
        with self.lock:
            led = self._ledger()
            dlg = self.pf.d43.ConsentDialogue(led, body.get("jurisdiction"))
            dlg.run(body["candidate_ref"], body["replies"], body["given_on"], adult=body["adult_confirmed"],
                    language=body.get("language", "en"), channel=body.get("channel", "voice"),
                    form=body.get("self_identification_form"))
            self.store.put("ledger", "main", led.events)
            cid = self.new_id("cns_")
            self.store.put("consents", cid, {"candidate_ref": body["candidate_ref"], "given_on": body["given_on"],
                                             "jurisdiction": body.get("jurisdiction") or CONFIG["interview"]["default_jurisdiction"]})
            return self._consent_view(cid, body["candidate_ref"], body["given_on"], led)

    def get_consent(self, p, q, body):
        c = self._consent_ref(p["consent_id"])
        return self._consent_view(p["consent_id"], c["candidate_ref"], q.get("on") or c["given_on"])

    def withdraw_consent(self, p, q, body):
        with self.lock:
            c = self._consent_ref(p["consent_id"])
            led = self._ledger()
            self.pf.d43.ConsentDialogue(led).withdraw(c["candidate_ref"], body["on"], body.get("purposes"))
            self.store.put("ledger", "main", led.events)
            self._audit("consent_withdrawn", self.pf.d43.pseudonym(c["candidate_ref"]), purposes=body.get("purposes") or "all")
            return self._consent_view(p["consent_id"], c["candidate_ref"], body["on"], led)

    # -- live interview ------------------------------------------------------------------------
    def _new_session(self, body, source):
        c = self._consent_ref(body["consent_id"])
        if c["candidate_ref"] != body["candidate_ref"]:
            raise ApiError("CONSENT_REQUIRED", "the consent record belongs to another candidate",
                           [{"reason": "consent_id and candidate_ref do not match", "mode": "human_interview"}])
        j = body.get("jurisdiction") or c["jurisdiction"]
        _, gate = self._gate(body["candidate_ref"], body["interview_date"])
        if not gate["ai_interview"]:
            raise ApiError("CONSENT_REQUIRED", f"consent gate: {gate['reason']}", [{"reason": gate["reason"], "mode": gate["mode"]}])
        text_only = body.get("audio_features", "word_timings") == "text_only"
        mode, reasons = self._mode(gate, j, text_only, body.get("adjustment_requested", False),
                                   self.pf.d43.JURISDICTIONS[j]["delivery_allowed"])
        return {"id": self.new_id("int_"), "source": source, "created": self.today(), "candidate_ref": body["candidate_ref"],
                "candidate_pseudonym": self.pf.d43.pseudonym(body["candidate_ref"]), "consent_id": body["consent_id"],
                "role": body["role"], "profile": body.get("profile") or {}, "jurisdiction": j,
                "interview_date": body["interview_date"], "text_only": text_only,
                "adjustment": bool(body.get("adjustment_requested")), "mode": mode, "mode_reasons": reasons,
                "status": "awaiting_answer", "state": None, "answers": {}, "report": None, "handoff": None}

    def create_interview(self, p, q, body):
        with self.lock:
            s = self._new_session(body, "live")
            m34, role = self.pf.m34, body["role"]
            fw = m34.AdaptiveQuestioningFramework(engine=self.pipe.fu_cls())
            state = fw.new_state(s["id"], s["id"], role["level"], "technical" if role["type"] == "technical" else "non_technical")
            turn = fw.start(state)
            s["state"] = state.to_dict()
            self.store.put("interviews", s["id"], s)
            self._audit("interview_created", s["candidate_pseudonym"], interview=s["id"])
            return self._state_view(s, state, turn)

    def _state_view(self, s, state=None, turn=None):
        m34 = self.pf.m34
        state = state or (m34.ConversationState.from_dict(s["state"]) if s["state"] else None)
        if state is not None:
            turn = turn if turn is not None else state.current_turn()
            q = self._question(state, turn) if turn is not None and s["status"] == "awaiting_answer" else None
            prog = self._progress(state)
            turns = [{"question_id": t.question_id, "kind": t.kind, "category": t.category, "question": t.text,
                      "answer_redacted": (s["answers"].get(t.question_id) or {}).get("clean")} for t in state.turns]
        else:                                             # a scored batch transcript has no Day 34 state
            q, turns = None, [{"question_id": k, "kind": a["kind"], "category": a["category"], "question": a["question"],
                               "answer_redacted": a["clean"]} for k, a in s["answers"].items()]
            prog = {"answered": len(turns), "follow_ups": sum(1 for t in turns if t["kind"] != "primary"), "phase": None, "level": 1}
        return {"interview_id": s["id"], "status": s["status"], "source": s["source"], "candidate_pseudonym": s["candidate_pseudonym"],
                "role": s["role"], "interview_date": s["interview_date"], "mode": s["mode"], "mode_reasons": s["mode_reasons"],
                "question": q, "progress": prog, "turns": turns, "links": self._links(s["id"])}

    def get_interview(self, p, q, body):
        return self._state_view(self._session(p["interview_id"]))

    def submit_answer(self, p, q, body):
        with self.lock:
            s = self._session(p["interview_id"])
            qid, m34 = body["question_id"], self.pf.m34
            prev = s["answers"].get(qid)
            if prev is not None:                          # idempotent replay of a stored answer
                if prev["raw_sha"] != fingerprint(body["text"]):
                    raise ApiError("ANSWER_CONFLICT", f"{qid} was already answered with another text")
                return dict(prev["result"], accepted=dict(prev["result"]["accepted"], replayed=True))
            if s["status"] != "awaiting_answer":
                raise ApiError("INTERVIEW_COMPLETE", f"interview is {s['status']}: no question is open")
            state = m34.ConversationState.from_dict(s["state"])
            if qid != state.current_question_id:
                raise ApiError("QUESTION_MISMATCH", f"{qid} is not the open question; answer {state.current_question_id}",
                               [{"expected": state.current_question_id}])
            self._require_consent(s)
            words, warnings = body.get("words") or [], []
            if s["text_only"] and words:
                warnings.append("word timings ignored: the interview was created with audio_features=text_only")
            elif not s["text_only"]:
                if not words:
                    raise ApiError("TIMINGS_REQUIRED")
                self._check_words(words)
            turn = state.current_turn()
            a = self._capture(body["text"], turn.text, words, s["text_only"])
            if not re.search(r"\w", a["clean"]):         # Day 39 cannot summarise an answer without words
                raise ApiError("EMPTY_ANSWER", f"{qid}: nothing scoreable is left after cleaning; ask the candidate to repeat",
                               [{"question_id": qid, "content_view": a["clean"]}])
            if a["timings"] == "dropped":
                warnings.append("a personal detail was removed from this answer, so its word timings were discarded")
            fw = m34.AdaptiveQuestioningFramework(engine=self.pipe.fu_cls())
            decision, nxt = fw.submit(state, a["text"])
            s["state"] = state.to_dict()
            s["status"] = "awaiting_answer" if nxt is not None else "ready_to_score"
            action = "complete" if nxt is None else "follow_up" if nxt.kind != "primary" else "next_topic"
            result = {"interview_id": s["id"],
                      "accepted": {"question_id": qid, "personal_details_removed": a["removed"], "timings": a["timings"], "replayed": False},
                      "next_action": action, "next_question": self._question(state, nxt) if nxt is not None else None,
                      "status": s["status"], "progress": self._progress(state), "warnings": warnings}
            a.update(raw_sha=fingerprint(body["text"]), result=result, d34={"quality": (turn.assessment or {}).get("quality"),
                                                                             "reason": decision.reason, "action": decision.action})
            s["answers"][qid] = a
            self.store.put("interviews", s["id"], s)
            return result

    # -- scoring -------------------------------------------------------------------------------
    def _turns_from_state(self, s):
        state = self.pf.m34.ConversationState.from_dict(s["state"])
        turns, primary_of = [], {}
        for t in state.turns:
            if t.kind == "primary":
                primary_of[t.thread_id] = t.question_id
            a, w = s["answers"][t.question_id], s["answers"][t.question_id]["words"]
            turns.append({"id": t.question_id, "kind": t.kind, "category": t.category, "phase": t.phase, "level": t.level,
                          "template": t.template_id, "question": t.text, "answer": a["text"], "answer_clean": a["clean"],
                          "cleanup_ops": a["ops"], "answer_key": t.question_id, "words": w,
                          "latency_sec": round(w[0]["start"], 2) if w else None,
                          "duration_sec": round(w[-1]["end"] - w[0]["start"], 2) if len(w) > 1 else None,
                          "parent_id": None if t.kind == "primary" else primary_of[t.thread_id],
                          "d34_quality": a["d34"]["quality"], "d34_reason": a["d34"]["reason"], "d34_next": a["d34"]["action"]})
        conv = {"turns": len(state.turns), "follow_ups": state.follow_up_total, "final_level": state.level,
                "ability": round(state.ability, 3),
                "follow_up_types": {k: sum(1 for t in state.turns if t.kind == k) for k in FOLLOW_UP_KINDS}}
        return turns, conv

    def _score_session(self, s, turns, conv):
        consent, _ = self._require_consent(s)
        for a in s["answers"].values():                  # a restarted process rebuilds the redaction audit
            if a.get("raw") is not None:
                self.pipe.cleaner.delivery(a["raw"])
        persona = {"session": s["id"], "variant": "", "role": s["role"], "profile": s["profile"], "consent": consent,
                   "interview_date": s["interview_date"], "jurisdiction": s["jurisdiction"], "adjustment": s["adjustment"],
                   "_text_only": s["text_only"], "primary": {k: a.get("raw") or a["text"] for k, a in s["answers"].items()},
                   "follow_up": {}, "default": "", "_recorded": (turns, conv)}
        try:
            run = self.pipe.run(persona)
        except self.pf.d43.ConsentRequired as e:
            raise ApiError("CONSENT_REQUIRED", str(e), [{"reason": str(e), "mode": "human_interview"}])
        except Exception as e:
            stage = next((f.name for f in reversed(traceback.extract_tb(e.__traceback__))
                          if f.name in ("upstream", "hr_score", "hr_candidate", "summarize", "ethics_record", "converse")), "pipeline")
            raise ApiError("PIPELINE_ERROR", f"scoring failed in stage '{stage}': {type(e).__name__}",
                           [{"stage": stage, "exception": type(e).__name__}])
        if run["d37"].get("hr_score") is None:            # Day 37: nothing assessable (e.g. every answer empty or inaudible)
            raise ApiError("PIPELINE_ERROR", "no scoreable answers: offer a recruiter-led interview",
                           [{"stage": "hr_score", "exception": "NotAssessable"}])
        rep = assemble_report(self.pf, s, persona, run)
        s["report"] = rep
        s["handoff"] = {"schema": HANDOFF_SCHEMA_ID, "interview_id": s["id"], "consumer": "Day 41 HRInterviewAdapter (round hr_interview)",
                        "summary": run["d39"], "hr_report": run["d37"]}
        s["explanation"] = run["ethics"].get("explanation")
        s["status"] = "scored"
        for a in s["answers"].values():                  # data minimisation: the raw transcript is not kept after scoring
            a["raw"] = None
        self.store.put("interviews", s["id"], s)
        self._audit("interview_scored", s["candidate_pseudonym"], interview=s["id"], report=rep["provenance"]["report_fingerprint"])
        return rep

    def score_interview(self, p, q, body):
        with self.lock:
            s = self._session(p["interview_id"])
            if s["status"] == "scored":
                return s["report"]                         # idempotent
            if s["status"] != "ready_to_score":
                raise ApiError("INTERVIEW_INCOMPLETE", "the interview still has an open question")
            turns, conv = self._turns_from_state(s)
            return self._score_session(s, turns, conv)

    def _scored(self, interview_id):
        s = self._session(interview_id)
        if s["status"] != "scored":
            raise ApiError("NOT_SCORED", f"interview is {s['status']}")
        return s

    def get_report(self, p, q, body):
        return self._scored(p["interview_id"])["report"]

    def get_explanation(self, p, q, body):
        s = self._scored(p["interview_id"])
        e, aud = s["explanation"] or {}, q.get("audience", "recruiter")
        out = {"interview_id": s["id"], "audience": aud, "checks_passed": bool((e.get("checks") or {}).get("passed"))}
        if aud == "candidate":                            # no score, no weights: plain language and the candidate's rights
            out.update(note=e["candidate_note"], data_used=e["data_used"], never_used=e["never_used"],
                       how_to_contest=e["how_to_contest"], human_oversight=e["human_oversight"])
        else:
            out.update(note=e["recruiter_note"], decision=e["decision"], borderline=e["borderline"],
                       contributions=e["contributions"], composition=e["composition"], what_would_change=e["what_would_change"],
                       human_oversight=e["human_oversight"])
        return out

    def get_handoff(self, p, q, body):
        return self._scored(p["interview_id"])["handoff"]

    def score_transcript(self, p, q, body):
        """A recorded interview (not conducted by this API) through the same scoring path."""
        with self.lock:
            s = self._new_session(body, "batch")
            seen, primaries = set(), set()
            for i, t in enumerate(body["turns"]):
                if t["question_id"] in seen:
                    raise ApiError("INVALID_TRANSCRIPT", f"$.turns[{i}]: duplicate question_id {t['question_id']}")
                seen.add(t["question_id"])
                if t["kind"] == "primary":
                    primaries.add(t["question_id"])
                elif t.get("parent_id") not in primaries:
                    raise ApiError("INVALID_TRANSCRIPT", f"$.turns[{i}]: a follow-up needs the id of an earlier primary turn")
                if not s["text_only"]:
                    if not t.get("words"):
                        raise ApiError("TIMINGS_REQUIRED", f"$.turns[{i}] has no word timings")
                    self._check_words(t["words"], f"$.turns[{i}].words")
            turns = []
            for i, t in enumerate(body["turns"]):
                a = self._capture(t["text"], t["question"], t.get("words") or [], s["text_only"])
                if not re.search(r"\w", a["clean"]):
                    raise ApiError("EMPTY_ANSWER", f"$.turns[{i}]: nothing scoreable is left after cleaning",
                                   [{"question_id": t["question_id"], "content_view": a["clean"]}])
                a.update(kind=t["kind"], category=t["category"], question=t["question"])
                s["answers"][t["question_id"]] = a
                w = a["words"]
                turns.append({"id": t["question_id"], "kind": t["kind"], "category": t["category"], "phase": None, "level": None,
                              "template": None, "question": t["question"], "answer": a["text"], "answer_clean": a["clean"],
                              "cleanup_ops": a["ops"], "answer_key": t["question_id"], "words": w,
                              "latency_sec": round(w[0]["start"], 2) if w else None,
                              "duration_sec": round(w[-1]["end"] - w[0]["start"], 2) if len(w) > 1 else None,
                              "parent_id": t.get("parent_id") if t["kind"] != "primary" else None,
                              "d34_quality": None, "d34_reason": None, "d34_next": None})
            conv = {"turns": len(turns), "follow_ups": sum(1 for t in turns if t["kind"] != "primary"), "final_level": None,
                    "ability": None, "follow_up_types": {k: sum(1 for t in turns if t["kind"] == k) for k in FOLLOW_UP_KINDS}}
            s["status"] = "ready_to_score"
            return self._score_session(s, turns, conv)

    # -- utilities -------------------------------------------------------------------------------
    def clean_transcript(self, p, q, body):
        with self.lock:
            d = self.base_cleaner.delivery(body["text"])
            c = self.base_cleaner.content(body["text"], body.get("question"))
            return {"delivery_view": {"text": d.text, "ops": dict(d.ops), "inaudible": d.inaudible},
                    "content_view": {"text": c.text, "ops": dict(c.ops), "inaudible": c.inaudible}}

    def redact(self, p, q, body):
        with self.lock:
            r = self.pf.d43.BiasSignalRedactor().redact(body["text"])
            return {"text": r.text, "changed": r.text != body["text"], "categories": r.categories,
                    "rules": sorted({h["rule"] for h in r.hits})}

    def _profile_dict(self, name):
        prof = self.pf.registry.get(name)
        d = prof.to_dict()
        d["selected_for"] = [r["when"] for r in self.pf.registry.rules if r["profile"] == name]
        return d

    def list_profiles(self, p, q, body):
        reg = self.pf.registry
        return {"default_profile": reg.default_name, "selection_rules": reg.rules,
                "profiles": [{"name": n, "description": reg.get(n).description, "fingerprint": reg.get(n).fingerprint(),
                              "weights": reg.get(n).weights} for n in reg.names()]}

    def get_profile(self, p, q, body):
        if p["name"] not in self.pf.registry.names():
            raise ApiError("PROFILE_NOT_FOUND", f"no weight profile {p['name']!r}")
        return self._profile_dict(p["name"])

    def erase_candidate(self, p, q, body):
        """Erasure request (DPDP s.12, GDPR Art. 17): interviews, transcripts and reports go; the
        consent ledger stays as proof (retention schedule: consent_record) and is pseudonymous."""
        with self.lock:
            ref = p["candidate_ref"]
            if not re.fullmatch(_ID_RE, ref):
                raise ApiError("VALIDATION_FAILED", "candidate_ref has invalid characters", [f"$.candidate_ref: does not match {_ID_RE}"])
            gone = [k for k in self.store.keys("interviews") if (self.store.get("interviews", k) or {}).get("candidate_ref") == ref]
            consents = [k for k in self.store.keys("consents") if (self.store.get("consents", k) or {}).get("candidate_ref") == ref]
            if not gone and not consents:
                raise ApiError("CANDIDATE_NOT_FOUND", "nothing is stored for this candidate_ref")
            reports = 0
            for k in gone:
                reports += (self.store.get("interviews", k) or {}).get("report") is not None
                self.store.delete("interviews", k)
            for k in consents:                            # the index maps an id to the raw reference: it goes too
                self.store.delete("consents", k)
            pseud = self.pf.d43.pseudonym(ref)
            self._audit("candidate_erased", pseud, interviews=len(gone), consent_ids=len(consents))
            return {"candidate_pseudonym": pseud, "erased_on": self.today(),
                    "deleted": {"interviews": len(gone), "reports": reports},
                    "kept": ["consent ledger events (pseudonymous proof of consent, retained 1095 days)",
                             "audit log entry (pseudonymous, no content)"]}


# ---------------------------------------------------------------------------
# 6) API specification: the route table (single source for routing, validation and OpenAPI)
# ---------------------------------------------------------------------------
class Route:
    __slots__ = ("auth", "description", "errors", "method", "op", "params", "path", "query", "request", "response",
                 "rx", "status", "summary", "tag")

    def __init__(self, method, path, op, tag, summary, response, status=200, request=None, query=None, errors=(),
                 description=""):
        self.method, self.path, self.op, self.tag, self.summary = method, path, op, tag, summary
        self.response, self.status, self.request, self.query = response, status, request, query or {}
        self.errors, self.description, self.auth = list(errors), description, op not in PUBLIC_ROUTES
        self.params = re.findall(r"{(\w+)}", path)
        self.rx = re.compile("^" + re.sub(r"{(\w+)}", r"(?P<\1>[^/]+)", path) + "$")


_IV = ("INTERVIEW_NOT_FOUND",)
ROUTES = [
    Route("GET", "/v1/health", "health", "System", "Liveness and store status (no key needed)", "Health"),
    Route("GET", "/v1/version", "version", "System", "API, report schema and fingerprints of every module", "Version"),
    Route("GET", "/v1/openapi.json", "openapi", "System", "This specification (no key needed)", None,
          description="The OpenAPI 3.1 document generated from the route table."),
    Route("GET", "/v1/consent/notice", "notice", "Consent", "Spoken consent notice and the consent questions", "Notice",
          query={"jurisdiction": {"enum": ["IN", "EU", "US"]}},
          description="Play the script before anything is recorded; ask Q1 (required) then Q2-Q5 separately."),
    Route("POST", "/v1/consents", "create_consent", "Consent", "Record the consent dialogue", "ConsentRecord", 201,
          "ConsentRequest", errors=("VALIDATION_FAILED",),
          description="Replies are classified (yes / no / unclear, one re-ask) and written to the hash-chained ledger. "
                      "The response carries the gate: which stages may run and in which mode."),
    Route("GET", "/v1/consents/{consent_id}", "get_consent", "Consent", "Current consent state and gate", "ConsentRecord",
          query={"on": _DATE}, errors=("CONSENT_NOT_FOUND",)),
    Route("POST", "/v1/consents/{consent_id}/withdraw", "withdraw_consent", "Consent", "Withdraw consent (all or some purposes)",
          "ConsentRecord", request="WithdrawRequest", errors=("CONSENT_NOT_FOUND", "VALIDATION_FAILED"),
          description="The gate closes at once: open interviews can no longer be answered or scored."),
    Route("POST", "/v1/interviews", "create_interview", "Interview", "Start an interview; returns the first question",
          "InterviewState", 201, "InterviewCreate", errors=("CONSENT_NOT_FOUND", "CONSENT_REQUIRED", "VALIDATION_FAILED"),
          description="The Day 34 adaptive framework opens the introduction question. The mode (full or content-only) "
                      "follows consent, jurisdiction, adjustment and audio_features."),
    Route("GET", "/v1/interviews/{interview_id}", "get_interview", "Interview", "Status, open question and transcript so far",
          "InterviewState", errors=_IV),
    Route("POST", "/v1/interviews/{interview_id}/answers", "submit_answer", "Interview", "Answer the open question; returns the next one",
          "AnswerResult", request="AnswerSubmit",
          errors=_IV + ("QUESTION_MISMATCH", "ANSWER_CONFLICT", "INTERVIEW_COMPLETE", "CONSENT_REQUIRED", "TIMINGS_REQUIRED",
                        "INVALID_TIMINGS", "EMPTY_ANSWER", "VALIDATION_FAILED"),
          description="Idempotent per question_id: resending the same text replays the stored result. Personal details are "
                      "removed before any scorer reads the answer; Day 34 decides a follow-up from the content view."),
    Route("POST", "/v1/interviews/{interview_id}/score", "score_interview", "Scoring", "Score a completed interview",
          "InterviewReport", errors=_IV + ("INTERVIEW_INCOMPLETE", "CONSENT_REQUIRED", "PIPELINE_ERROR"),
          description="Runs Days 35-39 through the Day 42 / 43 layers, re-renders the narrative from the final decision and "
                      "runs the integrity checks. Idempotent: a second call returns the stored report."),
    Route("GET", "/v1/interviews/{interview_id}/report", "get_report", "Scoring", "The stored report", "InterviewReport",
          errors=_IV + ("NOT_SCORED",)),
    Route("GET", "/v1/interviews/{interview_id}/explanation", "get_explanation", "Scoring",
          "Explainability note for the recruiter or the candidate", "Explanation",
          query={"audience": {"enum": ["recruiter", "candidate"]}}, errors=_IV + ("NOT_SCORED",),
          description="audience=candidate returns plain language without scores, with the data used and the right to contest."),
    Route("GET", "/v1/interviews/{interview_id}/handoff", "get_handoff", "Integration",
          "Payload for the Day 41 unified scoring engine (round hr_interview)", "Handoff", errors=_IV + ("NOT_SCORED",)),
    Route("POST", "/v1/score", "score_transcript", "Scoring", "Score a recorded interview in one call", "InterviewReport", 201,
          "BatchScoreRequest",
          errors=("CONSENT_NOT_FOUND", "CONSENT_REQUIRED", "INVALID_TRANSCRIPT", "TIMINGS_REQUIRED", "INVALID_TIMINGS",
                  "EMPTY_ANSWER", "VALIDATION_FAILED", "PIPELINE_ERROR"),
          description="For transcripts captured outside this API. No follow-up logic runs; the report is stored and can be "
                      "read like a live one."),
    Route("POST", "/v1/transcripts/clean", "clean_transcript", "Utilities", "Day 42 cleaner: delivery and content views",
          "CleanResult", request="TextRequest", errors=("VALIDATION_FAILED",)),
    Route("POST", "/v1/redact", "redact", "Utilities", "Day 43 redactor: remove personal disclosures", "RedactResult",
          request="TextRequest", errors=("VALIDATION_FAILED",)),
    Route("GET", "/v1/weight-profiles", "list_profiles", "Configuration", "Weight profiles and selection rules", "WeightProfileList"),
    Route("GET", "/v1/weight-profiles/{name}", "get_profile", "Configuration", "One resolved weight profile", "WeightProfile",
          errors=("PROFILE_NOT_FOUND",)),
    Route("DELETE", "/v1/candidates/{candidate_ref}", "erase_candidate", "Privacy",
          "Erase a candidate's interviews and reports", "ErasureReceipt", errors=("CANDIDATE_NOT_FOUND", "VALIDATION_FAILED"),
          description="The consent ledger (pseudonymous) is kept as proof of consent; everything else about the candidate goes."),
]
COMMON_ERRORS = ("UNAUTHORIZED", "INVALID_JSON", "PAYLOAD_TOO_LARGE", "UNSUPPORTED_MEDIA_TYPE", "INTERNAL_ERROR")


class Response:
    __slots__ = ("body", "headers", "status")

    def __init__(self, status, body, headers=None):
        self.status, self.body, self.headers = status, body, headers or {}


class Router:
    """Transport-free dispatch: (method, path, query, raw body, headers) -> Response. The HTTP server
    and the in-process tests use the same object, so what is tested is what is served."""

    def __init__(self, service, api_key=None, check_responses=False, routes=None):
        self.service, self.api_key, self.check = service, api_key, check_responses
        self.routes = routes or ROUTES
        self.counter = 0

    def _error(self, rid, code, message=None, details=None, headers=None):
        st, _, _, _, hint = ERRORS[code]
        return Response(st, {"error": {"code": code, "message": message or ERRORS[code][1], "status": st, "request_id": rid,
                                       "details": details or [], "hint": hint}}, dict(headers or {}, **{"X-Request-ID": rid}))

    def dispatch(self, method, path, raw=None, headers=None, query=None):
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.counter += 1
        rid = headers.get("x-request-id") or f"req_{self.counter:06d}_{secrets.token_hex(3)}"
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", rid):
            rid = f"req_{self.counter:06d}"
        if query is None and "?" in path:
            path, qs = path.split("?", 1)
            query = {k: v[-1] for k, v in urllib.parse.parse_qs(qs).items()}
        query = query or {}
        hits = [(r, m) for r in self.routes for m in [r.rx.match(path)] if m]
        if not hits:
            return self._error(rid, "ROUTE_NOT_FOUND", f"no endpoint {path}")
        route, m = next(((r, m) for r, m in hits if r.method == method), (None, None))
        if route is None:
            allow = ", ".join(sorted({r.method for r, _ in hits}))
            return self._error(rid, "METHOD_NOT_ALLOWED", f"{method} not allowed on {path}", headers={"Allow": allow})
        if route.auth and self.api_key is not None and not secrets.compare_digest(headers.get("x-api-key", ""), self.api_key):
            return self._error(rid, "UNAUTHORIZED")
        body = None
        if raw:
            if len(raw) > CONFIG["server"]["max_body_bytes"]:
                return self._error(rid, "PAYLOAD_TOO_LARGE")
            if not headers.get("content-type", "").lower().startswith("application/json"):
                return self._error(rid, "UNSUPPORTED_MEDIA_TYPE")
            try:
                body = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                return self._error(rid, "INVALID_JSON", f"body is not JSON: {e}")
        problems = []
        if route.request:
            problems = validate(body, _ref(route.request), "$") if body is not None else ["$: a JSON body is required"]
        for k, v in query.items():
            if k not in route.query:
                problems.append(f"query: unknown parameter '{k}'")
            else:
                problems += validate(v, route.query[k], f"query.{k}")
        if problems:
            return self._error(rid, "VALIDATION_FAILED", f"{len(problems)} problem(s) in the request", problems[:20])
        params = {k: urllib.parse.unquote(v) for k, v in m.groupdict().items()}
        try:
            out = getattr(self.service, route.op)(params, query, body or {})
        except ApiError as e:
            return self._error(rid, e.code, e.message, e.details, e.headers)
        except Exception as e:                                    # never leak a traceback to the client
            return self._error(rid, "INTERNAL_ERROR", f"{type(e).__name__} (request {rid})")
        if self.check and route.response:
            bad = validate(out, _ref(route.response), "$")
            if bad:
                return self._error(rid, "RESPONSE_CONTRACT_VIOLATION", f"{route.op} response breaks {route.response}", bad[:20])
        hdr = {"X-Request-ID": rid}
        if route.status == 201 and isinstance(out, dict):
            loc = out.get("interview_id") or out.get("consent_id")
            if loc:
                hdr["Location"] = f"{API_PREFIX}/{'interviews' if loc.startswith('int_') else 'consents'}/{loc}"
        return Response(route.status, out, hdr)


# ---------------------------------------------------------------------------
# 7) HTTP transport and the Python client (developer handbook)
# ---------------------------------------------------------------------------
def make_handler(router, log=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"ZecpathHRInterviewAPI/{VERSION}"
        protocol_version = "HTTP/1.1"

        def _serve(self):
            n, cap = int(self.headers.get("Content-Length") or 0), CONFIG["server"]["max_body_bytes"]
            if n > cap:                                   # drain a moderately large body, never buffer it; then 413
                left = n if n <= 16 * cap else 0
                while left > 0:
                    chunk = self.rfile.read(min(65536, left))
                    if not chunk:
                        break
                    left -= len(chunk)
                raw, self.close_connection = b" " * (cap + 1), True
            else:
                raw = self.rfile.read(n) if n else None
            t0 = time.perf_counter()
            res = router.dispatch(self.command, self.path, raw, dict(self.headers.items()))
            data = json.dumps(res.body, ensure_ascii=False).encode("utf-8")
            self.send_response(res.status)
            for k, v in {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(data)),
                         "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", **res.headers}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
            if log:                                       # method, path, status, time: never a body (candidate data)
                log(f"{self.command} {self.path.split('?')[0]} {res.status} {1000 * (time.perf_counter() - t0):.1f}ms "
                    f"{res.headers.get('X-Request-ID', '')}")

        do_GET = do_POST = do_DELETE = do_PUT = do_PATCH = _serve

        def log_message(self, fmt, *args):
            pass

    return Handler


def start_server(router, host=None, port=None, log=None):
    """A ThreadingHTTPServer in a daemon thread; port 0 picks a free port. Returns (server, base_url)."""
    srv = ThreadingHTTPServer((host or CONFIG["server"]["host"], CONFIG["server"]["port"] if port is None else port),
                              make_handler(router, log))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://{srv.server_address[0]}:{srv.server_address[1]}"


class ApiClientError(Exception):
    def __init__(self, status, error):
        super().__init__(f"{status} {error.get('code')}: {error.get('message')}")
        self.status, self.code, self.error = status, error.get("code"), error


class HRInterviewClient:
    """Minimal Python client (standard library). Every method returns the decoded JSON body or
    raises ApiClientError with the API error code. Reads are retried on a dropped connection;
    an answer may be resent safely (answers are idempotent per question_id)."""

    def __init__(self, base_url, api_key=None, timeout=30.0, retries=2):
        self.base, self.key, self.timeout, self.retries = base_url.rstrip("/"), api_key, timeout, retries

    def _call(self, method, path, body=None, query=None):
        url = self.base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        data = None if body is None else json.dumps(body).encode("utf-8")
        hdr = {"Accept": "application/json", **({"Content-Type": "application/json"} if data is not None else {}),
               **({"X-API-Key": self.key} if self.key else {})}
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data, hdr, method=method), timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                payload = json.loads(e.read().decode("utf-8") or "{}")
                raise ApiClientError(e.code, payload.get("error", {})) from None
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if attempt == self.retries or method not in ("GET", "POST"):
                    raise
                time.sleep(0.2 * (attempt + 1))
        raise RuntimeError("unreachable")

    def health(self):
        return self._call("GET", "/v1/health")

    def version(self):
        return self._call("GET", "/v1/version")

    def notice(self, jurisdiction="IN"):
        return self._call("GET", "/v1/consent/notice", query={"jurisdiction": jurisdiction})

    def create_consent(self, **body):
        return self._call("POST", "/v1/consents", body)

    def withdraw_consent(self, consent_id, on, purposes=None):
        return self._call("POST", f"/v1/consents/{consent_id}/withdraw", {"on": on, **({"purposes": purposes} if purposes else {})})

    def create_interview(self, **body):
        return self._call("POST", "/v1/interviews", body)

    def interview(self, interview_id):
        return self._call("GET", f"/v1/interviews/{interview_id}")

    def answer(self, interview_id, question_id, text, words=None):
        return self._call("POST", f"/v1/interviews/{interview_id}/answers",
                          {"question_id": question_id, "text": text, **({"words": words} if words else {})})

    def score(self, interview_id):
        return self._call("POST", f"/v1/interviews/{interview_id}/score")

    def report(self, interview_id):
        return self._call("GET", f"/v1/interviews/{interview_id}/report")

    def explanation(self, interview_id, audience="recruiter"):
        return self._call("GET", f"/v1/interviews/{interview_id}/explanation", query={"audience": audience})

    def handoff(self, interview_id):
        return self._call("GET", f"/v1/interviews/{interview_id}/handoff")

    def score_transcript(self, **body):
        return self._call("POST", "/v1/score", body)

    def clean(self, text, question=None):
        return self._call("POST", "/v1/transcripts/clean", {"text": text, **({"question": question} if question else {})})

    def redact(self, text):
        return self._call("POST", "/v1/redact", {"text": text})

    def profiles(self):
        return self._call("GET", "/v1/weight-profiles")

    def profile(self, name):
        return self._call("GET", f"/v1/weight-profiles/{name}")

    def erase(self, candidate_ref):
        return self._call("DELETE", f"/v1/candidates/{candidate_ref}")


def run_interview(client, interview_id, first_question, answer_for):
    """The integration loop every client implements: answer the open question until there is none,
    then score. answer_for(question) -> (text, words or None)."""
    q = first_question
    while q is not None:
        text, words = answer_for(q)
        q = client.answer(interview_id, q["question_id"], text, words)["next_question"]
    return client.score(interview_id)


# ---------------------------------------------------------------------------
# 8) HR AI architecture document (data, rendered into the spec and the Word report)
# ---------------------------------------------------------------------------
ARCHITECTURE = [   # layer, component, file, responsibility
    ("Transport", "ThreadingHTTPServer + Handler", "Day 44", "HTTP/1.1, JSON only, no-store caching, request id; logs method, path, status and time, never a body"),
    ("API", "Router + ROUTES + SCHEMAS", "Day 44", "path matching, API key, size / media-type / JSON checks, schema validation, error envelope, optional response contract check"),
    ("Service", "HRInterviewService", "Day 44", "one method per endpoint; consent ledger, step-wise interview, scoring, report assembly, erasure; one lock around the pipeline"),
    ("Pipeline adapter", "ServicePipeline", "Day 44", "the Day 43 pipeline fed with recorded turns instead of a scripted persona"),
    ("Ethics layer", "EthicalHRInterviewAI", "Day 43", "consent gate, bias-signal redaction, profile sanitiser, content-only mode, delivery floor, explanations"),
    ("Stability layer", "StableHRInterviewAI", "Day 42", "transcript cleaner (delivery / content views), stable follow-ups, refined scoring, content gate, decision policy, anomaly guard"),
    ("Conversation", "AdaptiveQuestioningFramework", "Day 34", "phase plan, primary question per category, follow-up decision tree, difficulty level 1-3"),
    ("Delivery signals", "CommunicationScorer, BehavioralAnalyzer", "Days 35-36", "communication 0-100 and confidence 0-100 per answer from words and timings"),
    ("Scoring", "HRScoringEngine + WeightRegistry", "Day 37", "four parameters, weight profiles by role, length normalisation, 90% range, decision support"),
    ("Summary", "SummaryGenerator + NarrativeGenerator", "Day 39", "strengths, development areas, risk flags, cultural fit, verified narrative"),
    ("Stores", "MemoryStore / FileStore", "Day 44", "interviews, consent ledger, consent index, audit log as JSON documents"),
    ("Downstream", "HRInterviewAdapter", "Day 41", "reads the hand-off payload into the unified candidate score"),
]
STAGES = [   # stage, module, reads, writes
    ("1 Consent", "Day 43 ConsentDialogue / ConsentGate", "replies to Q1-Q5, date", "ledger events; gate: stages and mode"),
    ("2 Capture", "Day 42 cleaner + Day 43 redactor", "raw ASR text, word timings", "delivery view and content view without personal details"),
    ("3 Conversation", "Day 34 framework (stable engine)", "content view of each answer", "next question: follow-up type or next topic, level"),
    ("4 Delivery", "Day 35 / Day 36 (full mode only)", "delivery view, word timings", "communication and confidence per answer, reliabilities"),
    ("5 HR score", "Day 37 refined engine + Day 42 gate + Day 43 floor", "content view, Day 35 / 36 scores, 4 resume facts", "HR score, band, 90% range, breakdown, decision"),
    ("6 Summary", "Day 39 + Day 42 policy", "Day 35 / 36 / 37 results", "recommendation, risk flags, strengths, narrative"),
    ("7 Ethics record", "Day 43 ExplanationBuilder", "the run", "explanations, redaction counts, leak scan"),
    ("8 Report", "Day 44 assemble_report", "the run", "InterviewReport: one decision, cited flags, verified narrative, integrity I1-I8"),
]
STATUS_FLOW = [("created", "awaiting_answer", "POST /v1/interviews"), ("awaiting_answer", "awaiting_answer", "answer, more questions"),
               ("awaiting_answer", "ready_to_score", "answer to the last question"), ("ready_to_score", "scored", "POST .../score"),
               ("any", "erased", "DELETE /v1/candidates/{ref}")]
DATA_FORMATS = [   # name, schema, produced by, retention category (Day 43 schedule), sensitivity
    ("Consent request / record", "ConsentRequest / ConsentRecord", "client / Day 43 ledger", "consent_record", "low"),
    ("Answer (raw ASR text + word timings)", "AnswerSubmit, WordTiming", "client", "raw_transcript, delivery_features", "high"),
    ("Interview state (Day 34 ConversationState)", "InterviewState", "Day 34", "redacted_transcript", "medium"),
    ("Recorded transcript", "BatchScoreRequest, RecordedTurn", "client", "raw_transcript", "high"),
    ("Interview report", "InterviewReport", "Day 44 from Days 35-43", "scores_explanations, recruiter_report", "medium"),
    ("Explanation", "Explanation", "Day 43", "scores_explanations", "medium"),
    ("Hand-off to unified scoring", "Handoff (Day 37 report + Day 39 summary)", "Day 44", "scores_explanations", "medium"),
    ("Weight profile", "WeightProfile", "Day 37 registry", "configuration (versioned)", "none"),
    ("Error", "Error", "Day 44 router", "not stored", "none"),
]


def architecture(pf):
    return {"layers": [dict(zip(("layer", "component", "file", "responsibility"), r)) for r in ARCHITECTURE],
            "stages": [dict(zip(("stage", "module", "reads", "writes"), r)) for r in STAGES],
            "interview_status": [dict(zip(("from", "to", "on"), r)) for r in STATUS_FLOW],
            "data_formats": [dict(zip(("name", "schema", "produced_by", "retention", "sensitivity"), r)) for r in DATA_FORMATS],
            "threading": "One lock serialises calls into the pipeline (module-level caches and patched hot paths); "
                         "scale out with processes, each with its own store directory or a shared database store.",
            "security": ["X-API-Key on every route except health and openapi; constant-time comparison",
                         "TLS terminates at the reverse proxy; the server binds 127.0.0.1 by default",
                         "bodies are never logged; responses carry Cache-Control: no-store",
                         "the raw transcript is deleted from the store when the interview is scored",
                         "protected attributes are rejected at the schema (Profile accepts four facts)"],
            "modules": pf.inventory()}


# ---------------------------------------------------------------------------
# 9) Scoring logic as documented, checked against the code (documentation drift)
# ---------------------------------------------------------------------------
def _w(pf, name):
    return pf.registry.get(name).weights


DOCUMENTED_FACTS = [   # id, what the documents say, documented value, where the code keeps it
    ("F01", "Weight profiles", ["default", "fresher", "experienced", "customer_facing", "technical_role"], lambda pf: pf.registry.names()),
    ("F02", "default weights R / Cm / Cf / Cs", [0.35, 0.25, 0.20, 0.20], lambda pf: list(_w(pf, "default").values())),
    ("F03", "fresher weights", [0.35, 0.25, 0.15, 0.25], lambda pf: list(_w(pf, "fresher").values())),
    ("F04", "experienced weights", [0.40, 0.20, 0.20, 0.20], lambda pf: list(_w(pf, "experienced").values())),
    ("F05", "customer_facing weights", [0.30, 0.35, 0.20, 0.15], lambda pf: list(_w(pf, "customer_facing").values())),
    ("F06", "technical_role weights", [0.45, 0.20, 0.15, 0.20], lambda pf: list(_w(pf, "technical_role").values())),
    ("F07", "Weight guardrails min / max / confidence max", [0.10, 0.50, 0.25],
     lambda pf: [pf.registry.get("default").guardrails[k] for k in ("min_weight", "max_weight")]
     + [pf.registry.get("default").guardrails["max_by_parameter"]["confidence"]]),
    ("F08", "Relevance sub-weights topic / elements / specificity / length", [0.30, 0.40, 0.20, 0.10],
     lambda pf: list(pf.registry.get("default").relevance_subweights.values())),
    ("F09", "Consistency sub-weights factual / profile / stability", [0.50, 0.20, 0.30],
     lambda pf: list(pf.registry.get("default").consistency_subweights.values())),
    ("F10", "Follow-ups on one question share this weight", 0.5, lambda pf: pf.registry.get("default").followup_weight),
    ("F11", "Bands", [[80, "Strong"], [65, "Good"], [50, "Borderline"], [0, "Weak"]], lambda pf: pf.registry.get("default").bands),
    ("F12", "Decision lines advance / review / parameter floor / min reliability", [70, 55, 40, 0.60],
     lambda pf: [pf.registry.get("default").decision[k] for k in ("advance_at", "review_at", "parameter_floor", "min_reliability")]),
    ("F13", "Short-interview shrinkage prior / lambda max / target answers", [60.0, 0.40, 5.0],
     lambda pf: [pf.registry.get("default").shrinkage[k] for k in ("prior", "lambda_max", "n_target")]),
    ("F14", "90% margin floor (points)", 2.0, lambda pf: pf.m37.MARGIN_FLOOR),
    ("F15", "Content gate: score <= relevance + gate", 15.0, lambda pf: pf.d42.CONFIG["scoring"]["content_gate"]),
    ("F16", "Delivery floor: score >= content-only score - floor", 3.0, lambda pf: pf.d43.CONFIG["fairness"]["delivery_floor"]),
    ("F17", "Risks that stop an automatic Advance", ["role_fit", "availability", "data_consistency", "integrity"],
     lambda pf: pf.d42.CONFIG["decision"]["blocking_risks"]),
    ("F18", "Notice period that needs a conversation (days)", 60, lambda pf: pf.d42.CONFIG["scoring"]["availability_notice_days"]),
    ("F19", "Seniority routing: years >= max(multiple x band max, band max + margin)", {"multiple": 2.0, "margin_years": 5},
     lambda pf: pf.d42.CONFIG["scoring"]["seniority"]),
    ("F20", "Phase plan", [["introduction", ["self_introduction"]], ["core_hr", ["career_journey", "strengths_weaknesses",
                           "teamwork_culture_fit", "career_goals"]], ["closing", ["availability_commitment"]]],
     lambda pf: [[ph.value, [c.value for c in cats]] for ph, cats in pf.m34.PHASE_PLAN]),
    ("F21", "Follow-up budget per interview / per thread", [8, 2],
     lambda pf: [pf.m34.CONFIG["budget"]["max_follow_ups_per_interview"], pf.m34.CONFIG["budget"]["default_follow_ups_per_thread"]]),
    ("F22", "Level up at ability (1->2, 2->3); dead band", [0.60, 0.75, 0.03],
     lambda pf: [pf.m34.CONFIG["difficulty"]["promote_at"]["1"], pf.m34.CONFIG["difficulty"]["promote_at"]["2"],
                 pf.d42.CONFIG["followup"]["level_deadband"]]),
    ("F23", "Consent notice version / validity (days) / minimum age", ["hr-interview-notice/1.0", 180, 18],
     lambda pf: [pf.d43.NOTICE_VERSION, pf.d43.CONFIG["consent"]["valid_days"], pf.d43.CONFIG["consent"]["min_age"]]),
    ("F24", "Resume facts allowed into scoring", ["experience_years", "notice_period_days", "willing_to_relocate", "graduation_year"],
     lambda pf: list(pf.d43.ALLOWED_PROFILE_FACTS)),
    ("F25", "Retention after the decision: raw transcript / scores / consent proof (days)", [30, 180, 1095],
     lambda pf: [pf.d43.RETENTION_SCHEDULE[k]["max_days"] for k in ("raw_transcript", "scores_explanations", "consent_record")]),
    ("F26", "Delivery analysis allowed IN / EU / US", [True, False, True],
     lambda pf: [pf.d43.JURISDICTIONS[j]["delivery_allowed"] for j in ("IN", "EU", "US")]),
    ("F27", "Profile protected keys rejected by the API (Day 43 registry size)", 13, lambda pf: len(pf.d43.PROTECTED_ATTRIBUTES)),
]
SCORING_FORMULAS = [
    ("Answer weight", "a_i = reliability_ip x (0.5 / follow-ups on the question, if a follow-up; else 1)"),
    ("Parameter", "P_p = sum_c g_c x mean_a(s_ip over answers in category c) / sum_c g_c   (g_c = category weight)"),
    ("Raw score", "raw = sum_p W_eff[p] x P_p   (weights of a parameter that cannot be assessed are redistributed)"),
    ("Short interview", "final = (1 - lam) x raw + lam x 60,  lam = 0.40 x max(0, 1 - n_eff / 5),  n_eff = 1 / sum share_i^2"),
    ("Content gate (Day 42)", "hr = min(final, relevance + 15)"),
    ("Delivery floor (Day 43)", "hr = max(hr, content-only score of the same words - 3)   (full mode only)"),
    ("Range", "margin90 = max(2, 1.645 x sqrt(sd^2 / n_eff + measurement^2 + coverage^2))"),
    ("Decision", "Advance if hr >= 70, no parameter < 40, reliability >= 0.60; Human review if hr >= 55; else Hold"),
    ("Overlay (Day 42)", "thin evidence -> Extend interview; critical / high / blocking risk turns Advance into Human review"),
]


def doc_drift(pf):
    """Every number the Word report and the spec quote, read again from the loaded modules."""
    rows = []
    for fid, what, documented, getter in DOCUMENTED_FACTS:
        try:
            actual = getter(pf)
        except Exception as e:
            actual = f"{type(e).__name__}: {e}"
        ok = json.dumps(documented, sort_keys=True) == json.dumps(actual, sort_keys=True, default=str)
        if not ok and isinstance(documented, (int, float)) and isinstance(actual, (int, float)):
            ok = abs(documented - actual) < 1e-9
        rows.append({"id": fid, "fact": what, "documented": documented, "actual": actual, "ok": ok})
    return {"facts": len(rows), "mismatches": sum(not r["ok"] for r in rows), "rows": rows}


# ---------------------------------------------------------------------------
# 10) Developer handbook: integration guide, troubleshooting runbook, doctor
# ---------------------------------------------------------------------------
INTEGRATION_STEPS = [
    ("1 Configure", "Set ZECPATH_API_KEY (and ZECPATH_DATA_DIR for a file store); start with --serve behind a TLS proxy."),
    ("2 Consent", "GET /v1/consent/notice, play the script, ask Q1-Q5, POST /v1/consents with the replies. "
                  "gate.ai_interview false -> offer a recruiter-led interview; never score."),
    ("3 Start", "POST /v1/interviews with candidate_ref, consent_id, role, the four resume facts and audio_features."),
    ("4 Converse", "Speak question.text; send the ASR text and word timings to .../answers; repeat with next_question until null."),
    ("5 Score", "POST .../score once status is ready_to_score; show the report to the recruiter (decision support only)."),
    ("6 Explain", "GET .../explanation?audience=candidate for the candidate, audience=recruiter for the recruiter."),
    ("7 Hand off", "GET .../handoff and pass it to the Day 41 unified scoring engine as round hr_interview."),
    ("8 Erase", "DELETE /v1/candidates/{ref} on an erasure request; consent withdrawals go to .../withdraw."),
]
ENV_VARS = [("ZECPATH_API_KEY", "required for --serve; clients send it in X-API-Key (a random key is generated and printed if unset)"),
            ("ZECPATH_DATA_DIR", "file store directory; unset = memory store (interviews are lost on restart)"),
            ("ZECPATH_ROOT", "the project folder that holds interview_ai/ and scoring/ (same as --root)")]
EXTENDING = [
    ("New endpoint", "add a service method, a Route (and schemas), call it in contract_tests(); the spec, the route test "
                     "and the error check follow from the table"),
    ("New weight profile", "add it to a Day 37 weight config (extends + weights inside the guardrails); validate with "
                           "hr_interview_scoring_engine.py --validate-config; update DOCUMENTED_FACTS"),
    ("Change a threshold", "change it where DOCUMENTED_FACTS points, then update the documented value: the drift gate "
                           "fails until both agree, and the Day 40 / 42 accuracy suites must be run again"),
    ("New redaction rule", "add it to the Day 43 rules with a development case and a look-alike negative; the holdout stays frozen"),
    ("New store", "implement get / put / delete / keys over JSON documents (MemoryStore is the reference)"),
]
VERSIONING = ["The path carries the major version (/v1); a breaking change opens /v2 and /v1 stays for 6 months.",
              "Adding an optional field or a new endpoint is not breaking; clients must ignore unknown fields.",
              "Every report names the module fingerprints and the weight-profile fingerprint that produced it.",
              "The report schema id (zecpath/hr-interview-report/1.0) changes with any breaking report change."]

TROUBLESHOOTING = [   # id, symptom, cause, check, fix
    ("T01", "Server or doctor stops with 'project folder not found'", "interview_ai/ (Days 34-43) is not next to or above this file",
     "python hr_interview_api.py --doctor (D02)", "pass --root or set ZECPATH_ROOT to the project folder (it holds interview_ai/ and scoring/)"),
    ("T02", "SetupError: Python 3.x found, or a SyntaxError inside Day 35 / 36", "the Day 35 / 36 modules use Python 3.14 syntax",
     "python --version (D01)", "run with Python 3.14 or newer"),
    ("T03", "401 UNAUTHORIZED on every call", "X-API-Key missing, or the server started with another key",
     "the key the server printed at start-up; ZECPATH_API_KEY in both environments", "send X-API-Key; restart the server with the intended key"),
    ("T04", "403 CONSENT_REQUIRED", "no consent, another notice version, adult not confirmed, consent withdrawn or older than 180 days",
     "error.details[0].reason; GET /v1/consents/{id}", "repeat the consent dialogue, or offer the recruiter-led interview"),
    ("T05", "409 QUESTION_MISMATCH / ANSWER_CONFLICT / INTERVIEW_INCOMPLETE", "the client answered a stale question or retried with another text",
     "GET /v1/interviews/{id}: status and question.question_id", "answer only the open question; resend the same text after a timeout"),
    ("T06", "400 / 413 / 415 / 422 on a request", "body not JSON, too large, no Content-Type, or a field outside the schema",
     "error.details lists every field with its JSON path", "fix the fields; a profile takes only the four job-related facts"),
    ("T07", "422 TIMINGS_REQUIRED or INVALID_TIMINGS", "word_timings interview without words, or words out of order",
     "the ASR output for that answer", "send ordered words (start <= end), or create the interview with audio_features=text_only"),
    ("T08", "The report says content_only although delivery analysis was wanted", "Q2 refused, EU jurisdiction, adjustment requested or text_only",
     "report.mode_reasons", "expected behaviour; full mode needs consent, a jurisdiction that allows it and word timings"),
    ("T09", "Recommendation differs from the Day 37 score decision", "Day 42 overlay: a risk flag, thin evidence or a borderline line",
     "decision.reasons and risk_flags", "expected: Advance becomes Human review until a person has the conversation the flag asks for"),
    ("T10", "Score lower than expected for a nervous speaker", "fillers and pauses lower communication and confidence",
     "hr_score.delivery_floor and the 'content is stronger than delivery' note", "the floor limits the loss to 3 points; offer content-only mode"),
    ("T11", "Score capped below the parameter average", "the content gate: delivery cannot lift the score more than 15 above relevance",
     "hr_score.content_gate.applied", "expected; relevance is the evidence the score rests on"),
    ("T12", "An answer looks shortened, or timings were 'dropped'", "a personal disclosure was removed before scoring",
     "accepted.personal_details_removed, report.ethics.redactions", "expected; the disclosure never reaches a scorer or the recruiter"),
    ("T13", "An older Day 39 summary names another recommendation than its report", "Day 39 wrote the narrative before Day 42 re-decided",
     "integrity check I1", "use the API report: the narrative is re-rendered from the final decision"),
    ("T14", "Slow first request or low throughput", "modules load at start-up (about 0.5 s); one lock serialises scoring",
     "GET /v1/health uptime; per-endpoint latency in the spec", "start before traffic; run more processes for more throughput"),
    ("T15", "404 INTERVIEW_NOT_FOUND after a restart", "the memory store keeps nothing across restarts",
     "GET /v1/health: store = memory", "set ZECPATH_DATA_DIR or --data-dir; open interviews then resume after a restart"),
    ("T16", "integrity.passed is false", "one of I1-I8 failed for this report", "integrity.checks[].detail",
     "keep the human review; report the interview_id and the failed check"),
    ("T18", "422 EMPTY_ANSWER", "the ASR returned only noise tags, fillers or silence; Day 39 cannot summarise an answer without words",
     "POST /v1/transcripts/clean: content_view of the answer", "re-ask the same question (it stays open); never send a placeholder text"),
    ("T17", "500 PIPELINE_ERROR or INTERNAL_ERROR", "an exception in a scoring stage or the service", "error.details[0].stage and the request id",
     "retry once; reproduce with POST /v1/score on the stored transcript; fix the stage named"),
]


def doctor(root=None, port=None, data_dir=None):
    """Installation diagnostics: each check -> ok / warn / fail with the runbook entry that fixes it."""
    out = []

    def add(cid, what, status, detail, fix=""):
        out.append({"id": cid, "check": what, "status": status, "detail": detail, "fix": fix})

    add("D01", "Python 3.14 or newer", "ok" if sys.version_info >= (3, 14) else "fail", sys.version.split()[0], "T02")
    try:
        proj = find_project(root)
        add("D02", "project folder found", "ok", proj)
    except SetupError as e:
        add("D02", "project folder found", "fail", str(e), "T01")
        return out
    pf = None
    try:
        t0 = time.perf_counter()
        pf = Platform(proj)
        add("D03", "Days 34-43 modules import", "ok", f"{len(pf.inventory())} modules in {time.perf_counter() - t0:.2f} s")
    except Exception as e:
        add("D03", "Days 34-43 modules import", "fail", f"{type(e).__name__}: {e}", "T01")
        return out
    inv = pf.inventory()
    add("D04", "module fingerprints", "ok", ", ".join(f"{k} {v['sha256'][:8]}" for k, v in inv.items()))
    add("D05", "Day 37 weight configuration valid", "ok" if len(pf.registry.names()) == 5 else "warn",
        f"{len(pf.registry.names())} profiles, {len(pf.registry.warnings)} warnings")
    drift = doc_drift(pf)
    add("D06", "documented values match the code", "ok" if not drift["mismatches"] else "fail",
        f"{drift['facts'] - drift['mismatches']} of {drift['facts']} facts agree", "update DOCUMENTED_FACTS and the documents")
    try:
        t0 = time.perf_counter()
        rep = smoke_interview(pf)
        add("D07", "end-to-end smoke interview (S01)", "ok" if rep["integrity"]["passed"] else "warn",
            f"HR score {rep['hr_score']['value']}, {rep['decision']['recommendation']}, {time.perf_counter() - t0:.2f} s", "T16")
    except Exception as e:
        add("D07", "end-to-end smoke interview (S01)", "fail", f"{type(e).__name__}: {e}", "T17")
    key = os.environ.get(CONFIG["server"]["api_key_env"])
    add("D08", "API key configured", "ok" if key and len(key) >= 16 else "warn",
        "set" if key else f"{CONFIG['server']['api_key_env']} not set: --serve generates a random key", "T03")
    d = data_dir or os.environ.get(CONFIG["server"]["data_dir_env"])
    if d:
        try:
            FileStore(d).put("doctor", "probe", {"ok": True})
            add("D09", "data directory writable", "ok", os.path.abspath(d))
        except OSError as e:
            add("D09", "data directory writable", "fail", str(e), "T15")
    else:
        add("D09", "data directory", "warn", "memory store: interviews are lost on restart", "T15")
    p = CONFIG["server"]["port"] if port is None else port
    with socket.socket() as s:
        free = s.connect_ex((CONFIG["server"]["host"], p)) != 0
    add("D10", f"port {p} free", "ok" if free else "warn", "free" if free else "in use (a server may already run)", "T14")
    return out


# ---------------------------------------------------------------------------
# 11) OpenAPI 3.1 document, generated from ROUTES, SCHEMAS and ERRORS
# ---------------------------------------------------------------------------
def build_openapi(pf, examples=None, extensions=None):
    examples = examples or {}
    paths = {}
    for r in ROUTES:
        op = {"operationId": r.op, "summary": r.summary, "tags": [r.tag]}
        if r.description:
            op["description"] = r.description
        params = [{"name": n, "in": "path", "required": True, "schema": {"type": "string"}} for n in r.params]
        params += [{"name": k, "in": "query", "required": False, "schema": v} for k, v in r.query.items()]
        if params:
            op["parameters"] = params
        ex = examples.get(r.op, {})
        if r.request:
            body = {"schema": _ref(r.request)}
            if "request" in ex:
                body["example"] = ex["request"]
            op["requestBody"] = {"required": True, "content": {"application/json": body}}
        ok = {"schema": _ref(r.response) if r.response else {"type": "object"}}
        if "response" in ex:
            ok["example"] = ex["response"]
        op["responses"] = {str(r.status): {"description": r.summary, "headers": {"X-Request-ID": {"$ref": "#/components/headers/RequestId"}},
                                           "content": {"application/json": ok}}}
        by_status = {}
        for code in list(r.errors) + [c for c in COMMON_ERRORS if r.auth or c != "UNAUTHORIZED"]:
            by_status.setdefault(ERRORS[code][0], []).append(code)
        for st, codes in sorted(by_status.items()):
            op["responses"][str(st)] = {"description": " | ".join(dict.fromkeys(codes)), "content": {"application/json": {"schema": _ref("Error")}}}
        if not r.auth:
            op["security"] = []
        paths.setdefault(r.path, {})[r.method.lower()] = op
    doc = {
        "openapi": "3.1.0",
        "info": {"title": "Zecpath HR Interview AI API", "version": VERSION,
                 "summary": "Consent, adaptive HR interview, explainable scoring and hand-off for the Zecpath AI job portal",
                 "description": "Decision support only: every recommendation is reviewed by a person. Generated from the route "
                                "table of hr_interview_api.py (Day 44); examples are recorded from live calls.",
                 "contact": {"name": "Zecpath AI team"}},
        "servers": [{"url": f"http://{CONFIG['server']['host']}:{CONFIG['server']['port']}", "description": "local development server"}],
        "security": [{"ApiKey": []}],
        "tags": [{"name": t} for t in dict.fromkeys(r.tag for r in ROUTES)],
        "paths": paths,
        "components": {"schemas": SCHEMAS,
                       "securitySchemes": {"ApiKey": {"type": "apiKey", "in": "header", "name": CONFIG["server"]["api_key_header"]}},
                       "headers": {"RequestId": {"description": "Request id (echoes X-Request-ID when the client sends one)",
                                                 "schema": {"type": "string"}}}},
        "x-zecpath-errors": {c: {"status": s, "when": w, "fix": f, "retry": rt, "runbook": h} for c, (s, w, f, rt, h) in ERRORS.items()},
    }
    doc.update(extensions or {})
    return doc


def check_openapi(doc):
    """Structural checks: unique operation ids, every $ref resolves, path parameters declared,
    every example valid against its schema."""
    problems, ops = [], []

    def refs(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "$ref":
                    yield v
                else:
                    yield from refs(v)
        elif isinstance(o, list):
            for v in o:
                yield from refs(v)
    comps = doc["components"]
    for r in set(refs({"paths": doc["paths"], "components": comps})):
        kind, name = r.split("/")[-2:]
        if name not in comps.get(kind, {}):
            problems.append(f"unresolved $ref {r}")
    n_examples = 0
    for path, item in doc["paths"].items():
        for method, op in item.items():
            ops.append(op["operationId"])
            declared = {p["name"] for p in op.get("parameters", []) if p["in"] == "path"}
            if declared != set(re.findall(r"{(\w+)}", path)):
                problems.append(f"{method.upper()} {path}: path parameters not declared")
            for where, content in ([("request", op["requestBody"]["content"]["application/json"])] if "requestBody" in op else []) + \
                    [(f"response {st}", r["content"]["application/json"]) for st, r in op["responses"].items()]:
                if "example" in content:
                    n_examples += 1
                    bad = validate(content["example"], content["schema"])
                    if bad:
                        problems.append(f"{op['operationId']} {where} example: {bad[0]}")
    if len(ops) != len(set(ops)):
        problems.append("duplicate operationId")
    return {"operations": len(ops), "schemas": len(comps["schemas"]), "examples_checked": n_examples, "problems": problems}


# ---------------------------------------------------------------------------
# 12) Verification: contract tests, parity with Day 43, HTTP, restart, hand-off, gates
# ---------------------------------------------------------------------------
def seq_ids(tag="t"):
    n = [0]

    def make(prefix):
        n[0] += 1
        return prefix + hashlib.sha256(f"{tag}|{n[0]}".encode()).hexdigest()[:12]
    return make


class InProcessClient(HRInterviewClient):
    """The Python client over the Router without a socket (same requests, same responses, JSON
    round trip included). Every call is logged for the examples, coverage and latency."""

    def __init__(self, router, api_key=None):
        super().__init__("inproc", api_key)
        self.router, self.log = router, []

    def _call(self, method, path, body=None, query=None):
        raw = None if body is None else json.dumps(body).encode("utf-8")
        hdr = {**({"Content-Type": "application/json"} if raw is not None else {}), **({"X-API-Key": self.key} if self.key else {})}
        t0 = time.perf_counter()
        res = self.router.dispatch(method, path, raw, hdr, {k: str(v) for k, v in query.items()} if query else None)
        ms = 1000 * (time.perf_counter() - t0)
        op = next((r.op for r in self.router.routes if r.method == method and r.rx.match(path)), None)
        out = json.loads(json.dumps(res.body))
        self.log.append({"op": op, "method": method, "path": path, "query": query, "request": body, "status": res.status,
                         "response": out, "ms": ms, "headers": res.headers})
        if res.status >= 400:
            raise ApiClientError(res.status, out["error"])
        return out


class PersonaAnswerer:
    """Plays a Day 40 / Day 42 test persona the way a real client would: the ASR step is simulated
    exactly as Day 42 does it (Day 42 delivery view, Day 36 timings with the same seeds), and the
    client sends text and word timings. The server does everything else."""

    def __init__(self, pf, persona, text_only=False):
        self.pf, self.p, self.text_only = pf, persona, text_only
        self.cleaner = pf.d42.TranscriptCleaner()

    def __call__(self, q):
        d40, m36, p = self.pf.d40, self.pf.m36, self.p
        turn = types.SimpleNamespace(kind=q["kind"], category=q["category"], template_id=q["template_id"], question_id=q["question_id"])
        _, raw = d40.resolve_answer(p, turn)
        spoken = self.cleaner.delivery(raw).text
        dl = p["delivery"]
        rng = d40.random.Random(d40.crc_seed(p["session"], q["question_id"], "delivery"))
        wpm, lat = dl["wpm"] * rng.uniform(0.95, 1.05), dl["latency"] * rng.uniform(0.85, 1.15)
        text, words, _ = m36.synthesize_timings(spoken, wpm, lat, d40.crc_seed(p["session"], q["question_id"]), dl.get("pause_scale", 1.0))
        return text, (None if self.text_only else words)


def consent_body(ref, on="2026-09-25", jurisdiction="IN", **answers):
    return {"candidate_ref": ref, "jurisdiction": jurisdiction, "given_on": on, "adult_confirmed": True, "language": "en",
            "channel": "voice", "replies": {q: [answers.get(q, "yes")] for q in ("Q1", "Q2", "Q3", "Q4", "Q5")}}


def interview_body(pf, persona, ref, consent_id, text_only=False, jurisdiction="IN", on="2026-09-25"):
    prof = {k: v for k, v in (persona.get("profile") or {}).items() if k in pf.d43.ALLOWED_PROFILE_FACTS}
    return {"candidate_ref": ref, "consent_id": consent_id, "role": dict(persona["role"]), "profile": prof,
            "jurisdiction": jurisdiction, "interview_date": on, "audio_features": "text_only" if text_only else "word_timings"}


def interview_persona(client, pf, persona, ref=None, text_only=False, jurisdiction="IN", consent=None):
    ref = ref or f"APP-{persona['session']}"
    c = client.create_consent(**consent_body(ref, jurisdiction=jurisdiction, **(consent or {})))
    iv = client.create_interview(**interview_body(pf, persona, ref, c["consent_id"], text_only, jurisdiction))
    rep = run_interview(client, iv["interview_id"], iv["question"], PersonaAnswerer(pf, persona, text_only))
    return iv, rep


def report_core(rep):
    """What must not change between two runs of the same interview (ids and narrative wording aside)."""
    return {"score": rep["hr_score"]["value"], "band": rep["hr_score"]["band"], "range": rep["hr_score"]["range_90"],
            "recommendation": rep["decision"]["recommendation"], "score_decision": rep["decision"]["score_decision"],
            "mode": rep["mode"], "parameters": [(p["parameter"], p["score"]) for p in rep["parameters"]],
            "answers": [(q["id"], q["answer_score"]) for q in rep["questions"]],
            "risks": sorted(r["category"] for r in rep["risk_flags"]), "redactions": rep["ethics"]["redactions"]["total"]}


def smoke_interview(pf):
    svc = HRInterviewService(pf, id_factory=seq_ids("smoke"))
    client = InProcessClient(Router(svc, check_responses=True))
    return interview_persona(client, pf, pf.system.personas[0])[1]


def _expect(client, code, fn):
    try:
        fn()
    except ApiClientError as e:
        return e.code == code and e.status == ERRORS[code][0]
    return False


def contract_tests(pf):
    """Every route called with valid input (response checked against its schema by the router) and
    every documented error code triggered. Returns results, the call log and examples for the spec."""
    key = "test-key-" + "0" * 16
    svc = HRInterviewService(pf, id_factory=seq_ids("contract"))
    router = Router(svc, api_key=key, check_responses=True)
    c = InProcessClient(router, key)
    P = {p["session"]: p for p in pf.system.personas}
    checks = []

    def check(name, ok, detail=""):
        checks.append({"test": name, "passed": bool(ok), "detail": detail})

    # system, configuration, utilities
    check("health without a key", Router(svc, api_key=key, check_responses=True).dispatch("GET", "/v1/health").status == 200)
    c.health(), c.version(), c._call("GET", "/v1/openapi.json"), c.notice("IN"), c.notice("EU")
    c.profiles(), c.profile("technical_role")
    check("unknown profile", _expect(c, "PROFILE_NOT_FOUND", lambda: c.profile("nope")))
    cl = c.clean("Candidate: Um, so, I, I have ninety days notice [inaudible] <2.1> and I led the audit.")
    check("clean: content view", cl["content_view"]["text"].startswith("I have 90 days notice"), cl["content_view"]["text"])
    rd = c.redact("I am a 45 year old mother of two and I led the audit team.")
    check("redact: disclosure removed", rd["changed"] and "age" in rd["categories"], rd["text"])

    # a live interview with every interview-level error on the way
    s4 = P["S04"]
    cons = c.create_consent(**consent_body("APP-S04"))
    c._call("GET", f"/v1/consents/{cons['consent_id']}")
    iv = c.create_interview(**interview_body(pf, s4, "APP-S04", cons["consent_id"]))
    iid, q = iv["interview_id"], iv["question"]
    ans = PersonaAnswerer(pf, s4)
    check("score before the end", _expect(c, "INTERVIEW_INCOMPLETE", lambda: c.score(iid)))
    check("report before scoring", _expect(c, "NOT_SCORED", lambda: c.report(iid)))
    check("wrong question id", _expect(c, "QUESTION_MISMATCH", lambda: c.answer(iid, "Q07", "text", [{"w": "x", "start": 0, "end": 1}])))
    check("answer without timings", _expect(c, "TIMINGS_REQUIRED", lambda: c.answer(iid, q["question_id"], "My answer.")))
    check("timings out of order", _expect(c, "INVALID_TIMINGS", lambda: c.answer(
        iid, q["question_id"], "My answer.", [{"w": "My", "start": 1.0, "end": 1.2}, {"w": "answer.", "start": 0.5, "end": 0.7}])))
    check("inaudible answer -> repeat, question stays open", _expect(c, "EMPTY_ANSWER", lambda: c.answer(
        iid, q["question_id"], "[inaudible] um", [{"w": "um", "start": 0.6, "end": 0.8}])) and c.interview(iid)["question"] == q)
    text, words = ans(q)
    first = c.answer(iid, q["question_id"], text, words)
    again = c.answer(iid, q["question_id"], text, words)
    check("replay of the same answer", again["accepted"]["replayed"] and again["next_question"] == first["next_question"])
    check("different text for an answered question", _expect(c, "ANSWER_CONFLICT", lambda: c.answer(iid, q["question_id"], text + " More.", words)))
    c.interview(iid)
    rep = run_interview(c, iid, first["next_question"], ans)
    check("answer after the last question", _expect(c, "INTERVIEW_COMPLETE", lambda: c.answer(iid, "Q99", "late answer", words)))
    check("score is idempotent", c.score(iid) == rep)
    c.report(iid), c.explanation(iid, "recruiter"), c.explanation(iid, "candidate"), c.handoff(iid), c.interview(iid)
    cand = c.explanation(iid, "candidate")
    check("candidate note carries no score", str(rep["hr_score"]["value"]) not in cand["note"])

    # a recorded transcript through the batch endpoint equals the live interview
    st = c.interview(iid)
    turns, by_q = [], {r["question_id"]: r for r in (e["request"] for e in c.log if e["op"] == "submit_answer" and e["status"] == 200)}
    for t in st["turns"]:
        parent = None if t["kind"] == "primary" else next(x["question_id"] for x in reversed(st["turns"][:st["turns"].index(t)])
                                                           if x["kind"] == "primary")
        turns.append({"question_id": t["question_id"], "question": t["question"], "category": t["category"], "kind": t["kind"],
                      "parent_id": parent, "text": by_q[t["question_id"]]["text"], "words": by_q[t["question_id"]]["words"]})
    cons_b = c.create_consent(**consent_body("APP-S04-B"))
    batch = c.score_transcript(**{**interview_body(pf, s4, "APP-S04-B", cons_b["consent_id"]), "turns": turns})
    check("batch equals live", report_core(batch) == report_core(rep), f"{batch['hr_score']['value']} vs {rep['hr_score']['value']}")
    check("duplicate turn id", _expect(c, "INVALID_TRANSCRIPT", lambda: c.score_transcript(
        **{**interview_body(pf, s4, "APP-S04-B", cons_b["consent_id"]), "turns": [turns[0], turns[0]]})))
    orphan = dict(turns[1], kind="example", parent_id="Q42")
    check("follow-up without a primary", _expect(c, "INVALID_TRANSCRIPT", lambda: c.score_transcript(
        **{**interview_body(pf, s4, "APP-S04-B", cons_b["consent_id"]), "turns": [orphan]})))

    # consent: refused, withdrawn, unknown
    no = c.create_consent(**consent_body("APP-NO", Q1="no, I would rather speak to a person"))
    check("Q1 refused -> recruiter-led interview", no["gate"]["mode"] == "human_interview")
    check("interview without consent", _expect(c, "CONSENT_REQUIRED", lambda: c.create_interview(**interview_body(pf, s4, "APP-NO", no["consent_id"]))))
    w = c.create_consent(**consent_body("APP-W"))
    ivw = c.create_interview(**interview_body(pf, P["S01"], "APP-W", w["consent_id"]))
    t1, w1 = PersonaAnswerer(pf, P["S01"])(ivw["question"])
    nxt = c.answer(ivw["interview_id"], ivw["question"]["question_id"], t1, w1)["next_question"]
    c.withdraw_consent(w["consent_id"], "2026-09-26")
    check("answer after withdrawal", _expect(c, "CONSENT_REQUIRED", lambda: c.answer(ivw["interview_id"], nxt["question_id"], *PersonaAnswerer(pf, P["S01"])(nxt))))
    check("unknown consent", _expect(c, "CONSENT_NOT_FOUND", lambda: c._call("GET", "/v1/consents/cns_000000000000")))
    check("unknown interview", _expect(c, "INTERVIEW_NOT_FOUND", lambda: c.interview("int_000000000000")))
    eu = c.create_consent(**consent_body("APP-EU", jurisdiction="EU"))
    ive = c.create_interview(**interview_body(pf, s4, "APP-EU", eu["consent_id"], jurisdiction="EU"))
    check("EU -> content-only mode", ive["mode"] == "content_only" and any("EU" in r for r in ive["mode_reasons"]), "; ".join(ive["mode_reasons"]))

    # erasure
    er = c.erase("APP-S04")
    check("erasure deletes the interview", er["deleted"]["interviews"] == 1 and _expect(c, "INTERVIEW_NOT_FOUND", lambda: c.interview(iid)))
    check("erasure of an unknown candidate", _expect(c, "CANDIDATE_NOT_FOUND", lambda: c.erase("APP-NOBODY")))

    # transport-level errors through the router
    def raw(method, path, body=b"", headers=None):
        hdr = {"X-API-Key": key, "Content-Type": "application/json", **(headers or {})}
        res = router.dispatch(method, path, body or None, hdr)
        c.log.append({"op": None, "method": method, "path": path, "query": None, "request": None, "status": res.status,
                      "response": res.body, "ms": 0.0, "headers": res.headers})
        return res
    check("no API key", raw("GET", "/v1/version", headers={"X-API-Key": ""}).body["error"]["code"] == "UNAUTHORIZED")
    check("unknown path", raw("GET", "/v1/nothing").body["error"]["code"] == "ROUTE_NOT_FOUND")
    r405 = raw("DELETE", "/v1/health")
    check("wrong method + Allow header", r405.body["error"]["code"] == "METHOD_NOT_ALLOWED" and r405.headers.get("Allow") == "GET")
    check("body not JSON", raw("POST", "/v1/redact", b"{not json").body["error"]["code"] == "INVALID_JSON")
    check("no Content-Type", raw("POST", "/v1/redact", b'{"text": "x"}', {"Content-Type": ""}).body["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE")
    check("body too large", raw("POST", "/v1/redact", b" " * (CONFIG["server"]["max_body_bytes"] + 1)).body["error"]["code"] == "PAYLOAD_TOO_LARGE")
    bad = interview_body(pf, s4, "APP-X", cons["consent_id"])
    bad["profile"]["gender"] = "female"
    v = raw("POST", "/v1/interviews", json.dumps(bad).encode())
    check("protected attribute in the profile rejected", v.body["error"]["code"] == "VALIDATION_FAILED"
          and any("gender" in d for d in v.body["error"]["details"]), "; ".join(v.body["error"]["details"]))
    check("unknown query parameter", raw("GET", "/v1/consent/notice?lang=de").body["error"]["code"] == "VALIDATION_FAILED")

    # fault injection: the 500s are reachable and say where
    def upstream(*a, **k):
        raise RuntimeError("injected fault")
    svc.pipe.upstream = upstream
    try:
        cf = c.create_consent(**consent_body("APP-F"))
        e500 = None
        try:
            c.score_transcript(**{**interview_body(pf, s4, "APP-F", cf["consent_id"]), "turns": turns})
        except ApiClientError as e:
            e500 = e
        check("pipeline fault names the stage", e500 is not None and e500.code == "PIPELINE_ERROR"
              and e500.error["details"][0]["stage"] == "upstream", e500.error["details"][0]["stage"] if e500 else "")
    finally:
        del svc.pipe.upstream
    good_store = svc.store

    class Broken(MemoryStore):
        def keys(self, kind):
            raise OSError("disk unavailable")
    svc.store = Broken()
    check("store fault -> INTERNAL_ERROR", _expect(c, "INTERNAL_ERROR", c.health))
    svc.store = good_store
    svc.version = lambda p, q, b: {"api_version": VERSION}
    check("contract check catches a bad response", _expect(c, "RESPONSE_CONTRACT_VIOLATION", c.version))
    del svc.version

    ok_ops = {e["op"] for e in c.log if e["op"] and e["status"] < 400}
    seen = {}
    for e in c.log:
        if e["status"] >= 400:
            seen.setdefault(e["response"]["error"]["code"], e["status"])
    examples = {}
    for e in c.log:
        if e["op"] and e["status"] < 400 and e["op"] not in examples and e["op"] != "openapi":
            examples[e["op"]] = {k: v for k, v in (("request", e["request"]), ("response", e["response"])) if v is not None}
    error_examples = {}
    for e in c.log:
        if e["status"] >= 400:
            error_examples.setdefault(e["response"]["error"]["code"], e["response"])
    return {"checks": checks, "routes": len(ROUTES), "routes_ok": len(ok_ops), "routes_missing": sorted({r.op for r in ROUTES} - ok_ops),
            "errors_documented": len(ERRORS), "errors_seen": seen,
            "errors_missing": sorted(set(ERRORS) - set(seen)),
            "errors_wrong_status": sorted(k for k, s in seen.items() if s != ERRORS[k][0]),
            "calls": len(c.log), "examples": examples, "error_examples": error_examples, "samples": _samples(c.log)}


def _samples(log):
    out = {}
    for e in log:
        if e["op"] and e["status"] < 400:
            out.setdefault(e["op"], []).append(e["ms"])
    return out


def latency_table(*sample_sets):
    lat = {}
    for s in sample_sets:
        for op, v in s.items():
            lat.setdefault(op, []).extend(v)
    return {op: {"calls": len(v), "median_ms": round(statistics.median(v), 2),
                 "p95_ms": round(sorted(v)[max(0, -(-95 * len(v) // 100) - 1)], 2), "max_ms": round(max(v), 2)}
            for op, v in sorted(lat.items())}


def parity(pf):
    """The API, driven question by question as a client would drive it, against the Day 43 pipeline
    run directly on the same persona: same questions, same score, same decision."""
    direct = pf.Ethical(pf.up.sut)
    svc = HRInterviewService(pf, id_factory=seq_ids("parity"))
    client = InProcessClient(Router(svc, check_responses=True))
    rows, narrative_before, flags_without_evidence = [], 0, 0
    for P in pf.system.personas:
        d = direct.run(pf.d43.with_consent(P))
        iv, rep = interview_persona(client, pf, P)
        st = client.interview(iv["interview_id"])
        nd = _narrative_recommendation(d["d39"]["narrative"]["text"])
        narrative_before += nd != d["d39"]["overall"]["recommendation"]
        flags_without_evidence += sum(1 for r in d["d39"]["risk_flags"] if not r.get("evidence"))
        rows.append({"session": P["session"], "type": P.get("type"), "redactions": d["ethics"]["redactions"]["total"],
                     "same_questions": [(t["question_id"], t["kind"], t["question"]) for t in st["turns"]]
                     == [(t["id"], t["kind"], t["question"]) for t in d["turns"]],
                     "turns": len(st["turns"]), "day43_score": d["d37"]["hr_score"], "api_score": rep["hr_score"]["value"],
                     "diff": round(rep["hr_score"]["value"] - d["d37"]["hr_score"], 2),
                     "parameter_diff": {b["parameter"]: round(a["score"] - b["score"], 2) for a, b in zip(rep["parameters"], d["d37"]["breakdown"])
                                        if a["score"] != b["score"]},
                     "content_gate_applied": rep["hr_score"]["content_gate"].get("applied", False),
                     "day43_decision": d["d39"]["overall"]["recommendation"], "api_decision": rep["decision"]["recommendation"],
                     "day43_narrative": nd, "api_narrative": _narrative_recommendation(rep["narrative"]["text"]),
                     "integrity": rep["integrity"]["passed"], "failed_checks": [x["id"] for x in rep["integrity"]["checks"] if not x["passed"]],
                     "interview_id": iv["interview_id"]})
    # content-only path: audio_features=text_only against Day 43 with an adjustment (content-only) request
    co = []
    for sid in ("S04", "H02", "S08"):
        P = next(p for p in pf.system.personas if p["session"] == sid)
        d = direct.run(dict(pf.d43.with_consent(P), adjustment=True))
        _, rep = interview_persona(client, pf, P, ref=f"APP-{sid}-T", text_only=True)
        co.append({"session": sid, "day43": d["d37"]["hr_score"], "api": rep["hr_score"]["value"], "mode": rep["mode"],
                   "same": abs(rep["hr_score"]["value"] - d["d37"]["hr_score"]) < 1e-9})
    handoff = []
    for row in rows:
        h = client.handoff(row["interview_id"])
        try:
            rr = pf.d41.ADAPTERS["hr_interview"].parse({"summary": h["summary"], "hr_report": h["hr_report"]}, {}) if pf.d41 else None
            handoff.append({"session": row["session"], "accepted": rr is not None and rr.completed,
                            "decision_carried": rr is not None and rr.native_decision == row["api_decision"],
                            "raw_score": rr.raw_score if rr else None, "source_format": rr.source_format if rr else pf.d41_error})
        except Exception as e:
            handoff.append({"session": row["session"], "accepted": False, "decision_carried": False, "raw_score": None,
                            "source_format": f"{type(e).__name__}: {e}"})
    return {"sessions": rows, "content_only": co, "handoff": handoff, "samples": _samples(client.log),
            "narrative_mismatch_before": narrative_before, "narrative_mismatch_after": sum(r["api_narrative"] != r["api_decision"] for r in rows),
            "flags_without_evidence_before": flags_without_evidence}


def http_e2e(pf, contract_examples=None):
    """The same interviews over a real socket, plus the transport errors as an HTTP client sees them."""
    key = "http-" + secrets.token_hex(16)
    svc = HRInterviewService(pf, id_factory=seq_ids("http"))
    srv, base = start_server(Router(svc, api_key=key), port=0)
    try:
        client = HRInterviewClient(base, key)
        mem = InProcessClient(Router(HRInterviewService(pf, id_factory=seq_ids("http-ref")), check_responses=True))
        same = []
        for sid in ("S04", "H02"):
            P = next(p for p in pf.system.personas if p["session"] == sid)
            t0 = time.perf_counter()
            _, rep = interview_persona(client, pf, P)
            secs = time.perf_counter() - t0
            _, ref = interview_persona(mem, pf, P)
            same.append({"session": sid, "identical": report_core(rep) == report_core(ref), "seconds": round(secs, 3),
                         "schema_valid": not validate(rep, _ref("InterviewReport"))})

        def call(method, path, data=None, headers=None):
            req = urllib.request.Request(base + path, data, {"X-API-Key": key, **(headers or {})}, method=method)
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, dict(r.headers), json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, dict(e.headers), json.loads(e.read() or b"{}")
        st, hd, body = call("GET", "/v1/version", headers={"X-Request-ID": "trace-123"})
        transport = [
            ("request id echoed, no-store", st == 200 and hd.get("X-Request-ID") == "trace-123" and hd.get("Cache-Control") == "no-store"),
            ("401 without key", call("GET", "/v1/version", headers={"X-API-Key": ""})[0] == 401),
            ("404 unknown path", call("GET", "/v1/none")[0] == 404),
            ("405 wrong method", call("PUT", "/v1/health")[0] == 405),
            ("400 invalid JSON", call("POST", "/v1/redact", b"{x", {"Content-Type": "application/json"})[0] == 400),
            ("415 no media type", call("POST", "/v1/redact", b'{"text":"x"}', {"Content-Type": "text/plain"})[0] == 415),
            ("413 body too large", call("POST", "/v1/redact", b" " * (CONFIG["server"]["max_body_bytes"] + 10),
                                        {"Content-Type": "application/json"})[0] == 413),
            ("health without key", call("GET", "/v1/health", headers={"X-API-Key": ""})[0] == 200),
        ]
        return {"base_url": base.rsplit(":", 1)[0] + ":<ephemeral>", "interviews": same,
                "transport": [{"check": n, "passed": bool(ok)} for n, ok in transport]}
    finally:
        srv.shutdown()
        srv.server_close()


def restart_test(pf):
    """Half an interview in one service, the rest in a new service (new pipeline, empty caches) on
    the same file store: the report equals an uninterrupted run. S06 has a disclosure, so the
    redaction audit must be rebuilt after the 'restart'."""
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for sid in ("S06", "H02"):
            P = next(p for p in pf.system.personas if p["session"] == sid)
            a = InProcessClient(Router(HRInterviewService(pf, FileStore(tmp), id_factory=seq_ids(f"r-{sid}")), check_responses=True))
            c = a.create_consent(**consent_body(f"APP-{sid}"))
            iv = a.create_interview(**interview_body(pf, P, f"APP-{sid}", c["consent_id"]))
            ans, q = PersonaAnswerer(pf, P), iv["question"]
            for _ in range(3):
                t, w = ans(q)
                q = a.answer(iv["interview_id"], q["question_id"], t, w)["next_question"]
            b = InProcessClient(Router(HRInterviewService(pf, FileStore(tmp)), check_responses=True))   # the 'restarted' process
            resumed = b.interview(iv["interview_id"])["question"]
            rep = run_interview(b, iv["interview_id"], resumed, ans)
            ref = interview_persona(InProcessClient(Router(HRInterviewService(pf), check_responses=True)), pf, P)[1]
            with open(os.path.join(tmp, "interviews", iv["interview_id"] + ".json"), encoding="utf-8") as fh:
                raw_left = any(x.get("raw") for x in json.load(fh)["answers"].values())
            out.append({"session": sid, "resumed_at": resumed["question_id"], "identical": report_core(rep) == report_core(ref),
                        "redactions": rep["ethics"]["redactions"]["total"], "raw_transcript_left_after_scoring": raw_left})
    return out


def robustness(pf):
    """An answer with nothing scoreable ('[inaudible]'): the Day 43 pipeline crashes in Day 39; the API
    asks for a repeat and the interview ends with the same report as one without the bad take."""
    out = []
    for txt in ("[inaudible]", "Um, uh.", "[noise] [crosstalk]"):
        P = copy.deepcopy(pf.system.personas[0])
        P["primary"]["career_journey"] = txt
        try:
            pf.Ethical(pf.up.sut).run(pf.d43.with_consent(P))
            before = "scored"
        except Exception as e:
            before = f"{type(e).__name__} in Day 39"
        P0 = pf.system.personas[0]
        c = InProcessClient(Router(HRInterviewService(pf, id_factory=seq_ids("rob")), check_responses=True))
        cons = c.create_consent(**consent_body("APP-ROB"))
        iv = c.create_interview(**interview_body(pf, P0, "APP-ROB", cons["consent_id"]))
        q, ans, rejected = iv["question"], PersonaAnswerer(pf, P0), 0
        while q:
            text, words = ans(q)
            if q["category"] == "career_journey" and q["kind"] == "primary" and not rejected:
                try:
                    c.answer(iv["interview_id"], q["question_id"], txt, [{"w": "x", "start": 0.5, "end": 0.7}])
                except ApiClientError as e:
                    rejected = e.code == "EMPTY_ANSWER"
            q = c.answer(iv["interview_id"], q["question_id"], text, words)["next_question"]
        rep = c.score(iv["interview_id"])
        ref = interview_persona(InProcessClient(Router(HRInterviewService(pf), check_responses=True)), pf, P0)[1]
        out.append({"answer": txt, "day43": before, "api_rejected_and_reasked": bool(rejected),
                    "same_report_after_repeat": report_core(rep) == report_core(ref)})
    return out


def benchmark(pf, repeats=3):
    """Per-endpoint latency that machine noise cannot fail: every persona interview (consent, start,
    answers, score, report, explanations, hand-off) runs `repeats` times in fresh services with the
    garbage collector paused; each call keeps its fastest run (timeit practice), then the median and
    p95 are taken across calls."""
    runs = []
    for _ in range(repeats):
        c = InProcessClient(Router(HRInterviewService(pf, id_factory=seq_ids("bench"))))
        was = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            for P in pf.system.personas:
                iv, _ = interview_persona(c, pf, P)
                iid = iv["interview_id"]
                c.report(iid), c.explanation(iid, "recruiter"), c.explanation(iid, "candidate"), c.handoff(iid), c.interview(iid)
        finally:
            if was:
                gc.enable()
        runs.append([(e["op"], e["ms"]) for e in c.log])
    best = {}
    for calls in zip(*runs):
        best.setdefault(calls[0][0], []).append(min(ms for _, ms in calls))
    return {"repeats": repeats, "method": "best of repeats per call, GC paused, in-process", "endpoints": latency_table(best)}


def determinism(pf):
    fps = []
    for _ in range(2):
        c = InProcessClient(Router(HRInterviewService(pf, id_factory=seq_ids("det"), clock=lambda: "2026-10-01"), check_responses=True))
        fps.append(interview_persona(c, pf, pf.system.personas[3])[1]["provenance"]["report_fingerprint"])
    return {"runs": 2, "fingerprints": fps, "identical": fps[0] == fps[1]}


def gates(res):
    v, p = CONFIG["verification"], res["parity"]
    ct = res["contract"]
    clean = [r for r in p["sessions"] if not r["redactions"]]
    red = [r for r in p["sessions"] if r["redactions"]]
    lat_max = max(x["p95_ms"] for x in res["benchmark"]["endpoints"].values())
    g = [
        ("G01", "Every endpoint answers with a schema-valid response", f"{ct['routes_ok']}/{ct['routes']}", ct["routes_ok"] == ct["routes"]),
        ("G02", "Every documented error code is reachable with its status", f"{len(ct['errors_seen'])}/{ct['errors_documented']}",
         not ct["errors_missing"] and not ct["errors_wrong_status"]),
        ("G03", "Contract checks pass", f"{sum(c['passed'] for c in ct['checks'])}/{len(ct['checks'])}", all(c["passed"] for c in ct["checks"])),
        ("G04", "Same questions as the Day 43 pipeline", f"{sum(r['same_questions'] for r in p['sessions'])}/{len(p['sessions'])}",
         all(r["same_questions"] for r in p["sessions"])),
        ("G05", f"Same score as Day 43 (no disclosure: within {v['parity_score_tol']})", f"{sum(abs(r['diff']) <= v['parity_score_tol'] for r in clean)}/{len(clean)}",
         all(abs(r["diff"]) <= v["parity_score_tol"] for r in clean)),
        ("G06", f"Sessions with a disclosure within {v['redacted_session_tol']:g} points",
         "; ".join(f"{r['session']} {r['diff']:+g}" + (" (" + ", ".join(f"{k} {x:+g}" for k, x in r["parameter_diff"].items())
                                                         + (", content gate caps the score" if r["content_gate_applied"] else "") + ")"
                                                         if r["parameter_diff"] else "") for r in red) or "none",
         all(abs(r["diff"]) <= v["redacted_session_tol"] for r in red)),
        ("G07", "Same recommendation as Day 43", f"{sum(r['api_decision'] == r['day43_decision'] for r in p['sessions'])}/{len(p['sessions'])}",
         all(r["api_decision"] == r["day43_decision"] for r in p["sessions"])),
        ("G08", "Content-only (text_only) equals the Day 43 content-only path", f"{sum(x['same'] for x in p['content_only'])}/{len(p['content_only'])}",
         all(x["same"] for x in p["content_only"])),
        ("G09", "Narrative names the final recommendation", f"{len(p['sessions']) - p['narrative_mismatch_after']}/{len(p['sessions'])} (Day 43: "
         f"{len(p['sessions']) - p['narrative_mismatch_before']})", p["narrative_mismatch_after"] == 0),
        ("G10", "Integrity checks I1-I8 pass on every report", f"{sum(r['integrity'] for r in p['sessions'])}/{len(p['sessions'])}",
         all(r["integrity"] for r in p["sessions"])),
        ("G11", "Day 41 accepts every hand-off with the same decision", f"{sum(h['accepted'] and h['decision_carried'] for h in p['handoff'])}/{len(p['handoff'])}",
         all(h["accepted"] and h["decision_carried"] for h in p["handoff"])),
        ("G12", "HTTP equals in-process; transport errors as documented",
         f"{sum(i['identical'] for i in res['http']['interviews'])}/{len(res['http']['interviews'])}, {sum(t['passed'] for t in res['http']['transport'])}/{len(res['http']['transport'])}",
         all(i["identical"] and i["schema_valid"] for i in res["http"]["interviews"]) and all(t["passed"] for t in res["http"]["transport"])),
        ("G13", "Restart-safe (file store) and raw transcript deleted at scoring", f"{sum(r['identical'] for r in res['restart'])}/{len(res['restart'])}",
         all(r["identical"] and not r["raw_transcript_left_after_scoring"] for r in res["restart"])),
        ("G14", "Deterministic report", "identical" if res["determinism"]["identical"] else "differs", res["determinism"]["identical"]),
        ("G15", "Documented values match the code", f"{res['drift']['facts'] - res['drift']['mismatches']}/{res['drift']['facts']}", res["drift"]["mismatches"] == 0),
        ("G16", "OpenAPI document valid (refs, ids, parameters, examples)", f"{res['openapi_check']['operations']} operations, "
         f"{res['openapi_check']['examples_checked']} examples", not res["openapi_check"]["problems"]),
        ("G17", f"p95 latency per endpoint below {v['latency_p95_ms_max']:g} ms (benchmark, best of {res['benchmark']['repeats']})", f"max {lat_max:.1f} ms", lat_max < v["latency_p95_ms_max"]),
        ("G18", "An empty answer is re-asked, not a crash (Day 43: " + ", ".join(sorted({r["day43"] for r in res["robustness"]})) + ")",
         f"{sum(r['api_rejected_and_reasked'] and r['same_report_after_repeat'] for r in res['robustness'])}/{len(res['robustness'])}",
         all(r["api_rejected_and_reasked"] and r["same_report_after_repeat"] for r in res["robustness"])),
    ]
    return [{"id": i, "gate": n, "value": val, "passed": bool(ok)} for i, n, val, ok in g]


def verify_all(pf):
    t0 = time.perf_counter()
    res = {"contract": contract_tests(pf)}
    res["parity"] = parity(pf)
    res["latency"] = latency_table(res["contract"]["samples"], res["parity"]["samples"])
    res["http"] = http_e2e(pf)
    res["restart"] = restart_test(pf)
    res["determinism"] = determinism(pf)
    res["robustness"] = robustness(pf)
    res["benchmark"] = benchmark(pf)
    res["drift"] = doc_drift(pf)
    spec = build_openapi(pf, res["contract"]["examples"])
    res["openapi_check"] = check_openapi(spec)
    res["gates"] = gates(res)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res, spec


def build_spec(pf, res, spec):
    """The JSON deliverable: a valid OpenAPI 3.1 document whose x-zecpath-* extensions carry the
    architecture, the scoring logic, the handbook, the runbook and the verification results."""
    ct, p = res["contract"], res["parity"]
    ext = {
        "x-zecpath-architecture": architecture(pf),
        "x-zecpath-scoring": {
            "formulas": [{"step": a, "formula": b} for a, b in SCORING_FORMULAS],
            "weight_profiles": {n: pf.registry.get(n).to_dict() for n in pf.registry.names()},
            "selection_rules": pf.registry.rules,
            "documented_facts": res["drift"]["rows"],
            "integrity_checks": INTEGRITY_CHECKS,
            "anomaly_checks": pf.d42.AnomalyGuard.CHECKS,
        },
        "x-zecpath-handbook": {
            "quickstart": ["python hr_interview_api.py --doctor", "set ZECPATH_API_KEY=<32+ random characters>",
                           "python hr_interview_api.py --serve --data-dir store", "python hr_interview_api.py --demo S04"],
            "integration_steps": [{"step": a, "what": b} for a, b in INTEGRATION_STEPS],
            "environment": [{"variable": a, "meaning": b} for a, b in ENV_VARS],
            "extending": [{"change": a, "how": b} for a, b in EXTENDING],
            "versioning": VERSIONING,
            "error_examples": ct["error_examples"],
        },
        "x-zecpath-troubleshooting": [dict(zip(("id", "symptom", "cause", "check", "fix"), t)) for t in TROUBLESHOOTING],
        "x-zecpath-verification": {
            "generated": _today(), "seconds": res["seconds"], "gates": res["gates"],
            "contract": {k: ct[k] for k in ("checks", "routes", "routes_ok", "routes_missing", "errors_documented", "errors_seen",
                                            "errors_missing", "errors_wrong_status", "calls")},
            "parity": {k: p[k] for k in ("sessions", "content_only", "handoff", "narrative_mismatch_before", "narrative_mismatch_after",
                                         "flags_without_evidence_before")},
            "latency_ms": res["benchmark"], "latency_observed_ms": res["latency"], "http": res["http"], "restart": res["restart"], "determinism": res["determinism"],
            "robustness": res["robustness"],
            "openapi_check": res["openapi_check"],
        },
    }
    spec.update(ext)
    return spec


# ---------------------------------------------------------------------------
# 13) Self-test and command line
# ---------------------------------------------------------------------------
def selftest(pf, verbose=True):
    results = []

    def ok(name, cond, detail=""):
        results.append((name, bool(cond)))
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))

    ok("validator: required, enum, pattern, extra key", len(validate({"title": "x", "level": "senior", "type": "technical", "age": 3},
                                                                 _ref("Role"))) == 2)
    ok("validator: nested path in the message", "$.role.level" in " ".join(validate({"candidate_ref": "a", "consent_id": "cns_0123456789ab",
                                                                                      "interview_date": "2026-09-25", "role": {"title": "x", "level": "x", "type": "technical"}},
                                                                                     _ref("InterviewCreate"))))
    ok("every route's schemas exist", all((not r.request or r.request in SCHEMAS) and (not r.response or r.response in SCHEMAS) for r in ROUTES))
    ok("every route error is catalogued", all(e in ERRORS for r in ROUTES for e in r.errors))
    ok("every runbook id in the catalogue exists", {h for *_, h in ERRORS.values()} <= {t[0] for t in TROUBLESHOOTING})
    ok("operation ids unique", len({r.op for r in ROUTES}) == len(ROUTES))
    drift = doc_drift(pf)
    ok("documented values match the code", drift["mismatches"] == 0, ", ".join(r["id"] for r in drift["rows"] if not r["ok"]))
    rep = smoke_interview(pf)
    ok("smoke interview: schema-valid report", not validate(rep, _ref("InterviewReport")))
    ok("smoke interview: integrity checks pass", rep["integrity"]["passed"], str([c for c in rep["integrity"]["checks"] if not c["passed"]]))
    svc = HRInterviewService(pf, id_factory=seq_ids("st"))
    r = Router(svc, api_key="k" * 20)
    ok("401 without key", r.dispatch("GET", "/v1/version").status == 401)
    ok("health is public", r.dispatch("GET", "/v1/health").status == 200)
    ok("405 lists the allowed method", r.dispatch("POST", "/v1/health").headers.get("Allow") == "GET")
    chk = check_openapi(build_openapi(pf))
    ok("OpenAPI structure", not chk["problems"], "; ".join(chk["problems"][:3]))
    return all(x for _, x in results), results


def render_summary(spec):
    v = spec["x-zecpath-verification"]
    p = v["parity"]
    print(f"\nZecpath HR Interview API {VERSION} - {len(ROUTES)} endpoints, {len(SCHEMAS)} schemas, {len(ERRORS)} error codes")
    print(f"Parity with the Day 43 pipeline ({len(p['sessions'])} sessions):")
    for r in p["sessions"]:
        print(f"  {r['session']:4} turns {r['turns']:2}  Day 43 {r['day43_score']:5}  API {r['api_score']:5}  ({r['diff']:+.2f})  "
              f"{r['api_decision']:22} narrative before: {r['day43_narrative']:22} after: {r['api_narrative']}")
    print(f"\nLatency ({v['latency_ms']['method']}, ms):")
    for op, x in v["latency_ms"]["endpoints"].items():
        print(f"  {op:18} n={x['calls']:4}  median {x['median_ms']:7.2f}  p95 {x['p95_ms']:7.2f}")
    print("\nRelease gates:")
    for g in v["gates"]:
        print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['id']} {g['gate']}: {g['value']}")
    n = sum(g["passed"] for g in v["gates"])
    print(f"\n{n}/{len(v['gates'])} gates pass; verification took {v['seconds']} s")


def run_demo(pf, sid):
    P = next((p for p in pf.system.personas if p["session"] == sid), None)
    if P is None:
        raise SetupError(f"unknown session {sid!r} (known: {', '.join(p['session'] for p in pf.system.personas)})")
    key = secrets.token_hex(16)
    srv, base = start_server(Router(HRInterviewService(pf), api_key=key), port=0)
    try:
        c = HRInterviewClient(base, key)
        print(f"server {base}  persona {sid} ({P.get('variant', '')})")
        cons = c.create_consent(**consent_body(f"APP-{sid}"))
        print(f"consent {cons['consent_id']}: gate {cons['gate']['mode']} ({cons['gate']['reason']})")
        iv = c.create_interview(**interview_body(pf, P, f"APP-{sid}", cons["consent_id"]))
        q, ans = iv["question"], PersonaAnswerer(pf, P)
        while q:
            text, words = ans(q)
            r = c.answer(iv["interview_id"], q["question_id"], text, words)
            print(f"{q['question_id']} [{q['kind']:13} L{q['level']}] {q['text'][:70]}\n     -> {r['next_action']}  {text[:80]}...")
            q = r["next_question"]
        rep = c.score(iv["interview_id"])
        print(f"\nHR score {rep['hr_score']['value']} ({rep['hr_score']['band']}, 90% {rep['hr_score']['range_90']}), "
              f"profile {rep['hr_score']['weight_profile']['name']}, mode {rep['mode']}")
        for p_ in rep["parameters"]:
            print(f"  {p_['label']:18} {p_['score']:6} x {p_['weight']:.2f} = {p_['points']}")
        print(f"Recommendation: {rep['decision']['recommendation']} (score decision {rep['decision']['score_decision']})")
        for reason in rep["decision"]["reasons"]:
            print(f"  - {reason}")
        print("Integrity: " + ", ".join(f"{x['id']} {'ok' if x['passed'] else 'FAIL'}" for x in rep["integrity"]["checks"]))
        print("\nCandidate note:\n" + c.explanation(iv["interview_id"], "candidate")["note"])
    finally:
        srv.shutdown()
        srv.server_close()


def serve(pf, host, port, data_dir=None):
    key = os.environ.get(CONFIG["server"]["api_key_env"])
    if not key:
        key = secrets.token_urlsafe(24)
        print(f"{CONFIG['server']['api_key_env']} not set; this run's key: {key}")
    store = FileStore(data_dir) if data_dir else MemoryStore()
    srv, base = start_server(Router(HRInterviewService(pf, store), api_key=key), host, port,
                             log=lambda line: print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {line}", flush=True))
    print(f"Zecpath HR Interview API {VERSION} on {base} ({store.name} store); spec at {base}/v1/openapi.json; Ctrl+C stops")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 44 - HR Interview AI: API service, specification and developer handbook")
    ap.add_argument("--root", help="project folder (holds interview_ai/ and scoring/)")
    ap.add_argument("--json", default=None, help=f"output file (default: data/interview_ai_data/day_44/{SPEC_FILE})")
    ap.add_argument("--serve", action="store_true", help="run the HTTP server")
    ap.add_argument("--host", default=CONFIG["server"]["host"])
    ap.add_argument("--port", type=int, default=CONFIG["server"]["port"])
    ap.add_argument("--data-dir", default=os.environ.get(CONFIG["server"]["data_dir_env"]))
    ap.add_argument("--demo", metavar="SESSION", help="one persona interview through the HTTP client (e.g. S04, H02)")
    ap.add_argument("--doctor", action="store_true", help="installation and environment diagnostics")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--openapi", metavar="PATH", help="write only the OpenAPI document")
    ap.add_argument("--strict", action="store_true", help="exit 1 if a release gate fails")
    a = ap.parse_args(argv)
    try:
        if a.doctor:
            rows = doctor(a.root, a.port, a.data_dir)
            for r in rows:
                print(f"  [{r['status'].upper():4}] {r['id']} {r['check']}: {r['detail']}" + (f"  -> {r['fix']}" if r["status"] != "ok" and r["fix"] else ""))
            return 1 if any(r["status"] == "fail" for r in rows) else 0
        pf = Platform(a.root)
        if a.selftest:
            passed, results = selftest(pf)
            print(f"{sum(x for _, x in results)}/{len(results)} self-tests pass")
            return 0 if passed else 1
        if a.serve:
            serve(pf, a.host, a.port, a.data_dir)
            return 0
        if a.demo:
            run_demo(pf, a.demo)
            return 0
        if a.openapi:
            with open(a.openapi, "w", encoding="utf-8") as fh:
                json.dump(build_openapi(pf), fh, indent=2, ensure_ascii=False)
            print(f"wrote {a.openapi}")
            return 0
        res, spec = verify_all(pf)
        spec = build_spec(pf, res, spec)
        out = a.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_44"), SPEC_FILE)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(spec, fh, indent=2, ensure_ascii=False)
        render_summary(spec)
        print(f"wrote {out}")
        return 1 if a.strict and not all(g["passed"] for g in res["gates"]) else 0
    except SetupError as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
