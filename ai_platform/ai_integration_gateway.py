"""
Day 59 - API & Integration Planning
===================================
Zecpath AI Recruitment Platform. Days 8-58 built the AI engines (resume parsing, ATS scoring, the voice
screening AI, the HR / technical / machine-test interview AI and the decision AI) and Day 57 stabilised
them as release zecpath-ai 1.1.0-stable. Day 59 plans and builds how those engines plug into the backend
and into outside systems: one API gateway, five AI APIs, a job queue for slow work, an event outbox with
signed webhooks, a relational store, and the security and failure handling around all of it.

Nothing upstream is edited. Day 57 is loaded by path (it loads Days 8-56); its StableJourney stages are the
AI calls behind every endpoint, so an application that goes through the API gets the same decision as the
Day 57 in-process journey (this is checked for all 11 cohort candidates).

One file covers the three Day 59 deliverables:

  1) AI integration document  -> SERVICES (5 AI APIs + gateway), ENDPOINTS (18 endpoints with mode, scope,
       SLO, timeout, retry, DB reads / writes, events), sync vs async policy, ERROR codes with retry
       guidance, RESILIENCE policies, SECURITY plan (OAuth2 client credentials, JWT HS256 with key
       rotation, scopes, tenants, rate limits, signed webhooks, PII rules)
  2) API mapping diagram      -> integration_map(): clients -> gateway -> AI services -> engines (days)
       -> tables / object store / events, planned CRUD matrix checked against the traffic the run produced
  3) Request/response schemas -> SCHEMAS (JSON Schema 2020-12, 31 definitions), a validator, an OpenAPI 3.1
       document (paths, components, security schemes, webhooks) and contract tests on every call

Working code behind the plan: Gateway (auth -> rate limit -> route -> scope -> schema -> idempotency ->
handler -> response schema -> envelope -> audit), sqlite3 database, Day 55 encrypted object store for resume
and transcript text, JobQueue + Worker (leases, backoff with jitter, dead-letter queue, replay), circuit
breakers, fault injection, transactional outbox, HMAC-signed webhooks with replay protection.

Usage
-----
  python ai_integration_gateway.py                  # full build -> ai_api_integration_spec.json
  python ai_integration_gateway.py --catalog        # the AI APIs and endpoints
  python ai_integration_gateway.py --map            # backend -> AI -> database map (planned vs observed)
  python ai_integration_gateway.py --demo E01       # one candidate through the API, call by call
  python ai_integration_gateway.py --realtime       # real-time interview scoring latency (Day 47 gold set)
  python ai_integration_gateway.py --security       # authentication / authorisation attack tests
  python ai_integration_gateway.py --resilience     # retry / circuit-breaker experiments
  python ai_integration_gateway.py --openapi FILE   # write the OpenAPI 3.1 document
  python ai_integration_gateway.py --serve --port 8059   # the API over HTTP on localhost (demo clients)
  python ai_integration_gateway.py --selftest

Exit codes: 0 success, 1 a self-test or contract check failed, 2 setup error.
"""
import argparse
import base64
import collections
import contextlib
import copy
import datetime as dt
import hashlib
import hmac
import importlib.util
import json
import math
import os
import random
import re
import sqlite3
import sys
import threading
import time

VERSION = "1.0.0"
API_VERSION = "v1"
SPEC_ID = "zecpath/ai-integration-spec/1.0"
OUT_FILE = "ai_api_integration_spec.json"
AS_OF = "2026-10-07"
DAY57 = ("ai_platform", "stable_ai_system.py")
ISSUER, AUDIENCE = "https://auth.zecpath.ai", "zecpath-ai-api"
SEED = 5902


class SetupError(RuntimeError):
    pass


def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY57)):
            return c
    raise SetupError("Day 57 stable_ai_system.py not found (expected under 'ai_platform/')")


def _load_day57():
    path = os.path.join(find_root(), *DAY57)
    spec = importlib.util.spec_from_file_location("zecpath59_d57", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    d57 = _load_day57()
    d56 = d57.d56
    _SETUP_ERROR = None
except Exception as _e:                                 # reported by main() with exit code 2
    d57 = d56 = None
    _SETUP_ERROR = f"{type(_e).__name__}: {_e}"

ZError = d57.ZError if d57 else Exception
q = d57.q if d57 else (lambda x, n=2: x)


def _sha(text, n=16):
    if not isinstance(text, (bytes, bytearray)):
        text = str(text).encode("utf-8")
    return hashlib.sha256(text).hexdigest()[:n]


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str)


def _id(prefix, *parts):
    return f"{prefix}-" + _sha("|".join(map(str, parts)), 10).upper()


def pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ---------------------------------------------------------------------------
# 1) Error catalogue: Day 57 codes + the integration layer's own (auth, rate, state, consent, load)
# ---------------------------------------------------------------------------
NEW_ERRORS = {
    "ZE-111": {"http": 413, "kind": "input", "retryable": False, "title": "request body larger than the API limit"},
    "ZE-112": {"http": 409, "kind": "state", "retryable": False, "title": "the resource is not in a state that allows this call"},
    "ZE-113": {"http": 403, "kind": "consent", "retryable": False, "title": "the candidate has not consented to this AI processing"},
    "ZE-304": {"http": 503, "kind": "dependency", "retryable": True, "title": "circuit open: the AI service is shedding load"},
    "ZE-305": {"http": 503, "kind": "dependency", "retryable": True, "title": "job queue full (back-pressure)"},
    "ZE-306": {"http": 503, "kind": "transient", "retryable": True, "title": "AI service temporarily unavailable"},
    "ZE-401": {"http": 401, "kind": "auth", "retryable": False, "title": "missing or invalid access token"},
    "ZE-402": {"http": 401, "kind": "auth", "retryable": False, "title": "access token expired"},
    "ZE-403": {"http": 403, "kind": "auth", "retryable": False, "title": "token lacks the scope this endpoint needs"},
    "ZE-429": {"http": 429, "kind": "rate", "retryable": True, "title": "rate limit exceeded"},
}
if d57:
    for _k, _v in NEW_ERRORS.items():                   # in-memory extension of the Day 57 table (not edited)
        d57.ERROR_CODES.setdefault(_k, _v)
ERRORS = d57.ERROR_CODES if d57 else NEW_ERRORS
CLIENT_ACTION = {
    "input": "fix the request; do not retry unchanged", "contract": "report to the AI team (incident logged)",
    "upstream": "report; the job or call is not retried automatically", "transient": "retry with backoff",
    "dependency": "retry after Retry-After / with backoff", "internal": "report (incident logged)",
    "state": "wait for the event that unlocks the call (e.g. resume.parsed), then call again",
    "consent": "use the human alternative the consent gate names", "auth": "get a new token / ask for the scope",
    "rate": "slow down; wait Retry-After seconds",
}


def problem(err, request_id, retry_after=None):
    """RFC 9457-style problem object inside the envelope."""
    return {"type": f"https://docs.zecpath.ai/errors/{err.code}", "code": err.code, "title": ERRORS[err.code]["title"],
            "status": err.http, "kind": err.kind, "detail": str(err.message)[:300], "field": err.field,
            "retryable": err.retryable, "retry_after_s": retry_after, "instance": request_id}


# ---------------------------------------------------------------------------
# 2) The AI APIs (services) and their engines
# ---------------------------------------------------------------------------
SERVICES = {
    "gateway": {"name": "API Gateway", "days": "59", "mode": "sync",
                "engines": ["OAuth2 token endpoint", "JWT verifier", "rate limiter", "schema validator",
                            "idempotency store", "job status", "webhook registry"],
                "role": "single entry point: authentication, scopes, tenants, limits, validation, envelope, audit"},
    "resume_parsing": {"name": "Resume Parsing AI API", "days": "8-11, 46, 57", "mode": "async",
                       "engines": ["Day 57 ResumeIntake (types, size, encodings, protected lines)",
                                   "Day 8 ResumeSectionClassifier", "Day 9 SkillExtractionEngine",
                                   "Day 10 parse_experience", "Day 11 build_academic_profile",
                                   "Day 46 effective_experience / experience_band"],
                       "role": "resume file -> structured profile (sections, skills, jobs, years, band, education)",
                       "why_mode": "file decode + 5 engines + object storage; seconds per file and bursty uploads: "
                                   "queue it, return 202 and a job id, notify by webhook"},
    "ats_scoring": {"name": "ATS Scoring AI API", "days": "13, 51", "mode": "sync",
                    "engines": ["Day 13 ATSScoringEngine + WeightRegistry", "Day 51 RoundResult (normalisation)"],
                    "role": "parsed profile + requisition -> 0-100 match score, sub-scores, label",
                    "why_mode": "milliseconds once the profile exists; the orchestrator calls it on resume.parsed"},
    "screening": {"name": "Screening AI API", "days": "23-26, 51, 55", "mode": "sync (real time)",
                  "engines": ["Day 24 clean_text (refined RM-01)", "Day 25 AnswerUnderstandingEngine (RM-02)",
                              "Day 26 screening score via Day 51 screening_round", "Day 55 ConsentGate (P2)"],
                  "role": "each transcribed answer -> intent + entities while the call runs; end of call -> round",
                  "why_mode": "the voice bot needs the understanding before it asks the next question (< 800 ms)"},
    "interview": {"name": "Interview AI API", "days": "44-50", "mode": "sync real-time answers + async rounds",
                  "engines": ["Day 47 TechnicalScorer (per answer, real time)", "Day 45 HR interview system",
                              "Day 46/47 technical interview + report", "Day 48 behaviour (weight 0)",
                              "Day 49 integrity", "Day 50 machine test (real code execution)"],
                  "role": "answer -> explained score in real time; finished interview -> round scores",
                  "why_mode": "per-answer scoring feeds the adaptive next question (sync); whole-round reports run "
                              "sessions, code tests and integrity checks (async)"},
    "decision": {"name": "Decision AI API", "days": "51-55, 57", "mode": "sync",
                 "engines": ["Day 51 CrossRoundAggregator", "Day 54 RefinedDecisionEngine (FRA-1.1)",
                             "Day 57 integrity review + fail-safe Hold", "Day 55 audit trail"],
                 "role": "all rounds -> hiring fit, Selected / Hold / Rejected recommendation, waits for a person",
                 "why_mode": "fast and deterministic; the recruiter screen needs the answer on the request"},
}

# scope -> what it allows
SCOPES = {
    "resume:write": "submit resumes", "resume:read": "read parsed profiles", "jobs:read": "read own job status",
    "ats:write": "request ATS scoring", "ats:read": "read ATS scores",
    "screening:write": "send screening answers / close a screening", "screening:read": "read screening results",
    "interview:write": "open sessions, score answers, submit rounds", "interview:read": "read round scores",
    "decision:write": "request a decision", "decision:read": "read decisions",
    "decision:review": "confirm or override a decision (human)", "webhook:manage": "subscribe to events",
    "ops:admin": "operator actions (replay dead-lettered jobs)",
}
CLIENTS = {
    "candidate-portal": {"tenant": "zecpath", "kind": "first-party BFF of the candidate web / mobile app",
                         "scopes": ["resume:write", "resume:read", "jobs:read"], "rate": (10.0, 20)},
    "interview-service": {"tenant": "zecpath", "kind": "voice bot + interview room backend",
                          "scopes": ["screening:write", "screening:read", "interview:write", "interview:read", "jobs:read"],
                          "rate": (50.0, 100)},
    "orchestrator": {"tenant": "zecpath", "kind": "hiring workflow service (reacts to events)",
                     "scopes": ["resume:read", "ats:write", "ats:read", "screening:read", "interview:read",
                                "decision:write", "decision:read", "jobs:read", "webhook:manage"], "rate": (50.0, 100)},
    "recruiter-console": {"tenant": "zecpath", "kind": "recruiter / hiring-manager web app",
                          "scopes": ["resume:read", "ats:read", "screening:read", "interview:read", "decision:read",
                                     "decision:review"], "rate": (20.0, 40)},
    "ats-connector": {"tenant": "zecpath", "kind": "external ATS integration (partner system)",
                      "scopes": ["resume:write", "jobs:read", "decision:read", "webhook:manage"], "rate": (5.0, 10)},
    "ops-console": {"tenant": "zecpath", "kind": "operations console", "scopes": ["ops:admin", "jobs:read"],
                    "rate": (5.0, 10)},
    "acme-ats-connector": {"tenant": "acme", "kind": "another customer's ATS (tenant isolation tests)",
                           "scopes": ["resume:write", "resume:read", "jobs:read", "decision:read"], "rate": (5.0, 10)},
}


def demo_secret(client_id):
    """Demo-only client secrets (derived, so the build is reproducible). Production: issued once, kept in the
    secrets manager, only a hash in the database, rotated every 90 days."""
    return "cs_" + _sha(client_id + "|zecpath-day59-demo", 32)


EVENT_TYPES = ["resume.parsed", "resume.failed", "ats.scored", "screening.completed", "interview.answer_scored",
               "interview.completed", "decision.recommended", "decision.finalized", "job.failed", "job.dead_lettered"]


# ---------------------------------------------------------------------------
# 3) Database: tables (sqlite3 here, PostgreSQL in production) with an operation trace
# ---------------------------------------------------------------------------
TABLES = {
    "api_clients": ("client_id TEXT PRIMARY KEY, tenant TEXT, kind TEXT, scopes TEXT, secret_sha TEXT",
                    "registered API clients; secrets only as SHA-256", "none"),
    "applications": ("application_id TEXT PRIMARY KEY, tenant TEXT, candidate_ref TEXT, requisition TEXT, "
                     "status TEXT, client_id TEXT, created_at TEXT, updated_at TEXT",
                     "one row per candidate x requisition; status drives what the API allows", "pseudonymous"),
    "resumes": ("application_id TEXT PRIMARY KEY, object_id TEXT, sha256_16 TEXT, bytes INTEGER, file_name TEXT, "
                "consent TEXT, encoding TEXT, created_at TEXT",
                "pointer to the encrypted resume in the object store (no resume text in the database)", "pseudonymous"),
    "parsed_profiles": ("application_id TEXT PRIMARY KEY, profile TEXT, profile_sha TEXT, parser TEXT, created_at TEXT",
                        "Resume Parsing AI output", "pseudonymous"),
    "ats_scores": ("application_id TEXT PRIMARY KEY, score REAL, label TEXT, payload TEXT, created_at TEXT",
                   "ATS Scoring AI output", "pseudonymous"),
    "screening_answers": ("application_id TEXT, question_id TEXT, category TEXT, object_id TEXT, payload TEXT, "
                          "created_at TEXT, PRIMARY KEY (application_id, question_id)",
                          "per-answer understanding; the transcript text is in the object store", "pseudonymous"),
    "screening_results": ("application_id TEXT PRIMARY KEY, route TEXT, payload TEXT, created_at TEXT",
                          "Screening AI round result", "pseudonymous"),
    "interview_sessions": ("session_id TEXT PRIMARY KEY, application_id TEXT, kind TEXT, status TEXT, created_at TEXT",
                           "live interview sessions", "pseudonymous"),
    "interview_answer_scores": ("session_id TEXT, seq INTEGER, question_id TEXT, mode TEXT, object_id TEXT, "
                                "payload TEXT, created_at TEXT, PRIMARY KEY (session_id, seq)",
                                "real-time answer scores (Day 47)", "pseudonymous"),
    "round_scores": ("application_id TEXT, round TEXT, native REAL, normalized REAL, label TEXT, payload TEXT, "
                     "created_at TEXT, PRIMARY KEY (application_id, round)",
                     "every round in the Day 51 RoundResult shape", "pseudonymous"),
    "decisions": ("application_id TEXT PRIMARY KEY, decision_id TEXT, category TEXT, rule TEXT, fit REAL, "
                  "status TEXT, payload TEXT, created_at TEXT, updated_at TEXT",
                  "Decision AI recommendation and its human status", "pseudonymous"),
    "decision_reviews": ("review_id TEXT PRIMARY KEY, application_id TEXT, reviewer TEXT, action TEXT, "
                         "final_category TEXT, payload TEXT, created_at TEXT", "human confirmations / overrides", "staff"),
    "jobs": ("job_id TEXT PRIMARY KEY, kind TEXT, application_id TEXT, client_id TEXT, status TEXT, attempts INTEGER, "
             "max_attempts INTEGER, run_at REAL, lease_until REAL, last_error TEXT, payload TEXT, result TEXT, "
             "created_at TEXT, updated_at TEXT", "async work queue (state, attempts, schedule, lease)", "none"),
    "outbox_events": ("event_id TEXT PRIMARY KEY, type TEXT, application_id TEXT, payload TEXT, created_at TEXT, "
                      "published INTEGER", "transactional outbox: written in the same transaction as the state", "pseudonymous"),
    "webhook_subscriptions": ("sub_id TEXT PRIMARY KEY, client_id TEXT, tenant TEXT, url TEXT, events TEXT, "
                              "secret_ref TEXT, created_at TEXT", "who receives which events", "none"),
    "webhook_deliveries": ("delivery_id TEXT PRIMARY KEY, sub_id TEXT, event_id TEXT, attempt INTEGER, status TEXT, "
                           "http_status INTEGER, next_at REAL, updated_at TEXT", "delivery attempts and retries", "none"),
    "idempotency_keys": ("client_id TEXT, key TEXT, body_sha TEXT, endpoint TEXT, response TEXT, created_at TEXT, "
                         "PRIMARY KEY (client_id, key)", "replay protection for POST", "none"),
    "api_audit": ("seq INTEGER PRIMARY KEY, request_id TEXT, client_id TEXT, endpoint TEXT, http_status INTEGER, "
                  "code TEXT, application_id TEXT, at TEXT", "every request: who, what, result (no bodies)", "none"),
}
JSON_COLS = {"payload", "result", "consent", "events", "response", "profile", "last_error"}
_PK = {t: [c.strip().split()[0] for c in re.search(r"PRIMARY KEY \(([^)]*)\)", d[0]).group(1).split(",")]
       if "PRIMARY KEY (" in d[0] else [d[0].split()[0]] for t, d in TABLES.items()}


class Database:
    def __init__(self):
        self.cx = sqlite3.connect(":memory:", check_same_thread=False)
        self.cx.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.trace = collections.Counter()              # (actor, table, op) -> count
        self._tl = threading.local()
        for t, (cols, _, _) in TABLES.items():
            self.cx.execute(f"CREATE TABLE {t} ({cols})")

    # who is touching the database (an endpoint id, a job kind, the worker, the webhook dispatcher)
    @contextlib.contextmanager
    def actor(self, name):
        prev = getattr(self._tl, "actor", "system")
        self._tl.actor = name
        try:
            yield
        finally:
            self._tl.actor = prev

    def _log(self, table, op):
        self.trace[(getattr(self._tl, "actor", "system"), table, op)] += 1

    @contextlib.contextmanager
    def tx(self):
        with self.lock, self.cx:
            yield

    @staticmethod
    def _enc(v):
        return canon(v) if isinstance(v, (dict, list)) else v

    def _dec(self, row):
        if row is None:
            return None
        d = dict(row)
        for k in JSON_COLS & d.keys():
            if isinstance(d[k], str):
                d[k] = json.loads(d[k])
        return d

    def insert(self, table, row):
        with self.lock:
            cols = list(row)
            self.cx.execute(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                            [self._enc(row[c]) for c in cols])
            self._log(table, "C")

    def upsert(self, table, row):
        with self.lock:
            key = {k: row[k] for k in _PK[table]}
            w = " AND ".join(f"{k}=?" for k in key)
            exists = self.cx.execute(f"SELECT 1 FROM {table} WHERE {w}", list(key.values())).fetchone()
            if exists:
                rest = {k: v for k, v in row.items() if k not in key}
                self.cx.execute(f"UPDATE {table} SET {','.join(f'{k}=?' for k in rest)} WHERE {w}",
                                [self._enc(v) for v in rest.values()] + list(key.values()))
                self._log(table, "U")
            else:
                self.insert(table, row)

    def update(self, table, where, fields):
        with self.lock:
            w = " AND ".join(f"{k}=?" for k in where)
            n = self.cx.execute(f"UPDATE {table} SET {','.join(f'{k}=?' for k in fields)} WHERE {w}",
                                [self._enc(v) for v in fields.values()] + list(where.values())).rowcount
            self._log(table, "U")
            return n

    def get(self, table, **where):
        rows = self.all(table, **where)
        return rows[0] if rows else None

    def all(self, table, order=None, **where):
        with self.lock:
            w = (" WHERE " + " AND ".join(f"{k}=?" for k in where)) if where else ""
            o = f" ORDER BY {order}" if order else ""
            rows = self.cx.execute(f"SELECT * FROM {table}{w}{o}", list(where.values())).fetchall()
            self._log(table, "R")
            return [self._dec(r) for r in rows]

    def dump_text(self, exclude=()):
        """Everything stored, as text (for the PII scan)."""
        out = []
        with self.lock:
            for t in TABLES:
                if t in exclude:
                    continue
                for r in self.cx.execute(f"SELECT * FROM {t}").fetchall():
                    out.append(" ".join(str(v) for v in tuple(r)))
        return "\n".join(out)

    def counts(self):
        with self.lock:
            return {t: self.cx.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}


# ---------------------------------------------------------------------------
# 4) Request / response schemas (JSON Schema 2020-12) and the validator
# ---------------------------------------------------------------------------
P_APP, P_JOB, P_ISS = r"^APP-[0-9A-F]{10}$", r"^JOB-[0-9A-F]{10}$", r"^ISS-[0-9A-F]{10}$"
P_DEC, P_EVT, P_REQ = r"^DEC-[0-9A-F]{10}$", r"^EVT-[0-9A-F]{10}$", r"^REQ-[A-Z0-9-]{2,20}$"
P_REF, P_CODE = r"^[A-Za-z0-9_-]{1,40}$", r"^ZE-\d{3}$"
P_TS = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$"
CATEGORIES = ["general", "skills", "experience", "availability", "salary"]
INTENTS = ["direct_answer", "off_topic", "vague", "missing", "refusal", "clarification_request"]
JOB_STATES = ["queued", "running", "retry_scheduled", "succeeded", "failed", "dead_lettered"]
ROUND_IDS = ["ats", "screening", "hr", "technical", "machine_test", "integrity"]


def _o(props, req=None, extra=False, **kw):
    s = {"type": "object", "additionalProperties": extra, "required": list(props) if req is None else list(req),
         "properties": props}
    s.update(kw)
    return s


def _s(**kw):
    return dict(type="string", **kw)


def _n(lo=None, hi=None, null=False, integer=False):
    t = "integer" if integer else "number"
    s = {"type": [t, "null"] if null else t}
    if lo is not None:
        s["minimum"] = lo
    if hi is not None:
        s["maximum"] = hi
    return s


def _a(items, **kw):
    return dict(type="array", items=items, **kw)


def _ref(name):
    return {"$ref": f"#/$defs/{name}"}


def _null(s):
    return {"anyOf": [s, {"type": "null"}]}


STR_LIST = _a(_s(maxLength=200))
TEXT_LIST = _a(_s(maxLength=1000))          # explanation / evidence lines (Day 47 lines reach ~300 chars)
SCHEMAS = {
    # -- common ------------------------------------------------------------------------------------
    "Problem": _o({"type": _s(), "code": _s(pattern=P_CODE), "title": _s(), "status": _n(400, 599, integer=True),
                   "kind": _s(), "detail": _s(maxLength=300), "field": {"type": ["string", "null"]},
                   "retryable": {"type": "boolean"}, "retry_after_s": _n(0, null=True), "instance": _s()},
                  description="Error detail (RFC 9457 style). Never a stack trace or an internal path."),
    "Envelope": _o({"api_version": {"const": API_VERSION}, "request_id": _s(pattern=r"^REQ-[0-9A-F]{10}$"),
                    "status": _s(enum=["ok", "accepted", "error"]), "data": {},
                    "errors": _a(_ref("Problem")), "warnings": _a({"type": "object"}),
                    "meta": _o({"endpoint": _s(), "mode": _s(), "replayed": {"type": "boolean"}}, req=["endpoint", "mode"])},
                   description="Every response: one shape for success and failure."),
    "Link": _o({"rel": _s(), "href": _s(), "method": _s(enum=["GET", "POST"])}),
    "Health": _o({"status": _s(enum=["alive"]), "release": _s(), "api": _s(), "ready": {"type": "boolean"}}),
    # -- auth --------------------------------------------------------------------------------------
    "TokenRequest": _o({"grant_type": {"const": "client_credentials"}, "client_id": _s(pattern=r"^[a-z0-9-]{3,40}$"),
                        "client_secret": _s(minLength=16, maxLength=80), "scope": _s(maxLength=400)},
                       req=["grant_type", "client_id", "client_secret"]),
    "TokenResponse": _o({"access_token": _s(), "token_type": {"const": "Bearer"}, "expires_in": _n(1, 3600, integer=True),
                         "scope": _s(), "tenant": _s()}),
    # -- jobs --------------------------------------------------------------------------------------
    "JobAccepted": _o({"job_id": _s(pattern=P_JOB), "kind": _s(), "status": _s(enum=JOB_STATES),
                       "application_id": {"type": ["string", "null"]}, "links": _a(_ref("Link")),
                       "estimated_seconds": _n(0)}),
    "JobStatus": _o({"job_id": _s(pattern=P_JOB), "kind": _s(), "status": _s(enum=JOB_STATES),
                     "application_id": {"type": ["string", "null"]}, "attempts": _n(0, integer=True),
                     "max_attempts": _n(1, integer=True), "next_attempt_at": {"type": ["string", "null"]},
                     "last_error": _null(_ref("Problem")), "result": {"type": ["object", "null"]},
                     "links": _a(_ref("Link"))}),
    # -- resume parsing ----------------------------------------------------------------------------
    "Consent": _o({p: {"type": "boolean"} for p in ("P1", "P2", "P3", "P4", "P5", "P6")}, req=[],
                  description="Day 55 consent purposes; P1 is required for any processing."),
    "ResumeSubmitRequest": _o({"candidate_ref": _s(pattern=P_REF), "requisition_id": _s(pattern=P_REQ),
                               "file_name": _s(pattern=r"^[^/\\:*?\"<>|]{1,200}$"),
                               "resume_text": _s(minLength=1, maxLength=200000),
                               "resume_b64": _s(minLength=4, maxLength=2700000), "consent": _ref("Consent")},
                              req=["candidate_ref", "requisition_id", "file_name", "consent"],
                              description="Exactly one of resume_text / resume_b64."),
    "JobRef": _o({"title": _s(), "company": _s(), "start": _s(), "end": _s()}),
    "ParsedProfile": _o({"application_id": _s(pattern=P_APP), "requisition_id": _s(pattern=P_REQ),
                         "status": _s(enum=["parsed"]), "sections": STR_LIST, "skills": STR_LIST,
                         "jobs": _a(_ref("JobRef")), "total_years": _n(0, 60, null=True),
                         "relevant_years": _n(0, 60, null=True), "role": _s(), "band": {"type": ["string", "null"]},
                         "education": STR_LIST, "certifications": STR_LIST,
                         "quality": _o({"failed_checks": STR_LIST, "coverage": _n(0, 1, null=True),
                                        "jobs_excluded": _a({"type": "object"})}),
                         "upload": _o({"bytes": _n(1, integer=True), "encoding": _s(), "normalised": STR_LIST,
                                       "protected_removed": STR_LIST, "object_id": _s(pattern=r"^OBJ-")}),
                         "parser": _s(), "profile_sha": _s(pattern=r"^[0-9a-f]{16}$")}),
    # -- ATS ---------------------------------------------------------------------------------------
    "ATSScoreRequest": _o({"application_id": _s(pattern=P_APP), "rescore": {"type": "boolean"}}, req=["application_id"]),
    "ATSScore": _o({"application_id": _s(pattern=P_APP), "score": _n(0, 100), "normalized": _n(0, 100),
                    "label": _s(enum=["advance", "review", "reject"]), "label_policy": {"type": ["string", "null"]},
                    "sub_scores": {"type": "object"}, "matched": STR_LIST, "required": STR_LIST,
                    "missing_params": STR_LIST, "confidence": _s(), "evidence": TEXT_LIST, "engine": _s()}),
    # -- screening ---------------------------------------------------------------------------------
    "ScreeningAnswerRequest": _o({"question_id": _s(pattern=r"^Q\d{3}$"), "category": _s(enum=CATEGORIES),
                                  "text": _s(maxLength=20000), "completion": _s(enum=["complete", "silence_timeout", "cut_off"]),
                                  "asr_confidence": _n(0, 1)}, req=["question_id", "category", "text"]),
    "ScreeningAnswerResult": _o({"application_id": _s(pattern=P_APP), "question_id": _s(), "cleaned_text": _s(),
                                 "intent": _s(enum=INTENTS), "completeness": {"type": ["string", "null"]},
                                 "entities": {"type": "object"}, "flags": STR_LIST, "topic_score": _n(null=True),
                                 "fillers_removed": _n(0, integer=True)}),
    "HumanScorecard": _o({"score": _n(0, 100), "note": _s(maxLength=2000), "recruiter": _s(maxLength=80)}),
    "ScreeningCompleteRequest": _o({"human_scorecard": _ref("HumanScorecard")}, req=[]),
    "ScreeningResult": _o({"application_id": _s(pattern=P_APP), "route": _s(enum=["ai", "human_alternative"]),
                           "score": _n(0, 100, null=True), "normalized": _n(0, 100, null=True),
                           "recommendation": {"type": ["string", "null"]}, "label": {"type": ["string", "null"]},
                           "answers": _n(0, integer=True), "flags": STR_LIST, "stated_years": _n(null=True)}),
    # -- interview ---------------------------------------------------------------------------------
    "InterviewSessionRequest": _o({"application_id": _s(pattern=P_APP), "kind": _s(enum=["technical"])}),
    "InterviewSession": _o({"session_id": _s(pattern=P_ISS), "application_id": _s(pattern=P_APP), "kind": _s(),
                            "status": _s(enum=["open", "closed"]), "links": _a(_ref("Link"))}),
    "InterviewAnswerRequest": _o({"question_id": _s(pattern=r"^[A-Z]{2,4}(-[A-Z0-9]{1,6}){1,2}$"),
                                  "stage": _n(1, 4, null=True, integer=True), "skill": {"type": ["string", "null"], "maxLength": 40},
                                  "text": _s(maxLength=20000), "answer_ms": _n(0, 3600000, integer=True)},
                                 req=["question_id", "text"]),
    "InterviewAnswerScore": _o({"session_id": _s(pattern=P_ISS), "seq": _n(1, integer=True), "question_id": _s(),
                                "mode": _s(enum=["realtime", "deferred"]),
                                "grade": {"type": ["string", "null"], "enum": ["strong", "adequate", "weak", "no_answer", None]},
                                "quality": _n(0, 1, null=True), "depth_class": {"type": ["string", "null"]},
                                "demonstrated_level": _n(0, 6, null=True),
                                "parameters": {"type": ["object", "null"]}, "gates": STR_LIST,
                                "misconceptions": _n(0, integer=True), "explanation": TEXT_LIST,
                                "running": _o({"answers_scored": _n(0, integer=True), "mean_level": _n(null=True)}),
                                "job_id": {"type": ["string", "null"]}}),
    "InterviewRoundsRequest": _o({"rounds": _a(_s(enum=["hr", "technical", "machine_test"]), minItems=1, maxItems=3),
                                  "recording_ref": _s(pattern=P_REF)}),
    "RoundScore": _o({"round": _s(enum=ROUND_IDS), "status": _s(), "native": _n(null=True),
                      "normalized": _n(0, 100, null=True), "label": {"type": ["string", "null"]},
                      "confidence": {"type": ["string", "null"]}, "summary": {"type": "object"}}),
    "RoundList": _o({"application_id": _s(pattern=P_APP), "rounds": _a(_ref("RoundScore"))}),
    # -- decision ----------------------------------------------------------------------------------
    "DecisionRequest": _o({"application_id": _s(pattern=P_APP), "refresh": {"type": "boolean"}}, req=["application_id"]),
    "Decision": _o({"decision_id": _s(pattern=P_DEC), "application_id": _s(pattern=P_APP),
                    "category": _s(enum=["Selected", "Hold", "Rejected"]), "rule": _s(pattern=r"^R\d+$"),
                    "fit": _n(0, 100, null=True), "fit_band": {"type": ["string", "null"]},
                    "decision_score": _n(null=True), "confidence": _n(0, 100, null=True),
                    "coverage": _n(0, 1, null=True), "gates": STR_LIST, "reason_codes": STR_LIST,
                    "rounds": {"type": "object"}, "integrity_level": {"type": ["string", "null"]},
                    "integrity_review": {"type": ["object", "null"]}, "first_pass": {"type": ["object", "null"]},
                    "stability": {"type": ["string", "null"]}, "explanation": TEXT_LIST,
                    "status": _s(enum=["awaiting human confirmation", "final"]), "policy": _s()}),
    "ReviewRequest": _o({"action": _s(enum=["confirm", "override"]),
                         "final_category": _s(enum=["Selected", "Hold", "Rejected"]),
                         "reviewer": _s(minLength=2, maxLength=80), "note": _s(maxLength=2000)},
                        req=["action", "reviewer"], description="override needs final_category and a note (>= 20 chars)."),
    "ReviewResult": _o({"decision_id": _s(pattern=P_DEC), "application_id": _s(pattern=P_APP),
                        "ai_category": _s(), "final_category": _s(), "action": _s(), "status": {"const": "final"},
                        "reviewed_by": _s()}),
    # -- webhooks ----------------------------------------------------------------------------------
    "WebhookSubscriptionRequest": _o({"url": _s(pattern=r"^(https://|inproc://)[^\s]{3,200}$"),
                                      "events": _a(_s(enum=EVENT_TYPES), minItems=1)}),
    "WebhookSubscription": _o({"subscription_id": _s(pattern=r"^SUB-[0-9A-F]{10}$"), "url": _s(), "events": STR_LIST,
                               "secret": _s(pattern=r"^whsec_"), "signature": _s()}),
    "WebhookEvent": _o({"event_id": _s(pattern=P_EVT), "type": _s(enum=EVENT_TYPES), "api_version": {"const": API_VERSION},
                        "occurred_at": _s(pattern=P_TS), "application_id": {"type": ["string", "null"]},
                        "data": {"type": "object"}}),
}
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is_type(v, t):
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t])


def check(obj, schema, path="$"):
    """JSON Schema 2020-12 subset: $ref, type, const, enum, required, properties, additionalProperties,
    items, min/maxItems, min/maxLength, pattern, minimum/maximum, anyOf, oneOf; numbers must be finite."""
    if schema is None or schema is True or schema == {}:
        if isinstance(obj, float) and not math.isfinite(obj):
            return [f"{path}: not a finite number"]
        return []
    if "$ref" in schema:
        return check(obj, SCHEMAS[schema["$ref"].rsplit("/", 1)[1]], path)
    errs = []
    if "anyOf" in schema or "oneOf" in schema:
        subs = schema.get("anyOf") or schema.get("oneOf")
        ok = [s for s in subs if not check(obj, s, path)]
        if not ok or ("oneOf" in schema and len(ok) != 1):
            return [f"{path}: matches {len(ok)} of the allowed shapes"]
        return []
    if "const" in schema and obj != schema["const"]:
        return [f"{path}: must be {schema['const']!r}"]
    if "type" in schema:
        ts = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(obj, t) for t in ts):
            return [f"{path}: expected {'/'.join(ts)}, got {type(obj).__name__}"]
    if isinstance(obj, float) and not math.isfinite(obj):
        return [f"{path}: not a finite number"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} is not one of {schema['enum']}")
    if isinstance(obj, str):
        if len(obj) < schema.get("minLength", 0):
            errs.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(obj) > schema["maxLength"]:
            errs.append(f"{path}: longer than {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], obj):
            errs.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"{path}: {obj} < {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: {obj} > {schema['maximum']}")
    if isinstance(obj, dict):
        for k in schema.get("required", []):
            if k not in obj:
                errs.append(f"{path}.{k}: required")
        props = schema.get("properties", {})
        for k, v in obj.items():
            if k in props:
                errs += check(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}.{k}: not allowed")
            elif isinstance(schema.get("additionalProperties"), dict):
                errs += check(v, schema["additionalProperties"], f"{path}.{k}")
    if isinstance(obj, list):
        if len(obj) < schema.get("minItems", 0):
            errs.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errs.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, v in enumerate(obj):
                errs += check(v, schema["items"], f"{path}[{i}]")
    return errs


def schema_refs(s, out=None):
    out = set() if out is None else out
    if isinstance(s, dict):
        if "$ref" in s:
            out.add(s["$ref"].rsplit("/", 1)[1])
        for v in s.values():
            schema_refs(v, out)
    elif isinstance(s, list):
        for v in s:
            schema_refs(v, out)
    return out


# ---------------------------------------------------------------------------
# 5) Endpoints: the API map (mode, scope, schemas, SLO, DB reads / writes, events, errors)
# ---------------------------------------------------------------------------
def EP(eid, method, path, service, mode, scopes, req, resp, ok, handler, reads=(), writes=(), events=(),
       idem=None, slo_ms=None, timeout_ms=None, errors=(), summary=""):
    return {"id": eid, "method": method, "path": path, "service": service, "mode": mode, "scopes": list(scopes),
            "request": req, "response": resp, "status": ok, "handler": handler, "reads": list(reads),
            "writes": list(writes), "events": list(events), "idempotency": idem, "slo_p95_ms": slo_ms,
            "timeout_ms": timeout_ms, "errors": list(errors), "summary": summary,
            "regex": "^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[A-Za-z0-9_-]{1,40})", path) + "$"}


ENDPOINTS = [
    EP("AUTH-1", "POST", "/v1/oauth/token", "gateway", "sync", [], "TokenRequest", "TokenResponse", 200, "token",
       reads=["api_clients"], slo_ms=50, timeout_ms=1000, summary="OAuth2 client-credentials grant -> short-lived JWT"),
    EP("PLT-1", "GET", "/v1/health", "gateway", "sync", [], None, "Health", 200, "health", slo_ms=20, timeout_ms=500,
       summary="liveness and readiness (Day 57 checks)"),
    EP("RP-1", "POST", "/v1/resumes", "resume_parsing", "async", ["resume:write"], "ResumeSubmitRequest", "JobAccepted",
       202, "submit_resume", reads=["applications"], writes=["applications", "resumes", "jobs"], idem="required",
       slo_ms=300, timeout_ms=2000, errors=["ZE-106", "ZE-112", "ZE-113", "ZE-305"],
       summary="store the file encrypted, queue resume.process, return 202 + job id"),
    EP("RP-2", "GET", "/v1/resumes/{application_id}", "resume_parsing", "sync", ["resume:read"], None, "ParsedProfile",
       200, "get_profile", reads=["applications", "parsed_profiles", "resumes"], slo_ms=100, timeout_ms=1000,
       errors=["ZE-112"], summary="the parsed profile (409 until the job has finished)"),
    EP("JOB-1", "GET", "/v1/jobs/{job_id}", "gateway", "sync", ["jobs:read"], None, "JobStatus", 200, "get_job",
       reads=["jobs"], slo_ms=50, timeout_ms=500, summary="poll fallback for webhooks"),
    EP("JOB-2", "POST", "/v1/jobs/{job_id}/replay", "gateway", "async", ["ops:admin"], None, "JobAccepted", 202,
       "replay_job", reads=["jobs"], writes=["jobs"], errors=["ZE-112"],
       summary="operator: re-queue a failed or dead-lettered job"),
    EP("ATS-1", "POST", "/v1/ats/scores", "ats_scoring", "sync", ["ats:write"], "ATSScoreRequest", "ATSScore", 200,
       "score_ats", reads=["applications", "ats_scores"], writes=["ats_scores", "round_scores", "outbox_events", "applications"],
       events=["ats.scored"], idem="optional", slo_ms=500, timeout_ms=2000, errors=["ZE-112", "ZE-113", "ZE-304", "ZE-306"],
       summary="Day 13 ATS score for a parsed application"),
    EP("ATS-2", "GET", "/v1/ats/scores/{application_id}", "ats_scoring", "sync", ["ats:read"], None, "ATSScore", 200,
       "get_ats", reads=["applications", "ats_scores"], slo_ms=100, timeout_ms=1000, summary="stored ATS score"),
    EP("SCR-1", "POST", "/v1/screening/{application_id}/answers", "screening", "sync-realtime", ["screening:write"],
       "ScreeningAnswerRequest", "ScreeningAnswerResult", 200, "screening_answer", reads=["applications"],
       writes=["screening_answers"], slo_ms=300, timeout_ms=800, errors=["ZE-112", "ZE-113", "ZE-304", "ZE-306"],
       summary="one transcribed answer -> cleaned text, intent, entities (Days 24-25), while the call runs"),
    EP("SCR-2", "POST", "/v1/screening/{application_id}/complete", "screening", "sync", ["screening:write"],
       "ScreeningCompleteRequest", "ScreeningResult", 200, "screening_complete", reads=["applications", "screening_answers"],
       writes=["screening_results", "round_scores", "outbox_events", "applications"], events=["screening.completed"],
       idem="optional", slo_ms=800, timeout_ms=3000, errors=["ZE-112"],
       summary="end of call -> Day 26 screening round (or the recruiter scorecard on the consent route)"),
    EP("INT-1", "POST", "/v1/interviews/sessions", "interview", "sync", ["interview:write"], "InterviewSessionRequest",
       "InterviewSession", 201, "open_session", reads=["applications"], writes=["interview_sessions"], slo_ms=100,
       timeout_ms=1000, errors=["ZE-112"], summary="open a live technical interview session"),
    EP("INT-2", "POST", "/v1/interviews/sessions/{session_id}/answers", "interview", "sync-realtime", ["interview:write"],
       "InterviewAnswerRequest", "InterviewAnswerScore", 200, "score_answer",
       reads=["interview_sessions", "applications", "interview_answer_scores"], writes=["interview_answer_scores", "jobs"],
       slo_ms=300, timeout_ms=800, errors=["ZE-112"],
       summary="real-time Day 47 score of one answer; degrades to 'deferred' (async) when the scorer is down"),
    EP("INT-3", "POST", "/v1/interviews/{application_id}/rounds", "interview", "async", ["interview:write"],
       "InterviewRoundsRequest", "JobAccepted", 202, "submit_rounds", reads=["applications"], writes=["jobs"],
       idem="optional", slo_ms=300, timeout_ms=2000, errors=["ZE-112", "ZE-305"],
       summary="finished interview -> HR / technical / machine-test / integrity rounds (job)"),
    EP("INT-4", "GET", "/v1/interviews/{application_id}/rounds", "interview", "sync", ["interview:read"], None,
       "RoundList", 200, "get_rounds", reads=["applications", "round_scores"], slo_ms=100, timeout_ms=1000,
       summary="every round score of an application"),
    EP("DEC-1", "POST", "/v1/decisions", "decision", "sync", ["decision:write"], "DecisionRequest", "Decision", 201,
       "decide", reads=["applications", "decisions", "round_scores"], writes=["decisions", "outbox_events", "applications"],
       events=["decision.recommended"], idem="optional", slo_ms=1000, timeout_ms=3000,
       errors=["ZE-112", "ZE-203", "ZE-304"], summary="Day 51 fit + Day 54 FRA-1.1 recommendation (awaits a person)"),
    EP("DEC-2", "GET", "/v1/decisions/{application_id}", "decision", "sync", ["decision:read"], None, "Decision", 200,
       "get_decision", reads=["applications", "decisions"], slo_ms=100, timeout_ms=1000, summary="stored decision"),
    EP("DEC-3", "POST", "/v1/decisions/{application_id}/review", "decision", "sync", ["decision:review"],
       "ReviewRequest", "ReviewResult", 200, "review_decision", reads=["applications", "decisions"],
       writes=["decision_reviews", "decisions", "outbox_events"], events=["decision.finalized"], idem="required",
       slo_ms=200, timeout_ms=1000, errors=["ZE-112"], summary="a person confirms or overrides (the decision of record)"),
    EP("WH-1", "POST", "/v1/webhooks", "gateway", "sync", ["webhook:manage"], "WebhookSubscriptionRequest",
       "WebhookSubscription", 201, "subscribe", writes=["webhook_subscriptions"], slo_ms=100, timeout_ms=1000,
       summary="subscribe to events; the signing secret is shown once"),
]
EP_BY_ID = {e["id"]: e for e in ENDPOINTS}
for _e in ENDPOINTS:                                    # common errors every endpoint can return
    common = ["ZE-109", "ZE-500"]
    if _e["scopes"]:
        common = ["ZE-401", "ZE-402", "ZE-403", "ZE-429"] + common
    if _e["request"]:
        common += ["ZE-107", "ZE-111"]
    if _e["idempotency"]:
        common += ["ZE-108"]
    _e["errors"] = sorted(set(_e["errors"]) | set(common))

# async work: kind -> what it does, DB footprint, retry policy
JOB_KINDS = {
    "resume.process": {"service": "resume_parsing", "reads": ["applications", "resumes"],
                       "writes": ["resumes", "parsed_profiles", "applications", "outbox_events"],
                       "events": ["resume.parsed", "resume.failed"], "max_attempts": 4, "base_s": 2.0, "cap_s": 120.0,
                       "timeout_s": 30.0, "estimated_s": 3},
    "interview.rounds": {"service": "interview", "reads": ["applications"],
                         "writes": ["round_scores", "applications", "outbox_events"],
                         "events": ["interview.completed"], "max_attempts": 3, "base_s": 5.0, "cap_s": 300.0,
                         "timeout_s": 600.0, "estimated_s": 30},
    "interview.answer": {"service": "interview", "reads": [],
                         "writes": ["interview_answer_scores", "outbox_events"], "events": ["interview.answer_scored"],
                         "max_attempts": 5, "base_s": 2.0, "cap_s": 60.0, "timeout_s": 5.0, "estimated_s": 1},
}

# sync-call resilience per AI service (async work uses JOB_KINDS)
RESILIENCE = {
    "resume_parsing": {"attempts": 1, "base_s": 0.0, "cap_s": 0.0, "timeout_s": 30.0,
                       "breaker": {"failures": 5, "open_s": 30.0}},
    "ats_scoring": {"attempts": 2, "base_s": 0.05, "cap_s": 0.2, "timeout_s": 2.0, "breaker": {"failures": 5, "open_s": 30.0}},
    "screening": {"attempts": 2, "base_s": 0.02, "cap_s": 0.1, "timeout_s": 0.8, "breaker": {"failures": 5, "open_s": 15.0}},
    "interview": {"attempts": 2, "base_s": 0.02, "cap_s": 0.1, "timeout_s": 0.8, "breaker": {"failures": 5, "open_s": 15.0}},
    "decision": {"attempts": 2, "base_s": 0.05, "cap_s": 0.2, "timeout_s": 3.0, "breaker": {"failures": 5, "open_s": 30.0}},
}
WEBHOOK_SCHEDULE_S = [0, 10, 60, 300, 1800, 7200]      # attempt n waits this long after attempt n-1 failed
WEBHOOK_TOLERANCE_S = 300
TOKEN_TTL_S, TOKEN_LEEWAY_S = 900, 30
MAX_BODY_BYTES = 3_000_000
QUEUE_LIMIT = 500
LEASE_FACTOR = 2.0


def backoff(attempt, base, cap, rng):
    """Exponential backoff with equal jitter: d = min(cap, base * 2^(n-1)); wait = d/2 + U(0, d/2)."""
    d = min(cap, base * (2 ** (attempt - 1)))
    return d / 2 + rng.uniform(0, d / 2)


# ---------------------------------------------------------------------------
# 6) Clock, tokens, rate limits, webhook signatures
# ---------------------------------------------------------------------------
EPOCH0 = dt.datetime(2026, 10, 7, 9, 0, 0, tzinfo=dt.timezone.utc).timestamp()


class SimClock:
    """Simulated time: backoff waits, token expiry and retry schedules run without sleeping."""

    def __init__(self, t0=EPOCH0):
        self.t = float(t0)

    def now(self):
        return self.t

    def advance(self, s):
        self.t += max(0.0, float(s))

    @staticmethod
    def iso(t):
        return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class RealClock(SimClock):
    def __init__(self):
        super().__init__(time.time())

    def now(self):
        return time.time()

    def advance(self, s):
        time.sleep(min(max(0.0, s), 0.5))


def b64u(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def b64u_dec(s):
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


class TokenService:
    """OAuth2 client credentials -> JWT (HS256). Two signing keys: the active one signs, the previous one
    still verifies until its grace period ends (rotation without downtime)."""

    def __init__(self, clock, db):
        self.clock, self.db = clock, db
        self.keys = {"zk-2026-10": {"key": hashlib.sha256(b"zecpath-day59-signing-key-2026-10").digest(), "sign": True},
                     "zk-2026-07": {"key": hashlib.sha256(b"zecpath-day59-signing-key-2026-07").digest(), "sign": False}}
        self.active = "zk-2026-10"
        self.revoked = set()
        self.issued = 0

    def register_clients(self):
        with self.db.actor("setup"):
            for cid, c in CLIENTS.items():
                self.db.insert("api_clients", {"client_id": cid, "tenant": c["tenant"], "kind": c["kind"],
                                               "scopes": " ".join(c["scopes"]),
                                               "secret_sha": hashlib.sha256(demo_secret(cid).encode()).hexdigest()})

    def sign(self, claims, kid=None, alg="HS256"):
        kid = kid or self.active
        h = b64u(canon({"alg": alg, "kid": kid, "typ": "JWT"}).encode())
        p = b64u(canon(claims).encode())
        sig = b"" if alg == "none" else hmac.new(self.keys[kid]["key"], f"{h}.{p}".encode(), hashlib.sha256).digest()
        return f"{h}.{p}.{b64u(sig)}"

    def issue(self, client_id, secret, scope=None):
        row = self.db.get("api_clients", client_id=client_id)
        if not row or not hmac.compare_digest(row["secret_sha"], hashlib.sha256(secret.encode()).hexdigest()):
            raise ZError("ZE-401", "unknown client or wrong secret", "auth", "client_secret")
        allowed = row["scopes"].split()
        want = scope.split() if scope else allowed
        if not set(want) <= set(allowed):
            raise ZError("ZE-403", "scope not granted to this client: " + " ".join(sorted(set(want) - set(allowed))),
                         "auth", "scope")
        now = int(self.clock.now())
        self.issued += 1
        claims = {"iss": ISSUER, "aud": AUDIENCE, "sub": client_id, "tenant": row["tenant"], "scope": " ".join(want),
                  "iat": now, "nbf": now, "exp": now + TOKEN_TTL_S, "jti": _sha(f"{client_id}|{now}|{self.issued}", 12)}
        return self.sign(claims), claims

    def verify(self, token):
        parts = (token or "").split(".")
        if len(parts) != 3:
            raise ZError("ZE-401", "malformed token", "auth", "Authorization")
        try:
            head, claims = json.loads(b64u_dec(parts[0])), json.loads(b64u_dec(parts[1]))
        except (ValueError, UnicodeDecodeError):
            raise ZError("ZE-401", "token is not decodable", "auth", "Authorization") from None
        if head.get("alg") != "HS256":                  # 'none' and algorithm confusion are rejected
            raise ZError("ZE-401", f"algorithm {head.get('alg')!r} not accepted", "auth", "Authorization")
        k = self.keys.get(head.get("kid"))
        if not k:
            raise ZError("ZE-401", "unknown signing key", "auth", "Authorization")
        good = hmac.new(k["key"], f"{parts[0]}.{parts[1]}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(good, b64u_dec(parts[2])):
            raise ZError("ZE-401", "bad signature", "auth", "Authorization")
        now = self.clock.now()
        if claims.get("iss") != ISSUER or claims.get("aud") != AUDIENCE:
            raise ZError("ZE-401", "wrong issuer or audience", "auth", "Authorization")
        if now > claims.get("exp", 0) + TOKEN_LEEWAY_S:
            raise ZError("ZE-402", "token expired", "auth", "Authorization")
        if now + TOKEN_LEEWAY_S < claims.get("nbf", 0):
            raise ZError("ZE-401", "token not valid yet", "auth", "Authorization")
        if claims.get("jti") in self.revoked:
            raise ZError("ZE-401", "token revoked", "auth", "Authorization")
        return claims


class RateLimiter:
    """Token bucket per client: `rate` requests per second, bursts up to `burst`."""

    def __init__(self, clock):
        self.clock, self.b = clock, {}

    def take(self, client):
        rate, burst = CLIENTS[client]["rate"]
        now = self.clock.now()
        tokens, last = self.b.get(client, (float(burst), now))
        tokens = min(float(burst), tokens + (now - last) * rate)
        if tokens >= 1.0:
            self.b[client] = (tokens - 1.0, now)
            return None
        self.b[client] = (tokens, now)
        return round((1.0 - tokens) / rate, 3)          # Retry-After seconds


def sign_webhook(secret, t, body):
    return f"t={int(t)},v1=" + hmac.new(secret.encode(), f"{int(t)}.{body}".encode(), hashlib.sha256).hexdigest()


class WebhookReceiver:
    """A subscriber's endpoint (in-process): verifies the signature and the timestamp, drops duplicates."""

    def __init__(self, name, clock, fail_first=()):
        self.name, self.clock, self.secret = name, clock, None
        self.events, self.seen, self.rejected = [], set(), []
        self.fail_first = collections.Counter({k: 1 for k in fail_first})   # event ids to answer 503 once

    def receive(self, headers, body):
        sig = headers.get("Zecpath-Signature", "")
        m = re.fullmatch(r"t=(\d+),v1=([0-9a-f]{64})", sig)
        if not m or self.secret is None:
            self.rejected.append("malformed signature")
            return 400
        t = int(m.group(1))
        if abs(self.clock.now() - t) > WEBHOOK_TOLERANCE_S:
            self.rejected.append("stale timestamp")
            return 400
        if not hmac.compare_digest(sign_webhook(self.secret, t, body), sig):
            self.rejected.append("bad signature")
            return 400
        ev = json.loads(body)
        if self.fail_first.get(ev["event_id"]):
            self.fail_first[ev["event_id"]] -= 1
            return 503
        if ev["event_id"] in self.seen:                 # at-least-once delivery -> idempotent receiver
            return 200
        self.seen.add(ev["event_id"])
        self.events.append(ev)
        return 200


# ---------------------------------------------------------------------------
# 7) Failure handling: circuit breaker, fault injection, resilient calls
# ---------------------------------------------------------------------------
class CircuitBreaker:
    """closed -> (N consecutive failures) -> open -> (open_s later) half-open -> one probe -> closed / open."""

    def __init__(self, name, failures=5, open_s=30.0):
        self.name, self.failures, self.open_s = name, failures, open_s
        self.state, self.consecutive, self.opened_at = "closed", 0, None
        self.transitions, self.fast_failed = [], 0

    def _to(self, state, now):
        if state != self.state:
            self.transitions.append({"t": round(now - EPOCH0, 3), "from": self.state, "to": state})
            self.state = state

    def allow(self, now):
        if self.state == "open" and now - self.opened_at >= self.open_s:
            self._to("half_open", now)
        if self.state == "open":
            self.fast_failed += 1
            return False
        return True

    def retry_after(self, now):
        return round(max(0.0, self.open_s - (now - (self.opened_at or now))), 3)

    def record(self, ok, now):
        if ok:
            self.consecutive = 0
            self._to("closed", now)
            return
        self.consecutive += 1
        if self.state == "half_open" or self.consecutive >= self.failures:
            self.opened_at = now
            self._to("open", now)


class FaultInjector:
    """Test hook: make the next n calls of a service (optionally for one application) fail, or fail a share
    of calls at random, or take a service down for a time window."""

    def __init__(self, clock, seed=SEED):
        self.clock, self.rng = clock, random.Random(seed)
        self.planned, self.rates, self.outages = collections.Counter(), {}, {}
        self.injected = collections.Counter()

    def plan(self, service, n, key=None):
        self.planned[(service, key)] += n

    def clear(self):
        self.planned.clear()
        self.rates.clear()
        self.outages.clear()

    def before(self, service, key=None):
        now = self.clock.now()
        for k in ((service, key), (service, None)):
            if self.planned.get(k, 0) > 0:
                self.planned[k] -= 1
                self.injected[service] += 1
                raise ZError("ZE-306", f"injected transient failure ({service})", service)
        w = self.outages.get(service)
        if w and w[0] <= now < w[1]:
            self.injected[service] += 1
            raise ZError("ZE-306", f"injected outage ({service})", service)
        p = self.rates.get(service, 0.0)
        if p and self.rng.random() < p:
            self.injected[service] += 1
            raise ZError("ZE-306", f"injected random failure ({service})", service)


BREAKER_KINDS = ("transient", "dependency", "upstream")


# ---------------------------------------------------------------------------
# 8) AI services: thin adapters over the Day 57 StableJourney stages
# ---------------------------------------------------------------------------
class AIContext:
    """Working context of one application inside the AI tier (the engines' in-memory objects: round results,
    parsed experience). Production: a feature store / cache rebuilt from the database on a miss."""

    def __init__(self, system, app_id, candidate):
        self.app_id = app_id
        self.J = system.journey()
        self.J._cid = candidate["id"]
        self.ctx = {"c": candidate, "rounds": {}, "gates": {}}
        self.recs = {}


class AIServices:
    def __init__(self, gw):
        self.gw, self.S = gw, gw.S
        self.ctx = {}

    def open(self, app_id, candidate):
        self.ctx[app_id] = AIContext(self.S, app_id, candidate)
        return self.ctx[app_id]

    def get(self, app_id):
        a = self.ctx.get(app_id)
        if a is None:
            raise ZError("ZE-109", f"no AI context for {app_id}", "ai", "application_id")
        return a

    @staticmethod
    def _raise_stage(rec):
        err = (rec.out or {}).get("error") or {}
        code = err.get("code", "ZE-301")
        raise ZError(code if code in ERRORS else "ZE-301", err.get("message") or rec.error or "stage failed",
                     rec.stage, err.get("field"))

    def _stage(self, a, name):
        rec = getattr(a.J, name)(a.ctx)
        a.recs[name] = rec
        if rec.status == "failed":
            self._raise_stage(rec)
        return rec

    def consent(self, a, stage):
        return a.J.gov.gate.check(a.ctx["psn"], d56.CONSENT_STAGE[stage], d56.ts(d56.STAGE_DAY[stage], 11), actor="svc-api")

    # Resume Parsing AI (async job)
    def parse_resume(self, a, raw):
        a.ctx["c"]["resume_bytes"] = raw
        up = self._stage(a, "upload")
        pr = self._stage(a, "parse")
        o, u = pr.out, up.out
        dq = [k["id"] for k in pr.checks if not k["ok"]]
        a.ctx["dq"] = dq
        return {"sections": list(dict.fromkeys(o["sections"])), "skills": list(o["skills"]),
                "jobs": [{"title": t or "", "company": c or "", "start": s or "", "end": e or ""} for t, c, s, e in o["jobs"]],
                "total_years": q(o["total_years_day10"]), "relevant_years": q(o["relevant_years_day46"]),
                "role": o["role"], "band": o["band"], "education": [str(x) for x in o["education"]],
                "certifications": [str(x) for x in o["certifications"]],
                "quality": {"failed_checks": dq, "coverage": q(o["coverage_chars"], 3),
                            "jobs_excluded": list(o.get("jobs_excluded", []))},
                "upload": {"bytes": u["bytes"], "encoding": u["encoding"], "normalised": list(u["normalised"]),
                           "protected_removed": list(u["protected_removed"])}}

    # ATS Scoring AI (sync)
    def score_ats(self, a):
        rec = getattr(a.J, "ats")(a.ctx)
        a.recs["ats"] = rec
        if rec.status == "blocked":
            raise ZError("ZE-113", "consent gate blocked the ATS stage", "ats")
        if rec.status == "failed":
            self._raise_stage(rec)
        label, policy = rec.label, None
        own = [k["id"] for k in rec.checks if not k["ok"]]
        if label == "reject" and (a.ctx.get("dq") or own):          # Day 57 RM-11 label policy
            policy = f"reject -> review: data-quality checks failed ({', '.join(a.ctx.get('dq', []) + own)})"
            label = "review"
        o, rr = rec.out, rec.round
        return {"score": q(o["score"]), "normalized": q(rr.nrs), "label": label, "label_policy": policy,
                "sub_scores": {k: q(v) for k, v in o["sub_scores"].items()}, "matched": list(o["matched"]),
                "required": list(o["required"]), "missing_params": list(o["missing_params"]),
                "confidence": rr.confidence, "evidence": [str(x) for x in rr.evidence], "engine": "Day 13 ATSScoringEngine"}

    # Screening AI: one answer (sync, real time)
    def understand(self, a, body):
        P = self.S.P
        cleaned, fillers = P.d24.clean_text(body["text"])
        ua = P.understand.understand(f"{a.ctx['c']['id']}-{body['question_id']}", body["question_id"], body["category"],
                                     body["text"], cleaned, body.get("completion", "complete") if body["text"] else "silence_timeout")
        return {"cleaned_text": cleaned, "intent": ua.intent, "completeness": ua.completeness,
                "entities": {k: v for k, v in dict(ua.entities).items()}, "flags": list(ua.vagueness_flags),
                "topic_score": q(ua.topic_score, 3) if isinstance(ua.topic_score, (int, float)) else None,
                "fillers_removed": len(fillers)}

    # Screening AI: the round (sync)
    def screening_round(self, a, answers, scorecard):
        c = a.ctx["c"]
        c["screening"] = dict(answers)
        if scorecard:
            c["human_screening_score"], c["human_screening_note"] = scorecard["score"], scorecard.get("note", "")
        rec = getattr(a.J, "screening")(a.ctx)
        a.recs["screening"] = rec
        if rec.status == "failed":
            self._raise_stage(rec)
        o, rr = rec.out or {}, rec.round
        label = rec.label if isinstance(rec.label, str) else None
        own = [k["id"] for k in rec.checks if not k["ok"]]
        if label == "reject" and (a.ctx.get("dq") or own):
            label = "review"
        return {"route": "ai" if rec.status == "ok" else "human_alternative",
                "score": q(rr.native) if rr else None, "normalized": q(rr.nrs) if rr else None,
                "recommendation": o.get("recommendation") or (rr.recommendation if rr else None), "label": label,
                "answers": len(o.get("answers", [])), "flags": [str(x) for x in o.get("flags", [])],
                "stated_years": o.get("stated_years")}, rr

    # Interview AI: one answer, real time (Day 47)
    def score_answer(self, body):
        sc = self.S.P.scorer47
        try:
            item = sc.item_for(body["question_id"], stage=body.get("stage"), skill=body.get("skill"))
        except (KeyError, IndexError):
            raise ZError("ZE-107", f"unknown question {body['question_id']} / stage", "interview", "question_id") from None
        r = sc.score(body["text"], item)
        return {"grade": r.grade, "quality": q(r.quality, 3), "depth_class": r.depth_class,
                "demonstrated_level": q(r.demonstrated_level), "parameters": {k: v["points"] for k, v in r.parameters.items()},
                "gates": list(r.gates), "misconceptions": len(r.misconceptions), "explanation": list(r.explanation)}

    # Interview AI: rounds (async)
    def interview_rounds(self, a, rounds, recording_ref):
        rec_c = d56.COHORT_BY_ID.get(recording_ref)
        if rec_c is None:
            raise ZError("ZE-109", f"no recorded interview {recording_ref} in the demo store", "interview", "recording_ref")
        for k in ("hr", "truth", "design"):
            a.ctx["c"][k] = copy.deepcopy(rec_c[k])
        out = []
        order = [s for s in ("hr", "technical", "machine_test") if s in rounds]
        if "technical" in order:
            order.append("integrity")
        for s in order:
            rec = getattr(a.J, s)(a.ctx)
            a.recs[s] = rec
            if rec.status == "failed":
                self._raise_stage(rec)
            rr = rec.round
            o = rec.out or {}
            keep = {"hr": ("score", "band", "recommendation", "turns"),
                    "technical": ("band", "demonstrated_level", "technical_score", "band_fit", "recommendation", "alerts"),
                    "machine_test": ("score", "band", "confidence", "tests_executed"),
                    "integrity": ("tag", "risk", "action", "patterns")}[s]
            out.append({"round": s, "status": rec.status,
                        "native": q(rec.native) if isinstance(rec.native, (int, float)) and not isinstance(rec.native, bool) else None,
                        "normalized": q(rr.nrs) if rr else None,
                        "label": rec.label if isinstance(rec.label, str) else None,
                        "confidence": rr.confidence if rr else None,
                        "summary": {k: o[k] for k in keep if k in o}})
        return out

    # Decision AI (sync)
    def decide(self, a):
        rec = a.J.decision(a.ctx)
        a.recs["decision"] = rec
        if rec.status not in ("ok", "fail_safe"):
            if rec.status == "blocked":
                raise ZError("ZE-113", "consent gate blocked the decision stage", "decision")
            self._raise_stage(rec)
        o = rec.out
        stab = None
        if "unified" in a.ctx:
            stab, flips = d57.stability_probe(a.J, a.ctx)
            a.ctx["flips"] = flips
        return {"category": o["category"], "rule": o["rule"], "fit": q(o.get("fit")), "fit_band": o.get("fit_band"),
                "decision_score": q(o.get("decision_score")), "confidence": q(o.get("confidence")),
                "coverage": q(o.get("coverage"), 3) if isinstance(o.get("coverage"), (int, float)) else None,
                "gates": [str(x) for x in o.get("gates", [])], "reason_codes": list(o.get("reason_codes", [])),
                "rounds": {k: q(v) for k, v in (o.get("rounds") or {}).items()},
                "integrity_level": o.get("integrity_level"), "integrity_review": o.get("integrity_review"),
                "first_pass": o.get("first_pass"), "stability": stab,
                "explanation": [str(x) for x in (o.get("lines") or [])][:12],
                "status": o.get("status", "awaiting human confirmation"), "policy": "FRA-1.1 (Day 54) via Day 57 stable release"}


# ---------------------------------------------------------------------------
# 9) The gateway: auth -> limit -> route -> scope -> schema -> idempotency -> handler -> schema -> envelope
# ---------------------------------------------------------------------------
class Req:
    def __init__(self, rid, ep, client=None, tenant=None, scopes=(), params=None, headers=None):
        self.id, self.ep, self.client, self.tenant = rid, ep, client, tenant
        self.scopes, self.params, self.headers = set(scopes), params or {}, headers or {}


class Gateway:
    def __init__(self, system=None, clock=None, seed=SEED):
        if d57 is None:
            raise SetupError(_SETUP_ERROR)
        self.S = system or d57.StableSystem()
        self.clock = clock or SimClock()
        self.rng = random.Random(seed)
        self.db = Database()
        self.tokens = TokenService(self.clock, self.db)
        self.tokens.register_clients()
        self.limiter = RateLimiter(self.clock)
        self.faults = FaultInjector(self.clock, seed)
        self.breakers = {s: CircuitBreaker(s, **p["breaker"]) for s, p in RESILIENCE.items()}
        self.ai = AIServices(self)
        self.vault = None                               # Day 55 SecureVault of the first AI context
        self.secrets = {}                               # secrets manager stand-in (webhook signing secrets)
        self.receivers = {}
        self.seq = 0
        self.latency = collections.defaultdict(list)    # endpoint -> measured ms (wall clock, this machine)
        self.calls = collections.Counter()              # (service, outcome)
        self.trace_on, self.trace = False, []
        self.lock = threading.RLock()
        self.engine_lock = threading.RLock()

    # -- the request pipeline ----------------------------------------------------------------------
    def handle(self, method, path, body=None, headers=None, raw_len=None):
        t0 = time.perf_counter()
        with self.lock:
            self.seq += 1
            seq = self.seq
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        rid = "REQ-" + _sha(f"{seq}|{method}|{path}", 10).upper()
        ep, req, status, out_headers, retry_after = None, None, 500, {}, None
        try:
            ep, params = self._route(method, path.split("?")[0])
            req = Req(rid, ep, params=params, headers=headers)
            size = raw_len if raw_len is not None else (len(canon(body).encode()) if body is not None else 0)
            if size > MAX_BODY_BYTES:
                raise ZError("ZE-111", f"{size} bytes > {MAX_BODY_BYTES}", "api", "body")
            if ep["scopes"]:
                auth = headers.get("authorization", "")
                if not auth.startswith("Bearer "):
                    raise ZError("ZE-401", "Authorization: Bearer <token> required", "auth", "Authorization")
                claims = self.tokens.verify(auth[7:])
                req.client, req.tenant, req.scopes = claims["sub"], claims["tenant"], set(claims["scope"].split())
                ra = self.limiter.take(req.client)
                if ra is not None:
                    retry_after = ra
                    raise ZError("ZE-429", f"{req.client}: over {CLIENTS[req.client]['rate'][0]:g} req/s", "rate")
                if not set(ep["scopes"]) & req.scopes:
                    raise ZError("ZE-403", f"needs {' or '.join(ep['scopes'])}", "auth", "scope")
            if ep["request"]:
                try:
                    canon(body)
                except ValueError:
                    raise ZError("ZE-107", "numbers must be finite (NaN / Infinity are not JSON)", "api", "body") from None
                errs = check(body if body is not None else {}, SCHEMAS[ep["request"]])
                if errs:
                    raise ZError("ZE-107", "; ".join(errs[:3]), "api", errs[0].split(":")[0])
            replay = self._idem_check(req, body)
            if replay:
                status, env = replay
                env = dict(env, request_id=rid, meta=dict(env["meta"], replayed=True))
                out_headers["Idempotent-Replayed"] = "true"
                return self._done(req, ep, status, env, out_headers, t0)
            with self.db.actor(ep["id"]):
                status, data, warnings = getattr(self, "h_" + ep["handler"])(req, body or {})
            errs = check(data, SCHEMAS[ep["response"]])
            if errs:
                raise ZError("ZE-202", "; ".join(errs[:3]), "api")
            env = {"api_version": API_VERSION, "request_id": rid, "status": "accepted" if status == 202 else "ok",
                   "data": data, "errors": [], "warnings": warnings,
                   "meta": {"endpoint": ep["id"], "mode": ep["mode"], "replayed": False}}
            canon(env)
            self._idem_store(req, body, status, env)
            if status == 202 and isinstance(data, dict) and data.get("links"):
                out_headers["Location"] = data["links"][0]["href"]
            return self._done(req, ep, status, env, out_headers, t0)
        except Exception as e:
            err = d57.classify_exception(e, "api")
            if not isinstance(e, ZError):
                err = ZError("ZE-500", f"{type(e).__name__} (incident logged)", "api")
                self.S.incidents.add(None, "api", err, 1, "returned 500", d57._where(e))
            if err.code == "ZE-304":
                retry_after = retry_after or self.breakers[ep["service"]].retry_after(self.clock.now()) if ep else retry_after
            if retry_after is not None:
                out_headers["Retry-After"] = str(max(1, math.ceil(retry_after)))
            if err.http == 401:
                out_headers["WWW-Authenticate"] = 'Bearer realm="zecpath-ai", error="invalid_token"'
            env = {"api_version": API_VERSION, "request_id": rid, "status": "error", "data": None,
                   "errors": [problem(err, rid, retry_after)], "warnings": [],
                   "meta": {"endpoint": ep["id"] if ep else "none", "mode": ep["mode"] if ep else "none", "replayed": False}}
            return self._done(req, ep, err.http, env, out_headers, t0)

    def _done(self, req, ep, status, env, headers, t0):
        ms = (time.perf_counter() - t0) * 1000
        eid = ep["id"] if ep else "none"
        self.latency[eid].append(ms)
        app = (req.params.get("application_id") if req else None) or (
            env["data"].get("application_id") if isinstance(env.get("data"), dict) else None)
        with self.db.actor("gateway"):
            self.db.insert("api_audit", {"seq": self.seq, "request_id": env["request_id"],
                                         "client_id": req.client if req else None, "endpoint": eid, "http_status": status,
                                         "code": env["errors"][0]["code"] if env["errors"] else None,
                                         "application_id": app, "at": self.clock.iso(self.clock.now())})
        headers = dict(headers, **{"X-Request-Id": env["request_id"], "Content-Type": "application/json"})
        if self.trace_on:
            self.trace.append({"t": round(self.clock.now() - EPOCH0, 3), "client": req.client if req else None,
                               "endpoint": eid, "method": ep["method"] if ep else None,
                               "path": ep["path"] if ep else None, "mode": ep["mode"] if ep else None, "status": status,
                               "code": env["errors"][0]["code"] if env["errors"] else None, "application_id": app})
        return status, headers, env

    @staticmethod
    def _route(method, path):
        allowed = []
        for ep in ENDPOINTS:
            m = re.fullmatch(ep["regex"], path)
            if m:
                if ep["method"] == method:
                    return ep, m.groupdict()
                allowed.append(ep["method"])
        if allowed:
            raise ZError("ZE-110", f"{method} not allowed on {path} (allowed: {', '.join(allowed)})", "api")
        raise ZError("ZE-109", f"no route {path}", "api")

    def _idem_check(self, req, body):
        ep = req.ep
        if ep["method"] != "POST" or not ep["idempotency"]:
            return None
        key = req.headers.get("idempotency-key")
        if not key:
            if ep["idempotency"] == "required":
                raise ZError("ZE-107", "Idempotency-Key header required on this endpoint", "api", "Idempotency-Key")
            return None
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{8,80}", key):
            raise ZError("ZE-107", "Idempotency-Key must be 8-80 characters [A-Za-z0-9_.:-]", "api", "Idempotency-Key")
        with self.db.actor("gateway"):
            row = self.db.get("idempotency_keys", client_id=req.client, key=key)
        if not row:
            return None
        if row["body_sha"] != _sha(canon([req.params, body])) or row["endpoint"] != ep["id"]:
            raise ZError("ZE-108", f"key {key} was used with a different request", "api", "Idempotency-Key")
        return row["response"]["status"], row["response"]["env"]

    def _idem_store(self, req, body, status, env):
        key = req.headers.get("idempotency-key")
        if req.ep["method"] != "POST" or not req.ep["idempotency"] or not key:
            return
        with self.db.actor("gateway"):
            self.db.insert("idempotency_keys", {"client_id": req.client, "key": key, "endpoint": req.ep["id"],
                                                "body_sha": _sha(canon([req.params, body])),
                                                "response": {"status": status, "env": env},
                                                "created_at": self.clock.iso(self.clock.now())})

    # -- helpers for handlers ----------------------------------------------------------------------
    def now_iso(self):
        return self.clock.iso(self.clock.now())

    def _app(self, req, app_id):
        row = self.db.get("applications", application_id=app_id)
        if not row or row["tenant"] != req.tenant:      # another tenant's id looks like a missing one
            raise ZError("ZE-109", f"application {app_id} not found", "api", "application_id")
        return row

    def call_ai(self, service, key, fn, attempts=None, timeout_s="policy"):
        """Breaker check, fault hook, timeout, retries with backoff for retryable errors. Sync calls use the
        service's latency timeout; async jobs pass timeout_s=None (they are bounded by the job lease instead)."""
        pol = RESILIENCE[service]
        limit = pol["timeout_s"] if timeout_s == "policy" else timeout_s
        br = self.breakers[service]
        n = attempts or pol["attempts"]
        for attempt in range(1, n + 1):
            if not br.allow(self.clock.now()):
                self.calls[(service, "fast_fail")] += 1
                raise ZError("ZE-304", f"{service} circuit open", service)
            try:
                self.faults.before(service, key)
                t0 = time.perf_counter()
                with self.engine_lock:                  # upstream engines share module state (finding IF-5)
                    out = fn()
                if limit is not None and time.perf_counter() - t0 > limit:
                    raise ZError("ZE-302", f"{service} exceeded {limit} s", service)
                br.record(True, self.clock.now())
                self.calls[(service, "ok" if attempt == 1 else "ok_after_retry")] += 1
                return out
            except Exception as e:
                err = d57.classify_exception(e, service)
                if err.kind in BREAKER_KINDS:
                    br.record(False, self.clock.now())
                self.calls[(service, err.code)] += 1
                if not err.retryable or attempt == n:
                    raise err from None
                self.clock.advance(backoff(attempt, pol["base_s"], pol["cap_s"], self.rng))

    def emit(self, etype, app_id, data):
        eid = _id("EVT", etype, app_id, self.seq, len(data), self.clock.now(), self.rng.random())
        self.db.insert("outbox_events", {"event_id": eid, "type": etype, "application_id": app_id,
                                         "payload": {"event_id": eid, "type": etype, "api_version": API_VERSION,
                                                     "occurred_at": self.now_iso(), "application_id": app_id,
                                                     "data": data},
                                         "created_at": self.now_iso(), "published": 0})
        return eid

    def enqueue(self, kind, app_id, client, payload):
        with self.db.lock:
            open_jobs = self.db.cx.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running','retry_scheduled')"
                                           ).fetchone()[0]
        if open_jobs >= QUEUE_LIMIT:
            raise ZError("ZE-305", f"{open_jobs} open jobs (limit {QUEUE_LIMIT})", "queue")
        jid = _id("JOB", kind, app_id, self.seq, self.clock.now())
        spec = JOB_KINDS[kind]
        self.db.insert("jobs", {"job_id": jid, "kind": kind, "application_id": app_id, "client_id": client,
                                "status": "queued", "attempts": 0, "max_attempts": spec["max_attempts"],
                                "run_at": self.clock.now(), "lease_until": None, "last_error": None, "payload": payload,
                                "result": None, "created_at": self.now_iso(), "updated_at": self.now_iso()})
        return {"job_id": jid, "kind": kind, "status": "queued", "application_id": app_id,
                "links": [{"rel": "status", "href": f"/v1/jobs/{jid}", "method": "GET"}],
                "estimated_seconds": spec["estimated_s"]}

    # -- handlers: (status, data, warnings) ----------------------------------------------------------
    def h_token(self, req, body):
        token, claims = self.tokens.issue(body["client_id"], body["client_secret"], body.get("scope"))
        return 200, {"access_token": token, "token_type": "Bearer", "expires_in": TOKEN_TTL_S,
                     "scope": claims["scope"], "tenant": claims["tenant"]}, []

    def h_health(self, req, body):
        return 200, {"status": "alive", "release": d57.RELEASE, "api": API_VERSION,
                     "ready": bool(self.S.readiness()["ready"])}, []

    def h_submit_resume(self, req, body):
        if ("resume_text" in body) == ("resume_b64" in body):
            raise ZError("ZE-107", "send exactly one of resume_text / resume_b64", "api", "resume_text")
        if body["requisition_id"] not in d56.REQUISITIONS:
            raise ZError("ZE-106", f"requisition {body['requisition_id']} is not open", "api", "requisition_id")
        if not body["consent"].get("P1", True):
            raise ZError("ZE-113", "P1 (processing with AI-assisted assessment) is required", "api", "consent.P1")
        if "resume_b64" in body:
            try:
                raw = base64.b64decode(body["resume_b64"], validate=True)
            except Exception:
                raise ZError("ZE-107", "resume_b64 is not valid base64", "api", "resume_b64") from None
        else:
            raw = body["resume_text"].encode("utf-8")
        app_id = _id("APP", req.tenant, body["candidate_ref"], body["requisition_id"])
        if self.db.get("applications", application_id=app_id):
            raise ZError("ZE-112", f"application {app_id} already exists for this candidate and requisition",
                         "api", "candidate_ref")
        cand = {"id": body["candidate_ref"], "requisition": body["requisition_id"], "file": body["file_name"],
                "consent": dict(body["consent"])}
        a = self.ai.open(app_id, cand)
        a.ctx["psn"] = a.J.gov.ids.psn(cand["id"])
        oid = a.J.gov.vault.put(a.ctx["psn"], "D01", raw, d56.ts(0, 9), requisition=body["requisition_id"],
                                stage="upload", actor="svc-api")
        a.vault_oid = oid
        with self.db.tx():
            self.db.insert("applications", {"application_id": app_id, "tenant": req.tenant, "candidate_ref": cand["id"],
                                            "requisition": body["requisition_id"], "status": "received",
                                            "client_id": req.client, "created_at": self.now_iso(), "updated_at": self.now_iso()})
            self.db.insert("resumes", {"application_id": app_id, "object_id": oid, "sha256_16": _sha(raw), "bytes": len(raw),
                                       "file_name": body["file_name"], "consent": body["consent"], "encoding": None,
                                       "created_at": self.now_iso()})
            job = self.enqueue("resume.process", app_id, req.client, {"object_id": oid})
        return 202, job, []

    def h_get_profile(self, req, body):
        app = self._app(req, req.params["application_id"])
        row = self.db.get("parsed_profiles", application_id=app["application_id"])
        if not row:
            raise ZError("ZE-112", f"resume not parsed yet (status {app['status']}); wait for resume.parsed",
                         "api", "application_id")
        res = self.db.get("resumes", application_id=app["application_id"])
        prof = dict(row["profile"])
        prof["upload"] = dict(prof["upload"], object_id=res["object_id"])
        return 200, prof, []

    def h_get_job(self, req, body):
        job = self.db.get("jobs", job_id=req.params["job_id"])
        if not job or (job["client_id"] != req.client and "ops:admin" not in req.scopes):
            raise ZError("ZE-109", f"job {req.params['job_id']} not found", "api", "job_id")
        return 200, self._job_view(job), []

    def _job_view(self, job):
        nxt = self.clock.iso(job["run_at"]) if job["status"] == "retry_scheduled" else None
        return {"job_id": job["job_id"], "kind": job["kind"], "status": job["status"],
                "application_id": job["application_id"], "attempts": job["attempts"], "max_attempts": job["max_attempts"],
                "next_attempt_at": nxt, "last_error": job["last_error"], "result": job["result"],
                "links": [{"rel": "self", "href": f"/v1/jobs/{job['job_id']}", "method": "GET"}]}

    def h_replay_job(self, req, body):
        job = self.db.get("jobs", job_id=req.params["job_id"])
        if not job:
            raise ZError("ZE-109", f"job {req.params['job_id']} not found", "api", "job_id")
        if job["status"] not in ("failed", "dead_lettered"):
            raise ZError("ZE-112", f"job is {job['status']}; only failed / dead-lettered jobs can be replayed", "api")
        self.db.update("jobs", {"job_id": job["job_id"]}, {"status": "queued", "attempts": 0, "run_at": self.clock.now(),
                                                            "lease_until": None, "updated_at": self.now_iso()})
        spec = JOB_KINDS[job["kind"]]
        return 202, {"job_id": job["job_id"], "kind": job["kind"], "status": "queued",
                     "application_id": job["application_id"],
                     "links": [{"rel": "status", "href": f"/v1/jobs/{job['job_id']}", "method": "GET"}],
                     "estimated_seconds": spec["estimated_s"]}, []

    def h_score_ats(self, req, body):
        app = self._app(req, body["application_id"])
        if app["status"] in ("received", "failed"):
            raise ZError("ZE-112", f"resume not parsed (status {app['status']}); wait for resume.parsed", "api",
                         "application_id")
        stored = self.db.get("ats_scores", application_id=app["application_id"])
        if stored and not body.get("rescore"):
            return 200, stored["payload"], [{"code": "stored", "message": "ATS score already computed; send rescore=true"}]
        a = self.ai.get(app["application_id"])
        res = self.call_ai("ats_scoring", app["application_id"], lambda: self.ai.score_ats(a))
        data = dict(res, application_id=app["application_id"])
        rr = a.recs["ats"].round
        with self.db.tx():
            self.db.upsert("ats_scores", {"application_id": app["application_id"], "score": data["score"],
                                          "label": data["label"], "payload": data, "created_at": self.now_iso()})
            self._store_round(app["application_id"], "ats", rr, data["label"])
            self.db.update("applications", {"application_id": app["application_id"]},
                           {"status": "ats_scored", "updated_at": self.now_iso()})
            self.emit("ats.scored", app["application_id"], {"score": data["score"], "label": data["label"]})
        return 200, data, []

    def _store_round(self, app_id, rid, rr, label):
        d = rr.to_dict()
        self.db.upsert("round_scores", {"application_id": app_id, "round": rid, "native": q(rr.native)
                                        if isinstance(rr.native, (int, float)) else None, "normalized": q(rr.nrs),
                                        "label": label, "payload": {k: d[k] for k in ("name", "native", "normalized", "sd",
                                                                                       "confidence", "flags", "source")},
                                        "created_at": self.now_iso()})

    def h_get_ats(self, req, body):
        app = self._app(req, req.params["application_id"])
        row = self.db.get("ats_scores", application_id=app["application_id"])
        if not row:
            raise ZError("ZE-109", "no ATS score yet", "api", "application_id")
        return 200, row["payload"], []

    def h_screening_answer(self, req, body):
        app = self._app(req, req.params["application_id"])
        if app["status"] in ("received", "failed"):
            raise ZError("ZE-112", "resume not parsed yet", "api", "application_id")
        a = self.ai.get(app["application_id"])
        g = self.ai.consent(a, "screening")
        if g["route"] != "ai":
            raise ZError("ZE-113", f"AI screening route is '{g['route']}': {g.get('alternative') or 'blocked'}",
                         "screening", "consent.P2")
        res = self.call_ai("screening", app["application_id"], lambda: self.ai.understand(a, body))
        oid = a.J.gov.vault.put(a.ctx["psn"], "D04", body["text"].encode("utf-8"), d56.ts(2, 10),
                                requisition=app["requisition"], stage="screening", actor="svc-api", log=False)
        self.db.upsert("screening_answers", {"application_id": app["application_id"], "question_id": body["question_id"],
                                             "category": body["category"], "object_id": oid, "payload": res,
                                             "created_at": self.now_iso()})
        return 200, dict(res, application_id=app["application_id"], question_id=body["question_id"]), []

    def h_screening_complete(self, req, body):
        app = self._app(req, req.params["application_id"])
        if app["status"] in ("received", "failed"):
            raise ZError("ZE-112", "resume not parsed yet", "api", "application_id")
        a = self.ai.get(app["application_id"])
        g = self.ai.consent(a, "screening")
        rows = self.db.all("screening_answers", application_id=app["application_id"])
        scorecard = body.get("human_scorecard")
        if g["route"] == "human_alternative" and not scorecard:
            raise ZError("ZE-107", "candidate declined the AI call (P2): send the recruiter's human_scorecard",
                         "api", "human_scorecard")
        if g["route"] == "ai" and not rows:
            raise ZError("ZE-112", "no screening answers recorded", "api", "application_id")
        answers = {r["question_id"]: a.J.gov.vault.read(r["object_id"]).decode("utf-8") for r in rows}
        res, rr = self.call_ai("screening", app["application_id"],
                               lambda: self.ai.screening_round(a, answers, scorecard if g["route"] != "ai" else None))
        data = dict(res, application_id=app["application_id"])
        with self.db.tx():
            self.db.upsert("screening_results", {"application_id": app["application_id"], "route": data["route"],
                                                 "payload": data, "created_at": self.now_iso()})
            if rr is not None:
                self._store_round(app["application_id"], "screening", rr, data["label"])
            self.db.update("applications", {"application_id": app["application_id"]},
                           {"status": "screened", "updated_at": self.now_iso()})
            self.emit("screening.completed", app["application_id"],
                      {"route": data["route"], "score": data["score"], "recommendation": data["recommendation"]})
        return 200, data, []

    def h_open_session(self, req, body):
        app = self._app(req, body["application_id"])
        if app["status"] in ("received", "failed"):
            raise ZError("ZE-112", "resume not parsed yet", "api", "application_id")
        sid = _id("ISS", app["application_id"], body["kind"], self.seq)
        self.db.insert("interview_sessions", {"session_id": sid, "application_id": app["application_id"],
                                              "kind": body["kind"], "status": "open", "created_at": self.now_iso()})
        return 201, {"session_id": sid, "application_id": app["application_id"], "kind": body["kind"], "status": "open",
                     "links": [{"rel": "answers", "href": f"/v1/interviews/sessions/{sid}/answers", "method": "POST"}]}, []

    def h_score_answer(self, req, body):
        sess = self.db.get("interview_sessions", session_id=req.params["session_id"])
        if not sess:
            raise ZError("ZE-109", f"session {req.params['session_id']} not found", "api", "session_id")
        app = self.db.get("applications", application_id=sess["application_id"])
        if app["tenant"] != req.tenant:
            raise ZError("ZE-109", f"session {req.params['session_id']} not found", "api", "session_id")
        if sess["status"] != "open":
            raise ZError("ZE-112", "session is closed", "api", "session_id")
        prev = self.db.all("interview_answer_scores", session_id=sess["session_id"], order="seq")
        seq = len(prev) + 1
        a = self.ai.get(sess["application_id"])
        oid = a.J.gov.vault.put(a.ctx["psn"], "D06", body["text"].encode("utf-8"), d56.ts(8, 10),
                                stage="technical", actor="svc-api", log=False)
        job_id, warnings = None, []
        try:
            res = self.call_ai("interview", sess["session_id"], lambda: self.ai.score_answer(body))
            mode = "realtime"
        except ZError as e:
            if e.kind not in ("transient", "dependency"):
                raise
            mode = "deferred"                           # graceful degradation: score it async, the interview goes on
            job_id = self.enqueue("interview.answer", sess["application_id"], req.client,
                                  {"session_id": sess["session_id"], "seq": seq, "request": dict(body, text=None),
                                   "object_id": oid})["job_id"]
            res = {"grade": None, "quality": None, "depth_class": None, "demonstrated_level": None, "parameters": None,
                   "gates": [], "misconceptions": 0, "explanation": []}
            warnings.append({"code": e.code, "message": "scorer unavailable: the answer is scored asynchronously "
                                                        "(event interview.answer_scored)"})
        self.db.insert("interview_answer_scores", {"session_id": sess["session_id"], "seq": seq,
                                                   "question_id": body["question_id"], "mode": mode, "object_id": oid,
                                                   "payload": res, "created_at": self.now_iso()})
        levels = [p["payload"]["demonstrated_level"] for p in prev if p["payload"].get("demonstrated_level") is not None]
        if res["demonstrated_level"] is not None:
            levels.append(res["demonstrated_level"])
        data = dict(res, session_id=sess["session_id"], seq=seq, question_id=body["question_id"], mode=mode,
                    running={"answers_scored": len(levels), "mean_level": q(sum(levels) / len(levels)) if levels else None},
                    job_id=job_id)
        return 200, data, warnings

    def h_submit_rounds(self, req, body):
        app = self._app(req, req.params["application_id"])
        if app["status"] in ("received", "failed"):
            raise ZError("ZE-112", "resume not parsed yet", "api", "application_id")
        job = self.enqueue("interview.rounds", app["application_id"], req.client,
                           {"rounds": body["rounds"], "recording_ref": body["recording_ref"]})
        return 202, job, []

    def h_get_rounds(self, req, body):
        app = self._app(req, req.params["application_id"])
        rows = self.db.all("round_scores", application_id=app["application_id"], order="round")
        return 200, {"application_id": app["application_id"],
                     "rounds": [{"round": r["round"], "status": "completed", "native": r["native"],
                                 "normalized": r["normalized"], "label": r["label"],
                                 "confidence": r["payload"].get("confidence"),
                                 "summary": {"name": r["payload"].get("name"), "source": r["payload"].get("source")}}
                                for r in rows]}, []

    def h_decide(self, req, body):
        app = self._app(req, body["application_id"])
        if app["status"] in ("received", "failed"):
            raise ZError("ZE-112", "resume not parsed yet", "api", "application_id")
        stored = self.db.get("decisions", application_id=app["application_id"])
        if stored and not body.get("refresh"):
            return 200, stored["payload"], [{"code": "stored", "message": "decision already made; send refresh=true"}]
        if not self.db.all("round_scores", application_id=app["application_id"]):
            raise ZError("ZE-112", "no round scores yet", "api", "application_id")
        a = self.ai.get(app["application_id"])
        res = self.call_ai("decision", app["application_id"], lambda: self.ai.decide(a))
        did = _id("DEC", app["application_id"], self.seq)
        data = dict(res, decision_id=did, application_id=app["application_id"])
        with self.db.tx():
            self.db.upsert("decisions", {"application_id": app["application_id"], "decision_id": did,
                                         "category": data["category"], "rule": data["rule"], "fit": data["fit"],
                                         "status": data["status"], "payload": data, "created_at": self.now_iso(),
                                         "updated_at": self.now_iso()})
            self.db.update("applications", {"application_id": app["application_id"]},
                           {"status": "decided", "updated_at": self.now_iso()})
            self.emit("decision.recommended", app["application_id"],
                      {"decision_id": did, "category": data["category"], "rule": data["rule"],
                       "status": data["status"]})
        return 201, data, []

    def h_get_decision(self, req, body):
        app = self._app(req, req.params["application_id"])
        row = self.db.get("decisions", application_id=app["application_id"])
        if not row:
            raise ZError("ZE-109", "no decision yet", "api", "application_id")
        return 200, row["payload"], []

    def h_review_decision(self, req, body):
        app = self._app(req, req.params["application_id"])
        row = self.db.get("decisions", application_id=app["application_id"])
        if not row:
            raise ZError("ZE-112", "no decision to review", "api", "application_id")
        if row["status"] == "final":
            raise ZError("ZE-112", "decision is already final", "api", "application_id")
        ai_cat = row["category"]
        if body["action"] == "override":
            if not body.get("final_category") or body["final_category"] == ai_cat:
                raise ZError("ZE-107", "override needs a final_category different from the AI's", "api", "final_category")
            if len(body.get("note", "")) < 20:
                raise ZError("ZE-107", "override needs a reason (note >= 20 characters)", "api", "note")
            final = body["final_category"]
        else:
            final = ai_cat
        rid = _id("REV", app["application_id"], body["reviewer"], self.seq)
        with self.db.tx():
            self.db.insert("decision_reviews", {"review_id": rid, "application_id": app["application_id"],
                                                "reviewer": body["reviewer"], "action": body["action"],
                                                "final_category": final, "payload": {"note": body.get("note", "")},
                                                "created_at": self.now_iso()})
            payload = dict(row["payload"], status="final")
            self.db.update("decisions", {"application_id": app["application_id"]},
                           {"status": "final", "payload": payload, "updated_at": self.now_iso()})
            self.emit("decision.finalized", app["application_id"],
                      {"decision_id": row["decision_id"], "ai_category": ai_cat, "final_category": final,
                       "action": body["action"]})
        return 200, {"decision_id": row["decision_id"], "application_id": app["application_id"], "ai_category": ai_cat,
                     "final_category": final, "action": body["action"], "status": "final",
                     "reviewed_by": body["reviewer"]}, []

    def h_subscribe(self, req, body):
        sid = _id("SUB", req.client, body["url"], self.seq)
        secret = "whsec_" + _sha(sid + "|webhook-secret", 32)
        self.secrets[sid] = secret
        self.db.insert("webhook_subscriptions", {"sub_id": sid, "client_id": req.client, "tenant": req.tenant,
                                                 "url": body["url"], "events": body["events"],
                                                 "secret_ref": "sm://webhooks/" + sid, "created_at": self.now_iso()})
        return 201, {"subscription_id": sid, "url": body["url"], "events": body["events"], "secret": secret,
                     "signature": "Zecpath-Signature: t=<unix>,v1=hex(HMAC-SHA256(secret, t + '.' + body))"}, []

    # -- worker: async jobs ------------------------------------------------------------------------
    def claim(self):
        now = self.clock.now()
        with self.db.actor("worker"), self.db.lock:
            for job in self.db.all("jobs", order="run_at"):
                due = job["status"] in ("queued", "retry_scheduled") and job["run_at"] <= now
                expired = job["status"] == "running" and job["lease_until"] is not None and job["lease_until"] <= now
                if due or expired:
                    spec = JOB_KINDS[job["kind"]]
                    self.db.update("jobs", {"job_id": job["job_id"]},
                                   {"status": "running", "attempts": job["attempts"] + 1,
                                    "lease_until": now + LEASE_FACTOR * spec["timeout_s"], "updated_at": self.now_iso()})
                    job.update(status="running", attempts=job["attempts"] + 1)
                    return job
        return None

    def run_job(self, job):
        spec = JOB_KINDS[job["kind"]]
        try:
            with self.db.actor("JOB:" + job["kind"]):
                result = self.call_ai(spec["service"], job["application_id"],
                                      lambda: getattr(self, "j_" + job["kind"].replace(".", "_"))(job), attempts=1,
                                      timeout_s=None)
            with self.db.actor("worker"):
                self.db.update("jobs", {"job_id": job["job_id"]}, {"status": "succeeded", "result": result,
                                                                    "lease_until": None, "last_error": None,
                                                                    "updated_at": self.now_iso()})
            return "succeeded"
        except Exception as e:
            err = d57.classify_exception(e, job["kind"])
            p = problem(err, job["job_id"])
            with self.db.actor("worker"), self.db.tx():
                if err.retryable and job["attempts"] < job["max_attempts"]:
                    wait = backoff(job["attempts"], spec["base_s"], spec["cap_s"],
                                   random.Random(f"{job['job_id']}|{job['attempts']}"))
                    self.db.update("jobs", {"job_id": job["job_id"]},
                                   {"status": "retry_scheduled", "run_at": self.clock.now() + wait, "lease_until": None,
                                    "last_error": p, "updated_at": self.now_iso()})
                    return "retry_scheduled"
                state = "dead_lettered" if err.retryable else "failed"
                self.db.update("jobs", {"job_id": job["job_id"]}, {"status": state, "lease_until": None, "last_error": p,
                                                                    "updated_at": self.now_iso()})
                self.emit("job.dead_lettered" if state == "dead_lettered" else "job.failed", job["application_id"],
                          {"job_id": job["job_id"], "kind": job["kind"], "code": err.code})
                if job["kind"] == "resume.process":
                    self.db.update("applications", {"application_id": job["application_id"]},
                                   {"status": "failed", "updated_at": self.now_iso()})
                    self.emit("resume.failed", job["application_id"], {"job_id": job["job_id"], "code": err.code})
                return state

    def drain(self, max_jobs=10000, deliver=True):
        """Run every due job; when nothing is due, jump the clock to the next scheduled retry."""
        done = collections.Counter()
        for _ in range(max_jobs):
            job = self.claim()
            if job is None:
                with self.db.lock:
                    nxt = self.db.cx.execute("SELECT MIN(run_at) FROM jobs WHERE status IN ('queued','retry_scheduled')"
                                             ).fetchone()[0]
                if nxt is None:
                    break
                self.clock.advance(nxt - self.clock.now() + 0.001)
                continue
            done[self.run_job(job)] += 1
        if deliver:
            self.deliver()
        return dict(done)

    def j_resume_process(self, job):
        app_id = job["application_id"]
        a = self.ai.get(app_id)
        app = self.db.get("applications", application_id=app_id)
        res = self.db.get("resumes", application_id=app_id)
        raw = a.J.gov.vault.read(res["object_id"])
        prof = self.ai.parse_resume(a, raw)
        prof = dict(prof, application_id=app_id, requisition_id=app["requisition"], status="parsed",
                    parser=f"{d57.RELEASE} (Days 8-11, 46)")
        prof["upload"] = dict(prof["upload"], object_id=res["object_id"])
        prof["profile_sha"] = _sha(canon({k: v for k, v in prof.items() if k != "profile_sha"}))
        with self.db.tx():
            self.db.upsert("parsed_profiles", {"application_id": app_id, "profile": prof, "profile_sha": prof["profile_sha"],
                                               "parser": prof["parser"], "created_at": self.now_iso()})
            self.db.update("resumes", {"application_id": app_id}, {"encoding": prof["upload"]["encoding"]})
            self.db.update("applications", {"application_id": app_id}, {"status": "parsed", "updated_at": self.now_iso()})
            self.emit("resume.parsed", app_id, {"job_id": job["job_id"], "skills": len(prof["skills"]),
                                                "role": prof["role"], "band": prof["band"],
                                                "profile_sha": prof["profile_sha"]})
        return {"application_id": app_id, "profile_sha": prof["profile_sha"], "skills": len(prof["skills"])}

    def j_interview_rounds(self, job):
        app_id = job["application_id"]
        app = self.db.get("applications", application_id=app_id)
        a = self.ai.get(app_id)
        rounds = self.ai.interview_rounds(a, job["payload"]["rounds"], job["payload"]["recording_ref"])
        with self.db.tx():
            for r in rounds:
                rec = a.recs[r["round"]]
                if rec.round is not None:
                    self._store_round(app_id, r["round"], rec.round, r["label"])
                elif r["round"] == "integrity" and rec.status == "ok":
                    self.db.upsert("round_scores", {"application_id": app_id, "round": "integrity", "native": r["native"],
                                                    "normalized": None, "label": r["label"],
                                                    "payload": {"name": "Integrity (context, Day 49)", "native": r["native"],
                                                                "confidence": None, "source": {"day": 49}},
                                                    "created_at": self.now_iso()})
            self.db.update("applications", {"application_id": app_id}, {"status": "interviewed",
                                                                         "updated_at": self.now_iso()})
            self.emit("interview.completed", app_id, {"job_id": job["job_id"], "requisition": app["requisition"],
                                                      "rounds": {r["round"]: r["status"] for r in rounds}})
        return {"application_id": app_id, "rounds": rounds}

    def j_interview_answer(self, job):
        p = job["payload"]
        a = self.ai.get(job["application_id"])
        body = dict(p["request"], text=a.J.gov.vault.read(p["object_id"]).decode("utf-8"))
        res = self.ai.score_answer(body)
        with self.db.tx():
            self.db.update("interview_answer_scores", {"session_id": p["session_id"], "seq": p["seq"]},
                           {"payload": res, "mode": "deferred_scored"})
            self.emit("interview.answer_scored", job["application_id"],
                      {"session_id": p["session_id"], "seq": p["seq"], "grade": res["grade"]})
        return {"session_id": p["session_id"], "seq": p["seq"], "grade": res["grade"]}

    # -- event delivery: outbox -> signed webhooks (at least once, retries, dead letters) -------------
    def deliver(self, max_rounds=50):
        stats = collections.Counter()
        for _ in range(max_rounds):
            now = self.clock.now()
            with self.db.actor("webhooks"):
                for ev in self.db.all("outbox_events", published=0, order="created_at"):
                    for sub in self.db.all("webhook_subscriptions"):
                        if ev["type"] in sub["events"] and self._sub_sees(sub, ev):
                            self.db.insert("webhook_deliveries", {"delivery_id": _id("DLV", sub["sub_id"], ev["event_id"]),
                                                                  "sub_id": sub["sub_id"], "event_id": ev["event_id"],
                                                                  "attempt": 0, "status": "pending", "http_status": None,
                                                                  "next_at": now, "updated_at": self.now_iso()})
                    self.db.update("outbox_events", {"event_id": ev["event_id"]}, {"published": 1})
                due = [d for d in self.db.all("webhook_deliveries", status="pending") if d["next_at"] <= now]
                for d in due:
                    sub = self.db.get("webhook_subscriptions", sub_id=d["sub_id"])
                    ev = self.db.get("outbox_events", event_id=d["event_id"])
                    body = canon(ev["payload"])
                    hdr = {"Zecpath-Signature": sign_webhook(self.secrets[sub["sub_id"]], now, body),
                           "Zecpath-Event": ev["type"], "Zecpath-Delivery": d["delivery_id"]}
                    rcv = self.receivers.get(sub["url"])
                    code = rcv.receive(hdr, body) if rcv else 404
                    attempt = d["attempt"] + 1
                    if 200 <= code < 300:
                        st, nxt = "delivered", None
                    elif attempt >= len(WEBHOOK_SCHEDULE_S):
                        st, nxt = "dead_lettered", None
                    else:
                        st, nxt = "pending", now + WEBHOOK_SCHEDULE_S[attempt]
                    stats[st if st != "pending" else "retry_scheduled"] += 1
                    self.db.update("webhook_deliveries", {"delivery_id": d["delivery_id"]},
                                   {"attempt": attempt, "status": st, "http_status": code, "next_at": nxt,
                                    "updated_at": self.now_iso()})
                pending = [d["next_at"] for d in self.db.all("webhook_deliveries", status="pending")]
            if not pending:
                break
            self.clock.advance(max(0.0, min(pending) - self.clock.now()) + 0.001)
        return dict(stats)

    def _sub_sees(self, sub, ev):
        if ev["application_id"] is None:
            return True
        app = self.db.get("applications", application_id=ev["application_id"])
        return app is not None and app["tenant"] == sub["tenant"]


# ---------------------------------------------------------------------------
# 10) Backend clients: token, call helper (what the Zecpath backend services do)
# ---------------------------------------------------------------------------
class Client:
    def __init__(self, gw, client_id):
        self.gw, self.id = gw, client_id
        self.token = None
        self.n = 0

    def login(self, scope=None):
        st, _, env = self.gw.handle("POST", "/v1/oauth/token", {"grant_type": "client_credentials", "client_id": self.id,
                                                               "client_secret": demo_secret(self.id),
                                                               **({"scope": scope} if scope else {})})
        if st != 200:
            raise RuntimeError(f"login {self.id}: {env['errors']}")
        self.token = env["data"]["access_token"]
        return self

    def call(self, method, path, body=None, key=None, headers=None):
        h = {"Authorization": f"Bearer {self.token}"}
        if key:
            h["Idempotency-Key"] = key
        h.update(headers or {})
        st, hd, env = self.gw.handle(method, path, body, h)
        if st == 401 and env["errors"][0]["code"] == "ZE-402":       # expired -> one refresh, one retry
            self.login()
            h["Authorization"] = f"Bearer {self.token}"
            st, hd, env = self.gw.handle(method, path, body, h)
        return st, hd, env


def subscribe(gw, client, name, events, fail_first=()):
    rcv = WebhookReceiver(name, gw.clock, fail_first)
    url = f"inproc://{name}/events"
    gw.receivers[url] = rcv
    st, _, env = client.call("POST", "/v1/webhooks", {"url": url, "events": events})
    assert st == 201, env
    rcv.secret = env["data"]["secret"]
    return rcv


# ---------------------------------------------------------------------------
# 11) Integration run: the 11 cohort candidates through the API, compared with the Day 57 journey
# ---------------------------------------------------------------------------
def run_cohort(gw, cohort=None, faults=True, review=True):
    cohort = cohort or d56.COHORT
    portal, ivs = Client(gw, "candidate-portal").login(), Client(gw, "interview-service").login()
    orch, rec = Client(gw, "orchestrator").login(), Client(gw, "recruiter-console").login()
    ats = Client(gw, "ats-connector").login()
    ids = {c["id"]: _id("APP", "zecpath", c["id"], c["requisition"]) for c in cohort}
    flaky = [ids["E05"]] if faults and "E05" in ids else []
    orch_rx = subscribe(gw, orch, "orchestrator", EVENT_TYPES)
    ats_rx = subscribe(gw, ats, "ats-connector", ["decision.recommended", "decision.finalized"])
    if faults:
        if "E03" in ids:
            gw.faults.plan("resume_parsing", 2, key=ids["E03"])    # job retried twice, succeeds on attempt 3
        if "E06" in ids:
            gw.faults.plan("ats_scoring", 1, key=ids["E06"])       # sync call retried inside the request
    rows, jobs = {}, {}
    st, _, env = gw.handle("GET", "/v1/health")
    if st != 200 or not env["data"]["ready"]:
        raise RuntimeError(f"platform not ready: {env}")
    # 1) candidate portal submits every resume (async: 202 + job)
    for c in cohort:
        gw.clock.advance(0.5)                           # clients pace their calls (rate limits)
        body = {"candidate_ref": c["id"], "requisition_id": c["requisition"], "file_name": c["file"],
                "resume_text": c["resume"], "consent": dict({"P1": True, "P2": True, "P3": True, "P4": True},
                                                            **c.get("consent", {}))}
        st, hd, env = portal.call("POST", "/v1/resumes", body, key=f"resume-{c['id']}-{c['requisition']}")
        rows[c["id"]] = {"candidate": c["id"], "requisition": c["requisition"], "application_id": ids[c["id"]],
                         "submit": st, "calls": 1}
        jobs[c["id"]] = env["data"]["job_id"]
        if c["id"] == cohort[0]["id"]:                  # a network retry of the same POST is replayed, not re-run
            st2, hd2, env2 = portal.call("POST", "/v1/resumes", body, key=f"resume-{c['id']}-{c['requisition']}")
            rows[c["id"]]["replay"] = {"status": st2, "same_job": env2["data"]["job_id"] == jobs[c["id"]],
                                       "header": hd2.get("Idempotent-Replayed")}
    stats = gw.drain(deliver=False)
    for ev in gw.db.all("outbox_events", published=0):   # E05: the first webhook delivery to the orchestrator fails
        if ev["application_id"] in flaky and ev["type"] == "resume.parsed":
            orch_rx.fail_first[ev["event_id"]] = 1
    wh1 = gw.deliver()
    # 2) orchestrator reacts to resume.parsed -> ATS score (sync)
    parsed = {e["application_id"] for e in orch_rx.events if e["type"] == "resume.parsed"}
    for c in cohort:
        gw.clock.advance(0.5)                           # clients pace their calls (rate limits)
        r = rows[c["id"]]
        st, _, env = portal.call("GET", f"/v1/jobs/{jobs[c['id']]}")
        r["job"] = {k: env["data"][k] for k in ("status", "attempts")}
        if r["application_id"] not in parsed:
            continue
        st, _, env = orch.call("POST", "/v1/ats/scores", {"application_id": r["application_id"]})
        r["ats"] = {"status": st, "score": env["data"]["score"] if st == 200 else None,
                    "label": env["data"]["label"] if st == 200 else None}
        r["calls"] += 3
    # 3) voice bot: answers in real time, then the round (sync)
    for c in cohort:
        gw.clock.advance(0.5)                           # clients pace their calls (rate limits)
        r = rows[c["id"]]
        app = r["application_id"]
        answered = 0
        for qid, cat, _ in d56.SCREENING_SCRIPT:
            st, _, env = ivs.call("POST", f"/v1/screening/{app}/answers",
                                  {"question_id": qid, "category": cat, "text": c["screening"].get(qid, ""),
                                   "completion": "complete" if c["screening"].get(qid) else "silence_timeout"})
            r["calls"] += 1
            if st == 403:
                r["screening_answers"] = f"403 {env['errors'][0]['code']} (consent route)"
                break
            answered += st == 200
        body = {}
        if c.get("consent", {}).get("P2") is False:
            body = {"human_scorecard": {"score": float(c["human_screening_score"]), "note": c["human_screening_note"],
                                        "recruiter": "recruiter (consent route)"}}
        st, _, env = ivs.call("POST", f"/v1/screening/{app}/complete", body)
        r["calls"] += 1
        r["screening"] = {"status": st, "route": env["data"]["route"] if st == 200 else None,
                          "score": env["data"]["score"] if st == 200 else None, "answers_scored": answered}
    # 4) interview room: rounds (async), then events
    for c in cohort:
        gw.clock.advance(0.5)                           # clients pace their calls (rate limits)
        st, _, env = ivs.call("POST", f"/v1/interviews/{rows[c['id']]['application_id']}/rounds",
                              {"rounds": ["hr", "technical", "machine_test"], "recording_ref": c["id"]})
        rows[c["id"]]["calls"] += 1
        rows[c["id"]]["rounds_job"] = env["data"]["job_id"] if st == 202 else None
    stats2 = gw.drain()
    done = {e["application_id"] for e in orch_rx.events if e["type"] == "interview.completed"}
    # 5) orchestrator: decision on interview.completed (sync); recruiter confirms
    for c in cohort:
        gw.clock.advance(0.5)                           # clients pace their calls (rate limits)
        r = rows[c["id"]]
        if r["application_id"] not in done:
            continue
        st, _, env = orch.call("POST", "/v1/decisions", {"application_id": r["application_id"]})
        r["calls"] += 1
        r["decision"] = {k: env["data"][k] for k in ("decision_id", "category", "rule", "fit", "decision_score",
                                                     "confidence", "stability", "status")} if st == 201 else {"error": st}
        if review and st == 201:
            st2, _, env2 = rec.call("POST", f"/v1/decisions/{r['application_id']}/review",
                                    {"action": "confirm", "reviewer": "hiring manager (demo)"},
                                    key=f"review-{r['application_id']}")
            r["calls"] += 1
            r["review"] = {"status": st2, "final": env2["data"]["final_category"] if st2 == 200 else None}
        reads = [rec.call("GET", f"/v1/resumes/{r['application_id']}"), rec.call("GET", f"/v1/ats/scores/{r['application_id']}"),
                 rec.call("GET", f"/v1/interviews/{r['application_id']}/rounds")]
        r["calls"] += 3
        r["recruiter_reads"] = [x[0] for x in reads]
    wh2 = gw.deliver()
    return {"rows": rows, "jobs": {"phase1": stats, "phase2": stats2},
            "webhooks": {"orchestrator_events": len(orch_rx.events), "ats_connector_events": len(ats_rx.events),
                         "orchestrator_rejected": list(orch_rx.rejected), "delivery_phase1": wh1, "delivery_phase2": wh2,
                         "deliveries": dict(collections.Counter(d["status"] for d in gw.db.all("webhook_deliveries"))),
                         "redelivered": sum(1 for d in gw.db.all("webhook_deliveries") if d["attempt"] > 1)},
            "receivers": {"orchestrator": orch_rx, "ats-connector": ats_rx}}


def direct_decisions(system, cohort=None):
    """The Day 57 in-process journey for the same candidates (the reference the API must reproduce)."""
    out = {}
    for c in cohort or d56.COHORT:
        J = system.journey()
        j = J.run(copy.deepcopy(c))
        stab, _ = d57.stability_probe(J, j["ctx"])
        r = d57.result_of(j, stab)
        dd = r["decision"] or {}
        out[c["id"]] = {k: dd.get(k) for k in ("category", "rule", "fit", "decision_score", "confidence", "stability")}
    return out


def parity(rows, direct):
    out = []
    for cid, ref in direct.items():
        got = rows[cid].get("decision", {})
        same = all(got.get(k) == ref.get(k) for k in ("category", "rule", "fit", "decision_score", "confidence", "stability"))
        out.append({"candidate": cid, "api": {k: got.get(k) for k in ref}, "direct": ref, "identical": same})
    return out


# ---------------------------------------------------------------------------
# 12) Tests: security, failure handling, contracts, the map, real-time scoring
# ---------------------------------------------------------------------------
def security_tests(gw):
    T = []

    def t(tid, name, expect, got, detail=""):
        T.append({"id": tid, "test": name, "expected": expect, "got": got, "passed": expect == got, "detail": detail})

    def code(env):
        return env["errors"][0]["code"] if env["errors"] else None

    portal, rec = Client(gw, "candidate-portal").login(), Client(gw, "recruiter-console").login()
    acme = Client(gw, "acme-ats-connector").login()
    app = next(r["application_id"] for r in gw.db.all("applications") if r["tenant"] == "zecpath")
    st, _, env = gw.handle("GET", f"/v1/decisions/{app}")
    t("S01", "no token", "401 ZE-401", f"{st} {code(env)}")
    good = rec.token
    h, p, s = good.split(".")
    tampered = h + "." + b64u(canon(dict(json.loads(b64u_dec(p)), scope="ops:admin decision:review")).encode()) + "." + s
    st, _, env = gw.handle("GET", f"/v1/decisions/{app}", None, {"Authorization": "Bearer " + tampered})
    t("S02", "payload edited (scope escalation), old signature", "401 ZE-401", f"{st} {code(env)}")
    claims = json.loads(b64u_dec(p))
    st, _, env = gw.handle("GET", f"/v1/decisions/{app}", None,
                           {"Authorization": "Bearer " + gw.tokens.sign(claims, alg="none")})
    t("S03", "alg = none", "401 ZE-401", f"{st} {code(env)}")
    st, _, env = gw.handle("GET", f"/v1/decisions/{app}", None,
                           {"Authorization": "Bearer " + gw.tokens.sign(dict(claims, aud="another-api"))})
    t("S04", "token for another audience", "401 ZE-401", f"{st} {code(env)}")
    st, _, env = gw.handle("GET", f"/v1/decisions/{app}", None,
                           {"Authorization": "Bearer " + gw.tokens.sign(dict(claims, exp=int(gw.clock.now()) - 120))})
    t("S05", "expired token (beyond 30 s leeway)", "401 ZE-402", f"{st} {code(env)}")
    st, _, env = gw.handle("GET", f"/v1/decisions/{app}", None,
                           {"Authorization": "Bearer " + gw.tokens.sign(claims, kid="zk-2026-07")})
    t("S06", "token signed by the previous key (rotation grace)", "200 None", f"{st} {code(env)}")
    gw.tokens.keys["zk-2026-07"]["retired"] = True
    saved = gw.tokens.keys.pop("zk-2026-07")
    st, _, env = gw.handle("GET", f"/v1/decisions/{app}", None,
                           {"Authorization": "Bearer " + _forge(saved["key"], "zk-2026-07", claims)})
    gw.tokens.keys["zk-2026-07"] = saved
    t("S07", "previous key after retirement", "401 ZE-401", f"{st} {code(env)}")
    st, _, env = portal.call("GET", f"/v1/decisions/{app}")
    t("S08", "candidate portal reads a decision (no decision:read)", "403 ZE-403", f"{st} {code(env)}")
    st, _, env = gw.handle("POST", "/v1/oauth/token", {"grant_type": "client_credentials", "client_id": "candidate-portal",
                                                      "client_secret": demo_secret("candidate-portal"),
                                                      "scope": "decision:review"})
    t("S09", "client asks for a scope it was never granted", "403 ZE-403", f"{st} {code(env)}")
    st, _, env = gw.handle("POST", "/v1/oauth/token", {"grant_type": "client_credentials", "client_id": "orchestrator",
                                                      "client_secret": "cs_" + "0" * 32})
    t("S10", "wrong client secret", "401 ZE-401", f"{st} {code(env)}")
    st, _, env = acme.call("GET", f"/v1/decisions/{app}")
    t("S11", "another tenant reads this tenant's decision", "404 ZE-109", f"{st} {code(env)}",
      "cross-tenant ids look like missing ones (no existence leak)")
    st, _, env = acme.call("GET", f"/v1/resumes/{app}")
    t("S12", "another tenant reads a parsed profile", "404 ZE-109", f"{st} {code(env)}")
    gw.tokens.revoked.add(claims["jti"])
    st, _, env = rec.call("GET", f"/v1/decisions/{app}")
    gw.tokens.revoked.discard(claims["jti"])
    t("S13", "revoked token (jti deny-list)", "401 ZE-401", f"{st} {code(env)}")
    st, _, env = portal.call("POST", "/v1/resumes", {"candidate_ref": "E01' OR 1=1--", "requisition_id": "REQ-T01",
                                                     "file_name": "cv.txt", "resume_text": "x" * 50, "consent": {"P1": True}},
                             key="sec-test-sqli-1")
    t("S14", "SQL-injection text in candidate_ref", "422 ZE-107", f"{st} {code(env)}", "pattern check before any query")
    st, _, env = portal.call("POST", "/v1/resumes", {"candidate_ref": "Z01", "requisition_id": "REQ-T01",
                                                     "file_name": "../../etc/passwd", "resume_text": "x" * 50,
                                                     "consent": {"P1": True}}, key="sec-test-path-1")
    t("S15", "path traversal in file_name", "422 ZE-107", f"{st} {code(env)}")
    st, _, env = portal.call("POST", "/v1/resumes", {"candidate_ref": "Z02", "requisition_id": "REQ-T01",
                                                     "file_name": "cv.txt", "resume_text": "x" * 50,
                                                     "consent": {"P1": True}, "role": "admin"}, key="sec-test-mass-1")
    t("S16", "unknown field (mass assignment)", "422 ZE-107", f"{st} {code(env)}")
    st, _, env = gw.handle("POST", "/v1/resumes", {"x": 1}, {"Authorization": "Bearer " + portal.token},
                           raw_len=MAX_BODY_BYTES + 1)
    t("S17", "body over the size limit", "413 ZE-111", f"{st} {code(env)}")
    st, _, env = rec.call("POST", f"/v1/decisions/{app}/review", {"action": "confirm", "reviewer": "x" * 3})
    t("S18", "review without Idempotency-Key", "422 ZE-107", f"{st} {code(env)}")
    ra = []
    burst = Client(gw, "ats-connector").login()
    for _ in range(14):
        st, hd, env = burst.call("GET", "/v1/jobs/JOB-0000000000")
        ra.append((st, hd.get("Retry-After")))
    n429 = sum(1 for s, _ in ra if s == 429)
    t("S19", "burst of 14 calls from a 5 req/s, burst-10 client", "429 x4", f"{ra[-1][0]} x{n429}",
      f"Retry-After {ra[-1][1]} s")
    gw.clock.advance(2.0)
    rx = WebhookReceiver("probe", gw.clock)
    rx.secret = "whsec_test"
    body = canon({"event_id": "EVT-0000000001", "type": "decision.recommended"})
    good_sig = sign_webhook(rx.secret, gw.clock.now(), body)
    r1 = rx.receive({"Zecpath-Signature": good_sig}, body)
    r2 = rx.receive({"Zecpath-Signature": good_sig}, body)
    r3 = rx.receive({"Zecpath-Signature": sign_webhook(rx.secret, gw.clock.now() - 900, body)}, body)
    r4 = rx.receive({"Zecpath-Signature": sign_webhook("whsec_wrong", gw.clock.now(), body)}, body)
    t("S20", "webhook: valid, duplicate, stale (15 min), wrong secret", "200 200 400 400", f"{r1} {r2} {r3} {r4}",
      f"duplicate accepted once ({len(rx.events)} event kept)")
    dump = gw.db.dump_text()
    leaks = []
    for c in d56.COHORT:
        name = next((ln.split(":", 1)[1].strip() for ln in c["resume"].splitlines() if ln.lower().startswith("name:")), None)
        mails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", c["resume"])
        for v in [name] + mails:
            if v and v in dump:
                leaks.append(v)
    t("S21", "candidate names / e-mails in any database table", "0 found", f"{len(leaks)} found",
      "resume and transcript text live only in the Day 55 encrypted object store")
    secrets_in_db = sum(1 for cid in CLIENTS if demo_secret(cid) in dump) + sum(1 for s in gw.secrets.values() if s in dump)
    t("S22", "client or webhook secrets stored in clear", "0 found", f"{secrets_in_db} found")
    return T


def _forge(key, kid, claims):
    h = b64u(canon({"alg": "HS256", "kid": kid, "typ": "JWT"}).encode())
    p = b64u(canon(claims).encode())
    return f"{h}.{p}." + b64u(hmac.new(key, f"{h}.{p}".encode(), hashlib.sha256).digest())


def failure_tests(gw):
    """Error handling and retries on the live gateway (deterministic: simulated clock, planned faults)."""
    T = []

    def t(tid, name, ok, detail):
        T.append({"id": tid, "test": name, "passed": bool(ok), "detail": detail})

    portal, ops = Client(gw, "candidate-portal").login(), Client(gw, "ops-console").login()
    orch, ivs = Client(gw, "orchestrator").login(), Client(gw, "interview-service").login()
    base = d56.COHORT_BY_ID["E07"]

    def submit(ref, **kw):
        body = {"candidate_ref": ref, "requisition_id": base["requisition"], "file_name": base["file"],
                "resume_text": base["resume"], "consent": {"P1": True, "P2": True, "P3": True, "P4": True}}
        body.update(kw)
        return portal.call("POST", "/v1/resumes", body, key=f"failtest-{ref}")

    # F01 non-retryable input error inside the job -> failed at once, resume.failed event
    b = {"candidate_ref": "FT01", "requisition_id": base["requisition"], "file_name": "cv.pdf",
         "resume_b64": base64.b64encode(b"%PDF-1.7 binary").decode(), "consent": {"P1": True}}
    st, _, env = portal.call("POST", "/v1/resumes", b, key="failtest-FT01")
    jid = env["data"]["job_id"]
    gw.drain()
    job = gw.db.get("jobs", job_id=jid)
    t("F01", "binary PDF without text layer: job fails once, not retried", job["status"] == "failed" and job["attempts"] == 1,
      f"{job['status']} after {job['attempts']} attempt(s), {job['last_error']['code']}")
    # F02 transient errors on every attempt -> dead-lettered after max attempts; ops replay succeeds
    st, _, env = submit("FT02")
    jid = env["data"]["job_id"]
    app2 = env["data"]["application_id"]
    gw.faults.plan("resume_parsing", 4, key=app2)
    t0 = gw.clock.now()
    gw.drain()
    job = gw.db.get("jobs", job_id=jid)
    waited = round(gw.clock.now() - t0, 2)
    t("F02", "4 transient failures: retried with backoff, then dead-lettered",
      job["status"] == "dead_lettered" and job["attempts"] == 4, f"{job['status']} after {job['attempts']} attempts, "
                                                                 f"{waited} s of backoff (simulated)")
    st, _, env = ops.call("POST", f"/v1/jobs/{jid}/replay")
    gw.drain()
    job = gw.db.get("jobs", job_id=jid)
    t("F03", "operator replays the dead-lettered job", st == 202 and job["status"] == "succeeded",
      f"replay {st}; job {job['status']} on attempt {job['attempts']}")
    # F04 at-least-once: a worker dies holding the lease; the job is re-claimed and the result written once
    st, _, env = submit("FT04")
    jid, app4 = env["data"]["job_id"], env["data"]["application_id"]
    j1 = gw.claim()                                     # worker A claims and crashes (never completes)
    gw.clock.advance(LEASE_FACTOR * JOB_KINDS["resume.process"]["timeout_s"] + 1)
    gw.drain()
    job = gw.db.get("jobs", job_id=jid)
    n_prof = len(gw.db.all("parsed_profiles", application_id=app4))
    n_ev = len([e for e in gw.db.all("outbox_events", application_id=app4) if e["type"] == "resume.parsed"])
    t("F04", "worker crash: lease expires, job re-run, one profile and one event",
      j1["job_id"] == jid and job["status"] == "succeeded" and job["attempts"] == 2 and n_prof == 1 and n_ev == 1,
      f"attempts {job['attempts']}, profiles {n_prof}, resume.parsed events {n_ev}")
    # F05 sync retry: one transient failure inside the request is absorbed
    gw.faults.plan("ats_scoring", 1, key=app4)
    st, _, env = orch.call("POST", "/v1/ats/scores", {"application_id": app4})
    t("F05", "ATS call: one transient failure retried inside the request", st == 200,
      f"HTTP {st}; ATS score {env['data']['score'] if st == 200 else env['errors'][0]['code']}")
    # F06 sync retry exhausted -> 503 retryable with the problem object
    gw.faults.plan("ats_scoring", 2, key=app4)
    st, hd, env = orch.call("POST", "/v1/ats/scores", {"application_id": app4, "rescore": True})
    t("F06", "ATS call: failures on both attempts -> 503, retryable", st == 503 and env["errors"][0]["retryable"],
      f"HTTP {st} {env['errors'][0]['code']} retryable={env['errors'][0]['retryable']}")
    # F07 circuit breaker: interview scorer down -> opens after 5 failures -> answers deferred -> recovers
    st, _, env = ivs.call("POST", "/v1/interviews/sessions", {"application_id": app4, "kind": "technical"})
    sid = env["data"]["session_id"]
    br = gw.breakers["interview"]
    gw.faults.outages["interview"] = (gw.clock.now(), gw.clock.now() + 20.0)
    modes = []
    gold = gw.S.P.d47.GOLD
    for g in gold[:8]:
        st, _, env = ivs.call("POST", f"/v1/interviews/sessions/{sid}/answers",
                              {"question_id": g[1], "stage": g[2], "skill": g[3], "text": g[4]})
        modes.append(env["data"]["mode"] if st == 200 else str(st))
    opened = any(x["to"] == "open" for x in br.transitions)
    fast = br.fast_failed
    t("F07", "scorer outage: breaker opens after 5 failures, answers degrade to 'deferred'",
      opened and all(m == "deferred" for m in modes) and fast >= 1,
      f"modes {collections.Counter(modes)}; breaker fast-failed {fast} call(s)")
    gw.clock.advance(25.0)
    gw.faults.outages.pop("interview", None)
    st, _, env = ivs.call("POST", f"/v1/interviews/sessions/{sid}/answers",
                          {"question_id": gold[8][1], "stage": gold[8][2], "skill": gold[8][3], "text": gold[8][4]})
    t("F08", "after open_s the half-open probe succeeds and the breaker closes",
      st == 200 and env["data"]["mode"] == "realtime" and br.state == "closed",
      " -> ".join(x["to"] for x in br.transitions))
    gw.drain()
    rows = gw.db.all("interview_answer_scores", session_id=sid, order="seq")
    direct = [gw.ai.score_answer({"question_id": g[1], "stage": g[2], "skill": g[3], "text": g[4]})["grade"] for g in gold[:8]]
    later = [r["payload"]["grade"] for r in rows[:8]]
    t("F09", "deferred answers scored by the queue: same grades as real time", later == direct and
      all(r["mode"] == "deferred_scored" for r in rows[:8]), f"{sum(a == b for a, b in zip(later, direct))}/8 identical")
    # F10 idempotency key reused with a different body
    st, _, env = portal.call("POST", "/v1/resumes", {"candidate_ref": "FT10", "requisition_id": "REQ-T01",
                                                     "file_name": "cv.txt", "resume_text": base["resume"],
                                                     "consent": {"P1": True}}, key="failtest-FT04")
    t("F10", "Idempotency-Key reused with another body", st == 409 and env["errors"][0]["code"] == "ZE-108",
      f"HTTP {st} {env['errors'][0]['code'] if env['errors'] else ''}")
    # F11 state errors carry the unlock condition
    st, _, env = submit("FT11")
    app11 = env["data"]["application_id"]
    st, _, env = orch.call("POST", "/v1/ats/scores", {"application_id": app11})
    t("F11", "ATS before the resume is parsed -> 409 with the event to wait for",
      st == 409 and "resume.parsed" in env["errors"][0]["detail"], f"HTTP {st}: {env['errors'][0]['detail'][:70]}")
    gw.drain()
    # F12 consent route: the AI screening endpoint refuses, the human route is required
    e11 = next(r for r in gw.db.all("applications") if r["candidate_ref"] == "E11")
    st, _, env = ivs.call("POST", f"/v1/screening/{e11['application_id']}/answers",
                          {"question_id": "Q001", "category": "general", "text": "hello"})
    t("F12", "AI screening for a candidate who declined P2", st == 403 and env["errors"][0]["code"] == "ZE-113",
      f"HTTP {st} {env['errors'][0]['code']}: {env['errors'][0]['detail'][:60]}")
    # F13 queue back-pressure
    global QUEUE_LIMIT
    saved, QUEUE_LIMIT = QUEUE_LIMIT, len(gw.db.all("jobs", status="queued"))
    st, hd, env = submit("FT13")
    QUEUE_LIMIT = saved
    t("F13", "queue at its limit -> 503 ZE-305, retryable", st == 503 and env["errors"][0]["code"] == "ZE-305",
      f"HTTP {st} {env['errors'][0]['code'] if env['errors'] else ''}")
    gw.faults.clear()
    return T


def contract_tests(gw):
    """Every endpoint: schemas resolve, at least one real response of the run validates; OpenAPI covers all."""
    T = []
    names = set(SCHEMAS)
    missing = sorted({r for s in SCHEMAS.values() for r in schema_refs(s)} - names)
    T.append({"id": "C01", "test": "every $ref resolves", "passed": not missing, "detail": ", ".join(missing) or "31 definitions"})
    used = {e["request"] for e in ENDPOINTS if e["request"]} | {e["response"] for e in ENDPOINTS}
    T.append({"id": "C02", "test": "every endpoint names defined schemas", "passed": used <= names,
              "detail": f"{len(used)} schemas used by {len(ENDPOINTS)} endpoints"})
    seen = collections.Counter(r["endpoint"] for r in gw.db.all("api_audit") if 200 <= r["http_status"] < 300)
    never = [e["id"] for e in ENDPOINTS if not seen.get(e["id"])]
    T.append({"id": "C03", "test": "every endpoint answered at least once with 2xx (schema-checked)", "passed": not never,
              "detail": f"{sum(seen.values())} successful calls; never: {', '.join(never) or 'none'}"})
    api = build_openapi()
    ops = sum(len(v) for v in api["paths"].values())
    T.append({"id": "C04", "test": "OpenAPI paths = endpoint catalogue", "passed": ops == len(ENDPOINTS),
              "detail": f"{ops} operations, {len(api['components']['schemas'])} component schemas, "
                        f"{len(api['webhooks'])} webhooks"})
    bad = []
    for ev in gw.db.all("outbox_events"):
        bad += check(ev["payload"], SCHEMAS["WebhookEvent"])
    T.append({"id": "C05", "test": "every event in the outbox matches WebhookEvent", "passed": not bad,
              "detail": f"{len(gw.db.all('outbox_events'))} events" + (f"; {bad[:2]}" if bad else "")})
    errs = []
    for ex_name, ex in EXAMPLES.items():
        errs += [f"{ex_name}: {e}" for e in check(ex, SCHEMAS[ex_name])]
    T.append({"id": "C06", "test": "documented request examples validate", "passed": not errs,
              "detail": f"{len(EXAMPLES)} examples" + (f"; {errs[:2]}" if errs else "")})
    neg = [check({"application_id": "APP-123"}, SCHEMAS["ATSScoreRequest"]),
           check({"question_id": "Q001", "category": "salary", "text": "x", "asr_confidence": float("nan")},
                 SCHEMAS["ScreeningAnswerRequest"]),
           check({"action": "approve", "reviewer": "hm"}, SCHEMAS["ReviewRequest"])]
    T.append({"id": "C07", "test": "malformed id, NaN and unknown enum are rejected", "passed": all(neg),
              "detail": " | ".join(n[0] for n in neg if n)})
    return T


EXAMPLES = {
    "TokenRequest": {"grant_type": "client_credentials", "client_id": "orchestrator",
                     "client_secret": "cs_<issued once, 32+ chars>", "scope": "ats:write decision:write"},
    "ResumeSubmitRequest": {"candidate_ref": "E01", "requisition_id": "REQ-T01", "file_name": "E01_resume.txt",
                            "resume_text": "Name: ...\nExperience\nFull Stack Developer, Orbit Commerce | Jul 2022 - Present",
                            "consent": {"P1": True, "P2": True, "P3": True, "P4": True}},
    "ATSScoreRequest": {"application_id": "APP-0A1B2C3D4E"},
    "ScreeningAnswerRequest": {"question_id": "Q020", "category": "experience",
                               "text": "I have about five years of experience in total.", "completion": "complete",
                               "asr_confidence": 0.93},
    "ScreeningCompleteRequest": {"human_scorecard": {"score": 90, "note": "recruiter call: 7 years total",
                                                     "recruiter": "R. Nair"}},
    "InterviewSessionRequest": {"application_id": "APP-0A1B2C3D4E", "kind": "technical"},
    "InterviewAnswerRequest": {"question_id": "JS-201", "stage": None, "skill": None,
                               "text": "A closure is an inner function that keeps access to ...", "answer_ms": 41000},
    "InterviewRoundsRequest": {"rounds": ["hr", "technical", "machine_test"], "recording_ref": "E01"},
    "DecisionRequest": {"application_id": "APP-0A1B2C3D4E"},
    "ReviewRequest": {"action": "override", "final_category": "Hold", "reviewer": "hiring manager",
                      "note": "second technical panel requested by the team lead"},
    "WebhookSubscriptionRequest": {"url": "https://ats.example.com/zecpath/events",
                                   "events": ["decision.recommended", "decision.finalized"]},
}


def map_test(gw):
    """Planned DB footprint (ENDPOINTS / JOB_KINDS) vs the operations the run actually performed."""
    obs = collections.defaultdict(lambda: {"reads": set(), "writes": set()})
    for (actor, table, op), n in gw.db.trace.items():
        obs[actor]["reads" if op == "R" else "writes"].add(table)
    rows = []
    for e in ENDPOINTS:
        o = obs.get(e["id"], {"reads": set(), "writes": set()})
        rows.append({"actor": e["id"], "planned_reads": sorted(e["reads"]), "planned_writes": sorted(e["writes"]),
                     "observed_reads": sorted(o["reads"]), "observed_writes": sorted(o["writes"]),
                     "match": set(e["reads"]) == o["reads"] and set(e["writes"]) == o["writes"]})
    for k, spec in JOB_KINDS.items():
        o = obs.get("JOB:" + k, {"reads": set(), "writes": set()})
        rows.append({"actor": "JOB:" + k, "planned_reads": sorted(spec["reads"]), "planned_writes": sorted(spec["writes"]),
                     "observed_reads": sorted(o["reads"]), "observed_writes": sorted(o["writes"]),
                     "match": set(spec["reads"]) == o["reads"] and set(spec["writes"]) == o["writes"]})
    crud = {}
    for (actor, table, op), n in sorted(gw.db.trace.items()):
        crud.setdefault(actor, {}).setdefault(table, "")
        if op not in crud[actor][table]:
            crud[actor][table] = "".join(sorted(crud[actor][table] + op, key="CRU".index))
    return rows, crud


def realtime_benchmark(gw, reps=5):
    """Real-time interview scoring through the full gateway path (auth, schema, DB, Day 47 scorer)."""
    ivs = Client(gw, "interview-service").login()
    app = next(r["application_id"] for r in gw.db.all("applications") if r["candidate_ref"] == "E01")
    st, _, env = ivs.call("POST", "/v1/interviews/sessions", {"application_id": app, "kind": "technical"})
    sid = env["data"]["session_id"]
    gold = gw.S.P.d47.GOLD
    gw.latency["INT-2"] = []
    grades, ms_ai = [], []
    for rep in range(reps):
        for g in gold:
            gw.clock.advance(0.05)
            st, _, env = ivs.call("POST", f"/v1/interviews/sessions/{sid}/answers",
                                  {"question_id": g[1], "stage": g[2], "skill": g[3], "text": g[4], "answer_ms": 30000})
            if rep == 0:
                grades.append(env["data"]["grade"])
    for g in gold:
        t0 = time.perf_counter()
        gw.ai.score_answer({"question_id": g[1], "stage": g[2], "skill": g[3], "text": g[4]})
        ms_ai.append((time.perf_counter() - t0) * 1000)
    direct = [gw.S.P.scorer47.score(g[4], gw.S.P.scorer47.item_for(g[1], stage=g[2], skill=g[3])).grade for g in gold]
    lat = gw.latency["INT-2"]
    return {"answers": len(gold), "reps": reps, "calls": len(lat),
            "identical_to_day47": sum(a == b for a, b in zip(grades, direct)),
            "agree_with_gold_labels": sum(a == g[5] for a, g in zip(grades, gold)),
            "gateway_ms": {"p50": round(pct(lat, 50), 2), "p95": round(pct(lat, 95), 2), "p99": round(pct(lat, 99), 2),
                           "max": round(max(lat), 2)},
            "scorer_ms": {"p50": round(pct(ms_ai, 50), 2), "p95": round(pct(ms_ai, 95), 2)},
            "slo_p95_ms": EP_BY_ID["INT-2"]["slo_p95_ms"], "timeout_ms": EP_BY_ID["INT-2"]["timeout_ms"],
            "meets_slo": pct(lat, 95) <= EP_BY_ID["INT-2"]["slo_p95_ms"], "samples_ms": [round(x, 3) for x in lat]}


def resilience_experiment(seed=SEED):
    """Policy study on simulated time: (a) transient failure sweep with / without retries, (b) a 60 s outage
    with and without a circuit breaker. The dependency is a stub; the policies are the gateway's own."""
    sweep = []
    for p in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        out = {}
        for name, attempts in (("no_retry", 1), ("retry_3", 3)):
            rng = random.Random(f"{seed}|{p}|{name}")
            ok = calls = 0
            n = 4000
            for _ in range(n):
                for a in range(attempts):
                    calls += 1
                    if rng.random() >= p:
                        ok += 1
                        break
            out[name] = {"success": round(ok / n, 4), "calls_per_request": round(calls / n, 3)}
        sweep.append({"p_fail": p, **out, "analytic_retry_3": round(1 - p ** 3, 4)})
    outage = {}
    for name, use_br in (("retry_3_no_breaker", False), ("retry_3_with_breaker", True)):
        clock = SimClock(0.0)
        br = CircuitBreaker("stub", failures=5, open_s=10.0)
        rng = random.Random(f"{seed}|outage|{name}")
        sent_during = failed = fast = ok = 0
        first_ok_after = None
        t = 0.0
        while t < 180.0:
            clock.t = t
            down = 30.0 <= t < 90.0
            success = False
            for a in range(3):
                now = clock.t
                if use_br and not br.allow(now):
                    fast += 1
                    break
                if down:
                    sent_during += 1
                if not down and rng.random() >= 0.01:
                    success = True
                    br.record(True, now)
                    break
                br.record(False, now)
                clock.t += backoff(a + 1, 0.05, 0.2, rng)
            if success:
                ok += 1
                if t >= 90.0 and first_ok_after is None:
                    first_ok_after = round(t - 90.0, 2)
            else:
                failed += 1
            t += 0.05                                   # 20 requests per second
        outage[name] = {"requests": ok + failed, "succeeded": ok, "failed": failed,
                        "calls_to_dead_dependency": sent_during, "fast_failed": fast,
                        "recovered_after_s": first_ok_after,
                        "breaker_transitions": len(br.transitions) if use_br else 0}
    rng = random.Random(seed)
    sched = []
    for k, spec in JOB_KINDS.items():
        d = [round(backoff(a, spec["base_s"], spec["cap_s"], rng), 2) for a in range(1, spec["max_attempts"])]
        sched.append({"kind": k, "max_attempts": spec["max_attempts"], "waits_s": d,
                      "ceiling_s": [min(spec["cap_s"], spec["base_s"] * 2 ** (a - 1)) for a in range(1, spec["max_attempts"])]})
    return {"transient_sweep": sweep, "outage_60s": outage, "job_backoff_example": sched,
            "webhook_schedule_s": WEBHOOK_SCHEDULE_S}


FINDINGS = [
    {"id": "IF-1", "area": "contract", "found_by": "response schema check (ZE-202 on 5 of 32 gold answers)",
     "finding": "Day 47 explanation lines reach 304 characters; the first draft of the schema allowed 200",
     "action": "explanation / evidence fields use TEXT_LIST (<= 1000 chars); the check stays on every response"},
    {"id": "IF-2", "area": "async", "found_by": "parity test (5/11 decisions in the first run)",
     "finding": "interview-round jobs were timed against the 0.8 s real-time budget: results were written, the job "
                "was marked timed out, the interview breaker opened and the remaining jobs were dead-lettered",
     "action": "jobs are bounded by their lease (2 x job timeout), never by a request timeout; parity 11/11"},
    {"id": "IF-3", "area": "rate limits", "found_by": "cohort run (recruiter console 44 reads at one instant)",
     "finding": "a dashboard that loads every candidate at once exceeds a 40-request burst",
     "action": "clients pace and honour Retry-After; a list endpoint (GET /v1/applications?status=) is planned"},
    {"id": "IF-4", "area": "state", "found_by": "adapter design",
     "finding": "the engines keep per-application objects in memory (Day 51 RoundResult, Day 56/57 journey context)",
     "action": "AIContext per application now; production keeps it in a context store and can rebuild it from "
               "round_scores, which store the RoundResult fields"},
    {"id": "IF-5", "area": "concurrency", "found_by": "code review of the hand-offs",
     "finding": "Day 51 SCREENING_CALLS and the Day 51 source tables are keyed by candidate id, not application: "
                "one candidate in two requisitions, or two threads, would overwrite each other",
     "action": "engine calls run under one engine lock in this build; upstream should key by application id"},
]


# ---------------------------------------------------------------------------
# 13) Documents: OpenAPI 3.1, the integration map, sync / async plan, security plan
# ---------------------------------------------------------------------------
def _rewrite_refs(o):
    if isinstance(o, dict):
        return {k: (v.replace("#/$defs/", "#/components/schemas/") if k == "$ref" else _rewrite_refs(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [_rewrite_refs(v) for v in o]
    return o


def build_openapi():
    paths = {}
    for e in ENDPOINTS:
        params = [{"name": n, "in": "path", "required": True, "schema": {"type": "string", "pattern": r"^[A-Za-z0-9_-]{1,40}$"}}
                  for n in re.findall(r"\{(\w+)\}", e["path"])]
        if e["idempotency"]:
            params.append({"name": "Idempotency-Key", "in": "header", "required": e["idempotency"] == "required",
                           "schema": {"type": "string", "pattern": r"^[A-Za-z0-9_.:-]{8,80}$"}})
        ok = {"description": e["summary"], "content": {"application/json": {"schema": {"allOf": [
            {"$ref": "#/components/schemas/Envelope"},
            {"type": "object", "properties": {"data": {"$ref": f"#/components/schemas/{e['response']}"}}}]}}}}
        if e["status"] == 202:
            ok["headers"] = {"Location": {"schema": {"type": "string"}, "description": "job status URL"}}
        responses = {str(e["status"]): ok}
        by_http = collections.defaultdict(list)
        for c in e["errors"]:
            by_http[ERRORS[c]["http"]].append(c)
        for http, codes in sorted(by_http.items()):
            responses[str(http)] = {"description": "; ".join(f"{c} {ERRORS[c]['title']}" for c in sorted(codes)),
                                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Envelope"}}}}
        op = {"operationId": e["id"], "summary": e["summary"], "tags": [SERVICES[e["service"]]["name"]],
              "parameters": params, "responses": responses,
              "security": [{"oauth2": e["scopes"]}] if e["scopes"] else [],
              "x-zecpath": {"mode": e["mode"], "service": e["service"], "slo_p95_ms": e["slo_p95_ms"],
                            "timeout_ms": e["timeout_ms"], "db_reads": e["reads"], "db_writes": e["writes"],
                            "events": e["events"], "idempotency": e["idempotency"]}}
        if e["request"]:
            op["requestBody"] = {"required": True, "content": {"application/json": {
                "schema": {"$ref": f"#/components/schemas/{e['request']}"},
                **({"example": EXAMPLES[e["request"]]} if e["request"] in EXAMPLES else {})}}}
        paths.setdefault(e["path"], {})[e["method"].lower()] = op
    hooks = {t: {"post": {"summary": f"event {t}", "parameters": [
        {"name": "Zecpath-Signature", "in": "header", "required": True, "schema": {"type": "string"}}],
        "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/WebhookEvent"}}}},
        "responses": {"2XX": {"description": "received (anything else is retried)"}}}} for t in EVENT_TYPES}
    return {"openapi": "3.1.0", "jsonSchemaDialect": "https://json-schema.org/draft/2020-12/schema",
            "info": {"title": "Zecpath AI API", "version": f"{API_VERSION} ({VERSION})",
                     "description": "AI services of the Zecpath recruitment platform behind one gateway. "
                                    "Every response is an Envelope; errors are Problem objects."},
            "servers": [{"url": "https://api.zecpath.ai", "description": "production"},
                        {"url": "http://127.0.0.1:8059", "description": "local demo (--serve)"}],
            "security": [{"oauth2": []}],
            "paths": paths, "webhooks": hooks,
            "components": {"schemas": _rewrite_refs(SCHEMAS), "securitySchemes": {"oauth2": {
                "type": "oauth2", "flows": {"clientCredentials": {"tokenUrl": "/v1/oauth/token", "scopes": SCOPES}}},
                "bearerJWT": {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"}}}}


def integration_map():
    clients = {k: {"tenant": v["tenant"], "kind": v["kind"], "scopes": v["scopes"],
                   "rate_limit": {"per_s": v["rate"][0], "burst": v["rate"][1]},
                   "endpoints": sorted(e["id"] for e in ENDPOINTS if set(e["scopes"]) & set(v["scopes"]))}
               for k, v in CLIENTS.items()}
    edges = []
    for e in ENDPOINTS:
        for c, v in clients.items():
            if e["id"] in v["endpoints"]:
                edges.append({"from": c, "to": "gateway", "endpoint": e["id"]})
        edges.append({"from": "gateway", "to": e["service"], "endpoint": e["id"], "mode": e["mode"]})
        for tb in e["reads"]:
            edges.append({"from": e["service"], "to": tb, "op": "read", "endpoint": e["id"]})
        for tb in e["writes"]:
            edges.append({"from": e["service"], "to": tb, "op": "write", "endpoint": e["id"]})
    stores = {"database": {t: {"columns": d[0], "purpose": d[1], "personal_data": d[2]} for t, d in TABLES.items()},
              "object_store": {"engine": "Day 55 SecureVault (per-object data key, KEK per bucket, AEAD)",
                               "classes": {"D01": "resume file", "D04": "screening answer transcripts",
                                           "D06": "interview answer transcripts"}},
              "queue": {"engine": "jobs table + worker (production: SQS / RabbitMQ with the same contract)",
                        "kinds": JOB_KINDS},
              "events": {"engine": "transactional outbox -> signed webhooks (production: + Kafka topic per type)",
                         "types": EVENT_TYPES},
              "ai_context": "per-application engine context (production: Redis / feature store, rebuilt from DB on miss)"}
    flows = {
        "resume_async": ["portal POST /v1/resumes (Idempotency-Key)", "gateway: auth, scope, schema, idempotency",
                         "resume file -> object store (encrypted, D01)", "applications + resumes rows, jobs row (queued)",
                         "202 Accepted + job id + Location", "worker claims job (lease)",
                         "Resume Parsing AI: Day 57 intake -> Days 8, 9, 10, 11, 46",
                         "parsed_profiles row + outbox resume.parsed (one transaction)",
                         "webhook to orchestrator (signed)", "orchestrator POST /v1/ats/scores (sync, Day 13)",
                         "ats_scores + round_scores + ats.scored"],
        "screening_realtime": ["voice bot transcribes an answer (ASR, Day 23)", "POST /v1/screening/{app}/answers",
                               "consent gate P2 (Day 55)", "Day 24 clean -> Day 25 intent + entities (< 800 ms)",
                               "transcript -> object store (D04), understanding -> screening_answers",
                               "bot picks the next question", "POST .../complete -> Day 26 round -> round_scores"],
        "interview_realtime": ["interview room POST /v1/interviews/sessions", "each answer: POST .../answers",
                               "Day 47 scorer (p95 budget 300 ms, timeout 800 ms, 1 retry)",
                               "score -> interview_answer_scores; adaptive next question",
                               "scorer down -> breaker -> 'deferred' + interview.answer job (interview goes on)"],
        "interview_rounds_async": ["POST /v1/interviews/{app}/rounds -> 202 + job",
                                   "worker: Day 45 HR, Days 46-47 technical, Day 48 behaviour (weight 0), Day 49 "
                                   "integrity, Day 50 machine test (real code execution)",
                                   "round_scores rows + interview.completed"],
        "decision": ["orchestrator POST /v1/decisions on interview.completed",
                     "Decision AI: Day 51 aggregate -> Day 54 FRA-1.1 -> Day 57 integrity review / fail-safe",
                     "decisions row + decision.recommended (status: awaiting human confirmation)",
                     "recruiter POST /v1/decisions/{app}/review (confirm / override with reason)",
                     "decision.finalized -> external ATS via webhook"],
    }
    return {"clients": clients, "services": SERVICES, "edges": edges, "stores": stores, "flows": flows}


def sync_async_plan():
    rows = []
    for e in ENDPOINTS:
        if e["service"] == "gateway" and e["id"] not in ("JOB-2",):
            continue
        rows.append({"endpoint": e["id"], "call": f"{e['method']} {e['path']}", "service": e["service"], "mode": e["mode"],
                     "slo_p95_ms": e["slo_p95_ms"], "timeout_ms": e["timeout_ms"], "status": e["status"]})
    rules = [
        "Async when the work takes seconds or more, is bursty, or runs untrusted code: resume parsing (file decode + 5 "
        "engines), interview rounds (sessions, Day 50 code execution). Returns 202 + job id + Location; result by "
        "webhook (push) or GET /v1/jobs/{id} (poll fallback).",
        "Sync when a person or a bot is waiting and the engine answers in milliseconds: ATS score, screening answer "
        "understanding, real-time interview answer scoring, decision recommendation.",
        "Real-time endpoints carry a latency budget (p95 300 ms, hard timeout 800 ms, at most one retry inside the budget). "
        "When the budget cannot be met they degrade instead of failing: the answer is accepted, scored later by the "
        "queue (mode 'deferred'), and the interview continues.",
        "Async jobs are at-least-once: handlers are idempotent (upsert by application id), events are deduplicated by "
        "event id at the receiver, and the outbox row is written in the same transaction as the state change.",
        "Writes that may be retried by clients take an Idempotency-Key (required for resume submission and the human "
        "review, optional elsewhere); a replay returns the first response with Idempotent-Replayed: true.",
    ]
    return {"rules": rules, "endpoints": rows, "jobs": JOB_KINDS}


def security_plan():
    return {
        "authentication": {
            "external_and_backend_clients": "OAuth2 client-credentials grant at POST /v1/oauth/token; client secrets "
                                            "issued once, stored as SHA-256, rotated every 90 days",
            "token": {"format": "JWT, HS256 (production: RS256 / ES256 with a JWKS endpoint)", "ttl_s": TOKEN_TTL_S,
                      "leeway_s": TOKEN_LEEWAY_S, "claims": ["iss", "aud", "sub", "tenant", "scope", "iat", "nbf", "exp", "jti"],
                      "rejects": ["alg none / other algorithms", "unknown kid", "bad signature", "wrong iss / aud",
                                  "expired", "not yet valid", "revoked jti"]},
            "key_rotation": "two keys: the active one signs, the previous one verifies until retired (kid header)",
            "service_to_service": "inside the cluster AI services accept calls only from the gateway and the worker "
                                  "(mTLS with workload identities, network policy deny-all by default)",
            "human_users": "recruiters sign in to the console with SSO (OIDC + MFA); the console calls the API with its "
                           "own client and passes the reviewer identity in the review body for the audit trail",
        },
        "authorisation": {"scopes": SCOPES, "clients": {k: v["scopes"] for k, v in CLIENTS.items()},
                          "tenancy": "every token carries a tenant; rows carry a tenant; another tenant's id answers 404",
                          "least_privilege": "the candidate portal cannot read scores or decisions; only "
                                             "recruiter-console holds decision:review; only ops-console replays jobs",
                          "day55_link": "data-class access (Day 55 AccessController A1-A8, consent gate P1-P6) still "
                                        "applies inside the AI tier"},
        "transport_and_input": ["TLS 1.3 at the edge, HSTS; mTLS inside", f"body limit {MAX_BODY_BYTES} bytes",
                                "JSON Schema validation before any handler (additionalProperties false, patterns on ids, "
                                "finite numbers only)", "parameterised SQL only", "file names without path characters",
                                "binary documents go to a text extractor first (ZE-104)"],
        "abuse_controls": {"rate_limits": {k: {"per_s": v["rate"][0], "burst": v["rate"][1]} for k, v in CLIENTS.items()},
                           "queue_limit": QUEUE_LIMIT, "circuit_breakers": {k: v["breaker"] for k, v in RESILIENCE.items()}},
        "webhooks": {"signature": "Zecpath-Signature: t=<unix>,v1=HMAC-SHA256(secret, t + '.' + body)",
                     "tolerance_s": WEBHOOK_TOLERANCE_S, "replay": "receivers drop duplicate event ids",
                     "secrets": "per subscription, shown once, kept in the secrets manager (database stores a reference)",
                     "retry_schedule_s": WEBHOOK_SCHEDULE_S},
        "data_protection": ["resume, screening and interview text only in the Day 55 encrypted object store",
                            "database rows reference objects and pseudonymous ids; no names, e-mails or phone numbers",
                            "api_audit: who, which endpoint, result, application id - never bodies",
                            "errors never carry stack traces or internal paths (incident log keeps them internally)",
                            "consent enforced per stage (ZE-113 + human alternative)"],
    }


def error_plan():
    codes = []
    for c, v in sorted(ERRORS.items()):
        codes.append({"code": c, "http": v["http"], "kind": v["kind"], "retryable": v["retryable"], "title": v["title"],
                      "client_action": CLIENT_ACTION.get(v["kind"], "report")})
    return {"codes": codes, "sync_policies": RESILIENCE, "job_policies": {k: {x: v[x] for x in ("max_attempts", "base_s",
                                                                                              "cap_s", "timeout_s")}
                                                                       for k, v in JOB_KINDS.items()},
            "backoff": "exponential with equal jitter: d = min(cap, base * 2^(n-1)); wait = d/2 + U(0, d/2)",
            "breaker": "per AI service: 5 consecutive failures -> open (fast-fail ZE-304 with Retry-After) -> after "
                       "open_s one half-open probe -> closed on success, open again on failure",
            "dead_letter": "a job that keeps failing with a retryable error ends in dead_lettered (event "
                           "job.dead_lettered); an operator replays it with POST /v1/jobs/{id}/replay",
            "non_retryable": "input, contract, consent, auth and state errors are never retried automatically",
            "lease": f"a running job holds a lease of {LEASE_FACTOR} x its timeout; a crashed worker's job is re-claimed"}


# ---------------------------------------------------------------------------
# 14) Build, self-test, CLI
# ---------------------------------------------------------------------------
def _src_sha(parts):
    with open(os.path.join(find_root(), *parts), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def build(path=None, write=True, verbose=True):
    t0 = time.perf_counter()
    S = d57.StableSystem()
    gw = Gateway(S)
    gw.trace_on = True
    run = run_cohort(gw)
    trace = list(gw.trace)
    gw.trace_on = False
    if verbose:
        print(f"cohort through the API: {len(run['rows'])} candidates, {len(trace)} calls ({time.perf_counter() - t0:.1f} s)")
    direct = direct_decisions(S)
    par = parity(run["rows"], direct)
    sec = security_tests(gw)
    fail = failure_tests(gw)
    rt = realtime_benchmark(gw)
    con = contract_tests(gw)
    mrows, crud = map_test(gw)
    res = resilience_experiment()
    lat = {k: {"n": len(v), "p50": round(pct(v, 50), 2), "p95": round(pct(v, 95), 2)} for k, v in sorted(gw.latency.items())}
    rows = list(run["rows"].values())
    app_e01 = run["rows"]["E01"]["application_id"]
    summary = {
        "ai_apis": 5, "endpoints": len(ENDPOINTS), "schemas": len(SCHEMAS), "events": len(EVENT_TYPES),
        "tables": len(TABLES), "job_kinds": len(JOB_KINDS), "error_codes": len(ERRORS),
        "cohort": len(rows), "api_calls_in_cohort_run": len(trace),
        "decisions_identical_to_day57": f"{sum(p['identical'] for p in par)}/{len(par)}",
        "security_tests": f"{sum(t['passed'] for t in sec)}/{len(sec)}",
        "failure_tests": f"{sum(t['passed'] for t in fail)}/{len(fail)}",
        "contract_tests": f"{sum(t['passed'] for t in con)}/{len(con)}",
        "db_map_matches": f"{sum(r['match'] for r in mrows)}/{len(mrows)}",
        "realtime_identical_to_day47": f"{rt['identical_to_day47']}/{rt['answers']}",
        "realtime_meets_slo": rt["meets_slo"],
        "webhooks": run["webhooks"]["deliveries"], "redelivered": run["webhooks"]["redelivered"],
        "faults_injected": dict(gw.faults.injected),
    }
    doc = {
        "schema": SPEC_ID, "version": VERSION, "api_version": API_VERSION, "as_of": AS_OF,
        "title": "Zecpath AI - Day 59 API & integration planning: AI integration document, API map, request / response schemas",
        "builds_on": d57.RELEASE,
        "sources": {"day57_module": {"file": "/".join(DAY57), "sha256_16": _src_sha(DAY57)},
                    "day56_module": {"file": "ai_platform/full_system_simulation.py",
                                     "sha256_16": _src_sha(("ai_platform", "full_system_simulation.py"))}},
        "summary": summary,
        "ai_apis": {"services": SERVICES, "endpoints": [{k: v for k, v in e.items() if k not in ("regex", "handler")}
                                                        for e in ENDPOINTS]},
        "integration_map": dict(integration_map(), crud_observed=crud, planned_vs_observed=mrows),
        "sync_async": sync_async_plan(),
        "schemas": {"$schema": "https://json-schema.org/draft/2020-12/schema",
                    "$id": "https://api.zecpath.ai/schemas/v1/bundle.json", "$defs": SCHEMAS, "examples": EXAMPLES},
        "openapi": build_openapi(),
        "error_handling": dict(error_plan(), experiment=res, tests=fail),
        "security": dict(security_plan(), tests=sec),
        "integration_run": {"cohort": rows, "parity_with_day57": par, "jobs": run["jobs"], "webhooks": run["webhooks"],
                            "trace_E01": [x for x in trace if x.get("application_id") == app_e01],
                            "calls_by_endpoint": dict(sorted(collections.Counter(x["endpoint"] for x in trace).items())),
                            "db_rows": gw.db.counts(), "breakers": {k: b.transitions for k, b in gw.breakers.items()}},
        "contract_tests": con,
        "findings": FINDINGS,
        "measured": {"note": "wall-clock timings on this machine; they vary between runs (everything else is deterministic)",
                     "realtime_scoring": {k: v for k, v in rt.items() if k != "samples_ms"},
                     "realtime_samples_ms": rt["samples_ms"], "endpoint_latency_ms": lat,
                     "build_seconds": round(time.perf_counter() - t0, 1)},
    }
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_59"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False, allow_nan=False)
        if verbose:
            print(f"wrote {path}")
    return doc, gw


def selftest(verbose=True):
    S = d57.StableSystem()
    gw = Gateway(S)
    cohort = [d56.COHORT_BY_ID[k] for k in ("E01", "E03", "E05", "E06", "E09", "E11")]
    run = run_cohort(gw, cohort)
    direct = direct_decisions(S, cohort)
    par = parity(run["rows"], direct)
    checks = []

    def c(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    c("decisions via API = Day 57 journey", all(p["identical"] for p in par), f"{sum(p['identical'] for p in par)}/{len(par)}")
    c("E03 resume job retried after 2 injected failures", run["rows"]["E03"]["job"] == {"status": "succeeded", "attempts": 3},
      str(run["rows"]["E03"]["job"]))
    c("idempotent replay of the first POST", run["rows"]["E01"]["replay"]["same_job"])
    c("webhook redelivered after a 503", run["webhooks"]["redelivered"] >= 1, str(run["webhooks"]["deliveries"]))
    c("consent route (E11) screened by a recruiter", run["rows"]["E11"]["screening"]["route"] == "human_alternative")
    sec = security_tests(gw)
    c("security tests", all(t["passed"] for t in sec), ", ".join(t["id"] for t in sec if not t["passed"]) or f"{len(sec)} pass")
    fail = failure_tests(gw)
    c("failure-handling tests", all(t["passed"] for t in fail),
      ", ".join(f"{t['id']} {t['detail']}" for t in fail if not t["passed"]) or f"{len(fail)} pass")
    con = contract_tests(gw)
    c("contract tests", all(t["passed"] for t in con), ", ".join(f"{t['id']} {t['detail']}" for t in con if not t["passed"]) or "ok")
    rows, _ = map_test(gw)
    bad = [r for r in rows if not r["match"]]
    c("planned DB map = observed traffic", not bad, "; ".join(f"{r['actor']} R{r['observed_reads']} W{r['observed_writes']}"
                                                             for r in bad)[:400] or f"{len(rows)} rows")
    res = resilience_experiment()
    s3 = next(x for x in res["transient_sweep"] if x["p_fail"] == 0.2)
    c("retry_3 success ~ 1 - p^3", abs(s3["retry_3"]["success"] - s3["analytic_retry_3"]) < 0.01, str(s3))
    o = res["outage_60s"]
    c("breaker cuts calls to a dead dependency", o["retry_3_with_breaker"]["calls_to_dead_dependency"]
      < o["retry_3_no_breaker"]["calls_to_dead_dependency"] / 5, str({k: v["calls_to_dead_dependency"] for k, v in o.items()}))
    c("OpenAPI document is JSON", bool(json.dumps(build_openapi())))
    passed = sum(ok for _, ok, _ in checks)
    if verbose:
        for name, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
        print(f"self-test: {passed}/{len(checks)} passed")
    return passed == len(checks)


def demo(cid):
    S = d57.StableSystem()
    gw = Gateway(S)
    gw.trace_on = True
    run = run_cohort(gw, [d56.COHORT_BY_ID[cid]], faults=False)
    r = run["rows"][cid]
    print(f"{cid} -> application {r['application_id']} ({r['requisition']})")
    for x in gw.trace:
        print(f"  t+{x['t']:>8.3f}s  {x['client'] or '-':<18} {x['method'] or '':<5} {x['path'] or '':<44} "
              f"{x['mode'] or '':<14} {x['status']} {x['code'] or ''}")
    print("decision:", json.dumps(r.get("decision"), ensure_ascii=False))
    print("events received by the orchestrator:", [e["type"] for e in run["receivers"]["orchestrator"].events])


def serve(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    gw = Gateway(d57.StableSystem(), clock=RealClock())
    stop = threading.Event()

    def worker():
        while not stop.is_set():
            job = gw.claim()
            if job:
                gw.run_job(job)
            else:
                gw.deliver(max_rounds=1)
                stop.wait(0.2)

    class H(BaseHTTPRequestHandler):
        def _do(self, method):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(n, MAX_BODY_BYTES + 1)) if n else b""
            try:
                body = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))) if raw else None
                st, hd, env = gw.handle(method, self.path, body, dict(self.headers), raw_len=n)
            except ValueError as e:
                err = ZError("ZE-107", f"body is not valid JSON: {e}", "api", "body")
                st, hd, env = err.http, {}, {"api_version": API_VERSION, "status": "error", "data": None,
                                             "errors": [problem(err, "REQ-NONE")], "warnings": []}
            out = canon(env).encode("utf-8")
            self.send_response(st)
            for k, v in hd.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            self._do("GET")

        def do_POST(self):
            self._do("POST")

        def log_message(self, *a):
            pass
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"Zecpath AI API {API_VERSION} on http://127.0.0.1:{port}/v1 (demo client secrets: see demo_secret())")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop.set()
        srv.server_close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 59 - API & integration planning (Zecpath AI)")
    ap.add_argument("--catalog", action="store_true")
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--demo", metavar="CANDIDATE")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--security", action="store_true")
    ap.add_argument("--resilience", action="store_true")
    ap.add_argument("--openapi", metavar="FILE")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8059)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", metavar="FILE")
    a = ap.parse_args(argv)
    if _SETUP_ERROR:
        print("setup error:", _SETUP_ERROR)
        return 2
    try:
        if a.catalog:
            for s, v in SERVICES.items():
                print(f"{v['name']}  (Days {v['days']}, {v['mode']})")
                for e in ENDPOINTS:
                    if e["service"] == s:
                        print(f"   {e['id']:<6} {e['method']:<5} {e['path']:<44} {e['mode']:<14} {','.join(e['scopes'])}")
            return 0
        if a.openapi:
            with open(a.openapi, "w", encoding="utf-8") as f:
                json.dump(build_openapi(), f, indent=1)
            print("wrote", a.openapi)
            return 0
        if a.resilience:
            print(json.dumps(resilience_experiment(), indent=1))
            return 0
        if a.demo:
            demo(a.demo)
            return 0
        if a.serve:
            serve(a.port)
            return 0
        if a.selftest:
            return 0 if selftest() else 1
        if a.map or a.security or a.realtime:
            gw = Gateway(d57.StableSystem())
            run_cohort(gw)
            if a.map:
                rows, _ = map_test(gw)
                for r in rows:
                    print(f"{'ok ' if r['match'] else 'BAD'} {r['actor']:<22} R: {', '.join(r['observed_reads']):<55} "
                          f"W: {', '.join(r['observed_writes'])}")
            if a.security:
                for t in security_tests(gw):
                    print(f"[{'PASS' if t['passed'] else 'FAIL'}] {t['id']} {t['test']:<60} {t['got']}")
            if a.realtime:
                r = realtime_benchmark(gw)
                print(json.dumps({k: v for k, v in r.items() if k != "samples_ms"}, indent=1))
            return 0
        doc, _ = build(a.out)
        s = doc["summary"]
        for k, v in s.items():
            print(f"  {k}: {v}")
        ok = all(t["passed"] for t in doc["security"]["tests"] + doc["error_handling"]["tests"] + doc["contract_tests"])
        ok = ok and all(p["identical"] for p in doc["integration_run"]["parity_with_day57"])
        return 0 if ok else 1
    except (SetupError, getattr(d56, "SetupError", SetupError)) as e:
        print("setup error:", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
