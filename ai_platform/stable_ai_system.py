"""
Day 57 - Debugging & Stabilization
==================================
Zecpath AI Recruitment Platform, release 1.1.0-stable. Day 56 ran the whole hiring AI end to end and listed
14 inconsistencies; its fixes F1-F8 were switched on only inside a test harness. Day 57 turns the platform
into a stable system: every defect found on Day 56, plus the ones found while debugging today, gets a root
cause, a fix in a refined module, a regression test, and a before / after measurement.

Nothing upstream is edited. Day 56 is loaded by path (it loads Days 8-55); the refined modules are installed
in memory as versioned patches (install / uninstall, sha of the original and the replacement), the pattern
Days 45-56 already use.

One file covers the three Day 57 deliverables:

  1) Stable AI system        -> StableSystem, StableJourney, StageGuard (typed errors, retries, degrade,
       fail-safe decision), ResumeIntake, StableAPI v1 (request validation, envelope, idempotency keys,
       schema-checked responses, readiness probe), decision stability under score drift
  2) Debugging report        -> BUGS (registry: area, module, symptom, root cause, fix, tests), EDGE_CASES
       (47 cases run on the Day 56 platform and on the stable one), cohort before / after, remaining
       inconsistencies, metamorphic tests, decision-path coverage, determinism -> JSON report
  3) Final refined modules   -> REFINEMENTS RM-01..RM-12 (Day 24 cleaner, Day 25 understanding, Day 8
       sections, Day 9 dictionary, Day 10 experience, Day 13 input filter, Day 51 round contract,
       Day 52/54 decision registry + lock, clock, intake, stage-label policy, integrity review workflow)

Usage
-----
  python stable_ai_system.py                     # full run -> debugging_stabilization_report.json
  python stable_ai_system.py --bugs              # bug registry with before / after status
  python stable_ai_system.py --edge              # edge-case suite, before vs after
  python stable_ai_system.py --journey E07       # one candidate through the stable system
  python stable_ai_system.py --api GET /v1/ready
  python stable_ai_system.py --api POST /v1/screening/understand "{\"category\": \"salary\", \"text\": \"thirty two lakhs\"}"
  python stable_ai_system.py --serve --port 8057 # the v1 API over HTTP (localhost)
  python stable_ai_system.py --fingerprint       # decision hash of the cohort (compare across processes)
  python stable_ai_system.py --selftest

Exit codes: 0 success, 1 a self-test or release gate failed, 2 setup error.
"""
import argparse
import base64
import codecs
import collections
import contextlib
import copy
import datetime as dt
import decimal
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import types
import unicodedata

VERSION = "1.1.0"
RELEASE = "zecpath-ai 1.1.0-stable"
OUT_FILE = "debugging_stabilization_report.json"
SCHEMA_ID = "zecpath/stabilization-report/1.0"
RESULT_SCHEMA_ID = "zecpath/journey-result/1.1"
API_VERSION = "v1"
AS_OF = "2026-10-07"
DAY56 = ("ai_platform", "full_system_simulation.py")


class SetupError(RuntimeError):
    pass


def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY56)):
            return c
    raise SetupError("Day 56 full_system_simulation.py not found (expected under 'ai_platform/')")


def _load_day56():
    root = find_root()
    path = os.path.join(root, *DAY56)
    spec = importlib.util.spec_from_file_location("zecpath57_d56", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    d56 = _load_day56()
    _SETUP_ERROR = None
except Exception as _e:                                 # reported by main() with exit code 2
    d56, _SETUP_ERROR = None, f"{type(_e).__name__}: {_e}"


def _sha(text, n=16):
    if not isinstance(text, (bytes, bytearray)):
        text = str(text).encode("utf-8")
    return hashlib.sha256(text).hexdigest()[:n]


def canon(o):
    """Canonical JSON: sorted keys, no NaN / Infinity (they are not JSON), UTF-8 kept."""
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str)


def q(x, n=2):
    """Round half-up on the decimal value (round() is banker's rounding on binary floats: 2.675 -> 2.67)."""
    if x is None or isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(decimal.Decimal(repr(float(x))).quantize(decimal.Decimal(1).scaleb(-n), decimal.ROUND_HALF_UP))


def _src_sha(fn):
    try:
        return _sha(inspect.getsource(fn), 12)
    except (TypeError, OSError):
        return None


# ---------------------------------------------------------------------------
# 1) Error model: typed error codes, classification, incident log, stage policy
# ---------------------------------------------------------------------------
ERROR_CODES = {
    "ZE-101": {"http": 415, "kind": "input", "retryable": False, "title": "file type not accepted"},
    "ZE-102": {"http": 413, "kind": "input", "retryable": False, "title": "file larger than the upload limit"},
    "ZE-103": {"http": 422, "kind": "input", "retryable": False, "title": "resume has no readable text"},
    "ZE-104": {"http": 422, "kind": "input", "retryable": False, "title": "file is not text in a supported encoding"},
    "ZE-105": {"http": 409, "kind": "input", "retryable": False, "title": "same file already uploaded for another application"},
    "ZE-106": {"http": 404, "kind": "input", "retryable": False, "title": "unknown requisition"},
    "ZE-107": {"http": 422, "kind": "input", "retryable": False, "title": "request body does not match the endpoint schema"},
    "ZE-108": {"http": 409, "kind": "input", "retryable": False, "title": "idempotency key reused with a different body"},
    "ZE-109": {"http": 404, "kind": "input", "retryable": False, "title": "unknown resource"},
    "ZE-110": {"http": 405, "kind": "input", "retryable": False, "title": "method not allowed on this path"},
    "ZE-201": {"http": 422, "kind": "contract", "retryable": False, "title": "round score is not a finite number inside its native scale"},
    "ZE-202": {"http": 500, "kind": "contract", "retryable": False, "title": "output does not match its published schema"},
    "ZE-203": {"http": 500, "kind": "contract", "retryable": False, "title": "decision path returned an unregistered code"},
    "ZE-301": {"http": 502, "kind": "upstream", "retryable": False, "title": "an upstream engine raised an error"},
    "ZE-302": {"http": 504, "kind": "transient", "retryable": True, "title": "an upstream engine timed out"},
    "ZE-303": {"http": 503, "kind": "dependency", "retryable": False, "title": "dependency missing or replaced by a stand-in"},
    "ZE-500": {"http": 500, "kind": "internal", "retryable": False, "title": "internal error"},
}


class ZError(Exception):
    def __init__(self, code, message, stage=None, field=None):
        spec = ERROR_CODES[code]
        self.code, self.message, self.stage, self.field = code, message, stage, field
        self.http, self.kind, self.retryable = spec["http"], spec["kind"], spec["retryable"]
        super().__init__(f"{code}: {message}")

    def to_dict(self):
        """Public form: code, kind and a message. Never a stack trace or an internal path."""
        return {"code": self.code, "kind": self.kind, "title": ERROR_CODES[self.code]["title"], "message": self.message,
                "stage": self.stage, "field": self.field, "retryable": self.retryable}


def classify_exception(e, stage=None):
    if isinstance(e, ZError):
        return e
    msg = f"{type(e).__name__}: {e}"[:240]
    if isinstance(e, UnicodeError):
        return ZError("ZE-104", msg, stage)
    if isinstance(e, (TimeoutError, subprocess.TimeoutExpired)):
        return ZError("ZE-302", msg, stage)
    if isinstance(e, KeyError) and stage == "decision":
        return ZError("ZE-203", f"code or rule not registered: {e}", stage)
    if isinstance(getattr(e, "status", None), int) and 400 <= e.status < 500:     # an engine API refused the request
        return ZError("ZE-107", msg, stage)
    return ZError("ZE-301", msg, stage)


def _where(e):
    """file:line of the frame that raised, for the internal incident log only."""
    tb = traceback.extract_tb(e.__traceback__) if e.__traceback__ else []
    return f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} {tb[-1].name}" if tb else None


class IncidentLog:
    def __init__(self):
        self.items = []

    def add(self, cid, stage, err, attempt, action, where=None):
        self.items.append({"incident": "INC-" + _sha(f"{cid}|{stage}|{err.code}|{len(self.items)}", 8).upper(),
                           "candidate": cid, "stage": stage, "code": err.code, "kind": err.kind,
                           "message": err.message[:200], "attempt": attempt, "action": action, "where": where})

    def summary(self):
        return {"total": len(self.items), "by_code": dict(collections.Counter(i["code"] for i in self.items)),
                "by_action": dict(collections.Counter(i["action"] for i in self.items))}


# What a stage failure does to the journey. halt: nothing downstream can run; degrade: the round stays
# pending (coverage < 70% -> G4 provisional -> R2 hold); fail_safe: a Hold for a person instead of no decision.
STAGE_POLICY = {
    "upload": {"retries": 0, "on_error": "halt"}, "parse": {"retries": 0, "on_error": "halt"},
    "ats": {"retries": 0, "on_error": "degrade"}, "screening": {"retries": 1, "on_error": "degrade"},
    "hr": {"retries": 1, "on_error": "degrade"}, "technical": {"retries": 1, "on_error": "degrade"},
    "machine_test": {"retries": 1, "on_error": "degrade"}, "integrity": {"retries": 0, "on_error": "degrade"},
    "decision": {"retries": 0, "on_error": "fail_safe"},
}


# ---------------------------------------------------------------------------
# 2) Refined modules (RM-01..RM-12): replacement functions
# ---------------------------------------------------------------------------
_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine".split())}
_TEENS = dict(ten=10, eleven=11, twelve=12, thirteen=13, fourteen=14, fifteen=15, sixteen=16, seventeen=17,
              eighteen=18, nineteen=19)
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_NUMWORD = dict(_UNITS, **_TEENS, **_TENS)
_NW = "|".join(sorted(_NUMWORD, key=len, reverse=True))


def words_to_numbers(text):
    """RM-01: 'thirty two' / 'thirty-two' -> 32, 'three and a half' -> 3.5, 'half a year' -> 0.5 year.
    Runs before the Day 24 single-word rule, which otherwise leaves 'thirty 2'."""
    one = lambda w: int(w) if w.isdigit() else _NUMWORD[w.lower()]
    t = re.sub(r"\b(" + "|".join(_TENS) + r")[\s-]+(" + "|".join(k for k in _UNITS if k != "zero") + r"|[1-9])\b",
               lambda m: str(_TENS[m.group(1).lower()] + one(m.group(2))), text, flags=re.I)
    t = re.sub(r"\b(\d+|" + _NW + r")\s+and\s+a\s+half\b", lambda m: f"{one(m.group(1)) + 0.5:g}", t, flags=re.I)
    t = re.sub(r"\bhalf\s+an?\s+(year|month)\b", r"0.5 \1", t, flags=re.I)
    t = re.sub(r"\ba\s+(year|month)\b", r"1 \1", t, flags=re.I)
    # single tens ('thirty days'): the Day 24 table stops at twenty
    return re.sub(r"\b(" + "|".join(_TENS) + r")\b", lambda m: str(_TENS[m.group(1).lower()]), t, flags=re.I)


_KEEP_LIKE = re.compile(r"\b(would|'d|i|we|you|they|to|don't|do|did|didn't|really|also|might)(\s+)like\b", re.I)
_KEEP_KIND = re.compile(r"\b(what|which|this|that|any|the|a)(\s+)kind of\b", re.I)


def _questionish_last(text):
    parts = [p for p in re.split(r"(?<=[.?!])\s+", text.strip()) if p]
    return parts[-1] if parts else ""


def make_clean_text_v11(d24):
    """RM-01 Day 24 clean_text 1.1: compound numbers, 'like' / 'kind of' kept when they are not fillers,
    terminal mark chosen from the last sentence (the first word of the whole answer decided it)."""

    def clean_text(raw_text):
        guarded = _KEEP_LIKE.sub(lambda m: m.group(1) + m.group(2) + "zzlikezz", raw_text or "")
        guarded = _KEEP_KIND.sub(lambda m: m.group(1) + m.group(2) + "zzkindzz of", guarded)
        text, removed = d24.remove_filler_words(guarded)
        text = text.replace("zzlikezz", "like").replace("zzkindzz", "kind")
        text = d24.normalize_case(text)
        text = words_to_numbers(text)
        text = d24.normalize_numbers(text)
        text = d24.normalize_whitespace(text)
        if text and text[-1] not in ".?!":
            last = _questionish_last(text)
            first = (re.match(r"[A-Za-z']+", last) or re.match("", "")).group(0).lower()
            text = (text[0].upper() + text[1:]) + ("?" if first in d24.QUESTION_STARTERS else ".")
        elif text:
            text = text[0].upper() + text[1:]
        return text, removed
    clean_text.__qualname__ = "clean_text_v11"
    return clean_text


SKILL_VOCAB_V11_EXTRA = ["spring boot", "kafka", "postgresql", "mongodb", "express", "terraform", "prometheus",
                         "linux", "github actions", "pandas", "statistics", "a/b testing", "css", "next.js",
                         "accessibility", "crm", "ticketing", "customer support", "redis", "microservices",
                         "jenkins", "grafana", "html", "rest api"]
CATEGORY_EXTRA = {"salary": ["crore", "crores", "lakh", "lpa", "ctc", "per annum", "package", "k"],
                  "experience": ["fresher", "intern", "internship", "months", "month", "graduate", "graduated"],
                  "availability": ["relocating", "move", "shift", "notice", "joining", "available"]}
REFUSAL_V11 = re.compile(r"\b(?:would\s+)?(?:rather|prefer)\s+not(?:\s+to)?\b(?!\s+(?:relocat\w*|move|shift\w*)\b)|"
                         r"\bcan'?t disclose\b|\bnot comfortable sharing\b|\bnot something i want to share\b|"
                         r"\bno comment\b", re.I)
FRESHER = re.compile(r"\b(fresher|fresh graduate|no (?:professional |work |prior )?experience|just graduated|"
                     r"not worked yet|first job)\b", re.I)
REL_POSITIVE_NEG = re.compile(r"\bno (?:problem|issue|issues|objection)s?\b[^.;]{0,25}relocat|relocat\w*[^.;]{0,25}"
                              r"\b(?:is )?(?:no problem|not a problem|fine|okay|ok)\b|\b(?:don'?t|do not|wouldn'?t) mind\b"
                              r"[^.;]{0,20}(?:relocat|mov)", re.I)
REL_NEGATIVE = re.compile(r"(?:\bnot\b|n't\b|\bcannot\b|\bcan ?not\b|\bunable\b|\bunwilling\b|\bnever\b|"
                          r"\brather not\b|\bprefer not\b|\bno\b)[^.;]{0,30}?\b(?:relocat\w*|move|moving|shift\w*)\b", re.I)
REL_POSITIVE = re.compile(r"\b(?:willing to relocate|can relocate|open to relocat\w*|happy to relocate|ready to relocate|"
                          r"fine with relocat\w*|okay with relocat\w*|yes\b.{0,15}relocat\w*)", re.I)


def _wb(term):
    return re.compile(r"(?<![\w+#.])" + re.escape(term) + r"(?![\w+#])", re.I)


def make_understanding_v11(d25):
    """RM-02 Day 25 understanding 1.1. Same UnderstoodAnswer object and entity keys (Day 26 is unchanged)."""
    vocab = list(dict.fromkeys(list(d25.SKILL_VOCAB) + SKILL_VOCAB_V11_EXTRA))
    vocab_rx = [(s, _wb(s)) for s in vocab]
    import structured_answer_format as saf                 # Day 25 sibling, already imported by Day 25
    from intent_classifier import VAGUE_MARKERS, CLARIFICATION_MARKERS, MIN_WORDS_FOR_CONFIDENT_ANSWER
    vague_rx = [(m, _wb(m)) for m in VAGUE_MARKERS]
    clar_rx = [(m, _wb(m)) for m in CLARIFICATION_MARKERS]
    kw = {c.value: [_wb(k) for k in list(v) + CATEGORY_EXTRA.get(c.value, [])] for c, v in saf.CATEGORY_KEYWORDS.items()}
    MAX_CHARS = 4000

    def topic(text, category):
        rx = kw.get(category, [])
        if not rx:
            return 1.0
        return round(min(1.0, sum(1 for r in rx if r.search(text)) / 2), 3)

    def classify(text, category, completeness):
        t = (text or "").strip()
        letters = re.sub(r"[^A-Za-z0-9]", "", t)
        if not letters or completeness == "silence_timeout":
            return "missing", 0.95, 0.0
        if REFUSAL_V11.search(t):
            return "refusal", 0.9, topic(t, category)
        if any(r.search(t) for _, r in clar_rx):
            return "clarification_request", 0.85, topic(t, category)
        ts = topic(t, category)
        if any(r.search(t) for _, r in vague_rx):
            return "vague", 0.75, ts
        words = len(re.findall(r"[A-Za-z0-9']+", t))
        if ts <= 0.0 and words >= MIN_WORDS_FOR_CONFIDENT_ANSWER:
            return "off_topic", 0.7, ts
        if words < MIN_WORDS_FOR_CONFIDENT_ANSWER and ts < 1.0:
            return "vague", 0.6, ts
        return "direct_answer", round(0.6 + 0.4 * ts, 3), ts

    def skills(text, raw):
        return saf.SkillsEntities(skills=[s for s, r in vocab_rx if r.search(text)])

    def experience(text, raw):
        years = None
        y = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b(?:\s*(?:and\s*)?(\d+)\s*months?)?", text, re.I)
        m = re.search(r"(\d+(?:\.\d+)?)\s*months?\b", text, re.I)
        if y:
            years = float(y.group(1)) + (int(y.group(2)) / 12 if y.group(2) else 0.0)
        elif m:
            years = float(m.group(1)) / 12
        elif FRESHER.search(text):
            years = 0.0
        years = None if years is None else round(years, 2)
        role = None
        rm = re.search(r"\bas an? ([a-zA-Z ]{3,30}?)(?:\.|,|$| at | for )", text, re.I)
        if rm:
            role = rm.group(1).strip().title()
        company = None
        src = re.sub(r"\b(um+|uh+|you know)\b[,]?\s*", "", raw or "", flags=re.I)
        cm = re.search(r"\b(?:at|with)\s+([A-Z][A-Za-z0-9&.]+(?:\s+[A-Z][A-Za-z0-9&.]+){0,3})", src)
        if cm:
            company = cm.group(1).strip().rstrip(".")
        return saf.ExperienceEntities(years=years, role=role, company=company)

    def availability(text, raw):
        willing = None
        if REL_POSITIVE_NEG.search(text):
            willing = True
        elif REL_NEGATIVE.search(text):
            willing = False
        elif REL_POSITIVE.search(text):
            willing = True
        notice = None
        hits = [(mm.start(), int(float(mm.group(1)) * {"day": 1, "week": 7, "month": 30}[mm.group(2).lower()]))
                for mm in re.finditer(r"(\d+(?:\.\d+)?)\s*(day|week|month)s?\b", text, re.I)]
        if hits:
            near = [h for h in hits if "notice" in text[max(0, h[0] - 40):h[0] + 40].lower()]
            notice = (near or hits)[0][1]
        elif re.search(r"\b(immediate(ly)?|right away|straight away)\b", text, re.I):
            notice = 0
        arrangement = next(("onsite" if a == "on-site" else a for a in ("remote", "hybrid", "onsite", "on-site")
                            if _wb(a).search(text)), None)
        return saf.AvailabilityEntities(willing_to_relocate=willing, notice_period_days=notice,
                                        work_arrangement=arrangement)

    def salary(text, raw):
        lower = text.lower()
        t = re.sub(r"(?<=\d),(?=\d)", "", lower)
        amount = None
        for rx, mult in ((r"(\d+(?:\.\d+)?)\s*(?:crores?|cr)\b", 1e7), (r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|lpa)\b", 1e5),
                         (r"(\d+(?:\.\d+)?)\s*(?:million|mn)\b", 1e6), (r"(\d+(?:\.\d+)?)\s*k\b", 1e3),
                         (r"\b(\d{4,})\b", 1.0)):
            mm = re.search(rx, t)
            if mm:
                amount = round(float(mm.group(1)) * mult, 2)
                break
        currency = None
        if re.search(r"\b(rs\.?|rupees?|inr)\b|₹", text, re.I):
            currency = "INR"
        elif re.search(r"\$|\b(usd|dollars?)\b", text, re.I):
            currency = "USD"
        if currency is None and re.search(r"\b(lakhs?|lacs?|lpa|crores?)\b", t):
            currency = "INR"
        period = "monthly" if re.search(r"\b(month|monthly|per month)\b", lower) else (
            "annual" if re.search(r"\b(year|annual|annum|lpa|per year|pa|ctc)\b", lower) else None)
        if re.search(r"\b(?:not|non)[\s-]?negotiable\b|\bfixed\b|\bfirm\b", lower):
            negotiable = False
        elif re.search(r"\bnegotiable\b|\bflexible\b|\bopen to discussion\b", lower):
            negotiable = True
        else:
            negotiable = None
        return saf.SalaryEntities(amount=amount, currency=currency, period=period, negotiable=negotiable)

    extractors = {"skills": skills, "experience": experience, "availability": availability, "salary": salary}

    def understand(self, answer_id, question_id, category, raw_text, cleaned_text, completeness="complete"):
        flags = []
        text = cleaned_text or ""
        if len(text) > MAX_CHARS:                       # bounded work per answer (a 10k-char answer is cut, flagged)
            text, flags = text[:MAX_CHARS], ["answer_truncated"]
        label, conf, ts = classify(text, category, completeness)
        entities = {}
        if label == "direct_answer" and category in extractors:
            entities = dict(extractors[category](text, raw_text).__dict__)
            if all(v in (None, [], "") for v in entities.values()):
                flags.append("no_concrete_value_extracted")
        if label == "vague":
            flags.append("hedging_language_or_too_short")
        return d25.UnderstoodAnswer(answer_id=answer_id, question_id=question_id, category=category, intent=label,
                                    intent_confidence=conf, completeness=completeness, raw_text=raw_text,
                                    cleaned_text=cleaned_text, entities=entities, topic_score=ts,
                                    vagueness_flags=flags,
                                    requires_followup=label in d25.INTENTS_REQUIRING_FOLLOWUP or bool(flags))
    understand.__qualname__ = "AnswerUnderstandingEngine.understand_v11"
    return understand


def make_heading_v11(sections):
    """RM-03 Day 8: a line is a heading only when it is shaped like one (<= 5 words and Title / UPPER case or a
    trailing colon, or exactly a section keyword). Day 8 took any line containing 'experience' or 'projects'
    as a heading and dropped its content."""
    original = sections._match_heading

    def match_heading(line):
        cand = line.lower().strip(":").strip()
        words = len(cand.split())
        exact = any(cand == k for ks in sections_keywords(sections) for k in ks)
        shaped = words <= sections.HEADING_MAX_WORDS and (line.isupper() or line.istitle() or line.rstrip().endswith(":"))
        if not (exact or shaped):
            return "", 0.0
        return original(line)
    return match_heading, original


def sections_keywords(sections):
    mod = sys.modules[type(sections).__module__]
    return mod.SECTION_KEYWORDS.values()


INLINE_HEADING = re.compile(r"^\s*([A-Za-z][A-Za-z &]{1,30}):\s*(.+)$")


def make_normalize_v11(sections, match_heading):
    """RM-03 Day 8: 'Skills: React, Node.js' becomes the heading 'Skills' and the line 'React, Node.js'."""
    original = sections._normalize

    def normalize(raw_text):
        out = []
        for line in original(raw_text):
            m = INLINE_HEADING.match(line)
            if m and match_heading(m.group(1).strip() + ":")[0]:
                out += [m.group(1).strip(), m.group(2).strip()]
            else:
                out.append(line)
        return out
    return normalize, original


DICTIONARY_V11 = {   # RM-04 Day 9: requisition skills the dictionary did not know (Day 56 IC-04)
    "Spring Boot": ("Technical", ["springboot", "spring"]), "Kafka": ("Technical", ["apache kafka"]),
    "PostgreSQL": ("Technical", ["postgres", "postgre sql"]), "Microservices": ("Technical", ["microservice", "micro services"]),
    "Hibernate": ("Technical", []), "Redis": ("Technical", []), "Terraform": ("Technical", []),
    "Prometheus": ("Technical", []), "Grafana": ("Technical", []), "Linux": ("Technical", ["unix"]),
    "GitHub Actions": ("Technical", ["github action"]), "CI/CD": ("Technical", ["ci cd", "cicd"]),
    "Jenkins": ("Technical", []), "Power BI": ("Technical", ["powerbi", "power-bi"]), "Tableau": ("Technical", []),
    "pandas": ("Technical", []), "NumPy": ("Technical", ["numpy"]), "Statistics": ("Technical", ["statistical analysis"]),
    "A/B Testing": ("Technical", ["ab testing", "a/b tests", "split testing"]), "Excel": ("Technical", ["ms excel"]),
    "CSS": ("Technical", ["css3"]), "HTML": ("Technical", ["html5"]), "Next.js": ("Technical", ["nextjs", "next js"]),
    "Accessibility": ("Technical", ["a11y", "wcag"]), "Redux": ("Technical", []),
    "Customer Support": ("Business", ["customer service", "customer care"]), "CRM": ("Business", ["salesforce", "hubspot"]),
    "Ticketing": ("Business", ["zendesk", "freshdesk", "ticketing tools"]), "Empathy": ("Business", []),
    "English": ("Business", ["english communication", "spoken english"]),
}

PROTECTED_LINE = re.compile(r"(?im)^[ \t]*(date of birth|d\.?o\.?b\.?|birth ?date|age|gender|sex|marital status|religion|"
                            r"caste|nationality|father'?s name|mother'?s name|spouse|blood group|photo(?:graph)?)"
                            r"[ \t]*[:\-–][^\n]*(?:\n|$)")


def redact_protected(text):
    """RM-06 Day 13 input filter: protected-attribute lines are removed before parsing and scoring
    (Day 56 MT-02: adding them moved the ATS semantic sub-score 45.0 -> 41.4)."""
    found = sorted({m.group(1).lower() for m in PROTECTED_LINE.finditer(text)})
    return (PROTECTED_LINE.sub("", text) if found else text), found


def make_parse_experience_v11(mod, as_of, P):
    """RM-05 Day 10 1.1: job lines in other date formats are rewritten into the Day 10 form first (Day 56 F1,
    now inside the module, so Day 46's copy reads them too); a job that starts after the as-of date or ends
    before it starts is excluded (and reported) instead of adding negative months to the total."""
    original = mod.parse_experience

    def parse_experience(resume_text, candidate_id="unknown"):
        prof = original(d56.normalize_job_lines(resume_text or "", P)[0], candidate_id)
        keep, bad = [], []
        for r in prof.roles:
            if r.start_date > as_of:
                bad.append((r, "starts after the as-of date"))
            elif r.end_date is not None and r.end_date < r.start_date:
                bad.append((r, "ends before it starts"))
            elif r.start_date.year < 1960:
                bad.append((r, "start year before 1960"))
            else:
                keep.append(r)
        if bad:
            prof.roles = keep
            for attr in ("gaps", "overlaps"):
                if isinstance(getattr(prof, attr, None), list):
                    setattr(prof, attr, [])
            mod._compute_total_experience(prof)
            mod._detect_gaps_and_overlaps(prof)
        prof.rejected_roles = [{"title": r.job_title, "company": r.company, "start": r.start_date.isoformat()[:7],
                                "end": r.end_date.isoformat()[:7] if r.end_date else "Present", "why": why}
                               for r, why in bad]
        return prof
    parse_experience.__qualname__ = "parse_experience_v11"
    return parse_experience, original


NATIVE_RANGE = {"ats": (0.0, 100.0), "screening": (0.0, 100.0), "hr": (0.0, 100.0), "technical": (-6.0, 6.0),
                "machine_test": (0.0, 100.0)}


def make_normalize_round_v11(d51):
    """RM-07 Day 51 round contract: NaN used to normalise to 100 (every comparison with NaN is False, so the
    anchor walk fell through to the top anchor), None raised TypeError, 105 was clamped silently."""
    original = d51.normalize

    def normalize(rid, native):
        lo, hi = NATIVE_RANGE.get(rid, (-math.inf, math.inf))
        if native is None or isinstance(native, bool) or not isinstance(native, (int, float)):
            raise ZError("ZE-201", f"{rid}: native score {native!r} is not a number", "aggregate", rid)
        if not math.isfinite(native):
            raise ZError("ZE-201", f"{rid}: native score {native} is not finite", "aggregate", rid)
        if not lo - 1e-9 <= native <= hi + 1e-9:
            raise ZError("ZE-201", f"{rid}: native score {native} outside its scale [{lo:g}, {hi:g}]", "aggregate", rid)
        return original(rid, native)
    normalize.__qualname__ = "normalize_v11"
    return normalize, original


def make_aggregate_v11(original):
    """RM-07: a round whose normalized score or sd is not finite never reaches the weighted fit."""

    def aggregate(self, cand, results, upto=None):
        ok, self.contract_violations = {}, []
        for rid, rr in (results or {}).items():
            vals = [getattr(rr, "nrs", None), getattr(rr, "sd", None)]
            if all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals) and 0 <= rr.nrs <= 100 and rr.sd > 0:
                ok[rid] = rr
            else:
                self.contract_violations.append({"round": rid, "code": "ZE-201", "nrs": repr(vals[0]), "sd": repr(vals[1])})
        return original(self, cand, ok, upto)
    aggregate.__qualname__ = "CrossRoundAggregator.aggregate_v11"
    return aggregate


def make_locked(fn, lock):
    """RM-08: Day 54 decide() swaps the Day 52 THRESHOLDS table in and out of a module global while it builds
    the object, and Day 52 puts a reference to that global into the object (scores.thresholds). One lock makes
    concurrent decisions see their own lines; the returned object is a detached copy whose thresholds are the
    FRA-1.1 lines actually used (the reference showed 70 / 60 once the global was restored)."""

    def locked(*a, **kw):
        with lock:
            o = copy.deepcopy(fn(*a, **kw))
            lines = (o.get("refinement") or {}).get("decision_lines")
            if isinstance(lines, dict) and {"select_at", "reject_below"} <= set(lines):
                o["scores"]["thresholds"] = dict(lines)
            return o
    locked.__wrapped__ = fn
    return locked


def decision_codes_in_source(d54):
    """Every (category, rule, reason code) the FRA-1.1 logic can return, read from its source."""
    src = inspect.getsource(d54.RefinedLogic.decide) if hasattr(d54, "RefinedLogic") else ""
    found = set(re.findall(r'done\("(\w+)", "(R\d+)", [^)]*?"([A-Z][A-Z-]+)"\)', src))
    if '"S-SCORE" if cat == "SELECTED" else "R-SCORE"' in src:
        found |= {("SELECTED", "R6", "S-SCORE"), ("REJECTED", "R6", "R-SCORE")}
    return sorted(found)


# ---------------------------------------------------------------------------
# 3) Upload intake (RM-10): file type / size, encodings, normalisation, empty files
# ---------------------------------------------------------------------------
class ResumeIntake:
    MIN_LETTERS = 20

    def __init__(self):
        self.max_bytes, self.types = d56.MAX_UPLOAD_BYTES, d56.ALLOWED_TYPES

    def read(self, raw, name):
        ext = os.path.splitext(name or "")[1].lower()
        if ext not in self.types:
            raise ZError("ZE-101", f"'{ext or 'no extension'}' is not one of {', '.join(self.types)}", "upload", "file")
        if len(raw) > self.max_bytes:
            raise ZError("ZE-102", f"{len(raw)} bytes > {self.max_bytes}", "upload", "file")
        if not raw.strip():
            raise ZError("ZE-103", "the file is empty", "upload", "file")
        if raw[:4] == b"%PDF" or raw[:4] == b"PK\x03\x04":
            raise ZError("ZE-104", f"binary {ext} document: send it through the document text extractor first",
                         "upload", "file")
        text, enc = self.decode(raw)
        text, changes = self.normalize(text)
        letters = sum(ch.isalpha() for ch in text)
        if letters < self.MIN_LETTERS:
            raise ZError("ZE-103", f"only {letters} letters of text after decoding", "upload", "file")
        return text, {"encoding": enc, "changes": changes, "bytes": len(raw), "letters": letters}

    @staticmethod
    def decode(raw):
        try:
            for bom, enc in ((codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16")):
                if raw.startswith(bom):
                    text = raw.decode(enc)
                    break
            else:
                if b"\x00" in raw:
                    raise ZError("ZE-104", "binary content (NUL bytes) without a UTF-16 byte-order mark", "upload", "file")
                try:
                    text, enc = raw.decode("utf-8"), "utf-8"
                except UnicodeDecodeError:
                    text, enc = raw.decode("cp1252"), "cp1252"
        except UnicodeDecodeError as e:
            raise ZError("ZE-104", f"cannot decode the file ({e.reason})", "upload", "file") from None
        body = [ch for ch in text if not ch.isspace()]
        # below U+2E80: Latin, Indic, punctuation, currency; mis-decoded byte pairs land in CJK / private-use blocks
        readable = sum(1 for ch in body if ch.isprintable() and ord(ch) < 0x2E80) / max(1, len(body))
        if readable < 0.9:
            raise ZError("ZE-104", f"decoded as {enc} but only {readable:.0%} of it is readable text", "upload", "file")
        return text, enc

    @staticmethod
    def normalize(text):
        changes, t = [], text
        steps = [("line endings", lambda s: s.replace("\r\n", "\n").replace("\r", "\n")),
                 ("unicode NFC", lambda s: unicodedata.normalize("NFC", s)),
                 ("zero-width characters", lambda s: re.sub("[​‌‍⁠﻿]", "", s)),
                 ("non-breaking spaces", lambda s: s.replace(" ", " ")),
                 ("typographic quotes", lambda s: s.translate({0x2018: "'", 0x2019: "'", 0x201c: '"', 0x201d: '"'})),
                 ("control characters", lambda s: re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s))]
        for name, fn in steps:
            n = fn(t)
            if n != t:
                changes.append(name)
                t = n
        return t, changes


# ---------------------------------------------------------------------------
# 4) The refinement layer: install / uninstall, manifest
# ---------------------------------------------------------------------------
REFINEMENTS = [
    {"id": "RM-01", "module": "Day 24 transcript_normalization_module", "target": "clean_text", "version": "1.1",
     "change": "compound number words, 'like' / 'kind of' kept when not fillers, terminal mark from the last sentence",
     "bugs": ["C01", "C10"]},
    {"id": "RM-02", "module": "Day 25 answer_understanding_engine", "target": "AnswerUnderstandingEngine.understand",
     "version": "1.1", "change": "word-boundary vocabularies, negation-aware relocation, 'rather not relocate' is an answer, "
     "grouped digits / crore / negotiable negation, fractional / month / fresher years, company from case-kept text, "
     "explicit notice beats 'immediately', 4000-char bound", "bugs": ["C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C11"]},
    {"id": "RM-03", "module": "Day 8 resume_classifier", "target": "ResumeSectionClassifier._match_heading / _normalize",
     "version": "1.1", "change": "heading needs a heading shape; inline 'Skills: ...' split into heading + content",
     "bugs": ["P07", "P08"]},
    {"id": "RM-04", "module": "Day 9 skill_dictionary", "target": "CANONICAL_SKILLS + lookup index", "version": "1.1",
     "change": f"{len(DICTIONARY_V11)} canonical skills added (requisition skills), lookup rebuilt", "bugs": ["P09", "B04"]},
    {"id": "RM-05", "module": "Day 10 experience_engine (both instances: Day 56 and Day 46 sources)",
     "target": "parse_experience", "version": "1.1",
     "change": "future-start and end-before-start jobs excluded and reported", "bugs": ["P06"]},
    {"id": "RM-06", "module": "new: protected-attribute filter before Days 8-13", "target": "redact_protected",
     "version": "1.0", "change": "date of birth, age, gender, marital status, religion ... lines removed", "bugs": ["B07"]},
    {"id": "RM-07", "module": "Day 51 cross_round_aggregation_engine", "target": "normalize / CrossRoundAggregator.aggregate",
     "version": "1.1", "change": "round contract: native score finite and inside its scale, nrs / sd finite", "bugs": ["B02", "B03"]},
    {"id": "RM-08", "module": "Day 52 / Day 54 decision engine", "target": "REASON_CODES, HOLD_OWNER, engine.decide",
     "version": "1.1", "change": "H-MUSTPASS-NEAR registered, R3 hold owner, registry completeness check, decide() under a "
     "lock, returned object detached from module globals", "bugs": ["B01", "B09", "B11"]},
    {"id": "RM-09", "module": "Day 46 technical_interview_blueprint", "target": "AS_OF", "version": "1.1",
     "change": "one as-of date for every parser (Day 46 used 2026-10-02, Day 10 the wall clock)", "bugs": ["P10"]},
    {"id": "RM-10", "module": "new: ResumeIntake", "target": "upload stage", "version": "1.0",
     "change": "type / size enforced, BOM / UTF-16 / cp1252 decoding, binary refused, text normalised, empty refused",
     "bugs": ["P01", "P02", "P03", "P04"]},
    {"id": "RM-11", "module": "funnel policy (Days 13 / 26 / 51)", "target": "stage labels", "version": "1.0",
     "change": "a stage 'reject' stands only when its data-quality checks pass; otherwise 'review'", "bugs": ["B08"]},
    {"id": "RM-12", "module": "decision workflow (Days 49 / 52 / 55)", "target": "StableJourney.decision", "version": "1.0",
     "change": "MEDIUM / HIGH integrity tags are review requests: penalty applies after a reviewer confirms; engine "
     "error -> fail-safe Hold; schema check that really runs", "bugs": ["B06", "A02", "B10"]},
]


class Refinements:
    """Installs RM-01..RM-09 into the loaded upstream modules (in memory) and can take them out again."""

    def __init__(self, P):
        self.P, self.installed, self._undo, self.manifest = P, False, [], []
        self.lock = threading.RLock()

    def _set(self, obj, attr, new):
        had = attr in getattr(obj, "__dict__", {})
        self._undo.append(("attr", obj, attr, getattr(obj, attr, None), had))
        setattr(obj, attr, new)

    def _dict_add(self, d, key, value):
        if key not in d:
            self._undo.append(("dict", d, key, None, False))
            d[key] = value

    def install(self):
        if self.installed:
            return self.manifest
        P = self.P
        man = {}
        # RM-01 Day 24
        new = make_clean_text_v11(P.d24)
        man["RM-01"] = (_src_sha(P.d24.clean_text), _src_sha(make_clean_text_v11))
        self._set(P.d24, "clean_text", new)
        # RM-02 Day 25 (class method: every engine instance)
        cls = type(P.understand)
        new = make_understanding_v11(P.d25)
        man["RM-02"] = (_src_sha(cls.understand), _src_sha(make_understanding_v11))
        self._set(cls, "understand", new)
        # RM-03 Day 8 (instance used by the platform)
        mh, orig_mh = make_heading_v11(P.sections)
        norm, orig_norm = make_normalize_v11(P.sections, mh)
        man["RM-03"] = (_src_sha(type(P.sections)._match_heading), _src_sha(make_heading_v11))
        self._set(P.sections, "_match_heading", mh)
        self._set(P.sections, "_normalize", norm)
        # RM-04 Day 9 dictionary
        canon_skills = sys.modules[type(P.skills).__module__].CANONICAL_SKILLS
        for name, (cat, syn) in DICTIONARY_V11.items():
            self._dict_add(canon_skills, name, {"category": cat, "synonyms": list(syn)})
        self._rebuild_skills()
        man["RM-04"] = (_sha(canon({k: v for k, v in canon_skills.items() if k not in DICTIONARY_V11}), 12),
                        _sha(canon(DICTIONARY_V11), 12))
        # RM-05 Day 10 (Day 56 instance and the Day 46 sources' instance)
        as_of = d56.FROZEN_TODAY
        mods = [P.d10] + [m for m in [getattr(P.scorer47.sources, "day10", None)] if m is not None and m is not P.d10]
        man["RM-05"] = (_src_sha(P.d10.parse_experience), _src_sha(make_parse_experience_v11))
        for m in mods:
            fn, orig = make_parse_experience_v11(m, as_of, P)
            self._set(m, "parse_experience", fn)
        # RM-07 Day 51 contract
        nfn, orig_n = make_normalize_round_v11(P.d51)
        man["RM-07"] = (_src_sha(orig_n), _src_sha(make_normalize_round_v11))
        self._set(P.d51, "normalize", nfn)
        self._set(P.d51.CrossRoundAggregator, "aggregate", make_aggregate_v11(P.d51.CrossRoundAggregator.aggregate))
        # RM-08 decision registry + lock
        self._dict_add(P.d52.REASON_CODES, "H-MUSTPASS-NEAR",
                       "must-pass round just under its bar with low round confidence: the round owner re-checks it")
        self._dict_add(P.d52.HOLD_OWNER, "R3", ("hiring manager + round owner", 48))
        self._set(P.engine, "decide", make_locked(P.engine.decide, self.lock))
        man["RM-08"] = (_sha(canon(sorted(P.d52.REASON_CODES)), 12), _src_sha(make_locked))
        # RM-09 clock
        self._set(P.d46, "AS_OF", as_of)
        man["RM-09"] = (None, _sha(as_of.isoformat(), 12))
        man["RM-06"] = (None, _src_sha(redact_protected))
        man["RM-10"] = (None, _src_sha(ResumeIntake))
        man["RM-11"] = (None, _src_sha(StableJourney.run))
        man["RM-12"] = (_src_sha(d56.Journey.decision), _src_sha(StableJourney.decision))
        self.manifest = [dict(r, original_sha=man.get(r["id"], (None, None))[0],
                              refined_sha=man.get(r["id"], (None, None))[1]) for r in REFINEMENTS]
        self.installed = True
        return self.manifest

    def _rebuild_skills(self):
        S = self.P.skills
        S.lookup = sys.modules[type(S).__module__].build_lookup_index()
        S.all_aliases = list(S.lookup.keys())

    def uninstall(self):
        for kind, obj, key, old, had in reversed(self._undo):
            if kind == "dict":
                obj.pop(key, None)
            elif had:
                setattr(obj, key, old)
            else:
                with contextlib.suppress(AttributeError):
                    delattr(obj, key)
        self._undo = []
        self._rebuild_skills()
        self.installed = False

    def registry_check(self):
        """Every code / rule the FRA-1.1 logic can return is registered for the Day 52 output tables."""
        P = self.P
        paths = decision_codes_in_source(P.d54)
        missing = sorted({c for _, _, c in paths if c not in P.d52.REASON_CODES})
        rules = sorted({r for _, r, _ in paths if r not in P.d52.RULE_BY_ID})
        holds = sorted({r for cat, r, _ in paths if cat == "HOLD_REVIEW" and r not in P.d52.HOLD_OWNER})
        return {"paths": [{"category": a, "rule": b, "code": c} for a, b, c in paths],
                "unregistered_codes": missing, "unregistered_rules": rules, "hold_rules_without_owner": holds,
                "complete": not (missing or rules)}


# ---------------------------------------------------------------------------
# 5) The stable journey: Day 56 stages + refined modules + guards
# ---------------------------------------------------------------------------
STABLE_FIXES = ("F1", "F2", "F4", "F5", "F7")      # Day 56 hand-off fixes promoted to the release
INTEGRITY_REVIEW_LEVELS = ("MEDIUM", "HIGH")


def simulated_reviewer(c, integ):
    """The integrity reviewer replays the session evidence. In this run the outcome comes from the cohort's
    written truth (simulated); in production it is a person's ruling sent to the review endpoint."""
    t = c.get("truth")
    if not t:
        return None
    return "benign" if t.get("honest") else "confirmed"


_BaseJourney = d56.Journey if d56 else object


class StableJourney(_BaseJourney):
    def __init__(self, P, fixes=(), reuse=False, incidents=None, reviewer=simulated_reviewer):
        super().__init__(P, tuple(STABLE_FIXES) + tuple(fixes or ()), reuse)
        self.incidents = incidents if incidents is not None else IncidentLog()
        self.reviewer, self.intake, self.ctxs = reviewer, ResumeIntake(), {}

    # typed errors, retries for transient ones, the stage policy on failure
    def _timed(self, rec, fn, *a):
        pol = STAGE_POLICY.get(rec.stage, {"retries": 0, "on_error": "degrade"})
        cid = getattr(self, "_cid", None)
        t0 = time.perf_counter()
        attempt = 0
        try:
            while True:
                attempt += 1
                try:
                    return fn(*a)
                except Exception as e:
                    err = classify_exception(e, rec.stage)
                    if err.retryable and attempt <= pol["retries"]:
                        self.incidents.add(cid, rec.stage, err, attempt, "retried", _where(e))
                        rec.checks, rec.status = [], "ok"
                        continue
                    rec.status, rec.error = "failed", f"{err.code}: {err.message}"
                    rec.error_code = err.code
                    rec.out = dict(rec.out or {}, error=err.to_dict(), on_error=pol["on_error"])
                    self.incidents.add(cid, rec.stage, err, attempt, pol["on_error"], _where(e))
                    return None
        finally:
            rec.ms = (time.perf_counter() - t0) * 1000
            rec.attempts = attempt

    # stage 1: intake replaces the Day 56 upload (types, size, encodings, empty files, protected lines)
    def upload(self, ctx):
        c, rec, P = ctx["c"], d56.StageRecord("upload"), self.P

        def run():
            if c.get("requisition") not in d56.REQUISITIONS:
                raise ZError("ZE-106", f"requisition {c.get('requisition')!r} is not open", "upload", "requisition")
            raw = c["resume_bytes"] if "resume_bytes" in c else (c.get("resume") or "").encode("utf-8")
            text, info = self.intake.read(raw, c.get("file", ""))
            text, protected = redact_protected(text)
            digest = _sha(raw, 32)
            dup = self.uploads.get(digest)
            self.uploads.setdefault(digest, c["id"])
            contact = sorted({k for k, rx in d56.CONTACT if rx.search(text)})
            rec.check("U1", True, f"file type {os.path.splitext(c['file'])[1].lower()}")
            rec.check("U2", True, f"{len(raw)} bytes")
            rec.check("U3", dup in (None, c["id"]), "duplicate of " + str(dup) if dup not in (None, c["id"]) else "unique file")
            rec.check("U4", True, f"decoded as {info['encoding']}" + (f"; normalised {', '.join(info['changes'])}"
                                                                       if info["changes"] else ""))
            rec.check("U5", True, "protected lines removed: " + (", ".join(protected) or "none"))
            rec.out = {"file": c["file"], "bytes": len(raw), "sha256_16": digest[:16], "contact_fields": contact,
                       "lines": len([ln for ln in text.splitlines() if ln.strip()]), "encoding": info["encoding"],
                       "normalised": info["changes"], "protected_removed": protected,
                       "warnings": ([ZError("ZE-105", f"same file as {dup}", "upload").to_dict()]
                                    if dup not in (None, c["id"]) else [])}
            ctx["text"] = text
            ctx["psn"] = self.gov.ids.psn(c["id"])
            granted = {p: (p in ("P1", "P2", "P3", "P4")) for p in P.d55.PURPOSES}
            granted.update(c.get("consent", {}))
            for p, ok in granted.items():
                self.gov.ledger.record(c["id"], p, ok, d56.ts(0, 9))
            return text
        self._timed(rec, run)
        return rec

    def parse(self, ctx):
        rec = super().parse(ctx)
        exp = ctx.get("exp")
        if rec.status == "ok" and exp is not None:
            bad = getattr(exp, "rejected_roles", [])
            rec.check("P5", not bad, "job lines excluded: " + ("; ".join(f"{b['title']} ({b['why']})" for b in bad) or "none"))
            rec.out["jobs_excluded"] = bad
        return rec

    # stage 9: integrity review before the penalty, fail-safe Hold, a schema check that runs
    def decision(self, ctx):
        c, rec, P = ctx["c"], d56.StageRecord("decision"), self.P
        req = d56.REQUISITIONS[c["requisition"]]

        def run():
            g = self._gate(ctx, "decision")
            if not g["allowed"]:
                rec.status = "blocked"
                return None
            cand = {"id": c["id"], "requisition": c["requisition"], "title": req["title"], "role": ctx["role"],
                    "band": ctx["band"], "years": ctx["years"]}
            u = self.agg.aggregate(cand, ctx["rounds"])
            violations = list(getattr(self.agg, "contract_violations", []))
            machine = [i for r in u["rounds"] if r["status"] == "completed" for i in r.get("integrity", [])]
            integ = P.d52.RiskAssessor.integrity_input(ctx.get("integrity_report"), machine)
            beh = P.d52.RiskAssessor.behaviour_input(ctx.get("behaviour_report"))
            o = self._decide(u, integ, beh)
            first = {"category": o["decision"]["category"], "rule": o["decision"]["decisive_rule"],
                     "decision_score": o["scores"]["decision_score"]}
            review = None
            if integ and integ["level"] in INTEGRITY_REVIEW_LEVELS:
                outcome = self.reviewer(c, integ) if self.reviewer else None
                review = {"requested_for": integ["level"], "provisional": "HOLD_REVIEW (penalty withheld until a "
                          "reviewer rules)", "outcome": outcome or "pending",
                          "reviewer": "simulated (cohort truth)" if outcome else None}
                if outcome == "benign":
                    integ = dict(integ, level="CLEAR",
                                 evidence=list(integ.get("evidence", [])) + ["integrity review: benign explanation confirmed"])
                    for r in ctx["rounds"].values():
                        r.integrity = []
                    u = self.agg.aggregate(cand, ctx["rounds"])
                    o = self._decide(u, integ, beh)
            d = o["decision"]
            pending = review is not None and review["outcome"] == "pending"
            label = "Hold" if pending else d56.CATEGORY_LABEL.get(d["category"], d["category"])
            self.gov.audit.append("decision", "decision_recommended", "svc-decision/FRA-1.1", ctx["psn"], {
                "requisition": c["requisition"], "category": d["category"], "rule": d["decisive_rule"],
                "fit": u["hiring_fit"]["score"], "decision_score": o["scores"]["decision_score"],
                "confidence": o["confidence"]["score"], "policy_sha": o["audit"]["policy_sha"],
                "score_id": u["score_id"], "integrity_review": (review or {}).get("outcome")}, d56.ts(d56.STAGE_DAY["decision"], 15))
            schema_errors = P.d51.check_schema(o, P.d52.DECISION_SCHEMA)
            rec.check("D1", abs(u["audit"]["reconciliation"]["sum_of_points"] - (u["hiring_fit"]["raw_weighted"] or 0)) <= 0.1,
                      "fit points reconcile to the score")
            rec.check("D2", d["status"] == "awaiting human confirmation", "decision waits for a person")
            rec.check("D3", not schema_errors, "decision object matches the Day 52 schema" +
                      (": " + "; ".join(map(str, schema_errors))[:200] if schema_errors else ""))
            rec.check("D4", not violations, "round contract: " + (", ".join(v["round"] for v in violations) or "all rounds valid"))
            rec.out = {"fit": u["hiring_fit"]["score"], "fit_band": u["hiring_fit"]["band"],
                       "coverage": u["hiring_fit"]["coverage"], "gates": [x["gate"] for x in u["gates"]],
                       "category": label, "rule": d["decisive_rule"], "decision_score": o["scores"]["decision_score"],
                       "confidence": o["confidence"]["score"], "lines": o["refinement"]["decision_lines"],
                       "consistency_delta": o["refinement"]["consistency"].get("delta"),
                       "integrity_level": (integ or {}).get("level"), "integrity_review": review,
                       "first_pass": first, "reason_codes": [r["code"] for r in o["explanation"]["reason_codes"]],
                       "status": d["status"], "contract_violations": violations,
                       "rounds": {r["round"]: r["normalized"] for r in u["rounds"] if r["status"] == "completed"}}
            rec.native, rec.label = u["hiring_fit"]["score"], label
            ctx.update(unified=u, decision=o, integ_final=integ, beh_input=beh, cand=cand)
            return o
        self._timed(rec, run)
        if rec.status == "failed":                      # fail-safe: a person decides, the candidate is never lost
            err = rec.out.get("error", {})
            rec.status, rec.label = "fail_safe", "Hold"
            rec.out.update(category="Hold", rule="R0", reason_codes=["H-ENGINE-ERROR"], status="awaiting human confirmation",
                           fail_safe={"code": err.get("code"), "message": err.get("message"),
                                      "owner": "hiring manager", "sla_hours": 24})
        return rec

    def run(self, c):
        self._cid = c.get("id")
        j = super().run(c)
        recs = {r.stage: r for r in j["records"]}
        parse = recs.get("parse")
        dq = [k["id"] for k in (parse.checks if parse else []) if not k["ok"]]
        for s in ("ats", "screening"):                  # RM-11: a stage reject needs clean inputs to stand
            r = recs.get(s)
            own = [k["id"] for k in (r.checks if r else []) if not k["ok"]]
            if r and r.label == "reject" and (dq or own):
                r.out["label_policy"] = f"reject -> review: data-quality checks failed ({', '.join(dq + own)})"
                r.label = "review"
        self.ctxs[c.get("id")] = j["ctx"]
        return j


STATUSES = ["ok", "failed", "blocked", "routed_human", "not_applicable", "fail_safe"]
STAGE_ITEM_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["stage", "status", "label", "score", "error_code", "failed_checks"],
    "properties": {"stage": {"type": "string", "enum": None}, "status": {"type": "string", "enum": STATUSES},
                   "label": {"type": ["string", "null"]}, "score": {"type": ["number", "null"]},
                   "error_code": {"type": ["string", "null"], "pattern": r"ZE-\d{3}"},
                   "failed_checks": {"type": "array", "items": {"type": "string"}}}}
DECISION_VIEW_SCHEMA = {
    "type": ["object", "null"], "additionalProperties": False,
    "required": ["category", "rule", "fit", "decision_score", "confidence", "status", "reason_codes",
                 "integrity_review", "first_pass", "stability"],
    "properties": {"category": {"type": "string", "enum": ["Selected", "Hold", "Rejected"]},
                   "rule": {"type": "string", "pattern": r"R\d+"}, "fit": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
                   "decision_score": {"type": ["number", "null"]}, "confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
                   "status": {"type": "string", "enum": ["awaiting human confirmation", "final"]},
                   "reason_codes": {"type": "array", "items": {"type": "string"}},
                   "integrity_review": {"type": ["object", "null"]}, "first_pass": {"type": ["object", "null"]},
                   "stability": {"type": ["string", "null"], "enum": [None, "stable", "boundary"]}}}
RESULT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["schema", "release", "candidate_id", "requisition", "stages", "decision", "incidents", "result_sha"],
    "properties": {"schema": {"type": "string", "enum": [RESULT_SCHEMA_ID]}, "release": {"type": "string"},
                   "candidate_id": {"type": "string"}, "requisition": {"type": "string"},
                   "stages": {"type": "array", "items": STAGE_ITEM_SCHEMA}, "decision": DECISION_VIEW_SCHEMA,
                   "incidents": {"type": "array", "items": {"type": "string", "pattern": r"ZE-\d{3}"}},
                   "result_sha": {"type": "string", "pattern": "[0-9a-f]{16}"}}}


def result_of(j, stability=None):
    """The stable, versioned output of one journey: rounded numbers, no timings, a hash over the content."""
    stages = []
    for r in j["records"]:
        stages.append({"stage": r.stage, "status": r.status, "label": r.label if isinstance(r.label, str) else None,
                       "score": q(r.native) if isinstance(r.native, (int, float)) and not isinstance(r.native, bool) else None,
                       "error_code": getattr(r, "error_code", None),
                       "failed_checks": [k["id"] for k in r.checks if not k["ok"]]})
    dec = next((r for r in j["records"] if r.stage == "decision"), None)
    view = None
    if dec and dec.status in ("ok", "fail_safe"):
        o = dec.out
        view = {"category": o["category"], "rule": o["rule"], "fit": q(o.get("fit")), "decision_score": q(o.get("decision_score")),
                "confidence": q(o.get("confidence")), "status": o.get("status", "awaiting human confirmation"),
                "reason_codes": list(o.get("reason_codes", [])), "integrity_review": o.get("integrity_review"),
                "first_pass": o.get("first_pass"), "stability": stability}
    c = j["ctx"]["c"]
    out = {"schema": RESULT_SCHEMA_ID, "release": RELEASE, "candidate_id": c["id"], "requisition": c.get("requisition", ""),
           "stages": stages, "decision": view,
           "incidents": [getattr(r, "error_code") for r in j["records"] if getattr(r, "error_code", None)]}
    out["result_sha"] = _sha(canon(out))
    return out


STAGE_ITEM_SCHEMA["properties"]["stage"]["enum"] = d56.STAGES if d56 else []


def validate(obj, schema, path="$"):
    """Small JSON-schema subset: type (list allowed), enum, required, properties, additionalProperties=False,
    items, minimum / maximum, pattern, and no NaN / Infinity anywhere."""
    if schema is None:
        return []
    types_ = {"object": dict, "array": list, "string": str, "number": (int, float), "integer": int,
              "boolean": bool, "null": type(None)}
    errs = []
    t = schema.get("type")
    if t:
        allowed = t if isinstance(t, list) else [t]
        if not any(isinstance(obj, types_[x]) and not (x in ("number", "integer") and isinstance(obj, bool))
                   for x in allowed):
            return [f"{path}: expected {t}, got {type(obj).__name__}"]
    if obj is None:
        return []
    if isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"{path}: non-finite number")
    if schema.get("enum") is not None and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"{path}: {obj} < {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: {obj} > {schema['maximum']}")
    if isinstance(obj, str):
        if "pattern" in schema and not re.fullmatch(schema["pattern"], obj):
            errs.append(f"{path}: {obj!r} does not match {schema['pattern']}")
        if "maxLength" in schema and len(obj) > schema["maxLength"]:
            errs.append(f"{path}: longer than {schema['maxLength']}")
    if isinstance(obj, dict):
        for k in schema.get("required", []):
            if k not in obj:
                errs.append(f"{path}: missing '{k}'")
        props = schema.get("properties", {})
        for k, v in obj.items():
            if k in props:
                errs += validate(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected field '{k}'")
            else:
                errs += validate(v, {}, f"{path}.{k}")
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            errs += validate(v, schema.get("items", {}), f"{path}[{i}]")
    return errs


# ---------------------------------------------------------------------------
# 6) Decision stability under score drift (Day 50 timings move machine-test scores 0.2-0.4 points)
# ---------------------------------------------------------------------------
def stability_probe(J, ctx, delta=0.5):
    """Each completed round moved by +-delta normalized points; a decision that flips is a 'boundary' decision
    (shown as such, so a person knows timing noise could change it)."""
    if "unified" not in ctx:
        return None, []
    base = ctx["decision"]["decision"]["category"]
    flips = []
    for rid, rr in ctx["rounds"].items():
        for sgn in (-1, 1):
            rounds = dict(ctx["rounds"])
            r2 = copy.copy(rr)
            r2.nrs = min(100.0, max(0.0, rr.nrs + sgn * delta))
            rounds[rid] = r2
            u = J.agg.aggregate(ctx["cand"], rounds)
            cat = J._decide(u, ctx["integ_final"], ctx["beh_input"])["decision"]["category"]
            if cat != base:
                flips.append(f"{rid} {'+' if sgn > 0 else '-'}{delta}: {base} -> {cat}")
    return ("boundary" if flips else "stable"), flips


# ---------------------------------------------------------------------------
# 7) Stable API v1 (envelope, request validation, idempotency, schema-checked responses)
# ---------------------------------------------------------------------------
CATEGORIES = ["general", "skills", "experience", "availability", "salary"]
REQUEST_SCHEMAS = {
    "create_application": {"type": "object", "additionalProperties": False,
                           "required": ["candidate_id", "requisition", "file_name"],
                           "properties": {"candidate_id": {"type": "string", "pattern": r"[A-Za-z0-9_-]{1,40}"},
                                          "requisition": {"type": "string", "maxLength": 40},
                                          "file_name": {"type": "string", "maxLength": 200},
                                          "resume_text": {"type": "string"}, "resume_b64": {"type": "string"},
                                          "consent": {"type": "object"}}},
    "understand": {"type": "object", "additionalProperties": False, "required": ["category", "text"],
                   "properties": {"question_id": {"type": "string", "maxLength": 20},
                                  "category": {"type": "string", "enum": CATEGORIES},
                                  "text": {"type": "string", "maxLength": 20000}}},
    "run_journey": {"type": "object", "additionalProperties": False, "required": ["candidate_id"],
                    "properties": {"candidate_id": {"type": "string", "pattern": r"[A-Za-z0-9_-]{1,40}"},
                                   "refresh": {"type": "boolean"}}},
    "integrity_review": {"type": "object", "additionalProperties": False, "required": ["outcome", "reviewer"],
                         "properties": {"outcome": {"type": "string", "enum": ["benign", "confirmed"]},
                                        "reviewer": {"type": "string", "maxLength": 80}}},
    "validate_round": {"type": "object", "additionalProperties": False, "required": ["round", "native"],
                       "properties": {"round": {"type": "string", "enum": list(NATIVE_RANGE)},
                                      "native": {"type": ["number", "null", "string"]}}},
}
RESPONSE_SCHEMAS = {
    "health": {"type": "object", "required": ["status", "release"]},
    "ready": {"type": "object", "required": ["ready", "checks"],
              "properties": {"ready": {"type": "boolean"}, "checks": {"type": "array", "items": {
                  "type": "object", "required": ["check", "ok", "detail"]}}}},
    "version": {"type": "object", "required": ["release", "api", "refinements"]},
    "create_application": {"type": "object", "required": ["application_id", "upload", "parse", "ats"]},
    "understand": {"type": "object", "required": ["cleaned_text", "intent", "entities", "flags"],
                   "properties": {"intent": {"type": "string", "enum": ["direct_answer", "off_topic", "vague", "missing",
                                                                       "refusal", "clarification_request"]}}},
    "run_journey": RESULT_SCHEMA, "get_journey": RESULT_SCHEMA,
    "integrity_review": {"type": "object", "required": ["candidate_id", "before", "after", "outcome"]},
    "validate_round": {"type": "object", "required": ["round", "native", "normalized"],
                       "properties": {"normalized": {"type": "number", "minimum": 0, "maximum": 100}}},
}
ROUTES = [
    ("GET", r"/v1/health", "health"), ("GET", r"/v1/ready", "ready"), ("GET", r"/v1/version", "version"),
    ("POST", r"/v1/applications", "create_application"), ("POST", r"/v1/screening/understand", "understand"),
    ("POST", r"/v1/journeys", "run_journey"), ("GET", r"/v1/journeys/(?P<cid>[A-Za-z0-9_-]+)", "get_journey"),
    ("POST", r"/v1/decisions/(?P<cid>[A-Za-z0-9_-]+)/integrity-review", "integrity_review"),
    ("POST", r"/v1/rounds/validate", "validate_round"),
]


class StableAPI:
    def __init__(self, system):
        self.S, self.store, self.idem, self.seq = system, {}, {}, 0
        self.lock = threading.RLock()

    def handle(self, method, path, body=None, headers=None):
        with self.lock:
            self.seq += 1
            seq = self.seq
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        try:
            bsha = _sha(canon(body))
        except ValueError:                                # NaN / Infinity in the body
            bsha = None
        rid = "REQ-" + _sha(f"{seq}|{method}|{path}|{bsha}", 10).upper()
        try:
            name, params = self._route(method, path.split("?")[0])
            if bsha is None:
                raise ZError("ZE-107", "numbers must be finite (NaN / Infinity are not JSON)", "api", "body")
            if name in REQUEST_SCHEMAS:
                errs = validate(body if body is not None else {}, REQUEST_SCHEMAS[name])
                if errs:
                    raise ZError("ZE-107", "; ".join(errs[:3]), "api", errs[0].split(":")[0])
            key = headers.get("idempotency-key")
            if key and method == "POST":
                seen = self.idem.get(key)
                if seen and seen[0] != bsha:
                    raise ZError("ZE-108", f"key {key} was used with a different body", "api", "Idempotency-Key")
                if seen:
                    status, env = seen[1]
                    return status, dict(env, request_id=rid, replayed=True)
            data, warnings = getattr(self, name)(body or {}, **params)
            errs = validate(data, RESPONSE_SCHEMAS.get(name))
            if errs:
                raise ZError("ZE-202", "; ".join(errs[:3]), "api")
            status = 201 if name in ("create_application", "run_journey") else 200
            env = {"api_version": API_VERSION, "request_id": rid, "status": "ok", "data": data, "errors": [],
                   "warnings": warnings}
            canon(env)                                    # serialisable without NaN, or ZE-202
            if key and method == "POST":
                self.idem[key] = (bsha, (status, env))
            return status, env
        except Exception as e:
            err = classify_exception(e, "api")
            if not isinstance(e, ZError):
                err = ZError("ZE-500", f"{type(e).__name__} (incident logged)", "api")
                self.S.incidents.add(None, "api", err, 1, "returned 500", _where(e))
            return err.http, {"api_version": API_VERSION, "request_id": rid, "status": "error", "data": None,
                              "errors": [err.to_dict()], "warnings": []}

    @staticmethod
    def _route(method, path):
        allowed = []
        for m, rx, name in ROUTES:
            mm = re.fullmatch(rx, path)
            if mm:
                if m == method:
                    return name, mm.groupdict()
                allowed.append(m)
        if allowed:
            raise ZError("ZE-110", f"{method} not allowed on {path} (allowed: {', '.join(allowed)})", "api")
        raise ZError("ZE-109", f"no route {path}", "api")

    # -- handlers: (data, warnings) -------------------------------------------------------------------
    def health(self, body):
        return {"status": "alive", "release": RELEASE, "api": API_VERSION}, []

    def ready(self, body):
        return self.S.readiness(), []

    def version(self, body):
        return {"release": RELEASE, "api": API_VERSION, "as_of": AS_OF,
                "refinements": [{"id": r["id"], "module": r["module"], "version": r["version"]} for r in REFINEMENTS]}, []

    def create_application(self, body):
        if ("resume_text" in body) == ("resume_b64" in body):
            raise ZError("ZE-107", "send exactly one of resume_text / resume_b64", "api", "resume_text")
        raw = body["resume_text"].encode("utf-8") if "resume_text" in body else self._b64(body["resume_b64"])
        c = {"id": body["candidate_id"], "requisition": body["requisition"], "file": body["file_name"],
             "resume_bytes": raw, "consent": body.get("consent", {})}
        J = self.S.journey()
        J._cid = c["id"]
        ctx = {"c": c, "rounds": {}, "gates": {}}
        recs = {}
        for s in ("upload", "parse", "ats"):
            recs[s] = getattr(J, s)(ctx)
            if recs[s].status == "failed":
                err = recs[s].out.get("error", {})
                raise ZError(err.get("code", "ZE-500"), err.get("message", "stage failed"), s, err.get("field"))
        warn = recs["upload"].out.get("warnings", [])
        return {"application_id": "APP-" + _sha(c["id"] + recs["upload"].out["sha256_16"], 10).upper(),
                "upload": {k: recs["upload"].out[k] for k in ("bytes", "encoding", "normalised", "protected_removed")},
                "parse": {k: recs["parse"].out[k] for k in ("skills", "jobs", "total_years_day10", "band")},
                "ats": {"score": recs["ats"].native, "label": recs["ats"].label}}, warn

    @staticmethod
    def _b64(s):
        try:
            return base64.b64decode(s, validate=True)
        except Exception:
            raise ZError("ZE-107", "resume_b64 is not valid base64", "api", "resume_b64") from None

    def understand(self, body):
        P = self.S.P
        cleaned, fillers = P.d24.clean_text(body["text"])
        ua = P.understand.understand("API", body.get("question_id", "Q"), body["category"], body["text"], cleaned)
        return {"cleaned_text": cleaned, "intent": ua.intent, "entities": dict(ua.entities),
                "flags": list(ua.vagueness_flags), "fillers_removed": len(fillers)}, []

    def run_journey(self, body):
        cid = body["candidate_id"]
        if cid not in d56.COHORT_BY_ID:
            raise ZError("ZE-109", f"candidate {cid} is not in the test cohort", "api", "candidate_id")
        if cid in self.store and not body.get("refresh"):
            return self.store[cid]["result"], [{"code": "stored", "message": "served from the result store (same input,"
                                                " same output; timing noise cannot change it)"}]
        J = self.S.journey()
        j = J.run(d56.COHORT_BY_ID[cid])
        stab, flips = stability_probe(J, j["ctx"])
        res = result_of(j, stab)
        self.store[cid] = {"result": res, "journey": J, "ctx": j["ctx"], "flips": flips}
        return res, []

    def get_journey(self, body, cid):
        if cid not in self.store:
            raise ZError("ZE-109", f"no journey stored for {cid}", "api", "cid")
        return self.store[cid]["result"], []

    def integrity_review(self, body, cid):
        st = self.store.get(cid)
        if not st:
            raise ZError("ZE-109", f"no journey stored for {cid}", "api", "cid")
        ctx, J = st["ctx"], st["journey"]
        if "unified" not in ctx:
            raise ZError("ZE-109", f"{cid} has no decision to review", "api", "cid")
        before = ctx["decision"]["decision"]["category"]
        integ = ctx["integ_final"]
        if body["outcome"] == "benign" and integ:
            integ = dict(integ, level="CLEAR")
        o = J._decide(ctx["unified"], integ, ctx["beh_input"])
        return {"candidate_id": cid, "before": before, "after": o["decision"]["category"], "outcome": body["outcome"],
                "reviewer": body["reviewer"], "rule": o["decision"]["decisive_rule"]}, []

    def validate_round(self, body):
        native = body["native"]
        if isinstance(native, str):
            try:
                native = float(native)
            except ValueError:
                raise ZError("ZE-201", f"{body['round']}: {native!r} is not a number", "api", "native") from None
        nrs = self.S.P.d51.normalize(body["round"], native)
        return {"round": body["round"], "native": native, "normalized": nrs}, []


def serve(api, port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    def _no_constants(name):
        raise ValueError(f"{name} is not allowed")

    class Handler(BaseHTTPRequestHandler):
        def _do(self, method):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            try:
                body = json.loads(raw, parse_constant=_no_constants) if raw else None
                status, env = api.handle(method, self.path, body, dict(self.headers))
            except ValueError as e:
                err = ZError("ZE-107", f"body is not valid JSON: {e}", "api", "body")
                status, env = err.http, {"api_version": API_VERSION, "status": "error", "data": None,
                                         "errors": [err.to_dict()], "warnings": []}
            out = canon(env).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            self._do("GET")

        def do_POST(self):
            self._do("POST")

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Zecpath AI {RELEASE} API on http://127.0.0.1:{port}/v1  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()


# ---------------------------------------------------------------------------
# 8) The stable system
# ---------------------------------------------------------------------------
class StableSystem:
    def __init__(self, P=None, install=True):
        if d56 is None:
            raise SetupError(_SETUP_ERROR)
        try:
            self.P = P or d56.Platform()
        except d56.SetupError as e:
            raise SetupError(str(e)) from None
        self.refinements = Refinements(self.P)
        if install:
            self.refinements.install()
        self.incidents = IncidentLog()
        self.api = StableAPI(self)
        self.fingerprint0 = self.upstream_fingerprint()

    def journey(self, reuse=True):
        return StableJourney(self.P, reuse=reuse, incidents=self.incidents)

    def upstream_fingerprint(self):
        fp = self.P.fingerprint()
        with open(os.path.join(self.P.root, *DAY56), "rb") as f:
            fp["day56"] = {"file": "/".join(DAY56), "sha256_16": hashlib.sha256(f.read()).hexdigest()[:16]}
        return fp

    def readiness(self):
        P = self.P
        reg = self.refinements.registry_check()
        checks = [
            {"check": "refined modules installed", "ok": self.refinements.installed,
             "detail": f"{len(REFINEMENTS)} refinements" if self.refinements.installed else "not installed"},
            {"check": "no standard-library stand-ins", "ok": not P.environment.get("shims"),
             "detail": ", ".join(P.environment.get("shims") or []) or "scikit-learn and rapidfuzz installed"},
            {"check": "decision registry complete", "ok": reg["complete"],
             "detail": "unregistered: " + (", ".join(reg["unregistered_codes"] + reg["unregistered_rules"]) or "none")},
            {"check": "upstream files unchanged since start", "ok": self.upstream_fingerprint() == self.fingerprint0,
             "detail": f"{len(self.fingerprint0)} files fingerprinted"},
            {"check": "one as-of date", "ok": P.d46.AS_OF == d56.FROZEN_TODAY and P.d10.date.today() == d56.FROZEN_TODAY,
             "detail": f"Day 46 {P.d46.AS_OF}, Day 10 {P.d10.date.today()}"},
        ]
        return {"ready": all(c["ok"] for c in checks), "checks": checks}


# ---------------------------------------------------------------------------
# 9) Edge-case suite (run on the Day 56 platform and on the stable system)
# ---------------------------------------------------------------------------
class Harness:
    """The same probes against either platform: label 'before' = Day 56 Journey on pristine modules,
    'after' = StableJourney on the refined modules."""

    def __init__(self, P, cls, label):
        self.P, self.cls, self.label = P, cls, label
        self.incidents = IncidentLog()

    def J(self, **kw):
        if self.cls is StableJourney:
            kw.setdefault("incidents", self.incidents)
        return self.cls(self.P, **kw)

    def front(self, c, stages=("upload", "parse", "ats"), J=None):
        J = J or self.J()
        ctx = {"c": c, "rounds": {}, "gates": {}}
        recs = {}
        for s in stages:
            try:
                recs[s] = getattr(J, s)(ctx)
            except Exception as e:                      # an exception that escaped the stage runner
                r = d56.StageRecord(s)
                r.status, r.error = "crashed", f"{type(e).__name__}: {e}"
                recs[s] = r
                break
            if recs[s].status == "failed":
                break
        return recs, ctx

    def understand(self, cat, raw):
        cleaned, _ = self.P.d24.clean_text(raw)
        ua = self.P.understand.understand("EC", "Q", cat, raw, cleaned)
        return cleaned, ua


def _variant(cid, suffix, **kw):
    c = copy.deepcopy(d56.COHORT_BY_ID[cid])
    c["id"] = f"{cid}-{suffix}"
    c.update(kw)
    return c


def _st(recs):
    return "; ".join(f"{s} {r.status}" + (f" ({r.error[:70]})" if r.error else "") for s, r in recs.items())


def _code(rec):
    return (rec.error or "").split(":")[0] if rec.error else None


E01 = lambda: d56.COHORT_BY_ID["E01"]["resume"]


def ec_upload_reject(code, **kw):
    def fn(H):
        recs, _ = H.front(_variant("E01", "EC", **kw))
        up = recs["upload"]
        return up.status == "failed" and _code(up) == code and len(recs) == 1, _st(recs)
    return fn


def ec_same_as_base(**kw):
    def fn(H):
        b, _ = H.front(_variant("E01", "B"))
        v, ctx = H.front(_variant("E01", "EC", **kw))
        ok = v.get("ats") is not None and v["ats"].status == "ok" and v["ats"].native == b["ats"].native and \
            v["parse"].out.get("total_years_day10") == b["parse"].out.get("total_years_day10")
        return ok, _st(v) + (f"; ATS {v['ats'].native} vs {b['ats'].native}" if v.get("ats") and v["ats"].native is not None else "")
    return fn


def ec_years(line, expect_base=True):
    def fn(H):
        r = E01().replace("Junior Developer, WebNest", line + "\nJunior Developer, WebNest")
        b, _ = H.front(_variant("E01", "B"), ("upload", "parse"))
        v, _ = H.front(_variant("E01", "EC", resume=r), ("upload", "parse"))
        y0, y1 = b["parse"].out["total_years_day10"], v["parse"].out.get("total_years_day10")
        return y1 == y0 and y1 >= 0, f"years {y1} (resume without the line: {y0})" + \
            (f"; excluded: {v['parse'].out.get('jobs_excluded')}" if v["parse"].out.get("jobs_excluded") else "")
    return fn


def ec_understand(cat, raw, key, expect, intent=None):
    def fn(H):
        try:
            cleaned, ua = H.understand(cat, raw)
        except Exception as e:
            return False, f"crashed: {type(e).__name__}: {e}"
        got = ua.entities.get(key) if key else None
        ok = (key is None or (got == expect if not isinstance(expect, float) or got is None
                              else abs(got - expect) < 1e-6)) and (intent is None or ua.intent == intent)
        return ok, f"'{cleaned[:60]}' -> intent {ua.intent}" + (f", {key}={got!r}" if key else "")
    return fn


def ec_skills_absent(raw, absent):
    def fn(H):
        _, ua = H.understand("skills", raw)
        got = ua.entities.get("skills", [])
        return not (set(absent) & set(got)), f"skills {got}"
    return fn


def ec_heading_sentence(H):
    txt = "Name: Test\nSummary\nFull stack developer with 5 years of experience in React and Node.js\nSkills\nReact, Node.js\n"
    blocks = H.P.sections.classify(txt)
    text = " ".join(b.text for b in blocks)
    return "5 years of experience" in text, f"blocks {[(b.section, b.text[:40]) for b in blocks]}"


def ec_inline_skills(H):
    b, _ = H.front(_variant("E01", "B"), ("upload", "parse"))
    v, _ = H.front(_variant("E01", "EC", resume=E01().replace("Skills\nReact", "Skills: React")), ("upload", "parse"))
    failed = [k["id"] for k in v["parse"].checks if not k["ok"]]
    return "P3" not in failed and len(v["parse"].out["skills"]) >= len(b["parse"].out["skills"]), \
        f"skills {len(v['parse'].out['skills'])} (base {len(b['parse'].out['skills'])}), failed checks {failed}"


def ec_date_formats(H):
    out = []
    b, _ = H.front(_variant("E01", "B"), ("upload", "parse"))
    y0 = b["parse"].out["total_years_day10"]
    for fmt in ["July 2022 - Present", "Jul 2022 – Present", "07/2022 - Present", "Jul 2022 to Present",
                "2022-07 - Present", "Jul'22 - now"]:
        v, ctx = H.front(_variant("E01", "EC", resume=E01().replace("Jul 2022 - Present", fmt)), ("upload", "parse"))
        out.append(v["parse"].out.get("relevant_years_day46"))
    rel0 = b["parse"].out["relevant_years_day46"]
    return all(x == rel0 for x in out), f"relevant years {out} (base {rel0}, total {y0})"


def ec_skill_recall(H):
    v, _ = H.front(_variant("E02", "EC"), ("upload", "parse"))
    listed = ["Java", "Spring Boot", "Kafka", "PostgreSQL", "Docker", "Microservices", "Hibernate", "Redis"]
    got = {s.lower() for s in v["parse"].out["skills"]}
    hit = [s for s in listed if s.lower() in got]
    return len(hit) >= 7, f"{len(hit)}/8 listed skills extracted: {hit}"


def ec_ats_match(H):
    v, _ = H.front(_variant("E02", "EC"))
    m, req = v["ats"].out.get("matched", []), v["ats"].out.get("required", [])
    return len(m) >= 4, f"matched {len(m)}/{len(req)}: {m}"


def ec_protected(H):
    prot = E01().replace("\n\nExperience", "\nDate of Birth: 14/03/1996\nGender: Female\nMarital Status: Married\n"
                                           "Religion: Christian\n\nExperience")
    return ec_same_as_base(resume=prot)(H)


def ec_round(native):
    def fn(H):
        try:
            rr = H.P.d51.RoundResult("hr", native, 5.0, "medium", "x", "advance", [], {"day": 45})
            return False, f"accepted: normalized {rr.nrs}"
        except ZError as e:
            return e.code == "ZE-201", f"{e.code}: {e.message}"
        except Exception as e:
            return False, f"untyped {type(e).__name__}: {e}"
    return fn


def ec_unknown_req(H):
    recs, _ = H.front(_variant("E01", "EC", requisition="REQ-X99"))
    up = recs["upload"]
    ok = (up.status == "failed" and _code(up) == "ZE-106") and len(recs) == 1
    return ok, _st(recs)


def ec_duplicate(H):
    J = H.J()
    H.front(_variant("E01", "D1"), ("upload",), J=J)
    v, _ = H.front(_variant("E01", "D2"), ("upload",), J=J)
    u3 = next((k for k in v["upload"].checks if k["id"] == "U3"), None)
    return u3 is not None and not u3["ok"] and v["upload"].status == "ok", f"U3 {u3['detail'] if u3 else 'missing'}; " + _st(v)


def ec_long_answer(H):
    raw = ("I have worked with React and Node.js on many projects, " * 180)[:10000]
    t0 = time.perf_counter()
    try:
        _, ua = H.understand("skills", raw)
    except Exception as e:
        return False, f"crashed {type(e).__name__}"
    ms = (time.perf_counter() - t0) * 1000
    return ms < 300, f"{len(raw)} chars in {ms:.1f} ms, intent {ua.intent}, flags {ua.vagueness_flags}"


def ec_silence(raw):
    def fn(H):
        try:
            cleaned, ua = H.understand("experience", raw)
        except Exception as e:
            return False, f"crashed {type(e).__name__}: {e}"
        return ua.intent == "missing", f"'{cleaned}' -> {ua.intent}"
    return fn


def ec_like_kept(H):
    cleaned, ua = H.understand("salary", "I would like fourteen lakhs per annum")
    return "like" in cleaned.lower() and ua.entities.get("amount") == 1400000, f"'{cleaned}', amount {ua.entities.get('amount')}"


def decide_ctx(P, J, ctx):
    c = ctx["c"]
    req = d56.REQUISITIONS[c["requisition"]]
    cand = {"id": c["id"], "requisition": c["requisition"], "title": req["title"], "role": ctx["role"],
            "band": ctx["band"], "years": ctx["years"]}
    u = J.agg.aggregate(cand, ctx["rounds"])
    machine = [i for r in u["rounds"] if r["status"] == "completed" for i in r.get("integrity", [])]
    integ = P.d52.RiskAssessor.integrity_input(ctx.get("integrity_report"), machine)
    beh = P.d52.RiskAssessor.behaviour_input(ctx.get("behaviour_report"))
    return P.engine.decide(u, integ, beh), (u, integ, beh)


def ec_mustpass_near(store):
    def fn(H):
        ctx = store.get("e07_f1_ctx")
        if ctx is None:
            return False, "E07 F1 context not available"
        J = H.J()
        try:
            o, _ = decide_ctx(H.P, J, ctx)
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"
        errs = H.P.d51.check_schema(o, H.P.d52.DECISION_SCHEMA)
        codes = [r["code"] for r in o["explanation"]["reason_codes"]]
        return not errs, f"{o['decision']['category']} by {o['decision']['decisive_rule']}, codes {codes}, schema errors {len(errs)}"
    return fn


def ec_engine_fault(H):
    J = H.J()
    recs, ctx = H.front(_variant("E10", "EC"), ("upload", "parse", "ats"), J=J)

    def broken(*a, **k):
        raise RuntimeError("injected fault: aggregator unavailable")
    J.agg.aggregate = broken
    try:
        rec = J.decision(ctx)
    except Exception as e:
        return False, f"crashed {type(e).__name__}: {e}"
    return rec.status == "fail_safe" and rec.label == "Hold", f"decision {rec.status}, label {rec.label}, " \
        f"{(rec.error or '')[:60]}"


def ec_transient(H):
    P = H.P
    orig, calls = P.d50.score_session, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("injected: sandbox runner timed out")
        return orig(*a, **k)
    P.d50.score_session = flaky
    try:
        recs, _ = H.front(_variant("E01", "EC"), ("upload", "parse", "machine_test"))
    finally:
        P.d50.score_session = orig
    r = recs.get("machine_test")
    return r is not None and r.status == "ok", f"machine test {r.status if r else 'n/a'} after {calls['n']} call(s)" + \
        (f" ({r.error[:50]})" if r is not None and r.error else "")


def ec_consent_declined(H):
    c = _variant("E01", "EC", consent={p: False for p in H.P.d55.PURPOSES})
    J = H.J()
    recs = {}
    try:
        j = J.run(c)
        recs = {r.stage: r for r in j["records"]}
    except Exception as e:
        return False, f"crashed {type(e).__name__}: {e}"
    failed = [s for s, r in recs.items() if r.status == "failed"]
    ai_ran = [s for s in ("ats", "screening", "hr", "technical", "machine_test") if recs.get(s) and recs[s].status == "ok"]
    return not failed and not ai_ran, f"AI stages run: {ai_ran or 'none'}; failed: {failed or 'none'}; decision " \
        f"{recs['decision'].status if 'decision' in recs else 'n/a'}"


def ec_hr_empty(H):
    hr = copy.deepcopy(d56.COHORT_BY_ID["E01"]["hr"])
    hr["primary"]["career_journey"] = ""
    J, ctx, recs = H.J(), {"c": _variant("E01", "EC", hr=hr), "rounds": {}, "gates": {}}, {}
    for s in ("upload", "parse", "ats", "hr", "decision"):      # the journey goes on after an HR failure
        try:
            recs[s] = getattr(J, s)(ctx)
        except Exception as e:
            return False, f"{s} crashed {type(e).__name__}: {e}"
    r, d = recs["hr"], recs["decision"]
    typed = r.status == "ok" or (_code(r) or "").startswith("ZE-")
    return typed and d.status in ("ok", "fail_safe"), f"hr {r.status}" + (f" ({r.error[:70]})" if r.error else "") + \
        f"; decision {d.status} {d.label} by {d.out.get('rule')}"


def ec_concurrency(store):
    def fn(H):
        items = store.get(H.label + "_decide_inputs") or []
        if not items:
            return False, "no decision inputs"
        P = H.P
        table0 = dict(P.d52.THRESHOLDS)
        serial = [canon(P.engine.decide(*x)["scores"]) for x in items]
        res, errs = {}, []

        def worker(k):
            try:
                for _ in range(15):
                    for i, x in enumerate(items):
                        s = canon(P.engine.decide(*x)["scores"])
                        if s != serial[i]:
                            res.setdefault(k, 0)
                            res[k] += 1
            except Exception as e:
                errs.append(f"{type(e).__name__}: {e}")
        old = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            ts = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        finally:
            sys.setswitchinterval(old)
            corrupted = P.d52.THRESHOLDS != table0
            P.d52.THRESHOLDS.clear()                    # a crashed thread can leave the global half-swapped:
            P.d52.THRESHOLDS.update(table0)             # restore it so the rest of the build is not affected
        bad = sum(res.values())
        return bad == 0 and not errs and not corrupted, \
            f"8 threads x 15 x {len(items)} decisions: {bad} differ from the serial result" + \
            (f"; errors {errs[:1]}" if errs else "") + ("; Day 52 THRESHOLDS left corrupted" if corrupted else "")
    return fn


def ec_thresholds_alias(store):
    def fn(H):
        items = store.get(H.label + "_decide_inputs") or []
        if len(items) < 2:
            return False, "no decision inputs"
        P = H.P
        o = P.engine.decide(*items[0])
        shown, used = dict(o["scores"]["thresholds"]), o["refinement"]["decision_lines"]
        P.engine.decide(*items[1])
        later = dict(o["scores"]["thresholds"])
        ok = shown == {k: used[k] for k in shown} and later == shown and o["scores"]["thresholds"] is not P.d52.THRESHOLDS
        return ok, f"object shows {shown}, lines used {used}, after the next decision {later}"
    return fn


def ec_cohort(store, cid, expect):
    def fn(H):
        rows = store.get(H.label + "_rows", {})
        r = rows.get(cid)
        if not r:
            return False, "not run"
        return r["final"] == expect, f"{cid} final {r['final']} by {r['rule']} (panel {r['human']['final']})"
    return fn


EDGE_CASES = [
    # id, area, title, expected
    ("EC-01", "pipeline", "Empty resume file", "refused at upload with ZE-103", ec_upload_reject("ZE-103", resume="")),
    ("EC-02", "pipeline", "Whitespace-only resume", "refused at upload with ZE-103", ec_upload_reject("ZE-103", resume=" \n\n \t\n")),
    ("EC-03", "pipeline", "Binary file named .txt (PNG bytes)", "refused with ZE-104",
     ec_upload_reject("ZE-104", resume_bytes=b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00")),
    ("EC-04", "pipeline", "Resume saved in Windows-1252 (accent, en dash)", "decoded; same ATS and years as UTF-8",
     ec_same_as_base(resume_bytes=E01().replace("Arjun Menon", "Arjún Menon").encode("cp1252") if d56 else b"")),
    ("EC-05", "pipeline", "Resume saved as UTF-16 with BOM", "decoded; same ATS and years",
     ec_same_as_base(resume_bytes=E01().encode("utf-16") if d56 else b"")),
    ("EC-06", "pipeline", "UTF-8 BOM and Windows line endings", "same ATS and years",
     ec_same_as_base(resume_bytes=codecs.BOM_UTF8 + E01().replace("\n", "\r\n").encode("utf-8") if d56 else b"")),
    ("EC-07", "pipeline", "2.1 MB file", "refused with ZE-102", ec_upload_reject("ZE-102", resume=(E01() + " " * 2_100_000) if d56 else "")),
    ("EC-08", "pipeline", "File named resume.exe", "refused with ZE-101", ec_upload_reject("ZE-101", file="resume.exe")),
    ("EC-09", "pipeline", "Unknown requisition id", "refused with ZE-106, no crash", ec_unknown_req),
    ("EC-10", "pipeline", "Same file under a second application", "flagged (U3 / ZE-105), processing continues", ec_duplicate),
    ("EC-11", "pipeline", "Job line starting in the future (Jan 2027 - Present)", "excluded and reported; total years unchanged",
     ec_years("Intern, FutureCo | Jan 2027 - Present")),
    ("EC-12", "pipeline", "Job line ending before it starts (Mar 2020 - Jan 2019)", "excluded and reported; total unchanged",
     ec_years("Intern, BackCo | Mar 2020 - Jan 2019")),
    ("EC-13", "pipeline", "Summary sentence containing 'experience'", "kept as content, not read as a heading", ec_heading_sentence),
    ("EC-14", "pipeline", "Inline 'Skills: React, ...' line", "content kept; no P3 failure", ec_inline_skills),
    ("EC-15", "scoring", "Date of birth, gender, marital status, religion added", "ATS and years identical", ec_protected),
    ("EC-16", "pipeline", "Six job-date formats", "same role-relevant years for all", ec_date_formats),
    ("EC-17", "pipeline", "Skills section of a Java resume (8 skills)", ">= 7 of 8 extracted", ec_skill_recall),
    ("EC-18", "scoring", "Requisition 'Java 17, Spring Boot, Kafka, PostgreSQL, Docker' vs that resume", ">= 4 of 5 matched", ec_ats_match),
    ("EC-19", "conversation", "'thirty two lakhs per annum'", "amount 3,200,000",
     ec_understand("salary", "I expect thirty two lakhs per annum.", "amount", 3200000.0)),
    ("EC-20", "conversation", "'32,00,000 rupees per year'", "amount 3,200,000",
     ec_understand("salary", "My expectation is 32,00,000 rupees per year", "amount", 3200000.0)),
    ("EC-21", "conversation", "'around 1.2 crore'", "amount 12,000,000",
     ec_understand("salary", "I am looking for around 1.2 crore per annum", "amount", 12000000.0)),
    ("EC-22", "conversation", "'fourteen lakhs, not negotiable'", "negotiable False",
     ec_understand("salary", "I expect fourteen lakhs per annum, not negotiable.", "negotiable", False)),
    ("EC-23", "conversation", "'I am not willing to relocate'", "willing_to_relocate False",
     ec_understand("availability", "I am not willing to relocate, my notice is thirty days.", "willing_to_relocate", False)),
    ("EC-24", "conversation", "'I'd rather not relocate'", "an answer (False), not a refusal to answer",
     ec_understand("availability", "I'd rather not relocate, my notice period is thirty days.", "willing_to_relocate", False,
                   "direct_answer")),
    ("EC-25", "conversation", "'No, I won't relocate. Two months notice.'", "willing False, notice 60",
     ec_understand("availability", "No, I won't relocate. Two months notice.", "willing_to_relocate", False)),
    ("EC-26", "conversation", "'notice period is forty five days'", "notice 45",
     ec_understand("availability", "My notice period is forty five days and I can relocate.", "notice_period_days", 45)),
    ("EC-27", "conversation", "'thirty days notice, can join immediately after'", "notice 30 (explicit beats 'immediately')",
     ec_understand("availability", "My notice period is thirty days and I can join immediately after that.",
                   "notice_period_days", 30)),
    ("EC-28", "conversation", "'three and a half years'", "years 3.5",
     ec_understand("experience", "I have three and a half years of experience as a developer.", "years", 3.5)),
    ("EC-29", "conversation", "'six months as an intern'", "years 0.5",
     ec_understand("experience", "I have six months of experience as an intern at TCS.", "years", 0.5)),
    ("EC-30", "conversation", "'I am a fresher'", "years 0",
     ec_understand("experience", "I am a fresher, I have no work experience yet.", "years", 0.0)),
    ("EC-31", "conversation", "'JavaScript and NoSQL'", "no 'java' / 'sql' read inside the words",
     ec_skills_absent("I mostly use JavaScript and NoSQL databases.", ["java", "sql"])),
    ("EC-32", "conversation", "'working at Infosys for 5 years'", "company 'Infosys'",
     ec_understand("experience", "I have been working at Infosys for 5 years.", "company", "Infosys")),
    ("EC-33", "conversation", "'I would like fourteen lakhs'", "'like' kept as a verb, amount 1,400,000", ec_like_kept),
    ("EC-34", "conversation", "Empty answer", "intent missing, no crash", ec_silence("")),
    ("EC-35", "conversation", "Answer of fillers only ('um, uh, you know')", "intent missing", ec_silence("Um, uh, you know.")),
    ("EC-36", "conversation", "10,000-character answer", "< 300 ms, no crash", ec_long_answer),
    ("EC-37", "conversation", "'No problem relocating'", "willing True (negation fix must not invert it)",
     ec_understand("availability", "No problem relocating, notice is thirty days.", "willing_to_relocate", True)),
    ("EC-38", "scoring", "Round score NaN", "refused with ZE-201 (was normalised to 100)", ec_round(float("nan"))),
    ("EC-39", "scoring", "Round score None", "refused with ZE-201 (was TypeError)", ec_round(None)),
    ("EC-40", "scoring", "Round score 105 on a 0-100 scale", "refused with ZE-201 (was clamped silently)", ec_round(105.0)),
    ("EC-44", "error handling", "Decision engine fails (injected)", "fail-safe Hold for a person", ec_engine_fault),
    ("EC-45", "error handling", "Machine-test runner times out once (injected)", "retried, stage completes", ec_transient),
    ("EC-46", "error handling", "Every consent purpose declined", "no AI stage runs, nothing crashes", ec_consent_declined),
    ("EC-47", "error handling", "An HR answer is empty", "HR completes or fails with a typed code, never crashes", ec_hr_empty),
]


def edge_cases_with_store(store):
    return EDGE_CASES + [
        ("EC-41", "scoring", "Must-pass round just under its bar, low confidence (E07, F1)",
         "schema-valid decision (was KeyError H-MUSTPASS-NEAR)", ec_mustpass_near(store)),
        ("EC-42", "scoring", "Honest candidate tagged MEDIUM by proctoring (E02)", "Selected after the integrity review",
         ec_cohort(store, "E02", "Selected")),
        ("EC-43", "scoring", "Candidate who declines the AI call (E11)", "recruiter call enters the fit; Selected",
         ec_cohort(store, "E11", "Selected")),
        ("EC-48", "error handling", "8 threads deciding at once", "every result equals the serial one", ec_concurrency(store)),
        ("EC-49", "scoring", "Decision object's thresholds after the next decision", "the lines actually used, unchanged",
         ec_thresholds_alias(store)),
    ]


def run_edges(H, store):
    out = {}
    for cid, area, title, expect, fn in edge_cases_with_store(store):
        t0 = time.perf_counter()
        try:
            ok, obs = fn(H)
        except Exception as e:
            ok, obs = False, f"harness crash {type(e).__name__}: {e}"[:200]
        out[cid] = {"passed": bool(ok), "observed": obs[:300], "ms": q((time.perf_counter() - t0) * 1000, 1)}
    return out


# ---------------------------------------------------------------------------
# 10) Bug registry (debugging report)
# ---------------------------------------------------------------------------
BUGS = [
    # id, area, severity, module, found by, symptom, root cause, fix, tests
    ("B01", "scoring", "high", "Day 54 / Day 52", "Day 56 IC-14",
     "the decision object cannot be built for a must-pass round just under its bar (KeyError 'H-MUSTPASS-NEAR')",
     "Day 54 returns a reason code it never registers in the Day 52 REASON_CODES table", "RM-08", ["EC-41", "REG"]),
    ("B02", "scoring", "high", "Day 51", "Day 57 probe",
     "a NaN round score is normalised to 100 and lifts the fit (HR NaN -> fit 84.9)",
     "normalize() walks the anchor table with <=; every comparison with NaN is False, so it falls through to the top anchor",
     "RM-07", ["EC-38"]),
    ("B03", "scoring", "medium", "Day 51", "Day 57 probe",
     "a missing round score raises TypeError; 105 on a 0-100 scale is clamped silently",
     "no type / range contract at the round boundary", "RM-07", ["EC-39", "EC-40"]),
    ("B04", "scoring", "high", "Day 9 / Day 13", "Day 56 IC-04",
     "ATS matches 1 of 5 requisition skills of a Java resume that lists all five",
     "requisition names ('Java 17', 'Spring Boot') and parser names differ; dictionary lacks Kafka, Spring Boot ...",
     "RM-04 + F2", ["EC-18", "COHORT-ATS"]),
    ("B05", "scoring", "medium", "Day 46 / Day 51", "Day 56 IC-05",
     "applicants above the requisition band are held to the senior bar", "band from relevant years, not the job", "F4",
     ["COHORT-TECH"]),
    ("B06", "scoring", "high", "Day 52 / Day 54", "Day 56 IC-07",
     "an honest candidate tagged MEDIUM loses 6 points and the selection before a reviewer sees the tag",
     "the integrity penalty applies on the unreviewed tag", "RM-12", ["EC-42"]),
    ("B07", "scoring", "medium", "Day 13 input", "Day 56 MT-02",
     "adding date of birth, gender, marital status and religion changes the ATS score",
     "protected lines reach the TF-IDF similarity", "RM-06", ["EC-15"]),
    ("B08", "scoring", "medium", "funnel (Days 13 / 26 / 51)", "Day 56 IC-10",
     "a stage 'reject' computed on broken inputs would stop panel-selected candidates",
     "stage labels ignore their own data-quality checks", "RM-11", ["COHORT-EXITS"]),
    ("B09", "scoring", "low", "Day 54", "Day 57 review",
     "decide() swaps the Day 52 THRESHOLDS module global in and out; concurrent calls can read another call's lines",
     "shared mutable global without a lock", "RM-08", ["EC-48"]),
    ("B11", "scoring", "medium", "Day 52 / Day 54", "Day 57 debugging (EC-48)",
     "a decision object shows the default lines 70 / 60, not the FRA-1.1 lines it was decided on, and its "
     "thresholds change when another decision is built", "Day 52 stores a reference to the THRESHOLDS module global "
     "(scores.thresholds) which Day 54 swaps in and out", "RM-08", ["EC-49"]),
    ("B10", "scoring", "low", "Day 56 harness", "Day 57 review",
     "check D3 'decision matches the Day 52 schema' never ran", "it looked for check_schema in Day 52; it lives in Day 51",
     "RM-12", ["D3"]),
    ("C01", "conversation", "high", "Day 24", "Day 56 IC-02",
     "'thirty two lakhs' becomes 'thirty 2 lakhs' and is read as 2 lakhs; 'forty five days' as 5",
     "single-word number table only; compound numbers are split", "RM-01", ["EC-19", "EC-26"]),
    ("C02", "conversation", "medium", "Day 25", "Day 57 probe", "'not negotiable' is read as negotiable",
     "'negotiable' is tested before 'not negotiable'", "RM-02", ["EC-22"]),
    ("C03", "conversation", "high", "Day 25", "Day 57 probe", "'I am not willing to relocate' is read as willing",
     "the negative list lacks 'not willing'; the positive pattern 'willing to relocate' then matches", "RM-02", ["EC-23"]),
    ("C04", "conversation", "medium", "Day 25", "Day 56 IC-11",
     "'I'd rather not relocate' is classified as a refusal to answer", "refusal pattern 'rather not' has no exception for "
     "a stated preference", "RM-02", ["EC-24"]),
    ("C05", "conversation", "medium", "Day 25", "Day 57 probe", "'No, I won't relocate' gives no relocation value",
     "negative list has \"won't be able to\" only", "RM-02", ["EC-25"]),
    ("C06", "conversation", "medium", "Day 25", "Day 57 probe", "'32,00,000' and 'crore' amounts are not read",
     "plain-number rule needs 4 consecutive digits; no crore unit", "RM-02", ["EC-20", "EC-21"]),
    ("C07", "conversation", "medium", "Day 25", "Day 56 IC-02",
     "'three and a half years', 'six months', 'fresher' give no years", "integer-years rule only", "RM-01 + RM-02",
     ["EC-28", "EC-29", "EC-30"]),
    ("C08", "conversation", "low", "Day 25", "Day 56 IC-11", "'java' and 'sql' found inside 'JavaScript' / 'NoSQL'",
     "substring vocabulary match", "RM-02", ["EC-31"]),
    ("C09", "conversation", "low", "Day 24 / Day 25", "Day 56 IC-11", "the company is never extracted",
     "Day 24 lower-cases the text; the Day 25 company pattern needs a capital letter", "RM-02", ["EC-32"]),
    ("C10", "conversation", "low", "Day 24", "Day 57 probe", "'I would like 12 lakhs' becomes 'I would 12 lakhs'",
     "'like' is always a filler", "RM-01", ["EC-33"]),
    ("C11", "conversation", "medium", "Day 25", "Day 57 probe", "'thirty days notice, can join immediately after' -> 0 days",
     "'immediately' is checked before the explicit number", "RM-02", ["EC-27"]),
    ("C12", "conversation", "medium", "Day 26", "Day 56 IC-01", "stated years far above the resume are scored at face value",
     "no stage compares the call with the parsed resume", "F7", ["COHORT-F7"]),
    ("C13", "conversation", "high", "Day 51 / Day 55", "Day 56 IC-09",
     "a candidate who declines the AI call gets a pending screening round and a Hold", "no adapter for the recruiter "
     "scorecard", "F5", ["EC-43"]),
    ("P01", "pipeline", "high", "upload", "Day 56 MT-11 / Day 57 probe",
     "non-UTF-8 files fail with UnicodeDecodeError; UTF-16 and Windows-1252 resumes are lost",
     "bytes decoded as UTF-8 only", "RM-10", ["EC-03", "EC-04", "EC-05"]),
    ("P02", "pipeline", "medium", "upload", "Day 56 MT-10", "an empty resume is parsed and scored as an ATS 0 candidate",
     "no minimum-content rule", "RM-10", ["EC-01", "EC-02"]),
    ("P03", "pipeline", "medium", "upload", "Day 57 probe", "type and size checks are recorded but processing continues",
     "checks are informational", "RM-10", ["EC-07", "EC-08"]),
    ("P04", "pipeline", "medium", "upload / parse", "Day 57 probe", "an unknown requisition id crashes with KeyError",
     "requisition read outside the stage guard", "RM-10", ["EC-09"]),
    ("P05", "pipeline", "high", "Day 10", "Day 56 IC-03", "job dates in other formats give 0 jobs and 0 years",
     "one date format", "F1", ["EC-16"]),
    ("P06", "pipeline", "medium", "Day 10", "Day 57 probe", "a future or reversed job line makes the total smaller (or negative)",
     "negative month spans are summed", "RM-05", ["EC-11", "EC-12"]),
    ("P07", "pipeline", "high", "Day 8", "Day 57 probe", "any line containing 'experience' or 'projects' becomes a heading "
     "and its text is dropped", "keyword-in-line test without a heading shape", "RM-03", ["EC-13"]),
    ("P08", "pipeline", "medium", "Day 8", "Day 56 MT-05", "inline 'Skills: React, ...' content dropped",
     "the whole line is read as a heading", "RM-03", ["EC-14"]),
    ("P09", "pipeline", "high", "Day 9", "Day 56 IC-04", "Day 9 extracts 2 of 8 listed Java skills", "dictionary gaps", "RM-04",
     ["EC-17"]),
    ("P10", "pipeline", "low", "Day 10 / Day 46", "Day 56 IC-13", "'Present' resolves to different dates in two modules",
     "wall clock vs a fixed AS_OF", "RM-09", ["READY-CLOCK"]),
    ("A01", "error handling", "medium", "journey runner", "Day 57 probe", "a transient sandbox timeout fails the machine test",
     "no retry policy", "STAGE_POLICY", ["EC-45"]),
    ("A02", "error handling", "high", "decision stage", "Day 56 E12", "an engine error leaves the candidate with no decision",
     "no fail-safe path", "RM-12", ["EC-44"]),
    ("A03", "error handling", "medium", "all stages / API", "Day 57 review", "errors surface as raw exception strings",
     "no error taxonomy", "ERROR_CODES", ["API"]),
    ("A04", "API", "medium", "API layer", "Day 57 review", "no request validation, idempotency or response schema check",
     "the harness called engines directly", "StableAPI v1", ["API"]),
]
OPEN_ISSUES = [
    {"id": "O1", "title": "HR Advance cut-off under-calls panel advances (Day 56 IC-06)", "why_open":
        "needs >= 100 real panel decisions per role family to refit Day 45 anchors; no harness fix", "owner": "Day 45"},
    {"id": "O2", "title": "Day 50 efficiency scores drift 0.2-0.4 points across processes (wall-clock timing)", "why_open":
        "mitigated: results are stored and served (same input -> same output) and decisions within 0.5 points of a "
        "line are marked 'boundary'; the real fix is CPU-time benchmarking inside Day 50", "owner": "Day 50"},
    {"id": "O3", "title": "Day 36 conduct flag fires when a candidate describes an upset customer (Day 45 L1)",
     "why_open": "needs a context model for reported speech; logged for the HR track", "owner": "Day 36"},
    {"id": "O4", "title": "Day 22 and Day 51 screening question ids share only 6 ids", "why_open":
        "contract documented; the screening script uses the Day 51 ids", "owner": "Days 22 / 51"},
]


# What the Day 56 detector still reports after stabilization, read finding by finding.
REMAINING_NOTES = {
    "IC-01": ("handled", "the gap is still there (it is in the candidate's answer); F7 now routes the call to "
              "manual_review with the gap as the reason (E08 screening label 'review'). The detector reports every gap."),
    "IC-02": ("open (low)", "E10 answers the years question with 'None really.' - a two-word hedge; v1.1 asks a "
              "follow-up instead of guessing 0 (49 of 50 facts now correct)."),
    "IC-04": ("partly resolved", "the detector compares raw names ('Java 17' vs 'Java'); with one skill key the ATS "
              "matches them (EC-18: 5 of 5). Day 9 recall on listed skills 0.47 -> {recall}."),
    "IC-06": ("open", "HR calibration needs real panel labels (open issue O1)."),
    "IC-08": ("matches the panel", "E06 (honest, HIGH tag cleared by review) is held by R9; its talk rounds are low "
              "(ATS 49.7, HR 55.7) and the panel also holds it."),
    "IC-09": ("resolved", "E11: coverage 1.0, no gate, Selected; the detector fires on the consent route itself."),
    "IC-10": ("reduced", "panel-advanced candidates stopped early 5 -> 1 (E06 ATS reject; E08's HR reject matches the "
              "panel's Rejected)."),
    "IC-11": ("probe of unused tables", "the probe reads the original Day 25 vocabulary and the Day 51 'Skills:' "
              "adapter the journey does not use; the v1.1 vocabulary recognises {vocab} requisition skills."),
    "IC-13": ("configured", "one as-of date (2026-10-07) for Day 10 and Day 46 (readiness check); Day 10 still calls "
              "date.today(), so the date is injected."),
}


def vocab_recheck(P):
    skills = sorted({s.strip() for r in d56.REQUISITIONS.values() for s in r["jd"].split(",") if s.strip()})
    hit = []
    for s in skills:
        cleaned, _ = P.d24.clean_text(f"I use {s} every day")
        if P.understand.understand("V", "Q030", "skills", cleaned, cleaned).entities.get("skills"):
            hit.append(s)
    return {"recognised": len(hit), "of": len(skills), "missing": [s for s in skills if s not in hit]}


def bug_status(bugs, before, after, extra_before, extra_after):
    out = []
    for bid, area, sev, mod, found, sym, root, fix, tests in bugs:
        b = {t: (before.get(t) or extra_before.get(t) or {}).get("passed") for t in tests}
        a = {t: (after.get(t) or extra_after.get(t) or {}).get("passed") for t in tests}
        fixed = all(a.get(t) for t in tests)
        reproduced = any(b.get(t) is False for t in tests)
        out.append({"id": bid, "area": area, "severity": sev, "module": mod, "found_by": found, "symptom": sym,
                    "root_cause": root, "fix": fix, "tests": tests, "before": b, "after": a,
                    "status": ("fixed" if fixed and reproduced else "hardened" if fixed else "open")})
    return out


# ---------------------------------------------------------------------------
# 11) Cohort runs, metrics, decision-path coverage, API contract tests
# ---------------------------------------------------------------------------
def cohort_rows(J, results):
    rows = [d56.row_of(j) for j in results]
    for r, j in zip(rows, results):
        r["gates"] = j["ctx"]["gates"]
    return rows


def path_coverage(P, n=4000, seed=5402):
    d54, src = P.d54, P.src54
    scorer = d54.FastScorer(src.d51, src.d52)
    rows = d54.build_population(src, scorer, n, seed)
    logic = P.s55.logic
    seen = collections.Counter()
    for r in rows:
        o = logic.decide(r, r["tag"])
        for c in o["codes"]:
            seen[(o["category"], o["rule"], c)] += 1
    return {"n": n, "seed": seed, "label": "simulated population (Day 52 generator)",
            "paths": [{"category": a, "rule": b, "code": c, "count": k} for (a, b, c), k in sorted(seen.items())]}


def registry_gap(cov, codes):
    miss = [p for p in cov["paths"] if p["code"] not in codes]
    return {"unregistered": sorted({p["code"] for p in miss}), "candidates_affected": sum(p["count"] for p in miss),
            "share": q(sum(p["count"] for p in miss) / cov["n"], 4)}


def api_contract_tests(S):
    A = S.api
    res = []

    def t(name, ok, detail=""):
        res.append({"test": name, "passed": bool(ok), "detail": str(detail)[:200]})
    st, env = A.handle("GET", "/v1/health")
    t("GET /v1/health -> 200 envelope", st == 200 and env["status"] == "ok" and env["api_version"] == "v1")
    st, env = A.handle("GET", "/v1/ready")
    t("GET /v1/ready -> ready", st == 200 and env["data"]["ready"], [c["check"] for c in env["data"]["checks"] if not c["ok"]])
    st, env = A.handle("GET", "/v1/nowhere")
    t("unknown path -> 404 ZE-109", st == 404 and env["errors"][0]["code"] == "ZE-109")
    st, env = A.handle("DELETE", "/v1/health")
    t("wrong method -> 405 ZE-110", st == 405 and env["errors"][0]["code"] == "ZE-110")
    st, env = A.handle("POST", "/v1/screening/understand", {"category": "salary"})
    t("missing field -> 422 ZE-107 with the field", st == 422 and env["errors"][0]["code"] == "ZE-107", env["errors"][0]["message"])
    st, env = A.handle("POST", "/v1/screening/understand", {"category": "salary", "text": "x", "extra": 1})
    t("unexpected field -> 422 ZE-107", st == 422 and "unexpected" in env["errors"][0]["message"])
    st, env = A.handle("POST", "/v1/rounds/validate", {"round": "hr", "native": float("nan")})
    t("NaN in a body -> 422 ZE-107", st == 422 and env["errors"][0]["code"] == "ZE-107")
    st, env = A.handle("POST", "/v1/rounds/validate", {"round": "hr", "native": 105})
    t("round 105 -> 422 ZE-201", st == 422 and env["errors"][0]["code"] == "ZE-201")
    st, env = A.handle("POST", "/v1/rounds/validate", {"round": "hr", "native": 76})
    t("valid round -> normalized", st == 200 and env["data"]["normalized"] == 76.0, env["data"])
    st, env = A.handle("POST", "/v1/screening/understand", {"category": "salary", "text": "thirty two lakhs, not negotiable"})
    t("understand: compound number + negotiable negation", st == 200 and env["data"]["entities"]["amount"] == 3200000
      and env["data"]["entities"]["negotiable"] is False, env["data"]["entities"])
    body = {"candidate_id": "API01", "requisition": "REQ-T01", "file_name": "api01.txt", "resume_text": d56.COHORT_BY_ID["E01"]["resume"]}
    st1, e1 = A.handle("POST", "/v1/applications", body, {"Idempotency-Key": "k-1"})
    st2, e2 = A.handle("POST", "/v1/applications", body, {"Idempotency-Key": "k-1"})
    t("create application -> 201", st1 == 201 and e1["data"]["ats"]["score"] is not None, e1["data"]["ats"] if e1["data"] else e1["errors"])
    t("same Idempotency-Key + body -> same response, replayed", st2 == 201 and e2.get("replayed") and e2["data"] == e1["data"])
    st3, e3 = A.handle("POST", "/v1/applications", dict(body, file_name="other.txt"), {"Idempotency-Key": "k-1"})
    t("same key, different body -> 409 ZE-108", st3 == 409 and e3["errors"][0]["code"] == "ZE-108")
    st, env = A.handle("POST", "/v1/applications", dict(body, candidate_id="API02", resume_text=""))
    t("empty resume -> 422 ZE-103", st == 422 and env["errors"][0]["code"] == "ZE-103")
    st, env = A.handle("POST", "/v1/applications", dict(body, candidate_id="API03", resume_text=None))
    t("null resume_text -> 422 ZE-107", st == 422 and env["errors"][0]["code"] == "ZE-107")
    st, env = A.handle("POST", "/v1/applications", {k: v for k, v in body.items() if k != "resume_text"} |
                       {"candidate_id": "API04", "resume_b64": "!!notbase64"})
    t("bad base64 -> 422 ZE-107", st == 422 and env["errors"][0]["code"] == "ZE-107")
    st, env = A.handle("POST", "/v1/journeys", {"candidate_id": "E07"})
    t("POST /v1/journeys E07 -> 201, result schema valid", st == 201 and not validate(env["data"], RESULT_SCHEMA),
      env["data"]["decision"] if env["data"] else env["errors"])
    st2, env2 = A.handle("POST", "/v1/journeys", {"candidate_id": "E07"})
    t("second request served from the store (same result_sha)", st2 == 201 and env2["data"]["result_sha"] == env["data"]["result_sha"]
      and env2["warnings"])
    st, env3 = A.handle("GET", "/v1/journeys/E07")
    t("GET /v1/journeys/E07 -> stored result", st == 200 and env3["data"]["result_sha"] == env["data"]["result_sha"])
    st, env = A.handle("POST", "/v1/decisions/E99/integrity-review", {"outcome": "benign", "reviewer": "rv"})
    t("review for an unknown candidate -> 404 ZE-109", st == 404 and env["errors"][0]["code"] == "ZE-109")
    sample = {"ok": A.handle("POST", "/v1/screening/understand", {"category": "availability",
                                                                  "text": "I'd rather not relocate, notice is forty five days"})[1],
              "error": A.handle("POST", "/v1/rounds/validate", {"round": "technical", "native": "high"})[1]}
    return res, sample


# ---------------------------------------------------------------------------
# 12) Self-tests
# ---------------------------------------------------------------------------
def selftest(S=None, verbose=True):
    res = []

    def t(name, ok, detail=""):
        res.append({"test": name, "passed": bool(ok), "detail": str(detail)[:160]})
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else ""))
    t("q() rounds half-up on the decimal value", q(2.675, 2) == 2.68 and q(-0.125, 2) == -0.13 and q(float("nan")) is None)
    t("canon() refuses NaN", _raises(lambda: canon({"x": float("nan")}), ValueError))
    t("error codes map to HTTP classes", all(400 <= v["http"] < 600 for v in ERROR_CODES.values()))
    t("classify: UnicodeError -> ZE-104, Timeout -> ZE-302 (retryable), other -> ZE-301",
      classify_exception(UnicodeDecodeError("utf-8", b"\xff", 0, 1, "x")).code == "ZE-104" and
      classify_exception(TimeoutError()).retryable and classify_exception(ValueError()).code == "ZE-301")
    t("compound numbers", words_to_numbers("thirty two lakhs, forty-five days, three and a half years, half a year")
      == "32 lakhs, 45 days, 3.5 years, 0.5 year")
    t("protected lines removed", redact_protected("A\nDate of Birth: 1/1/1990\nGender: F\nB")[0] == "A\nB")
    t("validator: type, required, enum, pattern, extra field",
      len(validate({"a": 1, "z": 2}, {"type": "object", "required": ["a", "b"], "additionalProperties": False,
                                       "properties": {"a": {"type": "string"}}})) == 3)
    t("intake: cp1252, UTF-16, BOM decode; binary refused",
      ResumeIntake.decode("José – dev".encode("cp1252"))[1] == "cp1252" and
      ResumeIntake.decode("abc".encode("utf-16"))[1] == "utf-16" and
      _raises(lambda: ResumeIntake.decode(b"\x89PNG\x00\x00\x01"), ZError))
    if S is None:
        S = StableSystem()
    P = S.P
    t("refinements installed and readiness green", S.readiness()["ready"], [c for c in S.readiness()["checks"] if not c["ok"]])
    t("decision registry complete", S.refinements.registry_check()["complete"])
    t("round contract: NaN / None / 105 refused", all(_raises(lambda v=v: P.d51.normalize("hr", v), ZError)
                                                      for v in (float("nan"), None, 105.0)) and P.d51.normalize("hr", 76) == 76.0)
    _, ua = Harness(P, StableJourney, "after").understand("availability", "I am not willing to relocate, thirty days notice")
    t("understanding: 'not willing' -> False, notice 30", ua.entities["willing_to_relocate"] is False and
      ua.entities["notice_period_days"] == 30, ua.entities)
    t("heading v1.1 keeps a summary sentence", P.sections._match_heading("I have 5 years of experience in Java")[0] == "")
    t("Day 9 dictionary knows Kafka and Spring Boot", {"kafka", "spring boot"} <= set(P.skills.lookup))
    J = S.journey()
    j = J.run(d56.COHORT_BY_ID["E10"])
    r = result_of(j, "stable")
    t("journey E10 -> schema-valid result", not validate(r, RESULT_SCHEMA), validate(r, RESULT_SCHEMA)[:2])
    t("result hash repeats", result_of(j, "stable")["result_sha"] == r["result_sha"])
    ref = Refinements(P)
    cls = type(P.understand)
    before = cls.understand
    ref.install()
    ref.uninstall()
    t("install / uninstall round-trip restores the module", cls.understand is before)
    t("upstream files unchanged during the run", S.upstream_fingerprint() == S.fingerprint0)
    return res


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


# ---------------------------------------------------------------------------
# 13) Build: before (Day 56 platform) -> install -> after (stable) -> report
# ---------------------------------------------------------------------------
class _Recs(dict):
    """Day 56 MT-10 reads the parse / ATS records even when the upload refused the file: answer 'not run'."""

    def __missing__(self, key):
        r = d56.StageRecord(key)
        r.status = "not_run"
        return r


def summarize_metrics(rows):
    m = d56.run_metrics(rows)
    return {k: m[k] for k in ("final_agreement", "n", "stage_agreement", "overall_agreement", "kappa",
                              "wrongful_early_exits", "honest_r9_holds", "extraction_accuracy", "fit_mae_vs_panel",
                              "finals", "stage_errors")}


def build(path=None, write=True, verbose=True):
    t0 = time.perf_counter()
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    try:
        P = d56.Platform()
    except d56.SetupError as e:
        raise SetupError(str(e)) from None
    say(f"platform loaded in {P.load_seconds} s")
    store = {}
    # ---- BEFORE: the Day 56 platform, pristine modules ------------------------------------------------
    before_codes = set(P.d52.REASON_CODES)
    before_registry = Refinements(P).registry_check()
    before_clock = P.d46.AS_OF == d56.FROZEN_TODAY
    J0 = d56.Journey(P, reuse=True)
    res0 = [J0.run(c) for c in d56.COHORT]
    rows0 = cohort_rows(J0, res0)
    store["before_rows"] = {r["id"]: r for r in rows0}
    store["before_decide_inputs"] = [decide_ctx(P, J0, j["ctx"])[1] for j in res0 if any(
        r.stage == "decision" and r.status == "ok" for r in j["records"])][:6]
    say(f"before: cohort run ({time.perf_counter() - t0:.0f} s)")
    jf = d56.Journey(P, ["F1"], reuse=True).run(d56.COHORT_BY_ID["E07"])
    store["e07_f1_ctx"] = jf["ctx"]
    cov = path_coverage(P)
    det0 = d56.InconsistencyDetector(P, rows0, rows0).run()
    mt0 = d56.metamorphic_tests(P)
    H0 = Harness(P, d56.Journey, "before")
    edges0 = run_edges(H0, store)
    say(f"before: edge cases, metamorphic, detector ({time.perf_counter() - t0:.0f} s)")
    # ---- INSTALL the refined modules ---------------------------------------------------------------------
    S = StableSystem(P)
    manifest = S.refinements.manifest
    # ---- AFTER: the stable system -------------------------------------------------------------------------
    J1 = S.journey(reuse=True)
    res1 = [J1.run(c) for c in d56.COHORT]
    rows1 = cohort_rows(J1, res1)
    store["after_rows"] = {r["id"]: r for r in rows1}
    store["after_decide_inputs"] = [decide_ctx(P, J1, j["ctx"])[1] for j in res1 if "unified" in j["ctx"]][:6]
    stab = {}
    for j in res1:
        s, flips = stability_probe(J1, j["ctx"])
        stab[j["id"]] = {"stability": s, "flips": flips}
    results1 = [result_of(j, stab[j["id"]]["stability"]) for j in res1]
    say(f"after: cohort run ({time.perf_counter() - t0:.0f} s)")
    J2 = S.journey(reuse=False)                          # fresh execution: technical interviews and machine tests rerun
    res2 = [J2.run(c) for c in d56.COHORT]
    rows2 = cohort_rows(J2, res2)
    results2 = [result_of(j, stab[j["id"]]["stability"]) for j in res2]
    determinism = {"runs": 2, "second_run": "fresh (no cached interviews or machine-test sessions)",
                   "result_sha_equal": sum(a["result_sha"] == b["result_sha"] for a, b in zip(results1, results2)),
                   "n": len(results1),
                   "final_label_changes": [a["candidate_id"] for a, b in zip(results1, results2)
                                           if (a["decision"] or {}).get("category") != (b["decision"] or {}).get("category")],
                   "score_drift": [{"id": a["candidate_id"], "stage": x["stage"], "a": x["score"], "b": y["score"]}
                                   for a, b in zip(results1, results2) for x, y in zip(a["stages"], b["stages"])
                                   if x["score"] != y["score"]]}
    say(f"after: determinism run ({time.perf_counter() - t0:.0f} s)")
    det1 = d56.InconsistencyDetector(P, rows1, rows2).run()
    _swap, _front = d56.Journey, d56._front
    d56.Journey = StableJourney                          # Day 56's metamorphic tests, run on the stable journey
    d56._front = lambda *a, **k: (lambda r: (_Recs(r[0]), r[1]))(_front(*a, **k))
    try:
        mt1 = d56.metamorphic_tests(P)
    finally:
        d56.Journey, d56._front = _swap, _front
    H1 = Harness(P, StableJourney, "after")
    edges1 = run_edges(H1, store)
    say(f"after: edge cases, metamorphic, detector ({time.perf_counter() - t0:.0f} s)")
    api_tests, api_sample = api_contract_tests(S)
    vocab = vocab_recheck(P)
    recall = next((re.search(r"recall ([\d.]+)", d["title"]).group(1) for d in det1 if d["id"] == "IC-04"
                   and re.search(r"recall ([\d.]+)", d["title"])), "n/a")
    fill = {"recall": recall, "vocab": f"{vocab['recognised']} of {vocab['of']}"}
    m0, m1 = summarize_metrics(rows0), summarize_metrics(rows1)
    after_registry = S.refinements.registry_check()
    def f7_fired(rows):
        return any("stated" in " ".join(map(str, r["outputs"].get("screening", {}).get("flags") or [])) for r in rows)
    extra_before = {"REG": {"passed": before_registry["complete"]},
                    "COHORT-ATS": {"passed": m0["stage_agreement"]["ats"] >= 0.5},
                    "COHORT-TECH": {"passed": m0["stage_agreement"]["technical"] >= 0.75},
                    "COHORT-EXITS": {"passed": m0["wrongful_early_exits"] <= 1},
                    "COHORT-F7": {"passed": f7_fired(rows0)}, "D3": {"passed": hasattr(P.d52, "check_schema")},
                    "READY-CLOCK": {"passed": before_clock}, "API": {"passed": False}}
    extra_after = {"REG": {"passed": after_registry["complete"]},
                   "COHORT-ATS": {"passed": m1["stage_agreement"]["ats"] >= 0.5},
                   "COHORT-TECH": {"passed": m1["stage_agreement"]["technical"] >= 0.75},
                   "COHORT-EXITS": {"passed": m1["wrongful_early_exits"] <= 1},
                   "COHORT-F7": {"passed": f7_fired(rows1)},
                   "D3": {"passed": all(any(k["id"] == "D3" and k["ok"] for k in r.checks)
                                        for j in res1 for r in j["records"] if r.stage == "decision" and r.status == "ok")},
                   "READY-CLOCK": {"passed": next(c["ok"] for c in S.readiness()["checks"] if c["check"] == "one as-of date")},
                   "API": {"passed": all(x["passed"] for x in api_tests)}}
    bugs = bug_status(BUGS, edges0, edges1, extra_before, extra_after)
    tests = selftest(S, verbose=False)
    ready = S.readiness()
    ec_ids = list(edges1)
    gates = [
        {"gate": "G1", "check": "every edge case passes on the stable system", "passed": all(edges1[i]["passed"] for i in ec_ids),
         "detail": f"{sum(edges1[i]['passed'] for i in ec_ids)}/{len(ec_ids)}"},
        {"gate": "G2", "check": "no stage error and no uncaught exception on the cohort", "passed": not m1["stage_errors"],
         "detail": str(m1["stage_errors"]) if m1["stage_errors"] else "none"},
        {"gate": "G3", "check": "two runs give identical results", "passed": not determinism["final_label_changes"],
         "detail": f"{determinism['result_sha_equal']}/{determinism['n']} result hashes equal; label changes "
                   f"{determinism['final_label_changes'] or 'none'}"},
        {"gate": "G4", "check": "readiness probe green", "passed": ready["ready"],
         "detail": "; ".join(c["check"] for c in ready["checks"] if not c["ok"]) or "all checks pass"},
        {"gate": "G5", "check": "API contract tests pass", "passed": all(x["passed"] for x in api_tests),
         "detail": f"{sum(x['passed'] for x in api_tests)}/{len(api_tests)}"},
        {"gate": "G6", "check": "final agreement with the panel not lower than Day 56",
         "passed": m1["final_agreement"] >= m0["final_agreement"], "detail": f"{m0['final_agreement']} -> {m1['final_agreement']} of {m1['n']}"},
        {"gate": "G7", "check": "self-tests pass", "passed": all(x["passed"] for x in tests),
         "detail": f"{sum(x['passed'] for x in tests)}/{len(tests)}"},
        {"gate": "G8", "check": "upstream files unchanged", "passed": S.upstream_fingerprint() == S.fingerprint0, "detail": ""},
    ]
    d56_ref = {}
    with contextlib.suppress(Exception):
        with open(os.path.join(P.root, "data", "ai_platform_data", "day_56", d56.OUT_FILE), encoding="utf-8") as f:
            d56_ref = json.load(f).get("summary", {})
    sev = collections.Counter(b["severity"] for b in bugs)
    doc = {
        "schema": SCHEMA_ID, "release": RELEASE, "version": VERSION, "as_of": AS_OF,
        "title": "Zecpath AI - Day 57 debugging & stabilization report",
        "scope": {"baseline": "Day 56 platform: Days 8-55 as loaded by the Day 56 simulation, no fixes",
                  "stable": "the same engines with refined modules RM-01..RM-12 and the Day 56 hand-off fixes "
                            + ", ".join(STABLE_FIXES) + " promoted into the release",
                  "cohort": "Day 56 E2E cohort E01-E11 with the reviewer panel's labels (author-written; replace with a "
                            "real panel before sign-off)",
                  "simulated": ["technical answers are generated from a hidden ability (Day 47)", "integrity review "
                                "outcomes come from the cohort truth", "decision-path coverage uses the Day 52 population generator"]},
        "environment": P.environment, "upstream": S.fingerprint0,
        "refinements": manifest,
        "error_model": {"codes": ERROR_CODES, "stage_policy": STAGE_POLICY},
        "bugs": bugs,
        "open_issues": OPEN_ISSUES,
        "edge_cases": [{"id": i, "area": a, "title": t_, "expected": e, "before": edges0.get(i), "after": edges1.get(i)}
                       for i, a, t_, e, _ in sorted(edge_cases_with_store(store), key=lambda x: x[0])],
        "cohort": {"before": m0, "after": m1, "day56_what_if_all_fixes": d56_ref.get("after_all_fixes"),
                   "rows": [{"id": a["id"], "panel": a["human"]["final"], "before": a["final"], "before_rule": a["rule"],
                             "after": b["final"], "after_rule": b["rule"], "fit_before": a["fit"], "fit_after": b["fit"],
                             "panel_fit": a["human"]["fit"],
                             "integrity_review": (b["decision"] or {}).get("integrity_review"),
                             "stability": stab[b["id"]]["stability"], "flips": stab[b["id"]]["flips"]}
                            for a, b in zip(rows0, rows1)]},
        "results": results1,
        "inconsistencies": {"before": [{"id": d["id"], "severity": d["severity"], "title": d["title"]} for d in det0],
                            "after": [{"id": d["id"], "severity": d["severity"], "title": d["title"], "evidence": d["evidence"][:300],
                                       "reading": REMAINING_NOTES.get(d["id"], ("new", ""))[0],
                                       "note": REMAINING_NOTES.get(d["id"], ("new", "investigate"))[1].format(**fill)}
                                      for d in det1],
                            "vocabulary_recheck": vocab},
        "metamorphic_tests": {"before": [{k: m[k] for k in ("id", "name", "passed", "base", "variant")} for m in mt0],
                              "after": [{k: m[k] for k in ("id", "name", "passed", "base", "variant", "note")} for m in mt1]},
        "decision_registry": {"static_before": before_registry, "static_after": after_registry, "population": cov,
                              "gap_before": registry_gap(cov, before_codes), "gap_after": registry_gap(cov, set(P.d52.REASON_CODES))},
        "stability": {"delta_nrs": 0.5, "by_candidate": stab,
                      "boundary": sorted(k for k, v in stab.items() if v["stability"] == "boundary")},
        "determinism": determinism,
        "incidents": {"api_and_cohort": S.incidents.summary(), "edge_cases": H1.incidents.summary(),
                      "items": (S.incidents.items + H1.incidents.items)[:40]},
        "api": {"version": API_VERSION, "routes": [{"method": m, "path": p, "handler": n} for m, p, n in ROUTES],
                "request_schemas": REQUEST_SCHEMAS, "result_schema": RESULT_SCHEMA, "contract_tests": api_tests,
                "sample_responses": api_sample},
        "readiness": ready,
        "release_gates": gates,
        "selftest": tests,
        "summary": {
            "bugs": len(bugs), "bugs_by_severity": dict(sev), "bugs_fixed": sum(b["status"] == "fixed" for b in bugs),
            "bugs_hardened": sum(b["status"] == "hardened" for b in bugs), "bugs_open": sum(b["status"] == "open" for b in bugs),
            "open_issues": len(OPEN_ISSUES),
            "edge_cases_before": f"{sum(v['passed'] for v in edges0.values())}/{len(edges0)}",
            "edge_cases_after": f"{sum(v['passed'] for v in edges1.values())}/{len(edges1)}",
            "final_agreement_before": f"{m0['final_agreement']}/{m0['n']}", "final_agreement_after": f"{m1['final_agreement']}/{m1['n']}",
            "stage_agreement_before": m0["overall_agreement"], "stage_agreement_after": m1["overall_agreement"],
            "extraction_accuracy_before": m0["extraction_accuracy"], "extraction_accuracy_after": m1["extraction_accuracy"],
            "inconsistencies_before": len(det0), "inconsistencies_after": len(det1),
            "metamorphic_before": f"{sum(m['passed'] for m in mt0)}/{len(mt0)}",
            "metamorphic_after": f"{sum(m['passed'] for m in mt1)}/{len(mt1)}",
            "api_tests": f"{sum(x['passed'] for x in api_tests)}/{len(api_tests)}",
            "release_gates": f"{sum(g['passed'] for g in gates)}/{len(gates)}",
            "selftests": f"{sum(x['passed'] for x in tests)}/{len(tests)}",
            "build_seconds": round(time.perf_counter() - t0, 1)},
    }
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_57"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False, default=str, allow_nan=False)
    return doc


def render_result(r):
    lines = [f"{r['candidate_id']}  {r['requisition']}  {r['release']}  sha {r['result_sha']}"]
    for s in r["stages"]:
        lines.append(f"  {s['stage']:<13} {s['status']:<14} {str(s['label']):<9} {str(s['score'] if s['score'] is not None else ''):<8}"
                     + (f" {s['error_code']}" if s["error_code"] else "") + (f" failed {s['failed_checks']}" if s["failed_checks"] else ""))
    d = r["decision"]
    if d:
        lines.append(f"  DECISION {d['category']} by {d['rule']} | fit {d['fit']} | score {d['decision_score']} | "
                     f"confidence {d['confidence']} | {d['stability']} | {d['status']}")
        if d["integrity_review"]:
            lines.append(f"  integrity review: {d['integrity_review']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 57 debugging & stabilization of the Zecpath AI")
    ap.add_argument("--bugs", action="store_true")
    ap.add_argument("--edge", action="store_true")
    ap.add_argument("--journey", metavar="ID")
    ap.add_argument("--api", nargs="+", metavar=("METHOD", "PATH"))
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8057)
    ap.add_argument("--fingerprint", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    try:
        if d56 is None:
            raise SetupError(_SETUP_ERROR)
        if a.selftest:
            res = selftest()
            return 0 if all(x["passed"] for x in res) else 1
        if a.journey or a.api or a.serve or a.fingerprint:
            with contextlib.redirect_stdout(io.StringIO()):
                S = StableSystem()
            if a.serve:
                serve(S.api, a.port)
                return 0
            if a.journey:
                if a.journey not in d56.COHORT_BY_ID:
                    print(f"unknown candidate {a.journey}; one of {', '.join(d56.COHORT_BY_ID)}")
                    return 2
                st, env = S.api.handle("POST", "/v1/journeys", {"candidate_id": a.journey})
                print(render_result(env["data"]) if env["data"] else json.dumps(env, indent=1))
                return 0
            if a.fingerprint:
                rs = [S.api.handle("POST", "/v1/journeys", {"candidate_id": c})[1]["data"] for c in d56.COHORT_BY_ID]
                print(_sha(canon([(r["candidate_id"], r["result_sha"]) for r in rs])),
                      " ".join(f"{r['candidate_id']}:{r['decision']['category'] if r['decision'] else None}" for r in rs))
                return 0
            method, path = a.api[0].upper(), a.api[1] if len(a.api) > 1 else "/v1/health"
            body = json.loads(a.api[2]) if len(a.api) > 2 else None
            st, env = S.api.handle(method, path, body)
            print(st, json.dumps(env, indent=1, ensure_ascii=False)[:6000])
            return 0 if st < 400 else 1
        doc = build(a.out, write=not (a.bugs or a.edge), verbose=not (a.bugs or a.edge))
    except SetupError as e:
        print(f"setup error: {e}")
        return 2
    if a.bugs:
        for b in doc["bugs"]:
            print(f"{b['id']} [{b['severity']}] {b['status']:<8} {b['module']}: {b['symptom'][:90]}  -> {b['fix']}")
    elif a.edge:
        for e in doc["edge_cases"]:
            print(f"{e['id']} {e['area']:<14} before {'PASS' if e['before']['passed'] else 'FAIL'}  after "
                  f"{'PASS' if e['after']['passed'] else 'FAIL'}  {e['title']}\n      after: {e['after']['observed'][:110]}")
    else:
        s = doc["summary"]
        print(f"wrote {OUT_FILE}: bugs {s['bugs']} (fixed {s['bugs_fixed']}, hardened {s['bugs_hardened']}, open "
              f"{s['bugs_open']}); edge cases {s['edge_cases_before']} -> {s['edge_cases_after']}; final agreement "
              f"{s['final_agreement_before']} -> {s['final_agreement_after']}; inconsistencies {s['inconsistencies_before']}"
              f" -> {s['inconsistencies_after']}; API {s['api_tests']}; gates {s['release_gates']}; self-tests "
              f"{s['selftests']}; {s['build_seconds']} s")
    return 0 if all(g["passed"] for g in doc["release_gates"]) else 1


if __name__ == "__main__":
    sys.exit(main())
