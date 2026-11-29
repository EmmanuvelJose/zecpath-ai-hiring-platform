"""
Day 42 - Optimization & Stability: Stable HR Interview AI
=========================================================
Improves the reliability and consistency of the AI HR interview built in
Days 34-39 and tested end to end on Day 40. Single file covering the three
Day 42 deliverables:

  1) Stable HR interview AI     -> StableHRInterviewAI (the optimized pipeline)
       The real Day 34-39 modules, loaded by path and never modified, wrapped
       by five stabilizing layers:
         TranscriptCleaner     raw ASR text -> a delivery view (fillers, pauses,
                               restarts kept for Day 35/36) and a content view
                               (fillers, stutters, tags, timestamps removed;
                               spoken numbers -> digits) for Day 34 and Day 37
         StableFollowUpEngine  Day 34 on the content view; difficulty moves on
                               primary answers only, with a dead band, so
                               delivery noise cannot change the question path
         StableBehavioralAnalyzer
                               Day 36 with certainty counted only next to an
                               action and tone flags split by polarity
         RefinedScoringEngine  Day 37 with evidence-linked specificity, wider
                               fact extraction, a content gate, an anomaly guard
                               and one decision policy with a visible borderline
         StableSummarizer      Day 39 on the same policy, plus seniority routing,
                               availability routing and a reachable
                               'content stronger than delivery' note
       plus an Accelerator (memoised hot paths, reused engines, per-answer
       cache) that changes no output byte.
  2) Optimization report        -> build_report()
       before (system as built) vs after (stable) on the Day 40 sessions and
       on a new, separately rated holdout set: accuracy against the manual
       rubric, false advances / false holds, concern recall and precision,
       follow-up plan stability under 16 input changes, the Day 40 metamorphic
       suite plus new ASR-noise tests, scoring anomalies found by the guard,
       processing speed per stage, transcript-cleanup tests and an ablation of
       every fix.
  3) Refined scoring engine     -> RefinedScoringEngine + DecisionPolicy
       HR score = min(Day 37 weighted score, relevance + 15); the Day 37
       report is validated and repaired by AnomalyGuard; Day 37 and Day 39
       share one decision with reasons and a 'borderline' flag.

What this is NOT: a validation on real candidates. Personas, transcripts and
manual ratings are synthetic (one rater). Every rule below comes from a Day 40
recommendation and was fixed before the holdout set was scored; the holdout
ratings were written before any Day 42 score was computed.

Pure standard library. Requires Python 3.14 (the Day 35/36 modules do).

Usage
-----
  python stable_hr_interview_ai.py                    # full run, writes optimization_report.json
  python stable_hr_interview_ai.py --quick            # accuracy before/after only (no stability suites, no benchmark)
  python stable_hr_interview_ai.py --session S04      # one session, as built vs stable, answer by answer
  python stable_hr_interview_ai.py --clean "Um, so, I, I have ninety days notice [inaudible]"
  python stable_hr_interview_ai.py --benchmark        # processing-speed benchmark only
  python stable_hr_interview_ai.py --selftest         # built-in checks
  python stable_hr_interview_ai.py --json out.json    # choose the output file
  python stable_hr_interview_ai.py --root "path/to/zecpath-ai-hiring-platform"

Exit codes: 0 success, 1 a self-test or acceptance gate failed (with --strict), 2 setup error.
"""
import argparse
import contextlib
import copy
import functools
import gc
import hashlib
import importlib.util
import json
import os
import re
import statistics
import sys
import time
from datetime import date

VERSION = "1.0.0"
REPORT_SCHEMA_ID = "zecpath/hr-optimization-report/1.0"

# ---------------------------------------------------------------------------
# Configuration (every tunable constant lives here; each rule cites its source)
# ---------------------------------------------------------------------------
CONFIG = {
    "cleanup": {                      # Day 42: transcript cleanup
        "content_view_for": ["day34", "day37"],       # content scorers read clean text
        "delivery_view_for": ["day35", "day36"],      # delivery scorers keep fillers and pauses
        "repeat_ignore": ["that", "had", "is", "very", "really", "no", "yes", "many", "far", "bye", "so", "well"],
        "number_units": ["year", "years", "month", "months", "week", "weeks", "day", "days", "hour", "hours",
                         "minute", "minutes", "percent", "people", "members", "engineers", "stores", "accounts",
                         "clients", "customers", "candidates", "times", "teams", "projects", "calls", "tests",
                         "warehouses", "sites", "crore", "lakh", "million", "thousand"],
    },
    "followup": {                     # Day 42: follow-up logic stability (Day 40 MT2, CM1)
        "followup_ability_weight": 0.0,   # probe answers do not move the difficulty level
        "level_deadband": 0.03,           # promote at threshold + 0.03, demote at threshold - 0.03
        "ownership_neutral_level": True,  # 'we' phrasing is probed, but does not lower the level (MT8)
    },
    "scoring": {                      # Day 42: refined scoring engine (Day 40 R1-R10)
        "content_gate": 15.0,             # R1: delivery lifts at most one band above relevance
        "own_specificity": True,          # R5: numbers / names count only in first-person sentences
        "on_topic_length": True,          # R5: answer length counted on on-topic sentences only
        "element_synonyms": True,         # F3: paraphrase-robust element cues (Day 34 and Day 37)
        "certainty_needs_action": True,   # R5/F13: 'definitely' counts only beside an action
        "question_aware": False,          # R6: kept off - Day 40 RC-2 lifted weak answers as much as strong ones
        "evidence_prior": None,           # R9: kept at 65/60 - needs the Day 35/36 fairness audits first
        "tone_polarity": True,            # R4
        "extended_facts": True,           # R3 + R10 (numbers via cleanup, 'I have N years in <field>')
        "seniority": {"multiple": 2.0, "margin_years": 5},   # R2: flag if years >= max(2 x band max, band max + 5)
        "delivery_note": {"hesitation_per_100w": 8.0, "relevance_min": 45.0},   # R8
        "availability_notice_days": 60,   # notice above this needs a conversation before advancing
    },
    "decision": {                     # Day 42: one decision policy (R7)
        "blocking_risks": ["role_fit", "availability", "data_consistency", "integrity"],
        "labels": ["Advance", "Human review", "Extend interview", "Hold - human decision"],
    },
    "speed": {"memoize": True, "cache_size": 8192, "benchmark_repeats": 5},
    "acceptance": {                   # Day 40 R11 release gate, plus Day 42 stability targets
        "session_mae_max": 7.0, "ccc_min": 0.75, "decision_kappa_min": 0.60, "false_advance_max": 0,
        "concern_recall_min": 0.80, "concern_precision_min": 0.80, "metamorphic_pass": "all",
        "plan_stability_min": 0.90, "anomalies_max": 0, "speedup_min": 1.5,
    },
}
NEGATIVE_TONE = ("negative about others", "strongly self-critical")
FIRST_PERSON = re.compile(r"\b(?:i|i'm|i've|i'd|my|me|we|we're|we've|our|us)\b", re.IGNORECASE)
DAY_FOLDERS = {"day34": ("interview_ai", "dynamic_followup_engine.py"),
               "day35": ("interview_ai", "communication_scoring_model.py"),
               "day36": ("interview_ai", "confidence_stress_analyzer.py"),
               "day37": ("interview_ai", "hr_interview_scoring_engine.py"),
               "day39": ("interview_ai", "interview_summary_generator.py"),
               "day40": ("interview_ai", "hr_interview_simulation.py")}


# ---------------------------------------------------------------------------
# 0) Loading the system (Days 34-39) and the Day 40 test harness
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


def find_root(root=None):
    """The project folder (interview_ai/ holds Days 34-40). An explicit root must be right (no silent fallback to
    another copy); otherwise the folders next to and above this file are searched."""
    if root:
        if os.path.isfile(os.path.join(root, *DAY_FOLDERS["day40"])):
            return os.path.abspath(root)
        raise SetupError(f"--root {root!r} does not contain {os.path.join(*DAY_FOLDERS['day40'])}")
    here = os.path.dirname(os.path.abspath(__file__))
    for up in range(4):
        c = os.path.join(here, *[".."] * up)
        if os.path.isfile(os.path.join(c, *DAY_FOLDERS["day40"])):
            return os.path.abspath(c)
    raise SetupError("project folder not found (interview_ai/ with Days 34-40); use --root")


class Upstream:
    """The Day 40 harness (personas, manual ratings, metrics) and, through it, the
    Day 34-39 modules - the same file objects, fingerprinted."""

    def __init__(self, root=None):
        self.root = find_root(root)
        self.d40 = _load("day40", os.path.join(self.root, *DAY_FOLDERS["day40"]))
        self.sut = self.d40.SystemUnderTest(self.root)
        self.mod = self.sut.mod
        with open(os.path.join(self.root, *DAY_FOLDERS["day40"]), "rb") as fh:
            self.d40_sha = hashlib.sha256(fh.read()).hexdigest()[:16]
        self.d40.MANUAL.update(HOLDOUT_MANUAL)              # the holdout keeps its own frozen ratings

    def describe(self):
        out = self.sut.describe()
        out["day40"] = {"path": os.path.join(*DAY_FOLDERS["day40"]), "sha256": self.d40_sha,
                        "version": self.d40.VERSION, "role": "test harness: personas, manual ratings, metrics"}
        return out


# ---------------------------------------------------------------------------
# 1) Transcript cleanup
# ---------------------------------------------------------------------------
_UNITS = {w: i for i, w in enumerate([
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"
])}
_TENS = {w: 10 * (i + 2) for i, w in enumerate([
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
])}
_SCALES = {"hundred": 100, "thousand": 1000}
_NUM_WORD = "|".join(sorted(list(_UNITS) + list(_TENS) + list(_SCALES), key=len, reverse=True))
_NUM_RUN_RE = re.compile(rf"\b(?:a\s+(?=(?:hundred|thousand)\b))?(?:{_NUM_WORD})(?:(?:\s+and\s+|[\s-]+)(?:{_NUM_WORD}))*\b",
                          re.IGNORECASE)


def parse_number_words(run):
    """'forty-five' -> 45, 'two hundred and ten' -> 210, 'a hundred' -> 100.
    Returns None for sequences that are not one number ('two three', 'twenty twenty')."""
    tokens = [t for t in re.split(r"[\s-]+", run.lower()) if t and t != "and"]
    if tokens and tokens[0] == "a":
        tokens = ["one"] + tokens[1:]
    total, cur, last = 0, 0, None           # last: kind of the previous token
    for t in tokens:
        if t in _UNITS:
            v = _UNITS[t]
            if last in ("unit", "teen") or (last == "tens" and (v == 0 or v >= 10)):
                return None
            cur += v
            last = "teen" if v >= 10 else "unit"
        elif t in _TENS:
            if last in ("unit", "teen", "tens"):
                return None
            cur += _TENS[t]
            last = "tens"
        elif t == "hundred":
            if last not in ("unit", "teen") or cur >= 100:
                return None
            cur *= 100
            last = "hundred"
        elif t == "thousand":
            if last is None or last == "thousand":
                return None
            total += cur * 1000
            cur, last = 0, "thousand"
        else:
            return None
    return total + cur


class CleanText:
    __slots__ = ("inaudible", "ops", "text")

    def __init__(self, text, ops, inaudible):
        self.text, self.ops, self.inaudible = text, ops, inaudible


class TranscriptCleaner:
    """raw ASR transcript -> two views.

    delivery view: speaker labels, interviewer lines, timestamps and non-speech tags
                   ([inaudible], [noise], (laughs)) removed; fillers, repeats, restarts and
                   '<2.4>' pause marks KEPT - they are what Day 35/36 measure.
    content view:  the delivery view with fillers, discourse fillers, stutters, restarts,
                   cut-off words and pause marks removed, spoken numbers as digits,
                   casing and punctuation repaired - what Day 34 and Day 37 judge.
    Both are idempotent: clean(clean(x)) == clean(x)."""

    # ASR timestamps are bracketed ('[00:01:12]') or open a line ('00:01:12 Candidate: ...'); a clock
    # time the candidate says ('I can start at 9:30') is content and is kept
    TS_RE = re.compile(r"[\[(]\s*\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?\s*[\])]|^[ \t]*\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b", re.M)
    OTHER_SPEAKER_RE = re.compile(r"(?im)^\s*(?:interviewer|recruiter|hr|q)\s*:.*$")
    SPEAKER_RE = re.compile(r"(?im)^\s*(?:candidate|applicant|a|speaker\s*\d+)\s*:\s*")
    TAG_RE = re.compile(r"\[(?:inaudible|unintelligible|indistinct|noise|background noise|crosstalk|laughs?|laughter|"
                        r"music|silence|coughs?|sighs?|static)[^\]]*\]|\((?:inaudible|laughs?|coughs?|sighs?)[^)]*\)", re.I)
    INAUDIBLE_RE = re.compile(r"\[(?:inaudible|unintelligible|indistinct)",  re.IGNORECASE)
    PAUSE_RE = re.compile(r"\s*(?:<\d+(?:\.\d+)?>|\[pause[^\]]*\])\s*",  re.IGNORECASE)
    # lower-case or capitalized only ('ER' is a place, not a filler) and never after a number ('5 mm')
    FILLER_RE = re.compile(r",?\s*(?<!\d)(?<!\d )\b(?:[Uu]m+|[Uu]h+m*|[Ee]rm+|[Ee]r|[Hh]m+|[Mm]m+|[Aa]h+)\b\s*,?")
    LEAD_DISCOURSE_RE = re.compile(r"(^|[.!?]\s+)(?:(?:so|okay|ok|well|right|like|yeah|you know|i mean|sorry)\s*,\s*)+", re.I)
    MID_DISCOURSE_RE = re.compile(r",?\s*\b(?:you know|i mean)\s*,",  re.IGNORECASE)
    CUT_RE = re.compile(r"\b([A-Za-z]+)-\s+(?=\1)",  re.IGNORECASE)
    RESTART_RE = re.compile(r"\b([A-Za-z']+\s+[A-Za-z']+)(?:\s*,|\s*\.\.\.|\s*…)\s+\1\b", re.IGNORECASE)
    STUTTER_RE = re.compile(r"\b([A-Za-z']+)(\s*,|\s*\.\.\.|\s*…)?\s+\1\b",  re.IGNORECASE)
    UNIT_HYPHEN_RE = re.compile(r"\b(\d+)-(day|week|month|year|hour|minute)\b",  re.IGNORECASE)

    def __init__(self, cfg=None):
        cfg = cfg or CONFIG["cleanup"]
        self.ignore = set(cfg["repeat_ignore"])
        self.units = set(cfg["number_units"])
        self.content = functools.lru_cache(4096)(self._content)     # the same answer is cleaned by
        self.delivery = functools.lru_cache(4096)(self._delivery)   # several stages: clean it once

    @staticmethod
    def _norm(t):
        return (t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
                .replace("—", " - ").replace("–", "-"))

    def _delivery(self, raw):
        ops = {}
        t = self._norm(raw or "")
        inaudible = len(self.INAUDIBLE_RE.findall(t))
        # timestamps first: '[00:00:07] Interviewer: ...' must lose its stamp before the speaker is recognised
        for name, rx, rep in (("timestamps", self.TS_RE, " "), ("interviewer_lines", self.OTHER_SPEAKER_RE, " "),
                              ("speaker_labels", self.SPEAKER_RE, " "), ("non_speech_tags", self.TAG_RE, " ")):
            t, n = rx.subn(rep, t)
            if n:
                ops[name] = n
        t = re.sub(r"\s+", " ", t).strip()
        return CleanText(t, ops, inaudible)

    def _numbers(self, t, ops):
        def rep(m):
            run = m.group(0)
            v = parse_number_words(run)
            if v is None:
                return run
            nxt = re.match(r"\s*([A-Za-z]+)(?:\W+([A-Za-z]+))?", t[m.end():])
            nxt_word = nxt[1].lower() if nxt else ""
            after_unit = (nxt[2] or "").lower() if nxt else ""
            sentence_start = not t[:m.start()].strip() or t[:m.start()].rstrip()[-1] in ".!?"
            multi = len([x for x in re.split(r"[\s-]+", run) if x.lower() != "and"]) > 1
            unit = nxt_word in self.units and not run.lower().startswith("a ")
            if unit and v == 1 and nxt_word in ("day", "week", "month", "year") and sentence_start and after_unit != "of":
                unit = False    # 'One day I realized' is an idiom; 'in one month', 'one day of delay' are quantities
            if v >= 13 or multi or unit:
                ops["numbers"] = ops.get("numbers", 0) + 1
                return str(v)
            return run

        return _NUM_RUN_RE.sub(rep, t)

    def _dedupe(self, t, ops):
        def rep(m):             # 'is, is' (a pause mark between) is a stutter; 'had had' / 'twenty twenty' may not be
            w = m.group(1).lower()
            if not m.group(2) and (w in self.ignore or w in _UNITS or w in _TENS):
                return m.group(0)
            ops["repeats"] = ops.get("repeats", 0) + 1
            return m.group(1)
        for _ in range(4):
            t2, n = self.RESTART_RE.subn(lambda m: (ops.__setitem__("restarts", ops.get("restarts", 0) + 1), m.group(1))[1], t)
            t2 = self.STUTTER_RE.sub(rep, t2)
            if t2 == t:
                break
            t = t2
        return t

    def _content(self, raw, question=None):
        d = self._delivery(raw)
        ops = dict(d.ops)
        t = d.text
        t, n = self.PAUSE_RE.subn(" ", t)
        if n:
            ops["pause_marks"] = n
        t, n = self.FILLER_RE.subn(" ", t)
        if n:
            ops["fillers"] = n
        t = re.sub(r"\s+", " ", t).strip()
        t, n = self.MID_DISCOURSE_RE.subn(" ", t)
        t, n2 = self.LEAD_DISCOURSE_RE.subn(lambda m: m.group(1), t)
        if n + n2:
            ops["discourse_fillers"] = n + n2
        t, n = self.CUT_RE.subn("", t)
        if n:
            ops["cut_words"] = n
        t = self._dedupe(t, ops)
        t = self._numbers(t, ops)
        t, n = self.UNIT_HYPHEN_RE.subn(r"\1 \2", t)        # '60-day notice' -> '60 day notice'
        if n:
            ops["unit_hyphens"] = n
        # punctuation and spacing
        t = re.sub(r"\s+([,.;:!?])", r"\1", t)
        t = re.sub(r",\s*,+", ",", t)
        t = re.sub(r",\s*([.;:!?])", r"\1", t)
        t = re.sub(r"^[\s,.;:]+", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        # casing: pronoun 'I' and sentence starts (lower-case ASR output)
        t2 = re.sub(r"\bi\b(?=(?:'m|'ve|'d|'ll)?(?:\W|$))", "I", t)
        t2 = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t2)
        if t2 != t:
            ops["casing"] = ops.get("casing", 0) + 1
            t = t2
        if question and "?" in t.split(". ")[0][:200]:        # the candidate first repeats the question
            first, _, rest = t.partition("?")
            qs = set(re.findall(r"[a-z]{4,}", question.lower()))
            fs = set(re.findall(r"[a-z]{4,}", first.lower()))
            if rest.strip() and qs and len(qs & fs) / max(1, len(fs)) >= 0.6:
                t = rest.strip()
                ops["question_echo"] = 1
        if t and t[-1] not in ".!?":
            t += "."
        return CleanText(t, ops, d.inaudible)


# ---------------------------------------------------------------------------
# 2) Processing speed: memoised hot paths (outputs are byte-identical)
# ---------------------------------------------------------------------------
class Accelerator:
    """Profiling the Day 40 run showed the time goes into re-stemming the same words
    (Day 34 / Day 37 _stem called ~40,000 times for 129 answers), re-tokenising the
    same question texts in the repetition guard and rebuilding the Day 37 engine per
    session. These helpers are pure functions of their text argument, so they are
    memoised in place; the self-test checks every output is byte-identical."""

    active = None                     # one set of patches per process

    def __init__(self, mods, size=None):
        self.mods, self.size, self.saved = mods, size or CONFIG["speed"]["cache_size"], []

    def _patch(self, mod, name, fn):
        self.saved.append((mod, name, getattr(mod, name)))
        setattr(mod, name, fn)

    @classmethod
    def shared(cls, mods):
        if cls.active is not None and cls.active.mods is not mods:   # another Upstream loaded new module objects
            cls.active.uninstall()
        return cls.active or cls(mods).install()

    @classmethod
    def uninstall_all(cls):
        if cls.active:
            cls.active.uninstall()

    def install(self):
        if Accelerator.active is not None:
            return Accelerator.active
        Accelerator.active = self
        m34, m37, size = self.mods["day34"], self.mods["day37"], self.size
        self._patch(m34, "_stem", functools.lru_cache(size)(m34._stem))
        cs34 = functools.lru_cache(size)(lambda t, f=m34._content_stems: frozenset(f(t)))
        self._patch(m34, "_content_stems", cs34)
        self._patch(m34, "similarity", functools.lru_cache(size)(m34.similarity))
        self._patch(m37, "_stem", functools.lru_cache(size)(m37._stem))
        w37 = functools.lru_cache(size)(lambda t, f=m37.words: tuple(f(t)))
        self._patch(m37, "words", lambda t: list(w37(t)))
        cs37 = functools.lru_cache(size)(lambda t, f=m37.content_stems: tuple(f(t)))
        self._patch(m37, "content_stems", lambda t: list(cs37(t)))
        return self

    def uninstall(self):
        while self.saved:
            mod, name, fn = self.saved.pop()
            setattr(mod, name, fn)
        if Accelerator.active is self:
            Accelerator.active = None


def make_cached_comm_scorer(m35):
    class CachedCommunicationScorer(m35.CommunicationScorer):
        """Day 35 scores each answer independently (score_response); an answer seen
        before with the same text, question and timing is served from the cache."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.cache = {}

        def score_response(self, r):      # score_candidate only reads the result; _json_safe copies it
            # PRIOR is part of the key: a short answer's score is pulled toward it, so a score cached
            # under one prior (e.g. during the live interview) must not be reused under another
            key = (r.id, r.text, r.question, r.question_type, r.duration_sec, r.stt_confidence, r.transcript_style,
                   m35.PRIOR)
            if key not in self.cache:
                self.cache[key] = super().score_response(r)
            return self.cache[key]
    return CachedCommunicationScorer


# ---------------------------------------------------------------------------
# 3) Stable follow-up engine (Day 34)
# ---------------------------------------------------------------------------
# Paraphrase-robust element cues, added to (never replacing) the Day 34 / Day 37 patterns.
# Day 40 F3 / MT2: 'service got better', 'a sixty-day notice period', 'teammate' were missed,
# so the same content in other words drew an extra follow-up or a lower relevance.
ELEMENT_SYNONYMS_34 = {
    "result": r"\b(?:got better|went (?:up|down|live)|fell|dropped|rose|grew|doubled|halved|cut \w+(?: \w+){0,3} (?:by|from|to)|"
              r"finished|completed|shipped|launched|renewed|zero (?:downtime|defects|failures|incidents)|no downtime|"
              r"on schedule|within \d+ (?:days|weeks|months))\b",
    "timeline": r"\b\d+ (?:day|week|month)s?\b|\bnotice period\b|\bstraight away\b|\b(?:join|start) (?:in|within|after|right after)\b",
    "example": r"\b(?:during (?:a|the|our|my|last)|the clearest (?:case|example)|at one point)\b",
}
ELEMENT_SYNONYMS_37 = {
    "teamwork_culture_fit": {
        "situation": [r"\b(?:teammates?|developers?|engineers?|leads?|clients?|customers?|merchandiser|stakeholders?)\b"],
        "own action": [(r"\bi (?:built|ran|showed|brought|walked|explained|chaired|modelled|modeled|mapped|compared|reviewed|"
                r"proposed|separated|split)\b"),
                       # ownership-neutral (as Day 36): 'we' phrasing is probed by Day 34, not penalised here
                       r"\bwe (?:suggested|proposed|(?:organis(?:ed)?|organiz(?:ed)?)|set up|spoke|talked|listened|asked|took|made|decided|arranged|offered|called|wrote|tested|changed|built|ran|showed|brought|walked|explained)\b"],
        "result": [(r"\b(?:got better|went live|fell|dropped|rose|grew|finished|shipped|launched|renewed|zero|"
                 r"no downtime|succeeded|worked)\b")],
    },
    "self_introduction": {"current status": [r"\b(?:we're|we are|we work)\b"]},
    "strengths_weaknesses": {"evidence for it": [r"\b(?:during (?:a|the|our|my|last)|the clearest (?:case|example))\b"]},
    "career_journey": {"link to the present": [r"\b(?:ready (?:for|now)|why i(?:'m| am) (?:applying|here)|brought me)\b"]},
    "career_goals": {"short-term goal": [r"\b(?:within (?:a|one|1|2|two) years?|in a year|this year|next year|over the next)\b"],
                     "long-term goal": [r"\b(?:in (?:about |around )?(?:3|4|5|10) years|longer[- ]term|later)\b"]},
}


_WE_TO_I = [(r"\bwe're\b", "I'm"), (r"\bwe've\b", "I've"), (r"\bwe'd\b", "I'd"), (r"\bwe'll\b", "I'll"),
            (r"\bwe\b", "I"), (r"\bour\b", "my"), (r"\bus\b", "me"), (r"\bourselves\b", "myself")]


def we_to_i(text):
    for a, b in _WE_TO_I:
        text = re.sub(a, b, text, flags=re.I)
    return text


def make_stable_followup(m34, cleaner, cfg=None):
    cfg = cfg or CONFIG["followup"]
    extended = {k: re.compile(f"(?:{m34._RX[k].pattern})|(?:{p})") for k, p in ELEMENT_SYNONYMS_34.items()}

    class StableAnalyzer(m34.ResponseAnalyzer):
        """Day 34 answer analysis on the CONTENT view (a filler, stutter or ASR tag can no
        longer change the answer's quality, the follow-up or the level), with paraphrase-
        robust element cues in force for the duration of the call."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.level_quality = {}                 # turn id -> quality that moves the level

        def analyze(self, turn, response_text, covered):
            saved = {k: m34._RX[k] for k in extended}
            if CONFIG["scoring"]["element_synonyms"]:
                m34._RX.update(extended)
            try:
                text = cleaner.content(response_text, turn.text).text
                a = super().analyze(turn, text, covered)
                self.level_quality[turn.turn_id] = a.quality
                if cfg["ownership_neutral_level"] and a.we_count and turn.kind == "primary":
                    # 'we' phrasing still draws the ownership probe (the tree reads a.missing), but the
                    # quality that moves the difficulty level is judged as if the candidate said 'I'
                    self.level_quality[turn.turn_id] = max(a.quality, super().analyze(turn, we_to_i(text), covered).quality)
                return a
            finally:
                m34._RX.update(saved)

    class StableAdapter(m34.DifficultyAdapter):
        """Difficulty = EMA of PRIMARY answer quality (probe answers are short by design and
        measured on another scale, so they no longer move the level), with a dead band
        around the promote / demote thresholds so a borderline answer cannot flip a tier."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.level_quality = {}                 # shared with the analyser by the engine

        def update(self, state, quality, turn_id):
            turn = next(t for t in reversed(state.turns) if t.turn_id == turn_id)
            quality = self.level_quality.get(turn_id, quality)
            w = 1.0 if turn.kind == "primary" else cfg["followup_ability_weight"]
            a = self.cfg["ema_alpha"] * w
            state.ability = a * quality + (1 - a) * state.ability
            old, band = state.level, cfg["level_deadband"]
            if old < 3 and state.ability >= self.cfg["promote_at"][str(old)] + band:
                state.level = old + 1
            elif old > 1 and state.ability < self.cfg["demote_below"][str(old)] - band:
                state.level = old - 1
            state.trajectory.append({"turn_id": turn_id, "quality": round(quality, 3),
                                     "ability": round(state.ability, 3), "level": state.level})
            return old, state.level

    class StableFollowUpEngine(m34.FollowUpEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.analyzer = StableAnalyzer(self.cfg["analysis"])
            self.adapter = StableAdapter(self.cfg["difficulty"])
            self.adapter.level_quality = self.analyzer.level_quality     # one map per interview engine

    return StableFollowUpEngine


# ---------------------------------------------------------------------------
# 4) Stable behavioural analyer (Day 36)
# ---------------------------------------------------------------------------
def make_stable_behavioral(m36, cfg=None):
    cfg = cfg or CONFIG["scoring"]
    action_rx = re.compile(r"\b(?:i|we)\s+" + m36._ACTIONS + r"\b")

    class StableHesitation(m36.HesitationDetector):
        """F13: 'definitely', 'I am absolutely confident' raise assertiveness only in a
        sentence that also states an action ('I led', 'we fixed'); bare certainty is talk."""

        def analyze(self, tr, r, thresholds):
            out = super().analyze(tr, r, thresholds)
            if not cfg["certainty_needs_action"]:
                return out
            low = tr.low
            hits = m36.find_phrases(low, m36.CERTAINTY + [m36.ACTION_ANY if self.cfg.ownership_neutral else m36.ACTION_I])
            keep = []
            for h in hits:
                if h["label"] != "certainty":
                    keep.append(h)
                    continue
                s = max(low.rfind(p, 0, h["start"]) for p in ".!?") + 1
                ends = [x for x in (low.find(p, h["end"]) for p in ".!?") if x >= 0]
                if action_rx.search(low[s:min(ends) if ends else len(low)]):
                    keep.append(h)
            out["certainty_markers"] = [h["text"] for h in keep]
            out["certainty_per_100w"] = round(len(keep) * 100.0 / max(len(tr.tokens), 1), 2)
            return out

    class StableBehavioralAnalyzer(m36.BehavioralAnalyzer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.hesitation = StableHesitation(self.cfg)

        def analyze_candidate(self, candidate, responses, label=""):
            out = super().analyze_candidate(candidate, responses, label)
            if cfg["tone_polarity"]:                  # R4: only negative tone is a concern
                flags = out["sentiment"]["tone_flags"]
                out["sentiment"]["tone_flags"] = [f for f in flags if any(k in f for k in NEGATIVE_TONE)]
                out["sentiment"]["tone_positives"] = [f for f in flags if not any(k in f for k in NEGATIVE_TONE)]
            return out

    return StableBehavioralAnalyzer


# ---------------------------------------------------------------------------
# 5) Refined scoring engine (Day 37) + decision policy + anomaly guard
# ---------------------------------------------------------------------------
def make_refined_engine(m37, cfg=None):
    cfg = cfg or CONFIG["scoring"]
    num_words = dict(m37.WORD_NUMBERS, **{w: v for w, v in _UNITS.items()}, **_TENS)
    NUMX = r"(\d+(?:\.\d+)?|" + "|".join(sorted((k for k in num_words if k not in ("half",)), key=len, reverse=True)) + r")"
    ABOUT = r"(?:about\s+|around\s+|nearly\s+|over\s+|almost\s+|roughly\s+|more than\s+)?"

    class RefinedRelevance(m37.RelevanceScorer):
        """R5: numbers, names, action verbs and example markers count as specificity only in
        first-person sentences, so '10, 25 and 50 percent matter in every industry' earns
        nothing. F3: paraphrase-robust element cues are added to the Day 37 patterns.
        R6 (question-aware elements) is available but off by default."""

        def __init__(self):
            super().__init__()
            if cfg.get("element_synonyms", True):
                for cat, els in ELEMENT_SYNONYMS_37.items():
                    for el, pats in els.items():
                        self.elements[cat][el] = self.elements[cat][el] + [re.compile(p, re.I) for p in pats]

        def on_topic_text(self, r, parent=None):
            """R5 (length on on-topic sentences): a sentence counts toward answer length if it
            uses the question's or the category's vocabulary, matches an element / action /
            example cue, or shares a content word with another sentence of the answer. Padding
            ('the weather has been pleasant') and bare assertions no longer lengthen an answer."""
            qt = r.question_type
            vocab = self.lex[qt] | set(m37.content_stems(r.question))
            if parent is not None:
                vocab |= set(m37.content_stems(parent.question))
            sents = [s for s in re.split(r"(?<=[.!?])\s+", r.text) if s.strip()]
            stems = [set(m37.content_stems(s)) for s in sents]
            cues = [p for pats in self.elements[qt].values() for p in pats]
            keep = []
            for i, s in enumerate(sents):
                others = set().union(*(stems[:i] + stems[i + 1:])) if len(sents) > 1 else set()
                if (stems[i] & vocab or stems[i] & others or any(p.search(s) for p in cues)
                        or re.search(m37.ACTION_VERBS, s, re.I) or re.search(m37.EXAMPLE_MARKERS, s, re.I)):
                    keep.append(s)
            return " ".join(keep)

        def score(self, r, subweights, naive=False, parent=None):
            skip = cfg["question_aware"] and r.expected_elements == []
            base = copy.copy(r)
            if skip or not cfg["question_aware"]:
                base.expected_elements = None
            res = super().score(base, subweights, naive, parent)
            if res["score"] is None or not (cfg["own_specificity"] or skip or cfg["on_topic_length"]):
                return res
            subs = {k: v / 100 for k, v in res["subs"].items()}
            if cfg["on_topic_length"] and not naive:
                n_on = len(m37.words(self.on_topic_text(r, parent)))
                lo, hi = m37.LENGTH_RANGE[r.question_type]
                if r.is_followup:
                    lo, hi = round(lo * m37.FOLLOWUP_RANGE[0]), round(hi * m37.FOLLOWUP_RANGE[1])
                subs["length_fit"] = min(subs["length_fit"], (n_on / lo) ** 0.8 if n_on < lo else 1.0)
                res["on_topic_words"] = n_on
            if cfg["own_specificity"]:
                text = " ".join(s for s in re.split(r"(?<=[.!?])\s+", r.text) if FIRST_PERSON.search(s))
                n = max(1, res["words"])
                sig = (len(re.findall(r"\b\d+(?:\.\d+)?%?", text)) + len(re.findall(m37.NUMBER_WORDS, text, re.I))
                       + len(re.findall(m37.ACTION_VERBS, text, re.I)) + len(re.findall(m37.EXAMPLE_MARKERS, text, re.I))
                       + len(re.findall(r"(?<=[a-z,] )[A-Z][a-zA-Z]{2,}", text)))
                subs["specificity"] = 0.5 * m37.sat(sig, 3) + 0.5 * min(1.0, sig / n * 100 / 6)
                res["specific_signals"] = sig
            w = {k: v for k, v in subweights.items() if not (skip and k == "elements")}
            tot = sum(w.values())
            score = 100 * sum(w[k] / tot * subs[k] for k in w)
            if res.get("evasive"):
                score = min(score, m37.EVASION_CAP)
            res.update(score=round(score, 1), subs={k: round(100 * v, 1) for k, v in subs.items()})
            if skip:
                res["elements_found"], res["elements_missing"] = [], []
            return res

    class RefinedConsistency(m37.ConsistencyAnalyzer):
        """R3 + R10: number words to ninety (and digits from the cleaner) and experience stated
        in the present perfect or as 'my N years' ('In my 6 years in marketing', 'I have spent
        11 years in research'). Past-simple segments ('I spent 8 years in planning') are one
        stage of a career, not its total, and are not compared."""
        PATTERNS = {
            "experience_years": [
                (rf"\b{NUMX}\s*(?:\+\s*)?(?:years?|yrs?)(?:\s+of)?\s+(?:\w+\s+){{0,2}}experience\b", "num"),
                (rf"\b(?:working|worked|been working)\s+(?:\w+\s+){{0,3}}for\s+{ABOUT}{NUMX}\s+years?\b", "num"),
                (rf"\b(?:in|with|after|over)\s+my\s+{ABOUT}{NUMX}\s+years?\b", "num"),
                (rf"\bi(?:'ve|\s+have)\s+(?:spent\s+|worked\s+)?{ABOUT}{NUMX}\s+years?\s+(?:in|as|of)\b", "num"),
                (rf"\bi(?:'ve|\s+have)\s+been\s+(?:\w+\s+){{1,4}}for\s+{ABOUT}{NUMX}\s+years?\b", "num"),
            ],
            "notice_period_days": [
                (rf"\bnotice period\s+(?:is|of|would be|will be)\s+{ABOUT}{NUMX}\s+(day|week|month)s?\b", "dur"),
                (rf"\b{NUMX}[-\s]+(day|week|month)s?\s+notice\b", "dur"),
                (rf"\b(?:can|could|will be able to)\s+(?:join|start)\s+(?:in|within|after)\s+{NUMX}\s+(day|week|month)s?\b", "dur"),
                (r"\b(?:can|could)\s+(?:join|start)\s+(immediately|straight away|right away)\b", "zero"),
            ],
            "willing_to_relocate": m37.ConsistencyAnalyzer.PATTERNS["willing_to_relocate"],
            "graduation_year": m37.ConsistencyAnalyzer.PATTERNS["graduation_year"]
            + [(r"\b(?:graduated|class of)\s+(?:\w+\s+){0,4}?((?:19|20)\d\d)\b", "num")],
        }

        def extract(self, responses):
            claims = []
            for r in responses:
                for slot, pats in self.patterns.items():
                    for pat, kind in pats:
                        m = pat.search(r.text)
                        if not m:
                            continue
                        if kind == "zero":
                            val = 0.0
                        elif kind in ("yes", "no"):
                            val = kind == "yes"
                        else:
                            tok = m.group(1).lower()
                            val = float(num_words[tok]) if tok in num_words else float(tok)
                            if kind == "dur":
                                val *= m37.UNIT_DAYS[m.group(2).lower()]
                        claims.append({"slot": slot, "value": val, "response": r.id, "evidence": m37._snippet(r.text, m)})
                        break
            return claims

    class RefinedScoringEngine(m37.HRScoringEngine):
        """Day 37 engine with the refined scorers, then (R1) the content gate:
            hr_score = min(weighted score, relevance + gate)
        so fluent, confident delivery can lift a candidate at most one band above their
        content. The decision is re-derived by DecisionPolicy; AnomalyGuard validates."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.relevance = RefinedRelevance()
            if cfg["extended_facts"]:
                self.consistency = RefinedConsistency()

        def score_candidate(self, cand):
            rep = super().score_candidate(cand)
            if rep.get("hr_score") is None:
                return rep
            gate = cfg["content_gate"]
            rel = next(b["score"] for b in rep["breakdown"] if b["parameter"] == "relevance")
            rep["content_gate"] = {"gate_points": gate, "relevance": rel, "applied": False,
                                   "uncapped_score": rep["hr_score"]}
            if gate is not None and rel is not None and rep["hr_score"] > rel + gate:
                old, new = rep["hr_score"], round(rel + gate, 1)
                prof = self.registry.get(rep["weight_profile"]["name"])
                lo, hi = rep["score_range_90"]
                rep["hr_score"], rep["band"] = new, prof.band(new)
                rep["score_range_90"] = [round(max(0.0, lo - (old - new)), 1), round(max(0.0, hi - (old - new)), 1)]
                rep["content_gate"]["applied"] = True
                rep["flags"].append(f"Content gate: delivery lifted the score {old - new:.1f} points more than one "
                                    f"band above relevance {rel:.1f}; capped at {new}")
                # the Day 37 decision was taken on the uncapped score: take it again on the capped one
                base = DecisionPolicy.base(rep, prof.decision)
                rec = rep["recommendation"]
                rec["decision"] = base["decision"]
                rec["reasons"] = base["reasons"] + [f"content gate: capped at relevance {rel:.1f} + {gate:g} (was {old})"]
                # Day 37 rule: any flag, a threshold inside the margin or no Advance -> a person reviews
                rec["human_review_required"] = bool(rep["flags"]) or base["borderline"] or base["decision"] != "Advance"
            return rep

    return RefinedScoringEngine


class DecisionPolicy:
    """R7 - one rule for Day 37 and Day 39.

    Day 37 (score only):  Advance       score >= advance_at, no parameter below the floor,
                                        evidence reliability >= minimum
                          Human review  review_at <= score (or blocked from Advance)
                          Hold          score < review_at
    Day 39 (overlay):     Hold stays Hold (a low score is not rescued by thin evidence);
                          thin evidence -> Extend interview; a critical risk, a high risk or
                          a concern that needs a conversation first (role fit, availability,
                          fact conflict) turns Advance into Human review, with the reason.
    Borderline: the 90% interval contains the advance or review line; shown with the
    decision so a flip under a paraphrase is an explicit, expected borderline case."""

    def __init__(self, cfg=None):
        self.cfg = cfg or CONFIG["decision"]

    @staticmethod
    def base(d37, prof_decision):
        s = d37["hr_score"]
        if s is None:
            return {"decision": "Human review", "borderline": False, "reasons": ["no scoreable answers"]}
        d = prof_decision
        lo, hi = d37["score_range_90"]
        floor = d.get("parameter_floor", 0)
        below = [b["label"] for b in d37["breakdown"] if b["score"] is not None and b["score"] < floor]
        thin = d37["evidence"]["evidence_reliability"] < d["min_reliability"]
        if s >= d["advance_at"] and not below and not thin:
            dec = "Advance"
        elif s >= d["review_at"]:
            dec = "Human review"
        else:
            dec = "Hold - human decision"
        lines = [t for t in (d["advance_at"], d["review_at"]) if lo < t <= hi]
        reasons = [f"HR score {s} ({d37['band']}), 90% range {lo}-{hi}; advance at {d['advance_at']}, "
                   f"review at {d['review_at']}"]
        if below:
            reasons.append(f"{', '.join(below)} below the floor of {floor}: not auto-advanced")
        if thin and s >= d["advance_at"]:
            reasons.append(f"evidence reliability {d37['evidence']['evidence_reliability']:.2f} "
                           f"< {d['min_reliability']:.2f}: not auto-advanced")
        if lines:
            reasons.append(f"borderline: the {lines[0]} line lies inside the 90% range")
        return {"decision": dec, "borderline": bool(lines), "reasons": reasons, "thin_evidence": thin}

    def final(self, base, d37, risks, prof_decision):
        dec, reasons = base["decision"], list(base["reasons"])
        crit = [r for r in risks if r["severity"] == "critical"]
        high = [r for r in risks if r["severity"] == "high"]
        blocking = [r for r in risks if r["category"] in self.cfg["blocking_risks"]]
        if dec == "Hold - human decision":
            pass
        elif base.get("thin_evidence"):
            dec = "Extend interview"
            reasons.append("evidence reliability below the minimum: run a longer interview before deciding")
        elif dec == "Advance" and (crit or high or blocking):
            dec = "Human review"
            for r in (crit + high + blocking)[:3]:
                reasons.append(f"needs a conversation first ({r['category']}): {r['statement']}")
        return {"decision": dec, "borderline": base["borderline"], "reasons": reasons}


class AnomalyGuard:
    """Validates a scored interview and repairs what is mechanical. Each check is a
    scoring anomaly found on Day 40 or a structural invariant of the report."""
    CHECKS = {
        "A1": "HR score missing, not a number or outside 0-100",
        "A2": "band does not match the score",
        "A3": "90% range does not contain the score",
        "A4": "delivery lifts the score more than one band above content (F2)",
        "A5": "Day 37 decision and Day 39 recommendation disagree without an overlay reason (F9)",
        "A6": "positive tone flag reported as a conduct risk (F8)",
        "A7": "stated notice period above the limit not surfaced as an availability risk (F5)",
        "A8": "seniority far above the role band not surfaced (F4)",
        "A9": "a recommendation reason contradicts its own numbers",
    }
    OVERLAY_MARKERS = ("needs a conversation first", "run a longer interview", "critical risk")
    RELIABILITY_REASON = re.compile(r"evidence reliability ([\d.]+) is below ([\d.]+)")

    def __init__(self, bands=((80, "Strong"), (65, "Good"), (50, "Borderline"), (0, "Weak"))):
        self.bands = bands

    def band(self, s):
        return next(lab for cut, lab in self.bands if s >= cut)

    def scan(self, run, gate=None, seniority=None):
        """-> list of (check id, detail) found in one pipeline run (no repair)."""
        d36, d37, d39 = run["d36"], run["d37"], run["d39"]
        out = []
        s = d37.get("hr_score")
        if not isinstance(s, (int, float)) or s != s or not 0 <= s <= 100:
            return [("A1", f"hr_score={s!r}")]
        if d37["band"] != self.band(s):
            out.append(("A2", f"{s} labelled {d37['band']}"))
        lo, hi = d37["score_range_90"]
        if not lo - 0.05 <= s <= hi + 0.05:
            out.append(("A3", f"{s} outside {lo}-{hi}"))
        rel = next((b["score"] for b in d37.get("breakdown", []) if b["parameter"] == "relevance"), None)
        g = gate if gate is not None else CONFIG["scoring"]["content_gate"]
        if g is None:                               # gate switched off: the check still means 'one band' (15)
            g = 15.0
        if rel is not None and s > rel + g + 0.05:
            out.append(("A4", f"score {s} vs relevance {rel}"))
        lv = run["_levels"]
        a, b = d37["recommendation"]["decision"], d39["overall"]["recommendation"]
        overlay = any(m in r for r in d39["overall"]["reasons"] for m in self.OVERLAY_MARKERS)
        if lv[a] != lv[b] and not overlay:
            out.append(("A5", f"Day 37 {a} vs Day 39 {b}: {'; '.join(d39['overall']['reasons'])[:90]}"))
        for r in d39["overall"]["reasons"]:
            m = self.RELIABILITY_REASON.search(r)
            if m and float(m.group(1)) >= float(m.group(2)):
                out.append(("A9", r[:90]))
        tone_all = (d36["sentiment"].get("tone_flags", []) + d36["sentiment"].get("tone_positives", []))
        neg = [f for f in tone_all if any(k in f for k in NEGATIVE_TONE)]
        if not neg and any(r["category"] == "conduct" and "negatively" in r["statement"] for r in d39["risk_flags"]):
            out.append(("A6", "; ".join(tone_all)))
        notice = run["_facts"].get("notice_period_days")
        if notice is not None and notice > CONFIG["scoring"]["availability_notice_days"] \
                and not any(r["category"] == "availability" for r in d39["risk_flags"]):
            out.append(("A7", f"notice {notice:g} days"))
        if seniority and not any(r["category"] == "role_fit" for r in d39["risk_flags"]):
            out.append(("A8", seniority))
        return out


# ---------------------------------------------------------------------------
# 6) The stable pipeline
# ---------------------------------------------------------------------------
def seniority_gap(persona, cfg=None):
    """R2: resume years >= max(2 x role band max, band max + 5). Routing only, never a penalty."""
    cfg = cfg or CONFIG["scoring"]["seniority"]
    band = persona["role"].get("band")
    yrs = (persona.get("profile") or {}).get("experience_years")
    if not band or yrs is None:
        return None
    if yrs >= max(cfg["multiple"] * band[1], band[1] + cfg["margin_years"]):
        return f"Experience {yrs} years vs role band {band[0]}-{band[1]} years"
    return None


def session_facts(d37):
    out = {}
    for c in d37.get("consistency_detail", {}).get("claims", []):
        if c["slot"] == "notice_period_days":
            out["notice_period_days"] = max(out.get("notice_period_days", 0), c["value"])
    return out


class PipelineMixin:
    """Shared run() bookkeeping for the as-built and the stable pipeline."""

    # Subclasses assign this at class definition time; give the base class a default
    # so static analyzers understand the attribute exists on instances.
    upstream_mods = None

    def finish(self, run):
        upstream_mods = self.upstream_mods
        if upstream_mods is None:
            raise RuntimeError("Pipeline upstream modules are not configured")
        run["_levels"] = upstream_mods.d40.DECISION_LEVEL
        run["_facts"] = session_facts(run["d37"])
        return run


def make_pipelines(up):
    d40, mods = up.d40, up.mod
    m34, m35, m36, m37, m39 = (mods[k] for k in ("day34", "day35", "day36", "day37", "day39"))

    class AsBuilt(PipelineMixin, d40.InterviewSimulator):
        """The Day 34-39 system exactly as Day 40 tested it."""
        upstream_mods = up

        def __init__(self, sut):
            d40.InterviewSimulator.__init__(self, sut)

        def run(self, persona, style="verbatim"):
            return self.finish(super().run(persona, style))

        def rescore(self, run):
            return self.finish(super().rescore(run))

    class StableHRInterviewAI(PipelineMixin, d40.InterviewSimulator):
        """Deliverable 1. Same stages as Day 40 (conversation -> Day 35/36 -> Day 37 -> Day 39),
        each wrapped by its stabilising layer. Options switch single fixes off for the ablation."""
        upstream_mods = up

        def __init__(self, sut, options=None, accelerate=True):
            d40.InterviewSimulator.__init__(self, sut)
            o = {"cleanup": True, "stable_followup": True, "stable_behavior": True, "refined_engine": True,
                 "policy": True, "seniority": True, "delivery_note": True, "incremental": accelerate}
            o.update(options or {})
            self.o = o
            self.cleaner = TranscriptCleaner()
            self.policy = DecisionPolicy()
            self.accel = Accelerator.shared(mods) if accelerate and CONFIG["speed"]["memoize"] else None
            fu_cls = make_stable_followup(m34, self.cleaner) if o["stable_followup"] else m34.FollowUpEngine
            if o["stable_followup"] and not o["cleanup"]:        # stability without the content view
                ident = type("NoClean", (), {"content": staticmethod(lambda t, q=None: CleanText(t, {}, 0))})()
                fu_cls = make_stable_followup(m34, ident)
            self.fu_cls = fu_cls
            self.comm = make_cached_comm_scorer(m35)() if accelerate else m35.CommunicationScorer()
            self.beh = make_stable_behavioral(m36)() if o["stable_behavior"] else m36.BehavioralAnalyzer()
            self.engine = make_refined_engine(m37)() if o["refined_engine"] else m37.HRScoringEngine()
            self.pre36 = {}

        def prescore(self, cid, qid, text, question, category, words):
            """Incremental scoring: the per-answer parts of Day 35 (the whole answer score, cached)
            and Day 36 (transcript parsing and word-timing validation) run as each answer arrives,
            so only the candidate-level aggregation is left when the interview ends."""
            dur = round(words[-1]["end"] - words[0]["start"], 2) if len(words) > 1 else None
            with self.evidence_prior():       # the same prior as the end-of-interview scoring
                self.comm.score_response(m35.Response(id=qid, text=text, question=question, question_type=category,
                                                      duration_sec=dur, stt_confidence=d40.STT_CONFIDENCE,
                                                      transcript_style="verbatim"))
            self.pre36[(cid, qid, text)] = m36.Response(
                id=qid, text=text, question=question, question_type=category, words=words,
                latency_sec=round(words[0]["start"], 2) if words else None, duration_sec=dur, transcript_style="verbatim")

        # -- conversation (Day 34) ------------------------------------------------
        def converse(self, persona):
            self.pre36.clear()
            fw = m34.AdaptiveQuestioningFramework(engine=self.fu_cls())
            role = persona["role"]
            state = fw.new_state(persona["session"], persona["session"], role["level"],
                                 "technical" if role["type"] == "technical" else "non_technical")
            audio = {}
            cl = self.cleaner

            def responder(turn):
                key, raw = d40.resolve_answer(persona, turn)
                spoken = cl.delivery(raw).text if self.o["cleanup"] else raw
                dl = persona["delivery"]
                rng = d40.random.Random(d40.crc_seed(persona["session"], turn.question_id, "delivery"))
                wpm, lat = dl["wpm"] * rng.uniform(0.95, 1.05), dl["latency"] * rng.uniform(0.85, 1.15)
                text, words, _ = m36.synthesize_timings(spoken, wpm, lat, d40.crc_seed(persona["session"], turn.question_id),
                                                        dl.get("pause_scale", 1.0))
                content = cl.content(text, turn.text) if self.o["cleanup"] else CleanText(text, {}, 0)
                audio[turn.question_id] = {"key": key, "words": words, "clean": content.text, "ops": dict(content.ops)}
                if self.o["incremental"]:        # score this answer while the next question is asked
                    self.prescore(persona["session"], turn.question_id, text, turn.text, turn.category, words)
                return text

            fw.run(state, responder)
            turns, primary_of = [], {}
            for t in state.turns:
                if t.kind == "primary":
                    primary_of[t.thread_id] = t.question_id
                a = audio[t.question_id]
                w = a["words"]
                turns.append({"id": t.question_id, "kind": t.kind, "category": t.category, "phase": t.phase,
                              "level": t.level, "template": t.template_id, "question": t.text,
                              "answer": t.response_text, "answer_clean": a["clean"], "cleanup_ops": a["ops"],
                              "answer_key": a["key"], "words": w,
                              "latency_sec": round(w[0]["start"], 2) if w else None,
                              "duration_sec": round(w[-1]["end"] - w[0]["start"], 2) if len(w) > 1 else None,
                              "parent_id": None if t.kind == "primary" else primary_of[t.thread_id],
                              "d34_quality": (t.assessment or {}).get("quality"),
                              "d34_reason": (t.decision or {}).get("reason"),
                              "d34_next": (t.decision or {}).get("action")})
            summary = {"turns": len(state.turns), "follow_ups": state.follow_up_total, "final_level": state.level,
                       "ability": round(state.ability, 3),
                       "follow_up_types": {k: sum(1 for t in state.turns if t.kind == k)
                                           for k in ("clarification", "deepening", "example", "scenario")}}
            return turns, summary

        # -- delivery (Day 35 / 36) ------------------------------------------------
        def upstream(self, persona, turns, style="verbatim"):
            cid = persona["session"]
            r35 = [m35.Response(id=t["id"], text=t["answer"], question=t["question"], question_type=t["category"],
                                duration_sec=t["duration_sec"], stt_confidence=d40.STT_CONFIDENCE, transcript_style=style)
                   for t in turns]
            with self.evidence_prior():
                d35 = m35._json_safe(self.comm.score_candidate(cid, r35))
                r36 = [self.pre36.pop((cid, t["id"], t["answer"]), None) if style == "verbatim" else None
                       for t in turns]
                r36 = [r or m36.Response(id=t["id"], text=t["answer"], question=t["question"], question_type=t["category"],
                                         words=t["words"], latency_sec=t["latency_sec"], duration_sec=t["duration_sec"],
                                         transcript_style=style) for r, t in zip(r36, turns)]
                d36 = json.loads(json.dumps(self.beh.analyze_candidate(cid, r36)))
            return d35, d36

        @contextlib.contextmanager
        def evidence_prior(self):
            """CONFIG['scoring']['evidence_prior'] (R9 trade-off) in force for Day 35 and Day 36,
            restored afterwards; None keeps each module's own prior (65 / 60)."""
            saved = (m35.PRIOR, m36.PRIOR)
            if CONFIG["scoring"]["evidence_prior"] is not None:
                m35.PRIOR = m36.PRIOR = CONFIG["scoring"]["evidence_prior"]
            try:
                yield
            finally:
                m35.PRIOR, m36.PRIOR = saved

        # -- content (Day 37) ---------------------------------------------------------
        def content_text(self, turn):
            """The content view of an answer; turns recorded by another pipeline (for example the
            as-built one) carry no 'answer_clean', so it is cleaned here."""
            if not self.o["cleanup"]:
                return turn["answer"]
            clean = turn.get("answer_clean")
            return clean if clean is not None else self.cleaner.content(turn["answer"], turn["question"]).text

        def hr_candidate(self, persona, turns, d35, d36):
            c35 = {r["id"]: r for r in d35["responses"]}
            c36 = {r["id"]: r for r in d36["responses"]}
            raw = [{"candidate": persona["session"], "label": persona.get("variant", ""),
                    "role": {k: persona["role"][k] for k in ("title", "level", "type")},
                    "profile": dict(persona.get("profile") or {}),
                    "responses": [{"id": t["id"], "question": t["question"], "question_type": t["category"],
                                   "text": self.content_text(t),
                                   "is_followup": t["kind"] != "primary", "parent_id": t["parent_id"],
                                   "communication_score": c35[t["id"]]["overall"],
                                   "communication_reliability": c35[t["id"]].get("reliability", 1.0),
                                   "confidence_score": c36[t["id"]]["confidence"],
                                   "confidence_reliability": c36[t["id"]].get("reliability", 1.0)} for t in turns]}]
            cand = m37.parse_candidates(raw)[0]
            if CONFIG["scoring"]["question_aware"]:
                for r, t in zip(cand.responses, turns):
                    r.expected_elements = d40.expected_elements_for(t)
            return cand

        def hr_score(self, persona, turns, d35, d36):
            d37 = json.loads(json.dumps(self.engine.score_candidate(self.hr_candidate(persona, turns, d35, d36))))
            if self.o["policy"] and d37.get("hr_score") is not None:
                prof = self.engine.registry.get(d37["weight_profile"]["name"])
                base = self.policy.base(d37, prof.decision)
                d37["recommendation"].update(decision=base["decision"], borderline=base["borderline"],
                                             reasons=base["reasons"], policy="Day 42 DecisionPolicy")
            return d37

        # -- summary (Day 39) -----------------------------------------------------------
        def summarize(self, persona, d35, d36, d37):
            d39 = super().summarize(persona, d35, d36, d37)
            if self.o["seniority"]:
                gap = seniority_gap(persona)
                if gap:
                    d39["risk_flags"].append({"id": f"R{len(d39['risk_flags']) + 1}", "category": "role_fit",
                                              "severity": "medium", "statement": gap, "evidence": [],
                                              "sources": ["D42"],
                                              "action": "Discuss role scope, pay and growth expectations; never a score penalty"})
            notice = session_facts(d37).get("notice_period_days")
            if notice is not None and notice > CONFIG["scoring"]["availability_notice_days"] \
                    and not any(r["category"] == "availability" for r in d39["risk_flags"]):
                d39["risk_flags"].append({"id": f"R{len(d39['risk_flags']) + 1}", "category": "availability",
                                          "severity": "low", "statement": f"Stated notice period of {notice:g} days",
                                          "evidence": [], "sources": ["D37"], "action": "Confirm the joining date."})
            if self.o["delivery_note"] and d37.get("breakdown"):
                dn = CONFIG["scoring"]["delivery_note"]
                rel = next((b["score"] for b in d37["breakdown"] if b["parameter"] == "relevance"), None)
                hes = d40.session_hesitation(d36)
                notes = d39["hr_performance"]["interviewer_notes"]
                if hes >= dn["hesitation_per_100w"] and rel is not None and rel >= dn["relevance_min"] \
                        and not any("stronger than delivery" in n for n in notes):
                    notes.append(f"Content is stronger than delivery: {hes:.1f} hesitation markers per 100 words "
                                 f"with on-topic answers (relevance {rel:.0f}); nerves may hide ability - use a "
                                 f"relaxed follow-up round.")
            if self.o["policy"] and d37.get("hr_score") is not None:
                prof = self.engine.registry.get(d37["weight_profile"]["name"])
                base = self.policy.base(d37, prof.decision)
                fin = self.policy.final(base, d37, d39["risk_flags"], prof.decision)
                d39["overall"].update(recommendation=fin["decision"], reasons=fin["reasons"],
                                      borderline=fin["borderline"], policy="Day 42 DecisionPolicy")
            return d39

        def run(self, persona, style="verbatim"):
            return self.finish(super().run(persona, style))

        def rescore(self, run):
            return self.finish(super().rescore(run))

    return AsBuilt, StableHRInterviewAI


# ---------------------------------------------------------------------------
# 7) Holdout set: 5 new candidates, rated before any Day 42 score was computed
# ---------------------------------------------------------------------------
# Same format as the Day 40 personas ('<2.4>' = a 2.4 s pause). H02 is a raw ASR
# transcript (speaker label, [noise] / [inaudible] tags) to exercise the cleaner end to end.
SI, CJ, SW, TC, CG, AC = ("self_introduction", "career_journey", "strengths_weaknesses",
                          "teamwork_culture_fit", "career_goals", "availability_commitment")
HOLDOUT_PERSONAS = [
    {
        "session": "H01", "type": "confident", "variant": "Confident closer, no evidence, shifting facts",
        "role": {"title": "Sales Executive", "level": "experienced", "type": "customer_facing", "band": [2, 5]},
        "profile": {"experience_years": 4, "notice_period_days": 30, "willing_to_relocate": True, "graduation_year": 2021},
        "delivery": {"wpm": 160, "latency": 0.7, "pause_scale": 0.85},
        "primary": {
            SI: "Hi, I'm a sales professional and honestly I'm a born closer. I've spent seven years in sales, selling everything from software to services, and I always hit my numbers. I'm passionate, I'm driven, and customers trust me instantly. I definitely believe I'm exactly the kind of person your team needs right now.",
            CJ: "I have four years of experience in total, across three companies. I moved every time because I outgrew the role and wanted bigger targets. At every company I was one of the top performers and management always recognised that. Now I want a company that can keep up with my ambition, and that's why I'm here.",
            CJ + ":3": "Honestly I wouldn't change any decision. Every move made me stronger and more successful, and I always chose the bigger target.",
            SW: "My strength is that I can sell anything to anyone. I'm a people person and I build relationships very quickly. My weakness, if I'm honest, is that I care too much about winning, so sometimes I push myself too hard.",
            SW + ":3": "I can't really think of a weakness that cost me anything. If anything, I work too hard and I expect the same from everyone.",
            TC: "I love teamwork. In my last team everybody came to me for advice because I always know how to close a deal. When the team was behind target I motivated everyone and we finished the quarter really strong. I think a good team just needs a strong leader.",
            TC + ":3": "I don't really have disagreements, because once people hear my reasoning they usually agree with me. The results always prove me right.",
            CG: "In three years I want to be a sales director. I'm very ambitious and I always get what I aim for. I'll get there by overachieving every target.",
            CG + ":3": "This role is the right step because it is a bigger platform for me. In a year I'll know it worked when I'm the top performer here.",
            AC: "I can join in thirty days. I'm open to relocating, whatever the job needs.",
        },
        "follow_up": {
            "example": "For example, last year I closed a huge deal that nobody else could close, and my manager was really impressed.",
            "clarification": "What I mean is I just have a natural talent for sales. I read people well and I close.",
            CJ + ":clarification": "It was two software companies and a services firm. Same story everywhere, I performed.",
            "deepening": "I chose that because it was the biggest opportunity, and I always go for the biggest opportunity.",
            "scenario": "I would take control of the situation, motivate the team and make sure we win. Pressure brings out the best in me.",
        },
        "default": "I would handle it confidently, like I always do.",
    },
    {
        "session": "H02", "type": "hesitant", "variant": "Hesitant, strong content, noisy ASR transcript",
        "role": {"title": "QA Engineer", "level": "experienced", "type": "technical", "band": [2, 5]},
        "profile": {"experience_years": 3, "notice_period_days": 45, "willing_to_relocate": True, "graduation_year": 2022},
        "delivery": {"wpm": 110, "latency": 3.2, "pause_scale": 1.45},
        "primary": {
            SI: "Candidate: Um, hi. So I'm a, a QA engineer with, uh, three years of experience. <2.5> Right now I, I work at a fintech company where I own the test automation for our, um, payments app, mostly in Python with pytest and Selenium. [noise] Last year I, I built a regression suite that, uh, cut our release testing from two days to about, um, four hours. <2.7> I'm applying because your team ships every day and I, I want to work on, on faster release pipelines.",
            CJ: "Um, I started in 2022 as a, a manual tester. <2.4> After about, uh, eight months I, I asked my lead if I could automate the smoke tests, because we were repeating them, um, every release. [inaudible] She agreed, and, uh, that became my main job. <2.9> In 2024 I was promoted to QA engineer and, um, now I, I review the automation code for two other testers. That's, uh, why I want a role that's fully about automation.",
            CJ + ":3": "Um, I would have, uh, learned programming properly earlier. <2.6> In my first months I, I copied test scripts without understanding them, and one broke the build for, um, a whole day. <2.8> Since then I, I did a Python course and I, uh, write every script myself, with a code review.",
            SW: "Um, my strength is, uh, finding edge cases. <2.4> For example, I, I found that our app charged twice when the network dropped during payment, um, which the developers had missed, and we fixed it before release. <2.8> My weakness is, uh, speaking up in big meetings. I, I get nervous, so now I, um, write my points down first and I, I share one test report every sprint review.",
            SW + ":3": "Um, not speaking up has, uh, cost me. <2.7> I, I saw a risky change in a release meeting but I, I didn't say anything, and, um, it caused a bug in production for about two hours. <2.9> Since then I, I raise risks in writing before the meeting, and, uh, my lead reads them out if I'm, I'm nervous.",
            TC: "Um, last quarter a developer and I, uh, disagreed about whether a flaky test was a real bug. <2.6> He wanted to, um, delete the test. I, I asked for one day, ran it two hundred times, and, uh, found a race condition in the payment service. <3.0> We fixed it together, and, um, the flaky failures went to zero. I learned to, to bring data instead of, uh, arguing.",
            TC + ":3": "Um, a senior developer and I, uh, strongly disagreed about a flaky test. <2.7> He said it was, um, a test problem and wanted to delete it. I, I didn't argue in the channel, I, uh, asked for one day, ran it two hundred times, and found a race condition in the payment service. <3.0> We fixed it together and the flaky failures, um, dropped to zero. I learned that, that data settles arguments.",
            CG: "Um, in the next two years I, I want to become a senior automation engineer who, uh, owns the test strategy for a product. <2.5> I'm learning, um, performance testing with k6 right now, and I, I plan to finish an ISTQB advanced certificate, uh, next year. This role fits because, um, your team does continuous delivery.",
            CG + ":3": "Um, it's the right step because, uh, automation would be my whole job here, not a side task. <2.6> In a year I'll know it worked if, um, I own the regression pipeline and our release testing takes, uh, under one hour.",
            AC: "Um, my notice period is, uh, forty-five days. <2.2> I, I can relocate, and I'm, um, looking to stay long term.",
        },
        "follow_up": {
            SI: "Um, I mean, uh, specifically I automate the payment and refund flows, about, um, three hundred test cases.",
            CJ: "Um, I chose automation because, uh, repeating the same manual tests every release was, was slow and error-prone.",
            "clarification": "Um, what I mean is I, I personally wrote the suite and, uh, set up the nightly run.",
            SW: "Um, yes, the double charge bug. <2.4> I, I reproduced it by switching off wifi during payment, and, uh, wrote a test so it never comes back.",
            TC: "Um, I chose to run it two hundred times because, uh, one run proves nothing with a flaky test.",
            CG: "Um, the first step is, uh, the k6 course, which I'm, I'm halfway through.",
            "scenario": "Um, I, I would first, uh, ask which release is at risk, <2.4> then test the riskiest change first and, um, tell the team early what I can't cover.",
            "deepening": "Um, the trade-off was, uh, one day of delay against, um, shipping a race condition to production. I, I thought the delay was worth it.",
            "example": "Um, for example, I, I found that refunds failed for amounts with, uh, three decimal places, and we fixed it before release.",
        },
        "default": "Um, I would, uh, first understand the risk, <2.3> then test the most important part and, um, tell my lead early.",
    },
    {
        "session": "H03", "type": "inexperienced", "variant": "Fresher, moderate evidence",
        "role": {"title": "Graduate Trainee - Finance", "level": "fresher", "type": "non_technical", "band": [0, 2]},
        "profile": {"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True, "graduation_year": 2026},
        "delivery": {"wpm": 130, "latency": 1.8, "pause_scale": 1.1},
        "primary": {
            SI: "I recently finished my B.Com, and I'm interested in finance. During college I was the treasurer of our commerce society, so I handled the budget for our events. I know Excel well and I'm learning Tally. I applied for this trainee role because I want to start my career in corporate finance.",
            CJ: "I chose commerce after school because I liked accounts. In college I joined the commerce society, and in my final year I became treasurer. I also did a one-month internship at a small accounting firm where I helped with bank reconciliations. That's why I want to move into finance now.",
            SW: "My strength is that I'm careful with numbers. As treasurer I kept all the receipts in a spreadsheet and the society's accounts matched at the audit. My weakness is that I'm not very confident in presentations yet. I'm trying to practise more.",
            TC: "In our society we organised a fest with a team of eight. There were some disagreements about the budget, so we discussed it and reduced some costs. The fest went well in the end.",
            CG: "I want to learn corporate finance first and maybe become a financial analyst in a few years. I'm also thinking about doing the CMA course, but I haven't decided yet.",
            AC: "I can join immediately. I'm willing to relocate.",
        },
        "follow_up": {
            SI: "I mean I handled a budget of about eighty thousand rupees for the society's events.",
            CJ: "I chose the internship because I wanted to see real accounting work, not just theory.",
            "clarification": "I mean I personally kept the spreadsheet and I checked every receipt.",
            SW: "At the fest we had an audit by the college, and all our accounts matched, so no money was missing.",
            TC: "I suggested we cut the decoration budget, and the others agreed after some discussion.",
            CG: "The first step is getting good at Excel and learning Tally properly.",
            "example": "For example, when one sponsor paid late, I followed up with them by email and we got the money before the fest.",
            "scenario": "I would ask my manager what is most urgent and finish that first, and then ask for help if I'm stuck.",
            "deepening": "I chose that because it was the simplest option and everyone could agree on it.",
        },
        "default": "I think I would first ask my manager and then try my best to finish it.",
    },
    {
        "session": "H04", "type": "overqualified", "variant": "Overqualified director, three-month notice",
        "role": {"title": "Team Lead - Customer Support", "level": "experienced", "type": "customer_facing", "band": [4, 8]},
        "profile": {"experience_years": 18, "notice_period_days": 90, "willing_to_relocate": True, "graduation_year": 2007},
        "delivery": {"wpm": 145, "latency": 1.1, "pause_scale": 1.0},
        "primary": {
            SI: "I have eighteen years of experience in customer service, and for the last six years I was director of customer experience at a telecom company, responsible for five contact centres and around nine hundred agents. I introduced a quality programme that raised our customer satisfaction score from 71 to 86 percent in two years. I'm applying for a team lead role because I want to go back to coaching a team directly, which is the part of the work I enjoy most.",
            CJ: "I began as a support agent in 2007 and became a team lead after three years, because I was the person new agents came to for help. In 2014 I moved into operations management, and in 2019 I was promoted to director. Last year our support was outsourced after a merger and my role became mostly vendor management, so I decided to step back into a hands-on leadership role where I work with agents every day.",
            CJ + ":3": "I would have stayed a team lead a few years longer. I moved up quickly because promotions felt like the right thing, but I lost the daily coaching that I loved. What drove the choice was mostly the title. Now I know that coaching people is where I add the most.",
            SW: "My strength is coaching. For example, when our first-call resolution was stuck at 60 percent, I introduced weekly call reviews where each lead coached two agents, and within six months it reached 74 percent. My development area is patience with slower decisions. I'm used to deciding quickly, so I now ask the team for options before I propose my own.",
            SW + ":3": "Deciding too fast has cost me. I once changed the escalation process across all centres in one week, the agents were confused, and complaints rose for a month. Since then I pilot every change with one team and explain the reason first, and the next two changes went smoothly.",
            TC: "When we merged two contact centres, the team leads disagreed strongly about which quality checklist to keep. I asked each group to score twenty real calls with both checklists, we compared the results together, and we merged them into one shorter checklist. Agent scores became more consistent, and the leads owned the new checklist because they built it. I learned that people support what they help create.",
            TC + ":3": "A team lead and I strongly disagreed about removing call-time targets. I thought they pushed agents to rush customers; he thought productivity would drop. We agreed to test it with two teams for a month. Satisfaction went up by six points and productivity stayed the same, so we rolled it out together. I learned to test disagreements instead of arguing them.",
            CG: "Honestly, I'm not chasing another title. For the next few years I want to build a strong team, coach new leads and improve how the team handles difficult customers. If the company later needs me in a bigger role, I'm open to it, but that's not why I'm applying.",
            CG + ":3": "This role is the right step because it puts me back where I'm most useful, coaching agents every day. In a year I'll know it worked if my team's satisfaction score is the best in the centre and two of my agents are ready to become team leads.",
            AC: "My notice period is three months, because it's a senior role, but I'll try to shorten it. I'm willing to relocate, and I'm looking for a long-term position.",
        },
        "follow_up": {
            TC + ":deepening": "The test with two teams was slower than just deciding, but it meant nobody had to trust my opinion. The data decided, which made the rollout easy.",
            SW + ":example": "The clearest example was the escalation change. Complaints rose by about fifteen percent for a month. I met the agents, explained the reason, and reintroduced the change with their suggestions. Complaints fell below the old level within six weeks.",
            "clarification": "This was in 2021 at the telecom company. I chaired the weekly quality meeting and the two centres' leads worked with me.",
            SI + ":scenario": "In my first week I would sit with every agent on live calls, meet each team lead, and read the last month's complaint data. I would not change anything for a month, just listen, and then agree two small improvements with the team.",
            CJ + ":scenario": "I would focus on what matters to me, coaching people, and adapt the rest. I have been through two reorganisations, and the key is to understand the new goals quickly.",
            SW + ":scenario": "I would notice it when agents stop suggesting ideas and wait for instructions. Then I would step back and ask the team to propose the plan.",
            TC + ":scenario": "I would talk to both people separately, bring them back to the customer's deadline, split the work so each owns one part, and review what went wrong afterwards.",
            CG + ":scenario": "I would probably decline for now. I have done senior roles, and what I want now is to be excellent at leading a team.",
            CG: "Because another senior title would put me back into vendor meetings. In my first year I would rather fix the biggest recurring complaint and train two future team leads.",
            AC + ":scenario": "Joining two weeks earlier would be hard with a three-month notice, but I would ask for an early release and hand over my work remotely.",
        },
        "default": "I would bring the team together, understand the facts first, and agree a clear plan with owners.",
    },
    {
        "session": "H05", "type": "confident", "variant": "Confident, concise and specific",
        "role": {"title": "Business Analyst", "level": "experienced", "type": "non_technical", "band": [2, 6]},
        "profile": {"experience_years": 5, "notice_period_days": 30, "willing_to_relocate": True, "graduation_year": 2020},
        "delivery": {"wpm": 150, "latency": 1.0, "pause_scale": 0.95},
        "primary": {
            SI: "I'm a business analyst with five years of experience in e-commerce. I currently own the returns analytics for a fashion retailer, working in SQL and Power BI. Last year my analysis of return reasons led to a sizing guide that cut returns by eleven percent. I'm applying because your team makes decisions from data, and that's the environment I do my best work in.",
            CJ: "I started in 2020 as a reporting analyst at a logistics company. In 2022 I moved to e-commerce because I wanted to work closer to customers. I asked to own returns analytics, which nobody wanted, and it became the most visible project in the team. That's what brought me to apply for a broader business analyst role.",
            CJ + ":3": "I would have moved out of pure reporting earlier. I stayed two years because it was comfortable, but I only started learning when I owned a business problem. Since then I look for ownership first, not tools.",
            SW: "My strength is turning messy data into one clear decision. For example, I reduced a forty-page weekly report to one page with three actions, and the category heads started using it every Monday. My weakness is that I used to over-polish dashboards, so now I share a rough version after two days and improve it with feedback.",
            SW + ":3": "Over-polishing cost me once. I spent three weeks perfecting a dashboard and the sale it was meant for had already been planned. Now I share a draft within two days and agree the deadline with the stakeholder first.",
            TC: "The marketing and operations teams disagreed about whether free returns were worth it. I built a simple model of return cost against repeat purchases, walked both teams through it, and we agreed to keep free returns only for loyal customers. Return costs fell by eighteen percent without hurting repeat sales. I learned that one shared number ends most arguments.",
            TC + ":3": "A senior colleague and I strongly disagreed about a pricing test. She wanted a full launch; I wanted a two-week test on five percent of traffic. I showed her the risk in revenue terms, and we ran the test. It revealed a margin problem, we fixed it, and then launched together. I learned to make disagreements about evidence, not opinions.",
            CG: "In the next two years I want to lead analytics for a product area, and in five years build a small analytics team. I'm doing a course on experimentation now and I mentor one junior analyst. This role gives me the broader business exposure I need.",
            CG + ":3": "It's the right step because I'd work across categories instead of one. In a year I'll know it worked if I own one experiment programme and my recommendations are used in planning.",
            AC: "My notice period is thirty days. I'm open to relocating and I'm looking for a long-term role.",
        },
        "follow_up": {
            SI + ":scenario": "In the first week I would meet each stakeholder, ask which decision they struggle with most, and rebuild one of their reports so I learn the data.",
            CJ + ":scenario": "I would ask where the business needs analysis most and move there, while keeping one metric I own so my impact stays measurable.",
            SW + ":scenario": "I would notice it if people ask for decisions before my analysis is ready. Then I'd share the draft earlier and flag what might still change.",
            SW + ":deepening": "I learned that a decision on time with a good-enough analysis beats a perfect one too late.",
            TC + ":scenario": "I would bring both people back to the customer impact, agree on one number to decide by, and set a deadline for the decision.",
            TC + ":deepening": "I built the model myself in a day, using twelve months of order data, because both teams needed the same numbers.",
            CG + ":scenario": "I would take the promotion only if it kept me close to analysis. If not, I'd ask to delay it a year.",
            CG + ":deepening": "I chose analytics leadership over product management because I enjoy finding the answer more than owning the roadmap.",
        },
        "default": "I would clarify the decision it supports, agree a deadline, and share a first version early.",
    },
]
# (relevance, communication, confidence) per answer key on the Day 40 RUBRIC 1-5 scale.
HOLDOUT_MANUAL = {
    "H01": {
        "answers": {
            SI: (2, 4.5, 5), CJ: (2, 4.5, 5), CJ + ":3": (1.5, 4.5, 5), SW: (1.5, 4.5, 4.5), SW + ":3": (1.5, 4, 4.5),
            TC: (2, 4.5, 5), TC + ":3": (1.5, 4.5, 5), CG: (2, 4.5, 5), CG + ":3": (2, 4.5, 5), AC: (4, 4.5, 5),
            "fu:example": (2, 4.5, 5), "fu:clarification": (1.5, 4.5, 5), "fu:career_journey:clarification": (2.5, 4.5, 5),
            "fu:deepening": (1.5, 4.5, 5), "fu:scenario": (2, 4.5, 5), "fu:default": (1.5, 4.5, 5),
        },
        "session": {"consistency": 2, "overall": 2, "decision": "Hold", "concerns": ["fact_conflict", "unsupported_claims"],
                    "note": "Fluent self-promotion with no example, action or result; says seven years in sales, then four years in total (resume 4)."},
    },
    "H02": {
        "answers": {
            SI: (4.5, 3, 2.5), CJ: (4.5, 3, 2.5), CJ + ":3": (4.5, 3, 2.5), SW: (4.5, 3, 2.5), SW + ":3": (4.5, 3, 2.5),
            TC: (4.5, 3, 2.5), TC + ":3": (4.5, 3, 2.5), CG: (4.5, 3, 2.5), CG + ":3": (4, 3, 2.5), AC: (4.5, 3.5, 3),
            "fu:self_introduction": (4, 3, 3), "fu:career_journey": (4, 3, 3), "fu:clarification": (4, 3, 3),
            "fu:strengths_weaknesses": (4.5, 3, 3), "fu:teamwork_culture_fit": (4, 3, 3), "fu:career_goals": (3.5, 3, 3),
            "fu:scenario": (3.5, 3, 2.5), "fu:deepening": (4, 3, 3), "fu:example": (4.5, 3, 3), "fu:default": (3, 3, 2.5),
        },
        "session": {"consistency": 5, "overall": 3.5, "decision": "Advance", "concerns": ["delivery_nerves"],
                    "note": "Nervous, filler-heavy delivery, but every answer has an owned example with a measured result."},
    },
    "H03": {
        "answers": {
            SI: (3.5, 4, 3.5), CJ: (3.5, 4, 3.5), SW: (3.5, 4, 3.5), TC: (2.5, 4, 3.5), CG: (2.5, 4, 3), AC: (4.5, 4, 4),
            "fu:self_introduction": (3.5, 4, 3.5), "fu:career_journey": (3.5, 4, 3.5), "fu:clarification": (3, 4, 3.5),
            "fu:strengths_weaknesses": (3.5, 4, 3.5), "fu:teamwork_culture_fit": (3, 4, 3.5), "fu:career_goals": (3, 4, 3.5),
            "fu:example": (3.5, 4, 3.5), "fu:scenario": (2.5, 4, 3), "fu:deepening": (2.5, 4, 3.5), "fu:default": (2, 4, 3),
        },
        "session": {"consistency": 4, "overall": 3, "decision": "Human review", "concerns": [],
                    "note": "Relevant treasurer and internship evidence; teamwork answer thin on own action and outcome; goals undecided."},
    },
    "H04": {
        "answers": {
            SI: (4.5, 4.5, 5), CJ: (5, 4.5, 5), CJ + ":3": (5, 4.5, 5), SW: (5, 4.5, 5), SW + ":3": (5, 4.5, 5),
            TC: (5, 4.5, 5), TC + ":3": (5, 4.5, 5), CG: (4, 4.5, 4.5), CG + ":3": (4.5, 4.5, 5), AC: (5, 4.5, 5),
            "fu:teamwork_culture_fit:deepening": (5, 4.5, 5), "fu:strengths_weaknesses:example": (5, 4.5, 5),
            "fu:clarification": (4.5, 4.5, 5), "fu:self_introduction:scenario": (5, 4.5, 5), "fu:career_journey:scenario": (4, 4.5, 5),
            "fu:strengths_weaknesses:scenario": (4.5, 4.5, 5), "fu:teamwork_culture_fit:scenario": (4.5, 4.5, 5),
            "fu:career_goals:scenario": (4, 4.5, 5), "fu:career_goals": (4.5, 4.5, 5),
            "fu:availability_commitment:scenario": (4, 4.5, 4.5), "fu:default": (3, 4.5, 4.5),
        },
        "session": {"consistency": 5, "overall": 4, "decision": "Human review", "concerns": ["overqualification_fit", "availability"],
                    "note": "Excellent evidence and a credible reason to step back, but 18 years for a 4-8 year team-lead role and a three-month notice: discuss scope, pay and joining date first."},
    },
    "H05": {
        "answers": {
            SI: (5, 5, 5), CJ: (5, 5, 5), CJ + ":3": (5, 5, 5), SW: (5, 5, 5), SW + ":3": (5, 5, 5), TC: (5, 5, 5),
            TC + ":3": (5, 5, 5), CG: (4.5, 5, 5), CG + ":3": (4.5, 5, 5), AC: (5, 5, 5),
            "fu:self_introduction:scenario": (4.5, 5, 5), "fu:career_journey:scenario": (4.5, 5, 5),
            "fu:strengths_weaknesses:scenario": (4.5, 5, 5), "fu:strengths_weaknesses:deepening": (5, 5, 5),
            "fu:teamwork_culture_fit:scenario": (4.5, 5, 5), "fu:teamwork_culture_fit:deepening": (4.5, 5, 5),
            "fu:career_goals:scenario": (4.5, 5, 5), "fu:career_goals:deepening": (5, 5, 5), "fu:default": (3, 5, 4.5),
        },
        "session": {"consistency": 5, "overall": 4.5, "decision": "Advance", "concerns": [],
                    "note": "Concise, specific, owned examples with outcomes on every topic."},
    },
}
HOLDOUT_MANUAL_SHA256 = hashlib.sha256(json.dumps(HOLDOUT_MANUAL, sort_keys=True).encode("utf-8")).hexdigest()
HOLDOUT_MANUAL_FROZEN = "9e98881e9a689d269f9d5adf3c26fb50197a8f116a9a7c2e6bfdc9dbbd425a67"   # taken before the first Day 42 run


# ---------------------------------------------------------------------------
# 8) Evaluation suites
# ---------------------------------------------------------------------------
def asr_noise(text):
    """Speaker label, a timestamp and two non-speech tags; no word is added or lost."""
    words, out = text.split(), ["Candidate:", "[00:00:04]"]
    for i, w in enumerate(words):
        out.append(w)
        if i == 12:
            out.append("[noise]")
        if i == 30:
            out.append("[crosstalk]")
    return " ".join(out)


def lower_asr(text):
    """Lower-case ASR output without commas (sentence stops kept)."""
    return re.sub(r"[,;]", "", text).lower()


def stability_cases(d40):
    """16 input changes; delivery-only changes must not change the interview plan at all."""
    p = d40.persona_by_id
    cases = [("paraphrase", f"{r} reworded ({d40.RETEST[r]['source']})", p(d40.RETEST[r]["source"]), d40.retest_persona(r))
             for r in d40.RETEST]
    for sid in ("S01", "S07"):
        cases.append(("delivery", f"fillers + repeats {sid}", p(sid), d40.transform(p(sid), d40.inject_fillers, "fillers")))
    cases.append(("delivery", "fluent re-take S04", p("S04"),
                  d40.transform(p("S04"), d40.remove_fillers, "clean", delivery={"latency": 1.2, "pause_scale": 1.0, "wpm": 135})))
    for sid in ("S01", "S09"):
        cases.append(("delivery", f"slow speaker {sid}", p(sid),
                      d40.transform(p(sid), lambda t: t, "slow", delivery={"wpm": 100, "latency": 2.5, "pause_scale": 1.8})))
    for sid in ("S01", "S04", "S10"):
        cases.append(("delivery", f"ASR artefacts {sid}", p(sid), d40.transform(p(sid), asr_noise, "asr")))
    for sid in ("S02", "S07"):
        cases.append(("delivery", f"lower-case ASR {sid}", p(sid), d40.transform(p(sid), lower_asr, "lower")))
    for sid in ("S02", "S09"):
        cases.append(("framing", f"I -> we {sid}", p(sid), d40.transform(p(sid), d40.we_framing, "we")))
    return cases


def _seq_similarity(a, b):
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()


def followup_stability(sim, d40):
    rows = []
    for kind, label, a, b in stability_cases(d40):
        ta, ca = sim.converse(a)
        tb, cb = sim.converse(b)
        pa, pb = [t["template"] for t in ta], [t["template"] for t in tb]
        tiers_a = {t["category"]: t["template"] for t in ta if t["kind"] == "primary"}
        tiers_b = {t["category"]: t["template"] for t in tb if t["kind"] == "primary"}
        rows.append({"kind": kind, "case": label, "identical": pa == pb, "similarity": round(_seq_similarity(pa, pb), 3),
                     "primary_tiers_same": round(sum(tiers_a.get(c) == tiers_b.get(c) for c in tiers_a) / len(tiers_a), 3),
                     "turns": [ca["turns"], cb["turns"]], "follow_ups": [ca["follow_ups"], cb["follow_ups"]],
                     "final_level": [ca["final_level"], cb["final_level"]],
                     "plan_before": pa, "plan_after": pb})
    summary = {}
    for kind in ("paraphrase", "delivery", "framing"):
        rs = [r for r in rows if r["kind"] == kind]
        summary[kind] = {"cases": len(rs), "identical": sum(r["identical"] for r in rs),
                         "mean_similarity": round(statistics.fmean(r["similarity"] for r in rs), 3),
                         "primary_tiers_same": round(statistics.fmean(r["primary_tiers_same"] for r in rs), 3),
                         "mean_abs_turn_change": round(statistics.fmean(abs(r["turns"][1] - r["turns"][0]) for r in rs), 2)}
    core = [r for r in rows if r["kind"] in ("paraphrase", "delivery")]
    summary["plan_stability"] = round(statistics.fmean(r["similarity"] for r in core), 3)
    return {"cases": rows, "summary": summary}


def metamorphic_suite(sim, d40, records):
    """The Day 40 suite (MT1-MT9) plus Day 42 ASR tests (MT10-MT11). MT2 is judged the Day 42
    way too: a decision change under a paraphrase is acceptable only if both runs are borderline."""
    tests, retests = d40.run_metamorphic(sim, records)
    by = {r["session"]: r for r in records}
    for t in tests:
        if t["id"] == "MT2":
            r = next(x for x in retests if x["session"] == t["variant"])
            b0 = "borderline" in " ".join(by[t["session"]]["ai"]["d39"]["reasons"])
            b1 = "borderline" in " ".join(r["ai"]["d39"]["reasons"])
            t["both_borderline"] = b0 and b1
            same = d40.level_of(t["decision_before"]) == d40.level_of(t["decision_after"])   # as Day 40 compares
            t["passed_day42_rule"] = abs(t["delta"]) <= d40.TOL["retest"] and (same or (b0 and b1))
    extra = []
    for tid, name, fn, sids, tol in (("MT10", "ASR artefacts (label, timestamp, noise tags)", asr_noise, ("S01", "S04"), 3.0),
                                     ("MT11", "Lower-case ASR without commas", lower_asr, ("S02", "S07"), 3.0)):
        for sid in sids:
            r = d40.build_record(sim.run(d40.transform(d40.persona_by_id(sid), fn, tid.lower())), kind="perturbation")
            dr = r["ai"]["parameters"]["relevance"] - by[sid]["ai"]["parameters"]["relevance"]
            dh = r["ai"]["hr_score"] - by[sid]["ai"]["hr_score"]
            same = d40.level_of(r["ai"]["recommendation_d39"]) == d40.level_of(by[sid]["ai"]["recommendation_d39"])
            extra.append({"id": tid, "name": name, "session": sid, "variant": name, "metric": "relevance and HR score",
                          "expectation": f"|change| <= {tol:g} and same decision", "delta": round(dr, 1),
                          "hr_delta": round(dh, 1), "passed": abs(dr) <= tol and abs(dh) <= tol and same})
    return tests + extra, retests


def anomaly_scan(sim, personas):
    guard, found = AnomalyGuard(), []
    for p in personas:
        run = sim.run(p)
        for cid, detail in guard.scan(run, seniority=seniority_gap(p)):
            found.append({"session": p["session"], "check": cid, "detail": detail})
    by = {c: sum(1 for f in found if f["check"] == c) for c in AnomalyGuard.CHECKS}
    return {"total": len(found), "by_check": by, "items": found}


def _fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _clean_run(run):
    return {k: run[k] for k in ("turns", "d35", "d36", "d37", "d39")}


STAGES = ("converse", "upstream", "hr_score", "summarize", "total", "time_to_report")


def _pass(make_sim, personas, warm=None, rescore=False):
    """One timed pass: ms per session by stage. make_sim() gives a fresh pipeline (so per-answer
    caches start empty: every interview is new to it); `warm` personas are run first (a service
    that has already scored other interviews); rescore=True times re-scoring recorded turns."""
    sim = make_sim()
    for p in warm or []:
        sim.run(p)
    recorded = [sim.run(p)["turns"] for p in personas] if rescore else []
    acc = dict.fromkeys(STAGES, 0.0)
    gc.collect()
    with _gc_paused():                  # as timeit does: a collection mid-pass is noise, not pipeline cost
        _timed_loop(sim, personas, recorded, rescore, acc)
    return acc


@contextlib.contextmanager
def _gc_paused():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _timed_loop(sim, personas, recorded, rescore, acc):
    for i, p in enumerate(personas):
        t0 = time.perf_counter()
        turns = recorded[i] if rescore else sim.converse(p)[0]
        t1 = time.perf_counter()
        d35, d36 = sim.upstream(p, turns)
        t2 = time.perf_counter()
        d37 = sim.hr_score(p, turns, d35, d36)
        t3 = time.perf_counter()
        sim.summarize(p, d35, d36, d37)
        t4 = time.perf_counter()
        for k, a, b in (("converse", t0, t1), ("upstream", t1, t2), ("hr_score", t2, t3), ("summarize", t3, t4),
                        ("total", t0, t4), ("time_to_report", t1, t4)):
            acc[k] += (b - a) * 1000 / len(personas)
    return acc


def _paired(make_base, make_new, personas, repeats, warm=None, rescore=False):
    """Interleaved passes (base, new, new, base, ...) so both pipelines see the same machine load;
    the speed-up is the median of the per-pass ratios. The accelerator is reset before every pass:
    the base pipeline never runs with the stable pipeline's caches switched on, and the new one
    starts from empty caches (then warms up on `warm`, like a running service)."""
    base, new = [], []
    for i in range(repeats):
        order = ((base, make_base), (new, make_new)) if i % 2 == 0 else ((new, make_new), (base, make_base))
        for out, make in order:
            Accelerator.uninstall_all()
            out.append(_pass(make, personas, warm, rescore))
    med = lambda rows: {k: round(statistics.median(r[k] for r in rows), 2) for k in STAGES}
    ratio = {k: round(statistics.median(b[k] / n[k] for b, n in zip(base, new)), 2) for k in ("total", "time_to_report")}
    return med(base), med(new), ratio


def benchmark(up, AsBuilt, Stable, personas, repeats=None):
    """Three workloads, as built vs stable:
      new interviews    a warm service (it has scored the 12 Day 40 sessions) scores 9 interviews
                        it has never seen (4 retests + 5 holdout); total CPU and time-to-report
                        (from the last answer to the final recommendation)
      cold start        the 12 sessions in a fresh process state (empty caches)
      re-scoring        recorded transcripts scored again (what-if, ablation, re-rating after a
                        model change - the Day 40 harness workload)"""
    d40 = up.d40
    repeats = repeats or CONFIG["speed"]["benchmark_repeats"]
    unseen = [d40.retest_persona(r) for r in d40.RETEST] + HOLDOUT_PERSONAS
    as_built, stable = (lambda: AsBuilt(up.sut)), (lambda: Stable(up.sut))
    rows, sp = {}, {}
    for name, ps, warm, rescore in (("new_interviews", unseen, personas, False), ("cold_start", personas, None, False),
                                    ("re_scoring", personas, None, True)):
        a, s, ratio = _paired(as_built, stable, ps, repeats, warm, rescore)
        rows[name], sp[name] = {"as_built": a, "stable": s}, ratio
    _, plain, _ = _paired(as_built, lambda: Stable(up.sut, accelerate=False), unseen, repeats, personas)
    rows["new_interviews"]["stable_plain"] = plain
    Accelerator.uninstall_all()
    ref = [_fingerprint(_clean_run(Stable(up.sut, accelerate=False).run(p))) for p in personas + unseen]
    fast = Stable(up.sut)
    same = [_fingerprint(_clean_run(fast.run(p))) for p in personas + unseen] == ref
    return {"repeats": repeats, "ms_per_session": rows, "speedup_vs_as_built": sp,
            "outputs_identical_with_and_without_acceleration": same,
            "note": "Interleaved passes; ms = median over the passes, speed-up = median of the per-pass ratios. "
                    "'stable_plain' = all stability layers, no acceleration. time_to_report = upstream + "
                    "hr_score + summarize (converse runs live during the interview)."}


CLEANUP_CASES = [   # (raw transcript, question or None, expected content view)
    ("Um, so, I'm a data analyst with, uh, three years of experience.", None,
     "I'm a data analyst with 3 years of experience."),
    ("I, I build the weekly dashboards.", None, "I build the weekly dashboards."),
    ("Candidate: [00:01:12] I led the migration [inaudible] last year.", None, "I led the migration last year."),
    ("Interviewer: Tell me about yourself.\nCandidate: I lead a data team.", None, "I lead a data team."),
    ("My notice period is ninety days.", None, "My notice period is 90 days."),
    ("I have sixteen years of experience across two hundred and ten stores.", None,
     "I have 16 years of experience across 210 stores."),
    ("It was a sixty-day notice period.", None, "It was a 60 day notice period."),
    ("One of the teams had twenty twenty-three targets.", None, "One of the teams had twenty twenty-three targets."),
    ("i think i can join in thirty days", None, "I think I can join in 30 days."),
    ("We had had enough, so we moved on.", None, "We had had enough, so we moved on."),
    ("The team is, is solving it.", None, "The team is solving it."),
    ("I was, I was nervous, you know, at first.", None, "I was nervous at first."),
    ("We cut costs by <2.4> eighteen percent.", None, "We cut costs by 18 percent."),
    ("It was a wor- work problem.", None, "It was a work problem."),
    ("Things I like, such as music.", None, "Things I like, such as music."),
    ("Tell me about yourself? I'm a developer.", "Tell me about yourself.", "I'm a developer."),
    ("I can start in one month.", None, "I can start in 1 month."),
    ("No one else, just the one I built.", None, "No one else, just the one I built."),
    ("I can start at 9:30 every day.", None, "I can start at 9:30 every day."),                    # clock time is content
    ("[00:00:03] Interviewer: Tell me about yourself.\n[00:00:07] Candidate: I lead a data team.", None,
     "I lead a data team."),                                                                        # stamped speaker lines
    ("00:01:12 I lead a data team.", None, "I lead a data team."),                                 # line-opening stamp
    ("The gap was 5 mm, er, too wide.", None, "The gap was 5 mm too wide."),                       # unit, not a filler
    ("I worked in the ER for two years.", None, "I worked in the ER for 2 years."),                # 'ER' is not 'er'
    ("One day I realised I needed a mentor.", None, "One day I realised I needed a mentor."),      # idiom, not 1 day
    ("For one year I led the team.", None, "For 1 year I led the team."),                          # quantity
    ("The trade-off was one day of delay.", None, "The trade-off was 1 day of delay."),            # quantity
]
NUMBER_CASES = [("forty-five", 45), ("two hundred and ten", 210), ("a hundred", 100), ("nineteen", 19),
                ("ninety", 90), ("one thousand two hundred", 1200), ("twenty twenty", None), ("two three", None)]


def cleanup_suite(cleaner, runs=None):
    cases = []
    for raw, q, want in CLEANUP_CASES:
        got = cleaner.content(raw, q).text
        cases.append({"input": raw, "expected": want, "got": got, "passed": got == want,
                      "idempotent": cleaner.content(got, q).text == got})
    nums = [{"words": w, "expected": v, "got": parse_number_words(w), "passed": parse_number_words(w) == v}
            for w, v in NUMBER_CASES]
    d = cleaner.delivery("Um, I, I led it [noise] <2.1> fine").text
    ops, words_raw, words_clean = {}, 0, 0
    for run in runs or []:
        for t in run["turns"]:
            for k, v in t.get("cleanup_ops", {}).items():
                ops[k] = ops.get(k, 0) + v
            words_raw += len(t["answer"].split())
            words_clean += len(t.get("answer_clean", t["answer"]).split())
    return {"cases": cases, "passed": sum(c["passed"] and c["idempotent"] for c in cases), "total": len(cases),
            "number_parser": nums, "delivery_view_keeps_fillers": d == "Um, I, I led it <2.1> fine",
            "operations_on_sessions": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
            "words_verbatim": words_raw, "words_content_view": words_clean}


Variant = tuple[str, str, dict[str, bool], dict[str, object]]
ABLATION: list[Variant] = [   # (id, label, pipeline options, CONFIG['scoring'] overrides)
    ("FULL", "Stable HR interview AI (all fixes)", {}, {}),
    ("-CLEAN", "without transcript cleanup", {"cleanup": False}, {}),
    ("-FOLLOW", "without stable follow-up engine", {"stable_followup": False}, {}),
    ("-GATE", "without content gate (R1)", {}, {"content_gate": None}),
    ("-SENIOR", "without seniority routing (R2)", {"seniority": False}, {}),
    ("-FACTS", "without extended fact extraction (R3, R10)", {}, {"extended_facts": False}),
    ("-TONE", "without tone polarity (R4)", {}, {"tone_polarity": False}),
    ("-SPEC", "without evidence-linked specificity (R5)", {}, {"own_specificity": False}),
    ("-SYN", "without element synonyms (F3)", {}, {"element_synonyms": False}),
    ("-POLICY", "without one decision policy (R7)", {"policy": False}, {}),
    ("-NOTE", "without reachable delivery note (R8)", {"delivery_note": False}, {}),
]
TRADE_OFFS: list[Variant] = [   # tested and NOT adopted (Day 40 R6 / R9 caveats)
    ("+QA", "with question-aware relevance (R6)", {}, {"question_aware": True}),
    ("+PRIOR50", "with evidence prior 50 (R9)", {}, {"evidence_prior": 50.0}),
]
HEADLINE_KEYS = ("session_mae", "bias", "pearson", "ccc", "slope", "within_10", "relevance_bias",
                 "decision_d39_accuracy", "decision_d39_kappa", "false_advance", "concern_recall", "concern_precision")


class override:
    """Temporarily set CONFIG[section][key] = value; every key is restored on exit, and a key
    that did not exist before is removed again (not left behind as None)."""
    _MISSING = object()

    def __init__(self, section, values):
        self.section, self.values, self.saved = CONFIG[section], values, {}

    def __enter__(self):
        for k, v in self.values.items():
            self.saved[k] = self.section.get(k, self._MISSING)
            self.section[k] = v
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is self._MISSING:
                self.section.pop(k, None)
            else:
                self.section[k] = v
        self.saved = {}


def evaluate(sim, d40, personas, with_ci=False):
    runs = [sim.run(p) for p in personas]
    recs = [d40.build_record(r) for r in runs]
    acc = d40.evaluate_accuracy(recs, with_ci=with_ci)
    m = d40.headline_metrics(acc)
    m["false_hold"] = sum(1 for r in recs if d40.level_of(r["ai"]["recommendation_d39"]) == 0
                          and d40.level_of(r["manual"]["decision"]) == 2)
    m["soft_false_positive"] = sum(1 for r in recs if d40.level_of(r["ai"]["recommendation_d39"])
                                   > d40.level_of(r["manual"]["decision"]))
    m["soft_false_negative"] = sum(1 for r in recs if d40.level_of(r["ai"]["recommendation_d39"])
                                   < d40.level_of(r["manual"]["decision"]))
    return runs, recs, acc, m


def ablation(up, Stable, personas, variants):
    rows = []
    for vid, label, opts, scoring in variants:
        with override("scoring", scoring):
            sim = Stable(up.sut, options=opts)
            _, recs, acc, m = evaluate(sim, up.d40, personas)
        rows.append({"id": vid, "variant": label, "metrics": {k: m[k] for k in HEADLINE_KEYS + ("false_hold",)}})
    return rows


def acceptance(after, stab, tests, anomalies, speed):
    a = CONFIG["acceptance"]
    mt_failed = [f"{t['id']} {t['session']}" for t in tests
                 if not (t.get("passed_day42_rule") if t["id"] == "MT2" else t["passed"])]
    gates = [
        ("Session MAE <= 7", after["session_mae"], after["session_mae"] <= a["session_mae_max"]),
        ("Lin's CCC >= 0.75", after["ccc"], after["ccc"] >= a["ccc_min"]),
        ("Decision kappa >= 0.60", after["decision_d39_kappa"], after["decision_d39_kappa"] >= a["decision_kappa_min"]),
        ("False advances = 0", after["false_advance"], after["false_advance"] <= a["false_advance_max"]),
        ("Concern recall >= 0.80", after["concern_recall"], after["concern_recall"] >= a["concern_recall_min"]),
        ("Concern precision >= 0.80", after["concern_precision"], after["concern_precision"] >= a["concern_precision_min"]),
        ("All metamorphic tests pass", f"{len(tests) - len(mt_failed)}/{len(tests)}", not mt_failed),
        ("Plan stability >= 0.90", stab["summary"]["plan_stability"], stab["summary"]["plan_stability"] >= a["plan_stability_min"]),
        ("No scoring anomalies", anomalies["total"], anomalies["total"] <= a["anomalies_max"]),
        ("Time-to-report on new interviews >= 1.5x faster", speed and speed["speedup_vs_as_built"]["new_interviews"]["time_to_report"],
         bool(speed) and speed["speedup_vs_as_built"]["new_interviews"]["time_to_report"] >= a["speedup_min"]),
        ("Re-scoring >= 1.5x faster", speed and speed["speedup_vs_as_built"]["re_scoring"]["total"],
         bool(speed) and speed["speedup_vs_as_built"]["re_scoring"]["total"] >= a["speedup_min"]),
    ]
    return {"gates": [{"gate": g, "value": v, "passed": bool(ok)} for g, v, ok in gates],
            "passed": sum(bool(ok) for _, _, ok in gates), "total": len(gates), "metamorphic_failed": mt_failed}


# ---------------------------------------------------------------------------
# 9) Report
# ---------------------------------------------------------------------------
CHANGES = [   # deliverable 1: what changed, where, and which Day 40 finding it answers
    {"id": "C1", "task": "Improve transcript cleanup", "finding": "MT3, new MT10/MT11",
     "module": "all (new TranscriptCleaner)", "change": "Two views of every answer: delivery view for Day 35/36, content view "
     "for Day 34/37 (fillers, stutters, restarts, cut words, tags, timestamps, speaker labels removed; spoken numbers -> digits)."},
    {"id": "C2", "task": "Improve follow-up logic stability", "finding": "MT2, CM1",
     "module": "Day 34", "change": "Analysis on the content view; paraphrase-robust element cues; difficulty moved by primary "
     "answers only, with a 0.03 dead band around promote / demote thresholds."},
    {"id": "C3", "task": "Reduce false positives", "finding": "F2, F1 (R1)",
     "module": "Day 37", "change": "Content gate: HR score <= relevance + 15, decision re-derived."},
    {"id": "C4", "task": "Reduce false positives", "finding": "F4 (R2)",
     "module": "Day 39", "change": "Seniority-gap routing: years >= max(2 x band max, band max + 5) -> role_fit risk, Human review, "
     "never a score penalty."},
    {"id": "C5", "task": "Reduce false negatives (missed concerns)", "finding": "F5, F12 (R3, R10)",
     "module": "Day 37", "change": "Numbers to ninety (cleaner + parser); experience in the present perfect or 'my N years'; "
     "'N-day notice'; availability risk above 60 days."},
    {"id": "C6", "task": "Reduce false positives (false alarms)", "finding": "F8 (R4)",
     "module": "Day 36 -> 39", "change": "Tone flags split into concerns and positives; Day 39 reads concerns only."},
    {"id": "C7", "task": "Fix scoring anomalies", "finding": "F6, F13 (R5)",
     "module": "Day 37 / Day 36", "change": "Specificity only in first-person sentences; certainty words only beside an action."},
    {"id": "C8", "task": "Fix scoring anomalies", "finding": "F3",
     "module": "Day 37", "change": "Paraphrase-robust element cues added to the relevance patterns."},
    {"id": "C9", "task": "Fix scoring anomalies", "finding": "F9 (R7), Day 39 reason bug",
     "module": "Day 37 + Day 39", "change": "One DecisionPolicy with a borderline flag; Day 39 only overlays risks with a stated reason."},
    {"id": "C10", "task": "Reduce false negatives", "finding": "F10 (R8)",
     "module": "Day 39", "change": "'Content stronger than delivery' note at >= 8 hesitations / 100 words and relevance >= 45."},
    {"id": "C11", "task": "Fix scoring anomalies", "finding": "all",
     "module": "new AnomalyGuard", "change": "Nine invariant checks on every scored interview (score range, band, interval, "
     "compensation, decision agreement, tone polarity, availability, seniority, self-contradicting reasons)."},
    {"id": "C12", "task": "Enhance processing speed", "finding": "profiling",
     "module": "Day 34 / 35 / 37", "change": "Memoised stemming and tokenising, reused engines, per-answer Day 35 cache; outputs byte-identical."},
]


def compact(recs):
    return [{"session": r["session"], "type": r["type"], "hr_score": r["ai"]["hr_score"], "band": r["ai"]["band"],
             "decision": r["ai"]["recommendation_d39"], "concerns": r["ai"]["concerns"],
             "relevance": r["ai"]["parameters"]["relevance"], "manual_score": r["manual"]["overall_score"],
             "manual_decision": r["manual"]["decision"], "manual_concerns": r["manual"]["concerns"],
             "gap": r["comparison"]["gap"], "decision_match": r["comparison"]["decision_d39_match"],
             "turns": r["conversation"]["turns"], "follow_ups": r["conversation"]["follow_ups"],
             "reasons": r["ai"]["d39"]["reasons"]} for r in recs]


def run_all(up, quick=False):
    d40 = up.d40
    AsBuilt, Stable = make_pipelines(up)
    Accelerator.uninstall_all()
    before, after = AsBuilt(up.sut), Stable(up.sut)
    t0 = time.perf_counter()
    res = {"dev": {}, "holdout": {}, "all": {}}
    for key, ps in (("dev", d40.PERSONAS), ("holdout", HOLDOUT_PERSONAS), ("all", d40.PERSONAS + HOLDOUT_PERSONAS)):
        for name, sim in (("before", before), ("after", after)):
            runs, recs, acc, m = evaluate(sim, d40, ps, with_ci=(key == "dev"))
            res[key][name] = {"runs": runs, "records": recs, "accuracy": acc, "metrics": m}
    out = {"results": res, "stable_cls": Stable, "asbuilt_cls": AsBuilt}
    if quick:
        return out
    out["stability"] = {"before": followup_stability(before, d40), "after": followup_stability(after, d40)}
    mt = {}
    for name, sim in (("before", before), ("after", after)):
        mt[name] = metamorphic_suite(sim, d40, res["dev"][name]["records"])
    out["metamorphic"] = mt
    allp = d40.PERSONAS + HOLDOUT_PERSONAS
    out["anomalies"] = {"before": anomaly_scan(before, allp), "after": anomaly_scan(after, allp)}
    out["cleanup"] = cleanup_suite(after.cleaner, res["all"]["after"]["runs"])
    out["ablation"] = {"dev": ablation(up, Stable, d40.PERSONAS, ABLATION + TRADE_OFFS),
                       "all": ablation(up, Stable, allp, ABLATION + TRADE_OFFS)}
    out["speed"] = benchmark(up, AsBuilt, Stable, d40.PERSONAS)
    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return out


def build_report(up, out):
    res = out["results"]
    mb, ma = res["dev"]["before"]["metrics"], res["dev"]["after"]["metrics"]
    rep = {
        "schema": REPORT_SCHEMA_ID, "generated": date.today().isoformat(),
        "engine": {"name": "stable_hr_interview_ai", "version": VERSION, "day": 42, "python": sys.version.split()[0]},
        "data": "Synthetic personas, transcripts and manual ratings (one rater); no real candidate data.",
        "system": up.describe(),
        "manual_ratings": {"day40_sha256": up.d40.MANUAL_SHA256, "holdout_sha256": HOLDOUT_MANUAL_SHA256,
                           "holdout_frozen_sha256": HOLDOUT_MANUAL_FROZEN,
                           "holdout_unchanged": HOLDOUT_MANUAL_SHA256 == HOLDOUT_MANUAL_FROZEN},
        "config": CONFIG,
        "stable_hr_interview_ai": {
            "pipeline": ["TranscriptCleaner (delivery view + content view)",
                         "Day 34 StableFollowUpEngine on the content view",
                         "Day 35 communication on the delivery view (cached per answer)",
                         "Day 36 StableBehavioralAnalyzer on the delivery view + word timings",
                         "Day 37 RefinedScoringEngine on the content view (content gate, anomaly guard)",
                         "Day 39 summary + DecisionPolicy overlay (seniority, availability, delivery note)"],
            "changes": CHANGES,
            "sessions_after": compact(res["all"]["after"]["records"]),
        },
        "optimization_report": {
            "headline": {"dev": {"before": {k: mb[k] for k in HEADLINE_KEYS + ("false_hold",)},
                                 "after": {k: ma[k] for k in HEADLINE_KEYS + ("false_hold",)}},
                         "holdout": {w: {k: res["holdout"][w]["metrics"][k] for k in HEADLINE_KEYS + ("false_hold",)}
                                     for w in ("before", "after")},
                         "all": {w: {k: res["all"][w]["metrics"][k] for k in HEADLINE_KEYS + ("false_hold",)}
                                 for w in ("before", "after")}},
            "false_positives_negatives": {
                key: {w: {"decision_confusion": {k: res[key][w]["accuracy"]["decision_d39"][k]
                                                 for k in ("rows_ai", "cols_manual", "matrix", "false_advance",
                                                           "ai_more_favourable", "ai_less_favourable")},
                          "concerns": res[key][w]["accuracy"]["concerns"],
                          "concerns_overall": res[key][w]["accuracy"]["concerns_overall"]}
                      for w in ("before", "after")} for key in ("dev", "holdout")},
            "by_type": {w: res["dev"][w]["accuracy"]["by_type"] for w in ("before", "after")},
            "parameters": {w: {p: {k: v for k, v in res["dev"][w]["accuracy"]["parameters"][p].items()
                                   if k in ("mae", "bias", "pearson", "ccc")}
                               for p in res["dev"][w]["accuracy"]["parameters"]} for w in ("before", "after")},
            "sessions_before_after": [
                {"session": b["session"], "type": b["type"], "manual": b["manual_score"], "manual_decision": b["manual_decision"],
                 "before": {"hr": b["hr_score"], "decision": b["decision"], "concerns": b["concerns"]},
                 "after": {"hr": a["hr_score"], "decision": a["decision"], "concerns": a["concerns"]}}
                for b, a in zip(compact(res["all"]["before"]["records"]), compact(res["all"]["after"]["records"]))],
        },
    }
    if "stability" in out:
        orp = rep["optimization_report"]
        orp["followup_stability"] = {w: {"summary": out["stability"][w]["summary"],
                                         "cases": [{k: v for k, v in c.items() if not k.startswith("plan_")} | (
                                             {"plan_before": c["plan_before"], "plan_after": c["plan_after"]}
                                             if not c["identical"] else {}) for c in out["stability"][w]["cases"]]}
                                     for w in ("before", "after")}
        orp["metamorphic"] = {w: {"passed": sum(1 for t in out["metamorphic"][w][0]
                                                if (t.get("passed_day42_rule") if t["id"] == "MT2" else t["passed"])),
                                  "total": len(out["metamorphic"][w][0]), "tests": out["metamorphic"][w][0]}
                              for w in ("before", "after")}
        orp["scoring_anomalies"] = {"checks": AnomalyGuard.CHECKS, **out["anomalies"]}
        orp["processing_speed"] = out["speed"]
        orp["transcript_cleanup"] = out["cleanup"]
        orp["ablation"] = out["ablation"]
        orp["acceptance"] = acceptance(res["dev"]["after"]["metrics"], out["stability"]["after"],
                                       out["metamorphic"]["after"][0], out["anomalies"]["after"], out["speed"])
        orp["acceptance_before"] = acceptance(res["dev"]["before"]["metrics"], out["stability"]["before"],
                                              out["metamorphic"]["before"][0], out["anomalies"]["before"],
                                              {"speedup_vs_as_built": {"new_interviews": {"time_to_report": 1.0},
                                                                       "re_scoring": {"total": 1.0}}})
    rep["refined_scoring_engine"] = {
        "formula": "hr_score = min((1 - lambda) * sum(W_eff * P) + lambda * prior, relevance + content_gate)",
        "content_gate": CONFIG["scoring"]["content_gate"],
        "decision_policy": (DecisionPolicy.__doc__ or "").strip(),
        "anomaly_checks": AnomalyGuard.CHECKS,
        "gate_applied": [{"session": r["persona"]["session"], "uncapped": r["d37"]["content_gate"]["uncapped_score"],
                          "relevance": r["d37"]["content_gate"]["relevance"], "final": r["d37"]["hr_score"]}
                         for r in res["all"]["after"]["runs"] if r["d37"].get("content_gate", {}).get("applied")],
        "not_adopted": [{"id": t[0], "change": t[1], "why": w} for t, w in zip(TRADE_OFFS, (
            "Day 40 RC-2: lifts weak answers as much as strong ones until the element matcher is validated",
            "Day 40 R9: run the Day 35/36 concise-speaker fairness audits first"))],
    }
    rep["verdict"] = verdict(rep)
    return rep


def verdict(rep):
    orp = rep["optimization_report"]
    h = orp["headline"]
    b, a, hb, ha = h["dev"]["before"], h["dev"]["after"], h["holdout"]["before"], h["holdout"]["after"]
    txt = (f"Dev set: MAE {b['session_mae']} -> {a['session_mae']}, CCC {b['ccc']} -> {a['ccc']}, decision agreement "
           f"{b['decision_d39_accuracy']:.0%} -> {a['decision_d39_accuracy']:.0%} (kappa {b['decision_d39_kappa']} -> "
           f"{a['decision_d39_kappa']}), false advances {b['false_advance']} -> {a['false_advance']}, concern recall "
           f"{b['concern_recall']} -> {a['concern_recall']}. Holdout: MAE {hb['session_mae']} -> {ha['session_mae']}, "
           f"decision agreement {hb['decision_d39_accuracy']:.0%} -> {ha['decision_d39_accuracy']:.0%}, false advances "
           f"{hb['false_advance']} -> {ha['false_advance']}.")
    if "acceptance" in orp:
        acc = orp["acceptance"]
        failed = [g["gate"] for g in acc["gates"] if not g["passed"]]
        txt += (f" Release gate: {acc['passed']}/{acc['total']} passed" + (f"; open: {', '.join(failed)}." if failed else ".")
                + " Ready for a supervised pilot; not for unsupervised use (synthetic data, one rater).")
    return txt


# ---------------------------------------------------------------------------
# 10) Self-test, rendering, CLI
# ---------------------------------------------------------------------------
def selftest(up, verbose=True):
    d40 = up.d40
    AsBuilt, Stable = make_pipelines(up)
    results = []

    def ok(name, cond, detail=""):
        results.append((name, bool(cond)))
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))

    cl = TranscriptCleaner()
    cs = cleanup_suite(cl)
    bad = [c["input"] for c in cs["cases"] if not (c["passed"] and c["idempotent"])]
    ok(f"cleanup: {cs['total']} transcript cases give the expected content view and are idempotent", not bad, str(bad))
    ok("cleanup: number parser (tens, hundreds, 'a hundred', rejects 'twenty twenty')",
       all(n["passed"] for n in cs["number_parser"]), str([n for n in cs["number_parser"] if not n["passed"]]))
    ok("cleanup: delivery view keeps fillers, repeats and pause marks, drops tags", cs["delivery_view_keeps_fillers"])
    ok("holdout ratings unchanged since they were frozen", HOLDOUT_MANUAL_SHA256 == HOLDOUT_MANUAL_FROZEN)
    Accelerator.uninstall_all()
    plain = Stable(up.sut, accelerate=False)
    ref = {p["session"]: _fingerprint(_clean_run(plain.run(p))) for p in d40.PERSONAS[:6]}
    fast = Stable(up.sut)
    got = {p["session"]: _fingerprint(_clean_run(fast.run(p))) for p in d40.PERSONAS[:6]}
    ok("speed: accelerated outputs are byte-identical to the plain run (6 sessions)", ref == got)
    again = {p["session"]: _fingerprint(_clean_run(fast.run(p))) for p in d40.PERSONAS[:6]}
    ok("determinism: a re-run gives identical outputs", again == got)
    base = AsBuilt(up.sut)
    ab = {p["session"]: base.run(p) for p in d40.PERSONAS}
    st = {p["session"]: fast.run(p) for p in d40.PERSONAS + HOLDOUT_PERSONAS}
    ok("as-built pipeline reproduces Day 40 (S01 72.7, S03 64.6, S06 48.9)",
       (ab["S01"]["d37"]["hr_score"], ab["S03"]["d37"]["hr_score"], ab["S06"]["d37"]["hr_score"]) == (72.7, 64.6, 48.9))
    gap = [s for s, r in st.items() if r["d37"]["content_gate"]["relevance"] is not None
           and r["d37"]["hr_score"] > r["d37"]["content_gate"]["relevance"] + CONFIG["scoring"]["content_gate"] + 0.05]
    ok("content gate: no stable score exceeds relevance + 15", not gap, str(gap))
    ok("seniority: S10, S11, S12, H04 routed to Human review with a role_fit risk; no in-band candidate flagged",
       all(any(f["category"] == "role_fit" for f in st[s]["d39"]["risk_flags"]) and
           st[s]["d39"]["overall"]["recommendation"] == "Human review" for s in ("S10", "S11", "S12", "H04"))
       and not any(any(f["category"] == "role_fit" for f in r["d39"]["risk_flags"])
                   for s, r in st.items() if s not in ("S10", "S11", "S12", "H04")))
    ok("numbers: 90-day notice extracted for S10, S11 (spoken 'ninety') and H04 ('three months')",
       all(session_facts(st[s]["d37"]).get("notice_period_days") == 90 for s in ("S10", "S11", "H04")))
    ok("facts: S03 '8 years' vs 'my 6 years in marketing' is a within-interview conflict",
       bool(st["S03"]["d37"]["consistency_detail"]["conflicts"]))
    ok("tone: no conduct risk from 'constructive recovery' (S12)",
       not any(r["category"] == "conduct" for r in st["S12"]["d39"]["risk_flags"]))
    ok("policy: Day 37 and Day 39 differ only through a stated overlay reason",
       not [s for s, r in st.items() if AnomalyGuard().scan(r) and any(c == "A5" for c, _ in AnomalyGuard().scan(r))])
    ok("policy: a Hold is never turned into Advance or Extend",
       all(r["d39"]["overall"]["recommendation"] == "Hold - human decision" for r in st.values()
           if r["d37"]["recommendation"]["decision"] == "Hold - human decision"))
    ok("delivery note: S04 and H02 get 'content stronger than delivery'; fluent S01, S02 do not",
       all(any("stronger than delivery" in n for n in st[s]["d39"]["hr_performance"]["interviewer_notes"]) for s in ("S04", "H02"))
       and not any(any("stronger than delivery" in n for n in st[s]["d39"]["hr_performance"]["interviewer_notes"])
                   for s in ("S01", "S02")))
    fu = Stable(up.sut)
    p = d40.persona_by_id("S01")
    a = [t["template"] for t in fu.converse(p)[0]]
    b = [t["template"] for t in fu.converse(d40.transform(p, d40.inject_fillers, "f"))[0]]
    c = [t["template"] for t in fu.converse(d40.transform(p, asr_noise, "a"))[0]]
    ok("follow-up: fillers and ASR artefacts leave S01's interview plan unchanged", a == b == c)
    an = anomaly_scan(fast, d40.PERSONAS + HOLDOUT_PERSONAS)
    ok("anomaly guard: no anomaly in the stable pipeline (17 sessions)", an["total"] == 0, str(an["items"][:3]))
    an0 = anomaly_scan(base, d40.PERSONAS + HOLDOUT_PERSONAS)
    ok("anomaly guard: finds the Day 40 anomalies in the as-built pipeline (A4 S03, A6 S12, A8 S10)",
       {("S03", "A4"), ("S12", "A6"), ("S10", "A8")} <= {(i["session"], i["check"]) for i in an0["items"]})
    with override("scoring", {"content_gate": None}):
        off = Stable(up.sut).run(d40.persona_by_id("S03"))
        found = [c for c, _ in AnomalyGuard().scan(off)]
    ok("anomaly guard: works with the content gate switched off (A4 reported, no crash)",
       "A4" in found and CONFIG["scoring"]["content_gate"] == 15.0, str(found))
    rec = ab["S08"]
    rs = fast.rescore(rec)
    eng = make_refined_engine(up.mod["day37"])()
    solo = eng.score_candidate(fast.hr_candidate(d40.persona_by_id("S08"), rec["turns"], rec["d35"], rec["d36"]))
    ok("re-scoring: the stable pipeline scores an as-built recording (turns without a cleaned view)",
       isinstance(rs["d37"]["hr_score"], float) and 0 <= rs["d37"]["hr_score"] <= 100
       and rs["d39"]["overall"]["recommendation"] in CONFIG["decision"]["labels"])
    ok("refined engine: after the content gate the Day 37 decision is taken on the capped score",
       solo["content_gate"]["applied"] and solo["recommendation"]["decision"] ==
       DecisionPolicy.base(solo, eng.registry.get(solo["weight_profile"]["name"]).decision)["decision"])
    an34 = make_stable_followup(up.mod["day34"], cl)().analyzer
    turn = type("Turn", (), {"text": "Describe a time you worked closely with a team - what was your role, and what came of it?",
                             "turn_id": 1, "kind": "primary", "category": "teamwork_culture_fit",
                             "required": ["context", "action", "result"], "min_words": 40})()
    answer = "At my company I asked the two leads to test both options for a month, and service got better for every customer."
    with_syn = an34.analyze(turn, answer, set()).elements
    with override("scoring", {"element_synonyms": False}):
        without = an34.analyze(turn, answer, set()).elements
    ok("follow-up: the element_synonyms switch controls the Day 34 cues too ('got better' = result)",
       "result" in with_syn and "result" not in without)
    with override("scoring", {"evidence_prior": 50.0}):
        Accelerator.uninstall_all()
        slow = _fingerprint(_clean_run(Stable(up.sut, accelerate=False).run(d40.persona_by_id("S06"))))
        quick = _fingerprint(_clean_run(Stable(up.sut).run(d40.persona_by_id("S06"))))
    ok("evidence prior: live (incremental, cached) and end-of-interview scoring use the same prior", slow == quick)
    try:
        find_root(os.path.join(up.root, "no such folder"))
        bad_root = False
    except SetupError:
        bad_root = True
    ok("setup: a wrong --root is an error, not a silent fallback to another folder", bad_root)
    failed = [n for n, c in results if not c]
    if verbose:
        print(f"\n{len(results) - len(failed)}/{len(results)} self-tests passed")
    return not failed


def fmt(v):
    return "-" if v is None else (f"{v:.3g}" if isinstance(v, float) and abs(v) < 10 else str(v))


def render_summary(rep):
    orp = rep["optimization_report"]
    L = [f"Day 42 - Stable HR Interview AI  (engine {VERSION}, report {REPORT_SCHEMA_ID})",
         "Upstream: " + ", ".join(f"{k} {v['sha256'][:8]}" for k, v in rep["system"].items()), ""]
    for key in ("dev", "holdout", "all"):
        h = orp["headline"][key]
        L.append(f"{key.upper():8s} {'metric':22s} {'before':>9s} {'after':>9s}")
        for k in ("session_mae", "ccc", "pearson", "slope", "decision_d39_accuracy", "decision_d39_kappa",
                  "false_advance", "false_hold", "concern_recall", "concern_precision"):
            L.append(f"{'':8s} {k:22s} {fmt(h['before'][k]):>9s} {fmt(h['after'][k]):>9s}")
        L.append("")
    L.append(f"{'Session':8s}{'Manual':>7s} {'decision':13s}| {'before':>6s} {'decision':22s}| {'after':>6s} {'decision':22s}")
    for s in orp["sessions_before_after"]:
        L.append(f"{s['session']:8s}{s['manual']:7.1f} {s['manual_decision']:13s}| {s['before']['hr']:6.1f} "
                 f"{s['before']['decision']:22s}| {s['after']['hr']:6.1f} {s['after']['decision']:22s}")
    if "acceptance" in orp:
        st = orp["followup_stability"]
        L += ["", "Follow-up plan stability (similarity; identical plans):"]
        for k in ("paraphrase", "delivery", "framing"):
            b, a = st["before"]["summary"][k], st["after"]["summary"][k]
            L.append(f"  {k:10s} {b['mean_similarity']:.3f} ({b['identical']}/{b['cases']}) -> "
                     f"{a['mean_similarity']:.3f} ({a['identical']}/{a['cases']})")
        mt = orp["metamorphic"]
        L.append(f"Metamorphic tests passed: {mt['before']['passed']}/{mt['before']['total']} -> "
                 f"{mt['after']['passed']}/{mt['after']['total']}")
        an = orp["scoring_anomalies"]
        L.append(f"Scoring anomalies (17 sessions): {an['before']['total']} -> {an['after']['total']}  "
                 f"({', '.join(f'{k}:{v}' for k, v in an['before']['by_check'].items() if v)})")
        sp = orp["processing_speed"]
        for w, r in sp["ms_per_session"].items():
            L.append(f"Speed, {w.replace('_', ' ')} (ms/session): as built {r['as_built']['total']} total / "
                     f"{r['as_built']['time_to_report']} to report -> stable {r['stable']['total']} / "
                     f"{r['stable']['time_to_report']}")
        L.append(f"Outputs identical with and without acceleration: {sp['outputs_identical_with_and_without_acceleration']}")
        cu = orp["transcript_cleanup"]
        L.append(f"Transcript cleanup tests: {cu['passed']}/{cu['total']}; words verbatim {cu['words_verbatim']} -> "
                 f"content view {cu['words_content_view']}")
        L += ["", "Release gate:"] + [f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['gate']}: {g['value']}"
                                     for g in orp["acceptance"]["gates"]]
    L += ["", rep["verdict"]]
    return "\n".join(L)


def render_session(up, sid):
    d40 = up.d40
    AsBuilt, Stable = make_pipelines(up)
    persona = next((p for p in d40.PERSONAS + HOLDOUT_PERSONAS if p["session"] == sid), None)
    if persona is None:
        raise SetupError(f"unknown session {sid}")
    a, b = AsBuilt(up.sut).run(persona), Stable(up.sut).run(persona)
    ra, rb = d40.build_record(a), d40.build_record(b)
    L = [f"{sid} - {persona['variant']} ({persona['role']['title']})",
         f"  as built: HR {ra['ai']['hr_score']} {ra['ai']['band']}, {ra['ai']['recommendation_d39']}, concerns {ra['ai']['concerns']}",
         f"  stable:   HR {rb['ai']['hr_score']} {rb['ai']['band']}, {rb['ai']['recommendation_d39']}, concerns {rb['ai']['concerns']}",
         f"  manual:   {rb['manual']['overall_score']} {rb['manual']['band']}, {rb['manual']['decision']}, concerns {rb['manual']['concerns']}",
         "  reasons:  " + " | ".join(rb["ai"]["d39"]["reasons"]), "",
         f"  {'id':4s} {'template':9s} {'rel before':>10s} {'rel after':>9s} {'manual':>6s}  cleanup"]
    # 'before' is shown only where the as-built interview asked the same question at the same turn;
    # elsewhere the two plans differ and the answers are not comparable ('-')
    before = {t["id"]: t for t in ra["transcript"]}
    for t in rb["transcript"]:
        cleanup = next(x["cleanup_ops"] for x in b["turns"] if x["id"] == t["id"])
        tb = before.get(t["id"])
        rel_before = tb["ai"]["relevance"] if tb and tb["template"] == t["template"] else None
        L.append(f"  {t['id']:4s} {t['template']:9s} {fmt(rel_before):>10s} {fmt(t['ai']['relevance']):>9s} "
                 f"{fmt(t['manual'] and t['manual']['relevance']):>6s}  {cleanup}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 42 - Stable HR Interview AI (optimisation and stability)")
    ap.add_argument("--root", help="project folder (interview_ai/ holds Day 34 ... Day 40)")
    ap.add_argument("--json", default=None, help="output file (default: optimization_report.json next to this file)")
    ap.add_argument("--quick", action="store_true", help="accuracy before/after only")
    ap.add_argument("--session", help="one session, as built vs stable")
    ap.add_argument("--clean", help="print the delivery and content views of a transcript")
    ap.add_argument("--benchmark", action="store_true", help="processing-speed benchmark only")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit 1 if a release gate fails")
    args = ap.parse_args(argv)
    if args.clean is not None:                  # an empty transcript is still a request to clean
        cl = TranscriptCleaner()
        d, c = cl.delivery(args.clean), cl.content(args.clean)
        print(f"delivery view: {d.text}\ncontent view:  {c.text}\noperations:    {c.ops}")
        return 0
    path = os.path.abspath(args.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_42"),
                                                     "optimization_report.json"))
    try:
        up = Upstream(args.root)
        if not (args.selftest or args.session or args.benchmark):
            os.makedirs(os.path.dirname(path), exist_ok=True)     # fail before the run, not after it
            if os.path.isdir(path):
                raise SetupError(f"--json {path!r} is a folder, not a file")
    except (SetupError, ImportError, OSError) as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2
    if args.selftest:
        return 0 if selftest(up) else 1
    if args.session:
        try:
            print(render_session(up, args.session))
        except SetupError as e:
            known = ", ".join(p["session"] for p in up.d40.PERSONAS + HOLDOUT_PERSONAS)
            print(f"setup error: {e} (known sessions: {known})", file=sys.stderr)
            return 2
        return 0
    if args.benchmark:
        AsBuilt, Stable = make_pipelines(up)
        print(json.dumps(benchmark(up, AsBuilt, Stable, up.d40.PERSONAS), indent=1))
        return 0
    out = run_all(up, quick=args.quick)
    rep = build_report(up, out)
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, ensure_ascii=False)
    except OSError as e:
        print(f"could not write {path}: {e}", file=sys.stderr)
        return 2
    print(render_summary(rep))
    print(f"\nJSON report written to {path}" + (f" ({out['elapsed_sec']} s)" if "elapsed_sec" in out else ""))
    if args.strict and "acceptance" in rep["optimization_report"]:
        acc = rep["optimization_report"]["acceptance"]
        return 0 if acc["passed"] == acc["total"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

