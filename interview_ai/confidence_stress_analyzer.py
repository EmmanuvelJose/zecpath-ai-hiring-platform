"""
Day 36 - Confidence & Stress Indicators
=======================================
Single-file module covering the three Day 36 deliverables:

  1) Confidence analyzer module    -> BehavioralAnalyzer (+ HesitationDetector,
       ContradictionDetector, StressAnalyzer): long pauses from word timings,
       repeated words, uncertainty phrases, contradiction patterns, stress
       indicators and one 0-100 behavioral confidence score per answer and candidate
  2) Sentiment scoring engine      -> SentimentEngine: lexicon + negation +
       intensity + contrast weighting + question-topic neutralisation, with
       per-target tone (self / team / others) and tone flags
  3) Behavioral signal logic       -> SIGNAL_CATALOGUE (machine-readable), the
       formula in each method docstring, and the Day 36 Word report

What this is NOT: it does not detect emotions, lies or personality. Every signal
is an observable property of the words and their timing (a 2.8 s pause, the
phrase "I'm not sure", "five years" vs "three years"), stored with its evidence
so a person can check it. Stress is measured as a CHANGE against the candidate's
own baseline, never against an absolute norm, so a slow or deliberate speaker is
not scored as stressed. Contradictions are follow-up questions, not accusations.

Pure standard library. matplotlib is only needed for --figures.

Usage
-----
  python confidence_stress_analyzer.py                    # demo, prints reports
  python confidence_stress_analyzer.py --json out.json    # also save JSON
  python confidence_stress_analyzer.py --figures figs/    # also save the charts
  python confidence_stress_analyzer.py --audit            # fairness counterfactual audit
  python confidence_stress_analyzer.py --selftest         # run the built-in checks
  python confidence_stress_analyzer.py --input data.json  # your own data
  python confidence_stress_analyzer.py --no-normalize     # naive baseline scores

Input JSON format (list of candidates):
  [{"candidate": "CAND-1", "label": "optional", "responses": [
       {"id": "Q1", "question": "...", "question_type": "teamwork_culture_fit",
        "text": "...", "latency_sec": 1.4, "duration_sec": 31.0,
        "transcript_style": "verbatim",
        "words": [{"w": "I", "start": 1.40, "end": 1.52}, ...]}]}]
  Only "id" and "text" are required. "words" are ASR word timings (seconds from
  the end of the question); without them, long pauses come from [pause] /
  [pause 2.5s] markers in the text. question_type is one of self_introduction,
  career_journey, strengths_weaknesses, teamwork_culture_fit, career_goals,
  availability_commitment, technical, general. Anything else is rejected with a
  message naming the candidate and response. An answer with no words is not
  scored ("Not assessable") and is left out of the candidate's score.

Exit codes: 0 success, 1 a self-test failed, 2 bad input / output path / no matplotlib.
Requires Python 3.14 (annotations are evaluated lazily, so no __future__ import is needed).
"""
import argparse
import json
import math
import random
import re
import statistics
import sys
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Optional

VERSION = "1.0.1"

# ==========================================================================
# CONFIGURATION  (every tunable constant lives here)
# ==========================================================================
COMPONENTS = ["assertiveness", "fluency", "composure", "consistency", "readiness"]
WEIGHTS = {                       # must sum to 1.0
    "assertiveness": 0.30,        # certainty and concrete actions vs uncertainty phrases
    "fluency": 0.25,              # hesitation events: fillers, repeats, repairs, long pauses
    "composure": 0.20,            # 100 - stress index
    "consistency": 0.15,          # contradiction patterns
    "readiness": 0.10,            # response latency
}
PACE_WEIGHT = 0.10                # naive baseline only (pace_neutral off): speaking speed scored
BANDS = [(75, "High"), (55, "Moderate"), (40, "Low"), (0, "Very low")]
STRESS_BANDS = [(55, "Elevated"), (30, "Moderate"), (0, "Low")]
NOT_ASSESSABLE = "Not assessable"

# -- pauses and latency ------------------------------------------------------
NORMAL_GAP_MAX = 0.25        # gaps shorter than this are ordinary word transitions, not pauses
LONG_PAUSE_MIN = 2.0         # a long pause is never shorter than this (seconds)
LONG_PAUSE_REL = 2.0         # ... and at least 2 x the candidate's typical pause in that position
BOUNDARY_WEIGHT = 0.5        # a long pause at a sentence end counts half
LATENCY_MIN, LATENCY_REL, LATENCY_SLOPE = 3.0, 2.0, 12.0   # s; x own median; points per extra second

# -- component curves --------------------------------------------------------
HES_FREE, HES_SLOPE = 1.0, 8.0               # hesitation events / 100 words free; points per extra
ASSERT_BASE, CERT_GAIN, HEDGE_LOSS = 60.0, 8.0, 12.0     # 60 + 8 x certainty - 12 x uncertainty (per 100 w)
CONTRA_PENALTY = {"high": 30.0, "medium": 18.0, "low": 6.0}

# -- stress --------------------------------------------------------------------
STRESS_WEIGHTS = {"verbal": 0.35, "repairs": 0.15, "elevation": 0.25, "rate_shift": 0.15, "truncation": 0.10}
VERBAL_PER_STATEMENT = 50.0                   # two present-tense stress statements -> 100
REPAIR_LO, REPAIR_HI = 0.5, 4.0               # self-repairs / 100 words        -> 0 .. 100
ELEV_LO, ELEV_HI = 1.0, 3.0                   # robust z vs own baseline          -> 0 .. 100
RATE_LO, RATE_HI = 0.15, 0.45                 # |wpm - own median| / own median   -> 0 .. 100
TRUNC_LO, TRUNC_HI = 0.3, 0.7                 # 1 - words / own median words      -> 0 .. 100
Z_SCALE_FLOOR = 0.75                          # smallest spread used for the robust z
MIN_BASELINE_ANSWERS = 3
BASELINE_MIN_WORDS = 15
NAIVE_NORMS = {"hesitation_rate": 3.0, "hesitation_scale": 1.5, "wpm": 150.0, "words": 60.0}

# -- sentiment -----------------------------------------------------------------
SENT_ALPHA = 15.0                             # compound = S / sqrt(S^2 + 15)
SENT_POS, SENT_NEG = 0.20, -0.20
NEGATION_FACTOR = -0.74
NEGATION_SCOPE = 3                            # tokens after a negator
CONTRAST_BEFORE, CONTRAST_AFTER = 0.5, 1.5    # clause weights around "but" / "however" / "yet"
TARGET_WINDOW = 3                             # tokens searched for the target of a sentiment word
OTHERS_NEG_FLAG = -2.5                        # summed valence toward others that raises the flag
SELF_NEG_FLAG = -4.0

# -- reliability ---------------------------------------------------------------
PRIOR = 60.0                 # neutral score short answers are pulled toward
N_FULL = 40                  # words needed for full evidence
REVIEW_MIN_WORDS = 90

QUESTION_TYPES = ("self_introduction", "career_journey", "strengths_weaknesses", "teamwork_culture_fit",
                  "career_goals", "availability_commitment", "technical", "general")
TRANSCRIPT_STYLES = ("verbatim", "clean")

# Words a question type ASKS the candidate to talk about: in that context they
# describe the topic, not the candidate's mood, so they carry no sentiment.
TOPIC_TERMS = {
    "strengths_weaknesses": "weakness weaknesses mistake mistakes failure failures failed fail struggle struggled "
                            "difficult problem problems wrong",
    "teamwork_culture_fit": "conflict conflicts disagree disagreed disagreement argument tension difficult problem "
                            "problems issue issues pressure",
    "career_journey": "left quit leave leaving layoff redundancy gap setback",
    "career_goals": "leave leaving left quit",
    "technical": "bug bugs error errors failure failed crash outage incident issue issues problem problems leak "
                 "bottleneck slow",
    "availability_commitment": "delay notice",
    "self_introduction": "",
    "general": "",
}


@dataclass(frozen=True)
class NormConfig:
    """One switch per fairness layer (all ON by default)."""
    relative_pause_threshold: bool = True   # long pause = max(2 s, 2 x own typical pause there), not a fixed 2 s
    baseline_relative_stress: bool = True   # stress = change vs own baseline, not the absolute level
    pace_neutral: bool = True               # speaking speed itself is never scored
    ownership_neutral: bool = True          # "we did" counts like "I did"; we/I ratio is not scored
    topic_neutral_sentiment: bool = True    # words the question asks about carry no sentiment
    transcript_aware: bool = True           # clean ASR transcripts: fillers/repeats not assessable
    reliability_shrinkage: bool = True      # short answers pulled toward PRIOR

    @classmethod
    def naive(cls) -> "NormConfig":
        return cls(**{f.name: False for f in fields(cls)})


# ==========================================================================
# SMALL UTILITIES
# ==========================================================================
def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def lin(x: float, lo: float, hi: float) -> float:
    """Linear map of [lo, hi] onto [0, 100], clamped."""
    return clamp((x - lo) / (hi - lo) * 100.0)


def _weighted(parts: dict, weights: dict) -> Optional[float]:
    """Weighted mean over the parts that are not None (weights renormalised)."""
    live = {k: w for k, w in weights.items() if parts.get(k) is not None}
    if not live:
        return None
    return sum(parts[k] * w for k, w in live.items()) / sum(live.values())


def _band(score: Optional[float], bands=BANDS) -> str:
    if score is None:
        return NOT_ASSESSABLE
    return next(name for cut, name in bands if score >= cut)


def _stem(word: str) -> str:
    w = word.lower().strip("'")
    for suf in ("ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def _median(values: list) -> Optional[float]:
    return statistics.median(values) if values else None


def _duplicates(values: list) -> list:
    """Values that occur more than once, sorted."""
    return sorted({v for v in values if values.count(v) > 1})


def _optional_number(value, what: str, *, low: Optional[float] = None, above: Optional[float] = None,
                     high: Optional[float] = None) -> Optional[float]:
    """None stays None; anything else must be a finite number inside the range."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    if above is not None and value <= above:
        raise ValueError(f"{what} must be greater than {above:g}, got {value:g}")
    if low is not None and value < low:
        raise ValueError(f"{what} must be at least {low:g}, got {value:g}")
    if high is not None and value > high:
        raise ValueError(f"{what} must be at most {high:g}, got {value:g}")
    return value


# ==========================================================================
# DATA MODEL
# ==========================================================================
@dataclass
class Word:
    w: str
    start: float
    end: float


@dataclass
class Response:
    id: str
    text: str
    question: str = ""
    question_type: str = "general"
    words: Optional[list] = None                 # ASR word timings: [{"w", "start", "end"}, ...]
    latency_sec: Optional[float] = None          # silence between question end and first word
    duration_sec: Optional[float] = None
    transcript_style: str = "verbatim"           # verbatim | clean

    def __post_init__(self) -> None:
        """Validate and normalise every field, so bad input fails here with a clear message."""
        if self.id is None or isinstance(self.id, bool) or not str(self.id).strip():
            raise ValueError(f"response 'id' must be a non-empty string or number, got {self.id!r}")
        self.id = str(self.id)
        where = f"response {self.id}"
        if self.text is None:
            self.text = ""
        if not isinstance(self.text, str):
            raise TypeError(f"{where}: 'text' must be a string, got {type(self.text).__name__}")
        self.question = "" if self.question is None else str(self.question)
        qtype = str(self.question_type or "general").strip().lower().replace("-", "_").replace(" ", "_")
        if qtype not in QUESTION_TYPES:
            raise ValueError(f"{where}: unknown question_type {self.question_type!r} "
                             f"(use one of: {', '.join(QUESTION_TYPES)})")
        self.question_type = qtype
        style = str(self.transcript_style or "verbatim").strip().lower()
        if style not in TRANSCRIPT_STYLES:
            raise ValueError(f"{where}: transcript_style must be one of {TRANSCRIPT_STYLES}, got {self.transcript_style!r}")
        self.transcript_style = style
        self.latency_sec = _optional_number(self.latency_sec, f"{where}: latency_sec", low=0.0)
        self.duration_sec = _optional_number(self.duration_sec, f"{where}: duration_sec", above=0.0)
        self.words = self._parse_words(self.words, where)
        if not self.text.strip() and self.words:
            self.text = " ".join(w.w for w in self.words)

    @staticmethod
    def _parse_words(words, where: str) -> Optional[list]:
        if words is None:
            return None
        if not isinstance(words, list):
            raise TypeError(f"{where}: 'words' must be a list of {{w, start, end}} objects")
        out, last_start = [], -1.0
        for k, item in enumerate(words, 1):
            if isinstance(item, Word):
                item = asdict(item)
            if not isinstance(item, dict):
                raise TypeError(f"{where}: word #{k} must be an object with w, start, end")
            token = item.get("w", item.get("word"))
            if not isinstance(token, str) or not token.strip():
                raise ValueError(f"{where}: word #{k} needs a non-empty 'w'")
            start = _optional_number(item.get("start"), f"{where}: word #{k} start", low=0.0)
            end = _optional_number(item.get("end"), f"{where}: word #{k} end", low=0.0)
            if start is None or end is None:
                raise ValueError(f"{where}: word #{k} needs numeric 'start' and 'end'")
            if end < start:
                raise ValueError(f"{where}: word #{k} ends ({end:g}) before it starts ({start:g})")
            if start < last_start:
                raise ValueError(f"{where}: word #{k} starts before the previous word (timings must be in order)")
            last_start = start
            out.append(Word(token.strip(), start, end))
        return out or None


# ==========================================================================
# TRANSCRIPT PRE-PROCESSING
# ==========================================================================
_TS_RE = re.compile(r"\[\d{1,2}:\d{2}(?::\d{2})?\]|\(\d{1,2}:\d{2}\)")
# a turn by the interviewer runs to the next candidate label or the end of the line, so a
# one-line "Interviewer: ... Candidate: ..." transcript keeps the candidate's words
_CANDIDATE_LABEL = r"\b(?:candidate|speaker[ \t]*\d*)[ \t]*:"
_OTHER_SPEAKER_RE = re.compile(r"(?:^[ \t]*(?:interviewer|recruiter|ai)|\b(?:interviewer|recruiter))[ \t]*:.*?"
                               r"(?=" + _CANDIDATE_LABEL + r"|$)", re.I | re.M)
_SPK_RE = re.compile(_CANDIDATE_LABEL + r"[ \t]*", re.I)
_GAP_RE = re.compile(r"\[(?:inaudible|unclear|crosstalk|noise)[^\]]*\]", re.I)
_PAUSE_MARK_RE = re.compile(r"\[(?:long\s+)?(?:pause|silence)(?:\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?)?\]", re.I)
_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*(?:'[a-z]+)*")
_TITLE_ABBR_RE = re.compile(r"\b(mr|mrs|ms|dr|prof|sr|jr|st|vs|approx|dept|inc|ltd|corp)\.(?=\s)", re.I)
_LETTER_ABBR_RE = re.compile(r"\b([a-z])\.([a-z])\.(?:([a-z])\.)?", re.I)
_ETC_RE = re.compile(r"\b([Ee]tc)\.(?=\s*(?:,|[a-z]))")


@dataclass
class Transcript:
    text: str             # normalised text, [..] markers kept
    body: str             # without markers
    low: str
    sentences: list
    tokens: list
    marker_pauses: list   # one entry per [pause] marker: seconds, or None when not stated
    inaudible: int

    @staticmethod
    def build(raw: str) -> "Transcript":
        t = raw.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
        t = _TS_RE.sub(" ", t)
        t = _SPK_RE.sub(" ", _OTHER_SPEAKER_RE.sub(" ", t))    # score only the candidate's own words
        inaudible = len(_GAP_RE.findall(t))
        t = _GAP_RE.sub(" ", t)
        t = _LETTER_ABBR_RE.sub(lambda m: "".join(g for g in m.groups() if g), t)
        t = _TITLE_ABBR_RE.sub(r"\1", t)
        t = _ETC_RE.sub(r"\1", t)
        t = re.sub(r"\s+", " ", t).strip()
        marker_pauses = [float(m.group(1)) if m.group(1) else None for m in _PAUSE_MARK_RE.finditer(t)]
        body = re.sub(r"\s+", " ", _BRACKET_RE.sub(" ", t)).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
        return Transcript(t, body, body.lower(), sentences, _TOKEN_RE.findall(body.lower()), marker_pauses, inaudible)


def find_phrases(text_lower: str, patterns: list) -> list:
    """All non-overlapping matches of (label, weight, compiled regex) patterns,
    longest match first at each position. -> [{label, weight, text, start, end}]"""
    hits = []
    for label, weight, rx in patterns:
        for m in rx.finditer(text_lower):
            frag = m.group(0)
            lead = len(frag) - len(frag.lstrip(",.;:!? "))
            hits.append({"label": label, "weight": weight, "text": frag.strip(" ,.;:!?"),
                         "start": m.start() + lead, "end": m.end()})
    hits.sort(key=lambda h: (h["start"], -(h["end"] - h["start"])))
    out, last_end = [], -1
    for h in hits:
        if h["start"] >= last_end and h["text"]:
            out.append(h)
            last_end = h["end"]
    return out


def _rx(p: str) -> re.Pattern:
    return re.compile(p)


# ==========================================================================
# LEXICONS - HESITATION, CERTAINTY, STRESS
# ==========================================================================
# Uncertainty phrases, weighted: strong hedges (1.0) express real doubt, mild
# ones (0.5) are ordinary opinion framing ("I think the key lesson was ...").
UNCERTAINTY = [
    ("not_sure", 1.0, _rx(r"\b(?:i'm|i am)?\s*not (?:really |entirely |completely |quite |100% )?(?:sure|certain)\b")),
    ("dont_know", 1.0, _rx(r"\bi (?:do not|don't) (?:really )?know\b|\bno idea\b")),
    ("guess", 1.0, _rx(r"\bi guess\b|\bi suppose\b")),
    ("maybe", 1.0, _rx(r"\bmaybe\b")),
    ("vague_tail", 1.0, _rx(r"\bor something(?: like that)?\b|\bsomething like that\b")),
    ("memory", 1.0, _rx(r"\bi (?:can't|cannot|don't) (?:really )?remember\b|\bif i remember (?:correctly|right)\b")),
    ("hard_to_say", 1.0, _rx(r"\bhard to say\b")),
    # "kind of" hedges only after a subject or verb ("I kind of waited", "it was kind of
    # hard"); after a determiner or adjective it is a noun ("a new kind of problem")
    ("kind_of", 1.0, _rx(r"(?:^|(?<=[,.;] )|(?<=\bi )|(?<=\bwe )|(?<=\byou )|(?<=\bthey )|(?<=\bhe )|(?<=\bshe )"
                          r"|(?<=\bit )|(?<=\bwas )|(?<=\bis )|(?<=\bwere )|(?<=\bare )|(?<='s )|(?<='m )|(?<='re )"
                          r"|(?<=\bjust )|(?<=\bbe )|(?<=\bbeen )|(?<=\bfelt )|(?<=\bfeel )|(?<=\bgot ))"
                          r"(?:kind|sort) of\b")),
    ("i_think", 0.5, _rx(r"\b(?:i|we) think\b|\b(?:i|we) believe\b|\bi feel like\b|\bi would say\b")),
    ("probably", 0.5, _rx(r"\bprobably\b|\bpossibly\b|\bperhaps\b|\bmight\b|\bhopefully\b|\bsomewhat\b|"
                          r"\bmore or less\b|\bit depends\b")),
]
# Certainty markers and concrete actions ("we" actions count the same as "I" ones
# when ownership_neutral is on - collective phrasing is a style, not doubt).
CERTAINTY = [("certainty", 1.0, _rx(r"\bdefinitely\b|\bcertainly\b|\babsolutely\b|\bwithout (?:a|any) doubt\b|"
                                    r"\bno doubt\b|\bfor sure\b|\b(?:i'm|i am) (?:sure|certain|confident)\b|"
                                    r"\bi know (?:that|for a fact)\b"))]
_ACTIONS = (r"(?:personally\s+)?(?:led|built|designed|decided|delivered|owned|drove|launched|created|implemented|"
            r"proposed|resolved|fixed|negotiated|mentored|automated|reduced|increased|improved|introduced|set up|"
            r"took ownership|was responsible|were responsible|initiated|organi[sz]ed|coordinated|wrote|shipped|"
            r"achieved|defined|added|tracked|split|suggested|compared|agreed|brought|sent|caught|used|approved)")
ACTION_I = ("action", 1.0, _rx(r"\bi\s+" + _ACTIONS + r"\b"))
ACTION_ANY = ("action", 1.0, _rx(r"\b(?:i|we)\s+" + _ACTIONS + r"\b"))

# Hesitation events
FILLERS = [("sound", 1.0, _rx(r"(?<!\d )\b(?:um+|uh+|erm+|er+|ah+|hm+|mm+)\b")),
           ("stall", 1.0, _rx(r"\blet me think\b|\bhow do i say\b|\bhow should i put it\b|"
                              r"\bwhat do you call (?:it|that|this)\b|\bi don't know how to say\b"))]
REPEAT_RE = re.compile(r"\b([a-z']+)(?:\.\.\.|…|,)?\s+\1\b")
REPEAT_IGNORE = {"that", "had", "is", "very", "really", "no", "yes", "many", "far", "bye", "so", "well"}
RESTART_RE = re.compile(r"\b([a-z']+ [a-z']+)(?:\.\.\.|…|,)?\s+\1\b")      # "I was, I was"
REPAIRS = [("cut_word", 1.0, _rx(r"\b[a-z]+-(?=\s|$)")),
           ("repair", 1.0, _rx(r"(?:^|[,.;]\s*)(?:i mean|or rather|let me rephrase|let me start again|"
                               r"let me start over|what i meant(?: was| is)?|no wait|actually no)\s*[,.]"))]
TRAIL_RE = re.compile(r"\w\s*(?:\.\.\.|…)\s+\w")                                 # trailing off mid-answer

# Present-tense stress statements. Past narratives ("I was nervous before my
# first demo, so I rehearsed") describe a story, not the candidate's state now.
STRESS_PHRASES = [
    ("state", 1.0, _rx(r"\b(?:i'm|i am|i feel) (?:a bit |a little |really |very |so |quite )?"
                       r"(?:nervous|anxious|stressed|overwhelmed|flustered)\b")),
    ("blank", 1.0, _rx(r"\bmy mind (?:just )?(?:went|is|has gone) blank\b|\b(?:i'm|i am) blanking\b|"
                       r"\bi (?:lost|have lost) my train of thought\b|\bi forgot what i was (?:saying|going to say)\b")),
    ("apology", 1.0, _rx(r"(?:^|[.,;!?]\s*)sorry\s*[,.!]|\b(?:i'm|i am) (?:so )?sorry\b(?! to hear)|"
                         r"\bmy apologies\b")),
    ("time", 1.0, _rx(r"\bgive me a (?:second|sec|moment|minute)\b|\blet me (?:start again|start over)\b")),
]


# ==========================================================================
# LEXICONS - SENTIMENT
# ==========================================================================
POSITIVE = {
    "great": 3, "excellent": 3, "outstanding": 3, "amazing": 3, "fantastic": 3, "love": 3, "loved": 3,
    "passionate": 3, "thrilled": 2.8, "excited": 2.5, "exciting": 2.5, "proud": 2.5, "success": 2.5,
    "successful": 2.5, "successfully": 2.5, "best": 2.5, "rewarding": 2.3, "happy": 2.3, "enjoy": 2.2,
    "enjoyed": 2.2, "grateful": 2.2, "achieved": 2.2, "won": 2.2, "motivated": 2.2, "improved": 2.0,
    "confident": 2.0, "supportive": 2.0, "appreciated": 2.0, "promoted": 2.0, "innovative": 2.0,
    "thrive": 2.0, "glad": 2.0, "fortunate": 2.0, "fun": 2.0, "valuable": 1.9, "good": 1.9,
    "positive": 1.8, "reliable": 1.8, "delivered": 1.8, "solved": 1.8, "strong": 1.8, "helpful": 1.8,
    "recognized": 1.8, "recognised": 1.8, "eager": 1.8, "committed": 1.8, "interesting": 1.7,
    "efficient": 1.7, "growth": 1.6, "helped": 1.6, "resolved": 1.6, "improve": 1.6, "respected": 1.6,
    "learned": 1.5, "learnt": 1.5, "opportunity": 1.5, "opportunities": 1.5, "collaborative": 1.5,
    "trust": 1.5, "respect": 1.5, "benefit": 1.5, "nice": 1.5, "smooth": 1.4, "comfortable": 1.4,
    "better": 1.3, "impact": 1.3, "calm": 1.3, "fair": 1.2, "easy": 1.2, "respects": 1.5,
}
NEGATIVE = {
    "hate": -3, "hated": -3, "terrible": -3, "awful": -3, "horrible": -3, "worst": -3, "disaster": -3,
    "toxic": -2.8, "incompetent": -2.8, "useless": -2.5, "failed": -2.5, "failure": -2.5, "fired": -2.5,
    "angry": -2.5, "frustrated": -2.3, "frustrating": -2.3, "unhappy": -2.3, "blamed": -2.2, "blame": -2.2,
    "unfair": -2.2, "disappointed": -2.0, "disappointing": -2.0, "stressful": -2.0, "overwhelmed": -2.0,
    "afraid": -2.0, "fear": -2.0, "boring": -2.0, "bad": -2.0, "poor": -2.0, "dislike": -2.0,
    "exhausting": -2.0, "exhausted": -2.0, "mistake": -1.8, "mistakes": -1.8, "stress": -1.8,
    "anxious": -1.8, "worried": -1.8, "struggle": -1.8, "struggled": -1.9, "complain": -1.8,
    "complained": -1.8, "weak": -1.8, "regret": -1.8, "micromanaged": -1.8, "chaotic": -1.8,
    "conflict": -1.7, "wrong": -1.7, "unable": -1.7, "nervous": -1.6, "uncomfortable": -1.6, "quit": -1.6,
    "confused": -1.5, "confusing": -1.5, "difficult": -1.5, "unfortunately": -1.5, "tired": -1.5,
    "painful": -1.8, "lack": -1.4, "lacked": -1.4, "problem": -1.3, "problems": -1.3, "delayed": -1.3,
    "delay": -1.2, "hard": -1.1, "pressure": -1.0, "sorry": -1.0, "slow": -1.0, "issue": -0.8, "issues": -0.8,
}
LEXICON = {**POSITIVE, **NEGATIVE}
NEGATORS = {"not", "no", "never", "without", "hardly", "neither", "nor", "cannot", "none", "nobody", "nothing"}
INTENSIFIERS = {"very": 1.3, "really": 1.25, "extremely": 1.5, "highly": 1.3, "incredibly": 1.5, "so": 1.15,
                "truly": 1.3, "quite": 1.1, "absolutely": 1.4, "super": 1.3}
DIMINISHERS = {"slightly": 0.6, "somewhat": 0.7, "barely": 0.5, "little": 0.7, "bit": 0.7}
CONTRAST_WORDS = {"but", "however", "yet"}
TARGET_WORDS = {
    "self": {"i", "i'm", "i've", "i'd", "i'll", "me", "my", "myself"},
    "team": {"we", "we're", "we've", "we'd", "our", "us", "ours", "team"},
    "others": {"he", "she", "they", "them", "their", "his", "her", "manager", "boss", "colleague", "colleagues",
               "management", "company", "employer", "client", "clients", "lead", "leads", "supervisor",
               "teammate", "teammates", "coworker", "coworkers", "vendor", "director", "leadership", "hr"},
}
BLAME_RE = re.compile(r"\b(?:their|his|her|(?:my|the) (?:manager|boss|lead|director|client|company|vendor)'s) fault\b|"
                      r"\b(?:they|he|she|management|my manager|my boss|the client) (?:always |kept )?blam(?:ed|ing)\b|"
                      r"\bnot my fault\b")
LEARNING_RE = re.compile(r"\blearn(?:ed|t)?\b|\blesson\b|\bsince then\b|\bnow i\b|\bnext time\b|\bimprove[ds]?\b|"
                         r"\bwould do differently\b")


# ==========================================================================
# 1a) HESITATION DETECTOR
# ==========================================================================
def word_gaps(words: Optional[list]) -> list:
    """[(gap_seconds, previous_word, next_word)] between consecutive timed words."""
    if not words:
        return []
    return [(max(0.0, b.start - a.end), a.w, b.w) for a, b in zip(words, words[1:])]


def _is_boundary(word: str) -> bool:
    return word.rstrip()[-1:] in ".!?"


def typical_pauses(gaps: list) -> dict:
    """The speaker's own pausing style, per position: median pause (gap >= 0.25 s)
    after a sentence end, and median pause inside a clause. A slow, deliberate
    speaker who always rests 1.5 s between sentences has a high sentence-end
    baseline; a hesitation shows up as a pause far beyond it."""
    out = {}
    for pos, pick in (("sentence_end", True), ("mid_clause", False)):
        out[pos] = _median([g for g, prev, _ in gaps if g >= NORMAL_GAP_MAX and _is_boundary(prev) == pick])
    return out


def long_pause_threshold(typ: Optional[float], cfg: NormConfig) -> float:
    """T = max(2.0 s, 2 x the typical pause in that position); a fixed 2.0 s in the naive baseline."""
    if cfg.relative_pause_threshold and typ is not None:
        return max(LONG_PAUSE_MIN, LONG_PAUSE_REL * typ)
    return LONG_PAUSE_MIN


class HesitationDetector:
    """Hesitation patterns in one answer: long pauses, repeated words, uncertainty
    phrases, fillers, self-repairs. All rates are per 100 words so long answers are
    not penalised for being long."""

    def __init__(self, cfg: NormConfig):
        self.cfg = cfg

    def analyze(self, tr: Transcript, r: Response, thresholds: dict) -> dict:
        """thresholds: {"sentence_end": seconds, "mid_clause": seconds} (see typical_pauses)."""
        low_text = tr.text.lower()
        n = len(tr.tokens)
        clean = self.cfg.transcript_aware and r.transcript_style == "clean"
        # -- long pauses: from word timings when present, else from [pause] markers
        long_pauses = []
        if r.words:
            for g, prev, nxt in word_gaps(r.words):
                boundary = _is_boundary(prev)
                if g >= thresholds["sentence_end" if boundary else "mid_clause"]:
                    long_pauses.append({"seconds": round(g, 2), "after": prev, "before": nxt,
                                        "position": "sentence end" if boundary else "mid-clause",
                                        "weight": BOUNDARY_WEIGHT if boundary else 1.0})
            source = "word timings"
        else:
            for sec in tr.marker_pauses:
                if sec is None or sec >= thresholds["mid_clause"]:
                    long_pauses.append({"seconds": sec, "after": None, "before": None,
                                        "position": "marker", "weight": 1.0})
            source = "text markers" if tr.marker_pauses else "none"
        # -- lexical hesitation (not observable in a clean transcript)
        fillers = [] if clean else find_phrases(low_text, FILLERS)
        repeat_m = [] if clean else [m for m in REPEAT_RE.finditer(tr.low) if m.group(1) not in REPEAT_IGNORE]
        restart_m = [] if clean else list(RESTART_RE.finditer(tr.low))
        repeats, restarts = [m.group(0) for m in repeat_m], [m.group(0) for m in restart_m]
        repairs = find_phrases(low_text, REPAIRS)
        # an ellipsis inside a repeat ("a... a project") is already counted as that repeat
        counted = [m.span() for m in repeat_m + restart_m]
        trailing = 0 if clean else sum(1 for m in TRAIL_RE.finditer(tr.low)
                                       if not any(s <= m.start() < e for s, e in counted))
        weighted_pauses = sum(p["weight"] for p in long_pauses)
        events = len(fillers) + len(repeats) + len(restarts) + len(repairs) + 0.5 * trailing + weighted_pauses
        uncertainty = find_phrases(tr.low, UNCERTAINTY)
        certainty = find_phrases(tr.low, CERTAINTY + [ACTION_ANY if self.cfg.ownership_neutral else ACTION_I])
        i_count = sum(t in TARGET_WORDS["self"] for t in tr.tokens)
        we_count = sum(t in TARGET_WORDS["team"] and t != "team" for t in tr.tokens)
        per100 = 100.0 / max(n, 1)
        gaps = word_gaps(r.words)
        return {
            "words": n,
            "pause_source": source,
            "long_pause_threshold_sec": {k: round(v, 2) for k, v in thresholds.items()},
            "long_pauses": long_pauses,
            "weighted_long_pauses": round(weighted_pauses, 2),
            "longest_pause_sec": round(max(g for g, _, _ in gaps), 2) if gaps else None,
            "fillers": [h["text"] for h in fillers],
            "repeated_words": repeats,
            "phrase_restarts": restarts,
            "self_repairs": [h["text"] for h in repairs],
            "trailing_off": trailing,
            "hesitation_events": round(events, 2),
            "hesitation_per_100w": round(events * per100, 2),
            "uncertainty_phrases": [{"text": h["text"], "weight": h["weight"]} for h in uncertainty],
            "uncertainty_per_100w": round(sum(h["weight"] for h in uncertainty) * per100, 2),
            "certainty_markers": [h["text"] for h in certainty],
            "certainty_per_100w": round(len(certainty) * per100, 2),
            "i_count": i_count, "we_count": we_count,
            "lexical_hesitation_observable": not clean,
        }


# ==========================================================================
# 2) SENTIMENT SCORING ENGINE
# ==========================================================================
_SENT_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)*|[,;:.!?]")


class SentimentEngine:
    """Lexicon sentiment for interview answers.

    valence(word) = lexicon value (-3..+3)
        x intensifier / diminisher of the previous word
        x -0.74 if a negator appears in the 3 tokens before it (same clause)
        x 0.5 before / 1.5 after "but", "however", "yet" in the same sentence
        x 0 if the word is a topic the question asks about ("conflict" in a
            conflict question) - it describes the topic, not the mood
    compound = S / sqrt(S^2 + 15), S = sum of valences; label positive >= 0.20,
    negative <= -0.20. Each word is also attributed to the nearest target within
    3 tokens (self / team / others), giving tone toward each."""

    def __init__(self, cfg: Optional[NormConfig] = None):
        self.cfg = cfg or NormConfig()

    def topic_stems(self, question_type: str, question: str) -> set:
        if not self.cfg.topic_neutral_sentiment:
            return set()
        words = TOPIC_TERMS.get(question_type, "").split()
        words += [t for t in _TOKEN_RE.findall(question.lower()) if t in LEXICON]
        return {_stem(w) for w in words}

    @staticmethod
    def _target_of(tokens: list, i: int) -> str:
        best, best_d = None, None
        for d in range(1, TARGET_WINDOW + 1):
            for j in (i - d, i + d):                      # preceding first: the subject usually leads
                if 0 <= j < len(tokens):
                    for tgt, vocab in TARGET_WORDS.items():
                        if tokens[j] in vocab and (best_d is None or d < best_d):
                            best, best_d = tgt, d
            if best is not None:
                return best
        return "situation"

    def score(self, text: str, question_type: str = "general", question: str = "") -> dict:
        topic = self.topic_stems(question_type, question)
        tr = Transcript.build(text)
        pos_terms, neg_terms, topic_terms = [], [], []
        by_target = {"self": 0.0, "team": 0.0, "others": 0.0, "situation": 0.0}
        neg_by_target = dict.fromkeys(by_target, 0.0)     # negative valence only (praise elsewhere cannot cancel it)
        seq = []                                          # valences in reading order, for the trajectory
        total, pos_sum, neg_sum = 0.0, 0.0, 0.0
        for sentence in tr.sentences:
            toks = _SENT_TOKEN_RE.findall(sentence.lower())
            words_only, word_pos = [], {}                  # token index -> index among words only
            for k, t in enumerate(toks):
                if t not in ",;:.!?":
                    word_pos[k] = len(words_only)
                    words_only.append(t)
            contrast_at = next((k for k, t in enumerate(toks) if t in CONTRAST_WORDS), None)
            for k, tok in enumerate(toks):
                if tok not in LEXICON:
                    continue
                if _stem(tok) in topic:
                    topic_terms.append(tok)
                    continue
                if tok == "hard" and ((k and toks[k - 1].startswith("work")) or
                                      (k + 1 < len(toks) and toks[k + 1].startswith("work"))):
                    continue                              # "worked hard" / "hard work" is not negative
                val = float(LEXICON[tok])
                if k:
                    prev = toks[k - 1]
                    val *= INTENSIFIERS.get(prev, 1.0) * DIMINISHERS.get(prev, 1.0)
                for j in range(k - 1, max(-1, k - 1 - NEGATION_SCOPE), -1):
                    tj = toks[j]
                    if tj in ",;:.!?" or tj in CONTRAST_WORDS:
                        break                             # negation does not cross a clause boundary
                    if (tj in NEGATORS or tj.endswith("n't")) and not (tj == "not" and toks[j + 1] == "only"):
                        val *= NEGATION_FACTOR
                        break
                if contrast_at is not None:
                    val *= CONTRAST_BEFORE if k < contrast_at else CONTRAST_AFTER if k > contrast_at else 1.0
                target = self._target_of(words_only, word_pos[k])
                by_target[target] += val
                neg_by_target[target] += min(val, 0.0)
                total += val
                seq.append(val)
                if val > 0:
                    pos_sum += val
                    pos_terms.append(tok)
                elif val < 0:
                    neg_sum += val
                    neg_terms.append(tok)
        compound = total / math.sqrt(total * total + SENT_ALPHA) if total else 0.0
        half = len(seq) // 2
        first, second = sum(seq[:half]), sum(seq[half:])
        flags = []
        blame = [m.group(0) for m in BLAME_RE.finditer(tr.low)]
        learning = bool(LEARNING_RE.search(tr.low))
        if neg_by_target["others"] <= OTHERS_NEG_FLAG or blame:
            flags.append("negative about others")
        if neg_by_target["self"] <= SELF_NEG_FLAG and not learning:
            flags.append("strongly self-critical, no learning point")
        if len(seq) >= 2 and first < -1.0 and second > 1.0 and learning:
            flags.append("constructive recovery")          # a setback, then what was learned from it
        return {
            "compound": round(compound, 3), "label": self.label(compound),
            "positive_sum": round(pos_sum, 2), "negative_sum": round(neg_sum, 2),
            "positive_terms": pos_terms, "negative_terms": neg_terms, "topic_terms_neutralised": topic_terms,
            "by_target": {k: (round(v / math.sqrt(v * v + SENT_ALPHA), 3) if v else 0.0) for k, v in by_target.items()},
            "target_sums": {k: round(v, 2) for k, v in by_target.items()},
            "negative_by_target": {k: round(v, 2) for k, v in neg_by_target.items()},
            "trajectory": {"first_half": round(first, 2), "second_half": round(second, 2)},
            "blame_phrases": blame, "flags": flags,
        }

    @staticmethod
    def label(compound: float) -> str:
        return "positive" if compound >= SENT_POS else "negative" if compound <= SENT_NEG else "neutral"


# ==========================================================================
# 1b) CONTRADICTION DETECTOR
# ==========================================================================
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
              "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
              "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "a": 1, "an": 1}
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_UNITS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
# number words must be whole words ("done" is not "one") and compounds are read whole
# ("twenty-five" is 25, not 5); digits may touch the unit ("5years")
_QTY = (r"(?P<q>\d+(?:\.\d+)?|(?:a couple of|a few|several|"
        r"(?:" + "|".join(_TENS) + r")[- ](?:" + "|".join(_UNITS) + r")|"
        + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")\b)")
_QUAL = (r"(?:(?P<qual>more than|over|at least|almost|nearly|close to|under|less than|about|around|roughly|"
         r"approximately)\s+)?")
# a scope term keeps inner dots ("node.js", ".net") but not the sentence-final period; the
# second scope word may not be a conjunction or preposition ("in React and Node" -> "react")
_SCOPE_TERM = r"\.?[a-z0-9+#]+(?:\.[a-z0-9+#]+)*"
_SCOPE_STOP = r"(?:and|or|but|so|because|which|that|where|when|while|since|at|for|in|on|with|as|from|to|of|by)\b"
_TOTAL_SCOPES = {"total", "all"}          # "in total" / "in all" restate the total, they do not narrow it
EXPERIENCE_RE = re.compile(r"\b" + _QUAL + _QTY + r"\s*(?P<plus>\+)?\s*(?:-\s*)?(?P<unit>years?|yrs?|months?)\s+"
                           r"(?:of\s+)?(?:total\s+|overall\s+|professional\s+|work\s+|working\s+|industry\s+|"
                           r"relevant\s+)?experience\b(?:\s+(?P<prep>in|with|as|on)\s+(?P<scope_text>(?:(?:a|an|the)\s+)?"
                           r"(?P<scope>" + _SCOPE_TERM + r"(?:\s+(?!" + _SCOPE_STOP + r")" + _SCOPE_TERM + r")?)))?")
NOTICE_RE = re.compile(r"\bnotice period\s+(?:is|of|would be|will be)\s+" + _QUAL + _QTY +
                       r"\s*(?P<unit>days?|weeks?|months?)\b")
TEAM_RE = re.compile(r"\bi\s+(?:currently\s+)?(?:lead|manage|head|run|supervise)\s+(?:a\s+team\s+of\s+)?" + _QTY +
                     r"\s+(?:people|engineers|developers|analysts|members|designers|testers|reports|direct reports)\b|"
                     r"\b(?:i'm|i am)\s+(?:currently\s+)?(?:leading|managing)\s+a\s+team\s+of\s+" +
                     _QTY.replace("?P<q>", "?P<q2>") + r"\b")
SELF_REVISION_RE = re.compile(r"\b" + _QTY + r"\s*(?:years?|months?|weeks?|days?)?(?:\s+of\s+experience)?\s*,?\s+"
                              r"(?:maybe|or maybe|actually|sorry|i mean|no)\s*,?\s+" +
                              _QTY.replace("?P<q>", "?P<q2>") + r"\b")
# matched against text where "i'm" / "i'd" are expanded to "i am" / "i would" (see _expand_i)
_ATTITUDE_RE = re.compile(
    r"\bi(?P<pre>(?: am| really| genuinely| truly| do| don't| do not| never| always| would)*)\s+"
    r"(?P<verb>love|like|enjoy|prefer|hate|dislike|avoid|thrive (?:in|on)|struggle with|would rather)\s+"
    r"(?P<obj>[a-z' -]{3,60}?)(?=\s*[,.;!?]|\s+(?:and|but|because|so|when|while|since|as|even)\b|$)")
_NEVER_RE = re.compile(r"\bi(?:\s+have|\s+had|'ve)?\s+never\s+(?P<verb>[a-z]+)\s+(?P<obj>[a-z' ]{2,40}?)"
                       r"(?=\s*[,.;!?]|\s+(?:and|but|because|even|when)\b|$)")
_POS_VERBS, _NEG_VERBS = {"love", "like", "enjoy", "prefer", "thrive", "would rather"}, {"hate", "dislike", "avoid",
                                                                                        "struggle"}
_EXCLUSIVE_GROUPS = [
    ({"alone", "independently", "independent", "solo", "individually", "myself", "own"},
     {"team", "teams", "group", "groups", "collaboratively", "collaborating", "together", "others", "people"}),
    ({"remote", "remotely", "home"}, {"office", "onsite", "on-site", "site"}),
]
_OBJ_STOP = {"work", "working", "do", "doing", "the", "a", "an", "to", "in", "on", "with", "of", "my", "our", "it",
             "things", "stuff", "very", "much", "more", "most", "when", "i", "can", "be", "being", "and", "other"}
FOLLOW_UP = {
    "experience": "You mentioned {a} and {b} of experience. Could you walk me through your total experience?",
    "experience_scoped": "You mentioned {a} and {b}. Could you walk me through your total experience?",
    "notice_period": "Could you confirm your notice period? I noted {a} and {b}.",
    "team_size": "You mentioned leading {a} and {b} people. How is your current team structured?",
    "preference": "Earlier you said you prefer {a}, and later {b}. Which setting brings out your best work, and why?",
    "polarity": "You said you {a}, and also that you {b}. Could you say more about that?",
    "never_claim": "You said you have never {a}, and also described {b}. Could you tell me more about that situation?",
    "self_revision": "You first said {a}, then {b}. Which figure is right?",
}


def _qty_range(q: str, qual: Optional[str], plus: bool = False) -> tuple:
    """(low, high) implied by a quantity and its qualifier ('about 5' -> 4..6, '5+' -> 5..inf)."""
    if q == "a couple of":
        v = 2.0
    elif q == "a few":
        return (2.0, 4.0)
    elif q == "several":
        return (3.0, 7.0)
    else:
        v = float(q) if q[0].isdigit() else float(sum(_NUM_WORDS[w] for w in re.split(r"[- ]", q)))
    if plus or qual in ("more than", "over", "at least"):
        return (v, math.inf)
    if qual in ("almost", "nearly", "close to", "under", "less than"):
        return (max(0.0, v - 1.0), v)
    if qual in ("about", "around", "roughly", "approximately"):
        return (v * 0.8, v * 1.2)
    return (v, v)


def _ranges_conflict(a: tuple, b: tuple, tol_abs: float, tol_rel: float) -> bool:
    gap = max(a[0], b[0]) - min(a[1], b[1])            # > 0 means the ranges do not overlap
    top = max(v for v in (a[0], a[1], b[0], b[1]) if v != math.inf)
    return gap > max(tol_abs, tol_rel * top)


def _obj_stems(obj: str) -> set:
    return {_stem(t) for t in _TOKEN_RE.findall(obj.lower()) if t not in _OBJ_STOP}


def _expand_i(low: str) -> str:
    """'i'm' -> 'i am', 'i'd' -> 'i would', so "I'd prefer" / "I'd rather" match like the full forms."""
    return re.sub(r"\bi'd\b", "i would", re.sub(r"\bi'm\b", "i am", low))


def _experience_text(c: dict) -> str:
    """'five years of experience in react' for a scoped claim, 'five years of experience' otherwise."""
    return f"{c['display']} of experience" + (f" {c['scope_text']}" if c["scope_text"] else "")


class ContradictionDetector:
    """Contradiction patterns across ALL of one candidate's answers. Precision
    first: only claims that genuinely exclude each other are paired.
      experience   : "N years of experience" ranges that do not overlap (same scope;
                     a scoped claim may not exceed the total)            -> high
      notice_period: notice periods more than 7 days apart               -> high
      team_size    : present-tense "I lead / manage N people", >= 2 apart -> medium
      preference   : "I prefer X" vs "I prefer Y" with X, Y exclusive
                     (alone vs team, remote vs office)                    -> medium
      polarity     : "I enjoy X" vs "I don't enjoy X" / "I avoid X"       -> medium
      never_claim  : "I have never V O" vs "I V'd O"                      -> medium
      self_revision: "2 years, maybe 3" inside one sentence               -> low"""

    def claims(self, rid: str, sentence: str) -> list:
        low = sentence.lower()
        out = []
        for m in EXPERIENCE_RE.finditer(low):
            lo, hi = _qty_range(m.group("q"), m.group("qual"), bool(m.group("plus")))
            if m.group("unit").startswith("month"):
                lo, hi = lo / 12.0, hi / 12.0
            scope = m.group("scope")
            if scope in _TOTAL_SCOPES and m.group("prep") == "in":
                scope = None                      # "5 years of experience in total" is the total
            display = " ".join(x for x in (m.group("qual"), m.group("q") + ("+" if m.group("plus") else ""),
                                            m.group("unit")) if x)
            out.append({"kind": "experience", "id": rid, "range": (lo, hi), "text": m.group(0).strip(),
                        "display": display,
                        "scope_text": f"{m.group('prep')} {m.group('scope_text')}" if scope else None,
                        "scope": " ".join(_stem(t) for t in scope.split()) if scope else None, "sentence": sentence})
        for m in NOTICE_RE.finditer(low):
            lo, hi = _qty_range(m.group("q"), m.group("qual"))
            factor = {"d": 1, "w": 7, "m": 30}[m.group("unit")[0]]
            out.append({"kind": "notice_period", "id": rid, "range": (lo * factor, hi * factor),
                        "text": m.group(0).strip(), "sentence": sentence})
        for m in TEAM_RE.finditer(low):
            q = m.group("q") or m.group("q2")
            out.append({"kind": "team_size", "id": rid, "range": _qty_range(q, None), "text": m.group(0).strip(),
                        "sentence": sentence})
        for m in _ATTITUDE_RE.finditer(_expand_i(low)):
            phrase = m.group("verb")
            verb = phrase if phrase == "would rather" else phrase.split()[0]
            negated = bool(re.search(r"\b(?:don't|do not|never)\b|n't", m.group("pre")))
            positive = (verb in _POS_VERBS) != negated
            out.append({"kind": "attitude", "id": rid, "verb": phrase, "positive": positive,
                        "exclusive": verb in ("prefer", "would rather"),
                        "obj": m.group("obj").strip(), "stems": _obj_stems(m.group("obj")),
                        "text": m.group(0).strip(), "sentence": sentence})
        for m in _NEVER_RE.finditer(low):
            out.append({"kind": "never", "id": rid, "verb": _stem(m.group("verb")), "raw_verb": m.group("verb"),
                        "obj": m.group("obj").strip(),
                        "stems": _obj_stems(m.group("obj")), "text": m.group(0).strip(), "sentence": sentence})
        return out

    def detect(self, answers: list) -> list:
        """answers: [(response_id, Transcript)] -> list of contradiction dicts."""
        claims, found = [], []
        for rid, tr in answers:
            for s in tr.sentences:
                claims.extend(self.claims(rid, s))
                for m in SELF_REVISION_RE.finditer(s.lower()):
                    a, b = m.group("q"), m.group("q2")
                    if _qty_range(a, None) != _qty_range(b, None):
                        found.append(self._make("self_revision", "low", [rid], [s], a, b))
        by_kind = {k: [c for c in claims if c["kind"] == k] for k in ("experience", "notice_period", "team_size",
                                                                      "attitude", "never")}
        seen = set()

        def pairs(items):
            for i, x in enumerate(items):
                for y in items[i + 1:]:
                    yield x, y
        for x, y in pairs(by_kind["experience"]):
            if x["scope"] == y["scope"]:
                clash = _ranges_conflict(x["range"], y["range"], 0.5, 0.15)
            elif x["scope"] is None or y["scope"] is None:     # a scoped claim may not exceed the total
                total, part = (x, y) if x["scope"] is None else (y, x)
                clash = part["range"][0] > total["range"][1] + max(0.5, 0.15 * total["range"][1])
            else:
                clash = False
            if clash and (x["scope_text"] or y["scope_text"]):
                found.append(self._make("experience", "high", [x["id"], y["id"]], [x["sentence"], y["sentence"]],
                                        _experience_text(x), _experience_text(y), template="experience_scoped"))
            elif clash:
                found.append(self._make("experience", "high", [x["id"], y["id"]], [x["sentence"], y["sentence"]],
                                        x["display"], y["display"]))
        for x, y in pairs(by_kind["notice_period"]):
            if _ranges_conflict(x["range"], y["range"], 7.0, 0.0):
                found.append(self._make("notice_period", "high", [x["id"], y["id"]],
                                        [x["sentence"], y["sentence"]], x["text"], y["text"]))
        for x, y in pairs(by_kind["team_size"]):
            if _ranges_conflict(x["range"], y["range"], 1.0, 0.0):
                found.append(self._make("team_size", "medium", [x["id"], y["id"]], [x["sentence"], y["sentence"]],
                                        f"{x['range'][0]:g}", f"{y['range'][0]:g}"))
        for x, y in pairs(by_kind["attitude"]):
            key = (x["sentence"], y["sentence"])
            if key in seen or not x["stems"] or not y["stems"]:
                continue
            same = len(x["stems"] & y["stems"]) / len(x["stems"] | y["stems"]) >= 0.6
            if same and x["positive"] != y["positive"]:
                seen.add(key)
                found.append(self._make("polarity", "medium", [x["id"], y["id"]], [x["sentence"], y["sentence"]],
                                        x["text"][2:], y["text"][2:]))
            elif x["exclusive"] and y["exclusive"] and x["positive"] and y["positive"]:
                for g1, g2 in _EXCLUSIVE_GROUPS:
                    xs, ys = set(x["obj"].split()), set(y["obj"].split())
                    if (xs & g1 and ys & g2 and not xs & g2 and not ys & g1) or \
                       (xs & g2 and ys & g1 and not xs & g1 and not ys & g2):
                        seen.add(key)
                        found.append(self._make("preference", "medium", [x["id"], y["id"]],
                                                [x["sentence"], y["sentence"]], x["obj"], y["obj"]))
                        break
        for nv in by_kind["never"]:
            for rid, tr in answers:
                for s in tr.sentences:
                    if rid == nv["id"] and s == nv["sentence"]:
                        continue
                    low = s.lower()
                    # the object is read in a lookahead so "I think I missed ..." also tests "I missed ..."
                    for mm in re.finditer(r"\b(?:i|we)\s+(?P<verb>[a-z]+)\b(?=(?P<obj>[^,.;!?]{0,50}))", low):
                        negated = re.search(r"\b(?:never|not)\b|n't\b", low[max(0, mm.start() - 12):mm.end("verb")])
                        if _stem(mm.group("verb")) == nv["verb"] and not negated and \
                                nv["stems"] & _obj_stems(mm.group("obj")):
                            found.append(self._make("never_claim", "medium", [nv["id"], rid], [nv["sentence"], s],
                                                    f"{nv['raw_verb']} {nv['obj']}", "a time you did"))
                            break
        # the same contradiction repeated (e.g. two counter-examples in one answer) is reported,
        # and penalised, once
        unique, keys = [], set()
        for c in found:
            key = (c["kind"], tuple(c["responses"]), c["follow_up"])
            if key not in keys:
                keys.add(key)
                unique.append(c)
        return unique

    @staticmethod
    def _make(kind: str, severity: str, ids: list, evidence: list, a: str, b: str,
              template: Optional[str] = None) -> dict:
        return {"kind": kind, "severity": severity, "responses": sorted(set(ids)), "evidence": evidence,
                "follow_up": FOLLOW_UP[template or kind].format(a=a, b=b)}


# ==========================================================================
# 1c) STRESS ANALYZER
# ==========================================================================
class StressAnalyzer:
    """Stress indicators for one answer, 0-100 (higher = more observable strain).

    stress = weighted mean of the available indicators:
      verbal     0.35  present-tense stress statements ("sorry, give me a second")
      repairs    0.15  self-repairs + restarts per 100 words, lin(0.5, 4)
      elevation  0.25  robust z of the hesitation rate vs the candidate's OWN median answer, lin(1, 3)
      rate_shift 0.15  |wpm - own median wpm| / own median, lin(0.15, 0.45)
      truncation 0.10  1 - words / own median words, lin(0.3, 0.7) (not for availability questions)
    The three relative indicators need >= 3 baseline answers; without them only
    verbal and repairs are used. A consistently slow or hesitant speaker therefore
    shows LOW stress - their style is their baseline."""

    def __init__(self, cfg: NormConfig):
        self.cfg = cfg

    def baseline(self, feats: list) -> dict:
        """feats: per-answer dicts with hesitation_rate, wpm, words, question_type."""
        usable = [f for f in feats if f["words"] >= BASELINE_MIN_WORDS]
        if not self.cfg.baseline_relative_stress:
            return {"source": "population norms", "answers": len(usable),
                    "hesitation_median": NAIVE_NORMS["hesitation_rate"], "hesitation_scale": NAIVE_NORMS["hesitation_scale"],
                    "wpm_median": NAIVE_NORMS["wpm"], "words_median": NAIVE_NORMS["words"]}
        if len(usable) < MIN_BASELINE_ANSWERS:
            return {"source": "insufficient", "answers": len(usable)}
        rates = [f["hesitation_rate"] for f in usable]
        med = statistics.median(rates)
        mad = statistics.median(abs(x - med) for x in rates)
        wpms = [f["wpm"] for f in usable if f["wpm"]]
        lengths = [f["words"] for f in usable if f["question_type"] != "availability_commitment"]
        return {"source": "own baseline", "answers": len(usable), "hesitation_median": med,
                "hesitation_scale": max(1.4826 * mad, Z_SCALE_FLOOR),
                "wpm_median": _median(wpms), "words_median": _median(lengths)}

    def analyze(self, f: dict, hes: dict, tr: Transcript, base: dict) -> dict:
        n = max(hes["words"], 1)
        verbal = find_phrases(tr.low, STRESS_PHRASES)
        repairs = len(hes["self_repairs"]) + len(hes["phrase_restarts"])
        parts = {"verbal": min(100.0, VERBAL_PER_STATEMENT * len(verbal)),
                 "repairs": lin(repairs / n * 100.0, REPAIR_LO, REPAIR_HI),
                 "elevation": None, "rate_shift": None, "truncation": None}
        z = None
        if base.get("hesitation_median") is not None:
            z = (f["hesitation_rate"] - base["hesitation_median"]) / base["hesitation_scale"]
            parts["elevation"] = lin(z, ELEV_LO, ELEV_HI)
            if f["wpm"] and base.get("wpm_median"):
                parts["rate_shift"] = lin(abs(f["wpm"] - base["wpm_median"]) / base["wpm_median"], RATE_LO, RATE_HI)
            if base.get("words_median") and f["question_type"] != "availability_commitment":
                parts["truncation"] = lin(1.0 - hes["words"] / base["words_median"], TRUNC_LO, TRUNC_HI)
        score = _weighted(parts, STRESS_WEIGHTS)
        return {"stress_index": round(score, 1), "level": _band(score, STRESS_BANDS),
                "indicators": {k: None if v is None else round(v, 1) for k, v in parts.items()},
                "verbal_statements": [h["text"] for h in verbal], "self_repairs_and_restarts": repairs,
                "hesitation_z": None if z is None else round(z, 2), "baseline": base["source"]}


# ==========================================================================
# 1) CONFIDENCE ANALYZER  (orchestrates everything for one candidate)
# ==========================================================================
class BehavioralAnalyzer:
    """analyze_candidate() runs, for one candidate:
        pre-process -> pause baseline -> hesitation -> sentiment -> contradictions
        -> own baseline -> stress -> components -> behavioral confidence score."""

    def __init__(self, cfg: Optional[NormConfig] = None):
        self.cfg = cfg or NormConfig()
        self.hesitation = HesitationDetector(self.cfg)
        self.sentiment = SentimentEngine(self.cfg)
        self.contradictions = ContradictionDetector()
        self.stress = StressAnalyzer(self.cfg)

    # -- components --------------------------------------------------------------
    def assertiveness(self, hes: dict) -> float:
        """60 + 8 x certainty per 100 w - 12 x weighted uncertainty per 100 w.
        Naive baseline only: -10 when 'we' dominates (ownership_neutral off)."""
        score = ASSERT_BASE + CERT_GAIN * hes["certainty_per_100w"] - HEDGE_LOSS * hes["uncertainty_per_100w"]
        if not self.cfg.ownership_neutral and hes["we_count"] >= 3 and \
                hes["i_count"] / (hes["i_count"] + hes["we_count"]) < 0.25:
            score -= 10.0
        return clamp(score)

    def fluency(self, hes: dict) -> Optional[float]:
        """100 - 8 x max(0, hesitation events per 100 words - 1). Not assessable for a
        clean transcript: the ASR deleted the fillers and repeats, and scoring what is
        left would rank a hesitant speaker above a verbatim-transcribed fluent one."""
        if not hes["lexical_hesitation_observable"]:
            return None
        return clamp(100.0 - HES_SLOPE * max(0.0, hes["hesitation_per_100w"] - HES_FREE))

    @staticmethod
    def readiness(latency: Optional[float], threshold: float) -> Optional[float]:
        """100 up to the latency threshold, then -12 points per extra second."""
        if latency is None:
            return None
        return clamp(100.0 - LATENCY_SLOPE * max(0.0, latency - threshold))

    @staticmethod
    def consistency(contras: list, rid: Optional[str] = None) -> float:
        """100 - 30 per high, 18 per medium, 6 per low contradiction (touching this answer)."""
        return clamp(100.0 - sum(CONTRA_PENALTY[c["severity"]] for c in contras
                                 if rid is None or rid in c["responses"]))

    def pace_score(self, wpm: Optional[float]) -> Optional[float]:
        """Naive baseline only: speed scored against a 120-160 wpm band."""
        if self.cfg.pace_neutral or not wpm:
            return None
        return 100.0 if 120 <= wpm <= 160 else clamp(100.0 - 1.2 * (120 - wpm if wpm < 120 else wpm - 160))

    # -- one candidate -----------------------------------------------------------
    def analyze_candidate(self, candidate: str, responses: list, label: str = "") -> dict:
        dups = _duplicates([r.id for r in responses])
        if dups:          # answers are aggregated, cross-referenced and reported by id
            raise ValueError(f"candidate {candidate!r}: duplicate response id(s) {dups}")
        trs = [Transcript.build(r.text) for r in responses]
        all_gaps = [g for r in responses for g in word_gaps(r.words)]
        typ = typical_pauses(all_gaps)
        threshold = {pos: long_pause_threshold(v, self.cfg) for pos, v in typ.items()}
        latencies = [self._latency(r) for r in responses]
        known_lat = [x for x in latencies if x is not None]
        lat_threshold = max(LATENCY_MIN, LATENCY_REL * statistics.median(known_lat)) \
            if (self.cfg.relative_pause_threshold and known_lat) else LATENCY_MIN
        hes = [self.hesitation.analyze(tr, r, threshold) for tr, r in zip(trs, responses)]
        feats = [{"hesitation_rate": h["hesitation_per_100w"], "wpm": self._wpm(r, h["words"]),
                  "words": h["words"], "question_type": r.question_type} for h, r in zip(hes, responses)]
        base = self.stress.baseline(feats)
        contras = self.contradictions.detect([(r.id, tr) for r, tr in zip(responses, trs) if tr.tokens])
        answers = []
        for r, tr, h, f, lat in zip(responses, trs, hes, feats, latencies):
            answers.append(self._score_answer(r, tr, h, f, lat, lat_threshold, base, contras))
        return self._candidate_summary(candidate, label, answers, contras, typ, threshold, base)

    def _score_answer(self, r, tr, h, f, lat, lat_threshold, base, contras) -> dict:
        n = h["words"]
        sentiment = self.sentiment.score(r.text, r.question_type, r.question)
        if n == 0:
            return {"id": r.id, "question": r.question, "question_type": r.question_type, "words": 0,
                    "confidence": None, "band": NOT_ASSESSABLE, "components": {c: None for c in COMPONENTS},
                    "weights_used": {}, "stress": None, "hesitation": h, "sentiment": sentiment,
                    "latency_sec": lat, "wpm": None, "inaudible_segments": tr.inaudible,
                    "notes": ["no words in the transcript (empty, silence or inaudible): not scored"]}
        stress = self.stress.analyze(f, h, tr, base)
        raw = {"assertiveness": self.assertiveness(h), "fluency": self.fluency(h),
               "composure": 100.0 - stress["stress_index"], "consistency": self.consistency(contras, r.id),
               "readiness": self.readiness(lat, lat_threshold)}
        weights = dict(WEIGHTS)
        pace = self.pace_score(f["wpm"])
        if pace is not None:
            raw["pace"], weights["pace"] = pace, PACE_WEIGHT
        rel = min(1.0, n / N_FULL) if self.cfg.reliability_shrinkage else 1.0
        comps = {c: None if v is None else round(rel * v + (1 - rel) * PRIOR, 1) for c, v in raw.items()}
        used = {c: w for c, w in weights.items() if comps.get(c) is not None}
        total_w = sum(used.values())
        used = {c: round(w / total_w, 4) for c, w in used.items()}
        score = round(sum(comps[c] * w for c, w in used.items()), 1)
        notes = []
        if rel < 0.9:
            notes.append(f"short answer ({n} words): components pulled toward {PRIOR:.0f} (reliability {rel:.2f})")
        if not r.words and not tr.marker_pauses:
            notes.append("no word timings or pause markers: long pauses not measurable")
        if not h["lexical_hesitation_observable"]:
            notes.append("clean transcript: fillers and repeats removed by the ASR - fluency not assessable")
        if stress["baseline"] == "insufficient":
            notes.append("fewer than 3 usable answers: stress uses only verbal statements and self-repairs")
        if tr.inaudible:
            notes.append(f"{tr.inaudible} inaudible segment(s) in the transcript")
        return {"id": r.id, "question": r.question, "question_type": r.question_type, "words": n,
                "confidence": score, "band": _band(score), "components": comps, "weights_used": used,
                "reliability": round(rel, 2), "stress": stress, "hesitation": h, "sentiment": sentiment,
                "latency_sec": lat, "wpm": f["wpm"], "inaudible_segments": tr.inaudible, "notes": notes}

    def _candidate_summary(self, candidate, label, answers, contras, typ, threshold, base) -> dict:
        scored = [a for a in answers if a["confidence"] is not None]
        w = {a["id"]: min(a["words"], 120) for a in scored}
        comps = {}
        for c in COMPONENTS:
            pairs = [(a["components"][c], w[a["id"]]) for a in scored if a["components"].get(c) is not None]
            tot = sum(wi for _, wi in pairs)
            comps[c] = round(sum(v * wi for v, wi in pairs) / tot, 1) if tot else None
        if scored:
            comps["consistency"] = round(self.consistency(contras), 1)     # candidate-level: every contradiction
        extra = {}
        if not self.cfg.pace_neutral:
            pace = [(a["components"]["pace"], w[a["id"]]) for a in scored if a["components"].get("pace") is not None]
            if pace:
                extra["pace"] = sum(v * wi for v, wi in pace) / sum(wi for _, wi in pace)
        weights = dict(WEIGHTS, **({"pace": PACE_WEIGHT} if extra else {}))
        overall = _weighted({**comps, **extra}, weights) if scored else None
        overall = None if overall is None else round(overall, 1)
        if extra:
            comps["pace"] = round(extra["pace"], 1)       # report every component the score used
        if not self.cfg.relative_pause_threshold:
            basis = "fixed threshold, naive baseline"
        elif all(v is None for v in typ.values()):
            basis = "fixed threshold, no word timings"
        else:
            basis = "own pausing style"
        stress_vals = [(a["id"], a["stress"]["stress_index"]) for a in scored]
        peak = max(stress_vals, key=lambda t: t[1]) if stress_vals else None
        if peak and peak[1] < 1.0:
            peak = None                                   # no answer shows any strain: there is no peak
        med_stress = _median([s for _, s in stress_vals])
        sentiment = [a["sentiment"] for a in scored]
        total_words = sum(a["words"] for a in answers)
        review, observations = [], []
        if overall is None:
            review.append("no assessable answers: no words in any transcript")
        elif total_words < REVIEW_MIN_WORDS:
            review.append(f"insufficient evidence: only {total_words} words across all answers")
        for a in answers:
            if a["confidence"] is None and overall is not None:
                review.append(f"{a['id']}: no words in the transcript - check the recording")
            if a["inaudible_segments"]:
                review.append(f"{a['id']}: {a['inaudible_segments']} inaudible segment(s) - verify transcript")
        if any(not a["hesitation"]["lexical_hesitation_observable"] for a in scored):
            review.append("clean ASR transcript: hesitation evidence was removed, so this score is not comparable "
                          "with verbatim-transcribed candidates - re-transcribe verbatim")
        if peak and peak[1] >= STRESS_BANDS[0][0] and med_stress is not None and med_stress < STRESS_BANDS[1][0]:
            qa = next(a for a in scored if a["id"] == peak[0])
            observations.append(f"stress rose on {peak[0]} ({qa['question_type'].replace('_', ' ')}): "
                                f"{peak[1]:.0f} vs a typical {med_stress:.0f} - consider a supportive follow-up")
        for c in contras:
            observations.append(f"{c['kind'].replace('_', ' ')} ({c['severity']}) in {', '.join(c['responses'])}: "
                                f"ask - \"{c['follow_up']}\"")
        tone_flags = sorted({f"{fl} ({a['id']})" for a in scored for fl in a["sentiment"]["flags"]})
        return {
            "candidate": candidate, "label": label, "behavioral_confidence": overall, "band": _band(overall),
            "components": comps, "stress": {"median": None if med_stress is None else round(med_stress, 1),
                                            "peak": None if peak is None else {"id": peak[0], "stress_index": peak[1]},
                                            "level": _band(med_stress, STRESS_BANDS)},
            "sentiment": {"mean_compound": round(statistics.mean(s["compound"] for s in sentiment), 3) if sentiment else None,
                          "label": SentimentEngine.label(statistics.mean(s["compound"] for s in sentiment))
                          if sentiment else NOT_ASSESSABLE,
                          "tone_flags": tone_flags},
            "contradictions": contras,
            "pause_profile": {"typical_pause_sec": {k: None if v is None else round(v, 2) for k, v in typ.items()},
                              "long_pause_threshold_sec": {k: round(v, 2) for k, v in threshold.items()},
                              "threshold_basis": basis},
            "baseline": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in base.items()},
            "total_words": total_words, "human_review_recommended": bool(review), "review_reasons": review,
            "observations": observations, "responses": answers,
        }

    @staticmethod
    def _latency(r: Response) -> Optional[float]:
        if r.latency_sec is not None:
            return r.latency_sec
        return r.words[0].start if r.words else None

    @staticmethod
    def _wpm(r: Response, n: int) -> Optional[float]:
        if r.words and len(r.words) >= 2:
            span = r.words[-1].end - r.words[0].start
            return round(len(r.words) / span * 60.0, 1) if span > 0 else None
        if r.duration_sec and n:
            return round(n / r.duration_sec * 60.0, 1)
        return None


# ==========================================================================
# SIGNAL CATALOGUE  (deliverable 3, machine-readable; also in the JSON output)
# ==========================================================================
SIGNAL_CATALOGUE = [
    {"id": "S01", "signal": "Long pause", "family": "hesitation", "source": "word timings, else [pause] markers",
     "rule": "gap >= max(2.0 s, 2 x the candidate's typical pause in the same position (sentence end or "
             "mid-clause)); half weight at a sentence end",
     "feeds": "fluency, stress elevation", "safeguard": "threshold follows the candidate's own pausing style"},
    {"id": "S02", "signal": "Response latency", "family": "hesitation", "source": "latency_sec or first word start",
     "rule": "above max(3.0 s, 2 x own median latency) costs 12 points per second",
     "feeds": "readiness", "safeguard": "relative to own median; thinking time is normal"},
    {"id": "S03", "signal": "Repeated word / phrase restart", "family": "hesitation", "source": "transcript",
     "rule": "'the the', 'I was, I was'; emphatic doubles ('very very', 'had had') excluded",
     "feeds": "fluency, stress repairs", "safeguard": "not assessable on clean ASR transcripts"},
    {"id": "S04", "signal": "Filler / stall phrase", "family": "hesitation", "source": "transcript",
     "rule": "um, uh, er, hmm; 'let me think', 'how do I say'", "feeds": "fluency",
     "safeguard": "not assessable on clean ASR transcripts; 'mm' after a number is a unit"},
    {"id": "S05", "signal": "Self-repair / false start", "family": "hesitation", "source": "transcript",
     "rule": "cut words ('wh-'), 'or rather', 'let me rephrase', 'I mean,'", "feeds": "fluency, stress repairs",
     "safeguard": "set-off phrases only"},
    {"id": "S06", "signal": "Uncertainty phrase", "family": "certainty", "source": "transcript",
     "rule": "strong 1.0 ('I'm not sure', 'maybe', 'I guess'); mild 0.5 ('I think', 'probably')",
     "feeds": "assertiveness", "safeguard": "'what kind of' etc. excluded; opinion framing is only mild"},
    {"id": "S07", "signal": "Certainty / concrete action", "family": "certainty", "source": "transcript",
     "rule": "'definitely', 'I'm confident', 'I/we led, built, delivered, fixed ...'", "feeds": "assertiveness",
     "safeguard": "'we' actions count the same as 'I' actions"},
    {"id": "S08", "signal": "Verbal stress statement", "family": "stress", "source": "transcript",
     "rule": "present tense: 'I'm nervous', 'sorry,', 'my mind went blank', 'give me a second'",
     "feeds": "composure", "safeguard": "past narratives ('I was nervous before the demo') excluded"},
    {"id": "S09", "signal": "Disfluency elevation", "family": "stress", "source": "S01, S03-S05",
     "rule": "robust z of the hesitation rate vs the candidate's own median answer", "feeds": "composure",
     "safeguard": "needs >= 3 answers; the absolute level never counts as stress"},
    {"id": "S10", "signal": "Speech-rate shift", "family": "stress", "source": "word timings / duration",
     "rule": "|wpm - own median wpm| / own median", "feeds": "composure", "safeguard": "speed itself is never scored"},
    {"id": "S11", "signal": "Answer truncation", "family": "stress", "source": "word count",
     "rule": "words far below the candidate's own median answer", "feeds": "composure",
     "safeguard": "not applied to availability questions, which are short by nature"},
    {"id": "S12", "signal": "Contradiction", "family": "consistency", "source": "claims across answers",
     "rule": "experience / notice / current team size that cannot both be true; exclusive preferences; "
             "opposite polarity; 'never' vs a counter-example", "feeds": "consistency",
     "safeguard": "ranges and scopes compared; reported as a follow-up question, never an accusation"},
    {"id": "S13", "signal": "Sentiment (tone)", "family": "sentiment", "source": "transcript + question",
     "rule": "lexicon + negation + intensity + contrast + topic neutralisation", "feeds": "reported only",
     "safeguard": "not part of the confidence score"},
    {"id": "S14", "signal": "Negativity toward others", "family": "sentiment", "source": "S13 targets",
     "rule": "negative valence attributed to managers / colleagues / employer, or blame phrases",
     "feeds": "tone flag only", "safeguard": "flag for the interviewer; never scored"},
]


# ==========================================================================
# SAMPLE DATA  (synthetic; word timings are generated from '<2.4>' pause marks)
# ==========================================================================
def synthesize_timings(marked: str, wpm: float, latency: float, seed: int, pause_scale: float = 1.0) -> tuple:
    """Turn a transcript with '<2.4>' pause marks into (text, words, latency).
    Word lengths follow the letter count; ordinary gaps are short inside a clause,
    longer after commas and sentence ends, all multiplied by pause_scale."""
    rng = random.Random(seed)
    per_word = 60.0 / wpm
    t, words, pending = latency, [], None
    for tok in marked.split():
        m = re.fullmatch(r"<(\d+(?:\.\d+)?)>", tok)
        if m:
            pending = float(m.group(1))
            continue
        if words:
            prev = words[-1]["w"]
            if pending is not None:
                gap = pending
            elif prev[-1] in ".!?":
                gap = rng.uniform(0.45, 0.80) * pause_scale
            elif prev[-1] in ",;:":
                gap = rng.uniform(0.20, 0.40) * pause_scale
            else:
                gap = rng.uniform(0.03, 0.12) * pause_scale
            t += gap
        elif pending is not None:
            t += pending
        pending = None
        letters = len(re.sub(r"[^A-Za-z0-9]", "", tok)) or 1
        dur = max(0.10, per_word * (0.45 + 0.09 * letters))
        words.append({"w": tok, "start": round(t, 3), "end": round(t + dur, 3)})
        t += dur
    text = " ".join(w["w"] for w in words)
    return text, words, latency


Q = {
    "Q1": ("self_introduction", "Please introduce yourself."),
    "Q2": ("teamwork_culture_fit", "Tell me about a conflict with a colleague and how you handled it."),
    "Q3": ("strengths_weaknesses", "Tell me about a mistake you made at work and what you learned from it."),
    "Q4": ("career_goals", "Why do you want to leave your current role, and where do you want to go next?"),
}

# (candidate, label, wpm, pause_scale, {qid: (latency, marked text, optional wpm override)})
_PERSONAS = [
    ("CAND-3601", "Confident and composed", 150, 1.0, {
        "Q1": (1.2, "I'm a backend engineer with six years of experience, and I currently lead a team of five engineers "
                    "at a payments company. I designed our settlement service, which now processes two million "
                    "transactions a day. I'm confident in system design, and I'm looking for a role where I can own a "
                    "platform end to end."),
        "Q2": (1.6, "Last year two senior developers disagreed about whether to split our monolith. I set up a one-hour "
                    "design review, asked each of them to bring data on latency and cost, and we agreed to split only "
                    "the billing module first. The migration finished two weeks early, and both of them later presented "
                    "the results together. I learned that a clear decision process removes most of the heat from a "
                    "conflict."),
        "Q3": (1.8, "I once approved a database migration without a rollback plan, and it caused forty minutes of "
                    "downtime. I took ownership in the incident review, wrote the rollback checklist we still use, and "
                    "since then every migration I review has a tested rollback. It was a painful lesson, but it "
                    "definitely made me a more careful engineer."),
        "Q4": (1.4, "I want to move from leading one team to shaping the platform strategy across several teams. My "
                    "current company is great, but the architecture decisions are made elsewhere. In the next two years "
                    "I'd like to own that roadmap, and I think this role gives me exactly that opportunity.")}),
    ("CAND-3602", "Hesitant and uncertain", 125, 1.1, {
        "Q1": (4.6, "Um, so I'm, I'm a developer. I guess I have <2.9> maybe three years of experience, mostly in, uh, "
                    "testing and some development. I'm not sure what else to, to say, I think I'm kind of good with "
                    "<3.3> with people."),
        "Q2": (5.4, "Uh, there was a, a disagreement in my team about the <3.6> the testing process. I didn't really, "
                    "um, I didn't want to get involved, so I kind of waited. I think it, it got sorted out eventually, "
                    "maybe the manager decided, I'm not sure."),
        "Q3": (6.1, "Hmm, <2.4> a mistake. I think once I, I missed a bug in the, uh, the login page and it went to "
                    "production. I don't know, it was probably because we were rushed. I guess I, I should test more, "
                    "or something like that."),
        "Q4": (4.9, "I'm not really sure, maybe something with more <3.1> more growth. I guess I want to learn, um, new "
                    "things and, uh, maybe move to development fully, if possible.")}),
    ("CAND-3603", "Composed, but negative about others", 145, 1.0, {
        "Q1": (1.5, "I'm a project manager with eight years of experience in logistics software. I have delivered "
                    "twelve client projects, most of them on time and within budget, and I manage a team of seven "
                    "people."),
        "Q2": (1.3, "My last manager was honestly useless in conflicts. Two of my team leads fought over resources for "
                    "weeks, and management did nothing. In the end I split the budget myself and told them to deal with "
                    "it. The company culture was toxic, so conflicts like that happened all the time."),
        "Q3": (1.7, "The biggest mistake was trusting a vendor that my director picked. They were incompetent, they "
                    "missed every milestone, and when the project slipped, the client blamed me for their failure. It "
                    "was unfair, because it was their fault, not mine."),
        "Q4": (1.2, "I want to leave because the leadership there is terrible and nobody listens. I'm looking for a "
                    "company that actually respects project managers and gives them real authority.")}),
    ("CAND-3604", "Stress rises on the mistake question", 150, 1.0, {
        "Q1": (1.3, "I'm a data analyst with four years of experience in retail analytics. I build forecasting "
                    "dashboards in Python and Power BI, and last year my forecasts reduced overstock by twelve percent "
                    "across forty stores."),
        "Q2": (1.5, "When our marketing and supply teams disagreed about promotion forecasts, I brought both sides into "
                    "one workshop. We compared the last six promotions, agreed on a shared model, and the forecast error "
                    "dropped from eighteen to nine percent. Since then we run that review every quarter."),
        "Q3": (3.9, "Sorry, give me a second. <2.6> I, I made a mistake with a, a pricing report. I sent the wrong "
                    "numbers to the, the regional managers, and they, sorry, let me start again. <3.2> I used an old "
                    "data extract, and the error went to twenty stores before I, before I caught it. I fixed it the "
                    "same day, but, um, yeah.", 190),
        "Q4": (1.4, "I want to grow into a lead analyst role where I can mentor junior analysts and own the forecasting "
                    "roadmap. This role combines retail data with a larger team, which is exactly the next step I'm "
                    "looking for.")}),
    ("CAND-3605", "Fluent, but contradicts earlier answers", 145, 1.0, {
        "Q1": (1.4, "I'm a full-stack developer with five years of experience, mostly in React and Node. I prefer "
                    "working independently, because I do my best work when I can focus without interruptions."),
        "Q2": (1.6, "In my last project, a designer and I disagreed about the checkout flow. I suggested we test both "
                    "versions with ten users, and the data settled it within a week. I have never missed a deadline, "
                    "even when the scope changed like that."),
        "Q3": (1.9, "My biggest mistake was underestimating an integration. I missed the release deadline by a week "
                    "because the payment API was more complex than I expected. Now I add a buffer for every external "
                    "dependency."),
        "Q4": (1.5, "With my three years of experience, I'm ready for a senior role. I prefer working in a team, "
                    "because I get energy from collaborating with other people every day.")}),
    ("CAND-3606", "Slow, deliberate speaker (collective 'we' style)", 95, 2.6, {
        "Q1": (4.2, "My name is Arjun. I have seven years of experience in quality engineering. <2.2> Currently, I lead "
                    "the test automation for a banking platform, with a team of six engineers."),
        "Q2": (4.6, "In our team, the developers and testers disagreed about release criteria. <2.3> We organised a "
                    "joint meeting, we defined clear exit criteria together, and we tracked them on one dashboard. "
                    "After that, release defects dropped by thirty percent."),
        "Q3": (4.4, "The mistake was a missing regression test for currency conversion. <2.1> It caused wrong totals in "
                    "one report for two days. We added the test the same week, and we now review all currency changes "
                    "in pairs."),
        "Q4": (3.8, "I want to grow into a test architect role. <2.4> This position has a larger platform, and I can "
                    "bring my automation experience to it. I am ready to take more responsibility.")}),
]


def build_demo() -> list:
    data = []
    for k, (cid, label, wpm, scale, answers) in enumerate(_PERSONAS):
        responses = []
        for j, (qid, spec) in enumerate(answers.items()):
            latency, marked = spec[0], spec[1]
            text, words, lat = synthesize_timings(marked, spec[2] if len(spec) > 2 else wpm, latency,
                                                  seed=3600 + 10 * k + j, pause_scale=scale)
            qtype, question = Q[qid]
            responses.append({"id": qid, "question": question, "question_type": qtype, "text": text,
                              "words": words, "latency_sec": lat, "duration_sec": round(words[-1]["end"], 2)})
        data.append({"candidate": cid, "label": label, "responses": responses})
    return data


DEMO = build_demo()


# ==========================================================================
# FAIRNESS COUNTERFACTUAL AUDIT
# ==========================================================================
def _variant(data: dict, *, wpm: float, scale: float, seed: int, text_map=None, style: str = "verbatim",
             latency_mult: float = 1.0) -> list:
    """Re-time the same answers (optionally with rewritten text) for a counterfactual."""
    persona = next(p for p in _PERSONAS if p[0] == data["candidate"])
    out = []
    for j, (qid, spec) in enumerate(persona[4].items()):
        marked = text_map(spec[1]) if text_map else spec[1]
        text, words, lat = synthesize_timings(marked, wpm, spec[0] * latency_mult, seed + j, scale)
        qtype, question = Q[qid]
        out.append(Response(qid, text, question, qtype, words, lat, round(words[-1]["end"], 2), style))
    return out


def _to_we(text: str) -> str:
    """'I set up ... I learned' -> 'We set up ... we learned' (collective phrasing, same content)."""
    text = re.sub(r"\bI\b(?!'m)", "we", text)
    text = re.sub(r"(^|[.!?]\s+)we\b", lambda m: m.group(1) + "We", text)
    return text.replace(" my ", " our ").replace("My ", "Our ")


def _clean_text(text: str) -> str:
    """What a disfluency-removing ASR outputs: fillers and immediate repeats dropped
    ("I'm, I'm" and "the <3.6> the" too - the silence stays, the repeated word goes)."""
    text = re.sub(r"\b(?:[Uu]m+|[Uu]h+|[Hh]mm+)\b,?\s*", "", text)
    for _ in range(2):
        text = re.sub(r"\b([\w']+(?: [\w']+)?),?( <\d+(?:\.\d+)?>)? \1\b", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def counterfactual_audit() -> dict:
    """Pairs of interviews with identical content that differ only in a nuisance
    factor. Each pair is scored naive (every fairness layer off) and normalised;
    the ideal gap is 0."""
    base = {c["candidate"]: c for c in DEMO}
    pairs = [
        ("Slow, deliberate delivery", "Same words; 95 wpm with 2.6x longer pauses and ~3x latency",
         _variant(base["CAND-3601"], wpm=150, scale=1.0, seed=9100),
         _variant(base["CAND-3601"], wpm=95, scale=2.6, seed=9100, latency_mult=3.0)),
        ("Speaking pace", "Same words and pauses at 175 vs 115 wpm",
         _variant(base["CAND-3604"], wpm=175, scale=1.0, seed=9200),
         _variant(base["CAND-3604"], wpm=115, scale=1.0, seed=9200)),
        ("Collective 'we' phrasing", "'I set up the review' vs 'We set up the review'",
         _variant(base["CAND-3601"], wpm=150, scale=1.0, seed=9300),
         _variant(base["CAND-3601"], wpm=150, scale=1.0, seed=9300, text_map=_to_we)),
        ("Clean vs verbatim ASR", "Fillers and repeats removed by the ASR",
         _variant(base["CAND-3602"], wpm=125, scale=1.1, seed=9400),
         _variant(base["CAND-3602"], wpm=125, scale=1.1, seed=9400, text_map=_clean_text, style="clean")),
    ]
    naive, norm = BehavioralAnalyzer(NormConfig.naive()), BehavioralAnalyzer(NormConfig())
    rows = []
    for name, factor, a, b in pairs:
        row = {"pair": name, "factor": factor}
        for tag, an in (("naive", naive), ("normalized", norm)):
            sa = an.analyze_candidate("A", a)["behavioral_confidence"]
            sb = an.analyze_candidate("B", b)["behavioral_confidence"]
            row[tag] = {"score_a": sa, "score_b": sb, "gap": round(sb - sa, 1)}
        rows.append(row)
    mean = lambda tag: round(sum(abs(r[tag]["gap"]) for r in rows) / len(rows), 2)   # noqa: E731
    return {"pairs": rows, "mean_abs_gap_naive": mean("naive"), "mean_abs_gap_normalized": mean("normalized")}


def topic_sentiment_demo() -> list:
    """The same factual answers scored with and without question-topic neutralisation."""
    naive, norm = SentimentEngine(NormConfig.naive()), SentimentEngine(NormConfig())
    rows = []
    for cid, qid in (("CAND-3601", "Q2"), ("CAND-3601", "Q3"), ("CAND-3606", "Q3"), ("CAND-3604", "Q2")):
        r = next(x for x in next(c for c in DEMO if c["candidate"] == cid)["responses"] if x["id"] == qid)
        a = naive.score(r["text"], r["question_type"], r["question"])
        b = norm.score(r["text"], r["question_type"], r["question"])
        rows.append({"answer": f"{cid} {qid}", "question_type": r["question_type"],
                     "naive": {"compound": a["compound"], "label": a["label"]},
                     "normalized": {"compound": b["compound"], "label": b["label"]},
                     "neutralised_terms": b["topic_terms_neutralised"]})
    return rows


# ==========================================================================
# INPUT / RUN / REPORT
# ==========================================================================
class InputError(ValueError):
    """The --input file is missing, is not JSON, or does not match the documented format."""


_CANDIDATE_FIELDS = ("candidate", "label", "responses")
_RESPONSE_FIELDS = tuple(f.name for f in fields(Response))


def load_candidates(path: str) -> list:
    """Read and validate an --input file; every problem names the candidate / response at fault."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise InputError(f"input file not found: {p}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"cannot read {p}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise InputError(f"{p} is not valid JSON: {exc}") from None
    if not isinstance(data, list) or not data:
        raise InputError("the input must be a non-empty JSON list of candidates")
    out = []
    for i, cand in enumerate(data, 1):
        if not isinstance(cand, dict):
            raise InputError(f"candidate #{i} must be a JSON object")
        name = cand.get("candidate")
        if not isinstance(name, str) or not name.strip():
            raise InputError(f"candidate #{i}: 'candidate' must be a non-empty string")
        where = f"candidate {name!r}"
        unknown = sorted(set(cand) - set(_CANDIDATE_FIELDS))
        if unknown:
            raise InputError(f"{where}: unknown field(s) {unknown}; allowed: {list(_CANDIDATE_FIELDS)}")
        responses = cand.get("responses")
        if not isinstance(responses, list):
            raise InputError(f"{where}: 'responses' must be a list")
        parsed = []
        for j, resp in enumerate(responses, 1):
            if not isinstance(resp, dict):
                raise InputError(f"{where}, response #{j} must be a JSON object")
            unknown = sorted(set(resp) - set(_RESPONSE_FIELDS))
            missing = [k for k in ("id", "text") if k not in resp]
            if unknown or missing:
                raise InputError(f"{where}, response #{j}: " + "; ".join(
                    ([f"unknown field(s) {unknown}; allowed: {list(_RESPONSE_FIELDS)}"] if unknown else [])
                    + ([f"missing required field(s) {missing}"] if missing else [])))
            try:
                parsed.append(Response(**resp))
            except (TypeError, ValueError) as exc:
                raise InputError(f"{where}: {exc}") from None
        dups = _duplicates([r.id for r in parsed])
        if dups:
            raise InputError(f"{where}: duplicate response id(s) {dups}; every answer needs its own id")
        label = cand.get("label")
        out.append({"candidate": name, "label": "" if label is None else str(label), "responses": parsed})
    return out


def run(data: list, cfg: Optional[NormConfig] = None) -> list:
    """Analyse every candidate. Responses may be Response objects or plain dicts."""
    analyzer = BehavioralAnalyzer(cfg)
    return [analyzer.analyze_candidate(c["candidate"],
                                       [r if isinstance(r, Response) else Response(**r) for r in c["responses"]],
                                       c.get("label", ""))
            for c in data]


def _fmt(v, spec: str = ".1f") -> str:
    return "n/a" if v is None else format(v, spec)


def render_text(rep: dict) -> str:
    bar = lambda v: "#" * int(v / 5) + "." * (20 - int(v / 5))            # noqa: E731
    s, snt = rep["stress"], rep["sentiment"]
    out = ["=" * 78, f"BEHAVIORAL SIGNALS - {rep['candidate']}" + (f"  ({rep['label']})" if rep["label"] else ""),
           "=" * 78,
           f"Behavioral confidence : {_fmt(rep['behavioral_confidence']):>5} / 100   [{rep['band']}]",
           f"Stress (median / peak): {_fmt(s['median']):>5} / "
           + (f"{s['peak']['stress_index']:.1f} on {s['peak']['id']}" if s["peak"] else "none") + f"   [{s['level']}]",
           f"Sentiment (mean)      : {_fmt(snt['mean_compound'], '+.3f'):>6}   [{snt['label']}]",
           "Long pause from       : {:.2f} s mid-clause, {:.2f} s at a sentence end ({})".format(
               rep["pause_profile"]["long_pause_threshold_sec"]["mid_clause"],
               rep["pause_profile"]["long_pause_threshold_sec"]["sentence_end"],
               rep["pause_profile"]["threshold_basis"]),
           "", "Components", "-" * 78]
    for c in COMPONENTS + (["pace"] if "pace" in rep["components"] else []):
        v = rep["components"].get(c)
        out.append(f"  {c.title():<14} " + (f"{v:5.1f}  {bar(v)}  (weight {WEIGHTS.get(c, PACE_WEIGHT):.2f})"
                                           if v is not None else "  n/a  (not assessable)"))
    out += ["", "Per answer", "-" * 78,
            f"  {'ID':<4}{'Type':<23}{'Words':>6}{'Conf':>7}  {'Band':<15}{'Stress':>7}{'Pauses':>7}{'Hedge':>7}{'Tone':>8}"]
    for a in rep["responses"]:
        h = a["hesitation"]
        stress = _fmt(a["stress"]["stress_index"]) if a["stress"] else "-"
        out.append(f"  {a['id']:<4}{a['question_type']:<23}{a['words']:>6}{_fmt(a['confidence']):>7}  {a['band']:<15}"
                   f"{stress:>7}{len(h['long_pauses']):>7}{h['uncertainty_per_100w']:>7.1f}"
                   f"{a['sentiment']['compound']:>+8.2f}")
    if snt["tone_flags"]:
        out += ["", "Tone flags"] + [f"  ~ {f}" for f in snt["tone_flags"]]
    if rep["observations"]:
        out += ["", "Observations for the interviewer"] + [f"  > {o}" for o in rep["observations"]]
    for reason in rep["review_reasons"]:
        out.append(f"  ! {reason}")
    return "\n".join(out)


def render_audit(audit: dict) -> str:
    out = ["=" * 78, "FAIRNESS COUNTERFACTUAL AUDIT  (identical content, one nuisance factor changed; ideal gap = 0)",
           "=" * 78, f"  {'Pair':<27}{'Naive A':>8}{'Naive B':>8}{'Gap':>7}   {'Norm A':>7}{'Norm B':>7}{'Gap':>7}"]
    for r in audit["pairs"]:
        n, m = r["naive"], r["normalized"]
        out.append(f"  {r['pair']:<27}{n['score_a']:>8.1f}{n['score_b']:>8.1f}{n['gap']:>+7.1f}   "
                   f"{m['score_a']:>7.1f}{m['score_b']:>7.1f}{m['gap']:>+7.1f}")
    out.append(f"  Mean |gap|: naive {audit['mean_abs_gap_naive']}  ->  normalised {audit['mean_abs_gap_normalized']}")
    return "\n".join(out)


def build_output_json(reports: list, audit: Optional[dict], cfg: Optional[NormConfig] = None,
                      synthetic: bool = True) -> dict:
    return {
        "meta": {
            "model": "confidence_stress_analyzer", "version": VERSION, "day": 36,
            "data": ("Synthetic transcripts with generated word timings; no real candidate data." if synthetic
                     else "Transcripts supplied with --input."),
            "scale": "0-100 for every component, the stress index and the confidence score; "
                     "sentiment compound -1..+1; null = not assessable",
            "weights": WEIGHTS, "stress_weights": STRESS_WEIGHTS,
            "bands": [{"min": c, "label": n} for c, n in BANDS],
            "stress_bands": [{"min": c, "label": n} for c, n in STRESS_BANDS],
            "normalization_layers": asdict(cfg or NormConfig()),
            "signal_catalogue": SIGNAL_CATALOGUE,
            "calibration_note": ("Thresholds and weights are initial design values, not fitted to rated interviews. "
                                 "Signals are observable speech/text properties, not emotions or honesty."),
        },
        "candidates": json.loads(json.dumps(reports)),
        "fairness_counterfactual_audit": audit,
        "sentiment_topic_neutralisation_demo": topic_sentiment_demo(),
    }


FIGURE_COLORS = {"assertiveness": "#2a78d6", "fluency": "#eb6834", "composure": "#1baf7a",
                 "consistency": "#eda100", "readiness": "#4a3aa8", "pace": "#8a8a8a"}
_DARK_TEXT = {"composure", "consistency"}          # light segments get dark labels


def save_figures(reports: list, audit: Optional[dict], directory: str) -> list:
    """Save the documented charts as PNG files and return their paths:
      confidence_contributions.png  points each component adds to each candidate's score
      stress_by_answer.png          stress index for every answer (* = present-tense stress statement)
      fairness_audit.png            score gap of each counterfactual pair, naive vs normalised
    Uses matplotlib's object API (no pyplot), so no window, display or GUI backend is needed."""
    try:
        from matplotlib import colormaps
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch, Rectangle
    except ImportError:
        raise RuntimeError("matplotlib is required for --figures (pip install matplotlib)") from None
    out_dir = Path(directory)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"cannot create figures directory {out_dir}: {exc}") from None
    written = []

    def save(fig, name: str) -> None:
        path = out_dir / name
        try:
            fig.savefig(path, dpi=150, bbox_inches="tight")
        except OSError as exc:
            raise RuntimeError(f"cannot write {path}: {exc}") from None
        written.append(path)

    if reports:
        # 1) confidence: weight x component, stacked - the segments add up to the score
        order = sorted(reports, key=lambda r: -1.0 if r["behavioral_confidence"] is None
                       else r["behavioral_confidence"])                  # best at the top
        names = COMPONENTS + (["pace"] if any("pace" in r["components"] for r in order) else [])
        fig = Figure(figsize=(10, 1.8 + 0.6 * len(order)))
        ax = fig.subplots()
        for y, rep in enumerate(order):
            live = {c: WEIGHTS.get(c, PACE_WEIGHT) for c in names if rep["components"].get(c) is not None}
            if rep["behavioral_confidence"] is None or not live:
                ax.text(1, y, NOT_ASSESSABLE, va="center", color="#777777")
                continue
            left, total_w = 0.0, sum(live.values())
            for c, w in live.items():
                pts = rep["components"][c] * w / total_w
                ax.barh(y, pts, left=left, height=0.6, color=FIGURE_COLORS[c], edgecolor="white")
                if pts >= 4:
                    ax.text(left + pts / 2, y, f"{pts:.0f}", ha="center", va="center", fontsize=8,
                            fontweight="bold", color="black" if c in _DARK_TEXT else "white")
                left += pts
            ax.text(left + 1, y, f"{rep['behavioral_confidence']:.1f}", va="center", fontweight="bold")
        bands = sorted(BANDS)
        for i, (lo, name) in enumerate(bands):
            hi = bands[i + 1][0] if i + 1 < len(bands) else 100
            if lo > 0:
                ax.axvline(lo, color="#d8d8d0", zorder=0)
            ax.text((lo + hi) / 2, len(order) - 0.35, name, ha="center", fontsize=9, color="#555555")
        ax.set_yticks(range(len(order)), [r["candidate"] for r in order])
        ax.set_ylim(-0.6, len(order) - 0.05)
        ax.set_xlim(0, 108)
        ax.set_xlabel("points contributed (weight x component score)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(handles=[Patch(color=FIGURE_COLORS[c], label=c) for c in names], loc="upper center",
                  bbox_to_anchor=(0.5, -0.14), ncol=len(names), frameon=False)
        save(fig, "confidence_contributions.png")

        # 2) stress: one cell per answer, darker = more strain than the candidate's own baseline
        ids = list(dict.fromkeys(a["id"] for rep in reports for a in rep["responses"]))
        cmap = colormaps["Oranges"]
        fig = Figure(figsize=(2.0 + 1.9 * max(len(ids), 1), 1.6 + 0.6 * len(reports)))
        ax = fig.subplots()
        for i, rep in enumerate(reports):
            y = len(reports) - 1 - i
            by_id = {a["id"]: a for a in rep["responses"]}
            for x, qid in enumerate(ids):
                a = by_id.get(qid)
                value = a["stress"]["stress_index"] if a and a["stress"] else None
                shade = "#eeeeee" if value is None else cmap(0.05 + 0.75 * value / 100.0)
                ax.add_patch(Rectangle((x + 0.02, y + 0.05), 0.96, 0.9, color=shade))
                label = ("-" if a is None else "n/a") if value is None else \
                    f"{value:.0f}" + ("  *" if a["stress"]["verbal_statements"] else "")
                ax.text(x + 0.5, y + 0.5, label, ha="center", va="center",
                        color="white" if value is not None and value >= STRESS_BANDS[0][0] else "black")
        qtypes = {qid: {a["question_type"] for rep in reports for a in rep["responses"] if a["id"] == qid}
                  for qid in ids}
        ax.set_xticks([x + 0.5 for x in range(len(ids))],
                      [qid + (f"\n{next(iter(t)).replace('_', ' ')}" if len(t) == 1 else "")
                       for qid, t in qtypes.items()])
        ax.set_yticks([len(reports) - 1 - i + 0.5 for i in range(len(reports))], [r["candidate"] for r in reports])
        ax.set_xlim(0, max(len(ids), 1))
        ax.set_ylim(0, len(reports))
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Stress index per answer (0-100; darker = more strain than this candidate's own baseline).  "
                      "* = a present-tense stress statement", fontsize=8, color="#777777")
        save(fig, "stress_by_answer.png")

    if audit and audit.get("pairs"):
        # 3) fairness audit: |score gap| between identical-content interviews (ideal 0)
        rows = [(p["pair"], abs(p["naive"]["gap"]), abs(p["normalized"]["gap"])) for p in audit["pairs"]]
        rows.append(("Mean of pairs", audit["mean_abs_gap_naive"], audit["mean_abs_gap_normalized"]))
        fig = Figure(figsize=(10, 1.4 + 0.75 * len(rows)))
        ax = fig.subplots()
        for i, (name, naive_gap, norm_gap) in enumerate(rows):
            y = len(rows) - 1 - i
            for dy, gap, color, label, weight in ((0.19, naive_gap, "#eb6834", "naive (no fairness layers)", "normal"),
                                                  (-0.19, norm_gap, "#2a78d6", "normalised (default)", "bold")):
                ax.barh(y + dy, gap, height=0.34, color=color, label=label if i == 0 else None)
                ax.text(gap + 0.2, y + dy, f"{gap:.1f}", va="center", fontsize=9, fontweight=weight)
        top = max(max(r[1], r[2]) for r in rows)
        ax.set_xlim(0, max(1.0, top * 1.15))
        ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
        ax.set_xlabel("absolute score gap between two interviews with identical content (points; ideal = 0)")
        ax.grid(axis="x", color="#e4e4dc")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False)
        save(fig, "fairness_audit.png")
    return written


# ==========================================================================
# SELF TESTS  (precision corpora first: every false flag costs a candidate)
# ==========================================================================
HEDGE_FREE_EXAMPLES = [
    "What kind of role are you hiring for?", "I made sure the tests passed.", "This kind of work suits me.",
    "I know the codebase well.", "We delivered the project on time.", "It was a new kind of problem for us.",
]
STRESS_FREE_EXAMPLES = [
    "I was nervous before my first presentation, so I rehearsed it twice.",
    "My mentor told me that being nervous is normal.", "I'm sorry to hear that the team was split.",
    "The client was stressed about the deadline, so I sent daily updates.",
]
NOT_CONTRADICTIONS = [
    ["I have five years of experience.", "I have two years of experience in Python."],
    ["I have five years of experience.", "I have over four years of experience."],
    ["I have about five years of experience.", "With my six years of experience I can lead."],
    ["I like working in a team.", "I also enjoy working alone on hard problems."],
    ["I led a team of five on my last project.", "I currently manage eight people."],
    ["My notice period is sixty days.", "My notice period is two months."],
    ["I have never missed a deadline.", "I missed the bus once on the way to a client."],
    ["I have two or three years of experience.", "I have three years of experience."],
    ["We got it done, maybe two days early.", "I had no idea, maybe two people knew about it."],
    ["I have twenty-five years of experience.", "I have twenty five years of experience."],
    ["I have six years of experience in Java.", "I have six years of experience in Java, mostly backend."],
    ["I have five years of experience in total.", "I have five years of experience."],
]
TRUE_CONTRADICTIONS = [
    (["I have five years of experience.", "With my three years of experience I am ready."], "experience"),
    (["I prefer working independently.", "I prefer working in a team."], "preference"),
    (["I enjoy public speaking.", "I don't enjoy public speaking."], "polarity"),
    (["I have never missed a deadline.", "I missed the release deadline by a week."], "never_claim"),
    (["My notice period is thirty days.", "My notice period is three months."], "notice_period"),
    (["I have 2 years of experience, maybe 3."], "self_revision"),
    (["I have twenty-five years of experience.", "I have twenty years of experience."], "experience"),
    (["I have 5 years of experience in Java.", "I have 2 years of experience in Java, mostly backend."], "experience"),
    (["I'd prefer working remotely.", "I prefer working in the office."], "preference"),
    (["I'd rather work alone.", "I prefer working in a team."], "preference"),
    (["I have never missed a deadline.", "I think I missed the deadline once."], "never_claim"),
    (["I have 3 years of experience in total.", "I have 5 years of experience."], "experience"),
]


def self_test() -> int:
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    def contradictions(sentences: list) -> list:
        answers = [(f"Q{k + 1}", Transcript.build(s)) for k, s in enumerate(sentences)]
        return ContradictionDetector().detect(answers)

    print("Self tests")
    check("weights sum to 1.0", abs(sum(WEIGHTS.values()) - 1) < 1e-9 and abs(sum(STRESS_WEIGHTS.values()) - 1) < 1e-9)
    reports = {r["candidate"]: r for r in run(DEMO)}
    vals = [r["behavioral_confidence"] for r in reports.values()]
    vals += [a["confidence"] for r in reports.values() for a in r["responses"]]
    vals += [a["stress"]["stress_index"] for r in reports.values() for a in r["responses"]]
    check("all scores are within 0-100", all(v is not None and 0 <= v <= 100 for v in vals), f"{len(vals)} values")
    conf = {k: v["behavioral_confidence"] for k, v in reports.items()}
    check("ranking: confident > contradicting > hesitant", conf["CAND-3601"] > conf["CAND-3605"] > conf["CAND-3602"],
          str(conf))
    # hesitation patterns
    hd = HesitationDetector(NormConfig())
    fixed = {"sentence_end": 2.0, "mid_clause": 2.0}
    r = Response("t", "I, I think we, we should, the the plan was um fine.")
    h = hd.analyze(Transcript.build(r.text), r, fixed)
    check("repeated words and fillers are detected", len(h["repeated_words"]) == 3 and h["fillers"] == ["um"],
          f"{h['repeated_words']} {h['fillers']}")
    r = Response("t", "It was a... a project, and it was done... then we shipped.")
    h = hd.analyze(Transcript.build(r.text), r, fixed)
    check("trailing off: an ellipsis inside a repeat is not counted twice",
          h["repeated_words"] == ["a... a"] and h["trailing_off"] == 1, f"{h['repeated_words']} {h['trailing_off']}")
    one_line = Transcript.build("Interviewer: Tell me about it. Candidate: I led the migration.").body
    check("speaker labels: a one-line 'Interviewer: ... Candidate: ...' transcript keeps the candidate's words",
          one_line == "I led the migration.", repr(one_line))
    fp = [s for s in HEDGE_FREE_EXAMPLES if find_phrases(Transcript.build(s).low, UNCERTAINTY)]
    check(f"uncertainty: no false hedges in {len(HEDGE_FREE_EXAMPLES)} plain sentences", not fp, str(fp))
    u = find_phrases("i'm not sure, maybe it was fine. i think so.", UNCERTAINTY)
    check("uncertainty: strong hedges weigh 1.0, opinion framing 0.5",
          [x["weight"] for x in u] == [1.0, 1.0, 0.5], str([(x["text"], x["weight"]) for x in u]))
    fp = [s for s in STRESS_FREE_EXAMPLES if find_phrases(Transcript.build(s).low, STRESS_PHRASES)]
    check(f"stress: past narratives are not stress statements ({len(STRESS_FREE_EXAMPLES)} sentences)", not fp, str(fp))
    check("stress: present-tense statements are detected",
          len(find_phrases("sorry, give me a second. i'm a bit nervous.", STRESS_PHRASES)) == 3)
    words = [{"w": w, "start": s, "end": s + 0.2} for w, s in
             (("I", 0.0), ("led", 0.3), ("the", 0.6), ("migration.", 3.4), ("Then", 6.0), ("we", 6.3))]
    rp = Response("t", "I led the migration. Then we", words=words)
    lp = hd.analyze(Transcript.build(rp.text), rp, fixed)["long_pauses"]
    check("long pauses come from word timings; sentence-end pauses count half",
          [(p["position"], p["weight"]) for p in lp] == [("mid-clause", 1.0), ("sentence end", 0.5)],
          str([(p["seconds"], p["position"]) for p in lp]))
    slow_gaps = [(1.6, "done.", "Next"), (1.4, "team.", "We"), (1.8, "day.", "It"), (0.4, "and,", "then")]
    typ = typical_pauses(slow_gaps)
    check("relative threshold: a slow speaker's normal sentence-end pauses are not 'long'",
          long_pause_threshold(typ["sentence_end"], NormConfig()) >= 3.0 and
          long_pause_threshold(typ["sentence_end"], NormConfig.naive()) == 2.0, str(typ))
    rm = Response("t", "I was working on [pause 3.2s] the release [pause] and it shipped.")
    check("text-only input: [pause] markers are used",
          len(hd.analyze(Transcript.build(rm.text), rm, fixed)["long_pauses"]) == 2)
    # sentiment
    se = SentimentEngine()
    check("sentiment: negation flips ('not a problem' is not negative)", se.score("It was not a problem.")["compound"] > 0)
    s1 = se.score("The project was difficult but the result was great.")
    s2 = se.score("The result was great but the project was difficult.")
    check("sentiment: the clause after 'but' dominates", s1["compound"] > 0 > s2["compound"],
          f"{s1['compound']} vs {s2['compound']}")
    t = "The conflict was about priorities, and we resolved it in one meeting."
    a = SentimentEngine(NormConfig.naive()).score(t, "teamwork_culture_fit")["compound"]
    b = se.score(t, "teamwork_culture_fit")["compound"]
    check("sentiment: the question's own topic ('conflict') is neutralised", b > a and "conflict" in
          se.score(t, "teamwork_culture_fit")["topic_terms_neutralised"], f"{a} -> {b}")
    check("sentiment: 'worked hard' is not negative", se.score("I worked hard on it.")["compound"] >= 0)
    check("sentiment: blame toward others is flagged",
          "negative about others" in se.score("My manager was useless and it was their fault.")["flags"])
    tone = se.score("My manager was terrible.")["by_target"]
    check("sentiment: tone toward self vs others is separated", tone["others"] < 0 == tone["self"], str(tone))
    # contradictions
    fp = [p for p in NOT_CONTRADICTIONS if contradictions(p)]
    check(f"contradictions: no false pairs in {len(NOT_CONTRADICTIONS)} compatible statement pairs", not fp, str(fp))
    miss = [(p, k) for p, k in TRUE_CONTRADICTIONS if k not in {c["kind"] for c in contradictions(p)}]
    check(f"contradictions: all {len(TRUE_CONTRADICTIONS)} real contradictions found "
          f"({len({k for _, k in TRUE_CONTRADICTIONS})} kinds)", not miss, str(miss))
    rep_c = contradictions(["I have never missed a deadline.",
                            "I missed the deadline in May. I missed the deadline in June."])
    check("contradictions: one contradiction repeated in an answer is reported once", len(rep_c) == 1,
          str([c["kind"] for c in rep_c]))
    sc = contradictions(["I have 5 years of experience in Java.", "I have 2 years of experience in Java, mostly backend."])
    check("contradictions: scoped experience keeps its scope in the follow-up question",
          bool(sc) and "5 years of experience in java and 2 years of experience in java." in sc[0]["follow_up"],
          sc[0]["follow_up"] if sc else "none")
    c5 = reports["CAND-3605"]["contradictions"]
    check("demo: CAND-3605's three contradictions are found, with follow-up questions",
          sorted(c["kind"] for c in c5) == ["experience", "never_claim", "preference"] and all(c["follow_up"] for c in c5),
          str([c["kind"] for c in c5]))
    # stress and baseline
    st = reports["CAND-3604"]["stress"]
    check("demo: CAND-3604's stress peak is on Q3 (the mistake question)", st["peak"]["id"] == "Q3" and
          st["peak"]["stress_index"] >= 55, str(st))
    slow = reports["CAND-3606"]
    check("demo: the slow, deliberate speaker is not scored as stressed or hesitant",
          slow["stress"]["level"] == "Low" and all(not a["hesitation"]["long_pauses"] for a in slow["responses"]),
          f"stress {slow['stress']['median']}")
    # fairness audit
    aud = counterfactual_audit()
    check("audit: normalisation shrinks the mean gap", aud["mean_abs_gap_normalized"] < aud["mean_abs_gap_naive"],
          f"{aud['mean_abs_gap_naive']} -> {aud['mean_abs_gap_normalized']}")
    # speaking faster shortens the words but not the pauses, so the relative rate
    # shift between answers moves very slightly; the score must stay within 1 point
    check("pace invariance: identical words and pauses at 175 vs 115 wpm score within 1 point",
          abs(aud["pairs"][1]["normalized"]["gap"]) <= 1.0, str(aud["pairs"][1]["normalized"]))
    # robustness
    an = BehavioralAnalyzer()
    empty = an.analyze_candidate("E", [Response("Q1", ""), Response("Q2", "[inaudible]")])
    check("silent / empty answers are not scored and do not crash",
          empty["behavioral_confidence"] is None and empty["band"] == NOT_ASSESSABLE and empty["human_review_recommended"])
    rejected = 0
    for kw in ({"latency_sec": -1}, {"question_type": "Teamwork"}, {"transcript_style": "summary"}, {"text": 5},
               {"words": [{"w": "hi", "start": 2.0, "end": 1.0}]},
               {"words": [{"w": "a", "start": 1.0, "end": 1.1}, {"w": "b", "start": 0.5, "end": 0.6}]}):
        try:
            Response("Q", **({"text": "I led it."} | kw))
        except (TypeError, ValueError):
            rejected += 1
    check("invalid values (latency, type, style, text, word timings) are rejected", rejected == 6, f"{rejected}/6")
    bad_ids = 0
    for make in (lambda: Response("", "I led it."), lambda: Response(None, "I led it."),
                 lambda: an.analyze_candidate("D", [Response("Q1", "I led it."), Response("Q1", "We shipped it.")])):
        try:
            make()
        except ValueError:
            bad_ids += 1
    check("empty and duplicate response ids are rejected", bad_ids == 3, f"{bad_ids}/3")
    one = run(DEMO[:1])[0]["behavioral_confidence"]
    check("deterministic: same input, same output", one == run(DEMO[:1])[0]["behavioral_confidence"])
    print(f"{sum(checks)}/{len(checks)} checks passed")
    return 0 if all(checks) else 1


# ==========================================================================
# CLI
# ==========================================================================
def main(argv: Optional[list] = None) -> int:
    """Exit codes: 0 success, 1 a self-test failed, 2 bad input / output / missing matplotlib."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Day 36 - confidence & stress indicators")
    ap.add_argument("--input", help="JSON file with candidates/responses (default: demo data)")
    ap.add_argument("--json", help="write reports + audit to this JSON file")
    ap.add_argument("--figures", help="directory to write PNG charts")
    ap.add_argument("--audit", action="store_true", help="print the fairness counterfactual audit")
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks and exit")
    ap.add_argument("--no-normalize", action="store_true", help="switch every fairness layer off (naive baseline)")
    ap.add_argument("--quiet", action="store_true", help="do not print per-candidate reports")
    args = ap.parse_args(argv)
    if args.selftest:
        return self_test()
    try:
        data = load_candidates(args.input) if args.input else DEMO
    except InputError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    cfg = NormConfig.naive() if args.no_normalize else NormConfig()
    reports = run(data, cfg)
    if not args.quiet:
        for rep in reports:
            print(render_text(rep), end="\n\n")
    audit = counterfactual_audit() if (args.audit or args.json or args.figures) else None
    if args.audit:
        print(render_audit(audit))
    if args.figures:
        try:
            written = save_figures(reports, audit, args.figures)
        except RuntimeError as exc:
            print(f"Figures error: {exc}", file=sys.stderr)
            return 2
        print(f"Figures written to {Path(args.figures)}: {', '.join(p.name for p in written)}")
    if args.json:
        out = Path(args.json)
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(build_output_json(reports, audit, cfg, synthetic=not args.input), indent=2,
                                      ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            print(f"Cannot write {out}: {exc}", file=sys.stderr)
            return 2
        print(f"JSON written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
