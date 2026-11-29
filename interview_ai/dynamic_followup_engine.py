#!/usr/bin/env python3
"""
Day 34 - Dynamic Follow-Up Logic
=================================
Zecpath AI Recruitment Platform

Objective: enable adaptive questioning based on candidate responses. The
engine reads each answer, decides whether a follow-up is needed, chooses
*which kind* of follow-up, adapts difficulty to the candidate, never repeats
itself, and keeps a resumable record of the whole conversation.

Deliverables produced by this file (+ the companion Word report):
    1. Follow-up engine module        -> ResponseAnalyzer, FollowUpGenerator,
                                         FollowUpEngine, RepetitionGuard
    2. Adaptive questioning framework -> DifficultyAdapter, tiered question
                                         bank, AdaptiveQuestioningFramework
                                         (start / submit loop)
    3. Decision tree logic            -> DecisionTree: declarative, exportable
                                         to JSON, and every decision carries
                                         the path of nodes that produced it
    4. followup_engine_report.json    -> tree, config, template library, demo
                                         interviews, self-test results

Brief -> code map (the Day 34 tasks)
---------------------------------------------------------------------------
  detect incomplete / vague answers -> ResponseAnalyzer: hedge / vague-word
                                       lexicons, 8 answer-element detectors,
                                       specificity, then 0-1 scores
  clarification trigger             -> tree leaves  CLARIFICATION (C1-C3, M2, M3)
  deepening trigger                 -> tree leaves  DEEPENING     (M3, Q3)
  example-based trigger             -> tree leaves  EXAMPLE       (M1, Q1)
  simple response -> deeper probe   -> tree node Q3  is_simple           -> DEEPENING
  confident response -> scenario    -> tree node Q2  confident_and_deep  -> SCENARIO
  prevent repetitive questioning    -> six layers: template reuse, near-duplicate
                                       wording, one type per topic, one ask per
                                       element, stall + topic limit, budgets
  conversation state tracking       -> ConversationState / TopicThread / Turn
                                       (plain data: JSON round-trip, resumable)

Design notes
---------------------------------------------------------------------------
  * Rule / lexicon based on purpose: every score traces to a pattern, every
    threshold lives in CONFIG, every decision records its tree path. There is
    no model to train and nothing to explain away.
  * Thread-cumulative vs per-answer: *completeness* and *depth* are judged on
    everything the candidate has said on a topic (so the same element is never
    asked for twice); the *quality* that drives the ability estimate is judged
    on the current answer only (so a hedgy follow-up cannot borrow the primary
    answer's substance).
  * Two levels of "difficulty": the level picks the tier of the next primary
    question and of the follow-up wording; the answer itself picks the follow-up
    TYPE (simple -> deepen, confident -> scenario).

Only the standard library is needed for the engine. matplotlib is optional
and is used only by `--figures DIR` to render the documentation diagrams.

Run:
    python dynamic_followup_engine.py                  # demo + self-test + JSON
    python dynamic_followup_engine.py --figures figs   # also render diagrams
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import textwrap
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

__version__ = "1.0.0"

# =============================================================================
# 1. CONFIGURATION  (every threshold in one place - tune here, not in logic)
# =============================================================================
# Level-keyed maps use string keys so the same dict round-trips through JSON.

CONFIG = {
    "analysis": {
        "follow_up_min_words": 10,      # follow-up answers are naturally shorter
        "non_answer_max_words": 8,      # "I don't know" only counts when short
        "relevance_min": 0.25,          # below this (and no substance) -> off-topic
        "relevance_saturation_hits": 2, # topic-word hits that give relevance 1.0
        "vague_threshold": 0.50,
        "min_length_factor": 0.40,      # < 40% of expected words -> incomplete
        "evidence_specificity": 0.35,   # below this, a claim has no evidence
        "confident_threshold": 0.60,
        "confident_depth_margin": 0.15, # depth must beat the level's bar by this
        "depth_bar": {"1": 0.30, "2": 0.40, "3": 0.50},
        "weak_ownership_we_min": 2,
        "weak_ownership_ratio": 0.34,
        "stall_min_gain": 0.05,         # quality gain a repair follow-up must earn
        "stall_quality_ceiling": 0.60,  # ...unless the answer is already good
        "non_answer_quality": 0.05,
    },
    "budget": {
        "max_follow_ups_per_interview": 8,
        # per-phase caps stop early topics from starving the closing questions
        "per_phase": {"introduction": 1, "core_hr": 6, "closing": 1},
        "default_follow_ups_per_thread": 2,
    },
    "repetition": {"similarity_threshold": 0.55},
    "difficulty": {
        "start_level": 1,
        "start_ability": 0.50,
        "ema_alpha": 0.50,
        "promote_at": {"1": 0.60, "2": 0.75},    # ability needed to move up
        "demote_below": {"2": 0.45, "3": 0.65},  # ability that forces a drop
    },
}

# =============================================================================
# 2. TAXONOMY
# =============================================================================

class Category(str, Enum):                      # same six as Day 33
    SELF_INTRODUCTION = "self_introduction"
    CAREER_JOURNEY = "career_journey"
    STRENGTHS_WEAKNESSES = "strengths_weaknesses"
    TEAMWORK_CULTURE_FIT = "teamwork_culture_fit"
    CAREER_GOALS = "career_goals"
    AVAILABILITY_COMMITMENT = "availability_commitment"


class Phase(str, Enum):
    INTRODUCTION = "introduction"
    CORE_HR = "core_hr"
    CLOSING = "closing"


class FollowUpType(str, Enum):
    CLARIFICATION = "clarification"   # answer unclear / partial / off-topic
    DEEPENING = "deepening"           # answer fine but shallow -> probe why/how
    EXAMPLE = "example"               # claim made without concrete evidence
    SCENARIO = "scenario"             # confident answer -> hypothetical challenge
    ADVANCE = "advance"               # no follow-up: move to the next topic


# Answer elements a response can contain. Each primary question lists the
# subset it requires; missing ones steer which follow-up is chosen.
ELEMENTS = ("claim", "context", "action", "example", "result",
            "reasoning", "reflection", "plan", "timeline")
DEPTH_ITEMS = {"result", "reasoning", "reflection", "plan"}
MISSING_PHRASE = {
    "claim": "the main point you would like me to take away",
    "context": "the situation and where it happened",
    "action": "what you personally did",
    "example": "a specific example",
    "result": "the outcome",
    "reasoning": "the thinking behind it",
    "reflection": "what you learned from it",
    "plan": "your concrete plan",
    "timeline": "your timeline",
    "detail": "a bit more detail",
}


@dataclass(frozen=True)
class CategoryProfile:
    topic: str                 # noun phrase used inside follow-up wording
    min_words: int             # expected length of a full primary answer
    evidence_expected: bool    # should the answer be backed by a real example?
    deepen_expected: bool      # is a "why/how" probe meaningful here?
    follow_up_limit: int       # max follow-ups on this topic
    keywords: Tuple[str, ...]  # topic vocabulary for the relevance check


CATEGORY_PROFILE: Dict[Category, CategoryProfile] = {
    Category.SELF_INTRODUCTION: CategoryProfile(
        "your background", 25, False, False, 1,
        ("background", "experience", "study", "degree", "graduate", "work", "role",
         "skill", "engineer", "developer", "analyst", "college", "university",
         "year", "currently", "introduce", "profession", "career", "intern")),
    Category.CAREER_JOURNEY: CategoryProfile(
        "your career journey", 30, True, True, 2,
        ("career", "journey", "role", "job", "company", "move", "switch", "join",
         "promote", "growth", "path", "decision", "intern", "project", "learn",
         "start", "transition", "position", "experience", "study")),
    Category.STRENGTHS_WEAKNESSES: CategoryProfile(
        "your strengths and growth areas", 30, True, True, 2,
        ("strength", "weakness", "good", "skill", "improve", "growth", "learning",
         "work", "feedback", "better", "grow", "develop", "patience", "communication",
         "delegate", "focus", "management")),
    Category.TEAMWORK_CULTURE_FIT: CategoryProfile(
        "your experience working in a team", 30, True, True, 2,
        ("team", "colleague", "collaborate", "group", "disagree", "conflict",
         "together", "culture", "project", "coordinate", "stakeholder", "manager",
         "member", "peer", "cooperate", "communicate", "role")),
    Category.CAREER_GOALS: CategoryProfile(
        "your career goals", 25, False, True, 2,
        ("goal", "future", "plan", "grow", "learn", "aspire", "lead", "senior",
         "year", "certification", "aim", "skill", "role", "career", "manager",
         "expertise", "become", "want", "hope")),
    Category.AVAILABILITY_COMMITMENT: CategoryProfile(
        "your availability to join", 6, False, False, 1,
        ("notice", "join", "available", "availability", "immediately", "week", "day",
         "month", "period", "serve", "relieve", "commitment", "exam", "offer",
         "soon", "start", "date")),
}

# =============================================================================
# 3. TEXT UTILITIES + LEXICONS  (deterministic, auditable, English-only)
# =============================================================================

_STOP = frozenset("""a an the and or but if of to in on at for with from by as is are was were be been being
i me my we our us you your it its this that these those there here do does did have has had not no so
than then too very can could would should will just about into over out up down what which who whom how
why when where also more most some any each one""".split())


def _norm(text: str) -> str:
    return (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"'))


def _tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*%?", _norm(text))


def _stem(word: str) -> str:
    w = word.lower()
    for suf in ("ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def _content_stems(text: str) -> Set[str]:
    return {_stem(t) for t in _tokens(text)
            if len(t) > 2 and t.lower() not in _STOP and not t.isdigit()}


def similarity(a: str, b: str) -> float:
    """Jaccard overlap of content stems - the semantic-duplicate check."""
    sa, sb = _content_stems(a), _content_stems(b)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


HEDGES = ["i guess", "i suppose", "maybe", "perhaps", "probably", "not sure",
          "not really sure", "not certain", "hard to say", "don't really know",
          "don't know", "do not know", "something like that", "or something",
          "or whatever", "kind of", "sort of", "i think maybe", "might be",
          "could be", "if i remember", "i can't remember", "i feel like", "somewhat"]
VAGUE_WORDS = ["stuff", "things", "thing", "somehow", "etc", "whatever", "various",
               "fine", "okay", "normal", "nice", "and so on", "and all", "a bit"]
FILLERS = r"\b(?:um+|uh+|erm|er|hmm+|you know|i mean)\b"
ASSERTIVE = ["i led", "i owned", "i ensured", "i drove", "i took ownership", "i decided",
             "i delivered", "i'm confident", "i am confident", "i'm proud", "i am proud",
             "i was responsible", "definitely", "certainly", "absolutely", "successfully",
             "without a doubt", "i'm certain", "i am certain"]
NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "fifteen", "twenty", "thirty", "forty", "fifty",
                "sixty", "ninety", "hundred", "thousand", "dozen", "percent"}
DOMAIN_TERMS = {"python", "java", "javascript", "sql", "api", "aws", "azure", "gcp", "docker",
                "kubernetes", "react", "django", "flask", "pandas", "database", "pipeline",
                "model", "dashboard", "deployment", "microservice", "backend", "frontend",
                "cloud", "server", "algorithm", "dataset", "tableau", "excel", "budget",
                "revenue", "kpi", "roadmap", "stakeholder", "client", "vendor", "campaign",
                "sales", "migration", "incident", "release", "sprint", "agile", "scrum",
                "crm", "erp", "forecast", "analytics", "automation", "module", "checkout",
                "payment", "survey", "marketing", "internship", "certification"}

_ACTION_VERBS = (r"(?:led|lead|built|designed|developed|implemented|created|managed|organi[sz]ed|"
                 r"resolved|coordinated|wrote|launched|owned|proposed|negotiated|mentored|automated|"
                 r"improved|fixed|analy[sz]ed|delivered|handled|set up|took|drove|ran|planned|shipped|"
                 r"deployed|migrated|presented|trained|reduced|increased|introduced|initiated|studied|"
                 r"completed|joined|founded|started|supported|contributed|tested|prepared|"
                 r"worked on|worked with|worked as|was responsible|was in charge|was the)")
# "action" = the candidate personally did something. Broad on purpose: any first-person
# past-tense verb ("I moved", "I noticed") except attitude verbs ("I wanted", "I felt").
# _ACTION_VERBS (curated) is only used to pick a quotable anchor phrase.
_NOT_ACTIONS = r"(?:wanted|needed|hoped|liked|loved|enjoyed|believed|felt|seemed|guessed|supposed|wished|preferred)"
_PAST_IRREG = (r"did|chose|took|made|led|built|wrote|ran|set|drove|got|won|began|gave|found|taught|held|kept|"
               r"met|sent|spoke|became|brought|caught|knew|left|paid|read|saw|sold|thought|went|came")
_RX = {
    "action": re.compile(rf"\bi(?:'ve| have| had| also| then| personally| mostly)?\s+(?!{_NOT_ACTIONS}\b)"
                         rf"(?:\w+ed|{_PAST_IRREG}|was responsible|was in charge)\b|\bmy role (?:was|is)\b"),
    "result": re.compile(r"\b(?:result(?:ed|ing)? in|led to|as a result|which (?:reduced|increased|improved|"
                         r"saved|cut|boosted|helped|allowed)|reduc(?:ed|ing)|increas(?:ed|ing)|improved|"
                         r"saved|boosted|achiev(?:ed|ing)|deliver(?:ed|ing)|won|successfully|on time|"
                         r"ahead of (?:time|schedule)|outcome|impact)\b|\d\s*%|\bpercent\b"),
    "example": re.compile(r"\b(?:for example|for instance|such as|e\.g\.|one time|once\b|a time (?:when|i)|"
                          r"there was a (?:time|situation|project|case)|last (?:year|month|quarter|week|summer|semester|term)|"
                          r"in (?:my|our) (?:last|previous|current|final|first) (?:role|job|project|company|"
                          r"internship|year)|when i)\b"),
    "reasoning": re.compile(r"\b(?:because|since|so that|in order to|the reason|which is why|that's why|"
                            r"that is why|therefore|so i|i chose|i decided|i opted|my thinking|my reasoning|"
                            r"to ensure|trade-?offs?|instead of|rather than|given that|as it was)\b"),
    "reflection": re.compile(r"\b(?:learn(?:ed|t)|realis?ed|in hindsight|looking back|next time|"
                             r"would (?:do|change|handle|approach)|working on|work on|need to (?:grow|improve|work)|"
                             r"weakness|areas? (?:to|for|of) (?:improve|growth)|still (?:learning|working|building)|"
                             r"growth area|feedback)\b"),
    "plan": re.compile(r"\b(?:plan(?:ning|s)? to|i will|i'll|next (?:step|year|few|three)|by (?:20\d\d|next)|"
                       r"enrol(?:l|led)|certification|course|roadmap|working (?:toward|towards)|aim(?:ing)? to|"
                       r"currently (?:learning|preparing|studying)|every (?:day|week)|already (?:started|learning))\b"),
    "timeline": re.compile(r"\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|"
                           r"forty[- ]five|forty|sixty|ninety)\s*(?:business\s+)?(?:days?|weeks?|months?|years?)\b|"
                           r"\bimmediate(?:ly)?\b|\bright away\b|\bnext (?:week|month)\b|\bfrom (?:monday|"
                           r"tuesday|wednesday|thursday|friday)\b|\b(?:january|february|march|april|may|june|july|"
                           r"august|september|october|november|december)\b"),
    "context": re.compile(r"\b(?:(?:19|20)\d\d|\d+\s*\+?\s*(?:years?|months?)|(?:two|three|four|five|six|seven|"
                          r"eight|nine|ten)\s+years?|my (?:previous|last|current|final|first) (?:role|job|company|"
                          r"project|internship|team|manager|employer)|college|university|school|degree|b\.?tech|"
                          r"mba|graduat\w+|internships?|startup|company|firm|employer|team of|group of|project|"
                          r"client|currently|previous)\b"),
    "non_answer": re.compile(r"(?:^|\b)(?:(?:i\s+)?(?:don't|do not|dont)\s+(?:really\s+)?(?:know|remember|recall)|"
                             r"no idea|not sure|can't say|cannot say|pass|skip|nothing|n/?a|no comment|"
                             r"haven't thought|have not thought|i have no|nope)\b"),
}
_HEDGE_RX = re.compile(r"\b(?:" + "|".join(re.escape(h) for h in sorted(HEDGES, key=len, reverse=True)) + r")\b", re.I)
_VAGUE_RX = re.compile(r"\b(?:" + "|".join(re.escape(v) for v in sorted(VAGUE_WORDS, key=len, reverse=True)) + r")\b", re.I)
_ASSERT_RX = re.compile(r"\b(?:" + "|".join(re.escape(v) for v in sorted(ASSERTIVE, key=len, reverse=True)) + r")\b", re.I)
_FILLER_RX = re.compile(FILLERS, re.I)
_I_RX = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|myself)\b", re.I)
_WE_RX = re.compile(r"\b(?:we|we're|we've|we'd|we'll|our|us|ours|the team)\b", re.I)
_ANCHOR_RX = re.compile(rf"\b(I(?:'ve| have| had| also| then)?\s+{_ACTION_VERBS}\s+(?:[\w'\-]+\s+){{0,6}}[\w'\-]+)")
_ANCHOR_CUT = re.compile(r"\s+(?:and|but|because|which|so|that|when|while|where)\b.*$", re.I)
_CAT_STEMS = {c: {_stem(k) for k in p.keywords} for c, p in CATEGORY_PROFILE.items()}


def _proper_nouns(text: str) -> List[str]:
    out = []
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9&.\-]*\b", _norm(text)):
        w = m.group().rstrip(".")
        if w in {"I"}:
            continue
        prefix = _norm(text)[: m.start()].rstrip()
        if not prefix or prefix[-1] in ".!?:\n":
            continue
        out.append(w)
    return out


# =============================================================================
# 4. CONVERSATION STATE  (Day 34: "add conversation state tracking")
# =============================================================================

@dataclass
class Turn:
    """One asked question + its captured response, assessment and decision."""
    turn_id: int
    question_id: str
    thread_id: str
    kind: str                       # "primary" or a FollowUpType value
    category: str
    phase: str
    level: int                      # difficulty level in force when asked
    text: str
    template_id: str
    required: List[str]
    min_words: int
    response_text: Optional[str] = None
    assessment: Optional[dict] = None
    decision: Optional[dict] = None


@dataclass
class TopicThread:
    """All turns about ONE primary question: the primary + its follow-ups."""
    thread_id: str
    category: str
    primary_question_id: str
    required: List[str]
    covered: List[str] = field(default_factory=list)      # cumulative elements
    follow_ups: List[str] = field(default_factory=list)   # types asked, in order
    asked_targets: List[str] = field(default_factory=list)  # elements already asked for
    follow_up_limit: int = 2
    last_quality: Optional[float] = None
    stalled: bool = False
    status: str = "open"                                  # open | closed
    close_reason: Optional[str] = None


@dataclass
class ConversationState:
    candidate_id: str
    name: str
    experience_level: str
    role_type: str
    phase: str = Phase.INTRODUCTION.value
    cursor_phase: int = 0            # position in the phase plan (resumable)
    cursor_slot: int = 0
    turns: List[Turn] = field(default_factory=list)
    threads: List[TopicThread] = field(default_factory=list)
    asked_template_ids: List[str] = field(default_factory=list)
    asked_texts: List[str] = field(default_factory=list)
    follow_up_total: int = 0
    ability: float = CONFIG["difficulty"]["start_ability"]
    level: int = CONFIG["difficulty"]["start_level"]
    trajectory: List[dict] = field(default_factory=list)  # per-response ability/level
    guard_counts: Dict[str, int] = field(default_factory=dict)
    current_question_id: Optional[str] = None
    completed: bool = False

    # -- helpers -------------------------------------------------------------
    def count(self, event: str) -> None:
        self.guard_counts[event] = self.guard_counts.get(event, 0) + 1

    def current_turn(self) -> Optional[Turn]:
        return next((t for t in self.turns if t.question_id == self.current_question_id), None)

    def thread_of(self, turn: Turn) -> TopicThread:
        return next(t for t in self.threads if t.thread_id == turn.thread_id)

    def add_turn(self, *, thread: TopicThread, kind: str, category: str, text: str,
                 template_id: str, required: List[str], min_words: int) -> Turn:
        n = len(self.turns) + 1
        turn = Turn(turn_id=n, question_id=f"Q{n:02d}", thread_id=thread.thread_id, kind=kind,
                    category=category, phase=self.phase, level=self.level, text=text,
                    template_id=template_id, required=list(required), min_words=min_words)
        self.turns.append(turn)
        self.asked_template_ids.append(template_id)
        self.asked_texts.append(text)
        self.current_question_id = turn.question_id
        return turn

    # -- (de)serialisation: the state is plain data, so it can be stored
    #    between HTTP requests and the interview resumed later -----------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ConversationState":
        d = copy.deepcopy(d)
        turns = [Turn(**t) for t in d.pop("turns")]
        threads = [TopicThread(**t) for t in d.pop("threads")]
        return cls(turns=turns, threads=threads, **d)


# =============================================================================
# 5. RESPONSE ANALYZER  (Day 34: "detect incomplete or vague answers")
# =============================================================================

@dataclass
class AnswerAssessment:
    word_count: int
    sentence_count: int
    hedges: List[str]
    generic_terms: List[str]
    fillers: int
    i_count: int
    we_count: int
    ownership_ratio: float
    weak_ownership: bool
    elements: List[str]              # elements found in THIS response
    covered: List[str]               # cumulative for the thread (incl. this one)
    missing: List[str]               # required elements still absent
    is_non_answer: bool
    is_off_topic: bool
    relevance: float
    specificity: float
    vagueness: float
    length_factor: float
    completeness: float
    depth: float                     # thread-cumulative: is the TOPIC covered deeply?
    own_depth: float                 # this response only: what did THIS answer add?
    confidence: float
    quality: float                   # this response only -> feeds the ability estimate
    anchor: Optional[str] = None
    hedge_quote: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, 3)
        return d


class ResponseAnalyzer:
    """Turns raw answer text into measurable signals and 0-1 scores. Rule /
    lexicon based on purpose: every number can be traced to a pattern, and
    every threshold lives in CONFIG['analysis']."""

    def __init__(self, cfg: dict = CONFIG["analysis"]):
        self.cfg = cfg

    def analyze(self, turn: Turn, response_text: str, covered: Set[str]) -> AnswerAssessment:
        c = self.cfg
        raw = _norm(response_text or "")
        low = raw.lower()
        toks = _tokens(raw)
        words = len(toks)
        sentences = max(1, len([s for s in re.split(r"[.!?]+", raw) if s.strip()])) if words else 0

        hedge_m = [m.group() for m in _HEDGE_RX.finditer(raw)]
        generic_m = [m.group().lower() for m in _VAGUE_RX.finditer(raw)]
        fillers = len(_FILLER_RX.findall(raw))
        assertive = len(_ASSERT_RX.findall(raw))
        i_count, we_count = len(_I_RX.findall(raw)), len(_WE_RX.findall(raw))
        ownership = i_count / (i_count + we_count) if (i_count + we_count) else 0.5

        # specificity items: numbers, proper nouns, domain terms (all distinct)
        nums = re.findall(r"\b\d[\d,.]*%?", raw)
        num_words = [t for t in (x.lower() for x in toks) if t in NUMBER_WORDS]
        proper = _proper_nouns(raw)
        domain_stems = {_stem(d) for d in DOMAIN_TERMS}
        domain = {_stem(t) for t in toks if _stem(t) in domain_stems}
        specificity = min(1.0, (len(nums) + len(num_words) + len(set(proper)) + len(domain)) / 4.0)

        found = {name for name in ("action", "result", "example", "reasoning", "reflection",
                                    "plan", "timeline", "context") if _RX[name].search(low)}
        # a named organisation / tool, or two domain terms, is concrete setting without a keyword
        if "context" not in found and (proper or len(domain) >= 2):
            found.add("context")
        # a narrated situation (own action + setting + concrete detail) counts as an example
        if ("example" not in found and {"action", "context"} <= found and words >= 15
                and specificity >= 0.25):
            found.add("example")

        # relevance = how many topic words (question + category vocabulary) appear
        topic = _content_stems(turn.text) | _CAT_STEMS[Category(turn.category)]
        hits = len(_content_stems(raw) & topic)
        relevance = min(1.0, hits / c["relevance_saturation_hits"])
        substantive = found & {"action", "result", "reasoning", "reflection", "plan", "timeline"}
        is_off_topic = words > 0 and relevance < c["relevance_min"] and not substantive
        if relevance >= c["relevance_min"] and words >= 4:
            found.add("claim")

        non_answer = (words == 0
                      or (words <= c["non_answer_max_words"] and bool(_RX["non_answer"].search(low)))
                      or (words <= 2 and relevance == 0 and not substantive))
        if non_answer:
            found = set()

        scale = 12.0 / max(words, 12)
        vagueness = (0.45 * min(1.0, len(hedge_m) * scale)
                     + 0.30 * min(1.0, len(generic_m) * scale / 1.5)
                     + 0.25 * (1.0 - specificity))
        if non_answer:
            vagueness = 1.0

        cov = set(covered) | found
        req = list(turn.required)
        missing = [e for e in req if e not in cov]
        coverage = (len(req) - len(missing)) / len(req) if req else 1.0
        length_factor = min(1.0, words / turn.min_words) if turn.min_words else 1.0
        completeness = coverage * (0.6 + 0.4 * length_factor)

        richness = min(1.0, words / (2.0 * turn.min_words)) if turn.min_words else 1.0

        def _depth(elems: Set[str]) -> float:
            return (0.25 * ("reasoning" in elems) + 0.20 * ("result" in elems) + 0.15 * ("reflection" in elems)
                    + 0.15 * ("action" in elems) + 0.15 * specificity + 0.10 * richness)
        depth, own_depth = _depth(cov), _depth(found)

        confidence = (0.30 + 0.10 * min(3, assertive) + 0.20 * ownership + 0.15 * specificity
                      + 0.10 * ("result" in found) - 0.125 * min(2, len(hedge_m)) - 0.05 * min(2, fillers))
        confidence = max(0.0, min(1.0, confidence))

        # Quality judges THIS response only, so a hedgy follow-up cannot borrow the
        # primary answer's substance. A primary answer is judged on completeness; a
        # follow-up answer on whether it responded (long enough, on topic).
        responsive = completeness if turn.kind == "primary" else length_factor * (0.5 + 0.5 * relevance)
        quality = (0.35 * responsive + 0.20 * (1 - vagueness) + 0.25 * own_depth
                   + 0.10 * confidence + 0.10 * specificity)
        if non_answer:
            quality = c["non_answer_quality"]
        quality = max(0.0, min(1.0, quality))

        weak_own = we_count >= c["weak_ownership_we_min"] and ownership < c["weak_ownership_ratio"]
        # anchor = the longest quotable "I <did something ...>" phrase (>= 5 words), so a
        # follow-up can quote the candidate's own words back to them
        cands = [_ANCHOR_CUT.sub("", m.group(1)).strip() for m in _ANCHOR_RX.finditer(raw)]
        cands = [c_ for c_ in cands if len(c_.split()) >= 5]
        anchor = max(cands, key=lambda c_: len(c_.split())) if cands else None
        return AnswerAssessment(
            word_count=words, sentence_count=sentences, hedges=[h.lower() for h in hedge_m],
            generic_terms=generic_m, fillers=fillers, i_count=i_count, we_count=we_count,
            ownership_ratio=ownership, weak_ownership=weak_own, elements=sorted(found),
            covered=sorted(cov), missing=missing, is_non_answer=non_answer, is_off_topic=is_off_topic,
            relevance=relevance, specificity=specificity, vagueness=vagueness,
            length_factor=length_factor, completeness=completeness, depth=depth,
            own_depth=own_depth, confidence=confidence, quality=quality, anchor=anchor,
            hedge_quote=hedge_m[0] if hedge_m else None)


# =============================================================================
# 6. DECISION TREE  (Day 34 deliverable: "decision tree logic")
# =============================================================================
# The tree is DATA: nodes reference named predicates + parameters. It can be
# exported to JSON, reloaded, drawn as a diagram, and every decision returns
# the path of (node, condition, yes/no) that produced it.

@dataclass
class DecisionContext:
    a: AnswerAssessment
    thread: TopicThread
    state: ConversationState
    turn: Turn
    profile: CategoryProfile
    level: int


PREDICATES: Dict[str, Callable] = {
    "budget_exhausted": lambda c, limit, per_phase: (
        c.state.follow_up_total >= limit
        or sum(1 for t in c.state.turns if t.kind != "primary" and t.phase == c.turn.phase)
        >= per_phase.get(c.turn.phase, limit)),
    "depth_cap_reached": lambda c: len(c.thread.follow_ups) >= c.thread.follow_up_limit,
    "thread_stalled": lambda c: c.thread.stalled,
    "is_non_answer": lambda c: c.a.is_non_answer,
    "is_off_topic": lambda c: c.a.is_off_topic,
    "is_vague": lambda c, threshold: c.a.vagueness >= threshold,
    "is_incomplete": lambda c, min_length_factor: bool(c.a.missing) or c.a.length_factor < min_length_factor,
    "missing_example": lambda c: "example" in c.a.missing,
    "missing_action": lambda c: "action" in c.a.missing,
    "missing_depth_items": lambda c: bool(set(c.a.missing) & DEPTH_ITEMS),
    "unsupported_claim": lambda c, specificity_lt: (c.profile.evidence_expected
                                                     and "example" not in c.a.covered
                                                     and c.a.specificity < specificity_lt),
    "confident_and_deep": lambda c, confidence_gte, depth_margin, depth_bar: (
        c.a.confidence >= confidence_gte
        and c.a.depth >= depth_bar[str(c.level)] + depth_margin
        and bool({"reasoning", "reflection"} & set(c.a.covered))),
    "is_simple": lambda c, depth_bar: c.profile.deepen_expected and (
        c.a.depth < depth_bar[str(c.level)]
        or not ({"reasoning", "reflection"} & set(c.a.covered))),
}


@dataclass
class TreeNode:
    node_id: str
    description: str
    condition: Optional[str] = None            # predicate name (internal nodes)
    params: Dict = field(default_factory=dict)
    yes: Optional[str] = None
    no: Optional[str] = None
    action: Optional[str] = None               # leaf: FollowUpType value
    reason: Optional[str] = None               # leaf: why
    fallbacks: List[dict] = field(default_factory=list)  # leaf: used if `action` repeats

    @property
    def is_leaf(self) -> bool:
        return self.condition is None


class DecisionTree:
    def __init__(self, nodes: List[TreeNode], root: str):
        self.nodes: Dict[str, TreeNode] = {n.node_id: n for n in nodes}
        if len(self.nodes) != len(nodes):
            dupes = sorted({n.node_id for n in nodes if sum(m.node_id == n.node_id for m in nodes) > 1})
            raise ValueError(f"duplicate node ids: {dupes}")
        self.root = root
        self.validate()

    def validate(self) -> None:
        if self.root not in self.nodes:
            raise ValueError(f"root {self.root!r} is not a node of the tree")
        seen, stack = set(), [self.root]
        while stack:
            nid = stack.pop()
            if nid in seen:
                raise ValueError(f"cycle or shared node at {nid}")
            seen.add(nid)
            n = self.nodes[nid]
            if n.is_leaf:
                if n.action is None:
                    raise ValueError(f"leaf {nid} has no action")
                continue
            if n.condition not in PREDICATES:
                raise ValueError(f"{nid}: unknown predicate {n.condition}")
            if n.yes not in self.nodes or n.no not in self.nodes:
                raise ValueError(f"{nid}: dangling branch")
            stack += [n.yes, n.no]
        if seen != set(self.nodes):
            raise ValueError(f"unreachable nodes: {set(self.nodes) - seen}")

    def decide(self, ctx: DecisionContext) -> Tuple[TreeNode, List[str]]:
        node, path = self.nodes[self.root], []
        while not node.is_leaf:
            result = bool(PREDICATES[node.condition](ctx, **node.params))
            path.append(f"{node.node_id}:{node.condition}={'yes' if result else 'no'}")
            node = self.nodes[node.yes if result else node.no]
        path.append(f"{node.node_id}:{node.action}/{node.reason}")
        return node, path

    def to_dict(self) -> dict:
        return {"root": self.root, "nodes": [asdict(n) for n in self.nodes.values()]}

    @classmethod
    def from_dict(cls, d: dict) -> "DecisionTree":
        return cls([TreeNode(**n) for n in d["nodes"]], d["root"])


def build_default_tree(cfg: dict = CONFIG) -> DecisionTree:
    a, b = cfg["analysis"], cfg["budget"]
    C, D, E, S, ADV = (FollowUpType.CLARIFICATION.value, FollowUpType.DEEPENING.value,
                       FollowUpType.EXAMPLE.value, FollowUpType.SCENARIO.value,
                       FollowUpType.ADVANCE.value)
    fb = lambda action, reason: {"action": action, "reason": reason}
    N = TreeNode
    return DecisionTree([
        # ---- guards: cheap checks that end the topic before any analysis ------
        N("G1", "Topic already at its follow-up limit?", "depth_cap_reached", {}, "R_CAP", "G2"),
        N("G2", "Interview or phase follow-up budget used up?", "budget_exhausted",
          {"limit": b["max_follow_ups_per_interview"], "per_phase": b["per_phase"]}, "R_BUDGET", "G3"),
        N("G3", "Did the last follow-up add nothing new?", "thread_stalled", {}, "R_STALL", "C1"),
        # ---- classify the answer: unusable -> unclear -> partial --------------
        N("C1", "Non-answer (\"I don't know\", empty)?", "is_non_answer", {}, "R_NONANS", "C2"),
        N("C2", "Vague / hedging?", "is_vague", {"threshold": a["vague_threshold"]}, "R_VAGUE", "C3"),
        N("C3", "Off-topic?", "is_off_topic", {}, "R_OFFTOPIC", "C4"),
        N("C4", "Incomplete (required element missing or too short)?", "is_incomplete",
          {"min_length_factor": a["min_length_factor"]}, "M1", "Q1"),
        # ---- incomplete: what is missing decides the follow-up ----------------
        N("M1", "Example missing?", "missing_example", {}, "R_EXAMPLE_MISSING", "M2"),
        N("M2", "Personal action missing (team-only / no 'I')?", "missing_action", {}, "R_OWNERSHIP", "M3"),
        N("M3", "Outcome / reasoning / lesson / plan missing?", "missing_depth_items", {},
          "R_DEEPEN_MISSING", "R_INCOMPLETE"),
        # ---- complete answer: how strong is it? -------------------------------
        N("Q1", "Claim made without concrete evidence?", "unsupported_claim",
          {"specificity_lt": a["evidence_specificity"]}, "R_EXAMPLE_UNSUPPORTED", "Q2"),
        N("Q2", "Confident AND deep?", "confident_and_deep",
          {"confidence_gte": a["confident_threshold"], "depth_margin": a["confident_depth_margin"],
           "depth_bar": a["depth_bar"]}, "R_SCENARIO", "Q3"),
        N("Q3", "Simple / surface-level?", "is_simple", {"depth_bar": a["depth_bar"]},
          "R_DEEPEN_SIMPLE", "R_SUFFICIENT"),
        # ---- leaves ------------------------------------------------------------
        N("R_BUDGET", "Stop: budget", action=ADV, reason="budget_exhausted"),
        N("R_CAP", "Stop: topic limit", action=ADV, reason="depth_cap"),
        N("R_STALL", "Stop: topic exhausted", action=ADV, reason="topic_exhausted"),
        N("R_NONANS", "Reframe gently", action=C, reason="non_answer"),
        N("R_OFFTOPIC", "Redirect", action=C, reason="off_topic"),
        N("R_VAGUE", "Ask for specifics", action=C, reason="vague",
          fallbacks=[fb(E, "missing_example")]),
        N("R_EXAMPLE_MISSING", "Ask for an example", action=E, reason="missing_example"),
        N("R_OWNERSHIP", "Ask for own contribution", action=C, reason="ownership"),
        N("R_DEEPEN_MISSING", "Probe the missing item", action=D, reason="missing_element",
          fallbacks=[fb(C, "incomplete")]),
        N("R_INCOMPLETE", "Ask for the missing part", action=C, reason="incomplete"),
        N("R_EXAMPLE_UNSUPPORTED", "Ask for evidence", action=E, reason="unsupported_claim",
          fallbacks=[fb(D, "simple_response")]),
        N("R_SCENARIO", "Scenario challenge", action=S, reason="confident"),
        N("R_DEEPEN_SIMPLE", "Deeper probe", action=D, reason="simple_response"),
        N("R_SUFFICIENT", "Move on: answer is sufficient", action=ADV, reason="sufficient"),
    ], root="G1")  # G1 first: a topic that hit its own limit is reported as such, not as "budget"


# =============================================================================
# 7. FOLLOW-UP TEMPLATE LIBRARY + GENERATOR + REPETITION GUARD
# =============================================================================
# Slots: {topic} {anchor} {hedge} {missing_phrase} {work_ctx} {constraint}.
# {anchor} quotes the candidate's own words ("I led the payment migration"),
# which is what makes a follow-up read as a response rather than a script.

@dataclass(frozen=True)
class FollowUpTemplate:
    template_id: str
    type: str
    reasons: Tuple[str, ...]
    text: str
    level: Optional[int] = None          # difficulty tier the wording targets
    category: Optional[str] = None       # None = usable for every category
    needs: Tuple[str, ...] = ()          # slots the candidate's answer must supply


def _t(tid, typ, reasons, text, level=None, category=None, needs=()):
    r = (reasons,) if isinstance(reasons, str) else tuple(reasons)
    return FollowUpTemplate(tid, typ, r, text, level, category, tuple(needs))


def build_template_library() -> List[FollowUpTemplate]:
    C, D, E, S = "clarification", "deepening", "example", "scenario"
    SI, CJ, SW, TC, CG, AC = (c.value for c in Category)
    return [
        # ---- CLARIFICATION ------------------------------------------------
        _t("CL-NA-1", C, "non_answer", "No problem - let me put it another way. Could you share even a brief thought on {topic}?"),
        _t("CL-NA-2", C, "non_answer", "That's okay, take a moment. What is the first thing that comes to mind about {topic}?"),
        _t("CL-NA-3", C, "non_answer", "Let me make it easier: could you describe {topic} in just one or two sentences?"),
        _t("CL-NA-4", C, "non_answer", "There is no wrong answer here. Even a rough idea about {topic} helps me understand you."),
        _t("CL-NA-5", C, "non_answer", "Would it help if I asked it differently? Tell me anything you remember that relates to {topic}."),
        _t("CL-VG-1", C, "vague", "You said \"{hedge}\" - could you be more specific about what you mean?", needs=("hedge",)),
        _t("CL-VG-2", C, "vague", "When you say \"{anchor}\", what does that actually look like in practice?", needs=("anchor",)),
        _t("CL-VG-3", C, "vague", "I want to make sure I understand {topic} correctly. Could you restate it in more concrete terms?"),
        _t("CL-VG-4", C, "vague", "That is a little general for me. What is one concrete detail you can add about {topic}?"),
        _t("CL-VG-5", C, "vague", "Help me picture it: who was involved, and what did it actually involve?"),
        _t("CL-VG-6", C, "vague", "Could you put a name, a number, or a place to that so I can follow it better?"),
        _t("CL-VG-7", C, "vague", "I'd like to understand this better - could you walk me through it with one specific detail?"),
        _t("CL-VG-8", C, "vague", "Can you say that another way - who, what, and when?"),
        _t("CL-OT-1", C, "off_topic", "Thanks for sharing that. To bring us back: I was asking about {topic}. Could you speak to that directly?"),
        _t("CL-OT-2", C, "off_topic", "I may not have phrased that clearly. How would you answer in terms of {topic}?"),
        _t("CL-OT-3", C, "off_topic", "Let me refocus the question on {topic} - what would you say there?"),
        _t("CL-OW-1", C, "ownership", "You've described what the team did - what was your own individual contribution?"),
        _t("CL-OW-2", C, "ownership", "Which specific parts of that did you personally handle, as opposed to the team?"),
        _t("CL-OW-3", C, "ownership", "If I asked your teammates what you specifically did, what would they say?"),
        _t("CL-IN-1", C, "incomplete", "You've covered part of it - could you also tell me about {missing_phrase}?", needs=("missing_phrase",)),
        _t("CL-IN-2", C, "incomplete", "I'd like a little more on {missing_phrase}. Could you expand on that?", needs=("missing_phrase",)),
        _t("CL-IN-3", C, "incomplete", "To complete the picture, what can you say about {missing_phrase}?", needs=("missing_phrase",)),
        _t("CL-IN-4", C, "incomplete", "One thing I did not catch was {missing_phrase} - could you fill that in?", needs=("missing_phrase",)),
        _t("CL-IN-5", C, "incomplete", "Before we move on, could you say a word about {missing_phrase}?", needs=("missing_phrase",)),
        # ---- EXAMPLE-BASED ------------------------------------------------
        _t("EX-1A", E, ("missing_example", "unsupported_claim"), "Could you share one simple example from your own experience to illustrate that?", 1),
        _t("EX-1B", E, ("missing_example", "unsupported_claim"), "Can you give me one real example of \"{anchor}\"?", 1, needs=("anchor",)),
        _t("EX-2A", E, ("missing_example", "unsupported_claim"), "Can you walk me through one specific situation that shows this - what happened and what did you do?", 2),
        _t("EX-2B", E, ("missing_example", "unsupported_claim"), "You mentioned \"{anchor}\". Which specific instance can you point to?", 2, needs=("anchor",)),
        _t("EX-3A", E, ("missing_example", "unsupported_claim"), "Pick the most demanding real situation that proves it: what was at stake, what did you do, and what was the measurable result?", 3),
        _t("EX-3B", E, ("missing_example", "unsupported_claim"), "Give me a concrete case behind \"{anchor}\", including numbers, timelines, or names where you can.", 3, needs=("anchor",)),
        # ---- DEEPENING: general probes, three difficulty tiers -------------
        _t("DP-1A", D, "simple_response", "That's helpful - could you tell me a little more about {topic}?", 1),
        _t("DP-1B", D, "simple_response", "What part of {topic} matters most to you, and why?", 1),
        _t("DP-2A", D, "simple_response", "Why did you choose that direction over the alternatives?", 2),
        _t("DP-2B", D, "simple_response", "You mentioned \"{anchor}\". How did you actually go about it, step by step?", 2, needs=("anchor",)),
        _t("DP-3A", D, "simple_response", "What trade-offs are involved in that choice, and how did you weigh them?", 3),
        _t("DP-3B", D, "simple_response", "Where might that approach fall short, and how would you find out?", 3),
        # ---- DEEPENING: targeted at a missing item --------------------------
        _t("DP-RS-A", D, "missing_result", "What was the outcome, and how did you know it worked?"),
        _t("DP-RS-B", D, "missing_result", "What measurable difference did that make?"),
        _t("DP-RE-A", D, "missing_reasoning", "What made you choose that route over the alternatives?"),
        _t("DP-RE-B", D, "missing_reasoning", "Walk me through the thinking behind that decision."),
        _t("DP-RF-A", D, "missing_reflection", "What did you learn from that, and what would you do differently?"),
        _t("DP-RF-B", D, "missing_reflection", "Looking back, what would you change about how you handled it?"),
        _t("DP-PL-A", D, "missing_plan", "What is the first concrete step you are taking toward that right now?"),
        _t("DP-PL-B", D, "missing_plan", "What would that path look like over the next twelve months?"),
        # ---- SCENARIO: standard (tier 2) and advanced (tier 3) per category --
        _t("SC-SI-2", S, "confident", "Suppose you joined {work_ctx} in your first week and the goals were unclear. How would you get up to speed?", 2, SI),
        _t("SC-SI-3", S, "confident", "Suppose in your first month {work_ctx} ran into {constraint}. How would your background help you respond, and where would you need support?", 3, SI),
        _t("SC-CJ-2", S, "confident", "Suppose you were offered two paths: one deeper in your current specialty, one broader. How would you decide between them?", 2, CJ),
        _t("SC-CJ-3", S, "confident", "Suppose your team was reorganised in your first year and your role changed completely. How would you adapt, and what would you protect from your original plan?", 3, CJ),
        _t("SC-SW-2", S, "confident", "Suppose the strength you just described started working against you on {work_ctx}. How would you notice, and what would you do about it?", 2, SW),
        _t("SC-SW-3", S, "confident", "Suppose {work_ctx} ran into {constraint}, and the skill you are still building turned out to be the critical one. What would you do in the next 48 hours?", 3, SW),
        _t("SC-TC-2", S, "confident", "Suppose on {work_ctx} a teammate strongly disagreed with your approach and would not budge. How would you handle it?", 2, TC),
        _t("SC-TC-3", S, "confident", "Suppose {work_ctx} ran into {constraint}, and two teammates began blaming each other. How would you keep the team delivering?", 3, TC),
        _t("SC-CG-2", S, "confident", "Suppose the role turned out different from what you expected in your first three months. How would you keep your goal on track?", 2, CG),
        _t("SC-CG-3", S, "confident", "Suppose you were offered a promotion that pulled you away from the goal you just described. How would you decide?", 3, CG),
        _t("SC-AC-2", S, "confident", "Suppose your joining date had to move up by two weeks. What would that require from you, and what could you realistically make work?", 2, AC),
        _t("SC-AC-3", S, "confident", "Suppose {work_ctx} needed you a month sooner than planned. What could you realistically do, and what would you need from us?", 3, AC),
    ]


ROLE_SLOTS = {   # scenario wording adapts to Day 33's technical / non-technical role type
    "technical": {"work_ctx": "a critical production release",
                  "constraint": "a tight deadline and a failing dependency"},
    "non_technical": {"work_ctx": "a key client deliverable",
                      "constraint": "a tight deadline and a budget cut"},
}


class RepetitionGuard:
    """Layers 1-3 of the anti-repetition design (the rest live in the tree
    and the engine): template reuse, near-duplicate wording, repeated type."""

    def __init__(self, cfg: dict = CONFIG["repetition"]):
        self.threshold = cfg["similarity_threshold"]

    def template_used(self, state: ConversationState, template_id: str) -> bool:
        return template_id in state.asked_template_ids

    def too_similar(self, state: ConversationState, text: str) -> Optional[str]:
        for prior in state.asked_texts:
            if similarity(prior, text) >= self.threshold:
                return prior
        return None

    @staticmethod
    def type_used(thread: TopicThread, action: str) -> bool:
        return action in thread.follow_ups


@dataclass
class GeneratedFollowUp:
    template_id: str
    text: str
    type: str
    reason: str
    target: Optional[str] = None     # the answer element this follow-up asks for


class FollowUpGenerator:
    def __init__(self, templates: Optional[List[FollowUpTemplate]] = None,
                 guard: Optional[RepetitionGuard] = None):
        self.templates = templates or build_template_library()
        self.guard = guard or RepetitionGuard()

    @staticmethod
    def _open_missing(ctx: DecisionContext, only: Optional[set] = None) -> List[str]:
        """Missing required elements, in the question's own order, minus any
        the interviewer has already asked about on this topic."""
        asked = set(ctx.thread.asked_targets)
        return [e for e in ctx.turn.required
                if e in ctx.a.missing and e not in asked and (only is None or e in only)]

    def _resolve(self, action: str, reason: str, ctx: DecisionContext) -> Tuple[Optional[str], Optional[str], bool]:
        """-> (template reason tag, target element, blocked). blocked=True means
        every element this follow-up could ask for has already been asked."""
        if action == "example":
            blocked = "example" in ctx.thread.asked_targets
            return reason, "example", blocked
        if action == "deepening" and reason == "missing_element":
            open_ = self._open_missing(ctx, DEPTH_ITEMS)
            return (f"missing_{open_[0]}", open_[0], False) if open_ else (None, None, True)
        if action == "clarification" and reason == "ownership":
            blocked = "action" in ctx.thread.asked_targets
            # "the team did it" wording only fits a team-heavy answer; otherwise just ask
            return ("ownership" if ctx.a.weak_ownership else "incomplete"), "action", blocked
        if action == "clarification" and reason == "incomplete":
            open_ = self._open_missing(ctx)
            if open_:
                return reason, open_[0], False
            blocked = "detail" in ctx.thread.asked_targets or bool(ctx.a.missing)
            return reason, "detail", blocked
        return reason, None, False

    @staticmethod
    def _slots(state: ConversationState, ctx: DecisionContext, target: Optional[str]) -> Dict[str, Optional[str]]:
        role = ROLE_SLOTS.get(state.role_type, ROLE_SLOTS["technical"])
        return {"topic": ctx.profile.topic, "anchor": ctx.a.anchor, "hedge": ctx.a.hedge_quote,
                "missing_phrase": MISSING_PHRASE.get(target or "detail", MISSING_PHRASE["detail"]), **role}

    def generate(self, state: ConversationState, ctx: DecisionContext,
                 action: str, reason: str) -> Optional[GeneratedFollowUp]:
        # some follow-up types make no sense for some topics (no "example" of a joining date)
        if ((action == "example" and not ctx.profile.evidence_expected)
                or (action == "deepening" and not ctx.profile.deepen_expected)):
            state.count("not_applicable_blocked")
            return None
        tag, target, blocked = self._resolve(action, reason, ctx)
        if blocked:
            state.count("element_repeat_blocked")
            return None
        slots = self._slots(state, ctx, target)
        cands = [t for t in self.templates if t.type == action and tag in t.reasons
                 and t.category in (None, ctx.turn.category)]
        # prefer: category-specific, nearest difficulty tier, then wording that
        # quotes the candidate's own words (a follow-up that visibly listens)
        cands.sort(key=lambda t: (0 if t.category else 1,
                                  abs(t.level - ctx.level) if t.level else 0,
                                  0 if t.needs else 1, t.template_id))
        for t in cands:
            if any(slots.get(n) is None for n in t.needs):
                continue
            if self.guard.template_used(state, t.template_id):
                state.count("template_reuse_blocked")
                continue
            text = t.text.format(**{k: v for k, v in slots.items() if v is not None})
            if self.guard.too_similar(state, text):
                state.count("similar_wording_blocked")
                continue
            return GeneratedFollowUp(t.template_id, text, action, tag, target)
        return None


# =============================================================================
# 8. DIFFICULTY ADAPTER  (Day 34: "design difficulty adaptation")
# =============================================================================

LEVEL_NAMES = {1: "Foundational", 2: "Probing", 3: "Challenge"}


class DifficultyAdapter:
    """Ability = exponential moving average of answer quality. The level moves
    at most one step per response and uses separate promote/demote thresholds
    (hysteresis) so it cannot flap between two levels on a borderline score."""

    def __init__(self, cfg: dict = CONFIG["difficulty"]):
        self.cfg = cfg

    def update(self, state: ConversationState, quality: float, turn_id: int) -> Tuple[int, int]:
        a = self.cfg["ema_alpha"]
        state.ability = a * quality + (1 - a) * state.ability
        old = state.level
        if old < 3 and state.ability >= self.cfg["promote_at"][str(old)]:
            state.level = old + 1
        elif old > 1 and state.ability < self.cfg["demote_below"][str(old)]:
            state.level = old - 1
        state.trajectory.append({"turn_id": turn_id, "quality": round(quality, 3),
                                 "ability": round(state.ability, 3), "level": state.level})
        return old, state.level


# =============================================================================
# 9. FOLLOW-UP ENGINE  (the module the interview loop calls)
# =============================================================================

@dataclass
class FollowUpDecision:
    action: str                    # FollowUpType value ("advance" = no follow-up)
    reason: str
    path: List[str]                # decision-tree trail that produced it
    notes: List[str]               # guard events (repeat blocked, fell back, ...)
    assessment: AnswerAssessment
    level: int
    follow_up: Optional[GeneratedFollowUp] = None

    def to_dict(self) -> dict:
        return {"action": self.action, "reason": self.reason, "path": self.path,
                "notes": self.notes, "level": self.level,
                "follow_up": asdict(self.follow_up) if self.follow_up else None}


class FollowUpEngine:
    """process_response() is the single entry point:
        analyse -> update thread + ability -> walk tree -> repetition guard
        -> generate wording -> record on the state."""

    def __init__(self, cfg: dict = CONFIG, tree: Optional[DecisionTree] = None,
                 templates: Optional[List[FollowUpTemplate]] = None):
        self.cfg = cfg
        self.analyzer = ResponseAnalyzer(cfg["analysis"])
        self.tree = tree or build_default_tree(cfg)
        self.generator = FollowUpGenerator(templates, RepetitionGuard(cfg["repetition"]))
        self.adapter = DifficultyAdapter(cfg["difficulty"])

    def process_response(self, state: ConversationState, turn: Turn, response_text: str) -> FollowUpDecision:
        thread = state.thread_of(turn)
        before = set(thread.covered)
        a = self.analyzer.analyze(turn, response_text, before)

        # A follow-up that was meant to REPAIR an answer (clarify / example / deepen) but
        # added no element and no quality, on an answer that is still weak, is a stall.
        # Scenario follow-ups are challenges, not repairs, so they are never stalls.
        cfg = self.cfg["analysis"]
        new_elements = set(a.elements) - before
        if thread.follow_ups and thread.last_quality is not None:
            repair = thread.follow_ups[-1] != FollowUpType.SCENARIO.value
            thread.stalled = (repair and a.quality < cfg["stall_quality_ceiling"]
                              and a.quality - thread.last_quality < cfg["stall_min_gain"]
                              and not new_elements)
        thread.covered = a.covered
        thread.last_quality = a.quality
        self.adapter.update(state, a.quality, turn.turn_id)

        ctx = DecisionContext(a, thread, state, turn, CATEGORY_PROFILE[Category(turn.category)], state.level)
        leaf, path = self.tree.decide(ctx)
        if leaf.reason in ("budget_exhausted", "depth_cap", "topic_exhausted"):
            state.count({"budget_exhausted": "budget_stop", "depth_cap": "depth_cap_stop",
                         "topic_exhausted": "stall_stop"}[leaf.reason])

        action, reason, notes, follow_up = leaf.action, leaf.reason, [], None
        if leaf.action != FollowUpType.ADVANCE.value:
            follow_up, notes = self._first_fresh(state, ctx, leaf)
            if follow_up is None:
                blocked = any("repeat guard" in n for n in notes)
                action, reason = FollowUpType.ADVANCE.value, ("repeat_prevented" if blocked else "no_fresh_question")
                state.count(reason)
            else:
                action, reason = follow_up.type, follow_up.reason
        if follow_up:
            state.follow_up_total += 1
            thread.follow_ups.append(action)
            if follow_up.target:
                thread.asked_targets.append(follow_up.target)
        else:
            thread.status, thread.close_reason = "closed", reason

        decision = FollowUpDecision(action, reason, path, notes, a, state.level, follow_up)
        turn.response_text, turn.assessment = response_text, a.to_dict()
        turn.decision = decision.to_dict()
        return decision

    def _first_fresh(self, state, ctx, leaf) -> Tuple[Optional[GeneratedFollowUp], List[str]]:
        """Layers 4-5: try the leaf's follow-up, then its fallbacks; skip any whose
        TYPE was already used on this topic, or that has nothing new to ask or say."""
        notes: List[str] = []
        options = [(leaf.action, leaf.reason)] + [(f["action"], f["reason"]) for f in leaf.fallbacks]
        for i, (action, reason) in enumerate(options):
            if RepetitionGuard.type_used(ctx.thread, action):
                state.count("repeat_type_blocked")
                notes.append(f"repeat guard: '{action}' already used on this topic")
                continue
            fu = self.generator.generate(state, ctx, action, reason)
            if fu:
                if i:
                    notes.append(f"fell back to {action}/{reason}")
                return fu, notes
            notes.append(f"nothing fresh to ask for '{action}/{reason}'")
        return None, notes


# =============================================================================
# 10. ADAPTIVE QUESTIONING FRAMEWORK
# =============================================================================
# Primary questions come in difficulty tiers; the tier served is the
# candidate's CURRENT level. Availability has a single tier (used at any level).

@dataclass(frozen=True)
class PrimaryQuestion:
    template_id: str
    category: str
    tier: int
    text: str
    required: Tuple[str, ...]


def build_primary_bank() -> List[PrimaryQuestion]:
    P, SI, CJ, SW, TC, CG, AC = PrimaryQuestion, *(c.value for c in Category)
    return [
        P("PQ-SI-1", SI, 1, "Could you briefly introduce yourself and tell me about your background?", ("context", "claim")),
        P("PQ-SI-2", SI, 2, "Walk me through your background and the experience that best prepares you for this role.", ("context", "claim")),
        P("PQ-CJ-1", CJ, 1, "Tell me about your career or study journey so far.", ("context", "action")),
        P("PQ-CJ-2", CJ, 2, "What key decisions shaped your career so far, and why did you make them?", ("context", "action", "reasoning")),
        P("PQ-CJ-3", CJ, 3, "Which career decision would you make differently today, and what drove the original choice?", ("context", "action", "reasoning")),
        P("PQ-SW-1", SW, 1, "What would you say is your biggest professional strength?", ("claim", "example")),
        P("PQ-SW-2", SW, 2, "What is your greatest strength, and where do you still need to grow?", ("claim", "example", "reflection")),
        P("PQ-SW-3", SW, 3, "Tell me about a professional weakness that has actually cost you something, and what you have done about it since.", ("claim", "example", "reflection")),
        P("PQ-TC-1", TC, 1, "Tell me about a time you worked well with others.", ("context", "action")),
        P("PQ-TC-2", TC, 2, "Describe a time you worked closely with a team - what was your role, and what came of it?", ("context", "action", "result")),
        P("PQ-TC-3", TC, 3, "Tell me about a time you and a teammate strongly disagreed. How did you handle it, and what was the outcome?", ("context", "action", "result", "reasoning")),
        P("PQ-CG-1", CG, 1, "Where would you like your career to go over the next few years?", ("claim", "plan")),
        P("PQ-CG-2", CG, 2, "Where do you see yourself in three years, and what are you doing now to get there?", ("claim", "plan", "reasoning")),
        P("PQ-CG-3", CG, 3, "What would make this role the right next step for you rather than a detour, and how will you know in a year?", ("claim", "plan", "reasoning")),
        P("PQ-AC-2", AC, 2, "What is your notice period, and how soon could you join if selected?", ("timeline",)),
    ]


PHASE_PLAN: List[Tuple[Phase, List[Category]]] = [
    (Phase.INTRODUCTION, [Category.SELF_INTRODUCTION]),
    (Phase.CORE_HR, [Category.CAREER_JOURNEY, Category.STRENGTHS_WEAKNESSES,
                     Category.TEAMWORK_CULTURE_FIT, Category.CAREER_GOALS]),
    (Phase.CLOSING, [Category.AVAILABILITY_COMMITMENT]),
]


class AdaptiveQuestioningFramework:
    """The closed loop:  ask -> capture -> analyse -> decide -> generate ->
    update state -> adapt difficulty -> ask.  `start` / `submit` are
    stateless-friendly: everything needed to continue is in ConversationState."""

    def __init__(self, engine: Optional[FollowUpEngine] = None,
                 bank: Optional[List[PrimaryQuestion]] = None, plan=PHASE_PLAN):
        self.engine = engine or FollowUpEngine()
        self.bank = bank or build_primary_bank()
        self.plan = plan

    def new_state(self, candidate_id: str, name: str, experience_level: str, role_type: str) -> ConversationState:
        return ConversationState(candidate_id, name, experience_level, role_type)

    # -- primary question selection (difficulty tier + no repeats) -------------
    def select_primary(self, state: ConversationState, category: Category) -> Optional[PrimaryQuestion]:
        opts = [q for q in self.bank if q.category == category.value
                and not self.engine.generator.guard.template_used(state, q.template_id)
                and not self.engine.generator.guard.too_similar(state, q.text)]
        return min(opts, key=lambda q: (abs(q.tier - state.level), q.tier)) if opts else None

    def _open_next_primary(self, state: ConversationState) -> Optional[Turn]:
        while state.cursor_phase < len(self.plan):
            phase, cats = self.plan[state.cursor_phase]
            if state.cursor_slot >= len(cats):
                state.cursor_phase, state.cursor_slot = state.cursor_phase + 1, 0
                continue
            category = cats[state.cursor_slot]
            state.cursor_slot += 1
            state.phase = phase.value
            pq = self.select_primary(state, category)
            if pq is None:
                state.count("primary_skipped")
                continue
            prof = CATEGORY_PROFILE[category]
            thread = TopicThread(f"T{len(state.threads) + 1}", category.value, "", list(pq.required),
                                 follow_up_limit=min(prof.follow_up_limit,
                                                     self.engine.cfg["budget"]["default_follow_ups_per_thread"]))
            state.threads.append(thread)
            turn = state.add_turn(thread=thread, kind="primary", category=category.value, text=pq.text,
                                  template_id=pq.template_id, required=list(pq.required),
                                  min_words=prof.min_words)
            thread.primary_question_id = turn.question_id
            return turn
        state.completed, state.current_question_id = True, None
        return None

    def start(self, state: ConversationState) -> Optional[Turn]:
        return self._open_next_primary(state)

    def submit(self, state: ConversationState, response_text: str) -> Tuple[FollowUpDecision, Optional[Turn]]:
        turn = state.current_turn()
        if turn is None:
            raise RuntimeError("no question is awaiting a response")
        decision = self.engine.process_response(state, turn, response_text)
        if decision.follow_up is not None:
            thread = state.thread_of(turn)
            nxt = state.add_turn(thread=thread, kind=decision.action, category=turn.category,
                                 text=decision.follow_up.text, template_id=decision.follow_up.template_id,
                                 required=thread.required,
                                 min_words=self.engine.cfg["analysis"]["follow_up_min_words"])
            return decision, nxt
        return decision, self._open_next_primary(state)

    def run(self, state: ConversationState, responder: Callable[[Turn], str]) -> ConversationState:
        turn = self.start(state)
        while turn is not None:
            _, turn = self.submit(state, responder(turn))
        return state


# =============================================================================
# 11. SYNTHETIC CANDIDATES  (scripted, so the demo is deterministic)
# =============================================================================

SI, CJ, SW, TC, CG, AC = (c.value for c in Category)
# `primary` keys: "<category>" (any tier) or "<category>:<tier>" (overrides for that tier).
# `follow_up` keys, most specific first: "<category>:<type>", "<type>", "<category>"; else `default`.
PERSONAS: List[dict] = [
    {
        "candidate_id": "CAND-A", "name": "Ananya Rao", "experience_level": "experienced",
        "role_type": "technical", "style": "confident and detailed", "tag": "confident",
        "primary": {
            SI: "I'm a backend engineer with five years of experience, most recently at a fintech company where I led a team of four building payment APIs in Python and Django. I studied computer science at NIT Calicut, and over the last two years I've focused on reliability and scaling, which is exactly what I'd bring to this role.",
            CJ: "I started as a junior developer at a startup in 2019 building internal tooling, and after a year I moved to a fintech firm because I wanted to work on higher-scale systems. I decided to take on the payments migration because it was the riskiest work available, and I led it end to end, which resulted in a forty percent drop in failed transactions.",
            SW: "My biggest strength is structured problem solving under pressure. For example, last year our checkout service went down during a sale, and I led the incident response, traced it to a connection pool issue, and shipped a fix within ninety minutes. My growth area is delegation - I've learned to hand off earlier, and I now run a weekly review to keep myself honest.",
            SW + ":3": "A weakness that has cost me is taking on too much myself. On the payments migration I kept the risky cutover scripts to myself instead of delegating, which delayed the release by three days because I became the bottleneck. Since then I write a handover note for every critical task and pair a junior engineer on it, and the next two releases shipped on schedule.",
            TC: "On the payments migration I coordinated four engineers and two analysts. Two teammates disagreed about migrating in one step versus in phases, so I ran a short design review, laid out the risks with numbers, and we chose a phased rollout, which cut rollback incidents to zero.",
            CG: "In three years I want to be a staff engineer owning platform reliability, because that is where I add the most value. I'm working towards it by leading our on-call improvements, and I've enrolled in a distributed systems course this quarter.",
            CG + ":3": "This role is the right next step because it puts platform reliability at the centre rather than feature delivery, which is exactly the staff-level scope I am aiming for. In a year I would know it worked if I own an on-call improvement programme with a measurable result, such as cutting incident hours by a third, and if I am mentoring two engineers.",
            AC: "My notice period is sixty days, but I can negotiate it down to thirty.",
        },
        "follow_up": {
            CJ + ":scenario": "I'd spend the first two weeks understanding what the reorganisation is meant to achieve, then renegotiate my scope with my new manager in writing. I'd protect the work with the biggest measurable impact, like the reliability improvements, and hand the rest over explicitly, because ownership that is not written down gets lost.",
            SW + ":scenario": "I would be honest with the team about the gap in the first hour, pair with the strongest person on that skill, and cut scope so the risky part is small enough to review twice, because hiding a gap costs far more than admitting it.",
            TC + ":deepening": "A single-step migration would have been faster, but a failure would have hit every customer at once. The phased rollout limited the first exposure to five percent of traffic, so I chose it because a rollback would then take minutes instead of hours.",
            TC + ":scenario": "I would move the argument off each other and onto the failing dependency, split the work so nobody depends on the other's part, and agree a checkpoint every two hours, because clear ownership calms a team faster than a pep talk.",
            CG + ":deepening": "The trade-off is depth versus breadth: staying on reliability limits how many product areas I touch, but it builds the rare expertise a staff role needs, so I accepted a narrower scope for two years.",
        },
        "default": "Concretely, I keep the decision reversible, measure the result, and involve the people affected early, because surprises cost more than delays.",
    },
    {
        "candidate_id": "CAND-B", "name": "Rohan Mehta", "experience_level": "fresher",
        "role_type": "non_technical", "style": "vague and hedging", "tag": "vague",
        "primary": {
            SI: "I'm Rohan, I recently graduated. I guess I'm good with people and things like that.",
            CJ: "Not sure, it was kind of normal. I studied and then applied to some places.",
            SW: "I think maybe communication, I guess. Something like that.",
            TC: "It was fine, kind of a normal team thing.",
            CG: "Maybe grow in the company, I'm not sure what exactly.",
            AC: "I can join soon, maybe in a few weeks or something.",
        },
        "follow_up": {
            SI + ":clarification": "I finished my MBA last year, and during my final year internship I handled the customer survey for a marketing campaign.",
            CJ + ":clarification": "During my MBA I studied marketing, then I took an internship at a retail company to see how campaigns actually work.",
            CJ + ":deepening": "I picked the retail internship because I wanted to see campaigns run in real stores before choosing a specialisation, and that helped me decide on marketing analytics.",
            SW + ":clarification": "I mean I'm good at explaining things clearly, and my internship manager mentioned it in my feedback after I presented the survey results.",
            TC + ":clarification": "In my final year I was in a group of five on a marketing project, and I handled the survey design and the data collection part.",
            TC + ":deepening": "The result was that our group got the best grade in the class, and I learned that I enjoy the research side more than presenting.",
            CG + ":clarification": "I want to become a marketing manager in a few years, and I am currently learning analytics through an online course.",
            CG + ":deepening": "I want to be a marketing manager because I enjoy turning customer insight into campaigns, and it is a natural next step from my internship.",
            AC + ":clarification": "I can join in three weeks.",
        },
        "default": "I would talk to them and try to sort it out somehow, I guess.",
    },
    {
        "candidate_id": "CAND-C", "name": "Priya Nair", "experience_level": "fresher",
        "role_type": "technical", "style": "clear but simple", "tag": "simple",
        "primary": {
            SI: "I'm Priya, I completed my B.Tech in computer science last year and I know Python and SQL. I also did two internships.",
            CJ: "I did a B.Tech and then two internships at a software company. I chose them to learn how real projects work.",
            SW: "My strength is that I learn quickly. I need to improve my time management.",
            TC: "I worked in a team of four on a college project and I was responsible for the database part. We finished on time.",
            CG: "I want to become a good software engineer and learn new technologies.",
            AC: "I can join in two weeks.",
        },
        "follow_up": {
            CJ + ":scenario": "I would look at which one lets me build on what I already know, and ask a senior engineer for advice. I would probably pick the deeper path first, because I am early in my career and want a strong base.",
            SW + ":example": "I noticed it when I missed a lab deadline last semester because I underestimated a database task, so now I break work into daily tasks and check them every evening.",
            TC + ":deepening": "First I designed the tables with my teammates, then I wrote the queries and tested them on sample data before anyone else used them. The main outcome was that our project was rated best in the batch, and I learned to test my queries early.",
            CG + ":deepening": "The first step is a cloud certification that I have already started, and I plan to finish it in three months.",
            CG + ":clarification": "I chose software engineering because I enjoy building things people actually use, and cloud skills are in demand for the roles I want.",
        },
        "default": "I mainly wanted to build real skills, so I picked the option that let me work on actual code.",
    },
    {
        "candidate_id": "CAND-D", "name": "Kabir Singh", "experience_level": "experienced",
        "role_type": "non_technical", "style": "reluctant, stalls when probed", "tag": "reluctant",
        "primary": {
            SI: "Um, I don't really know what to say.",
            CJ: "No idea, it just happened.",
            SW: "Pass.",
            TC: "I work with people, that's it.",
            CG: "I haven't thought about it.",
            AC: "Thirty days notice.",
        },
        "follow_up": {},
        "default": "I don't know.",
    },
    {
        "candidate_id": "CAND-E", "name": "Meera Iyer", "experience_level": "experienced",
        "role_type": "non_technical", "style": "strong on past experience, falters on hypotheticals", "tag": "uneven",
        "primary": {
            SI: "I'm a sales operations lead with six years of experience at Infosys and a logistics firm, where I managed a team of eight and built the forecasting reports the leadership team relied on. I studied commerce at Delhi University.",
            CJ: "I began in customer support in 2018 and moved to sales operations because I wanted to work closer to revenue decisions. I decided to build a forecasting dashboard on my own initiative, which improved our forecast accuracy by fifteen percent.",
            SW: "My strength is turning messy data into decisions. For example, last quarter I found that a third of our leads were duplicated, cleaned the pipeline, and lifted conversion by eight percent. I'm still learning to say no to low-value requests.",
            SW + ":3": "A weakness that has cost me is saying yes to every request. Last quarter I took on three extra reports, and the pricing analysis slipped by a week because I was stretched too thin. I now triage requests with a simple impact score, and I have turned down about a fifth of them since.",
            TC: "I worked with sales, finance and two vendors to launch a new pricing model. When finance and sales disagreed on discount limits, I set up a weekly review, brought data on margins, and we agreed on tiered discounts, which cut approval delays by half.",
            CG: "I would like to grow into a head of revenue operations role, because I enjoy connecting process to outcomes. I'm working on it by taking a data analytics course this year.",
            CG + ":3": "This role is the right next step because it gives me ownership of the forecasting process end to end, which is the head-of-revenue-operations scope I am aiming for. In a year I would know it worked if forecast accuracy is above ninety percent and I am leading a team of four.",
            AC: "My notice period is two months.",
        },
        "follow_up": {
            "scenario": "I guess I would try to talk to everyone and see what happens, maybe it depends on the situation.",
            TC + ":deepening": "I mapped what each side needed: finance wanted margin protection and sales wanted flexibility, so I proposed tiers with approval limits, tested them on last quarter's deals, and got both teams to sign off.",
            CJ + ":deepening": "I chose sales operations because the forecasting decisions I supported in customer support were made there, so I wanted to be closer to them.",
        },
        "default": "I mean it depends, I would probably just handle it as it comes.",
    },
]


def make_responder(persona: dict) -> Callable[[Turn], str]:
    def responder(turn: Turn) -> str:
        if turn.kind == "primary":
            tier = turn.template_id.rsplit("-", 1)[-1]
            return persona["primary"].get(f"{turn.category}:{tier}") or persona["primary"][turn.category]
        fu = persona["follow_up"]
        return (fu.get(f"{turn.category}:{turn.kind}") or fu.get(turn.kind)
                or fu.get(turn.category) or persona["default"])
    return responder


def run_persona(framework: AdaptiveQuestioningFramework, persona: dict) -> ConversationState:
    state = framework.new_state(persona["candidate_id"], persona["name"],
                                persona["experience_level"], persona["role_type"])
    return framework.run(state, make_responder(persona))


# =============================================================================
# 12. SELF-TEST SUITE
# =============================================================================
# A regression suite authored alongside the thresholds - it proves the logic
# behaves as designed, NOT that it generalises to real candidates (see report).

def _probe(engine: FollowUpEngine, category: str, text: str, kind: str = "primary",
           level: int = 2, required: Optional[List[str]] = None, role: str = "technical",
           follow_ups: Optional[List[str]] = None, covered: Optional[List[str]] = None,
           total: int = 0, limit: int = 2, stalled: bool = False,
           asked_targets: Optional[List[str]] = None) -> FollowUpDecision:
    """Build a one-turn state in a chosen condition and run the engine on it."""
    fw = AdaptiveQuestioningFramework(engine)
    st = fw.new_state("T", "Test", "fresher", role)
    st.level, st.follow_up_total, st.ability = level, total, {1: 0.5, 2: 0.65, 3: 0.8}[level]
    st.phase = (Phase.CLOSING if category == AC else Phase.CORE_HR).value
    prof = CATEGORY_PROFILE[Category(category)]
    pq = min((q for q in fw.bank if q.category == category), key=lambda q: abs(q.tier - level))
    th = TopicThread("T1", category, "Q01", list(required or pq.required), covered=list(covered or []),
                     follow_ups=list(follow_ups or []), asked_targets=list(asked_targets or []),
                     follow_up_limit=limit, stalled=stalled,
                     last_quality=0.5 if follow_ups else None)
    st.threads.append(th)
    turn = st.add_turn(thread=th, kind=kind, category=category, text=pq.text, template_id=pq.template_id,
                       required=th.required, min_words=prof.min_words if kind == "primary" else 10)
    return engine.process_response(st, turn, text)


def run_self_tests(engine: Optional[FollowUpEngine] = None) -> dict:
    engine = engine or FollowUpEngine()
    cases: List[dict] = []

    def check(group: str, name: str, ok: bool, detail: str = "") -> None:
        cases.append({"group": group, "name": name, "passed": bool(ok), "detail": detail})

    # --- A. routing: (answer -> expected follow-up type / reason) -----------------
    # (name, category, answer, expected action, expected reason, required-elements override)
    routes = [
        ("non-answer", TC, "No idea.", "clarification", "non_answer", None),
        ("empty answer", CJ, "   ", "clarification", "non_answer", None),
        ("off-topic", TC, "I really enjoy cricket and cooking on weekends with my cousins.", "clarification", "off_topic", None),
        ("hedging", SW, "I think maybe communication, I guess. Something like that.", "clarification", "vague", None),
        ("hedging beats off-topic", CJ, "I guess I would talk to everyone and see what happens, maybe it depends.", "clarification", "vague", None),
        ("team-only, no personal action", TC, "We built the reporting module for the client project. We finished the release together on time.", "clarification", "ownership", None),
        ("no personal action, no team either", TC, "I work with people, that's it.", "clarification", "incomplete", None),
        ("strength with no example", SW, "My biggest strength is that I am a hard worker and an excellent communicator, and I am always keen to learn and grow professionally.", "example", "missing_example", None),
        ("claim without evidence", TC, "I always work well with my team and I helped my colleagues in every group project.", "example", "unsupported_claim", ["context", "action"]),
        ("missing outcome", TC, "I worked with a team of four on a college project and I was responsible for the database design part of the work.", "deepening", "missing_result", None),
        ("missing plan in goals", CG, "I want to become a good software engineer and learn new technologies over the coming years in my career.", "deepening", "missing_plan", None),
        ("simple but complete", TC, "I worked in a team of four on a college project and I was responsible for the database part. We finished on time.", "deepening", "simple_response", None),
        ("confident and deep", CJ, "I started as a junior developer at a startup in 2019 building internal tooling, and after a year I moved to a fintech firm because I wanted higher-scale systems. I decided to take on the payments migration because it was the riskiest work available, and I led it end to end, which resulted in a forty percent drop in failed transactions.", "scenario", "confident", None),
        ("short availability is enough", AC, "My notice period is thirty days.", "advance", "sufficient", None),
        ("vague availability is clarified", AC, "I can join soon, maybe in a few weeks or something.", "clarification", "vague", None),
        ("intro with no background details", SI, "I am a dedicated person with strong skills, and I enjoy taking on new challenges every single day.", "clarification", "incomplete", None),
        ("intro is not over-probed", SI,"I'm a backend engineer with five years of experience at a fintech company, and I studied computer science at NIT Calicut before that.", "advance", "sufficient", None),
    ]
    for name, cat, text, want_a, want_r, req in routes:
        d = _probe(engine, cat, text, required=req)
        check("routing", name, d.action == want_a and d.reason == want_r,
              f"got {d.action}/{d.reason}, want {want_a}/{want_r}")

    # --- B. guards ------------------------------------------------------------------
    d = _probe(engine, TC, "No idea.", total=8)
    check("guards", "interview budget stops follow-ups", d.action == "advance" and d.reason == "budget_exhausted", d.reason)
    d = _probe(engine, TC, "It was fine, kind of normal.", follow_ups=["clarification", "example"], limit=2)
    check("guards", "topic follow-up limit stops probing", d.action == "advance" and d.reason == "depth_cap", d.reason)
    d = _probe(engine, TC, "I don't know.", kind="clarification", follow_ups=["clarification"])
    check("guards", "repeated non-answer stalls (no badgering)", d.action == "advance" and d.reason == "topic_exhausted", d.reason)
    d = _probe(engine, TC, "I decided to talk to them first and it worked out.", kind="deepening",
               follow_ups=["deepening"], covered=["context", "action"])
    check("guards", "same type never asked twice on a topic", d.action != "deepening", f"{d.action}/{d.reason}")
    # the interviewer already asked for the outcome ("result"); the answer is decent but still has no
    # outcome -> do not ask for it again in other words, move on
    d = _probe(engine, TC, "We finished the module and handed it over to the client.", kind="deepening",
               follow_ups=["deepening"], covered=["context", "action"], asked_targets=["result"],
               required=["context", "action", "result"])
    check("guards", "an element already asked for is not asked again",
          d.action == "advance" and d.follow_up is None, f"{d.action}/{d.reason}; notes={d.notes}")
    d = _probe(engine, AC, "I can join soon, maybe in a few weeks or something.", follow_ups=["clarification"], limit=2)
    check("guards", "example/deepening prompts are not used for a joining date", d.action != "example" and d.action != "deepening",
          f"{d.action}/{d.reason}")

    # --- C. anti-repetition over full interviews -------------------------------------
    fw = AdaptiveQuestioningFramework(engine)
    states = [run_persona(fw, p) for p in PERSONAS]
    for s in states:
        ids = [t.template_id for t in s.turns]
        check("repetition", f"{s.name}: no template asked twice", len(ids) == len(set(ids)))
        worst = max((similarity(a.text, b.text) for i, a in enumerate(s.turns) for b in s.turns[i + 1:]), default=0)
        check("repetition", f"{s.name}: no near-duplicate wording (max similarity {worst:.2f})",
              worst < engine.cfg["repetition"]["similarity_threshold"])
        check("repetition", f"{s.name}: one follow-up per type per topic, within topic limit",
              all(len(set(th.follow_ups)) == len(th.follow_ups) and len(th.follow_ups) <= th.follow_up_limit
                  for th in s.threads))
        check("repetition", f"{s.name}: never asked for the same element twice on a topic",
              all(len(set(th.asked_targets)) == len(th.asked_targets) for th in s.threads))
        check("repetition", f"{s.name}: within interview budget ({s.follow_up_total} follow-ups)",
              s.follow_up_total <= engine.cfg["budget"]["max_follow_ups_per_interview"])
    g = FollowUpGenerator()
    st = fw.new_state("T", "T", "fresher", "technical")
    first = _probe(engine, SW, "I think maybe communication, I guess.")
    st.asked_texts.append(first.follow_up.text)
    thread = TopicThread("T1", SW, "Q01", ["claim"])
    turn = Turn(1, "Q01", "T1", "primary", SW, "core_hr", 1, "x", "PQ", ["claim"], 30)
    a = engine.analyzer.analyze(turn, "I think maybe communication, I guess.", set())
    ctx = DecisionContext(a, thread, st, turn, CATEGORY_PROFILE[Category(SW)], 1)
    alt = g.generate(st, ctx, "clarification", "vague")
    check("repetition", "wording too similar to an earlier question is rejected; another variant is used",
          alt is not None and alt.text != first.follow_up.text and st.guard_counts.get("similar_wording_blocked", 0) >= 1,
          alt.text if alt else "none")

    # --- D. difficulty adaptation ------------------------------------------------------
    def run_levels(start_level, start_ability, qualities):
        s_ = fw.new_state("T", "T", "fresher", "technical")
        s_.level, s_.ability = start_level, start_ability
        return [engine.adapter.update(s_, q, i + 1)[1] for i, q in enumerate(qualities)]
    got = run_levels(1, 0.5, [0.85, 0.85, 0.85])
    check("difficulty", "strong answers promote 1 -> 2 -> 3", got == [2, 3, 3], f"levels {got}")
    got = run_levels(1, 0.5, [0.2, 0.2, 0.2])
    check("difficulty", "weak answers never drop below level 1", got == [1, 1, 1], f"levels {got}")
    got = run_levels(3, 0.8, [0.2, 0.2, 0.2])
    check("difficulty", "sustained weak answers demote one step at a time", got == [2, 1, 1], f"levels {got}")
    got = run_levels(2, 0.6, [0.8, 0.5, 0.8, 0.5, 0.8, 0.5])
    check("difficulty", "alternating strong/weak answers do not flap the level (hysteresis)",
          len(set(got)) == 1, f"levels {got}")
    by_name = {s.name: s for s in states}
    lv = lambda n: [t["level"] for t in by_name[n].trajectory]
    check("difficulty", "confident candidate reaches level 3", max(lv("Ananya Rao")) == 3)
    check("difficulty", "reluctant candidate never leaves level 1", set(lv("Kabir Singh")) == {1})
    rm = lv("Rohan Mehta")
    check("difficulty", "level moves both ways for an inconsistent candidate",
          any(b > a_ for a_, b in zip(rm, rm[1:])) and any(b < a_ for a_, b in zip(rm, rm[1:])), f"levels {rm}")
    check("difficulty", "strong candidate is served tier-3 primary questions",
          any(t.template_id.endswith("-3") for t in by_name["Ananya Rao"].turns if t.kind == "primary"))
    check("difficulty", "candidate who falters on hypotheticals loses a level",
          lv("Meera Iyer")[-1] < max(lv("Meera Iyer")), f"levels {lv('Meera Iyer')}")

    # --- E. conversation state ---------------------------------------------------------
    for s in states:
        rt = ConversationState.from_dict(json.loads(json.dumps(s.to_dict())))
        check("state", f"{s.name}: state survives a JSON round-trip", rt.to_dict() == s.to_dict())
    p = PERSONAS[0]
    fw1, fw2 = AdaptiveQuestioningFramework(FollowUpEngine()), AdaptiveQuestioningFramework(FollowUpEngine())
    s_full = run_persona(fw1, p)
    s_part = fw2.new_state(p["candidate_id"], p["name"], p["experience_level"], p["role_type"])
    resp = make_responder(p)
    turn = fw2.start(s_part)
    for _ in range(4):
        _, turn = fw2.submit(s_part, resp(turn))
    s_res = ConversationState.from_dict(json.loads(json.dumps(s_part.to_dict())))   # "save", then "load"
    turn = s_res.current_turn()
    while turn is not None:
        _, turn = fw2.submit(s_res, resp(turn))
    check("state", "interview resumed from a saved state matches an uninterrupted one",
          [t.text for t in s_res.turns] == [t.text for t in s_full.turns])
    check("state", "every turn records its assessment and decision path",
          all(t.assessment and t.decision and t.decision["path"] for s in states for t in s.turns))
    check("state", "every interview completes", all(s.completed and s.current_question_id is None for s in states))

    # --- F. decision tree ----------------------------------------------------------------
    tree = engine.tree
    rt_tree = DecisionTree.from_dict(json.loads(json.dumps(tree.to_dict())))
    same = True
    for name, cat, text, _a, _r, req in routes:
        d1, d2 = _probe(engine, cat, text, required=req), _probe(FollowUpEngine(tree=rt_tree), cat, text, required=req)
        same &= (d1.action, d1.reason, d1.path) == (d2.action, d2.reason, d2.path)
    check("tree", "exported tree reloads and makes identical decisions", same)
    leaves = {n.node_id for n in tree.nodes.values() if n.is_leaf}
    reached = {t.decision["path"][-1].split(":")[0] for s in states for t in s.turns}
    for name, cat, text, _a, _r, req in routes:
        reached.add(_probe(engine, cat, text, required=req).path[-1].split(":")[0])
    reached |= {_probe(engine, TC, "No idea.", total=8).path[-1].split(":")[0],
                _probe(engine, TC, "It was fine.", follow_ups=["clarification", "example"]).path[-1].split(":")[0],
                _probe(engine, TC, "I don't know.", kind="clarification", follow_ups=["clarification"]).path[-1].split(":")[0]}
    check("tree", f"every leaf is reachable ({len(reached & leaves)}/{len(leaves)} exercised)",
          leaves <= reached, f"unexercised: {sorted(leaves - reached)}")
    d1, d2 = _probe(engine, TC, "It was fine, kind of normal."), _probe(engine, TC, "It was fine, kind of normal.")
    check("tree", "decisions are deterministic", (d1.action, d1.follow_up.text) == (d2.action, d2.follow_up.text))

    passed = sum(c["passed"] for c in cases)
    return {"passed": passed, "total": len(cases), "cases": cases}


# =============================================================================
# 13. DOCUMENTATION FIGURES  (`--figures DIR`: the only part that needs matplotlib)
# =============================================================================
# Draws the ten diagrams used in the Day 34 report from live data (tree, config,
# template library, demo interviews), so a figure can never drift from the code.

_FIG_PAL = {                                   # name -> (edge, fill)
    "blue": ("#2a78d6", "#e3edf9"), "orange": ("#eb6834", "#fce9e2"),
    "yellow": ("#eda100", "#fcf2da"), "green": ("#1baf7a", "#e0f4ec"),
    "purple": ("#4a3aa7", "#ede9fa"), "grey": ("#898781", "#f0efec"),
    "dark": ("#52514e", "#f6f6f4"), "quiet": ("#c3c2b7", "#f0efec"),
    "white": ("#52514e", "#ffffff"), "panel": ("#dddcd6", "#f6f6f4"),
}
_TYPE_PAL = {"clarification": "blue", "deepening": "orange", "example": "green",
             "scenario": "yellow", "advance": "quiet"}
_TYPE_BLURB = {"clarification": "answer unclear, partial or off-topic",
               "deepening": "answer fine but shallow: probe why / how",
               "example": "claim made without concrete evidence",
               "scenario": "confident answer: hypothetical challenge",
               "advance": "no follow-up: move to the next topic"}
_INK, _INK2, _MUTED, _NAVY = "#0b0b0b", "#52514e", "#898781", "#1f3a68"
_YES_GREEN, _DEMOTE_RED, _GRID = "#1a7a4c", "#c0392b", "#e1e0d9"
_LEVEL_COLOR = {1: "#86b6ef", 2: "#3987e5", 3: "#1c4f95"}
_TREE_SHORT = {   # compact wording for the diagram; other nodes use their own description
    "G1": "Topic at its follow-up limit?", "G2": "Interview / phase budget used up?",
    "G3": "Last follow-up added nothing new?", "C1": "Non-answer (\"I don't know\")?",
    "C4": "Incomplete answer?", "Q1": "Claim without evidence?", "M2": "Own action missing?",
}


def _type_color(action: str) -> str:
    return _FIG_PAL[_TYPE_PAL.get(action, "quiet")][0]


def _canvas(plt, w: float, h: float):
    """Blank drawing area where one data unit is half an inch in both directions."""
    m = 0.05
    fig = plt.figure(figsize=((w + 2 * m) * 0.5, (h + 2 * m) * 0.5))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(-m, w + m)
    ax.set_ylim(-m, h + m)
    ax.axis("off")
    return fig, ax


def _box(ax, x: float, y: float, w: float, h: float, title: str = "", body: str = "", pal: str = "grey",
         *, title_size: float = 10.5, body_size: float = 8.5, lw: float = 1.6, dashed: bool = False,
         title_color: str = _INK) -> None:
    from matplotlib.patches import FancyBboxPatch
    edge, fill = _FIG_PAL[pal]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15", ec=edge, fc=fill,
                                lw=lw, ls="--" if dashed else "-"))
    if title and body:
        ty = y + h - min(0.45, 0.25 * h)
        ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color)
        ax.text(x + w / 2, y + 0.58 * (ty - y), body, ha="center", va="center", fontsize=body_size,
                color=_INK2, linespacing=1.5)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, linespacing=1.2)


def _arrow(ax, p: Tuple[float, float], q: Tuple[float, float], color: str = _INK2, *,
           both: bool = False, lw: float = 1.6) -> None:
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=lw,
                                                     shrinkA=0, shrinkB=0, mutation_scale=11))


def _persona_turn(states: List[ConversationState], tag: str, category: Optional[str] = None) -> Optional[Turn]:
    """First answered primary turn of the demo persona with this tag (optionally in one category)."""
    ids = {p["candidate_id"] for p in PERSONAS if p["tag"] == tag}
    for s in states:
        if s.candidate_id in ids:
            for t in s.turns:
                if t.kind == "primary" and t.assessment and (category is None or t.category == category):
                    return t
    return None


# -- figure 1: engine architecture ----------------------------------------------
def _fig_architecture(plt, engine: FollowUpEngine, states: List[ConversationState]):
    fig, ax = _canvas(plt, 16, 10)
    ax.text(8, 9.2, "One call per candidate answer:  FollowUpEngine.process_response()",
            ha="center", va="center", fontsize=11, color=_INK2)
    top, h = 6.1, 2.0
    _box(ax, 0.0, top, 2.15, h, "Candidate\nanswer", pal="grey")
    _box(ax, 2.55, top, 3.35, h, "ResponseAnalyzer", "signals and\n0-1 scores", pal="blue")
    _box(ax, 6.4, top, 3.2, h, "DecisionTree", "guards > classify\n> route", pal="orange")
    _box(ax, 10.1, top, 3.35, h, "FollowUpGenerator",
         f"{len(engine.generator.templates)} templates\n+ answer slots", pal="yellow")
    _box(ax, 13.85, top, 2.15, h, "Next\nquestion", pal="grey")
    for x0, x1 in ((2.15, 2.55), (5.9, 6.4), (9.6, 10.1), (13.45, 13.85)):
        _arrow(ax, (x0, top + h / 2), (x1, top + h / 2))
    _box(ax, 2.55, 2.75, 3.35, 1.9, "DifficultyAdapter", "ability EMA\n> level 1-3", pal="purple")
    _box(ax, 10.1, 2.75, 3.35, 1.9, "RepetitionGuard", "wording / type /\nelement / budget", pal="green")
    _box(ax, 2.55, 0.25, 10.9, 1.6, "ConversationState",
         "turns | topic threads | covered elements | asked templates | ability + level | budgets", pal="dark")
    purple, green = _FIG_PAL["purple"][0], _FIG_PAL["green"][0]
    _arrow(ax, (3.5, top), (3.5, 4.65), purple)
    ax.text(3.7, 5.4, "quality", color=purple, fontsize=9, va="center")
    _arrow(ax, (5.2, 4.65), (7.0, top), purple)
    ax.text(6.6, 5.1, "level", color=purple, fontsize=9, va="center")
    _arrow(ax, (8.0, 1.85), (8.0, top), _MUTED, both=True)
    ax.text(8.0, 3.6, "reads counts,\ncovered elements,\nasked list", ha="center", va="center", fontsize=8.5,
            color=_INK2, linespacing=1.4, bbox=dict(fc="white", ec="none", pad=2))
    _arrow(ax, (11.775, 4.65), (11.775, top), green)
    ax.text(12.0, 5.45, "vets wording", fontsize=8.5, color=_INK2, va="center")
    for x in (4.225, 11.775):
        _arrow(ax, (x, 1.85), (x, 2.75), _MUTED, both=True)
    return fig


# -- figure 2: the analyzer on a vague vs a confident answer -------------------------
def _fig_analyzer(plt, engine: FollowUpEngine, states: List[ConversationState]):
    from matplotlib.patches import Rectangle
    samples = [("Vague answer", _persona_turn(states, "vague")),
               ("Confident, detailed answer", _persona_turn(states, "confident", Category.CAREER_JOURNEY.value))]
    samples = [(label, t) for label, t in samples if t is not None]
    bars = [("vagueness", "vagueness  (lower is better)"), ("specificity", "specificity"), ("depth", "depth"),
            ("confidence", "confidence"), ("completeness", "completeness"), ("quality", "quality")]
    # each panel is as tall as its quoted answer needs (bars need ~4.9 units)
    quotes = [textwrap.wrap(f"\"{t.response_text}\"", 54) for _, t in samples]
    quote_h = [0.45 + 0.31 * len(q) for q in quotes]
    panel_h = [max(4.9, 0.4 + qh + 0.55 + 4 * 0.51 + 0.6) for qh in quote_h]
    fig, ax = _canvas(plt, 16, sum(panel_h) + 0.6 * max(0, len(samples) - 1))
    top = sum(panel_h) + 0.6 * max(0, len(samples) - 1) - 0.3
    for (label, turn), lines, bh, ph in zip(samples, quotes, quote_h, panel_h):
        a = turn.assessment
        ax.text(0, top, label, fontsize=12, fontweight="bold", color=_NAVY, va="center")
        _box(ax, 0, top - 0.4 - bh, 7.6, bh, pal="panel")
        ax.text(0.22, top - 0.62, "\n".join(lines), ha="left", va="top", fontsize=8.5, style="italic",
                color=_INK2, linespacing=1.3)
        found = list(a["elements"])
        found_txt = ", ".join(found[:4]) + (f"  +{len(found) - 4} more" if len(found) > 4 else "") if found else "none"
        rows = [("hedges found", ", ".join(dict.fromkeys(a["hedges"])) or "none"),
                ("vague words", ", ".join(dict.fromkeys(a["generic_terms"])) or "none"),
                ("elements found", found_txt),
                ("still missing", ", ".join(a["missing"]) or "none"),
                ("'we' vs 'I' words", f"{a['we_count']} vs {a['i_count']}")]
        y0 = top - 0.4 - bh - 0.55
        for i, (lab, val) in enumerate(rows):
            ax.text(0, y0 - 0.51 * i, lab, fontsize=9, color=_MUTED, va="center")
            ax.text(2.3, y0 - 0.51 * i, val, fontsize=9, color=_INK, va="center")
        ax.text(8.4, top, "scores, 0 to 1", fontsize=9, color=_MUTED, va="center")
        for i, (key, lab) in enumerate(bars):
            v, yy = float(a[key]), top - 0.64 - 0.72 * i
            ax.text(8.4, yy, lab, fontsize=9.5, color=_INK2, va="center")
            ax.add_patch(Rectangle((12.6, yy - 0.14), 2.4, 0.28, fc=_GRID, ec="none"))
            ax.add_patch(Rectangle((12.6, yy - 0.14), 2.4 * max(0.0, min(1.0, v)), 0.28, fc="#2a78d6", ec="none"))
            ax.text(15.85, yy, f"{v:.2f}", ha="right", va="center", fontsize=9.5, fontweight="bold", color=_INK)
        top -= ph + 0.6
    return fig


# -- figure 3: mean signal scores per demo candidate ---------------------------------
def _fig_signal_heatmap(plt, engine: FollowUpEngine, states: List[ConversationState]):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    keys = ["vagueness", "specificity", "depth", "confidence", "completeness", "quality"]
    cmap = LinearSegmentedColormap.from_list("d34", ["#d4e5fb", "#9ec5f4", "#3987e5", "#1c5cab", "#143f7a"])
    tags = {p["candidate_id"]: p["tag"] for p in PERSONAS}
    H = 2.2 + 0.85 * len(states)
    fig, ax = _canvas(plt, 16, H)
    x0, cw, ch, gap = 2.75, 2.0, 0.75, 0.13
    for j, key in enumerate(keys):
        ax.text(x0 + j * (cw + gap) + cw / 2, H - 1.3, key, ha="center", va="center", fontsize=9.5, color=_INK2)
    for i, s in enumerate(states):
        prim = [t.assessment for t in s.turns if t.kind == "primary" and t.assessment]
        y = H - 1.6 - ch - 0.85 * i
        label = s.name.split()[0] + (f" ({tags[s.candidate_id]})" if s.candidate_id in tags else "")
        ax.text(2.6, y + ch / 2, label, ha="right", va="center", fontsize=10, color=_INK2)
        for j, key in enumerate(keys):
            v = sum(a[key] for a in prim) / len(prim) if prim else 0.0
            x = x0 + j * (cw + gap)
            ax.add_patch(Rectangle((x, y), cw, ch, fc=cmap(v), ec="none"))
            ax.text(x + cw / 2, y + ch / 2, f"{v:.2f}", ha="center", va="center", fontsize=10, fontweight="bold",
                    color="white" if v >= 0.5 else _INK)
    ax.text(0.3, 0.22, "Mean over each candidate's primary answers. Darker = higher. "
                       "Vagueness is the one score where lower is better.", fontsize=8.5, color=_MUTED, va="center")
    return fig


# -- figure 4: the six anti-repetition layers, with live counts ------------------------
def _fig_repetition_layers(plt, engine: FollowUpEngine, states: List[ConversationState]):
    from matplotlib.patches import Rectangle
    counts: Dict[str, int] = {}
    for s in states:
        for k, v in s.guard_counts.items():
            counts[k] = counts.get(k, 0) + v
    cfg = engine.cfg
    limits = [min(p.follow_up_limit, cfg["budget"]["default_follow_ups_per_thread"]) for p in CATEGORY_PROFILE.values()]
    per_phase = " / ".join(str(v) for v in cfg["budget"]["per_phase"].values())
    layers = [
        ("Template reuse", "a template id is never asked twice in one interview",
         counts.get("template_reuse_blocked", 0), "wordings rejected"),
        ("Near-duplicate wording", f"rendered text with word-overlap >= {cfg['repetition']['similarity_threshold']}"
                                   " to any earlier question is rejected",
         counts.get("similar_wording_blocked", 0), "wordings rejected"),
        ("One type per topic", "a topic never gets the same follow-up type twice; use the fallback or stop",
         counts.get("repeat_type_blocked", 0), "repeats blocked"),
        ("One ask per element", "never ask for the same missing element (outcome, plan...) twice",
         counts.get("element_repeat_blocked", 0), "asks blocked"),
        ("Stall and topic limit", f"a follow-up that adds nothing ends the topic; {min(limits)}-{max(limits)}"
                                  " follow-ups per topic",
         counts.get("stall_stop", 0) + counts.get("depth_cap_stop", 0), "topics closed"),
        ("Budgets", f"{cfg['budget']['max_follow_ups_per_interview']} follow-ups per interview; "
                    f"caps per phase ({per_phase})", counts.get("budget_stop", 0), "topics closed"),
    ]
    fig, ax = _canvas(plt, 16, 13.1)
    ax.text(8, 12.75, "A candidate follow-up must pass every gate before it is asked", ha="center", va="center",
            fontsize=11, color=_INK2)
    for i, (title, desc, n, unit) in enumerate(layers):
        top = 12.4 - 1.8 * i
        _box(ax, 0, top - 1.5, 16, 1.5, pal="panel", lw=1.2)
        ax.add_patch(Rectangle((0, top - 1.35), 0.2, 1.2, fc=_NAVY, ec="none"))
        ax.text(0.62, top - 0.75, str(i + 1), ha="center", va="center", fontsize=15, fontweight="bold", color=_NAVY)
        ax.text(1.27, top - 0.5, title, va="center", fontsize=10.5, fontweight="bold", color=_INK)
        ax.text(1.27, top - 1.05, desc, va="center", fontsize=8.5, color=_INK2)
        ax.text(15.68, top - 0.5, str(n), ha="right", va="center", fontsize=15, fontweight="bold", color=_NAVY)
        ax.text(15.68, top - 1.05, unit, ha="right", va="center", fontsize=8, color=_MUTED)
        if i < len(layers) - 1:
            _arrow(ax, (8, top - 1.5), (8, top - 1.8), _MUTED)
    ax.text(0, 0.3, f"Counts: how often each gate fired across the {len(states)} demo interviews "
                    "(a gate that rejects several candidate wordings counts each one).",
            fontsize=8, color=_MUTED, va="center")
    return fig


# -- figure 5: conversation state model -------------------------------------------------
def _fig_state_model(plt, engine: FollowUpEngine, states: List[ConversationState]):
    fig, ax = _canvas(plt, 16, 9.75)
    cols = [
        ("ConversationState", "one per interview", "blue", 0.0, 4.8,
         ["candidate_id, role_type", "phase, cursor_phase/slot", "ability, level", "follow_up_total",
          "asked_template_ids", "asked_texts", "guard_counts", "trajectory", "current_question_id",
          "threads[]   turns[]"]),
        ("TopicThread", "one per primary question", "orange", 5.52, 4.95,
         ["thread_id, category", "required[]", "covered[]   (cumulative)", "follow_ups[]  (types asked)",
          "asked_targets[]", "follow_up_limit", "last_quality", "stalled", "status, close_reason"]),
        ("Turn", "one per asked question", "green", 11.2, 4.8,
         ["question_id, kind", "category, phase, level", "text, template_id", "required[], min_words",
          "response_text", "assessment{}", "decision{ action,", "  reason, path[], notes[] }"]),
    ]
    for title, sub, pal, x, w, rows in cols:
        _box(ax, x, 2.05, w, 7.37, pal=pal)
        ax.text(x + w / 2, 8.91, title, ha="center", va="center", fontsize=11, fontweight="bold", color=_INK)
        ax.text(x + w / 2, 8.33, sub, ha="center", va="center", fontsize=9, style="italic", color=_INK2)
        for i, line in enumerate(rows):
            ax.text(x + 0.32, 7.61 - 0.56 * i, line, va="center", fontsize=9, family="monospace", color=_INK)
    for x0, x1 in ((4.8, 5.52), (10.47, 11.2)):
        _arrow(ax, (x0, 6.07), (x1, 6.07))
        ax.text((x0 + x1) / 2, 6.5, "1..*", ha="center", va="center", fontsize=8.5, color=_INK2)
    note = ("Plain data: state.to_dict() -> JSON -> ConversationState.from_dict(). Stored between requests, an "
            "interview resumes at current_question_id and continues exactly as an uninterrupted one would "
            "(verified by the self-test suite).")
    for i, line in enumerate(textwrap.wrap(note, 100)):
        ax.text(0, 1.41 - 0.6 * i, line, fontsize=8.5, color=_INK2, va="center")
    return fig


# -- figure 6: the adaptive questioning loop -------------------------------------------
def _fig_loop(plt, engine: FollowUpEngine, states: List[ConversationState]):
    fig, ax = _canvas(plt, 16, 9.2)
    xs, w, h, top_y, bot_y = (0.0, 4.16, 8.32, 12.48), 3.52, 2.24, 5.85, 1.68
    top_row = [("1  Ask", "primary question at the\ncandidate's current tier", "grey"),
               ("2  Capture", "response text stored\non the turn", "grey"),
               ("3  Analyse", "hedges, elements, specificity,\ndepth, confidence", "blue"),
               ("4  Decide", "walk the decision tree,\nrecord the path", "orange")]
    bottom_row = [("Next question", "a follow-up on the same\ntopic, or the next topic", "white"),
                  ("7  Adapt", "ability EMA >\npromote / demote level", "purple"),
                  ("6  Update state", "thread, covered elements,\nbudgets, asked list", "green"),
                  ("5  Generate", "type + tier + slots,\nno repeats", "yellow")]
    for x, (title, body, pal) in zip(xs, top_row):
        _box(ax, x, top_y, w, h, title, body, pal=pal, title_size=11, body_size=8)
    for x, (title, body, pal) in zip(xs, bottom_row):
        _box(ax, x, bot_y, w, h, title, body, pal=pal, title_size=11, body_size=8)
    for i in range(3):
        _arrow(ax, (xs[i] + w, top_y + h / 2), (xs[i + 1], top_y + h / 2))
        _arrow(ax, (xs[i + 1], bot_y + h / 2), (xs[i] + w, bot_y + h / 2))
    _arrow(ax, (xs[3] + w / 2, top_y), (xs[3] + w / 2, bot_y + h))
    _arrow(ax, (xs[0] + w / 2, bot_y + h), (xs[0] + w / 2, top_y))
    ax.text(8, 0.67, "The loop runs once per answer; a follow-up re-enters at step 2, a new topic re-enters at step 1.",
            ha="center", va="center", fontsize=9, color=_MUTED)
    return fig


# -- figure 7: difficulty levels, thresholds and hysteresis ------------------------------
def _fig_difficulty(plt, engine: FollowUpEngine, states: List[ConversationState]):
    from matplotlib.patches import FancyBboxPatch, Rectangle
    d, bar = engine.cfg["difficulty"], engine.cfg["analysis"]["depth_bar"]
    alpha = d["ema_alpha"]
    fig, ax = _canvas(plt, 16, 11.7)
    ax.text(0, 10.56, f"ability = {alpha:g} x answer quality + {1 - alpha:g} x previous ability      "
                      f"(starts at {d['start_ability']:.2f}, level {d['start_level']})",
            va="center", fontsize=10.5, color=_INK2)
    note = ("Thresholds differ by direction on purpose (hysteresis), so a borderline answer cannot flip "
            "the level back and forth. One step at most per answer.")
    for i, line in enumerate(textwrap.wrap(note, 92)):
        ax.text(0, 9.98 - 0.45 * i, line, va="center", fontsize=8.5, color=_MUTED)
    desc = {3: f"tier-3 primary questions  |  scenario follow-ups with an extra constraint  |  depth bar {bar['3']:.2f}",
            2: f"tier-2 primary questions  |  why / how probes, standard scenarios  |  depth bar {bar['2']:.2f}",
            1: f"tier-1 primary questions  |  gentle, single-part follow-ups  |  depth bar {bar['1']:.2f}"
               + ("  |  start level" if d["start_level"] == 1 else "")}
    band_top = {3: 8.8, 2: 5.51, 1: 2.22}
    for lvl in (3, 2, 1):
        top, color = band_top[lvl], _LEVEL_COLOR[lvl]
        ax.add_patch(FancyBboxPatch((0, top - 1.76), 16, 1.76, boxstyle="round,pad=0,rounding_size=0.15",
                                    ec=color, fc="#f6f6f4", lw=2.2))
        ax.add_patch(Rectangle((0, top - 1.6), 0.25, 1.44, fc=color, ec="none"))
        ax.text(0.63, top - 0.54, f"Level {lvl} - {LEVEL_NAMES[lvl]}", va="center", fontsize=12, fontweight="bold",
                color=_INK)
        ax.text(0.63, top - 1.14, desc[lvl], va="center", fontsize=9, color=_INK2)
    for low in (2, 1):
        high = low + 1
        y_lo, y_hi = band_top[low], band_top[high] - 1.76
        _arrow(ax, (2.24, y_lo), (2.24, y_hi - 0.05), _YES_GREEN, lw=2.4)
        _arrow(ax, (3.84, y_hi), (3.84, y_lo + 0.05), _DEMOTE_RED, lw=2.4)
        mid = (y_lo + y_hi) / 2
        ax.text(4.64, mid + 0.3, f"promote to level {high} when ability >= {d['promote_at'][str(low)]:.2f}",
                va="center", fontsize=9.5, fontweight="bold", color=_YES_GREEN)
        ax.text(4.64, mid - 0.3, f"demote to level {low} when ability < {d['demote_below'][str(high)]:.2f}",
                va="center", fontsize=9.5, fontweight="bold", color=_DEMOTE_RED)
    return fig


# -- figure 8: ability, quality, level and decision on every answer -----------------------
def _fig_trajectories(plt, engine: FollowUpEngine, states: List[ConversationState]):
    from matplotlib.lines import Line2D
    style = {p["candidate_id"]: p["style"] for p in PERSONAS}
    fig, axes = plt.subplots(len(states), 1, figsize=(8.0, 1.56 * len(states) + 0.8), squeeze=False)
    for ax, s in zip(axes[:, 0], states):
        answered = [t for t in s.turns if t.decision]
        x = list(range(1, len(s.trajectory) + 1))
        ax.plot(x, [t["ability"] for t in s.trajectory], color="#2a78d6", lw=2.2, zorder=2)
        ax.scatter(x, [t["quality"] for t in s.trajectory], s=18, color="#7f7e79", edgecolor="white",
                   linewidth=0.8, zorder=3)
        for xi, turn, point in zip(x, answered, s.trajectory):
            ax.text(xi, 1.08, f"L{point['level']}", ha="center", va="bottom", fontsize=7, color=_INK2)
            ax.scatter([xi], [-0.12], marker="s", s=40, color=_type_color(turn.decision["action"]),
                       edgecolor="white", linewidth=0.8, zorder=3, clip_on=False)
        ax.set_ylim(-0.2, 1.05)
        ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
        ax.set_xticks(x)
        ax.set_xlim(0.5, len(x) + 0.5)
        ax.grid(axis="y", color=_GRID, lw=0.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(_GRID)
        ax.tick_params(length=0, labelsize=8, colors=_INK2)
        ax.set_title(f"{s.name} - {style.get(s.candidate_id, s.experience_level)}", loc="left", fontsize=10,
                     fontweight="bold", pad=14)
    axes[-1, 0].set_xlabel("response number (each dot = one answer; L = level in force; "
                           "square = decision taken on that answer)", fontsize=8.5, color=_INK2)
    handles = [Line2D([], [], color="#2a78d6", lw=2.2, label="ability (EMA)"),
               Line2D([], [], marker="o", ls="", color="#7f7e79", markeredgecolor=_INK, label="answer quality")]
    handles += [Line2D([], [], marker="s", ls="", color=_type_color(k), markeredgecolor=_INK, label=k)
                for k in ("clarification", "deepening", "example", "scenario", "advance")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.4)
    return fig


# -- figure 9: the decision tree, laid out from the tree data ------------------------------
def _fig_decision_tree(plt, engine: FollowUpEngine, states: List[ConversationState]):
    tree = engine.tree
    fig, ax = _canvas(plt, 16, 17.7)
    row_top = lambda r: 17.12 - 1.505 * r          # noqa: E731
    bh = 1.21
    col = {"main": (0.0, 4.32), "leaf": (5.12, 3.52), "sub": (9.1, 3.75), "subleaf": (13.4, 2.6)}

    def chain(start: str) -> Tuple[List[TreeNode], TreeNode]:
        """Follow the 'no' branches from `start`: -> (internal nodes, final leaf)."""
        nodes, n = [], tree.nodes[start]
        while not n.is_leaf:
            nodes.append(n)
            n = tree.nodes[n.no]
        return nodes, n

    def question(n: TreeNode, x: float, y: float, w: float, main: bool) -> None:
        """`main` = left column, which has more room than the sub-question chain."""
        _box(ax, x, y, w, bh, pal="dark")
        ax.text(x + 0.18, y + bh / 2, n.node_id, va="center", fontsize=11 if main else 10.5, fontweight="bold",
                color=_NAVY)
        ax.text(x + (0.95 if main else 0.85), y + bh / 2,
                textwrap.fill(_TREE_SHORT.get(n.node_id, n.description), 24 if main else 22),
                va="center", fontsize=9 if main else 8.5, color=_INK, linespacing=1.15)

    def leaf(n: TreeNode, x: float, y: float, w: float) -> None:
        pal = _TYPE_PAL.get(n.action, "quiet")
        _box(ax, x, y, w, bh, pal=pal, lw=2.0 if pal != "quiet" else 1.6)
        ax.text(x + 0.21, y + bh - 0.38, n.action.upper(), va="center", fontsize=9.5, fontweight="bold", color=_INK)
        ax.text(x + 0.21, y + 0.36, (n.reason or "").replace("_", " "), va="center", fontsize=8.5, color=_INK2)

    def yes_arrow(x0: float, x1: float, y: float) -> None:
        _arrow(ax, (x0, y), (x1, y), _YES_GREEN)
        ax.text(x0 + 0.06, y + 0.3, "yes", va="center", fontsize=8, fontweight="bold", color=_YES_GREEN)

    def no_arrow(x: float, y0: float, y1: float) -> None:
        _arrow(ax, (x, y0), (x, y1), _INK2)
        ax.text(x + 0.14, (y0 + y1) / 2 - 0.02, "no", va="center", fontsize=8.5, fontweight="bold", color=_INK2)

    def elbow(x: float, y0: float, x1: float, y1: float) -> None:
        ax.plot([x, x], [y0, y1], color=_INK2, lw=1.6)
        _arrow(ax, (x, y1), (x1, y1), _INK2)
        ax.text(x + 0.14, y0 - 0.3, "no", va="center", fontsize=8.5, fontweight="bold", color=_INK2)

    def draw_chain(start: str, first_row: int, qcol: str, lcol: str) -> None:
        nodes, final = chain(start)
        qx, qw = col[qcol]
        lx, lw_ = col[lcol]
        for r, n in enumerate(nodes, start=first_row):
            y = row_top(r) - bh
            question(n, qx, y, qw, qcol == "main")
            target = tree.nodes[n.yes]
            if target.is_leaf:
                leaf(target, lx, y, lw_)
                yes_arrow(qx + qw, lx, y + bh / 2)
            else:                                   # a sub-question chain opens to the right
                sx = col["sub"][0]
                yes_arrow(qx + qw, sx, y + bh / 2)
                ax.text(sx, row_top(r) + 0.82, "INCOMPLETE - WHAT IS MISSING?" if n.node_id == "C4"
                        else f"{n.node_id} - YES BRANCH", fontsize=9.5, fontweight="bold", color=_MUTED, va="center")
                draw_chain(target.node_id, r, "sub", "subleaf")
            if r < first_row + len(nodes) - 1:
                no_arrow(qx + qw / 2, y, row_top(r + 1))
        last_y = row_top(first_row + len(nodes)) - bh
        leaf(final, lx, last_y, lw_)
        elbow(qx + qw / 2, row_top(first_row + len(nodes) - 1) - bh, lx, last_y + bh / 2)

    main_nodes, _ = chain(tree.root)
    groups = [(p, [n.node_id for n in main_nodes if n.node_id.startswith(p)]) for p in ("G", "C", "Q")]
    names = {"G": "GUARDS end the topic cheaply", "C": "CLASSIFY the answer", "Q": "RATE a complete answer"}
    header = "   |   ".join(f"{names[p]} ({ids[0]}-{ids[-1]})" for p, ids in groups if ids)
    ax.text(0, 17.38, header, va="center", fontsize=9, fontweight="bold", color=_MUTED)
    draw_chain(tree.root, 0, "main", "leaf")

    ax.text(9.6, 16.82, "FOLLOW-UP TYPES", va="center", fontsize=9.5, fontweight="bold", color=_MUTED)
    for i, kind in enumerate(("clarification", "deepening", "example", "scenario", "advance")):
        top = 16.08 - 1.05 * i
        _box(ax, 9.6, top - 0.7, 0.6, 0.7, pal=_TYPE_PAL[kind], lw=2.0)
        ax.text(10.5, top - 0.14, kind.upper(), va="center", fontsize=10, fontweight="bold", color=_INK)
        ax.text(10.5, top - 0.58, _TYPE_BLURB[kind], va="center", fontsize=8.5, color=_INK2)
    ax.text(9.6, 10.4, textwrap.fill("Each leaf may carry fallbacks: if its follow-up type was already used on "
                                     "the topic, the fallback is tried, otherwise the topic is closed.", 52),
            va="center", fontsize=8.5, color=_MUTED, linespacing=1.4)
    return fig


# -- figure 10: follow-up questions asked, by type ------------------------------------------
def _fig_followup_mix(plt, engine: FollowUpEngine, states: List[ConversationState]):
    from matplotlib.patches import Patch
    kinds = ["clarification", "deepening", "example", "scenario"]
    fig, ax = plt.subplots(figsize=(8.0, 0.5 * len(states) + 1.1))
    for i, s in enumerate(states):
        mix, left = summarise(s)["follow_up_mix"], 0
        for k in kinds:
            v = mix.get(k, 0)
            if v:
                ax.barh(i, v, left=left, height=0.5, color=_type_color(k), edgecolor="white", linewidth=2.5)
                ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=9, fontweight="bold",
                        color="white" if k == "clarification" else _INK)
                left += v
        ax.text(left + 0.2, i, str(left), va="center", fontsize=9, color=_INK2)
    ax.set_yticks(range(len(states)), [s.name.split()[0] for s in states], fontsize=10, color=_INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, engine.cfg["budget"]["max_follow_ups_per_interview"] + 0.6)
    ax.set_xlabel("follow-up questions asked", fontsize=9, color=_INK2)
    ax.grid(axis="x", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(length=0, labelsize=9, colors=_INK2)
    ax.legend(handles=[Patch(color=_type_color(k), label=k) for k in kinds], loc="lower center",
              bbox_to_anchor=(0.5, 1.04), ncol=len(kinds), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


FIGURES: List[Tuple[str, Callable]] = [
    ("fig01_engine_architecture", _fig_architecture),
    ("fig02_analyzer_vague_vs_confident", _fig_analyzer),
    ("fig03_signal_scores_by_candidate", _fig_signal_heatmap),
    ("fig04_anti_repetition_layers", _fig_repetition_layers),
    ("fig05_conversation_state_model", _fig_state_model),
    ("fig06_adaptive_questioning_loop", _fig_loop),
    ("fig07_difficulty_levels", _fig_difficulty),
    ("fig08_ability_trajectories", _fig_trajectories),
    ("fig09_decision_tree", _fig_decision_tree),
    ("fig10_follow_up_mix", _fig_followup_mix),
]


def render_figures(engine: FollowUpEngine, states: List[ConversationState], outdir: Path) -> List[Path]:
    """Write the ten report diagrams as PNG files into `outdir` and return their paths.
    Raises RuntimeError when matplotlib is missing (the engine itself never needs it)."""
    try:
        import matplotlib
        if "matplotlib.pyplot" not in sys.modules:
            matplotlib.use("Agg")                  # headless: no display needed
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("--figures needs matplotlib (pip install matplotlib)") from exc
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.titlecolor": _INK}):
        for name, draw in FIGURES:
            fig = draw(plt, engine, states)
            path = outdir / f"{name}.png"
            fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.08, facecolor="white")
            plt.close(fig)
            paths.append(path)
    return paths


# =============================================================================
# 14. CLI / DEMO RUNNER
# =============================================================================

def summarise(state: ConversationState) -> dict:
    fu = [t for t in state.turns if t.kind != "primary"]
    mix = {k.value: sum(1 for t in fu if t.kind == k.value) for k in FollowUpType if k != FollowUpType.ADVANCE}
    return {"turns": len(state.turns), "primary_questions": len(state.turns) - len(fu),
            "follow_ups": len(fu), "follow_up_mix": mix, "final_level": state.level,
            "final_ability": round(state.ability, 3), "guard_counts": state.guard_counts}


def build_report(engine: FollowUpEngine, states: List[ConversationState], tests: dict) -> dict:
    lib = engine.generator.templates
    return {
        "system_version": __version__,
        "config": CONFIG,
        "answer_elements": list(ELEMENTS),
        "decision_tree": engine.tree.to_dict(),
        "difficulty_framework": {
            "levels": {str(k): v for k, v in LEVEL_NAMES.items()},
            "primary_question_tiers": [asdict(q) for q in build_primary_bank()],
            "category_profiles": {c.value: {k: (list(v) if isinstance(v, tuple) else v)
                                            for k, v in asdict(p).items() if k != "keywords"}
                                  for c, p in CATEGORY_PROFILE.items()},
            "phase_plan": [{"phase": p.value, "categories": [c.value for c in cs]} for p, cs in PHASE_PLAN],
        },
        "follow_up_template_library": {
            "count": len(lib),
            "by_type": {t: sum(1 for x in lib if x.type == t) for t in ("clarification", "deepening", "example", "scenario")},
            "templates": [asdict(t) for t in lib],
        },
        "demo_interviews": [
            {"candidate_id": s.candidate_id, "name": s.name, "experience_level": s.experience_level,
             "role_type": s.role_type, "style": p["style"], "synthetic": True,
             "summary": summarise(s), "trajectory": s.trajectory, "state": s.to_dict()}
            for s, p in zip(states, PERSONAS)],
        "self_test": tests,
    }


def print_transcript(state: ConversationState) -> None:
    print(f"\n=== {state.name} ({state.experience_level}/{state.role_type}) - "
          f"{len(state.turns)} turns, {state.follow_up_total} follow-ups, final level {state.level} ===")
    for t in state.turns:
        tag = "" if t.kind == "primary" else f" [{t.kind.upper()}]"
        print(f"  {t.question_id} L{t.level}{tag}: {t.text}")
        print(f"      A: \"{(t.response_text or '')[:96]}{'...' if len(t.response_text or '') > 96 else ''}\"")
        d = t.decision
        print(f"      -> {d['action']}/{d['reason']}   q={t.assessment['quality']:.2f} "
              f"vague={t.assessment['vagueness']:.2f} depth={t.assessment['depth']:.2f} "
              f"conf={t.assessment['confidence']:.2f}  path={' > '.join(p.split(':')[0] for p in d['path'])}")
        for n in d["notes"]:
            print(f"         note: {n}")


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # a literal, not __doc__: docstrings are stripped under `python -OO`
    ap = argparse.ArgumentParser(description="Day 34 - Dynamic Follow-Up Logic: runs the five demo "
                                             "interviews and the self-test, and writes the JSON report.")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "data" / "interview_ai_data" / "day_34"), help="where to write the JSON report")
    ap.add_argument("--figures", metavar="DIR", help="also render the documentation diagrams into DIR (needs matplotlib)")
    ap.add_argument("--quiet", action="store_true", help="skip the printed transcripts")
    args = ap.parse_args(argv)

    engine = FollowUpEngine()
    framework = AdaptiveQuestioningFramework(engine)
    states = [run_persona(framework, p) for p in PERSONAS]
    tests = run_self_tests()
    report = build_report(engine, states, tests)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "followup_engine_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.quiet:
        for s in states:
            print_transcript(s)
    print(f"\nSelf-test: {tests['passed']}/{tests['total']} passed")
    for c in tests["cases"]:
        if not c["passed"]:
            print(f"  FAIL [{c['group']}] {c['name']}: {c['detail']}")
    print(f"Wrote: {path}")

    if args.figures:
        try:
            figures = render_figures(engine, states, Path(args.figures))
        except RuntimeError as exc:
            print(f"Figures not written: {exc}", file=sys.stderr)
            return 2
        print(f"Wrote {len(figures)} figures to: {Path(args.figures).resolve()}")
    return 0 if tests["passed"] == tests["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
