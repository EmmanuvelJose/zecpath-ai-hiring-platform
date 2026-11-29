"""
Day 47 - Technical Skill Scoring Model
======================================
Zecpath AI Recruitment Platform: scores the answers of the Day 46 technical interview on the depth of
technical knowledge, not on keywords alone.

One file covers the three Day 47 deliverables:

  1) Technical scoring engine         -> PARAMETERS, RUBRIC, LEVEL_EXPECT, analyze(), TechnicalScorer
       Four scoring parameters (accuracy, depth of explanation, logical reasoning, real-world
       applicability), each 0-4 with written anchors; a rubric per question type (conceptual,
       experience, scenario stage, probe) and per level L1-L5; shallow vs deep detection (no answer,
       off-topic, parroting, buzzword list, shallow, adequate, deep); normalisation across difficulty
       levels onto one ability scale; an explanation for every number.
  2) Skill-wise scoring breakdown     -> skill_breakdown()
       Per skill domain: demonstrated level with an 80% interval (shrunk towards the overall level
       when evidence is thin), fit against the band bar, parameter profile, confidence, and
       claimed-on-resume vs demonstrated.
  3) Technical evaluation report      -> REPORT_SCHEMA, build_report(), render_text()
       A fixed JSON format (validated against its schema) and a printable text rendering, with an
       advisory recommendation that a person confirms.

Plugs into Day 46 behind the same interface: the engine's grade replaces the provisional key-point
signal, so the Day 46 staircase now adapts on Day 47 scores. Day 46 is loaded by path and never
modified; it in turn loads Day 9 (skill dictionary), Day 10 (experience parser) and Day 45 (handover).

Evidence that the scores mean something: a hand-written gold set of 32 answers labelled by a person
(grade and depth class), and simulated interviews whose answers are generated as text from a known
ability, so the engine's level estimate can be compared with the truth. Pure standard library.

Usage
-----
  python technical_scoring_engine.py                        # build -> technical_evaluation_reports.json
  python technical_scoring_engine.py --score JS-201 "A closure is an inner function that ..."
  python technical_scoring_engine.py --score SC-MERN-3 --stage 2 "First I would run explain() ..."
  python technical_scoring_engine.py --report T03           # text report for a Day 46 demo candidate
  python technical_scoring_engine.py --interview frontend_react --years 1.5   # answer at the console
  python technical_scoring_engine.py --gold | --rubric | --validate 10 | --selftest

Exit codes: 0 success, 1 a self-test or validation check failed, 2 setup error.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import sys
from dataclasses import dataclass, field

VERSION = "1.0.0"
OUT_FILE = "technical_evaluation_reports.json"
SCHEMA_ID = "zecpath/technical-evaluation-report/1.0"
RUBRIC_VERSION = "TSR-1.0"
DAY46_FILE = ("interview_ai", "technical_interview_blueprint.py")


class SetupError(RuntimeError):
    pass


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY46_FILE)):
            return c
    raise SetupError("Day 46 technical_interview_blueprint.py not found (expected under 'interview_ai/')")


def _load_day46():
    path = os.path.join(_find_root(), *DAY46_FILE)
    spec = importlib.util.spec_from_file_location("zecpath_day46", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zecpath_day46"] = mod
    spec.loader.exec_module(mod)
    mod.__path_used__ = path
    return mod


try:
    d46 = _load_day46()
except SetupError as _exc:
    print(f"setup error: {_exc}")
    sys.exit(2)

BANDS, ROLES, DOMAINS, SCORED = d46.BANDS, d46.ROLES, d46.DOMAINS, d46.SCORED
AS_OF = d46.AS_OF


# ---------------------------------------------------------------------------
# 1) Scoring parameters, anchors and the rubric per question type and level
# ---------------------------------------------------------------------------
PARAMETERS = {
    "accuracy": {"name": "Accuracy of answer",
                 "asks": "Is what the candidate said correct, and does it cover what the question needs?",
                 "signals": ["key-point coverage (Day 46 key points; any listed alternative counts)",
                             "misconception catalogue: -0.30 per stated misconception (negation-aware)"]},
    "depth": {"name": "Depth of explanation",
              "asks": "Does the answer go beyond the definition: how and why it works, specifics, limits?",
              "signals": ["mechanism sentences (a technical term and a causal/mechanism cue in one sentence)",
                          "technical terms used inside explanations (not in a bare list)",
                          "elaboration length against the level target", "edge cases, limits, costs"]},
    "reasoning": {"name": "Logical reasoning",
                  "asks": "Are the claims connected: cause and effect, comparisons, conditions, ordered steps?",
                  "signals": ["causal links", "breadth: causal, contrast, conditional, sequence",
                              "reasoning cues per sentence"]},
    "applicability": {"name": "Real-world applicability",
                      "asks": "Can the candidate apply it: examples, concrete numbers or code, operations?",
                      "signals": ["examples and own experience", "concrete details (numbers with units, code, tools)",
                                  "operational concerns (tests, monitoring, deploys, users, cost)"]},
}
PARAMS = list(PARAMETERS)
ANCHORS = {
    "accuracy": ["nothing correct, or contradicts the concept", "a fragment is right; most key points missing or a misconception",
                 "about half of the key points, no serious error", "most key points, no error",
                 "all key points, precise, no error"],
    "depth": ["no explanation", "definition or restatement only", "says what it does, with some specifics",
              "explains how or why it works, with specifics", "mechanism, specifics and limits at the level asked"],
    "reasoning": ["unconnected statements or a list", "one link between ideas", "cause and effect in places",
                  "a connected argument with comparisons or conditions",
                  "a complete chain: causes, trade-offs, conditions, ordered steps"],
    "applicability": ["abstract only", "a generic mention of use", "one example or concrete detail",
                      "an example with concrete details", "own experience with numbers, tools and operations"],
}

# Weights per question type. A probe is scored with the weights of the item it follows.
RUBRIC = {
    "conceptual": {"weights": {"accuracy": 0.40, "depth": 0.25, "reasoning": 0.20, "applicability": 0.15},
                   "accuracy_means": "the concepts the question is about (key points)",
                   "emphasis": "correct and explained; examples help but are not required at L1-L2"},
    "experience": {"weights": {"accuracy": 0.25, "depth": 0.25, "reasoning": 0.20, "applicability": 0.30},
                   "accuracy_means": "the elements a credible account contains (own part, evidence, cause, outcome)",
                   "emphasis": "own, specific experience with numbers and decisions; rehearsed generalities score low"},
    "scenario": {"weights": {"accuracy": 0.30, "depth": 0.20, "reasoning": 0.30, "applicability": 0.20},
                 "accuracy_means": "the actions the stage needs (key points of the stage)",
                 "emphasis": "ordered, justified steps; trade-offs at L4-L5"},
}
TYPE_WORDS = {"conceptual": 1.0, "experience": 1.3, "scenario": 1.0}       # length target multiplier
# What 'deep enough' means at each difficulty level (Day 46 L1-L5).
LEVEL_EXPECT = {
    1: {"words": 18, "mechanisms": 1, "terms": 2, "reasoning_types": 1, "edge_required": False},
    2: {"words": 26, "mechanisms": 1, "terms": 3, "reasoning_types": 2, "edge_required": False},
    3: {"words": 38, "mechanisms": 2, "terms": 4, "reasoning_types": 2, "edge_required": True},
    4: {"words": 50, "mechanisms": 2, "terms": 5, "reasoning_types": 3, "edge_required": True},
    5: {"words": 65, "mechanisms": 3, "terms": 6, "reasoning_types": 3, "edge_required": True},
}
SUB_WEIGHTS = {
    "depth": {"mechanisms": 0.25, "terms": 0.20, "length": 0.35, "edges": 0.20},
    "reasoning": {"causal": 0.45, "breadth": 0.35, "density": 0.20},
    "applicability": {"examples": 0.45, "concrete": 0.30, "operations": 0.25},
}
SCORING = {
    "misconception_penalty": 0.30, "max_misconception_penalty": 0.60,
    "accuracy_gate": [0.25, 0.75],          # quality <= 0.25 + 0.75 x accuracy: fluent but wrong cannot pass
    "caps": {"buzzword": 0.40, "parroting": 0.25, "off_topic": 0.15, "no_answer": 0.0},
    "grade_cuts": {"strong": 0.68, "adequate": 0.45},
    "probe_keypoints": 2,                   # a simplify/hint probe needs 2 key points, not the full list
}
DEPTH_CLASSES = {
    "no_answer": "no attempt, 'I don't know', or under 3 words",
    "off_topic": "no key point, at most one technical term and one topic word, <= 15% overlap with the "
                 "question, and it does not refer back to it ('it ...', 'this ...')",
    "parroting": "restates the question: 6+ words but at most 2 new content words (or 4 with 70% overlap)",
    "buzzword": "a list of terms (3+ fragments, mean <= 4 and max <= 6 words, at most 2 sentences, no causal link): name-dropping",
    "shallow": "definition-level or mostly wrong: accuracy < 0.35, accuracy < 0.5 with depth < 0.35, or depth, "
               "reasoning and application all < 0.3",
    "adequate": "correct in the main with some explanation, but not the full mechanism, reasoning and application",
    "deep": "accurate (>= 0.6), explains the mechanism (depth >= 0.55) and connects ideas (reasoning >= 0.5)",
}
SHALLOW_SET = ("off_topic", "parroting", "buzzword", "shallow")

# Normalization: answer quality at level L -> demonstrated ability on the L0-L6 scale. The anchors follow
# the Day 46 response model, where 'strong' means ability >= L + 0.5 and 'weak' means ability < L - 0.5.
NORMALIZE = {
    "anchors": [[0.0, -1.5], [0.45, -0.5], [0.68, 0.5], [1.0, 1.25]],   # (quality, offset from the level asked)
    "aggregation": "grid posterior over ability 0-6 with the Day 46 response model; soft grades from quality",
    "grid_step": 0.05, "soft_width": 0.02, "interval": 0.8, "temper": 0.6,
    "item_weight": {"conceptual": 1.0, "experience": 0.8, "scenario": 0.7, "probe": 0.5},
    "prior_sd": 1.0, "skill_prior_sd": 0.6,
    "score_per_level": 20,                  # technical score = 20 x demonstrated level, capped at 100
    "fit_cuts": {"exceeds": 0.5, "meets": -0.25, "developing": -1.0},
}
RECOMMENDATION_RULES = [
    ("R1", "integrity escalation or a high integrity alert", "Hold for review"),
    ("R2", "interview not completed, early stop (P7) or fewer than 5 scored answers", "Hold for review"),
    ("R3", "fit >= Meets, no must-cover skill at Gap, shallow share < 40%", "Advance"),
    ("R4", "fit >= Meets but a must-cover skill at Gap or shallow share >= 40%", "Advance with reservations"),
    ("R5", "fit between -0.75 and -0.25 (borderline)", "Hold for review"),
    ("R6", "fit below -0.75 levels", "Do not advance"),
]


# ---------------------------------------------------------------------------
# 2) Lexicons: cue patterns for the four parameters
# ---------------------------------------------------------------------------
def _rx(p):
    return re.compile(p, re.I)


CUES = {
    "causal": _rx(r"\b(because|since|so that|so|therefore|hence|thus|as a result|which means|that means|this means|"
                  r"that is why|that's why|leads? to|causes|caused|due to|otherwise|in order to)\b"),
    "contrast": _rx(r"\b(but|however|whereas|instead|on the other hand|trade-?offs?|downsides?|versus|vs\.?|"
                    r"compared (to|with)|rather than|unlike|although|while)\b"),
    "conditional": _rx(r"\b(if|unless|only when|depends|in case|when)\b"),
    "sequence": _rx(r"\b(first|firstly|then|next|finally|after that|afterwards|second|secondly|step)\b"),
}
MECH = _rx(r"\b(internally|under the hood|behind the scenes|works by|implemented|at runtime|in memory|the reason|"
           r"mechanism|keeps? (a |the )?(reference|track|pointer)|reference|stores?|stored|captures?|maintains?|"
           r"single[- ]thread(ed)?|because|so that|which means|so)\b|o\(\s*(1|n|log ?n|n log n)\s*\)")
EDGE = _rx(r"\b(except|edge cases?|corner cases?|unless|caveat|limitations?|pitfalls?|careful|gotchas?|watch out|"
           r"downsides?|does not help|doesn't help|not always|fails?|failure|risk|costs?|only (works|helps|if)|"
           r"trade-?offs?|stale|bottleneck)\b")
EXAMPLE = _rx(r"(for example|for instance|e\.g\.|such as|in my (last |previous |current )?(project|team|job|company|role)|"
              r"\bin our\b|\bat work\b|in production|\bwe (used|had|built|added|moved|saw|hit|found|run|key|alert)|"
              r"\bi (used|built|added|moved|wrote|fixed|implemented|led|chose|enable|use|check|diagnose|key)|"
              r"the classic case|a common (use|case|example)|last (year|month|week|quarter))")
NUMBER = _rx(r"\b\d[\d,.]*\s?(ms|s|sec|seconds|minutes|%|percent|gb|mb|kb|rps|qps|users|rows|requests|million|k|x|"
             r"times|orders|documents|customers|per second|cores?)?\b")
CODE = re.compile(r"\w+\(\)|\w+\.\w+\(|\b[a-z]+[A-Z]\w+|\{[^}]{1,60}\}|\bSELECT\b|--\w+|@\w+")
OPS = _rx(r"\b(monitor\w*|alert\w*|dashboards?|tests?|testing|deploy\w*|roll ?outs?|rollbacks?|staging|production|"
          r"latency|p9[59]|costs?|security|scal\w+|load|users?|customers?|on-call|incidents?|metrics?|logs?|ci|sla|"
          r"slo|throughput|retr(y|ies)|rbac|encrypt\w*)\b")
HEDGE = _rx(r"\b(i think|maybe|probably|not sure|i guess|kind of|sort of|i believe)\b")
NO_ANSWER = _rx(r"^\s*((sorry|um+|uh+|honestly|well)[,.!\s]*)*(i\s*(do\s*not|don'?t)\s*(know|remember)|no idea|"
                r"not sure|pass|skip|no|i have no idea|i can'?t (answer|remember)|no clue)\b[\s.!,]*(sorry)?[\s.!]*$")
NEGATION = _rx(r"\b(not|n't|never|no longer|isn't|doesn't|myth|wrong|mistake|misconception)\b")
WORD = re.compile(r"[a-z0-9][a-z0-9'+#._/-]*[a-z0-9+#]|[a-z0-9]")
STOP = set("""a an the is are was were be been being it its it's this that these those of to in on for with as at by
from and or but if so then than i you we they he she my our your their me us do does did done have has had can could
would should will just also not no there here what which who when where how why about into out up down very more most
some any all one two use used uses using thing things like get gets make makes really basically way well lot also
because since while only even such other each both same much many say said know""".split())
GENERIC_TERMS = set("""why how order change issue problem result outcome reason plan people team users user impact fix learn
option options data file code error wrong example recent last try ask docs test tests release design approach
requirement problem symptom trade-off because measure compare outcome result own part the a access action active
adoption affected agree aligned alternative apply approval archive audience bar bigger blocks body build call cancel
category central challenge changed channel charge chart cheap cheaper check choose chose clean close clutter collection
column combine command commit compar complex component connection connections cons consent console context control
controlled count country covered create created criteria custom customer daily date decid decision declare defin
definition delete deleted describe desired detect develop difference differently disable document documentation domain
double drill drop duplicat duplicate duplicates duration edge email embed empty entity errors event evidence examples
experience experiment explo expose extend fact fair fast faster feedback fetch few fields files filter find
fine-grained finish first flag flexible found freeze frequent fresh function future gate generate global goal group
groups grows growth guaranteed handle headline health history identify ignore image images income indicator inner input
insert inspect instance internal interval island key label largest latest layer layers left lesson light lightweight
limit line linear list listen load loading local long-term lost main managed many map mapping mask match matching max
maximum mean median method middle millions min minimal minimum missing model module modules month multiple named
negotiating negotiation negotiaton nested net new next noise novelty null number objective official often outer owner
ownership parameter parent partial pass pause pay peak percentage personal phase pin platform polic policy population
power practical prefix prevent prevention previous price primary private produce production profil promot proposal pros
provided provider public publish pull pulled push put question random rank rationale raw read record recovery redesign
reference references refresh region relationship removed reorder repeat request required requirements reserved resolv
resolved resource response restart restore retained retains review revert rewrite risk robust role root rows running
safe sample season secondary segment select semantic sensitive separate separation sequence service session set share
shared short-term sign signal simpl simple size skew slow slowest small smaller smallest solution sort sorted source
spent spike split stable stack stage state static status step storage store structured submit subset success sum
summary survey switch table tag target targeted teams template temporary theme together top total trade traffic trust
union unique unit update usage user-facing valid variable verify version visib week winner write conflicts conflict
tracking abort agile scrum agail bug teams between task tasks work works worked help helps people thing communication learning
organised organized tracker important lost enjoy fast learner nothing keep follow usually""".split())

# Misconceptions: (scope = qid, domain or '*', pattern, why it is wrong, sample sentence for the simulator)
MISCONCEPTIONS = [
    ("JS-101", r"const\b.{0,40}\b(immutable|can ?not be (changed|modified)|never change)",
     "const prevents reassignment of the binding; the object it refers to can still change",
     "const makes the object immutable, so you can never change it."),
    ("JS-201", r"\bcop(y|ies)\b.{0,30}\b(variables?|values?)\b",
     "a closure keeps a reference to the outer variables, not a copy",
     "A closure makes a copy of the outer variables when it is created."),
    ("node_express", r"node(\.js)? is multi-?threaded|async(/await)?\b.{0,40}\b(another thread|in parallel|background thread)",
     "async/await does not move CPU work off the main thread; CPU-bound code still blocks the event loop",
     "Node is multi-threaded, so with async/await the heavy work runs in another thread."),
    ("SQ-301", r"(indexes|an index|index) (always|will always) (make|speed|help)|index (on )?every column|"
               r"no (downside|disadvantage|cost)",
     "indexes cost write time and storage and are ignored for low-selectivity filters",
     "Indexes always make queries faster, so add one on every column."),
    ("statistics", r"probability (that )?(the )?null( hypothesis)? is (true|correct)|"
                   r"probability (that )?the (result|effect) is (due to chance|random)|correlation (proves|implies|means) causation",
     "the p-value assumes H0 is true; it is not the probability that H0 is true (and correlation is not causation)",
     "The p-value is the probability that the null hypothesis is true."),
    ("JA-301", r"hashmap (is|are) (thread[- ]safe|synchronized|sorted|ordered)",
     "HashMap is neither thread-safe nor ordered", "HashMap is thread-safe and keeps the keys sorted."),
    ("java_concurrency", r"synchronized (prevents|avoids|stops) deadlocks?|volatile (prevents|fixes|makes .{0,20}atomic)",
     "synchronized blocks are what deadlock; volatile gives visibility, not atomicity",
     "Using synchronized everywhere prevents deadlocks."),
    ("kubernetes", r"secrets? (is|are) (encrypted|secure|safe)( by default)?|encrypted so",
     "a Secret is only base64-encoded unless encryption at rest is enabled",
     "Put them in a Secret, which is encrypted so it is safe."),
    ("system_design", r"exactly[- ]once (is )?(guaranteed|by default|always)|never (get|deliver|receive) duplicates",
     "most brokers give at-least-once delivery; consumers must be idempotent",
     "Kafka guarantees exactly-once by default, so you never get duplicates."),
    ("containers", r"containers? (are|is) (a |just )?(virtual machines?|vms?)\b|each container (has|runs) its own kernel",
     "containers share the host kernel; they are not virtual machines",
     "A container is basically a small virtual machine with its own kernel."),
    ("react", r"use(memo|callback) (prevents|stops) (all )?re-?renders|(wrap|memoi[sz]e) every(thing| component)",
     "useMemo/useCallback only keep references stable; memoising everything adds cost",
     "useMemo stops all re-renders, so wrap every component in it."),
    ("web_fundamentals", r"rest is a protocol|http is stateful",
     "REST is an architectural style over HTTP, and HTTP itself is stateless", "REST is a protocol like HTTP."),
    ("sql_databases", r"having\b.{0,30}\b(runs|filters|is applied) before\b.{0,15}\bwhere",
     "WHERE filters rows before grouping; HAVING filters groups after", "HAVING runs before WHERE."),
]
_MISC = [(s, re.compile(p, re.I), why, sample) for s, p, why, sample in MISCONCEPTIONS]


def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 + len(suf) - 1 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _r(x, n=3):
    return round(float(x), n)


# ---------------------------------------------------------------------------
# 3) Text analysis: features with evidence
# ---------------------------------------------------------------------------
@dataclass
class ScoreItem:
    """What the engine needs to know about the question an answer belongs to."""
    qid: str
    qtype: str                  # conceptual | experience | scenario
    level: float                # level asked (a probe may be fractional)
    text: str
    key_points: tuple
    domain: str = None
    topic: str = None
    stage: int = None
    probe: str = None           # None | simplify | deepen | hint
    skill: str = None


class Vocabulary:
    """Technical terms per domain: Day 46 key-point alternatives, domain skills and the Day 9 skill index."""

    def __init__(self, h, sources):
        self.single, self.phrases = set(), set()
        self.by_domain = {}
        add = []
        for q in h.questions.values():
            doms = [q.domain] if q.domain else list(q.domains)
            for kp in q.key_points:
                for alt in kp.lower().split("|"):
                    add.append((alt.strip(" ()"), doms))
        for d, spec in DOMAINS.items():
            for s in spec["skills"]:
                add.append((s.lower(), [d]))
        for alias in sources.index:
            add.append((alias.lower(), []))
        for term, doms in add:
            if len(term) < 3 or term in STOP or term in GENERIC_TERMS or not re.search(r"[a-z]", term):
                continue
            (self.phrases if " " in term or "/" in term else self.single).add(term)
            for d in doms:
                self.by_domain.setdefault(d, set()).add(term)
        self.tools = {a.lower() for a in sources.index if len(a) >= 3}
        self.stems = {}             # domain -> 6-letter stems of its question and key-point words (topic check)
        for q in h.questions.values():
            words = WORD.findall((q.text + " " + " ".join(q.key_points)).replace("|", " ").lower())
            for d in ([q.domain] if q.domain else list(q.domains)):
                self.stems.setdefault(d, set()).update(w[:6] for w in words
                                                       if len(w) >= 4 and w not in STOP and w not in GENERIC_TERMS)

    def terms_in(self, text, tokens):
        found = {t for t in tokens if t in self.single}
        found |= {p for p in self.phrases if p in text}
        return found


def kp_hit_alt(kp, text):
    """The alternative of a key point that the text contains (Day 46 matching rule), or None."""
    for alt in kp.lower().split("|"):
        alt = alt.strip()
        if not alt:
            continue
        if len(alt) <= 4 and re.fullmatch(r"[a-z0-9]+", alt):
            if re.search(r"\b" + re.escape(alt) + r"\b", text):
                return alt
        elif alt in text:
            return alt
    return None


def _snippet(sentences, needle, n=90):
    for s in sentences:
        if needle in s.lower():
            s = s.strip()
            if len(s) <= n:
                return s
            i = max(0, s.lower().find(needle) - 30)
            return ("..." if i else "") + s[i:i + n].strip() + "..."
    return needle


def analyze(answer, item, vocab):
    """All features the parameter scorers use, each with the words that triggered it."""
    raw = " ".join((answer or "").split())
    text = raw.lower()
    tokens = WORD.findall(text)
    content = [t for t in tokens if t not in STOP]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
    segments = [s.strip() for s in re.split(r"[,;:\n]|(?<=[.!?])\s+", text) if s.strip()]
    seg_words = [len(WORD.findall(s)) for s in segments]
    f = {"words": len(tokens), "content_words": len(content), "sentences": max(1, len(sentences))}
    f["no_answer"] = len(tokens) < 3 or bool(NO_ANSWER.match(text))
    # key points
    need = len(item.key_points)
    if item.probe in ("simplify", "hint"):
        need = min(need, SCORING["probe_keypoints"])
    hits, missing = [], []
    for kp in item.key_points:
        alt = kp_hit_alt(kp, text)
        if alt:
            hits.append({"key_point": d46.kp_label(kp), "evidence": _snippet(sentences, alt)})
        else:
            missing.append(d46.kp_label(kp))
    f["hits"], f["missing"], f["kp_needed"] = hits, missing, max(1, need)
    f["coverage"] = _clip(len(hits) / max(1, need))
    # misconceptions (negation-aware)
    mis = []
    for scope, rx, why, _ in _MISC:
        if scope not in ("*", item.qid, item.domain):
            continue
        for m in rx.finditer(text):
            before = text[max(0, m.start() - 28):m.start()]
            if not NEGATION.search(before):
                mis.append({"said": m.group(0), "why_wrong": why})
                break
    f["misconceptions"] = mis
    # terms: all, and those used inside explanatory segments (4+ words)
    f["terms"] = sorted(vocab.terms_in(text, set(tokens)))
    explained = set()
    for s, n in zip(segments, seg_words):
        if n >= 4:
            explained |= vocab.terms_in(s, set(WORD.findall(s)))
    f["explained_terms"] = sorted(explained)
    # mechanism sentences: a technical term or key point + a causal / mechanism cue
    hit_alts = [kp_hit_alt(kp, text) for kp in item.key_points]
    mech = []
    for s in sentences:
        sl = s.lower()
        if MECH.search(sl) and (any(a and a in sl for a in hit_alts) or vocab.terms_in(sl, set(WORD.findall(sl)))):
            if len(WORD.findall(sl)) >= 8:
                mech.append(s.strip()[:90])
    f["mechanisms"] = mech
    f["edges"] = sorted({m.group(0) for m in EDGE.finditer(text)})
    # reasoning cues
    cues = {}
    for cat, rx in CUES.items():
        found = [m.group(0) for m in rx.finditer(text)]
        if found:
            cues[cat] = found
    f["reasoning_cues"] = cues
    f["reasoning_count"] = sum(len(v) for v in cues.values())
    # applicability
    f["examples"] = sorted({m.group(0).strip() for m in EXAMPLE.finditer(text)})
    nums = [m.group(0).strip() for m in NUMBER.finditer(text) if m.group(1) or len(m.group(0)) >= 3]
    code = [m.group(0) for m in CODE.finditer(raw)]
    tools = sorted({t for t in f["terms"] if t in vocab.tools})
    f["concrete"] = sorted(set(nums[:6] + code[:4] + tools[:4]))
    f["operations"] = sorted({m.group(0) for m in OPS.finditer(text)})
    f["hedges"] = sorted({m.group(0) for m in HEDGE.finditer(text)})
    # shape: list-likeness and novelty against the question
    f["segments"] = len(segments)
    f["mean_segment_words"] = _r(statistics.mean(seg_words), 2) if seg_words else 0.0
    f["max_segment_words"] = max(seg_words) if seg_words else 0
    qwords = {_stem(t) for t in WORD.findall(item.text.lower()) if t not in STOP}
    aset = {_stem(t) for t in content}
    qtopic = {w for w in qwords if w not in GENERIC_TERMS and w != "team"}
    f["novel_words"] = len(aset - qwords)
    f["refers_back"] = bool(re.match(r"(it|this|that|they|these|those)\b", text)
                            or re.search(r"\b(it|this)('s| is| was| makes| depends| tells| means| helps| works)\b|"
                                         r"\bused it\b|\buse it\b", text))
    f["question_overlap"] = _r(len(aset & qwords) / max(1, len(aset)), 2)
    f["question_topic_overlap"] = _r(len(aset & qtopic) / max(1, len(aset)), 2)
    stems = vocab.stems.get(item.domain, set())
    f["topic_words"] = sorted({t for t in content if len(t) >= 4 and t not in GENERIC_TERMS and t[:6] in stems})
    dom_terms = vocab.by_domain.get(item.domain, set())
    f["domain_terms"] = sorted(t for t in f["terms"] if t in dom_terms)
    return f


# ---------------------------------------------------------------------------
# 4) Parameter scorers, depth classifier, quality, normalisation
# ---------------------------------------------------------------------------
def _expect(item):
    L = int(_clip(round(item.level), 1, 5))
    e = dict(LEVEL_EXPECT[L])
    e["words"] = round(e["words"] * TYPE_WORDS.get(item.qtype, 1.0))
    e["level"] = L
    return e


def score_parameters(f, item):
    e = _expect(item)
    out = {}
    pen = min(SCORING["max_misconception_penalty"], SCORING["misconception_penalty"] * len(f["misconceptions"]))
    acc = _clip(f["coverage"] - pen)
    note = f"{len(f['hits'])} of {f['kp_needed']} key points"
    if f["misconceptions"]:
        note += f"; {len(f['misconceptions'])} misconception(s) -{pen:.2f}"
    out["accuracy"] = {"score": acc, "sub": {"coverage": _r(f["coverage"]), "penalty": _r(pen)}, "note": note}

    w = SUB_WEIGHTS["depth"]
    sub = {"mechanisms": _clip(len(f["mechanisms"]) / e["mechanisms"]),
           "terms": _clip(len(f["explained_terms"]) / e["terms"]),
           "length": _clip(f["content_words"] / e["words"]),
           "edges": _clip(len(f["edges"]) + (0.0 if e["edge_required"] else 0.5))}
    out["depth"] = {"score": sum(w[k] * sub[k] for k in w), "sub": {k: _r(v) for k, v in sub.items()},
                    "note": f"{len(f['mechanisms'])}/{e['mechanisms']} mechanism sentences, "
                            f"{len(f['explained_terms'])}/{e['terms']} explained terms, "
                            f"{f['content_words']}/{e['words']} content words, {len(f['edges'])} limit(s)"}

    w = SUB_WEIGHTS["reasoning"]
    cues = f["reasoning_cues"]
    sub = {"causal": _clip(len(cues.get("causal", [])) / 2),
           "breadth": _clip(len(cues) / e["reasoning_types"]),
           "density": _clip(f["reasoning_count"] / f["sentences"])}
    out["reasoning"] = {"score": sum(w[k] * sub[k] for k in w), "sub": {k: _r(v) for k, v in sub.items()},
                        "note": ", ".join(f"{k} x{len(v)}" for k, v in cues.items()) or "no reasoning cues"}

    w = SUB_WEIGHTS["applicability"]
    sub = {"examples": _clip(len(f["examples"])), "concrete": _clip(len(f["concrete"]) / 2),
           "operations": _clip(len(f["operations"]) / 2)}
    out["applicability"] = {"score": sum(w[k] * sub[k] for k in w), "sub": {k: _r(v) for k, v in sub.items()},
                            "note": f"{len(f['examples'])} example cue(s), {len(f['concrete'])} concrete detail(s), "
                                    f"{len(f['operations'])} operational term(s)"}
    for p in out.values():
        p["score"] = _r(p["score"])
        p["points"] = _r(4 * p["score"], 1)
    return out


def depth_class(f, ps):
    """Shallow vs deep detection. Returns (class, reasons)."""
    a, d, r, p = (ps[k]["score"] for k in PARAMS)
    if f["no_answer"]:
        return "no_answer", ["no attempt or under 3 words"]
    if not f["hits"] and len(f["terms"]) <= 1 and f["question_topic_overlap"] <= 0.15 and len(f["topic_words"]) <= 1             and f["words"] >= 6 and not f["refers_back"]:
        return "off_topic", ["no key point, no technical term, almost nothing from the question or its topic"]
    if f["words"] >= 6 and (f["novel_words"] <= 2 or (f["novel_words"] <= 4 and f["question_overlap"] >= 0.7
                                                       and not f["hits"])):
        return "parroting", [f"only {f['novel_words']} new content word(s) beyond the question"]
    if (f["segments"] >= 3 and f["mean_segment_words"] <= 4.0 and f["max_segment_words"] <= 6
            and not f["reasoning_cues"].get("causal") and f["sentences"] <= 2 and (f["hits"] or len(f["terms"]) >= 2)):
        return "buzzword", [f"{f['segments']} fragments of {f['mean_segment_words']} words on average, "
                            f"{len(f['terms'])} terms, no reasoning"]
    if a < 0.35 or (a < 0.5 and d < 0.35) or (d < 0.3 and r < 0.3 and p < 0.3):
        why = []
        if a < 0.5:
            why.append(f"accuracy {a:.2f}" + (" < 0.35" if a < 0.35 else " < 0.5 with little depth"))
        why.append(f"depth {d:.2f}, reasoning {r:.2f}, application {p:.2f}")
        return "shallow", why
    if a >= 0.6 and d >= 0.55 and r >= 0.5:
        return "deep", [f"accuracy {a:.2f}, depth {d:.2f}, reasoning {r:.2f}"]
    return "adequate", [f"accuracy {a:.2f}, depth {d:.2f}, reasoning {r:.2f}, application {p:.2f}"]


def grade_of(q, cls):
    if cls == "no_answer":
        return "no_answer"
    c = SCORING["grade_cuts"]
    return "strong" if q >= c["strong"] else "adequate" if q >= c["adequate"] else "weak"


def demonstrated_level(quality, level):
    """Difficulty normalisation: the ability at which this quality is what the Day 46 response model
    expects at this level (piecewise-linear between the anchors)."""
    a = NORMALIZE["anchors"]
    for (q0, o0), (q1, o1) in zip(a, a[1:]):
        if quality <= q1:
            off = o0 + (o1 - o0) * (quality - q0) / (q1 - q0)
            break
    else:
        off = a[-1][1]
    return _r(_clip(level + off, 0.0, 6.0), 2)


@dataclass
class AnswerScore:
    item: dict
    parameters: dict
    weights: dict
    contributions: dict
    raw_quality: float
    quality: float
    gates: list
    depth_class: str
    depth_reasons: list
    grade: str
    demonstrated_level: float
    misconceptions: list
    explanation: list
    improve: list
    features: dict = field(default_factory=dict)

    def to_dict(self, features=False):
        d = {k: v for k, v in self.__dict__.items() if k != "features"}
        if features:
            d["features"] = self.features
        return d


class TechnicalScorer:
    """The Day 47 engine: answer text + question -> explained score."""

    def __init__(self, h=None, sources=None):
        self.h = h or d46.QuestionHierarchy()
        self.sources = sources or d46.Sources()
        self.vocab = Vocabulary(self.h, self.sources)

    def item_for(self, qid, stage=None, level=None, skill=None, probe=None):
        q = self.h.questions[qid]
        kps, text, dom = q.key_points, q.text, q.domain
        if q.qtype == "scenario":
            st = (stage or 1) - 1
            text, kps = q.stages[st][0], q.stages[st][1]
            dom = q.domains[st % len(q.domains)]
            stage = st
        if q.qtype == "experience":
            skill = skill or "it"
            text = q.text.format(skill=skill)
            dom = self.sources.skill_domain.get(skill)
        return ScoreItem(qid, q.qtype, float(level or q.level), text, tuple(kps), dom, q.topic, stage, probe, skill)

    def score(self, answer, item):
        f = analyze(answer, item, self.vocab)
        ps = score_parameters(f, item)
        rub = RUBRIC[item.qtype]
        w = rub["weights"]
        contrib = {k: _r(w[k] * ps[k]["score"]) for k in PARAMS}
        raw = _r(sum(contrib.values()))
        cls, reasons = depth_class(f, ps)
        q, gates = raw, []
        g0, g1 = SCORING["accuracy_gate"]
        gate = g0 + g1 * ps["accuracy"]["score"]
        if q > gate:
            gates.append(f"accuracy gate: capped at {gate:.2f} (accuracy {ps['accuracy']['score']:.2f})")
            q = gate
        cap = SCORING["caps"].get(cls)
        if cap is not None and q > cap:
            gates.append(f"{cls} cap: {q:.2f} -> {cap:.2f}")
            q = cap
        q = _r(q)
        grade = grade_of(q, cls)
        lvl = demonstrated_level(q, item.level)
        expl, improve = self._explain(f, ps, cls, reasons, q, grade, item, lvl, gates)
        return AnswerScore(item={"qid": item.qid, "type": item.qtype, "level": item.level, "domain": item.domain,
                                 "stage": item.stage, "probe": item.probe, "skill": item.skill},
                           parameters=ps, weights=w, contributions=contrib, raw_quality=raw, quality=q, gates=gates,
                           depth_class=cls, depth_reasons=reasons, grade=grade, demonstrated_level=lvl,
                           misconceptions=f["misconceptions"], explanation=expl, improve=improve,
                           features={k: f[k] for k in ("words", "coverage", "hits", "missing", "explained_terms",
                                                        "mechanisms", "edges", "reasoning_cues", "examples", "concrete",
                                                        "operations", "hedges", "mean_segment_words", "novel_words")})

    def _explain(self, f, ps, cls, reasons, q, grade, item, lvl, gates):
        e = []
        hit = ", ".join(h["key_point"] for h in f["hits"]) or "none"
        a = f"Accuracy {ps['accuracy']['points']}/4: covered {len(f['hits'])} of {f['kp_needed']} key points ({hit})"
        if f["missing"]:
            a += "; missing: " + ", ".join(f["missing"][:4])
        for m in f["misconceptions"]:
            a += f"; misconception '{m['said']}' ({m['why_wrong']})"
        e.append(a + ".")
        dm = f"Depth {ps['depth']['points']}/4: {len(f['mechanisms'])} mechanism sentence(s)"
        if f["mechanisms"]:
            dm += f" (e.g. '{f['mechanisms'][0][:60]}')"
        dm += f", {len(f['explained_terms'])} explained term(s)"
        if f["edges"]:
            dm += ", limits: " + ", ".join(f["edges"][:3])
        e.append(dm + ".")
        cues = f["reasoning_cues"]
        e.append(f"Reasoning {ps['reasoning']['points']}/4: " + (", ".join(
            f"{k} ({', '.join(sorted(set(v))[:3])})" for k, v in cues.items()) or "no connecting words") + ".")
        ap = f"Applicability {ps['applicability']['points']}/4: "
        ap += (f"example ({f['examples'][0]})" if f["examples"] else "no example")
        if f["concrete"]:
            ap += "; concrete: " + ", ".join(f["concrete"][:4])
        e.append(ap + ".")
        e.append(f"Classified {cls}: " + "; ".join(reasons) + ".")
        tail = f"Quality {q:.2f} -> {grade} at L{item.level:g}; demonstrates about L{lvl:.1f}"
        if gates:
            tail += " (" + "; ".join(gates) + ")"
        e.append(tail + ".")
        improve = []
        if f["missing"] and cls != "no_answer":
            improve.append("cover: " + ", ".join(f["missing"][:3]))
        low = min(PARAMS[1:], key=lambda k: ps[k]["score"])
        tips = {"depth": "explain how it works inside and name a limit or edge case",
                "reasoning": "connect the points: why, what it trades off, when it applies",
                "applicability": "give a concrete example from own work with numbers or code"}
        if ps[low]["score"] < 0.6:
            improve.append(tips[low])
        if cls == "buzzword":
            improve.append("explain the terms instead of listing them")
        if f["misconceptions"]:
            improve.append("correct: " + f["misconceptions"][0]["why_wrong"])
        return e, improve


# ---------------------------------------------------------------------------
# 5) Aggregation: overall level, skill-wise breakdown, sections
# ---------------------------------------------------------------------------
def _observations(records):
    """(record, score dict, level, weight, is_probe) for every scored answer in a Day 46 session."""
    obs = []
    for r in records:
        if r["section"] not in SCORED or "score" not in r:
            continue
        w = NORMALIZE["item_weight"][r["type"]]
        obs.append((r, r["score"], r["level"], w, False))
        if "probe" in r and "score" in r["probe"]:
            obs.append((r, r["probe"]["score"], r["probe"]["level"], NORMALIZE["item_weight"]["probe"], True))
    return obs


def soft_grades(quality, cls):
    """Quality -> soft membership of the four grades (a smooth step at each cut point), so an answer
    just under a cut counts partly as the grade above it."""
    if cls == "no_answer":
        return {"no_answer": 1.0}
    c, t = SCORING["grade_cuts"], NORMALIZE["soft_width"]
    s0 = 1 / (1 + math.exp(-(quality - c["adequate"]) / t))
    s1 = 1 / (1 + math.exp(-(quality - c["strong"]) / t))
    return {"strong": s1, "adequate": s0 - s1, "weak": 1 - s0}


_GP = {}
# The engine's own grading error: P(engine grade | true grade). One adjacent-grade slip in ~10% of
# answers per side (gold set: 31/32 exact, all within one grade); keeps the 80% intervals honest.
ENGINE_ERROR = {"no_answer": {"no_answer": 1.0}, "weak": {"weak": 0.9, "adequate": 0.1},
                "adequate": {"weak": 0.12, "adequate": 0.73, "strong": 0.15}, "strong": {"adequate": 0.1, "strong": 0.9}}


def _grade_probs(t, level):
    key = (t, level)
    if key not in _GP:
        _GP[key] = d46.grade_probs(t, level)
    return _GP[key]


GRID = [round(i * NORMALIZE["grid_step"], 4) for i in range(int(6 / NORMALIZE["grid_step"]) + 1)]


def _posterior(points, prior_mean, prior_sd):
    """Grid posterior over ability 0-6. Each answer contributes P(its soft grade | ability, level asked)
    from the Day 46 response model, raised to the item weight. A weak answer at L5 only says 'below
    about L4.5', so it no longer pulls a weak candidate up (censoring handled by the likelihood)."""
    logp = [-(t - prior_mean) ** 2 / (2 * prior_sd ** 2) for t in GRID]
    for level, quality, cls, w in points:
        sg = soft_grades(quality, cls)
        for i, t in enumerate(GRID):
            pr = _grade_probs(t, level)
            obs = sum(m * sum(pr[g0] * ENGINE_ERROR[g0].get(g, 0.0) for g0 in pr) for g, m in sg.items())
            logp[i] += NORMALIZE["temper"] * w * math.log(max(1e-12, obs))
    mx = max(logp)
    p = [math.exp(v - mx) for v in logp]
    z = sum(p)
    p = [v / z for v in p]
    mean = sum(t * v for t, v in zip(GRID, p))
    sd = math.sqrt(sum((t - mean) ** 2 * v for t, v in zip(GRID, p)))
    tail = (1 - NORMALIZE["interval"]) / 2
    acc, lo, hi = 0.0, None, None
    for t, v in zip(GRID, p):
        acc += v
        if lo is None and acc >= tail:
            lo = t
        if hi is None and acc >= 1 - tail:
            hi = t
    return {"level": _r(mean, 2), "sd": _r(sd, 2), "interval80": [_r(lo, 2), _r(hi, 2)]}


def fit_label(delta):
    c = NORMALIZE["fit_cuts"]
    return "Exceeds" if delta >= c["exceeds"] else "Meets" if delta >= c["meets"] else \
        "Developing" if delta >= c["developing"] else "Gap"


def _confidence(n, sd):
    return "high" if n >= 3 and sd <= 0.45 else "medium" if n >= 2 else "low"


def skill_breakdown(records, plan, overall, claimed=()):
    """Per skill domain of the plan: demonstrated level (shrunk to the overall level), fit, profile."""
    obs = _observations(records)
    claimed_dom = {d46.SOURCES_SKILL_DOMAIN.get(s) for s in claimed}
    rows = []
    domains = sorted(set(plan.weights) | {r["domain"] for r, *_ in obs if r["domain"]},
                     key=lambda d: (-plan.weights.get(d, 0), d))
    for d in domains:
        mine = [(r, s, L, w, pr) for r, s, L, w, pr in obs if r["domain"] == d]
        row = {"domain": d, "skill_area": DOMAINS[d]["name"], "skills": DOMAINS[d]["skills"],
               "weight": _r(plan.weights.get(d, 0.0)), "claimed_on_resume": d in claimed_dom,
               "must_cover": d in ROLES[plan.role]["must_cover"], "answers": len(mine)}
        if not mine:
            row.update({"status": "not assessed", "demonstrated_level": None, "fit": "Not assessed",
                        "confidence": "none"})
            rows.append(row)
            continue
        post = _posterior([(L, s["quality"], s["depth_class"], w) for _, s, L, w, _ in mine],
                          overall["level"], NORMALIZE["skill_prior_sd"])
        prof = {k: _r(statistics.mean(s["parameters"][k]["points"] for _, s, *_ in mine), 2) for k in PARAMS}
        classes = {}
        for _, s, *_ in mine:
            classes[s["depth_class"]] = classes.get(s["depth_class"], 0) + 1
        best = max(mine, key=lambda x: (x[1]["quality"], x[2]))
        row.update({"status": "assessed", "levels_asked": sorted({L for _, _, L, _, _ in mine}),
                    "demonstrated_level": post["level"], "interval80": post["interval80"], "sd": post["sd"],
                    "fit": fit_label(post["level"] - plan.bar), "fit_delta": _r(post["level"] - plan.bar, 2),
                    "confidence": _confidence(len(mine), post["sd"]),
                    "skill_score": int(round(_clip(post["level"] * NORMALIZE["score_per_level"], 0, 100))),
                    "raw_quality": _r(statistics.mean(s["quality"] for _, s, *_ in mine)),
                    "parameters": prof, "depth_classes": classes,
                    "best_evidence": f"{best[0]['qid']} L{best[2]:g}: {best[1]['grade']} ({best[1]['depth_class']})"})
        if row["claimed_on_resume"] and row["fit"] in ("Gap", "Developing"):
            row["note"] = "claimed on the resume, not yet demonstrated at the band bar"
        rows.append(row)
    return rows


def overall_score(records, plan):
    obs = _observations(records)
    post = _posterior([(L, s["quality"], s["depth_class"], w) for _, s, L, w, _ in obs],
                      plan.bar, NORMALIZE["prior_sd"])
    raw = statistics.mean(s["quality"] for _, s, *_ in obs) if obs else 0.0
    return post, raw, obs


# ---------------------------------------------------------------------------
# 6) Technical evaluation report: format, builder, schema check, text rendering
# ---------------------------------------------------------------------------
_NUM, _STR, _INT = {"type": "number"}, {"type": "string"}, {"type": "integer"}
_PTS = {"type": "number", "minimum": 0, "maximum": 4}
_LVL = {"type": ["number", "null"], "minimum": 0, "maximum": 6}
REPORT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema", "$id": SCHEMA_ID,
    "title": "Zecpath technical evaluation report", "type": "object",
    "required": ["report_id", "schema", "rubric_version", "candidate", "summary", "parameters", "skills", "sections",
                 "depth_analysis", "answers", "flags", "decision", "audit"],
    "properties": {
        "report_id": _STR, "schema": {"type": "string", "enum": [SCHEMA_ID]}, "rubric_version": _STR,
        "candidate": {"type": "object", "required": ["candidate_id", "role", "band", "band_bar", "plan_id"],
                      "properties": {"candidate_id": _STR, "requisition": {"type": ["string", "null"]}, "role": _STR,
                                     "role_title": _STR, "band": {"type": "string", "enum": list(BANDS)},
                                     "band_bar": _INT, "relevant_years": _NUM, "plan_id": _STR,
                                     "claimed_skills": {"type": "array", "items": _STR}}},
        "summary": {"type": "object",
                    "required": ["technical_score", "demonstrated_level", "interval80", "band_fit", "recommendation",
                                 "confidence", "headline", "strengths", "gaps"],
                    "properties": {"technical_score": {"type": "integer", "minimum": 0, "maximum": 100},
                                   "demonstrated_level": _LVL,
                                   "interval80": {"type": "array", "items": _NUM},
                                   "band_fit": {"type": "string", "enum": ["Exceeds", "Meets", "Developing", "Gap"]},
                                   "recommendation": {"type": "string", "enum": sorted({r[2] for r in RECOMMENDATION_RULES})},
                                   "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                                   "raw_quality": _NUM, "headline": _STR,
                                   "strengths": {"type": "array", "items": _STR},
                                   "gaps": {"type": "array", "items": _STR}}},
        "parameters": {"type": "object", "required": PARAMS,
                       "properties": {k: {"type": "object", "required": ["points"],
                                          "properties": {"points": _PTS, "anchor": _STR}} for k in PARAMS}},
        "skills": {"type": "array", "items": {"type": "object",
                                              "required": ["domain", "skill_area", "answers", "fit", "confidence"],
                                              "properties": {"domain": {"type": "string", "enum": list(DOMAINS)},
                                                             "skill_area": _STR, "answers": _INT,
                                                             "demonstrated_level": _LVL,
                                                             "fit": {"type": "string", "enum": ["Exceeds", "Meets",
                                                                                                "Developing", "Gap",
                                                                                                "Not assessed"]},
                                                             "confidence": {"type": "string", "enum": ["high", "medium",
                                                                                                       "low", "none"]}}}},
        "sections": {"type": "object"},
        "depth_analysis": {"type": "object", "required": ["classes", "shallow_share"],
                           "properties": {"classes": {"type": "object"},
                                          "shallow_share": {"type": "number", "minimum": 0, "maximum": 1}}},
        "answers": {"type": "array", "items": {"type": "object",
                                               "required": ["seq", "qid", "type", "level", "grade", "quality",
                                                            "depth_class", "demonstrated_level", "points",
                                                            "explanation"],
                                               "properties": {"seq": _INT, "qid": _STR, "type": _STR, "level": _NUM,
                                                              "grade": {"type": "string",
                                                                        "enum": ["strong", "adequate", "weak",
                                                                                 "no_answer"]},
                                                              "quality": {"type": "number", "minimum": 0, "maximum": 1},
                                                              "depth_class": {"type": "string",
                                                                              "enum": list(DEPTH_CLASSES)},
                                                              "demonstrated_level": _LVL,
                                                              "points": {"type": "object"},
                                                              "explanation": {"type": "array", "items": _STR}}}},
        "flags": {"type": "array", "items": _STR},
        "decision": {"type": "object", "required": ["ai_recommendation", "rules_fired", "decided_by", "status"],
                     "properties": {"ai_recommendation": _STR, "rules_fired": {"type": "array", "items": _STR},
                                    "decided_by": _STR, "status": _STR,
                                    "reviewer": {"type": ["string", "null"]},
                                    "reviewer_decision": {"type": ["string", "null"]}}},
        "audit": {"type": "object", "required": ["trace_sha", "rubric_sha", "engine_version"]},
    },
}
REPORT_SECTIONS = [
    ("1", "Header", "candidate, requisition, role, band and bar, plan id, rubric and engine versions"),
    ("2", "Executive summary", "technical score 0-100, demonstrated level + 80% interval, band fit, advisory "
                               "recommendation, confidence, headline, 3 strengths, 3 gaps"),
    ("3", "Parameter profile", "accuracy, depth, reasoning, applicability on 0-4 with the anchor met, by question type"),
    ("4", "Skill-wise breakdown", "per skill domain: answers, levels asked, demonstrated level, fit, confidence, "
                                  "parameters, claimed on resume"),
    ("5", "Section results", "experience, conceptual, scenario: answers, mean quality, level reached, scenario outcomes"),
    ("6", "Depth analysis", "answers per depth class, shallow share, misconceptions"),
    ("7", "Answer evidence", "every scored answer: question, level, points, class, grade, explanation, how to improve"),
    ("8", "Flags", "Day 46 flags (below/above band, early stop, integrity), Day 47 flags (shallow pattern, misconceptions)"),
    ("9", "Decision", "advisory recommendation with the rules that fired; a person decides and signs"),
    ("10", "Audit", "trace hash, rubric hash, engine and Day 46 versions, answers scored"),
]


def _rubric_sha():
    blob = json.dumps({"p": PARAMETERS, "a": ANCHORS, "r": RUBRIC, "l": LEVEL_EXPECT, "s": SCORING, "sw": SUB_WEIGHTS,
                       "n": NORMALIZE, "m": MISCONCEPTIONS}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _anchor(param, points):
    return ANCHORS[param][int(_clip(round(points), 0, 4))]


def build_report(res, plan, candidate_id, requisition=None, claimed=()):
    records = res["records"]
    post, raw, obs = overall_score(records, plan)
    level = post["level"]
    delta = level - plan.bar
    fit = fit_label(delta)
    skills = skill_breakdown(records, plan, post, claimed)
    params = {}
    for k in PARAMS:
        pts = [s["parameters"][k]["points"] for _, s, *_ in obs]
        m = _r(statistics.mean(pts), 2) if pts else 0.0
        by_type = {}
        for r, s, *_ in obs:
            by_type.setdefault(r["type"], []).append(s["parameters"][k]["points"])
        params[k] = {"points": m, "anchor": _anchor(k, m),
                     "by_type": {t: _r(statistics.mean(v), 2) for t, v in by_type.items()}}
    classes = {}
    for _, s, *_ in obs:
        classes[s["depth_class"]] = classes.get(s["depth_class"], 0) + 1
    n = len(obs)
    shallow = sum(classes.get(c, 0) for c in SHALLOW_SET)
    share = _r(shallow / n, 3) if n else 0.0
    misc = [{"qid": r["qid"], **m} for r, s, *_ in obs for m in s["misconceptions"]]
    sections = {}
    for sec in SCORED:
        so = [(r, s, L) for r, s, L, w, pr in obs if r["section"] == sec and not pr]
        if not so:
            continue
        sections[sec] = {"answers": len(so), "mean_quality": _r(statistics.mean(s["quality"] for _, s, _ in so)),
                         "levels": [L for _, _, L in so],
                         "grades": {g: sum(s["grade"] == g for _, s, _ in so) for g in d46.GRADES}}
        if sec == "SCENARIO":
            sections[sec]["scenarios"] = res["scenarios"]
        if sec == "CONCEPTUAL":
            sections[sec]["level_path"] = res["level_path"]
    answers = []
    for r, s, L, w, pr in obs:
        answers.append({"seq": r["seq"], "qid": r["qid"], "type": "probe" if pr else r["type"],
                        "section": r["section"], "domain": r["domain"], "level": L, "stage": r.get("stage"),
                        "grade": s["grade"], "quality": s["quality"], "depth_class": s["depth_class"],
                        "demonstrated_level": s["demonstrated_level"],
                        "points": {k: s["parameters"][k]["points"] for k in PARAMS},
                        "explanation": s["explanation"], "improve": s["improve"],
                        "answer_excerpt": (r["probe"] if pr else r).get("answer", "")[:160]})
    flags = list(res["flags"])
    if share >= 0.4:
        flags.append(f"shallow_pattern: {shallow} of {n} answers shallow/buzzword/parroting/off-topic")
    if misc:
        flags.append(f"misconceptions: {len(misc)} ({', '.join(sorted({m['qid'] for m in misc}))})")
    if res["terminal_state"] != "COMPLETED":
        flags.append(f"terminal_state: {res['terminal_state']}")
    # strengths and gaps (plain sentences built from the numbers)
    assessed = [x for x in skills if x["status"] == "assessed"]
    strengths, gaps = [], []
    for x in sorted(assessed, key=lambda x: (x["confidence"] == "low", -x["demonstrated_level"])):
        if x["fit"] in ("Exceeds", "Meets") and len(strengths) < 2:
            strengths.append(f"{x['skill_area']}: L{x['demonstrated_level']:.1f} ({x['fit']}, {x['confidence']} "
                             f"confidence; best {x['best_evidence']})")
    for x in sorted(assessed, key=lambda x: x["demonstrated_level"]):
        if x["fit"] in ("Gap", "Developing") and len(gaps) < 2:
            gaps.append(f"{x['skill_area']}: L{x['demonstrated_level']:.1f} against bar L{plan.bar} ({x['fit']})"
                        + (" - claimed on resume" if x["claimed_on_resume"] else ""))
    top = max(PARAMS, key=lambda k: params[k]["points"])
    low = min(PARAMS, key=lambda k: params[k]["points"])
    strengths.append(f"strongest parameter: {PARAMETERS[top]['name']} {params[top]['points']}/4 - {params[top]['anchor']}")
    gaps.append(f"weakest parameter: {PARAMETERS[low]['name']} {params[low]['points']}/4 - {params[low]['anchor']}")
    for x in skills:
        if x["status"] == "not assessed" and x["weight"] >= 0.1 and len(gaps) < 4:
            gaps.append(f"{x['skill_area']}: not assessed in this interview (weight {x['weight']:.2f})")
    # recommendation
    fired, rec = [], None
    must_gap = [x["skill_area"] for x in skills if x["must_cover"] and x["fit"] == "Gap"]
    if res["terminal_state"] == "ESCALATED" or any(f.startswith("integrity_high") for f in res["flags"]):
        fired.append("R1")
    if res["terminal_state"] != "COMPLETED" or "early_stop_P7" in res["flags"] or \
            sum(1 for *_, pr in obs if not pr) < 5:
        fired.append("R2")
    if fired:
        rec = "Hold for review"
    elif delta >= NORMALIZE["fit_cuts"]["meets"]:
        if must_gap or share >= 0.4:
            fired.append("R4")
            rec = "Advance with reservations"
        else:
            fired.append("R3")
            rec = "Advance"
    elif delta >= -0.75:
        fired.append("R5")
        rec = "Hold for review"
    else:
        fired.append("R6")
        rec = "Do not advance"
    conf = "high" if n >= 8 and post["sd"] <= 0.3 else "medium" if post["sd"] <= 0.45 else "low"
    band = BANDS[plan.band]["name"]
    headline = (f"{band} {plan.role_title}: demonstrated L{level:.1f} against a bar of L{plan.bar} ({fit}); "
                f"{n} answers scored, {classes.get('deep', 0)} deep and {shallow} shallow.")
    report = {
        "report_id": f"TER-{candidate_id}-{plan.plan_id}", "schema": SCHEMA_ID, "rubric_version": RUBRIC_VERSION,
        "candidate": {"candidate_id": candidate_id, "requisition": requisition, "role": plan.role,
                      "role_title": plan.role_title, "band": plan.band, "band_bar": plan.bar,
                      "relevant_years": plan.years, "plan_id": plan.plan_id, "claimed_skills": list(claimed)},
        "summary": {"technical_score": int(round(_clip(level * NORMALIZE["score_per_level"], 0, 100))),
                    "demonstrated_level": level, "interval80": post["interval80"], "band_fit": fit,
                    "fit_delta": _r(delta, 2), "recommendation": rec, "confidence": conf, "raw_quality": _r(raw),
                    "headline": headline, "strengths": strengths, "gaps": gaps},
        "parameters": params, "skills": skills, "sections": sections,
        "depth_analysis": {"classes": classes, "shallow_share": share, "misconceptions": misc},
        "answers": answers, "flags": flags,
        "decision": {"ai_recommendation": rec, "rules_fired": [f"{r}: {dict((a, b) for a, b, _ in RECOMMENDATION_RULES)[r]}"
                                                               for r in fired],
                     "decided_by": "hiring panel (technical interviewer + hiring manager)",
                     "status": "pending human review", "reviewer": None, "reviewer_decision": None,
                     "note": "advisory only: the AI score informs, a person decides; must-cover gaps: "
                             + (", ".join(must_gap) or "none")},
        "audit": {"trace_sha": d46.trace_hash(res), "rubric_sha": _rubric_sha(), "engine_version": VERSION,
                  "day46_version": d46.VERSION, "answers_scored": n, "terminal_state": res["terminal_state"],
                  "minutes": res["minutes"], "as_of": AS_OF.isoformat()},
    }
    return report


def check_schema(obj, schema, path="$"):
    """Minimal JSON Schema check (type, enum, required, properties, items, minimum, maximum)."""
    errs = []
    types = schema.get("type")
    if types:
        tl = types if isinstance(types, list) else [types]
        pyt = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
        ok = False
        for t in tl:
            if t == "number":
                ok |= isinstance(obj, (int, float)) and not isinstance(obj, bool)
            elif t == "integer":
                ok |= isinstance(obj, int) and not isinstance(obj, bool)
            else:
                ok |= isinstance(obj, pyt[t])
        if not ok:
            return [f"{path}: expected {types}, got {type(obj).__name__}"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"{path}: {obj} < {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: {obj} > {schema['maximum']}")
    if isinstance(obj, dict):
        for k in schema.get("required", []):
            if k not in obj:
                errs.append(f"{path}: missing '{k}'")
        for k, sub in schema.get("properties", {}).items():
            if k in obj:
                errs += check_schema(obj[k], sub, f"{path}.{k}")
    if isinstance(obj, list) and "items" in schema:
        for i, x in enumerate(obj):
            errs += check_schema(x, schema["items"], f"{path}[{i}]")
    return errs


def render_text(rep, answers=True):
    c, s = rep["candidate"], rep["summary"]
    W = 96
    out = ["=" * W, f"ZECPATH TECHNICAL EVALUATION REPORT  {rep['report_id']}".ljust(W - 14) + f"rubric {rep['rubric_version']}",
           "=" * W,
           f"Candidate {c['candidate_id']}  |  {c['role_title']}  |  {BANDS[c['band']]['name']} band (bar L{c['band_bar']})"
           f"  |  {c['relevant_years']} relevant yrs  |  req {c['requisition'] or '-'}",
           "-" * W,
           f"TECHNICAL SCORE {s['technical_score']}/100   demonstrated L{s['demonstrated_level']:.1f} "
           f"(80%: L{s['interval80'][0]:.1f}-L{s['interval80'][1]:.1f})   fit {s['band_fit']}   "
           f"confidence {s['confidence']}",
           f"AI RECOMMENDATION: {s['recommendation']}   (advisory - {rep['decision']['decided_by']} decides)",
           s["headline"], "Strengths: " + " | ".join(s["strengths"]), "Gaps:      " + " | ".join(s["gaps"]),
           "-" * W, "PARAMETER PROFILE (0-4)"]
    for k in PARAMS:
        p = rep["parameters"][k]
        bar = "#" * int(round(p["points"] * 5)) + "." * (20 - int(round(p["points"] * 5)))
        out.append(f"  {PARAMETERS[k]['name']:<26} {p['points']:>4.2f} {bar}  {p['anchor']}")
    out += ["-" * W, "SKILL-WISE BREAKDOWN",
            f"  {'skill area':<30}{'wt':>5}{'n':>4}  {'level':>6}  {'80% interval':<14}{'fit':<12}{'conf':<7}A    D    R    P"]
    for x in rep["skills"]:
        if x["status"] != "assessed":
            out.append(f"  {x['skill_area'][:29]:<30}{x['weight']:>5.2f}{0:>4}  {'-':>6}  {'-':<14}{'Not assessed':<12}")
            continue
        iv = f"L{x['interval80'][0]:.1f}-L{x['interval80'][1]:.1f}"
        pr = "".join(f"{x['parameters'][k]:<5.1f}" for k in PARAMS)
        out.append(f"  {x['skill_area'][:29]:<30}{x['weight']:>5.2f}{x['answers']:>4}  L{x['demonstrated_level']:<5.1f}"
                   f"  {iv:<14}{x['fit']:<12}{x['confidence']:<7}{pr}" + ("  *claimed" if x["claimed_on_resume"] else ""))
    da = rep["depth_analysis"]
    out += ["-" * W, "DEPTH ANALYSIS: " + ", ".join(f"{k} {v}" for k, v in sorted(da["classes"].items()))
            + f"  (shallow share {da['shallow_share']:.0%})"]
    for m in da["misconceptions"]:
        out.append(f"  misconception in {m['qid']}: '{m['said']}' - {m['why_wrong']}")
    if answers:
        out += ["-" * W, "ANSWER EVIDENCE",
                f"  {'#':>3} {'question':<12}{'type':<11}{'lvl':>4}  A   D   R   P   {'qual':>5} {'grade':<10}{'class':<10}{'demo':>5}"]
        for a in rep["answers"]:
            p = a["points"]
            out.append(f"  {a['seq']:>3} {a['qid']:<12}{a['type']:<11}{a['level']:>4g}  "
                       + "".join(f"{p[k]:<4.1f}" for k in PARAMS)
                       + f"{a['quality']:>5.2f} {a['grade']:<10}{a['depth_class']:<10}L{a['demonstrated_level']:.1f}")
    out += ["-" * W, "FLAGS: " + ("; ".join(rep["flags"]) or "none"),
            "DECISION: " + rep["decision"]["ai_recommendation"] + " <- " + "; ".join(rep["decision"]["rules_fired"]),
            "Reviewer: ____________________   Decision: Advance / Hold / Do not advance   Date: __________",
            f"Audit: trace {rep['audit']['trace_sha']}  rubric {rep['audit']['rubric_sha']}  engine {rep['audit']['engine_version']}",
            "=" * W]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 7) Day 46 integration: text candidates and a session that keeps the scores
# ---------------------------------------------------------------------------
def item_from_session(item):
    """Day 46 item dict -> ScoreItem (a probe is recognised by its text being the question's probe)."""
    q = item["q"]
    probe = None
    if q.probe and item["text"] == q.probe:
        probe = {"experience": "deepen", "scenario": "hint"}.get(q.qtype, "simplify")
    text = item["text"] if not probe else q.probe
    return ScoreItem(q.qid, q.qtype, float(item["level"]), text, tuple(item["key_points"]), item["domain"], q.topic,
                     item["stage"], probe, item.get("skill"))


class AnswerGenerator:
    """Template text answers for simulation: the latent grade comes from the Day 46 response model for a
    known ability, then text is assembled with that much content. Styles imitate shallow patterns."""
    CLAIM = ["The key idea is {a}.", "It comes down to {a}.", "You also have to think about {a}.",
             "Another important point is {a}.", "{A} matters here as well."]
    MECHS = ["This works because of {a}, which means the behaviour follows from how it is implemented internally.",
             "Internally it relies on {a}, so the result stays predictable under load.",
             "The reason is {a}: under the hood the system keeps track of that state, so later steps can use it."]
    EDGES = ["One caveat is that it does not help when {a} is missing, so watch out for that edge case.",
             "The downside is extra cost and complexity, so it is not always the right choice."]
    TRADE = ["Compared with the alternative it is simpler, but it costs more resources, so it depends on the load.",
             "If the traffic is low I would keep the simple option, whereas at scale the trade-off changes."]
    EXAMPLES = ["For example, in my last project we used {s} for the order service and p95 latency dropped from {n1} ms "
                "to {n2} ms.",
                "For instance, at work we added {a} after an incident, and we now monitor it on a dashboard with an alert.",
                "In production we had about {u} users, so we tested it on staging first and rolled it out gradually."]
    LIGHT_EX = ["For example, you could use it in a small {s} project.", "I have used this in {s} at work."]
    VAGUE = ["It is something that is used a lot in projects.", "It makes the code better and easier to work with.",
             "I have used it before but I do not remember all the details.", "It depends on the situation really.",
             "It is an important concept that every developer should know."]
    OFF = ["In my team we follow agile with two-week sprints and daily stand-ups.",
           "Communication with the team is the most important thing for me.",
           "I usually keep my tasks organised in a tracker so nothing gets lost.",
           "I enjoy learning new things and I am a fast learner."]
    NONE = ["I don't know.", "Sorry, no idea.", "Not sure.", "Pass."]

    def __init__(self, seed):
        self.r = d46._rng(f"text|{seed}")

    def _alt(self, kp):
        alts = [a.strip() for a in kp.split("|") if a.strip()]
        rest = [a for a in alts[1:] if len(a) >= 5 and a not in GENERIC_TERMS]
        return alts[0] if not rest or self.r.random() < 0.7 else self.r.choice(rest)

    def _fill(self, tpl, kp=None, skill="it"):
        a = self._alt(kp) if kp else "it"
        return tpl.format(a=a, A=a[:1].upper() + a[1:], s=skill, n1=self.r.choice([600, 900, 1200, 4000]),
                          n2=self.r.choice([120, 180, 250, 300]), u=self.r.choice(["20,000", "200,000", "2 million"]))

    def answer(self, item, theta, styles=None):
        r = self.r
        L = max(1, min(5, round(item.level)))
        probs = d46.grade_probs(theta, item.level)
        x, acc, grade = r.random(), 0.0, "weak"
        for g in d46.GRADES:
            acc += probs[g]
            if x < acc:
                grade = g
                break
        if grade == "no_answer":
            return r.choice(self.NONE), grade, "no_answer"
        style = "normal"
        for name, p in (styles or {}).items():
            if r.random() < p:
                style = name
                break
        kps = list(item.key_points)
        r.shuffle(kps)
        skill = (DOMAINS.get(item.domain) or {"skills": ["the stack"]})["skills"][0]
        if style == "off_topic":
            # only sentences that really miss the question (an EXP item on teamwork makes 'team' on-topic)
            off = [s for s in self.OFF if not any(kp_hit_alt(k, s.lower()) for k in kps)]
            if len(off) >= 2:
                return " ".join(r.sample(off, min(3, len(off)))), grade, style
            style = "normal"
        if style == "parroting":
            q = item.text.rstrip("?. ")
            return f"{q}. So basically {q.lower()} is what it is, and that is how {q.lower()}.", grade, style
        need = len(kps) if not item.probe else min(len(kps), SCORING["probe_keypoints"])
        if grade == "strong":
            known = kps[:need - (1 if need > 2 and r.random() < 0.3 else 0)]
        elif grade == "adequate":
            known = kps[:max(1, round(need * r.uniform(0.5, 0.8)))]
        else:
            known = kps[:1] if r.random() < 0.5 else []
        if style == "buzzword" and not known:
            style = "normal"                 # nothing to list: it becomes an ordinary weak answer
        if style == "buzzword":
            words = [self._alt(k) for k in known] + [self._alt(k) for k in kps[len(known):len(known) + 2]]
            return ", ".join(w[:1].upper() + w[1:] for w in words) + ".", grade, style
        out = []
        if grade == "weak":
            out += r.sample(self.VAGUE, 2)
            if known:
                out.insert(1, self._fill(r.choice(self.CLAIM), known[0]))
            misc = [m for m in MISCONCEPTIONS if m[0] in (item.qid, item.domain)]
            if misc and r.random() < 0.35:
                out.append(misc[0][3])
            return " ".join(out), grade, style
        seq = item.qtype == "scenario"
        n_mech = LEVEL_EXPECT[L]["mechanisms"] if grade == "strong" else 1   # adequate: one 'why', like the gold set
        for i, kp in enumerate(known):
            if i < n_mech:
                s = self._fill(r.choice(self.MECHS), kp)
            else:
                s = self._fill(r.choice(self.CLAIM), kp)
            if seq and i == 0:
                s = "First, " + s[:1].lower() + s[1:]
            elif seq and i == len(known) - 1 and i:
                s = "Finally, " + s[:1].lower() + s[1:]
            out.append(s)
        if grade == "strong":
            if L >= 3 or r.random() < 0.5:
                out.append(self._fill(r.choice(self.EDGES), known[-1]))
            if L >= 3:
                out.append(r.choice(self.TRADE))
            out.append(self._fill(r.choice(self.EXAMPLES), known[0], skill))
            if item.qtype == "experience":
                out.append(self._fill(self.EXAMPLES[0], known[0], skill))
        elif r.random() < 0.6:
            out.append(self._fill(r.choice(self.LIGHT_EX), None, skill))
        return " ".join(out), grade, style


class TextSimCandidate(d46.SimCandidate):
    """A Day 46 simulated candidate that answers in text; Day 47 scores the text and returns the grade."""

    def __init__(self, cid, theta, scorer, styles=None, **kw):
        super().__init__(cid, theta, **kw)
        self.scorer, self.styles = scorer, dict(styles or {})
        self.gen = AnswerGenerator(kw.get("seed", cid))
        self.log = []

    def answer(self, item, level, domain):
        q = item["q"]
        if q.qtype in ("intro", "wrap"):
            return d46.AnswerSignal("adequate", source="day47_not_scored")
        si = item_from_session(item)
        th = self.theta + self.offsets.get(domain, 0.0)
        text, latent, style = self.gen.answer(si, th, self.styles)
        sc = self.scorer.score(text, si)
        sig = d46.AnswerSignal(sc.grade, sc.parameters["accuracy"]["sub"]["coverage"], (), len(text.split()), "day47")
        sig.score, sig.text = sc.to_dict(), text
        sig.truth = {"theta": _r(th, 3), "latent_grade": latent, "style": style}
        self.log.append(sig.truth | {"class": sc.depth_class, "grade": sc.grade,
                                     "day46_grade": d46.keypoint_signal(text, si.key_points).grade})
        return sig


class ConsoleScoredCandidate(d46.ConsoleCandidate):
    def __init__(self, scorer):
        super().__init__()
        self.scorer = scorer

    def answer(self, item, level, domain):
        q = item["q"]
        if q.qtype in ("intro", "wrap"):
            return d46.AnswerSignal("adequate", source="day47_not_scored")
        sc = self.scorer.score(self.text, item_from_session(item))
        for line in sc.explanation:
            print("    " + line)
        sig = d46.AnswerSignal(sc.grade, None, (), len(self.text.split()), "day47")
        sig.score, sig.text = sc.to_dict(), self.text
        return sig


class ScoredSession(d46.TechnicalInterviewSession):
    """Day 46 session that keeps the Day 47 score (and answer text) on every evidence record."""

    def _record(self, rec, item, sig, probe_sig):
        if getattr(sig, "score", None):
            rec["score"], rec["answer"] = sig.score, sig.text
            if getattr(sig, "truth", None):
                rec["truth"] = sig.truth
        if probe_sig is not None and getattr(probe_sig, "score", None) and "probe" in rec:
            rec["probe"]["score"], rec["probe"]["answer"] = probe_sig.score, probe_sig.text
        super()._record(rec, item, sig, probe_sig)


def run_interview(scorer, plan, cid, theta, seed, styles=None, offsets=None, script=None, **kw):
    cand = TextSimCandidate(cid, theta, scorer, styles=styles, offsets=offsets, seed=seed, script=script, **kw)
    res = ScoredSession(plan, scorer.h, cand, seed=seed).run()
    return res, cand


# ---------------------------------------------------------------------------
# 8) Gold set: answers written and labelled by a person (grade, depth class)
# ---------------------------------------------------------------------------
# (gid, qid, stage, skill, answer, expected grade, expected class)
GOLD = [
    ("G01", "JS-201", None, None,
     "A closure is an inner function that keeps access to the variables of its enclosing scope even after the outer "
     "function has returned. That works because a function captures a reference to the lexical scope it was created "
     "in, not a copy, so if the variable changes later the closure sees the new value. A common use case is private "
     "state: a makeCounter() factory returns increment and get functions that share a count variable nobody else can "
     "touch. In React I hit a stale closure over old state in a setInterval callback, so you have to be careful with "
     "dependencies.", "strong", "deep"),
    ("G02", "JS-201", None, None,
     "A closure is when a function returns a function and the inner one still has access to the outer variables. "
     "You can use it for a counter or to keep something private.", "adequate", "adequate"),
    ("G03", "JS-201", None, None, "It is a function inside another function.", "weak", "shallow"),
    ("G04", "JS-201", None, None,
     "Closure: inner function, lexical scope, retains, private, memoization, factory, callback.", "weak", "buzzword"),
    ("G05", "JS-201", None, None,
     "A closure makes a copy of the variables of the outer function when it is created, so later changes are not "
     "seen. It is an inner function used for callbacks.", "weak", "shallow"),
    ("G06", "JS-201", None, None, "I don't know.", "no_answer", "no_answer"),
    ("G07", "SQ-301", None, None,
     "An index, usually a B-tree, keeps the column values sorted with pointers to the rows, so the database can seek "
     "to the matching keys in O(log n) instead of doing a full table scan. That is why a lookup on customer_id in our "
     "40 million row orders table went from 3 seconds to 15 ms. But indexes cost something: every insert or update "
     "must also maintain the index, so write-heavy tables get slower and use more storage. An index is also useless "
     "when selectivity is low, for example a boolean status column, where the planner prefers a scan anyway. "
     "I check with EXPLAIN whether the index is actually used.", "strong", "deep"),
    ("G08", "SQ-301", None, None,
     "Indexes work like the index of a book, so the database does not need to scan the whole table to find rows. "
     "They can hurt because inserts and updates become slower, since the index must be updated too.",
     "adequate", "adequate"),
    ("G09", "SQ-301", None, None, "Indexes make queries faster. Too many indexes are bad.", "weak", "shallow"),
    ("G10", "SQ-301", None, None,
     "Indexes always make queries faster, so you should add an index on every column of every table. There is no "
     "downside to it.", "weak", "shallow"),
    ("G11", "SQ-301", None, None, "B-tree, seek, full scan, selectivity, writes, unused indexes.", "weak", "buzzword"),
    ("G12", "JC-301", None, None,
     "A deadlock happens when two or more threads each hold a lock and wait for a lock held by the other, a circular "
     "wait, so none of them can ever proceed. The classic case is thread A locking account1 then account2 while "
     "thread B locks account2 then account1. The most reliable prevention is a consistent lock order, for example "
     "always lock the account with the lower id first, which removes the cycle. Where that is hard I use tryLock "
     "with a timeout from ReentrantLock, so a thread backs off and retries instead of waiting forever. In production "
     "I diagnose it with a thread dump from jstack, which reports the deadlocked threads and the locks they hold.",
     "strong", "deep"),
    ("G13", "JC-301", None, None,
     "It is when threads wait for each other forever. You can avoid it by always taking the locks in the same order.",
     "adequate", "adequate"),
    ("G14", "JC-301", None, None,
     "In my team we use Jira for tracking tasks and we have daily standups, which helps us coordinate work and "
     "avoid conflicts between people.", "weak", "off_topic"),
    ("G15", "JC-301", None, None,
     "A deadlock is a deadlock, when there is a deadlock you prevent the deadlock by preventing it.",
     "weak", "parroting"),
    ("G16", "KU-201", None, None,
     "Non-secret settings go in a ConfigMap and credentials go in a Secret, and the Pod consumes either as "
     "environment variables or as files mounted through a volume. Mounted files are better for certificates because "
     "they update when the ConfigMap changes, whereas env vars are only read at start, so you need a rollout. Note "
     "that a Secret is only base64-encoded by default, so I enable encryption at rest and RBAC, or use an external "
     "secret store like Vault with the External Secrets operator. Nothing is baked into the image, so the same image "
     "runs in staging and production.", "strong", "deep"),
    ("G17", "KU-201", None, None,
     "You create a ConfigMap for the config and a Secret for passwords, and reference them in the deployment as "
     "environment variables.", "adequate", "adequate"),
    ("G18", "KU-201", None, None, "Put them in a Secret, which is encrypted so it is safe. Then use env variables.",
     "weak", "shallow"),
    ("G19", "KU-201", None, None, "Sorry, no idea.", "no_answer", "no_answer"),
    ("G20", "ST-201", None, None,
     "The p-value is the probability of seeing data at least this extreme if the null hypothesis were true. It does "
     "not mean the probability that the null hypothesis is true, and it says nothing about how big the effect is. "
     "We compare it with an alpha threshold chosen in advance, usually 0.05. For example, in an A/B test on checkout "
     "with 200,000 users a 0.1% lift came out with p = 0.01, so it was significant, but the effect size was too "
     "small to matter, so we did not ship it.", "strong", "deep"),
    ("G21", "ST-201", None, None,
     "The p-value is the probability that the null hypothesis is true. If it is below 0.05 the result is real.",
     "weak", "shallow"),
    ("G22", "ST-201", None, None, "It tells you if the result is significant or not.", "weak", "shallow"),
    ("G23", "SD-401", None, None,
     "I put a queue between services when the producer should not wait for the consumer, for example order "
     "placement publishing to fulfilment: it decouples deployments and absorbs spikes, so a burst of 5,000 orders "
     "per second is buffered instead of overloading fulfilment. The trade-off is eventual consistency and more "
     "moving parts to monitor. Kafka or SQS give at-least-once delivery, so duplicates will happen and consumers "
     "must be idempotent, for example by storing the processed message id and skipping repeats. Ordering is only "
     "guaranteed per partition, so I key by order id. Messages that keep failing go to a dead-letter queue after a "
     "few retries with backoff, and we alert on its depth.", "strong", "deep"),
    ("G24", "SD-401", None, None,
     "When one service is slow you can put a queue in between so requests are buffered and processed async. "
     "You get at least once delivery, so you should handle duplicates.", "adequate", "adequate"),
    ("G25", "SD-401", None, None,
     "Kafka, RabbitMQ, decouple, async, at-least-once, exactly once, idempotent, dead-letter, retry.",
     "weak", "buzzword"),
    ("G26", "NO-301", None, None,
     "Anything CPU-bound or synchronous runs on the single main thread, so while it runs the event loop cannot pick "
     "up other callbacks and every request waits; a 200 ms synchronous image resize blocks all requests for 200 ms. "
     "JSON.parse on huge payloads or fs.readFileSync do the same. For image resizing I would move the work off the "
     "loop: worker_threads with a small pool for in-process work, or better, put a job on a queue and let a "
     "separate worker service resize with sharp, because then it scales independently and a crash does not take "
     "the API down.", "strong", "deep"),
    ("G27", "NO-301", None, None,
     "Node is multi-threaded so it is fine, just use async/await and the resize will not block anything.",
     "weak", "shallow"),
    ("G28", "NO-301", None, None,
     "Heavy synchronous work blocks the event loop, so other requests have to wait. I would use worker threads for "
     "the resizing.", "adequate", "adequate"),
    ("G29", "EXP-M2", None, "Node.js",
     "Last year our Node.js checkout API started timing out for about 8% of customers every evening. The dashboards "
     "showed event-loop lag spikes up to 2 seconds while one core sat at 100%, and the traces pointed to the PDF "
     "invoice generation. My first theory was the database, but the slow-query log was clean, which ruled it out. "
     "The root cause was a synchronous PDF library on the request path. I moved invoice generation to a BullMQ "
     "worker, so the API only enqueues a job, and p95 latency went from 4.1 s back to 220 ms. To prevent a repeat "
     "we added an alert on event-loop lag and a load test in CI.", "strong", "deep"),
    ("G30", "EXP-M2", None, "Node.js",
     "We had an issue in production with Node.js and I fixed it. It was a bug and after that it worked fine.",
     "weak", "shallow"),
    ("G31", "SC-MERN-3", 2, None,
     "First I would run the query with explain() to confirm it is a COLLSCAN and see how many documents it "
     "examines. Then add a compound index that matches the filter and sort, for example {category: 1, createdAt: -1}, "
     "and check that explain() now shows IXSCAN with examined close to returned. I would also paginate with a limit "
     "and project only the fields the list needs, because sending 5,000 full documents is slow even with an index. "
     "Finally I measure before and after on staging with the same data volume and compare p95.", "strong", "deep"),
    ("G32", "SC-MERN-3", 2, None, "Add an index and it will be faster.", "weak", "shallow"),
]
GRADE_ORDER = {"no_answer": 0, "weak": 1, "adequate": 2, "strong": 3}


def evaluate_gold(scorer):
    rows = []
    for gid, qid, stage, skill, text, eg, ec in GOLD:
        item = scorer.item_for(qid, stage=stage, skill=skill)
        sc = scorer.score(text, item)
        rows.append({"id": gid, "qid": qid, "level": item.level, "expected_grade": eg, "grade": sc.grade,
                     "day46_grade": d46.keypoint_signal(text, item.key_points).grade,
                     "expected_class": ec, "class": sc.depth_class, "quality": sc.quality,
                     "demonstrated_level": sc.demonstrated_level,
                     "points": {k: sc.parameters[k]["points"] for k in PARAMS},
                     "misconceptions": len(sc.misconceptions), "words": len(text.split())})
    n = len(rows)
    shallow_truth = [r for r in rows if r["expected_class"] in SHALLOW_SET]
    shallow_pred = [r for r in rows if r["class"] in SHALLOW_SET]
    tp = sum(1 for r in shallow_pred if r["expected_class"] in SHALLOW_SET)
    conf = {}
    for r in rows:
        conf.setdefault(r["expected_grade"], {}).setdefault(r["grade"], 0)
        conf[r["expected_grade"]][r["grade"]] += 1
    xs = [GRADE_ORDER[r["expected_grade"]] for r in rows]
    ys = [r["quality"] for r in rows]
    return {"answers": n, "rows": rows,
            "grade_exact_pct": _pct(sum(r["grade"] == r["expected_grade"] for r in rows), n),
            "grade_within_one_pct": _pct(sum(abs(GRADE_ORDER[r["grade"]] - GRADE_ORDER[r["expected_grade"]]) <= 1
                                             for r in rows), n),
            "class_exact_pct": _pct(sum(r["class"] == r["expected_class"] for r in rows), n),
            "baseline_day46_keypoint_exact_pct": _pct(sum(r["day46_grade"] == r["expected_grade"] for r in rows), n),
            "baseline_day46_shallow_passing": sum(r["day46_grade"] in ("adequate", "strong") for r in rows
                                                 if r["expected_class"] in SHALLOW_SET),
            "shallow_detection": {"precision_pct": _pct(tp, len(shallow_pred)), "recall_pct": _pct(tp, len(shallow_truth)),
                                  "flagged": len(shallow_pred), "truly_shallow": len(shallow_truth)},
            "deep_detection": {"precision_pct": _pct(sum(r["expected_class"] == "deep" for r in rows if r["class"] == "deep"),
                                                     sum(r["class"] == "deep" for r in rows)),
                               "recall_pct": _pct(sum(r["class"] == "deep" for r in rows if r["expected_class"] == "deep"),
                                                  sum(r["expected_class"] == "deep" for r in rows))},
            "spearman_quality_vs_label": _r(spearman(xs, ys), 3), "confusion": conf}


# ---------------------------------------------------------------------------
# 9) Validation on simulated interviews with text answers
# ---------------------------------------------------------------------------
def _pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    rk = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rk[order[k]] = (i + j) / 2.0
        i = j + 1
    return rk


def pearson(xs, ys):
    if len(xs) < 3:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) if sx and sy else 0.0


def spearman(xs, ys):
    return pearson(_ranks(xs), _ranks(ys))


STYLE_MIX = {"buzzword": 0.07, "parroting": 0.03, "off_topic": 0.03}
VAL = {"per_cell": 16, "theta_sd": 1.0, "domain_sd": 0.35}


def simulate(scorer, per_cell=None, styles=STYLE_MIX):
    per_cell = per_cell or VAL["per_cell"]
    rows = []
    for rid in ROLES:
        for bid, band in BANDS.items():
            lo, hi = band["years"]
            for i in range(per_cell):
                seed = f"d47|{rid}|{bid}|{i}"
                r = d46._rng(seed)
                years = round(r.uniform(lo, (hi or 12.0) - 0.05), 2)
                theta = max(0.2, min(5.8, band["bar"] + r.gauss(0, VAL["theta_sd"])))
                offsets = {d: r.gauss(0, VAL["domain_sd"]) for d in DOMAINS}
                plan = d46.plan_interview(rid, years, scorer.sources, plan_id=seed)
                res, cand = run_interview(scorer, plan, seed, theta, seed, styles=styles, offsets=offsets,
                                          p_clarify=0.0, p_silence=0.0)
                rep = build_report(res, plan, seed)
                rows.append({"seed": seed, "role": rid, "band": bid, "theta": theta, "offsets": offsets, "res": res,
                             "report": rep, "log": cand.log})
    return rows


def summarize_sim(rows):
    done = [x for x in rows if x["res"]["terminal_state"] == "COMPLETED"]
    th = [x["theta"] for x in done]
    est = [x["report"]["summary"]["demonstrated_level"] for x in done]
    raw = [x["report"]["summary"]["raw_quality"] for x in done]
    d46_est = [x["res"]["estimate"]["theta"] for x in done]
    inside = sum(x["report"]["summary"]["interval80"][0] <= x["theta"] <= x["report"]["summary"]["interval80"][1]
                 for x in done)
    by_band = {}
    for b in BANDS:
        d = [x for x in done if x["band"] == b]
        by_band[b] = {"n": len(d),
                      "mae_normalized": _r(statistics.mean(abs(x["report"]["summary"]["demonstrated_level"] - x["theta"])
                                                           for x in d), 3),
                      "mean_raw_quality": _r(statistics.mean(x["report"]["summary"]["raw_quality"] for x in d)),
                      "mean_theta": _r(statistics.mean(x["theta"] for x in d), 2)}
    # skill-wise recovery: skills with >= 2 answers, truth = theta + domain offset
    sk_t, sk_e, sk_o = [], [], []
    for x in done:
        for s in x["report"]["skills"]:
            if s["status"] == "assessed" and s["answers"] >= 2:
                sk_t.append(x["theta"] + x["offsets"][s["domain"]])
                sk_e.append(s["demonstrated_level"])
                sk_o.append(x["report"]["summary"]["demonstrated_level"])
    # engine grade vs the latent grade the text was generated from (normal style only)
    log = [e for x in rows for e in x["log"]]
    normal = [e for e in log if e["style"] == "normal"]
    agree = sum(e["grade"] == e["latent_grade"] for e in normal)
    within = sum(abs(GRADE_ORDER[e["grade"]] - GRADE_ORDER[e["latent_grade"]]) <= 1 for e in normal)
    conf = {}
    for e in normal:
        conf.setdefault(e["latent_grade"], {}).setdefault(e["grade"], 0)
        conf[e["latent_grade"]][e["grade"]] += 1
    det = {}
    for st in ("buzzword", "parroting", "off_topic"):
        truth = [e for e in log if e["style"] == st]
        pred = [e for e in log if e["class"] == st]
        det[st] = {"generated": len(truth), "recall_pct": _pct(sum(e["class"] == st for e in truth), len(truth)),
                   "precision_pct": _pct(sum(e["style"] == st for e in pred), len(pred))}
    shallow_pass = [e for e in log if e["style"] != "normal" and e["style"] != "no_answer"]
    d46_agree = sum(e["day46_grade"] == e["latent_grade"] for e in normal)
    return {"sessions": len(rows), "completed": len(done),
            "spearman_normalized": _r(spearman(th, est), 3), "spearman_raw_quality": _r(spearman(th, raw), 3),
            "spearman_day46_estimator_on_day47_grades": _r(spearman(th, d46_est), 3),
            "mae_normalized": _r(statistics.mean(abs(a - b) for a, b in zip(est, th)), 3),
            "interval80_coverage_pct": _pct(inside, len(done)), "by_band": by_band,
            "skill_recovery": {"skills": len(sk_t), "spearman": _r(spearman(sk_t, sk_e), 3),
                               "mae_skill": _r(statistics.mean(abs(a - b) for a, b in zip(sk_e, sk_t)), 3),
                               "mae_overall_as_skill": _r(statistics.mean(abs(a - b) for a, b in zip(sk_o, sk_t)), 3)},
            "answers": len(log), "grade_vs_latent": {"normal_answers": len(normal), "exact_pct": _pct(agree, len(normal)),
                                                      "within_one_pct": _pct(within, len(normal)), "confusion": conf},
            "style_detection": det,
            "styled_answers_passing_pct": _pct(sum(e["grade"] in ("adequate", "strong") for e in shallow_pass),
                                               len(shallow_pass)),
            "styled_passing_by_style_pct": {st: _pct(sum(e["grade"] in ("adequate", "strong") for e in log
                                                         if e["style"] == st), sum(e["style"] == st for e in log))
                                            for st in ("buzzword", "parroting", "off_topic")},
            "baseline_day46_keypoint": {
                "grade_vs_latent_exact_pct": _pct(d46_agree, len(normal)),
                "styled_answers_passing_pct": _pct(sum(e["day46_grade"] in ("adequate", "strong") for e in shallow_pass),
                                                   len(shallow_pass)),
                "by_style_passing_pct": {st: _pct(sum(e["day46_grade"] in ("adequate", "strong") for e in log
                                                      if e["style"] == st), sum(e["style"] == st for e in log))
                                         for st in ("buzzword", "parroting", "off_topic")}},
            "scatter": [[_r(x["theta"], 2), x["report"]["summary"]["demonstrated_level"],
                         x["report"]["summary"]["raw_quality"], x["band"]] for x in done]}


FAIRNESS_THETAS = (2.0, 3.0, 4.0)
FAIRNESS_YEARS = {"junior": 1.5, "mid": 4.0, "senior": 7.0}


def fairness_check(scorer, n=12):
    """Same ability, different bands (so different question levels): raw quality moves with the level
    asked, the normalised level should not."""
    out = {}
    for th in FAIRNESS_THETAS:
        row = {}
        for b, yrs in FAIRNESS_YEARS.items():
            raws, lv, asked = [], [], []
            for i in range(n):
                seed = f"fair|{th}|{i}"
                plan = d46.plan_interview("java_backend", yrs, scorer.sources, plan_id=f"{seed}|{b}")
                res, _ = run_interview(scorer, plan, seed, th, seed, styles={}, p_clarify=0.0, p_silence=0.0)
                rep = build_report(res, plan, seed)
                raws.append(rep["summary"]["raw_quality"])
                asked += [a["level"] for a in rep["answers"] if a["type"] != "probe"]
                lv.append(rep["summary"]["demonstrated_level"])
            row[b] = {"raw_quality": _r(statistics.mean(raws)), "demonstrated_level": _r(statistics.mean(lv), 2),
                      "mean_level_asked": _r(statistics.mean(asked), 2)}
        spread_raw = max(v["raw_quality"] for v in row.values()) - min(v["raw_quality"] for v in row.values())
        spread_lvl = max(v["demonstrated_level"] for v in row.values()) - min(v["demonstrated_level"] for v in row.values())
        out[str(th)] = {"by_band": row, "raw_spread": _r(spread_raw), "level_spread": _r(spread_lvl, 2)}
    return out


def validate(scorer, per_cell=None):
    rows = simulate(scorer, per_cell)
    s = summarize_sim(rows)
    gold = evaluate_gold(scorer)
    fair = fairness_check(scorer)
    again = simulate(scorer, 1)
    first = {x["seed"]: d46.trace_hash(x["res"]) for x in rows if x["seed"].endswith("|0")}
    deterministic = all(first[x["seed"]] == d46.trace_hash(x["res"]) for x in again)
    schema_errs = sum(len(check_schema(x["report"], REPORT_SCHEMA)) for x in rows)
    checks = [
        ("V1", "gold set: grade agrees with the human label for >= 85% and within one grade for 100%",
         gold["grade_exact_pct"] >= 85 and gold["grade_within_one_pct"] == 100),
        ("V2", "gold set: shallow-answer detection precision and recall >= 85%",
         gold["shallow_detection"]["precision_pct"] >= 85 and gold["shallow_detection"]["recall_pct"] >= 85),
        ("V3", "normalised level tracks true ability better than raw quality (Spearman)",
         s["spearman_normalized"] > s["spearman_raw_quality"] + 0.1),
        ("V4", "normalised level: Spearman >= 0.85 with true ability", s["spearman_normalized"] >= 0.85),
        ("V5", "80% interval contains the true ability in 70-92% of interviews",
         70 <= s["interval80_coverage_pct"] <= 92),
        ("V6", "same ability, junior/mid/senior plans: demonstrated level spread <= 0.5 while raw quality spreads >= 0.2",
         all(v["level_spread"] <= 0.5 and v["raw_spread"] >= 0.2 for v in fair.values())),
        ("V7", "buzzword / parroting / off-topic answers detected with recall >= 90%",
         all(v["recall_pct"] >= 90 for v in s["style_detection"].values())),
        ("V8", "styled shallow answers graded adequate or better <= 5%", s["styled_answers_passing_pct"] <= 5),
        ("V9", "skill-wise level beats the overall level as a per-skill estimate (MAE)",
         s["skill_recovery"]["mae_skill"] < s["skill_recovery"]["mae_overall_as_skill"]),
        ("V10", "every report validates against the report schema", schema_errs == 0),
        ("V11", "same seed -> identical session trace (determinism)", deterministic),
    ]
    return {"population": {"roles": len(ROLES), "bands": len(BANDS), "per_cell": per_cell or VAL["per_cell"],
                           "theta": "band bar + N(0, 1.0) clipped to 0.2-5.8; per-domain offset N(0, 0.35)",
                           "answers": "text generated from the Day 46 response model; styles " + json.dumps(STYLE_MIX)},
            "summary": s, "gold": gold, "fairness": fair, "schema_errors": schema_errs,
            "checks": [{"id": i, "check": c, "passed": bool(ok)} for i, c, ok in checks],
            "passed": all(ok for _, _, ok in checks)}


# ---------------------------------------------------------------------------
# 10) Demo: the Day 46 demo candidates, interviewed with text answers and scored
# ---------------------------------------------------------------------------
DEMO_STYLES = {"T01": {}, "T02": {"buzzword": 0.35}, "T03": {}, "T04": {"parroting": 0.05}, "T05": {"off_topic": 0.1}}


def demo_reports(scorer):
    reqs = {r[0]: r for r in d46.DEMO_REQUISITIONS}
    out = []
    for c in d46.DEMO_CANDIDATES:
        _, title, jd = reqs[c["requisition"]]
        rr = d46.resolve_role(title, jd, scorer.sources)
        ex = d46.effective_experience(c["resume"], rr["role"], scorer.sources)
        plan = d46.plan_interview(rr["role"], ex["relevant_years"], scorer.sources, weights=rr["weights"],
                                  skills=ex["skills"], years_source="resume (Day 10 parser), role-relevant",
                                  plan_id=f"{c['id']}-tech")
        res, cand = run_interview(scorer, plan, c["id"], c["theta"], c["id"], styles=DEMO_STYLES.get(c["id"]),
                                  script=dict(c["script"]), p_clarify=0.0, p_silence=0.0)
        rep = build_report(res, plan, c["id"], c["requisition"], ex["skills"])
        out.append({"id": c["id"], "theta": c["theta"], "title": title, "report": rep,
                    "schema_errors": check_schema(rep, REPORT_SCHEMA), "text": render_text(rep)})
    return out


SAMPLE_ANSWERS = ["G01", "G02", "G03", "G04", "G05", "G26"]


def explained_samples(scorer):
    g = {x[0]: x for x in GOLD}
    out = []
    for gid in SAMPLE_ANSWERS:
        _, qid, stage, skill, text, eg, ec = g[gid]
        sc = scorer.score(text, scorer.item_for(qid, stage=stage, skill=skill))
        out.append({"id": gid, "qid": qid, "answer": text, "human_label": {"grade": eg, "class": ec},
                    "score": sc.to_dict(features=True)})
    return out


# ---------------------------------------------------------------------------
# 11) Self-tests
# ---------------------------------------------------------------------------
def selftest(scorer, verbose=True):
    res = []

    def check(name, cond, detail=""):
        res.append({"test": name, "passed": bool(cond), "detail": detail})
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    check("rubric weights sum to 1 for every question type",
          all(abs(sum(r["weights"].values()) - 1) < 1e-9 for r in RUBRIC.values()))
    check("sub-weights sum to 1", all(abs(sum(w.values()) - 1) < 1e-9 for w in SUB_WEIGHTS.values()))
    it = scorer.item_for("JS-201")
    g = {x[0]: x[4] for x in GOLD}
    s = [scorer.score(g[k], it) for k in ("G01", "G02", "G03", "G06")]
    check("deep > adequate > shallow > no answer on JS-201", s[0].quality > s[1].quality > s[2].quality > s[3].quality,
          " > ".join(f"{x.quality:.2f}" for x in s))
    b = scorer.score(g["G04"], it)
    check("keyword list is classified buzzword and graded weak", b.depth_class == "buzzword" and b.grade == "weak",
          f"{b.depth_class}/{b.grade}")
    m = scorer.score(g["G05"], it)
    check("misconception detected and penalised", m.misconceptions and m.parameters["accuracy"]["sub"]["penalty"] > 0)
    neg = scorer.score(g["G20"], scorer.item_for("ST-201"))
    check("negated misconception ('does not mean ... null is true') is not flagged", not neg.misconceptions)
    check("demonstrated level is monotone in quality",
          all(demonstrated_level(a / 20, 3) <= demonstrated_level((a + 1) / 20, 3) for a in range(20)))
    check("same quality at a higher level demonstrates a higher level",
          round(demonstrated_level(0.6, 4) - demonstrated_level(0.6, 2), 6) == 2.0)
    check("grade cut points: strong = L+0.5, adequate = L-0.5 on the ability scale",
          demonstrated_level(0.68, 3) == 3.5 and demonstrated_level(0.45, 3) == 2.5)
    plan = d46.plan_interview("java_backend", 4.0, scorer.sources, plan_id="st")
    r1, _ = run_interview(scorer, plan, "st", 3.0, "st", styles=STYLE_MIX, script={5: "disconnect"})
    r2, _ = run_interview(scorer, plan, "st", 3.0, "st", styles=STYLE_MIX, script={5: "disconnect"})
    check("deterministic scored session with a disconnect",
          d46.trace_hash(r1) == d46.trace_hash(r2) and r1["terminal_state"] == "COMPLETED")
    check("Day 46 records carry Day 47 scores",
          all("score" in x for x in r1["records"] if x["section"] in SCORED))
    rep = build_report(r1, plan, "st")
    errs = check_schema(rep, REPORT_SCHEMA)
    check("report validates against its schema", not errs, "; ".join(errs[:2]))
    bad = dict(rep, summary=dict(rep["summary"], band_fit="Great"))
    check("schema check rejects a bad enum", bool(check_schema(bad, REPORT_SCHEMA)))
    check("skill rows cover every plan domain", {x["domain"] for x in rep["skills"]} >= set(plan.weights))
    check("text report renders", "TECHNICAL SCORE" in render_text(rep))
    return res


# ---------------------------------------------------------------------------
# 12) Document and CLI
# ---------------------------------------------------------------------------
def build_document(scorer, per_cell=None):
    v = validate(scorer, per_cell)
    demos = demo_reports(scorer)
    tests = selftest(scorer, verbose=False)
    sim = v["summary"]
    return {
        "schema": "zecpath/technical-scoring-model/1.0", "version": VERSION, "as_of": AS_OF.isoformat(),
        "sources": {"day46": {"file": "/".join(DAY46_FILE), "version": d46.VERSION,
                              "sha256_16": d46.file_sha(d46.__path_used__)}, **scorer.sources.status},
        "scoring_engine": {
            "pipeline": ["Day 46 session asks a question", "answer text", "feature extraction (analyze)",
                         "4 parameter scorers (0-4)", "rubric weights by question type", "accuracy gate + class caps",
                         "depth class (shallow vs deep)", "quality -> grade (feeds the Day 46 staircase)",
                         "difficulty normalisation -> demonstrated level", "skill-wise + overall aggregation",
                         "technical evaluation report"],
            "parameters": PARAMETERS, "anchors": ANCHORS, "rubric_by_type": RUBRIC, "level_expectations": LEVEL_EXPECT,
            "type_length_multiplier": TYPE_WORDS, "sub_weights": SUB_WEIGHTS, "scoring": SCORING,
            "depth_classes": DEPTH_CLASSES, "misconceptions": [{"scope": s, "pattern": p, "why_wrong": w}
                                                               for s, p, w, _ in MISCONCEPTIONS],
            "normalization": NORMALIZE, "rubric_sha": _rubric_sha(),
            "interface": {"replaces": "Day 46 keypoint_signal() behind AnswerSignal (source 'day47')",
                          "evidence_record_adds": ["score", "answer", "probe.score", "probe.answer"]},
        },
        "explained_answers": explained_samples(scorer),
        "report_format": {"sections": [{"no": a, "section": b, "contents": c} for a, b, c in REPORT_SECTIONS],
                          "recommendation_rules": [{"id": a, "when": b, "recommendation": c}
                                                   for a, b, c in RECOMMENDATION_RULES],
                          "json_schema": REPORT_SCHEMA},
        "demo_reports": [{k: d[k] for k in ("id", "theta", "title", "schema_errors", "report")} for d in demos],
        "demo_text_reports": {d["id"]: d["text"].split("\n") for d in demos},
        "validation": {k: v[k] for k in ("population", "gold", "fairness", "schema_errors", "checks", "passed")}
        | {"summary": sim},
        "selftest": tests,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 47 technical skill scoring model")
    ap.add_argument("--json", default=None, help=f"output file (default: data/interview_ai_data/day_47/{OUT_FILE})")
    ap.add_argument("--score", nargs=2, metavar=("QID", "ANSWER"))
    ap.add_argument("--stage", type=int, default=None, help="scenario stage (1-based) for --score")
    ap.add_argument("--level", type=float, default=None)
    ap.add_argument("--skill", default=None, help="skill for an experience template")
    ap.add_argument("--report", metavar="CANDIDATE", help="text report for a Day 46 demo candidate (T01-T05)")
    ap.add_argument("--interview", metavar="ROLE", help="technical interview at the console, scored live")
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--rubric", action="store_true")
    ap.add_argument("--validate", type=int, metavar="N")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    scorer = TechnicalScorer()
    if a.selftest:
        r = selftest(scorer)
        return 0 if all(x["passed"] for x in r) else 1
    if a.score:
        qid, text = a.score
        if qid not in scorer.h.questions or scorer.h.questions[qid].qtype in ("intro", "wrap"):
            print(f"unknown or unscored question {qid}")
            return 2
        sc = scorer.score(text, scorer.item_for(qid, a.stage, a.level, a.skill))
        print(f"{qid} L{sc.item['level']:g}: {sc.grade} (quality {sc.quality:.2f}, {sc.depth_class}), "
              f"demonstrates L{sc.demonstrated_level:.1f}")
        for line in sc.explanation:
            print("  " + line)
        for line in sc.improve:
            print("  to improve: " + line)
        return 0
    if a.rubric:
        for t, r in RUBRIC.items():
            print(f"{t:<11} " + "  ".join(f"{k} {w:.2f}" for k, w in r["weights"].items()) + f"  - {r['emphasis']}")
        for k in PARAMS:
            print(f"\n{PARAMETERS[k]['name']}: {PARAMETERS[k]['asks']}")
            for i, txt in enumerate(ANCHORS[k]):
                print(f"   {i}: {txt}")
        return 0
    if a.gold:
        g = evaluate_gold(scorer)
        for r in g["rows"]:
            ok = "ok " if r["grade"] == r["expected_grade"] else "XX "
            print(f"  {ok}{r['id']} {r['qid']:<10} human {r['expected_grade']:<9}/{r['expected_class']:<10} "
                  f"engine {r['grade']:<9}/{r['class']:<10} q {r['quality']:.2f}")
        print(f"grade exact {g['grade_exact_pct']}%, within one {g['grade_within_one_pct']}%, class {g['class_exact_pct']}%,"
              f" shallow P/R {g['shallow_detection']['precision_pct']}/{g['shallow_detection']['recall_pct']}")
        return 0
    if a.report:
        for d in demo_reports(scorer):
            if d["id"] == a.report:
                print(d["text"])
                return 0
        print("unknown demo candidate; choose T01-T05")
        return 2
    if a.interview:
        if a.interview not in ROLES:
            print(f"unknown role; choose from {', '.join(ROLES)}")
            return 2
        plan = d46.plan_interview(a.interview, a.years, scorer.sources)
        print(d46.describe_plan(plan))
        print("\nAnswer in a few sentences. Commands: /repeat /skip /pause /quit (empty line = silence)\n")
        res = ScoredSession(plan, scorer.h, ConsoleScoredCandidate(scorer), seed="console", say=print).run()
        print()
        print(render_text(build_report(res, plan, "console")))
        return 0
    if a.validate:
        v = validate(scorer, a.validate)
        for c in v["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']} {c['check']}")
        s = v["summary"]
        print(f"  spearman normalised {s['spearman_normalized']} vs raw {s['spearman_raw_quality']}, "
              f"MAE {s['mae_normalized']}, interval coverage {s['interval80_coverage_pct']}%")
        print(f"  styles {json.dumps(s['style_detection'])}; grade vs latent {s['grade_vs_latent']['exact_pct']}%")
        print(f"  fairness {json.dumps({k: (x['level_spread'], x['raw_spread']) for k, x in v['fairness'].items()})}")
        return 0 if v["passed"] else 1
    doc = build_document(scorer)
    out = a.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_47"), OUT_FILE)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    v, g = doc["validation"], doc["validation"]["gold"]
    print(f"Day 47 technical scoring model {VERSION} -> {out}")
    print(f"  gold set: {g['answers']} answers, grade agreement {g['grade_exact_pct']}% (within one "
          f"{g['grade_within_one_pct']}%), shallow detection P/R {g['shallow_detection']['precision_pct']}/"
          f"{g['shallow_detection']['recall_pct']}%")
    print(f"  simulation: {v['summary']['completed']} interviews, Spearman normalised {v['summary']['spearman_normalized']}"
          f" vs raw {v['summary']['spearman_raw_quality']}; checks {sum(c['passed'] for c in v['checks'])}/{len(v['checks'])};"
          f" self-tests {sum(t['passed'] for t in doc['selftest'])}/{len(doc['selftest'])}")
    for d in doc["demo_reports"]:
        s = d["report"]["summary"]
        print(f"  {d['id']} {d['report']['candidate']['role']:<16} {d['report']['candidate']['band']:<6} score "
              f"{s['technical_score']:>3}  L{s['demonstrated_level']:.1f} {s['band_fit']:<10} -> {s['recommendation']}")
    return 0 if v["passed"] and all(t["passed"] for t in doc["selftest"]) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SetupError as exc:
        print(f"setup error: {exc}")
        sys.exit(2)
