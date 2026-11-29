"""
Day 35 - Communication Skill Evaluation
=======================================
Single-file module covering the three Day 35 deliverables:

  1) Communication scoring model    -> CommunicationScorer
       fluency (sentence continuity) | grammar quality | vocabulary range |
       clarity of explanation | filler-word detection | answer structure
       -> six 0-100 component scores -> one weighted 0-100 communication score
  2) Scoring formula documentation  -> every constant is declared once in the
       CONFIGURATION block and every formula is written out in the docstring of
       the method that applies it (see also the Day 35 Word report).
  3) Sample communication outputs   -> DEMO data + run() + --json / render_text()

Bias normalisation ("Normalize scoring to reduce bias") is a set of explicit,
switchable layers (NormConfig).  NormConfig.naive() switches them all off so the
effect of each layer can be measured (see counterfactual_audit()).

Scope: this scores HOW something is said (delivery, language, organisation) from
a speech-to-text transcript.  It never scores WHAT is said (correctness /
relevance - that is Day 25/26) and never sees name, gender, age, accent,
nationality or institution: the only inputs are the transcript text and a few
technical fields (question type, ASR confidence, transcript style, duration).

Pure standard library.  matplotlib is only needed for --figures.

Usage
-----
  python communication_scoring_model.py                    # demo, prints reports
  python communication_scoring_model.py --json out.json    # also save JSON
  python communication_scoring_model.py --figures figs/    # also save the charts
  python communication_scoring_model.py --audit            # bias counterfactual audit
  python communication_scoring_model.py --selftest         # run the built-in checks
  python communication_scoring_model.py --input data.json  # your own data
  python communication_scoring_model.py --no-normalize     # naive baseline scores

Input JSON format (list of candidates):
  [{"candidate": "CAND-1", "label": "optional", "responses": [
       {"id": "Q1", "question": "...", "question_type": "teamwork_culture_fit",
        "text": "...", "duration_sec": 42.0, "stt_confidence": 0.93,
        "transcript_style": "verbatim"}]}]
  Only "id" and "text" are required. question_type is one of self_introduction,
  career_journey, strengths_weaknesses, teamwork_culture_fit, career_goals,
  availability_commitment, technical, general; transcript_style is verbatim or
  clean; duration_sec > 0; stt_confidence 0-1. Anything else is rejected with a
  message naming the candidate and response. An answer with no words is not
  scored ("Not assessable") and is left out of the candidate's average.

Exit codes: 0 success, 1 a self-test failed, 2 bad input / output path / no matplotlib.
Requires Python 3.14 (annotations are evaluated lazily, so no __future__ import is needed).
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Optional

VERSION = "1.0.0"

# ==========================================================================
# CONFIGURATION  (every tunable constant lives here)
# ==========================================================================
COMPONENTS = ["fluency", "grammar", "vocabulary", "clarity", "filler_control", "structure"]

WEIGHTS = {                      # must sum to 1.0
    "fluency": 0.20,             # sentence continuity, completeness
    "grammar": 0.20,             # rule-based error density + clean-sentence ratio
    "vocabulary": 0.15,          # length-robust diversity + sophistication
    "clarity": 0.20,             # sentence length fit, detail, precision, reasoning
    "filler_control": 0.10,      # filler words per 100 words (beyond a natural rate)
    "structure": 0.15,           # framework coverage, order, transitions, closure
}
BANDS = [(85, "Excellent"), (70, "Proficient"), (55, "Adequate"), (40, "Developing"), (0, "Limited")]

# -- scoring curves -------------------------------------------------------
FILLER_FREE_RATE, FILLER_SLOPE = 1.5, 9.0     # fillers/100w allowed free; points lost per extra
GRAMMAR_SLOPE = 12.0                          # points lost per grammar error / 100 words
RUN_LO, RUN_HI = 4.0, 24.0                    # words between disfluency breaks -> 0 .. 100
IDEAL_SENT = (8, 24)                          # words per sentence scoring 100
SENT_SLOPE = 5.0                              # points lost per word outside the ideal band
MATTR_WINDOW, MATTR_LO, MATTR_HI = 25, 0.65, 0.95
SOPH_LO, SOPH_HI = 0.10, 0.50                 # share of content words with >= 7 letters
RANGE_LO, RANGE_HI = 0.5, 3.5                 # subordinating clauses / 100 words -> 0 .. 100
DETAIL_BASE, DETAIL_SLOPE = 30.0, 10.0        # 30 + 10 x (specific details per 100 words)
VAGUE_SLOPE = 10.0                            # points lost per vague expression / 100 words
REASON_TARGET = 3.0                           # reasoning connectives / 100 words for 100
AND_FREE, AND_SLOPE = 5.0, 5.0                # 'and' per 100 words tolerated; points lost per extra
TRANS_TARGET = 3.0                            # transition markers / 100 words for 100
SUBSCORE_WEIGHTS = {
    "fluency": {"continuity": 0.55, "completeness": 0.45},
    "grammar": {"accuracy": 0.40, "clean_sentences": 0.35, "range": 0.25},
    "vocabulary": {"diversity": 0.60, "sophistication": 0.40},
    "clarity": {"sentence_fit": 0.25, "detail": 0.20, "precision": 0.20, "reasoning": 0.15, "cohesion": 0.20},
    "structure": {"coverage": 0.50, "order": 0.15, "transitions": 0.20, "closure": 0.15},
}

# -- normalisation constants ---------------------------------------------
PRIOR = 65.0                 # neutral score short answers are pulled toward
N_FULL = 40                  # words needed for full evidence (reliability = 1)
MAX_TYPE_OFFSET = 6.0        # question-type equating never moves a score by more
STT_FULL_CONF, STT_ZERO_CONF = 0.90, 0.50     # grammar-error discount ramp
REVIEW_MIN_WORDS = 90        # candidate total words below this -> human review
REVIEW_STT_CONF = 0.80
ANSWER_WEIGHT_CAP = 120      # an answer weighs min(words, 120) in the candidate average
CANDIDATE_FULL_WORDS = 150   # candidate evidence reliability = min(1, total words / 150)
STRENGTH_MIN, DEVELOPMENT_BELOW = 80.0, 60.0   # component means reported as strengths / development areas
IDEAL_WPM = (110, 160)       # used ONLY by the naive baseline (pace is not scored)
PACE_WEIGHT_NAIVE = 0.10

# Reference component means of a "typical adequate answer" per question type.
# INITIAL PRIORS chosen by design reasoning - re-estimate from rated interview
# data (see report section "Calibration") before relying on the offsets.
GLOBAL_REF = {c: 65.0 for c in COMPONENTS}
TYPE_REF = {
    "self_introduction":       dict(fluency=68, grammar=66, vocabulary=63, clarity=66, filler_control=68, structure=70),
    "career_journey":          dict(fluency=66, grammar=65, vocabulary=64, clarity=65, filler_control=66, structure=66),
    "strengths_weaknesses":    dict(fluency=65, grammar=65, vocabulary=64, clarity=64, filler_control=65, structure=64),
    "teamwork_culture_fit":    dict(fluency=65, grammar=65, vocabulary=65, clarity=64, filler_control=65, structure=62),
    "career_goals":            dict(fluency=66, grammar=65, vocabulary=65, clarity=65, filler_control=66, structure=65),
    "availability_commitment": dict(fluency=68, grammar=66, vocabulary=60, clarity=63, filler_control=68, structure=66),
    "technical":               dict(fluency=62, grammar=65, vocabulary=58, clarity=62, filler_control=64, structure=62),
    "general":                 dict(GLOBAL_REF),
}
FRAMEWORK_FOR = {
    "self_introduction": "PPF", "career_journey": "PPF", "strengths_weaknesses": "PREP",
    "teamwork_culture_fit": "STAR", "career_goals": "PREP", "availability_commitment": "DIRECT",
    "technical": "WHW", "general": "PREP",
}


@dataclass(frozen=True)
class NormConfig:
    """One switch per bias-reduction layer (all ON by default)."""
    dialect_tolerance: bool = True        # regional-English variants are not errors
    transcript_aware: bool = True         # 'clean' ASR transcripts: filler/breaks not assessable
    punctuation_aware: bool = True        # unpunctuated ASR text: sentence-based signals skipped
    pace_neutral: bool = True             # speaking speed is never scored
    length_robust_diversity: bool = True  # MATTR instead of raw type-token ratio
    reliability_shrinkage: bool = True    # short answers pulled toward PRIOR
    type_equating: bool = True            # per-question-type mean equating
    stt_error_discount: bool = True       # grammar errors discounted when ASR confidence is low
    filler_free_zone: bool = True         # natural-speech filler rate is not penalised

    @classmethod
    def naive(cls) -> "NormConfig":
        return cls(**{f.name: False for f in fields(cls)})


# ==========================================================================
# TEXT UTILITIES
# ==========================================================================
def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def lin(x: float, lo: float, hi: float) -> float:
    """Linear map of [lo, hi] onto [0, 100], clamped."""
    return clamp((x - lo) / (hi - lo) * 100.0)


_TS_RE = re.compile(r"\[\d{1,2}:\d{2}(?::\d{2})?\]|\(\d{1,2}:\d{2}\)")
_OTHER_SPEAKER_RE = re.compile(r"^\s*(?:interviewer|recruiter|ai)\s*:.*$", re.I | re.M)   # never the candidate
_SPK_RE = re.compile(r"^\s*(?:candidate|speaker\s*\d*)\s*:\s*", re.I | re.M)
_GAP_RE = re.compile(r"\[(?:inaudible|unclear|crosstalk|noise)[^\]]*\]", re.I)
_PAUSE_RE = re.compile(r"\[(?:pause|silence|long pause)[^\]]*\]", re.I)
_BRACKET_RE = re.compile(r"\[[^\]]*\]")
# a token is a word (with contractions) or a number such as 3.5 or 1,000,000 (one token, not two)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*(?:'[a-z]+)*")
_TOKEN_ANYCASE_RE = re.compile(_TOKEN_RE.pattern, re.I | re.A)     # same tokens, original case kept
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# abbreviations whose full stop is not a sentence end ("Dr. Rao", "U.S.", "e.g.", "etc. and")
_TITLE_ABBR_RE = re.compile(r"\b(mr|mrs|ms|dr|prof|sr|jr|st|vs|approx|dept|inc|ltd|corp)\.(?=\s)", re.I)
_LETTER_ABBR_RE = re.compile(r"\b([a-z])\.([a-z])\.(?:([a-z])\.)?", re.I)
_ETC_RE = re.compile(r"\b([Ee]tc)\.(?=\s*(?:,|[a-z]))")


@dataclass
class Transcript:
    """A pre-processed answer transcript (all analysers read this object)."""
    text: str            # normalised text, markers kept (fillers are located here)
    body: str            # text without [..] markers
    low: str             # lowercase body
    sentences: list
    tokens: list
    pauses: int
    gaps: int
    punctuated: bool

    @staticmethod
    def build(raw: str) -> "Transcript":
        t = raw.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
        t = _TS_RE.sub(" ", t)
        t = _SPK_RE.sub("", _OTHER_SPEAKER_RE.sub("", t))      # score only the candidate's own words
        gaps = len(_GAP_RE.findall(t))
        t = _GAP_RE.sub(" ", t)
        t = _LETTER_ABBR_RE.sub(lambda m: "".join(g for g in m.groups() if g), t)    # e.g. -> eg, U.S. -> US
        t = _TITLE_ABBR_RE.sub(r"\1", t)
        t = _ETC_RE.sub(r"\1", t)
        t = re.sub(r"\s+", " ", t).strip()
        pauses = len(_PAUSE_RE.findall(t))
        body = re.sub(r"\s+", " ", _BRACKET_RE.sub(" ", t)).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
        tokens = _TOKEN_RE.findall(body.lower())
        terminators = len(re.findall(r"[.!?](?=\s|$)", body))   # a decimal point is not a sentence end
        punctuated = terminators >= max(1.0, len(tokens) / 45.0)
        return Transcript(t, body, body.lower(), sentences, tokens, pauses, gaps, punctuated)

    def units(self, aware: bool, size: int = 18, stride: int = 12) -> list:
        """Sentences; for unpunctuated text, overlapping 18-word windows instead.
        The overlap stops a cue phrase ("my role") being cut in half at a window
        edge, and the last window is aligned to the end so the closing words are
        always seen whole."""
        if self.punctuated or not aware:
            return self.sentences
        words = self.body.split()
        if len(words) <= size:
            return [" ".join(words)] if words else []
        starts = list(range(0, len(words) - size, stride)) + [len(words) - size]
        return [" ".join(words[i:i + size]) for i in starts]


STOPWORDS = set("""a an the and or but if then so of to in on at by for with from as is are was were be been being am do
does did have has had i me my we our you your he she it they them their this that these those there here what which
who when where why how just also very really than too can could would should will shall may might must about into over
under out up down more most some any all each other such only own same not no nor its it's i'm i've we're they're
don't didn't doesn't""".split())

# ==========================================================================
# LEXICONS AND PATTERNS
# ==========================================================================
# -- filler words (Task: "Detect filler words") ---------------------------
# Each pattern only fires where the word is a filler, not where it is ordinary
# language: "you know" / "you see" / "I mean" must be set off by punctuation
# ("if you know Python" and "as you see in the chart" are not fillers), "like,"
# must follow a clause boundary or a linking word ("the tools I like, such as"
# is not a filler), "right?" must be a tag after a comma ("Is that right?" is a
# real question), and "mm" after a number is a unit ("5 mm").
FILLER_PATTERNS = {
    "sound": r"(?<!\d )\b(?:um+|uh+|erm+|er+|ah+|hm+|mm+)\b",
    "discourse": (r"(?:^|[,.!?]\s*)you know\b|(?<!\bas )\byou know\s*[,.?!]|(?:^|[,.!?]\s*)i mean\b|\bi mean\s*,|"
                  r"(?:^|[,.!?]\s*)you see\s*,|\bbasically\b|\bliterally\b|\b(?:kind|sort) of like\b|"
                  r"(?:^|(?<=[,.!?] )|(?<=[,.!?])|(?<=\bwas )|(?<=\bis )|(?<=\bit's )|(?<=\band )|(?<=\bbut )|"
                  r"(?<=\bso )|(?<=\bjust ))like\s*,|,\s*right\?"),
    "starter": r"(?:^|(?<=[.!?] ))(?:so|well|okay|ok|yeah|alright|anyway|right)\s*,",
    "stall": (r"\bhow do i say(?=\s*[,.?]|$)|\bhow to say(?=\s*[,.?]|$)|\bwhat do you call(?: it| that| this)?(?=\s*[,.?]|$)|"
              r"\bwhat is it called\b|\blet me think\b|\blet me see\b|\bhow should i put it\b|\bi don't know how to say\b"),
}
FILLER_RES = {k: re.compile(v) for k, v in FILLER_PATTERNS.items()}

# -- disfluency breaks used by fluency (NOT counted as fillers) -----------
REPEAT_RE = re.compile(r"\b([a-z']+)(?:\.\.\.|…|,|-)?\s+\1\b")
REPEAT_IGNORE = {"that", "had", "is", "very", "really", "no", "yes", "many", "far", "bye"}   # "what it is is" is fine
FALSE_START_RE = re.compile(r"\b[a-z]+--?(?=\s|$)")
TRAIL_RE = re.compile(r"\.{3}|…")

# -- verb detection for sentence completeness ------------------------------
AUX = set("""is are am was were be been being have has had do does did will would can could should shall may might must
i'm we're you're they're he's she's it's that's there's what's who's here's i've we've you've they've i'd we'd you'd
they'd i'll we'll you'll they'll don't didn't doesn't can't won't isn't aren't wasn't weren't haven't hasn't couldn't
wouldn't shouldn't""".split())
VERBS = set("""get go make take build lead manage work use help write create design develop implement deliver learn handle
solve improve reduce increase ensure plan run test deploy review join start finish complete support provide need want
like love enjoy prefer think believe feel know see find tell ask say speak talk explain discuss decide choose focus
communicate collaborate coordinate organize organise prioritize prioritise analyze analyse monitor maintain migrate
integrate automate optimize scale launch own drive mentor train hire present report share meet move change grow become
try keep give bring set put apply study graduate attend contribute achieve receive expect hope look seem stay remain
leave pass store send fetch check update spend agree compare propose stop control allow cut spent led built made took
went ran wrote gave got had did saw came found knew thought told spoke began chose grew held kept left met paid put
read sent set taught understood won brought bought caught drove felt fell said sold stood threw""".split())


def has_verb(sentence: str) -> bool:
    for tok in _TOKEN_RE.findall(sentence.lower()):
        if tok in AUX or tok in VERBS:
            return True
        if len(tok) > 3 and (tok.endswith("ed") or tok.endswith("ing")):
            return True
        if tok.endswith(("'m", "'re", "'ve", "'ll", "'d", "n't")):
            return True
        if len(tok) > 3 and tok.endswith("s") and tok[:-1] in VERBS:
            return True
    return False


# -- grammar rules: high-precision, regex based ---------------------------
# Precision first: a rule may miss an error, but it must not flag correct
# English, because every false flag costs the candidate points. Hence the guards:
#   _INVERTED   - questions invert subject and verb ("Does anyone have ...?",
#                 "Doesn't it have ...?") and are correct
#   _CAUSATIVE  - after let / make / help / see / have the verb is a bare
#                 infinitive ("we let it have", "I let everyone have a say")
#   _CLAUSE_START - "did" is only an auxiliary when it follows its subject at the
#                 start of a clause ("What we did led to ..." is correct)
_INVERTED = (r"(?<!could )(?<!should )(?<!would )(?<!might )(?<!must )(?<!may )(?<!shall )"
             r"(?<!can )(?<!will )(?<!did )(?<!does )(?<!do )(?<!n't )")
_CAUSATIVE = (r"(?<!let )(?<!lets )(?<!letting )(?<!make )(?<!makes )(?<!made )(?<!making )(?<!help )(?<!helps )"
              r"(?<!helped )(?<!helping )(?<!see )(?<!saw )(?<!seen )(?<!watch )(?<!watched )(?<!hear )(?<!heard )"
              r"(?<!have )(?<!has )(?<!had )")
_CLAUSE_START = (r"(?:^|(?<=[,;] )|(?<=\band )|(?<=\bbut )|(?<=\bso )|(?<=\bthen )|(?<=\bbecause )|(?<=\bwhen )"
                 r"|(?<=\balso ))")
#   _SUBJUNCTIVE - "were" after if / wish / though is the subjunctive ("as if someone were")
_SUBJUNCTIVE = r"(?<!if )(?<!wish )(?<!though )(?<!suppose )(?<!imagine )"
# Context guards: a rule given as (name, pattern, unless_before) is skipped when the text
# BEFORE the match ends with unless_before.
#   _ELLIPSIS   - "everything I could to help" = "everything I could [do] to help"
#   _RELATIVE   - "the budget we had ran out": "we had" is a relative clause, "ran" the main verb
_ELLIPSIS = r"\b(?:everything|anything|whatever|whenever|wherever|all|what|best|most|as)\s+(?:[a-z']+\s+){1,2}$"
_RELATIVE = (r"\b(?!(?:and|but|so|then|because|when|if|that|as|since|after|before|once|while|although|though|i|we|"
             r"you|they|he|she|it)\b)[a-z']+\s+(?:i|we|you|they|he|she)\s+$")
_STEM3 = ("goes|works|has|makes|takes|gives|needs|wants|knows|comes|helps|means|handles|leads|builds")
_PAST = ("went|came|saw|took|made|gave|got|had|wrote|ran|began|knew|felt|found|told|said|worked|played|started|"
         "finished|managed|completed|handled|led|built|joined|left|taught|spoke|thought")
GRAMMAR_RULES = [
    ("subject_verb_agreement", r"\b(?:we|they)\s+(?:is|was|has|does|doesn't)\b"),
    # "you" is also an object ("the advice I gave you was useful"), so only as a clause subject
    ("subject_verb_agreement", _CLAUSE_START + r"you\s+(?:is|was|has|does|doesn't)\b"),
    ("subject_verb_agreement", _SUBJUNCTIVE + r"\bi\s+(?:is|are|has|does|doesn't|were)\b"),
    ("subject_verb_agreement", _INVERTED + _CAUSATIVE + r"\b(?:he|she|it)\s+(?:are|am|have|don't)\b"),
    ("subject_verb_agreement", r"(?:^|(?<=\bthe )|(?<=\bmost )|(?<=\bmany )|(?<=\bsome )|(?<=\bthese )|(?<=\bthose )"
                               r"|(?<=\bour )|(?<=\bmy )|(?<=[,;] )|(?<=\band )|(?<=\bbut ))people\s+(?:is|was|has|does)\b"),
    ("subject_verb_agreement", _INVERTED + _CAUSATIVE +
     r"\b(?:everyone|everybody|nobody|somebody|someone|anyone)\s+(?:are|have|do|don't)\b"),
    ("subject_verb_agreement", _INVERTED + _CAUSATIVE + _SUBJUNCTIVE +
     r"\b(?:everyone|everybody|nobody|somebody|someone|anyone)\s+were\b"),
    ("subject_verb_agreement", r"\bthere\s+(?:is|was)\s+(?:many|several|multiple|various|two|three|four|five|six|"
                               r"seven|eight|nine|ten|a few|few)\b(?!-)"),
    # "say no", "take no for an answer" and "a no" use "no" as a noun, not a second negative;
    # "no-code" / "no-show" is an adjective or noun, not a negative
    ("double_negative", r"\b(?:don't|doesn't|didn't|can't|couldn't|wouldn't|won't|haven't|hasn't|hadn't|isn't|"
                        r"aren't|wasn't|weren't)\s+(?:[a-z']+\s+){0,2}"
                        r"(?:(?<!say )(?<!said )(?<!saying )(?<!says )(?<!\ba )(?<!the )(?<!take )(?<!took )"
                        r"(?<!taking )(?<!takes )no(?!-)(?!\s+(?:to|for|one|matter|longer|more)\b)|nothing|nobody|"
                        r"nowhere)\b"),
    ("auxiliary_form", _CLAUSE_START + r"(?:i|we|you|they|he|she|it)\s+did\s+(?:" + _PAST + r")\b"),
    ("auxiliary_form", r"\b(?:didn't|did not)\s+(?:" + _PAST + r")\b"),
    ("auxiliary_form", r"\bdid\s+(?:i|we|you|they|he|she|it)\s+(?:" + _PAST + r")\b"),
    ("auxiliary_form", r"\b(?:doesn't|does not)\s+(?:" + _STEM3 + r")\b"),
    ("auxiliary_form", r"\bdoes\s+(?:he|she|it|this|that)\s+(?:" + _STEM3 + r")\b"),
    ("auxiliary_form", r"(?<!\bthe )(?<!\ba )(?<!free )\b(?:can|could|will|would|should|must|might|shall)\s+(?:" +
                       _STEM3 + r"|went|worked|made|took|gave|came|helped|handled|led|built|is|are|was|were)\b"),
    ("auxiliary_form", r"(?<!\bthe )(?<!\ba )\b(?:can|could|should|must|might|would)\s+to\s+[a-z]+\b", _ELLIPSIS),
    # modal + -ing ("I can managing"); not verbs that merely end in -ing ("can bring") or
    # an inverted indefinite subject ("Can something go wrong?")
    ("auxiliary_form", r"(?<!\bthe )(?<!\ba )(?<!free )\b(?:can|could|will|would|should|must|might|shall)\s+"
                       r"(?!(?:bring|sing|ring|swing|sting|string|spring|cling|fling|wring|sling|during|morning|"
                       r"evening)\b)(?![a-z]*thing\b)[a-z]{2,}ing\b"),
    ("participle_form", r"\b(?:have|has|had)\s+(?:went|came|did|saw|took|wrote|gave|ran|began|knew|drove|ate|spoke|"
                        r"chose|broke)\b", _RELATIVE),
    # "three or more larger vendors": "more" means "additional", not a double comparative
    ("comparative_form", r"(?<!\bor )\b(?:more|most)\s+(?:better|best|easier|easiest|faster|fastest|bigger|biggest|smarter|"
                         r"higher|lower|stronger|worse|worst|larger|smaller|simpler|cheaper|quicker|clearer|happier)\b"),
    ("pronoun_case", r"(?:^|(?<=[.!?] ))(?:me|him|her|them|us)\s+(?:and\s+(?:my|our|the|his|her|their)\s+\w+\s+)?"
                     r"(?:am|is|are|was|were|went|did|have|has|had|worked|led|made|built|joined|decided|used|do)\b"),
]
GRAMMAR_RES = [(rule[0], re.compile(rule[1]), re.compile(rule[2]) if len(rule) > 2 else None) for rule in GRAMMAR_RULES]

# -- tense after a past-time expression ("Last year we work on it") ----------
_PAST_TIME_RE = re.compile(r"\b(?:yesterday|last\s+(?:week|month|year|night|quarter|summer|semester)|"
                           r"(?:\d+|a|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?|weeks?|months?|years?)"
                           r"\s+ago|in\s+(?:19|20)\d\d)\b")
_PRESENT_BASE = set("""go work make build lead manage see take join start leave create design develop implement handle
finish complete deliver write switch move learn""".split())
_CLAUSE_WORDS = set("""that which who because and but so when while if how what where since although though then until
whether""".split())
_IRREGULAR_PAST = set("""was were had did went came saw took made gave got wrote ran began knew felt found told said led
built left taught spoke thought learnt meant became brought bought chose""".split())


def _tense_mismatch(low: str) -> list:
    """Base-form verb right after its subject, in the same clause as a past-time
    expression. Stops at a clause word or a past verb, so "Last year I realised
    that we work better" (a reported present) is not flagged."""
    hits = []
    for m in _PAST_TIME_RE.finditer(low):
        rest = low[m.end():]
        toks = re.findall(r"[a-z']+", rest)[:7]
        for k, tok in enumerate(toks[:-1]):
            if tok in _CLAUSE_WORDS or tok in _IRREGULAR_PAST or (len(tok) > 3 and tok.endswith("ed")):
                break
            if tok in {"i", "we", "they", "he", "she"}:
                verb = toks[k + 1]
                if verb in _PRESENT_BASE:
                    v = re.search(rf"\b{tok}\s+{verb}\b", rest)
                    hits.append(low[m.start():m.end() + v.end()] if v else f"{m.group(0)} {tok} {verb}")
                break
    return hits


# -- a / an: decided by the SOUND of the next word, never by its case ---------
_ARTICLE_SKIP_NEXT = set("and or nor but so is are was were am be in on at of as if it i to by for with".split())
_SILENT_H = {"hour", "hours", "hourly", "honest", "honestly", "honesty", "honor", "honour", "honorable", "honourable",
             "honorary", "heir", "heiress"}
_LETTER_NAME_VOWEL = {"mba", "mca", "mri", "nda", "fbi", "lpa", "sla", "sme", "rpa", "seo", "mis", "ngo", "nri", "llb"}
_ARTICLE_AMBIGUOUS = {"historic", "historical", "herb", "herbs", "faq", "sql", "sap", "hotel"}   # both forms accepted
_YOO_WORDS = {"one", "once", "oneself", "ewe", "u", "ux", "ui", "uk", "us", "url", "usb", "uat", "uml", "unix"}
_YOO_PREFIXES = ("eu", "ubiq", "ukul", "unanim", "unary", "uni", "ura", "ure", "uri", "uro", "usa", "use", "usu", "uti")
_NOT_YOO_PREFIXES = ("unin", "unim", "unid")          # un- + in/im/id words: "an uninstall", "an unimportant"
_VOWEL_LETTER_NAMES = set("aefilmnorsx")            # letters whose name starts with a vowel sound: "ess", "em" ...


def _starts_with_vowel_sound(word: str, acronym: bool = False) -> Optional[bool]:
    """True / False, or None when the article cannot be judged (numbers, acronyms read
    letter by letter such as "an NLP model", and words where both forms are accepted).
    word is lower case; acronym=True when it was written with two or more capitals
    (SDE, MoU, NASA). An acronym may be read letter by letter ("an S-D-E") or as a word
    ("a NASA project"), so it is judged only when both readings need the same article;
    an 'H' acronym is never judged ("an HR" / "a HR": "aitch" and "haitch" are both used)."""
    if not word or not word[0].isalpha() or word in _ARTICLE_AMBIGUOUS:
        return None
    if word in _SILENT_H or word in _LETTER_NAME_VOWEL:
        return True
    if not any(ch in "aeiou" for ch in word):      # no vowel letter -> an acronym (nlp, llm, xml, hr, mvp)
        return None
    if word in _YOO_WORDS or (word.startswith(_YOO_PREFIXES) and not word.startswith(_NOT_YOO_PREFIXES)):
        spelled = False
    else:
        spelled = word[0] in "aeiou"
    if acronym and word not in _YOO_WORDS and (word[0] == "h" or spelled != (word[0] in _VOWEL_LETTER_NAMES)):
        return None
    return spelled


# "since" + a point in time is temporal ("since 2019"), not a reason ("since it was risky")
_SINCE_TIME = (r"(?:(?:19|20)\d\d|last\b|then\b|childhood\b|college\b|school\b|\d+\s+(?:years?|months?|weeks?|days?)|"
               r"the\s+(?:last|past|start|beginning|first)\b|(?:january|february|march|april|may|june|july|august|"
               r"september|october|november|december)\b)")

# -- regional-English variants: tolerated, reported, not penalised ---------
VARIANT_RULES = [
    ("prepone", r"\bprepon(?:e|es|ed|ing)\b"),
    ("do_the_needful", r"\bdo(?:ing)?\s+the\s+needful\b"),
    ("revert_back", r"\b(?:revert|return|reply|respond)(?:ed|ing|s)?\s+back\b"),
    ("discuss_about", r"\bdiscuss(?:ed|ing|es)?\s+about\b"),
    ("stative_progressive", r"\b(?:am|is|are|was|were)\s+(?:having\s+(?:\w+\s+){0,2}(?:years?|experience)|knowing|"
                            r"understanding|liking|wanting|owning|believing)\b"),
    ("progressive_with_since", r"\b(?:am|is|are)\s+\w+ing\b[^.!?]{0,40}\bsince\s+" + _SINCE_TIME),
    ("uncountable_plural", r"\b(?:informations|feedbacks|softwares|equipments|advices|knowledges|furnitures|staffs|stuffs)\b"),
    ("years_experience_no_of", r"\b\d+(?:\.\d+)?\+?\s+years?\s+experience\b"),
    ("cope_up", r"\bcope\s+up\b"),
    ("pass_out", r"\bpass(?:ed)?\s+out\s+(?:of|from|in)\b"),
    ("emphatic_only", r"\b(?:yesterday|today|now|there|here|then)\s+only\b"),
]
VARIANT_RES = [(n, re.compile(p)) for n, p in VARIANT_RULES]

# -- grammatical range / cohesion lexicons ---------------------------------
SUBORD_RE = re.compile(r"\b(?:because|although|though|while|whereas|when|whenever|which|who|whom|whose|where|if|unless|"
                       r"until|once|so that|in order to|such that|as soon as|whether)\b")
AND_RE = re.compile(r"\band\b")

# -- clarity lexicons -------------------------------------------------------
NUMBER_WORDS = set("""two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million
billion""".split())
NUMBER_UNITS = {"percent", "%", "hundred", "thousand", "million", "billion"}   # continue a number, not a new one
EXAMPLE_RE = re.compile(r"\bfor example\b|\bfor instance\b|\bsuch as\b|\beg\b|\bas an example\b|\bto illustrate\b")
VAGUE_RE = re.compile(r"\bthings?\b|\bstuff\b|\bsomething\b|\bsomehow\b|\bwhatever\b|\betc\b|\band so on\b|"
                      r"\band all( that)?\b|\ba lot of\b|\blots of\b|\ba lot\b|\bnice\b|\bokay\b|\bkind of\b|"
                      r"\bsort of\b|\bpretty much\b|\bor something\b")
REASON_RE = re.compile(r"\bbecause\b|\bsince\b(?!\s+" + _SINCE_TIME + r")|\btherefore\b|\bhence\b|\bthus\b|"
                       r"\bconsequently\b|\bas a result\b|\bdue to\b|\bin order to\b|\bso that\b|"
                       r"\bwhich (?:meant|allowed|helped|is why|led)\b|\bthat(?:'s| is) why\b|"
                       r"\bthis (?:allowed|helped|meant|is why)\b|\bled to\b|\bresulted in\b|\bgiven that\b|"
                       r"\bthe reason\b|\bas this\b|\bwhich keeps?\b|\bwhich reduces?\b")
TRANSITION_RE = re.compile(r"\bfirst(?:ly)?\b|\bsecond(?:ly)?\b|\bthird(?:ly)?\b|\bnext\b|\bthen\b|\bafter that\b|"
                           r"\bafterwards\b|\bfinally\b|\blastly\b|\bin addition\b|\badditionally\b|\bmoreover\b|"
                           r"\bfurthermore\b|\bhowever\b|\bmeanwhile\b|\bas a result\b|\btherefore\b|\boverall\b|"
                           r"\bin summary\b|\bto sum up\b|\bfor example\b|\bfor instance\b|\binitially\b|"
                           r"\bto begin with\b|\bon the other hand\b|\bbefore that\b|\blooking ahead\b|"
                           r"\bthat is why\b|\bthat's why\b|\bin the end\b|\bso,")
CLOSURE_RE = re.compile(r"\bas a result\b|\bin the end\b|\bfinally\b|\boverall\b|\bthat(?:'s| is) why\b|\bin summary\b|"
                        r"\bto sum up\b|\btherefore\b|\bin short\b|\bultimately\b|\bthis is why\b|\bi learned\b|"
                        r"\blooking forward\b|\bwhich keeps\b|\bwhich is why\b|\bso overall\b|\bthat is what\b|"
                        r"\bthat's what\b|\bi (?:can|will) contribute\b|\bthis opportunity\b")

# -- answer-structure frameworks -------------------------------------------
# (component, cue regex, where)   where: any | first2 | last2
def _rx(p: str) -> re.Pattern:
    return re.compile(p)


FRAMEWORKS = {
    "STAR": [   # Situation - Task - Action - Result  (behavioural questions)
        ("situation", _rx(r"\b(?:when|while|during|previously|back (?:in|then)|we were|there was|last (?:year|quarter|month)|"
                          r"at (?:my|the|our)|in (?:my|our|the) (?:previous|last|team|company|project)|our (?:team|client|company|"
                          r"product|project)|the (?:project|team|situation|client|company))\b"), "any"),
        ("task", _rx(r"\b(?:my (?:role|task|job|responsibility|goal)|i was (?:responsible|tasked|asked|assigned)|"
                     r"(?:goal|objective|challenge|target|deadline|requirement)s? (?:was|were|is)|needed to|had to|"
                     r"responsible for|tasked with|asked to|supposed to)\b"), "any"),
        ("action", _rx(r"\b(?:i (?:led|built|designed|set up|created|decided|organi[sz]ed|proposed|implemented|developed|"
                       r"wrote|started|worked|talked|spoke|coordinated|arranged|introduced|automated|analy[sz]ed|reviewed|"
                       r"took|initiated|owned|approached|split|scheduled|mentored|prioriti[sz]ed|reached out|drafted|"
                       r"configured|migrated|refactored|made|updated|asked|prepared|discussed|preponed|sent|stayed|fixed)|"
                       r"we (?:agreed|decided|compared|set up|built|designed|worked|split|reviewed|implemented|met|discussed)|"
                       r"my approach)\b"), "any"),
        ("result", _rx(r"\b(?:as a result|the result|resulted|outcome|which (?:led|meant|helped|allowed|saved|reduced|"
                       r"improved)|reduced|increased|improved|saved|delivered|achieved|ended up|in the end|finally|"
                       r"ultimately|successfully|i learned|we learned|learned that|released|launched|\d+\s?%|percent)\b"), "any"),
    ],
    "PREP": [   # Point - Reason - Example - Point   (opinion / strengths / goals)
        ("point", _rx(r"\b(?:i (?:believe|think|feel|would say)|in my (?:view|opinion|experience)|my (?:main|biggest|"
                      r"greatest|key|core|strength|weakness|goal|aim|plan|aspiration)|(?:i am|i'm) (?:a|an|the)\b|"
                      r"(?:in|within) (?:the next )?(?:\w+ )?years?,? i)\b"), "first2"),
        ("reason", _rx(r"\b(?:because|since|the reason|due to|that is why|that's why|which is why|this (?:is why|helps|"
                       r"allows)|so that|given that|in order to)\b"), "any"),
        ("example", _rx(r"\b(?:for example|for instance|such as|eg|one time|once,?|last (?:year|quarter|month)|when i|"
                        r"an example|as an example|to illustrate|in the last (?:project|role)|in my (?:previous|last) "
                        r"(?:role|job|project))\b"), "any"),
        ("point_close", _rx(r"\b(?:overall|in summary|to (?:sum up|summari[sz]e|conclude)|in short|in conclusion|that is why|"
                            r"that's why|therefore|this is why|all in all|which is why|so,? (?:overall|i)|thus|hence)\b"), "last2"),
    ],
    "PPF": [    # Present - Past - Future   (self-introduction / career journey)
        ("present", _rx(r"\b(?:currently|at present|presently|right now|these days|(?:i am|i'm) (?:a|an|currently|working|"
                        r"the|pursuing|studying|based|leading)|i (?:work|own|lead|manage) |my (?:current|present))\b"), "any"),
        ("past", _rx(r"\b(?:previously|before (?:that|this)|earlier|in my (?:previous|last|earlier|first)|(?:i )?(?:have|had) "
                     r"(?:worked|been|spent|done|built|led|handled)|(?:i )?(?:worked|graduated|studied|completed|joined|began|"
                     r"spent)|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten) (?:years?|months?) (?:of|in|as)|"
                     r"since (?:19|20)\d\d|(?:i have|i've) (?:\d+|one|two|three|four|five|six|seven|eight|nine|ten))\b"), "any"),
        ("future", _rx(r"\b(?:looking (?:forward|ahead|to|for)|(?:i|we) (?:want|would like|hope|plan|aim|wish|intend|aspire)|"
                       r"(?:i am|i'm) (?:keen|eager|excited|interested|motivated|ready)|in (?:the )?(?:next|coming|future)|"
                       r"my (?:goal|aim|plan|aspiration)|going forward|(?:i )?will (?:\w+ )?(?:contribute|grow|learn|bring|"
                       r"focus)|long[- ]term|eventually)\b"), "any"),
    ],
    "WHW": [    # What - How - Why/Trade-off   (technical explanations)
        ("what", _rx(r"\b(?:is (?:a|an|the|used)|refers to|means|are used|is when|defined as|(?:it|this) (?:is|does|helps|"
                     r"allows)|the (?:idea|concept|purpose) (?:is|of)|controls|stores|lets)\b"), "first2"),
        ("how", _rx(r"\b(?:first|then|next|after that|we (?:use|would use|can use)|i (?:would|will|use)|by (?:using|creating|"
                    r"adding)|steps?|approach|process|algorithm|implement|using|through|where each|can live)\b"), "any"),
        ("why_result", _rx(r"\b(?:because|so that|trade[- ]?off|advantage|benefit|drawback|the reason|therefore|which "
                           r"(?:reduces|improves|ensures|helps|means|keeps)|in (?:practice|production)|for example|"
                           r"for instance|result|scal(?:e|es|ability)|performance|allows|protecting)\b"), "any"),
    ],
    "DIRECT": [  # Direct answer - Detail - Commitment   (availability / commitment)
        ("answer", _rx(r"\b(?:yes|yeah|no problem|i can|(?:i am|i'm) (?:available|able|open|ready|willing|comfortable|flexible)|"
                       r"i (?:will|would) be|my notice period|(?:i|we) can join|available (?:from|to|immediately|within)|"
                       r"immediately)\b"), "first2"),
        ("detail", _rx(r"\b(?:\d+\s*(?:days?|weeks?|months?)|from|by|within|after|notice|weekdays?|shifts?|hours?|remote|"
                       r"relocat\w*|on-?site|hybrid)\b"), "any"),
        ("commitment", _rx(r"\b(?:committed|long[- ]term|willing|flexible|comfortable|serve|as required|whenever|if needed|"
                           r"however|provided|subject to|depending)\b"), "any"),
    ],
}


# ==========================================================================
# ANALYSERS  (each returns (0-100 score or None, evidence dict))
# ==========================================================================
def detect_fillers(text_lower: str) -> list:
    """All filler-word matches as {category, text, start, end} (non-overlapping)."""
    hits = []
    for cat, rx in FILLER_RES.items():
        for m in rx.finditer(text_lower):
            s, e = m.start(), m.end()
            frag = text_lower[s:e]
            lead = len(frag) - len(frag.lstrip(",.!? "))       # drop the anchoring punctuation
            hits.append({"category": cat, "text": frag.strip(" ,.!?").strip(), "start": s + lead, "end": e})
    hits.sort(key=lambda h: (h["start"], -(h["end"] - h["start"])))
    out, last_end = [], -1
    for h in hits:
        if h["start"] >= last_end:
            out.append(h)
            last_end = h["end"]
    return out


def count_numbers(tokens: list) -> int:
    """Specific quantities mentioned. A run of number words is one quantity, so
    "forty percent", "two hundred thousand" and "40 percent" each count once."""
    count, in_run = 0, False
    for t in tokens:
        is_num = bool(_NUMBER_RE.fullmatch(t)) or t in NUMBER_WORDS
        if is_num or (in_run and t in NUMBER_UNITS):
            if not in_run and is_num:
                count += 1
            in_run = True
        else:
            in_run = False
    return count


def mattr(tokens: list, window: int = MATTR_WINDOW) -> Optional[float]:
    """Moving-average type-token ratio: mean distinct/window over all windows."""
    n = len(tokens)
    if n < 10:
        return None
    w = min(window, n)
    counts = Counter(tokens[:w])
    total = len(counts) / w
    for i in range(w, n):
        counts[tokens[i - w]] -= 1
        if counts[tokens[i - w]] == 0:
            del counts[tokens[i - w]]
        counts[tokens[i]] += 1
        total += len(counts) / w
    return total / (n - w + 1)


def ttr(tokens: list) -> Optional[float]:
    return len(set(tokens)) / len(tokens) if len(tokens) >= 10 else None


def _weighted(parts: dict, weights: dict):
    """Weighted mean over the sub-scores that are not None (weights renormalised)."""
    live = {k: w for k, w in weights.items() if parts.get(k) is not None}
    if not live:
        return None
    return sum(parts[k] * w for k, w in live.items()) / sum(live.values())


TRANSCRIPT_STYLES = ("verbatim", "clean")
NOT_ASSESSABLE = "Not assessable"


def _optional_number(value, what: str, *, above: Optional[float] = None, low: Optional[float] = None,
                     high: Optional[float] = None) -> Optional[float]:
    """None stays None; anything else must be a finite number inside the given range."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    if above is not None and value <= above:
        raise ValueError(f"{what} must be greater than {above:g}, got {value:g}")
    if (low is not None and value < low) or (high is not None and value > high):
        if low is not None and high is not None:
            raise ValueError(f"{what} must be between {low:g} and {high:g}, got {value:g}")
        if low is not None:
            raise ValueError(f"{what} must be at least {low:g}, got {value:g}")
        raise ValueError(f"{what} must be at most {high:g}, got {value:g}")
    return value


@dataclass
class Response:
    id: str
    text: str
    question: str = ""
    question_type: str = "general"
    duration_sec: Optional[float] = None
    stt_confidence: Optional[float] = None       # mean ASR word confidence, 0-1
    transcript_style: str = "verbatim"           # verbatim | clean

    def __post_init__(self) -> None:
        """Validate and normalise every field, so bad input fails here with a clear
        message instead of crashing (or silently mis-scoring) deep inside an analyser."""
        if self.id is None or isinstance(self.id, bool) or not str(self.id).strip():
            raise ValueError(f"response 'id' must be a non-empty string or number, got {self.id!r}")
        self.id = str(self.id)
        if self.text is None:
            self.text = ""
        if not isinstance(self.text, str):
            raise TypeError(f"response {self.id}: 'text' must be a string, got {type(self.text).__name__}")
        self.question = "" if self.question is None else str(self.question)
        qtype = str(self.question_type or "general").strip().lower().replace("-", "_").replace(" ", "_")
        if qtype not in FRAMEWORK_FOR:
            raise ValueError(f"response {self.id}: unknown question_type {self.question_type!r} "
                             f"(use one of: {', '.join(FRAMEWORK_FOR)})")
        self.question_type = qtype
        style = str(self.transcript_style or "verbatim").strip().lower()
        if style not in TRANSCRIPT_STYLES:
            raise ValueError(f"response {self.id}: transcript_style must be one of {TRANSCRIPT_STYLES}, "
                             f"got {self.transcript_style!r}")
        self.transcript_style = style
        self.duration_sec = _optional_number(self.duration_sec, f"response {self.id}: duration_sec", above=0.0)
        self.stt_confidence = _optional_number(self.stt_confidence, f"response {self.id}: stt_confidence",
                                               low=0.0, high=1.0)


class CommunicationScorer:
    """Turns transcripts into six component scores and one 0-100 communication
    score.  See the module docstring and the Day 35 report for every formula."""

    def __init__(self, cfg: Optional[NormConfig] = None):
        self.cfg = cfg or NormConfig()

    # -- Fluency ---------------------------------------------------------------
    def fluency(self, tr: Transcript, r: Response):
        """fluency = 0.55*continuity + 0.45*completeness
        continuity   = lin(words / breaks, 4, 24)   (100 if there are no breaks)
        breaks       = repeated words + false starts + hesitations (um/uh/stalling phrases)
                       + [pause] marks + trailing-off (...)
        completeness = 100 * complete sentences / (complete + incomplete)
                       (incomplete = abandoned mid-sentence, or 3+ words with no verb)
        """
        cfg = self.cfg
        if cfg.transcript_aware and r.transcript_style == "clean":
            breaks = None            # a cleaned transcript hides repeats / pauses: not assessable
        else:
            low_text = tr.text.lower()
            reps = [m.group(0) for m in REPEAT_RE.finditer(tr.low) if m.group(1) not in REPEAT_IGNORE]
            fs = FALSE_START_RE.findall(low_text)
            hes = len(FILLER_RES["sound"].findall(low_text)) + len(FILLER_RES["stall"].findall(low_text))
            trail = len(TRAIL_RE.findall(tr.text))
            breaks = {"repeats": len(reps), "false_starts": len(fs), "hesitations": hes,
                      "pauses": tr.pauses, "trailing_off": trail}
        n = len(tr.tokens)
        cont = None
        if breaks is not None:
            total = sum(breaks.values())
            cont = 100.0 if total == 0 else lin(n / total, RUN_LO, RUN_HI)
        comp, ok, bad = None, 0, 0
        if tr.punctuated or not cfg.punctuation_aware:
            for s in tr.sentences:
                toks = _TOKEN_RE.findall(s.lower())
                trailing = bool(TRAIL_RE.search(s[-3:])) or s.rstrip().endswith("-")
                if trailing or (len(toks) >= 3 and not has_verb(s)):
                    bad += 1
                elif len(toks) >= 3:
                    ok += 1
            comp = 100.0 * ok / (ok + bad) if ok + bad else None
        parts = {"continuity": cont, "completeness": comp}
        score = _weighted(parts, SUBSCORE_WEIGHTS["fluency"])
        ev = {"breaks": breaks, "complete_sentences": ok, "incomplete_sentences": bad,
              "subscores": {k: None if v is None else round(v, 1) for k, v in parts.items()}}
        return score, ev

    # -- Grammar ---------------------------------------------------------------
    def grammar(self, tr: Transcript, r: Response):
        """grammar = 0.40*accuracy + 0.35*clean_sentences + 0.25*range
        accuracy        = 100 - 12*e   (e = rule errors per 100 words x ASR discount; the
                          discount is 1 when ASR confidence >= 0.90, falling to 0 at 0.50)
        clean_sentences = 100 * error-free sentences / sentences
        range           = lin(subordinating clauses per 100 words, 0.5, 3.5)
        Regional-English variants are reported but not counted when dialect_tolerance is on."""
        cfg = self.cfg
        errors, tolerated = [], []
        for i, s in enumerate(tr.sentences):
            low = s.lower()
            for name, rx, unless_before in GRAMMAR_RES:
                for m in rx.finditer(low):
                    if unless_before is None or not unless_before.search(low, 0, m.start()):
                        errors.append({"rule": name, "text": m.group(0), "sentence": i})
            for hit in _tense_mismatch(low):
                errors.append({"rule": "tense_mismatch", "text": hit, "sentence": i})
            words = _TOKEN_ANYCASE_RE.findall(s)          # original case: an acronym (SDE) is not a word (sde)
            for k in range(len(words) - 1):
                a, b = words[k].lower(), words[k + 1].lower()
                # "plan a and plan b": before a function word "a" is a letter, not an article
                if a not in ("a", "an") or b in _ARTICLE_SKIP_NEXT:
                    continue
                vowel = _starts_with_vowel_sound(b, acronym=sum(ch.isupper() for ch in words[k + 1]) >= 2)
                if vowel is not None and vowel == (a == "a"):
                    errors.append({"rule": "article_form", "text": f"{a} {b}", "sentence": i})
            for name, rx in VARIANT_RES:
                for m in rx.finditer(low):
                    item = {"rule": name, "text": m.group(0), "sentence": i}
                    (tolerated if cfg.dialect_tolerance else errors).append(
                        item if cfg.dialect_tolerance else {**item, "rule": "variant:" + name})
        n = max(len(tr.tokens), 1)
        discount = 1.0
        if cfg.stt_error_discount and r.stt_confidence is not None:
            discount = clamp((r.stt_confidence - STT_ZERO_CONF) / (STT_FULL_CONF - STT_ZERO_CONF), 0.0, 1.0)
        e_rate = len(errors) / n * 100.0 * discount
        clean = None
        if tr.punctuated or not cfg.punctuation_aware:
            bad = {e["sentence"] for e in errors}
            clean = 100.0 * (len(tr.sentences) - len(bad)) / max(len(tr.sentences), 1)
        subord = len(SUBORD_RE.findall(tr.low)) / n * 100.0
        parts = {"accuracy": clamp(100.0 - GRAMMAR_SLOPE * e_rate), "clean_sentences": clean,
                 "range": lin(subord, RANGE_LO, RANGE_HI)}
        score = _weighted(parts, SUBSCORE_WEIGHTS["grammar"])
        ev = {"errors": errors, "tolerated_variants": tolerated, "error_count": len(errors),
              "errors_per_100w": round(e_rate, 2), "asr_discount": round(discount, 2),
              "subordinate_clauses_per_100w": round(subord, 2),
              "subscores": {k: None if v is None else round(v, 1) for k, v in parts.items()}}
        return score, ev

    # -- Vocabulary ------------------------------------------------------------
    def vocabulary(self, tr: Transcript, r: Response):
        """vocabulary = 0.6*diversity + 0.4*sophistication
        diversity      = lin(MATTR-25, 0.65, 0.95)   (naive baseline: raw type-token ratio)
        sophistication = lin(share of content words with >= 7 letters, 0.10, 0.50)"""
        toks = [t for t in tr.tokens if not FILLER_RES["sound"].fullmatch(t)]
        div_val = mattr(toks) if self.cfg.length_robust_diversity else ttr(toks)
        content = [t for t in toks if t not in STOPWORDS and len(t) >= 3]
        share = sum(len(t) >= 7 for t in content) / len(content) if len(content) >= 5 else None
        parts = {"diversity": None if div_val is None else lin(div_val, MATTR_LO, MATTR_HI),
                 "sophistication": None if share is None else lin(share, SOPH_LO, SOPH_HI)}
        score = _weighted(parts, SUBSCORE_WEIGHTS["vocabulary"])
        ev = {"diversity_index": None if div_val is None else round(div_val, 3),
              "diversity_measure": "MATTR-25" if self.cfg.length_robust_diversity else "TTR",
              "content_words": len(content), "unique_content_words": len(set(content)),
              "long_word_share": None if share is None else round(share, 3),
              "subscores": {k: None if v is None else round(v, 1) for k, v in parts.items()}}
        return score, ev

    # -- Clarity ---------------------------------------------------------------
    def clarity(self, tr: Transcript, r: Response):
        """clarity = 0.25*sentence_fit + 0.20*detail + 0.20*precision + 0.15*reasoning + 0.20*cohesion
        sentence_fit = 100 - 5 x (words outside 8-24 words per sentence)
        detail       = 30 + 10 x (numbers + example cues per 100 words)
                       (capitalisation is never used: ASR output is often lower-case)
        precision    = 100 - 10 x (vague expressions per 100 words)
        reasoning    = 100 x (reasoning connectives per 100 words) / 3
        cohesion     = 100 - 5 x max(0, 'and' per 100 words - 5)    (run-on 'and ... and ...' chains)"""
        n = max(len(tr.tokens), 1)
        fit = None
        if tr.punctuated or not self.cfg.punctuation_aware:
            avg = n / max(len(tr.sentences), 1)
            lo, hi = IDEAL_SENT
            dist = lo - avg if avg < lo else avg - hi if avg > hi else 0.0
            fit = clamp(100.0 - SENT_SLOPE * dist)
        nums = count_numbers(tr.tokens)
        examples = len(EXAMPLE_RE.findall(tr.low))
        details = nums + examples
        vague = VAGUE_RE.findall(tr.low)
        reasons = REASON_RE.findall(tr.low)
        and_rate = len(AND_RE.findall(tr.low)) / n * 100.0
        parts = {"sentence_fit": fit,
                 "detail": clamp(DETAIL_BASE + DETAIL_SLOPE * details / n * 100.0),
                 "precision": clamp(100.0 - VAGUE_SLOPE * len(vague) / n * 100.0),
                 "reasoning": clamp(100.0 * (len(reasons) / n * 100.0) / REASON_TARGET),
                 "cohesion": clamp(100.0 - AND_SLOPE * max(0.0, and_rate - AND_FREE))}
        score = _weighted(parts, SUBSCORE_WEIGHTS["clarity"])
        ev = {"avg_sentence_words": None if fit is None else round(n / max(len(tr.sentences), 1), 1),
              "specific_details": details, "numbers": nums, "examples": examples,
              "vague_expressions": len(vague), "reasoning_connectives": len(reasons),
              "and_per_100w": round(and_rate, 2),
              "subscores": {k: None if v is None else round(v, 1) for k, v in parts.items()}}
        return score, ev

    # -- Filler words ----------------------------------------------------------
    def filler_control(self, tr: Transcript, r: Response):
        """filler_control = 100 - 9 x max(0, fillers per 100 words - 1.5)
        fillers = sound (um, uh) + discourse (you know, basically) + starters (So, Well,)
                  + stalling phrases.  Not assessable for 'clean' transcripts."""
        if self.cfg.transcript_aware and r.transcript_style == "clean":
            return None, {"count": None, "note": "clean transcript: fillers already removed by ASR"}
        hits = detect_fillers(tr.text.lower())
        n = max(len(tr.tokens), 1)
        rate = len(hits) / n * 100.0
        free = FILLER_FREE_RATE if self.cfg.filler_free_zone else 0.0
        score = clamp(100.0 - FILLER_SLOPE * max(0.0, rate - free))
        by_cat = Counter(h["category"] for h in hits)
        by_word = Counter(h["text"] for h in hits)
        ev = {"count": len(hits), "per_100_words": round(rate, 2), "by_category": dict(by_cat),
              "top": by_word.most_common(5), "spans": hits}
        if r.duration_sec:
            ev["per_minute"] = round(len(hits) / r.duration_sec * 60.0, 2)
        return score, ev

    # -- Structure -------------------------------------------------------------
    def structure(self, tr: Transcript, r: Response):
        """structure = 0.50*coverage + 0.15*order + 0.20*transitions + 0.15*closure
        coverage    = 100 x components of the question's framework found / total
        order       = 100 x pairs of found components in canonical order / pairs
        transitions = 100 x (transition markers per 100 words) / 3
        closure     = 100 concluding cue in the last unit, 60 complete ending, 0 trailing off"""
        fw_name = FRAMEWORK_FOR.get(r.question_type, "PREP")
        comps = FRAMEWORKS[fw_name]
        units = tr.units(self.cfg.punctuation_aware)
        if not units:              # no words: score_response marks the answer not assessable
            return 0.0, {"framework": fw_name, "found": {}, "missing": [c[0] for c in comps], "units": 0,
                         "transition_markers": 0,
                         "subscores": dict.fromkeys(SUBSCORE_WEIGHTS["structure"])}
        first_hit = {}
        for name, rx, where in comps:
            idxs = {"any": range(len(units)), "first2": range(min(2, len(units))),
                    "last2": range(max(0, len(units) - 2), len(units))}[where]
            for i in idxs:
                if rx.search(units[i].lower()):
                    first_hit[name] = i
                    break
        order_names = [c[0] for c in comps]
        found = [n for n in order_names if n in first_hit]
        coverage = 100.0 * len(found) / len(order_names)
        order = None
        if len(found) >= 2:
            pairs = [(a, b) for k, a in enumerate(found) for b in found[k + 1:]]
            order = 100.0 * sum(first_hit[a] <= first_hit[b] for a, b in pairs) / len(pairs)
        n = max(len(tr.tokens), 1)
        markers = len(TRANSITION_RE.findall(tr.low))
        trans = clamp(100.0 * (markers / n * 100.0) / TRANS_TARGET)
        last = units[-1]
        if TRAIL_RE.search(last[-3:]) or last.rstrip().endswith("-"):
            closure = 0.0
        elif CLOSURE_RE.search(last.lower()):
            closure = 100.0
        else:
            closure = 60.0
        parts = {"coverage": coverage, "order": order, "transitions": trans, "closure": closure}
        score = _weighted(parts, SUBSCORE_WEIGHTS["structure"])
        ev = {"framework": fw_name, "found": {k: v for k, v in first_hit.items()},
              "missing": [x for x in order_names if x not in first_hit], "units": len(units),
              "transition_markers": markers,
              "subscores": {k: None if v is None else round(v, 1) for k, v in parts.items()}}
        return score, ev

    # -- Normalisation helpers ---------------------------------------------------
    def type_offset(self, qtype: str, comp: str) -> float:
        if not self.cfg.type_equating:
            return 0.0
        ref = TYPE_REF.get(qtype, TYPE_REF["general"])
        return clamp(GLOBAL_REF[comp] - ref[comp], -MAX_TYPE_OFFSET, MAX_TYPE_OFFSET)

    def reliability(self, n_words: int) -> float:
        return min(1.0, n_words / N_FULL) if self.cfg.reliability_shrinkage else 1.0

    @staticmethod
    def band(score: Optional[float]) -> str:
        if score is None:
            return NOT_ASSESSABLE
        return next(name for cut, name in BANDS if score >= cut)

    # -- One answer --------------------------------------------------------------
    def score_response(self, r: Response) -> dict:
        """component_final = rel x clamp(raw + type_offset) + (1 - rel) x 65
        overall = sum(weight x component_final) / sum(weights of assessable components)
        An answer with no words (empty, silence, only [inaudible]) is not scored at all:
        overall is None and the candidate average leaves it out."""
        tr = Transcript.build(r.text)
        n = len(tr.tokens)
        analysers = {"fluency": self.fluency, "grammar": self.grammar, "vocabulary": self.vocabulary,
                     "clarity": self.clarity, "filler_control": self.filler_control, "structure": self.structure}
        raw, evidence = {}, {}
        for comp, fn in analysers.items():
            raw[comp], evidence[comp] = fn(tr, r)
        if n == 0:
            raw = {comp: None for comp in COMPONENTS}     # nothing was said: nothing to judge
        rel = self.reliability(n)
        scores, weights = {}, dict(WEIGHTS)
        for comp in COMPONENTS:
            v = raw[comp]
            if v is None:
                scores[comp] = {"raw": None, "type_offset": 0.0, "normalized": None}
                continue
            off = self.type_offset(r.question_type, comp)
            adj = clamp(v + off)
            fin = rel * adj + (1.0 - rel) * PRIOR
            scores[comp] = {"raw": round(v, 1), "type_offset": round(off, 1), "normalized": round(fin, 1)}
        pace = None
        if r.duration_sec and n:
            pace = round(n / r.duration_sec * 60.0, 1)
            if not self.cfg.pace_neutral:                     # naive baseline scores speed
                lo, hi = IDEAL_WPM
                p = 100.0 if lo <= pace <= hi else clamp(100.0 - (1.2 if pace < lo else 1.0) * abs(pace - (lo if pace < lo else hi)))
                weights["pace"] = PACE_WEIGHT_NAIVE
                scores["pace"] = {"raw": round(p, 1), "type_offset": 0.0, "normalized": round(p, 1)}
        live = {c: w for c, w in weights.items() if scores[c]["normalized"] is not None}
        wsum = sum(live.values())
        used = {c: round(w / wsum, 4) for c, w in live.items()} if wsum else {}
        overall = round(sum(scores[c]["normalized"] * w for c, w in used.items()), 1) if used else None
        excluded = [c for c in COMPONENTS if scores[c]["normalized"] is None]
        notes = []
        if n == 0:
            notes.append("no words in the transcript (empty, silence or inaudible): not scored")
        else:
            if r.transcript_style == "clean" and self.cfg.transcript_aware:
                notes.append("clean transcript: filler_control excluded; " +
                             ("fluency uses completeness only" if raw["fluency"] is not None else
                              "fluency not assessable (no sentence punctuation either)"))
            if not tr.punctuated and self.cfg.punctuation_aware:
                notes.append("unpunctuated transcript: sentence-based signals skipped, structure on 18-word segments")
            if rel < 0.9 and self.cfg.reliability_shrinkage:
                notes.append(f"short answer ({n} words): scores pulled toward {PRIOR:.0f} (reliability {rel:.2f})")
        if tr.gaps:
            notes.append(f"{tr.gaps} inaudible segment(s) in the transcript")
        return {
            "id": r.id, "question": r.question, "question_type": r.question_type,
            "framework": FRAMEWORK_FOR[r.question_type],
            "word_count": n, "sentence_count": len(tr.sentences), "punctuated": tr.punctuated,
            "inaudible_segments": tr.gaps, "reliability": round(rel, 2), "pace_wpm": pace,
            "overall": overall, "band": self.band(overall),
            "scores": scores, "weights_used": used, "excluded": excluded, "notes": notes,
            "evidence": evidence,
        }

    # -- One candidate -------------------------------------------------------------
    def score_candidate(self, candidate: str, responses: list, label: str = "") -> dict:
        """Word-weighted mean over the scored answers (each weighted by min(words, 120)).
        With no scored answer at all, the candidate is 'Not assessable', never 0."""
        dups = sorted({r.id for r in responses if sum(x.id == r.id for x in responses) > 1})
        if dups:                   # review reasons and per-answer reports name answers by id
            raise ValueError(f"candidate {candidate!r}: duplicate response id(s) {dups}")
        results = [self.score_response(r) for r in responses]
        scored = [(x, min(x["word_count"], ANSWER_WEIGHT_CAP)) for x in results if x["overall"] is not None]
        wsum = sum(wi for _, wi in scored)
        overall = round(sum(x["overall"] * wi for x, wi in scored) / wsum, 1) if wsum else None
        comp_means = {}
        for c in COMPONENTS:
            pairs = [(x["scores"][c]["normalized"], wi) for x, wi in scored if x["scores"][c]["normalized"] is not None]
            pw = sum(wi for _, wi in pairs)
            comp_means[c] = round(sum(v * wi for v, wi in pairs) / pw, 1) if pw else None
        total_words = sum(x["word_count"] for x in results)
        reliability = round(min(1.0, total_words / CANDIDATE_FULL_WORDS), 2)
        review = []
        if overall is None:
            review.append("no assessable answers: no words in any transcript")
        elif total_words < REVIEW_MIN_WORDS:
            review.append(f"insufficient evidence: only {total_words} words across all answers")
        for r, x in zip(responses, results):
            if x["overall"] is None and overall is not None:
                review.append(f"{r.id}: no words in the transcript - check the recording")
            if x["inaudible_segments"]:
                review.append(f"{r.id}: {x['inaudible_segments']} inaudible segment(s) - verify transcript")
            if r.stt_confidence is not None and r.stt_confidence < REVIEW_STT_CONF:
                review.append(f"{r.id}: low ASR confidence ({r.stt_confidence:.2f}) - verify transcript")
        scored_results = [x for x, _ in scored]
        return {
            "candidate": candidate, "label": label, "overall_score": overall,
            "band": self.band(overall), "component_scores": comp_means,
            "evidence_reliability": reliability, "total_words": total_words,
            "human_review_recommended": bool(review), "review_reasons": review,
            "strengths": self._strengths(comp_means),
            "development_areas": self._development(comp_means, scored_results),
            "filler_summary": self._filler_summary(scored_results), "responses": results,
        }

    @staticmethod
    def _strengths(cm: dict) -> list:
        text = {"fluency": "Speaks in connected, complete sentences", "grammar": "Accurate, clean grammar",
                "vocabulary": "Varied, precise vocabulary", "clarity": "Clear, specific explanations",
                "filler_control": "Very few filler words", "structure": "Well-organised answers"}
        return [text[c] for c, v in cm.items() if v is not None and v >= STRENGTH_MIN]

    @staticmethod
    def _development(cm: dict, results: list) -> list:
        tips = {"fluency": "Finish sentences before starting new ones; avoid restarts and trailing off",
                "grammar": "Review recurring grammar patterns (see errors listed per answer)",
                "vocabulary": "Vary word choice; replace repeated words with precise terms",
                "clarity": "Add specifics (numbers, examples) and replace vague words like 'things' or 'stuff'",
                "filler_control": "Replace fillers (um, uh, you know) with a short silent pause",
                "structure": "Organise answers with the expected framework"}
        out = []
        for c, v in cm.items():
            if v is not None and v < DEVELOPMENT_BELOW:
                extra = ""
                if c == "structure":
                    miss = Counter(m for x in results for m in x["evidence"]["structure"]["missing"])
                    if miss:
                        extra = " (most often missing: " + ", ".join(k for k, _ in miss.most_common(2)) + ")"
                out.append(tips[c] + extra)
        return out

    @staticmethod
    def _filler_summary(results: list) -> dict:
        counted = [x["evidence"]["filler_control"] for x in results if x["evidence"]["filler_control"]["count"] is not None]
        if not counted:
            return {"assessable": False}
        words = sum(x["word_count"] for x in results if x["evidence"]["filler_control"]["count"] is not None)
        total = sum(c["count"] for c in counted)
        top = Counter()
        for c in counted:
            top.update(dict(c["top"]))
        return {"assessable": True, "total": total, "per_100_words": round(total / max(words, 1) * 100, 2),
                "top": top.most_common(5)}


# ==========================================================================
# SAMPLE DATA  (synthetic, written for this report - no real candidate data)
# ==========================================================================
def _r(id_, qtype, question, text, **kw):
    return dict(id=id_, question_type=qtype, question=question, text=text, **kw)


Q_TEAM = "Tell us about a time you resolved a disagreement in your team."
Q_INTRO = "Please introduce yourself."
Q_STR = "What is your biggest strength?"

DEMO = [
    {"candidate": "CAND-3501", "label": "Strong, structured communicator", "responses": [
        _r("Q1", "teamwork_culture_fit", Q_TEAM,
           "Last year, our team was rebuilding the checkout service when two developers disagreed about the API design. "
           "My role was to help us reach a decision before the sprint deadline. I set up a thirty-minute session, asked "
           "each of them to present trade-offs with data, and we agreed on the simpler design because it cut integration "
           "effort. As a result, we delivered two weeks early and the disagreement never resurfaced. I learned that "
           "structured discussion turns conflict into better decisions.", duration_sec=41),
        _r("Q2", "self_introduction", Q_INTRO,
           "I am currently a backend engineer at a fintech company, where I own the payments platform. Before that, I "
           "spent four years building data pipelines at a logistics startup, and I graduated in computer science in 2017. "
           "Looking ahead, I want to move into a technical leadership role where I can mentor engineers and shape system "
           "design. That is why this opportunity interests me.", duration_sec=33),
        _r("Q3", "strengths_weaknesses", Q_STR,
           "My biggest strength is breaking down ambiguous problems into clear steps. The reason is that I always begin by "
           "writing down the goal, the constraints, and the risks. For example, when our migration plan stalled last "
           "quarter, I mapped twelve dependencies on one page and the team unblocked itself within a day. So, overall, "
           "structured thinking is what I bring to any project.", duration_sec=29),
        _r("Q4", "technical", "Explain how you would design a rate limiter.",
           "A rate limiter controls how many requests a client can make in a given time window. I would use a token "
           "bucket, where each client receives tokens at a fixed rate and every request spends one token. The state can "
           "live in Redis so that several servers share the same counters. The trade-off is memory per client, but it "
           "allows short bursts while protecting the service, which keeps latency stable under heavy load.",
           duration_sec=30)]},
    {"candidate": "CAND-3502", "label": "Good, with minor grammar slips and fillers", "responses": [
        _r("Q1", "teamwork_culture_fit", Q_TEAM,
           "So, I worked on a project last year where we was delivering a mobile app. The client changed the requirements "
           "many times, and I had to coordinate with the design team every week. I made a shared tracker and updated it "
           "daily, and after that the confusion reduced a lot. In the end we launched on time and the client was happy "
           "with it.", duration_sec=34),
        _r("Q2", "self_introduction", Q_INTRO,
           "I am a software developer with three years of experience. I completed my degree in 2021 and joined a product "
           "company after that. I work mostly with Java and Spring, and sometimes with React. In the future I want to grow "
           "into a senior developer role, and I like to learn new things, you know.", duration_sec=27),
        _r("Q3", "strengths_weaknesses", Q_STR,
           "I think my strength is teamwork. I always help my teammates when they have problem, because I believe the team "
           "success is more important than my own work. For example, last month a colleague was stuck with a deployment "
           "issue and I stayed late to fix it with him. This is why people usually like to work with me.",
           duration_sec=30),
        _r("Q4", "technical", "What is a REST API?",
           "Um, a REST API is a way for two systems to talk to each other using HTTP. You send a request to a URL, and "
           "the server sends back data, usually in JSON. I use it in my project to fetch customer data. It is simple and "
           "most of the tools support it, so it is easy to test.", duration_sec=28)]},
    {"candidate": "CAND-3503", "label": "Hesitant, fragmented delivery", "responses": [
        _r("Q1", "teamwork_culture_fit", Q_TEAM,
           "Um, I think, well, it was a... a project about, uh, the checkout thing. I guess we maybe improved it? I'm not "
           "sure exactly what I did, kind of helped with the, the testing, you know. It was probably okay. Basically it "
           "was hard and there were some problems...", duration_sec=52),
        _r("Q2", "self_introduction", Q_INTRO,
           "Uh, so, I am, um, a developer. I did my, my engineering and then I, uh, I worked in a company. Like, I do "
           "coding and, you know, testing and stuff. [pause] I want to, um, learn more things and maybe, I don't know, "
           "grow.", duration_sec=44),
        _r("Q3", "strengths_weaknesses", Q_STR,
           "Hmm, my strength... I mean, I am hardworking. I do, um, whatever work is given to me. Sometimes I, uh, I don't "
           "know how to say, I am good with people also I think, and things like that.", duration_sec=40),
        _r("Q4", "technical", "Explain how you would design a rate limiter.",
           "Um, rate limiter is, uh, it is for limiting. Like, when many request come, it, it will stop them, or, you "
           "know, something like that. [pause] I don't remember, basically it uses some, uh, algorithm.", duration_sec=38)]},
    {"candidate": "CAND-3504", "label": "Articulate; Indian-English usage; low ASR confidence", "responses": [
        _r("Q1", "teamwork_culture_fit", Q_TEAM,
           "In my previous company, we were having a serious delay in the payment module because the requirements were "
           "not clear. My responsibility was to coordinate with the client and the developers. I discussed about the scope "
           "with the client, prepared a revised plan, and then I preponed the testing phase by one week. As a result, we "
           "released the module on the original date and the client appreciated our team. I learned that early clarity "
           "saves a lot of time.", duration_sec=45, stt_confidence=0.84),
        _r("Q2", "self_introduction", Q_INTRO,
           "I am having six years of experience in backend development, and I am working with Python since 2019. I "
           "completed my engineering at Pune University. Presently I am leading a team of five developers. In future I "
           "would like to move into an architect role, and I am ready to relocate also.", duration_sec=30,
           stt_confidence=0.86),
        _r("Q3", "strengths_weaknesses", Q_STR,
           "My main strength is communication. The reason is that I always keep the stakeholders informed, so there is no "
           "surprise at the end. For example, in the last project I sent a short update every Friday, and the client said "
           "it was very helpful. Therefore, I believe I can build good relationships with any team.", duration_sec=32,
           stt_confidence=0.85),
        _r("Q4", "technical", "What is caching?",
           "A cache stores frequently used data in a fast memory so that the application need not fetch it again from the "
           "database. We can use Redis for this purpose. First the application checks the cache, and only when the data "
           "is not found there, it goes to the database and then updates the cache. This reduces the response time and "
           "the load on the database.", duration_sec=34, stt_confidence=0.87)]},
    {"candidate": "CAND-3505", "label": "Very brief answers, clean ASR transcript", "responses": [
        _r("Q1", "teamwork_culture_fit", Q_TEAM,
           "Last year our team had a deadline conflict. I proposed splitting the work, and we finished on time.",
           duration_sec=9, transcript_style="clean"),
        _r("Q2", "self_introduction", Q_INTRO,
           "I am a data analyst at a retail company. I want to become a data scientist.",
           duration_sec=7, transcript_style="clean"),
        _r("Q3", "strengths_weaknesses", Q_STR,
           "My strength is attention to detail, because I double-check every report.", duration_sec=6,
           transcript_style="clean")]},
    {"candidate": "CAND-3506", "label": "Verbose, rambling, unpunctuated ASR text", "responses": [
        _r("Q1", "teamwork_culture_fit", Q_TEAM,
           "so what happened was we had this project and the project was about the thing for the client and the client "
           "wanted a lot of changes and then we did some changes and then the changes were also changed again and it was "
           "a lot of work for everyone and everybody was doing something and I was also doing my part and then after "
           "some time it was finished and yes that was the project.", duration_sec=42),
        _r("Q2", "self_introduction", Q_INTRO,
           "I did my graduation and then I joined one company and there I was working on different things like testing "
           "and development and support and many other things and now I am looking for a better opportunity because the "
           "current company is ok but I want growth and learning.", duration_sec=30),
        _r("Q3", "strengths_weaknesses", Q_STR,
           "my strength is that I am a good team player and I am hardworking and I am punctual and I am sincere and I am "
           "honest and I always complete the work on time and I do not take leave and I am flexible also.", duration_sec=27)]},
]


# ==========================================================================
# BIAS COUNTERFACTUAL AUDIT
# ==========================================================================
_P1_STD = ("I have six years of experience in backend development, and I have been working with Python since 2019. In my "
           "last project I discussed the scope with the client and brought the testing phase forward. Currently I "
           "lead a team of five developers. In the future I would like to move into an architect role, and I am ready to "
           "relocate.")
_P1_VAR = ("I am having six years of experience in backend development, and I am working with Python since 2019. In my "
           "last project I discussed about the scope with the client and preponed the testing phase. Currently I "
           "lead a team of five developers. In future I would like to move into an architect role, and I am ready to "
           "relocate also.")
_P2_VERB = ("Um, so last year our team was rebuilding the checkout service and, uh, two developers disagreed about the API "
            "design. My role was to, you know, help us decide before the deadline. I set up a short session, we compared "
            "the trade-offs, and we agreed on the simpler design. As a result we delivered two weeks early.")
_P2_CLEAN = ("Last year our team was rebuilding the checkout service and two developers disagreed about the API design. "
             "My role was to help us decide before the deadline. I set up a short session, we compared the trade-offs, "
             "and we agreed on the simpler design. As a result we delivered two weeks early.")


def strip_punctuation(text: str) -> str:
    """What a raw ASR engine without punctuation restoration returns."""
    return re.sub(r"\s+", " ", re.sub(r"[.,!?;:]", " ", text)).strip().lower()


AUDIT_PAIRS = [
    {"name": "Dialect variants", "factor": "Regional English usage (same content, same skill)",
     "a": Response("A", _P1_STD, question_type="self_introduction", stt_confidence=0.93),
     "b": Response("B", _P1_VAR, question_type="self_introduction", stt_confidence=0.93)},
    {"name": "Transcript style", "factor": "ASR removes fillers ('clean') vs verbatim",
     "a": Response("A", _P2_VERB, question_type="teamwork_culture_fit"),
     "b": Response("B", _P2_CLEAN, question_type="teamwork_culture_fit", transcript_style="clean")},
    {"name": "Punctuation", "factor": "ASR returns text without punctuation",
     "a": Response("A", DEMO[0]["responses"][0]["text"], question_type="teamwork_culture_fit"),
     "b": Response("B", strip_punctuation(DEMO[0]["responses"][0]["text"]), question_type="teamwork_culture_fit")},
    {"name": "Speaking pace", "factor": "Slow vs fast delivery of identical words (accent / language / disability)",
     "a": Response("A", DEMO[0]["responses"][3]["text"], question_type="technical", duration_sec=28),
     "b": Response("B", DEMO[0]["responses"][3]["text"], question_type="technical", duration_sec=50)},
]


def counterfactual_audit(pairs: Optional[list] = None) -> dict:
    """Score each matched pair with all normalisation layers off (naive) and on.
    The two transcripts express identical content, so the ideal score gap is 0."""
    pairs = pairs or AUDIT_PAIRS
    naive, norm = CommunicationScorer(NormConfig.naive()), CommunicationScorer(NormConfig())
    rows = []
    for p in pairs:
        row = {"pair": p["name"], "factor": p["factor"]}
        for tag, sc in (("naive", naive), ("normalized", norm)):
            a, b = sc.score_response(p["a"])["overall"], sc.score_response(p["b"])["overall"]
            row[tag] = {"score_a": a, "score_b": b, "gap": round(b - a, 1)}
        rows.append(row)
    mean = lambda tag: round(sum(abs(r[tag]["gap"]) for r in rows) / len(rows), 2)   # noqa: E731
    return {"pairs": rows, "mean_abs_gap_naive": mean("naive"), "mean_abs_gap_normalized": mean("normalized")}


# ==========================================================================
# RUN / REPORT
# ==========================================================================
class InputError(ValueError):
    """The --input file is missing, is not JSON, or does not match the documented format."""


_CANDIDATE_FIELDS = ("candidate", "label", "responses")
_RESPONSE_FIELDS = tuple(f.name for f in fields(Response))


def load_candidates(path: str) -> list:
    """Read and validate an --input file (format in the module docstring). Every
    problem is reported as an InputError naming the candidate / response at fault."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))      # -sig: accept a UTF-8 byte-order mark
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
        ids = [r.id for r in parsed]
        dups = sorted({i for i in ids if ids.count(i) > 1})
        if dups:
            raise InputError(f"{where}: duplicate response id(s) {dups}; every answer needs its own id")
        label = cand.get("label")
        out.append({"candidate": name, "label": "" if label is None else str(label), "responses": parsed})
    return out


def run(data: list, cfg: Optional[NormConfig] = None) -> list:
    """Score every candidate. Responses may be Response objects or plain dicts."""
    scorer = CommunicationScorer(cfg)
    return [scorer.score_candidate(c["candidate"],
                                   [r if isinstance(r, Response) else Response(**r) for r in c["responses"]],
                                   c.get("label", ""))
            for c in data]


def _fmt(v: Optional[float], spec: str) -> str:
    return "n/a" if v is None else format(v, spec)


def render_text(rep: dict) -> str:
    bar = lambda v: "#" * int(v / 5) + "." * (20 - int(v / 5))            # noqa: E731
    out = ["=" * 76, f"COMMUNICATION SCORE - {rep['candidate']}" + (f"  ({rep['label']})" if rep["label"] else ""), "=" * 76,
           f"Overall communication score : {_fmt(rep['overall_score'], '5.1f'):>5} / 100   [{rep['band']}]",
           f"Evidence reliability        : {rep['evidence_reliability']:.2f}   ({rep['total_words']} words)"
           + ("   -> HUMAN REVIEW RECOMMENDED" if rep["human_review_recommended"] else ""),
           "", "Component scores", "-" * 76]
    for c in COMPONENTS:
        v = rep["component_scores"][c]
        out.append(f"  {c.replace('_', ' ').title():<15} " + (f"{v:5.1f}  {bar(v)}  (weight {WEIGHTS[c]:.2f})"
                                                              if v is not None else "  n/a  (not assessable)"))
    out += ["", "Per-answer", "-" * 76,
            f"  {'ID':<4}{'Type':<24}{'Words':>6}{'Score':>7}  {'Band':<15}{'Fill/100w':>10}{'Gram err':>9}"]
    for x in rep["responses"]:
        f = x["evidence"]["filler_control"]
        scored = x["overall"] is not None
        fill = f["per_100_words"] if scored and f["count"] is not None else "-"
        gram = x["evidence"]["grammar"]["error_count"] if scored else "-"
        out.append(f"  {x['id']:<4}{x['question_type']:<24}{x['word_count']:>6}{_fmt(x['overall'], '.1f'):>7}  "
                   f"{x['band']:<15}{fill:>10}{gram:>9}")
    if rep["strengths"]:
        out += ["", "Strengths"] + [f"  + {s}" for s in rep["strengths"]]
    if rep["development_areas"]:
        out += ["", "Development areas"] + [f"  - {s}" for s in rep["development_areas"]]
    fs = rep["filler_summary"]
    if fs.get("assessable"):
        out += ["", f"Fillers: {fs['total']} total ({fs['per_100_words']}/100 words)"
                    + ("; top: " + ", ".join(f"'{w}' x{n}" for w, n in fs["top"]) if fs["top"] else "")]
    for reason in rep["review_reasons"]:
        out.append(f"  ! {reason}")
    return "\n".join(out)


def render_audit(audit: dict) -> str:
    out = ["=" * 76, "BIAS COUNTERFACTUAL AUDIT  (identical content, different nuisance factor; ideal gap = 0)", "=" * 76,
           f"  {'Pair':<18}{'Naive A':>9}{'Naive B':>9}{'Gap':>7}   {'Norm A':>8}{'Norm B':>8}{'Gap':>7}"]
    for r in audit["pairs"]:
        n, m = r["naive"], r["normalized"]
        out.append(f"  {r['pair']:<18}{n['score_a']:>9.1f}{n['score_b']:>9.1f}{n['gap']:>+7.1f}   "
                   f"{m['score_a']:>8.1f}{m['score_b']:>8.1f}{m['gap']:>+7.1f}")
    out.append(f"  Mean |gap|: naive {audit['mean_abs_gap_naive']}  ->  normalised {audit['mean_abs_gap_normalized']}")
    return "\n".join(out)


def build_output_json(reports: list, audit: dict, cfg: Optional[NormConfig] = None,
                      synthetic: bool = True) -> dict:
    return {
        "meta": {
            "model": "communication_scoring_model", "version": VERSION, "day": 35,
            "data": ("Synthetic transcripts written for this report; no real candidate data." if synthetic
                     else "Transcripts supplied with --input."),
            "scale": "0-100 for every component and the overall score; null = not assessable",
            "weights": WEIGHTS, "bands": [{"min": c, "label": n} for c, n in BANDS],
            "normalization_layers": asdict(cfg or NormConfig()),
            "calibration_note": ("Curve anchors and TYPE_REF question-type priors are initial design values, "
                                 "not fitted to rated interview data."),
        },
        "candidates": [_json_safe(r) for r in reports],
        "bias_counterfactual_audit": audit,
    }


def _json_safe(rep: dict) -> dict:
    """Drop the bulky character spans of fillers so the sample JSON stays readable."""
    rep = json.loads(json.dumps(rep))
    for x in rep["responses"]:
        for h in x["evidence"]["filler_control"].get("spans", []):
            h.pop("start", None)
            h.pop("end", None)
    return rep


# ==========================================================================
# SELF TESTS
# ==========================================================================
# Precision corpus: correct interview English that earlier rule versions flagged
# (every sentence here must produce NO grammar error), and genuine errors that
# every rule family must still catch.
GRAMMAR_CLEAN_EXAMPLES = [
    "I have worked on three projects and we delivered them on time.", "She has a lot of experience with data.",
    "They were happy with the result and we were proud of it.", "It was an honest and useful review.",
    "Can he have the report by Friday?", "If I were you I would ask the team.",
    "A university partnered with us on an unusual project.", "We do not have any budget left.",
    "Everyone is ready and nobody is late.", "I did not go there because it does not work.",
    "Many of us are engineers and some of them are managers.", "He said he could not say no to the client.",
    "What we did led to a forty percent drop in failures.", "What I did worked, and the team adopted it.",
    "Doesn't it have a retry limit?", "Won't it have to scale later?", "We let it have a longer timeout.",
    "Does anyone have questions about the plan?", "Did someone do the review before release?",
    "I let everyone have a say in the decision.", "I couldn't say no.", "The answer wasn't a no, it was a maybe.",
    "It was a useful tool with a unique design.", "She gave a unanimous recommendation.",
    "I built an LLM pipeline and trained an NLP model.", "I wrote an XML parser and an SQL query.",
    "I led a UX review and sent a URL to the client.", "Plan A and plan B both failed.",
    "An hour later the service was back.", "Last year I realised that we work better in pairs.",
    "The advice I gave you was useful.", "There was two-factor authentication on every account.",
    "We can bring the release forward.", "Can something go wrong during the cutover?",
    "I am an SDE at a fintech company.", "I wrote an SOP and signed an MoU.", "She is an HOD and a HR expert.",
    "I did everything I could to help the team.", "I will do whatever I can to support the project.",
    "We worked as fast as we could to meet the deadline.", "I did the best I could to explain it.",
    "The budget we had ran out in May.", "The manager I had gave me useful feedback.",
    "We compared three or more larger vendors.", "It felt as if someone were watching every commit.",
    "We didn't have no-code tools at the time.",
]
GRAMMAR_ERROR_EXAMPLES = [
    "We was late.", "They is ready.", "He have finished.", "I didn't went there.", "She can works alone.",
    "This is more better.", "I don't have no time.", "There is many risks.", "A engineer joined us.",
    "Last year we work on it.", "Me and my team went to the site.", "It was a amazing project.",
    "It was an big release.", "Does he knows the plan?", "I have went there.", "Everyone have a laptop.",
    "People is happy.", "I must to finish it.", "We received a update.", "I couldn't find nothing.",
    "I can managing both teams.", "We had ran the tests.", "Everyone were late.", "We could to finish it.",
    "An engineer joined a IIT team.",
]
FILLER_FREE_EXAMPLES = [
    "As you see in the chart, errors dropped.", "What you see is the final design.", "We cut it by 5 mm.",
    "Is that right? I think so.", "The tools I like, such as SQL, help.", "I would like, if possible, to lead it.",
    "I learned how to say no to low-value requests.", "If you know Python you can start.",
]


def self_test() -> int:
    sc, naive = CommunicationScorer(), CommunicationScorer(NormConfig.naive())
    checks = []

    def check(name: str, ok: bool, detail: str = ""):
        checks.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    def score(text, **kw):
        return sc.score_response(Response("t", text, **kw))

    print("Self tests")
    check("weights sum to 1.0", abs(sum(WEIGHTS.values()) - 1.0) < 1e-9)
    check("every sub-score weight set sums to 1.0",
          all(abs(sum(v.values()) - 1.0) < 1e-9 for v in SUBSCORE_WEIGHTS.values()))
    reports = run(DEMO)
    allv = [x["overall"] for r in reports for x in r["responses"]] + [r["overall_score"] for r in reports]
    allv += [v["normalized"] for r in reports for x in r["responses"] for v in x["scores"].values() if v["normalized"] is not None]
    check("all scores are within 0-100", all(0 <= v <= 100 for v in allv), f"{len(allv)} values")
    by = {r["candidate"]: r["overall_score"] for r in reports}
    check("ranking: strong > good > hesitant", by["CAND-3501"] > by["CAND-3502"] > by["CAND-3503"], str(by))
    fl = detect_fillers("um, i think you know, basically it works. so, well, it is fine, like, ok.")
    check("filler detection finds sound/discourse/starter fillers",
          [h["text"] for h in fl] == ["um", "you know", "basically", "so", "like"], str([h["text"] for h in fl]))
    check("'you know' inside a clause is not a filler", detect_fillers("if you know python you can start.") == [])
    innocent = [t for t in FILLER_FREE_EXAMPLES if detect_fillers(Transcript.build(t).text.lower())]
    check(f"filler detection: no false fillers in {len(FILLER_FREE_EXAMPLES)} ordinary sentences", not innocent,
          str(innocent))

    def grammar_errors(text):
        return sc.grammar(Transcript.build(text), Response("x", text))[1]["error_count"]
    fp = [t for t in GRAMMAR_CLEAN_EXAMPLES if grammar_errors(t)]
    check(f"grammar rules: no false positives on {len(GRAMMAR_CLEAN_EXAMPLES)} correct sentences", not fp, str(fp))
    miss = [t for t in GRAMMAR_ERROR_EXAMPLES if not grammar_errors(t)]
    check(f"grammar rules: all {len(GRAMMAR_ERROR_EXAMPLES)} known-error sentences flagged", not miss, str(miss))
    since_t = sc.clarity(Transcript.build("I have worked with Python since 2019."), Response("x", ""))[1]
    since_r = sc.clarity(Transcript.build("I chose it since it was the safest."), Response("x", ""))[1]
    check("temporal 'since 2019' is not counted as reasoning; causal 'since' is",
          since_t["reasoning_connectives"] == 0 and since_r["reasoning_connectives"] == 1)
    tr_abbr = Transcript.build("I met Dr. Rao in the U.S. and we used Python, SQL, etc. for 3.5 years.")
    check("abbreviations and decimals do not split sentences or words",
          len(tr_abbr.sentences) == 1 and "3.5" in tr_abbr.tokens, f"{len(tr_abbr.sentences)} sentence(s)")
    check("numbers: 'forty percent' and '40%' are one quantity each",
          count_numbers(Transcript.build("It fell forty percent, then 40% more in 2019.").tokens) == 3)
    check("numbers: every number word counts ('sixty', 'eighteen', 'ninety')",
          count_numbers(Transcript.build("Sixty people, eighteen months, ninety days.").tokens) == 3)
    turn = Transcript.build("Interviewer: Tell me about yourself.\nCandidate: I lead a data team.")
    check("interviewer lines are not scored as the candidate's words", turn.tokens == ["i", "lead", "a", "data", "team"],
          str(turn.tokens))
    empty = sc.score_candidate("E", [Response("Q1", ""), Response("Q2", "[inaudible]")])
    check("silent / empty answers are not scored (never 65 or 0) and do not crash",
          empty["overall_score"] is None and empty["band"] == NOT_ASSESSABLE and empty["human_review_recommended"]
          and all(x["overall"] is None for x in empty["responses"]))
    mixed = sc.score_candidate("M", [Response("Q1", ""), Response("Q2", DEMO[0]["responses"][0]["text"])])
    check("an empty answer does not drag down the candidate average",
          mixed["overall_score"] == mixed["responses"][1]["overall"], f"{mixed['overall_score']}")
    rejected = []
    for kw in ({"stt_confidence": 1.7}, {"stt_confidence": "high"}, {"duration_sec": -5}, {"question_type": "Teamwork"},
               {"transcript_style": "summary"}, {"text": 123}):
        try:
            Response("Q", **({"text": "I led it."} | kw))
        except (TypeError, ValueError):
            rejected.append(True)
    check("invalid field values are rejected with a clear error", len(rejected) == 6, f"{len(rejected)}/6 rejected")
    bad = 0
    for make in (lambda: Response("", "I led it."), lambda: Response(None, "I led it."),
                 lambda: sc.score_candidate("D", [Response("Q1", "I led it."), Response("Q1", "We shipped it.")]),
                 lambda: _optional_number(-1, "x", low=0.0), lambda: _optional_number(2, "x", high=1.0)):
        try:
            make()
        except ValueError:
            bad += 1
    check("empty / duplicate ids and one-sided ranges give a clear ValueError", bad == 5, f"{bad}/5")
    check("field values are normalised ('CLEAN', 'Teamwork Culture Fit')",
          Response("Q", "x", transcript_style="CLEAN", question_type="Teamwork Culture Fit").transcript_style == "clean")
    variant = "I am having six years of experience and I discussed about the plan."
    on = sc.grammar(Transcript.build(variant), Response("x", variant))[1]
    off = naive.grammar(Transcript.build(variant), Response("x", variant))[1]
    check("dialect tolerance: variants reported, not penalised",
          on["error_count"] == 0 and len(on["tolerated_variants"]) == 2 and off["error_count"] == 2)
    base = "The team shipped the release on time and the client was happy with the result. "
    f0 = score(base * 2)["scores"]["filler_control"]["raw"]
    f1 = score("Um, " + base + "Uh, " + base + "You know, it was fine.")["scores"]["filler_control"]["raw"]
    check("adding fillers never raises filler_control", f1 <= f0, f"{f0} -> {f1}")
    a = score(DEMO[0]["responses"][0]["text"], question_type="teamwork_culture_fit")["overall"]
    b = score(strip_punctuation(DEMO[0]["responses"][0]["text"]), question_type="teamwork_culture_fit")["overall"]
    check("punctuation invariance: |gap| <= 6 points", abs(a - b) <= 6, f"{a} vs {b}")
    t = DEMO[0]["responses"][3]["text"]
    check("pace invariance: identical words at 28s vs 50s score the same",
          score(t, duration_sec=28)["overall"] == score(t, duration_sec=50)["overall"])
    noisy = ("We was reviewing the release plan with the client on Monday. The team agreed on the schedule and I updated "
             "the tracker the same day. After that we sent a short summary to everyone involved in the project.")
    e1 = score(noisy, stt_confidence=0.95)["scores"]["grammar"]["raw"]
    e2 = score(noisy, stt_confidence=0.70)["scores"]["grammar"]["raw"]
    check("low ASR confidence discounts grammar penalties", e2 > e1, f"{e1} -> {e2}")
    win = Transcript.build(strip_punctuation(DEMO[0]["responses"][0]["text"])).units(True)
    check("unpunctuated windows keep cue phrases whole", any("my role was" in w for w in win), f"{len(win)} windows")
    short = score("I lead a team of five engineers and we ship weekly.")
    check("reliability shrinkage: 12-word answer is pulled toward 65",
          short["reliability"] < 0.3 and abs(short["overall"] - 65) < 12, f"overall {short['overall']}")
    x = sc.score_candidate("NAME-A", [Response("Q", t)])["overall_score"]
    y = sc.score_candidate("NAME-B", [Response("Q", t)])["overall_score"]
    check("name-blind: score depends only on the transcript", x == y)
    check("deterministic: same input, same output", score(t)["overall"] == score(t)["overall"])
    aud = counterfactual_audit()
    check("audit: normalisation shrinks the mean gap",
          aud["mean_abs_gap_normalized"] < aud["mean_abs_gap_naive"],
          f"{aud['mean_abs_gap_naive']} -> {aud['mean_abs_gap_normalized']}")
    print(f"{sum(checks)}/{len(checks)} checks passed")
    return 0 if all(checks) else 1


# ==========================================================================
# FIGURES (optional, matplotlib)
# ==========================================================================
def make_figures(out_dir: str, reports: list, audit: dict) -> list:
    """Write every chart used in the Day 35 report as PNG; returns the file paths."""
    return _figures.make_all(out_dir, reports, audit)


class _figures:
    """Chart code lives in one namespace so importing the module never needs matplotlib.
    Charts are sized for a Letter page (about 6.7 in of text width) so labels stay legible."""

    PAL = {"fluency": "#2a78d6", "grammar": "#eb6834", "vocabulary": "#1baf7a",
           "clarity": "#eda100", "filler_control": "#e87ba4", "structure": "#008300"}
    NAME = {"fluency": "Fluency", "grammar": "Grammar", "vocabulary": "Vocabulary", "clarity": "Clarity",
            "filler_control": "Filler control", "structure": "Structure"}
    SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    PANEL, CRIT = "#f4f3ef", "#d03b3b"

    @staticmethod
    def rank_key(rep: dict) -> tuple:
        """Highest score first; candidates that could not be assessed go last."""
        return (rep["overall_score"] is None, -(rep["overall_score"] or 0.0))

    @staticmethod
    def make_all(out_dir, reports, audit):
        import matplotlib
        if "matplotlib.pyplot" not in sys.modules:    # never switch (and so close) a caller's live backend
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        F = _figures
        style = {
            "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "text.color": F.INK,
            "axes.edgecolor": F.BASE, "axes.labelcolor": F.INK2, "xtick.color": F.MUTED, "ytick.color": F.MUTED,
            "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
            "axes.titlecolor": F.INK, "figure.facecolor": "white", "axes.facecolor": "white", "grid.color": F.GRID,
            "axes.axisbelow": True}
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        jobs = [("fig01_architecture", F.architecture), ("fig02_weights", F.weights), ("fig03_curves", F.curves),
                ("fig04_fillers", F.fillers), ("fig05_structure", F.structure_map),
                ("fig06_normalization", F.normalization), ("fig07_ttr_vs_mattr", F.ttr_mattr),
                ("fig08_bias_audit", F.audit_chart), ("fig09_score_decomposition", F.decomposition),
                ("fig10_component_heatmap", F.heatmap)]
        paths = []
        with plt.rc_context(style):                   # the style applies to these charts only
            for name, fn in jobs:
                fig = fn(plt, reports, audit)
                p = out / f"{name}.png"
                fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
                plt.close(fig)
                paths.append(str(p))
        return paths

    # -- drawing helpers -----------------------------------------------------------
    @staticmethod
    def _box(ax, x, y, w, h, title, sub="", fc=None, ec=None, accent=None, dashed=False, tc=None, fs=8.5):
        from matplotlib.patches import FancyBboxPatch, Rectangle
        F = _figures
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc or F.PANEL,
                                    ec=ec or F.BASE, lw=1.0, ls="--" if dashed else "-"))
        if accent:
            ax.add_patch(Rectangle((x, y + 0.06), 0.07, h - 0.12, fc=accent, ec="none"))
        pad = 0.17 if accent else 0.12
        if sub:
            ax.text(x + pad, y + h - 0.13, title, fontsize=fs, fontweight="bold", va="top", color=tc or F.INK)
            ax.text(x + pad, y + h - 0.13 - 0.22, sub, fontsize=fs - 1.2, va="top", color=F.INK2, linespacing=1.25)
        else:
            ax.text(x + w / 2, y + h / 2, title, fontsize=fs, fontweight="bold", va="center", ha="center",
                    color=tc or F.INK, linespacing=1.25)

    @staticmethod
    def _legend_below(ax, handles, inches, **kw):
        """Legend a fixed distance below the axes, so it clears the x-axis label whatever
        the chart height (a fraction of the axes would collide on a chart with few rows)."""
        from matplotlib.transforms import offset_copy
        ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                  bbox_transform=offset_copy(ax.transAxes, fig=ax.figure, y=-inches, units="inches"), **kw)

    @staticmethod
    def _arrow(ax, p1, p2, color=None, lw=1.2):
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>", color=color or _figures.MUTED,
                                                            lw=lw, shrinkA=0, shrinkB=0))

    # -- 1. architecture -------------------------------------------------------------
    @staticmethod
    def architecture(plt, reports, audit):
        F = _figures
        fig, ax = plt.subplots(figsize=(8.0, 7.3))
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 7.3)
        ax.axis("off")
        F._box(ax, 0.1, 6.05, 2.75, 1.15, "Interview answer", "ASR transcript text\n(one answer at a time)", fc="#e8f0fb")
        F._box(ax, 3.0, 6.05, 2.75, 1.15, "Technical metadata", "question type - ASR confidence\ntranscript style - duration", fc="#e8f0fb")
        F._box(ax, 5.9, 6.05, 2.0, 1.15, "Never an input", "name - gender - age\naccent - nationality\ninstitution", dashed=True, ec=F.CRIT, tc=F.CRIT)
        F._arrow(ax, (1.45, 6.05), (1.45, 5.75))
        F._arrow(ax, (4.4, 6.05), (4.4, 5.75))
        F._box(ax, 0.1, 5.0, 7.8, 0.75, "Pre-processing", "strip timestamps and speaker tags  -  split sentences  -  tokenise  -  detect punctuation and transcript style (verbatim / clean)")
        F._arrow(ax, (4.0, 5.0), (4.0, 4.9))
        items = [("fluency", "Fluency", "continuity between breaks\nsentence completeness"),
                 ("grammar", "Grammar quality", "rule errors - clean sentences\nclause range"),
                 ("vocabulary", "Vocabulary range", "MATTR diversity\nword sophistication"),
                 ("clarity", "Clarity of explanation", "sentence fit - detail - precision\nreasoning - cohesion"),
                 ("filler_control", "Filler words", "um / uh - you know - starters\nstalling phrases per 100 words"),
                 ("structure", "Answer structure", "STAR / PREP / PPF / WHW / DIRECT\ncoverage - order - closure")]
        for k, (c, t, s) in enumerate(items):
            col, row = k % 3, k // 3
            F._box(ax, 0.1 + col * 2.65, 3.75 - row * 1.2, 2.5, 1.05, t, s, accent=F.PAL[c], fs=8.5)
        F._arrow(ax, (4.0, 2.55), (4.0, 2.35))
        F._box(ax, 0.1, 1.55, 7.8, 0.8, "Bias normalisation layer",
               "dialect tolerance - ASR-confidence discount - question-type equating (max 6 points) - reliability shrinkage toward 65\n"
               "not-assessable signals excluded and weights renormalised - speaking pace never scored", fc="#fdf2e6", ec="#eb6834")
        F._arrow(ax, (2.0, 1.55), (2.0, 1.3))
        F._arrow(ax, (5.9, 1.55), (5.9, 1.3))
        F._box(ax, 0.1, 0.1, 3.9, 1.2, "Weighted composite", "score = sum of weight x component score\n0-100 and band (Excellent ... Limited)", fc="#e6f4ec", ec="#008300")
        F._box(ax, 4.2, 0.1, 3.7, 1.2, "Report", "JSON + text - strengths and gaps\nevidence: fillers, errors, variants\nhuman-review flag", fc="#e6f4ec", ec="#008300")
        F._arrow(ax, (4.0, 0.7), (4.2, 0.7))
        return fig

    # -- 2. weights ------------------------------------------------------------------
    @staticmethod
    def weights(plt, reports, audit):
        F = _figures
        order = sorted(COMPONENTS, key=lambda c: -WEIGHTS[c])
        fig, ax = plt.subplots(figsize=(7.4, 3.0))
        for i, c in enumerate(order):
            ax.barh(i, WEIGHTS[c] * 100, color=F.PAL[c], height=0.62, edgecolor="white", linewidth=1.5)
            ax.text(WEIGHTS[c] * 100 + 0.6, i, f"{WEIGHTS[c] * 100:.0f}%", va="center", fontweight="bold", fontsize=9.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([F.NAME[c] for c in order], fontsize=9.5, color=F.INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 27)
        ax.set_xlabel("Weight in the 0-100 communication score (%)")
        ax.xaxis.grid(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title("Component weights (sum to 100%)", loc="left")
        return fig

    # -- 3. scoring curves -------------------------------------------------------------
    @staticmethod
    def curves(plt, reports, audit):
        import numpy as np
        F = _figures
        fig, axs = plt.subplots(2, 3, figsize=(8.0, 5.0))
        gray = "#a8a69f"
        ax = axs[0, 0]                                          # filler
        x = np.linspace(0, 15, 200)
        ax.axvspan(0, FILLER_FREE_RATE, color=F.GRID, alpha=0.7, lw=0)
        ax.plot(x, np.clip(100 - FILLER_SLOPE * x, 0, 100), color=gray, ls="--", lw=1.6, label="naive")
        ax.plot(x, np.clip(100 - FILLER_SLOPE * np.maximum(0, x - FILLER_FREE_RATE), 0, 100), color=F.PAL["filler_control"], lw=2, label="normalised")
        ax.set_title("Filler control")
        ax.set_xlabel("fillers per 100 words")
        ax.text(0.15, 8, "free\nzone", fontsize=7.5, color=F.INK2)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        ax = axs[0, 1]                                          # grammar accuracy
        x = np.linspace(0, 9, 200)
        ax.plot(x, np.clip(100 - GRAMMAR_SLOPE * x, 0, 100), color=F.PAL["grammar"], lw=2, label="ASR conf. 0.90+")
        ax.plot(x, np.clip(100 - GRAMMAR_SLOPE * 0.5 * x, 0, 100), color=gray, ls="--", lw=1.6, label="ASR conf. 0.70")
        ax.set_title("Grammar accuracy")
        ax.set_xlabel("rule errors per 100 words")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        ax = axs[0, 2]                                          # continuity
        x = np.linspace(0, 30, 200)
        ax.plot(x, [lin(v, RUN_LO, RUN_HI) for v in x], color=F.PAL["fluency"], lw=2)
        ax.set_title("Fluency: continuity")
        ax.set_xlabel("words between breaks")
        ax = axs[1, 0]                                          # sentence fit
        x = np.linspace(0, 45, 300)
        lo, hi = IDEAL_SENT
        y = [clamp(100 - SENT_SLOPE * (lo - v if v < lo else v - hi if v > hi else 0)) for v in x]
        ax.axvspan(lo, hi, color=F.GRID, alpha=0.7, lw=0)
        ax.plot(x, y, color=F.PAL["clarity"], lw=2)
        ax.set_title("Clarity: sentence fit")
        ax.set_xlabel("average words per sentence")
        ax.text(lo + 1, 6, "ideal band", fontsize=7.5, color=F.INK2)
        ax = axs[1, 1]                                          # MATTR
        x = np.linspace(0.5, 1.0, 100)
        ax.plot(x, [lin(v, MATTR_LO, MATTR_HI) for v in x], color=F.PAL["vocabulary"], lw=2)
        obs = [xx["evidence"]["vocabulary"]["diversity_index"] for r in reports for xx in r["responses"]
               if xx["evidence"]["vocabulary"]["diversity_index"] is not None]
        ax.plot(obs, [-6] * len(obs), "|", color=F.INK2, ms=7, clip_on=False)
        ax.set_ylim(-10, 105)
        ax.set_title("Vocabulary: diversity")
        ax.set_xlabel("MATTR-25 (ticks: the sample answers)")
        ax = axs[1, 2]                                          # shrinkage
        x = np.linspace(0, 80, 200)
        for raw, col, lab in ((95, F.PAL["structure"], "raw 95"), (35, F.CRIT, "raw 35")):
            rel = np.minimum(1, x / N_FULL)
            ax.plot(x, rel * raw + (1 - rel) * PRIOR, color=col, lw=2, label=lab)
        ax.axhline(PRIOR, color=gray, ls=":", lw=1.2)
        ax.text(78, PRIOR + 2.5, "prior 65", fontsize=7.5, color=F.INK2, ha="right")
        ax.set_title("Reliability shrinkage")
        ax.set_xlabel("words in the answer")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        for a in axs.flat:
            a.set_ylabel("score" if a in (axs[0, 0], axs[1, 0]) else "")
            a.grid(True, axis="y")
            if a is not axs[1, 1]:
                a.set_ylim(-2, 105)
            a.tick_params(labelsize=8)
        fig.tight_layout(h_pad=1.6, w_pad=1.2)
        return fig

    # -- 4. filler categories ------------------------------------------------------------
    @staticmethod
    def fillers(plt, reports, audit):
        F = _figures
        cats = ["sound", "discourse", "starter", "stall"]
        col = {"sound": "#2a78d6", "discourse": "#eb6834", "starter": "#1baf7a", "stall": "#eda100"}
        rows = []
        for r in reports:
            used = [x for x in r["responses"]
                    if x["overall"] is not None and x["evidence"]["filler_control"]["count"] is not None]
            words = sum(x["word_count"] for x in used)
            rate = {c: sum(x["evidence"]["filler_control"]["by_category"].get(c, 0) for x in used) / words * 100 if words else None
                    for c in cats}
            rows.append((r["candidate"], r["label"], rate, words > 0))
        rows.sort(key=lambda t: -sum(v or 0 for v in t[2].values()))
        fig, ax = plt.subplots(figsize=(7.6, 0.45 * len(rows) + 0.7))
        for i, (cand, label, rate, ok) in enumerate(rows):
            left = 0.0
            if not ok:
                ax.text(0.15, i, "not assessable - clean ASR transcript or no words", va="center", fontsize=8.5,
                        color=F.MUTED, style="italic")
                continue
            for c in cats:
                v = rate[c] or 0.0
                if v:
                    ax.barh(i, v, left=left, color=col[c], height=0.6, edgecolor="white", linewidth=1.5)
                left += v
            ax.text(left + 0.3, i, f"{left:.1f}", va="center", fontsize=9, fontweight="bold")
        ax.axvline(FILLER_FREE_RATE, color=F.INK2, ls="--", lw=1)
        ax.text(FILLER_FREE_RATE + 0.2, -0.68, "free zone: up to 1.5 per 100 words", fontsize=7.5, color=F.INK2)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([t[0] for t in rows], fontsize=9, color=F.INK)
        ax.set_ylim(len(rows) - 0.5, -0.95)
        ax.set_xlabel("filler words per 100 words")
        ax.set_xlim(0, max(sum(v or 0 for v in t[2].values()) for t in rows) + 2.5)
        ax.xaxis.grid(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        from matplotlib.patches import Patch
        F._legend_below(ax, [Patch(color=col[c], label=c) for c in cats], 0.52, ncol=4, fontsize=8)
        ax.set_title("Filler words per 100 words, by type", loc="left")
        return fig

    # -- 5. structure map ------------------------------------------------------------------
    @staticmethod
    def structure_map(plt, reports, audit):
        from matplotlib.patches import Rectangle
        F = _figures
        picks = [("CAND-3501", "Q1", "strong, punctuated"), ("CAND-3503", "Q1", "hesitant"),
                 ("CAND-3506", "Q1", "rambling, unpunctuated (18-word windows)")]
        cols = {"situation": "#2a78d6", "task": "#eb6834", "action": "#1baf7a", "result": "#eda100"}
        fig, ax = plt.subplots(figsize=(8.0, 5.6))
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 5.6)
        ax.axis("off")
        for row, (cid, qid, note) in enumerate(picks):
            cand = next(c for c in DEMO if c["candidate"] == cid)
            resp = next(r for r in cand["responses"] if r["id"] == qid)
            tr = Transcript.build(resp["text"])
            units = tr.units(True)
            y = 4.05 - row * 1.6
            ax.text(0.0, y + 1.0, f"{cid} - {qid}  ({note})", fontsize=8.5, fontweight="bold")
            w = min(1.15, 7.9 / max(len(units), 1) - 0.06)
            found = set()
            for i, u in enumerate(units):
                x0 = i * (w + 0.06)
                ax.add_patch(Rectangle((x0, y), w, 0.78, fc=F.PANEL, ec=F.BASE, lw=1))
                hit = [n for n, rx, where in FRAMEWORKS["STAR"] if rx.search(u.lower())]
                for j, n in enumerate(hit):
                    found.add(n)
                    ax.add_patch(Rectangle((x0 + 0.06 + j * 0.24, y + 0.3), 0.21, 0.4, fc=cols[n], ec="none"))
                    ax.text(x0 + 0.165 + j * 0.24, y + 0.5, n[0].upper(), ha="center", va="center", fontsize=8,
                            fontweight="bold", color="white" if n in ("situation", "task", "action") else F.INK)
                if not hit:
                    ax.text(x0 + w / 2, y + 0.5, "none", ha="center", va="center", color=F.MUTED, fontsize=7.5)
                ax.text(x0 + 0.06, y + 0.09, " ".join(u.split()[:2])[:15], fontsize=6.5, color=F.INK2)
            miss = [n for n in cols if n not in found]
            ax.text(0.0, y - 0.24, f"components found: {len(found)} of 4" + (f"   -   missing: {', '.join(miss)}" if miss else ""),
                    fontsize=8, color=F.INK2)
        lx = 0.0
        for n, c in cols.items():
            ax.add_patch(Rectangle((lx, 0.05), 0.19, 0.19, fc=c, ec="none"))
            ax.text(lx + 0.28, 0.145, f"{n[0].upper()} = {n}", va="center", fontsize=8, color=F.INK2)
            lx += 1.7
        return fig

    # -- 6. normalisation map ----------------------------------------------------------------
    @staticmethod
    def normalization(plt, reports, audit):
        F = _figures
        rows = [("Regional English usage", "Variants are reported,\nnever penalised", "grammar"),
                ("Accent-driven ASR errors", "Grammar penalty scaled by ASR\nconfidence; review flag", "grammar,\nreview flag"),
                ("Speaking speed", "Pace is a diagnostic only,\nnever scored", "composite"),
                ("Answer length", "MATTR, per-100-word rates,\nshrinkage toward 65", "vocabulary,\nall components"),
                ("Clean vs verbatim ASR", "Unobservable signals dropped,\nweights renormalised", "fluency,\nfiller control"),
                ("Missing punctuation", "Sentence signals skipped;\noverlapping windows", "clarity,\nstructure"),
                ("Question type / difficulty", "Mean equating per type,\ncapped at 6 points", "every\ncomponent"),
                ("Natural filler rate", "First 1.5 fillers per\n100 words are free", "filler control"),
                ("Identity attributes", "Never an input;\nname-blind by test", "input")]
        fig, ax = plt.subplots(figsize=(8.0, 6.3))
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 6.3)
        ax.axis("off")
        ax.text(0.1, 6.12, "Source of unfairness", fontsize=9, fontweight="bold", color=F.INK2)
        ax.text(3.0, 6.12, "Mitigation in the model", fontsize=9, fontweight="bold", color=F.INK2)
        ax.text(6.65, 6.12, "Applied to", fontsize=9, fontweight="bold", color=F.INK2)
        for i, (src, fix, where) in enumerate(rows):
            y = 5.42 - i * 0.62
            F._box(ax, 0.1, y, 2.45, 0.52, src, fc="#fdf2e6", ec="#eb6834", fs=8.5)
            F._arrow(ax, (2.55, y + 0.26), (2.95, y + 0.26))
            F._box(ax, 2.95, y, 3.5, 0.52, fix, fc="#e6f4ec", ec="#008300", fs=8, tc=F.INK)
            F._box(ax, 6.6, y, 1.3, 0.52, where, fc="white", ec=F.BASE, fs=7.5, tc=F.INK2)
        return fig

    # -- 7. TTR vs MATTR -----------------------------------------------------------------------
    @staticmethod
    def ttr_mattr(plt, reports, audit):
        F = _figures
        cand = next(c for c in DEMO if c["candidate"] == "CAND-3501")
        toks = [t for r in cand["responses"] for t in Transcript.build(r["text"]).tokens]
        xs = list(range(20, len(toks) + 1, 4))
        fig, ax = plt.subplots(figsize=(7.4, 3.3))
        ax.plot(xs, [ttr(toks[:k]) for k in xs], color="#eb6834", lw=2, ls="--")
        ax.plot(xs, [mattr(toks[:k]) for k in xs], color="#2a78d6", lw=2)
        ax.text(xs[-1] + 4, ttr(toks), "raw TTR", color=F.INK, va="center", fontsize=9, fontweight="bold")
        ax.text(xs[-1] + 4, mattr(toks), "MATTR-25", color=F.INK, va="center", fontsize=9, fontweight="bold")
        ax.set_xlim(15, xs[-1] + 55)
        ax.set_ylim(0.5, 1.02)
        ax.set_xlabel("words analysed (same speaker, growing answer)")
        ax.set_ylabel("lexical diversity index")
        ax.yaxis.grid(True)
        ax.set_title("Raw TTR punishes long answers; MATTR does not", loc="left")
        return fig

    # -- 8. bias audit ---------------------------------------------------------------------------
    @staticmethod
    def audit_chart(plt, reports, audit):
        F = _figures
        pairs = audit["pairs"]
        fig, ax = plt.subplots(figsize=(7.4, 3.4))
        labels = [p["pair"] for p in pairs] + ["Mean of pairs"]
        naive = [abs(p["naive"]["gap"]) for p in pairs] + [audit["mean_abs_gap_naive"]]
        norm = [abs(p["normalized"]["gap"]) for p in pairs] + [audit["mean_abs_gap_normalized"]]
        for i in range(len(labels)):
            ax.barh(i - 0.19, naive[i], height=0.34, color="#eb6834", edgecolor="white", linewidth=1.5)
            ax.barh(i + 0.19, norm[i], height=0.34, color="#2a78d6", edgecolor="white", linewidth=1.5)
            ax.text(naive[i] + 0.15, i - 0.19, f"{naive[i]:.1f}", va="center", fontsize=8.5)
            ax.text(norm[i] + 0.15, i + 0.19, f"{norm[i]:.1f}", va="center", fontsize=8.5, fontweight="bold")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=9, color=F.INK)
        ax.invert_yaxis()
        ax.set_xlim(0, max(naive + norm) + 1.5)       # room for the longer bar, whichever it is
        ax.set_xlabel("absolute score gap between two transcripts of identical content (points; ideal = 0)")
        ax.xaxis.grid(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color="#eb6834", label="naive (no normalisation)"),
                           Patch(color="#2a78d6", label="normalised (default)")], frameon=False, fontsize=8.5,
                  loc="lower right")
        ax.set_title("Bias counterfactual audit", loc="left")
        return fig

    # -- 9. score decomposition -------------------------------------------------------------------
    @staticmethod
    def decomposition(plt, reports, audit):
        F = _figures
        rows = sorted(reports, key=_figures.rank_key)
        fig, ax = plt.subplots(figsize=(8.0, 0.52 * len(rows) + 0.8))
        for cut in (40, 55, 70, 85):
            ax.axvline(cut, color=F.GRID, lw=1, zorder=0)
        for lo, hi, name in ((0, 40, "Limited"), (40, 55, "Developing"), (55, 70, "Adequate"), (70, 85, "Proficient"), (85, 100, "Excellent")):
            ax.text((lo + hi) / 2, -0.75, name, ha="center", fontsize=8, color=F.INK2)
        for i, r in enumerate(rows):
            if r["overall_score"] is None:
                ax.text(1, i, "not assessable - no words in any answer", va="center", fontsize=8.5,
                        color=F.MUTED, style="italic")
                continue
            live = {c: WEIGHTS[c] for c in COMPONENTS if r["component_scores"][c] is not None}
            tot = sum(live.values())
            left = 0.0
            for c in COMPONENTS:
                if c not in live:
                    continue
                v = live[c] / tot * r["component_scores"][c]
                ax.barh(i, v, left=left, color=F.PAL[c], height=0.62, edgecolor="white", linewidth=1.5)
                if v >= 7:
                    ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if c in ("fluency", "grammar", "structure") else F.INK, fontweight="bold")
                left += v
            ax.text(left + 1, i, f"{r['overall_score']:.1f}", va="center", fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r["candidate"] for r in rows], fontsize=9, color=F.INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_ylim(len(rows) - 0.4, -1.1)
        ax.set_xlabel("points contributed to the overall score (weight x component score)")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        from matplotlib.patches import Patch
        F._legend_below(ax, [Patch(color=F.PAL[c], label=F.NAME[c]) for c in COMPONENTS], 0.56, ncol=6,
                        fontsize=7.5, handlelength=1.2, columnspacing=1.0)
        return fig

    # -- 10. heatmap ------------------------------------------------------------------------------
    @staticmethod
    def heatmap(plt, reports, audit):
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.patches import Rectangle
        F = _figures
        cmap = LinearSegmentedColormap.from_list("seq", F.SEQ)
        rows = sorted(reports, key=_figures.rank_key)
        cols = COMPONENTS + ["overall"]
        fig, ax = plt.subplots(figsize=(8.0, 0.5 * len(rows) + 0.6))
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                v = r["overall_score"] if c == "overall" else r["component_scores"][c]
                rgba = cmap(v / 100) if v is not None else (0.94, 0.93, 0.92, 1)
                ax.add_patch(Rectangle((j, i), 1, 1, fc=rgba, ec="white", lw=2.5))
                lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(j + 0.5, i + 0.5, "n/a" if v is None else f"{v:.0f}", ha="center", va="center", fontsize=9.5,
                        color="white" if lum < 0.45 else F.INK, fontweight="bold" if c == "overall" else "normal")
        ax.set_xlim(0, len(cols))
        ax.set_ylim(len(rows), 0)
        ax.xaxis.tick_top()
        ax.set_xticks([j + 0.5 for j in range(len(cols))])
        ax.set_xticklabels([F.NAME.get(c, "OVERALL") for c in cols], fontsize=8.5, color=F.INK)
        ax.set_yticks([i + 0.5 for i in range(len(rows))])
        ax.set_yticklabels([f"{r['candidate']}  {r['band']}" for r in rows], fontsize=8.5, color=F.INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        return fig


def main(argv: Optional[list] = None) -> int:
    """Exit codes: 0 success, 1 a self-test failed, 2 bad input / output / missing matplotlib."""
    for stream in (sys.stdout, sys.stderr):          # names and transcripts may be any language
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Day 35 - communication scoring model")
    ap.add_argument("--input", help="JSON file with candidates/responses (default: demo data)")
    ap.add_argument("--json", help="write reports + audit to this JSON file")
    ap.add_argument("--figures", help="directory to write PNG charts")
    ap.add_argument("--audit", action="store_true", help="print the bias counterfactual audit")
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks and exit")
    ap.add_argument("--no-normalize", action="store_true", help="switch every normalisation layer off (naive baseline)")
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
            print(render_text(rep), "\n")
    audit = counterfactual_audit() if (args.audit or args.json or args.figures) else None
    if args.audit:
        print(render_audit(audit))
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
    if args.figures:
        try:
            paths = make_figures(args.figures, reports, audit)
        except ImportError:
            print("Figures not written: --figures needs matplotlib (pip install matplotlib)", file=sys.stderr)
            return 2
        except OSError as exc:
            print(f"Cannot write figures to {args.figures}: {exc}", file=sys.stderr)
            return 2
        for p in paths:
            print("figure:", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
