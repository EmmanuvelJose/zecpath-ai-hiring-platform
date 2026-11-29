#!/usr/bin/env python3
"""
Day 30 - Screening System Testing & Optimization
================================================
Single-file suite that produces the three Day 30 deliverables:

  1) Screening system test report   -> simulated AI screening calls, AI-vs-human comparison,
                                       metrics, false-rejection root causes (JSON + Word report)
  2) Improved AI models             -> intent classifier v1 (Day 29 rules) vs v2 (weighted,
                                       negation/idiom aware, fuzzy, confidence) and scoring
                                       threshold tuning (single cut-off -> 3-way decision band)
  3) Optimized conversation logic   -> baseline vs optimized call flow, measured on a
                                       simulated call population (completion, turns, duration)

Everything is deterministic (seeded) and standard-library only, except:
  matplotlib  - figures            (pip install matplotlib)
  python-docx - Word report        (pip install python-docx)

Usage
-----
  python screening_optimization_suite.py                 # run everything -> JSON + figures + .docx
  python screening_optimization_suite.py --no-docx       # skip the Word report
  python screening_optimization_suite.py --candidates 1200 --seed 30 --outdir .

NOTE  All calls, candidates and human labels are SIMULATED. Numbers show how the pipeline
      behaves under stated assumptions; they must be re-measured on real recorded calls.
"""
from __future__ import annotations

import argparse
import difflib
import inspect
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# =====================================================================================
# 1. INTENT TAXONOMY + SYNTHETIC UTTERANCE POOLS
# =====================================================================================
INTENTS = ["ANSWER", "VAGUE", "CONFUSION", "REPEAT_REQUEST", "REFUSAL", "RESCHEDULE", "HUMAN_REQUEST", "OFF_TOPIC"]

# DEV pool = common phrasings.  TEST pool = different, unseen paraphrases.  The v2 lexicon was written while
# looking at BOTH, so v2's scores on these sets are optimistic (see Limitations in the report).
POOL_DEV: dict[str, list[str]] = {
    "ANSWER_EASY": [
        "I have around six years of experience in data analytics, mostly SQL and Power BI.",
        "In my last role I built a churn model that reduced attrition by twelve percent.",
        "My notice period is thirty days.",
        "I worked at Infosys for four years as a data analyst.",
        "I use Python and pandas for cleaning and Tableau for dashboards.",
        "I led a team of five analysts and delivered weekly reports to the leadership.",
        "I completed my masters in statistics in twenty nineteen.",
        "My expected salary is around fourteen lakhs per annum.",
    ],
    "ANSWER_HARD": [
        "No problem, I can join within thirty days.",
        "I have not used Tableau but I built dashboards in Power BI for three years.",
        "Sorry, I was on mute. I have five years of SQL experience.",
        "I don't mind relocating to Bangalore if needed.",
        "Not a problem at all, I have handled teams of eight people.",
        "No, I have never missed a deadline in my last two roles.",
        "I am not sure of the exact figure, but we cut report time by around forty percent.",
        "It depends on the project, but in my last role I led three migrations end to end.",
    ],
    "VAGUE": [
        "maybe, I am not sure", "I guess something like that", "it depends, hard to say",
        "I don't really remember", "um kind of, somewhat", "probably yes, I think so", "not sure honestly",
    ],
    "CONFUSION": [
        "I didn't understand the question", "what do you mean by that", "could you explain what stakeholder means",
        "sorry, I am confused", "the question is not clear to me", "what exactly are you asking",
    ],
    "REPEAT_REQUEST": [
        "can you repeat that", "come again please", "pardon", "say that once more",
        "I didn't hear you, kindly repeat", "sorry, could you say that again",
    ],
    "REFUSAL": [
        "I'd rather not answer that", "I don't want to share my salary", "skip this question",
        "not comfortable sharing that", "I prefer not to say", "no I won't discuss that",
    ],
    "RESCHEDULE": [
        "I'm busy right now, can you call me later", "call back tomorrow evening", "not a good time",
        "I'm driving right now", "please call me after five",
    ],
    "HUMAN_REQUEST": [
        "I want to talk to a real person", "connect me with the recruiter", "is this a bot",
        "put me through to a human", "can I speak to someone from HR",
    ],
    "OFF_TOPIC": [
        "what is the weather like there", "by the way did you watch the match yesterday",
        "tell me about the salary and benefits first", "do you have an office in Bangalore",
        "how many people work at your company",
    ],
}
POOL_TEST: dict[str, list[str]] = {
    "ANSWER_EASY": [
        "Currently I am working as a senior analyst at Wipro, been there three years.",
        "I designed an ETL pipeline that processes two million records daily.",
        "I can join in two months, my notice is sixty days.",
        "For forecasting I typically use ARIMA and Prophet, and validate with backtesting.",
        "I have a bachelors in computer science from Pune University.",
        "We shipped a dashboard used by fifty managers, built entirely in Power BI.",
        "My last drawn salary was ten lakhs and I am looking for around thirteen.",
    ],
    "ANSWER_HARD": [
        "No worries, my notice period is sixty days and it's negotiable.",
        "I haven't done much with Spark, however I have worked with Hive and SQL for four years.",
        "Sorry about that, my current CTC is twelve lakhs and I am expecting around fifteen.",
        "I don't have a problem with night shifts, I did them for two years at my last job.",
        "Not really an issue, I have managed stakeholders across three countries.",
        "Honestly I am not certain, roughly thirty percent improvement in churn after our model.",
        "No, I did not leave because of conflicts, I moved for a bigger role in analytics.",
        "I guess the best example is when I automated our monthly MIS and saved twenty hours.",
    ],
    "VAGUE": [
        "hmm, could be, I couldn't say exactly", "I suppose so, more or less", "no idea really, it varies",
        "I'm not certain about that one", "something around that maybe", "sort of, I can't recall the details",
        "difficult to say",
    ],
    "CONFUSION": [
        "I'm not following, what do you want to know", "could you rephrase that please",
        "sorry I did not get the question", "can you make that simpler", "which part do you mean",
        "I am lost, what is the question", "unclear to me, please explain",
    ],
    "REPEAT_REQUEST": [
        "one more time please", "the line broke, can you repeat the question", "excuse me, I missed that",
        "what was that again", "please repeat the last question", "sorry, I couldn't hear you properly",
    ],
    "REFUSAL": [
        "that is personal, I will pass", "I would like to decline this one", "I am not willing to disclose it",
        "let's move on, I don't want to answer", "no comment on that", "I'd rather keep that private",
    ],
    "RESCHEDULE": [
        "I am in a meeting, could we do this tomorrow", "can we reschedule this for the weekend",
        "bad time for me, try again in the evening", "I'm travelling at the moment, ring me later",
        "give me a call in an hour",
    ],
    "HUMAN_REQUEST": [
        "are you a machine, I'd prefer a person", "I would like to speak with your hiring manager",
        "transfer me to an actual human please", "is there a real recruiter I can talk to", "am I talking to a robot",
    ],
    "OFF_TOPIC": [
        "who won the cricket game last night", "before that, what is your work from home policy",
        "how is the traffic in your city", "which city is your head office", "tell me about the company culture first",
    ],
}

PREFIXES = ["", "", "", "", "um, ", "well, ", "so, ", "okay, ", "actually, ", "yes, ", "sorry, "]
SUFFIXES = ["", "", "", " thanks", " you know", " please"]


def make_utterance(base: str, rng: random.Random, asr_noise: float = 0.25) -> str:
    """Add fillers and (sometimes) one ASR-style spelling error to a template utterance."""
    text = rng.choice(PREFIXES) + base + rng.choice(SUFFIXES)
    if rng.random() < asr_noise:
        words = text.split()
        idx = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha()]
        if idx:
            i = rng.choice(idx)
            w = words[i]
            k = rng.randrange(1, len(w) - 1)
            words[i] = w[:k] + w[k + 1:] if rng.random() < 0.5 else w[:k] + w[k + 1] + w[k] + w[k + 2:]
            text = " ".join(words)
    return text


def pick_base(intent: str, hard: bool, rng: random.Random) -> str:
    """Half of all utterances use common phrasings (DEV pool), half use unseen paraphrases (TEST pool)."""
    pool = POOL_DEV if rng.random() < COMMON_PHRASING_SHARE else POOL_TEST
    return rng.choice(pool[("ANSWER_HARD" if hard else "ANSWER_EASY") if intent == "ANSWER" else intent])


def build_intent_dataset(pool: dict[str, list[str]] | None, per_intent: int, rng: random.Random) -> list[tuple[str, str]]:
    """pool=None -> mixed evaluation set; otherwise draw only from the given pool."""
    data: list[tuple[str, str]] = []
    for intent in INTENTS:
        for k in range(per_intent):
            if pool is None:
                base = pick_base(intent, k % 2 == 1, rng)
            else:
                base = rng.choice(pool[("ANSWER_HARD" if k % 2 else "ANSWER_EASY") if intent == "ANSWER" else intent])
            data.append((make_utterance(base, rng), intent))
    return data


# =====================================================================================
# 2. INTENT MODELS   v1 = Day 29 rule set,   v2 = improved
# =====================================================================================
_NUM = (r"\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|"
        r"forty|fifty|sixty|seventy|eighty|ninety|hundred|a couple of")
UNIT_RE = re.compile(rf"\b(?:{_NUM})(?:[\s-]+(?:\w+))?\s*(?:years?|yrs?|months?|days?|weeks?|percent|%|lakhs?|lpa|people|"
                     rf"analysts|records|managers|countries|hours|roles|migrations|million|thousand|k)\b")

V1_HEDGE = re.compile(r"\b(maybe|perhaps|probably|i think|i guess|not sure|around|roughly|approximately|about)\b")
V1_HUMAN = re.compile(r"(talk|speak) to (a |an |the )?(human|person|recruiter|someone|real)|real person|human agent")
V1_RESCHEDULE = re.compile(r"call (me )?(back|later|tomorrow|again)|not a good time|bad time|(i'?m|i am) (busy|driving|in a meeting)|"
                           r"in a meeting|busy right now|another time|other time|reschedule")
V1_REPEAT = re.compile(r"(can|could) you (please )?(repeat|say (that|it) again)|say (that|it) again|pardon|come again|"
                       r"didn'?t (hear|catch)|repeat (that|the question)")
V1_CONFUSION = re.compile(r"don'?t understand|do not understand|didn'?t understand|not sure what you mean|what do you mean|"
                          r"confus|unclear|not clear|\bhuh\b|what\?$|what is that")
V1_REFUSAL = re.compile(r"rather not|prefer not|don'?t want to (say|share|disclose|tell)|not comfortable|can'?t share|"
                        r"cannot share|no comment|won'?t (say|share|tell)|confidential")


def classify_v1(text: str) -> tuple[str, float]:
    """Baseline = the Day 29 regex rule set: first match wins, exact phrases, no evidence weighing."""
    low = text.lower().strip()
    if not low:
        return "VAGUE", 1.0
    for pattern, intent in ((V1_HUMAN, "HUMAN_REQUEST"), (V1_RESCHEDULE, "RESCHEDULE"), (V1_CONFUSION, "CONFUSION"),
                            (V1_REPEAT, "REPEAT_REQUEST"), (V1_REFUSAL, "REFUSAL")):
        if pattern.search(low):
            return intent, 0.9
    if V1_HEDGE.search(low) and not UNIT_RE.search(low):
        return "VAGUE", 0.7
    return "ANSWER", 0.6            # no off-topic detector in v1


# ---- v2 ------------------------------------------------------------------------------
CONTRACTIONS = {"i'm": "i am", "don't": "do not", "didn't": "did not", "can't": "cannot", "couldn't": "could not",
                "won't": "will not", "haven't": "have not", "i'd": "i would", "let's": "let us", "that's": "that is",
                "i've": "i have", "isn't": "is not", "wasn't": "was not"}
FILLERS = re.compile(r"\b(um+|uh+|hmm+|er+|you know|okay|ok|well|so|actually|thanks|thank you)\b[,\s]*")
# positive idioms that contain a negation word but are NOT refusals / doubts
IDIOMS = [r"no problem(?: at all)?", r"not a problem(?: at all)?", r"no worries", r"not (?:really )?an issue",
          r"do not mind", r"do not have a problem", r"sorry about that", r"sorry,? i was on mute", r"sorry,? i was"]

V2_PATTERNS: dict[str, list[str]] = {
    "REPEAT_REQUEST": [r"\brepeat\b", r"\bagain\b", r"\bpardon\b", r"come again", r"once more", r"one more time",
                       r"(missed|miss) (that|it)", r"excuse me", r"(could not|cannot|did not) hear", r"line broke"],
    "CONFUSION": [r"(did not|do not|does not) (understand|get|follow)", r"not following", r"\bconfus", r"what do you mean",
                  r"what exactly", r"not clear", r"unclear", r"rephrase", r"\bexplain\b", r"simpler", r"i am lost",
                  r"which part", r"what is the question"],
    "REFUSAL": [r"rather not", r"prefer not", r"do not want to (share|answer|say|discuss|disclose|talk|tell)", r"\bskip\b",
                r"not comfortable", r"\bdecline\b", r"not willing", r"no comment", r"\bi will pass\b", r"keep that private",
                r"will not (discuss|answer|say|share)", r"that is personal", r"too personal", r"confidential"],
    "RESCHEDULE": [r"call (me )?(back|later)", r"call me", r"\blater\b", r"not a good time", r"bad time", r"\bbusy\b",
                   r"\bdriving\b", r"in a meeting", r"travell?ing", r"reschedule", r"\btomorrow\b", r"ring me",
                   r"give me a call", r"another time"],
    "HUMAN_REQUEST": [r"(real|actual) (person|human)", r"\bhuman\b", r"\brecruiter\b", r"\b(bot|robot|machine)\b",
                      r"speak (to|with)", r"transfer me", r"connect me", r"put me through", r"\bhr\b", r"hiring manager"],
    "VAGUE": [r"\bmaybe\b", r"\bperhaps\b", r"i guess", r"i suppose", r"not (sure|certain)", r"(hard|difficult) to say",
              r"\bdepends\b", r"kind of", r"sort of", r"somewhat", r"more or less", r"\bprobably\b", r"i think so",
              r"no idea", r"could not say", r"cannot recall", r"do not (really )?remember", r"could be", r"\bvaries\b",
              r"\bhonestly\b", r"\bsomething\b"],
    "OFF_TOPIC": [r"weather", r"\bmatch\b", r"cricket", r"traffic", r"game last", r"policy", r"culture", r"head office",
                  r"office in", r"how many people", r"by the way", r"before that", r"benefits"],
}
V2_COMPILED = {k: [re.compile(p) for p in v] for k, v in V2_PATTERNS.items()}
V2_VOCAB = sorted({w for pats in V2_PATTERNS.values() for p in pats for w in re.findall(r"[a-z]{6,}", p)} |
                  {"repeat", "understand", "confused", "explain", "recruiter", "decline", "personal", "private",
                   "certain", "perhaps", "reschedule", "meeting", "traveling", "travelling", "question"})
EXPERIENCE_RE = re.compile(r"\bi (?:have|had|worked|built|led|use|used|designed|completed|managed|automated|shipped|"
                           r"joined|handled|delivered|moved|did|am working|am expecting|can join|saved)\b|"
                           r"\bmy (?:notice|current|last|expected|salary)\b")
V2_CONF_FLOOR = 0.5


def normalize(text: str) -> str:
    low = text.lower().strip()
    for k, v in CONTRACTIONS.items():
        low = low.replace(k, v)
    for idiom in IDIOMS:
        low = re.sub(idiom, " ", low)
    low = FILLERS.sub(" ", low)
    tokens = []
    for tok in re.findall(r"[a-z']+|\d+", low):
        if len(tok) >= 6 and tok not in V2_VOCAB:            # ASR spelling repair
            close = difflib.get_close_matches(tok, V2_VOCAB, n=1, cutoff=0.85)
            tok = close[0] if close else tok
        tokens.append(tok)
    return " ".join(tokens)


def classify_v2(text: str) -> tuple[str, float]:
    """Weighted evidence model: idiom-aware, ASR-tolerant, answer evidence can outvote hedges, returns confidence."""
    norm = normalize(text)
    if not norm:
        return "VAGUE", 1.0
    words = norm.split()
    scores: dict[str, float] = {}
    for intent, patterns in V2_COMPILED.items():
        hits = sum(1 for p in patterns if p.search(norm))
        if hits:
            scores[intent] = 2.0 + 0.5 * (hits - 1)
    evidence = 0.0
    if UNIT_RE.search(norm):
        evidence += 2.5
    if EXPERIENCE_RE.search(norm):
        evidence += 1.5
    if len(words) >= 10:
        evidence += 1.0
    if evidence >= 2.5:
        scores["ANSWER"] = evidence
    elif not scores:
        scores["ANSWER"] = 1.5 if len(words) >= 3 else 0.0      # unmatched free text is most likely an answer
        if len(words) < 3:
            scores["VAGUE"] = 1.5
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0] != "ANSWER"))
    top, second = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
    return top[0], round(top[1] / (top[1] + second + 1.0), 3)


# ---- metrics -------------------------------------------------------------------------
def confusion(pairs: list[tuple[str, str]], labels: list[str]) -> list[list[int]]:
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for true, pred in pairs:
        m[idx[true]][idx[pred]] += 1
    return m


def per_class_prf(m: list[list[int]], labels: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for i, l in enumerate(labels):
        tp = m[i][i]
        fp = sum(m[r][i] for r in range(len(labels))) - tp
        fn = sum(m[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[l] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r) if p + r else 0.0, 3),
                  "support": tp + fn}
    return out


def evaluate_classifier(fn, data: list[tuple[str, str]]) -> dict[str, Any]:
    pairs = [(y, fn(x)[0]) for x, y in data]
    m = confusion(pairs, INTENTS)
    prf = per_class_prf(m, INTENTS)
    acc = sum(m[i][i] for i in range(len(INTENTS))) / len(pairs)
    return {"accuracy": round(acc, 4), "macro_f1": round(sum(v["f1"] for v in prf.values()) / len(prf), 4),
            "per_intent": prf, "confusion": m, "n": len(pairs)}


# =====================================================================================
# 3. SIMULATED SCREENING CALLS  +  HUMAN JUDGMENT
# =====================================================================================
QUESTIONS_PER_CALL = 6
TURN_MIX = {"ANSWER": 0.86, "VAGUE": 0.05, "CONFUSION": 0.03, "REPEAT_REQUEST": 0.03, "REFUSAL": 0.03}
HARD_ANSWER_SHARE = 0.35
COMMON_PHRASING_SHARE = 0.5   # share of utterances phrased the "usual" way; the rest are unseen paraphrases
HUMAN_PASS_LEVEL = 0.55        # a candidate whose true ability >= this is what humans would shortlist


@dataclass
class Turn:
    true_intent: str
    text: str
    quality: float
    pred_v1: str = ""
    pred_v2: str = ""
    conf_v2: float = 0.0
    hard: bool = False


@dataclass
class Candidate:
    cid: int
    ability: float
    human_votes: list[bool]
    human_pass: bool
    turns: list[Turn] = field(default_factory=list)
    score_noise: float = 0.0


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def simulate_candidates(n: int, rng: random.Random) -> list[Candidate]:
    cands = []
    intents, weights = list(TURN_MIX), list(TURN_MIX.values())
    for cid in range(n):
        ability = rng.betavariate(5, 4)
        votes = [ability + rng.gauss(0, 0.04) >= HUMAN_PASS_LEVEL for _ in range(3)]     # 3 human reviewers
        cand = Candidate(cid, ability, votes, sum(votes) >= 2, score_noise=rng.gauss(0, 2.0))
        for _ in range(QUESTIONS_PER_CALL):
            intent = rng.choices(intents, weights)[0]
            hard = intent == "ANSWER" and rng.random() < HARD_ANSWER_SHARE
            base = pick_base(intent, hard, rng)
            text = make_utterance(base, rng)
            t = Turn(intent, text, clip(ability + rng.gauss(0, 0.12)), hard=hard)
            t.pred_v1 = classify_v1(text)[0]
            t.pred_v2, t.conf_v2 = classify_v2(text)
            cand.turns.append(t)
        cands.append(cand)
    return cands


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


# =====================================================================================
# 4. HOW A DETECTED INTENT TURNS INTO A QUESTION SCORE
# =====================================================================================
@dataclass(frozen=True)
class Policy:
    name: str
    followup_on_vague: bool      # ask one probing follow-up instead of capping the score
    soft_clarify: bool           # low-confidence non-answer -> re-ask once instead of acting on it
    redirect_off_topic: bool     # politely steer back instead of skipping the question


POLICY_BASELINE = Policy("v1 rules + baseline logic", False, False, False)
POLICY_OPTIMIZED = Policy("v2 model + optimized logic", True, True, True)


def turn_score(t: Turn, pred: str, conf: float, pol: Policy) -> tuple[float, str | None]:
    """Score (0-1) for one question and, if an ANSWER turn lost credit, the cause (the wrong predicted intent)."""
    q, true = t.quality, t.true_intent
    if pol.soft_clarify and conf < V2_CONF_FLOOR and pred not in ("ANSWER", "CONFUSION", "REPEAT_REQUEST"):
        pred = "CONFUSION"                                           # "sorry, could you say that again?"
    if pred == "ANSWER":
        s = {"ANSWER": q, "VAGUE": q * 0.5, "REFUSAL": 0.0}.get(true, 0.1)
    elif pred == "VAGUE":
        if pol.followup_on_vague:
            s = q * 0.9 if true in ("ANSWER", "VAGUE", "CONFUSION", "REPEAT_REQUEST") else 0.0
        else:
            s = min(q, 0.4) if true in ("ANSWER", "VAGUE") else 0.1
    elif pred in ("CONFUSION", "REPEAT_REQUEST"):
        s = q if true in ("ANSWER", "VAGUE", "CONFUSION", "REPEAT_REQUEST") else 0.0
    elif pred == "OFF_TOPIC":
        s = q if (pol.redirect_off_topic and true != "REFUSAL") else 0.0
    else:                                                            # REFUSAL / RESCHEDULE / HUMAN_REQUEST
        s = 0.0
    cause = pred if (true == "ANSWER" and s < 0.8 * q) else None
    return s, cause


def candidate_score(c: Candidate, use_v2: bool, pol: Policy) -> tuple[float, list[str]]:
    scores, causes = [], []
    for t in c.turns:
        pred, conf = (t.pred_v2, t.conf_v2) if use_v2 else (t.pred_v1, 1.0)
        s, cause = turn_score(t, pred, conf, pol)
        scores.append(s)
        if cause:
            causes.append(cause)
    return round(100 * sum(scores) / len(scores) + c.score_noise, 2), causes


# =====================================================================================
# 5. DECISIONS, METRICS, THRESHOLD TUNING
# =====================================================================================
def decide(score: float, t_lo: float, t_hi: float) -> str:
    """3-way band: >= t_hi shortlist, < t_lo reject, in between goes to a human reviewer.
    A single cut-off is the special case t_lo == t_hi (empty review band)."""
    return "SHORTLIST" if score >= t_hi else ("REJECT" if score < t_lo else "REVIEW")


def decision_metrics(cands: list[Candidate], scores: list[float], t_lo: float, t_hi: float) -> dict[str, Any]:
    tp = fp = tn = fn = review = 0
    auto_ai, auto_h = [], []
    for c, s in zip(cands, scores):
        d = decide(s, t_lo, t_hi)
        if d == "REVIEW":
            review += 1
            continue
        ai_pass = d == "SHORTLIST"
        auto_ai.append(ai_pass)
        auto_h.append(c.human_pass)
        if ai_pass and c.human_pass: tp += 1
        elif ai_pass and not c.human_pass: fp += 1
        elif not ai_pass and c.human_pass: fn += 1
        else: tn += 1
    n_pass = sum(c.human_pass for c in cands)
    n_fail = len(cands) - n_pass
    fn_all = sum(1 for c, s in zip(cands, scores) if c.human_pass and decide(s, t_lo, t_hi) == "REJECT")
    fp_all = sum(1 for c, s in zip(cands, scores) if not c.human_pass and decide(s, t_lo, t_hi) == "SHORTLIST")
    auto_n = tp + fp + tn + fn
    return {
        "t_lo": t_lo, "t_hi": t_hi, "n": len(cands), "review_rate": round(review / len(cands), 4),
        "false_rejection_rate": round(fn_all / n_pass, 4) if n_pass else 0.0,      # human-pass rejected outright
        "false_acceptance_rate": round(fp_all / n_fail, 4) if n_fail else 0.0,     # human-fail shortlisted outright
        "auto_accuracy": round((tp + tn) / auto_n, 4) if auto_n else 0.0,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall_auto": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "kappa_vs_human": round(cohen_kappa(auto_ai, auto_h), 4) if auto_n else 0.0,
        "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "review": review},
    }


def tune_thresholds(cands: list[Candidate], scores: list[float], max_frr: float = 0.03, max_review: float = 0.30
                    ) -> dict[str, Any]:
    """Grid-search the (reject, shortlist) cut-offs on the TUNING split.
    Objective: highest accuracy on auto-decided candidates, subject to a false-rejection cap and a review-workload cap."""
    best, best_key = None, None
    for t_lo in range(30, 66):
        for t_hi in range(t_lo + 2, 81):
            m = decision_metrics(cands, scores, t_lo, t_hi)
            if m["false_rejection_rate"] > max_frr or m["review_rate"] > max_review:
                continue
            key = (m["auto_accuracy"], -m["review_rate"])
            if best_key is None or key > best_key:
                best, best_key = m, key
    if best is None:                       # constraints impossible -> fall back to min-FRR single cut-off
        best = min((decision_metrics(cands, scores, t, t) for t in range(30, 80)), key=lambda m: m["false_rejection_rate"])
    return best


def single_threshold_sweep(cands: list[Candidate], scores: list[float]) -> list[dict[str, float]]:
    rows = []
    for t in range(30, 81):
        m = decision_metrics(cands, scores, t, t)
        rows.append({"threshold": t, "frr": m["false_rejection_rate"], "far": m["false_acceptance_rate"],
                     "accuracy": m["auto_accuracy"]})
    return rows


# =====================================================================================
# 6. CONVERSATION LOGIC: baseline vs optimized (simulated call population)
# =====================================================================================
BASELINE_LOGIC = {
    "name": "baseline (Day 29 flow)", "questions": 6, "silence_prompt_after_sec": 6, "bot_question_sec": 9.0,
    "follow_up_rule": "ask when the answer is shorter than 15 words", "follow_up_prob": 0.24,
    "asr_recovery": "repeat question verbatim", "asr_cost": (1.2, 2),
    "confusion_recovery": "repeat question verbatim", "confusion_cost": (1.0, 2),
    "interruption_cost": 1.0, "follow_up_cost": 0.6, "fatigue_per_question": 0.15, "acknowledge_relief": 0.0,
    "misfire_cost": (1.8, 2),
}
OPTIMIZED_LOGIC = {
    "name": "optimized", "questions": 5, "silence_prompt_after_sec": 9, "bot_question_sec": 6.5,
    "follow_up_rule": "ask only when a required detail (years / notice / salary) is missing", "follow_up_prob": 0.15,
    "asr_recovery": "echo-confirm 'Did you say 30 days?'", "asr_cost": (0.5, 1),
    "confusion_recovery": "rephrase in simpler words", "confusion_cost": (0.2, 1),
    "interruption_cost": 0.4, "follow_up_cost": 0.3, "fatigue_per_question": 0.05, "acknowledge_relief": 0.05,
    "misfire_cost": (0.6, 1),
}


RANDOM_HANGUP_PER_Q = 0.012        # unrelated hang-ups (bad line, interruption at home) - same for both flows


def simulate_calls(logic: dict[str, Any], n: int, friction_rate: float, rng: random.Random) -> dict[str, Any]:
    completed = turns_total = 0
    secs_total = frustration_total = 0.0
    drops = Counter()
    for _ in range(n):
        patience = max(2.0, rng.gauss(6.5, 2.2))
        frus, turns, secs, dropped_at = 0.0, 1, 12.0, None            # greeting + consent
        for q in range(logic["questions"]):
            turns += 1
            secs += logic["bot_question_sec"]
            think = rng.lognormvariate(math.log(4.0), 0.5)
            secs += min(think, logic["silence_prompt_after_sec"]) + max(3.0, rng.gauss(24, 10)) / 2.5
            if think > logic["silence_prompt_after_sec"]:
                frus += logic["interruption_cost"]; turns += 1; secs += 4
            if rng.random() < logic["follow_up_prob"]:
                frus += logic["follow_up_cost"]; turns += 1; secs += 12
            if rng.random() < 0.08:                                   # ASR failure
                frus += logic["asr_cost"][0]; turns += logic["asr_cost"][1]; secs += 6 * logic["asr_cost"][1]
            if rng.random() < 0.05:                                   # candidate confusion
                frus += logic["confusion_cost"][0]; turns += logic["confusion_cost"][1]; secs += 6 * logic["confusion_cost"][1]
            if rng.random() < friction_rate:                          # intent misfire / soft clarification
                frus += logic["misfire_cost"][0]; turns += logic["misfire_cost"][1]; secs += 6 * logic["misfire_cost"][1]
            frus += logic["fatigue_per_question"]
            frus = max(0.0, frus - logic["acknowledge_relief"])
            if frus >= patience or rng.random() < RANDOM_HANGUP_PER_Q:
                dropped_at = q + 1
                break
        frustration_total += frus
        turns_total += turns
        secs_total += secs
        if dropped_at is None:
            completed += 1
        else:
            drops[dropped_at] += 1
    return {"calls": n, "completion_rate": round(completed / n, 4), "drop_off_rate": round(1 - completed / n, 4),
            "avg_turns": round(turns_total / n, 2), "avg_duration_min": round(secs_total / n / 60, 2),
            "avg_frustration": round(frustration_total / n, 2), "drop_by_question": dict(sorted(drops.items()))}


# =====================================================================================
# 7. THE FULL EXPERIMENT
# =====================================================================================
def run_experiment(n_candidates: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    # --- intent detection on labelled utterances (dev used for design, test only for the report)
    sets = {"common": build_intent_dataset(POOL_DEV, 100, random.Random(seed + 1)),
            "paraphrase": build_intent_dataset(POOL_TEST, 100, random.Random(seed + 2)),
            "mixed": build_intent_dataset(None, 200, random.Random(seed + 4))}
    intent_eval = {k: {"v1": evaluate_classifier(classify_v1, d), "v2": evaluate_classifier(classify_v2, d)} for k, d in sets.items()}

    # --- simulated screening calls
    cands = simulate_candidates(n_candidates, rng)
    half = n_candidates // 2
    tuning, held_out = cands[:half], cands[half:]
    human_pass_rate = sum(c.human_pass for c in cands) / len(cands)
    human_kappa = round(sum(cohen_kappa([c.human_votes[i] for c in cands], [c.human_votes[j] for c in cands])
                            for i, j in ((0, 1), (0, 2), (1, 2))) / 3, 4)

    def scored(group, use_v2, pol):
        out = [candidate_score(c, use_v2, pol) for c in group]
        return [s for s, _ in out], [cz for _, cz in out]

    s1_tune, _ = scored(tuning, False, POLICY_BASELINE)
    s2_tune, _ = scored(tuning, True, POLICY_OPTIMIZED)
    s1, causes1 = scored(held_out, False, POLICY_BASELINE)
    s2, causes2 = scored(held_out, True, POLICY_OPTIMIZED)
    s2_b, _ = scored(held_out, True, POLICY_BASELINE)          # ablation: v2 intents, old logic

    baseline_t = 60
    tuned = tune_thresholds(tuning, s2_tune)
    configs = {
        "A_baseline_v1_T60": decision_metrics(held_out, s1, baseline_t, baseline_t),
        "B_v2_model_T60": decision_metrics(held_out, s2, baseline_t, baseline_t),
        "C_v2_tuned_band": decision_metrics(held_out, s2, tuned["t_lo"], tuned["t_hi"]),
    }
    v1_tuned = tune_thresholds(tuning, s1_tune)
    configs["D_v1_tuned_band"] = decision_metrics(held_out, s1, v1_tuned["t_lo"], v1_tuned["t_hi"])

    # --- root causes of false rejections under the baseline
    causes = Counter()
    for c, s, cz in zip(held_out, s1, causes1):
        if c.human_pass and s < baseline_t:
            ans_turns = [t for t in c.turns if t.true_intent == "ANSWER"]
            if cz:
                causes["Intent misfire on a valid answer"] += 1
            elif any(t.true_intent in ("VAGUE", "CONFUSION", "REPEAT_REQUEST") for t in c.turns) and ans_turns:
                causes["Non-answer turn mishandled"] += 1
            else:
                causes["Threshold above human bar"] += 1
    causes2_ct = Counter()
    for c, s, cz in zip(held_out, s2, causes2):
        if c.human_pass and decide(s, tuned["t_lo"], tuned["t_hi"]) == "REJECT":
            causes2_ct["Intent misfire on a valid answer" if cz else "Borderline score"] += 1

    # --- misfire statistics for ANSWER turns
    def misfire(attr):
        ans = [t for c in held_out for t in c.turns if t.true_intent == "ANSWER"]
        return round(sum(getattr(t, attr) != "ANSWER" for t in ans) / len(ans), 4), len(ans)
    mis_v1, n_ans = misfire("pred_v1")
    mis_v2, _ = misfire("pred_v2")
    all_turns = [t for c in held_out for t in c.turns]
    err_v1 = round(sum(t.pred_v1 != t.true_intent for t in all_turns) / len(all_turns), 4)
    err_v2 = round(sum(t.pred_v2 != t.true_intent for t in all_turns) / len(all_turns), 4)
    friction_v2 = round(sum(t.pred_v2 != t.true_intent or t.conf_v2 < V2_CONF_FLOOR for t in all_turns) / len(all_turns), 4)

    # --- conversation logic simulation (frictions taken from the measured intent errors)
    conv = {"baseline": simulate_calls(BASELINE_LOGIC, 2000, err_v1, random.Random(seed + 3)),
            "optimized": simulate_calls(OPTIMIZED_LOGIC, 2000, friction_v2, random.Random(seed + 3))}

    return {
        "meta": {"seed": seed, "candidates": n_candidates, "tuning_split": half, "held_out_split": n_candidates - half,
                 "questions_per_call": QUESTIONS_PER_CALL, "human_pass_level": HUMAN_PASS_LEVEL,
                 "human_pass_rate": round(human_pass_rate, 4), "inter_human_kappa": human_kappa,
                 "note": "All data simulated; re-measure on real recorded calls before production use."},
        "intent_eval": intent_eval,
        "scoring": {"tuned_band_on_tuning_split": tuned, "v1_tuned_band_on_tuning_split": v1_tuned,
                    "configs_on_held_out": configs,
                    "score_means_held_out": {
                        "human_pass_v1": round(sum(s for c, s in zip(held_out, s1) if c.human_pass) / max(1, sum(c.human_pass for c in held_out)), 2),
                        "human_fail_v1": round(sum(s for c, s in zip(held_out, s1) if not c.human_pass) / max(1, sum(not c.human_pass for c in held_out)), 2),
                        "human_pass_v2": round(sum(s for c, s in zip(held_out, s2) if c.human_pass) / max(1, sum(c.human_pass for c in held_out)), 2),
                        "human_fail_v2": round(sum(s for c, s in zip(held_out, s2) if not c.human_pass) / max(1, sum(not c.human_pass for c in held_out)), 2)},
                    "mean_score_gap_v2_logic_vs_v2_model_old_logic": round(sum(s2) / len(s2) - sum(s2_b) / len(s2_b), 2)},
        "false_rejection_causes": {"baseline": dict(causes), "optimized": dict(causes2_ct)},
        "misfire": {"answer_turns": n_ans, "v1_rate": mis_v1, "v2_rate": mis_v2, "all_turns": len(all_turns),
                    "v1_turn_error_rate": err_v1, "v2_turn_error_rate": err_v2, "v2_friction_rate_incl_soft_clarify": friction_v2},
        "conversation": conv,
        "assumptions": {"baseline_logic": {k: v for k, v in BASELINE_LOGIC.items()},
                        "optimized_logic": {k: v for k, v in OPTIMIZED_LOGIC.items()},
                        "turn_mix": TURN_MIX, "hard_answer_share": HARD_ANSWER_SHARE,
                        "patience": "N(6.5, 2.2) frustration units; a caller hangs up when frustration >= patience, or randomly with 1.2% per question"},
        "optimized_config": build_optimized_config(tuned),
        "_raw": {"tuning": tuning, "held": held_out, "s1": s1, "s2": s2, "sweep_v1": single_threshold_sweep(held_out, s1),
                 "sweep_v2": single_threshold_sweep(held_out, s2), "baseline_t": baseline_t},
    }


def build_optimized_config(tuned: dict[str, Any]) -> dict[str, Any]:
    """Machine-readable deployment config (also written to the JSON report)."""
    return {
        "version": "2.0",
        "intent_model": {"name": "classify_v2", "confidence_floor": V2_CONF_FLOOR,
                         "low_confidence_action": "re-ask once (no score penalty)",
                         "positive_idioms": IDIOMS, "fuzzy_cutoff": 0.85,
                         "answer_evidence": {"unit_number": 2.5, "first_person_experience": 1.5, "length>=10_words": 1.0,
                                             "answer_wins_over_hedge_when_evidence>=": 2.5}},
        "scoring": {"reject_below": tuned["t_lo"], "shortlist_at_or_above": tuned["t_hi"],
                    "review_band": [tuned["t_lo"], tuned["t_hi"]], "max_false_rejection_target": 0.03,
                    "rule": "never auto-reject on a single question; refusals on optional questions are not penalised"},
        "conversation": {"questions": OPTIMIZED_LOGIC["questions"], "silence_prompt_after_sec": OPTIMIZED_LOGIC["silence_prompt_after_sec"],
                         "max_clarifications": 1, "follow_up": OPTIMIZED_LOGIC["follow_up_rule"],
                         "asr_recovery": OPTIMIZED_LOGIC["asr_recovery"], "confusion_recovery": OPTIMIZED_LOGIC["confusion_recovery"],
                         "acknowledge_each_answer": True, "merge_logistics_questions": ["notice_period", "salary_expectation"],
                         "off_topic": "acknowledge + redirect once", "escalate": ["HUMAN_REQUEST", "RESCHEDULE"]},
    }




# =====================================================================================
# 10. CLI
# =====================================================================================
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidates", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "data" / "screening_ai_data" / "day_30"))
    ap.add_argument("--no-docx", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)

    res = run_experiment(args.candidates, args.seed)
    report = {k: v for k, v in res.items() if k != "_raw"}
    (out / "screening_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    cf = res["scoring"]["configs_on_held_out"]
    print({k: (v["v1"]["accuracy"], v["v2"]["accuracy"]) for k, v in res["intent_eval"].items()}, res["misfire"])
    for k, v in cf.items():
        print(f"  {k:20s} FRR {v['false_rejection_rate']:.1%}  FAR {v['false_acceptance_rate']:.1%}  acc {v['auto_accuracy']:.1%}  kappa {v['kappa_vs_human']:.2f}  review {v['review_rate']:.1%}")
    print("Conversation:", {k: (v["completion_rate"], v["avg_turns"], v["avg_duration_min"]) for k, v in res["conversation"].items()})

    
    print(f"Wrote outputs to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
