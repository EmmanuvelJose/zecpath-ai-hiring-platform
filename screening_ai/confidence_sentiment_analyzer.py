"""
Day 27 - Confidence & Sentiment Signal Analysis
================================================
Single-file module covering the three Day 27 deliverables:

  1) Confidence analysis logic   -> ConfidenceAnalyzer (hesitation, hedging,
                                     pace, length, contradictions -> 0-100 score)
  2) Sentiment scoring module    -> SentimentScorer   (lexicon + negation +
                                     intensifiers -> compound score -1..+1)
  3) Behavioral indicators report-> BehavioralReportBuilder (communication
                                     strength indicators, flags, JSON + text)

Pure standard library. matplotlib is only needed for --figures.

Usage
-----
  python confidence_sentiment_analyzer.py                      # demo, prints reports
  python confidence_sentiment_analyzer.py --json out.json      # also save JSON
  python confidence_sentiment_analyzer.py --figures figs/      # also save charts
  python confidence_sentiment_analyzer.py --input answers.json # your own data

Input JSON format (list of candidates):
  [{"candidate": "Name", "responses": [
       {"id": "Q1", "question": "...", "text": "...", "duration_sec": 42.0}]}]
  duration_sec is optional; without it pace is skipped and weights renormalise.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field, asdict
from itertools import combinations
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
CONFIDENCE_WEIGHTS = {
    "assertiveness": 0.30,   # certainty markers minus hedging
    "fluency": 0.25,         # absence of fillers / repetitions / pauses
    "consistency": 0.20,     # absence of contradictions
    "pace": 0.15,            # words per minute in the ideal band
    "length": 0.10,          # answer neither too short nor rambling
}
IDEAL_WPM = (110, 160)
IDEAL_LEN = (40, 150)
LEVELS = [(75, "High"), (55, "Moderate"), (0, "Low")]
POS_THRESHOLD, NEG_THRESHOLD = 0.25, -0.25


def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


# --------------------------------------------------------------------------
# Lexicons
# --------------------------------------------------------------------------
FILLER_PATTERNS = {
    "filler_sound": r"\b(?:um+|uh+|er+|erm|ah+|hmm+)\b",
    "discourse_filler": r"\byou know\b|\bi mean\b|,\s*like\b|\bbasically\b|\bliterally\b",
    "false_start": r"\b[a-z]+-{1,2}(?=\s)",
    "trailing_off": r"\.{3}|…",
    "pause_marker": r"\[(?:pause|silence|long pause)[^\]]*\]",
    "word_repeat": r"\b([a-z']+)\s+\1\b",
}

HEDGE_RE = re.compile(
    r"\bi think\b|\bi guess\b|\bi suppose\b|\bi believe\b|\bmaybe\b|\bperhaps\b|"
    r"\bprobably\b|\bpossibly\b|\bmight\b|\bnot (?:really |entirely )?(?:sure|certain)\b|"
    r"\bkind of\b|\bsort of\b|\bsomewhat\b|\bit depends\b|\bhopefully\b|\bi hope\b|"
    r"\bi'm not sure\b|\bi am not sure\b|\bsomething like\b")

CERTAINTY_RE = re.compile(
    r"\bdefinitely\b|\bcertainly\b|\babsolutely\b|\bclearly\b|\bi know\b|\bfor sure\b|"
    r"\bwithout (?:a )?doubt\b|\bi am (?:sure|confident)\b|\bi'm (?:sure|confident)\b|"
    r"\bsuccessfully\b|\bi (?:led|built|delivered|designed|owned|achieved|launched|"
    r"reduced|improved|drove|created|implemented)\b")

POSITIVE = {
    "great": 3, "excellent": 3, "love": 3, "passionate": 3, "outstanding": 3,
    "excited": 2.5, "proud": 2.5, "success": 2.5, "successful": 2.5, "successfully": 2.5,
    "achieved": 2.2, "improved": 2, "enjoy": 2, "enjoyed": 2, "good": 1.9, "confident": 2,
    "happy": 2.3, "strong": 1.8, "growth": 1.6, "learned": 1.5, "helped": 1.6, "won": 2.2,
    "best": 2.5, "positive": 1.8, "motivated": 2.2, "delivered": 1.8, "improve": 1.6,
    "efficient": 1.7, "collaborate": 1.5, "collaborated": 1.5, "opportunity": 1.5,
    "reliable": 1.8, "valuable": 1.9, "innovative": 2, "solved": 1.8, "resolved": 1.6,
    "impact": 1.3, "thrive": 2, "grateful": 2.2, "comfortable": 1.4, "easy": 1.2,
    "reduced": 0.8, "led": 1.0, "built": 1.0, "amazing": 3, "fantastic": 3,
    "smooth": 1.4, "recognized": 1.8, "promoted": 2, "eager": 1.8, "committed": 1.8,
}
NEGATIVE = {
    "hate": -3, "terrible": -3, "awful": -3, "horrible": -3, "worst": -3,
    "failed": -2.5, "failure": -2.5, "angry": -2.5, "frustrated": -2.3, "frustrating": -2.3,
    "bad": -2, "poor": -2, "difficult": -1.5, "hard": -1.1, "stress": -1.8, "stressful": -2,
    "conflict": -1.7, "problem": -1.3, "problems": -1.3, "mistake": -1.8, "mistakes": -1.8,
    "unfortunately": -1.5, "struggle": -1.8, "struggled": -1.9, "worried": -1.8,
    "nervous": -1.6, "afraid": -2, "fear": -2, "unable": -1.7, "lack": -1.4,
    "blame": -2.2, "blamed": -2.2, "toxic": -2.8, "boring": -2, "quit": -1.6,
    "fired": -2.5, "delay": -1.2, "delayed": -1.3, "confused": -1.5, "weak": -1.8,
    "slow": -1.0, "useless": -2.5, "disaster": -3, "unhappy": -2.3, "dislike": -2,
    "uncomfortable": -1.6, "never": -0.6, "wrong": -1.7, "issue": -0.8, "issues": -0.8,
    "pressure": -1.0, "complain": -1.8, "sorry": -1.0,
}
LEXICON = {**POSITIVE, **NEGATIVE}
NEGATORS = {"not", "no", "never", "hardly", "without", "neither", "nor", "cannot"}
NEGATION_SUFFIX = "n't"
INTENSIFIERS = {"very": 1.3, "really": 1.25, "extremely": 1.5, "highly": 1.3,
                "incredibly": 1.5, "absolutely": 1.4, "so": 1.15, "truly": 1.3}
DIMINISHERS = {"slightly": 0.6, "somewhat": 0.65, "barely": 0.5, "little": 0.7, "bit": 0.7}

STOPWORDS = set("""a an the and or but if then so of to in on at by for with from as is are was were be been
being am do does did have has had i me my we our you your he she it they them their this that these those
there here what which who when where why how just also very really than too can could would should will
shall may might must about into over under out up down more most some any all each other such only own same
not no nor""".split())

ANTONYMS = [("love", "hate"), ("enjoy", "dislike"), ("always", "never"), ("easy", "difficult"),
            ("increased", "decreased"), ("comfortable", "uncomfortable"), ("succeeded", "failed"),
            ("prefer", "avoid"), ("lead", "follow"), ("independently", "team"),
            ("confident", "nervous"), ("solo", "team"), ("solo", "people")]


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass
class Response:
    id: str
    text: str
    question: str = ""
    duration_sec: Optional[float] = None


@dataclass
class Contradiction:
    kind: str                 # negation | antonym | numeric
    response_ids: list
    evidence: list


@dataclass
class ResponseMetrics:
    id: str
    word_count: int
    sentence_count: int
    avg_sentence_len: float
    wpm: Optional[float]
    hesitation_counts: dict
    hesitation_rate: float    # per 100 words
    hedge_terms: list
    hedge_rate: float
    certainty_terms: list
    certainty_rate: float
    contradictions: int = 0


@dataclass
class ResponseScores:
    assertiveness: float
    fluency: float
    consistency: float
    pace: Optional[float]
    length: float
    confidence: float
    level: str


@dataclass
class SentimentResult:
    compound: float
    label: str
    positive_sum: float
    negative_sum: float
    positive_terms: list
    negative_terms: list


# --------------------------------------------------------------------------
# 2) Sentiment scoring module
# --------------------------------------------------------------------------
class SentimentScorer:
    """Lexicon sentiment with negation (3-token window), intensifiers and
    diminishers. Compound = s / sqrt(s^2 + 15), bounded to (-1, 1)."""

    NEGATION_FACTOR = -0.74
    NORMALISER = 15.0

    def _is_negator(self, tok: str) -> bool:
        return tok in NEGATORS or tok.endswith(NEGATION_SUFFIX)

    def score(self, text: str) -> SentimentResult:
        toks = tokenize(text)
        pos_sum = neg_sum = 0.0
        pos_terms, neg_terms = [], []
        for i, tok in enumerate(toks):
            if tok not in LEXICON:
                continue
            val = LEXICON[tok]
            if i > 0:
                prev = toks[i - 1]
                val *= INTENSIFIERS.get(prev, 1.0) * DIMINISHERS.get(prev, 1.0)
            if any(self._is_negator(t) for t in toks[max(0, i - 3):i]):
                val *= self.NEGATION_FACTOR
            if val > 0:
                pos_sum += val
                pos_terms.append(tok)
            elif val < 0:
                neg_sum += val
                neg_terms.append(tok)
        total = pos_sum + neg_sum
        compound = total / math.sqrt(total * total + self.NORMALISER) if total else 0.0
        label = ("positive" if compound >= POS_THRESHOLD
                 else "negative" if compound <= NEG_THRESHOLD else "neutral")
        return SentimentResult(round(compound, 3), label, round(pos_sum, 2),
                               round(neg_sum, 2), pos_terms, neg_terms)


# --------------------------------------------------------------------------
# 1) Confidence analysis logic
# --------------------------------------------------------------------------
class ConfidenceAnalyzer:
    """Turns raw answers into hesitation / hedging / pace / length signals and
    a weighted 0-100 confidence score."""

    # -- signal extraction --------------------------------------------------
    @staticmethod
    def detect_hesitation(text: str) -> dict:
        low = text.lower()
        return {name: len(re.findall(p, low)) for name, p in FILLER_PATTERNS.items()}

    def measure(self, r: Response) -> ResponseMetrics:
        toks = tokenize(r.text)
        n = max(len(toks), 1)
        sents = split_sentences(r.text)
        hes = self.detect_hesitation(r.text)
        hedges = HEDGE_RE.findall(r.text.lower())
        certs = CERTAINTY_RE.findall(r.text.lower())
        wpm = round(len(toks) / r.duration_sec * 60, 1) if r.duration_sec else None
        return ResponseMetrics(
            id=r.id, word_count=len(toks), sentence_count=len(sents),
            avg_sentence_len=round(len(toks) / max(len(sents), 1), 1), wpm=wpm,
            hesitation_counts=hes, hesitation_rate=round(sum(hes.values()) / n * 100, 2),
            hedge_terms=hedges, hedge_rate=round(len(hedges) / n * 100, 2),
            certainty_terms=certs, certainty_rate=round(len(certs) / n * 100, 2))

    # -- contradiction detection (across all of one candidate's answers) ----
    @staticmethod
    def _content(sentence: str) -> set:
        return {t for t in tokenize(sentence) if t not in STOPWORDS and len(t) > 2
                and not t.endswith(NEGATION_SUFFIX)}

    @staticmethod
    def _negated(sentence: str) -> bool:
        return any(t in NEGATORS or t.endswith(NEGATION_SUFFIX) for t in tokenize(sentence))

    def find_contradictions(self, responses: list[Response]) -> list[Contradiction]:
        sents = [(r.id, s) for r in responses for s in split_sentences(r.text)]
        found: list[Contradiction] = []
        for rid, s in sents:            # (0) opposite claims inside one sentence
            cs = self._content(s)
            for x, y in ANTONYMS:
                if x in cs and y in cs:
                    found.append(Contradiction("antonym", [rid], [s]))
                    break
        for (ida, a), (idb, b) in combinations(sents, 2):
            ca, cb = self._content(a), self._content(b)
            if not ca or not cb:
                continue
            # (a) same content, opposite polarity ("I enjoy X" / "I don't enjoy X")
            jac = len(ca & cb) / len(ca | cb)
            if jac >= 0.5 and self._negated(a) != self._negated(b):
                found.append(Contradiction("negation", sorted({ida, idb}), [a, b]))
                continue
            # (b) antonym pair on the same topic
            for x, y in ANTONYMS:
                if (x in ca and y in cb) or (y in ca and x in cb):
                    if len((ca - {x, y}) & (cb - {x, y})) >= 1 or (x in ca and y in ca):
                        found.append(Contradiction("antonym", sorted({ida, idb}), [a, b]))
                        break
        # (c) inconsistent years of experience
        years: dict[float, tuple[str, str]] = {}
        for r in responses:
            for s in split_sentences(r.text):
                if "experience" in s.lower():
                    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", s.lower()):
                        years.setdefault(float(m.group(1)), (r.id, s))
        if len(years) > 1:
            found.append(Contradiction("numeric", sorted({v[0] for v in years.values()}),
                                       [v[1] for v in years.values()]))
        return found

    # -- component scoring --------------------------------------------------
    @staticmethod
    def score_pace(wpm: Optional[float]) -> Optional[float]:
        if wpm is None:
            return None
        lo, hi = IDEAL_WPM
        if wpm < lo:
            return clamp(100 - (lo - wpm) * 1.2)
        return clamp(100 - (wpm - hi) * 1.0) if wpm > hi else 100.0

    @staticmethod
    def score_length(words: int) -> float:
        lo, hi = IDEAL_LEN
        if words < lo:
            return 100 * words / lo
        return 100.0 if words <= hi else clamp(100 - (words - hi) * 0.4, 30, 100)

    def score(self, m: ResponseMetrics) -> ResponseScores:
        comp = {
            "assertiveness": clamp(60 + 10 * (m.certainty_rate - m.hedge_rate)),
            "fluency": clamp(100 - 8 * m.hesitation_rate),
            "consistency": clamp(100 - 35 * m.contradictions),
            "pace": self.score_pace(m.wpm),
            "length": self.score_length(m.word_count),
        }
        weights = {k: w for k, w in CONFIDENCE_WEIGHTS.items() if comp[k] is not None}
        total_w = sum(weights.values())          # renormalise if pace missing
        conf = sum(comp[k] * w for k, w in weights.items()) / total_w
        level = next(name for cut, name in LEVELS if conf >= cut)
        return ResponseScores(**{k: (round(v, 1) if v is not None else None)
                                 for k, v in comp.items()},
                              confidence=round(conf, 1), level=level)

    def analyze(self, responses: list[Response]):
        metrics = {r.id: self.measure(r) for r in responses}
        contradictions = self.find_contradictions(responses)
        for c in contradictions:
            for rid in c.response_ids:
                metrics[rid].contradictions += 1
        scores = {rid: self.score(m) for rid, m in metrics.items()}
        return metrics, scores, contradictions


# --------------------------------------------------------------------------
# 3) Behavioral indicators report
# --------------------------------------------------------------------------
class BehavioralReportBuilder:
    """Aggregates per-answer signals into communication strength indicators,
    behavioural flags and a printable / JSON report."""

    INDICATOR_WEIGHTS = {"clarity": 0.15, "fluency": 0.15, "assertiveness": 0.20,
                         "positivity": 0.10, "specificity": 0.15, "consistency": 0.15,
                         "ownership": 0.10}

    def __init__(self):
        self.conf = ConfidenceAnalyzer()
        self.sent = SentimentScorer()

    @staticmethod
    def _mean(values):
        vals = [v for v in values if v is not None]
        return sum(vals) / len(vals) if vals else None

    @staticmethod
    def _sentence_len_score(avg: float) -> float:
        return 100.0 if 8 <= avg <= 22 else clamp(100 - 5 * (8 - avg if avg < 8 else avg - 22))

    @staticmethod
    def _ownership(text: str) -> Optional[float]:
        toks = tokenize(text)
        i = sum(t in {"i", "i'm", "i've", "i'd", "i'll", "my", "me"} for t in toks)
        we = sum(t in {"we", "we're", "we've", "our", "us"} for t in toks)
        return None if i + we == 0 else min(100.0, i / (i + we) / 0.7 * 100)

    @staticmethod
    def _specificity(text: str) -> float:
        n = max(len(tokenize(text)), 1)
        nums = len(re.findall(r"\d+(?:\.\d+)?", text))
        return clamp(40 + 20 * (nums / n * 100))

    def build(self, candidate: str, responses: list[Response]) -> dict:
        metrics, scores, contradictions = self.conf.analyze(responses)
        sentiments = {r.id: self.sent.score(r.text) for r in responses}
        by_id = {r.id: r for r in responses}

        rows = []
        for rid, m in metrics.items():
            rows.append({"id": rid, "question": by_id[rid].question,
                         "metrics": asdict(m), "scores": asdict(scores[rid]),
                         "sentiment": asdict(sentiments[rid])})

        avg = lambda f: self._mean([f(rid) for rid in metrics])   # noqa: E731
        indicators = {
            "clarity": avg(lambda i: 0.6 * self._sentence_len_score(metrics[i].avg_sentence_len)
                           + 0.4 * scores[i].fluency),
            "fluency": avg(lambda i: scores[i].fluency),
            "assertiveness": avg(lambda i: scores[i].assertiveness),
            "positivity": avg(lambda i: 50 + 50 * sentiments[i].compound),
            "specificity": avg(lambda i: self._specificity(by_id[i].text)),
            "consistency": avg(lambda i: scores[i].consistency),
            "ownership": avg(lambda i: self._ownership(by_id[i].text)) or 50.0,
        }
        indicators = {k: round(v, 1) for k, v in indicators.items()}
        strength = round(sum(indicators[k] * w for k, w in self.INDICATOR_WEIGHTS.items()), 1)

        conf = round(self._mean([s.confidence for s in scores.values()]), 1)
        agg_sent = round(self._mean([s.compound for s in sentiments.values()]), 3)
        wpm = self._mean([m.wpm for m in metrics.values()])
        summary = {
            "overall_confidence": conf,
            "confidence_level": next(n for c, n in LEVELS if conf >= c),
            "overall_sentiment": agg_sent,
            "sentiment_label": ("positive" if agg_sent >= POS_THRESHOLD
                                else "negative" if agg_sent <= NEG_THRESHOLD else "neutral"),
            "communication_strength": strength,
            "avg_words_per_response": round(self._mean([m.word_count for m in metrics.values()]), 1),
            "avg_wpm": round(wpm, 1) if wpm else None,
            "hesitation_rate_per_100w": round(self._mean([m.hesitation_rate for m in metrics.values()]), 2),
            "hedge_rate_per_100w": round(self._mean([m.hedge_rate for m in metrics.values()]), 2),
            "contradiction_count": len(contradictions),
        }
        return {"candidate": candidate, "summary": summary, "indicators": indicators,
                "flags": self._flags(summary, indicators), "responses": rows,
                "contradictions": [asdict(c) for c in contradictions]}

    @staticmethod
    def _flags(s: dict, ind: dict) -> dict:
        red, green = [], []
        if s["hesitation_rate_per_100w"] > 5:
            red.append("Frequent hesitation (fillers, repetitions, pauses)")
        if s["hedge_rate_per_100w"] > 3:
            red.append("Heavy hedging / uncertain language")
        if s["contradiction_count"]:
            red.append(f"{s['contradiction_count']} contradictory statement(s) - verify in follow-up")
        if s["avg_wpm"] and s["avg_wpm"] < 100:
            red.append("Slow speaking pace")
        if s["avg_wpm"] and s["avg_wpm"] > 180:
            red.append("Rushed speaking pace")
        if s["avg_words_per_response"] < 30:
            red.append("Very short answers - limited elaboration")
        if s["sentiment_label"] == "negative":
            red.append("Predominantly negative tone")
        if ind["assertiveness"] >= 75:
            green.append("Assertive, ownership-driven language")
        if ind["fluency"] >= 85:
            green.append("Fluent delivery with minimal fillers")
        if ind["specificity"] >= 70:
            green.append("Specific, quantified examples")
        if s["sentiment_label"] == "positive":
            green.append("Positive, constructive tone")
        if not s["contradiction_count"]:
            green.append("Consistent across answers")
        return {"red": red, "green": green}

    @staticmethod
    def render_text(rep: dict) -> str:
        s, ind = rep["summary"], rep["indicators"]
        bar = lambda v: "#" * int(v / 5) + "." * (20 - int(v / 5))   # noqa: E731
        out = [f"{'=' * 68}", f"BEHAVIORAL INDICATORS REPORT - {rep['candidate']}", "=" * 68,
               f"Overall confidence      : {s['overall_confidence']:5.1f}/100  ({s['confidence_level']})",
               f"Overall sentiment       : {s['overall_sentiment']:+.3f}     ({s['sentiment_label']})",
               f"Communication strength  : {s['communication_strength']:5.1f}/100",
               f"Avg response length     : {s['avg_words_per_response']} words   "
               f"Pace: {s['avg_wpm'] or 'n/a'} wpm",
               f"Hesitation / Hedge rate : {s['hesitation_rate_per_100w']} / "
               f"{s['hedge_rate_per_100w']} per 100 words",
               "", "Communication strength indicators", "-" * 68]
        out += [f"  {k.title():<14} {v:5.1f}  {bar(v)}" for k, v in ind.items()]
        out += ["", "Per-response breakdown", "-" * 68,
                f"  {'ID':<4}{'Conf':>6}{'Level':>10}{'Sent':>8}{'Words':>7}{'WPM':>7}{'Hes/100':>9}{'Hedge/100':>10}"]
        for r in rep["responses"]:
            m, sc, se = r["metrics"], r["scores"], r["sentiment"]
            out.append(f"  {r['id']:<4}{sc['confidence']:>6}{sc['level']:>10}{se['compound']:>+8.2f}"
                       f"{m['word_count']:>7}{str(m['wpm'] or '-'):>7}{m['hesitation_rate']:>9}{m['hedge_rate']:>10}")
        out += ["", "Green flags"] + [f"  + {g}" for g in rep["flags"]["green"]]
        out += ["Red flags"] + ([f"  - {g}" for g in rep["flags"]["red"]] or ["  (none)"])
        for c in rep["contradictions"]:
            out.append(f"  ! [{c['kind']}] {c['response_ids']}: " + "  <->  ".join(c["evidence"]))
        return "\n".join(out)




# --------------------------------------------------------------------------
# Demo data + CLI
# --------------------------------------------------------------------------
DEMO = [
    {"candidate": "Candidate A (Assertive)", "responses": [
        {"id": "Q1", "question": "Tell us about a project you are proud of.",
         "duration_sec": 29,
         "text": ("I led a team of 5 engineers to rebuild our checkout service. I designed the new "
                  "architecture and successfully delivered it two weeks early. We reduced page load "
                  "time by 40% and improved conversion by 12%. I am proud of that result because it "
                  "directly helped our customers, and I definitely want to keep doing this kind of work "
                  "at scale in my next role.")},
        {"id": "Q2", "question": "How do you handle conflict?", "duration_sec": 24,
         "text": ("I address conflict directly and early. When two developers disagreed on an API design, "
                  "I set up a 30 minute session, we compared trade-offs with data, and we agreed on one "
                  "approach. I enjoy these discussions because they make the product stronger, and the "
                  "team stayed motivated throughout.")},
        {"id": "Q3", "question": "Describe your experience.", "duration_sec": 21,
         "text": ("I have 6 years of experience in backend development, mostly Python and Go. I built "
                  "payment services that handle 2 million requests per day and I owned on-call for them. "
                  "I am confident in system design and I keep learning new tools every quarter.")}]},
    {"candidate": "Candidate B (Hesitant)", "responses": [
        {"id": "Q1", "question": "Tell us about a project you are proud of.",
         "duration_sec": 52,
         "text": ("Um, I think, well, it was a... a project about, uh, the checkout thing. I guess we "
                  "maybe improved it? I'm not sure exactly what I did, kind of helped with the, the "
                  "testing, you know. It was probably okay. Basically it was hard and there were some "
                  "problems...")},
        {"id": "Q2", "question": "How do you handle conflict?", "duration_sec": 45,
         "text": ("Uh, I mean, I don't really like conflict. I try to avoid it, I suppose. Sometimes I "
                  "might talk to the manager, but it depends. Honestly I never get into conflicts, "
                  "although one time a colleague blamed me and I was frustrated. I enjoy working with "
                  "people, I think, but I like working solo more.")},
        {"id": "Q3", "question": "Describe your experience.", "duration_sec": 40,
         "text": ("I have, um, 2 years of experience, maybe 3, in development. I hate working in teams "
                  "and I love working in teams, it depends, you know. I'm not sure I am the best fit but "
                  "hopefully I can learn. Perhaps I have 5 years of experience if you count internships.")}]},
]


def run(data: list[dict]) -> list[dict]:
    builder = BehavioralReportBuilder()
    return [builder.build(c["candidate"], [Response(**r) for r in c["responses"]]) for c in data]


def main() -> None:
    ap = argparse.ArgumentParser(description="Confidence & sentiment signal analysis")
    ap.add_argument("--input", help="JSON file with candidates/responses (default: demo data)")
    ap.add_argument("--json", help="write full reports to this JSON file")
    ap.add_argument("--figures", help="directory to write PNG charts")
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8")) if args.input else DEMO
    reports = run(data)
    for rep in reports:
        print(BehavioralReportBuilder.render_text(rep), "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"JSON written to {args.json}")


if __name__ == "__main__":
    main()
