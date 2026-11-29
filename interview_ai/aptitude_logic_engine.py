"""
Day 38 - Aptitude & Logic Evaluation Engine
===========================================
Adds cognitive (reasoning) and situational (judgment) evaluation to the HR
interview. Single-file module covering the three Day 38 deliverables:

  1) Aptitude AI design            -> item generators, ItemBank, AdaptiveSession
       parametric reasoning questions in five families (numerical, sequence,
       deductive, analytical, critical reasoning). Every item carries its answer
       key, one or more IDEAL ANSWER STRUCTURES (solution paths made of steps),
       known misconceptions (distractors) and provisional 2PL IRT parameters.
       Items are machine-checked (answer key recomputed, unique solution,
       ideal answer scores full marks, every distractor scores wrong).
       Questions are asked adaptively (maximum information, content balancing,
       exposure control, stop on precision).
  2) Logical reasoning scoring model -> ReasoningScorer + AbilityEstimator
       per answer: correctness (final answer extracted from a spoken
       transcript), reasoning process (coverage and order of the ideal steps on
       the best-matching path) and problem-solving clarity (ClarityAnalyzer);
       the graded item scores feed a 2PL EAP ability estimate -> 0-100 score
       with a 90% interval. Slips, misconceptions, unsupported answers and
       multiple answers are detected and turned into follow-up probes.
  3) Scenario evaluation framework  -> Scenario bank + ScenarioEvaluator
       situational judgment scenarios with a five-phase ideal response
       structure (Understand, Assess, Act, Communicate, Follow up), weighted
       action components, sequencing rules, stakeholder coverage, negation-aware
       red flags (critical flags cap the score), and a behaviourally anchored
       1-5 level per scenario, rolled up into a competency profile.

build_report() joins both halves into one candidate report (JSON schema
zecpath/aptitude-report/1.0) with a decision-support recommendation and a block
the Day 37 HR scoring engine can take as two extra parameters.

What this is NOT: it does not decide. Recommendations are "Advance",
"Human review" or "Hold - human decision". It never sees name, gender, age,
photo, accent or institution; response time is recorded but never scored.

Pure standard library.

Usage
-----
  python aptitude_logic_engine.py                    # demo, prints reports
  python aptitude_logic_engine.py --json out.json    # also save the JSON output
  python aptitude_logic_engine.py --selftest         # built-in checks
  python aptitude_logic_engine.py --simulate 300     # simulation size (default 300)
  python aptitude_logic_engine.py --input data.json  # score your own transcripts
  python aptitude_logic_engine.py --bank bank.json   # export the item bank only

Input JSON format (list of candidates):
  [{"candidate": "CAND-1",
    "role": {"title": "...", "type": "analytical|technical|customer_facing|leadership"},
    "reasoning": [{"item_id": "NUM-WR-10-15", "text": "transcript ...",
                   "probe_response": "optional answer to the follow-up probe"}],
    "scenarios": [{"scenario_id": "SJT-01", "text": "transcript ..."}]}]

Exit codes: 0 success, 1 a self-test failed, 2 bad input / output path.
"""
import argparse
import hashlib
import itertools
import json
import math
import random
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import date

VERSION = "1.0.0"
REPORT_SCHEMA_ID = "zecpath/aptitude-report/1.0"

# ---------------------------------------------------------------------------
# Configuration (every constant the scores depend on lives here)
# ---------------------------------------------------------------------------
ITEM_SCORE_WEIGHTS = {"correctness": 0.50, "process": 0.35, "clarity": 0.15}
SLIP_PROCESS_MIN = 0.70          # wrong answer + process >= this -> slip
UNSUPPORTED_PROCESS_MAX = 0.25   # right answer + process < this -> unsupported
ADAPTIVE = {"min_items": 5, "max_items": 10, "se_target": 0.50,
            "randomesque": 3, "max_per_family": 3,
            "required_families": ["numerical", "sequence", "deductive",
                                  "analytical", "critical"]}
SJT_WEIGHTS = {"coverage": 0.55, "sequencing": 0.15, "justification": 0.10,
               "stakeholders": 0.10, "clarity": 0.10}
SJT_CRITICAL_CAP = 35.0
SJT_PENALTY_CAP = 0.40
SJT_BASE_SD = 12.0               # per-scenario measurement error (points)
BARS_CUTS = [25, 45, 65, 82]     # score -> level 1..5
ROLE_PROFILES = {
    "default":         {"logical_reasoning": 0.50, "situational_judgment": 0.50},
    "analytical":      {"logical_reasoning": 0.65, "situational_judgment": 0.35},
    "customer_facing": {"logical_reasoning": 0.35, "situational_judgment": 0.65},
    "leadership":      {"logical_reasoning": 0.40, "situational_judgment": 0.60},
}
DECISION = {"advance_lower_bound": 60.0, "hold_upper_bound": 40.0}
PROTECTED_KEYS = {"name", "gender", "age", "dob", "photo", "accent", "nationality",
                  "religion", "caste", "marital_status", "institution", "college"}

INTERVIEWER_SCRIPT = (
    "I'll ask a few short reasoning questions. Please think aloud - I'm more "
    "interested in how you get to the answer than in speed. There is no penalty "
    "for taking your time or for correcting yourself.")

NAMES = ["Asha", "Ben", "Chen", "Dev", "Ela", "Farah", "Gita", "Hugo", "Ivan",
         "Jin", "Kofi", "Lena"]
TERMS = [("blips", "dorns", "zams"), ("pluffs", "kets", "vorns"),
         ("glims", "tavs", "mogs"), ("wems", "rulbs", "fosks")]


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------
_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_ORD_SPECIAL = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
                8: "eighth", 9: "ninth", 12: "twelfth"}


def num_word(n):
    n = int(n)
    if n < 20:
        return [w for w, v in _UNITS.items() if v == n][0]
    if n < 100:
        t = [w for w, v in _TENS.items() if v == n - n % 10][0]
        return t if n % 10 == 0 else f"{t}-{num_word(n % 10)}"
    return str(n)


def ordinal_word(n):
    n = int(n)
    if n in _ORD_SPECIAL:
        return _ORD_SPECIAL[n]
    if n < 20:
        return num_word(n) + "th"
    if n < 100 and n % 10 == 0:
        return num_word(n)[:-1] + "ieth"
    if n < 100:
        return num_word(n - n % 10) + "-" + ordinal_word(n % 10)
    return f"{n}th"


def fmt(v):
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def sat(x, k):
    """Saturating curve 0..1: evidence counts, with diminishing returns."""
    return 1.0 - math.exp(-max(0.0, x) / k)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


_SENT_RE = re.compile(r"[^.!?]+(?:[.!?]+(?=\s|$)|$)|[^.!?]*\d\.\d[^.!?]*[.!?]?")


def sentences(text):
    """Sentence spans; a '.' between digits (12.5) never splits."""
    out, start = [], 0
    for m in re.finditer(r"[.!?]+(?=\s|$)", text):
        seg = text[start:m.end()]
        if seg.strip():
            out.append((start, m.end(), seg))
        start = m.end()
    if text[start:].strip():
        out.append((start, len(text), text[start:]))
    return out


_ORD_TO_N = {ordinal_word(n): n for n in range(2, 100)}
_ORD_TO_N.update({"half": 2, "quarter": 4, "halves": 2, "quarters": 4})
_NUM_TOKEN = re.compile(r"[a-z]+(?:-[a-z]+)?|\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?",
                        re.I)


def extract_numbers(text):
    """All numbers in a (spoken) transcript as (value, start, end).
    Handles 12, 12.5, 1/10, 'thirty-three', 'twelve point five',
    'two and a half', 'one sixth', 'a quarter'."""
    toks = [(m.group(0).lower(), m.start(), m.end()) for m in _NUM_TOKEN.finditer(text)]
    out, i = [], 0
    while i < len(toks):
        t, s, e = toks[i]
        if t[0].isdigit():
            if "/" in t:
                a, b = [float(x) for x in re.split(r"\s*/\s*", t)]
                val = a / b if b else None
            else:
                val = float(t)
            if val is not None:
                j = i + 1
                if (j + 2 < len(toks) + 0 and j + 2 <= len(toks) - 1 and toks[j][0] == "and"
                        and toks[j + 1][0] == "a" and toks[j + 2][0] == "half"):
                    val, e, j = val + 0.5, toks[j + 2][2], j + 3
                out.append((val, s, e))
                i = j
                continue
        # "one sixth" / "a quarter"
        if t in ("one", "a") and i + 1 < len(toks) and toks[i + 1][0] in _ORD_TO_N:
            out.append((1.0 / _ORD_TO_N[toks[i + 1][0]], s, toks[i + 1][2]))
            i += 2
            continue
        parts = t.split("-")
        if all(p in _UNITS or p in _TENS for p in parts) or t in ("hundred", "thousand"):
            total, cur, j, end = 0.0, 0.0, i, e
            dec = None
            while j < len(toks):
                if j > i and text[toks[j - 1][2]:toks[j][1]].strip():
                    break
                w = toks[j][0]
                ps = w.split("-")
                if all(p in _UNITS or p in _TENS for p in ps):
                    if dec is not None:
                        dec += str(_UNITS.get(w, 0))
                    else:
                        cur += sum(_UNITS.get(p, 0) + _TENS.get(p, 0) for p in ps)
                elif w == "hundred" and dec is None:
                    cur = max(cur, 1) * 100
                elif w == "thousand" and dec is None:
                    total += max(cur, 1) * 1000
                    cur = 0
                elif w == "point" and dec is None and j + 1 < len(toks) \
                        and toks[j + 1][0] in _UNITS:
                    dec = ""
                elif (w == "and" and j + 2 < len(toks) and toks[j + 1][0] == "a"
                      and toks[j + 2][0] == "half" and dec is None):
                    cur += 0.5
                    end = toks[j + 2][2]
                    j += 3
                    break
                elif w == "and" and j + 1 < len(toks) and toks[j + 1][0].split("-")[0] in _UNITS \
                        and cur >= 100:
                    pass
                else:
                    break
                end = toks[j][2]
                j += 1
            val = total + cur + (float("0." + dec) if dec else 0.0)
            out.append((val, s, end))
            i = max(j, i + 1)
            continue
        i += 1
    return out


def has_number(text, value, nums=None):
    nums = extract_numbers(text) if nums is None else nums
    for v, s, e in nums:
        if abs(v - value) <= 1e-6 + 0.005 * abs(value):
            return (s, e)
    return None


_NEG_RE = re.compile(r"\b(not|never|no|without|avoid|instead of|rather than)\b|n't\b", re.I)


def is_negated(text, start):
    """True when a negator sits in the same clause, within 5 words before start."""
    window = text[max(0, start - 60):start]
    window = re.split(r"[.,;!?]|\bbut\b", window)[-1]
    tail = " ".join(window.split()[-5:])
    return bool(_NEG_RE.search(tail))


def snippet(text, s, e, pad=35):
    a, b = max(0, s - pad), min(len(text), e + pad)
    return ("..." if a else "") + text[a:b].strip() + ("..." if b < len(text) else "")


def match_cue(cue, text, nums, sents, neg_check=False):
    """Evaluate one cue. Returns (strength, position, evidence) or (0, None, None)."""
    kind = cue[0]
    if kind == "re":
        for m in re.finditer(cue[1], text, re.I):
            if neg_check and is_negated(text, m.start()):
                continue
            return cue[2], m.start(), snippet(text, m.start(), m.end())
    elif kind == "num":
        hit = has_number(text, cue[1], nums)
        if hit:
            return cue[2], hit[0], snippet(text, *hit)
    elif kind == "nums":
        hits = [has_number(text, v, nums) for v in cue[1]]
        hits = [h for h in hits if h]
        if len(hits) >= cue[2]:
            s = min(h[0] for h in hits)
            return cue[3], s, snippet(text, s, max(h[1] for h in hits))
    elif kind == "re_all":
        ms = [re.search(p, text, re.I) for p in cue[1]]
        if all(ms):
            s = min(m.start() for m in ms)
            return cue[2], s, snippet(text, s, max(m.end() for m in ms))
    elif kind == "sent":
        for a, b, seg in sents:
            ms = [re.search(p, seg, re.I) for p in cue[1]]
            if all(ms):
                return cue[2], a, snippet(text, a, b, pad=0)
    return 0.0, None, None


def best_cue(cues, text, nums, sents, neg_check=False):
    best = (0.0, None, None)
    for c in cues:
        r = match_cue(c, text, nums, sents, neg_check)
        if r[0] > best[0] or (r[0] == best[0] and r[0] > 0 and r[1] < best[1]):
            best = r
    return best


# ---------------------------------------------------------------------------
# 1) Aptitude AI design - item model and generators
# ---------------------------------------------------------------------------
@dataclass
class Step:
    id: str
    label: str
    weight: float
    cues: list
    say: str
    key: bool = False           # for concept items: this step decides correctness


@dataclass
class Item:
    id: str
    family: str                 # numerical / sequence / deductive / analytical / critical
    template: str
    stem: str
    kind: str                   # number / choice / entity / concept
    answer: object
    a: float                    # 2PL discrimination (provisional until calibrated)
    b: float                    # 2PL difficulty (provisional until calibrated)
    paths: dict                 # path name -> [Step]
    answer_say: str
    distractors: list = field(default_factory=list)   # (value, misconception, say)
    accept: list = field(default_factory=list)        # (value, required context regex)
    signed: bool = False
    entities: list = field(default_factory=list)
    expected_words: tuple = (30, 160)
    meta: dict = field(default_factory=dict)

    def prob(self, theta):
        return 1.0 / (1.0 + math.exp(-self.a * (theta - self.b)))

    def info(self, theta):
        p = self.prob(theta)
        return self.a * self.a * p * (1 - p)

    def ideal_answer(self, path=None):
        path = path or next(iter(self.paths))
        return " ".join([s.say for s in self.paths[path]] + ([self.answer_say] if self.answer_say else []))

    def to_dict(self, detail=False):
        d = {"id": self.id, "family": self.family, "template": self.template,
             "stem": self.stem, "kind": self.kind, "answer": self.answer,
             "irt": {"a": round(self.a, 2), "b": round(self.b, 2), "status": "provisional"},
             "ideal_structure": {p: [{"id": s.id, "label": s.label, "weight": s.weight,
                                      **({"key": True} if s.key else {})} for s in steps]
                                 for p, steps in self.paths.items()},
             "misconceptions": [{"answer": v, "label": lab} for v, lab, _ in self.distractors],
             "expected_words": list(self.expected_words)}
        if detail:
            d["ideal_answer"] = {p: self.ideal_answer(p) for p in self.paths}
            d["cues"] = {p: {s.id: [list(c) for c in s.cues] for s in steps}
                         for p, steps in self.paths.items()}
        return d


def _frac_re(n, d):
    return rf"\b{n}\s*(/|over|by)\s*{d}\b"


def _frac_words(n, d):
    return rf"\b({num_word(n)}|a)[- ]{ordinal_word(d)}s?\b" if n == 1 else \
        rf"\b{num_word(n)}[- ]{ordinal_word(d)}s\b"


def gen_work_rate(a, b):
    T = a * b // (a + b)
    L = a * b // math.gcd(a, b)
    ua, ub = L // a, L // b
    s = ua + ub
    rates = [
        Step("R1", "Convert each time into a daily work rate", 0.35,
             [("re_all", [rf"({_frac_re(1, a)}|{_frac_words(1, a)})",
                          rf"({_frac_re(1, b)}|{_frac_words(1, b)})"], 1.0),
              ("re", r"\brate\b|per day|each day|in (one|a) day", 0.5)],
             f"A does 1/{a} of the job per day and B does 1/{b} per day."),
        Step("R2", "Add the two rates", 0.35,
             [("re", _frac_re(s, L), 1.0), ("re", _frac_re(1, T), 1.0),
              ("re", _frac_words(1, T), 1.0),
              ("re", r"(add|adding|plus|combined|together|sum).{0,40}(rate|1\s*/)", 0.6)],
             f"Adding the rates gives {s}/{L}, which is 1/{T} of the job per day."),
        Step("R3", "Invert the combined rate to get the time", 0.30,
             [("re", r"recipro|invert|flip|one over|1 over|divided by|1\s*/\s*\(", 1.0)],
             "Taking the reciprocal of the combined rate gives the time."),
    ]
    units = [
        Step("U1", "Take the total work as the LCM of the two times", 0.25,
             [("re", rf"\b{L}\b.{{0,25}}(units?|pieces|tasks|parts)|\blcm\b|least common multiple|total work", 1.0)],
             f"Take the total work as {L} units."),
        Step("U2", "Work out units per day for each worker", 0.25,
             [("re_all", [rf"\b{ua}\b.{{0,30}}(units?|per day|a day)",
                          rf"\b{ub}\b.{{0,30}}(units?|per day|a day)"], 1.0)],
             f"A does {ua} units per day and B does {ub} units per day."),
        Step("U3", "Add them to get combined units per day", 0.25,
             [("re", rf"\b{s}\b.{{0,30}}(units?|per day|a day)|(together|combined).{{0,30}}\b{s}\b", 1.0)],
             f"Together they do {s} units per day."),
        Step("U4", "Divide total work by the combined rate", 0.25,
             [("re", rf"\b{L}\s*(/|divided by|over)\s*{s}\b", 1.0)],
             f"{L} divided by {s} gives the time."),
    ]
    dis = []
    for v, lab in [((a + b) / 2, "averaged the two times"), (a + b, "added the two times"),
                   (abs(a - b), "subtracted the two times")]:
        if abs(v - T) > 1e-9 and all(abs(v - d[0]) > 1e-9 for d in dis):
            dis.append((v, lab, f"So the answer is {fmt(v)} days."))
    return Item(
        id=f"NUM-WR-{a}-{b}", family="numerical", template="work_rate",
        stem=(f"Worker A can finish a job in {a} days and worker B can finish the same "
              f"job in {b} days. Working together at the same rates, how many days "
              f"will they take?"),
        kind="number", answer=T, a=1.4, b=round(-0.9 + 0.35 * math.log2(L / 6), 2),
        paths={"rates": rates, "work_units": units},
        answer_say=f"So the answer is {T} days.", distractors=dis,
        expected_words=(25, 150), meta={"a_days": a, "b_days": b, "lcm": L})


def gen_percent_change(p, q):
    up = 100 + p
    dn = up * q // 100
    fin = up - dn
    net = fin - 100
    m1, m2, m3 = 1 + p / 100, 1 - q / 100, fin / 100
    compare = Step("P4", "Compare the result with the original", 0.20,
                   [("re", r"compared?|original|\bstart|\bnet\b|overall|than (it was|before)", 0.8)],
                   "Compared with the original 100, that is the net change.")
    base = [
        Step("P1", "Assume a convenient starting value of 100", 0.20,
             [("re", r"(assume|suppose|say|let|take|imagine|start).{0,30}\b100\b", 1.0),
              ("num", 100, 0.5)], "Suppose the price is 100."),
        Step("P2", "Apply the increase", 0.25, [("num", up, 1.0)],
             f"After a {p}% increase it becomes {up}."),
        Step("P3", "Apply the decrease to the new, larger value", 0.35,
             ([("num", fin, 1.0)] if fin != 100 else [])
             + [("re", rf"\b{q}\s*(%|percent)\s*(of|off)\s*(the new )?{up}\b", 1.0),
                ("num", dn, 0.7)],
             f"Then {q}% of {up} is {dn}, so it falls to {fin}."),
        compare,
    ]
    mult = [
        Step("M1", "Write the increase as a multiplier", 0.25, [("num", m1, 1.0)],
             f"An increase of {p}% means multiplying by {fmt(m1)}."),
        Step("M2", "Write the decrease as a multiplier", 0.25, [("num", m2, 1.0)],
             f"A decrease of {q}% means multiplying by {fmt(m2)}."),
        Step("M3", "Multiply the two factors", 0.30, [("num", m3, 1.0)],
             f"{fmt(m1)} times {fmt(m2)} is {fmt(m3)}."),
        compare,
    ]
    if net < 0:
        say = f"So the answer is a {abs(net)}% decrease."
    elif net > 0:
        say = f"So the answer is a {net}% increase."
    else:
        say = "So the answer is no change, 0%."
    dis = []
    for v, lab in [(p - q, "assumed the percentages simply add or cancel"),
                   (-net, "got the direction of the change wrong")]:
        if v != net and all(v != d[0] for d in dis):
            word = "decrease" if v < 0 else "increase"
            dis.append((v, lab, f"So the answer is a {abs(v)}% {word}." if v else
                        "So the answer is no change, 0%."))
    return Item(
        id=f"NUM-PC-{p}-{q}", family="numerical", template="percent_change",
        stem=(f"A price is increased by {p}% and then the new price is decreased by "
              f"{q}%. What is the overall percentage change from the original price?"),
        kind="number", answer=net, signed=True, a=1.4,
        b=round(-0.3 + 0.3 * (p != q) + 0.6 * (net == 0) + 0.25 * (max(p, q) >= 50), 2),
        paths={"base_100": base, "multipliers": mult}, answer_say=say, distractors=dis,
        accept=[(fin, r"of (the )?(original|start|starting|initial|what it was)")] if fin != net else [],
        expected_words=(25, 150), meta={"p": p, "q": q, "final_value": fin})


def gen_series_diff(start, d0, k, n=5):
    terms, diffs = [start], []
    for i in range(n - 1):
        diffs.append(d0 + i * k)
        terms.append(terms[-1] + diffs[-1])
    nd = d0 + (n - 1) * k
    ans = terms[-1] + nd
    kw = num_word(k)
    steps = [
        Step("D1", "Compute the differences between consecutive terms", 0.35,
             [("nums", diffs, max(2, len(diffs) - 1), 1.0),
              ("re", r"differen|gaps?\b|jumps?\b", 0.5)],
             f"The differences are {', '.join(map(str, diffs))}."),
        Step("D2", "Find the rule in the differences", 0.35,
             [("re", rf"(differences?|gaps?|jumps?|they).{{0,40}}(go(es)? up|increas|grow|rise)\w*.{{0,15}}\b({k}|{kw})\b", 1.0),
              ("re", r"second differen|constant (second )?differen", 1.0),
              ("re", r"(go(es)? up|increas|grow|rise)\w*.{0,20}(each time|every time|by more)", 0.5)],
             f"The differences go up by {k} each time."),
        Step("D3", "Extend the rule to the next difference", 0.30,
             [("re", rf"next (difference|gap|jump|step).{{0,20}}\b({nd}|{num_word(nd)})\b", 1.0),
              ("re", rf"(plus|add|\+)\s*({nd}|{num_word(nd)})\b", 0.8)],
             f"So the next difference is {nd}."),
    ]
    dis = [(terms[-1] + diffs[-1], "repeated the last difference instead of extending the rule",
            f"So the answer is {terms[-1] + diffs[-1]}.")]
    return Item(
        id=f"SEQ-DF-{start}-{d0}-{k}", family="sequence", template="series_differences",
        stem=f"What number comes next in the series {', '.join(map(str, terms))}, ... ?",
        kind="number", answer=ans, a=1.2,
        b=round(-0.8 + 0.2 * (k - 1) + 0.1 * (start > 4) + 0.1 * (d0 > 2), 2),
        paths={"differences": steps}, answer_say=f"So the answer is {ans}.",
        distractors=dis, expected_words=(15, 120),
        meta={"terms": terms, "differences": diffs})


def gen_series_double(start, c, n=4):
    terms = [start]
    for _ in range(n - 1):
        terms.append(2 * terms[-1] + c)
    ans = 2 * terms[-1] + c
    steps = [
        Step("X1", "Notice that each term roughly doubles", 0.35,
             [("re", r"doubl|times (2|two)|twice|multipl\w*.{0,10}\b(2|two)\b", 1.0)],
             "Each term is about double the previous one."),
        Step("X2", "Find the constant that is added after doubling", 0.35,
             [("re", rf"(plus|add|\+)\s*({c}|{num_word(c)})\b|({c}|{num_word(c)}) more than", 1.0)],
             f"Exactly, each term is double the previous term plus {c}."),
        Step("X3", "Apply the rule to the last term", 0.30,
             [("num", 2 * terms[-1], 1.0)], f"Double {terms[-1]} is {2 * terms[-1]}."),
    ]
    return Item(
        id=f"SEQ-DB-{start}-{c}", family="sequence", template="series_double_plus",
        stem=f"What number comes next in the series {', '.join(map(str, terms))}, ... ?",
        kind="number", answer=ans, a=1.2, b=round(0.3 + 0.15 * (c > 1), 2),
        paths={"double_plus": steps}, answer_say=f"So the answer is {ans}.",
        distractors=[(2 * terms[-1], "doubled but forgot the added constant",
                      f"So the answer is {2 * terms[-1]}.")],
        expected_words=(15, 120), meta={"terms": terms})


SYLLOGISM_FORMS = {
    # form: (premise 1, premise 2, question, valid?, difficulty b)
    "F1": ("All {X} are {Y}.", "All {Y} are {Z}.", "all {X} are {Z}", True, -1.0),
    "F2": ("All {X} are {Y}.", "Some {Y} are {Z}.", "some {X} are {Z}", False, 0.4),
    "F3": ("No {X} are {Y}.", "All {Z} are {X}.", "no {Z} are {Y}", True, 0.5),
    "F4": ("All {X} are {Y}.", "No {Z} are {X}.", "no {Z} are {Y}", False, 0.9),
    "F5": ("Some {X} are {Y}.", "Some {Y} are {Z}.", "some {X} are {Z}", False, 0.1),
}


def gen_syllogism(form, ti):
    X, Y, Z = TERMS[ti]
    p1, p2, q, valid, b = SYLLOGISM_FORMS[form]
    t = {"X": X, "Y": Y, "Z": Z}
    xs, ys, zs = (rf"\b{w[:-1]}s?\b" for w in (X, Y, Z))
    sx, sy, sz = X[:-1], Y[:-1], Z[:-1]
    link = Step("L1", "Identify the linking (middle) term", 0.30,
                [("re", rf"(link|connect|middle|shared|common|overlap)\w*.{{0,40}}{ys}|{ys}.{{0,40}}(link|connect|middle|shared|common)", 1.0)],
                f"The {Y} are the linking term.")
    if valid:
        chain_re = (rf"(all|every|each) {xs}.{{0,60}}{ys}.{{0,80}}{zs}" if form == "F1"
                    else rf"(all|every|each) {zs}.{{0,60}}{xs}.{{0,80}}{ys}")
        chain_say = (f"Every {sx} is a {sy}, and every {sy} is a {sz}, so every {sx} is inside the {Z}."
                     if form == "F1" else
                     f"Every {sz} is a {sx}, and no {sx} is a {sy}, so no {sz} can be a {sy}.")
        steps = [link,
                 Step("V2", "Chain the two premises", 0.40, [("re", chain_re, 1.0)], chain_say),
                 Step("V3", "Show the premises leave no other possibility", 0.30,
                      [("re", r"no other (possibility|way|option)|\bmust\b|has to|forced|guaranteed|\balways\b|can'?t be", 1.0)],
                      "The premises leave no other possibility.")]
        answer, say = "yes", "So yes, it follows."
        dis = [("no", "did not chain the two premises", "So no, it does not follow.")]
    else:
        picture = {
            "F2": f"Picture a large circle of {Y}, with the {X} on one side and the {Z} on the other side.",
            "F4": f"Picture a large circle of {Y} with the {X} inside it and a {sz} in the part of the circle outside the {X}.",
            "F5": f"Picture a circle of {Y} where the {X} overlap one side and the {Z} overlap the other side.",
        }[form]
        gap = {
            "F2": f"The {Y} that are {Z} could all be ones that are not {X}.",
            "F4": f"So a {sz} could still be a {sy} that is not a {sx}.",
            "F5": f"The {Y} that are {Z} could be different {Y} from the ones that are {X}.",
        }[form]
        steps = [link,
                 Step("N2", "Build a counterexample (picture the sets)", 0.35,
                      [("re", r"counter.?example|picture|imagine|diagram|venn|circle|for example", 1.0),
                       ("re", r"could be|might be|may be|possible", 0.6)], picture),
                 Step("N3", "Explain why the premises do not force the conclusion", 0.35,
                      [("re", rf"(not|none of the|isn'?t|aren'?t|outside( of)?( the)?) (a |an )?{xs}", 1.0),
                       ("re", rf"(different|other|separate|another) {ys}", 1.0),
                       ("re", r"doesn'?t (tell|say|guarantee)|nothing (links|connects|forces|guarantees)", 0.8)],
                      gap)]
        answer, say = "no", "So no, it does not necessarily follow."
        dis = [("yes", "assumed a shared middle term forces an overlap", "So yes, it must follow.")]
    stem = (" ".join([p1.format(**t), p2.format(**t)])
            + f" Does it necessarily follow that {q.format(**t)}?")
    return Item(id=f"DED-{form}-{X.upper()}", family="deductive", template=f"syllogism_{form}",
                stem=stem, kind="choice", answer=answer, a=1.5, b=b,
                paths={"sets": steps}, answer_say=say, distractors=dis,
                expected_words=(15, 140), meta={"form": form, "valid": valid, "terms": [X, Y, Z]})


# --- seating (analytical) items: generated, then verified to have one solution ---
def _clue_ok(clue, order):
    pos = {p: i + 1 for i, p in enumerate(order)}
    n = len(order)
    t = clue[0]
    if t == "seat":
        return pos[clue[1]] == clue[2]
    if t == "end":
        return pos[clue[1]] in (1, n)
    if t == "not_end":
        return pos[clue[1]] not in (1, n)
    if t == "right_of":       # clue[2] immediately right of clue[1]
        return pos[clue[2]] == pos[clue[1]] + 1
    if t == "not_adjacent":
        return abs(pos[clue[1]] - pos[clue[2]]) > 1
    if t == "left_of":
        return pos[clue[1]] < pos[clue[2]]
    raise ValueError(t)


def seating_solutions(people, clues):
    return [o for o in itertools.permutations(people) if all(_clue_ok(c, o) for c in clues)]


def _clue_text(c):
    t = c[0]
    return {"seat": lambda: f"{c[1]} sits in seat {c[2]}.",
            "end": lambda: f"{c[1]} sits at one of the two ends.",
            "not_end": lambda: f"{c[1]} does not sit at either end.",
            "right_of": lambda: f"{c[2]} sits immediately to the right of {c[1]}.",
            "not_adjacent": lambda: f"{c[1]} and {c[2]} do not sit next to each other.",
            "left_of": lambda: f"{c[1]} sits somewhere to the left of {c[2]}."}[t]()


def build_seating_item(item_id, people, clues, ask_seat):
    sols = seating_solutions(people, clues)
    if len(sols) != 1:
        raise ValueError(f"{item_id}: {len(sols)} solutions")
    order = sols[0]
    ans = order[ask_seat - 1]
    steps = []
    seat = [c for c in clues if c[0] == "seat"]
    end = [c for c in clues if c[0] == "end"]
    adj = [c for c in clues if c[0] == "right_of"]
    if seat:
        p, i = seat[0][1], seat[0][2]
        steps.append(Step("E1", "Place the fixed-seat clue first", 0.20,
                          [("re", rf"\b{p}\b.{{0,30}}\b({i}|{num_word(i)}|{ordinal_word(i)})\b", 1.0)],
                          f"{p} is in seat {i}."))
    if end:
        p = end[0][1]
        steps.append(Step("E2", "Split into cases for the 'end' clue", 0.25,
                          [("re", rf"(if|suppose|say|case|either)\W.{{0,15}}\b{p}\b.{{0,40}}(seat|end|left|right)", 1.0),
                           ("re", r"two cases|both cases|either end", 1.0), ("re", r"\bends?\b", 0.5)],
                          f"If {p} is at one end, there are two cases to check, seat 1 and seat {len(people)}."))
    if adj:
        p, q = adj[0][1], adj[0][2]
        steps.append(Step("E3", "Place the adjacent pair as one block", 0.25,
                          [("sent", [rf"\b{p}\b", rf"\b{q}\b",
                                     r"together|pair|next to|beside|adjacent|right of|\b\d\b.{0,15}\b\d\b"], 1.0)],
                          f"{p} and {q} sit together as a pair."))
    steps.append(Step("E4", "Eliminate the case that breaks a clue", 0.30,
                      [("re", r"breaks?|violat|contradict|impossible|rules? (it )?out|ruled out|can'?t|cannot|not allowed|doesn'?t work|fails", 1.0)],
                      "One case breaks a clue, so it is ruled out."))
    tot = sum(s.weight for s in steps)
    for s in steps:
        s.weight = round(s.weight / tot, 3)
    others = [o for o in people if o != ans]
    wrong = [o for o in others if any(o == s[ask_seat - 1] for s in
                                      seating_solutions(people, clues[:-1]))] or others
    stem = (f"{len(people)} people, {', '.join(people[:-1])} and {people[-1]}, sit in a row "
            f"of seats numbered 1 to {len(people)} from left to right. "
            + " ".join(_clue_text(c) for c in clues)
            + f" Who sits in seat {ask_seat}?")
    return Item(id=item_id, family="analytical", template="seating", stem=stem, kind="entity",
                answer=ans, a=1.3, b=round(0.1 + 0.12 * len(clues) + 0.1 * (not seat), 2),
                paths={"case_analysis": steps}, answer_say=f"So the answer is {ans}.",
                distractors=[(wrong[0], "stopped before checking every clue",
                              f"So the answer is {wrong[0]}.")],
                entities=list(people), expected_words=(30, 180),
                meta={"clues": [list(c) for c in clues], "solution": list(order),
                      "ask_seat": ask_seat})


def gen_seating(rng, idx):
    people = rng.sample(NAMES, 5)
    order = people[:]
    rng.shuffle(order)
    pos = {p: i + 1 for i, p in enumerate(order)}
    pool = []
    for p in people:
        pool.append(("end",) + (p,) if pos[p] in (1, 5) else ("not_end", p))
        pool.append(("seat", p, pos[p]))
    for p, q in itertools.permutations(people, 2):
        if pos[q] == pos[p] + 1:
            pool.append(("right_of", p, q))
        elif abs(pos[p] - pos[q]) > 1 and p < q:
            pool.append(("not_adjacent", p, q))
        if pos[p] < pos[q] - 1:
            pool.append(("left_of", p, q))
    rng.shuffle(pool)
    clues, n_sol = [], 120
    for c in pool:
        if c[0] == "seat" and any(x[0] == "seat" for x in clues):
            continue
        k = len(seating_solutions(people, clues + [c]))
        if k < n_sol:
            clues.append(c)
            n_sol = k
        if n_sol == 1:
            break
    given = {c[2] for c in clues if c[0] == "seat"}
    ask = rng.choice([s for s in (3, 2, 4, 1, 5) if s not in given][:3])
    h = hashlib.sha1(json.dumps([order, clues]).encode()).hexdigest()[:6].upper()
    return build_seating_item(f"ANA-SEAT-{h}", people, clues, ask)


DEMO_SEATING = (["Asha", "Ben", "Chen", "Dev", "Ela"],
                [("seat", "Ela", 2), ("end", "Ben"), ("right_of", "Asha", "Dev"),
                 ("not_end", "Chen")], 3)

CRITICAL_ITEMS = [
    {"id": "CRT-01", "b": 0.2, "subject": "causal claim",
     "stem": ("After a cafe started playing slower music, the average customer visit grew "
              "from 30 to 40 minutes. The owner concludes that the music made customers stay "
              "longer. What is the biggest weakness in this reasoning, and how would you test it?"),
     "K1": (r"(conclu|claim|assum|saying|believes?)\w*.{0,50}(music|caus|because of)",
            "The owner concludes that the music caused people to stay longer."),
     "K2": (r"(other|another|alternative|different) (reasons?|explanations?|factors?|causes?|things?)|something else|season|weather|winter|summer|holiday|menu|price|wi-?fi|seating|different customers|coincid|correlat",
            "But another explanation is possible, for example the season or a new menu."),
     "K3": (r"\btest|compar|control group|experiment|a/?b\b|alternate|switch|randomi|same (period|months?)|other (days|branch)|before and after",
            "To test it, compare visit length on days with and without the slow music.")},
    {"id": "CRT-02", "b": 0.5, "subject": "sampling bias",
     "stem": ("An app surveyed the users who opened its newsletter; 90% of them said they like "
              "the new design. Management concludes that 90% of all users like it. What is "
              "wrong with this conclusion, and how would you check it?"),
     "K1": (r"(conclu|claim|assum|management|saying)\w*.{0,50}(all|every|90)",
            "Management concludes that 90% of all users like the design."),
     "K2": (r"sample|representative|biased?|only (the )?(people|users|those|readers)|engaged|self.?select|not all users|subset|skew|fans|loyal",
            "But the sample is biased, because only engaged users open the newsletter."),
     "K3": (r"random|representative sample|in.?app|\bcompar|broader|all users|every user",
            "To check it, survey randomly chosen users from the whole user base inside the app.")},
    {"id": "CRT-03", "b": 0.9, "subject": "selection / reverse causation",
     "stem": ("Employees who attend optional training are promoted more often, so the company "
              "plans to make training mandatory to increase promotions. What assumption does "
              "this plan rely on, and why might it fail?"),
     "K1": (r"(assum|conclu|plan|relies|believes?)\w*.{0,50}(training|caus|promot)",
            "The plan assumes that the training causes the promotions."),
     "K2": (r"motivat|ambitio|already|self.?select|reverse|the kind of (people|employees)|high performers|better employees|choose to|other factor|correlat",
            "But motivated employees choose to attend, so the link may come from who attends."),
     "K3": (r"\bcompar|randomi|experiment|pilot|control|track|before and after|similar employees",
            "To test it, run a pilot and compare similar employees with and without training.")},
]


def gen_critical(spec):
    K4 = (r"(can'?t|cannot|not|doesn'?t|does not)\s.{0,20}(conclude|prove|say|tell|be sure|know|mean|work)",
          "So we cannot conclude the claim yet.")
    steps = [Step("K1", "Identify the conclusion being drawn", 0.20, [("re", spec["K1"][0], 1.0)], spec["K1"][1]),
             Step("K2", f"Name the flaw ({spec['subject']})", 0.40, [("re", spec["K2"][0], 1.0)], spec["K2"][1], key=True),
             Step("K3", "Propose a way to test or check it", 0.25, [("re", spec["K3"][0], 1.0)], spec["K3"][1]),
             Step("K4", "State what can and cannot be concluded", 0.15, [("re", K4[0], 1.0)], K4[1])]
    return Item(id=spec["id"], family="critical", template="argument_flaw", stem=spec["stem"],
                kind="concept", answer=spec["subject"], a=1.1, b=spec["b"],
                paths={"argument_analysis": steps}, answer_say="",
                distractors=[("accepts the argument", "accepted the conclusion without questioning it",
                              "I think the conclusion is reasonable.")],
                expected_words=(30, 180))


WORK_RATE_PAIRS = [(10, 15), (12, 6), (12, 24), (20, 30), (18, 9), (21, 28), (36, 45),
                   (40, 60), (15, 30), (30, 45)]
PERCENT_PAIRS = [(20, 20), (10, 10), (50, 50), (30, 20), (20, 25), (25, 20), (40, 25),
                 (60, 50), (10, 20), (50, 20)]
SERIES_DIFF = [(3, 2, 2), (1, 1, 1), (2, 3, 2), (5, 2, 3), (4, 1, 2), (10, 3, 3), (7, 4, 2)]
SERIES_DOUBLE = [(2, 1), (3, 1), (1, 2), (2, 3)]
FORM_A = ["NUM-WR-10-15", "NUM-PC-20-20", "SEQ-DF-3-2-2", "DED-F2-BLIPS",
          "ANA-SEAT-DEMO", "CRT-01"]


class ItemBank:
    """All items, generated deterministically from a seed, then quality-checked."""

    def __init__(self, seed=38, n_seating=9):
        rng = random.Random(seed)
        items = [gen_work_rate(a, b) for a, b in WORK_RATE_PAIRS]
        items += [gen_percent_change(p, q) for p, q in PERCENT_PAIRS]
        items += [gen_series_diff(*s) for s in SERIES_DIFF]
        items += [gen_series_double(*s) for s in SERIES_DOUBLE]
        items += [gen_syllogism(f, ti) for f in SYLLOGISM_FORMS for ti in (0, 1)]
        items.append(build_seating_item("ANA-SEAT-DEMO", *DEMO_SEATING))
        seen = set()
        while len([i for i in items if i.template == "seating"]) < n_seating + 1:
            it = gen_seating(rng, len(items))
            if it.id not in seen:
                seen.add(it.id)
                items.append(it)
        items += [gen_critical(s) for s in CRITICAL_ITEMS]
        self.items = {i.id: i for i in items}
        self.seed = seed

    def __getitem__(self, k):
        return self.items[k]

    def __iter__(self):
        return iter(self.items.values())

    def __len__(self):
        return len(self.items)

    def fingerprint(self):
        blob = json.dumps([i.to_dict() for i in self], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def summary(self):
        fam = {}
        for i in self:
            f = fam.setdefault(i.family, {"items": 0, "templates": set(), "b": []})
            f["items"] += 1
            f["templates"].add(i.template)
            f["b"].append(i.b)
        return {k: {"items": v["items"], "templates": sorted(v["templates"]),
                    "b_min": min(v["b"]), "b_max": max(v["b"])} for k, v in fam.items()}

    def quality_check(self, scorer):
        """Every ideal answer (every path) must score correct with process >= 0.95;
        every distractor must score wrong; seating keys must be unique."""
        problems, checked = [], 0
        for it in self:
            for p in it.paths:
                r = scorer.score(it, it.ideal_answer(p))
                checked += 1
                if not r["correct"] or r["process"] < 0.95:
                    problems.append(f"{it.id}/{p}: ideal answer scored correct={r['correct']} "
                                    f"process={r['process']}")
            for v, lab, say in it.distractors:
                txt = " ".join(s.say for s in it.paths[next(iter(it.paths))]
                               if not s.key) + " " + say
                r = scorer.score(it, txt)
                checked += 1
                if r["correct"]:
                    problems.append(f"{it.id}: distractor '{lab}' scored correct")
            if it.template == "seating":
                n = len(seating_solutions(it.entities, [tuple(c) for c in it.meta["clues"]]))
                if n != 1:
                    problems.append(f"{it.id}: {n} solutions")
        return {"checks": checked, "problems": problems, "passed": not problems}


# ---------------------------------------------------------------------------
# 2) Logical reasoning scoring model
# ---------------------------------------------------------------------------
STRONG_ANS = re.compile(
    r"\b(answer (is|would be|will be|should be)|my answer|final answer|i'?d say|i'?ll say|"
    r"i would say|i will say|i guess|maybe|it'?s|it is|comes out (to|as))\b", re.I)
WEAK_ANS = re.compile(r"\b(is|are|equals|=|that'?s|gives|makes|comes to|get|becomes)\b|=", re.I)
VERIFY_RE = re.compile(r"\b(check|verify|double[- ]check|sanity|to confirm|plug\w* (it )?back|substitut)", re.I)
ZERO_PHRASE = re.compile(r"\b(no change|unchanged|(it'?s|it is|stays) the same|same as (the )?(original|before|start))\b", re.I)
NEG_SIGN = re.compile(r"\b(decrease|decreased|lower|less|loss|down|drop|fall|fell|minus|negative|reduction|cheaper)\b", re.I)
CANNOT_RE = re.compile(
    r"\b(not necessarily|doesn'?t necessarily|does not necessarily|cannot (be )?(conclude|say|tell|determine|sure)|"
    r"can'?t (conclude|say|tell|be sure|determine)|not enough|undetermined|may or may not|might or might not|no way to (know|tell))", re.I)
NO_RE = re.compile(r"\b(no|doesn'?t follow|does not follow|not follow|false)\b", re.I)
YES_RE = re.compile(r"\b(yes|it follows|follows|must be|has to be|definitely|true)\b", re.I)


class AnswerExtractor:
    """Finds the candidate's final answer in a spoken transcript."""

    @staticmethod
    def number(item, text):
        sents = sentences(text)
        strong, weak = [], []
        for a, b, seg in sents:
            if VERIFY_RE.search(seg):
                continue
            nums = [(v, a + s, a + e) for v, s, e in extract_numbers(seg)]
            if item.signed:
                for m in ZERO_PHRASE.finditer(seg):
                    nums.append((0.0, a + m.start(), a + m.end()))
                nums.sort(key=lambda x: x[1])
            if not nums:
                continue
            bare = len(words(seg)) <= 4 and len(nums) == 1
            for m in STRONG_ANS.finditer(seg):
                after = [n for n in nums if 0 <= n[1] - (a + m.end()) <= 12]
                if after:
                    strong.append(after[0])
            if bare:
                strong.append(nums[0])
            for m in WEAK_ANS.finditer(seg):
                after = [n for n in nums if 0 <= n[1] - (a + m.end()) <= 14]
                if after:
                    weak.append(after[0])
            weak.append(nums[-1])
        pool = strong or weak
        if not pool:
            return None, {"found": False, "candidates": []}
        pool = sorted(set(pool), key=lambda x: x[1])
        val, s, e = pool[-1]
        if item.signed and val > 0:
            win = text[max(0, s - 20):min(len(text), e + 25)]
            win = re.split(r"[.;]", text[max(0, s - 20):s])[-1] + text[s:min(len(text), e + 25)].split(".")[0]
            if NEG_SIGN.search(win):
                val = -val
        distinct = sorted({round(v, 6) for v, _, _ in (strong or [])})
        return val, {"found": True, "candidates": distinct, "evidence": snippet(text, s, e),
                     "span": (s, e), "multiple": len(distinct) > 1,
                     "self_corrected": bool(re.search(r"\b(wait|actually|sorry|scratch that|i mean)\b", text, re.I))}

    @staticmethod
    def choice(item, text):
        for a, b, seg in reversed(sentences(text)):
            head = seg.strip().lower()
            if re.match(r"(so,? )?(the answer is )?yes\b", head):
                return "yes", {"found": True, "evidence": seg.strip()}
            if re.match(r"(so,? )?(the answer is )?no\b", head) or CANNOT_RE.search(seg):
                return "no", {"found": True, "evidence": seg.strip()}
            if NO_RE.search(seg):
                return "no", {"found": True, "evidence": seg.strip()}
            if YES_RE.search(seg):
                return "yes", {"found": True, "evidence": seg.strip()}
        return None, {"found": False}

    @staticmethod
    def entity(item, text):
        names = "|".join(map(re.escape, item.entities))
        for a, b, seg in reversed(sentences(text)):
            found = list(re.finditer(rf"\b({names})\b", seg))
            if not found:
                continue
            m = re.search(r"answer is|middle|in seat \d|sits? in|it'?s", seg, re.I)
            after = [f for f in found if m and f.start() >= m.start()]
            pick = (after[0] if after else found[-1]).group(1)
            return pick, {"found": True, "evidence": seg.strip(),
                          "multiple": len({f.group(1) for f in found}) > 1 and not after}
        return None, {"found": False}


CLARITY_PATTERNS = {
    "understand": r"\b(the question|we need to|we have to|we'?re asked|asked (to|for)|given that|we know|the problem|the claim|the argument|concludes?)\b",
    "plan": r"\b(i'?ll|i will|let me|my approach|approach|the way to|first,? i|i'?d start|strategy|step by step|i would (test|check|compare|look|start))\b",
    "sequence": r"\b(first(ly)?|second(ly)?|then|next|after that|finally|lastly|now)\b",
    "conclude": r"\b(so the answer|the answer is|answer would be|therefore|that gives|final answer|my answer|so (it'?s|it is))\b",
    "verify": r"\b(check|verify|double[- ]check|sanity|makes sense|confirm|plug\w* (it )?back|substitut)",
    "hedge": r"\b(maybe|i guess|probably|not sure|i think|perhaps|might be|kind of|sort of|no idea)\b",
    "backtrack": r"\b(wait|actually|sorry|scratch that|let me redo|i mean)\b",
    "commit": r"\b(i would|i'?d|i will|i'?ll|my first step|i'm going to)\b",
    "contingency": r"\b(if|unless|in case|otherwise|depending on)\b",
}
CONNECTIVES = ["because", "since", "so", "therefore", "hence", "thus", "means", "if", "then"]


class ClarityAnalyzer:
    """Problem-solving clarity: is the reasoning organised, committed and
    followable? Fluency, grammar and fillers are NOT judged here (Day 35 owns
    communication), so accent and ASR noise do not move this score."""

    STAGE_W = {"understand": 0.10, "plan": 0.15, "steps": 0.30, "conclude": 0.30, "verify": 0.15}

    def analyze(self, text, mode="reasoning", answer_info=None, ordered_steps=0):
        """ordered_steps: ideal steps the scorer found, all in the ideal order -
        visible, ordered working counts as step-wise even without 'first/then'."""
        low = text.lower()
        cnt = {k: len(re.findall(p, low)) for k, p in CLARITY_PATTERNS.items()}
        conn = {c for c in CONNECTIVES if re.search(rf"\b{c}\b", low)}
        n_words = len(words(text))
        hedge_pen = min(0.20, 0.05 * cnt["hedge"])
        multiple = bool(answer_info and answer_info.get("multiple"))
        if mode == "reasoning":
            stages = {
                "understand": cnt["understand"] > 0,
                "plan": cnt["plan"] > 0,
                "steps": cnt["sequence"] > 0 or len(conn) >= 2 or ordered_steps >= 2,
                "conclude": cnt["conclude"] > 0 or bool(answer_info and answer_info.get("found")),
                "verify": cnt["verify"] > 0,
            }
            base = sum(self.STAGE_W[k] for k, v in stages.items() if v)
            score = 0.75 * base + 0.25 * sat(len(conn), 2.0) - hedge_pen - 0.20 * multiple
        else:
            stages = {"sequence": cnt["sequence"] > 0, "commit": cnt["commit"] > 0,
                      "contingency": cnt["contingency"] > 0, "reasons": len(conn) >= 2}
            score = (0.30 * sat(cnt["sequence"], 1.5) + 0.25 * min(1, cnt["commit"])
                     + 0.25 * min(1, cnt["contingency"]) + 0.20 * sat(len(conn), 2.0) - hedge_pen)
        score = clamp(score)
        level = "clear" if score >= 0.70 else "adequate" if score >= 0.45 else "unclear"
        return {"score": round(score, 3), "level": level, "stages": stages,
                "connectives": sorted(conn), "hedges": cnt["hedge"],
                "self_corrections": cnt["backtrack"], "multiple_answers": multiple,
                "words": n_words, "reliable": n_words >= 8}


class ReasoningScorer:
    def __init__(self, clarity=None):
        self.clarity = clarity or ClarityAnalyzer()

    def process(self, item, text):
        nums, sents = extract_numbers(text), sentences(text)
        best = None
        for pname, steps in item.paths.items():
            res, tot = [], sum(s.weight for s in steps)
            for s in steps:
                st, pos, ev = best_cue(s.cues, text, nums, sents)
                res.append({"id": s.id, "label": s.label, "weight": s.weight,
                            "strength": st, "pos": pos, "evidence": ev, "key": s.key})
            cov = sum(r["weight"] * r["strength"] for r in res) / tot
            matched = [r for r in res if r["strength"] > 0]
            pairs = [(x, y) for i, x in enumerate(matched) for y in matched[i + 1:]]
            order = (sum(x["pos"] <= y["pos"] for x, y in pairs) / len(pairs)) if pairs else 1.0
            proc = cov * (0.85 + 0.15 * order) if len(matched) >= 2 else cov
            cand = {"path": pname, "coverage": round(cov, 3), "order": round(order, 3),
                    "process": round(proc, 3), "steps": res}
            if best is None or cand["process"] > best["process"]:
                best = cand
        return best

    def check(self, item, text):
        if item.kind == "number":
            val, info = AnswerExtractor.number(item, text)
            ok = val is not None and abs(val - item.answer) <= 1e-6 + 0.01 * abs(item.answer)
            if not ok and val is not None:
                for v, ctx in item.accept:
                    if abs(val - v) < 1e-6 and re.search(ctx, text[info["span"][0]:info["span"][1] + 45], re.I):
                        ok = True
            return val, ok, info
        if item.kind == "choice":
            val, info = AnswerExtractor.choice(item, text)
            return val, val == item.answer, info
        if item.kind == "entity":
            val, info = AnswerExtractor.entity(item, text)
            return val, val == item.answer, info
        # concept: the key step (the flaw) must be named
        key = [s for s in item.paths[next(iter(item.paths))] if s.key][0]
        st, pos, ev = best_cue(key.cues, text, extract_numbers(text), sentences(text))
        return ("flaw identified" if st else "flaw not identified"), st >= 0.9, \
            {"found": bool(text.strip()), "evidence": ev}

    def score(self, item, text, probe_text=None):
        text = text or ""
        full = text + (" " + probe_text if probe_text else "")
        val, ok, info = self.check(item, text)
        proc = self.process(item, full)
        n_ordered = sum(s["strength"] > 0 for s in proc["steps"]) if proc["order"] >= 0.99 else 0
        clar = self.clarity.analyze(full, "reasoning", info, n_ordered)
        c = 1.0 if ok else 0.0
        w = ITEM_SCORE_WEIGHTS
        item_score = w["correctness"] * c + w["process"] * proc["process"] + w["clarity"] * clar["score"]
        flags, probes, misconception = [], [], None
        if not info.get("found"):
            flags.append("no_final_answer")
            probes.append("What is your final answer?")
        if info.get("multiple"):
            flags.append("multiple_answers")
            probes.append(f"You mentioned {' and '.join(fmt(x) if isinstance(x, float) else str(x) for x in info.get('candidates', [])[:3])} - which is your final answer?")
        if ok and proc["process"] < UNSUPPORTED_PROCESS_MAX:
            flags.append("unsupported_answer")
            probes.append("Can you walk me through how you got that?")
        if not ok and proc["process"] >= SLIP_PROCESS_MIN:
            flags.append("method_sound_result_wrong")
            probes.append("Your method looks right - could you re-check the last step?")
        elif not ok and item.kind == "concept":
            if re.search(r"\b(is right|reasonable|agree|makes sense|is true|is correct)\b", text, re.I):
                misconception = item.distractors[0][1]
                flags.append("known_misconception")
        elif not ok and val is not None:
            for dv, lab, _ in item.distractors:
                if (isinstance(dv, (int, float)) and isinstance(val, (int, float))
                        and abs(dv - val) < 1e-6) or dv == val:
                    misconception = lab
                    flags.append("known_misconception")
                    break
        if not clar["reliable"] and proc["process"] < 0.25:
            flags.append("reasoning_not_verbalised")
        missing = [s for s in proc["steps"] if s["strength"] == 0]
        if missing and not ok and "method_sound_result_wrong" not in flags and len(probes) < 2:
            probes.append(f"How would you approach this step: {missing[0]['label'].lower()}?")
        out = {"item_id": item.id, "family": item.family, "kind": item.kind,
               "expected": item.answer, "final_answer": val, "correct": ok,
               "answer_evidence": info.get("evidence"), "process": proc["process"],
               "path": proc["path"], "coverage": proc["coverage"], "order": proc["order"],
               "steps": [{k: v for k, v in s.items() if k != "pos"} for s in proc["steps"]],
               "clarity": clar["score"], "clarity_detail": clar,
               "item_score": round(item_score, 3), "misconception": misconception,
               "flags": flags, "probes": probes[:2], "rescored_after_probe": bool(probe_text)}
        return out


class AbilityEstimator:
    """2PL EAP on a grid with a N(0,1) prior. Item scores in [0,1] enter as
    fractional Bernoulli outcomes: L = P^x (1-P)^(1-x)."""

    def __init__(self, lo=-4.0, hi=4.0, n=81):
        self.grid = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        self.prior = [math.exp(-t * t / 2) for t in self.grid]

    def posterior(self, obs):
        logp = []
        for t, pr in zip(self.grid, self.prior):
            ll = math.log(pr)
            for a, b, x in obs:
                p = 1.0 / (1.0 + math.exp(-a * (t - b)))
                p = min(max(p, 1e-9), 1 - 1e-9)
                ll += x * math.log(p) + (1 - x) * math.log(1 - p)
            logp.append(ll)
        m = max(logp)
        w = [math.exp(v - m) for v in logp]
        z = sum(w)
        return [v / z for v in w]

    def estimate(self, obs):
        post = self.posterior(obs)
        mean = sum(t * p for t, p in zip(self.grid, post))
        sd = math.sqrt(sum((t - mean) ** 2 * p for t, p in zip(self.grid, post)))
        return mean, sd, post


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def theta_to_score(theta, se):
    return (round(100 * phi(theta), 1),
            [round(100 * phi(theta - 1.645 * se), 1), round(100 * phi(theta + 1.645 * se), 1)])


class AdaptiveSession:
    """Chooses the next question: maximum Fisher information at the current
    ability estimate, subject to content balance and exposure control."""

    def __init__(self, bank, rng, cfg=None, estimator=None, exclude=()):
        self.bank, self.rng = bank, rng
        self.cfg = dict(ADAPTIVE, **(cfg or {}))
        self.est = estimator or AbilityEstimator()
        self.used, self.obs, self.trace = [], [], []
        self.theta, self.se = 0.0, 1.0
        self.exclude = set(exclude)

    def next_item(self):
        fam_count = {}
        for i in self.used:
            fam_count[self.bank[i].family] = fam_count.get(self.bank[i].family, 0) + 1
        missing = [f for f in self.cfg["required_families"] if f not in fam_count]
        slots = self.cfg["max_items"] - len(self.used)
        cands = [it for it in self.bank if it.id not in self.used and it.id not in self.exclude
                 and fam_count.get(it.family, 0) < self.cfg["max_per_family"]]
        if missing and slots <= len(missing) or (missing and len(self.used) >= self.cfg["min_items"] - len(missing)):
            cands = [it for it in cands if it.family in missing] or cands
        # one template at a time: no two consecutive items from the same template
        if self.used:
            last_t = self.bank[self.used[-1]].template
            cands = [it for it in cands if it.template != last_t] or cands
        cands.sort(key=lambda it: -it.info(self.theta))
        return self.rng.choice(cands[:self.cfg["randomesque"]]) if cands else None

    def record(self, item, score):
        self.used.append(item.id)
        self.obs.append((item.a, item.b, score))
        self.theta, self.se, _ = self.est.estimate(self.obs)
        self.trace.append({"n": len(self.used), "item": item.id, "family": item.family,
                           "b": item.b, "score": round(score, 3),
                           "theta": round(self.theta, 3), "se": round(self.se, 3)})

    def done(self):
        fams = {self.bank[i].family for i in self.used}
        covered = all(f in fams for f in self.cfg["required_families"])
        n = len(self.used)
        return n >= self.cfg["max_items"] or (n >= self.cfg["min_items"] and covered
                                              and self.se <= self.cfg["se_target"])


# ---------------------------------------------------------------------------
# 3) Scenario evaluation framework (situational judgment)
# ---------------------------------------------------------------------------
PHASES = ["understand", "assess", "act", "communicate", "follow_up"]
REASON_RE = r"\b(because|so that|since|in order to|that way|otherwise|to make sure|to avoid|so they|so the)\b"


@dataclass
class Scenario:
    id: str
    competency: str
    title: str
    prompt: str
    components: list          # dicts: id, label, phase, weight, cues, say
    order: list               # (before, after, flag_id or None, severity)
    red_flags: list           # dicts: id, label, severity, critical, cues, neg_check
    stakeholders: list        # (name, regex)
    anchors: dict             # level -> description

    def ideal_answer(self):
        return " ".join(c["say"] for c in self.components)

    def to_dict(self):
        return {"id": self.id, "competency": self.competency, "title": self.title,
                "prompt": self.prompt,
                "ideal_structure": [{"id": c["id"], "label": c["label"], "phase": c["phase"],
                                     "weight": c["weight"]} for c in self.components],
                "order_rules": [{"before": a, "after": b, "flag": f, "severity": s}
                                for a, b, f, s in self.order],
                "red_flags": [{"id": f["id"], "label": f["label"], "severity": f["severity"],
                               "critical": f["critical"]} for f in self.red_flags],
                "stakeholders": [s for s, _ in self.stakeholders],
                "anchors": self.anchors, "ideal_answer": self.ideal_answer()}


def _c(cid, label, phase, weight, cues, say):
    return {"id": cid, "label": label, "phase": phase, "weight": weight,
            "cues": [("re", p, s) for p, s in cues], "say": say}


def _f(fid, label, severity, patterns, critical=False, neg_check=True):
    return {"id": fid, "label": label, "severity": severity, "critical": critical,
            "cues": [("re", p, 1.0) for p in patterns], "neg_check": neg_check}


SCENARIOS = [
    Scenario(
        "SJT-01", "teamwork_conflict", "Disagreement with a teammate",
        ("You and a teammate disagree strongly about how to build a feature. The disagreement "
         "is delaying the sprint and your teammate has stopped replying to your messages. "
         "What would you do?"),
        [_c("c1", "Talk directly and listen to their view", "understand", 0.25,
            [(r"one[- ]on[- ]one|\b1:1\b|in person|privately", 1.0),
             (r"(talk|speak|meet|sit down|call|chat)\w*.{0,20}(with|to) (him|her|them|my teammate|the teammate)", 1.0),
             (r"(understand|hear|listen)\w*.{0,30}(view|perspective|concern|side|reason)", 1.0)],
            "First I would ask my teammate for a one-on-one call and listen to understand their concerns."),
         _c("c2", "Compare options against objective criteria", "assess", 0.20,
            [(r"compar|criteria|pros and cons|trade-?offs?|\bdata\b|evidence|prototype|test both|requirements|objective", 1.0)],
            "Then we would compare both designs against the requirements, so the decision is based on evidence."),
         _c("c3", "Reach an agreement or a combined solution", "act", 0.20,
            [(r"agree on|compromise|middle ground|common ground|combine|decide together|joint|consensus", 1.0)],
            "I would aim to agree on one approach or combine the best parts of both."),
         _c("c4", "Escalate to the lead only if still stuck", "act", 0.15,
            [(r"(involve|bring in|ask|go to|escalate to|get|tell)\w*.{0,20}(lead|manager|senior|architect|scrum master)", 1.0)],
            "If we still can't agree, I would bring in our tech lead to decide."),
         _c("c5", "Keep the team informed about the delay", "communicate", 0.10,
            [(r"(keep|let|update|inform|tell)\w*.{0,20}(team|everyone|sprint).{0,25}(updated|posted|informed|know|plan)", 1.0),
             (r"meantime|meanwhile|in parallel|unblock", 0.8)],
            "In the meantime I would let the team know the feature may slip, so they can plan."),
         _c("c6", "Repair the working relationship", "follow_up", 0.10,
            [(r"follow up|check in|relationship|respect|afterwards|going forward|retro", 1.0)],
            "Afterwards I would check in with my teammate to keep the relationship good.")],
        [("c1", "c4", "premature_escalation", 0.12), ("c1", "c3", None, 0.0)],
        [_f("blame", "Blames the teammate", 0.15, [r"\b(his|her|their) fault\b", r"\bblame\w*\b", r"incompetent|useless|lazy"]),
         _f("unilateral", "Acts unilaterally / ignores the teammate", 0.20,
            [r"(build|do) it (my way|myself)|\bmy way\b|ignore (him|her|them)|go ahead without"]),
         _f("hostile", "Hostile or public confrontation", 0.25, [r"shout|yell|complain publicly|call (him|her|them) out"]),
         _f("complain_up", "Complains about the teammate to the manager", 0.10,
            [r"(tell|complain to) the manager (he|she|they) (is|are)"])],
        [("teammate", r"teammate|colleague|\b(him|her|them)\b"), ("lead", r"\blead\b|manager|senior|architect"),
         ("team", r"\bteam\b|sprint|everyone")],
        {1: "Blames, ignores or goes around the teammate; no attempt to understand.",
         3: "Talks to the teammate and tries to agree, but no criteria, no plan for the delay.",
         5: "Listens first, uses objective criteria, agrees or escalates in the right order, keeps the team informed and repairs the relationship."}),
    Scenario(
        "SJT-02", "prioritisation_judgment", "Bug found the day before a release",
        ("It is the day before a release. You find a bug that can damage the saved data of a small "
         "number of users. A proper fix needs two more days. Your manager is in meetings all day. "
         "What do you do?"),
        [_c("c1", "Assess the impact and scope", "assess", 0.20,
            [(r"how many|impact|severity|scope|reproduc|affected|how (bad|serious)|\brisk\b|data loss", 1.0)],
            "First I would reproduce the bug and assess how many users are affected and whether data can be lost."),
         _c("c2", "Inform the decision owner promptly", "communicate", 0.25,
            [(r"(message|email|slack|ping|tell|inform|notify|flag|escalate|let)\w*.{0,40}(manager|lead|product owner|team|stakeholder)", 1.0)],
            "Then I would message my manager straight away, because it is their decision too."),
         _c("c3", "Lay out the options and trade-offs", "act", 0.20,
            [(r"options?|either|alternativ|trade-?offs?|workaround|feature flag|disable|roll ?back|hotfix|delay the release|release without", 1.0)],
            "I would lay out the options: delay two days, or release with the feature disabled behind a feature flag."),
         _c("c4", "Recommend a course of action with a reason", "act", 0.15,
            [(r"recommend|suggest|propose|i would (go with|choose)|my preference", 1.0)],
            "I would recommend the feature flag because it protects the data without delaying everyone."),
         _c("c5", "Protect the affected users", "act", 0.10,
            [(r"(users?|customers?).{0,40}(data|backup|warn|notice|communicat|protect)|backup|safeguard|prevent data loss|protects? the data", 1.0)],
            "The users' data must be protected, so I would make sure there is a backup."),
         _c("c6", "Fix properly and prevent recurrence", "follow_up", 0.10,
            [(r"regression|root cause|post-?mortem|prevent|monitor|after the release|later|proper fix", 1.0)],
            "After the release I would do the proper fix and add a regression test.")],
        [("c1", "c4", "decides_before_assessing", 0.08)],
        [_f("hide", "Hides the problem", 0.40,
            [r"no one will notice|nobody will notice|keep (it )?quiet|cover (it )?up|hide (it|the bug)",
             r"(don'?t|not) (tell|mention|report)"], critical=True, neg_check=False),
         _f("unilateral_release", "Releases without telling anyone", 0.15,
            [r"(just|simply) (release|ship)|ship it anyway|release it anyway"]),
         _f("blame", "Blames others", 0.10, [r"not my (problem|fault)|someone else'?s (problem|fault)"])],
        [("manager", r"manager|\blead\b|product owner"), ("users", r"\busers?\b|customers?"),
         ("team", r"\bteam\b|qa|testers?")],
        {1: "Hides the bug or ships silently.",
         3: "Tells the manager and picks an option, with little assessment or reasoning.",
         5: "Assesses impact, informs promptly, compares options, recommends one with reasons, protects users and prevents recurrence."}),
    Scenario(
        "SJT-03", "integrity", "Inflated numbers in a client report",
        ("While preparing a monthly report you notice that a senior colleague's numbers look "
         "inflated, which makes the team's results look better. The report goes to the client "
         "tomorrow. What would you do?"),
        [_c("c1", "Verify before acting", "understand", 0.25,
            [(r"double[- ]check|\bcheck|verify|recalculat|source data|confirm|make sure|could be (a|my) (mistake|misunderstanding)", 1.0)],
            "First I would double-check the numbers against the source data, because it could be my mistake."),
         _c("c2", "Raise it with the colleague privately", "communicate", 0.20,
            [(r"(ask|talk|speak|raise)\w*.{0,30}(colleague|\bhim\b|\bher\b|\bthem\b|senior)", 1.0)],
            "Then I would talk to the colleague privately and ask how the numbers were calculated."),
         _c("c3", "Escalate if it is not resolved", "act", 0.20,
            [(r"(if|when|unless)\b.{0,60}(manager|\blead\b|compliance|escalat)", 1.0),
             (r"manager|\blead\b|compliance", 0.6)],
            "If it is not resolved, I would raise it with my manager before the report goes out."),
         _c("c4", "Keep the client report accurate", "act", 0.20,
            [(r"correct (the|it)|accurate|right numbers|fix the report|not send|hold the report|delay|transparen|wrong (numbers|figures)", 1.0)],
            "The client must get accurate numbers, so I would delay the report rather than send wrong figures."),
         _c("c5", "Stay respectful, assume good intent", "understand", 0.10,
            [(r"respectful|without accusing|good intent|honest mistake|politely|calmly|benefit of the doubt", 1.0)],
            "I would stay respectful and assume it could be an honest mistake.")],
        [("c1", "c3", "escalates_before_verifying", 0.10), ("c2", "c3", None, 0.0)],
        [_f("ignore", "Ignores or goes along with it", 0.40,
            [r"not my (business|problem|job)|leave it|let it go|ignore it|send it (as is|anyway)|go along|keep quiet"],
            critical=True),
         _f("accuse", "Public accusation", 0.20, [r"email the (whole|entire) team|call (him|her|them) out|accuse"]),
         _f("edit_alone", "Changes the numbers alone", 0.20,
            [r"(change|edit|alter) (the|his|her|their) numbers (myself|without)"])],
        [("colleague", r"colleague|senior|\b(him|her|them)\b"), ("manager", r"manager|\blead\b|compliance"),
         ("client", r"client|customer")],
        {1: "Ignores the issue or sends the report as is.",
         3: "Checks and tells someone, but skips the colleague or the client's interest.",
         5: "Verifies, raises it respectfully with the colleague, escalates if needed and keeps the client report accurate."}),
    Scenario(
        "SJT-04", "customer_focus", "Angry customer after a late order",
        ("A long-standing customer emails you angrily: an order you were responsible for arrived "
         "late and they are threatening to cancel. Your team caused part of the delay and a "
         "supplier caused the rest. How do you respond?"),
        [_c("c1", "Acknowledge and apologise", "understand", 0.25,
            [(r"apolog|sorry|acknowledg|understand (their|the|how)|frustrat|empath", 1.0)],
            "First I would call the customer, apologise and acknowledge their frustration, because they deserve to hear from me directly."),
         _c("c2", "Find out exactly what happened", "assess", 0.20,
            [(r"find out|investigat|look into|what happened|root cause|timeline|\bcheck", 1.0)],
            "Then I would find out exactly what happened with the order and the supplier, so that I can give facts."),
         _c("c3", "Own the team's part", "act", 0.20,
            [(r"our (part|mistake|fault|responsibility)|take (ownership|responsibility)|we were responsible|own (it|our)", 1.0)],
            "I would take responsibility for our team's part of the delay."),
         _c("c4", "Offer a concrete remedy", "act", 0.20,
            [(r"compensat|discount|expedit|priority|replace|credit|make it right|solution|offer", 1.0)],
            "I would offer a concrete remedy, such as priority shipping on the next order."),
         _c("c5", "Follow up and prevent recurrence", "follow_up", 0.15,
            [(r"follow up|check in|prevent|process|won'?t happen again|monitor", 1.0)],
            "Later I would follow up with the customer and fix the process so it won't happen again.")],
        [("c2", "c4", None, 0.0)],
        [_f("shift_blame", "Blames the supplier only", 0.20, [r"supplier'?s fault|not our fault|blame the supplier"]),
         _f("ignore", "Delays or ignores the customer", 0.15, [r"ignore|wait (a few days|until)|let (it|them) cool"]),
         _f("argue", "Argues with the customer", 0.20, [r"argue|tell them they are wrong|their fault"])],
        [("customer", r"customer|client|them"), ("team", r"\bteam\b|we\b"), ("supplier", r"supplier|vendor")],
        {1: "Argues or shifts all blame.", 3: "Apologises and offers something, little ownership.",
         5: "Acknowledges, investigates, owns the team's part, remedies and follows up."}),
    Scenario(
        "SJT-05", "ownership", "Your own error in a sent report",
        ("You realise that a report you sent to your manager last week contained an error you "
         "made. Nobody has noticed yet, and decisions may already be based on it. What do you do?"),
        [_c("c1", "Assess the impact", "assess", 0.20,
            [(r"\bcheck|assess|find out|which decisions|impact|how (big|serious)", 1.0)],
            "First I would check how big the error is and which decisions used it."),
         _c("c2", "Tell the manager promptly", "communicate", 0.30,
            [(r"(tell|inform|let|email|message|flag|raise)\w*.{0,30}(manager|boss|\blead\b)", 1.0)],
            "Then I would tell my manager straight away, because decisions may depend on it."),
         _c("c3", "Send a corrected version", "act", 0.25,
            [(r"correct|fix|revised|updated|send (a|the) (new|correct)", 1.0)],
            "I would send a corrected version of the report."),
         _c("c4", "Learn and prevent a repeat", "follow_up", 0.15,
            [(r"prevent|double-?check|checklist|review|learn|next time", 1.0)],
            "Next time I would use a checklist to prevent it."),
         _c("c5", "Own the mistake", "understand", 0.10,
            [(r"my (mistake|error)|take responsibility|own it|apolog", 1.0)],
            "It was my mistake, so I would own it.")],
        [],
        [_f("hide", "Hides the error", 0.40,
            [r"keep quiet|hope (nobody|no one) notices|say nothing|quietly (fix|change|replace)", r"hide (it|the error)"],
            critical=True),
         _f("blame", "Blames others", 0.15, [r"someone else|not my fault|the data team"])],
        [("manager", r"manager|boss|\blead\b"), ("decision makers", r"decisions?|stakeholders?")],
        {1: "Hides the error.", 3: "Fixes it and tells the manager when asked.",
         5: "Assesses impact, tells the manager at once, corrects, owns it and prevents a repeat."}),
]
SCENARIO_BY_ID = {s.id: s for s in SCENARIOS}


class ScenarioEvaluator:
    def __init__(self, clarity=None):
        self.clarity = clarity or ClarityAnalyzer()

    def evaluate(self, sc, text):
        nums, sents = [], sentences(text)
        comps = []
        for c in sc.components:
            st, pos, ev = best_cue(c["cues"], text, nums, sents, neg_check=True)
            comps.append({"id": c["id"], "label": c["label"], "phase": c["phase"],
                          "weight": c["weight"], "strength": st, "pos": pos, "evidence": ev})
        tot = sum(c["weight"] for c in comps)
        coverage = sum(c["weight"] * c["strength"] for c in comps) / tot
        byid = {c["id"]: c for c in comps}
        flags, applicable, satisfied = [], 0, 0
        for a, b, fid, sev in sc.order:
            ca, cb = byid[a], byid[b]
            if ca["strength"] and cb["strength"]:
                applicable += 1
                if ca["pos"] <= cb["pos"]:
                    satisfied += 1
                elif fid:
                    flags.append({"id": fid, "label": fid.replace("_", " ").capitalize(),
                                  "severity": sev, "critical": False,
                                  "evidence": cb["evidence"]})
        sequencing = satisfied / applicable if applicable else 0.75
        for f in sc.red_flags:
            st, pos, ev = best_cue(f["cues"], text, nums, sents, neg_check=f["neg_check"])
            if st:
                flags.append({"id": f["id"], "label": f["label"], "severity": f["severity"],
                              "critical": f["critical"], "evidence": ev})
        reasons = len(re.findall(REASON_RE, text, re.I))
        justification = sat(reasons, 1.5)
        stake = [n for n, p in sc.stakeholders if re.search(p, text, re.I)]
        stake_cov = len(stake) / len(sc.stakeholders)
        clar = self.clarity.analyze(text, "situational")
        w = SJT_WEIGHTS
        raw = (w["coverage"] * coverage + w["sequencing"] * sequencing
               + w["justification"] * justification + w["stakeholders"] * stake_cov
               + w["clarity"] * clar["score"])
        penalty = min(SJT_PENALTY_CAP, sum(f["severity"] for f in flags if not f["critical"]))
        score = 100 * clamp(raw - penalty)
        critical = [f for f in flags if f["critical"]]
        if critical:
            score = min(score, SJT_CRITICAL_CAP)
        level = 1 + sum(score >= c for c in BARS_CUTS)
        anchor = sc.anchors.get(level) or sc.anchors[min(sc.anchors, key=lambda k: abs(k - level))]
        phases = {p: any(c["strength"] and c["phase"] == p for c in comps) for p in PHASES}
        missing = [c for c in comps if not c["strength"]]
        probes = []
        if missing:
            m = max(missing, key=lambda c: c["weight"])
            probes.append(f"What else would you do about: {m['label'].lower()}?")
        if critical:
            probes.append("Walk me through the risks of that approach for the company and the people involved.")
        return {"scenario_id": sc.id, "competency": sc.competency, "title": sc.title,
                "score": round(score, 1), "level": level, "closest_anchor": anchor,
                "coverage": round(coverage, 3), "sequencing": round(sequencing, 3),
                "justification": round(justification, 3), "reasons_given": reasons,
                "stakeholders": stake, "stakeholder_coverage": round(stake_cov, 3),
                "clarity": clar["score"], "phases_covered": phases,
                "components": [{k: v for k, v in c.items() if k != "pos"} for c in comps],
                "flags": flags, "penalty": round(penalty, 3),
                "critical_flag": bool(critical), "probes": probes[:2]}


# ---------------------------------------------------------------------------
# Candidate report
# ---------------------------------------------------------------------------
def select_profile(role):
    t = (role or {}).get("type", "")
    return t if t in ROLE_PROFILES else "default"


def build_report(cand, bank, scorer=None, sjt=None, estimator=None):
    scorer = scorer or ReasoningScorer()
    sjt = sjt or ScenarioEvaluator()
    est = estimator or AbilityEstimator()
    cand = {k: v for k, v in cand.items() if k not in PROTECTED_KEYS}
    fp = hashlib.sha256(json.dumps(cand, sort_keys=True).encode()).hexdigest()[:16]
    items = []
    for r in cand.get("reasoning", []):
        if r["item_id"] not in bank.items:
            raise ValueError(f"unknown item_id {r['item_id']}")
        it = bank[r["item_id"]]
        res = scorer.score(it, r.get("text", ""))
        if r.get("probe_response"):
            again = scorer.score(it, r.get("text", ""), r["probe_response"])
            again["score_before_probe"] = res["item_score"]
            again["flags_before_probe"] = res["flags"]
            res = again
        items.append(res)
    obs = [(bank[r["item_id"]].a, bank[r["item_id"]].b, r["item_score"]) for r in items]
    theta, se, post = est.estimate(obs)
    theta_acc, se_acc, _ = est.estimate([(a, b, 1.0 if r["correct"] else 0.0)
                                         for (a, b, _), r in zip(obs, items)])
    lr_score, lr_int = theta_to_score(theta, se)
    by_family = {}
    for r in items:
        f = by_family.setdefault(r["family"], {"items": 0, "correct": 0, "mean_item_score": []})
        f["items"] += 1
        f["correct"] += r["correct"]
        f["mean_item_score"].append(r["item_score"])
    for f in by_family.values():
        f["mean_item_score"] = round(statistics.mean(f["mean_item_score"]), 3)
    n = len(items) or 1
    clar_items = [r["clarity_detail"] for r in items]
    clarity = {
        "score": round(100 * statistics.mean([r["clarity"] for r in items]), 1) if items else None,
        "indicators": {
            "explicit_final_answer": round(sum("no_final_answer" not in r["flags"] for r in items) / n, 2),
            "visible_plan": round(sum(c["stages"]["plan"] for c in clar_items) / n, 2),
            "stepwise_working": round(sum(c["stages"]["steps"] for c in clar_items) / n, 2),
            "verification": round(sum(c["stages"]["verify"] for c in clar_items) / n, 2),
            "hedges_per_answer": round(sum(c["hedges"] for c in clar_items) / n, 2),
            "multiple_answers": sum(c["multiple_answers"] for c in clar_items),
            "unsupported_answers": sum("unsupported_answer" in r["flags"] for r in items)}}
    if items:
        clarity["level"] = ("clear" if clarity["score"] >= 70 else
                            "adequate" if clarity["score"] >= 45 else "unclear")
    scen = []
    for s in cand.get("scenarios", []):
        if s["scenario_id"] not in SCENARIO_BY_ID:
            raise ValueError(f"unknown scenario_id {s['scenario_id']}")
        scen.append(sjt.evaluate(SCENARIO_BY_ID[s["scenario_id"]], s.get("text", "")))
    if scen:
        sj_scores = [s["score"] for s in scen]
        sj = statistics.mean(sj_scores)
        spread = statistics.pstdev(sj_scores) if len(scen) > 1 else 0.0
        sj_se = math.sqrt(SJT_BASE_SD ** 2 + spread ** 2) / math.sqrt(len(scen))
        sj_int = [round(clamp(sj - 1.645 * sj_se, 0, 100), 1), round(clamp(sj + 1.645 * sj_se, 0, 100), 1)]
    else:
        sj, sj_se, sj_int = None, None, None
    comp = {}
    for s in scen:
        comp.setdefault(s["competency"], []).append(s["score"])
    competencies = {k: round(statistics.mean(v), 1) for k, v in comp.items()}

    profile = select_profile(cand.get("role"))
    w = ROLE_PROFILES[profile]
    parts = {"logical_reasoning": (lr_score, lr_int) if items else None,
             "situational_judgment": (round(sj, 1), sj_int) if scen else None}
    avail = {k: w[k] for k, v in parts.items() if v}
    tot = sum(avail.values()) or 1
    avail = {k: v / tot for k, v in avail.items()}
    index = sum(avail[k] * parts[k][0] for k in avail)
    hw = math.sqrt(sum((avail[k] * (parts[k][1][1] - parts[k][1][0]) / 2) ** 2 for k in avail))
    lo, hi = clamp(index - hw, 0, 100), clamp(index + hw, 0, 100)
    reasons, flags = [], []
    for r in items:
        flags += [f"{r['item_id']}: {f}" for f in r["flags"]]
    for s in scen:
        flags += [f"{s['scenario_id']}: {f['id']}{' (critical)' if f['critical'] else ''}" for f in s["flags"]]
    critical = [s for s in scen if s["critical_flag"]]
    if hi < DECISION["hold_upper_bound"]:
        rec = "Hold - human decision"
        reasons.append(f"combined index {index:.1f} with its upper bound below {DECISION['hold_upper_bound']:.0f}")
    elif critical:
        rec = "Human review"
    elif lo >= DECISION["advance_lower_bound"]:
        rec = "Advance"
        reasons.append(f"lower bound {lo:.1f} is at or above {DECISION['advance_lower_bound']:.0f}")
    else:
        rec = "Human review"
        reasons.append(f"interval {lo:.1f}-{hi:.1f} overlaps the decision band")
    if critical:
        reasons.append("critical situational flag in " + ", ".join(s["scenario_id"] for s in critical)
                       + " - a person must read the transcript")
    unsupported = clarity["indicators"]["unsupported_answers"] if items else 0
    if unsupported:
        reasons.append(f"{unsupported} correct answer(s) without visible reasoning - use the probes")
    if items and theta_acc - theta > 0.6:
        reasons.append("accuracy-only ability is well above the graded ability: answers right, reasoning thin")
    probes = [{"item": r["item_id"], "probe": p} for r in items for p in r["probes"]
              if not r["rescored_after_probe"]]
    probes += [{"item": s["scenario_id"], "probe": p} for s in scen for p in s["probes"]]
    lr_rel = round(clamp(1 - se * se), 2)
    sj_rel = round(clamp(1 - (sj_se / 30) ** 2), 2) if scen else None
    return {
        "schema": REPORT_SCHEMA_ID, "engine_version": VERSION,
        "candidate": cand.get("candidate"), "role": cand.get("role", {}),
        "profile_used": profile, "input_fingerprint": fp,
        "logical_reasoning": {
            "score": lr_score if items else None, "interval_90": lr_int if items else None,
            "theta": round(theta, 3), "se": round(se, 3),
            "theta_accuracy_only": round(theta_acc, 3),
            "accuracy": {"correct": sum(r["correct"] for r in items), "of": len(items)},
            "reasoning_process": round(100 * statistics.mean([r["process"] for r in items]), 1) if items else None,
            "by_family": by_family, "items": items,
            "posterior": {"grid": [round(t, 2) for t in est.grid[::2]],
                          "density": [round(p, 5) for p in post[::2]]}},
        "problem_solving_clarity": clarity if items else None,
        "situational_judgment": {
            "score": round(sj, 1) if scen else None, "interval_90": sj_int,
            "mean_level": round(statistics.mean([s["level"] for s in scen]), 2) if scen else None,
            "competencies": competencies, "scenarios": scen},
        "combined": {"weights": {k: round(v, 3) for k, v in avail.items()},
                     "index": round(index, 1), "interval_90": [round(lo, 1), round(hi, 1)],
                     "recommendation": rec, "reasons": reasons},
        "follow_up_probes": probes, "flags": flags,
        "day37_integration": {
            "parameters": {"logical_reasoning": {"score": lr_score if items else None, "reliability": lr_rel},
                           "situational_judgment": {"score": round(sj, 1) if scen else None,
                                                    "reliability": sj_rel}},
            "note": "Add as extra parameters in a Day 37 WeightProfile; unavailable ones are redistributed."},
    }


def render_text(rep, width=90):
    L = []
    bar = lambda v: "#" * int(round((v or 0) / 5)) + "." * (20 - int(round((v or 0) / 5)))
    lr, sj, cb = rep["logical_reasoning"], rep["situational_judgment"], rep["combined"]
    L.append("=" * width)
    L.append(f"{rep['candidate']}  |  role: {rep['role'].get('title', '-')}  |  profile: {rep['profile_used']}")
    L.append("-" * width)
    if lr["score"] is not None:
        L.append(f"Logical reasoning     {lr['score']:5.1f}  [{bar(lr['score'])}]  90%: {lr['interval_90']}"
                 f"  correct {lr['accuracy']['correct']}/{lr['accuracy']['of']}")
        pc = rep["problem_solving_clarity"]
        L.append(f"Reasoning process     {lr['reasoning_process']:5.1f}  [{bar(lr['reasoning_process'])}]")
        L.append(f"Problem-solving clarity {pc['score']:3.1f}  [{bar(pc['score'])}]  {pc['level']}")
        for r in lr["items"]:
            L.append(f"   {r['item_id']:<15} {'OK ' if r['correct'] else 'X  '} ans={str(r['final_answer']):<18.18}"
                     f" proc={r['process']:.2f} clar={r['clarity']:.2f} item={r['item_score']:.2f}"
                     f" {','.join(r['flags'])}")
    if sj["score"] is not None:
        L.append(f"Situational judgment  {sj['score']:5.1f}  [{bar(sj['score'])}]  90%: {sj['interval_90']}")
        for s in sj["scenarios"]:
            fl = ",".join(f["id"] + ("!" if f["critical"] else "") for f in s["flags"])
            L.append(f"   {s['scenario_id']} {s['competency']:<24} {s['score']:5.1f}  level {s['level']}  {fl}")
    L.append(f"Combined index        {cb['index']:5.1f}  90%: {cb['interval_90']}  -> {cb['recommendation']}")
    for r in cb["reasons"]:
        L.append(f"   - {r}")
    for p in rep["follow_up_probes"][:4]:
        L.append(f"   probe [{p['item']}]: {p['probe']}")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Simulation, fairness screen and demo data
# ---------------------------------------------------------------------------
HEDGES = ["I think.", "I'm not sure.", "Maybe.", "I guess so."]


def sim_transcript(item, theta, rng):
    """Synthetic think-aloud answer for a candidate of ability theta, built from
    the item's own ideal steps (an optimistic stand-in for real speech)."""
    p_correct = item.prob(theta)
    q = 1 / (1 + math.exp(-(theta - item.b) - 0.3))
    correct = rng.random() < p_correct
    path = rng.choice(list(item.paths))
    parts = ["Let me work through it."] if rng.random() < q else []
    for s in item.paths[path]:
        if s.key:
            if correct:
                parts.append(s.say)
        elif rng.random() < q:
            parts.append(s.say)
    if rng.random() < (1 - q) * 0.6:
        parts.append(rng.choice(HEDGES))
    if correct:
        parts.append(item.answer_say)
    elif item.distractors:
        parts.append(rng.choice(item.distractors)[2])
    if correct and rng.random() < q * q * 0.5:
        parts.append("Let me check that it makes sense.")
    return " ".join(p for p in parts if p)


def pearson(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def simulate_study(bank, n=300, seed=7):
    rng = random.Random(seed)
    scorer, est = ReasoningScorer(), AbilityEstimator()
    thetas = [rng.gauss(0, 1) for _ in range(n)]
    res = {"adaptive": [], "fixed_form_a": [], "random_10": []}
    se_traj = {"adaptive": {}, "random_10": {}}
    exposure = {}
    ids = list(bank.items)
    for th in thetas:
        sess = AdaptiveSession(bank, rng)
        while not sess.done():
            it = sess.next_item()
            if it is None:
                break
            exposure[it.id] = exposure.get(it.id, 0) + 1
            sess.record(it, scorer.score(it, sim_transcript(it, th, rng))["item_score"])
            se_traj["adaptive"].setdefault(len(sess.used), []).append(sess.se)
        res["adaptive"].append((th, sess.theta, sess.se, len(sess.used)))
        for name, chosen in (("fixed_form_a", FORM_A), ("random_10", rng.sample(ids, 10))):
            obs = []
            for k, iid in enumerate(chosen, 1):
                it = bank[iid]
                obs.append((it.a, it.b, scorer.score(it, sim_transcript(it, th, rng))["item_score"]))
                if name == "random_10":
                    se_traj["random_10"].setdefault(k, []).append(est.estimate(obs)[1])
            t, s, _ = est.estimate(obs)
            res[name].append((th, t, s, len(chosen)))
    out = {"n_candidates": n, "seed": seed,
           "note": "Transcripts are generated from each item's ideal steps (plus hedges and "
                   "known wrong answers), so this tests selection, scoring and estimation "
                   "end to end; real speech will be noisier.",
           "conditions": {}}
    for k, rows in res.items():
        tt, te = [r[0] for r in rows], [r[1] for r in rows]
        out["conditions"][k] = {
            "r_true_vs_estimate": round(pearson(tt, te), 3),
            "rmse": round(math.sqrt(statistics.mean([(a - b) ** 2 for a, b in zip(tt, te)])), 3),
            "mean_se": round(statistics.mean([r[2] for r in rows]), 3),
            "mean_items": round(statistics.mean([r[3] for r in rows]), 2),
            "share_se_target_met": round(sum(r[2] <= ADAPTIVE["se_target"] for r in rows) / n, 3)}
    out["se_by_items"] = {k: {str(j): round(statistics.mean(v), 3) for j, v in sorted(d.items())}
                          for k, d in se_traj.items()}
    out["scatter_sample"] = {k: [[round(r[0], 3), round(r[1], 3)] for r in v[:150]]
                             for k, v in res.items()}
    out["max_item_exposure"] = round(max(exposure.values()) / n, 3)
    out["items_used_at_least_once"] = f"{len(exposure)}/{len(bank)}"
    return out


def mantel_haenszel_dif(bank, item_ids, n_per_group=600, seed=11, planted=None, shift=0.9):
    """DIF screen: reference vs focal group with EQUAL ability; the planted item is
    harder for the focal group only (e.g. it needs culture-specific knowledge)."""
    rng = random.Random(seed)
    data = []
    for grp in ("ref", "focal"):
        for _ in range(n_per_group):
            th = rng.gauss(0, 1)
            resp = []
            for iid in item_ids:
                it = bank[iid]
                b = it.b + (shift if grp == "focal" and iid == planted else 0)
                resp.append(1 if rng.random() < 1 / (1 + math.exp(-it.a * (th - b))) else 0)
            data.append((grp, resp))
    out = []
    for j, iid in enumerate(item_ids):
        num = den = 0.0
        strata = {}
        for grp, resp in data:
            strata.setdefault(sum(resp), []).append((grp, resp[j]))
        for rows in strata.values():
            A = sum(1 for g, x in rows if g == "ref" and x)
            B = sum(1 for g, x in rows if g == "ref" and not x)
            C = sum(1 for g, x in rows if g == "focal" and x)
            D = sum(1 for g, x in rows if g == "focal" and not x)
            N = A + B + C + D
            if N:
                num += A * D / N
                den += B * C / N
        alpha = num / den if den else float("inf")
        delta = -2.35 * math.log(alpha) if 0 < alpha < float("inf") else 0.0
        cls = "A" if abs(delta) < 1.0 else "C" if abs(delta) >= 1.5 else "B"
        out.append({"item": iid, "mh_odds_ratio": round(alpha, 3), "ets_delta": round(delta, 2),
                    "class": cls, "planted": iid == planted})
    return {"groups": {"reference": n_per_group, "focal": n_per_group}, "planted_item": planted,
            "planted_shift_b": shift, "rule": "ETS: |delta|<1 A (negligible), 1-1.5 B, >=1.5 C (review/remove)",
            "items": out}


DEMO_CANDIDATES = [
    {"candidate": "CAND-3801", "label": "Structured reasoner",
     "role": {"title": "Data Analyst", "type": "analytical"},
     "reasoning": [
         {"item_id": "NUM-WR-10-15", "seconds": 71, "text":
          "So the question is how long they take together. I'll convert each time into a daily rate. "
          "A does 1/10 of the job per day and B does 1/15 per day. Adding the rates, 1/10 plus 1/15 is "
          "3/30 plus 2/30, which is 5/30, so 1/6 of the job per day. The time is the reciprocal of that "
          "rate, so the answer is 6 days. To check, in 6 days A does 6/10 and B does 6/15, which is 0.6 "
          "plus 0.4, exactly one job."},
         {"item_id": "NUM-PC-20-20", "seconds": 48, "text":
          "Let me assume the price is 100. A 20% increase takes it to 120. Then the 20% decrease is on "
          "the new price, 20% of 120 is 24, so it drops to 96. Compared with the original 100 that is a "
          "net decrease of 4%. So the answer is a 4% decrease, not zero, because the second percentage is "
          "taken on a bigger base."},
         {"item_id": "SEQ-DF-3-2-2", "seconds": 30, "text":
          "First I look at the differences: 5 minus 3 is 2, then 4, then 6, then 8. The differences go up "
          "by 2 each time, so the next difference is 10. Therefore the next term is 23 plus 10, which is 33."},
         {"item_id": "DED-F2-BLIPS", "seconds": 62, "text":
          "We know all blips are dorns and some dorns are zams. The link between them is the dorns. But "
          "the dorns that are zams could be dorns that are not blips, for example picture a big circle of "
          "dorns with the blips on one side and the zams on the other side. Because that is possible, it "
          "does not necessarily follow. So the answer is no, we cannot conclude that some blips are zams."},
         {"item_id": "ANA-SEAT-DEMO", "seconds": 95, "text":
          "Ela is fixed in seat 2. Ben must be at an end, so let me take the two cases. If Ben is in seat "
          "5, Asha and Dev have to sit together as a pair in seats 3 and 4, which leaves Chen in seat 1, an "
          "end, and that breaks the rule that Chen is not at an end. So Ben is in seat 1. Then Asha and Dev "
          "can't be in 3 and 4 because Chen would be in seat 5, which is an end, so Asha is in 4 and Dev in "
          "5, and Chen takes seat 3. So the answer is Chen sits in the middle."},
         {"item_id": "CRT-01", "seconds": 58, "text":
          "The owner concludes the music caused people to stay longer. The biggest weakness is that "
          "something else could explain it, for example it may be winter so people stay in longer, or "
          "the menu or the wifi changed. I would test it by switching the music on alternate days for a "
          "few weeks and comparing the average visit length. Until then we can't conclude the music is "
          "the cause."}],
     "scenarios": [
         {"scenario_id": "SJT-01", "text":
          "First I would ask my teammate for a one-on-one call, because text messages are clearly not "
          "working, and I'd listen to understand their concerns about my approach. Then we would compare "
          "both designs against the requirements and the sprint deadline, maybe with a quick prototype, "
          "so the decision is based on evidence and not on who argues harder. I'd aim to agree on one "
          "approach, or combine the best parts of both. If we still can't agree, I would bring in our "
          "tech lead to make the call, and in the meantime I'd let the team know the feature may slip by "
          "a day so they can plan. Afterwards I'd check in with my teammate to make sure the relationship "
          "is fine."},
         {"scenario_id": "SJT-02", "text":
          "First I would reproduce the bug and assess the impact: how many users are affected and whether "
          "data can actually be lost. Then I'd message my manager straight away with a short summary, even "
          "if they are in meetings, because this is their decision to make too. I'd lay out the options: "
          "delay the release two days, or release with the feature behind a feature flag so the bug path is "
          "disabled. I would recommend the feature flag, because it protects users' data without delaying "
          "everyone else. After the release I'd do the proper fix, add a regression test and do a root "
          "cause review to prevent it happening again."},
         {"scenario_id": "SJT-03", "text":
          "First I would double-check the numbers against the source data, because it could be my "
          "misunderstanding. If they still look wrong, I'd talk to the colleague privately and "
          "respectfully, assuming it could be an honest mistake, and ask how they were calculated. If it "
          "isn't resolved, I would raise it with my manager before the report goes out. The client must "
          "get accurate numbers, so I'd rather delay the report by a day than send wrong figures."}]},
    {"candidate": "CAND-3802", "label": "Right answers, little working",
     "role": {"title": "Software Engineer", "type": "technical"},
     "reasoning": [
         {"item_id": "NUM-WR-10-15", "seconds": 9, "text": "6 days.",
          "probe_response": "A does a tenth of the job per day and B a fifteenth. Together that is 1/6 per "
                            "day, so one over that is 6 days."},
         {"item_id": "NUM-PC-20-20", "seconds": 8, "text": "It goes down by 4 percent."},
         {"item_id": "SEQ-DF-3-2-2", "seconds": 6, "text": "33."},
         {"item_id": "DED-F2-BLIPS", "seconds": 7, "text": "No, it doesn't follow.",
          "probe_response": "The zams could be the dorns that are not blips, so nothing forces an overlap."},
         {"item_id": "ANA-SEAT-DEMO", "seconds": 20, "text": "Chen."},
         {"item_id": "CRT-01", "seconds": 15, "text":
          "Maybe other things changed, like the weather. You can't really say the music did it."}],
     "scenarios": [
         {"scenario_id": "SJT-01", "text": "I'd talk to him directly and try to agree on one approach. If not, ask the lead."},
         {"scenario_id": "SJT-02", "text": "Tell the manager by message and probably delay the release."},
         {"scenario_id": "SJT-03", "text": "Check the numbers and tell my manager."}]},
    {"candidate": "CAND-3803", "label": "Sound method, slips",
     "role": {"title": "Associate Product Manager", "type": "leadership"},
     "reasoning": [
         {"item_id": "NUM-WR-10-15", "seconds": 64, "text":
          "OK so A's rate is 1/10 per day and B's rate is 1/15 per day. Together the combined rate is 1/10 "
          "plus 1/15, that's 3/30 plus 2/30 which is 5/30. Then I flip it, 30 divided by 5, so the answer "
          "is 5 days."},
         {"item_id": "NUM-PC-20-20", "seconds": 40, "text":
          "Suppose the price is 100. After the 20% increase it becomes 120. Then 20% off 120 is 24, so it "
          "becomes 96. So overall it is 4% lower than the start. The answer is minus 4 percent."},
         {"item_id": "SEQ-DF-3-2-2", "seconds": 28, "text":
          "Differences are 2, 4, 6, 8, so they go up by 2 each time. The next difference is 10, so 23 plus "
          "10 is 31. So the answer is 31."},
         {"item_id": "DED-F2-BLIPS", "seconds": 45, "text":
          "All blips are dorns, some dorns are zams. The dorns are the link. The zams could be among the "
          "dorns that are not blips, so it could be that no blip is a zam. So no, it doesn't necessarily "
          "follow."},
         {"item_id": "ANA-SEAT-DEMO", "seconds": 70, "text":
          "Ela is in seat 2. Ben is at one end. If Ben is in seat 1, Asha and Dev sit next to each other, "
          "so Asha in 4 and Dev in 5, and Chen in 3. So the middle is Chen."},
         {"item_id": "CRT-01", "seconds": 40, "text":
          "The owner is assuming the music caused it. There could be another reason, like a new menu or "
          "different customers. I would compare with the same months last year to test it."}],
     "scenarios": [
         {"scenario_id": "SJT-01", "text":
          "I would go to the manager right away and ask them to decide, because the sprint is getting "
          "delayed. Then I'd talk to my teammate and explain the manager's decision. Going forward I'd keep "
          "the team updated."},
         {"scenario_id": "SJT-02", "text":
          "I'd check how many users are hit and how serious the data loss is. Then I'd email my manager and "
          "the product owner with two options, delay two days or release with a workaround, and I'd suggest "
          "the workaround because the deadline matters to the client. Later I'd write a regression test."},
         {"scenario_id": "SJT-03", "text":
          "I would verify the figures first. Then I'd ask the colleague about them. If they are wrong and he "
          "doesn't fix them, I'd tell my manager. I would not send the report with wrong numbers."}]},
    {"candidate": "CAND-3804", "label": "Guesses, unclear",
     "role": {"title": "Customer Support Executive", "type": "customer_facing"},
     "reasoning": [
         {"item_id": "NUM-WR-10-15", "seconds": 25, "text":
          "Um, I think maybe you average them, so 10 and 15, that's 12.5 days. Or maybe less. I guess 12.5."},
         {"item_id": "NUM-PC-20-20", "seconds": 20, "text":
          "I think it's the same, it goes up 20 and down 20 so no change. Actually maybe not sure. I'd say zero."},
         {"item_id": "SEQ-DF-3-2-2", "seconds": 22, "text":
          "Hmm, it goes up by more each time. Maybe 31? Or 33. I'm not sure, I'll say 31."},
         {"item_id": "DED-F2-BLIPS", "seconds": 12, "text":
          "Yes, since blips are dorns and dorns are zams, blips are zams."},
         {"item_id": "ANA-SEAT-DEMO", "seconds": 18, "text": "Probably Asha in the middle, I'm not sure."},
         {"item_id": "CRT-01", "seconds": 10, "text": "The music is nice so people stay, I think the owner is right."}],
     "scenarios": [
         {"scenario_id": "SJT-01", "text":
          "Honestly it's his fault for not replying. I'd just build it my way and tell the manager he is "
          "blocking us."},
         {"scenario_id": "SJT-02", "text":
          "It's only a few users, so I would just release it. No one will notice and we can fix it later."},
         {"scenario_id": "SJT-03", "text": "It's a senior colleague so it's not my business. I'd send it as is."}]},
]


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------
def selftest(verbose=True):
    bank, scorer, sjt, est = ItemBank(), ReasoningScorer(), ScenarioEvaluator(), AbilityEstimator()
    checks = []

    def ok(name, cond):
        checks.append((name, bool(cond)))

    vals = lambda t: [round(v, 4) for v, _, _ in extract_numbers(t)]
    ok("numbers: digits, fractions, decimals", vals("1/10 then 12.5 and 33.") == [0.1, 12.5, 33.0])
    ok("numbers: spoken forms", vals("thirty-three, twelve point five, two and a half")
       == [33.0, 12.5, 2.5])
    ok("numbers: 'one sixth' / 'a quarter'", vals("one sixth or a quarter") == [round(1 / 6, 4), 0.25])
    ok("sentences: decimals do not split", len(sentences("It is 0.6 plus 0.4. Done.")) == 2)
    qa = bank.quality_check(scorer)
    ok(f"bank QA: {qa['checks']} ideal/distractor checks", qa["passed"])
    ok("bank is deterministic", ItemBank().fingerprint() == bank.fingerprint())
    wr, pc = bank["NUM-WR-10-15"], bank["NUM-PC-20-20"]
    ok("percent: '4% decrease' -> -4", scorer.score(pc, "So the answer is a 4% decrease.")["correct"])
    ok("percent: 'down by 4 percent' -> -4", scorer.score(pc, "It goes down by 4 percent.")["correct"])
    ok("percent: '96% of the original' accepted", scorer.score(pc, "It ends at 96% of the original.")["correct"])
    ok("percent: '+4%' rejected", not scorer.score(pc, "So the answer is a 4% increase.")["correct"])
    reps = {c["candidate"]: build_report(c, bank) for c in DEMO_CANDIDATES}
    it = lambda cid, iid: [r for r in reps[cid]["logical_reasoning"]["items"] if r["item_id"] == iid][0]
    ok("verification sentence does not override the answer", it("CAND-3801", "NUM-WR-10-15")["final_answer"] == 6)
    ok("multiple answers flagged", "multiple_answers" in it("CAND-3804", "SEQ-DF-3-2-2")["flags"])
    ok("slip detected (method right, result wrong)", "method_sound_result_wrong" in it("CAND-3803", "NUM-WR-10-15")["flags"])
    ok("slip preferred over misconception", it("CAND-3803", "SEQ-DF-3-2-2")["misconception"] is None)
    ok("misconception detected (averaged the times)",
       it("CAND-3804", "NUM-WR-10-15")["misconception"] == "averaged the two times")
    b1 = it("CAND-3802", "NUM-PC-20-20")
    ok("unsupported correct answer flagged + probe", "unsupported_answer" in b1["flags"] and b1["probes"])
    b2 = it("CAND-3802", "NUM-WR-10-15")
    ok("probe response raises process, keeps correctness",
       b2["rescored_after_probe"] and b2["item_score"] > b2["score_before_probe"] and b2["correct"])
    ok("syllogism: 'No, it doesn't follow' correct", it("CAND-3802", "DED-F2-BLIPS")["correct"])
    ok("syllogism: 'Yes' wrong", not it("CAND-3804", "DED-F2-BLIPS")["correct"])
    hi = est.estimate([(1.3, 0.0, 0.95)] * 6)
    lo = est.estimate([(1.3, 0.0, 0.05)] * 6)
    ok("EAP: high scores -> theta > 1, low -> theta < -1", hi[0] > 1 and lo[0] < -1)
    ok("EAP: SE falls with more items", est.estimate([(1.3, 0, .5)] * 10)[1] < est.estimate([(1.3, 0, .5)] * 3)[1])
    sess = AdaptiveSession(bank, random.Random(1))
    while not sess.done():
        sess.record(sess.next_item(), 0.6)
    fams = [bank[i].family for i in sess.used]
    ok("adaptive: length within bounds and families capped",
       ADAPTIVE["min_items"] <= len(sess.used) <= ADAPTIVE["max_items"]
       and max(fams.count(f) for f in set(fams)) <= ADAPTIVE["max_per_family"]
       and set(ADAPTIVE["required_families"]) <= set(fams))
    s1 = SCENARIO_BY_ID["SJT-01"]
    ok("SJT: negation suppresses a red flag",
       not sjt.evaluate(s1, "I would not blame him and I would never ignore him.")["flags"])
    d = reps["CAND-3804"]["situational_judgment"]["scenarios"]
    ok("SJT: critical flag caps the score", all(s["score"] <= SJT_CRITICAL_CAP for s in d if s["critical_flag"])
       and any(s["critical_flag"] for s in d))
    c1 = reps["CAND-3803"]["situational_judgment"]["scenarios"][0]
    ok("SJT: premature escalation detected", any(f["id"] == "premature_escalation" for f in c1["flags"]))
    ok("SJT: every ideal answer scores level 5 with no flags",
       all(sjt.evaluate(s, s.ideal_answer())["level"] == 5 and not sjt.evaluate(s, s.ideal_answer())["flags"]
           for s in SCENARIOS))
    ok("clarity: structured > terse > hedged/contradictory",
       it("CAND-3801", "NUM-WR-10-15")["clarity"] > it("CAND-3802", "SEQ-DF-3-2-2")["clarity"]
       >= it("CAND-3804", "SEQ-DF-3-2-2")["clarity"])
    ok("recommendations are decision support only",
       all(r["combined"]["recommendation"] in ("Advance", "Human review", "Hold - human decision") for r in reps.values()))
    ok("critical flag never auto-advances",
       reps["CAND-3804"]["combined"]["recommendation"] != "Advance")
    leak = dict(DEMO_CANDIDATES[0], name="Test Person", gender="x")
    ok("protected attributes are dropped", "Test Person" not in json.dumps(build_report(leak, bank)))
    ok("combined weights sum to 1", all(abs(sum(r["combined"]["weights"].values()) - 1) < 1e-9 for r in reps.values()))
    dif = mantel_haenszel_dif(bank, FORM_A + ["NUM-WR-12-6", "SEQ-DB-2-1", "DED-F1-BLIPS", "CRT-02"],
                              planted="SEQ-DF-3-2-2")
    ok("DIF: planted item is class C, the others are not",
       all((r["class"] == "C") == r["planted"] for r in dif["items"]))
    if verbose:
        for n, v in checks:
            print(f"  [{'PASS' if v else 'FAIL'}] {n}")
        print(f"  {sum(v for _, v in checks)}/{len(checks)} checks passed")
        for p in qa["problems"][:10]:
            print("   QA:", p)
    return checks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run(args):
    bank = ItemBank(seed=args.seed)
    if args.bank:
        with open(args.bank, "w", encoding="utf-8") as fh:
            json.dump({"fingerprint": bank.fingerprint(), "items": [i.to_dict(True) for i in bank]},
                      fh, indent=2, default=str)
        print(f"item bank ({len(bank)} items) written to {args.bank}")
        return 0
    if args.input:
        with open(args.input, encoding="utf-8") as fh:
            cands = json.load(fh)
        if not isinstance(cands, list):
            raise ValueError("input must be a list of candidates")
    else:
        cands = DEMO_CANDIDATES
    scorer = ReasoningScorer()
    reports = [build_report(c, bank, scorer) for c in cands]
    for r in reports:
        print(render_text(r))
    if not args.json:
        return 0
    checks = selftest(verbose=False)
    qa = bank.quality_check(scorer)
    print("running simulation ...")
    sim = simulate_study(bank, n=args.simulate)
    rng = random.Random(3)
    demo = AdaptiveSession(bank, rng)
    while not demo.done():
        it = demo.next_item()
        demo.record(it, scorer.score(it, sim_transcript(it, 0.8, rng))["item_score"])
    dif = mantel_haenszel_dif(bank, FORM_A + ["NUM-WR-12-6", "SEQ-DB-2-1", "DED-F1-BLIPS", "CRT-02"],
                              planted="SEQ-DF-3-2-2")
    out = {
        "meta": {"engine": "aptitude_logic_engine", "version": VERSION, "day": 38,
                 "generated": date.today().isoformat(), "report_schema": REPORT_SCHEMA_ID,
                 "data": "Synthetic transcripts; no real candidate data.",
                 "scale": "0-100 for scores; theta on the N(0,1) ability scale"},
        "design": {"interviewer_script": INTERVIEWER_SCRIPT,
                   "item_score_weights": ITEM_SCORE_WEIGHTS,
                   "thresholds": {"slip_process_min": SLIP_PROCESS_MIN,
                                  "unsupported_process_max": UNSUPPORTED_PROCESS_MAX},
                   "adaptive": ADAPTIVE, "sjt_weights": SJT_WEIGHTS,
                   "sjt_critical_cap": SJT_CRITICAL_CAP, "bars_cuts": BARS_CUTS,
                   "phases": PHASES, "role_profiles": ROLE_PROFILES, "decision": DECISION},
        "item_bank": {"seed": bank.seed, "fingerprint": bank.fingerprint(), "size": len(bank),
                      "families": bank.summary(), "quality_check": qa,
                      "form_a": FORM_A,
                      "form_a_items": [bank[i].to_dict(detail=True) for i in FORM_A],
                      "items": [bank[i].to_dict() for i in bank.items if i not in FORM_A]},
        "scenario_bank": [s.to_dict() for s in SCENARIOS],
        "reports": reports,
        "adaptive_demo": {"true_theta": 0.8, "trace": demo.trace,
                          "final": {"theta": round(demo.theta, 3), "se": round(demo.se, 3),
                                    "score": theta_to_score(demo.theta, demo.se)}},
        "simulation": sim, "dif_screen": dif,
        "selftest": {"passed": sum(v for _, v in checks), "total": len(checks),
                     "checks": [{"name": n, "passed": v} for n, v in checks]},
    }
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"JSON written to {args.json}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 38 aptitude & logic evaluation engine")
    ap.add_argument("--json", help="write the full JSON output here")
    ap.add_argument("--input", help="candidate transcripts (JSON list)")
    ap.add_argument("--bank", help="export the item bank and exit")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--simulate", type=int, default=300)
    ap.add_argument("--seed", type=int, default=38)
    args = ap.parse_args(argv)
    if args.selftest:
        checks = selftest()
        return 0 if all(v for _, v in checks) else 1
    try:
        return run(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
