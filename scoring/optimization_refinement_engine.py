"""
Day 54 - Optimization & Refinement
==================================
Zecpath AI Recruitment Platform: measures where the Day 52 decision AI (FRA-1.0) goes wrong, fixes the causes
that can be fixed, and ships the result as a refined scoring model (FRA-1.1) with the evidence that it is
better. Nothing upstream is edited: Day 52 (and through it Days 51, 49, 48, 26, 13) and Day 30 are loaded by
path and their own functions are reused, so every "before" number is the real earlier engine.

One file covers the three Day 54 deliverables:

  1) Improved AI accuracy        -> ErrorAnalyzer, IntentRefiner (v3), RoundCalibration, before/after tables
       * false positives / negatives of FRA-1.0 split by root cause (undetected malpractice, score noise at
         the bars, must-pass noise, avoidable holds) on a held-out population;
       * intent detection v3: clause-aware, negation-aware, question-aware rules on top of the Day 30 v2
         model; measured on the Day 30 sets, a new challenge set (dev / holdout) and the 42 real Day 51
         screening answers, and pushed through the Day 26 screening scorer to show the score impact;
       * calibrated uncertainty (round noise estimated from the population's own inter-round covariances,
         no ground truth needed) and calibrated confidence (expected calibration error before / after).
  2) Optimization report         -> build() -> optimization_report.json, CLI --report
       error taxonomy, threshold search (train) and its held-out test, Pareto fronts, cross-round
       consistency, retest stability, fairness, intent results, speed benchmarks, demo re-decisions.
  3) Refined scoring logic       -> POLICY_V11, RefinedDecisionEngine (subclass of the Day 52 engine)
       * bands set by margin in calibrated standard deviations around the acceptability line (65) instead
         of fixed 70 / 60 lines;
       * R9 cross-round consistency hold: work rounds (technical + machine test) far above what the talk
         rounds (ATS + screening + HR) predict, on an equated scale, with no integrity flag -> Hold, never
         a rejection (the pattern undetected outside help leaves);
       * R5 refined: claims above evidence measured on the equated scale (Day 51's raw gap was biased);
       * confidence = calibrated probability that the automated outcome is right.

Evidence: everything decision-related is measured on seeded populations built by the Day 52 simulator
(Day 51 calibration generator + Day 49 integrity tag rates + Day 48 behaviour profiles). Train and test use
different seeds; the policy is chosen on train only. All of it is simulated and labelled as such.

Usage
-----
  python optimization_refinement_engine.py                 # build -> optimization_report.json
  python optimization_refinement_engine.py --candidate T05 # FRA-1.1 decision card + what changed vs FRA-1.0
  python optimization_refinement_engine.py --intent "I'd rather not relocate" --category availability
  python optimization_refinement_engine.py --errors | --optimize | --bench | --report | --selftest

Exit codes: 0 success, 1 a self-test or check failed, 2 setup error. Pure standard library.
"""
import argparse
import bisect
import collections
import copy
import difflib
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import time

VERSION = "1.0.0"
OUT_FILE = "optimization_report.json"
MODEL_VERSION = "FRA-1.1"
BASE_MODEL = "FRA-1.0"
AS_OF = "2026-10-05"

SRC = {
    "day52": ("scoring", "final_recommendation_engine.py"),
    "day30": ("screening_ai", "screening_optimization_suite.py"),
}
SEEDS = {"train": 5401, "test": 5402, "retest": 5403, "retest_train": 5405, "intent": 54}
POP_N = 4000


class SetupError(RuntimeError):
    pass


def _sha(text, n=16):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def _phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *SRC["day52"])):
            return c
    raise SetupError("Day 52 final_recommendation_engine.py not found (expected under 'scoring/')")


def _load_py(key, root):
    path = os.path.join(root, *SRC[key])
    if not os.path.isfile(path):
        raise SetupError(f"{key}: {path} not found")
    spec = importlib.util.spec_from_file_location(f"zecpath_{key}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"zecpath_{key}"] = mod          # Day 30 uses dataclasses, which look the module up
    spec.loader.exec_module(mod)
    return mod


class Sources:
    """Day 52 (which loads Day 51 -> Days 13/26/46 and reads Days 45/47/48/49/50) and Day 30."""

    def __init__(self, run_upstream=True):
        self.root = _find_root()
        self.d52 = _load_py("day52", self.root)
        self.d30 = _load_py("day30", self.root)
        self.s52 = self.d52.Sources(run_upstream=run_upstream)
        self.d51 = self.s52.d51

    def fingerprint(self):
        out = {}
        for key, parts in SRC.items():
            with open(os.path.join(self.root, *parts), "rb") as f:
                out[key] = {"file": "/".join(parts), "sha256_16": hashlib.sha256(f.read()).hexdigest()[:16]}
        out["day52_inputs"] = self.s52.fingerprint()
        return out


# ---------------------------------------------------------------------------
# 1) Fast kernel: Day 51 aggregation + Day 52 FRA-1.0 logic without building objects
# ---------------------------------------------------------------------------
TALK = ("ats", "screening", "hr")
WORK = ("technical", "machine_test")
BANDS = ("junior", "mid", "senior")
ACCEPT_LINE = 65.0          # Day 52 correctness line: Selected is right at hidden fit >= 65 (honest), Rejected < 65
PENDING_SD = 10.0           # Day 51 PENDING_SD: NRS sd of a round not taken yet (checked in the self-test)


class FastScorer:
    """Same numbers as Day 51 CrossRoundAggregator.aggregate + Day 52 DecisionEngine.decide for calculator
    inputs (checked candidate by candidate in the self-test), ~20x cheaper because no explanation, id,
    hash or JSON is built. Used for populations, threshold search and retests."""

    def __init__(self, d51, d52):
        self.d51, self.d52 = d51, d52
        self._w = {}

    def _weights(self, role, band):
        key = (role, band)
        if key not in self._w:
            self._w[key] = (self.d51.weights_for(role, band)[0], self.d51.must_pass_for(role))
        return self._w[key]

    def features(self, role, band, scores, sd_table=None):
        d51 = self.d51
        w, must = self._weights(role, band)
        done = [r for r in d51.ROUND_IDS if w[r] > 0 and r in scores]
        cov = round(sum(w[r] for r in done), 4)
        nrs = {r: d51.normalize(r, scores[r]) for r in done}
        wa = {r: round(w[r] / cov, 4) for r in done}
        raw = round(sum(wa[r] * nrs[r] for r in done), 1)
        mp = [r for r in must if r in nrs and nrs[r] < 50]
        fit = d51.MUST_PASS_CAP if (mp and raw > d51.MUST_PASS_CAP) else raw
        sdt = sd_table or d51.HiringFitCalculator.DEFAULT_SD
        sd = math.sqrt(sum((w[r] / cov) ** 2 * round(sdt[r], 2) ** 2 for r in done))
        lo, hi = round(max(0.0, fit - d51.Z90 * sd), 1), round(min(100.0, fit + d51.Z90 * sd), 1)
        return {"role": role, "band": band, "fit": fit, "raw": raw, "nrs": nrs, "wa": wa, "mp": mp,
                "coverage": cov, "sd_int": (hi - lo) / (2 * d51.Z90), "provisional": cov < d51.MIN_COVERAGE,
                "mp_pending": [r for r in must if w.get(r, 0) > 0 and r not in nrs]}

    @staticmethod
    def day51_conflict(nrs):
        """Day 51 G3 (consistency_checks): claims >= 15 NRS above demonstrated, or a bar straddle."""
        claimed = [nrs[r] for r in TALK[:2] if r in nrs]
        shown = [nrs[r] for r in ("hr",) + WORK if r in nrs]
        if claimed and len(shown) >= 2 and round(sum(claimed) / len(claimed) - sum(shown) / len(shown), 1) >= 15.0:
            return True
        return FastScorer.straddle(nrs)

    @staticmethod
    def straddle(nrs):
        demo = [nrs[r] for r in ("hr",) + WORK if r in nrs]
        return len(demo) >= 2 and max(demo) >= 70 and min(demo) < 50

    def decide_v10(self, f, tag, thresholds=None):
        """FRA-1.0 (Day 52) on calculator inputs: returns (category, decisive rule, confidence)."""
        d52 = self.d52
        th = thresholds or d52.THRESHOLDS
        sel, rej = th["select_at"], th["reject_below"]
        g3 = self.day51_conflict(f["nrs"])
        pen = min(d52.RISK_CAP, d52.INTEGRITY_PENALTY[tag] + (d52.CONFLICT_PENALTY if g3 else 0.0))
        d = round(f["fit"] - round(pen, 1), 1)
        sd = max(f["sd_int"], 0.5)
        e = round(sum(f["wa"][r] * d52.ROUND_CONF["medium"] for r in f["wa"]) * min(1.0, f["coverage"] / 0.85), 4)
        if tag == "HIGH":
            return "HOLD_REVIEW", "R1", round(100 * d52.SOURCE_CONF["high"] * e, 1)
        if f["provisional"] or f["mp_pending"]:
            return "HOLD_REVIEW", "R2", 95.0
        if f["mp"]:
            worst = min(f["mp"], key=lambda r: f["nrs"][r])
            sdr = round(self.d51.HiringFitCalculator.DEFAULT_SD[worst], 2)
            cat, rule = "REJECTED", "R3"
            p = max(_phi((50.0 - f["nrs"][worst]) / max(sdr, 0.5)), _phi((rej - d) / sd))
        elif d >= sel:
            cat, rule, p = "SELECTED", "R6", _phi((d - sel) / sd)
        elif d >= rej:
            return "HOLD_REVIEW", "R6", round(100 * (_phi((sel - d) / sd) - _phi((rej - d) / sd)) * e, 1)
        else:
            cat, rule, p = "REJECTED", "R6", _phi((rej - d) / sd)
        if cat == "SELECTED" and tag == "MEDIUM":
            return "HOLD_REVIEW", "R4", round(100 * d52.SOURCE_CONF["high"] * e, 1)
        if cat == "SELECTED" and g3:
            return "HOLD_REVIEW", "R5", round(95.0 * e, 1)
        conf = round(100 * p * e, 1)
        if conf < d52.LOW_CONFIDENCE:
            return "HOLD_REVIEW", "R8", round(100 * 0.95 * e, 1)
        return cat, rule, conf


# ---------------------------------------------------------------------------
# 2) Populations (simulated): Day 52 simulator, train / test / retest
# ---------------------------------------------------------------------------
def build_population(src, scorer, n, seed):
    """Day 52 simulate() (hidden ability z, Day 49 tag rates, Day 48 behaviour, cheat lift) -> feature rows.
    true_fit is the Day 52 definition: the same engine on the noise-free round scores."""
    pop = src.d52.simulate(src.s52, n=n, seed=seed)
    rows = []
    for p in pop:
        f = scorer.features(p["role"], p["band"], {r: p[r] for r in src.d51.ROUND_IDS})
        tf = scorer.features(p["role"], p["band"], {k: round(v, 2) for k, v in p["truth_scores"].items()})
        f.update(id=p["id"], z=p["z"], tag=p["tag"], mal=p["malpractice"], true=tf["fit"],
                 behaviour=p["behaviour"], scores={r: p[r] for r in src.d51.ROUND_IDS})
        rows.append(f)
    return rows


def retest_population(src, scorer, rows, seed):
    """Same people (ability, role, band, malpractice, integrity tag), fresh measurement noise: the Day 51
    simulate_population noise model and the Day 52 cheat lift, re-drawn."""
    d51, d52 = src.d51, src.d52
    rng = random.Random(seed)
    clip = d51._clip
    out = []
    for r in rows:
        z, band = r["z"], r["band"]
        level = d51.BAND_BAR[band] + 0.55 * z + rng.gauss(0, 0.35)
        sc = {"ats": round(clip(58 + 10 * z + d51.ATS_BAND_BIAS[band] + rng.gauss(0, 9)), 1),
              "screening": round(clip(72 + 8 * z + rng.gauss(0, 8)), 1),
              "hr": round(clip(68 + 8 * z + rng.gauss(0, 6)), 1),
              "technical": round(level - d51.BAND_BAR[band], 2),
              "machine_test": round(clip(68 + 13 * z + rng.gauss(0, 8)), 1)}
        if r["mal"]:
            sc["technical"] = round(sc["technical"] + d52.CHEAT_LIFT["technical"], 2)
            sc["machine_test"] = round(min(100.0, sc["machine_test"] + d52.CHEAT_LIFT["machine_test"]), 1)
        f = scorer.features(r["role"], band, sc)
        f.update({k: r[k] for k in ("id", "z", "tag", "mal", "true", "behaviour")}, scores=sc)
        out.append(f)
    return out


# ---------------------------------------------------------------------------
# 3) Error analysis (false positives / negatives, avoidable holds) with root causes
# ---------------------------------------------------------------------------
ERROR_TYPES = {
    "FS_MALPRACTICE": "Selected, but the candidate had undetected outside help (integrity tag CLEAR/LOW)",
    "FS_NOISE": "Selected, but the hidden fit is below 65: round noise lifted the score over the bar",
    "FR_NOISE": "Rejected, but the hidden fit is 65+: round noise dropped the score under the bar (R6)",
    "FR_MUSTPASS": "Rejected by R3 (a must-pass round < 50) although the hidden fit is 65+",
    "HOLD_AVOIDABLE": "Held although the outcome was clear (hidden fit >= 72 honest, or < 58) - reviewer time",
}
TRUTH_CLASSES = ["good (fit >= 70)", "borderline (60-70)", "weak (< 60)", "malpractice"]


def truth_class(r):
    if r["mal"]:
        return "malpractice"
    return "good (fit >= 70)" if r["true"] >= 70 else "borderline (60-70)" if r["true"] >= 60 else "weak (< 60)"


def classify_outcome(r, cat, rule):
    if cat == "SELECTED":
        return "FS_MALPRACTICE" if r["mal"] else "FS_NOISE" if r["true"] < ACCEPT_LINE else "OK"
    if cat == "REJECTED":
        return ("FR_MUSTPASS" if rule == "R3" else "FR_NOISE") if r["true"] >= ACCEPT_LINE else "OK"
    if (r["true"] >= 72 and not r["mal"]) or r["true"] < 58:
        return "HOLD_AVOIDABLE"
    return "HOLD_NEEDED"


class ErrorAnalyzer:
    def __init__(self, rows, decisions):
        self.rows, self.dec = rows, decisions       # decisions: list of (category, rule, confidence)

    def summary(self):
        n = len(self.rows)
        kinds = collections.Counter(classify_outcome(r, c, k) for r, (c, k, _) in zip(self.rows, self.dec))
        auto = sum(1 for c, _, _ in self.dec if c != "HOLD_REVIEW")
        wrong = sum(kinds[k] for k in ("FS_MALPRACTICE", "FS_NOISE", "FR_NOISE", "FR_MUSTPASS"))
        mal = [i for i, r in enumerate(self.rows) if r["mal"]]
        good = [i for i, r in enumerate(self.rows) if r["true"] >= 70 and not r["mal"]]
        return {"n": n, "automated": auto, "hold_rate": round(1 - auto / n, 4),
                "incorrect_decisions": wrong, "automated_accuracy": round(1 - wrong / max(1, auto), 4),
                "error_rate_per_1000": round(1000 * wrong / n, 1),
                "malpractice_selected_pct": round(100 * sum(self.dec[i][0] == "SELECTED" for i in mal) / max(1, len(mal)), 1),
                "good_honest_rejected_pct": round(100 * sum(self.dec[i][0] == "REJECTED" for i in good) / max(1, len(good)), 2),
                "by_type": {k: kinds.get(k, 0) for k in list(ERROR_TYPES) + ["HOLD_NEEDED", "OK"]}}

    def confusion(self):
        m = {t: {"SELECTED": 0, "HOLD_REVIEW": 0, "REJECTED": 0} for t in TRUTH_CLASSES}
        for r, (c, _, _) in zip(self.rows, self.dec):
            m[truth_class(r)][c] += 1
        return m

    def root_causes(self):
        """What the wrong automated decisions have in common (the analysis that drove the refinements)."""
        out = {}
        for kind in ("FS_MALPRACTICE", "FS_NOISE", "FR_NOISE", "FR_MUSTPASS", "HOLD_AVOIDABLE"):
            g = [(r, d) for r, d in zip(self.rows, self.dec) if classify_outcome(r, d[0], d[1]) == kind]
            if not g:
                out[kind] = {"n": 0}
                continue
            out[kind] = {"n": len(g), "meaning": ERROR_TYPES[kind],
                         "mean_observed_fit": round(statistics.mean(r["fit"] for r, _ in g), 1),
                         "mean_hidden_fit": round(statistics.mean(r["true"] for r, _ in g), 1),
                         "mean_distance_to_nearest_bar": round(statistics.mean(
                             min(abs(r["fit"] - 70), abs(r["fit"] - 60)) for r, _ in g), 1),
                         "integrity_tags": dict(collections.Counter(r["tag"] for r, _ in g)),
                         "by_band": dict(collections.Counter(r["band"] for r, _ in g)),
                         "by_rule": dict(collections.Counter(d[1] for _, d in g))}
            if kind == "FS_MALPRACTICE":
                out[kind]["mean_work_minus_talk_nrs"] = round(statistics.mean(
                    statistics.mean(r["nrs"][x] for x in WORK) - statistics.mean(r["nrs"][x] for x in TALK)
                    for r, _ in g), 1)
        return out

    def examples(self, k=2):
        out = []
        for kind in ("FS_MALPRACTICE", "FS_NOISE", "FR_NOISE", "HOLD_AVOIDABLE"):
            g = [(r, d) for r, d in zip(self.rows, self.dec) if classify_outcome(r, d[0], d[1]) == kind][:k]
            for r, d in g:
                out.append({"type": kind, "id": r["id"], "role": r["role"], "band": r["band"], "tag": r["tag"],
                            "observed_fit": r["fit"], "hidden_fit": r["true"], "decision": d[0], "rule": d[1],
                            "nrs": {x: round(v, 1) for x, v in r["nrs"].items()}})
        return out


# ---------------------------------------------------------------------------
# 4) Round calibration: one-factor model on the population's own inter-round covariances
# ---------------------------------------------------------------------------
def _cov(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (len(a) - 1)


class RoundCalibration:
    """Every round score = mean + loading x ability + noise. For a round r and any two others s, t:
    loading_r^2 = cov(r,s) cov(r,t) / cov(s,t) (median over the pairs), noise_r^2 = var_r - loading_r^2.
    Needs only completed rounds, never the hidden truth - so it can run on real candidate data."""

    def __init__(self, rows, rounds):
        self.rounds = rounds
        self.table = {}
        for band in BANDS:
            g = [r for r in rows if r["band"] == band and all(x in r["nrs"] for x in rounds)]
            x = {k: [r["nrs"][k] for r in g] for k in rounds}
            c = {(a, b): _cov(x[a], x[b]) for a in rounds for b in rounds}
            for k in rounds:
                others = [o for o in rounds if o != k]
                lam2 = statistics.median(c[k, s] * c[k, t] / c[s, t] for s, t in itertools.combinations(others, 2))
                self.table[k, band] = {"mean": round(sum(x[k]) / len(x[k]), 2), "loading": round(math.sqrt(lam2), 3),
                                       "noise": round(math.sqrt(max(0.0, c[k, k] - lam2)), 3), "n": len(g)}

    def noise(self, rid, band):
        return self.table[rid, band]["noise"]

    def z(self, rid, band, nrs):
        t = self.table[rid, band]
        return (nrs - t["mean"]) / t["loading"], (t["noise"] / t["loading"]) ** 2

    def to_json(self):
        return {f"{k}|{b}": v for (k, b), v in sorted(self.table.items())}

    @staticmethod
    def check_against_truth(rows, rounds):
        """Simulation only: regress each round on the hidden ability to see whether the factor model got
        the loadings and noise right."""
        out = {}
        for band in BANDS:
            g = [r for r in rows if r["band"] == band and not r["mal"]]
            mz = statistics.mean(r["z"] for r in g)
            for k in rounds:
                my = statistics.mean(r["nrs"][k] for r in g)
                sl = sum((r["z"] - mz) * (r["nrs"][k] - my) for r in g) / sum((r["z"] - mz) ** 2 for r in g)
                res = statistics.pstdev([r["nrs"][k] - my - sl * (r["z"] - mz) for r in g])
                out[f"{k}|{band}"] = {"nrs_at_average_ability": round(my - sl * mz, 1), "slope": round(sl, 2),
                                      "noise": round(res, 2)}
        return out


# ---------------------------------------------------------------------------
# 5) Cross-round consistency model (equated scale)
# ---------------------------------------------------------------------------
class ConsistencyModel:
    """Puts every round on one ability scale (z_r = (NRS - band mean) / loading, se_r = noise / loading), then
    compares the work rounds with the talk rounds:  delta = (z_work - z_talk) / se.  For honest candidates
    delta ~ N(0, 1) whatever the round's own scale, so one threshold means the same thing for every role and
    band. Also returns Q, the chi-square spread of all rounds around their common estimate."""

    def __init__(self, calib):
        self.cal = calib

    def assess(self, nrs, band):
        z, v = {}, {}
        for r, x in nrs.items():
            if (r, band) in self.cal.table:
                z[r], v[r] = self.cal.z(r, band, x)
        if not z:
            return {"delta": None, "q": None, "z": {}}

        def pooled(rs):
            rs = [r for r in rs if r in z]
            if not rs:
                return None, None
            p = sum(1 / v[r] for r in rs)
            return sum(z[r] / v[r] for r in rs) / p, 1 / p

        zw, vw = pooled(WORK)
        zt, vt = pooled(TALK)
        za, _ = pooled(list(z))
        q = sum((z[r] - za) ** 2 / v[r] for r in z)
        delta = None if zw is None or zt is None else (zw - zt) / math.sqrt(vw + vt)
        return {"delta": None if delta is None else round(delta, 3), "q": round(q, 2), "df": len(z) - 1,
                "z": {r: round(x, 2) for r, x in z.items()},
                "z_work": None if zw is None else round(zw, 2), "z_talk": None if zt is None else round(zt, 2)}


def inter_round_agreement(rows):
    """Spearman correlation between rounds (honest candidates) and the raw gap between rounds at equal ability."""
    hon = [r for r in rows if not r["mal"]]
    rid = list(TALK + WORK)
    sp = {}
    for a, b in itertools.combinations(rid, 2):
        sp[f"{a}~{b}"] = round(_spearman([r["nrs"][a] for r in hon], [r["nrs"][b] for r in hon]), 3)
    return sp


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def _spearman(a, b):
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))


# ---------------------------------------------------------------------------
# 6) Refined scoring logic FRA-1.1
# ---------------------------------------------------------------------------
# Chosen on the train population by ThresholdOptimizer (objective: fewest incorrect automated decisions at a
# reviewer workload no higher than FRA-1.0's; ties -> centre closest to 65). build() re-runs the search and
# records whether this policy is still on the optimum (policy_check in the JSON).
POLICY_V11 = {
    "accept_line": 65.0,             # centre of the decision: hidden fit 65 = acceptable hire (Day 52 definition)
    "select_margin_sd": 1.0625,      # Selected when decision score >= 65 + 1.0625 x sd  (sd ~ 3.9 -> about 69.1)
    "reject_margin_sd": 1.6875,      # Rejected when decision score <  65 - 1.6875 x sd  (about 58.4)
    "r9_delta": 1.5,                 # R9: work rounds >= 1.5 se above the talk rounds, integrity CLEAR/LOW -> Hold
    "r5_delta": -2.0,                # R5: talk rounds >= 2.0 se above the work rounds (claims above evidence) -> Hold
    "low_confidence": 60.0,          # R8 kept: an automated outcome below 60% calibrated confidence -> Hold
    "r3_confidence": 80.0,           # R3 rejects only when P(must-pass round truly < 50) >= 80%
    "missing_integrity_factor": 0.92,
}
_P = POLICY_V11
RULE_R9 = {"id": "R9", "kind": "cap", "name": "Work rounds far above talk rounds", "outcome": "SELECTED -> HOLD_REVIEW",
           "when": f"equated delta(work - talk) >= {_P['r9_delta']} se with integrity CLEAR/LOW/none",
           "why": "the pattern undetected outside help leaves; a person checks the work-round evidence - never a "
                  "rejection, never a penalty"}
RULE_CHANGES = [
    {"rule": "R6", "fra10": "fixed bars: >= 70 Selected, 60-70 Hold, < 60 Rejected (+ R8 at 60% confidence)",
     "fra11": f"margin bars in calibrated sd around 65: >= 65 + {_P['select_margin_sd']} sd Selected, "
              f"< 65 - {_P['reject_margin_sd']} sd Rejected",
     "why": "the bars now move with each candidate's real uncertainty: a precise profile is decided closer to 65, "
            "an uncertain one is held; the hold budget saved pays for R9"},
    {"rule": "R9 (new)", "fra10": "-",
     "fra11": f"work rounds >= {_P['r9_delta']} se above talk rounds, integrity CLEAR/LOW -> Hold",
     "why": "most FRA-1.0 false selections were undetected malpractice (Day 49 CLEAR/LOW) whose technical and "
            "machine-test rounds sat well above their ATS, screening and HR rounds"},
    {"rule": "R5", "fra10": "Day 51 G3: raw claimed-minus-demonstrated gap >= 15 NRS or bar straddle",
     "fra11": f"equated delta <= {_P['r5_delta']} se with work rounds at or below average, or bar straddle",
     "why": "at equal ability the talk rounds sit 5-26 NRS below the work rounds, so the raw gap is biased and "
            "almost never fired"},
    {"rule": "uncertainty", "fra10": "Day 51 calculator round sd (ATS 7, screening 6, HR 5, technical 6, machine 5)",
     "fra11": "round noise estimated from inter-round covariances (about 7-9 NRS); stated sd used if larger",
     "why": "the Day 51 90% intervals covered the hidden fit far less than 90% of the time"},
    {"rule": "confidence", "fra10": "100 x P(true score beyond the bar) x evidence quality",
     "fra11": "100 x P(automated outcome correct) x (1 - hidden-malpractice rate) (x 0.92 if integrity not assessed)",
     "why": "FRA-1.0 confidence under-stated its own accuracy (see calibration)"},
    {"rule": "intent", "fra10": "Day 30 v2 intent model", "fra11": "v3: clauses, negation, question form, closed answers",
     "why": "v2 read domain words (later, policy, explain, machine) as requests, short closed answers as vague, "
            "and its spelling repair corrupted 14 keywords"},
]


class RefinedLogic:
    """FRA-1.1 decision on a feature dict (from FastScorer or from a Day 51 unified object)."""

    def __init__(self, d52, calib, policy=None):
        self.d52, self.cal = d52, calib
        self.cons = ConsistencyModel(calib)
        self.p = dict(POLICY_V11 if policy is None else policy)
        self.p_hidden = 0.0                     # P(undetected malpractice | auto-Selected); set by calibrate_hidden

    def sd_cal(self, f, stated=None):
        stated = stated or {}
        var = sum(f["wa"][r] ** 2 * max(stated.get(r, 0.0), self.cal.noise(r, f["band"])) ** 2 for r in f["wa"])
        if f.get("pending_weight"):
            var = var * f["coverage"] ** 2 + (f["pending_weight"] * PENDING_SD) ** 2
        return math.sqrt(var)

    def decide(self, f, tag, stated_sd=None, integrity_missing=False):
        """Returns a dict: category, rule, fired, codes, d, sd, penalty, confidence, delta, lines."""
        P, d52 = self.p, self.d52
        tau = P["accept_line"]
        cons = self.cons.assess(f["nrs"], f["band"])
        delta = cons["delta"]
        claims = delta is not None and delta <= P["r5_delta"] and cons["z_work"] <= 0.0
        conflict = FastScorer.straddle(f["nrs"]) or claims
        lv = tag or "CLEAR"
        pen = round(min(d52.RISK_CAP, d52.INTEGRITY_PENALTY.get(lv, 0.0) + (d52.CONFLICT_PENALTY if conflict else 0.0)), 1)
        d = round(f["fit"] - pen, 1)
        sd = max(self.sd_cal(f, stated_sd), 0.5)
        sel_line, rej_line = round(tau + P["select_margin_sd"] * sd, 1), round(tau - P["reject_margin_sd"] * sd, 1)
        q = P["missing_integrity_factor"] if integrity_missing else 1.0
        out = {"d": d, "sd": sd, "penalty": pen, "delta": delta, "q_stat": cons["q"], "conflict": conflict,
               "lines": {"select_at": sel_line, "reject_below": rej_line}, "fired": [], "codes": [], "consistency": cons}

        def done(cat, rule, p_ok, code=None):
            out["fired"].append(rule)
            if code:
                out["codes"].append(code)
            out.update(category=cat, rule=rule, confidence=round(100 * p_ok * q, 1))
            return out

        if lv == "HIGH":
            return done("HOLD_REVIEW", "R1", 0.95, "H-INT-HIGH")
        if f.get("provisional") or f.get("mp_pending"):
            return done("HOLD_REVIEW", "R2", 0.95, "H-EVIDENCE")
        if f["mp"]:
            # R3 refined: the must-pass round itself must be confidently below its bar. A round just under 50
            # is as likely noise as a real gap, so the uncapped score decides: clearly low -> Rejected on the
            # score (R6), otherwise Hold (never Selected while a must-pass round reads below its bar).
            worst = min(f["mp"], key=lambda r: f["nrs"][r])
            sdr = max((stated_sd or {}).get(worst, 0.0), self.cal.noise(worst, f["band"]))
            p_round = _phi((50.0 - f["nrs"][worst]) / sdr)
            out["mp_round_p"] = round(p_round, 3)
            if 100 * p_round * q >= P["r3_confidence"]:
                return done("REJECTED", "R3", max(p_round, _phi((tau - d) / sd)), "R-MUSTPASS")
            d_raw = round(f.get("raw", f["fit"]) - pen, 1)
            out["fired"].append("R3")
            if -(d_raw - tau) / sd > P["reject_margin_sd"] and 100 * _phi((tau - d_raw) / sd) * q >= P["low_confidence"]:
                out["d"] = d_raw
                return done("REJECTED", "R6", _phi((tau - d_raw) / sd), "R-SCORE")
            return done("HOLD_REVIEW", "R3", 0.95, "H-MUSTPASS-NEAR")
        u = (d - tau) / sd                      # margin in calibrated sd (lines above are for display)
        if u >= P["select_margin_sd"]:
            cat, p = "SELECTED", _phi((d - tau) / sd) * (1 - self.p_hidden)
        elif -u > P["reject_margin_sd"]:
            cat, p = "REJECTED", _phi((tau - d) / sd)
        else:
            return done("HOLD_REVIEW", "R6", 0.95, "H-BORDER")
        out["fired"].append("R6")
        if cat == "SELECTED" and lv == "MEDIUM":
            return done("HOLD_REVIEW", "R4", 0.95, "H-INT-MED")
        if cat == "SELECTED" and conflict:
            return done("HOLD_REVIEW", "R5", 0.95, "H-CONFLICT")
        if cat == "SELECTED" and lv in ("CLEAR", "LOW") and delta is not None and delta >= P["r9_delta"]:
            return done("HOLD_REVIEW", "R9", 0.95, "H-CONSIST")
        if 100 * p * q < P["low_confidence"]:
            return done("HOLD_REVIEW", "R8", 0.95, "H-LOWCONF")
        out["fired"].remove("R6")
        return done(cat, "R6", p, "S-SCORE" if cat == "SELECTED" else "R-SCORE")

    def calibrate_hidden(self, rows):
        """Share of auto-Selected candidates that were undetected malpractice on the train population."""
        sel = [r for r in rows if self.decide(r, r["tag"])["category"] == "SELECTED"]
        self.p_hidden = round(sum(r["mal"] for r in sel) / max(1, len(sel)), 4)
        return self.p_hidden


# ---------------------------------------------------------------------------
# 7) Threshold optimizer: sorted-prefix search (all grid points from one sort)
# ---------------------------------------------------------------------------
class ThresholdOptimizer:
    """For a fixed accept line and R9 threshold each candidate either has a fixed outcome (R1/R2/R3, caps) or
    a standardised margin u = (d - line) / sd: Selected iff u >= m_s, Rejected iff u < -m_r. Sorting u once
    turns every (m_s, m_r) pair into two binary searches, so the full grid costs O(n log n) per (line, R9)
    instead of re-running the engine for every grid point."""

    LINES = [ACCEPT_LINE]                  # the centre is the line that defines a correct decision (fixed)
    R9 = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, None]
    MARGINS = [x / 16 for x in range(0, 41)]   # 0 .. 2.5 sd in steps of 1/16 sd

    def __init__(self, logic):
        self.logic = logic

    def _base(self, rows):
        """Everything that does not depend on the searched knobs, computed once per candidate:
        decision score, calibrated sd, consistency delta, conflict, R1/R2 outcome, must-pass probability."""
        out = []
        for r in rows:
            o = self.logic.decide(r, r["tag"])
            mp_p = None
            if r["mp"]:
                worst = min(r["mp"], key=lambda x: r["nrs"][x])
                mp_p = _phi((50.0 - r["nrs"][worst]) / self.logic.cal.noise(worst, r["band"]))
            out.append((round(r["fit"] - o["penalty"], 1), round(r["raw"] - o["penalty"], 1), o["sd"], o["delta"],
                        o["conflict"], o["rule"] if o["rule"] in ("R1", "R2") else None, mp_p))
        return out

    def _prepare(self, rows, line, r9, base=None):
        P = dict(self.logic.p, accept_line=line, r9_delta=99.0 if r9 is None else r9)
        base = base or self._base(rows)
        s_wrong, s_ok, r_wrong, r_ok, fixed = [], [], [], [], collections.Counter()
        for r, (d, d_raw, sd, delta, conflict, early, mp_p) in zip(rows, base):
            if early:
                fixed[classify_outcome(r, "HOLD_REVIEW", early)] += 1
                continue
            if mp_p is not None:                     # R3 (confident) / R6 on the uncapped score / Hold
                if 100 * mp_p >= P["r3_confidence"]:
                    fixed[classify_outcome(r, "REJECTED", "R3")] += 1
                else:                                # never Selected; Rejected only on the uncapped score
                    (r_wrong if r["true"] >= ACCEPT_LINE else r_ok).append(-(d_raw - line) / sd)
                continue
            u = (d - line) / sd
            capped = (r["tag"] in ("MEDIUM", "HIGH") or conflict or (delta is not None and delta >= P["r9_delta"]))
            if not capped:
                (s_wrong if (r["mal"] or r["true"] < ACCEPT_LINE) else s_ok).append(u)
            (r_wrong if r["true"] >= ACCEPT_LINE else r_ok).append(-u)
        for a in (s_wrong, s_ok, r_wrong, r_ok):
            a.sort()
        floor = _inv_phi(P["low_confidence"] / 100.0)          # R8: margins below this are held anyway
        if self.logic.p_hidden:
            raise ValueError("search with p_hidden = 0 (it is calibrated after the policy is chosen)")
        return s_wrong, s_ok, r_wrong, r_ok, fixed, floor

    @staticmethod
    def _count(prep, n, ms, mr):
        s_wrong, s_ok, r_wrong, r_ok, fixed, floor = prep
        ms, mr = max(ms, floor), max(mr, floor)
        fs = len(s_wrong) - bisect.bisect_left(s_wrong, ms)
        so = len(s_ok) - bisect.bisect_left(s_ok, ms)
        fr = len(r_wrong) - bisect.bisect_right(r_wrong, mr)
        ro = len(r_ok) - bisect.bisect_right(r_ok, mr)
        fr_fixed = fixed["FR_MUSTPASS"] + fixed["FR_NOISE"]
        auto = fs + so + fr + ro + fr_fixed + fixed["OK"]
        wrong = fs + fr + fr_fixed
        return {"incorrect": wrong, "wrong_select": fs, "wrong_reject": fr + fr_fixed,
                "hold_rate": round((n - auto) / n, 4), "automated_accuracy": round(1 - wrong / max(1, auto), 4)}

    def search(self, rows, max_hold, min_width=0.0):
        """Fewest incorrect decisions with hold rate <= max_hold and a no-decision band at least min_width
        calibrated sd wide (stability guard); among equivalent optima the line closest to 65 wins."""
        t0 = time.perf_counter()
        grid = []
        base = self._base(rows)
        for line in self.LINES:
            for r9 in self.R9:
                prep = self._prepare(rows, line, r9, base)
                for ms in self.MARGINS:
                    for mr in self.MARGINS:
                        m = self._count(prep, len(rows), ms, mr)
                        grid.append(({"accept_line": line, "select_margin_sd": ms, "reject_margin_sd": mr,
                                      "r9_delta": r9}, m))
        secs = time.perf_counter() - t0
        feasible = [g for g in grid if g[1]["hold_rate"] <= max_hold and
                    g[0]["select_margin_sd"] + g[0]["reject_margin_sd"] >= min_width - 1e-9]
        feasible.sort(key=lambda g: (g[1]["incorrect"], g[1]["hold_rate"]))
        top = feasible[0][1]
        tied = [g for g in feasible if g[1]["incorrect"] == top["incorrect"]
                and g[1]["hold_rate"] - top["hold_rate"] < 0.002]
        tied.sort(key=lambda g: (abs(g[0]["accept_line"] - 65.0), g[1]["hold_rate"], -g[0]["reject_margin_sd"]))
        return {"grid_points": len(grid), "feasible": len(feasible), "seconds": round(secs, 3), "best": tied[0],
                "ties": [g[0] for g in tied], "grid": grid}

    @staticmethod
    def pareto(points):
        """points: (hold_rate, incorrect, params) -> lower-left frontier sorted by hold rate."""
        front, best = [], None
        for h, e, p in sorted(points, key=lambda x: (x[0], x[1])):
            if best is None or e < best:
                front.append({"hold_rate": h, "incorrect": e, "params": p})
                best = e
        return front


def _inv_phi(p):
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


STABILITY_SHARE = 0.9      # the FRA-1.1 no-decision band may not be narrower than 90% of FRA-1.0's


def fra10_band_width(src, logic, rows):
    """FRA-1.0's effective no-decision band in calibrated sd: its bars are 70 / 60 plus the R8 margin
    (confidence 60 needs P >= 60 / (100 x evidence quality) beyond each bar)."""
    d52 = src.d52
    out = []
    for r in rows:
        e = sum(r["wa"][x] * d52.ROUND_CONF["medium"] for r_ in (r,) for x in r["wa"]) * min(1.0, r["coverage"] / 0.85)
        k = _inv_phi(min(0.999, d52.LOW_CONFIDENCE / (100 * e)))
        width = (d52.THRESHOLDS["select_at"] - d52.THRESHOLDS["reject_below"]) + 2 * k * max(r["sd_int"], 0.5)
        out.append(width / logic.sd_cal(r))
    return round(statistics.mean(out), 3)


def fra10_family(scorer, rows):
    """FRA-1.0 with its two bars moved (the only knobs Day 52 had): for the Pareto comparison."""
    pts = []
    for sel in [66, 67, 68, 69, 70, 71, 72, 73, 74]:
        for rej in [55, 56, 57, 58, 59, 60, 61, 62, 63, 64]:
            if rej >= sel:
                continue
            th = {"select_at": float(sel), "reject_below": float(rej)}
            dec = [scorer.decide_v10(r, r["tag"], th) for r in rows]
            s = ErrorAnalyzer(rows, dec).summary()
            pts.append((s["hold_rate"], s["incorrect_decisions"], th))
    return pts


# ---------------------------------------------------------------------------
# 8) Intent detection v3 (refines the Day 30 v2 model)
# ---------------------------------------------------------------------------
INTENTS = ["ANSWER", "VAGUE", "CONFUSION", "REPEAT_REQUEST", "REFUSAL", "RESCHEDULE", "HUMAN_REQUEST", "OFF_TOPIC"]
PRIORITY = ["HUMAN_REQUEST", "RESCHEDULE", "REFUSAL", "CONFUSION", "REPEAT_REQUEST", "ANSWER", "OFF_TOPIC", "VAGUE"]
SPLIT_RE = re.compile(r"\?|;|!|\.(?=\s|$)|\bbut\b|\bhowever\b|\balthough\b|\bthough\b", re.I)
V3_REQUESTS = {
    "REPEAT_REQUEST": [r"(can|could|would|will) you (please )?(repeat|say (that|it) (again|once more))",
                       r"\b(please|kindly) repeat\b", r"\brepeat (that|it|the question|the last|again)\b", r"^repeat\b",
                       r"\brepeat$", r"\bpardon\b", r"come again", r"once more", r"one more time",
                       r"(say|ask) (that|it|the question) again", r"\b(that|it|question) again\b", r"again please",
                       r"^again\b", r"(missed|miss) (that|it|the question)", r"excuse me",
                       r"(could not|cannot|did not|can not) (hear|catch)", r"line (broke|is bad)", r"you broke up",
                       r"network is (bad|poor)"],
    "CONFUSION": [r"(did not|do not|does not) (understand|get|follow)", r"not following", r"\bconfus",
                  r"what do you mean", r"\bdo you mean\b", r"what exactly", r"not clear", r"unclear", r"rephrase",
                  r"(can|could|would) you (please )?explain", r"please explain", r"^explain\b", r"simpler",
                  r"i am lost", r"which (part|project|role|company|one)\b", r"what is the question",
                  r"not sure what you", r"(are|were) you asking"],
    "REFUSAL": [r"(rather|prefer) not (to )?(answer|say|share|disclose|discuss|tell|talk|comment|go into|get into)",
                r"(rather|prefer) not (to )?\w+ (that|this|it)( one)?$",
                r"(rather|prefer) not$", r"do not want to (share|answer|say|discuss|disclose|talk|tell)", r"\bskip\b",
                r"not comfortable", r"\bdecline\b", r"not willing", r"no comment", r"\bi will pass\b",
                r"keep (that|it|this) private", r"will not (discuss|answer|say|share)", r"(that|it) is (too )?personal",
                r"too personal", r"confidential", r"(cannot|can not) (share|disclose|say)"],
    "RESCHEDULE": [r"call (me )?(back|later)", r"call me (after|tomorrow|in|at|on|tonight)", r"give me a call",
                   r"ring me", r"not a good time", r"bad time", r"\bbusy\b", r"\bdriving\b",
                   r"in (the middle of )?a meeting", r"\btravell?ing\b", r"reschedule", r"another time",
                   r"(talk|speak|do this|continue) .{0,20}\b(later|tomorrow|evening|weekend)\b"],
    "HUMAN_REQUEST": [r"(real|actual) (person|human)",
                      r"(talk|speak|connect|transfer|put)\b.{0,25}\b(human|person|recruiter|hr|someone|manager|your team)\b",
                      r"\b(are you|is this|am i)\b.{0,25}\b(bot|robot|machine|human|real)\b",
                      r"is there a (real )?(recruiter|person|human)", r"\bprefer a person\b"],
}
NEGATABLE = {"RESCHEDULE", "REPEAT_REQUEST", "HUMAN_REQUEST"}
V3_VAGUE = [r"\bmaybe\b", r"\bperhaps\b", r"i guess", r"i suppose", r"not (really )?(sure|certain)",
            r"(hard|difficult) to (say|put)", r"\bdepends\b", r"kind of", r"sort of", r"somewhat", r"more or less",
            r"\bprobably\b", r"i think", r"no idea", r"could not say", r"(cannot|can not) recall",
            r"do not (really )?remember", r"could be", r"\bvaries\b", r"something (like|around)", r"bit of everything",
            r"here and there", r"\bwhatever\b", r"while ago", r"in that range", r"many things", r"pretty much",
            r"^not really$", r"i would say"]
SMALL_TALK = [r"weather (like|there|today|in)", r"\bcricket\b", r"game last", r"match (yesterday|last night|today)",
              r"watch the match", r"traffic in your", r"how is the traffic", r"by the way", r"before that",
              r"tell me about"]
LEAD_WORDS = re.compile(r"^((sorry|yes|yeah|no|hey|hello|hi|excuse me|one thing|first)\s+)+")
QUESTION_START = re.compile(r"^(what|how|which|where|who|when|why|is|are|do|does|did|will|would|can you tell)\b")
QUESTION_TOPIC = re.compile(r"\b(you|your|company|role|team|office|policy|salary range|benefits|culture|remote|"
                            r"leave|sponsor|metro|there|work from home|perks)\b")
PREFERENCE = re.compile(r"(rather|prefer) not (to )?(relocate|travel|move|work|join|shift|commute|do)")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
DEGREE_RE = re.compile(r"\b(b tech|m tech|mba|bca|mca|bsc|msc|bachelors?|masters?|degree|graduate|graduated|"
                       r"graduation|phd|diploma)\b")
SKILLS = {"python", "sql", "java", "javascript", "typescript", "react", "angular", "node", "express", "mongodb",
          "postgres", "kafka", "spring", "aws", "azure", "gcp", "kubernetes", "docker", "terraform", "jenkins",
          "spark", "hive", "hadoop", "excel", "tableau", "power bi", "pandas", "crm", "salesforce", "uipath", "etl",
          "linux", "git", "prometheus"}
FIRST_PERSON = re.compile(r"\b(i|we) (have|had|used|use|built|led|wrote|explain|moved|completed|trained|automated|"
                          r"handled|managed|worked|joined|designed|delivered|shipped|cut|saved|volunteer|finished)\b|"
                          r"\bi am (a|an|currently|working)\b|\bmy (team|manager|role|project|current|last|notice|"
                          r"ctc|expected|salary|answer|final)\b")
SHORT_ANS = {"yes", "yeah", "yep", "no", "nope", "sure", "none", "nil", "zero", "never", "immediately",
             "definitely", "absolutely", "fresher", "correct"}
CLOSED_CATEGORIES = {"availability", "experience", "skills", "salary"}
TO_DAY26 = {"ANSWER": "direct_answer", "VAGUE": "vague", "CONFUSION": "clarification_request",
            "REPEAT_REQUEST": "clarification_request", "REFUSAL": "refusal", "OFF_TOPIC": "off_topic",
            "RESCHEDULE": "missing", "HUMAN_REQUEST": "missing"}
FROM_DAY25 = {"direct_answer": "ANSWER", "vague": "VAGUE", "clarification_request": "CONFUSION",
              "refusal": "REFUSAL", "off_topic": "OFF_TOPIC"}


class IntentRefiner:
    """v3 = Day 30 v2 normalisation (contractions, idioms, fillers, ASR repair) + four refinements found in
    the error analysis: (1) clause splitting - an answer anywhere in the turn wins, the other clauses become
    secondary intents; (2) negation scope - 'not busy', 'no need to repeat' are not requests; (3) context
    gates - domain words (later, tomorrow, explain, machine, HR, policy, culture, match) only trigger a request
    in request / question form; (4) question awareness - a short 'yes' / 'none' answers a closed question."""

    def __init__(self, d30):
        self.d30 = d30
        self.req = {k: [re.compile(p) for p in v] for k, v in V3_REQUESTS.items()}
        self.vague = [re.compile(p) for p in V3_VAGUE]
        self.small = [re.compile(p) for p in SMALL_TALK]
        # Day 30 built its repair vocabulary from the raw regex text, so "\bpardon\b" became "bpardon" and a
        # correctly heard "pardon" / "driving" / "recruiter" was 'repaired' into a word no pattern matches.
        # v3 strips the regex escapes first and drops the corrupted entries.
        clean = lambda p: re.findall(r"[a-z]{6,}", re.sub(r"\\[a-zA-Z]", " ", p))
        words = {w for pats in list(V3_REQUESTS.values()) + [V3_VAGUE] for p in pats for w in clean(p)}
        v2 = {w for pats in d30.V2_PATTERNS.values() for p in pats for w in clean(p)}
        self.vocab_defects = sorted(w for w in d30.V2_VOCAB if w.startswith("b") and w[1:] in v2 | words)
        self.vocab = sorted((set(d30.V2_VOCAB) - set(self.vocab_defects)) | v2 | words | {s for s in SKILLS if len(s) >= 6})

    def normalize(self, text):
        d30 = self.d30
        low = text.lower().strip()
        for k, v in d30.CONTRACTIONS.items():
            low = low.replace(k, v)
        for idiom in d30.IDIOMS:
            low = re.sub(idiom, " ", low)
        low = d30.FILLERS.sub(" ", low)
        toks = []
        for tok in re.findall(r"[a-z']+|\d+", low):
            if len(tok) >= 6 and tok not in self.vocab:
                close = difflib.get_close_matches(tok, self.vocab, n=1, cutoff=0.85)
                tok = close[0] if close else tok
            toks.append(tok)
        return " ".join(toks)

    @staticmethod
    def _clauses(text):
        out, start = [], 0
        for m in SPLIT_RE.finditer(text):
            seg = text[start:m.start()]
            if seg.strip(" ,"):
                out.append((seg, m.group(0) == "?"))
            start = m.end()
        if text[start:].strip(" ,"):
            out.append((text[start:], False))
        return out or [(text, False)]

    @staticmethod
    def _negated(norm, start):
        before = norm[:start].split()[-3:]
        return any(w in ("not", "no", "never", "dont") for w in before)

    def _clause(self, raw, is_q, category):
        norm = self.normalize(raw)
        words = norm.split()
        scores, flags = {}, set()
        for intent, pats in self.req.items():
            hits = 0
            for p in pats:
                m = p.search(norm)
                if m and not (intent in NEGATABLE and self._negated(norm, m.start())):
                    hits += 1
            if hits:
                scores[intent] = 2.0 + 0.5 * (hits - 1)
        question = is_q or any(QUESTION_START.search(LEAD_WORDS.sub("", self.normalize(part)))
                               for part in raw.split(","))
        off = sum(1 for p in self.small if p.search(norm)) + (1 if question and QUESTION_TOPIC.search(norm) else 0)
        if off:
            scores["OFF_TOPIC"] = 1.75 + 0.25 * (off - 1)
        vg = sum(1 for p in self.vague if p.search(norm))
        if vg:
            scores["VAGUE"] = 1.5 + 0.5 * (vg - 1)
            flags.add("hedged")
        if PREFERENCE.search(norm):
            flags.add("preference")
        e = 0.0
        if self.d30.UNIT_RE.search(norm) or YEAR_RE.search(norm):
            e += 2.5
        if FIRST_PERSON.search(norm) or self.d30.EXPERIENCE_RE.search(norm):
            e += 1.5
        if DEGREE_RE.search(norm):
            e += 2.0
        sk = sum(1 for s in SKILLS if re.search(r"\b" + s + r"\b", norm))
        e += 2.5 if sk >= 2 else 1.5 if sk == 1 else 0.0
        if len(words) >= 10:
            e += 1.0
        requests = [k for k in scores if k not in ("VAGUE", "OFF_TOPIC")]
        if 0 < len(words) <= 4 and set(words) & SHORT_ANS and not requests and not vg:
            e += 2.5 if category in CLOSED_CATEGORIES else 2.0
        if e >= 2.5 or (not scores and len(words) >= 3):
            scores["ANSWER"] = max(e, 1.5)
        elif not scores:
            scores["VAGUE"] = 1.5
        return scores, flags, e

    def classify(self, text, category=None):
        """-> {intent, confidence, secondary, flags}. category = Day 25 question category, if known."""
        if not self.normalize(text):
            return {"intent": "VAGUE", "confidence": 1.0, "secondary": [], "flags": ["empty"]}
        parts = [self._clause(c, q, category) for c, q in self._clauses(text)]
        flags = set().union(*(f for _, f, _ in parts))
        rank = lambda kv: (-kv[1], PRIORITY.index(kv[0]))
        tops = [sorted(s.items(), key=rank)[0] for s, _, _ in parts]
        strong = [s for (s, _, e), top in zip(parts, tops) if e >= 2.5 and top[0] == "ANSWER"]
        if strong:
            best = ("ANSWER", max(s["ANSWER"] for s in strong))
        else:
            best = sorted(tops, key=rank)[0]
        others = [v for s, _, _ in parts for k, v in s.items() if k != best[0]]
        second = max(others) if others else 0.0
        conf = round(best[1] / (best[1] + second + 1.0), 3)
        secondary = sorted({k for k, _ in tops if k not in (best[0], "VAGUE")})
        fl = sorted(f for f in flags if f != "hedged" or best[0] == "ANSWER")
        if conf < 0.45:
            fl.append("confirm")
        return {"intent": best[0], "confidence": conf, "secondary": secondary, "flags": fl}


# Challenge set written for Day 54: realistic answers that contain v2 trigger words, multi-clause turns,
# negations, candidate questions and short closed answers. (text, label, question category or None)
CHALLENGE = [
    ("I built machine learning models in Python for three years", "ANSWER", "skills"),
    ("I worked in HR analytics at Infosys for two years", "ANSWER", "experience"),
    ("I wrote the data retention policy for our analytics team", "ANSWER", "general"),
    ("Later I moved to a data engineering role at Wipro", "ANSWER", "experience"),
    ("I explain the dashboards to the sales leadership every week", "ANSWER", "general"),
    ("I did the same migration again at my next company", "ANSWER", "experience"),
    ("I can speak with clients in English, Hindi and Tamil", "ANSWER", "skills"),
    ("My team culture was very collaborative, we did code reviews daily", "ANSWER", "general"),
    ("I'd rather not relocate, but I am fine with hybrid work", "ANSWER", "availability"),
    ("I prefer not to travel more than twice a month", "ANSWER", "availability"),
    ("I am not busy on weekends, so weekend shifts are fine", "ANSWER", "availability"),
    ("Tomorrow is my last working day, so I can join next week", "ANSWER", "availability"),
    ("Since 2019 I have been working at Accenture", "ANSWER", "experience"),
    ("I have done B.Tech in computer science", "ANSWER", "general"),
    ("Honestly, I have five years of SQL experience", "ANSWER", "experience"),
    ("I handled the benefits data for twelve thousand employees", "ANSWER", "experience"),
    ("Sorry, I missed that earlier, but my notice period is thirty days", "ANSWER", "availability"),
    ("Can I answer in short? I have four years in Java", "ANSWER", "experience"),
    ("I trained the support bot on our FAQ data last year", "ANSWER", "experience"),
    ("I automated a robot process for invoice matching using UiPath", "ANSWER", "skills"),
    ("I am a fresher, I completed my MBA this year", "ANSWER", "experience"),
    ("Weather data was my final year project using Spark", "ANSWER", "general"),
    ("We built a match making engine for the marketplace", "ANSWER", "general"),
    ("I can join after a month, no problem", "ANSWER", "availability"),
    ("No, I have never worked night shifts but I am open to it", "ANSWER", "availability"),
    ("I don't remember the exact date, but I joined TCS in 2018", "ANSWER", "experience"),
    ("I think around eight lakhs is fair given my experience", "ANSWER", "salary"),
    ("I would say roughly forty percent faster after the rewrite", "ANSWER", "general"),
    ("My manager would describe me as calm under pressure", "ANSWER", "general"),
    ("Please note I have two years in React and one in Angular", "ANSWER", "skills"),
    ("I used to repeat the load tests every release", "ANSWER", "general"),
    ("We moved our head office reporting to Power BI in 2021", "ANSWER", "general"),
    ("I managed traffic data pipelines for the city transport project", "ANSWER", "experience"),
    ("I left because the policy team was dissolved", "ANSWER", "general"),
    ("I prefer not to say exact numbers, but my current CTC is around twelve lakhs", "ANSWER", "salary"),
    ("Yes, immediately.", "ANSWER", "availability"),
    ("None.", "ANSWER", "experience"),
    ("Yes, definitely.", "ANSWER", "availability"),
    ("No.", "ANSWER", "availability"),
    ("Zero, I am a fresher.", "ANSWER", "experience"),
    ("Sure, I can.", "ANSWER", "availability"),
    ("Never.", "ANSWER", "skills"),
    ("It was something like a big project", "VAGUE", "general"),
    ("Communication, I think.", "VAGUE", "skills"),
    ("Hard to put a number on it", "VAGUE", "experience"),
    ("I have done a bit of everything really", "VAGUE", "skills"),
    ("Somewhere in that range, I guess", "VAGUE", "salary"),
    ("Depends on many things", "VAGUE", "salary"),
    ("I'm not really sure, it was a while ago", "VAGUE", "experience"),
    ("Pretty much whatever the company decides", "VAGUE", "salary"),
    ("Kind of, here and there", "VAGUE", "skills"),
    ("Not really.", "VAGUE", "skills"),
    ("Could you explain what you mean by stakeholder management?", "CONFUSION", None),
    ("Sorry, which project are you asking about?", "CONFUSION", None),
    ("Do you mean total experience or only in Python?", "CONFUSION", None),
    ("I am not sure what you are asking", "CONFUSION", None),
    ("Explain the question please", "CONFUSION", None),
    ("What do you mean by notice period buyout?", "CONFUSION", None),
    ("Sorry, you broke up, can you say that again?", "REPEAT_REQUEST", None),
    ("Could you repeat the last part?", "REPEAT_REQUEST", None),
    ("Hello? I can't hear you clearly", "REPEAT_REQUEST", None),
    ("Again please, the network is bad", "REPEAT_REQUEST", None),
    ("I would prefer not to discuss my current salary", "REFUSAL", "salary"),
    ("That's confidential, I can't share it", "REFUSAL", "salary"),
    ("I'd rather not answer that one", "REFUSAL", None),
    ("Let's skip that, it is personal", "REFUSAL", None),
    ("I don't want to talk about why I left", "REFUSAL", None),
    ("Can you call me later, I am driving", "RESCHEDULE", None),
    ("I'm in the middle of a meeting, ring me tomorrow", "RESCHEDULE", None),
    ("This is not a good time, can we talk in the evening?", "RESCHEDULE", None),
    ("Call me back after six please", "RESCHEDULE", None),
    ("I'm busy at the moment, can we do this later?", "RESCHEDULE", None),
    ("Am I speaking to a machine?", "HUMAN_REQUEST", None),
    ("I want to speak with the HR person directly", "HUMAN_REQUEST", None),
    ("Is there a recruiter I can talk to?", "HUMAN_REQUEST", None),
    ("Can you connect me to a human?", "HUMAN_REQUEST", None),
    ("I'd like to talk to someone from your team", "HUMAN_REQUEST", None),
    ("What is the salary range for this role?", "OFF_TOPIC", None),
    ("Before that, can you tell me about the leave policy?", "OFF_TOPIC", None),
    ("Is this role remote or office based?", "OFF_TOPIC", None),
    ("How big is the data team there?", "OFF_TOPIC", None),
    ("Do you sponsor certifications?", "OFF_TOPIC", None),
    ("By the way, is the office near the metro?", "OFF_TOPIC", None),
    ("What does the company culture look like?", "OFF_TOPIC", None),
]


def _intent_eval(fn, data):
    pairs = [(y, fn(x, c)) for x, y, c in data]
    m = {a: {b: 0 for b in INTENTS} for a in INTENTS}
    for y, p in pairs:
        m[y][p] += 1
    prf = {}
    for k in INTENTS:
        tp = m[k][k]
        fp = sum(m[a][k] for a in INTENTS) - tp
        fn_ = sum(m[k].values()) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn_) if tp + fn_ else 0.0
        prf[k] = {"precision": round(p, 3), "recall": round(r, 3),
                  "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "support": tp + fn_}
    present = [k for k in INTENTS if prf[k]["support"]]
    return {"n": len(pairs), "accuracy": round(sum(y == p for y, p in pairs) / len(pairs), 4),
            "macro_f1": round(sum(prf[k]["f1"] for k in present) / len(present), 4), "per_intent": prf,
            "confusion": m}


def intent_study(src, refiner):
    d30 = src.d30
    rng = random.Random(SEEDS["intent"])
    v2 = lambda x, c=None: d30.classify_v2(x)[0]
    v3 = lambda x, c=None: refiner.classify(x, c)["intent"]
    mixed = [(x, y, None) for x, y in d30.build_intent_dataset(None, 200, rng)]
    para = [(x, y, None) for x, y in d30.build_intent_dataset(d30.POOL_TEST, 100, rng)]
    dev = [c for i, c in enumerate(CHALLENGE) if i % 2 == 0]
    hold = [c for i, c in enumerate(CHALLENGE) if i % 2 == 1]

    def noisy(rows, k=2):
        out = list(rows)
        for x, y, c in rows:
            out += [(d30.make_utterance(x, rng), y, c) for _ in range(k)]
        return out

    real = []
    for cid, answers in src.d51.SCREENING_CALLS.items():
        for a in answers:
            real.append((a["cleaned_text"], FROM_DAY25[a["intent"]], a["category"]))
    sets = {"day30_mixed": mixed, "day30_paraphrase": para, "challenge_dev": noisy(dev),
            "challenge_holdout": noisy(hold), "day51_real_answers": real}
    res = {k: {"v2": _intent_eval(v2, d), "v3": _intent_eval(v3, d)} for k, d in sets.items()}
    errors = []
    for x, y, c in CHALLENGE + real:
        p2, p3 = v2(x), refiner.classify(x, c)
        if p2 != y or p3["intent"] != y:
            errors.append({"text": x, "label": y, "category": c, "v2": p2, "v3": p3["intent"],
                           "v3_flags": p3["flags"], "fixed": p2 != y and p3["intent"] == y,
                           "broken": p2 == y and p3["intent"] != y})
    return res, errors, sets


def screening_impact(src, refiner):
    """Day 51's real screening answers re-scored by the Day 26 engine with v2 and v3 intents (entities and
    completeness kept): how far does an intent error move the screening score and the hiring fit?"""
    d51, d30 = src.d51, src.d30
    d26 = src.s52.d51_src.d26
    dossiers = {c["id"]: c for c in d51.build_dossiers(src.s52.d51_src)}
    out = []
    for cid, answers in d51.SCREENING_CALLS.items():
        cand = dossiers[cid]
        row = {"candidate": cid}
        for name, fn in (("labelled", None), ("v2", lambda a: d30.classify_v2(a["cleaned_text"])[0]),
                         ("v3", lambda a: refiner.classify(a["cleaned_text"], a["category"])["intent"])):
            ans, changed = [], 0
            for a in answers:
                a2 = dict(a)
                if fn is not None:
                    pred = TO_DAY26[fn(a)]
                    if pred != a["intent"]:
                        changed += 1
                        a2["intent"] = pred
                ans.append(a2)
            bds = [d26.score_question(a, d51.SCREENING_QUESTIONS[a["question_id"]][1]) for a in ans]
            adj = d26.detect_cross_question_inconsistencies(ans, {b.question_id: b for b in bds}, d51.EXPERIENCE_SCOPE)
            fs = d26.aggregate_final_score(cid, cand["requisition"], f"SCR-{cid}", bds, adj)
            row[name] = {"score": fs.overall_score, "nrs": d51.normalize("screening", fs.overall_score),
                         "intent_changes": changed, "recommendation": fs.recommendation}
        u = src.s52.unified[cid]
        w = next(r["weight_applied"] for r in u["rounds"] if r["round"] == "screening")
        for name in ("v2", "v3"):
            row[name]["fit_shift"] = round(w * (row[name]["nrs"] - row["labelled"]["nrs"]), 2)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 9) Calibration, stability, fairness
# ---------------------------------------------------------------------------
def _correct(r, cat):
    if cat == "SELECTED":
        return r["true"] >= ACCEPT_LINE and not r["mal"]
    if cat == "REJECTED":
        return r["true"] < ACCEPT_LINE
    return None


def calibration_error(rows, dec, bins=10):
    """Expected calibration error of the automated outcomes: |accuracy - mean confidence| weighted by bin."""
    pts = [(c / 100.0, _correct(r, k)) for r, (k, _, c) in zip(rows, dec) if k != "HOLD_REVIEW"]
    curve, ece = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        g = [(c, ok) for c, ok in pts if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if not g:
            continue
        mc, acc = sum(c for c, _ in g) / len(g), sum(ok for _, ok in g) / len(g)
        ece += len(g) / len(pts) * abs(acc - mc)
        curve.append({"from": round(lo, 1), "n": len(g), "mean_confidence": round(mc, 3), "accuracy": round(acc, 3)})
    return {"ece": round(ece, 4), "curve": curve, "n": len(pts)}


def stability(rows, rerows, dec_fn):
    a = [dec_fn(r)[0] for r in rows]
    b = [dec_fn(r)[0] for r in rerows]
    flips = sum(x != y for x, y in zip(a, b))
    hard = sum({x, y} == {"SELECTED", "REJECTED"} for x, y in zip(a, b))
    return {"n": len(rows), "any_change_pct": round(100 * flips / len(rows), 2), "select_reject_flips": hard,
            "select_reject_flip_pct": round(100 * hard / len(rows), 3)}


def fairness(rows, dec):
    good = [(r, d) for r, d in zip(rows, dec) if r["true"] >= 70 and not r["mal"]]
    rate = {}
    for b in BANDS:
        g = [d for r, d in good if r["band"] == b]
        rate[b] = round(sum(x[0] == "SELECTED" for x in g) / max(1, len(g)), 3)
    r9 = {b: round(sum(d[1] == "R9" for r, d in good if r["band"] == b) /
                   max(1, sum(1 for r, _ in good if r["band"] == b)), 3) for b in BANDS}
    return {"selection_rate_good_honest_by_band": rate,
            "adverse_impact_ratio": round(min(rate.values()) / max(rate.values()), 3),
            "r9_hold_rate_good_honest_by_band": r9}


def inflation_check(src, scorer, logic, rows, share=0.10, lift=15.0, seed=5404):
    """Consistency check for the opposite case: talk rounds inflated (+15 native on ATS and screening) for 10%
    of honest candidates. Detection by Day 51 G3 (raw gap) vs FRA-1.1 R5 (equated delta)."""
    rng = random.Random(seed)
    hon = [r for r in rows if not r["mal"]]
    out = {"day51_g3": {"inflated": 0, "clean": 0}, "fra11_r5": {"inflated": 0, "clean": 0}, "n_inflated": 0,
           "n_clean": 0}
    for r in hon:
        inflated = rng.random() < share
        sc = dict(r["scores"])
        if inflated:
            sc["ats"] = min(100.0, sc["ats"] + lift)
            sc["screening"] = min(100.0, sc["screening"] + lift)
        f = scorer.features(r["role"], r["band"], sc)
        key = "inflated" if inflated else "clean"
        out["n_" + key] += 1
        out["day51_g3"][key] += FastScorer.day51_conflict(f["nrs"])
        d = logic.cons.assess(f["nrs"], r["band"])["delta"]
        out["fra11_r5"][key] += logic.decide(f, "CLEAR")["conflict"]
    for k in ("day51_g3", "fra11_r5"):
        out[k] = {"detection_rate": round(out[k]["inflated"] / max(1, out["n_inflated"]), 3),
                  "false_alarm_rate": round(out[k]["clean"] / max(1, out["n_clean"]), 3)}
    return out


# ---------------------------------------------------------------------------
# 10) Speed: benchmarks and the optimizations behind them
# ---------------------------------------------------------------------------
def bench(fn, repeat=5):
    """Best of N wall-clock runs with the garbage collector paused (machine load is noisy)."""
    best = float("inf")
    was = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeat):
            t = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t)
    finally:
        if was:
            gc.enable()
    return best


def speed_report(src, scorer, logic, rows, opt_seconds, n=600):
    d51, d52 = src.d51, src.d52
    calc = d51.HiringFitCalculator()
    eng52 = d52.DecisionEngine(d51)
    sub = rows[:n]
    ints = [{"level": r["tag"], "risk": None, "confidence": "high", "report_id": "pop", "evidence": [], "flags": [],
             "benign": []} for r in sub]

    def day52_path():
        for r, i in zip(sub, ints):
            eng52.decide(calc.calculate(r["role"], r["band"], r["scores"]), i, None)

    def fast_path():
        for r in sub:
            logic.decide(scorer.features(r["role"], r["band"], r["scores"]), r["tag"])

    def fast_v10():
        for r in sub:
            scorer.decide_v10(scorer.features(r["role"], r["band"], r["scores"]), r["tag"])

    t52 = bench(day52_path, 3) / n
    t54 = bench(fast_path, 3) / n
    t10 = bench(fast_v10, 3) / n
    points = len(ThresholdOptimizer.LINES) * len(ThresholdOptimizer.R9) * len(ThresholdOptimizer.MARGINS) ** 2
    naive = t52 * len(rows) * points
    upstream = bench(lambda: src.d52.Sources(run_upstream=True), 1)
    return {
        "method": "best of 3 runs, garbage collector paused, same machine, same candidates",
        "per_candidate_ms": {"day52_full_object (Day 51 aggregate + Day 52 decide)": round(1000 * t52, 3),
                             "day54_fast_kernel_FRA-1.0_replica": round(1000 * t10, 4),
                             "day54_fast_kernel_FRA-1.1": round(1000 * t54, 4)},
        "speedup_fast_vs_day52": round(t52 / t54, 1),
        "population_4000_seconds": {"day52_path": round(t52 * len(rows), 2), "day54_fast": round(t54 * len(rows), 3)},
        "threshold_search": {"grid_points": points, "day54_sorted_prefix_seconds": opt_seconds,
                             "day52_rerun_engine_estimated_seconds": round(naive, 0),
                             "speedup": round(naive / max(opt_seconds, 1e-6), 0)},
        "upstream_load_seconds (Day 52 Sources: loads and re-runs Days 51/13/26)": round(upstream, 3),
        "optimizations": [
            "fast kernel: Day 51 aggregation + Day 52 rules on plain numbers; no explanation, id, hash or JSON per "
            "candidate (the decision object is built only for candidates someone opens or exports)",
            "weights / must-pass lists cached per (role, band); round anchors read once",
            "threshold search: one sort per (line, R9) setting, then two binary searches per grid point",
            "retest and fairness checks reuse the same feature rows (no second aggregation)",
            "equivalence guarded: the self-test compares the kernel with the real Day 51 / Day 52 engines"],
    }


# ---------------------------------------------------------------------------
# 11) Refined decision engine (full decision object, Day 52 schema)
# ---------------------------------------------------------------------------
class RefinedDecisionEngine:
    """FRA-1.1 decisions in the Day 52 decision-object format (so Day 53 reports render them unchanged).
    Reuses the Day 52 engine for risk factors, explanation, automation level and candidate message."""

    def __init__(self, src, logic):
        self.src, self.logic = src, logic
        d52 = src.d52
        self.base = d52.DecisionEngine(src.d51)
        d52.RULE_BY_ID.setdefault("R9", RULE_R9)          # in-memory extension of the Day 52 tables
        d52.REASON_CODES.setdefault("H-CONSIST", "work rounds well above talk rounds: reviewer checks the evidence")
        d52.HOLD_OWNER.setdefault("R9", ("integrity reviewer", 48))
        self.policy_sha = _sha(json.dumps({"p": logic.p, "r9": RULE_R9["when"], "cal": logic.cal.to_json()},
                                          sort_keys=True))

    def features_from_unified(self, u):
        rows = [r for r in u["rounds"] if r["status"] == "completed"]
        hf = u["hiring_fit"]
        return {"role": u["candidate"]["role"], "band": u["candidate"]["experience_band"], "fit": hf["score"],
                "nrs": {r["round"]: r["normalized"] for r in rows}, "wa": {r["round"]: r["weight_applied"] for r in rows},
                "mp": [r for r in u["weights"]["must_pass"] if any(x["round"] == r and x["normalized"] < 50 for x in rows)],
                "mp_pending": [r for r in u["weights"]["must_pass"]
                               if any(x["round"] == r and x["status"] == "pending" for x in u["rounds"])],
                "provisional": hf["provisional"], "coverage": hf["coverage"],
                "pending_weight": round(1 - hf["coverage"], 4) if hf["coverage"] < 1 else 0.0}, \
            {r["round"]: r["sd"] for r in rows}

    def decide(self, u, integrity=None, behaviour=None):
        d52 = self.src.d52
        f, stated = self.features_from_unified(u)
        lv = integrity["level"] if integrity else None
        o = self.logic.decide(f, lv, stated, integrity_missing=integrity is None)
        factors, _, overall = self.base.risk.assess(u, integrity, behaviour)
        for fac in factors:
            if fac["factor"] == "evidence_conflict":
                c = o["consistency"]
                fac.update(level="conflict" if o["conflict"] else "consistent",
                           penalty=d52.CONFLICT_PENALTY if o["conflict"] else 0.0,
                           evidence=[f"equated delta work - talk = {c['delta']} se (R5 at <= {self.logic.p['r5_delta']},"
                                     f" R9 at >= {self.logic.p['r9_delta']}); Q = {c['q']} on {c.get('df')} df"],
                           note="FRA-1.1: rounds compared on one equated scale")
        res = {"category": o["category"], "decisive": o["rule"], "fired": list(o["fired"]), "codes": list(o["codes"]),
               "d": o["d"], "sd": o["sd"], "penalty": o["penalty"], "mp_fail": f["mp"], "mp_pending": f["mp_pending"],
               "path": o["rule"], "extra": None, "behaviour_penalty": 0.0}
        conf = {"score": o["confidence"], "band": next(b for t, b in d52.CONF_BANDS if o["confidence"] >= t),
                "components": {"p_correct": round(o["confidence"] / 100, 3), "decision_sd": round(o["sd"], 2),
                               "formula": "100 x P(automated outcome correct | calibrated sd) x integrity-data factor",
                               "p_hidden_malpractice": self.logic.p_hidden}}
        keep = dict(d52.THRESHOLDS)
        try:
            d52.THRESHOLDS.update(o["lines"])
            obj = self.base._output(u, integrity, behaviour, factors, overall, res, conf, [])
        finally:
            d52.THRESHOLDS.clear()
            d52.THRESHOLDS.update(keep)
        obj["model_version"] = MODEL_VERSION
        obj["decision"]["decided_by"] = f"Decision AI {MODEL_VERSION} (recommendation)"
        obj["decision_id"] = "DEC-" + _sha("|".join([u["score_id"], MODEL_VERSION, o["category"], str(o["d"]),
                                                     self.policy_sha]), 10).upper()
        obj["audit"]["policy_sha"] = self.policy_sha
        obj["audit"]["engine_version"] = f"day54 {VERSION}"
        if o["rule"] == "R9":
            obj["next_actions"] = ["Integrity reviewer replays the machine-test and technical evidence (work rounds "
                                   "well above the talk rounds)", "Candidate may explain; nothing is held against "
                                   "them if the evidence is clean", "SLA 48 h"]
        obj["refinement"] = {"decision_lines": o["lines"], "decision_sd_calibrated": round(o["sd"], 2),
                             "consistency": o["consistency"], "rules_changed_from": BASE_MODEL,
                             "policy": self.logic.p}
        return obj


def demo_compare(src, eng):
    rows = []
    for cid, u in src.s52.unified.items():
        machine = [i for r in u["rounds"] if r["status"] == "completed" for i in r.get("integrity", [])]
        integ = src.d52.RiskAssessor.integrity_input(src.s52.integrity.get(cid), machine)
        beh = src.d52.RiskAssessor.behaviour_input(src.s52.behaviour.get(cid))
        o10 = src.d52.DecisionEngine(src.d51).decide(u, integ, beh)
        o11 = eng.decide(u, integ, beh)
        rows.append((o10, o11))
    return rows


def render_change(o10, o11):
    c, r = o11["candidate"], o11["refinement"]
    lines = [f"{c['candidate_id']} {c['title']} ({c['role']}, {c['experience_band']})",
             f"  FRA-1.0: {o10['decision']['label']:<14} rule {o10['decision']['decisive_rule']:<3} conf "
             f"{o10['confidence']['score']:>5}  bars 70 / 60  d = {o10['scores']['decision_score']}",
             f"  FRA-1.1: {o11['decision']['label']:<14} rule {o11['decision']['decisive_rule']:<3} conf "
             f"{o11['confidence']['score']:>5}  bars {r['decision_lines']['select_at']} / "
             f"{r['decision_lines']['reject_below']}  d = {o11['scores']['decision_score']} (sd {r['decision_sd_calibrated']})",
             f"  consistency: delta work-talk {r['consistency']['delta']} se, Q {r['consistency']['q']}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 12) Self-test and build
# ---------------------------------------------------------------------------
def selftest(src=None, ctx=None):
    rows_out = []

    def t(name, ok, detail=""):
        rows_out.append({"test": name, "passed": bool(ok), "detail": str(detail)})

    src = src or Sources()
    scorer = FastScorer(src.d51, src.d52)
    ctx = ctx or {}
    pop = ctx.get("check_rows") or build_population(src, scorer, 300, 52)
    calc = src.d51.HiringFitCalculator()
    eng = src.d52.DecisionEngine(src.d51)
    mism_fit = mism_dec = 0
    for r in pop[:300]:
        u = calc.calculate(r["role"], r["band"], r["scores"])
        mism_fit += u["hiring_fit"]["score"] != r["fit"]
        integ = {"level": r["tag"], "risk": None, "confidence": "high", "report_id": "t", "evidence": [], "flags": [],
                 "benign": []}
        o = eng.decide(u, integ, None)
        c, k, conf = scorer.decide_v10(r, r["tag"])
        mism_dec += (o["decision"]["category"], o["decision"]["decisive_rule"]) != (c, k) or abs(o["confidence"]["score"] - conf) > 0.15
    t("fast kernel = Day 51 aggregate (hiring fit) on 300 candidates", mism_fit == 0, mism_fit)
    t("FRA-1.0 replica = Day 52 engine (category, rule, confidence) on 300 candidates", mism_dec == 0, mism_dec)
    cal = ctx.get("calib") or RoundCalibration(build_population(src, scorer, 1500, 7), list(TALK + WORK))
    t("factor model: every round has positive loading and noise", all(v["loading"] > 0 and v["noise"] > 0
                                                                      for v in cal.table.values()))
    logic = RefinedLogic(src.d52, cal)
    base = {"ats": 75, "screening": 80, "hr": 74, "technical": 0.4, "machine_test": 82}
    f = scorer.features("java_backend", "mid", base)
    t("strong clean candidate -> Selected", logic.decide(f, "CLEAR")["category"] == "SELECTED", logic.decide(f, "CLEAR"))
    t("integrity HIGH -> Hold R1, never Rejected", logic.decide(f, "HIGH")["rule"] == "R1")
    t("integrity MEDIUM caps Selected (R4)", logic.decide(f, "MEDIUM")["rule"] == "R4")
    weak = scorer.features("java_backend", "mid", dict(base, technical=-1.8))
    t("must-pass round far below bar -> Rejected R3", logic.decide(weak, "CLEAR")["rule"] == "R3",
      logic.decide(weak, "CLEAR")["rule"])
    lifted = scorer.features("java_backend", "mid", {"ats": 50, "screening": 62, "hr": 58, "technical": 1.2,
                                                     "machine_test": 97})
    o = logic.decide(lifted, "CLEAR")
    t("work rounds far above talk rounds, no integrity flag -> R9 Hold (not Rejected)",
      o["rule"] == "R9" and o["category"] == "HOLD_REVIEW", (o["rule"], o["delta"]))
    t("R9 never fires when integrity already MEDIUM/HIGH (R4/R1 decide)",
      logic.decide(lifted, "MEDIUM")["rule"] == "R4" and logic.decide(lifted, "HIGH")["rule"] == "R1")
    infl = scorer.features("java_backend", "mid", {"ats": 98, "screening": 97, "hr": 60, "technical": -0.6,
                                                   "machine_test": 58})
    t("claims far above evidence -> conflict (R5 cap / penalty)", logic.decide(infl, "CLEAR")["conflict"],
      logic.decide(infl, "CLEAR")["delta"])
    prev, mono = -1, True
    order = {"REJECTED": 0, "HOLD_REVIEW": 1, "SELECTED": 2}
    for k in range(-30, 31):                 # move every round along the common ability direction
        sc = {r: src.d51.denormalize(r, min(100.0, max(0.0, cal.table[r, "mid"]["mean"] + k / 10 *
                                                         cal.table[r, "mid"]["loading"]))) for r in TALK + WORK}
        c = logic.decide(scorer.features("mern_fullstack", "mid", sc), "CLEAR")["category"]
        mono &= order[c] >= prev
        prev = order[c]
    t("monotonic: higher ability on every round never gives a worse outcome", mono)
    top = scorer.features("mern_fullstack", "mid", {r: src.d51.denormalize(r, 92) for r in src.d51.ROUND_IDS})
    t("all rounds at NRS 92 -> Selected (claims check needs weak work rounds)",
      logic.decide(top, "CLEAR")["category"] == "SELECTED", logic.decide(top, "CLEAR")["rule"])
    t("pending-round sd matches Day 51", PENDING_SD == src.d51.PENDING_SD)
    t("decision lines ordered and centred on 65", all(
        logic.decide(scorer.features(r, b, base), "CLEAR")["lines"]["reject_below"] < 65 <
        logic.decide(scorer.features(r, b, base), "CLEAR")["lines"]["select_at"]
        for r in ("java_backend", "data_analyst") for b in BANDS))
    ref = IntentRefiner(src.d30)
    cases = [("Later I moved to a data engineering role", "availability", "ANSWER"),
             ("I built machine learning models in Python", "skills", "ANSWER"),
             ("I'd rather not relocate.", "availability", "ANSWER"),
             ("Yes, immediately.", "availability", "ANSWER"),
             ("I am not busy, go ahead", None, "ANSWER"),
             ("can you call me later, I am driving", None, "RESCHEDULE"),
             ("what is the salary range for this role?", None, "OFF_TOPIC"),
             ("I'd rather not answer that", None, "REFUSAL"),
             ("maybe, I am not sure", None, "VAGUE")]
    bad = [(x, ref.classify(x, c)["intent"]) for x, c, y in cases if ref.classify(x, c)["intent"] != y]
    t("intent v3 fixes the v2 traps and keeps the requests", not bad, bad)
    t("intent v3 marks a hedged answer as ANSWER + hedged",
      ref.classify("I think around eight lakhs is fair", "salary")["flags"] == ["hedged"],
      ref.classify("I think around eight lakhs is fair", "salary"))
    t("intent taxonomy identical to Day 30", INTENTS == list(src.d30.INTENTS))
    if src.s52.unified:
        eng11 = RefinedDecisionEngine(src, logic)
        u = next(iter(src.s52.unified.values()))
        o1, o2 = eng11.decide(u), eng11.decide(u)
        t("FRA-1.1 object passes the Day 52 decision schema", not src.d51.check_schema(o1, src.d52.DECISION_SCHEMA),
          src.d51.check_schema(o1, src.d52.DECISION_SCHEMA))
        t("deterministic decision id", o1["decision_id"] == o2["decision_id"])
        t("Day 52 thresholds restored after building an object", src.d52.THRESHOLDS == {"select_at": 70.0,
                                                                                        "reject_below": 60.0})
        t("every FRA-1.1 outcome still needs a human confirmation", o1["decision"]["automation"]["requires_human_confirmation"])
    opt = ThresholdOptimizer(logic)
    sub = pop[:300]
    ok = True
    for line, r9, ms, mr in ((65.0, 1.5, 1.0625, 1.6875), (65.0, None, 1.25, 0.5), (65.0, 1.0, 0.125, 2.25)):
        fast = opt._count(opt._prepare(sub, line, r9), len(sub), ms, mr)
        lg = RefinedLogic(src.d52, cal, dict(logic.p, accept_line=line, r9_delta=99.0 if r9 is None else r9,
                                             select_margin_sd=ms, reject_margin_sd=mr))
        s = ErrorAnalyzer(sub, [(o["category"], o["rule"], 0) for o in (lg.decide(r, r["tag"]) for r in sub)]).summary()
        ok &= fast["incorrect"] == s["incorrect_decisions"] and abs(fast["hold_rate"] - s["hold_rate"]) < 1e-9
    t("sorted-prefix optimizer = brute-force engine on 3 policies", ok)
    return rows_out


def build(path):
    t_start = time.perf_counter()
    src = Sources()
    scorer = FastScorer(src.d51, src.d52)
    train = build_population(src, scorer, POP_N, SEEDS["train"])
    test = build_population(src, scorer, POP_N, SEEDS["test"])
    retest = retest_population(src, scorer, test, SEEDS["retest"])
    cal = RoundCalibration(train, list(TALK + WORK))
    logic = RefinedLogic(src.d52, cal)

    # -- before: FRA-1.0 on both populations, error analysis on test --------------------------------
    dec10_tr = [scorer.decide_v10(r, r["tag"]) for r in train]
    dec10_te = [scorer.decide_v10(r, r["tag"]) for r in test]
    ea10 = ErrorAnalyzer(test, dec10_te)
    base_tr = ErrorAnalyzer(train, dec10_tr).summary()

    # -- threshold search on train ----------------------------------------------------------------
    opt = ThresholdOptimizer(logic)
    width10 = fra10_band_width(src, logic, train)
    found = opt.search(train, base_tr["hold_rate"], round(STABILITY_SHARE * width10, 3))
    chosen = {k: POLICY_V11[k] for k in ("accept_line", "select_margin_sd", "reject_margin_sd", "r9_delta")}
    on_opt = chosen in found["ties"]
    chosen_train = next(m for p, m in found["grid"] if p == chosen)
    front11 = opt.pareto([(m["hold_rate"], m["incorrect"], p) for p, m in found["grid"]])
    front10 = opt.pareto(fra10_family(scorer, train))

    # -- after: FRA-1.1 on test -------------------------------------------------------------------
    logic.calibrate_hidden(train)

    def d11(r):
        o = logic.decide(r, r["tag"])
        return o["category"], o["rule"], o["confidence"]

    dec11_te = [d11(r) for r in test]
    ea11 = ErrorAnalyzer(test, dec11_te)
    s10, s11 = ea10.summary(), ea11.summary()

    # -- consistency across rounds --------------------------------------------------------------------
    cons = logic.cons
    hon = [r for r in test if not r["mal"]]
    dl_h = [cons.assess(r["nrs"], r["band"])["delta"] for r in hon]
    dl_m = [cons.assess(r["nrs"], r["band"])["delta"] for r in test if r["mal"]]
    raw_gap = [statistics.mean(r["nrs"][x] for x in TALK[:2]) - statistics.mean(r["nrs"][x] for x in ("hr",) + WORK)
               for r in hon]
    offsets = {}
    truthcheck = RoundCalibration.check_against_truth(test, list(TALK + WORK))
    for b in BANDS:
        offsets[b] = {k: truthcheck[f"{k}|{b}"]["nrs_at_average_ability"] for k in TALK + WORK}
    infl = inflation_check(src, scorer, logic, test)
    cover = {}
    for name, sdf in (("day51_calculator_sd", lambda r: r["sd_int"]), ("fra11_calibrated_sd", lambda r: logic.sd_cal(r))):
        cover[name] = round(sum(abs(r["fit"] - r["true"]) <= src.d51.Z90 * sdf(r) for r in hon) / len(hon), 3)

    # -- intent -------------------------------------------------------------------------------------
    ref = IntentRefiner(src.d30)
    intent_res, intent_errors, _ = intent_study(src, ref)
    impact = screening_impact(src, ref)

    # -- calibration, stability, fairness, speed -------------------------------------------------------
    cal10, cal11 = calibration_error(test, dec10_te), calibration_error(test, dec11_te)
    st10 = stability(test, retest, lambda r: scorer.decide_v10(r, r["tag"]))
    st11 = stability(test, retest, d11)
    retest_tr = retest_population(src, scorer, train, SEEDS["retest_train"])
    st10_tr = stability(train, retest_tr, lambda r: scorer.decide_v10(r, r["tag"]))
    st11_tr = stability(train, retest_tr, d11)
    pooled = {k: {"select_reject_flips": a["select_reject_flips"] + b["select_reject_flips"], "n": a["n"] + b["n"],
                  "any_change_pct": round((a["any_change_pct"] + b["any_change_pct"]) / 2, 2)}
              for k, (a, b) in (("fra10", (st10, st10_tr)), ("fra11", (st11, st11_tr)))}
    fair10, fair11 = fairness(test, dec10_te), fairness(test, dec11_te)
    speed = speed_report(src, scorer, logic, test, found["seconds"])

    # -- demo candidates ------------------------------------------------------------------------------
    eng11 = RefinedDecisionEngine(src, logic)
    demo = demo_compare(src, eng11)
    tests = selftest(src, {"check_rows": build_population(src, scorer, 300, 52), "calib": cal})

    def pct(x):
        return round(100 * x, 2)

    headline = {
        "population": f"held-out test population, n = {POP_N}, seed {SEEDS['test']} (simulated)",
        "rows": [
            {"metric": "incorrect automated decisions", "fra10": s10["incorrect_decisions"], "fra11": s11["incorrect_decisions"]},
            {"metric": "automated accuracy %", "fra10": pct(s10["automated_accuracy"]), "fra11": pct(s11["automated_accuracy"])},
            {"metric": "hold rate (reviewer workload) %", "fra10": pct(s10["hold_rate"]), "fra11": pct(s11["hold_rate"])},
            {"metric": "malpractice candidates selected %", "fra10": s10["malpractice_selected_pct"],
             "fra11": s11["malpractice_selected_pct"]},
            {"metric": "good honest candidates rejected %", "fra10": s10["good_honest_rejected_pct"],
             "fra11": s11["good_honest_rejected_pct"]},
            {"metric": "avoidable holds", "fra10": s10["by_type"]["HOLD_AVOIDABLE"], "fra11": s11["by_type"]["HOLD_AVOIDABLE"]},
            {"metric": "confidence calibration error (ECE) %", "fra10": pct(cal10["ece"]), "fra11": pct(cal11["ece"])},
            {"metric": "90% interval coverage of the hidden fit %", "fra10": pct(cover["day51_calculator_sd"]),
             "fra11": pct(cover["fra11_calibrated_sd"])},
            {"metric": "retest: Selected <-> Rejected flips (per 8000)", "fra10": pooled["fra10"]["select_reject_flips"],
             "fra11": pooled["fra11"]["select_reject_flips"]},
            {"metric": "intent accuracy, Day 51 real answers %", "fra10": pct(intent_res["day51_real_answers"]["v2"]["accuracy"]),
             "fra11": pct(intent_res["day51_real_answers"]["v3"]["accuracy"])},
            {"metric": "intent accuracy, challenge holdout %", "fra10": pct(intent_res["challenge_holdout"]["v2"]["accuracy"]),
             "fra11": pct(intent_res["challenge_holdout"]["v3"]["accuracy"])},
            {"metric": "intent accuracy, Day 30 mixed set %", "fra10": pct(intent_res["day30_mixed"]["v2"]["accuracy"]),
             "fra11": pct(intent_res["day30_mixed"]["v3"]["accuracy"])},
            {"metric": "decision time per candidate (ms)",
             "fra10": speed["per_candidate_ms"]["day52_full_object (Day 51 aggregate + Day 52 decide)"],
             "fra11": speed["per_candidate_ms"]["day54_fast_kernel_FRA-1.1"]},
        ]}
    doc = {
        "schema": "zecpath/optimization-report/1.0", "version": VERSION, "model_version": MODEL_VERSION,
        "replaces": BASE_MODEL, "as_of": AS_OF, "sources": src.fingerprint(),
        "headline": headline,
        "refined_scoring_logic": {"policy": dict(POLICY_V11, p_hidden_malpractice=logic.p_hidden),
                                  "rule_changes": RULE_CHANGES, "new_rule": RULE_R9,
                                  "round_calibration": cal.to_json(),
                                  "decision": ["R1 integrity HIGH -> Hold", "R2 evidence incomplete -> Hold",
                                               "R3 must-pass < 50 -> Rejected (Hold if < 60% confident)",
                                               f"R6 d >= 65 + {_P['select_margin_sd']} sd -> Selected; d < 65 - {_P['reject_margin_sd']} sd -> "
                                               "Rejected; else Hold",
                                               "caps on Selected: R4 integrity MEDIUM, R5 conflict (equated), "
                                               "R9 work >> talk", "R8 confidence < 60 -> Hold"]},
        "error_analysis": {"before_fra10": {"summary": s10, "confusion": ea10.confusion(),
                                            "root_causes": ea10.root_causes(), "examples": ea10.examples()},
                           "after_fra11": {"summary": s11, "confusion": ea11.confusion(),
                                           "root_causes": ea11.root_causes()},
                           "error_types": ERROR_TYPES, "accept_line": ACCEPT_LINE},
        "threshold_optimization": {
            "objective": "fewest incorrect automated decisions with hold rate <= FRA-1.0's on train "
                         f"({base_tr['hold_rate']}); ties -> accept line closest to 65",
            "train": {"seed": SEEDS["train"], "n": POP_N, "fra10": base_tr, "fra11_chosen": chosen_train},
            "search": {"grid_points": found["grid_points"], "seconds": found["seconds"],
                       "lines": ThresholdOptimizer.LINES, "r9": ThresholdOptimizer.R9,
                       "margins_sd": ThresholdOptimizer.MARGINS, "best": found["best"],
                       "equivalent_optima": found["ties"][:12]},
            "policy_check": {"chosen": chosen, "on_optimum": on_opt},
            "pareto_train": {"fra10_moving_bars": front10, "fra11": front11},
            "test": {"seed": SEEDS["test"], "fra10": s10, "fra11": s11}},
        "consistency_across_rounds": {
            "nrs_at_average_ability_by_band": offsets,
            "raw_claimed_minus_demonstrated_gap_honest": {"mean": round(statistics.mean(raw_gap), 1),
                                                          "sd": round(statistics.pstdev(raw_gap), 1)},
            "equated_delta_honest": {"mean": round(statistics.mean(dl_h), 3), "sd": round(statistics.pstdev(dl_h), 3)},
            "equated_delta_malpractice": {"mean": round(statistics.mean(dl_m), 3), "sd": round(statistics.pstdev(dl_m), 3)},
            "inter_round_spearman_honest": inter_round_agreement(test),
            "factor_model_vs_truth": {"factor_model": cal.to_json(), "regression_on_hidden_ability": truthcheck},
            "claims_inflation_check": infl,
            "interval_coverage_90": cover},
        "intent_detection": {"results": intent_res, "errors_v2_or_v3": intent_errors,
                             "screening_impact": impact, "challenge_set": CHALLENGE,
                             "note": "challenge set written for Day 54; v3 rules were developed on the dev half; "
                                     "the holdout half and the Day 51 answers were scored once at the end"},
        "calibration": {"fra10": cal10, "fra11": cal11},
        "stability_retest": {"test": {"fra10": st10, "fra11": st11, "seed": SEEDS["retest"]},
                             "train": {"fra10": st10_tr, "fra11": st11_tr, "seed": SEEDS["retest_train"]},
                             "pooled": pooled},
        "fairness": {"fra10": fair10, "fra11": fair11},
        "speed": speed,
        "demo_candidates": [{"candidate": o11["candidate"]["candidate_id"], "fra10": {
            "category": o10["decision"]["category"], "rule": o10["decision"]["decisive_rule"],
            "confidence": o10["confidence"]["score"], "decision_score": o10["scores"]["decision_score"]},
            "fra11": {"category": o11["decision"]["category"], "rule": o11["decision"]["decisive_rule"],
                      "confidence": o11["confidence"]["score"], "decision_score": o11["scores"]["decision_score"],
                      "lines": o11["refinement"]["decision_lines"], "delta": o11["refinement"]["consistency"]["delta"]},
            "changed": o10["decision"]["category"] != o11["decision"]["category"]} for o10, o11 in demo],
        "decisions_fra11": [o11 for _, o11 in demo],
        "selftest": tests,
        "build_seconds": None,
    }
    doc["build_seconds"] = round(time.perf_counter() - t_start, 1)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    return doc


def _print_headline(doc):
    print(f"{'metric':<46}{'FRA-1.0':>10}{'FRA-1.1':>10}")
    for r in doc["headline"]["rows"]:
        print(f"{r['metric']:<46}{r['fra10']:>10}{r['fra11']:>10}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 54 optimization & refinement")
    ap.add_argument("--candidate")
    ap.add_argument("--intent")
    ap.add_argument("--category")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scoring_data", "day_54")
    try:
        if a.intent:
            src = Sources(run_upstream=False)
            r3 = IntentRefiner(src.d30).classify(a.intent, a.category)
            print(f"v2: {src.d30.classify_v2(a.intent)}\nv3: {r3}")
            return 0
        if a.selftest:
            rows = selftest()
            for r in rows:
                print(("PASS " if r["passed"] else "FAIL ") + r["test"] + (f"  [{r['detail']}]" if not r["passed"] else ""))
            print(f"{sum(r['passed'] for r in rows)}/{len(rows)} passed")
            return 0 if all(r["passed"] for r in rows) else 1
        if a.errors or a.optimize or a.bench:
            src = Sources()
            scorer = FastScorer(src.d51, src.d52)
            train = build_population(src, scorer, POP_N, SEEDS["train"])
            test = build_population(src, scorer, POP_N, SEEDS["test"])
            logic = RefinedLogic(src.d52, RoundCalibration(train, list(TALK + WORK)))
            if a.errors:
                ea = ErrorAnalyzer(test, [scorer.decide_v10(r, r["tag"]) for r in test])
                print(json.dumps({"summary": ea.summary(), "root_causes": ea.root_causes()}, indent=1))
            if a.optimize:
                base = ErrorAnalyzer(train, [scorer.decide_v10(r, r["tag"]) for r in train]).summary()
                width = fra10_band_width(src, logic, train)
                found = ThresholdOptimizer(logic).search(train, base["hold_rate"], round(STABILITY_SHARE * width, 3))
                print(f"{found['grid_points']} grid points in {found['seconds']} s; FRA-1.0 train: "
                      f"{base['incorrect_decisions']} incorrect, hold {base['hold_rate']}, band {width} sd")
                print("best:", found["best"])
                print("equivalent:", found["ties"][:8])
            if a.bench:
                found = ThresholdOptimizer(logic).search(train, 1.0)
                print(json.dumps(speed_report(src, scorer, logic, test, found["seconds"]), indent=1))
            return 0
        if a.candidate:
            src = Sources()
            scorer = FastScorer(src.d51, src.d52)
            train = build_population(src, scorer, POP_N, SEEDS["train"])
            logic = RefinedLogic(src.d52, RoundCalibration(train, list(TALK + WORK)))
            logic.calibrate_hidden(train)
            pairs = {o11["candidate"]["candidate_id"]: (o10, o11) for o10, o11 in demo_compare(src, RefinedDecisionEngine(src, logic))}
            if a.candidate not in pairs:
                print(f"unknown candidate {a.candidate}; known: {', '.join(pairs)}")
                return 1
            o10, o11 = pairs[a.candidate]
            print(src.d52.render_card(o11).replace(src.d52.MODEL_VERSION, MODEL_VERSION))
            print(render_change(o10, o11))
            return 0
        path = os.path.join(out_dir, OUT_FILE)
        if a.report and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                _print_headline(json.load(f))
            return 0
        doc = build(path)
        _print_headline(doc)
        print("demo:", ", ".join(f"{d['candidate']} {d['fra10']['category'][:4]}->{d['fra11']['category'][:4]}"
                                 for d in doc["demo_candidates"]))
        st = doc["selftest"]
        print(f"policy on optimum: {doc['threshold_optimization']['policy_check']['on_optimum']}; "
              f"self-test {sum(r['passed'] for r in st)}/{len(st)}; build {doc['build_seconds']} s; wrote {OUT_FILE}")
        return 0 if all(r["passed"] for r in st) else 1
    except SetupError as exc:
        print(f"setup error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
