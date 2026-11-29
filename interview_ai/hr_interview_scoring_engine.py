"""
Day 37 - HR Interview Scoring Engine
====================================
Single-file module covering the three Day 37 deliverables:

  1) HR interview scoring engine   -> HRScoringEngine
       four scoring parameters, each 0-100:
         answer relevance  (RelevanceScorer: topic fit, expected elements,
                            specificity, length fit, evasion check)
         communication     (Day 35 score per answer, or a labelled proxy)
         confidence        (Day 36 score per answer, or a labelled proxy)
         consistency       (ConsistencyAnalyzer: repeated facts, resume
                            alignment, stability of answer quality)
       -> one weighted, length-normalised 0-100 HR score with a +/- margin,
          an explainable breakdown and a decision-support recommendation
  2) Weight configuration system   -> WeightRegistry / WeightProfile
       named profiles with inheritance, validation guardrails, a fingerprint for
       audit, selection rules by role, weight redistribution when a parameter is
       not assessable, profile diff, sensitivity analysis
  3) Candidate HR score report     -> build_report() (JSON, schema REPORT_SCHEMA)
       + render_text() (the human-readable form of the same report)

Normalising across interview lengths ("Normalize across different interview
lengths") is a set of explicit, switchable layers (NormConfig):
  * per-answer scores use ratios and saturating curves, never raw counts
  * answers are averaged inside their category first, then categories are
    weighted, so the NUMBER of questions per topic does not change the score
  * all follow-ups on one question share half a question's weight, and are judged
    on what the probe asked for (the Day 34 engine asks more follow-ups after weak
    answers; counting them as full answers would penalise twice)
  * answers are weighted by the reliability of their signals
  * a short interview is pulled part of the way toward a neutral prior and
    gets a wider margin, so 2 good answers cannot out-rank 8 good answers
NormConfig.naive() switches every layer off so their effect can be measured
(see counterfactual_audit() and length_invariance()).

What this is NOT: it does not decide. The recommendation is one of "Advance",
"Human review" or "Hold - human decision", every number carries its evidence,
and the engine never sees name, gender, age, photo, accent or institution.

Pure standard library. matplotlib is only needed for --figures.

Usage
-----
  python hr_interview_scoring_engine.py                      # demo, prints reports
  python hr_interview_scoring_engine.py --json out.json      # also save JSON
  python hr_interview_scoring_engine.py --figures figs/      # also save the charts
  python hr_interview_scoring_engine.py --profile fresher    # force a weight profile
  python hr_interview_scoring_engine.py --config cfg.json    # load weight profiles
  python hr_interview_scoring_engine.py --validate-config cfg.json
  python hr_interview_scoring_engine.py --audit              # length/bias audit
  python hr_interview_scoring_engine.py --selftest           # built-in checks
  python hr_interview_scoring_engine.py --input data.json    # your own data
  python hr_interview_scoring_engine.py --day35 d35.json --day36 d36.json --input data.json
  python hr_interview_scoring_engine.py --no-normalize       # naive baseline

Input JSON format (list of candidates):
  [{"candidate": "CAND-1", "label": "optional",
    "role": {"title": "...", "level": "fresher|experienced",
             "type": "technical|non_technical|customer_facing"},
    "profile": {"experience_years": 3, "notice_period_days": 30,
                "willing_to_relocate": true, "graduation_year": 2024},
    "responses": [
      {"id": "Q1", "question": "...", "question_type": "teamwork_culture_fit",
       "text": "...", "is_followup": false, "parent_id": null,
       "communication_score": 78.0, "communication_reliability": 1.0,
       "confidence_score": 71.0, "confidence_reliability": 0.9,
       "expected_elements": ["situation", "own action", "result"]}]}]
  Only "candidate", "id" and "text" are required. communication_score and
  confidence_score come from the Day 35 / Day 36 modules (or --day35/--day36
  output files); when missing, a coarse proxy is used and labelled as such.
  "profile" holds facts parsed from the resume (Day 10/11); it is optional.
  "expected_elements" (optional) is the question bank's list for that question,
  a subset of the category's elements (see EXPECTED_ELEMENTS).

Exit codes: 0 success, 1 a self-test failed, 2 bad input / config / output path.
"""
import argparse
import copy
import hashlib
import json
import math
import re
import statistics
import sys
import textwrap
from dataclasses import dataclass, field, asdict
from pathlib import Path

VERSION = "1.0.0"
REPORT_SCHEMA_ID = "zecpath/hr-score-report/1.0"
CONFIG_SCHEMA_ID = "zecpath/hr-weight-config/1.0"

# ==========================================================================
# CONFIGURATION  (every tunable constant lives here)
# ==========================================================================
PARAMETERS = ("relevance", "communication", "confidence", "consistency")
PARAM_LABELS = {"relevance": "Answer relevance", "communication": "Communication",
                "confidence": "Confidence", "consistency": "Consistency"}
QUESTION_TYPES = ("self_introduction", "career_journey", "strengths_weaknesses",
                  "teamwork_culture_fit", "career_goals", "availability_commitment",
                  "technical", "general")
HR_CORE_CATEGORIES = QUESTION_TYPES[:6]          # the Day 33 HR categories
RELEVANCE_SUBS = ("topic", "elements", "specificity", "length_fit")
CONSISTENCY_SUBS = ("factual", "profile", "stability")

# -- Weight profiles (the built-in copy of the weight configuration) --------
# Guardrails: every parameter gets 10-50 % of the score, so no single signal can
# decide on its own and none is silently ignored. Confidence is capped lower
# (25 %) because delivery signals are the ones most affected by nerves,
# second-language speech and neurodivergence.
BUILTIN_CONFIG = {
    "schema": CONFIG_SCHEMA_ID,
    "default_profile": "default",
    "selection_rules": [                         # first match wins
        {"when": {"type": "customer_facing"}, "profile": "customer_facing"},
        {"when": {"type": "technical", "level": "experienced"}, "profile": "technical_role"},
        {"when": {"level": "fresher"}, "profile": "fresher"},
        {"when": {"level": "experienced"}, "profile": "experienced"},
    ],
    "profiles": {
        "default": {
            "description": "Balanced HR screen for any role",
            "version": "1.0", "owner": "HR analytics", "approved_by": "Head of Talent",
            "effective_date": "2026-09-24",
            "weights": {"relevance": 0.35, "communication": 0.25,
                        "confidence": 0.20, "consistency": 0.20},
            "category_weights": {"self_introduction": 0.8, "career_journey": 1.0,
                                 "strengths_weaknesses": 1.0, "teamwork_culture_fit": 1.2,
                                 "career_goals": 0.9, "availability_commitment": 0.6,
                                 "technical": 1.0, "general": 0.8},
            "followup_weight": 0.5,
            "relevance_subweights": {"topic": 0.30, "elements": 0.40,
                                     "specificity": 0.20, "length_fit": 0.10},
            "consistency_subweights": {"factual": 0.50, "profile": 0.20, "stability": 0.30},
            "bands": [[80, "Strong"], [65, "Good"], [50, "Borderline"], [0, "Weak"]],
            "decision": {"advance_at": 70, "review_at": 55, "min_reliability": 0.60,
                         "parameter_floor": 40},
            "shrinkage": {"prior": 60.0, "lambda_max": 0.40, "n_target": 5.0},
            "guardrails": {"min_weight": 0.10, "max_weight": 0.50,
                           "max_by_parameter": {"confidence": 0.25}},
        },
        "fresher": {
            "extends": "default",
            "description": "Graduates / freshers: less weight on delivery, more on goals",
            "weights": {"relevance": 0.35, "communication": 0.25,
                        "confidence": 0.15, "consistency": 0.25},
            "category_weights": {"career_journey": 0.7, "career_goals": 1.1},
        },
        "experienced": {
            "extends": "default",
            "description": "Experienced hires: career journey and substance matter more",
            "weights": {"relevance": 0.40, "communication": 0.20,
                        "confidence": 0.20, "consistency": 0.20},
            "category_weights": {"career_journey": 1.2},
        },
        "customer_facing": {
            "extends": "default",
            "description": "Sales, support, HR: communication carries the most weight",
            "weights": {"relevance": 0.30, "communication": 0.35,
                        "confidence": 0.20, "consistency": 0.15},
            "category_weights": {"teamwork_culture_fit": 1.3},
        },
        "technical_role": {
            "extends": "experienced",
            "description": "Experienced technical hires: substance first",
            "weights": {"relevance": 0.45, "communication": 0.20,
                        "confidence": 0.15, "consistency": 0.20},
            "category_weights": {"technical": 1.2},
        },
    },
}

# -- Answer relevance -------------------------------------------------------
LENGTH_RANGE = {                                 # words: (min useful, max before rambling)
    "self_introduction": (50, 170), "career_journey": (60, 190),
    "strengths_weaknesses": (60, 190), "teamwork_culture_fit": (70, 210),
    "career_goals": (40, 160), "availability_commitment": (20, 110),
    "technical": (50, 210), "general": (30, 160),
}
CATEGORY_LEXICON = {                             # stems (see _stem)
    "self_introduction": "name background graduat degree experienc work current role studi "
                         "skill interest passion project engineer develop analyst team compan "
                         "year field career apply position",
    "career_journey": "join start move role compan year experienc promot learn grew "
                      "transition decid reason career switch intern position respons "
                      "project team job left",
    "strengths_weaknesses": "strength weakness improv good struggl feedback learn tend "
                            "work practic course habit skill impatien detail delegat "
                            "public speak organis organiz mistake error lesson checklist fix",
    "teamwork_culture_fit": "team colleagu conflict disagre collaborat together help "
                            "support communicat meet listen compromis resolv member "
                            "manag peer culture value trust respect",
    "career_goals": "goal year future plan grow lead learn skill career aim aspir "
                    "role certif master becom develop long short term",
    "availability_commitment": "notice period join start relocat available availab week "
                               "month immediat remote hybrid office commit shift travel "
                               "location long term stay",
    "technical": "design system data code test build model perform scale api "
                 "database algorithm deploy debug architect optim",
    "general": "",
}
EXPECTED_ELEMENTS = {                            # element -> patterns (any match counts)
    "self_introduction": {
        "current status": [r"\b(i am|i'm|currently|presently|i work|working as|studying)\b"],
        "background": [r"\b(degree|graduat\w*|b\.?tech|b\.?e\b|m\.?sc|mba|diploma|\d+\s+years?|experience in)\b"],
        "key skill or strength": [r"\b(skill\w*|good at|strength|specialis\w*|specializ\w*|expertise|proficient|comfortable with|reliable|known for)\b"],
        "link to this role": [r"\b(this role|this position|your (company|team)|apply\w*|interested in|excited|looking for)\b"],
    },
    "career_journey": {
        "timeline of roles": [r"\b(joined|started|moved|after that|then i|in (19|20)\d\d|\d+\s+years?)\b"],
        "reason for a change": [r"\b(because|decided|reason|wanted to|so i|which is why)\b"],
        "growth or learning": [r"\b(learn\w*|grew|develop\w*|promot\w*|took on|responsib\w*)\b"],
        "link to the present": [r"\b(now|today|currently|this role|next step|that is why|which led|led (directly )?to|my current role)\b"],
    },
    "strengths_weaknesses": {
        "strength named": [r"\b(strength|good at|strong at|i am (very )?(good|strong|organi[sz]ed|detail))\b"],
        "evidence for it": [r"\b(for example|for instance|once|when i|last (year|month|quarter)|in my (last|previous))\b"],
        "weakness named": [r"\b(weakness|mistake|error|struggle|i tend to|area (i|to) improve|not (very )?good at|used to)\b"],
        "improvement action": [r"\b(working on|started|now i|i have been|course|practi[cs]e|learn(ing|t|ed) to|feedback|since then|checklist)\b"],
    },
    "teamwork_culture_fit": {
        "situation": [r"\b(teams?|projects?|colleagues?|we were|there was|situation|during|once|a reviewer|my manager)\b"],
        "own action": [r"\bi (suggested|proposed|organi[sz]ed|set up|spoke|talked|listened|asked|ask|took|made|decided|arranged|offered|called|wrote|tested|changed|first)\b"],
        "result": [r"\b(result|outcome|as a result|in the end|finally|delivered|resolved|agreed|on time|improved)\b"],
        "reflection or value": [r"\b(learn\w*|i value|i believe|taught me|since then|important to)\b"],
    },
    "career_goals": {
        "short-term goal": [r"\b(next (one|two|1|2) years?|short[- ]term|first (year|six months|few months)|immediate(ly)?|in the next)\b"],
        "long-term goal": [r"\b(long[- ]term|five years|5 years|eventually|future|one day)\b"],
        "plan to get there": [r"\b(plan|by (learning|taking|getting)|course|certif\w*|mentor|step)\b"],
        "fit with this role": [r"\b(this role|your (company|team|data|product|business)|here|this position|the team|organi[sz]ation)\b"],
    },
    "availability_commitment": {
        "start date or notice": [r"\b(notice|join|start|available|immediately)\b"],
        "location or work mode": [r"\b(relocat\w*|remote|hybrid|office|on-?site|city|location|commute)\b"],
        "commitment": [r"\b(long[- ]term|commit\w*|stay|stable|grow with|years)\b"],
    },
    "technical": {
        "concept explained": [r"\b(is a|means|works by|refers to|basically|in short)\b"],
        "applied example": [r"\b(for example|for instance|i used|we used|in my project|i built|i implemented)\b"],
        "trade-off or reason": [r"\b(because|trade-?off|however|but|downside|instead of|compared to)\b"],
    },
    "general": {
        "direct answer": [r"\w"],
        "reason": [r"\b(because|since|so that|reason)\b"],
        "example": [r"\b(for example|for instance|once|when i)\b"],
    },
}
EVASION_PATTERNS = [r"\bi (do not|don't) know\b", r"\bnot sure what to say\b", r"\bpass\b\s*$",
                    r"\bskip (this|that)\b", r"\bcan we move on\b", r"\bno comment\b",
                    r"\bnothing (much )?to (say|add)\b"]
FOLLOWUP_RANGE = (1 / 3, 1 / 2)                  # follow-up useful range = (min/3, max/2)
EVASION_MAX_WORDS = 25                           # a short answer that also matches -> evasive
EVASION_CAP = 25.0                               # relevance ceiling for an evasive answer
ACTION_VERBS = (r"\b(i|we)\s+(?:\w+\s+)?(led|built|created|designed|organi[sz]ed|improved|reduced|"
                r"increased|launched|managed|resolved|trained|wrote|implemented|delivered|analy[sz]ed|"
                r"automated|mentored|negotiated|handled|set up|introduced|proposed|suggested|tested|"
                r"fixed|changed|found|ran|redesigned|completed|presented|turned|broke|took)\b")
NUMBER_WORDS = (r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|thirty|forty|fifty|"
                r"hundred)\s+(?:\w+\s+)?(years?|months?|weeks?|days?|people|stores|members|projects|"
                r"analysts|hypotheses|joiners|clients|customers|teams|recruiters)\b")
EXAMPLE_MARKERS = r"\b(for example|for instance|such as|once|last (year|month|quarter|week))\b"
STOPWORDS = set("""a an the and or but if of to in on at for with by from as is are was were be been
being it its this that these those i me my we our you your he she they them their what which who
whom how why when where do does did done have has had having can could would should will shall may
might must about into over under again further then once here there all any both each few more most
other some such no nor not only own same so than too very just also tell us please describe give
explain time question walk through yourself introduce share think see""".split())

# -- Consistency --------------------------------------------------------------
WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
                "a": 1, "an": 1, "half": 0.5}
UNIT_DAYS = {"day": 1, "week": 7, "month": 30}
NUM = r"(\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)"
FACT_SLOTS = {
    # slot: (tolerance, label)
    "experience_years": (1.0, "years of experience"),
    "notice_period_days": (15.0, "notice period (days)"),
    "willing_to_relocate": (0.0, "willing to relocate"),
    "graduation_year": (0.0, "graduation year"),
}
CONFLICT_PENALTY = 40.0                          # factual/profile score lost per conflict
STABILITY_SD_SCALE = 40.0                        # stability = 1 - sd / 40
MIN_ANSWERS_FOR_STABILITY = 3

# -- Proxies (used only when Day 35 / Day 36 scores are missing) -------------
FILLERS = r"\b(um+|uh+|erm|like|you know|basically|actually|sort of|kind of|i mean)\b"
HEDGES = (r"\b(i think|i guess|maybe|probably|perhaps|not sure|i suppose|kind of|sort of|"
          r"i believe|might|hopefully)\b")
CERTAINTY = r"\b(i will|i am confident|definitely|certainly|clearly|i led|i decided|i own|i made sure)\b"
CONNECTORS = r"\b(because|so|therefore|first|then|finally|as a result|however|for example)\b"
PROXY_RELIABILITY = {"communication": 0.60, "confidence": 0.50}

# -- Uncertainty -------------------------------------------------------------
Z90 = 1.645
MARGIN_FLOOR = 2.0                               # never claim more precision than +/- 2
MEASUREMENT_SCALE = 6.0                          # points of noise at signal reliability 0
COVERAGE_SCALE = 8.0                             # points of doubt if no core HR category is covered
PRIOR_ANSWER_SD = 10.0                           # typical spread of one candidate's answer scores
PRIOR_SD_WEIGHT = 2.0                            # pseudo-answers behind that prior spread
NEUTRAL_REFERENCE = 60.0                         # "vs neutral" in the explanation


# ==========================================================================
# 1. WEIGHT CONFIGURATION SYSTEM
# ==========================================================================
class ConfigError(ValueError):
    """Raised when a weight configuration cannot be used. .issues lists every problem."""

    def __init__(self, issues):
        self.issues = issues
        super().__init__("; ".join(issues))


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class WeightProfile:
    """A fully resolved, validated weight profile."""
    name: str
    description: str
    weights: dict
    category_weights: dict
    followup_weight: float
    relevance_subweights: dict
    consistency_subweights: dict
    bands: list
    decision: dict
    shrinkage: dict
    guardrails: dict
    meta: dict = field(default_factory=dict)
    lineage: list = field(default_factory=list)

    SCORING_KEYS = ("weights", "category_weights", "followup_weight", "relevance_subweights",
                    "consistency_subweights", "bands", "decision", "shrinkage", "guardrails")

    def scoring_dict(self):
        return {k: getattr(self, k) for k in self.SCORING_KEYS}

    def fingerprint(self):
        """sha256 of the scoring-relevant fields (metadata excluded), first 12 hex chars.
        Two reports with the same fingerprint were scored with identical weights."""
        blob = json.dumps(self.scoring_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def band(self, score):
        for lo, label in self.bands:
            if score >= lo:
                return label
        return self.bands[-1][1]

    def with_weights(self, weights, suffix="custom"):
        p = copy.deepcopy(self)
        p.weights = dict(weights)
        p.name = f"{self.name}+{suffix}"
        return p

    def to_dict(self):
        d = {"name": self.name, "description": self.description, "lineage": self.lineage,
             "fingerprint": self.fingerprint(), **self.scoring_dict()}
        d.update(self.meta)
        return d


class WeightRegistry:
    """Holds named weight profiles, resolves inheritance, validates, selects by role.

    Lifecycle: load (dict / JSON file) -> resolve `extends` chains (deep merge,
    cycle check) -> validate each resolved profile (errors block, warnings are
    reported) -> fingerprint -> select for a role -> effective weights for the
    parameters that are actually assessable for one candidate."""

    META_KEYS = ("version", "owner", "approved_by", "effective_date")
    ALLOWED_KEYS = set(WeightProfile.SCORING_KEYS) | set(META_KEYS) | {"extends", "description",
                                                                     "auto_normalize"}

    def __init__(self, config=None):
        config = copy.deepcopy(config if config is not None else BUILTIN_CONFIG)
        if "weight_config" in config:            # accept the full samples JSON too
            config = config["weight_config"]
        self.raw = config
        self.warnings = []
        issues = []
        if not isinstance(config.get("profiles"), dict) or not config["profiles"]:
            raise ConfigError(["config has no 'profiles' object"])
        self.default_name = config.get("default_profile", "default")
        self.rules = config.get("selection_rules", [])
        self.profiles = {}
        for name in config["profiles"]:
            try:
                resolved, lineage = self._resolve(name)
                self.profiles[name] = self._validate(name, resolved, lineage)
            except ConfigError as e:
                issues.extend(e.issues)
        if self.default_name not in config["profiles"]:
            issues.append(f"default_profile '{self.default_name}' is not defined")
        for i, rule in enumerate(self.rules):
            if rule.get("profile") not in config["profiles"]:
                issues.append(f"selection_rules[{i}] points to unknown profile '{rule.get('profile')}'")
            bad = set(rule.get("when", {})) - {"level", "type", "title"}
            if bad:
                issues.append(f"selection_rules[{i}] uses unknown condition(s) {sorted(bad)}")
        if issues:
            raise ConfigError(issues)

    @classmethod
    def from_file(cls, path):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise ConfigError([f"cannot read config {path}: {e}"])
        return cls(data)

    # -- resolution ------------------------------------------------------------
    def _resolve(self, name, seen=None):
        seen = seen or []
        if name in seen:
            raise ConfigError([f"profile inheritance cycle: {' -> '.join(seen + [name])}"])
        raw = self.raw["profiles"].get(name)
        if raw is None:
            raise ConfigError([f"profile '{seen[-1]}' extends unknown profile '{name}'"])
        parent = raw.get("extends")
        if parent is None:
            return copy.deepcopy(raw), [name]
        base, lineage = self._resolve(parent, seen + [name])
        merged = _deep_merge(base, {k: v for k, v in raw.items() if k != "extends"})
        return merged, lineage + [name]

    # -- validation --------------------------------------------------------------
    def _validate(self, name, p, lineage):
        err, warn = [], []
        where = f"profile '{name}'"
        unknown = set(p) - self.ALLOWED_KEYS
        if unknown:
            err.append(f"{where}: unknown key(s) {sorted(unknown)}")
        for key in WeightProfile.SCORING_KEYS:
            if key not in p:
                err.append(f"{where}: missing '{key}'")
        if err:
            raise ConfigError(err)

        g = p["guardrails"]
        lo, hi = g.get("min_weight", 0.0), g.get("max_weight", 1.0)
        caps = g.get("max_by_parameter", {})
        w = p["weights"]
        if set(w) != set(PARAMETERS):
            err.append(f"{where}: weights must have exactly {list(PARAMETERS)}, got {sorted(w)}")
        elif any(not isinstance(v, (int, float)) or v < 0 for v in w.values()):
            err.append(f"{where}: weights must be non-negative numbers")
        else:
            total = sum(w.values())
            if abs(total - 1.0) > 1e-6:
                if p.get("auto_normalize"):
                    warn.append(f"{where}: weights summed to {total:.3f}; normalised to 1.0")
                    w = {k: v / total for k, v in w.items()}
                    p["weights"] = w
                else:
                    err.append(f"{where}: weights sum to {total:.3f}, must be 1.0 "
                               f"(or set auto_normalize: true)")
            for k, v in w.items():
                cap = min(hi, caps.get(k, hi))
                if v < lo - 1e-9 or v > cap + 1e-9:
                    err.append(f"{where}: weight '{k}'={v:.2f} outside guardrail [{lo:.2f}, {cap:.2f}]")
        cw = p["category_weights"]
        if set(cw) - set(QUESTION_TYPES):
            err.append(f"{where}: unknown question type(s) {sorted(set(cw) - set(QUESTION_TYPES))}")
        missing_cw = set(QUESTION_TYPES) - set(cw)
        if missing_cw:
            warn.append(f"{where}: no category weight for {sorted(missing_cw)}; using 1.0")
            for q in missing_cw:
                cw[q] = 1.0
        if any(not (0 <= v <= 3) for v in cw.values()) or not any(cw.values()):
            err.append(f"{where}: category weights must be in [0, 3] and not all zero")
        if not (0 < p["followup_weight"] <= 1):
            err.append(f"{where}: followup_weight must be in (0, 1]")
        for key, names in (("relevance_subweights", RELEVANCE_SUBS),
                           ("consistency_subweights", CONSISTENCY_SUBS)):
            sw = p[key]
            if set(sw) != set(names):
                err.append(f"{where}: {key} must have exactly {list(names)}")
            elif abs(sum(sw.values()) - 1.0) > 1e-6:
                err.append(f"{where}: {key} sum to {sum(sw.values()):.3f}, must be 1.0")
        bands = p["bands"]
        mins = [b[0] for b in bands]
        if mins != sorted(mins, reverse=True) or mins[-1] != 0:
            err.append(f"{where}: bands must be in descending order and end at 0")
        d = p["decision"]
        if not (0 <= d.get("review_at", -1) < d.get("advance_at", -1) <= 100):
            err.append(f"{where}: decision needs 0 <= review_at < advance_at <= 100")
        if not (0 <= d.get("parameter_floor", 0) <= d.get("review_at", 0)):
            err.append(f"{where}: decision.parameter_floor must be in [0, review_at]")
        if not (0 <= d.get("min_reliability", -1) <= 1):
            err.append(f"{where}: decision.min_reliability must be in [0, 1]")
        s = p["shrinkage"]
        if not (0 <= s.get("prior", -1) <= 100 and 0 <= s.get("lambda_max", -1) <= 0.6
                and s.get("n_target", 0) >= 1):
            err.append(f"{where}: shrinkage needs prior in [0,100], lambda_max in [0,0.6], n_target >= 1")
        for k in self.META_KEYS:
            if k not in p:
                warn.append(f"{where}: metadata '{k}' missing (needed for audit)")
        if err:
            raise ConfigError(err)
        self.warnings.extend(warn)
        return WeightProfile(
            name=name, description=p.get("description", ""), weights=dict(p["weights"]),
            category_weights=dict(cw), followup_weight=float(p["followup_weight"]),
            relevance_subweights=dict(p["relevance_subweights"]),
            consistency_subweights=dict(p["consistency_subweights"]),
            bands=[list(b) for b in bands], decision=dict(d), shrinkage=dict(s),
            guardrails=copy.deepcopy(g), meta={k: p[k] for k in self.META_KEYS if k in p},
            lineage=lineage)

    # -- use -----------------------------------------------------------------------
    def names(self):
        return list(self.profiles)

    def get(self, name):
        if name not in self.profiles:
            raise ConfigError([f"unknown profile '{name}' (known: {', '.join(self.profiles)})"])
        return self.profiles[name]

    def select_for(self, role):
        """First selection rule whose every condition equals the role's value wins."""
        role = role or {}
        for rule in self.rules:
            cond = rule.get("when", {})
            if cond and all(str(role.get(k, "")).lower() == str(v).lower() for k, v in cond.items()):
                why = ", ".join(f"{k}={v}" for k, v in cond.items())
                return self.profiles[rule["profile"]], f"rule: {why}"
        return self.profiles[self.default_name], "no rule matched: default profile"

    def diff(self, a, b):
        """Every scoring value that differs between two profiles: [(path, a, b)]."""
        out = []

        def walk(x, y, path):
            if isinstance(x, dict) and isinstance(y, dict):
                for k in sorted(set(x) | set(y)):
                    walk(x.get(k), y.get(k), f"{path}.{k}" if path else k)
            elif x != y:
                out.append((path, x, y))
        walk(self.get(a).scoring_dict(), self.get(b).scoring_dict(), "")
        return out

    def export(self):
        return {"schema": CONFIG_SCHEMA_ID, "default_profile": self.default_name,
                "selection_rules": self.rules, "profiles": self.raw["profiles"],
                "resolved_fingerprints": {n: p.fingerprint() for n, p in self.profiles.items()}}


def effective_weights(weights, available):
    """Redistribute the weight of parameters that are not assessable.

        W_eff[p] = W[p] / sum(W[q] for q in available)     for p in available
    Proportional redistribution keeps the ratios between the remaining
    parameters exactly as configured."""
    total = sum(weights[p] for p in available)
    if total <= 0:
        return {}
    return {p: weights[p] / total for p in PARAMETERS if p in available}


# ==========================================================================
# 2. DATA MODEL
# ==========================================================================
@dataclass
class Response:
    id: str
    text: str
    question: str = ""
    question_type: str = "general"
    is_followup: bool = False
    parent_id: str | None = None
    communication_score: float | None = None
    communication_reliability: float = 1.0
    confidence_score: float | None = None
    confidence_reliability: float = 1.0
    expected_elements: list | None = None      # from the question bank; subset of the category's


@dataclass
class Candidate:
    candidate: str
    responses: list
    label: str = ""
    role: dict = field(default_factory=dict)
    profile: dict = field(default_factory=dict)


class InputError(ValueError):
    pass


def parse_candidates(raw):
    """Validate the input JSON and build Candidate objects. Every error names the
    candidate and the response so a bad record can be found quickly."""
    if not isinstance(raw, list):
        raise InputError("input must be a JSON list of candidates")
    out, seen = [], set()
    for ci, c in enumerate(raw):
        cid = c.get("candidate") if isinstance(c, dict) else None
        if not cid:
            raise InputError(f"candidate #{ci + 1}: 'candidate' id is required")
        if cid in seen:
            raise InputError(f"{cid}: duplicate candidate id")
        seen.add(cid)
        role = c.get("role") or {}
        if role.get("level") not in (None, "fresher", "experienced"):
            raise InputError(f"{cid}: role.level must be fresher or experienced")
        if role.get("type") not in (None, "technical", "non_technical", "customer_facing"):
            raise InputError(f"{cid}: role.type must be technical, non_technical or customer_facing")
        prof = c.get("profile") or {}
        bad = set(prof) - set(FACT_SLOTS)
        if bad:
            raise InputError(f"{cid}: unknown profile field(s) {sorted(bad)}")
        resps, ids = [], set()
        for ri, r in enumerate(c.get("responses") or []):
            rid = r.get("id")
            where = f"{cid} / response #{ri + 1}" + (f" ({rid})" if rid else "")
            if not rid or not isinstance(r.get("text"), str):
                raise InputError(f"{where}: 'id' and 'text' are required")
            if rid in ids:
                raise InputError(f"{where}: duplicate response id")
            ids.add(rid)
            qt = r.get("question_type", "general")
            if qt not in QUESTION_TYPES:
                raise InputError(f"{where}: question_type '{qt}' is not one of {', '.join(QUESTION_TYPES)}")
            for k in ("communication_score", "confidence_score"):
                v = r.get(k)
                if v is not None and not (isinstance(v, (int, float)) and 0 <= v <= 100):
                    raise InputError(f"{where}: {k} must be a number 0-100")
            for k in ("communication_reliability", "confidence_reliability"):
                v = r.get(k, 1.0)
                if not (isinstance(v, (int, float)) and 0 <= v <= 1):
                    raise InputError(f"{where}: {k} must be 0-1")
            ee = r.get("expected_elements")
            if ee is not None:
                allowed = EXPECTED_ELEMENTS[qt]
                if not isinstance(ee, list) or not ee or any(e not in allowed for e in ee):
                    raise InputError(f"{where}: expected_elements must be a non-empty subset of "
                                     f"{list(allowed)}")
            if r.get("parent_id") and r["parent_id"] not in ids:
                raise InputError(f"{where}: parent_id '{r['parent_id']}' must refer to an earlier response")
            known = {f.name for f in Response.__dataclass_fields__.values()}
            resps.append(Response(**{k: v for k, v in r.items() if k in known}))
        if not resps:
            raise InputError(f"{cid}: no responses")
        out.append(Candidate(candidate=cid, responses=resps, label=c.get("label", ""),
                             role=role, profile=prof))
    return out


def merge_upstream(raw_candidates, day35=None, day36=None):
    """Copy per-answer scores from Day 35 / Day 36 output JSON into the input.
    Matching key = (candidate id, response id). Returns the number of values merged."""
    index = {}
    for src, score_key, dst in ((day35, "overall", "communication"),
                                (day36, "confidence", "confidence")):
        for c in (src or {}).get("candidates", []):
            for r in c.get("responses", []):
                if r.get(score_key) is not None:
                    index[(c["candidate"], r["id"], dst)] = (r[score_key], r.get("reliability", 1.0))
    merged = 0
    for c in raw_candidates:
        for r in c.get("responses", []):
            for dst in ("communication", "confidence"):
                hit = index.get((c.get("candidate"), r.get("id"), dst))
                if hit and r.get(f"{dst}_score") is None:
                    r[f"{dst}_score"], r[f"{dst}_reliability"] = hit
                    merged += 1
    return merged


# ==========================================================================
# 3. TEXT UTILITIES
# ==========================================================================
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*|\d+(?:\.\d+)?")


def words(text):
    return _WORD.findall(re.sub(r"\[[^\]]*\]", " ", text))


def _stem(w):
    w = w.lower().strip("'-")
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ed", "es",
                "ly", "s", "e", "y"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 4 and w.endswith("e") else w


def content_stems(text):
    return [_stem(w) for w in words(text) if w.lower() not in STOPWORDS and not w[0].isdigit()]


def sat(x, k):
    """Saturating curve 1 - exp(-x / k): more evidence helps, with diminishing returns."""
    return 1.0 - math.exp(-max(0.0, x) / k)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _num(tok):
    tok = tok.lower()
    return float(WORD_NUMBERS[tok]) if tok in WORD_NUMBERS else float(tok)


def _snippet(text, m, pad=40):
    a, b = max(0, m.start() - pad), min(len(text), m.end() + pad)
    return ("..." if a else "") + text[a:b].strip() + ("..." if b < len(text) else "")


# ==========================================================================
# 4. PARAMETER SCORERS
# ==========================================================================
class RelevanceScorer:
    """Answer relevance = does the answer address THIS question, fully and concretely?

        relevance = 100 * ( w_topic * topic + w_elements * elements
                          + w_specificity * specificity + w_length * length_fit )
        topic       = 0.7 * sat(distinct on-topic stems, 3) + 0.3 * question-keyword coverage
        elements    = expected elements found / expected elements (the question-bank list for
                      this question when given, else the category's full list)
        specificity = 0.5 * sat(concrete signals, 3) + 0.5 * min(1, signals per 100 words / 6)
        length_fit  = (w / min) ** 0.8 below the useful range, 1 inside it,
                      max(0.6, 1 - 0.4 * (w - max) / max) above it
    Follow-ups: the parent question and answer count as on-topic context and the useful
    length range is (min/3, max/2). An evasive answer (<= 25 words) is capped at 25.
    All four parts are ratios or saturate, so a longer answer is not a better answer."""

    def __init__(self):
        self.lex = {k: {_stem(w) for w in v.split()} for k, v in CATEGORY_LEXICON.items()}
        self.elements = {k: {e: [re.compile(p, re.I) for p in pats] for e, pats in v.items()}
                         for k, v in EXPECTED_ELEMENTS.items()}
        self.evasion = [re.compile(p, re.I) for p in EVASION_PATTERNS]

    def score(self, r, subweights, naive=False, parent=None):
        """parent = the Response a follow-up belongs to: its question and answer words
        count as on-topic, and the useful length range is shorter (a probe asks for one thing)."""
        text, qt = r.text, r.question_type
        ws = words(text)
        n = len(ws)
        if n == 0:
            return {"score": None, "words": 0, "notes": ["empty answer: not assessable"]}
        stems = content_stems(text)
        qkeys = set(content_stems(r.question)) - {"role", "job"}
        vocab = self.lex[qt] | qkeys
        if parent is not None:
            vocab |= set(content_stems(parent.question)) | set(content_stems(parent.text))
        on_topic = {s for s in stems if s in vocab}
        qcov = len(qkeys & set(stems)) / len(qkeys) if qkeys else sat(len(on_topic), 3)
        topic = 0.7 * sat(len(on_topic), 3) + 0.3 * qcov

        found, missing = [], []
        for el in (r.expected_elements or list(self.elements[qt])):
            pats = self.elements[qt][el]
            (found if any(p.search(text) for p in pats) else missing).append(el)
        elements = len(found) / (len(found) + len(missing))

        signals = (len(re.findall(r"\b\d+(?:\.\d+)?%?", text))
                   + len(re.findall(NUMBER_WORDS, text, re.I))
                   + len(re.findall(ACTION_VERBS, text, re.I))
                   + len(re.findall(EXAMPLE_MARKERS, text, re.I))
                   + len(re.findall(r"(?<=[a-z,] )[A-Z][a-zA-Z]{2,}", text)))
        specificity = 0.5 * sat(signals, 3) + 0.5 * min(1.0, signals / n * 100 / 6)

        lo, hi = LENGTH_RANGE[qt]
        if r.is_followup and not naive:
            lo, hi = round(lo * FOLLOWUP_RANGE[0]), round(hi * FOLLOWUP_RANGE[1])
        if naive:                                 # naive baseline: longer is better
            length_fit = min(1.0, n / 150)
        elif n < lo:
            length_fit = (n / lo) ** 0.8
        elif n <= hi:
            length_fit = 1.0
        else:
            length_fit = max(0.6, 1 - 0.4 * (n - hi) / hi)

        subs = {"topic": topic, "elements": elements, "specificity": specificity,
                "length_fit": length_fit}
        score = 100 * sum(subweights[k] * subs[k] for k in RELEVANCE_SUBS)
        notes = []
        evasive = n <= EVASION_MAX_WORDS and any(p.search(text) for p in self.evasion)
        if evasive:
            score = min(score, EVASION_CAP)
            notes.append("evasive answer: relevance capped at 25")
        if n < lo and not evasive:
            notes.append(f"short answer ({n} words; useful range {lo}-{hi})")
        if n > hi * 1.5:
            notes.append(f"long answer ({n} words): drifts past the useful range")
        return {"score": round(score, 1), "words": n,
                "subs": {k: round(100 * v, 1) for k, v in subs.items()},
                "elements_found": found, "elements_missing": missing,
                "on_topic_terms": sorted(on_topic)[:12], "specific_signals": signals,
                "evasive": evasive, "notes": notes}


class SignalProxy:
    """Coarse stand-ins used ONLY when the Day 35 / Day 36 score is missing.
    They are labelled "proxy" in the report and carry a lower reliability, which
    lowers their weight in the aggregate and widens the margin.

      communication = 100 * (0.30 filler + 0.25 sentence-length fit + 0.25 vocabulary + 0.20 connectors)
      confidence    = 100 * clamp(0.75 - 0.05 hedges/100w - 0.08 pauses/100w + 0.04 certainty/100w)"""

    @staticmethod
    def communication(text):
        ws = words(text)
        n = len(ws)
        if n == 0:
            return None, 0.0
        per100 = lambda pat: len(re.findall(pat, text, re.I)) / n * 100
        filler = clamp(1 - max(0.0, per100(FILLERS) - 1) / 8)
        sents = [s for s in re.split(r"[.!?]+", text) if words(s)]
        mean_len = n / max(1, len(sents))
        fit = 1.0 if 8 <= mean_len <= 25 else clamp(1 - (abs(mean_len - (8 if mean_len < 8 else 25))) / 20)
        low = [w.lower() for w in ws]
        win = min(20, n)
        mattr = statistics.fmean(len(set(low[i:i + win])) / win for i in range(n - win + 1))
        vocab = clamp((mattr - 0.5) / 0.35)
        struct = sat(len(re.findall(CONNECTORS, text, re.I)), 2)
        score = 100 * (0.30 * filler + 0.25 * fit + 0.25 * vocab + 0.20 * struct)
        return round(score, 1), round(PROXY_RELIABILITY["communication"] * min(1.0, n / 40), 2)

    @staticmethod
    def confidence(text):
        n = len(words(text))
        if n == 0:
            return None, 0.0
        per100 = lambda pat: len(re.findall(pat, text, re.I)) / n * 100
        raw = 0.75 - 0.05 * per100(HEDGES) - 0.08 * per100(r"\[pause") + 0.04 * per100(CERTAINTY)
        return round(100 * clamp(raw), 1), round(PROXY_RELIABILITY["confidence"] * min(1.0, n / 40), 2)


class ConsistencyAnalyzer:
    """Consistency = does the candidate hold together across the interview?

        factual   = 100 - 40 * conflicts   between repeated facts (years of experience,
                    notice period, relocation, graduation year) stated in different answers
        profile   = 100 - 40 * mismatches  between stated facts and the resume profile
        stability = 100 * (1 - sd(relevance of primary answers) / 40)   (needs >= 3)
        consistency = weighted mean of the parts that are assessable
    A conflict is a question to clarify in the next round, never proof of dishonesty."""

    PATTERNS = {
        "experience_years": [
            (rf"\b{NUM}\s*(?:\+\s*)?(?:years?|yrs?)(?:\s+of)?\s+(?:\w+\s+){{0,2}}experience\b", "num"),
            (rf"\b(?:working|worked|been working)\s+(?:\w+\s+){{0,3}}for\s+(?:about\s+|around\s+|nearly\s+)?{NUM}\s+years?\b", "num"),
        ],
        "notice_period_days": [
            (rf"\bnotice period\s+(?:is|of)\s+(?:about\s+)?{NUM}\s+(day|week|month)s?\b", "dur"),
            (rf"\b(?:can|could|will be able to)\s+(?:join|start)\s+(?:in|within|after)\s+{NUM}\s+(day|week|month)s?\b", "dur"),
            (r"\b(?:can|could)\s+(?:join|start)\s+(immediately)\b", "zero"),
        ],
        "willing_to_relocate": [
            (r"\b(?:not|n't|never)\s+(?:be\s+)?(?:willing|able|open|keen)\s+to\s+relocate\b|\bprefer not to relocate\b|\bcannot relocate\b", "no"),
            (r"\b(?:willing|happy|open|ready|glad)\s+to\s+relocate\b", "yes"),
        ],
        "graduation_year": [
            (r"\bgraduat\w*\s+(?:\w+\s+){0,4}in\s+((?:19|20)\d\d)\b", "num"),
        ],
    }

    def __init__(self):
        self.patterns = {k: [(re.compile(p, re.I), kind) for p, kind in v]
                         for k, v in self.PATTERNS.items()}

    def extract(self, responses):
        claims = []
        for r in responses:
            for slot, pats in self.patterns.items():
                for pat, kind in pats:
                    m = pat.search(r.text)
                    if not m:
                        continue
                    if kind == "num":
                        val = _num(m.group(1))
                    elif kind == "dur":
                        val = _num(m.group(1)) * UNIT_DAYS[m.group(2).lower()]
                    elif kind == "zero":
                        val = 0.0
                    else:
                        val = kind == "yes"
                    claims.append({"slot": slot, "value": val, "response": r.id,
                                   "evidence": _snippet(r.text, m)})
                    break                        # first pattern per slot per answer
        return claims

    @staticmethod
    def _differs(slot, a, b):
        tol = FACT_SLOTS[slot][0]
        if isinstance(a, bool) or isinstance(b, bool):
            return a != b
        return abs(a - b) > tol

    def analyze(self, cand, relevance_by_id, subweights):
        claims = self.extract(cand.responses)
        by_slot = {}
        for c in claims:
            by_slot.setdefault(c["slot"], []).append(c)
        conflicts, repeated = [], 0
        for slot, cs in by_slot.items():
            if len(cs) < 2:
                continue
            repeated += 1
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    if self._differs(slot, cs[i]["value"], cs[j]["value"]):
                        conflicts.append({"slot": slot, "label": FACT_SLOTS[slot][1],
                                          "a": cs[i], "b": cs[j]})
        factual = None if repeated == 0 else max(0.0, 100 - CONFLICT_PENALTY * len(conflicts))

        mismatches, checked = [], 0
        for slot, cs in by_slot.items():
            if slot in cand.profile:
                checked += 1
                for c in cs:
                    if self._differs(slot, c["value"], cand.profile[slot]):
                        mismatches.append({"slot": slot, "label": FACT_SLOTS[slot][1],
                                           "stated": c, "resume_value": cand.profile[slot]})
                        break
        profile = None if checked == 0 else max(0.0, 100 - CONFLICT_PENALTY * len(mismatches))

        rel = [v for v in relevance_by_id.values() if v is not None]
        if len(rel) >= MIN_ANSWERS_FOR_STABILITY:
            sd = statistics.pstdev(rel)
            stability = round(100 * clamp(1 - sd / STABILITY_SD_SCALE), 1)
        else:
            sd, stability = None, None

        subs = {"factual": factual, "profile": profile, "stability": stability}
        avail = {k: v for k, v in subs.items() if v is not None}
        if not avail:
            return {"score": None, "reliability": 0.0, "subs": subs, "claims": claims,
                    "conflicts": [], "profile_mismatches": [], "relevance_sd": sd,
                    "notes": ["not enough repeated facts or answers to judge consistency"]}
        wsum = sum(subweights[k] for k in avail)
        score = sum(subweights[k] * v for k, v in avail.items()) / wsum
        notes = []
        if factual is None:
            notes.append("no fact was stated twice: factual consistency not assessable")
        if profile is None:
            notes.append("no resume facts to compare with" if not cand.profile
                         else "no stated fact overlaps the resume profile")
        return {"score": round(score, 1), "reliability": round(wsum, 2), "subs": subs,
                "claims": claims, "conflicts": conflicts, "profile_mismatches": mismatches,
                "relevance_sd": None if sd is None else round(sd, 1), "notes": notes}


# ==========================================================================
# 5. SCORING ENGINE
# ==========================================================================
@dataclass
class NormConfig:
    """Switchable length-normalisation layers (see module docstring)."""
    category_balance: bool = True        # average inside category, then weight categories
    followup_discount: bool = True       # follow-ups count at profile.followup_weight
    reliability_weighting: bool = True   # low-reliability signals count less
    length_fit: bool = True              # bounded length fit (naive: longer is better)
    shrinkage: bool = True               # short interviews pulled toward the prior

    @classmethod
    def naive(cls):
        return cls(False, False, False, False, False)

    def is_naive(self):
        return not any(asdict(self).values())


class HRScoringEngine:
    """Combine the four parameters into one explainable, length-normalised HR score.

    Per answer i and parameter p (relevance, communication, confidence):
        a_i  = (followup_weight / follow-ups on the same question if follow-up else 1)
               * reliability_ip       -> all probes on one question together weigh 0.5
        C_cp = sum(a_i * s_ip) / sum(a_i)            over answers i in category c
        P_p  = sum(g_c * C_cp) / sum(g_c)             g_c = category weight
    Consistency is an interview-level parameter (ConsistencyAnalyzer).
        raw   = sum(W_eff[p] * P_p)                   W_eff = effective_weights(...)
        n_eff = 1 / sum(share_i ** 2)                 Kish effective number of answers
        lam   = lambda_max * max(0, 1 - n_eff / n_target)
        final = (1 - lam) * raw + lam * prior
        margin90 = 1.645 * sqrt(sd^2 / n_eff + measurement^2 + coverage^2)
                   sd          = spread of answer composites pooled with a prior spread of 10
                                 (weight 2 answers), so a few similar answers do not claim precision
                   measurement = 6 * (1 - signal reliability)
                   coverage    = 8 * sqrt(share of the six core HR categories not asked), >= 2
    """

    def __init__(self, registry=None, profile=None, norm=None):
        self.registry = registry or WeightRegistry()
        self.forced = profile                  # a WeightProfile or None (select by role)
        self.norm = norm or NormConfig()
        self.relevance = RelevanceScorer()
        self.consistency = ConsistencyAnalyzer()

    # -- per-answer signals ----------------------------------------------------------
    def _answer_signals(self, cand, prof):
        rows = []
        by_id = {r.id: r for r in cand.responses}
        for r in cand.responses:
            parent = by_id.get(r.parent_id) if r.is_followup else None
            rel = self.relevance.score(r, prof.relevance_subweights, naive=not self.norm.length_fit,
                                       parent=None if self.norm.is_naive() else parent)
            row = {"id": r.id, "question": r.question, "question_type": r.question_type,
                   "is_followup": r.is_followup, "parent_id": r.parent_id,
                   "words": rel["words"], "relevance": rel, "sources": {}}
            for p, proxy in (("communication", SignalProxy.communication),
                             ("confidence", SignalProxy.confidence)):
                v = getattr(r, f"{p}_score")
                if v is not None:
                    row[p] = float(v)
                    row[f"{p}_reliability"] = float(getattr(r, f"{p}_reliability"))
                    row["sources"][p] = "Day 35 model" if p == "communication" else "Day 36 model"
                else:
                    s, rl = proxy(r.text)
                    row[p], row[f"{p}_reliability"] = s, rl
                    row["sources"][p] = "proxy"
            row["relevance_reliability"] = 1.0 if rel["score"] is not None else 0.0
            rows.append(row)
        return rows

    @staticmethod
    def _value(row, p):
        return row["relevance"]["score"] if p == "relevance" else row.get(p)

    def _aggregate(self, rows, p, prof):
        """Category-balanced, follow-up-discounted, reliability-weighted mean.
        Returns (score or None, {answer id: share of this parameter})."""
        items = []
        thread = {}
        for row in rows:
            if row["is_followup"]:
                key = row["parent_id"] or row["id"]
                thread[key] = thread.get(key, 0) + 1
        for row in rows:
            v = self._value(row, p)
            if v is None:
                continue
            a = 1.0
            if self.norm.followup_discount and row["is_followup"]:
                a *= prof.followup_weight / thread[row["parent_id"] or row["id"]]
            if self.norm.reliability_weighting:
                a *= row[f"{p}_reliability"]
            if a > 0:
                items.append((row, v, a))
        if not items:
            return None, {}
        if not self.norm.category_balance:
            tot = sum(a for _, _, a in items)
            return (sum(v * a for _, v, a in items) / tot,
                    {row["id"]: a / tot for row, _, a in items})
        cats = {}
        for row, v, a in items:
            cats.setdefault(row["question_type"], []).append((row, v, a))
        g = {c: prof.category_weights.get(c, 1.0) for c in cats}
        gtot = sum(g.values())
        if gtot <= 0:
            g = {c: 1.0 for c in cats}
            gtot = len(cats)
        score, shares = 0.0, {}
        for c, its in cats.items():
            atot = sum(a for _, _, a in its)
            score += g[c] / gtot * sum(v * a for _, v, a in its) / atot
            for row, _, a in its:
                shares[row["id"]] = g[c] / gtot * a / atot
        return score, shares

    def profile_for(self, cand):
        if self.forced is not None:
            return self.forced, "forced by caller"
        return self.registry.select_for(cand.role)

    def score_candidate(self, cand):
        prof, why = self.profile_for(cand)
        rows = self._answer_signals(cand, prof)
        params, shares = {}, {}
        for p in ("relevance", "communication", "confidence"):
            s, sh = self._aggregate(rows, p, prof)
            params[p] = None if s is None else round(s, 1)
            shares[p] = sh
        rel_by_id = {row["id"]: row["relevance"]["score"] for row in rows
                     if not (row["is_followup"] and self.norm.followup_discount)}
        cons = self.consistency.analyze(cand, rel_by_id, prof.consistency_subweights)
        params["consistency"] = cons["score"]

        available = [p for p in PARAMETERS if params[p] is not None]
        w_eff = effective_weights(prof.weights, available)
        if not w_eff:
            return self._not_assessable(cand, prof, why, rows)
        raw = sum(w_eff[p] * params[p] for p in available)

        # per-answer composite (the three per-answer parameters, same effective ratios)
        ans_params = [p for p in ("relevance", "communication", "confidence") if p in w_eff]
        wa = sum(w_eff[p] for p in ans_params)
        for row in rows:
            vals = {p: self._value(row, p) for p in ans_params if self._value(row, p) is not None}
            ws = sum(w_eff[p] for p in vals)
            row["composite"] = round(sum(w_eff[p] * v for p, v in vals.items()) / ws, 1) if ws else None
            row["share"] = round(sum(w_eff[p] / wa * shares[p].get(row["id"], 0.0)
                                     for p in ans_params), 4)

        share_list = [row["share"] for row in rows if row["share"] > 0]
        n_eff = 1.0 / sum(s * s for s in share_list) if share_list else 0.0
        sh = prof.shrinkage
        lam = (sh["lambda_max"] * max(0.0, 1 - n_eff / sh["n_target"])) if self.norm.shrinkage else 0.0
        final = (1 - lam) * raw + lam * sh["prior"]

        comps = [(row["composite"], row["share"]) for row in rows if row["composite"] is not None and row["share"] > 0]
        tot = sum(s for _, s in comps)
        mu = sum(c * s for c, s in comps) / tot
        sd_obs = math.sqrt(sum(s * (c - mu) ** 2 for c, s in comps) / tot) if len(comps) > 1 else 0.0
        k = len(comps)                            # pool with a prior spread (few answers -> prior)
        sd = math.sqrt((k * sd_obs ** 2 + PRIOR_SD_WEIGHT * PRIOR_ANSWER_SD ** 2) / (k + PRIOR_SD_WEIGHT))
        rel_means = {}
        for p in ans_params:
            rel_means[p] = sum(shares[p].get(row["id"], 0) * row[f"{p}_reliability"] for row in rows)
        if "consistency" in w_eff:
            rel_means["consistency"] = cons["reliability"]
        signal_rel = sum(w_eff[p] * rel_means[p] for p in w_eff)
        measurement = MEASUREMENT_SCALE * (1 - signal_rel)
        answered = {row["question_type"] for row in rows}
        missing_frac = sum(c not in answered for c in HR_CORE_CATEGORIES) / len(HR_CORE_CATEGORIES)
        coverage = COVERAGE_SCALE * math.sqrt(missing_frac)
        margin = max(MARGIN_FLOOR, Z90 * math.sqrt(sd ** 2 / max(n_eff, 1.0) + measurement ** 2
                                                   + coverage ** 2))
        evidence_rel = round(min(1.0, n_eff / sh["n_target"]) * signal_rel, 2)

        return self._build_report(cand, prof, why, rows, params, w_eff, cons, raw, final, lam,
                                  n_eff, margin, evidence_rel, signal_rel, shares)

    def _not_assessable(self, cand, prof, why, rows):
        return {"schema": REPORT_SCHEMA_ID, "candidate": cand.candidate, "label": cand.label,
                "hr_score": None, "band": "Not assessable",
                "recommendation": {"decision": "Human review", "reasons": ["no scoreable answers"]},
                "weight_profile": {"name": prof.name, "fingerprint": prof.fingerprint(),
                                   "selected_by": why}, "questions": []}

    # -- explanation -------------------------------------------------------------------
    def _build_report(self, cand, prof, why, rows, params, w_eff, cons, raw, final, lam,
                      n_eff, margin, evidence_rel, signal_rel, shares):
        final_r = round(final, 1)
        band = prof.band(final)
        breakdown = []
        for p in PARAMETERS:
            s = params[p]
            e = w_eff.get(p, 0.0)
            srcs = sorted({row["sources"].get(p, "engine") for row in rows}) if p in ("communication", "confidence") else ["engine"]
            breakdown.append({
                "parameter": p, "label": PARAM_LABELS[p], "score": s,
                "configured_weight": prof.weights[p], "effective_weight": round(e, 4),
                "points": None if s is None else round((1 - lam) * e * s, 2),
                "vs_neutral": None if s is None else round((1 - lam) * e * (s - NEUTRAL_REFERENCE), 2),
                "band": None if s is None else prof.band(s), "source": srcs,
                "assessable": s is not None})
        prior_points = round(lam * prof.shrinkage["prior"], 2)

        questions = []
        for row in rows:
            rel = row["relevance"]
            questions.append({
                "id": row["id"], "question": row["question"], "question_type": row["question_type"],
                "is_followup": row["is_followup"], "parent_id": row["parent_id"], "words": row["words"],
                "relevance": rel["score"], "relevance_parts": rel.get("subs"),
                "elements_found": rel.get("elements_found", []),
                "elements_missing": rel.get("elements_missing", []),
                "communication": row["communication"], "communication_source": row["sources"]["communication"],
                "confidence": row["confidence"], "confidence_source": row["sources"]["confidence"],
                "answer_score": row["composite"], "influence": round(row["share"], 3),
                "notes": rel.get("notes", [])})

        # improvement levers: each missing element, points it would add (approximate)
        levers = []
        if "relevance" in w_eff:
            for row in rows:
                miss = row["relevance"].get("elements_missing", [])
                n_el = len(miss) + len(row["relevance"].get("elements_found", []))
                if not miss or row["relevance"].get("evasive"):
                    continue
                gain = ((1 - lam) * w_eff["relevance"] * shares["relevance"].get(row["id"], 0)
                        * prof.relevance_subweights["elements"] * 100 / n_el)
                for el in miss:
                    levers.append({"question": row["id"], "element": el, "points": round(gain, 2)})
        levers.sort(key=lambda x: -x["points"])

        strengths, development, flags = [], [], []
        for b in breakdown:
            if b["score"] is None:
                continue
            if b["score"] >= 75:
                strengths.append(f"{b['label']} {b['score']:.0f}/100")
            elif b["score"] < 55:
                development.append(f"{b['label']} {b['score']:.0f}/100")
        best = max((q for q in questions if q["relevance"] is not None), key=lambda q: q["relevance"])
        if best["relevance"] >= 75:
            strengths.append(f"Best answer {best['id']} ({best['question_type'].replace('_', ' ')}): "
                             f"relevance {best['relevance']:.0f}, covered {', '.join(best['elements_found'])}")
        for q in questions:
            if q["relevance"] is not None and q["relevance"] < 50 and not q["is_followup"]:
                development.append(f"{q['id']} ({q['question_type'].replace('_', ' ')}) relevance "
                                   f"{q['relevance']:.0f}: missing {', '.join(q['elements_missing']) or 'focus'}")
        for c in cons["conflicts"]:
            flags.append(f"Clarify {c['label']}: {c['a']['response']} says {self._fmt(c['a']['value'])}, "
                         f"{c['b']['response']} says {self._fmt(c['b']['value'])}")
        for m in cons["profile_mismatches"]:
            flags.append(f"Clarify {m['label']}: stated {self._fmt(m['stated']['value'])} in "
                         f"{m['stated']['response']}, resume says {self._fmt(m['resume_value'])}")
        evasive = [q["id"] for q in questions if "evasive answer: relevance capped at 25" in q["notes"]]
        if evasive:
            flags.append(f"Evasive answer(s): {', '.join(evasive)}")
        proxies = sorted({f"{p} ({q['id']})" for q in questions for p in ("communication", "confidence")
                          if q[f"{p}_source"] == "proxy"})
        if proxies:
            flags.append(f"Proxy signals used for {len(proxies)} value(s): upstream Day 35/36 scores missing")
        answered = sorted({row["question_type"] for row in rows})
        missing_cats = [c for c in HR_CORE_CATEGORIES if c not in answered]
        if evidence_rel < prof.decision["min_reliability"]:
            flags.append(f"Evidence reliability {evidence_rel:.2f} is below "
                         f"{prof.decision['min_reliability']:.2f}: extend the interview or review")

        # decision support
        d = prof.decision
        floor = d.get("parameter_floor", 0)
        below = [b["label"] for b in breakdown if b["score"] is not None and b["score"] < floor]
        thin = evidence_rel < d["min_reliability"]
        if final >= d["advance_at"] and not below and not thin:
            decision = "Advance"
        elif final >= d["review_at"]:
            decision = "Human review"
        else:
            decision = "Hold - human decision"
        reasons = [f"HR score {final_r} ({band}); advance at {d['advance_at']}, review at {d['review_at']}"]
        if below:
            reasons.append(f"{', '.join(below)} below the floor of {floor}: a strong parameter "
                           f"cannot compensate, so the candidate is not auto-advanced")
            flags.append(f"{', '.join(below)} below floor {floor}")
        if thin and final >= d["advance_at"]:
            reasons.append(f"evidence reliability {evidence_rel:.2f} < {d['min_reliability']:.2f}: "
                           f"too little evidence to auto-advance")
        lo_b, hi_b = final - margin, final + margin
        crosses = [t for t in (d["advance_at"], d["review_at"]) if lo_b < t < hi_b]
        if crosses:
            reasons.append(f"threshold {crosses[0]} lies inside the +/-{margin:.1f} margin")
        human_review = bool(flags or crosses) or decision != "Advance"

        norm_notes = []
        if self.norm.is_naive():
            norm_notes.append("NAIVE BASELINE: all normalisation layers off")
        else:
            n_follow = sum(1 for row in rows if row["is_followup"])
            if n_follow and self.norm.followup_discount:
                norm_notes.append(f"{n_follow} follow-up answer(s): all follow-ups on one question share "
                                  f"weight {prof.followup_weight}")
            cat_counts = {}
            for row in rows:
                cat_counts[row["question_type"]] = cat_counts.get(row["question_type"], 0) + 1
            multi = {c: k for c, k in cat_counts.items() if k > 1}
            if multi and self.norm.category_balance:
                norm_notes.append("category-balanced: " + ", ".join(
                    f"{k} answers on {c.replace('_', ' ')} count as one category" for c, k in multi.items()))
            if lam >= 0.02:
                norm_notes.append(f"short interview: n_eff {n_eff:.1f} < {prof.shrinkage['n_target']:.0f}, "
                                  f"{lam * 100:.0f}% pulled toward prior {prof.shrinkage['prior']:.0f} "
                                  f"(raw {raw:.1f} -> {final:.1f})")
            if not self.norm.length_fit:
                norm_notes.append("length fit off: longer answers score higher")
        total_words = sum(row["words"] for row in rows)

        return {
            "schema": REPORT_SCHEMA_ID,
            "engine_version": VERSION,
            "candidate": cand.candidate,
            "label": cand.label,
            "role": cand.role,
            "hr_score": final_r,
            "band": band,
            "margin_90": round(margin, 1),
            "score_range_90": [round(max(0, lo_b), 1), round(min(100, hi_b), 1)],
            "recommendation": {"decision": decision, "human_review_required": human_review,
                               "reasons": reasons, "note": "Decision support only; a person decides."},
            "weight_profile": {"name": prof.name, "lineage": prof.lineage,
                               "fingerprint": prof.fingerprint(), "selected_by": why,
                               "weights": prof.weights,
                               "effective_weights": {k: round(v, 4) for k, v in w_eff.items()},
                               "redistributed": [p for p in PARAMETERS if p not in w_eff]},
            "breakdown": breakdown,
            "score_composition": {"raw_weighted_score": round(raw, 1),
                                  "shrinkage_lambda": round(lam, 3),
                                  "prior_points": prior_points,
                                  "parameter_points": round(sum(b["points"] or 0 for b in breakdown), 2),
                                  "formula": "hr_score = (1 - lambda) * sum(W_eff * P) + lambda * prior"},
            "consistency_detail": {"subs": cons["subs"], "claims": cons["claims"],
                                   "conflicts": cons["conflicts"],
                                   "profile_mismatches": cons["profile_mismatches"],
                                   "relevance_sd": cons["relevance_sd"], "notes": cons["notes"]},
            "evidence": {"answers": len(rows), "follow_ups": sum(r["is_followup"] for r in rows),
                         "effective_answers": round(n_eff, 2), "total_words": total_words,
                         "categories_covered": answered, "core_categories_missing": missing_cats,
                         "signal_reliability": round(signal_rel, 2),
                         "evidence_reliability": evidence_rel},
            "normalization": {"layers": asdict(self.norm), "notes": norm_notes},
            "questions": questions,
            "strengths": strengths,
            "development_areas": development,
            "improvement_levers": levers[:5],
            "flags": flags,
        }

    @staticmethod
    def _fmt(v):
        if isinstance(v, bool):
            return "yes" if v else "no"
        return f"{v:g}"

    def score_all(self, cands):
        return [self.score_candidate(c) for c in cands]


# ==========================================================================
# 6. CANDIDATE HR SCORE REPORT FORMAT
# ==========================================================================
REPORT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": REPORT_SCHEMA_ID,
    "title": "Candidate HR score report",
    "type": "object",
    "required": ["schema", "candidate", "hr_score", "band", "margin_90", "recommendation",
                 "weight_profile", "breakdown", "evidence", "questions", "flags"],
    "properties": {
        "schema": {"const": REPORT_SCHEMA_ID},
        "engine_version": {"type": "string"},
        "candidate": {"type": "string", "description": "Pseudonymous candidate id - no name or demographics"},
        "hr_score": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
        "band": {"type": "string", "enum": ["Strong", "Good", "Borderline", "Weak", "Not assessable"]},
        "margin_90": {"type": "number", "description": "+/- points, 90% interval"},
        "score_range_90": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "recommendation": {"type": "object", "required": ["decision", "human_review_required", "reasons"],
                           "properties": {"decision": {"enum": ["Advance", "Human review", "Hold - human decision"]},
                                          "human_review_required": {"type": "boolean"},
                                          "reasons": {"type": "array", "items": {"type": "string"}}}},
        "weight_profile": {"type": "object", "required": ["name", "fingerprint", "effective_weights"],
                           "description": "Which weights produced this score (fingerprint = sha256 prefix)"},
        "breakdown": {"type": "array", "description": "One row per parameter: score x effective weight = points",
                      "items": {"type": "object",
                                "required": ["parameter", "score", "effective_weight", "points"]}},
        "score_composition": {"type": "object", "description": "raw weighted score, shrinkage, prior points"},
        "consistency_detail": {"type": "object"},
        "evidence": {"type": "object", "required": ["answers", "effective_answers", "evidence_reliability"]},
        "normalization": {"type": "object"},
        "questions": {"type": "array", "description": "Per-answer breakdown",
                      "items": {"type": "object", "required": ["id", "relevance", "communication",
                                                               "confidence", "influence"]}},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "development_areas": {"type": "array", "items": {"type": "string"}},
        "improvement_levers": {"type": "array"},
        "flags": {"type": "array", "items": {"type": "string"},
                  "description": "Items a person must look at before relying on the score"},
    },
}


def check_report(rep):
    """Light structural check of a report against REPORT_SCHEMA (no external library)."""
    problems = [f"missing '{k}'" for k in REPORT_SCHEMA["required"] if k not in rep]
    if rep.get("hr_score") is not None:
        if not 0 <= rep["hr_score"] <= 100:
            problems.append("hr_score out of range")
        pts = sum(b["points"] or 0 for b in rep["breakdown"]) + rep["score_composition"]["prior_points"]
        if abs(pts - rep["hr_score"]) > 0.15:
            problems.append(f"points {pts:.2f} do not add up to hr_score {rep['hr_score']}")
        if abs(sum(rep["weight_profile"]["effective_weights"].values()) - 1) > 1e-3:
            problems.append("effective weights do not sum to 1")
    return problems


def _bar(v, width=20):
    if v is None:
        return "." * width
    k = int(round(v / 100 * width))
    return "#" * k + "." * (width - k)


def render_text(rep, width=92):
    """Human-readable form of the report (same content as the JSON)."""
    L = []
    line = "=" * width
    L.append(line)
    L.append(f" CANDIDATE HR SCORE REPORT   {rep['candidate']}   {rep.get('label', '')}".rstrip())
    L.append(line)
    if rep["hr_score"] is None:
        L.append(" Not assessable: " + "; ".join(rep["recommendation"]["reasons"]))
        return "\n".join(L)
    wp = rep["weight_profile"]
    rec = rep["recommendation"]
    L.append(f" HR score      {rep['hr_score']:5.1f} / 100   +/-{rep['margin_90']:.1f} (90%)   "
             f"band: {rep['band']}")
    L.append(f" Decision      {rec['decision']}" + ("   [human review required]" if rec["human_review_required"] else ""))
    L.append(f" Weights       profile '{wp['name']}' ({wp['selected_by']})  fingerprint {wp['fingerprint']}")
    ev = rep["evidence"]
    L.append(f" Evidence      {ev['answers']} answers ({ev['follow_ups']} follow-ups), effective "
             f"{ev['effective_answers']:.1f}, reliability {ev['evidence_reliability']:.2f}")
    L.append("-" * width)
    L.append(f" {'Parameter':<18}{'Score':>7}  {'':20}{'Weight':>8}{'Eff.':>7}{'Points':>8}{'vs 60':>8}  Source")
    for b in rep["breakdown"]:
        if b["score"] is None:
            L.append(f" {b['label']:<18}{'n/a':>7}  {_bar(None)}{b['configured_weight']:>8.2f}{'-':>7}"
                     f"{'-':>8}{'-':>8}  weight redistributed")
            continue
        L.append(f" {b['label']:<18}{b['score']:>7.1f}  {_bar(b['score'])}{b['configured_weight']:>8.2f}"
                 f"{b['effective_weight']:>7.2f}{b['points']:>8.1f}{b['vs_neutral']:>+8.1f}  {', '.join(b['source'])}")
    sc = rep["score_composition"]
    if sc["shrinkage_lambda"] > 0:
        L.append(f" {'Prior (short int.)':<18}{'':>7}  {'':20}{'':>8}{sc['shrinkage_lambda']:>7.2f}"
                 f"{sc['prior_points']:>8.1f}")
    L.append(f" {'TOTAL':<18}{rep['hr_score']:>7.1f}  {_bar(rep['hr_score'])}")
    L.append("-" * width)
    L.append(f" {'Q':<5}{'Type':<24}{'Words':>6}{'Relev.':>8}{'Comm.':>7}{'Conf.':>7}{'Answer':>8}{'Infl.':>7}  Missing elements")
    for q in rep["questions"]:
        tag = q["id"] + ("*" if q["is_followup"] else "")
        miss = ", ".join(q["elements_missing"]) or "-"
        f = lambda v: f"{v:.0f}" if v is not None else "n/a"
        L.append(f" {tag:<5}{q['question_type'][:23]:<24}{q['words']:>6}{f(q['relevance']):>8}"
                 f"{f(q['communication']):>7}{f(q['confidence']):>7}{f(q['answer_score']):>8}"
                 f"{q['influence'] * 100:>6.0f}%  {miss[:40]}")
    L.append("   * follow-up answer    Infl. = share of the answer-level score this answer carries")
    for title, items in (("Strengths", rep["strengths"]), ("Development areas", rep["development_areas"]),
                         ("Flags for the interviewer", rep["flags"]),
                         ("Normalisation applied", rep["normalization"]["notes"])):
        if items:
            L.append(f" {title}:")
            for it in items:
                L.extend(textwrap.wrap(it, width - 6, initial_indent="   - ", subsequent_indent="     "))
    if rep["improvement_levers"]:
        L.append(" What would move the score (approx.):")
        for lv in rep["improvement_levers"][:3]:
            L.append(f"   - {lv['question']}: cover '{lv['element']}'  (+{lv['points']:.1f})")
    L.append(" Recommendation: " + "; ".join(rec["reasons"]) + ". " + rec["note"])
    L.append(line)
    return "\n".join(L)


# ==========================================================================
# 7. ANALYSIS: sensitivity, profile comparison, length invariance, audit
# ==========================================================================
def sensitivity(registry, cand, profile, step=0.05):
    """Move each parameter weight by +/- step (others rescaled proportionally so the
    total stays 1) and report the change in the HR score."""
    base = HRScoringEngine(registry, profile).score_candidate(cand)["hr_score"]
    out = []
    for p in PARAMETERS:
        row = {"parameter": p, "base": base}
        for sign, key in ((-1, "minus"), (1, "plus")):
            w = dict(profile.weights)
            new = clamp(w[p] + sign * step)
            rest = 1 - w[p]
            w = {k: (new if k == p else v * (1 - new) / rest) for k, v in w.items()}
            s = HRScoringEngine(registry, profile.with_weights(w)).score_candidate(cand)["hr_score"]
            row[key] = round(s - base, 2)
        out.append(row)
    return out


def kendall_tau(a, b):
    n, s = len(a), 0
    pos_b = {x: i for i, x in enumerate(b)}
    for i in range(n):
        for j in range(i + 1, n):
            s += 1 if (pos_b[a[i]] < pos_b[a[j]]) else -1
    return s / (n * (n - 1) / 2) if n > 1 else 1.0


def profile_comparison(registry, cands):
    """Score every candidate under every profile; rank agreement vs 'default'."""
    table = {}
    for name in registry.names():
        eng = HRScoringEngine(registry, registry.get(name))
        table[name] = {c.candidate: eng.score_candidate(c)["hr_score"] for c in cands}
    ranks = {n: sorted(t, key=lambda k: -t[k]) for n, t in table.items()}
    ref = ranks[registry.default_name]
    return {"scores": table, "ranking": ranks,
            "kendall_tau_vs_default": {n: round(kendall_tau(ref, r), 3) for n, r in ranks.items()}}


def length_invariance(registry, cand, sizes=None):
    """Score the first k answers of one long interview for several k.
    A length-robust engine keeps every truncated score within its own margin of
    the full-interview score, with the margin narrowing as k grows."""
    n = len(cand.responses)
    sizes = sizes or list(range(3, n + 1))
    full = HRScoringEngine(registry).score_candidate(cand)
    full_naive = HRScoringEngine(registry, norm=NormConfig.naive()).score_candidate(cand)
    rows = []
    for k in sizes:
        sub = Candidate(cand.candidate, cand.responses[:k], cand.label, cand.role, cand.profile)
        r = HRScoringEngine(registry).score_candidate(sub)
        rn = HRScoringEngine(registry, norm=NormConfig.naive()).score_candidate(sub)
        rows.append({"answers": k, "score": r["hr_score"], "margin_90": r["margin_90"],
                     "raw": r["score_composition"]["raw_weighted_score"],
                     "lambda": r["score_composition"]["shrinkage_lambda"],
                     "effective_answers": r["evidence"]["effective_answers"],
                     "naive_score": rn["hr_score"],
                     "within_margin_of_full": abs(r["hr_score"] - full["hr_score"]) <= r["margin_90"]})
    return {"candidate": cand.candidate, "full_score": full["hr_score"],
            "full_naive_score": full_naive["hr_score"], "rows": rows}


def _variant(cand, cid, responses, label):
    return Candidate(cid, responses, label, cand.role, cand.profile)


def counterfactual_audit(registry, base):
    """Pairs that should score the same (same skill, different interview shape).
    gap = score_b - score_a, for the naive baseline and the normalised engine."""
    R = base.responses
    pairs = []

    # A. verbose vs concise: each answer followed by a restatement of itself
    verbose = []
    for r in R:
        first = re.split(r"(?<=[.!?])\s+", r.text.strip())[0]
        pad = (f" So, to put that another way, {first[0].lower() + first[1:]} "
               f"That is really the main point I wanted to make here, and I hope it is clear.")
        verbose.append(Response(**{**asdict(r), "text": r.text + pad}))
    pairs.append(("Concise vs verbose", "Each answer restated at the end (+~35 words, no new content)",
                  base, _variant(base, base.candidate + "-V", verbose, "verbose")))

    # B. follow-up heavy: the interviewer asked three extra probes on one topic
    extra = [Response(id=f"F{i}", question="Can you say a bit more about that?",
                      question_type="teamwork_culture_fit", is_followup=True, parent_id=R[2].id,
                      text=t, expected_elements=[el], communication_score=86, confidence_score=82)
             for i, (el, t) in enumerate([
                 ("own action", "I asked each of them to bring two examples where the other baseline failed, "
                                "and I set up the comparison on last quarter's data myself."),
                 ("result", "As a result the blended baseline cut the forecast error by about 8 percent and "
                            "the dashboard was delivered on time."),
                 ("reflection or value", "It taught me to write down assumptions at the start, and I value "
                                         "that habit more than winning the argument.")], 1)]
    fh = list(R[:3]) + extra + list(R[3:])
    pairs.append(("Few vs many follow-ups", "Same answers + 3 short follow-ups the interviewer chose to ask",
                  base, _variant(base, base.candidate + "-F", fh, "follow-up heavy")))

    # C. category-heavy plan: the interview plan repeats the candidate's weakest topic
    weakest = min(R, key=lambda r: RelevanceScorer().score(
        r, registry.get("default").relevance_subweights)["score"] or 100)
    reps = [Response(**{**asdict(weakest), "id": f"{weakest.id}r{i}"}) for i in range(1, 4)]
    pairs.append(("Balanced vs topic-heavy plan",
                  f"Interview plan asks about '{weakest.question_type.replace('_', ' ')}' three more times",
                  base, _variant(base, base.candidate + "-C", list(R) + reps, "topic-heavy")))

    out = []
    for name, factor, a, b in pairs:
        res = {"pair": name, "factor": factor}
        for key, norm in (("naive", NormConfig.naive()), ("normalized", NormConfig())):
            eng = HRScoringEngine(registry, norm=norm)
            sa, sb = eng.score_candidate(a)["hr_score"], eng.score_candidate(b)["hr_score"]
            res[key] = {"score_a": sa, "score_b": sb, "gap": round(sb - sa, 1)}
        out.append(res)
    return {"base_candidate": base.candidate, "pairs": out,
            "mean_abs_gap_naive": round(statistics.fmean(abs(p["naive"]["gap"]) for p in out), 2),
            "mean_abs_gap_normalized": round(statistics.fmean(abs(p["normalized"]["gap"]) for p in out), 2)}


# ==========================================================================
# 8. DEMO DATA  (synthetic; no real candidate)
# ==========================================================================
def _r(i, qt, q, text, comm=None, conf=None, fu=False, parent=None, crel=1.0, frel=1.0, ee=None):
    d = {"id": i, "question_type": qt, "question": q, "text": text, "is_followup": fu,
         "parent_id": parent}
    if ee:
        d["expected_elements"] = ee
    if comm is not None:
        d["communication_score"], d["communication_reliability"] = comm, crel
    if conf is not None:
        d["confidence_score"], d["confidence_reliability"] = conf, frel
    return d


Q = {
    "self_introduction": "Please introduce yourself.",
    "career_journey": "Walk us through your career journey so far.",
    "strengths_weaknesses": "What are your key strengths and one weakness you are working on?",
    "teamwork_culture_fit": "Tell us about a time you resolved a disagreement in your team.",
    "career_goals": "Where do you see your career in the next five years?",
    "availability_commitment": "What is your notice period, and are you open to relocating?",
    "technical": "How would you explain database indexing to a new colleague?",
}

DEMO = [
    {"candidate": "CAND-3701", "label": "Strong, well-rounded",
     "role": {"title": "Business Analyst", "level": "experienced", "type": "non_technical"},
     "profile": {"experience_years": 4, "notice_period_days": 30, "willing_to_relocate": True},
     "responses": [
         _r("Q1", "self_introduction", Q["self_introduction"],
            "I am currently a business analyst at a "
            "retail analytics firm, where I have four years of experience turning sales data into decisions. I "
            "graduated in commerce and later took a certificate in data analytics. My key skill is translating "
            "what managers ask for into clear, measurable requirements. I am interested in this role because your "
            "team works on hiring analytics, which is exactly where I want to apply that skill next.", 88, 84),
         _r("Q2", "career_journey", Q["career_journey"],
            "I started as a sales coordinator in 2020, and after that I moved into the analytics team because I "
            "kept building reports that other teams relied on. In 2022 I was promoted to business analyst and took "
            "on responsibility for the weekly forecasting pack for 40 stores. I learned SQL and Power BI on the job "
            "and later mentored two new analysts. That is why I am now looking for a role with a bigger analytics "
            "scope, which led me to apply here.", 86, 82),
         _r("Q3", "teamwork_culture_fit", Q["teamwork_culture_fit"],
            "During a pricing project, our data engineer and our category manager disagreed about which sales "
            "baseline to use, and the dashboard launch was blocked. I set up a short meeting, asked each of them to "
            "show the cases where the other baseline failed, and I proposed testing both on last quarter's data. "
            "As a result we agreed on a blended baseline and delivered the dashboard on time. It taught me that most "
            "disagreements are really about unstated assumptions, and since then I write those down at the start.",
            90, 86),
         _r("Q4", "strengths_weaknesses", Q["strengths_weaknesses"],
            "My strength is structured problem solving. For example, last quarter I broke a vague question about "
            "falling repeat purchases into four testable hypotheses and we found the cause in a week. A weakness is "
            "that I tend to over-polish reports before sharing them. I am working on it by sharing a rough draft "
            "early, and my manager's feedback is that reviews now happen two days sooner.", 87, 80),
         _r("Q5", "career_goals", Q["career_goals"],
            "In the next two years I want to own the analytics for one full business process end to end. In the "
            "long term, around five years, I would like to lead a small analytics team. My plan is to complete an "
            "advanced statistics course this year and to find a mentor in a senior analytics role. This role fits "
            "that plan because the team is small and the scope is broad.", 85, 83),
         _r("Q6", "availability_commitment", Q["availability_commitment"],
            "My notice period is 30 days, and I have already discussed a clean handover with my manager. I am "
            "willing to relocate to Bengaluru; my family is supportive. I am looking for a long-term role where I "
            "can grow with the team over several years.", 84, 88),
         _r("Q7", "teamwork_culture_fit", "How do you handle feedback you disagree with?",
            "I first make sure I understand it, so I ask for a specific example. Once a reviewer said my forecast "
            "slides were too dense. I disagreed at first, but I tested a simpler version with two store managers "
            "and they found it faster to use, so I changed the template. I value feedback most when I can test it "
            "rather than just argue about it.", 86, 81, ee=["situation", "own action", "reflection or value"]),
         _r("Q8", "self_introduction", "What would your current manager say about you?",
            "I think she would say I am reliable and calm under deadlines. She has put me on the forecasting pack "
            "for three years because it has never gone out late, and she often asks me to onboard new analysts.",
            84, 78, fu=True, parent="Q1", ee=["key skill or strength"]),
     ]},
    {"candidate": "CAND-3702", "label": "Strong content, nervous delivery",
     "role": {"title": "Software Engineer", "level": "fresher", "type": "technical"},
     "profile": {"graduation_year": 2026, "willing_to_relocate": True},
     "responses": [
         _r("Q1", "self_introduction", Q["self_introduction"],
            "Um, I am a final year computer science student and I graduated... sorry, I will graduate in 2026. I "
            "have built two projects, a library management app and a small recommendation engine in Python. I am "
            "good at breaking problems into steps and I, uh, I enjoy debugging. I applied to this position because "
            "I want to work on real products with a team.", 58, 42),
         _r("Q2", "strengths_weaknesses", Q["strengths_weaknesses"],
            "I think my strength is persistence. For example, in my final project the model kept overfitting and I "
            "tried five different fixes over two weeks until the validation accuracy went from 61% to 78%. My "
            "weakness is public speaking, I get nervous, as you can maybe tell. I have started presenting in our "
            "college tech club every month to practise, and it is slowly getting better.", 61, 40),
         _r("Q3", "teamwork_culture_fit", Q["teamwork_culture_fit"],
            "In our hackathon team, two members wanted different frameworks and we were losing time. I suggested we "
            "each build the login page in our framework for one hour and compare. Um, as a result we picked React "
            "because it was faster for us, and we finished in time and came second. I learned that a quick "
            "experiment ends an argument better than more talking.", 60, 45),
         _r("Q4", "career_goals", Q["career_goals"],
            "In the next two years I want to become a solid backend developer. Long term, maybe in five years, I "
            "hope to be a tech lead. My plan is to get the AWS certification and learn system design with a "
            "mentor. I think this role at your company fits because you work on scale problems.", 57, 44),
         _r("Q5", "technical", Q["technical"],
            "An index is a separate data structure, usually a B-tree, that lets the database find rows without "
            "scanning the whole table. In my project I used an index on the book ISBN column and search time went "
            "from about 2 seconds to 40 milliseconds. The downside is that every insert has to update the index, "
            "so you do not index every column, only the ones you filter on often.", 64, 52),
         _r("Q6", "availability_commitment", Q["availability_commitment"],
            "I can join immediately after my exams in May. I am willing to relocate, um, anywhere really. I want "
            "to stay and grow with one company for a long time.", 55, 47),
     ]},
    {"candidate": "CAND-3703", "label": "Fluent but off-topic",
     "role": {"title": "Customer Success Associate", "level": "experienced", "type": "customer_facing"},
     "profile": {"experience_years": 3},
     "responses": [
         _r("Q1", "self_introduction", Q["self_introduction"],
            "Thank you so much for having me today, it is genuinely a pleasure. I have always believed that "
            "people are the heart of every organisation, and I bring a lot of energy and positivity wherever I "
            "go. I love meeting new people and I think communication is the key to everything in life.", 86, 85),
         _r("Q2", "teamwork_culture_fit", Q["teamwork_culture_fit"],
            "Honestly, I get along with everyone, so disagreements are not really something I face. I believe "
            "a positive attitude solves most problems, and I always try to keep the atmosphere light and friendly. "
            "Everyone usually enjoys working with me because of that.", 84, 88),
         _r("Q3", "strengths_weaknesses", Q["strengths_weaknesses"],
            "My greatest strength is my passion. I am passionate about customers, about people and about growth. "
            "My weakness would be that I care too much and I work too hard, which I think many people would "
            "actually see as a strength in the end.", 85, 86),
         _r("Q4", "career_goals", Q["career_goals"],
            "I see myself being successful and happy, in a place where I can keep learning and make a difference. "
            "Success means different things to different people and I am open to wherever life takes me.", 83, 84),
         _r("Q5", "availability_commitment", Q["availability_commitment"],
            "I am flexible about most things, and I am sure we can work something out that suits everyone.", 82, 80),
     ]},
    {"candidate": "CAND-3704", "label": "Inconsistent facts",
     "role": {"title": "Operations Executive", "level": "experienced", "type": "non_technical"},
     "profile": {"experience_years": 2, "notice_period_days": 30},
     "responses": [
         _r("Q1", "self_introduction", Q["self_introduction"],
            "I am currently an operations executive at a logistics company and I have three years of experience "
            "in warehouse operations. I have a degree in business administration. My key strength is process "
            "improvement, and I am interested in this role because it covers the whole supply chain.", 76, 72),
         _r("Q2", "career_journey", Q["career_journey"],
            "I joined my current company as a trainee and after that I moved to the dispatch team because I wanted "
            "more responsibility. I have been working there for five years now, and I learned how to plan routes "
            "and manage vendors. That is why I now want a broader operations role.", 74, 70),
         _r("Q3", "teamwork_culture_fit", Q["teamwork_culture_fit"],
            "Our warehouse and transport teams disagreed about loading times. I organised a joint review of one "
            "week of data, and I suggested a shared loading schedule. As a result delays dropped by 20 percent, "
            "and I learned that shared data calms most arguments.", 75, 73),
         _r("Q4", "strengths_weaknesses", Q["strengths_weaknesses"],
            "My strength is being organised; for example I built the shift roster template the whole site uses. "
            "My weakness is delegation, I tend to do things myself. I am working on it by assigning one weekly "
            "report to a junior colleague.", 73, 69),
         _r("Q5", "availability_commitment", Q["availability_commitment"],
            "My notice period is 90 days, but I will try to negotiate it. I am not willing to relocate right now "
            "because of family, but I am happy with a hybrid arrangement.", 72, 66),
         _r("Q6", "availability_commitment", "When could you realistically start?",
            "I think I could join in 30 days if needed, maybe a little later.", 70, 55, fu=True, parent="Q5",
            ee=["start date or notice"]),
     ]},
    {"candidate": "CAND-3705", "label": "Short interview (3 answers)",
     "role": {"title": "HR Associate", "level": "fresher", "type": "non_technical"},
     "profile": {},
     "responses": [
         _r("Q1", "self_introduction", Q["self_introduction"],
            "I am a recent MBA graduate specialising in human resources. During my internship at a manufacturing "
            "company I ran the onboarding of 25 new joiners and redesigned their first-week schedule. I am good "
            "at organising people and paperwork, and I am interested in this role because it is a generalist HR "
            "role where I can learn every part of the function.", 82, 80),
         _r("Q2", "teamwork_culture_fit", Q["teamwork_culture_fit"],
            "In my internship, the plant supervisor and the training team disagreed about when new joiners should "
            "start safety training. I talked to both, and I proposed splitting it into a short first-day session "
            "and a longer one in week two. As a result both agreed and attendance improved. I learned to look for "
            "the need behind each position.", 84, 79),
         _r("Q3", "career_goals", Q["career_goals"],
            "In the next two years I want to become confident in every HR operation, from payroll to "
            "engagement. Long term I would like to be an HR business partner. My plan is to take a labour law "
            "certification and to learn from senior colleagues here.", 80, 78),
     ]},
    {"candidate": "CAND-3706", "label": "No upstream signals (proxy only)",
     "role": {"title": "Marketing Executive", "level": "experienced", "type": "non_technical"},
     "profile": {"experience_years": 2},
     "responses": [
         _r("Q1", "self_introduction", Q["self_introduction"],
            "I am currently a marketing executive at a consumer app startup with two years of experience in "
            "performance marketing. I have a degree in mass communication. I am, you know, basically good at "
            "running experiments on ads, and I am interested in this role because it is a bigger brand."),
         _r("Q2", "career_journey", Q["career_journey"],
            "I started as a social media intern in 2023 and then I joined full time because they liked my "
            "campaign results. I learned paid search and analytics, and I think now I want to grow into brand "
            "strategy, which is why I applied."),
         _r("Q3", "teamwork_culture_fit", Q["teamwork_culture_fit"],
            "Um, the design team and I disagreed on a campaign visual. I suggested we run an A/B test with both, "
            "and as a result the design team's version actually won by 12 percent, so we went with it. I learned "
            "to test before I argue."),
         _r("Q4", "strengths_weaknesses", Q["strengths_weaknesses"],
            "I guess my strength is maybe curiosity, I like trying new channels. My weakness is probably that I "
            "kind of take on too many things. I am working on it by planning my week every Monday."),
         _r("Q5", "availability_commitment", Q["availability_commitment"],
            "My notice period is one month. I am open to relocating if the role needs it."),
     ]},
]


def build_long_interview():
    """A 10-answer interview used for the length-invariance experiment."""
    base = copy.deepcopy(DEMO[0])
    base["candidate"], base["label"] = "CAND-3707", "Long interview (10 answers)"
    base["responses"] = [r for r in base["responses"] if r["id"] != "Q8"] + [
        _r("Q8", "strengths_weaknesses", "Tell us about a mistake you made at work.",
           "Early on I sent a forecast with last year's promotion calendar, and two stores over-ordered. I told my "
           "manager the same day, fixed the file and called both stores. Since then I use a checklist before every "
           "release, and I have not repeated that error in three years.", 85, 79,
           ee=["weakness named", "improvement action", "evidence for it"]),
        _r("Q9", "career_goals", "What would you want to achieve in your first six months here?",
           "In the first six months I want to learn your data sources and deliver one dashboard that a hiring "
           "manager uses every week. My plan is to shadow two recruiters in the first month so the dashboard "
           "answers their real questions.", 84, 82, ee=["short-term goal", "plan to get there", "fit with this role"]),
        _r("Q10", "career_journey", "Why did you move from sales into analytics?",
           "Because I kept answering my own questions with data. I built a spreadsheet to track store stock-outs, "
           "and after the regional manager started using it, I decided analytics was where I added the most "
           "value. That move led directly to my current role.", 86, 83,
           ee=["reason for a change", "timeline of roles", "link to the present"]),
    ]
    return base


# ==========================================================================
# 9. SELF-TESTS
# ==========================================================================
def selftest(verbose=True):
    reg = WeightRegistry()
    cands = parse_candidates(copy.deepcopy(DEMO))
    eng = HRScoringEngine(reg)
    reps = {r["candidate"]: r for r in eng.score_all(cands)}
    checks = []

    def ok(name, cond):
        checks.append((name, bool(cond)))

    # configuration system
    ok("all built-in profiles validate", set(reg.names()) == set(BUILTIN_CONFIG["profiles"]))
    ok("inheritance resolves technical_role <- experienced <- default",
       reg.get("technical_role").lineage == ["default", "experienced", "technical_role"])
    ok("inherited category weight carried down", reg.get("technical_role").category_weights["career_journey"] == 1.2)
    bad = copy.deepcopy(BUILTIN_CONFIG)
    bad["profiles"]["default"]["weights"]["relevance"] = 0.60
    try:
        WeightRegistry(bad)
        ok("weights not summing to 1 are rejected", False)
    except ConfigError as e:
        ok("weights not summing to 1 are rejected", any("sum to" in i for i in e.issues))
    bad = copy.deepcopy(BUILTIN_CONFIG)
    bad["profiles"]["default"]["weights"] = {"relevance": 0.30, "communication": 0.20,
                                             "confidence": 0.35, "consistency": 0.15}
    try:
        WeightRegistry(bad)
        ok("confidence cap (0.25) enforced", False)
    except ConfigError as e:
        ok("confidence cap (0.25) enforced", any("confidence" in i and "guardrail" in i for i in e.issues))
    bad = copy.deepcopy(BUILTIN_CONFIG)
    bad["profiles"]["default"]["extends"] = "fresher"
    try:
        WeightRegistry(bad)
        ok("inheritance cycle detected", False)
    except ConfigError as e:
        ok("inheritance cycle detected", any("cycle" in i for i in e.issues))
    auto = copy.deepcopy(BUILTIN_CONFIG)
    auto["profiles"]["default"]["weights"] = {"relevance": 3.5, "communication": 2.5,
                                              "confidence": 2, "consistency": 2}
    auto["profiles"]["default"]["auto_normalize"] = True
    r2 = WeightRegistry(auto)
    ok("auto_normalize rescales and warns", abs(r2.get("default").weights["relevance"] - 0.35) < 1e-9
       and any("normalised" in w for w in r2.warnings))
    ok("fingerprint stable and weight-sensitive",
       reg.get("default").fingerprint() == WeightRegistry().get("default").fingerprint()
       and reg.get("default").fingerprint() != reg.get("fresher").fingerprint())
    ok("selection: customer_facing role -> customer_facing profile",
       reps["CAND-3703"]["weight_profile"]["name"] == "customer_facing")
    ok("selection: fresher technical -> fresher profile", reps["CAND-3702"]["weight_profile"]["name"] == "fresher")
    ew = effective_weights(reg.get("default").weights, ["relevance", "communication", "confidence"])
    ok("redistribution keeps ratios and sums to 1",
       abs(sum(ew.values()) - 1) < 1e-9 and abs(ew["relevance"] / ew["communication"] - 0.35 / 0.25) < 1e-9)
    ok("diff lists changed weights", any(p == "weights.confidence" for p, _, _ in reg.diff("default", "fresher")))

    # scoring engine
    for cid, rep in reps.items():
        ok(f"{cid}: report matches schema and points add up", not check_report(rep))
    ok("well-rounded candidate scores highest", max(reps, key=lambda k: reps[k]["hr_score"]) == "CAND-3701")
    ok("off-topic fluent answers get low relevance", reps["CAND-3703"]["breakdown"][0]["score"] < 50)
    ok("off-topic candidate is not advanced", reps["CAND-3703"]["recommendation"]["decision"] != "Advance")
    ok("nervous but relevant candidate keeps high relevance", reps["CAND-3702"]["breakdown"][0]["score"] >= 65)
    c4 = reps["CAND-3704"]
    ok("experience-years conflict detected", any(c["slot"] == "experience_years" for c in c4["consistency_detail"]["conflicts"]))
    ok("notice-period conflict detected", any(c["slot"] == "notice_period_days" for c in c4["consistency_detail"]["conflicts"]))
    ok("resume mismatch detected", c4["consistency_detail"]["profile_mismatches"])
    ok("conflicts force human review", c4["recommendation"]["human_review_required"])
    c5 = reps["CAND-3705"]
    ok("short interview is shrunk toward the prior", c5["score_composition"]["shrinkage_lambda"] > 0)
    ok("short interview has the widest margin", c5["margin_90"] == max(r["margin_90"] for r in reps.values()))
    ok("thin evidence is not auto-advanced", c5["recommendation"]["decision"] == "Human review")
    ok("consistency redistributed when not assessable",
       all(b["score"] is not None for b in c5["breakdown"]) or "consistency" in c5["weight_profile"]["redistributed"])
    c6 = reps["CAND-3706"]
    ok("proxy signals are labelled and flagged",
       any("Proxy" in f for f in c6["flags"]) and "proxy" in c6["breakdown"][1]["source"])
    ok("evasive answer capped", RelevanceScorer().score(
        Response("x", "I don't know, can we move on to the next one?", "", "career_goals"),
        reg.get("default").relevance_subweights)["score"] <= EVASION_CAP)
    ok("follow-up weighted at half a primary", abs(
        next(q for q in reps["CAND-3701"]["questions"] if q["id"] == "Q8")["influence"]
        - 0.5 * next(q for q in reps["CAND-3701"]["questions"] if q["id"] == "Q1")["influence"]) < 0.01)
    ok("input validation names the record", _raises(lambda: parse_candidates(
        [{"candidate": "C", "responses": [{"id": "Q1", "text": "x", "question_type": "hobbies"}]}]), "C / response #1"))

    # upstream merge
    raw = [{"candidate": "C", "responses": [{"id": "Q1", "text": "hello there"}]}]
    n = merge_upstream(raw, {"candidates": [{"candidate": "C", "responses": [{"id": "Q1", "overall": 71.0, "reliability": 0.9}]}]},
                       {"candidates": [{"candidate": "C", "responses": [{"id": "Q1", "confidence": 64.0}]}]})
    ok("Day 35/36 outputs merge by candidate + response id",
       n == 2 and raw[0]["responses"][0]["communication_score"] == 71.0)

    # normalisation
    li = length_invariance(reg, parse_candidates([build_long_interview()])[0])
    ok("every truncated interview within its margin of the full score", all(r["within_margin_of_full"] for r in li["rows"]))
    ok("margin narrows as the interview grows", li["rows"][-1]["margin_90"] < li["rows"][0]["margin_90"])
    audit = counterfactual_audit(reg, cands[0])
    ok("normalisation shrinks the length/shape gaps", audit["mean_abs_gap_normalized"] < audit["mean_abs_gap_naive"])
    ok("each audit gap within 2 points after normalisation", all(abs(p["normalized"]["gap"]) <= 2.0 for p in audit["pairs"]))

    failed = [n for n, c in checks if not c]
    if verbose:
        for n, c in checks:
            print(f"  [{'PASS' if c else 'FAIL'}] {n}")
        print(f"\n  {len(checks) - len(failed)}/{len(checks)} checks passed")
    return checks


def _raises(fn, text):
    try:
        fn()
    except InputError as e:
        return text in str(e)
    return False




# ==========================================================================
# 11. CLI
# ==========================================================================
def run(args):
    try:
        registry = WeightRegistry.from_file(args.config) if args.config else WeightRegistry()
    except ConfigError as e:
        print("Weight configuration rejected:", file=sys.stderr)
        for i in e.issues:
            print("  -", i, file=sys.stderr)
        return 2
    for w in registry.warnings:
        print("config warning:", w, file=sys.stderr)

    try:
        if args.input:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            raw = copy.deepcopy(DEMO)
        up = [json.loads(Path(p).read_text(encoding="utf-8")) if p else None for p in (args.day35, args.day36)]
        if any(up):
            n = merge_upstream(raw, *up)
            print(f"merged {n} upstream score(s) from Day 35/36 outputs", file=sys.stderr)
        cands = parse_candidates(raw)
        profile = registry.get(args.profile) if args.profile else None
    except (OSError, json.JSONDecodeError, InputError, ConfigError) as e:
        print(f"input error: {e}", file=sys.stderr)
        return 2

    norm = NormConfig.naive() if args.no_normalize else NormConfig()
    engine = HRScoringEngine(registry, profile, norm)
    reports = engine.score_all(cands)
    for rep in reports:
        print(render_text(rep))
        print()

    need_extras = args.json or args.figures or args.audit
    extras = {}
    if need_extras:
        long_c = parse_candidates([build_long_interview()])[0]
        demo_c = parse_candidates(copy.deepcopy(DEMO))
        extras["length_invariance"] = length_invariance(registry, long_c)
        extras["audit"] = counterfactual_audit(registry, demo_c[0])
        sc = demo_c[3]
        extras["sensitivity_candidate"] = sc.candidate
        extras["sensitivity"] = sensitivity(registry, sc, registry.select_for(sc.role)[0])
        extras["profile_comparison"] = profile_comparison(registry, demo_c)
    if args.audit:
        au = extras["audit"]
        print("INTERVIEW-SHAPE AUDIT (same skill, different interview)")
        for p in au["pairs"]:
            print(f"  {p['pair']:<30} naive gap {p['naive']['gap']:+5.1f}   normalised gap {p['normalized']['gap']:+5.1f}")
        print(f"  mean |gap|: naive {au['mean_abs_gap_naive']}  normalised {au['mean_abs_gap_normalized']}")
        print("LENGTH INVARIANCE (first k answers of a 10-answer interview)")
        for r in extras["length_invariance"]["rows"]:
            print(f"  k={r['answers']:>2}  score {r['score']:5.1f} +/-{r['margin_90']:4.1f}  raw {r['raw']:5.1f}"
                  f"  lambda {r['lambda']:.2f}  within margin of full: {r['within_margin_of_full']}")

    if args.json:
        payload = {
            "meta": {"engine": "hr_interview_scoring_engine", "version": VERSION, "day": 37,
                     "data": "Synthetic interviews; no real candidate data.",
                     "scale": "0-100 for every parameter and the HR score; margin_90 in points",
                     "parameters": list(PARAMETERS),
                     "normalization_layers": asdict(norm)},
            "weight_config": registry.export(),
            "report_schema": REPORT_SCHEMA,
            "reports": reports,
            "analysis": extras,
        }
        try:
            Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            print(f"cannot write {args.json}: {e}", file=sys.stderr)
            return 2
        print(f"JSON written to {args.json}", file=sys.stderr)
 
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 37 - HR interview scoring engine")
    ap.add_argument("--input", help="candidate JSON (default: built-in demo)")
    ap.add_argument("--day35", help="Day 35 communication output JSON to merge")
    ap.add_argument("--day36", help="Day 36 behavioral output JSON to merge")
    ap.add_argument("--config", help="weight configuration JSON")
    ap.add_argument("--validate-config", metavar="FILE", help="validate a weight config and exit")
    ap.add_argument("--profile", help="force one weight profile for every candidate")
    ap.add_argument("--json", help="write reports + config + schema + analysis to this file")
    ap.add_argument("--figures", help="write the documentation figures to this folder")
    ap.add_argument("--audit", action="store_true", help="print the interview-shape audit")
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks")
    ap.add_argument("--no-normalize", action="store_true", help="naive baseline (all layers off)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.selftest:
        checks = selftest()
        return 0 if all(c for _, c in checks) else 1
    if args.validate_config:
        try:
            reg = WeightRegistry.from_file(args.validate_config)
        except ConfigError as e:
            print("INVALID")
            for i in e.issues:
                print("  -", i)
            return 2
        print("VALID - profiles:", ", ".join(f"{n} [{p.fingerprint()}]" for n, p in reg.profiles.items()))
        for w in reg.warnings:
            print("  warning:", w)
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
