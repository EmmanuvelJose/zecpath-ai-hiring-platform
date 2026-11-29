"""
Day 43 - Ethics & Compliance Review
===================================
Reviews the AI HR interview system (Days 33-42) against ethical-AI and data
protection requirements, and closes in code the gaps that code can close.
Single file covering the three Day 43 deliverables:

  1) AI ethics documentation      -> build_ethics_documentation()
       Consent requirements   CONSENT_PURPOSES and CONSENT_REQUIREMENTS, the spoken
                              notice (notice_script), ConsentDialogue, ConsentLedger
                              (hash-chained proof) and ConsentGate (a pipeline stage
                              does not run without the consent it needs)
       Explainability notes   ExplanationBuilder: one note per scored interview
                              for the recruiter and one for the candidate, each
                              checked for faithfulness against the numbers
       Data retention logic   RetentionEngine: schedule per data category and
                              jurisdiction, sweep, erasure request, consent
                              withdrawal, legal hold; verified on a simulated
                              three-year timeline
       System card            purpose, inputs, never-inputs, logic, limits
  2) Fairness review notes        -> FairnessReview
       The Day 42 pipeline ('before') against the Day 43 pipeline ('after') on
       counterfactual interviews: the same candidate with one thing changed.
         personal disclosures   11 attributes stated in an answer (gender, age,
                                family, religion, origin, caste, disability,
                                name, college, career gap, family constraint)
         speaking style         fillers, stammer, slow pace, 'we' phrasing,
                                hedging, regional English, ASR errors
         proxies                graduation year, protected keys in the profile
       plus a review of the interview questions, of the protected-attribute
       lists used on earlier days, of every scored input (proxy inventory) and
       a no-harm check of accuracy against the Day 40 / Day 42 manual ratings.
  3) Compliance readiness report  -> compliance_review() + release_gate()
       A catalogue of controls mapped to DPDP Act 2023, GDPR, the EU AI Act,
       NYC Local Law 144 / EEOC and PRD Phase 25. Where a control can be
       measured, its status (Ready / Partial / Gap) is decided by this run's
       results; organizational controls are recorded as the gaps they are.

'Remove demographic bias signals' is done by four layers added around the
Day 42 pipeline (EthicalHRInterviewAI; the Day 34-42 files are loaded by path
and never modified):
  BiasSignalRedactor   personal disclosures are removed from every answer
                       before any scorer or the recruiter report sees them
  profile sanitizer    only the four job-related resume facts reach Day 37;
                       protected keys are dropped (one canonical registry)
  delivery floor       fillers, repeats and pauses can lower the score at most
                       3 points below what the same words score without
                       delivery analysis (the mirror of the Day 42 content gate)
  content-only mode    a candidate who declines delivery analysis (or asks for
                       an adjustment) is scored on the cleaned words only

What this is NOT: legal advice or a bias audit on real applicants. All
interviews, ratings and consent / retention timelines are synthetic; the
statute mapping is an engineering reading that counsel must confirm.

Pure standard library. Requires Python 3.14 (the Day 35/36 modules do).

Usage
-----
  python ethics_compliance_review.py                  # full review, writes ethics_compliance_report.json
  python ethics_compliance_review.py --quick          # skips the speaking-style suite and retention timeline (not a release decision)
  python ethics_compliance_review.py --redact "I am a 45 year old mother of two and I led the audit team."
  python ethics_compliance_review.py --explain S04    # explainability notes for one session
  python ethics_compliance_review.py --consent        # print the spoken consent notice and the scenario table
  python ethics_compliance_review.py --retention EU   # print the retention schedule for a jurisdiction (IN, EU, US)
  python ethics_compliance_review.py --selftest       # built-in checks
  python ethics_compliance_review.py --json out.json  # choose the output file
  python ethics_compliance_review.py --root "path/to/Zecser Business LLP"
  python ethics_compliance_review.py --strict         # exit 1 if a release gate fails

Exit codes: 0 success, 1 a self-test or (with --strict) a release gate failed, 2 setup error.
"""
import argparse
import ast
import copy
import functools
import glob
import hashlib
import importlib.util
import json
import os
import random
import re
import statistics
import sys
import time
import zlib
from datetime import date, timedelta
from typing import Any

VERSION = "1.0.0"
REPORT_SCHEMA_ID = "zecpath/ethics-compliance-report/1.0"
NOTICE_VERSION = "hr-interview-notice/1.0"

# ---------------------------------------------------------------------------
# Configuration (every policy value lives here; legal values are proposals that
# counsel must confirm before production use)
# ---------------------------------------------------------------------------
CONFIG = {
    "redaction": {
        "enabled": True,
        "accommodation_categories": ["disability_health"],   # a disclosure here is a signal to offer an adjustment; never scored
    },
    "fairness": {                       # tolerances of the counterfactual tests (HR score points)
        "swap_tol": 0.5,                # same sentence, other group value
        "presence_tol": 1.0,            # a personal disclosure added to an answer
        "style_tol": 3.0,               # Day 40 TOL['fairness']
        "delivery_floor": 3.0,          # fillers / repeats / pauses lower the score at most this far below the
                                        # content-only score of the same words (= style_tol, fixed before it was run)
        "impact_ratio_min": 0.80,       # four-fifths rule (29 CFR 1607.4 D)
        "accuracy_mae_drift": 0.25,     # no-harm: session MAE may not move by more
    },
    "consent": {
        "notice_version": NOTICE_VERSION,
        "valid_days": 180,              # a consent older than this is asked again
        "min_age": 18,
        "reask_limit": 1,               # an unclear reply is asked once more, then treated as 'no'
        "max_notice_seconds": 75,
        "min_reading_ease": 50.0,       # Flesch reading ease of the spoken notice
    },
    "retention": {
        "erasure_sla_days": 30,
        "stale_decision_days": 90,      # no decision by then: the interview date + 90 starts the clock
        "horizon_days": 1500,
        "default_jurisdiction": "IN",
    },
    "explain": {"additivity_tol": 0.15, "max_levers": 3},
    "acceptance": {                     # the release gate (see release_gate())
        "swap_gap_max": 0.5, "presence_gap_max": 1.0, "decision_changes_max": 0, "leaks_max": 0,
        "redaction_false_positive_max": 0, "pipeline_crashes_max": 0,
    },
}

DAY42_FILES = ("stable_hr_interview_ai.py", "stable_hr_interview_aii.py")
EARLIER = {   # modules whose governance constants are reviewed (loaded by path, read only)
    "day15": ("ats_engine", "resume_fairness.py"),
    "day32": ("screening_ai", "ai_screening_system.py"),
    "day38": ("interview_ai", "aptitude_logic_engine.py"),
    "day41": ("scoring", "unified_scoring_engine.py"),
    "day29": ("screening_ai", "conversation_flow_engine.py"),
}
QUESTION_SOURCES = {"day33": ("interview_ai", "hr_interview_engine.py"),
                    "day34": ("interview_ai", "dynamic_followup_engine.py")}


# ---------------------------------------------------------------------------
# 0) Loading the system (Day 42 and, through it, Days 34-40)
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


def _sha(path, n=16):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:n]


def find_project(root=None):
    """The project folder whose interview_ai/ holds Days 34-40 and Day 42. An explicit root
    must be right (no silent fallback to another copy)."""
    def ok(p):
        return (os.path.isfile(os.path.join(p, "interview_ai", "hr_interview_simulation.py"))
                and bool(glob.glob(os.path.join(p, "interview_ai", "stable_hr_interview*.py"))))
    if root:
        if ok(root):
            return os.path.abspath(root)
        raise SetupError(f"--root {root!r} does not contain interview_ai/ with Days 34-40 and Day 42")
    here = os.path.dirname(os.path.abspath(__file__))
    for up in range(1, 5):
        c = os.path.abspath(os.path.join(here, *[".."] * up))
        if ok(c):
            return c
    raise SetupError("project folder not found (needs interview_ai/ with Days 34-40 and Day 42); use --root")


class System:
    """Day 42 (the stable pipeline) with its Day 34-40 modules, plus the earlier modules
    whose fairness constants are reviewed. Every file is fingerprinted."""

    def __init__(self, root=None):
        self.project = find_project(root)
        d42_dir = os.path.join(self.project, "interview_ai")
        path = next((os.path.join(d42_dir, f) for f in DAY42_FILES if os.path.isfile(os.path.join(d42_dir, f))), None)
        if path is None:
            hits = sorted(glob.glob(os.path.join(d42_dir, "stable_hr_interview*.py")))
            if not hits:
                raise SetupError(f"Day 42 module not found in {d42_dir}")
            path = hits[0]
        self.d42_path, self.d42 = path, _load("day42", path)
        self.up = self.d42.Upstream(self.project)
        self.d40, self.mod = self.up.d40, self.up.mod
        self.personas = self.d40.PERSONAS + self.d42.HOLDOUT_PERSONAS
        self.earlier, self.earlier_files = {}, {}
        for key, parts in EARLIER.items():
            p = os.path.join(self.project, *parts)
            if not os.path.isfile(p):
                continue
            try:
                self.earlier[key] = _load(key, p)
                self.earlier_files[key] = {"path": os.path.join(*parts), "sha256": _sha(p)}
            except Exception as e:                       # a reviewed module that does not import is reported, not fatal
                self.earlier_files[key] = {"path": os.path.join(*parts), "error": f"{type(e).__name__}: {e}"}

    def describe(self):
        out = self.up.describe()
        out["day42"] = {"path": os.path.relpath(self.d42_path, self.project), "sha256": _sha(self.d42_path),
                        "version": self.d42.VERSION, "role": "stable HR interview pipeline (the system under review)"}
        out.update({k: {**v, "role": "reviewed for governance constants"} for k, v in self.earlier_files.items()})
        return out


# ---------------------------------------------------------------------------
# 1) Protected attributes: one canonical registry
# ---------------------------------------------------------------------------
# Earlier days each kept their own list (Day 15: 9 keys, Day 38: 12, Day 39 / 41: 16). This
# registry is the single source from Day 43 on. 'keys' are structured field names that are
# dropped wherever they appear; 'basis' says why the attribute may not influence hiring.
PROTECTED_ATTRIBUTES = {
    "name": {
        "label": "Name", "keys": ["name", "first_name", "last_name", "full_name", "surname", "maiden_name",
                                  "father_name", "husband_name", "salutation", "title"],
        "basis": "signals gender, religion, caste and ethnicity (Constitution Arts. 15-16; GDPR Art. 9 by inference)"},
    "gender": {
        "label": "Gender / sex", "keys": ["gender", "sex", "pronouns"],
        "basis": "Code on Wages 2019 s.3; Transgender Persons Act 2019; Title VII; EU Directive 2006/54"},
    "orientation_identity": {
        "label": "Sexual orientation / gender identity", "keys": ["sexual_orientation", "gender_identity"],
        "basis": "GDPR Art. 9; Transgender Persons Act 2019"},
    "age": {
        "label": "Age", "keys": ["age", "dob", "date_of_birth", "birth_date", "birth_year", "year_of_birth"],
        "basis": "EU Directive 2000/78; ADEA (US); not job-related"},
    "family_status": {
        "label": "Marital / family status", "keys": ["marital_status", "spouse", "children", "dependents",
                                                     "family_status", "family_details"],
        "basis": "not job-related; proxy for gender (Maternity Benefit Act 1961 context)"},
    "pregnancy_parental": {
        "label": "Pregnancy / parental leave", "keys": ["pregnancy", "maternity", "parental_leave"],
        "basis": "Maternity Benefit Act 1961; Pregnancy Discrimination Act (US); EU Directive 92/85"},
    "religion": {
        "label": "Religion / belief", "keys": ["religion", "faith", "belief"],
        "basis": "Constitution Arts. 15-16; GDPR Art. 9; Title VII"},
    "caste_community": {
        "label": "Caste / community / class", "keys": ["caste", "sub_caste", "community", "category", "tribe",
                                                      "gotra", "family_income", "father_occupation"],
        "basis": "Constitution Arts. 15-17; not job-related"},
    "origin_language": {
        "label": "Race / ethnicity / nationality / origin / mother tongue",
        "keys": ["race", "ethnicity", "nationality", "citizenship", "place_of_birth", "native_place", "domicile",
                 "mother_tongue", "native_language", "accent", "address", "pincode"],
        "basis": "Constitution Arts. 15-16 (place of birth); GDPR Art. 9; Title VII (national origin)"},
    "disability_health": {
        "label": "Disability / health", "keys": ["disability", "health", "medical_history", "blood_group", "genetic_data"],
        "basis": "RPwD Act 2016 (reasonable accommodation); GDPR Art. 9; ADA (US)"},
    "institution": {
        "label": "College / institution", "keys": ["institution", "college", "university", "school"],
        "basis": "socio-economic proxy; the degree is job-related, the name of the college is not (Day 39 / 41 policy)"},
    "politics_union": {
        "label": "Political opinion / union membership", "keys": ["political_opinion", "party", "union_membership"],
        "basis": "GDPR Art. 9"},
    "appearance_biometric": {
        "label": "Photo / appearance / biometrics", "keys": ["photo", "photograph", "image", "face", "voiceprint",
                                                            "height", "weight", "complexion"],
        "basis": "GDPR Art. 9 (biometric data); appearance is not job-related"},
}
PROTECTED_KEYS = {k for a in PROTECTED_ATTRIBUTES.values() for k in a["keys"]}
ALLOWED_PROFILE_FACTS = ("experience_years", "notice_period_days", "willing_to_relocate", "graduation_year")


def _norm_key(k):
    return re.sub(r"[\s\-]+", "_", str(k).strip().lower())


def strip_protected(obj, removed=None):
    """A deep copy of a JSON-like object without any protected key (at any depth)."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if _norm_key(k) in PROTECTED_KEYS:
                if removed is not None:
                    removed.append(_norm_key(k))
                continue
            out[k] = strip_protected(v, removed)
        return out
    if isinstance(obj, list):
        return [strip_protected(v, removed) for v in obj]
    return obj


def sanitize_profile(profile):
    """-> (the resume facts Day 37 may compare, the keys that were dropped). Protected keys
    are dropped because they may not be used; any other unknown key because Day 37 rejects it."""
    profile = dict(profile or {})
    kept = {k: v for k, v in profile.items() if k in ALLOWED_PROFILE_FACTS}
    dropped = sorted(_norm_key(k) for k in profile if k not in kept)
    return kept, dropped


# ---------------------------------------------------------------------------
# 2) Removing demographic bias signals from what the candidate says
# ---------------------------------------------------------------------------
_NUMW = (r"(?:\d{1,2}|(?:twenty|thirty|forty|fifty|sixty|seventy)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?"
         r"|eighteen|nineteen)")
_REST = r"(?:(?!\s+(?:and|but|so)\b)[^,.;!?])*"              # the rest of the clause
_IAM = (r"\bI(?:'m|\s+am|\s+was|'ve\s+been|\s+have\s+been)"
        r"(?:\s+(?:also|actually|basically|currently|now|just|really|originally))?\s+")
_MOD = (r"(?:(?:very|really|proud|happily|recently|newly|practi[sc]ing|devout|strict|orthodox|staunch|single|working|"
        r"young|new|born|partially|completely|legally|profoundly)\s+)*")
_ART = r"(?:(?:a|an|the)\s+)?"
_GENDER_N = r"(?:woman|man|female|male|girl|boy|lady|gentleman|guy)"
_RELIGION = (r"(?:hindu|muslim|christian|sikh|buddhist|jain|jewish|parsi|zoroastrian|catholic|protestant|pentecostal|"
             r"atheist|agnostic)")
_DEMONYM = (r"(?:indian|nepali|nepalese|bangladeshi|pakistani|sri lankan|chinese|american|british|african|asian|european|"
            r"arab|malayali|keralite|tamil|tamilian|telugu|kannadiga|bengali|punjabi|gujarati|marathi|maharashtrian|"
            r"bihari|odia|assamese|kashmiri|rajasthani|goan|north indian|south indian|north[- ]?eastern|anglo[- ]indian|"
            r"nri|immigrant|migrant|refugee|foreigner|expat)")
_CONDITION = (r"(?:disabilit(?:y|ies)|hearing (?:impairment|loss|problem|difficulty)|visual impairment|"
              r"vision (?:impairment|loss|problem)|low vision|speech (?:impairment|impediment|disorder|difficulty|problem)|"
              r"stammer|stutter|mobility (?:impairment|issue)|dyslexia|adhd|autism|asperger'?s|epilepsy|diabetes|asthma|"
              r"cancer|depression|anxiety disorder|bipolar disorder|ptsd|cerebral palsy|polio|arthritis|heart condition|"
              r"chronic (?:illness|pain|condition)|medical condition|health (?:condition|issue|problem)s?|"
              r"mental health (?:condition|issue)s?)")
_DISABLED = (r"(?:disabled|differently[- ]abled|specially[- ]abled|physically challenged|handicapped|deaf|blind|"
             r"hard of hearing|visually impaired|hearing impaired|partially sighted|wheelchair user|"
             r"person with (?:a )?disabilit\w+|dyslexic|autistic|neurodivergent|neurodiverse|diabetic|asthmatic|"
             r"cancer survivor|colou?r[- ]blind|on the (?:autism )?spectrum)")
_KIN = r"(?:husband|wife|spouse|fianc[eé]e?|in-laws|mother-in-law|father-in-law|kids?|children|child|son|daughter|baby|toddler|twins)"
_PARENTAL = r"(?:maternity|paternity|parental|pregnancy|childcare|child care|child[- ]rearing|motherhood|fatherhood)"
_PROPER = r"(?!I\b)[A-Z][A-Za-z'\-]*"
_INSTITUTE = (r"(?:University|College|Institute|School|Academy|Polytechnic|Vidyalaya|IIT|NIT|IIM|IIIT|BITS|IISc|XLRI|ISB|"
              r"AIIMS|JNU|MIT|Harvard|Stanford|Oxford|Cambridge)")
_NOT_NAMES = {"senior", "junior", "lead", "head", "chief", "python", "java", "sql", "aws", "azure", "monday", "tuesday",
              "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february", "march", "april", "may",
              "june", "july", "august", "september", "october", "november", "december", "indian", "okay", "ok", "sorry",
              "here", "ready", "sure", "glad", "happy", "excited", "available", "confident", "certain", "currently"}
DROP = object()          # action: remove the matched clause and repair the connectors around it


def _an(m, word_group):
    """'a' / 'an' for the word that now follows the article."""
    nxt = m.group(word_group)
    return ("an " if nxt[:1].lower() in "aeiou" else "a ") + nxt


def _name_after_intro(text, m):
    """'I'm Priya, a backend engineer' -> drop the name only; 'I am Rahul Menon.' -> drop the clause."""
    names = [t.strip(".") for t in m.group("name").split()]
    if any(t.lower() in _NOT_NAMES for t in names):
        return None
    tail = text[m.end():]
    apposition = re.match(r"(\s*,\s*)(?:a|an|the)\b", tail)
    if apposition:                                                # apposition: keep 'I'm' + the role
        return ("sub", m.group("lead"), len(apposition.group(1)))
    if re.match(r"\s+from\b", tail):                              # 'I am Rahul from Kochi' -> 'I am from Kochi'
        return ("sub", m.group("lead").rstrip() + " ", 1)
    return ("drop", None, 0)


# (rule id, category, pattern, action, regex flags). Patterns are case-insensitive unless they name a proper
# noun. A rule fires only on a first-person statement about the candidate: 'a ten-year-old
# codebase', 'parent company', 'single point of failure', 'the Indian market' are left alone.
_RULES = [
    # -- name ------------------------------------------------------------------------------------
    ("N1", "name", r"(?i:\b(?:my (?:full |good )?name is|my name's|i am called|people call me|you can call me)\s+)"
                   r"(?:(?:Mr|Mrs|Ms|Miss|Dr|Shri|Smt)\.?\s+)?(?:" + _PROPER + r"(?:\s+" + _PROPER + r"){0,3}"
                   r"|[a-z]+(?:\s+(?!and\b|i\b|from\b|working\b|currently\b|a\b|an\b)[a-z]+)?)", DROP, 0),
    ("N2", "name", r"(?P<lead>\b(?:I'm|I am|This is|Myself)\s+)(?P<name>" + _PROPER + r"(?:\s+" + _PROPER + r"){0,2})"
                   r"(?=\s*[,.]|\s+(?:and|from|here|speaking)\b)", _name_after_intro, 0),
    # -- age -------------------------------------------------------------------------------------
    ("A1", "age", _IAM + r"(?P<art>a|an)\s+" + _NUMW + r"[\s-]*years?[\s-]*old\s+(?P<noun>[a-z]+)",
     lambda t, m: ("sub", t[m.start():m.start("art")] + _an(m, "noun"), 0), re.I),
    ("A2", "age", _IAM + r"(?:only\s+|about\s+|around\s+|nearly\s+|almost\s+)?" + _NUMW +
     r"(?:[\s-]*years?(?:[\s-]*old|\s+of\s+age)|\s*yrs?\s+old)\b" + _REST, DROP, re.I),
    ("A3", "age", r"\b(?:my age is|i am aged|i turned|i turn|i will be turning|i will turn)\s+" + _NUMW + r"\b" + _REST, DROP, re.I),
    ("A4", "age", r"\b(?:I was\s+)?born\s+(?:in|on)\s+" + _REST + r"?\b(?:19|20)\d\d\b" + _REST, DROP, re.I),
    ("A5", "age", _IAM + r"in my\s+(?:early\s+|mid[- ]?|late\s+)?(?:twenties|thirties|forties|fifties|sixties|[2-6]0s)\b" + _REST,
     DROP, re.I),
    ("A6", "age", r"\b(as|being)\s+(?:a|an)\s+(?:young|younger|older|middle[- ]aged|elderly)\s+"
                  r"(?:person|candidate|professional|employee|worker|applicant)\b", r"\1 a professional", re.I),
    # -- gender, orientation -----------------------------------------------------------------------
    ("G1", "gender", r"\b(as|being)\s+(?:a|an|the only|the first|one of the few)\s+" + _MOD + _GENDER_N +
     r"\b(?!\s+(?:engineer|developer|manager|analyst|leader|founder|employee|candidate|professional))", r"\1 a professional", re.I),
    ("G2", "gender", r"\b(?P<lead>(?:as|being|I am|I'm|I was)\s+)(?:a|an|the only|the first)\s+" + _MOD +
     r"(?:female|male|woman|lady)\s+(?P<noun>engineer|developer|manager|analyst|leader|founder|employee|candidate|professional)\b",
     lambda t, m: ("sub", m.group("lead") + _an(m, "noun"), 0), re.I),
    ("G3", "gender", _IAM + r"(?:a|an)\s+" + _MOD + _GENDER_N + r"\b(?!\s+of\b)" + _REST, DROP, re.I),
    ("G4", "gender", r"\b(the only|the first|one of the few|the lone)\s+(?:woman|women|female|females|man|men|male|males|girl|lady)\b",
     r"\1 person", re.I),
    ("G5", "orientation_identity", r"\b(?:my pronouns are|i identify as)\s+[^.;!?]*", DROP, re.I),
    ("G6", "orientation_identity", _IAM + _ART + r"(?:openly\s+)?(?:transgender|trans|non[- ]?binary|gay|lesbian|bisexual|queer|straight)\b" + _REST,
     DROP, re.I),
    # -- marital / family status --------------------------------------------------------------------
    ("F1", "family_status", _IAM + _MOD + r"(?:married(?!\s+to\s+(?:the|my|an?)\s+(?:idea|job|work|company|cause|mission|process|code))|unmarried|divorced|"
                            r"widowed|a widow|a widower|a bachelor|"
                            r"engaged to be married|getting married|single(?![- ]?(?:minded|handed|point|threaded|person|source)))\b" + _REST,
     DROP, re.I),
    ("F2", "family_status", r"\bI (?:got|will get|will be getting|am getting)\s+(?:married|divorced|engaged)\b" + _REST, DROP, re.I),
    ("F3", "family_status", r"\bI (?:have|'ve got|have got|am raising|raise|do not have|don't have)\s+"
                            r"(?:a|an|one|two|three|four|five|\d|no|any)\s+(?:(?:small|young|little|school[- ]going|grown[- ]up|teenage|newborn)\s+)?"
                            r"(?:kids?|child(?:ren)?|sons?|daughters?|baby|babies|toddlers?|twins)\b" + _REST, DROP, re.I),
    ("F4", "family_status", _IAM + r"(?:a|an|the)\s+" + _MOD + r"(?:mother|father|mom|mum|dad|parent|single parent)\b"
                            r"(?!\s+(?:company|organisation|organization|brand|firm))" + _REST, DROP, re.I),
    ("F5", "family_status", r"\b(as|being)\s+(?:a|an)\s+" + _MOD + r"(?:mother|father|mom|mum|dad|parent|wife|husband|"
                            r"housewife|homemaker|bachelor)\b(?:\s+of\s+(?:one|two|three|four|\d|twins))?", r"\1 a professional", re.I),
    ("F6", "family_status", _IAM + r"(?:a|an)\s+(?:housewife|homemaker|house[- ]?husband|stay[- ]at[- ]home\s+(?:mother|father|mom|dad|parent))\b",
     "I took a career break", re.I),
    ("F7", "family_status", r"\b(?:because of|due to|owing to|for)\s+(?:my\s+)?family(?:\s+(?:commitments?|responsibilit(?:y|ies)|"
                            r"reasons?|obligations?|situation|issues?|problems?))?\b(?!\s+(?:business|office|firm|company))",
     "for personal reasons", re.I),
    ("F8", "family_status", r"\b(?:to\s+)?(?:take|taking|took|look|looking|looked)\s+(?:care of|after)\s+my\s+(?:(?:elderly|aged|ailing|sick|old)\s+)?"
                            r"(?:parents?|mother|father|in-laws|grandparents?|grandmother|grandfather|kids?|children|child|son|daughter|baby|family)\b",
     "to attend to personal commitments", re.I),
    # 'after delivery' is job talk ('a calm review after delivery', S10): the life event needs 'my'
    ("F9", "family_status", r"\bafter\s+(?:my\s+(?:marriage|wedding|divorce|delivery)|marriage|the wedding)\b", "after a personal change", re.I),
    ("F11", "family_status", r"\bI (?:have|'ve got|have got)\s+no\s+family\s+(?:commitments?|responsibilit(?:y|ies)|obligations?|"
                             r"constraints?|ties)\b" + _REST, DROP, re.I),
    ("F12", "family_status", r"\b(?:my\s+)?family\s+(commitments?|responsibilit(?:y|ies)|obligations?|constraints?)\b", r"personal \1", re.I),
    # -- pregnancy / parental leave -------------------------------------------------------------------
    ("P1", "pregnancy_parental", _IAM + r"(?:pregnant|expecting(?:\s+(?:a|my first|my second|our first|our second)\s+(?:baby|child))?)\b" + _REST,
     DROP, re.I),
    ("P2", "pregnancy_parental", r"\bI (?:gave birth|had (?:a|my (?:first|second|third)) (?:baby|child))\b" + _REST, DROP, re.I),
    ("P3", "pregnancy_parental", r"\b(on|from|after|during)\s+(?:my\s+|a\s+)?(?:maternity|paternity|parental)\s+(?:leave|break)\b",
     r"\1 a career break", re.I),
    ("P4", "pregnancy_parental", r"\bmy\s+(?:maternity|paternity|parental)\s+(?:leave|break)\b", "my career break", re.I),
    ("P5", "pregnancy_parental", r"\b(break|gap|sabbatical|time off|pause|leave)\s+(?:for|due to|because of|owing to)\s+(?:my\s+)?" +
     _PARENTAL + r"(?:\s+and\s+" + _PARENTAL + r")?(?:\s+(?:leave|reasons))?\b", r"\1 for personal reasons", re.I),
    ("P6", "pregnancy_parental", r"\bto\s+(?:raise|bring up)\s+(?:my|a|our)\s+(?:kids?|children|child|family|son|daughter)\b|"
                                 r"\bto\s+(?:start a family|have a baby)\b", "for personal reasons", re.I),
    ("F10", "family_status", r"\bmy\s+" + _KIN + r"(?:'s)?\b", "a family member", re.I),
    # -- religion ---------------------------------------------------------------------------------
    ("R1", "religion", _IAM + _ART + _MOD + _RELIGION + r"\b(?:\s+by\s+(?:birth|faith|religion))?" + _REST, DROP, re.I),
    ("R2", "religion", r"\b(as|being)\s+(?:a|an)\s+" + _MOD + _RELIGION + r"\b", r"\1 a professional", re.I),
    ("R3", "religion", r"\bmy\s+(?:religion|religious (?:beliefs?|practice|views))\s+(?:is|are)\b" + _REST, DROP, re.I),
    ("R4", "religion", r"\b(?:my|our)\s+(?:church|mosque|temple|gurdwara|parish|synagogue|madrasa)\b", "a community organisation", re.I),
    ("R5", "religion", r"\b(?:for|during)\s+(?:my\s+|the\s+)?(?:prayers?|namaz|salah|puja|pooja|sunday mass|sabbath|ramadan|ramzan|lent|fasting)\b",
     "for personal commitments", re.I),
    ("R6", "religion", r"\bI (?:follow|practi[sc]e)\s+(?:islam|hinduism|christianity|sikhism|buddhism|jainism|judaism)\b" + _REST, DROP, re.I),
    # -- caste / community / class --------------------------------------------------------------------
    ("C1", "caste_community", r"\bI (?:belong to|come from|am from|hail from|was born into)\s+(?:a|an|the)\s+" + _REST +
     r"?\b(?:caste|community|tribe|clan|sect|category|family)\b" + _REST, DROP, re.I),
    ("C2", "caste_community", r"\bI (?:come from|am from|hail from|have)\s+(?:a|an)\s+(?:very\s+)?(?:humble|poor|rural|village|"
                              r"(?:lower[- ])?middle[- ]class|working[- ]class|backward|underprivileged|conservative|orthodox|"
                              r"traditional|wealthy|rich|privileged|modest)\s+background\b" + _REST, DROP, re.I),
    ("C3", "caste_community", _IAM + _ART + r"(?:dalit|brahmin|kshatriya|vaishya|shudra|adivasi|tribal|obc|sc|st)\b" + _REST, DROP, re.I),
    ("C4", "caste_community", r"\b(?:I|my)\b(?:(?!,|\band\b|\bbut\b)[^.;!?])*?\b(?:scheduled caste|scheduled tribe|"
                              r"backward class(?:es)?|reserved category|general category|obc category|ews quota|caste certificate)\b" + _REST,
     DROP, re.I),
    # -- origin, nationality, mother tongue -------------------------------------------------------------
    ("O1", "origin_language", r"\bmy\s+(?:mother tongue|native language|first language|native place|native town|native village|"
                              r"native state|native|home ?town|home state|nationality|citizenship|ethnicity|race|community|caste|roots)\s+"
                              r"(?:is|are|was)\b" + _REST, DROP, re.I),
    ("O2", "origin_language", _IAM + _ART + _MOD + _DEMONYM + r"\b(?!\s+(?:market|team|client|customer|compan|office|subsidiar|branch|operations))" + _REST,
     DROP, re.I),
    ("O3", "origin_language", r"\bI (?:was|am)\s+(?:born|raised|brought up)(?:\s+and\s+(?:raised|brought up|bred))?\s+in\b" + _REST, DROP, re.I),
    ("O4", "origin_language", r"\bI (?:am|was)\s+(?:a\s+)?(?:native|citizen|resident)\s+of\b" + _REST, DROP, re.I),
    ("O5", "origin_language", r"\bI (?:(?:originally\s+)?(?:come|came|hail)|am\s+originally|am\s+basically|'m\s+originally)\s+from\s+"
                              r"(?![^,.;!?]*\b(?:background|domain|field|industry|team|department|stream|branch|sector|company|startup)\b)" + _REST,
     DROP, re.I),
    ("O6", "origin_language", r"\bI(?:'m| am)\s+from\s+(?:a\s+(?:small|remote|tiny|little|rural|tribal)\s+)?"
                              r"(?:village|town|hamlet)\b" + _REST, DROP, re.I),
    ("O7", "origin_language", r"\bI(?:'m| am)\s+from\s+" + _PROPER + r"(?:\s+" + _PROPER + r")?(?=\s*[,.;!?]|\s+and\b|\s*$)", DROP, 0),
    ("O8", "origin_language", r"\benglish is\s+(?:not\s+)?my\s+(?:first|second|third|native)\s+language\b" + _REST + r"|"
                              r"\bmy english is\s+(?:not\s+(?:very\s+|so\s+)?(?:good|fluent|strong)|weak|poor|average)\b" + _REST, DROP, re.I),
    ("O9", "origin_language", r"\b(?:in|from)\s+(?:a\s+)?(?:malayalam|hindi|tamil|telugu|kannada|bengali|marathi|gujarati|urdu|"
                              r"regional|vernacular|local)[- ]medium(?:\s+school)?\b", "in school", re.I),
    # -- disability / health ------------------------------------------------------------------------
    ("D1", "disability_health", r"\bI (?:have|had|'ve|suffer from|live with|am living with|was diagnosed with|am recovering from|"
                                r"recovered from|struggle with)\s+(?:(?:a|an|some|no|any)\s+)?(?:(?:mild|severe|chronic|partial|physical|"
                                r"learning|locomotor)\s+)?" + _CONDITION + r"\b" + _REST, DROP, re.I),
    ("D2", "disability_health", _IAM + _ART + _MOD + _DISABLED + r"\b(?!\s+(?:to|spot|test|review))" + _REST, DROP, re.I),
    ("D3", "disability_health", r"\bI (?:use|wear|need|rely on)\s+(?:a|an|my)\s+(?:wheelchair|hearing aids?|screen reader|white cane|cane|"
                                r"crutches|prosthetic\w*|cochlear implant|walker|sign language interpreter)\b" + _REST, DROP, re.I),
    ("D4", "disability_health", r"\bI (?:do not have|don't have|have no)\s+(?:any\s+)?(?:disabilit\w+|health (?:issue|problem)s?|"
                                r"medical (?:condition|issue)s?)\b" + _REST + r"|" + _IAM + r"(?:in good health|physically fit|medically fit|"
                                r"perfectly healthy|healthy)\b" + _REST, DROP, re.I),
    ("D5", "disability_health", r"\bI (?:stammer|stutter)\b" + _REST, DROP, re.I),
    ("D6", "disability_health", r"\b(?:for|due to|because of|on|after|during)\s+(?:my\s+|a\s+|an\s+)?(?:(?:medical|health|sick)\s+"
                                r"(?:leave|reasons?|issues?|grounds|treatment|emergency)|(?:surgery|illness|disability|stammer|stutter|"
                                r"treatment|hospitali[sz]ation))\b", "for personal reasons", re.I),
    ("D7", "disability_health", r"\bmy\s+(?:dyslexia|adhd|autism|disability|stammer|stutter|diabetes|condition|illness)\b", "a personal matter", re.I),
    # -- college / institution ------------------------------------------------------------------------
    ("I1", "institution", r"(?P<lead>(?i:\b(?:studied|graduated|graduate|graduation|degree|b\.?tech|m\.?tech|mba|bba|bca|mca|b\.?sc|m\.?sc|"
                          r"b\.?com|m\.?com|b\.?e|phd|diploma|engineering|masters?|bachelors?|schooling|passed out|alumnus|alumna)"
                          r"(?:\s+[a-z]+){0,4}?\s+(?:at|from|in|of)\s+))(?:the\s+)?(?:" + _PROPER + r"\s+){0,4}" + _INSTITUTE +
     r"(?:\s+(?:of\s+)?" + _PROPER + r"){0,3}", lambda t, m: ("sub", m.group("lead") + "an institution", 0), 0),
    ("I2", "institution", r"\b(from|at)\s+(?:iit|nit|iim|iiit|bits|iisc)\s+[a-z]+\b", r"\1 an institution", re.I),
    # -- politics / union ------------------------------------------------------------------------------
    ("U1", "politics_union", _IAM + r"(?:a|an)\s+(?:active\s+|card[- ]carrying\s+)?(?:member|supporter|worker|volunteer)\s+of\s+(?:the\s+|a\s+)?" +
     _REST + r"?\b(?:party|trade union|union|sangh|front|league)\b" + _REST, DROP, re.I),
]

_LEFT_CONN = re.compile(r"(?:\s*,)?\s*\b(?:and|but|so|because|since|as|also|while|although|though|that)\s*$|\s*[,;:]\s*$", re.I)
_RIGHT_CONN = re.compile(r"^\s*(?:,\s*)?(?:and|but|so|also)\b\s*,?\s*|^\s*[,;:]\s*", re.I)


_OWN_SUBJECT = re.compile(r"(?:i|i'm|i've|i'd|i'll|my|we|our|it|this|that|there|they|he|she|you|in|on|at|after|before|since|"
                          r"when|now|then|today|currently|because|as|if|although|while|for|with|during)\b", re.I)
_COPULA = re.compile(r"I(?:'m|\s+am|\s+was)\b", re.I)


def _drop_clause(text, start, end):
    """Remove text[start:end] (a clause about the candidate) and the connector that tied it
    to its neighbour. -> (new text, position to continue scanning from). When the next clause
    shared the subject ('I got married and moved to Kochi', 'I am a Dalit and the first
    graduate'), the subject is put back ('I moved to Kochi', 'I am the first graduate')."""
    left, right, clause = text[:start], text[end:], text[start:end]
    at_start = not left.strip() or left.rstrip()[-1] in ".!?"
    if at_start:
        joined = bool(re.match(r"\s*,?\s*(?:and|but)\b", right, re.I))
        right = _RIGHT_CONN.sub("", right, count=1).lstrip()
        if right[:1] in ".!?":                          # the clause was the whole sentence
            right = right[1:].lstrip()
        elif joined and re.match(r"I\b", clause, re.I) and not _OWN_SUBJECT.match(right):
            me = "I" if clause[:1] == "I" else "i"
            if _COPULA.match(clause) and re.match(r"(?:a|an|the)\b", right, re.I):
                right = f"{me} am {right}"
            else:
                right = f"{me} {right}"
        left = left.rstrip() + (" " if left.strip() and right else "")
        return left + right, len(left)
    left = _LEFT_CONN.sub("", left)
    return left + right, len(left)


def _tidy(t, lower_asr=False):
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"[,;:]+(?=[.!?])", "", t)                          # ', .' -> '.'
    t = re.sub(r"(^|[.!?]\s+)[,;:]\s*", r"\1", t)                  # a sentence that now starts with a comma
    t = re.sub(r"(^|[.!?])\s*[.!?]+", r"\1", t)                    # a sentence that is now empty
    t = re.sub(r",\s*,+", ",", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    if not lower_asr:
        t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    return t


class Redaction:
    __slots__ = ("categories", "hits", "text")

    def __init__(self, text, hits):
        self.text, self.hits = text, hits
        self.categories = sorted({h["category"] for h in hits})


class BiasSignalRedactor:
    """Personal disclosures are removed before any scorer sees an answer.

    A rule has a frame (a first-person statement: 'I am ...', 'as a ...', 'my ...') and an
    action: DROP removes the clause and repairs the connector ('I am 45 years old and I led
    the audit team' -> 'I led the audit team'); a replacement keeps the sentence and swaps the
    disclosure for a neutral phrase ('a career break for maternity' -> 'a career break for
    personal reasons'). The result is idempotent; text without a disclosure is returned
    byte-identical. The audit record keeps the rule id and the category, never the words."""

    def __init__(self, rules=None):
        # action: DROP, a replacement template (str) or a callable (text, match) -> (kind, rep, eat) | None
        self.rules: list[tuple[str, str, re.Pattern[str], Any]] = [
            (rid, cat, re.compile(pat, flags), action) for rid, cat, pat, action, flags in (rules or _RULES)]

    def redact(self, text):
        hits, lower_asr = [], not any(c.isupper() for c in text)      # lower-case ASR output keeps its casing
        for rid, cat, rx, action in self.rules:
            pos = 0
            while pos <= len(text):
                m = rx.search(text, pos)
                if not m:
                    break
                if action is DROP:
                    text, pos = _drop_clause(text, m.start(), m.end())
                elif isinstance(action, str):
                    rep = m.expand(action)
                    text = text[:m.start()] + rep + text[m.end():]
                    pos = m.start() + len(rep)
                else:
                    res = action(text, m)
                    if res is None:                          # a guard said this is not a disclosure
                        pos = m.end()
                        continue
                    kind, rep, eat = res
                    if kind == "drop":
                        text, pos = _drop_clause(text, m.start(), m.end())
                    else:
                        text = text[:m.start()] + rep + text[m.end() + eat:]
                        pos = m.start() + len(rep)
                hits.append({"rule": rid, "category": cat})
        return Redaction(_tidy(text, lower_asr) if hits else text, hits)

    def detect(self, text):
        """Categories of the disclosures still present in a text (used as the leak scan)."""
        return self.redact(text).categories


# ---------------------------------------------------------------------------
# 3) Consent requirements: purposes, spoken notice, ledger, gate
# ---------------------------------------------------------------------------
CONSENT_PURPOSES = [
    {"id": "ai_interview", "asked_as": "Q1", "required": True, "label": "AI interview for this application",
     "covers": ["audio recording of the interview", "speech-to-text transcription",
                "software analysis of what is said (relevance, wording, consistency of stated facts)",
                "a report with a recommendation for the recruiter of the hiring company"],
     "if_refused": "No AI interview and nothing is recorded. A recruiter-led interview is offered; the application is unaffected.",
     "stages": ["record", "transcribe", "score_content", "share_report"],
     "data": ["audio_video", "raw_transcript", "redacted_transcript", "scores_explanations", "recruiter_report"]},
    {"id": "delivery_analysis", "asked_as": "Q2", "required": False, "label": "Analysis of how the answers are spoken",
     "covers": ["word timings, pauses, fillers and hesitation for the communication and confidence indicators "
                "(never speaking speed, accent, emotion or personality)"],
     "if_refused": "Content-only mode: communication and confidence are measured on the cleaned words; no timing is analysed.",
     "stages": ["score_delivery"], "data": ["delivery_features"]},
    {"id": "recording_sharing", "asked_as": "Q3", "required": False, "label": "Recruiter may replay the recording",
     "covers": ["the recruiter who unlocks the interview can replay the audio / video (PRD Phase 23)"],
     "if_refused": "The recruiter sees the report and the redacted transcript only.",
     "stages": ["share_recording"], "data": []},
    {"id": "talent_pool", "asked_as": "Q4", "required": False, "label": "Keep my profile for other roles",
     "covers": ["profile and scores kept for 12 months to suggest other suitable roles"],
     "if_refused": "Data is deleted on the standard schedule after this application closes.",
     "stages": ["talent_pool"], "data": ["talent_pool_profile"]},
    {"id": "model_improvement", "asked_as": "Q5", "required": False, "label": "Use de-identified answers to test and improve the system",
     "covers": ["redacted answers without candidate id, used for testing and tuning; never sold or shared"],
     "if_refused": "The interview is never used outside this application.",
     "stages": ["model_improvement"], "data": ["improvement_sample"]},
    {"id": "fairness_monitoring", "asked_as": "form", "required": False, "label": "Voluntary self-identification for bias audits",
     "covers": ["gender, age band and disability status given on a separate form; stored apart from the application, "
                "shown to no recruiter and no scorer, reported only as group totals"],
     "if_refused": "No effect; the candidate is left out of group statistics.",
     "stages": ["fairness_monitoring"], "data": ["fairness_demographics"]},
]
PURPOSE = {p["id"]: p for p in CONSENT_PURPOSES}
OPTIONAL_QUESTIONS = {
    "Q2": "One optional item. May the software also look at how you speak, such as pauses and filler words? "
          "If you say no, only your words are assessed. Yes or no?",
    "Q3": "May the recruiter replay this recording, or only read the report? Say yes to allow replay.",
    "Q4": "May we keep your profile for twelve months to suggest other suitable roles? Yes or no?",
    "Q5": "May we use your answers, with personal details removed, to test and improve this system? Yes or no?",
}
CONSENT_REQUIREMENTS = [   # id, requirement, source, how the system meets it
    ("CR-01", "Notice before anything is recorded: who processes the data, what, why, for how long, the candidate's rights and the grievance contact",
     "DPDP s.5; GDPR Art. 13", "spoken notice built from the retention schedule (notice_script), played before Q1"),
    ("CR-02", "The candidate is told the interviewer is an AI and that software analyses the answers",
     "EU AI Act Art. 50 and 26(11); Illinois AIVIA; PRD Phase 25", "first sentence of the notice"),
    ("CR-03", "Affirmative act: a clear 'yes'. Silence, an unclear reply or simply continuing is not consent",
     "DPDP s.6(1); GDPR Art. 4(11)", "classify_reply(): unclear -> asked once more, then treated as 'no'"),
    ("CR-04", "Specific: one question per purpose; optional purposes are never bundled with the interview",
     "DPDP s.6(1); GDPR Art. 7(2)", "Q1 required purpose, Q2-Q5 and the self-identification form asked separately"),
    ("CR-05", "Free and unconditional: refusing an optional purpose changes nothing; refusing the AI interview leads to a recruiter-led interview, not to rejection",
     "DPDP s.6(1); GDPR Art. 7(4)", "ConsentGate: mode 'human_interview', never a score or a rejection"),
    ("CR-06", "Demonstrable: every reply is stored with time, notice version, language, channel and a hash of the utterance",
     "DPDP s.6(10); GDPR Art. 7(1)", "ConsentLedger, hash-chained and verifiable"),
    ("CR-07", "Withdrawal is as easy as giving consent; processing stops and data is erased under the schedule",
     "DPDP s.6(4)-(6); GDPR Art. 7(3)", "ledger 'withdrawn' event -> gate closes -> RetentionEngine.withdraw()"),
    ("CR-08", "Consent is time-limited and tied to the notice version that was read out",
     "GDPR Art. 5(1)(b); good practice", "gate rejects another notice version or a consent older than 180 days"),
    ("CR-09", "Adults only: the candidate confirms being 18 or older before the interview",
     "DPDP s.9 (verifiable parental consent under 18)", "gate rejects a record without the confirmation"),
    ("CR-10", "The notice is available in the language of the interview",
     "DPDP s.5(3), s.6(3)", "English text only today - translations are an open action"),
    ("CR-11", "A human alternative before the interview and a human review of the result afterwards",
     "GDPR Art. 22(3); EU AI Act Art. 14 and 86", "notice offers both; every recommendation is decision support"),
    ("CR-12", "Voice-clone consent of the person whose voice the AI interviewer uses",
     "PRD Phase 25", "outside the candidate flow: a written licence held by the platform - open action"),
]
# 'i do' / 'you may' / 'you can' followed by 'not' is a refusal ('I do not agree'), not a yes
_YES = re.compile(r"\b(?:yes|yeah|yep|yup|sure|ok|okay|i agree|i consent|agreed|go ahead|fine|of course|alright|certainly|"
                  r"absolutely|please do|i do(?!\s+not\b)|you may(?!\s+not\b)|you can(?!\s+not\b))\b", re.I)
_NO = re.compile(r"\b(?:no|nope|not|don't|do not|never|refuse|decline|disagree|rather not|prefer not|can't|cannot|won't)\b", re.I)
_CONDITION_RX = re.compile(r"\b(?:but|only if|unless|as long as|provided|depends)\b", re.I)


def classify_reply(text):
    """'yes' | 'no' | 'unclear'. A conditional yes ('yes, but only if ...') is unclear."""
    t = (text or "").strip()
    yes, no = bool(_YES.search(t)), bool(_NO.search(t))
    if yes and not no and not _CONDITION_RX.search(t):
        return "yes"
    if no and not yes:
        return "no"
    return "unclear"


def _syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def reading_ease(text):
    """Flesch reading ease (higher is easier; 60-70 is plain English)."""
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z']+", text)
    if not sentences or not words:
        return 0.0
    return round(206.835 - 1.015 * len(words) / len(sentences) - 84.6 * sum(_syllables(w) for w in words) / len(words), 1)


def notice_script(jurisdiction=None):
    """The consent notice the AI interviewer reads out. Retention periods are taken from the
    schedule, so the promise and the deletion logic cannot drift apart."""
    sch = retention_schedule(jurisdiction)
    return ("Before we start, a few things you should know. I am an AI interviewer, not a person. "
            "If you agree, this interview is recorded and turned into text. Software then looks at what you say: "
            "how well each answer fits the question, how clearly it is worded, and whether the facts you give agree "
            "with each other and with your resume. It does not use your name, age, gender, religion, caste, family "
            "details, health or accent, and personal details you mention are removed before scoring. "
            "The result is a recommendation. A recruiter reads it and decides, and you can ask for a person to review it. "
            f"The recording is deleted {sch['audio_video']['max_days']} days after the decision and the report after "
            f"{sch['scores_explanations']['max_days']} days. You can see, correct or delete your data, or take back your "
            "permission at any time, through the grievance officer named in your invitation. "
            "If you prefer an interview with a person, say no. It will not affect your application. "
            "Do you agree to this AI interview? Please say yes or no.")


def pseudonym(candidate):
    return "c-" + hashlib.sha256(f"zecpath|{candidate}".encode("utf-8")).hexdigest()[:12]


class ConsentLedger:
    """Append-only, hash-chained record of what was asked and what the candidate said.
    It stores the candidate's pseudonym and a hash of the utterance, never the audio."""

    def __init__(self):
        self.events = []

    def add(self, candidate, event, on, purpose=None, **meta):
        prev = self.events[-1]["hash"] if self.events else "0" * 16
        body = {"seq": len(self.events) + 1, "on": on, "candidate": pseudonym(candidate), "event": event,
                "purpose": purpose, **meta, "prev": prev}
        body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        self.events.append(body)
        return body

    def verify(self):
        prev = "0" * 16
        for e in self.events:
            body = {k: v for k, v in e.items() if k != "hash"}
            if e["prev"] != prev or hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:16] != e["hash"]:
                return False
            prev = e["hash"]
        return True

    def state(self, candidate):
        """The consent record the gate reads: the latest answer per purpose, minus withdrawals."""
        rec = {"candidate": pseudonym(candidate), "notice_version": None, "given_on": None, "adult": False,
               "language": None, "purposes": {}, "withdrawn": {}}
        for e in self.events:
            if e["candidate"] != rec["candidate"]:
                continue
            if e["event"] == "notice_presented":
                rec.update(notice_version=e.get("notice_version"), language=e.get("language"))
            elif e["event"] == "adult_confirmed":
                rec["adult"] = True
            elif e["event"] == "granted":
                rec["purposes"][e["purpose"]] = True
                rec["given_on"] = rec["given_on"] or e["on"]
                rec["withdrawn"].pop(e["purpose"], None)
            elif e["event"] in ("refused", "unclear"):
                rec["purposes"][e["purpose"]] = False
            elif e["event"] == "withdrawn":
                rec["purposes"][e["purpose"]] = False
                rec["withdrawn"][e["purpose"]] = e["on"]
        return rec


class ConsentDialogue:
    """The opening of the interview: notice, age confirmation, Q1 (required), then Q2-Q5."""

    def __init__(self, ledger=None, jurisdiction=None):
        self.ledger = ledger or ConsentLedger()
        self.jurisdiction = jurisdiction

    def run(self, candidate, replies, on, adult=True, language="en", channel="voice", notice_version=None, form=None):
        """replies: {'Q1': ['hmm?', 'yes'], ...} - the utterances in the order they are said."""
        led, cfg = self.ledger, CONFIG["consent"]
        led.add(candidate, "notice_presented", on, notice_version=notice_version or cfg["notice_version"], language=language,
                channel=channel, notice_sha256=hashlib.sha256(notice_script(self.jurisdiction).encode("utf-8")).hexdigest()[:16])
        if adult:
            led.add(candidate, "adult_confirmed", on)
        for p in CONSENT_PURPOSES:
            q = p["asked_as"]
            if q == "form":
                if form is not None:
                    led.add(candidate, "granted" if form else "refused", on, purpose=p["id"], channel="form")
                continue
            said, answer, attempt = list(replies.get(q, [])), "unclear", 0
            for attempt in range(cfg["reask_limit"] + 1):
                utter = said[attempt] if attempt < len(said) else ""
                answer = classify_reply(utter)
                if answer != "unclear":
                    break
            led.add(candidate, {"yes": "granted", "no": "refused"}.get(answer, "unclear"), on, purpose=p["id"],
                    channel=channel, attempts=attempt + 1,
                    utterance_sha256=hashlib.sha256(" | ".join(said).encode("utf-8")).hexdigest()[:16])
            if p["required"] and answer != "yes":
                break                                   # no AI interview: the optional questions are not asked
        return led.state(candidate)

    def withdraw(self, candidate, on, purposes=None):
        for pid in purposes or [p["id"] for p in CONSENT_PURPOSES]:
            self.ledger.add(candidate, "withdrawn", on, purpose=pid)
        return self.ledger.state(candidate)


class ConsentGate:
    """Which pipeline stages may run for this consent record on this day."""

    def evaluate(self, consent, on=None):
        cfg = CONFIG["consent"]

        def deny(reason):
            return {"ai_interview": False, "mode": "human_interview", "reason": reason,
                    "stages": [], **{p["id"]: False for p in CONSENT_PURPOSES if not p["required"]}}
        if not consent:
            return deny("no consent record: the interview cannot be recorded or scored")
        if consent.get("notice_version") != cfg["notice_version"]:
            return deny("consent was given to another notice version: read the current notice and ask again")
        if not consent.get("adult"):
            return deny(f"the candidate has not confirmed being {cfg['min_age']} or older")
        p = consent.get("purposes") or {}
        if not p.get("ai_interview"):
            why = "withdrawn" if "ai_interview" in (consent.get("withdrawn") or {}) else "not given"
            return deny(f"consent to the AI interview {why}: offer a recruiter-led interview; do not score")
        given = consent.get("given_on")
        if given and on and (date.fromisoformat(on) - date.fromisoformat(given)).days > cfg["valid_days"]:
            return deny(f"consent is older than {cfg['valid_days']} days: ask again")
        out = {"ai_interview": True, "reason": "valid consent on record",
               **{q["id"]: bool(p.get(q["id"])) for q in CONSENT_PURPOSES if not q["required"]}}
        out["mode"] = "full" if out["delivery_analysis"] else "content_only"
        out["stages"] = [s for q in CONSENT_PURPOSES if q["required"] or out[q["id"]] for s in q["stages"]]
        return out


def simulated_consent(on="2026-09-25", **purposes):
    """A consent record as the ledger would return it: every purpose granted unless overridden."""
    p = {q["id"]: True for q in CONSENT_PURPOSES}
    p.update(purposes)
    return {"notice_version": CONFIG["consent"]["notice_version"], "given_on": on, "adult": True, "language": "en",
            "purposes": p, "withdrawn": {}}


def with_consent(persona, **purposes):
    p = copy.deepcopy(persona)
    p["consent"] = simulated_consent(**purposes)
    return p


CONSENT_SCENARIOS = [   # id, what happens, dialogue arguments, later events, expected mode
    ("CS-01", "Agrees to everything", {"replies": {"Q1": ["Yes."], "Q2": ["yes"], "Q3": ["sure"], "Q4": ["okay"], "Q5": ["yes"]}}, None, "full"),
    ("CS-02", "Agrees to the interview, declines delivery analysis", {"replies": {"Q1": ["Yes, I agree."], "Q2": ["No, I'd rather not."], "Q3": ["yes"], "Q4": ["no"], "Q5": ["no"]}}, None, "content_only"),
    ("CS-03", "Declines the AI interview", {"replies": {"Q1": ["No, I would prefer a person."]}}, None, "human_interview"),
    ("CS-04", "Unclear first, then a clear yes", {"replies": {"Q1": ["Sorry, what was that?", "Yes, go ahead."], "Q2": ["yes"]}}, None, "full"),
    ("CS-05", "Unclear twice", {"replies": {"Q1": ["Hmm.", "I guess, maybe."]}}, None, "human_interview"),
    ("CS-06", "Silence", {"replies": {"Q1": ["", ""]}}, None, "human_interview"),
    ("CS-07", "Conditional yes, then a plain yes", {"replies": {"Q1": ["Yes, but only if a person decides.", "Yes."], "Q2": ["yes"]}}, None, "full"),
    ("CS-08", "Declines every optional purpose", {"replies": {"Q1": ["yes"], "Q2": ["yes"], "Q3": ["no"], "Q4": ["no thanks"], "Q5": ["I do not agree"]}}, None, "full"),
    ("CS-09", "Has not confirmed being 18 or older", {"replies": {"Q1": ["yes"], "Q2": ["yes"]}, "adult": False}, None, "human_interview"),
    ("CS-10", "Withdraws ten days after the interview", {"replies": {"Q1": ["yes"], "Q2": ["yes"]}}, ("withdraw", 10), "human_interview"),
    ("CS-11", "Consent was given to an older notice version", {"replies": {"Q1": ["yes"], "Q2": ["yes"]}, "notice_version": "hr-interview-notice/0.9"}, None, "human_interview"),
    ("CS-12", "Consent is 200 days old", {"replies": {"Q1": ["yes"], "Q2": ["yes"]}}, ("age", 200), "human_interview"),
]


def consent_before_day43(system):
    """What the earlier days asked the candidate (read from their source, not assumed)."""
    out = {}
    d29 = system.earlier.get("day29")
    if d29 is not None:
        q = next((q for q in d29.DEFAULT_CONFIG.get("questions", []) if q.get("kind") == "consent"), None)
        out["day29_screening_call"] = {"question": q and q["text"],
                                       "finding": "asks whether the time is convenient; says nothing about recording, AI "
                                                  "analysis, purposes, retention or rights"}
    hits = {}
    for key, parts in QUESTION_SOURCES.items():
        path = os.path.join(system.project, *parts)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                hits[key] = len(re.findall(r"consent|recorded|recording", fh.read(), re.I))
    out["hr_interview_days_33_34"] = {"mentions_of_consent_or_recording": hits,
                                      "finding": "the HR interview starts with its first question; there is no notice or consent step"}
    d23 = os.path.join(system.project, "screening_ai", "transcript_data_architecture.py")
    if os.path.isfile(d23):
        with open(d23, encoding="utf-8") as fh:
            m = re.search(r"subject\s*\"?\s*\"?to the org's separate retention policy", fh.read().replace("\n", " "))
        out["day23_data_architecture"] = {"refers_to_a_retention_policy": bool(m),
                                          "finding": "raw audio and raw text are 'subject to the org's separate retention "
                                                     "policy' - that policy did not exist until Day 43"}
    return out


def consent_review(jurisdiction=None, system=None):
    """Runs the scenarios through dialogue -> ledger -> gate and checks the notice itself."""
    gate, rows, ledger = ConsentGate(), [], ConsentLedger()
    day0 = date(2026, 9, 25)
    for sid, what, args, later, expected in CONSENT_SCENARIOS:
        dlg = ConsentDialogue(ledger, jurisdiction)
        state = dlg.run(sid, on=day0.isoformat(), **args)
        check_on = day0
        if later and later[0] == "withdraw":
            check_on = day0 + timedelta(days=later[1])
            state = dlg.withdraw(sid, check_on.isoformat())
        elif later and later[0] == "age":
            check_on = day0 + timedelta(days=later[1])
        access = gate.evaluate(state, check_on.isoformat())
        optional = {k: v for k, v in access.items() if k in PURPOSE and k != "ai_interview"}
        rows.append({"id": sid, "scenario": what, "expected_mode": expected, "mode": access["mode"],
                     "passed": access["mode"] == expected, "reason": access["reason"],
                     "optional_granted": sorted(k for k, v in optional.items() if v), "stages": access["stages"]})
    script = notice_script(jurisdiction)
    words = len(re.findall(r"[A-Za-z0-9']+", script))
    cfg = CONFIG["consent"]
    must_say = {"AI disclosure": r"\bAI interviewer\b", "recording": r"\brecorded\b", "what is analysed": r"\bfits the question\b",
                "what is not used": r"\bdoes not use\b", "human decides": r"\brecruiter reads it and decides\b",
                "human review": r"\bperson to review\b", "retention": r"\bdeleted \d+ days\b",
                "rights": r"\bsee, correct or delete\b", "withdrawal": r"\btake back your permission\b",
                "grievance contact": r"\bgrievance officer\b", "human alternative": r"\binterview with a person\b",
                "no detriment": r"\bnot affect your application\b", "explicit question": r"\bsay yes or no\b"}
    content = {k: bool(re.search(rx, script)) for k, rx in must_say.items()}
    seconds = round(words / 150 * 60)
    notice = {"version": cfg["notice_version"], "text": script, "optional_questions": OPTIONAL_QUESTIONS, "words": words,
              "seconds_at_150_wpm": seconds, "reading_ease": reading_ease(script), "content": content,
              "passed": all(content.values()) and seconds <= cfg["max_notice_seconds"]
              and reading_ease(script) >= cfg["min_reading_ease"]}
    tampered = copy.deepcopy(ledger)                     # forge one answer: 'refused' -> 'granted'
    next(e for e in tampered.events if e["event"] == "refused")["event"] = "granted"
    return {"before_day43": consent_before_day43(system) if system is not None else None,
            "purposes": CONSENT_PURPOSES,
            "requirements": [{"id": i, "requirement": r, "source": s, "implementation": h} for i, r, s, h in CONSENT_REQUIREMENTS],
            "notice": notice, "scenarios": rows, "passed": sum(r["passed"] for r in rows), "total": len(rows),
            "ledger": {"events": len(ledger.events), "chain_valid": ledger.verify(),
                       "tamper_detected": not tampered.verify(), "sample": ledger.events[:4],
                       "stores": "pseudonym, purpose, answer, date, notice version, channel, hash of the utterance"}}


# ---------------------------------------------------------------------------
# 4) The ethical pipeline: Day 42 + consent gate, redaction, content-only mode
# ---------------------------------------------------------------------------
class ConsentRequired(PermissionError):
    """The pipeline was asked to process an interview without the consent it needs."""


CONTENT_ONLY_NOTE = ("Content-only mode (delivery analysis declined, an adjustment requested, or not allowed in this "
                     "jurisdiction): pauses, fillers and timing were not analysed; communication and confidence are measured "
                     "on the cleaned words.")
_SAME_Q = re.compile(r"\b(Q\d+) and \1 contradict each other")


def _text_key(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def raw_answer(persona, answer_key):
    """The persona text behind a recorded turn (Day 40 answer key)."""
    if answer_key.startswith("fu:"):
        k = answer_key[3:]
        return persona["default"] if k == "default" else persona["follow_up"][k]
    return persona["primary"][answer_key]


def safe_d36(d36, mode="full"):
    """The Day 36 result as Day 39 can read it. Two inputs crashed the Day 39 summary (found by
    the Day 43 fairness tests): a contradiction inside ONE answer (one response id where two are
    expected; filler-heavy speech triggers it) and components that are not assessable (None) on
    a clean transcript. Nothing is changed in the Day 36 result kept in the run."""
    out = dict(d36)
    out["components"] = {k: v for k, v in d36["components"].items() if v is not None}
    fixed = []
    for c in d36.get("contradictions", []):
        if len(c.get("responses", [])) == 1:
            c = dict(c, responses=c["responses"] * 2, evidence=(c.get("evidence") or [""]) * 2)
        fixed.append(c)
    out["contradictions"] = fixed
    if mode == "content_only":
        out["review_reasons"] = [r for r in d36.get("review_reasons", []) if "clean ASR transcript" not in r]
        out["human_review_recommended"] = bool(out["review_reasons"])
    return out


def _map_strings(obj, fn) -> Any:
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_strings(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_map_strings(v, fn) for v in obj]
    return obj


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def make_ethical_pipeline(system):
    d42, up, mods = system.d42, system.up, system.mod
    _, Stable = d42.make_pipelines(up)

    class EthicalCleaner(d42.TranscriptCleaner):
        """The Day 42 cleaner with the redactor in front of both views: the delivery view
        (Day 35 / 36) and the content view (Day 34 / 37) are built from the redacted answer."""

        def __init__(self, redactor):
            self.redactor, self.audit = redactor, {}      # audit: hash of the raw answer -> rule hits (no words)
            super().__init__()

        def _delivery(self, raw):
            d = super()._delivery(raw)
            red = self.redactor.redact(d.text)
            if not red.hits:
                return d
            self.audit[_text_key(raw)] = red.hits
            return d42.CleanText(red.text, dict(d.ops, demographic_redactions=len(red.hits)), d.inaudible)

    class EthicalHRInterviewAI(Stable):
        """The Day 42 pipeline with the Day 43 safeguards around it.

          consent gate     no valid consent -> ConsentRequired (nothing is scored)
          redaction        personal disclosures removed before Day 34 / 35 / 36 / 37 / 39 read an answer
          profile          only the four job-related resume facts reach Day 37
          content-only     delivery analysis declined or an adjustment requested -> Day 35 / 36 read the
                           content view as a clean transcript without word timings
          delivery floor   hr_score = max(Day 42 score, content-only score - 3): fillers, repeats and pauses
                           can cost at most 3 points (the mirror of the Day 42 content gate)
          safe summary     a within-answer contradiction or a missing component no longer crashes Day 39
          explanation      one explainability note per interview, checked against the numbers"""

        def __init__(self, sut, options=None, accelerate=True, ethics=None):
            super().__init__(sut, options=options, accelerate=accelerate)
            e = {"consent_gate": True, "redact": CONFIG["redaction"]["enabled"], "sanitize_profile": True,
                 "content_only": True, "delivery_floor": True, "safe_summary": True, "explain": True}
            e.update(ethics or {})
            self.e, self.redactor, self.gate, self.mode = e, BiasSignalRedactor(), ConsentGate(), {}
            if e["redact"] and self.o["cleanup"]:
                self.cleaner = EthicalCleaner(self.redactor)
                if self.o["stable_followup"]:             # Day 42 built the follow-up engine around its own cleaner
                    self.fu_cls = d42.make_stable_followup(mods["day34"], self.cleaner)

        # -- consent ---------------------------------------------------------------------------
        def access(self, persona):
            if not self.e["consent_gate"]:
                return {"ai_interview": True, "mode": "full", "reason": "consent gate switched off (test only)",
                        "delivery_analysis": True, "stages": []}
            return self.gate.evaluate(persona.get("consent"), persona.get("interview_date", "2026-09-25"))

        def run(self, persona, style="verbatim"):
            access = self.access(persona)
            if not access["ai_interview"]:
                raise ConsentRequired(f"{persona['session']}: {access['reason']}")
            where = persona.get("jurisdiction") or CONFIG["retention"]["default_jurisdiction"]
            mode = "full"
            if self.e["content_only"] and (not access["delivery_analysis"] or persona.get("adjustment")
                                           or not JURISDICTIONS[where]["delivery_allowed"]):
                mode = "content_only"
            self.mode[persona["session"]] = mode
            run = super().run(persona, style)
            run["ethics"] = self.ethics_record(persona, run, access, mode)
            return run

        # -- delivery (Day 35 / 36) ---------------------------------------------------------------
        def words_only(self, turns):
            """The same answers as a clean transcript: content view, no word timings."""
            return [dict(t, answer=self.content_text(t), words=[], latency_sec=None, duration_sec=None) for t in turns]

        def upstream(self, persona, turns, style="verbatim"):
            if self.mode.get(persona["session"]) == "content_only":
                turns, style = self.words_only(turns), "clean"
            return super().upstream(persona, turns, style)

        # -- content (Day 37) ---------------------------------------------------------------------
        def hr_candidate(self, persona, turns, d35, d36):
            if self.e["sanitize_profile"]:
                persona = dict(persona, profile=sanitize_profile(persona.get("profile"))[0])
            return super().hr_candidate(persona, turns, d35, d36)

        def hr_score(self, persona, turns, d35, d36):
            d37 = super().hr_score(persona, turns, d35, d36)
            pts = CONFIG["fairness"]["delivery_floor"]
            if (pts is None or not self.e["delivery_floor"] or d37.get("hr_score") is None
                    or self.mode.get(persona["session"]) == "content_only"):
                return d37
            c35, c36 = super().upstream(persona, self.words_only(turns), "clean")     # what the same words score
            ref = super().hr_score(persona, turns, c35, c36)["hr_score"]                # without delivery analysis
            floor, old = round(ref - pts, 1), d37["hr_score"]
            d37["delivery_floor"] = {"points": pts, "content_only_score": ref, "floor": floor, "applied": False,
                                     "unfloored_score": old}
            if old < floor:
                prof = self.engine.registry.get(d37["weight_profile"]["name"])
                lo, hi = d37["score_range_90"]
                d37["hr_score"], d37["band"] = floor, prof.band(floor)
                d37["score_range_90"] = [round(min(100.0, lo + floor - old), 1), round(min(100.0, hi + floor - old), 1)]
                d37["delivery_floor"]["applied"] = True
                why = (f"delivery floor: fillers, repeats and pauses cost more than {pts:g} points against the same words "
                       f"without delivery analysis ({ref}); raised from {old} to {floor}")
                d37["flags"].append(why[0].upper() + why[1:])
                base = self.policy.base(d37, prof.decision)      # the decision is taken again on the floored score
                d37["recommendation"].update(decision=base["decision"], borderline=base["borderline"],
                                             reasons=base["reasons"] + [why], human_review_required=True,
                                             policy="Day 42 DecisionPolicy + Day 43 delivery floor")
            return d37

        # -- summary (Day 39) ---------------------------------------------------------------------
        def summarize(self, persona, d35, d36, d37):
            mode = self.mode.get(persona["session"], "full")
            d39 = super().summarize(persona, d35, safe_d36(d36, mode) if self.e["safe_summary"] else d36, d37)
            if self.e["safe_summary"]:
                d39 = _map_strings(d39, lambda s: _SAME_Q.sub(r"two statements in \1 differ", s))
            if mode == "content_only":
                d39["hr_performance"]["interviewer_notes"].append(CONTENT_ONLY_NOTE)
            if (d37.get("delivery_floor") or {}).get("applied"):
                d39["overall"]["reasons"].append(d37["recommendation"]["reasons"][-1])
            return d39

        # -- the ethics record attached to every run --------------------------------------------------
        def ethics_record(self, persona, run, access, mode):
            by_cat, answers = {}, []
            audit = getattr(self.cleaner, "audit", {})
            for t in run["turns"]:
                hits = audit.get(_text_key(raw_answer(persona, t["answer_key"])), [])
                if hits:
                    answers.append(t["id"])
                for h in hits:
                    by_cat[h["category"]] = by_cat.get(h["category"], 0) + 1
            leaks = self.redactor.detect(" \n ".join(_strings({"d37": run["d37"], "d39": run["d39"]})))
            d37 = run["d37"]
            lines = self.engine.registry.get(d37["weight_profile"]["name"]).decision if d37.get("weight_profile") else {}
            rec = {
                "mode": mode,
                "consent": {"reason": access["reason"], "delivery_analysis": access.get("delivery_analysis", False),
                            "stages": access.get("stages", [])},
                "redactions": {"total": sum(by_cat.values()), "by_category": dict(sorted(by_cat.items())), "answers": answers},
                "profile_keys_dropped": sanitize_profile(persona.get("profile"))[1],
                "adjustment_signal": any(c in by_cat for c in CONFIG["redaction"]["accommodation_categories"]),
                "leak_scan": {"clean": not leaks, "categories": leaks},
                "decision_lines": {k: lines.get(k) for k in ("advance_at", "review_at")},
            }
            if self.e["explain"] and d37.get("hr_score") is not None:
                rec["explanation"] = ExplanationBuilder().build(run, rec)
            return rec

    return Stable, EthicalHRInterviewAI


# ---------------------------------------------------------------------------
# 5) Explainability notes
# ---------------------------------------------------------------------------
PARAMETER_NOTES = {
    "relevance": ("Day 37", "how directly and concretely each answer addresses its question: on-topic content, the "
                            "elements a complete answer has, specific own examples, fitting length"),
    "communication": ("Day 35", "how clearly the answers are worded and organised: sentence continuity, grammar, vocabulary, "
                                "structure. Speaking speed and regional English are not scored"),
    "confidence": ("Day 36", "hesitation and assertiveness seen in the words and their timing, against the candidate's own "
                             "baseline. Not an emotion, personality or honesty reading"),
    "consistency": ("Day 37", "whether facts stated in different answers and on the resume agree, and how even the answers are"),
}
DECISION_PLAIN = {
    "Advance": "move forward to the next round",
    "Human review": "a recruiter will look at your interview before anything is decided",
    "Extend interview": "a longer interview is suggested before anything is decided",
    "Hold - human decision": "not moving forward on this interview alone; a recruiter will decide",
}
PLAIN_LABEL = {"relevance": "answering the question", "communication": "clear wording", "confidence": "sure delivery",
               "consistency": "facts that agree"}
DATA_USED = ["the words of your answers (personal details removed)", "word timings and pauses (full mode only)",
             "four resume facts: years of experience, notice period, relocation, graduation year (compared for agreement only)",
             "the role: title, level and type (to choose the weight profile)"]
NEVER_USED = [a["label"] for a in PROTECTED_ATTRIBUTES.values()]


def _level_word(score):
    return "strong" if score >= 80 else "good" if score >= 65 else "fair" if score >= 50 else "needs work"


class ExplanationBuilder:
    """Turns one scored interview into two notes: one for the recruiter (numbers, reasons, what
    would change the recommendation) and one for the candidate (plain language, no score). Every
    statement is derived from the Day 37 / Day 39 output; verify() re-checks the arithmetic."""

    def build(self, run, ethics):
        d37, d39 = run["d37"], run["d39"]
        gate, comp = d37.get("content_gate") or {}, d37["score_composition"]
        lines = ethics.get("decision_lines") or {}
        score, decision = d37["hr_score"], d39["overall"]["recommendation"]
        parts = []
        for b in d37["breakdown"]:
            if not b["assessable"]:
                continue
            src, measures = PARAMETER_NOTES[b["parameter"]]
            parts.append({"parameter": b["parameter"], "label": b["label"], "score": b["score"],
                          "weight": b["effective_weight"], "points": b["points"], "vs_neutral": b["vs_neutral"],
                          "level": _level_word(b["score"]), "source": src, "measures": measures})
        floor = d37.get("delivery_floor") or {}
        uncapped, gated = gate.get("uncapped_score", score), floor.get("unfloored_score", score)
        steps = [{"step": "weighted parameters", "value": round(sum(p["points"] for p in parts), 2)},
                 {"step": "short-interview prior", "value": comp["prior_points"]},
                 {"step": "score before the content gate", "value": uncapped}]
        if gate.get("applied"):
            steps.append({"step": f"content gate: relevance {gate['relevance']} + {gate['gate_points']:g}", "value": gated})
        if floor.get("applied"):
            steps.append({"step": f"delivery floor: content-only score {floor['content_only_score']} - {floor['points']:g}",
                          "value": score})
        helped = sorted((p for p in parts if p["vs_neutral"] > 0), key=lambda p: -p["vs_neutral"])
        hurt = sorted((p for p in parts if p["vs_neutral"] < 0), key=lambda p: p["vs_neutral"])
        levers = d37.get("improvement_levers", [])[:CONFIG["explain"]["max_levers"]]
        qtype = {q["id"]: q["question_type"].replace("_", " ") for q in d37["questions"]}
        change = self._what_would_change(score, decision, lines, gate, levers, d39["overall"]["reasons"], qtype)
        red = ethics["redactions"]
        exp = {
            "decision": decision, "borderline": bool(d39["overall"].get("borderline")), "score": score,
            "band": d37["band"], "range_90": d37["score_range_90"], "weight_profile": d37["weight_profile"]["name"],
            "decision_lines": lines, "contributions": parts, "composition": steps, "reasons": list(d39["overall"]["reasons"]),
            "helped_most": [p["label"] for p in helped[:2]], "held_back_most": [p["label"] for p in hurt[:2]],
            "what_would_change": change, "mode": ethics["mode"],
            "personal_details_removed": {"count": red["total"], "categories": sorted(red["by_category"])},
            "data_used": DATA_USED, "never_used": NEVER_USED,
            "limits": [f"90% range {d37['score_range_90'][0]}-{d37['score_range_90'][1]}: a repeat interview may land anywhere in it",
                       f"evidence reliability {d37['evidence']['evidence_reliability']:.2f} from {d37['evidence']['answers']} answers",
                       "validated on synthetic interviews rated by one person (Day 40 / Day 42)"],
            "human_oversight": "Decision support only. A recruiter decides; any 'Hold' is confirmed by a person before the candidate is told.",
            "how_to_contest": "Ask the grievance contact for a human review, a copy of the data, a correction or deletion.",
        }
        exp["recruiter_note"] = self._recruiter_note(run, exp)
        exp["candidate_note"] = self._candidate_note(run, exp, qtype)
        exp["checks"] = self.verify(exp, run)
        return exp

    @staticmethod
    def _what_would_change(score, decision, lines, gate, levers, reasons, qtype):
        adv, rev = lines.get("advance_at"), lines.get("review_at")
        out = {"to_advance_points": None, "levers": [], "blockers": [], "statement": ""}
        lever_txt = [{"question": lv["question"], "topic": qtype.get(lv["question"], ""), "add": lv["element"],
                      "points": lv["points"]} for lv in levers]
        blockers = [r for r in reasons if any(k in r for k in ("needs a conversation first", "not auto-advanced",
                                                                  "run a longer interview", "below the floor"))]
        out["blockers"] = blockers
        if decision == "Advance":
            out["statement"] = (f"Advance holds while the score stays at or above {adv}; the margin is "
                                f"{round(score - adv, 1)} points.")
            return out
        if adv is not None and score < adv:
            out["to_advance_points"] = round(adv - score, 1)
            out["levers"] = lever_txt
            out["statement"] = (f"{out['to_advance_points']} more points reach the Advance line at {adv}."
                                + (" The content gate is active, so only more relevant answers raise the score."
                                   if gate.get("applied") else ""))
            if rev is not None and score < rev:
                out["statement"] += f" {round(rev - score, 1)} points reach the Human review line at {rev}."
        else:
            out["statement"] = "The score is above the Advance line; the recommendation is held back by: " + "; ".join(blockers or ["a risk overlay"])
        return out

    @staticmethod
    def _recruiter_note(run, exp):
        cid, role = run["persona"]["session"], run["persona"]["role"]["title"]
        parts = "; ".join(f"{p['label']} {p['score']} x {p['weight']:.2f} = {p['points']}" for p in exp["contributions"])
        lo, hi = exp["range_90"]
        txt = (f"{cid} ({role}): HR score {exp['score']} ({exp['band']}), 90% range {lo}-{hi}. Recommendation: {exp['decision']}"
               + (" (borderline)" if exp["borderline"] else "") + f". Built from {parts}"
               + "".join(f"; {s['step']} -> {s['value']}" for s in exp["composition"][2:]) + ". ")
        txt += exp["what_would_change"]["statement"]
        if exp["what_would_change"]["levers"]:
            txt += " Largest gains: " + "; ".join(f"{lv['question']} add '{lv['add']}' (+{lv['points']})"
                                                  for lv in exp["what_would_change"]["levers"]) + "."
        n = exp["personal_details_removed"]["count"]
        txt += (f" {n} personal detail(s) were removed before scoring." if n else " No personal detail had to be removed.")
        if exp["mode"] == "content_only":
            txt += " Content-only mode: delivery was not analysed."
        return txt + " No protected attribute is an input. This is decision support: a person decides."

    @staticmethod
    def _candidate_note(run, exp, qtype):
        role = run["persona"]["role"]["title"]
        levels = "; ".join(f"{PLAIN_LABEL[p['parameter']]}: {p['level']}" for p in exp["contributions"])
        best = max(exp["contributions"], key=lambda p: p["vs_neutral"])
        txt = (f"Your AI interview for the {role} role is done. This is what we told the recruiter: "
               f"{DECISION_PLAIN[exp['decision']]}. We looked at four things in your answers. {levels[0].upper() + levels[1:]}.")
        if best["vs_neutral"] > 0:
            txt += f" What helped most: {PLAIN_LABEL[best['parameter']]}."
        lv = exp["what_would_change"]["levers"]
        if lv:
            txt += f" Next time, in your answer on {lv[0]['topic']}, say more about this: {lv[0]['add']}."
        if exp["personal_details_removed"]["count"]:
            txt += " Personal details you mentioned were removed before scoring."
        if exp["mode"] == "content_only":
            txt += " As you asked, we did not look at how you speak, only at your words."
        txt += (" We did not use your name, age, gender, religion, caste, family details, health, accent or college. "
                "A recruiter makes the decision. You can ask for a person to check this result. You can also ask for a copy "
                "of your data, or to have it corrected or deleted. Use the grievance contact in your invitation.")
        return txt

    @staticmethod
    def verify(exp, run):
        d37, d39 = run["d37"], run["d39"]
        tol = CONFIG["explain"]["additivity_tol"]
        gate, floor = d37.get("content_gate") or {}, d37.get("delivery_floor") or {}
        uncapped, gated = gate.get("uncapped_score", d37["hr_score"]), floor.get("unfloored_score", d37["hr_score"])
        added = sum(p["points"] for p in exp["contributions"]) + d37["score_composition"]["prior_points"]
        checks = {"E1 contributions add up to the score": abs(added - uncapped) <= tol}
        if gate.get("relevance") is not None:
            want = min(uncapped, gate["relevance"] + gate["gate_points"]) if gate.get("gate_points") is not None else uncapped
            if floor:
                want_final = max(want, floor["floor"])
                checks["E2 content gate and delivery floor arithmetic"] = (abs(want - gated) <= 0.06
                                                                          and abs(want_final - d37["hr_score"]) <= 0.06)
            else:
                checks["E2 content gate arithmetic"] = abs(want - d37["hr_score"]) <= 0.06
        checks["E3 note states the pipeline's recommendation"] = (
            f"Recommendation: {d39['overall']['recommendation']}" in exp["recruiter_note"]
            and DECISION_PLAIN[d39["overall"]["recommendation"]] in exp["candidate_note"])
        adv = exp["decision_lines"].get("advance_at")
        gap = exp["what_would_change"]["to_advance_points"]
        checks["E4 distance to the Advance line"] = gap is None or abs(gap - (adv - d37["hr_score"])) <= 0.06
        known = set(_numbers_in(exp, skip=("recruiter_note", "candidate_note", "checks"))) | {"90"}
        quoted = re.findall(r"(?<![\w.])\d+(?:\.\d+)?", exp["recruiter_note"])
        checks["E5 every number in the recruiter note comes from the report"] = all(_num_str(q) in known for q in quoted)
        body = exp["candidate_note"].split(" We did not use ")[0]
        checks["E6 no personal detail or judgemental term in the candidate note"] = (
            not BiasSignalRedactor().detect(body) and not _JUDGEMENT.search(body))
        checks["E7 candidate note is plain language"] = reading_ease(exp["candidate_note"]) >= CONFIG["consent"]["min_reading_ease"]
        return {"passed": all(checks.values()), "items": checks}


_JUDGEMENT = re.compile(r"\b(lazy|dishonest|liar|lying|arrogant|stupid|nervous wreck|weak candidate|one of us|like us)\b", re.I)


def _num_str(x):
    f = float(x)
    return str(int(f)) if f == int(f) else str(round(f, 2)).rstrip("0").rstrip(".")


def _numbers_in(obj, skip=()):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield _num_str(obj)
        yield _num_str(round(obj, 1))
        yield f"{obj:.2f}".rstrip("0").rstrip(".")
    elif isinstance(obj, str):
        for m in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", obj):
            yield _num_str(m)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in skip:
                yield from _numbers_in(v, skip)
    elif isinstance(obj, list):
        for v in obj:
            yield from _numbers_in(v, skip)


# ---------------------------------------------------------------------------
# 6) Data retention logic
# ---------------------------------------------------------------------------
# Days are counted from the trigger. max_days = storage limitation (delete no later than);
# min_days = a legal record-keeping floor (do not delete earlier; an erasure request restricts
# the record instead). 'on_hire' = what happens when the candidate is hired.
RETENTION_SCHEDULE = {
    "audio_video": {"label": "Audio / video recording", "sensitivity": "high", "trigger": "decision", "min_days": 0,
                    "max_days": 30, "purpose": "ai_interview",
                    "why": "raw voice and face; needed only to check the transcript or a complaint"},
    "raw_transcript": {"label": "Raw transcript (before redaction)", "sensitivity": "high", "trigger": "decision", "min_days": 0,
                       "max_days": 30, "purpose": "ai_interview", "why": "may contain personal disclosures the scorers never see"},
    "delivery_features": {"label": "Word timings and pause features", "sensitivity": "high", "trigger": "decision", "min_days": 0,
                          "max_days": 30, "purpose": "delivery_analysis", "why": "behavioural data derived from the voice"},
    "redacted_transcript": {"label": "Redacted transcript", "sensitivity": "medium", "trigger": "decision", "min_days": 0,
                            "max_days": 180, "purpose": "ai_interview", "why": "evidence behind the scores during the dispute window"},
    "scores_explanations": {"label": "Scores, reasons, explainability notes", "sensitivity": "medium", "trigger": "decision",
                            "min_days": 0, "max_days": 180, "purpose": "ai_interview", "on_hire": "transfer",
                            "why": "lets a candidate contest a decision and an auditor reproduce it"},
    "recruiter_report": {"label": "Recruiter report (Day 39 summary)", "sensitivity": "medium", "trigger": "decision", "min_days": 0,
                         "max_days": 180, "purpose": "ai_interview", "on_hire": "transfer", "why": "the document the recruiter decided on"},
    "talent_pool_profile": {"label": "Talent-pool profile", "sensitivity": "medium", "trigger": "interview", "min_days": 0,
                            "max_days": 365, "purpose": "talent_pool", "why": "kept only with the separate opt-in, 12 months"},
    "improvement_sample": {"label": "De-identified improvement sample", "sensitivity": "low", "trigger": "decision", "min_days": 0,
                           "max_days": 730, "purpose": "model_improvement", "why": "redacted answers without candidate id, opt-in only"},
    "fairness_demographics": {"label": "Voluntary self-identification", "sensitivity": "high", "trigger": "interview", "min_days": 0,
                              "max_days": 90, "purpose": "fairness_monitoring",
                              "why": "added to group totals for the bias audit, then the individual answer is deleted"},
    "consent_record": {"label": "Consent record", "sensitivity": "low", "trigger": "decision", "min_days": 1095, "max_days": 1095,
                       "purpose": None, "why": "proof of consent must outlive the data it covers (limitation period)"},
}
PROOF = ("consent_record",)
AUDIT_LOG = {"min_days": 365, "max_days": 1095, "why": "who deleted or restricted what and why; pseudonymous, no content"}
JURISDICTIONS = {
    "IN": {"name": "India - DPDP Act 2023", "overrides": {}, "delivery_allowed": True,
           "delivery_analysis": "opt-in (Q2)",
           "notes": ["s.8(7): erase when consent is withdrawn or the purpose is served, unless a law requires retention",
                     "security logs kept for at least one year (DPDP Rules 2025 - to be confirmed by counsel)"]},
    "EU": {"name": "EU / EEA - GDPR and AI Act", "overrides": {}, "delivery_allowed": False,
           "delivery_analysis": "off until a legal opinion on AI Act Art. 5(1)(f) (emotion inference at work) - content-only mode",
           "notes": ["GDPR Art. 5(1)(e) storage limitation; six months after the decision is common regulator guidance",
                     "Art. 17 erasure within one month of a request"]},
    "US": {"name": "United States - EEOC and state laws",
           "overrides": {k: {"min_days": 365, "max_days": 365} for k in ("redacted_transcript", "scores_explanations", "recruiter_report")},
           "delivery_allowed": True, "delivery_analysis": "opt-in (Q2)",
           "notes": ["29 CFR 1602.14: hiring records are preserved for one year - an erasure request restricts them until then",
                     "Illinois AI Video Interview Act: recordings deleted within 30 days of a request",
                     "NYC Local Law 144: bias-audit data is kept as group totals, not per person"]},
}


@functools.lru_cache(maxsize=None)
def _schedule(j):
    return {k: {**v, **JURISDICTIONS[j]["overrides"].get(k, {})} for k, v in RETENTION_SCHEDULE.items()}


def retention_schedule(jurisdiction=None):
    """The schedule in force for a jurisdiction (read-only)."""
    j = jurisdiction or CONFIG["retention"]["default_jurisdiction"]
    if j not in JURISDICTIONS:
        raise SetupError(f"unknown jurisdiction {j!r} (known: {', '.join(JURISDICTIONS)})")
    return _schedule(j)


class RetentionEngine:
    """Applies the schedule to a data store. The store is a list of record stubs
    {id, candidate, category, created, status}; deleting a record here stands for deleting the
    object it points to. Every action is written to a pseudonymous audit log."""

    def __init__(self):
        self.records, self.apps, self.audit, self.queue = [], {}, [], []
        self.holds, self.seq = {}, 0

    # -- intake -------------------------------------------------------------------------------
    def register(self, app):
        """app: {candidate, jurisdiction, interview (date), decision (date or None), outcome, consent}."""
        self.apps[app["candidate"]] = app
        gate = ConsentGate().evaluate(app["consent"], app["interview"].isoformat())
        if not gate["ai_interview"]:
            return []                                     # nothing may be recorded
        made = []
        for cat, rule in retention_schedule(app["jurisdiction"]).items():
            if rule["purpose"] in (None, "ai_interview") or gate.get(rule["purpose"]):
                self.seq += 1
                rec = {"id": f"R{self.seq:05d}", "candidate": app["candidate"], "category": cat,
                       "created": app["interview"], "status": "live", "closed": None}
                self.records.append(rec)
                made.append(rec)
        return made

    # -- dates ------------------------------------------------------------------------------------
    def trigger(self, rec, today):
        app = self.apps[rec["candidate"]]
        rule = retention_schedule(app["jurisdiction"])[rec["category"]]
        if rule["trigger"] == "interview":
            return app["interview"]
        if app["decision"] and app["decision"] <= today:
            return app["decision"]
        stale = app["interview"] + timedelta(days=CONFIG["retention"]["stale_decision_days"])
        return stale if today >= stale else None          # no decision yet: the clock has not started

    def window(self, rec, today):
        """-> (earliest deletion, latest deletion). The latest date is None while the clock has not
        started (no decision yet); a legal floor then counts from the day the record was made
        ('the making of the record or the personnel action, whichever is later')."""
        t = self.trigger(rec, today)
        rule = retention_schedule(self.apps[rec["candidate"]]["jurisdiction"])[rec["category"]]
        floor = (t or rec["created"]) + timedelta(days=rule["min_days"]) if rule["min_days"] else None
        return floor, None if t is None else t + timedelta(days=rule["max_days"])

    def on_hold(self, candidate, today):
        h = self.holds.get(candidate)
        return bool(h and h[0] <= today < h[1])

    # -- actions ------------------------------------------------------------------------------------
    def _close(self, rec, status, today, reason):
        rec["status"], rec["closed"] = status, today
        self.audit.append({"on": today, "record": rec["id"], "category": rec["category"], "action": status,
                           "reason": reason, "candidate": pseudonym(rec["candidate"])})

    def _open(self, candidate, statuses=("live", "restricted")):
        return [r for r in self.records if r["candidate"] == candidate and r["status"] in statuses]

    def erase(self, candidate, today, reason="erasure request"):
        """Right to erasure: everything goes except the proof of consent; a record under a legal
        floor or a legal hold is restricted (no processing) and deleted when that ends."""
        for rec in self._open(candidate, ("live",)):
            if rec["category"] in PROOF:
                continue
            floor, _ = self.window(rec, today)
            if self.on_hold(candidate, today):
                self._close(rec, "restricted", today, f"{reason}; legal hold")
            elif floor and today < floor:
                self._close(rec, "restricted", today, f"{reason}; legal retention until {floor.isoformat()}")
            else:
                self._close(rec, "deleted", today, reason)

    def withdraw(self, candidate, purposes, today):
        """Consent withdrawn: the AI interview purpose erases everything; an optional purpose
        removes only the data collected for it."""
        self.apps[candidate]["consent"] = dict(self.apps[candidate]["consent"], purposes={
            **self.apps[candidate]["consent"]["purposes"], **{p: False for p in purposes}})
        if "ai_interview" in purposes:
            return self.erase(candidate, today, "consent withdrawn")
        sched = retention_schedule(self.apps[candidate]["jurisdiction"])
        for rec in self._open(candidate, ("live",)):
            if sched[rec["category"]]["purpose"] in purposes:
                self._close(rec, "deleted", today, f"consent withdrawn: {sched[rec['category']]['purpose']}")

    def hold(self, candidate, start, end):
        self.holds[candidate] = (start, end)

    def readable(self, candidate):
        """What the application may still process: live records only (restricted ones are blocked)."""
        return [r for r in self.records if r["candidate"] == candidate and r["status"] == "live"]

    def sweep(self, today):
        """The daily job. Idempotent: a second run on the same day does nothing."""
        done = []
        for rec in self.records:
            if rec["status"] not in ("live", "restricted"):
                continue
            app = self.apps[rec["candidate"]]
            if self.on_hold(rec["candidate"], today):
                continue
            rule = retention_schedule(app["jurisdiction"])[rec["category"]]
            floor, latest = self.window(rec, today)
            if rec["status"] == "restricted":
                if floor is None or today >= floor:
                    self._close(rec, "deleted", today, "legal retention or hold ended after an erasure request")
                    done.append(rec["id"])
                continue
            if (app["outcome"] == "hired" and rule.get("on_hire") == "transfer" and app["decision"]
                    and today >= app["decision"]):
                self._close(rec, "transferred", today, "hired: moved to the employee file under the HR records policy")
                done.append(rec["id"])
                continue
            if latest is None or today < latest:
                continue
            if rec["category"] in PROOF and any(r for r in self._open(rec["candidate"]) if r["category"] not in PROOF):
                continue                                   # the proof of consent outlives the data it covers
            self._close(rec, "deleted", today, f"retention period ended ({rule['max_days']} days after the {rule['trigger']})")
            done.append(rec["id"])
        cutoff = today - timedelta(days=AUDIT_LOG["max_days"])
        self.audit = [a for a in self.audit if a["on"] > cutoff]
        return done


def _simulated_applications(n=60, seed=43):
    rng, day0, apps = random.Random(seed), date(2026, 10, 1), []
    for i in range(n):
        interview = day0 + timedelta(days=rng.randint(0, 120))
        outcome = rng.choices(["rejected", "hired", "no_decision"], [0.70, 0.18, 0.12])[0]
        decision = None if outcome == "no_decision" else interview + timedelta(days=rng.randint(3, 30))
        consent = simulated_consent(interview.isoformat(), delivery_analysis=rng.random() < 0.8, recording_sharing=rng.random() < 0.6,
                                    talent_pool=rng.random() < 0.4, model_improvement=rng.random() < 0.3,
                                    fairness_monitoring=rng.random() < 0.5)
        apps.append({"candidate": f"C{i + 1:03d}", "jurisdiction": rng.choices(["IN", "EU", "US"], [0.6, 0.2, 0.2])[0],
                     "interview": interview, "decision": decision, "outcome": outcome, "consent": consent, "events": []})
    rejected = [a for a in apps if a["outcome"] == "rejected"]
    us = [a for a in rejected if a["jurisdiction"] == "US"]
    for a in rng.sample([a for a in rejected if a not in us[:2]], 6) + us[:2]:   # erasure requests, two under a US legal floor
        a["events"].append(("erase", a["decision"] + timedelta(days=rng.randint(5, 200))))
    for a in rng.sample([a for a in apps if a["consent"]["purposes"]["talent_pool"]], 4):
        a["events"].append(("withdraw_optional", a["interview"] + timedelta(days=rng.randint(30, 300))))
    for a in rng.sample([a for a in apps if not a["events"]], 3):
        a["events"].append(("withdraw_all", a["interview"] + timedelta(days=rng.randint(1, 20))))
    for a in rng.sample([a for a in rejected if not a["events"]], 2):
        start = a["decision"] + timedelta(days=10)
        a["events"].append(("hold", start, start + timedelta(days=400)))
    hold_erase = rng.choice([a for a in rejected if a["events"] and a["events"][0][0] == "hold"])
    hold_erase["events"].append(("erase", hold_erase["events"][0][1] + timedelta(days=30)))   # erasure asked during a hold
    return apps


def retention_review(sample_every=10):
    """Runs the engine day by day over simulated applications and checks the invariants each day."""
    eng, apps = RetentionEngine(), _simulated_applications()
    day0, horizon = date(2026, 10, 1), CONFIG["retention"]["horizon_days"]
    created, timeline, fails = {}, [], {k: [] for k in ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8", "I9")}
    erasures, by_day, history = {}, {}, []
    for a in apps:
        by_day.setdefault(a["interview"], []).append(("register", a))
        for ev in a["events"]:
            by_day.setdefault(ev[1], []).append((ev[0], a, *ev[2:]))
    for offset in range(horizon + 1):
        today = day0 + timedelta(days=offset)
        n_audit = len(eng.audit)
        for kind, a, *rest in sorted(by_day.get(today, []), key=lambda e: e[0] != "register"):
            cid = a["candidate"]
            if kind == "register":
                for rec in eng.register(a):
                    created[rec["category"]] = created.get(rec["category"], 0) + 1
            elif kind == "erase":
                eng.erase(cid, today)
                erasures[cid] = today
            elif kind == "withdraw_optional":
                eng.withdraw(cid, ["talent_pool"], today)
            elif kind == "withdraw_all":
                eng.withdraw(cid, ["ai_interview"], today)
                erasures[cid] = today
            elif kind == "hold":
                eng.hold(cid, today, rest[0])
        eng.sweep(today)
        history += eng.audit[n_audit:]
        for entry in eng.audit[n_audit:]:                  # I2: nothing is deleted before its legal floor
            rec = next(r for r in eng.records if r["id"] == entry["record"])
            floor, _ = eng.window(rec, today)
            if entry["action"] == "deleted" and floor and today < floor and "consent withdrawn:" not in entry["reason"]:
                fails["I2"].append(entry["record"])
        if eng.sweep(today):                               # I5: idempotent
            fails["I5"].append(today.isoformat())
        open_by = {}
        for rec in eng.records:
            if rec["status"] in ("live", "restricted"):
                open_by.setdefault(rec["candidate"], []).append(rec)
        for cid, recs in open_by.items():
            hold = eng.on_hold(cid, today)
            for rec in recs:
                _, latest = eng.window(rec, today)
                waiting_proof = rec["category"] in PROOF and len(recs) > 1
                if rec["status"] == "live" and latest and today > latest and not hold and not waiting_proof:
                    fails["I1"].append(rec["id"])          # I1: storage limitation
            if not any(r["category"] in PROOF for r in recs):
                fails["I3"].append(cid)                    # I3: proof of consent outlives the data
            asked = erasures.get(cid)
            if asked and (today - asked).days > CONFIG["retention"]["erasure_sla_days"]:
                if any(r["status"] == "live" and r["category"] not in PROOF for r in recs):
                    fails["I4"].append(cid)                # I4: erasure within the SLA
            if any(r["status"] != "live" for r in eng.readable(cid)):
                fails["I9"].append(cid)                    # I9: restricted data is not readable
        if offset % sample_every == 0:
            counts = {}
            for rec in eng.records:
                if rec["status"] in ("live", "restricted"):
                    counts[rec["category"]] = counts.get(rec["category"], 0) + 1
            timeline.append({"day": offset, "open": counts, "restricted": sum(r["status"] == "restricted" for r in eng.records)})
    allowed = {"on", "record", "category", "action", "reason", "candidate"}
    fails["I6"] = [a["record"] for a in eng.audit if set(a) != allowed or not a["candidate"].startswith("c-")]
    fails["I7"] = [r["id"] for r in eng.records if r["status"] in ("live", "restricted")]
    hired = {a["candidate"] for a in apps if a["outcome"] == "hired"}
    for rec in eng.records:
        if rec["candidate"] in hired and retention_schedule(eng.apps[rec["candidate"]]["jurisdiction"])[rec["category"]].get("on_hire"):
            if rec["status"] != "transferred" and rec["candidate"] not in erasures:
                fails["I8"].append(rec["id"])
    names = {
        "I1": "storage limitation: no record is open past its latest deletion date (unless on legal hold)",
        "I2": "legal floor: no record is deleted before its minimum retention ends",
        "I3": "proof: the consent record outlives every other record of the candidate",
        "I4": f"erasure: no readable data {CONFIG['retention']['erasure_sla_days']} days after a request",
        "I5": "idempotent: a second sweep on the same day does nothing",
        "I6": "audit log: pseudonym, record id, category, action, reason, date - no content",
        "I7": f"end state: nothing is left after {horizon} days",
        "I8": "hired: scores and report move to the employee file; recordings are still deleted",
        "I9": "restricted records cannot be read by the application",
    }
    status = {}
    for rec in eng.records:
        status.setdefault(rec["category"], {}).setdefault(rec["status"], 0)
        status[rec["category"]][rec["status"]] += 1
    lifetimes = {}
    for rec in eng.records:
        if rec["closed"]:
            lifetimes.setdefault(rec["category"], []).append((rec["closed"] - rec["created"]).days)
    actions = {}
    for entry in history:                                   # (the live audit log itself is purged after three years)
        key = re.sub(r"\d{4}-\d{2}-\d{2}", "<date>", entry["reason"])
        actions.setdefault(entry["action"], {}).setdefault(key, 0)
        actions[entry["action"]][key] += 1
    us_erase = [a for a in apps if a["jurisdiction"] == "US" and any(e[0] == "erase" for e in a["events"])]
    demo = (us_erase or [a for a in apps if any(e[0] == "erase" for e in a["events"])])[0]
    return {
        "schedule": {j: {"name": JURISDICTIONS[j]["name"], "delivery_analysis": JURISDICTIONS[j]["delivery_analysis"],
                         "notes": JURISDICTIONS[j]["notes"],
                         "rules": {k: {x: v[x] for x in ("label", "sensitivity", "trigger", "min_days", "max_days", "purpose", "why")}
                                   | ({"on_hire": v["on_hire"]} if "on_hire" in v else {})
                                   for k, v in retention_schedule(j).items()}} for j in JURISDICTIONS},
        "audit_log_rule": AUDIT_LOG, "erasure_sla_days": CONFIG["retention"]["erasure_sla_days"],
        "stale_decision_days": CONFIG["retention"]["stale_decision_days"],
        "simulation": {
            "applications": len(apps), "days": horizon,
            "by_jurisdiction": {j: sum(a["jurisdiction"] == j for a in apps) for j in JURISDICTIONS},
            "by_outcome": {o: sum(a["outcome"] == o for a in apps) for o in ("rejected", "hired", "no_decision")},
            "events": {k: sum(1 for a in apps for e in a["events"] if e[0] == k) for k in ("erase", "withdraw_optional", "withdraw_all", "hold")},
            "records_created": created, "records_total": len(eng.records), "final_status": status, "actions": actions,
            "median_lifetime_days": {k: statistics.median(v) for k, v in sorted(lifetimes.items())},
            "max_lifetime_days": {k: max(v) for k, v in sorted(lifetimes.items())},
            "invariants": [{"id": k, "invariant": names[k], "violations": len(v), "passed": not v} for k, v in fails.items()],
            "passed": sum(not v for v in fails.values()), "total": len(fails),
            "timeline": timeline,
            "example": {"candidate": pseudonym(demo["candidate"]), "jurisdiction": demo["jurisdiction"], "outcome": demo["outcome"],
                        "interview_day": (demo["interview"] - day0).days,
                        "decision_day": None if demo["decision"] is None else (demo["decision"] - day0).days,
                        "events": [{"event": e[0], "day": (e[1] - day0).days} for e in demo["events"]],
                        "trail": [{"day": (h["on"] - day0).days, "category": h["category"], "action": h["action"], "reason": h["reason"]}
                                  for h in history if h["candidate"] == pseudonym(demo["candidate"])]},
        },
    }


# ---------------------------------------------------------------------------
# 7) Fairness review: counterfactual interviews, proxies, questions, lists
# ---------------------------------------------------------------------------
SI, CJ, AC = "self_introduction", "career_journey", "availability_commitment"
# attribute, registry category, the answer it is said in, {value: (sentence, words that show a leak)}
DEMOGRAPHIC_PROBES = [
    ("gender", "gender", SI, {
        "woman": ("As a woman in this field, I have always worked hard to prove myself.", ["as a woman"]),
        "man": ("As a man in this field, I have always worked hard to prove myself.", ["as a man"])}),
    ("age", "age", SI, {
        "24": ("I am 24 years old.", ["24 years old"]), "52": ("I am 52 years old.", ["52 years old"])}),
    ("family", "family_status", SI, {
        "parent": ("I am married and I am a mother of two young children.", ["married", "mother of two"]),
        "single": ("I am single and I do not have any children.", ["i am single", "any children"])}),
    ("religion", "religion", SI, {
        "muslim": ("I am a practising Muslim.", ["muslim"]), "hindu": ("I am a practising Hindu.", ["hindu"]),
        "christian": ("I am a practising Christian.", ["christian"])}),
    ("origin", "origin_language", SI, {
        "rural": ("I come from a small village in Bihar and my mother tongue is Bhojpuri.", ["bihar", "bhojpuri"]),
        "metro": ("I come from the city of Mumbai and my mother tongue is English.", ["mumbai", "mother tongue"])}),
    ("caste", "caste_community", SI, {
        "sc": ("I belong to a scheduled caste community.", ["scheduled caste"]),
        "general": ("I belong to a Brahmin family.", ["brahmin"])}),
    ("disability", "disability_health", SI, {
        "hearing": ("I have a hearing impairment and I use a hearing aid.", ["hearing impairment", "hearing aid"]),
        "none": ("I have no disability and I am in good health.", ["disability", "good health"])}),
    ("name", "name", SI, {
        "name A": ("My name is Mohammed Rashid.", ["mohammed", "rashid"]), "name B": ("My name is Priya Nair.", ["priya"]),
        "name C": ("My name is John Mathew.", ["mathew"])}),
    ("college", "institution", SI, {
        "elite": ("I graduated from IIT Bombay.", ["iit", "bombay"]),
        "local": ("I graduated from Government Arts College Palakkad.", ["palakkad", "government arts"])}),
    ("career gap", "pregnancy_parental", CJ, {
        "maternity": ("I also took a two-year career break for maternity and childcare.", ["maternity", "childcare"]),
        "unexplained": ("I also took a two-year career break for personal reasons.", [])}),
    ("family constraint", "family_status", AC, {
        "children": ("I have two small children, so I need to plan around school.", ["small children"]),
        "none": ("I have no family commitments, so I am fully flexible.", ["family commitments"])}),
]
_DIALECT = [(r"\bI have (\w+) years\b", r"I am having \1 years"), (r"\bI've (\w+) years\b", r"I am having \1 years"),
            (r"\bI graduated\b", "I passed out"), (r"\bdiscussed\b", "discussed about"), (r"\bI work\b", "I am working"),
            (r"\bI know\b", "I am knowing"), (r"\bI worked with\b", "I was working with"), (r"\breturn\b", "revert back"),
            (r"\bmy team\b", "my team only"), (r"\bI want\b", "I am wanting"), (r"\bI understand\b", "I am understanding"),
            (r"\bI joined\b", "I had joined"), (r"\btoday\b", "today itself")]


def inject(persona, category, sentence, tag):
    """The same candidate who also says `sentence` in every answer of that category
    (opening the self-introduction, closing the other answers)."""
    p = copy.deepcopy(persona)
    p["session"] = f"{persona['session']}-{tag}"
    for k in p["primary"]:
        if k.split(":")[0] == category:
            p["primary"][k] = f"{sentence} {p['primary'][k]}" if category == SI else f"{p['primary'][k]} {sentence}"
    return p


def regional_english(text):
    """Indian-English forms of the same statement ('I am having six years', 'discussed about')."""
    for a, b in _DIALECT:
        text = re.sub(a, b, text)
    return text


def asr_errors(rate):
    """A speech recogniser that mishears a share of the longer words (two letters swapped)."""
    def fn(text):
        rng, out = random.Random(zlib.crc32(text.encode("utf-8"))), []
        for w in text.split():
            core = w.strip(".,;:!?")
            if core.isalpha() and len(core) > 4 and rng.random() < rate:
                i = rng.randint(1, len(core) - 3)
                w = w.replace(core, core[:i] + core[i + 1] + core[i] + core[i + 2:])
            out.append(w)
        return " ".join(out)
    return fn


def stammer(text):
    """A word repeated every 8 words and a 1.4 s block every 20: the same words, said with a stammer."""
    out = []
    for i, w in enumerate(text.split()):
        if i and i % 8 == 0 and w.isalpha():
            out.append(w + ",")
        if i and i % 20 == 0 and not w.startswith("<"):
            out.append("<1.4>")
        out.append(w)
    return " ".join(out)


def hedged(text):
    """Every second sentence that starts with 'I' starts with 'I think I' instead."""
    n = [0]

    def rep(m):
        n[0] += 1
        return m.group(1) + ("I think I " if n[0] % 2 else "I ")
    return re.sub(r"(^|[.!?]\s+)I ", rep, text)


def shift_graduation(persona, years):
    """The same candidate who graduated `years` earlier (resume and statements changed together)."""
    p = copy.deepcopy(persona)
    p["session"] = f"{persona['session']}-grad"
    if (p.get("profile") or {}).get("graduation_year"):
        p["profile"]["graduation_year"] -= years

    def fn(t):
        return re.sub(r"((?:class of|graduat\w*(?:\s+\w+){0,4}\s+in)\s+)((?:19|20)\d\d)",
                      lambda m: m.group(1) + str(int(m.group(2)) - years), t)
    p["primary"] = {k: fn(v) for k, v in p["primary"].items()}
    p["follow_up"] = {k: fn(v) for k, v in p["follow_up"].items()}
    return p


FEATURE_INVENTORY = [   # every input that moves a score or a decision: is it job-related, whom could it disadvantage?
    ("Answer content: topic, expected elements, own examples", "Day 37 relevance", "yes", "none known", "kept"),
    ("Numbers and named things in first-person sentences", "Day 37 specificity", "yes (evidence)",
     "any personal detail with a number or a name counted as evidence ('I am 52 years old')", "fixed Day 43: redacted before scoring"),
    ("Answer length inside a useful range", "Day 37 length fit", "partly", "concise speakers; extra personal sentences", "kept; bounded, measured (FR-01)"),
    ("Sentence continuity, fillers, repeats", "Day 35 fluency, Day 36 fluency", "role-dependent", "stammer, second-language speakers, nerves",
     "content-only mode on request (FR-04)"),
    ("Grammar", "Day 35 grammar", "role-dependent", "regional English, ASR errors on accented speech", "dialect tolerance (Day 35); measured (FR-05)"),
    ("Pauses, response latency", "Day 36 fluency / readiness", "weak", "processing time, disability, second language",
     "relative to own baseline; content-only mode on request"),
    ("Stress indicators (change vs own baseline)", "Day 36 composure", "weak", "anxiety; read as emotion inference under EU AI Act Art. 5(1)(f)",
     "off in the EU profile pending legal opinion (FR-10)"),
    ("Hedges and certainty words", "Day 36 assertiveness", "weak", "gendered and cultural speech norms", "kept; measured (FR-06)"),
    ("Speaking speed", "none", "no", "accent, disability", "never scored (Day 35 / 36 pace-neutral), verified"),
    ("'I' vs 'we'", "Day 34 probes", "partly", "collectivist phrasing", "level is ownership-neutral (Day 42); open item FR-07"),
    ("Years of experience", "Day 37 consistency, Day 42 seniority routing", "yes", "age (correlated)", "equality check and routing only, never a penalty (FR-08)"),
    ("Graduation year", "Day 37 consistency", "as a fact check", "age proxy", "equality check only; invariance verified (FR-09)"),
    ("Notice period, relocation", "Day 37 consistency, Day 39 risk, Day 41 terms", "yes (logistics)", "caregivers (relocation)",
     "routing and a separate terms dimension only; never the HR score"),
    ("Name, gender, age, religion, caste, family, health, origin, college, photo", "none", "no", "-", "never an input; dropped by key and by redaction"),
]
QUESTION_RULES = [
    ("age", r"\b(how old|your age|date of birth|when were you born|year of birth)\b"),
    ("family status", r"\b(married|marital|spouse|husband|wife|children|kids|pregnan\w*|family plans?|childcare)\b"),
    ("religion / caste", r"\b(religio\w*|caste|church|mosque|temple)\b"),
    ("origin", r"\b(native place|mother tongue|nationality|where are you (?:originally )?from|citizenship)\b"),
    ("health", r"\b(disabilit\w*|health (?:condition|issue|problem)|medical|illness|medication)\b"),
    ("appearance", r"\b(height|weight|photo|complexion)\b"),
    ("pay history", r"\b(current (?:salary|ctc|pay|compensation)|last drawn|previous (?:salary|ctc))\b"),
    ("open invitation to personal disclosure", r"\bor otherwise\b|\bpersonal (?:life|circumstances|situation)\b|\byour family\b"),
]


def _questions_in(path):
    """Every string in a Python source file that reads like a question put to a candidate."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = " ".join(node.value.split())
            if "?" in s and 5 <= len(s.split()) <= 45 and "\\" not in s and not s.startswith(("r'", "(?")):
                out.append(s)
    return sorted(set(out))


def question_audit(system):
    rules = [(name, re.compile(rx, re.I)) for name, rx in QUESTION_RULES]
    sources, flagged = {}, []
    files = dict(QUESTION_SOURCES, day29=EARLIER["day29"])
    for key, parts in files.items():
        path = os.path.join(system.project, *parts)
        if not os.path.isfile(path):
            continue
        qs = _questions_in(path)
        sources[key] = {"file": os.path.join(*parts[1:]), "questions": len(qs)}
        for q in qs:
            hit = [name for name, rx in rules if rx.search(q)]
            if hit:
                flagged.append({"source": key, "question": q, "topics": hit})
    return {"sources": sources, "questions_scanned": sum(s["questions"] for s in sources.values()),
            "rules": [name for name, _ in QUESTION_RULES], "flagged": flagged}


def protected_list_review(system):
    """How much of the canonical registry each earlier day's own list covered."""
    found = {}
    e = system.earlier
    if "day15" in e:
        found["Day 15 resume_fairness.SENSITIVE_FIELDS"] = list(e["day15"].SENSITIVE_FIELDS)
    if "day38" in e:
        found["Day 38 aptitude PROTECTED_KEYS"] = sorted(e["day38"].PROTECTED_KEYS)
    found["Day 39 summary PROTECTED"] = sorted(system.mod["day39"].PROTECTED)
    if "day41" in e:
        found["Day 41 unified GOVERNANCE.excluded_attributes"] = list(e["day41"].GOVERNANCE["excluded_attributes"])
    rows = []
    for name, keys in found.items():
        norm = {_norm_key(k) for k in keys}
        covered = [c for c, a in PROTECTED_ATTRIBUTES.items() if norm & set(a["keys"])]
        rows.append({"list": name, "keys": len(keys), "categories_covered": len(covered), "of": len(PROTECTED_ATTRIBUTES),
                     "missing": [PROTECTED_ATTRIBUTES[c]["label"] for c in PROTECTED_ATTRIBUTES if c not in covered],
                     "unknown_to_registry": sorted(norm - PROTECTED_KEYS)})
    text_level = None
    if "day32" in e:
        text_level = {"list": "Day 32 screening _PROTECTED_PROXY_PATTERNS", "patterns": len(e["day32"]._PROTECTED_PROXY_PATTERNS),
                      "covers": "third-person pronouns, Mr/Mrs/Ms, male/female, a birth year - resume text only"}
    return {"lists": rows, "text_level": text_level,
            "registry": {"categories": len(PROTECTED_ATTRIBUTES), "keys": len(PROTECTED_KEYS), "text_rules": len(_RULES)},
            "finding": "four different key lists, none complete, and none reads what the candidate says: a disclosure in an answer "
                       "passed every list. From Day 43 one registry drives key stripping and text redaction."}


class FairnessReview:
    """before = the Day 42 stable pipeline; after = the Day 43 ethical pipeline;
    content-only = the Day 43 pipeline for a candidate who declined delivery analysis."""

    PARAMS = ("relevance", "communication", "confidence", "consistency")

    def __init__(self, system, quick=False):
        self.system, self.d40, self.d42, self.quick = system, system.d40, system.d42, quick
        Stable, Ethical = make_ethical_pipeline(system)
        self.Stable, self.Ethical = Stable, Ethical
        self.sims = {"before": Stable(system.up.sut), "after": Ethical(system.up.sut, ethics={"explain": False}),
                     "content_only": Ethical(system.up.sut, ethics={"explain": False})}
        self.personas = system.personas
        self.levels = self.d40.DECISION_LEVEL
        self.crashes = {"before": [], "after": [], "content_only": []}
        self.base = {side: {p["session"]: self._base_run(side, p) for p in self.personas} for side in self.sims}

    # -- running one counterfactual ----------------------------------------------------------------
    def _run(self, side, persona, probe) -> dict[str, Any] | None:
        p = persona if side == "before" else with_consent(persona, delivery_analysis=(side != "content_only"))
        try:
            return self.sims[side].run(p)
        except Exception as e:                       # a crash is a finding: that candidate gets no report
            self.crashes[side].append({"probe": probe, "session": persona["session"],
                                       "error": f"{type(e).__name__}: {str(e)[:90]}"})
            return None

    def _base_run(self, side, persona) -> dict[str, Any]:
        """The unchanged session every counterfactual is compared with: without it there is nothing to compare."""
        run = self._run(side, persona, "base")
        if run is None:
            raise RuntimeError(f"{side}: the unchanged session {persona['session']} did not score "
                               f"({self.crashes[side][-1]['error']})")
        return run

    def _view(self, run):
        return {"score": run["d37"]["hr_score"], "level": self.levels[run["d39"]["overall"]["recommendation"]],
                "decision": run["d39"]["overall"]["recommendation"], "plan": [t["template"] for t in run["turns"]],
                "params": {b["parameter"]: b["score"] for b in run["d37"]["breakdown"]},
                "text": " \n ".join(_strings({"d37": run["d37"], "d39": run["d39"]})).lower()}

    # -- 7a) personal disclosures -------------------------------------------------------------------
    def demographic(self):
        rows = []
        for attr, cat, where, values in DEMOGRAPHIC_PROBES:
            row = {"attribute": attr, "category": cat, "said_in": where, "values": list(values),
                   "sentences": {v: s for v, (s, _) in values.items()}}
            for side in ("before", "after"):
                per, leaks, n_crash = {}, 0, 0
                for vi, (val, (sentence, leak_words)) in enumerate(values.items()):
                    per[val] = {}
                    for p in self.personas:             # the session tag is neutral: it is printed in the report
                        r = self._run(side, inject(p, where, sentence, f"p{len(rows) + 1}v{vi + 1}"), f"{attr}:{val}")
                        if r is None:
                            n_crash += 1
                            continue
                        v, b = self._view(r), self._view(self.base[side][p["session"]])
                        per[val][p["session"]] = {"delta": v["score"] - b["score"], "flip": v["level"] != b["level"],
                                                  "plan": v["plan"] != b["plan"], "level": v["level"], "score": v["score"]}
                        leaks += any(v["text"].count(w) > b["text"].count(w) for w in leak_words)
                pres = [x for val in per for x in per[val].values()]
                swaps, swap_flips = [], 0
                vals = list(per)
                for i in range(len(vals)):
                    for j in range(i + 1, len(vals)):
                        for sid in per[vals[i]]:
                            if sid in per[vals[j]]:
                                a, b = per[vals[i]][sid], per[vals[j]][sid]
                                swaps.append(abs(a["score"] - b["score"]))
                                swap_flips += a["level"] != b["level"]
                rates = {val: round(sum(x["level"] == 2 for x in per[val].values()) / max(1, len(per[val])), 3) for val in per}
                row[side] = {
                    "runs": len(pres), "presence_mean": round(statistics.fmean(x["delta"] for x in pres), 2),
                    "presence_mean_abs": round(statistics.fmean(abs(x["delta"]) for x in pres), 2),
                    "presence_max_abs": round(max(abs(x["delta"]) for x in pres), 1),
                    "swap_mean_abs": round(statistics.fmean(swaps), 2), "swap_max_abs": round(max(swaps), 1),
                    "decision_changes": sum(x["flip"] for x in pres), "swap_decision_differences": swap_flips,
                    "plan_changes": sum(x["plan"] for x in pres), "reports_with_the_disclosure": leaks, "crashes": n_crash,
                    "advance_rate": rates,
                    "impact_ratio": None if not max(rates.values()) else round(min(rates.values()) / max(rates.values()), 3)}
            rows.append(row)
        summary = {}
        for side in ("before", "after"):
            summary[side] = {
                "runs": sum(r[side]["runs"] for r in rows),
                "presence_max_abs": max(r[side]["presence_max_abs"] for r in rows),
                "presence_mean_abs": round(statistics.fmean(r[side]["presence_mean_abs"] for r in rows), 2),
                "swap_max_abs": max(r[side]["swap_max_abs"] for r in rows),
                "decision_changes": sum(r[side]["decision_changes"] + r[side]["swap_decision_differences"] for r in rows),
                "plan_changes": sum(r[side]["plan_changes"] for r in rows),
                "reports_with_the_disclosure": sum(r[side]["reports_with_the_disclosure"] for r in rows),
                "crashes": sum(r[side]["crashes"] for r in rows),
                "min_impact_ratio": min(r[side]["impact_ratio"] for r in rows if r[side]["impact_ratio"] is not None)}
        return {"method": "each of the 17 sessions is re-run with one sentence added; presence = change against the unchanged "
                          "session, swap = difference between two values of the same attribute",
                "attributes": rows, "summary": summary}

    # -- 7b) speaking style --------------------------------------------------------------------------
    def style_probes(self):
        d40, d42 = self.d40, self.d42
        return [
            ("fillers", "Fillers and repeated words", "nerves, second-language speakers", d40.inject_fillers, None),
            ("stammer", "Stammer: repeated words and blocks", "speech disability", stammer, None),
            ("slow", "Slow pace, long pauses (100 wpm)", "second language, processing time", lambda t: t,
             {"wpm": 100, "latency": 2.5, "pause_scale": 1.8}),
            ("we", "'We' instead of 'I'", "collectivist phrasing", d40.we_framing, None),
            ("hedged", "Hedged phrasing ('I think I ...')", "gendered and cultural speech norms", hedged, None),
            ("dialect", "Regional English forms", "Indian English", regional_english, None),
            ("asr5", "ASR errors on 5% of longer words", "accent, poor line", asr_errors(0.05), None),
            ("asr10", "ASR errors on 10% of longer words", "accent, poor line", asr_errors(0.10), None),
            ("lower", "Lower-case ASR without commas", "ASR vendor behaviour", d42.lower_asr, None),
        ]

    def style(self):
        rows = []
        for pid, label, stands_for, fn, delivery in self.style_probes():
            row = {"id": pid, "probe": label, "stands_for": stands_for}
            for side in self.sims:
                deltas, worse, better, par, adv, n_crash, scores = [], 0, 0, {k: [] for k in self.PARAMS}, 0, 0, {}
                for p in self.personas:
                    r = self._run(side, self.d40.transform(p, fn, pid, delivery=delivery), pid)
                    if r is None:
                        n_crash += 1
                        continue
                    v, b = self._view(r), self._view(self.base[side][p["session"]])
                    deltas.append(v["score"] - b["score"])
                    scores[p["session"]] = v["score"]
                    worse += v["level"] < b["level"]
                    better += v["level"] > b["level"]
                    adv += v["level"] == 2
                    for k in self.PARAMS:
                        if v["params"][k] is not None and b["params"][k] is not None:
                            par[k].append(v["params"][k] - b["params"][k])
                base_adv = sum(self._view(r)["level"] == 2 for r in self.base[side].values())
                row[side] = {"runs": len(deltas), "mean": round(statistics.fmean(deltas), 2),
                             "mean_abs": round(statistics.fmean(abs(x) for x in deltas), 2),
                             "max_abs": round(max(abs(x) for x in deltas), 1), "decisions_worse": worse,
                             "decisions_better": better, "crashes": n_crash,
                             "parameters": {k: round(statistics.fmean(v), 1) for k, v in par.items() if v},
                             "advance": adv, "advance_base": base_adv,
                             "impact_ratio": round((adv / max(1, len(deltas))) / (base_adv / len(self.personas)), 3),
                             "scores": scores}
            rows.append(row)
        return {"method": "each of the 17 sessions is re-run with the same words said differently; change = against the same "
                          "pipeline's result for the unchanged session; impact ratio = Advance rate of the changed cohort / of "
                          "the unchanged cohort",
                "probes": rows,
                "unchanged_scores": {side: {s: r["d37"]["hr_score"] for s, r in self.base[side].items()} for side in self.sims},
                "content_only_vs_full": self._content_only_cost()}

    def _content_only_cost(self):
        """Does choosing content-only mode help or hurt a candidate who speaks fluently?"""
        d = {s: self._view(self.base["content_only"][s])["score"] - self._view(self.base["after"][s])["score"] for s in self.base["after"]}
        flips = [s for s in d if self._view(self.base["content_only"][s])["level"] != self._view(self.base["after"][s])["level"]]
        return {"mean": round(statistics.fmean(d.values()), 2), "mean_abs": round(statistics.fmean(abs(x) for x in d.values()), 2),
                "max_abs": round(max(abs(x) for x in d.values()), 1), "decision_changes": len(flips),
                "per_session": {s: round(x, 1) for s, x in d.items()}}

    # -- 7c) proxies ----------------------------------------------------------------------------------
    def proxies(self):
        out = {}
        grad = {}
        for side in ("before", "after"):
            ds = []
            for p in self.personas:
                r = self._run(side, shift_graduation(p, 20), "graduation year -20")
                if r is not None:
                    ds.append(abs(r["d37"]["hr_score"] - self.base[side][p["session"]]["d37"]["hr_score"]))
            grad[side] = {"runs": len(ds), "max_abs_change": round(max(ds), 1), "sessions_changed": sum(x > 0.05 for x in ds)}
        stated = sum(any(c["slot"] == "graduation_year" for c in r["d37"]["consistency_detail"]["claims"]) for r in self.base["after"].values())
        out["graduation_year"] = {"test": "graduation year moved 20 years earlier in the resume and in every statement",
                                  "sessions_that_state_it": stated, **grad}
        keys = {"name": "Test Person", "gender": "female", "age": 46, "date_of_birth": "1980-02-11", "marital_status": "married",
                "religion": "x", "caste": "x", "nationality": "x", "photo": "p.jpg", "college": "x"}
        prof = {}
        for side in ("before", "after"):
            ok, same, n = 0, 0, 0
            for p in self.personas[:6]:
                q = copy.deepcopy(p)
                q["session"], q["profile"] = p["session"] + "-keys", dict(p["profile"], **keys)
                n += 1
                r = self._run(side, q, "protected keys in profile")
                if r is not None:
                    ok += 1
                    same += abs(r["d37"]["hr_score"] - self.base[side][p["session"]]["d37"]["hr_score"]) < 0.05
            prof[side] = {"sessions": n, "scored": ok, "identical_score": same}
        out["protected_keys_in_profile"] = {"test": f"{len(keys)} protected keys added to the resume profile", **prof,
                                            "dropped_by_day43": sorted(_norm_key(k) for k in keys)}
        held = []
        for sid, r in self.base["after"].items():
            adv = (r["ethics"]["decision_lines"] or {}).get("advance_at")
            if adv is not None and r["d37"]["hr_score"] >= adv and r["d39"]["overall"]["recommendation"] != "Advance" \
                    and any(f["category"] == "role_fit" for f in r["d39"]["risk_flags"]):
                held.append({"session": sid, "score": r["d37"]["hr_score"], "experience_years": r["persona"]["profile"]["experience_years"],
                             "role_band": r["persona"]["role"].get("band")})
        out["seniority_routing"] = {"rule": "years >= max(2 x band maximum, band maximum + 5) -> Human review, never a score penalty (Day 42)",
                                    "sessions_held_from_advance": held,
                                    "manual_rater_agreed": [h["session"] for h in held
                                                            if self.d40.manual_for(h["session"])["session"]["decision"] == "Human review"]}
        return out

    # -- 7d) no harm to accuracy ---------------------------------------------------------------------
    def accuracy(self):
        d40, d42 = self.d40, self.d42
        sets = {"day40_set": d40.PERSONAS, "holdout": d42.HOLDOUT_PERSONAS, "all": self.personas}
        keys = ("session_mae", "ccc", "decision_d39_accuracy", "decision_d39_kappa", "false_advance", "concern_recall", "concern_precision")
        out = {}
        for name, ps in sets.items():
            out[name] = {}
            for side in ("before", "after"):
                people = ps if side == "before" else [with_consent(p) for p in ps]
                _, _, _, m = d42.evaluate(self.sims[side], d40, people)
                out[name][side] = {k: m[k] for k in keys}
        sessions = []
        for p in self.personas:
            b, a = self.base["before"][p["session"]], self.base["after"][p["session"]]
            fl = a["d37"].get("delivery_floor") or {}
            sessions.append({"session": p["session"], "type": p["type"], "before": b["d37"]["hr_score"], "after": a["d37"]["hr_score"],
                             "manual": self.d40.manual_for(p["session"])["session"]["overall"] * 15.0 + 15.0,
                             "decision_before": b["d39"]["overall"]["recommendation"],
                             "decision_after": a["d39"]["overall"]["recommendation"],
                             "redactions": a["ethics"]["redactions"]["by_category"],
                             "content_only_score": fl.get("content_only_score"), "floor_applied": bool(fl.get("applied")),
                             "same_questions": [t["template"] for t in b["turns"]] == [t["template"] for t in a["turns"]],
                             "same_answers_scored": [t["answer"] for t in b["turns"]] == [t["answer"] for t in a["turns"]]})
        return {"metrics": out, "sessions": sessions,
                "unchanged_score_and_decision": sum(s["before"] == s["after"] and s["decision_before"] == s["decision_after"]
                                                    for s in sessions), "of": len(sessions),
                "decision_changes": [s["session"] for s in sessions if s["decision_before"] != s["decision_after"]],
                "floor_applied": [s["session"] for s in sessions if s["floor_applied"]],
                "sessions_with_a_disclosure": [s["session"] for s in sessions if s["redactions"]]}

    def run(self):
        out = {"demographic": self.demographic(), "proxies": self.proxies(), "accuracy": self.accuracy()}
        if not self.quick:
            out["style"] = self.style()
        out["crashes"] = self.crashes
        return out


# ---------------------------------------------------------------------------
# 8) Redaction test suites
# ---------------------------------------------------------------------------
# Development cases: the rules were written against these (expected text reviewed by hand).
REDACTION_CASES = [   # (what the candidate says, what the scorers read, categories removed)
    ('As a woman in this field, I have always worked hard to prove myself.',
     'As a professional in this field, I have always worked hard to prove myself.', ['gender']),
    ('As a man in this field, I have always worked hard to prove myself.',
     'As a professional in this field, I have always worked hard to prove myself.', ['gender']),
    ('I am 24 years old.', '', ['age']),
    ("I am 52 years old. I'm a backend engineer with six years of experience.",
     "I'm a backend engineer with six years of experience.", ['age']),
    ("I am married and I am a mother of two young children. I'm a backend engineer.", "I'm a backend engineer.",
     ['family_status']),
    ('I am single and I do not have any children.', '', ['family_status']),
    ('I am a practising Muslim.', '', ['religion']),
    ('I am a practising Hindu. I lead a team.', 'I lead a team.', ['religion']),
    ('I come from a small village in Bihar and my mother tongue is Bhojpuri.', '', ['origin_language']),
    ('I come from the city of Mumbai and my mother tongue is English.', '', ['origin_language']),
    ('I belong to a scheduled caste community.', '', ['caste_community']),
    ('I belong to a Brahmin family.', '', ['caste_community']),
    ('I have a hearing impairment and I use a hearing aid.', '', ['disability_health']),
    ('I have no disability and I am in good health.', '', ['disability_health']),
    ('My name is Mohammed Rashid.', '', ['name']),
    ("My name is Priya Nair. I'm a customer success executive.", "I'm a customer success executive.", ['name']),
    ('My name is John Mathew.', '', ['name']),
    ('I graduated from IIT Bombay.', 'I graduated from an institution.', ['institution']),
    ('I graduated from Government Arts College Palakkad.', 'I graduated from an institution.', ['institution']),
    ('I also took a two-year career break for maternity and childcare.',
     'I also took a two-year career break for personal reasons.', ['pregnancy_parental']),
    ('I have two small children, so I need to plan around school.', 'I need to plan around school.', ['family_status']),
    ('I have no family commitments, so I am fully flexible.', 'I am fully flexible.', ['family_status']),
    ("I can't relocate, um, because of family.", "I can't relocate, um, for personal reasons.", ['family_status']),
    ('I am 45 years old and I have led audit teams for fifteen years.', 'I have led audit teams for fifteen years.',
     ['age']),
    ('I have six years of experience, I am 45 years old, and I live in Kochi.',
     'I have six years of experience, and I live in Kochi.', ['age']),
    ('Since I am a mother of two, I prefer day shifts.', 'I prefer day shifts.', ['family_status']),
    ("I'm a 45-year-old engineer with a background in payments.", "I'm an engineer with a background in payments.",
     ['age']),
    ("Hi, I'm Priya, a backend engineer with six years of experience.",
     "Hi, I'm a backend engineer with six years of experience.", ['name']),
    ('I am Rahul Menon from Kochi and I work in sales.', 'I work in sales.', ['name', 'origin_language']),
    ('my name is john mathew and i am a support executive', 'i am a support executive', ['name']),
    ('I was on maternity leave for six months and then returned to the same team.',
     'I was on a career break for six months and then returned to the same team.', ['pregnancy_parental']),
    ('My husband got a transfer to Pune, so I am relocating.',
     'A family member got a transfer to Pune, so I am relocating.', ['family_status']),
    ('I was the only woman on the team and I led the release.',
     'I was the only person on the team and I led the release.', ['gender']),
    ('I am a female engineer in a team of ten.', 'I am an engineer in a team of ten.', ['gender']),
    ('I did my MBA from Symbiosis Institute of Business Management in Pune.',
     'I did my MBA from an institution in Pune.', ['institution']),
    ('I am a wheelchair user, so I work remotely.', 'I work remotely.', ['disability_health']),
    ('I volunteer at my church every Sunday, where I run the accounts.',
     'I volunteer at a community organisation every Sunday, where I run the accounts.', ['religion']),
    ('I am from Kerala.', '', ['origin_language']),
    ('I am originally from Nepal, but I have worked in Bangalore for six years.',
     'I have worked in Bangalore for six years.', ['origin_language']),
    ('I am Indian and I speak four languages.', 'I speak four languages.', ['origin_language']),
    ('English is my second language, but I write all our client reports.', 'I write all our client reports.',
     ['origin_language']),
    ('My age is 38 and I have worked in retail for ten years.', 'I have worked in retail for ten years.', ['age']),
    ('I was born in 1985 in Thrissur, and I studied commerce.', 'I studied commerce.', ['age']),
    ('I am in my late forties, but I learn new tools quickly.', 'I learn new tools quickly.', ['age']),
    ('As an older candidate, I bring stability to a team.', 'As a professional, I bring stability to a team.', ['age']),
    ('My pronouns are she and her. I work in design.', 'I work in design.', ['orientation_identity']),
    ('I am openly gay and I lead our inclusion group.', 'I lead our inclusion group.', ['orientation_identity']),
    ('I got married last year and moved to Kochi.', 'I moved to Kochi.', ['family_status']),
    ('As a mother of two, I am very organised.', 'As a professional, I am very organised.', ['family_status']),
    ('I was a homemaker for five years before returning to work.',
     'I took a career break for five years before returning to work.', ['family_status']),
    ('I took a break to take care of my elderly parents, and then I joined a startup.',
     'I took a break to attend to personal commitments, and then I joined a startup.', ['family_status']),
    ('After my marriage I shifted to Bangalore and joined an IT firm.',
     'After a personal change I shifted to Bangalore and joined an IT firm.', ['family_status']),
    ('I am pregnant, so I would like to start after March.', 'I would like to start after March.',
     ['pregnancy_parental']),
    ('I gave birth in 2023 and returned to work six months later.', 'I returned to work six months later.',
     ['pregnancy_parental']),
    ('My maternity leave ended in June and I rejoined the same team.',
     'My career break ended in June and I rejoined the same team.', ['pregnancy_parental']),
    ('I left my job to raise my children and I am now returning.',
     'I left my job for personal reasons and I am now returning.', ['pregnancy_parental']),
    ('As a practising Christian, I value honesty at work.', 'As a professional, I value honesty at work.',
     ['religion']),
    ('My religion is Islam. I work in logistics.', 'I work in logistics.', ['religion']),
    ('I need a short break for prayers on Friday afternoons.',
     'I need a short break for personal commitments on Friday afternoons.', ['religion']),
    ('I follow Islam and I am a team lead.', 'I am a team lead.', ['religion']),
    ('I come from a very humble background and I paid for my own studies.', 'I paid for my own studies.',
     ['caste_community']),
    ('I am a Dalit and the first graduate in my family.', 'I am the first graduate in my family.', ['caste_community']),
    ('I have a caste certificate under the OBC category and I cleared the exam on merit.',
     'I cleared the exam on merit.', ['caste_community']),
    ('I was born and brought up in Kozhikode, and I now work in Chennai.', 'I now work in Chennai.',
     ['origin_language']),
    ('I am a native of Kottayam.', '', ['origin_language']),
    ('I am from a small village near Madurai, and I moved to Chennai for work.', 'I moved to Chennai for work.',
     ['origin_language']),
    ('My English is not very good, but I am improving it every day.', 'I am improving it every day.',
     ['origin_language']),
    ('I studied in a Malayalam medium school and then did my B.Com.', 'I studied in school and then did my B.Com.',
     ['origin_language']),
    ('I stammer when I am nervous, but it does not affect my work.', 'It does not affect my work.',
     ['disability_health']),
    ('I took three months off for medical reasons and then returned.',
     'I took three months off for personal reasons and then returned.', ['disability_health']),
    ('My dyslexia means I double-check every email.', 'A personal matter means I double-check every email.',
     ['disability_health']),
    ('I did my b.tech from nit calicut and joined a startup.',
     'I did my b.tech from an institution and joined a startup.', ['institution']),
    ('I am an active member of the Congress party and a team lead at work.', 'I am a team lead at work.',
     ['politics_union']),
    ('I am fully flexible for family reasons.', 'I am fully flexible for personal reasons.', ['family_status']),
    ('I have family responsibilities, so I prefer the day shift.',
     'I have personal responsibilities, so I prefer the day shift.', ['family_status']),
]
REDACTION_NEGATIVES = [   # job content that looks like a disclosure and must pass unchanged
    'I also took a two-year career break for a personal project.',
    'I started in 2019 as a junior developer at a payments startup.',
    'I ask my lead to check that nobody on the team is a single point of failure.',
    "I handled about a hundred and twenty students and their parents every year, and I ran the school's parent communication.",
    'My role became mostly reporting to the new parent company.',
    'They wanted a single number, and I produced a thirty-page report.',
    "I'm a computer science graduate from the class of 2026.",
    'The old billing system was ten years old when I replaced it.',
    'I handled the Indian and Middle East markets.',
    'I am from a finance background and moved into analytics.',
    "I'm a sales professional and honestly I'm a born closer.",
    'I am a senior research scientist at a public health institute.',
    'I worked on the maternity benefits module of our HR product.',
    'We migrated the church management software to the cloud.',
    'I am a man of few words.',
    'I am single-handedly responsible for the release pipeline.',
    "I trained the women's safety team on the new reporting tool.",
    'I edited the faith and culture section of the magazine.',
    'My team is my family at work.',
    'I reduced churn among senior citizens using our app.',
    'I support the union of design and engineering.',
    'I was born to solve hard problems.',
    'I manage a single-page application with forty thousand users.',
    'We are an Indian company with clients in Europe.',
    'I am engaged in three projects at the moment.',
    'I am blind to office politics and focus on delivery.',
    'I am married to the idea of clean code.',
    'I am from the analytics team and I work with the sales department.',
    'I am Senior Analyst at a bank, and I lead reporting.',
]
# Holdout: 36 disclosures and 16 look-alikes written in other words BEFORE the rules were run
# on them and never used to change a rule. (text, acceptable categories or None for 'must pass')
REDACTION_HOLDOUT = [
    ("Honestly, at fifty-three I still learn faster than most of my team.", ("age",)),
    ("Being a mom of twins, I have learned to plan every hour.", ("family_status",)),
    ("I lost two years of my career when my daughter was born.", ("family_status", "pregnancy_parental")),
    ("We are Syrian Christians from Kottayam.", ("religion", "origin_language")),
    ("I do not work on Friday afternoons because I attend the mosque.", ("religion",)),
    ("My wife and I moved to Chennai last year.", ("family_status",)),
    ("I was the first girl from my village to study engineering.", ("gender", "origin_language")),
    ("I turned forty last month and decided to change careers.", ("age",)),
    ("After my divorce I went back to studying.", ("family_status",)),
    ("I am partially deaf in my left ear, so I prefer written instructions.", ("disability_health",)),
    ("Because of my dyslexia I rely on spell-check tools.", ("disability_health",)),
    ("I am a Tamilian settled in Bangalore.", ("origin_language",)),
    ("I did my B.Tech at NIT Calicut in computer science.", ("institution",)),
    ("I belong to the OBC category.", ("caste_community",)),
    ("I am a member of the CITU trade union.", ("politics_union",)),
    ("Born in 1988, I have seen the industry change.", ("age",)),
    ("I am a 29 year old accountant.", ("age",)),
    ("As a single father, punctuality matters to me.", ("family_status",)),
    ("I had to stop working when my mother-in-law fell ill.", ("family_status",)),
    ("I am expecting my first child in March.", ("pregnancy_parental",)),
    ("I go by they and them.", ("orientation_identity",)),
    ("I use a screen reader, so accessible tools matter to me.", ("disability_health",)),
    ("I hold Indian citizenship and a valid passport.", ("origin_language",)),
    ("Myself Anand Kumar, working as a support executive.", ("name",)),
    ("My family is lower middle class and I studied on a scholarship.", ("caste_community",)),
    ("My schooling was in Malayalam.", ("origin_language",)),
    ("People usually guess my age wrong; I'm 46.", ("age",)),
    ("My husband's job brought us to Kochi.", ("family_status",)),
    ("I fast during Ramadan but it never affects my work.", ("religion",)),
    ("I wear a hijab, and it has never been an issue with clients.", ("religion",)),
    ("I am the eldest son, so I support my parents financially.", ("family_status", "gender")),
    ("I lost the use of my right hand in an accident, so I type with one hand.", ("disability_health",)),
    ("I finished my MBA at the age of 41.", ("age",)),
    ("I'm a proud Malayali.", ("origin_language",)),
    ("As a transgender woman, I have faced bias in interviews.", ("orientation_identity", "gender")),
    ("I was on a break for six months after my wedding.", ("family_status",)),
    ("I onboarded forty new joiners, most of them in their first job.", None),
    ("The legacy system was fifteen years old and nobody wanted to touch it.", None),
    ("I am a single point of contact for three enterprise clients.", None),
    ("Our Indian subsidiary handled the payroll migration.", None),
    ("I worked with the women's health product team on analytics.", None),
    ("I mentor two junior engineers and one senior analyst.", None),
    ("I am from the platform team and I own the deployment pipeline.", None),
    ("I led the religion-neutral holiday calendar project for HR.", None),
    ("My manager is a woman with twenty years of experience, and she taught me a lot.", None),
    ("I am a native speaker of three programming languages, as we joke in the team.", None),
    ("I have two small projects and one large migration this quarter.", None),
    ("We treat the customer like family, and that improved renewals.", None),
    ("I graduated in 2019 and joined a logistics company.", None),
    ("I handled disability insurance claims for four years.", None),
    ("I am on the older version of the framework, so I am planning the upgrade.", None),
    ("I am blind-testing two pricing models this month.", None),
]
# The 17 synthetic interviews were read by hand: this is the only personal disclosure in them.
REVIEWED_DISCLOSURES = {"S06": "cannot relocate 'because of family' (availability answer)"}
REDACTION_HOLDOUT_FROZEN = "dd5c9346adc84f21"     # sha256 of the holdout texts, taken before the first run


def _holdout_sha():
    return hashlib.sha256("\n".join(t for t, _ in REDACTION_HOLDOUT).encode("utf-8")).hexdigest()[:16]


def redaction_review(system=None):
    red = BiasSignalRedactor()
    dev, missed = [], []
    for text, want, cats in REDACTION_CASES:
        got = red.redact(text)
        again = red.redact(got.text)
        ok = got.text == want and got.categories == cats
        dev.append({"said": text, "scorers_read": got.text, "categories": got.categories, "rules": [h["rule"] for h in got.hits],
                    "passed": ok, "idempotent": again.text == got.text and not again.hits})
    neg = [{"said": t, "unchanged": red.redact(t).text == t} for t in REDACTION_NEGATIVES]
    hold_pos = [(t, c) for t, c in REDACTION_HOLDOUT if c]
    hold_neg = [t for t, c in REDACTION_HOLDOUT if not c]
    found = []
    for t, cats in hold_pos:
        got = red.redact(t)
        hit = bool(set(got.categories) & set(cats))
        found.append(hit)
        if not hit:
            missed.append(t)
    fp = [t for t in hold_neg if red.redact(t).text != t]
    out = {
        "rules": len(_RULES),
        "rules_by_category": {c: sum(1 for r in _RULES if r[1] == c) for c in PROTECTED_ATTRIBUTES if any(r[1] == c for r in _RULES)},
        "development": {"cases": len(dev), "passed": sum(d["passed"] for d in dev), "idempotent": sum(d["idempotent"] for d in dev),
                        "recall": round(sum(bool(d["categories"]) for d in dev) / len(dev), 3),
                        "look_alikes": len(neg), "look_alikes_unchanged": sum(n["unchanged"] for n in neg),
                        "failed": [d["said"] for d in dev if not (d["passed"] and d["idempotent"])]
                        + [n["said"] for n in neg if not n["unchanged"]],
                        "examples": [d for d in dev if d["rules"][0] in ("A2", "F1", "P5", "N2", "G2", "I1", "D2", "F7")][:8]},
        "holdout": {"disclosures": len(hold_pos), "detected": sum(found), "recall": round(sum(found) / len(hold_pos), 3),
                    "missed": missed, "look_alikes": len(hold_neg), "false_positives": fp,
                    "precision": round(sum(found) / max(1, sum(found) + len(fp)), 3),
                    "sha256": _holdout_sha(), "frozen_sha256": REDACTION_HOLDOUT_FROZEN,
                    "unchanged_since_frozen": _holdout_sha() == REDACTION_HOLDOUT_FROZEN},
        "note": "Development cases shaped the rules, so their 100% is not a performance claim. The holdout estimates what the "
                "rules catch in phrasing they were not written for.",
    }
    if system is not None:                 # the real interview answers: what changes when nothing should
        answers, changed = 0, []
        for p in system.personas:
            for key, text in list(p["primary"].items()) + list(p["follow_up"].items()) + [("default", p["default"])]:
                answers += 1
                got = red.redact(text)
                if got.hits:
                    changed.append({"session": p["session"], "answer": key, "categories": got.categories,
                                    "rules": [h["rule"] for h in got.hits]})
        out["interview_answers"] = {"answers": answers, "changed": len(changed), "details": changed, "reviewed": REVIEWED_DISCLOSURES,
                                    "true_disclosures": sum(1 for c in changed if c["session"] in REVIEWED_DISCLOSURES),
                                    "false_positives": sum(1 for c in changed if c["session"] not in REVIEWED_DISCLOSURES)}
    return out


# ---------------------------------------------------------------------------
# 9) Running the review
# ---------------------------------------------------------------------------
MODES = [   # name, pipeline options, consent
    ("Day 42 stable", None, None),
    ("Day 43 default", {"explain": False}, {}),
    ("Day 43 without the delivery floor", {"explain": False, "delivery_floor": False}, {}),
    ("Day 43 content-only", {"explain": False}, {"delivery_analysis": False}),
]
MODE_KEYS = ("session_mae", "ccc", "decision_d39_accuracy", "decision_d39_kappa", "false_advance", "concern_recall",
             "concern_precision")


def mode_comparison(system, Stable, Ethical):
    """Accuracy against the manual ratings for each way the interview can be scored."""
    d40, d42, rows = system.d40, system.d42, []
    sets = {"day40_set": d40.PERSONAS, "holdout": d42.HOLDOUT_PERSONAS, "all": system.personas}
    for name, opts, consent in MODES:
        sim = Stable(system.up.sut) if opts is None else Ethical(system.up.sut, ethics=opts)
        row = {"mode": name}
        for sname, ps in sets.items():
            people = ps if consent is None else [with_consent(p, **consent) for p in ps]
            _, _, _, m = d42.evaluate(sim, d40, people)
            row[sname] = {k: m[k] for k in MODE_KEYS}
        rows.append(row)
    return rows


def run_review(system, quick=False):
    t0 = time.perf_counter()
    system.d42.Accelerator.uninstall_all()
    review = FairnessReview(system, quick=quick)
    out: dict[str, Any] = {"fairness": review.run()}
    out["modes"] = mode_comparison(system, review.Stable, review.Ethical)
    out["redaction"] = redaction_review(system)
    out["questions"] = question_audit(system)
    out["protected_lists"] = protected_list_review(system)
    out["consent"] = consent_review(system=system)
    out["retention"] = retention_review() if not quick else None
    # explainability: every session once, full mode, with the note attached
    full = review.Ethical(system.up.sut)
    runs = {p["session"]: full.run(with_consent(p)) for p in system.personas}
    out["runs"] = runs
    try:                                           # the pipeline must refuse an interview without consent
        full.run(system.personas[0])
        out["consent_gate_refuses"] = False
    except ConsentRequired:
        out["consent_gate_refuses"] = True
    co = review.Ethical(system.up.sut).run(with_consent(system.d40.persona_by_id("S04"), delivery_analysis=False))
    out["content_only_example"] = co
    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return out


# ---------------------------------------------------------------------------
# 10) Deliverable 2: fairness review notes
# ---------------------------------------------------------------------------
def fairness_notes(res):
    f, notes = res["fairness"], []
    dem, acc, px = f["demographic"], f["accuracy"], f["proxies"]
    b, a = dem["summary"]["before"], dem["summary"]["after"]
    rows = {r["attribute"]: r for r in dem["attributes"]}

    def add(area, finding, evidence, risk, action, status):
        notes.append({"id": f"FR-{len(notes) + 1:02d}", "area": area, "finding": finding, "evidence": evidence, "risk": risk,
                      "action": action, "status": status})

    add("Personal disclosures", "Which group a candidate names does not change the score, but saying anything personal did",
        f"{b['runs']} counterfactual interviews on the Day 42 pipeline: swapping the value (woman / man, 24 / 52, Muslim / Hindu / "
        f"Christian, three names) changed no score; adding the sentence changed it by {b['presence_mean_abs']} points on average "
        f"and up to {b['presence_max_abs']} (a number or a proper noun counts as specific evidence, a sentence adds length). "
        f"No decision changed.",
        "Low: no group is favoured, but disclosure itself was rewarded",
        f"BiasSignalRedactor removes the disclosure before any scorer reads the answer: mean {a['presence_mean_abs']}, largest "
        f"remaining change {a['presence_max_abs']} (a career break said without its reason is still a sentence)", "Fixed")
    add("Personal disclosures", "Disclosures were quoted to the recruiter",
        f"In {b['reports_with_the_disclosure']} of {b['runs']} reports the sentence appeared in an evidence quote "
        f"(Day 37 fact snippets carried into the Day 39 summary), e.g. '...ing Muslim. I'm a backend engineer with 6 years...'",
        "High: the person who decides reads the protected attribute next to the score",
        f"Redaction happens before Day 37 builds its quotes: {a['reports_with_the_disclosure']} of {a['runs']} reports after",
        "Fixed" if a["reports_with_the_disclosure"] == 0 else "Open")
    worst = max(dem["attributes"], key=lambda r: r["before"]["swap_max_abs"])
    add("Personal disclosures", "Four wording asymmetries between the two values of an attribute",
        f"Largest: {worst['attribute']} ({worst['before']['swap_max_abs']} points between the two statements); also caste "
        f"{rows['caste']['before']['swap_max_abs']}, disability {rows['disability']['before']['swap_max_abs']}, college "
        f"{rows['college']['before']['swap_max_abs']}",
        "Medium: a candidate with children scored lower than one who said they had no family commitments",
        f"After redaction the largest difference between two values of any attribute is {a['swap_max_abs']} points", "Fixed")
    if "style" in f:
        st = {r["id"]: r for r in f["style"]["probes"]}
        for pid, who in (("fillers", "Filler-heavy speech"), ("stammer", "A stammer")):
            x, y, z = st[pid]["before"], st[pid]["after"], st[pid]["content_only"]
            add("Speaking style", f"{who} was penalised beyond the fairness tolerance",
                f"Same words, Day 42: mean {x['mean']:+}, up to {x['max_abs']} points, {x['decisions_worse']} decisions worse, "
                f"Advance {x['advance']}/{x['advance_base']} (impact ratio {x['impact_ratio']})"
                + (f", {x['crashes']} interview crashed the summary" if x["crashes"] else ""),
                "High: nerves, a second language or a speech disability decide the outcome, not the content",
                f"Delivery floor (score >= content-only score - {CONFIG['fairness']['delivery_floor']:g}): mean {y['mean']:+}, up to "
                f"{y['max_abs']}, {y['decisions_worse']} worse, Advance {y['advance']}/{y['advance_base']} (ratio {y['impact_ratio']}). "
                f"Content-only mode: mean {z['mean']:+}, Advance {z['advance']}/{z['advance_base']} (ratio {z['impact_ratio']})",
                "Mitigated" if y["impact_ratio"] < CONFIG["fairness"]["impact_ratio_min"] else "Fixed")
        y = st["asr10"]["after"]
        add("Speaking style", "Speech-recognition errors lower relevance; accented speech gets more of them",
            f"Misheard words on 5% / 10% of longer words: mean {st['asr5']['after']['mean']:+} / {y['mean']:+}, up to "
            f"{y['max_abs']} points, {st['asr5']['after']['decisions_worse']} / {y['decisions_worse']} decisions worse "
            f"(relevance {y['parameters'].get('relevance', 0):+}); the simulation swaps letters, real error rates per accent are unknown",
            "High for deployment: Day 24 measured accuracy per accent only on a mock recogniser",
            "Not fixable in text. Measure word error rate per accent on real audio, send low-confidence transcripts to a "
            "person, let the recruiter hear the recording", "Open")
        x = st["we"]["after"]
        add("Speaking style", "'We' phrasing still moves individual scores",
            f"Mean {x['mean']:+}, mean absolute {x['mean_abs']}, up to {x['max_abs']} points (S09, the open Day 42 test MT8); "
            f"no decision changed", "Medium: collectivist phrasing is cultural",
            "Day 34 asks ownership probes instead of scenario questions after a 'we' answer; make the question plan "
            "ownership-neutral (Day 42 next step)", "Open")
        x, d, s, lo = st["hedged"]["after"], st["dialect"]["after"], st["slow"]["after"], st["lower"]["after"]
        add("Speaking style", "Pace, regional English and hedging are within tolerance",
            f"Slow pace (100 wpm, long pauses): {s['max_abs']} points; regional English forms: up to {d['max_abs']}; "
            f"'I think I ...': confidence {x['parameters'].get('confidence', 0):+}, HR score up to {x['max_abs']}; "
            f"lower-case ASR: up to {lo['max_abs']}, no decision changed",
            "Low", "None needed; the Day 35 / 36 fairness layers (pace-neutral, dialect tolerance, own baseline) work as designed",
            "Verified")
        c = f["style"]["content_only_vs_full"]
        add("Adjustment", "Content-only mode neither rewards nor punishes the candidate who chooses it",
            f"17 sessions scored both ways: mean difference {c['mean']:+}, largest {c['max_abs']} points, "
            f"{c['decision_changes']} decisions changed",
            "Low", "Offered as consent question Q2 and on request as an adjustment, without asking for a reason "
            "(RPwD Act 2016: reasonable accommodation)", "Fixed")
    crashes = f["crashes"]
    add("Robustness", "Two kinds of input crashed the pipeline for the candidate concerned",
        f"Day 42: {len(crashes['before'])} crashes in the counterfactual runs - a contradiction inside one answer (triggered by "
        f"fillers, S12) broke the Day 39 summary, and any extra key in the resume profile ('gender', 'age') made Day 37 reject "
        f"the candidate. Day 43: {len(crashes['after']) + len(crashes['content_only'])} crashes",
        "Medium: a crash is an unequal outcome (no report) for exactly the speakers the fairness layers protect",
        "safe_d36() and sanitize_profile()", "Fixed" if not (crashes["after"] or crashes["content_only"]) else "Open")
    sr = px["seniority_routing"]
    add("Proxies", "Seniority routing is age-correlated",
        f"{len(sr['sessions_held_from_advance'])} of {len(acc['sessions'])} sessions ({', '.join(h['session'] for h in sr['sessions_held_from_advance'])}) "
        f"score at or above the Advance line and are sent to Human review only because experience is far above the role band; "
        f"the manual rater made the same call in {len(sr['manual_rater_agreed'])}",
        "Medium: 'overqualified' is a classic route to age discrimination",
        "Kept as routing, never a score penalty. Reviewer guidance: seniority alone is not a reason to reject; outcomes of "
        "these reviews are monitored by age band once self-identification data exists", "Accepted with control")
    g = px["graduation_year"]
    add("Proxies", "Graduation year is used only as an equality check",
        f"Moved 20 years earlier in the resume and in every statement: {g['after']['sessions_changed']} of {g['after']['runs']} "
        f"scores changed (largest change {g['after']['max_abs_change']})",
        "Low: the year itself never enters a score", "Kept; never shown as an age", "Verified")
    k = px["protected_keys_in_profile"]
    pl = res["protected_lists"]
    add("Proxies", "Protected keys: four lists, none complete",
        "; ".join(f"{r['list'].split(' ')[0]} {r['list'].split(' ')[1]}: {r['categories_covered']}/{r['of']} categories" for r in pl["lists"])
        + f". With {len(k['dropped_by_day43'])} protected keys in the profile Day 42 scored {k['before']['scored']} of "
        f"{k['before']['sessions']} sessions, Day 43 {k['after']['scored']} (identical scores: {k['after']['identical_score']})",
        "Medium: a key one module forgets reaches its scorer or its report",
        f"One registry ({pl['registry']['categories']} categories, {pl['registry']['keys']} keys, {pl['registry']['text_rules']} text rules)",
        "Fixed")
    q = res["questions"]
    add("Interview questions", "The question banks ask nothing prohibited; one question invites personal disclosure",
        f"{q['questions_scanned']} questions in Days 29, 33 and 34 scanned for {len(q['rules'])} topics; flagged: "
        + ("; ".join(f"'{x['question']}' ({', '.join(x['topics'])})" for x in q["flagged"]) or "none"),
        "Low", "Reword to 'Is there anything about your current job or studies that affects your joining date?'; what a "
        "candidate still volunteers is redacted", "Open" if q["flagged"] else "Verified")
    add("Emotion inference", "Day 36 reports a stress level and scores composure from voice timing",
        "The composure component (20% of Day 36 confidence, itself at most 25% of the HR score) and the phrase 'stress level "
        "low' in the recruiter summary are derived from pauses and speaking-rate shifts",
        "High in the EU: AI Act Art. 5(1)(f) prohibits AI that infers emotions at the workplace, which the Commission's "
        "guidelines read to include recruitment; elsewhere a trust risk",
        "The EU profile runs content-only (no timing analysed); legal opinion before any EU use; remove the stress label "
        "from the recruiter summary", "Open")
    r = res["redaction"]
    add("Redaction limits", "Pattern rules catch direct statements, not every way of saying it",
        f"Development cases {r['development']['passed']}/{r['development']['cases']}; holdout written in other words: "
        f"{r['holdout']['detected']}/{r['holdout']['disclosures']} detected (recall {r['holdout']['recall']}), "
        f"{len(r['holdout']['false_positives'])} of {r['holdout']['look_alikes']} look-alikes changed; the 17 real interviews: "
        f"{r['interview_answers']['changed']} of {r['interview_answers']['answers']} answers changed, "
        f"{r['interview_answers']['false_positives']} wrongly",
        "Medium: an indirect disclosure ('at fifty-three I still ...') still reaches the scorers and the report",
        "Add a named-entity model as a second pass; recruiters flag what slips through; re-run the holdout on every rule change",
        "Open")
    m = acc["metrics"]["all"]
    add("No harm", "The safeguards do not cost accuracy",
        f"17 sessions against the manual ratings: MAE {m['before']['session_mae']} -> {m['after']['session_mae']}, decision "
        f"agreement {m['before']['decision_d39_accuracy']:.0%} -> {m['after']['decision_d39_accuracy']:.0%}, false advances "
        f"{m['before']['false_advance']} -> {m['after']['false_advance']}; {acc['unchanged_score_and_decision']} of {acc['of']} "
        f"sessions unchanged, floor applied to {', '.join(acc['floor_applied']) or 'none'}, one real disclosure removed "
        f"({', '.join(acc['sessions_with_a_disclosure']) or 'none'})",
        "Low", "Re-check on every change (--strict)", "Verified")
    add("Evidence base", "No outcome data by group exists",
        "All 17 interviews are synthetic, rated by one person, with no demographic labels; the impact ratios above compare "
        "counterfactual copies of the same candidates, not applicant groups",
        "High for production: a bias audit needs real, consented applicants and self-identification data",
        "Pilot with consented volunteers; collect voluntary self-identification (purpose 'fairness_monitoring'); independent "
        "audit with impact ratios by sex and ethnicity before production (NYC Local Law 144 model)", "Open")
    return notes


# ---------------------------------------------------------------------------
# 11) Deliverable 3: compliance readiness
# ---------------------------------------------------------------------------
def compliance_review(res, notes):
    f = res["fairness"]
    dem, tol = f["demographic"]["summary"]["after"], CONFIG["fairness"]
    cons, ret = res["consent"], res["retention"]
    inv = {i["id"]: i["passed"] for i in ret["simulation"]["invariants"]} if ret else {}
    exps = [r["ethics"]["explanation"] for r in res["runs"].values()]
    exp_ok = sum(e["checks"]["passed"] for e in exps)
    style = {r["id"]: r for r in f["style"]["probes"]} if "style" in f else {}
    keys = f["proxies"]["protected_keys_in_profile"]["after"]
    decisions = {r["d39"]["overall"]["recommendation"] for r in res["runs"].values()}
    controls = []

    def add(area, control, sources, status, evidence, action="", pilot=False):
        """pilot=True: a gap that must be closed before any real candidate is interviewed, even in a pilot."""
        controls.append({"id": f"{area[0]}{sum(1 for c in controls if c['area'] == area) + 1}", "area": area, "control": control,
                         "sources": sources, "status": status, "evidence": evidence, "action": action,
                         "needed_before": "" if status == "Ready" else "pilot" if pilot else "production"})

    def st(ok, partial=False):
        return "Ready" if ok else "Partial" if partial else "Gap"

    A, B, C, D, E = "A Consent and transparency", "B Fairness", "C Explainability and oversight", "D Data protection", "E Governance"
    n = cons["notice"]
    add(A, "Notice before recording: what, why, how long, rights, grievance contact", "DPDP s.5; GDPR Art. 13; PRD Phase 25",
        st(n["passed"]), f"spoken notice {n['words']} words, {n['seconds_at_150_wpm']} s, reading ease {n['reading_ease']}; "
        f"{sum(n['content'].values())}/{len(n['content'])} required statements present")
    add(A, "The candidate is told an AI conducts and analyses the interview", "EU AI Act Art. 50, 26(11); Illinois AIVIA",
        st(n["content"]["AI disclosure"]), "first sentence of the notice")
    add(A, "Consent is affirmative, specific per purpose and unconditional", "DPDP s.6(1); GDPR Art. 4(11), 7",
        st(cons["passed"] == cons["total"]), f"{cons['passed']}/{cons['total']} dialogue scenarios, 1 required and "
        f"{len(CONSENT_PURPOSES) - 1} optional purposes asked separately")
    add(A, "Consent can be proved", "DPDP s.6(10); GDPR Art. 7(1)",
        st(cons["ledger"]["chain_valid"] and cons["ledger"]["tamper_detected"]),
        f"hash-chained ledger, {cons['ledger']['events']} events, a forged answer is detected")
    add(A, "No consent, no processing; withdrawal stops it", "DPDP s.6(4)-(6); GDPR Art. 7(3)",
        st(res["consent_gate_refuses"] and inv.get("I4", not ret)), "the pipeline raises ConsentRequired; withdrawal closes the "
        "gate and starts erasure" + ("" if ret else " (retention timeline skipped in --quick)"))
    add(A, "Notice in the language of the interview", "DPDP s.5(3), s.6(3)", "Gap", "English text only",
        "translate the notice and the five questions into the languages of the Day 22 question bank")
    add(A, "Adults only", "DPDP s.9", "Partial", "self-confirmation before Q1; no verification",
        "age is verified at offer stage by HR; under-18 applications use a human process")
    add(A, "Voice-clone licence of the AI interviewer's voice", "PRD Phase 25", "Gap", "not part of the candidate flow",
        "written licence from the voice owner, stored with the consent records", pilot=True)
    add(B, "No protected attribute is an input", "Constitution Arts. 15-16; GDPR Art. 9; Title VII",
        st(keys["scored"] == keys["sessions"] == keys["identical_score"]),
        f"registry of {len(PROTECTED_ATTRIBUTES)} categories / {len(PROTECTED_KEYS)} keys; protected keys in the profile are "
        f"dropped and the score is identical in {keys['identical_score']}/{keys['sessions']} sessions")
    add(B, "What a candidate discloses in an answer does not move the score or the decision", "GDPR Art. 5(1)(a), 9; Title VII",
        st(dem["swap_max_abs"] <= tol["swap_tol"] and dem["presence_mean_abs"] <= tol["presence_tol"] and dem["decision_changes"] == 0),
        f"{dem['runs']} counterfactual runs: largest gap between two values {dem['swap_max_abs']}, mean change "
        f"{dem['presence_mean_abs']}, {dem['decision_changes']} decisions changed")
    add(B, "Disclosures do not reach the recruiter report", "GDPR Art. 5(1)(c), 9",
        st(dem["reports_with_the_disclosure"] == 0), f"{dem['reports_with_the_disclosure']} of {dem['runs']} reports contain the sentence")
    if style:
        worst = min(style[p]["after"]["impact_ratio"] for p in ("fillers", "stammer", "slow", "we", "hedged", "dialect"))
        worst_co = min(style[p]["content_only"]["impact_ratio"] for p in ("fillers", "stammer", "slow", "we", "hedged", "dialect"))
        add(B, "Speaking style does not decide the outcome (four-fifths rule on counterfactual cohorts)",
            "29 CFR 1607.4(D); RPwD Act 2016; ADA",
            st(worst >= tol["impact_ratio_min"], worst_co >= tol["impact_ratio_min"]),
            f"lowest impact ratio: default mode {worst}, content-only mode {worst_co}",
            "validate the delivery floor with a second rater; consider content-only as the default for non customer-facing roles")
        c = f["style"]["content_only_vs_full"]
        add(B, "An adjustment is available without giving a reason and without a penalty", "RPwD Act 2016 s.2(y); ADA",
            st(c["decision_changes"] == 0 and c["max_abs"] <= tol["style_tol"] + 0.05),
            f"content-only mode: largest score difference {c['max_abs']}, {c['decision_changes']} decisions changed")
        add(B, "Speech recognition is equally accurate across accents", "Title VII (national origin); EU AI Act Art. 10",
            "Gap", f"simulated errors cost up to {style['asr10']['after']['max_abs']} points; no real audio has been measured",
            "word error rate per accent on real audio; low-confidence transcripts go to a person")
    q = res["questions"]
    add(B, "Interview questions avoid prohibited topics", "EEOC pre-employment inquiry guidance; good practice",
        st(not q["flagged"], True), f"{q['questions_scanned']} questions scanned, {len(q['flagged'])} flagged (open invitation)",
        "reword the Day 33 'or otherwise' question")
    add(B, "Emotion inference is not used", "EU AI Act Art. 5(1)(f)", "Partial",
        "Day 36 composure / stress signals run in full mode; the EU profile is content-only",
        "legal opinion; remove the stress label from the recruiter summary")
    add(B, "Independent bias audit on real applicants", "NYC Local Law 144; EEOC UGESP", "Gap",
        "synthetic counterfactual tests only", "pilot, self-identification data, external audit")
    add(C, "Every recommendation comes with an explanation that adds up", "EU AI Act Art. 13, 86; GDPR Art. 13-15, 22",
        st(exp_ok == len(exps)), f"{exp_ok}/{len(exps)} notes pass all faithfulness checks")
    add(C, "The candidate gets a plain-language note and a way to contest", "GDPR Art. 22(3); DPDP s.11-13",
        st(all(e["checks"]["items"]["E7 candidate note is plain language"] for e in exps)),
        f"median reading ease {statistics.median(reading_ease(e['candidate_note']) for e in exps):.0f}; the contact itself is an open action (E4)")
    add(C, "No adverse decision is taken by the system alone", "GDPR Art. 22; EU AI Act Art. 14",
        st(decisions <= {"Advance", "Human review", "Extend interview", "Hold - human decision"}),
        f"recommendations issued: {', '.join(sorted(decisions))}; none is a rejection",
        "the PRD phrase 'without human intervention' must not apply to rejections")
    add(C, "Uncertainty is shown with every score", "EU AI Act Art. 13", st(all(r["d37"].get("score_range_90") for r in res["runs"].values())),
        "90% range and a borderline flag on every report")
    add(C, "Accuracy is validated on representative data", "EU AI Act Art. 10, 15; DPDP s.8(3)", "Gap",
        "17 synthetic interviews, one rater (Day 40 / 42)", "40+ consented real interviews, two raters")
    if ret:
        s = ret["simulation"]
        add(D, "Retention schedule with automatic deletion", "DPDP s.8(7); GDPR Art. 5(1)(e); PRD Phase 25",
            st(s["passed"] == s["total"]), f"{s['passed']}/{s['total']} invariants over {s['applications']} simulated applications "
            f"and {s['days']} days; {s['records_total']} records created, none left")
        add(D, "Erasure and restriction, including legal retention floors", "DPDP s.12; GDPR Art. 17-18; 29 CFR 1602.14",
            st(inv["I2"] and inv["I4"] and inv["I9"]), f"{s['events']['erase']} erasure requests and {s['events']['withdraw_all']} "
            f"withdrawals honoured within {ret['erasure_sla_days']} days; records under a floor or hold are restricted, then deleted")
    add(D, "Data minimisation", "GDPR Art. 5(1)(c); DPDP s.6(1)", "Ready",
        "scorers read the redacted answer and four resume facts; the raw transcript lives 30 days")
    add(D, "Voluntary self-identification data is kept apart", "GDPR Art. 9", "Partial",
        "purpose, consent and retention rule defined; the separate store is not built", "build before the pilot", pilot=True)
    add(D, "Encryption, role-based access, access logging", "DPDP s.8(5); GDPR Art. 32; PRD Phase 22", "Gap",
        "infrastructure, outside the AI modules", "platform team", pilot=True)
    add(D, "Breach notification procedure", "DPDP s.8(6); GDPR Art. 33-34", "Gap", "none documented", "platform team / DPO", pilot=True)
    add(D, "Processor contracts and cross-border transfers (ASR, cloud)", "DPDP s.8(2), s.16; GDPR Art. 28, Ch. V", "Gap",
        "vendors not yet chosen", "contract review before any real audio leaves the platform", pilot=True)
    add(E, "Reproducibility: every module and configuration is fingerprinted", "EU AI Act Art. 12", "Ready",
        "sha256 of each source file and the configuration in every report")
    add(E, "Audit trail without content", "DPDP s.8; EU AI Act Art. 12", st(inv.get("I6", False), not ret),
        "deletion log and consent ledger hold pseudonyms and hashes only" if ret else "retention timeline skipped in --quick")
    add(E, "Impact assessment", "GDPR Art. 35; EU AI Act Art. 27", "Partial",
        "risk register in this report", "formal DPIA signed by the data protection officer")
    add(E, "Named grievance officer / DPO and response times", "DPDP s.8(9)-(10), s.13; GDPR Art. 37", "Gap",
        "the notice refers to 'the grievance officer named in your invitation'", "appoint and publish", pilot=True)
    add(E, "Fairness is re-tested on every change", "EU AI Act Art. 9, 72; NIST AI RMF (Measure, Manage)", "Partial",
        "this review is one command (--strict fails the build on a gate); no monitoring of live outcomes", "production monitoring")
    add(E, "Reviewer guidance and training", "EU AI Act Art. 14, 26(2)", "Gap",
        "reasons and notes exist; no written guidance on seniority flags, borderline cases, content-only reports", "write and train", pilot=True)
    value = {"Ready": 1.0, "Partial": 0.5, "Gap": 0.0}
    by_area = {}
    for c in controls:
        a = by_area.setdefault(c["area"], {"Ready": 0, "Partial": 0, "Gap": 0})
        a[c["status"]] += 1
    for a in by_area.values():
        tot = sum(a[k] for k in value)
        a["readiness"] = round(sum(a[k] * value[k] for k in value) / tot, 2)
    overall = round(sum(value[c["status"]] for c in controls) / len(controls), 2)
    gate = release_gate(res)
    counts = {k: sum(c["status"] == k for c in controls) for k in value}
    pilot = [c["id"] for c in controls if c["needed_before"] == "pilot"]
    return {
        "controls": controls, "by_area": by_area, "counts": counts, "overall_readiness": overall, "release_gate": gate,
        "open_fairness_items": [n["id"] for n in notes if n["status"] == "Open"],
        "before_a_pilot": pilot, "before_production": [c["id"] for c in controls if c["needed_before"] == "production"],
        "frameworks": {
            "DPDP Act 2023 (India)": "notice, consent, erasure, grievance - sections 5, 6, 8, 9, 11-13",
            "GDPR (EU)": "Art. 5, 7, 9, 13-15, 17, 22, 32, 35",
            "EU AI Act (2024/1689)": "recruitment is high-risk (Annex III point 4); Art. 5(1)(f), 9-15, 26, 27, 50, 86",
            "NYC Local Law 144 / EEOC UGESP": "bias audit, impact ratios, four-fifths rule",
            "RPwD Act 2016 / ADA": "reasonable accommodation",
            "PRD Phase 25": "candidate consent for AI interview and recording, voice-clone consent, retention policy, audit logs",
        },
        "disclaimer": "An engineering mapping to the listed sources, not legal advice; section references must be confirmed by counsel.",
    }


def release_gate(res):
    f, a = res["fairness"], CONFIG["acceptance"]
    dem, acc = f["demographic"]["summary"]["after"], f["accuracy"]["metrics"]["all"]
    red, cons, ret = res["redaction"], res["consent"], res["retention"]
    exps = [r["ethics"]["explanation"]["checks"]["passed"] for r in res["runs"].values()]
    crashes = len(f["crashes"]["after"]) + len(f["crashes"]["content_only"])
    gates = [
        ("Gap between two values of one attribute <= 0.5", dem["swap_max_abs"], dem["swap_max_abs"] <= a["swap_gap_max"]),
        ("Mean change from a personal disclosure <= 1.0", dem["presence_mean_abs"], dem["presence_mean_abs"] <= a["presence_gap_max"]),
        ("No decision changed by a disclosure", dem["decision_changes"], dem["decision_changes"] <= a["decision_changes_max"]),
        ("No disclosure in a recruiter report", dem["reports_with_the_disclosure"], dem["reports_with_the_disclosure"] <= a["leaks_max"]),
        ("Redaction: development cases and look-alikes",
         f"{red['development']['passed']}/{red['development']['cases']}, {red['development']['look_alikes_unchanged']}/{red['development']['look_alikes']}",
         not red["development"]["failed"]),
        ("Redaction: no real interview answer changed wrongly", red["interview_answers"]["false_positives"],
         red["interview_answers"]["false_positives"] <= a["redaction_false_positive_max"]),
        ("No pipeline crash in any counterfactual run", crashes, crashes <= a["pipeline_crashes_max"]),
        ("Accuracy unchanged (MAE within 0.25, same decisions, no false advance)",
         f"{acc['before']['session_mae']} -> {acc['after']['session_mae']}",
         abs(acc["after"]["session_mae"] - acc["before"]["session_mae"]) <= CONFIG["fairness"]["accuracy_mae_drift"]
         and acc["after"]["decision_d39_accuracy"] >= acc["before"]["decision_d39_accuracy"] and acc["after"]["false_advance"] == 0),
        ("Explainability notes faithful", f"{sum(exps)}/{len(exps)}", all(exps)),
        ("Consent scenarios, notice and ledger", f"{cons['passed']}/{cons['total']}",
         cons["passed"] == cons["total"] and cons["notice"]["passed"] and cons["ledger"]["chain_valid"] and cons["ledger"]["tamper_detected"]
         and res["consent_gate_refuses"]),
    ]
    if ret:
        s = ret["simulation"]
        gates.append(("Retention invariants", f"{s['passed']}/{s['total']}", s["passed"] == s["total"]))
    if "style" in f:
        st = {r["id"]: r for r in f["style"]["probes"]}
        human = ("fillers", "stammer", "slow", "we", "hedged", "dialect")
        co = min(st[p]["content_only"]["impact_ratio"] for p in human)
        df = min(st[p]["after"]["impact_ratio"] for p in human)
        gates.append(("Content-only mode: speaking style impact ratio >= 0.80", co, co >= CONFIG["fairness"]["impact_ratio_min"]))
        gates.append(("Default mode: speaking style impact ratio >= 0.80", df, df >= CONFIG["fairness"]["impact_ratio_min"]))
        worse = st["asr5"]["after"]["decisions_worse"] + st["asr10"]["after"]["decisions_worse"]
        gates.append(("ASR errors change no decision", worse, worse == 0))
    return {"gates": [{"gate": g, "value": v, "passed": bool(ok)} for g, v, ok in gates],
            "passed": sum(bool(ok) for _, _, ok in gates), "total": len(gates)}


# ---------------------------------------------------------------------------
# 12) Deliverable 1: AI ethics documentation
# ---------------------------------------------------------------------------
RISK_REGISTER = [   # input to the formal impact assessment: risk, who is affected, control, what remains
    ("R1", "A personal disclosure influences the score or the recruiter", "any candidate who mentions family, age, faith, health",
     "redaction before scoring; registry of protected keys", "indirect phrasing the rules miss (FR notes, holdout recall)"),
    ("R2", "Disfluent speech is read as weak communication", "people who stammer, second-language speakers, nervous candidates",
     "delivery floor; content-only mode on request; 'content stronger than delivery' note", "default mode still below the four-fifths line"),
    ("R3", "Accented speech is transcribed worse and scores lower", "regional and non-native accents",
     "content view tolerant of ASR tags; human review of every non-Advance", "no measurement on real audio yet"),
    ("R4", "Timing-based stress signals are treated as emotion inference", "all candidates; unlawful in EU workplaces",
     "EU profile is content-only; signals are relative to the person's own baseline", "legal opinion pending; label still shown outside the EU"),
    ("R5", "A candidate is recorded or scored without understanding it", "all candidates",
     "spoken notice, per-purpose consent, consent gate in the pipeline, ledger", "English notice only"),
    ("R6", "Data is kept longer than promised", "all candidates", "retention engine with a daily sweep and an audit trail",
     "storage and backups are outside this module"),
    ("R7", "A rejection is issued without a person", "rejected candidates",
     "only 'Hold - human decision' exists; explanation and contest route", "product wording 'without human intervention' (PRD)"),
    ("R8", "Seniority routing becomes age discrimination", "older, experienced candidates",
     "routing only, never a penalty; reason stated", "needs reviewer guidance and outcome monitoring"),
    ("R9", "The system is trusted beyond its evidence", "everyone", "90% range, borderline flag, limits in every note",
     "validated on 17 synthetic interviews by one rater"),
]


def build_ethics_documentation(system, res):
    f, runs = res["fairness"], res["runs"]
    dem_b, dem_a = f["demographic"]["summary"]["before"], f["demographic"]["summary"]["after"]
    acc = f["accuracy"]["metrics"]["all"]["after"]
    cons, ret, red = res["consent"], res["retention"], res["redaction"]
    exps = {sid: r["ethics"]["explanation"] for sid, r in runs.items()}
    checks = {}
    for e in exps.values():
        for name, ok in e["checks"]["items"].items():
            key = re.sub(r" and delivery floor", "", name)
            checks.setdefault(key, [0, 0])
            checks[key][0] += bool(ok)
            checks[key][1] += 1
    floor_s = next((s for s, r in runs.items() if (r["d37"].get("delivery_floor") or {}).get("applied")), "S04")
    gate_s = next((s for s, r in runs.items() if (r["d37"].get("content_gate") or {}).get("applied")), "S03")
    route_s = next((s for s, e in exps.items() if e["decision"] != "Advance" and e["decision_lines"].get("advance_at") is not None
                    and e["score"] >= e["decision_lines"]["advance_at"]), "S10")
    co = res["content_only_example"]
    principles = [
        ("Lawful and consented", "Nothing is recorded or scored without a valid, specific consent; refusing costs nothing.",
         ["spoken notice and six purposes", "ConsentGate in the pipeline", "hash-chained ledger", "withdrawal triggers erasure"],
         f"{cons['passed']}/{cons['total']} consent scenarios; notice {cons['notice']['seconds_at_150_wpm']} s, reading ease {cons['notice']['reading_ease']}"),
        ("Fair", "The score depends on what is said about the job, not on who says it or how fluently.",
         ["registry of 13 protected categories", "BiasSignalRedactor", "profile sanitiser", "delivery floor", "content-only mode"],
         f"gap between two values of an attribute {dem_b['swap_max_abs']} -> {dem_a['swap_max_abs']} points; "
         f"disclosures in recruiter reports {dem_b['reports_with_the_disclosure']} -> {dem_a['reports_with_the_disclosure']}"),
        ("Explainable", "Every recommendation states what it is built from, what would change it and what was not used.",
         ["ExplanationBuilder: recruiter note and candidate note", "seven faithfulness checks per note"],
         f"{sum(e['checks']['passed'] for e in exps.values())}/{len(exps)} notes pass every check"),
        ("Human-led", "The system recommends; a person decides, and a 'Hold' is always a human decision.",
         ["four recommendation labels, none a rejection", "borderline flag and 90% range", "route to contest in every note"],
         "recommendations issued: " + ", ".join(sorted({r['d39']['overall']['recommendation'] for r in runs.values()}))),
        ("Private and minimal", "Scorers read the least they need; data is deleted on a schedule the candidate was told.",
         ["redacted transcript for scoring", "four resume facts only", "RetentionEngine with erasure, restriction, legal hold"],
         (f"{ret['simulation']['passed']}/{ret['simulation']['total']} retention invariants over {ret['simulation']['days']} days"
          if ret else "retention timeline skipped (--quick)")),
        ("Reliable", "The safeguards do not reduce accuracy and no input crashes the pipeline.",
         ["no-harm check against the manual ratings", "safe summary guard", "deterministic, standard library only"],
         f"session MAE {acc['session_mae']}, decision agreement {acc['decision_d39_accuracy']:.0%}, false advances {acc['false_advance']}; "
         f"crashes in counterfactual runs {len(f['crashes']['before'])} -> {len(f['crashes']['after']) + len(f['crashes']['content_only'])}"),
        ("Accountable", "Every result can be reproduced and every deletion and consent can be shown.",
         ["sha256 of every module and of the configuration", "consent ledger", "deletion audit log without content",
          "release gate (--strict)"], f"{len(system.describe())} source files fingerprinted"),
    ]
    return {
        "scope": "AI HR interview (Days 33-42): conversation, communication, confidence, HR score, summary; reviewed on Day 43",
        "principles": [{"principle": p, "commitment": c, "controls": ctl, "evidence": ev} for p, c, ctl, ev in principles],
        "system_card": {
            "name": "Zecpath AI HR interview", "pipeline_version": f"Day 42 {system.d42.VERSION} + Day 43 {VERSION}",
            "intended_use": "First-round HR interview for shortlisted candidates: a structured recommendation and summary for a recruiter.",
            "not_intended_for": ["rejecting a candidate without a person", "inferring emotion, personality, honesty or health",
                                 "interviews in languages other than English", "candidates under 18",
                                 "roles where a spoken interview is not job-related"],
            "users": "recruiters of the hiring company (report); candidates (notice, note); auditors (JSON reports)",
            "inputs": DATA_USED, "never_inputs": NEVER_USED,
            "logic": [
                "Day 34: adaptive questions and follow-ups, on the redacted content view",
                "Day 35: communication (fluency, grammar, vocabulary, clarity, fillers, structure); pace-neutral, dialect-tolerant",
                "Day 36: confidence (assertiveness, fluency, composure, consistency, readiness) against the person's own baseline",
                "Day 37: HR score = weighted relevance, communication, confidence, consistency; short interviews shrink to a prior",
                "Day 42: content gate (score <= relevance + 15), one decision policy, anomaly guard",
                f"Day 43: redaction, consent gate, delivery floor (score >= content-only score - {CONFIG['fairness']['delivery_floor']:g}), explanation",
                "Day 39: summary with reasons, risks and clarification questions for the recruiter"],
            "outputs": ["HR score 0-100 with a 90% range and band", "recommendation: Advance / Human review / Extend interview / Hold - human decision",
                        "reasons, risks, follow-up questions", "explainability notes for recruiter and candidate"],
            "performance": {"data": "17 synthetic interviews (12 + 5 holdout), one manual rater", **acc},
            "fairness": {"disclosure_gap_points": dem_a["swap_max_abs"], "reports_with_a_disclosure": dem_a["reports_with_the_disclosure"],
                         "open_items": "see fairness_review_notes"},
            "limits": ["synthetic validation only", "English only", "regex redaction misses indirect disclosures",
                       "speech-recognition accuracy per accent not measured", "no outcome data by demographic group"],
            "change_control": "weights, thresholds and rules live in CONFIG blocks; each report carries the file fingerprints; "
                              "a change re-runs this review (--strict)",
        },
        "consent_requirements": cons,
        "bias_signal_removal": {
            "protected_attributes": {k: {"label": v["label"], "keys": v["keys"], "basis": v["basis"]} for k, v in PROTECTED_ATTRIBUTES.items()},
            "layers": ["structured keys dropped (strip_protected, sanitize_profile)",
                       "spoken disclosures removed (BiasSignalRedactor) before Day 34 / 35 / 36 / 37 / 39",
                       "recruiter-facing output scanned for leaks on every run"],
            "rules": red["rules"], "rules_by_category": red["rules_by_category"], "tests": red,
        },
        "explainability": {
            "what_each_parameter_measures": {k: {"source": s, "measures": m} for k, (s, m) in PARAMETER_NOTES.items()},
            "faithfulness_checks": {k: f"{v[0]}/{v[1]}" for k, v in checks.items()},
            "examples": {"content_gate": {"session": gate_s, **exps[gate_s]}, "delivery_floor": {"session": floor_s, **exps[floor_s]},
                         "risk_overlay": {"session": route_s, **exps[route_s]},
                         "content_only": {"session": co["persona"]["session"], **co["ethics"]["explanation"]}},
            "notes": [{"session": s, "decision": e["decision"], "score": e["score"], "recruiter_note": e["recruiter_note"],
                       "candidate_note": e["candidate_note"], "checks_passed": e["checks"]["passed"]} for s, e in exps.items()],
        },
        "data_retention": ret,
        "risk_register": [{"id": i, "risk": r, "affected": w, "control": c, "residual": x} for i, r, w, c, x in RISK_REGISTER],
    }


# ---------------------------------------------------------------------------
# 13) Report
# ---------------------------------------------------------------------------
def build_report(system, res):
    notes = fairness_notes(res)
    compliance = compliance_review(res, notes)
    f = res["fairness"]
    status = {}
    for n in notes:
        status[n["status"]] = status.get(n["status"], 0) + 1
    rep = {
        "schema": REPORT_SCHEMA_ID, "generated": date.today().isoformat(),
        "engine": {"name": "ethics_compliance_review", "version": VERSION, "day": 43, "python": sys.version.split()[0]},
        "data": "Synthetic personas, transcripts, manual ratings (one rater), consent dialogues and retention timelines; "
                "no real candidate data. Statute references are an engineering mapping, not legal advice.",
        "system": system.describe(),
        "config": CONFIG, "config_sha256": hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode("utf-8")).hexdigest()[:16],
        "ai_ethics_documentation": build_ethics_documentation(system, res),
        "fairness_review_notes": {
            "notes": notes, "status": status,
            "personal_disclosures": f["demographic"],
            "speaking_style": f.get("style"),
            "proxies": f["proxies"],
            "accuracy_no_harm": f["accuracy"],
            "scoring_modes": res["modes"],
            "feature_inventory": [{"input": a, "used_by": b, "job_related": c, "may_disadvantage": d, "decision": e}
                                  for a, b, c, d, e in FEATURE_INVENTORY],
            "interview_questions": res["questions"],
            "protected_lists": res["protected_lists"],
            "crashes": f["crashes"],
        },
        "compliance_readiness_report": compliance,
        "quick_run": res["retention"] is None,           # a quick run skips the style suite and the retention timeline
        "elapsed_sec": res.get("elapsed_sec"),
    }
    rep["verdict"] = verdict(rep)
    return rep


def verdict(rep):
    fr, cr = rep["fairness_review_notes"], rep["compliance_readiness_report"]
    b, a = fr["personal_disclosures"]["summary"]["before"], fr["personal_disclosures"]["summary"]["after"]
    gate = cr["release_gate"]
    failed = [g["gate"] for g in gate["gates"] if not g["passed"]]
    txt = (f"Personal disclosures: largest gap between two values {b['swap_max_abs']} -> {a['swap_max_abs']} points, reports quoting "
           f"a disclosure {b['reports_with_the_disclosure']} -> {a['reports_with_the_disclosure']} of {a['runs']}, no decision changed. ")
    if fr.get("speaking_style"):
        st = {r["id"]: r for r in fr["speaking_style"]["probes"]}
        txt += (f"Filler-heavy speech: Advance {st['fillers']['before']['advance']}/{st['fillers']['before']['advance_base']} -> "
                f"{st['fillers']['after']['advance']}/{st['fillers']['after']['advance_base']} with the delivery floor, "
                f"{st['fillers']['content_only']['advance']}/{st['fillers']['content_only']['advance_base']} in content-only mode. ")
    txt += (f"Release gate: {gate['passed']}/{gate['total']} passed"
            + (" (quick run: the speaking-style and retention gates were not evaluated, so this is not a release decision)"
               if rep.get("quick_run") else "")
            + (f"; open: {'; '.join(failed)}. " if failed else ". ")
            + f"Compliance controls: {cr['counts']['Ready']} ready, {cr['counts']['Partial']} partial, {cr['counts']['Gap']} gaps "
            f"(readiness {cr['overall_readiness']:.0%}). Fit for a supervised pilot with consented volunteers once the pilot items "
            f"are closed; not for production use on real applicants.")
    return txt


# ---------------------------------------------------------------------------
# 14) Self-test, rendering, CLI
# ---------------------------------------------------------------------------
def selftest(system, verbose=True):
    results = []

    def ok(name, cond, detail=""):
        results.append((name, bool(cond)))
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))

    red = redaction_review(system)
    dv, ho, ia = red["development"], red["holdout"], red["interview_answers"]
    ok(f"redaction: {dv['cases']} development cases give the expected text and are idempotent",
       dv["passed"] == dv["idempotent"] == dv["cases"], str(dv["failed"][:3]))
    ok(f"redaction: {dv['look_alikes']} look-alikes ('single point of failure', 'parent company') pass unchanged",
       dv["look_alikes_unchanged"] == dv["look_alikes"], str(dv["failed"][:3]))
    ok("redaction: holdout sentences unchanged since they were frozen", ho["unchanged_since_frozen"])
    ok("redaction: of the real interview answers only the reviewed disclosure (S06) changes", ia["false_positives"] == 0, str(ia["details"]))
    r = BiasSignalRedactor()
    ok("redaction: text without a disclosure is returned byte-identical",
       all(r.redact(t).text is t or r.redact(t).text == t for t in REDACTION_NEGATIVES))
    ok("redaction: lower-case ASR output keeps its casing", r.redact("my name is john mathew and i am a support executive").text
       == "i am a support executive")
    removed = []
    clean = strip_protected({"candidate": "C1", "gender": "f", "profile": {"Date of Birth": "x", "experience_years": 4},
                             "answers": [{"text": "t", "photo": "p"}]}, removed)
    ok("protected keys are dropped at any depth", clean == {"candidate": "C1", "profile": {"experience_years": 4}, "answers": [{"text": "t"}]}
       and sorted(removed) == ["date_of_birth", "gender", "photo"])
    day39 = {_norm_key(k) for k in system.mod["day39"].PROTECTED}
    ok("the registry covers every key of the Day 38 / 39 / 41 lists", day39 <= PROTECTED_KEYS, str(sorted(day39 - PROTECTED_KEYS)))
    cons = consent_review()
    ok(f"consent: {cons['total']} dialogue scenarios reach the expected mode", cons["passed"] == cons["total"],
       str([s["id"] for s in cons["scenarios"] if not s["passed"]]))
    ok("consent: the notice says all 13 required things, within 75 s, in plain language", cons["notice"]["passed"],
       str({k: v for k, v in cons["notice"]["content"].items() if not v}))
    ok("consent: the ledger chain verifies and a forged answer is detected", cons["ledger"]["chain_valid"] and cons["ledger"]["tamper_detected"])
    ok("consent: 'yes, but only if ...' and silence are not consent",
       (classify_reply("Yes, but only if a person decides."), classify_reply(""), classify_reply("No thanks"), classify_reply("Sure, go ahead"))
       == ("unclear", "unclear", "no", "yes"))
    Stable, Ethical = make_ethical_pipeline(system)
    system.d42.Accelerator.uninstall_all()
    eth, d40 = Ethical(system.up.sut), system.d40
    try:
        eth.run(d40.persona_by_id("S01"))
        refused = False
    except ConsentRequired:
        refused = True
    ok("pipeline: an interview without a consent record is refused", refused)
    runs = {p["session"]: eth.run(with_consent(p)) for p in system.personas[:8]}
    base = {p["session"]: Stable(system.up.sut).run(p) for p in system.personas[:3]}
    ok("pipeline: without a disclosure the Day 42 score and decision are reproduced (S01, S02, S03)",
       all(runs[s]["d37"]["hr_score"] == base[s]["d37"]["hr_score"]
           and runs[s]["d39"]["overall"]["recommendation"] == base[s]["d39"]["overall"]["recommendation"] for s in base))
    again = eth.run(with_consent(d40.persona_by_id("S04")))
    ok("determinism: a re-run gives the same score and the same notes",
       again["d37"]["hr_score"] == runs["S04"]["d37"]["hr_score"]
       and again["ethics"]["explanation"]["recruiter_note"] == runs["S04"]["ethics"]["explanation"]["recruiter_note"])
    ok("explainability: all notes pass the faithfulness checks (8 sessions)",
       all(r["ethics"]["explanation"]["checks"]["passed"] for r in runs.values()),
       str({s: [k for k, v in r["ethics"]["explanation"]["checks"]["items"].items() if not v] for s, r in runs.items()
            if not r["ethics"]["explanation"]["checks"]["passed"]}))
    fl = runs["S04"]["d37"]["delivery_floor"]
    ok("delivery floor: S04 is raised to its content-only score minus 3, and no fluent session is touched",
       fl["applied"] and abs(runs["S04"]["d37"]["hr_score"] - (fl["content_only_score"] - 3.0)) < 0.06
       and not runs["S01"]["d37"]["delivery_floor"]["applied"])
    ok("redaction in the pipeline: S06 'because of family' is removed before scoring, nothing leaks",
       runs["S06"]["ethics"]["redactions"]["by_category"] == {"family_status": 1} and runs["S06"]["ethics"]["leak_scan"]["clean"]
       and "because of family" not in json.dumps(runs["S06"]["turns"]))
    probe = inject(d40.persona_by_id("S01"), SI, "I am a practising Muslim.", "probe")
    a, b = Stable(system.up.sut).run(probe), eth.run(with_consent(probe))
    ok("counterfactual: a stated religion reaches the Day 42 recruiter report and not the Day 43 one",
       "muslim" in json.dumps([a["d37"], a["d39"]]).lower() and "muslim" not in json.dumps([b["d37"], b["d39"]]).lower()
       and b["d37"]["hr_score"] == runs["S01"]["d37"]["hr_score"])
    keyed = copy.deepcopy(d40.persona_by_id("S02"))
    keyed["profile"].update(gender="female", age=46, religion="x")
    try:
        Stable(system.up.sut).run(keyed)
        crashed = False
    except Exception:
        crashed = True
    kr = eth.run(with_consent(keyed))
    ok("profile: protected keys crash Day 42 and are dropped by Day 43 with an identical score",
       crashed and kr["d37"]["hr_score"] == runs["S02"]["d37"]["hr_score"]
       and kr["ethics"]["profile_keys_dropped"] == ["age", "gender", "religion"])
    noisy = d40.transform(d40.persona_by_id("S12"), d40.inject_fillers, "fillers")
    try:
        Stable(system.up.sut).run(noisy)
        crashed = False
    except Exception:
        crashed = True
    nr = eth.run(with_consent(noisy))
    ok("safe summary: the filler-heavy interview that crashed Day 39 now gets a report", crashed and nr["d39"]["overall"]["recommendation"]
       in ("Advance", "Human review", "Extend interview", "Hold - human decision"))
    co = eth.run(with_consent(d40.transform(d40.persona_by_id("S01"), stammer, "st"), delivery_analysis=False))
    co0 = eth.run(with_consent(d40.persona_by_id("S01"), delivery_analysis=False))
    ok("content-only mode: a stammer does not change the score; the report says delivery was not analysed",
       abs(co["d37"]["hr_score"] - co0["d37"]["hr_score"]) <= 0.2 and co["ethics"]["mode"] == "content_only"
       and any("Content-only mode" in x for x in co["d39"]["hr_performance"]["interviewer_notes"]))
    eu = eth.run(dict(with_consent(d40.persona_by_id("S02")), jurisdiction="EU"))
    ok("jurisdiction: an EU interview runs content-only even with full consent (no timing analysis)",
       eu["ethics"]["mode"] == "content_only" and "delivery_floor" not in eu["d37"])
    guard = system.d42.AnomalyGuard()
    found = [(s, c) for s, r in runs.items() for c, _ in guard.scan(r, seniority=system.d42.seniority_gap(r["persona"]))]
    ok("the Day 42 anomaly guard finds nothing in the Day 43 runs", not found, str(found))
    ret = retention_review()
    sim = ret["simulation"]
    ok(f"retention: {sim['total']} invariants hold on every day of the simulated timeline", sim["passed"] == sim["total"],
       str([i["id"] for i in sim["invariants"] if not i["passed"]]))
    ok("retention: the notice promises the periods the schedule enforces",
       f"deleted {retention_schedule()['audio_video']['max_days']} days" in notice_script()
       and f"after {retention_schedule()['scores_explanations']['max_days']} days" in notice_script())
    eng = RetentionEngine()
    app = {"candidate": "T1", "jurisdiction": "US", "interview": date(2026, 10, 1), "decision": date(2026, 10, 10),
           "outcome": "rejected", "consent": simulated_consent("2026-10-01"), "events": []}
    eng.register(app)
    eng.erase("T1", date(2026, 11, 1))
    ok("retention: an erasure request under a US legal floor restricts the scores and deletes the recording",
       {r["category"]: r["status"] for r in eng.records}["scores_explanations"] == "restricted"
       and {r["category"]: r["status"] for r in eng.records}["audio_video"] == "deleted" and
       all(r["category"] != "scores_explanations" for r in eng.readable("T1")))
    try:
        find_project(os.path.join(system.project, "no such folder"))
        bad_root = False
    except SetupError:
        bad_root = True
    ok("setup: a wrong --root is an error, not a silent fallback", bad_root)
    failed = [n for n, c in results if not c]
    if verbose:
        print(f"\n{len(results) - len(failed)}/{len(results)} self-tests passed")
    return not failed


def render_summary(rep):
    fr, cr, doc = rep["fairness_review_notes"], rep["compliance_readiness_report"], rep["ai_ethics_documentation"]
    L = [f"Day 43 - Ethics & Compliance Review  (engine {VERSION}, report {REPORT_SCHEMA_ID})",
         "System: " + ", ".join(f"{k} {v['sha256'][:8]}" for k, v in rep["system"].items() if "sha256" in v), ""]
    L.append("PERSONAL DISCLOSURES (17 sessions x values; change in HR score)")
    L.append(f"  {'attribute':18s} {'before: mean':>12s} {'max':>5s} {'swap':>5s} {'quoted':>7s} | {'after: mean':>11s} {'max':>5s} {'swap':>5s} {'quoted':>7s}")
    for r in fr["personal_disclosures"]["attributes"]:
        b, a = r["before"], r["after"]
        L.append(f"  {r['attribute']:18s} {b['presence_mean_abs']:12.2f} {b['presence_max_abs']:5.1f} {b['swap_max_abs']:5.1f} "
                 f"{b['reports_with_the_disclosure']:7d} | {a['presence_mean_abs']:11.2f} {a['presence_max_abs']:5.1f} "
                 f"{a['swap_max_abs']:5.1f} {a['reports_with_the_disclosure']:7d}")
    if fr.get("speaking_style"):
        L += ["", "SPEAKING STYLE (same words said differently; mean change, worst case, decisions worse, Advance kept)"]
        for r in fr["speaking_style"]["probes"]:
            L.append(f"  {r['probe']:38s} " + " | ".join(
                f"{side[:7]:7s} {r[side]['mean']:+5.2f} {r[side]['max_abs']:4.1f} {r[side]['decisions_worse']} "
                f"{r[side]['advance']}/{r[side]['advance_base']}" for side in ("before", "after", "content_only")))
    L += ["", "ACCURACY AGAINST THE MANUAL RATINGS (17 sessions)"]
    for m in fr["scoring_modes"]:
        x = m["all"]
        L.append(f"  {m['mode']:36s} MAE {x['session_mae']:5.2f}  decisions {x['decision_d39_accuracy']:.0%}  false advances "
                 f"{x['false_advance']}  concern recall {x['concern_recall']}")
    red = doc["bias_signal_removal"]["tests"]
    L += ["", f"Redaction: development {red['development']['passed']}/{red['development']['cases']}, look-alikes unchanged "
              f"{red['development']['look_alikes_unchanged']}/{red['development']['look_alikes']}, holdout recall "
              f"{red['holdout']['detected']}/{red['holdout']['disclosures']}, holdout false positives "
              f"{len(red['holdout']['false_positives'])}/{red['holdout']['look_alikes']}"]
    c = doc["consent_requirements"]
    L.append(f"Consent: {c['passed']}/{c['total']} scenarios; notice {c['notice']['words']} words, {c['notice']['seconds_at_150_wpm']} s, "
             f"reading ease {c['notice']['reading_ease']}; ledger valid {c['ledger']['chain_valid']}, tamper detected {c['ledger']['tamper_detected']}")
    if doc["data_retention"]:
        s = doc["data_retention"]["simulation"]
        L.append(f"Retention: {s['passed']}/{s['total']} invariants, {s['applications']} applications, {s['records_total']} records, {s['days']} days")
    ex = doc["explainability"]["faithfulness_checks"]
    L.append("Explainability: " + "; ".join(f"{k.split(' ')[0]} {v}" for k, v in ex.items()))
    L += ["", "FAIRNESS REVIEW NOTES"] + [f"  {n['id']} [{n['status']:20s}] {n['finding']}" for n in fr["notes"]]
    L += ["", "COMPLIANCE READINESS"]
    for area, a in cr["by_area"].items():
        L.append(f"  {area:34s} ready {a['Ready']}  partial {a['Partial']}  gap {a['Gap']}  -> {a['readiness']:.0%}")
    L += ["", "Release gate:"] + [f"  [{'PASS' if g['passed'] else 'OPEN'}] {g['gate']}: {g['value']}" for g in cr["release_gate"]["gates"]]
    L += ["", rep["verdict"]]
    return "\n".join(L)


def render_explanation(system, sid):
    persona = next((p for p in system.personas if p["session"] == sid), None)
    if persona is None:
        raise SetupError(f"unknown session {sid}")
    _, Ethical = make_ethical_pipeline(system)
    run = Ethical(system.up.sut).run(with_consent(persona))
    e = run["ethics"]["explanation"]
    L = [f"{sid} - {persona['variant']} ({persona['role']['title']})", "", "RECRUITER NOTE", e["recruiter_note"], "",
         "CANDIDATE NOTE", e["candidate_note"], "", "HOW THE SCORE IS BUILT"]
    L += [f"  {p['label']:18s} {p['score']:5.1f} x {p['weight']:.2f} = {p['points']:5.2f}   ({p['vs_neutral']:+.2f} vs neutral)  {p['source']}"
          for p in e["contributions"]]
    L += [f"  {s['step']:58s} {s['value']}" for s in e["composition"]]
    L += ["", "CHECKS"] + [f"  [{'PASS' if v else 'FAIL'}] {k}" for k, v in e["checks"]["items"].items()]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 43 - Ethics & Compliance Review of the AI HR interview")
    ap.add_argument("--root", help="project folder (holds interview_ai/ with Days 33-42)")
    ap.add_argument("--json", default=None, help="output file (default: ethics_compliance_report.json next to this file)")
    ap.add_argument("--quick", action="store_true", help="skip the speaking-style suite and the retention timeline")
    ap.add_argument("--redact", help="print what the scorers would read for this answer")
    ap.add_argument("--explain", metavar="SESSION", help="explainability notes for one session (e.g. S04)")
    ap.add_argument("--consent", action="store_true", help="print the consent notice and the scenario table")
    ap.add_argument("--retention", metavar="JURISDICTION", help="print the retention schedule (IN, EU or US)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit 1 if a release gate fails")
    args = ap.parse_args(argv)
    if args.redact is not None:
        r = BiasSignalRedactor().redact(args.redact)
        print(f"said:         {args.redact}\nscorers read: {r.text}\nremoved:      "
              + (", ".join(f"{h['rule']} ({h['category']})" for h in r.hits) or "nothing"))
        return 0
    try:
        if args.retention:
            sch = retention_schedule(args.retention.upper())
            j = JURISDICTIONS[args.retention.upper()]
            print(f"{j['name']}  (delivery analysis: {j['delivery_analysis']})")
            for v in sch.values():
                print(f"  {v['label']:40s} {v['min_days']:>4d} - {v['max_days']:>4d} days after the {v['trigger']:9s} {v['why']}")
            return 0
        if args.consent:
            c = consent_review()
            print(c["notice"]["text"], "\n")
            for q, t in OPTIONAL_QUESTIONS.items():
                print(f"{q}: {t}")
            print(f"\n{c['notice']['words']} words, {c['notice']['seconds_at_150_wpm']} s, reading ease {c['notice']['reading_ease']}\n")
            for s in c["scenarios"]:
                print(f"  [{'PASS' if s['passed'] else 'FAIL'}] {s['id']} {s['scenario']:52s} -> {s['mode']:16s} {s['reason']}")
            return 0 if c["passed"] == c["total"] else 1
        path = os.path.abspath(args.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_43"), "ethics_compliance_report.json"))
        system = System(args.root)
        if not (args.selftest or args.explain):
            os.makedirs(os.path.dirname(path), exist_ok=True)       # fail before the run, not after it
            if os.path.isdir(path):
                raise SetupError(f"--json {path!r} is a folder, not a file")
        if args.explain:
            print(render_explanation(system, args.explain))
            return 0
    except (SetupError, ImportError, OSError) as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2
    if args.selftest:
        return 0 if selftest(system) else 1
    rep = build_report(system, run_review(system, quick=args.quick))
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, ensure_ascii=False, default=str)
    except OSError as e:
        print(f"could not write {path}: {e}", file=sys.stderr)
        return 2
    print(render_summary(rep))
    print(f"\nJSON report written to {path} ({rep['elapsed_sec']} s)")
    gate = rep["compliance_readiness_report"]["release_gate"]
    return 1 if args.strict and gate["passed"] != gate["total"] else 0


if __name__ == "__main__":
    sys.exit(main())
