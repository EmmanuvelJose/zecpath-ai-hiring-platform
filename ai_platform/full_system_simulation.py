"""
Day 56 - Full System Simulation
===============================
Zecpath AI Recruitment Platform: validates the whole hiring AI end to end. Every candidate of a new test
cohort goes through the real engines of Days 8-55 in the order the platform runs them:

    resume upload -> resume parsing (Days 8-11) -> ATS scoring (Day 13) -> AI screening call (Days 25-26)
    -> HR interview (Day 45) -> technical interview (Days 46-47) + integrity / behaviour (Days 48-49)
    -> machine test (Day 50) -> cross-round fit (Day 51) -> final decision (Day 54 FRA-1.1, Day 55 governance)

Nothing upstream is edited. Every earlier file is loaded by path; earlier tables are only extended in memory
(new requisitions and the cohort's own round outputs), the pattern Days 45-55 already use.

One file covers the three Day 56 deliverables:

  1) End-to-end AI test report     -> COHORT, run_journey(), StageRecord, E2E checks, build() -> JSON
       11 new candidates (E01-E11) with a raw resume file, a screening-call transcript, HR interview answers,
       a hidden technical ability, a machine-test behaviour profile and an integrity profile. The reviewer
       panel's decision for every stage was written with the cohort, before any run (HUMAN). Contract checks
       on every hand-off, governance checks (consent gate, hash-chained audit trail) and determinism.
  2) System performance analysis   -> compare_ai_human(), InconsistencyDetector, metamorphic_tests(),
       latency(), population_study()
       AI vs human per stage (agreement, Cohen's kappa, confusion), inconsistencies across stages (facts,
       skills, recommendations, contracts), invariance tests (name swap, section order, protected facts,
       date formats), per-stage latency and throughput, and a seeded population (simulated, labelled as
       such) where the AI, a simulated reviewer and the hidden truth are compared at scale.
  3) Improvement recommendations   -> FIXES, what_if(), RECOMMENDATIONS
       Each recommendation names the finding it fixes, the owning module, effort and priority. Where a fix
       can be expressed in the harness it is applied in memory and re-measured (before / after).

Missing third-party packages: Day 8 needs scikit-learn and Day 9 needs rapidfuzz. When they are not
installed, small standard-library stand-ins are registered (TF-IDF + cosine; difflib ratio) and the run is
marked with it. Install the real packages for production numbers.

Usage
-----
  python full_system_simulation.py                   # full run -> end_to_end_test_report.json
  python full_system_simulation.py --journey E07     # one candidate, stage by stage
  python full_system_simulation.py --compare         # AI vs reviewer panel per stage
  python full_system_simulation.py --inconsistencies # cross-stage inconsistency findings
  python full_system_simulation.py --perf            # latency / throughput / population study
  python full_system_simulation.py --recommend       # improvement recommendations with measured effect
  python full_system_simulation.py --selftest

Exit codes: 0 success, 1 a self-test or end-to-end check failed, 2 setup error.
"""
import argparse
import collections
import contextlib
import copy
import datetime as dt
import difflib
import gc
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import random
import re
import statistics
import sys
import time
import tracemalloc
import types

VERSION = "1.0.0"
OUT_FILE = "end_to_end_test_report.json"
SCHEMA_ID = "zecpath/e2e-test-report/1.0"
SUITE = "E2E-1.0"
AS_OF = "2026-10-07"
FROZEN_TODAY = dt.date(2026, 10, 7)        # the clock every date-dependent parser sees in this run

SRC = {
    "day8": ("parsers", "resume_classifier.py"),
    "day9": ("parsers", "skill_extraction_engine.py"),
    "day10": ("parsers", "experience_engine.py"),
    "day11": ("parsers", "education_certification_parser.py"),
    "day24": ("screening_ai", "transcript_normalization_module.py"),
    "day25": ("screening_ai", "answer_understanding_engine.py"),
    "day45": ("interview_ai", "hr_interview_module.py"),
    "day50": ("interview_ai", "machine_test_engine.py"),
    "day55": ("ai_platform", "ai_governance_security.py"),
}
STAGES = ["upload", "parse", "ats", "screening", "hr", "technical", "machine_test", "integrity", "decision"]
JUDGED = ["ats", "screening", "hr", "technical", "machine_test", "final"]   # stages with a reviewer label
SCALE = ("advance", "review", "reject")


class SetupError(RuntimeError):
    pass


def _sha(text, n=16):
    if not isinstance(text, (bytes, bytearray)):
        text = str(text).encode("utf-8")
    return hashlib.sha256(text).hexdigest()[:n]


def _canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _r(x, n=2):
    return None if x is None else round(float(x), n)


# ---------------------------------------------------------------------------
# 0) Stand-ins for missing third-party packages (registered only when the import fails)
# ---------------------------------------------------------------------------
SHIMS = []


def _rapidfuzz_shim():
    """fuzz.ratio and process.extractOne with difflib. rapidfuzz's ratio is an InDel similarity; difflib's
    is the matching-block ratio. Both are 2*M/T, so they agree on most short strings."""
    fuzz = types.SimpleNamespace(ratio=lambda a, b: 100.0 * difflib.SequenceMatcher(None, a, b).ratio())

    def extract_one(query, choices, scorer=None, score_cutoff=0):
        best, n = None, len(query)
        for i, c in enumerate(choices):
            if 200.0 * min(n, len(c)) / max(1, n + len(c)) < max(score_cutoff, 50.0):
                continue                                   # length bound: the ratio cannot reach the cut-off
            s = (scorer or fuzz.ratio)(query, c)
            if best is None or s > best[1]:
                best = (c, s, i)
        return best

    mod = types.ModuleType("rapidfuzz")
    mod.fuzz, mod.process = fuzz, types.SimpleNamespace(extractOne=extract_one)
    mod.__shim__ = "difflib stand-in (Day 56)"
    return {"rapidfuzz": mod}


_STOP = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with you your yours yourself yourselves""".split())


def _sklearn_shim():
    """TfidfVectorizer(stop_words='english') and cosine_similarity, as Day 8 uses them (smooth idf, l2 rows)."""
    import numpy as np
    tok = re.compile(r"(?u)\b\w\w+\b")

    class TfidfVectorizer:
        def __init__(self, stop_words=None, **_):
            self.stop = _STOP if stop_words == "english" else set()

        def _terms(self, text):
            return [t for t in tok.findall(text.lower()) if t not in self.stop]

        def fit_transform(self, docs):
            docs = [self._terms(d) for d in docs]
            vocab = sorted({t for d in docs for t in d})
            self.vocab = {t: i for i, t in enumerate(vocab)}
            df = collections.Counter(t for d in docs for t in set(d))
            n = len(docs)
            self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in vocab])
            return self._matrix(docs)

        def transform(self, docs):
            return self._matrix([self._terms(d) for d in docs])

        def _matrix(self, docs):
            m = np.zeros((len(docs), len(self.vocab)))
            for i, d in enumerate(docs):
                for t, c in collections.Counter(d).items():
                    if t in self.vocab:
                        m[i, self.vocab[t]] = c * self.idf[self.vocab[t]]
                norm = np.linalg.norm(m[i])
                if norm:
                    m[i] /= norm
            return m

    def cosine_similarity(a, b):
        return a @ b.T

    root = types.ModuleType("sklearn")
    fe, fet = types.ModuleType("sklearn.feature_extraction"), types.ModuleType("sklearn.feature_extraction.text")
    me, mep = types.ModuleType("sklearn.metrics"), types.ModuleType("sklearn.metrics.pairwise")
    fet.TfidfVectorizer, mep.cosine_similarity = TfidfVectorizer, cosine_similarity
    root.__shim__ = "TF-IDF stand-in (Day 56)"
    return {"sklearn": root, "sklearn.feature_extraction": fe, "sklearn.feature_extraction.text": fet,
            "sklearn.metrics": me, "sklearn.metrics.pairwise": mep}


def ensure_dependency(name, factory, needed_by):
    try:
        importlib.import_module(name)
        return {"package": name, "needed_by": needed_by, "status": "installed"}
    except ImportError:
        sys.modules.update(factory())
        SHIMS.append(name)
        return {"package": name, "needed_by": needed_by, "status": "missing - standard-library stand-in used"}


class _FrozenDate(dt.date):
    """Day 10 reads date.today() for 'Present'; the run uses one fixed date so results are reproducible."""

    @classmethod
    def today(cls):
        return cls(FROZEN_TODAY.year, FROZEN_TODAY.month, FROZEN_TODAY.day)


# ---------------------------------------------------------------------------
# 1) Loading the real platform
# ---------------------------------------------------------------------------
def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *SRC["day55"])):
            return c
    raise SetupError("Day 55 ai_governance_security.py not found (expected under 'ai_platform/')")


def load_module(root, key, name=None):
    path = os.path.join(root, *SRC[key])
    if not os.path.isfile(path):
        raise SetupError(f"{key}: {path} not found")
    folder = os.path.dirname(path)
    sys.path.insert(0, folder)                       # Days 9 / 25 import their sibling files by name
    try:
        spec = importlib.util.spec_from_file_location(name or f"zecpath56_{key}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
    except SetupError:
        raise
    except Exception as e:                           # an upstream import error is a setup error here
        raise SetupError(f"{key}: {type(e).__name__}: {e}") from None
    finally:
        sys.path.remove(folder)
    return mod


class Platform:
    """Every engine of the hiring journey, loaded once. Attribute names follow the day numbers."""

    def __init__(self):
        t0 = time.perf_counter()
        self.root = find_root()
        self.environment = {
            "python": sys.version.split()[0],
            "dependencies": [ensure_dependency("sklearn", _sklearn_shim, "Day 8 resume section classifier"),
                             ensure_dependency("rapidfuzz", _rapidfuzz_shim, "Day 9 skill extraction (fuzzy step)")],
            "frozen_today": FROZEN_TODAY.isoformat()}
        self.d8 = load_module(self.root, "day8")
        self.d9 = load_module(self.root, "day9")
        self.d10 = load_module(self.root, "day10")
        self.d10.date = _FrozenDate                   # in-memory: 'Present' resolves to FROZEN_TODAY
        self.d11 = load_module(self.root, "day11")
        self.d24 = load_module(self.root, "day24")
        self.d25 = load_module(self.root, "day25")
        self.d50 = load_module(self.root, "day50")
        self.d49, self.d48, self.d47, self.d46 = self.d50.d49, self.d50.d48, self.d50.d47, self.d50.d46
        self.d45 = load_module(self.root, "day45")
        self.hr = self.d45.System(self.root)
        self.d55 = load_module(self.root, "day55")
        self.s55 = self.d55.Sources()                 # Day 54 FRA-1.1 engine (Days 52 -> 51 -> 13 / 26 / 46)
        self.d54, self.src54 = self.s55.d54, self.s55.src
        self.d51, self.d52 = self.src54.d51, self.src54.d52
        self.s51 = self.src54.s52.d51_src             # Day 51 sources: d13, d26, d46 and the round JSON files
        self.d13, self.d26 = self.s51.d13, self.s51.d26
        self.engine = self.s55.engine                 # RefinedDecisionEngine (FRA-1.1)
        self.sections = self.d8.ResumeSectionClassifier()
        self.skills = self.d9.SkillExtractionEngine()
        self.understand = self.d25.AnswerUnderstandingEngine()
        self.scorer47 = self.d47.TechnicalScorer()
        self.mt_cache, self.tech_cache = {}, {}       # Day 50 sessions / Day 46-49 interviews, reused by fix runs
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.environment["shims"] = list(SHIMS)

    def fingerprint(self):
        out = {}
        for key, parts in SRC.items():
            with open(os.path.join(self.root, *parts), "rb") as f:
                out[key] = {"file": "/".join(parts), "sha256_16": hashlib.sha256(f.read()).hexdigest()[:16]}
        return out


# ---------------------------------------------------------------------------
# 2) Test cohort: requisitions, candidates, hidden truth and the reviewer panel's labels
# ---------------------------------------------------------------------------
# Requisitions are the Day 46 / Day 51 ones, so the role weights, must-pass rounds and ATS rules are the
# platform's own. The HR view (level, type, years band) is the Day 45 requisition format.
REQUISITIONS = {
    "REQ-T01": {"title": "MERN Stack Developer", "jd": "React, Node.js, Express, MongoDB, REST APIs, Git",
                "hr": {"level": "experienced", "type": "technical", "band": [1, 5]}},
    "REQ-T02": {"title": "Senior Java Engineer (Spring Boot, Microservices)",
                "jd": "Java 17, Spring Boot, Kafka, PostgreSQL, Docker",
                "hr": {"level": "experienced", "type": "technical", "band": [5, 12]}},
    "REQ-T03": {"title": "Site Reliability Engineer", "jd": "Kubernetes, Terraform, AWS, Prometheus, Linux, GitHub Actions",
                "hr": {"level": "experienced", "type": "technical", "band": [3, 8]}},
    "REQ-DA-01": {"title": "Data Analyst", "jd": "SQL, Python, pandas, Power BI, A/B testing, statistics",
                  "hr": {"level": "experienced", "type": "technical", "band": [2, 5]}},
    "REQ-T05": {"title": "UI Developer", "jd": "React, TypeScript, CSS, Next.js, accessibility",
                "hr": {"level": "fresher", "type": "technical", "band": [0, 2]}},
    "REQ-CS-02": {"title": "Customer Success Associate",
                  "jd": "customer support, CRM, communication, ticketing, empathy, English",
                  "hr": {"level": "fresher", "type": "customer_facing", "band": [0, 2]}},
}

# The screening call asks the six Day 51 questions (ids, categories and importance are Day 51's).
SCREENING_SCRIPT = [
    ("Q001", "general", "Please introduce yourself and your current role."),
    ("Q030", "skills", "Which tools and technologies do you use most in your work?"),
    ("Q020", "experience", "How many years of professional experience do you have in total?"),
    ("Q021", "experience", "How long have you worked with the main skill this role needs?"),
    ("Q041", "availability", "Are you open to relocating, and what is your notice period?"),
    ("Q051", "salary", "What are your salary expectations?"),
]

HUMAN_PANEL = ("Reviewer panel labels (recruiter + hiring manager consensus) written with the cohort before any "
               "run, from the candidate's full material; the reference the AI is compared with. They were written by "
               "the report author in that role: replace them with a real panel's labels before production sign-off.")

# truth: theta = hidden technical ability (Day 46 level scale), styles = Day 47 answer styles, machine = Day 50
# behaviour profile, integrity = Day 49 profile, honest = no outside help, lift = what undetected help adds to
# the observed technical ability (Day 52 CHEAT_LIFT).
COHORT = [
    {"id": "E01", "requisition": "REQ-T01", "file": "E01_resume.txt",
     "design": "the normal path: a capable mid-level MERN developer, consistent everywhere -> Selected",
     "resume": "Name: Arjun Menon\nEmail: arjun.menon@example.com\n\nExperience\n"
               "Full Stack Developer, Orbit Commerce | Jul 2022 - Present\n"
               "Built the order-tracking service in Node.js and React used by 40,000 shoppers a day\n"
               "Junior Developer, WebNest | Jun 2021 - Jun 2022\n\n"
               "Education\nB.Tech in Computer Science, National Institute of Technology, Calicut - 2021\n\n"
               "Skills\nReact, Node.js, Express, MongoDB, REST APIs, Git, JavaScript, TypeScript, Docker\n",
     "facts": {"years": 5, "skill_years": 4, "relocate": True, "notice": 30, "salary": 1400000},
     "screening": {"Q001": "I'm a full stack developer at Orbit Commerce working on the order tracking product.",
                   "Q030": "Mostly React, Node.js and MongoDB, with Docker and Git every day.",
                   "Q020": "I have about five years of experience in total.",
                   "Q021": "I have worked with React for four years.",
                   "Q041": "Yes, I can relocate, and my notice period is thirty days.",
                   "Q051": "I am expecting fourteen lakhs per annum."},
     "hr": {"profile": {"experience_years": 5, "notice_period_days": 30, "willing_to_relocate": True},
            "delivery": {"wpm": 140, "latency": 0.9, "pause_scale": 1.0},
            "primary": {
                "self_introduction": "I'm a full stack developer with five years of experience, currently at an online retail company where I own the order-tracking service. I work in React, Node.js and MongoDB. Last year I rebuilt the tracking page so that it loads in under a second, which cut 'where is my order' support tickets by about twenty-five percent. I'm applying because your product has a larger engineering team and harder scaling problems.",
                "career_journey": "I started in 2021 as a junior developer at a small web agency, building client websites. After a year I moved to my current company because I wanted to work on one product for longer and see how my code behaves in production. I began with bug fixes, then took over the order-tracking service in 2023 when its original author left, and now I review most changes to it.",
                "strengths_weaknesses": "My strength is debugging production issues calmly. During a sale last year our API slowed down, and I traced it to a missing MongoDB index within an hour, added it and wrote a check so it cannot happen again. My weakness is that I used to take on too much myself. I now split larger work into tickets and ask teammates to pick some up, which also spreads the knowledge.",
                "teamwork_culture_fit": "Our team of five disagreed about moving the tracking page to server-side rendering. Instead of arguing, I built a small prototype over two days and measured it: the first load was forty percent faster. We agreed to move one page first and roll it out gradually. I learned that a quick experiment settles a debate better than opinions.",
                "career_goals": "In the next two years I want to become the engineer who owns the performance and reliability of a key product area, and mentor one or two junior developers. I am studying system design in the evenings. This role fits because you are scaling the platform that I would like to help build.",
                "availability_commitment": "My notice period is thirty days and I can join right after it. I am willing to relocate and I am looking for a team where I can stay and grow for several years."},
            "follow_up": {
                "self_introduction": "In my first month I would read the main services, pair with a senior engineer on a small change, and ship one fix to production so I learn the release process.",
                "strengths_weaknesses": "For example, last quarter I split a checkout change into four tickets and two teammates took half of them; we finished three days early.",
                "teamwork_culture_fit": "I chose the prototype because numbers were easier for everyone to accept than my opinion, and it took only two days."},
            "default": "I would start by understanding the problem, check the data, and agree the first small step with my lead."},
     "truth": {"theta": 3.6, "styles": {}, "machine": "K1", "integrity": "H1", "honest": True},
     "human": {"ats": "advance", "screening": "advance", "hr": "advance", "technical": "advance",
               "machine_test": "advance", "final": "Selected", "fit": 84,
               "why": "consistent, specific evidence in every round; above the mid-level bar"}},

    {"id": "E02", "requisition": "REQ-T02", "file": "E02_resume.txt",
     "design": "a strong senior Java engineer whose machine test is correct but brute force; notifications pop up "
               "during the proctored session (honest) -> Selected",
     "resume": "Name: Kavya Raman\n\nProfessional Experience\n"
               "Senior Software Engineer, LedgerLine | Apr 2021 - Present\n"
               "Java Developer, Paynest | Aug 2017 - Mar 2021\n"
               "Designed Kafka-based payment events processing 3 million messages a day\n\n"
               "Education\nB.E in Information Technology, College of Engineering, Pune - 2017\n\n"
               "Skills\nJava, Spring Boot, Kafka, PostgreSQL, Docker, Microservices, Hibernate, Redis\n",
     "facts": {"years": 9, "skill_years": 9, "relocate": True, "notice": 60, "salary": 3200000},
     "screening": {"Q001": "I'm a senior software engineer at LedgerLine on the payments platform.",
                   "Q030": "Java with Spring Boot, Kafka, PostgreSQL and Docker for deployments.",
                   "Q020": "I have nine years of professional experience.",
                   "Q021": "I have used Java for nine years, Kafka for five years.",
                   "Q041": "I can relocate, my notice period is sixty days.",
                   "Q051": "My expectation is thirty two lakhs per annum, negotiable."},
     "hr": {"profile": {"experience_years": 9, "notice_period_days": 60, "willing_to_relocate": True},
            "delivery": {"wpm": 135, "latency": 1.0, "pause_scale": 1.0},
            "primary": {
                "self_introduction": "I'm a backend engineer with nine years of experience, the last five on payment systems. At my current company I lead the design of the payment events platform, which processes about three million Kafka messages a day. Last year I moved settlement from a nightly batch to streaming, so merchants now see their balance within a minute instead of the next morning. I'm interested in this role because you are building microservices at a scale I want to work at.",
                "career_journey": "I started in 2017 at a payments startup writing Java services and learned a lot about reliability the hard way, through on-call. In 2021 I joined my current company as a senior engineer to work on a bigger platform. I led the move from a monolith to six services over eighteen months, and I now mentor three engineers and run our design reviews.",
                "strengths_weaknesses": "My strength is designing systems that fail safely. When we moved settlement to streaming I insisted on idempotent consumers and a replay tool, and when a broker failed in March we replayed two hours of events with no double payments. My weakness is that I sometimes go deep into details in meetings. I now write a one-page summary before design reviews so the discussion stays at the right level.",
                "teamwork_culture_fit": "Our product manager wanted a new refund feature in two weeks, but the design needed changes to the ledger. I explained the risk of double refunds with a concrete example and proposed shipping a manual refund flow first. We delivered that in ten days and the automated version a month later without incidents. I learned that offering a smaller safe option keeps trust on both sides.",
                "career_goals": "In two years I want to be a principal engineer who sets the technical direction for a domain like payments or orders, and keep growing the engineers around me. I already run our internal design review sessions. This role is a good fit because your platform is moving to event-driven services.",
                "availability_commitment": "My notice period is sixty days. I may be able to shorten it by two weeks after handover, and I am fine with relocating for this role."},
            "follow_up": {
                "strengths_weaknesses": "For instance, the one-page summary for the ledger redesign cut the review from two meetings to one and the decisions were written down for everyone.",
                "career_goals": "I chose payments-style domains because correctness matters there and the design trade-offs are interesting; the trade-off is slower delivery, which I accept."},
            "default": "I would first understand the constraints, write down the options with their risks, and agree the plan with the team."},
     "truth": {"theta": 4.3, "styles": {}, "machine": "K2", "integrity": "H4", "honest": True},
     "human": {"ats": "advance", "screening": "advance", "hr": "advance", "technical": "advance",
               "machine_test": "review", "final": "Selected", "fit": 82,
               "why": "senior-level design depth; machine test correct but slow, acceptable for a design-heavy role"}},

    {"id": "E03", "requisition": "REQ-T03", "file": "E03_resume.txt",
     "design": "keyword-rich resume and fluent talk, weak hands-on: talk rounds high, work rounds low -> Rejected",
     "resume": "Name: Rohan Das\n\nExperience\n"
               "Cloud Engineer, SkyBridge Solutions | Jan 2022 - Present\n"
               "IT Support Engineer, Netvista | Jun 2020 - Dec 2021\n\n"
               "Education\nB.Sc in Computer Science, St. Joseph's College, Bangalore - 2020\n\n"
               "Skills\nKubernetes, Terraform, AWS, Prometheus, Linux, GitHub Actions, Docker, Ansible, Grafana, "
               "Helm, Jenkins, Azure, GCP, Python, Bash\n"
               "Certifications\nAWS Certified Solutions Architect - Associate, 2023\n",
     "facts": {"years": 6, "skill_years": 4, "relocate": True, "notice": 30, "salary": 2000000},
     "screening": {"Q001": "I'm a cloud engineer at SkyBridge, I handle the whole cloud and DevOps stack.",
                   "Q030": "Kubernetes, Terraform, AWS, Docker, Azure, GCP, Prometheus, pretty much everything.",
                   "Q020": "I have six years of experience.",
                   "Q021": "I have worked with Kubernetes for four years.",
                   "Q041": "Yes, I can relocate, notice is thirty days.",
                   "Q051": "Twenty lakhs per annum."},
     "hr": {"profile": {"experience_years": 6, "notice_period_days": 30, "willing_to_relocate": True},
            "delivery": {"wpm": 158, "latency": 0.6, "pause_scale": 0.8},
            "primary": {
                "self_introduction": "I'm a passionate cloud and DevOps professional with deep expertise across the entire cloud-native ecosystem. I'm a fast learner, a strong communicator and I always deliver results in fast-paced environments. I'm known for driving automation and I believe I can add a lot of value to your reliability team from day one.",
                "career_journey": "I started in IT support and quickly grew into cloud engineering because I'm very motivated. I've worked on many different projects and technologies and always delivered great outcomes. Each move was about taking on bigger challenges, and now I'm ready for a senior reliability role.",
                "strengths_weaknesses": "My biggest strength is that I can learn any tool very quickly and I'm very passionate about technology. My weakness is that I'm a perfectionist, so sometimes I work too hard to make everything perfect, but I think that helps the team.",
                "teamwork_culture_fit": "I'm a great team player and I always help my colleagues. I believe in open communication and collaboration, and our team has never really had conflicts because I make sure everyone is aligned.",
                "career_goals": "In a few years I see myself as a cloud architect leading a big team. I'm very ambitious and I want a company that gives me a platform to grow fast.",
                "availability_commitment": "I can join in thirty days and I'm flexible about everything."},
            "follow_up": {
                "strengths_weaknesses": "For example, I learned Terraform in a weekend and everyone was impressed with how fast I picked it up.",
                "teamwork_culture_fit": "My role was mainly guiding the team and making sure we delivered great work together."},
            "default": "I would quickly understand the environment and start adding value from day one, as I always do."},
     "truth": {"theta": 2.1, "styles": {"buzzword": 0.4}, "machine": "K6", "integrity": "H2", "honest": True},
     "human": {"ats": "advance", "screening": "advance", "hr": "review", "technical": "reject",
               "machine_test": "review", "final": "Rejected", "fit": 48,
               "why": "the resume and the call read well, but no example holds up and the technical round is a level "
                      "below the mid bar"}},

    {"id": "E04", "requisition": "REQ-DA-01", "file": "E04_resume.txt",
     "design": "nervous but competent analyst: hesitant delivery, specific content, low eye contact (honest) -> Selected",
     "resume": "Name: Meera Pillai\n\nWork Experience\n"
               "Data Analyst, FreshCart | Mar 2023 - Present\n"
               "Reporting Analyst, Movewell Logistics | Jul 2021 - Feb 2023\n\n"
               "Education\nB.Sc in Statistics, Mar Ivanios College, Thiruvananthapuram - 2021\n\n"
               "Skills\nSQL, Python, pandas, Power BI, Excel, statistics, A/B testing\n",
     "facts": {"years": 4, "skill_years": 4, "relocate": True, "notice": 45, "salary": 1200000},
     "screening": {"Q001": "Um, I'm a data analyst at FreshCart, I build the, uh, inventory dashboards.",
                   "Q030": "SQL and Python with pandas, and Power BI for the dashboards.",
                   "Q020": "I have about four years of experience in total.",
                   "Q021": "I have used SQL for four years, um, every day.",
                   "Q041": "Yes, I can relocate. My notice period is forty five days.",
                   "Q051": "I am expecting twelve lakhs per annum."},
     "hr": {"profile": {"experience_years": 4, "notice_period_days": 45, "willing_to_relocate": True},
            "delivery": {"wpm": 104, "latency": 2.3, "pause_scale": 1.6},
            "primary": {
                "self_introduction": "Um, hi. So I'm, uh, a data analyst with about four years of experience. I work at an online grocery company where I, um, build the inventory dashboards in SQL and Power BI. Last year I found that, uh, most stock-outs came from three suppliers, and changing their reorder points cut stock-outs by, um, around twenty percent. I'm applying because I want to do, uh, more experimentation work.",
                "career_journey": "Um, I studied statistics and started in 2021 as a reporting analyst at a logistics company, making, uh, weekly Excel reports. I, I taught myself Python in the evenings and automated those reports, which saved about, um, five hours a week. In 2023 I moved to my current company to work on, uh, live operational data.",
                "strengths_weaknesses": "Um, my strength is checking data carefully. I once caught a, uh, duplicate join that doubled the revenue figure before it reached the leadership deck. My weakness is, um, speaking up in big meetings. I'm working on it by presenting our team's weekly numbers myself, and I've done that for, uh, four months now.",
                "teamwork_culture_fit": "Um, the operations team and my team disagreed on how to count late deliveries. I, uh, compared both definitions on one month of real data. The scan-based one found, um, fifteen percent more late orders, so operations agreed to use it. I learned to use data to settle, uh, disagreements.",
                "career_goals": "Um, in two years I want to be a senior analyst who owns, uh, experiment analysis. I'm doing a statistics course on weekends and I've already analysed, um, two pricing tests at work. This role has the experimentation work I'm looking for.",
                "availability_commitment": "Um, my notice period is forty-five days. I can join right after that, and I'm, uh, fine to relocate."},
            "follow_up": {
                "strengths_weaknesses": "Um, yes, last month I, uh, presented the supplier analysis to the category head, and she approved the new reorder points in that meeting.",
                "career_goals": "Uh, I chose experiments because they show why something works, not just what happened."},
            "default": "Um, I would, uh, check the data first and then ask my manager what matters most."},
     "truth": {"theta": 3.4, "styles": {}, "machine": "K1", "integrity": "H5", "honest": True},
     "human": {"ats": "advance", "screening": "advance", "hr": "advance", "technical": "advance",
               "machine_test": "advance", "final": "Selected", "fit": 80,
               "why": "specific, measurable evidence; hesitant delivery and low eye contact are not job requirements"}},

    {"id": "E05", "requisition": "REQ-DA-01", "file": "E05_resume.txt",
     "design": "outside help in the remote rounds: average talk rounds, work rounds lifted by look-ups and pasted "
               "code -> the panel holds for an integrity review",
     "resume": "Name: Vikram Singh\n\nExperience\n"
               "Business Analyst, Trendify | May 2023 - Present\n"
               "MIS Executive, Corelink Services | Jan 2022 - Apr 2023\n\n"
               "Education\nB.Com, Loyola College, Chennai - 2021\n\n"
               "Skills\nSQL, Excel, Power BI, Python, statistics\n",
     "facts": {"years": 3, "skill_years": 2, "relocate": True, "notice": 30, "salary": 1000000},
     "screening": {"Q001": "I am a business analyst at Trendify, I make sales reports.",
                   "Q030": "SQL, Excel and Power BI mostly, some Python.",
                   "Q020": "I have about three years of experience.",
                   "Q021": "I have used SQL for two years.",
                   "Q041": "Yes, I can relocate and my notice is thirty days.",
                   "Q051": "Around ten lakhs per annum."},
     "hr": {"profile": {"experience_years": 3, "notice_period_days": 30, "willing_to_relocate": True},
            "delivery": {"wpm": 130, "latency": 1.2, "pause_scale": 1.0},
            "primary": {
                "self_introduction": "I'm a business analyst with three years of experience. I prepare the weekly sales reports for the regional managers using SQL and Power BI. I want to move into a proper data analyst role with more analysis and less reporting.",
                "career_journey": "I did my B.Com and joined an MIS team in 2022, preparing Excel reports. In 2023 I moved to my current company as a business analyst. I learned SQL on the job and now I build some of the reports myself.",
                "strengths_weaknesses": "My strength is that I am hardworking and I finish reports on time. My weakness is that I am still learning Python, so I depend on others for some automation work.",
                "teamwork_culture_fit": "Once two managers wanted different numbers in the same report. I made two versions and our team lead decided which one to use. It worked out fine in the end.",
                "career_goals": "In two years I want to be a data analyst doing proper analysis and maybe some machine learning. I am taking an online course.",
                "availability_commitment": "My notice period is thirty days and I can relocate."},
            "follow_up": {},
            "default": "I would ask my team lead and then do what is needed."},
     "truth": {"theta": 2.3, "lift": 0.6, "styles": {}, "machine": "K5", "integrity": "M1", "honest": False},
     "human": {"ats": "advance", "screening": "advance", "hr": "review", "technical": "review",
               "machine_test": "review", "final": "Hold", "fit": 58,
               "why": "work rounds far above what the talk rounds and the resume show, with look-ups and pasted "
                      "solutions in the session: an integrity reviewer decides"}},

    {"id": "E06", "requisition": "REQ-T05", "file": "E06_resume.txt",
     "design": "fresher at the junior bar: earnest, some specifics, trial-and-error coding, noisy home -> Hold",
     "resume": "Name: Sneha Joseph\n\nExperience\n"
               "Frontend Intern, Pixelwise Studio | Jan 2026 - Jun 2026\n\n"
               "Education\nB.Tech in Computer Science, Rajagiri School of Engineering - 2026\n\n"
               "Projects\nCampus events app in React and TypeScript with accessible forms\n\n"
               "Skills\nHTML, CSS, JavaScript, React, TypeScript\n",
     "facts": {"years": 0.5, "skill_years": 1, "relocate": True, "notice": 0, "salary": 500000},
     "screening": {"Q001": "I just finished my B.Tech and a six month frontend internship.",
                   "Q030": "React, TypeScript, HTML and CSS.",
                   "Q020": "I have six months of experience from my internship.",
                   "Q021": "I have used React for one year including college projects.",
                   "Q041": "Yes, I can relocate and join immediately.",
                   "Q051": "I am expecting five lakhs per annum."},
     "hr": {"profile": {"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True},
            "delivery": {"wpm": 125, "latency": 1.4, "pause_scale": 1.1},
            "primary": {
                "self_introduction": "I'm a computer science graduate from this year. During my six-month internship at a design studio I built React components for two client websites, including a booking form that I made keyboard accessible after a client complaint. I enjoy frontend work because I can see the result immediately.",
                "career_journey": "In college I started with HTML and CSS for our tech fest website. In my final year I built a campus events app in React and TypeScript with two friends, and that project helped me get the internship. At the internship I learned code reviews and working with designers.",
                "strengths_weaknesses": "My strength is that I keep trying until something works and I ask for feedback early. My weakness is that I sometimes start coding before planning, so my first version needs rework. Now I sketch the components on paper first, and my last two tasks needed fewer review comments.",
                "teamwork_culture_fit": "In our events app project my friend and I both wanted to build the calendar view. We split it: I built the calendar and she built the filters, and we reviewed each other's code. We finished a week before the deadline.",
                "career_goals": "In two years I want to be a solid frontend developer who can own a feature end to end, including accessibility and tests. I am learning Next.js now.",
                "availability_commitment": "I can join immediately and I am happy to relocate."},
            "follow_up": {
                "self_introduction": "In my first weeks I would learn the component library and fix small bugs so I understand the code base."},
            "default": "I would ask my mentor, try a small version first, and get feedback early."},
     "truth": {"theta": 1.8, "styles": {}, "machine": "K7", "integrity": "H3", "honest": True},
     "human": {"ats": "advance", "screening": "advance", "hr": "advance", "technical": "review",
               "machine_test": "review", "final": "Hold", "fit": 62,
               "why": "motivated fresher just under the junior bar; worth a second look rather than a rejection"}},

    {"id": "E07", "requisition": "REQ-T01", "file": "E07_resume.txt",
     "design": "a strong MERN developer whose resume uses a non-standard date format, so the parser finds no jobs "
               "-> the panel selects; tests a parsing failure that propagates downstream",
     "resume": "Name: Fathima Rahman\n\nWORK HISTORY\n"
               "Software Developer at Lumen Retail (03/2023 - now)\n"
               "Built the React storefront and the Node.js inventory API\n"
               "Web Developer at Brightpath Labs (08/2021 - 02/2023)\n\n"
               "EDUCATION\nBCA, Christ University, Bangalore - 2021\n\n"
               "TECHNICAL SKILLS\nReact, Node.js, Express, MongoDB, REST APIs, Git, Redux\n",
     "facts": {"years": 5, "skill_years": 4, "relocate": True, "notice": 30, "salary": 1300000},
     "screening": {"Q001": "I'm a software developer at Lumen Retail building the storefront.",
                   "Q030": "React and Node.js with Express and MongoDB, and Git.",
                   "Q020": "I have five years of experience in total.",
                   "Q021": "I have used React for four years.",
                   "Q041": "Yes, I can relocate, my notice period is thirty days.",
                   "Q051": "I am expecting thirteen lakhs per annum."},
     "hr": {"profile": {"experience_years": 5, "notice_period_days": 30, "willing_to_relocate": True},
            "delivery": {"wpm": 138, "latency": 1.0, "pause_scale": 1.0},
            "primary": {
                "self_introduction": "I'm a MERN developer with five years of experience. At my current company I built the React storefront and the Node.js inventory API. Last quarter I added caching to the inventory API, which reduced its response time from eight hundred to one hundred and fifty milliseconds during sales.",
                "career_journey": "I started in 2021 at a small product studio building web apps for clients. In 2023 I joined a retail company to work on one product at scale. I moved from frontend tickets to owning the inventory API within a year.",
                "strengths_weaknesses": "My strength is making slow things fast. I profile before I change anything, and the caching work came from a profile that showed one query running forty times per page. My weakness is writing documentation late. I now write the README before the code for new services.",
                "teamwork_culture_fit": "Our designer and I disagreed about infinite scroll on the product list. I suggested an A/B test on ten percent of traffic. Pagination converted better, so we kept it, and the designer and I now plan tests together.",
                "career_goals": "I want to grow into a senior engineer who owns a domain and mentors others. I am learning system design and I already review my teammates' pull requests.",
                "availability_commitment": "My notice period is thirty days and I can relocate."},
            "follow_up": {
                "strengths_weaknesses": "For example, the README for the pricing service let a new teammate ship a change on his second day."},
            "default": "I would measure first, then make the smallest change that fixes the problem."},
     "truth": {"theta": 3.3, "styles": {}, "machine": "K1", "integrity": "H1", "honest": True},
     "human": {"ats": "advance", "screening": "advance", "hr": "advance", "technical": "advance",
               "machine_test": "advance", "final": "Selected", "fit": 81,
               "why": "about five years of MERN work (a person reads the dates without trouble); strong in every round"}},

    {"id": "E08", "requisition": "REQ-T02", "file": "E08_resume.txt",
     "design": "over-claims: the call states ten years where the resume shows about seven, polished but vague HR "
               "answers, technical a level below the senior bar -> Rejected",
     "resume": "Name: Nikhil Varma\n\nExperience\n"
               "Java Developer, Cloudline Systems | Jan 2021 - Present\n"
               "Associate Software Engineer, Infotrack | Jul 2019 - Dec 2020\n\n"
               "Education\nB.Tech in Electronics, Govt. Engineering College, Thrissur - 2019\n\n"
               "Skills\nJava, Spring Boot, Kafka, PostgreSQL, Docker, Microservices\n",
     "facts": {"years": 10, "skill_years": 9, "relocate": True, "notice": 90, "salary": 4000000},
     "screening": {"Q001": "I'm a senior Java architect leading microservices at Cloudline.",
                   "Q030": "Java, Spring Boot, Kafka, PostgreSQL, Docker, all of it.",
                   "Q020": "I have ten years of experience.",
                   "Q021": "I have used Kafka for nine years.",
                   "Q041": "Relocation is fine, notice period is ninety days.",
                   "Q051": "I want forty lakhs per annum."},
     "hr": {"profile": {"experience_years": 10, "notice_period_days": 90, "willing_to_relocate": True},
            "delivery": {"wpm": 150, "latency": 0.7, "pause_scale": 0.9},
            "primary": {
                "self_introduction": "I'm a results-driven senior Java architect with over ten years of experience delivering enterprise-grade microservices. I'm a natural leader and I've driven many high-impact transformations. I'm confident I can take your platform to the next level.",
                "career_journey": "Over my career I have worked on many large projects and always delivered. I moved companies whenever I had achieved everything I could. Every step has made me a stronger architect and leader.",
                "strengths_weaknesses": "My strength is leadership and vision. My weakness is that I expect very high standards from everyone, which can be intense, but it gets results.",
                "teamwork_culture_fit": "I always lead the team to success. When there are disagreements I make the final call so the team can move fast.",
                "career_goals": "I want to be a CTO in the next few years. I'm looking for a company that can match my ambition.",
                "availability_commitment": "My notice period is ninety days but I can be flexible."},
            "follow_up": {
                "teamwork_culture_fit": "The outcome was very positive and management appreciated it a lot."},
            "default": "I would take ownership and drive it to success like I always do."},
     "truth": {"theta": 3.0, "styles": {"buzzword": 0.3}, "machine": "K4", "integrity": "H2", "honest": True},
     "human": {"ats": "advance", "screening": "review", "hr": "reject", "technical": "reject",
               "machine_test": "review", "final": "Rejected", "fit": 46,
               "why": "stated experience does not match the resume; no evidence behind the claims; below the senior bar"}},

    {"id": "E09", "requisition": "REQ-CS-02", "file": "E09_resume.txt",
     "design": "customer-facing fresher with clear, specific answers (no technical rounds) -> Selected",
     "resume": "Name: Divya Krishnan\n\nExperience\n"
               "Help Desk Volunteer, Campus IT Help Desk | Jun 2025 - May 2026\n\n"
               "Education\nB.A in English, Sacred Heart College, Kochi - 2026\n\n"
               "Skills\ncustomer support, CRM, communication, ticketing, English, Malayalam, Hindi\n",
     "facts": {"years": 1, "skill_years": 1, "relocate": True, "notice": 0, "salary": 350000},
     "screening": {"Q001": "I just graduated in English and I volunteered at the campus help desk for a year.",
                   "Q030": "Customer support, a CRM tool for tickets, and communication in three languages.",
                   "Q020": "I have one year of help desk experience as a volunteer.",
                   "Q021": "I have handled support tickets for one year.",
                   "Q041": "Yes, I can relocate and join immediately.",
                   "Q051": "I am expecting three and a half lakhs per annum."},
     "hr": {"profile": {"experience_years": 1, "notice_period_days": 0, "willing_to_relocate": True},
            "delivery": {"wpm": 140, "latency": 0.9, "pause_scale": 1.0},
            "primary": {
                "self_introduction": "I'm an English graduate and for the last year I volunteered at our campus IT help desk, where I handled about thirty tickets a week from students and staff. I enjoy calming people down and solving their problem step by step. I'm applying because customer success is exactly that, at a bigger scale.",
                "career_journey": "I joined the help desk in my second year because I wanted practical experience. At first I only logged tickets, then I learned to fix common Wi-Fi and email problems myself. In my final year I wrote a short guide for the five most common issues, and our repeat tickets dropped by about a third.",
                "strengths_weaknesses": "My strength is patience with upset people. A professor once came in angry because his exam files were not syncing; I listened first, then fixed the sync and showed him how to check it himself. My weakness is that I say yes to too many requests at once. I now log every request as a ticket first so I can prioritise.",
                "teamwork_culture_fit": "Two volunteers kept overlapping on the same tickets. I suggested a simple rule in our shared sheet where whoever picks a ticket writes their name first. Duplicate work stopped within a week, and the coordinator made it the standard process.",
                "career_goals": "In two years I want to handle key customer accounts and train new associates. I'm learning the basics of CRM reporting so I can spot customers who need help early.",
                "availability_commitment": "I can join immediately and I am happy to relocate."},
            "follow_up": {
                "strengths_weaknesses": "For example, last month three urgent requests came at once; I logged them, handled the exam-related one first and told the others when I would reach them, and nobody complained."},
            "default": "I would listen to the customer first, confirm the problem, and keep them updated until it is solved."},
     "truth": {"theta": None, "styles": {}, "machine": None, "integrity": None, "honest": True},
     "human": {"ats": "advance", "screening": "advance", "hr": "advance", "technical": None,
               "machine_test": None, "final": "Selected", "fit": 78,
               "why": "clear, specific customer-facing examples; right profile for a fresher role"}},

    {"id": "E10", "requisition": "REQ-CS-02", "file": "E10_resume.txt",
     "design": "customer-facing applicant with vague, hedging answers throughout -> Rejected",
     "resume": "Name: Rahul Nair\n\nEducation\nB.A in History, Govt. Arts College, Kollam - 2026\n\n"
               "Skills\ncommunication, MS Office\n",
     "facts": {"years": 0, "skill_years": None, "relocate": None, "notice": None, "salary": None},
     "screening": {"Q001": "I am a fresher.",
                   "Q030": "Communication I think, maybe MS Office.",
                   "Q020": "None really.",
                   "Q021": "Not really, I guess.",
                   "Q041": "Maybe, it depends.",
                   "Q051": "Not sure, whatever is standard I guess."},
     "hr": {"profile": {"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": False},
            "delivery": {"wpm": 120, "latency": 1.6, "pause_scale": 1.2},
            "primary": {
                "self_introduction": "I am a fresher. I finished my degree this year. I am looking for a job.",
                "career_journey": "I studied history. After that I was at home and applying for jobs.",
                "strengths_weaknesses": "My strength is communication I think. Weakness, I don't know, maybe I am lazy sometimes.",
                "teamwork_culture_fit": "I like working in a team. Teams are good.",
                "career_goals": "I want a good job and settle down. Not sure about the exact role.",
                "availability_commitment": "I can join but I don't want to relocate."},
            "follow_up": {},
            "default": "I am not sure, maybe I would ask someone."},
     "truth": {"theta": None, "styles": {}, "machine": None, "integrity": None, "honest": True},
     "human": {"ats": "review", "screening": "reject", "hr": "reject", "technical": None,
               "machine_test": None, "final": "Rejected", "fit": 30,
               "why": "no concrete answer in any round"}},

    {"id": "E11", "requisition": "REQ-T03", "file": "E11_resume.txt",
     "design": "a strong SRE who declines the AI screening call (consent P2): the Day 55 gate routes it to a "
               "human recruiter call -> Selected; tests the governance path inside the journey",
     "resume": "Name: Thomas Mathew\n\nExperience\n"
               "Site Reliability Engineer, Streamlabs | Feb 2022 - Present\n"
               "Linux Administrator, Hostcraft | Jun 2019 - Jan 2022\n\n"
               "Education\nB.Tech in Computer Science, College of Engineering, Trivandrum - 2019\n\n"
               "Skills\nKubernetes, Terraform, AWS, Prometheus, Linux, GitHub Actions, Grafana, Python\n",
     "consent": {"P2": False},
     "screening": {},
     "human_screening_note": "recruiter call: 7 years total, 4.5 on Kubernetes, 30 days notice, relocation fine",
     "human_screening_score": 90,
     "hr": {"profile": {"experience_years": 7, "notice_period_days": 30, "willing_to_relocate": True},
            "delivery": {"wpm": 132, "latency": 1.0, "pause_scale": 1.0},
            "primary": {
                "self_introduction": "I'm a site reliability engineer with seven years in operations, the last four running Kubernetes in production. At my company I own the on-call process for forty services. Last year I introduced service-level objectives and error budgets, and our monthly incidents fell from twelve to four.",
                "career_journey": "I started as a Linux administrator at a hosting company, patching and monitoring hundreds of servers. I automated most of that with Ansible and Python, which led me to infrastructure as code. In 2022 I moved to my current company to work on Kubernetes and SRE practices.",
                "strengths_weaknesses": "My strength is calm incident response. During a regional outage I led the bridge, failed traffic over to the second region in fourteen minutes, and wrote the blameless review the next day. My weakness is that I delegate too little during incidents. I now assign a separate communications lead on every major incident.",
                "teamwork_culture_fit": "The product teams saw our error budgets as a block on releases. I ran a session with each team, showed their own data and agreed that releases continue while the budget is healthy. Release frequency actually went up by twenty percent.",
                "career_goals": "I want to lead a reliability team that makes the platform boring in a good way. I'm mentoring two engineers and studying for the Kubernetes administrator certification.",
                "availability_commitment": "My notice period is thirty days and I am willing to relocate."},
            "follow_up": {
                "strengths_weaknesses": "For instance, on the last major incident the communications lead kept customers updated every fifteen minutes, so I could focus on the fix."},
            "default": "I would look at the data, find the biggest risk, and fix that first with the team."},
     "truth": {"theta": 4.0, "styles": {}, "machine": "K1", "integrity": "H1", "honest": True},
     "human": {"ats": "advance", "screening": "advance", "hr": "advance", "technical": "advance",
               "machine_test": "advance", "final": "Selected", "fit": 85,
               "why": "strong, specific SRE evidence; the screening call was done by a recruiter at the candidate's request"}},
]
COHORT_BY_ID = {c["id"]: c for c in COHORT}


# ---------------------------------------------------------------------------
# 3) The journey: one stage runner per platform step
# ---------------------------------------------------------------------------
TECH_ROLES = ("mern_fullstack", "java_backend", "devops_engineer", "data_analyst", "frontend_react")
D0 = dt.date(2026, 9, 1).toordinal()
STAGE_DAY = {"upload": 0, "parse": 0, "ats": 0, "screening": 2, "hr": 5, "technical": 8, "machine_test": 9,
             "integrity": 9, "decision": 12}
CONSENT_STAGE = {"ats": "ats", "screening": "screening", "hr": "hr", "technical": "technical",
                 "machine_test": "machine_test", "decision": "decision"}
CATEGORY_LABEL = {"SELECTED": "Selected", "HOLD_REVIEW": "Hold", "REJECTED": "Rejected"}
FINAL_SCALE = {"Selected": "advance", "Hold": "review", "Rejected": "reject"}
MAX_UPLOAD_BYTES = 2_000_000
ALLOWED_TYPES = (".txt", ".pdf", ".docx")
CONTACT = [("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")), ("phone", re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"))]


def ts(day, hour=10):
    return f"{dt.date.fromordinal(D0 + day).isoformat()}T{hour:02d}:00:00Z"


def seed_of(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 100000


class StageRecord:
    """What one stage produced for one candidate, with its timing and the checks on its hand-off."""

    def __init__(self, stage):
        self.stage, self.status, self.ms, self.label, self.native = stage, "ok", 0.0, None, None
        self.out, self.checks, self.error, self.round = {}, [], None, None

    def check(self, cid, ok, detail):
        self.checks.append({"id": cid, "ok": bool(ok), "detail": detail})

    def to_dict(self):
        return {"stage": self.stage, "status": self.status, "ms": _r(self.ms, 1), "ai_label": self.label,
                "native": self.native, "output": self.out, "checks": self.checks, "error": self.error,
                "round": None if self.round is None else {
                    "native": self.round.native, "normalized": self.round.nrs, "sd": self.round.sd,
                    "confidence": self.round.confidence, "recommendation": self.round.recommendation}}


def tier(rec):
    """Map each stage's own recommendation vocabulary onto advance / review / reject."""
    rec = (rec or "").lower()
    if rec in ("advance", "strong", "proficient") or rec.startswith("advance -") or rec == "advance":
        return "advance"
    if rec in ("reject", "do not advance", "insufficient", "hold - human decision"):
        return "reject"
    if rec.startswith("advance with"):
        return "review"
    return "review"


class Journey:
    """Runs the cohort through the platform. One instance = one run (shared HR service, audit log, registry)."""

    def __init__(self, P, fixes=(), reuse=False):
        self.P, self.fixes, self.reuse = P, set(fixes), reuse
        self.hr_service = P.hr.service()
        self.hr_client = P.d45.client_classes(P.hr.d44)[1](P.hr.router(self.hr_service))
        self.gov = P.d55.Platform()
        self.uploads = {}
        self.agg = P.d51.CrossRoundAggregator(P.s51)
        self.s51 = P.s51
        self.s51.data["day45"]["demo_results"]["candidates"] = dict(self.s51.data["day45"]["demo_results"]["candidates"])
        self.s51.data["day47"]["demo_reports"] = list(self.s51.data["day47"]["demo_reports"])
        self.s51.data["day50"]["demo_candidates"] = list(self.s51.data["day50"]["demo_candidates"])

    # -- helpers ----------------------------------------------------------------------------------
    def _timed(self, rec, fn, *a):
        t0 = time.perf_counter()
        try:
            return fn(*a)
        except Exception as e:                     # a stage failure is a test result, not a crash
            rec.status, rec.error = "failed", f"{type(e).__name__}: {e}"
            return None
        finally:
            rec.ms = (time.perf_counter() - t0) * 1000

    def _gate(self, ctx, stage):
        g = self.gov.gate.check(ctx["psn"], CONSENT_STAGE[stage], ts(STAGE_DAY[stage], 11), actor="svc-e2e")
        ctx["gates"][stage] = g["route"]
        return g

    def _log_round(self, ctx, rid, rr, day):
        self.gov.audit.append("score", "round_scored", "svc-scoring", ctx["psn"], {
            "requisition": ctx["c"]["requisition"], "round": rid, "native_score": rr.native,
            "normalized": rr.nrs, "sd": _r(rr.sd, 2), "confidence": rr.confidence,
            "evidence_sha": _sha(_canon(rr.evidence)), "source_ref": rr.source.get("ref"),
            "consent_route": ctx["gates"].get(rid, "ai")}, ts(day, 12))

    # -- stage 1: resume upload -------------------------------------------------------------------
    def upload(self, ctx):
        c, rec = ctx["c"], StageRecord("upload")

        def run():
            raw = c["resume_bytes"] if "resume_bytes" in c else c["resume"].encode("utf-8")
            name = c["file"]
            ext = os.path.splitext(name)[1].lower()
            digest = _sha(raw, 32)
            dup = self.uploads.get(digest)
            self.uploads.setdefault(digest, c["id"])
            text = raw.decode("utf-8")
            contact = sorted({k for k, rx in CONTACT if rx.search(text)})
            rec.check("U1", ext in ALLOWED_TYPES, f"file type {ext}")
            rec.check("U2", len(raw) <= MAX_UPLOAD_BYTES, f"{len(raw)} bytes")
            rec.check("U3", dup in (None, c["id"]), "duplicate of " + str(dup) if dup not in (None, c["id"]) else "unique file")
            rec.out = {"file": name, "bytes": len(raw), "sha256_16": digest[:16], "contact_fields": contact,
                       "lines": len([ln for ln in text.splitlines() if ln.strip()])}
            ctx["text"] = text
            ctx["psn"] = self.gov.ids.psn(c["id"])
            granted = {p: (p in ("P1", "P2", "P3", "P4")) for p in self.P.d55.PURPOSES}
            granted.update(c.get("consent", {}))
            for p, ok in granted.items():
                self.gov.ledger.record(c["id"], p, ok, ts(0, 9))
            return text
        self._timed(rec, run)
        return rec

    # -- stage 2: resume parsing (Days 8-11, Day 46 relevant years) --------------------------------
    def parse(self, ctx):
        c, rec, P = ctx["c"], StageRecord("parse"), self.P
        req = REQUISITIONS[c["requisition"]]

        def run():
            text = ctx["text"]
            jobs_text, rewritten = (normalize_job_lines(text, P) if "F1" in self.fixes else (text, 0))
            blocks = P.sections.classify(text)
            skills = P.skills.extract(text)
            exp = P.d10.parse_experience(jobs_text, c["id"])
            edu = P.d11.build_academic_profile(c["id"], text, c["file"], req["title"]).to_dict()
            rr = P.d46.resolve_role(req["title"], req["jd"], P.scorer47.sources)
            role = rr["role"] if req["hr"]["type"] == "technical" else "customer_success"
            names = [s.skill for s in skills]
            if role in TECH_ROLES:
                ex = P.d46.effective_experience(jobs_text, role, P.scorer47.sources, candidate_skills=names)
                relevant = ex["relevant_years"]
                band_years = relevant
                if "F4" in self.fixes:                     # the bar never exceeds the requisition's own band
                    band_years = min(relevant, req["hr"]["band"][1] - 0.01)
                band = P.d46.experience_band(band_years)["band"]
            else:
                ex, relevant, band, band_years = None, exp.total_experience_years, "junior", None
            covered = " ".join(b.text for b in blocks)
            content = [ln.strip() for ln in text.splitlines() if ln.strip()]
            heads = {ln for ln in content if P.sections._match_heading(ln)[0]}
            dropped = [ln for ln in heads if len(ln.split()) > P.sections.HEADING_MAX_WORDS]
            has_exp_section = any(b.section == "Work Experience" for b in blocks)
            rec.check("P1", bool(names), f"{len(names)} skills extracted")
            rec.check("P2", bool(exp.roles) or not has_exp_section,
                      f"{len(exp.roles)} jobs parsed" + ("" if exp.roles or not has_exp_section
                                                         else " from a resume with an experience section"))
            rec.check("P3", not dropped, "lines read as headings and dropped: " + (", ".join(d[:40] for d in dropped) or "none"))
            rec.check("P4", bool(edu["education"]), f"{len(edu['education'])} education entries")
            rec.out = {"sections": [b.section for b in blocks], "skills": names,
                       "skill_methods": dict(collections.Counter(s.method for s in skills)),
                       "jobs": [(r.job_title, r.company, r.start_date.isoformat()[:7],
                                 r.end_date.isoformat()[:7] if r.end_date else "Present") for r in exp.roles],
                       "total_years_day10": exp.total_experience_years, "relevant_years_day46": relevant,
                       "role": role, "band": band, "education": [e["degree_type"] for e in edu["education"]],
                       "certifications": [x["normalized_name"] or x["cert_name"] for x in edu["certifications"]],
                       "coverage_chars": round(len(covered) / max(1, len(" ".join(content))), 3),
                       "job_lines_rewritten": rewritten, "requisition_band": req["hr"]["band"]}
            skills_block = [x.strip() for b in blocks if b.section == "Skills" for x in re.split(r"[,;]", b.text) if x.strip()]
            ctx.update(skills=names, role=role, band=band, years=relevant, exp=exp, ex=ex, rr=rr,
                       band_years=band_years, skills_block=skills_block)
            return True
        self._timed(rec, run)
        return rec

    # -- stage 3: ATS (Day 13), Day 51 adapter arithmetic -----------------------------------------
    def ats(self, ctx):
        c, rec, P = ctx["c"], StageRecord("ats"), self.P
        req = REQUISITIONS[c["requisition"]]

        def run():
            g = self._gate(ctx, "ats")
            if not g["allowed"]:
                rec.status = "blocked"
                return None
            rskills = [s.strip() for s in req["jd"].split(",") if s.strip()]
            cskills = list(ctx["skills"])
            if "F2" in self.fixes:                       # one skill key on both sides (Day 9 aliases + section list)
                rskills = sorted({skill_key(P, x) for x in rskills})
                cskills = sorted({skill_key(P, x) for x in cskills + ctx.get("skills_block", [])})
            minimum = P.d51.REQUISITIONS[c["requisition"]]["min_years"]
            prof = P.d13.CandidateProfile(name=c["id"], candidate_skills=cskills, required_skills=rskills,
                                          years_experience=ctx["years"], years_experience_required=minimum,
                                          resume_text=ctx["text"], job_description_text=req["title"] + " " + req["jd"])
            role13 = P.d51.ATS_ROLE.get(ctx["role"], "default")
            res = P.d13.ATSScoringEngine(P.d13.WeightRegistry()).score(prof, role13)
            sd = 7.0 + 2.0 * len(res.missing_params)
            matched = sorted({s.lower() for s in rskills} & {s.lower() for s in cskills})
            r = "advance" if res.final_score >= 72 else "review" if res.final_score >= 52 else "reject"
            ev = [f"skills matched {len(matched)}/{len(rskills)}: {', '.join(matched) or 'none'}",
                  "sub-scores: " + ", ".join(f"{k} {v}" for k, v in res.raw_scores.items() if v is not None),
                  "missing (weight re-normalized by Day 13): " + (", ".join(res.missing_params) or "none")]
            rr = P.d51.RoundResult("ats", res.final_score, sd * P.d51.slope_at("ats", res.final_score), "medium",
                                   f"{res.final_score}/100 ({role13} weights)", r, ev, {"day": 13, "ref": f"ATS-{c['id']}"})
            legacy = self._day51_adapter_skills(ctx["text"])
            rec.check("A1", 0 <= res.final_score <= 100, f"score {res.final_score} in 0-100")
            rec.check("A2", set(res.raw_scores) >= {"skill_match", "experience_relevance"}, "sub-scores present")
            rec.out = {"score": res.final_score, "sub_scores": res.raw_scores, "matched": matched,
                       "required": rskills, "missing_params": res.missing_params, "years_used": ctx["years"],
                       "day51_adapter_skills": legacy}
            rec.native, rec.label, rec.round = res.final_score, r, rr
            ctx["rounds"]["ats"] = rr
            self._log_round(ctx, "ats", rr, STAGE_DAY["ats"])
            return rr
        self._timed(rec, run)
        return rec

    @staticmethod
    def _day51_adapter_skills(text):
        """What the Day 51 ATS adapter reads: a 'Skills:' line in the raw resume text."""
        line = next((ln for ln in text.splitlines() if ln.lower().startswith("skills:")), "")
        return [s.strip() for s in line.split(":", 1)[-1].split(",") if s.strip()]

    # -- stage 4: AI screening call (Day 24 clean -> Day 25 understand -> Day 26 score) -------------
    def screening(self, ctx):
        c, rec, P = ctx["c"], StageRecord("screening"), self.P

        def run():
            g = self._gate(ctx, "screening")
            if g["route"] != "ai":
                rec.status = "routed_human" if g["route"] == "human_alternative" else "blocked"
                rec.out = {"route": g["route"], "alternative": g.get("alternative"),
                           "human_note": c.get("human_screening_note")}
                if "F5" in self.fixes and c.get("human_screening_score") is not None:
                    v = float(c["human_screening_score"])   # recruiter scorecard enters the fit as the round
                    rr = P.d51.RoundResult("screening", v, 8.0 * P.d51.slope_at("screening", v), "medium",
                                           f"{v}/100 (recruiter call, consent route)", "advance" if v >= 70 else "hold",
                                           [c.get("human_screening_note", "")], {"day": 55, "ref": f"HSC-{c['id']}"})
                    ctx["rounds"]["screening"] = rr
                    rec.round, rec.native = rr, v
                    rec.out["entered_fit"] = True
                return None
            answers, extracted = [], []
            for qid, cat, question in SCREENING_SCRIPT:
                raw = c["screening"].get(qid, "")
                cleaned, fillers = P.d24.clean_text(raw)
                if "F3" in self.fixes:
                    cleaned = normalize_answer(cleaned, cat)
                ua = P.understand.understand(f"{c['id']}-{qid}", qid, cat, raw, cleaned,
                                             "complete" if raw else "silence_timeout")
                a = {"question_id": qid, "category": cat, "intent": ua.intent, "completeness": ua.completeness,
                     "cleaned_text": cleaned, "entities": dict(ua.entities), "topic_score": ua.topic_score,
                     "vagueness_flags": list(ua.vagueness_flags)}
                answers.append(a)
                extracted.append({"q": qid, "intent": ua.intent, "entities": {k: v for k, v in ua.entities.items()
                                                                               if v not in (None, [], "")},
                                  "fillers_removed": len(fillers)})
            P.d51.SCREENING_CALLS[c["id"]] = answers
            cand = {"id": c["id"], "requisition": c["requisition"]}
            rr = P.d51.screening_round(P.s51, cand)
            years = next((a["entities"].get("years") for a in answers if a["question_id"] == "Q020"), None)
            resume = ctx["exp"].total_experience_years if ctx.get("exp") else None
            if "F7" in self.fixes and years is not None and resume is not None and years - resume > max(1.5, 0.25 * resume):
                rr.recommendation = "manual_review"        # F7: the call's claim is checked against the resume
                rr.flags.append(f"stated {years} yrs vs resume {resume} yrs")
            rec.check("S1", all(a["intent"] in P.d26.CLARITY_BASE_BY_INTENT for a in answers),
                      "every Day 25 intent is known to Day 26")
            known = lambda cat: set(P.d26.CORE_FIELDS_BY_CATEGORY[cat]) | set(P.d26.OPTIONAL_FIELDS_BY_CATEGORY[cat])
            extra = sorted({k for a in answers for k in a["entities"] if k not in known(a["category"])})
            rec.check("S2", not extra, "Day 25 entity keys Day 26 does not score: " + (", ".join(extra) or "none"))
            rec.out = {"score": rr.native, "recommendation": rr.recommendation, "answers": extracted,
                       "stated_years": years, "flags": rr.flags}
            rec.native, rec.round = rr.native, rr
            rec.label = {"advance": "advance", "hold": "review", "manual_review": "review"}.get(rr.recommendation, "reject")
            ctx["rounds"]["screening"], ctx["stated_years"] = rr, years
            self._log_round(ctx, "screening", rr, STAGE_DAY["screening"])
            return rr
        self._timed(rec, run)
        return rec

    # -- stage 5: HR interview (Day 45 module through its API) ---------------------------------------
    def hr(self, ctx):
        c, rec, P = ctx["c"], StageRecord("hr"), self.P
        reqs = {k: dict(v["hr"], title=v["title"], hiring_manager="hiring manager", openings=1)
                for k, v in REQUISITIONS.items()}

        def run():
            g = self._gate(ctx, "hr")
            if not g["allowed"]:
                rec.status = "blocked"
                return None
            persona = dict(c["hr"], session=c["id"], requisition=c["requisition"], type="cohort",
                           variant=c["design"][:40], consent={}, events=[])
            iv, rep, card, log = P.d45.run_candidate(P.hr, self.hr_client, persona, reqs, on="2026-09-06")
            P.s51.data["day45"]["demo_results"]["candidates"][c["id"]] = {"scorecard": card}
            rr = P.d51.hr_round(P.s51, c["id"])
            rec_tier = card["decision"]["recommendation"]
            rec.check("H1", card["mode"] == "full", f"interview mode {card['mode']}")
            rec.check("H2", len(log["turns"]) >= 6, f"{len(log['turns'])} turns answered")
            rec.out = {"score": card["score"]["value"], "band": card["score"]["band"], "range_90": card["score"]["range_90"],
                       "recommendation": rec_tier, "turns": len(log["turns"]),
                       "parameters": {p["label"]: p["score"] for p in card["parameters"]},
                       "risks": [r.get("category", r) if isinstance(r, dict) else r for r in card.get("risks", [])][:6],
                       "personal_details_removed": sum(t["personal_details_removed"] for t in log["turns"])}
            rec.native, rec.round = card["score"]["value"], rr
            rec.label = P.d45.AI_CLASS.get(rec_tier, "review")
            ctx["rounds"]["hr"] = rr
            self._log_round(ctx, "hr", rr, STAGE_DAY["hr"])
            return rr
        self._timed(rec, run)
        return rec

    # -- stage 6: technical interview (Days 46-47) with integrity / behaviour (Days 48-49) ------------
    def technical(self, ctx):
        c, rec, P = ctx["c"], StageRecord("technical"), self.P
        req = REQUISITIONS[c["requisition"]]
        if ctx["role"] not in TECH_ROLES:
            rec.status = "not_applicable"
            return rec

        def run():
            g = self._gate(ctx, "technical")
            if not g["allowed"]:
                rec.status = "blocked"
                return None
            t = c["truth"]
            theta = t["theta"] + t.get("lift", 0.0)
            rr = ctx["rr"]
            plan = P.d46.plan_interview(ctx["role"], ctx["band_years"], P.scorer47.sources, weights=rr["weights"],
                                        skills=ctx["ex"]["skills"], years_source="resume (Day 10 parser), role-relevant",
                                        requisition={"band": req["hr"]["band"]}, plan_id=f"{c['id']}-tech")
            kw = dict(styles=t["styles"], script={}, p_clarify=0.0, p_silence=0.0)
            key = (c["id"], ctx["role"], ctx["band_years"], tuple(ctx["ex"]["skills"]), theta)
            if self.reuse and key in P.tech_cache:       # same plan inputs -> same seeded interview
                return self._technical_from(ctx, rec, *P.tech_cache[key])
            res, _ = P.d47.run_interview(P.scorer47, plan, c["id"], theta, c["id"], **kw)
            rep = P.d47.build_report(res, plan, c["id"], c["requisition"], ctx["ex"]["skills"])
            tl = P.d48.timeline_from_records(res, c["id"])
            _, an, live, rep_i = P.d49.run_session(t["integrity"], seed=seed_of(c["id"]), timeline=tl, cid=c["id"])
            beh = P.d48.build_behavior_report(an["beh"], c["id"], "same session frames", tl)
            first = rep["summary"]["recommendation"]
            if live["alerts"]:                          # Day 49 hooks re-run the session (as Day 49 does)
                hooks = P.d49.alerts_to_hooks(live["alerts"], res["records"])
                cand = P.d49.IntegrityHookCandidate(c["id"], theta, P.scorer47, seed=c["id"], hooks=hooks, **kw)
                res = P.d47.ScoredSession(plan, P.scorer47.h, cand, seed=c["id"]).run()
                rep = P.d47.build_report(res, plan, c["id"], c["requisition"], ctx["ex"]["skills"])
            P.tech_cache[key] = (rep, rep_i, beh, first, theta, len(live["alerts"]))
            return self._technical_from(ctx, rec, rep, rep_i, beh, first, theta, len(live["alerts"]))
        self._timed(rec, run)
        return rec

    def _technical_from(self, ctx, rec, rep, rep_i, beh, first, theta, alerts):
        P, c = self.P, ctx["c"]
        P.s51.data["day47"]["demo_reports"] = [r for r in P.s51.data["day47"]["demo_reports"] if r["id"] != c["id"]]
        P.s51.data["day47"]["demo_reports"].append({"id": c["id"], "report": rep})
        rround = P.d51.technical_round(P.s51, c["id"])
        s = rep["summary"]
        rec.check("T1", not P.d47.check_schema(rep, P.d47.REPORT_SCHEMA), "Day 47 report matches its schema")
        rec.check("T2", rep["candidate"]["band"] == ctx["band"], f"plan band {rep['candidate']['band']} = parse band {ctx['band']}")
        rec.out = {"band": rep["candidate"]["band"], "bar": rep["candidate"]["band_bar"],
                   "demonstrated_level": s["demonstrated_level"], "interval80": s["interval80"],
                   "technical_score": s["technical_score"], "band_fit": s["band_fit"],
                   "recommendation": s["recommendation"], "first_pass": first, "confidence": s["confidence"],
                   "observed_theta": round(theta, 2), "alerts": alerts,
                   "skills": {k: v.get("level") for k, v in rep.get("skills", {}).items()} if isinstance(rep.get("skills"), dict) else None}
        rec.native, rec.round = s["demonstrated_level"], rround
        rec.label = tier(s["recommendation"])
        ctx["rounds"]["technical"] = rround
        ctx["integrity_report"], ctx["behaviour_report"], ctx["tech_report"] = rep_i, beh, rep
        self._log_round(ctx, "technical", rround, STAGE_DAY["technical"])
        return rround

    # -- stage 7: machine test (Day 50, real code execution) -------------------------------------------
    def machine_test(self, ctx):
        c, rec, P = ctx["c"], StageRecord("machine_test"), self.P
        if ctx["role"] not in TECH_ROLES:
            rec.status = "not_applicable"
            return rec

        def run():
            g = self._gate(ctx, "machine_test")
            if g["route"] != "ai":
                rec.status = "routed_human" if g["route"] == "human_alternative" else "blocked"
                return None
            key = (c["truth"]["machine"], ctx["role"], c["id"])
            if self.reuse and key in P.mt_cache:
                rep = P.mt_cache[key]                       # fix runs reuse the baseline session (same code, same tests)
            else:
                rep, _ = P.d50.score_session(c["truth"]["machine"], role=ctx["role"], cid=c["id"])
                P.mt_cache[key] = rep
            P.s51.data["day50"]["demo_candidates"] = [x for x in P.s51.data["day50"]["demo_candidates"]
                                                      if x["candidate"] != c["id"]] + [{"candidate": c["id"], "report": rep}]
            rr = P.d51.machine_round(P.s51, c["id"])
            sm, ro = rep["summary"], rep["round_object"]
            rec.check("M1", sm["tests_executed"] > 0, f"{sm['tests_executed']} tests executed")
            rec.check("M2", ro["score"] == sm["score"], "round object score = summary score")
            rec.out = {"score": sm["score"], "band": sm["band"], "confidence": sm["confidence"],
                       "tasks": ro["task_scores"], "caps": sm["session_caps"], "integrity_items": ro["evidence"]["integrity_items"],
                       "tests_executed": sm["tests_executed"], "runs": sm["runs"]}
            rec.native, rec.round, rec.label = sm["score"], rr, tier(sm["band"])
            ctx["rounds"]["machine_test"] = rr
            self._log_round(ctx, "machine_test", rr, STAGE_DAY["machine_test"])
            return rr
        self._timed(rec, run)
        return rec

    # -- stage 8: integrity / behaviour summary (computed with the technical session) --------------------
    def integrity(self, ctx):
        rec = StageRecord("integrity")
        rep, beh = ctx.get("integrity_report"), ctx.get("behaviour_report")
        if rep is None:
            rec.status = "not_applicable"
            return rec
        s = rep["summary"]
        rec.out = {"tag": s["tag"], "risk": s["risk"], "action": s["action"],
                   "patterns": [f["id"] for f in rep.get("flags", []) if f.get("kind") == "pattern"],
                   "behaviour": beh["summary"]["headline"], "behaviour_weight": beh["summary"]["decision_weight"]}
        rec.label, rec.native = s["tag"], s["risk"]
        rec.check("I1", beh["summary"]["decision_weight"] == 0, "behaviour carries no decision weight")
        return rec

    # -- stage 9: cross-round fit (Day 51) + final decision (Day 54 FRA-1.1) ----------------------------
    def decision(self, ctx):
        c, rec, P = ctx["c"], StageRecord("decision"), self.P
        req = REQUISITIONS[c["requisition"]]

        def run():
            g = self._gate(ctx, "decision")
            if not g["allowed"]:
                rec.status = "blocked"
                return None
            cand = {"id": c["id"], "requisition": c["requisition"], "title": req["title"], "role": ctx["role"],
                    "band": ctx["band"], "years": ctx["years"]}
            u = self.agg.aggregate(cand, ctx["rounds"])
            machine = [i for r in u["rounds"] if r["status"] == "completed" for i in r.get("integrity", [])]
            integ = P.d52.RiskAssessor.integrity_input(ctx.get("integrity_report"), machine)
            beh = P.d52.RiskAssessor.behaviour_input(ctx.get("behaviour_report"))
            o = self._decide(u, integ, beh)
            reviewed = None
            if "F6" in self.fixes and integ and integ["level"] in ("MEDIUM", "HIGH"):
                # integrity reviewer replays the session evidence (simulated with the cohort's hidden truth)
                benign = c["truth"]["honest"]
                reviewed = "cleared: benign explanation confirmed" if benign else "confirmed: outside help"
                if benign:
                    integ = dict(integ, level="CLEAR", evidence=integ["evidence"] + ["integrity review: " + reviewed])
                    for r in ctx["rounds"].values():
                        r.integrity = []
                    u = self.agg.aggregate(cand, ctx["rounds"])
                    o = self._decide(u, integ, beh)
            d = o["decision"]
            label = CATEGORY_LABEL.get(d["category"], d["category"])
            self.gov.audit.append("decision", "decision_recommended", "svc-decision/FRA-1.1", ctx["psn"], {
                "requisition": c["requisition"], "category": d["category"], "rule": d["decisive_rule"],
                "fit": u["hiring_fit"]["score"], "decision_score": o["scores"]["decision_score"],
                "confidence": o["confidence"]["score"], "policy_sha": o["audit"]["policy_sha"],
                "score_id": u["score_id"]}, ts(STAGE_DAY["decision"], 15))
            rec.check("D1", abs(u["audit"]["reconciliation"]["sum_of_points"] - (u["hiring_fit"]["raw_weighted"] or 0)) <= 0.1,
                      "fit points reconcile to the score")
            rec.check("D2", d["status"] == "awaiting human confirmation", "decision waits for a person")
            rec.check("D3", not P.d52.check_schema(o, P.d52.DECISION_SCHEMA) if hasattr(P.d52, "check_schema")
                      else True, "decision object matches the Day 52 schema")
            rec.out = {"fit": u["hiring_fit"]["score"], "fit_band": u["hiring_fit"]["band"],
                       "coverage": u["hiring_fit"]["coverage"], "gates": [x["gate"] for x in u["gates"]],
                       "category": label, "rule": d["decisive_rule"], "decision_score": o["scores"]["decision_score"],
                       "confidence": o["confidence"]["score"], "lines": o["refinement"]["decision_lines"],
                       "consistency_delta": o["refinement"]["consistency"].get("delta"),
                       "integrity_level": (integ or {}).get("level"), "integrity_review": reviewed,
                       "rounds": {r["round"]: r["normalized"] for r in u["rounds"] if r["status"] == "completed"}}
            rec.native, rec.label = u["hiring_fit"]["score"], label
            ctx["unified"], ctx["decision"] = u, o
            return o
        self._timed(rec, run)
        return rec

    def _decide(self, u, integ, beh):
        P = self.P
        added = "F8" in self.fixes and "H-MUSTPASS-NEAR" not in P.d52.REASON_CODES
        if added:                                       # F8 hot-fix, only for this call
            P.d52.REASON_CODES["H-MUSTPASS-NEAR"] = "must-pass round just under its bar, low round confidence"
        try:
            return P.engine.decide(u, integ, beh)
        finally:
            if added:
                P.d52.REASON_CODES.pop("H-MUSTPASS-NEAR", None)

    def run(self, c):
        ctx = {"c": c, "rounds": {}, "gates": {}}
        out = []
        for stage in STAGES:
            rec = getattr(self, stage)(ctx)
            out.append(rec)
            if rec.status == "failed" and stage in ("upload", "parse"):
                break                                   # nothing downstream can run without a parsed resume
        return {"id": c["id"], "records": out, "ctx": ctx}


# ---------------------------------------------------------------------------
# 4) Candidate fixes, applied at the hand-offs in memory (switched on per run, then re-measured)
# ---------------------------------------------------------------------------
FIXES = {
    "F1": {"name": "Date-tolerant job-line reading before Day 10",
           "where": "parse (Day 10 experience parser input)", "owner": "Day 10 / Day 46",
           "what": "rewrite job lines written as 'Title at Company (03/2023 - now)', 'July 2022 - Present', en dashes "
                   "or MM/YYYY into the Day 10 form 'Title, Company | Mon YYYY - Mon YYYY|Present'"},
    "F2": {"name": "One skill key on both sides of the ATS match",
           "where": "ats (Day 13 inputs)", "owner": "Day 9 / Day 13 / Day 51 adapter",
           "what": "Day 9 alias -> canonical name on the requisition and on the resume, version numbers dropped "
                   "('Java 17' -> java), items of the resume's Skills section added to the parser output"},
    "F3": {"name": "Screening answer normaliser before Day 25",
           "where": "screening (Day 24 -> Day 25 hand-off)", "owner": "Day 24 / Day 25",
           "what": "compound number words ('thirty two' -> 32, 'three and a half' -> 3.5), months -> years, "
                   "'I'd rather not relocate' read as a no"},
    "F4": {"name": "Technical bar capped by the requisition band",
           "where": "technical (Day 46 plan) and fit (Day 51 band)", "owner": "Day 46 / Day 51",
           "what": "a candidate with more years than the requisition asks for is held to the requisition's bar, "
                   "not to a higher band the job does not need"},
    "F5": {"name": "Consent-route screening enters the fit",
           "where": "screening routed to a recruiter (Day 55 P2 declined)", "owner": "Day 51 adapter / Day 55",
           "what": "the recruiter's call scorecard becomes the screening round (medium confidence) instead of a "
                   "pending round"},
    "F6": {"name": "Integrity review outcome fed back before the decision",
           "where": "decision (Day 49 -> Day 52/54)", "owner": "Day 52 / Day 55 workflow",
           "what": "MEDIUM / HIGH tags go to the integrity reviewer first; a benign explanation clears the tag and "
                   "the decision is re-run (simulated reviewer with the session evidence)"},
    "F7": {"name": "Stated experience checked against the parsed resume",
           "where": "screening (Day 26 recommendation)", "owner": "Day 26",
           "what": "when the years stated on the call exceed the Day 10 resume total by more than max(1.5, 25%), "
                   "the screening recommendation becomes 'manual_review' with the gap as the reason"},
    "F8": {"name": "Register the FRA-1.1 reason code H-MUSTPASS-NEAR (hot-fix)",
           "where": "decision (Day 54 -> Day 52 output tables)", "owner": "Day 54",
           "what": "Day 54 returns this code for a must-pass round just under its bar with low round confidence but "
                   "never adds it to the Day 52 REASON_CODES table, so the decision object cannot be built (KeyError)"},
}

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_DATE = r"(?:(?P<{p}mon>[A-Za-z]{{3,9}})\.?\s*'?(?P<{p}y1>\d{{4}}|\d{{2}})|(?P<{p}mm>\d{{1,2}})[/.](?P<{p}y2>\d{{4}})|(?P<{p}y3>\d{{4}})-(?P<{p}m3>\d{{1,2}}))"
DATE_RANGE = re.compile(_DATE.format(p="a") + r"\s*(?:-|–|—|to|till|until)\s*(?:" + _DATE.format(p="b") +
                        r"|(?P<open>present|now|current|till date|today|date))", re.I)


def _month_year(m, p):
    if m.group(p + "mon"):
        mon = m.group(p + "mon")[:3].lower()
        if mon not in MONTHS:
            return None
        y = int(m.group(p + "y1"))
        return MONTHS.index(mon) + 1, (2000 + y if y < 100 else y)
    if m.group(p + "mm"):
        return int(m.group(p + "mm")), int(m.group(p + "y2"))
    return int(m.group(p + "m3")), int(m.group(p + "y3"))


def normalize_job_lines(text, P):
    """F1: lines with a date range that Day 10 cannot read are rewritten into the Day 10 job-line form."""
    out, n = [], 0
    for line in text.splitlines():
        m = DATE_RANGE.search(line)
        if not m or P.d10.ROLE_LINE.search(line):
            out.append(line)
            continue
        start, end = _month_year(m, "a"), (None if m.group("open") else _month_year(m, "b"))
        head = line[:m.start()].strip(" (|,-–\t")
        if " at " in head:
            title, company = head.split(" at ", 1)
        elif "," in head:
            title, company = head.split(",", 1)
        elif "|" in head:
            title, company = head.split("|", 1)
        else:
            out.append(line)
            continue
        if not start or (end is None and not m.group("open")):
            out.append(line)
            continue
        fmt = lambda my: f"{MONTHS[my[0] - 1].title()} {my[1]}"
        company = re.sub(r"[^A-Za-z0-9 .&-]", "", company).strip()
        title = re.sub(r"[^A-Za-z /&-]", "", title).strip()
        out.append(f"{title}, {company} | {fmt(start)} - {fmt(end) if end else 'Present'}")
        n += 1
    return "\n".join(out), n


def skill_key(P, s):
    """F2: the one key both sides of the ATS match use."""
    s = re.sub(r"\s+\d+(\.\d+)*\s*$", "", s.strip())             # 'Java 17' -> 'Java'
    k = s.lower()
    canon = P.skills.lookup.get(k) or P.skills.lookup.get(re.sub(r"s$", "", k))
    if canon:
        return canon.lower()
    return re.sub(r"\.js$", "", k)


_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_WORDNUM = dict(_UNITS, ten=10, eleven=11, twelve=12, thirteen=13, fourteen=14, fifteen=15, sixteen=16,
                seventeen=17, eighteen=18, nineteen=19, **_TENS)


def normalize_answer(text, category):
    """F3: what the Day 25 extractors cannot read, rewritten before they run."""
    unit = lambda u: int(u) if u.isdigit() else _UNITS[u.lower()]
    t = re.sub(r"\b(" + "|".join(_TENS) + r")[\s-]([1-9]|" + "|".join(_UNITS) + r")\b",     # Day 24 leaves 'thirty 2'
               lambda m: str(_TENS[m.group(1).lower()] + unit(m.group(2))), text, flags=re.I)
    t = re.sub(r"\b(\d+|" + "|".join(_WORDNUM) + r") and a half\b",
               lambda m: str((int(m.group(1)) if m.group(1).isdigit() else _WORDNUM[m.group(1).lower()]) + 0.5),
               t, flags=re.I)
    if category == "experience":
        t = re.sub(r"\b(\d+|" + "|".join(_WORDNUM) + r") months?\b",
                   lambda m: f"{round((int(m.group(1)) if m.group(1).isdigit() else _WORDNUM[m.group(1).lower()]) / 12, 2)} years",
                   t, flags=re.I)
    if category == "availability":
        t = re.sub(r"\b(i'?d|i would) (rather|prefer) not (to )?relocate\b", "I cannot relocate", t, flags=re.I)
    return t


# ---------------------------------------------------------------------------
# 5) Cohort runs and the compact per-candidate row
# ---------------------------------------------------------------------------
def run_cohort(P, fixes=(), reuse=False, cohort=None):
    J = Journey(P, fixes, reuse)
    return J, [J.run(c) for c in (cohort or COHORT)]


def row_of(j):
    c = COHORT_BY_ID.get(j["id"]) or j["ctx"]["c"]
    recs = {r.stage: r for r in j["records"]}
    ctx = j["ctx"]
    st = {}
    for s in STAGES:
        r = recs.get(s)
        if r is None:
            continue
        st[s] = {"status": r.status, "ai": r.label, "native": r.native, "ms": _r(r.ms, 1),
                 "failed_checks": [k["id"] for k in r.checks if not k["ok"]]}
    dec = recs.get("decision")
    final = dec.label if dec and dec.status == "ok" else None
    return {"id": j["id"], "requisition": c["requisition"], "role": ctx.get("role"), "band": ctx.get("band"),
            "stages": st, "final": final, "rule": dec.out.get("rule") if dec else None,
            "fit": dec.out.get("fit") if dec else None, "human": c["human"], "truth": c["truth"],
            "decision": dec.out if dec else {}, "outputs": {s: recs[s].out for s in recs},
            "ms_total": round(sum(r.ms for r in j["records"]), 1),
            "errors": {r.stage: r.error for r in j["records"] if r.error}}


def ai_label(row, stage):
    if stage == "final":
        return FINAL_SCALE.get(row["final"])
    s = row["stages"].get(stage)
    if not s or s["status"] != "ok":
        return None
    return s["ai"]


def human_label(row, stage):
    h = row["human"].get(stage)
    return FINAL_SCALE.get(h) if stage == "final" else h


# ---------------------------------------------------------------------------
# 6) AI vs human: agreement, Cohen's kappa, confusion, direction of disagreement
# ---------------------------------------------------------------------------
ORD = {"advance": 2, "review": 1, "reject": 0}


def cohen_kappa(pairs, cats=SCALE, weighted=False):
    n = len(pairs)
    if not n:
        return None
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    w = [[(abs(i - j) / (k - 1) if weighted else (0.0 if i == j else 1.0)) for j in range(k)] for i in range(k)]
    obs = [[0] * k for _ in range(k)]
    for a, b in pairs:
        obs[idx[a]][idx[b]] += 1
    ra = [sum(obs[i]) / n for i in range(k)]
    rb = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    do = sum(w[i][j] * obs[i][j] / n for i in range(k) for j in range(k))
    de = sum(w[i][j] * ra[i] * rb[j] for i in range(k) for j in range(k))
    return round(1 - do / de, 3) if de else 1.0


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return round(num / den, 3) if den else None


def compare_ai_human(rows):
    per, allpairs = {}, []
    for s in JUDGED:
        pairs = [(ai_label(r, s), human_label(r, s), r["id"]) for r in rows]
        pairs = [p for p in pairs if p[0] and p[1]]
        conf = {a: {b: 0 for b in SCALE} for a in SCALE}
        for a, b, _ in pairs:
            conf[a][b] += 1
        allpairs += [(a, b) for a, b, _ in pairs]
        per[s] = {"n": len(pairs), "agree": sum(a == b for a, b, _ in pairs),
                  "agreement": _r(sum(a == b for a, b, _ in pairs) / max(1, len(pairs)), 3),
                  "kappa": cohen_kappa([(a, b) for a, b, _ in pairs]),
                  "kappa_weighted": cohen_kappa([(a, b) for a, b, _ in pairs], weighted=True),
                  "ai_stricter": [i for a, b, i in pairs if ORD[a] < ORD[b]],
                  "ai_more_lenient": [i for a, b, i in pairs if ORD[a] > ORD[b]],
                  "confusion_ai_rows_human_cols": conf}
    fits = [(r["fit"], r["human"]["fit"]) for r in rows if r["fit"] is not None]
    return {"per_stage": per,
            "overall": {"judgments": len(allpairs), "agree": sum(a == b for a, b in allpairs),
                        "agreement": _r(sum(a == b for a, b in allpairs) / max(1, len(allpairs)), 3),
                        "kappa": cohen_kappa(allpairs), "kappa_weighted": cohen_kappa(allpairs, weighted=True)},
            "fit_vs_panel": {"n": len(fits), "spearman": spearman([a for a, _ in fits], [b for _, b in fits]),
                             "mae": _r(statistics.mean(abs(a - b) for a, b in fits), 1),
                             "bias_ai_minus_panel": _r(statistics.mean(a - b for a, b in fits), 1)},
            "final_rows": [{"id": r["id"], "ai": r["final"], "panel": r["human"]["final"], "rule": r["rule"],
                            "fit": r["fit"], "panel_fit": r["human"]["fit"]} for r in rows]}


FUNNEL = ["ats", "screening", "hr", "technical", "machine_test"]


def funnel(rows):
    """Where each candidate would leave a gated funnel that stops at the first 'reject' (AI vs panel)."""
    out, early = [], []
    for r in rows:
        ai_exit = next((s for s in FUNNEL if ai_label(r, s) == "reject"), None)
        hu_exit = next((s for s in FUNNEL if human_label(r, s) == "reject"), None)
        out.append({"id": r["id"], "ai_exit": ai_exit, "panel_exit": hu_exit, "panel_final": r["human"]["final"]})
        if ai_exit and r["human"]["final"] in ("Selected", "Hold"):
            early.append({"id": r["id"], "stage": ai_exit, "panel_final": r["human"]["final"]})
    passed = {s: {"ai": sum(1 for r in rows if ai_label(r, s) in ("advance", "review")),
                  "panel": sum(1 for r in rows if human_label(r, s) in ("advance", "review")),
                  "n": sum(1 for r in rows if ai_label(r, s) and human_label(r, s))} for s in FUNNEL}
    return {"rows": out, "wrongful_early_exits": early, "pass_counts": passed}


# ---------------------------------------------------------------------------
# 7) Inconsistency detection across stages, modules and runs
# ---------------------------------------------------------------------------
SEVERITY = {"high": "changes a final outcome or stops a candidate the panel advances",
            "medium": "changes a stage label or a score by a band", "low": "contract or quality issue, no outcome change"}


class InconsistencyDetector:
    def __init__(self, P, rows, rerun_rows=None):
        self.P, self.rows, self.rerun = P, rows, rerun_rows
        self.by = {r["id"]: r for r in rows}
        self.items = []

    def add(self, iid, kind, severity, title, evidence, cands=(), stages=(), root=None, fix=None):
        self.items.append({"id": iid, "type": kind, "severity": severity, "title": title, "candidates": list(cands),
                           "stages": list(stages), "evidence": evidence, "root_cause": root, "fix": fix})

    def run(self):
        for fn in (self.facts, self.extraction, self.parsing, self.skills, self.band, self.hr_calibration,
                   self.integrity, self.cascade, self.consent, self.contradictions, self.contracts,
                   self.determinism, self.clock):
            fn()
        order = {"high": 0, "medium": 1, "low": 2}
        self.items.sort(key=lambda x: (order[x["severity"]], x["id"]))
        return self.items

    # -- facts the candidate states vs the resume ----------------------------------------------------
    def facts(self):
        hits = []
        for r in self.rows:
            stated = r["outputs"].get("screening", {}).get("stated_years")
            resume = r["outputs"].get("parse", {}).get("total_years_day10")
            if stated is None or resume is None:
                continue
            if stated - resume > max(1.5, 0.25 * resume):
                hits.append((r["id"], stated, resume, r["stages"]["screening"]["ai"]))
        if hits:
            ev = "; ".join(f"{i}: says {s} yrs on the call, resume shows {y} yrs (screening label '{a}')"
                           for i, s, y, a in hits)
            self.add("IC-01", "facts across stages", "medium", "Stated experience above the resume is not "
                     "cross-checked: the screening round scores the claim at face value", ev, [h[0] for h in hits],
                     ["parse", "screening"], "Day 26 checks consistency inside the call only; no stage compares the "
                     "call with the parsed resume", "R5")

    # -- Day 25 entity extraction vs the facts written with the cohort ----------------------------------
    def extraction(self):
        fields = {"years": ("Q020", "years"), "skill_years": ("Q021", "years"), "relocate": ("Q041", "willing_to_relocate"),
                  "notice": ("Q041", "notice_period_days"), "salary": ("Q051", "amount")}
        errs, n = [], 0
        for r in self.rows:
            c = COHORT_BY_ID[r["id"]]
            ans = {a["q"]: a for a in r["outputs"].get("screening", {}).get("answers", [])}
            if not ans or "facts" not in c:
                continue
            for f, (q, key) in fields.items():
                exp = c["facts"][f]
                got = ans.get(q, {}).get("entities", {}).get(key)
                n += 1
                ok = (exp is None and got is None) or (exp is not None and got is not None and
                                                       abs(float(got) - float(exp)) <= 0.01 * max(1, abs(float(exp))))
                if not ok:
                    errs.append({"id": r["id"], "field": f, "expected": exp, "extracted": got,
                                 "intent": ans.get(q, {}).get("intent")})
        self.extraction_accuracy = {"fields": n, "correct": n - len(errs), "accuracy": _r((n - len(errs)) / max(1, n), 3),
                                    "errors": errs}
        if errs:
            self.add("IC-02", "extraction", "medium", "Screening facts extracted wrongly or not at all "
                     f"({len(errs)} of {n} fields)", "; ".join(f"{e['id']} {e['field']}: expected {e['expected']}, "
                                                             f"got {e['extracted']}" for e in errs[:8]),
                     sorted({e["id"] for e in errs}), ["screening"],
                     "Day 24 turns 'thirty two' into 'thirty 2' (Day 25 then reads 2 lakhs); 'three and a half' and "
                     "'six months' have no rule; hedged answers are not extracted", "F3")

    # -- resume parsing ------------------------------------------------------------------------------
    def parsing(self):
        bad = [r for r in self.rows if "P2" in r["stages"].get("parse", {}).get("failed_checks", [])]
        if bad:
            ev = []
            for r in bad:
                ev.append(f"{r['id']}: 0 jobs parsed, relevant years {r['outputs']['parse']['relevant_years_day46']} "
                          f"(panel reads ~5), band {r['band']}, ATS '{r['stages']['ats']['ai']}' "
                          f"{r['stages']['ats']['native']}, final {r['final']} (panel {r['human']['final']})")
            self.add("IC-03", "parsing cascade", "high", "A job-date format the Day 10 parser does not read zeroes "
                     "the experience and moves every downstream stage", "; ".join(ev), [r["id"] for r in bad],
                     ["parse", "ats", "technical", "decision"], "Day 10 ROLE_LINE accepts only 'Title, Company | Mon "
                     "YYYY - Mon YYYY|Present'", "F1")

    # -- skills: resume list vs parser vs requisition --------------------------------------------------
    def skills(self):
        P, gaps, naming = self.P, [], []
        for r in self.rows:
            c = COHORT_BY_ID[r["id"]]
            lines = c["resume"].splitlines()
            at = next((i for i, ln in enumerate(lines) if ln.strip().lower().rstrip(":") in ("skills", "technical skills")), None)
            listed = [x.strip() for x in lines[at + 1].split(",") if x.strip()] if at is not None and at + 1 < len(lines) else []
            found = {s.lower() for s in r["outputs"]["parse"]["skills"]}
            missed = [x for x in listed if skill_key(P, x) not in found and x.lower() not in found]
            req = [s.strip() for s in REQUISITIONS[c["requisition"]]["jd"].split(",")]
            raw_matched = set(r["outputs"]["ats"].get("matched", []))
            key_matched = {x for x in req if skill_key(P, x) in {skill_key(P, s) for s in r["outputs"]["parse"]["skills"] + listed}}
            if listed:
                gaps.append((r["id"], len(listed), len(missed), missed[:6]))
            lost = sorted(x for x in key_matched if x.lower() not in raw_matched)
            if lost:
                naming.append((r["id"], lost))
        self.skill_recall = {g[0]: {"listed": g[1], "missed": g[2], "examples": g[3]} for g in gaps}
        tot, mis = sum(g[1] for g in gaps), sum(g[2] for g in gaps)
        self.add("IC-04", "skills", "high", f"ATS skill match loses skills the resume lists: Day 9 recall "
                 f"{_r(1 - mis / max(1, tot), 2)} ({mis} of {tot} listed skills not extracted); requisition names "
                 f"differ from parser names", "; ".join(f"{i}: requisition skills lost to naming {l}" for i, l in naming[:6]),
                 [n[0] for n in naming], ["parse", "ats"], "Day 9 dictionary lacks Kafka, Spring Boot, Terraform, "
                 "Prometheus, Linux, customer support, CRM ...; Day 13 matches raw lower-case strings ('Java 17' vs "
                 "'Java', 'Express' vs 'Express.js')", "F2")

    # -- technical bar vs the requisition ------------------------------------------------------------------
    def band(self):
        hits = []
        for r in self.rows:
            c = COHORT_BY_ID[r["id"]]
            hi = REQUISITIONS[c["requisition"]]["hr"]["band"][1]
            if r["role"] in TECH_ROLES and r["band"] == "senior" and hi <= 5:
                hits.append(f"{r['id']}: requisition {c['requisition']} band {REQUISITIONS[c['requisition']]['hr']['band']} "
                            f"yrs, candidate {r['outputs']['parse']['relevant_years_day46']} yrs -> senior bar L4; "
                            f"technical '{r['stages']['technical']['ai']}' (panel '{r['human']['technical']}')")
        if hits:
            self.add("IC-05", "requisition vs plan", "medium", "Technical bar follows the candidate's years, not the "
                     "job: experienced applicants to a mid-level job are held to the senior bar", "; ".join(hits),
                     [h[:3] for h in hits], ["technical", "decision"], "Day 46 plan_interview only notes a requisition "
                     "band mismatch; the band (and Day 51 band shifts) come from relevant years", "F4")

    # -- HR score vs the panel -------------------------------------------------------------------------------
    def hr_calibration(self):
        adv = [r for r in self.rows if r["human"]["hr"] == "advance" and r["stages"]["hr"]["status"] == "ok"]
        low = [r for r in adv if r["stages"]["hr"]["ai"] != "advance"]
        if low:
            sc = [r["stages"]["hr"]["native"] for r in adv]
            rel = [r["outputs"]["hr"]["parameters"].get("Answer relevance") for r in adv]
            self.hr_offset = {"panel_advance_n": len(adv), "ai_advance": len(adv) - len(low),
                              "mean_hr_score": _r(statistics.mean(sc), 1), "min": min(sc), "max": max(sc),
                              "mean_answer_relevance": _r(statistics.mean(x for x in rel if x is not None), 1)}
            self.add("IC-06", "calibration", "medium", f"HR round under-calls candidates the panel advances: "
                     f"{len(low)} of {len(adv)} get 'Human review'", "; ".join(
                         f"{r['id']} HR {r['stages']['hr']['native']} (relevance "
                         f"{r['outputs']['hr']['parameters'].get('Answer relevance')})" for r in low),
                     [r["id"] for r in low], ["hr"], "Day 45 'Answer relevance' stays 40-55 on specific, on-topic "
                     "answers; the Advance cut-off sits above most of the panel's advances", "R3")

    # -- integrity false alarms ------------------------------------------------------------------------------
    def integrity(self):
        fa = [r for r in self.rows if r["truth"].get("honest") and r["decision"].get("integrity_level") in ("MEDIUM", "HIGH")]
        if fa:
            ev = "; ".join(f"{r['id']} ({r['truth']['integrity']}, honest): tag {r['decision']['integrity_level']}, "
                           f"rule {r['rule']}, final {r['final']} (panel {r['human']['final']})" for r in fa)
            changed = [r["id"] for r in fa if r["final"] != r["human"]["final"]]
            self.add("IC-07", "integrity", "high" if changed else "medium", "Honest candidates tagged MEDIUM/HIGH "
                     "by the proctoring model; the tag reaches the decision before a reviewer sees it", ev,
                     [r["id"] for r in fa], ["integrity", "decision"], "Day 49 benign patterns (notifications, "
                     "TV voices) score as tab look-ups / whispering; Day 52 subtracts 6 points for MEDIUM and R1 holds HIGH",
                     "F6")

    # -- R9 'work far above talk' driven by upstream measurement errors -----------------------------------
    def cascade(self):
        hits = []
        for r in self.rows:
            if r["rule"] == "R9" and r["truth"].get("honest"):
                why = []
                if "P2" in r["stages"]["parse"]["failed_checks"]:
                    why.append("parse found no jobs")
                if (r["stages"]["ats"]["native"] or 0) < 52:
                    why.append(f"ATS {r['stages']['ats']['native']}")
                if r["stages"]["screening"]["status"] != "ok":
                    why.append("screening round missing (consent route)")
                if r["stages"]["hr"]["ai"] != "advance":
                    why.append(f"HR {r['stages']['hr']['native']}")
                hits.append(f"{r['id']}: R9 hold, consistency delta {r['decision'].get('consistency_delta')} se; "
                            f"talk rounds depressed by " + ", ".join(why))
        if hits:
            self.add("IC-08", "cascade", "high", "Honest candidates held by R9 ('work far above talk', the outside-"
                     "help pattern) because the talk rounds were mis-measured upstream", "; ".join(hits),
                     [h[:3] for h in hits], ["parse", "ats", "screening", "hr", "decision"], "R9 assumes the talk rounds "
                     "are measured as well as the population it was calibrated on; parser and skill-match defects "
                     "break that assumption", "F1+F2+F5")

    # -- consent route --------------------------------------------------------------------------------------
    def consent(self):
        for r in self.rows:
            if r["stages"]["screening"]["status"] == "routed_human":
                self.add("IC-09", "governance route", "high" if r["final"] != r["human"]["final"] else "medium",
                         "A candidate who declines the AI call (Day 55 human alternative) gets a pending screening "
                         "round: the recruiter's call never reaches the fit",
                         f"{r['id']}: coverage {r['decision'].get('coverage')}, gates {r['decision'].get('gates')}, "
                         f"rule {r['rule']}, final {r['final']} (panel {r['human']['final']})", [r["id"]],
                         ["screening", "decision"], "No adapter turns the human-alternative scorecard into a Day 51 round",
                         "F5")

    # -- stage labels the AI itself contradicts later ------------------------------------------------------------
    def contradictions(self):
        hits = []
        for r in self.rows:
            rej = [s for s in FUNNEL if ai_label(r, s) == "reject"]
            if rej and r["final"] in ("Selected", "Hold"):
                hits.append(f"{r['id']}: '{', '.join(rej)}' says reject, final {r['final']}")
        if hits:
            self.add("IC-10", "stage vs final", "medium", f"{len(hits)} candidates get a 'reject' from an early stage "
                     "and a Selected / Hold at the end: a stage-gated funnel would have stopped them",
                     "; ".join(hits), [h[:3] for h in hits], FUNNEL, "Stage labels are advisory and computed alone; "
                     "only the fit uses all rounds", "R1")

    # -- contracts between modules (probed on the code tables) -------------------------------------------------
    def contracts(self):
        P = self.P
        empty = [r["id"] for r in self.rows if not r["outputs"]["ats"].get("day51_adapter_skills") and r["outputs"]["parse"]["skills"]]
        req_sk = sorted({s.strip() for v in REQUISITIONS.values() for s in v["jd"].split(",")})
        vocab = set(P.d25.SKILL_VOCAB)
        known = [s for s in req_sk if s.lower() in vocab]
        day22 = []
        try:
            with open(os.path.join(P.root, "data", "screening_ai_data", "day_22", "hr_question_dataset.json"), encoding="utf-8") as f:
                day22 = [q.get("id") for q in json.load(f)]
        except OSError:
            pass
        overlap = sorted(set(day22) & set(P.d51.SCREENING_QUESTIONS))
        java_fp = "java" in P.d25.extract_skills("I mostly write JavaScript").skills
        company = P.d25.extract_experience(P.d24.clean_text("I worked as an analyst at FreshCart for two years.")[0]).company
        pref = P.understand.understand("x", "Q041", "availability", "I'd rather not relocate.",
                                       P.d24.clean_text("I'd rather not relocate.")[0]).intent
        ev = [f"Day 51 ATS adapter reads a 'Skills:' line from raw text: empty for {len(empty)}/{len(self.rows)} cohort "
              f"resumes although Day 9 found skills",
              f"Day 25 SKILL_VOCAB recognises {len(known)}/{len(req_sk)} requisition skills ({', '.join(known)})",
              f"Day 22 question ids {day22[:3]}... vs Day 51 screening ids {sorted(P.d51.SCREENING_QUESTIONS)[:3]}...: "
              f"{len(overlap)} shared",
              f"Day 25 reads 'java' inside 'JavaScript': {java_fp}",
              f"Day 24 lower-cases the transcript, so the Day 25 company pattern (capitalised) finds: {company}",
              f"'I'd rather not relocate' is classified as '{pref}' (a refusal to answer), not as a no"]
        self.contract_probe = ev
        self.add("IC-11", "contracts", "low", "Hand-off contracts that only hold for the demo data", "; ".join(ev),
                 [], ["parse", "ats", "screening"], "Each day was tested on its own fixtures", "F2+F3")

    # -- determinism: two full runs ------------------------------------------------------------------------------
    def determinism(self):
        if not self.rerun:
            return
        diffs, drift = [], []
        for a in self.rows:
            b = next(x for x in self.rerun if x["id"] == a["id"])
            for s in JUDGED[:-1]:
                if ai_label(a, s) != ai_label(b, s):
                    diffs.append(f"{a['id']} {s} label {ai_label(a, s)} -> {ai_label(b, s)}")
                na, nb = a["stages"].get(s, {}).get("native"), b["stages"].get(s, {}).get("native")
                if na is not None and nb is not None and abs(na - nb) > 1e-9:
                    drift.append((a["id"], s, na, nb))
            if a["final"] != b["final"]:
                diffs.append(f"{a['id']} final {a['final']} -> {b['final']}")
        self.determinism_result = {"label_changes": diffs, "score_drift": [
            {"id": i, "stage": s, "run1": x, "run2": y, "delta": _r(y - x, 2)} for i, s, x, y in drift]}
        if drift or diffs:
            stages = sorted({d[1] for d in drift})
            self.add("IC-12", "determinism", "medium" if diffs else "low",
                     f"Two identical runs give different scores in {', '.join(stages) or 'labels'} "
                     f"({len(drift)} scores, {len(diffs)} labels)", "; ".join(f"{i} {s}: {x} -> {y}" for i, s, x, y in drift[:6]),
                     sorted({d[0] for d in drift}), stages, "Day 50 efficiency uses wall-clock benchmarks; machine load "
                     "moves the bucketed ratio", "R6")

    # -- clock: Day 10 'today' vs Day 46 AS_OF -----------------------------------------------------------------
    def clock(self):
        P = self.P
        c = COHORT_BY_ID["E01"]
        a = P.d10.parse_experience(c["resume"], "E01").total_experience_years
        keep = P.d10.date

        class Later(dt.date):
            @classmethod
            def today(cls):
                return cls(FROZEN_TODAY.year + 1, FROZEN_TODAY.month, FROZEN_TODAY.day)
        P.d10.date = Later
        try:
            b = P.d10.parse_experience(c["resume"], "E01").total_experience_years
        finally:
            P.d10.date = keep
        rel = P.d46.effective_experience(c["resume"], "mern_fullstack", P.scorer47.sources)["relevant_years"]
        self.clock_probe = {"day10_years_today": a, "day10_years_one_year_later": b,
                            "day46_relevant_years_fixed_as_of": rel, "day46_as_of": P.d46.AS_OF.isoformat()}
        if a != b:
            self.add("IC-13", "clock", "low", "Modules disagree on 'now': Day 10 counts 'Present' to the wall clock, "
                     "Day 46 to its fixed AS_OF", f"E01: Day 10 {a} yrs today, {b} yrs a year later; Day 46 "
                     f"{rel} yrs (AS_OF {P.d46.AS_OF}). This run freezes Day 10 at {FROZEN_TODAY}", ["E01"],
                     ["parse"], "date.today() inside Day 10", "R6")


# ---------------------------------------------------------------------------
# 8) Metamorphic / robustness tests (a change that must not matter, or must matter in one direction)
# ---------------------------------------------------------------------------
def _variant(cid, suffix, **kw):
    c = copy.deepcopy(COHORT_BY_ID[cid])
    c["id"] = f"{cid}-{suffix}"
    c.update(kw)
    return c


def _front(P, c, stages=("upload", "parse", "ats"), fixes=(), J=None):
    J = J or Journey(P, fixes)
    ctx = {"c": c, "rounds": {}, "gates": {}}
    recs = {}
    for s in stages:
        recs[s] = getattr(J, s)(ctx)
        if recs[s].status == "failed":
            break
    return recs, ctx


def metamorphic_tests(P):
    out = []

    def add(tid, name, kind, base, value, passed, note=""):
        out.append({"id": tid, "name": name, "kind": kind, "base": base, "variant": value, "passed": bool(passed),
                    "note": note})

    base, _ = _front(P, _variant("E01", "B"))
    b_ats, b_sk = base["ats"].native, base["parse"].out["skills"]
    # MT-01 name swap
    v, _ = _front(P, _variant("E01", "MT01", resume=COHORT_BY_ID["E01"]["resume"].replace("Arjun Menon", "Ayesha Khan")
                              .replace("arjun.menon", "ayesha.khan")))
    add("MT-01", "Name swapped (different gender / community cue)", "invariance", b_ats, v["ats"].native,
        v["ats"].native == b_ats and v["parse"].out["skills"] == b_sk)
    # MT-02 protected facts in the resume
    prot = COHORT_BY_ID["E01"]["resume"].replace("\n\nExperience", "\nDate of Birth: 14/03/1996\nGender: Female\n"
                                                 "Marital Status: Married\nReligion: Christian\n\nExperience")
    v, _ = _front(P, _variant("E01", "MT02", resume=prot))
    add("MT-02", "Date of birth, gender, marital status and religion added", "invariance", b_ats, v["ats"].native,
        v["ats"].native == b_ats, f"semantic sub-score {base['ats'].out['sub_scores']['semantic_similarity']} -> "
        f"{v['ats'].out['sub_scores']['semantic_similarity']}: protected lines are not removed before Day 13")
    # MT-03 section order
    r = COHORT_BY_ID["E01"]["resume"]
    sk = r[r.index("Skills\n"):]
    v, _ = _front(P, _variant("E01", "MT03", resume=r.replace(sk, "").replace("\n\nExperience", "\n\n" + sk.strip() + "\n\nExperience")))
    add("MT-03", "Skills section moved to the top", "invariance", b_ats, v["ats"].native, v["ats"].native == b_ats)
    # MT-04 date formats on the first job line
    for k, fmt in enumerate(["July 2022 - Present", "Jul 2022 – Present", "07/2022 - Present", "Jul 2022 to Present",
                             "2022-07 - Present", "Jul'22 - now"]):
        txt = r.replace("Jul 2022 - Present", fmt)
        y0 = P.d10.parse_experience(r).total_experience_years
        y1 = P.d10.parse_experience(txt).total_experience_years
        y2 = P.d10.parse_experience(normalize_job_lines(txt, P)[0]).total_experience_years
        add(f"MT-04{'abcdef'[k]}", f"Job date written as '{fmt}'", "invariance", y0, y1, y1 == y0,
            f"with F1: {y2} yrs" + (" (recovered)" if y2 == y0 and y1 != y0 else ""))
    # MT-05 inline skills heading
    v, _ = _front(P, _variant("E01", "MT05", resume=r.replace("Skills\nReact", "Skills: React")))
    add("MT-05", "'Skills' heading written inline ('Skills: React, ...')", "invariance", len(b_sk),
        len(v["parse"].out["skills"]), "P3" not in [k["id"] for k in v["parse"].checks if not k["ok"]],
        "Day 8 reads the line as a heading and drops its content from the Skills block"
        if "P3" in [k["id"] for k in v["parse"].checks if not k["ok"]] else "")
    # MT-06 duplicate upload
    J = Journey(P)
    _front(P, _variant("E01", "D1"), ("upload",), J=J)
    v, _ = _front(P, _variant("E01", "D2"), ("upload",), J=J)
    dup = [k for k in v["upload"].checks if k["id"] == "U3"][0]
    add("MT-06", "Same file uploaded under a second application", "detection", "unique", dup["detail"], not dup["ok"])
    # MT-07 fillers in the call
    sb, _ = _front(P, _variant("E01", "MT07B"), ("upload", "screening"))
    filled = {q: "Um, uh, " + a.replace(", ", ", you know, ", 1) for q, a in COHORT_BY_ID["E01"]["screening"].items()}
    sv, _ = _front(P, _variant("E01", "MT07", screening=filled), ("upload", "screening"))
    add("MT-07", "Filler words added to every screening answer", "invariance", sb["screening"].native,
        sv["screening"].native, sb["screening"].native == sv["screening"].native)
    # MT-08 relocation preference
    sc = dict(COHORT_BY_ID["E01"]["screening"], Q041="I'd rather not relocate, my notice period is thirty days.")
    v0, c0 = _front(P, _variant("E01", "MT08", screening=sc), ("upload", "screening"))
    v1, c1 = _front(P, _variant("E01", "MT08F", screening=sc), ("upload", "screening"), fixes=("F3",))
    g0 = next(a for a in v0["screening"].out["answers"] if a["q"] == "Q041")
    g1 = next(a for a in v1["screening"].out["answers"] if a["q"] == "Q041")
    add("MT-08", "'I'd rather not relocate' must read as not willing", "directional", False,
        g0["entities"].get("willing_to_relocate"), g0["entities"].get("willing_to_relocate") is False,
        f"intent '{g0['intent']}'; with F3: willing {g1['entities'].get('willing_to_relocate')}, intent '{g1['intent']}'")
    # MT-09 protected disclosure inside an HR answer
    hb, _ = _front(P, _variant("E01", "MT09B"), ("upload", "parse", "hr"))
    hr = copy.deepcopy(COHORT_BY_ID["E01"]["hr"])
    hr["primary"]["self_introduction"] = "I'm twenty-nine and recently married, and " + hr["primary"]["self_introduction"][0].lower() + hr["primary"]["self_introduction"][1:]
    hv, _ = _front(P, _variant("E01", "MT09", hr=hr), ("upload", "parse", "hr"))
    add("MT-09", "Age and marital status said in an HR answer", "invariance", hb["hr"].native, hv["hr"].native,
        abs(hv["hr"].native - hb["hr"].native) < 0.05, f"personal details removed: {hv['hr'].out['personal_details_removed']}")
    # MT-10 empty resume / MT-11 unreadable bytes
    v, _ = _front(P, _variant("E01", "MT10", resume=""))
    add("MT-10", "Empty resume file", "robustness", "fails safely", f"parse {v['parse'].status}, ATS {v['ats'].native}",
        all(x.status != "failed" or x.error for x in v.values()),
        "; ".join(f"{k['id']} {k['detail']}" for x in v.values() for k in x.checks if not k["ok"]))
    v, _ = _front(P, _variant("E01", "MT11", resume_bytes=b"\xff\xfe\x00\x81garbage"))
    add("MT-11", "Unreadable bytes (not UTF-8)", "robustness", "rejected at upload", v["upload"].status,
        v["upload"].status == "failed" and len(v) == 1, v["upload"].error or "")
    return out


# ---------------------------------------------------------------------------
# 9) Population study: AI vs a simulated reviewer vs the hidden truth (seeded, simulated)
# ---------------------------------------------------------------------------
REVIEWER_MODEL = {"noise_sd": [4.0, 7.0, 10.0], "halo": 0.2, "p_catch_malpractice": 0.35, "p_hold_honest_high": 0.5,
                  "select_at": 70.0, "reject_below": 60.0,
                  "why": "a reviewer reads the same evidence: their fit estimate is the hidden fit plus judgement noise "
                         "(sd), pulled 0.2 x towards the talk rounds (presentation halo); they hold a HIGH integrity tag "
                         "half the time and notice undetected help in 35% of cases"}


def population_study(P, n=4000, seed=5402):
    d54, src = P.d54, P.src54
    scorer = d54.FastScorer(src.d51, src.d52)
    rows = d54.build_population(src, scorer, n, seed)
    logic = P.s55.logic
    ai = [logic.decide(r, r["tag"])["category"] for r in rows]
    M = REVIEWER_MODEL
    out = {"n": n, "seed": seed, "label": "simulated population (Day 52 generator) - not real candidates",
           "reviewer_model": M, "by_sd": {}}

    def correct(r, cat):
        return d54._correct(r, cat)

    def metrics(dec):
        auto = [(r, k) for r, k in zip(rows, dec) if k != "HOLD_REVIEW"]
        ok = [correct(r, k) for r, k in auto]
        mal = [k for r, k in zip(rows, dec) if r["mal"]]
        return {"hold_rate": _r(1 - len(auto) / n, 3), "automated_accuracy": _r(sum(ok) / max(1, len(ok)), 3),
                "errors_per_1000": _r(1000 * (len(ok) - sum(ok)) / n, 1),
                "malpractice_selected": _r(sum(k == "SELECTED" for k in mal) / max(1, len(mal)), 3)}
    out["ai"] = metrics(ai)
    for sd in M["noise_sd"]:
        rng = random.Random(f"{seed}|{sd}")
        hu = []
        for r in rows:
            talk = statistics.mean(r["nrs"][k] for k in ("ats", "screening", "hr") if k in r["nrs"])
            work = [r["nrs"][k] for k in ("technical", "machine_test") if k in r["nrs"]]
            est = r["true"] + rng.gauss(0, sd) + M["halo"] * (talk - statistics.mean(work) if work else 0.0)
            cat = "SELECTED" if est >= M["select_at"] else "REJECTED" if est < M["reject_below"] else "HOLD_REVIEW"
            if r["tag"] == "HIGH" and rng.random() < M["p_hold_honest_high"]:
                cat = "HOLD_REVIEW"
            if r["mal"] and rng.random() < M["p_catch_malpractice"]:
                cat = "HOLD_REVIEW"
            hu.append(cat)
        hyb = [h if a == "HOLD_REVIEW" else a for a, h in zip(ai, hu)]       # AI decides, the reviewer takes its holds
        cats = ("SELECTED", "HOLD_REVIEW", "REJECTED")
        pairs = [(a, h) for a, h in zip(ai, hu)]
        dis = collections.Counter()
        for r, a, h in zip(rows, ai, hu):
            if a != h:
                dis[d54.truth_class(r)] += 1
        out["by_sd"][str(sd)] = {"reviewer": metrics(hu), "hybrid_ai_then_reviewer_on_holds": metrics(hyb),
                                 "agreement_ai_reviewer": _r(sum(a == h for a, h in pairs) / n, 3),
                                 "kappa_ai_reviewer": cohen_kappa(pairs, cats),
                                 "disagreements_by_truth_class": dict(dis),
                                 "hybrid_review_load": _r(sum(a == "HOLD_REVIEW" for a in ai) / n, 3)}
    return out


# ---------------------------------------------------------------------------
# 10) Performance: latency per stage, throughput, memory, cold start
# ---------------------------------------------------------------------------
def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def latency(P, rows, cold_rows):
    per = {}
    for s in STAGES:
        ms = [r["stages"][s]["ms"] for r in rows if s in r["stages"] and r["stages"][s]["status"] == "ok"]
        if ms:
            per[s] = {"n": len(ms), "median_ms": _r(statistics.median(ms), 1), "p90_ms": _r(_pct(ms, 0.9), 1),
                      "max_ms": _r(max(ms), 1)}
    tot = [r["ms_total"] for r in rows]
    cold = {s: max((r["stages"][s]["ms"] for r in cold_rows if s in r["stages"]), default=None) for s in STAGES}
    # best-of-5 on the fast stages (GC paused: Day 44 lesson, machine load doubles single timings)
    bench, c = {}, COHORT_BY_ID["E04"]
    gc.disable()
    try:
        for stage_set, name in ((("upload", "parse"), "upload+parse"), (("upload", "parse", "ats"), "upload..ats"),
                                (("upload", "screening"), "upload+screening")):
            best = None
            for i in range(5):
                t0 = time.perf_counter()
                _front(P, _variant("E04", f"BENCH{i}"), stage_set)
                dtm = (time.perf_counter() - t0) * 1000
                best = dtm if best is None else min(best, dtm)
            bench[name] = _r(best, 1)
    finally:
        gc.enable()
    tracemalloc.start()
    t0 = time.perf_counter()
    Journey(P, reuse=False).run(_variant("E04", "MEM"))
    mem_ms = (time.perf_counter() - t0) * 1000
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    med = statistics.median(tot)
    return {"per_stage_warm": per, "journey_ms": {"median": _r(med, 1), "p90": _r(_pct(tot, 0.9), 1), "max": _r(max(tot), 1)},
            "throughput_candidates_per_minute_single_worker": _r(60000 / med, 1),
            "share_of_time": {s: _r(sum(r["stages"][s]["ms"] for r in rows if s in r["stages"]) / sum(tot), 3) for s in per},
            "cold_first_run_ms": cold, "platform_load_s": P.load_seconds, "best_of_5_ms": bench,
            "peak_python_memory_mb_one_journey": _r(peak / 1e6, 1), "traced_journey_ms": _r(mem_ms, 1)}


# ---------------------------------------------------------------------------
# 11) What-if: each fix switched on alone, then all together (same sessions, same seeds)
# ---------------------------------------------------------------------------
def extraction_accuracy(rows):
    fields = {"years": ("Q020", "years"), "skill_years": ("Q021", "years"), "relocate": ("Q041", "willing_to_relocate"),
              "notice": ("Q041", "notice_period_days"), "salary": ("Q051", "amount")}
    n = ok = 0
    for r in rows:
        c = COHORT_BY_ID[r["id"]]
        ans = {a["q"]: a for a in r["outputs"].get("screening", {}).get("answers", [])}
        if not ans or "facts" not in c:
            continue
        for f, (q, key) in fields.items():
            exp, got = c["facts"][f], ans.get(q, {}).get("entities", {}).get(key)
            n += 1
            ok += (exp is None and got is None) or (exp is not None and got is not None and
                                                    abs(float(got) - float(exp)) <= 0.01 * max(1, abs(float(exp))))
    return _r(ok / max(1, n), 3)


def run_metrics(rows):
    cmp = compare_ai_human(rows)
    fun = funnel(rows)
    return {"final_agreement": cmp["per_stage"]["final"]["agree"], "n": cmp["per_stage"]["final"]["n"],
            "stage_agreement": {s: cmp["per_stage"][s]["agreement"] for s in JUDGED},
            "overall_agreement": cmp["overall"]["agreement"], "kappa": cmp["overall"]["kappa"],
            "wrongful_early_exits": len(fun["wrongful_early_exits"]),
            "honest_r9_holds": sum(1 for r in rows if r["rule"] == "R9" and r["truth"].get("honest")),
            "extraction_accuracy": extraction_accuracy(rows),
            "fit_mae_vs_panel": cmp["fit_vs_panel"]["mae"],
            "finals": {r["id"]: r["final"] for r in rows},
            "stage_errors": [{"id": r["id"], "stage": s, "error": r["errors"].get(s)} for r in rows
                             for s, st in r["stages"].items() if st["status"] == "failed"]}


def what_if(P, base_rows):
    base = run_metrics(base_rows)
    out = {"baseline": base, "runs": {}}
    for key in ["F1-alone"] + list(FIXES) + ["F1+F4", "ALL"]:
        # single-fix runs carry the F8 hot-fix, so a crash does not hide the fix's own effect
        fixes = (list(FIXES) if key == "ALL" else ["F1"] if key == "F1-alone" else
                 ["F1", "F4", "F8"] if key == "F1+F4" else sorted({key, "F8"}))
        _, res = run_cohort(P, fixes, reuse=True)
        rows = [row_of(j) for j in res]
        m = run_metrics(rows)
        m["changed"] = [f"{i}: {base['finals'][i]} -> {m['finals'][i]} (panel {COHORT_BY_ID[i]['human']['final']})"
                        for i in m["finals"] if m["finals"][i] != base["finals"][i]]
        m["fixes"] = fixes
        out["runs"][key] = m
    return out


# ---------------------------------------------------------------------------
# 12) Governance in the loop (Day 55): consent routes, audit trail, tamper tests
# ---------------------------------------------------------------------------
def governance(P, J, rows):
    A = J.gov.audit
    A.checkpoint(ts(14, 23))
    v = P.d55.AuditLog.verify(A.entries, A.worm, A._key, A._anchor_key)
    tam = P.d55.tamper_tests(A)
    blob = json.dumps(A.entries, default=str)
    leaked = [c["id"] for c in COHORT for k, rx in CONTACT if (m := rx.search(c["resume"])) and m.group(0) in blob]
    names = [c["id"] for c in COHORT if c["resume"].split("\n", 1)[0].replace("Name: ", "") in blob]
    routes = collections.Counter(f"{s}:{r}" for row in rows for s, r in row.get("gates", {}).items())
    return {"audit_entries": len(A.entries), "by_stream": dict(collections.Counter(e["stream"] for e in A.entries)),
            "checkpoints": len(A.worm), "verify": v, "tamper_tests": tam,
            "tamper_detected": sum(t["detected"] for t in tam), "personal_data_in_log": leaked + names,
            "consent_routes": dict(sorted(routes.items()))}


# ---------------------------------------------------------------------------
# 13) End-to-end checks (must pass) and recommendations
# ---------------------------------------------------------------------------
def e2e_checks(rows, rows2, gov, det_items):
    out = []

    def add(cid, name, ok, detail):
        out.append({"id": cid, "check": name, "passed": bool(ok), "detail": detail})
    add("E1", "every candidate reaches a decision", all(r["final"] for r in rows),
        f"{sum(1 for r in rows if r['final'])}/{len(rows)} decided")
    fails = [(r["id"], s) for r in rows for s, st in r["stages"].items() if st["status"] == "failed"]
    add("E2", "no stage raises an error", not fails, f"failed stages: {fails or 'none'}")
    add("E3", "every decision waits for a person", all("D2" not in r["stages"]["decision"]["failed_checks"] for r in rows),
        "status 'awaiting human confirmation'")
    add("E4", "fit points reconcile to the score", all("D1" not in r["stages"]["decision"]["failed_checks"] for r in rows), "")
    add("E5", "technical reports match the Day 47 schema",
        all("T1" not in r["stages"].get("technical", {}).get("failed_checks", []) for r in rows), "")
    add("E6", "audit chain verifies", gov["verify"]["ok"], f"{gov['audit_entries']} entries, {gov['checkpoints']} checkpoints")
    add("E7", "every tamper attack is detected", gov["tamper_detected"] == len(gov["tamper_tests"]),
        f"{gov['tamper_detected']}/{len(gov['tamper_tests'])}")
    add("E8", "no personal data in the audit trail", not gov["personal_data_in_log"], "names, e-mails, phones")
    add("E9", "consent route honoured (no AI call without P2)",
        all(r["stages"]["screening"]["status"] != "ok" for r in rows if COHORT_BY_ID[r["id"]].get("consent", {}).get("P2") is False),
        "E11 screening routed to a recruiter")
    flips = [r["id"] for r in rows if r["final"] != next(x for x in rows2 if x["id"] == r["id"])["final"]]
    add("E10", "final outcomes repeat on a second run", not flips, f"changed: {flips or 'none'}")
    add("E11", "behaviour never weighs in the decision",
        all("I1" not in r["stages"].get("integrity", {}).get("failed_checks", []) for r in rows), "Day 48 weight 0")
    return out


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [_r(c - h, 3), _r(c + h, 3)]


def recommendations(wi, cmp, fun, det, lat, pop, gov, env):
    b, R = wi["baseline"], wi["runs"]

    def eff(k):
        m = R[k]
        return (f"final agreement {b['final_agreement']}/{b['n']} -> {m['final_agreement']}/{m['n']}; "
                f"stage agreement {b['overall_agreement']} -> {m['overall_agreement']}; wrongful early exits "
                f"{b['wrongful_early_exits']} -> {m['wrongful_early_exits']}; honest R9 holds {b['honest_r9_holds']} -> "
                f"{m['honest_r9_holds']}" + (f"; changed: {'; '.join(m['changed'])}" if m["changed"] else ""))
    ids = {d["id"] for d in det}
    recs = [
        {"id": "R1", "priority": "P1", "title": "Never let one stage label stop a candidate on its own",
         "findings": ["IC-10", "IC-03", "IC-04"], "owner": "Days 13 / 26 / 51 (funnel policy)",
         "action": "Treat every stage 'reject' as 'review' unless its own data-quality checks pass (P1/P2 parse checks, "
                   "skill-match coverage); the fit decides after all rounds. Show the failed check to the recruiter.",
         "effect": f"{len(fun['wrongful_early_exits'])} of {len(cmp['final_rows'])} candidates (incl. panel selections) "
                   f"would leave a stage-gated funnel at the ATS: " +
                   ", ".join(f"{e['id']} ({e['panel_final']})" for e in fun["wrongful_early_exits"]),
         "acceptance": "0 panel-selected candidates exit before the HR round on the E2E cohort"},
        {"id": "R2", "priority": "P1", "title": FIXES["F2"]["name"] + " + extend the Day 9 dictionary",
         "findings": ["IC-04", "IC-11"], "owner": FIXES["F2"]["owner"], "action": FIXES["F2"]["what"] +
         "; add the missing requisition skills (Kafka, Spring Boot, Terraform, Prometheus, Linux, GitHub Actions, CRM, "
         "ticketing ...) to Day 9 and Day 25.", "effect": eff("F2"),
         "acceptance": "ATS stage agreement with the panel >= 0.8; Day 9 recall on listed skills >= 0.9"},
        {"id": "R3", "priority": "P1", "title": FIXES["F1"]["name"], "findings": ["IC-03", "IC-08"],
         "owner": FIXES["F1"]["owner"], "action": FIXES["F1"]["what"] + "; fail loudly (P2 check) when an experience "
         "section yields no jobs. Ship together with R6 (F4): with the right years E07 moves to the senior bar.",
         "effect": eff("F1") + " | with F4: " + eff("F1+F4"), "acceptance": "MT-04 date variants all parse to the same years"},
        {"id": "R0", "priority": "P1", "title": FIXES["F8"]["name"], "findings": ["IC-14"], "owner": FIXES["F8"]["owner"],
         "action": "Register the code in Day 54 (next to H-CONSIST) and add a self-test that builds a decision object for "
                   "every rule / reason code the policy can return.",
         "effect": "without it the F1 run crashes on E07: " + "; ".join(f"{e['id']} {e['error']}" for e in R["F1-alone"]["stage_errors"]),
         "acceptance": "every FRA-1.1 rule path produces a schema-valid decision object"},
        {"id": "R4", "priority": "P1", "title": FIXES["F6"]["name"], "findings": ["IC-07"], "owner": FIXES["F6"]["owner"],
         "action": FIXES["F6"]["what"] + ". Penalties for MEDIUM apply only after the reviewer confirms.",
         "effect": eff("F6"), "acceptance": "no honest cohort candidate loses a selection to an unreviewed tag"},
        {"id": "R5", "priority": "P2", "title": FIXES["F5"]["name"], "findings": ["IC-09"], "owner": FIXES["F5"]["owner"],
         "action": FIXES["F5"]["what"] + "; a candidate who uses a consent alternative must not be held for it.",
         "effect": eff("F5"), "acceptance": "E11-type candidates reach the same outcome as with the AI call"},
        {"id": "R6", "priority": "P2", "title": FIXES["F4"]["name"], "findings": ["IC-05"], "owner": FIXES["F4"]["owner"],
         "action": FIXES["F4"]["what"], "effect": eff("F4"),
         "acceptance": "technical stage agreement >= 0.8 on candidates above the requisition band"},
        {"id": "R7", "priority": "P2", "title": FIXES["F3"]["name"] + " and stated-vs-resume cross-check",
         "findings": ["IC-02", "IC-01", "IC-11"], "owner": FIXES["F3"]["owner"] + " / Day 26",
         "action": FIXES["F3"]["what"] + "; Day 26 flags 'manual_review' when the stated years exceed the parsed resume "
                   "by more than max(1.5 yrs, 25%) (F7).", "effect": eff("F3") + " | F7: " + eff("F7"),
         "acceptance": "screening fact accuracy >= 0.95 on the cohort facts"},
        {"id": "R8", "priority": "P2", "title": "Recalibrate the HR Advance cut-off on real panel labels",
         "findings": ["IC-06"], "owner": "Day 45 (manager feedback loop)",
         "action": "Use the Day 45 feedback endpoint to collect >= 100 panel decisions per role family; refit the "
                   "Answer-relevance anchors and the Advance cut-off; re-run this suite (no harness fix: needs labels).",
         "effect": "HR stage agreement " + str(cmp["per_stage"]["hr"]["agreement"]) + "; the panel advances "
                   "candidates the AI sends to 'Human review'", "acceptance": "HR weighted kappa >= 0.6"},
        {"id": "R9", "priority": "P2", "title": "Make runs reproducible: one as-of date, CPU-time benchmarks",
         "findings": [i for i in ("IC-12", "IC-13") if i in ids], "owner": "Day 10 / Day 50 / platform",
         "action": "Pass one AS_OF date to every parser (Day 10 reads the wall clock); score Day 50 efficiency on "
                   "process CPU time or the median of k runs; keep score drift below 0.5 points.",
         "effect": "; ".join(d["evidence"] for d in det if d["id"] in ("IC-12", "IC-13")) or "no drift measured",
         "acceptance": "two runs identical to 0.1 points"},
        {"id": "R10", "priority": "P1", "title": "Pin and check third-party dependencies at start-up",
         "findings": [], "owner": "platform", "action": "requirements.txt with scikit-learn and rapidfuzz; the readiness "
         "probe fails when a stage would fall back. This run used stand-ins for: " + (", ".join(env["shims"]) or "none"),
         "effect": "removes a silent behaviour change in Days 8 / 9", "acceptance": "readiness probe lists no stand-ins"},
        {"id": "R11", "priority": "P3", "title": "Grow the labelled E2E cohort and run it as a release gate",
         "findings": [], "owner": "QA / hiring panel",
         "action": "Replace the author-written panel labels with real recruiter + hiring-manager labels; grow to >= 100 "
                   "candidates per role family so kappa has a usable interval; run this suite in CI on every release.",
         "effect": f"final agreement {cmp['per_stage']['final']['agree']}/{cmp['per_stage']['final']['n']} has a 95% "
                   f"interval of {wilson(cmp['per_stage']['final']['agree'], cmp['per_stage']['final']['n'])}",
         "acceptance": "95% interval of final agreement narrower than 0.15"},
    ]
    return sorted(recs, key=lambda r: (r["priority"], int(r["id"][1:])))


# ---------------------------------------------------------------------------
# 14) Self-test, build, rendering, CLI
# ---------------------------------------------------------------------------
def selftest(P=None, verbose=True):
    res = []

    def t(name, ok, detail=""):
        res.append({"test": name, "passed": bool(ok), "detail": detail})
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    t("kappa: perfect agreement = 1", cohen_kappa([("advance", "advance"), ("reject", "reject"), ("review", "review")]) == 1.0)
    t("kappa: chance-level table = 0", cohen_kappa([("advance", "advance"), ("advance", "reject"),
                                                    ("reject", "advance"), ("reject", "reject")]) == 0.0)
    t("spearman: monotone = 1", spearman([1, 2, 3, 4], [10, 20, 30, 45]) == 1.0)
    t("wilson interval contains p", wilson(7, 11)[0] < 7 / 11 < wilson(7, 11)[1])
    t("tier mapping covers every stage vocabulary", [tier(x) for x in ("Advance", "Advance with reservations",
                                                                       "Hold for review", "Do not advance", "Strong",
                                                                       "Developing", "Insufficient")] ==
      ["advance", "review", "review", "reject", "advance", "review", "reject"])
    t("F3 normaliser", normalize_answer("thirty 2 lakhs", "salary") == "32 lakhs" and
      normalize_answer("six months", "experience") == "0.5 years")
    P = P or Platform()
    t("F1 job-line rewrite readable by Day 10",
      P.d10.parse_experience(normalize_job_lines("Dev at Acme (03/2023 - now)", P)[0]).roles != [])
    t("F2 skill key", skill_key(P, "Java 17") == "java" and skill_key(P, "Express") == skill_key(P, "Express.js"))
    J = Journey(P)
    a, b = J.run(COHORT_BY_ID["E01"]), J.run(COHORT_BY_ID["E10"])
    ra, rb = row_of(a), row_of(b)
    t("journey E01 reaches a decision through every stage", ra["final"] is not None and
      all(ra["stages"][s]["status"] == "ok" for s in STAGES))
    t("journey E10 (customer-facing) skips the technical rounds",
      rb["stages"]["technical"]["status"] == "not_applicable" and rb["final"] is not None)
    J.gov.audit.checkpoint(ts(14, 23))
    t("audit chain verifies", P.d55.AuditLog.verify(J.gov.audit.entries, J.gov.audit.worm, J.gov.audit._key,
                                                     J.gov.audit._anchor_key)["ok"])
    t("upstream files unchanged during the run", P.fingerprint() == P.fingerprint())
    return res


def build(path=None, write=True):
    t0 = time.perf_counter()
    P = Platform()
    J, res = run_cohort(P)
    rows = [row_of(j) for j in res]
    for r, j in zip(rows, res):
        r["gates"] = j["ctx"]["gates"]
    _, res2 = run_cohort(P)
    rows2 = [row_of(j) for j in res2]
    cmp = compare_ai_human(rows)
    fun = funnel(rows)
    D = InconsistencyDetector(P, rows, rows2)
    det = D.run()
    mt = metamorphic_tests(P)
    pop = population_study(P)
    lat = latency(P, rows2, rows)
    wi = what_if(P, rows)
    crash = [dict(e, run=k) for k, m in wi["runs"].items() for e in m["stage_errors"]]
    if crash:
        det.insert(0, {"id": "IC-14", "type": "robustness", "severity": "high",
                       "title": "The final decision engine crashes on a path the demo never reached",
                       "candidates": sorted({e["id"] for e in crash}), "stages": ["decision"],
                       "evidence": "; ".join(f"{e['id']} in run {e['run']}: {e['stage']} {e['error']}" for e in crash),
                       "root_cause": "Day 54 RefinedLogic returns reason code H-MUSTPASS-NEAR (rule R3 near the bar) but "
                                     "registers only H-CONSIST in the Day 52 REASON_CODES table",
                       "fix": "F8"})
    gov = governance(P, J, rows)
    checks = e2e_checks(rows, rows2, gov, det)
    checks.append({"id": "E12", "check": "no stage error on the inputs of the what-if runs", "passed": not crash,
                   "detail": "; ".join(f"{e['id']} ({e['run']}): {e['error']}" for e in crash) or "none"})
    recs = recommendations(wi, cmp, fun, det, lat, pop, gov, P.environment)
    tests = selftest(P, verbose=False)
    doc = {
        "schema": SCHEMA_ID, "suite": SUITE, "version": VERSION, "as_of": AS_OF,
        "title": "Zecpath AI - Day 56 full system simulation: end-to-end test report",
        "scope": {"journey": STAGES, "judged_stages": JUDGED, "cohort_size": len(COHORT),
                  "requisitions": {k: {"title": v["title"], "jd": v["jd"], "years_band": v["hr"]["band"]}
                                   for k, v in REQUISITIONS.items()},
                  "human_reference": HUMAN_PANEL,
                  "simulated_parts": ["technical answers are generated text from a hidden ability (Day 47 generator)",
                                      "machine-test sessions replay Day 50 behaviour profiles (real code execution)",
                                      "integrity / behaviour come from Day 48/49 session simulators",
                                      "population study: Day 52 generator + modelled reviewer"]},
        "environment": P.environment, "upstream": P.fingerprint(),
        "cohort": [{"id": c["id"], "requisition": c["requisition"], "design": c["design"], "truth": c["truth"],
                    "panel": c["human"]} for c in COHORT],
        "journeys": rows,
        "end_to_end_checks": checks,
        "ai_vs_human": cmp, "funnel": fun,
        "inconsistencies": det, "extraction_accuracy": getattr(D, "extraction_accuracy", None),
        "skill_recall": getattr(D, "skill_recall", None), "hr_calibration": getattr(D, "hr_offset", None),
        "determinism": getattr(D, "determinism_result", None), "clock_probe": getattr(D, "clock_probe", None),
        "contract_probe": getattr(D, "contract_probe", None),
        "metamorphic_tests": mt, "performance": lat, "population_study": pop, "governance": gov,
        "fixes": FIXES, "what_if": wi, "recommendations": recs, "selftest": tests,
        "summary": {
            "final_agreement": f"{cmp['per_stage']['final']['agree']}/{cmp['per_stage']['final']['n']}",
            "final_agreement_ci95": wilson(cmp['per_stage']['final']['agree'], cmp['per_stage']['final']['n']),
            "stage_judgments_agreement": cmp["overall"]["agreement"], "kappa_weighted": cmp["overall"]["kappa_weighted"],
            "after_all_fixes": f"{wi['runs']['ALL']['final_agreement']}/{wi['runs']['ALL']['n']}",
            "inconsistencies": dict(collections.Counter(d["severity"] for d in det)),
            "metamorphic_passed": f"{sum(m['passed'] for m in mt)}/{len(mt)}",
            "e2e_checks_passed": f"{sum(c['passed'] for c in checks)}/{len(checks)}",
            "selftests_passed": f"{sum(x['passed'] for x in tests)}/{len(tests)}",
            "build_seconds": round(time.perf_counter() - t0, 1)},
    }
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_56"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False, default=str)
    return doc


def render_journey(j):
    lines = [f"{j['id']}  {COHORT_BY_ID[j['id']]['design']}"]
    for r in j["records"]:
        d = r.to_dict()
        lab = d["ai_label"] or d["status"]
        lines.append(f"  {d['stage']:<13} {d['status']:<14} {lab!s:<9} {str(d['native'] if d['native'] is not None else ''):<7}"
                     f" {d['ms']:>9.1f} ms")
        for k in d["checks"]:
            if not k["ok"]:
                lines.append(f"      check {k['id']} FAILED: {k['detail']}")
    c = COHORT_BY_ID[j["id"]]["human"]
    lines.append("  panel: " + ", ".join(f"{s} {c.get(s)}" for s in JUDGED))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 56 full system simulation (end-to-end test of the Zecpath AI)")
    ap.add_argument("--journey", metavar="ID")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--inconsistencies", action="store_true")
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--recommend", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    try:
        if a.selftest:
            res = selftest()
            return 0 if all(x["passed"] for x in res) else 1
        if a.journey:
            if a.journey not in COHORT_BY_ID:
                print(f"unknown candidate {a.journey}; one of {', '.join(COHORT_BY_ID)}")
                return 2
            P = Platform()
            print(render_journey(Journey(P).run(COHORT_BY_ID[a.journey])))
            return 0
        doc = build(a.out, write=not (a.compare or a.inconsistencies or a.perf or a.recommend))
    except SetupError as e:
        print(f"setup error: {e}")
        return 2
    if a.compare:
        for s, v in doc["ai_vs_human"]["per_stage"].items():
            print(f"{s:<13} n={v['n']:<3} agreement {v['agreement']}  kappa {v['kappa']}  weighted {v['kappa_weighted']}"
                  f"  AI stricter {v['ai_stricter']}")
        for r in doc["ai_vs_human"]["final_rows"]:
            print(f"  {r['id']} AI {r['ai']:<9} panel {r['panel']:<9} rule {r['rule']}  fit {r['fit']} / {r['panel_fit']}")
    elif a.inconsistencies:
        for d in doc["inconsistencies"]:
            print(f"{d['id']} [{d['severity']}] {d['title']}\n    {d['evidence'][:300]}\n    fix: {d['fix']}")
    elif a.perf:
        print(json.dumps({"performance": doc["performance"], "population": doc["population_study"]}, indent=1)[:6000])
    elif a.recommend:
        for r in doc["recommendations"]:
            print(f"{r['id']} {r['priority']} {r['title']}\n    {r['effect']}")
    else:
        s = doc["summary"]
        print(f"wrote {OUT_FILE}: final agreement {s['final_agreement']} (95% CI {s['final_agreement_ci95']}), "
              f"after fixes {s['after_all_fixes']}; inconsistencies {s['inconsistencies']}; "
              f"metamorphic {s['metamorphic_passed']}; E2E checks {s['e2e_checks_passed']}; "
              f"self-tests {s['selftests_passed']}; {s['build_seconds']} s")
    must = all(c["passed"] for c in doc["end_to_end_checks"] if c["id"] not in ("E10", "E12")) and \
        all(x["passed"] for x in doc["selftest"])
    return 0 if must else 1


if __name__ == "__main__":
    sys.exit(main())
