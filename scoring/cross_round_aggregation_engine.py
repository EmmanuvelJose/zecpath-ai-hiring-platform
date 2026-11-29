"""
Day 51 - Cross-Round Aggregation Engine
=======================================
Zecpath AI Recruitment Platform: combines every evaluation stage into one unified hiring intelligence
score. Five rounds feed it - ATS resume match (Day 13), AI screening call (Day 26), HR interview (Day 45),
technical interview (Day 47) and machine test (Day 50). Nothing here rejects a candidate: the Hiring Fit
Score is advisory and a person decides.

One file covers the three Day 51 deliverables:

  1) Hiring fit calculator           -> HiringFitCalculator.calculate(), .what_if(), CLI --calc
       Takes native round scores (any subset), normalizes them, applies the role weight profile and
       returns the Hiring Fit Score (%) with a 90% interval, band, gates and a points table. what_if()
       inverts the anchors: the native score a pending round needs for the candidate to reach a band.
  2) Cross-round aggregation engine  -> ROUNDS, WEIGHT_PROFILES, BAND_SHIFTS, adapters, CrossRoundAggregator
       Round adapters turn each day's own output into a RoundResult. Normalization is bar-anchored: every
       round maps its own decision thresholds onto one scale (50 = the round's minimum bar, 70 = its
       advance bar); the technical round is scored relative to the candidate's experience band. Weights
       come from the role and are shifted by experience band; missing rounds are re-normalized and
       reported as coverage; gates G1-G4 (integrity hold, must-pass cap, evidence conflict, provisional)
       are applied after the weighted sum and always named.
  3) Unified candidate score object  -> UNIFIED_SCHEMA, CrossRoundAggregator.aggregate(), render_text()
       One JSON object per candidate and requisition: every round's native score, normalized score,
       configured and applied weight, points, confidence and source report id; the fit, interval, band,
       gates, consistency checks, explanation lines, advisory decision and an audit block whose points
       reconcile to the score.

Evidence: Day 13 and Day 26 are loaded by path and really run on the five Day 46 demo candidates
(resume vs requisition, screening answers in the Day 25 shape); Day 45 HR scorecards, Day 47 technical
reports and Day 50 machine-test round objects are read from their JSON outputs. A seeded calibration
population (simulated, labelled as such) checks normalization, weight sensitivity and the provisional
intervals.

Usage
-----
  python cross_round_aggregation_engine.py                  # build -> unified_candidate_scores.json
  python cross_round_aggregation_engine.py --candidate T02  # unified score card
  python cross_round_aggregation_engine.py --timeline T03   # fit after each round
  python cross_round_aggregation_engine.py --calc java_backend senior ats=81 screening=70 hr=60.5 technical=-1.4 machine_test=60
  python cross_round_aggregation_engine.py --weights | --validate | --selftest

Exit codes: 0 success, 1 a self-test or validation check failed, 2 setup error. Pure standard library.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys

VERSION = "1.0.0"
OUT_FILE = "unified_candidate_scores.json"
SCHEMA_ID = "zecpath/unified-candidate-score/1.0"
MODEL_VERSION = "HFS-1.0"
AS_OF = "2026-10-04"

SRC = {
    "day13": ("ats_engine", "ats_scoring_engine.py"),
    "day26": ("screening_ai", "screening_scoring_engine.py"),
    "day45": ("data", "interview_ai_data", "day_45", "hr_interview_demo_handover.json"),
    "day46": ("interview_ai", "technical_interview_blueprint.py"),
    "day47": ("data", "interview_ai_data", "day_47", "technical_evaluation_reports.json"),
    "day50": ("data", "interview_ai_data", "day_50", "machine_test_scoring_model.json"),
}


class SetupError(RuntimeError):
    pass


def _sha(text, n=16):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *SRC["day50"])):
            return c
    raise SetupError("Day 50 machine_test_scoring_model.json not found (expected under 'data/interview_ai_data/day_50/')")


def _load_py(key, root):
    path = os.path.join(root, *SRC[key])
    if not os.path.isfile(path):
        raise SetupError(f"{key}: {path} not found")
    folder = os.path.dirname(path)
    if folder not in sys.path:                      # Day 26 imports its sibling modules
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location(f"zecpath_{key}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"zecpath_{key}"] = mod
    spec.loader.exec_module(mod)
    return mod


class Sources:
    """Every earlier-day input, loaded once, with a fingerprint so the JSON says what it was built from."""

    def __init__(self):
        self.root = _find_root()
        self.d13 = _load_py("day13", self.root)
        self.d26 = _load_py("day26", self.root)
        self.d46 = _load_py("day46", self.root)
        self.data = {}
        for key in ("day45", "day47", "day50"):
            path = os.path.join(self.root, *SRC[key])
            if not os.path.isfile(path):
                raise SetupError(f"{key}: {path} not found - run that day's engine first")
            with open(path, encoding="utf-8") as f:
                self.data[key] = json.load(f)

    def fingerprint(self):
        out = {}
        for key, parts in SRC.items():
            with open(os.path.join(self.root, *parts), "rb") as f:
                out[key] = {"file": "/".join(parts), "sha256_16": hashlib.sha256(f.read()).hexdigest()[:16]}
        return out


# ---------------------------------------------------------------------------
# 1) Rounds and bar-anchored normalization
# ---------------------------------------------------------------------------
# Normalized round score (NRS) 0-100 means the same thing for every round:
#   50 = the round's own minimum bar (below it the round would reject / hold)
#   70 = the round's own advance bar
#   85+ = clearly above the advance bar
# Each round maps its native scale onto that with a piecewise-linear anchor table built from the
# thresholds the round itself uses, so no round is re-judged here.
ROUNDS = {
    "ats": {"name": "ATS resume match", "day": 13, "native": "Day 13 ATS score 0-100",
            "anchors": [(0, 0), (52, 50), (72, 70), (100, 100)],
            "anchor_source": "Day 32 ATS decision engine: review 52, advance 72",
            "kind": "claimed", "order": 1},
    "screening": {"name": "AI screening call", "day": 26, "native": "Day 26 overall score 0-100",
                  "anchors": [(0, 0), (50, 50), (75, 70), (100, 100)],
                  "anchor_source": "Day 26 recommendation thresholds: hold 50, advance 75",
                  "kind": "stated", "order": 2},
    "hr": {"name": "HR interview", "day": 45, "native": "Day 45 HR score 0-100",
           "anchors": [(0, 0), (55, 50), (70, 70), (100, 100)],
           "anchor_source": "Day 45 scorecard: review at 55, advance at 70",
           "kind": "demonstrated", "order": 3},
    "technical": {"name": "Technical interview", "day": 47,
                  "native": "Day 47 demonstrated level minus the band bar (levels)",
                  "anchors": [(-3.0, 0), (-1.0, 50), (-0.25, 70), (0.5, 85), (1.5, 100)],
                  "anchor_source": "Day 47 fit cuts: developing -1.0, meets -0.25, exceeds +0.5",
                  "kind": "demonstrated", "order": 4},
    "machine_test": {"name": "Machine test", "day": 50, "native": "Day 50 session score 0-100",
                     "anchors": [(0, 0), (45, 50), (65, 70), (80, 85), (100, 100)],
                     "anchor_source": "Day 50 bands: Developing 45, Proficient 65, Strong 80",
                     "kind": "demonstrated", "order": 5},
}
ROUND_IDS = sorted(ROUNDS, key=lambda r: ROUNDS[r]["order"])


def normalize(rid, native):
    """Native round score -> NRS 0-100 through the round's anchor table (clamped at both ends)."""
    pts = ROUNDS[rid]["anchors"]
    if native <= pts[0][0]:
        return float(pts[0][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if native <= x1:
            return round(y0 + (y1 - y0) * (native - x0) / (x1 - x0), 1)
    return float(pts[-1][1])


def denormalize(rid, nrs):
    """Inverse of normalize(): the native score that gives this NRS."""
    pts = ROUNDS[rid]["anchors"]
    nrs = min(max(nrs, pts[0][1]), pts[-1][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if nrs <= y1:
            return round(x0 + (x1 - x0) * (nrs - y0) / (y1 - y0), 2)
    return pts[-1][0]


# ---------------------------------------------------------------------------
# 2) Weightage per role
# ---------------------------------------------------------------------------
# Principles (checked by the self-test): weights sum to 1; no round above 0.45; for technical roles the
# demonstrated rounds (HR + technical + machine test) carry at least 0.70 and paper rounds (ATS + screening)
# at most 0.30; a weight of 0 means "not part of this role's process", which is not the same as missing.
WEIGHT_PROFILES = {
    "mern_fullstack": {"ats": 0.10, "screening": 0.10, "hr": 0.15, "technical": 0.35, "machine_test": 0.30},
    "java_backend": {"ats": 0.10, "screening": 0.10, "hr": 0.15, "technical": 0.40, "machine_test": 0.25},
    "devops_engineer": {"ats": 0.10, "screening": 0.10, "hr": 0.15, "technical": 0.30, "machine_test": 0.35},
    "data_analyst": {"ats": 0.10, "screening": 0.10, "hr": 0.20, "technical": 0.30, "machine_test": 0.30},
    "frontend_react": {"ats": 0.10, "screening": 0.10, "hr": 0.15, "technical": 0.30, "machine_test": 0.35},
    "customer_success": {"ats": 0.20, "screening": 0.35, "hr": 0.45, "technical": 0.0, "machine_test": 0.0},
    "default": {"ats": 0.15, "screening": 0.15, "hr": 0.20, "technical": 0.25, "machine_test": 0.25},
}
PROFILE_WHY = {
    "mern_fullstack": "full-stack work is split between design talk and building: interview and work sample close",
    "java_backend": "service design and concurrency show best in the interview (system design for seniors)",
    "devops_engineer": "pipelines and config files are hands-on: the file / debugging tasks carry most",
    "data_analyst": "stakeholder communication matters more: HR 0.20; analysis split interview / file task",
    "frontend_react": "UI work is judged on built code: machine test leads",
    "customer_success": "no technical rounds; conversation quality (screening + HR) carries 0.80",
    "default": "unknown role: balanced profile, a recruiter should pick a role",
}
MUST_PASS = {"customer_success": ["hr"]}            # every other role: technical + machine_test
DEFAULT_MUST_PASS = ["technical", "machine_test"]
# Experience-band shift (moves weight between two rounds, sum unchanged, only when both rounds apply):
# a junior resume is thin, so weight moves from ATS to the work sample; a senior is hired for design
# judgement, so weight moves from the machine test to the technical interview.
BAND_SHIFTS = {"junior": [("ats", "machine_test", 0.05)], "mid": [],
               "senior": [("machine_test", "technical", 0.05)]}


def weights_for(role, band):
    base = dict(WEIGHT_PROFILES.get(role, WEIGHT_PROFILES["default"]))
    trace = [f"profile '{role if role in WEIGHT_PROFILES else 'default'}'"]
    for src, dst, amt in BAND_SHIFTS.get(band, []):
        if base[src] > 0 and base[dst] > 0:
            base[src] = round(base[src] - amt, 4)
            base[dst] = round(base[dst] + amt, 4)
            trace.append(f"{band} band: {src} -{amt} -> {dst} +{amt}")
    return base, trace


def must_pass_for(role):
    return MUST_PASS.get(role, DEFAULT_MUST_PASS)


# ---------------------------------------------------------------------------
# 3) Unified score rules: fit bands, gates, uncertainty
# ---------------------------------------------------------------------------
FIT_BANDS = [(80.0, "Strong fit"), (70.0, "Good fit"), (60.0, "Moderate fit"), (50.0, "Weak fit"),
             (0.0, "Not a fit")]
ADVICE = {"Strong fit": "Proceed to offer discussion", "Good fit": "Proceed to offer discussion",
          "Moderate fit": "Panel review before any offer", "Weak fit": "Do not proceed unless the panel disagrees",
          "Not a fit": "Do not proceed unless the panel disagrees"}
MUST_PASS_CAP = 59.9          # G2: a must-pass round below its minimum bar caps the fit below Moderate
CONFLICT_SPREAD = 30.0        # informational: wide NRS spread across completed rounds
CLAIM_GAP = 15.0              # G3: claimed (ATS + screening) minus demonstrated mean, in NRS
MIN_COVERAGE = 0.70           # G4: below this share of the weight the fit is provisional
PENDING_SD = 10.0             # NRS sd of a round not taken yet (checked on the calibration population)
Z90 = 1.645
GATES = {
    "G1": "integrity hold: an integrity finding from any round puts the recommendation on hold (score kept)",
    "G2": f"must-pass round below its minimum bar (NRS < 50): fit capped at {MUST_PASS_CAP}",
    "G3": "evidence conflict: demonstrated rounds straddle the bars (one >= 70, another < 50) or the claimed "
          f"rounds exceed the demonstrated ones by >= {CLAIM_GAP:.0f} NRS -> a person reviews first",
    "G4": f"provisional: completed rounds carry < {MIN_COVERAGE:.0%} of the weight -> no final band",
}


def fit_band(score):
    return next(b for t, b in FIT_BANDS if score >= t)


def slope_at(rid, native):
    """Local d(NRS)/d(native), used to carry a round's native uncertainty onto the NRS scale."""
    eps = 0.01 if rid == "technical" else 0.5
    return abs(normalize(rid, native + eps) - normalize(rid, native - eps)) / (2 * eps)


class RoundResult:
    """One round in the shape the aggregator needs, whatever the round produced natively."""

    def __init__(self, rid, native, sd, confidence, native_label, recommendation, evidence, source,
                 flags=None, integrity=None, display=None):
        self.rid, self.native, self.confidence = rid, native, confidence
        self.nrs = normalize(rid, native)
        self.sd = round(sd, 2)
        self.native_label, self.recommendation = native_label, recommendation
        self.evidence, self.source = evidence, source
        self.flags, self.integrity = flags or [], integrity or []
        self.display = display if display is not None else native

    def to_dict(self):
        return {"round": self.rid, "name": ROUNDS[self.rid]["name"], "status": "completed",
                "native": {"score": self.display, "scale": ROUNDS[self.rid]["native"], "label": self.native_label,
                           "recommendation": self.recommendation},
                "normalized": self.nrs, "sd": self.sd, "confidence": self.confidence,
                "flags": self.flags, "integrity": self.integrity, "evidence": self.evidence, "source": self.source}


# ---------------------------------------------------------------------------
# 4) Round adapters (each day's own output -> RoundResult)
# ---------------------------------------------------------------------------
REQUISITIONS = {      # Day 46 demo requisitions plus the Day 45 customer-success one
    "REQ-T01": {"min_years": 1.0, "education": None},
    "REQ-T02": {"min_years": 5.0, "education": None},
    "REQ-T03": {"min_years": 3.0, "education": None},
    "REQ-DA-01": {"min_years": 2.0, "education": None},
    "REQ-T05": {"min_years": 0.0, "education": None},
    "REQ-CS-02": {"min_years": 0.0, "education": None, "title": "Customer Success Associate",
                  "jd": "customer support, CRM, communication, ticketing, empathy, English"},
}
ATS_ROLE = {"mern_fullstack": "software_engineer", "java_backend": "software_engineer",
            "devops_engineer": "software_engineer", "frontend_react": "software_engineer",
            "data_analyst": "data_scientist", "customer_success": "sales_executive"}


def ats_round(src, cand):
    """Day 13 ATSScoringEngine on the candidate's resume and the requisition (a real run)."""
    d13 = src.d13
    req = REQUISITIONS[cand["requisition"]]
    skills_line = next((ln for ln in cand["resume"].splitlines() if ln.lower().startswith("skills:")), "")
    cskills = [s.strip() for s in skills_line.split(":", 1)[-1].split(",") if s.strip()]
    rskills = [s.strip() for s in cand["jd"].split(",") if s.strip()]
    prof = d13.CandidateProfile(name=cand["id"], candidate_skills=cskills, required_skills=rskills,
                                years_experience=cand["years"], years_experience_required=req["min_years"],
                                education_level=None, education_level_required=req["education"],
                                resume_text=cand["resume"], job_description_text=cand["title"] + " " + cand["jd"])
    res = d13.ATSScoringEngine(d13.WeightRegistry()).score(prof, ATS_ROLE.get(cand["role"], "default"))
    sd = 7.0 + 2.0 * len(res.missing_params)          # resume claims are unverified; missing fields widen it
    matched = sorted({s.lower() for s in rskills} & {s.lower() for s in cskills})
    ev = [f"skills matched {len(matched)}/{len(rskills)}: {', '.join(matched) or 'none'}",
          f"sub-scores: " + ", ".join(f"{k} {v}" for k, v in res.raw_scores.items() if v is not None),
          "missing (weight re-normalized by Day 13): " + (", ".join(res.missing_params) or "none")]
    rec = "advance" if res.final_score >= 72 else "review" if res.final_score >= 52 else "reject"
    return RoundResult("ats", res.final_score, sd * slope_at("ats", res.final_score), "medium",
                       f"{res.final_score}/100 ({ATS_ROLE.get(cand['role'], 'default')} weights)", rec, ev,
                       {"day": 13, "ref": f"ATS-{cand['id']}"})


# Screening answers in the Day 25 UnderstoodAnswer shape (what the screening call extracted).
SCREENING_QUESTIONS = {"Q001": ("general", 2), "Q030": ("skills", 4), "Q020": ("experience", 5),
                       "Q021": ("experience", 5), "Q041": ("availability", 4), "Q051": ("salary", 5)}
EXPERIENCE_SCOPE = {"Q020": "total", "Q021": "skill_specific"}


def _ans(qid, text, entities, intent="direct_answer", completeness="complete", topic=1.0, vague=None):
    return {"question_id": qid, "category": SCREENING_QUESTIONS[qid][0], "intent": intent,
            "completeness": completeness, "cleaned_text": text, "entities": entities, "topic_score": topic,
            "vagueness_flags": vague or []}


def _hedge(qid, text):
    return _ans(qid, text, {}, intent="vague", topic=0.5, vague=["hedging_language_or_too_short"])


SCREENING_CALLS = {
    "T01": [_ans("Q001", "I'm a junior web developer at Pixel Labs.", {}),
            _ans("Q030", "React, Node, Express and MongoDB every day.", {"skills": ["react", "node.js", "mongodb"]}),
            _ans("Q020", "About two years including my internship.", {"years": 2.0, "role": "web developer"}),
            _ans("Q021", "React for about a year and a half.", {"years": 1.5}),
            _ans("Q041", "Yes, I can relocate; notice is thirty days.",
                 {"willing_to_relocate": True, "notice_period_days": 30}),
            _ans("Q051", "Six lakhs per annum.", {"amount": 600000, "currency": "INR", "period": "annual"})],
    "T02": [_ans("Q001", "Java engineer at Kite Systems.", {}),
            _ans("Q030", "Java, Spring Boot, Kafka, Postgres.", {"skills": ["java", "spring boot", "kafka"]}),
            _ans("Q020", "Seven and a half years in total.", {"years": 7.5, "role": "java developer"}),
            _ans("Q021", "Kafka for about nine years.", {"years": 9.0}),
            _ans("Q041", "Relocation is fine, sixty days notice.",
                 {"willing_to_relocate": True, "notice_period_days": 60}),
            _hedge("Q051", "Depends on the offer, maybe around twenty-something.")],
    "T03": [_ans("Q001", "DevOps engineer at CloudNine.", {}),
            _ans("Q030", "Kubernetes, Terraform, AWS, Prometheus.", {"skills": ["kubernetes", "terraform", "aws"]}),
            _ans("Q020", "Six years, three as a sysadmin.", {"years": 6.0, "role": "devops engineer"}),
            _ans("Q021", "Kubernetes for about three years.", {"years": 3.0}),
            _ans("Q041", "Yes, and I can join in thirty days.",
                 {"willing_to_relocate": True, "notice_period_days": 30}),
            _ans("Q051", "Eighteen lakhs, negotiable.", {"amount": 1800000, "currency": "INR", "negotiable": True})],
    "T04": [_ans("Q001", "Data analyst at ShopSmart, previously in sales.", {}),
            _ans("Q030", "SQL, Python with pandas, Power BI.", {"skills": ["sql", "python", "power bi"]}),
            _ans("Q020", "Nearly ten years, the last four in analytics.", {"years": 9.7, "role": "data analyst"}),
            _ans("Q021", "SQL for about four years.", {"years": 3.75}),
            _ans("Q041", "I'd rather not relocate.", {"willing_to_relocate": False}, completeness="partial"),
            _ans("Q051", "Twelve lakhs a year.", {"amount": 1200000, "currency": "INR", "period": "annual"})],
    "T05": [_ans("Q001", "I just finished a frontend internship.", {}),
            _ans("Q030", "React and TypeScript.", {"skills": ["react", "typescript"]}),
            _ans("Q020", "Six months.", {"years": 0.5}, completeness="partial"),
            _ans("Q021", "React for six months.", {"years": 0.5}),
            _ans("Q041", "Yes, immediately.", {"willing_to_relocate": True, "notice_period_days": 0}),
            _hedge("Q051", "Whatever is standard, I guess.")],
    "C01": [_ans("Q001", "Final-year graduate, I volunteer at a help desk.", {}),
            _ans("Q030", "Customer support, CRM basics, English and Malayalam.", {"skills": ["crm", "communication"]}),
            _ans("Q020", "No full-time experience yet.", {"years": 0.0}),
            _ans("Q021", "Help desk volunteering for one year.", {"years": 1.0}),
            _ans("Q041", "Yes, I can relocate and join now.", {"willing_to_relocate": True, "notice_period_days": 0}),
            _ans("Q051", "Three and a half lakhs.", {"amount": 350000, "currency": "INR"})],
    "C02": [_ans("Q001", "I am a fresher.", {}),
            _hedge("Q030", "Communication, I think."),
            _ans("Q020", "None.", {"years": 0.0}, completeness="partial"),
            _hedge("Q021", "Not really."),
            _ans("Q041", "Maybe, depends.", {}, intent="vague", completeness="partial", topic=0.5),
            _hedge("Q051", "Not sure.")],
}


def screening_round(src, cand):
    """Day 26 screening scoring engine on the call's understood answers (a real run)."""
    d26 = src.d26
    answers = SCREENING_CALLS[cand["id"]]
    bds = [d26.score_question(a, SCREENING_QUESTIONS[a["question_id"]][1]) for a in answers]
    adj = d26.detect_cross_question_inconsistencies(answers, {b.question_id: b for b in bds}, EXPERIENCE_SCOPE)
    fs = d26.aggregate_final_score(cand["id"], cand["requisition"], f"SCR-{cand['id']}", bds, adj)
    review = list(fs.questions_requiring_review)
    sd = 5.0 + 2.0 * len(review)
    ev = [f"{len(bds)} questions, importance-weighted; categories " +
          ", ".join(f"{k} {v}" for k, v in fs.category_scores.items())]
    ev += [f"inconsistency {a.question_ids}: {a.issue}" for a in adj]
    flags = [f"screening review: {', '.join(review)}"] if review else []
    return RoundResult("screening", fs.overall_score, sd * slope_at("screening", fs.overall_score),
                       "medium" if review else "high", f"{fs.overall_score}/100", fs.recommendation, ev,
                       {"day": 26, "ref": fs.session_id}, flags=flags)


def hr_round(src, session):
    """Day 45 manager scorecard (HR score, 90% range, decision, integrity check)."""
    sc = src.data["day45"]["demo_results"]["candidates"][session]["scorecard"]
    v = sc["score"]["value"]
    lo, hi = sc["score"]["range_90"]
    sd = (normalize("hr", hi) - normalize("hr", lo)) / (2 * Z90)
    integ = [] if sc["integrity"]["passed"] else [f"HR integrity check failed: {sc['integrity']['failed']}"]
    ev = [f"{p['label']} {p['score']} x {p['weight']}" for p in sc["parameters"]]
    ev.append(f"90% range {lo}-{hi}; weight profile {sc['score']['weight_profile']}; mode {sc['mode']}")
    flags = [f"recycled answers: {len(sc['recycled_answers'])}"] if sc["recycled_answers"] else []
    if sc["mode"] != "full":
        flags.append(f"HR mode '{sc['mode']}': delivery not analysed (Day 45 re-weights to content only)")
    return RoundResult("hr", v, sd, "high" if hi - lo <= 12 else "medium", f"{v}/100 ({sc['score']['band']})",
                       sc["decision"]["recommendation"], ev, {"day": 45, "ref": sc["interview_id"], "session": session},
                       flags=flags, integrity=integ)


def technical_round(src, cid):
    """Day 47 technical evaluation report. Normalized on (demonstrated level - band bar), not on the
    absolute technical score, which grows with the level asked and would favour seniors."""
    rep = next(r["report"] for r in src.data["day47"]["demo_reports"] if r["id"] == cid)
    s, c = rep["summary"], rep["candidate"]
    delta = round(s["demonstrated_level"] - c["band_bar"], 2)
    lo, hi = s["interval80"]
    sd = (normalize("technical", hi - c["band_bar"]) - normalize("technical", lo - c["band_bar"])) / (2 * 1.2816)
    integ = [f for f in rep["flags"] if f.startswith("integrity_high")]
    notes = [f for f in rep["flags"] if f.startswith("integrity_low")]
    ev = [f"demonstrated L{s['demonstrated_level']} vs {c['band']} bar L{c['band_bar']} ({delta:+.2f}, "
          f"{s['band_fit']}); 80% interval L{lo}-L{hi}",
          f"absolute technical score {s['technical_score']}/100 (not used for the fit: depends on the band)",
          "parameters: " + ", ".join(f"{k} {v['points']}/4" for k, v in rep["parameters"].items())]
    flags = [f for f in rep["flags"] if not f.startswith("integrity")] + [f"note: {n}" for n in notes]
    return RoundResult("technical", delta, sd, s["confidence"], f"L{s['demonstrated_level']} vs bar "
                       f"L{c['band_bar']} ({s['band_fit']}); absolute {s['technical_score']}/100",
                       s["recommendation"], ev, {"day": 47, "ref": rep["report_id"]}, flags=flags,
                       integrity=integ, display=delta)


MT_SD = {"high": 3.0, "medium": 5.0, "low": 8.0}


def machine_round(src, cid):
    """Day 50 round object (session score, band, confidence, integrity items handed to Day 49)."""
    rep = next(c["report"] for c in src.data["day50"]["demo_candidates"] if c["candidate"] == cid)
    ro, sm = rep["round_object"], rep["summary"]
    sd = MT_SD[ro["confidence"]] * slope_at("machine_test", ro["score"])
    items = ro["evidence"]["integrity_items"]
    integ = [f"machine test: {items} integrity items handed to Day 49 ({', '.join(sm['confidence_issues'])})"] \
        if items >= 3 else []
    flags = [f"session caps {', '.join(sm['session_caps'])} (raw {sm['raw_score']})"] if sm["session_caps"] else []
    if 0 < items < 3:
        flags.append(f"{items} integrity item(s) below the hold threshold")
    ev = ["components: " + ", ".join(f"{k} {v}" for k, v in ro["components"].items()),
          "tasks: " + ", ".join(f"{k} {v}" for k, v in ro["task_scores"].items()),
          f"{ro['evidence']['tests_executed']} tests executed, {ro['evidence']['runs']} runs"]
    return RoundResult("machine_test", ro["score"], sd, ro["confidence"], f"{ro['score']}/100 ({ro['band']})",
                       ro["band"], ev, {"day": 50, "ref": ro["report_id"]}, flags=flags, integrity=integ)


# ---------------------------------------------------------------------------
# 5) Demo dossiers: who sat which round
# ---------------------------------------------------------------------------
# T01-T05 are the Day 46 demo candidates (Day 47 + Day 50 reports exist for them). The Day 45 HR demo ran
# on its own sessions D01-D08, so each T is paired with the closest HR session as a stand-in, as Day 50
# paired T01-T05 with its profiles K1-K8. C01/C02 apply to the Day 45 customer-success requisition.
HR_STAND_IN = {"T01": "D02", "T02": "D03", "T03": "D01", "T04": "D04", "T05": "D08", "C01": "D05", "C02": "D06"}
CS_CANDIDATES = [
    {"id": "C01", "requisition": "REQ-CS-02", "role": "customer_success", "band": "junior", "years": 0.0,
     "resume": "Education\nB.Com, 2026\nVolunteer, Campus Help Desk | 2025 - 2026\n"
               "Skills: customer support, CRM, communication, English, Malayalam, ticketing"},
    {"id": "C02", "requisition": "REQ-CS-02", "role": "customer_success", "band": "junior", "years": 0.0,
     "resume": "Education\nB.A., 2026\nSkills: communication, MS Office"},
]


def build_dossiers(src):
    d46 = src.d46
    reqs = {r[0]: r for r in d46.DEMO_REQUISITIONS}
    tech = {r["id"]: r["report"]["candidate"] for r in src.data["day47"]["demo_reports"]}
    out = []
    for c in d46.DEMO_CANDIDATES:
        t = tech[c["id"]]
        _, title, jd = reqs[c["requisition"]]
        out.append({"id": c["id"], "requisition": c["requisition"], "title": title, "jd": jd, "role": t["role"],
                    "band": t["band"], "years": t["relevant_years"], "resume": c["resume"], "shows": c["shows"],
                    "rounds": ROUND_IDS[:]})
    for c in CS_CANDIDATES:
        r = REQUISITIONS[c["requisition"]]
        out.append(dict(c, title=r["title"], jd=r["jd"], shows="customer-facing role: no technical rounds",
                        rounds=["ats", "screening", "hr"]))
    return out


def collect_rounds(src, cand):
    fn = {"ats": lambda: ats_round(src, cand), "screening": lambda: screening_round(src, cand),
          "hr": lambda: hr_round(src, HR_STAND_IN[cand["id"]]),
          "technical": lambda: technical_round(src, cand["id"]),
          "machine_test": lambda: machine_round(src, cand["id"])}
    return {rid: fn[rid]() for rid in cand["rounds"]}


# ---------------------------------------------------------------------------
# 6) Cross-round aggregation engine -> unified candidate score object
# ---------------------------------------------------------------------------
def consistency_checks(res, weights):
    done = {r: x.nrs for r, x in res.items() if weights.get(r, 0) > 0}
    out = []
    if len(done) >= 2:
        spread = round(max(done.values()) - min(done.values()), 1)
        hi, lo = max(done, key=done.get), min(done, key=done.get)
        out.append({"check": "spread", "value": spread, "rounds": [hi, lo],
                    "status": "wide" if spread >= CONFLICT_SPREAD else "ok",
                    "note": f"highest {hi} {done[hi]}, lowest {lo} {done[lo]}"})
    claimed = [done[r] for r in ("ats", "screening") if r in done]
    shown = [done[r] for r in ("hr", "technical", "machine_test") if r in done]
    if claimed and shown and len(shown) >= 2:
        gap = round(sum(claimed) / len(claimed) - sum(shown) / len(shown), 1)
        status = "claims above evidence" if gap >= CLAIM_GAP else "evidence above claims" if gap <= -CLAIM_GAP else "ok"
        out.append({"check": "claimed_vs_demonstrated", "value": gap, "status": status,
                    "note": "mean of ATS + screening minus mean of HR + technical + machine test"})
    demo = {r: done[r] for r in ("hr", "technical", "machine_test") if r in done}
    if len(demo) >= 2:
        hi, lo = max(demo, key=demo.get), min(demo, key=demo.get)
        out.append({"check": "bar_straddle", "value": round(demo[hi] - demo[lo], 1), "rounds": [hi, lo],
                    "status": "conflict" if demo[hi] >= 70 and demo[lo] < 50 else "ok",
                    "note": f"demonstrated rounds: {hi} {demo[hi]} vs {lo} {demo[lo]}"})
    if "technical" in done and "machine_test" in done:
        d = round(done["technical"] - done["machine_test"], 1)
        out.append({"check": "interview_vs_work_sample", "value": d,
                    "status": "differs" if abs(d) >= 20 else "ok",
                    "note": "technical interview NRS minus machine test NRS"})
    return out


class CrossRoundAggregator:
    def __init__(self, sources=None):
        self.src = sources

    def aggregate(self, cand, results, upto=None):
        """results: {round_id: RoundResult}. upto: only rounds up to this order count (timeline view)."""
        weights, trace = weights_for(cand["role"], cand["band"])
        applicable = [r for r in ROUND_IDS if weights[r] > 0]
        done = {r: results[r] for r in applicable if r in results and (upto is None or ROUNDS[r]["order"] <= upto)}
        pending = [r for r in applicable if r not in done]
        coverage = round(sum(weights[r] for r in done), 4)
        rounds, contrib = [], {}
        for r in ROUND_IDS:
            row = {"round": r, "name": ROUNDS[r]["name"], "weight_configured": weights[r]}
            if weights[r] == 0:
                row.update(status="not_applicable", weight_applied=0.0, points=0.0)
            elif r not in done:
                row.update(status="pending", weight_applied=0.0, points=0.0)
            else:
                w = round(weights[r] / coverage, 4)
                contrib[r] = w * done[r].nrs
                row.update(done[r].to_dict())
                row.update(weight_configured=weights[r], weight_applied=w, points=round(contrib[r], 2),
                           anchors=ROUNDS[r]["anchor_source"])
            rounds.append(row)
        if not done:
            raw = None
        else:
            raw = round(sum(contrib.values()), 1)
        gates, score = [], raw
        integ = [i for x in done.values() for i in x.integrity]
        if integ:
            gates.append({"gate": "G1", "effect": "recommendation on hold", "why": integ})
        mp_fail = [r for r in must_pass_for(cand["role"]) if r in done and done[r].nrs < 50]
        if mp_fail and score is not None and score > MUST_PASS_CAP:
            gates.append({"gate": "G2", "effect": f"fit capped {raw} -> {MUST_PASS_CAP}",
                          "why": [f"{r} NRS {done[r].nrs} below its minimum bar" for r in mp_fail]})
            score = MUST_PASS_CAP
        elif mp_fail:
            gates.append({"gate": "G2", "effect": "cap not binding (fit already below it)",
                          "why": [f"{r} NRS {done[r].nrs} below its minimum bar" for r in mp_fail]})
        checks = consistency_checks(done, weights)
        hits = [c for c in checks if c["status"] in ("conflict", "claims above evidence")]
        if hits:
            gates.append({"gate": "G3", "effect": "a person reviews the conflicting rounds first",
                          "why": [f"{c['check']} {c['value']}: {c['note']}" for c in hits]})
        provisional = coverage < MIN_COVERAGE
        if provisional or pending:
            gates.append({"gate": "G4", "effect": "provisional fit" if provisional else "fit may move",
                          "why": [f"coverage {coverage:.0%}; pending: {', '.join(pending)}"]})
        var = sum((weights[r] / coverage) ** 2 * done[r].sd ** 2 for r in done) if done else 0.0
        pend_w = 1 - coverage
        var = var * coverage ** 2 + (pend_w * PENDING_SD) ** 2 if pending else var
        sd = math.sqrt(var)
        interval = [round(max(0.0, score - Z90 * sd), 1), round(min(100.0, score + Z90 * sd), 1)] \
            if score is not None else None
        band = None if score is None else ("Provisional - " + fit_band(score) if provisional else fit_band(score))
        decision = self._decision(score, band, gates, provisional)
        why = self._explain(cand, done, weights, contrib, raw, score, gates, coverage)
        oid = "UCS-" + _sha("|".join([cand["id"], cand["requisition"], MODEL_VERSION] +
                                     [f"{r}:{done[r].source.get('ref')}:{done[r].native}" for r in done]), 10).upper()
        obj = {
            "schema": SCHEMA_ID, "score_id": oid, "model_version": MODEL_VERSION, "as_of": AS_OF,
            "candidate": {"candidate_id": cand["id"], "requisition": cand["requisition"], "title": cand["title"],
                          "role": cand["role"], "experience_band": cand["band"], "relevant_years": cand["years"]},
            "hiring_fit": {"score": score, "unit": "%", "raw_weighted": raw, "interval90": interval,
                           "band": band, "coverage": coverage, "provisional": provisional,
                           "rounds_completed": len(done), "rounds_applicable": len(applicable)},
            "weights": {"profile": cand["role"] if cand["role"] in WEIGHT_PROFILES else "default",
                        "configured": weights, "derivation": trace,
                        "rationale": PROFILE_WHY.get(cand["role"], PROFILE_WHY["default"]),
                        "must_pass": must_pass_for(cand["role"])},
            "rounds": rounds,
            "gates": gates,
            "consistency": checks,
            "explanation": why,
            "decision": decision,
            "audit": {"reconciliation": {"sum_of_points": round(sum(contrib.values()), 2), "raw_weighted": raw,
                                         "cap_adjustment": None if raw is None else round(score - raw, 1)},
                      "weights_sha": _sha(json.dumps(weights, sort_keys=True)),
                      "anchors_sha": _sha(json.dumps({r: ROUNDS[r]["anchors"] for r in ROUND_IDS})),
                      "engine_version": VERSION, "round_refs": {r: done[r].source for r in done}},
        }
        return obj

    @staticmethod
    def _decision(score, band, gates, provisional):
        ids = {g["gate"] for g in gates}
        if score is None:
            adv = "No rounds completed"
        elif "G1" in ids:
            adv = "Hold - integrity review before any decision"
        elif provisional:
            adv = "Continue the process (fit provisional)"
        else:
            adv = ADVICE[fit_band(score)]
            if "G3" in ids and fit_band(score) in ("Strong fit", "Good fit", "Moderate fit"):
                adv += "; panel compares the conflicting rounds first"
        return {"ai_recommendation": adv, "decided_by": "hiring panel (recruiter + hiring manager)",
                "status": "pending human review", "reviewer": None, "reviewer_decision": None,
                "note": "advisory only: the Hiring Fit Score informs, a person decides"}

    @staticmethod
    def _explain(cand, done, weights, contrib, raw, score, gates, coverage):
        lines = []
        for r in sorted(done, key=lambda k: -contrib[k]):
            x = done[r]
            lines.append(f"{ROUNDS[r]['name']}: {x.native_label} -> normalized {x.nrs} x applied weight "
                         f"{weights[r] / coverage:.3f} = {contrib[r]:.1f} pts")
        if raw is not None:
            lines.append(f"Weighted sum {raw}" + (f"; capped to {score} by G2" if score != raw else ""))
            nb = next((t for t, _ in reversed(FIT_BANDS) if t > score), None)
            if nb is not None:
                lines.append(f"{nb - score:.1f} pts below the next band ({fit_band(nb)})")
            best = sorted(done, key=lambda k: -done[k].nrs)[:1]
            worst = sorted(done, key=lambda k: done[k].nrs)[:1]
            lines.append(f"Strongest round: {ROUNDS[best[0]]['name']} ({done[best[0]].nrs}); weakest: "
                         f"{ROUNDS[worst[0]]['name']} ({done[worst[0]].nrs})")
        for g in gates:
            lines.append(f"{g['gate']}: {g['effect']} - {'; '.join(g['why'])}")
        return lines


# ---------------------------------------------------------------------------
# 7) Hiring fit calculator
# ---------------------------------------------------------------------------
class HiringFitCalculator:
    """Native round scores in, Hiring Fit out - the same engine, without the round reports.
    technical is given as levels relative to the band bar (e.g. +0.3); the others 0-100."""

    DEFAULT_SD = {"ats": 7.0, "screening": 6.0, "hr": 5.0, "technical": 6.0, "machine_test": 5.0}

    def __init__(self):
        self.agg = CrossRoundAggregator()

    def _results(self, scores, integrity=None):
        integrity = integrity or {}
        return {r: RoundResult(r, float(v), self.DEFAULT_SD[r], "input", f"{v}", "-", [], {"ref": "calculator"},
                               integrity=integrity.get(r, [])) for r, v in scores.items()}

    def calculate(self, role, band, scores, integrity=None):
        cand = {"id": "CALC", "requisition": "CALC", "title": role, "role": role, "band": band, "years": None}
        return self.agg.aggregate(cand, self._results(scores, integrity))

    def what_if(self, role, band, scores, target=70.0):
        """For each pending round: the native score it needs so the fit reaches `target` (if the
        completed rounds stay as they are). None = unreachable even with a perfect round."""
        weights, _ = weights_for(role, band)
        pending = [r for r in ROUND_IDS if weights[r] > 0 and r not in scores]
        done_pts = sum(weights[r] * normalize(r, v) for r, v in scores.items() if weights.get(r, 0) > 0)
        out = {}
        for r in pending:
            others = [p for p in pending if p != r]
            # assume the other pending rounds land on the completed rounds' mean NRS
            cov = sum(weights[x] for x in scores if weights.get(x, 0) > 0)
            mean_done = done_pts / cov if cov else 70.0
            need = (target - done_pts - sum(weights[o] for o in others) * mean_done) / weights[r]
            out[r] = None if need > 100 else denormalize(r, max(0.0, need))
        return out


# ---------------------------------------------------------------------------
# 8) Calibration population (simulated) - normalization, sensitivity, provisional intervals
# ---------------------------------------------------------------------------
TECH_ROLES = ["mern_fullstack", "java_backend", "devops_engineer", "data_analyst", "frontend_react"]
BAND_BAR = {"junior": 2, "mid": 3, "senior": 4}
ATS_BAND_BIAS = {"junior": -8.0, "mid": 0.0, "senior": 6.0}   # longer resumes match more keywords


def _clip(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def simulate_population(n=1200, seed=51):
    """Each simulated candidate has a hidden ability z ~ N(0,1). Native round scores are generated the way
    each round behaves: ATS rewards longer resumes, the Day 47 absolute technical score grows with the
    level asked (about 20 x level), the other rounds are on their own 0-100 scales with noise."""
    rng = random.Random(seed)
    pop = []
    for i in range(n):
        role, band, z = rng.choice(TECH_ROLES), rng.choice(list(BAND_BAR)), rng.gauss(0, 1)
        level = BAND_BAR[band] + 0.55 * z + rng.gauss(0, 0.35)
        pop.append({"id": f"P{i:04d}", "role": role, "band": band, "z": z,
                    "ats": round(_clip(58 + 10 * z + ATS_BAND_BIAS[band] + rng.gauss(0, 9)), 1),
                    "screening": round(_clip(72 + 8 * z + rng.gauss(0, 8)), 1),
                    "hr": round(_clip(68 + 8 * z + rng.gauss(0, 6)), 1),
                    "technical": round(level - BAND_BAR[band], 2),
                    "technical_abs": round(_clip(20 * level + rng.gauss(0, 2)), 1),
                    "machine_test": round(_clip(68 + 13 * z + rng.gauss(0, 8)), 1)})
    return pop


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


def _pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


def spearman(a, b):
    return _pearson(_ranks(a), _ranks(b))


def band_gap(pop, key):
    """Mean score by band adjusted to the same ability (pooled within-band slope on z)."""
    groups = {b: [p for p in pop if p["band"] == b] for b in BAND_BAR}
    num = den = 0.0
    stats = {}
    for b, g in groups.items():
        mz, ms = sum(p["z"] for p in g) / len(g), sum(p[key] for p in g) / len(g)
        stats[b] = (mz, ms)
        num += sum((p["z"] - mz) * (p[key] - ms) for p in g)
        den += sum((p["z"] - mz) ** 2 for p in g)
    slope = num / den
    zall = sum(p["z"] for p in pop) / len(pop)
    return {b: round(ms - slope * (mz - zall), 1) for b, (mz, ms) in stats.items()}


def validate_population(pop):
    calc = HiringFitCalculator()
    for p in pop:
        scores = {r: p[r] for r in ROUND_IDS}
        p["naive"] = round(sum(p[k] for k in ("ats", "screening", "hr", "technical_abs", "machine_test")) / 5, 1)
        p["fit"] = calc.calculate(p["role"], p["band"], scores)["hiring_fit"]["score"]
        p["fit_equal_w"] = round(sum(normalize(r, p[r]) for r in ROUND_IDS) / 5, 1)
    zs = [p["z"] for p in pop]
    res = {"n": len(pop), "simulated": True,
           "spearman_with_ability": {"naive_average": round(spearman(zs, [p["naive"] for p in pop]), 3),
                                     "normalized_equal_weights": round(spearman(zs, [p["fit_equal_w"] for p in pop]), 3),
                                     "hiring_fit": round(spearman(zs, [p["fit"] for p in pop]), 3)},
           "band_means_at_equal_ability": {"naive_average": band_gap(pop, "naive"), "hiring_fit": band_gap(pop, "fit")}}
    for k in ("naive_average", "hiring_fit"):
        m = res["band_means_at_equal_ability"][k]
        res["band_means_at_equal_ability"][k]["senior_minus_junior"] = round(m["senior"] - m["junior"], 1)
    # provisional intervals: after rounds 1-3 and 1-4, does the final fit fall inside the 90% interval?
    cov = {}
    for upto in (3, 4):
        hit = tot = 0
        for p in pop[:400]:
            part = {r: p[r] for r in ROUND_IDS if ROUNDS[r]["order"] <= upto}
            o = calc.calculate(p["role"], p["band"], part)["hiring_fit"]
            lo, hi = o["interval90"]
            hit += lo <= p["fit"] <= hi
            tot += 1
        cov[f"after_round_{upto}"] = round(hit / tot, 3)
    res["provisional_interval_coverage"] = cov
    # within-band calibration quantiles (used as a reference percentile for the demo candidates)
    q = {}
    for role in TECH_ROLES:
        f = sorted(p["fit"] for p in pop if p["role"] == role)
        q[role] = [f[int(len(f) * t / 10)] if t < 10 else f[-1] for t in range(11)]
    res["fit_deciles_by_role"] = q
    return res


def percentile_in(pop, role, score):
    f = [p["fit"] for p in pop if p["role"] == role]
    return round(100 * sum(1 for x in f if x <= score) / len(f), 1) if f else None


def weight_sensitivity(objs, trials=300, spread=0.2, seed=7):
    """Perturb every configured weight by up to +-spread (then re-normalize) and re-score the demo set
    from the stored normalized scores: how often does a band or the ranking change?"""
    rng = random.Random(seed)
    base = {o["candidate"]["candidate_id"]: o for o in objs}
    order0 = sorted(base, key=lambda k: -base[k]["hiring_fit"]["raw_weighted"])
    band_changes, tau_sum, max_move = 0, 0.0, 0.0
    for _ in range(trials):
        new = {}
        for cid, o in base.items():
            w = {r: o["weights"]["configured"][r] * (1 + rng.uniform(-spread, spread)) for r in ROUND_IDS}
            rows = [x for x in o["rounds"] if x["status"] == "completed"]
            s = sum(w[x["round"]] for x in rows)
            v = sum(w[x["round"]] * x["normalized"] for x in rows) / s
            new[cid] = v
            max_move = max(max_move, abs(v - o["hiring_fit"]["raw_weighted"]))
            if fit_band(v) != fit_band(o["hiring_fit"]["raw_weighted"]):
                band_changes += 1
        order = sorted(new, key=lambda k: -new[k])
        tau_sum += _kendall(order0, order)
    return {"trials": trials, "spread": spread, "candidates": len(base),
            "mean_kendall_tau": round(tau_sum / trials, 3),
            "band_change_rate": round(band_changes / (trials * len(base)), 3),
            "max_fit_move": round(max_move, 1)}


def _kendall(a, b):
    pos = {k: i for i, k in enumerate(b)}
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += 1 if pos[a[i]] < pos[a[j]] else -1
    return s / (n * (n - 1) / 2)


# ---------------------------------------------------------------------------
# 9) Schema, text card, build
# ---------------------------------------------------------------------------
UNIFIED_SCHEMA = {
    "type": "object",
    "required": ["schema", "score_id", "model_version", "candidate", "hiring_fit", "weights", "rounds", "gates",
                 "consistency", "explanation", "decision", "audit"],
    "properties": {
        "schema": {"type": "string", "enum": [SCHEMA_ID]},
        "candidate": {"type": "object", "required": ["candidate_id", "requisition", "role", "experience_band"]},
        "hiring_fit": {"type": "object", "required": ["score", "interval90", "band", "coverage", "provisional"],
                       "properties": {"score": {"type": "number", "minimum": 0, "maximum": 100},
                                      "coverage": {"type": "number", "minimum": 0, "maximum": 1}}},
        "rounds": {"type": "array", "items": {"type": "object", "required": ["round", "status", "weight_configured",
                                                                            "weight_applied", "points"],
                                              "properties": {"status": {"type": "string", "enum": [
                                                  "completed", "pending", "not_applicable"]}}}},
        "decision": {"type": "object", "required": ["ai_recommendation", "decided_by", "status"],
                     "properties": {"status": {"type": "string", "enum": ["pending human review"]}}},
    }}


def check_schema(obj, schema, path="$"):
    errs = []
    t = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "number": (int, float), "boolean": bool}
    if t and not isinstance(obj, types[t]):
        return [f"{path}: expected {t}"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if t == "number":
        if "minimum" in schema and obj < schema["minimum"] or "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: {obj} out of range")
    if t == "object":
        errs += [f"{path}.{k}: missing" for k in schema.get("required", []) if k not in obj]
        for k, s in schema.get("properties", {}).items():
            if k in obj and obj[k] is not None:
                errs += check_schema(obj[k], s, f"{path}.{k}")
    if t == "array" and "items" in schema:
        for i, x in enumerate(obj):
            errs += check_schema(x, schema["items"], f"{path}[{i}]")
    return errs


def render_text(o):
    W = 96
    c, h = o["candidate"], o["hiring_fit"]
    out = ["=" * W, f"ZECPATH UNIFIED CANDIDATE SCORE  {o['score_id']}".ljust(W - 10) + MODEL_VERSION.rjust(10), "=" * W,
           f"Candidate {c['candidate_id']} | {c['title']} ({c['requisition']}) | role {c['role']} | "
           f"{c['experience_band']} band",
           f"HIRING FIT {h['score']}%  [90%: {h['interval90'][0]}-{h['interval90'][1]}]  {h['band']}  "
           f"| coverage {h['coverage']:.0%} ({h['rounds_completed']}/{h['rounds_applicable']} rounds)",
           "-" * W, f"{'Round':<22}{'Native':<38}{'NRS':>6}{'W cfg':>7}{'W used':>8}{'Points':>8}", "-" * W]
    for r in o["rounds"]:
        if r["status"] == "completed":
            out.append(f"{r['name']:<22}{r['native']['label'][:37]:<38}{r['normalized']:>6}"
                       f"{r['weight_configured']:>7.2f}{r['weight_applied']:>8.3f}{r['points']:>8.1f}")
        else:
            out.append(f"{r['name']:<22}{r['status']:<38}{'-':>6}{r['weight_configured']:>7.2f}{0:>8.3f}{0:>8.1f}")
    a = o["audit"]["reconciliation"]
    out += ["-" * W, f"{'Sum of points':<66}{a['sum_of_points']:>30.1f}"]
    if a["cap_adjustment"]:
        out.append(f"{'Gate adjustment':<66}{a['cap_adjustment']:>30.1f}")
    out += ["-" * W, "Why:"] + [f"  - {x}" for x in o["explanation"]]
    out += ["Consistency: " + "; ".join(f"{x['check']} {x['value']} ({x['status']})" for x in o["consistency"]),
            f"AI recommendation: {o['decision']['ai_recommendation']}  | decided by {o['decision']['decided_by']}",
            "=" * W]
    return "\n".join(out)


def build_all(src):
    agg = CrossRoundAggregator(src)
    objs, timelines, raw = [], {}, {}
    for cand in build_dossiers(src):
        res = collect_rounds(src, cand)
        raw[cand["id"]] = (cand, res)
        objs.append(agg.aggregate(cand, res))
        tl = []
        for upto in range(1, 6):
            if not any(ROUNDS[r]["order"] == upto for r in res):
                continue
            h = agg.aggregate(cand, res, upto=upto)["hiring_fit"]
            last = next(r for r in res if ROUNDS[r]["order"] == upto)
            tl.append({"after": last, "score": h["score"], "interval90": h["interval90"], "band": h["band"],
                       "coverage": h["coverage"]})
        timelines[cand["id"]] = tl
    return objs, timelines, raw


def naive_view(raw):
    """What a plain average of the native round scores would say (the Day 47 absolute score for technical)."""
    out = {}
    for cid, (cand, res) in raw.items():
        vals = []
        for r, x in res.items():
            if r == "technical":
                vals.append(float(x.native_label.split("absolute ")[1].split("/")[0]))
            else:
                vals.append(x.native)
        out[cid] = round(sum(vals) / len(vals), 1)
    return out


def selftest(src=None):
    rows = []

    def t(name, ok, detail=""):
        rows.append({"test": name, "passed": bool(ok), "detail": str(detail)})

    for role in WEIGHT_PROFILES:
        for band in BAND_BAR:
            w, _ = weights_for(role, band)
            t(f"weights sum to 1: {role}/{band}", abs(sum(w.values()) - 1) < 1e-9, round(sum(w.values()), 6))
            t(f"no round above 0.45: {role}/{band}", max(w.values()) <= 0.45 + 1e-9, max(w.values()))
            if role in TECH_ROLES:
                t(f"demonstrated rounds >= 0.70: {role}/{band}", w["hr"] + w["technical"] + w["machine_test"] >= 0.70 - 1e-9)
    for r in ROUND_IDS:
        a = ROUNDS[r]["anchors"]
        t(f"anchors monotonic: {r}", all(x1 > x0 and y1 > y0 for (x0, y0), (x1, y1) in zip(a, a[1:])))
        t(f"anchor maps the round's bars to 50 and 70: {r}", 50 in [y for _, y in a] and 70 in [y for _, y in a])
        x = (a[1][0] + a[2][0]) / 2
        t(f"denormalize inverts normalize: {r}", abs(denormalize(r, normalize(r, x)) - x) < 0.05)
    calc = HiringFitCalculator()
    o = calc.calculate("java_backend", "mid", {"ats": 72, "screening": 75, "hr": 70, "technical": -0.25,
                                                "machine_test": 65})
    t("every round at its advance bar -> fit 70", o["hiring_fit"]["score"] == 70.0, o["hiring_fit"]["score"])
    o = calc.calculate("java_backend", "mid", {"ats": 90, "screening": 90, "hr": 90, "technical": -1.6,
                                                "machine_test": 90})
    t("must-pass round below bar caps the fit (G2)", o["hiring_fit"]["score"] == MUST_PASS_CAP and
      any(g["gate"] == "G2" for g in o["gates"]), o["hiring_fit"]["score"])
    o = calc.calculate("mern_fullstack", "mid", {"ats": 80, "screening": 80})
    t("two paper rounds only -> provisional (G4)", o["hiring_fit"]["provisional"] and
      o["hiring_fit"]["band"].startswith("Provisional"), o["hiring_fit"]["band"])
    o = calc.calculate("customer_success", "junior", {"ats": 70, "screening": 80, "hr": 75})
    t("customer success: technical rounds not applicable, coverage 1.0",
      o["hiring_fit"]["coverage"] == 1.0 and sum(r["status"] == "not_applicable" for r in o["rounds"]) == 2)
    o = calc.calculate("data_analyst", "mid", {"ats": 70, "screening": 80, "hr": 75, "technical": 0.3,
                                                "machine_test": 75}, integrity={"machine_test": ["paste"]})
    t("integrity finding holds the recommendation (G1), score unchanged",
      o["decision"]["ai_recommendation"].startswith("Hold") and o["hiring_fit"]["score"] == o["hiring_fit"]["raw_weighted"])
    o = calc.calculate("java_backend", "senior", {"ats": 80, "screening": 80, "hr": 72})
    need = calc.what_if("java_backend", "senior", {"ats": 80, "screening": 80, "hr": 72}, target=70.0)
    t("what_if returns a native score per pending round", set(need) == {"technical", "machine_test"}, need)
    o1 = calc.calculate("frontend_react", "junior", {"ats": 60, "screening": 70, "hr": 70, "technical": 0, "machine_test": 80})
    o2 = calc.calculate("frontend_react", "junior", {"ats": 60, "screening": 70, "hr": 70, "technical": 0, "machine_test": 80})
    t("deterministic score id", o1["score_id"] == o2["score_id"])
    t("points reconcile to the raw score", abs(o1["audit"]["reconciliation"]["sum_of_points"] -
                                                o1["hiring_fit"]["raw_weighted"]) <= 0.06)
    t("calculator object passes the schema", not check_schema(o1, UNIFIED_SCHEMA), check_schema(o1, UNIFIED_SCHEMA))
    t("junior band moves 0.05 from ATS to machine test", weights_for("frontend_react", "junior")[0]["ats"] == 0.05)
    return rows


def build(path):
    src = Sources()
    objs, timelines, raw = build_all(src)
    pop = simulate_population()
    val = validate_population(pop)
    for o in objs:
        role = o["candidate"]["role"]
        o["hiring_fit"]["reference_percentile"] = percentile_in(pop, role, o["hiring_fit"]["score"])
    sens = weight_sensitivity(objs)
    calc = HiringFitCalculator()
    examples = []
    for role, band, scores in [("java_backend", "senior", {"ats": 80, "screening": 80, "hr": 72}),
                               ("frontend_react", "junior", {"ats": 45, "screening": 70, "hr": 70, "technical": 0.1})]:
        o = calc.calculate(role, band, scores)
        examples.append({"role": role, "band": band, "inputs": scores, "hiring_fit": o["hiring_fit"],
                         "points": {r["round"]: r["points"] for r in o["rounds"]},
                         "needed_for_good_fit": calc.what_if(role, band, scores, 70.0),
                         "needed_for_strong_fit": calc.what_if(role, band, scores, 80.0)})
    tests = selftest(src)
    errs = {o["candidate"]["candidate_id"]: check_schema(o, UNIFIED_SCHEMA) for o in objs}
    doc = {
        "schema": "zecpath/cross-round-aggregation/1.0", "version": VERSION, "model_version": MODEL_VERSION,
        "as_of": AS_OF, "sources": src.fingerprint(),
        "framework": {
            "rounds": {r: {k: ROUNDS[r][k] for k in ("name", "day", "native", "anchors", "anchor_source", "kind")}
                       for r in ROUND_IDS},
            "normalized_scale": {"50": "round's minimum bar", "70": "round's advance bar", "85+": "clearly above"},
            "weight_profiles": WEIGHT_PROFILES, "profile_rationale": PROFILE_WHY, "band_shifts": BAND_SHIFTS,
            "must_pass": {"default": DEFAULT_MUST_PASS, **MUST_PASS},
            "fit_bands": FIT_BANDS, "advice": ADVICE, "gates": GATES,
            "uncertainty": {"z90": Z90, "pending_round_sd": PENDING_SD, "machine_test_sd": MT_SD},
            "hr_stand_in": HR_STAND_IN,
        },
        "unified_score_schema": UNIFIED_SCHEMA,
        "candidates": objs,
        "timelines": timelines,
        "naive_average_view": naive_view(raw),
        "calculator_examples": examples,
        "validation": {"population": val, "weight_sensitivity": sens, "schema_errors": errs},
        "selftest": tests,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 51 cross-round aggregation engine")
    ap.add_argument("--candidate")
    ap.add_argument("--timeline")
    ap.add_argument("--calc", nargs="+", metavar="ARG", help="role band round=score ...")
    ap.add_argument("--weights", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scoring_data", "day_51")
    try:
        if a.selftest:
            rows = selftest()
            for r in rows:
                print(("PASS " if r["passed"] else "FAIL ") + r["test"] + (f"  [{r['detail']}]" if not r["passed"] else ""))
            print(f"{sum(r['passed'] for r in rows)}/{len(rows)} passed")
            return 0 if all(r["passed"] for r in rows) else 1
        if a.weights:
            for role in WEIGHT_PROFILES:
                for band in BAND_BAR:
                    w, tr = weights_for(role, band)
                    print(f"{role:<17}{band:<7}" + " ".join(f"{r}={w[r]:.2f}" for r in ROUND_IDS) + f"  ({'; '.join(tr[1:])})")
            return 0
        if a.calc:
            role, band, *kv = a.calc
            scores = {k: float(v) for k, v in (x.split("=") for x in kv)}
            calc = HiringFitCalculator()
            o = calc.calculate(role, band, scores)
            o["candidate"]["title"] = role
            print(render_text(o))
            if o["hiring_fit"]["coverage"] < 1:
                for tgt in (70.0, 80.0):
                    print(f"needed for {fit_band(tgt)}: {calc.what_if(role, band, scores, tgt)}")
            return 0
        src = Sources()
        if a.candidate or a.timeline:
            cid = a.candidate or a.timeline
            cand = next((c for c in build_dossiers(src) if c["id"] == cid), None)
            if cand is None:
                print(f"unknown candidate {cid}")
                return 1
            res = collect_rounds(src, cand)
            agg = CrossRoundAggregator(src)
            if a.candidate:
                print(render_text(agg.aggregate(cand, res)))
            else:
                for upto in range(1, 6):
                    h = agg.aggregate(cand, res, upto=upto)["hiring_fit"]
                    print(f"after round {upto} ({ROUND_IDS[upto - 1]:<12}): {h['score']:>5}  "
                          f"[{h['interval90'][0]}-{h['interval90'][1]}]  {h['band']}  coverage {h['coverage']:.0%}")
            return 0
        doc = build(os.path.join(out_dir, OUT_FILE))
        if a.validate:
            v = doc["validation"]
            print(json.dumps(v["population"]["spearman_with_ability"], indent=1))
            print(json.dumps(v["population"]["band_means_at_equal_ability"], indent=1))
            print(json.dumps(v["population"]["provisional_interval_coverage"]))
            print(json.dumps(v["weight_sensitivity"]))
            bad = {k: e for k, e in v["schema_errors"].items() if e}
            print("schema errors:", bad or "none")
            return 1 if bad else 0
        for o in doc["candidates"]:
            h = o["hiring_fit"]
            print(f"{o['candidate']['candidate_id']}  {o['candidate']['role']:<17}{h['score']:>6}%  "
                  f"[{h['interval90'][0]}-{h['interval90'][1]}]  {h['band']:<13} {','.join(g['gate'] for g in o['gates']):<9}"
                  f"{o['decision']['ai_recommendation']}")
        st = doc["selftest"]
        print(f"self-test {sum(r['passed'] for r in st)}/{len(st)}; wrote {OUT_FILE}")
        return 0 if all(r["passed"] for r in st) else 1
    except SetupError as exc:
        print(f"setup error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
