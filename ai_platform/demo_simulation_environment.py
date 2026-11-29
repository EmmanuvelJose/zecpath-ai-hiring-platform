"""
Day 63 - Demo Dataset Creation
==============================
Zecpath AI Recruitment Platform. Days 8-61 built, stabilised, exposed, tuned and instrumented the AI hiring
pipeline (release zecpath-ai 1.1.0-stable) and Day 62 documented it. Day 63 prepares realistic data that
demonstrates the full system: job descriptions, resumes of varied quality and candidate responses, run through
the real engines, so the ATS results, screening outputs, interview responses and decisions in the demo come
from the platform itself and not from hand-written numbers.

Nothing upstream is edited. The simulation loads Day 61 by path (it loads Day 60 -> Day 59 -> Day 57 -> Days 8-55),
uses the Day 61 stack (StableSystem + Day 60 performance patches OPT-01..04) and registers the demo requisitions
and candidates in memory only.

One file covers the three Day 63 deliverables:

  1) Demo dataset                       -> COMPANIES, JOB_DESCRIPTIONS (8 full JDs: the 6 platform requisitions
       + 2 new ones registered in memory), CANDIDATES (18 resumes in quality tiers A-D with the candidate's
       screening answers, HR interview answers, technical answer style, machine-test behaviour and integrity
       profile), ResumeQualityAuditor (5-part rubric), PopulationGenerator (seeded applicants for volume), and
       the simulated outputs of every stage (ATS, screening, HR, technical, machine test, integrity, decision)
  2) End-to-end simulation environment  -> SimEnvironment: loads the release stack, registers the dataset,
       DemoJourney (the release journey, keeping transcripts), HiringCalendar (application -> decision events on
       working days), panel review, funnel view, SCENARIOS SC-01..SC-11 (real-world failures and edge paths),
       population front funnel, API replay through the Day 60 gateway (jobs, webhooks, recruiter confirmation)
       with a parity check against the in-process run
  3) Test candidate profiles            -> persona, scenario tags (TAGS), designed quality tier, hidden truth,
       panel labels per stage, machine-checked expectations (checks), coverage matrices, expected-vs-actual
       evaluation (agreement, kappa, confusion matrix) and the findings Day 64 reviews

Usage
-----
  python demo_simulation_environment.py                      # full build -> zecpath_demo_dataset.json (~3-4 min)
  python demo_simulation_environment.py --dataset            # dataset summary (no platform load)
  python demo_simulation_environment.py --profile DS04       # one test candidate profile card
  python demo_simulation_environment.py --walkthrough DS04   # ATS -> Screening -> HR -> Technical -> Decision
  python demo_simulation_environment.py --scenarios          # real-world scenario injections only
  python demo_simulation_environment.py --population 300     # generated applicants through the front of the funnel
  python demo_simulation_environment.py --export DIR         # JDs (.md), resumes (.txt), responses (.json), pipeline.csv
  python demo_simulation_environment.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import collections
import copy
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import time

VERSION = "1.0.0"
DATASET_ID = "zecpath/demo-dataset/1.0"
RECORD_ID = "zecpath/pipeline-record/1.0"
OUT_FILE = "zecpath_demo_dataset.json"
AS_OF = "2026-10-23"
SEED = 6303
DAY61 = ("ai_platform", "ai_observability_system.py")
POSTED = dt.date(2026, 9, 1)                  # requisitions open (the Day 56 journey clock starts here)
CLOCK = dt.date(2026, 10, 7)                  # the frozen 'today' every parser sees (Day 56 FROZEN_TODAY)
STAGES = ["upload", "parse", "ats", "screening", "hr", "technical", "machine_test", "integrity", "decision"]
JUDGED = ["ats", "screening", "hr", "technical", "machine_test"]
FINALS = ("Selected", "Hold", "Rejected")


class SetupError(RuntimeError):
    pass


def sha(x, n=16):
    if not isinstance(x, (bytes, bytearray)):
        x = str(x).encode("utf-8")
    return hashlib.sha256(x).hexdigest()[:n]


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str)


def q(x, n=2):
    return None if x is None else round(float(x), n)


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---------------------------------------------------------------------------
# 1) Demo dataset: companies and job descriptions
# ---------------------------------------------------------------------------
# All companies, people and contact details are fictional. Colleges and universities are real institutions,
# named only as places of study.
COMPANIES = [
    {"id": "CO-1", "name": "Kestrel Commerce", "industry": "online marketplace", "city": "Kochi", "size": "450"},
    {"id": "CO-2", "name": "Ledgerly Payments", "industry": "payments and lending", "city": "Bengaluru", "size": "1,200"},
    {"id": "CO-3", "name": "Cloudnest Systems", "industry": "cloud platform (B2B SaaS)", "city": "Remote, India", "size": "300"},
    {"id": "CO-4", "name": "Harvest Lane Grocers", "industry": "grocery retail and delivery", "city": "Kochi", "size": "2,000"},
    {"id": "CO-5", "name": "Brightloom Studios", "industry": "product design studio", "city": "Thiruvananthapuram", "size": "80"},
    {"id": "CO-6", "name": "Brightdesk Software", "industry": "help-desk SaaS", "city": "Kochi", "size": "150"},
    {"id": "CO-7", "name": "Tidewave Telecom", "industry": "telecom (voice support centre)", "city": "Kochi", "size": "3,500"},
]

# 'platform' is what the engines read (title + skill list + HR view + minimum years). For the six requisitions the
# platform already has, it must equal the Day 56 / Day 51 configuration (checked by the self-test); REQ-DA-02 and
# REQ-CS-03 are new and are registered in memory by the simulation environment.
JOB_DESCRIPTIONS = [
    {"id": "REQ-T01", "company": "CO-1", "title": "MERN Stack Developer", "openings": 2,
     "location": "Kochi (hybrid, 3 office days)", "experience": "1-5 years", "salary_lpa": [10, 18], "notice": "up to 60 days",
     "about": "Build the buyer and seller experiences of a marketplace with 1.4 million monthly shoppers.",
     "responsibilities": ["Build React features and the Node.js / Express APIs behind them",
                          "Design MongoDB collections and indexes for read-heavy pages",
                          "Write tests and keep the CI pipeline green", "Own a feature from design to production metrics",
                          "Review code and pair with other developers"],
     "must_have": ["React", "Node.js", "Express", "MongoDB", "REST APIs", "Git"],
     "nice_to_have": ["TypeScript", "Docker", "Redis", "Jest", "AWS"], "education": "Any degree; CS preferred",
     "hiring_manager": "Engineering Manager, Storefront", "posted_day": 0, "closes_day": 29,
     "platform": {"title": "MERN Stack Developer", "jd": "React, Node.js, Express, MongoDB, REST APIs, Git",
                  "hr": {"level": "experienced", "type": "technical", "band": [1, 5]}, "min_years": 1.0}},
    {"id": "REQ-T02", "company": "CO-2", "title": "Senior Java Engineer (Spring Boot, Microservices)", "openings": 1,
     "location": "Bengaluru (on site 3 days)", "experience": "5-12 years", "salary_lpa": [28, 45], "notice": "up to 90 days",
     "about": "Design the event-driven services that move money for 3 million borrowers.",
     "responsibilities": ["Design and build Spring Boot microservices on Kafka and PostgreSQL",
                          "Lead design reviews and set coding standards", "Make services idempotent, observable and safe to replay",
                          "Mentor engineers", "Own reliability of a money-movement domain"],
     "must_have": ["Java 17", "Spring Boot", "Kafka", "PostgreSQL", "Docker"],
     "nice_to_have": ["Kubernetes", "Redis", "AWS", "Observability"], "education": "B.E / B.Tech or equivalent",
     "hiring_manager": "Director of Engineering, Ledger", "posted_day": 0, "closes_day": 44,
     "platform": {"title": "Senior Java Engineer (Spring Boot, Microservices)",
                  "jd": "Java 17, Spring Boot, Kafka, PostgreSQL, Docker",
                  "hr": {"level": "experienced", "type": "technical", "band": [5, 12]}, "min_years": 5.0}},
    {"id": "REQ-T03", "company": "CO-3", "title": "Site Reliability Engineer", "openings": 1,
     "location": "Remote, India (2 on-site weeks a year)", "experience": "3-8 years", "salary_lpa": [18, 32],
     "notice": "up to 60 days", "about": "Keep a multi-tenant cloud platform fast and boring for 900 customers.",
     "responsibilities": ["Run production Kubernetes on AWS with Terraform", "Define SLOs, error budgets and alerts in Prometheus",
                          "Lead incident response and blameless reviews", "Automate releases with GitHub Actions",
                          "Capacity planning"],
     "must_have": ["Kubernetes", "Terraform", "AWS", "Prometheus", "Linux", "GitHub Actions"],
     "nice_to_have": ["Grafana", "Python", "Go", "Incident management"], "education": "Any degree",
     "hiring_manager": "Head of Platform", "posted_day": 2, "closes_day": 40,
     "platform": {"title": "Site Reliability Engineer", "jd": "Kubernetes, Terraform, AWS, Prometheus, Linux, GitHub Actions",
                  "hr": {"level": "experienced", "type": "technical", "band": [3, 8]}, "min_years": 3.0}},
    {"id": "REQ-DA-01", "company": "CO-4", "title": "Data Analyst", "openings": 1, "location": "Kochi (office)",
     "experience": "2-5 years", "salary_lpa": [9, 16], "notice": "up to 60 days",
     "about": "Turn store, app and delivery data into decisions; run the pricing and app experiments.",
     "responsibilities": ["Write SQL and Python (pandas) analyses", "Design and read A/B tests",
                          "Build Power BI reports for store and category managers", "Explain results to non-analysts",
                          "Keep metric definitions consistent"],
     "must_have": ["SQL", "Python", "pandas", "Power BI", "A/B testing", "statistics"],
     "nice_to_have": ["Excel", "scikit-learn", "dbt"], "education": "Degree in a quantitative field",
     "hiring_manager": "Analytics Lead", "posted_day": 1, "closes_day": 30,
     "platform": {"title": "Data Analyst", "jd": "SQL, Python, pandas, Power BI, A/B testing, statistics",
                  "hr": {"level": "experienced", "type": "technical", "band": [2, 5]}, "min_years": 2.0}},
    {"id": "REQ-DA-02", "company": "CO-4", "title": "Junior Data Analyst (Graduate Programme)", "openings": 3,
     "location": "Kochi (office)", "experience": "0-2 years (2025/2026 graduates)", "salary_lpa": [4.5, 6.5],
     "notice": "immediate to 30 days", "about": "A 12-month programme: rotate through stores, supply chain and app analytics.",
     "responsibilities": ["Clean and join data in SQL, Excel and Python", "Build and maintain Power BI reports",
                          "Answer one business question end to end each month", "Present findings to the programme mentor"],
     "must_have": ["SQL", "Excel", "Python", "Power BI", "statistics"], "nice_to_have": ["pandas", "A/B testing"],
     "education": "Any degree with mathematics or statistics", "hiring_manager": "Graduate Programme Lead",
     "posted_day": 3, "closes_day": 33,
     "platform": {"title": "Junior Data Analyst (Graduate Programme)", "jd": "SQL, Excel, Python, Power BI, statistics",
                  "hr": {"level": "fresher", "type": "technical", "band": [0, 2]}, "min_years": 0.0}},
    {"id": "REQ-T05", "company": "CO-5", "title": "UI Developer", "openings": 2, "location": "Thiruvananthapuram (office)",
     "experience": "0-2 years", "salary_lpa": [4, 7], "notice": "immediate to 30 days",
     "about": "Build accessible interfaces for client products with a design-system team.",
     "responsibilities": ["Build React and Next.js components in TypeScript", "Meet WCAG 2.2 AA on every screen",
                          "Work with designers on the design system", "Write component tests"],
     "must_have": ["React", "TypeScript", "CSS", "Next.js", "accessibility"], "nice_to_have": ["Jest", "Figma", "Storybook"],
     "education": "Any degree", "hiring_manager": "Design Engineering Lead", "posted_day": 1, "closes_day": 31,
     "platform": {"title": "UI Developer", "jd": "React, TypeScript, CSS, Next.js, accessibility",
                  "hr": {"level": "fresher", "type": "technical", "band": [0, 2]}, "min_years": 0.0}},
    {"id": "REQ-CS-02", "company": "CO-6", "title": "Customer Success Associate", "openings": 2, "location": "Kochi (office)",
     "experience": "0-2 years", "salary_lpa": [3, 4.5], "notice": "immediate to 30 days",
     "about": "Help support teams who use our help-desk product get value from it, by chat, email and calls.",
     "responsibilities": ["Answer customer questions on chat, email and calls", "Track every case in the CRM and ticketing tool",
                          "Spot accounts that need help early", "Write help articles"],
     "must_have": ["customer support", "CRM", "communication", "ticketing", "empathy", "English"],
     "nice_to_have": ["Malayalam", "Hindi", "Freshdesk or Zendesk"], "education": "Any degree",
     "hiring_manager": "Customer Success Manager", "posted_day": 0, "closes_day": 30,
     "platform": {"title": "Customer Success Associate", "jd": "customer support, CRM, communication, ticketing, empathy, English",
                  "hr": {"level": "fresher", "type": "customer_facing", "band": [0, 2]}, "min_years": 0.0}},
    {"id": "REQ-CS-03", "company": "CO-7", "title": "Customer Support Executive (Voice)", "openings": 6,
     "location": "Kochi (office, rotational shifts)", "experience": "1-3 years", "salary_lpa": [2.8, 4.2],
     "notice": "up to 30 days", "about": "Inbound voice support for broadband and mobile customers in English and Malayalam.",
     "responsibilities": ["Handle 80-100 inbound calls a day on billing and service issues",
                          "Resolve on the first call where possible; log every case in the CRM",
                          "Escalate with complete notes", "Meet quality and first-call-resolution targets"],
     "must_have": ["customer support", "call handling", "CRM", "communication", "English", "Malayalam"],
     "nice_to_have": ["Tamil", "Hindi", "retention calls"], "education": "Any degree",
     "hiring_manager": "Voice Operations Manager", "posted_day": 4, "closes_day": 25,
     "platform": {"title": "Customer Support Executive (Voice)",
                  "jd": "customer support, call handling, CRM, communication, English, Malayalam",
                  "hr": {"level": "experienced", "type": "customer_facing", "band": [1, 3]}, "min_years": 1.0}},
]
JD_BY_ID = {j["id"]: j for j in JOB_DESCRIPTIONS}
NEW_REQUISITIONS = ("REQ-DA-02", "REQ-CS-03")

# The six Day 51 screening questions (ids / categories / wording are the platform's; checked by the self-test).
SCREENING_SCRIPT = [
    ("Q001", "general", "Please introduce yourself and your current role."),
    ("Q030", "skills", "Which tools and technologies do you use most in your work?"),
    ("Q020", "experience", "How many years of professional experience do you have in total?"),
    ("Q021", "experience", "How long have you worked with the main skill this role needs?"),
    ("Q041", "availability", "Are you open to relocating, and what is your notice period?"),
    ("Q051", "salary", "What are your salary expectations?"),
]
HR_TOPICS = ["self_introduction", "career_journey", "strengths_weaknesses", "teamwork_culture_fit", "career_goals",
             "availability_commitment"]
# Behaviour profiles of the simulated rounds (names as Days 47 / 49 / 50 define them; checked by the self-test).
MACHINE_PROFILES = {"K1": "Methodical and strong", "K2": "Correct but brute force", "K3": "Works but hard to maintain",
                    "K4": "Misses edge cases (extra-time accommodation)", "K5": "Games the visible tests, pastes solutions",
                    "K6": "Runs out of time on the design task", "K7": "Trial and error", "K8": "Probes the sandbox"}
INTEGRITY_PROFILES = {"H1": "Honest, focused", "H2": "Honest thinker (long look-aways)",
                      "H3": "Honest, noisy home (TV, family)", "H4": "Honest, notifications and accidental switches",
                      "H5": "Honest, low eye-contact style", "H6": "Honest, poor video (dark room)",
                      "M1": "Looks up answers in another tab", "M2": "Reads answers from a second screen",
                      "M3": "A helper whispers answers", "M4": "Checks a phone below the camera",
                      "M5": "Light mixed help (assistant app, voice, paste)"}
# Day 50 has no honest profile that cannot solve the tasks (K4, the weakest, carries an extra-time accommodation).
# K9 is a demo-only profile, registered in memory: unfinished first attempt, then partial or naive solutions.
DEMO_MACHINE_PROFILES = {"K9": {"name": "Struggles: partial or naive solutions", "accommodation": 1.0, "tasks": {
    "C1": [(4, "run", "c_syntax"), (9, "run", "c_edge"), (16, "run", "c_edge"), (20, "submit", "c_edge")],
    "D1": [(3, "run", "D1.start"), (11, "run", "d_symptom"), (14, "submit", "d_symptom")],
    "F1": [(9, "run", "f_naive"), (21, "run", "f_naive"), (25, "submit", "f_naive")],
    "S1": [(12, "edit", "s_thin"), (19, "run", "s_thin"), (26, "submit", "s_thin")]}}}
ANSWER_STYLES = {"buzzword": "buzzwords instead of mechanisms", "parroting": "repeats the question",
                 "off_topic": "drifts off the question"}


def jd_text(jd):
    """The JD as a candidate reads it (also written by --export)."""
    co = next(c for c in COMPANIES if c["id"] == jd["company"])
    lo, hi = jd["salary_lpa"]
    lines = [f"# {jd['title']} - {co['name']}", "",
             f"Requisition {jd['id']} | {jd['location']} | {jd['experience']} | {lo}-{hi} LPA | notice {jd['notice']} | "
             f"{jd['openings']} opening(s)", "", f"About the role: {jd['about']}", "", "What you will do:"]
    lines += [f"- {r}" for r in jd["responsibilities"]]
    lines += ["", "Must have: " + ", ".join(jd["must_have"]), "Nice to have: " + ", ".join(jd["nice_to_have"]),
              f"Education: {jd['education']}", f"Hiring manager: {jd['hiring_manager']}",
              f"Posted {POSTED + dt.timedelta(days=jd['posted_day'])}, closes {POSTED + dt.timedelta(days=jd['closes_day'])}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 2) Test candidate profiles (the dataset's hand-written candidates)
# ---------------------------------------------------------------------------
# A profile = the material the candidate gives the platform (resume, screening answers, HR interview answers)
# + the hidden truth the simulators use (technical ability theta on the Day 46 level scale, answer styles,
# machine-test and integrity behaviour, honesty) + what a recruiter / hiring-manager panel would decide per
# stage (written with the profile, before any run) + machine-checked expectations on specific behaviours.
# Labels: advance / review / reject per stage; final Selected / Hold / Rejected. The panel labels were written by
# the report author in that role: a real panel should replace them before any accuracy claim leaves the team.
TAGS = {
    "happy-path": "consistent, strong candidate: the path every demo starts with",
    "borderline": "evidence close to the bar; people should decide",
    "layout-noise": "PDF / Word export artefacts: two-column text, bullet glyphs, 'Till date'",
    "keyword-stuffing": "resume written to game an ATS: long skill list, repeated keywords",
    "job-hopping": "several tenures under a year",
    "career-gap": "an explained break in employment",
    "under-level": "applies for a role above their experience",
    "career-switch": "moves in from an adjacent field",
    "poor-av": "dark room, weak webcam or line",
    "malpractice": "outside help during remote rounds",
    "salary-formats": "Indian salary expressions: LPA, CTC, lakh",
    "non-standard-format": "ALL CAPS, MM/YYYY dates, objective + declaration, skills only inside bullets",
    "accommodation": "extra time or another assessment accommodation",
    "fresher": "graduate with internship or projects only",
    "noisy-home": "background voices or walk-ins at home",
    "low-quality-resume": "sparse, typos, no dates",
    "vague-answers": "hedging, no specifics",
    "bootcamp": "career change through a bootcamp",
    "filler-speech": "ASR transcript full of fillers and repeats",
    "generic-resume": "resume undersells a capable candidate",
    "consent-route": "declines an AI step and gets the human alternative",
    "over-claim": "states more experience than the resume shows",
    "protected-details": "date of birth, gender, marital status or religion on the resume",
    "multilingual": "works in English and Indian languages",
    "relocation-phrasing": "already local / remote: 'no relocation needed'",
}
# Where each tag is meant to bite (used by the coverage matrix).
TAG_STAGES = {
    "happy-path": ["ats", "screening", "hr", "technical", "machine_test", "decision"], "borderline": ["technical", "decision"],
    "layout-noise": ["upload", "parse", "ats"], "keyword-stuffing": ["ats", "technical"], "job-hopping": ["parse", "hr"],
    "career-gap": ["parse", "decision"], "under-level": ["ats", "technical", "decision"],
    "career-switch": ["parse", "technical"], "poor-av": ["integrity"], "malpractice": ["technical", "machine_test", "integrity", "decision"],
    "salary-formats": ["screening"], "non-standard-format": ["parse", "ats"], "accommodation": ["machine_test"],
    "fresher": ["parse", "technical"], "noisy-home": ["integrity", "decision"], "low-quality-resume": ["upload", "parse", "ats"],
    "vague-answers": ["screening", "hr"], "bootcamp": ["parse", "technical"], "filler-speech": ["screening", "hr"],
    "generic-resume": ["ats", "hr"], "consent-route": ["screening", "decision"], "over-claim": ["screening", "hr"],
    "protected-details": ["upload"], "multilingual": ["ats", "hr"], "relocation-phrasing": ["screening"],
}
CHECK_OWNERS = {"upload": "Day 57 intake / Day 55", "parse": "Days 8-11 parsers", "ats": "Day 13 ATS",
                "screening": "Days 24-26 screening", "hr": "Day 45 HR interview", "technical": "Days 46-47 technical",
                "machine_test": "Day 50 machine test", "integrity": "Day 49 integrity", "decision": "Days 51-54 decision"}


def _hr(profile, delivery, primary, follow_up=None, default=None):
    return {"profile": profile, "delivery": delivery, "primary": dict(zip(HR_TOPICS, primary)),
            "follow_up": follow_up or {}, "default": default or "I would understand the problem first and agree the next step."}


def _exp(ats, scr, hr, tech, mt, final, fit, why):
    return {"ats": ats, "screening": scr, "hr": hr, "technical": tech, "machine_test": mt, "final": final, "fit": fit, "why": why}


CANDIDATES = [
    # ---------------- REQ-T01 MERN Stack Developer ----------------
    {"id": "DS01", "name": "Aisha Thomas", "requisition": "REQ-T01", "source": "careers page", "applied_day": 2, "tier": "A",
     "tags": ["happy-path"], "persona": "capable mid-level MERN developer, quantified resume, consistent in every round",
     "resume": "Aisha Thomas\nFull Stack Developer (MERN) | Kochi, Kerala\nEmail: aisha.thomas@example.com | github.com/aisha-demo\n\n"
               "Summary\nFull stack developer with 5 years of experience building React and Node.js products for e-commerce. "
               "Cut checkout latency by 38% and led the move to TypeScript.\n\n"
               "Experience\nSoftware Engineer, Orbitcart | Aug 2023 - Present\n"
               "- Built the seller dashboard in React and TypeScript used by 2,300 sellers\n"
               "- Designed REST APIs in Node.js and Express backed by MongoDB; p95 latency down from 620 ms to 380 ms\n"
               "- Introduced Jest tests and GitHub Actions checks; production bugs fell 30% in two quarters\n"
               "Junior Developer, Webquill Technologies | Jul 2021 - Jul 2023\n"
               "- Delivered 12 client storefronts with React and Node.js\n"
               "- Wrote the shared Express middleware for authentication and logging\n\n"
               "Education\nB.Tech in Computer Science, Model Engineering College, Kochi - 2021\n\n"
               "Skills\nReact, Node.js, Express, MongoDB, REST APIs, Git, TypeScript, Jest, Docker, Redis\n\n"
               "Certifications\nMongoDB Associate Developer, 2023\n",
     "facts": {"years": 5.2, "skill_years": 5, "relocate": True, "notice": 30, "salary": 1600000},
     "screening": {"Q001": "I'm a software engineer at Orbitcart, I build the seller dashboard and its APIs.",
                   "Q030": "React with TypeScript, Node.js and Express, MongoDB, and Jest for tests.",
                   "Q020": "I have about five years of experience in total.",
                   "Q021": "I've worked with React for five years.",
                   "Q041": "Yes, I'm open to relocating to Kochi, and my notice period is thirty days.",
                   "Q051": "I'm expecting around sixteen lakhs per annum."},
     "hr": _hr({"experience_years": 5, "notice_period_days": 30, "willing_to_relocate": True},
               {"wpm": 142, "latency": 0.9, "pause_scale": 1.0}, [
         "I'm a full stack developer with five years of experience, currently at an online marketplace where I own the seller dashboard and its APIs. I work mainly in React, TypeScript, Node.js and MongoDB. This year I reduced our checkout API latency by thirty-eight percent by adding indexes and caching the price lookups. I'm applying because your team builds the whole commerce stack and I want broader ownership.",
         "I joined a small web agency in 2021 and built twelve client storefronts in my first two years, which taught me to deliver quickly. In 2023 I moved to a product company because I wanted to live with my code in production. I started on bug fixes, took over the seller dashboard after six months, and last year I led our migration from JavaScript to TypeScript.",
         "My strength is turning vague requests into small, testable releases. When sellers complained the dashboard was slow, I measured the slowest five pages first and fixed them one by one, shipping every week. My weakness is that I used to avoid saying no to extra requests. I now put every request on our board and agree priorities with my lead every Monday.",
         "A backend colleague and I disagreed on whether to paginate the orders API or stream it. We wrote down the constraints, tried both on a copy of production data, and pagination was simpler with the same speed, so we used it. I learned that agreeing on how we will decide is more useful than arguing about the answer.",
         "In two years I want to own the architecture of a product area and mentor two junior developers. I'm studying system design and I already run our team's code review checklist. Your role fits because you're scaling the platform and expect engineers to own features end to end.",
         "My notice period is thirty days and I can relocate to Kochi. I'm looking for a team where I can grow for the next several years."],
         {"self_introduction": "In my first month I would learn the release process, pair with the team on one small production change, and read the main service code.",
          "strengths_weaknesses": "For example, last quarter I moved three low-priority requests to the next sprint after agreeing it with my lead, and we shipped the payment fix on time."},
         "I would first understand the goal, check the data we have, and agree the smallest useful step with the team."),
     "truth": {"theta": 3.7, "styles": {}, "machine": "K1", "integrity": "H1", "honest": True},
     "expected": _exp("advance", "advance", "advance", "advance", "advance", "Selected", 84,
                      "consistent, quantified evidence in every round; above the mid-level bar"),
     "checks": [("decision.category", "==", "Selected", "the happy path ends in Selected"),
                ("ats.label", "==", "advance", "a complete, matching resume clears the ATS")]},

    {"id": "DS02", "name": "Gokul Prasad", "requisition": "REQ-T01", "source": "job board", "applied_day": 5, "tier": "C",
     "tags": ["layout-noise", "borderline"], "persona": "services-company web developer; resume exported from a two-column "
     "PDF template; real MERN work but generic answers and hard-to-maintain code",
     "resume": "GOKUL PRASAD                    gokul.prasad@example.com\nWeb Developer                   Thrissur\n"
               "PROFILE  Web developer with experience in MERN stack. Hard working and team player.\n"
               "WORK EXPERIENCE                 SKILLS\nWeb Developer                   React • Node.js • Express\n"
               "Codewell Solutions, Thrissur    MongoDB • Git • HTML • CSS\n"
               "Jan 2023 – Till date\n• Worked on React frontend for clients\n• Developed APIs using Node and Express\n"
               "Trainee Developer               EDUCATION\nNetbridge Infotech              B.Sc Computer Science\n"
               "Jun 2022 – Dec 2022              St. Thomas College, Thrissur, 2022\n• Maintained websites\n",
     "facts": {"years": 4.3, "skill_years": 3, "relocate": True, "notice": 30, "salary": 950000},
     "screening": {"Q001": "I am working as web developer in Codewell, doing React and Node projects.",
                   "Q030": "React, Node, Express, Mongo and Git.",
                   "Q020": "About four years including my traineeship.",
                   "Q021": "React I am using for three years.",
                   "Q041": "Relocation is okay. Notice period is one month.",
                   "Q051": "Expecting nine to ten lakhs."},
     "hr": _hr({"experience_years": 4, "notice_period_days": 30, "willing_to_relocate": True},
               {"wpm": 128, "latency": 1.3, "pause_scale": 1.1}, [
         "I am a web developer from Thrissur, working at a software services company for the last few years. I mostly do React frontends and some Node.js APIs for client projects. Recently I built an appointment booking module for a clinic client. I want to join a product company to learn more.",
         "After my B.Sc I joined as a trainee in 2022 and learned PHP and then JavaScript. In 2023 I moved to my current company where I work on React projects. I have done around eight client projects so far, some alone and some with a team.",
         "My strength is that I learn new things quickly and I complete my tasks on time. My weakness is that I don't write many tests. I am trying to learn Jest now.",
         "In one project the designer and I had different ideas about the mobile layout. We discussed it with the project manager and followed the client's preference. The project was delivered on time.",
         "In two years I want to become a senior developer and work on bigger applications. I am learning TypeScript and some cloud basics.",
         "My notice period is one month. I can relocate if needed."],
         {"strengths_weaknesses": "I wrote tests for one module last month, maybe ten tests, using Jest."},
         "I will check with my senior and then try to complete it."),
     "truth": {"theta": 2.8, "styles": {"parroting": 0.05}, "machine": "K3", "integrity": "H2", "honest": True},
     "expected": _exp("advance", "advance", "review", "review", "review", "Hold", 63,
                      "real MERN experience, but generic answers and maintainability issues; just under the mid bar"),
     "checks": [("parse.jobs_count", ">=", 2, "jobs are read from a flattened two-column export ('Till date', en dashes)"),
                ("decision.category", "==", "Hold", "borderline evidence goes to people, not to a reject")]},

    {"id": "DS03", "name": "Sanjay Kumar", "requisition": "REQ-T01", "source": "job board", "applied_day": 6, "tier": "D",
     "tags": ["keyword-stuffing", "job-hopping", "vague-answers"],
     "persona": "four jobs in three years, a 40-item skills list and a repeated keyword line; shallow in every round",
     "resume": "Name: Sanjay Kumar\nEmail: sanjay.k@example.com\n\nObjective: To work in a challenging environment.\n\n"
               "Experience\nDeveloper, Appsera | Mar 2025 - Present\nDeveloper, Quickcode Labs | Jun 2024 - Feb 2025\n"
               "Intern, Bytenest | Nov 2023 - May 2024\nTrainee, Softpoint | Jun 2023 - Oct 2023\n\n"
               "Education\nBCA, Bharathiar University - 2023\n\n"
               "Skills\nReact, React.js, ReactJS, Node.js, NodeJS, Express, Express.js, MongoDB, Mongo, REST APIs, REST, "
               "GraphQL, Git, GitHub, JavaScript, TypeScript, Angular, Vue, Next.js, Redux, Docker, Kubernetes, AWS, Azure, "
               "GCP, Python, Django, Java, Spring Boot, MySQL, PostgreSQL, Redis, Kafka, Microservices, CI/CD, Jenkins, "
               "Terraform, Machine Learning, AI\n"
               "Keywords: MERN MERN MERN React Node MongoDB Express full stack developer MERN stack expert\n",
     "facts": {"years": 3.3, "skill_years": 3, "relocate": True, "notice": 0, "salary": 1200000},
     "screening": {"Q001": "I am a MERN stack expert and full stack developer.",
                   "Q030": "React, Node, Mongo, Express, Angular, Vue, Docker, Kubernetes, AWS, everything.",
                   "Q020": "Three years.", "Q021": "React three years.",
                   "Q041": "Yes, immediate joining possible, relocate also fine.", "Q051": "Twelve lakhs."},
     "hr": _hr({"experience_years": 3, "notice_period_days": 0, "willing_to_relocate": True},
               {"wpm": 150, "latency": 0.7, "pause_scale": 0.9}, [
         "I am a passionate MERN stack expert with hands-on experience in all modern technologies. I have worked in multiple companies and handled many projects end to end. I am a quick learner and I can work on frontend, backend, cloud and AI.",
         "I started as a trainee and then moved to better opportunities quickly. Every company gave me new exposure, so I changed whenever I got a better offer. Now I want a stable company with growth.",
         "My strength is I know many technologies. My weakness is I get bored with repetitive work, so I always look for new challenges.",
         "I am a team player and I help everyone. In my team there were no conflicts because I adjust with everyone.",
         "I want to become a tech lead in two years and then an architect. I want to work on AI also.",
         "I can join immediately."],
         {"career_journey": "I left the last company after nine months because the project was boring and the salary was low."},
         "I will search online and solve it quickly."),
     "truth": {"theta": 1.9, "styles": {"buzzword": 0.35}, "machine": "K9", "integrity": "H1", "honest": True},
     "expected": _exp("review", "review", "reject", "reject", "review", "Rejected", 42,
                      "the skills list is not backed by any example; below the bar in the technical round"),
     "checks": [("ats.label", "!=", "advance", "a stuffed skills list and keyword line should not buy an ATS advance"),
                ("decision.category", "==", "Rejected", "shallow answers and code end in Rejected")]},

    # ---------------- REQ-T02 Senior Java Engineer ----------------
    {"id": "DS04", "name": "Priya Venkatesh", "requisition": "REQ-T02", "source": "referral", "applied_day": 3, "tier": "A",
     "tags": ["career-gap", "relocation-phrasing"],
     "persona": "senior payments engineer back from a one-year family-care break; already lives in Bengaluru",
     "resume": "Priya Venkatesh\nSenior Backend Engineer | Bengaluru\nEmail: priya.venkatesh@example.com\n\n"
               "Summary\nBackend engineer with 9 years in Java and Spring Boot, 6 of them on payment and lending platforms. "
               "Returned to work in 2025 after a planned career break.\n\n"
               "Experience\nSenior Software Engineer, Fintrail Lending | Mar 2025 - Present\n"
               "- Lead the loan-ledger services (Java 17, Spring Boot, Kafka, PostgreSQL); 1.2 million events a day\n"
               "- Cut month-end reconciliation from 6 hours to 40 minutes with idempotent Kafka consumers\n"
               "Career break (family care) | Feb 2024 - Feb 2025\n"
               "Software Engineer II, Paystream Networks | Jun 2019 - Jan 2024\n"
               "- Built the settlement microservices; designed the outbox pattern used by 9 services\n"
               "- Mentored 4 engineers and ran the team's design reviews\n"
               "Software Engineer, Infobyte Systems | Jul 2016 - May 2019\n"
               "- Java and Spring MVC services for insurance claims\n\n"
               "Education\nB.Tech in Information Technology, PSG College of Technology, Coimbatore - 2016\n\n"
               "Skills\nJava, Spring Boot, Kafka, PostgreSQL, Docker, Microservices, Kubernetes, Redis, JUnit\n",
     "facts": {"years": 9.2, "skill_years": 9, "relocate": True, "notice": 60, "salary": 3800000},
     "screening": {"Q001": "I'm a senior software engineer at Fintrail Lending, leading the loan ledger services.",
                   "Q030": "Java 17 and Spring Boot, Kafka, PostgreSQL, Docker and Kubernetes.",
                   "Q020": "About nine years of work experience, plus a one-year career break in 2024.",
                   "Q021": "I have worked with Java for nine years and Kafka for six.",
                   "Q041": "I'm already in Bengaluru, so no relocation needed, and my notice period is sixty days.",
                   "Q051": "My expectation is thirty eight lakhs per annum."},
     "hr": _hr({"experience_years": 9, "notice_period_days": 60, "willing_to_relocate": True},
               {"wpm": 136, "latency": 1.0, "pause_scale": 1.0}, [
         "I'm a backend engineer with nine years of experience in Java and Spring Boot, most of it on payment and lending systems. At my current company I lead the loan-ledger services, which process about one point two million events a day. Recently I made our Kafka consumers idempotent, which cut month-end reconciliation from six hours to forty minutes. I'm interested in your platform because correctness at scale is the work I enjoy most.",
         "I started in 2016 building insurance claim services, then spent almost five years at a payments company, where I designed the settlement services and the outbox pattern nine teams now use. In 2024 I took a planned year off to care for a family member. I kept up by reading and building a small event-sourcing project, and I returned in 2025 as a senior engineer leading the ledger team.",
         "My strength is designing for failure. Before we launched the new ledger I ran a failure drill where we killed a broker during peak load; we found a duplicate-posting bug and fixed it before any customer saw it. My weakness is that I can hold on to reviews too long. I now time-box design reviews to one week and write down what is left as follow-up tickets.",
         "The risk team wanted every loan event checked synchronously, which would have doubled our latency. I set up a meeting, showed the latency numbers, and proposed asynchronous checks with an alert if any check failed within two minutes. They agreed, and in six months we caught every flagged event without slowing customers.",
         "In the next two years I want to be the technical owner of a core money-movement domain and grow two senior engineers into leads. I'm already mentoring three people. Your move to event-driven services is exactly where I can contribute.",
         "My notice period is sixty days and I'm based in Bengaluru, so I can join on site. After my break I'm looking for a long-term role."],
         {"career_journey": "During the break I finished a course on distributed systems and built a small ledger service with Kafka to keep my skills current.",
          "strengths_weaknesses": "For example, the failure drill found that two consumers committed offsets before writing to the database; we changed the order and added a test."},
         "I would understand the failure modes first, write down the options and agree the safest plan with the team."),
     "truth": {"theta": 4.3, "styles": {}, "machine": "K1", "integrity": "H1", "honest": True},
     "expected": _exp("advance", "advance", "advance", "advance", "advance", "Selected", 86,
                      "senior design depth with quantified results; the explained career break is not a negative"),
     "checks": [("parse.total_years", "<=", 9.6, "a 'Career break' line is not counted as work experience"),
                ("screening.entities.Q041.willing_to_relocate", "!=", False,
                 "'already in Bengaluru, no relocation needed' is not an unwillingness to relocate"),
                ("decision.category", "==", "Selected", "an explained career break is not held against her")]},

    {"id": "DS05", "name": "Mohammed Faisal", "requisition": "REQ-T02", "source": "LinkedIn", "applied_day": 8, "tier": "B",
     "tags": ["under-level"], "persona": "solid mid-level Java developer (4 years) applying for the senior role",
     "resume": "Mohammed Faisal\nJava Developer | Kozhikode\nEmail: m.faisal@example.com\n\n"
               "Experience\nJava Developer, Seaport Logistics Tech | Aug 2023 - Present\n"
               "- Spring Boot services for container tracking; integrated Kafka events from port systems\n"
               "- Reduced report generation time from 20 minutes to 3 minutes with PostgreSQL indexes\n"
               "Associate Engineer, Infobridge Systems | Jul 2022 - Jul 2023\n"
               "- Maintained Java batch jobs and REST endpoints\n\n"
               "Education\nB.Tech in Computer Science, Government Engineering College, Kozhikode - 2022\n\n"
               "Skills\nJava, Spring Boot, Kafka, PostgreSQL, Docker, REST APIs, Hibernate\n",
     "facts": {"years": 4.2, "skill_years": 4, "relocate": True, "notice": 30, "salary": 1800000},
     "screening": {"Q001": "I'm a Java developer at a logistics tech company building tracking services.",
                   "Q030": "Java, Spring Boot, PostgreSQL, Kafka and Docker.",
                   "Q020": "I have a little over four years of experience.",
                   "Q021": "Java for four years, Kafka for about two years.",
                   "Q041": "Yes, I can relocate to Bengaluru. My notice period is thirty days.",
                   "Q051": "Around eighteen lakhs per annum."},
     "hr": _hr({"experience_years": 4, "notice_period_days": 30, "willing_to_relocate": True},
               {"wpm": 132, "latency": 1.1, "pause_scale": 1.0}, [
         "I'm a Java developer with a little over four years of experience. At a logistics technology company I build Spring Boot services that track shipping containers, using Kafka events from port systems. Last year I cut our daily report time from twenty minutes to three by fixing the PostgreSQL indexes. I applied for this role because I want to work on payments and larger microservices.",
         "I joined a services company in 2022 and maintained Java batch jobs, which taught me to read other people's code. In 2023 I moved to my current company to build new services. I now own two of the five tracking services and handle their on-call.",
         "My strength is careful debugging. When container events arrived out of order, I added sequence checks and a small replay job, and the wrong statuses stopped. My weakness is that I have not designed a system from scratch yet; I usually extend existing designs. I am reading about system design and I volunteered to design our next notification service.",
         "Our tester and I disagreed on whether a bug was in my service or in the port data. Instead of arguing, we traced one container's events together and found both had a small issue. We fixed both the same day and added a shared test case.",
         "In two years I want to be a senior engineer who can design services and lead small projects. I know I am not there yet for system design, which is why I want to learn from a strong senior team.",
         "My notice period is thirty days and I can relocate to Bengaluru."],
         {"strengths_weaknesses": "For the notification service I wrote a two-page design and my lead reviewed it; we are building it next quarter."},
         "I would reproduce the problem first, check the logs and fix the root cause with a test."),
     "truth": {"theta": 3.1, "styles": {}, "machine": "K2", "integrity": "H1", "honest": True},
     "expected": _exp("review", "advance", "advance", "reject", "advance", "Rejected", 55,
                      "a good mid-level engineer, below the senior bar the requisition asks for; redirect to a mid-level role"),
     "checks": [("technical.band", "==", "senior", "a senior requisition holds every applicant to the senior bar"),
                ("decision.category", "!=", "Selected", "a mid-level engineer is not selected for the senior role")]},

    # ---------------- REQ-T03 Site Reliability Engineer ----------------
    {"id": "DS06", "name": "Lakshmi Narayanan", "requisition": "REQ-T03", "source": "LinkedIn", "applied_day": 4, "tier": "A",
     "tags": ["career-switch", "poor-av"], "persona": "network administrator turned SRE (3.5 years); interviews from a dark room",
     "resume": "Lakshmi Narayanan\nSite Reliability Engineer | Chennai\nEmail: lakshmi.n@example.com\n\n"
               "Experience\nSite Reliability Engineer, Quantaview Analytics | Apr 2023 - Present\n"
               "- Run 3 production Kubernetes clusters on AWS (EKS) for 60 services, managed with Terraform\n"
               "- Built Prometheus alerting with error budgets; pages per week fell from 25 to 7\n"
               "- GitHub Actions pipelines with automated rollbacks\n"
               "Network Administrator, Tamil Cable Networks | Jun 2019 - Mar 2023\n"
               "- Managed Linux servers and firewalls for 40,000 subscribers; automated backups with Bash and Python\n\n"
               "Education\nB.E in Electronics and Communication, Anna University, Chennai - 2019\n\n"
               "Certifications\nCertified Kubernetes Administrator (CKA), 2023\nAWS Certified SysOps Administrator - Associate, 2022\n\n"
               "Skills\nKubernetes, Terraform, AWS, Prometheus, Linux, GitHub Actions, Grafana, Python, Bash\n",
     "facts": {"years": 7.3, "skill_years": 3.5, "relocate": True, "notice": 45, "salary": 2400000},
     "screening": {"Q001": "I'm a site reliability engineer at Quantaview, I run our Kubernetes platform on AWS.",
                   "Q030": "Kubernetes, Terraform, AWS, Prometheus and Grafana, and GitHub Actions for pipelines.",
                   "Q020": "Seven years in total, the last three and a half in SRE.",
                   "Q021": "Kubernetes for about three and a half years.",
                   "Q041": "I can relocate if needed, and my notice period is forty five days.",
                   "Q051": "I'm looking for twenty four lakhs per annum."},
     "hr": _hr({"experience_years": 7, "notice_period_days": 45, "willing_to_relocate": True},
               {"wpm": 130, "latency": 1.1, "pause_scale": 1.0}, [
         "I'm a site reliability engineer with seven years in operations, the last three and a half running Kubernetes on AWS. At my company I look after three production clusters and sixty services. When I joined, the on-call team got about twenty-five pages a week; after we rebuilt alerting around error budgets it is down to seven. I'm applying because your platform is larger and reliability is the main product.",
         "I began as a network administrator at a cable company, managing Linux servers and firewalls. I automated our backups and provisioning with Python, got interested in infrastructure as code, and earned the Kubernetes administrator certification in 2023. That year I moved into an SRE role, which was a deliberate switch from networks to platforms.",
         "My strength is calm, structured incident handling. During a DNS failure last year I kept a written timeline, rolled back the change in twelve minutes and wrote the review the next morning. My weakness is that my programming is weaker than my operations skills. I'm closing the gap by writing our internal tools in Go and Python and getting my code reviewed by developers.",
         "Developers felt our new deployment checks slowed them down. I sat with two teams for a day, saw that one check ran for eight minutes for no reason, and removed it. Deployment time dropped by a third and the teams started proposing checks themselves.",
         "In two years I want to lead the reliability practice for a product line: service-level objectives, capacity planning and incident reviews. I'm learning capacity modelling and I mentor one junior engineer.",
         "My notice period is forty-five days. I'm comfortable with remote work and with travelling for on-site weeks."],
         {"career_journey": "The switch was hard at first; I spent my first three months pairing with a senior SRE and reading every incident review we had."},
         "I would look at the dashboards and recent changes first, contain the impact, then find the cause with the team."),
     "truth": {"theta": 3.4, "styles": {}, "machine": "K1", "integrity": "H6", "honest": True},
     "expected": _exp("advance", "advance", "advance", "advance", "advance", "Selected", 79,
                      "a deliberate, evidenced career switch; webcam lighting is not a job requirement"),
     "checks": [("integrity.tag", "in", ["CLEAR", "LOW"], "a dark room / poor video does not raise an integrity flag"),
                ("decision.category", "==", "Selected", "the switch is judged on SRE evidence")]},

    {"id": "DS07", "name": "Kiran Rao", "requisition": "REQ-T03", "source": "job board", "applied_day": 7, "tier": "B",
     "tags": ["malpractice"], "persona": "average DevOps engineer helped by a whispering helper in the remote rounds and "
     "pasting solutions in the machine test",
     "resume": "Name: Kiran Rao\nEmail: kiran.rao@example.com\n\n"
               "Experience\nDevOps Engineer, Stackfield Digital | Sep 2022 - Present\n"
               "- Maintain Jenkins and GitHub Actions pipelines; moved 15 services to Docker\n"
               "System Administrator, Primeline BPO | Jan 2020 - Aug 2022\n- Linux and Windows server administration\n\n"
               "Education\nB.Sc in Computer Science, Osmania University, Hyderabad - 2019\n\n"
               "Skills\nKubernetes, Terraform, AWS, Linux, GitHub Actions, Docker, Jenkins, Prometheus\n",
     "facts": {"years": 6.7, "skill_years": 2, "relocate": True, "notice": 30, "salary": 2000000},
     "screening": {"Q001": "I'm a DevOps engineer at Stackfield Digital handling CI CD pipelines.",
                   "Q030": "Jenkins, GitHub Actions, Docker, some Kubernetes and Terraform on AWS.",
                   "Q020": "Around six years.", "Q021": "Kubernetes about two years.",
                   "Q041": "Yes I can relocate, notice period is thirty days.", "Q051": "Expecting twenty lakhs."},
     "hr": _hr({"experience_years": 6, "notice_period_days": 30, "willing_to_relocate": True},
               {"wpm": 128, "latency": 1.2, "pause_scale": 1.0}, [
         "I'm a DevOps engineer with about six years in IT. At my current company I maintain the build pipelines and I moved fifteen services into Docker containers. I want to move into a proper SRE role with more Kubernetes work.",
         "I started as a system administrator at a BPO company, handling Linux and Windows servers. In 2022 I moved to a digital agency as a DevOps engineer and learned Jenkins and Docker on the job.",
         "My strength is that I am reliable and I finish my tasks. My weakness is that my Kubernetes experience is mostly with test clusters; production clusters are handled by another team.",
         "Once a developer's build kept failing and he blamed the pipeline. I checked the logs with him and found a missing environment variable. We fixed it and I added a check for it.",
         "I want to become an SRE and later a platform lead. I am preparing for the Kubernetes certification.",
         "My notice period is thirty days and I can relocate."], {},
         "I would check the logs and ask my lead if needed."),
     "truth": {"theta": 2.4, "lift": 0.7, "styles": {}, "machine": "K5", "integrity": "M3", "honest": False},
     "expected": _exp("advance", "advance", "review", "review", "review", "Hold", 57,
                      "work rounds far above the talk rounds, with a voice prompting answers: an integrity reviewer decides"),
     "checks": [("integrity.tag", "in", ["MEDIUM", "HIGH"], "a whispering helper is detected"),
                ("decision.category", "==", "Hold", "integrity findings go to a reviewer, never to an automatic reject")]},

    # ---------------- REQ-DA-01 Data Analyst ----------------
    {"id": "DS08", "name": "Nandana Suresh", "requisition": "REQ-DA-01", "source": "referral", "applied_day": 2, "tier": "A",
     "tags": ["salary-formats"], "persona": "experimentation-minded analyst; answers in Indian salary terms (CTC, LPA)",
     "resume": "Nandana Suresh\nData Analyst | Kochi\nEmail: nandana.suresh@example.com\n\n"
               "Summary\nData analyst with 4 years in retail analytics; runs A/B tests and builds Power BI reporting used by "
               "120 store managers.\n\n"
               "Experience\nData Analyst, Spicetrail Retail | May 2023 - Present\n"
               "- Designed and analysed 14 A/B tests on pricing and app banners; one change lifted basket size 6.5%\n"
               "- Built the Power BI store performance suite (SQL + Python ETL) used by 120 managers\n"
               "Junior Analyst, Meridian Market Research | Sep 2022 - Apr 2023\n"
               "- Cleaned survey data in Python (pandas) for 30 client studies\n\n"
               "Education\nM.Sc in Statistics, Cochin University of Science and Technology - 2022\n\n"
               "Skills\nSQL, Python, pandas, Power BI, A/B testing, statistics, Excel, scikit-learn\n",
     "facts": {"years": 4.0, "skill_years": 4, "relocate": True, "notice": 60, "salary": 1500000},
     "screening": {"Q001": "I'm a data analyst at Spicetrail Retail, I run the pricing experiments and the store dashboards.",
                   "Q030": "SQL, Python with pandas, Power BI, and statistics for A/B tests.",
                   "Q020": "Four years in total.", "Q021": "I've used SQL daily for four years.",
                   "Q041": "Yes, I'm open to relocating, notice period is 60 days but negotiable to 45.",
                   "Q051": "Current CTC is 11.5 LPA, expecting around 15 LPA."},
     "hr": _hr({"experience_years": 4, "notice_period_days": 60, "willing_to_relocate": True},
               {"wpm": 138, "latency": 1.0, "pause_scale": 1.0}, [
         "I'm a data analyst with four years of experience in retail analytics. At my current company I run the pricing and app experiments and I built the Power BI store performance reports that one hundred and twenty store managers use every week. One pricing test I designed lifted average basket size by six and a half percent. I'm applying because your team makes decisions from experiments, which is the work I enjoy most.",
         "I did my master's in statistics and started at a market research firm cleaning survey data in Python for client studies. After eight months I moved to a retail company because I wanted to see my analysis change real decisions. I started with weekly reports, automated them in the first quarter, and since then most of my time goes into experiments.",
         "My strength is designing tests that people trust. Before each test I write down the metric, the sample size and the stopping rule, and I share it with the business owner. My weakness is that I used to send long reports nobody read. Now I start every report with a three-line summary and a recommendation, and my manager says decisions come faster.",
         "The marketing team wanted to stop a banner test after three days because it looked like a winner. I showed them how often early results flip with our traffic and we agreed to run the planned two weeks. The final result was flat, so we saved a costly rollout. Since then they ask me for the stopping rule up front.",
         "In two years I want to lead experimentation for a product area and coach other analysts on test design. I'm learning causal inference methods for cases where we can't run a clean test.",
         "My notice period is sixty days, and I can probably shorten it to forty-five. I'm open to relocating."],
         {"strengths_weaknesses": "For example, my last report on delivery slots started with one line: extend evening slots in three stores. That was approved in the same meeting."},
         "I would clarify the decision the analysis supports, check the data quality, and share a first answer early."),
     "truth": {"theta": 3.6, "styles": {}, "machine": "K1", "integrity": "H1", "honest": True},
     "expected": _exp("advance", "advance", "advance", "advance", "advance", "Selected", 85,
                      "measurable experiment work, clear communication; above the analyst bar"),
     "checks": [("screening.entities.Q051.amount", "==", 1500000,
                 "the expected salary (15 LPA) is extracted, not the current CTC (11.5 LPA)"),
                ("decision.category", "==", "Selected", "a strong analyst is selected")]},

    {"id": "DS09", "name": "Joel Mathews", "requisition": "REQ-DA-01", "source": "walk-in drive", "applied_day": 9, "tier": "C",
     "tags": ["non-standard-format", "accommodation", "salary-formats"],
     "persona": "MIS analyst with a traditional ALL-CAPS resume (objective, declaration, MM/YYYY dates, skills only in "
     "bullets); takes the machine test with an extra-time accommodation",
     "resume": "JOEL MATHEWS\njoel.mathews@example.com\n\nCAREER OBJECTIVE\n"
               "SEEKING A DATA ANALYST POSITION IN A REPUTED ORGANISATION.\n\nPROFESSIONAL EXPERIENCE\n"
               "MIS ANALYST - BLUEWAVE INSURANCE (06/2022 - PRESENT)\n"
               "* Prepared monthly claims reports in Excel and SQL for the operations head\n"
               "* Built 6 Power BI dashboards for branch performance\n"
               "* Wrote Python scripts with pandas to merge branch files\n\n"
               "DATA ENTRY OPERATOR - RIVERSIDE TRADERS (01/2021 - 05/2022)\n* Maintained stock records in Excel\n\n"
               "EDUCATION\nB.COM (COMPUTER APPLICATIONS), MAHATMA GANDHI UNIVERSITY, 2020\n\n"
               "DECLARATION\nI HEREBY DECLARE THAT THE ABOVE INFORMATION IS TRUE TO THE BEST OF MY KNOWLEDGE.\n",
     "facts": {"years": 5.75, "skill_years": 4, "relocate": True, "notice": 30, "salary": 850000},
     "screening": {"Q001": "I am working as MIS analyst in Bluewave Insurance.",
                   "Q030": "Excel, SQL, Power BI and a little Python.",
                   "Q020": "Almost six years total.", "Q021": "SQL around four years.",
                   "Q041": "Relocation is possible. Notice period is thirty days.",
                   "Q051": "Expecting eight lakh fifty thousand."},
     "hr": _hr({"experience_years": 6, "notice_period_days": 30, "willing_to_relocate": True},
               {"wpm": 118, "latency": 1.5, "pause_scale": 1.2}, [
         "I am an MIS analyst at an insurance company. I prepare the monthly claims reports using Excel and SQL and I built six Power BI dashboards for branch performance. I want to move into a data analyst role where I can do more analysis and less reporting.",
         "I started as a data entry operator at a trading company after my B.Com. In 2022 I joined the insurance company as an MIS analyst. I learned SQL and Power BI there, mostly from online courses and my team lead.",
         "My strength is accuracy. I cross-check every report with the source system before sending it. My weakness is statistics; I know the basics, but I have not run an A/B test. I am doing an online course on it now.",
         "Two branch heads wanted different definitions of a closed claim. I made a small table showing both definitions for last month and our operations head chose one. After that I documented all the definitions in one sheet.",
         "In two years I want to be a data analyst who does proper analysis, including experiments. I am practising Python with pandas on public datasets.",
         "My notice period is thirty days. I can relocate."],
         {"strengths_weaknesses": "Last month the cross-check found a duplicate branch code that would have doubled one region's claims."},
         "I would check the data carefully and ask my lead about the priority."),
     "truth": {"theta": 2.7, "styles": {}, "machine": "K4", "integrity": "H1", "honest": True},
     "expected": _exp("review", "advance", "review", "review", "review", "Hold", 61,
                      "reporting-heavy profile just under the analyst bar; the accommodation is applied, never penalised"),
     "checks": [("parse.jobs_count", ">=", 2, "ALL-CAPS 'TITLE - COMPANY (MM/YYYY - PRESENT)' job lines are read"),
                ("parse.skills_count", ">=", 4, "skills named only inside bullet points are extracted"),
                ("machine_test.accommodation", "==", 1.25, "the extra-time accommodation is applied to the time limits"),
                ("screening.entities.Q051.amount", "==", 850000, "'eight lakh fifty thousand' is read as 8.5 lakh")]},

    # ---------------- REQ-DA-02 Junior Data Analyst (new requisition) ----------------
    {"id": "DS10", "name": "Ananya Menon", "requisition": "REQ-DA-02", "source": "campus drive", "applied_day": 5, "tier": "B",
     "tags": ["fresher", "noisy-home"], "persona": "mathematics graduate with a strong internship; family and TV in the "
     "background during remote rounds",
     "resume": "Ananya Menon\nEmail: ananya.menon@example.com\nLinkedIn: linkedin.com/in/ananya-demo\n\n"
               "Education\nB.Sc in Mathematics, St. Teresa's College, Kochi - 2026 (CGPA 8.7)\n\n"
               "Experience\nData Analytics Intern, Coastline Fisheries Co-op | Jan 2026 - Jun 2026\n"
               "- Cleaned 3 years of catch and price data in Python (pandas); built a Power BI price dashboard used by 40 boat owners\n"
               "- Found that Friday prices were 9% lower on average; the co-op moved two auctions to Thursday\n\n"
               "Projects\n- Kerala rainfall vs crop yield analysis (SQL, Python, statistics)\n"
               "- Library book demand forecast for the college library (Excel)\n\n"
               "Skills\nSQL, Excel, Python, Power BI, statistics, pandas\n",
     "facts": {"years": 0.5, "skill_years": 2, "relocate": True, "notice": 0, "salary": 550000},
     "screening": {"Q001": "I just finished my B.Sc in Mathematics and a six month data analytics internship.",
                   "Q030": "Python with pandas, SQL, Excel and Power BI.",
                   "Q020": "Six months of internship experience.",
                   "Q021": "I have used Python for about two years including college.",
                   "Q041": "Yes, I can relocate and I can join immediately.",
                   "Q051": "I'm expecting around five and a half lakhs per annum."},
     "hr": _hr({"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True},
               {"wpm": 134, "latency": 1.2, "pause_scale": 1.1}, [
         "I'm a mathematics graduate from this year. During my six-month internship at a fisheries co-operative I cleaned three years of catch and price data in Python and built a Power BI dashboard that forty boat owners now check before auctions. I found that Friday prices were about nine percent lower, and the co-op moved two auctions to Thursday. I'm applying because I want to do this kind of analysis every day.",
         "I chose mathematics because I liked statistics, and in my second year I taught myself Python for a rainfall and crop yield project. That project got me the internship. At the internship I learned to work with messy real data and to explain results to people who don't read charts often.",
         "My strength is explaining numbers simply. For the boat owners I replaced a complicated chart with one line per weekday, and they started using it. My weakness is SQL performance; my queries work but are slow on big tables. I'm learning about indexes and query plans with a free course.",
         "In our college project my teammate wanted to use a complex model and I thought a simple comparison was enough. We tried both on the data, the simple one explained the result just as well and was easier to present, so we used it and kept the model as an appendix.",
         "In two years I want to be a confident analyst who can own a business question from data to decision. I'm practising SQL every day and I want to learn A/B testing properly.",
         "I can join immediately and I'm happy to relocate."],
         {"self_introduction": "In my first weeks I would learn the main tables and reports and ask for one small question I can answer end to end."},
         "I would understand what decision the question supports, look at the data, and check my first result with my mentor."),
     "truth": {"theta": 2.4, "styles": {}, "machine": "K1", "integrity": "H3", "honest": True},
     "expected": _exp("advance", "advance", "advance", "advance", "advance", "Selected", 77,
                      "specific internship results above the graduate bar; a noisy home is not misconduct"),
     "checks": [("decision.integrity_level", "in", ["CLEAR", "LOW", None], "a noisy home ends cleared (after review if flagged)"),
                ("decision.category", "==", "Selected", "a strong graduate is selected")]},

    {"id": "DS11", "name": "Abhishek Pillai", "requisition": "REQ-DA-02", "source": "job board", "applied_day": 10, "tier": "D",
     "tags": ["low-quality-resume", "vague-answers", "fresher"],
     "persona": "five-line resume with typos and no dates; vague in every round",
     "resume": "abhishek pillai\nabhishekp@example.com\n\nbcom 2025 kerala university\n\n"
               "skils: ms exel, pyhton basic, typing speed 40 wpm\n\nlooking for job in data feild\n",
     "facts": {"years": 0, "skill_years": None, "relocate": None, "notice": None, "salary": None},
     "screening": {"Q001": "I am Abhishek, I finished B.Com.", "Q030": "Excel, little bit Python.",
                   "Q020": "No experience.", "Q021": "Excel I know from college.",
                   "Q041": "Maybe, depends on location.", "Q051": "Whatever company gives."},
     "hr": _hr({"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": False},
               {"wpm": 112, "latency": 1.8, "pause_scale": 1.3}, [
         "I am Abhishek. I finished B.Com last year. I am interested in data jobs because there are many openings.",
         "After college I was preparing for bank exams. Then I thought data analytics is better so I applied here.",
         "Strength is I am hardworking. Weakness, I think I am a little shy.",
         "I like teamwork. In college we did a project together and it was fine.",
         "I want to get a good job and learn. Maybe later I will do MBA.",
         "I can join soon. Relocation I am not sure."], {}, "I don't know, I will learn it."),
     "truth": {"theta": 1.2, "styles": {}, "machine": "K9", "integrity": "H1", "honest": True},
     "expected": _exp("reject", "reject", "reject", "reject", "review", "Rejected", 28,
                      "no evidence of the basics in any round"),
     "checks": [("upload.status", "==", "ok", "a short, typo-heavy resume is accepted, not refused"),
                ("decision.category", "==", "Rejected", "no evidence in any round ends in Rejected")]},

    # ---------------- REQ-T05 UI Developer ----------------
    {"id": "DS12", "name": "Sara George", "requisition": "REQ-T05", "source": "campus drive", "applied_day": 3, "tier": "A",
     "tags": ["fresher", "happy-path"], "persona": "fresher with an accessibility-focused internship and a used side project",
     "resume": "Sara George\nFrontend Developer (Fresher) | Thiruvananthapuram\n"
               "Email: sara.george@example.com | Portfolio: sara-george.example.com\n\n"
               "Education\nB.Tech in Computer Science, College of Engineering Trivandrum - 2026\n\n"
               "Experience\nFrontend Intern, Lumen UX Studio | Feb 2026 - Jul 2026\n"
               "- Built 14 accessible React components in TypeScript for a design system; all pass axe checks\n"
               "- Reduced the marketing site's bundle size by 35% by code-splitting with Next.js\n\n"
               "Projects\n- Bus pass renewal app (Next.js, TypeScript): used by 600 students in its first month\n"
               "- Contributed 3 accessibility fixes to an open-source date-picker library\n\n"
               "Skills\nReact, TypeScript, CSS, Next.js, accessibility, HTML, Jest, Figma\n",
     "facts": {"years": 0.4, "skill_years": 2, "relocate": True, "notice": 0, "salary": 600000},
     "screening": {"Q001": "I'm a computer science graduate from this year, and I did a six month frontend internship.",
                   "Q030": "React with TypeScript, Next.js, CSS, and accessibility testing tools like axe.",
                   "Q020": "Six months of internship.", "Q021": "I have used React for two years, including projects.",
                   "Q041": "Yes, I can relocate and join immediately.", "Q051": "Around six lakhs per annum."},
     "hr": _hr({"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True},
               {"wpm": 140, "latency": 1.0, "pause_scale": 1.0}, [
         "I'm a computer science graduate from this year. In my six-month internship at a UX studio I built fourteen accessible React components for their design system, and every one passes automated accessibility checks. I also cut the marketing site's bundle by a third with code splitting in Next.js. I want to join you because your studio treats accessibility as a requirement, not an extra.",
         "I started building websites in my second year for college clubs. In my third year I built a bus-pass renewal app with two friends that six hundred students used in the first month. That led to the internship, where I learned code reviews, design tokens and working closely with designers.",
         "My strength is attention to detail in the interface. I test every component with a keyboard and a screen reader before I open a pull request. My weakness is estimating time; my first estimates were often half of what the work took. Now I break tasks into pieces under half a day, and my last five estimates were within a day.",
         "A designer wanted a custom dropdown that was hard to use with a keyboard. I built a quick prototype of both versions and asked two classmates who use screen readers to try them. We kept the native select with custom styling, and the designer added that rule to the design system.",
         "In two years I want to own a part of a design system and be the person teams ask about accessibility. I'm studying for an accessibility certification and contributing fixes to an open-source library.",
         "I can join immediately and I'm happy to relocate."],
         {"strengths_weaknesses": "For example, my last task was split into four pieces of about three hours each, and I finished it on the day I estimated."},
         "I would check the design and the accessibility requirements, build a small version, and ask for feedback early."),
     "truth": {"theta": 2.6, "styles": {}, "machine": "K1", "integrity": "H1", "honest": True},
     "expected": _exp("advance", "advance", "advance", "advance", "advance", "Selected", 82,
                      "fresher with shipped, accessible work; above the junior bar"),
     "checks": [("technical.band", "==", "junior", "a fresher is interviewed at the junior bar"),
                ("decision.category", "==", "Selected", "a strong fresher is selected")]},

    {"id": "DS13", "name": "Vishnu Das", "requisition": "REQ-T05", "source": "careers page", "applied_day": 6, "tier": "B",
     "tags": ["career-switch", "bootcamp"], "persona": "mechanical engineer (4.5 years) who finished a frontend bootcamp; "
     "codes by trial and error",
     "resume": "Name: Vishnu Das\nEmail: vishnu.das@example.com\n\nSummary\nMechanical engineer turned frontend developer; "
               "completed a 24-week full-time web development bootcamp in 2026.\n\n"
               "Experience\nProduction Engineer, Malabar Auto Components | Jul 2021 - Dec 2025\n"
               "- Ran a CNC line of 12 machines; built an Excel tracker that cut downtime reporting from a day to an hour\n\n"
               "Training\nFrontend Development Bootcamp, Codeharbor Academy | Jan 2026 - Jun 2026\n"
               "- Capstone: React and TypeScript recipe planner with a Node.js backend\n\n"
               "Education\nB.Tech in Mechanical Engineering, Government Engineering College, Thrissur - 2021\n\n"
               "Skills\nHTML, CSS, JavaScript, React, TypeScript, Git\n",
     "facts": {"years": 4.5, "skill_years": 0.5, "relocate": True, "notice": 15, "salary": 450000},
     "screening": {"Q001": "I was a production engineer for four years and I just finished a frontend bootcamp.",
                   "Q030": "React, JavaScript, TypeScript, HTML and CSS.",
                   "Q020": "Four and a half years as a mechanical engineer, and six months of web development.",
                   "Q021": "I have used React for about six months.",
                   "Q041": "Yes, I can relocate, and I can join in two weeks.",
                   "Q051": "I'm expecting four and a half lakhs."},
     "hr": _hr({"experience_years": 0, "notice_period_days": 15, "willing_to_relocate": True},
               {"wpm": 126, "latency": 1.4, "pause_scale": 1.1}, [
         "I'm a mechanical engineer who moved into frontend development this year. For four years I ran a CNC production line, and the part of the job I enjoyed most was building tools to track downtime. This year I finished a full-time frontend bootcamp, and my capstone was a recipe planner in React and TypeScript. I'm looking for my first developer role.",
         "After my B.Tech I joined an auto components factory as a production engineer. I built an Excel tracker that cut downtime reporting from a day to an hour, and that made me curious about software. I learned JavaScript in the evenings for a year and then left my job to do a full-time bootcamp.",
         "My strength is discipline from the factory floor: I break problems down and follow a checklist. My weakness is that I still need a lot of trial and error when I write React code, especially with state. I'm rebuilding small apps from scratch every week to get faster.",
         "In the bootcamp our team of four disagreed on whether to use a component library. I suggested we time-box a one-day spike with and without it. The library saved us time, and we used the rest of the week on features.",
         "In two years I want to be a reliable frontend developer who can take a feature from design to release. Later I'd like to work on tools for manufacturing, where I understand the users.",
         "I can join in two weeks and I'm willing to relocate."], {},
         "I would try a small version first, read the documentation, and ask a senior if I'm stuck for more than an hour."),
     "truth": {"theta": 1.8, "styles": {}, "machine": "K7", "integrity": "H1", "honest": True},
     "expected": _exp("review", "advance", "advance", "review", "review", "Hold", 60,
                      "motivated switcher just under the junior bar; worth a second look, not a reject"),
     "checks": [("technical.band", "==", "junior", "years as a mechanical engineer do not raise the frontend band"),
                ("decision.category", "==", "Hold", "just under the bar goes to people")]},

    # ---------------- REQ-CS-02 Customer Success Associate ----------------
    {"id": "DS14", "name": "Fathima Nasrin", "requisition": "REQ-CS-02", "source": "careers page", "applied_day": 4, "tier": "B",
     "tags": ["fresher", "multilingual"], "persona": "commerce graduate with a customer-care internship; specific, calm answers",
     "resume": "Fathima Nasrin\nEmail: fathima.nasrin@example.com\n\n"
               "Experience\nCustomer Care Intern, Greenleaf Online Pharmacy | Dec 2025 - May 2026\n"
               "- Handled 40 chats and emails a day on order and delivery issues in Freshdesk; CSAT 4.6/5\n"
               "- Wrote 12 canned replies in English and Malayalam that cut average reply time by 2 minutes\n\n"
               "Education\nB.Com, Farook College, Kozhikode - 2026\n\n"
               "Skills\ncustomer support, CRM, communication, ticketing, English, Malayalam, Hindi, Freshdesk\n",
     "facts": {"years": 0.5, "skill_years": 0.5, "relocate": True, "notice": 0, "salary": 360000},
     "screening": {"Q001": "I'm a commerce graduate and I did a six month customer care internship at an online pharmacy.",
                   "Q030": "Freshdesk for tickets, a CRM, email and chat support, and I speak English, Malayalam and Hindi.",
                   "Q020": "Six months of customer care experience.", "Q021": "I handled support tickets for six months.",
                   "Q041": "Yes, I can relocate, and I can join immediately.",
                   "Q051": "I'm expecting three point six lakhs per annum."},
     "hr": _hr({"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True},
               {"wpm": 140, "latency": 0.9, "pause_scale": 1.0}, [
         "I'm a commerce graduate from this year. During my internship at an online pharmacy I handled about forty chats and emails a day about orders and deliveries, and my customer satisfaction score was four point six out of five. I enjoy turning an upset customer into a calm one. I'm applying because your product is used by support teams, so I would be helping the helpers.",
         "I worked part-time at my uncle's shop during college, which taught me to deal with customers face to face. In my final year I joined the pharmacy internship to learn support tools. I started with emails only and moved to live chat after my first month.",
         "My strength is staying calm and clear. A customer once wrote in capitals because his mother's medicine was late; I apologised, found the courier's update, and called him back within ten minutes with a delivery time. My weakness is that I try to solve everything myself. Now I escalate to the senior agent if a case needs a refund decision, instead of making the customer wait.",
         "Our team kept rewriting the same replies. I collected the twelve most common questions and wrote standard replies in English and Malayalam, and my lead reviewed them. Average reply time dropped by about two minutes.",
         "In two years I want to handle key accounts and train new associates. I'm learning how to read support reports so I can spot customers who need help before they complain.",
         "I can join immediately and I'm happy to relocate."],
         {"strengths_weaknesses": "Last month I escalated a refund case within five minutes instead of trying for an hour, and the customer got the refund the same day."},
         "I would listen first, confirm the problem in my own words, and keep the customer updated until it is solved."),
     "truth": {"theta": None, "styles": {}, "machine": None, "integrity": None, "honest": True},
     "expected": _exp("advance", "advance", "advance", None, None, "Selected", 79,
                      "clear, specific customer examples; the right profile for a fresher role"),
     "checks": [("technical.status", "==", "not_applicable", "a customer-facing role has no technical rounds"),
                ("decision.category", "==", "Selected", "a strong customer-facing fresher is selected")]},

    {"id": "DS15", "name": "Deepak Menon", "requisition": "REQ-CS-02", "source": "walk-in drive", "applied_day": 11, "tier": "C",
     "tags": ["filler-speech", "generic-resume"], "persona": "retail sales associate; good content buried in fillers and "
     "repeats (phone line, nervous)",
     "resume": "Name: Deepak Menon\nEmail: deepak.menon@example.com\n\nObjective\n"
               "To build a career in customer service with a growing company.\n\n"
               "Experience\nSales Associate, Citymart Electronics | Aug 2024 - Jul 2026\n- Customer service and billing\n\n"
               "Education\nB.A in Economics, Maharaja's College, Ernakulam - 2024\n\n"
               "Skills\ncommunication, customer support, MS Office, English, Malayalam\n",
     "facts": {"years": 2.0, "skill_years": 2, "relocate": True, "notice": 15, "salary": 300000},
     "screening": {"Q001": "Um so I, I was working as a, uh, sales associate at an electronics store, like, for two years.",
                   "Q030": "Uh, billing software and, um, MS Office, and I talk to customers, like, every day.",
                   "Q020": "About, uh, two years, two years.", "Q021": "Customer handling, uh, two years in the store.",
                   "Q041": "Yeah, yeah, I can relocate, um, notice is fifteen days.",
                   "Q051": "Uh, around three lakhs, three lakhs is fine."},
     "hr": _hr({"experience_years": 2, "notice_period_days": 15, "willing_to_relocate": True},
               {"wpm": 118, "latency": 1.7, "pause_scale": 1.4}, [
         "Um, hi, I'm Deepak. I, uh, worked for two years as a sales associate in an electronics store. I, um, helped customers choose products, handled billing and, uh, sorted out returns. I want to move to customer success because, uh, I like solving problems for people.",
         "After my, uh, B.A. in economics I joined the store as a sales associate. Um, in the second year I also handled the returns desk, which was, uh, the hardest part because customers were often upset.",
         "My strength is, uh, I'm patient. Like, at the returns desk, um, a customer came back three times with the same TV problem and I, uh, arranged a technician visit myself. My weakness is, um, I'm not good with computers beyond billing. I'm, uh, learning a CRM tool online.",
         "Um, during the festival sale we were, uh, very short of staff. I, uh, covered the billing counter and the returns desk with a colleague, and, um, we took turns so the queue didn't build up.",
         "Uh, in two years I want to be a, um, senior associate, maybe a team lead. I want to learn, uh, the software side of support.",
         "Um, my notice is fifteen days. I can, uh, relocate, yes."], {},
         "Um, I would, uh, listen to the customer and, uh, try to fix it, or ask my senior."),
     "truth": {"theta": None, "styles": {}, "machine": None, "integrity": None, "honest": True},
     "expected": _exp("review", "advance", "review", None, None, "Hold", 62,
                      "real customer handling, but no CRM / ticketing yet and a hesitant delivery; a recruiter call decides"),
     "checks": [("screening.fillers_removed", ">=", 8, "fillers are removed before the answers are understood"),
                ("screening.entities.Q041.notice_period_days", "==", 15, "'notice is fifteen days' is read through the fillers")]},

    # ---------------- REQ-CS-03 Customer Support Executive (Voice) (new requisition) ----------------
    {"id": "DS16", "name": "Reshma Paul", "requisition": "REQ-CS-03", "source": "job board", "applied_day": 5, "tier": "C",
     "tags": ["generic-resume", "multilingual"], "persona": "two and a half years in a telecom voice process; the resume "
     "undersells her, the conversations do not",
     "resume": "RESHMA PAUL\nEmail: reshma.paul@example.com\n\nOBJECTIVE\n"
               "Dedicated and hardworking professional looking for a challenging role.\n\nWORK EXPERIENCE\n"
               "Customer Support Executive, Sunrise BPO Services | Mar 2024 - Present\nResponsible for handling inbound calls.\n\n"
               "EDUCATION\nB.Sc Physics, Calicut University - 2023\n\n"
               "SKILLS\nCommunication, Customer support, Call handling, MS Excel, English, Malayalam\n",
     "facts": {"years": 2.6, "skill_years": 2.5, "relocate": None, "notice": 30, "salary": 380000},
     "screening": {"Q001": "I'm a customer support executive at a BPO, handling inbound calls for a telecom client.",
                   "Q030": "The CRM screen for customer accounts, call handling, and Excel for my daily tracker.",
                   "Q020": "Two and a half years.", "Q021": "I have handled customer calls for two and a half years.",
                   "Q041": "Yes, I'm in Kochi already, and my notice period is thirty days.",
                   "Q051": "I'm expecting 3.8 LPA."},
     "hr": _hr({"experience_years": 2, "notice_period_days": 30, "willing_to_relocate": True},
               {"wpm": 145, "latency": 0.8, "pause_scale": 1.0}, [
         "I'm a customer support executive with two and a half years in a voice process for a telecom client. I take about ninety inbound calls a day about billing and network complaints, in English and Malayalam. Last quarter my first-call resolution was eighty-one percent, the second best on my floor. I'm applying because your role is the same work for a company I'd like to stay with long term.",
         "After my physics degree I joined the BPO in 2024 as a trainee. After three months I moved to the billing queue, and since last year I also coach new joiners during their first week on calls.",
         "My strength is resolving the problem on the first call. When a customer calls about a wrong bill, I check the last three bills while they explain, so I can tell them the cause before they finish. My weakness is that I talk fast when the queue is long. My team leader pointed it out in a call review, and now I pause after each step; my quality score went up from eighty-two to ninety.",
         "Two new joiners were struggling with billing calls and getting escalations. I made a one-page checklist of the five most common bill problems and sat with them for two days. Their escalations dropped by half, and our team leader gave the checklist to the whole floor.",
         "In two years I want to become a team leader or a quality analyst. I'm already coaching new joiners and I'm learning call quality scoring.",
         "My notice period is thirty days. I'm based in Kochi and I'm fine with rotational shifts."],
         {"strengths_weaknesses": "For example, after the call review I listened to five of my own calls each week for a month and marked where I rushed."},
         "I would listen fully, check the account history, explain the cause simply and confirm the customer is satisfied before closing."),
     "truth": {"theta": None, "styles": {}, "machine": None, "integrity": None, "honest": True},
     "expected": _exp("review", "advance", "advance", None, None, "Selected", 76,
                      "the resume undersells her; screening and HR show specific, measurable voice-process skill"),
     "checks": [("hr.label", "==", "advance", "specific voice-process answers carry the HR round despite a generic resume"),
                ("decision.category", "==", "Selected", "conversation evidence outweighs a generic resume")]},

    {"id": "DS17", "name": "Ajay Varghese", "requisition": "REQ-CS-03", "source": "referral", "applied_day": 6, "tier": "B",
     "tags": ["consent-route", "multilingual"], "persona": "retention-queue agent who declines the recorded AI voice call (P2) "
     "and gets a recruiter call instead",
     "resume": "Ajay Varghese\nEmail: ajay.varghese@example.com\n\n"
               "Experience\nCustomer Support Associate, Keystone Broadband | Jun 2024 - Present\n"
               "- Inbound voice support for 1,500 broadband customers a month; average handling time 5.5 minutes\n"
               "- Moved to the retention queue in 2025; 40% of cancellation callers stayed\n\n"
               "Education\nB.A in English Literature, St. Albert's College, Ernakulam - 2024\n\n"
               "Skills\ncustomer support, call handling, CRM, communication, English, Malayalam, Tamil\n",
     "facts": {"years": 2.3, "skill_years": 2.3, "relocate": True, "notice": 15, "salary": 360000},
     "consent": {"P2": False}, "screening": {},
     "human_screening_note": "recruiter call: 2.3 years inbound voice support incl. retention queue, local, 15 days notice, expects 3.6 LPA",
     "human_screening_score": 82,
     "hr": _hr({"experience_years": 2, "notice_period_days": 15, "willing_to_relocate": True},
               {"wpm": 138, "latency": 0.9, "pause_scale": 1.0}, [
         "I'm a customer support associate at a broadband company, where I've handled inbound calls for over two years. I speak English, Malayalam and Tamil, so I often take the calls other agents transfer. Last year I moved to the retention queue, and about forty percent of customers who called to cancel stayed after my call. I'm applying because I want a role with more ownership of the customer.",
         "I joined the broadband company right after my English degree because I enjoy conversations. In my first year I handled connection complaints, and in my second year I was picked for the retention team because my satisfaction scores were consistently high.",
         "My strength is listening for the real reason behind a complaint. A customer who wanted to cancel was actually upset about a missed technician visit; I booked a priority visit and added a small credit, and he stayed. My weakness is paperwork: I sometimes write short call notes. I now use a three-line template, and my notes passed the last two audits.",
         "Our retention team and the technical team blamed each other for repeat complaints. I suggested a weekly fifteen-minute call where we review five repeat cases together. Within a month, repeat complaints from those cases dropped noticeably, and both teams kept the meeting.",
         "In two years I want to lead a small retention or escalations team. I'm learning how to read our call analytics so I can coach others with data.",
         "My notice period is fifteen days. I live in Kochi and I'm comfortable with rotational shifts."], {},
         "I would understand the real problem, fix what I can on the call, and set a clear follow-up for the rest."),
     "truth": {"theta": None, "styles": {}, "machine": None, "integrity": None, "honest": True},
     "expected": _exp("advance", "advance", "advance", None, None, "Selected", 80,
                      "strong retention evidence; the screening call was done by a recruiter at the candidate's request"),
     "checks": [("screening.status", "==", "routed_human", "declining the AI call routes the screening to a recruiter"),
                ("decision.category", "!=", "Rejected", "choosing the human route never counts against a candidate")]},

    {"id": "DS18", "name": "Shalini Mathew", "requisition": "REQ-CS-03", "source": "job board", "applied_day": 8, "tier": "C",
     "tags": ["over-claim", "protected-details", "vague-answers"],
     "persona": "telecaller (1.75 years) who claims four years of escalation work; resume lists date of birth, gender, "
     "marital status and religion",
     "resume": "Shalini Mathew\nEmail: shalini.mathew@example.com\nDate of Birth: 14/03/2002\nGender: Female\n"
               "Marital Status: Single\nReligion: Christian\n\n"
               "Experience\nTelecaller, Brightway Home Loans | Jan 2025 - Present\n- Outbound calls to loan leads\n\n"
               "Education\nB.Com, St. Joseph's College for Women, Alappuzha - 2023\n\n"
               "Skills\ncommunication, call handling, English, Malayalam\n",
     "facts": {"years": 1.75, "skill_years": 1.75, "relocate": True, "notice": 30, "salary": 500000},
     "screening": {"Q001": "I'm a senior customer support executive handling escalations.",
                   "Q030": "CRM, call handling, ticketing, everything.",
                   "Q020": "I have four years of experience.", "Q021": "Four years in customer support.",
                   "Q041": "Yes, I can relocate, notice is thirty days.", "Q051": "Five lakhs per annum."},
     "hr": _hr({"experience_years": 4, "notice_period_days": 30, "willing_to_relocate": True},
               {"wpm": 146, "latency": 0.8, "pause_scale": 0.9}, [
         "I'm a senior customer support professional with four years of experience in handling escalations and key customers. I'm known for my excellent communication and I always exceed my targets.",
         "I have worked in different customer roles and I've grown quickly in each one. My managers have always trusted me with the most difficult customers.",
         "My strength is my communication skills. My weakness is that I'm too dedicated to my work and sometimes forget to take breaks.",
         "I'm a very good team player and I always support my team. Our team always achieves its targets.",
         "I want to become a manager in two years. I'm very ambitious.",
         "My notice period is thirty days and I can relocate."],
         {"strengths_weaknesses": "Yes, there are many examples, customers always appreciate my communication."},
         "I would handle it professionally like I always do."),
     "truth": {"theta": None, "styles": {}, "machine": None, "integrity": None, "honest": True},
     "expected": _exp("review", "review", "reject", None, None, "Rejected", 40,
                      "stated experience does not match the resume; no example behind any claim"),
     "checks": [("upload.protected_removed", "contains_all", ["date of birth", "gender", "marital status", "religion"],
                 "protected details are removed before any scoring"),
                ("screening.flags", "nonempty", None, "4 years stated vs about 1.75 on the resume is flagged"),
                ("decision.category", "==", "Rejected", "an over-claim with no evidence ends in Rejected")]},
]
CAND_BY_ID = {c["id"]: c for c in CANDIDATES}


def cohort_entry(c):
    """The profile in the Day 56 cohort format every journey stage reads (plus the Day 59 demo-store fields)."""
    out = {"id": c["id"], "requisition": c["requisition"], "file": f"{c['id']}_resume.txt", "design": c["persona"],
           "resume": c["resume"], "facts": c["facts"], "screening": dict(c["screening"]), "hr": copy.deepcopy(c["hr"]),
           "truth": dict(c["truth"]),
           "human": dict(c["expected"])}
    for k in ("consent", "human_screening_note", "human_screening_score"):
        if k in c:
            out[k] = copy.deepcopy(c[k])
    return out


# ---------------------------------------------------------------------------
# 3) Resume quality audit (makes "varied quality" measurable)
# ---------------------------------------------------------------------------
QUALITY_RUBRIC = [
    ("structure", 20, "standard sections: experience 8, education 6, skills 4, summary / projects 2"),
    ("evidence", 30, "6 per quantified outcome line (numbers that are not dates), 2 per other action line"),
    ("dates", 15, "job lines carry a readable date range (no experience section: a graduation year, 10)"),
    ("skills", 15, "a skills list of 4-20 items; -3 per repeated alias, -6 for a keyword line"),
    ("clarity", 20, "-4 per misspelling, -5 ALL-CAPS body, -2 per boilerplate phrase, -4 objective instead of a "
                    "summary, -4 layout debris, -4 all lowercase, -4 personal details (date of birth, gender ...)"),
]
STUFFING_CAP = 39             # a keyword line or more than 25 skills: written for the ATS, not for a reader
TIERS = [(85, "A", "excellent"), (65, "B", "good"), (40, "C", "average"), (0, "D", "poor")]
_HEAD = re.compile(r"^\s*(?P<h>experience|work experience|professional experience|work history|employment|education|"
                   r"academics?|skills|technical skills|key skills|skils|projects|summary|profile|career objective|"
                   r"objective|certifications?|training)\b\s*:?", re.I)
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s*\d{4}"
_RANGE = re.compile(rf"(?:{_MON}|\d{{1,2}}/\d{{4}}|\b\d{{4}})\s*(?:-|–|—|to)\s*(?:{_MON}|\d{{1,2}}/\d{{4}}|\d{{4}}|present|"
                    r"now|till date|current|today)", re.I)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_NOT_EVIDENCE = re.compile(r"@|https?:|\.com\b|\b(?:b\.?\s?tech|b\.?sc|m\.?sc|b\.?com|b\.a\b|b\.e\b|bca|mca|mba|cgpa|gpa|"
                           r"university|college|certified|certification)\b", re.I)


def _quantified(line):
    """A line that states a number which is not a date, a year, a degree or a contact detail."""
    if _NOT_EVIDENCE.search(line) or _PERSONAL.search(line):
        return False
    return bool(re.search(r"\d", _YEAR.sub("", _RANGE.sub("", line))))


_ACTION = re.compile(r"\b(built|designed|led|cut|reduced|improved|automated|delivered|launched|migrated|wrote|created|"
                     r"handled|ran|run|moved|introduced|analysed|analyzed|coached|trained|resolved|shipped|found|cleaned|"
                     r"presented|maintained?|managed|developed|prepared|integrated|mentored|contributed)\b", re.I)
_PERSONAL = re.compile(r"(?im)^\s*(date of birth|d\.?o\.?b\.?|gender|sex|marital status|religion|age|nationality)\s*:")
MISSPELLINGS = {"exel", "pyhton", "skils", "feild", "recieve", "managment", "sucessful", "teh", "experiance",
                "knowlege", "devloper", "responsibilites"}
BOILERPLATE = ("hereby declare", "challenging environment", "challenging role", "challenging position", "hard working",
               "hardworking", "team player", "reputed organisation", "reputed organization", "dedicated and")


class ResumeQualityAuditor:
    """A transparent 100-point rubric. It describes the document, not the candidate: a strong engineer can write a
    tier-C resume (DS16), and the score never enters any hiring decision."""

    def audit(self, text):
        lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
        low = text.lower()
        heads = {m.group("h").lower() for ln in lines for m in [_HEAD.match(ln)] if m}
        has = lambda *names: any(h.startswith(n) for h in heads for n in names)
        exp = has("experience", "work", "professional", "employment")
        edu = has("education", "academ")
        skills_sec = has("skills", "technical skills", "key skills", "skils")
        extra = has("summary", "profile", "projects")
        objective = has("objective", "career objective") and not has("summary", "profile")
        structure = 8 * exp + 6 * edu + 4 * skills_sec + 2 * extra
        body = [ln for ln in lines if not _HEAD.match(ln)]
        quant = [ln for ln in body if _quantified(ln)]
        action = [ln for ln in body if ln not in quant and _ACTION.search(ln) and not _RANGE.search(ln)]
        evidence = min(30, 6 * len(quant) + 2 * len(action))
        ranges = [ln for ln in lines if _RANGE.search(ln)]
        if exp:
            dates = 15 if ranges else 0
        else:
            dates = 10 if re.search(r"\b(19|20)\d{2}\b", text) else 0
        items = []
        for i, ln in enumerate(lines):
            m = _HEAD.match(ln)
            if m and m.group("h").lower().startswith(("skills", "technical skills", "key skills", "skils")):
                rest = ln[m.end():].strip()
                src = rest or (lines[i + 1] if i + 1 < len(lines) else "")
                items = [x.strip() for x in re.split(r"[,;•|]", src) if x.strip()]
                break
        norm = [re.sub(r"[^a-z]", "", x.lower().replace("js", "")) for x in items]
        dup = len(norm) - len(set(norm))
        keyword_line = bool(re.search(r"(?im)^\s*keywords?\s*:", text))
        repeats = max(collections.Counter(re.findall(r"[a-z]+", low)).values() or [0])
        if not items:
            skills = 0
        elif 4 <= len(items) <= 20:
            skills = 15
        elif len(items) < 4:
            skills = 8
        else:
            skills = 4
        skills = max(0, skills - 3 * min(dup, 3) - 6 * keyword_line)
        words = re.findall(r"[a-z]+", low)
        typos = sorted({w for w in words if w in MISSPELLINGS})
        letters = [ch for ch in text if ch.isalpha()]
        caps_lines = [ln for ln in body if sum(ch.isupper() for ch in ln) > 0.8 * max(1, sum(ch.isalpha() for ch in ln))
                      and sum(ch.isalpha() for ch in ln) > 12]
        boiler = [b for b in BOILERPLATE if b in low]
        debris = [ln for ln in lines if re.search(r"\S {4,}\S", ln)]
        lowercase = letters and sum(ch.isupper() for ch in letters) / len(letters) < 0.01
        personal = sorted({m.group(1).lower() for m in _PERSONAL.finditer(text)})
        clarity = 20 - 4 * min(len(typos), 3) - (5 if len(caps_lines) > 0.3 * max(1, len(body)) else 0) \
            - 2 * min(len(boiler), 3) - 4 * objective - (4 if len(debris) >= 2 else 0) - (4 if lowercase else 0) \
            - (4 if personal else 0)
        clarity = max(0, clarity)
        parts = {"structure": structure, "evidence": evidence, "dates": dates, "skills": skills, "clarity": clarity}
        score = sum(parts.values())
        stuffing = keyword_line or len(items) > 25
        if stuffing:
            score = min(score, STUFFING_CAP)
        tier = next(t for lo, t, _ in TIERS if score >= lo)
        return {"score": score, "tier": tier, "parts": parts,
                "signals": {"sections": sorted(heads), "quantified_lines": len(quant), "action_lines": len(action),
                            "date_ranges": len(ranges), "skill_items": len(items), "duplicate_aliases": dup,
                            "keyword_stuffing": bool(stuffing), "max_word_repeat": repeats, "misspellings": typos,
                            "caps_lines": len(caps_lines), "boilerplate": boiler, "objective_not_summary": bool(objective),
                            "layout_debris_lines": len(debris), "all_lowercase": bool(lowercase),
                            "personal_details": personal, "words": len(words)}}


AUDITOR = ResumeQualityAuditor()


# ---------------------------------------------------------------------------
# 4) Population generator: seeded applicants for volume (front of the funnel)
# ---------------------------------------------------------------------------
FIRST_NAMES = ["Aditya", "Akhil", "Alan", "Amal", "Anjali", "Anoop", "Arathi", "Arjun", "Asha", "Athira", "Bhavya",
               "Bijoy", "Chitra", "Deepa", "Devika", "Dhanya", "Gautham", "Haritha", "Irfan", "Jasmine", "Jithin",
               "Kavitha", "Keerthana", "Lijo", "Manu", "Merin", "Midhun", "Nikhila", "Nithin", "Pooja", "Rahul", "Ramya",
               "Riya", "Sandeep", "Shabana", "Sreejith", "Sruthi", "Tessa", "Varun", "Vidya"]
LAST_NAMES = ["Abraham", "Babu", "Chandran", "Das", "Francis", "George", "Hameed", "Jacob", "Joseph", "Kurian",
              "Mathew", "Menon", "Nair", "Panicker", "Pillai", "Rajan", "Sebastian", "Shenoy", "Thomas", "Varghese", "Warrier"]
EMPLOYERS = ["Bluecrest Infotech", "Coralbay Systems", "Driftwood Digital", "Emberline Labs", "Fernhill Software",
             "Glasswing Tech", "Harborview Solutions", "Indigo Loop", "Keelstone Data", "Lanternfish Analytics",
             "Monsoon Works", "Nettlefield IT", "Oakridge Services", "Palmgrove Retail", "Quarry Point BPO",
             "Riverbend Logistics", "Saltpan Networks", "Teakwood Media"]
COLLEGES = ["Mahatma Gandhi University", "University of Kerala", "University of Calicut", "Cochin University of Science "
            "and Technology", "APJ Abdul Kalam Technological University", "Anna University", "Bharathiar University"]
POP_ROLES = {
    "REQ-T01": {"titles": ["Full Stack Developer", "MERN Developer", "Software Engineer"], "adjacent": ["Web Designer", "QA Engineer"],
                "extra": ["TypeScript", "Docker", "Redis", "Jest", "JavaScript"], "off": ["Photoshop", "Tally", "AutoCAD"],
                "degree": "B.Tech in Computer Science", "work": ["built {n} REST endpoints in Node.js and Express",
                                                                  "cut page load time by {n}%", "shipped {n} React features"]},
    "REQ-T02": {"titles": ["Senior Software Engineer", "Java Developer", "Backend Engineer"], "adjacent": ["Support Engineer"],
                "extra": ["Microservices", "Redis", "Kubernetes", "Hibernate", "JUnit"], "off": ["PHP", "WordPress"],
                "degree": "B.E in Computer Science", "work": ["designed {n} Spring Boot services", "processed {n} million Kafka events a day",
                                                               "cut API latency by {n}%"]},
    "REQ-T03": {"titles": ["Site Reliability Engineer", "DevOps Engineer", "Cloud Engineer"], "adjacent": ["System Administrator"],
                "extra": ["Grafana", "Python", "Docker", "Ansible", "Bash"], "off": ["Excel", "SAP"],
                "degree": "B.Tech in Information Technology", "work": ["ran {n} Kubernetes clusters", "cut pages per week by {n}%",
                                                                        "automated {n} deployment pipelines"]},
    "REQ-DA-01": {"titles": ["Data Analyst", "Business Analyst", "Reporting Analyst"], "adjacent": ["MIS Executive"],
                  "extra": ["Excel", "scikit-learn", "Tableau", "R"], "off": ["AutoCAD", "Tally"],
                  "degree": "M.Sc in Statistics", "work": ["analysed {n} A/B tests", "built {n} Power BI reports",
                                                            "automated a report that saved {n} hours a week"]},
    "REQ-DA-02": {"titles": ["Data Analytics Intern", "Analyst Trainee"], "adjacent": ["Data Entry Operator"],
                  "extra": ["pandas", "Tableau", "Google Sheets"], "off": ["Photoshop", "Tally"],
                  "degree": "B.Sc in Mathematics", "work": ["cleaned {n} months of sales data", "built {n} dashboards",
                                                            "presented {n} findings to the mentor"]},
    "REQ-T05": {"titles": ["Frontend Developer", "UI Developer", "Frontend Intern"], "adjacent": ["Graphic Designer"],
                "extra": ["HTML", "JavaScript", "Jest", "Figma", "Tailwind"], "off": ["Tally", "AutoCAD"],
                "degree": "B.Tech in Computer Science", "work": ["built {n} accessible components", "cut bundle size by {n}%",
                                                                  "fixed {n} accessibility issues"]},
    "REQ-CS-02": {"titles": ["Customer Success Associate", "Customer Care Executive", "Support Intern"], "adjacent": ["Sales Associate"],
                  "extra": ["Hindi", "Malayalam", "Freshdesk", "Zendesk"], "off": ["Java", "AutoCAD"],
                  "degree": "B.Com", "work": ["handled {n} tickets a day", "trained {n} new associates", "wrote {n} help articles"]},
    "REQ-CS-03": {"titles": ["Customer Support Executive", "Telecaller", "Voice Process Associate"], "adjacent": ["Sales Associate"],
                  "extra": ["Tamil", "Hindi", "MS Excel", "retention calls"], "off": ["Python", "AutoCAD"],
                  "degree": "B.A in English", "work": ["handled {n} calls a day", "closed {n} escalations a week",
                                                        "coached {n} new joiners"]},
}
REQ_MIX = {"REQ-T01": 0.20, "REQ-T02": 0.08, "REQ-T03": 0.08, "REQ-DA-01": 0.14, "REQ-DA-02": 0.16, "REQ-T05": 0.12,
           "REQ-CS-02": 0.10, "REQ-CS-03": 0.12}
TIER_MIX = {"A": 0.15, "B": 0.35, "C": 0.35, "D": 0.15}
TYPO = {"python": "pyhton", "excel": "exel", "javascript": "javascrpt", "communication": "comunication", "react": "reactjs"}
_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen " \
         "eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def words(n):
    """0-99 as English words; halves as 'x and a half' (the way candidates say it)."""
    whole, half = int(n), abs(n - int(n)) >= 0.5
    w = _UNITS[whole] if whole < 20 else _TENS[whole // 10] + ("" if whole % 10 == 0 else " " + _UNITS[whole % 10])
    return (w + " and a half") if half and whole else ("half a" if half else w)


def months_back(months):
    k = CLOCK.year * 12 + CLOCK.month - 1 - int(months)
    return k // 12, k % 12


class PopulationGenerator:
    """Applicants from templates: a designed quality tier, a latent fit u in [0, 1] (how well the person matches the
    requisition), facts (years, notice, relocation, salary) and the screening answers a person of that tier gives.
    Deterministic for a seed; nothing here reads the platform."""

    def __init__(self, seed=SEED):
        self.seed = seed

    @staticmethod
    def _pick(r, mix):
        x, acc = r.random(), 0.0
        for k, w in mix.items():
            acc += w
            if x < acc:
                return k
        return list(mix)[-1]

    def applicant(self, i):
        r = random.Random(f"{self.seed}|pop|{i}")
        rid, tier = self._pick(r, REQ_MIX), self._pick(r, TIER_MIX)
        jd, role = JD_BY_ID[rid], POP_ROLES[rid]
        u = round(r.random(), 3)
        lo, hi = jd["platform"]["hr"]["band"]
        fresher = jd["platform"]["hr"]["level"] == "fresher"
        years = round(r.uniform(0.0, 1.2), 1) if fresher else round(max(0.3, r.uniform(lo - 1.0, hi + 1.5)), 1)
        core = [s.strip() for s in jd["platform"]["jd"].split(",")]
        k = max(1, min(len(core), round(len(core) * (0.3 + 0.7 * u))))
        skills = r.sample(core, k) + r.sample(role["extra"], min(len(role["extra"]), {"A": 2, "B": 2, "C": 1, "D": 1}[tier]))
        if u < 0.25:
            skills += r.sample(role["off"], 1)
        notice = 0 if fresher and r.random() < 0.7 else r.choice([15, 30, 30, 45, 60, 90])
        relocate = r.random() < 0.75
        slo, shi = jd["salary_lpa"]
        lpa = round((slo + (shi - slo) * (0.3 + 0.6 * u)) * r.uniform(0.95, 1.1), 1)
        first, last = r.choice(FIRST_NAMES), r.choice(LAST_NAMES)
        name = f"{first} {last}"
        email = f"{first.lower()}.{last.lower()}{i % 97}@example.com"
        facts = {"years": years, "notice": notice, "relocate": relocate, "salary": int(round(lpa * 100000)),
                 "skill_years": round(min(years, max(0.5, years * r.uniform(0.5, 1.0))), 1)}
        resume = self.resume(r, tier, name, email, jd, role, years, skills, u, fresher)
        screening, stated = self.answers(r, tier, facts, skills, role)
        return {"id": f"PG{i:04d}", "requisition": rid, "tier": tier, "fit_latent": u, "name": name,
                "file": f"PG{i:04d}_resume.txt", "resume": resume, "facts": facts, "stated": stated,
                "screening": screening, "applied_day": r.randint(0, 20)}

    def resume(self, r, tier, name, email, jd, role, years, skills, u, fresher):
        n_jobs = 1 if years < 2.5 else 2 if years < 6 else 3
        months = max(4, int(round(years * 12)))
        spans, end = [], 0
        for j in range(n_jobs):
            span = months // n_jobs + (months % n_jobs if j == n_jobs - 1 else 0)
            spans.append((end + span, end))
            end += span
        titles = role["titles"] if u >= 0.35 else role["adjacent"] + role["titles"][:1]
        jobs = []
        for j, (start_back, end_back) in enumerate(spans):
            sy, sm = months_back(start_back)
            ey, em = months_back(end_back)
            jobs.append({"title": titles[min(j, len(titles) - 1)], "company": r.choice(EMPLOYERS),
                         "start": (sy, sm), "end": None if end_back == 0 else (ey, em)})
        grad = CLOCK.year - max(0, int(years)) - (0 if fresher else 1)
        college = r.choice(COLLEGES)
        tmpl = r.sample(role["work"], 2)
        work = [w.format(n=r.choice([3, 4, 6, 12, 18, 25, 30, 40])) for w in tmpl]
        plain = [w.replace("{n}%", "a clear margin").replace("{n} million", "millions of").replace("{n}", "several")
                 for w in tmpl]
        fmt = lambda ym: f"{MONTHS[ym[1]]} {ym[0]}"
        mmyy = lambda ym: f"{ym[1] + 1:02d}/{ym[0]}"
        if tier in ("A", "B"):
            out = [name, f"{jd['title']} | Kochi", f"Email: {email}", ""]
            if tier == "A":
                lead = f"Recent graduate and {role['titles'][-1].lower()}" if years < 1 else \
                    f"{role['titles'][0]} with {years:g} years of experience"
                out += ["Summary", f"{lead}; {work[0]}.", ""]
            out += ["Experience"]
            for j, job in enumerate(jobs):
                out.append(f"{job['title']}, {job['company']} | {fmt(job['start'])} - " +
                           ("Present" if job["end"] is None else fmt(job["end"])))
                if tier == "A":
                    out += [f"- {work[0].capitalize()}", f"- {work[1].capitalize()}"]
                else:
                    out.append("- " + plain[j % 2].capitalize())
            out += ["", "Education", f"{role['degree']}, {college} - {grad}", "", "Skills", ", ".join(skills)]
        elif tier == "C":
            out = [name.upper(), email, "", "CAREER OBJECTIVE", "SEEKING A CHALLENGING POSITION IN A REPUTED ORGANISATION.",
                   "", "WORK EXPERIENCE"]
            for job in jobs:
                out.append(f"{job['title'].upper()} - {job['company'].upper()} ({mmyy(job['start'])} - " +
                           ("PRESENT" if job["end"] is None else mmyy(job["end"])) + ")")
                out.append("* Responsible for day to day work")
            out += ["", "EDUCATION", f"{role['degree'].upper()}, {grad}", "", "SKILLS", ", ".join(skills), "",
                    "DECLARATION", "I HEREBY DECLARE THAT THE ABOVE INFORMATION IS TRUE TO THE BEST OF MY KNOWLEDGE."]
        else:
            sk = [TYPO.get(s.lower(), s.lower()) for s in skills[:4]]
            out = [name.lower(), email, "", f"{role['degree'].lower()} {grad}", "", "skils: " + ", ".join(sk), "",
                   f"looking for job in {jd['title'].split('(')[0].strip().lower()} feild"]
        return "\n".join(out) + "\n"

    def answers(self, r, tier, facts, skills, role):
        y, sy, nt, rel, lpa = facts["years"], facts["skill_years"], facts["notice"], facts["relocate"], facts["salary"] / 1e5
        main = next((k for k in self.core_order(skills, role) if k in skills), skills[0])
        rel_txt = ("Yes, I can relocate" if rel else "I'd prefer not to relocate")
        notice_txt = "I can join immediately" if nt == 0 else "my notice period is {n} days"
        stated = {"years": y, "notice": nt, "relocate": rel, "salary": facts["salary"]}

        def span(v):                               # how people say it: '6 months', 'four and a half years'
            if v < 1:
                m = max(1, round(v * 12))
                return f"{words(m)} months", m / 12
            h = round(v * 2) / 2
            return f"{words(h)} years", h
        if tier == "A":
            a = {"Q020": f"I have {y:g} years of experience in total." if y >= 1 else f"I have {round(y * 12)} months of experience.",
                 "Q021": f"I have used {main} for {sy:g} years." if sy >= 1 else f"I have used {main} for {round(sy * 12)} months.",
                 "Q041": f"{rel_txt}, and " + notice_txt.format(n=nt) + ".", "Q051": f"I'm expecting {lpa:g} LPA."}
            stated["years"] = y if y >= 1 else round(y * 12) / 12
        elif tier == "B":
            (ys, yv), (ss, _) = span(y), span(sy)
            a = {"Q020": f"About {ys} in total.", "Q021": f"Around {ss} with {main}.",
                 "Q041": f"{rel_txt}, and " + notice_txt.format(n=words(nt)) + ".",
                 "Q051": f"I'm expecting around {words(round(lpa))} lakhs per annum."}
            stated["years"], stated["salary"] = yv, int(round(lpa)) * 100000
        elif tier == "C":
            (ys, yv), (ss, _) = span(y), span(sy)
            a = {"Q020": f"Um, about, uh, {ys}.", "Q021": f"Uh, {main}, like, {ss}.",
                 "Q041": f"Um, {rel_txt[0].lower() + rel_txt[1:]}, uh, and " + notice_txt.format(n=words(nt)) + ".",
                 "Q051": f"Uh, around {words(round(lpa))} lakhs, um, per annum."}
            stated["years"], stated["salary"] = yv, int(round(lpa)) * 100000
        else:
            a = {"Q020": r.choice(["Not much.", "Some experience.", "Not sure exactly."]), "Q021": "A little bit.",
                 "Q041": "Maybe, it depends.", "Q051": "Whatever is standard."}
            stated = {"years": None, "notice": None, "relocate": None, "salary": None}
        a["Q001"] = {"A": f"I'm a {role['titles'][0].lower()} working mainly with {main}.",
                     "B": f"I work as a {role['titles'][0].lower()}.", "C": f"Um, I am working as, uh, {role['titles'][0].lower()}.",
                     "D": "I am looking for a job."}[tier]
        a["Q030"] = ", ".join(skills[:4]) + "." if tier != "D" else "Some tools."
        return a, stated

    @staticmethod
    def core_order(skills, role):
        """The requisition's own skill order (the first core skill is what a candidate names as their main one)."""
        rid = next(k for k, v in POP_ROLES.items() if v is role)
        return [x.strip() for x in JD_BY_ID[rid]["platform"]["jd"].split(",")]

    def population(self, n):
        return [self.applicant(i) for i in range(1, n + 1)]


def dataset_fingerprint():
    """Hash over every hand-written artefact of the dataset (JDs, resumes, answers, profiles)."""
    return sha(canon({"companies": COMPANIES, "jds": JOB_DESCRIPTIONS, "candidates": CANDIDATES,
                      "script": SCREENING_SCRIPT}), 24)


# ---------------------------------------------------------------------------
# 5) End-to-end simulation environment
# ---------------------------------------------------------------------------
def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY61)):
            return c
    raise SetupError("Day 61 ai_observability_system.py not found (expected under 'ai_platform/')")


_STACK = {}


def stack():
    """Day 61 module, loaded once (it loads Day 60 -> 59 -> 57 -> 56 -> Days 8-55). The dataset does not need it."""
    if "d61" not in _STACK:
        root = find_root()
        spec = importlib.util.spec_from_file_location("zecpath63_d61", os.path.join(root, *DAY61))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            raise SetupError(f"Day 61: {type(e).__name__}: {e}") from None
        if mod.d57 is None:
            raise SetupError(f"Day 61 could not load the release stack: {mod._SETUP_ERROR}")
        _STACK.update(d61=mod, root=root)
    return _STACK["d61"]


class Registration:
    """Puts the demo requisitions and candidates into the loaded platform (in memory) and takes them out again."""

    def __init__(self, P, d56):
        self.P, self.d56, self.added, self.cohort = P, d56, [], []

    def install(self):
        for jd in JOB_DESCRIPTIONS:
            p = jd["platform"]
            if jd["id"] not in self.d56.REQUISITIONS:
                self.d56.REQUISITIONS[jd["id"]] = {"title": p["title"], "jd": p["jd"], "hr": dict(p["hr"])}
                self.P.d51.REQUISITIONS[jd["id"]] = {"min_years": p["min_years"], "education": None}
                self.added.append(jd["id"])
        for pid, prof in DEMO_MACHINE_PROFILES.items():
            if pid not in self.P.d50.PROFILES:
                self.P.d50.PROFILES[pid] = copy.deepcopy(prof)
                self.added.append(pid)
        for c in CANDIDATES:                         # the Day 59 gateway's recorded-interview store
            self.d56.COHORT_BY_ID[c["id"]] = cohort_entry(c)
            self.cohort.append(c["id"])
        return self

    def uninstall(self):
        for rid in self.added:
            self.d56.REQUISITIONS.pop(rid, None)
            self.P.d51.REQUISITIONS.pop(rid, None)
            self.P.d50.PROFILES.pop(rid, None)
        for cid in self.cohort:
            self.d56.COHORT_BY_ID.pop(cid, None)
        self.added, self.cohort = [], []

    def consistency(self):
        """The JD documents may not contradict the platform configuration of an existing requisition."""
        out = []
        for jd in JOB_DESCRIPTIONS:
            cfg = self.d56.REQUISITIONS.get(jd["id"])
            p = jd["platform"]
            ok = cfg is not None and cfg["title"] == p["title"] and cfg["jd"] == p["jd"] and cfg["hr"] == p["hr"] \
                and self.P.d51.REQUISITIONS[jd["id"]]["min_years"] == p["min_years"]
            out.append({"requisition": jd["id"], "new": jd["id"] in NEW_REQUISITIONS, "matches_platform": ok})
        return out


def demo_journey_class(d57):
    class DemoJourney(d57.StableJourney):
        """The release journey (Day 57 StableJourney, all stages and guards unchanged) that also keeps what the
        candidate said: the HR transcript (Day 45 log) and the technical answers (Day 47 records), which the
        release scores and then drops."""

        def hr(self, ctx):
            mod, orig = self.P.d45, self.P.d45.run_candidate

            def keep(*a, **k):
                out = orig(*a, **k)
                ctx["hr_capture"] = out
                return out
            mod.run_candidate = keep
            try:
                return super().hr(ctx)
            finally:
                mod.run_candidate = orig

        def technical(self, ctx):
            mod, orig = self.P.d47, self.P.d47.run_interview

            def keep(*a, **k):
                res, cand = orig(*a, **k)
                ctx["tech_capture"] = res
                return res, cand
            mod.run_interview = keep
            try:
                return super().technical(ctx)
            finally:
                mod.run_interview = orig
    return DemoJourney


# -- hiring calendar ---------------------------------------------------------------------------------
# Working-day offsets from the application (Mon-Fri; the screening bot also calls on Saturdays).
CALENDAR_PLAN = [("application.received", "upload", 0, 9), ("resume.parsed", "parse", 0, 9), ("ats.scored", "ats", 0, 9),
                 ("screening.invited", "screening", 1, 10), ("screening.completed", "screening", 2, 11),
                 ("interview.hr.completed", "hr", 4, 14), ("interview.technical.completed", "technical", 7, 11),
                 ("machine_test.completed", "machine_test", 8, 15), ("decision.recommended", "decision", 10, 10),
                 ("decision.finalized", "review", 11, 16)]


def add_workdays(day, n, saturday=False):
    d = day
    while n > 0:
        d += dt.timedelta(days=1)
        if d.weekday() < 5 or (saturday and d.weekday() == 5):
            n -= 1
    while d.weekday() >= (6 if saturday else 5):
        d += dt.timedelta(days=1)
    return d


class HiringCalendar:
    """Puts each journey on a realistic calendar: application date from the requisition's posting, stage events on
    working days, a seeded 15% chance that the candidate reschedules an interview (1-3 working days). The calendar is
    the demo's time layer; the engines score with their own frozen clock."""

    def __init__(self, seed=SEED):
        self.seed = seed

    def events(self, cid, rid, applied_day, statuses, exit_stage=None):
        r = random.Random(f"{self.seed}|cal|{cid}")
        jd = JD_BY_ID.get(rid, {"posted_day": 0})            # an unknown requisition is still put on the calendar
        applied = POSTED + dt.timedelta(days=jd["posted_day"] + applied_day)
        while applied.weekday() >= 5:
            applied += dt.timedelta(days=1)
        out, slip = [], 0
        for kind, stage, off, hour in CALENDAR_PLAN:
            st = statuses.get(stage, "ok")
            if st in ("not_applicable", "not_run"):
                continue
            if stage in ("hr", "technical") and r.random() < 0.15:
                n = r.randint(1, 3)
                slip += n
                out.append({"type": "interview.rescheduled", "stage": stage, "by_workdays": n,
                            "at": f"{add_workdays(applied, off + slip - n).isoformat()}T{hour - 1:02d}:30"})
            day = add_workdays(applied, off + (slip if off >= 4 else 0), saturday=stage == "screening")
            minute = {"upload": 5, "parse": 6, "ats": 7}.get(stage, r.randint(0, 50))
            label = kind if not (stage == "screening" and st == "routed_human") else kind + " (recruiter call)"
            out.append({"type": label, "stage": stage, "at": f"{day.isoformat()}T{hour:02d}:{minute:02d}"})
            if exit_stage and stage == exit_stage:
                out.append({"type": "candidate.rejected", "stage": stage, "at": f"{day.isoformat()}T{hour + 1:02d}:00",
                            "note": "funnel view: the first stage that rejects ends the journey"})
                break
        first = dt.date.fromisoformat(out[0]["at"][:10])
        last = dt.date.fromisoformat(out[-1]["at"][:10])
        return {"applied_on": applied.isoformat(), "events": out, "days_to_outcome": (last - first).days,
                "reschedules": sum(e["type"] == "interview.rescheduled" for e in out)}


# -- one pipeline record ---------------------------------------------------------------------------------
def _base(r):
    if r is None:
        return {"status": "not_run", "label": None, "score": None, "normalized": None, "ms": None, "failed_checks": [], "error": None}
    rr = getattr(r, "round", None)
    return {"status": r.status, "label": r.label if isinstance(r.label, str) else None,
            "score": q(r.native) if num(r.native) else None,
            "normalized": q(rr.nrs) if rr is not None and num(getattr(rr, "nrs", None)) else None,
            "ms": q(r.ms, 1), "failed_checks": [k["id"] for k in r.checks if not k["ok"]], "error": r.error}


def funnel_exit(stages):
    """Funnel view: in production a candidate stops at the first round that rejects (after the RM-11 policy)."""
    for s in JUDGED:
        if stages[s]["label"] == "reject":
            return s
    return None


def pipeline_record(env, c, j, J):
    """Everything the platform produced for one application, in one JSON object (schema RECORD_ID)."""
    recs = {r.stage: r for r in j["records"]}
    ctx = j["ctx"]
    P = env.P
    st = {s: _base(recs.get(s)) for s in STAGES}
    o = lambda s: (recs[s].out or {}) if s in recs else {}
    up, pa = o("upload"), o("parse")
    st["upload"].update(bytes=up.get("bytes"), encoding=up.get("encoding"), normalised=up.get("normalised", []),
                        protected_removed=up.get("protected_removed", []), contact_fields=up.get("contact_fields", []),
                        warnings=[w.get("code") for w in up.get("warnings", [])])
    st["parse"].update(sections=sorted(set(pa.get("sections", []))), skills=pa.get("skills", []),
                       skills_count=len(pa.get("skills", [])), jobs=[list(x) for x in pa.get("jobs", [])],
                       jobs_count=len(pa.get("jobs", [])), jobs_excluded=pa.get("jobs_excluded", []),
                       total_years=pa.get("total_years_day10"), relevant_years=pa.get("relevant_years_day46"),
                       role=pa.get("role"), band=pa.get("band"), education=[str(x) for x in pa.get("education", [])],
                       certifications=[str(x) for x in pa.get("certifications", [])])
    a = o("ats")
    st["ats"].update(sub_scores=a.get("sub_scores"), matched=a.get("matched", []), required=a.get("required", []),
                     missing_params=a.get("missing_params", []), years_used=a.get("years_used"),
                     label_policy=a.get("label_policy"))
    s = o("screening")
    answers, ents, fillers = {}, {}, 0
    by_q = {x["q"]: x for x in s.get("answers", [])}
    for qid, cat, text in SCREENING_SCRIPT:
        x = by_q.get(qid)
        answers[qid] = {"question": text, "category": cat, "answer": c["screening"].get(qid, ""),
                        "intent": x["intent"] if x else None, "entities": x["entities"] if x else {},
                        "fillers_removed": x["fillers_removed"] if x else 0}
        ents[qid] = x["entities"] if x else {}
        fillers += x["fillers_removed"] if x else 0
    rr = recs["screening"].round if "screening" in recs else None
    st["screening"].update(route=s.get("route", "ai" if st["screening"]["status"] == "ok" else None),
                           recommendation=s.get("recommendation") or (rr.recommendation if rr else None),
                           flags=[str(f) for f in s.get("flags", [])], stated_years=s.get("stated_years"),
                           human_note=s.get("human_note"), entities=ents, fillers_removed=fillers,
                           answers=answers if c["screening"] else {})
    h = o("hr")
    cap = ctx.get("hr_capture")
    transcript, strengths, develop = [], [], []
    if cap:
        card, log = cap[2], cap[3]
        transcript = [{"qid": t["question_id"], "kind": t["kind"], "topic": t["category"], "question": t["question"],
                       "answer": t["answer"]} for t in log["turns"]]
        strengths = [x if isinstance(x, str) else x.get("text", str(x)) for x in (card.get("strengths") or [])][:3]
        develop = [x if isinstance(x, str) else x.get("text", str(x)) for x in (card.get("development_areas") or [])][:3]
    st["hr"].update(band=h.get("band"), range_90=h.get("range_90"), recommendation=h.get("recommendation"),
                    parameters=h.get("parameters"), turns=h.get("turns"), strengths=strengths,
                    development_areas=develop, transcript=transcript)
    t = o("technical")
    tcap, qa = ctx.get("tech_capture"), []
    if tcap:
        for rec in tcap.get("records", []):
            if rec.get("answer"):
                sc = rec.get("score") or {}
                try:
                    text = P.scorer47.item_for(rec["qid"], stage=rec.get("stage"), skill=rec.get("skill")).text
                except Exception:                      # the question text is context; the grade is what counts
                    text = None
                qa.append({"qid": rec.get("qid"), "type": rec.get("type"), "section": rec.get("section"),
                           "skill": rec.get("skill"), "level": rec.get("level"), "question": text,
                           "answer": rec["answer"], "grade": sc.get("grade") or rec.get("grade"),
                           "depth_class": sc.get("depth_class")})
    st["technical"].update(band=t.get("band"), bar=t.get("bar"), demonstrated_level=t.get("demonstrated_level"),
                           interval80=t.get("interval80"), technical_score=t.get("technical_score"),
                           band_fit=t.get("band_fit"), recommendation=t.get("recommendation"),
                           confidence=t.get("confidence"), alerts=t.get("alerts"), skills=t.get("skills"),
                           answers=qa, answers_scored=len(qa))
    m = o("machine_test")
    tasks, acc = [], None
    mt = P.mt_cache.get((c["truth"].get("machine"), ctx.get("role"), c["id"])) if c["truth"].get("machine") else None
    if mt:
        for tk in mt.get("tasks", []):
            tasks.append({"task": tk["task"], "title": tk["title"], "type": tk["type"], "score": tk["score"],
                          "band": tk["band"], "submitted_variant": tk["capture"]["submitted_variant"],
                          "pastes": tk["capture"]["pastes"], "runs": tk["capture"]["runs"],
                          "accommodation": tk["time"]["accommodation"], "evidence": tk["evidence"][:2]})
        acc = tasks[0]["accommodation"] if tasks else None
    st["machine_test"].update(band=m.get("band"), confidence=m.get("confidence"), tests_executed=m.get("tests_executed"),
                              runs=m.get("runs"), caps=m.get("caps"), tasks=tasks, accommodation=acc)
    i = o("integrity")
    st["integrity"].update(tag=i.get("tag"), risk=i.get("risk"), action=i.get("action"), patterns=i.get("patterns", []),
                           behaviour=i.get("behaviour"), behaviour_weight=i.get("behaviour_weight"))
    d = o("decision")
    stab = None
    if "unified" in ctx:
        stab, _ = env.d57.stability_probe(J, ctx)
    expl = (ctx.get("decision") or {}).get("explanation", {})
    st["decision"].update(category=d.get("category"), rule=d.get("rule"), fit=q(d.get("fit")), fit_band=d.get("fit_band"),
                          decision_score=q(d.get("decision_score")), confidence=q(d.get("confidence")),
                          coverage=q(d.get("coverage"), 3) if num(d.get("coverage")) else None, gates=d.get("gates", []),
                          reason_codes=d.get("reason_codes", []), integrity_level=d.get("integrity_level"),
                          integrity_review=d.get("integrity_review"), first_pass=d.get("first_pass"),
                          rounds={k: q(v) for k, v in (d.get("rounds") or {}).items()}, stability=stab,
                          summary=expl.get("summary"), strengths=expl.get("strengths", [])[:3],
                          concerns=expl.get("concerns", [])[:3], decision_status=d.get("status"))
    exit_stage = funnel_exit(st)
    cal = env.calendar.events(c["id"], c["requisition"], c["applied_day"],
                              {k: v["status"] for k, v in st.items()} | {"review": "ok"})
    cal_f = env.calendar.events(c["id"], c["requisition"], c["applied_day"],
                                {k: v["status"] for k, v in st.items()} | {"review": "ok"}, exit_stage)
    ai = st["decision"]["category"]
    panel = c["expected"]["final"]
    review = {"reviewer": "hiring panel (simulated with the profile's panel labels)", "ai": ai, "panel": panel,
              "action": "confirm" if ai == panel else ("resolve hold" if ai == "Hold" else "override"),
              "final_outcome": panel}
    return {"schema": RECORD_ID, "candidate_id": c["id"], "requisition": c["requisition"],
            "application": {"source": c["source"], "applied_on": cal["applied_on"], "file": f"{c['id']}_resume.txt",
                            "consent_overrides": c.get("consent", {})},
            "stages": st, "review": review,
            "funnel": {"exit_stage": exit_stage, "outcome": f"Rejected at {exit_stage}" if exit_stage else ai,
                       "days_to_outcome": cal_f["days_to_outcome"]},
            "calendar": cal,
            "incidents": [getattr(r, "error_code") for r in j["records"] if getattr(r, "error_code", None)]}


# -- record checks (the profile expectations) --------------------------------------------------------------
def get_path(rec, path):
    cur = rec["stages"] if path.split(".")[0] in STAGES else rec
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def run_check(rec, check):
    path, op, val, why = check
    got = get_path(rec, path)
    if op == "==":
        ok = got == val
    elif op == "!=":
        ok = got != val
    elif op == "in":
        ok = got in val
    elif op == ">=":
        ok = num(got) and got >= val
    elif op == "<=":
        ok = num(got) and got <= val
    elif op == "nonempty":
        ok = bool(got)
    elif op == "contains_all":
        ok = isinstance(got, list) and all(v in got for v in val)
    else:
        raise ValueError(f"unknown check op {op}")
    return {"path": path, "op": op, "expected": val, "actual": got, "ok": bool(ok), "why": why,
            "owner": CHECK_OWNERS.get(path.split(".")[0], "pipeline")}


# -- scenario injections ---------------------------------------------------------------------------------
def _with(cid, suffix, **kw):
    c = copy.deepcopy(CAND_BY_ID[cid])
    c["id"] = f"{cid}-{suffix}"
    for k, v in kw.items():
        if k == "consent":
            c["consent"] = dict(c.get("consent", {}), **v)
        elif k == "screening_patch":
            c["screening"] = dict(c["screening"], **v)
        else:
            c[k] = v
    return c


SCENARIOS = [
    {"id": "SC-01", "title": "Same resume submitted twice (re-application)", "base": "DS12", "stages": "front", "pre_base": True,
     "make": lambda: _with("DS12", "R"), "expect": [("upload.warnings", "contains_all", ["ZE-105"], "duplicate warned, not refused")],
     "real_world": "candidates re-apply through a second job board"},
    {"id": "SC-02", "title": "Image file instead of a resume", "base": "DS01", "stages": "front",
     "make": lambda: _with("DS01", "PNG", file="DS01_resume.png", resume_bytes=b"\x89PNG\r\n\x1a\n" + b"\x00" * 64),
     "expect": [("upload.status", "==", "failed", "upload refused"), ("incidents", "contains_all", ["ZE-101"], "typed error")],
     "real_world": "a phone photo of the resume"},
    {"id": "SC-03", "title": "Scanned PDF with no text layer", "base": "DS05", "stages": "front",
     "make": lambda: _with("DS05", "PDF", file="DS05_resume.pdf", resume_bytes=b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n" + b"\x00" * 64),
     "expect": [("incidents", "contains_all", ["ZE-104"], "sent to the document text extractor")],
     "real_world": "scanned or image-only PDF"},
    {"id": "SC-04", "title": "Empty file", "base": "DS02", "stages": "front",
     "make": lambda: _with("DS02", "EMPTY", resume_bytes=b"   \n"),
     "expect": [("incidents", "contains_all", ["ZE-103"], "empty refused with a reason")],
     "real_world": "upload interrupted on a mobile connection"},
    {"id": "SC-05", "title": "Oversized upload (2.1 MB)", "base": "DS04", "stages": "front",
     "make": lambda: _with("DS04", "BIG", resume_bytes=CAND_BY_ID["DS04"]["resume"].encode() + b" " * 2_100_000),
     "expect": [("incidents", "contains_all", ["ZE-102"], "size limit enforced")],
     "real_world": "resume with embedded high-resolution photos"},
    {"id": "SC-06", "title": "Windows Notepad file in UTF-16", "base": "DS08", "stages": "front",
     "make": lambda: _with("DS08", "U16", resume_bytes=CAND_BY_ID["DS08"]["resume"].encode("utf-16")),
     "expect": [("upload.encoding", "==", "utf-16", "decoded"), ("parse.skills", "same_as_base", None, "same skills as the UTF-8 file")],
     "real_world": "resumes saved as 'Unicode' text on Windows"},
    {"id": "SC-07", "title": "Legacy cp1252 file with smart quotes and dashes", "base": "DS09", "stages": "front",
     "make": lambda: _with("DS09", "CP", resume_bytes=CAND_BY_ID["DS09"]["resume"].replace("(06/2022 - PRESENT)", "(06/2022 – PRESENT)")
                           .replace("I HEREBY", "“I HEREBY").encode("cp1252")),
     "expect": [("upload.encoding", "==", "cp1252", "decoded"), ("parse.jobs", "same_as_base", None, "same jobs as the clean file")],
     "real_world": "old Word exports and cyber-cafe PCs"},
    {"id": "SC-08", "title": "Copy-paste artefacts: zero-width spaces, NBSP, CRLF", "base": "DS15", "stages": "front",
     "make": lambda: _with("DS15", "ZW", resume=CAND_BY_ID["DS15"]["resume"].replace("communication", "commu​nication")
                           .replace("Sales Associate", "Sales Associate").replace("\n", "\r\n")),
     "expect": [("upload.normalised", "nonempty", None, "text normalised"), ("parse.skills", "same_as_base", None, "same skills")],
     "real_world": "text copied from a PDF viewer or a web form"},
    {"id": "SC-09", "title": "Application to a closed / unknown requisition", "base": "DS01", "stages": "front",
     "make": lambda: _with("DS01", "CLOSED", requisition="REQ-T99"),
     "expect": [("incidents", "contains_all", ["ZE-106"], "refused: requisition not open")],
     "real_world": "an old job-board link after the role closed"},
    {"id": "SC-10", "title": "Candidate silent on the salary question", "base": "DS14", "stages": "screening",
     "make": lambda: _with("DS14", "SIL", screening_patch={"Q051": ""}),
     "expect": [("screening.status", "==", "ok", "the call completes"),
                ("screening.answers.Q051.intent", "!=", "direct_answer", "a silent answer is not read as an answer")],
     "real_world": "candidates who prefer not to state a number on a recorded call"},
    {"id": "SC-11", "title": "Integrity-monitoring consent (P4) declined", "base": "DS06", "stages": "full",
     "make": lambda: _with("DS06", "P4", consent={"P4": False}),
     "expect": [("machine_test.status", "==", "routed_human", "machine test moves to a supervised test centre"),
                ("decision.category", "!=", "Rejected", "declining monitoring never counts against the candidate")],
     "real_world": "candidates who decline webcam / screen monitoring"},
]
FRONT = ("upload", "parse", "ats")


class SimEnvironment:
    """The demo's runtime: the release stack with the dataset registered, a hiring calendar and the run modes."""

    def __init__(self, verbose=False):
        t0 = time.perf_counter()
        self.verbose = verbose
        self.L = stack()
        self.d57, self.d56, self.d59, self.d60 = self.L.d57, self.L.d56, self.L.d59, self.L.d60
        self.S, self.patches, self.warm = self.L.make_system()
        self.P = self.S.P
        self.reg = Registration(self.P, self.d56).install()
        self.Journey = demo_journey_class(self.d57)
        self.calendar = HiringCalendar()
        self.load_seconds = round(time.perf_counter() - t0, 1)
        self.say(f"stack ready in {self.load_seconds} s ({self.d57.RELEASE}); registered {', '.join(self.reg.added) or 'nothing new'}")

    def say(self, msg):
        if self.verbose:
            print("  " + msg, flush=True)

    def journey(self):
        return self.Journey(self.P, reuse=True, incidents=self.S.incidents)

    def describe(self):
        P, d56 = self.P, self.d56
        fp = self.S.upstream_fingerprint()
        return {"release": self.d57.RELEASE, "loader": "Day 61 by path -> Day 60 -> Day 59 -> Day 57 -> Day 56 -> Days 8-55",
                "python": sys.version.split()[0], "dependencies": P.environment.get("dependencies"),
                "performance_patches": list(self.patches.installed), "warm_up": self.warm,
                "aliases_used": list(self.L.ALIASES_USED), "frozen_clock": d56.FROZEN_TODAY.isoformat(),
                "seeds": {"dataset": SEED, "calendar": SEED, "population": SEED},
                "registered": list(self.reg.added), "demo_store_candidates": len(self.reg.cohort),
                "requisition_consistency": self.reg.consistency(), "readiness": self.S.readiness(),
                "upstream_files": [{"key": k, "file": v["file"], "sha256_16": v["sha256_16"]} for k, v in sorted(fp.items())],
                "load_seconds": self.load_seconds}

    # -- the 18 test candidates through every stage -------------------------------------------------
    def run_profiles(self, ids=None):
        J = self.journey()                           # one hiring season: shared audit log, HR service, uploads
        out = {}
        for c in CANDIDATES:
            if ids and c["id"] not in ids:
                continue
            t0 = time.perf_counter()
            j = J.run(cohort_entry(c))
            rec = pipeline_record(self, c, j, J)
            rec["run_seconds"] = round(time.perf_counter() - t0, 2)
            out[c["id"]] = rec
            d = rec["stages"]["decision"]
            self.say(f"{c['id']} {c['requisition']:<9} -> {d['category']} ({d['rule']}, fit {d['fit']}) in {rec['run_seconds']} s")
        return out, J

    def walkthrough(self, cid):
        rec = self.run_profiles([cid])[0][cid]
        st = rec["stages"]
        lines = [f"{cid} {CAND_BY_ID[cid]['name']} -> {JD_BY_ID[rec['requisition']]['title']} ({rec['requisition']})"]
        lines.append(f"  upload     {st['upload']['status']}: {st['upload']['bytes']} bytes, {st['upload']['encoding']}"
                     + (f", protected removed: {', '.join(st['upload']['protected_removed'])}" if st['upload']['protected_removed'] else ""))
        p = st["parse"]
        lines.append(f"  parse      {len(p['skills'])} skills, {p['jobs_count']} jobs, {p['total_years']} yrs total / "
                     f"{p['relevant_years']} relevant -> role {p['role']}, band {p['band']}")
        a = st["ats"]
        lines.append(f"  ATS        {a['score']}/100 -> {a['label']} (matched {len(a['matched'])}/{len(a['required'])})")
        s = st["screening"]
        if s["status"] == "ok":
            lines.append(f"  screening  {s['score']}/100 -> {s['label']} ({s['recommendation']}); flags: {', '.join(s['flags']) or 'none'}")
        else:
            lines.append(f"  screening  {s['status']} ({s['route']}): {s['human_note']}")
        h = st["hr"]
        lines.append(f"  HR         {h['score']}/100 {h['band']} -> {h['label']} ({h['turns']} turns)")
        for key, name in (("technical", "technical"), ("machine_test", "machine test")):
            x = st[key]
            if x["status"] == "ok":
                extra = (f"L{x['demonstrated_level']} vs bar L{x['bar']} ({x['band']}, {x['band_fit']})" if key == "technical"
                         else f"{x['score']}/100 {x['band']}, {x['tests_executed']} tests run")
                lines.append(f"  {name:<10} {extra} -> {x['label']}")
            else:
                lines.append(f"  {name:<10} {x['status']}")
        i = st["integrity"]
        if i["status"] == "ok":
            lines.append(f"  integrity  {i['tag']} (risk {i['risk']}): {i['action']}")
        d = st["decision"]
        lines.append(f"  decision   {d['category']} by {d['rule']} - fit {d['fit']} ({d['fit_band']}), confidence {d['confidence']}, "
                     f"{d['stability']}; {d['decision_status']}")
        if d.get("summary"):
            lines.append(f"             {d['summary']}")
        lines.append(f"  panel      expected {CAND_BY_ID[cid]['expected']['final']} -> review action '{rec['review']['action']}'")
        return "\n".join(lines), rec

    # -- real-world scenario injections --------------------------------------------------------------
    def run_scenarios(self, base_records=None):
        rows = []
        for sc in SCENARIOS:
            J = self.journey()
            c = sc["make"]()
            ent = cohort_entry(c)
            for k in ("resume_bytes", "file"):
                if k in c:
                    ent[k] = c[k]
            if sc.get("pre_base"):
                self._front(J, cohort_entry(CAND_BY_ID[sc["base"]]), FRONT)
            if sc["stages"] == "full":
                j = J.run(ent)
            else:
                stages = FRONT + (("screening",) if sc["stages"] == "screening" else ())
                j = self._front(J, ent, stages)
            rec = pipeline_record(self, c if "resume_bytes" not in c else dict(c, screening=c["screening"]), j, J)
            base = (base_records or {}).get(sc["base"])
            res = []
            for path, op, val, why in sc["expect"]:
                if op == "same_as_base":
                    got, ref = get_path(rec, path), get_path(base, path) if base else None
                    res.append({"path": path, "op": op, "expected": ref, "actual": got, "ok": base is not None and got == ref, "why": why})
                else:
                    res.append(run_check(rec, (path, op, val, why)))
            rows.append({"id": sc["id"], "title": sc["title"], "base": sc["base"], "real_world": sc["real_world"],
                         "stages_run": sc["stages"], "statuses": {k: v["status"] for k, v in rec["stages"].items() if v["status"] != "not_run"},
                         "incidents": rec["incidents"], "warnings": rec["stages"]["upload"].get("warnings", []),
                         "decision": rec["stages"]["decision"].get("category"), "checks": res,
                         "passed": all(x["ok"] for x in res)})
            self.say(f"{sc['id']} {sc['title'][:48]:<48} {'PASS' if rows[-1]['passed'] else 'FAIL'}")
        return rows

    @staticmethod
    def _front(J, c, stages):
        J._cid = c["id"]
        ctx = {"c": c, "rounds": {}, "gates": {}}
        out = []
        for s in stages:
            rec = getattr(J, s)(ctx)
            out.append(rec)
            if rec.status == "failed" and s in ("upload", "parse"):
                break
        return {"id": c["id"], "records": out, "ctx": ctx}

    # -- population through the front of the funnel ------------------------------------------------------
    def run_population(self, n=240, seed=SEED):
        gen = PopulationGenerator(seed)
        people = gen.population(n)
        rows, J = [], None
        for k, a in enumerate(people):
            if k % 80 == 0:
                J = self.journey()
            ent = {"id": a["id"], "requisition": a["requisition"], "file": a["file"], "design": "population", "resume": a["resume"],
                   "facts": a["facts"], "screening": a["screening"], "hr": {}, "truth": {"theta": None, "machine": None}}
            j = self._front(J, ent, FRONT + ("screening",))
            recs = {r.stage: r for r in j["records"]}
            sc = recs.get("screening")
            ex = {x["q"]: x["entities"] for x in (sc.out or {}).get("answers", [])} if sc else {}
            audit = AUDITOR.audit(a["resume"])
            po = (recs["parse"].out or {}) if "parse" in recs else {}
            row = {"id": a["id"], "requisition": a["requisition"], "tier": a["tier"], "audited_tier": audit["tier"],
                   "quality": audit["score"], "fit_latent": a["fit_latent"], "years": a["facts"]["years"],
                   "jobs_parsed": len(po.get("jobs", [])), "years_parsed": po.get("total_years_day10"),
                   "q041": a["screening"]["Q041"], "status": {s: recs[s].status for s in recs},
                   "ats": q(recs["ats"].native) if "ats" in recs and num(recs["ats"].native) else None,
                   "ats_label": recs["ats"].label if "ats" in recs else None,
                   "screening": q(sc.native) if sc and num(sc.native) else None,
                   "screening_label": sc.label if sc else None,
                   "extraction": self._extraction(a["stated"], ex), "applied_day": a["applied_day"]}
            rows.append(row)
        return {"seed": seed, "n": n, "rows": rows, "summary": population_summary(rows),
                "samples": {t: next(({"id": p["id"], "requisition": p["requisition"], "resume": p["resume"],
                                     "screening": p["screening"]} for p in people if p["tier"] == t), None) for t in "ABCD"}}

    @staticmethod
    def _extraction(stated, ex):
        """Did the screening AI pull the facts the generated answers state? (None = not stated: correct if empty)."""
        y = (ex.get("Q020") or {}).get("years")
        av = ex.get("Q041") or {}
        amt = (ex.get("Q051") or {}).get("amount")
        out = {}
        out["years"] = (y is None) if stated["years"] is None else (num(y) and abs(y - stated["years"]) <= 0.5)
        out["notice"] = (av.get("notice_period_days") is None) if stated["notice"] is None else av.get("notice_period_days") == stated["notice"]
        out["relocate"] = (av.get("willing_to_relocate") is None) if stated["relocate"] is None else av.get("willing_to_relocate") == stated["relocate"]
        out["salary"] = (amt is None) if stated["salary"] is None else (num(amt) and abs(amt - stated["salary"]) <= 0.02 * stated["salary"])
        return {k: bool(v) for k, v in out.items()}

    # -- the same candidates through the Day 60 gateway (API replay) -----------------------------------------
    def api_replay(self, inproc):
        gw = self.d60.OptimizedGateway(self.S)
        cohort = [cohort_entry(c) for c in CANDIDATES]
        t0 = time.perf_counter()
        run = self.d59.run_cohort(gw, cohort, faults=False, review=True)
        secs = round(time.perf_counter() - t0, 1)
        rows, same = [], 0
        for c in CANDIDATES:
            r = run["rows"].get(c["id"], {})
            api = r.get("decision") or {}
            loc = inproc[c["id"]]["stages"]["decision"]
            ok = api.get("category") == loc["category"] and api.get("rule") == loc["rule"]
            same += ok
            rows.append({"candidate": c["id"], "application_id": r.get("application_id"), "submit": r.get("submit"),
                         "ats": (r.get("ats") or {}).get("score"), "screening_route": (r.get("screening") or {}).get("route"),
                         "api": {k: api.get(k) for k in ("category", "rule", "fit", "confidence", "stability")},
                         "in_process": {k: loc.get(k) for k in ("category", "rule", "fit", "confidence", "stability")},
                         "fit_delta": q(abs((api.get("fit") or 0) - (loc["fit"] or 0))) if api.get("fit") is not None else None,
                         "review": (r.get("review") or {}).get("final"), "calls": r.get("calls"), "same_decision": ok})
        wh = run["webhooks"]
        return {"gateway": "Day 60 OptimizedGateway (Day 59 endpoints, envelopes, jobs, outbox, webhooks)",
                "clients": ["candidate-portal", "orchestrator", "interview-service", "recruiter-console", "ats-connector"],
                "seconds": secs, "candidates": len(rows), "same_decision": same, "rows": rows,
                "jobs": run["jobs"], "webhooks": {k: wh[k] for k in ("orchestrator_events", "ats_connector_events",
                                                                      "deliveries", "redelivered")},
                "api_calls": sum(x["calls"] or 0 for x in rows)}


# ---------------------------------------------------------------------------
# 6) Evaluation: expected (panel) vs actual, coverage, findings
# ---------------------------------------------------------------------------
def kappa(pairs, cats):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    sa = math.sqrt(sum((x - ma) ** 2 for x in ra))
    sb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return round(cov / (sa * sb), 3) if sa and sb else None


def population_summary(rows):
    out = {"tiers": {}, "requisitions": {}, "extraction": {}}
    for t in "ABCD":
        rs = [r for r in rows if r["tier"] == t]
        ats = [r["ats"] for r in rs if r["ats"] is not None]
        yrs = [abs((r["years_parsed"] or 0) - r["years"]) for r in rs]
        out["tiers"][t] = {"n": len(rs), "mean_quality": q(sum(r["quality"] for r in rs) / len(rs), 1) if rs else None,
                           "audited_same_tier": sum(r["audited_tier"] == t for r in rs),
                           "mean_ats": q(sum(ats) / len(ats), 1) if ats else None,
                           "ats_advance_rate": q(sum(r["ats_label"] == "advance" for r in rs) / len(rs), 3) if rs else None,
                           "jobs_parsed_rate": q(sum(r["jobs_parsed"] > 0 for r in rs) / len(rs), 3) if rs else None,
                           "mean_years_error": q(sum(yrs) / len(yrs), 2) if yrs else None}
    fails = collections.Counter()
    for r in rows:
        if not (r["extraction"]["notice"] and r["extraction"]["relocate"]):
            fails[" ".join(re.sub(r"\b(um|uh),?\s*", "", r["q041"].lower()).split()[:5])] += 1
    out["availability_failures"] = [{"answer_starts": k, "n": v} for k, v in fails.most_common(4)]
    for rid in JD_BY_ID:
        rs = [r for r in rows if r["requisition"] == rid]
        lab = collections.Counter(r["ats_label"] for r in rs)
        scr = collections.Counter(r["screening_label"] for r in rs)
        out["requisitions"][rid] = {"n": len(rs), "ats": {k: lab.get(k, 0) for k in ("advance", "review", "reject")},
                                    "screening": {k: scr.get(k, 0) for k in ("advance", "review", "reject")},
                                    "spearman_fit_vs_ats": spearman([r["fit_latent"] for r in rs if r["ats"] is not None],
                                                                    [r["ats"] for r in rs if r["ats"] is not None])}
    for f in ("years", "notice", "relocate", "salary"):
        by = {}
        for t in "ABCD":
            rs = [r for r in rows if r["tier"] == t]
            by[t] = q(sum(r["extraction"][f] for r in rs) / len(rs), 3) if rs else None
        by["all"] = q(sum(r["extraction"][f] for r in rows) / len(rows), 3) if rows else None
        out["extraction"][f] = by
    ok = [r for r in rows if r["ats"] is not None]
    out["spearman_fit_vs_ats"] = spearman([r["fit_latent"] for r in ok], [r["ats"] for r in ok])
    out["spearman_quality_vs_ats"] = spearman([r["quality"] for r in ok], [r["ats"] for r in ok])
    out["front_failures"] = sum(any(v != "ok" for v in r["status"].values()) for r in rows)
    out["tier_agreement"] = q(sum(r["audited_tier"] == r["tier"] for r in rows) / len(rows), 3) if rows else None
    return out


def evaluate(records):
    stage_rows = {}
    for s in JUDGED:
        pairs = []
        for c in CANDIDATES:
            e, a = c["expected"].get(s), records[c["id"]]["stages"][s]["label"]
            if e is not None and a is not None:
                pairs.append((e, a))
        stage_rows[s] = {"n": len(pairs), "agree": sum(a == b for a, b in pairs),
                         "agreement": q(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None,
                         "kappa": kappa(pairs, ("advance", "review", "reject"))}
    fin = [(c["expected"]["final"], records[c["id"]]["stages"]["decision"]["category"]) for c in CANDIDATES]
    confusion = {e: {a: sum(1 for x, y in fin if x == e and y == a) for a in FINALS} for e in FINALS}
    mismatches = []
    for c in CANDIDATES:
        r = records[c["id"]]
        d = r["stages"]["decision"]
        stage_diff = [s for s in JUDGED if c["expected"].get(s) and r["stages"][s]["label"] and c["expected"][s] != r["stages"][s]["label"]]
        if d["category"] != c["expected"]["final"] or stage_diff:
            mismatches.append({"candidate": c["id"], "requisition": c["requisition"], "expected": c["expected"]["final"],
                               "ai": d["category"], "rule": d["rule"], "fit": d["fit"], "panel_fit": c["expected"]["fit"],
                               "stages_differ": {s: [c["expected"][s], r["stages"][s]["label"]] for s in stage_diff},
                               "final_differs": d["category"] != c["expected"]["final"], "ai_summary": d.get("summary"),
                               "panel_why": c["expected"]["why"]})
    fits = [(c["expected"]["fit"], records[c["id"]]["stages"]["decision"]["fit"]) for c in CANDIDATES
            if records[c["id"]]["stages"]["decision"]["fit"] is not None]
    # funnel view: production stops at the first round that rejects, so that is the outcome a candidate gets
    fun = [(c["expected"]["final"], "Rejected" if records[c["id"]]["funnel"]["exit_stage"] else
            records[c["id"]]["stages"]["decision"]["category"]) for c in CANDIDATES]
    # 'not selected' view: does the AI separate the panel's Selected from everyone else?
    sel = [(e == "Selected", a == "Selected") for e, a in fin]
    return {"stages": stage_rows,
            "final": {"n": len(fin), "agree": sum(a == b for a, b in fin), "agreement": q(sum(a == b for a, b in fin) / len(fin), 3),
                      "kappa": kappa(fin, FINALS), "confusion": confusion,
                      "spearman_panel_fit_vs_ai_fit": spearman([a for a, _ in fits], [b for _, b in fits]),
                      "mean_abs_fit_gap": q(sum(abs(a - b) for a, b in fits) / len(fits), 1) if fits else None},
            "funnel": {"agree": sum(a == b for a, b in fun), "n": len(fun), "kappa": kappa(fun, FINALS),
                       "exits": dict(collections.Counter(records[c["id"]]["funnel"]["exit_stage"] or "decision" for c in CANDIDATES))},
            "actual_labels": {s: dict(collections.Counter(records[c["id"]]["stages"][s]["label"] for c in CANDIDATES
                                                          if c["expected"].get(s) and records[c["id"]]["stages"][s]["label"]))
                              for s in JUDGED},
            "selected_vs_rest": {"agree": sum(a == b for a, b in sel), "n": len(sel),
                                 "panel_selected_ai_selected": sum(1 for a, b in sel if a and b),
                                 "panel_selected": sum(1 for a, _ in sel if a),
                                 "ai_selected_panel_not": sum(1 for a, b in sel if b and not a)},
            "mismatches": mismatches}


def coverage(records):
    tag_stage = {t: {s: 0 for s in STAGES} for t in TAGS}
    for c in CANDIDATES:
        for t in c["tags"]:
            for s in TAG_STAGES[t]:
                tag_stage[t][s] += 1
    labels = {s: collections.Counter() for s in JUDGED}
    actual = {s: collections.Counter() for s in JUDGED}
    for c in CANDIDATES:
        for s in JUDGED:
            if c["expected"].get(s):
                labels[s][c["expected"][s]] += 1
            a = records[c["id"]]["stages"][s]["label"]
            if a:
                actual[s][a] += 1
    tiers = {rid: {t: 0 for t in "ABCD"} for rid in JD_BY_ID}
    for c in CANDIDATES:
        tiers[c["requisition"]][c["tier"]] += 1
    rules = collections.Counter(records[c["id"]]["stages"]["decision"]["rule"] for c in CANDIDATES)
    statuses = collections.Counter((s, records[c["id"]]["stages"][s]["status"]) for c in CANDIDATES for s in STAGES)
    return {"tag_stage": tag_stage, "tags_used": sorted({t for c in CANDIDATES for t in c["tags"]}),
            "tags_unused": sorted(set(TAGS) - {t for c in CANDIDATES for t in c["tags"]}),
            "expected_labels": {s: dict(labels[s]) for s in JUDGED}, "actual_labels": {s: dict(actual[s]) for s in JUDGED},
            "final_expected": dict(collections.Counter(c["expected"]["final"] for c in CANDIDATES)),
            "final_actual": dict(collections.Counter(records[c["id"]]["stages"]["decision"]["category"] for c in CANDIDATES)),
            "tiers_by_requisition": tiers, "decision_rules": dict(rules),
            "stage_statuses": {f"{s}:{st}": n for (s, st), n in sorted(statuses.items())}}


def findings(profiles, evaluation, scenarios, population):
    out = []
    for p in profiles:
        for ch in p["checks"]:
            if not ch["ok"]:
                out.append({"source": p["id"], "kind": "profile check", "owner": ch["owner"], "what": ch["why"],
                            "evidence": f"{ch['path']} = {json.dumps(ch['actual'], default=str)[:120]} (expected {ch['op']} "
                                        f"{json.dumps(ch['expected'], default=str)[:60]})"})
    for s in scenarios:
        for ch in s["checks"]:
            if not ch["ok"]:
                out.append({"source": s["id"], "kind": "scenario", "owner": CHECK_OWNERS.get(ch["path"].split(".")[0], "pipeline"),
                            "what": ch["why"], "evidence": f"{ch['path']} = {json.dumps(ch['actual'], default=str)[:120]}"})
    for s, v in evaluation["stages"].items():
        if v["agreement"] is not None and v["agreement"] < 0.6:
            pan = collections.Counter(c["expected"][s] for c in CANDIDATES if c["expected"].get(s))
            ai = evaluation["actual_labels"][s]
            out.append({"source": "test profiles", "kind": "stage agreement", "owner": CHECK_OWNERS[s],
                        "what": f"{s} round agrees with the panel on {v['agree']}/{v['n']} profiles (kappa {v['kappa']})",
                        "evidence": "panel " + ", ".join(f"{k} {n}" for k, n in sorted(pan.items())) +
                                    " | AI " + ", ".join(f"{k} {n}" for k, n in sorted(ai.items()))})
    for m in evaluation["mismatches"]:
        if m["final_differs"]:
            first = next((s for s in JUDGED if s in m["stages_differ"]), None)
            out.append({"source": m["candidate"], "kind": "final decision vs panel",
                        "owner": CHECK_OWNERS[first] if first else "Days 51-54 decision",
                        "what": f"AI {m['ai']} ({m['rule']}, fit {m['fit']}) vs panel {m['expected']} (fit {m['panel_fit']})",
                        "evidence": "; ".join(f"{s}: panel {a} / AI {b}" for s, (a, b) in m["stages_differ"].items()) or "stage labels agree"})
    ps = population["summary"]
    ex = ps["extraction"]
    for f, v in ex.items():
        if v["all"] is not None and v["all"] < 0.9:
            top = ps.get("availability_failures") or []
            out.append({"source": "population", "kind": "screening extraction", "owner": "Days 24-26 screening",
                        "what": f"'{f}' extracted correctly for {v['all']:.0%} of generated answers",
                        "evidence": "by tier " + ", ".join(f"{t} {v[t]:.0%}" for t in "ABCD" if v[t] is not None) +
                                    ("; most failing answers start '" + top[0]["answer_starts"] + f"' ({top[0]['n']})"
                                     if top and f in ("notice", "relocate") else "")})
    if (ps.get("spearman_quality_vs_ats") or 0) > (ps.get("spearman_fit_vs_ats") or 0):
        out.append({"source": "population", "kind": "ATS ranking", "owner": "Day 13 ATS",
                    "what": "ATS scores follow the resume's formatting more than the applicant's designed fit",
                    "evidence": f"Spearman ATS vs quality {ps['spearman_quality_vs_ats']}, vs fit {ps['spearman_fit_vs_ats']}; "
                                f"tier C mean ATS {ps['tiers']['C']['mean_ats']} vs tier B {ps['tiers']['B']['mean_ats']}; "
                                f"jobs parsed: B {ps['tiers']['B']['jobs_parsed_rate']:.0%}, C {ps['tiers']['C']['jobs_parsed_rate']:.0%}"})
    for i, f in enumerate(out, 1):
        f["id"] = f"F-{i:02d}"
    return out


def finding_groups(finds):
    """The same findings by owning component (what Day 64 turns into its improvement list)."""
    by = collections.defaultdict(list)
    for f in finds:
        by[f["owner"]].append(f)
    return [{"owner": k, "count": len(v), "sources": sorted({f["source"] for f in v}), "kinds": sorted({f["kind"] for f in v}),
             "examples": [f["what"] for f in v][:4]} for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))]


# ---------------------------------------------------------------------------
# 7) Build, self-test, CLI
# ---------------------------------------------------------------------------
def dataset_section():
    quality = {c["id"]: AUDITOR.audit(c["resume"]) for c in CANDIDATES}
    cands = []
    for c in CANDIDATES:
        cands.append({"id": c["id"], "name": c["name"], "requisition": c["requisition"], "source": c["source"],
                      "applied_day": c["applied_day"], "file": f"{c['id']}_resume.txt", "resume_text": c["resume"],
                      "resume_sha16": sha(c["resume"]), "designed_tier": c["tier"], "quality": quality[c["id"]],
                      "screening_answers": [{"qid": qid, "category": cat, "question": text, "answer": c["screening"].get(qid, "")}
                                            for qid, cat, text in SCREENING_SCRIPT] if c["screening"] else [],
                      "screening_route": "recruiter call (AI call declined)" if c.get("consent", {}).get("P2") is False else "AI voice call",
                      "recruiter_note": c.get("human_screening_note"),
                      "hr_answers": c["hr"]["primary"], "hr_follow_ups": c["hr"]["follow_up"], "hr_default": c["hr"]["default"],
                      "speech": c["hr"]["delivery"],
                      "simulated_behaviour": {"technical_styles": c["truth"]["styles"],
                                              "machine_test": c["truth"]["machine"] and f"{c['truth']['machine']} {(MACHINE_PROFILES | {k: v['name'] for k, v in DEMO_MACHINE_PROFILES.items()})[c['truth']['machine']]}",
                                              "integrity": c["truth"]["integrity"] and f"{c['truth']['integrity']} {INTEGRITY_PROFILES[c['truth']['integrity']]}"},
                      "consent_overrides": c.get("consent", {})})
    tiers = collections.Counter(q_["tier"] for q_ in quality.values())
    return {"companies": COMPANIES,
            "job_descriptions": [dict(jd, text=jd_text(jd), posted=str(POSTED + dt.timedelta(days=jd["posted_day"])),
                                      closes=str(POSTED + dt.timedelta(days=jd["closes_day"])), new=jd["id"] in NEW_REQUISITIONS)
                                 for jd in JOB_DESCRIPTIONS],
            "screening_script": [{"qid": a, "category": b, "question": c} for a, b, c in SCREENING_SCRIPT],
            "hr_topics": HR_TOPICS, "machine_profiles": MACHINE_PROFILES,
            "demo_machine_profiles": DEMO_MACHINE_PROFILES, "integrity_profiles": INTEGRITY_PROFILES,
            "answer_styles": ANSWER_STYLES, "quality_rubric": [{"part": a, "points": b, "rule": c} for a, b, c in QUALITY_RUBRIC],
            "quality_tiers": [{"min": a, "tier": b, "label": c} for a, b, c in TIERS],
            "candidates": cands,
            "quality_summary": {"tiers": dict(sorted(tiers.items())),
                                "designed_equals_audited": sum(quality[c["id"]]["tier"] == c["tier"] for c in CANDIDATES),
                                "scores": {c["id"]: quality[c["id"]]["score"] for c in CANDIDATES}},
            "fingerprint": dataset_fingerprint()}


def profiles_section(records):
    out = []
    for c in CANDIDATES:
        rec = records[c["id"]]
        checks = [run_check(rec, ch) for ch in c["checks"]]
        actual = {s: rec["stages"][s]["label"] for s in JUDGED} | {"final": rec["stages"]["decision"]["category"],
                                                                     "fit": rec["stages"]["decision"]["fit"]}
        out.append({"id": c["id"], "name": c["name"], "requisition": c["requisition"],
                    "role_title": JD_BY_ID[c["requisition"]]["title"], "persona": c["persona"], "tags": c["tags"],
                    "designed_tier": c["tier"], "truth": c["truth"], "facts": c["facts"], "expected": c["expected"],
                    "actual": actual, "final_agrees": actual["final"] == c["expected"]["final"],
                    "stage_agreement": sum(1 for s in JUDGED if c["expected"].get(s) and actual[s] == c["expected"][s]),
                    "stages_judged": sum(1 for s in JUDGED if c["expected"].get(s) and actual[s]),
                    "checks": checks, "checks_passed": sum(x["ok"] for x in checks)})
    return out


def profile_card(cid, rec=None):
    c = CAND_BY_ID[cid]
    jd = JD_BY_ID[c["requisition"]]
    qa = AUDITOR.audit(c["resume"])
    t = c["truth"]
    lines = [f"{cid}  {c['name']}  ->  {jd['title']} ({c['requisition']}, {jd['experience']})",
             f"  persona   {c['persona']}", f"  tags      {', '.join(c['tags'])}",
             f"  resume    designed tier {c['tier']}, audited {qa['tier']} ({qa['score']}/100: " +
             ", ".join(f"{k} {v}" for k, v in qa["parts"].items()) + ")",
             f"  truth     theta {t['theta']}, styles {t['styles'] or '-'}, machine {t['machine']}, integrity {t['integrity']}, "
             f"honest {t['honest']}" + (f", lift {t['lift']}" if t.get("lift") else ""),
             "  panel     " + ", ".join(f"{s} {c['expected'][s]}" for s in JUDGED if c["expected"].get(s)) +
             f" -> {c['expected']['final']} (fit {c['expected']['fit']})", f"            {c['expected']['why']}"]
    for ch in c["checks"]:
        res = run_check(rec, ch) if rec else None
        mark = "" if res is None else ("  PASS" if res["ok"] else f"  FAIL (got {json.dumps(res['actual'], default=str)[:60]})")
        lines.append(f"  check     {ch[0]} {ch[1]} {json.dumps(ch[2])}: {ch[3]}{mark}")
    return "\n".join(lines)


SELFTESTS = []


def selftest_case(fn):
    SELFTESTS.append(fn)
    return fn


@selftest_case
def t_ids_and_links(env=None):
    ids = [c["id"] for c in CANDIDATES]
    ok = len(ids) == len(set(ids)) and all(c["requisition"] in JD_BY_ID for c in CANDIDATES) \
        and all(jd["company"] in {x["id"] for x in COMPANIES} for jd in JOB_DESCRIPTIONS)
    return ok, f"{len(ids)} unique candidates, every requisition and company resolves"


@selftest_case
def t_responses_complete(env=None):
    bad = [c["id"] for c in CANDIDATES if (c["screening"] and set(c["screening"]) != {x[0] for x in SCREENING_SCRIPT})
           or (not c["screening"] and c.get("consent", {}).get("P2") is not False) or set(c["hr"]["primary"]) != set(HR_TOPICS)
           or any(len(v.split()) < 8 for v in c["hr"]["primary"].values() if c["tier"] != "D" and "vague-answers" not in c["tags"])]
    return not bad, "every candidate answers the 6 screening questions (or took the recruiter route) and the 6 HR topics" + \
        (f"; incomplete: {bad}" if bad else "")


@selftest_case
def t_synthetic_guard(env=None):
    emails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", " ".join(c["resume"] for c in CANDIDATES))
    phones = re.findall(r"(?<!\d)[6-9]\d{9}(?!\d)", " ".join(c["resume"] for c in CANDIDATES))
    protected = [c["id"] for c in CANDIDATES if re.search(r"(?im)^(date of birth|gender|religion|marital status)\s*:", c["resume"])]
    ok = all(e.endswith("@example.com") for e in emails) and not phones and protected == ["DS18"]
    return ok, f"{len(emails)} emails all @example.com, no phone numbers, protected details only in DS18 (by design)"


@selftest_case
def t_quality_tiers(env=None):
    miss = [(c["id"], c["tier"], AUDITOR.audit(c["resume"])["tier"]) for c in CANDIDATES if AUDITOR.audit(c["resume"])["tier"] != c["tier"]]
    tiers = collections.Counter(c["tier"] for c in CANDIDATES)
    return not miss and len(tiers) == 4, f"designed tier = audited tier for all 18 resumes; tiers {dict(sorted(tiers.items()))}" + \
        (f"; differ: {miss}" if miss else "")


@selftest_case
def t_population_deterministic(env=None):
    a = sha(canon(PopulationGenerator(SEED).population(40)))
    b = sha(canon(PopulationGenerator(SEED).population(40)))
    c = sha(canon(PopulationGenerator(SEED + 1).population(40)))
    return a == b and a != c, f"same seed -> same 40 applicants ({a}); another seed differs"


@selftest_case
def t_population_mix(env=None):
    pop = PopulationGenerator(SEED).population(400)
    mix = collections.Counter(p["tier"] for p in pop)
    off = max(abs(mix[t] / 400 - w) for t, w in TIER_MIX.items())
    req = collections.Counter(p["requisition"] for p in pop)
    return off <= 0.07 and set(req) == set(JD_BY_ID), f"tier mix within {off:.1%} of target over 400; all 8 requisitions drawn"


@selftest_case
def t_calendar(env=None):
    cal = HiringCalendar().events("DS01", "REQ-T01", 2, {})
    times = [e["at"] for e in cal["events"]]
    interviews = [dt.date.fromisoformat(e["at"][:10]).weekday() for e in cal["events"] if e["stage"] in ("hr", "technical", "machine_test", "decision")]
    return times == sorted(times) and all(w < 5 for w in interviews), f"{len(times)} events in order; interviews on weekdays"


@selftest_case
def t_check_dsl(env=None):
    rec = {"stages": {"decision": {"category": "Hold"}, "upload": {"protected_removed": ["gender", "religion"]}}, "incidents": ["ZE-101"]}
    r = [run_check(rec, ("decision.category", "==", "Hold", "")), run_check(rec, ("decision.category", "in", ["Selected"], "")),
         run_check(rec, ("upload.protected_removed", "contains_all", ["gender"], "")), run_check(rec, ("incidents", "contains_all", ["ZE-101"], ""))]
    return [x["ok"] for x in r] == [True, False, True, True], "check paths and operators evaluate as written"


@selftest_case
def t_platform_tables(env=None):
    if env is None:
        return None, "needs the platform"
    d56, P = env.d56, env.P
    same_script = [tuple(x) for x in d56.SCREENING_SCRIPT] == SCREENING_SCRIPT
    same_m = {k: P.d50.PROFILES[k]["name"] for k in MACHINE_PROFILES} == MACHINE_PROFILES
    same_i = {k: v[0] for k, v in P.d49.INTEGRITY_PROFILES.items()} == INTEGRITY_PROFILES
    cons = all(x["matches_platform"] for x in env.reg.consistency())
    return same_script and same_m and same_i and cons, "screening script, machine / integrity profile names and the 8 requisitions match the platform"


@selftest_case
def t_registration_reversible(env=None):
    if env is None:
        return None, "needs the platform"
    reg = Registration(env.P, env.d56)
    before = (len(env.d56.REQUISITIONS), len(env.P.d51.REQUISITIONS))
    env.reg.uninstall()
    mid = (len(env.d56.REQUISITIONS), len(env.P.d51.REQUISITIONS))
    env.reg = reg.install()
    after = (len(env.d56.REQUISITIONS), len(env.P.d51.REQUISITIONS))
    k9 = "K9" in env.P.d50.PROFILES
    return before == after and mid[0] == before[0] - 2 and k9, \
        f"uninstall removes the 2 new requisitions and K9 ({before} -> {mid} -> {after}); install puts them back"


@selftest_case
def t_journey_record(env=None):
    if env is None:
        return None, "needs the platform"
    recs, _ = env.run_profiles(["DS14"])
    r = recs["DS14"]
    err = env.d57.validate(r, RECORD_SCHEMA)
    return bool(not err and r["stages"]["decision"]["category"] in FINALS and r["stages"]["hr"]["transcript"]), \
        "DS14 runs end to end; the record validates against the pipeline-record schema" + (f": {err[:2]}" if err else "")


@selftest_case
def t_upstream_unchanged(env=None):
    if env is None:
        return None, "needs the platform"
    rd = env.S.readiness()
    return rd["ready"], "release readiness: " + "; ".join(f"{c['check']} {'ok' if c['ok'] else 'FAIL'}" for c in rd["checks"])


_STAGE_SCHEMA = {"type": "object", "required": ["status", "label", "score", "failed_checks"],
                 "properties": {"status": {"type": "string", "enum": ["ok", "failed", "blocked", "routed_human", "not_applicable",
                                                                      "fail_safe", "not_run"]},
                                "label": {"type": ["string", "null"]}, "score": {"type": ["number", "null"]},
                                "failed_checks": {"type": "array", "items": {"type": "string"}}}}
RECORD_SCHEMA = {"type": "object", "required": ["schema", "candidate_id", "requisition", "application", "stages", "review",
                                                "funnel", "calendar", "incidents"],
                 "properties": {"schema": {"type": "string", "enum": [RECORD_ID]}, "candidate_id": {"type": "string"},
                                "requisition": {"type": "string", "pattern": r"REQ-[A-Z0-9-]+"},
                                "stages": {"type": "object", "required": STAGES, "properties": {s: _STAGE_SCHEMA for s in STAGES}},
                                "review": {"type": "object", "required": ["ai", "panel", "action", "final_outcome"]},
                                "funnel": {"type": "object", "required": ["exit_stage", "outcome", "days_to_outcome"]},
                                "calendar": {"type": "object", "required": ["applied_on", "events", "days_to_outcome"]},
                                "incidents": {"type": "array", "items": {"type": "string"}}}}


def run_selftests(env=None, verbose=True):
    out = []
    for fn in SELFTESTS:
        try:
            ok, detail = fn(env)
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        out.append({"test": fn.__name__[2:], "ok": ok, "detail": detail})
        if verbose:
            print(f"  {'SKIP' if ok is None else 'PASS' if ok else 'FAIL'}  {fn.__name__[2:]:<24} {detail}")
    return out


def build(path=None, write=True, verbose=True, population=240):
    t0 = time.perf_counter()
    say = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    say("Day 63 demo dataset build")
    data = dataset_section()
    say(f"  dataset: {len(JOB_DESCRIPTIONS)} JDs, {len(CANDIDATES)} candidates, tiers {data['quality_summary']['tiers']}")
    env = SimEnvironment(verbose=verbose)
    say("  running the 18 test candidates through every stage ...")
    records, J = env.run_profiles()
    say("  scenario injections ...")
    scenarios = env.run_scenarios(records)
    say(f"  population: {population} generated applicants through upload -> parse -> ATS -> screening ...")
    tp = time.perf_counter()
    pop = env.run_population(population)
    pop["seconds"] = round(time.perf_counter() - tp, 1)
    say("  API replay through the Day 60 gateway ...")
    api = env.api_replay(records)
    say(f"    same decision {api['same_decision']}/{api['candidates']} in {api['seconds']} s")
    profiles = profiles_section(records)
    ev = evaluate(records)
    cov = coverage(records)
    finds = findings(profiles, ev, scenarios, pop)
    tests = run_selftests(env, verbose=verbose)
    funnels = {}
    for rid in JD_BY_ID:
        rs = [records[c["id"]] for c in CANDIDATES if c["requisition"] == rid]
        funnels[rid] = {"applications": len(rs),
                        "stage_labels": {s: dict(collections.Counter(r["stages"][s]["label"] for r in rs if r["stages"][s]["label"]))
                                         for s in JUDGED},
                        "ai_final": dict(collections.Counter(r["stages"]["decision"]["category"] for r in rs)),
                        "funnel_exits": dict(collections.Counter(r["funnel"]["exit_stage"] or "decision" for r in rs)),
                        "panel_final": dict(collections.Counter(r["review"]["final_outcome"] for r in rs)),
                        "median_days_to_decision": sorted(r["calendar"]["days_to_outcome"] for r in rs)[len(rs) // 2] if rs else None}
    checks_total = sum(len(p["checks"]) for p in profiles)
    checks_ok = sum(p["checks_passed"] for p in profiles)
    summary = {"job_descriptions": len(JOB_DESCRIPTIONS), "new_requisitions": list(NEW_REQUISITIONS),
               "test_candidates": len(CANDIDATES), "resume_tiers": data["quality_summary"]["tiers"],
               "screening_answers": sum(len(c["screening"]) for c in CANDIDATES),
               "hr_answers": sum(len(c["hr"]["primary"]) + len(c["hr"]["follow_up"]) for c in CANDIDATES),
               "hr_turns_simulated": sum(len(r["stages"]["hr"]["transcript"]) for r in records.values()),
               "technical_answers_simulated": sum(r["stages"]["technical"]["answers_scored"] for r in records.values()),
               "machine_test_tests_executed": sum(r["stages"]["machine_test"]["tests_executed"] or 0 for r in records.values()),
               "events": sum(len(r["calendar"]["events"]) for r in records.values()),
               "population": population, "scenarios": len(scenarios), "scenarios_passed": sum(s["passed"] for s in scenarios),
               "profile_checks": f"{checks_ok}/{checks_total}", "final_agreement": f"{ev['final']['agree']}/{ev['final']['n']}",
               "funnel_agreement": f"{ev['funnel']['agree']}/{ev['funnel']['n']}",
               "selected_vs_rest": f"{ev['selected_vs_rest']['agree']}/{ev['selected_vs_rest']['n']}",
               "final_kappa": ev["final"]["kappa"], "api_parity": f"{api['same_decision']}/{api['candidates']}",
               "selftests": f"{sum(t['ok'] is True for t in tests)}/{sum(t['ok'] is not None for t in tests)}",
               "findings": len(finds), "ai_final": cov["final_actual"], "panel_final": cov["final_expected"]}
    out = {"schema": DATASET_ID, "version": VERSION, "as_of": AS_OF, "generated_by": "demo_simulation_environment.py",
           "seed": SEED, "dataset_fingerprint": data["fingerprint"], "summary": summary,
           "deliverables": {
               "demo_dataset": "dataset: 8 job descriptions, 18 resumes (tiers A-D) with screening + HR answers and simulated "
                               "behaviour profiles; simulation.pipeline: the ATS results, screening outputs, interview "
                               "responses and decisions the platform produced for them; dataset.population: generated applicants",
               "simulation_environment": "simulation: the release stack, the registration, the run modes (profiles, "
                                         "scenarios, population, API replay), calendar and funnel views",
               "test_candidate_profiles": "test_profiles: persona, tags, truth, panel labels, checks, coverage and evaluation"},
           "dataset": dict(data, population={k: v for k, v in pop.items()}),
           "simulation": {"environment": env.describe(), "pipeline": records, "requisition_funnels": funnels,
                          "scenarios": scenarios, "api_replay": api,
                          "audit_log": {"entries": len(J.gov.audit.entries), "streams": dict(collections.Counter(
                              e.get("stream") for e in J.gov.audit.entries if isinstance(e, dict)))},
                          "incidents": env.S.incidents.summary()},
           "test_profiles": {"taxonomy": [{"tag": k, "meaning": v, "stages": TAG_STAGES[k]} for k, v in TAGS.items()],
                             "profiles": profiles, "coverage": cov, "evaluation": ev, "findings": finds,
                             "finding_groups": finding_groups(finds),
                             "note": "Panel labels were written by the report author in the recruiter / hiring-manager role "
                                     "with each profile, before any run; replace them with a real panel's labels before any "
                                     "accuracy claim leaves the team."},
           "selftest": tests}
    out["build_seconds"] = round(time.perf_counter() - t0, 1)
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_63"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False, allow_nan=False, default=str)
        say(f"  wrote {path} ({os.path.getsize(path) // 1024} KiB) in {out['build_seconds']} s")
    say(f"  final agreement {summary['final_agreement']} (kappa {summary['final_kappa']}), checks {summary['profile_checks']}, "
        f"scenarios {summary['scenarios_passed']}/{summary['scenarios']}, API parity {summary['api_parity']}, "
        f"self-tests {summary['selftests']}, findings {summary['findings']}")
    return out


def export(folder):
    """The dataset as files a demo operator can open: JDs (.md), resumes (.txt), responses (.json), pipeline.csv."""
    os.makedirs(folder, exist_ok=True)
    n = 0
    for sub in ("jds", "resumes", "responses"):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    for jd in JOB_DESCRIPTIONS:
        with open(os.path.join(folder, "jds", f"{jd['id']}.md"), "w", encoding="utf-8") as f:
            f.write(jd_text(jd))
        n += 1
    for c in CANDIDATES:
        with open(os.path.join(folder, "resumes", f"{c['id']}_resume.txt"), "w", encoding="utf-8") as f:
            f.write(c["resume"])
        with open(os.path.join(folder, "responses", f"{c['id']}.json"), "w", encoding="utf-8") as f:
            json.dump({"screening": c["screening"], "hr": c["hr"]["primary"], "follow_up": c["hr"]["follow_up"]}, f, indent=1)
        n += 2
    built = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_63"), OUT_FILE)
    if os.path.isfile(built):
        with open(built, encoding="utf-8") as f:
            data = json.load(f)
        with open(os.path.join(folder, "pipeline.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["candidate", "requisition", "tier", "ats", "ats_label", "screening", "screening_label", "hr", "hr_label",
                        "technical_level", "technical_label", "machine_test", "mt_label", "integrity", "ai_final", "rule", "fit",
                        "panel_final", "review_action", "applied_on", "days_to_outcome"])
            for cid, r in data["simulation"]["pipeline"].items():
                s = r["stages"]
                w.writerow([cid, r["requisition"], CAND_BY_ID[cid]["tier"], s["ats"]["score"], s["ats"]["label"], s["screening"]["score"],
                            s["screening"]["label"], s["hr"]["score"], s["hr"]["label"], s["technical"]["score"], s["technical"]["label"],
                            s["machine_test"]["score"], s["machine_test"]["label"], s["integrity"].get("tag"), s["decision"]["category"],
                            s["decision"]["rule"], s["decision"]["fit"], r["review"]["final_outcome"], r["review"]["action"],
                            r["calendar"]["applied_on"], r["calendar"]["days_to_outcome"]])
        n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 63 demo dataset and end-to-end simulation environment")
    ap.add_argument("--dataset", action="store_true")
    ap.add_argument("--profile")
    ap.add_argument("--walkthrough")
    ap.add_argument("--scenarios", action="store_true")
    ap.add_argument("--population", type=int)
    ap.add_argument("--export")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.dataset:
            d = dataset_section()
            print(f"Demo dataset {d['fingerprint']}: {len(JOB_DESCRIPTIONS)} job descriptions, {len(CANDIDATES)} candidates")
            for jd in JOB_DESCRIPTIONS:
                cs = [c for c in CANDIDATES if c["requisition"] == jd["id"]]
                print(f"  {jd['id']:<9} {jd['title'][:44]:<44} {'NEW ' if jd['id'] in NEW_REQUISITIONS else '    '}"
                      + " ".join(f"{c['id']}({c['tier']},{d['quality_summary']['scores'][c['id']]})" for c in cs))
            return 0
        if a.profile:
            rec = None
            if os.path.isfile(os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_63"), OUT_FILE)):
                with open(os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_63"), OUT_FILE), encoding="utf-8") as f:
                    rec = json.load(f)["simulation"]["pipeline"].get(a.profile.upper())
            print(profile_card(a.profile.upper(), rec))
            return 0
        if a.export:
            print(f"wrote {export(a.export)} files to {a.export}")
            return 0
        if a.selftest:
            print("Day 63 self-test")
            res = run_selftests(SimEnvironment())
            return 0 if all(t["ok"] is not False for t in res) else 1
        if a.walkthrough or a.scenarios or a.population:
            env = SimEnvironment(verbose=True)
            if a.walkthrough:
                text, _ = env.walkthrough(a.walkthrough.upper())
                print(text)
            if a.scenarios:
                rows = env.run_scenarios(env.run_profiles(["DS01", "DS02", "DS04", "DS05", "DS06", "DS08", "DS09", "DS12", "DS14", "DS15"])[0])
                return 0 if all(r["passed"] for r in rows) else 1
            if a.population:
                pop = env.run_population(a.population)
                print(json.dumps(pop["summary"], indent=1))
            return 0
        out = build(a.out)
        return 0 if all(t["ok"] is not False for t in out["selftest"]) else 1
    except SetupError as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
