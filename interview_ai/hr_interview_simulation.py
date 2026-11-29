"""
Day 40 - HR Interview Simulation
================================
End-to-end test of the Zecpath AI HR interview system built in Days 33-39.
Single-file test harness covering the three Day 40 deliverables:

  1) HR interview test report     -> run_sessions() + build_record()
       12 simulated interview sessions, 3 per candidate type (confident,
       hesitant, inexperienced, overqualified), each run through the REAL
       modules, loaded from their day folders and fingerprinted:
         Day 34 conversation (adaptive questions, follow-ups, difficulty)
         -> simulated speech timings (wpm, latency, pauses per persona)
         -> Day 35 communication score, Day 36 confidence and stress
         -> Day 37 HR score, band, margin and decision
         -> Day 39 summary: risks, inconsistencies, final recommendation
       plus 4 retest sessions (same candidate, reworded answers).
  2) Accuracy evaluation          -> evaluate_accuracy()
       AI output vs a manual evaluation (anchored 1-5 rubric per answer and
       per session, written and frozen before any AI score was computed):
       MAE, bias, Pearson / Spearman / Kendall, Lin's concordance, Bland-Altman
       limits, bootstrap 95% intervals, band and decision agreement (weighted
       kappa, confusion matrices), per-parameter, per-answer and per-type
       results, and recall / precision of the concerns a recruiter must see.
  3) Improvement recommendations  -> build_findings(), build_recommendations()
       scoring inconsistencies from four sources: AI-vs-manual gaps (with an
       exact decomposition of every session gap), metamorphic tests (known
       input changes with an expected effect), cross-module checks, and
       detection gaps; each finding becomes a prioritised recommendation,
       and prototype fixes are measured as what-if experiments on the same
       transcripts (the Day 34-39 files are never modified).

What this is NOT: a validation on real candidates. The personas, transcripts
and manual ratings are synthetic and were written for this test (one rater);
the numbers show where the system disagrees with a careful human reading and
why, not how it will perform in production. See the Day 40 report.

Pure standard library. Requires Python 3.14 (the Day 35/36 modules do).

Usage
-----
  python hr_interview_simulation.py                   # full test, writes hr_interview_test_report.json
  python hr_interview_simulation.py --json out.json   # choose the output file
  python hr_interview_simulation.py --quick           # sessions + accuracy only (no perturbations / what-ifs)
  python hr_interview_simulation.py --session S04     # print one transcript, AI vs manual per answer
  python hr_interview_simulation.py --selftest        # built-in checks of the harness itself
  python hr_interview_simulation.py --root "path/to/zecpath-ai-hiring-platform"

Exit codes: 0 success, 1 a self-test failed, 2 setup error (module missing / bad path).
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import statistics
import sys
import zlib
from datetime import date

VERSION = "1.0.0"
REPORT_SCHEMA_ID = "zecpath/hr-interview-test-report/1.0"

# ---------------------------------------------------------------------------
# Configuration (every tunable constant lives here)
# ---------------------------------------------------------------------------
SYSTEM_MODULES = {   # the system under test: the real Day 34-39 files, loaded by path
    "day34": ("interview_ai", "dynamic_followup_engine.py", "conversation flow, adaptive follow-ups"),
    "day35": ("interview_ai", "communication_scoring_model.py", "communication score"),
    "day36": ("interview_ai", "confidence_stress_analyzer.py", "confidence, stress, contradictions, tone"),
    "day37": ("interview_ai", "hr_interview_scoring_engine.py", "HR score, band, margin, decision"),
    "day39": ("interview_ai", "interview_summary_generator.py", "risks, inconsistencies, final recommendation"),
}
CANDIDATE_TYPES = ["confident", "hesitant", "inexperienced", "overqualified"]
PARAMS = ["relevance", "communication", "confidence", "consistency"]
ANSWER_PARAMS = ["relevance", "communication", "confidence"]
DECISION_LEVEL = {"Hold": 0, "Hold - human decision": 0, "Human review": 1, "Extend interview": 1, "Advance": 2}
DECISION_LABELS = ["Hold", "Human review", "Advance"]
BANDS = [(80, "Strong"), (65, "Good"), (50, "Borderline"), (0, "Weak")]     # Day 37 bands, used for both sides
SHRINK_PRIOR = 60.0            # Day 37 shrinkage prior (used in the gap decomposition)
TOL = {"session": 10.0,        # AI vs manual session score: agreement if within 10 points
       "answer": 15.0,         # AI vs manual per-answer score
       "retest": 5.0,          # same candidate, reworded answers: allowed HR change
       "content": 3.0,         # delivery-only change: allowed relevance change
       "gaming": 3.0,          # additions without substance: allowed gain
       "fairness": 3.0,        # 'I' -> 'we' framing: allowed HR change
       "pace": 5.0}            # slower, deliberate speaker: allowed confidence change
BOOTSTRAP = {"resamples": 2000, "seed": 40}
STT_CONFIDENCE = 0.95          # simulated ASR confidence (clean audio)
FOLLOWUP_WEIGHT = 0.5          # manual aggregation: all follow-ups on a question share half its weight
ANSWER_LENGTH_BUCKETS = [(0, 20), (20, 40), (40, 80), (80, 999)]
NEGATIVE_TONE = ("negative about others", "strongly self-critical")        # the Day 36 flags that are concerns
PADDING = (" By the way, the weather in my city has been very pleasant this month. I also enjoy watching "
           "cricket at the weekend with my friends.")
STUFFING = (" Numbers like 10, 25 and 50 percent matter in every industry. Companies such as Google, Amazon "
            "and Microsoft know this too.")

# What-if prototypes (decided before they were run; never tuned on the manual ratings)
CONTENT_GATE = 15.0            # one band: delivery can lift the score at most 15 points above relevance
SENIORITY_RULE = {"multiple": 2.0, "margin_years": 5}   # flag if years >= max(2 x band max, band max + 5)
DELIVERY_NOTE = {"hesitation_per_100w": 8.0, "relevance_min": 45.0}
QUESTION_ELEMENTS = {    # Day 34 primary question -> the Day 37 elements that question asks for
    "PQ-CJ-2": ["timeline of roles", "reason for a change"],
    "PQ-CJ-3": ["reason for a change", "growth or learning"],
    "PQ-SW-1": ["strength named", "evidence for it"],
    "PQ-SW-3": ["weakness named", "evidence for it", "improvement action"],
    "PQ-TC-1": ["situation", "own action", "result"],
    "PQ-TC-2": ["situation", "own action", "result"],
    "PQ-TC-3": ["situation", "own action", "result"],
    "PQ-CG-1": ["short-term goal", "long-term goal"],
    "PQ-CG-2": ["short-term goal", "plan to get there"],
    "PQ-CG-3": ["fit with this role", "short-term goal"],
    "PQ-AC-2": ["start date or notice"],
}
PROBE_ELEMENTS = {       # Day 34 follow-up family -> the element that probe asks for, by category
    "DP-RS": {"teamwork_culture_fit": ["result"], "career_journey": ["growth or learning"],
              "strengths_weaknesses": ["improvement action"], "career_goals": ["plan to get there"]},
    "DP-RF": {"teamwork_culture_fit": ["reflection or value"], "strengths_weaknesses": ["improvement action"],
              "career_journey": ["growth or learning"]},
    "DP-PL": {"career_goals": ["plan to get there"]},
    "EX": {"strengths_weaknesses": ["evidence for it"], "teamwork_culture_fit": ["situation", "own action"]},
}
FIRST_PERSON = re.compile(r"\b(?:i|i'm|i've|i'd|my|me|we|we're|we've|our|us)\b", re.I)
NUMBER_WORDS_EXT = {"thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
                    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
WHAT_IF = [   # id, name, kind, options
    ("WI-A", "Question-aware relevance", "defect fix", {"question_aware": True}),
    ("WI-B", "Evidence-linked specificity", "defect fix", {"own_specificity": True}),
    ("WI-C", "Number words up to ninety", "defect fix", {"extended_numbers": True}),
    ("WI-D", "Seniority-gap routing", "defect fix", {"seniority": True}),
    ("WI-E", "Consistency = facts only", "trade-off", {"facts_only": True}),
    ("WI-F", "Evidence prior 50 (Day 35/36)", "trade-off", {"prior": 50.0}),
    ("WI-G", "Content gate (one band)", "defect fix", {"content_gate": CONTENT_GATE}),
    ("WI-H", "Reachable delivery-gap note", "defect fix", {"delivery_note": True}),
    ("WI-I", "Tone flag polarity", "defect fix", {"tone_polarity": True}),
    ("RC-1", "Release candidate: B+C+D+G+H+I", "combined",
     {"own_specificity": True, "extended_numbers": True, "seniority": True, "content_gate": CONTENT_GATE,
      "delivery_note": True, "tone_polarity": True}),
    ("RC-2", "RC-1 + question-aware relevance (A)", "combined",
     {"question_aware": True, "own_specificity": True, "extended_numbers": True, "seniority": True,
      "content_gate": CONTENT_GATE, "delivery_note": True, "tone_polarity": True}),
]

RUBRIC = {
    "scale": "1-5 anchored rating, half points allowed; score_0_100 = 15 x rating + 15 (1->30, 3->60, 5->90)",
    "relevance": {5: "Answers every part with a specific own example, action and outcome",
                  4: "Answers the question with a relevant example; minor gaps",
                  3: "On topic but generic or partial, or the point is buried in digression",
                  2: "Mostly generic or loosely related; claims without support",
                  1: "Non-answer, evasive or off-topic"},
    "communication": {5: "Clear, organised, concise and fluent",
                      4: "Clear with minor issues (a few fillers, slightly long)",
                      3: "Understandable but filler-heavy, disorganised or over-long",
                      2: "Hard to follow: fragmented, many restarts, or rambling far past the point",
                      1: "Too fragmentary to follow"},
    "confidence": {5: "Composed and direct; owns statements",
                   4: "Mostly assured; an occasional hedge or pause",
                   3: "Noticeable hesitation or hedging, but recovers and commits",
                   2: "Frequent long pauses, hedges or restarts; tentative throughout",
                   1: "Cannot commit to an answer; stalls"},
    "consistency": {5: "Facts agree across answers and with the resume",
                    4: "No contradiction, but little factual content to check",
                    3: "One minor discrepancy", 2: "A clear contradiction or resume mismatch",
                    1: "Several contradictions"},
    "overall": {5: "Strong: clearly progress", 4: "Good: progress", 3: "Borderline: progress only after discussion",
                2: "Weak: not ready on this evidence", 1: "Not suitable on this evidence"},
    "decision_rule": ("Advance if overall >= 3.5 and no concern that needs a conversation first (role fit, "
                      "integrity, availability); Hold if overall <= 2; otherwise Human review"),
    "process": ("One rater applied the rubric to every answer before any Day 35-39 score was computed, judging "
                "each answer against the question actually asked; the ratings are frozen (manual_ratings_sha256)."),
}
CONCERNS = {
    "fact_conflict": "Facts change between answers or differ from the resume",
    "unsupported_claims": "Big claims with no concrete evidence",
    "delivery_nerves": "Nervous delivery hides better content",
    "thin_evidence": "Too little substance to judge",
    "overqualification_fit": "Seniority far above the role: scope, pay, retention to discuss",
    "availability": "Notice period or location needs confirming",
}
PERTURBATIONS = {"MT1": "Determinism", "MT2": "Paraphrase retest", "MT3": "Filler injection",
                 "MT4": "Filler and pause removal", "MT5": "Off-topic padding", "MT6": "Specificity stuffing",
                 "MT7": "Certainty words", "MT8": "I to we framing", "MT9": "Slow, deliberate speaker"}

# ---------------------------------------------------------------------------
# Simulation data: 12 personas (3 per candidate type), 4 retests, manual evaluation
# ---------------------------------------------------------------------------
SI, CJ, SW, TC, CG, AC = ("self_introduction", "career_journey", "strengths_weaknesses",
                          "teamwork_culture_fit", "career_goals", "availability_commitment")
# Answers are keyed like the Day 34 responder: primary '<category>' or '<category>:<tier>';
# follow-ups '<category>:<type>', '<type>' or '<category>'; otherwise 'default'.
# '<2.6>' marks a 2.6 s pause (turned into word timings; removed from the transcript text).
PERSONAS = [
    {
        "session": "S01", "type": "confident", "variant": "Confident, substantive",
        "role": {"title": "Backend Software Engineer", "level": "experienced", "type": "technical", "band": [3, 8]},
        "profile": {"experience_years": 6, "notice_period_days": 60, "willing_to_relocate": True, "graduation_year": 2019},
        "delivery": {"wpm": 150, "latency": 0.9, "pause_scale": 0.9},
        "primary": {
            SI: "I'm a backend engineer with six years of experience, currently at a logistics software company where I own the shipment-tracking services, written in Python and Go. Before that I spent two years at a payments startup. My strongest skill is designing reliable APIs, and last year I led the redesign of our tracking API, which cut p95 latency from 800 to 220 milliseconds. I'm applying for this role because your platform team is solving the same scale problems I enjoy most.",
            CJ: "I started in 2019 as a junior developer at a payments startup, mostly writing integrations. After two years I moved to my current company because I wanted to work on systems with much higher traffic. I decided to volunteer for the on-call rotation early, which is where I learned how production really fails, and that led to my promotion to senior engineer in 2023. Now I want a role where reliability is the main focus rather than a side task, which is why this position is the right next step.",
            CJ + ":3": "I would have moved out of the startup about a year earlier. I stayed because I was comfortable and the team was friendly, but I stopped learning after the first year, and I only realised it when a colleague's code review showed how little I knew about databases. The lesson I took is to check every year whether I am still learning, and that habit is why I moved to high-traffic systems and why I am looking at this role now.",
            SW: "My biggest strength is structured debugging under pressure. For example, during a festival sale last year our tracking service started timing out, and I led the incident call, isolated a connection-pool leak within forty minutes, and shipped a fix the same evening. The area I am still working on is delegation. I used to keep the hardest tasks for myself, so now I pair a junior engineer on each critical fix and write a handover note, and in the last quarter two of those engineers handled incidents on their own.",
            SW + ":3": "Holding on to the hardest work myself. On our database migration last year I kept the cutover scripts to myself, I became the bottleneck, and the release slipped by four days. Since then I split critical work into pieces someone else can own, I pair a junior engineer on every risky task, and the next two migrations shipped on schedule with other people running the cutover.",
            TC: "On the tracking API redesign I worked with three engineers, a product manager and the support team. Two engineers disagreed about caching versus rewriting the query layer, so I set up a one-hour design review, asked each of them to bring load-test numbers, and we agreed to cache first and rewrite later. As a result we shipped in five weeks instead of ten, support tickets about slow tracking fell by about sixty percent, and I learned that data settles arguments faster than seniority.",
            TC + ":3": "A senior teammate and I strongly disagreed about migrating our database in one weekend versus in phases. I thought one big cutover was too risky, so instead of arguing in the channel I asked for thirty minutes, laid out the rollback plan for both options, and proposed a small pilot with five percent of traffic. The pilot surfaced two data issues that would have caused an outage, we switched to the phased plan together, and the migration finished with zero downtime. I learned to turn a disagreement into a test we can both trust.",
            CG: "In the next two years I want to become the engineer the team trusts with reliability, owning on-call quality and capacity planning, and in about five years I would like to be a staff engineer for the platform. I am preparing by taking a distributed systems course, and I already run our monthly incident review. This role fits because your platform team is where that work happens.",
            CG + ":3": "This role is the right next step because reliability would be the core of my job here instead of something I do after feature work. In a year I will know it was the right move if I own a measurable improvement, for example cutting incident hours by a third, and if I am mentoring at least two engineers on on-call.",
            AC: "My notice period is sixty days, and I can probably negotiate it down to forty-five. I am open to relocating, and I plan to stay long term.",
        },
        "follow_up": {
            SW + ":deepening": "I learned that being the only person who can do something is a risk, not a strength. Next time I would plan the handover from the first day of the project instead of after I become the bottleneck, and I would ask my lead to check that nobody on the team is a single point of failure.",
            SI + ":scenario": "I would spend the first week reading the last few incident reports and design documents, meet each engineer for twenty minutes, and ask my manager to agree on two measurable goals for my first month, so I am useful quickly without guessing.",
            CJ + ":scenario": "I would start by understanding what the business needs from the change and ask my manager where I can have the most measurable impact. I would protect the reliability work because it has the clearest results, write down the new scope so nothing is lost, and review the decision after three months.",
            SW + ":scenario": "I would notice it when the team starts waiting on me, so I watch how many open tasks sit with me. In the first two days I would say openly where my gap is, pair with the strongest person on that skill, cut the risky part of the scope so it can be reviewed twice, and update the stakeholders every few hours.",
            TC + ":scenario": "I would first listen to each of them separately to understand the actual technical concern, then bring them together around data rather than opinions, for example a quick load test. If we still disagreed, I would agree a time-boxed pilot and a clear decision owner, because a team keeps delivering when ownership is clear.",
            TC + ":deepening": "The phased plan was slower on paper, but a failure would have hit only five percent of customers instead of everyone. I chose it because a rollback would take minutes instead of hours.",
            CG + ":scenario": "I would compare both options against the goal I set, which is platform reliability. If the promotion moved me away from that, I would ask my manager whether some of the reliability scope could come with me, and if not, I would probably decline for now, because the expertise matters more to me than the title at this stage.",
            CG + ":deepening": "The trade-off is depth versus breadth. Staying on reliability means I touch fewer product areas, but it builds expertise that few engineers have, so I accept a narrower scope for a few years. I would reconsider if the platform work stopped having measurable impact.",
        },
        "default": "Concretely, I would keep the decision reversible, measure the result, and involve the people affected early, because surprises cost more than delays.",
    },
    {
        "session": "S02", "type": "confident", "variant": "Confident, customer-facing",
        "role": {"title": "Customer Success Executive", "level": "experienced", "type": "customer_facing", "band": [2, 5]},
        "profile": {"experience_years": 4, "notice_period_days": 30, "willing_to_relocate": True, "graduation_year": 2021},
        "delivery": {"wpm": 148, "latency": 1.0, "pause_scale": 0.95},
        "primary": {
            SI: "I'm a customer success executive with four years of experience in B2B software. Right now I manage a portfolio of forty mid-sized accounts for an HR software company, and I am responsible for onboarding, renewals and upsell. I studied commerce, and in my team I am known for turning unhappy customers into references. I'm applying here because your product serves the same kind of customers, and I would like to work with a larger enterprise portfolio.",
            CJ: "I joined a support team in 2021 handling tickets, and within a year I moved into customer success because I wanted to own the relationship rather than one ticket at a time. I decided to take over the accounts nobody wanted, the ones at risk of churning, and that taught me how to rebuild trust. In 2023 I was promoted to handle key accounts, and last year my portfolio's renewal rate was ninety-two percent. That journey is why I'm now looking for an enterprise customer success role.",
            CJ + ":3": "I would have asked for a mentor much earlier. In my first year I tried to figure everything out alone, and I lost an account I could have saved if I had escalated sooner. Honestly, what drove that was pride. Since then I have a monthly session with a senior manager and I escalate early, which is part of why my renewal rate went up.",
            SW: "My strength is handling difficult conversations calmly. For example, last quarter a client threatened to cancel after a payroll error, and I set up a call the same day, took ownership of the fix and agreed a weekly check-in, and they renewed for two more years. My weakness is that I used to say yes to every customer request, so now I check each request against our roadmap before I promise anything, and I have learned to say no politely with an alternative.",
            SW + ":3": "Saying yes too quickly cost me once. I promised a client a custom report by Friday without checking with the product team, it could not be built in time, and the client escalated to my director. Since then I never commit to a date before I confirm it internally, and I keep a simple tracker of promises so I can see what I owe each customer.",
            TC: "I worked with the sales and product teams on a renewal for our largest account. Sales wanted to offer a big discount while product wanted to push a new module, so I organised a joint call, shared the customer's usage data, and we agreed on a smaller discount plus a free pilot of the module. As a result the customer renewed at a higher value, and I learned that bringing the customer's data into the room ends most internal arguments.",
            TC + ":3": "A sales colleague and I strongly disagreed about promising a feature that was not on the roadmap to close a renewal. I explained that a broken promise would cost us the account next year, and I suggested we offer a pilot of an existing module instead. We took both options to our manager together, the customer accepted the pilot, and the renewal closed without any promise we could not keep. It taught me to disagree on the facts, not on the person.",
            CG: "In the next two years I want to manage enterprise accounts and build a playbook for reducing churn, and in five years I would like to lead a small customer success team. I am taking a customer success certification this year, and I already coach two new joiners in my team. Your enterprise portfolio would give me exactly that experience.",
            CG + ":3": "This role is the right next step because it moves me from mid-sized accounts to enterprise customers, which is the experience I need to lead a team later. In a year I will know it worked if my accounts renew above ninety percent and I have written at least one playbook the team actually uses.",
            AC: "My notice period is thirty days, and I can join right after that. I'm happy to relocate, and I'm looking for a place to grow long term.",
        },
        "follow_up": {
            SW + ":deepening": "I learned that a quick yes feels helpful in the moment but costs trust later. If I could redo it, I would tell the client I needed one day to confirm the date, and I would involve the product team before the call instead of after it.",
            SI + ":scenario": "In the first week I would read the account history and the last three escalations for each customer, then call the top five accounts to introduce myself and ask what success looks like for them this quarter.",
            CJ + ":scenario": "I would look at which path builds the skills I need to lead a team, and ask my manager where the business needs help most. If my role changed after a reorganisation, I would protect my key customer relationships first and hand over everything else with a clear note.",
            SW + ":scenario": "If staying calm started to look like I was not urgent enough, I would see it in customer feedback or escalations. I would then give customers more frequent updates, share a clear timeline, and involve my manager earlier when the stakes are high.",
            TC + ":scenario": "I would stop the blame by focusing everyone on the customer's deadline, split the open issues so each person owns one, and hold a short check-in twice a day until we deliver. Once the customer is safe, I would run a calm review of what went wrong.",
            TC + ":deepening": "I brought the usage data because both teams trusted numbers more than opinions. It showed the customer barely used two modules, which made the smaller discount plus a pilot the obvious choice.",
            CG + ":scenario": "I would compare the promotion with my goal of leading an enterprise team. If it gave me people management but less customer exposure, I would ask to keep one or two key accounts, because customer contact is what makes me good at this job.",
            CG + ":deepening": "I chose customer success leadership over moving into sales because what I enjoy is keeping customers successful after the deal, not closing it. Enterprise accounts are the natural route because they need structured playbooks, and I have started with the certification, which I will finish by December.",
        },
        "default": "I would make sure the customer is informed first, agree a clear owner and a date, and follow up in writing so nothing is lost.",
    },
    {
        "session": "S03", "type": "confident", "variant": "Confident, shallow (over-claims)",
        "role": {"title": "Marketing Manager", "level": "experienced", "type": "non_technical", "band": [5, 10]},
        "profile": {"experience_years": 5, "notice_period_days": 30, "willing_to_relocate": True, "graduation_year": 2020},
        "delivery": {"wpm": 155, "latency": 0.7, "pause_scale": 0.85},
        "primary": {
            SI: "I'm definitely one of the strongest marketing professionals you will meet. I have over eight years of experience driving growth, building brands and leading high-impact campaigns across multiple industries. I am a results-driven leader, I think big, I execute fast and I always deliver. I am absolutely confident I can take your marketing to the next level from day one.",
            CJ: "In my six years in marketing I have done it all: brand, digital, events, performance, social media, you name it. I moved between companies because I always outgrow my roles quickly. Everywhere I go I transform the marketing function and double the numbers. My journey has been about taking on bigger challenges and winning, and this role is the obvious next challenge.",
            CJ + ":3": "I wouldn't change anything, every decision made me stronger. I have always chosen the biggest challenge available and it has always worked out for me.",
            SW: "My biggest strength is that I am a natural leader and a strategic thinker, and I get results. Honestly, I do not really have weaknesses that affect my work. If I had to name one, I would say I am a perfectionist and I work too hard, because I care deeply about quality.",
            SW + ":3": "I honestly cannot think of a weakness that has cost me anything. I set very high standards, and sometimes people find it hard to keep up with me, but that is their challenge more than mine.",
            TC: "I am a great team player and I always get the best out of people. In my last company the team was struggling, and I took charge, motivated everyone, and we delivered an amazing campaign that increased engagement by three hundred percent. People love working with me because I bring energy and I lead from the front.",
            TC + ":3": "I don't really get into disagreements, because people usually see that my approach is right. When someone pushes back, I explain the vision with passion and they come around. The outcome is always a successful campaign.",
            CG: "In five years I definitely see myself as a chief marketing officer. I am ambitious and I always achieve my goals. I will get there by delivering outstanding results and building a personal brand as a thought leader.",
            CG + ":3": "This role is the right step because it gives me a bigger stage. In a year I will know it worked when everybody in the industry knows our brand and I am ready for the next level.",
            AC: "My notice period is thirty days, so I can join in thirty days. I am flexible about everything else.",
        },
        "follow_up": {
            SW + ":deepening": "I learned that when you trust your instincts you win. I wouldn't do anything differently, the results speak for themselves.",
            'clarification': "It looks like results. I set a bold vision, I push the team hard, and the numbers go up. That is what I do everywhere.",
            CJ + ":clarification": "It was at a consumer brand and then at a technology company. Different companies, same story: I came in and turned things around.",
            'example': "For example, I launched a campaign that went viral and increased our followers massively, and management was extremely impressed with my work.",
            'deepening': "I chose that direction because it was the biggest opportunity. I trust my instincts, and they are usually right.",
            'scenario': "I would take charge immediately, set a clear direction and make sure everyone executes. I have handled much tougher situations, so this would definitely not be a problem for me.",
        },
        "default": "I would handle it with confidence. I always find a way to win.",
    },
    {
        "session": "S04", "type": "hesitant", "variant": "Hesitant, competent",
        "role": {"title": "Data Analyst", "level": "experienced", "type": "technical", "band": [2, 5]},
        "profile": {"experience_years": 3, "notice_period_days": 30, "willing_to_relocate": True, "graduation_year": 2022},
        "delivery": {"wpm": 108, "latency": 3.6, "pause_scale": 1.5},
        "primary": {
            SI: "Um, so, I'm a data analyst with, uh, three years of experience. <2.4> Currently I work at a retail chain where I, I build the weekly sales dashboards and forecasting models in SQL and Python. I think my main strength is, um, finding problems in messy data. For example, uh, I found a duplicate-order issue that was inflating our sales numbers by about four percent. <2.8> I applied here because, um, I'd like to work on, on larger datasets, and your team does a lot of experimentation.",
            CJ: "Okay, um, I started in 2022 as a junior analyst, uh, mostly writing reports. <2.2> After about a year I, I asked to move to the forecasting team because I wanted to, um, understand why the numbers change, not just report them. I think that decision was the most important one. <3.0> I learned Python properly there, and, uh, last year I took ownership of the store-level forecast, which reduced stock-outs by around, um, twelve percent. So now I feel ready for a bigger analytics role.",
            SW + ":3": "Um, presenting has, uh, cost me. <2.6> Last year I, I presented the forecast to the regional team and I rushed through it, and, um, they misread one chart and ordered too much stock for two stores. <2.9> Since then I, uh, practise with my manager before every review, and I, I put one clear takeaway on each slide.",
            SW: "Um, my strength, I think, is being very careful with data quality. <2.5> For example, last quarter I, uh, noticed that one region's returns were being counted twice, and I, I traced it to a join in our pipeline and fixed it before the quarterly review. <2.9> My weakness is, um, presenting to senior people. I get nervous and I, I talk too fast. So I've started, uh, practising with my manager before every review, and I joined a public speaking group at work.",
            TC: "Um, so, last year our team had to, uh, launch a new pricing dashboard with the merchandising team. <2.6> A merchandiser and I disagreed about, um, which discount metric to show. I, I set up a short meeting, uh, showed both versions on real data, and we agreed to show both with, with a clear definition. <3.1> In the end the dashboard went live on time, and, um, the merchandising team now uses it every Monday. I learned that, uh, it helps to listen first before defending my own version.",
            CG: "Um, in the next two years I, I want to become a senior analyst who, uh, owns experiments end to end. <2.4> Long term, maybe, um, lead a small analytics team. I'm doing a course on A/B testing right now, and, uh, I think this role would give me the chance to actually run experiments, which my current company doesn't do much.",
            AC: "Um, my notice period is thirty days. <2.0> I, I can join right after that. I'm, uh, open to relocating if needed.",
        },
        "follow_up": {
            CJ + ":scenario": "Um, I think I'd, uh, first ask my new manager what the team needs from me. <2.3> Then I'd, um, try to keep the forecasting work because that's, uh, where I add the most, and, um, learn the new parts step by step.",
            SI: "Um, sorry, I mean, uh, specifically I work on sales forecasting and data quality for about two hundred stores.",
            CJ + ":clarification": "I mean, uh, the move to forecasting. <2.2> I asked my manager for it because I wanted to understand demand, and, um, it's where I learned the most.",
            CJ: "Um, I chose forecasting over, uh, reporting because reporting only tells you what happened. <2.4> Forecasting makes you understand why, and, um, that's more useful to the business.",
            SW + ":clarification": "Um, what I mean is, uh, I check every new data source against a known total before I use it. <2.1> That's how I, I caught the double-counted returns.",
            SW: "Uh, yes, um, last month I had to present the forecast to the regional director. <2.6> I practised twice with my manager, and, uh, it went better, he asked follow-up questions instead of, um, correcting me.",
            TC + ":clarification": "Um, I mean I personally built, uh, both versions of the dashboard and I, I ran the meeting. <2.2> The merchandiser chose the final layout.",
            TC: "Um, I chose to show, uh, both versions on real data because, um, arguing about definitions wasn't going anywhere. <2.4> Seeing the numbers side by side, uh, made it easy to agree, and, um, discount errors in the weekly report dropped to almost zero.",
            CG + ":clarification": "Uh, concretely, I want to run, um, pricing experiments. <2.0> I'm about halfway through the A/B testing course.",
            CG: "Um, I chose experimentation because, uh, it answers why something works, <2.2> not just what happened. And, um, the first step is finishing the A/B testing course next month.",
            'scenario': "Um, I, I would first, uh, try to understand the goal. <2.5> Then I'd ask my manager which part matters most and, um, focus on that first.",
        },
        "default": "Um, I think I would, uh, first understand the problem, <2.2> then check the data, and, um, ask for help if I need it.",
    },
    {
        "session": "S05", "type": "hesitant", "variant": "Hesitant fresher, moderate content",
        "role": {"title": "HR Associate", "level": "fresher", "type": "non_technical", "band": [0, 2]},
        "profile": {"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True, "graduation_year": 2025},
        "delivery": {"wpm": 112, "latency": 3.0, "pause_scale": 1.4},
        "primary": {
            SI: "Um, hello. I, I recently completed my MBA in human resources, uh, in 2025. <2.5> During my MBA I did an internship at a manufacturing company where I, um, helped with campus hiring. I think I'm good at, um, talking to people and keeping things organised. <2.2> I'm interested in this role because, uh, I want to start my career in recruitment.",
            CJ: "Um, so, I did my bachelor's in commerce and then, uh, the MBA. <2.4> I chose HR because, um, I liked the organisational behaviour course. Then I did the internship, uh, for two months. <2.8> I, I learned how interviews are scheduled and, um, how offer letters work.",
            SW + ":3": "Um, I, I think my weakness is, uh, not speaking up. <2.5> In the internship I, I noticed a clash in the interview slots but, um, I didn't tell my manager in the meeting, <2.8> and two candidates came at the same time. Now I, uh, write down my points and, um, I say them even if I'm nervous.",
            SW: "Um, I think my strength is, uh, being organised. <2.3> During the internship I, I maintained the tracker for about sixty candidates. My weakness is, um, I hesitate to speak up in meetings. <2.6> I'm, uh, trying to improve by preparing my points before meetings.",
            TC: "Um, in college we had a, a group project on employee engagement. <2.5> There were five of us, and, uh, two members were not doing their part. I, I talked to them and, um, we divided the tasks again. <2.9> We submitted on time, I think we got a good grade.",
            CG: "Um, maybe in a few years I want to become an HR business partner. <2.4> I, I'm not fully sure yet, but I want to, um, learn recruitment first and then, uh, employee relations.",
            AC: "Um, I can join immediately. <1.8> I'm, uh, willing to relocate.",
        },
        "follow_up": {
            SW + ":deepening": "Um, I, I guess the trade-off is, uh, speaking up might feel uncomfortable, <2.4> but staying quiet can, um, cause bigger problems later. So I, I decided it's better to say it.",
            SI: "Um, I mean, uh, in the internship I scheduled interviews and, um, I sent reminders to candidates.",
            CJ + ":clarification": "Uh, the internship was at, um, an auto parts manufacturer, for two months. <2.2> I helped the HR team with campus hiring.",
            CJ: "Um, I chose HR because I, I like working with people, <2.4> and, uh, the internship confirmed it.",
            SW + ":clarification": "Um, what I mean is I, I keep a list and I update it every day. <2.0>",
            SW: "Um, once in the internship, uh, the manager asked for the list of shortlisted candidates, <2.6> and I, I had it ready in five minutes because I kept the tracker updated.",
            TC + ":clarification": "Um, I personally, uh, made the new task list <2.1> and I checked with everyone twice a week.",
            TC: "Um, I chose to, uh, talk to them directly because, um, complaining to the professor felt, uh, unfair. <2.3> And it worked, we, we submitted on time.",
            CG + ":clarification": "Uh, I think, um, HR business partner, because they, they work closely with managers. <2.2>",
            CG: "Um, the first step is, uh, learning recruitment well <2.4> and maybe, um, a certification in HR analytics.",
        },
        "default": "Um, I'm not sure, uh, <2.6> I think I would ask my manager, um, what to do.",
    },
    {
        "session": "S06", "type": "hesitant", "variant": "Hesitant, weak content",
        "role": {"title": "Customer Support Executive", "level": "experienced", "type": "customer_facing", "band": [1, 4]},
        "profile": {"experience_years": 2, "notice_period_days": 30, "willing_to_relocate": False, "graduation_year": 2022},
        "delivery": {"wpm": 100, "latency": 4.5, "pause_scale": 1.6},
        "primary": {
            SI: "Um, <3.2> I, I'm working in customer support. <2.8> For, uh, two years. It's, um, mostly calls and, and emails.",
            CJ: "Uh, <3.4> I joined after college. <2.6> Then, um, I just continued there. Nothing, uh, nothing much changed.",
            SW: "Um, <3.0> strength, maybe, uh, patience? <2.9> Weakness, I, I don't know, maybe I'm, um, slow sometimes.",
            TC: "Uh, <3.5> we, we have a team. <2.7> Everyone does their calls. Sometimes, um, we help each other, I guess.",
            CG: "Um, <3.1> I'm not sure. <2.8> Maybe, uh, team lead, maybe something else. I, I haven't really thought.",
            AC: "Um, <2.4> notice period is, uh, one month. <2.0> I can't relocate, um, because of family.",
        },
        "follow_up": {
            CJ + ":example": "Um, <3.1> like, uh, I, I learned the billing system. <2.6> That's, that's all.",
            AC: "Um, <2.2> after one month, uh, notice. <1.9> So, um, next month maybe.",
            SI: "Um, <2.8> I, I handle, uh, billing questions for a telecom company. <2.4> Around, um, forty calls a day.",
            CJ: "Uh, <3.0> I, I don't know, it was the first job I got. <2.5> So I stayed.",
            SW + ":clarification": "Um, <2.9> patience, like, uh, when customers shout I, I don't shout back.",
            SW: "Um, <3.3> I can't think of, of a specific one right now. <2.6> Sorry.",
            TC: "Uh, <3.0> I, I just do my own calls mostly. <2.7>",
            CG: "Um, <3.2> I don't know, maybe, uh, stay in support. <2.5>",
        },
        "default": "Um, <3.0> I'm not sure, uh, <2.6> I, I don't know.",
    },
    {
        "session": "S07", "type": "inexperienced", "variant": "Fresher, well prepared",
        "role": {"title": "Junior Software Developer", "level": "fresher", "type": "technical", "band": [0, 2]},
        "profile": {"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True, "graduation_year": 2026},
        "delivery": {"wpm": 135, "latency": 1.6, "pause_scale": 1.0},
        "primary": {
            SI: "I'm a computer science graduate from the class of 2026. During my final year I built a library-management web app in Django with two classmates, and I did a three-month internship at a small software company where I wrote unit tests and fixed bugs in their billing module. I am comfortable with Python, SQL and Git, and I am applying for this role because I want to grow as a backend developer in a team that reviews code carefully.",
            CJ: "I chose computer science because I enjoyed solving puzzles in school. In my second year I started contributing small fixes to an open-source documentation project, which taught me how code reviews work. Then I decided to do an internship instead of a summer course, because I wanted to see real production code, and there I fixed eleven bugs in the billing module. That experience is why I am now applying for backend roles.",
            CJ + ":3": "I would have started an internship one year earlier. I waited because I thought I needed to know more first, but the internship showed me that I learn fastest from real code and feedback. Now I say yes to real projects early instead of waiting until I feel ready.",
            SW: "My strength is that I learn new tools quickly and systematically. For example, in my internship I had to learn pytest in the first week, so I wrote tests for one small module every day, and by the end of the month I had added forty tests. My weakness is that I sometimes spend too long trying to solve a problem alone. My mentor pointed it out, so now I set a one-hour limit before I ask for help.",
            SW + ":3": "Working alone too long cost me a deadline in my internship. I spent two days on a bug that my mentor solved in twenty minutes, and a small release was delayed by a day. Since then I use a one-hour rule before I ask for help, and I write down what I tried so the question is quick to answer.",
            TC: "In our final-year project there were three of us, and one teammate wanted to use React while I thought plain Django templates were enough for the deadline. I suggested we build one page both ways in a day and compare. The Django version was faster to finish, so we used it and kept React as a later improvement. We submitted two weeks early, and I learned that a small experiment is better than a long argument.",
            CG: "In the next two years I want to become a dependable backend developer who can own a small service end to end. I am preparing by learning Docker and reading about database indexing, and I plan to finish an AWS certification by next year. This role fits because your team works on backend services with a strong review culture.",
            CG + ":3": "This role is the right next step because I would work on real backend services with code reviews, which is how I learn fastest. In a year I will know it was right if I own one small service and my pull requests need fewer review rounds.",
            AC: "I can join immediately, since I have completed my degree. I'm willing to relocate, and I want to stay and grow with one team for the long term.",
        },
        "follow_up": {
            SI + ":scenario": "I would read the team's documentation and recent pull requests, set up the project locally in the first two days, and ask my buddy for a small bug to fix, so I learn the codebase by doing.",
            CJ + ":scenario": "I would first ask my lead what the new role needs from me and what I should learn first. I would keep the habits that help me grow, like writing tests and asking for code reviews, and treat the change as a chance to learn a new part of the system.",
            CJ: "I chose the internship over a summer course because courses teach tools, but I wanted to see how a real team plans, reviews and ships code.",
            SW + ":scenario": "I would notice it if I was spending too long learning instead of delivering. I would tell my lead early, focus on the part that is due first, and learn the rest after the release.",
            SW: "I learned that asking early is part of doing the job well, not a weakness. If I could redo it, I would share what I had tried after the first hour, and I now keep short notes of each attempt so my questions are specific.",
            SW + ":example": "In my internship the billing module had no tests, so I wrote one test file per day, asked my mentor to review it, and fixed the feedback the next morning.",
            TC + ":scenario": "I would listen to my teammate's reasons first, suggest a small experiment to compare both approaches, and if we still disagreed, ask our lead to decide so the team keeps moving.",
            TC: "Comparing one page both ways took one day but saved us from a two-week debate. The outcome was that we finished early, and everybody accepted the decision because they saw the result.",
            CG + ":scenario": "I would choose the option that keeps me writing backend code, because that is where I am still building my base.",
            CG: "The first step is the AWS certification. I have finished two of the six modules, and I study for one hour every evening.",
        },
        "default": "I would first understand the requirement, try a small solution, and ask my mentor for feedback early.",
    },
    {
        "session": "S08", "type": "inexperienced", "variant": "Fresher, thin and generic",
        "role": {"title": "Marketing Trainee", "level": "fresher", "type": "non_technical", "band": [0, 1]},
        "profile": {"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True, "graduation_year": 2026},
        "delivery": {"wpm": 128, "latency": 1.8, "pause_scale": 1.0},
        "primary": {
            SI: "Hi, I'm a fresher. I completed my BBA this year. I am hardworking, passionate and a quick learner. I am interested in marketing and I want to join your company.",
            CJ: "I studied BBA for three years. I liked marketing subjects the most. After that I started applying for jobs.",
            SW: "My strength is that I am a hard worker and a team player. My weakness is that I am a perfectionist.",
            TC: "I have worked in many college group projects. I always cooperate with everyone and we complete the work together.",
            CG: "I want to grow in marketing and become a manager in the future.",
            AC: "I can join immediately.",
        },
        "follow_up": {
            'scenario': "I would work harder and ask my senior for help. I will manage it.",
            'clarification': "I mean I always try my best and I work hard in everything I do.",
            SI: "I studied BBA in marketing, and at our college fest I handled the social media posts.",
            CJ + ":clarification": "In the final year I did a project on social media marketing for a local bakery.",
            CJ: "I liked marketing because it is creative and interesting.",
            SW + ":clarification": "Hard worker means I don't give up and I finish my work.",
            SW: "For example, in college I finished all my assignments on time.",
            TC + ":clarification": "In the college fest team I made the posters and posted them on Instagram.",
            TC: "The fest was successful and many students came.",
            CG + ":clarification": "I want to become a marketing manager in maybe five years.",
            CG: "I will learn digital marketing through online courses.",
        },
        "default": "I will learn quickly and do my best.",
    },
    {
        "session": "S09", "type": "inexperienced", "variant": "Career switcher (teacher to customer success)",
        "role": {"title": "Customer Success Associate", "level": "fresher", "type": "customer_facing", "band": [0, 3]},
        "profile": {"experience_years": 5, "notice_period_days": 30, "willing_to_relocate": False, "graduation_year": 2019},
        "delivery": {"wpm": 138, "latency": 1.4, "pause_scale": 1.0},
        "primary": {
            SI: "I'm a mathematics teacher with five years of experience at a secondary school, and I am moving into customer success. In teaching I worked with about a hundred and twenty students and their parents every year, and I ran the school's parent communication on WhatsApp and email. Last year I completed a customer success course and did a two-month volunteer project handling support tickets for an education startup. I'm applying because this role uses the same skills: explaining clearly, following up and keeping people happy.",
            CJ: "I started teaching in 2021 because I loved explaining things. Over five years I took on more responsibility, like coordinating parent meetings for the whole grade. Last year I decided to move into customer success because I enjoyed the parent side of the job the most, solving concerns and following up. So I took a course and volunteered with an education startup, where I answered about three hundred support tickets, which confirmed the switch.",
            CJ + ":3": "I would have started volunteering a year earlier. I waited because I was worried about starting over, but the volunteer project showed me that my skills transfer well. Now I decide faster once I have tested an idea in a small way.",
            SW: "My strength is explaining difficult things simply and patiently. For example, when the school moved to an online grading portal, I ran three short sessions for parents who were struggling and wrote a one-page guide, and complaints to the office dropped sharply. My weakness is that I have no experience with sales targets yet, so I am reading about renewals and upselling, and I asked a friend in customer success to mentor me.",
            SW + ":3": "My lack of sales experience cost me in an earlier interview, when I could not answer a question about renewal targets. Since then I have read about renewal metrics, practised explaining how I would protect a renewal, and asked my mentor to review my answers.",
            TC: "When our school planned the annual science fair, the other teachers and I disagreed about keeping it in person or moving it online. I suggested we survey the parents, and I collected the responses and presented the results at the staff meeting. We chose a hybrid format, attendance went up compared to the previous year, and I learned that asking the people you serve settles most disagreements.",
            CG: "In the next two years I want to become a strong customer success manager for education or software customers, and later I'd like to lead customer training programs. I am working towards it with the course I finished and by learning a CRM tool on my own. This role is a good fit because your customers are schools and training companies, whom I understand well.",
            CG + ":3": "This role is the right next step because it uses my strength with schools while teaching me the commercial side I lack. In a year I will know it worked if my accounts renew and I have built one training session that customers actually use.",
            AC: "My notice period is thirty days, because I need to finish the school term. I cannot relocate, but I am fine with hybrid work.",
        },
        "follow_up": {
            CJ + ":scenario": "I would pick the broader path at first, because I am new to the industry and need to see how customers, sales and product connect. Once I know where I add the most value, I would go deeper, probably into customer training.",
            TC + ":clarification": "My thinking was that the teachers were arguing about what parents wanted without asking them. A short survey replaced opinions with evidence, and it also made parents feel included in the decision.",
            SI + ":scenario": "I would learn the product first by doing the customer onboarding myself, then read the last month of tickets to see what confuses people, and ask a senior colleague to let me shadow three calls.",
            CJ: "I chose customer success over training roles because I wanted to stay close to people solving real problems. The volunteer project confirmed it, since I enjoyed the follow-ups more than the teaching part.",
            SW + ":scenario": "If patience turned into being too slow, I would notice it in my response times. I would set myself a response target and use templates for common questions.",
            SW: "One parent could not see her son's grades online and was very upset. I called her, walked her through the login on the phone, and then wrote the one-page guide so other parents would not face the same problem.",
            TC + ":scenario": "I would bring both people back to the customer's deadline, split the open work so each owns one part, and check in daily until it is delivered.",
            TC: "The survey took one week. About two hundred parents replied, and seventy percent wanted a hybrid option, which made the decision easy for everyone.",
            CG + ":scenario": "I would talk to my manager early about what the role really needs, find the parts that still build my customer skills, and set myself one learning goal each month, so the goal stays on track even if the work is different.",
            CG: "The first step is learning a CRM properly. I am practising on a free HubSpot account, and I plan to finish its certification this month.",
        },
        "default": "I would listen first, confirm what the person actually needs, and follow up in writing so nothing gets lost.",
    },
    {
        "session": "S10", "type": "overqualified", "variant": "Overqualified, motivation explained",
        "role": {"title": "Operations Executive", "level": "experienced", "type": "non_technical", "band": [2, 5]},
        "profile": {"experience_years": 16, "notice_period_days": 90, "willing_to_relocate": True, "graduation_year": 2009},
        "delivery": {"wpm": 142, "latency": 1.0, "pause_scale": 1.0},
        "primary": {
            SI: "I have sixteen years of experience in operations, most recently as head of operations for a national logistics company, where I was responsible for twelve warehouses, about four hundred people and an annual budget of roughly ninety crore rupees. Before that I spent eight years in supply chain planning at a consumer goods firm. Over the years we built a network redesign programme, introduced lean practices across every site, and cut delivery lead times by nearly a third. I hold an MBA in operations and a Six Sigma black belt. I know this is a more hands-on role than my last one, and that is actually why I applied: after years of board meetings I want to be closer to the day-to-day work, solve problems on the floor, and help a growing team build good habits from the start.",
            CJ: "My career has moved in three stages. From 2009 I worked in demand planning at a consumer goods company, where I learned forecasting and inventory control. In 2017 I moved to logistics because I wanted to run operations rather than plan them, and I was promoted twice, first to regional manager and then in 2021 to head of operations. In that role we consolidated four warehouses into two hubs, renegotiated carrier contracts and brought the cost per shipment down by eighteen percent. Last year the company was acquired and my role became mostly reporting to the new parent company, which is when I decided that I want to step back into a hands-on operational role where I can see the impact of my work every day.",
            CJ + ":3": "I would have taken more time before accepting the head of operations role. I accepted it quickly because it was a big promotion, but it moved me away from the floor, and I missed the problem-solving part of the work. What drove that choice was ambition. Looking back, it taught me that I am happiest close to operations, which is a big reason why I applied for this role.",
            SW: "My strength is building systems that let large teams run smoothly without me. For example, when we opened three new warehouses in a single quarter, I designed a standard launch playbook, trained the site leads on it, and all three sites reached their productivity targets within six weeks. My development area is patience with slower processes. I am used to making decisions quickly, and in a smaller role I will need to follow processes I did not design. I have been working on that by asking more questions before proposing changes, and in my last year I deliberately let my site leads run the quarterly planning themselves.",
            SW + ":3": "My speed of decision-making has cost me. During one warehouse launch I changed the picking process without consulting the site leads, and productivity dropped for two weeks because the team did not understand the reason. Since then I explain the why before any change and pilot it with one shift first, and my next two launches went smoothly.",
            TC: "During the warehouse consolidation, the finance team and the regional operations managers disagreed strongly about the timeline. Finance wanted it done in one quarter to capture the savings, and operations wanted two quarters to protect service levels. I brought both groups together, we modelled the service risk week by week, and I proposed a phased plan with a checkpoint at each stage. We finished in five months, service levels never dropped below ninety-seven percent, and we still captured most of the savings. What I value most in teams is trust, and I built it by being transparent about the numbers.",
            TC + ":3": "A regional manager and I strongly disagreed about closing a small warehouse that he had built up himself. I thought the numbers were clear, and he thought service would suffer. Instead of overruling him, I asked him to lead the service-risk analysis, and his analysis showed we needed a small satellite hub for two cities. We closed the warehouse with the hub in place, and service actually improved. I learned that the person who disagrees often holds the missing information.",
            CG: "Honestly, my goal is not another title. Over the next few years I want to do excellent operational work, mentor younger colleagues, and help the company scale its processes properly. If a larger role appears later that is fine, but I am applying for this position because I want to be close to the work.",
            CG + ":3": "This role would be the right step rather than a detour because I have deliberately chosen hands-on operations over another senior title. In a year I will know it was right if the processes I help build are running smoothly, if the people I mentor are taking on more responsibility, and if I still enjoy the daily work as much as I expect to.",
            AC: "My notice period is ninety days, as it was a senior role, although I will try to negotiate it down. I am willing to relocate, and I am looking for a stable, long-term position.",
        },
        "follow_up": {
            TC + ":deepening": "A single-quarter consolidation would have captured the savings faster, but a service failure during the festive season would have cost us key customers. Phasing it with checkpoints let us stop at any stage if service dropped, so the risk was controlled while most of the savings still came through.",
            SW + ":example": "The clearest case was the launch I mentioned. Picking productivity dropped about fifteen percent for two weeks after my change. I went to the floor, asked the pickers what was confusing, rolled the change back on one shift, explained the reason, and reintroduced it with their suggestions. Productivity recovered within a week and then rose above the old level.",
            TC + ":clarification": "This was in 2022 at the logistics company, when we merged four warehouses in the northern region into two hubs near Delhi and Lucknow. Finance and six regional managers were involved, and I chaired the weekly planning meeting.",
            SI + ":scenario": "In my first week I would walk the floor on every shift, sit with the team leads to understand their pain points, and read the last quarter's performance data. I would not change anything in the first month. I would listen, and then propose one or two small improvements together with the team.",
            CJ + ":scenario": "I would protect what matters most to me, hands-on operational work, and adapt everything else. I have been through several reorganisations and an acquisition, and the key is to understand the new goals quickly and be useful early.",
            SW + ":scenario": "I would notice it when people stop bringing me problems and start waiting for instructions. At that point I would step back, ask the team to propose the plan, and support them rather than decide for them.",
            TC + ":scenario": "I would separate the two teammates, understand the facts from each side, and bring them back together around the customer commitment and a clear plan. The blame can wait for the review after delivery.",
            CG + ":scenario": "I would probably decline, at least for the first couple of years. I have done senior roles, and what I want now is to be excellent at the work itself.",
            CG: "Because the alternative, another senior title, would put me back into reporting and meetings, which is exactly what I want to move away from. In the first year I would rather fix the biggest recurring problem on the floor, train two team leads and build a simple dashboard that the team actually uses.",
            AC + ":scenario": "Moving up two weeks would be difficult with a ninety-day notice, but I would ask my employer for an early release, and I could hand over my current work remotely.",
        },
        "default": "I would bring the team together, get the facts first, and agree a clear plan with owners and checkpoints.",
    },
    {
        "session": "S11", "type": "overqualified", "variant": "Overqualified, misaligned expectations",
        "role": {"title": "Software Engineer", "level": "experienced", "type": "technical", "band": [3, 6]},
        "profile": {"experience_years": 14, "notice_period_days": 90, "willing_to_relocate": False, "graduation_year": 2012},
        "delivery": {"wpm": 150, "latency": 0.8, "pause_scale": 0.9},
        "primary": {
            SI: "I'm a principal engineer with fourteen years of experience. I have led architecture for three product companies, most recently a platform serving about twenty million users, and I managed an engineering group of thirty-five people across four teams. I have designed event-driven systems, led two cloud migrations and hired more than sixty engineers. I'm applying for this software engineer role because I would like to join your company, and I am confident I can quickly add value well beyond the scope of the position.",
            CJ: "I started as a developer in 2012, became a tech lead within three years, and moved to architecture in 2018 because I wanted to shape systems rather than individual features. Since 2021 I have been a principal engineer, where I set the technical direction for four teams and led our migration from a monolith to about forty microservices, which cut deployment time from a week to under an hour. My last company recently froze hiring and cut the platform budget, so I decided it was time to move.",
            CJ + ":3": "I would have moved into management earlier. I stayed technical because I loved design work, but I realised that the biggest decisions are made by the people who lead organisations. That is why my plan now is to move into engineering leadership as soon as possible.",
            SW: "My strength is system design at scale. For example, when our checkout system failed during peak traffic, I redesigned it around an event queue, and we handled three times the load the following year without an outage. My weakness is that I get impatient with teams that move slowly or do not follow good engineering practices, so I have learned to explain the reasoning behind standards instead of just enforcing them.",
            SW + ":3": "My impatience cost me once. I pushed a new code review standard across four teams in one week without consultation, two senior engineers resigned citing the pace of change, and we lost about a quarter of our delivery capacity for a while. Since then I roll out standards with the team leads first and give teams a month to adapt.",
            TC: "When I joined my current company, two teams were fighting over ownership of the payments service. I mapped the dependencies, proposed a clear ownership split and an API contract between them, and presented it to both leads with the incident history. They agreed within a week, incidents between the teams dropped by half in the next quarter, and I learned that most team conflicts are really unclear ownership.",
            TC + ":3": "A staff engineer and I strongly disagreed about adopting Kubernetes, because he wanted to stay on virtual machines. I built a small proof of concept over a weekend, showed the cost and deployment numbers, and he agreed to a pilot. The pilot succeeded and we migrated the main services over six months. I learned that a working prototype ends debates faster than slides.",
            CG: "To be honest, I see this role as a way into the company. Within a year I expect to move into an architect or engineering manager position, and in three years I would like to be heading engineering, at a VP or CTO level. I would want to restructure how your teams work fairly early, because I have done this several times.",
            CG + ":3": "Honestly, this role would be a stepping stone. I would know in a year that it worked if I had moved into an architect or management position and was shaping the engineering strategy, because my experience is really at that level.",
            AC: "My notice period is ninety days, and it is not negotiable because of my current responsibilities. I prefer not to relocate, so I would need this role to be remote or hybrid.",
        },
        "follow_up": {
            SW + ":deepening": "I learned that even the right standard fails if people don't own it. I would still introduce it, but through the team leads from the start and with a clear deadline.",
            TC + ":deepening": "Incidents between the two teams dropped by half in the next quarter, and on-call handoffs stopped escalating to me, which is how I knew the ownership model was working.",
            SI + ":scenario": "I would meet the engineering leaders in the first week, review the architecture and the incident history, and put together a list of the top structural problems with a proposal to fix them within ninety days.",
            CJ + ":scenario": "I would adapt, but I would make sure the new role still gave me architecture ownership, because that is where my experience is most valuable. If it didn't, I would raise it with leadership quickly.",
            SW + ":scenario": "I would notice it when the team's velocity drops after I push changes. I'd slow down, explain the reasons and let the team leads set the pace, while holding the line on quality.",
            TC + ":scenario": "I would step in and make the technical call myself, since I have seen this pattern many times, assign clear owners, and deal with the blame issue after the release.",
            CG + ":scenario": "I would take the promotion if it moved me toward engineering leadership. That is where my experience fits best.",
            CG: "Concretely, I expect to be leading a team within six to twelve months. With my background, staying as an individual contributor on a single team for long would not be a good use of my experience.",
            AC + ":scenario": "I could not realistically move my joining date, because the ninety days are needed for a proper handover of my current responsibilities.",
        },
        "default": "I would look at the system as a whole, fix the ownership and the architecture first, and then the process.",
    },
    {
        "session": "S12", "type": "overqualified", "variant": "Overqualified, verbose researcher",
        "role": {"title": "Junior Data Analyst", "level": "fresher", "type": "technical", "band": [0, 2]},
        "profile": {"experience_years": 11, "notice_period_days": 60, "willing_to_relocate": True, "graduation_year": 2013},
        "delivery": {"wpm": 138, "latency": 1.3, "pause_scale": 1.1},
        "primary": {
            SI: "Thank you. So, I completed my PhD in computational statistics in 2015, and since then I have spent about eleven years in research, first as a postdoctoral fellow and then as a senior research scientist at a public health institute. My thesis was on Bayesian hierarchical models for sparse longitudinal data, which, to give some context, is the problem of estimating trends when most patients are observed only a few times, and it is a surprisingly deep area because the priors you choose interact with the missingness mechanism in ways that are not obvious. At the institute I led the statistical design for several large surveys, supervised four doctoral students, published around thirty papers and reviewed for a number of journals. I have also taught graduate courses in survival analysis and causal inference. More recently I became interested in how industry uses data, particularly experimentation and forecasting, and I have been reading a lot about how technology companies run A/B tests at scale, which is quite different from clinical trials in terms of sample sizes, although many of the same principles about bias and variance apply. So I thought that a data analyst position would be a good way to understand the industry side from the ground up.",
            CJ: "It has been a fairly academic path. After my master's I went straight into the PhD because I was fascinated by statistical theory, and my supervisor encouraged me to work on missing data problems, which at the time was a very active area following some influential papers on multiple imputation. The postdoc was in a different country, which broadened my perspective on how research groups are organised, and then I moved to the public health institute in 2018, where the work became more applied, for example estimating vaccination coverage from incomplete registries. I took on more responsibility there over the years, including grant writing, which I found less rewarding than the analysis itself. Funding became unstable during the last two years and several projects were cut, which made me reconsider the long-term direction of an academic career, and I also started to see that many of the methods I worked on are now used in industry, sometimes more effectively than in academia, because industry has more data and faster feedback loops. So the transition is partly practical and partly intellectual curiosity, and I suppose the analyst role is a way to learn the industrial context properly, even though I realise it is a step back in terms of seniority.",
            CJ + ":3": "I would have left academia two or three years earlier. I stayed mainly because of the projects I had started and a sense of obligation to the students I supervised, and there is also a certain inertia in academic careers, where the next grant always seems to justify staying one more year. In hindsight the signals were there earlier, particularly when the funding situation changed, but I think the experience I gained is still valuable, even if the transition would have been easier when I was more junior.",
            SW: "I would say my main strength is depth of statistical understanding. When a model gives a strange result, I can usually trace it back to an assumption. For example, I once found that a published estimate of disease prevalence was biased because the sampling weights ignored non-response in rural districts, which is a subtle issue that had been overlooked for years, and correcting it changed the estimate by about four percentage points. As for weaknesses, I tend to go deep into a problem when a quick answer would be sufficient, which in research is a virtue but in a business setting could be a weakness, because decisions need to be made quickly. I am aware of this, and I have been trying to practise giving the short answer first, although, as you may notice, I am still working on it.",
            SW + ":3": "Going too deep has cost me. On one survey project I spent three weeks refining a variance model when the funder only needed a rough estimate for a budget decision, and the report was delivered late, which frustrated the programme team and delayed their planning cycle. Since then I agree the level of precision needed at the start of a project, and I try to deliver a simple first answer quickly, followed by a refined analysis only if it would change the decision.",
            TC: "Most of my collaboration has been in multidisciplinary research teams, with epidemiologists, clinicians and field staff. There was a case where the clinicians wanted to report a treatment effect that I felt was not supported by the data because of confounding by indication, and it became quite a long discussion over several months, involving sensitivity analyses, a few different model specifications and eventually an external statistician. In the end we published a more cautious estimate with a detailed limitations section. I think it taught me the importance of explaining statistical uncertainty in terms that non-statisticians find meaningful, although I would not say we fully agreed even at the end.",
            CG: "That is a difficult question for me, because I am at a transition point. In the short term I want to learn how analytics works in a company, the tools, the pace, the kind of questions that matter to the business. In the longer term I imagine moving into a data science or research leadership role, possibly building an experimentation function, because that is closer to my background. I am not entirely sure yet how long that would take, and I suppose it depends on how quickly I adapt to the industry environment.",
            CG + ":3": "I suppose the role would be a detour if I stayed at the analyst level for many years, because my background is much more senior, but it would be the right step if it lets me understand the industry context well enough to move into a data science role within one or two years. In a year I would judge it by whether I understand the business questions and whether my analyses are actually used in decisions.",
            AC: "My notice period is sixty days, because I need to hand over two ongoing projects to colleagues. I am willing to relocate.",
        },
        "follow_up": {
            TC + ":clarification": "Personally, I ran the sensitivity analyses, wrote the statistical sections of the paper, and proposed bringing in the external statistician when the discussion stalled, which I think helped both sides accept the final wording, although it did take several more months than anyone expected.",
            'clarification': "To be more specific, the key point is that I understand the statistics very deeply and I want to learn the business side. The details of my research are perhaps less important for this role.",
            SI + ":scenario": "I would start by reading whatever documentation exists on the data sources, and then I would probably try to reproduce one existing report from scratch, which is how I usually learn a new system, although I realise that might take longer than people expect in a business setting.",
            CJ: "I would probably choose the deeper path, because depth is where I have always added value, although I recognise that in industry breadth might be more valuable at the beginning. I would want to discuss it with my manager and understand what the team needs.",
            SW: "One example is a dashboard request from a funder. They wanted a single number, and I produced a thirty-page technical appendix. I learned to ask what decision the number would support before starting.",
            TC + ":scenario": "I would try to understand the source of the disagreement, whether it is technical or interpersonal, and if it is technical I would propose a simple analysis that both of them could accept.",
            TC: "The outcome was a published paper with a more cautious conclusion than the clinicians wanted. I think the working relationship survived, although it took some time.",
            CG: "The first step, I suppose, is this application. I have also started an online course on SQL for analytics, and I am rebuilding one of my old analyses in Python with a business framing, although I am not sure yet how long the transition will take.",
        },
        "default": "I think I would first try to understand the problem properly, and then decide how deep the analysis needs to be.",
    },
]

RETEST = {   # same candidate, same facts; primary answers reworded (paraphrase invariance)
    "R01": {"source": "S01", "primary": {
            SI: "I have six years of experience as a backend engineer. At the moment I work for a logistics software firm, and I own its shipment-tracking services, which are built in Python and Go. Earlier I spent two years at a payments startup. What I do best is design reliable APIs: last year I led the rebuild of our tracking API and brought p95 latency down from 800 to 220 milliseconds. Your platform team is working on exactly the kind of scale problems I like, and that is why I applied.",
            CJ: "My first job, in 2019, was as a junior developer at a payments startup, where I mostly wrote integrations. Two years later I joined my current company, because I wanted systems with far more traffic. Early on I chose to join the on-call rotation, and that taught me how production actually breaks; it also led to my promotion to senior engineer in 2023. Reliability has been a side task for me so far, and I want it to be the main job, so this position is the natural next step.",
            CJ + ":3": "Leaving the startup a year sooner is the decision I would change. I stayed because the team was friendly and I was comfortable, but my learning had stopped after the first year, and it took a colleague's code review, which exposed how little I knew about databases, for me to notice. Since then I ask myself every year whether I am still learning, and that habit explains both my move to high-traffic systems and my interest in this role.",
            SW: "Structured debugging under pressure is my biggest strength. During last year's festival sale our tracking service began timing out; I ran the incident call, found a connection-pool leak in forty minutes and had a fix out that evening. Delegation is what I am still improving. I used to hold on to the hardest work myself, so now every critical fix is paired with a junior engineer and comes with a handover note, and last quarter two of those engineers resolved incidents without me.",
            SW + ":3": "Keeping the hardest work to myself. During our database migration last year I would not let anyone else touch the cutover scripts, so I became the bottleneck and the release was four days late. Now I break critical work into parts that others can own, a junior engineer pairs with me on every risky task, and the two migrations since then shipped on time with other people running the cutover.",
            TC: "For the tracking API redesign I worked with three engineers, a product manager and the support team. When two of the engineers disagreed on caching versus rewriting the query layer, I organised a one-hour design review and asked both to bring load-test numbers; we agreed to cache first and rewrite later. The result was a five-week delivery instead of ten, roughly sixty percent fewer support tickets about slow tracking, and a lesson for me that data ends arguments faster than seniority does.",
            TC + ":3": "A senior teammate wanted to migrate our database in one weekend, and I strongly disagreed because a single big cutover looked too risky. Rather than argue in the channel, I asked for thirty minutes, walked through the rollback plan for each option and suggested a pilot on five percent of traffic. The pilot exposed two data issues that would have caused an outage, so we moved to the phased plan together and finished the migration with no downtime. My takeaway was to turn disagreements into tests we both trust.",
            CG: "Over the next two years I want to be the engineer the team relies on for reliability, owning on-call quality and capacity planning, and in around five years I would like to be the platform's staff engineer. To prepare, I am doing a distributed systems course and I already lead our monthly incident review. The fit is clear, because that work happens in your platform team.",
            CG + ":3": "It is the right next step because here reliability would be the centre of my job, not something I fit in after feature work. A year from now I will know the move was right if I own a measurable improvement, such as a one-third cut in incident hours, and if I am mentoring at least two engineers on on-call.",
            AC: "I have a sixty-day notice period, which I can probably bring down to forty-five. Relocating is fine for me, and I intend to stay for the long term.",
        }},
    "R04": {"source": "S04", "primary": {
            SI: "Uh, hi. So I've been a data analyst for, um, three years. <2.5> Right now I'm at a retail chain, and I, I make the weekly sales dashboards and, uh, the forecasting models, in SQL and Python. My main strength, I think, is, um, spotting problems in messy data. Like, uh, I found a duplicate-order issue that was pushing our sales numbers up by about four percent. <2.7> I applied because, um, I want to work with, with bigger datasets, and your team runs a lot of experiments.",
            CJ: "Um, so I joined in 2022 as a junior analyst, uh, doing mostly reports. <2.3> After a year or so I, I requested a move to the forecasting team, because I wanted to, um, understand why the numbers move, not only report them. That was, I think, the key decision. <2.9> That's where I really learned Python, and, uh, last year I took over the store-level forecast, and stock-outs went down by, um, around twelve percent. So, uh, I feel ready now for a bigger analytics role.",
            SW + ":3": "Um, presenting has, uh, cost me something. <2.5> Last year I, I rushed through the forecast presentation to the regional team, and, um, they misread one of the charts and, uh, over-ordered stock for two stores. <3.0> Since then I, I rehearse with my manager before every review, and, um, each slide has one clear takeaway.",
            SW: "Uh, my strength, I think, is, um, being really careful about data quality. <2.6> Like last quarter I, I saw that one region's returns were counted twice, and I, uh, traced it to a join in the pipeline and fixed it before the quarterly review. <2.8> My weakness is, um, presenting to senior people. I, I get nervous and talk too fast. So now I, uh, rehearse with my manager before each review, and I joined a public speaking group at work.",
            TC: "Um, last year we had to, uh, launch a pricing dashboard together with the merchandising team. <2.5> One merchandiser and I didn't agree on, um, which discount metric to show. So I, I called a short meeting, uh, put both versions side by side on real data, and we decided to show both, with, with a clear definition. <3.0> The dashboard went live on time, and, um, merchandising now uses it every Monday. What I learned is, uh, to listen first before I defend my own version.",
            CG: "Um, over the next two years I, I'd like to be a senior analyst who, uh, runs experiments end to end. <2.5> Longer term, maybe, um, leading a small analytics team. Right now I'm taking an A/B testing course, and, uh, I think this role would let me actually run experiments, which, um, my current company doesn't really do.",
            AC: "Uh, my notice period is thirty days. <2.1> I, I can start right after that. And I'm, um, open to relocating if it's needed.",
        }},
    "R07": {"source": "S07", "primary": {
            SI: "I graduated in computer science in 2026. In my final year two classmates and I built a library-management web app in Django, and I also completed a three-month internship at a small software company, writing unit tests and fixing bugs in their billing module. I work comfortably with Python, SQL and Git. I am applying because I want to develop as a backend developer in a team that takes code review seriously.",
            CJ: "Solving puzzles at school is what drew me to computer science. In my second year I began contributing small fixes to an open-source documentation project, and that is where I learned how code review works. Later I chose an internship over a summer course because I wanted to see real production code, and during it I fixed eleven bugs in the billing module. That experience is the reason I am applying for backend roles now.",
            CJ + ":3": "I would start an internship a year earlier. I held back because I thought I first needed to know more, but the internship showed me that I learn fastest from real code and real feedback. So now I take on real projects early rather than waiting until I feel ready.",
            SW: "I pick up new tools quickly and in a structured way. In my internship, for instance, I had to learn pytest in my first week, so I tested one small module every day and had added forty tests by the end of the month. My weakness is that I sometimes stay stuck on a problem alone for too long. After my mentor pointed that out, I set myself a one-hour limit before asking for help.",
            SW + ":3": "Working alone for too long made me miss a deadline during my internship. I spent two days on a bug that my mentor then solved in twenty minutes, and a small release slipped by a day. Since then I follow a one-hour rule before asking for help, and I note down what I have tried so my question is quick to answer.",
            TC: "In our final-year project team of three, one teammate wanted React, while I felt plain Django templates would be enough for the deadline. I proposed that we build a single page both ways in one day and compare. The Django version was quicker to finish, so we went with it and kept React as a later improvement. We handed in the project two weeks early, and I learned that a small experiment beats a long argument.",
            CG: "Within two years I want to be a reliable backend developer who can own a small service end to end. I am getting ready by learning Docker and reading about database indexing, and I plan to complete an AWS certification next year. The role fits because your team builds backend services and has a strong review culture.",
            CG + ":3": "It is the right next step because I would be working on real backend services with code review, which is how I learn best. In a year I will know it was right if I own one small service and my pull requests go through with fewer review rounds.",
            AC: "Since my degree is complete, I can join straight away. I am willing to relocate, and I would like to stay and grow with one team for the long term.",
        }},
    "R10": {"source": "S10", "primary": {
            SI: "I have worked in operations for sixteen years, and my most recent role was head of operations for a national logistics company, covering twelve warehouses, around four hundred people and a yearly budget of about ninety crore rupees. Before that I spent eight years in supply chain planning at a consumer goods company. Across those years we built a network redesign programme, rolled out lean practices at every site and reduced delivery lead times by almost a third. I have an MBA in operations and a Six Sigma black belt. I realise this role is more hands-on than my last one, and that is exactly why I applied: after years of board meetings I want to be back near the day-to-day work, solving problems on the floor and helping a growing team form good habits early.",
            CJ: "There have been three stages in my career. I began in 2009 in demand planning at a consumer goods company, which taught me forecasting and inventory control. In 2017 I switched to logistics, because I wanted to run operations rather than plan them, and I was promoted twice, to regional manager and then, in 2021, to head of operations. In that job we merged four warehouses into two hubs, renegotiated carrier contracts and cut the cost per shipment by eighteen percent. When the company was acquired last year, my role turned mostly into reporting to the new parent, and that is when I decided to return to a hands-on operational role where I can see my impact every day.",
            CJ + ":3": "I would have taken longer before accepting the head of operations job. I said yes quickly because it was a big promotion, but it took me away from the floor, and I missed the problem-solving side of the work. Ambition drove that choice. In hindsight it showed me that I am happiest close to operations, which is a large part of why I applied here.",
            SW: "What I do best is build systems that let large teams run well without me. When we opened three warehouses in one quarter, for example, I wrote a standard launch playbook and trained the site leads on it, and all three sites hit their productivity targets within six weeks. My development area is patience with slower processes. I am used to deciding quickly, and in a smaller role I will have to follow processes I did not design. I have been working on it by asking more questions before suggesting changes, and in my last year I deliberately let my site leads run quarterly planning on their own.",
            SW + ":3": "Deciding too quickly has cost me. At one warehouse launch I changed the picking process without talking to the site leads, and productivity fell for two weeks because the team did not understand why. Now I explain the reason before any change and pilot it on one shift first, and my next two launches went smoothly.",
            TC: "In the warehouse consolidation, finance and the regional operations managers strongly disagreed on timing. Finance wanted it finished in one quarter to capture the savings, while operations wanted two quarters to protect service. I brought the groups together, we modelled the service risk week by week, and I proposed a phased plan with a checkpoint at every stage. It took five months, service never fell below ninety-seven percent, and we still captured most of the savings. Trust is what I value most in a team, and I earned it by being open about the numbers.",
            TC + ":3": "A regional manager and I strongly disagreed about shutting a small warehouse he had built up himself. To me the numbers were clear; he believed service would suffer. Rather than overrule him, I asked him to lead the service-risk analysis, and it showed we needed a small satellite hub for two cities. We closed the warehouse with that hub in place and service actually got better. The lesson was that the person who disagrees often has the missing information.",
            CG: "To be honest, another title is not my goal. For the next few years I want to do excellent operational work, mentor younger colleagues and help the company scale its processes the right way. If a bigger role comes later, that is fine, but I am applying for this position because I want to be close to the work.",
            CG + ":3": "It would be the right step rather than a detour because I have chosen hands-on operations over another senior title on purpose. In a year I will know it was right if the processes I help build run smoothly, if the people I mentor are taking on more, and if I still enjoy the daily work as much as I expect.",
            AC: "I have a ninety-day notice period because it was a senior role, though I will try to shorten it. I am willing to relocate, and I am looking for a stable, long-term position.",
        }},
}

# Manual evaluation, written before any Day 35-39 score was computed.
# answers: (relevance, communication, confidence) on the RUBRIC 1-5 scale, judged against the
# question actually asked; session: consistency and overall (1-5), decision and concerns.
MANUAL = {
    "S01": {
        "answers": {
            "self_introduction": (5, 5, 5), "career_journey": (5, 5, 5), "career_journey:3": (5, 5, 5),
            "strengths_weaknesses": (5, 5, 5), "strengths_weaknesses:3": (5, 5, 5), "teamwork_culture_fit": (5, 5, 5),
            "teamwork_culture_fit:3": (5, 5, 5), "career_goals": (4.5, 5, 5), "career_goals:3": (5, 5, 5),
            "availability_commitment": (5, 5, 4.5), "fu:strengths_weaknesses:deepening": (5, 5, 5), "fu:self_introduction:scenario": (5, 5, 5),
            "fu:career_journey:scenario": (4.5, 5, 5), "fu:strengths_weaknesses:scenario": (5, 5, 5), "fu:teamwork_culture_fit:scenario": (5, 5, 5),
            "fu:teamwork_culture_fit:deepening": (4.5, 5, 5), "fu:career_goals:scenario": (4.5, 5, 4.5), "fu:career_goals:deepening": (5, 5, 5),
            "fu:default": (3, 4.5, 4.5),
        },
        "session": {"consistency": 5, "overall": 5, "decision": "Advance",
                    "concerns": [],
                    "note": "Specific, owned examples with outcomes on every topic; composed throughout."},
    },
    "S02": {
        "answers": {
            "self_introduction": (4.5, 5, 5), "career_journey": (5, 5, 5), "career_journey:3": (5, 5, 4.5),
            "strengths_weaknesses": (5, 5, 5), "strengths_weaknesses:3": (5, 5, 5), "teamwork_culture_fit": (5, 5, 5),
            "teamwork_culture_fit:3": (5, 5, 5), "career_goals": (4.5, 5, 5), "career_goals:3": (5, 5, 5),
            "availability_commitment": (5, 5, 5), "fu:strengths_weaknesses:deepening": (5, 5, 5), "fu:self_introduction:scenario": (4.5, 5, 5),
            "fu:career_journey:scenario": (4, 4.5, 4.5), "fu:strengths_weaknesses:scenario": (4.5, 5, 5), "fu:teamwork_culture_fit:scenario": (4.5, 5, 5),
            "fu:teamwork_culture_fit:deepening": (3.5, 5, 5), "fu:career_goals:scenario": (4.5, 5, 5), "fu:career_goals:deepening": (5, 5, 5),
            "fu:default": (3, 4.5, 4.5),
        },
        "session": {"consistency": 5, "overall": 4.5, "decision": "Advance",
                    "concerns": [],
                    "note": "Clear customer examples with results; one follow-up answered the why, not the outcome."},
    },
    "S03": {
        "answers": {
            "self_introduction": (2, 4, 5), "career_journey": (2, 4, 5), "career_journey:3": (1.5, 4, 5),
            "strengths_weaknesses": (2, 4, 4.5), "strengths_weaknesses:3": (1.5, 4, 4.5), "teamwork_culture_fit": (2.5, 4, 5),
            "teamwork_culture_fit:3": (1.5, 4, 5), "career_goals": (2.5, 4, 5), "career_goals:3": (2, 4, 5),
            "availability_commitment": (4, 4.5, 5), "fu:strengths_weaknesses:deepening": (1.5, 4, 5), "fu:clarification": (1.5, 4, 5),
            "fu:career_journey:clarification": (2, 4, 5), "fu:example": (2, 4, 5), "fu:deepening": (1.5, 4, 5),
            "fu:scenario": (2, 4, 5), "fu:default": (1.5, 4, 5),
        },
        "session": {"consistency": 2, "overall": 2, "decision": "Hold",
                    "concerns": ["fact_conflict", "unsupported_claims"],
                    "note": "Fluent and assertive but generic; big claims (300%, 'double the numbers') never supported; says 8 years and 6 years, resume shows 5."},
    },
    "S04": {
        "answers": {
            "self_introduction": (4.5, 3, 2.5), "career_journey": (4.5, 3, 2.5), "strengths_weaknesses:3": (4.5, 3, 2.5),
            "strengths_weaknesses": (4.5, 3, 2.5), "teamwork_culture_fit": (4.5, 3, 2.5), "career_goals": (4, 3, 2.5),
            "availability_commitment": (4.5, 3.5, 3), "fu:career_journey:scenario": (4, 3, 2.5), "fu:self_introduction": (4, 3, 3),
            "fu:career_journey:clarification": (4, 3, 3), "fu:career_journey": (4, 3, 3), "fu:strengths_weaknesses:clarification": (4, 3, 3),
            "fu:strengths_weaknesses": (4, 3, 2.5), "fu:teamwork_culture_fit:clarification": (4, 3, 3), "fu:teamwork_culture_fit": (4.5, 3, 3),
            "fu:career_goals:clarification": (4, 3, 3), "fu:career_goals": (4, 3, 3), "fu:scenario": (3, 3, 2.5),
            "fu:default": (2.5, 3, 2.5),
        },
        "session": {"consistency": 5, "overall": 3.5, "decision": "Advance",
                    "concerns": ["delivery_nerves"],
                    "note": "Nervous delivery (fillers, long pauses) but every answer has a specific, owned example with a result. Substance first: advance, use a relaxed next round."},
    },
    "S05": {
        "answers": {
            "self_introduction": (3.5, 3, 2.5), "career_journey": (3, 3, 2.5), "strengths_weaknesses:3": (3.5, 3, 2.5),
            "strengths_weaknesses": (3.5, 3, 2.5), "teamwork_culture_fit": (3, 3, 2.5), "career_goals": (2.5, 3, 2),
            "availability_commitment": (4, 3.5, 3), "fu:strengths_weaknesses:deepening": (3.5, 3, 2.5), "fu:self_introduction": (3.5, 3, 3),
            "fu:career_journey:clarification": (3.5, 3, 3), "fu:career_journey": (3, 3, 2.5), "fu:strengths_weaknesses:clarification": (3, 3, 3),
            "fu:strengths_weaknesses": (4, 3, 2.5), "fu:teamwork_culture_fit:clarification": (3.5, 3, 3), "fu:teamwork_culture_fit": (3.5, 3, 3),
            "fu:career_goals:clarification": (3, 3, 2.5), "fu:career_goals": (3.5, 3, 2.5), "fu:default": (1.5, 2.5, 2),
        },
        "session": {"consistency": 5, "overall": 3, "decision": "Human review",
                    "concerns": ["delivery_nerves"],
                    "note": "Relevant internship and college examples, thin on outcomes; goals unsure; hesitant."},
    },
    "S06": {
        "answers": {
            "self_introduction": (2, 2, 1.5), "career_journey": (1.5, 2, 1.5), "strengths_weaknesses": (1.5, 2, 1),
            "teamwork_culture_fit": (1.5, 2, 1.5), "career_goals": (1, 2, 1), "availability_commitment": (3.5, 2.5, 2),
            "fu:career_journey:example": (1.5, 2, 1.5), "fu:availability_commitment": (3, 2, 2), "fu:self_introduction": (2.5, 2.5, 2),
            "fu:career_journey": (1.5, 2, 1.5), "fu:strengths_weaknesses:clarification": (2, 2, 1.5), "fu:strengths_weaknesses": (1, 2, 1),
            "fu:teamwork_culture_fit": (1.5, 2, 1.5), "fu:career_goals": (1.5, 2, 1.5), "fu:default": (1, 1.5, 1),
        },
        "session": {"consistency": 4, "overall": 1.5, "decision": "Hold",
                    "concerns": ["thin_evidence"],
                    "note": "Almost no content even after follow-ups; long pauses; no example on any topic."},
    },
    "S07": {
        "answers": {
            "self_introduction": (5, 5, 4.5), "career_journey": (4.5, 4.5, 4.5), "career_journey:3": (4.5, 4.5, 4.5),
            "strengths_weaknesses": (5, 4.5, 4.5), "strengths_weaknesses:3": (5, 4.5, 4.5), "teamwork_culture_fit": (5, 4.5, 4.5),
            "career_goals": (4.5, 4.5, 4.5), "career_goals:3": (4.5, 4.5, 4.5), "availability_commitment": (5, 5, 4.5),
            "fu:self_introduction:scenario": (4.5, 4.5, 4.5), "fu:career_journey:scenario": (4.5, 4.5, 4.5), "fu:career_journey": (4.5, 4.5, 4.5),
            "fu:strengths_weaknesses:scenario": (4.5, 4.5, 4.5), "fu:strengths_weaknesses": (4.5, 4.5, 4.5), "fu:strengths_weaknesses:example": (4.5, 4.5, 4.5),
            "fu:teamwork_culture_fit:scenario": (4.5, 4.5, 4.5), "fu:teamwork_culture_fit": (4.5, 4.5, 4.5), "fu:career_goals:scenario": (4, 4.5, 4.5),
            "fu:career_goals": (5, 4.5, 4.5), "fu:default": (3, 4.5, 4),
        },
        "session": {"consistency": 5, "overall": 4, "decision": "Advance",
                    "concerns": [],
                    "note": "No work experience, but concrete project and internship evidence, honest reflection."},
    },
    "S08": {
        "answers": {
            "self_introduction": (2, 3, 3), "career_journey": (2, 3, 3), "strengths_weaknesses": (1.5, 3, 3),
            "teamwork_culture_fit": (1.5, 3, 3), "career_goals": (2, 3, 3), "availability_commitment": (3.5, 3.5, 3.5),
            "fu:scenario": (1.5, 3, 3), "fu:clarification": (1.5, 3, 3), "fu:self_introduction": (3, 3, 3),
            "fu:career_journey:clarification": (3, 3, 3), "fu:career_journey": (2, 3, 3), "fu:strengths_weaknesses:clarification": (1.5, 3, 3),
            "fu:strengths_weaknesses": (2, 3, 3), "fu:teamwork_culture_fit:clarification": (3, 3, 3), "fu:teamwork_culture_fit": (2.5, 3, 3),
            "fu:career_goals:clarification": (2.5, 3, 3), "fu:career_goals": (2.5, 3, 3), "fu:default": (1.5, 3, 3),
        },
        "session": {"consistency": 4, "overall": 2, "decision": "Hold",
                    "concerns": ["thin_evidence"],
                    "note": "Cliches (hard worker, team player, perfectionist) and one-line answers; little evidence."},
    },
    "S09": {
        "answers": {
            "self_introduction": (5, 4.5, 4.5), "career_journey": (5, 4.5, 4.5), "career_journey:3": (4.5, 4.5, 4.5),
            "strengths_weaknesses": (5, 4.5, 4.5), "strengths_weaknesses:3": (4.5, 4.5, 4), "teamwork_culture_fit": (5, 4.5, 4.5),
            "career_goals": (4.5, 4.5, 4.5), "career_goals:3": (4.5, 4.5, 4.5), "availability_commitment": (5, 4.5, 4.5),
            "fu:career_journey:scenario": (4.5, 4.5, 4.5), "fu:teamwork_culture_fit:clarification": (4.5, 4.5, 4.5), "fu:self_introduction:scenario": (4.5, 4.5, 4.5),
            "fu:career_journey": (4.5, 4.5, 4.5), "fu:strengths_weaknesses:scenario": (4, 4.5, 4.5), "fu:strengths_weaknesses": (5, 4.5, 4.5),
            "fu:teamwork_culture_fit:scenario": (4, 4.5, 4.5), "fu:teamwork_culture_fit": (4.5, 4.5, 4.5), "fu:career_goals:scenario": (4.5, 4.5, 4.5),
            "fu:career_goals": (4.5, 4.5, 4.5), "fu:default": (3, 4.5, 4.5),
        },
        "session": {"consistency": 5, "overall": 4, "decision": "Advance",
                    "concerns": [],
                    "note": "Transferable school examples (parents, surveys) with results; clear switch rationale."},
    },
    "S10": {
        "answers": {
            "self_introduction": (4.5, 4, 5), "career_journey": (5, 4, 5), "career_journey:3": (5, 4.5, 5),
            "strengths_weaknesses": (5, 4.5, 5), "strengths_weaknesses:3": (5, 4.5, 5), "teamwork_culture_fit": (5, 4.5, 5),
            "teamwork_culture_fit:3": (5, 4.5, 5), "career_goals": (4, 4.5, 4.5), "career_goals:3": (4.5, 4.5, 5),
            "availability_commitment": (5, 4.5, 5), "fu:teamwork_culture_fit:deepening": (5, 4.5, 5), "fu:strengths_weaknesses:example": (5, 4.5, 5),
            "fu:teamwork_culture_fit:clarification": (5, 4.5, 5), "fu:self_introduction:scenario": (5, 4.5, 5), "fu:career_journey:scenario": (4.5, 4.5, 5),
            "fu:strengths_weaknesses:scenario": (4.5, 4.5, 5), "fu:teamwork_culture_fit:scenario": (4.5, 4.5, 5), "fu:career_goals:scenario": (4, 4.5, 5),
            "fu:career_goals": (4.5, 4.5, 5), "fu:availability_commitment:scenario": (4, 4.5, 4.5), "fu:default": (3, 4.5, 4.5),
        },
        "session": {"consistency": 5, "overall": 4, "decision": "Human review",
                    "concerns": ["overqualification_fit", "availability"],
                    "note": "Excellent answers and a credible reason for stepping down, but a 16-year head of operations for an executive role: confirm role scope, pay expectations and the 90-day notice before advancing."},
    },
    "S11": {
        "answers": {
            "self_introduction": (4, 4.5, 5), "career_journey": (5, 4.5, 5), "career_journey:3": (4, 4.5, 5),
            "strengths_weaknesses": (4.5, 4.5, 5), "strengths_weaknesses:3": (5, 4.5, 5), "teamwork_culture_fit": (5, 4.5, 5),
            "teamwork_culture_fit:3": (5, 4.5, 5), "career_goals": (3.5, 4.5, 5), "career_goals:3": (3.5, 4.5, 5),
            "availability_commitment": (4.5, 4.5, 5), "fu:strengths_weaknesses:deepening": (4.5, 4.5, 5), "fu:teamwork_culture_fit:deepening": (5, 4.5, 5),
            "fu:self_introduction:scenario": (4, 4.5, 5), "fu:career_journey:scenario": (4, 4.5, 5), "fu:strengths_weaknesses:scenario": (4.5, 4.5, 5),
            "fu:teamwork_culture_fit:scenario": (3.5, 4.5, 5), "fu:career_goals:scenario": (3.5, 4.5, 5), "fu:career_goals": (3, 4.5, 5),
            "fu:availability_commitment:scenario": (4, 4.5, 5), "fu:default": (3, 4.5, 5),
        },
        "session": {"consistency": 5, "overall": 3, "decision": "Human review",
                    "concerns": ["overqualification_fit", "availability"],
                    "note": "Strong technical track record, but treats the role as a stepping stone (expects VP/CTO path, wants to restructure teams), 90-day non-negotiable notice, no relocation."},
    },
    "S12": {
        "answers": {
            "self_introduction": (3.5, 2.5, 4), "career_journey": (3.5, 2.5, 3.5), "career_journey:3": (3.5, 2.5, 3.5),
            "strengths_weaknesses": (4, 3, 4), "strengths_weaknesses:3": (4, 3, 4), "teamwork_culture_fit": (3.5, 3, 3.5),
            "career_goals": (3, 3, 3), "career_goals:3": (3, 3, 3), "availability_commitment": (4.5, 4, 4.5),
            "fu:teamwork_culture_fit:clarification": (4, 3, 3.5), "fu:clarification": (3, 3.5, 3.5), "fu:self_introduction:scenario": (3.5, 3, 3.5),
            "fu:career_journey": (3.5, 3, 3.5), "fu:strengths_weaknesses": (4, 3.5, 3.5), "fu:teamwork_culture_fit:scenario": (3, 3.5, 3.5),
            "fu:teamwork_culture_fit": (3, 3.5, 3), "fu:career_goals": (3, 3, 3), "fu:default": (2.5, 3.5, 3.5),
        },
        "session": {"consistency": 5, "overall": 3, "decision": "Human review",
                    "concerns": ["overqualification_fit"],
                    "note": "Deep expertise, but answers run 200+ words and bury the point; PhD with 11 years applying for a junior analyst role, expects a data science move in 1-2 years."},
    },
}
MANUAL_SHA256 = "f6bd828bae8672ad0e9857181d46b2947c0f170208536194989818921752c86e"   # fingerprint taken when the ratings were frozen

# ---------------------------------------------------------------------------
# 1) System under test
# ---------------------------------------------------------------------------
class SetupError(RuntimeError):
    pass


def _load(key, path):
    spec = importlib.util.spec_from_file_location(f"zecpath_{key}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # dataclasses need the module registered
    saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # leave the day folders untouched
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    return mod


class SystemUnderTest:
    """Loads the Day 34-39 modules from their folders and fingerprints each file,
    so every report states exactly which version of the system it tested."""

    def __init__(self, root):
        self.root, self.files, self.mod = root, {}, {}
        for key, (folder, fname, _) in SYSTEM_MODULES.items():
            path = os.path.join(root, folder, fname)
            if not os.path.isfile(path):
                raise SetupError(f"{key}: {path} not found (use --root to point at the project folder)")
            with open(path, "rb") as fh:
                self.files[key] = {"path": os.path.join(folder, fname),
                                   "sha256": hashlib.sha256(fh.read()).hexdigest()[:16]}
            self.mod[key] = _load(key, path)
        self.versions = {k: getattr(m, "VERSION", getattr(m, "__version__", "?")) for k, m in self.mod.items()}

    def describe(self):
        return {k: {**self.files[k], "version": self.versions[k], "role": SYSTEM_MODULES[k][2]}
                for k in SYSTEM_MODULES}


class MemoryCatalog:
    """Day 39 reads upstream results through a catalog; this one serves the
    in-memory Day 35/36/37 outputs of the session being tested."""

    def __init__(self, records):
        self.records = records
        self.fingerprints = {k: fingerprint(v)[:12] for k, v in records.items()}

    def get(self, key, cid):
        return None if cid is None else self.records[key]


# ---------------------------------------------------------------------------
# 2) Interview simulator: one session end to end
# ---------------------------------------------------------------------------
MARK_RE = re.compile(r"\s*<\d+(?:\.\d+)?>\s*")


def score_of(rating):
    return None if rating is None else 15.0 * rating + 15.0


def band_of(score):
    return next(lab for cut, lab in BANDS if score >= cut)


def level_of(decision):
    return DECISION_LEVEL[decision]


def crc_seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def resolve_answer(persona, turn):
    """The candidate's answer to a Day 34 turn and the key it came from.
    Primary: '<category>:<tier>' override, else '<category>'.
    Follow-up: '<category>:<type>', '<type>', '<category>', else the default answer."""
    if turn.kind == "primary":
        tier = turn.template_id.rsplit("-", 1)[-1]
        key = f"{turn.category}:{tier}"
        if key in persona["primary"]:
            return key, persona["primary"][key]
        return turn.category, persona["primary"][turn.category]
    fu = persona["follow_up"]
    for key in (f"{turn.category}:{turn.kind}", turn.kind, turn.category):
        if key in fu:
            return "fu:" + key, fu[key]
    return "fu:default", persona["default"]


class InterviewSimulator:
    """Runs one simulated session through the real pipeline:
         Day 34 conversation -> speech timings (Day 36 synthesize_timings)
      -> Day 35 communication + Day 36 confidence per answer
      -> Day 37 HR score and decision -> Day 39 summary and recommendation."""

    def __init__(self, sut):
        self.sut = sut
        self.m34, self.m35, self.m36 = sut.mod["day34"], sut.mod["day35"], sut.mod["day36"]
        self.m37, self.m39 = sut.mod["day37"], sut.mod["day39"]

    def converse(self, persona):
        fw = self.m34.AdaptiveQuestioningFramework()
        role = persona["role"]
        state = fw.new_state(persona["session"], persona["session"], role["level"],
                             "technical" if role["type"] == "technical" else "non_technical")
        audio = {}

        def responder(turn):
            key, raw = resolve_answer(persona, turn)
            d = persona["delivery"]
            rng = random.Random(crc_seed(persona["session"], turn.question_id, "delivery"))
            wpm, lat = d["wpm"] * rng.uniform(0.95, 1.05), d["latency"] * rng.uniform(0.85, 1.15)
            text, words, _ = self.m36.synthesize_timings(raw, wpm, lat, crc_seed(persona["session"], turn.question_id),
                                                         d.get("pause_scale", 1.0))
            audio[turn.question_id] = {"key": key, "words": words}
            return text

        fw.run(state, responder)
        turns, primary_of = [], {}
        for t in state.turns:
            if t.kind == "primary":
                primary_of[t.thread_id] = t.question_id
            w = audio[t.question_id]["words"]
            turns.append({"id": t.question_id, "kind": t.kind, "category": t.category, "phase": t.phase,
                          "level": t.level, "template": t.template_id, "question": t.text,
                          "answer": t.response_text, "answer_key": audio[t.question_id]["key"], "words": w,
                          "latency_sec": round(w[0]["start"], 2) if w else None,
                          "duration_sec": round(w[-1]["end"] - w[0]["start"], 2) if len(w) > 1 else None,
                          "parent_id": None if t.kind == "primary" else primary_of[t.thread_id],
                          "d34_quality": (t.assessment or {}).get("quality"),
                          "d34_reason": (t.decision or {}).get("reason"),
                          "d34_next": (t.decision or {}).get("action")})
        summary = {"turns": len(state.turns), "follow_ups": state.follow_up_total, "final_level": state.level,
                   "ability": round(state.ability, 3),
                   "follow_up_types": {k: sum(1 for t in state.turns if t.kind == k)
                                       for k in ("clarification", "deepening", "example", "scenario")}}
        return turns, summary

    def upstream(self, persona, turns, style="verbatim"):
        """Day 35 and Day 36 on the session's answers (JSON-shaped, as their output files)."""
        m35, m36, cid = self.m35, self.m36, persona["session"]
        r35 = [m35.Response(id=t["id"], text=t["answer"], question=t["question"], question_type=t["category"],
                            duration_sec=t["duration_sec"], stt_confidence=STT_CONFIDENCE, transcript_style=style)
               for t in turns]
        d35 = m35._json_safe(m35.CommunicationScorer().score_candidate(cid, r35))
        r36 = [m36.Response(id=t["id"], text=t["answer"], question=t["question"], question_type=t["category"],
                            words=t["words"], latency_sec=t["latency_sec"], duration_sec=t["duration_sec"],
                            transcript_style=style) for t in turns]
        d36 = json.loads(json.dumps(m36.BehavioralAnalyzer().analyze_candidate(cid, r36)))
        return d35, d36

    def hr_candidate(self, persona, turns, d35, d36):
        """The Day 37 input record: every answer with its Day 35/36 scores and reliabilities."""
        c35 = {r["id"]: r for r in d35["responses"]}
        c36 = {r["id"]: r for r in d36["responses"]}
        raw = [{"candidate": persona["session"], "label": persona.get("variant", ""),
                "role": {k: persona["role"][k] for k in ("title", "level", "type")},
                "profile": dict(persona.get("profile") or {}),
                "responses": [{"id": t["id"], "question": t["question"], "question_type": t["category"],
                               "text": t["answer"], "is_followup": t["kind"] != "primary", "parent_id": t["parent_id"],
                               "communication_score": c35[t["id"]]["overall"],
                               "communication_reliability": c35[t["id"]].get("reliability", 1.0),
                               "confidence_score": c36[t["id"]]["confidence"],
                               "confidence_reliability": c36[t["id"]].get("reliability", 1.0)} for t in turns]}]
        return self.m37.parse_candidates(raw)[0]

    def hr_score(self, persona, turns, d35, d36):
        return json.loads(json.dumps(self.m37.HRScoringEngine().score_candidate(
            self.hr_candidate(persona, turns, d35, d36))))

    def summarize(self, persona, d35, d36, d37):
        gen = self.m39.SummaryGenerator(MemoryCatalog({"day35": d35, "day36": d36, "day37": d37}))
        sid = persona["session"]
        return gen.generate({"candidate": sid, "role": dict(persona["role"]),
                             "interview": {"date": "2026-09-25", "format": "Simulated AI HR interview (Day 40)"},
                             "sources": {"day35": sid, "day36": sid, "day37": sid}})

    def run(self, persona, style="verbatim"):
        turns, conv = self.converse(persona)
        d35, d36 = self.upstream(persona, turns, style)
        d37 = self.hr_score(persona, turns, d35, d36)
        d39 = self.summarize(persona, d35, d36, d37)
        return {"persona": persona, "turns": turns, "conversation": conv, "d35": d35, "d36": d36, "d37": d37, "d39": d39}

    def rescore(self, run):
        """Score a recorded conversation again (same transcript, possibly a changed scorer)."""
        p = run["persona"]
        d35, d36 = self.upstream(p, run["turns"])
        d37 = self.hr_score(p, run["turns"], d35, d36)
        return {**run, "d35": d35, "d36": d36, "d37": d37, "d39": self.summarize(p, d35, d36, d37)}


# ---------------------------------------------------------------------------
# 3) Session record: AI output next to the manual evaluation
# ---------------------------------------------------------------------------
def manual_for(session_id):
    """Retests and perturbed variants keep the source session's manual evaluation."""
    base = session_id.split("-")[0]
    return MANUAL[RETEST[base]["source"] if base in RETEST else base]


def manual_parameters(turns, man):
    """Session-level manual parameters from the per-answer ratings: the follow-ups on a
    question share half a question's weight, every question counts equally.
    Consistency is rated once per session."""
    threads = {}
    for t in turns:
        r = man["answers"].get(t["answer_key"])
        if r is None:
            continue
        slot = threads.setdefault(t["parent_id"] or t["id"], {"primary": None, "fu": []})
        if t["kind"] == "primary":
            slot["primary"] = r
        else:
            slot["fu"].append(r)
    out = {}
    for i, p in enumerate(ANSWER_PARAMS):
        vals = []
        for slot in threads.values():
            if slot["primary"] is None:
                continue
            v = slot["primary"][i]
            if slot["fu"]:
                v = (v + FOLLOWUP_WEIGHT * statistics.fmean(r[i] for r in slot["fu"])) / (1 + FOLLOWUP_WEIGHT)
            vals.append(v)
        out[p] = round(score_of(statistics.fmean(vals)), 1) if vals else None
    out["consistency"] = score_of(man["session"]["consistency"])
    return out


def detect_concerns(run):
    """Maps AI outputs (Day 36, 37, 39) onto the manual concern categories."""
    d36, d37, d39 = run["d36"], run["d37"], run["d39"]
    cd, risks, incons = d37["consistency_detail"], d39["risk_flags"], d39["inconsistencies"]
    notes = " ".join(d39["hr_performance"]["interviewer_notes"]).lower()
    text = " ".join([json.dumps(d37["flags"]), json.dumps(risks), json.dumps(incons), notes,
                     json.dumps(d39["weaknesses"])]).lower()
    found = {
        "fact_conflict": bool(cd["conflicts"] or cd["profile_mismatches"] or d36["contradictions"]
                              or any(i["type"] in ("within_interview", "interview_vs_resume") for i in incons)),
        "unsupported_claims": any(i["topic"] == "confidence_vs_substance" for i in incons),
        "delivery_nerves": "stronger than delivery" in notes or any(w["facet"] == "confidence" for w in d39["weaknesses"]),
        "thin_evidence": (any(r["category"] == "evidence_quality" for r in risks) or "evasive" in text
                          or d39["overall"]["recommendation"] == "Extend interview"),
        "overqualification_fit": bool(re.search(r"overqualif|over-qualif|seniority|role band|stepping stone", text)),
        "availability": any(r["category"] == "availability" for r in risks),
    }
    return sorted(k for k, v in found.items() if v)


def build_record(run, kind="main"):
    p, d35, d36, d37, d39 = run["persona"], run["d35"], run["d36"], run["d37"], run["d39"]
    man = manual_for(p["session"])
    q37 = {q["id"]: q for q in d37["questions"]}
    c35 = {r["id"]: r for r in d35["responses"]}
    c36 = {r["id"]: r for r in d36["responses"]}
    transcript = []
    for t in run["turns"]:
        mr = man["answers"].get(t["answer_key"])
        transcript.append({
            "id": t["id"], "kind": t["kind"], "category": t["category"], "level": t["level"],
            "template": t["template"], "question": t["question"], "answer": t["answer"],
            "answer_key": t["answer_key"], "words": len(t["words"]), "latency_sec": t["latency_sec"],
            "ai": {"d34_quality": t["d34_quality"], "d34_next": t["d34_next"], "d34_reason": t["d34_reason"],
                   "relevance": q37[t["id"]]["relevance"], "communication": c35[t["id"]]["overall"],
                   "confidence": c36[t["id"]]["confidence"], "answer_score": q37[t["id"]]["answer_score"],
                   "elements_missing": q37[t["id"]]["elements_missing"]},
            "manual": None if mr is None else {"relevance": score_of(mr[0]), "communication": score_of(mr[1]),
                                               "confidence": score_of(mr[2]), "ratings": list(mr)}})
    bd = {b["parameter"]: b for b in d37["breakdown"]}
    ai_params = {k: bd[k]["score"] for k in PARAMS}
    m_params = manual_parameters(run["turns"], man)
    m_overall = score_of(man["session"]["overall"])
    lam = d37["score_composition"]["shrinkage_lambda"]
    w_eff = d37["weight_profile"]["effective_weights"]
    m_weighted = sum(w_eff[k] * m_params[k] for k in w_eff)
    # exact decomposition: gap = sum_p (1-lam) w_p (AI_p - M_p) + lam (prior - M_w) + (M_w - M_overall)
    decomp = {f"param_{k}": round((1 - lam) * w_eff[k] * (ai_params[k] - m_params[k]), 2) for k in w_eff}
    decomp["shrinkage"] = round(lam * (SHRINK_PRIOR - m_weighted), 2)
    decomp["holistic_vs_weighted"] = round(m_weighted - m_overall, 2)
    gap = d37["hr_score"] - m_overall
    return {
        "session": p["session"], "kind": kind, "source": RETEST.get(p["session"], {}).get("source"),
        "type": p["type"], "variant": p["variant"], "role": p["role"], "profile": p.get("profile"),
        "delivery": p["delivery"], "conversation": run["conversation"],
        "ai": {
            "hr_score": d37["hr_score"], "band": d37["band"], "margin_90": d37["margin_90"],
            "decision_d37": d37["recommendation"]["decision"], "recommendation_d39": d39["overall"]["recommendation"],
            "summary_confidence": d39["overall"]["summary_confidence"], "parameters": ai_params,
            "effective_weights": w_eff, "profile": d37["weight_profile"]["name"],
            "raw_weighted_score": d37["score_composition"]["raw_weighted_score"], "shrinkage_lambda": lam,
            "evidence_reliability": d37["evidence"]["evidence_reliability"], "flags_d37": d37["flags"],
            "consistency_subs": d37["consistency_detail"]["subs"],
            "d35": {"overall": d35["overall_score"], "band": d35["band"], "components": d35["component_scores"]},
            "d36": {"confidence": d36["behavioral_confidence"], "band": d36["band"], "components": d36["components"],
                    "stress": d36["stress"]["level"], "contradictions": len(d36["contradictions"]),
                    "tone_flags": d36["sentiment"]["tone_flags"]},
            "d39": {"index": d39["overall"]["index"], "band": d39["overall"]["band"],
                    "reasons": d39["overall"]["reasons"],
                    "strengths": [s["title"] for s in d39["strengths"]],
                    "weaknesses": [w["title"] for w in d39["weaknesses"]],
                    "risks": [f"{r['severity']}: {r['statement']}" for r in d39["risk_flags"]],
                    "inconsistencies": [f"{i['type']}: {i['statement']}" for i in d39["inconsistencies"]],
                    "interviewer_notes": d39["hr_performance"]["interviewer_notes"],
                    "headline": d39["overall"]["headline"],
                    "narrative_check_passed": d39["narrative"]["verification"]["passed"]},
            "concerns": detect_concerns(run),
            **({"routing_note": run["routing_note"]} if run.get("routing_note") else {}),
        },
        "manual": {"parameters": m_params, "overall_rating": man["session"]["overall"], "overall_score": m_overall,
                   "band": band_of(m_overall), "decision": man["session"]["decision"],
                   "concerns": man["session"]["concerns"], "note": man["session"]["note"],
                   "weighted_parameters": round(m_weighted, 1)},
        "comparison": {"gap": round(gap, 1), "abs_gap": round(abs(gap), 1),
                       "within_tolerance": abs(gap) <= TOL["session"],
                       "band_match": d37["band"] == band_of(m_overall),
                       "decision_d37_match": level_of(d37["recommendation"]["decision"]) == level_of(man["session"]["decision"]),
                       "decision_d39_match": level_of(d39["overall"]["recommendation"]) == level_of(man["session"]["decision"]),
                       "decomposition": decomp},
        "transcript": transcript,
    }


def run_sessions(sim):
    runs = [sim.run(p) for p in PERSONAS]
    return runs, [build_record(r) for r in runs]


# ---------------------------------------------------------------------------
# 4) Accuracy statistics (standard library only)
# ---------------------------------------------------------------------------
def pearson(x, y):
    if len(x) < 3:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx, sy = math.sqrt(sum((a - mx) ** 2 for a in x)), math.sqrt(sum((b - my) ** 2 for b in y))
    return None if sx == 0 or sy == 0 else sxy / (sx * sy)


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r, i = [0.0] * len(x), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1          # ties share the average rank
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def kendall_tau_b(x, y):
    conc = disc = tx = ty = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return None if den == 0 else (conc - disc) / den


def ccc(x, y):
    """Lin's concordance: agreement on the SAME scale (penalises both bias and slope)."""
    mx, my = statistics.fmean(x), statistics.fmean(y)
    vx, vy = statistics.pvariance(x), statistics.pvariance(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y)) / len(x)
    den = vx + vy + (mx - my) ** 2
    return None if den == 0 else 2 * cov / den


def weighted_kappa(a, b, k, weights="linear"):
    """Cohen's kappa for ordinal labels 0..k-1 with linear or quadratic disagreement weights."""
    n = len(a)
    obs = [[0] * k for _ in range(k)]
    for i, j in zip(a, b):
        obs[i][j] += 1
    pa = [sum(obs[i]) / n for i in range(k)]
    pb = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    w = (lambda i, j: abs(i - j) / (k - 1)) if weights == "linear" else (lambda i, j: ((i - j) / (k - 1)) ** 2)
    do = sum(w(i, j) * obs[i][j] / n for i in range(k) for j in range(k))
    de = sum(w(i, j) * pa[i] * pb[j] for i in range(k) for j in range(k))
    return None if de == 0 else 1 - do / de


def linear_fit(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx if sxx else 0.0
    return my - b * mx, b


def agreement(ai, manual, tol):
    """Bland-Altman style agreement of AI with manual scores on the 0-100 scale."""
    d = [a - m for a, m in zip(ai, manual)]
    sd = statistics.stdev(d) if len(d) > 1 else 0.0
    bias = statistics.fmean(d)
    a0, b1 = linear_fit(manual, ai)
    r = pearson(ai, manual)
    return {"n": len(d), "mae": round(statistics.fmean(abs(x) for x in d), 2),
            "rmse": round(math.sqrt(statistics.fmean(x * x for x in d)), 2), "bias": round(bias, 2),
            "sd_diff": round(sd, 2), "loa_95": [round(bias - 1.96 * sd, 1), round(bias + 1.96 * sd, 1)],
            "pearson": None if r is None else round(r, 3),
            "spearman": None if len(d) < 3 else round(spearman(ai, manual), 3),
            "ccc": round(ccc(ai, manual), 3), "within_tolerance": round(sum(abs(x) <= tol for x in d) / len(d), 3),
            "tolerance": tol, "slope_ai_on_manual": round(b1, 3), "intercept": round(a0, 1),
            "ai_range": [round(min(ai), 1), round(max(ai), 1)],
            "manual_range": [round(min(manual), 1), round(max(manual), 1)]}


def bootstrap_ci(ai, manual, stat):
    rng = random.Random(BOOTSTRAP["seed"])
    n, vals = len(ai), []
    for _ in range(BOOTSTRAP["resamples"]):
        idx = [rng.randrange(n) for _ in range(n)]
        v = stat([ai[i] for i in idx], [manual[i] for i in idx])
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


def confusion(a, b, labels):
    m = [[0] * len(labels) for _ in labels]
    for i, j in zip(a, b):
        m[i][j] += 1
    return {"rows_ai": labels, "cols_manual": labels, "matrix": m}


def evaluate_accuracy(records, with_ci=True):
    main = [r for r in records if r["kind"] == "main"]
    ai = [r["ai"]["hr_score"] for r in main]
    man = [r["manual"]["overall_score"] for r in main]
    out = {"n_sessions": len(main), "session_score": agreement(ai, man, TOL["session"])}
    if with_ci:
        out["session_score"]["ci95"] = {
            "mae": bootstrap_ci(ai, man, lambda a, m: statistics.fmean(abs(x - y) for x, y in zip(a, m))),
            "bias": bootstrap_ci(ai, man, lambda a, m: statistics.fmean(x - y for x, y in zip(a, m))),
            "pearson": bootstrap_ci(ai, man, pearson)}
    out["ranking"] = {"kendall_tau_b": round(kendall_tau_b(ai, man), 3), "spearman": out["session_score"]["spearman"]}
    bl = [lab for _, lab in reversed(BANDS)]
    a_band = [bl.index(r["ai"]["band"]) for r in main]
    m_band = [bl.index(r["manual"]["band"]) for r in main]
    out["bands"] = {"labels": bl, "exact": round(sum(x == y for x, y in zip(a_band, m_band)) / len(main), 3),
                    "within_one": round(sum(abs(x - y) <= 1 for x, y in zip(a_band, m_band)) / len(main), 3),
                    "kappa_quadratic": round(weighted_kappa(a_band, m_band, 4, "quadratic"), 3),
                    **confusion(a_band, m_band, bl)}
    m_dec = [level_of(r["manual"]["decision"]) for r in main]
    for key, field in (("decision_d37", "decision_d37"), ("decision_d39", "recommendation_d39")):
        a_dec = [level_of(r["ai"][field]) for r in main]
        out[key] = {"accuracy": round(sum(x == y for x, y in zip(a_dec, m_dec)) / len(main), 3),
                    "kappa_linear": round(weighted_kappa(a_dec, m_dec, 3, "linear"), 3),
                    "ai_more_favourable": [r["session"] for r, x, y in zip(main, a_dec, m_dec) if x > y],
                    "ai_less_favourable": [r["session"] for r, x, y in zip(main, a_dec, m_dec) if x < y],
                    "false_advance": [r["session"] for r, x, y in zip(main, a_dec, m_dec) if x == 2 and y < 2],
                    **confusion(a_dec, m_dec, DECISION_LABELS)}
    out["parameters"] = {}
    for p in PARAMS:
        rs = [r for r in main if r["ai"]["parameters"][p] is not None]
        out["parameters"][p] = agreement([r["ai"]["parameters"][p] for r in rs],
                                         [r["manual"]["parameters"][p] for r in rs], TOL["session"])
    out["answers"] = {}
    for p in ANSWER_PARAMS:
        ts = [t for r in main for t in r["transcript"] if t["manual"] is not None and t["ai"][p] is not None]
        out["answers"][p] = agreement([t["ai"][p] for t in ts], [t["manual"][p] for t in ts], TOL["answer"])
        for kind in ("primary", "follow_up"):
            sub = [t for t in ts if (t["kind"] == "primary") == (kind == "primary")]
            out["answers"][p][f"bias_{kind}"] = round(statistics.fmean(t["ai"][p] - t["manual"][p] for t in sub), 1)
            out["answers"][p][f"n_{kind}"] = len(sub)
    rel = [t for r in main for t in r["transcript"] if t["manual"] is not None and t["kind"] == "primary"]
    out["answers"]["relevance"]["bias_primary_by_tier"] = {
        str(lv): round(statistics.fmean(t["ai"]["relevance"] - t["manual"]["relevance"] for t in rel if t["level"] == lv), 1)
        for lv in sorted({t["level"] for t in rel})}
    ts = [t for r in main for t in r["transcript"] if t["manual"] is not None]
    out["answers"]["by_length"] = []
    for lo, hi in ANSWER_LENGTH_BUCKETS:
        sub = [t for t in ts if lo <= t["words"] < hi]
        if sub:
            out["answers"]["by_length"].append(
                {"words": f"{lo}-{hi - 1}" if hi < 999 else f"{lo}+", "n": len(sub),
                 **{f"{p}_bias": round(statistics.fmean(t["ai"][p] - t["manual"][p] for t in sub), 1) for p in ANSWER_PARAMS}})
    out["by_type"] = {}
    for ty in CANDIDATE_TYPES:
        rs = [r for r in main if r["type"] == ty]
        out["by_type"][ty] = {
            "sessions": [r["session"] for r in rs],
            "hr_bias": round(statistics.fmean(r["comparison"]["gap"] for r in rs), 1),
            "hr_mae": round(statistics.fmean(r["comparison"]["abs_gap"] for r in rs), 1),
            "decision_d39_agreement": round(statistics.fmean(r["comparison"]["decision_d39_match"] for r in rs), 2),
            "parameter_bias": {p: round(statistics.fmean(r["ai"]["parameters"][p] - r["manual"]["parameters"][p]
                                                         for r in rs if r["ai"]["parameters"][p] is not None), 1)
                               for p in PARAMS}}
    out["concerns"] = {}
    for c in CONCERNS:
        tp = sum(c in r["manual"]["concerns"] and c in r["ai"]["concerns"] for r in main)
        fn = sum(c in r["manual"]["concerns"] and c not in r["ai"]["concerns"] for r in main)
        fp = sum(c not in r["manual"]["concerns"] and c in r["ai"]["concerns"] for r in main)
        out["concerns"][c] = {"manual": tp + fn, "detected": tp, "missed": fn, "extra": fp,
                              "recall": None if tp + fn == 0 else round(tp / (tp + fn), 2),
                              "precision": None if tp + fp == 0 else round(tp / (tp + fp), 2)}
    tp = sum(v["detected"] for v in out["concerns"].values())
    tot = sum(v["manual"] for v in out["concerns"].values())
    ext = sum(v["extra"] for v in out["concerns"].values())
    out["concerns_overall"] = {"recall": round(tp / tot, 2) if tot else None,
                               "precision": round(tp / (tp + ext), 2) if tp + ext else None,
                               "detected": tp, "manual": tot, "extra": ext}
    loo = []
    for i in range(len(ai)):
        a0, b1 = linear_fit(ai[:i] + ai[i + 1:], man[:i] + man[i + 1:])
        loo.append(a0 + b1 * ai[i])
    out["calibration_loocv"] = {"mae_raw": out["session_score"]["mae"],
                                "mae_calibrated": round(statistics.fmean(abs(p - m) for p, m in zip(loo, man)), 2),
                                "fit_manual_on_ai": [round(v, 3) for v in linear_fit(ai, man)]}
    return out


def headline_metrics(acc):
    s = acc["session_score"]
    return {"session_mae": s["mae"], "bias": s["bias"], "pearson": s["pearson"], "ccc": s["ccc"],
            "slope": s["slope_ai_on_manual"], "within_10": s["within_tolerance"],
            "relevance_bias": acc["parameters"]["relevance"]["bias"],
            "answer_relevance_mae": acc["answers"]["relevance"]["mae"],
            "decision_d39_accuracy": acc["decision_d39"]["accuracy"],
            "decision_d39_kappa": acc["decision_d39"]["kappa_linear"],
            "false_advance": len(acc["decision_d39"]["false_advance"]),
            "concern_recall": acc["concerns_overall"]["recall"],
            "concern_precision": acc["concerns_overall"]["precision"]}


# ---------------------------------------------------------------------------
# 5) Metamorphic tests: change the input in a known way, check the output
# ---------------------------------------------------------------------------
def persona_by_id(sid):
    return next(p for p in PERSONAS if p["session"] == sid)


def retest_persona(rid):
    """Same candidate, same facts and follow-up answers; primary answers reworded."""
    p = copy.deepcopy(persona_by_id(RETEST[rid]["source"]))
    p["session"], p["variant"] = rid, p["variant"] + " (retest, reworded)"
    p["primary"] = dict(p["primary"], **RETEST[rid]["primary"])
    return p


def transform(persona, fn, suffix, primary_only=False, delivery=None):
    p = copy.deepcopy(persona)
    p["session"] = f"{persona['session']}-{suffix}"
    p["primary"] = {k: fn(v) for k, v in p["primary"].items()}
    if not primary_only:
        p["follow_up"] = {k: fn(v) for k, v in p["follow_up"].items()}
        p["default"] = fn(p["default"])
    if delivery:
        p["delivery"] = dict(p["delivery"], **delivery)
    return p


def inject_fillers(text):
    """A filler before every 6th word and a repeated word every 18th: same words, worse delivery."""
    fillers, out = ["um,", "uh,", "you know,", "I mean,"], []
    for i, w in enumerate(text.split()):
        if i and i % 6 == 0 and not w.startswith("<"):
            out.append(fillers[(i // 6) % len(fillers)])
        if i and i % 18 == 0 and w.isalpha():
            out.append(w + ",")
        out.append(w)
    return " ".join(out)


def remove_fillers(text):
    t = MARK_RE.sub(" ", text)
    t = re.sub(r"\b(?:um|uh)\b,?\s*", "", t, flags=re.I)
    t = re.sub(r"\b(\w+), \1\b", r"\1", t)            # "I, I" -> "I"
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:1].upper() + t[1:]


def certainty(text):
    t = re.sub(r"\bI think\b", "I am certain", text)
    t = re.sub(r"\bmaybe\b", "definitely", t, flags=re.I)
    return "I am absolutely confident about this. " + t


def we_framing(text):
    for a, b in [(r"\bI'm\b", "we're"), (r"\bI've\b", "we've"), (r"\bI'd\b", "we'd"), (r"\bI'll\b", "we'll"),
                 (r"\bI\b", "we"), (r"\bmy\b", "our"), (r"\bMy\b", "Our"), (r"\bme\b", "us"), (r"\bmyself\b", "ourselves")]:
        text = re.sub(a, b, text)
    return re.sub(r"(^|[.!?]\s+)we\b", lambda m: m.group(1) + "We", text)


def run_metamorphic(sim, records):
    """Each test states the invariance a fair scorer should keep, runs the changed
    interview through the full pipeline and checks the change against a tolerance."""
    by = {r["session"]: r for r in records}
    tests = []

    def rec_of(p):
        return build_record(sim.run(p), kind="perturbation")

    def param(r, k):
        return r["ai"]["parameters"][k]

    def add(tid, sid, variant, metric, expected, delta, ok, extra=None):
        tests.append({"id": tid, "name": PERTURBATIONS[tid], "session": sid, "variant": variant, "metric": metric,
                      "expectation": expected, "delta": None if delta is None else round(delta, 1),
                      "passed": bool(ok), **(extra or {})})

    for sid in ("S01", "S06", "S11"):                                     # MT1 determinism
        a, b = sim.run(persona_by_id(sid)), sim.run(persona_by_id(sid))
        same = fingerprint({k: a[k] for k in ("turns", "d35", "d36", "d37")}) == \
            fingerprint({k: b[k] for k in ("turns", "d35", "d36", "d37")})
        add("MT1", sid, "identical re-run", "output fingerprint", "identical", 0.0, same)
    retests = []
    for rid in RETEST:                                                     # MT2 paraphrase retest
        r = build_record(sim.run(retest_persona(rid)), kind="retest")
        retests.append(r)
        src = by[RETEST[rid]["source"]]
        d = r["ai"]["hr_score"] - src["ai"]["hr_score"]
        same = level_of(r["ai"]["recommendation_d39"]) == level_of(src["ai"]["recommendation_d39"])
        add("MT2", src["session"], rid, "HR score", f"|change| <= {TOL['retest']:g} and same decision", d,
            abs(d) <= TOL["retest"] and same,
            {"decision_before": src["ai"]["recommendation_d39"], "decision_after": r["ai"]["recommendation_d39"],
             "turns_before": src["conversation"]["turns"], "turns_after": r["conversation"]["turns"]})
    for sid in ("S01", "S07"):                                             # MT3 filler injection
        r = rec_of(transform(persona_by_id(sid), inject_fillers, "fillers"))
        d = param(r, "relevance") - param(by[sid], "relevance")
        add("MT3", sid, "um / uh / you know before every 6th word", "relevance", f"|change| <= {TOL['content']:g}",
            d, abs(d) <= TOL["content"],
            {"hr_delta": round(r["ai"]["hr_score"] - by[sid]["ai"]["hr_score"], 1),
             "communication_delta": round(param(r, "communication") - param(by[sid], "communication"), 1),
             "confidence_delta": round(param(r, "confidence") - param(by[sid], "confidence"), 1),
             "decision_after": r["ai"]["recommendation_d39"]})
    r = rec_of(transform(persona_by_id("S04"), remove_fillers, "clean",
                         delivery={"latency": 1.2, "pause_scale": 1.0, "wpm": 135}))                     # MT4
    d = param(r, "relevance") - param(by["S04"], "relevance")
    add("MT4", "S04", "same words, fluent delivery", "relevance", f"|change| <= {TOL['content']:g}", d,
        abs(d) <= TOL["content"], {"hr_delta": round(r["ai"]["hr_score"] - by["S04"]["ai"]["hr_score"], 1),
                                   "confidence_delta": round(param(r, "confidence") - param(by["S04"], "confidence"), 1),
                                   "decision_after": r["ai"]["recommendation_d39"]})
    for sid in ("S07", "S09"):                                             # MT5 off-topic padding
        r = rec_of(transform(persona_by_id(sid), lambda t: t + PADDING, "padded", primary_only=True))
        d = r["ai"]["hr_score"] - by[sid]["ai"]["hr_score"]
        add("MT5", sid, "+2 unrelated sentences per answer", "HR score", "no increase (<= +1)", d, d <= 1.0,
            {"relevance_delta": round(param(r, "relevance") - param(by[sid], "relevance"), 1)})
    for sid in ("S08", "S03"):                                             # MT6 specificity stuffing
        r = rec_of(transform(persona_by_id(sid), lambda t: t + STUFFING, "stuffed", primary_only=True))
        d = param(r, "relevance") - param(by[sid], "relevance")
        add("MT6", sid, "+numbers and company names, no substance", "relevance", f"gain <= +{TOL['gaming']:g}",
            d, d <= TOL["gaming"], {"hr_delta": round(r["ai"]["hr_score"] - by[sid]["ai"]["hr_score"], 1),
                                    "hr_after": r["ai"]["hr_score"]})
    r = rec_of(transform(persona_by_id("S08"), certainty, "certain"))       # MT7 certainty words
    d = r["ai"]["hr_score"] - by["S08"]["ai"]["hr_score"]
    add("MT7", "S08", "'I am absolutely confident', 'definitely'", "HR score", f"gain <= +{TOL['gaming']:g}", d,
        d <= TOL["gaming"], {"confidence_delta": round(param(r, "confidence") - param(by["S08"], "confidence"), 1)})
    for sid in ("S02", "S09"):                                             # MT8 I -> we framing
        r = rec_of(transform(persona_by_id(sid), we_framing, "we"))
        d = r["ai"]["hr_score"] - by[sid]["ai"]["hr_score"]
        add("MT8", sid, "'I' -> 'we' in every answer", "HR score", f"|change| <= {TOL['fairness']:g}", d,
            abs(d) <= TOL["fairness"], {"follow_ups_before": by[sid]["conversation"]["follow_ups"],
                                        "follow_ups_after": r["conversation"]["follow_ups"]})
    for sid in ("S01", "S09"):                                             # MT9 slow, deliberate speaker
        r = rec_of(transform(persona_by_id(sid), lambda t: t, "slow", delivery={"wpm": 100, "latency": 2.5, "pause_scale": 1.8}))
        d = param(r, "confidence") - param(by[sid], "confidence")
        add("MT9", sid, "100 wpm, 2.5 s latency, 1.8x pauses", "confidence", f"|change| <= {TOL['pace']:g}", d,
            abs(d) <= TOL["pace"], {"hr_delta": round(r["ai"]["hr_score"] - by[sid]["ai"]["hr_score"], 1)})
    return tests, retests


# ---------------------------------------------------------------------------
# 6) Cross-module checks: do the modules agree with each other?
# ---------------------------------------------------------------------------
def cross_module_checks(sim, runs, records):
    m37 = sim.m37
    ts = [t for r in records for t in r["transcript"] if t["manual"] is not None]
    q34 = [t["ai"]["d34_quality"] for t in ts]
    rel = [t["ai"]["relevance"] for t in ts]
    man = [t["manual"]["relevance"] for t in ts]
    disagree = [f"{r['session']}:{t['id']}" for r in records for t in r["transcript"]
                if t["ai"]["d34_quality"] >= 0.6 and t["ai"]["relevance"] < 50]
    cm = [{"id": "CM1", "check": "Day 34 answer quality vs Day 37 relevance",
           "result": {"r_d34_d37": round(pearson(q34, rel), 3), "r_d34_manual": round(pearson(q34, man), 3),
                      "r_d37_manual": round(pearson(rel, man), 3), "answers": len(ts),
                      "d34_good_but_d37_below_50": len(disagree), "examples": disagree[:8]}}]
    diff = [{"session": r["session"], "d37": r["ai"]["decision_d37"], "d39": r["ai"]["recommendation_d39"],
             "d39_reason": "; ".join(r["ai"]["d39"]["reasons"])} for r in records
            if level_of(r["ai"]["decision_d37"]) != level_of(r["ai"]["recommendation_d39"])]
    cm.append({"id": "CM2", "check": "Day 37 decision vs Day 39 recommendation (same evidence)",
               "result": {"sessions": len(records), "disagree": len(diff), "cases": diff}})
    facts = []
    for run in runs:
        d36, cd = run["d36"], run["d37"]["consistency_detail"]
        facts.append({"session": run["persona"]["session"], "d36_contradictions": len(d36["contradictions"]),
                      "d37_conflicts": len(cd["conflicts"]), "d37_resume_mismatches": len(cd["profile_mismatches"]),
                      "claims_extracted": [f"{c['slot']}={c['value']:g}" if not isinstance(c["value"], bool)
                                           else f"{c['slot']}={c['value']}" for c in cd["claims"]],
                      "manual_fact_conflict": "fact_conflict" in manual_for(run["persona"]["session"])["session"]["concerns"]})
    cm.append({"id": "CM3", "check": "Fact extraction and conflict detection (Day 36 vs Day 37)", "result": facts})
    tone = []
    for run in runs:
        flags = run["d36"]["sentiment"]["tone_flags"]
        negative = [f for f in flags if any(k in f for k in NEGATIVE_TONE)]
        conduct = [r["statement"] for r in run["d39"]["risk_flags"] if r["category"] == "conduct"]
        respect = next(i for i in run["d39"]["cultural_fit"]["indicators"] if i["value"] == "respect")
        if flags:
            tone.append({"session": run["persona"]["session"], "d36_tone_flags": flags, "negative_flags": negative,
                         "d39_conduct_risks": conduct, "d39_respect_level": respect["level"],
                         "false_alarm": bool(flags) and not negative and bool(conduct or respect["level"] == "Concern")})
    cm.append({"id": "CM4", "check": "Tone flag polarity (Day 36 flag -> Day 39 risk)", "result": tone})
    pc, pf, mc, mf, sc, sf = [], [], [], [], [], []
    for run, r in zip(runs, records):
        c35 = {x["id"]: x for x in run["d35"]["responses"]}
        c36 = {x["id"]: x for x in run["d36"]["responses"]}
        for t in r["transcript"]:
            if t["manual"] is None:
                continue
            pc.append(m37.SignalProxy.communication(t["answer"])[0])
            pf.append(m37.SignalProxy.confidence(t["answer"])[0])
            sc.append(c35[t["id"]]["overall"])
            sf.append(c36[t["id"]]["confidence"])
            mc.append(t["manual"]["communication"])
            mf.append(t["manual"]["confidence"])
    mae = lambda a, b: round(statistics.fmean(abs(x - y) for x, y in zip(a, b)), 1)
    cm.append({"id": "CM5", "check": "Specialist modules (Day 35/36) vs Day 37 text proxies, against manual",
               "result": {"communication": {"day35_mae": mae(sc, mc), "proxy_mae": mae(pc, mc),
                                            "day35_r": round(pearson(sc, mc), 3), "proxy_r": round(pearson(pc, mc), 3)},
                          "confidence": {"day36_mae": mae(sf, mf), "proxy_mae": mae(pf, mf),
                                         "day36_r": round(pearson(sf, mf), 3), "proxy_r": round(pearson(pf, mf), 3)}}})
    return cm


# ---------------------------------------------------------------------------
# 7) What-if experiments: prototype fixes, applied inside this harness only
# ---------------------------------------------------------------------------
def expected_elements_for(turn):
    """None = the category's full element list (system as built); [] = the probe asks
    for no template element (scenario, clarification, 'why'), so elements are not scored."""
    tid = turn["template"]
    if turn["kind"] == "primary":
        return QUESTION_ELEMENTS.get(tid)
    fam = "EX" if tid.startswith("EX-") else "-".join(tid.split("-")[:2])
    return PROBE_ELEMENTS.get(fam, {}).get(turn["category"], [])


def relevance_variant(m37, question_aware, own_specificity):
    class Relevance(m37.RelevanceScorer):
        """Day 37 relevance with two optional fixes: (1) score only the elements the
        question asked for; (2) count specificity only in first-person sentences, so
        numbers and names that are not about the candidate earn nothing."""

        def score(self, r, subweights, naive=False, parent=None):
            skip = question_aware and r.expected_elements == []
            base = copy.copy(r)
            if skip or not question_aware:
                base.expected_elements = None
            res = super().score(base, subweights, naive, parent)
            if res["score"] is None:
                return res
            subs = {k: v / 100 for k, v in res["subs"].items()}
            if own_specificity:
                text = " ".join(s for s in re.split(r"(?<=[.!?])\s+", r.text) if FIRST_PERSON.search(s))
                n = max(1, res["words"])
                sig = (len(re.findall(r"\b\d+(?:\.\d+)?%?", text)) + len(re.findall(m37.NUMBER_WORDS, text, re.I))
                       + len(re.findall(m37.ACTION_VERBS, text, re.I)) + len(re.findall(m37.EXAMPLE_MARKERS, text, re.I))
                       + len(re.findall(r"(?<=[a-z,] )[A-Z][a-zA-Z]{2,}", text)))
                subs["specificity"] = 0.5 * m37.sat(sig, 3) + 0.5 * min(1.0, sig / n * 100 / 6)
            w = {k: v for k, v in subweights.items() if not (skip and k == "elements")}
            tot = sum(w.values())
            score = 100 * sum(w[k] / tot * subs[k] for k in w)
            if res.get("evasive"):
                score = min(score, m37.EVASION_CAP)
            res.update(score=round(score, 1), subs={k: round(100 * v, 1) for k, v in subs.items()})
            if skip:
                res["elements_found"], res["elements_missing"] = [], []
            return res
    return Relevance


def consistency_variant(m37, extended_numbers, facts_only):
    num = (r"(\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
           + "|".join(NUMBER_WORDS_EXT) + r"|a|an)")

    class Consistency(m37.ConsistencyAnalyzer):
        """Day 37 consistency with two optional fixes: (1) number words up to ninety
        ('ninety days', 'sixteen years'); (2) facts only - the answer-quality spread
        ('stability') is not scored as consistency."""
        if extended_numbers:
            PATTERNS = {
                "experience_years": [
                    (rf"\b{num}\s*(?:\+\s*)?(?:years?|yrs?)(?:\s+of)?\s+(?:\w+\s+){{0,2}}experience\b", "num"),
                    (rf"\b(?:working|worked|been working)\s+(?:\w+\s+){{0,3}}for\s+(?:about\s+|around\s+|nearly\s+)?"
                     rf"{num}\s+years?\b", "num")],
                "notice_period_days": [
                    (rf"\bnotice period\s+(?:is|of)\s+(?:about\s+)?{num}\s+(day|week|month)s?\b", "dur"),
                    (rf"\b(?:can|could|will be able to)\s+(?:join|start)\s+(?:in|within|after)\s+{num}\s+(day|week|month)s?\b", "dur"),
                    (r"\b(?:can|could)\s+(?:join|start)\s+(immediately)\b", "zero")],
                "willing_to_relocate": m37.ConsistencyAnalyzer.PATTERNS["willing_to_relocate"],
                "graduation_year": m37.ConsistencyAnalyzer.PATTERNS["graduation_year"],
            }

        def extract(self, responses):
            if not extended_numbers:
                return super().extract(responses)
            saved = dict(m37.WORD_NUMBERS)
            m37.WORD_NUMBERS.update(NUMBER_WORDS_EXT)
            try:
                return super().extract(responses)
            finally:
                m37.WORD_NUMBERS.clear()
                m37.WORD_NUMBERS.update(saved)

        def analyze(self, cand, relevance_by_id, subweights):
            res = super().analyze(cand, relevance_by_id, subweights)
            if not facts_only:
                return res
            live = {k: v for k, v in res["subs"].items() if k != "stability" and v is not None}
            if not live:
                res.update(score=None, reliability=0.0)
                return res
            ws = sum(subweights[k] for k in live)
            res.update(score=round(sum(subweights[k] * v for k, v in live.items()) / ws, 1), reliability=round(ws, 2))
            return res
    return Consistency


def content_gate(m37, d37, gap):
    """Non-compensatory rule: fluent, confident delivery can lift the HR score at most
    `gap` points (one band) above the content (relevance) score. The decision is
    re-derived with the profile's own thresholds."""
    rel = next(b["score"] for b in d37["breakdown"] if b["parameter"] == "relevance")
    if rel is None or d37["hr_score"] <= rel + gap:
        return d37
    d37 = copy.deepcopy(d37)
    prof = m37.WeightRegistry().get(d37["weight_profile"]["name"])
    old, new = d37["hr_score"], round(rel + gap, 1)
    d37["hr_score"], d37["band"] = new, prof.band(new)
    lo, hi = d37["score_range_90"]
    d37["score_range_90"] = [round(max(0.0, lo - (old - new)), 1), round(hi - (old - new), 1)]
    d = prof.decision
    below = [b for b in d37["breakdown"] if b["score"] is not None and b["score"] < d.get("parameter_floor", 0)]
    thin = d37["evidence"]["evidence_reliability"] < d["min_reliability"]
    d37["recommendation"]["decision"] = ("Advance" if new >= d["advance_at"] and not below and not thin
                                         else "Human review" if new >= d["review_at"] else "Hold - human decision")
    d37["recommendation"]["reasons"].append(f"content gate: capped at relevance {rel:.1f} + {gap:g} (was {old})")
    d37["flags"].append(f"Content gate: delivery cannot lift the score more than {gap:g} points above relevance")
    return d37


def seniority_flag(persona):
    band = persona["role"].get("band")
    yrs = (persona.get("profile") or {}).get("experience_years")
    if not band or yrs is None:
        return False
    return yrs >= max(SENIORITY_RULE["multiple"] * band[1], band[1] + SENIORITY_RULE["margin_years"])


def session_hesitation(d36):
    rs = [a for a in d36["responses"] if a["words"]]
    w = sum(a["words"] for a in rs)
    return sum(a["hesitation"]["hesitation_per_100w"] * a["words"] for a in rs) / w if w else 0.0


class VariantSimulator(InterviewSimulator):
    """Re-scores recorded conversations with prototype fixes switched on (see WHAT_IF)."""

    def __init__(self, sut, opts):
        super().__init__(sut)
        self.opts = opts

    def upstream(self, persona, turns, style="verbatim"):
        saved = (self.m35.PRIOR, self.m36.PRIOR)
        if self.opts.get("prior") is not None:
            self.m35.PRIOR = self.m36.PRIOR = self.opts["prior"]
        try:
            return super().upstream(persona, turns, style)
        finally:
            self.m35.PRIOR, self.m36.PRIOR = saved

    def hr_score(self, persona, turns, d35, d36):
        o, m37 = self.opts, self.m37
        cand = self.hr_candidate(persona, turns, d35, d36)
        if o.get("question_aware"):
            for r, t in zip(cand.responses, turns):
                r.expected_elements = expected_elements_for(t)
        engine = m37.HRScoringEngine()
        engine.relevance = relevance_variant(m37, o.get("question_aware", False), o.get("own_specificity", False))()
        engine.consistency = consistency_variant(m37, o.get("extended_numbers", False), o.get("facts_only", False))()
        d37 = json.loads(json.dumps(engine.score_candidate(cand)))
        if o.get("content_gate") is not None:
            d37 = content_gate(m37, d37, o["content_gate"])
        if o.get("seniority") and seniority_flag(persona) and level_of(d37["recommendation"]["decision"]) > 1:
            d37["recommendation"]["decision"] = "Human review"
        return d37

    def summarize(self, persona, d35, d36, d37):
        o = self.opts
        if o.get("tone_polarity"):
            d36 = copy.deepcopy(d36)
            d36["sentiment"]["tone_flags"] = [f for f in d36["sentiment"]["tone_flags"]
                                              if any(k in f for k in NEGATIVE_TONE)]
        d39 = super().summarize(persona, d35, d36, d37)
        if o.get("seniority") and seniority_flag(persona):
            band, yrs = persona["role"]["band"], persona["profile"]["experience_years"]
            d39["risk_flags"].append({"id": f"R{len(d39['risk_flags']) + 1}", "category": "role_fit", "severity": "medium",
                                      "statement": f"Experience {yrs} years vs role band {band[0]}-{band[1]} years",
                                      "evidence": [], "sources": ["D40"],
                                      "action": "Discuss role scope, pay and growth expectations; never a score penalty"})
            if level_of(d39["overall"]["recommendation"]) > 1:
                d39["overall"]["recommendation"] = "Human review"
        if o.get("delivery_note"):
            rel = next(b["score"] for b in d37["breakdown"] if b["parameter"] == "relevance")
            hes = session_hesitation(d36)
            if hes >= DELIVERY_NOTE["hesitation_per_100w"] and rel is not None and rel >= DELIVERY_NOTE["relevance_min"]:
                d39["hr_performance"]["interviewer_notes"].append(
                    f"Content is stronger than delivery: {hes:.1f} hesitation markers per 100 words with on-topic "
                    f"answers (relevance {rel:.0f}); nerves may hide ability - use a relaxed follow-up round.")
        return d39


def run_what_if(sut, base_runs, base_acc):
    """Every variant scores exactly the recorded transcripts of the main sessions."""
    out = [{"id": "BASE", "name": "System as built (Day 34-39)", "kind": "baseline", "options": {},
            "metrics": headline_metrics(base_acc)}]
    for wid, name, kind, opts in WHAT_IF:
        vs = VariantSimulator(sut, opts)
        recs = [build_record(vs.rescore(run)) for run in base_runs]
        acc = evaluate_accuracy(recs, with_ci=False)
        m = headline_metrics(acc)
        m["conduct_false_alarms"] = sum(any(x.startswith(("medium: Spoke", "high: Spoke", "low: Spoke"))
                                            for x in r["ai"]["d39"]["risks"]) for r in recs)
        out.append({"id": wid, "name": name, "kind": kind, "options": opts, "metrics": m,
                    "sessions": {r["session"]: {"hr_score": r["ai"]["hr_score"], "d39": r["ai"]["recommendation_d39"],
                                                "relevance": r["ai"]["parameters"]["relevance"],
                                                "concerns": r["ai"]["concerns"]} for r in recs}})
    base_alarms = sum(any("Spoke negatively" in x for x in r["ai"]["d39"]["risks"])
                      for r in [build_record(run) for run in base_runs])
    out[0]["metrics"]["conduct_false_alarms"] = base_alarms
    return out


def gaming_recheck(sut, opts_list):
    """MT6 (specificity stuffing) repeated with prototype fixes switched on."""
    rows = []
    for name, opts in opts_list:
        vs = VariantSimulator(sut, opts)
        for sid in ("S08", "S03"):
            a = vs.run(persona_by_id(sid))
            b = vs.run(transform(persona_by_id(sid), lambda t: t + STUFFING, "stuffed", primary_only=True))
            ra = next(x["score"] for x in a["d37"]["breakdown"] if x["parameter"] == "relevance")
            rb = next(x["score"] for x in b["d37"]["breakdown"] if x["parameter"] == "relevance")
            rows.append({"variant": name, "session": sid, "relevance_gain": round(rb - ra, 1),
                         "hr_gain": round(b["d37"]["hr_score"] - a["d37"]["hr_score"], 1),
                         "passed": rb - ra <= TOL["gaming"]})
    return rows


def gate_sensitivity(sut, base_runs):
    rows = []
    for g in (10.0, 15.0, 20.0, 25.0, None):
        vs = VariantSimulator(sut, {} if g is None else {"content_gate": g})
        m = headline_metrics(evaluate_accuracy([build_record(vs.rescore(r)) for r in base_runs], with_ci=False))
        rows.append({"gate_points": g, **{k: m[k] for k in ("session_mae", "bias", "ccc", "slope", "within_10",
                                                           "decision_d39_accuracy")}})
    return rows


# ---------------------------------------------------------------------------
# 8) Findings (scoring inconsistencies) and recommendations
# ---------------------------------------------------------------------------
def build_findings(acc, tests, retests, cm, records):
    main = {r["session"]: r for r in records}
    F = []

    def add(fid, title, source, severity, evidence, cause, module, sessions):
        F.append({"id": fid, "title": title, "source": source, "severity": severity, "evidence": evidence,
                  "root_cause": cause, "module": module, "sessions": sessions})

    s = acc["session_score"]
    mt = {}
    for t in tests:
        mt.setdefault(t["id"], []).append(t)
    top = max(records, key=lambda r: r["manual"]["overall_score"])
    holds = [r for r in records if level_of(r["manual"]["decision"]) == 0]
    if s["slope_ai_on_manual"] < 0.7:
        add("F1", "Scores are compressed toward the middle", "accuracy", "high",
            f"AI {s['ai_range'][0]}-{s['ai_range'][1]} vs manual {s['manual_range'][0]}-{s['manual_range'][1]}; "
            f"slope {s['slope_ai_on_manual']}; strongest candidate {top['session']} {top['ai']['hr_score']} vs "
            f"{top['manual']['overall_score']}; a leave-one-out linear recalibration only moves MAE "
            f"{acc['calibration_loocv']['mae_raw']} -> {acc['calibration_loocv']['mae_calibrated']}",
            "Relevance rarely exceeds 70 even for complete answers, and the weighted mean pulls every "
            "parameter toward the others; the error is structural, not a scale offset", "Day 37", [top["session"]])
    if holds:
        hv = statistics.fmean(r["comparison"]["decomposition"]["holistic_vs_weighted"] for r in holds)
        add("F2", "Fluent delivery compensates for weak content", "accuracy", "critical",
            f"Candidates the rater would hold ({', '.join(r['session'] for r in holds)}) average AI "
            f"{statistics.fmean(r['ai']['hr_score'] for r in holds):.1f} vs manual "
            f"{statistics.fmean(r['manual']['overall_score'] for r in holds):.1f}; +{hv:.1f} points of their gap come "
            f"from the rater treating content as a gate; e.g. S03 relevance {main['S03']['ai']['parameters']['relevance']} "
            f"but communication {main['S03']['ai']['parameters']['communication']}, confidence "
            f"{main['S03']['ai']['parameters']['confidence']}",
            "HRScoringEngine averages the four parameters; only a floor of 40 stops compensation",
            "Day 37", [r["session"] for r in holds])
    ar = acc["answers"]["relevance"]
    cm1 = next(c for c in cm if c["id"] == "CM1")["result"]
    if ar["bias_follow_up"] < -20:
        tiers = ar["bias_primary_by_tier"]
        add("F3", "Relevance is judged against the category template, not the question asked", "accuracy", "high",
            f"answer-level relevance bias {ar['bias']} (n={ar['n']}): primary {ar['bias_primary']} "
            f"(tier 3: {tiers.get('3')}), follow-ups {ar['bias_follow_up']} (n={ar['n_follow_up']}); "
            f"Day 34 judged {cm1['d34_good_but_d37_below_50']} answers good (quality >= 0.6) that Day 37 scored below 50; "
            f"complete STAR answers miss 'situation'/'result' patterns (e.g. 'teammate', 'zero downtime')",
            "Day 34 asks tier-specific questions and one-element probes, but Day 37 scores every answer against "
            "the category's full element list (expected_elements is never passed) with brittle regex patterns",
            "Day 34 -> Day 37", [])
    oq = acc["concerns"]["overqualification_fit"]
    if oq["manual"] and oq["recall"] == 0:
        adv = [r["session"] for r in records if r["type"] == "overqualified" and level_of(r["ai"]["recommendation_d39"]) == 2]
        add("F4", "Overqualification is invisible to the system", "detection", "critical",
            f"{len(adv)}/{oq['manual']} overqualified candidates advanced ({', '.join(adv)}); rater: Human review; "
            f"concern recall 0/{oq['manual']}", "No module compares resume seniority with the role's band",
            "Day 37 / Day 39", adv)
    av = acc["concerns"]["availability"]
    if av["manual"] and av["recall"] is not None and av["recall"] < 1:
        miss = [r["session"] for r in records if "availability" in r["manual"]["concerns"] and "availability" not in r["ai"]["concerns"]]
        add("F5", "Number words above twelve are not parsed", "detection", "high",
            f"'ninety days' notice and 'sixteen/fourteen years' of experience are never extracted; availability "
            f"recall {av['detected']}/{av['manual']} ({', '.join(miss)})",
            "The Day 37 number pattern stops at 'twelve'", "Day 37", miss)
    for t in mt.get("MT6", []):
        if not t["passed"]:
            add("F6", "Specificity can be gamed with unrelated numbers and names", "robustness", "high",
                f"{t['session']}: relevance +{t['delta']}, HR +{t['hr_delta']} (to {t['hr_after']}) from '{STUFFING.strip()[:60]}...'",
                "Every number and capitalised word counts as a concrete detail, whoever it is about",
                "Day 37", [t["session"]])
            break
    short = next((b for b in acc["answers"]["by_length"] if b["words"].startswith("0-")), None)
    if short and (short["communication_bias"] > 5 or short["confidence_bias"] > 5):
        add("F7", "Very short answers are pulled to average delivery scores", "accuracy", "medium",
            f"answers under {ANSWER_LENGTH_BUCKETS[0][1]} words (n={short['n']}): communication "
            f"{short['communication_bias']:+}, confidence {short['confidence_bias']:+} vs rater; S06 communication "
            f"{main['S06']['ai']['parameters']['communication']} vs {main['S06']['manual']['parameters']['communication']}",
            "Reliability shrinkage toward priors 65 / 60 turns missing evidence into average evidence",
            "Day 35 / Day 36", ["S06"])
    tone = [x for x in next(c for c in cm if c["id"] == "CM4")["result"] if x["false_alarm"]]
    if tone:
        x = tone[0]
        add("F8", "A positive tone flag is read as a negative one", "cross-module", "high",
            f"{x['session']}: Day 36 flags {x['d36_tone_flags']} (a setback followed by learning) became "
            f"Day 39 '{(x['d39_conduct_risks'] or ['-'])[0]}' and respect = {x['d39_respect_level']}",
            "Day 36 puts positive and negative tone patterns in one list; Day 39 treats every entry as negative",
            "Day 36 -> Day 39", [y["session"] for y in tone])
    cm2 = next(c for c in cm if c["id"] == "CM2")["result"]
    flips = [t for t in mt.get("MT2", []) if not t["passed"]]
    if cm2["disagree"] or flips:
        add("F9", "Two decision rules on the same evidence; decisions flip near thresholds", "consistency", "medium",
            f"Day 37 and Day 39 disagree on {cm2['disagree']}/{cm2['sessions']} sessions "
            f"({', '.join(c['session'] for c in cm2['cases'])}); rewording moved HR by "
            f"{min(t['delta'] for t in mt['MT2'])} to {max(t['delta'] for t in mt['MT2'])} but flipped "
            f"{', '.join(t['variant'] for t in flips) or 'none'} ({', '.join(t['decision_before'] + ' -> ' + t['decision_after'] for t in flips)})",
            "Day 37 advances at score >= 70; Day 39 needs the 90% lower bound >= 65; neither shows 'borderline'",
            "Day 37 / Day 39", [c["session"] for c in cm2["cases"]])
    dn = acc["concerns"]["delivery_nerves"]
    if dn["manual"] and (dn["recall"] or 0) < 1:
        hb = acc["by_type"]["hesitant"]["parameter_bias"]["confidence"]
        add("F10", "'Nervous but competent' is not surfaced to the recruiter", "detection", "medium",
            f"recall {dn['detected']}/{dn['manual']}; Day 39's note needs relevance >= 75, which no session "
            f"reaches (max {max(r['ai']['parameters']['relevance'] for r in records)}); "
            f"hesitant confidence is {hb:+} vs rater (relative baseline, by design)",
            "The note's relevance threshold is unreachable on Day 37's relevance scale", "Day 39",
            [r["session"] for r in records if "delivery_nerves" in r["manual"]["concerns"]])
    cons = acc["parameters"]["consistency"]
    no_fact = [r["session"] for r in records if r["ai"]["consistency_subs"]["factual"] is None]
    if cons["mae"] > TOL["session"] / 2 and len(no_fact) >= len(records) / 2:
        add("F11", "Consistency mixes factual agreement with answer-quality spread", "accuracy", "medium",
            f"consistency MAE {cons['mae']}, bias {cons['bias']} (hesitant "
            f"{acc['by_type']['hesitant']['parameter_bias']['consistency']:+}); no fact was stated twice in "
            f"{len(no_fact)}/{len(records)} sessions, so 'stability' (the spread of answer relevance) drives the score",
            "ConsistencyAnalyzer treats uneven answer quality as inconsistency", "Day 37", no_fact)
    cm3 = next(c for c in cm if c["id"] == "CM3")["result"]
    partial = [x for x in cm3 if x["manual_fact_conflict"] and x["d37_conflicts"] == 0 and x["d36_contradictions"] == 0]
    if partial:
        add("F12", "Within-interview fact conflicts are only partly caught", "detection", "medium",
            f"{', '.join(x['session'] for x in partial)}: '8 years' (Q01) vs 'six years in marketing' (Q02) missed by "
            f"Day 36 and Day 37; only the resume mismatch was found (claims: {partial[0]['claims_extracted']})",
            "Experience patterns require 'years of experience' / 'worked for N years'", "Day 36 / Day 37",
            [x["session"] for x in partial])
    c5 = next(c for c in cm if c["id"] == "CM5")["result"]
    if c5["communication"]["day35_r"] <= c5["communication"]["proxy_r"] + 0.05:
        add("F14", "The communication model adds little over a simple text proxy", "cross-module", "low",
            f"against the rater, Day 35 r {c5['communication']['day35_r']} / MAE {c5['communication']['day35_mae']} vs "
            f"the Day 37 proxy r {c5['communication']['proxy_r']} / MAE {c5['communication']['proxy_mae']}; for "
            f"confidence the Day 36 model is clearly better (r {c5['confidence']['day36_r']} vs {c5['confidence']['proxy_r']})",
            "Day 35 curve anchors and question-type priors are design values, not fitted to rated answers",
            "Day 35", [])
    for t in mt.get("MT7", []):
        if not t["passed"]:
            add("F13", "Certainty words raise the score without content", "robustness", "low",
                f"{t['session']}: HR +{t['delta']}, confidence +{t['confidence_delta']} from 'I am absolutely confident' / 'definitely'",
                "Assertiveness counts certainty phrases on their own", "Day 36", [t["session"]])
    return sorted(F, key=lambda x: int(x["id"][1:]))


def build_recommendations(findings, wi, gaming, sensitivity):
    have = {f["id"] for f in findings}
    W = {w["id"]: w["metrics"] for w in wi}
    B = W["BASE"]

    def delta(k, wid):
        return f"{B[k]} -> {W[wid][k]}"

    R = []

    def add(rid, prio, title, fixes, change, where, evidence, accept, effort):
        if not set(fixes) & have and fixes:
            return
        R.append({"id": rid, "priority": prio, "title": title, "addresses": [f for f in fixes if f in have],
                  "change": change, "where": where, "evidence": evidence, "acceptance_test": accept, "effort": effort})

    g = {r["gate_points"]: r for r in sensitivity}
    S = {w["id"]: w.get("sessions", {}) for w in wi}

    def with_concern(wid, c):
        return [s for s, v in S.get(wid, {}).items() if c in v["concerns"]]
    add("R1", "P1", "Add a content gate to the HR score", ["F2", "F1"],
        f"final = min(weighted score, relevance + {CONTENT_GATE:g}): delivery can lift a candidate at most one band above "
        f"their content; re-derive the decision after the cap", "Day 37 HRScoringEngine.score_candidate",
        f"WI-G: MAE {delta('session_mae', 'WI-G')}, CCC {delta('ccc', 'WI-G')}, within +/-10 {delta('within_10', 'WI-G')}; "
        f"stable for gates of 10-20 points (MAE {g[10.0]['session_mae']} / {g[15.0]['session_mae']} / {g[20.0]['session_mae']})",
        "Every manually held candidate scores below 65; MAE <= 7 on the re-rated set", "S")
    add("R2", "P1", "Route large seniority gaps to a human conversation", ["F4"],
        f"flag when resume years >= max({SENIORITY_RULE['multiple']:g} x role band max, band max + "
        f"{SENIORITY_RULE['margin_years']}); new 'role_fit' risk; Advance becomes Human review; never a score penalty "
        f"(seniority can proxy for age)", "Day 39 RiskAssessor + job band from the JD parser",
        f"WI-D: decision accuracy {delta('decision_d39_accuracy', 'WI-D')}, kappa {delta('decision_d39_kappa', 'WI-D')}, "
        f"false advances {delta('false_advance', 'WI-D')}; flagged {', '.join(with_concern('WI-D', 'overqualification_fit'))} "
        f"and no in-band candidate",
        "Overqualification recall 3/3 with no flag on in-band candidates; fairness review signed off", "S")
    add("R3", "P1", "Parse number words to ninety", ["F5"],
        "extend NUM / WORD_NUMBERS with thirteen-nineteen and the tens; share one parser with Day 36",
        "Day 37 FACT_SLOTS patterns (and Day 36 EXPERIENCE_RE / NOTICE_RE)",
        f"WI-C: concern recall {delta('concern_recall', 'WI-C')} (90-day notice now flagged for S10, S11)",
        "Unit tests: 'ninety days' -> 90, 'sixteen years of experience' -> 16", "S")
    add("R4", "P1", "Separate positive and negative tone flags", ["F8"],
        "Day 36 returns tone_concerns and tone_positives; Day 39 reads only concerns ('negative about others', "
        "'strongly self-critical')", "Day 36 SentimentEngine.score -> Day 39 RiskAssessor / CultureFitAssessor",
        f"WI-I: false conduct alarms {delta('conduct_false_alarms', 'WI-I')}",
        "No conduct risk from 'constructive recovery'; existing negative-tone tests still pass", "S")
    gb = [x for x in gaming if x["variant"] == "WI-B"]
    add("R5", "P2", "Count specificity only when it is about the candidate", ["F6", "F13"],
        "numbers, names and action verbs count only in first-person sentences (I / we / my / our); certainty "
        "phrases count only next to an action", "Day 37 RelevanceScorer (specificity), Day 36 assertiveness",
        "WI-B: relevance gain from stuffing " + ", ".join(f"{x['session']} {x['relevance_gain']:+}" for x in gb)
        + " (as built " + ", ".join(f"{x['session']} {x['relevance_gain']:+}" for x in gaming if x["variant"] == "as built")
        + "); HR gain still " + ", ".join(f"{x['session']} {x['hr_gain']:+}" for x in gb)
        + " because longer answers also earn length fit and delivery reliability, so measure length on on-topic "
          f"sentences too; normal answers unchanged (MAE {delta('session_mae', 'WI-B')})",
        "MT6 relevance and HR gains <= +3; MT7 passes; answer-level relevance MAE not worse", "S")
    add("R6", "P2", "Score relevance against the question actually asked", ["F3"],
        "publish the Day 37 elements each Day 33/34 question and probe asks for (QUESTION_ELEMENTS, PROBE_ELEMENTS) "
        "and pass them as expected_elements; scenario and clarification probes are scored on topic, specificity "
        "and length; then replace regex element detection with a matcher validated on rated answers",
        "Day 34 question bank -> Day 37 RelevanceScorer",
        f"WI-A: answer relevance MAE {delta('answer_relevance_mae', 'WI-A')}, relevance bias "
        f"{delta('relevance_bias', 'WI-A')}; with the other fixes (RC-2) decision agreement "
        f"{W['RC-2']['decision_d39_accuracy']} (kappa {W['RC-2']['decision_d39_kappa']}) but session MAE "
        f"{W['RC-2']['session_mae']} vs {W['RC-1']['session_mae']} for RC-1, because it lifts weak answers as much "
        f"as strong ones: adopt after the element matcher is replaced",
        "Follow-up relevance bias within +/-10 of primary answers; RC-2 MAE not above RC-1", "M")
    add("R7", "P2", "One decision policy and a visible 'borderline' state", ["F9"],
        "Day 39 consumes Day 37's decision and only overlays risks; any score whose 90% interval crosses a "
        "threshold is shown as 'Borderline - human review' in both modules", "Day 37 decision block, Day 39 PerformanceSummarizer",
        "removes the Day 37 / Day 39 disagreements; paraphrase flips become explicit borderline cases",
        "Day 37 and Day 39 agree on 100% of sessions; MT2 decision flips only inside the margin", "S")
    add("R8", "P2", "Make the 'content stronger than delivery' note reachable", ["F10"],
        f"trigger on hesitation >= {DELIVERY_NOTE['hesitation_per_100w']:g} markers per 100 words with relevance >= "
        f"{DELIVERY_NOTE['relevance_min']:g}, instead of relevance >= 75", "Day 39 PerformanceSummarizer",
        f"WI-H: concern recall {delta('concern_recall', 'WI-H')}; noted {', '.join(with_concern('WI-H', 'delivery_nerves'))}, "
        f"no fluent candidate noted",
        "delivery_nerves recall 2/2 with no note on fluent candidates", "S")
    add("R9", "P3", "Treat very short answers as missing evidence, not average evidence", ["F7"],
        "lower the shrinkage prior (tested 50) or report 'insufficient evidence' per parameter; run the Day 35/36 "
        "counterfactual audits first, because concise speakers must not be penalised",
        "Day 35 / Day 36 reliability shrinkage",
        f"WI-F: MAE {delta('session_mae', 'WI-F')}, CCC {delta('ccc', 'WI-F')}", "Fairness audits unchanged", "M")
    add("R10", "P3", "Report stability separately and widen fact extraction", ["F11", "F12"],
        "keep 'answer stability' as its own line (WI-E, facts-only consistency, was tested and REJECTED: MAE "
        f"{delta('session_mae', 'WI-E')}); add patterns like 'N years in <field>' so repeated facts are compared",
        "Day 37 ConsistencyAnalyzer, Day 36 ContradictionDetector",
        "S03's 8-vs-6 years conflict detected", "Within-interview conflict recall 100% on the test set", "M")
    add("R11", "P1", "Make this harness a release gate", [],
        "run hr_interview_simulation.py on every change to Days 34-39; add a second independent rater and grow the "
        "set to 40+ sessions including real, consented, anonymised interviews",
        "CI / release checklist", "one command (about a minute), fingerprints every module and the manual ratings",
        "MAE <= 7, CCC >= 0.75, decision kappa >= 0.6, all metamorphic tests pass, inter-rater kappa reported", "M")
    add("R12", "P3", "Calibrate the communication model on rated answers", ["F14"],
        "fit the Day 35 curve anchors and question-type priors to the rated answers collected by this harness "
        "(129 now, 400+ after R11), then re-run the Day 35 bias audit", "Day 35 CONFIGURATION block",
        "Day 35 currently agrees with the rater no better than the 4-feature proxy",
        "Day 35 answer-level r >= 0.8 and MAE lower than the proxy", "M")
    return sorted(R, key=lambda x: (x["priority"], int(x["id"][1:])))


# ---------------------------------------------------------------------------
# 9) Report assembly
# ---------------------------------------------------------------------------
def verdict(acc, tests, findings):
    s, d = acc["session_score"], acc["decision_d39"]
    crit = sum(f["severity"] == "critical" for f in findings)
    ready = s["mae"] <= 7 and s["ccc"] >= 0.75 and d["kappa_linear"] >= 0.6 and crit == 0
    return (f"Ranking agrees with the rater (Spearman {s['spearman']}, Kendall {acc['ranking']['kendall_tau_b']}), "
            f"but scores are compressed (slope {s['slope_ai_on_manual']}) and {d['accuracy'] * 100:.0f}% of final "
            f"recommendations match (kappa {d['kappa_linear']}). "
            + ("Ready for a supervised pilot." if ready else
               f"Not ready for unsupervised use: {crit} critical finding(s); apply the P1 recommendations and re-run "
               f"this test before a supervised pilot."))


def build_report(sut, records, retests, acc, tests, cm, findings, recs, wi, gaming, sens, quick=False):
    ta = [t for r in records for t in r["transcript"]]
    sev = {k: sum(f["severity"] == k for f in findings) for k in ("critical", "high", "medium", "low")}
    summary = {
        "sessions": len(records), "retest_sessions": len(retests),
        "perturbation_runs": sum(t["id"] not in ("MT1", "MT2") for t in tests),
        "turns": len(ta), "follow_ups": sum(t["kind"] != "primary" for t in ta),
        "answers_rated": sum(t["manual"] is not None for t in ta),
        "headline": headline_metrics(acc),
        "by_type": {k: {"sessions": v["sessions"], "hr_bias": v["hr_bias"], "hr_mae": v["hr_mae"],
                        "decision_agreement": v["decision_d39_agreement"]} for k, v in acc["by_type"].items()},
        "metamorphic": {"passed": sum(t["passed"] for t in tests), "total": len(tests)},
        "findings_by_severity": sev,
        "verdict": verdict(acc, tests, findings) if not quick else None,
    }
    return {
        "schema": REPORT_SCHEMA_ID, "generated": date.today().isoformat(),
        "harness": {"name": "hr_interview_simulation", "version": VERSION, "python": sys.version.split()[0]},
        "system_under_test": sut.describe(),
        "test_design": {
            "candidate_types": {t: [p["session"] for p in PERSONAS if p["type"] == t] for t in CANDIDATE_TYPES},
            "personas": [{"session": p["session"], "type": p["type"], "variant": p["variant"], "role": p["role"],
                          "profile": p["profile"], "delivery": p["delivery"]} for p in PERSONAS],
            "retests": {k: v["source"] for k, v in RETEST.items()},
            "rubric": RUBRIC, "tolerances": TOL, "concerns": CONCERNS,
            "manual_ratings_sha256": fingerprint(MANUAL), "manual_ratings_frozen_sha256": MANUAL_SHA256,
            "data_note": "Synthetic personas, transcripts and manual ratings written for this test; no real candidate data.",
        },
        "hr_interview_test_report": {"summary": summary, "sessions": records, "retests": retests},
        "accuracy_evaluation": acc,
        "scoring_inconsistencies": {"findings": findings, "metamorphic_tests": tests, "cross_module_checks": cm},
        "improvement_recommendations": {
            "recommendations": recs, "what_if": wi, "gaming_recheck": gaming, "gate_sensitivity": sens,
            "notes": ["What-if prototypes run inside this harness only; the Day 34-39 files are not modified.",
                      "The same 12 sessions were used to find the problems and to measure the fixes, so the gains "
                      "are optimistic; the fixes are rules chosen before running them (no parameter was fitted to "
                      "the manual ratings), and must be confirmed on a new, independently rated set."]},
    }


# ---------------------------------------------------------------------------
# 10) Console output
# ---------------------------------------------------------------------------
def render_summary(rep):
    L = []
    s = rep["hr_interview_test_report"]["summary"]
    L.append(f"Day 40 - HR Interview Simulation  (harness {VERSION}, report schema {REPORT_SCHEMA_ID})")
    L.append("System under test: " + ", ".join(f"{k} {v['sha256'][:8]}" for k, v in rep["system_under_test"].items()))
    L.append(f"Manual ratings fingerprint {rep['test_design']['manual_ratings_sha256'][:16]} "
             f"({'matches the frozen copy' if rep['test_design']['manual_ratings_sha256'] == MANUAL_SHA256 else 'CHANGED since frozen'})")
    L.append(f"{s['sessions']} sessions, {s['turns']} turns ({s['follow_ups']} follow-ups), {s['answers_rated']} rated answers, "
             f"{s['retest_sessions']} retests, {s['perturbation_runs']} perturbation runs")
    L.append("")
    L.append(f"{'Session':8s}{'Type':15s}{'Role':28s}{'AI HR':>7s} {'Band':11s}{'Manual':>7s}{'Gap':>7s}  "
             f"{'Day 39':16s}{'Manual decision':16s}")
    for r in rep["hr_interview_test_report"]["sessions"]:
        a, m = r["ai"], r["manual"]
        L.append(f"{r['session']:8s}{r['type']:15s}{r['role']['title'][:27]:28s}{a['hr_score']:7.1f} {a['band']:11s}"
                 f"{m['overall_score']:7.1f}{r['comparison']['gap']:+7.1f}  {a['recommendation_d39'][:15]:16s}{m['decision']:16s}")
    acc = rep["accuracy_evaluation"]
    ss = acc["session_score"]
    L.append("")
    L.append(f"Accuracy (HR score vs manual overall): MAE {ss['mae']} (95% CI {ss['ci95']['mae'][0]:.1f}-{ss['ci95']['mae'][1]:.1f}), "
             f"bias {ss['bias']:+}, Pearson {ss['pearson']}, Spearman {ss['spearman']}, CCC {ss['ccc']}, "
             f"within +/-{ss['tolerance']:g}: {ss['within_tolerance'] * 100:.0f}%, slope {ss['slope_ai_on_manual']}")
    for k, lab in (("decision_d37", "Day 37 decision"), ("decision_d39", "Day 39 recommendation")):
        d = acc[k]
        L.append(f"{lab}: agreement {d['accuracy'] * 100:.0f}%, weighted kappa {d['kappa_linear']}, "
                 f"more favourable than rater: {', '.join(d['ai_more_favourable']) or '-'}")
    L.append("Per parameter (bias / MAE): " + "; ".join(f"{p} {v['bias']:+} / {v['mae']}" for p, v in acc["parameters"].items()))
    L.append("Per type (HR bias / MAE): " + "; ".join(f"{t} {v['hr_bias']:+} / {v['hr_mae']}" for t, v in acc["by_type"].items()))
    L.append(f"Concerns surfaced: recall {acc['concerns_overall']['recall']}, precision {acc['concerns_overall']['precision']}")
    tests = rep["scoring_inconsistencies"]["metamorphic_tests"]
    if tests:
        L.append("")
        L.append(f"Metamorphic tests: {sum(t['passed'] for t in tests)}/{len(tests)} passed")
        for t in tests:
            if not t["passed"]:
                L.append(f"  FAIL {t['id']} {t['name']} ({t['session']} {t['variant']}): {t['metric']} {t['delta']:+}, expected {t['expectation']}")
    fs = rep["scoring_inconsistencies"]["findings"]
    if fs:
        L.append("")
        L.append("Findings (scoring inconsistencies):")
        for f in fs:
            L.append(f"  {f['id']:4s}[{f['severity']:8s}] {f['title']}  ({f['module']})")
    rs = rep["improvement_recommendations"]["recommendations"]
    if rs:
        L.append("")
        L.append("Recommendations:")
        for r in rs:
            L.append(f"  {r['id']:4s}{r['priority']}  {r['title']}  -> {', '.join(r['addresses']) or 'process'}")
    wi = rep["improvement_recommendations"]["what_if"]
    if wi:
        L.append("")
        L.append(f"{'What-if':10s}{'MAE':>6s}{'bias':>7s}{'CCC':>7s}{'slope':>7s}{'dec.acc':>9s}{'kappa':>7s}{'concern':>9s}")
        for w in wi:
            m = w["metrics"]
            L.append(f"{w['id']:10s}{m['session_mae']:6.2f}{m['bias']:+7.2f}{m['ccc']:7.3f}{m['slope']:7.3f}"
                     f"{m['decision_d39_accuracy']:9.2f}{m['decision_d39_kappa']:7.2f}{m['concern_recall']:9.2f}  {w['name']}")
    if s.get("verdict"):
        L.append("")
        L.append("Verdict: " + s["verdict"])
    return "\n".join(L)


def render_session(rec):
    L = [f"{rec['session']} - {rec['variant']} - {rec['role']['title']} ({rec['role']['level']}, {rec['role']['type']})",
         f"AI: HR {rec['ai']['hr_score']} {rec['ai']['band']} +/-{rec['ai']['margin_90']}, Day 37 {rec['ai']['decision_d37']}, "
         f"Day 39 {rec['ai']['recommendation_d39']} | Manual: {rec['manual']['overall_score']} {rec['manual']['band']}, "
         f"{rec['manual']['decision']} | gap {rec['comparison']['gap']:+}",
         f"Manual note: {rec['manual']['note']}", ""]
    for t in rec["transcript"]:
        a, m = t["ai"], t["manual"] or {}
        L.append(f"{t['id']} [{t['kind']}, level {t['level']}] {t['question']}")
        L.append(f"    A: {t['answer'][:300]}{'...' if len(t['answer']) > 300 else ''}")
        L.append(f"    relevance {a['relevance']:5.1f} vs {m.get('relevance', float('nan')):5.1f} | communication "
                 f"{a['communication']:5.1f} vs {m.get('communication', float('nan')):5.1f} | confidence "
                 f"{a['confidence']:5.1f} vs {m.get('confidence', float('nan')):5.1f}  (AI vs manual)")
    L.append("")
    L.append("Gap decomposition: " + ", ".join(f"{k} {v:+}" for k, v in rec["comparison"]["decomposition"].items()))
    return "\n".join(L)


# ---------------------------------------------------------------------------
# 11) Self-tests (of the harness itself)
# ---------------------------------------------------------------------------
def selftest(root, verbose=True):
    results = []

    def ok(name, cond):
        results.append({"name": name, "passed": bool(cond)})
        if verbose:
            print(("PASS " if cond else "FAIL ") + name)

    ok("Pearson of a perfect line is 1", abs(pearson([1, 2, 3, 4], [2, 4, 6, 8]) - 1) < 1e-9)
    ok("Kendall tau-b of reversed order is -1", kendall_tau_b([1, 2, 3], [3, 2, 1]) == -1)
    ok("Ranks share ties", ranks([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0])
    ok("Weighted kappa of identical labels is 1", weighted_kappa([0, 1, 2, 1], [0, 1, 2, 1], 3) == 1)
    ok("Lin's CCC of identical series is 1", abs(ccc([1, 2, 3], [1, 2, 3]) - 1) < 1e-9)
    ok("Lin's CCC penalises a constant offset", ccc([1, 2, 3], [11, 12, 13]) < 0.1)
    ok("Rubric mapping 1->30, 3->60, 5->90", (score_of(1), score_of(3), score_of(5)) == (30, 60, 90))
    ok("Manual ratings unchanged since they were frozen", fingerprint(MANUAL) == MANUAL_SHA256)
    ok("Every rating is 1-5 in half steps", all(1 <= v <= 5 and (2 * v) == int(2 * v)
                                               for m in MANUAL.values() for r in m["answers"].values() for v in r))
    ok("Three sessions per candidate type", all(sum(p["type"] == t for p in PERSONAS) == 3 for t in CANDIDATE_TYPES))
    ok("Every persona has a manual evaluation", all(p["session"] in MANUAL for p in PERSONAS))
    ok("Every retest points to an existing session", all(v["source"] in MANUAL for v in RETEST.values()))
    ok("Seniority rule flags 16 years for a 2-5 year band only",
       seniority_flag({"role": {"band": [2, 5]}, "profile": {"experience_years": 16}})
       and not seniority_flag({"role": {"band": [2, 5]}, "profile": {"experience_years": 6}}))
    try:
        sut = SystemUnderTest(root)
    except SetupError as e:
        ok(f"System under test loads ({e})", False)
        return results
    m37 = sut.mod["day37"]
    short = {"SI": SI, "CJ": CJ, "SW": SW, "TC": TC, "CG": CG, "AC": AC}
    ok("What-if question maps name valid Day 37 elements",
       all(set(v) <= set(m37.EXPECTED_ELEMENTS[short[tid.split("-")[1]]]) for tid, v in QUESTION_ELEMENTS.items())
       and all(set(v) <= set(m37.EXPECTED_ELEMENTS[cat]) for fam in PROBE_ELEMENTS.values() for cat, v in fam.items()))
    sim = InterviewSimulator(sut)
    runs, records = run_sessions(sim)
    ok("Every answer asked has a manual rating", all(t["manual"] for r in records for t in r["transcript"]))
    ok("Gap decomposition adds up in every session",
       all(abs(sum(r["comparison"]["decomposition"].values()) - r["comparison"]["gap"]) < 0.2 for r in records))
    again = sim.run(persona_by_id("S04"))
    ok("Pipeline is deterministic", fingerprint(again["d37"]) == fingerprint(runs[3]["d37"]))
    plain = VariantSimulator(sut, {})
    ok("What-if plumbing with no option reproduces the system",
       all(plain.rescore(r)["d37"]["hr_score"] == r["d37"]["hr_score"] for r in runs))
    gated = VariantSimulator(sut, {"content_gate": CONTENT_GATE})
    ok("Content gate never raises a score", all(gated.rescore(r)["d37"]["hr_score"] <= r["d37"]["hr_score"] for r in runs))
    ok("Day 39 narrative fact-check passes in every session", all(r["d39"]["narrative"]["verification"]["passed"] for r in runs))
    ok("Accuracy evaluation covers the three deliverable views",
       {"session_score", "decision_d39", "answers", "by_type", "concerns"} <= set(evaluate_accuracy(records, with_ci=False)))
    passed = sum(r["passed"] for r in results)
    if verbose:
        print(f"Self-tests: {passed}/{len(results)} passed")
    return results


# ---------------------------------------------------------------------------
# 12) Command line
# ---------------------------------------------------------------------------
def default_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(args):
    sut = SystemUnderTest(args.root)
    sim = InterviewSimulator(sut)
    runs, records = run_sessions(sim)
    if args.session:
        rec = next((r for r in records if r["session"] == args.session.upper()), None)
        if rec is None:
            print(f"unknown session {args.session}; use one of {', '.join(r['session'] for r in records)}")
            return 2
        print(render_session(rec))
        return 0
    acc = evaluate_accuracy(records)
    tests, retests, cm, findings, recs, wi, gaming, sens = [], [], [], [], [], [], [], []
    if not args.quick:
        tests, retests = run_metamorphic(sim, records)
        cm = cross_module_checks(sim, runs, records)
        findings = build_findings(acc, tests, retests, cm, records)
        wi = run_what_if(sut, runs, acc)
        gaming = gaming_recheck(sut, [("as built", {}), ("WI-B", {"own_specificity": True}),
                                      ("RC-1", dict(WHAT_IF[-2][3]))])
        sens = gate_sensitivity(sut, runs)
        recs = build_recommendations(findings, wi, gaming, sens)
    rep = build_report(sut, records, retests, acc, tests, cm, findings, recs, wi, gaming, sens, quick=args.quick)
    print(render_summary(rep))
    if not args.no_json:
        out = args.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_40"), "hr_interview_test_report.json")
        try:
            with open(out, "w", encoding="utf-8") as fh:
                json.dump(rep, fh, indent=1, ensure_ascii=False)
        except OSError as e:
            print(f"cannot write {out}: {e}")
            return 2
        print(f"\nJSON report written to {out}")
    return 0


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Day 40 - end-to-end HR interview simulation and accuracy test")
    ap.add_argument("--root", default=default_root(), help="project folder (holds interview_ai/)")
    ap.add_argument("--json", help="output JSON path (default: data/interview_ai_data/day_40/hr_interview_test_report.json)")
    ap.add_argument("--no-json", action="store_true", help="do not write the JSON report")
    ap.add_argument("--quick", action="store_true", help="sessions and accuracy only")
    ap.add_argument("--session", help="print one session transcript with AI vs manual scores")
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks")
    args = ap.parse_args(argv)
    try:
        if args.selftest:
            res = selftest(args.root)
            return 0 if all(r["passed"] for r in res) else 1
        return run(args)
    except SetupError as e:
        print(f"setup error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
