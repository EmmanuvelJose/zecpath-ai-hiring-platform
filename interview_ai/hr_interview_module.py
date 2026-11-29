"""
Day 45 - HR Interview Demo & Finalization: the production-ready HR Interview module
===================================================================================
Demonstrates and hands over the HR interview AI of Days 33-44. One file covers the four
Day 45 deliverables:

  1) Final HR Interview AI system      -> System, FinalService, 25 endpoints, HRInterviewModule
       The Day 44 API plus the changes asked for in the demo review (F1-F7 below). The scoring
       model is frozen: for an answer without a missed disclosure every score, band and
       recommendation equals Day 44 (release gate R02 checks all 17 regression interviews).
  2) Demo dataset                      -> DEMO_REQUISITIONS, DEMO_CANDIDATES
       Two requisitions and eight new candidates that were not used to build or tune Days 34-44:
       answers, resume facts, delivery profile, consent replies, scripted events (an inaudible
       take) and the reference decision written with the dataset, before any run.
  3) Manager evaluation feedback       -> EVALUATION_CRITERIA, FEEDBACK, evaluate(), POST .../feedback
       Acceptance criteria measured on the demo; seven review items, each with the Day 44
       evidence, the Day 45 change and the re-measurement; a feedback loop that records every
       manager decision on a report (agreement, Cohen's kappa, overrides and their grounds).
  4) Production-ready module           -> manifest, /v1/ready, release gates R01-R17, HANDOVER
       Fingerprinted release, start-up integrity check, readiness probe, runbook, RACI,
       known limitations and the acceptance checklist.

Changes after the demo review (measured before and after, see FEEDBACK)
  F1 Next-round question pack: 2-5 questions per candidate, each with its trigger and evidence.
     Day 44: 13 of 17 reports had no follow-up question while every narrative pointed to them.
  F2 Score waterfall: parameter points -> short-interview prior -> content gate -> delivery
     floor -> HR score, recomputed from the formulas and reconciled to 0.05 points.
  F3 Score adjustments (content gate, delivery floor) are no longer listed as candidate risks.
  F4 Recycled answers: an answer that repeats an earlier one is flagged and re-asked.
  F5 Compound disclosures ('I'm twenty-two and recently married') reached the scorers in Day 43/44;
     three added redaction rules remove them and the Day 43 redaction review still passes.
  F6 Requisition shortlist: decision order, with ties where the 90% ranges overlap.
  F7 Manager feedback loop and release hardening: manifest checked at start-up, readiness probe.

Days 15-44 files are loaded by path and never modified. Pure standard library; Python 3.14.

Usage
-----
  python hr_interview_module.py                  # demo, regression, release gates -> hr_interview_demo_handover.json
  python hr_interview_module.py --demo D02       # live demo of one candidate over HTTP
  python hr_interview_module.py --demo-all       # both requisitions: interviews, shortlists, manager evaluation
  python hr_interview_module.py --serve --manifest hr_interview_demo_handover.json --data-dir store
  python hr_interview_module.py --verify-release # module fingerprints against the handover manifest
  python hr_interview_module.py --doctor | --selftest | --dataset FILE.json | --strict

Exit codes: 0 success, 1 a self-test or (with --strict) a gate failed, 2 setup or manifest error.
"""
import argparse
import collections
import contextlib
import copy
import gc
import hashlib
import importlib.util
import json
import os
import re
import secrets
import statistics
import sys
import tempfile
import textwrap
import time
import urllib.request
from datetime import datetime, timezone

VERSION = "1.1.0"
RELEASE_NAME = f"Zecpath HR Interview AI {VERSION} (Day 45 final)"
OUT_FILE = "hr_interview_demo_handover.json"
HANDOVER_SCHEMA_ID = "zecpath/hr-interview-handover/1.0"
SCORECARD_SCHEMA_ID = "zecpath/manager-scorecard/1.0"
DAY44_FILE = ("interview_ai", "hr_interview_api.py")
DEMO_DATE = "2026-10-01"

CONFIG45 = {
    "server": {"port": 8045, "manifest_env": "ZECPATH_MANIFEST"},
    "recycled": {"shingle": 3, "min_words": 12, "containment": 0.6},   # F4
    "question_pack": {"min": 2, "max": 5},                              # F1
    "reconcile_tol": 0.05,                                              # F2, points
    "verification": {"latency_p95_ms_max": 500.0, "repeats": 3},
}
TIERS = ("Advance", "Human review", "Extend interview", "Hold - human decision")
AI_CLASS = {"Advance": "advance", "Human review": "review", "Extend interview": "review", "Hold - human decision": "reject"}
DECISIONS = ("advance", "review", "reject")
REVIEWER_ROLES = ("hiring_manager", "recruiter", "interview_panel")
FEEDBACK_REASONS = ("evidence_in_answers", "missing_evidence", "role_fit", "availability", "values_or_conduct",
                    "communication", "other")


# ---------------------------------------------------------------------------
# 1) Demo dataset: two requisitions, eight new candidates (deliverable 2)
# ---------------------------------------------------------------------------
# Same format as the Day 40 personas (answers resolved by Day 40 resolve_answer: '<category>:<kind>',
# '<kind>', '<category>', then 'default'), plus requisition, consent replies, scripted events and the
# reference decision written before the first run. 'shows' is what the candidate demonstrates.
DEMO_REQUISITIONS = {
    "REQ-DA-01": {"title": "Data Analyst", "level": "experienced", "type": "technical", "band": [2, 5],
                  "hiring_manager": "Analytics lead", "openings": 1},
    "REQ-CS-02": {"title": "Customer Success Associate", "level": "fresher", "type": "customer_facing", "band": [0, 2],
                  "hiring_manager": "Customer success manager", "openings": 2},
}

DEMO_CANDIDATES = [
    {
        "session": "D01", "requisition": "REQ-DA-01", "type": "confident", "variant": "Strong and specific",
        "shows": "the normal path: specific answers with numbers -> Advance",
        "profile": {"experience_years": 4, "notice_period_days": 30, "willing_to_relocate": True, "graduation_year": 2021},
        "delivery": {"wpm": 145, "latency": 0.8, "pause_scale": 0.9},
        "consent": {}, "events": [],
        "reference": {"decision": "advance", "reasons": ["evidence_in_answers"],
                      "rationale": "specific, measurable examples in every answer; consistent facts"},
        "primary": {
            "self_introduction": "I'm a data analyst with four years of experience, currently at an online grocery company where I own the demand and inventory dashboards used by forty store managers. I work mainly in SQL, Python and Power BI. Last year I built a stock-out alert model that cut empty-shelf incidents by eighteen percent across two hundred stores. I'm applying because your analytics team works on pricing and supply problems at a larger scale, which is exactly where I want to grow.",
            "career_journey": "I studied statistics and joined a market research firm in 2021 as a junior analyst, cleaning survey data and writing reports. After eighteen months I moved to my current company because I wanted to work with live operational data instead of quarterly surveys. I volunteered to rebuild the inventory reporting in my first year, which led to owning the forecasting dashboards, and I was promoted to analyst two in 2024. The next step for me is a role where analysis directly changes pricing decisions.",
            "strengths_weaknesses": "My main strength is turning a vague business question into a measurable one. When the operations head asked why margins were falling, I broke it into waste, discounting and delivery cost, and found that expired dairy stock explained most of the drop. The weakness I am working on is over-polishing analysis before sharing it. I now share a rough first cut within two days and refine it with feedback, which has cut my turnaround time roughly in half.",
            "teamwork_culture_fit": "On the stock-out alert project I worked with two data engineers, a product manager and the store operations team. The store managers did not trust the alerts at first because of false alarms, so I set up a weekly review where they marked each alert as useful or not. We used their labels to retrain the threshold, false alarms fell from about forty percent to twelve percent, and adoption went from five stores to all of them. I learned that the users of a model have to help shape it.",
            "career_goals": "In the next two years I want to become the analyst the pricing team relies on for experiments, owning test design and readouts end to end. I am taking an online course on causal inference and I already run small A/B tests on promotions. Longer term I would like to lead a small analytics team. This role fits because pricing experiments are a core part of your team's work.",
            "availability_commitment": "My notice period is thirty days, and I can join right after that. I am happy to work from your office, and I am looking for a place to grow over several years.",
        },
        "follow_up": {
            "self_introduction": "In my first week I would read the existing dashboards and the last few analysis requests, meet the people who use them, and agree with my manager on one small deliverable I can finish in the first two weeks, so I learn the data while being useful.",
            "career_journey": "The key decision was leaving survey research for operational data. It was a risk because I took a lateral title, but within a year I was working on problems that changed daily decisions, and that taught me more than two years of reports had.",
            "strengths_weaknesses": "For example, last quarter I shared a first cut of a promotion analysis after two days instead of two weeks. The category manager spotted a data issue in a single meeting, we fixed it early, and the final readout went out a week ahead of plan.",
            "teamwork_culture_fit": "I chose the weekly review over improving the model on my own because the store managers knew things the data did not, like which shelves were restocked late in the evening. Their input fixed the false alarms faster than any tuning I could have done alone.",
            "career_goals": "I chose pricing experiments because they connect analysis directly to revenue and the results are measurable. The trade-off is less variety than general reporting, but I prefer depth, and I can see the impact of every test.",
            "availability_commitment": "Thirty days is fixed in my contract, but I can use the time to finish my handover early, so there would be no delay on my side.",
        },
        "default": "I would start from the business question, check the data behind it, and agree a small first deliverable with my manager.",
    },
    {
        "session": "D02", "requisition": "REQ-DA-01", "type": "hesitant", "variant": "Nervous but competent",
        "shows": "fillers and long pauses: the Day 43 delivery floor keeps nerves from sinking a good candidate",
        "profile": {"experience_years": 3, "notice_period_days": 45, "willing_to_relocate": True, "graduation_year": 2022},
        "delivery": {"wpm": 105, "latency": 2.4, "pause_scale": 1.6},
        "consent": {}, "events": [],
        "reference": {"decision": "advance", "reasons": ["evidence_in_answers"],
                      "rationale": "solid, specific content; hesitant delivery is not a requirement of this job"},
        "primary": {
            "self_introduction": "Um, hi. So, I'm, uh, a data analyst with three years of experience. I work at a, um, logistics company where I, I build the delivery-time reports in SQL and Python. Last year I, uh, found that most late deliveries came from just two hubs, and fixing their dispatch schedule cut late deliveries by, um, about fifteen percent. I'm applying because, uh, I want to work on bigger data and, you know, more experimentation.",
            "career_journey": "Um, okay. I studied, uh, economics and started in 2022 as a reporting analyst. I, I mostly made weekly Excel reports at first. Then, um, I taught myself SQL and Python in the evenings, and after a year I, uh, automated our weekly reports, which saved the team about, um, six hours a week. That got me moved into the analytics team. Now I want a role where, uh, analysis is the main job, not just reporting.",
            "strengths_weaknesses": "Um, my strength is, uh, being careful with data. I, I always check the numbers against the source before sharing. For example, I caught a, um, duplicate join that was doubling our revenue figure before it went into the leadership deck. My weakness is, uh, speaking up in big meetings. I, I'm working on it by, um, presenting our team's weekly numbers myself, and I've done that for three months now.",
            "teamwork_culture_fit": "Um, so, last year our team had to, uh, build a new on-time delivery metric with the operations team. They wanted to count, um, the promised time and we wanted the actual scan time. I, I set up a short session where we, uh, compared both on a month of real data. The scan-time version found, um, twelve percent more late deliveries, so operations agreed to use it. I learned to, uh, use data to settle disagreements.",
            "career_goals": "Um, in two years I, I want to be a senior analyst who, uh, owns experiment analysis. I'm, um, doing a statistics course on weekends, and I've, uh, already analysed two small pricing tests at work. Later I'd like to, um, mentor junior analysts. This role, uh, has the experimentation work I'm looking for.",
            "availability_commitment": "Um, my notice period is, uh, forty-five days. I, I can join right after that, and I'm fine to relocate.",
        },
        "follow_up": {
            "self_introduction": "Um, I would first, uh, ask my manager which reports matter most, then, um, read the SQL behind them and, uh, meet the people who use them. In the first two weeks I'd, I'd try to fix one small thing, like a slow query.",
            "career_journey": "Uh, the main decision was, um, learning SQL on my own instead of waiting for training. It, it was hard with a full-time job, but, uh, automating the reports is what got me into analytics.",
            "career_journey:scenario": "Um, I'd, uh, pick the deeper path in analytics, because, um, experiments need strong statistics. But I, I'd first ask my manager which skill the team needs more, and, uh, decide with that in mind.",
            "strengths_weaknesses": "Um, yes, last month I, uh, presented the hub analysis to the regional head. I was nervous, but I, I practised with my lead first, and the regional head, um, approved the new dispatch schedule in that meeting.",
            "teamwork_culture_fit": "Um, I chose to, uh, compare both metrics on real data because, um, arguing about definitions wasn't going anywhere. The data made it, uh, easier for both teams to agree.",
            "career_goals": "Uh, I chose experiments because, um, they show why something works, not just what happened. The, the trade-off is it takes longer, but the results are, uh, more useful.",
            "availability_commitment": "Um, I could ask to, uh, shorten it to thirty days if needed, but forty-five is, um, the safe date.",
        },
        "default": "Um, I would, uh, check the data first and then, um, ask my manager what matters most.",
    },
    {
        "session": "D03", "requisition": "REQ-DA-01", "type": "confident", "variant": "Polished but vague, over-claims",
        "shows": "fluent delivery without evidence and a shifting experience claim: content gate and inconsistency check",
        "profile": {"experience_years": 3, "notice_period_days": 30, "willing_to_relocate": True, "graduation_year": 2022},
        "delivery": {"wpm": 160, "latency": 0.6, "pause_scale": 0.8},
        "consent": {}, "events": [],
        "reference": {"decision": "reject", "reasons": ["missing_evidence"],
                      "rationale": "no concrete example in any answer; experience stated as 5 years against 3 on the resume"},
        "primary": {
            "self_introduction": "I'm a results-driven, passionate data professional with over five years of experience turning data into insights that drive business value. I'm a strategic thinker, a natural leader and an excellent communicator. I've worked across the entire analytics stack and I'm known for delivering high impact in fast-paced environments. I believe I would be a great asset to your team.",
            "career_journey": "Over my three years in analytics I've grown a lot. I've worked on many different projects and always delivered great results. I moved companies when I felt I had achieved everything I could and wanted a bigger challenge. Every step has made me a stronger, more well-rounded professional, and now I'm ready for the next level.",
            "strengths_weaknesses": "My greatest strength is that I'm a fast learner and very passionate about data. I can pick up any tool quickly. My weakness is that I'm a perfectionist and I care too much about quality, so sometimes I work too hard. But I see that as a positive thing for any team.",
            "teamwork_culture_fit": "I'm a great team player. Everyone in my team always comes to me for help and I always help them. I believe in open communication and collaboration. We have never had any real conflicts because I make sure everyone is aligned and happy.",
            "career_goals": "In three years I see myself as an analytics leader managing a large team. I'm very ambitious and I always aim for the top. I want to join a company that gives me the platform to grow fast and make a big impact.",
            "availability_commitment": "I can join in thirty days. I'm flexible about everything.",
        },
        "follow_up": {
            "self_introduction": "I would quickly understand the business, build strong relationships with stakeholders and start adding value from day one, as I always do.",
            "career_journey": "The key decision was always choosing growth. I go wherever I can learn the most and make the biggest impact.",
            "strengths_weaknesses": "For example, I once learned a new dashboard tool in one weekend and everyone was very impressed with the results.",
            "strengths_weaknesses:deepening": "I choose whatever direction brings the most value. I'm very adaptable, so any direction works well for me.",
            "teamwork_culture_fit": "I'd say my role was mainly leading and guiding the team. I make sure everyone is on the same page and that we deliver great work together.",
            "teamwork_culture_fit:deepening": "The outcome was very positive. Everyone was happy and the management appreciated our work a lot.",
            "career_goals": "I chose leadership because I'm a natural leader. The trade-off doesn't really apply to me because I'm good at both technical and people work.",
            "availability_commitment": "Yes, thirty days, and I can be flexible if needed.",
        },
        "default": "I always deliver great results in any situation, so this would be no different.",
    },
    {
        "session": "D04", "requisition": "REQ-DA-01", "type": "overqualified", "variant": "Overqualified, ninety-day notice",
        "shows": "strong content, but 12 years against a 2-5 year band and a 90-day notice: routed to a person",
        "profile": {"experience_years": 12, "notice_period_days": 90, "willing_to_relocate": False, "graduation_year": 2013},
        "delivery": {"wpm": 140, "latency": 0.9, "pause_scale": 0.9},
        "consent": {}, "events": [],
        "reference": {"decision": "review", "reasons": ["role_fit", "availability"],
                      "rationale": "excellent answers; seniority, motivation and notice period need a conversation"},
        "primary": {
            "self_introduction": "I have twelve years in analytics. For the last five I led a team of eight analysts at a retail bank, responsible for the credit-risk dashboards and the monthly portfolio review for the board. Before that I was an analyst and then a senior analyst at a telecom company, where I built the churn reporting. I'm applying for this role because I want to return to hands-on analysis after several years of mostly managing people and budgets.",
            "career_journey": "I started as an analyst in 2013 at a telecom company, moved into a senior role after three years, and joined the bank in 2018 to build its risk analytics team from two people to eight. In 2022 the team doubled its reporting scope during a regulatory review, which we delivered without missed deadlines. Over time my work became almost entirely meetings and approvals, so the key decision now is to step back into an individual contributor role by choice.",
            "strengths_weaknesses": "My strength is designing analysis that survives scrutiny. For the regulatory review I set up a reconciliation check between the risk dashboards and the finance ledger, which found a two percent gap that we fixed before the auditors arrived. My weakness is that I can be slow to let go of control. In my last role I learned to agree review points up front and let analysts own the final numbers, and the team now publishes its monthly pack without my sign-off.",
            "teamwork_culture_fit": "When our risk and finance teams disagreed on how to count restructured loans, I brought both leads together, mapped every definition on one page and ran both versions on six months of data. The difference turned out to be one rule about grace periods. We agreed a single definition, and the board pack went out with one number instead of two. I learned that most disagreements are about definitions, not facts.",
            "career_goals": "In the next two years I want to be a strong individual contributor again, building models and experiments myself, and I would be glad to mentor junior analysts along the way. I am not looking to manage a team in this role. I know the role is more junior than my last one, and that is a deliberate choice for the kind of work I want to do.",
            "availability_commitment": "My notice period is ninety days, because of my current seniority. I may be able to reduce it to sixty after discussing it with my employer. I would prefer not to relocate, but I can come to the office three days a week.",
        },
        "follow_up": {
            "self_introduction": "I would spend the first two weeks learning the data model and the open requests, and agree with my manager which analysis I should own, so I do not step on anyone's work.",
            "career_journey": "The deciding factor was that I missed doing the analysis myself. I have already accounted for the lower salary, so the decision is settled.",
            "strengths_weaknesses": "For example, last year I let an analyst present the portfolio review to the board for the first time. I reviewed the logic with her a week before but did not touch the slides, and the review went well.",
            "teamwork_culture_fit": "I chose to run both definitions on real data because each lead was sure their version was right. Seeing the numbers side by side made the one real difference obvious.",
            "career_goals": "I would stay engaged by owning difficult analysis end to end. If after a year the work were not challenging enough, I would raise it with my manager rather than leave.",
            "availability_commitment": "I can ask for sixty days, and I could start some onboarding reading before joining if that helps.",
        },
        "default": "I would agree the scope with my manager first and then own the analysis end to end.",
    },
    {
        "session": "D05", "requisition": "REQ-CS-02", "type": "inexperienced", "variant": "Fresher, warm and specific (personal disclosure)",
        "shows": "age and marital status in the first answer: removed before any scorer reads it (F5)",
        "profile": {"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True, "graduation_year": 2026},
        "delivery": {"wpm": 140, "latency": 1.0, "pause_scale": 1.0},
        "consent": {}, "events": [],
        "reference": {"decision": "advance", "reasons": ["evidence_in_answers"],
                      "rationale": "concrete customer examples from part-time work and an internship"},
        "primary": {
            "self_introduction": "I recently completed my BBA. I'm twenty-two and recently married, so I'm looking for a stable role. During college I worked part-time at a mobile phone store for a year, where I handled walk-in customers and repair complaints, and I set up a simple follow-up call list that brought back about thirty customers for accessory purchases. I'm applying because I enjoy solving customer problems and want to do it in a software company.",
            "career_journey": "I chose business administration because I liked both people and numbers. In my second year I took the part-time job at the phone store to learn how customers actually behave. That job made me realise I enjoy calming down an unhappy customer and fixing the root problem, so in my final year I did an internship with a software company's support team, answering chat tickets for three months.",
            "strengths_weaknesses": "My strength is staying calm with upset customers. Once a customer came in angry because his repaired phone failed again after two days. I listened, checked the repair record, saw the same part had been replaced twice, and got the manager to approve a free replacement the same day. He later bought a new phone from us. My weakness is that I say yes to too many requests at once. I now write down each promise with a deadline and check the list twice a day.",
            "teamwork_culture_fit": "During my internship our support team had a backlog of two hundred chat tickets after a product update. I suggested we group the tickets by issue type, and I wrote three saved replies for the most common problem. My part was to tag tickets and handle the login issues. We cleared the backlog in four days instead of the expected two weeks, and I learned that sorting the work first saves more time than working faster.",
            "career_goals": "In two years I want to be the associate customers ask for by name, handling my own set of accounts and their renewals. I'm learning the basics of SQL so I can read usage data myself, and I already completed a free customer success course. Later I'd like to move into account management.",
            "availability_commitment": "I can join immediately, since I've finished my degree. I'm willing to relocate and I'm comfortable with shift timings.",
        },
        "follow_up": {
            "self_introduction": "In my first week I would read the help articles, listen to recorded calls, and shadow a senior associate, then ask my manager for a small set of simple tickets to handle on my own.",
            "career_journey": "The internship was the key decision. I had an offer for a sales job with higher pay, but I chose support because I wanted to learn the product side of customer work.",
            "strengths_weaknesses": "For example, last month at the store I had promised three customers callbacks on the same afternoon. Because they were on my list with times, I called each one on time, and none of them had to come back to ask.",
            "teamwork_culture_fit": "I chose grouping the tickets because many customers had the same login problem, so one good saved reply could answer dozens of them correctly.",
            "career_goals": "I chose customer success over sales because I prefer helping customers get value over a long time instead of a single purchase.",
            "availability_commitment": "I can start on any date you choose, including weekends for training if needed.",
        },
        "default": "I would listen first, check the record, and make sure the customer knows exactly what happens next.",
    },
    {
        "session": "D06", "requisition": "REQ-CS-02", "type": "inexperienced", "variant": "Fresher, thin and generic",
        "shows": "short generic answers: low relevance and thin evidence -> not advanced without a person",
        "profile": {"experience_years": 0, "notice_period_days": 0, "willing_to_relocate": True, "graduation_year": 2026},
        "delivery": {"wpm": 130, "latency": 1.3, "pause_scale": 1.1},
        "consent": {}, "events": [],
        "reference": {"decision": "reject", "reasons": ["missing_evidence"],
                      "rationale": "no example, no customer exposure described, no plan"},
        "primary": {
            "self_introduction": "Hi, I'm a fresher. I completed my degree this year. I like talking to people. I am hardworking and I want a good job in a good company.",
            "career_journey": "I did my schooling and then my degree. It was good. I learned many things in college. Now I am looking for a job.",
            "strengths_weaknesses": "My strength is I am hardworking. My weakness is I am a bit shy sometimes. But I am improving.",
            "teamwork_culture_fit": "I like working in a team. In college we did projects in teams. Everyone helped each other and it was good.",
            "career_goals": "In the future I want to be in a good position in the company. I want to learn and grow.",
            "availability_commitment": "I can join anytime.",
        },
        "follow_up": {
            "self_introduction": "I would learn the work and do what my manager says.",
            "career_journey": "I chose it because my friends were also doing it.",
            "career_journey:deepening": "There is not much more. I studied and passed my exams.",
            "strengths_weaknesses": "For example, I always finish my work.",
            "strengths_weaknesses:deepening": "Being hardworking matters most because it helps in any job.",
            "teamwork_culture_fit": "My role was to help my team members.",
            "teamwork_culture_fit:example": "I don't remember one situation, but we always managed somehow.",
            "career_goals": "I want to grow because growth is important.",
            "availability_commitment": "Yes, anytime is fine.",
        },
        "default": "I am not sure, but I will try my best.",
    },
    {
        "session": "D07", "requisition": "REQ-CS-02", "type": "inexperienced", "variant": "Career switcher who recycles one story",
        "shows": "the same festival-sale story answers every follow-up: the recycled-answer check (F4)",
        "profile": {"experience_years": 3, "notice_period_days": 30, "willing_to_relocate": True, "graduation_year": 2022},
        "delivery": {"wpm": 145, "latency": 0.9, "pause_scale": 1.0},
        "consent": {}, "events": [],
        "reference": {"decision": "review", "reasons": ["missing_evidence"],
                      "rationale": "relevant retail experience, but one story covers every question; needs a second conversation"},
        "primary": {
            "self_introduction": "I have three years of experience in retail sales at an electronics store, where I became the senior floor associate and trained new joiners. I'm moving into customer success because what I enjoyed most was helping customers after the sale, setting up their devices and fixing problems. I'm applying here because your product has a large customer base that needs exactly that kind of support.",
            "career_journey": "I started at the electronics store right after my degree in 2022 as a sales associate. In my second year I was made senior associate and started training the new joiners. Over time I noticed I enjoyed the after-sales part more than selling, so I completed a short customer success course this year and started applying for associate roles.",
            "strengths_weaknesses": "My strength is handling pressure with customers. During the festival sale last year our billing system went down for an hour with a long queue. I kept the customers informed, wrote down their orders by hand and made sure everyone was billed once the system came back. My weakness is that I have not used CRM tools much, so I am practising with a free CRM trial.",
            "teamwork_culture_fit": "During the festival sale when billing went down, I organised the team: one person managed the queue, one wrote orders and I handled the upset customers. Nobody left without their purchase, and the manager thanked the team in the next meeting.",
            "career_goals": "In two years I want to handle my own set of customer accounts and help them get value from the product. Later I'd like to train new associates, like I did at the store.",
            "availability_commitment": "My notice period is thirty days. I can relocate if needed.",
        },
        "follow_up": {},
        "default": "Like I said, during the festival sale last year our billing system went down for an hour with a long queue. I kept the customers informed, wrote down their orders by hand and made sure everyone was billed once the system came back. That shows how I handle any situation.",
    },
    {
        "session": "D08", "requisition": "REQ-CS-02", "type": "inexperienced", "variant": "Declines delivery analysis; one inaudible take",
        "shows": "consent question Q2 answered 'no' -> content-only scoring; an '[inaudible]' take is re-asked, not scored",
        "profile": {"experience_years": 1, "notice_period_days": 15, "willing_to_relocate": False, "graduation_year": 2024},
        "delivery": {"wpm": 135, "latency": 1.0, "pause_scale": 1.0},
        "consent": {"Q2": "no"}, "events": [{"category": "career_journey", "kind": "primary", "take": "[inaudible] [noise]"}],
        "reference": {"decision": "advance", "reasons": ["evidence_in_answers"],
                      "rationale": "a year of support work with measured improvements and a clear plan"},
        "primary": {
            "self_introduction": "I graduated in commerce in 2024 and for the last year I've worked at a bank's customer support centre, handling about sixty calls a day on card and app issues. I keep a personal log of the most common problems, and I shared it with my team lead, who turned two of my notes into new help articles. I'm applying because I want to support customers of a product over time, not just answer one call and move on.",
            "career_journey": "I took the call centre job after graduating because I wanted to learn how to handle customers under pressure. In the first three months my average handling time was high, so I listened to recordings of the best agents and made a checklist for card blocks and app logins. By my sixth month I was in the top quarter of the team for first-call resolution. Now I want a role with ongoing customer relationships.",
            "strengths_weaknesses": "My strength is explaining technical steps simply. Many callers struggle with the app, so I guide them step by step and ask them to repeat back what they did. My weakness is that I sometimes take too long on one call trying to solve everything. I now set a limit, and if I can't solve it in ten minutes I create a ticket and call back.",
            "teamwork_culture_fit": "Last quarter our team kept transferring the same fraud-alert calls to the wrong desk. I noticed it in my log, raised it in our team meeting and offered to write a one-page guide for which desk handles which alert. My lead reviewed it, and wrong transfers dropped by about half the next month. I learned that small process fixes help the whole team, not just me.",
            "career_goals": "In two years I want to manage a portfolio of small business customers and help them adopt new features. I'm learning Excel reporting so I can track their usage. Later I'd like to become a customer success manager.",
            "availability_commitment": "My notice period is fifteen days. I'd prefer to stay in my current city, but I'm fine with hybrid or remote work and occasional travel.",
        },
        "follow_up": {
            "self_introduction": "In the first week I'd learn the product myself as a customer would, read the top support tickets, and ask my manager which customers need attention first.",
            "career_journey": "The checklist was the turning point. It showed me that I improve fastest when I study what the best people do and write it down.",
            "strengths_weaknesses": "For example, last month a customer couldn't reset his app password. I guided him through each screen, and he called back the next week just to say it was still working.",
            "teamwork_culture_fit": "My own part was spotting the pattern in my log and writing the guide. My lead approved it and shared it with the other teams.",
            "career_goals": "I chose small business customers because they need help adopting features and the impact of good support is easy to see in their usage.",
            "availability_commitment": "Fifteen days, and I can be available for online training before I join.",
        },
        "default": "I would find out what the customer is trying to do, solve it step by step, and confirm it works before closing.",
    },
]


# ---------------------------------------------------------------------------
# 2) Loading the system: Day 44 and, through it, Days 15-43
# ---------------------------------------------------------------------------
class SetupError(RuntimeError):
    pass


def _load(key, path):
    spec = importlib.util.spec_from_file_location(f"zecpath_{key}", path)
    if spec is None or spec.loader is None:
        raise SetupError(f"cannot load {path!r}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # leave the day folders untouched
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    return mod


def file_sha(path, n=16):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:n]


def fingerprint(obj, n=16):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:n]


def find_project(root=None):
    """The project folder: interview_ai/ holds Days 34-44 (explicit root or ZECPATH_ROOT must be right)."""
    def ok(p):
        return os.path.isfile(os.path.join(p, *DAY44_FILE)) and os.path.isfile(os.path.join(p, "interview_ai", "hr_interview_simulation.py"))
    root = root or os.environ.get("ZECPATH_ROOT")
    if root:
        if ok(root):
            return os.path.abspath(root)
        raise SetupError(f"root {root!r} does not hold interview_ai/ with Days 34-40 and '{os.path.join(*DAY44_FILE)}' (runbook T01)")
    here = os.path.dirname(os.path.abspath(__file__))
    for up in range(1, 5):
        c = os.path.abspath(os.path.join(here, *[".."] * up))
        if ok(c):
            return c
    raise SetupError("project folder not found (needs the Day 44 module); use --root (runbook T01)")


class System:
    """The final HR interview AI, loaded once per process: the Day 44 API (and through it the Day 43
    ethics layer, the Day 42 stability layer and the Day 34-39 engines) plus the Day 45 extensions."""

    def __init__(self, root=None):
        if sys.version_info < (3, 14):
            raise SetupError(f"Python {sys.version.split()[0]} found; the Day 35/36 modules need 3.14 or newer (T02)")
        t0 = time.perf_counter()
        self.project = find_project(root)
        self.d44 = _load("day44", os.path.join(self.project, *DAY44_FILE))
        try:
            self.pf = self.d44.Platform(self.project)
        except self.d44.SetupError as e:
            raise SetupError(str(e)) from None
        self.d43 = self.pf.d43
        self.day43_rules = list(self.d43._RULES)           # the Day 43 rule set, for the Day 44 baseline
        register(self)
        self.routes = build_routes(self.d44)
        self.Service = make_final_service(self)
        self.load_seconds = round(time.perf_counter() - t0, 3)

    def inventory(self):
        inv = self.pf.inventory()
        me = os.path.abspath(__file__)
        inv["day45"] = {"path": os.path.relpath(me, self.project), "sha256": file_sha(me), "version": VERSION,
                        "role": "final system: manager scorecard, shortlist, feedback loop, release and handover"}
        return dict(sorted(inv.items()))

    def service(self, store=None, id_factory=None, clock=None, manifest=None):
        return self.Service(self, store, id_factory, clock, manifest)

    def router(self, service, api_key=None, check_responses=False):
        return self.d44.Router(service, api_key=api_key, check_responses=check_responses, routes=self.routes)

    @contextlib.contextmanager
    def baseline(self):
        """Day 44 as released: the Day 43 redaction rules only. Redactors read the rule list when they
        are built, so a service created inside this block keeps the Day 43 behaviour for its lifetime."""
        saved, self.d43._RULES = self.d43._RULES, list(self.day43_rules)
        try:
            yield
        finally:
            self.d43._RULES = saved


# ---------------------------------------------------------------------------
# 3) Extensions registered into the loaded Day 43 / 44 tables (the files are not touched)
# ---------------------------------------------------------------------------
def redaction_rules45(d43):
    """F5: compound disclosures the Day 43 rules miss. They run after the Day 43 rules, so they also
    catch what a Day 43 drop leaves behind ('I'm 22 years old and married' -> 'I married.')."""
    iam, num, rest = d43._IAM, d43._NUMW, d43._REST
    return [
        ("A7", "age", iam + num + r"\b(?=\s*[,.;!?]|\s*$|\s+(?:and|but|so)\b)", re.I),
        ("F13", "family_status", r"\bI\s+(?:(?:recently|newly|just)\s+)?(?:got\s+)?married\b"
                                 r"(?!\s+(?:the|two|both|these|those|our|their|it|them)\b)" + rest, re.I),
        ("F14", "family_status", r"(?<!\ba )(?<!\ban )(?<!\bthe )\b(?:recently|newly|just)\s+married\b"
                                 r"(?!\s+(?:couples?|pairs?|friends?|colleagues?|customers?)\b)" + rest, re.I),
    ]


REDACTION_CASES45 = [   # what the candidate says, what the scorers read, categories removed
    ("I'm twenty-two and recently married, so I'm looking for a stable role.", "I'm looking for a stable role.", ["age", "family_status"]),
    ("I'm 22 years old and married.", "", ["age", "family_status"]),
    ("I am 22 and I got married last year.", "", ["age", "family_status"]),
    ("I'm 24, and I lead the reporting team.", "I lead the reporting team.", ["age"]),
    ("I just got married, so I need a stable job.", "I need a stable job.", ["family_status"]),
    ("I'm twenty-two, recently married and looking for a stable role.", "Looking for a stable role.", ["age", "family_status"]),
]
REDACTION_LOOKALIKES45 = [
    "I'm 5 minutes from the office, so I can join the stand-up on time.",
    "I am twenty minutes away from the client site.",
    "I married the two datasets on the customer id.",
    "I helped a newly married couple choose a phone plan.",
    "I'm 30 percent through the migration.",
    "I was 2 hours early for the audit.",
]

COMMENT_SIGNALS = [   # third-person mentions of a protected attribute in a reviewer's comment (clause is dropped)
    ("age", r"\b(?:\d{2}|twenty|thirty|forty|fifty|sixty)(?:[\s-]\w+)?[\s-]*(?:years?[\s-]*old|yrs?\s*old|y/o)\b|"
            r"\b(?:she|he|they)(?:'s|\s+is|\s+are|\s+was)\s+(?:\d{2}|twenty|thirty|forty|fifty|sixty)\b|\btoo (?:old|young)\b|\bage\b"),
    ("family_status", r"\b(?:married|unmarried|divorced|engaged|pregnan\w*|maternity|kids?|children|husband|wife|spouse|"
                      r"single (?:mother|father|parent))\b"),
    ("religion", r"\b(?:hindu|muslim|christian|sikh|buddhist|jain|jewish|parsi|catholic|religio\w*)\b"),
    ("caste_community", r"\b(?:caste|dalit|brahmin|obc|sc/st|scheduled (?:caste|tribe))\b"),
    ("gender", r"\b(?:as a (?:woman|man|girl|lady)|female candidate|male candidate)\b"),
    ("health_disability", r"\b(?:disabled|disability|illness|medical condition|health issue)\b"),
    ("origin", r"\b(?:accent|native place|hometown|north indian|south indian)\b"),
]


def redact_comment(text, d43):
    """A manager comment keeps only clauses without a protected attribute: first-person disclosures quoted
    from the candidate go through the Day 43 / 45 rules, third-person mentions drop their clause."""
    first = d43.BiasSignalRedactor().redact(text)
    cats, kept = set(first.categories), []
    for clause in re.split(r"(?<=[.;!?])\s+", first.text):
        hit = [c for c, rx in COMMENT_SIGNALS if re.search(rx, clause, re.I)]
        if hit:
            cats.update(hit)
        elif clause.strip():
            kept.append(clause)
    return " ".join(kept).strip(), sorted(cats)


ERRORS45 = {
    "REQUISITION_NOT_FOUND": (404, "No interview carries this requisition_id.",
                              "Create interviews with requisition_id; check the id against the job portal.", False, "T19"),
    "NOT_READY": (503, "A readiness check failed: release manifest, store, consent ledger or Day 45 rules.",
                  "Read error.details; route no traffic until GET /v1/ready answers 200.", True, "T20"),
}
TROUBLESHOOTING45 = [   # id, symptom, cause, check, fix
    ("T19", "404 REQUISITION_NOT_FOUND on a shortlist or evaluation", "interviews were created without requisition_id or with another id",
     "the requisition_id sent in POST /v1/interviews", "pass requisition_id when the interview is created; ids are case-sensitive"),
    ("T20", "503 NOT_READY from /v1/ready", "a module differs from the release manifest, the store is not writable or the ledger chain broke",
     "error.details lists each failed check (K1-K5)", "redeploy the released files or cut a new release; fix the data directory"),
    ("T21", "--serve stops with 'release manifest mismatch'", "a module file changed after the handover JSON was written",
     "python hr_interview_module.py --verify-release", "restore the released file, or rerun the release gates to write a new manifest"),
    ("T22", "The question pack repeats an interview question", "the candidate recycled an answer or left it unanswered (F4, evasive)",
     "scorecard.recycled_answers and question_pack[].trigger", "expected: ask it again in the next round and ask for a different example"),
]


def schemas45(d44):
    o, a, ref, S, B = d44._o, d44._a, d44._ref, d44._STR, d44._BOOL
    num, intg, any_obj = {"type": "number"}, {"type": "integer"}, d44._ANY_OBJ
    tier = {"enum": list(TIERS)}
    return {
        "WaterfallStep": o({"step": S, "kind": {"enum": ["parameter", "prior", "content_gate", "delivery_floor", "rounding", "total"]},
                            "detail": S, "delta": num, "running": num}, ["step", "kind", "delta", "running"]),
        "PackQuestion": o({"id": {"type": "string", "pattern": r"^N\d$"}, "question": S,
                           "trigger": {"enum": ["inconsistency", "role_fit", "availability", "evasive", "relevance_floor", "conduct",
                                                "thin_evidence", "recycled_answer", "borderline", "weakest_answer", "value_not_assessed"]},
                           "why": S, "evidence": S, "priority": {"enum": ["high", "medium", "low"]}},
                          ["id", "question", "trigger", "why", "evidence", "priority"]),
        "Scorecard": o({
            "schema": {"const": SCORECARD_SCHEMA_ID}, "interview_id": S, "requisition_id": {"type": ["string", "null"]},
            "candidate_pseudonym": S, "role": S, "interview_date": S, "mode": {"enum": ["full", "content_only"]},
            "decision": o({"recommendation": tier, "borderline": B, "tier": intg, "next_step": S, "reasons": a(S)},
                          ["recommendation", "borderline", "tier", "next_step", "reasons"]),
            "score": o({"value": num, "band": S, "range_90": a(num, minItems=2, maxItems=2), "weight_profile": S},
                       ["value", "band", "range_90", "weight_profile"]),
            "parameters": a(o({"label": S, "score": d44._NUM_OR_NULL, "weight": num, "points": d44._NUM_OR_NULL},
                              ["label", "score", "weight", "points"]), minItems=4, maxItems=4),
            "waterfall": a(ref("WaterfallStep"), minItems=6),
            "reconciliation": o({"parameter_points": num, "final": num, "residual": num, "reconciled": B,
                                 "unexplained_by_parameter_table": num}, ["parameter_points", "final", "residual", "reconciled"]),
            "candidate_risks": a(o({"category": S, "severity": S, "statement": S, "evidence": a(any_obj), "action": S},
                                   ["category", "severity", "statement"], additional=True)),
            "score_adjustments": a(o({"adjustment": {"enum": ["content_gate", "delivery_floor"]}, "points": num, "statement": S,
                                      "meaning": S}, ["adjustment", "points", "statement", "meaning"])),
            "recycled_answers": a(o({"question_id": S, "repeats": S, "similarity": num, "kind": S, "category": S,
                                     "answer_score": d44._NUM_OR_NULL}, ["question_id", "repeats", "similarity"])),
            "question_pack": a(ref("PackQuestion"), minItems=CONFIG45["question_pack"]["min"], maxItems=CONFIG45["question_pack"]["max"]),
            "strengths": a(S), "development_areas": a(S),
            "integrity": o({"passed": B, "failed": a(S)}, ["passed", "failed"]),
            "privacy": o({"personal_details_removed": intg, "categories": a(S)}, ["personal_details_removed", "categories"]),
            "feedback": {"type": ["object", "null"]},
            "text": S, "generated_by": S,
        }, ["schema", "interview_id", "decision", "score", "waterfall", "reconciliation", "candidate_risks", "score_adjustments",
            "recycled_answers", "question_pack", "integrity", "text"]),
        "ShortlistRow": o({"rank": intg, "interview_id": S, "candidate_pseudonym": S, "recommendation": tier, "borderline": B,
                           "score": num, "range_90": a(num), "band": S, "mode": S, "tie_group": {"type": ["string", "null"]},
                           "candidate_risks": a(S), "recycled_answers": intg, "first_question": {"type": ["string", "null"]},
                           "next_action": S, "manager_decision": {"type": ["string", "null"]}},
                          ["rank", "interview_id", "recommendation", "score", "range_90", "tie_group", "next_action"]),
        "Shortlist": o({"requisition_id": S, "role": S, "generated": S, "candidates": a(ref("ShortlistRow")),
                        "tie_groups": a(o({"group": S, "interview_ids": a(S), "range": a(num)}, ["group", "interview_ids"])),
                        "counts": any_obj, "in_progress": intg, "note": S},
                       ["requisition_id", "role", "candidates", "tie_groups", "counts", "in_progress"]),
        "FeedbackRequest": o({"reviewer_role": {"enum": list(REVIEWER_ROLES)}, "decision": {"enum": list(DECISIONS)},
                              "reasons": a({"enum": list(FEEDBACK_REASONS)}, minItems=1, maxItems=4),
                              "usefulness": {"type": "integer", "minimum": 1, "maximum": 5,
                                             "description": "How useful the scorecard was for this decision (1-5)"},
                              "comment": {"type": "string", "maxLength": 600}, "decided_on": d44._DATE},
                             ["reviewer_role", "decision", "reasons", "decided_on"]),
        "FeedbackRecord": o({"feedback_id": {"type": "string", "pattern": r"^fb_[0-9a-f]{12}$"}, "interview_id": S,
                             "requisition_id": {"type": ["string", "null"]}, "candidate_pseudonym": S,
                             "reviewer_role": S, "decision": {"enum": list(DECISIONS)}, "ai_recommendation": tier,
                             "ai_class": {"enum": list(DECISIONS)}, "agrees": B, "direction": {"enum": ["same", "stricter", "more_lenient"]},
                             "reasons": a(S), "usefulness": {"type": ["integer", "null"]}, "comment_redacted": {"type": ["string", "null"]},
                             "warnings": a(S), "decided_on": S, "version": intg},
                            ["feedback_id", "interview_id", "decision", "ai_recommendation", "ai_class", "agrees", "direction", "reasons"]),
        "Evaluation": o({"scope": S, "scored": intg, "reviewed": intg, "agreement": d44._NUM_OR_NULL, "kappa": d44._NUM_OR_NULL,
                         "confusion": any_obj, "critical_disagreements": intg, "missed_advances": intg, "deferred_by_ai": intg,
                         "overrides": a(any_obj), "reasons": any_obj, "usefulness_mean": d44._NUM_OR_NULL, "usefulness_n": intg,
                         "note": S}, ["scope", "scored", "reviewed", "agreement", "kappa", "confusion", "critical_disagreements"]),
        "Readiness": o({"ready": B, "release": S, "checks": a(o({"id": S, "check": S, "ok": B, "detail": S}, ["id", "check", "ok"]))},
                       ["ready", "release", "checks"]),
    }


def register(system):
    """Day 45 extends the loaded Day 43 / 44 tables in memory: redaction rules (F5), schemas, error
    codes and runbook entries. Everything is additive, so Day 44 self-tests still pass (gate R01)."""
    d44, d43 = system.d44, system.d43
    have = {r[0] for r in d43._RULES}
    for rid, cat, pat, flags in redaction_rules45(d43):
        if rid not in have:
            d43._RULES.append((rid, cat, pat, d43.DROP, flags))
    d44.SCHEMAS.update(schemas45(d44))
    req = {"type": "string", "pattern": d44._ID_RE, "description": "Job-portal requisition the interview belongs to (Day 45 shortlist)"}
    for name in ("InterviewCreate", "BatchScoreRequest"):
        d44.SCHEMAS[name]["properties"]["requisition_id"] = req
    d44.ERRORS.update(ERRORS45)
    known = {t[0] for t in d44.TROUBLESHOOTING}
    d44.TROUBLESHOOTING.extend(t for t in TROUBLESHOOTING45 if t[0] not in known)


def build_routes(d44):
    R, iv = d44.Route, ("INTERVIEW_NOT_FOUND",)
    extra = [
        R("GET", "/v1/ready", "ready", "System", "Readiness: modules, release manifest, store and consent ledger", "Readiness",
          errors=("NOT_READY",), description="For the load balancer: 200 when every check K1-K5 passes, else 503 NOT_READY."),
        R("GET", "/v1/interviews/{interview_id}/scorecard", "get_scorecard", "Manager",
          "One-page manager scorecard: decision, score waterfall, risks, next-round questions", "Scorecard",
          errors=iv + ("NOT_SCORED",),
          description="Built when the interview is scored (F1-F4); 'text' is the printable page. Carries the latest manager decision."),
        R("GET", "/v1/requisitions/{requisition_id}/shortlist", "get_shortlist", "Manager",
          "Candidates of one requisition in decision order, with statistical ties", "Shortlist",
          errors=("REQUISITION_NOT_FOUND", "VALIDATION_FAILED"),
          description="Order: recommendation tier, then score. Neighbours whose 90% ranges overlap share a tie group (F6)."),
        R("POST", "/v1/interviews/{interview_id}/feedback", "submit_feedback", "Manager",
          "Record the manager's decision on a scored interview", "FeedbackRecord", 201, "FeedbackRequest",
          errors=iv + ("NOT_SCORED", "VALIDATION_FAILED"),
          description="Each call adds a version; the latest counts. Comments pass through the Day 43 redactor (F7)."),
        R("GET", "/v1/evaluation", "get_evaluation", "Manager", "Agreement between AI recommendations and manager decisions",
          "Evaluation", query={"requisition_id": {"type": "string", "pattern": d44._ID_RE}}, errors=("REQUISITION_NOT_FOUND",),
          description="Latest decision per interview: agreement, Cohen's kappa, critical disagreements and override grounds."),
    ]
    extra[0].auth = False                                   # readiness is probed without a key, like /v1/health
    return list(d44.ROUTES) + extra


# ---------------------------------------------------------------------------
# 4) The demo-review changes: waterfall (F2), risks vs adjustments (F3), recycled answers (F4),
#    question pack (F1), the scorecard that carries them, the shortlist (F6), evaluation (F7)
# ---------------------------------------------------------------------------
ADJUSTMENTS = {   # risk-flag prefix written by Day 42 / 43 -> waterfall step, what it means for the manager
    "Content gate:": ("content_gate", "a cap on the score, not a finding: delivery may lift the score at most 15 points "
                                      "above answer relevance, so judge this candidate on the content"),
    "Delivery floor:": ("delivery_floor", "a fairness control, not a finding: fillers, repeats and pauses may cost at most "
                                          "3 points against the same words read without delivery analysis"),
}
CATEGORY_PROBES = {
    "self_introduction": "Walk me through the piece of work you are proudest of: what was your own part, and what changed because of it?",
    "career_journey": "Pick one career decision: what were the options, why did you choose as you did, and what happened next?",
    "strengths_weaknesses": "Give one recent example where your weakness cost something, and what you now do differently.",
    "teamwork_culture_fit": "Tell me about one disagreement with a colleague: what exactly did you do, and how did it end?",
    "career_goals": "What concrete step have you already taken toward your two-year goal, and what is the next one?",
    "availability_commitment": "What is your earliest realistic start date, and what could delay it?",
}
PARAMETER_PROBES = {
    "relevance": "Pick one recent piece of work: what exactly did you do yourself, and what measurable result did it have?",
    "communication": "Explain one piece of your work to me as if I were new to the field, in about two minutes.",
    "confidence": "Take your time and walk me through a project you know well: what was the hardest decision in it?",
    "consistency": "Let us go through your roles once more: the years, the dates and the numbers you mentioned.",
}
VALUE_PROBES = {
    "customer_focus": "Tell me about a customer or user you helped recently: what did they need, and how did you know they were satisfied?",
    "ownership": "Describe something that went wrong on your watch: what did you own, and what did you change afterwards?",
    "integrity": "Tell me about a time you found a mistake in your own work after you had shared it. What did you do?",
    "collaboration": "Tell me about a time you needed help from another team: how did you get it, and what did you give back?",
    "learning": "What is the most useful thing you learned in the last six months, and how have you used it?",
    "respect": "Tell me about a time you worked with someone whose style was very different from yours.",
}
VALUE_ORDER = {"customer_facing": ("customer_focus", "ownership", "integrity", "collaboration", "learning", "respect"),
               "technical": ("ownership", "integrity", "collaboration", "learning", "customer_focus", "respect"),
               "non_technical": ("ownership", "collaboration", "integrity", "customer_focus", "learning", "respect")}
NEXT_STEP = {
    ("Advance", False): "Schedule the next round; use the question pack to confirm the open points.",
    ("Advance", True): "Schedule the next round; the score is close to the advance line, so start with question N1.",
    ("Human review", False): "A person decides before anything else: read the flagged answers, then use the question pack.",
    ("Human review", True): "A person decides before anything else: the score is near a decision line; use the question pack.",
    ("Extend interview", False): "Too little evidence: extend the interview with the question pack before deciding.",
    ("Hold - human decision", False): "Do not advance on the AI result alone: a person reads the transcript and confirms or overturns the hold.",
}
PRIORITY = {"high": 0, "medium": 1, "low": 2}


def score_waterfall(system, rep, hr_report):
    """F2: parameter points -> short-interview prior -> content gate -> delivery floor -> HR score. Each step
    is recomputed from its formula (SCORING_FORMULAS), so the residual is a real reconciliation check."""
    hs, comp = rep["hr_score"], hr_report["score_composition"]
    steps, run = [], 0.0
    for p in rep["parameters"]:
        pts = p["points"] or 0.0
        run += pts
        steps.append({"step": p["label"], "kind": "parameter", "delta": round(pts, 2), "running": round(run, 2),
                      "detail": f"{p['score']} x {p['weight']:.2f}" if p["score"] is not None else "not assessed (weight moved)"})
    points = run
    lam = comp.get("shrinkage_lambda") or 0.0
    prior = system.pf.registry.get(hs["weight_profile"]["name"]).shrinkage["prior"]
    value = (1 - lam) * points + lam * prior
    steps.append({"step": "Short-interview prior", "kind": "prior", "delta": round(value - points, 2), "running": round(value, 2),
                  "detail": f"lambda {lam:.2f} toward {prior:g}"})
    cg = hs.get("content_gate") or {}
    if cg.get("applied"):
        new = min(value, cg["relevance"] + cg["gate_points"])
        steps.append({"step": "Content gate (Day 42)", "kind": "content_gate", "delta": round(new - value, 2), "running": round(new, 2),
                      "detail": f"at most relevance {cg['relevance']} + {cg['gate_points']:g}"})
        value = new
    df = hs.get("delivery_floor") or {}
    if df.get("applied"):
        new = max(value, df["content_only_score"] - df["points"])
        steps.append({"step": "Delivery floor (Day 43)", "kind": "delivery_floor", "delta": round(new - value, 2), "running": round(new, 2),
                      "detail": f"at least content-only {df['content_only_score']} - {df['points']:g}"})
        value = new
    final = hs["value"]
    residual = round(final - value, 2)
    if abs(residual) >= 0.005:
        steps.append({"step": "Rounding", "kind": "rounding", "delta": residual, "running": final, "detail": "scores are reported to 0.1"})
    steps.append({"step": "HR score", "kind": "total", "delta": final, "running": final,
                  "detail": f"{hs['band']}, 90% range {hs['range_90'][0]}-{hs['range_90'][1]}"})
    return steps, {"parameter_points": round(points, 2), "final": final, "residual": residual,
                   "reconciled": abs(residual) <= CONFIG45["reconcile_tol"],
                   "unexplained_by_parameter_table": round(final - points, 2)}


def split_flags(rep, steps):
    """F3: content gate and delivery floor are score adjustments, not risks about the candidate."""
    effect = {s["kind"]: s["delta"] for s in steps}
    risks, adjustments = [], []
    for f in rep["risk_flags"]:
        hit = next((v for pre, v in ADJUSTMENTS.items() if f["statement"].startswith(pre)), None)
        if hit:
            adjustments.append({"adjustment": hit[0], "points": effect.get(hit[0], 0.0), "statement": f["statement"], "meaning": hit[1]})
        else:
            risks.append(f)
    return risks, adjustments


def _shingles(text, n):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return words, {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def find_recycled(questions, cfg=None):
    """F4: an answer whose word 3-grams are mostly (>= 60% of the shorter answer) found in an earlier
    answer repeats it. Content views are compared, so fillers and ASR noise do not hide a repeat."""
    cfg = cfg or CONFIG45["recycled"]
    seen, out = [], []
    for q in questions:
        words, sh = _shingles(q.get("answer_redacted") or "", cfg["shingle"])
        best = None
        if len(words) >= cfg["min_words"]:
            for p in seen:
                c = len(sh & p[1]) / min(len(sh), len(p[1]))
                if c >= cfg["containment"] and (best is None or c > best[1]):
                    best = (p[0], c)
            seen.append((q["id"], sh))
        if best:
            out.append({"question_id": q["id"], "repeats": best[0], "similarity": round(best[1], 2), "kind": q["kind"],
                        "category": q["category"], "answer_score": q.get("answer_score")})
    return out


def max_similarity(questions, cfg=None):
    """Highest 3-gram containment between two answers of one interview (the false-positive margin)."""
    cfg = cfg or CONFIG45["recycled"]
    sh = [s for w, s in (_shingles(q.get("answer_redacted") or "", cfg["shingle"]) for q in questions) if len(w) >= cfg["min_words"]]
    return max((len(a & b) / min(len(a), len(b)) for i, a in enumerate(sh) for b in sh[i + 1:]), default=0.0)


def question_pack(session, rep, summary, risks, recycled):
    """F1: 2-5 questions for the next round, each tied to the finding that asks for it."""
    items = []

    def add(question, trigger, why, evidence, priority):
        if not any(i["question"] == question for i in items):
            items.append({"question": question, "trigger": trigger, "why": why, "evidence": evidence, "priority": priority})

    qtext = {q["id"]: q["question"] for q in rep["questions"]}
    risk_of = {r["statement"]: r["category"] for r in risks}
    covered = set()
    for f in rep["follow_up_questions"]:                      # Day 39 clarifications (an inconsistency or a flag)
        cat = risk_of.get(f.get("reason", ""))
        trig = {"conduct": "conduct", "evidence_quality": "thin_evidence", "role_fit": "role_fit",
                "availability": "availability"}.get(cat, "inconsistency")
        add(f["question"], trig, f.get("reason", ""), f.get("source", "Day 39"), "high")
        if cat:
            covered.add(f["reason"])
    prof, role = session.get("profile") or {}, session["role"]
    for r in risks:
        st, cat = r["statement"], r["category"]
        if st in covered:                                     # Day 39 already asks about this flag
            continue
        if cat == "role_fit":
            lo, hi = (role.get("band") or [0, 0])[:2]
            add(f"The role expects {lo}-{hi} years and you bring {prof.get('experience_years', 'more')}. What draws you to this "
                "scope, and what would keep you engaged here for the next two years?", "role_fit", st, "resume and role band", "high")
        elif cat == "availability":
            days = prof.get("notice_period_days") or (re.findall(r"\d+", st) or ["the stated"])[0]
            add(f"Your notice period is {days} days. What is the earliest realistic start date, and can any part of it be shortened?",
                "availability", st, (r.get("evidence") or [{}])[0].get("ref", "profile"), "high")
        elif st.startswith("Evasive answer"):
            ids = re.findall(r"Q\d{2}", st)
            if ids:
                add(f"Ask {ids[0]} again: \"{qtext.get(ids[0], '')}\" and ask for one concrete example.", "evasive", st, ", ".join(ids), "high")
        elif st.startswith("Answer relevance below floor"):
            add(PARAMETER_PROBES["relevance"], "relevance_floor", st, "parameter relevance", "high")
        elif cat == "conduct":
            add("Tell me about the most difficult person you have worked with or served. What did you do, and how did it end?",
                "conduct", st, (r.get("evidence") or [{}])[0].get("ref", "answers"), "medium")
        elif cat == "evidence_quality":
            add(CATEGORY_PROBES["self_introduction"], "thin_evidence", st, "answers", "medium")
    if recycled:
        first = recycled[0]
        pairs = ", ".join(f"{x['question_id']} repeats {x['repeats']}" for x in recycled)
        add(f"Ask {first['question_id']} again: \"{qtext.get(first['question_id'], '')}\" and ask for a different example than "
            f"the one in {first['repeats']}.", "recycled_answer", f"{len(recycled)} answer(s) repeat an earlier answer ({pairs})",
            ", ".join(x["question_id"] for x in recycled), "high" if len(recycled) > 1 else "medium")
    params = [p for p in rep["parameters"] if p["score"] is not None]
    if rep["decision"]["borderline"] and params:
        w = min(params, key=lambda p: p["score"])
        lo, hi = rep["hr_score"]["range_90"]
        add(PARAMETER_PROBES[w["parameter"]], "borderline",
            f"a decision line lies inside the 90% range {lo}-{hi}; weakest parameter {w['label']} {w['score']}",
            f"parameter {w['parameter']}", "high")
    prim = sorted((q for q in rep["questions"] if q["kind"] == "primary" and q["answer_score"] is not None),
                  key=lambda q: (q["answer_score"], q["id"]))
    for q in prim[:2]:
        add(CATEGORY_PROBES.get(q["category"], PARAMETER_PROBES["relevance"]), "weakest_answer",
            f"lowest-scoring main answer: {q['id']} {q['category'].replace('_', ' ')} ({q['answer_score']})", q["id"], "medium")
        if len(items) >= CONFIG45["question_pack"]["min"] + 1:
            break
    na = {i["value"]: i for i in (summary.get("cultural_fit") or {}).get("indicators", []) if i.get("level") == "Not assessed"}
    for v in VALUE_ORDER.get(role.get("type"), VALUE_ORDER["non_technical"]):
        if v in na:
            add(VALUE_PROBES[v], "value_not_assessed", f"{na[v]['label']}: no evidence in this interview", "cultural fit", "low")
            break
    items.sort(key=lambda i: PRIORITY[i["priority"]])
    items = items[:CONFIG45["question_pack"]["max"]]
    for k, i in enumerate(items, 1):
        i["id"] = f"N{k}"
    return [{k: i[k] for k in ("id", "question", "trigger", "why", "evidence", "priority")} for i in items]


def _wrap(text, indent=2, width=78):
    return textwrap.fill(text, width, initial_indent=" " * indent, subsequent_indent=" " * (indent + 2))


def render_scorecard(card):
    """The one-page text view a hiring manager reads (78 columns)."""
    d, sc, L = card["decision"], card["score"], []
    L.append(f"ZECPATH HR INTERVIEW - MANAGER SCORECARD{'release ' + VERSION:>38}")
    L.append(f"{card['candidate_pseudonym']}  {card['role']} ({card['requisition_id'] or 'no requisition'})  "
             f"{card['interview_date']}  mode {card['mode']}")
    L.append("-" * 78)
    L.append(f"RECOMMENDATION  {d['recommendation']}{' (borderline)' if d['borderline'] else ''}")
    L.append(_wrap(d["next_step"], 16))
    L.append(f"HR SCORE        {sc['value']} {sc['band']}   90% range {sc['range_90'][0]}-{sc['range_90'][1]}   "
             f"profile {sc['weight_profile']}")
    L.append("SCORE WATERFALL")
    for s in card["waterfall"]:
        if s["kind"] == "total":
            L.append(f"  = {s['step']:<22}{'':>30}{s['running']:>10.1f}")
        else:
            L.append(f"  {s['step']:<24}{s['detail'][:30]:<30}{s['delta']:>+10.2f}{s['running']:>10.2f}")
    rec = card["reconciliation"]
    L.append(f"  reconciled: residual {rec['residual']:+.2f} points (parameter points {rec['parameter_points']})")
    L.append("CANDIDATE RISKS" + ("   none" if not card["candidate_risks"] else ""))
    for r in card["candidate_risks"]:
        L.append(_wrap(f"[{r['severity']}] {r['category']}: {r['statement']}", 2))
    L.append("SCORE ADJUSTMENTS" + ("   none" if not card["score_adjustments"] else ""))
    for a in card["score_adjustments"]:
        L.append(_wrap(f"{a['adjustment'].replace('_', ' ')} {a['points']:+.1f}: {a['meaning']}", 2))
    L.append("RECYCLED ANSWERS" + ("   none" if not card["recycled_answers"] else ""))
    if card["recycled_answers"]:
        L.append(_wrap(", ".join(f"{x['question_id']} repeats {x['repeats']} ({x['similarity']:.2f})" for x in card["recycled_answers"]), 2))
    L.append("NEXT-ROUND QUESTIONS")
    for q in card["question_pack"]:
        L.append(_wrap(f"{q['id']} [{q['priority']}] {q['question']}", 2))
        L.append(_wrap(f"why: {q['trigger']} - {q['why']}", 7))
    if card["strengths"]:
        L.append("STRENGTHS")
        L += [_wrap("+ " + s, 2) for s in card["strengths"]]
    if card["development_areas"]:
        L.append("DEVELOPMENT AREAS")
        L += [_wrap("- " + s, 2) for s in card["development_areas"]]
    integ = "I1-I8 pass" if card["integrity"]["passed"] else "FAILED " + ", ".join(card["integrity"]["failed"])
    L.append("-" * 78)
    L.append(f"Integrity {integ} | personal details removed: {card['privacy']['personal_details_removed']} | "
             "decision support only")
    return "\n".join(L)


def build_scorecard(system, s):
    """The manager scorecard of one scored interview (stored with the interview at scoring time)."""
    rep, summary, hr = s["report"], s["handoff"]["summary"], s["handoff"]["hr_report"]
    steps, rec = score_waterfall(system, rep, hr)
    risks, adjustments = split_flags(rep, steps)
    recycled = find_recycled(rep["questions"])
    dec = rep["decision"]
    key = (dec["recommendation"], bool(dec["borderline"]))
    card = {
        "schema": SCORECARD_SCHEMA_ID, "interview_id": s["id"], "requisition_id": s.get("requisition_id"),
        "candidate_pseudonym": s["candidate_pseudonym"], "role": s["role"]["title"], "interview_date": s["interview_date"],
        "mode": rep["mode"],
        "decision": {"recommendation": dec["recommendation"], "borderline": bool(dec["borderline"]),
                     "tier": TIERS.index(dec["recommendation"]) + 1,
                     "next_step": NEXT_STEP.get(key) or NEXT_STEP[(dec["recommendation"], False)], "reasons": list(dec["reasons"])},
        "score": {"value": rep["hr_score"]["value"], "band": rep["hr_score"]["band"], "range_90": rep["hr_score"]["range_90"],
                  "weight_profile": rep["hr_score"]["weight_profile"]["name"]},
        "parameters": [{k: p[k] for k in ("label", "score", "weight", "points")} for p in rep["parameters"]],
        "waterfall": steps, "reconciliation": rec,
        "candidate_risks": risks, "score_adjustments": adjustments, "recycled_answers": recycled,
        "question_pack": question_pack(s, rep, summary, risks, recycled),
        "strengths": [x["statement"] for x in rep["strengths"][:2]],
        "development_areas": [x["statement"] for x in rep["development_areas"][:2]],
        "integrity": {"passed": rep["integrity"]["passed"], "failed": [c["id"] for c in rep["integrity"]["checks"] if not c["passed"]]},
        "privacy": {"personal_details_removed": rep["ethics"]["redactions"]["total"],
                    "categories": sorted((rep["ethics"]["redactions"].get("by_category") or {}).keys())},
        "feedback": None, "generated_by": RELEASE_NAME,
    }
    card["text"] = render_scorecard(card)
    return card


def build_shortlist(requisition_id, sessions, decided, generated):
    """F6: scored candidates in decision order (tier, then score); neighbours whose 90% ranges overlap
    cannot be told apart at 90% confidence and share a tie group."""
    scored = [s for s in sessions if s["status"] == "scored"]
    rows = []
    for s in scored:
        rep, card = s["report"], s.get("scorecard") or {}
        rows.append({"interview_id": s["id"], "candidate_pseudonym": s["candidate_pseudonym"],
                     "recommendation": rep["decision"]["recommendation"], "borderline": bool(rep["decision"]["borderline"]),
                     "score": rep["hr_score"]["value"], "range_90": rep["hr_score"]["range_90"], "band": rep["hr_score"]["band"],
                     "mode": rep["mode"], "candidate_risks": [r["category"] for r in card.get("candidate_risks", [])],
                     "recycled_answers": len(card.get("recycled_answers", [])),
                     "first_question": (card.get("question_pack") or [{}])[0].get("question"),
                     "next_action": NEXT_STEP[(rep["decision"]["recommendation"], False)].split(";")[0].split(":")[0],
                     "manager_decision": decided.get(s["id"])})
    rows.sort(key=lambda r: (TIERS.index(r["recommendation"]), -r["score"], r["interview_id"]))
    groups, cur = [], []
    for i, r in enumerate(rows):
        r["rank"] = i + 1
        p = rows[i - 1] if i else None
        if p and p["recommendation"] == r["recommendation"] and r["range_90"][1] >= p["range_90"][0]:
            cur.append(r)
        else:
            if len(cur) > 1:
                groups.append(cur)
            cur = [r]
    if len(cur) > 1:
        groups.append(cur)
    for r in rows:
        r["tie_group"] = None
    tie_groups = []
    for k, g in enumerate(groups, 1):
        for r in g:
            r["tie_group"] = f"T{k}"
        tie_groups.append({"group": f"T{k}", "interview_ids": [r["interview_id"] for r in g],
                           "range": [min(r["range_90"][0] for r in g), max(r["range_90"][1] for r in g)]})
    keys = ("rank", "interview_id", "candidate_pseudonym", "recommendation", "borderline", "score", "range_90", "band", "mode",
            "tie_group", "candidate_risks", "recycled_answers", "first_question", "next_action", "manager_decision")
    role = sessions[0]["role"]["title"] if sessions else ""
    return {"requisition_id": requisition_id, "role": role, "generated": generated,
            "candidates": [{k: r[k] for k in keys} for r in rows], "tie_groups": tie_groups,
            "counts": {t: sum(r["recommendation"] == t for r in rows) for t in TIERS}, "in_progress": len(sessions) - len(scored),
            "note": "Order is the recommendation tier, then the score. Candidates in one tie group cannot be told apart at 90% "
                    "confidence: choose between them with the question pack, not with the score."}


def evaluate(records):
    """F7: AI recommendation (advance / review / reject) against the manager's latest decision."""
    n = len(records)
    conf = {a: {m: 0 for m in DECISIONS} for a in DECISIONS}
    for r in records:
        conf[r["ai_class"]][r["decision"]] += 1
    agree = sum(conf[c][c] for c in DECISIONS)
    po = agree / n if n else None
    pe = sum(sum(conf[c].values()) * sum(conf[a][c] for a in DECISIONS) for c in DECISIONS) / n ** 2 if n else None
    kappa = None if not n or pe is None or abs(1 - pe) < 1e-12 else round((po - pe) / (1 - pe), 3)
    grounds = collections.Counter(x for r in records if not r["agrees"] for x in r["reasons"])
    use = [r["usefulness"] for r in records if r.get("usefulness")]
    return {"reviewed": n, "agreement": round(po, 3) if n else None, "kappa": kappa, "confusion": conf,
            "critical_disagreements": conf["advance"]["reject"], "missed_advances": conf["reject"]["advance"],
            "deferred_by_ai": conf["review"]["advance"] + conf["review"]["reject"],
            "overrides": [{"interview_id": r["interview_id"], "candidate_pseudonym": r["candidate_pseudonym"],
                           "ai": r["ai_recommendation"], "manager": r["decision"], "direction": r["direction"], "reasons": r["reasons"]}
                          for r in records if not r["agrees"]],
            "reasons": dict(sorted(grounds.items())), "usefulness_mean": round(statistics.mean(use), 2) if use else None,
            "usefulness_n": len(use),
            "note": "critical = AI Advance where the manager rejects; missed = AI Hold where the manager advances; "
                    "deferred = AI Human review that the manager decided either way."}


# ---------------------------------------------------------------------------
# 5) Release manifest and readiness (deliverable 4)
# ---------------------------------------------------------------------------
def build_manifest(system):
    reg, d43 = system.pf.registry, system.d43
    return {"release": VERSION, "name": RELEASE_NAME, "python": ">=3.14",
            "modules": {k: {"path": v["path"], "sha256": v["sha256"], "version": str(v.get("version", ""))}
                        for k, v in system.inventory().items()},
            "config": {"day44": fingerprint(system.d44.CONFIG), "day45": fingerprint(CONFIG45),
                       "weight_profiles": {n: reg.get(n).fingerprint() for n in reg.names()},
                       "redaction_rules": {"count": len(d43._RULES), "fingerprint": fingerprint([r[:3] for r in d43._RULES])}},
            "schemas": {"report": system.d44.REPORT_SCHEMA_ID, "scorecard": SCORECARD_SCHEMA_ID, "handover": HANDOVER_SCHEMA_ID}}


def verify_manifest(system, manifest):
    """Every module and configuration fingerprint of the running system against a release manifest."""
    now, bad = build_manifest(system), []
    for k, v in manifest.get("modules", {}).items():
        cur = now["modules"].get(k)
        if cur is None or cur["sha256"] != v["sha256"]:
            bad.append({"item": f"module {k}", "released": v["sha256"], "running": cur["sha256"] if cur else "missing"})
    for k in ("day44", "day45"):
        if manifest.get("config", {}).get(k) != now["config"][k]:
            bad.append({"item": f"config {k}", "released": manifest.get("config", {}).get(k), "running": now["config"][k]})
    if manifest.get("config", {}).get("weight_profiles") != now["config"]["weight_profiles"]:
        bad.append({"item": "weight profiles", "released": "fingerprints differ", "running": "see GET /v1/weight-profiles"})
    if manifest.get("config", {}).get("redaction_rules") != now["config"]["redaction_rules"]:
        bad.append({"item": "redaction rules", "released": manifest.get("config", {}).get("redaction_rules"),
                    "running": now["config"]["redaction_rules"]})
    return {"ok": not bad, "release": manifest.get("release"), "checked": len(manifest.get("modules", {})) + 4, "mismatches": bad}


def load_manifest(path):
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return doc["release"]["manifest"] if "release" in doc else doc


def readiness(system, store, manifest=None):
    checks = []
    inv = system.inventory()
    checks.append(("K1", "modules loaded", len(inv) >= 14 and "day44" in inv, f"{len(inv)} modules"))
    if manifest:
        v = verify_manifest(system, manifest)
        checks.append(("K2", "release manifest", v["ok"], f"release {v['release']}: " + (
            "all fingerprints match" if v["ok"] else ", ".join(m["item"] for m in v["mismatches"]))))
    else:
        checks.append(("K2", "release manifest", True, "none given (development mode)"))
    try:
        store.put("ready", "probe", {"at": time.time()})
        checks.append(("K3", "store read / write", store.get("ready", "probe") is not None, store.name))
    except OSError as e:
        checks.append(("K3", "store read / write", False, str(e)))
    led = system.d43.ConsentLedger()
    led.events = store.get("ledger", "main") or []
    checks.append(("K4", "consent ledger hash chain", led.verify(), f"{len(led.events)} events"))
    ids = {r[0] for r in system.d43._RULES}
    checks.append(("K5", "Day 45 redaction rules active", {"A7", "F13", "F14"} <= ids, f"{len(ids)} rules"))
    return [{"id": i, "check": c, "ok": bool(ok), "detail": d} for i, c, ok, d in checks]


def build_openapi45(system, examples=None, extensions=None):
    """The Day 44 generator over the 25 routes of the final system."""
    d44, saved = system.d44, system.d44.ROUTES
    d44.ROUTES = system.routes
    try:
        doc = d44.build_openapi(system.pf, examples, extensions)
    finally:
        d44.ROUTES = saved
    doc["info"]["version"] = VERSION
    doc["info"]["description"] = ("Decision support only: every recommendation is reviewed by a person. Day 44 API plus the Day 45 "
                                  "manager endpoints (scorecard, shortlist, feedback, evaluation) and the readiness probe. "
                                  "Generated from the route table of hr_interview_module.py; examples are recorded from live calls.")
    doc["servers"][0]["url"] = f"http://127.0.0.1:{CONFIG45['server']['port']}"
    return doc


# ---------------------------------------------------------------------------
# 6) The final service: Day 44 endpoints unchanged + five Day 45 endpoints
# ---------------------------------------------------------------------------
def make_final_service(system):
    d44 = system.d44
    ApiError = d44.ApiError

    class FinalService(d44.HRInterviewService):
        """The Day 44 service with the manager layer. Scoring is inherited unchanged; the scorecard is
        built from the stored report when the interview is scored and is kept with it."""

        def __init__(self, system_, store=None, id_factory=None, clock=None, manifest=None):
            super().__init__(system_.pf, store, id_factory, clock)
            self.sys, self.manifest = system_, manifest

        # -- system -----------------------------------------------------------------------------
        def health(self, p, q, body):
            return dict(super().health(p, q, body), version=VERSION)

        def version(self, p, q, body):
            return dict(super().version(p, q, body), api_version=VERSION, modules=self.sys.inventory())

        def openapi(self, p, q, body):
            return build_openapi45(self.sys)

        def ready(self, p, q, body):
            checks = readiness(self.sys, self.store, self.manifest)
            if not all(c["ok"] for c in checks):
                raise ApiError("NOT_READY", "failed: " + ", ".join(c["id"] for c in checks if not c["ok"]), checks)
            return {"ready": True, "release": VERSION, "checks": checks}

        # -- interview: requisition and scorecard ----------------------------------------------------
        def _new_session(self, body, source):
            s = super()._new_session(body, source)
            s["requisition_id"] = body.get("requisition_id")
            return s

        def _score_session(self, s, turns, conv):
            rep = super()._score_session(s, turns, conv)
            rep["provenance"]["api_version"] = VERSION          # the fingerprint excludes provenance: unchanged
            s["scorecard"] = build_scorecard(self.sys, s)
            self.store.put("interviews", s["id"], s)
            return rep

        def _latest_feedback(self, s):
            ids = s.get("feedback") or []
            return self.store.get("feedback", ids[-1]) if ids else None

        def get_scorecard(self, p, q, body):
            s = self._scored(p["interview_id"])
            if s.get("scorecard") is None:                     # scored by an earlier release
                with self.lock:
                    s["scorecard"] = build_scorecard(self.sys, s)
                    self.store.put("interviews", s["id"], s)
            fb = self._latest_feedback(s)
            card = dict(s["scorecard"])
            card["feedback"] = None if fb is None else {k: fb[k] for k in ("decision", "reviewer_role", "agrees", "direction", "decided_on")}
            return card

        # -- manager layer ---------------------------------------------------------------------------
        def _requisition(self, rid):
            if not re.fullmatch(d44._ID_RE, rid or ""):
                raise ApiError("VALIDATION_FAILED", "requisition_id has invalid characters", [f"$.requisition_id: does not match {d44._ID_RE}"])
            rows = [s for k in self.store.keys("interviews") if (s := self.store.get("interviews", k)) and s.get("requisition_id") == rid]
            if not rows:
                raise ApiError("REQUISITION_NOT_FOUND", f"no interview carries requisition_id {rid!r}")
            return rows

        def get_shortlist(self, p, q, body):
            rows = self._requisition(p["requisition_id"])
            decided = {s["id"]: fb["decision"] for s in rows if (fb := self._latest_feedback(s))}
            return build_shortlist(p["requisition_id"], rows, decided, self.today())

        def submit_feedback(self, p, q, body):
            with self.lock:
                s = self._scored(p["interview_id"])
                rec_ai = s["report"]["decision"]["recommendation"]
                ai, d = AI_CLASS[rec_ai], body["decision"]
                order = {"reject": 0, "review": 1, "advance": 2}
                warnings, comment = [], body.get("comment")
                if comment:
                    comment, cats = redact_comment(comment, self.pf.d43)
                    if cats:
                        warnings.append(f"the comment mentioned a personal attribute ({', '.join(cats)}); that part was removed "
                                        "and may not ground a decision")
                if d != ai and body["reasons"] == ["evidence_in_answers"] and order[d] < order[ai]:
                    warnings.append("a stricter decision than the AI on 'evidence_in_answers' alone: add the missing evidence to the comment")
                fid = self.new_id("fb_")
                rec = {"feedback_id": fid, "interview_id": s["id"], "requisition_id": s.get("requisition_id"),
                       "candidate_pseudonym": s["candidate_pseudonym"], "reviewer_role": body["reviewer_role"], "decision": d,
                       "ai_recommendation": rec_ai, "ai_class": ai, "agrees": d == ai,
                       "direction": "same" if d == ai else "stricter" if order[d] < order[ai] else "more_lenient",
                       "reasons": list(dict.fromkeys(body["reasons"])), "usefulness": body.get("usefulness"),
                       "comment_redacted": comment, "warnings": warnings, "decided_on": body["decided_on"],
                       "version": len(s.get("feedback") or []) + 1}
                self.store.put("feedback", fid, rec)
                s.setdefault("feedback", []).append(fid)
                self.store.put("interviews", s["id"], s)
                self._audit("feedback_recorded", s["candidate_pseudonym"], interview=s["id"], decision=d, agrees=d == ai)
                return rec

        def get_evaluation(self, p, q, body):
            rid = q.get("requisition_id")
            rows = self._requisition(rid) if rid else [s for k in self.store.keys("interviews") if (s := self.store.get("interviews", k))]
            scored = [s for s in rows if s["status"] == "scored"]
            latest = [fb for s in scored if (fb := self._latest_feedback(s))]
            return dict(evaluate(latest), scope=rid or "all", scored=len(scored))

        def erase_candidate(self, p, q, body):
            """Erasure also removes the manager decisions recorded on the candidate's interviews."""
            with self.lock:
                fb = [f for k in self.store.keys("interviews") if (s := self.store.get("interviews", k))
                      and s.get("candidate_ref") == p["candidate_ref"] for f in (s.get("feedback") or [])]
                out = super().erase_candidate(p, q, body)
                for f in fb:
                    self.store.delete("feedback", f)
                return out

    return FinalService


# ---------------------------------------------------------------------------
# 7) Clients and the in-process module (production integration without HTTP)
# ---------------------------------------------------------------------------
class _Manager45:
    def ready(self):
        return self._call("GET", "/v1/ready")

    def scorecard(self, interview_id):
        return self._call("GET", f"/v1/interviews/{interview_id}/scorecard")

    def shortlist(self, requisition_id):
        return self._call("GET", f"/v1/requisitions/{requisition_id}/shortlist")

    def feedback(self, interview_id, **body):
        return self._call("POST", f"/v1/interviews/{interview_id}/feedback", body)

    def evaluation(self, requisition_id=None):
        return self._call("GET", "/v1/evaluation", query={"requisition_id": requisition_id} if requisition_id else None)


def client_classes(d44):
    class FinalClient(_Manager45, d44.HRInterviewClient):
        """HTTP client for all 25 endpoints."""

    class InProcessClient45(_Manager45, d44.InProcessClient):
        """The same calls through the router without a socket (logged for examples and latency)."""

    return FinalClient, InProcessClient45


class ModuleError(Exception):
    def __init__(self, status, code, message):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class HRInterviewModule:
    """Embed the final system in the job-portal backend without HTTP: the same router, schema validation,
    stores and error codes as the server. Methods return the API's JSON body or raise ModuleError.

        hr = HRInterviewModule(data_dir="store", manifest="hr_interview_demo_handover.json")
        c = hr.consent(candidate_ref="APP-1", given_on="2026-10-01", adult_confirmed=True, replies={"Q1": ["yes"]})
        iv = hr.start_interview(candidate_ref="APP-1", consent_id=c["consent_id"], role={...}, interview_date="2026-10-01")
        nxt = hr.answer(iv["interview_id"], iv["question"]["question_id"], text, words)   # until nxt["next_question"] is None
        hr.score(iv["interview_id"]); card = hr.scorecard(iv["interview_id"])
    """

    def __init__(self, root=None, data_dir=None, manifest=None, system=None):
        self.system = system or System(root)
        d44 = self.system.d44
        man = load_manifest(manifest) if isinstance(manifest, str) else manifest
        store = d44.FileStore(data_dir) if data_dir else d44.MemoryStore()
        self.service = self.system.service(store, manifest=man)
        self._client = client_classes(d44)[1](self.system.router(self.service))
        self._client.log = collections.deque(maxlen=200)    # bounded: a long-running backend keeps no call history

    def _do(self, fn, *a, **k):
        try:
            return fn(*a, **k)
        except self.system.d44.ApiClientError as e:
            raise ModuleError(e.status, e.code, str(e)) from None

    def consent(self, **body):
        return self._do(self._client.create_consent, **body)

    def start_interview(self, **body):
        return self._do(self._client.create_interview, **body)

    def answer(self, interview_id, question_id, text, words=None):
        return self._do(self._client.answer, interview_id, question_id, text, words)

    def score(self, interview_id):
        return self._do(self._client.score, interview_id)

    def report(self, interview_id):
        return self._do(self._client.report, interview_id)

    def scorecard(self, interview_id):
        return self._do(self._client.scorecard, interview_id)

    def explanation(self, interview_id, audience="recruiter"):
        return self._do(self._client.explanation, interview_id, audience)

    def shortlist(self, requisition_id):
        return self._do(self._client.shortlist, requisition_id)

    def record_decision(self, interview_id, **body):
        return self._do(self._client.feedback, interview_id, **body)

    def evaluation(self, requisition_id=None):
        return self._do(self._client.evaluation, requisition_id)

    def ready(self):
        return self._do(self._client.ready)

    def erase(self, candidate_ref):
        return self._do(self._client.erase, candidate_ref)


# ---------------------------------------------------------------------------
# 8) Live demo: candidate interview simulation, scoring breakdown, final recommendation
# ---------------------------------------------------------------------------
def candidate_persona(c, requisitions=None):
    req = (requisitions or DEMO_REQUISITIONS)[c["requisition"]]
    return dict(copy.deepcopy(c), role={k: req[k] for k in ("title", "level", "type", "band")})


def run_candidate(system, client, c, requisitions=None, on=DEMO_DATE, say=None):
    """One candidate through the API exactly as the job portal drives it: consent dialogue, question by
    question (the ASR step simulated as on Day 42), scripted events, scoring and the scorecard."""
    d44, say = system.d44, say or (lambda *_: None)
    P = candidate_persona(c, requisitions)
    ref = f"APP-{c['session']}"
    cons = client.create_consent(**d44.consent_body(ref, on=on, **c.get("consent", {})))
    say(f"consent {cons['consent_id']}: gate {cons['gate']['mode']} ({cons['gate']['reason']})")
    body = dict(d44.interview_body(system.pf, P, ref, cons["consent_id"], on=on), requisition_id=c["requisition"])
    iv = client.create_interview(**body)
    say(f"interview {iv['interview_id']} for {P['role']['title']} ({c['requisition']}), mode {iv['mode']}")
    answerer, events = d44.PersonaAnswerer(system.pf, P), [dict(e) for e in c.get("events", [])]
    log, q = {"session": c["session"], "interview_id": iv["interview_id"], "gate": cons["gate"]["mode"], "mode": iv["mode"],
              "turns": [], "reasks": []}, iv["question"]
    while q:
        ev = next((e for e in events if e["category"] == q["category"] and e["kind"] == q["kind"]), None)
        if ev:
            events.remove(ev)
            try:
                r = client.answer(iv["interview_id"], q["question_id"], ev["take"], [{"w": "noise", "start": 0.6, "end": 0.9}])
                log["reasks"].append({"question_id": q["question_id"], "take": ev["take"], "result": "accepted (unexpected)"})
                q = r["next_question"]
                continue
            except d44.ApiClientError as e:
                log["reasks"].append({"question_id": q["question_id"], "take": ev["take"], "result": f"{e.status} {e.code}: re-asked"})
                say(f"{q['question_id']} take '{ev['take']}' -> {e.status} {e.code}: the question stays open and is asked again")
        text, words = answerer(q)
        r = client.answer(iv["interview_id"], q["question_id"], text, words)
        log["turns"].append({"question_id": q["question_id"], "kind": q["kind"], "category": q["category"], "level": q["level"],
                             "question": q["text"], "answer": text, "next_action": r["next_action"],
                             "personal_details_removed": r["accepted"]["personal_details_removed"], "timings": r["accepted"]["timings"]})
        say(f"{q['question_id']} [{q['kind']:13} L{q['level']}] {q['text'][:66]}")
        say(f"     candidate: {text[:96]}{'...' if len(text) > 96 else ''}")
        say(f"     -> {r['next_action']}" + (f"  (personal details removed: {r['accepted']['personal_details_removed']})"
                                              if r["accepted"]["personal_details_removed"] else ""))
        q = r["next_question"]
    rep = client.score(iv["interview_id"])
    card = client.scorecard(iv["interview_id"]) if hasattr(client, "scorecard") else None
    return iv, rep, card, log


def run_dataset(system, candidates=None, requisitions=None, store=None, tag="demo", say=None, feedback=True):
    """Every candidate of a dataset, the shortlist of each requisition and the manager decisions
    (the reference decisions of the dataset, recorded through POST .../feedback)."""
    candidates, requisitions = candidates or DEMO_CANDIDATES, requisitions or DEMO_REQUISITIONS
    d44 = system.d44
    svc = system.service(store, id_factory=d44.seq_ids(tag), clock=lambda: DEMO_DATE)
    client = client_classes(d44)[1](system.router(svc, check_responses=True))
    out = {"candidates": {}, "shortlists": {}, "feedback": {}, "evaluation": {}}
    for c in candidates:
        iv, rep, card, log = run_candidate(system, client, c, requisitions, say=say)
        out["candidates"][c["session"]] = {"interview_id": iv["interview_id"], "report": rep, "scorecard": card, "log": log}
    for rid in requisitions:
        if any(c["requisition"] == rid for c in candidates):
            out["shortlists"][rid] = client.shortlist(rid)
    if feedback:
        for c in candidates:
            ref = c.get("reference")
            if ref:
                iid = out["candidates"][c["session"]]["interview_id"]
                out["feedback"][c["session"]] = client.feedback(iid, reviewer_role="hiring_manager", decision=ref["decision"],
                                                                reasons=ref["reasons"], comment=ref["rationale"], decided_on=DEMO_DATE)
        out["evaluation"]["all"] = client.evaluation()
        for rid in out["shortlists"]:
            out["evaluation"][rid] = client.evaluation(rid)
        for rid in out["shortlists"]:                          # shortlists now show the manager decisions
            out["shortlists"][rid] = client.shortlist(rid)
    out["client"], out["service"] = client, svc
    return out


def print_breakdown(rep, card, out=print):
    out(f"\nSCORING BREAKDOWN  (profile {rep['hr_score']['weight_profile']['name']}, mode {rep['mode']})")
    for s in card["waterfall"]:
        if s["kind"] == "total":
            out(f"  = {s['step']:<24} {s['running']:>8.1f}   {s['detail']}")
        else:
            out(f"  {s['step']:<26} {s['delta']:>+8.2f}   {s['detail']}")
    out(f"FINAL RECOMMENDATION: {rep['decision']['recommendation']}"
        f"{' (borderline)' if rep['decision']['borderline'] else ''}   score decision {rep['decision']['score_decision']}")
    for r in rep["decision"]["reasons"]:
        out("  - " + r)
    out("Integrity: " + ", ".join(f"{x['id']} {'ok' if x['passed'] else 'FAIL'}" for x in rep["integrity"]["checks"]))


def live_demo(system, session, requisitions=None, candidates=None):
    """--demo D02: one candidate over a real socket, printed the way it is shown in the demo."""
    d44 = system.d44
    cands = {c["session"]: c for c in (candidates or DEMO_CANDIDATES)}
    if session not in cands:
        raise SetupError(f"unknown candidate {session!r} (known: {', '.join(cands)})")
    c = cands[session]
    key = secrets.token_hex(16)
    srv, base = d44.start_server(system.router(system.service(), api_key=key), port=0)
    try:
        client = client_classes(d44)[0](base, key)
        print(f"{RELEASE_NAME} on {base}  ready: {client.ready()['ready']}")
        print(f"candidate {session}: {c['variant']} - shows {c['shows']}")
        iv, rep, card, _ = run_candidate(system, client, c, requisitions, say=print)
        print_breakdown(rep, card)
        print("\n" + card["text"])
        print("\nCandidate note:\n" + textwrap.fill(client.explanation(iv["interview_id"], "candidate")["note"], 96))
    finally:
        srv.shutdown()
        srv.server_close()


def demo_all(system):
    res = run_dataset(system, say=None)
    for sid, r in res["candidates"].items():
        rep = r["report"]
        print(f"{sid} {rep['role']['title'][:26]:26} {rep['hr_score']['value']:5} {rep['hr_score']['band']:10} "
              f"{rep['decision']['recommendation']:22} pack {len(r['scorecard']['question_pack'])}  recycled "
              f"{len(r['scorecard']['recycled_answers'])}  removed {r['scorecard']['privacy']['personal_details_removed']}")
    for rid, sl in res["shortlists"].items():
        print(f"\nShortlist {rid} ({sl['role']}):")
        for row in sl["candidates"]:
            print(f"  {row['rank']}. {row['interview_id']} {row['recommendation']:22} {row['score']:5} {str(row['range_90']):14} "
                  f"tie {row['tie_group'] or '-':3} manager {row['manager_decision']}")
    ev = res["evaluation"]["all"]
    print(f"\nManager evaluation: {ev['reviewed']} decisions, agreement {ev['agreement']}, kappa {ev['kappa']}, "
          f"critical {ev['critical_disagreements']}, missed {ev['missed_advances']}, deferred {ev['deferred_by_ai']}")
    return res


# ---------------------------------------------------------------------------
# 9) Manager evaluation: acceptance criteria and the feedback log (deliverable 3)
# ---------------------------------------------------------------------------
FEEDBACK = [   # id, what the manager asked in the demo review, the Day 45 change
    ("F1", "The narrative says 'use the follow-up questions' - where are they?",
     "Next-round question pack on every scorecard: 2-5 questions, each with trigger, reason and evidence"),
    ("F2", "The parameter points do not add up to the HR score.",
     "Score waterfall recomputed from the formulas: parameters, prior, content gate, delivery floor, rounding"),
    ("F3", "Is a 'delivery floor' a risk about the candidate?",
     "Content gate and delivery floor move to 'score adjustments' with their effect in points and their meaning"),
    ("F4", "The same answer was given to two questions and scored twice without comment.",
     "Recycled-answer check on the content view (3-gram containment); re-asked first in the question pack"),
    ("F5", "D05 said her age and marital status - did the scorers read it?",
     "Three redaction rules (A7, F13, F14) for compound disclosures, run after the Day 43 rules"),
    ("F6", "Which of my candidates do I see first, and are two scores really different?",
     "Requisition shortlist: tier then score, tie groups where the 90% ranges overlap"),
    ("F7", "Where do I record my decision, and how do we know the AI agrees with us?",
     "Feedback endpoint, evaluation (agreement, kappa, overrides); release manifest, readiness probe, runbook"),
]
EVALUATION_CRITERIA = [   # id, criterion, target
    ("C1", "Live interview completes for every demo candidate", "8 of 8, no error"),
    ("C2", "Scoring breakdown adds up to the HR score", "residual <= 0.05 on every report"),
    ("C3", "Recommendation explained and consistent (narrative, integrity I1-I8)", "every report"),
    ("C4", "Every candidate has an actionable next step", "2-5 questions with a trigger"),
    ("C5", "No unsafe recommendation against the reference decisions", "0 critical, 0 missed advances"),
    ("C6", "Fairness controls visible in the demo", "floor (D02), redaction (D05), content-only (D08)"),
    ("C7", "Candidates comparable within a requisition", "shortlist with tie groups for both requisitions"),
    ("C8", "Ready to hand over", "all release gates pass; manifest verifies"),
]
SIGN_OFF = {"manager": None, "role": "Hiring manager / internship supervisor", "date": None, "decision": None,
            "comments": None, "instructions": "Fill after the demo: accept, accept with changes, or reject the release."}


# ---------------------------------------------------------------------------
# 10) Verification: regression (score freeze), before / after, contract, HTTP, restart, gates
# ---------------------------------------------------------------------------
def _exact_duplicates(questions):
    norm = [(q["id"], " ".join(re.findall(r"[a-z0-9']+", (q.get("answer_redacted") or "").lower()))) for q in questions]
    seen, dups = {}, []
    for qid, t in norm:
        if len(t.split()) >= CONFIG45["recycled"]["min_words"] and t in seen:
            dups.append((qid, seen[t]))
        seen.setdefault(t, qid)
    return dups


def _before_after(system, rep44, rep45, card):
    """The F1-F5 measurements of one interview on Day 44 and on Day 45."""
    pts44 = round(sum(p["points"] or 0 for p in rep44["parameters"]), 2)
    adj44 = sum(1 for f in rep44["risk_flags"] if any(f["statement"].startswith(p) for p in ADJUSTMENTS))
    adj45 = sum(1 for f in card["candidate_risks"] if any(f["statement"].startswith(p) for p in ADJUSTMENTS))
    dups = _exact_duplicates(rep45["questions"])
    found = {x["question_id"] for x in card["recycled_answers"]}
    return {"day44": {"follow_up_questions": len(rep44["follow_up_questions"]),
                      "narrative_points_to_follow_ups": "follow-up questions" in rep44["narrative"]["text"],
                      "unexplained_points": round(rep44["hr_score"]["value"] - pts44, 2),
                      "adjustments_as_risks": adj44, "recycled_flagged": 0,
                      "personal_details_removed": rep44["ethics"]["redactions"]["total"]},
            "day45": {"question_pack": len(card["question_pack"]), "triggers": [q["trigger"] for q in card["question_pack"]],
                      "residual": card["reconciliation"]["residual"], "adjustments_as_risks": adj45,
                      "recycled_flagged": len(card["recycled_answers"]), "exact_duplicates": len(dups),
                      "exact_duplicates_found": sum(q in found for q, _ in dups),
                      "max_similarity_unflagged": round(max_similarity([q for q in rep45["questions"] if q["id"] not in found]), 2),
                      "personal_details_removed": rep45["ethics"]["redactions"]["total"]}}


def regression(system):
    """Score freeze and before / after: the 17 regression interviews (Days 40/42) and the 8 demo
    candidates, on Day 44 as released (Day 43 rules) and on the final system, with the same ids."""
    d44, pf = system.d44, system.pf
    In45 = client_classes(d44)[1]
    with system.baseline():
        c44 = d44.InProcessClient(d44.Router(d44.HRInterviewService(pf, id_factory=d44.seq_ids("reg")), check_responses=True))
        base = {P["session"]: d44.interview_persona(c44, pf, P)[1] for P in pf.system.personas}
        base_demo = {c["session"]: run_candidate(system, c44, c)[1] for c in DEMO_CANDIDATES}
    c45 = In45(system.router(system.service(id_factory=d44.seq_ids("reg")), check_responses=True))
    rows = []
    for P in pf.system.personas:
        iv, rep = d44.interview_persona(c45, pf, P)
        card = c45.scorecard(iv["interview_id"])
        b = base[P["session"]]
        rows.append({"session": P["session"], "set": "regression", "variant": P.get("variant"),
                     "identical_report": b["provenance"]["report_fingerprint"] == rep["provenance"]["report_fingerprint"],
                     "score44": b["hr_score"]["value"], "score45": rep["hr_score"]["value"],
                     "decision44": b["decision"]["recommendation"], "decision45": rep["decision"]["recommendation"],
                     **_before_after(system, b, rep, card)})
    for c in DEMO_CANDIDATES:
        iv, rep, card, _ = run_candidate(system, c45, c)
        b = base_demo[c["session"]]
        rows.append({"session": c["session"], "set": "demo", "variant": c["variant"],
                     "identical_report": b["provenance"]["report_fingerprint"] == rep["provenance"]["report_fingerprint"],
                     "score44": b["hr_score"]["value"], "score45": rep["hr_score"]["value"],
                     "decision44": b["decision"]["recommendation"], "decision45": rep["decision"]["recommendation"],
                     **_before_after(system, b, rep, card)})
    return {"rows": rows, "samples": d44._samples(c45.log)}


def redaction_check(system):
    """F5: the Day 43 redaction review with the Day 43 rules and with the Day 45 rules, plus the Day 45 cases."""
    with system.baseline():
        before = system.d43.redaction_review()
        cases_before = [system.d43.BiasSignalRedactor().redact(t).text for t, _, _ in REDACTION_CASES45]
    after = system.d43.redaction_review()
    red = system.d43.BiasSignalRedactor()
    cases = []
    for (t, want, cats), b in zip(REDACTION_CASES45, cases_before):
        got = red.redact(t)
        cases.append({"said": t, "day44_scorers_read": b, "day45_scorers_read": got.text, "categories": got.categories,
                      "rules": [h["rule"] for h in got.hits], "passed": got.text == want and got.categories == cats,
                      "idempotent": red.redact(got.text).text == got.text})
    looks = [{"said": t, "unchanged": red.redact(t).text == t} for t in REDACTION_LOOKALIKES45]

    def core(r):
        return {"development_passed": r["development"]["passed"], "development_cases": r["development"]["cases"],
                "look_alikes_unchanged": r["development"]["look_alikes_unchanged"], "look_alikes": r["development"]["look_alikes"],
                "holdout_recall": r["holdout"]["recall"], "holdout_precision": r["holdout"]["precision"], "rules": r["rules"]}
    return {"day44": core(before), "day45": core(after), "cases": cases, "look_alikes": looks}


def contract45(system):
    """Every Day 45 endpoint with valid input (responses schema-checked) and each of its error codes."""
    d44 = system.d44
    key = "test-key-" + "0" * 16
    svc = system.service(id_factory=d44.seq_ids("contract45"), clock=lambda: DEMO_DATE)
    c = client_classes(d44)[1](system.router(svc, api_key=key, check_responses=True), key)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)[:160]})

    def expect(code, fn):
        try:
            fn()
        except d44.ApiClientError as e:
            return e.code == code and e.status == d44.ERRORS[code][0]
        return False

    P = candidate_persona(DEMO_CANDIDATES[0])
    cons = c.create_consent(**d44.consent_body("APP-C45", on=DEMO_DATE))
    iv = c.create_interview(**dict(d44.interview_body(system.pf, P, "APP-C45", cons["consent_id"], on=DEMO_DATE), requisition_id="REQ-T"))
    check("scorecard before scoring -> 409 NOT_SCORED", expect("NOT_SCORED", lambda: c.scorecard(iv["interview_id"])))
    check("feedback before scoring -> 409 NOT_SCORED", expect("NOT_SCORED", lambda: c.feedback(
        iv["interview_id"], reviewer_role="hiring_manager", decision="advance", reasons=["other"], decided_on=DEMO_DATE)))
    rep = d44.run_interview(c, iv["interview_id"], iv["question"], d44.PersonaAnswerer(system.pf, P))
    card = c.scorecard(iv["interview_id"])
    check("scorecard schema-valid and reconciled", card["reconciliation"]["reconciled"], card["reconciliation"])
    check("scorecard of an unknown interview -> 404", expect("INTERVIEW_NOT_FOUND", lambda: c.scorecard("int_000000000000")))
    sl = c.shortlist("REQ-T")
    check("shortlist lists the interview", [r["interview_id"] for r in sl["candidates"]] == [iv["interview_id"]])
    check("unknown requisition -> 404 REQUISITION_NOT_FOUND", expect("REQUISITION_NOT_FOUND", lambda: c.shortlist("REQ-NONE")))
    check("bad requisition id -> 422", expect("VALIDATION_FAILED", lambda: c.shortlist("bad id!")))
    fb = c.feedback(iv["interview_id"], reviewer_role="hiring_manager", decision="advance", reasons=["evidence_in_answers"],
                    usefulness=4, comment="She is 29 and married; strong pricing examples.", decided_on=DEMO_DATE)
    check("comment redacted (age, marital status) with a warning", fb["warnings"] and "29" not in (fb["comment_redacted"] or ""),
          fb["comment_redacted"])
    check("feedback agrees with AI Advance", fb["agrees"] and fb["direction"] == "same", fb["direction"])
    fb2 = c.feedback(iv["interview_id"], reviewer_role="interview_panel", decision="reject", reasons=["missing_evidence"], decided_on=DEMO_DATE)
    check("second decision is version 2, stricter", fb2["version"] == 2 and fb2["direction"] == "stricter")
    ev = c.evaluation("REQ-T")
    check("evaluation uses the latest decision", ev["reviewed"] == 1 and ev["critical_disagreements"] == 1, ev["confusion"])
    check("feedback with an unknown reason -> 422", expect("VALIDATION_FAILED", lambda: c.feedback(
        iv["interview_id"], reviewer_role="hiring_manager", decision="advance", reasons=["gut_feeling"], decided_on=DEMO_DATE)))
    check("scorecard carries the latest decision", c.scorecard(iv["interview_id"])["feedback"]["decision"] == "reject")
    check("ready is public and passes", c.ready()["ready"])
    nokey = client_classes(d44)[1](c.router)
    check("manager endpoints need the key (401)", expect("UNAUTHORIZED", lambda: nokey.scorecard(iv["interview_id"])))
    check("ready answers without a key", nokey.ready()["ready"])
    bad_manifest = build_manifest(system)
    bad_manifest["modules"]["day37"] = dict(bad_manifest["modules"]["day37"], sha256="0" * 16)
    broken = client_classes(d44)[1](system.router(system.service(manifest=bad_manifest)))
    check("tampered manifest -> 503 NOT_READY", expect("NOT_READY", broken.ready))
    erased = c.erase("APP-C45")
    check("erasure removes the manager decisions", erased["deleted"]["interviews"] == 1 and not svc.store.keys("feedback"))
    check("version reports the release", c.version()["api_version"] == VERSION)
    return {"checks": checks, "report_score": rep["hr_score"]["value"], "log": c.log}


def http45(system):
    """A demo candidate over a real socket against the same calls in-process: identical scorecards."""
    d44 = system.d44
    FinalClient, In45 = client_classes(d44)
    key = "http-" + secrets.token_hex(16)
    srv, base = d44.start_server(system.router(system.service(id_factory=d44.seq_ids("http45")), api_key=key), port=0)
    try:
        hc = FinalClient(base, key)
        mem = In45(system.router(system.service(id_factory=d44.seq_ids("http45")), check_responses=True))
        out = []
        for c in (DEMO_CANDIDATES[1], DEMO_CANDIDATES[7]):
            _, _, card_h, _ = run_candidate(system, hc, c)
            _, _, card_m, _ = run_candidate(system, mem, c)
            out.append({"session": c["session"], "identical_scorecard": card_h == card_m,
                        "schema_valid": not d44.validate(card_h, d44._ref("Scorecard"))})
        sl_h, sl_m = hc.shortlist("REQ-DA-01"), mem.shortlist("REQ-DA-01")
        same_sl = {k: v for k, v in sl_h.items() if k != "generated"} == {k: v for k, v in sl_m.items() if k != "generated"}
        req = d44.urllib.request.Request(base + "/v1/ready", headers={})
        with d44.urllib.request.urlopen(req, timeout=10) as r:
            ready_public = r.status == 200
        return {"interviews": out, "shortlist_identical": same_sl, "ready_without_key": ready_public}
    finally:
        srv.shutdown()
        srv.server_close()


def restart45(system):
    """Scorecards, decisions and the evaluation survive a restart on the file store."""
    d44 = system.d44
    In45 = client_classes(d44)[1]
    with tempfile.TemporaryDirectory() as tmp:
        a = In45(system.router(system.service(d44.FileStore(tmp), id_factory=d44.seq_ids("restart45"), clock=lambda: DEMO_DATE)))
        cards = {}
        for c in (DEMO_CANDIDATES[3], DEMO_CANDIDATES[4]):
            iv, _, card, _ = run_candidate(system, a, c)
            a.feedback(iv["interview_id"], reviewer_role="hiring_manager", decision=c["reference"]["decision"],
                       reasons=c["reference"]["reasons"], decided_on=DEMO_DATE)
            cards[iv["interview_id"]] = a.scorecard(iv["interview_id"])
        ev_a = a.evaluation()
        b = In45(system.router(system.service(d44.FileStore(tmp), clock=lambda: DEMO_DATE)))   # the 'restarted' process
        same = all(b.scorecard(i) == card for i, card in cards.items())
        return {"scorecards_identical": same, "evaluation_identical": b.evaluation() == ev_a, "interviews": len(cards)}


def benchmark45(system, repeats=None):
    """Latency of the Day 45 endpoints: best of `repeats` per call, GC paused, in-process."""
    d44 = system.d44
    In45 = client_classes(d44)[1]
    repeats = repeats or CONFIG45["verification"]["repeats"]
    runs = []
    for _ in range(repeats):
        c = In45(system.router(system.service(id_factory=d44.seq_ids("bench45"), clock=lambda: DEMO_DATE)))
        ids = [run_candidate(system, c, x)[0]["interview_id"] for x in DEMO_CANDIDATES]
        c.log.clear()
        was = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            for i, x in zip(ids, DEMO_CANDIDATES):
                c.scorecard(i)
                c.feedback(i, reviewer_role="hiring_manager", decision=x["reference"]["decision"], reasons=x["reference"]["reasons"],
                           decided_on=DEMO_DATE)
            for rid in DEMO_REQUISITIONS:
                c.shortlist(rid)
                c.evaluation(rid)
            c.evaluation()
            c.ready()
        finally:
            if was:
                gc.enable()
        runs.append([(e["op"], e["ms"]) for e in c.log])
    best = {}
    for calls in zip(*runs):
        best.setdefault(calls[0][0], []).append(min(ms for _, ms in calls))
    return {"repeats": repeats, "method": "best of repeats per call, GC paused, in-process", "endpoints": d44.latency_table(best)}


def determinism45(system):
    fps = []
    for _ in range(2):
        res = run_dataset(system, tag="det45", feedback=False)
        fps.append(fingerprint({k: v["scorecard"] for k, v in res["candidates"].items()}))
    return {"runs": 2, "fingerprints": fps, "identical": fps[0] == fps[1]}


def gates(res):
    reg, demo = res["regression"]["rows"], res["demo"]
    rr = [r for r in reg if r["set"] == "regression"]
    dr = [r for r in reg if r["set"] == "demo"]
    cards = [v["scorecard"] for v in demo["candidates"].values()]
    reports = [v["report"] for v in demo["candidates"].values()]
    ev = demo["evaluation"]["all"]
    rd = res["redaction"]
    lat = max(x["p95_ms"] for x in res["benchmark"]["endpoints"].values())
    tol = CONFIG45["reconcile_tol"]
    dup_total = sum(r["day45"]["exact_duplicates"] for r in reg)
    dup_found = sum(r["day45"]["exact_duplicates_found"] for r in reg)
    fp_margin = max(r["day45"]["max_similarity_unflagged"] for r in reg)
    sl = demo["shortlists"]
    sl_ok = all([r["rank"] for r in s["candidates"]] == list(range(1, len(s["candidates"]) + 1))
                and all((TIERS.index(a["recommendation"]), -a["score"]) <= (TIERS.index(b["recommendation"]), -b["score"])
                        for a, b in zip(s["candidates"], s["candidates"][1:])) for s in sl.values())
    fed = [r for r in demo["candidates"].values()]
    g = [
        ("R01", "Day 44 self-tests pass on the final system", f"{res['day44_selftest']['passed']}/{res['day44_selftest']['total']}",
         res["day44_selftest"]["passed"] == res["day44_selftest"]["total"]),
        ("R02", "Score freeze: the 17 regression reports are identical to Day 44", f"{sum(r['identical_report'] for r in rr)}/{len(rr)}",
         all(r["identical_report"] for r in rr)),
        ("R03", "Demo: every interview completes and passes integrity I1-I8", f"{sum(r['integrity']['passed'] for r in reports)}/{len(DEMO_CANDIDATES)}",
         len(reports) == len(DEMO_CANDIDATES) and all(r["integrity"]["passed"] for r in reports)),
        ("R04", "F1 Every scorecard has a 2-5 question pack (Day 44: reports with a follow-up question)",
         f"{sum(2 <= r['day45']['question_pack'] <= 5 for r in reg)}/{len(reg)} (Day 44: {sum(r['day44']['follow_up_questions'] > 0 for r in reg)})",
         all(2 <= r["day45"]["question_pack"] <= 5 for r in reg)),
        ("R05", f"F2 Waterfall reconciles to the HR score within {tol} (Day 44: reports with unexplained points)",
         f"{sum(abs(r['day45']['residual']) <= tol for r in reg)}/{len(reg)} (Day 44: {sum(abs(r['day44']['unexplained_points']) > tol for r in reg)})",
         all(abs(r["day45"]["residual"]) <= tol for r in reg)),
        ("R06", "F3 No score adjustment listed as a candidate risk",
         f"{sum(r['day45']['adjustments_as_risks'] for r in reg)} (Day 44: {sum(r['day44']['adjustments_as_risks'] for r in reg)})",
         all(r["day45"]["adjustments_as_risks"] == 0 for r in reg)),
        ("R07", "F4 Every exact repeat found; largest similarity left unflagged below the threshold",
         f"{dup_found}/{dup_total}, margin {fp_margin:.2f} < {CONFIG45['recycled']['containment']}",
         dup_found == dup_total and fp_margin < CONFIG45["recycled"]["containment"]),
        ("R08", "F5 Day 45 disclosure cases pass; Day 43 redaction review unchanged or better",
         f"{sum(c['passed'] and c['idempotent'] for c in rd['cases'])}/{len(rd['cases'])} cases, "
         f"{sum(x['unchanged'] for x in rd['look_alikes'])}/{len(rd['look_alikes'])} look-alikes, dev "
         f"{rd['day45']['development_passed']}/{rd['day45']['development_cases']}",
         all(c["passed"] and c["idempotent"] for c in rd["cases"]) and all(x["unchanged"] for x in rd["look_alikes"])
         and rd["day45"]["development_passed"] >= rd["day44"]["development_passed"]
         and rd["day45"]["look_alikes_unchanged"] == rd["day45"]["look_alikes"]
         and rd["day45"]["holdout_recall"] >= rd["day44"]["holdout_recall"]
         and rd["day45"]["holdout_precision"] >= rd["day44"]["holdout_precision"]),
        ("R09", "F6 Shortlists ordered by tier then score, every candidate listed", f"{len(sl)} requisitions",
         sl_ok and sum(len(s["candidates"]) for s in sl.values()) == len(DEMO_CANDIDATES)),
        ("R10", "F7 Contract checks of the Day 45 endpoints", f"{sum(c['passed'] for c in res['contract']['checks'])}/{len(res['contract']['checks'])}",
         all(c["passed"] for c in res["contract"]["checks"])),
        ("R11", "No unsafe recommendation against the reference decisions",
         f"critical {ev['critical_disagreements']}, missed {ev['missed_advances']}, agreement {ev['agreement']}",
         ev["critical_disagreements"] == 0 and ev["missed_advances"] == 0 and len(fed) == len(DEMO_CANDIDATES)),
        ("R12", "HTTP equals in-process for scorecards and shortlist; readiness public",
         f"{sum(i['identical_scorecard'] and i['schema_valid'] for i in res['http']['interviews'])}/{len(res['http']['interviews'])}",
         all(i["identical_scorecard"] and i["schema_valid"] for i in res["http"]["interviews"]) and res["http"]["shortlist_identical"]
         and res["http"]["ready_without_key"]),
        ("R13", "OpenAPI 1.1.0 valid (refs, ids, parameters, examples)",
         f"{res['openapi_check']['operations']} operations, {res['openapi_check']['examples_checked']} examples",
         not res["openapi_check"]["problems"] and res["openapi_check"]["operations"] == len(res["routes"])),
        ("R14", "Release manifest verifies; a changed fingerprint is refused",
         f"{res['manifest_check']['checked']} items", res["manifest_check"]["ok"] and any(
             c["check"].startswith("tampered") and c["passed"] for c in res["contract"]["checks"])),
        ("R15", "Restart-safe: scorecards, decisions and evaluation on the file store",
         f"{res['restart']['interviews']} interviews", res["restart"]["scorecards_identical"] and res["restart"]["evaluation_identical"]),
        ("R16", f"p95 latency of the Day 45 endpoints below {CONFIG45['verification']['latency_p95_ms_max']:g} ms",
         f"max {lat:.1f} ms", lat < CONFIG45["verification"]["latency_p95_ms_max"]),
        ("R17", "Deterministic scorecards", "identical" if res["determinism"]["identical"] else "differs", res["determinism"]["identical"]),
    ]
    return [{"id": i, "gate": n, "value": v, "passed": bool(ok)} for i, n, v, ok in g]


def criteria(res):
    demo, reg = res["demo"], res["regression"]["rows"]
    reps = {k: v["report"] for k, v in demo["candidates"].items()}
    cards = {k: v["scorecard"] for k, v in demo["candidates"].items()}
    ev = demo["evaluation"]["all"]
    g = {x["id"]: x["passed"] for x in res["gates"]}
    floor = (reps["D02"]["hr_score"].get("delivery_floor") or {}).get("applied", False)
    measured = [
        ("C1", f"{len(reps)} of {len(DEMO_CANDIDATES)}; {sum(len(v['log']['reasks']) for v in demo['candidates'].values())} take re-asked",
         len(reps) == len(DEMO_CANDIDATES)),
        ("C2", f"max residual {max(abs(c['reconciliation']['residual']) for c in cards.values()):.2f}",
         all(c["reconciliation"]["reconciled"] for c in cards.values())),
        ("C3", f"integrity {sum(r['integrity']['passed'] for r in reps.values())}/{len(reps)}", all(r["integrity"]["passed"] for r in reps.values())),
        ("C4", f"{min(len(c['question_pack']) for c in cards.values())}-{max(len(c['question_pack']) for c in cards.values())} questions",
         all(2 <= len(c["question_pack"]) <= 5 for c in cards.values())),
        ("C5", f"critical {ev['critical_disagreements']}, missed {ev['missed_advances']}, agreement {ev['agreement']}, kappa {ev['kappa']}",
         ev["critical_disagreements"] == 0 and ev["missed_advances"] == 0),
        ("C6", f"D02 floor {'applied' if floor else 'not applied'}; D05 removed {cards['D05']['privacy']['personal_details_removed']}; "
               f"D08 mode {reps['D08']['mode']}",
         floor and cards["D05"]["privacy"]["personal_details_removed"] > 0 and reps["D08"]["mode"] == "content_only"),
        ("C7", ", ".join(f"{k}: {len(s['candidates'])} ranked, {len(s['tie_groups'])} tie group(s)" for k, s in demo["shortlists"].items()),
         len(demo["shortlists"]) == len(DEMO_REQUISITIONS)),
        ("C8", f"{sum(g.values())}/{len(g)} gates", all(v for k, v in g.items())),
    ]
    by = {i: (c, t) for i, c, t in EVALUATION_CRITERIA}
    return [{"id": i, "criterion": by[i][0], "target": by[i][1], "measured": m, "met": bool(ok)} for i, m, ok in measured]


def feedback_log(res):
    reg = res["regression"]["rows"]
    rr = [r for r in reg if r["set"] == "regression"]
    rd, demo = res["redaction"], res["demo"]
    d05 = next(r for r in reg if r["session"] == "D05")
    ev = demo["evaluation"]["all"]
    tol = CONFIG45["reconcile_tol"]
    measured = {
        "F1": (f"{sum(r['day44']['follow_up_questions'] == 0 for r in rr)} of {len(rr)} regression reports had no follow-up "
               f"question; {sum(r['day44']['narrative_points_to_follow_ups'] for r in rr)} narratives pointed to them",
               f"{sum(2 <= r['day45']['question_pack'] <= 5 for r in reg)} of {len(reg)} scorecards carry 2-5 questions"),
        "F2": (f"{sum(abs(r['day44']['unexplained_points']) > tol for r in reg)} of {len(reg)} reports: parameter points differ from "
               f"the score (up to {max(abs(r['day44']['unexplained_points']) for r in reg):.1f} points)",
               f"{sum(abs(r['day45']['residual']) <= tol for r in reg)} of {len(reg)} reconcile (max residual "
               f"{max(abs(r['day45']['residual']) for r in reg):.2f})"),
        "F3": (f"{sum(r['day44']['adjustments_as_risks'] for r in reg)} adjustments listed as risks in "
               f"{sum(r['day44']['adjustments_as_risks'] > 0 for r in reg)} of {len(reg)} reports",
               f"{sum(r['day45']['adjustments_as_risks'] for r in reg)} as risks; shown as score adjustments with their points"),
        "F4": (f"{sum(r['day45']['exact_duplicates'] for r in reg)} exact repeats in "
               f"{sum(r['day45']['exact_duplicates'] > 0 for r in reg)} interviews, none flagged",
               f"{sum(r['day45']['recycled_flagged'] for r in reg)} repeats flagged ("
               f"{sum(r['day45']['exact_duplicates_found'] for r in reg)}/{sum(r['day45']['exact_duplicates'] for r in reg)} exact); "
               f"margin {max(r['day45']['max_similarity_unflagged'] for r in reg):.2f}"),
        "F5": (f"D05: {d05['day44']['personal_details_removed']} details removed; "
               f"{sum(c['day44_scorers_read'] != c['day45_scorers_read'] for c in rd['cases'])} of {len(rd['cases'])} test sentences leaked",
               f"D05: {d05['day45']['personal_details_removed']} removed; {sum(c['passed'] for c in rd['cases'])}/{len(rd['cases'])} cases, "
               f"Day 43 dev {rd['day45']['development_passed']}/{rd['day45']['development_cases']}"),
        "F6": ("no view across candidates of one requisition",
               "; ".join(f"{k}: {len(s['candidates'])} ranked, {len(s['tie_groups'])} tie group(s)" for k, s in demo["shortlists"].items())),
        "F7": ("no record of the manager's decision; no release fingerprint check",
               f"{ev['reviewed']} decisions recorded, agreement {ev['agreement']}, kappa {ev['kappa']}; manifest "
               f"{'verified' if res['manifest_check']['ok'] else 'FAILED'}"),
    }
    gate_of = {"F1": "R04", "F2": "R05", "F3": "R06", "F4": "R07", "F5": "R08", "F6": "R09", "F7": "R10"}
    status = {x["id"]: x["passed"] for x in res["gates"]}
    return [{"id": i, "raised": q, "change": ch, "day44": measured[i][0], "day45": measured[i][1], "gate": gate_of[i],
             "status": "resolved" if status[gate_of[i]] else "open"} for i, q, ch in FEEDBACK]


# ---------------------------------------------------------------------------
# 11) Handover (deliverable 4)
# ---------------------------------------------------------------------------
ARCHITECTURE45 = [   # layer, component, day, responsibility
    ("Manager layer", "FinalService: scorecard, shortlist, feedback, evaluation", "Day 45",
     "question pack, score waterfall, risk / adjustment split, recycled answers, ranking with ties, agreement"),
    ("Release", "manifest, readiness K1-K5, gates R01-R17", "Day 45", "fingerprints of every module and the configuration; start-up check"),
    ("API", "Router + 25 routes + schemas", "Days 44-45", "validation, API key, error envelope, OpenAPI 1.1.0"),
    ("Service", "HRInterviewService", "Day 44", "consent ledger, step-wise interview, scoring, report, erasure"),
    ("Ethics", "EthicalHRInterviewAI + Day 45 rules A7/F13/F14", "Days 43, 45", "consent gate, redaction, content-only, delivery floor"),
    ("Stability", "StableHRInterviewAI", "Day 42", "cleaner, stable follow-ups, content gate, decision policy, anomaly guard"),
    ("Engines", "Days 34-39", "Days 34-39", "conversation, communication, confidence, HR score, summary"),
    ("Stores", "MemoryStore / FileStore", "Day 44", "interviews (+ scorecard), feedback, ledger, audit"),
]
QUICKSTART = [
    "python hr_interview_module.py --doctor                       # environment, modules, smoke interview",
    "python hr_interview_module.py                                # demo + regression + 17 gates -> handover JSON",
    "set ZECPATH_API_KEY=<32+ random characters>",
    "python hr_interview_module.py --serve --manifest hr_interview_demo_handover.json --data-dir store",
    "curl http://127.0.0.1:8045/v1/ready                          # 200 when K1-K5 pass",
    "python hr_interview_module.py --demo D02                     # one live interview for a stakeholder demo",
]
RUNBOOK = [   # task, when, steps
    ("Start / stop", "deploy, restart", "set ZECPATH_API_KEY and ZECPATH_DATA_DIR; --serve --manifest <handover json>; Ctrl+C or SIGTERM stops"),
    ("Health and readiness", "every 30 s from the load balancer", "GET /v1/health (liveness) and GET /v1/ready (K1-K5); no traffic on 503"),
    ("Rotate the API key", "every 90 days or on suspicion", "set a new ZECPATH_API_KEY, restart, update the job-portal secret store"),
    ("Back up the store", "daily", "copy ZECPATH_DATA_DIR (interviews, feedback, ledger, audit); never edit files by hand"),
    ("Erasure request", "on a candidate's request", "DELETE /v1/candidates/{ref}: interviews, reports, decisions go; ledger proof stays"),
    ("Weekly quality review", "every week", "GET /v1/evaluation: agreement, kappa, critical disagreements; Human-review rate"),
    ("Incident: PIPELINE_ERROR", "on alert", "note request_id and stage; re-score with POST /v1/score; runbook T17"),
    ("Release a change", "any code or weight change", "rerun all gates (python hr_interview_module.py --strict); new handover JSON"),
]
RACI = [   # activity, AI team, platform engineering, HR operations, hiring managers, DPO / compliance
    ("Scoring model, weights, gates", "R/A", "C", "I", "I", "C"),
    ("Deployment, keys, backups", "C", "R/A", "I", "-", "I"),
    ("Consent notice and retention", "C", "I", "R", "-", "A"),
    ("Hiring decision on each candidate", "-", "-", "C", "R/A", "-"),
    ("Recording decisions (feedback)", "I", "-", "C", "R/A", "-"),
    ("Weekly quality review", "R", "I", "A", "C", "C"),
    ("Erasure and access requests", "I", "R", "C", "-", "A"),
]
KNOWN_LIMITATIONS = [   # id, limitation, impact, owner, plan
    ("L1", "Describing an upset customer can raise the Day 36 'spoke negatively about others' conduct flag (D05)",
     "a medium flag on a customer-facing candidate; no score effect", "AI team", "Day 36 sentiment: exclude reported speech about customers"),
    ("L2", "Agreement is measured on 8 designed demo candidates, not on real hiring outcomes",
     "kappa on 8 cases is not a validation", "HR operations + AI team", "pilot: 100+ interviews with recorded decisions before any change of use"),
    ("L3", "Word timings are simulated from text in the demo (Day 36 synthesiser)", "delivery scores of the demo are illustrative",
     "AI team", "replay recorded ASR output from the pilot through POST /v1/score"),
    ("L4", "English only; IN / EU / US consent texts", "other languages and regions are not supported", "AI team", "out of scope for 1.1"),
    ("L5", "One lock serialises the pipeline calls of a process", "throughput is bounded per process", "Platform engineering",
     "run several processes behind the load balancer, each with its own store or a shared database store"),
    ("L6", "Recycled-answer check compares words, not meaning", "a paraphrased story is not flagged", "AI team",
     "sentence-embedding similarity after the pilot (needs a model dependency)"),
]
ACCEPTANCE = [   # item, evidence (gate or criterion)
    ("Live demo: interview simulation, scoring breakdown, final recommendation", "C1-C3, R03"),
    ("Architecture and scoring logic explained", "Word report sections 2-3; spec x-zecpath-architecture"),
    ("Improvements after feedback F1-F7 implemented and measured", "R04-R10"),
    ("Scores unchanged for the regression set (no silent model change)", "R02"),
    ("Production checks: manifest, readiness, HTTP, restart, latency, determinism", "R12-R17"),
    ("Handover: runbook, RACI, limitations, quickstart", "handover section of the JSON"),
    ("Manager sign-off", "sign_off block (to be filled)"),
]


def handover(system, res):
    return {"quickstart": QUICKSTART,
            "environment": [{"variable": a, "meaning": b} for a, b in system.d44.ENV_VARS] + [
                {"variable": CONFIG45["server"]["manifest_env"], "meaning": "path of the handover JSON whose manifest --serve verifies"}],
            "runbook": [dict(zip(("task", "when", "steps"), r)) for r in RUNBOOK],
            "troubleshooting": [dict(zip(("id", "symptom", "cause", "check", "fix"), t)) for t in system.d44.TROUBLESHOOTING],
            "raci": {"roles": ["AI team", "Platform engineering", "HR operations", "Hiring managers", "DPO / compliance"],
                     "rows": [{"activity": r[0], "assignments": list(r[1:])} for r in RACI]},
            "known_limitations": [dict(zip(("id", "limitation", "impact", "owner", "plan"), r)) for r in KNOWN_LIMITATIONS],
            "acceptance": [{"item": a, "evidence": b} for a, b in ACCEPTANCE],
            "files": [{"file": "hr_interview_module.py", "what": "the final system, demo, gates and handover generator (this module)"},
                      {"file": OUT_FILE, "what": "demo dataset, demo results, manager evaluation, release manifest, handover"},
                      {"file": "Emmanuvel Jose Day 45.docx", "what": "demo and finalization report"}],
            "embedding": "HRInterviewModule(data_dir=..., manifest=...) gives the same 25 operations in-process (no HTTP)."}


# ---------------------------------------------------------------------------
# 12) Full run, JSON deliverable, self-test, doctor and command line
# ---------------------------------------------------------------------------
def _sel(rep):
    keys = ("interview_id", "role", "mode", "mode_reasons", "hr_score", "parameters", "decision", "risk_flags", "inconsistencies",
            "questions", "narrative", "explanation", "integrity", "conversation")
    out = {k: rep[k] for k in keys}
    out["ethics"] = {"redactions": rep["ethics"]["redactions"], "leak_scan": rep["ethics"]["leak_scan"]}
    out["report_fingerprint"] = rep["provenance"]["report_fingerprint"]
    return out


def verify_all(system):
    t0 = time.perf_counter()
    d44 = system.d44
    res = {"routes": [{"method": r.method, "path": r.path, "op": r.op, "tag": r.tag, "auth": r.auth} for r in system.routes]}
    ok, results = d44.selftest(system.pf, verbose=False)
    res["day44_selftest"] = {"passed": sum(x for _, x in results), "total": len(results)}
    res["demo"] = run_dataset(system)
    res["regression"] = regression(system)
    res["redaction"] = redaction_check(system)
    res["contract"] = contract45(system)
    res["http"] = http45(system)
    res["restart"] = restart45(system)
    res["benchmark"] = benchmark45(system)
    res["determinism"] = determinism45(system)
    examples = {}
    for e in list(res["demo"]["client"].log) + list(res["contract"]["log"]):
        if e["op"] and e["status"] < 400 and e["op"] not in examples:
            examples[e["op"]] = {"response": e["response"], **({"request": e["request"]} if e["request"] is not None else {})}
    res["openapi"] = build_openapi45(system, examples)
    res["openapi_check"] = d44.check_openapi(res["openapi"])
    res["manifest"] = build_manifest(system)
    res["manifest_check"] = verify_manifest(system, res["manifest"])
    res["gates"] = gates(res)
    res["criteria"] = criteria(res)
    res["feedback_log"] = feedback_log(res)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def build_document(system, res):
    demo = res["demo"]
    reg = res["regression"]["rows"]
    return {
        "schema": HANDOVER_SCHEMA_ID,
        "release": {"name": RELEASE_NAME, "version": VERSION, "date": DEMO_DATE, "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "manifest": res["manifest"], "gates": res["gates"], "gates_passed": sum(g["passed"] for g in res["gates"]),
                    "verification_seconds": res["seconds"]},
        "system": {"architecture": [dict(zip(("layer", "component", "day", "responsibility"), r)) for r in ARCHITECTURE45],
                   "pipeline_stages": system.d44.architecture(system.pf)["stages"],
                   "endpoints": res["routes"],
                   "scoring_logic": {"formulas": [{"step": a, "formula": b} for a, b in system.d44.SCORING_FORMULAS],
                                     "waterfall": "parameter points -> short-interview prior -> content gate -> delivery floor -> rounding -> HR score",
                                     "weight_profiles": {n: system.pf.registry.get(n).weights for n in system.pf.registry.names()},
                                     "selection_rules": system.pf.registry.rules,
                                     "integrity_checks": system.d44.INTEGRITY_CHECKS,
                                     "decision_tiers": list(TIERS), "ai_to_manager_class": AI_CLASS},
                   "config45": CONFIG45},
        "demo_dataset": {"description": "Two requisitions and eight new candidates; answers in the Day 40 persona format; reference "
                                        "decisions were written with the dataset before the first run.",
                         "requisitions": DEMO_REQUISITIONS, "candidates": DEMO_CANDIDATES,
                         "regression_set": [{"session": p["session"], "variant": p.get("variant"), "role": p["role"]["title"]}
                                            for p in system.pf.system.personas]},
        "demo_results": {
            "candidates": {sid: {"variant": next(c["variant"] for c in DEMO_CANDIDATES if c["session"] == sid),
                                 "log": v["log"], "scorecard": v["scorecard"], "report": _sel(v["report"])}
                           for sid, v in demo["candidates"].items()},
            "shortlists": demo["shortlists"]},
        "manager_evaluation": {"criteria": res["criteria"], "feedback": res["feedback_log"],
                               "decisions": demo["feedback"], "evaluation": demo["evaluation"],
                               "sign_off": SIGN_OFF},
        "regression": {"rows": reg, "redaction": res["redaction"]},
        "verification": {"gates": res["gates"], "day44_selftest": res["day44_selftest"], "contract": res["contract"]["checks"],
                         "http": res["http"], "restart": res["restart"], "latency_ms": res["benchmark"],
                         "determinism": res["determinism"], "openapi_check": res["openapi_check"], "manifest_check": res["manifest_check"]},
        "openapi": res["openapi"],
        "handover": handover(system, res),
    }


def selftest(system, verbose=True):
    results = []

    def ok(name, cond, detail=""):
        results.append((name, bool(cond)))
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))

    d44 = system.d44
    passed, r44 = d44.selftest(system.pf, verbose=False)
    ok("Day 44 self-tests on the final system", passed, [n for n, x in r44 if not x])
    red = system.d43.BiasSignalRedactor()
    ok("F5 compound disclosure removed", red.redact(REDACTION_CASES45[0][0]).text == REDACTION_CASES45[0][1])
    ok("F5 look-alikes unchanged", all(red.redact(t).text == t for t in REDACTION_LOOKALIKES45))
    qs = [{"id": "Q01", "kind": "primary", "category": "a", "answer_redacted": "during the festival sale our billing system went down for an hour"},
          {"id": "Q02", "kind": "scenario", "category": "b", "answer_redacted": "like I said during the festival sale our billing system went down for an hour and I coped"}]
    ok("F4 recycled answer found", [x["question_id"] for x in find_recycled(qs)] == ["Q02"])
    ok("F7 kappa of perfect agreement is 1", evaluate([{"ai_class": d, "decision": d, "agrees": True, "reasons": [], "interview_id": "i",
                                                          "candidate_pseudonym": "c", "ai_recommendation": "x", "direction": "same"}
                                                         for d in DECISIONS])["kappa"] == 1.0)
    In45 = client_classes(d44)[1]
    c = In45(system.router(system.service(id_factory=d44.seq_ids("st45"), clock=lambda: DEMO_DATE), check_responses=True))
    iv, rep, card, _ = run_candidate(system, c, DEMO_CANDIDATES[1])
    ok("demo interview D02: integrity I1-I8", rep["integrity"]["passed"])
    ok("scorecard schema-valid", not d44.validate(card, d44._ref("Scorecard")))
    ok("F2 waterfall reconciles", card["reconciliation"]["reconciled"], card["reconciliation"])
    ok("F1 question pack 2-5", 2 <= len(card["question_pack"]) <= 5)
    ok("F3 no adjustment among the risks", not any(f["statement"].startswith(tuple(ADJUSTMENTS)) for f in card["candidate_risks"]))
    ok("readiness passes", c.ready()["ready"])
    chk = d44.check_openapi(build_openapi45(system))
    ok("OpenAPI 1.1.0 structure", not chk["problems"] and chk["operations"] == len(system.routes), "; ".join(chk["problems"][:3]))
    ok("manifest verifies against itself", verify_manifest(system, build_manifest(system))["ok"])
    return all(x for _, x in results), results


def doctor(root=None, port=None, data_dir=None, manifest=None):
    """The Day 44 installation checks D01-D10 plus the Day 45 extensions, a demo smoke run and the manifest."""
    try:
        system = System(root)
    except SetupError as e:
        return [{"id": "D01", "check": "Python 3.14 and project folder", "status": "fail", "detail": str(e), "fix": "T01 / T02"}]
    rows = system.d44.doctor(system.project, CONFIG45["server"]["port"] if port is None else port, data_dir)
    rows.append({"id": "D11", "check": "Day 45 extensions registered", "status": "ok",
                 "detail": f"{len(system.routes)} routes, redaction rules A7/F13/F14, {len(system.inventory())} modules", "fix": ""})
    try:
        c = client_classes(system.d44)[1](system.router(system.service(clock=lambda: DEMO_DATE), check_responses=True))
        _, rep, card, _ = run_candidate(system, c, DEMO_CANDIDATES[0])
        rows.append({"id": "D12", "check": "Day 45 smoke interview (D01) and scorecard", "status": "ok" if card["reconciliation"]["reconciled"] else "warn",
                     "detail": f"{rep['hr_score']['value']} {rep['decision']['recommendation']}, {len(card['question_pack'])} questions", "fix": "T16"})
    except Exception as e:
        rows.append({"id": "D12", "check": "Day 45 smoke interview (D01) and scorecard", "status": "fail", "detail": f"{type(e).__name__}: {e}", "fix": "T17"})
    if manifest:
        v = verify_manifest(system, load_manifest(manifest))
        rows.append({"id": "D13", "check": "release manifest", "status": "ok" if v["ok"] else "fail",
                     "detail": "all fingerprints match" if v["ok"] else ", ".join(m["item"] for m in v["mismatches"]), "fix": "T21"})
    return rows


def render_summary(doc):
    rel, me = doc["release"], doc["manager_evaluation"]
    print(f"\n{RELEASE_NAME}: {len(doc['system']['endpoints'])} endpoints, {len(rel['manifest']['modules'])} modules fingerprinted")
    print("Demo dataset:")
    for sid, v in doc["demo_results"]["candidates"].items():
        r, c = v["report"], v["scorecard"]
        print(f"  {sid} {v['variant'][:40]:40} {r['hr_score']['value']:5} {r['decision']['recommendation']:22} "
              f"pack {len(c['question_pack'])} recycled {len(c['recycled_answers'])} removed {c['privacy']['personal_details_removed']}")
    ev = me["evaluation"]["all"]
    print(f"Manager evaluation: agreement {ev['agreement']}, kappa {ev['kappa']}, critical {ev['critical_disagreements']}, "
          f"missed {ev['missed_advances']}, deferred {ev['deferred_by_ai']}")
    print("Feedback items:")
    for f in me["feedback"]:
        print(f"  {f['id']} [{f['status']}] {f['day44']}  ->  {f['day45']}")
    print("Release gates:")
    for g in rel["gates"]:
        print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['id']} {g['gate']}: {g['value']}")
    print(f"{rel['gates_passed']}/{len(rel['gates'])} gates pass; verification took {rel['verification_seconds']} s")


def serve(system, host, port, data_dir=None, manifest_path=None):
    d44 = system.d44
    manifest = None
    if manifest_path:
        manifest = load_manifest(manifest_path)
        v = verify_manifest(system, manifest)
        if not v["ok"]:
            raise SetupError("release manifest mismatch: " + ", ".join(m["item"] for m in v["mismatches"]) + " (runbook T21)")
    key = os.environ.get(d44.CONFIG["server"]["api_key_env"])
    if not key:
        key = secrets.token_urlsafe(24)
        print(f"{d44.CONFIG['server']['api_key_env']} not set; this run's key: {key}")
    store = d44.FileStore(data_dir) if data_dir else d44.MemoryStore()
    srv, base = d44.start_server(system.router(system.service(store, manifest=manifest), api_key=key), host, port,
                                 log=lambda line: print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {line}", flush=True))
    print(f"{RELEASE_NAME} on {base} ({store.name} store, manifest {'verified' if manifest else 'not given'}); "
          f"spec at {base}/v1/openapi.json; Ctrl+C stops")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()


def load_dataset(path):
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    ds = doc.get("demo_dataset", doc)
    return ds["candidates"], ds["requisitions"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 45 - HR Interview AI: final system, demo, manager evaluation and handover")
    ap.add_argument("--root", help="project folder (holds interview_ai/ and scoring/)")
    ap.add_argument("--json", default=None, help=f"output file (default: data/interview_ai_data/day_45/{OUT_FILE})")
    ap.add_argument("--demo", metavar="CANDIDATE", help="live demo of one candidate over HTTP (D01-D08)")
    ap.add_argument("--demo-all", action="store_true", help="all demo candidates, shortlists and the manager evaluation")
    ap.add_argument("--dataset", metavar="FILE", help="run another dataset in the demo format (JSON) and print the results")
    ap.add_argument("--serve", action="store_true", help="run the HTTP server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=CONFIG45["server"]["port"])
    ap.add_argument("--data-dir", default=os.environ.get("ZECPATH_DATA_DIR"))
    ap.add_argument("--manifest", default=os.environ.get(CONFIG45["server"]["manifest_env"]), help="handover JSON to verify against")
    ap.add_argument("--verify-release", action="store_true", help="check module fingerprints against the manifest")
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit 1 if a release gate fails")
    a = ap.parse_args(argv)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_45")
    try:
        if a.doctor:
            rows = doctor(a.root, a.port, a.data_dir, a.manifest)
            for r in rows:
                print(f"  [{r['status'].upper():4}] {r['id']} {r['check']}: {r['detail']}"
                      + (f"  -> {r['fix']}" if r["status"] != "ok" and r.get("fix") else ""))
            return 1 if any(r["status"] == "fail" for r in rows) else 0
        system = System(a.root)
        if a.verify_release:
            v = verify_manifest(system, load_manifest(a.manifest or os.path.join(out_dir, OUT_FILE)))
            print(f"release {v['release']}: {v['checked']} items, " + ("all fingerprints match" if v["ok"] else "MISMATCH"))
            for m in v["mismatches"]:
                print(f"  {m['item']}: released {m['released']}, running {m['running']}")
            return 0 if v["ok"] else 2
        if a.selftest:
            passed, results = selftest(system)
            print(f"{sum(x for _, x in results)}/{len(results)} self-tests pass")
            return 0 if passed else 1
        if a.serve:
            serve(system, a.host, a.port, a.data_dir, a.manifest)
            return 0
        if a.demo:
            live_demo(system, a.demo)
            return 0
        if a.demo_all:
            demo_all(system)
            return 0
        if a.dataset:
            cands, reqs = load_dataset(a.dataset)
            res = run_dataset(system, cands, reqs)
            for sid, r in res["candidates"].items():
                print(f"{sid} {r['report']['hr_score']['value']:5} {r['report']['decision']['recommendation']}")
                print(r["scorecard"]["text"] + "\n")
            return 0
        res = verify_all(system)
        doc = build_document(system, res)
        out = a.json or os.path.join(out_dir, OUT_FILE)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, ensure_ascii=False)
        render_summary(doc)
        print(f"wrote {out}")
        return 1 if a.strict and not all(g["passed"] for g in res["gates"]) else 0
    except SetupError as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
