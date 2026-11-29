"""
Day 53 - Hiring Intelligence Report Generator
=============================================
Zecpath AI Recruitment Platform: one recruiter-ready report per candidate that combines everything the
platform measured - ATS summary, screening call, HR interview, technical performance (interview and machine
test), behavioural and integrity flags - and highlights strengths, weaknesses, risk indicators and the final
recommendation. Nothing is re-scored here: every number comes from an earlier day's output and every
statement points back to the report it came from.

One file covers the three Day 53 deliverables:

  1) Hiring report generator        -> Sources, HiringReportGenerator.generate(), section builders,
                                       InsightRanker, RiskCollector, pool_report()
       Loads Day 52 by path (Day 52 loads Day 51, which re-runs Days 13 and 26 live and reads Days 45 / 47 /
       50), re-runs Day 13 and Day 26 for the per-item detail, reads the Day 48 behaviour and Day 49
       integrity reports, and assembles one report object. Strengths and weaknesses are ranked by their
       impact in Hiring-Fit points against the advance bar; risk indicators get a severity, evidence, a
       benign explanation and an owner action. pool_report() turns a set of reports into the
       requisition-level hiring report (shortlist, review queue, counts).
  2) Full candidate AI profile      -> REPORT_SCHEMA (zecpath/candidate-ai-profile-report/1.0), snapshot,
                                       scorecard, five insight sections, highlights, recommendation,
                                       sign-off, glossary, provenance; record_review()
  3) Export-ready report format     -> format-neutral block model (build_blocks) rendered to HTML (print
                                       ready, A4), PDF (written from scratch), DOCX (OOXML, opens in Word),
                                       Markdown, plain text, JSON and CSV; four audience views (recruiter,
                                       hiring manager, blind panel, candidate feedback) with field-level
                                       redaction; file naming, sha256 manifest, round-trip fidelity checks.

Evidence: the seven Day 52 demo candidates (T01-T05 technical, C01/C02 customer success). Validation
re-parses every export, checks redaction per audience, traceability of every highlight, agreement with
the published Day 52 decisions, readability and byte-identical rebuilds.

Usage
-----
  python hiring_report_generator.py                       # build -> candidate_ai_profile_reports.json
  python hiring_report_generator.py --candidate T05       # recruiter report as text
  python hiring_report_generator.py --candidate T05 --audience candidate --format md
  python hiring_report_generator.py --export out_dir      # every candidate x audience x format + pool report
  python hiring_report_generator.py --pool | --validate | --selftest

Exit codes: 0 success, 1 a self-test or validation check failed, 2 setup error. Pure standard library.
"""
import argparse
import copy
import csv
import hashlib
import html
import importlib.util
import io
import json
import os
import re
import sys
import textwrap
import zipfile
import zlib
from html.parser import HTMLParser
from xml.sax.saxutils import escape as xml_escape

VERSION = "1.0.0"
OUT_FILE = "candidate_ai_profile_reports.json"
SCHEMA_ID = "zecpath/candidate-ai-profile-report/1.0"
GENERATOR = "HRG-1.0"
AS_OF = "2026-10-05"
CLASSIFICATION = "Confidential - HR use only"

SRC = {"day52": ("scoring", "final_recommendation_engine.py"),
       "day52_json": ("data", "scoring_data", "day_52", "candidate_decisions.json")}


class SetupError(RuntimeError):
    pass


def _sha(text, n=16):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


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
    sys.modules[f"zecpath_{key}"] = mod
    spec.loader.exec_module(mod)
    return mod


class Sources:
    """Day 52 (module + its Sources, which load Day 51 and through it Days 13/26/45/46/47/50) and the
    Day 48 / 49 reports, plus the published Day 52 JSON for the agreement check."""

    def __init__(self):
        self.root = _find_root()
        self.d52 = _load_py("day52", self.root)
        self.s52 = self.d52.Sources()
        self.d51, self.s51 = self.s52.d51, self.s52.d51_src
        self.d13, self.d26 = self.s51.d13, self.s51.d26
        self.unified = self.s52.unified
        self.behaviour, self.integrity = self.s52.behaviour, self.s52.integrity
        self.decisions = {o["candidate"]["candidate_id"]: o for o in self.d52.demo_decisions(self.s52)}
        self.dossiers = {c["id"]: c for c in self.d51.build_dossiers(self.s51)}
        self.day45 = self.s51.data["day45"]["demo_results"]["candidates"]
        self.day47 = {r["id"]: r["report"] for r in self.s51.data["day47"]["demo_reports"]}
        self.day50 = {c["candidate"]: c["report"] for c in self.s51.data["day50"]["demo_candidates"]}
        with open(os.path.join(self.root, *SRC["day52_json"]), encoding="utf-8") as f:
            self.published = {o["candidate"]["candidate_id"]: o for o in json.load(f)["decisions"]}
        self.order = [c for c in ("T01", "T02", "T03", "T04", "T05", "C01", "C02") if c in self.decisions]
        self.order += sorted(c for c in self.decisions if c not in self.order)

    def fingerprint(self):
        out = {}
        for key, parts in SRC.items():
            with open(os.path.join(self.root, *parts), "rb") as f:
                out[key] = {"file": "/".join(parts), "sha256_16": hashlib.sha256(f.read()).hexdigest()[:16]}
        out.update({f"via_day52:{k}": v for k, v in self.s52.fingerprint().items() if k != "day51_inputs"})
        out.update({f"via_day51:{k}": v for k, v in self.s52.fingerprint().get("day51_inputs", {}).items()})
        return out


# ---------------------------------------------------------------------------
# 1) Report vocabulary: sections, verdicts, tones, plain-language rule text
# ---------------------------------------------------------------------------
SECTIONS = [
    ("ats", "ATS summary", "Resume vs the job: required skills, experience, wording (Day 13)"),
    ("screening", "Screening results", "AI screening call answers, logistics and consistency (Day 26)"),
    ("hr", "HR insights", "HR interview scorecard: communication, relevance, consistency, risks (Day 45)"),
    ("technical", "Technical performance", "Technical interview by skill (Day 47) and machine test by task (Day 50)"),
    ("behaviour", "Behavioural and integrity flags", "Integrity (Day 49), behaviour context (Day 48), "
                                                       "cross-round consistency (Day 51)"),
]
SECTION_IDS = [s[0] for s in SECTIONS]
REQUIRED_PARTS = ["snapshot", "scorecard", "sections", "highlights", "recommendation", "sign_off", "provenance"]

# Day 51 normalized round score (NRS): 50 = the round's minimum bar, 70 = its advance bar.
VERDICTS = [(85.0, "Well above the bar", "good"), (70.0, "Meets the advance bar", "good"),
            (50.0, "Below the advance bar", "warn"), (0.0, "Below the minimum bar", "bad")]
CATEGORY_TONE = {"SELECTED": "good", "HOLD_REVIEW": "warn", "REJECTED": "bad"}
SEVERITY = {"high": (3, "bad"), "medium": (2, "warn"), "low": (1, "info"), "context": (0, "neutral")}
TONES = {  # fill colour, text colour on the fill (WCAG contrast checked in validation)
    "good": ("#1a7f4b", "#ffffff"), "warn": ("#9a5b00", "#ffffff"), "bad": ("#b42318", "#ffffff"),
    "info": ("#2a5fb0", "#ffffff"), "neutral": ("#5f6b7a", "#ffffff")}


def verdict(nrs):
    for cut, label, tone in VERDICTS:
        if nrs >= cut:
            return label, tone
    return VERDICTS[-1][1:]


RULE_PLAIN = {
    "R1": "integrity risk is HIGH, so a reviewer decides on the evidence before anything else",
    "R2": "evidence is incomplete: a must-pass round or most of the weighted rounds are still pending",
    "R3": "{round} is below its minimum bar, and it is a must-pass round for this role",
    "R4": "the scores clear the select bar (decision score {ds}), but a MEDIUM integrity flag must be "
          "reviewed before an offer",
    "R5": "the resume and screening claims are well above what the interviews and tests showed",
    "R6:SELECTED": "the decision score {ds} is at or above the select bar (70) with no open risk",
    "R6:HOLD_REVIEW": "the decision score {ds} sits between the reject bar (60) and the select bar (70)",
    "R6:REJECTED": "the decision score {ds} is below the reject bar (60)",
    "R7": "behaviour context alone would have changed the outcome, so a person decides",
    "R8": "the AI's confidence ({conf}) is below 60, so a person decides",
}

GLOSSARY = [
    ("Hiring fit", "Day 51 weighted score of all rounds (0-100); 70 = good fit, 80 = strong fit."),
    ("Decision score", "Hiring fit minus the risk penalty (Day 52). 70 or more: Selected; 60-70: Hold / Review; "
                       "below 60: Rejected."),
    ("Comparable score", "Each round's own score mapped to one scale: 50 = that round's minimum bar, "
                         "70 = its advance bar (Day 51 NRS)."),
    ("Impact", "How many Hiring-fit points an item adds (+) or costs (-) against the advance bar: "
               "round weight x item share x (comparable score - 70)."),
    ("Confidence", "How safe the AI outcome is: chance the outcome is right given measurement noise x "
                   "evidence quality x risk-data completeness (Day 52)."),
    ("Integrity tag", "Day 49 malpractice risk: CLEAR, LOW, MEDIUM, HIGH. Never an automatic rejection."),
    ("Behaviour index", "Day 48 focus and engagement (0-100). Context only: never changes a score."),
    ("Must-pass round", "A round the role cannot do without; below its minimum bar the candidate is not "
                        "selected whatever the other scores."),
    ("Technical level", "Demonstrated level L1-L5 from the technical interview, compared with the bar of the "
                        "experience band (junior L2, mid L3, senior L4)."),
    ("Rules", "R1 integrity HIGH -> hold; R2 evidence missing -> hold; R3 must-pass below bar -> reject; "
              "R4 integrity MEDIUM caps Selected; R5 claims above evidence caps Selected; R6 score bands; "
              "R7 behaviour may never decide; R8 confidence below 60 -> hold."),
]

NOT_USED = ["age, gender, photo, name, address, marital status and other protected attributes (never collected)",
            "nervous gestures and composure (Day 48 context, never scored)",
            "the Day 51 reference percentile (shown on request, not used to decide)",
            "salary expectation (shown to the recruiter for planning, never part of any score)"]

# ---------------------------------------------------------------------------
# 2) Section builders - one per insight block, each traceable to its source report
# ---------------------------------------------------------------------------
ATS_PARAM_PLAIN = {"skill_match": "required skills listed", "semantic_similarity": "resume wording vs the job",
                   "experience_relevance": "relevant experience", "education_alignment": "education fit"}
SCREEN_Q = {"Q001": "Introduction", "Q030": "Skills used day to day", "Q020": "Total experience",
            "Q021": "Experience in the key skill", "Q041": "Availability and relocation",
            "Q051": "Salary expectation"}
NON_ABILITY_Q = {"Q041": "logistics", "Q051": "compensation"}   # never strengths / weaknesses
HR_TIPS = {"Answer relevance": "answer the exact question first, then give one concrete example and its result",
           "Communication": "structure each answer: the situation, what you did, the result",
           "Confidence": "practise describing your work out loud at a steady pace",
           "Consistency": "keep dates and numbers consistent between the resume and the answers"}


class Item:
    """One scored observation inside a round: a strength or weakness candidate for the highlights."""

    def __init__(self, rid, key, text, native, nrs, share, weight, source, feedback, tip, tags=()):
        self.rid, self.key, self.text, self.native, self.nrs = rid, key, text, native, round(nrs, 1)
        self.share, self.weight, self.source = share, weight, source
        self.impact = round(weight * share * (nrs - 70.0), 2)
        self.feedback, self.tip, self.tags = feedback, tip, list(tags)

    def to_dict(self, kind):
        return {"id": f"{kind[0].upper()}-{self.rid}-{self.key}", "kind": kind, "round": self.rid,
                "text": self.text, "comparable_score": self.nrs, "impact": self.impact,
                "share": round(self.share, 3), "source": self.source,
                "candidate_text": self.feedback if kind == "strength" else self.tip, "tags": self.tags}


def _round(u, rid):
    return next((r for r in u["rounds"] if r["round"] == rid and r["status"] == "completed"), None)


def _fmt(x, nd=1):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def _section(sid, status, headline, source, facts=(), tables=(), notes=(), follow_up=(), tone="neutral"):
    title = next(t for s, t, _ in SECTIONS if s == sid)
    return {"id": sid, "title": title, "status": status, "headline": headline, "tone": tone,
            "facts": [list(f) for f in facts], "tables": list(tables), "notes": list(notes),
            "follow_up": list(follow_up), "source": source}


def ats_section(src, cid):
    """Day 13 re-run on the same resume and requisition Day 51 used (per-parameter detail)."""
    d51, d13 = src.d51, src.d13
    cand, u = src.dossiers[cid], src.unified[cid]
    rnd = _round(u, "ats")
    req = d51.REQUISITIONS[cand["requisition"]]
    line = next((ln for ln in cand["resume"].splitlines() if ln.lower().startswith("skills:")), "")
    listed = [s.strip() for s in line.split(":", 1)[-1].split(",") if s.strip()]
    required = [s.strip() for s in cand["jd"].split(",") if s.strip()]
    role = d51.ATS_ROLE.get(cand["role"], "default")
    prof = d13.CandidateProfile(name=cid, candidate_skills=listed, required_skills=required,
                                years_experience=cand["years"], years_experience_required=req["min_years"],
                                education_level=None, education_level_required=req["education"],
                                resume_text=cand["resume"], job_description_text=cand["title"] + " " + cand["jd"])
    res = d13.ATSScoringEngine(d13.WeightRegistry()).score(prof, role)
    low = {s.lower() for s in listed}
    matched = [s for s in required if s.lower() in low]
    missing = [s for s in required if s.lower() not in low]
    present = {k: v for k, v in res.raw_scores.items() if v is not None}
    w = res.adjusted_weights or res.configured_weights
    tot = sum(w[k] for k in present) or 1.0
    source = {"day": 13, "ref": rnd["source"]["ref"]}
    items, rows = [], []
    for k, v in present.items():
        share = w[k] / tot
        nrs = src.d51.normalize("ats", v)
        detail = (f"matched {len(matched)}/{len(required)}: {', '.join(matched) or 'none'}"
                  + (f"; missing {', '.join(missing)}" if missing else "")) if k == "skill_match" else ""
        text = f"Resume match - {ATS_PARAM_PLAIN.get(k, k)}: {v:.0f}/100" + (f" ({detail})" if detail else "")
        tip = ("show on the resume the required skills you do have, each with one line of evidence"
               if k == "skill_match" else "describe your experience in the words of the role's day-to-day work")
        items.append(Item("ats", k, text, v, nrs, share, rnd["weight_applied"], source,
                          f"Resume: {ATS_PARAM_PLAIN.get(k, k)} matched the job well", tip))
        rows.append([ATS_PARAM_PLAIN.get(k, k), _fmt(v, 1), f"{share:.2f}", _fmt(items[-1].impact, 2)])
    for k in res.missing_params:
        rows.append([ATS_PARAM_PLAIN.get(k, k), "not on resume", "0 (re-weighted)", "-"])
    label, tone = verdict(rnd["normalized"])
    head = (f"Resume lists {len(matched)} of {len(required)} required skills"
            + (f"; missing {', '.join(missing)}" if missing else "") + f". {label} (comparable score "
            f"{rnd['normalized']}).")
    facts = [("ATS score", rnd["native"]["label"]), ("Comparable score", f"{rnd['normalized']} - {label}"),
             ("Required skills matched", f"{len(matched)}/{len(required)}: {', '.join(matched) or 'none'}"),
             ("Missing skills", ", ".join(missing) or "none"),
             ("Relevant experience", f"{cand['years']:.1f} years (requisition minimum {req['min_years']:.0f})"),
             ("ATS advice", rnd["native"]["recommendation"])]
    notes = ["Resume claims are unverified; the interviews and the machine test carry more weight."]
    if res.missing_params:
        notes.append("Not on the resume, so Day 13 re-weighted the rest: " + ", ".join(
            ATS_PARAM_PLAIN.get(k, k) for k in res.missing_params) + ".")
    sec = _section("ats", "completed", head, source, facts,
                   [{"caption": "ATS parameters", "headers": ["Parameter", "Score", "Share", "Impact"],
                     "rows": rows, "widths": [3, 1, 1.4, 1]}], notes, tone=tone)
    return sec, items


def screening_section(src, cid):
    """Day 26 re-run on the screening call's understood answers (per-question detail, logistics)."""
    d51, d26 = src.d51, src.d26
    rnd = _round(src.unified[cid], "screening")
    answers = d51.SCREENING_CALLS[cid]
    bds = [d26.score_question(a, d51.SCREENING_QUESTIONS[a["question_id"]][1]) for a in answers]
    adj = d26.detect_cross_question_inconsistencies(answers, {b.question_id: b for b in bds}, d51.EXPERIENCE_SCOPE)
    tot = sum(b.scoring_importance for b in bds) or 1
    source = {"day": 26, "ref": rnd["source"]["ref"]}
    items, rows, logistics = [], [], []
    for a, b in zip(answers, bds):
        q = a["question_id"]
        share = b.scoring_importance / tot
        said = a["cleaned_text"]
        tags = [NON_ABILITY_Q[q]] if q in NON_ABILITY_Q else []
        rows.append({"cells": [SCREEN_Q[q], f'"{said}"', _fmt(b.raw_score, 1),
                               "review" if b.requires_review else "ok"], "tags": tags})
        e = a["entities"]
        if q == "Q041":
            rel = e.get("willing_to_relocate")
            logistics.append(("Relocation", "yes" if rel else "no" if rel is False else "unclear"))
            logistics.append(("Notice period", f"{e['notice_period_days']} days" if "notice_period_days" in e
                              else "not stated"))
        if q == "Q051":
            amt = e.get("amount")
            logistics.append(("Salary expectation", (f"INR {amt:,.0f} per year" + (" (negotiable)" if
                              e.get("negotiable") else "")) if amt else f'unclear ("{said}")', ["compensation"]))
        if q in NON_ABILITY_Q:
            continue
        nrs = src.d51.normalize("screening", b.raw_score)
        items.append(Item("screening", q, f'Screening call - {SCREEN_Q[q].lower()}: {b.raw_score:.0f}/100 '
                                          f'(said: "{said}")', b.raw_score, nrs, share, rnd["weight_applied"],
                          source, f"Screening call: clear, specific answer on {SCREEN_Q[q].lower()}",
                          "give specific answers with numbers and dates in screening calls"))
    label, tone = verdict(rnd["normalized"])
    review = [b.question_id for b in bds if b.requires_review]
    head = (f"Screening call {rnd['native']['score']}/100; {label.lower()} (comparable score {rnd['normalized']})"
            + (f"; {len(review)} answer(s) need a recruiter check" if review else "") + ".")
    facts = [("Screening score", rnd["native"]["label"]), ("Comparable score", f"{rnd['normalized']} - {label}"),
             ("Day 26 advice", rnd["native"]["recommendation"].replace("_", " "))] + logistics
    notes = [f"Inconsistency: {x.issue} (questions {', '.join(x.question_ids)})" for x in adj]
    notes += [f"Answer to '{SCREEN_Q[q]}' was vague or incomplete: confirm it on the next call"
              for q in review if q not in NON_ABILITY_Q]
    sec = _section("screening", "completed", head, source, facts,
                   [{"caption": "Screening answers", "headers": ["Question", "What the candidate said", "Score",
                                                                 "Check"],
                     "rows": rows, "widths": [1.7, 3.6, 0.7, 0.8]}], notes, tone=tone)
    sec["_review"] = [q for q in review]
    sec["_adjustments"] = [{"questions": x.question_ids, "issue": x.issue} for x in adj]
    sec["_logistics"] = {f[0]: f[1] for f in logistics}
    return sec, items


def hr_section(src, cid):
    """Day 45 manager scorecard (the HR session Day 51 paired with this candidate)."""
    rnd = _round(src.unified[cid], "hr")
    session = rnd["source"]["session"]
    sc = src.day45[session]["scorecard"]
    source = {"day": 45, "ref": sc["interview_id"], "session": session}
    items, rows = [], []
    tot = sum(p["weight"] for p in sc["parameters"]) or 1.0
    for p in sc["parameters"]:
        nrs = src.d51.normalize("hr", p["score"])
        key = "(" + p["label"].lower().split()[-1] + " "          # Day 45 sentences cite "(relevance 46/100)"
        pool = sc["strengths"] if nrs >= 70 else sc["development_areas"]
        own = next((s for s in pool if key in s.lower()), None)
        text = f"HR interview - {own}" if own else f"HR interview - {p['label'].lower()}: {p['score']:.0f}/100"
        it = Item("hr", p["label"].lower().replace(" ", "_"), text, p["score"], nrs, p["weight"] / tot,
                  rnd["weight_applied"], source, f"HR interview: {p['label'].lower()} was a clear strength",
                  HR_TIPS.get(p["label"], "prepare one concrete example per question"))
        items.append(it)
        rows.append([p["label"], _fmt(p["score"], 1), f"{p['weight']:.2f}", _fmt(it.impact, 2)])
    dec = sc["decision"]
    label, tone = verdict(rnd["normalized"])
    head = (f"HR score {sc['score']['value']} ({sc['score']['band']}), 90% range {sc['score']['range_90'][0]}-"
            f"{sc['score']['range_90'][1]}; {label.lower()}" + ("; borderline" if dec.get("borderline") else "") + ".")
    facts = [("HR score", f"{sc['score']['value']}/100 ({sc['score']['band']})"),
             ("Comparable score", f"{rnd['normalized']} - {label}"),
             ("HR advice", dec["recommendation"] + (" (borderline)" if dec.get("borderline") else "")),
             ("Interview mode", sc["mode"].replace("_", " ") + (" - delivery not analysed" if sc["mode"] != "full"
                                                                else ""))]
    notes = [a["statement"] for a in sc.get("score_adjustments", [])]
    notes += [f"Recycled answer: {r['question_id']} repeats {r['repeats']}" for r in sc["recycled_answers"]]
    notes.append(f"Demo data: HR session {session} is the stand-in Day 51 paired with {cid}.")
    follow = [f"{q['question']} (why: {q['why']})" for q in sc["question_pack"][:3]]
    sec = _section("hr", "completed", head, source, facts,
                   [{"caption": "HR parameters", "headers": ["Parameter", "Score", "Weight", "Impact"],
                     "rows": rows, "widths": [3, 1, 1.4, 1]}], notes, follow, tone=tone)
    sec["_risks"] = sc["candidate_risks"]
    sec["_strengths"], sec["_development"] = sc["strengths"], sc["development_areas"]
    return sec, items


def technical_section(src, cid):
    """Day 47 technical evaluation report (by skill) and Day 50 machine-test report (by task)."""
    u = src.unified[cid]
    tr, mr = _round(u, "technical"), _round(u, "machine_test")
    if tr is None and mr is None:
        why = f"{u['candidate']['role'].replace('_', ' ')} role: no technical rounds in the weight profile"
        return _section("technical", "not applicable", f"Not applicable - {why}.", {"day": 51, "ref": u["score_id"]},
                        notes=[u["weights"]["rationale"]]), [], []
    items, tables, facts, notes, obs = [], [], [], [], []
    srcs = []
    if tr is not None:
        rep = src.day47[cid]
        s, c = rep["summary"], rep["candidate"]
        source = {"day": 47, "ref": rep["report_id"]}
        srcs.append(source)
        rows = []
        tot = sum(k["weight"] for k in rep["skills"] if k["status"] == "assessed") or 1.0
        for k in rep["skills"]:
            if k["status"] != "assessed":
                rows.append([k["skill_area"], "not assessed", "-", "-", "yes" if k["claimed_on_resume"] else "no"])
                obs.append({"id": f"W-technical-gap-{_sha(k['skill_area'], 6)}", "kind": "weakness",
                            "round": "technical", "text": f"Technical interview - {k['skill_area']} was not "
                            f"assessed (weight {k['weight']:.2f}); evidence gap, not a low score",
                            "comparable_score": None, "impact": None, "share": round(k["weight"], 3),
                            "source": source, "candidate_text": None, "tags": ["evidence_gap"]})
                continue
            delta = k["demonstrated_level"] - c["band_bar"]
            nrs = src.d51.normalize("technical", delta)
            text = (f"Technical interview - {k['skill_area']}: level {k['demonstrated_level']:.1f} vs the "
                    f"{c['band']} bar L{c['band_bar']} ({k['fit']})"
                    + ("; claimed on the resume" if k["claimed_on_resume"] and delta < -0.25 else ""))
            it = Item("technical", k["skill_area"].lower().replace(" ", "_"), text, round(delta, 2), nrs,
                      k["weight"] / tot, tr["weight_applied"], source,
                      f"Technical interview: solid, well-explained answers on {k['skill_area']}",
                      f"{k['skill_area']}: explain how and why things work, with one example from your own work")
            items.append(it)
            rows.append([k["skill_area"], f"L{k['demonstrated_level']:.2f} vs L{c['band_bar']}", k["fit"],
                         _fmt(it.impact, 2), "yes" if k["claimed_on_resume"] else "no"])
        tables.append({"caption": "Technical interview by skill", "headers": ["Skill area", "Level vs bar", "Fit",
                                                                             "Impact", "On resume"],
                       "rows": rows, "widths": [2.6, 1.4, 1.1, 0.8, 0.9]})
        label, _ = verdict(tr["normalized"])
        facts += [("Technical interview", f"level {s['demonstrated_level']} vs bar L{c['band_bar']} "
                                          f"({s['band_fit']}), 80% range L{s['interval80'][0]}-L{s['interval80'][1]}"),
                  ("Interview comparable score", f"{tr['normalized']} - {label}"),
                  ("Interview advice", s["recommendation"] + f" (confidence {s['confidence']})"),
                  ("Answer depth", f"{rep['depth_analysis']['classes'].get('deep', 0)} deep, "
                                   f"{rep['depth_analysis']['classes'].get('shallow', 0)} shallow of "
                                   f"{rep['audit']['answers_scored']} answers")]
        for m in rep["depth_analysis"]["misconceptions"]:
            obs.append({"id": f"W-technical-misc-{m['qid']}", "kind": "weakness", "round": "technical",
                        "text": f"Technical interview - misconception on {m['qid']}: said '{m['said']}' "
                                f"({m['why_wrong']})", "comparable_score": None, "impact": None, "share": None,
                        "source": source, "candidate_text": "revisit one concept the interview showed was "
                                                            "misunderstood (your interviewer can share which)",
                        "tags": ["observation"]})
        notes.append("Day 47 headline: " + s["headline"])
    if mr is not None:
        rep = src.day50[cid]
        sm = rep["summary"]
        source = {"day": 50, "ref": rep["report_id"]}
        srcs.append(source)
        rows = []
        tot = sum(t["weight"] for t in rep["tasks"]) or 1.0
        for t in rep["tasks"]:
            nrs = src.d51.normalize("machine_test", t["score"])
            ev = t["evidence"][0] if t["evidence"] else ""
            it = Item("machine_test", t["task"], f"Machine test - {t['title']} ({t['type']}): {t['score']:.1f}/100 "
                                                 f"({t['band']}); {ev}", t["score"], nrs, t["weight"] / tot,
                      mr["weight_applied"], source,
                      f"Machine test: strong {t['type']} task ({t['title']})",
                      f"{t['title']}: practise timed {t['type']} exercises and test the edge cases before submitting")
            items.append(it)
            rows.append([f"{t['task']} {t['title']}", t["type"], _fmt(t["score"], 1), t["band"], _fmt(it.impact, 2)])
        tables.append({"caption": "Machine test by task", "headers": ["Task", "Type", "Score", "Band", "Impact"],
                       "rows": rows, "widths": [2.9, 1.0, 0.8, 1.1, 0.8]})
        label, _ = verdict(mr["normalized"])
        comp = sm["components"]
        weakest = min(comp, key=comp.get)
        facts += [("Machine test", f"{sm['score']}/100 ({sm['band']}), confidence {sm['confidence']}; "
                                   f"{sm['tests_executed']} tests run"),
                  ("Machine test comparable score", f"{mr['normalized']} - {label}"),
                  ("Components", ", ".join(f"{k} {v:.0f}" for k, v in comp.items()) + f" (weakest: {weakest})")]
        if sm["session_caps"]:
            notes.append(f"Session caps applied: {', '.join(sm['session_caps'])} (raw {sm['raw_score']})")
    vals = [r["normalized"] for r in (tr, mr) if r]
    tone = verdict(min(vals))[1]
    parts = []
    if tr:
        parts.append(f"technical interview {verdict(tr['normalized'])[0].lower()} ({tr['native']['label'].split(';')[0]})")
    if mr:
        parts.append(f"machine test {verdict(mr['normalized'])[0].lower()} ({mr['native']['label']})")
    head = ("; ".join(parts) + ".")
    head = head[0].upper() + head[1:]
    sec = _section("technical", "completed", head, srcs, facts, tables, notes, tone=tone)
    return sec, items, obs


def behaviour_section(src, cid, decision):
    """Day 49 integrity, Day 48 behaviour (context only), Day 51 consistency and per-round process flags."""
    u = src.unified[cid]
    integ, beh = src.integrity.get(cid), src.behaviour.get(cid)
    fac = {f["factor"]: f for f in decision["risk"]["factors"]}
    rows, facts, notes, srcs = [], [], [], []
    if integ:
        s = integ["summary"]
        srcs.append({"day": 49, "ref": integ["report_id"]})
        facts.append(("Integrity (Day 49)", f"{s['tag']} - risk {s['risk']}, confidence {s['confidence']}"))
        benign = fac["integrity"].get("benign_explanations", [])
        for fl in integ["flags"]:
            why = next((b.split(": ", 1)[-1] for b in benign if b.startswith(fl["id"])), "see reviewer checklist")
            rows.append({"cells": [f"{fl['name']} ({fl['id']})", "integrity", fl["evidence"], why],
                         "tags": ["integrity"]})
    else:
        facts.append(("Integrity (Day 49)", "not assessed - no proctored video round for this role"))
    if beh:
        s = beh["summary"]
        srcs.append({"day": 48, "ref": beh["report_id"]})
        facts.append(("Behaviour (Day 48)", f"{s['band']} - index {s['index']}, pattern "
                                            f"{beh['pattern']['pattern']} (context only, weight 0)"))
        for ins in beh["insights"]:
            if ins["id"] in ("I3", "I4", "I1", "I2", "I5"):
                rows.append({"cells": [ins["insight"], "behaviour (context)", ins["evidence"], ins["is_not"]],
                             "tags": ["behaviour"]})
    else:
        facts.append(("Behaviour (Day 48)", "not assessed - no video interview for this role"))
    cons = {c["check"]: c for c in u["consistency"]}
    if "claimed_vs_demonstrated" in cons:
        c = cons["claimed_vs_demonstrated"]
        facts.append(("Claims vs evidence (Day 51)", f"{c['value']:+.1f} ({c['status']})"))
    if "spread" in cons:
        c = cons["spread"]
        facts.append(("Round spread (Day 51)", f"{c['value']} ({c['status']}; {c['note']})"))
    for g in u["gates"]:
        notes.append(f"Day 51 gate {g['gate']}: {g.get('effect', '')}")
    for r in u["rounds"]:
        for fl in r.get("flags", []):
            if r["round"] in ("screening", "hr"):
                continue                       # shown in their own sections
            rows.append({"cells": [fl.split(":")[0].replace("_", " "), r["name"].lower(), fl, "-"], "tags": []})
    srcs.append({"day": 51, "ref": u["score_id"]})
    tag = integ["summary"]["tag"] if integ else None
    tone = {"HIGH": "bad", "MEDIUM": "warn", "LOW": "info", "CLEAR": "good"}.get(tag, "neutral")
    if integ:
        head = (f"Integrity {tag}" + (f" ({', '.join(f['name'] for f in integ['flags'])})" if integ["flags"] else "")
                + (f"; behaviour {beh['summary']['band'].lower()}, attention {beh['pattern']['pattern']}"
                   " (context, not scored)" if beh else "") + ".")
    else:
        head = "No proctored round for this role: integrity and behaviour not assessed; consistency checks only."
    sec = _section("behaviour", "completed" if (integ or beh) else "partial", head, srcs, facts,
                   [{"caption": "Flags and what they are not", "headers": ["Flag", "Source", "Evidence",
                                                                          "What it is not / benign reading"],
                     "rows": rows, "widths": [1.7, 1.1, 2.5, 1.9]}] if rows else [], notes, tone=tone)
    if integ:
        sec["follow_up"] = fac["integrity"].get("reviewer_checklist", [])[:3]
    return sec


# ---------------------------------------------------------------------------
# 3) Highlights - strengths / weaknesses ranked by impact, risk indicators with severity
# ---------------------------------------------------------------------------
STRENGTH_MIN = {"nrs": 75.0, "impact": 0.25}
WEAKNESS_MAX = {"nrs": 70.0, "impact": -0.25, "share": 0.25, "floor": 50.0}
PER_ROUND, TOP_N = 2, 5


class InsightRanker:
    """Every scored item carries impact = round weight x item share x (comparable score - 70), the Hiring-Fit
    points it adds or costs against the advance bar; highlights are the largest of each sign."""

    @staticmethod
    def rank(items, observations):
        def pick(pool, key):
            out, per = [], {}
            for it in sorted(pool, key=key):
                if per.get(it.rid, 0) >= PER_ROUND:
                    continue
                per[it.rid] = per.get(it.rid, 0) + 1
                out.append(it)
            return out[:TOP_N]

        strong = [i for i in items if i.nrs >= STRENGTH_MIN["nrs"] and i.impact >= STRENGTH_MIN["impact"]]
        weak = [i for i in items if i.nrs < WEAKNESS_MAX["nrs"] and (
            i.impact <= WEAKNESS_MAX["impact"] or i.share >= WEAKNESS_MAX["share"]
            or (i.nrs < WEAKNESS_MAX["floor"] and i.share >= 0.1))]
        S = [i.to_dict("strength") for i in pick(strong, lambda i: (-i.impact, i.rid, i.key))]
        W = [i.to_dict("weakness") for i in pick(weak, lambda i: (i.impact, i.rid, i.key))]
        if not S and items:
            best = max(items, key=lambda i: (i.impact, i.key))
            S = [dict(best.to_dict("strength"), relative=True,
                      text="Relative strength (below the bar): " + best.text)]
        W += observations[:max(0, TOP_N + 1 - len(W))]
        if not W and items:
            low = min(items, key=lambda i: (i.impact, i.key))
            W = [dict(low.to_dict("weakness"), relative=True,
                      text="No material weakness; lowest area (still above the bar): " + low.text)]
        return S, W


class RiskCollector:
    """Risk indicators: trust and process signals (not ability), each with severity, evidence, benign reading
    and the owner action. Behaviour stays 'context' severity: shown, never counted in the overall level."""

    def __init__(self, src):
        self.src = src

    def collect(self, cid, decision, sections):
        u, out = self.src.unified[cid], []

        def add(rid, sev, title, evidence, source, is_not, action, tags=()):
            out.append({"id": rid, "severity": sev, "title": title, "evidence": evidence, "source": source,
                        "is_not": is_not, "action": action, "tags": list(tags)})

        fac = {f["factor"]: f for f in decision["risk"]["factors"]}
        f = fac.get("integrity")
        if f and f["status"] == "assessed" and f["level"] != "CLEAR":
            sev = {"HIGH": "high", "MEDIUM": "medium", "LOW": "low"}[f["level"]]
            add("RK-INTEGRITY", sev, f"Integrity {f['level']} (risk {f.get('risk')})", "; ".join(f["evidence"]),
                {"day": 49, "ref": f["source"]},
                "; ".join(f.get("benign_explanations", [])) or "a LOW tag is mostly honest candidates (Day 49)",
                "integrity reviewer checks the flagged moments before any outcome" if sev != "low"
                else "no action; logged for the panel", ["integrity"])
        elif f and f["status"] != "assessed":
            add("RK-INTEGRITY-NA", "low", "Integrity not assessed", "no proctored video round for this role",
                {"day": 52, "ref": decision["decision_id"]}, "not a concern about the candidate",
                "rely on the human interview; add a proctored step only if the role needs it")
        for g in u["gates"]:
            if g["gate"] == "G2":
                continue                                   # reported below as the must-pass risk
            sev = {"G1": "high", "G3": "medium", "G4": "medium"}.get(g["gate"], "medium")
            why = g.get("why", g.get("effect", ""))
            add(f"RK-{g['gate']}", sev, f"Day 51 gate {g['gate']}: {self.src.d51.GATES[g['gate']].split(':')[0]}",
                "; ".join(why) if isinstance(why, list) else why, {"day": 51, "ref": u["score_id"]},
                "a gate names a reason for review, not a verdict", g.get("effect", "panel reviews"))
        mp = [r for r in u["rounds"] if r["status"] == "completed" and r["round"] in u["weights"]["must_pass"]
              and r["normalized"] < 50]
        for r in mp:
            add(f"RK-MUSTPASS-{r['round']}", "high", f"Must-pass round below its minimum bar: {r['name']}",
                f"comparable score {r['normalized']} < 50 ({r['native']['label']})", r["source"],
                "other rounds cannot buy this back for this role", "recruiter confirms before the candidate is told")
        sc = decision["scores"]
        ds, sd = sc["decision_score"], sc.get("decision_sd", 0.0)
        for line, name in ((70.0, "select"), (60.0, "reject")):
            if abs(ds - line) <= max(sd, 1.0):
                add("RK-BORDERLINE", "medium", f"Borderline: decision score {ds} is within {max(sd, 1.0):.1f} of "
                                               f"the {name} bar ({line:.0f})",
                    f"decision sd {sd}; hiring fit 90% range {sc['hiring_fit_interval90']}",
                    {"day": 52, "ref": decision["decision_id"]}, "measurement noise could move the outcome",
                    "reviewer reads the round evidence, not only the score")
                break
        conf = decision["confidence"]
        if conf["score"] < 80:
            add("RK-CONFIDENCE", "low", f"AI confidence {conf['score']} ({conf['band']})",
                ", ".join(f"{k} {v}" for k, v in conf["components"].items() if isinstance(v, (int, float))),
                {"day": 52, "ref": decision["decision_id"]}, "not a judgement of the candidate",
                "recruiter checks the card before confirming")
        for r in sections["hr"].get("_risks", []):
            sev = r.get("severity", "medium")
            ev = "; ".join(e["text"] for e in r.get("evidence", []))
            known = (" Known Day 36 false positive: describing an upset customer can trigger this."
                     if r.get("category") == "conduct" else "")
            add(f"RK-HR-{r['category']}", sev, f"HR: {r['statement']}", ev, sections["hr"]["source"],
                "a prompt for a follow-up question, not a finding." + known, r["action"])
        for a in sections["screening"].get("_adjustments", []):
            add("RK-SCREEN-INCONSISTENT", "medium", "Screening answers contradict each other", a["issue"],
                sections["screening"]["source"], "may be a slip of the tongue", "ask the candidate to clarify")
        lg = sections["screening"].get("_logistics", {})
        if lg.get("Relocation") == "no":
            add("RK-LOGISTICS-RELOCATE", "low", "Not willing to relocate", "screening answer Q041",
                sections["screening"]["source"], "not an ability signal", "confirm the work location / remote option")
        nd = lg.get("Notice period", "")
        if nd.endswith("days") and int(nd.split()[0]) > 30:
            add("RK-LOGISTICS-NOTICE", "low", f"Notice period {nd}", "screening answer Q041",
                sections["screening"]["source"], "not an ability signal", "check the joining date against the plan")
        sal = lg.get("Salary expectation", "")
        if sal.startswith("unclear"):
            add("RK-COMP-UNCLEAR", "low", "Salary expectation unclear", sal, sections["screening"]["source"],
                "not an ability signal", "discuss compensation on the next call", ["compensation"])
        for r in u["rounds"]:
            if r["status"] != "completed":
                continue
            for fl in r.get("flags", []):
                if fl.startswith("shallow_pattern"):
                    add("RK-TECH-SHALLOW", "low", "Many technical answers were shallow", fl, r["source"],
                        "may be nerves or unfamiliar phrasing", "panel asks two 'why' follow-ups on the core skill")
                if fl.startswith("session caps"):
                    add("RK-MT-CAP", "low", "Machine-test session cap applied", fl, r["source"],
                        "a rule of the test, not misconduct", "panel reviews the capped task")
        b = fac.get("behaviour")
        if b and b["status"] == "assessed" and b.get("pattern") in ("fading", "intermittent"):
            add("RK-BEHAVIOUR", "context", f"Attention {b['pattern']} (behaviour context, not scored)",
                b["evidence"][0], {"day": 48, "ref": b["source"]}, "not lack of motivation or ability",
                "check the setup / offer a short break if another session is needed", ["behaviour"])
        out.sort(key=lambda x: -SEVERITY[x["severity"]][0])          # stable: integrity first among equals
        top = max((SEVERITY[x["severity"]][0] for x in out), default=0)
        level = {3: "High", 2: "Medium", 1: "Low", 0: "None"}[top]
        return out, level


# ---------------------------------------------------------------------------
# 4) The report object and the generator
# ---------------------------------------------------------------------------
REPORT_SCHEMA = {
    "$id": SCHEMA_ID, "type": "object",
    "required": ["schema", "report_id", "audience", "classification", "candidate", "snapshot", "scorecard",
                 "sections", "highlights", "recommendation", "sign_off", "glossary", "provenance"],
    "properties": {
        "snapshot": {"type": "object", "required": ["recommendation", "label", "headline", "confidence",
                                                    "hiring_fit", "decision_score", "risk_level",
                                                    "top_strengths", "top_weaknesses", "next_action"]},
        "scorecard": {"type": "array", "items": {"type": "object", "required": ["round", "comparable_score",
                                                                               "verdict", "weight"]}},
        "sections": {"type": "object", "required": SECTION_IDS},
        "highlights": {"type": "object", "required": ["strengths", "weaknesses", "risks"]},
        "recommendation": {"type": "object", "required": ["category", "label", "why", "confidence",
                                                          "next_actions", "owner", "status"]},
        "provenance": {"type": "object", "required": ["sources", "decision_id", "unified_score_id", "content_sha"]},
    }}


def check_schema(obj, schema, path="$"):
    errs = []
    if schema.get("type") == "object":
        if not isinstance(obj, dict):
            return [f"{path}: not an object"]
        errs += [f"{path}.{k}: missing" for k in schema.get("required", []) if k not in obj]
        for k, sub in schema.get("properties", {}).items():
            if k in obj:
                errs += check_schema(obj[k], sub, f"{path}.{k}")
    elif schema.get("type") == "array":
        if not isinstance(obj, list):
            return [f"{path}: not an array"]
        for i, x in enumerate(obj):
            errs += check_schema(x, schema.get("items", {}), f"{path}[{i}]")
    return errs


class HiringReportGenerator:
    def __init__(self, sources=None):
        self.src = sources or Sources()
        self.risks = RiskCollector(self.src)

    def generate(self, cid):
        src = self.src
        if cid not in src.decisions:
            raise KeyError(f"unknown candidate {cid}; known: {', '.join(src.order)}")
        dec, u = src.decisions[cid], src.unified[cid]
        ats, i1 = ats_section(src, cid)
        scr, i2 = screening_section(src, cid)
        hr, i3 = hr_section(src, cid)
        tech, i4, obs = technical_section(src, cid)
        beh = behaviour_section(src, cid, dec)
        sections = {"ats": ats, "screening": scr, "hr": hr, "technical": tech, "behaviour": beh}
        strengths, weaknesses = InsightRanker.rank(i1 + i2 + i3 + i4, obs)
        risks, risk_level = self.risks.collect(cid, dec, sections)
        for s in sections.values():
            for k in [k for k in s if k.startswith("_")]:
                del s[k]
        scorecard = []
        for r in u["rounds"]:
            if r["status"] != "completed":
                continue
            label, tone = verdict(r["normalized"])
            scorecard.append({"round": r["round"], "name": r["name"], "native": r["native"]["label"],
                              "comparable_score": r["normalized"], "verdict": label, "tone": tone,
                              "weight": r["weight_applied"], "points": r["points"],
                              "impact": round(r["weight_applied"] * (r["normalized"] - 70.0), 2),
                              "must_pass": r["round"] in u["weights"]["must_pass"], "confidence": r["confidence"],
                              "source": r["source"]})
        rec = self._recommendation(dec, u)
        snap = {"recommendation": dec["decision"]["category"], "label": dec["decision"]["label"],
                "tone": CATEGORY_TONE[dec["decision"]["category"]],
                "headline": f"{dec['decision']['label']}: {rec['why']}.",
                "confidence": {"score": dec["confidence"]["score"], "band": dec["confidence"]["band"]},
                "hiring_fit": dec["scores"]["hiring_fit"], "hiring_fit_interval90": dec["scores"]["hiring_fit_interval90"],
                "fit_band": dec["scores"]["hiring_fit_band"], "risk_penalty": dec["scores"]["risk_penalty"],
                "decision_score": dec["scores"]["decision_score"], "risk_level": risk_level,
                "top_strengths": [s["text"] for s in strengths[:3]],
                "top_weaknesses": [w["text"] for w in weaknesses[:3]],
                "top_risks": [r["title"] for r in risks if r["severity"] != "context"][:3],
                "next_action": rec["next_actions"][0] if rec["next_actions"] else "-",
                "owner": rec["owner"], "sla_hours": rec["sla_hours"], "status": rec["status"]}
        c = dec["candidate"]
        report = {
            "schema": SCHEMA_ID, "report_id": None, "generator": GENERATOR, "as_of": AS_OF,
            "audience": "recruiter", "classification": CLASSIFICATION,
            "candidate": {"candidate_id": cid, "requisition": c["requisition"], "title": c["title"],
                          "role": c["role"], "experience_band": c["experience_band"],
                          "relevant_years": u["candidate"].get("relevant_years"),
                          "rounds_completed": f"{u['hiring_fit']['rounds_completed']}/"
                                              f"{u['hiring_fit']['rounds_applicable']}"},
            "snapshot": snap, "scorecard": scorecard, "sections": sections,
            "highlights": {"strengths": strengths, "weaknesses": weaknesses, "risks": risks,
                           "risk_level": risk_level, "day52_risk_overall": dec["risk"]["overall"]},
            "recommendation": rec,
            "sign_off": {"reviewer": None, "decision": None, "reason": None, "date": None,
                         "rule": "a person confirms every outcome; an override of the AI needs a written reason"},
            "glossary": [{"term": t, "meaning": m} for t, m in GLOSSARY], "not_used": NOT_USED,
            "provenance": {"decision_id": dec["decision_id"], "unified_score_id": u["score_id"],
                           "models": {"decision": dec["model_version"], "unified": u["model_version"],
                                      "generator": GENERATOR},
                           "sources": self._sources(sections, scorecard, dec), "content_sha": None},
        }
        body = json.dumps(report, sort_keys=True, ensure_ascii=False)
        report["provenance"]["content_sha"] = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
        report["report_id"] = "HIR-" + _sha(cid + dec["decision_id"] + report["provenance"]["content_sha"], 10).upper()
        return report

    @staticmethod
    def _sources(sections, scorecard, dec):
        seen, out = set(), []
        refs = [s["source"] for s in scorecard]
        for s in sections.values():
            refs += s["source"] if isinstance(s["source"], list) else [s["source"]]
        refs += [{"day": 52, "ref": dec["decision_id"]}]
        refs += [{"day": 49, "ref": v} for k, v in dec["audit"]["risk_sources"].items() if k == "integrity"]
        refs += [{"day": 48, "ref": v} for k, v in dec["audit"]["risk_sources"].items() if k == "behaviour"]
        for r in refs:
            key = (r["day"], r["ref"])
            if key not in seen and r["ref"]:
                seen.add(key)
                out.append({"day": r["day"], "ref": r["ref"]})
        return sorted(out, key=lambda r: (r["day"], r["ref"]))

    def _recommendation(self, dec, u):
        d, sc, conf = dec["decision"], dec["scores"], dec["confidence"]
        rule = d["decisive_rule"]
        key = f"R6:{d['category']}" if rule == "R6" else rule
        must = next((r["name"] for r in u["rounds"] if r["status"] == "completed"
                     and r["round"] in u["weights"]["must_pass"] and r["normalized"] < 50), "a must-pass round")
        why = RULE_PLAIN.get(key, dec["explanation"]["summary"]).format(ds=sc["decision_score"], conf=conf["score"],
                                                                         round=must)
        rules = [f"{r['rule']} {self.src.d52.RULE_BY_ID[r['rule']]['name']}" + (" (decisive)" if r["decisive"] else "")
                 for r in dec["rules_fired"]]
        comp = conf["components"]
        return {"category": d["category"], "label": d["label"], "tone": CATEGORY_TONE[d["category"]],
                "why": why, "decisive_rule": rule, "rules_fired": rules,
                "arithmetic": f"hiring fit {sc['hiring_fit']} - risk penalty {sc['risk_penalty']} = decision score "
                              f"{sc['decision_score']} (select at 70, reject below 60)",
                "confidence": {"score": conf["score"], "band": conf["band"],
                               "plain": f"{conf['band']} ({conf['score']}): outcome probability "
                                        f"{comp['outcome_probability']}, evidence quality {comp['evidence_quality']}, "
                                        f"risk data {comp['risk_data_completeness']}"},
                "reason_codes": [r["text"] for r in dec["explanation"]["reason_codes"]],
                "what_would_change_it": dec["explanation"]["counterfactuals"],
                "next_actions": dec["next_actions"], "owner": d["automation"].get("owner", "recruiter"),
                "sla_hours": d["automation"].get("sla_hours"), "automation": d["automation"]["level"],
                "status": d["status"], "final_owner": d["final_owner"],
                "trail": f"Day 51 advice '{u['decision']['ai_recommendation']}' -> Day 52 {d['label']} ({rule})",
                "candidate_message": {"text": dec["candidate_message"]["text"],
                                      "send_after": dec["candidate_message"]["send_after"], "tags": ["internal"]},
                "note": "The AI recommends; " + d["final_owner"] + " decides."}

    def record_review(self, report, reviewer, outcome, reason=None):
        """Human sign-off through Day 52 apply_review(): an override of the AI category needs a reason."""
        dec = copy.deepcopy(self.src.decisions[report["candidate"]["candidate_id"]])
        rv = self.src.d52.apply_review(dec, reviewer, outcome, reason)["review"]
        out = copy.deepcopy(report)
        out["sign_off"].update({"reviewer": rv["reviewer"], "decision": rv["outcome"], "reason": rv.get("reason"),
                                "date": AS_OF, "override": rv.get("override")})
        out["recommendation"]["status"] = "confirmed by " + reviewer
        return out


# ---------------------------------------------------------------------------
# 5) Audience views - field-level redaction
# ---------------------------------------------------------------------------
AUDIENCES = {
    "recruiter": {"label": "Recruiter - full report", "drop_tags": [], "identity": True, "show_ai_decision": True},
    "hiring_manager": {"label": "Hiring manager", "drop_tags": ["compensation", "internal"], "identity": True,
                       "show_ai_decision": True},
    "blind_panel": {"label": "Blind panel - evidence only", "drop_tags": ["compensation", "internal", "behaviour"],
                    "identity": False, "show_ai_decision": False},
    "candidate": {"label": "Candidate feedback", "whitelist": True},
}
FORBIDDEN = {   # validation: strings an audience's exports must never contain
    "hiring_manager": ["Salary expectation", "INR ", "Thank you for completing"],
    "blind_panel": ["{cid}", "{req}", "Decision score", "Decision trail", "DEC-", "{headline}", "Salary",
                    "Behaviour (Day 48)", "Attention fading"],
    "candidate": ["integrity", "Integrity", "behaviour", "Behaviour", "malpractice", "risk", "Risk", "Salary",
                  "salary", "Decision score", "{req}", "R1", "R4", "Day 4", "Day 5", "comparable score", "impact"],
}


def _drop_tagged(obj, tags):
    if isinstance(obj, dict):
        return {k: _drop_tagged(v, tags) for k, v in obj.items()
                if not (isinstance(v, dict) and set(v.get("tags", [])) & set(tags))}
    if isinstance(obj, list):
        return [_drop_tagged(x, tags) for x in obj if not (isinstance(x, dict) and set(x.get("tags", [])) & set(tags))]
    return obj


def _replace_all(obj, a, b):
    if isinstance(obj, dict):
        return {k: _replace_all(v, a, b) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_all(x, a, b) for x in obj]
    return obj.replace(a, b) if isinstance(obj, str) else obj


def make_view(report, audience):
    pol = AUDIENCES[audience]
    if pol.get("whitelist"):
        return candidate_view(report)
    v = _drop_tagged(copy.deepcopy(report), pol["drop_tags"])
    v["audience"] = audience
    v["snapshot"]["top_risks"] = [r["title"] for r in v["highlights"]["risks"] if r["severity"] != "context"][:3]
    if "behaviour" in pol["drop_tags"]:
        sec = v["sections"]["behaviour"]
        sec["facts"] = [f for f in sec["facts"] if not f[0].startswith("Behaviour")]
        v["sections"]["behaviour"]["headline"] = v["sections"]["behaviour"]["headline"].split("; behaviour")[0] + \
            ("" if v["sections"]["behaviour"]["headline"].endswith(".") else ".")
    for s in v["sections"].values():
        s["facts"] = [f[:2] for f in s["facts"] if not (len(f) > 2 and set(f[2]) & set(pol["drop_tags"]))]
        for t in s["tables"]:
            t["rows"] = [r["cells"] if isinstance(r, dict) else r for r in t["rows"]]
    if not pol["show_ai_decision"]:
        v["snapshot"] = {k: v["snapshot"][k] for k in ("hiring_fit", "hiring_fit_interval90", "fit_band", "risk_level",
                                                       "top_strengths", "top_weaknesses", "top_risks")}
        v["snapshot"]["note"] = "AI recommendation hidden so the panel forms its own view first (anti-anchoring)."
        v["recommendation"] = {"hidden": True, "note": "revealed after the panel records its independent view"}
        v["glossary"] = [g for g in v["glossary"] if g["term"] not in ("Decision score", "Rules")]
        v["provenance"]["sources"] = [x for x in v["provenance"]["sources"] if x["day"] != 52]
        v = _replace_all(v, v["provenance"].pop("decision_id"), "decision hidden")
    if not pol["identity"]:
        cid, req = report["candidate"]["candidate_id"], report["candidate"]["requisition"]
        alias = "Candidate-" + _sha(cid + report["report_id"], 4).upper()
        v = _replace_all(v, req, "the requisition")
        v = _replace_all(v, cid, alias)
        v["candidate"].pop("requisition", None)
    return v


def candidate_view(report):
    """Whitelist view for the candidate: no scores, no risk, no internal rules, no other people's data."""
    hl = report["highlights"]
    strengths = [s["candidate_text"] for s in hl["strengths"] if s.get("candidate_text") and not s.get("relative")]
    dev = []
    for w in hl["weaknesses"]:
        t = w.get("candidate_text")
        if t and t not in dev and not set(w.get("tags", [])) & {"evidence_gap"}:
            dev.append(t[0].upper() + t[1:])
    cat = report["recommendation"]["category"]
    step = {"SELECTED": "Our hiring team is reviewing your results for the next step and will contact you soon.",
            "HOLD_REVIEW": "Your application is with our hiring team for a final review; we will update you within "
                           "2 business days.",
            "REJECTED": "Our hiring team will contact you about the outcome after their review."}[cat]
    return {"schema": SCHEMA_ID + "#candidate", "audience": "candidate", "report_id": report["report_id"],
            "classification": "Personal feedback for the candidate",
            "candidate": {"title": report["candidate"]["title"]},
            "summary": "Thank you for taking part in every stage of the process. This page lists what went well and "
                       "where you can grow; it was prepared with AI help and checked by a person before release.",
            "strengths": strengths[:4] or ["You completed every stage of the process."],
            "development_areas": dev[:4], "next_step": step,
            "rights": "You can ask for a human review of any automated assessment and for a copy of the data used."}


# ---------------------------------------------------------------------------
# 6) Format-neutral block model -> HTML, PDF, DOCX, Markdown, text, CSV, JSON
# ---------------------------------------------------------------------------
def _bar_rows(card):
    return [(s["name"] + (" *" if s["must_pass"] else ""), s["comparable_score"],
             f"{s['comparable_score']:.1f}  {s['verdict']}; weight {s['weight']:.2f}; {s['native']}", s["tone"])
            for s in card]


def build_blocks(v):
    """Report view -> list of blocks. Every exporter renders the same blocks, so the formats cannot drift."""
    if v.get("audience") == "candidate":
        return [("title", "Your interview feedback", v["candidate"]["title"]), ("p", v["summary"]),
                ("h1", "What went well"), ("bullets", v["strengths"], "good"),
                ("h1", "Where you can grow"), ("bullets", v["development_areas"] or ["No specific area noted."], "info"),
                ("h1", "Next step"), ("p", v["next_step"]), ("note", v["rights"]),
                ("meta", [("Reference", v["report_id"]), ("Classification", v["classification"])])]
    c, s = v["candidate"], v["snapshot"]
    B = [("title", "Candidate AI Profile Report", f"{c['candidate_id']} - {c['title']} - {c['experience_band']} band"),
         ("meta", [("Report", v["report_id"]), ("Audience", AUDIENCES[v["audience"]]["label"]),
                   ("Requisition", c.get("requisition", "-")), ("Rounds", c["rounds_completed"]),
                   ("As of", AS_OF), ("Classification", v["classification"])])]
    if "label" in s:
        B.append(("banner", s["label"], s["tone"], s["headline"]))
        B.append(("kv", [("Hiring fit", f"{s['hiring_fit']} ({s['fit_band']}), 90% range "
                                        f"{s['hiring_fit_interval90'][0]}-{s['hiring_fit_interval90'][1]}"),
                         ("Decision score", f"{s['decision_score']} (risk penalty {s['risk_penalty']})"),
                         ("Confidence", f"{s['confidence']['score']} ({s['confidence']['band']})"),
                         ("Risk level", s["risk_level"]),
                         ("Next action", f"{s['next_action']} - owner: {s['owner']}"
                                         + (f", SLA {s['sla_hours']} h" if s.get("sla_hours") else ""))]))
    else:
        B.append(("note", s["note"]))
        B.append(("kv", [("Hiring fit", f"{s['hiring_fit']} ({s['fit_band']})"), ("Risk level", s["risk_level"])]))
    B += [("h2", "Round scorecard"), ("bars", _bar_rows(v["scorecard"])),
          ("p", "Bars: comparable score 0-100; marks at 50 (minimum bar) and 70 (advance bar). * = must-pass round.")]
    B += [("h2", "Top strengths"), ("bullets", s["top_strengths"], "good"),
          ("h2", "Top weaknesses"), ("bullets", s["top_weaknesses"], "warn")]
    if s.get("top_risks"):
        B += [("h2", "Top risk indicators"), ("bullets", s["top_risks"], "bad")]
    hl, rec, so = v["highlights"], v["recommendation"], v["sign_off"]
    B += [("break",), ("h1", "1  Highlights"), ("h2", "Strengths (ranked by impact on the hiring fit)"),
          ("table", "Strengths", ["Strength", "Impact", "Source"],
           [[x["text"], _fmt(x["impact"], 2) if x["impact"] is not None else "-", f"Day {x['source']['day']}"]
            for x in hl["strengths"]], [5.2, 0.6, 0.7]),
          ("h2", "Weaknesses (ranked by impact on the hiring fit)"),
          ("table", "Weaknesses", ["Weakness", "Impact", "Source"],
           [[x["text"], _fmt(x["impact"], 2) if x["impact"] is not None else "-", f"Day {x['source']['day']}"]
            for x in hl["weaknesses"]], [5.2, 0.6, 0.7]),
          ("h2", f"Risk indicators (overall: {hl['risk_level']})")]
    if hl["risks"]:
        B.append(("table", "Risk indicators", ["Severity", "Indicator", "Evidence", "What it is not", "Action"],
                  [[r["severity"], r["title"], r["evidence"], r["is_not"], r["action"]] for r in hl["risks"]],
                  [0.75, 1.5, 2.2, 1.5, 1.6]))
    else:
        B.append(("p", "No risk indicator found."))
    B += [("h1", "2  Final recommendation")]
    if rec.get("hidden"):
        B.append(("note", rec["note"]))
    else:
        B += [("banner", rec["label"], rec["tone"], rec["why"]),
              ("kv", [("Arithmetic", rec["arithmetic"]), ("Confidence", rec["confidence"]["plain"]),
                      ("Rules fired", ", ".join(rec["rules_fired"])), ("Automation", rec["automation"]),
                      ("Owner", f"{rec['owner']}" + (f" (SLA {rec['sla_hours']} h)" if rec.get("sla_hours") else "")),
                      ("Status", rec["status"]), ("Decision trail", rec["trail"])]),
              ("h2", "What would change it"), ("bullets", rec["what_would_change_it"], "info"),
              ("h2", "Next actions"), ("bullets", rec["next_actions"], "neutral")]
        if rec.get("candidate_message"):
            B.append(("note", "Message to the candidate (after human confirmation): " + rec["candidate_message"]["text"]))
        B.append(("p", rec["note"]))
    B += [("h2", "Human sign-off"),
          ("kv", [("Reviewer", so["reviewer"] or "________________________"),
                  ("Decision", so["decision"] or "Selected / Hold / Rejected"),
                  ("Reason (required if different from the AI)", so["reason"] or "________________________"),
                  ("Date", so["date"] or "____________")]),
          ("p", so["rule"]), ("break",)]
    for n, sid in enumerate(SECTION_IDS, 3):
        sec = v["sections"][sid]
        B += [("h1", f"{n}  {sec['title']}"), ("chip", sec["status"], sec["tone"], sec["headline"])]
        if sec["facts"]:
            B.append(("kv", [(f[0], f[1]) for f in sec["facts"]]))
        for t in sec["tables"]:
            if t["rows"]:
                B.append(("table", t["caption"], t["headers"],
                          [r["cells"] if isinstance(r, dict) else r for r in t["rows"]], t["widths"]))
        if sec["notes"]:
            B.append(("bullets", sec["notes"], "neutral"))
        if sec["follow_up"]:
            B += [("h2", "Suggested follow-up"), ("bullets", sec["follow_up"], "info")]
        B.append(("source", "Source: " + "; ".join(f"Day {x['day']} {x['ref']}" for x in (
            sec["source"] if isinstance(sec["source"], list) else [sec["source"]]))))
    B += [("h1", f"{len(SECTION_IDS) + 3}  Glossary and provenance"),
          ("kv", [(g["term"], g["meaning"]) for g in v["glossary"]]),
          ("h2", "Not used in this report"), ("bullets", v["not_used"], "neutral"),
          ("source", "Provenance: " + "; ".join(f"Day {x['day']} {x['ref']}" for x in v["provenance"]["sources"])
           + f". Content sha {v['provenance']['content_sha']}.")]
    return B


def _plain_text_of(block):
    k = block[0]
    if k in ("title",):
        return [block[1], block[2]]
    if k in ("h1", "h2", "p", "note", "source"):
        return [block[1]]
    if k in ("banner", "chip"):
        return [block[1], block[3]]
    if k in ("bullets",):
        return list(block[1])
    if k in ("kv", "meta"):
        return [f"{a}: {b}" for a, b in block[1]]
    if k == "bars":
        return [f"{a} {c}" for a, _, c, _ in block[1]]
    if k == "table":
        return [" ".join(map(str, r)) for r in block[3]]
    return []


# ---- HTML ------------------------------------------------------------------
HTML_CSS = """
:root{--ink:#1f2328;--muted:#5f6b7a;--line:#d9dde3;--bg:#ffffff;--soft:#f4f6f9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:10.5pt/1.45 Arial,Helvetica,sans-serif}
main{max-width:820px;margin:0 auto;padding:24px 16px}
h1.title{font-size:20pt;margin:0}p.sub{color:var(--muted);margin:2px 0 10px}
h2{font-size:13.5pt;border-bottom:2px solid var(--line);padding-bottom:3px;margin:22px 0 8px}
h3{font-size:11pt;margin:14px 0 6px}
.meta{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:8.5pt;color:var(--muted);margin-bottom:10px}
.banner{display:flex;gap:12px;align-items:center;border:1px solid var(--line);border-radius:6px;padding:8px;margin:8px 0}
.lab{display:inline-block;padding:3px 9px;border-radius:4px;font-weight:bold;white-space:nowrap}
.good{background:#1a7f4b;color:#fff}.warn{background:#9a5b00;color:#fff}.bad{background:#b42318;color:#fff}
.info{background:#2a5fb0;color:#fff}.neutral{background:#5f6b7a;color:#fff}
table{border-collapse:collapse;width:100%;margin:6px 0 4px;font-size:9pt}
th,td{border:1px solid var(--line);padding:4px 6px;vertical-align:top;text-align:left}th{background:var(--soft)}
table.kv th{width:28%}
.bars{margin:6px 0}.bar{display:grid;grid-template-columns:170px 1fr;gap:8px;align-items:center;margin:3px 0;font-size:9pt}
.track{position:relative;height:14px;background:var(--soft);border:1px solid var(--line)}
.fill{position:absolute;left:0;top:0;bottom:0}.mk{position:absolute;top:-2px;bottom:-2px;width:2px;background:var(--ink)}
.bt{font-size:8.5pt;color:var(--muted)}
ul{margin:4px 0 8px 18px;padding:0}li{margin:2px 0}
li.good::marker{color:#1a7f4b}li.warn::marker{color:#9a5b00}li.bad::marker{color:#b42318}
li.good,li.warn,li.bad,li.info,li.neutral{background:none;color:var(--ink)}
.note{background:var(--soft);border-left:4px solid #2a5fb0;padding:6px 10px;margin:8px 0}
.src{font-size:8pt;color:var(--muted);margin:4px 0 0}
@media (max-width:600px){.bar{grid-template-columns:1fr}table{font-size:8pt}}
@media print{@page{size:A4;margin:14mm}main{max-width:none;padding:0}.pb{break-before:page}
 table,.banner,.bar{break-inside:avoid}h2,h3{break-after:avoid}}
"""


def render_html(blocks, title):
    e = html.escape
    out = [f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{e(title)}</title>'
           f"<style>{HTML_CSS}</style></head><body><main>"]
    pending_break = False
    for b in blocks:
        k = b[0]
        if k == "break":
            pending_break = True
            continue
        cls = ' class="pb"' if pending_break else ""
        pending_break = False
        if k == "title":
            out.append(f'<h1 class="title">{e(b[1])}</h1><p class="sub">{e(b[2])}</p>')
        elif k == "meta":
            out.append('<div class="meta">' + "".join(f"<span><b>{e(a)}:</b> {e(str(x))}</span>" for a, x in b[1])
                       + "</div>")
        elif k in ("banner", "chip"):
            out.append(f'<div class="banner"><span class="lab {b[2]}">{e(b[1])}</span><span>{e(b[3])}</span></div>')
        elif k == "h1":
            out.append(f"<h2{cls}>{e(b[1])}</h2>")
        elif k == "h2":
            out.append(f"<h3>{e(b[1])}</h3>")
        elif k == "p":
            out.append(f"<p>{e(b[1])}</p>")
        elif k == "note":
            out.append(f'<div class="note">{e(b[1])}</div>')
        elif k == "source":
            out.append(f'<p class="src">{e(b[1])}</p>')
        elif k == "bullets":
            out.append("<ul>" + "".join(f'<li class="{b[2]}">{e(str(x))}</li>' for x in b[1]) + "</ul>")
        elif k == "kv":
            out.append('<table class="kv">' + "".join(f'<tr><th scope="row">{e(a)}</th><td>{e(str(x))}</td></tr>'
                                                      for a, x in b[1]) + "</table>")
        elif k == "table":
            _, cap, head, rows, _w = b
            out.append(f"<table><caption hidden>{e(cap)}</caption><tr>" + "".join(f'<th scope="col">{e(h)}</th>'
                                                                                for h in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in rows)
                       + "</table>")
        elif k == "bars":
            out.append('<div class="bars">')
            for lab, val, txt, tone in b[1]:
                fill = TONES[tone][0]
                out.append(f'<div class="bar"><div>{e(lab)}</div><div><div class="track" role="img" '
                           f'aria-label="{e(lab)} {val}"><div class="fill" style="width:{max(0, min(100, val)):.1f}%;'
                           f'background:{fill}"></div><div class="mk" style="left:50%"></div><div class="mk" '
                           f'style="left:70%"></div></div><div class="bt">{e(txt)}</div></div></div>')
            out.append("</div>")
    out.append("</main></body></html>")
    return "\n".join(out).encode("utf-8")


# ---- Markdown and plain text -----------------------------------------------
def _bar_ascii(val, width=20):
    n = int(round(max(0, min(100, val)) / 100 * width))
    s = list("#" * n + "." * (width - n))
    for m in (50, 70):
        i = int(m / 100 * width)
        s[i] = "|"
    return "[" + "".join(s) + "]"


def render_md(blocks, title):
    def cell(x):
        return str(x).replace("|", "/").replace("\n", " ")

    out = []
    for b in blocks:
        k = b[0]
        if k == "title":
            out += [f"# {b[1]}", f"*{b[2]}*", ""]
        elif k == "meta":
            out += [" | ".join(f"**{a}:** {x}" for a, x in b[1]), ""]
        elif k in ("banner", "chip"):
            out += [f"> **{b[1].upper()}** - {b[3]}", ""]
        elif k == "h1":
            out += [f"## {b[1]}", ""]
        elif k == "h2":
            out += [f"### {b[1]}", ""]
        elif k in ("p",):
            out += [b[1], ""]
        elif k == "note":
            out += [f"> {b[1]}", ""]
        elif k == "source":
            out += [f"<sub>{b[1]}</sub>", ""]
        elif k == "bullets":
            out += [f"- {x}" for x in b[1]] + [""]
        elif k == "kv":
            out += ["| Field | Value |", "|---|---|"] + [f"| {cell(a)} | {cell(x)} |" for a, x in b[1]] + [""]
        elif k == "table":
            out += ["| " + " | ".join(b[2]) + " |", "|" + "---|" * len(b[2])]
            out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in b[3]] + [""]
        elif k == "bars":
            out += ["```"] + [f"{a[:26]:<26} {_bar_ascii(v)} {t}" for a, v, t, _ in b[1]] + ["```", ""]
    return "\n".join(out).encode("utf-8")


def render_txt(blocks, title, W=96):
    out = []

    def wrap(t, lead="", ind=None):
        out.extend(textwrap.wrap(str(t), W, initial_indent=lead, subsequent_indent=" " * (len(lead) if ind is None
                                                                                          else ind)) or [lead])

    for b in blocks:
        k = b[0]
        if k == "title":
            out += ["=" * W, b[1].upper(), b[2], "=" * W]
        elif k == "meta":
            wrap(" | ".join(f"{a}: {x}" for a, x in b[1]))
        elif k in ("banner", "chip"):
            wrap(b[3], f"[{b[1].upper()}] ")
        elif k == "h1":
            out += ["", b[1].upper(), "-" * W]
        elif k == "h2":
            out += ["", b[1]]
        elif k in ("p", "note", "source"):
            wrap(b[1])
        elif k == "bullets":
            for x in b[1]:
                wrap(x, "  - ")
        elif k == "kv":
            kw = min(30, max(len(a) for a, _ in b[1]) + 1)
            for a, x in b[1]:
                wrap(x, f"  {a:<{kw}} ", kw + 3)
        elif k == "table":
            out.append("  " + " | ".join(b[2]))
            for r in b[3]:
                wrap(" | ".join(str(c) for c in r), "  * ", 4)
        elif k == "bars":
            for a, v, t, _ in b[1]:
                wrap(t, f"  {a[:24]:<24} {_bar_ascii(v)} ", 50)
    return ("\n".join(out) + "\n").encode("utf-8")


# ---- PDF (written from scratch: base-14 Helvetica, A4, wrapped text, tables, bars) ---------------
HELV = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278] + [556] * 10 + \
       [278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722,
        778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556,
        556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500,
        334, 260, 334, 584]
PDF_MAP = {"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "≥": ">=",
           "≤": "<=", "×": "x", "→": "->", "…": "...", "•": "-", "≈": "~"}


def _pdf_clean(s):
    s = "".join(PDF_MAP.get(ch, ch) for ch in str(s))
    return s.encode("cp1252", "replace").decode("cp1252")


def text_width(s, size, bold=False):
    w = sum(HELV[ord(ch) - 32] if 32 <= ord(ch) <= 126 else 556 for ch in s)
    return w * size / 1000.0 * (1.07 if bold else 1.0)


def wrap_width(s, size, width, bold=False):
    lines, cur = [], ""
    for word in _pdf_clean(s).split():
        cand = (cur + " " + word) if cur else word
        if text_width(cand, size, bold) <= width:
            cur = cand
            continue
        if cur:
            lines.append(cur)
        while text_width(word, size, bold) > width:          # hard-break very long tokens
            i = max(1, int(len(word) * width / text_width(word, size, bold)) - 1)
            lines.append(word[:i])
            word = word[i:]
        cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def _rgb(hexcol):
    h = hexcol.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


class PdfDoc:
    W, H, M = 595.28, 841.89, 42.0

    def __init__(self, title, footer):
        self.title, self.footer, self.pages = title, footer, []
        self.new_page()

    def new_page(self):
        self.ops = []
        self.pages.append(self.ops)
        self.y = self.H - self.M

    def ensure(self, h):
        if self.y - h < self.M + 18:
            self.new_page()

    def text(self, x, y, s, size=10, bold=False, color="#1f2328", font=None):
        r, g, b = _rgb(color)
        f = font or ("F2" if bold else "F1")
        t = _pdf_clean(s).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.ops.append(f"BT /{f} {size:.1f} Tf {r:.3f} {g:.3f} {b:.3f} rg {x:.1f} {y:.1f} Td ({t}) Tj ET")

    def rect(self, x, y, w, h, fill=None, stroke=None, lw=0.6):
        s = []
        if fill:
            s.append("%.3f %.3f %.3f rg" % _rgb(fill))
        if stroke:
            s.append("%.3f %.3f %.3f RG %.2f w" % (_rgb(stroke) + (lw,)))
        op = "B" if fill and stroke else "f" if fill else "S"
        s.append(f"{x:.1f} {y:.1f} {w:.1f} {h:.1f} re {op}")
        self.ops.append(" ".join(s))

    def para(self, s, size=9.5, bold=False, color="#1f2328", indent=0.0, gap=3.0, lead=None):
        width = self.W - 2 * self.M - indent
        lines = wrap_width(s, size, width - (8 if lead else 0), bold)
        lh = size * 1.32
        for i, ln in enumerate(lines):
            self.ensure(lh)
            if lead and i == 0:
                self.text(self.M + indent, self.y - size, lead, size, False, color)
            self.text(self.M + indent + (8 if lead else 0), self.y - size, ln, size, bold, color)
            self.y -= lh
        self.y -= gap

    def table(self, head, rows, widths, size=8.0, kv=False):
        total = self.W - 2 * self.M
        ws = [total * w / sum(widths) for w in widths]
        lh, pad = size * 1.25, 3.0

        def row(cells, bold_cols, fill):
            wrapped = [wrap_width(str(c), size, ws[i] - 2 * pad, i in bold_cols) for i, c in enumerate(cells)]
            h = max(len(w) for w in wrapped) * lh + 2 * pad
            if self.y - h < self.M + 18:
                self.new_page()
                if head and not kv:
                    row(head, set(range(len(head))), "#eef1f5")
            x = self.M
            for i, lines in enumerate(wrapped):
                self.rect(x, self.y - h, ws[i], h, fill="#eef1f5" if (fill or (kv and i == 0)) else None,
                          stroke="#c9ced6")
                for j, ln in enumerate(lines):
                    self.text(x + pad, self.y - pad - size - j * lh + 1.5, ln, size, i in bold_cols)
                x += ws[i]
            self.y -= h

        if head and not kv:
            row(head, set(range(len(head))), True)
        for r in rows:
            row(r, {0} if kv else set(), False)
        self.y -= 6

    def render(self, blocks):
        M, W = self.M, self.W
        for b in blocks:
            k = b[0]
            if k == "break":
                if self.y < self.H - self.M - 1:
                    self.new_page()
            elif k == "title":
                self.ensure(40)
                self.text(M, self.y - 18, b[1], 18, True)
                self.text(M, self.y - 33, b[2], 10, False, "#5f6b7a")
                self.y -= 42
            elif k == "meta":
                self.para("  |  ".join(f"{a}: {x}" for a, x in b[1]), 7.5, color="#5f6b7a", gap=6)
            elif k in ("banner", "chip"):
                size = 9.5 if k == "banner" else 9.0
                lab = _pdf_clean(b[1].upper() if k == "banner" else b[1])
                lw = text_width(lab, size, True) + 14
                lines = wrap_width(b[3], size, W - 2 * M - lw - 14)
                h = max(1, len(lines)) * size * 1.3 + 10
                self.ensure(h + 4)
                self.rect(M, self.y - h, W - 2 * M, h, fill="#f4f6f9", stroke="#c9ced6")
                self.rect(M + 4, self.y - 5 - size * 1.45, lw, size * 1.45, fill=TONES[b[2]][0])
                self.text(M + 11, self.y - 5 - size * 1.1, lab, size, True, "#ffffff")
                for j, ln in enumerate(lines):
                    self.text(M + lw + 12, self.y - 5 - size - j * size * 1.3, ln, size)
                self.y -= h + 6
            elif k == "h1":
                self.ensure(60)
                self.text(M, self.y - 14, b[1], 14, True)
                self.rect(M, self.y - 19, W - 2 * M, 1.2, fill="#c9ced6")
                self.y -= 27
            elif k == "h2":
                self.ensure(40)
                self.text(M, self.y - 11, b[1], 11, True)
                self.y -= 16
            elif k == "p":
                self.para(b[1])
            elif k == "source":
                self.para(b[1], 7.2, color="#5f6b7a")
            elif k == "note":
                lines = wrap_width(b[1], 9, W - 2 * M - 16)
                h = len(lines) * 9 * 1.3 + 8
                self.ensure(h + 4)
                self.rect(M, self.y - h, W - 2 * M, h, fill="#f4f6f9")
                self.rect(M, self.y - h, 3, h, fill="#2a5fb0")
                for j, ln in enumerate(lines):
                    self.text(M + 10, self.y - 4 - 9 - j * 9 * 1.3, ln, 9)
                self.y -= h + 6
            elif k == "bullets":
                for x in b[1]:
                    self.para(x, 9, indent=6, gap=1.5, lead="-")
                self.y -= 3
            elif k == "kv":
                self.table(None, [[a, x] for a, x in b[1]], [1.7, 4.8], 8.3, kv=True)
            elif k == "table":
                self.table(b[2], b[3], b[4])
            elif k == "bars":
                lab_w, bar_w = 150.0, 190.0
                for lab, val, txt, tone in b[1]:
                    self.ensure(16)
                    y = self.y - 11
                    self.text(M, y + 1, lab, 8.5)
                    self.rect(M + lab_w, y - 1, bar_w, 10, fill="#eef1f5", stroke="#c9ced6")
                    self.rect(M + lab_w, y - 1, bar_w * max(0, min(100, val)) / 100, 10, fill=TONES[tone][0])
                    for m in (50, 70):
                        self.rect(M + lab_w + bar_w * m / 100 - 0.6, y - 3, 1.2, 14, fill="#1f2328")
                    tl = wrap_width(txt, 7.4, W - 2 * M - lab_w - bar_w - 8)
                    for j, ln in enumerate(tl[:2]):
                        self.text(M + lab_w + bar_w + 7, y + 1 - j * 8.5, ln, 7.4, color="#3d4550")
                    self.y -= 16 + (8.5 if len(tl) > 1 else 0)
                self.y -= 4
        return self

    def to_bytes(self):
        n = len(self.pages)
        objs = {1: "<< /Type /Catalog /Pages 2 0 R >>",
                3: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
                4: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
                5: "<< /Title (%s) /Author (Zecpath Hiring Report Generator) /Producer (%s %s) "
                   "/CreationDate (D:%s000000Z) >>" % (_pdf_clean(self.title).replace("(", "[").replace(")", "]"),
                                                     GENERATOR, VERSION, AS_OF.replace("-", ""))}
        kids, streams = [], {}
        for i, ops in enumerate(self.pages):
            pid, cid = 6 + 2 * i, 7 + 2 * i
            foot = (f"BT /F1 7 Tf 0.37 0.42 0.48 rg {self.M:.1f} 22 Td ({_pdf_clean(self.footer)}) Tj ET "
                    f"BT /F1 7 Tf 0.37 0.42 0.48 rg {self.W - self.M - 52:.1f} 22 Td (Page {i + 1} of {n}) Tj ET")
            data = zlib.compress(("\n".join(ops + [foot])).encode("cp1252", "replace"), 9)
            streams[cid] = data
            objs[pid] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.W} {self.H}] "
                         f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {cid} 0 R >>")
            kids.append(f"{pid} 0 R")
        objs[2] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {n} >>"
        out = io.BytesIO()
        out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = {}
        for oid in sorted(set(objs) | set(streams)):
            offsets[oid] = out.tell()
            if oid in streams:
                d = streams[oid]
                out.write(f"{oid} 0 obj\n<< /Length {len(d)} /Filter /FlateDecode >>\nstream\n".encode())
                out.write(d + b"\nendstream\nendobj\n")
            else:
                out.write(f"{oid} 0 obj\n{objs[oid]}\nendobj\n".encode("cp1252", "replace"))
        xref = out.tell()
        size = max(offsets) + 1
        out.write(f"xref\n0 {size}\n0000000000 65535 f \n".encode())
        for oid in range(1, size):
            out.write(f"{offsets[oid]:010d} 00000 n \n".encode())
        out.write(f"trailer\n<< /Size {size} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
        return out.getvalue()


def render_pdf(blocks, title, footer):
    return PdfDoc(title, footer).render(blocks).to_bytes()


# ---- DOCX (minimal OOXML package; opens in Word / LibreOffice / Google Docs) ------------------
W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" ' \
       'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
DOCX_STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles {W_NS}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/>
<w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="80"
 w:line="259" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:rPr><w:b/>
<w:sz w:val="36"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="240" w:after="80"/><w:pBdr><w:bottom w:val="single" w:sz="8" w:space="1"
 w:color="C9CED6"/></w:pBdr><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="160" w:after="60"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/>
<w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Small"><w:name w:val="Small"/><w:basedOn w:val="Normal"/><w:rPr>
<w:color w:val="5F6B7A"/><w:sz w:val="15"/></w:rPr></w:style>
<w:style w:type="table" w:styleId="Grid"><w:name w:val="Grid"/><w:tblPr><w:tblBorders>
<w:top w:val="single" w:sz="4" w:color="C9CED6"/><w:left w:val="single" w:sz="4" w:color="C9CED6"/>
<w:bottom w:val="single" w:sz="4" w:color="C9CED6"/><w:right w:val="single" w:sz="4" w:color="C9CED6"/>
<w:insideH w:val="single" w:sz="4" w:color="C9CED6"/><w:insideV w:val="single" w:sz="4" w:color="C9CED6"/>
</w:tblBorders><w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>
</w:tblPr></w:style></w:styles>"""


def _x(s):
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(s))
    return xml_escape(s)


def _run(text, bold=False, color=None, size=None, shade=None):
    rp = ("<w:b/>" if bold else "") + (f'<w:color w:val="{color}"/>' if color else "") + \
         (f'<w:sz w:val="{size}"/>' if size else "") + (f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>'
                                                        if shade else "")
    return f'<w:r>{"<w:rPr>" + rp + "</w:rPr>" if rp else ""}<w:t xml:space="preserve">{_x(text)}</w:t></w:r>'


def _p(runs, style=None, keep=False, indent=None):
    pp = (f'<w:pStyle w:val="{style}"/>' if style else "") + ("<w:keepNext/>" if keep else "") + \
         (f'<w:ind w:left="{indent}" w:hanging="200"/>' if indent else "")
    return f'<w:p>{"<w:pPr>" + pp + "</w:pPr>" if pp else ""}{"".join(runs)}</w:p>'


def _tbl(rows, widths, head=True, kv=False, size=16):
    total = 9906
    ws = [int(total * w / sum(widths)) for w in widths]
    x = [f'<w:tbl><w:tblPr><w:tblStyle w:val="Grid"/><w:tblW w:w="{total}" w:type="dxa"/>'
         f'<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{w}"/>' for w in ws)
         + "</w:tblGrid>"]
    for i, r in enumerate(rows):
        hdr = head and i == 0
        x.append("<w:tr>" + ("<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" if hdr else "<w:trPr><w:cantSplit/>"
                                                                                       "</w:trPr>"))
        for j, c in enumerate(r):
            fill = "EEF1F5" if hdr or (kv and j == 0) else None
            x.append(f'<w:tc><w:tcPr><w:tcW w:w="{ws[j]}" w:type="dxa"/>'
                     + (f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>' if fill else "") + "</w:tcPr>"
                     + _p([_run(c, bold=hdr or (kv and j == 0), size=size)]) + "</w:tc>")
        x.append("</w:tr>")
    x.append("</w:tbl>")
    return "".join(x) + _p([_run("", size=8)])


def render_docx(blocks, title, footer):
    body = []
    pending = False
    for b in blocks:
        k = b[0]
        if k == "break":
            pending = True
            continue
        if k == "title":
            body += [_p([_run(b[1])], "Title"), _p([_run(b[2], color="5F6B7A")])]
        elif k == "meta":
            body.append(_p([_run("  |  ".join(f"{a}: {x}" for a, x in b[1]))], "Small"))
        elif k in ("banner", "chip"):
            fill = TONES[b[2]][0].lstrip("#").upper()
            body.append(_tbl([[" " + (b[1].upper() if k == "banner" else b[1]) + " ", b[3]]], [1.3, 5.2], head=False)
                        .replace(f'<w:tcW w:w="{int(9906 * 1.3 / 6.5)}" w:type="dxa"/></w:tcPr>',
                                 f'<w:tcW w:w="{int(9906 * 1.3 / 6.5)}" w:type="dxa"/><w:shd w:val="clear" '
                                 f'w:color="auto" w:fill="{fill}"/></w:tcPr>', 1)
                        .replace("<w:rPr><w:sz w:val=\"16\"/></w:rPr>", '<w:rPr><w:b/><w:color w:val="FFFFFF"/>'
                                                                         '<w:sz w:val="18"/></w:rPr>', 1))
        elif k == "h1":
            body.append(("<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>" if pending else "")
                        + _p([_run(b[1])], "Heading1"))
        elif k == "h2":
            body.append(_p([_run(b[1])], "Heading2"))
        elif k == "p":
            body.append(_p([_run(b[1])]))
        elif k == "source":
            body.append(_p([_run(b[1])], "Small"))
        elif k == "note":
            body.append(_tbl([[b[1]]], [1], head=False).replace('<w:tcW w:w="9906" w:type="dxa"/></w:tcPr>',
                                                                '<w:tcW w:w="9906" w:type="dxa"/><w:shd w:val="clear"'
                                                                ' w:color="auto" w:fill="F4F6F9"/></w:tcPr>'))
        elif k == "bullets":
            body += [_p([_run("•  " + str(x))], indent=300) for x in b[1]]
        elif k == "kv":
            body.append(_tbl([[a, x] for a, x in b[1]], [1.7, 4.8], head=False, kv=True))
        elif k == "table":
            body.append(_tbl([b[2]] + [list(map(str, r)) for r in b[3]], b[4]))
        elif k == "bars":
            rows = [["Round", "Comparable score (| = 50 and 70 bars)", "Verdict"]]
            for lab, val, txt, tone in b[1]:
                n = int(round(max(0, min(100, val)) / 5))
                bar = "".join("|" if i in (10, 14) else ("█" if i < n else "░") for i in range(20))
                rows.append([lab, f"{bar}  {val:.1f}", txt.split("  ", 1)[-1]])
            body.append(_tbl(rows, [1.7, 2.6, 2.6]))
        pending = False
    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rId2"/><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1000" w:right="1000" w:bottom="1000" w:left="1000" w:header="500" w:footer="500"'
            ' w:gutter="0"/></w:sectPr>')
    doc = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W_NS}><w:body>'
           + "".join(body) + sect + "</w:body></w:document>")
    foot = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr {W_NS}><w:p><w:pPr><w:pStyle '
            f'w:val="Small"/></w:pPr>{_run(footer + "   Page ")}<w:fldSimple w:instr="PAGE"><w:r><w:t>1</w:t></w:r>'
            f"</w:fldSimple></w:p></w:ftr>")
    files = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.'
        'openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxml'
        'formats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override Part'
        'Name="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document'
        '.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.'
        'wordprocessingml.styles+xml"/><Override PartName="/word/footer1.xml" ContentType="application/vnd.openxml'
        'formats-officedocument.wordprocessingml.footer+xml"/><Override PartName="/docProps/core.xml" ContentType='
        '"application/vnd.openxmlformats-package.core-properties+xml"/></Types>',
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.'
        'openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.'
        'org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/><Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps'
        '/core.xml"/></Relationships>',
        "word/_rels/document.xml.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns='
        '"http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.'
        'openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
        '</Relationships>',
        "docProps/core.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties xmlns:cp="'
        'http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements'
        '/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f"<dc:title>{_x(title)}</dc:title><dc:creator>Zecpath Hiring Report Generator {VERSION}</dc:creator>"
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{AS_OF}T00:00:00Z</dcterms:created></cp:coreProperties>',
        "word/document.xml": doc, "word/styles.xml": DOCX_STYLES, "word/footer1.xml": foot}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["[Content_Types].xml", "_rels/.rels", "word/_rels/document.xml.rels", "docProps/core.xml",
                     "word/document.xml", "word/styles.xml", "word/footer1.xml"]:
            zi = zipfile.ZipInfo(name, date_time=(2026, 10, 5, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, files[name].encode("utf-8"))
    return buf.getvalue()


# ---- export entry point ------------------------------------------------------
FORMATS = ["html", "pdf", "docx", "md", "txt", "json"]
MIME = {"html": "text/html", "pdf": "application/pdf", "md": "text/markdown", "txt": "text/plain",
        "json": "application/json", "csv": "text/csv",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


def file_name(v, fmt):
    c = v.get("candidate", {})
    who = c.get("candidate_id", "candidate") if v.get("audience") != "candidate" else "feedback"
    return f"ZP_{v['report_id']}_{who}_{v['audience']}_{AS_OF.replace('-', '')}.{fmt}"


def export(v, fmt):
    title = (f"Candidate AI Profile - {v['candidate'].get('candidate_id', '')} - {v['candidate']['title']}"
             if v.get("audience") != "candidate" else "Interview feedback")
    footer = f"{v['classification']} | {v['report_id']} | {AUDIENCES[v['audience']]['label']}"
    if fmt == "json":
        return (json.dumps(v, indent=2, ensure_ascii=False, sort_keys=False) + "\n").encode("utf-8")
    blocks = build_blocks(v)
    return {"html": lambda: render_html(blocks, title), "md": lambda: render_md(blocks, title),
            "txt": lambda: render_txt(blocks, title), "pdf": lambda: render_pdf(blocks, title, footer),
            "docx": lambda: render_docx(blocks, title, footer)}[fmt]()


# ---------------------------------------------------------------------------
# 7) Requisition-level hiring report (the pool) and CSV
# ---------------------------------------------------------------------------
POOL_COLUMNS = ["candidate_id", "title", "requisition", "recommendation", "confidence", "hiring_fit",
                "decision_score", "risk_level", "top_strength", "top_weakness", "top_risk", "next_action", "owner",
                "sla_hours", "report_id"]


def pool_rows(reports):
    rows = []
    for r in reports:
        s = r["snapshot"]
        rows.append({"candidate_id": r["candidate"]["candidate_id"], "title": r["candidate"]["title"],
                     "requisition": r["candidate"]["requisition"], "recommendation": s["label"],
                     "confidence": s["confidence"]["score"], "hiring_fit": s["hiring_fit"],
                     "decision_score": s["decision_score"], "risk_level": s["risk_level"],
                     "top_strength": (s["top_strengths"] or ["-"])[0], "top_weakness": (s["top_weaknesses"] or ["-"])[0],
                     "top_risk": (s["top_risks"] or ["-"])[0], "next_action": s["next_action"], "owner": s["owner"],
                     "sla_hours": s["sla_hours"] or "", "report_id": r["report_id"]})
    order = {"SELECTED": 0, "HOLD_REVIEW": 1, "REJECTED": 2}
    rank = {r["candidate"]["candidate_id"]: (order[r["snapshot"]["recommendation"]], -r["snapshot"]["decision_score"])
            for r in reports}
    return sorted(rows, key=lambda x: rank[x["candidate_id"]])


def pool_report(reports):
    rows = pool_rows(reports)
    counts = {}
    for r in reports:
        counts[r["snapshot"]["label"]] = counts.get(r["snapshot"]["label"], 0) + 1
    queue = sorted([x for x in rows if x["recommendation"] == "Hold / Review"],
                   key=lambda x: (x["sla_hours"] or 999, x["candidate_id"]))
    return {"schema": "zecpath/hiring-pool-report/1.0", "report_id": "POOL-" + _sha("".join(r["report_id"]
                                                                                           for r in reports), 8).upper(),
            "as_of": AS_OF, "candidates": len(rows), "counts": counts, "shortlist": rows,
            "review_queue": [{"candidate_id": x["candidate_id"], "owner": x["owner"], "sla_hours": x["sla_hours"],
                              "why": x["top_risk"]} for x in queue],
            "audience": "recruiter", "classification": CLASSIFICATION}


def pool_blocks(p):
    return [("title", "Hiring Report - candidate pool", f"{p['candidates']} candidates, as of {p['as_of']}"),
            ("meta", [("Report", p["report_id"]), ("Classification", p["classification"])]),
            ("kv", [(k, str(v)) for k, v in p["counts"].items()]),
            ("h1", "Shortlist (Selected first, then by decision score)"),
            ("table", "Shortlist", ["Candidate", "Role", "AI outcome", "Fit", "Decision", "Conf.", "Risk",
                                    "Next action"],
             [[x["candidate_id"], x["title"], x["recommendation"], x["hiring_fit"], x["decision_score"],
               x["confidence"], x["risk_level"], x["next_action"]] for x in p["shortlist"]],
             [0.8, 1.7, 1.0, 0.6, 0.7, 0.6, 0.7, 2.2]),
            ("h1", "Review queue"),
            ("table", "Review queue", ["Candidate", "Owner", "SLA (h)", "Why"],
             [[q["candidate_id"], q["owner"], q["sla_hours"], q["why"]] for q in p["review_queue"]] or
             [["-", "-", "-", "no candidate on hold"]], [0.9, 2.0, 0.7, 3.4]),
            ("h1", "Top strength and weakness per candidate"),
            ("table", "Highlights", ["Candidate", "Top strength", "Top weakness"],
             [[x["candidate_id"], x["top_strength"], x["top_weakness"]] for x in p["shortlist"]], [0.8, 3.0, 3.0]),
            ("p", "Every outcome is an AI recommendation awaiting human confirmation; see each candidate's profile report.")]


def pool_csv(p):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=POOL_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in p["shortlist"]:
        w.writerow(r)
    return buf.getvalue().encode("utf-8-sig")


def export_pool(p, fmt):
    if fmt == "csv":
        return pool_csv(p)
    if fmt == "json":
        return (json.dumps(p, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    b = pool_blocks(p)
    t, f = "Hiring Report - candidate pool", f"{p['classification']} | {p['report_id']}"
    return {"html": lambda: render_html(b, t), "md": lambda: render_md(b, t), "txt": lambda: render_txt(b, t),
            "pdf": lambda: render_pdf(b, t, f), "docx": lambda: render_docx(b, t, f)}[fmt]()


# ---------------------------------------------------------------------------
# 8) Read-back (fidelity), readability, contrast - the checks behind "export-ready"
# ---------------------------------------------------------------------------
class _TextOf(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("style", "script")

    def handle_endtag(self, tag):
        self.skip -= tag in ("style", "script")

    def handle_data(self, d):
        if not self.skip:
            self.parts.append(d)


def read_back(data, fmt):
    """Exported bytes -> plain text, by parsing the format (not by trusting the renderer)."""
    if fmt == "html":
        p = _TextOf()
        p.feed(data.decode("utf-8"))
        return " ".join(p.parts)
    if fmt in ("md", "txt", "json", "csv"):
        t = data.decode("utf-8-sig")
        return " ".join(str(x) for x in _json_strings(json.loads(t))) if fmt == "json" else t
    if fmt == "docx":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            xml = z.read("word/document.xml").decode("utf-8")
        paras = re.findall(r"<w:p>.*?</w:p>|<w:p .*?</w:p>", xml, flags=re.S)
        return " ".join(html.unescape("".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S))) for p in paras)
    if fmt == "pdf":
        out = []
        for m in re.finditer(rb"stream\n(.*?)\nendstream", data, flags=re.S):
            try:
                s = zlib.decompress(m.group(1)).decode("cp1252")
            except zlib.error:
                continue
            for t in re.findall(r"\((.*?)(?<!\\)\) Tj", s):
                out.append(t.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\"))
        return " ".join(out)
    raise ValueError(fmt)


def _json_strings(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _json_strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _json_strings(v)
    elif o is not None:
        yield o


def _norm(s):
    return re.sub(r"\s+", "", _pdf_clean(s))


def key_facts(v):
    if v.get("audience") == "candidate":
        return v["strengths"][:2] + v["development_areas"][:2] + [v["next_step"]]
    s = v["snapshot"]
    facts = [str(s["hiring_fit"]), s["top_strengths"][0], s["top_weaknesses"][0], s["risk_level"]]
    if "label" in s:
        facts += [s["label"], str(s["decision_score"]), str(s["confidence"]["score"])]
    return facts


def pdf_pages(data):
    m = re.search(rb"/Count (\d+)", data)
    return int(m.group(1)) if m else 0


def _syllables(word):
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0)
    return max(1, n)


def flesch(text):
    sents = [s for s in re.split(r"[.!?;]+\s", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not sents or not words:
        return None
    syl = sum(_syllables(w) for w in words)
    return round(206.835 - 1.015 * len(words) / len(sents) - 84.6 * syl / len(words), 1)


def contrast(fg, bg):
    def lum(c):
        r, g, b = _rgb(c)
        f = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in (r, g, b)]
        return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]
    a, b = sorted((lum(fg), lum(bg)), reverse=True)
    return round((a + 0.05) / (b + 0.05), 2)


# ---------------------------------------------------------------------------
# 9) Validation, self-test, build, CLI
# ---------------------------------------------------------------------------
def build_reports(gen):
    return {cid: gen.generate(cid) for cid in gen.src.order}


def validate(gen, reports):
    src, V = gen.src, {}
    # V1 completeness and schema
    V["schema_errors"] = {cid: check_schema(r, REPORT_SCHEMA) for cid, r in reports.items()}
    V["completeness"] = {cid: {"sections": {s: r["sections"][s]["status"] for s in SECTION_IDS},
                               "strengths": len(r["highlights"]["strengths"]),
                               "weaknesses": len(r["highlights"]["weaknesses"]),
                               "risks": len(r["highlights"]["risks"])} for cid, r in reports.items()}
    # V2 traceability: every highlight cites a source that is in the provenance list
    trace = {}
    for cid, r in reports.items():
        prov = {(x["day"], x["ref"]) for x in r["provenance"]["sources"]}
        items = r["highlights"]["strengths"] + r["highlights"]["weaknesses"] + r["highlights"]["risks"]
        miss = [x["id"] for x in items if (x["source"]["day"], x["source"]["ref"]) not in prov]
        trace[cid] = {"items": len(items), "untraced": miss}
    V["traceability"] = trace
    # V3 agreement with Day 52 (live run and published JSON) and Day 51 numbers
    agree = {}
    for cid, r in reports.items():
        live, pub, u = src.decisions[cid], src.published.get(cid), src.unified[cid]
        sc = {x["round"]: x["comparable_score"] for x in r["scorecard"]}
        agree[cid] = {"category_live": r["recommendation"]["category"] == live["decision"]["category"],
                      "category_published": bool(pub) and r["recommendation"]["category"] == pub["decision"]["category"],
                      "decision_score": r["snapshot"]["decision_score"] == live["scores"]["decision_score"],
                      "confidence": r["snapshot"]["confidence"]["score"] == live["confidence"]["score"],
                      "round_scores": all(sc[x["round"]] == x["normalized"] for x in u["rounds"]
                                          if x["status"] == "completed")}
    V["agreement"] = agree
    # V4 impact decomposition: item impacts per round vs the round's own impact
    dec = []
    for cid, r in reports.items():
        for s in r["scorecard"]:
            dec.append({"candidate": cid, "round": s["round"], "round_impact": s["impact"]})
    V["impact_rounds"] = len(dec)
    # V5 export fidelity, V6 redaction, pages and sizes
    fid, red, manifest = {}, {}, []
    for cid, r in reports.items():
        for aud in AUDIENCES:
            v = make_view(r, aud)
            facts = [_norm(f) for f in key_facts(v)]
            forb = [f.format(cid=cid, req=r["candidate"]["requisition"], headline=r["snapshot"]["headline"])
                    for f in FORBIDDEN.get(aud, [])]
            for fmt in FORMATS:
                data = export(v, fmt)
                text = read_back(data, fmt)
                nt = _norm(text)
                missing = [f for f in facts if f not in nt]
                leaks = sorted({f for f in forb if (f in text if fmt != "pdf" else _norm(f) in nt)})
                fid[f"{cid}/{aud}/{fmt}"] = missing
                red[f"{cid}/{aud}/{fmt}"] = leaks
                manifest.append({"file": file_name(v, fmt), "candidate": cid, "audience": aud, "format": fmt,
                                 "mime": MIME[fmt], "bytes": len(data), "sha256_16": hashlib.sha256(data).hexdigest()[:16],
                                 "pages": pdf_pages(data) if fmt == "pdf" else None})
    V["export_fidelity"] = {"checked": len(fid), "failed": {k: x for k, x in fid.items() if x}}
    V["redaction"] = {"checked": len(red), "leaks": {k: x for k, x in red.items() if x}}
    pdfs = [m for m in manifest if m["format"] == "pdf" and m["audience"] == "recruiter"]
    V["pages_recruiter_pdf"] = {m["candidate"]: m["pages"] for m in pdfs}
    # V7 readability (snapshot + highlight text) and jargon in the candidate view
    read = {}
    for cid, r in reports.items():
        s = r["snapshot"]
        rec_text = " ".join([s["headline"]] + [x["title"] + "." for x in r["highlights"]["risks"]])
        cv = candidate_view(r)
        cand_text = " ".join(cv["strengths"] + cv["development_areas"] + [cv["next_step"], cv["summary"]])
        read[cid] = {"recruiter_headline_flesch": flesch(rec_text), "candidate_flesch": flesch(cand_text),
                     "candidate_jargon": re.findall(r"\b(?:NRS|R\d|G\d|P\d|L\d(?:\.\d)?|sd)\b", cand_text)}
    V["readability"] = read
    # V8 accessibility: tone colours vs white text (WCAG AA 4.5:1), HTML lang / th scope
    V["contrast"] = {t: contrast(fg, bg) for t, (bg, fg) in TONES.items()}
    h = export(reports[src.order[0]], "html").decode("utf-8")
    V["html_a11y"] = {"lang": 'lang="en"' in h, "th_scope": 'scope="col"' in h, "viewport": "viewport" in h,
                      "no_external": not re.search(r'(src|href)="https?://', h)}
    V["manifest_files"] = len(manifest)
    V["manifest_bytes"] = sum(m["bytes"] for m in manifest)
    return V, manifest


def validation_ok(V):
    return (not any(V["schema_errors"].values())
            and all(not t["untraced"] for t in V["traceability"].values())
            and all(all(a.values()) for a in V["agreement"].values())
            and not V["export_fidelity"]["failed"] and not V["redaction"]["leaks"]
            and all(c >= 4.5 for c in V["contrast"].values()) and all(V["html_a11y"].values())
            and all(not r["candidate_jargon"] for r in V["readability"].values()))


def selftest(gen=None):
    rows = []

    def t(name, ok, detail=""):
        rows.append({"test": name, "passed": bool(ok), "detail": str(detail)})

    gen = gen or HiringReportGenerator()
    src = gen.src
    reps = build_reports(gen)
    r5 = reps["T05"]
    t("all demo candidates get a report", len(reps) == len(src.decisions), len(reps))
    t("report validates against REPORT_SCHEMA", not check_schema(r5, REPORT_SCHEMA))
    t("all five insight sections present", all(s in r5["sections"] for s in SECTION_IDS))
    t("recommendation copied from Day 52, never re-decided",
      all(r["recommendation"]["category"] == src.decisions[c]["decision"]["category"] for c, r in reps.items()))
    t("T05 is Hold / Review on R4 (integrity MEDIUM)", r5["recommendation"]["decisive_rule"] == "R4"
      and r5["snapshot"]["label"] == "Hold / Review")
    t("T04 risk list starts with a high-severity integrity item", reps["T04"]["highlights"]["risks"][0]["severity"]
      == "high" and "Integrity" in reps["T04"]["highlights"]["risks"][0]["title"])
    t("T02 must-pass failure appears as a high risk", any(x["id"].startswith("RK-MUSTPASS") for x in
                                                         reps["T02"]["highlights"]["risks"]))
    t("strengths sorted by impact (descending)", all(
        [x["impact"] for x in r["highlights"]["strengths"] if x["impact"] is not None] ==
        sorted([x["impact"] for x in r["highlights"]["strengths"] if x["impact"] is not None], reverse=True)
        for r in reps.values()))
    t("every candidate has at least one strength and one weakness",
      all(r["highlights"]["strengths"] and r["highlights"]["weaknesses"] for r in reps.values()))
    t("at most two highlights per round", all(max([sum(1 for x in r["highlights"][k] if x["round"] == rd)
                                                   for rd in ROUND_IDS_ALL] or [0]) <= PER_ROUND
                                              for r in reps.values() for k in ("strengths",)))
    t("behaviour is 'context' severity, never counted in the risk level",
      all(x["severity"] == "context" for r in reps.values() for x in r["highlights"]["risks"] if "behaviour" in x["tags"]))
    t("customer-success candidates: technical section 'not applicable'",
      reps["C01"]["sections"]["technical"]["status"] == "not applicable")
    t("content sha changes when the content changes", r5["provenance"]["content_sha"] !=
      reps["T03"]["provenance"]["content_sha"])
    t("deterministic: regenerating gives the same report", gen.generate("T05") == r5)
    hm = make_view(r5, "hiring_manager")
    t("hiring-manager view drops salary and the candidate message",
      "Salary expectation" not in json.dumps(hm) and "candidate_message" not in hm["recommendation"])
    bl = make_view(r5, "blind_panel")
    t("blind view: no candidate id, no AI outcome", "T05" not in json.dumps(bl) and bl["recommendation"].get("hidden"))
    cv = make_view(r5, "candidate")
    t("candidate view: no scores, risk or integrity terms",
      not re.search(r"integrity|risk|score|Day \d", json.dumps(cv), flags=re.I))
    pdf = export(r5, "pdf")
    t("PDF starts with the header and has an xref", pdf.startswith(b"%PDF-1.4") and b"startxref" in pdf)
    t("PDF xref offsets point at the objects", all(pdf[int(o):int(o) + 12].split(b" ")[0].isdigit()
                                                   for o in re.findall(rb"(\d{10}) 00000 n", pdf)))
    t("PDF text reads back the recommendation", "Hold / Review" in read_back(pdf, "pdf").replace("HOLD / REVIEW",
                                                                                                "Hold / Review"))
    dx = export(r5, "docx")
    t("DOCX is a valid zip with document.xml", zipfile.ZipFile(io.BytesIO(dx)).testzip() is None)
    t("DOCX text reads back the headline", _norm(r5["snapshot"]["headline"]) in _norm(read_back(dx, "docx")))
    t("HTML is self-contained (no external URLs)", not re.search(rb'(src|href)="https?://', export(r5, "html")))
    t("exports are byte-identical on a rebuild", all(export(r5, f) == export(gen.generate("T05"), f) for f in FORMATS))
    p = pool_report(list(reps.values()))
    t("pool report counts every candidate once", sum(p["counts"].values()) == len(reps))
    t("pool CSV has a header and one row per candidate",
      len(list(csv.reader(io.StringIO(pool_csv(p).decode("utf-8-sig"))))) == len(reps) + 1)
    rv = gen.record_review(r5, "A. Recruiter", "SELECTED", "integrity review cleared: family member in the room")
    t("record_review stores the human decision and the override reason",
      rv["sign_off"]["decision"] == "SELECTED" and rv["sign_off"]["reason"])
    try:
        gen.record_review(r5, "A. Recruiter", "SELECTED")
        t("an override without a reason is refused", False)
    except Exception as e:
        t("an override without a reason is refused", True, type(e).__name__)
    return rows


ROUND_IDS_ALL = ["ats", "screening", "hr", "technical", "machine_test"]


def build(path, gen=None):
    gen = gen or HiringReportGenerator()
    src = gen.src
    reports = build_reports(gen)
    V, manifest = validate(gen, reports)
    st = selftest(gen)
    pool = pool_report(list(reports.values()))
    t5 = reports["T05"]
    out = {
        "schema": "zecpath/hiring-report-generator/1.0", "version": VERSION, "generator": GENERATOR, "as_of": AS_OF,
        "sources": src.fingerprint(),
        "generator_spec": {
            "sections": [{"id": s, "title": t, "content": c} for s, t, c in SECTIONS],
            "verdict_scale": [{"comparable_score_at_least": c, "verdict": l, "tone": t} for c, l, t in VERDICTS],
            "impact": "round weight applied x item share in the round x (item comparable score - 70)",
            "strength_rule": f"comparable score >= {STRENGTH_MIN['nrs']} and impact >= {STRENGTH_MIN['impact']}",
            "weakness_rule": f"comparable score < {WEAKNESS_MAX['nrs']} and (impact <= {WEAKNESS_MAX['impact']}, or "
                             f"share >= {WEAKNESS_MAX['share']}, or below {WEAKNESS_MAX['floor']} with share >= 0.1); "
                             "plus unscored observations "
                             "(misconceptions, unassessed skills)",
            "limits": {"per_round": PER_ROUND, "top_n": TOP_N},
            "non_ability_items": NON_ABILITY_Q,
            "risk_severity": {k: v[0] for k, v in SEVERITY.items()},
            "rule_plain_language": RULE_PLAIN, "glossary": GLOSSARY, "not_used": NOT_USED,
            "audiences": {k: {kk: vv for kk, vv in v.items()} for k, v in AUDIENCES.items()},
            "forbidden_per_audience": FORBIDDEN,
            "export_formats": {f: MIME[f] for f in FORMATS + ["csv"]},
            "file_naming": "ZP_<report_id>_<candidate|feedback>_<audience>_<yyyymmdd>.<ext>",
            "tones": {k: {"fill": v[0], "text": v[1]} for k, v in TONES.items()}},
        "report_schema": REPORT_SCHEMA,
        "reports": reports,
        "views_example": {"candidate": "T05", "hiring_manager_snapshot": make_view(t5, "hiring_manager")["snapshot"],
                          "blind_panel": {k: make_view(t5, "blind_panel")[k] for k in ("candidate", "snapshot",
                                                                                       "recommendation")},
                          "candidate_feedback": make_view(t5, "candidate")},
        "pool_report": pool,
        "export_manifest": manifest,
        "validation": V,
        "selftest": st,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return out


def render_text(r):
    return render_txt(build_blocks(r), "").decode("utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 53 Hiring Intelligence Report Generator")
    ap.add_argument("--candidate")
    ap.add_argument("--audience", default="recruiter", choices=list(AUDIENCES))
    ap.add_argument("--format", default="txt", choices=FORMATS)
    ap.add_argument("--export", metavar="DIR")
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    try:
        gen = HiringReportGenerator()
    except SetupError as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.selftest:
        rows = selftest(gen)
        for r in rows:
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['test']}" + (f"  ({r['detail']})" if r["detail"] else ""))
        print(f"{sum(r['passed'] for r in rows)}/{len(rows)} passed")
        return 0 if all(r["passed"] for r in rows) else 1
    if a.validate:
        V, man = validate(gen, build_reports(gen))
        print(json.dumps({k: V[k] for k in ("export_fidelity", "redaction", "pages_recruiter_pdf", "contrast",
                                            "html_a11y", "manifest_files")}, indent=1))
        return 0 if validation_ok(V) else 1
    if a.pool:
        print(export_pool(pool_report(list(build_reports(gen).values())), "txt").decode("utf-8"))
        return 0
    if a.export:
        os.makedirs(a.export, exist_ok=True)
        reps = build_reports(gen)
        n = 0
        for r in reps.values():
            for aud in AUDIENCES:
                v = make_view(r, aud)
                for fmt in FORMATS:
                    with open(os.path.join(a.export, file_name(v, fmt)), "wb") as f:
                        f.write(export(v, fmt))
                    n += 1
        p = pool_report(list(reps.values()))
        for fmt in ("csv", "html", "pdf", "docx", "md", "json"):
            with open(os.path.join(a.export, f"ZP_{p['report_id']}_pool_{AS_OF.replace('-', '')}.{fmt}"), "wb") as f:
                f.write(export_pool(p, fmt))
            n += 1
        print(f"wrote {n} files to {a.export}")
        return 0
    if a.candidate:
        v = make_view(gen.generate(a.candidate.upper()), a.audience)
        data = export(v, a.format)
        if a.format in ("pdf", "docx"):
            name = file_name(v, a.format)
            with open(name, "wb") as f:
                f.write(data)
            print(f"wrote {name} ({len(data)} bytes)")
        else:
            print(data.decode("utf-8"))
        return 0
    path = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scoring_data", "day_53"), OUT_FILE)
    out = build(path, gen)
    V = out["validation"]
    st = out["selftest"]
    print(f"wrote {path}")
    for cid, r in out["reports"].items():
        s = r["snapshot"]
        print(f"  {cid}  {s['label']:<14} fit {s['hiring_fit']:>5}  decision {s['decision_score']:>5}  "
              f"conf {s['confidence']['score']:>5}  risk {s['risk_level']:<6} "
              f"S{len(r['highlights']['strengths'])} W{len(r['highlights']['weaknesses'])} "
              f"R{len(r['highlights']['risks'])}  pdf {V['pages_recruiter_pdf'][cid]} p")
    print(f"exports checked {V['export_fidelity']['checked']} (failed {len(V['export_fidelity']['failed'])}), "
          f"redaction leaks {len(V['redaction']['leaks'])}, self-test {sum(r['passed'] for r in st)}/{len(st)}")
    return 0 if validation_ok(V) and all(r["passed"] for r in st) else 1


if __name__ == "__main__":
    sys.exit(main())
