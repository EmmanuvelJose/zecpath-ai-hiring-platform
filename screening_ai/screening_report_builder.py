"""
Day 28 - AI Screening Report Generator
=======================================
Single-file module covering the three Day 28 deliverables:

  1) AI screening report builder   -> ScreeningReportBuilder
        turns raw AI evaluations (Day 25 structured answers, Day 26 screening
        score, Day 27 behavioral summary) into one structured report object
  2) Recruiter-ready report format -> REPORT_SCHEMA + renderers
        JSON (system), HTML (read / print to PDF), Markdown, plain text, DOCX
  3) Sample screening reports      -> SAMPLE_SESSIONS (3 candidates)
        python screening_report_builder.py  writes all samples to ./screening_reports

The report answers the recruiter's questions in a fixed order:
  Decision -> Salary / Availability / Skills highlights -> Key answers
  -> Strengths -> Risks -> Missing data -> Suggested follow-up questions

Standard library only. python-docx is optional and only needed for DOCX export;
if it is not installed the DOCX file is skipped with a message.

Usage
-----
  python screening_report_builder.py                          # build 3 sample reports
  python screening_report_builder.py --out reports --formats json,html,md
  python screening_report_builder.py --input sessions.json    # your own sessions

Session input format (one dict, or a list of dicts)
  candidate : {id, name, email}
  job       : {id, title, required_skills[], preferred_skills[], min_years,
               salary_budget{min,max,currency}, max_notice_days,
               work_mode, relocation_required, location}
  questions : {question_id: question text}                       (optional)
  score     : Day 26 FinalScreeningScore (overall_score, category_scores,
               per_question_scores[], consistency_adjustments[], recommendation)
  answers   : Day 25 structured answers (question_id, category, intent,
               completeness, cleaned_text, entities{}, requires_followup)
  behavior  : Day 27 report summary (optional)
  report_date : YYYY-MM-DD (optional, default today)
"""
from __future__ import annotations

import argparse
import html as _html
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
PERIOD_TO_ANNUAL = {"annual": 1, "yearly": 1, "monthly": 12, "weekly": 52, "hourly": 2080}
RECOMMENDATION_LABELS = {
    "advance": ("Advance to interview", "#15803d"),
    "hold": ("Hold - keep in pipeline", "#b45309"),
    "manual_review": ("Recruiter review needed", "#b45309"),
    "reject": ("Not recommended", "#b91c1c"),
}
STATUS_BY_INTENT = {"direct_answer": "answered", "vague": "vague", "refusal": "refused",
                    "off_topic": "off_topic", "missing": "no_response",
                    "clarification_request": "unanswered"}
# facts a recruiter needs before moving a candidate forward: key -> (label, question category)
REQUIRED_FACTS = {
    "years": ("Total years of experience", "experience"),
    "skills": ("Skills list", "skills"),
    "amount": ("Salary expectation", "salary"),
    "notice_period_days": ("Notice period", "availability"),
    "willing_to_relocate": ("Relocation preference", "availability"),
}
STATUS_LABEL = {"confirmed": "CONFIRMED", "claimed": "CLAIMED ONLY", "not_mentioned": "NOT MENTIONED"}
SESSION_REQUIRED = ("candidate", "job", "score", "answers")
ALL_FORMATS = ("json", "html", "md", "txt", "docx")

# The report schema (JSON Schema draft-07, trimmed to the top-level contract)
REPORT_SCHEMA: dict = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "ScreeningReport",
    "type": "object",
    "required": ["meta", "candidate", "job", "decision", "highlights", "key_answers",
                 "strengths", "risks", "missing_data", "follow_up_questions"],
    "properties": {
        "meta": {"type": "object", "required": ["report_id", "generated_on", "schema_version"]},
        "candidate": {"type": "object", "required": ["id", "name"]},
        "job": {"type": "object", "required": ["id", "title"]},
        "decision": {"type": "object", "required": ["overall_score", "recommendation", "label", "rationale"]},
        "scorecard": {"type": "object", "additionalProperties": {"type": "number"}},
        "highlights": {"type": "object", "required": ["salary", "availability", "experience", "skills"]},
        "key_answers": {"type": "array", "items": {"type": "object"}},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "object", "required": ["severity", "text"]}},
        "missing_data": {"type": "array", "items": {"type": "object"}},
        "follow_up_questions": {"type": "array", "items": {"type": "string"}},
        "behavior": {"type": ["object", "null"]},
    },
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def money(amount: float, currency: str = "INR") -> str:
    """Format an amount: 12,00,000 grouping for INR, 1,200,000 for other currencies."""
    n = int(round(amount))
    if currency != "INR":
        return f"{currency} {n:,}"
    digits = str(abs(n))
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return "INR " + ("-" if n < 0 else "") + ",".join(groups + [tail])


def pct(value: float, base: float) -> float:
    return round((value - base) / base * 100, 1) if base else 0.0


def validate_session(session: dict) -> None:
    """Raise ValueError with a readable message if the session is unusable."""
    missing = [k for k in SESSION_REQUIRED if k not in session]
    if missing:
        raise ValueError(f"session is missing required key(s): {', '.join(missing)}")
    for section, keys in (("candidate", ("id", "name")), ("job", ("id", "title"))):
        absent = [k for k in keys if k not in session[section]]
        if absent:
            raise ValueError(f"session['{section}'] is missing: {', '.join(absent)}")
    for a in session["answers"]:
        if "question_id" not in a or "intent" not in a:
            raise ValueError("every answer needs 'question_id' and 'intent'")


def validate_report(report: dict) -> None:
    """Check the report carries every top-level key required by REPORT_SCHEMA."""
    missing = [k for k in REPORT_SCHEMA["required"] if k not in report]
    if missing:
        raise ValueError(f"report is missing required key(s): {', '.join(missing)}")


# --------------------------------------------------------------------------
# 1) AI screening report builder
# --------------------------------------------------------------------------
class ScreeningReportBuilder:
    """Session (Day 25/26/27 outputs) -> structured screening report (dict)."""

    # ---- fact extraction --------------------------------------------------
    @staticmethod
    def _answers_by_question(answers: list[dict]) -> dict[str, dict]:
        """One representative answer per question: a usable answer beats a silence,
        refusal or clarification request; among equals the later answer wins."""
        best: dict[str, dict] = {}
        for a in answers:
            qid = a["question_id"]
            usable = a["intent"] in ("direct_answer", "vague") and a.get("completeness") != "silence_timeout"
            current = best.get(qid)
            if current is None or usable or current["intent"] not in ("direct_answer", "vague"):
                best[qid] = a
        return best

    @staticmethod
    def _facts(answers: list[dict]) -> dict:
        """Merge entities from direct answers; later answers override earlier ones."""
        facts: dict[str, Any] = {}
        for a in answers:
            if a["intent"] != "direct_answer":
                continue
            entities = a.get("entities") or {}
            for key, value in entities.items():
                if value in (None, [], ""):
                    continue
                # total experience comes from the answer that names a role/company;
                # skill-specific years ("Python for 5 years") must not overwrite it
                if key == "years" and "years" in facts and not ({"role", "company"} & entities.keys()):
                    continue
                facts[key] = value
        return facts

    @staticmethod
    def _skills(job: dict, answers: list[dict]) -> list[dict]:
        confirmed: dict[str, str] = {}
        claimed: dict[str, str] = {}
        for a in answers:
            for skill in (a.get("entities") or {}).get("skills") or []:
                skill = skill.lower()
                if a["intent"] == "direct_answer" and not a.get("requires_followup"):
                    confirmed.setdefault(skill, a["question_id"])
                elif a["intent"] in ("direct_answer", "vague"):
                    claimed.setdefault(skill, a["question_id"])
        rows = []
        for kind, names in (("required", job.get("required_skills", [])),
                            ("preferred", job.get("preferred_skills", []))):
            for name in names:
                key = name.lower()
                if key in confirmed:
                    status, source = "confirmed", confirmed[key]
                elif key in claimed:
                    status, source = "claimed", claimed[key]
                else:
                    status, source = "not_mentioned", None
                rows.append({"skill": name, "type": kind, "status": status, "source_question": source})
        return rows

    @staticmethod
    def _salary(job: dict, facts: dict, answers: list[dict]) -> dict:
        budget = job.get("salary_budget") or {}
        currency = budget.get("currency", "INR")
        out: dict[str, Any] = {"disclosed": False, "status": "not_disclosed",
                               "summary": "Not disclosed", "budget": budget or None}
        if facts.get("amount") is None:
            refused = any(a["intent"] == "refusal" and a.get("category") == "salary" for a in answers)
            if refused:
                out["summary"] = "Declined to disclose"
            return out
        annual = facts["amount"] * PERIOD_TO_ANNUAL.get(facts.get("period", "annual"), 1)
        out.update(disclosed=True, annual_amount=annual, currency=facts.get("currency", currency),
                   negotiable=facts.get("negotiable"))
        low, high = budget.get("min"), budget.get("max")
        text = money(annual, currency)
        if low is None or high is None:
            out.update(status="no_budget", summary=f"{text} per year")
        elif annual > high:
            out.update(status="above_budget", variance_pct=pct(annual, high),
                       summary=f"{text} per year - {pct(annual, high)}% above budget max")
        elif annual < low:
            out.update(status="below_budget", variance_pct=pct(annual, low),
                       summary=f"{text} per year - {abs(pct(annual, low))}% below budget min")
        else:
            out.update(status="within_budget", summary=f"{text} per year - within budget")
        if facts.get("negotiable"):
            out["summary"] += " (negotiable)"
        return out

    @staticmethod
    def _availability(job: dict, facts: dict, as_of: date) -> dict:
        notice = facts.get("notice_period_days")
        limit = job.get("max_notice_days")
        out: dict[str, Any] = {"notice_period_days": notice,
                               "willing_to_relocate": facts.get("willing_to_relocate"),
                               "work_arrangement": facts.get("work_arrangement"),
                               "earliest_start": None, "status": "unknown",
                               "summary": "Notice period not provided"}
        if notice is not None:
            out["earliest_start"] = (as_of + timedelta(days=int(notice))).isoformat()
            within = limit is None or notice <= limit
            out["status"] = "meets_requirement" if within else "exceeds_limit"
            out["summary"] = f"{int(notice)}-day notice, earliest start {out['earliest_start']}"
            if not within:
                out["summary"] += f" (limit {limit} days)"
        relocate = facts.get("willing_to_relocate")
        if relocate is not None:
            out["summary"] += "; " + ("willing to relocate" if relocate else "not willing to relocate")
        if facts.get("work_arrangement"):
            out["summary"] += f"; prefers {facts['work_arrangement']}"
        return out

    @staticmethod
    def _experience(job: dict, facts: dict) -> dict:
        years, required = facts.get("years"), job.get("min_years")
        out: dict[str, Any] = {"years": years, "role": facts.get("role"), "company": facts.get("company"),
                               "required_years": required, "status": "unknown",
                               "summary": "Experience not provided"}
        if years is None:
            return out
        text = f"{years:g} years"
        if facts.get("role"):
            text += f" as {facts['role']}"
        if facts.get("company"):
            text += f" at {facts['company']}"
        if required is not None:
            text += f" (requirement {required}+)"
        out["summary"] = text
        out["status"] = "meets_requirement" if required is None or years >= required else "below_requirement"
        return out

    # ---- narrative pieces -------------------------------------------------
    @staticmethod
    def _key_answers(questions: dict, by_question: dict, score: dict) -> list[dict]:
        per_question = {q["question_id"]: q for q in score.get("per_question_scores", [])}
        rows = []
        for qid, a in by_question.items():
            s = per_question.get(qid, {})
            rows.append({
                "question_id": qid,
                "category": a.get("category", s.get("category", "general")),
                "question": questions.get(qid, qid),
                "answer": a.get("cleaned_text") or "(no answer captured)",
                "status": STATUS_BY_INTENT.get(a["intent"], a["intent"]),
                "score": s.get("raw_score"),
                "needs_review": bool(s.get("requires_review")),
            })
        return sorted(rows, key=lambda r: r["question_id"])

    @staticmethod
    def _strengths(job, score, salary, availability, experience, skills, behavior) -> list[str]:
        out = []
        for category, value in sorted(score.get("category_scores", {}).items(), key=lambda kv: -kv[1]):
            if value >= 90:
                out.append(f"Excellent {category} answers (category score {value:.0f}/100)")
        required = [s for s in skills if s["type"] == "required"]
        if required and all(s["status"] == "confirmed" for s in required):
            out.append("All required skills confirmed: " + ", ".join(s["skill"] for s in required))
        preferred = [s["skill"] for s in skills if s["type"] == "preferred" and s["status"] == "confirmed"]
        if preferred:
            out.append("Preferred skill(s) confirmed: " + ", ".join(preferred))
        if experience["status"] == "meets_requirement":
            out.append(f"{experience['years']:g} years of experience vs {job.get('min_years', 0)}+ required")
        if salary["status"] == "within_budget":
            out.append("Salary expectation is within budget")
        if availability["status"] == "meets_requirement":
            out.append(f"Available within the {job.get('max_notice_days', '-')}-day notice limit")
        if behavior:
            if behavior.get("overall_confidence", 0) >= 75:
                out.append(f"Communicates with high confidence ({behavior['overall_confidence']}/100)")
            if behavior.get("sentiment_label") == "positive":
                out.append("Positive, constructive tone")
        return out

    @staticmethod
    def _risks(job, score, salary, availability, experience, skills, key_answers, behavior) -> list[dict]:
        risks: list[dict] = []

        def add(severity: str, text: str, follow_up: str | None = None) -> None:
            risks.append({"severity": severity, "text": text, "follow_up": follow_up})

        for adj in score.get("consistency_adjustments", []):
            severity = "high" if adj.get("penalty_applied", 0) >= 0.5 else "medium"
            add(severity, "Inconsistent answers: " + adj["issue"],
                "Ask the candidate to walk through their timeline: total experience vs. years on each skill.")
        for s in skills:
            if s["type"] != "required":
                continue
            if s["status"] == "not_mentioned":
                add("high", f"Required skill not mentioned: {s['skill']}",
                    f"Do you have hands-on experience with {s['skill']}? Describe a project.")
            elif s["status"] == "claimed":
                add("medium", f"Required skill only loosely claimed: {s['skill']}",
                    f"Can you give a concrete example of using {s['skill']}?")
        required_years = job.get("min_years")
        if experience["status"] == "below_requirement" and required_years:
            gap = required_years - experience["years"]
            add("high" if experience["years"] < 0.6 * required_years else "medium",
                f"Experience below requirement: {experience['years']:g} vs {required_years}+ years ({gap:g} yr gap)",
                "Which responsibilities have you owned that compensate for the shorter experience?")
        if salary["status"] == "above_budget":
            add("high" if salary["variance_pct"] > 20 else "medium",
                f"Salary expectation above budget by {salary['variance_pct']}%",
                "Is the compensation range flexible, and what else matters (role, growth, benefits)?")
        if availability["status"] == "exceeds_limit":
            notice, limit = availability["notice_period_days"], job.get("max_notice_days")
            add("high" if notice >= 2 * limit else "medium",
                f"Notice period {notice} days exceeds limit of {limit} days",
                "Is an early release or buy-out of the notice period possible?")
        if job.get("relocation_required") and availability["willing_to_relocate"] is False:
            add("high", "Not willing to relocate but the role requires relocation",
                "Would you consider relocating with support, or a hybrid arrangement?")
        if job.get("work_mode") in ("onsite", "hybrid") and availability.get("work_arrangement") == "remote":
            add("medium", f"Prefers remote; role is {job['work_mode']}",
                f"Are you comfortable with a {job['work_mode']} schedule?")
        for a in key_answers:
            if a["status"] in ("refused", "no_response", "off_topic", "unanswered"):
                add("medium", f"{a['question_id']} ({a['category']}): {a['status'].replace('_', ' ')}",
                    f"Please re-ask: {a['question']}")
            elif a["status"] == "vague":
                add("medium", f"{a['question_id']} ({a['category']}): vague answer - \"{a['answer']}\"",
                    f"Please clarify: {a['question']}")
        already = " ".join(r["text"] for r in risks)
        flagged = [a["question_id"] for a in key_answers if a["needs_review"] and a["question_id"] not in already]
        if flagged:
            add("low", "Scoring engine flagged for manual review: " + ", ".join(flagged) + " (low answer score)",
                "Confirm these answers directly with the candidate.")
        if behavior:
            if behavior.get("overall_confidence", 100) < 55:
                add("medium", f"Low communication confidence ({behavior['overall_confidence']}/100)")
            if behavior.get("contradiction_count"):
                add("medium", f"{behavior['contradiction_count']} contradictory statement(s) in spoken answers")
            if behavior.get("sentiment_label") == "negative":
                add("low", "Predominantly negative tone in answers")
        seen: set[str] = set()
        unique = []
        for r in sorted(risks, key=lambda r: SEVERITY_ORDER[r["severity"]]):
            if r["text"] not in seen:
                seen.add(r["text"])
                unique.append(r)
        return unique

    @staticmethod
    def _missing(facts: dict, key_answers: list[dict]) -> list[dict]:
        rows = []
        for key, (label, category) in REQUIRED_FACTS.items():
            if facts.get(key) in (None, [], ""):
                reason = next((a["status"].replace("_", " ") for a in key_answers
                               if a["category"] == category and a["status"] != "answered"),
                              "not captured in the interview")
                rows.append({"field": label, "reason": reason})
        return rows

    # ---- main entry -------------------------------------------------------
    def build(self, session: dict) -> dict:
        validate_session(session)
        candidate, job = session["candidate"], session["job"]
        score, answers = session["score"], session["answers"]
        behavior = session.get("behavior")
        as_of = date.fromisoformat(session["report_date"]) if session.get("report_date") else date.today()

        by_question = self._answers_by_question(answers)
        facts = self._facts(answers)
        key_answers = self._key_answers(session.get("questions", {}), by_question, score)
        skills = self._skills(job, answers)
        salary = self._salary(job, facts, answers)
        availability = self._availability(job, facts, as_of)
        experience = self._experience(job, facts)

        required = [s for s in skills if s["type"] == "required"]
        confirmed = sum(s["status"] == "confirmed" for s in required)
        skill_block = {"items": skills, "required_confirmed": confirmed, "required_total": len(required),
                       "match_pct": round(100 * confirmed / len(required)) if required else None}

        missing = self._missing(facts, key_answers)
        strengths = self._strengths(job, score, salary, availability, experience, skills, behavior)
        risks = self._risks(job, score, salary, availability, experience, skills, key_answers, behavior)

        # decision: engine recommendation, downgraded when a blocking risk exists
        recommendation = score.get("recommendation", "manual_review")
        if recommendation not in RECOMMENDATION_LABELS:
            recommendation = "manual_review"
        high = [r for r in risks if r["severity"] == "high"]
        note = ""
        if recommendation == "advance" and high:
            recommendation = "manual_review"
            note = f" Downgraded from advance: {len(high)} high-severity risk(s)."
        overall = score.get("overall_score", 0)
        rationale = (f"Overall score {overall:.1f}/100. {len(strengths)} strength(s), "
                     f"{len(risks)} risk(s) ({len(high)} high), {len(missing)} missing item(s).{note}")

        follow_up = [r["follow_up"] for r in risks if r.get("follow_up")]
        for m in missing:
            if not any(m["field"].lower() in q.lower() for q in follow_up):
                follow_up.append(f"Please provide: {m['field'].lower()}")

        job_info = {"id": job["id"], "title": job["title"],
                    "location": job.get("location"), "work_mode": job.get("work_mode")}
        report = {
            "meta": {"report_id": f"SR-{candidate['id']}-{job['id']}-{as_of:%Y%m%d}",
                     "generated_on": as_of.isoformat(), "schema_version": SCHEMA_VERSION,
                     "session_id": score.get("session_id")},
            "candidate": candidate,
            "job": job_info,
            "decision": {"overall_score": overall, "recommendation": recommendation,
                         "label": RECOMMENDATION_LABELS[recommendation][0], "rationale": rationale},
            "scorecard": score.get("category_scores", {}),
            "highlights": {"salary": salary, "availability": availability,
                           "experience": experience, "skills": skill_block},
            "key_answers": key_answers,
            "strengths": strengths,
            "risks": risks,
            "missing_data": missing,
            "follow_up_questions": follow_up[:8],
            "behavior": behavior,
        }
        validate_report(report)
        return report


# --------------------------------------------------------------------------
# 2) Recruiter-ready report format (renderers)
# --------------------------------------------------------------------------
def render_text(r: dict) -> str:
    c, d, h = r["candidate"], r["decision"], r["highlights"]
    width = 72
    lines = ["=" * width, f"AI SCREENING REPORT  |  {r['meta']['report_id']}", "=" * width,
             f"Candidate : {c['name']} ({c['id']})",
             f"Role      : {r['job']['title']} ({r['job']['id']})",
             f"Decision  : {d['label'].upper()}   Score {d['overall_score']:.1f}/100",
             f"            {d['rationale']}",
             "", "KEY HIGHLIGHTS", "-" * width,
             f"Salary       : {h['salary']['summary']}",
             f"Availability : {h['availability']['summary']}",
             f"Experience   : {h['experience']['summary']}",
             f"Skills       : {h['skills']['required_confirmed']}/{h['skills']['required_total']} required confirmed"]
    lines += [f"   - {s['skill']:<12} {STATUS_LABEL[s['status']]}  ({s['type']})" for s in h["skills"]["items"]]
    lines += ["", "CATEGORY SCORES", "-" * width]
    lines += [f"   {k:<14}{v:5.1f}  {'#' * int(v / 5)}" for k, v in r["scorecard"].items()]
    lines += ["", "KEY ANSWERS", "-" * width]
    for a in r["key_answers"]:
        score = f"{a['score']:.0f}" if a["score"] is not None else "-"
        review = ", REVIEW" if a["needs_review"] else ""
        lines.append(f"[{a['question_id']}] {a['question']}  (score {score}{review})")
        lines.append(f"      \"{a['answer']}\"  [{a['status']}]")
    lines += ["", "STRENGTHS", "-" * width] + [f"  + {s}" for s in r["strengths"]]
    risk_lines = [f"  ! [{x['severity'].upper()}] {x['text']}" for x in r["risks"]] or ["  (none)"]
    lines += ["", "RISKS", "-" * width] + risk_lines
    missing_lines = [f"  ? {m['field']} - {m['reason']}" for m in r["missing_data"]] or ["  (none)"]
    lines += ["", "MISSING DATA", "-" * width] + missing_lines
    lines += ["", "SUGGESTED FOLLOW-UP QUESTIONS", "-" * width]
    lines += [f"  {i}. {q}" for i, q in enumerate(r["follow_up_questions"], 1)] or ["  (none)"]
    lines += ["", "Automated screening aid - decisions must be made by a human recruiter.", ""]
    return "\n".join(lines)


def render_markdown(r: dict) -> str:
    c, d, h = r["candidate"], r["decision"], r["highlights"]
    md = [f"# AI Screening Report - {c['name']}", "",
          f"**Role:** {r['job']['title']} (`{r['job']['id']}`) | **Candidate ID:** `{c['id']}` | "
          f"**Date:** {r['meta']['generated_on']}", "",
          f"## Decision: {d['label']} - {d['overall_score']:.1f}/100", "", d["rationale"], "",
          "## Key highlights", "", "| Area | Finding |", "|---|---|",
          f"| Salary expectation | {h['salary']['summary']} |",
          f"| Availability | {h['availability']['summary']} |",
          f"| Experience | {h['experience']['summary']} |",
          f"| Skills | {h['skills']['required_confirmed']}/{h['skills']['required_total']} required confirmed |", "",
          "### Skill confirmations", "", "| Skill | Type | Status |", "|---|---|---|"]
    md += [f"| {s['skill']} | {s['type']} | {STATUS_LABEL[s['status']].title()} |" for s in h["skills"]["items"]]
    md += ["", "## Category scores", "", "| Category | Score |", "|---|---|"]
    md += [f"| {k} | {v:.1f} |" for k, v in r["scorecard"].items()]
    md += ["", "## Key answers", "", "| Q | Question | Answer | Status | Score |", "|---|---|---|---|---|"]
    for a in r["key_answers"]:
        review = " (review)" if a["needs_review"] else ""
        score = "-" if a["score"] is None else round(a["score"])
        md.append(f"| {a['question_id']} | {a['question']} | {a['answer']} | {a['status']}{review} | {score} |")
    md += ["", "## Strengths", ""] + [f"- {s}" for s in r["strengths"]]
    md += ["", "## Risks", ""] + ([f"- **{x['severity'].upper()}** - {x['text']}" for x in r["risks"]] or ["- None"])
    md += ["", "## Missing data", ""] + ([f"- {m['field']} - {m['reason']}" for m in r["missing_data"]] or ["- None"])
    md += ["", "## Suggested follow-up questions", ""]
    md += [f"{i}. {q}" for i, q in enumerate(r["follow_up_questions"], 1)] or ["- None"]
    md += ["", "_Automated screening aid - decisions must be made by a human recruiter._", ""]
    return "\n".join(md)


_CSS = """
:root{--bg:#f4f6fb;--card:#fff;--ink:#0f172a;--mute:#64748b;--line:#e2e8f0;--brand:#1f3a68;--acc:#1f6feb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 Segoe UI,Calibri,Arial,sans-serif}
.page{max-width:900px;margin:24px auto;padding:0 16px}
header{background:var(--brand);color:#fff;border-radius:12px 12px 0 0;padding:20px 24px;display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap}
header h1{margin:0;font-size:22px}header small{opacity:.8}
.decision{background:var(--card);border:1px solid var(--line);border-top:0;border-radius:0 0 12px 12px;padding:18px 24px;display:flex;gap:20px;align-items:center;flex-wrap:wrap}
.score{font-size:40px;font-weight:700;line-height:1}.score small{font-size:16px;color:var(--mute)}
.badge{display:inline-block;color:#fff;padding:4px 12px;border-radius:999px;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:12px}
.grid .card{margin:0}.card h2{margin:0 0 8px;font-size:15px;color:var(--brand);text-transform:uppercase;letter-spacing:.04em}
.card h3{margin:0 0 4px;font-size:12px;color:var(--mute);text-transform:uppercase}.big{font-size:15px;font-weight:600}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--mute);text-transform:uppercase}
.bar{background:var(--line);border-radius:6px;height:10px;overflow:hidden;min-width:120px}.bar i{display:block;height:100%;background:var(--acc)}
.pill{padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;color:#fff}
.confirmed,.low{background:#15803d}.claimed,.medium{background:#b45309}.not_mentioned,.high{background:#b91c1c}
.ok{color:#15803d}.warn{color:#b45309}.bad{color:#b91c1c}
ul{margin:4px 0 0;padding-left:20px}footer{color:var(--mute);font-size:12px;text-align:center;margin:16px 0}
@media print{body{background:#fff}.page{margin:0;max-width:none}.card{break-inside:avoid}}
"""

_GOOD = {"within_budget", "meets_requirement", "confirmed"}
_BAD = {"above_budget", "exceeds_limit", "below_requirement"}


def _tone(status: str) -> str:
    """CSS class for a highlight status: ok (green), bad (red) or warn (amber)."""
    return "ok" if status in _GOOD else "bad" if status in _BAD else "warn"


def _html_list(items: list[str], tag: str = "ul") -> str:
    body = "".join(f"<li>{_html.escape(i)}</li>" for i in items) or "<li>None</li>"
    return f"<{tag}>{body}</{tag}>"


def render_html(r: dict) -> str:
    esc = _html.escape
    c, d, h = r["candidate"], r["decision"], r["highlights"]
    colour = RECOMMENDATION_LABELS[d["recommendation"]][1]

    skill_rows = "".join(
        f"<tr><td>{esc(s['skill'])}</td><td>{s['type']}</td>"
        f"<td><span class='pill {s['status']}'>{STATUS_LABEL[s['status']]}</span></td></tr>"
        for s in h["skills"]["items"])
    category_rows = "".join(
        f"<tr><td>{esc(k)}</td><td style='width:60%'><div class='bar'><i style='width:{v:.0f}%'></i></div></td>"
        f"<td>{v:.0f}</td></tr>" for k, v in r["scorecard"].items())
    answer_rows = "".join(
        f"<tr><td>{a['question_id']}</td><td>{esc(a['question'])}</td><td>{esc(a['answer'])}</td>"
        f"<td>{a['status'].replace('_', ' ')}{' &#9873;' if a['needs_review'] else ''}</td>"
        f"<td>{'-' if a['score'] is None else round(a['score'])}</td></tr>" for a in r["key_answers"])
    risk_items = "".join(
        f"<li><span class='pill {x['severity']}'>{x['severity'].upper()}</span> {esc(x['text'])}</li>"
        for x in r["risks"]) or "<li>None</li>"
    missing = _html_list([f"{m['field']} - {m['reason']}" for m in r["missing_data"]])
    b = r.get("behavior")
    behavior_card = (
        f"<div class='card'><h2>Communication signals</h2>Confidence <b>{b['overall_confidence']}</b>/100 "
        f"({esc(str(b.get('confidence_level', '')))}) &middot; Sentiment <b>{esc(str(b.get('sentiment_label', '-')))}</b> "
        f"&middot; Strength <b>{b.get('communication_strength', '-')}</b>/100</div>") if b else ""

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Screening Report - {esc(c['name'])}</title><style>{_CSS}</style></head><body><div class="page">
<header><div><h1>{esc(c['name'])}</h1><small>{esc(r['job']['title'])} &middot; {esc(c['id'])} &middot; {esc(r['job']['id'])}</small></div>
<div style="text-align:right"><small>AI Screening Report<br>{esc(r['meta']['report_id'])}<br>{r['meta']['generated_on']}</small></div></header>
<div class="decision"><div class="score">{d['overall_score']:.1f}<small>/100</small></div>
<div><span class="badge" style="background:{colour}">{esc(d['label'])}</span><div style="margin-top:6px;color:#475569">{esc(d['rationale'])}</div></div></div>
<div class="grid">
<div class="card"><h3>Salary expectation</h3><div class="big {_tone(h['salary']['status'])}">{esc(h['salary']['summary'])}</div></div>
<div class="card"><h3>Availability</h3><div class="big {_tone(h['availability']['status'])}">{esc(h['availability']['summary'])}</div></div>
<div class="card"><h3>Experience</h3><div class="big {_tone(h['experience']['status'])}">{esc(h['experience']['summary'])}</div></div>
<div class="card"><h3>Required skills confirmed</h3><div class="big">{h['skills']['required_confirmed']} of {h['skills']['required_total']}</div></div></div>
<div class="card"><h2>Skill confirmations</h2><table><tr><th>Skill</th><th>Type</th><th>Status</th></tr>{skill_rows}</table></div>
<div class="card"><h2>Category scores</h2><table>{category_rows}</table></div>
<div class="card"><h2>Key answers</h2><table><tr><th>Q</th><th>Question</th><th>Answer</th><th>Status</th><th>Score</th></tr>{answer_rows}</table></div>
<div class="grid"><div class="card"><h2>Strengths</h2>{_html_list(r['strengths'])}</div>
<div class="card"><h2>Risks</h2><ul>{risk_items}</ul></div></div>
<div class="grid"><div class="card"><h2>Missing data</h2>{missing}</div>
<div class="card"><h2>Suggested follow-up questions</h2>{_html_list(r['follow_up_questions'], 'ol')}</div></div>{behavior_card}
<footer>Automated screening aid - final decisions must be made by a human recruiter. Schema v{r['meta']['schema_version']}</footer>
</div></body></html>
"""


def add_report_to_docx(doc, r: dict) -> None:
    """Append one report to a python-docx Document (used by export and by the Day 28 write-up)."""
    from docx.shared import Pt, RGBColor
    d, h, c = r["decision"], r["highlights"], r["candidate"]

    def table(rows: list[list]) -> None:
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                cell.text = ""
                run = cell.paragraphs[0].add_run(str(value))
                run.font.size = Pt(9.5)
                run.bold = i == 0
        doc.add_paragraph()

    doc.add_heading(f"AI Screening Report - {c['name']}", 2)
    meta = doc.add_paragraph().add_run(
        f"{r['job']['title']} | {c['id']} | {r['meta']['report_id']} | {r['meta']['generated_on']}")
    meta.italic = True
    run = doc.add_paragraph().add_run(f"Decision: {d['label']}  -  {d['overall_score']:.1f}/100")
    run.bold = True
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor.from_string(RECOMMENDATION_LABELS[d["recommendation"]][1].lstrip("#").upper())
    doc.add_paragraph(d["rationale"])
    doc.add_paragraph().add_run("Key highlights").bold = True
    table([["Area", "Finding"],
           ["Salary expectation", h["salary"]["summary"]],
           ["Availability", h["availability"]["summary"]],
           ["Experience", h["experience"]["summary"]],
           ["Required skills", f"{h['skills']['required_confirmed']} of {h['skills']['required_total']} confirmed"]])
    table([["Skill", "Type", "Status"]] +
          [[s["skill"], s["type"], STATUS_LABEL[s["status"]].title()] for s in h["skills"]["items"]])
    doc.add_paragraph().add_run("Category scores").bold = True
    table([["Category", "Score"]] + [[k, f"{v:.1f}"] for k, v in r["scorecard"].items()])
    doc.add_paragraph().add_run("Key answers").bold = True
    table([["Q", "Question", "Answer", "Status", "Score"]] +
          [[a["question_id"], a["question"], a["answer"], a["status"] + (" (review)" if a["needs_review"] else ""),
            "-" if a["score"] is None else round(a["score"])] for a in r["key_answers"]])
    sections = (("Strengths", r["strengths"]),
                ("Risks", [f"[{x['severity'].upper()}] {x['text']}" for x in r["risks"]]),
                ("Missing data", [f"{m['field']} - {m['reason']}" for m in r["missing_data"]]),
                ("Suggested follow-up questions", r["follow_up_questions"]))
    for title, items in sections:
        doc.add_paragraph().add_run(title).bold = True
        for item in items or ["None"]:
            doc.add_paragraph(item, style="List Bullet")


def render_docx(r: dict, path: Path) -> bool:
    """Write a DOCX report. Returns False when python-docx is not installed."""
    try:
        from docx import Document
    except ImportError:
        return False
    doc = Document()
    add_report_to_docx(doc, r)
    doc.add_paragraph("Automated screening aid - final decisions must be made by a human recruiter.").italic = True
    doc.save(str(path))
    return True


EXPORTERS = {"json": lambda r: json.dumps(r, indent=2, ensure_ascii=False) + "\n",
             "md": render_markdown, "html": render_html, "txt": render_text}


def export(report: dict, outdir: Path, formats: tuple[str, ...] = ALL_FORMATS) -> list[Path]:
    """Write the report in each requested format and return the paths written."""
    unknown = [f for f in formats if f not in ALL_FORMATS]
    if unknown:
        raise ValueError(f"unknown format(s): {', '.join(unknown)} (choose from {', '.join(ALL_FORMATS)})")
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"screening_report_{report['candidate']['id']}"
    written: list[Path] = []
    for fmt in formats:
        path = outdir / f"{stem}.{fmt}"
        if fmt == "docx":
            if render_docx(report, path):
                written.append(path)
            else:
                print("python-docx not installed - skipping docx export", file=sys.stderr)
        else:
            path.write_text(EXPORTERS[fmt](report), encoding="utf-8")
            written.append(path)
    return written


# --------------------------------------------------------------------------
# 3) Sample screening reports - input sessions
# --------------------------------------------------------------------------
def _a(qid, category, intent, text, entities=None, followup=False, completeness="complete"):
    return {"question_id": qid, "category": category, "intent": intent, "completeness": completeness,
            "cleaned_text": text, "entities": entities or {}, "requires_followup": followup}


def _s(qid, category, score, importance, review=False):
    return {"question_id": qid, "category": category, "raw_score": score,
            "scoring_importance": importance, "requires_review": review}


QUESTIONS = {"Q001": "Tell us about yourself.",
             "Q030": "Which skills and tools do you use?",
             "Q020": "How many years of experience do you have?",
             "Q021": "For how long have you used your key skills?",
             "Q041": "What is your notice period, and can you relocate?",
             "Q051": "What is your salary expectation?"}

JOB = {"id": "JOB-000137", "title": "Senior Data Analyst", "location": "Bengaluru", "work_mode": "hybrid",
       "required_skills": ["Python", "SQL", "AWS"], "preferred_skills": ["Tableau"], "min_years": 3,
       "salary_budget": {"min": 1000000, "max": 1500000, "currency": "INR"},
       "max_notice_days": 60, "relocation_required": True}

SAMPLE_SESSIONS = [
    {   # 1 - Day 26 sample candidate: decent scores but an inconsistency -> recruiter review
        "report_date": "2026-09-20", "questions": QUESTIONS, "job": JOB,
        "candidate": {"id": "CAND-004821", "name": "Aarav Mehta", "email": "aarav.mehta@example.com"},
        "score": {"session_id": "SESS-JOB-000137-CAND-004821-9f2c1a", "overall_score": 80.8,
                  "recommendation": "manual_review",
                  "category_scores": {"general": 100.0, "skills": 95.5, "experience": 83.5,
                                      "availability": 97.0, "salary": 43.0},
                  "per_question_scores": [_s("Q001", "general", 100, 2), _s("Q030", "skills", 95.5, 4),
                                          _s("Q020", "experience", 83.5, 5, True),
                                          _s("Q021", "experience", 83.5, 5, True),
                                          _s("Q041", "availability", 97, 3), _s("Q051", "salary", 43, 4, True)],
                  "consistency_adjustments": [{
                      "question_ids": ["Q021", "Q020"], "penalty_applied": 0.6,
                      "issue": "Q021 claims 5.0 year(s) of skill-specific experience, which exceeds the "
                               "2.0 year(s) of total experience reported in Q020"}]},
        "answers": [
            _a("Q001", "general", "direct_answer", "I'm a data analyst who enjoys turning messy data into decisions."),
            _a("Q030", "skills", "direct_answer", "I work with Python, SQL and AWS every day.",
               {"skills": ["python", "sql", "aws"]}),
            _a("Q020", "experience", "direct_answer", "I have two years of experience as a Data Analyst at Infosys.",
               {"years": 2.0, "role": "Data Analyst", "company": "Infosys"}),
            _a("Q021", "experience", "direct_answer", "I have used Python and SQL for five years.", {"years": 5.0}),
            _a("Q041", "availability", "direct_answer", "Yes I'm willing to relocate, my notice period is thirty days.",
               {"willing_to_relocate": True, "notice_period_days": 30}),
            _a("Q051", "salary", "direct_answer", "I'm expecting around twelve lakhs per year, it's negotiable.",
               {"amount": 1200000.0, "currency": "INR", "period": "annual", "negotiable": True})],
        "behavior": {"overall_confidence": 71.2, "confidence_level": "Moderate", "sentiment_label": "positive",
                     "communication_strength": 68.0, "contradiction_count": 0}},
    {   # 2 - strong candidate -> advance
        "report_date": "2026-09-20", "questions": QUESTIONS, "job": JOB,
        "candidate": {"id": "CAND-005102", "name": "Priya Nair", "email": "priya.nair@example.com"},
        "score": {"session_id": "SESS-JOB-000137-CAND-005102-c41b7e", "overall_score": 91.4,
                  "recommendation": "advance",
                  "category_scores": {"general": 100.0, "skills": 98.0, "experience": 92.0,
                                      "availability": 95.0, "salary": 82.0},
                  "per_question_scores": [_s("Q001", "general", 100, 2), _s("Q030", "skills", 98, 4),
                                          _s("Q020", "experience", 92, 5), _s("Q021", "experience", 92, 5),
                                          _s("Q041", "availability", 95, 3), _s("Q051", "salary", 82, 4)],
                  "consistency_adjustments": []},
        "answers": [
            _a("Q001", "general", "direct_answer",
               "I lead analytics for a fintech team and love building dashboards that drive revenue."),
            _a("Q030", "skills", "direct_answer", "Python, SQL, AWS and Tableau are my daily tools.",
               {"skills": ["python", "sql", "aws", "tableau"]}),
            _a("Q020", "experience", "direct_answer",
               "I have six years of experience, currently a Senior Analyst at Razorpay.",
               {"years": 6.0, "role": "Senior Analyst", "company": "Razorpay"}),
            _a("Q021", "experience", "direct_answer", "I have used Python and SQL for five years.", {"years": 5.0}),
            _a("Q041", "availability", "direct_answer", "I can relocate and my notice period is thirty days.",
               {"willing_to_relocate": True, "notice_period_days": 30}),
            _a("Q051", "salary", "direct_answer", "I'm looking for fourteen lakhs per year.",
               {"amount": 1400000.0, "currency": "INR", "period": "annual", "negotiable": False})],
        "behavior": {"overall_confidence": 88.5, "confidence_level": "High", "sentiment_label": "positive",
                     "communication_strength": 90.2, "contradiction_count": 0}},
    {   # 3 - weak / incomplete -> reject
        "report_date": "2026-09-20", "questions": QUESTIONS, "job": JOB,
        "candidate": {"id": "CAND-005377", "name": "Rohan Verma", "email": "rohan.verma@example.com"},
        "score": {"session_id": "SESS-JOB-000137-CAND-005377-77d0aa", "overall_score": 52.3,
                  "recommendation": "reject",
                  "category_scores": {"general": 70.0, "skills": 45.0, "experience": 40.0,
                                      "availability": 55.0, "salary": 60.0},
                  "per_question_scores": [_s("Q001", "general", 70, 2), _s("Q030", "skills", 45, 4),
                                          _s("Q020", "experience", 40, 5), _s("Q021", "experience", 0, 5),
                                          _s("Q041", "availability", 55, 3), _s("Q051", "salary", 60, 4)],
                  "consistency_adjustments": []},
        "answers": [
            _a("Q001", "general", "direct_answer",
               "I recently finished my degree and I am looking for a good opportunity."),
            _a("Q030", "skills", "direct_answer", "I know Python and Excel.", {"skills": ["python", "excel"]}),
            _a("Q020", "experience", "vague", "Maybe around one year, not totally sure.", followup=True),
            _a("Q021", "experience", "missing", "", completeness="silence_timeout"),
            _a("Q041", "availability", "direct_answer",
               "My notice period is ninety days and I would prefer a remote role.",
               {"willing_to_relocate": False, "notice_period_days": 90, "work_arrangement": "remote"}),
            _a("Q051", "salary", "direct_answer", "I expect twenty four lakhs per year.",
               {"amount": 2400000.0, "currency": "INR", "period": "annual", "negotiable": False})],
        "behavior": {"overall_confidence": 47.9, "confidence_level": "Low", "sentiment_label": "neutral",
                     "communication_strength": 52.4, "contradiction_count": 1}},
]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI screening report builder")
    ap.add_argument("--input", help="JSON file: one session dict or a list of sessions (default: 3 samples)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "screening_ai_data" / "day_28" / "screening_reports"),
                    help="output directory")
    ap.add_argument("--formats", default=",".join(ALL_FORMATS),
                    help=f"comma-separated formats from: {','.join(ALL_FORMATS)}")
    args = ap.parse_args(argv)

    sessions = SAMPLE_SESSIONS
    if args.input:
        try:
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: cannot read {args.input}: {exc}", file=sys.stderr)
            return 1
        sessions = data if isinstance(data, list) else [data]

    formats = tuple(f.strip() for f in args.formats.split(",") if f.strip())
    builder = ScreeningReportBuilder()
    out = Path(args.out)
    reports = []
    try:
        for session in sessions:
            report = builder.build(session)
            files = export(report, out, formats)
            reports.append(report)
            print(f"{report['candidate']['name']:<14} {report['decision']['label']:<26} "
                  f"{report['decision']['overall_score']:>5.1f}  -> {', '.join(p.name for p in files)}")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if reports:
        print("\n" + render_text(reports[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
