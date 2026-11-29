"""
Day 66 - Presentation Preparation
=================================
Zecpath AI Recruitment Platform. Days 1-65 built, reviewed and polished release zecpath-ai 1.2.0-rc1. Day 66
prepares a professional demonstration of it: the slides, the diagrams and the demo script. A demo deck goes stale
the moment one number on it no longer matches the system, and a live demo fails on stage when a command takes 20 s
or a scene was never rehearsed. So this file treats the presentation as code: every number on a slide is read from
a built artefact, every diagram is built from the code and checked against it, and every demo scene is run on the
live release before anyone presents it.

Nothing upstream is edited. Day 65 (production_ai_system.py -> Days 8-64) is loaded by path for the live demo, and
Day 62 (zecpath_handbook_builder.py, stdlib) is loaded by path to re-scan Days 1-65 for the module and pipeline
diagrams. Day 54-65 JSON artefacts are read with json only.

One file covers the three Day 66 deliverables:

  1) AI demo presentation deck -> FactBook (each fact = value + source file + JSON path + the file's sha256), DECK
       S01..S15 (problem statement, AI solution, hiring pipeline, AI modules, system architecture, demo flow, live
       demo, results, recruiter experience, trust, scale, business impact, limits, the ask) with one message per
       slide, speaker notes and a time budget; ImpactModel (measured review workload + stated assumptions A-01..A-15,
       base case, tornado, Monte Carlo P10-P90, break-even); DeckLinter (placeholders resolve, no number without a
       fact, word and time budgets, required topics, visuals exist); Marp Markdown export
  2) Flowcharts & diagrams     -> Diagram specs built from the code: hiring pipeline (stages with the symbols that
       implement them, decision rules, guards, human decision points), AI modules map (layers, modules, lines,
       cross-layer load-by-path edges from a fresh Day 62 scan), system architecture (Day 62 runtime view of the
       Day 59/60/61 artefacts) and demo flow (slides + scenes); checks DG-1..DG-6; Mermaid export
  3) Demo script               -> SCENES D0..D6 (what to say, what to do, what the screen must show, budget, how to
       recover), Presenter (loads the release once, every scene answers in about a second, falls back to the stored
       Day 65 output if a live call fails), Rehearsal on the live release, failure drill FD-1..FD-4, cold-start
       timing of the plain CLI, Q&A bank Q-01..Q-10 bound to facts, setup checklist

Usage
-----
  python demo_presentation_kit.py                    # full build -> zecpath_demo_presentation.json (~1-2 min)
  python demo_presentation_kit.py --deck             # slide outline with the facts filled in (from the build)
  python demo_presentation_kit.py --slide S13        # one slide: text, notes, facts and where each comes from
  python demo_presentation_kit.py --facts            # the fact book
  python demo_presentation_kit.py --script           # run of show, scene by scene, and the Q&A bank
  python demo_presentation_kit.py --present          # presenter mode: release loaded once, Enter runs a scene
  python demo_presentation_kit.py --present --auto   # the same without waiting (dry run)
  python demo_presentation_kit.py --impact --set A-01=3000 --set A-13=35   # business impact model
  python demo_presentation_kit.py --diagrams pipeline     # Mermaid text of one diagram (or all)
  python demo_presentation_kit.py --export DIR       # deck.md (Marp), demo_script.md, diagrams/*.mmd, fallback/*.txt
  python demo_presentation_kit.py --verify           # are the facts in the build still true? (run before presenting)
  python demo_presentation_kit.py --doctor
  python demo_presentation_kit.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import collections
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import textwrap
import time

VERSION = "1.0.0"
SPEC_ID = "zecpath/demo-presentation/1.0"
OUT_FILE = "zecpath_demo_presentation.json"
AS_OF = "2026-10-26"
RELEASE_EXPECTED = "zecpath-ai 1.2.0-rc1"
DAY65 = ("ai_platform", "production_ai_system.py")
DAY62 = ("ai_platform", "zecpath_handbook_builder.py")
SOURCES = {      # built artefacts the deck reads (relative to the project root)
    "d65": ("data", "ai_platform_data", "day_65", "feature_enhancement_report.json"),
    "d64": ("data", "ai_platform_data", "day_64", "internal_review_action_plan.json"),
    "d63": ("data", "ai_platform_data", "day_63", "zecpath_demo_dataset.json"),
    "d62": ("data", "ai_platform_data", "day_62", "zecpath_technical_handbook.json"),
    "d61": ("data", "ai_platform_data", "day_61", "ai_observability_spec.json"),
    "d60": ("data", "ai_platform_data", "day_60", "performance_benchmark_report.json"),
    "d59": ("data", "ai_platform_data", "day_59", "ai_api_integration_spec.json"),
    "d54": ("data", "scoring_data", "day_54", "optimization_refinement_report.json"),
}
PRESENTER = {"name": "Emmanuvel Jose", "role": "Data Science Engineer (Intern)", "org": "Zecser Business LLP",
             "product": "ZecPath AI"}
WPM = 140                    # speaking pace used for every time estimate
TALK_BUDGET_S = 18 * 60      # 25-minute slot: 18 min talk + demo, 7 min questions
QA_BUDGET_S = 7 * 60
POINT_S = 15                 # seconds per scene for pointing at the screen
PILOT = {"weeks": 4}         # proposal on the last slide (a proposal, not a measurement)
ALLOWED_NUMBERS = {"0", "100"}   # 'per 100 applications' and 'the 0-100 scale' are units, not claims


class SetupError(RuntimeError):
    pass


class UnknownItem(LookupError):
    """A presenter asked for a candidate / requisition the demo does not have: say so, do not crash."""


def sha16(data):
    if not isinstance(data, (bytes, bytearray)):
        data = str(data).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


def words(text):
    return len(re.findall(r"[A-Za-z0-9₹][\w'./%‑-]*", text or ""))


def norm_ws(text):
    return " ".join(str(text).split())


def wrap(text, width=100, indent=""):
    return "\n".join(textwrap.wrap(text, width, initial_indent=indent, subsequent_indent=indent)) or indent


# ---------------------------------------------------------------------------------------------------------------------
# 0) Loading (by path, never edited)
# ---------------------------------------------------------------------------------------------------------------------
def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY65)):
            return c
    raise SetupError("Day 65 production_ai_system.py not found (expected under 'ai_platform/')")


_MOD = {}


def load_by_path(key, parts):
    if key not in _MOD:
        path = os.path.join(find_root(), *parts)
        if not os.path.isfile(path):
            raise SetupError(f"{'/'.join(parts)} not found")
        spec = importlib.util.spec_from_file_location(f"zecpath66_{key}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _MOD[key] = mod
    return _MOD[key]


def day65():
    return load_by_path("day65", DAY65)


def day62():
    return load_by_path("day62", DAY62)


def scan_repo(root, last_day=65):
    """A fresh Day 62 scan of Days 1-65 (Day 62 normally skips its own file and stops at Day 61)."""
    d62 = day62()
    orig_folders, orig_file = d62.day_folders, d62.__file__
    d62.day_folders = lambda r: [f for f in orig_folders(r) if f[2] <= last_day]
    d62.__file__ = os.path.join(root, "__day66_scan__.py")      # nothing is 'own' file: Day 62 itself is counted
    try:
        return d62.Repo(root)
    finally:
        d62.day_folders, d62.__file__ = orig_folders, orig_file


# ---------------------------------------------------------------------------------------------------------------------
# 1) Fact book: every number on a slide, in the script or in an answer comes from here
# ---------------------------------------------------------------------------------------------------------------------
def split_path(path):
    parts, buf, depth = [], "", 0
    for ch in path:
        depth += (ch == "[") - (ch == "]")
        if ch == "." and depth == 0:
            parts.append(buf)
            buf = ""
        else:
            buf += ch
    parts.append(buf)
    return parts


def resolve(doc, path):
    """Dotted path with list selectors: 'a.rows[metric=Final kappa (Day 63)].after', 'rows[0].name'."""
    node = doc
    for part in split_path(path):
        m = re.fullmatch(r"([^\[]*)((?:\[[^\]]*\])*)", part)
        name, sels = m.group(1), re.findall(r"\[([^\]]*)\]", m.group(2))
        if name:
            if not isinstance(node, dict) or name not in node:
                raise KeyError(f"{path}: no key {name!r}")
            node = node[name]
        for s in sels:
            if "=" in s:
                k, v = s.split("=", 1)
                hits = [x for x in node if isinstance(x, dict) and str(x.get(k)) == v]
                if len(hits) != 1:
                    raise KeyError(f"{path}: [{s}] matches {len(hits)} rows")
                node = hits[0]
            else:
                node = node[int(s)]
    return node


FORMATS = {
    "raw": lambda v: str(v),
    "int": lambda v: f"{int(round(v)):,}",
    "f1": lambda v: f"{float(v):,.1f}",
    "f2": lambda v: f"{float(v):.2f}",
    "pct0": lambda v: f"{100 * float(v):.0f}%",
    "ratio": lambda v: f"{v['agree']}/{v['n']}",
    "frac": lambda v: f"{v[0]}/{v[1]}",
    "len": lambda v: str(len(v)),
    "pass": lambda v: "passed" if v else "FAILED",
    "disagree_ids": lambda v: ", ".join(r["candidate"] for r in v if not r["agree_after"]),
    "disagree_n": lambda v: str(sum(not r["agree_after"] for r in v)),
}
_M = "enhancement_report.metrics[metric={}]"
FACTS = [   # id, what it is, source, JSON path (' | ' joins several), format
    ("F-RELEASE", "release presented", "d65", "release", "raw"),
    ("F-ENH", "Day 65 enhancements", "d65", "summary.enhancements", "int"),
    ("F-CANDS", "demo candidates with panel labels (Day 63)", "d63", "summary.test_candidates", "int"),
    ("F-JDS", "job descriptions in the demo dataset", "d63", "summary.job_descriptions", "int"),
    ("F-POP", "generated applicants for population checks", "d63", "summary.population", "int"),
    ("F-SCEN", "Day 63 scenarios passed", "d63", "summary.scenarios_passed | summary.scenarios", "frac"),
    ("F-ROUNDS", "AI rounds judged per candidate", "d65", "enhancement_report.accuracy_after.stages", "len"),
    ("F-STAGES", "candidate journey stages (Day 62 workflow)", "d62", "architecture.workflow", "len"),
    ("F-SERVICES", "AI services behind the gateway", "d59", "summary.ai_apis", "int"),
    ("F-V1", "v1 API endpoints", "d59", "summary.endpoints", "int"),
    ("F-V2", "v2 recruiter routes", "d65", "production_system.api_v2.routes", "len"),
    ("F-FINAL-B", "final decision = panel, release 1.1.0", "d65", "summary.final_before", "raw"),
    ("F-FINAL-A", "final decision = panel, release 1.2.0-rc1", "d65", "summary.final_after", "raw"),
    ("F-KAPPA-B", "Cohen's kappa vs panel, before", "d65", "summary.kappa_before", "f2"),
    ("F-KAPPA-A", "Cohen's kappa vs panel, after", "d65", "summary.kappa_after", "f2"),
    ("F-HOLDOUT", "Day 56 hold-out cohort = panel", "d65", "summary.day56_after", "raw"),
    ("F-HR-B", "HR round = panel, before", "d65", "summary.hr_before", "raw"),
    ("F-HR-A", "HR round = panel, after", "d65", "summary.hr_after", "raw"),
    ("F-SCR-B", "screening round = panel, before", "d65", _M.format("Screening agreement") + ".before", "raw"),
    ("F-SCR-A", "screening round = panel, after", "d65", _M.format("Screening agreement") + ".after", "raw"),
    ("F-TECH", "technical round = panel", "d65", _M.format("Technical agreement") + ".after", "raw"),
    ("F-GOLD", "Day 47 gold answers graded like the reviewer", "d65", "enhancement_report.gold47", "ratio"),
    ("F-GATES", "release gates passed", "d65", "summary.gates_passed", "raw"),
    ("F-SELFTESTS", "Day 65 self-tests", "d65", "summary.selftests", "raw"),
    ("F-RESIDUAL", "demo candidates whose final still differs from the panel", "d65", "enhancement_report.decisions",
     "disagree_ids"),
    ("F-RESIDUAL-N", "how many still differ", "d65", "enhancement_report.decisions", "disagree_n"),
    ("F-SLO5", "SLO-5 agreement objective (Day 64)", "d64", "summary.slo5_objective", "pct0"),
    ("F-CHECKS-B", "Day 64 reviewer checks passed", "d64", "summary.checks_passed", "raw"),
    ("F-JARGON-B", "recruiter texts with internal codes, before", "d65",
     _M.format("Recruiter texts with internal codes") + ".before", "raw"),
    ("F-JARGON-A", "recruiter texts with internal codes, after", "d65",
     _M.format("Recruiter texts with internal codes") + ".after", "raw"),
    ("F-FLESCH-B", "Flesch reading ease of the summary, before", "d65",
     _M.format("Flesch reading ease of the summary (median)") + ".before", "f1"),
    ("F-FLESCH-A", "Flesch reading ease of the summary, after", "d65",
     _M.format("Flesch reading ease of the summary (median)") + ".after", "f1"),
    ("F-HOLDNEXT-B", "holds without a next step, before", "d65", _M.format("Holds without a next step") + ".before",
     "raw"),
    ("F-HOLDNEXT-A", "holds without a next step, after", "d65", _M.format("Holds without a next step") + ".after",
     "raw"),
    ("F-ERRGUIDE", "error codes with a user message and next step", "d65", "summary.error_codes_guided", "raw"),
    ("F-MIN-B", "recruiter minutes per 100 applications (holds + overrides), before", "d65",
     _M.format("Recruiter minutes per 100 applications (holds + overrides)") + ".before", "int"),
    ("F-MIN-A", "recruiter minutes per 100 applications (holds + overrides), after", "d65",
     _M.format("Recruiter minutes per 100 applications (holds + overrides)") + ".after", "int"),
    ("F-CARD-MS", "recruiter card build time p50 / p95 (ms)", "d65",
     _M.format("Recruiter card build time per candidate (p50 / p95 ms)") + ".after", "raw"),
    ("F-RG6", "gate RG-6: no Rejected with an integrity finding", "d65", "enhancement_report.gates[id=RG-6].ok",
     "pass"),
    ("F-TAMPER", "audit-log tampering tests detected (Day 61)", "d61", "summary.tamper_detected", "raw"),
    ("F-PII", "PII leaks found in the logs (Day 61)", "d61", "summary.pii_leaks", "int"),
    ("F-SEC", "API security tests passed (Day 59)", "d59", "summary.security_tests", "raw"),
    ("F-FAILT", "API failure tests passed (Day 59)", "d59", "summary.failure_tests", "raw"),
    ("F-MALP-B", "malpractice candidates selected %, FRA-1.0 (simulated)", "d54",
     "headline.rows[metric=malpractice candidates selected %].fra10", "f1"),
    ("F-MALP-A", "malpractice candidates selected %, FRA-1.1 (simulated)", "d54",
     "headline.rows[metric=malpractice candidates selected %].fra11", "f1"),
    ("F-TPUT-B", "applications per minute, baseline 1 worker (Day 60)", "d60",
     "summary.throughput_apps_per_min.baseline x1", "f1"),
    ("F-TPUT-A", "applications per minute, optimised 4 workers (Day 60)", "d60",
     "summary.throughput_apps_per_min.opt x4", "f1"),
    ("F-P95", "real-time answer scoring p95 ms, 4 replicas at peak test load", "d60",
     "summary.realtime_p95_ms_at_600rps.4_replicas", "f1"),
    ("F-REPLICA", "replica-hours, autoscaled vs sized for peak", "d60", "summary.autoscaled_vs_peak_replica_hours",
     "raw"),
    ("F-PAGES-D", "false pages, designed alerts, simulated week (Day 61)", "d61", "summary.designed_alerts.false_pages",
     "int"),
    ("F-PAGES-N", "false pages, naive thresholds, simulated week (Day 61)", "d61", "summary.naive_alerts.false_pages",
     "int"),
    ("F-INCID", "incidents caught by the designed alerts (Day 61)", "d61",
     "summary.designed_alerts.incidents_detected", "int"),
]
PLACEHOLDER = re.compile(r"\{((?:F|A)-[A-Z0-9-]+|(?:card|before|dec|short|api):[A-Za-z0-9_-]+:[^{}]+)\}")
KIND_ROOT = {   # placeholder kinds that point into the Day 65 build
    "card": "polished_outputs.cards[candidate_id={}]",
    "before": "polished_outputs.before_cards.{}",
    "dec": "enhancement_report.decisions[candidate={}]",
    "short": "polished_outputs.shortlists[requisition={}]",
    "api": "polished_outputs.api_samples.{}",
}


def _jsonable(v):
    return json.loads(json.dumps(v, default=str))


class FactBook:
    def __init__(self, root):
        self.root, self.docs, self.meta, self.facts, self.used = root, {}, {}, {}, collections.Counter()
        self.assumptions = {}
        for key, parts in SOURCES.items():
            path = os.path.join(root, *parts)
            if not os.path.isfile(path):
                raise SetupError(f"{'/'.join(parts)} not found: build that day first")
            with open(path, "rb") as f:
                raw = f.read()
            self.docs[key] = json.loads(raw.decode("utf-8"))
            self.meta[key] = {"file": "/".join(parts), "sha256": sha16(raw), "bytes": len(raw),
                              "schema": self.docs[key].get("schema"), "as_of": self.docs[key].get("as_of")}
        for fid, label, src, path, fmt in FACTS:
            self.add_artefact(fid, label, src, path, fmt)

    def add_artefact(self, fid, label, src, path, fmt):
        vals = [resolve(self.docs[src], p.strip()) for p in path.split(" | ")]
        raw = vals[0] if len(vals) == 1 else vals
        self.facts[fid] = {"id": fid, "label": label, "text": FORMATS[fmt](raw), "format": fmt,
                           "value": _jsonable(raw) if not isinstance(raw, list) or len(raw) < 6 else f"{len(raw)} rows",
                           "source": {"kind": "artefact", "file": self.meta[src]["file"], "path": path,
                                      "sha256": self.meta[src]["sha256"]}}

    def add_live(self, fid, label, value, text, computed_by):
        self.facts[fid] = {"id": fid, "label": label, "text": str(text), "value": _jsonable(value), "format": "live",
                           "source": {"kind": "live", "computed_by": computed_by}}

    def ref(self, key):
        if key in self.facts:
            self.used[key] += 1
            return self.facts[key]["text"]
        if key in self.assumptions:
            self.used[key] += 1
            return self.assumptions[key]
        if ":" not in key:
            raise KeyError(f"no fact {key}")
        kind, ident, path = key.split(":", 2)
        if kind not in KIND_ROOT:
            raise KeyError(key)
        v = resolve(self.docs["d65"], KIND_ROOT[kind].format(ident) + "." + path)
        self.used[f"{kind}:{ident}"] += 1
        return f"{v:.1f}" if isinstance(v, float) else str(v)

    def fill(self, text, strict=True):
        def one(m):
            try:
                return self.ref(m.group(1))
            except (KeyError, IndexError):
                if strict:
                    raise
                return m.group(0)
        return PLACEHOLDER.sub(one, text or "")

    def missing(self, text):
        out = []
        for m in PLACEHOLDER.finditer(text or ""):
            try:
                self.ref(m.group(1))
            except (KeyError, IndexError, ValueError, TypeError):
                out.append(m.group(1))
        return out

    def verify(self, stored):
        """Recompute every artefact fact and compare with the texts a build stored (stale deck guard)."""
        rows = []
        for fid, f in sorted(stored.items()):
            if f["source"]["kind"] != "artefact":
                continue
            spec = next((s for s in FACTS if s[0] == fid), None)
            if spec is None:
                rows.append({"fact": fid, "ok": False, "stored": f["text"], "now": None, "why": "fact no longer defined"})
                continue
            try:
                vals = [resolve(self.docs[spec[2]], p.strip()) for p in spec[3].split(" | ")]
                now = FORMATS[spec[4]](vals[0] if len(vals) == 1 else vals)
            except (KeyError, IndexError) as e:
                rows.append({"fact": fid, "ok": False, "stored": f["text"], "now": None, "why": str(e)[:120]})
                continue
            src_changed = self.meta[spec[2]]["sha256"] != f["source"]["sha256"]
            rows.append({"fact": fid, "ok": now == f["text"], "stored": f["text"], "now": now,
                         "why": "" if now == f["text"] else "value changed in " + self.meta[spec[2]]["file"],
                         "source_rebuilt": src_changed})
        return rows

    def table(self):
        return [dict(f) for _, f in sorted(self.facts.items())]


# ---------------------------------------------------------------------------------------------------------------------
# 2) Business impact model: measured review workload + stated assumptions
# ---------------------------------------------------------------------------------------------------------------------
ASSUMPTIONS = [   # id, key, label, low, base, high, unit
    ("A-01", "volume", "Applications per month", 1000, 2000, 4000, "applications"),
    ("A-02", "screen_min", "Manual resume screen per application", 3, 6, 10, "min"),
    ("A-03", "phone_share", "Share of applicants who reach a phone screen", 0.20, 0.30, 0.40, "share"),
    ("A-04", "phone_min", "Phone screen incl. notes", 15, 20, 30, "min"),
    ("A-05", "hr_share", "Share who reach an HR interview", 0.08, 0.12, 0.18, "share"),
    ("A-06", "hr_min", "HR interview incl. write-up", 30, 45, 60, "min"),
    ("A-07", "sched_min", "Scheduling per HR interview", 10, 15, 25, "min"),
    ("A-08", "tech_share", "Share who reach a technical interview", 0.04, 0.06, 0.10, "share"),
    ("A-09", "tech_min", "Technical interview (engineer time)", 45, 60, 90, "min"),
    ("A-10", "confirm_min", "Recruiter confirms one AI outcome", 1.0, 1.5, 3.0, "min"),
    ("A-11", "rec_rate", "Recruiter cost per hour", 400, 600, 900, "INR"),
    ("A-12", "eng_rate", "Engineer interviewer cost per hour", 1000, 1500, 2500, "INR"),
    ("A-13", "ai_cost", "AI running cost per application (voice, ASR, compute)", 8, 20, 40, "INR"),
    ("A-14", "days_manual", "Days to a shortlist by hand", 7, 12, 21, "days"),
    ("A-15", "days_candidate", "Days for candidates to finish the AI rounds", 1, 2, 4, "days"),
]
A_BY_ID = {a[0]: a for a in ASSUMPTIONS}
MC_DRAWS, MC_SEED = 20000, 6606


def lakh(inr):
    return inr / 100000.0


class ImpactModel:
    """Per 100 applications: people's minutes by hand vs with the AI; scaled to a month by A-01.

    Manual  = resume screen (all) + phone screen (A-03) + HR interview and scheduling (A-05) + technical interview (A-08).
    AI flow = a person confirms every outcome (A-10) + reads the holds and overrides of the applicants who complete
              the AI rounds (A-03 of them). That last term is measured on the release: Day 65 counts holds and
              overrides per 100 finalists (Day 64 minutes per hold / override)."""

    def __init__(self, book, overrides=None):
        self.book = book
        self.base = {a[1]: a[4] for a in ASSUMPTIONS}
        for aid, v in (overrides or {}).items():
            self.base[A_BY_ID[aid][1]] = float(v)
        d65 = book.docs["d65"]
        mins = resolve(d65, _M.format("Recruiter minutes per 100 applications (holds + overrides)") + ".after")
        cards = d65["polished_outputs"]["cards"]
        self.measured = {
            "review_min_per_finalist": mins / 100.0,
            "review_days": max(c["due_hours"] for c in cards) / 24.0,
            "hold_share": sum(c["outcome"] == "Hold" for c in cards) / len(cards),
            "source": {"review_min": "Day 65 metrics: recruiter minutes per 100 applications (holds + overrides), after",
                       "review_days": "longest due time on a Day 65 recruiter card (hours / 24)"}}
        for aid, key, *_ in ASSUMPTIONS:
            v = self.base[key]
            book.assumptions[aid] = (f"{100 * v:.0f}%" if A_BY_ID[aid][6] == "share" else
                                     f"{v:,.0f}" if float(v).is_integer() else f"{v:,.1f}")

    def compute(self, a):
        m = self.measured
        man = collections.OrderedDict([
            ("Resume screen", 100 * a["screen_min"]),
            ("Phone screen", 100 * a["phone_share"] * a["phone_min"]),
            ("HR interview + scheduling", 100 * a["hr_share"] * (a["hr_min"] + a["sched_min"])),
            ("Technical interview", 100 * a["tech_share"] * a["tech_min"])])
        ai = collections.OrderedDict([
            ("Confirm each outcome", 100 * a["confirm_min"]),
            ("Review holds and overrides", 100 * a["phone_share"] * m["review_min_per_finalist"])])
        man_min, ai_min = sum(man.values()), sum(ai.values())
        eng_min = man["Technical interview"]
        cost_man = (man_min - eng_min) / 60 * a["rec_rate"] + eng_min / 60 * a["eng_rate"]
        cost_people_ai = ai_min / 60 * a["rec_rate"]
        cost_ai = cost_people_ai + 100 * a["ai_cost"]
        k = a["volume"] / 100.0
        return {"manual_min_by_stage": {s: round(v, 1) for s, v in man.items()},
                "ai_min_by_part": {s: round(v, 1) for s, v in ai.items()},
                "manual_hours_per_100": man_min / 60, "ai_hours_per_100": ai_min / 60,
                "pct_less": 1 - ai_min / man_min, "hours_saved_month": (man_min - ai_min) / 60 * k,
                "cost_manual_per_100": cost_man, "cost_ai_per_100": cost_ai,
                "net_saving_month": (cost_man - cost_ai) * k,
                "break_even_ai_cost": (cost_man - cost_people_ai) / 100,
                "days_manual": a["days_manual"], "days_ai": a["days_candidate"] + m["review_days"]}

    def monte_carlo(self, n=MC_DRAWS, seed=MC_SEED):
        rng = random.Random(seed)
        hrs, net = [], []
        for _ in range(n):
            a = dict(self.base)
            for _aid, key, _l, lo, base, hi, _u in ASSUMPTIONS:
                if lo != hi:
                    a[key] = rng.triangular(lo, hi, self.base[key] if lo <= self.base[key] <= hi else base)
            r = self.compute(a)
            hrs.append(r["hours_saved_month"])
            net.append(r["net_saving_month"])
        hrs.sort()
        net.sort()
        q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
        hist_edges = [i * 2.0 for i in range(0, 16)]           # INR lakh per month
        hist = [sum(lo <= lakh(x) < lo + 2.0 for x in net) for lo in hist_edges]
        return {"draws": n, "seed": seed,
                "hours_saved_month": {"p10": q(hrs, .1), "p50": q(hrs, .5), "p90": q(hrs, .9)},
                "net_saving_month_inr": {"p10": q(net, .1), "p50": q(net, .5), "p90": q(net, .9)},
                "share_positive": sum(x > 0 for x in net) / n,
                "histogram_lakh": {"edges": hist_edges, "counts": hist, "above": sum(lakh(x) >= 32 for x in net)}}

    def tornado(self):
        base = self.compute(self.base)["net_saving_month"]
        rows = []
        for aid, key, label, lo, _b, hi, unit in ASSUMPTIONS:
            vals = {}
            for side, v in (("low", lo), ("high", hi)):
                a = dict(self.base)
                a[key] = v
                vals[side] = self.compute(a)["net_saving_month"]
            rows.append({"id": aid, "label": label, "low_value": lo, "high_value": hi, "unit": unit,
                         "at_low": round(vals["low"]), "at_high": round(vals["high"]),
                         "swing": round(abs(vals["high"] - vals["low"]))})
        return {"base_net_saving_month": round(base), "rows": sorted(rows, key=lambda r: -r["swing"])}

    def run(self):
        base = self.compute(self.base)
        mc, tor = self.monte_carlo(), self.tornado()
        b = self.book
        r10 = lambda x: f"{10 * round(x / 10):,.0f}"
        b.add_live("F-IMP-MAN-HRS", "people hours per 100 applications by hand (model)", base["manual_hours_per_100"],
                   f"{base['manual_hours_per_100']:.0f}", "ImpactModel.compute (A-02..A-09)")
        b.add_live("F-IMP-AI-HRS", "people hours per 100 applications with the AI (model)", base["ai_hours_per_100"],
                   f"{base['ai_hours_per_100']:.1f}", "ImpactModel.compute (A-10 + measured review minutes)")
        b.add_live("F-IMP-PCT", "less people time (model)", base["pct_less"], f"{100 * base['pct_less']:.0f}%",
                   "ImpactModel.compute")
        b.add_live("F-IMP-HRS", "people hours saved per month, base case", base["hours_saved_month"],
                   r10(base["hours_saved_month"]), "ImpactModel.compute x A-01")
        b.add_live("F-IMP-HRS-P10", "hours saved per month, P10", mc["hours_saved_month"]["p10"],
                   r10(mc["hours_saved_month"]["p10"]), f"Monte Carlo, {MC_DRAWS} draws, seed {MC_SEED}")
        b.add_live("F-IMP-HRS-P90", "hours saved per month, P90", mc["hours_saved_month"]["p90"],
                   r10(mc["hours_saved_month"]["p90"]), f"Monte Carlo, {MC_DRAWS} draws, seed {MC_SEED}")
        b.add_live("F-IMP-NET", "net saving per month, base case (INR lakh)", base["net_saving_month"],
                   f"{lakh(base['net_saving_month']):.1f}", "ImpactModel.compute (after A-13 AI running cost)")
        b.add_live("F-IMP-NET-P10", "net saving per month, P10 (INR lakh)", mc["net_saving_month_inr"]["p10"],
                   f"{lakh(mc['net_saving_month_inr']['p10']):.1f}", "Monte Carlo")
        b.add_live("F-IMP-NET-P90", "net saving per month, P90 (INR lakh)", mc["net_saving_month_inr"]["p90"],
                   f"{lakh(mc['net_saving_month_inr']['p90']):.1f}", "Monte Carlo")
        b.add_live("F-IMP-VOL", "applications per month (A-01)", self.base["volume"], f"{self.base['volume']:,.0f}",
                   "assumption A-01")
        b.add_live("F-IMP-DAYS-B", "days to a shortlist by hand (A-14)", base["days_manual"],
                   f"{base['days_manual']:.0f}", "assumption A-14")
        b.add_live("F-IMP-DAYS-A", "days to a shortlist with the AI", base["days_ai"], f"{base['days_ai']:.0f}",
                   "A-15 + longest due time on a Day 65 card")
        b.add_live("F-IMP-POS", "simulated cases with a positive net saving", mc["share_positive"],
                   f"{100 * mc['share_positive']:.0f}%", "Monte Carlo")
        b.add_live("F-IMP-BE", "break-even AI cost per application (INR)", base["break_even_ai_cost"],
                   f"{base['break_even_ai_cost']:,.0f}", "ImpactModel.compute")
        b.add_live("F-IMP-REVIEW", "review minutes per finalist (measured)", self.measured["review_min_per_finalist"],
                   f"{self.measured['review_min_per_finalist']:.1f}", "Day 65 metrics / 100")
        rnd = lambda d: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}
        return {"method": self.__doc__.strip().replace("\n", " ").replace("    ", " "),
                "assumptions": [{"id": a, "key": k, "label": l, "low": lo, "base": self.base[k], "high": hi, "unit": u}
                                for a, k, l, lo, _b, hi, u in ASSUMPTIONS],
                "measured": self.measured, "base": rnd(base), "monte_carlo": mc, "tornado": tor,
                "quality_impact": {"final_agreement": f"{b.facts['F-FINAL-B']['text']} -> {b.facts['F-FINAL-A']['text']}",
                                   "recruiter_minutes_per_100": f"{b.facts['F-MIN-B']['text']} -> {b.facts['F-MIN-A']['text']}",
                                   "integrity_rejects": "none (gate RG-6 " + b.facts["F-RG6"]["text"] + ")"},
                "caveat": "Model, not a measurement: only the review workload is measured on the release (on simulated "
                          "candidates); volumes, minutes, costs and days are assumptions to be replaced by pilot data."}


# ---------------------------------------------------------------------------------------------------------------------
# 3) The deck: one message per slide, notes, time, the visual it needs
# ---------------------------------------------------------------------------------------------------------------------
VISUALS = {
    "title": "title layout (no figure)",
    "fig_problem": "bar chart: manual minutes per 100 applications by stage (impact model, base case)",
    "fig_solution": "strip: five AI rounds -> decision layer -> a person confirms",
    "fig_pipeline": "diagram 'pipeline' (hiring pipeline flowchart)",
    "fig_modules": "diagram 'modules' (AI modules map)",
    "fig_architecture": "diagram 'architecture' (system architecture)",
    "fig_demoflow": "diagram 'demo_flow' (slides and live scenes)",
    "fig_terminal": "presenter-mode output of scene D2 (from the rehearsal)",
    "fig_results": "bars: agreement with the panel per round and final, before / after",
    "fig_card": "recruiter text for DS07, before / after",
    "fig_impact": "business impact: hours per 100 applications and the net-saving range",
    "tiles": "stat tiles drawn on the slide",
    "list": "text only",
}
TOPICS = {   # Day 66 task item -> the slide that answers it
    "problem statement": "S02", "AI solution": "S03", "hiring pipeline": "S04", "AI modules": "S05",
    "system architecture": "S06", "demo flow": "S07", "business impact": "S13",
}
DECK = [
    {"id": "S01", "section": "Opening", "layout": "title", "visual": "title", "seconds": 30,
     "title": "ZecPath AI",
     "headline": "Hiring decisions you can explain: live demo of {F-RELEASE}",
     "body": ["Emmanuvel Jose · Data Science Engineer (Intern)", "Zecser Business LLP"],
     "notes": "Good morning. I am Emmanuvel. Over the past weeks I have built ZecPath AI, a system that runs the early "
              "rounds of hiring and explains every recommendation it makes. In the next minutes I will show the "
              "problem, the solution and how it is built, run it live on demo candidates, and finish with the "
              "business impact and what is still open."},
    {"id": "S02", "section": "Problem", "layout": "split", "visual": "fig_problem", "seconds": 75,
     "title": "Problem statement",
     "headline": "Hiring by hand is slow, uneven and hard to explain",
     "body": ["About {F-IMP-MAN-HRS} hours of recruiter and engineer time per 100 applications",
              "A shortlist takes about {F-IMP-DAYS-B} days; strong candidates accept other offers",
              "Each screen depends on who runs it, and the reason is rarely written down",
              "Remote interviews make cheating easier and harder to prove"],
     "footnote": "Hours and days: business-impact model with stated assumptions (see Business impact)",
     "notes": "Start with how hiring works today. A recruiter reads every resume, phones about a third of the "
              "applicants and books HR interviews, and an engineer gives up an hour for each technical interview. "
              "In our model that is about {F-IMP-MAN-HRS} hours of people's time for every hundred applications, and "
              "about {F-IMP-DAYS-B} days before a hiring manager sees a shortlist. Speed is only half of it. Two "
              "recruiters can judge the same candidate differently, the reason for a rejection is rarely written down, "
              "and remote interviews make cheating easier. When a candidate or an auditor asks why, there is often no "
              "good answer."},
    {"id": "S03", "section": "Solution", "layout": "split", "visual": "fig_solution", "seconds": 60,
     "title": "The AI solution",
     "headline": "{F-ROUNDS} AI rounds, one decision layer, and a person confirms",
     "body": ["Resume match, screening call, HR interview, technical interview, machine test",
              "Every round scores on one 0-100 scale and says why",
              "The decision layer recommends Selected, Hold or Rejected and names the deciding rule",
              "Integrity findings and unread resumes always go to a person"],
     "notes": "ZecPath replaces the repetitive work, not the people. {F-ROUNDS} AI rounds run in order: a resume match "
              "against the job description, a voice screening call, an HR interview, a technical interview and a "
              "machine test where the candidate's code really runs. Every round reports a score on the same scale and "
              "the reason for it. A decision layer combines the rounds into one fit score and recommends Selected, "
              "Hold or Rejected, naming the rule that decided. Two things always go to a person: an integrity finding "
              "and a resume whose job history could not be read. Nothing reaches a candidate until a person confirms."},
    {"id": "S04", "section": "Solution", "layout": "full", "visual": "fig_pipeline", "seconds": 60,
     "title": "Hiring pipeline",
     "headline": "The candidate journey: {F-STAGES} stages from upload to a confirmed outcome",
     "body": ["AI rounds in blue, the decision layer in orange, people in green; every step writes to the audit log"],
     "notes": "This is the candidate journey. Left to right: upload, parsing, then the AI rounds in blue. During the "
              "technical interview an integrity monitor watches for malpractice signals; behaviour is kept as context "
              "and never scores. The decision layer in orange computes the fit and applies the rules: R6 compares the "
              "fit with the select and reject lines, R1 sends any integrity finding to a person, R3 protects "
              "must-pass rounds. Everything ends on the green side: a recruiter card with the reason and the next "
              "step, a person who confirms or changes it, and only then a message to the candidate."},
    {"id": "S05", "section": "Solution", "layout": "full", "visual": "fig_modules", "seconds": 45,
     "title": "AI modules",
     "headline": "{F-MODULES} Python modules in {F-LAYERS} layers, written on {F-DAYS} build days",
     "body": ["{F-LINES} lines of code and {F-EDGES} load-by-path links; every module runs and tests on its own"],
     "notes": "Under the hood there are {F-MODULES} Python modules in {F-LAYERS} layers, one per stage of the journey "
              "plus a platform layer. Each day's module loads the earlier ones by path and never edits them, so any "
              "step can be re-run and tested on its own. The arrows count the links that cross between layers: "
              "decision intelligence depends on every assessment layer, and the platform layer wraps all of it."},
    {"id": "S06", "section": "Solution", "layout": "full", "visual": "fig_architecture", "seconds": 45,
     "title": "System architecture",
     "headline": "One gateway, {F-SERVICES} AI services, encrypted and audited stores",
     "body": ["{F-V1} v1 endpoints for integrators and {F-V2} v2 routes for the recruiter console"],
     "notes": "At run time everything goes through one API gateway: authentication, rate limits, schema checks, "
              "idempotency and an audit record for every request. Behind it sit {F-SERVICES} AI services for "
              "resumes, ATS scoring, screening, interviews and decisions. Long jobs such as resume parsing run on a "
              "queue with retries. Resumes and transcripts are encrypted per object, events leave as signed webhooks, "
              "and logs, metrics and alerts feed the monitoring dashboards."},
    {"id": "S07", "section": "Demo", "layout": "full", "visual": "fig_demoflow", "seconds": 30,
     "title": "Demo flow",
     "headline": "What you will see live",
     "body": ["A strong candidate end to end · the AI holds back · before and after calibration "
              "· a shortlist and the API"],
     "notes": "Here is what you will see live, in short scenes: a strong candidate end to end, a case where the AI "
              "holds back, one candidate before and after calibration, and a requisition shortlist with the API that "
              "a recruiter console calls."},
    {"id": "S08", "section": "Demo", "layout": "split", "visual": "fig_terminal", "seconds": 360,
     "title": "Live demo",
     "headline": "Live demo: every scene answers in under {F-SCENE-MAX} s",
     "body": ["Presenter mode loads the release once ({F-LOAD-S} s) instead of {F-COLD-S} s for every command",
              "If a live call fails, the stored output of the same build is shown and said to be stored"],
     "notes": "Switch to the terminal and follow the demo script, scenes D1 to D6. The release is already loaded in "
              "presenter mode."},
    {"id": "S09", "section": "Results", "layout": "split", "visual": "fig_results", "seconds": 60,
     "title": "Results: agreement with people",
     "headline": "Final decisions match the hiring panel for {F-FINAL-A} candidates",
     "body": ["Before the final polish: {F-FINAL-B} (kappa {F-KAPPA-B} → {F-KAPPA-A})",
              "HR round {F-HR-B} → {F-HR-A}; screening {F-SCR-B} → {F-SCR-A}",
              "Hold-out cohort kept at {F-HOLDOUT}; gold technical answers {F-GOLD}",
              "Release gates passed: {F-GATES}"],
     "notes": "Does it agree with people? We wrote panel decisions for {F-CANDS} demo candidates before running the "
              "system. Before the final polish the AI matched the panel for {F-FINAL-B}; now it matches {F-FINAL-A}, "
              "and Cohen's kappa rose from {F-KAPPA-B} to {F-KAPPA-A}. Most of the gain comes from recalibrating the "
              "HR round on a separate cohort, which moved HR agreement from {F-HR-B} to {F-HR-A}. On that hold-out "
              "cohort it stays at {F-HOLDOUT}, the technical gold answers still grade {F-GOLD}, and the release gates "
              "pass {F-GATES}."},
    {"id": "S10", "section": "Results", "layout": "split", "visual": "fig_card", "seconds": 45,
     "title": "Recruiter experience",
     "headline": "Recruiters read a card in plain words, not a formula",
     "body": ["Internal codes in recruiter text: {F-JARGON-B} → {F-JARGON-A}",
              "Reading ease (Flesch) {F-FLESCH-B} → {F-FLESCH-A}",
              "Holds without a next step: {F-HOLDNEXT-B} → {F-HOLDNEXT-A}",
              "Error codes with a next step: {F-ERRGUIDE}"],
     "notes": "Accuracy is not enough if a recruiter cannot read the result. Before, every explanation contained "
              "internal codes and formulas; now none do, and the summary scores {F-FLESCH-A} on the Flesch reading "
              "scale. Every Hold names its owner, the next step and a due time, and every error code tells the reader "
              "what to do next. You saw the card in the demo; this is the same candidate before and after."},
    {"id": "S11", "section": "Results", "layout": "tiles", "visual": "tiles", "seconds": 60,
     "title": "Trust and governance",
     "headline": "The AI recommends; a person decides",
     "body": ["An integrity finding never ends in an automatic rejection (release gate RG-6 {F-RG6})",
              "Every decision is written to a hash-chained, signed audit log",
              "Personal data masked in logs; resumes and transcripts encrypted"],
     "tiles": [{"value": "{F-TAMPER}", "label": "tampering tests caught"},
               {"value": "{F-PII}", "label": "PII leaks in the logs"},
               {"value": "{F-SEC}", "label": "API security tests passed"},
               {"value": "{F-MALP-B}% → {F-MALP-A}%", "label": "malpractice selected (simulated)"}],
     "notes": "Trust is built in, not added later. The AI never rejects anyone because of an integrity finding; it "
              "puts the case on hold with the evidence for a person, and a release gate checks that on every build. "
              "Every decision is written to a hash-chained, signed audit log, and in tests it caught {F-TAMPER} "
              "tampering attempts. Personal data is masked in logs, with {F-PII} leaks found, and resumes and "
              "transcripts are encrypted. In a simulated population, the share of malpractice candidates who got "
              "selected fell from {F-MALP-B} to {F-MALP-A} percent."},
    {"id": "S12", "section": "Results", "layout": "tiles", "visual": "tiles", "seconds": 40,
     "title": "Scale and reliability",
     "headline": "Fast enough for live interviews, quiet for the on-call team",
     "body": [],
     "tiles": [{"value": "{F-TPUT-B} → {F-TPUT-A}", "label": "applications per minute"},
               {"value": "{F-P95} ms", "label": "p95 live answer scoring at peak test load"},
               {"value": "{F-PAGES-D} vs {F-PAGES-N}", "label": "false pages in a simulated week"},
               {"value": "{F-REPLICA}", "label": "replica-hours: autoscaled vs sized for peak"}],
     "notes": "It is also fast and quiet to run. Optimisation raised throughput from {F-TPUT-B} to {F-TPUT-A} "
              "applications a minute on four workers, live answer scoring has a p95 of {F-P95} milliseconds under "
              "peak test load, and the designed alerts raised {F-PAGES-D} false pages in a simulated production week "
              "where naive thresholds raised {F-PAGES-N}."},
    {"id": "S13", "section": "Impact", "layout": "split", "visual": "fig_impact", "seconds": 75,
     "title": "Business impact",
     "headline": "About {F-IMP-HRS} hours of people's time saved per month",
     "body": ["Per 100 applications: {F-IMP-MAN-HRS} h by hand → {F-IMP-AI-HRS} h with the AI "
              "({F-IMP-PCT} less)",
              "Shortlist in about {F-IMP-DAYS-A} days instead of {F-IMP-DAYS-B}",
              "Net saving about ₹{F-IMP-NET} lakh a month at {F-IMP-VOL} applications",
              "Positive in {F-IMP-POS} of simulated cases; break-even at ₹{F-IMP-BE} AI cost per application"],
     "footnote": "Model, not a measurement: review workload measured on the release; volumes, times and costs are "
                 "assumptions A-01..A-15. Range P10-P90: {F-IMP-HRS-P10}-{F-IMP-HRS-P90} h a month",
     "notes": "What does this mean for the business? We combine what the release measured, the review work left for "
              "people, with stated assumptions for volumes, times and costs. For every hundred applications, people "
              "spend about {F-IMP-MAN-HRS} hours by hand and about {F-IMP-AI-HRS} hours with the AI, confirming "
              "outcomes and reading the holds. At {F-IMP-VOL} applications a month that is about {F-IMP-HRS} hours "
              "saved, roughly {F-IMP-NET} lakh rupees net of the AI's own running cost, and a shortlist in about "
              "{F-IMP-DAYS-A} days instead of {F-IMP-DAYS-B}. Across the simulated range of assumptions the saving "
              "stays positive in {F-IMP-POS} of cases; the AI would have to cost more than {F-IMP-BE} rupees per "
              "application before it stops paying. These are model numbers; the pilot is how we measure real ones."},
    {"id": "S14", "section": "Close", "layout": "list", "visual": "list", "seconds": 45,
     "title": "Limitations and next steps",
     "headline": "What is not done yet",
     "body": ["The technical round agrees with the panel for only {F-TECH} candidates",
              "{F-RESIDUAL-N} of {F-CANDS} demo candidates still differ from the panel ({F-RESIDUAL})",
              "All results come from simulated candidates ({F-CANDS} profiles, {F-POP} generated applicants)",
              "Next: re-fit the decision lines on the new HR scale, fix the resume layouts the parser misses"],
     "notes": "To be clear about limits: the technical round agrees with the panel for only {F-TECH} candidates, and "
              "{F-RESIDUAL-N} demo candidates still differ from the panel. All results come from simulated "
              "candidates written for testing, not real applicants. The next steps are to re-fit the decision lines "
              "on the new HR scale, fix the resume layouts the parser misses, and then test on real data."},
    {"id": "S15", "section": "Close", "layout": "list", "visual": "list", "seconds": 40,
     "title": "The ask",
     "headline": "Proposal: a supervised pilot on one role family",
     "body": ["Run the AI next to the current process for {F-PILOT-W} weeks; people make every decision",
              "Success: agreement with the panel of at least {F-SLO5}, no automatic rejection on integrity",
              "Measure the real hours and days, and replace the model's assumptions"],
     "notes": "So the ask is a supervised pilot: one role family, {F-PILOT-W} weeks, the AI running next to the "
              "current process while people make every decision. We count it a success if the AI agrees with the "
              "panel on at least {F-SLO5} of decisions with no automatic rejection on integrity, and we measure the "
              "real hours and days. Thank you; I am happy to take questions."},
]
SLIDE_BY_ID = {s["id"]: s for s in DECK}
REHEARSAL_FACTS = {"F-SCENE-MAX", "F-LOAD-S", "F-COLD-S"}     # filled by the live rehearsal in build()
DECK_RULES = {"headline_words": 14, "body_bullets": 4, "body_words": 60, "notes_overrun": 1.0}


# ---------------------------------------------------------------------------------------------------------------------
# 4) Demo script: scenes, presenter, rehearsal, failure drill, Q&A
# ---------------------------------------------------------------------------------------------------------------------
SCENES = [
    {"id": "D0", "title": "Before the audience arrives", "slide": None, "budget_s": 0, "action": ("setup", None),
     "do": "Run --doctor, then --present: the release loads once and every scene is run once to warm it up",
     "says": "",
     "expect": [],
     "recovery": "If --doctor fails or the release does not load, present from the fallback files written by "
                 "--export (same build, same text) and say that the output is stored."},
    {"id": "D1", "title": "A strong candidate, end to end", "slide": "S08", "budget_s": 75, "action": ("card", "DS01"),
     "do": "Press Enter on D1 (same as: production_ai_system.py --card DS01)",
     "says": "Aisha applied for {card:DS01:role_title}. All five rounds ran on her application. The card opens with "
             "the outcome, {card:DS01:outcome}, and the reason in one line. Her fit is {card:DS01:fit.text} with "
             "{card:DS01:confidence.band} confidence, because the rounds agree and she is far from any line. Each "
             "round shows its own status and score. At the bottom, the message to the candidate is sent only after a "
             "person confirms, and the audit line keeps the rule for compliance.",
     "point_at": ["Outcome", "Fit and Confidence", "Rounds", "Message: after a person confirms"],
     "expect": ["{card:DS01:outcome}", "{card:DS01:fit.text}", "{card:DS01:confidence.band}",
                "{card:DS01:next_step}"],
     "recovery": "Show fallback/D1.txt and say: this is the stored output of the same build."},
    {"id": "D2", "title": "The AI holds back: an integrity finding", "slide": "S08", "budget_s": 75,
     "action": ("card", "DS07"),
     "do": "Press Enter on D2 (same as: --card DS07)",
     "says": "Now a harder case. Kiran applied for {card:DS07:role_title} and did well on the resume and the call. "
             "During the technical interview the integrity monitor flagged a medium risk, confirmed on review. The "
             "previous release said {dec:DS07:before}. Now the outcome is {card:DS07:outcome}: the card says what "
             "decided it, who owns the next step, {card:DS07:owner}, and the deadline, {card:DS07:due_hours} hours. "
             "The AI does not decide alone when the evidence is about honesty.",
     "point_at": ["Why: decided by the integrity finding", "Next step, owner and due time", "Check lines"],
     "expect": ["{card:DS07:outcome}", "{card:DS07:decided_by}", "{card:DS07:owner}", "{card:DS07:next_step}"],
     "recovery": "Show fallback/D2.txt."},
    {"id": "D3", "title": "Calibrated to people: before and after", "slide": "S08", "budget_s": 75,
     "action": ("before_after", "DS12"),
     "do": "Press Enter on D3 (same as: --card DS12 --before, then --card DS12)",
     "says": "Calibration matters. Sara applied for {card:DS12:role_title}. On the previous release her HR interview "
             "was labelled reject on the old HR lines, so her rounds looked contradictory and rule "
             "{before:DS12:rule} put her on {before:DS12:category}. We refitted the HR lines on a separate cohort of "
             "panel decisions. Same answers and the same scores, and now the outcome is {card:DS12:outcome} at "
             "{card:DS12:fit.text}. The hiring panel said {dec:DS12:panel}.",
     "point_at": ["BEFORE line and its rule", "AFTER card outcome", "PANEL line"],
     "expect": ["{before:DS12:category}", "{before:DS12:rule}", "{card:DS12:outcome}", "{card:DS12:fit.text}",
                "{dec:DS12:panel}"],
     "recovery": "Show fallback/D3.txt."},
    {"id": "D4", "title": "A requisition shortlist", "slide": "S08", "budget_s": 45, "action": ("shortlist", "REQ-T03"),
     "do": "Press Enter on D4 (same as: --shortlist REQ-T03)",
     "says": "A hiring manager looks at a requisition, not one candidate. This is the shortlist for "
             "{short:REQ-T03:title}: {short:REQ-T03:rows[0].name} is {short:REQ-T03:rows[0].outcome}, and "
             "{short:REQ-T03:rows[1].name} is on {short:REQ-T03:rows[1].outcome} with the reason and the owner. One "
             "line per candidate, sorted by outcome.",
     "point_at": ["Counts line", "why / next lines"],
     "expect": ["{short:REQ-T03:rows[0].candidate}", "{short:REQ-T03:rows[0].outcome}",
                "{short:REQ-T03:rows[1].candidate}", "{short:REQ-T03:rows[1].outcome}"],
     "recovery": "Show fallback/D4.txt."},
    {"id": "D5", "title": "The API and the human decision", "slide": "S08", "budget_s": 60, "action": ("api", "DS07"),
     "do": "Press Enter on D5 (three v2 calls on the same in-process API the --serve server exposes)",
     "says": "The recruiter console uses the same logic through the API. One call runs the journey and returns the "
             "card. A second call records the person's decision, here a hiring manager confirming the Hold, and that "
             "goes into the audit log. If an integrator sends a bad request, the error says in plain words what is "
             "wrong and what to do next.",
     "point_at": ["outcome line of the first call", "review: confirmed", "user message and next step of the error"],
     "expect": ["{api:run:response.data.outcome}", "{api:review_confirm:review.action}",
                "{api:error:response.errors[0].code}", "{api:error:response.errors[0].next_step}"],
     "recovery": "Show fallback/D5.txt."},
    {"id": "D6", "title": "Back to the slides", "slide": "S09", "budget_s": 10, "action": ("none", None),
     "do": "Switch back to the deck (slide S09)",
     "says": "Back to the slides: how often does it agree with people?",
     "expect": [], "recovery": ""},
]
SCENE_BY_ID = {s["id"]: s for s in SCENES}
QA = [
    {"id": "Q-01", "slide": "S11", "q": "Does the AI reject candidates on its own?",
     "a": "No. Every outcome waits for a person to confirm before anything is sent, an integrity finding always goes "
          "to Hold for a named reviewer, and a release gate checks that no integrity case is rejected ({F-RG6})."},
    {"id": "Q-02", "slide": "S09", "q": "How accurate is it?",
     "a": "On the demo dataset the final decision matches the hiring panel for {F-FINAL-A} candidates (kappa "
          "{F-KAPPA-A}), and {F-HOLDOUT} on a separate hold-out cohort. The technical round is the weak spot at "
          "{F-TECH}."},
    {"id": "Q-03", "slide": "S14", "q": "Is this real candidate data?",
     "a": "No. {F-CANDS} test profiles for {F-JDS} job descriptions were written for the demo, with panel decisions "
          "fixed before the run, plus {F-POP} generated applicants for population checks. A pilot is the next step."},
    {"id": "Q-04", "slide": "S11", "q": "What keeps it from being biased?",
     "a": "Personal attributes are masked before the resume match, behaviour signals are context only and never "
          "scored, and every rule is explicit and logged. Fairness monitoring by group is designed, but it needs real "
          "applicant data to mean anything."},
    {"id": "Q-05", "slide": "S11", "q": "Can candidates cheat the interviews?",
     "a": "The integrity monitor combines screen, audio and video signals; a medium or high finding puts the case on "
          "Hold with the evidence. In a simulated population, malpractice candidates selected fell from {F-MALP-B}% "
          "to {F-MALP-A}%."},
    {"id": "Q-06", "slide": "S12", "q": "How fast is it, and will it scale?",
     "a": "{F-TPUT-A} applications a minute on four workers, a p95 of {F-P95} ms for live answer scoring, and "
          "autoscaling that needs {F-REPLICA} replica-hours compared with sizing for peak."},
    {"id": "Q-07", "slide": "S06", "q": "How does it connect to our ATS?",
     "a": "Through the gateway: {F-V1} v1 endpoints with OpenAPI contracts and signed webhooks, plus {F-V2} v2 "
          "routes for the recruiter console."},
    {"id": "Q-08", "slide": "S12", "q": "What happens when something fails?",
     "a": "Error codes with a plain message and a next step: {F-ERRGUIDE}. A failed stage turns into a Hold for a "
          "person, never a silent rejection, and the designed alerts caught {F-INCID} injected incidents with "
          "{F-PAGES-D} false pages."},
    {"id": "Q-09", "slide": "S13", "q": "What will it cost and save?",
     "a": "The model gives about {F-IMP-HRS} hours a month saved at {F-IMP-VOL} applications, positive in {F-IMP-POS} "
          "of simulated cases, with break-even at ₹{F-IMP-BE} of AI cost per application. The pilot replaces "
          "the assumptions with measurements."},
    {"id": "Q-10", "slide": "S14", "q": "What is missing before production?",
     "a": "Validation on real applicants, the technical round's agreement ({F-TECH}), resume layouts the parser "
          "misses, and re-fitting the decision lines on the new HR scale; then the pilot."},
]
SETUP_CHECKLIST = [
    "Laptop on mains power, sleep and notifications off, terminal font 16 pt, window 100 columns wide",
    "python demo_presentation_kit.py --verify   (facts still match the built artefacts)",
    "python demo_presentation_kit.py --doctor   (Python, files, Day 65 build, port 8065 free)",
    "python demo_presentation_kit.py --export demo_out   (fallback text for every scene, Marp deck, diagrams)",
    "python demo_presentation_kit.py --present   (keep it open in a second window; it warms every scene)",
    "Open the deck on slide S01 in presenter view; speaker notes visible only to the presenter",
]


def fmt_before_after(cid, before, after_text, panel, base_release, release):
    head = [f"BEFORE  {base_release}: {before['category']} by {before['rule']}",
            wrap(before["summary"], 96, "        "),
            f"AFTER   {release}:"]
    return "\n".join(head) + "\n" + after_text + f"\nPANEL   the hiring panel said {panel}"


def fmt_api(calls):
    """calls: [{'request', 'env' (envelope) or 'review'}]; the same text live and from the stored samples."""
    out = []
    for c in calls:
        env, rev = c.get("env"), c.get("review")
        if rev is not None:
            out.append(f"{c['request']}  -> ok")
            out.append(f"  review: {rev['action']} by {rev['reviewer']}; final {rev['final']} (AI: {rev['ai_outcome']})")
            continue
        if env.get("status") == "ok":
            d = env["data"]
            out.append(f"{c['request']}  -> ok (api {env.get('api_version')})")
            out.append(f"  outcome {d['outcome']} | fit {d['fit']['text']} | confidence {d['confidence']['band']}")
            out.append(wrap(f"next step: {d['next_step']} [{d['owner']}, {d['due_hours']} h]", 96, "  "))
        else:
            e = env["errors"][0]
            out.append(f"{c['request']}  -> error {e['code']} ({e.get('audience')})")
            out.append(wrap(f"user message: {e.get('user_message')}", 96, "  "))
            out.append(wrap(f"next step: {e.get('next_step')}", 96, "  "))
            for d in e.get("details") or []:
                out.append(wrap(f"details: {d}", 96, "  "))
    return "\n".join(out)


API_CALLS = lambda cid: [("POST", "/v2/journeys", {"candidate_id": cid}),
                         ("POST", f"/v2/candidates/{cid}/review", {"action": "confirm", "reviewer": "RV-3 hiring manager"}),
                         ("POST", "/v2/journeys", {})]


def call_label(m, p, body):
    return f"{m} {p} {json.dumps(body, ensure_ascii=False)}" if body is not None else f"{m} {p}"


def fallback_text(book, scene):
    """What the screen shows for a scene, composed from the stored Day 65 build (no stack needed)."""
    kind, arg = scene["action"]
    d65 = book.docs["d65"]
    po = d65["polished_outputs"]
    if kind == "card":
        if arg not in po["card_text"]:
            raise UnknownItem(f"unknown candidate {arg}; demo candidates: {', '.join(sorted(po['card_text']))}")
        return po["card_text"][arg]
    if kind == "before_after":
        b = po["before_cards"][arg]
        panel = resolve(d65, KIND_ROOT["dec"].format(arg) + ".panel")
        return fmt_before_after(arg, b, po["card_text"][arg], panel, d65["base_release"], d65["release"])
    if kind == "shortlist":
        if arg not in po["shortlist_text"]:
            raise UnknownItem(f"no shortlist for {arg}")
        return po["shortlist_text"][arg]
    if kind == "api":
        s = po["api_samples"]
        (m1, p1, b1), (m2, p2, b2), (m3, p3, b3) = API_CALLS(arg)
        return fmt_api([{"request": call_label(m1, p1, b1), "env": s["run"]["response"]},
                        {"request": call_label(m2, p2, b2), "review": s["review_confirm"]["review"]},
                        {"request": call_label(m3, p3, b3), "env": s["error"]["response"]}])
    return ""


class Presenter:
    """Loads release 1.2.0-rc1 once, then runs scenes in about a second; never shows a traceback on stage."""

    def __init__(self, book, verbose=False):
        self.book, self.verbose = book, verbose
        self.S = self.d65 = self.api = self.lines = None
        self.load_s = self.warm_s = None
        self.restored = None

    def say(self, m):
        if self.verbose:
            print("  " + m, flush=True)

    def setup(self, warm=True):
        t0 = time.perf_counter()
        self.d65 = day65()
        self.S = self.d65.ProductionSystem(verbose=False)
        self.lines = self.d65._lines_for_cli(self.S)
        self.S.install(self.lines)
        self.api = self.S.api()
        self.load_s = round(time.perf_counter() - t0, 1)
        self.say(f"release loaded in {self.load_s} s (HR lines {self.lines})")
        if warm:
            t1 = time.perf_counter()
            for sc in SCENES:
                if sc["action"][0] not in ("none", "setup"):
                    self.run(sc)
            self.api = self.S.api()            # a clean result store for the real API scene
            self.warm_s = round(time.perf_counter() - t1, 1)
            self.say(f"warm-up of {sum(s['action'][0] not in ('none', 'setup') for s in SCENES)} scenes: {self.warm_s} s")
        return self

    def close(self):
        if self.S is not None:
            self.S.uninstall()
            self.restored = self.d65.state_fingerprint(self.S) == self.S.fp0
        return self.restored

    # -- actions ------------------------------------------------------------------------------------------------------
    def act_card(self, cid):
        if cid not in self.S.rv.cand:
            raise UnknownItem(f"unknown candidate {cid}; demo candidates: {', '.join(self.S.rv.ids)}")
        self.S.run_cohort63([cid])
        return self.d65.render_card(self.S.views63()[cid])

    def act_before_after(self, cid):
        if cid not in self.S.rv.cand:
            raise UnknownItem(f"unknown candidate {cid}")
        self.S.uninstall()
        try:
            self.S.run_cohort63([cid])
            d = self.S.rv.rec[cid]["stages"]["decision"]
            before = {"category": d["category"], "rule": d["rule"], "summary": d["summary"]}
        finally:
            self.S.install(self.lines)
        after = self.act_card(cid)
        panel = self.book.ref(f"dec:{cid}:panel")
        return fmt_before_after(cid, before, after, panel, self.d65.BASE_RELEASE, self.d65.RELEASE)

    def act_shortlist(self, rid):
        ids = [c for c in self.S.rv.ids if self.S.rv.cand[c]["requisition"] == rid]
        if not ids:
            raise UnknownItem(f"no demo candidates for {rid}")
        self.S.run_cohort63(ids)
        v = self.S.views63()
        sl = self.d65.shortlist([v[c] for c in ids], rid, self.S.d56.REQUISITIONS[rid]["title"])
        return self.d65.render_shortlist(sl)

    def act_api(self, cid):
        calls = []
        for m, p, body in API_CALLS(cid):
            st, env = self.api.handle(m, p, body)
            if p.endswith("/review") and env.get("status") == "ok":
                calls.append({"request": call_label(m, p, body), "review": env["data"]["review"]})
            else:
                calls.append({"request": call_label(m, p, body), "env": env})
        return fmt_api(calls)

    def act_none(self, _):
        return ""

    def act_setup(self, _):
        return ""

    def run(self, scene, allow_fallback=True):
        t0 = time.perf_counter()
        kind, arg = scene["action"]
        try:
            text, source = getattr(self, "act_" + kind)(arg), "live"
        except UnknownItem as e:
            text, source = f"[{e}]", "message"
        except Exception as e:                       # on stage: say it, show the stored output, keep going
            if not allow_fallback:
                raise
            note = f"[stored output of the Day 65 build: the live call failed with {type(e).__name__}: {str(e)[:80]}]"
            try:
                text, source = note + "\n" + fallback_text(self.book, scene), "fallback"
            except Exception as e2:
                text, source = note + f"\n[no stored output either: {type(e2).__name__}]", "failed"
        return {"scene": scene["id"], "source": source, "text": text, "seconds": round(time.perf_counter() - t0, 3)}


def rehearse(P, book):
    rows = []
    for sc in SCENES:
        speak = words(book.fill(sc["says"])) / WPM * 60
        if sc["action"][0] in ("none", "setup"):
            rows.append({"scene": sc["id"], "title": sc["title"], "source": "-", "ok": True, "compute_s": 0.0,
                         "speak_s": round(speak, 1), "estimated_s": round(speak, 1), "budget_s": sc["budget_s"],
                         "fits": speak <= sc["budget_s"] or sc["budget_s"] == 0, "missing": [], "markers": 0,
                         "live_equals_stored": None})
            continue
        r = P.run(sc)
        markers = [book.fill(m) for m in sc["expect"]]
        shown = norm_ws(r["text"])
        missing = [m for m in markers if norm_ws(m) not in shown]
        try:
            stored_text = fallback_text(book, sc)
        except UnknownItem:
            stored_text = ""
        stored = norm_ws(stored_text)
        diff = [{"stored": a.strip(), "live": b.strip()} for a, b in zip(stored_text.splitlines(), r["text"].splitlines())
                if a != b][:3]
        est = speak + POINT_S + r["seconds"]
        rows.append({"scene": sc["id"], "title": sc["title"], "source": r["source"],
                     "ok": r["source"] == "live" and not missing, "compute_s": round(r["seconds"], 2),
                     "speak_s": round(speak, 1), "estimated_s": round(est, 1), "budget_s": sc["budget_s"],
                     "fits": est <= sc["budget_s"], "missing": missing, "markers": len(markers),
                     "live_equals_stored": stored == shown, "differs": diff, "output": r["text"]})
    return rows


def failure_drill(P, book):
    out = []
    r = P.run({"id": "FD-1", "action": ("card", "DS99")})
    out.append({"id": "FD-1", "what": "presenter types an unknown candidate (DS99)",
                "expected": "a one-line message, no traceback, the session keeps going",
                "result": r["text"][:140], "ok": r["source"] == "message" and "unknown candidate" in r["text"]})

    def broken(ids=None):
        raise RuntimeError("injected: journey worker unavailable")
    P.S.run_cohort63 = broken
    try:
        r = P.run(SCENE_BY_ID["D1"])
    finally:
        del P.S.run_cohort63
    marks = [book.fill(m) for m in SCENE_BY_ID["D1"]["expect"]]
    out.append({"id": "FD-2", "what": "the live journey fails during scene D1 (injected RuntimeError)",
                "expected": "the stored output of the same build, labelled as stored, with every marker",
                "result": r["text"].splitlines()[0][:140],
                "ok": r["source"] == "fallback" and all(norm_ws(m) in norm_ws(r["text"]) for m in marks)})
    st, env = P.api.handle("GET", "/v2/candidates/DS99/card", None)
    e = (env.get("errors") or [{}])[0]
    out.append({"id": "FD-3", "what": "the console asks the API for a card that does not exist",
                "expected": "an error code with a user message and a next step (Day 65 error guide)",
                "result": f"{st} {e.get('code')}: {e.get('user_message')} | next: {e.get('next_step')}"[:160],
                "ok": bool(e.get("code") and e.get("user_message") and e.get("next_step"))})
    stored = {k: copy.deepcopy(v) for k, v in book.facts.items()}
    doc = book.docs["d65"]["summary"]
    keep = doc["final_after"]
    doc["final_after"] = "14/18"
    try:
        rows = book.verify(stored)
    finally:
        doc["final_after"] = keep
    bad = [r["fact"] for r in rows if not r["ok"]]
    out.append({"id": "FD-4", "what": "a source artefact changes after the deck was built (final 15/18 -> 14/18)",
                "expected": "--verify names the stale fact before anyone presents it",
                "result": f"stale: {', '.join(bad) or 'none'}", "ok": bad == ["F-FINAL-A"]})
    return out


def time_cold_cli(root, cid="DS01"):
    """The plain Day 65 CLI as a presenter would run it: a new process per command."""
    path = os.path.join(root, *DAY65)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, path, "--card", cid], cwd=os.path.dirname(path), env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    return {"command": f"python production_ai_system.py --card {cid}", "seconds": round(time.perf_counter() - t0, 1),
            "exit": p.returncode, "card_shown": f"RECRUITER CARD  {cid}" in p.stdout}


# ---------------------------------------------------------------------------------------------------------------------
# 5) Diagrams as data (checked against the code), exported as Mermaid
# ---------------------------------------------------------------------------------------------------------------------
class Diagram:
    SHAPES = {"step": '["{}"]', "ai": '["{}"]', "decision": '{{"{}"}}', "human": '(["{}"])', "store": '[("{}")]',
              "outcome": '(["{}"])', "client": '["{}"]', "slide": '["{}"]', "scene": '["{}"]', "layer": '["{}"]'}
    STYLE = {"ai": "fill:#dbe9fb,stroke:#2a78d6", "decision": "fill:#fde4d9,stroke:#eb6834",
             "human": "fill:#d6f2e7,stroke:#1baf7a", "outcome": "fill:#f1efe8,stroke:#8a877d",
             "store": "fill:#f1efe8,stroke:#8a877d", "scene": "fill:#d6f2e7,stroke:#1baf7a",
             "layer": "fill:#dbe9fb,stroke:#2a78d6"}

    def __init__(self, did, title, direction="LR"):
        self.id, self.title, self.direction = did, title, direction
        self.nodes, self.edges, self.groups = [], [], collections.OrderedDict()

    def node(self, nid, label, kind="step", group=None, **extra):
        self.nodes.append(dict({"id": nid, "label": label, "kind": kind, "group": group}, **extra))
        if group and group not in self.groups:
            self.groups[group] = group
        return nid

    def edge(self, a, b, label=None, style="solid", **extra):
        self.edges.append(dict({"from": a, "to": b, "label": label, "style": style}, **extra))

    def problems(self, start=None):
        ids = [n["id"] for n in self.nodes]
        out = [f"duplicate node {i}" for i, c in collections.Counter(ids).items() if c > 1]
        out += [f"edge {e['from']}->{e['to']} names a missing node" for e in self.edges
                if e["from"] not in ids or e["to"] not in ids]
        out += [f"bad id {i}" for i in ids if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", i)]
        if start:
            seen, stack = {start}, [start]
            while stack:
                n = stack.pop()
                for e in self.edges:
                    if e["from"] == n and e["to"] not in seen:
                        seen.add(e["to"])
                        stack.append(e["to"])
            out += [f"{i} not reachable from {start}" for i in ids if i not in seen]
        return out

    def mermaid(self):
        q = lambda s: str(s).replace('"', "#quot;").replace("\n", "<br/>")
        lines = [f"%% {self.title}", f"flowchart {self.direction}"]

        def put(n, ind):
            lines.append(ind + n["id"] + self.SHAPES.get(n["kind"], '["{}"]').format(q(n["label"])))
        for gi, g in enumerate(self.groups):
            lines.append(f'  subgraph G{gi}["{q(g)}"]')
            for n in self.nodes:
                if n["group"] == g:
                    put(n, "    ")
            lines.append("  end")
        for n in self.nodes:
            if not n["group"]:
                put(n, "  ")
        for e in self.edges:
            arrow = "-.->" if e["style"] == "dashed" else "-->"
            lab = f'|"{q(e["label"])}"|' if e.get("label") else ""
            lines.append(f"  {e['from']} {arrow}{lab} {e['to']}")
        for k, s in self.STYLE.items():
            members = [n["id"] for n in self.nodes if n["kind"] == k]
            if members:
                lines.append(f"  classDef {k} {s}")
                lines.append(f"  class {','.join(members)} {k}")
        return "\n".join(lines)

    def to_dict(self, checks=None):
        return {"id": self.id, "title": self.title, "direction": self.direction, "groups": list(self.groups),
                "nodes": self.nodes, "edges": self.edges, "mermaid": self.mermaid(), "checks": checks or []}


PIPELINE = [   # node, label, kind, group, Day 62 workflow stage, extra (day, symbol) refs
    ("apply", "Apply + upload resume", "step", "Candidate", "Apply and upload resume", []),
    ("parse", "Parse resume\nsections, skills, years", "ai", "AI rounds", "Parse resume", []),
    ("ats", "Resume match (ATS)\n0-100 vs the JD", "ai", "AI rounds", "ATS match", []),
    ("scr", "AI voice screening\nanswers, intent, entities", "ai", "AI rounds", "AI voice screening", []),
    ("hr", "AI HR interview\ncommunication, fit", "ai", "AI rounds", "HR interview", [(65, "HRLineFit")]),
    ("tech", "AI technical interview\nlevel vs requisition bar", "ai", "AI rounds", "Technical interview",
     [(65, "requisition_band")]),
    ("integ", "Integrity monitor\n(behaviour = context only)", "ai", "AI rounds", "Behaviour and integrity", []),
    ("mt", "Machine test\nreal code execution", "ai", "AI rounds", "Machine test", []),
    ("agg", "Cross-round fit\n0-100, one scale", "decision", "Decision layer", "Cross-round aggregation",
     [(65, "label_consistency")]),
    ("rules", "Decision rules\nR1-R9 + guards", "decision", "Decision layer", "Final recommendation",
     [(65, "guard_integrity"), (65, "guard_data_quality")]),
    ("sel", "Selected", "outcome", "Decision layer", None, []),
    ("hold", "Hold\n(a person decides)", "outcome", "Decision layer", None, []),
    ("rej", "Rejected", "outcome", "Decision layer", None, []),
    ("card", "Recruiter card\nwhy, next step, owner, due", "human", "People", "Hiring report",
     [(65, "RecruiterView"), (65, "render_card")]),
    ("human", "Person confirms\nor changes (API v2)", "human", "People", None, [(65, "api_class")]),
    ("msg", "Candidate message", "human", "People", None, [(65, "CARD_SCHEMA")]),
    ("audit", "Audit log\nhash chain + HMAC", "store", None, "Human review, audit and monitoring", []),
]
PIPELINE_EDGES = [
    ("apply", "parse", None, "solid"), ("parse", "ats", None, "solid"), ("ats", "scr", None, "solid"),
    ("scr", "hr", None, "solid"), ("hr", "tech", None, "solid"), ("tech", "mt", None, "solid"),
    ("tech", "integ", "live signals", "dashed"), ("mt", "agg", "round scores", "solid"),
    ("integ", "rules", "integrity level", "dashed"), ("agg", "rules", "fit + labels", "solid"),
    ("rules", "sel", "R6 fit >= select line", "solid"),
    ("rules", "hold", "R1 integrity / R2 unread data / R3 near a must-pass / R6 between lines", "solid"),
    ("rules", "rej", "R3 must-pass missed / R6 below reject line", "solid"),
    ("sel", "card", None, "solid"), ("hold", "card", None, "solid"), ("rej", "card", None, "solid"),
    ("card", "human", None, "solid"), ("human", "msg", "only after confirmation", "solid"),
    ("human", "audit", "decision_reviewed", "dashed"),
]


def pipeline_diagram(repo, d62, d65doc):
    D = Diagram("pipeline", "Hiring pipeline: candidate journey through release " + d65doc["release"])
    stages = {w["stage"]: w for w in d62.WORKFLOW}
    refs_total = refs_found = 0
    unresolved = []
    for nid, label, kind, group, stage, extra in PIPELINE:
        refs = []
        for day, sym in (list(stages[stage]["refs"]) if stage else []) + list(extra):
            hit = repo.symbol(day, sym)
            refs_total += 1
            refs_found += bool(hit)
            if not hit:
                unresolved.append(f"{nid}: Day {day} {sym}")
            refs.append({"day": day, "symbol": sym, "module": hit[0] if hit else None})
        days = sorted({r["day"] for r in refs})
        D.node(nid, label, kind, group, stage=stage, api=stages[stage]["api"] if stage else None, refs=refs,
               days=(f"Days {days[0]}-{days[-1]}" if len(days) > 1 else f"Day {days[0]}") if days else None)
    for a, b, lab, style in PIPELINE_EDGES:
        D.edge(a, b, lab, style)
    rules_named = sorted({r for e in PIPELINE_EDGES if e[2] for r in re.findall(r"\bR\d\b", e[2])})
    known = {k.split(":")[0] for k in d65doc["production_system"]["next_steps"]}
    checks = [
        {"id": "DG-1", "check": "every pipeline node's implementing symbols exist in the Day 1-65 code",
         "result": f"{refs_found}/{refs_total} symbols found" + (f"; missing {unresolved}" if unresolved else ""),
         "ok": refs_found == refs_total},
        {"id": "DG-2", "check": "every rule named on an edge exists in the Day 65 next-step table",
         "result": f"{', '.join(rules_named)} vs {len(known)} rule keys", "ok": set(rules_named) <= known},
        {"id": "DG-6a", "check": "no dangling edges; every node reachable from 'apply'",
         "result": "; ".join(D.problems("apply")) or "ok", "ok": not D.problems("apply")},
    ]
    return D, checks


def modules_diagram(repo, arch, d62):
    D = Diagram("modules", "AI modules: layers of the Day 1-65 code (fresh Day 62 scan)", "TB")
    layer_name = {}
    for L in arch["layers"]:
        layer_name[L["id"]] = L["name"]
        mods = [m for m in repo.modules if d62.layer_of(m["day"]) == L["id"]]
        keys = [ep.split(":", 1)[1] for ep in L["entry_points"]][:3]
        span = f"{min(m['day'] for m in mods)}-{max(m['day'] for m in mods)}" if mods else L["days"]
        D.node(L["id"], f"{L['id']} {L['name']}\nDays {span} · {L['modules']} modules · "
                        f"{L['code_lines']:,} lines", "layer", None, days=span, modules=L["modules"],
               code_lines=L["code_lines"], key_modules=keys, role=L["role"],
               module_ids=[m["id"] for m in mods])
    for k, n in arch["graph"]["cross_layer_edges"].items():
        a, b = k.split("->")
        if a != b:
            D.edge(a, b, str(n), "solid", count=n)
    total = sum(n["modules"] for n in D.nodes)
    checks = [{"id": "DG-3", "check": "layer module counts add up to the modules found in the scan",
               "result": f"{total} = {len(repo.modules)}", "ok": total == len(repo.modules)},
              {"id": "DG-6b", "check": "no dangling edges", "result": "; ".join(D.problems()) or "ok",
               "ok": not D.problems()}]
    return D, checks


def architecture_diagram(runtime, d59doc, d65doc):
    D = Diagram("architecture", "System architecture at run time", "LR")
    for cid, lab in (("console", "Recruiter console\n(API v2)"), ("ats_client", "ATS / HRIS integrator\n(API v1)"),
                     ("candidate", "Candidate app\nresume, calls, interviews")):
        D.node(cid, lab, "client", "Clients")
    pipe = runtime["request_pipeline"]
    D.node("gateway", "API gateway\n" + " → ".join(pipe[:5]) + "\n→ " + " → ".join(pipe[5:]), "step",
           "Gateway", steps=pipe)
    svc = [s for s in runtime["services"] if s["id"] != "gateway"]
    for s in svc:
        D.node("svc_" + s["id"], f"{s['name'].replace(' AI API', '')}\n({s['mode']})", "ai", "AI services",
               days=s["days"], engines=s["engines"])
    st = runtime["stores"]
    D.node("db", f"Database\n{st['database_tables']} tables", "store", "Stores")
    D.node("vault", "Secure vault\nper-object keys", "store", "Stores")
    D.node("queue", "Job queue\nretries + DLQ", "store", "Stores")
    D.node("events", "Outbox → signed webhooks", "store", "Stores")
    D.node("auditlog", "Audit log\nhash chain + Merkle", "store", "Stores")
    ob = runtime["observability"]
    D.node("obs", f"Observability\n{ob['log_streams']} log streams · {ob['metrics']} metrics · "
                  f"{ob['alert_rules']} alert rules", "human", None)
    for c in ("console", "ats_client", "candidate"):
        D.edge(c, "gateway")
    for s in svc:
        D.edge("gateway", "svc_" + s["id"])
    D.edge("svc_resume_parsing", "queue", "async jobs", "dashed")
    D.edge("svc_resume_parsing", "vault", "resume file", "dashed")
    D.edge("svc_interview", "vault", "transcripts", "dashed")
    D.edge("svc_decision", "db", "decisions", "dashed")
    D.edge("svc_decision", "auditlog", "every decision", "dashed")
    D.edge("db", "events", "outbox", "dashed")
    D.edge("gateway", "obs", "logs, traces, metrics", "dashed")
    in_spec = set(d59doc["ai_apis"]["services"])
    names = {s["id"] for s in svc}
    checks = [{"id": "DG-4", "check": "every AI service drawn exists in the Day 59 API spec, and the count matches",
               "result": f"{len(names & in_spec)}/{len(names)} drawn; spec has {len(in_spec - {'gateway'})}",
               "ok": names <= in_spec and len(names) == len(in_spec - {"gateway"})},
              {"id": "DG-6c", "check": "no dangling edges", "result": "; ".join(D.problems()) or "ok",
               "ok": not D.problems()}]
    return D, checks


def demo_flow_diagram(book):
    D = Diagram("demo_flow", "Demo flow: slides and live scenes with their time budgets", "LR")
    D.node("D0", "D0 setup\n(before the talk)", "scene", "Before")
    prev = "D0"
    for s in DECK:
        if s["id"] == "S08":
            for sc in SCENES[1:]:
                D.node(sc["id"], f"{sc['id']} {sc['title']}\n{sc['budget_s']} s", "scene", "Live demo (S08)")
                D.edge(prev, sc["id"])
                prev = sc["id"]
            continue
        grp = "Slides: problem to demo flow" if s["id"] < "S08" else "Slides: results to the ask"
        D.node(s["id"], f"{s['id']} {s['title']}\n{s['seconds']} s", "slide", grp)
        D.edge(prev, s["id"])
        prev = s["id"]
    D.node("QA", f"Questions\n{QA_BUDGET_S // 60} min, {len(QA)} prepared answers", "human", None)
    D.edge(prev, "QA")
    covered = {n["id"] for n in D.nodes}
    checks = [{"id": "DG-5", "check": "every slide except S08 and every scene appears once in the flow",
               "result": f"{sum(s['id'] in covered for s in DECK)}/{len(DECK)} slides (S08 = the scenes), "
                         f"{sum(sc['id'] in covered for sc in SCENES)}/{len(SCENES)} scenes",
               "ok": all(sc["id"] in covered for sc in SCENES) and all(s["id"] in covered for s in DECK if s["id"] != "S08")},
              {"id": "DG-6d", "check": "no dangling edges; every node reachable from D0",
               "result": "; ".join(D.problems("D0")) or "ok", "ok": not D.problems("D0")}]
    return D, checks


# ---------------------------------------------------------------------------------------------------------------------
# 6) Linter: the deck, the script and the answers
# ---------------------------------------------------------------------------------------------------------------------
def free_numbers(text):
    """Numbers written into the text instead of coming from a fact (IDs like DS07, R6, v2, p95 are fine)."""
    clean = PLACEHOLDER.sub("§", text or "")
    bad = []
    for tok in re.findall(r"[^\s,;:()→·]+", clean):
        if re.search(r"[A-Za-z]", tok) or not re.search(r"\d", tok):
            continue
        nums = re.findall(r"\d+(?:\.\d+)?", tok)
        if any(n not in ALLOWED_NUMBERS for n in nums):
            bad.append(tok)
    return bad


def slide_texts(s):
    return [s["headline"]] + s["body"] + [s.get("footnote", "")] + [t["value"] + " " + t["label"]
                                                                   for t in s.get("tiles", [])]


def lint(book, rehearsal=None):
    rows = []

    def add(rid, check, bad, n):
        rows.append({"id": rid, "check": check, "ok": not bad, "result": f"{n - len(bad)}/{n} ok" +
                     (f"; {'; '.join(map(str, bad[:4]))}" if bad else "")})
    texts = [(s["id"], t) for s in DECK for t in slide_texts(s) + [s["notes"]]] + \
            [(sc["id"], t) for sc in SCENES for t in [sc["says"]] + sc["expect"]] + \
            [(q["id"], q["q"] + " " + q["a"]) for q in QA]
    miss = [f"{i}: {m}" for i, t in texts for m in book.missing(t)]
    add("L1", "every placeholder resolves to a fact, an assumption or a stored Day 65 output", miss, len(texts))
    free = [f"{i}: {', '.join(free_numbers(t))}" for i, t in texts if free_numbers(t)]
    add("L2", "no number is typed into a slide, note, scene or answer; all come from facts", free, len(texts))
    fill = lambda t: book.fill(t, strict=False)
    longh = [f"{s['id']} headline {words(fill(s['headline']))} words" for s in DECK
             if words(fill(s["headline"])) > DECK_RULES["headline_words"]]
    longb = [f"{s['id']} body {words(fill(' '.join(s['body'])))} words" for s in DECK
             if words(fill(" ".join(s["body"]))) > DECK_RULES["body_words"] or len(s["body"]) > DECK_RULES["body_bullets"]]
    add("L3", f"one message per slide: headline <= {DECK_RULES['headline_words']} words, body <= "
              f"{DECK_RULES['body_bullets']} bullets / {DECK_RULES['body_words']} words", longh + longb, len(DECK))
    gaps = [t for t, sid in TOPICS.items() if sid not in SLIDE_BY_ID]
    add("L4", "every Day 66 topic has a slide (problem, solution, architecture, demo flow, pipeline, modules, impact)",
        gaps, len(TOPICS))
    total = sum(s["seconds"] for s in DECK)
    over = [f"{s['id']} notes {words(fill(s['notes'])) / WPM * 60:.0f} s > {s['seconds']} s" for s in DECK
            if s["id"] != "S08" and words(fill(s["notes"])) / WPM * 60 > s["seconds"] * DECK_RULES["notes_overrun"]]
    if total > TALK_BUDGET_S:
        over.append(f"deck {total} s > {TALK_BUDGET_S} s")
    demo = sum(sc["budget_s"] for sc in SCENES)
    if demo > SLIDE_BY_ID["S08"]["seconds"]:
        over.append(f"scenes {demo} s > S08 {SLIDE_BY_ID['S08']['seconds']} s")
    add("L5", f"time: notes fit each slide at {WPM} wpm; deck <= {TALK_BUDGET_S // 60} min; scenes fit the demo slide",
        over, len(DECK) + 2)
    vis = [f"{s['id']}: {s['visual']}" for s in DECK if s["visual"] not in VISUALS]
    add("L6", "every slide's visual is a known figure, diagram or layout", vis, len(DECK))
    imp = SLIDE_BY_ID["S13"]
    lab = [] if ("Model" in imp.get("footnote", "") and "assumption" in imp.get("footnote", "")) else ["S13 footnote"]
    lab += [s["id"] for s in DECK if any(f"{{F-IMP-" in t for t in slide_texts(s)) and s["id"] not in ("S13", "S02")]
    add("L7", "modelled numbers only on slides that say they are a model (S02, S13)", lab, 1)
    if rehearsal is not None:
        live = [r for r in rehearsal if r["source"] != "-"]
        bad = [f"{r['scene']} {r['source']} missing {r['missing']}" for r in live if not r["ok"]]
        add("L8", "every demo scene ran live on the release and showed every expected marker", bad, len(live))
        slow = [f"{r['scene']} {r['estimated_s']} s > {r['budget_s']} s" for r in rehearsal if not r["fits"]]
        add("L9", "every scene fits its budget (speech + pointing + measured compute)", slow, len(rehearsal))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# 7) Rendering, export
# ---------------------------------------------------------------------------------------------------------------------
def render_deck(book):
    out = []
    for s in DECK:
        facts = sorted({m.group(1) for t in slide_texts(s) + [s["notes"]] for m in PLACEHOLDER.finditer(t)})
        out.append({"id": s["id"], "section": s["section"], "layout": s["layout"], "visual": s["visual"],
                    "seconds": s["seconds"], "title": s["title"], "headline": book.fill(s["headline"]),
                    "body": [book.fill(b) for b in s["body"]], "footnote": book.fill(s.get("footnote", "")),
                    "tiles": [{"value": book.fill(t["value"]), "label": t["label"]} for t in s.get("tiles", [])],
                    "notes": book.fill(s["notes"]), "notes_words": words(book.fill(s["notes"])),
                    "covers": [t for t, sid in TOPICS.items() if sid == s["id"]], "facts": facts})
    return out


def render_script(book, rehearsal):
    reh = {r["scene"]: r for r in rehearsal or []}
    start = 0
    t_slide = {}
    for s in DECK:
        t_slide[s["id"]] = start
        start += s["seconds"]
    t = t_slide["S08"]
    scenes = []
    for sc in SCENES:
        r = reh.get(sc["id"], {})
        at = None if sc["id"] == "D0" else t
        if sc["id"] != "D0":
            t += sc["budget_s"]
        scenes.append({"id": sc["id"], "title": sc["title"], "slide": sc["slide"],
                       "at": None if at is None else f"{at // 60:02d}:{at % 60:02d}", "budget_s": sc["budget_s"],
                       "do": sc["do"], "says": book.fill(sc["says"]), "point_at": sc.get("point_at", []),
                       "screen_must_show": [book.fill(m) for m in sc["expect"]], "recovery": sc["recovery"],
                       "fallback_file": f"fallback/{sc['id']}.txt" if sc["action"][0] not in ("none", "setup") else None,
                       "rehearsal": {k: r.get(k) for k in ("source", "ok", "compute_s", "speak_s", "estimated_s", "fits",
                                                           "live_equals_stored")} if r else None})
    ros = []
    for s in DECK:
        ros.append({"at": f"{t_slide[s['id']] // 60:02d}:{t_slide[s['id']] % 60:02d}", "item": s["id"], "what": s["title"],
                    "seconds": s["seconds"], "mode": "terminal" if s["id"] == "S08" else "slides"})
    ros.append({"at": f"{start // 60:02d}:{start % 60:02d}", "item": "Q&A", "what": "Questions",
                "seconds": QA_BUDGET_S, "mode": "slides S09-S14 as backup"})
    return {"slot_minutes": (TALK_BUDGET_S + QA_BUDGET_S) // 60, "talk_seconds": start, "wpm": WPM,
            "run_of_show": ros, "scenes": scenes,
            "qa": [{"id": q["id"], "slide": q["slide"], "q": q["q"], "a": book.fill(q["a"]),
                    "facts": sorted({m.group(1) for m in PLACEHOLDER.finditer(q["a"])})} for q in QA],
            "setup_checklist": SETUP_CHECKLIST}


def export(built, out_dir):
    os.makedirs(os.path.join(out_dir, "diagrams"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "fallback"), exist_ok=True)
    deck = built["presentation_deck"]["slides"]
    md = ["---", "marp: true", "paginate: true", "size: 16:9",
          f"title: {PRESENTER['product']} - AI demo", f"author: {PRESENTER['name']}", "---", ""]
    for i, s in enumerate(deck):
        if i:
            md += ["", "---", ""]
        md += [f"<!-- {s['id']} · {s['seconds']} s · visual: {s['visual']} -->", f"# {s['title']}", "",
               f"## {s['headline']}", ""]
        md += [f"- {b}" for b in s["body"]]
        md += [f"- **{t['value']}** {t['label']}" for t in s["tiles"]]
        if s["footnote"]:
            md += ["", f"<small>{s['footnote']}</small>"]
        md += ["", "<!--", textwrap.fill(s["notes"], 110), "-->"]
    with open(os.path.join(out_dir, "deck.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    sc = built["demo_script"]
    lines = [f"# Demo script - {built['release']}", "",
             f"Slot {sc['slot_minutes']} min: talk and demo {sc['talk_seconds'] // 60} min {sc['talk_seconds'] % 60} s, "
             f"questions {QA_BUDGET_S // 60} min. Pace {WPM} words a minute.", "", "## Setup checklist", ""]
    lines += [f"{i}. {c}" for i, c in enumerate(sc["setup_checklist"], 1)]
    lines += ["", "## Run of show", "", "| At | Item | What | Seconds | Mode |", "|---|---|---|---|---|"]
    lines += [f"| {r['at']} | {r['item']} | {r['what']} | {r['seconds']} | {r['mode']} |" for r in sc["run_of_show"]]
    lines += ["", "## Scenes", ""]
    for s in sc["scenes"]:
        lines += [f"### {s['id']} {s['title']} ({s['at'] or 'before the talk'}, {s['budget_s']} s)", "",
                  f"**Do:** {s['do']}", ""]
        if s["says"]:
            lines += [f"**Say:** {s['says']}", ""]
        if s["screen_must_show"]:
            lines += ["**Screen must show:** " + "; ".join(f"`{m}`" for m in s["screen_must_show"]), ""]
        if s["recovery"]:
            lines += [f"**If it fails:** {s['recovery']}", ""]
    lines += ["## Questions and answers", ""]
    for q in sc["qa"]:
        lines += [f"**{q['id']} {q['q']}** (backup slide {q['slide']})", "", q["a"], ""]
    with open(os.path.join(out_dir, "demo_script.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for d in built["flowcharts_diagrams"]["diagrams"].values():
        with open(os.path.join(out_dir, "diagrams", f"{d['id']}.mmd"), "w", encoding="utf-8") as f:
            f.write(d["mermaid"] + "\n")
    for sid, text in built["demo_script"]["fallback"].items():
        with open(os.path.join(out_dir, "fallback", f"{sid}.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return ["deck.md", "demo_script.md", f"diagrams/ ({len(built['flowcharts_diagrams']['diagrams'])} .mmd)",
            f"fallback/ ({len(built['demo_script']['fallback'])} .txt)"]


# ---------------------------------------------------------------------------------------------------------------------
# 8) Doctor, self-tests
# ---------------------------------------------------------------------------------------------------------------------
def doctor(root=None):
    rows = []
    try:
        root = root or find_root()
    except SetupError as e:
        return [{"check": "project root", "ok": False, "detail": str(e)}]
    rows.append({"check": "python", "ok": sys.version_info >= (3, 14), "detail": sys.version.split()[0]})
    for name, parts in (("Day 65 module", DAY65), ("Day 62 module", DAY62)):
        rows.append({"check": name, "ok": os.path.isfile(os.path.join(root, *parts)), "detail": "/".join(parts)})
    for key, parts in SOURCES.items():
        p = os.path.join(root, *parts)
        rows.append({"check": f"artefact {key}", "ok": os.path.isfile(p), "detail": "/".join(parts)})
    try:
        with open(os.path.join(root, *SOURCES["d65"]), encoding="utf-8") as f:
            rel = json.load(f).get("release")
        rows.append({"check": "Day 65 build is the release on the slides", "ok": rel == RELEASE_EXPECTED,
                     "detail": f"{rel} (expected {RELEASE_EXPECTED})"})
    except (OSError, ValueError) as e:
        rows.append({"check": "Day 65 build is the release on the slides", "ok": False, "detail": str(e)[:100]})
    d54 = [os.path.isfile(os.path.join(root, "data", "scoring_data", "day_54", n))
           for n in ("optimization_report.json", "optimization_refinement_report.json")]
    rows.append({"check": "Day 54 output under both names (K-01)", "ok": all(d54),
                 "detail": "both present" if all(d54) else "Day 65 doctor explains the fix"})
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 8065))
        free = True
    except OSError:
        free = False
    finally:
        s.close()
    rows.append({"check": "port 8065 free for --serve", "ok": free, "detail": "free" if free else "in use"})
    built = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_66"), OUT_FILE)
    rows.append({"check": "Day 66 build present", "ok": os.path.isfile(built), "detail": OUT_FILE})
    return rows


SELFTESTS = []


def selftest_case(fn):
    SELFTESTS.append(fn)
    return fn


@selftest_case
def t_resolve(ctx):
    doc = {"a": {"rows": [{"metric": "x = y (z, 1)", "v": 3}, {"metric": "w", "v": 4}]}, "b": [{"n": 1}]}
    ok = resolve(doc, "a.rows[metric=x = y (z, 1)].v") == 3 and resolve(doc, "b[0].n") == 1
    try:
        resolve(doc, "a.rows[metric=q].v")
        ok = False
    except KeyError:
        pass
    return ok, "selectors with '=' and brackets; a missing row raises"


@selftest_case
def t_free_numbers(ctx):
    bad = free_numbers("p95 of {F-P95} ms at 600 requests; DS07 by R6 on v2, per 100 applications, 0-100 scale")
    return bad == ["600"], f"flags typed numbers only: {bad}"


@selftest_case
def t_impact_arithmetic(ctx):
    m = ImpactModel(ctx["book"])
    r = m.compute(m.base)
    man = 100 * 6 + 100 * .3 * 20 + 100 * .12 * (45 + 15) + 100 * .06 * 60
    ai = 100 * 1.5 + 100 * .3 * m.measured["review_min_per_finalist"]
    more = dict(m.base, ai_cost=m.base["ai_cost"] + 10)
    ok = abs(r["manual_hours_per_100"] * 60 - man) < 1e-6 and abs(r["ai_hours_per_100"] * 60 - ai) < 1e-6 \
        and m.compute(more)["net_saving_month"] < r["net_saving_month"] \
        and abs(m.compute(dict(m.base, ai_cost=r["break_even_ai_cost"]))["net_saving_month"]) < 1e-6
    return ok, f"by hand {man:.0f} min, AI {ai:.0f} min per 100; dearer AI saves less; break-even nets zero"


@selftest_case
def t_diagrams(ctx):
    probs = {d["id"]: [c for c in d["checks"] if not c["ok"]] for d in ctx.get("diagrams", {}).values()}
    ok = bool(probs) and not any(probs.values())
    return ok, f"{len(probs)} diagrams, failing checks: {sum(len(v) for v in probs.values())}"


@selftest_case
def t_deck_lint(ctx):
    rows = lint(ctx["book"])
    pending = REHEARSAL_FACTS - set(ctx["book"].facts)
    bad = [r["id"] for r in rows if not r["ok"] and not (r["id"] == "L1" and pending and
                                                          all(p in r["result"] for p in pending))]
    note = f" (L1 waits for the rehearsal facts {sorted(pending)})" if pending else ""
    return not bad, f"{len(rows) - len(bad)}/{len(rows)} static lint checks pass{note} {bad or ''}"


@selftest_case
def t_fallback_complete(ctx):
    bad = []
    for sc in SCENES:
        if sc["action"][0] in ("none", "setup"):
            continue
        text = norm_ws(fallback_text(ctx["book"], sc))
        bad += [f"{sc['id']}:{m}" for m in sc["expect"] if norm_ws(ctx["book"].fill(m)) not in text]
    return not bad, "every scene's stored output shows its markers" + (f": missing {bad}" if bad else "")


@selftest_case
def t_presenter_fallback(ctx):
    P = Presenter(ctx["book"])

    def boom(_):
        raise RuntimeError("stack down")
    P.act_card = boom
    r = P.run(SCENE_BY_ID["D2"])
    ok = r["source"] == "fallback" and r["text"].startswith("[stored output") and \
        norm_ws(ctx["book"].fill("{card:DS07:next_step}")) in norm_ws(r["text"])
    return ok, "a failing live call shows the labelled stored output, no traceback"


@selftest_case
def t_stale_fact(ctx):
    book = ctx["book"]
    stored = copy.deepcopy(book.facts)
    stored["F-HR-A"]["text"] = "12/18"
    rows = book.verify(stored)
    return [r["fact"] for r in rows if not r["ok"]] == ["F-HR-A"], "verify flags exactly the fact that changed"


def run_selftests(ctx, verbose=True):
    rows = []
    for fn in SELFTESTS:
        try:
            ok, detail = fn(ctx)
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        rows.append({"test": fn.__name__, "ok": bool(ok), "detail": detail})
        if verbose:
            print(f"  {'PASS' if ok else 'FAIL'} {fn.__name__}: {detail}")
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# 9) Build
# ---------------------------------------------------------------------------------------------------------------------
def static_parts(root, overrides=None, scan=True):
    """Facts, impact model and diagrams: everything except the live rehearsal."""
    book = FactBook(root)
    book.add_live("F-PILOT-W", "pilot length in weeks (proposal)", PILOT["weeks"], PILOT["weeks"], "PILOT (proposal)")
    impact = ImpactModel(book, overrides).run()
    diagrams, repo_info = {}, {}
    if scan:
        d62 = day62()
        repo = scan_repo(root)
        arch, runtime = d62.architecture(repo), d62.runtime_view(repo)
        days = sorted({m["day"] for m in repo.modules})
        book.add_live("F-MODULES", "Python modules in Days 1-65", len(repo.modules), len(repo.modules),
                      "Day 62 Repo scan (by path)")
        book.add_live("F-LINES", "lines of Python code (Days 1-65)", sum(m["code_lines"] for m in repo.modules),
                      f"{sum(m['code_lines'] for m in repo.modules):,}", "Day 62 Repo scan")
        book.add_live("F-EDGES", "load-by-path and artefact dependencies", len(repo.edges), len(repo.edges),
                      "Day 62 Repo scan")
        book.add_live("F-DAYS", "days with code", len(days), len(days), "Day 62 Repo scan")
        book.add_live("F-LAYERS", "architecture layers", len(arch["layers"]), len(arch["layers"]), "Day 62 LAYERS")
        for fn, args in ((pipeline_diagram, (repo, d62, book.docs["d65"])), (modules_diagram, (repo, arch, d62)),
                         (architecture_diagram, (runtime, book.docs["d59"], book.docs["d65"])),
                         (demo_flow_diagram, (book,))):
            D, checks = fn(*args)
            diagrams[D.id] = D.to_dict(checks)
        repo_info = {"modules": len(repo.modules), "artefacts": len(repo.artefacts), "edges": len(repo.edges),
                     "days": [days[0], days[-1]], "parse_errors": repo.parse_errors,
                     "critical_path": arch["graph"]["critical_path"], "acyclic": arch["graph"]["acyclic"]}
    return book, impact, diagrams, repo_info


def build(path=None, write=True, verbose=True, cold=True):
    t_start = time.perf_counter()
    say = (lambda m: print("  " + m, flush=True)) if verbose else (lambda m: None)
    root = find_root()
    book, impact, diagrams, repo_info = static_parts(root)
    say(f"facts: {len(book.facts)} from {len(SOURCES)} artefacts; scan: {repo_info['modules']} modules; "
        f"diagrams: {len(diagrams)}")
    say("presenter: loading release 1.2.0-rc1 once and warming the scenes ...")
    P = Presenter(book, verbose=verbose).setup()
    reh = rehearse(P, book)
    drill = failure_drill(P, book)
    restored = P.close()
    live = [r for r in reh if r["source"] != "-"]
    say(f"rehearsal: {sum(r['ok'] for r in live)}/{len(live)} scenes live with every marker; "
        f"drill {sum(d['ok'] for d in drill)}/{len(drill)}; release restored {restored}")
    cold_run = time_cold_cli(root) if cold else None
    if cold_run:
        say(f"cold CLI: {cold_run['command']} took {cold_run['seconds']} s")
    scene_max = max(r["compute_s"] for r in live)
    book.add_live("F-SCENE-MAX", "slowest live scene in presenter mode (s)", scene_max, f"{max(1, math.ceil(scene_max))}",
                  "rehearsal on the live release")
    book.add_live("F-LOAD-S", "one-time release load in presenter mode (s)", P.load_s, f"{P.load_s:.0f}", "rehearsal")
    book.add_live("F-COLD-S", "a fresh CLI process per command (s)", cold_run["seconds"] if cold_run else None,
                  f"{cold_run['seconds']:.0f}" if cold_run else "20+", "time_cold_cli (subprocess)")
    book.add_live("F-REH", "scenes rehearsed live with every marker", sum(r["ok"] for r in live),
                  f"{sum(r['ok'] for r in live)}/{len(live)}", "rehearse()")
    deck = render_deck(book)
    script = render_script(book, reh)
    lint_rows = lint(book, reh)
    ctx = {"book": book, "diagrams": diagrams}
    selftests = run_selftests(ctx, verbose=verbose)
    fallback = {sc["id"]: fallback_text(book, sc) for sc in SCENES if sc["action"][0] not in ("none", "setup")}
    verify_rows = book.verify(book.facts)
    unused = sorted(set(book.facts) - {k for k in book.used})
    out = {
        "schema": SPEC_ID, "version": VERSION, "as_of": AS_OF, "release": book.docs["d65"]["release"],
        "generated_by": "demo_presentation_kit.py",
        "builds_on": {"day65_module": "/".join(DAY65), "day62_module": "/".join(DAY62),
                      "artefacts": book.meta, "presenter": PRESENTER},
        "summary": {
            "slides": len(deck), "talk_seconds": script["talk_seconds"], "slot_minutes": script["slot_minutes"],
            "facts": len(book.facts), "facts_from_artefacts": sum(f["source"]["kind"] == "artefact" for f in book.facts.values()),
            "facts_verified": f"{sum(r['ok'] for r in verify_rows)}/{len(verify_rows)}",
            "lint": f"{sum(r['ok'] for r in lint_rows)}/{len(lint_rows)}",
            "diagrams": len(diagrams),
            "diagram_checks": f"{sum(c['ok'] for d in diagrams.values() for c in d['checks'])}/"
                              f"{sum(len(d['checks']) for d in diagrams.values())}",
            "scenes": len(SCENES), "rehearsal": book.facts["F-REH"]["text"],
            "live_equals_stored": f"{sum(bool(r['live_equals_stored']) for r in live)}/{len(live)}",
            "failure_drill": f"{sum(d['ok'] for d in drill)}/{len(drill)}",
            "presenter_load_s": P.load_s, "presenter_warm_s": P.warm_s, "scene_max_s": scene_max,
            "cold_cli_s": cold_run["seconds"] if cold_run else None, "release_restored": restored,
            "qa": len(QA), "impact_hours_saved_month": book.facts["F-IMP-HRS"]["text"],
            "impact_range_p10_p90": f"{book.facts['F-IMP-HRS-P10']['text']}-{book.facts['F-IMP-HRS-P90']['text']}",
            "impact_net_lakh_month": book.facts["F-IMP-NET"]["text"],
            "selftests": f"{sum(r['ok'] for r in selftests)}/{len(selftests)}"},
        "deliverables": {"presentation_deck": "presentation_deck: 15 slides with notes, facts, lint, impact model",
                         "flowcharts_diagrams": "flowcharts_diagrams: pipeline, modules, architecture, demo flow "
                                                "(nodes, edges, checks, Mermaid)",
                         "demo_script": "demo_script: run of show, scenes, rehearsal, failure drill, Q&A, fallback"},
        "presentation_deck": {"rules": DECK_RULES, "topics": TOPICS, "visuals": VISUALS, "slides": deck,
                              "facts": book.table(), "facts_unused": unused, "lint": lint_rows,
                              "impact_model": impact},
        "flowcharts_diagrams": {"diagrams": diagrams, "repo_scan": repo_info},
        "demo_script": dict(script, rehearsal=[{k: v for k, v in r.items() if k != "output"} for r in reh],
                            outputs={r["scene"]: r["output"] for r in reh if r.get("output")},
                            failure_drill=drill, cold_cli=cold_run, fallback=fallback,
                            presenter={"load_s": P.load_s, "warm_s": P.warm_s, "scene_max_s": scene_max,
                                       "release_restored": restored}),
        "selftest": selftests,
        "build_seconds": round(time.perf_counter() - t_start, 1),
    }
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_66"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False, default=str)
        say(f"wrote {path} ({os.path.getsize(path) // 1024} KB) in {out['build_seconds']} s")
    return out


def load_built():
    path = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_66"), OUT_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def print_slide(s, facts):
    print(f"{s['id']}  {s['title']}  [{s['layout']}, {s['seconds']} s, visual {s['visual']}]")
    print(wrap(s["headline"], 100, "  # "))
    for b in s["body"]:
        print(wrap(b, 100, "  - "))
    for t in s["tiles"]:
        print(f"  [{t['value']}] {t['label']}")
    if s["footnote"]:
        print(wrap(s["footnote"], 100, "  * "))
    if facts is not None:
        print("  notes:")
        print(wrap(s["notes"], 100, "    "))
        for fid in s["facts"]:
            f = facts.get(fid)
            if f:
                src = f["source"]
                where = f"{src['file']} :: {src['path']}" if src["kind"] == "artefact" else src["computed_by"]
                print(f"    {fid:<14} {f['text']:<14} {where}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Day 66 demo presentation kit: deck, diagrams, demo script")
    ap.add_argument("--deck", action="store_true")
    ap.add_argument("--slide", metavar="ID")
    ap.add_argument("--facts", action="store_true")
    ap.add_argument("--script", action="store_true")
    ap.add_argument("--present", action="store_true")
    ap.add_argument("--auto", action="store_true", help="with --present: run every scene without waiting")
    ap.add_argument("--impact", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="A-xx=VALUE")
    ap.add_argument("--diagrams", nargs="?", const="all", metavar="NAME")
    ap.add_argument("--export", metavar="DIR")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-cold", action="store_true", help="skip timing the plain CLI (saves ~20 s)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.doctor:
            rows = doctor()
            for r in rows:
                print(f"  {'OK  ' if r['ok'] else 'WARN'} {r['check']}: {r['detail']}")
            return 0 if all(r["ok"] for r in rows if r["check"] != "Day 66 build present") else 1
        if a.selftest:
            root = find_root()
            book, _imp, diagrams, _ = static_parts(root)
            rows = run_selftests({"book": book, "diagrams": diagrams})
            print(f"{sum(r['ok'] for r in rows)}/{len(rows)} self-tests passed")
            return 0 if all(r["ok"] for r in rows) else 1
        if a.impact:
            over = {}
            for s in a.set:
                k, _, v = s.partition("=")
                if k not in A_BY_ID:
                    print(f"unknown assumption {k}; use A-01..A-{len(ASSUMPTIONS):02d}")
                    return 1
                over[k] = float(v)
            book = FactBook(find_root())
            m = ImpactModel(book, over).run()
            for x in m["assumptions"]:
                print(f"  {x['id']} {x['label']:<54} {x['base']:>8} {x['unit']:<12} ({x['low']}-{x['high']})")
            b = m["base"]
            print(f"\n  per 100 applications: {b['manual_hours_per_100']:.1f} h by hand -> {b['ai_hours_per_100']:.1f} h "
                  f"with the AI ({100 * b['pct_less']:.0f}% less)")
            print(f"  per month: {b['hours_saved_month']:,.0f} h saved, net saving INR {lakh(b['net_saving_month']):.2f} "
                  f"lakh; shortlist {b['days_manual']:.0f} -> {b['days_ai']:.0f} days; "
                  f"break-even AI cost INR {b['break_even_ai_cost']:,.0f}/application")
            mc = m["monte_carlo"]
            print(f"  Monte Carlo ({mc['draws']}): hours P10/P50/P90 "
                  f"{mc['hours_saved_month']['p10']:,.0f} / {mc['hours_saved_month']['p50']:,.0f} / "
                  f"{mc['hours_saved_month']['p90']:,.0f}; positive in {100 * mc['share_positive']:.1f}%")
            for r in m["tornado"]["rows"][:6]:
                print(f"  swing {r['id']} {r['label'][:44]:<44} INR {lakh(r['at_low']):5.2f} .. {lakh(r['at_high']):5.2f} lakh")
            print("  " + m["caveat"])
            return 0
        if a.present:
            book = FactBook(find_root())
            book.add_live("F-PILOT-W", "pilot weeks", PILOT["weeks"], PILOT["weeks"], "PILOT")
            ImpactModel(book).run()
            P = Presenter(book, verbose=True)
            print("loading release 1.2.0-rc1 once (keep this window open) ...")
            P.setup()
            print(f"ready: loaded in {P.load_s} s, scenes warmed in {P.warm_s} s")
            for sc in SCENES[1:]:
                print("\n" + "=" * 100 + f"\n{sc['id']}  {sc['title']}   (budget {sc['budget_s']} s)")
                if sc["says"]:
                    print(wrap("SAY: " + book.fill(sc["says"]), 100))
                if sc["action"][0] == "none":
                    print(sc["do"])
                    continue
                key = "" if a.auto else input("[Enter] run   [f] stored output   [s] skip   [q] quit > ").strip().lower()
                if key == "q":
                    break
                if key == "s":
                    continue
                if key == "f":
                    print("[stored output of the Day 65 build]\n" + fallback_text(book, sc))
                    continue
                r = P.run(sc)
                print(r["text"])
                print(f"--- {r['source']}, {r['seconds']:.2f} s")
            print(f"\nrelease restored: {P.close()}")
            return 0
        if a.verify:
            built = load_built()
            if not built:
                print("run the full build first: python demo_presentation_kit.py")
                return 1
            book = FactBook(find_root())
            facts = {f["id"]: f for f in built["presentation_deck"]["facts"]}
            rows = book.verify(facts)
            for r in rows:
                if not r["ok"]:
                    print(f"  STALE {r['fact']}: deck says {r['stored']}, source now {r['now']} ({r['why']})")
            rebuilt = sorted({book.meta[k]["file"] for k in SOURCES
                              if built["builds_on"]["artefacts"][k]["sha256"] != book.meta[k]["sha256"]})
            print(f"{sum(r['ok'] for r in rows)}/{len(rows)} artefact facts still true; "
                  f"sources rebuilt since the deck: {rebuilt or 'none'}")
            return 0 if all(r["ok"] for r in rows) else 1
        if a.deck or a.slide or a.facts or a.script or a.diagrams or a.export:
            built = load_built()
            if not built:
                print("run the full build first: python demo_presentation_kit.py")
                return 1
            facts = {f["id"]: f for f in built["presentation_deck"]["facts"]}
            if a.deck:
                for s in built["presentation_deck"]["slides"]:
                    print_slide(s, None)
                    print()
                print(f"{len(built['presentation_deck']['slides'])} slides, "
                      f"{built['summary']['talk_seconds'] // 60} min {built['summary']['talk_seconds'] % 60} s; "
                      f"lint {built['summary']['lint']}")
            if a.slide:
                s = next((x for x in built["presentation_deck"]["slides"] if x["id"] == a.slide.upper()), None)
                if not s:
                    print(f"unknown slide {a.slide}; use S01-S{len(DECK):02d}")
                    return 1
                print_slide(s, facts)
            if a.facts:
                for f in built["presentation_deck"]["facts"]:
                    src = f["source"]
                    where = f"{src['file']} :: {src['path']}" if src["kind"] == "artefact" else "live: " + src["computed_by"]
                    print(f"  {f['id']:<14} {f['text']:<16} {f['label'][:48]:<48} {where}")
            if a.script:
                sc = built["demo_script"]
                for r in sc["run_of_show"]:
                    print(f"  {r['at']}  {r['item']:<5} {r['what']:<34} {r['seconds']:>4} s  {r['mode']}")
                for s in sc["scenes"]:
                    print(f"\n{s['id']} {s['title']}  (at {s['at'] or 'setup'}, {s['budget_s']} s)")
                    print(wrap("DO:  " + s["do"], 100))
                    if s["says"]:
                        print(wrap("SAY: " + s["says"], 100))
                    if s["screen_must_show"]:
                        print(wrap("SHOWS: " + " | ".join(s["screen_must_show"]), 100))
                    if s["recovery"]:
                        print(wrap("IF IT FAILS: " + s["recovery"], 100))
                print()
                for q in sc["qa"]:
                    print(wrap(f"{q['id']} {q['q']}", 100))
                    print(wrap(q["a"], 100, "      "))
            if a.diagrams:
                ds = built["flowcharts_diagrams"]["diagrams"]
                names = list(ds) if a.diagrams == "all" else [a.diagrams]
                for n in names:
                    if n not in ds:
                        print(f"unknown diagram {n}; use {', '.join(ds)}")
                        return 1
                    print(ds[n]["mermaid"] + "\n")
            if a.export:
                written = export(built, a.export)
                print(f"wrote {a.export}: {', '.join(written)}")
            return 0
        out = build(path=a.out, verbose=True, cold=not a.no_cold)
        s = out["summary"]
        ok = s["lint"].split("/")[0] == s["lint"].split("/")[1] and s["selftests"].split("/")[0] == s["selftests"].split("/")[1]
        return 0 if ok else 1
    except SetupError as e:
        print(f"setup error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
