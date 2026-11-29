"""
Day 67 - Mock Demo Day
======================
Zecpath AI Recruitment Platform. Day 66 prepared the demo of release zecpath-ai 1.2.0-rc1: a 15-slide deck whose
numbers all come from built artefacts, four diagrams, and a demo script with live scenes D0-D6. Day 67 practises that
presentation before the real audience sees it: a mock demo session on the live release, a simulated stakeholder Q&A,
an audit of where the explanation is weak, a revised deck (v1.1) with clearer words and a re-timed flow, and the
final go / no-go for demo day.

Nothing upstream is edited. Day 66 (demo_presentation_kit.py -> Day 65 -> Days 8-64) is loaded by path; its deck,
scenes and Q&A bank are read as data, and its linter, renderer, presenter, rehearsal and failure drill are reused on
the revised deck by swapping those tables in memory for the length of one call. Day 55/58/62/66 JSON artefacts are
read with json only.

What is real and what is modelled:
  real     the release runs every demo scene live and its output is checked; every number is read from a built
           artefact; speaking time is measured by synthesising each text with the Windows speech engine and reading
           the length of the WAV file (estimated from word counts where that engine is missing)
  modelled the presenter's delivery around that speech (pace, asides, slide changes, interruptions: T-01..T-10),
           the stakeholders and their 28 questions (written before the revised answers), and the answer rubric

One file covers the three Day 67 deliverables:

  1) Demo feedback report  -> MockSession (the Day 66 run of show on the live release: measured narration +
       delivery model, per-slide timeline, Monte Carlo of 4,000 sessions), stakeholder Q&A simulation (7 roles,
       28 questions with a paraphrase each, TF-IDF answer retrieval, rubric: coverage / evidence / directness /
       clarity / brevity, honesty cap), ExplanationAudit (jargon without a plain gloss, number overload, long
       sentences, reading ease, stage directions, hedges) and the weak-area list W-01.. with severity and fix
  2) Improved presentation -> deck v1.1 (REVISIONS of notes, bodies, tiles; scene lines; Q&A bank Q-01..Q-30 with
       answer-first wording and stated limits; backup slides B01-B04), re-timing from the mock session (each budget
       = P80 of the modelled time, a reserve, Q&A slot rebalanced), checkpoints and a cut plan evaluated by
       simulation, Day 66 linter L1-L9 on v1.1, before/after comparison
  3) Final demo readiness  -> gates DR-01..DR-14, scorecard (clarity, evidence, timing, Q&A, confidence, honesty,
       live demo), go / no-go, day-of checklist, contingencies, presenter cue card, observer feedback form and
       intake (--feedback FILE), practice drill (--practice), export of the presenter pack

Usage
-----
  python mock_demo_day.py                      # full build -> demo_feedback_readiness.json (~1-2 min)
  python mock_demo_day.py --session            # mock session timeline, v1.0 and v1.1 (from the build)
  python mock_demo_day.py --qa [CTO]           # stakeholder Q&A results, all roles or one
  python mock_demo_day.py --weak               # weak areas found in the mock session and their status
  python mock_demo_day.py --compare            # v1.0 vs v1.1 metrics
  python mock_demo_day.py --timing             # v1.1 run of show, checkpoints and cut plan
  python mock_demo_day.py --readiness          # readiness gates and the decision
  python mock_demo_day.py --cuecard            # the numbers to know by heart
  python mock_demo_day.py --ask "Who maintains this after you leave?"   # answer from the v1.1 bank, graded
  python mock_demo_day.py --practice 5         # practice drill: random stakeholder questions (--auto: no waiting)
  python mock_demo_day.py --export DIR [--narrate]   # deck_v11.md, demo_script_v11.md, qa_cards.md, cue_card.txt,
                                               # feedback_form.json, fallback/ (and narration WAVs with --narrate)
  python mock_demo_day.py --feedback FILE      # full build that also reads human observers' feedback forms
  python mock_demo_day.py --no-narration       # estimate speaking time from word counts (no speech engine)
  python mock_demo_day.py --doctor
  python mock_demo_day.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import collections
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import wave

VERSION = "1.0.0"
SPEC_ID = "zecpath/mock-demo-day/1.0"
OUT_FILE = "demo_feedback_readiness.json"
AS_OF = "2026-10-27"
DAY66 = ("ai_platform", "demo_presentation_kit.py")
EXTRA_SOURCES = {     # read with json only, like the Day 66 sources
    "d66": ("data", "ai_platform_data", "day_66", "zecpath_demo_presentation.json"),
    "d55": ("data", "ai_platform_data", "day_55", "ai_governance_framework.json"),
    "d58": ("data", "ai_platform_data", "day_58", "ai_roadmap_innovation_proposal.json"),
}
SLOT_S = 25 * 60             # the demo slot: talk + demo + questions
RESERVE_S = 60               # v1.1 keeps this much of the talk budget unplanned
LATE_TOL_S = 30              # a checkpoint counts as late after this many seconds
QUESTION_S = 8               # a stakeholder asking one question
ANSWER_LIMIT_S = 40          # a spoken answer should fit in this
MC_RUNS, MC_SEED = 4000, 6707
JITTER_SD = 0.08             # slide-to-slide variation of the presenter's pace
SAPI_RATE = -1               # Windows speech engine rate: about 146 words a minute, close to Day 66's 140
DEMO_SLIDE = "S08"


class SetupError(RuntimeError):
    pass


def sha16(data):
    if not isinstance(data, (bytes, bytearray)):
        data = str(data).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


def ceil5(x):
    return int(5 * math.ceil(x / 5.0))


def mmss(s):
    s = int(round(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def q_at(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


# ---------------------------------------------------------------------------------------------------------------------
# 0) Loading (by path, never edited)
# ---------------------------------------------------------------------------------------------------------------------
def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY66)):
            return c
    raise SetupError("Day 66 demo_presentation_kit.py not found (expected under 'ai_platform/')")


_MOD = {}


def load_by_path(key, parts):
    if key not in _MOD:
        path = os.path.join(find_root(), *parts)
        if not os.path.isfile(path):
            raise SetupError(f"{'/'.join(parts)} not found")
        spec = importlib.util.spec_from_file_location(f"zecpath67_{key}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _MOD[key] = mod
    return _MOD[key]


def day66():
    return load_by_path("day66", DAY66)


@contextlib.contextmanager
def patched(mod, **attrs):
    """Set module globals for the length of one call and put the originals back (Day 45 pattern)."""
    saved = {k: getattr(mod, k) for k in attrs}
    for k, v in attrs.items():
        setattr(mod, k, v)
    try:
        yield mod
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)


def flesch(text):
    """Day 64's Flesch reading ease (the measure behind Day 65's 69.1 -> 83.8), loaded through Day 65."""
    return day66().day65().day64().flesch(text)


# ---------------------------------------------------------------------------------------------------------------------
# 1) Fact book: Day 66's facts plus the ones the new answers need
# ---------------------------------------------------------------------------------------------------------------------
EXTRA_FORMATS = {
    "alt_n": lambda v: str(sum(1 for p in v.values() if not p.get("required") and p.get("alternative"))),
}
EXTRA_FACTS = [   # id, what it is, source, JSON path, format (Day 66 FactBook conventions)
    ("F-COLD-S", "a fresh CLI process per command (s), timed by the Day 66 build", "d66",
     "demo_script.cold_cli.seconds", "int"),
    ("F-HUMAN-CONF", "decisions a person confirmed in the Day 55 governance run", "d55",
     "governance.kpis.decisions_with_human_confirmation", "raw"),
    ("F-OVERRIDE", "share of AI outcomes a reviewer changed (Day 55 run)", "d55", "governance.kpis.override_rate", "pct0"),
    ("F-CONTROLS", "governance controls passing (Day 55)", "d55", "governance.kpis.controls_passing", "raw"),
    ("F-AIR", "adverse impact ratio in the simulated population (Day 54, checked by Day 55)", "d55",
     "governance.kpis.adverse_impact_ratio_day54", "f2"),
    ("F-CONSENT-ALT", "optional consent purposes that offer an alternative (Day 55)", "d55", "compliance_design.purposes",
     "alt_n"),
    ("F-RET-VIDEO", "days raw interview video is kept after scoring (RT-02)", "d55",
     "governance.retention_schedule.RT-02.days", "int"),
    ("F-RET-TRANS", "days transcripts are kept after the decision (RT-04)", "d55",
     "governance.retention_schedule.RT-04.days", "int"),
    ("F-RET-DEC", "days before decision records are anonymised (RT-06)", "d55",
     "governance.retention_schedule.RT-06.days", "int"),
    ("F-DSAR-SLA", "days to answer a candidate's data request (Day 55)", "d55", "governance.rights_requests[0].sla_days",
     "int"),
    ("F-BLOCKED", "proposed features blocked by the legal gate (Day 58)", "d58", "summary.blocked", "int"),
    ("F-ROADMAP-W", "roadmap length in weeks (Day 58)", "d58", "summary.roadmap_weeks", "int"),
    ("F-CLAIMS", "handbook claims checked against the code (Day 62)", "d62", "summary.claims", "raw"),
    ("F-KNOWN", "known issues listed in the handbook (Day 62)", "d62", "summary.known_issues", "int"),
]


def make_book(root, scan=True):
    """Day 66 static parts (facts, impact model, diagrams) plus the extra sources and facts."""
    d66 = day66()
    d66.FORMATS.update(EXTRA_FORMATS)
    book, impact, diagrams, repo_info = d66.static_parts(root, scan=scan)
    book.add_live("F-PILOT-W", "pilot length in weeks (proposal)", d66.PILOT["weeks"], d66.PILOT["weeks"], "PILOT (proposal)")
    for key, parts in EXTRA_SOURCES.items():
        path = os.path.join(root, *parts)
        if not os.path.isfile(path):
            raise SetupError(f"{'/'.join(parts)} not found: build that day first")
        with open(path, "rb") as f:
            raw = f.read()
        book.docs[key] = json.loads(raw.decode("utf-8"))
        book.meta[key] = {"file": "/".join(parts), "sha256": sha16(raw), "bytes": len(raw),
                          "schema": book.docs[key].get("schema"), "as_of": book.docs[key].get("as_of")}
    for spec in EXTRA_FACTS:
        book.add_artefact(*spec)
    top = impact["tornado"]["rows"][0]
    book.add_live("F-IMP-TOP", "assumption with the largest swing in the net saving", top["id"],
                  top["label"][0].lower() + top["label"][1:], "ImpactModel.tornado (Day 66)")
    stored = {f["id"]: f for f in book.docs["d66"]["presentation_deck"]["facts"]}
    for fid in ("F-SCENE-MAX", "F-LOAD-S", "F-REH"):     # replaced by the live rehearsal in build()
        if fid in stored and fid not in book.facts:
            book.add_live(fid, stored[fid]["label"], stored[fid]["value"], stored[fid]["text"], "stored Day 66 build")
    return book, impact, diagrams, repo_info


def verify_facts(book, stored):
    d66 = day66()
    with patched(d66, FACTS=d66.FACTS + EXTRA_FACTS):
        return book.verify(stored)


# ---------------------------------------------------------------------------------------------------------------------
# 2) Text checks: what an audience hears and reads
# ---------------------------------------------------------------------------------------------------------------------
TERMS = [   # term, pattern, plain gloss that must appear in the same sentence (None: never fine for this audience)
    ("kappa", r"\bkappa\b", r"chance|luck"),
    ("hold-out", r"\bhold-out\b", None),
    ("cohort", r"\bcohorts?\b", r"\bgroup\b"),
    ("p95", r"\bp95\b", r"slowest|nearly every|even at peak"),
    ("replica-hours", r"\breplica", r"\bserver"),
    ("idempotency", r"idempoten", r"twice|duplicate"),
    ("schema checks", r"\bschemas?\b", r"malformed|shape"),
    ("hash-chained log", r"hash-chain", r"sealed|later edit"),
    ("load-by-path", r"load-by-path", r"without changing"),
    ("rule code", r"\bR\d{1,2}\b", None),
    ("gate code", r"\bRG-\d+\b", None),
    ("Monte Carlo", r"Monte Carlo", r"simulat"),
    ("P10 / P90", r"\bP[19]0\b", r"\brange\b"),
    ("webhooks", r"webhooks?", r"notif"),
    ("false pages", r"false pages?", r"alarm|on-call"),
    ("OpenAPI", r"OpenAPI", r"documented"),
    ("PII", r"\bPII\b", r"personal"),
    ("Flesch", r"\bFlesch\b", r"reading"),
    ("ASR", r"\bASR\b", r"speech"),
]
CASED_TERMS = {"rule code", "gate code", "P10 / P90", "PII", "ASR"}
CLAIMS = [   # wording the artefacts contradict: id, sentence pattern, fact whose number is in the sentence, test, why
    ("CL-1", r"hold-out|never saw|unseen|never used", "F-HOLDOUT",
     lambda docs: "Day 56" in docs["d65"]["production_system"]["hr_calibration"]["calibration_set"],
     "the Day 56 group is where the HR lines were fitted (Day 65 hr_calibration.calibration_set), so it is no "
     "hold-out; the never-fitted test set is the Day 63 candidates"),
]
HEDGES = re.compile(r"(?i)\b(i think|i guess|i believe|maybe|perhaps|probably|kind of|sort of|hopefully|basically|"
                    r"somewhat|might)\b")
LIMIT_RX = re.compile(r"(?i)\b(not yet|not done|still|for only|simulated|a model|assumptions?|pilot|needs?|to do|"
                      r"weak spot|legal review|cannot promise|not sure)\b")
STAGE_RX = re.compile(r"(?i)presenter mode|switch to the terminal|demo script|\bcommand\b|\bCLI\b")
DIRECT_RX = re.compile(r"(?i)^\s*(yes|no|not|it cannot|never|fair question)\b")
LONG_WORDS = 30
OVERLOAD_PER_SENTENCE = 4
OVERLOAD_PER_100W = 8.0


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹\"'])", (text or "").strip()) if s.strip()]


def numbers(text):
    """Numbers the listener has to hold: tokens with a digit and no letters (DS07, p95, v2, 1.2.0-rc1 are names)."""
    out = []
    for tok in re.findall(r"[^\s;:()→·]+", text or ""):
        tok = tok.strip(".,!?")
        if re.search(r"\d", tok) and not re.search(r"[A-Za-z]", tok):
            out.append(tok)
    return out


def jargon(text):
    """(term, explained) for every term met; explained means its plain gloss is in the same sentence."""
    out = []
    for s in sentences(text) or [text or ""]:
        for term, pat, gloss in TERMS:
            if re.search(pat, s, 0 if term in CASED_TERMS else re.I):
                out.append((term, bool(gloss and re.search(gloss, s, re.I))))
    return out


def text_metrics(text):
    d66 = day66()
    sents = sentences(text)
    lens = [d66.words(s) for s in sents] or [0]
    nums = [len(numbers(s)) for s in sents] or [0]
    w = d66.words(text)
    jar = jargon(text)
    return {"words": w, "sentences": len(sents), "flesch": flesch(text) if w else None,
            "max_sentence": max(lens), "long_sentences": sum(n > LONG_WORDS for n in lens),
            "numbers": sum(nums), "max_numbers_sentence": max(nums),
            "numbers_per_100w": round(100.0 * sum(nums) / w, 1) if w else 0.0,
            "jargon": sorted({t for t, ok in jar if not ok}), "jargon_explained": sorted({t for t, ok in jar if ok}),
            "hedges": [h.lower() for h in HEDGES.findall(text or "")], "stage_direction": bool(STAGE_RX.search(text or ""))}


# ---------------------------------------------------------------------------------------------------------------------
# 3) Narrator: how long a text takes to say
# ---------------------------------------------------------------------------------------------------------------------
SPEECH_SUBS = [(re.compile(r"(\d)\s*/\s*(\d)"), r"\1 of \2"), (re.compile("₹"), "rupees "), (re.compile("→"), " to "),
               (re.compile("·"), ", "), (re.compile(r"\s+"), " ")]
PS_SCRIPT = """param([string]$Jobs, [int]$Rate)
Add-Type -AssemblyName System.Speech
$list = Get-Content -Raw -Encoding UTF8 $Jobs | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = $Rate
foreach ($j in $list) { $s.SetOutputToWaveFile($j.wav); $s.Speak($j.text) }
$s.SetOutputToNull()
$s.Dispose()
"""


def speakable(text):
    for rx, rep in SPEECH_SUBS:
        text = rx.sub(rep, text)
    return text.strip()


class Narrator:
    """Synthesises each text with the Windows speech engine (System.Speech, rate -1) and reads the WAV length, so
    numbers that take long to say and the pauses at punctuation are counted. Elsewhere, or if synthesis fails, it
    estimates: words at Day 66's pace plus a short pause per sentence."""

    def __init__(self, enabled=True, keep_dir=None):
        self.enabled = bool(enabled and os.name == "nt" and shutil.which("powershell"))
        self.keep_dir, self.cache, self.source, self.calls, self.synth_s = keep_dir, {}, None, 0, 0.0
        self.error = None

    @staticmethod
    def estimate(text):
        d66 = day66()
        return d66.words(text) / d66.WPM * 60 + 0.35 * max(1, len(sentences(text)))

    def measure(self, items):
        """items: {id: text} -> {id: seconds}; one PowerShell process per call for the texts not seen before."""
        todo = {sha16(speakable(t)): speakable(t) for t in items.values() if t and sha16(speakable(t)) not in self.cache}
        if todo and self.enabled:
            self._synth(todo)
        for k, t in todo.items():
            if k not in self.cache:
                self.cache[k] = {"s": round(self.estimate(t), 2), "source": "estimate"}
        out = {}
        for i, t in items.items():
            out[i] = self.cache[sha16(speakable(t))]["s"] if t else 0.0
        kinds = {v["source"] for v in self.cache.values()}
        self.source = "speech engine" if kinds == {"speech engine"} else "estimate" if kinds == {"estimate"} else "mixed"
        return out

    def _synth(self, todo):
        work = self.keep_dir or tempfile.mkdtemp(prefix="zecpath67_")
        os.makedirs(work, exist_ok=True)
        jobs = [{"wav": os.path.join(work, f"{k}.wav"), "text": t} for k, t in todo.items()]
        try:
            ps1, jj = os.path.join(work, "narrate.ps1"), os.path.join(work, "jobs.json")
            with open(ps1, "w", encoding="utf-8") as f:
                f.write(PS_SCRIPT)
            with open(jj, "w", encoding="utf-8") as f:
                json.dump(jobs, f, ensure_ascii=False)
            t0 = time.perf_counter()
            p = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1, "-Jobs", jj,
                                "-Rate", str(SAPI_RATE)], capture_output=True, text=True, timeout=900)
            self.synth_s += time.perf_counter() - t0
            self.calls += 1
            if p.returncode != 0:
                self.error = (p.stderr or p.stdout)[:200]
            for j, k in zip(jobs, todo):
                if os.path.isfile(j["wav"]):
                    with wave.open(j["wav"]) as w:
                        self.cache[k] = {"s": round(w.getnframes() / float(w.getframerate()), 2), "source": "speech engine"}
        except (OSError, subprocess.SubprocessError, wave.Error, EOFError) as e:
            self.error = f"{type(e).__name__}: {e}"[:200]
        finally:
            if not self.keep_dir:
                shutil.rmtree(work, ignore_errors=True)

    def info(self):
        n = len(self.cache)
        eng = [v for v in self.cache.values() if v["source"] == "speech engine"]
        return {"source": self.source, "texts": n, "by_speech_engine": len(eng), "engine": "Windows System.Speech",
                "rate": SAPI_RATE, "synthesis_s": round(self.synth_s, 1), "powershell_calls": self.calls,
                "error": self.error}


# ---------------------------------------------------------------------------------------------------------------------
# 4) Mock demo session: the run of show on the live release, measured speech + a delivery model
# ---------------------------------------------------------------------------------------------------------------------
DELIVERY = [   # id, key, label, low, base, high, unit
    ("T-01", "pace", "Presenter's speaking time relative to the narration (above 1 = slower)", 0.90, 1.00, 1.20, "x"),
    ("T-02", "adlib", "Words added beyond the notes (asides, repeats)", 1.00, 1.10, 1.30, "x"),
    ("T-03", "advance_s", "Advancing a slide and settling", 1.5, 2.5, 4.0, "s"),
    ("T-04", "switch_s", "Switching between deck and terminal (each way)", 4, 8, 15, "s"),
    ("T-05", "figure_s", "Walking the audience through a figure, diagram or tiles", 5, 10, 20, "s"),
    ("T-06", "scene_s", "Pressing Enter and letting the audience read a scene's output", 3, 6, 10, "s"),
    ("T-07", "interrupt_p", "Chance of a clarifying interruption on a slide", 0.0, 0.04, 0.10, "p"),
    ("T-08", "interrupt_s", "Length of one interruption", 15, 30, 60, "s"),
    ("T-09", "fail_p", "Chance that a live scene fails and the stored output is shown", 0.0, 0.02, 0.05, "p"),
    ("T-10", "fail_s", "Extra time to recover with the stored output", 8, 12, 20, "s"),
]
FIGURE_VISUALS = {"fig_problem", "fig_solution", "fig_pipeline", "fig_modules", "fig_architecture", "fig_demoflow",
                  "fig_results", "fig_card", "fig_impact", "tiles"}
CUTS = [   # the time-management plan of v1.1: applied only when a checkpoint is late
    {"id": "CUT-1", "checkpoint": "S05", "slide": "S05", "speech_factor": 0.35, "drop_figure": True,
     "what": "S05 AI modules: say the headline sentence, skip the walk-through"},
    {"id": "CUT-2", "checkpoint": "S08", "scene": "D4", "mention_s": 5,
     "what": "Skip scene D4 (shortlist); mention it in one sentence"},
    {"id": "CUT-3", "checkpoint": "S12", "slide": "S12", "speech_factor": 0.35,
     "what": "S12 scale: headline and tiles only, no spoken numbers"},
]


class MockSession:
    """The presenter goes through the deck in order; S08 holds the live scenes. Speech = measured narration x pace x
    asides; plus advancing, figure walk-throughs, terminal switches, pointing (Day 66 POINT_S), Enter-and-read,
    measured compute, and in the Monte Carlo random interruptions and live failures."""

    def __init__(self, version, book, narr, compute):
        d66 = day66()
        self.v, self.deck, self.scenes = version, version["deck"], version["scenes"]
        self.base = {k: b for _i, k, _l, _lo, b, _hi, _u in DELIVERY}
        texts = {s["id"]: book.fill(s["notes"]) for s in self.deck}
        texts.update({sc["id"]: book.fill(sc["says"]) for sc in self.scenes if sc["says"]})
        self.spoken = narr.measure(texts)
        self.words = {k: d66.words(t) for k, t in texts.items()}
        self.compute = dict(compute)
        self.point_s = d66.POINT_S
        start, self.plan_start = 0, {}
        for s in self.deck:
            self.plan_start[s["id"]] = start
            start += s["seconds"]
        self.plan_total = start

    def scene_parts(self, sc, a, rng=None, cuts=()):
        # the same random draws whatever is cut, so a run with the cut plan differs from one without only by the cuts
        jit = min(1.3, max(0.7, rng.gauss(1, JITTER_SD))) if rng else 1.0
        fail = bool(rng) and rng.random() < a["fail_p"]
        sp = self.spoken.get(sc["id"], 0.0) * a["pace"] * a["adlib"] * jit
        kind = sc["action"][0]
        if kind == "setup":
            return {}
        if kind == "none":
            return {"speech": sp}
        cut = next((c for c in CUTS if c["id"] in cuts and c.get("scene") == sc["id"]), None)
        if cut:
            return {"mention": cut["mention_s"]}
        parts = {"speech": sp, "point": self.point_s, "enter_read": a["scene_s"],
                 "compute": self.compute.get(sc["id"], 0.0)}
        if fail:
            parts["fallback"] = a["fail_s"]
        return parts

    def slide_parts(self, s, a, rng=None, cuts=(), scene_out=None):
        jit = min(1.3, max(0.7, rng.gauss(1, JITTER_SD))) if rng else 1.0
        sp = self.spoken.get(s["id"], 0.0) * a["pace"] * a["adlib"] * jit
        parts = {"advance": a["advance_s"], "speech": sp}
        cut = next((c for c in CUTS if c["id"] in cuts and c.get("slide") == s["id"]), None)
        if cut:
            parts["speech"] = sp * cut["speech_factor"]
        if s["visual"] in FIGURE_VISUALS and not (cut and cut.get("drop_figure")):
            parts["figure"] = a["figure_s"]
        if s["id"] == DEMO_SLIDE:
            parts["switch"] = 2 * a["switch_s"]
            parts["scenes"] = 0.0
            for sc in self.scenes:
                d_sc = sum(self.scene_parts(sc, a, rng, cuts).values())
                parts["scenes"] += d_sc
                if scene_out is not None and sc["action"][0] != "setup":
                    scene_out[sc["id"]].append(d_sc)
        if rng and rng.random() < a["interrupt_p"]:
            parts["interruption"] = a["interrupt_s"]
        return parts

    def timeline(self):
        """The mock session at the base values (no interruptions, no failures)."""
        rows, t = [], 0.0
        for s in self.deck:
            p = self.slide_parts(s, self.base)
            d = sum(p.values())
            row = {"item": s["id"], "title": s["title"], "start": round(t, 1), "planned_start": self.plan_start[s["id"]],
                   "seconds": round(d, 1), "budget": s["seconds"], "delta": round(d - s["seconds"], 1),
                   "spoken_s": round(self.spoken.get(s["id"], 0.0), 1), "words": self.words.get(s["id"], 0),
                   "parts": {k: round(v, 1) for k, v in p.items()}}
            if s["id"] == DEMO_SLIDE:
                row["scenes"] = []
                for sc in self.scenes:
                    sp = self.scene_parts(sc, self.base)
                    if sp:
                        row["scenes"].append({"scene": sc["id"], "title": sc["title"], "seconds": round(sum(sp.values()), 1),
                                              "budget": sc["budget_s"], "parts": {k: round(v, 1) for k, v in sp.items()}})
            rows.append(row)
            t += d
        return {"rows": rows, "total_s": round(t, 1), "planned_s": self.plan_total}

    def draw(self, rng):
        return {k: (rng.triangular(lo, hi, b) if lo != hi else b) for _i, k, _l, lo, b, hi, _u in DELIVERY}

    def allowance(self, talk_budget):
        """How far behind the plan a checkpoint may be: the tolerance plus its pro-rata share of the reserve."""
        reserve = max(0.0, talk_budget - self.plan_total)
        return {c["checkpoint"]: LATE_TOL_S + reserve * self.plan_start[c["checkpoint"]] / self.plan_total for c in CUTS}

    def monte_carlo(self, talk_budget, n=MC_RUNS, seed=MC_SEED, policy=False):
        rng = random.Random(seed)
        totals, per, scen, late, used = [], collections.defaultdict(list), collections.defaultdict(list), \
            collections.defaultdict(list), collections.Counter()
        cps = {c["checkpoint"]: c["id"] for c in CUTS}
        allow = self.allowance(talk_budget)
        for _ in range(n):
            a, t, cuts = self.draw(rng), 0.0, set()
            for s in self.deck:
                sid = s["id"]
                behind = t - self.plan_start[sid]
                if sid in cps:
                    late[sid].append(behind)
                    if policy and behind > allow[sid]:
                        cuts.add(cps[sid])
                d = sum(self.slide_parts(s, a, rng, cuts, scen).values())
                per[sid].append(d)
                t += d
            totals.append(t)
            used.update(cuts)
        slides = {}
        for s in self.deck:
            xs = per[s["id"]]
            slides[s["id"]] = {"p50": round(q_at(xs, .5), 1), "p80": round(q_at(xs, .8), 1), "budget": s["seconds"],
                               "p_over": round(sum(x > s["seconds"] for x in xs) / n, 3)}
        budget = {sc["id"]: sc["budget_s"] for sc in self.scenes}
        scenes = {k: {"p50": round(q_at(v, .5), 1), "p80": round(q_at(v, .8), 1), "budget": budget[k],
                      "p_over": round(sum(x > budget[k] for x in v) / n, 3)} for k, v in scen.items()}
        hist_edges = list(range(600, 1381, 30))
        return {"runs": n, "seed": seed, "policy": bool(policy), "talk_budget_s": talk_budget,
                "total": {"p10": round(q_at(totals, .1), 1), "p50": round(q_at(totals, .5), 1),
                          "p90": round(q_at(totals, .9), 1), "mean": round(statistics.fmean(totals), 1)},
                "p_overrun": round(sum(x > talk_budget for x in totals) / n, 3),
                "qa_left_s": {"p10": round(SLOT_S - q_at(totals, .9), 1), "p50": round(SLOT_S - q_at(totals, .5), 1)},
                "slides": slides, "scenes": scenes,
                "checkpoints": {k: {"p_late": round(sum(x > allow[k] for x in v) / n, 3), "allow_s": round(allow[k], 1),
                                    "p50_behind_s": round(q_at(v, .5), 1)} for k, v in late.items()},
                "cuts_used": {c["id"]: round(used[c["id"]] / n, 3) for c in CUTS},
                "histogram": {"edges": hist_edges,
                              "counts": [sum(lo <= x < lo + 30 for x in totals) for lo in hist_edges]}}


def retime(version, mc):
    """v1.1 plan: each slide and scene gets the median (P50) of its modelled time, rounded up to 5 s (never less than
    its notes at Day 66's pace, the demo slide never less than its scenes). Variation is covered once, by a shared
    reserve, instead of padding every slide; talk_budget() then sizes that reserve."""
    d66 = day66()
    v = copy.deepcopy(version)
    for sc in v["scenes"]:
        if sc["id"] in mc["scenes"]:
            sc["budget_s"] = ceil5(mc["scenes"][sc["id"]]["p50"])
    demo_floor = sum(sc["budget_s"] for sc in v["scenes"])
    rows = []
    for s in v["deck"]:
        floor = ceil5(d66.words(s["_filled_notes"]) / d66.WPM * 60)      # Day 66 lint L5: notes fit at 140 wpm
        new = max(ceil5(mc["slides"][s["id"]]["p50"]), floor)
        if s["id"] == DEMO_SLIDE:
            new = max(new, demo_floor)
        rows.append({"slide": s["id"], "title": s["title"], "old": s["seconds"], "new": new,
                     "p50": mc["slides"][s["id"]]["p50"], "p80": mc["slides"][s["id"]]["p80"]})
        s["seconds"] = new
    v["planned_s"] = sum(s["seconds"] for s in v["deck"])
    return v, rows


def talk_budget(session, limit, target=0.10):
    """The smallest talk budget, in 30-s steps from plan + reserve up to the Day 66 limit, that ends on time in at
    least 90% of mock sessions with the cut plan. Q&A gets the rest of the slot."""
    trace = []
    start = int(30 * math.ceil((session.plan_total + RESERVE_S) / 30.0))
    for t in range(start, max(start, limit) + 1, 30):
        mc = session.monte_carlo(t, policy=True)
        trace.append({"talk_budget_s": t, "p_overrun_with_cuts": mc["p_overrun"]})
        if mc["p_overrun"] <= target:
            return t, trace
    return max(start, limit), trace


# ---------------------------------------------------------------------------------------------------------------------
# 5) Stakeholder Q&A simulation
# ---------------------------------------------------------------------------------------------------------------------
STAKEHOLDERS = {   # id: role, what they care about, weight in the Q&A score
    "HM": {"role": "Hiring manager (engineering)", "cares": "quality of hires, agreement with the panel", "weight": 3},
    "TA": {"role": "Head of talent acquisition", "cares": "recruiter workload, candidate experience", "weight": 3},
    "CTO": {"role": "CTO / engineering lead", "cares": "scale, integration, data flows, maintenance", "weight": 2},
    "DPO": {"role": "Legal and data protection officer", "cares": "consent, retention, rights, regulation", "weight": 3},
    "CFO": {"role": "Finance controller", "cares": "cost, savings, how sure the numbers are", "weight": 2},
    "DEI": {"role": "Candidate experience and D&I lead", "cares": "fairness, accessibility, cheating", "weight": 2},
    "CEO": {"role": "Business sponsor", "cares": "trust, risk, timeline, the decision asked for", "weight": 3},
}
# Written before the v1.1 answers. needs = concepts the stakeholder must hear (regex, case-insensitive); kind yn =
# a yes/no question that deserves a yes or no first; limit = an honest answer has to state a limit.
QUESTIONS = [
    {"id": "HM-1", "who": "HM", "slide": "S11", "kind": "open", "limit": False,
     "q": "If the AI rejects a strong engineer, how would I even know?",
     "alt": "What stops it from quietly turning away a great developer?",
     "needs": [r"person|human|recruiter|reviewer|people", r"confirm", r"\bhold\b|near a line|borderline",
               r"\blog|audit|override"]},
    {"id": "HM-2", "who": "HM", "slide": "S09", "kind": "open", "limit": True,
     "q": "How often does it agree with what my interview panel would decide?",
     "alt": "Would its picks match the ones my panel would make?",
     "needs": [r"panel", r"\d+/\d+", r"technical|weak spot", r"simulated|test set|test candidates|pilot"]},
    {"id": "HM-3", "who": "HM", "slide": "S09", "kind": "open", "limit": False,
     "q": "Your kappa went to 0.72. What does that mean in plain words?",
     "alt": "Can you explain that agreement statistic without the maths?",
     "needs": [r"chance|luck", r"perfect|substantial", r"agree|same outcome"]},
    {"id": "HM-4", "who": "HM", "slide": "S03", "kind": "open", "limit": True,
     "q": "Does it work for roles outside engineering?",
     "alt": "Could we use it to hire for sales or customer support?",
     "needs": [r"\brole|job description", r"customer|data|support|sales", r"weight|bar|calibrat|question bank"]},
    {"id": "TA-1", "who": "TA", "slide": "S13", "kind": "open", "limit": False,
     "q": "What changes day to day for my recruiters?",
     "alt": "Will my team still have enough work to do?",
     "needs": [r"review|hold|confirm|decid", r"hours?|time", r"judg|accountab|decision"]},
    {"id": "TA-2", "who": "TA", "slide": "S10", "kind": "open", "limit": False,
     "q": "How long will my recruiters need to learn the tool?",
     "alt": "Is there a lot of training before recruiters can use it?",
     "needs": [r"plain|easy|reading", r"\bcodes?\b|jargon|formula|card", r"next step|owner|walkthrough|training|by when"]},
    {"id": "TA-3", "who": "TA", "slide": "S11", "kind": "open", "limit": False,
     "q": "How does a candidate know an AI is assessing them?",
     "alt": "Are applicants told about the AI before it scores them?",
     "needs": [r"notice|told|inform", r"consent", r"alternative|human", r"confirm"]},
    {"id": "TA-4", "who": "TA", "slide": "S14", "kind": "yn", "limit": True,
     "q": "Are the demo candidates real applicants?",
     "alt": "Were those candidates real people?",
     "needs": [r"\bno\b|simulated|written for|test profiles", r"panel", r"before", r"pilot"]},
    {"id": "CTO-1", "who": "CTO", "slide": "S12", "kind": "open", "limit": False,
     "q": "Will it hold up if we get ten thousand applications in a week?",
     "alt": "What happens to performance at high volume?",
     "needs": [r"a minute|per minute", r"\bms\b|millisecond", r"server|demand|autoscal|capacity|scale",
               r"bottleneck|review|people"]},
    {"id": "CTO-2", "who": "CTO", "slide": "S06", "kind": "open", "limit": False,
     "q": "How do we plug it into our existing ATS?",
     "alt": "What are the integration options with our current hiring software?",
     "needs": [r"\bAPI\b|endpoint", r"gateway|notification|webhook|event", r"console|card"]},
    {"id": "CTO-3", "who": "CTO", "slide": "S06", "kind": "yn", "limit": False,
     "q": "Does any candidate data go to ChatGPT or another outside AI service?",
     "alt": "Are you sending applicant information to third-party AI providers?",
     "needs": [r"\bno\b|own code|our own", r"speech|provider|plug-in", r"consent|retention"]},
    {"id": "CTO-4", "who": "CTO", "slide": "S05", "kind": "open", "limit": True,
     "q": "Who maintains this once your internship ends?",
     "alt": "What happens to the system when its only developer leaves?",
     "needs": [r"handbook|documentation|documented", r"checked|tested|tests", r"known issues?|module",
               r"second engineer|hand(?:ed)? over|shadow"]},
    {"id": "CTO-5", "who": "CTO", "slide": "S12", "kind": "open", "limit": False,
     "q": "What happens when a component crashes in the middle of an interview?",
     "alt": "How does it behave when part of the system fails?",
     "needs": [r"\bhold\b|fails? safe", r"error|message|next step", r"alert|incident", r"silent|never"]},
    {"id": "DPO-1", "who": "DPO", "slide": "S11", "kind": "open", "limit": False,
     "q": "How do you handle consent and personal data?",
     "alt": "Is the system compliant with data protection law?",
     "needs": [r"consent", r"alternative|human", r"encrypt", r"delet|retention|schedule", r"DPDP|\blaw\b|\bAct\b"]},
    {"id": "DPO-2", "who": "DPO", "slide": "S11", "kind": "open", "limit": False,
     "q": "How long is a rejected candidate's data kept?",
     "alt": "When does candidate data get deleted?",
     "needs": [r"\bdays?\b", r"video|transcript|decision record", r"delet|anonymi", r"automatic|logged|prove"]},
    {"id": "DPO-3", "who": "DPO", "slide": "S10", "kind": "yn", "limit": False,
     "q": "Can a rejected candidate ask why, and appeal?",
     "alt": "What rights does a candidate have to challenge the outcome?",
     "needs": [r"\byes\b|reason", r"plain|explain", r"\bask|request", r"\bdays?\b", r"appeal|review|evidence"]},
    {"id": "DPO-4", "who": "DPO", "slide": "S11", "kind": "open", "limit": True,
     "q": "Is this allowed under the EU AI Act?",
     "alt": "Which regulations apply to AI used in hiring?",
     "needs": [r"high-risk", r"person|human|decid", r"\blog|audit|reproduc", r"emotion|bann?ed|blocked",
               r"legal review"]},
    {"id": "DPO-5", "who": "DPO", "slide": "S11", "kind": "open", "limit": True,
     "q": "Who is accountable if the AI discriminates?",
     "alt": "If there is a bias complaint, who carries the responsibility?",
     "needs": [r"accountab|responsib", r"person|confirm", r"audit log|logged|record", r"fair|bias|impact ratio|four-fifths"]},
    {"id": "CFO-1", "who": "CFO", "slide": "S13", "kind": "open", "limit": True,
     "q": "What does it actually cost per application?",
     "alt": "What are the running costs?",
     "needs": [r"₹|rupee|\bcost", r"per application|an application", r"assum|model|pilot",
               r"break-even|pays|costs? more than"]},
    {"id": "CFO-2", "who": "CFO", "slide": "S13", "kind": "open", "limit": True,
     "q": "How confident are you in the savings number?",
     "alt": "What if your assumptions are wrong?",
     "needs": [r"model|assum", r"\brange|from .{1,24} to |between", r"positive|cases", r"pilot|measure",
               r"matters most|biggest|swing"]},
    {"id": "CFO-3", "who": "CFO", "slide": "S13", "kind": "open", "limit": True,
     "q": "When does it pay for itself?",
     "alt": "What is the payback on this?",
     "needs": [r"\bnet\b|saving|lakh", r"month", r"break-even|pays|costs? more than", r"assum|model|pilot"]},
    {"id": "DEI-1", "who": "DEI", "slide": "S11", "kind": "open", "limit": True,
     "q": "Could the model be biased against some groups?",
     "alt": "How do you make sure it treats all candidates fairly?",
     "needs": [r"mask|personal details|personal attributes", r"behaviou?r|never scored", r"\brule|explicit|logged",
               r"ratio|four-fifths|\bgroup", r"\breal\b|pilot"]},
    {"id": "DEI-2", "who": "DEI", "slide": "S03", "kind": "open", "limit": True,
     "q": "What about candidates with strong accents or disabilities?",
     "alt": "Is the voice screening fair to people with speech difficulties?",
     "needs": [r"alternative|human|recruiter", r"behaviou?r|never scored", r"\btest|pilot|still"]},
    {"id": "DEI-3", "who": "DEI", "slide": "S11", "kind": "open", "limit": False,
     "q": "Can candidates cheat with ChatGPT or a helper?",
     "alt": "How do you catch someone getting outside help during the interview?",
     "needs": [r"integrity|monitor", r"\btab|voice|screen|look", r"\bhold\b", r"evidence|person|reviewer",
               r"%|selected"]},
    {"id": "CEO-1", "who": "CEO", "slide": "S09", "kind": "open", "limit": True,
     "q": "Why should we trust numbers you produced yourself?",
     "alt": "Isn't it convenient that your own test data makes the system look good?",
     "needs": [r"\bbefore\b", r"separate|never saw|unseen", r"simulated|pilot", r"trace|checked|source|file"]},
    {"id": "CEO-2", "who": "CEO", "slide": "S14", "kind": "open", "limit": True,
     "q": "What is the biggest risk if we adopt this?",
     "alt": "What could go wrong?",
     "needs": [r"simulated|\breal\b|too early", r"technical|weak", r"person|confirm|recommend", r"pilot"]},
    {"id": "CEO-3", "who": "CEO", "slide": "S15", "kind": "open", "limit": True,
     "q": "When could we start using it?",
     "alt": "What is the timeline to go live?",
     "needs": [r"pilot", r"weeks?", r"legal|results", r"roadmap|production"]},
    {"id": "CEO-4", "who": "CEO", "slide": "S15", "kind": "open", "limit": False,
     "q": "What exactly are you asking us for today?",
     "alt": "What decision do you need from us?",
     "needs": [r"pilot", r"role family|one role", r"weeks?", r"success|agree|measure"]},
]
Q_BY_ID = {q["id"]: q for q in QUESTIONS}
STOP = frozenset("""a an and are as at be been but by can could did do does for from had has have how i if in into is
it its me my no not of on or our so than that the their them then there these they this to us was we were what when
where which who why will with would you your about also any more most much very just it's isn't don't""".split())
SYNONYMS = {"malpractice": "cheat", "cheating": "cheat", "integrity": "cheat", "helper": "cheat", "bias": "fair",
            "biased": "fair", "discriminate": "fair", "discriminates": "fair", "fairly": "fair", "price": "cost",
            "spend": "cost", "costs": "cost", "payback": "saving", "pay": "saving", "savings": "saving",
            "ats": "integrat", "plug": "integrat", "integration": "integrat", "connect": "integrat",
            "kept": "retention", "keep": "retention", "deleted": "retention", "delete": "retention",
            "applicant": "candidate", "applicants": "candidate", "accuracy": "agree", "accurate": "agree",
            "match": "agree", "picks": "agree", "volume": "scale", "performance": "scale", "maintain": "maintain",
            "maintains": "maintain", "leaves": "maintain", "developer": "engineer", "fails": "fail", "crashes": "fail"}


def stem(w):
    w = SYNONYMS.get(w, w)
    for suf in ("ations", "ation", "ings", "ing", "ies", "ied", "ers", "es", "ed", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return w


def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z][a-z0-9'-]*", (text or "").lower().replace("'s", ""))
            if w not in STOP and len(w) > 1]


class Retriever:
    """TF-IDF cosine (log tf, smoothed idf) over stemmed tokens; stdlib only."""

    def __init__(self, docs):
        self.tf = [collections.Counter(tokens(d)) for d in docs]
        n = len(docs)
        df = collections.Counter(t for c in self.tf for t in c)
        self.idf = {t: math.log((1 + n) / (1 + k)) + 1 for t, k in df.items()}
        self.vecs = [self._vec(c) for c in self.tf]

    def _vec(self, c):
        v = {t: (1 + math.log(k)) * self.idf[t] for t, k in c.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def query(self, text):
        q = self._vec(collections.Counter(tokens(text)))
        return [sum(w * d.get(t, 0.0) for t, w in q.items()) for d in self.vecs]


PREPARED_MIN, IMPROVISE_MIN = 0.22, 0.12


class AnswerBank:
    """The presenter's prepared answers (the version's Q&A bank) and, when none fits, an answer improvised from the
    two closest sentences of the closest slide's notes. Below both thresholds the question is a gap."""

    def __init__(self, book, version):
        self.book, self.qa = book, version["qa"]
        self.prep = Retriever([f"{e['q']} {' '.join(e.get('tags', []))} {book.fill(e['a'], strict=False)}" for e in self.qa])
        self.slides = []
        for s in version["deck"]:
            for raw in sentences(s["notes"]):
                self.slides.append((s["id"], raw))
        self.sl = Retriever([self.book.fill(r, strict=False) for _, r in self.slides])

    def answer(self, text):
        sims = self.prep.query(text)
        i = max(range(len(sims)), key=sims.__getitem__)
        if sims[i] >= PREPARED_MIN:
            e = self.qa[i]
            return {"source": "prepared", "id": e["id"], "sim": round(sims[i], 3), "raw": e["a"],
                    "text": self.book.fill(e["a"], strict=False)}
        ss = self.sl.query(text)
        j = max(range(len(ss)), key=ss.__getitem__)
        if ss[j] < IMPROVISE_MIN:
            return {"source": "gap", "id": None, "sim": round(max(sims[i], ss[j]), 3), "raw": "", "text": ""}
        sid = self.slides[j][0]
        cand = sorted((k for k, (s2, _) in enumerate(self.slides) if s2 == sid), key=lambda k: -ss[k])[:2]
        raw = " ".join(self.slides[k][1] for k in sorted(cand))
        return {"source": "improvised", "id": sid, "sim": round(ss[j], 3), "raw": raw,
                "text": self.book.fill(raw, strict=False)}


def grade(q, ans, seconds):
    """Rubric (0-100): coverage of the concepts the stakeholder needs 40, a number from the fact book 20, an answer in
    the first sentence 15 (minus hedges), clarity 15 (reading ease, jargon), brevity 10; improvising from slides costs
    10; an answer that should state a limit and does not is capped at 54 (weak)."""
    if ans["source"] == "gap":
        return {"score": 0.0, "grade": "gap", "coverage": 0.0, "hit": [False] * len(q["needs"]), "evidence": 0,
                "direct": 0, "clarity": 0.0, "brevity": 0, "honest": not q["limit"], "jargon": [], "hedges": []}
    d66 = day66()
    text = ans["text"]
    hit = [bool(re.search(c, text, re.I)) for c in q["needs"]]
    coverage = 40.0 * sum(hit) / len(hit)
    evidence = 20 if d66.PLACEHOLDER.search(ans["raw"]) else 0
    first = (sentences(text) or [text])[0]
    m = text_metrics(text)
    if q["kind"] == "yn":
        direct = 15 if DIRECT_RX.search(first) else 5
    else:
        direct = 15 if any(re.search(c, first, re.I) for c in q["needs"]) else 5
    direct = max(0, direct - 5 * len(m["hedges"]))
    fl = m["flesch"] or 0.0
    clarity = 7.5 * min(1.0, max(0.0, fl) / 50.0) + max(0.0, 7.5 - 2.5 * len(m["jargon"]))
    brevity = 10 if 8 <= seconds <= ANSWER_LIMIT_S else 5 if seconds <= 55 else 0
    score = coverage + evidence + direct + clarity + brevity - (10 if ans["source"] == "improvised" else 0)
    honest = not q["limit"] or bool(LIMIT_RX.search(text))
    if not honest:
        score = min(score, 54.0)
    score = round(max(0.0, score), 1)
    g = "strong" if score >= 75 else "adequate" if score >= 55 else "weak"
    return {"score": score, "grade": g, "coverage": round(coverage, 1), "hit": hit, "evidence": evidence,
            "direct": direct, "clarity": round(clarity, 1), "brevity": brevity, "honest": honest,
            "jargon": m["jargon"], "hedges": m["hedges"]}


class QASimulation:
    def __init__(self, book, narr, pace=1.0, adlib=1.10):
        self.book, self.narr, self.k = book, narr, pace * adlib

    def run(self, version):
        bank = AnswerBank(self.book, version)
        found = {q["id"]: (bank.answer(q["q"]), bank.answer(q["alt"])) for q in QUESTIONS}
        texts = {f"{qid}/{k}": a[k]["text"] for qid, a in found.items() for k in (0, 1) if a[k]["text"]}
        texts.update({e["id"]: self.book.fill(e["a"], strict=False) for e in version["qa"]})
        secs = self.narr.measure(texts)
        rows = []
        for q in QUESTIONS:
            a, alt = found[q["id"]]
            s = round(secs.get(f"{q['id']}/0", 0.0) * self.k, 1)
            g = grade(q, a, s)
            g_alt = grade(q, alt, round(secs.get(f"{q['id']}/1", 0.0) * self.k, 1))
            # the best prepared answer in the bank, whatever the matcher picks: separates content from recall
            best = max((grade(q, {"source": "prepared", "raw": e["a"], "text": self.book.fill(e["a"], strict=False)},
                              round(secs[e["id"]] * self.k, 1))["score"], e["id"]) for e in version["qa"])
            rows.append({"id": q["id"], "who": q["who"], "q": q["q"], "source": a["source"], "answer_id": a["id"],
                         "sim": a["sim"], "answer": a["text"], "seconds": s, **g,
                         "alt_answer_id": alt["id"], "alt_source": alt["source"], "alt_score": g_alt["score"],
                         "stable": (alt["source"], alt["id"]) == (a["source"], a["id"]),
                         "best_answer_id": best[1], "best_score": best[0]})
        wsum = sum(STAKEHOLDERS[r["who"]]["weight"] for r in rows)
        wmean = lambda key: round(sum(r[key] * STAKEHOLDERS[r["who"]]["weight"] for r in rows) / wsum, 1)
        by = {}
        for k, st in STAKEHOLDERS.items():
            rs = [r for r in rows if r["who"] == k]
            by[k] = {"role": st["role"], "questions": len(rs), "mean": round(statistics.fmean(r["score"] for r in rs), 1),
                     "grades": dict(collections.Counter(r["grade"] for r in rs))}
        answered = [r for r in rows if r["source"] != "gap"]
        mean_ans = statistics.fmean(r["seconds"] for r in answered) if answered else ANSWER_LIMIT_S
        return {"rows": rows, "by_stakeholder": by, "weighted_mean": wmean("score"),
                "weighted_mean_paraphrase": wmean("alt_score"), "weighted_mean_best_in_bank": wmean("best_score"),
                "grades": dict(collections.Counter(r["grade"] for r in rows)),
                "sources": dict(collections.Counter(r["source"] for r in rows)),
                "adequate_or_better": sum(r["score"] >= 55 for r in rows), "questions": len(rows),
                "paraphrase_stable": sum(r["stable"] for r in rows),
                "limits_stated": f"{sum(r['honest'] for r in rows if Q_BY_ID[r['id']]['limit'])}/"
                                 f"{sum(q['limit'] for q in QUESTIONS)}",
                "mean_answer_s": round(mean_ans, 1)}


# ---------------------------------------------------------------------------------------------------------------------
# 6) Explanation audit and weak areas
# ---------------------------------------------------------------------------------------------------------------------
SEV_RANK = {"high": 0, "medium": 1, "low": 2}


def units(book, version):
    """Every text the audience reads (screen) or hears (notes, scene lines, prepared answers)."""
    out = []
    for s in version["deck"] + version.get("backup", []):
        screen = [s["headline"]] + s["body"] + [s.get("footnote", "")] + [t["label"] for t in s.get("tiles", [])]
        out.append({"where": f"{s['id']}.screen", "slide": s["id"], "kind": "screen",
                    "text": book.fill(" . ".join(x for x in screen if x), strict=False)})
        out.append({"where": f"{s['id']}.notes", "slide": s["id"], "kind": "notes", "text": book.fill(s["notes"], strict=False)})
    for sc in version["scenes"]:
        if sc["says"]:
            out.append({"where": f"{sc['id']}.says", "slide": sc["slide"], "kind": "says",
                        "text": book.fill(sc["says"], strict=False)})
    for e in version["qa"]:
        out.append({"where": e["id"], "slide": e["slide"], "kind": "answer", "text": book.fill(e["a"], strict=False)})
    for u in out:
        u["metrics"] = text_metrics(u["text"])
    return out


def weak_areas(us, mc, qa, version, book):
    out = []

    def add(kind, where, detail, evidence, severity, slide=None):
        out.append({"key": f"{kind}:{where}:{detail}" if detail else f"{kind}:{where}", "type": kind, "where": where,
                    "slide": slide, "detail": detail, "evidence": evidence, "severity": severity})
    for u in us:
        m = u["metrics"]
        for cid, pat, fid, test, why in CLAIMS:
            num = book.facts[fid]["text"]
            if any(re.search(pat, s, re.I) and num in s for s in sentences(u["text"]) or [u["text"]]) and test(book.docs):
                add("claim", u["where"], cid, why, "high", u["slide"])
        for t in m["jargon"]:
            sev = "high" if u["kind"] == "screen" else "medium" if u["kind"] in ("notes", "says") else "low"
            add("jargon", u["where"], t, f"'{t}' without a plain explanation", sev, u["slide"])
        if u["kind"] == "screen":
            continue
        if m["max_numbers_sentence"] >= OVERLOAD_PER_SENTENCE or (m["numbers_per_100w"] > OVERLOAD_PER_100W
                                                                and m["numbers"] >= 5):
            add("overload", u["where"], "", f"{m['numbers']} numbers ({m['numbers_per_100w']} per 100 words), up to "
                                            f"{m['max_numbers_sentence']} in one sentence", "medium", u["slide"])
        if m["long_sentences"]:
            add("long sentence", u["where"], "", f"{m['long_sentences']} sentence(s) over {LONG_WORDS} words "
                                                 f"(longest {m['max_sentence']})", "low", u["slide"])
        if m["flesch"] is not None and m["flesch"] < 55 and u["kind"] != "answer":
            add("readability", u["where"], "", f"reading ease {m['flesch']}", "high" if m["flesch"] < 45 else "medium",
                u["slide"])
        if m["hedges"]:
            add("hedging", u["where"], "", "hedges: " + ", ".join(m["hedges"]), "low", u["slide"])
        if m["stage_direction"] and u["kind"] == "notes":
            add("stage direction", u["where"], "", "speaker notes give an instruction instead of words to say",
                "medium", u["slide"])
    for s in version["deck"]:
        st = mc["slides"][s["id"]]
        if st["p_over"] > 0.5:       # the plan is shorter than the typical delivery (a shared reserve covers the rest)
            add("timing", s["id"], "", f"over its {s['seconds']} s budget in {100 * st['p_over']:.0f}% of mock sessions "
                                       f"(P50 {st['p50']:.0f} s)", "high", s["id"])
        elif st["p50"] < 0.6 * s["seconds"]:
            add("slack", s["id"], "", f"P50 {st['p50']:.0f} s of a {s['seconds']} s budget: time parked where it is not "
                                      f"used", "low", s["id"])
    if mc["p_overrun"] > 0.1:
        add("overrun", "talk", "", f"talk runs past its budget in {100 * mc['p_overrun']:.0f}% of mock sessions",
            "high" if mc["p_overrun"] > 0.2 else "medium")
    for r in qa["rows"]:
        q, w = Q_BY_ID[r["id"]], STAKEHOLDERS[r["who"]]["weight"]
        if r["grade"] == "gap":
            add("qa gap", r["id"], "", f"no prepared answer and nothing close on a slide: '{q['q']}'",
                "high" if w == 3 else "medium", q["slide"])
        elif not r["honest"]:
            add("honesty", r["id"], "", f"answer states no limit although the question needs one (score {r['score']})",
                "high", q["slide"])
        elif r["grade"] == "weak":
            miss = [c.split("|")[0].strip("\\b()?:") for c, h in zip(q["needs"], r["hit"]) if not h]
            add("qa weak", r["id"], "", f"{r['source']} answer scores {r['score']}; misses: {', '.join(miss)}",
                "high" if w == 3 else "medium", q["slide"])
        if not r["stable"]:
            add("paraphrase", r["id"], "", f"the paraphrase gets a different answer ({r['alt_source']} "
                                           f"{r['alt_answer_id']})", "low", q["slide"])
    out.sort(key=lambda x: (SEV_RANK[x["severity"]], x["type"], x["where"]))
    for i, w in enumerate(out, 1):
        w["id"] = f"W-{i:02d}"
    return out


def fix_for(w):
    """Where v1.1 answers a weak area: a slide revision, a scene line, the Q&A bank or the re-timing."""
    if w["type"] in ("qa gap", "qa weak", "honesty", "paraphrase") or w["where"].startswith("Q-"):
        return "Q&A v1.1"
    if w["type"] in ("timing", "slack", "overrun"):
        return "re-timing"
    if w["where"].endswith(".says"):
        return "scene " + w["where"].split(".")[0]
    return f"REV-{w['slide']}" if w["slide"] in REVISIONS else "-"


def scorecard(us, mc, qa, rehearsal):
    spoken = [u for u in us if u["kind"] in ("notes", "says")]

    def clear(m):
        return (not m["jargon"] and (m["flesch"] or 0) >= 55 and m["max_sentence"] <= LONG_WORDS
                and m["max_numbers_sentence"] < OVERLOAD_PER_SENTENCE)
    answered = [r for r in qa["rows"] if r["source"] != "gap"]
    lim = [r for r in qa["rows"] if Q_BY_ID[r["id"]]["limit"]]
    live = [r for r in rehearsal if r["source"] != "-"]
    screen = [u for u in us if u["kind"] == "screen"]
    return {"clarity": round(100.0 * (sum(clear(u["metrics"]) for u in spoken) +
                                      sum(not u["metrics"]["jargon"] for u in screen)) / (len(spoken) + len(screen)), 1),
            "evidence": round(100.0 * sum(r["evidence"] > 0 for r in answered) / len(qa["rows"]), 1),
            "timing": round(100.0 * (1 - mc["p_overrun"]), 1),
            "qa": qa["weighted_mean"],
            "confidence": round(100.0 * sum(r["direct"] == 15 for r in answered) / len(qa["rows"]), 1),
            "honesty": round(100.0 * sum(r["honest"] and r["source"] != "gap" for r in lim) / len(lim), 1),
            "live_demo": round(100.0 * sum(r["ok"] for r in live) / len(live), 1)}


# ---------------------------------------------------------------------------------------------------------------------
# 7) The improved presentation (v1.1)
# ---------------------------------------------------------------------------------------------------------------------
# Each revision names the weak-area types it answers; the re-audit decides whether it did.
REVISIONS = {
    "S01": {"fixes": ["long sentence"],
            "notes": "Good morning. I am Emmanuvel, and I built ZecPath AI, a system that runs the early rounds of hiring "
                     "and explains every recommendation. I will show the problem, run the system live, and end with the "
                     "business case and what is still open. One promise up front: the AI recommends, and a person "
                     "decides."},
    "S02": {"fixes": ["wording"],
            "notes": "Today a recruiter reads every resume, phones about a third of the applicants and books the HR "
                     "interviews, and an engineer gives up an hour per technical interview. In our model that is about "
                     "{F-IMP-MAN-HRS} hours of people's time per hundred applications, and about {F-IMP-DAYS-B} days "
                     "before a hiring manager sees a shortlist. Speed is only half the problem. Two recruiters can judge "
                     "the same person differently, and the reason for a rejection is rarely written down. So when a "
                     "candidate or an auditor asks why, there is often no good answer."},
    "S03": {"fixes": ["long sentence"],
            "notes": "ZecPath takes over the repetitive work, not the decisions. {F-ROUNDS} AI rounds run in order: "
                     "resume match, screening call, HR interview, technical interview, and a machine test where the "
                     "candidate's code really runs. Each round scores from 0 to 100 and says why. A decision layer "
                     "combines them and recommends Selected, Hold or Rejected, naming the rule that decided. A sign of "
                     "cheating or an unreadable resume always goes to a person, and nothing reaches a candidate until a "
                     "person confirms."},
    "S04": {"fixes": ["jargon", "long sentence"],
            "notes": "This is the candidate journey, left to right: upload, parsing, then the AI rounds in blue. An "
                     "integrity monitor watches the technical interview for cheating; behaviour is noted but never "
                     "scored. The decision layer in orange compares the fit score with two lines: above the select line "
                     "is Selected, below the reject line is Rejected, in between is Hold. Everything ends in green: a "
                     "person confirms, and only then does the candidate hear from us."},
    "S05": {"fixes": ["jargon"],
            "body": ["{F-LINES} lines of code and {F-EDGES} links between modules; each module runs and is tested on "
                     "its own"],
            "notes": "Under the hood: {F-MODULES} Python modules in {F-LAYERS} layers, one per stage of the journey plus "
                     "a platform layer. Each module builds on the earlier ones without changing them, so any step can be "
                     "rerun and tested by itself. No part of this is a black box."},
    "S06": {"fixes": ["jargon", "readability"],
            "body": ["{F-V1} standard endpoints to connect an applicant tracking system, {F-V2} routes for the "
                     "recruiter console"],
            "notes": "Every request goes through one front door, the API gateway, which checks who is calling, limits "
                     "the load and records every call in the audit log. Behind it sit {F-SERVICES} AI services; slow "
                     "jobs, like reading a resume, wait in a queue and retry if they fail. Resumes and transcripts are "
                     "stored encrypted, and alerts watch the whole system."},
    "S07": {"fixes": ["long sentence"],
            "notes": "You will see four short scenes. A strong candidate end to end, a case where the AI holds back, one "
                     "candidate before and after calibration, and a shortlist with the API behind it."},
    "S08": {"fixes": ["stage direction"],
            "body": ["Real release {F-RELEASE} on test candidates written before the run",
                     "If a live call fails, I show the stored output of the same build and say so"],
            "notes": "Let me switch to the live system. It is the real release, already loaded, so each scene answers in "
                     "about a second."},
    "S09": {"fixes": ["jargon", "overload", "claim"],
            "body": ["Up from {F-FINAL-B} before the final polish",
                     "Agreement beyond chance (kappa): {F-KAPPA-B} → {F-KAPPA-A}",
                     "HR round {F-HR-B} → {F-HR-A}; screening {F-SCR-B} → {F-SCR-A}",
                     "Calibration group unchanged at {F-HOLDOUT}; release gates {F-GATES}"],
            "notes": "Does it agree with people? Before running the system, we wrote down the panel's decision for each "
                     "of the {F-CANDS} test candidates. The AI now reaches the same outcome for {F-FINAL-A}, up from "
                     "{F-FINAL-B}. On the kappa scale, where zero is chance and one is perfect agreement, that is a rise "
                     "from {F-KAPPA-B} to {F-KAPPA-A}: substantial agreement. Most of the gain came from recalibrating the "
                     "HR round on a separate group of panel decisions, where nothing got worse. One caution: these misses "
                     "guided some fixes, so the pilot is the clean test."},
    "S10": {"fixes": ["wording"],
            "notes": "Accuracy is not enough if a recruiter cannot read the result. Before, every explanation contained "
                     "internal codes; now none do, and the summary scores {F-FLESCH-A} on the Flesch reading-ease scale, "
                     "which is easy reading. Every Hold names its owner, the next step and a due time. On the right: the "
                     "candidate from the demo, before and after."},
    "S11": {"fixes": ["jargon", "long sentence"],
            "body": ["An integrity finding never ends in an automatic rejection (release check {F-RG6})",
                     "Every decision goes into an audit log that exposes any later edit",
                     "Personal data masked in logs; resumes and transcripts encrypted"],
            "tiles": [{"value": "{F-TAMPER}", "label": "tampering tests caught"},
                      {"value": "{F-PII}", "label": "personal-data leaks in the logs"},
                      {"value": "{F-SEC}", "label": "API security tests passed"},
                      {"value": "{F-MALP-B}% → {F-MALP-A}%", "label": "cheating candidates selected (simulated)"}],
            "notes": "Trust is built in. The AI never rejects anyone over a suspected integrity issue; it puts the case "
                     "on Hold with the evidence, and a release check confirms this on every build. Every decision goes "
                     "into an audit log where each entry is sealed to the one before, so a later edit shows; our tests "
                     "caught {F-TAMPER} tampering attempts. Personal data is masked in the logs, and resumes and "
                     "transcripts are encrypted."},
    "S12": {"fixes": ["jargon", "overload", "long sentence", "readability"],
            "tiles": [{"value": "{F-TPUT-B} → {F-TPUT-A}", "label": "applications per minute"},
                      {"value": "{F-P95} ms", "label": "to score a live answer, even at peak test load"},
                      {"value": "{F-PAGES-D} vs {F-PAGES-N}", "label": "false alarms to the on-call team, simulated week"},
                      {"value": "{F-REPLICA}", "label": "server-hours: scaled with demand vs sized for peak"}],
            "notes": "It is also fast and calm to run. It handles {F-TPUT-A} applications a minute on four workers and "
                     "scores a live answer in {F-P95} milliseconds, even at peak test load. In a simulated week, our "
                     "alerts raised {F-PAGES-D} false alarms where simple thresholds raised {F-PAGES-N}."},
    "S13": {"fixes": ["overload", "jargon", "long sentence", "timing"],
            "body": ["Per 100 applications: {F-IMP-MAN-HRS} h by hand → {F-IMP-AI-HRS} h with the AI",
                     "Shortlist in about {F-IMP-DAYS-A} days instead of {F-IMP-DAYS-B}",
                     "Net saving about ₹{F-IMP-NET} lakh a month at {F-IMP-VOL} applications",
                     "Positive in {F-IMP-POS} of simulated cases"],
            "footnote": "Model, not a measurement: review workload measured on the release; volumes, times and costs are "
                        "assumptions A-01..A-15. Likely range: {F-IMP-HRS-P10}-{F-IMP-HRS-P90} h a month",
            "notes": "What does this mean for the business? This is a model, not a measurement: the review work is "
                     "measured, while volumes, times and costs are stated assumptions. Per hundred applications, people "
                     "spend about {F-IMP-MAN-HRS} hours by hand and about {F-IMP-AI-HRS} with the AI. At {F-IMP-VOL} "
                     "applications a month, that saves about {F-IMP-HRS} hours, roughly {F-IMP-NET} lakh rupees after "
                     "the AI's own cost. The pilot replaces these assumptions with real numbers."},
    "S14": {"fixes": ["wording"],
            "body": ["The technical round agrees with the panel for only {F-TECH} candidates",
                     "{F-RESIDUAL-N} of {F-CANDS} test candidates still end differently from the panel ({F-RESIDUAL})",
                     "All results come from simulated candidates ({F-CANDS} profiles, {F-POP} generated applicants)",
                     "Next: re-tune the decision lines to the new HR scale; fix resume layouts the parser misses"],
            "notes": "What is not done yet: the technical round agrees with the panel for only {F-TECH} candidates, and "
                     "{F-RESIDUAL-N} test candidates still end differently. All results so far come from simulated "
                     "candidates, not real applicants. Next, we re-tune the decision lines to the new HR scale, fix the "
                     "resume layouts the parser misses, and then test on real data."},
    "S15": {"fixes": ["long sentence", "qa gap"],
            "body": ["Run the AI next to the current process for {F-PILOT-W} weeks; people make every decision",
                     "Success: agreement with the panel of at least {F-SLO5}, no automatic rejection on integrity",
                     "Measure the real hours and days, and replace the model's assumptions",
                     "We need one hiring manager, one recruiter and one live requisition"],
            "notes": "So here is the ask: a supervised pilot on one role family for {F-PILOT-W} weeks, with people making "
                     "every decision. Success means the AI agrees with the panel on at least {F-SLO5} of decisions, with "
                     "no automatic rejection on integrity. We need one hiring manager, one recruiter and one live "
                     "requisition. Thank you; I am happy to take questions."},
}
SCENE_REVISIONS = {
    "D1": "Aisha applied for {card:DS01:role_title}, and all five rounds ran. The top line gives the outcome, "
          "{card:DS01:outcome}, and the reason in one sentence. Her fit is {card:DS01:fit.text} with "
          "{card:DS01:confidence.band} confidence: the rounds agree and she is far from both lines. The message to her "
          "goes out only after a person confirms.",
    "D2": "Now a harder case. Kiran applied for {card:DS07:role_title} and did well on the resume and the call. In the "
          "technical interview the integrity monitor flagged a medium risk, and a reviewer confirmed it. The previous "
          "release said {dec:DS07:before}; now it is {card:DS07:outcome}, with who acts next, the {card:DS07:owner}, and "
          "a deadline of {card:DS07:due_hours} hours. On honesty, the AI does not decide alone.",
    "D3": "Sara applied for {card:DS12:role_title}. The previous release judged her HR interview against the old HR "
          "lines, so her rounds seemed to contradict each other and she went on {before:DS12:category}. We refitted the "
          "HR lines on a separate group of panel decisions. Same answers, same scores: now she is {card:DS12:outcome} at "
          "{card:DS12:fit.text}, and the panel said {dec:DS12:panel}.",
    "D4": "A hiring manager sees the whole job, not one person. For {short:REQ-T03:title}, {short:REQ-T03:rows[0].name} "
          "is {short:REQ-T03:rows[0].outcome}. {short:REQ-T03:rows[1].name} is on {short:REQ-T03:rows[1].outcome}, with "
          "the reason and who acts next.",
    "D5": "The recruiter console uses the same logic through the API. One call runs the journey and returns the card; a "
          "second records the hiring manager confirming the Hold in the audit log. A bad request gets an error in plain "
          "words, with what to do next.",
}
# Answer first, one number from the fact book, the limit where there is one, then stop. tags = how the question tends
# to be asked (written from the primary wording of the stakeholder questions only).
QA_V11 = [
    {"id": "Q-01", "slide": "S11", "q": "Does the AI reject candidates on its own?",
     "tags": ["reject", "own", "automatic", "turn away", "quietly"],
     "a": "No. A person confirms every outcome before anything is sent, and anything near a decision line goes on Hold, "
          "not Rejected. A suspected integrity issue always goes to a named reviewer; a release check confirms this on "
          "every build, and it {F-RG6}. In the governance test, people confirmed {F-HUMAN-CONF} decisions and changed "
          "{F-OVERRIDE} of them, and every override is logged."},
    {"id": "Q-02", "slide": "S09", "q": "How accurate is it?",
     "tags": ["agree", "panel", "decide", "often"],
     "a": "On our test candidates, the final decision matches the hiring panel for {F-FINAL-A} of them, and the group "
          "used to calibrate the HR round stays at {F-HOLDOUT}. The weak spot is the technical round at {F-TECH}. These "
          "are simulated candidates and their misses guided some fixes, so the pilot is the clean test."},
    {"id": "Q-03", "slide": "S14", "q": "Is this real candidate data?",
     "tags": ["real", "applicants", "people", "demo candidates"],
     "a": "No, and every results slide says so. {F-CANDS} test profiles for {F-JDS} job descriptions were written for "
          "the demo, and the panel's decisions were fixed before the system ran. {F-POP} generated applicants test it at "
          "volume. Real data comes with the pilot."},
    {"id": "Q-04", "slide": "S11", "q": "What keeps it from being biased?",
     "tags": ["bias", "groups", "fair", "discriminate"],
     "a": "Three safeguards are built in: personal details are masked before the resume match, behaviour is never "
          "scored, and every rule is explicit and logged. In a simulated population the adverse impact ratio, the "
          "selection rate of the least-selected group against the most-selected, was {F-AIR}, above the four-fifths "
          "line. Real fairness numbers need real applicants, so monitoring by group starts in the pilot."},
    {"id": "Q-05", "slide": "S11", "q": "Can candidates cheat the interviews?",
     "tags": ["cheat", "chatgpt", "helper", "outside help"],
     "a": "They can try, and the integrity monitor watches for it: tab switching, a second voice, or looking away "
          "again and again. A medium or high finding puts the case on Hold with the evidence for a reviewer, never on "
          "automatic rejection. In a simulated population, the share of cheating candidates selected fell from "
          "{F-MALP-B}% to {F-MALP-A}%."},
    {"id": "Q-06", "slide": "S12", "q": "How fast is it, and will it scale?",
     "tags": ["volume", "ten thousand", "hold up", "week", "performance"],
     "a": "Yes: it handles {F-TPUT-A} applications a minute on four workers, so even a busy week takes hours of "
          "processing, not days. It scores a live answer in {F-P95} milliseconds even at peak test load, and capacity "
          "scales with demand, using {F-REPLICA} "
          "server-hours compared with sizing for peak. At high volume the real bottleneck is people reviewing the "
          "holds, so plan reviewer time."},
    {"id": "Q-07", "slide": "S06", "q": "How does it connect to our ATS?",
     "tags": ["ats", "plug", "existing", "integration", "hiring software"],
     "a": "Through one API gateway. Your ATS uses {F-V1} documented endpoints and receives signed event notifications "
          "when something changes; the recruiter console uses {F-V2} more routes. The API returns the same card you saw "
          "in the demo."},
    {"id": "Q-08", "slide": "S12", "q": "What happens when something fails?",
     "tags": ["crash", "component", "middle", "interview", "down", "fails"],
     "a": "It fails safe. A failed stage turns into a Hold for a person, never a silent rejection. Each of the "
          "{F-ERRGUIDE} error codes tells the user what happened and the next step. In a simulated production week, "
          "the alerts caught {F-INCID} injected incidents with {F-PAGES-D} false alarms."},
    {"id": "Q-09", "slide": "S13", "q": "What will it cost and save?",
     "tags": ["save", "savings", "money", "budget", "pay for itself", "payback"],
     "a": "In our model it saves about {F-IMP-HRS} hours of people's time a month at {F-IMP-VOL} applications. That is "
          "about ₹{F-IMP-NET} lakh net of the AI's own running cost, and it keeps paying until the AI costs more than "
          "₹{F-IMP-BE} per application. These are assumptions; the pilot measures the real figures."},
    {"id": "Q-10", "slide": "S14", "q": "What is missing before production?",
     "tags": ["missing", "production", "ready", "gaps"],
     "a": "Three things are still open: validation on real applicants, a better technical round, which agrees with the "
          "panel for only {F-TECH} candidates, and parser fixes for some resume layouts. Then we re-tune the decision "
          "lines to the new HR scale and start the pilot."},
    {"id": "Q-11", "slide": "S11", "q": "How do you handle consent and personal data?",
     "tags": ["consent", "personal data", "data protection", "compliant", "law", "privacy"],
     "a": "Consent is asked per purpose, and all {F-CONSENT-ALT} optional purposes offer an alternative, such as a call "
          "with a recruiter instead of the AI voice call. Resumes and transcripts are encrypted, logs hold no personal "
          "data, and deletion follows a schedule. The design follows India's DPDP Act, and {F-CONTROLS} governance "
          "controls pass."},
    {"id": "Q-12", "slide": "S11", "q": "How long is candidate data kept?",
     "tags": ["kept", "keep", "retention", "deleted", "rejected candidate", "how long"],
     "a": "Each piece is kept only while it is needed: raw interview video is deleted {F-RET-VIDEO} days after "
          "scoring, and transcripts {F-RET-TRANS} days after the decision. Decision records are anonymised after "
          "{F-RET-DEC} days. Deletion runs automatically and is logged, so we can prove it happened."},
    {"id": "Q-13", "slide": "S10", "q": "Can a candidate ask why, and appeal?",
     "tags": ["why", "appeal", "challenge", "rights", "rejected", "outcome"],
     "a": "Yes. Every outcome carries its reason in plain words, and a person confirmed it, so a recruiter can explain "
          "it. A candidate can ask for their data and the reasons, and gets an answer within {F-DSAR-SLA} days. "
          "Transcripts are kept {F-RET-TRANS} days, so an appeal can be reviewed against the evidence."},
    {"id": "Q-14", "slide": "S11", "q": "Is this allowed under the EU AI Act?",
     "tags": ["eu", "ai act", "regulation", "legal", "allowed", "regulations"],
     "a": "Hiring AI counts as high-risk under the EU AI Act, and we designed for that. A person decides, every decision "
          "is logged and reproducible, and candidates are told an AI is involved. We blocked {F-BLOCKED} proposed "
          "features, emotion scoring among them, because the Act bans emotion recognition at work. A legal review is "
          "still needed before production."},
    {"id": "Q-15", "slide": "S06", "q": "Does candidate data go to an outside AI service?",
     "tags": ["chatgpt", "outside", "third-party", "external", "providers", "service", "send"],
     "a": "No. Every score in this release is computed by our own code on our own infrastructure, and the log audit "
          "found {F-PII} personal-data leaks. Speech-to-text is a plug-in point; for the pilot we would choose a "
          "provider that works under the same consent and retention rules."},
    {"id": "Q-16", "slide": "S05", "q": "Who maintains this after you leave?",
     "tags": ["maintains", "internship", "ends", "leave", "only developer", "handover"],
     "a": "It is built to be handed over. A technical handbook documents every module, and {F-CLAIMS} of its claims are "
          "checked automatically against the code. Each module runs and is tested on its own, and the handbook lists "
          "its {F-KNOWN} known issues openly. Still, a second engineer should shadow the pilot."},
    {"id": "Q-17", "slide": "S11", "q": "What if the AI turns away a great candidate?",
     "tags": ["strong engineer", "great developer", "know", "missed", "wrong"],
     "a": "It cannot reject anyone alone: a person confirms every outcome, and a case near a decision line goes on "
          "Hold, not Rejected. On our test set, {F-RESIDUAL-N} of {F-CANDS} outcomes still differ from the panel, so reviewers "
          "will see disagreements, and every override is logged so we learn from it."},
    {"id": "Q-18", "slide": "S09", "q": "What does kappa mean?",
     "tags": ["kappa", "plain words", "statistic", "maths"],
     "a": "It measures agreement beyond chance: zero means the AI agrees with the panel no more than luck would, and "
          "one means perfect agreement. Ours rose from {F-KAPPA-B} to {F-KAPPA-A}, which statisticians call substantial. "
          "In plain words, the AI and the panel reached the same outcome for {F-FINAL-A} test candidates."},
    {"id": "Q-19", "slide": "S13", "q": "What does it cost to run per application?",
     "tags": ["cost per application", "running costs", "actually cost"],
     "a": "Our model assumes about ₹{A-13} of AI running cost per application, for voice, transcription and compute. "
          "That is an assumption the pilot will check. It still pays off until that cost reaches ₹{F-IMP-BE}, so the "
          "margin is wide."},
    {"id": "Q-20", "slide": "S13", "q": "How sure are you about the savings?",
     "tags": ["confident", "savings number", "assumptions wrong", "sure"],
     "a": "Sure enough to test, not to promise, which is why the slide says model. Across thousands of simulated "
          "combinations of the assumptions, the saving ranges from about {F-IMP-HRS-P10} to {F-IMP-HRS-P90} hours a "
          "month. The net saving stays positive in {F-IMP-POS} of cases. The assumption that matters most is "
          "{F-IMP-TOP}, so the pilot measures that first."},
    {"id": "Q-21", "slide": "S13", "q": "What changes for recruiters?",
     "tags": ["recruiters", "day to day", "team", "work", "jobs"],
     "a": "Their time moves from reading every resume to deciding the hard cases. In the model, people's time per "
          "hundred applications drops from about {F-IMP-MAN-HRS} hours to {F-IMP-AI-HRS}, and what remains is "
          "judgement: reviewing holds, confirming outcomes and talking to candidates. Recruiters stay accountable for "
          "every decision."},
    {"id": "Q-22", "slide": "S10", "q": "How much training do recruiters need?",
     "tags": ["learn", "tool", "training", "how long"],
     "a": "Very little, because the card is written in plain words: {F-FLESCH-A} on the reading-ease scale, with no "
          "internal codes. Each Hold says who acts next and by when. We would run a short walkthrough at the start of "
          "the pilot."},
    {"id": "Q-23", "slide": "S03", "q": "What about candidates with accents or disabilities?",
     "tags": ["accents", "disabilities", "speech", "voice screening", "accessibility"],
     "a": "Each optional AI step has a human alternative: a recruiter call instead of the AI voice call, or a supervised "
          "test centre instead of remote monitoring. All {F-CONSENT-ALT} optional purposes offer one, and behaviour is "
          "never scored. Testing on real accents and assistive needs is still to do in the pilot."},
    {"id": "Q-24", "slide": "S11", "q": "Do candidates know an AI is assessing them?",
     "tags": ["candidate know", "told", "assessing", "before it scores"],
     "a": "They are told before it starts: the candidate gets a plain notice and gives consent per purpose, with an "
          "alternative for each of the {F-CONSENT-ALT} optional purposes. Consent records are kept as proof, and no "
          "outcome message goes out until a person confirms it."},
    {"id": "Q-25", "slide": "S15", "q": "When can we start using it?",
     "tags": ["start", "timeline", "go live", "when"],
     "a": "A supervised pilot can start right away: {F-PILOT-W} weeks on one role family, with people making every "
          "decision. Production depends on the pilot's results and a legal review; the full roadmap runs "
          "{F-ROADMAP-W} weeks."},
    {"id": "Q-26", "slide": "S14", "q": "What is the biggest risk?",
     "tags": ["biggest risk", "adopt", "go wrong"],
     "a": "Trusting it too early. The results come from simulated candidates, and the technical round is still weak at "
          "{F-TECH}. That is why the AI only recommends, a person confirms every outcome, and the pilot runs next to the "
          "current process before anything changes."},
    {"id": "Q-27", "slide": "S03", "q": "Does it work for roles outside engineering?",
     "tags": ["roles", "outside engineering", "sales", "support"],
     "a": "It is set up per role. The test set covers {F-JDS} job descriptions, including customer success and data "
          "roles, and each role has its own weights and bars. A new role family still needs its job description, a "
          "question bank and a short calibration against panel decisions."},
    {"id": "Q-28", "slide": "S11", "q": "Who is accountable if the AI discriminates?",
     "tags": ["accountable", "discriminates", "bias complaint", "responsible"],
     "a": "The company and the person who confirmed the decision stay accountable, as with any hiring decision today. "
          "The system makes that checkable: every recommendation, rule and confirmation is in the audit log, and a "
          "governance control watches the adverse impact ratio, {F-AIR} in the simulated population. Monitoring on real "
          "applicants starts in the pilot."},
    {"id": "Q-29", "slide": "S09", "q": "Why should we trust numbers you produced yourself?",
     "tags": ["trust", "produced yourself", "own numbers", "convenient"],
     "a": "Because the panel's decisions were written down before the system ever ran. To be fair, we used the misses "
          "to guide fixes, so {F-FINAL-A} is optimistic; the HR recalibration was fitted on a separate group, where "
          "nothing got worse. All {F-VERIFIED} built numbers on these slides were re-checked against their source files "
          "in today's build. The clean test is a pilot with real candidates."},
    {"id": "Q-30", "slide": "S15", "q": "What are you asking us for?",
     "tags": ["asking", "today", "decision", "need from us"],
     "a": "A yes to a supervised pilot: one role family, {F-PILOT-W} weeks, with the AI next to your current process "
          "and people making every decision. Success means agreeing with your panel on at least {F-SLO5} of decisions, "
          "with no automatic rejection on integrity, and we measure the real hours and days."},
]
BACKUP = [   # appendix slides for the hardest questions; not part of the timed talk
    {"id": "B01", "section": "Backup", "layout": "list", "visual": "list", "seconds": 0, "title": "How a recommendation is made",
     "headline": "One fit score, two lines, and cases that always go to a person",
     "body": ["Each round scores 0-100; the fit weighs the rounds by role",
              "Above the select line: Selected; below the reject line: Rejected; in between: Hold",
              "An integrity finding or an unread resume always goes to Hold",
              "A failed must-pass round cannot be outvoted by the others"],
     "notes": "If you want the detail: each round scores from 0 to 100 and the fit weighs them by role. Two lines turn "
              "the fit into Selected, Hold or Rejected, and the cases that need judgement always go to a person.",
     "answers": ["Q-01", "Q-17"]},
    {"id": "B02", "section": "Backup", "layout": "list", "visual": "list", "seconds": 0, "title": "Data protection and consent",
     "headline": "Consent per purpose, an alternative for every optional step",
     "body": ["All {F-CONSENT-ALT} optional purposes offer an alternative",
              "Raw video deleted after {F-RET-VIDEO} days; decisions anonymised after {F-RET-DEC} days",
              "Resumes and transcripts encrypted; no personal data in logs",
              "Governance controls passing: {F-CONTROLS}"],
     "notes": "Each use of the data needs its own consent, and every optional step has another way to take part. Data "
              "is deleted on time, and automated checks confirm it.",
     "answers": ["Q-11", "Q-12", "Q-24"]},
    {"id": "B03", "section": "Backup", "layout": "list", "visual": "list", "seconds": 0, "title": "Fairness and accountability",
     "headline": "Safeguards built in; real fairness numbers come from the pilot",
     "body": ["Personal details masked before the resume match; behaviour never scored",
              "Adverse impact ratio {F-AIR} in a simulated population, above the four-fifths line",
              "A person confirms every outcome; overrides are logged with a reason",
              "Monitoring by group on real applicants starts in the pilot"],
     "notes": "The safeguards are in the design and the logs; whether they hold for real applicants is something only "
              "the pilot can show.",
     "answers": ["Q-04", "Q-28"]},
    {"id": "B04", "section": "Backup", "layout": "list", "visual": "list", "seconds": 0, "title": "Handover and maintenance",
     "headline": "Built to be handed over",
     "body": ["Technical handbook: {F-CLAIMS} claims checked against the code",
              "{F-MODULES} modules; each runs and is tested on its own",
              "{F-KNOWN} known issues documented openly",
              "Proposal: a second engineer shadows the pilot"],
     "notes": "The handbook explains every module, and the code checks the handbook. Known issues are written down. A "
              "second engineer in the pilot removes the risk of one person holding it all.",
     "answers": ["Q-16"]},
]


def version_v10():
    d66 = day66()
    return {"name": "v1.0 (Day 66)", "deck": d66.DECK, "scenes": d66.SCENES, "qa": d66.QA, "backup": [],
            "talk_budget_s": d66.TALK_BUDGET_S, "qa_budget_s": d66.QA_BUDGET_S}


def version_v11_draft(book):
    """Day 66 deck with the revisions applied; budgets are still Day 66's until retime()."""
    d66 = day66()
    deck = copy.deepcopy(d66.DECK)
    for s in deck:
        rev = REVISIONS.get(s["id"], {})
        for k in ("headline", "body", "footnote", "tiles", "notes"):
            if k in rev:
                s[k] = copy.deepcopy(rev[k])
        s["_filled_notes"] = book.fill(s["notes"], strict=False)
    scenes = copy.deepcopy(d66.SCENES)
    for sc in scenes:
        if sc["id"] in SCENE_REVISIONS:
            sc["says"] = SCENE_REVISIONS[sc["id"]]
    return {"name": "v1.1 (Day 67)", "deck": deck, "scenes": scenes, "qa": copy.deepcopy(QA_V11),
            "backup": copy.deepcopy(BACKUP), "talk_budget_s": d66.TALK_BUDGET_S, "qa_budget_s": d66.QA_BUDGET_S}


@contextlib.contextmanager
def deck_version(v):
    """Run Day 66's linter / renderer / rehearsal on a version by swapping its tables (restored afterwards)."""
    d66 = day66()
    deck = [{k: x for k, x in s.items() if not k.startswith("_")} for s in v["deck"]]
    with patched(d66, DECK=deck, SLIDE_BY_ID={s["id"]: s for s in deck}, SCENES=v["scenes"],
                 SCENE_BY_ID={s["id"]: s for s in v["scenes"]}, QA=v["qa"], TALK_BUDGET_S=v["talk_budget_s"],
                 QA_BUDGET_S=v["qa_budget_s"]):
        yield d66


def lint_backup(book, backup):
    d66 = day66()
    rows = []
    texts = [(b["id"], t) for b in backup for t in [b["headline"], *b["body"], b["notes"]]]
    miss = [f"{i}: {m}" for i, t in texts for m in book.missing(t)]
    rows.append({"id": "LB1", "check": "backup slides: every placeholder resolves", "ok": not miss,
                 "result": f"{len(texts) - len(miss)}/{len(texts)} ok" + (f"; {miss[:3]}" if miss else "")})
    free = [f"{i}: {d66.free_numbers(t)}" for i, t in texts if d66.free_numbers(t)]
    rows.append({"id": "LB2", "check": "backup slides: no typed numbers", "ok": not free,
                 "result": f"{len(texts) - len(free)}/{len(texts)} ok" + (f"; {free[:3]}" if free else "")})
    fill = lambda t: book.fill(t, strict=False)
    big = [b["id"] for b in backup if d66.words(fill(b["headline"])) > d66.DECK_RULES["headline_words"]
           or len(b["body"]) > d66.DECK_RULES["body_bullets"] or d66.words(fill(" ".join(b["body"]))) > d66.DECK_RULES["body_words"]]
    rows.append({"id": "LB3", "check": "backup slides: one message (Day 66 word rules)", "ok": not big,
                 "result": f"{len(backup) - len(big)}/{len(backup)} ok" + (f"; {big}" if big else "")})
    known = {e["id"] for e in QA_V11}
    orphan = [f"{b['id']}->{a}" for b in backup for a in b["answers"] if a not in known]
    rows.append({"id": "LB4", "check": "backup slides point at answers in the v1.1 bank", "ok": not orphan,
                 "result": "all linked" if not orphan else str(orphan)})
    return rows


def checkpoints(v, session, mc_plain, mc_cut):
    plan, rows = session.plan_start, []
    allow = session.allowance(v["talk_budget_s"])
    for c in CUTS:
        sid = c["checkpoint"]
        rows.append({"checkpoint": sid, "planned": mmss(plan[sid]), "late_after": mmss(plan[sid] + allow[sid]),
                     "if_late": f"{c['id']}: {c['what']}",
                     "p_late_without_plan": mc_plain["checkpoints"][sid]["p_late"],
                     "p_late_with_plan": mc_cut["checkpoints"][sid]["p_late"], "cut_used": mc_cut["cuts_used"][c["id"]]})
    last = plan["S15"] + LATE_TOL_S + (v["talk_budget_s"] - session.plan_total) * plan["S15"] / session.plan_total
    rows.append({"checkpoint": "S15", "planned": mmss(plan["S15"]), "late_after": mmss(last),
                 "if_late": "say the ask in two sentences; keep the Q&A slot", "p_late_without_plan": None,
                 "p_late_with_plan": None, "cut_used": None})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# 8) Final demo readiness
# ---------------------------------------------------------------------------------------------------------------------
FEEDBACK_FORM = [   # for human observers at the next mock run: 1 (disagree) .. 5 (agree)
    ("FB-01", "The problem was clear within the first two minutes"),
    ("FB-02", "I understood what the AI does and what people still decide"),
    ("FB-03", "The live demo was easy to follow"),
    ("FB-04", "Numbers were explained, not just shown"),
    ("FB-05", "Limitations were stated honestly"),
    ("FB-06", "My question was answered directly"),
    ("FB-07", "The presenter sounded confident and in control"),
    ("FB-08", "The timing felt right: not rushed, no dead time"),
    ("FB-09", "I know what decision is being asked of me"),
    ("FB-10", "I would support the pilot"),
]
CHECKLIST = [   # when, what
    ("T-24 h", "Run the full build: python mock_demo_day.py (readiness must say GO)"),
    ("T-24 h", "Export the presenter pack: --export demo_pack (deck, script, Q&A cards, cue card, fallback text)"),
    ("T-24 h", "Practise the questions aloud: --practice 10; read the cue card twice"),
    ("T-60 min", "python demo_presentation_kit.py --verify   (facts on the slides still match the artefacts)"),
    ("T-60 min", "python demo_presentation_kit.py --doctor   (Python, files, release, port 8065)"),
    ("T-30 min", "Laptop on mains power, sleep and notifications off, terminal font 16 pt, 100 columns"),
    ("T-15 min", "python demo_presentation_kit.py --present in a second window (loads once, warms every scene)"),
    ("T-10 min", "Deck on S01 in presenter view; stopwatch visible; checkpoint times on the cue card"),
    ("During", "Check the clock at S05, S08 and S12; apply the cut for a late checkpoint, nothing else"),
    ("After", "Collect the observer forms (feedback_form.json) and rebuild with --feedback FILE"),
]
CONTINGENCIES = [   # id, what happens, what to do, time cost
    ("C-1", "A live scene fails or hangs", "Presenter mode shows the stored output of the same build; say it is stored",
     "about 12 s (T-10)"),
    ("C-2", "The release does not load at T-15 min", "Present all scenes from the exported fallback/ text files", "none"),
    ("C-3", "Running late at a checkpoint", "Apply that checkpoint's cut (CUT-1..3), nothing else", "saves 20-45 s each"),
    ("C-4", "A question with no prepared answer", "Say what is known, name the limit, offer a follow-up in writing",
     "keep it under 40 s"),
    ("C-5", "A hostile or loaded question", "Acknowledge it, answer with one number from the cue card, state the limit",
     "keep it under 40 s"),
    ("C-6", "Projector or screen sharing fails", "Continue from the PDF export of the deck on a second device", "1-2 min"),
]
GATES = [   # id, gate, blocking
    ("DR-01", "Facts on the slides still match the built artefacts (Day 66 facts and the new ones)", True),
    ("DR-02", "Improved deck passes the Day 66 linter L1-L9", True),
    ("DR-03", "Backup slides and the Q&A bank take every number from the fact book", True),
    ("DR-04", "Every live scene ran on the release and showed its markers", True),
    ("DR-05", "Failure drill FD-1..FD-4 passes", True),
    ("DR-06", "Talk ends inside its budget in at least 90% of mock sessions (with the cut plan)", True),
    ("DR-07", f"A reserve of at least {RESERVE_S} s is planned", True),
    ("DR-08", "Every stakeholder question gets at least an adequate answer; weighted mean >= 75", True),
    ("DR-09", "Limits stated where needed; no claim the artefacts contradict; model numbers only on model slides",
     True),
    ("DR-10", "No unexplained jargon on slides, in notes, scene lines or answers", True),
    ("DR-11", "No high-severity weak area left open", True),
    ("DR-12", "Environment ready: Day 66 doctor checks pass", True),
    ("DR-13", "Release state restored after the rehearsal", True),
    ("DR-14", "Human observers rate every feedback item >= 4 of 5", False),
]


def read_feedback(path):
    """{'observers': [{'name', 'role', 'scores': {'FB-01': 1-5, ...}, 'comments': '...'}]} -> summary."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    obs = doc.get("observers") or []
    items = {}
    for fid, label in FEEDBACK_FORM:
        xs = [o["scores"][fid] for o in obs if isinstance(o.get("scores", {}).get(fid), (int, float))]
        items[fid] = {"item": label, "n": len(xs), "mean": round(statistics.fmean(xs), 2) if xs else None}
    low = [fid for fid, v in items.items() if v["mean"] is not None and v["mean"] < 4]
    return {"status": "received", "observers": len(obs), "items": items, "below_4": low,
            "comments": [{"name": o.get("name"), "role": o.get("role"), "text": o.get("comments", "")} for o in obs
                         if o.get("comments")]}


def readiness(r):
    """r: the parts of the build the gates read."""
    lint_ok = all(x["ok"] for x in r["lint11"])
    res = {
        "DR-01": (f"{sum(x['ok'] for x in r['verify'])}/{len(r['verify'])} artefact facts unchanged",
                  all(x["ok"] for x in r["verify"])),
        "DR-02": (f"{sum(x['ok'] for x in r['lint11'])}/{len(r['lint11'])} lint checks", lint_ok),
        "DR-03": (f"{sum(x['ok'] for x in r['lint_backup'])}/{len(r['lint_backup'])} backup checks; L1/L2 cover the bank",
                  all(x["ok"] for x in r["lint_backup"])),
        "DR-04": (f"{sum(x['ok'] for x in r['reh11'] if x['source'] != '-')}/"
                  f"{sum(x['source'] != '-' for x in r['reh11'])} scenes live with markers",
                  all(x["ok"] for x in r["reh11"] if x["source"] != "-")),
        "DR-05": (f"{sum(d['ok'] for d in r['drill'])}/{len(r['drill'])}", all(d["ok"] for d in r["drill"])),
        "DR-06": (f"overrun in {100 * r['mc11c']['p_overrun']:.1f}% of {r['mc11c']['runs']} sessions",
                  r["mc11c"]["p_overrun"] <= 0.10),
        "DR-07": (f"reserve {r['timing']['reserve_s']} s", r["timing"]["reserve_s"] >= RESERVE_S),
        "DR-08": (f"{r['qa11']['adequate_or_better']}/{r['qa11']['questions']} adequate or better; weighted mean "
                  f"{r['qa11']['weighted_mean']}", r["qa11"]["adequate_or_better"] == r["qa11"]["questions"]
                  and r["qa11"]["weighted_mean"] >= 75),
        "DR-09": (f"limits stated {r['qa11']['limits_stated']}; contradicted claims "
                  f"{sum(w['type'] == 'claim' for w in r['weak11'])}; L7 "
                  f"{'ok' if next(x['ok'] for x in r['lint11'] if x['id'] == 'L7') else 'failed'}",
                  r["qa11"]["limits_stated"].split("/")[0] == r["qa11"]["limits_stated"].split("/")[1]
                  and not any(w["type"] == "claim" for w in r["weak11"])
                  and next(x["ok"] for x in r["lint11"] if x["id"] == "L7")),
        "DR-10": (f"{sum(len(u['metrics']['jargon']) for u in r['units11'])} unexplained terms",
                  not any(u["metrics"]["jargon"] for u in r["units11"])),
        "DR-11": (f"{sum(w['severity'] == 'high' for w in r['weak11'])} high, "
                  f"{sum(w['severity'] == 'medium' for w in r['weak11'])} medium, "
                  f"{sum(w['severity'] == 'low' for w in r['weak11'])} low open",
                  not any(w["severity"] == "high" for w in r["weak11"])),
        "DR-12": (f"{sum(x['ok'] for x in r['doctor'])}/{len(r['doctor'])} doctor checks",
                  all(x["ok"] for x in r["doctor"])),
        "DR-13": ("restored" if r["restored"] else "NOT restored", bool(r["restored"])),
    }
    fb = r.get("feedback")
    if fb and fb.get("status") == "received":
        res["DR-14"] = (f"{fb['observers']} observers; below 4: {', '.join(fb['below_4']) or 'none'}", not fb["below_4"])
    else:
        res["DR-14"] = ("pending: no observer forms yet (export feedback_form.json, rebuild with --feedback)", None)
    rows = [{"id": gid, "gate": label, "blocking": blocking, "result": res[gid][0], "ok": res[gid][1]}
            for gid, label, blocking in GATES]
    blocking_fail = [x["id"] for x in rows if x["blocking"] and not x["ok"]]
    auto = [x for x in rows if x["blocking"]]
    if blocking_fail:
        decision = "NO-GO"
    elif rows[-1]["ok"] is None:
        decision = "GO - pending observer sign-off"
    elif rows[-1]["ok"]:
        decision = "GO"
    else:
        decision = "GO with observer actions"
    return {"gates": rows, "automated_passed": f"{sum(bool(x['ok']) for x in auto)}/{len(auto)}",
            "blocking_failed": blocking_fail, "decision": decision}


CUE_MEANING = {   # what to say a number means (plain words; overrides the fact book's internal label)
    "F-CANDS": "test candidates, panel decisions written before the run",
    "F-FINAL-A": "final outcome = the panel's (this release)",
    "F-FINAL-B": "the same on the previous release",
    "F-TECH": "technical round = panel: the weak spot",
    "F-HOLDOUT": "HR calibration group, unchanged (not a hold-out)",
    "F-KAPPA-A": "agreement beyond chance (0 chance, 1 perfect)",
    "F-KAPPA-B": "the same before the polish",
    "F-RESIDUAL-N": "test candidates still ending differently",
    "F-IMP-MAN-HRS": "people-hours per 100 applications by hand (model)",
    "F-IMP-AI-HRS": "people-hours per 100 applications with the AI (model)",
    "F-IMP-HRS": "people-hours saved a month (model)",
    "F-IMP-NET": "net saving, lakh rupees a month (model)",
    "F-CONSENT-ALT": "optional consent purposes with an alternative",
    "F-JDS": "job descriptions in the test set",
    "F-POP": "generated applicants for volume checks",
    "F-FLESCH-A": "reading ease of the recruiter card (easy)",
    "F-V1": "documented endpoints for an ATS",
    "F-SLO5": "pilot success line: agreement with the panel",
    "F-RET-TRANS": "days transcripts are kept after the decision",
    "F-AIR": "adverse impact ratio, simulated (line: 0.8)",
}


def cue_card(book, qa11, v11):
    """The numbers a presenter should know without looking: the facts most used by the slides and answers."""
    d66 = day66()
    use = collections.Counter()
    for r in qa11["rows"]:
        e = next((x for x in v11["qa"] if x["id"] == r["answer_id"]), None)
        if e:
            use.update(m.group(1) for m in d66.PLACEHOLDER.finditer(e["a"]))
    for s in v11["deck"]:
        use.update(m.group(1) for t in [s["headline"], *s["body"]] for m in d66.PLACEHOLDER.finditer(t))
    rows = []
    for fid, n in use.most_common():
        f = book.facts.get(fid)
        if f is None or ":" in fid or fid in ("F-RELEASE", "F-PILOT-W", "F-IMP-TOP", "F-SCENE-MAX"):
            continue
        rows.append({"fact": fid, "say": f["text"], "meaning": CUE_MEANING.get(fid, f["label"]), "uses": n})
        if len(rows) == 14:
            break
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# 9) Export
# ---------------------------------------------------------------------------------------------------------------------
def export(built, out_dir, narrate=False):
    d66 = day66()
    ip = built["improved_presentation"]
    with open(os.path.join(find_root(), *EXTRA_SOURCES["d66"]), encoding="utf-8") as f:
        diagrams = json.load(f)["flowcharts_diagrams"]["diagrams"]
    pack = {"release": built["release"],
            "presentation_deck": {"slides": ip["slides_v11"] + ip["backup_slides"]},
            "demo_script": dict(ip["demo_script_v11"], fallback=built["final_demo_readiness"]["fallback"]),
            "flowcharts_diagrams": {"diagrams": diagrams}}
    with patched(d66, QA_BUDGET_S=ip["timing"]["qa_budget_s"]):
        written = d66.export(pack, out_dir)
    os.replace(os.path.join(out_dir, "deck.md"), os.path.join(out_dir, "deck_v11.md"))
    os.replace(os.path.join(out_dir, "demo_script.md"), os.path.join(out_dir, "demo_script_v11.md"))
    lines = ["# Q&A cards (v1.1)", ""]
    for e in ip["qa_v11"]:
        lines += [f"## {e['id']} {e['q']}", "", e["a"], "", f"*Backup slide: {e['slide']}; asked as: "
                  f"{', '.join(e.get('tags', []))}*", ""]
    with open(os.path.join(out_dir, "qa_cards.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    fr = built["final_demo_readiness"]
    lines = [f"CUE CARD - {built['release']}", "=" * 60, ""]
    lines += [f"{c['say']:>16}  {c['meaning']}" for c in fr["cue_card"]]
    lines += ["", "CHECKPOINTS (late = apply the cut, nothing else)"]
    lines += [f"  {c['checkpoint']} at {c['planned']} (late after {c['late_after']}): {c['if_late']}"
              for c in ip["timing"]["checkpoints"]]
    lines += ["", "ANSWER FRAME: answer first - one number - the limit - stop (under 40 s)"]
    with open(os.path.join(out_dir, "cue_card.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    form = {"form": "Zecpath mock demo - observer feedback", "scale": "1 = disagree .. 5 = agree",
            "items": [{"id": i, "item": t} for i, t in FEEDBACK_FORM],
            "observers": [{"name": "", "role": "", "scores": {i: None for i, _ in FEEDBACK_FORM}, "comments": ""}]}
    with open(os.path.join(out_dir, "feedback_form.json"), "w", encoding="utf-8") as f:
        json.dump(form, f, indent=1)
    written = [w.replace("deck.md", "deck_v11.md").replace("demo_script.md", "demo_script_v11.md") for w in written]
    written += ["qa_cards.md", "cue_card.txt", "feedback_form.json"]
    if narrate:
        wav_dir = os.path.join(out_dir, "narration")
        n = Narrator(keep_dir=wav_dir)
        texts = {s["id"]: s["notes"] for s in ip["slides_v11"]}
        n.measure(texts)
        for k, t in texts.items():          # name the WAVs by slide
            src = os.path.join(wav_dir, sha16(speakable(t)) + ".wav")
            if os.path.isfile(src):
                os.replace(src, os.path.join(wav_dir, f"{k}.wav"))
        for junk in ("narrate.ps1", "jobs.json"):
            with contextlib.suppress(OSError):
                os.remove(os.path.join(wav_dir, junk))
        written.append(f"narration/ ({len(texts)} .wav, {n.info()['source']})")
    return written


# ---------------------------------------------------------------------------------------------------------------------
# 10) Self-tests
# ---------------------------------------------------------------------------------------------------------------------
SELFTESTS = []


def selftest_case(fn):
    SELFTESTS.append(fn)
    return fn


@selftest_case
def t_retriever(ctx):
    r = Retriever(["how long is candidate data kept before deletion", "what does the ai cost per application",
                   "who maintains the system after the developer leaves"])
    s = r.query("When does applicant data get deleted?")
    t = r.query("zebra crossing weather")
    return s.index(max(s)) == 0 and max(t) == 0.0, f"paraphrase finds its document ({max(s):.2f}); nonsense scores 0"


@selftest_case
def t_rubric(ctx):
    q = Q_BY_ID["TA-4"]
    good = {"source": "prepared", "raw": "No. {F-CANDS} profiles; the panel decided before the run; a pilot follows.",
            "text": "No. Eighteen profiles were written; the panel decided before the run; a pilot follows."}
    brag = {"source": "prepared", "raw": "{F-CANDS} profiles match the panel before release.",
            "text": "Eighteen profiles match the panel before release."}
    g1, g2 = grade(q, good, 12), grade(q, brag, 12)
    g3 = grade(q, {"source": "gap", "raw": "", "text": ""}, 0)
    return g1["score"] >= 75 and g2["score"] <= 54 and not g2["honest"] and g3["score"] == 0, \
        f"answer {g1['score']}, no limit capped at {g2['score']}, gap {g3['score']}"


@selftest_case
def t_jargon(ctx):
    a = dict(jargon("Cohen's kappa rose to 0.72."))
    b = dict(jargon("Kappa, where zero means chance, rose to 0.72."))
    c = dict(jargon("Rule R6 decided, which means the fit was low."))
    return a == {"kappa": False} and b == {"kappa": True} and c == {"rule code": False}, \
        "gloss in the same sentence explains a term; rule codes never pass"


@selftest_case
def t_numbers(ctx):
    n = numbers("DS07 got 15/18 on v2, ₹4.5 lakh, p95 4.4 ms, release 1.2.0-rc1, 2,000 a month, 0.72.")
    return n == ["15/18", "₹4.5", "4.4", "2,000", "0.72"], f"counted {n}"


@selftest_case
def t_deck_swap_restores(ctx):
    d66 = day66()
    before = (d66.DECK, d66.SCENES, d66.QA, d66.TALK_BUDGET_S)
    with deck_version(ctx["v11"]):
        swapped = d66.DECK is not before[0] and d66.QA is ctx["v11"]["qa"]
    return swapped and (d66.DECK, d66.SCENES, d66.QA, d66.TALK_BUDGET_S) == before, "Day 66 tables swapped and restored"


@selftest_case
def t_monte_carlo(ctx):
    s = ctx["session"]
    a = s.monte_carlo(1080, n=300, seed=1)
    b = s.monte_carlo(1080, n=300, seed=1)
    c = s.monte_carlo(1080, n=300, seed=1, policy=True)
    return a == b and c["total"]["p90"] <= a["total"]["p90"], \
        f"same seed same result; cut plan P90 {c['total']['p90']} <= {a['total']['p90']}"


@selftest_case
def t_v11_static_lint(ctx):
    d66 = day66()
    with deck_version(ctx["v11"]):
        rows = d66.lint(ctx["book"])
    bad = [r["id"] for r in rows if not r["ok"]]
    return not bad, f"{len(rows) - len(bad)}/{len(rows)} static lint checks on v1.1 {bad or ''}"


@selftest_case
def t_narrator_fallback(ctx):
    n = Narrator(enabled=False)
    s = n.measure({"a": "One short sentence. And another one."})
    return s["a"] > 1 and n.source == "estimate", f"estimate {s['a']} s without the speech engine"


@selftest_case
def t_feedback_intake(ctx):
    path = os.path.join(tempfile.gettempdir(), f"zecpath67_fb_{os.getpid()}.json")
    obs = [{"name": "A", "scores": {i: 5 for i, _ in FEEDBACK_FORM}},
           {"name": "B", "scores": dict({i: 4 for i, _ in FEEDBACK_FORM}, **{"FB-04": 2}), "comments": "too many numbers"}]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"observers": obs}, f)
    try:
        fb = read_feedback(path)
    finally:
        os.remove(path)
    return fb["below_4"] == ["FB-04"] and fb["items"]["FB-04"]["mean"] == 3.5, "low item found (FB-04 3.5)"


@selftest_case
def t_extra_fact_verify(ctx):
    book = ctx["book"]
    stored = copy.deepcopy(book.facts)
    stored["F-RET-VIDEO"]["text"] = "70"
    rows = verify_facts(book, stored)
    return [r["fact"] for r in rows if not r["ok"]] == ["F-RET-VIDEO"], "verify covers the new facts too"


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
# 11) Build
# ---------------------------------------------------------------------------------------------------------------------
def explanation_table(us, timeline):
    secs = {r["item"]: r for r in timeline["rows"]}
    rows = []
    for u in us:
        if u["kind"] != "notes" or u["slide"] not in secs:
            continue
        m = u["metrics"]
        rows.append({"slide": u["slide"], "words": m["words"], "spoken_s": secs[u["slide"]]["spoken_s"],
                     "flesch": m["flesch"], "numbers": m["numbers"], "numbers_per_100w": m["numbers_per_100w"],
                     "max_sentence": m["max_sentence"], "jargon": m["jargon"]})
    return rows


def compare(sc10, sc11, qa10, qa11, mc10, mc11c, tl10, tl11, w10, w11, us10, us11):
    spoken = lambda us: [u["metrics"] for u in us if u["kind"] in ("notes", "says")]
    med = lambda xs: round(statistics.median(xs), 1)
    rows = [
        ("Median reading ease of spoken text (Flesch)", med([m["flesch"] for m in spoken(us10)]),
         med([m["flesch"] for m in spoken(us11)])),
        ("Unexplained jargon terms (slides, notes, scenes, answers)", sum(len(u["metrics"]["jargon"]) for u in us10),
         sum(len(u["metrics"]["jargon"]) for u in us11)),
        ("Sentences over 30 words in spoken text", sum(m["long_sentences"] for m in spoken(us10)),
         sum(m["long_sentences"] for m in spoken(us11))),
        ("Most numbers in one spoken sentence", max(m["max_numbers_sentence"] for m in spoken(us10)),
         max(m["max_numbers_sentence"] for m in spoken(us11))),
        ("Mock session, base case (min:s)", mmss(tl10["total_s"]), mmss(tl11["total_s"])),
        ("Talk overruns its budget (share of mock sessions)", f"{100 * mc10['p_overrun']:.1f}%",
         f"{100 * mc11c['p_overrun']:.1f}%"),
        ("Talk time P90 (min:s)", mmss(mc10["total"]["p90"]), mmss(mc11c["total"]["p90"])),
        ("Q&A slot (min:s)", mmss(SLOT_S - mc10["talk_budget_s"]), mmss(SLOT_S - mc11c["talk_budget_s"])),
        ("Stakeholder questions answered adequately or better", f"{qa10['adequate_or_better']}/{qa10['questions']}",
         f"{qa11['adequate_or_better']}/{qa11['questions']}"),
        ("Q&A weighted mean score", qa10["weighted_mean"], qa11["weighted_mean"]),
        ("Questions with no answer at all (gaps)", qa10["grades"].get("gap", 0), qa11["grades"].get("gap", 0)),
        ("Limits stated where needed", qa10["limits_stated"], qa11["limits_stated"]),
        ("Mean spoken answer (s)", qa10["mean_answer_s"], qa11["mean_answer_s"]),
        ("Paraphrases that find the same answer", f"{qa10['paraphrase_stable']}/{qa10['questions']}",
         f"{qa11['paraphrase_stable']}/{qa11['questions']}"),
        ("Weak areas: high / medium / low", "/".join(str(sum(w["severity"] == s for w in w10)) for s in SEV_RANK),
         "/".join(str(sum(w["severity"] == s for w in w11)) for s in SEV_RANK)),
    ]
    rows += [(f"Scorecard: {k.replace('_', ' ')}", sc10[k], sc11[k]) for k in sc10]
    return [{"metric": m, "v10": a, "v11": b} for m, a, b in rows]


def build(path=None, write=True, verbose=True, narrate=True, feedback=None):
    t_start = time.perf_counter()
    say = (lambda m: print("  " + m, flush=True)) if verbose else (lambda m: None)
    root = find_root()
    d66 = day66()
    book, impact, diagrams, repo_info = make_book(root)
    stored66 = {f["id"]: f for f in book.docs["d66"]["presentation_deck"]["facts"]}
    verify66 = verify_facts(book, stored66)          # are the Day 66 slide numbers still true today?
    book.add_live("F-VERIFIED", "Day 66 slide numbers re-checked against their source files in this build",
                  sum(r["ok"] for r in verify66), f"{sum(r['ok'] for r in verify66)}", "verify_facts (Day 66 FactBook)")
    say(f"facts: {len(book.facts)} ({len(EXTRA_FACTS)} new); Day 66 facts still true {sum(r['ok'] for r in verify66)}/"
        f"{len(verify66)}; deck {len(d66.DECK)} slides, {len(d66.SCENES)} scenes, {len(d66.QA)} prepared answers")
    narr = Narrator(enabled=narrate)
    v10 = version_v10()

    # 1) mock session on the live release: Day 66's script, scene by scene
    say("mock session: loading release 1.2.0-rc1 once and running the Day 66 scenes ...")
    P = d66.Presenter(book).setup()
    with deck_version(v10):
        reh10 = d66.rehearse(P, book)
    live10 = [r for r in reh10 if r["source"] != "-"]
    compute = {r["scene"]: r["compute_s"] for r in live10}
    s10 = MockSession(v10, book, narr, compute)
    tl10 = s10.timeline()
    mc10 = s10.monte_carlo(v10["talk_budget_s"])
    say(f"mock v1.0: {sum(r['ok'] for r in live10)}/{len(live10)} scenes live; base run {mmss(tl10['total_s'])} of "
        f"{mmss(v10['talk_budget_s'])}; overrun in {100 * mc10['p_overrun']:.1f}% of {MC_RUNS} sessions "
        f"(narration: {narr.source})")
    qa10 = QASimulation(book, narr).run(v10)
    us10 = units(book, v10)
    w10 = weak_areas(us10, mc10, qa10, v10, book)
    say(f"stakeholder Q&A v1.0: mean {qa10['weighted_mean']}, {qa10['adequate_or_better']}/{qa10['questions']} adequate+, "
        f"gaps {qa10['grades'].get('gap', 0)}; weak areas {len(w10)}")

    # 2) improved presentation: revisions, then re-timing from its own mock session
    v11d = version_v11_draft(book)
    s11d = MockSession(v11d, book, narr, compute)
    mc11d = s11d.monte_carlo(v11d["talk_budget_s"])
    v11, budget_rows = retime(v11d, mc11d)
    s11 = MockSession(v11, book, narr, compute)
    talk, trace = talk_budget(s11, d66.TALK_BUDGET_S)
    v11["talk_budget_s"], v11["qa_budget_s"] = talk, SLOT_S - talk
    timing = {"rows": budget_rows, "planned_s": v11["planned_s"], "reserve_s": talk - v11["planned_s"],
              "talk_budget_s": talk, "qa_budget_s": SLOT_S - talk, "search": trace,
              "rule": "slide and scene budgets = P50 of the modelled time, rounded up to 5 s; one shared reserve; talk "
                      "budget = smallest 30-s step (>= plan + "
                      f"{RESERVE_S} s) that ends on time in >= 90% of mock sessions with the cut plan; Q&A gets the "
                      f"rest of the {SLOT_S // 60}-minute slot"}
    tl11 = s11.timeline()
    mc11 = s11.monte_carlo(talk)
    mc11c = s11.monte_carlo(talk, policy=True)
    P.api = P.S.api()                                    # a clean result store for the second rehearsal
    with deck_version(v11):
        reh11 = d66.rehearse(P, book)
        with patched(d66, FACTS=d66.FACTS + EXTRA_FACTS):   # FD-4 re-verifies every fact, the new ones included
            drill = d66.failure_drill(P, book)
    restored = P.close()
    live11 = [r for r in reh11 if r["source"] != "-"]
    scene_max = max(r["compute_s"] for r in live10 + live11)
    book.add_live("F-SCENE-MAX", "slowest live scene in presenter mode (s)", scene_max, f"{max(1, math.ceil(scene_max))}",
                  "Day 67 rehearsal on the live release")
    book.add_live("F-LOAD-S", "one-time release load in presenter mode (s)", P.load_s, f"{P.load_s:.0f}",
                  "Day 67 rehearsal")
    book.add_live("F-REH", "scenes rehearsed live with every marker", sum(r["ok"] for r in live11),
                  f"{sum(r['ok'] for r in live11)}/{len(live11)}", "Day 67 rehearsal (v1.1 script)")
    with deck_version(v10):
        lint10 = d66.lint(book, reh10)
    with deck_version(v11):
        lint11 = d66.lint(book, reh11)
        slides11 = d66.render_deck(book)
        script11 = d66.render_script(book, reh11)
    backup11 = [dict(b, headline=book.fill(b["headline"]), body=[book.fill(x) for x in b["body"]],
                     notes=book.fill(b["notes"]), footnote="", tiles=[], notes_words=d66.words(book.fill(b["notes"])),
                     covers=[], facts=sorted({m.group(1) for t in [b["headline"], *b["body"]]
                                              for m in d66.PLACEHOLDER.finditer(t)})) for b in v11["backup"]]
    lb = lint_backup(book, v11["backup"])
    qa11 = QASimulation(book, narr).run(v11)
    us11 = units(book, v11)
    w11 = weak_areas(us11, mc11c, qa11, v11, book)
    keys11 = {w["key"] for w in w11}
    for w in w10:
        w["status"] = "open" if w["key"] in keys11 else "fixed"
        w["fix"] = fix_for(w)
    say(f"v1.1: lint {sum(r['ok'] for r in lint11)}/{len(lint11)}; base run {mmss(tl11['total_s'])}, talk budget "
        f"{mmss(v11['talk_budget_s'])} + Q&A {mmss(v11['qa_budget_s'])}; overrun {100 * mc11c['p_overrun']:.1f}% with "
        f"the cut plan; Q&A mean {qa11['weighted_mean']}; weak areas {len(w10)} -> {len(w11)} "
        f"({sum(w['status'] == 'fixed' for w in w10)} fixed)")

    # 3) readiness
    sc10, sc11 = scorecard(us10, mc10, qa10, reh10), scorecard(us11, mc11c, qa11, reh11)
    verify_rows = verify66 + verify_facts(book, {k: v for k, v in book.facts.items() if any(k == e[0] for e in EXTRA_FACTS)})
    doctor_rows = [r for r in d66.doctor(root)]
    fb = read_feedback(feedback) if feedback else {"status": "pending", "observers": 0}
    if fb.get("status") == "received":
        for fid in fb["below_4"]:
            w11.append({"key": f"observer:{fid}", "type": "observer", "where": fid, "slide": None, "detail": "",
                        "evidence": f"observers rate '{fb['items'][fid]['item']}' {fb['items'][fid]['mean']} of 5",
                        "severity": "medium", "id": f"W-{len(w11) + 1:02d}"})
    ready = readiness({"verify": verify_rows, "lint11": lint11, "lint_backup": lb, "reh11": reh11, "drill": drill,
                       "mc11c": mc11c, "timing": timing, "qa11": qa11, "units11": us11, "weak11": w11,
                       "doctor": doctor_rows, "restored": restored, "feedback": fb})
    cps = checkpoints(v11, s11, mc11, mc11c)
    ros = [dict(r) for r in script11["run_of_show"]]
    ros.insert(len(ros) - 1, {"at": mmss(v11["planned_s"]), "item": "Reserve", "what": "buffer, used pro rata at the "
                              "checkpoints", "seconds": timing["reserve_s"], "mode": "-"})
    ros[-1]["at"] = mmss(talk)
    script11["run_of_show"] = ros
    cut_savings = []
    base = s11.base
    for c in CUTS:
        if c.get("scene"):
            sc = next(x for x in v11["scenes"] if x["id"] == c["scene"])
            full, cut = sum(s11.scene_parts(sc, base).values()), c["mention_s"]
        else:
            sl = next(x for x in v11["deck"] if x["id"] == c["slide"])
            full, cut = sum(s11.slide_parts(sl, base).values()), sum(s11.slide_parts(sl, base, cuts={c["id"]}).values())
        cut_savings.append(dict(c, saves_s=round(full - cut, 1)))
    ctx = {"book": book, "v11": v11, "session": s11}
    selftests = run_selftests(ctx, verbose=verbose)
    fallback = {sc["id"]: d66.fallback_text(book, sc) for sc in v11["scenes"] if sc["action"][0] not in ("none", "setup")}
    cmp_rows = compare(sc10, sc11, qa10, qa11, mc10, mc11c, tl10, tl11, w10, w11, us10, us11)
    revisions = []
    for sid, rev in REVISIONS.items():
        old = d66.SLIDE_BY_ID[sid]
        changed = [k for k in ("headline", "body", "footnote", "tiles", "notes") if k in rev and rev[k] != old.get(k)]
        m0 = text_metrics(book.fill(old["notes"]))
        m1 = text_metrics(book.fill(rev.get("notes", old["notes"])))
        revisions.append({"slide": sid, "title": old["title"], "changed": changed, "fixes": rev["fixes"],
                          "seconds": f"{old['seconds']} -> {next(s['seconds'] for s in v11['deck'] if s['id'] == sid)}",
                          "flesch": f"{m0['flesch']} -> {m1['flesch']}",
                          "numbers": f"{m0['numbers']} -> {m1['numbers']}",
                          "jargon": f"{len(m0['jargon'])} -> {len(m1['jargon'])}",
                          "words": f"{m0['words']} -> {m1['words']}"})
    delivery = [{"id": i, "key": k, "label": l, "low": lo, "base": b, "high": hi, "unit": u}
                for i, k, l, lo, b, hi, u in DELIVERY]
    summary = {
        "release": book.docs["d65"]["release"], "narration": narr.info()["source"],
        "mock_v10_base": mmss(tl10["total_s"]), "mock_v10_p_overrun": mc10["p_overrun"],
        "mock_v10_p90": mmss(mc10["total"]["p90"]), "scenes_live_v10": f"{sum(r['ok'] for r in live10)}/{len(live10)}",
        "qa_v10_mean": qa10["weighted_mean"], "qa_v10_adequate": f"{qa10['adequate_or_better']}/{qa10['questions']}",
        "qa_v10_gaps": qa10["grades"].get("gap", 0), "weak_areas_v10": len(w10),
        "weak_areas_v10_high": sum(w["severity"] == "high" for w in w10),
        "weak_areas_fixed": sum(w["status"] == "fixed" for w in w10),
        "weak_areas_v11": len(w11), "weak_areas_v11_high": sum(w["severity"] == "high" for w in w11),
        "slides_revised": len(REVISIONS), "scene_lines_revised": len(SCENE_REVISIONS), "qa_v11": len(QA_V11),
        "backup_slides": len(BACKUP), "talk_budget_v11": mmss(v11["talk_budget_s"]),
        "qa_slot_v11": mmss(v11["qa_budget_s"]), "reserve_s": timing["reserve_s"],
        "mock_v11_base": mmss(tl11["total_s"]), "mock_v11_p_overrun_with_cuts": mc11c["p_overrun"],
        "mock_v11_p_overrun_no_cuts": mc11["p_overrun"], "mock_v11_p90": mmss(mc11c["total"]["p90"]),
        "qa_v11_mean": qa11["weighted_mean"], "qa_v11_adequate": f"{qa11['adequate_or_better']}/{qa11['questions']}",
        "lint_v11": f"{sum(r['ok'] for r in lint11)}/{len(lint11)}",
        "scenes_live_v11": f"{sum(r['ok'] for r in live11)}/{len(live11)}",
        "failure_drill": f"{sum(d['ok'] for d in drill)}/{len(drill)}",
        "readiness": ready["decision"], "gates_automated": ready["automated_passed"],
        "selftests": f"{sum(r['ok'] for r in selftests)}/{len(selftests)}",
    }
    out = {
        "schema": SPEC_ID, "version": VERSION, "as_of": AS_OF, "release": book.docs["d65"]["release"],
        "generated_by": "mock_demo_day.py",
        "builds_on": {"day66_module": "/".join(DAY66), "artefacts": book.meta},
        "summary": summary,
        "deliverables": {"demo_feedback_report": "mock session, stakeholder Q&A, explanation audit, weak areas",
                         "improved_presentation": "deck v1.1, scene lines, Q&A bank, backup slides, re-timed flow",
                         "final_demo_readiness": "gates, scorecard, decision, checklist, contingencies, cue card"},
        "demo_feedback_report": {
            "method": {"real": "live release for every scene (output and markers checked), fact book, measured "
                               "narration", "modelled": "presenter delivery T-01..T-10, stakeholders and questions, "
                                                        "answer rubric", "narration": narr.info(),
                       "rubric": grade.__doc__.strip().replace("\n", " ").replace("    ", " ")},
            "delivery_assumptions": delivery,
            "mock_session_v10": {"timeline": tl10, "monte_carlo": mc10,
                                 "rehearsal": [{k: v for k, v in r.items() if k != "output"} for r in reh10]},
            "stakeholders": STAKEHOLDERS,
            "questions": [{k: q[k] for k in ("id", "who", "slide", "kind", "limit", "q", "alt", "needs")} for q in QUESTIONS],
            "stakeholder_qa_v10": qa10, "explanation_v10": explanation_table(us10, tl10),
            "weak_areas": w10, "scorecard_v10": sc10, "lint_v10": lint10},
        "improved_presentation": {
            "revisions": revisions, "slides_v11": slides11, "backup_slides": backup11,
            "scene_lines_v11": {k: book.fill(v) for k, v in SCENE_REVISIONS.items()},
            "qa_v11": [dict(e, a=book.fill(e["a"])) for e in QA_V11], "demo_script_v11": script11,
            "timing": dict(timing, checkpoints=cps, cuts=cut_savings, late_tolerance_s=LATE_TOL_S),
            "mock_session_v11": {"timeline": tl11, "monte_carlo": mc11, "monte_carlo_with_cuts": mc11c,
                                 "rehearsal": [{k: v for k, v in r.items() if k != "output"} for r in reh11]},
            "stakeholder_qa_v11": qa11, "explanation_v11": explanation_table(us11, tl11), "weak_areas_v11": w11,
            "lint_v11": lint11, "lint_backup": lb, "comparison": cmp_rows},
        "final_demo_readiness": dict(ready, scorecard={"v10": sc10, "v11": sc11}, checklist=[{"when": a, "do": b}
                                                                                             for a, b in CHECKLIST],
                                     contingencies=[{"id": a, "if": b, "do": c, "cost": d} for a, b, c, d in CONTINGENCIES],
                                     cue_card=cue_card(book, qa11, v11), feedback_form=[{"id": i, "item": t}
                                                                                        for i, t in FEEDBACK_FORM],
                                     observer_feedback=fb, failure_drill=drill, doctor=doctor_rows,
                                     facts_verified=f"{sum(r['ok'] for r in verify_rows)}/{len(verify_rows)}",
                                     release_restored=restored, fallback=fallback,
                                     presenter={"load_s": P.load_s, "warm_s": P.warm_s, "scene_max_s": scene_max}),
        "facts": book.table(),
        "selftest": selftests,
        "build_seconds": round(time.perf_counter() - t_start, 1),
    }
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_67"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False, default=str)
        say(f"readiness: {ready['decision']} ({ready['automated_passed']} automated gates); self-tests "
            f"{summary['selftests']}")
        say(f"wrote {path} ({os.path.getsize(path) // 1024} KB) in {out['build_seconds']} s")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 12) CLI
# ---------------------------------------------------------------------------------------------------------------------
def load_built():
    path = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_67"), OUT_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def static_ctx():
    """Fact book and v1.1 without the live release or the Day 62 scan (for --ask, --practice, --selftest)."""
    book, _imp, _d, _r = make_book(find_root(), scan=False)
    for fid in ("F-MODULES", "F-LINES", "F-EDGES", "F-DAYS", "F-LAYERS"):
        f = next((x for x in book.docs["d66"]["presentation_deck"]["facts"] if x["id"] == fid), None)
        if f:
            book.add_live(fid, f["label"], f["value"], f["text"], "stored Day 66 build")
    n = book.docs["d66"]["summary"]["facts_verified"].split("/")[0]
    book.add_live("F-VERIFIED", "Day 66 slide numbers verified (stored Day 66 build)", int(n), n, "stored Day 66 build")
    v11d = version_v11_draft(book)
    return book, v11d


def print_answer(q_text, book, v, narr, qrow=None):
    d66 = day66()
    bank = AnswerBank(book, v)
    a = bank.answer(q_text)
    secs = narr.measure({"x": a["text"]})["x"] * 1.1 if a["text"] else 0.0
    print(d66.wrap(f"Q: {q_text}", 100))
    if a["source"] == "gap":
        print("   no prepared answer and nothing close on a slide: say what is known, name the limit, offer a follow-up")
        return a, None
    print(d66.wrap(f"A ({a['source']} {a['id']}, similarity {a['sim']}, about {secs:.0f} s): {a['text']}", 100, "   "))
    if qrow:
        g = grade(qrow, a, secs)
        print(f"   rubric {g['score']} ({g['grade']}): coverage {g['coverage']}/40, evidence {g['evidence']}/20, "
              f"direct {g['direct']}/15, clarity {g['clarity']}/15, brevity {g['brevity']}/10"
              + ("" if g["honest"] else "  [states no limit]"))
        return a, g
    return a, None


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Day 67 mock demo day: feedback report, improved deck, readiness")
    ap.add_argument("--session", action="store_true")
    ap.add_argument("--qa", nargs="?", const="all", metavar="ROLE")
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--readiness", action="store_true")
    ap.add_argument("--cuecard", action="store_true")
    ap.add_argument("--ask", metavar="QUESTION")
    ap.add_argument("--practice", type=int, metavar="N")
    ap.add_argument("--auto", action="store_true", help="with --practice: do not wait for Enter")
    ap.add_argument("--export", metavar="DIR")
    ap.add_argument("--narrate", action="store_true", help="with --export: also write narration WAVs of the v1.1 notes")
    ap.add_argument("--feedback", metavar="FILE")
    ap.add_argument("--no-narration", action="store_true")
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        d66 = day66()
        if a.doctor:
            rows = d66.doctor()
            rows.append({"check": "Windows speech engine for narration", "ok": Narrator().enabled,
                         "detail": "System.Speech via PowerShell" if Narrator().enabled else "word-count estimate"})
            for key, parts in EXTRA_SOURCES.items():
                rows.append({"check": f"artefact {key}", "ok": os.path.isfile(os.path.join(find_root(), *parts)),
                             "detail": "/".join(parts)})
            rows.append({"check": "Day 67 build present", "ok": load_built() is not None, "detail": OUT_FILE})
            for r in rows:
                print(f"  {'OK  ' if r['ok'] else 'WARN'} {r['check']}: {r['detail']}")
            return 0 if all(r["ok"] for r in rows if r["check"] not in ("Day 67 build present", "Day 66 build present")) else 1
        if a.selftest:
            book, v11d = static_ctx()
            narr = Narrator(enabled=False)
            s = MockSession(v11d, book, narr, {})
            rows = run_selftests({"book": book, "v11": v11d, "session": s})
            print(f"{sum(r['ok'] for r in rows)}/{len(rows)} self-tests passed")
            return 0 if all(r["ok"] for r in rows) else 1
        if a.ask or a.practice:
            book, v11d = static_ctx()
            narr = Narrator(enabled=False)
            if a.ask:
                print_answer(a.ask, book, v11d, narr)
                return 0
            rng = random.Random()
            picks = rng.sample(QUESTIONS, min(a.practice, len(QUESTIONS)))
            scores = []
            for i, q in enumerate(picks, 1):
                print("\n" + "=" * 100 + f"\n{i}/{len(picks)}  {STAKEHOLDERS[q['who']]['role']} asks:")
                print(d66.wrap(q["q"], 100, "   "))
                if not a.auto:
                    input("   [answer aloud, then press Enter for the model answer] ")
                _ans, g = print_answer(q["q"], book, v11d, narr, q)
                scores.append(g["score"] if g else 0.0)
            print(f"\nmodel answers average {statistics.fmean(scores):.1f}; aim for the answer first, one number, "
                  f"the limit, under {ANSWER_LIMIT_S} s")
            return 0
        if a.session or a.qa or a.weak or a.compare or a.timing or a.readiness or a.cuecard or a.export:
            built = load_built()
            if not built:
                print("run the full build first: python mock_demo_day.py")
                return 1
            fr, ip, rep = built["final_demo_readiness"], built["improved_presentation"], built["demo_feedback_report"]
            if a.session:
                for name, tl in (("v1.0 (Day 66)", rep["mock_session_v10"]["timeline"]),
                                 ("v1.1 (Day 67)", ip["mock_session_v11"]["timeline"])):
                    print(f"\nmock session {name}: base run {mmss(tl['total_s'])}, planned {mmss(tl['planned_s'])}")
                    for r in tl["rows"]:
                        print(f"  {mmss(r['start'])}  {r['item']} {r['title'][:30]:<30} {r['seconds']:>6.1f} s  budget "
                              f"{r['budget']:>4}  {r['delta']:+6.1f}")
                        for sc in r.get("scenes", []):
                            print(f"           {sc['scene']} {sc['title'][:40]:<40} {sc['seconds']:>6.1f} s  budget {sc['budget']}")
            if a.qa:
                rows10 = {r["id"]: r for r in rep["stakeholder_qa_v10"]["rows"]}
                for r in ip["stakeholder_qa_v11"]["rows"]:
                    if a.qa != "all" and r["who"] != a.qa.upper():
                        continue
                    r0 = rows10[r["id"]]
                    print(f"  {r['id']:<6} {r0['score']:>5} {r0['grade']:<9} -> {r['score']:>5} {r['grade']:<9} "
                          f"{r['answer_id'] or '-':<5} {r['q'][:62]}")
                print(f"weighted mean {rep['stakeholder_qa_v10']['weighted_mean']} -> {ip['stakeholder_qa_v11']['weighted_mean']}")
            if a.weak:
                for w in rep["weak_areas"]:
                    print(f"  {w['id']} {w['severity']:<6} {w['type']:<15} {w['where']:<10} {w['status']:<6} "
                          f"{w['fix']:<9} {w['evidence'][:58]}")
                print(f"open in v1.1: {len(ip['weak_areas_v11'])}")
                for w in ip["weak_areas_v11"]:
                    print(f"  {w['id']} {w['severity']:<6} {w['type']:<15} {w['where']:<10} {w['evidence'][:70]}")
            if a.compare:
                for r in ip["comparison"]:
                    print(f"  {r['metric']:<58} {str(r['v10']):>12} -> {str(r['v11']):<12}")
            if a.timing:
                t = ip["timing"]
                print(f"talk budget {mmss(t['talk_budget_s'])} (planned {mmss(t['planned_s'])} + reserve "
                      f"{t['reserve_s']} s), Q&A {mmss(t['qa_budget_s'])}; {t['rule']}")
                for r in ip["demo_script_v11"]["run_of_show"]:
                    print(f"  {r['at']}  {r['item']:<5} {r['what']:<34} {r['seconds']:>4} s")
                for c in t["checkpoints"]:
                    print(f"  checkpoint {c['checkpoint']} at {c['planned']} (late after {c['late_after']}): {c['if_late']}")
            if a.readiness:
                for g in fr["gates"]:
                    mark = "PASS" if g["ok"] else "WAIT" if g["ok"] is None else "FAIL"
                    print(f"  {mark} {g['id']} {g['gate'][:62]:<62} {g['result']}")
                print(f"decision: {fr['decision']}")
            if a.cuecard:
                for c in fr["cue_card"]:
                    print(f"  {c['say']:>18}  {c['meaning']}")
            if a.export:
                written = export(built, a.export, narrate=a.narrate)
                print(f"wrote {a.export}: {', '.join(written)}")
            return 0
        out = build(path=a.out, verbose=True, narrate=not a.no_narration, feedback=a.feedback)
        ok = out["summary"]["selftests"].split("/")[0] == out["summary"]["selftests"].split("/")[1] and \
            not out["final_demo_readiness"]["blocking_failed"]
        return 0 if ok else 1
    except SetupError as e:
        print(f"setup error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
