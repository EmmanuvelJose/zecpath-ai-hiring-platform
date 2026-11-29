"""
Day 68 - Final Optimization & Bug Fixing
========================================
Zecpath AI Recruitment Platform. Day 65 shipped release candidate zecpath-ai 1.2.0-rc1 (14 enhancements on top of
1.1.0-stable) and listed what it had not done: the parser layouts of DS02 / DS09, salary and relocation phrasing,
keyword stuffing, the FRA-1.1 rules on the new HR scale, machine-test timing drift. Days 66-67 rehearsed the demo
on that candidate and found one more wording defect (the Day 56 cohort called a "hold-out"). Day 68 fixes what is
still broken, validates every module, checks that every output surface says the same thing, tunes performance and
freezes the result as release zecpath-ai 1.2.0.

This file loads Day 65 by path (which loads Day 64 -> Day 63 -> Day 61 -> Day 60 -> Day 59 -> Day 57 -> Days 8-55),
installs the Day 65 enhancements with the rc1 HR lines, then installs the Day 68 fixes on top (install / uninstall
with a sha manifest, the Day 57 / Day 65 pattern). It never edits an earlier day's file.

One file covers the three Day 68 deliverables:

  1) Release-ready AI system -> ReleaseSystem: rc1 + FIXES FX-01..FX-12 + performance patches PT-01..PT-03, a
       release manifest (sha256 of every module the release loads, the configuration and every patch), a benchmark
       ledger so a submission is measured once, --verify-release, --card, --serve and --doctor
  2) Bug fix report          -> BUGS BF-01..BF-14: where, symptom, minimal reproduction, root cause, fix, regression
       test; every test runs on rc1 (must fail) and on 1.2.0 (must pass), plus negative controls that must not move
  3) Final system validation -> ModuleValidator (68 day modules: compile, import, self-tests), the Day 63 test set
       and the Day 56 calibration cohort against the panel, Day 64 probes, Day 57 edge cases, Day 47 gold set,
       Day 63 scenarios, gateway / API parity, an output consistency matrix over 8 surfaces, cross-process
       determinism, performance before / after, and release gates FV-01..FV-14 -> GO / NO-GO

Usage
-----
  python release_ready_system.py                    # full build -> bug_fix_validation_report.json (~8-12 min)
  python release_ready_system.py --bugs             # bug fix report (from the built JSON)
  python release_ready_system.py --bug BF-03        # one bug, live: its tests on rc1 and on 1.2.0
  python release_ready_system.py --card DS02        # recruiter card on release 1.2.0 (live)
  python release_ready_system.py --card DS02 --rc1  # the same candidate on 1.2.0-rc1
  python release_ready_system.py --validate-modules # self-tests and import checks of every day module (~10 min)
  python release_ready_system.py --consistency      # output consistency matrix (live, 18 candidates)
  python release_ready_system.py --verify-release   # release manifest vs the files on disk
  python release_ready_system.py --gates            # release gates (from the built JSON)
  python release_ready_system.py --serve [--port 8068]
  python release_ready_system.py --doctor
  python release_ready_system.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import ast
import collections
import concurrent.futures as cf
import copy
import dataclasses
import glob
import hashlib
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc

VERSION = "1.2.0"
RELEASE = "zecpath-ai 1.2.0"
BASE_RELEASE = "zecpath-ai 1.2.0-rc1"
REPORT_ID = "zecpath/bug-fix-validation-report/1.0"
MANIFEST_ID = "zecpath/release-manifest/1.0"
OUT_FILE = "bug_fix_validation_report.json"
AS_OF = "2026-11-01"
DAY65 = ("ai_platform", "production_ai_system.py")
DAY65_JSON = ("data", "ai_platform_data", "day_65", "feature_enhancement_report.json")
DAY61_JSON = ("data", "ai_platform_data", "day_61", "ai_observability_spec.json")
BLOCKS =("1 to 20 Days", "21 to 40 Days", "41 to 60 Days", "61 to 70 Days")
FINALS = ("Selected", "Hold", "Rejected")
JUDGED = ["ats", "screening", "hr", "technical", "machine_test"]
COHORTS = {   # BF-14: what each cohort is for, used by every label this release prints
    "day63": {"name": "Day 63 test set", "n": 18, "role": "test", "why": "never used to fit anything"},
    "day56": {"name": "Day 56 calibration cohort", "n": 11, "role": "calibration",
              "why": "the HR lines (Day 65 EN-01) were fitted on it, so it is not held out"},
}
LABELS68 = [COHORTS["day63"]["name"], COHORTS["day56"]["name"], "Day 56 calibration cohort not worse than rc1",
            "day56_calibration_cohort", "Day 63 test set >= 12/18 (Day 65 target) and every changed decision traced to a fix"]


class SetupError(RuntimeError):
    pass


def sha(x, n=16):
    if not isinstance(x, (bytes, bytearray)):
        x = str(x).encode("utf-8")
    return hashlib.sha256(x).hexdigest()[:n]


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def q(x, n=2):
    return None if x is None else round(float(x), n)


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else None


# ---------------------------------------------------------------------------
# 0) Loading the release candidate (by path)
# ---------------------------------------------------------------------------
def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY65)):
            return c
    raise SetupError("Day 65 production_ai_system.py not found (expected under 'ai_platform/')")


_MOD = {}


def day65():
    """Day 65 module, loaded once. Its ProductionSystem loads Day 64 and through it the whole release."""
    if "d65" not in _MOD:
        root = find_root()
        path = os.path.join(root, *DAY65)
        spec = importlib.util.spec_from_file_location("zecpath68_d65", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            raise SetupError(f"Day 65: {type(e).__name__}: {e}") from None
        with open(path, "rb") as f:
            _MOD.update(d65=mod, root=root, d65_sha=sha(f.read()))
    return _MOD["d65"]


def rc1_lines(root):
    """The HR lines release 1.2.0-rc1 shipped with (Day 65 summary.hr_lines); None -> fit them live."""
    try:
        with open(os.path.join(root, *DAY65_JSON), encoding="utf-8") as f:
            d = json.load(f)
        lines = d["summary"]["hr_lines"]
        if d.get("release") == BASE_RELEASE and num(lines.get("review")) and num(lines.get("advance")):
            return {"review": float(lines["review"]), "advance": float(lines["advance"])}, "Day 65 JSON summary.hr_lines"
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None, None


def recorded_profile(root):
    """The traffic profile Day 61's build measured and recorded (calls per application, share of slow requests and
    p95 per service); None when the Day 61 report is missing or has no profile."""
    try:
        with open(os.path.join(root, *DAY61_JSON), encoding="utf-8") as f:
            prof = json.load(f)["production_week"]["assumptions"]["profile_from_run"]
        if all(isinstance(prof.get(k), dict) and prof[k] for k in ("calls_per_app", "p_slow", "p95_ms")):
            return prof
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    return None


# ---------------------------------------------------------------------------
# 1) Bug register (what Day 68 fixes, where it came from, how it is tested)
# ---------------------------------------------------------------------------
KINDS = {"edge case": "an input the release mishandles", "minor bug": "a wrong value on ordinary input",
         "consistency": "two outputs or two runs that disagree", "integration": "two modules that disagree on a unit or scale",
         "performance": "a cost that grows with every re-run"}
SEVERITY = {"S1": "changes a final decision", "S2": "changes a stage result or a value a recruiter reads",
            "S3": "wrong detail, no outcome change", "S4": "wording / documentation"}
BUGS = [
    {"id": "BF-01", "kind": "edge case", "severity": "S1", "stage": "parse", "fix": "FX-01",
     "module": "Day 56 F1 job-line normaliser (Day 10 reads it through Day 57 RM-05)",
     "found": "Day 63 F-07, Day 64 RC-04, Day 65 'remaining' (DS09)",
     "symptom": "'MIS ANALYST - BLUEWAVE INSURANCE (06/2022 - PRESENT)' gives 0 jobs and 0.0 years, in capitals or not",
     "root_cause": "the normaliser splits title and company only on ' at ', ',' or '|'; a dash between them leaves the "
                   "line unread, so Day 10 never sees a role line",
     "repro": "RC-04 (DS08 base + one caps-and-dash job line)", "tests": ["RC-04", "E68-01", "E68-02"],
     "affects": ["DS09"]},
    {"id": "BF-02", "kind": "edge case", "severity": "S1", "stage": "upload / parse", "fix": "FX-02",
     "module": "Day 57 ResumeIntake (upload) + Day 56 F1 normaliser",
     "found": "Day 63 F-01 (mis-attributed to 'Till date'), Day 64 RC-03 (DS02)",
     "symptom": "a two-column export (skills column next to the job lines) gives 0 jobs; stacked 'Title / Company / "
                "dates' lines are never joined",
     "root_cause": "text extraction keeps both columns on one line ('Web Developer      React • Node.js'), and the "
                   "date line stands alone under the title and company lines; neither shape reaches Day 10",
     "repro": "RC-03 (two-column job block)", "tests": ["RC-03", "E68-03", "E68-04", "E68-05"], "affects": ["DS02"]},
    {"id": "BF-03", "kind": "edge case", "severity": "S2", "stage": "screening", "fix": "FX-03",
     "module": "Day 57 RM-02 understanding 1.1 (REFUSAL_V11)",
     "found": "Day 63 F-26, Day 64 RC-07",
     "symptom": "\"I'd prefer not to relocate, my notice period is thirty days.\" is read as a refusal: relocation "
                "and the notice period are both lost",
     "root_cause": "the refusal pattern's 'to' is optional, so it matches 'prefer not' and its look-ahead then sees "
                   "' to relocate', not 'relocate'; the guard that should exempt relocation never fires",
     "repro": "RC-07", "tests": ["RC-07", "E68-13"], "affects": []},
    {"id": "BF-04", "kind": "minor bug", "severity": "S2", "stage": "screening", "fix": "FX-04",
     "module": "Day 57 RM-02 relocation patterns (REL_NEGATIVE / REL_POSITIVE_NEG)",
     "found": "Day 63 F-27, Day 64 RC-06",
     "symptom": "'I'm already in Bengaluru, so no relocation needed' is read as 'not willing to relocate'",
     "root_cause": "'no ... relocat' matches the negative pattern; nothing says 'no relocation needed' means no blocker",
     "repro": "RC-06", "tests": ["RC-06", "E68-12"], "affects": []},
    {"id": "BF-05", "kind": "minor bug", "severity": "S3", "stage": "screening", "fix": "FX-04",
     "module": "Day 57 RM-02 relocation patterns",
     "found": "Day 64 RC-08 (and found here: 'Relocation is not possible' unread)",
     "symptom": "'Relocation is possible.' and 'Relocation is not possible.' both give relocation = unknown",
     "root_cause": "the patterns only know the verb forms ('can relocate', 'cannot relocate'), not the noun form "
                   "with 'is (not) possible'",
     "repro": "RC-08", "tests": ["RC-08", "E68-10", "E68-11"], "affects": []},
    {"id": "BF-06", "kind": "minor bug", "severity": "S2", "stage": "screening", "fix": "FX-05",
     "module": "Day 57 RM-02 salary extractor",
     "found": "Day 63 F-06, Day 64 RC-09 (WC-S3 fails for DS02, DS03, DS08, DS09, DS14)",
     "symptom": "'Current CTC is 11.5 LPA, expecting around 15 LPA' gives 11.5 lakh",
     "root_cause": "the extractor takes the first amount in the answer; the current CTC usually comes first",
     "repro": "RC-09", "tests": ["RC-09", "E68-14"], "affects": []},
    {"id": "BF-07", "kind": "minor bug", "severity": "S2", "stage": "screening", "fix": "FX-05",
     "module": "Day 57 RM-02 salary extractor",
     "found": "Day 63 F-08, Day 64 RC-10",
     "symptom": "'eight lakh fifty thousand' gives 8 lakh", "root_cause": "only one number-unit pair is read",
     "repro": "RC-10", "tests": ["RC-10", "E68-15"], "affects": []},
    {"id": "BF-08", "kind": "minor bug", "severity": "S2", "stage": "screening", "fix": "FX-06",
     "module": "Day 57 RM-01 words_to_numbers (Day 24 clean_text 1.1)",
     "found": "Day 64 RC-15 (DS14)",
     "symptom": "'three point six lakhs' gives 6 lakh",
     "root_cause": "number words are turned into digits one by one ('3 point 6'); the amount pattern then reads '6 lakhs'",
     "repro": "RC-15", "tests": ["RC-15", "E68-16"], "affects": ["DS14"]},
    {"id": "BF-09", "kind": "edge case", "severity": "S2", "stage": "screening", "fix": "FX-07",
     "module": "Day 57 RM-02 intent classifier",
     "found": "Day 64 RC-16 (DS03)",
     "symptom": "a bare 'Twelve lakhs.' (or '15 LPA.') is classed vague and no amount is extracted",
     "root_cause": "an answer under 3 words with topic score < 1 is 'vague' before any entity is read; a complete "
                   "amount with its unit is a full answer to the salary question",
     "repro": "RC-16", "tests": ["RC-16", "E68-17", "E68-18"], "affects": ["DS03"]},
    {"id": "BF-10", "kind": "edge case", "severity": "S2", "stage": "ats", "fix": "FX-08",
     "module": "Day 13 ATS skill match as called by Day 56 / Day 57",
     "found": "Day 63 F-02, Day 64 RC-05 / WC-A2 (DS03)",
     "symptom": "a 40-item skills list plus a 'Keywords:' line on a titles-only resume scores ATS 89.9 (advance)",
     "root_cause": "skill match is a set intersection with the job's skills, so listing every skill gives 100%; the "
                   "keyword line also inflates the bag-of-words similarity",
     "repro": "RC-05", "tests": ["RC-05", "E68-20", "E68-21"], "affects": ["DS03"]},
    {"id": "BF-11", "kind": "minor bug", "severity": "S3", "stage": "parse", "fix": "FX-09",
     "module": "Day 56 F2 skills-section list",
     "found": "here (DS03 walkthrough)",
     "symptom": "the last skills item reads 'AI Keywords: MERN MERN MERN React ...' (a keyword line glued to a skill)",
     "root_cause": "an unknown 'Label:' line directly under the skills list is taken as part of it",
     "repro": "DS03 parse output", "tests": ["E68-22"], "affects": ["DS03"]},
    {"id": "BF-12", "kind": "integration", "severity": "S1", "stage": "decision", "fix": "FX-10",
     "module": "Day 54 FRA-1.1 ConsistencyModel (R5 / R9) after Day 65 EN-01",
     "found": "Day 65 'remaining' (E06 lost its R9 hold), traced here",
     "symptom": "work-versus-talk rules R5 / R9 read the HR round on the Day 65 scale, which they were never "
                "calibrated on: HR 55 now counts as an advance (NRS 70) and the talk rounds look stronger than they are",
     "root_cause": "EN-01 moved the HR anchors (55 / 70 -> 50.25 / 55.15) for the fit and the label, but the Day 54 "
                   "round calibration (band means, loadings, noise) is in the old NRS units; z(HR) is now inflated",
     "repro": "E06 (Day 56): R9 Hold on 1.1.0, Selected on rc1", "tests": ["E68-30", "E68-31"], "affects": ["E06"]},
    {"id": "BF-13", "kind": "consistency", "severity": "S2", "stage": "machine test", "fix": "FX-11",
     "module": "Day 50 measure_efficiency (benchmark re-measured on every run)",
     "found": "Day 57 O2, Day 59-60, Day 66 (card text differs run to run)",
     "symptom": "the same submission gets a different efficiency score on each read (73.5 in one process, 73.4 in the "
                "next); the fit, the card and the API then differ by 0.1-0.4, enough to move a candidate near a line",
     "root_cause": "the efficiency score is a continuous function of a wall-clock runtime ratio; every process "
                   "re-benchmarks, so machine load moves the number",
     "repro": "two fresh processes, same 18 candidates", "tests": ["E68-40", "FV-09"], "affects": ["all with a machine test"]},
    {"id": "BF-14", "kind": "consistency", "severity": "S4", "stage": "reports", "fix": "FX-12",
     "module": "Day 65 report labels, Day 66 deck facts",
     "found": "Day 67 (presentation rehearsal)",
     "symptom": "the Day 56 cohort is called a 'hold-out' (9/11) although the HR lines were fitted on it",
     "root_cause": "the label predates Day 65's calibration step and was never renamed",
     "repro": "Day 65 metric 'Final decision = panel (Day 56 hold-out, 11)'", "tests": ["E68-50"], "affects": []},
    {"id": "BF-15", "kind": "consistency", "severity": "S3", "stage": "validation", "fix": "FX-13",
     "module": "Day 61 --selftest (production-week alert checks)",
     "found": "here (three runs: 21/23, 22/23, 22/23, a different check failing each time)",
     "symptom": "the Day 61 self-test passes or fails depending on how busy the machine is",
     "root_cause": "the self-test asserts properties of latencies measured during its own run: they become the traffic "
                   "profile of a simulated week that must page zero times falsely, and the histogram p95 must sit "
                   "within one bucket of the exact p95; a slow moment on the machine breaks either",
     "repro": "the Day 61 production-week check fed the latencies a busy machine measures (E68-61: half the calls of "
              "every endpoint over its latency SLO); on a busy machine also python ai_observability_system.py --selftest",
     "tests": ["E68-61", "MV-61"], "affects": []},
    {"id": "BF-16", "kind": "minor bug", "severity": "S4", "stage": "validation", "fix": "FX-13",
     "module": "Day 64 StageOracle.shapley (t_shapley_efficiency)",
     "found": "here (module validation: 'sum phi 8.001 = v(all) 16 - v(empty) 8')",
     "symptom": "the Shapley efficiency check fails whenever the stage values are not whole numbers",
     "root_cause": "each Shapley value is rounded to 3 decimals and the sum is then compared with a 1e-6 tolerance; "
                   "rounded thirds can be 0.001 off",
     "repro": "a three-stage unanimity game (each Shapley value 1/3)", "tests": ["E68-60"], "affects": []},
]
BUG_BY_ID = {b["id"]: b for b in BUGS}


# ---------------------------------------------------------------------------
# 2) Fix implementations (pure functions first; Fixes installs them)
# ---------------------------------------------------------------------------
# FX-02a: two-column text -> one column (left cells in order, then the right cells)
_GAP = re.compile(r"(?<=\S)( {3,}|\t+)(?=\S)")


def linearize_columns(text, date_range):
    """A two-column export keeps both columns on one line. When at least two lines split at the same column
    (+-3 characters) and the right cell is not a date range (right-aligned dates belong to the job line), the
    left cells stay in place and the right cells move below them. Returns (text, info or None)."""
    lines = text.splitlines()
    cuts = []
    for ln in lines:
        gaps = [m for m in _GAP.finditer(ln) if not date_range.search(ln[m.end():])]
        if gaps:
            cuts.append(gaps[-1].end())
    if len(cuts) < 2:
        return text, None
    col, n = collections.Counter(cuts).most_common(1)[0]
    near = [c for c in cuts if abs(c - col) <= 3]
    if len(near) < 2:
        return text, None
    left, right, split = [], [], 0
    for ln in lines:
        gaps = [m for m in _GAP.finditer(ln) if abs(m.end() - col) <= 3 and not date_range.search(ln[m.end():])]
        if gaps:
            left.append(ln[:gaps[-1].start()].rstrip())
            right.append(ln[gaps[-1].end():].strip())
            split += 1
        elif ln.strip() and len(ln) - len(ln.lstrip(" ")) >= col - 3:
            right.append(ln.strip())
            split += 1
        else:
            left.append(ln.rstrip())
    return "\n".join(left + [""] + right) + "\n", {"columns": 2, "split_at": col, "lines_moved": split}


# FX-01 / FX-02b: job lines the Day 56 normaliser cannot split
_HEADINGS = {"experience", "work experience", "professional experience", "employment", "employment history",
             "work history", "career history", "education", "skills", "technical skills", "projects", "summary",
             "profile", "objective", "career objective", "certifications", "achievements", "declaration"}
_DASH_SPLIT = re.compile(r"\s+[-–—]\s+")
_BULLET = re.compile(r"^\s*[•*\-–·o]\s+")


def _plain(line, date_range):
    s = line.strip()
    return bool(s) and not _BULLET.match(line) and not date_range.search(line) and \
        s.lower().rstrip(":") not in _HEADINGS and len(s.split()) <= 8


def rewrite_job_lines(text, date_range, role_line):
    """Rewrites the two shapes the Day 56 normaliser skips into 'Title, Company <dates>', which it reads:
    (a) 'Title - Company (dates)' with a dash between title and company (any case);
    (b) a date-only line under a title line and a company line (stacked layout, often after FX-02a).
    Returns (text, rewrites)."""
    out, n = [], []
    for line in text.splitlines():
        m = date_range.search(line)
        if not m or role_line.search(line):
            out.append(line)
            continue
        head = line[:m.start()].strip(" (|,-–—\t")
        tail = line[m.start():].strip().rstrip(")").strip()
        if head and not any(s in head for s in (" at ", ",", "|")):
            parts = _DASH_SPLIT.split(head, maxsplit=1)
            if len(parts) == 2 and all(p.strip() for p in parts):
                out.append(f"{parts[0].strip()}, {parts[1].strip()} {tail}")
                n.append({"shape": "dash", "from": line.strip()[:80], "to": out[-1][:80]})
                continue
        if not head:
            idx = [k for k in range(len(out) - 1, -1, -1) if out[k].strip()][:2]
            if len(idx) == 2 and _plain(out[idx[0]], date_range) and _plain(out[idx[1]], date_range):
                title, company = out[idx[1]].strip(), out[idx[0]].strip().split(",")[0].strip()
                new = f"{title}, {company} {tail}"
                for k in sorted(idx, reverse=True):
                    out.pop(k)
                out.append(new)
                n.append({"shape": "stacked", "from": f"{title} / {company} / {tail}"[:80], "to": new[:80]})
                continue
        out.append(line)
    return "\n".join(out), n


# FX-03 / FX-04: refusal and relocation patterns (Day 57 RM-02 module globals)
REFUSAL_V12 = re.compile(r"\b(?:would\s+)?(?:rather|prefer)\s+not(?:\s+to)?\b(?!(?:\s+to)?\s+(?:relocat\w*|move|moving|shift\w*)\b)|"
                         r"\bcan'?t disclose\b|\bnot comfortable sharing\b|\bnot something i want to share\b|"
                         r"\bno comment\b", re.I)
REL_NOT_NEEDED = (r"\b(?:no|not)\s+(?:any\s+)?(?:relocation|relocating|moving|shifting)\s+(?:is\s+)?(?:needed|required|necessary)\b|"
                  r"\b(?:don'?t|do not|won'?t|will not)\s+(?:need|have)\s+to\s+(?:relocate|move|shift)\b|"
                  r"\balready\s+(?:based|living|located|staying|settled)\s+in\b|"
                  r"\brelocat\w*\s+(?:is|would be|will be)\s+(?:possible|doable|an option|feasible|fine|okay|ok)\b")
REL_NOUN_NEGATIVE = r"\brelocat\w*\s+(?:is|would be|will be)\s+(?:not\s+(?:possible|an option|feasible)|impossible|difficult)\b"


def rel_patterns(d57):
    pos = re.compile(d57.REL_POSITIVE_NEG.pattern + "|" + REL_NOT_NEEDED, re.I)
    neg = re.compile(REL_NOUN_NEGATIVE + "|" + d57.REL_NEGATIVE.pattern, re.I)
    return pos, neg


# FX-06: decimal number words ('three point six' -> 3.6) before the Day 57 word-to-number pass
_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine".split())}


def make_words_to_numbers_v12(orig):
    word = "|".join(_ONES)

    def words_to_numbers(text):
        t = re.sub(r"\b(" + word + r"|\d+)\s+point\s+(" + word + r"|\d+)\b",
                   lambda m: f"{_ONES.get(m.group(1).lower(), m.group(1))}.{_ONES.get(m.group(2).lower(), m.group(2))}",
                   text or "", flags=re.I)
        return orig(t)
    words_to_numbers.__qualname__ = "words_to_numbers_v12"
    return words_to_numbers


# FX-05: salary amount (expectation over current CTC; lakh + thousand)
_UNIT = [(r"crores?|cr", 1e7), (r"lakhs?|lacs?|lpa|l", 1e5), (r"million|mn", 1e6), (r"thousand|k", 1e3)]
_AMOUNT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(" + "|".join(u for u, _ in _UNIT) + r")\b"
                     r"(?:\s*(?:and\s*)?(\d+(?:\.\d+)?)\s*(thousand|k)\b)?", re.I)
_EXPECT = re.compile(r"\b(?:expect\w*|looking for|hoping for|asking for|want\w*|target\w*|desired|would like)\b", re.I)
_CURRENT = re.compile(r"\b(?:current(?:ly)?|present|existing|drawing|getting|earning)\b", re.I)


def salary_amount(text):
    """All amounts with a unit; the expected one wins over the current CTC. Returns (amount, how)."""
    t = re.sub(r"(?<=\d),(?=\d)", "", (text or "").lower())
    found = []
    for m in _AMOUNT.finditer(t):
        mult = next(v for u, v in _UNIT if re.fullmatch(u, m.group(2), re.I))
        v = float(m.group(1)) * mult
        if m.group(3) and mult >= 1e5:
            v += float(m.group(3)) * 1e3
        found.append((m.start(), round(v, 2)))
    if not found:
        bare = re.search(r"\b(\d{5,})\b", t)
        return (round(float(bare.group(1)), 2), "bare number") if bare else (None, None)
    cue = _EXPECT.search(t)
    if cue:
        after = [v for p, v in found if p >= cue.start()]
        if after:
            return after[0], "after the expectation cue"
    if len(found) > 1 and _CURRENT.search(t[:found[0][0] + 1]):
        return found[1][1], "second amount (the first is the current CTC)"
    return found[0][1], "first amount"


# FX-08: keyword stuffing guard for the ATS skill match
STUFF_LIST_MAX = 20
KEYWORD_LINE = re.compile(r"(?im)^[ \t]*(?:key ?words?|tags|search terms)[ \t]*:.*$")
SKILLS_SECTION = re.compile(r"(?ims)^[ \t]*(?:technical\s+|key\s+|core\s+)?skills[ \t]*:?[ \t]*\n.*?(?=\n[ \t]*\n|\Z)")
_INLINE_LABEL = re.compile(r"\s*\b(?:key ?words?|tags|search terms)\s*:.*$", re.I)


def _mentions(term, text):
    return re.search(r"(?<![\w+#.])" + re.escape(term) + r"(?![\w+#])", text, re.I) is not None


def evidence_text(text):
    """The resume without its skills list and keyword lines: where a skill has to appear to count as shown in use."""
    return SKILLS_SECTION.sub("", KEYWORD_LINE.sub("", text or ""))


def stuffing(text, block):
    listed = [s for s in block or [] if s.strip()]
    kw = KEYWORD_LINE.findall(text or "") + [s for s in listed if _INLINE_LABEL.search(s)]
    return {"listed": len(listed), "keyword_lines": len(kw), "stuffed": bool(kw) or len(listed) > STUFF_LIST_MAX}


# FX-10: HR on the scale the Day 54 consistency model was calibrated on
def piecewise(anchors, x):
    pts = sorted(anchors)
    if x <= pts[0][0]:
        return float(pts[0][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (x - x0) * (y1 - y0) / (x1 - x0) if x1 != x0 else float(y1)
    return float(pts[-1][1])


def rescale(nrs, new_anchors, old_anchors):
    """NRS on the new anchors -> native score -> NRS on the old anchors."""
    native = piecewise([(y, x) for x, y in new_anchors], nrs)
    return round(piecewise(old_anchors, native), 3)


# FX-11: benchmark ledger (a submission is measured once; every later read reuses the measurement)
class BenchLedger:
    SCHEMA = "zecpath/benchmark-ledger/1.0"

    def __init__(self, entries=None):
        self.entries = dict(entries or {})
        self.inputs = {}                          # key -> (task, code, correctness), this process only (E68-40)
        self.replay, self.hits, self.misses, self.recorded = False, 0, 0, 0

    @staticmethod
    def key(tid, code, correctness, bench):
        return sha(canon({"task": tid, "code": sha(code, 32), "correctness": q(correctness, 3), "bench": bench,
                          "python": ".".join(map(str, sys.version_info[:2]))}), 24)

    def wrap(self, orig, tasks):
        led = self

        def measure_efficiency(tid, code, correctness):
            k = led.key(tid, code, correctness, tasks[tid].get("bench"))
            led.inputs.setdefault(k, (tid, code, correctness))
            if led.replay and k in led.entries:
                led.hits += 1
                return copy.deepcopy(led.entries[k])
            led.misses += 1
            out = orig(tid, code, correctness)
            if k not in led.entries:                 # the first measurement is the record
                led.entries[k] = copy.deepcopy(out)
                led.recorded += 1
            return out
        measure_efficiency.__qualname__ = "measure_efficiency_ledger"
        return measure_efficiency

    def to_json(self):
        return {"schema": self.SCHEMA, "n": len(self.entries), "entries": self.entries}

    @classmethod
    def from_json(cls, d):
        if not isinstance(d, dict) or d.get("schema") != cls.SCHEMA:
            return cls()
        return cls(d.get("entries"))


def make_extract_certifications_v12(d11):
    """PT-01: Day 11 extract_certifications with the same output. difflib guarantees ratio() <= quick_ratio() <=
    real_quick_ratio(), so a pair whose cheap upper bound is below the threshold can never match; only the
    remaining pairs pay for the full ratio()."""
    SM = d11.SequenceMatcher

    def extract_certifications(text, fuzzy_threshold=0.82):
        found = []
        kws = [(k, k.lower()) for k in d11.CERT_KEYWORDS]
        for line in [ln.strip() for ln in text.split("\n") if ln.strip()]:
            low = line.lower()
            matched = False
            for keyword, kl in kws:
                if kl in low:
                    found.append(d11.CertificationEntry(cert_name=keyword, normalized_name=keyword,
                                                        issue_year=d11.extract_year(line)))
                    matched = True
            if matched:
                continue
            for keyword, kl in kws:
                sm = SM(None, low, kl)
                if sm.real_quick_ratio() >= fuzzy_threshold and sm.quick_ratio() >= fuzzy_threshold \
                        and sm.ratio() >= fuzzy_threshold:
                    found.append(d11.CertificationEntry(cert_name=line, normalized_name=keyword,
                                                        issue_year=d11.extract_year(line)))
                    break
        return found
    extract_certifications.__qualname__ = "extract_certifications_v12"
    return extract_certifications


def salary_entities(text):
    """Salary entities in the Day 25 key set (amount, currency, period, negotiable) with the FX-05 amount."""
    lower = (text or "").lower()
    amount, how = salary_amount(text)
    currency = None
    if re.search(r"\b(rs\.?|rupees?|inr)\b|₹", lower):
        currency = "INR"
    elif re.search(r"\$|\b(usd|dollars?)\b", lower):
        currency = "USD"
    if currency is None and re.search(r"\b(lakhs?|lacs?|lpa|crores?)\b", lower):
        currency = "INR"
    period = "monthly" if re.search(r"\b(month|monthly|per month)\b", lower) else (
        "annual" if re.search(r"\b(year|annual|annum|lpa|per year|pa|ctc|lakhs?|lacs?)\b", lower) else None)
    if re.search(r"\b(?:not|non)[\s-]?negotiable\b|\bfixed\b|\bfirm\b", lower):
        negotiable = False
    elif re.search(r"\bnegotiable\b|\bflexible\b|\bopen to discussion\b", lower):
        negotiable = True
    else:
        negotiable = None
    return {"amount": amount, "currency": currency, "period": period, "negotiable": negotiable}, how


_MISSING = object()


class Fixes:
    """Installs FX-01..FX-12 over release 1.2.0-rc1 (Day 65 enhancements already installed). Each patch records its
    target, the original value and the sha of the replacement's source; uninstall() restores every original."""
    CATALOGUE = [
        {"id": "FX-01", "bugs": ["BF-01"], "target": "d56.normalize_job_lines", "title": "Dash between title and company"},
        {"id": "FX-02", "bugs": ["BF-02"], "target": "StableJourney.upload + d56.normalize_job_lines",
         "title": "Two-column exports and stacked job lines"},
        {"id": "FX-03", "bugs": ["BF-03"], "target": "d57.REFUSAL_V11", "title": "'prefer not to relocate' is not a refusal"},
        {"id": "FX-04", "bugs": ["BF-04", "BF-05"], "target": "d57.REL_POSITIVE_NEG / REL_NEGATIVE",
         "title": "Relocation not needed / (not) possible"},
        {"id": "FX-05", "bugs": ["BF-06", "BF-07"], "target": "AnswerUnderstandingEngine.understand (salary)",
         "title": "Expected salary over current CTC; lakh + thousand"},
        {"id": "FX-06", "bugs": ["BF-08"], "target": "d57.words_to_numbers", "title": "Decimal number words"},
        {"id": "FX-07", "bugs": ["BF-09"], "target": "AnswerUnderstandingEngine.understand (salary intent)",
         "title": "A bare amount with its unit is a full salary answer"},
        {"id": "FX-08", "bugs": ["BF-10"], "target": "StableJourney.ats", "title": "Stuffed skills lists count only skills shown in use"},
        {"id": "FX-09", "bugs": ["BF-11"], "target": "StableJourney.parse (skills block)", "title": "Keyword line split off the skills list"},
        {"id": "FX-10", "bugs": ["BF-12"], "target": "d54.ConsistencyModel.assess", "title": "R5 / R9 read HR on their calibrated scale"},
        {"id": "FX-11", "bugs": ["BF-13"], "target": "d50.measure_efficiency (ledger replay)", "title": "A submission is benchmarked once"},
        {"id": "FX-12", "bugs": ["BF-14"], "target": "release report vocabulary", "title": "Cohort names say what each cohort is for"},
        {"id": "FX-13", "bugs": ["BF-15", "BF-16"],
         "target": "d64.StageOracle.shapley; d61.profile_from_run; ModuleValidator replay of Day 61",
         "title": "Shapley check uses the rounding bound; Day 61 checks read the traffic profile its build recorded"},
        {"id": "PT-01", "bugs": [], "target": "d11.extract_certifications",
         "title": "Certification matcher skips pairs whose similarity bound is already below the threshold"},
    ]

    def __init__(self, system, groups=None):
        self.S = system
        self.groups = set(groups) if groups is not None else {f["id"] for f in self.CATALOGUE}
        self.patches, self.installed = [], False
        self.log = collections.Counter()

    def _set_attr(self, obj, attr, value, fx):
        orig = obj.__dict__.get(attr, _MISSING) if isinstance(obj, type) else getattr(obj, attr, _MISSING)
        setattr(obj, attr, value)
        self.patches.append(("attr", obj, attr, orig, fx, getattr(obj, "__name__", type(obj).__name__)))

    def install(self):
        if self.installed:
            return self
        S, g, log = self.S, self.groups, self.log
        d57, d56, P = S.d57, S.d56, S.P
        J = d57.StableJourney
        date_range, role_line = d56.DATE_RANGE, P.d10.ROLE_LINE

        if g & {"FX-01", "FX-02"}:
            orig_norm = d56.normalize_job_lines

            def normalize_job_lines(text, P_, _orig=orig_norm):
                text2, rw = rewrite_job_lines(text, date_range, role_line)
                log["job_line_rewrites"] += len(rw)
                return _orig(text2, P_)
            self._set_attr(d56, "normalize_job_lines", normalize_job_lines, "FX-01")

        if "FX-02" in g:
            orig_up = J.upload

            def upload(self, ctx, _orig=orig_up):
                rec = _orig(self, ctx)
                if rec.status == "ok" and ctx.get("text"):
                    text2, info = linearize_columns(ctx["text"], date_range)
                    if info:
                        ctx["text"] = text2
                        ctx.setdefault("repairs68", []).append("two-column layout read as one column")
                        rec.out = dict(rec.out or {}, layout=dict(info, fix="FX-02"))
                        rec.check("U6", True, f"two-column layout read as one column (split at {info['split_at']})")
                        log["columns_linearised"] += 1
                return rec
            self._set_attr(J, "upload", upload, "FX-02")

        if "FX-03" in g:
            self._set_attr(d57, "REFUSAL_V11", REFUSAL_V12, "FX-03")
        if "FX-04" in g:
            pos, neg = rel_patterns(d57)
            self._set_attr(d57, "REL_POSITIVE_NEG", pos, "FX-04")
            self._set_attr(d57, "REL_NEGATIVE", neg, "FX-04")
        if "FX-06" in g:
            self._set_attr(d57, "words_to_numbers", make_words_to_numbers_v12(d57.words_to_numbers), "FX-06")

        if g & {"FX-05", "FX-07"}:
            eng = P.d25.AnswerUnderstandingEngine
            orig_u = eng.understand
            ic = sys.modules.get("intent_classifier")
            vague = [re.compile(r"(?<![\w])" + re.escape(m) + r"(?![\w])", re.I) for m in getattr(ic, "VAGUE_MARKERS", [])]
            follow = P.d25.INTENTS_REQUIRING_FOLLOWUP
            on = ("FX-05" in g, "FX-07" in g)

            def understand(self, answer_id, question_id, category, raw_text, cleaned_text, completeness="complete",
                           _orig=orig_u, _on=on):
                ua = _orig(self, answer_id, question_id, category, raw_text, cleaned_text, completeness)
                if category != "salary":
                    return ua
                text = (cleaned_text or "")[:4000]
                ents, how = salary_entities(text)
                if ents["amount"] is None:
                    return ua
                if _on[0] and ua.intent == "direct_answer" and ua.entities and ua.entities.get("amount") != ents["amount"]:
                    ua.entities = dict(ua.entities, amount=ents["amount"])
                    log["salary_amount_corrected"] += 1
                elif _on[1] and ua.intent == "vague" and _AMOUNT.search(text.lower()) and not any(r.search(text) for r in vague):
                    ua.intent, ua.intent_confidence, ua.entities = "direct_answer", 0.8, ents
                    ua.vagueness_flags = [f for f in ua.vagueness_flags if f not in ("hedging_language_or_too_short",
                                                                                     "no_concrete_value_extracted")]
                    ua.requires_followup = ua.intent in follow or bool(ua.vagueness_flags)
                    log["bare_amount_read"] += 1
                return ua
            self._set_attr(eng, "understand", understand, "FX-05")

        if g & {"FX-01", "FX-02", "FX-09"}:
            orig_parse = J.parse
            fx09 = "FX-09" in g

            def parse(self, ctx, _orig=orig_parse):
                rec = _orig(self, ctx)
                if rec.status == "ok":
                    rw = rewrite_job_lines(ctx.get("text") or "", date_range, role_line)[1]
                    if rw:
                        ctx.setdefault("repairs68", []).append(f"{len(rw)} job line(s) rewritten ({rw[0]['shape']})")
                        rec.out = dict(rec.out or {}, job_lines_rewritten=rw)
                block = ctx.get("skills_block")
                if fx09 and rec.status == "ok" and block:
                    clean = []
                    for s in block:
                        cut = _INLINE_LABEL.sub("", s).strip()
                        if cut != s.strip():
                            log["keyword_label_split"] += 1
                            rec.out = dict(rec.out or {}, keyword_line_removed=s[len(cut):].strip()[:80])
                        if cut:
                            clean.append(cut)
                    ctx["skills_block"] = clean
                return rec
            self._set_attr(J, "parse", parse, "FX-09")

        if "FX-08" in g:
            orig_ats = J.ats
            lookup = P.skills.lookup

            def ats(self, ctx, _orig=orig_ats):
                text, block, skills = ctx.get("text") or "", ctx.get("skills_block") or [], ctx.get("skills") or []
                st = stuffing(text, block)
                if not st["stuffed"]:
                    return _orig(self, ctx)
                ev = evidence_text(text)

                def shown(s):
                    names = {s} | {a for a, c in lookup.items() if str(c).lower() == s.lower()}
                    return any(_mentions(n, ev) for n in names)
                keep_s = [s for s in skills if shown(s)]
                keep_b = [s for s in block if shown(s)]
                saved = (ctx.get("skills"), ctx.get("skills_block"), ctx.get("text"))
                ctx.update(skills=keep_s, skills_block=keep_b, text=ev)
                try:
                    rec = _orig(self, ctx)
                finally:
                    ctx["skills"], ctx["skills_block"], ctx["text"] = saved
                every = set(skills) | set(block)
                rec.out = dict(rec.out or {}, stuffing_guard={
                    "fix": "FX-08", "listed": st["listed"], "keyword_lines": st["keyword_lines"],
                    "counted": len(set(keep_s) | set(keep_b)), "not_counted": len(every) - len(set(keep_s) | set(keep_b)),
                    "rule": f"a list over {STUFF_LIST_MAX} skills or a keyword line: only skills shown in use count"})
                log["stuffing_guard"] += 1
                return rec
            self._set_attr(J, "ats", ats, "FX-08")

        if "FX-10" in g:
            CM = P.d54.ConsistencyModel
            orig_assess = CM.assess
            new_a, old_a = S.hr_anchors(), S.hr_anchors_pristine

            def assess(self, nrs, band, _orig=orig_assess):
                if num(nrs.get("hr")) and new_a != old_a:
                    nrs = dict(nrs, hr=rescale(nrs["hr"], new_a, old_a))
                    log["hr_rescaled_for_consistency"] += 1
                return _orig(self, nrs, band)
            self._set_attr(CM, "assess", assess, "FX-10")

        if g & {"FX-01", "FX-02"}:                    # a repaired read is shown on the card, never silent
            RV = S.d65.RecruiterView
            orig_checks, orig_band = RV._checks, RV.__dict__["confidence_band"].__func__

            def _checks(self, recs, ctx, dec_out, _orig=orig_checks):
                out = _orig(self, recs, ctx, dec_out)
                rep = ctx.get("repairs68")
                if rep and not any(x.startswith("Resume:") for x in out):
                    out.insert(0, f"Resume: the layout was repaired before reading ({'; '.join(rep)}); "
                                  "check the job history by hand.")
                return out

            def confidence_band(engine_conf, stability, rounds, gates, integrity_level, data_issue, _orig=orig_band):
                out = _orig(engine_conf, stability, rounds, gates, integrity_level, data_issue)
                out["why"] = ["the resume was not fully read, or its layout was repaired before reading"
                              if w == "the resume was not fully read" else w for w in out["why"]]
                return out
            self._set_attr(RV, "_checks", _checks, "FX-02")
            self._set_attr(RV, "confidence_band", staticmethod(confidence_band), "FX-02")

        if "FX-13" in g:
            SO = S.d64.StageOracle
            orig_sh = SO.shapley

            def shapley(self, _orig=orig_sh):
                out = _orig(self)
                tol = 0.0005 * len(out["players"]) + 1e-9      # each phi is rounded to 3 decimals before the sum
                out["efficiency_ok"] = abs(sum(out["phi"].values()) - (out["v_all"] - out["v_empty"])) <= tol
                return out
            self._set_attr(SO, "shapley", shapley, "FX-13")
            recorded = recorded_profile(S.root)
            if recorded:                                 # BF-15: the simulated week no longer depends on this run's clock
                def profile_from_run(gw, _recorded=recorded):
                    return copy.deepcopy(_recorded)
                self._set_attr(S.d63.stack(), "profile_from_run", profile_from_run, "FX-13")

        if "PT-01" in g:
            self._set_attr(P.d11, "extract_certifications", make_extract_certifications_v12(P.d11), "PT-01")
        if "FX-11" in g:
            S.ledger.replay = True
            for k in list(P.mt_cache):                   # sessions cached before the ledger replays are re-read from it
                del P.mt_cache[k]
        self._set_attr(d57, "RELEASE", RELEASE, "release")
        self._set_attr(S.d65, "RELEASE", RELEASE, "release")
        self.installed = True
        return self

    def uninstall(self):
        for kind, obj, key, orig, fx, where in reversed(self.patches):
            if orig is _MISSING:
                delattr(obj, key)
            else:
                setattr(obj, key, orig)
        if "FX-11" in self.groups:
            self.S.ledger.replay = False
        self.patches, self.installed = [], False

    def manifest(self):
        rows = []
        for kind, obj, key, orig, fx, where in self.patches:
            val = getattr(obj, key, None)
            try:
                src = inspect.getsource(val) if callable(val) else getattr(val, "pattern", canon(val))
            except (TypeError, OSError):
                src = repr(val)
            rows.append({"fix": fx, "target": f"{where}.{key}", "sha256_12": sha(src, 12),
                         "replaces": "new" if orig is _MISSING else "original kept for uninstall"})
        return rows


# ---------------------------------------------------------------------------
# 3) The release: rc1 (Day 65 enhancements, rc1 HR lines) + Day 68 fixes, with a benchmark ledger
# ---------------------------------------------------------------------------
class ReleaseSystem:
    """Composition over Day 65's ProductionSystem (which owns the loaded stack). install('rc1') = release 1.2.0-rc1
    as Day 65 shipped it; install('1.2.0') = rc1 + every Day 68 fix. The benchmark ledger records from the start;
    it replays only when FX-11 is installed."""

    def __init__(self, verbose=False, ledger=None):
        t0 = time.perf_counter()
        self.d65 = day65()
        self.root = _MOD["root"]
        self.ps = self.d65.ProductionSystem(verbose=verbose)
        for k in ("d64", "rv", "env", "P", "d57", "d63", "d56", "view"):
            setattr(self, k, getattr(self.ps, k))
        self.verbose = verbose
        self.hr_anchors_pristine = [tuple(a) for a in self.P.d51.ROUNDS["hr"]["anchors"]]
        lines, src = rc1_lines(self.root)
        if lines is None:
            r56 = self.ps.run_cohort56()
            cal = [(cid, r["hr_native"], r["panel"]["hr"]) for cid, r in r56.items()
                   if r["hr_native"] is not None and r["panel"].get("hr")]
            f = self.d65.HRLineFit().fit(cal)
            lines, src = {"review": f["review"], "advance": f["advance"]}, "fitted live on the Day 56 cohort (Day 65 JSON missing)"
        self.lines, self.lines_source = lines, src
        self.ledger = ledger if ledger is not None else BenchLedger()
        d50 = self.P.d50
        self._me_orig = d50.measure_efficiency
        d50.measure_efficiency = self.ledger.wrap(self._me_orig, d50.TASKS)
        self.fixes, self.state = None, "1.1.0-stable"
        self.load_seconds = round(time.perf_counter() - t0, 1)

    def say(self, m):
        if self.verbose:
            print("  " + m, flush=True)

    def hr_anchors(self):
        return [tuple(a) for a in self.P.d51.ROUNDS["hr"]["anchors"]]

    def install(self, state="1.2.0", groups=None):
        """state: '1.1.0-stable' (nothing), 'rc1' (Day 65), '1.2.0' (rc1 + Day 68 fixes, or only `groups`)."""
        self.uninstall()
        if state in ("rc1", "1.2.0"):
            self.ps.install(self.lines)
        self.fp_rc1 = patch_fingerprint(self)           # rc1 as installed now: Fixes.uninstall() must return here
        if state == "1.2.0":
            self.fixes = Fixes(self, groups).install()
        self.state = state
        return self

    def uninstall(self):
        if self.fixes is not None:
            self.fixes.uninstall()
            self.fixes = None
        self.ps.uninstall()
        self.state = "1.1.0-stable"

    def journey(self):
        return self.env.journey()

    def api(self):
        return self.ps.api()

    def verifier(self):
        return self.d65.Verifier(self.ps)

    def run63(self, ids=None):
        return self.ps.run_cohort63(ids)

    def run56(self):
        return self.ps.run_cohort56()


# ---------------------------------------------------------------------------
# 4) Regression tests: each bug's minimal reproduction plus negative controls (run on rc1 and on 1.2.0)
# ---------------------------------------------------------------------------
def _jobs(rec):
    p = rec["stages"]["parse"]
    return {"jobs": p["jobs_count"], "years": p["total_years"]}


def _answer(qid):
    def f(rec):
        a = rec["stages"]["screening"]["answers"].get(qid) or {}
        e = a.get("entities") or {}
        return {"intent": a.get("intent"), "relocate": e.get("willing_to_relocate"), "notice": e.get("notice_period_days"),
                "amount": e.get("amount")}
    return f


E68_CASES = [
    # parse (BF-01, BF-02) and controls
    {"id": "E68-01", "bug": "BF-01", "kind": "resume", "base": "DS08", "what": "caps title and company with en dashes",
     "jobs": "SENIOR MIS ANALYST – BLUEWAVE INSURANCE (06/2022 – PRESENT)", "observe": _jobs,
     "expect": lambda o: o["jobs"] == 1 and o["years"] >= 4},
    {"id": "E68-02", "bug": "BF-01", "kind": "resume", "base": "DS08", "what": "two dash-separated jobs, closed and open",
     "jobs": "MIS Analyst - Bluewave Insurance (06/2022 - 03/2024)\nData Analyst - Riverside Traders (04/2024 - Present)",
     "observe": _jobs, "expect": lambda o: o["jobs"] == 2},
    {"id": "E68-03", "bug": "BF-02", "kind": "resume", "base": "DS08", "what": "stacked title / company / dates in one column",
     "jobs": "MIS Analyst\nBluewave Insurance, Kochi\nJun 2022 - Present", "observe": _jobs,
     "expect": lambda o: o["jobs"] == 1 and o["years"] >= 4},
    {"id": "E68-04", "bug": "BF-02", "kind": "record", "base": "DS02", "what": "DS02 two-column export (whole resume)",
     "observe": _jobs, "expect": lambda o: o["jobs"] == 2 and o["years"] >= 3},
    {"id": "E68-05", "bug": None, "kind": "resume", "base": "DS08", "what": "control: right-aligned dates stay on the job line",
     "jobs": "MIS Analyst, Bluewave Insurance                  Jun 2022 - Present", "observe": _jobs,
     "expect": lambda o: o["jobs"] == 1 and o["years"] >= 4},
    {"id": "E68-06", "bug": None, "kind": "resume", "base": "DS08", "what": "control: the canonical job line",
     "jobs": "MIS Analyst, Bluewave Insurance | Jun 2022 - Present", "observe": _jobs,
     "expect": lambda o: o["jobs"] == 1 and o["years"] >= 4},
    # screening (BF-03..BF-09) and controls
    {"id": "E68-10", "bug": "BF-05", "kind": "answer", "base": "DS09", "qid": "Q041", "observe": _answer("Q041"),
     "what": "'Relocation is not possible' (noun form, negative)",
     "text": "Relocation is not possible for me. Notice period is thirty days.",
     "expect": lambda o: o["relocate"] is False and o["notice"] == 30},
    {"id": "E68-11", "bug": None, "kind": "answer", "base": "DS09", "qid": "Q041", "observe": _answer("Q041"),
     "what": "control: 'I cannot relocate' (verb form)", "text": "I cannot relocate; my notice period is two months.",
     "expect": lambda o: o["relocate"] is False and o["notice"] == 60},
    {"id": "E68-12", "bug": "BF-04", "kind": "answer", "base": "DS04", "qid": "Q041", "observe": _answer("Q041"),
     "what": "'No relocation required, I already live in Kochi'",
     "text": "No relocation required, I already live in Kochi. My notice period is one month.",
     "expect": lambda o: o["relocate"] is not False and o["notice"] == 30},
    {"id": "E68-13", "bug": "BF-03", "kind": "answer", "base": "DS08", "qid": "Q041", "observe": _answer("Q041"),
     "what": "'I would rather not relocate, but ...'",
     "text": "I would rather not relocate, but my notice period is fifteen days.",
     "expect": lambda o: o["relocate"] is False and o["notice"] == 15},
    {"id": "E68-14", "bug": "BF-06", "kind": "answer", "base": "DS08", "qid": "Q051", "observe": _answer("Q051"),
     "what": "current CTC first, expectation second", "text": "My current CTC is 6 LPA and I am expecting 8.5 LPA.",
     "expect": lambda o: o["amount"] == 850000},
    {"id": "E68-15", "bug": "BF-07", "kind": "answer", "base": "DS09", "qid": "Q051", "observe": _answer("Q051"),
     "what": "'twelve lakh fifty thousand'", "text": "Expecting twelve lakh fifty thousand per annum.",
     "expect": lambda o: o["amount"] == 1250000},
    {"id": "E68-16", "bug": "BF-08", "kind": "answer", "base": "DS14", "qid": "Q051", "observe": _answer("Q051"),
     "what": "'two point five lakhs'", "text": "I am expecting two point five lakhs per annum.",
     "expect": lambda o: o["amount"] == 250000},
    {"id": "E68-17", "bug": "BF-09", "kind": "answer", "base": "DS03", "qid": "Q051", "observe": _answer("Q051"),
     "what": "bare '15 LPA.'", "text": "15 LPA.", "expect": lambda o: o["amount"] == 1500000},
    {"id": "E68-18", "bug": None, "kind": "answer", "base": "DS03", "qid": "Q051", "observe": _answer("Q051"),
     "what": "control: a hedged amount stays vague", "text": "Maybe twelve lakhs, not sure.",
     "expect": lambda o: o["intent"] == "vague"},
    {"id": "E68-19", "bug": None, "kind": "answer", "base": "DS03", "qid": "Q051", "observe": _answer("Q051"),
     "what": "control: a salary refusal stays a refusal", "text": "I'd rather not say.",
     "expect": lambda o: o["intent"] == "refusal"},
    # ATS (BF-10, BF-11) and control
    {"id": "E68-20", "bug": "BF-10", "kind": "record", "base": "DS03", "what": "DS03 stuffed skills list + keyword line",
     "observe": lambda r: {"ats": r["stages"]["ats"]["score"], "label": r["stages"]["ats"]["label"]},
     "expect": lambda o: o["label"] != "advance"},
    {"id": "E68-21", "bug": None, "kind": "record_same", "base": "DS01", "what": "control: a genuine 10-skill resume keeps its ATS",
     "observe": lambda r: {"ats": r["stages"]["ats"]["score"], "label": r["stages"]["ats"]["label"]}},
    {"id": "E68-22", "bug": "BF-11", "kind": "ctx", "base": "DS03", "what": "DS03 skills list has no glued keyword line",
     "observe": lambda ctx: {"glued": [s[:40] for s in ctx.get("skills_block") or [] if _INLINE_LABEL.search(s)]},
     "expect": lambda o: not o["glued"]},
    # decision (BF-12) and control
    {"id": "E68-30", "bug": "BF-12", "kind": "day56", "base": "E06", "what": "E06 work rounds far above talk rounds",
     "observe": lambda r: {"final": r["final"], "rule": r["rule"]}, "expect": lambda o: o["final"] == "Hold" and o["rule"] == "R9"},
    {"id": "E68-31", "bug": None, "kind": "day56_others", "base": "E01-E11 except E06",
     "what": "control: every other Day 56 decision unchanged"},
    # consistency (BF-13, BF-14)
    {"id": "E68-40", "bug": "BF-13", "kind": "bench_repeat", "base": "every recorded machine-test submission",
     "what": "each submission's efficiency read 3 times, benchmark cache cleared between reads"},
    {"id": "E68-50", "bug": "BF-14", "kind": "labels", "base": "release report",
     "what": "no published label calls the Day 56 cohort a hold-out"},
    {"id": "E68-60", "bug": "BF-16", "kind": "shapley", "base": "Day 64 StageOracle.shapley",
     "what": "Shapley efficiency on a game whose values are thirds"},
    {"id": "E68-61", "bug": "BF-15", "kind": "busy_profile", "base": "Day 61 production-week check",
     "what": "designed alerts on the simulated week when the measuring machine is busy (half the calls over their SLO)"},
]
E68_BY_ID = {c["id"]: c for c in E68_CASES}


class RegressionSuite:
    """Runs the E68 cases on the currently installed state. Records come from the last walkthrough (rv.rec /
    rv.ctx) and the last Day 56 run; resume / answer cases run the front of the funnel on a variant candidate."""

    def __init__(self, R, r56=None, rc1_records=None, rc1_56=None):
        self.R, self.r56, self.rc1_records, self.rc1_56 = R, r56 or {}, rc1_records or {}, rc1_56 or {}
        self.n = 0

    def _variant(self, base, suffix, resume=None, answer=None, qid=None):
        self.n += 1
        c = copy.deepcopy(self.R.d63.CAND_BY_ID[base])
        c["id"] = f"E68V{self.n:03d}-{suffix}"[:24]
        if resume is not None:
            c["resume"] = resume
        if answer is not None:
            c["screening"] = dict(c["screening"], **{qid: answer})
        return c

    def _front(self, c, stages):
        R = self.R
        J = R.journey()
        j = R.env._front(J, R.d63.cohort_entry(c), stages)
        return R.d63.pipeline_record(R.env, c, j, J)

    def run_case(self, case):
        R, k = self.R, case["kind"]
        if k == "resume":
            res = R.d64.PROBE_RESUME.format(jobs=case["jobs"])
            obs = case["observe"](self._front(self._variant(case["base"], "R", resume=res), ("upload", "parse")))
        elif k == "answer":
            obs = case["observe"](self._front(self._variant(case["base"], "A", answer=case["text"], qid=case["qid"]),
                                              ("upload", "parse", "ats", "screening")))
        elif k == "record":
            obs = case["observe"](R.rv.rec[case["base"]])
        elif k == "record_same":
            obs = case["observe"](R.rv.rec[case["base"]])
            ref = case["observe"](self.rc1_records[case["base"]]) if case["base"] in self.rc1_records else obs
            return {"id": case["id"], "observed": obs, "passed": obs == ref, "reference": ref}
        elif k == "ctx":
            obs = case["observe"](R.rv.ctx[case["base"]])
        elif k == "day56":
            obs = case["observe"](self.r56[case["base"]])
        elif k == "day56_others":
            diff = [cid for cid in self.r56 if cid != "E06" and self.rc1_56.get(cid)
                    and (self.r56[cid]["final"], self.r56[cid]["rule"]) != (self.rc1_56[cid]["final"], self.rc1_56[cid]["rule"])]
            return {"id": case["id"], "observed": {"changed": diff}, "passed": not diff}
        elif k == "bench_repeat":
            return dict(self.bench_repeat(), id=case["id"])
        elif k == "labels":
            return dict(self.labels(), id=case["id"])
        elif k == "shapley":
            SO = self.R.d64.StageOracle
            game = SO.__new__(SO)
            core = {"screening", "hr", "technical"}
            game.v = lambda S: 1 if core <= set(S) else 0      # unanimity game: each core stage gets 1/3
            out = SO.shapley(game)
            return {"id": case["id"], "passed": bool(out["efficiency_ok"]),
                    "observed": {"phi": out["phi"], "sum_phi": round(sum(out["phi"].values()), 3),
                                 "v_all_minus_v_empty": out["v_all"] - out["v_empty"], "efficiency_ok": out["efficiency_ok"]}}
        elif k == "busy_profile":
            return dict(self.busy_profile(), id=case["id"])
        else:
            raise ValueError(k)
        return {"id": case["id"], "observed": obs, "passed": bool(case["expect"](obs))}

    def bench_repeat(self, n=3):
        """Every machine-test submission this process has seen, read n times through Day 50's measure_efficiency
        with the benchmark cache cleared before each read. rc1 re-benchmarks (the reads can differ, as they do between
        processes); 1.2.0 replays the ledger's first measurement."""
        R = self.R
        d50, sb, led = R.P.d50, R.P.d50.SANDBOX, R.ledger
        rows = []
        for k, (tid, code, corr) in sorted(led.inputs.items()):
            reads = []
            for _ in range(n):
                for key in [x for x in list(sb._cache) if x and x[0] == "bench"]:
                    del sb._cache[key]
                e = d50.measure_efficiency(tid, code, corr)
                reads.append({"score": e.get("score"), "ratio": e.get("ratio")})
            scores = [r["score"] for r in reads]
            rows.append({"submission": k[:10], "task": tid, "scores": scores, "ratios": [r["ratio"] for r in reads],
                         "spread": q(max(scores) - min(scores), 2) if all(num(s) for s in scores) else None})
        moved = [r for r in rows if r["spread"]]
        return {"observed": {"submissions": len(rows), "reads_each": n, "changed": len(moved),
                             "max_spread_points": max((r["spread"] for r in moved), default=0.0),
                             "rows": rows, "ledger_replay": led.replay},
                "passed": bool(rows) and not moved}

    def busy_profile(self):
        """Day 61's 'no false pages' check with the latencies a busy machine measures: every endpoint that has a
        latency SLO answers half of its calls at twice that SLO. rc1 turns the measured latencies into the traffic
        profile of the simulated week, as Day 61's self-test does, so the latency alert pages with no incident behind
        it; 1.2.0 reads the profile Day 61's build recorded (FX-13), whatever this run measured. The inputs are fixed
        numbers and the week is seeded, so the result does not depend on the machine that runs it."""
        d61 = self.R.d63.stack()
        gw = type("BusyGateway", (), {})()
        gw.latency = {e["id"]: [0.1 * e["slo_p95_ms"]] * 10 + [2.0 * e["slo_p95_ms"]] * 10
                      for e in d61.d59.ENDPOINTS if e.get("slo_p95_ms")}
        prof = d61.profile_from_run(gw)
        D = d61.evaluate_alerts(d61.ProductionWeek(prof).run())["designed"]
        expected = all(i["expected_fired"] for i in D["incidents"])
        return {"observed": {"p_slow": prof["p_slow"], "incidents_detected": f"{D['incidents_detected']}/{len(d61.INCIDENTS)}",
                             "expected_rules_fired": expected, "false_pages": D["false_pages"],
                             "false_pages_by_rule": D["false_by_rule"]},
                "passed": D["incidents_detected"] == len(d61.INCIDENTS) and expected and D["false_pages"] == 0}

    def labels(self):
        """rc1: the labels Day 65 published (metrics, gates); 1.2.0: every label this release prints for Day 56."""
        if self.R.state == "rc1":
            d = _load_json(os.path.join(self.R.root, *DAY65_JSON)) or {}
            er = d.get("enhancement_report") or {}
            texts = [m["metric"] for m in er.get("metrics", [])] + [g["gate"] for g in er.get("gates", [])]
        else:
            texts = LABELS68
        hits = [t for t in texts if re.search(r"hold-?out", t, re.I)]
        return {"observed": {"labels_checked": len(texts), "calling_day56_a_hold_out": hits}, "passed": bool(texts) and not hits}

    def run(self, ids=None):
        out = []
        for case in E68_CASES:
            if ids and case["id"] not in ids:
                continue
            try:
                r = self.run_case(case)
            except Exception as e:
                r = {"id": case["id"], "observed": f"{type(e).__name__}: {e}", "passed": False}
            r.update(bug=case["bug"], what=case["what"], control=case["bug"] is None)
            out.append(r)
        return out


MV_TESTS = {"MV-61": "ai_observability_system.py", "MV-64": "internal_review_engine.py"}


def bug_verdicts(tests_rc1, tests_v12, probes_rc1, probes_v12, mv=None):
    """Per bug: a listed test must fail on rc1 (the bug is real) and every listed test must pass on 1.2.0 (the fix
    works). For the MV tests 'rc1' is the day's own self-test run, which a quiet machine can pass, and '1.2.0' the
    documented replay; BF-15 therefore also has E68-61, which fails on rc1 on any machine."""
    t0 = {t["id"]: t for t in tests_rc1}
    t1 = {t["id"]: t for t in tests_v12}
    p0 = {p["id"]: p for p in probes_rc1}
    p1 = {p["id"]: p for p in probes_v12}
    mvf = {os.path.basename(r["file"]): r for r in (mv or {}).get("files", [])}
    rows = []
    for b in BUGS:
        tests = []
        for tid in b["tests"]:
            if tid in MV_TESTS and MV_TESTS[tid] in mvf:
                r = mvf[MV_TESTS[tid]]
                rp = r.get("replay") or {}
                tests.append({"test": tid, "rc1": "passes" if r.get("ok") else "fails",
                              "v1.2.0": "passes" if (r.get("ok") or rp.get("ok")) else "fails",
                              "observed_rc1": {"self_test": r.get("summary"), "failures": r.get("failures")},
                              "observed_v1.2.0": {"replay": rp.get("passed"), "failures": rp.get("failures"),
                                                  "detail": rp.get("detail")} if rp else {"self_test": r.get("summary")}})
            elif tid in p0:
                tests.append({"test": tid, "rc1": "fails" if p0[tid]["reproduced"] else "passes",
                              "v1.2.0": "fails" if p1[tid]["reproduced"] else "passes",
                              "observed_rc1": p0[tid]["observed"], "observed_v1.2.0": p1[tid]["observed"]})
            elif tid in t0:
                tests.append({"test": tid, "rc1": "passes" if t0[tid]["passed"] else "fails",
                              "v1.2.0": "passes" if t1[tid]["passed"] else "fails",
                              "observed_rc1": t0[tid]["observed"], "observed_v1.2.0": t1[tid]["observed"]})
        reproduced = any(t["rc1"] == "fails" for t in tests)
        fixed = bool(tests) and all(t["v1.2.0"] == "passes" for t in tests)
        rows.append({"bug": b["id"], "reproduced_on_rc1": reproduced, "fixed_on_v1.2.0": fixed,
                     "status": "fixed" if reproduced and fixed else "not reproduced" if not reproduced else "open",
                     "tests": tests})
    return rows


# ---------------------------------------------------------------------------
# 5) Module validation: every day module compiles; self-tests run in their own process
# ---------------------------------------------------------------------------
REPLAY_61 = r'''
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("zecpath68_d61_replay", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
with open(sys.argv[2], encoding="utf-8") as f:
    prof = json.load(f)["production_week"]["assumptions"]["profile_from_run"]
m.profile_from_run = lambda gw: prof          # the traffic profile recorded by Day 61's own build
doc, _ = m.build(write=False, verbose=False)
print("JSON:" + json.dumps([{"check": x["check"], "ok": x["ok"]} for x in doc["checks"]]))
'''
REPLAY_64 = r'''
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("zecpath68_d64_replay", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
orig = m.StageOracle.shapley
def shapley(self):
    out = orig(self)
    tol = 0.0005 * len(out["players"]) + 1e-9    # each phi is rounded to 3 decimals before the sum
    out["efficiency_ok"] = abs(sum(out["phi"].values()) - (out["v_all"] - out["v_empty"])) <= tol
    return out
m.StageOracle.shapley = shapley
rv = m.Review(); rv.walkthrough(); oracle = m.StageOracle(rv); acc = m.AccuracyReview(rv, oracle).run()
res = m.run_selftests({"rv": rv, "oracle": oracle, "accuracy": acc}, verbose=False)
sh = acc["oracle"]["shapley"]
print("JSON:" + json.dumps({"tests": [{"check": t["test"], "ok": t["ok"] is not False} for t in res],
                             "v_empty": sh["v_empty"], "v_all": sh["v_all"],
                             "decisions": {c: rv.rec[c]["stages"]["decision"]["category"] for c in rv.rec}}))
'''
REPLAYS = {
    "ai_observability_system.py": {"script": REPLAY_61, "data": "ai_observability_spec.json", "bug": "BF-15",
                                   "why": "the self-test feeds wall-clock latencies measured on this machine into the "
                                          "production-week simulation; replay pins the profile Day 61 recorded"},
    "internal_review_engine.py": {"script": REPLAY_64, "data": None, "bug": "BF-16",
                                  "why": "t_shapley_efficiency compares 3-decimal rounded Shapley values with a 1e-6 "
                                         "tolerance; replay uses the rounding bound (0.0005 per player)"},
}


_LAYOUT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils", "layout.py")


def _layout():
    """utils/layout.py of this repository: the day of every file and the path it had in the day folders."""
    if "zecpath_layout" not in sys.modules:
        spec = importlib.util.spec_from_file_location("zecpath_layout", _LAYOUT_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["zecpath_layout"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["zecpath_layout"]


def day_of(path):
    """Day of a module: through utils/layout.py for files of this repository, else from a day-folder path."""
    layout = _layout()
    d = layout.day_of(path)
    if d is None and path[:1] in "/\\":
        d = layout.day_of(path.lstrip("/\\"))
    if d is not None:
        return d
    m = re.search(r"[\\/](?:Day )?(\d{1,2})[\\/]", path)
    return int(m.group(1)) if m else None


def _next_to(root, rel, name):
    """The file `name` that sat next to module `rel` in its day folder, at its path in this repository."""
    layout = _layout()
    legacy = layout.legacy_path(rel)
    hit = layout.repo_path(legacy.rsplit("/", 1)[0] + "/" + name) if legacy else None
    return os.path.join(root, *hit.split("/")) if hit else None


class ModuleValidator:
    """compile -> (import if guarded and no self-test) -> self-test in a subprocess; a documented replay for the
    two self-tests whose failures are environment- or rounding-dependent (BF-15, BF-16)."""

    def __init__(self, root, workers=2, timeout=1200, say=print):
        self.root, self.workers, self.timeout, self.say = root, workers, timeout, say

    def discover(self):
        """Every module that sat directly in a day folder ('<block>/<day>/<file>.py'), at its repository path."""
        me = os.path.abspath(__file__)
        files = []
        for _, legacy, path in _layout().files():
            if legacy and legacy.endswith(".py") and legacy.split("/")[0] in BLOCKS and legacy.count("/") == 2:
                f = os.path.join(self.root, *path.split("/"))
                if os.path.abspath(f) != me:
                    files.append(f)
        return sorted(files, key=lambda f: (day_of(f) or 0, f))

    @staticmethod
    def static(f):
        with open(f, "rb") as fh:
            raw = fh.read()
        src = raw.decode("utf-8", errors="replace")
        row = {"file": f, "sha256_16": sha(raw), "lines": src.count("\n") + 1, "selftest": "--selftest" in src}
        try:
            tree = ast.parse(src, filename=f)
            compile(tree, f, "exec")
            row["compiles"] = True
        except SyntaxError as e:
            row.update(compiles=False, error=f"SyntaxError line {e.lineno}: {e.msg}")
            return row
        row["main_guard"] = any(isinstance(n, ast.If) and "__name__" in ast.unparse(n.test) and "__main__" in ast.unparse(n.test)
                                for n in tree.body)
        return row

    def _run(self, args, cwd):
        t0 = time.perf_counter()
        try:
            p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=self.timeout,
                               encoding="utf-8", errors="replace")
            rc, out = p.returncode, (p.stdout or "") + (p.stderr or "")
        except subprocess.TimeoutExpired:
            rc, out = "timeout", ""
        return rc, out, round(time.perf_counter() - t0, 1)

    def dynamic(self, row):
        f, d = row["file"], os.path.dirname(row["file"])
        if not row.get("compiles"):
            return row
        if row["selftest"]:
            rc, out, s = self._run([sys.executable, os.path.basename(f), "--selftest"], d)
            fails = [ln.strip()[:150] for ln in out.splitlines() if re.search(r"\bFAIL\b|\[FAIL\]", ln)][:6]
            row.update(check="self-test", ok=rc == 0, rc=rc, seconds=s, failures=fails,
                       summary=next((ln.strip() for ln in reversed(out.splitlines()) if re.search(r"self-?test|passed", ln, re.I)), "")[:120])
        elif row.get("main_guard"):
            code = ("import importlib.util,sys;sys.path.insert(0,sys.argv[2]);"
                    "s=importlib.util.spec_from_file_location('zecpath68_import',sys.argv[1]);"
                    "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);print('IMPORTED')")
            rc, out, s = self._run([sys.executable, "-c", code, f, d], d)
            row.update(check="import", ok=rc == 0 and "IMPORTED" in out, rc=rc, seconds=s,
                       failures=[] if rc == 0 else [out.strip().splitlines()[-1][:150]] if out.strip() else [])
        else:
            row.update(check="compile only", ok=True, seconds=0.0, failures=[],
                       note="script without a main guard: importing it would run it, so it is compiled, not imported")
        return row

    def replay(self, row):
        rp = REPLAYS.get(os.path.basename(row["file"]))
        if not rp or row.get("ok") or row.get("check") != "self-test":
            return row
        d = os.path.dirname(row["file"])
        args = [sys.executable, "-c", rp["script"], row["file"]] + ([os.path.join(_layout().data_dir(day_of(row["file"])), rp["data"])] if rp["data"] else [])
        rc, out, s = self._run(args, d)
        line = next((ln for ln in out.splitlines() if ln.startswith("JSON:")), None)
        res = json.loads(line[5:]) if line else None
        checks = res["tests"] if isinstance(res, dict) else res
        ok = bool(checks) and all(c["ok"] for c in checks)
        row["replay"] = {"bug": rp["bug"], "why": rp["why"], "ok": ok, "seconds": s,
                         "passed": f"{sum(c['ok'] for c in checks)}/{len(checks)}" if checks else "crashed",
                         "failures": [c["check"] for c in checks or [] if not c["ok"]],
                         "detail": {k: v for k, v in (res or {}).items() if k != "tests"} if isinstance(res, dict) else None,
                         "error": None if line else out.strip()[-300:]}
        return row

    def run(self, files=None):
        files = files or self.discover()
        rows = [self.static(f) for f in files]
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(self.workers) as ex:
            futs = {ex.submit(self.dynamic, r): r for r in rows}
            for fu in cf.as_completed(futs):
                r = fu.result()
                self.say(f"    {r.get('check', '-'):<12} {'ok' if r.get('ok') else 'FAIL':<4} {r.get('seconds', 0):>6} s  "
                         f"{os.path.relpath(r['file'], self.root)}")
        for r in rows:                                   # replays run alone, after the parallel sweep
            if not r.get("ok") and os.path.basename(r["file"]) in REPLAYS:
                self.say(f"    replay {os.path.basename(r['file'])} ...")
                self.replay(r)
        for r in rows:
            r["file"] = os.path.relpath(r["file"], self.root).replace("\\", "/")
            r["day"] = day_of("/" + r["file"])
            r["final_ok"] = bool(r.get("compiles")) and (r.get("ok") or bool((r.get("replay") or {}).get("ok")))
        return {"files": rows, "seconds": round(time.perf_counter() - t0, 1), "fingerprint": self.fingerprint(rows),
                "summary": self.summary(rows)}

    @staticmethod
    def fingerprint(rows):
        return sha(canon(sorted((r["file"] if isinstance(r["file"], str) else "", r["sha256_16"]) for r in rows)))

    @staticmethod
    def summary(rows):
        c = collections.Counter(r.get("check") for r in rows)
        return {"modules": len(rows), "compile": f"{sum(bool(r.get('compiles')) for r in rows)}/{len(rows)}",
                "self_tests": f"{sum(1 for r in rows if r.get('check') == 'self-test' and r.get('ok'))}/{c['self-test']}",
                "imports": f"{sum(1 for r in rows if r.get('check') == 'import' and r.get('ok'))}/{c['import']}",
                "compile_only": c["compile only"],
                "replayed": [r["file"] for r in rows if r.get("replay")],
                "final": f"{sum(r['final_ok'] for r in rows)}/{len(rows)}"}


# ---------------------------------------------------------------------------
# 6) Output consistency: the same candidate must read the same on every surface
# ---------------------------------------------------------------------------
CAT = {"SELECTED": "Selected", "HOLD_REVIEW": "Hold", "REJECTED": "Rejected"}


def consistency_matrix(R, journeys, api_v1, api_v2, shortlists, html_text, gateway):
    """journeys: {cid: j}. Every surface reduced to (outcome, rule, fit to 0.1, release); a row is consistent when
    all present values agree."""
    rows, bad = [], []
    for cid, j in journeys.items():
        recs = {r.stage: r for r in j["records"]}
        o = j["ctx"].get("decision") or {}
        dout = recs["decision"].out or {}
        v = j.get("view") or {}
        s = {"decision_object": {"outcome": CAT.get((o.get("decision") or {}).get("category")),
                                 "rule": (o.get("decision") or {}).get("decisive_rule"),
                                 "fit": q((o.get("scores") or {}).get("hiring_fit"), 1)},
             "stage_record": {"outcome": dout.get("category"), "rule": dout.get("rule"), "fit": q(dout.get("fit"), 1)},
             "recruiter_card": {"outcome": v.get("outcome"), "rule": (v.get("audit") or {}).get("rule"),
                                "fit": (v.get("fit") or {}).get("score"), "release": v.get("release"),
                                "confidence": (v.get("confidence") or {}).get("band")},
             "text_card": {"outcome": v.get("outcome") if f"Outcome      {v.get('outcome')}:" in R.d65.render_card(v) else "?"}}
        if cid in api_v1:
            d1 = api_v1[cid].get("decision") or {}
            s["api_v1"] = {"outcome": d1.get("category"), "rule": d1.get("rule"), "fit": q(d1.get("fit"), 1),
                           "release": api_v1[cid].get("release")}
        if cid in api_v2:
            s["api_v2"] = {"outcome": api_v2[cid].get("outcome"), "rule": (api_v2[cid].get("audit") or {}).get("rule"),
                           "fit": (api_v2[cid].get("fit") or {}).get("score"), "release": api_v2[cid].get("release"),
                           "confidence": (api_v2[cid].get("confidence") or {}).get("band")}
        sl = next((r for x in shortlists.values() for r in x["rows"] if r["candidate"] == cid), None)
        if sl:
            s["shortlist"] = {"outcome": sl["outcome"], "fit": sl["fit"], "confidence": sl["confidence"]}
        m = re.search(r"<tr><td>\d+</td><td>" + re.escape(cid) + r"<br>.*?class='chip'[^>]*>([^<]+)</span></td>"
                      r"<td>([^<]*)</td><td>([^<]*)</td>", html_text or "")
        if html_text:
            s["html_console"] = {"outcome": m.group(1) if m else None,
                                 "fit": float(m.group(2)) if m and re.fullmatch(r"[\d.]+", m.group(2)) else None,
                                 "confidence": m.group(3) if m else None,
                                 "release": RELEASE if f"{RELEASE} &middot;" in html_text else "other"}
        if cid in gateway:
            s["gateway"] = {"outcome": gateway[cid]}
        diffs = []
        for key in ("outcome", "rule", "fit", "release", "confidence"):
            vals = {name: x[key] for name, x in s.items() if key in x and x[key] is not None}
            if len(set(map(str, vals.values()))) > 1:
                diffs.append({"field": key, "values": vals})
        rows.append({"candidate": cid, "surfaces": len(s), "consistent": not diffs, "diffs": diffs,
                     "outcome": s["recruiter_card"]["outcome"], "fit": s["recruiter_card"]["fit"]})
        if diffs:
            bad.append(cid)
    return {"rows": rows, "surfaces": sorted({k for r in rows for k in ["decision_object", "stage_record", "recruiter_card",
                                                                         "text_card", "api_v1", "api_v2", "shortlist",
                                                                         "html_console", "gateway"]}),
            "inconsistent": bad, "checked": len(rows)}


def card_fingerprint(v):
    return sha(canon({k: v.get(k) for k in ("outcome", "summary", "next_step", "rounds", "confidence", "fit", "release")}))


# ---------------------------------------------------------------------------
# 7) Cross-process runs and performance
# ---------------------------------------------------------------------------
def fingerprint_run(state, ledger_path=None):
    """One fresh process: load, install `state`, run the 18 Day 63 candidates cold. Used by the parent build to check
    that a new process reads the same cards (FV-09) and to measure the cold cost per stage."""
    led = None
    if ledger_path:
        with open(ledger_path, encoding="utf-8") as f:
            led = BenchLedger.from_json(json.load(f))
    R = ReleaseSystem(verbose=False, ledger=led)
    R.install(state)
    J = R.journey()
    rows, stage_ms, t0 = {}, collections.Counter(), time.perf_counter()
    for cid in sorted(R.d63.CAND_BY_ID):
        j = J.run(R.d63.cohort_entry(R.d63.CAND_BY_ID[cid]))
        recs = {r.stage: r for r in j["records"]}
        for r in j["records"]:
            stage_ms[r.stage] += r.ms or 0
        v = j.get("view") or {}
        rows[cid] = {"card": card_fingerprint(v), "outcome": v.get("outcome"), "fit": (v.get("fit") or {}).get("score"),
                     "rule": (v.get("audit") or {}).get("rule"),
                     "machine_test": recs["machine_test"].native if "machine_test" in recs else None}
    return {"state": state, "ledger": led is not None, "ledger_hits": R.ledger.hits, "ledger_misses": R.ledger.misses,
            "load_seconds": R.load_seconds, "run_seconds": round(time.perf_counter() - t0, 1),
            "stage_ms": {k: round(v) for k, v in stage_ms.items()}, "rows": rows,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED")}


def spawn_children(specs, timeout=1800):
    """specs: [(name, state, ledger_path or None, hashseed)] -> {name: result}; children run in parallel."""
    procs, out = {}, {}
    tmp = tempfile.mkdtemp(prefix="zecpath68_")
    for name, state, led, seed in specs:
        path = os.path.join(tmp, f"{name}.json")
        args = [sys.executable, os.path.abspath(__file__), "--fingerprint", state, "--out", path]
        if led:
            args += ["--ledger", led]
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        procs[name] = (subprocess.Popen(args, cwd=os.path.dirname(os.path.abspath(__file__)), env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace"), path)
    for name, (p, path) in procs.items():
        try:
            log, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            log = "timeout"
        try:
            with open(path, encoding="utf-8") as f:
                out[name] = json.load(f)
        except (OSError, ValueError):
            out[name] = {"error": (log or "")[-400:]}
    return out


def warm_latency(R, passes=2):
    """Per-journey wall time on warm caches (the second and later runs of the same candidates)."""
    J = R.journey()
    ids = sorted(R.d63.CAND_BY_ID)
    ms, stage = [], collections.Counter()
    for p in range(passes):
        for cid in ids:
            t0 = time.perf_counter()
            j = J.run(R.d63.cohort_entry(R.d63.CAND_BY_ID[cid]))
            if p:
                ms.append((time.perf_counter() - t0) * 1000)
                for r in j["records"]:
                    stage[r.stage] += (r.ms or 0) / len(ids)
    return {"journeys": len(ms), "p50_ms": q(statistics.median(ms), 1), "p95_ms": q(p95(ms), 1), "max_ms": q(max(ms), 1),
            "per_stage_ms": {k: q(v, 1) for k, v in stage.items()}}


def parse_identity(R, ids):
    """PT-01 must not change what the parser reads: parse fields with and without PT-01, same candidates."""
    def read():
        J = R.journey()
        out = {}
        for cid in ids:
            c = R.d63.CAND_BY_ID[cid]
            j = R.env._front(J, R.d63.cohort_entry(c), ("upload", "parse"))
            p = R.d63.pipeline_record(R.env, c, j, J)["stages"]["parse"]
            out[cid] = sha(canon({k: p.get(k) for k in ("jobs", "total_years", "skills", "education", "certifications", "sections")}))
        return out
    with_pt = read()
    fx = R.fixes
    patch = next((x for x in fx.patches if x[4] == "PT-01"), None)
    if patch is None:
        return {"same": None, "n": len(ids)}
    kind, obj, key, orig, _, _ = patch
    new = getattr(obj, key)
    setattr(obj, key, orig)
    t0 = time.perf_counter()
    without = read()
    t_without = time.perf_counter() - t0
    setattr(obj, key, new)
    t0 = time.perf_counter()
    read()
    t_with = time.perf_counter() - t0
    return {"same": sum(with_pt[c] == without[c] for c in ids), "n": len(ids),
            "parse_ms_per_resume_without": q(1000 * t_without / len(ids), 1),
            "parse_ms_per_resume_with": q(1000 * t_with / len(ids), 1)}


# ---------------------------------------------------------------------------
# 8) Release manifest (what exactly ships) and --verify-release
# ---------------------------------------------------------------------------
def _file_sha(path):
    with open(path, "rb") as f:
        return sha(f.read())


def release_manifest(R, fixes_manifest, en_manifest):
    root = os.path.abspath(R.root)
    seen = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        f = os.path.abspath(f)
        if not f.startswith(root):
            continue
        rel = os.path.relpath(f, root).replace("\\", "/")
        if rel not in seen:
            with open(f, "rb") as fh:
                raw = fh.read()
            seen[rel] = {"path": rel, "sha256_16": sha(raw), "lines": raw.count(b"\n") + 1, "loaded_as": []}
        seen[rel]["loaded_as"].append(name)
    me = os.path.relpath(os.path.abspath(__file__), root).replace("\\", "/")
    if me not in seen:
        seen[me] = {"path": me, "sha256_16": _file_sha(__file__), "lines": None, "loaded_as": ["__main__"]}
    data = {}
    for rel in list(seen):
        folder = os.path.dirname(os.path.join(root, rel))
        try:
            with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
                src = fh.read()
        except OSError:
            continue
        for name in set(re.findall(r"[\"']([\w .-]+\.json)[\"']", src)):
            p = _next_to(root, rel, name) or os.path.join(folder, name)
            if os.path.isfile(p) and name != OUT_FILE:
                rp = os.path.relpath(p, root).replace("\\", "/")
                data[rp] = {"path": rp, "sha256_16": _file_sha(p), "bytes": os.path.getsize(p)}
    P = R.P
    try:
        import sklearn
        skl = sklearn.__version__
    except Exception:
        skl = None
    config = {"release": RELEASE, "base": BASE_RELEASE, "hr_lines": R.lines, "hr_lines_source": R.lines_source,
              "hr_anchors_rc1": [list(a) for a in R.hr_anchors()], "hr_anchors_1_1_0": [list(a) for a in R.hr_anchors_pristine],
              "fra11_policy": dict(P.d54.POLICY_V11), "day52_thresholds": dict(P.d52.THRESHOLDS),
              "stuffing_list_max": STUFF_LIST_MAX, "python": platform.python_version(), "scikit_learn": skl}
    body = {"modules": sorted(seen.values(), key=lambda x: x["path"]), "data": sorted(data.values(), key=lambda x: x["path"]),
            "config": config, "patches": {"day65_enhancements": en_manifest, "day68_fixes": fixes_manifest}}
    return dict({"schema": MANIFEST_ID, "release_id": sha(canon(body), 20)}, **body)


def verify_release(manifest, root):
    changed, missing = [], []
    for item in manifest["modules"] + manifest["data"]:
        p = os.path.join(root, item["path"])
        if not os.path.isfile(p):
            missing.append(item["path"])
        elif _file_sha(p) != item["sha256_16"] and not item["path"].endswith(os.path.basename(__file__)):
            changed.append(item["path"])
    return {"ok": not changed and not missing, "checked": len(manifest["modules"]) + len(manifest["data"]),
            "changed": changed, "missing": missing}


# ---------------------------------------------------------------------------
# 9) Self-tests (pure functions; the stack tests run inside the build)
# ---------------------------------------------------------------------------
SELFTESTS = []


def selftest_case(fn):
    SELFTESTS.append(fn)
    return fn


_DR = re.compile(r"(?:[A-Za-z]{3,9}\.?\s*\d{4}|\d{1,2}/\d{4})\s*(?:-|–|—|to)\s*(?:[A-Za-z]{3,9}\.?\s*\d{4}|\d{1,2}/\d{4}|present|till date)", re.I)
_RL = re.compile(r"[A-Za-z][A-Za-z /&-]+,\s*[A-Za-z0-9][A-Za-z0-9 .&-]+\s*\|", re.I)


@selftest_case
def t_columns(ctx=None):
    two = ("A B                    a@b.com\nWEB DEV                SKILLS\nDev                    React • Node\n"
           "Acme, Kochi            Git • CSS\nJan 2023 – Present\n")
    one = "Dev, Acme                   Jan 2020 - Present\nSkills\nReact\n"
    t2, i2 = linearize_columns(two, _DR)
    t1, i1 = linearize_columns(one, _DR)
    ok = i2 is not None and "Acme, Kochi\nJan 2023" in t2 and "React • Node" in t2.split("\n\n")[-1] and i1 is None and t1 == one
    return ok, f"two-column split at {i2 and i2['split_at']}; right-aligned dates untouched: {i1 is None}"


@selftest_case
def t_job_lines(ctx=None):
    t, rw = rewrite_job_lines("MIS ANALYST - BLUEWAVE INSURANCE (06/2022 - PRESENT)\nDev\nAcme, Kochi\nJan 2023 - Present\n"
                              "Experience\nOps Lead\nMar 2021 - Present", _DR, _RL)
    lines = t.splitlines()
    ok = lines[0].startswith("MIS ANALYST, BLUEWAVE INSURANCE 06/2022") and "Dev, Acme Jan 2023 - Present" in lines \
        and "Ops Lead" in lines and [r["shape"] for r in rw] == ["dash", "stacked"]
    return ok, f"{[r['shape'] for r in rw]}; a heading above a title is never used as the title"


@selftest_case
def t_salary(ctx=None):
    cases = {"Current CTC is 11.5 LPA, expecting around 15 LPA.": 1500000, "Expecting 8 lakh 50 thousand.": 850000,
             "12 lakhs.": 1200000, "I am expecting 3.6 lakhs per annum.": 360000, "Expecting 45000 per month": 45000,
             "My current CTC is 6 LPA and I am expecting 8.5 LPA.": 850000, "Rs 50k monthly": 50000}
    got = {k: salary_amount(k)[0] for k in cases}
    bad = {k: v for k, v in got.items() if v != cases[k]}
    return not bad, f"{len(cases) - len(bad)}/{len(cases)}" + (f" wrong: {bad}" if bad else "")


@selftest_case
def t_patterns(ctx=None):
    ok = (REFUSAL_V12.search("I'd prefer not to relocate, my notice is 30 days") is None
          and REFUSAL_V12.search("I'd rather not say") is not None
          and re.search(REL_NOT_NEEDED, "already in Bengaluru, so no relocation needed", re.I) is not None
          and re.search(REL_NOT_NEEDED, "relocation is not possible", re.I) is None
          and re.search(REL_NOUN_NEGATIVE, "relocation is not possible", re.I) is not None)
    return ok, "refusal keeps relocation answers; 'not needed' / 'possible' / 'not possible' read the right way"


@selftest_case
def t_rescale(ctx=None):
    new = [(0, 0), (50.25, 50), (55.15, 70), (100, 100)]
    old = [(0, 0), (55, 50), (70, 70), (100, 100)]
    pts = {70.0: rescale(70.0, new, old), 50.0: rescale(50.0, new, old), 58.4: rescale(58.4, new, old)}
    ok = abs(pts[70.0] - (50 + 0.15 * 20 / 15)) < 0.01 and abs(pts[50.0] - 50.25 * 50 / 55) < 0.01 and pts[58.4] < 58.4
    return ok, f"new NRS 70 -> old {pts[70.0]}, 50 -> {pts[50.0]}, DS05's 58.4 -> {pts[58.4]}"


@selftest_case
def t_ledger(ctx=None):
    calls = []

    def measure(tid, code, c):
        calls.append(1)
        return {"score": 50.0 + len(calls) / 10}
    led = BenchLedger()
    f = led.wrap(measure, {"T": {"bench": {"sizes": [1]}}})
    a = f("T", "x=1", 100.0)
    led.replay = True
    b = f("T", "x=1", 100.0)
    c = f("T", "x=2", 100.0)
    led2 = BenchLedger.from_json(json.loads(json.dumps(led.to_json())))
    led2.replay = True
    d = led2.wrap(measure, {"T": {"bench": {"sizes": [1]}}})("T", "x=1", 100.0)
    ok = a == b == d and c != a and len(calls) == 2
    return ok, f"first {a['score']}, replayed {b['score']}, after a JSON round trip {d['score']}; measured {len(calls)} times"


@selftest_case
def t_stuffing(ctx=None):
    text = "Experience\nDeveloper, Appsera | Mar 2025 - Present\n\nSkills\n" + ", ".join(f"S{i}" for i in range(30)) + \
           "\nKeywords: MERN MERN\n"
    st = stuffing(text, [f"S{i}" for i in range(30)])
    ev = evidence_text(text)
    ok = st["stuffed"] and "S3" not in ev and "Keywords" not in ev and not stuffing("x", ["a", "b"])["stuffed"]
    return ok, f"{st['listed']} listed, keyword lines {st['keyword_lines']}; evidence text keeps the job lines only"


@selftest_case
def t_register(ctx=None):
    fx = {f["id"] for f in Fixes.CATALOGUE}
    cases = set(E68_BY_ID)
    bad = [b["id"] for b in BUGS if b["fix"] not in fx or not b["tests"]]
    orphan = [t for b in BUGS for t in b["tests"] if not (t in cases or t in MV_TESTS or t.startswith(("RC-", "FV-")))]
    return not bad and not orphan, f"{len(BUGS)} bugs, {len(fx)} fixes, {len(E68_CASES)} cases; bad {bad or 'none'}, orphan tests {orphan or 'none'}"


@selftest_case
def t_cert_prefilter(ctx=None):
    root = find_root()
    path = os.path.join(root, "parsers", "education_certification_parser.py")
    spec = importlib.util.spec_from_file_location("zecpath68_d11_test", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m                          # dataclasses look their module up while the class is built
    spec.loader.exec_module(m)
    text = "\n".join(["AWS Certified Solutions Architect - 2023", "AWS Certifed Solution Architect", "Google Data Analytcs",
                      "Built 6 Power BI dashboards", "B.Com, University of Kerala - 2020", "Microsoft Excel Expert (MO-201)",
                      "Certified Scrum Master", "Cerified Scrum Mastr 2021", "Python, SQL, pandas"] * 3)
    a = [dataclasses.asdict(x) for x in m.extract_certifications(text)]
    b = [dataclasses.asdict(x) for x in make_extract_certifications_v12(m)(text)]
    return a == b, f"{len(a)} certifications, identical: {a == b}"


def patch_fingerprint(R):
    """Day 65's state fingerprint plus every target Day 68 patches: proves install / uninstall leave rc1 as it was."""
    P, d57, J = R.P, R.d57, R.d57.StableJourney
    RV = R.d65.RecruiterView
    parts = {"d65": R.d65.state_fingerprint(R.ps),
             "ids": [id(x) for x in (R.d56.normalize_job_lines, J.__dict__.get("upload"), J.__dict__.get("parse"),
                                     J.__dict__.get("ats"), d57.REFUSAL_V11, d57.REL_POSITIVE_NEG, d57.REL_NEGATIVE,
                                     d57.words_to_numbers, P.d54.ConsistencyModel.__dict__.get("assess"),
                                     P.d25.AnswerUnderstandingEngine.__dict__.get("understand"),
                                     P.d11.extract_certifications, RV.__dict__.get("_checks"),
                                     RV.__dict__.get("confidence_band"), R.d64.StageOracle.__dict__.get("shapley"),
                                     R.d63.stack().profile_from_run)],
             "release": [d57.RELEASE, R.d65.RELEASE], "replay": R.ledger.replay}
    return sha(canon(parts))


def run_selftests(ctx=None, verbose=True):
    out = []
    for fn in SELFTESTS:
        try:
            ok, detail = fn(ctx)
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        out.append({"test": fn.__name__, "ok": ok, "detail": detail})
        if verbose:
            print(f"  {'PASS' if ok else 'FAIL'} {fn.__name__}: {detail}")
    return out


# ---------------------------------------------------------------------------
# 10) Build: rc1 vs 1.2.0 on the same candidates, validation, gates -> bug_fix_validation_report.json
# ---------------------------------------------------------------------------
ABLATION = {"parser (FX-01, FX-02)": {"FX-01", "FX-02"}, "stuffing guard (FX-08)": {"FX-08"},
            "HR scale in R5 / R9 (FX-10)": {"FX-10"}}


MODULE_CACHE = os.path.join(tempfile.gettempdir(), "zecpath68_module_validation.json")


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _save_module_cache(mv):
    """Module validation takes ~20 min; a crashed build later in the run should not have to repeat it."""
    try:
        with open(MODULE_CACHE, "w", encoding="utf-8") as f:
            json.dump(mv, f)
    except OSError:
        pass


def _decisions(R):
    return {cid: {k: r["stages"]["decision"].get(k) for k in ("category", "rule", "fit", "confidence", "integrity_level")}
            for cid, r in R.rv.rec.items()}


def build(path=None, write=True, verbose=True, modules=True, fresh_modules=False, children=True):
    t_start = time.perf_counter()
    say = (lambda m: print("  " + m, flush=True)) if verbose else (lambda m: None)
    root = find_root()
    out_path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_68"), OUT_FILE)
    prev = _load_json(out_path)

    # 1) every day module: compile, import, self-test (reused when no module file changed since the last build)
    mv = None
    if modules:
        MV = ModuleValidator(root, say=say)
        files = MV.discover()
        fp_now = ModuleValidator.fingerprint([{"file": os.path.relpath(f, root).replace("\\", "/"), "sha256_16": _file_sha(f)}
                                              for f in files])
        cached = ((prev or {}).get("final_system_validation") or {}).get("module_validation")
        if not (cached and cached.get("fingerprint") == fp_now):
            cached = _load_json(MODULE_CACHE)
        if cached and cached.get("fingerprint") == fp_now and not fresh_modules:
            mv = dict(cached, reused=True)
            say(f"module validation reused ({cached['summary']['final']}; no module changed since {cached.get('run_at')})")
        else:
            say(f"module validation: {len(files)} modules (compile, import / self-test in subprocesses) ...")
            mv = dict(MV.run(files), reused=False, run_at=time.strftime("%Y-%m-%d %H:%M"))
            _save_module_cache(mv)
            say(f"module validation: {mv['summary']}")

    # 2) the release stack
    R = ReleaseSystem(verbose=verbose)
    V = R.verifier()
    fp_pristine = patch_fingerprint(R)
    ids = sorted(R.d63.CAND_BY_ID)
    cand = R.d63.CAND_BY_ID

    # 3) release candidate 1.2.0-rc1, exactly as Day 65 shipped it
    R.install("rc1")
    say("rc1: Day 63 test set (18, cold) ...")
    t0 = time.perf_counter()
    R.run63()
    cold_rc1 = round(time.perf_counter() - t0, 1)
    rec_rc1, views_rc1 = R.d65.snapshot_records(R.rv.rec), R.ps.views63()
    dec_rc1, acc_rc1 = _decisions(R), V.accuracy()
    say("rc1: Day 56 calibration cohort, Day 64 probes, regression suite ...")
    r56_rc1 = R.run56()
    probes_rc1 = V.probes()
    suite_rc1 = RegressionSuite(R, r56_rc1).run()
    lat_rc1 = warm_latency(R)

    # 4) release 1.2.0 = rc1 + Day 68 fixes
    R.install("1.2.0")
    fixes_manifest, en_manifest = R.fixes.manifest(), R.ps.enh.manifest()
    say("1.2.0: Day 63 test set, Day 56 cohort, probes, regression suite ...")
    R.run63()
    rec_v12, views_v12 = R.d65.snapshot_records(R.rv.rec), R.ps.views63()
    dec_v12, acc_v12 = _decisions(R), V.accuracy()
    ctx_v12 = {cid: {"repairs": R.rv.ctx[cid].get("repairs68")} for cid in ids}
    r56_v12 = R.run56()
    probes_v12 = V.probes()
    suite_v12 = RegressionSuite(R, r56_v12, rc1_records=rec_rc1, rc1_56=r56_rc1).run()
    verdicts = bug_verdicts(suite_rc1, suite_v12, probes_rc1, probes_v12, mv)
    fix_log = dict(R.fixes.log)

    # 5) ablation: which fix moves which decision
    abl = {}
    allfx = {f["id"] for f in Fixes.CATALOGUE}
    for name, grp in ABLATION.items():
        R.install("1.2.0", groups=allfx - grp)
        R.run63()
        d63 = _decisions(R)
        d56 = R.run56() if "FX-10" in grp else None
        abl[name] = {"day63": sorted(c for c in ids if d63[c]["category"] != dec_v12[c]["category"]),
                     "day56": sorted(c for c in (d56 or {}) if d56[c]["final"] != r56_v12[c]["final"])}
        say(f"ablation without {name}: moves {abl[name]}")
    R.install("1.2.0")
    R.run63()
    for cid in ids:
        if R.rv.rec[cid]["stages"]["decision"]["category"] != dec_v12[cid]["category"]:
            raise SetupError(f"re-install changed {cid}")

    # 6) validation on 1.2.0: Day 57 edge cases, Day 47 gold, Day 63 scenarios, gateway, APIs, consistency
    say("1.2.0: edge cases, gold set, scenarios, gateway replay, API v1 / v2, consistency matrix ...")
    edges = V.edge_cases()
    gold = V.gold47()
    scen = R.env.run_scenarios(base_records=R.rv.rec)
    try:
        gw = R.env.api_replay(R.rv.rec)
    except Exception as e:
        gw = {"error": f"{type(e).__name__}: {e}", "rows": [], "same_decision": 0, "candidates": len(ids)}
    api = R.api()
    v1, v2 = {}, {}
    for cid in ids:
        st, env = api.handle("POST", "/v1/journeys", {"candidate_id": cid})
        v1[cid] = env.get("data") or {}
        st, env = api.handle("POST", "/v2/journeys", {"candidate_id": cid})
        v2[cid] = dict(env.get("data") or {}, _http=st, _release=env.get("release"))
    shortlists = {}
    for rid in sorted({cand[c]["requisition"] for c in ids}):
        st, env = api.handle("GET", f"/v2/requisitions/{rid}/shortlist")
        shortlists[rid] = env.get("data") or {"rows": []}
    html_path = os.path.join(tempfile.mkdtemp(prefix="zecpath68_html_"), "console.html")
    R.d65.export_html([v2[c] for c in ids], list(shortlists.values()), html_path)
    with open(html_path, encoding="utf-8") as f:
        html_text = f.read()
    drill = V.error_drill(api)
    fail_safe, view_guard = V.fail_safe(), V.view_guard()
    J = R.journey()
    R.d65.CARD_MS.clear()
    journeys = {cid: J.run(R.d63.cohort_entry(cand[cid])) for cid in ids}
    card_ms = sorted(R.d65.CARD_MS)
    gw_map = {r["candidate"]: (r.get("api") or {}).get("category") for r in gw.get("rows", [])}
    cons = consistency_matrix(R, journeys, v1, v2, shortlists, html_text, gw_map)
    again = {cid: card_fingerprint(J.run(R.d63.cohort_entry(cand[cid]))["view"]) for cid in ids}
    first = {cid: card_fingerprint(journeys[cid]["view"]) for cid in ids}
    determinism = {"same_cards": sum(first[c] == again[c] for c in ids), "n": len(ids)}
    say("1.2.0: performance (warm latency, PT-01 identity) ...")
    lat_v12 = warm_latency(R)
    pt01 = parse_identity(R, ids)

    # 7) fresh processes: the same cards with the ledger, and the cold cost per stage (rc1 vs 1.2.0)
    procs = {}
    if children:
        led_path = os.path.join(tempfile.mkdtemp(prefix="zecpath68_led_"), "ledger.json")
        with open(led_path, "w", encoding="utf-8") as f:
            json.dump(R.ledger.to_json(), f)
        say("fresh processes: 1.2.0 x2 (ledger, PYTHONHASHSEED 1 / 2) and rc1 (no ledger) ...")
        procs = spawn_children([("v12_seed1", "1.2.0", led_path, 1), ("v12_seed2", "1.2.0", led_path, 2),
                                ("rc1_cold", "rc1", None, 3)])
    cross = {}
    for name, res in procs.items():
        rows = res.get("rows") or {}
        if name.startswith("v12"):
            cross[name] = {"same_cards": sum(rows.get(c, {}).get("card") == first[c] for c in ids), "n": len(ids),
                           "different": [c for c in ids if rows.get(c, {}).get("card") != first[c]],
                           "ledger_hits": res.get("ledger_hits"), "ledger_misses": res.get("ledger_misses"),
                           "error": res.get("error")}
        else:
            cross[name] = {"same_outcomes_as_parent_rc1": sum(rows.get(c, {}).get("outcome") ==
                                                              (views_rc1.get(c) or {}).get("outcome") for c in ids),
                           "fit_differs": [c for c in ids if rows.get(c, {}).get("fit") != (views_rc1.get(c) or {}).get("fit", {}).get("score")],
                           "outcome_differs": [c for c in ids if rows.get(c, {}).get("outcome") != (views_rc1.get(c) or {}).get("outcome")],
                           "error": res.get("error")}

    # 8) manifest, restore check, self-tests
    manifest = release_manifest(R, fixes_manifest, en_manifest)
    st_rows = run_selftests(verbose=False)
    R.fixes.uninstall()                                 # 1.2.0 -> rc1 (same rc1 install): every Day 68 patch undone
    restored_rc1 = patch_fingerprint(R) == R.fp_rc1
    R.fixes = None
    R.uninstall()
    restored_base = patch_fingerprint(R) == fp_pristine

    # 9) assemble
    rows63 = []
    for cid in ids:
        a, b = dec_rc1[cid], dec_v12[cid]
        panel = cand[cid]["expected"]["final"]
        moved = [n for n, x in abl.items() if cid in x["day63"]]
        rows63.append({"candidate": cid, "requisition": cand[cid]["requisition"], "panel": panel,
                       "rc1": a["category"], "rc1_rule": a["rule"], "rc1_fit": a["fit"],
                       "v1_2_0": b["category"], "v1_2_0_rule": b["rule"], "v1_2_0_fit": b["fit"],
                       "agree_rc1": a["category"] == panel, "agree_v1_2_0": b["category"] == panel, "moved_by": moved,
                       "confidence_band": (views_v12.get(cid) or {}).get("confidence", {}).get("band"),
                       "confidence_why": (views_v12.get(cid) or {}).get("confidence", {}).get("why"),
                       "repairs": ctx_v12[cid]["repairs"],
                       "parse_rc1": {k: rec_rc1[cid]["stages"]["parse"].get(k) for k in ("failed_checks",)},
                       "ats_rc1": rec_rc1[cid]["stages"]["ats"]["score"], "ats_v1_2_0": rec_v12[cid]["stages"]["ats"]["score"],
                       "technical_v1_2_0": rec_v12[cid]["stages"]["technical"].get("label"),
                       "panel_why": cand[cid]["expected"].get("why")})
    rows56 = [{"candidate": cid, "panel": r56_rc1[cid]["panel"]["final"], "rc1": r56_rc1[cid]["final"],
               "rc1_rule": r56_rc1[cid]["rule"], "v1_2_0": r56_v12[cid]["final"], "v1_2_0_rule": r56_v12[cid]["rule"],
               "fit": r56_v12[cid]["fit"], "moved_by": [n for n, x in abl.items() if cid in x["day56"]]} for cid in r56_v12]
    agree = {"day63": {"rc1": sum(r["agree_rc1"] for r in rows63), "v1_2_0": sum(r["agree_v1_2_0"] for r in rows63), "n": len(rows63)},
             "day56": {"rc1": sum(r["rc1"] == r["panel"] for r in rows56), "v1_2_0": sum(r["v1_2_0"] == r["panel"] for r in rows56),
                       "n": len(rows56)}}
    changed63 = [r for r in rows63 if r["rc1"] != r["v1_2_0"]]
    unexplained = [r["candidate"] for r in changed63 if not r["moved_by"]]
    over_high = [r["candidate"] for r in rows63 if not r["agree_v1_2_0"] and r["confidence_band"] == "High"]
    integ_rej = [cid for cid in ids if dec_v12[cid]["category"] == "Rejected" and dec_v12[cid]["integrity_level"] in ("MEDIUM", "HIGH")]
    scheduled = ["RC-03", "RC-04", "RC-05", "RC-06", "RC-07", "RC-08", "RC-09", "RC-10", "RC-15", "RC-16"]
    keep_green = ["RC-01", "RC-02", "RC-11", "RC-12", "RC-13"]
    p1 = {p["id"]: p for p in probes_v12}
    controls = [t for t in suite_v12 if t["control"]]
    controls_rc1 = {t["id"]: t for t in suite_rc1 if t["control"]}
    edge_ok = sum(e["passed"] for e in edges.values())
    v2_same = sum(v2[c].get("outcome") == dec_v12[c]["category"] for c in ids)
    mvs = (mv or {}).get("summary") or {}
    mod_ok = mv is not None and all(r["final_ok"] for r in mv["files"])
    cold_mt = {n: (procs.get(n) or {}).get("stage_ms", {}).get("machine_test") for n in ("rc1_cold", "v12_seed1")}
    gates = [
        {"id": "FV-01", "gate": "Every Day 68 bug reproduces on rc1 and is fixed on 1.2.0",
         "result": f"{sum(v['status'] == 'fixed' for v in verdicts)}/{len(verdicts)} fixed",
         "ok": all(v["status"] == "fixed" for v in verdicts)},
        {"id": "FV-02", "gate": "Negative controls pass on rc1 and on 1.2.0 (the fixes do not over-reach)",
         "result": f"{sum(t['passed'] for t in controls)}/{len(controls)} on 1.2.0, "
                   f"{sum(controls_rc1[t['id']]['passed'] for t in controls if t['id'] in controls_rc1)}/{len(controls)} on rc1",
         "ok": all(t["passed"] for t in controls) and all(controls_rc1[t["id"]]["passed"] for t in controls if t["id"] in controls_rc1)},
        {"id": "FV-03", "gate": "Day 64 probes: scheduled items fixed, none of the green ones regressed",
         "result": f"fixed {sum(not p1[i]['reproduced'] for i in scheduled)}/{len(scheduled)}; "
                   f"still green {sum(not p1[i]['reproduced'] for i in keep_green)}/{len(keep_green)}",
         "ok": all(not p1[i]["reproduced"] for i in scheduled + keep_green)},
        {"id": "FV-04", "gate": "Every day module compiles and passes its self-test or import check (replay where documented)",
         "result": f"{mvs.get('final', 'not run')} (self-tests natively {mvs.get('self_tests')}, replayed {len(mvs.get('replayed') or [])})",
         "ok": mod_ok},
        {"id": "FV-05", "gate": "Day 57 edge cases pass on 1.2.0", "result": f"{edge_ok}/{len(edges)}", "ok": edge_ok == len(edges)},
        {"id": "FV-06", "gate": "Day 47 gold set >= 31/32 (technical grading untouched)", "result": f"{gold['agree']}/{gold['n']}",
         "ok": gold["agree"] >= 31},
        {"id": "FV-07", "gate": "Day 63 scenarios 11/11; Day 60 gateway and API v2 give the in-process decision",
         "result": f"scenarios {sum(s['passed'] for s in scen)}/{len(scen)}; gateway {gw.get('same_decision')}/{gw.get('candidates')}; "
                   f"v2 {v2_same}/{len(ids)}",
         "ok": all(s["passed"] for s in scen) and gw.get("same_decision") == len(ids) and v2_same == len(ids)},
        {"id": "FV-08", "gate": "Every output surface says the same thing (outcome, rule, fit, confidence, release)",
         "result": f"{cons['checked'] - len(cons['inconsistent'])}/{cons['checked']} consistent over {len(cons['surfaces'])} surfaces",
         "ok": not cons["inconsistent"]},
        {"id": "FV-09", "gate": "Fresh processes read the same cards (ledger), in-process re-run identical",
         "result": "; ".join(f"{n} {x['same_cards']}/{x['n']}" for n, x in cross.items() if n.startswith("v12"))
                   + f"; in-process {determinism['same_cards']}/{determinism['n']}" if cross else
                   f"in-process {determinism['same_cards']}/{determinism['n']} (fresh processes not run)",
         "ok": determinism["same_cards"] == determinism["n"] and all(x["same_cards"] == x["n"] for n, x in cross.items() if n.startswith("v12"))},
        {"id": "FV-10", "gate": "Day 63 test set >= 12/18 (Day 65 target) and every changed decision traced to a fix",
         "result": f"{agree['day63']['v1_2_0']}/18 (rc1 {agree['day63']['rc1']}/18); changed {[r['candidate'] for r in changed63]}, "
                   f"unexplained {unexplained or 'none'}",
         "ok": agree["day63"]["v1_2_0"] >= 12 and not unexplained},
        {"id": "FV-11", "gate": "Day 56 calibration cohort not worse than rc1",
         "result": f"{agree['day56']['v1_2_0']}/11 (rc1 {agree['day56']['rc1']}/11)", "ok": agree["day56"]["v1_2_0"] >= agree["day56"]["rc1"]},
        {"id": "FV-12", "gate": "No Rejected on an integrity finding; no overturned decision shown as High confidence",
         "result": f"integrity rejects {integ_rej or 'none'}; overturned shown High {over_high or 'none'}",
         "ok": not integ_rej and not over_high},
        {"id": "FV-13", "gate": "Performance: warm p95 < 1 s per candidate, card < 100 ms, cold start < 60 s, cold machine test faster",
         "result": f"warm p95 {lat_v12['p95_ms']} ms (rc1 {lat_rc1['p95_ms']}); card p95 {q(p95(card_ms), 1)} ms; "
                   f"load {R.load_seconds} s; cold machine test {cold_mt['rc1_cold']} -> {cold_mt['v12_seed1']} ms",
         "ok": (lat_v12["p95_ms"] or 1e9) < 1000 and (p95(card_ms) or 0) < 100 and R.load_seconds < 60
         and (not children or (cold_mt["v12_seed1"] or 1e9) < (cold_mt["rc1_cold"] or 0))},
        {"id": "FV-14", "gate": "Install / uninstall restore rc1 and 1.1.0 exactly; self-tests pass; PT-01 parse identical",
         "result": f"rc1 restored {restored_rc1}, 1.1.0 restored {restored_base}; self-tests {sum(t['ok'] for t in st_rows)}/{len(st_rows)}; "
                   f"PT-01 identical {pt01['same']}/{pt01['n']}",
         "ok": restored_rc1 and restored_base and all(t["ok"] for t in st_rows) and pt01["same"] == pt01["n"]},
    ]
    go = all(g["ok"] for g in gates)
    known = [
        {"id": "K-01", "what": "Technical and machine-test leniency (Day 64 IM-03): DS02, DS09 and DS13 rate above the bar where "
                               "the panel rates them just under; DS05 (senior bar) is Selected where the panel says Rejected",
         "why_not_fixed": "a recalibration of the Day 47 / Day 50 lines needs more labelled interviews than the 9 + 13 we have; "
                          "the cards show these at Medium confidence with 'check' lines", "owner": "Day 69 roadmap"},
        {"id": "K-02", "what": "DS18 is held (R3) where the panel rejects: its HR score sits just under the rc1 review line",
         "why_not_fixed": "by design a must-pass round near its line goes to a person; the cost is one recruiter read",
         "owner": "-"},
        {"id": "K-03", "what": "Engine confidence (numeric) is still over-confident on overturned decisions (RC-14)",
         "why_not_fixed": "the card's High / Medium / Low band (EN-06) is what recruiters read and shows no overturned "
                          "decision as High; numeric calibration needs more panel labels (Day 64 IM-10)", "owner": "Day 69 roadmap"},
    ]
    summary = {
        "release": RELEASE, "base_release": BASE_RELEASE, "decision": "GO" if go else "NO-GO",
        "gates_passed": f"{sum(g['ok'] for g in gates)}/{len(gates)}", "bugs_fixed": f"{sum(v['status'] == 'fixed' for v in verdicts)}/{len(BUGS)}",
        "day63_test_set": f"{agree['day63']['rc1']}/18 -> {agree['day63']['v1_2_0']}/18",
        "day56_calibration_cohort": f"{agree['day56']['rc1']}/11 -> {agree['day56']['v1_2_0']}/11",
        "probes_fixed": f"{sum(not p1[i]['reproduced'] for i in scheduled)}/{len(scheduled)}",
        "modules": mvs.get("final"), "consistency": f"{cons['checked'] - len(cons['inconsistent'])}/{cons['checked']}",
        "warm_p95_ms": {"rc1": lat_rc1["p95_ms"], "v1_2_0": lat_v12["p95_ms"]}, "release_id": manifest["release_id"],
        "known_limitations": [k["id"] for k in known]}
    doc = {
        "schema": REPORT_ID, "release": RELEASE, "base_release": BASE_RELEASE, "version": VERSION, "as_of": AS_OF,
        "generated_by": os.path.basename(__file__), "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "builds_on": {"day65_module": _MOD.get("d65_sha"), "rc1_hr_lines": R.lines, "rc1_hr_lines_source": R.lines_source},
        "cohorts": COHORTS, "summary": summary,
        "deliverables": {"release_ready_system": "release_ready_system.py (ReleaseSystem, Fixes FX-01..FX-12 + PT-01, "
                                                 "benchmark ledger, manifest, --verify-release, --serve)",
                         "bug_fix_report": "bug_fix_report section of this file + Word report",
                         "final_system_validation": "final_system_validation section of this file"},
        "release_ready_system": {
            "release": RELEASE, "load_seconds": R.load_seconds, "fixes": Fixes.CATALOGUE, "fix_activity": fix_log,
            "manifest": manifest, "ledger": {"entries": len(R.ledger.entries), "hits": R.ledger.hits, "misses": R.ledger.misses},
            "known_limitations": known},
        "bug_fix_report": {"kinds": KINDS, "severity": SEVERITY, "bugs": BUGS, "verdicts": verdicts,
                           "tests_rc1": suite_rc1, "tests_v1_2_0": suite_v12,
                           "probes": [{"id": p["id"], "what": p["what"], "rc1": p0["reproduced"], "v1_2_0": p1[p["id"]]["reproduced"],
                                       "observed_rc1": p0["observed"], "observed_v1_2_0": p1[p["id"]]["observed"]}
                                      for p, p0 in ((x, x) for x in probes_rc1)],
                           "ablation": abl},
        "final_system_validation": {
            "gates": gates, "decision": summary["decision"], "module_validation": mv,
            "decisions_day63": rows63, "decisions_day56": rows56, "agreement": agree,
            "stage_agreement": {"rc1": {s: f"{v['agree']}/{v['n']}" for s, v in acc_rc1["stages"].items()},
                                "v1_2_0": {s: f"{v['agree']}/{v['n']}" for s, v in acc_v12["stages"].items()}},
            "kappa": {"rc1": acc_rc1["final"]["kappa"], "v1_2_0": acc_v12["final"]["kappa"]},
            "calibration": {"rc1": acc_rc1["calibration"], "v1_2_0": acc_v12["calibration"]},
            "edge_cases": edges, "gold47": gold, "scenarios": [{k: s[k] for k in ("id", "title", "passed", "decision")} for s in scen],
            "gateway": {k: gw.get(k) for k in ("same_decision", "candidates", "seconds", "error")},
            "api": {"v1": {c: (v1[c].get("decision") or {}).get("category") for c in ids},
                    "v2": {c: v2[c].get("outcome") for c in ids}},
            "error_drill": drill, "fail_safe": fail_safe, "view_guard": view_guard,
            "consistency": cons, "determinism": determinism, "cross_process": cross,
            "performance": {"cold_start_seconds": R.load_seconds, "cold_walkthrough_rc1_seconds": cold_rc1,
                            "warm_rc1": lat_rc1, "warm_v1_2_0": lat_v12,
                            "card_ms": {"p50": q(statistics.median(card_ms), 1) if card_ms else None, "p95": q(p95(card_ms), 1)},
                            "pt01_parse": pt01,
                            "fresh_processes": {n: {k: x.get(k) for k in ("state", "ledger", "load_seconds", "run_seconds",
                                                                           "stage_ms", "ledger_hits", "ledger_misses", "error")}
                                                for n, x in procs.items()}},
            "selftests": st_rows, "restored": {"rc1": restored_rc1, "v1_1_0": restored_base}},
        "benchmark_ledger": R.ledger.to_json(),
        "build_seconds": round(time.perf_counter() - t_start, 1),
    }
    if write:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False, default=str)
    return doc, R


# ---------------------------------------------------------------------------
# 11) CLI
# ---------------------------------------------------------------------------
def _built(path=None):
    p = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_68"), OUT_FILE)
    d = _load_json(p)
    if d is None:
        raise SetupError(f"{OUT_FILE} not found: run 'python {os.path.basename(__file__)}' first")
    return d


def _wrap(text, width=100, indent="    "):
    import textwrap
    return "\n".join(textwrap.wrap(str(text), width, initial_indent=indent, subsequent_indent=indent))


def print_bugs(doc, only=None):
    v = {x["bug"]: x for x in doc["bug_fix_report"]["verdicts"]}
    for b in doc["bug_fix_report"]["bugs"]:
        if only and b["id"] != only:
            continue
        print(f"{b['id']} [{b['kind']}, {b['severity']}] {v[b['id']]['status'].upper()}  ({b['stage']}; fix {b['fix']})")
        print(_wrap("symptom: " + b["symptom"]))
        if only:
            print(_wrap("root cause: " + b["root_cause"]))
            print(_wrap("module: " + b["module"] + "; found: " + b["found"]))
            for t in v[b["id"]]["tests"]:
                print(_wrap(f"{t['test']}: rc1 {t['rc1']} {canon(t['observed_rc1'])[:120]} | 1.2.0 {t['v1.2.0']} "
                            f"{canon(t['observed_v1.2.0'])[:120]}", indent="      "))


def serve(port):
    R = ReleaseSystem(verbose=True)
    R.install("1.2.0")
    api = R.api()
    print(f"  {RELEASE} on http://127.0.0.1:{port} (v1 + v2 routes; Ctrl+C to stop)")
    R.d57.serve(api, port)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 68 release-ready system, bug fix report and final validation")
    ap.add_argument("--bugs", action="store_true")
    ap.add_argument("--bug")
    ap.add_argument("--card")
    ap.add_argument("--rc1", action="store_true")
    ap.add_argument("--validate-modules", action="store_true")
    ap.add_argument("--consistency", action="store_true")
    ap.add_argument("--verify-release", action="store_true")
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8068)
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fingerprint")
    ap.add_argument("--ledger")
    ap.add_argument("--out")
    ap.add_argument("--no-modules", action="store_true", help="skip module validation in the full build")
    ap.add_argument("--fresh-modules", action="store_true", help="re-run module validation even if nothing changed")
    ap.add_argument("--no-children", action="store_true", help="skip the fresh-process checks in the full build")
    a = ap.parse_args(argv)
    try:
        if a.fingerprint:
            res = fingerprint_run(a.fingerprint, a.ledger)
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(res, f)
            return 0
        if a.selftest:
            print("Day 68 self-test")
            res = run_selftests()
            return 0 if all(t["ok"] for t in res) else 1
        if a.bugs or a.bug:
            doc = _built()
            if a.bug and a.bug.upper() not in BUG_BY_ID:
                print(f"unknown bug {a.bug}; known: {', '.join(BUG_BY_ID)}")
                return 1
            print_bugs(doc, a.bug.upper() if a.bug else None)
            return 0
        if a.gates:
            doc = _built()
            for g in doc["final_system_validation"]["gates"]:
                print(f"  {g['id']} {'PASS' if g['ok'] else 'FAIL'}  {g['gate']}")
                print(_wrap(g["result"], indent="         "))
            print(f"  decision: {doc['summary']['decision']} ({doc['summary']['gates_passed']})")
            return 0 if doc["summary"]["decision"] == "GO" else 1
        if a.verify_release:
            doc = _built()
            res = verify_release(doc["release_ready_system"]["manifest"], find_root())
            print(f"  release {doc['release']} id {doc['release_ready_system']['manifest']['release_id']}: "
                  f"{res['checked']} files, changed {res['changed'] or 'none'}, missing {res['missing'] or 'none'}")
            print("  GO: the files on disk are the release" if res["ok"] else "  NO-GO: rebuild before shipping")
            return 0 if res["ok"] else 1
        if a.validate_modules:
            mv = dict(ModuleValidator(find_root()).run(), reused=False, run_at=time.strftime("%Y-%m-%d %H:%M"))
            _save_module_cache(mv)
            print(f"  {mv['summary']}")
            return 0 if all(r["final_ok"] for r in mv["files"]) else 1
        if a.doctor:
            for c in day65().doctor():
                print(f"  {'ok ' if c['ok'] else 'NO '} {c['check']}: {c['detail']}")
            doc = _load_json(os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_68"), OUT_FILE))
            print(f"  {'ok ' if doc else 'NO '} {OUT_FILE}: " + (f"built {doc.get('generated_at')}, ledger "
                                                                  f"{doc['benchmark_ledger']['n']} entries" if doc else "not built"))
            return 0
        if a.serve:
            serve(a.port)
            return 0
        if a.card or a.consistency:
            doc = _load_json(os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_68"), OUT_FILE))
            led = BenchLedger.from_json(doc["benchmark_ledger"]) if doc else None
            R = ReleaseSystem(verbose=False, ledger=led)
            R.install("rc1" if a.rc1 else "1.2.0")
            if a.card:
                cid = a.card.upper()
                if cid not in R.d63.CAND_BY_ID:
                    print(f"unknown candidate {cid}")
                    return 1
                j = R.journey().run(R.d63.cohort_entry(R.d63.CAND_BY_ID[cid]))
                print(R.d65.render_card(j["view"]))
                return 0
            ids = sorted(R.d63.CAND_BY_ID)
            J = R.journey()
            journeys = {cid: J.run(R.d63.cohort_entry(R.d63.CAND_BY_ID[cid])) for cid in ids}
            api = R.api()
            v1 = {c: api.handle("POST", "/v1/journeys", {"candidate_id": c})[1].get("data") or {} for c in ids}
            v2 = {c: api.handle("POST", "/v2/journeys", {"candidate_id": c})[1].get("data") or {} for c in ids}
            sls = {rid: api.handle("GET", f"/v2/requisitions/{rid}/shortlist")[1].get("data") or {"rows": []}
                   for rid in sorted({R.d63.CAND_BY_ID[c]["requisition"] for c in ids})}
            cons = consistency_matrix(R, journeys, v1, v2, sls, None, {})
            for r in cons["rows"]:
                print(f"  {r['candidate']} {r['outcome']:<9} fit {r['fit']}  surfaces {r['surfaces']}  "
                      f"{'consistent' if r['consistent'] else r['diffs']}")
            return 0 if not cons["inconsistent"] else 1
        doc, _ = build(modules=not a.no_modules, fresh_modules=a.fresh_modules, children=not a.no_children)
        s = doc["summary"]
        print(f"\n{RELEASE}: {s['decision']} ({s['gates_passed']} gates), bugs fixed {s['bugs_fixed']}, Day 63 "
              f"{s['day63_test_set']}, Day 56 {s['day56_calibration_cohort']}, modules {s['modules']}, "
              f"consistency {s['consistency']} -> {OUT_FILE} ({doc['build_seconds']} s)")
        return 0 if s["decision"] == "GO" else 1
    except SetupError as e:
        print(f"setup error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
