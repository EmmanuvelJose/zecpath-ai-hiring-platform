"""
Day 69 - Final Documentation Submission
=======================================
Zecpath AI Recruitment Platform. Days 1-68 left a working release (zecpath-ai 1.2.0, Day 68: GO on 14/14 gates)
spread over four block folders: Python modules, JSON artefacts, task briefs, Word / PDF reports and two decks.
Day 69 compiles that work into one structured, professional submission: an internship portfolio, a code and
documentation package with a README and setup instructions, and an AI roadmap document.

Nothing upstream is edited. The Day 62 handbook scanner is loaded by path for the module catalogue and the
load-by-path dependency graph (it reads code with ast and artefacts with json, it never imports them). Reports and
decks are read as zip / XML (page counts, words, figures, titles), never opened in Word. Upstream code only runs in
the package smoke test, which copies the code and data into a temporary folder and runs a set of day self-tests
there in subprocesses, so the package is shown to work on its own, away from the original folder.

One file covers the three Day 69 deliverables:

  1) Complete AI internship portfolio -> Portfolio: 70-day timeline (title, report pages / words / figures, code,
       artefacts per day), 9 phases, competency evidence matrix measured on the code, results ledger (every
       headline number read from its artefact with a JSON path and sha), release lineage, engineering-practice
       metrics, growth curve, profile and period
  2) Code + documentation package     -> Inventory + Packager: classifies every file in the project (included /
       excluded with a reason: personal documents, environments, caches, lock files, flat copies, scratch output),
       finds stale root files (README, requirements), measures the real third-party imports, generates README.md
       (setup, quick start, rebuild order, layout), PORTFOLIO.md, ROADMAP.md, CHANGELOG.md, docs/DAY_INDEX.md,
       requirements.txt and MANIFEST.json (sha256 of every file); --package writes it, --verify-package checks it
  3) AI roadmap document              -> Roadmap: current state from the Day 68 release, 20 items R-01..R-20 in
       three horizons, every item traced to its source (Day 68 K-xx, Day 64 IM-xx, Day 58 M-xx, Day 67 DR-xx),
       dependency- and team-capacity-aware schedule with critical path, KPI targets from measured baselines,
       model evolution per stage (rules -> learned -> LLM-assisted, with guardrails), risk register, compliance gates

Usage
-----
  python final_submission_package.py                      # full build -> ai_internship_portfolio.json (~40 s)
  python final_submission_package.py --no-smoke           # same without the packaged-copy smoke test (~10 s)
  python final_submission_package.py --portfolio          # phases, results ledger, competencies (built JSON)
  python final_submission_package.py --day 51             # one day's portfolio page (built JSON)
  python final_submission_package.py --inventory          # file classes and every exclusion with its reason
  python final_submission_package.py --package DIR        # write the submission package to DIR (add --zip)
  python final_submission_package.py --package DIR --code-only   # code, data and docs only (no reports / PDFs)
  python final_submission_package.py --verify-package DIR # files in DIR vs its MANIFEST.json
  python final_submission_package.py --readme             # print the generated README.md
  python final_submission_package.py --roadmap            # schedule, critical path, KPIs (built JSON)
  python final_submission_package.py --doctor             # environment and layout checks
  python final_submission_package.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error. Pure standard library.
"""
import argparse
import ast
import collections
import concurrent.futures as cf
import datetime as dt
import hashlib
import html
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

VERSION = "1.0.0"
SPEC_ID = "zecpath/internship-portfolio/1.0"
MANIFEST_ID = "zecpath/submission-manifest/1.0"
OUT_FILE = "ai_internship_portfolio.json"
AS_OF = "2026-11-02"
RELEASE = "zecpath-ai 1.2.0"
LAST_BUILT_DAY = 68                  # the portfolio covers Days 1-68 as built; 69 is this file, 70 is planned
TOTAL_DAYS = 70
BLOCKS = ("1 to 20 Days", "21 to 40 Days", "41 to 60 Days", "61 to 70 Days")     # where the days were delivered
PACKAGES = ("parsers", "ats_engine", "screening_ai", "interview_ai", "scoring", "ai_platform", "utils")
DAY_DIR = re.compile(r"^(?:Day ?)?(\d{1,2})$")
DAY62 = ("ai_platform", "zecpath_handbook_builder.py")
DAY68_JSON = ("data", "ai_platform_data", "day_68", "bug_fix_validation_report.json")
PROFILE = {"name": "Emmanuvel Jose", "role": "Data Science Engineer (Intern)", "org": "Zecser Business LLP",
           "product": "ZecPath AI - AI Hiring Platform"}
PLANNED_TITLES = {69: "Final Documentation Submission", 70: "Final Demo & Handover"}
PACKAGE_NAME = "zecpath-ai-internship-submission"
SMOKE_MAX_S = 4.0                    # self-tests that took <= 4 s in the Day 68 module sweep run in the smoke test
SMOKE_TIMEOUT_S = 180
SMOKE_WORKERS = 4
ROADMAP_START = dt.date(2026, 11, 16)    # first Monday after the Day 70 handover


class SetupError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# 0) Paths, hashing, loading by path
# ---------------------------------------------------------------------------------------------------------------------
def find_root(start=None):
    here = os.path.dirname(os.path.abspath(__file__))
    for c in ([start] if start else []) + [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)),
                                           os.getcwd()]:
        if c and os.path.isfile(os.path.join(c, "utils", "layout.py")) and os.path.isdir(os.path.join(c, "data")):
            return os.path.abspath(c)
    raise SetupError("project root not found: expected utils/layout.py and data/ (the zecpath-ai-hiring-platform folder)")

_LAYOUT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils", "layout.py")


def _layout():
    """utils/layout.py of this repository: the day of every file and the path it had in the day folders."""
    if "zecpath_layout" not in sys.modules:
        spec = importlib.util.spec_from_file_location("zecpath_layout", _LAYOUT_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["zecpath_layout"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["zecpath_layout"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha16_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def rel(root, path):
    return os.path.relpath(path, root).replace(os.sep, "/")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_MOD = {}


def load_by_path(key, parts, root=None):
    if key not in _MOD:
        path = os.path.join(root or find_root(), *parts)
        if not os.path.isfile(path):
            raise SetupError(f"{'/'.join(parts)} not found")
        spec = importlib.util.spec_from_file_location(f"zecpath69_{key}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod            # dataclasses need the module registered before exec_module
        spec.loader.exec_module(mod)
        _MOD[key] = mod
    return _MOD[key]


def scan_repo(root):
    """A fresh Day 62 scan of Days 1-68 (Day 62 normally skips its own file and stops at Day 61)."""
    d62 = load_by_path("day62", DAY62, root)
    orig_folders, orig_file = d62.day_folders, d62.__file__
    d62.day_folders = lambda r: [f for f in orig_folders(r) if f[2] <= LAST_BUILT_DAY]
    d62.__file__ = os.path.join(root, "__day69_scan__.py")     # nothing is 'own' file: Day 62 itself is counted
    try:
        return d62, d62.Repo(root)
    finally:
        d62.day_folders, d62.__file__ = orig_folders, orig_file


# ---------------------------------------------------------------------------------------------------------------------
# 1) Inventory: every file in the project, classified, included or excluded with a reason
# ---------------------------------------------------------------------------------------------------------------------
TOP_LEVEL = {   # name (or prefix*) -> (class, reason, walk the folder to count files?)
    "Documents": ("personal", "personal HR documents (ID, offer letter, NDA, resume): never packaged", True),
    "venv": ("environment", "local virtual environment: recreated from requirements.txt", False),
    ".venv": ("environment", "local virtual environment", False),
    ".git": ("vcs", "git metadata of the working folder", False),
    ".idea": ("environment", "IDE settings", False),
    ".claude": ("environment", "assistant settings", False),
    "tmp": ("scratch", "scratch output of earlier runs (generated benchmark resumes)", True),
    "Product Requirement Document": ("reference", "company PRD: referenced in the README, not redistributed", True),
    "zepath-ai-recruitment-system": ("external_repo", "separate git repository (Day 3 modular project, own history)",
                                     True),
    "ZecPath Ai Code*": ("flat_copy", "flat copy of day modules (Python src / JSON src): cross-day loaders cannot run "
                                      "from it", True),
}
NO_WALK = {"venv", ".venv", ".git", "node_modules"}
CACHE_DIRS = {"__pycache__", ".idea", ".venv", "venv", ".pytest_cache", ".ipynb_checkpoints"}
CLASS_OF_EXT = {".py": "code", ".json": "data", ".csv": "data", ".sql": "data", ".pptx": "deck", ".png": "figure",
                ".jpg": "figure", ".md": "document", ".txt": "document", ".html": "document", ".zip": "archive"}
CODE_DATA = {"code", "data", "schema", "document"}       # what the code-only package and the smoke copy carry
TASK_BRIEF = re.compile(r"^Day ?\d{1,2}\.pdf$", re.I)
REPORT = re.compile(r"^Emmanuvel(?:\s+Jose)?\s*Day\s*(\d{1,2})(.*)\.(docx|pdf)$", re.I)   # 'Emmanuvel Day2.docx' too
DELIVERABLE_SUB = re.compile(r"^File \d+$")              # Day 20 keeps its two deliverable sets in 'File 1' / 'File 2'


def day_folders(root):
    """(block, folder, day) for the 70 day folders the work was delivered in ('Day N' up to 60, 'N' from 61)."""
    return [(BLOCKS[min((d - 1) // 20, 3)], str(d) if d >= 61 else f"Day {d}", d) for d in range(1, 71)]


def is_json_file(path):
    try:
        with open(path, encoding="utf-8") as f:
            json.load(f)
        return True
    except (OSError, ValueError, UnicodeDecodeError):
        return False


def classify_block_file(path, name, sub_parts):
    """(class, include, reason) for a file inside a day folder; sub_parts = folders between the day folder and it."""
    ext = os.path.splitext(name)[1].lower()
    if name.startswith("~$"):
        return "lock", False, "Office lock file of an open document"
    if any(p in CACHE_DIRS for p in sub_parts):
        return "cache", False, "interpreter / IDE cache"
    if ext == ".docx" or ext == ".pdf":
        if TASK_BRIEF.match(name):
            return "task_brief", True, ""
        if REPORT.match(name):
            return ("report" if ext == ".docx" else "report_pdf"), True, ""
        return "document", True, ""
    if ext == ".json":
        return ("schema" if "schema" in name.lower() else "data"), True, ""
    if ext == "" and is_json_file(path):
        return ("schema" if "schema" in name.lower() else "data"), True, ""
    return CLASS_OF_EXT.get(ext, "other"), True, ""


def top_rule(name):
    if name in TOP_LEVEL:
        return TOP_LEVEL[name]
    for k, v in TOP_LEVEL.items():
        if k.endswith("*") and name.startswith(k[:-1]):
            return v
    return None


def day_files(root):
    """Every file of every day folder, in the order os.walk listed the day folders: dicts with block, day, the path
    inside the day folder (key, sub_parts, name), the file to read (src) and its path in this repository / a package
    (path). Code and data come from this repository (utils/layout.py); the reports, task briefs, decks and figures
    from the original day folders when they are available (layout.workspace_root()), placed under docs/day_NN/.
    Copies of code or data inside the day folders are left out: this repository keeps each file once."""
    layout = _layout()
    ws = layout.workspace_root()
    rows = []
    for b, folder, day in day_folders(root):
        base, here = f"{b}/{folder}/", {}
        for _, legacy, path in layout.files(day):
            p = os.path.join(root, *path.split("/"))
            if not os.path.isfile(p):               # e.g. figures left out of a code-only package
                continue
            if legacy and legacy.startswith(base):
                here[legacy[len(base):]] = (p, path)
            elif legacy is None:                    # added in this repository (e.g. a demo input file)
                here.setdefault(path.rsplit("/", 1)[1], (p, path))
        docs = f"docs/day_{day:02d}"                # a written package carries the documents itself
        for src_dir in (os.path.join(root, *docs.split("/")), os.path.join(ws, b, folder) if ws else None):
            if not src_dir or not os.path.isdir(src_dir):
                continue
            for cur, dirs, files in os.walk(src_dir):
                dirs[:] = sorted(d for d in dirs if d not in CACHE_DIRS)
                sub = os.path.relpath(cur, src_dir).replace(os.sep, "/")
                for f in sorted(files):
                    key = f if sub == "." else f"{sub}/{f}"
                    p = os.path.join(cur, f)
                    if key in here or classify_block_file(p, f, key.split("/")[:-1])[0] in ("code", "data", "schema",
                                                                                            "lock", "cache"):
                        continue
                    here[key] = (p, f"{docs}/{key}")
        order = sorted(here, key=lambda k: tuple((1, x) for x in k.split("/")[:-1]) + ((0, k.split("/")[-1]),))
        for key in order:
            parts = key.split("/")
            rows.append({"block": b, "folder": folder, "day": day, "key": key, "sub_parts": parts[:-1],
                         "name": parts[-1], "src": here[key][0], "path": here[key][1]})
    return rows


def repo_files(root):
    """Files of this repository that belong to no day (README, requirements, utils/layout.py, tests ...): package
    path and source, skipping runtime output, caches and environments."""
    days = {p for _, _, p in _layout().files()}
    skip = CACHE_DIRS | NO_WALK | {"logs", ".git"}
    out = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in skip and not (cur == root and d == "docs"))   # docs: day_files
        for f in sorted(files):
            p = os.path.join(cur, f)
            r = rel(root, p)
            if r not in days and not f.endswith((".pyc", ".log")) and not f.startswith("~$"):
                out.append((r, p))
    return out


def walk_files(path, skip=CACHE_DIRS | NO_WALK):
    for cur, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        for f in sorted(files):
            yield os.path.join(cur, f)


class Inventory:
    """Every file under the project root with its package class; hashes for everything that is packaged."""

    def __init__(self, root, own_out=None):
        self.root = root
        self.files, self.excluded_dirs, self.findings = [], [], {}
        own_out = os.path.abspath(own_out) if own_out else None
        self.days = collections.defaultdict(list)
        for row in day_files(root):
            p, f, sub_parts, day, b = row["src"], row["name"], row["sub_parts"], row["day"], row["block"]
            cls, inc, reason = classify_block_file(p, f, sub_parts)
            deliverable = not sub_parts or (len(sub_parts) == 1 and DELIVERABLE_SUB.match(sub_parts[0]))
            rec = {"path": row["path"], "day": day, "block": b, "class": cls, "include": inc,
                   "reason": reason, "bytes": os.path.getsize(p), "deliverable": bool(deliverable),
                   "mtime": dt.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d"), "src": p,
                   "day_folder": f"{b}/{row['folder']}"}
            if own_out and os.path.abspath(p) == own_out:
                rec.update(sha256=None, this_build=True)        # the build output cannot hash itself
            elif inc:
                rec["sha256"] = sha256_file(p)
            self.files.append(rec)
            self.days[day].append(rec)
        for r, p in repo_files(root):           # README, requirements, utils/layout.py, tests: no day of their own
            root_doc = r in ("README.md", "requirements.txt")
            cls = "root_file" if root_doc else classify_block_file(p, os.path.basename(p), r.split("/")[:-1])[0]
            rec = {"path": r, "day": None, "block": None if root_doc else "repository", "class": cls,
                   "include": not root_doc, "reason": "replaced by the generated file of the same name" if root_doc
                   else "", "bytes": os.path.getsize(p), "deliverable": False, "src": p}
            if not root_doc:
                rec["sha256"] = sha256_file(p)
            self.files.append(rec)
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name)
            if name in PACKAGES or name in ("data", "tests") or not os.path.isdir(p) or \
                    any(f["path"].startswith(name + "/") for f in self.files):
                continue
            rule = top_rule(name) or ({"logs": ("scratch", "runtime logs of this machine (logs/*.log)", True)}.get(name)) \
                or (("cache", "interpreter / test cache", False) if name in CACHE_DIRS else None)
            if os.path.isfile(p):
                self.files.append({"path": name, "day": None, "block": None, "class": "root_file", "include": False,
                                   "reason": "replaced by the generated file of the same name" if name in
                                   ("README.md", "requirements.txt") else "root file outside the day blocks",
                                   "bytes": os.path.getsize(p), "deliverable": False})
                continue
            cls, reason, walk = rule or ("other_dir", "folder outside the day blocks", True)
            n = size = 0
            if walk and name not in NO_WALK:
                for fp in walk_files(p):
                    n += 1
                    size += os.path.getsize(fp)
            self.excluded_dirs.append({"path": name, "class": cls, "reason": reason, "files": n if walk else None,
                                       "bytes": size if walk else None})
        self.by_path = {f["path"]: f for f in self.files}
        self._findings()

    # -- findings about the repository's organisation -----------------------------------------------------------------
    def _findings(self):
        packaged = [f for f in self.files if f["include"] and f.get("sha256")]
        by_sha = collections.defaultdict(list)
        for f in packaged:
            if f["bytes"]:                      # empty __init__.py / .gitkeep files are not duplicates worth naming
                by_sha[f["sha256"]].append(f["path"])
        dups = [sorted(v) for v in by_sha.values() if len(v) > 1]
        self.findings["duplicates_inside_blocks"] = {
            "groups": len(dups), "files": sum(len(g) for g in dups),
            "bytes": sum(self.by_path[g[0]]["bytes"] * (len(g) - 1) for g in dups),
            "examples": dups[:6], "kept": "yes: modules load each other by path, so no packaged file is moved"}
        names = collections.defaultdict(list)
        for f in packaged:
            names[os.path.basename(f["path"])].append(f["path"])
        flat = {"folders": [], "duplicate": 0, "diverged": [], "only_here": []}
        for d in self.excluded_dirs:
            if d["class"] != "flat_copy":
                continue
            flat["folders"].append(d["path"])
            for fp in walk_files(os.path.join(self.root, d["path"])):
                if not fp.endswith((".py", ".json", ".csv")):
                    continue
                s = sha256_file(fp)
                r = rel(self.root, fp)
                if s in by_sha:
                    flat["duplicate"] += 1
                elif os.path.basename(fp) in names:
                    flat["diverged"].append({"copy": r, "block_file": names[os.path.basename(fp)][0]})
                else:
                    flat["only_here"].append(r)
        self.findings["flat_copies"] = flat
        ext = next((d for d in self.excluded_dirs if d["class"] == "external_repo"), None)
        if ext:
            same = total = 0
            for fp in walk_files(os.path.join(self.root, ext["path"])):
                if fp.endswith(".py"):
                    total += 1
                    same += sha256_file(fp) in by_sha
            self.findings["external_repo"] = {"path": ext["path"], "python_files": total,
                                              "identical_to_day3_copy": same}
        readme = os.path.join(self.root, "README.md")
        if os.path.isfile(readme):
            text = open(readme, encoding="utf-8", errors="replace").read()
            refs = sorted(set(re.findall(r"`((?:Day \d+|[\w .-]+)/[^`\n]*\.(?:py|pdf|docx|md|txt))`", text)))
            missing = [r for r in refs if not os.path.exists(os.path.join(self.root, r))]
            self.findings["root_readme"] = {
                "first_line": text.strip().splitlines()[0][:80] if text.strip() else "",
                "paths_referenced": len(refs), "paths_missing": len(missing), "examples_missing": missing[:5],
                "mentions_day_blocks": sum(b in text for b in BLOCKS),
                "stale": bool(missing) or sum(b in text for b in BLOCKS) == 0}

    def included(self, code_only=False):
        out = [f for f in self.files if f["include"] and f["block"]]
        return [f for f in out if f["class"] in CODE_DATA] if code_only else out

    def summary(self):
        cls = collections.defaultdict(lambda: {"files": 0, "bytes": 0})
        for f in self.files:
            if f["block"]:
                key = f["class"] if f["include"] else f"excluded:{f['class']}"
                cls[key]["files"] += 1
                cls[key]["bytes"] += f["bytes"]
        inc = self.included()
        return {"files_in_blocks": sum(1 for f in self.files if f["block"]), "included": len(inc),
                "included_mb": round(sum(f["bytes"] for f in inc) / 1e6, 1),
                "code_only_files": len(self.included(True)),
                "code_only_mb": round(sum(f["bytes"] for f in self.included(True)) / 1e6, 1),
                "excluded_in_blocks": sum(1 for f in self.files if f["block"] and not f["include"]),
                "excluded_dirs": len(self.excluded_dirs), "by_class": dict(sorted(cls.items()))}


# ---------------------------------------------------------------------------------------------------------------------
# 2) Portfolio: what each day produced, read from the files themselves
# ---------------------------------------------------------------------------------------------------------------------
def docx_facts(path, day=None):
    """Pages / words as saved by Word (docProps/app.xml), figures, tables and the title from document.xml."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        app = z.read("docProps/app.xml").decode("utf-8", "replace") if "docProps/app.xml" in names else ""
        doc = z.read("word/document.xml").decode("utf-8", "replace")
    num = lambda tag: int(m.group(1)) if (m := re.search(rf"<{tag}>(\d+)</{tag}>", app)) else None
    paras = []
    for pm in re.finditer(r"<w:p[ >].*?</w:p>", doc, re.S):
        t = html.unescape("".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", pm.group(0)))).strip()
        if t:
            paras.append(t)
        if len(paras) >= 14:
            break
    return {"pages": num("Pages"), "words": num("Words"), "figures": len(re.findall(r"<w:drawing[ />]", doc)),
            "tables": len(re.findall(r"<w:tbl[ >]", doc)), "title": title_from(paras, day)}


def title_from(paras, day):
    for i, p in enumerate(paras):
        m = re.match(r"^\s*day\s*-?\s*(\d{1,2})\b(.*)$", p, re.I)
        if not m or (day is not None and int(m.group(1)) != day):
            continue
        rest = re.split(r"\s{3,}", m.group(2).strip(" \t-–—|:"))[0].strip()
        nxt = paras[i + 1] if i + 1 < len(paras) else ""
        if not rest:
            rest = re.split(r"\s{3,}", nxt)[0].strip()
        elif re.fullmatch(r"[A-Z][a-z]{2,15}", nxt):        # 'Zecpath Product and AI' + 'Overview'
            rest = f"{rest} {nxt}"
        return re.sub(r"\s+", " ", rest)[:90]
    return ""


def pptx_slides(path):
    with zipfile.ZipFile(path) as z:
        return sum(1 for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n))


def code_facts(path):
    src = open(path, encoding="utf-8", errors="replace").read()
    lines = src.splitlines()
    out = {"lines": len(lines), "code_lines": sum(1 for x in lines if x.strip() and not x.strip().startswith("#")),
           "classes": 0, "functions": 0, "selftest": "--selftest" in src, "docstring": False, "text": src}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        out["syntax_error"] = True
        return out
    out["docstring"] = bool(ast.get_docstring(tree))
    for n in ast.walk(tree):
        out["classes"] += isinstance(n, ast.ClassDef)
        out["functions"] += isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    return out


PHASES = [
    {"id": "P1", "name": "Foundations & data design", "days": (1, 7),
     "built": "product study, AI architecture, repository, data schemas, text extraction, JD parser, pipeline design"},
    {"id": "P2", "name": "Resume intelligence", "days": (8, 12),
     "built": "section segmentation, skill / experience / education extraction, semantic matching"},
    {"id": "P3", "name": "ATS scoring & production", "days": (13, 20),
     "built": "ATS formula, ranking, fairness normalisation, API, testing, tuning, documentation, production ATS"},
    {"id": "P4", "name": "AI voice screening", "days": (21, 32),
     "built": "eligibility rules, question sets, transcripts, STT cleaning, intent, screening score, reports, flow"},
    {"id": "P5", "name": "HR interview AI", "days": (33, 45),
     "built": "interview engine, follow-ups, communication / confidence, HR score, aptitude, summaries, HR release"},
    {"id": "P6", "name": "Technical assessment", "days": (46, 50),
     "built": "technical interview, answer scoring, behaviour (context only), integrity detection, machine test"},
    {"id": "P7", "name": "Decision intelligence & governance", "days": (51, 55),
     "built": "cross-round aggregation, final recommendation, hiring reports, threshold optimisation, governance"},
    {"id": "P8", "name": "System integration & platform", "days": (56, 61),
     "built": "end-to-end simulation, stabilisation, feature proposal, API gateway, performance, observability"},
    {"id": "P9", "name": "Documentation, demo & release", "days": (62, 70),
     "built": "handbook, demo dataset, internal review, enhancements, deck, mock demo, release 1.2.0, submission"},
]


def phase_of(day):
    return next(p["id"] for p in PHASES if p["days"][0] <= day <= p["days"][1])


COMPETENCIES = [   # keyword signals searched in each day's delivered code (a measured index, not a self-rating)
    {"id": "C01", "name": "NLP & information extraction",
     "signals": [r"re\.compile", r"tokeni[sz]", r"stop ?words?", r"lemma", r"spell", r"n-?gram", r"segment",
                 r"extract"]},
    {"id": "C02", "name": "Semantic matching & retrieval",
     "signals": [r"tf-?idf", r"cosine", r"embedding", r"similarity", r"synonym", r"jaccard", r"difflib",
                 r"fuzzy"]},
    {"id": "C03", "name": "Scoring models & calibration",
     "signals": [r"weight", r"calibrat", r"normali[sz]", r"z-?score", r"percentile", r"posterior", r"threshold",
                 r"logistic"]},
    {"id": "C04", "name": "Statistics & evaluation",
     "signals": [r"precision", r"recall", r"\bf1\b", r"kappa", r"\broc\b|\bauc\b", r"confusion", r"spearman|pearson",
                 r"wilson|bootstrap|confidence interval"]},
    {"id": "C05", "name": "Fairness & responsible AI",
     "signals": [r"fairness", r"\bbias", r"adverse impact|four-fifths|4/5", r"protected", r"counterfactual",
                 r"explainab|explanation", r"human review|human-in"]},
    {"id": "C06", "name": "Speech & conversational AI",
     "signals": [r"transcript", r"\bwer\b", r"speech", r"\bintent", r"conversation", r"follow-?up", r"utterance"]},
    {"id": "C07", "name": "APIs & software architecture",
     "signals": [r"openapi", r"endpoint", r"http\.server|BaseHTTPRequestHandler", r"json ?schema", r"idempot",
                 r"webhook", r"dataclass"]},
    {"id": "C08", "name": "Testing & reliability",
     "signals": [r"selftest|self-test", r"edge.?case", r"regression", r"metamorphic", r"fault", r"retry",
                 r"circuit", r"assert "]},
    {"id": "C09", "name": "Security, privacy & governance",
     "signals": [r"hmac", r"sha256", r"encrypt", r"consent", r"audit", r"retention", r"\bpii\b", r"redact",
                 r"\bjwt\b"]},
    {"id": "C10", "name": "Performance & scalability",
     "signals": [r"\bp95\b", r"latency", r"throughput", r"lru_cache|cache", r"multiprocessing|concurrent",
                 r"benchmark", r"perf_counter"]},
    {"id": "C11", "name": "Observability & MLOps",
     "signals": [r"metric", r"\btrace", r"\balert", r"\bdrift", r"dashboard", r"manifest", r"release"]},
    {"id": "C12", "name": "Documentation & communication",
     "signals": [r"markdown", r"handbook", r"readme", r"slide|deck", r"narrat", r"onboarding", r"report"]},
]
EVIDENCE_MIN_SIGNALS = 2


def competency_hits(text):
    low = text.lower()
    return {c["id"]: sorted({i for i, s in enumerate(c["signals"]) if re.search(s, low)}) for c in COMPETENCIES}


RESULTS = [   # headline results, each read from its artefact (template {0}.. = values at the given JSON paths)
    {"id": "RS-01", "day": 8, "area": "Resume parsing", "src": ("data", "parser_data", "day_08", "accuracy_report.json"),
     "paths": ["overall_accuracy", "total_lines_evaluated"],
     "text": "{0}% section-classification accuracy on {1} labelled resume lines"},
    {"id": "RS-02", "day": 20, "area": "ATS ranking",
     "src": ("data", "ats_engine_data", "day_20", "ats_ai_system/outputs/evaluation_report.json"),
     "paths": ["roc_auc", "mean_precision_at_5", "n_pairs_evaluated"],
     "text": "ROC-AUC {0}, mean precision@5 {1} on {2} candidate-job pairs"},
    {"id": "RS-03", "day": 24, "area": "Speech-to-text",
     "src": ("data", "screening_ai_data", "day_24", "stt_accuracy_test_report.json"),
     "paths": ["summary.overall_avg_wer_raw", "summary.overall_avg_wer_cleaned", "summary.total_cases"],
     "text": "word error rate {0} -> {1} after cleaning ({2} accented test cases)"},
    {"id": "RS-04", "day": 31, "area": "Screening robustness",
     "src": ("data", "screening_ai_data", "day_31", "edge_case_test_report.json"),
     "paths": ["summary.passed", "summary.total"], "text": "{0}/{1} edge-case and failure tests pass"},
    {"id": "RS-05", "day": 32, "area": "Screening decision",
     "src": ("data", "screening_ai_data", "day_32", "screening_evaluation_report.json"),
     "paths": ["classification.precision", "classification.recall", "classification.n_labeled"],
     "text": "advance precision {0} / recall {1} on {2} labelled candidates"},
    {"id": "RS-06", "day": 40, "area": "HR interview scoring",
     "src": ("data", "interview_ai_data", "day_40", "hr_interview_test_report.json"),
     "paths": ["accuracy_evaluation.session_score.pearson", "accuracy_evaluation.session_score.mae",
               "accuracy_evaluation.n_sessions"],
     "text": "AI vs manual session score r = {0}, MAE {1} points ({2} sessions)"},
    {"id": "RS-07", "day": 47, "area": "Technical grading",
     "src": ("data", "interview_ai_data", "day_47", "technical_evaluation_reports.json"),
     "paths": ["count:validation.gold.rows:grade==expected_grade"],
     "text": "{0} hand-written gold answers graded as the reviewer expects"},
    {"id": "RS-08", "day": 54, "area": "Decision thresholds",
     "src": ("data", "scoring_data", "day_54", "optimization_refinement_report.json"),
     "paths": ["headline.rows[0].fra10", "headline.rows[0].fra11"],
     "text": "incorrect automated decisions {0} -> {1} (simulated population, n = 4000)"},
    {"id": "RS-09", "day": 57, "area": "Stabilisation",
     "src": ("data", "ai_platform_data", "day_57", "debugging_stabilization_report.json"),
     "paths": ["summary.bugs_fixed", "summary.edge_cases_before", "summary.edge_cases_after"],
     "text": "{0} bugs fixed; edge cases {1} -> {2}"},
    {"id": "RS-10", "day": 59, "area": "API integration",
     "src": ("data", "ai_platform_data", "day_59", "ai_api_integration_spec.json"),
     "paths": ["summary.endpoints", "summary.security_tests", "summary.decisions_identical_to_day57"],
     "text": "{0} endpoints; security tests {1}; API decisions = in-process {2}"},
    {"id": "RS-11", "day": 60, "area": "Performance",
     "src": ("data", "ai_platform_data", "day_60", "performance_benchmark_report.json"),
     "paths": ["summary.throughput_apps_per_min.baseline x1", "summary.throughput_apps_per_min.opt x4"],
     "text": "throughput {0} -> {1} applications / minute, decisions unchanged"},
    {"id": "RS-12", "day": 61, "area": "Observability",
     "src": ("data", "ai_platform_data", "day_61", "ai_observability_spec.json"),
     "paths": ["summary.designed_alerts.incidents_detected", "summary.designed_alerts.false_pages",
               "summary.naive_alerts.false_pages"],
     "text": "{0}/7 incidents detected with {1} false pages (naive alerting: {2})"},
    {"id": "RS-13", "day": 62, "area": "Documentation",
     "src": ("data", "ai_platform_data", "day_62", "zecpath_technical_handbook.json"),
     "paths": ["summary.claims", "summary.scoring_reproduced.decision_score"],
     "text": "handbook claims checked against code {0}; reference scorer reproduces decisions {1}"},
    {"id": "RS-14", "day": 65, "area": "Accuracy vs panel",
     "src": ("data", "ai_platform_data", "day_65", "feature_enhancement_report.json"),
     "paths": ["summary.final_before", "summary.final_after", "summary.kappa_before", "summary.kappa_after"],
     "text": "final AI = panel {0} -> {1} on the Day 63 test set (kappa {2} -> {3})"},
    {"id": "RS-15", "day": 67, "area": "Demo readiness",
     "src": ("data", "ai_platform_data", "day_67", "demo_feedback_readiness.json"),
     "paths": ["summary.mock_v10_p_overrun", "summary.mock_v11_p_overrun_with_cuts", "summary.qa_v11_adequate"],
     "text": "demo overrun risk {0} -> {1}; stakeholder questions answered {2}"},
    {"id": "RS-16", "day": 68, "area": "Release",
     "src": DAY68_JSON,
     "paths": ["summary.release", "summary.gates_passed", "summary.bugs_fixed", "summary.modules"],
     "text": "{0}: release gates {1}, bugs fixed {2}, day modules validated {3}"},
]


def split_path(path):
    return [int(i) if i else k for k, i in re.findall(r"([^.\[\]]+)|\[(\d+)\]", path)]


def get_path(d, path):
    if path.startswith("count:"):
        _, lst, cond = path.split(":", 2)
        a, b = cond.split("==")
        rows = get_path(d, lst)
        return f"{sum(1 for r in rows if r.get(a) == r.get(b))}/{len(rows)}"
    cur = d
    for part in split_path(path):
        cur = cur[part]
    return cur


def resolve_results(root, results=RESULTS):
    out, cache = [], {}
    for r in results:
        p = os.path.join(root, *r["src"][:-1], *r["src"][-1].split("/"))
        rec = {"id": r["id"], "day": r["day"], "area": r["area"], "source": "/".join(r["src"]),
               "paths": r["paths"]}
        try:
            if p not in cache:
                cache[p] = (load_json(p), sha256_file(p)[:16])
            d, sha = cache[p]
            vals = [get_path(d, x) for x in r["paths"]]
            rec.update(values=vals, text=r["text"].format(*vals), sha256_16=sha, ok=True)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            rec.update(values=None, text=None, ok=False, error=f"{type(e).__name__}: {e}"[:160])
        out.append(rec)
    return out


def release_lineage(root):
    """Release names found in the day artefacts (top-level 'release' / 'builds_on'), first day each appears."""
    seen, rows = set(), []
    for row in sorted(day_files(root), key=lambda r: (r["day"], r["key"])):
        p, day = row["src"], row["day"]
        if not row["name"].endswith(".json") or row["name"] == OUT_FILE:
            continue
        try:
            d = load_json(p)
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        for key in ("release", "builds_on", "base_release"):
            v = d.get(key)
            name = v.get("name") if isinstance(v, dict) else v
            if isinstance(name, str) and re.search(r"\d+\.\d+", name) and name not in seen:
                seen.add(name)
                rows.append({"release": name, "first_seen_day": day, "field": key, "file": row["path"]})
    return sorted(rows, key=lambda r: r["first_seen_day"])


class Portfolio:
    def __init__(self, root, inv, d62, repo):
        self.root, self.inv, self.d62, self.repo = root, inv, d62, repo
        self.days = [self.day_record(d) for d in range(1, TOTAL_DAYS + 1)]
        self.by_day = {d["day"]: d for d in self.days}

    def day_record(self, day):
        files = self.inv.days.get(day, [])
        rec = {"day": day, "phase": phase_of(day), "folder": None, "title": "", "status": "built",
               "task_brief": any(f["class"] == "task_brief" for f in files), "report": None, "report_pdf": False,
               "code": [], "code_lines": 0, "artefacts": 0, "artefact_kb": 0, "decks": [], "supporting_files": 0}
        if files:
            rec["folder"] = files[0]["day_folder"]
        reports = [f for f in files if f["class"] == "report" and f["include"]]
        if reports:
            main = max(reports, key=lambda f: (f["deliverable"], f["mtime"], f["bytes"]))
            facts = docx_facts(main["src"], day)
            rec["report"] = {"file": main["path"], "saved": main["mtime"], **facts}
            rec["title"] = facts["title"]
        rec["report_pdf"] = any(f["class"] == "report_pdf" for f in files)
        hits = collections.defaultdict(set)
        for f in files:
            if not f["include"]:
                continue
            if not f["deliverable"]:
                rec["supporting_files"] += 1
            if f["class"] == "code" and f["deliverable"]:
                c = code_facts(f["src"])
                for k, v in competency_hits(c.pop("text")).items():
                    hits[k].update(v)
                rec["code"].append({"file": f["path"].rsplit("/", 1)[1], "path": f["path"], **c})
                rec["code_lines"] += c["lines"]
            elif f["class"] in ("data", "schema") and f["deliverable"] and not f.get("this_build"):
                rec["artefacts"] += 1
                rec["artefact_kb"] += round(f["bytes"] / 1024)
            elif f["class"] == "deck":
                rec["decks"].append({"file": f["path"], "slides": pptx_slides(f["src"])})
        rec["competencies"] = sorted(k for k, v in hits.items() if len(v) >= EVIDENCE_MIN_SIGNALS)
        rec["competency_signals"] = {k: len(v) for k, v in sorted(hits.items()) if v}
        if day > LAST_BUILT_DAY:
            rec["title"] = PLANNED_TITLES.get(day, rec["title"])
            rec["status"] = "this submission" if day == LAST_BUILT_DAY + 1 else "planned"
        return rec

    def phases(self):
        out = []
        for p in PHASES:
            ds = [d for d in self.days if p["days"][0] <= d["day"] <= p["days"][1]]
            built = [d for d in ds if d["status"] == "built"]
            out.append({**{k: p[k] for k in ("id", "name", "built")}, "days": list(p["days"]),
                        "days_built": len(built), "modules": sum(len(d["code"]) for d in built),
                        "code_lines": sum(d["code_lines"] for d in built),
                        "artefacts": sum(d["artefacts"] for d in built),
                        "report_pages": sum((d["report"] or {}).get("pages") or 0 for d in built),
                        "figures": sum((d["report"] or {}).get("figures") or 0 for d in built)})
        return out

    def competency_matrix(self):
        rows = []
        for c in COMPETENCIES:
            per_phase = {}
            for p in PHASES:
                ds = [d for d in self.days if p["days"][0] <= d["day"] <= p["days"][1] and d["code"]
                      and d["status"] == "built"]
                per_phase[p["id"]] = round(sum(c["id"] in d["competencies"] for d in ds) / len(ds), 2) if ds else None
            ev = [d["day"] for d in self.days if c["id"] in d["competencies"] and d["status"] == "built"]
            rows.append({"id": c["id"], "name": c["name"], "days_evidenced": len(ev),
                         "first_day": ev[0] if ev else None, "by_phase": per_phase,
                         "strongest_days": sorted(ev, key=lambda x: -self.by_day[x]["competency_signals"].get(
                             c["id"], 0))[:5]})
        return rows

    def practice(self):
        mods = [m for m in self.repo.modules if m["day"] <= LAST_BUILT_DAY]
        code_edges = [e for e in self.repo.edges if e["kind"] == "code"]
        cross = [e for e in code_edges if self.repo.by_id[e["from"]]["day"] != self.repo.by_id[e["to"]]["day"]]
        g = self.d62.build_graph(self.repo)
        key = self.d62.day_key(self.repo)
        last = self.repo.main_module(LAST_BUILT_DAY)
        chain = g.longest_chain(last["id"], key) if last else []
        return {"modules_scanned": len(mods),
                "with_selftest": sum(m["has_selftest"] for m in mods),
                "with_cli": sum(bool(m["cli_flags"]) for m in mods),
                "with_docstring": sum(m["has_docstring"] for m in mods),
                "stdlib_only": sum(not m["imports"]["third_party"] for m in mods),
                "doc_coverage_mean": round(sum(m["doc_coverage"]["share"] for m in mods) / len(mods), 3),
                "classes": sum(len(m["classes"]) for m in mods),
                "functions": sum(len(m["functions"]) for m in mods),
                "load_by_path_edges": len(code_edges), "cross_day_edges": len(cross),
                "data_edges": sum(1 for e in self.repo.edges if e["kind"] == "data"),
                "critical_chain_days": [self.repo.by_id[n]["day"] for n in chain],
                "rebuild_order_days": list(dict.fromkeys(self.repo.by_id[n]["day"] for n in g.order(key)))}

    def growth(self):
        cum_lines = cum_pages = 0
        rows = []
        for d in self.days:
            if d["status"] != "built":
                continue
            cum_lines += d["code_lines"]
            cum_pages += (d["report"] or {}).get("pages") or 0
            rows.append({"day": d["day"], "code_lines": d["code_lines"], "cumulative_code_lines": cum_lines,
                         "report_pages": (d["report"] or {}).get("pages"), "cumulative_report_pages": cum_pages})
        return rows

    def build(self, results):
        built = [d for d in self.days if d["status"] == "built"]
        saved = sorted(d["report"]["saved"] for d in built if d["report"])
        totals = {"days_built": len(built), "reports": sum(1 for d in built if d["report"]),
                  "report_pages": sum((d["report"] or {}).get("pages") or 0 for d in built),
                  "report_words": sum((d["report"] or {}).get("words") or 0 for d in built),
                  "report_figures": sum((d["report"] or {}).get("figures") or 0 for d in built),
                  "report_tables": sum((d["report"] or {}).get("tables") or 0 for d in built),
                  "modules": sum(len(d["code"]) for d in built), "code_lines": sum(d["code_lines"] for d in built),
                  "artefacts": sum(d["artefacts"] for d in built),
                  "decks": sum(len(d["decks"]) for d in built),
                  "deck_slides": sum(x["slides"] for d in built for x in d["decks"]),
                  "task_briefs": sum(d["task_brief"] for d in self.days)}
        timeline = []
        for d in self.days:
            r = d["report"] or {}
            timeline.append({"day": d["day"], "phase": d["phase"], "title": d["title"], "status": d["status"],
                             "folder": d["folder"], "report_pages": r.get("pages"), "report_words": r.get("words"),
                             "figures": r.get("figures"), "tables": r.get("tables"), "saved": r.get("saved"),
                             "report_file": r.get("file"), "report_pdf": d["report_pdf"],
                             "modules": [{"file": c["file"], "lines": c["lines"], "classes": c["classes"],
                                          "functions": c["functions"], "selftest": c["selftest"]} for c in d["code"]],
                             "code_lines": d["code_lines"], "artefacts": d["artefacts"],
                             "supporting_files": d["supporting_files"],
                             "decks": d["decks"], "competencies": d["competencies"]})
        return {"profile": {**PROFILE, "period": {"first_report_saved": saved[0] if saved else None,
                                                  "last_report_saved": saved[-1] if saved else None,
                                                  "as_of": AS_OF},
                            "programme": f"{TOTAL_DAYS}-day AI internship: Zecpath AI recruitment platform"},
                "totals": totals, "phases": self.phases(), "timeline": timeline,
                "competencies": self.competency_matrix(), "results": results,
                "releases": release_lineage(self.root), "engineering_practice": self.practice(),
                "growth": self.growth()}


# ---------------------------------------------------------------------------------------------------------------------
# 3) Code + documentation package: requirements, README and docs, manifest, smoke test
# ---------------------------------------------------------------------------------------------------------------------
PIP_NAMES = {"sklearn": "scikit-learn", "cv2": "opencv-python", "yaml": "PyYAML", "PIL": "Pillow",
             "docx": "python-docx", "fitz": "pymupdf", "bs4": "beautifulsoup4", "pptx": "python-pptx"}


def import_scan(root, files):
    """Third-party imports over every packaged module: required (unguarded) vs optional (inside try)."""
    stems = {os.path.splitext(os.path.basename(f["path"]))[0] for f in files}
    stems |= {part for f in files for part in f["path"].split("/")[:-1]}      # this repository's packages
    req, opt = collections.defaultdict(set), collections.defaultdict(set)
    for f in files:
        try:
            tree = ast.parse(open(f["src"], encoding="utf-8", errors="replace").read())
        except SyntaxError:
            continue
        guarded = {id(x) for t in ast.walk(tree) if isinstance(t, ast.Try) for s in t.body for x in ast.walk(s)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                names = [a.name.split(".")[0] for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                names = [n.module.split(".")[0]]
            else:
                continue
            for name in names:
                if name in sys.stdlib_module_names or name in stems or name == "__future__":
                    continue
                (opt if id(n) in guarded else req)[name].add(f["path"])
    for k in list(opt):
        if k in req:
            opt.pop(k)
    return req, opt


def installed_version(pip_name):
    try:
        return importlib.metadata.version(pip_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def requirements(root, inv, release_paths=frozenset()):
    """release_paths: modules release 1.2.0 loads (Day 68 and its load-by-path closure)."""
    code = [f for f in inv.included() if f["class"] == "code"]
    req, opt = import_scan(root, code)
    rows = []
    for kind, table in (("required", req), ("optional", opt)):
        for mod, users in sorted(table.items()):
            pip = PIP_NAMES.get(mod, mod)
            days = sorted({inv.by_path[u]["day"] for u in users} - {None})
            rows.append({"import": mod, "package": pip, "kind": kind, "installed": installed_version(pip),
                         "modules": len(users), "days": days, "release_path": bool(set(users) & release_paths),
                         "used_by": sorted(users)[:8]})
    listed = []
    rp = os.path.join(root, "requirements.txt")
    if os.path.isfile(rp):
        listed = [re.split(r"[<>=!~\s\[]", x.strip())[0].lower() for x in open(rp, encoding="utf-8", errors="replace")
                  if x.strip() and not x.startswith("#")]
    used = {r["package"].lower() for r in rows} | {r["import"].lower() for r in rows}
    return {"packages": rows, "root_requirements_listed": len(listed),
            "root_listed_and_used": sorted(x for x in listed if x in used),
            "root_listed_unused": sorted(x for x in listed if x not in used),
            "used_not_listed": sorted(r["package"] for r in rows if r["package"].lower() not in listed
                                      and r["import"].lower() not in listed)}


def requirements_txt(req):
    lines = ["# Zecpath AI internship submission - third-party imports measured on the code (Day 69).",
             "# Most modules use only the Python 3.14 standard library. 'release' = loaded by release 1.2.0",
             "# (Day 68 and its load-by-path chain); the other lines serve the single days named.",
             "# Versions are the ones the submission was tested with; unpinned = not installed on the build machine.",
             ""]
    for r in sorted(req["packages"], key=lambda r: (not r["release_path"], r["kind"], r["package"])):
        pin = f"=={r['installed']}" if r["installed"] else ""
        days = ", ".join(f"Day {d}" for d in r["days"][:6]) + (" ..." if len(r["days"]) > 6 else "")
        tag = ("release" + (", optional" if r["kind"] == "optional" else "")) if r["release_path"] else r["kind"]
        lines.append(f"{r['package'] + pin:<24}  # {tag}: {days}")
    return "\n".join(lines) + "\n"


QUICKSTART = [   # (purpose, script path, args) - validated: the script is packaged and declares every flag
    ("Check the environment and the package layout", ("ai_platform", "final_submission_package.py"),
     "--doctor"),
    ("Verify a written package against its manifest", ("ai_platform", "final_submission_package.py"),
     "--verify-package ."),
    ("Verify release 1.2.0 (sha256 of every module it loads)", ("ai_platform", "release_ready_system.py"),
     "--verify-release"),
    ("Release gates FV-01..FV-14 (from the built report)", ("ai_platform", "release_ready_system.py"),
     "--gates"),
    ("Recruiter card for one demo candidate, live on 1.2.0", ("ai_platform", "release_ready_system.py"),
     "--card DS07"),
    ("Module page from the technical handbook", ("ai_platform", "zecpath_handbook_builder.py"),
     "--module 52"),
    ("Final recommendation engine self-test", ("scoring", "final_recommendation_engine.py"),
     "--selftest"),
    ("Live demo scenes (presenter mode)", ("ai_platform", "demo_presentation_kit.py"), "--present"),
]


def check_quickstart(root, inv):
    rows = []
    for purpose, parts, args in QUICKSTART:
        path = "/".join(parts)
        src = open(os.path.join(root, *parts), encoding="utf-8", errors="replace").read() \
            if os.path.isfile(os.path.join(root, *parts)) else ""
        flags = re.findall(r"(?<![\w-])--[a-z][\w-]*", args)
        missing = [f for f in flags if f'"{f}"' not in src and f"'{f}'" not in src]
        packaged = path in inv.by_path and inv.by_path[path]["include"]
        rows.append({"purpose": purpose, "command": f'python "{path}" {args}', "packaged": packaged,
                     "flags_declared": not missing, "missing_flags": missing, "ok": packaged and not missing})
    return rows


def smoke_selection(root):
    """Fast self-tests from the Day 68 module sweep (<= SMOKE_MAX_S), with their cross-day load counts."""
    try:
        d68 = load_json(os.path.join(root, *DAY68_JSON))
        files = d68["final_system_validation"]["module_validation"]["files"]
        picked = [f["file"] for f in files if f.get("check") == "self-test" and f.get("ok")
                  and (f.get("seconds") or 99) <= SMOKE_MAX_S]
        return picked, "Day 68 module sweep (self-tests <= %.0f s)" % SMOKE_MAX_S
    except (OSError, ValueError, KeyError):
        return ["interview_ai/technical_scoring_engine.py",
                "scoring/final_recommendation_engine.py"], "fallback list"


def build_manifest(base, files):
    """MANIFEST.json body for the files (paths relative to base) - sha256 and size of each."""
    rows = []
    for f in files:
        p = os.path.join(base, *f["path"].split("/"))
        rows.append({"path": f["path"], "bytes": os.path.getsize(p), "sha256": sha256_file(p),
                     "class": f.get("class"), "day": f.get("day")})
    body = {"schema": MANIFEST_ID, "package": PACKAGE_NAME, "release": RELEASE, "as_of": AS_OF,
            "generated_by": os.path.basename(__file__), "files": rows,
            "totals": {"files": len(rows), "bytes": sum(r["bytes"] for r in rows)}}
    body["manifest_sha256"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return body


def verify_package(base):
    mp = os.path.join(base, "MANIFEST.json")
    if not os.path.isfile(mp):
        raise SetupError(f"{mp} not found: not a submission package")
    man = load_json(mp)
    bad, missing = [], []
    listed = set()
    for r in man["files"]:
        listed.add(r["path"])
        p = os.path.join(base, *r["path"].split("/"))
        if not os.path.isfile(p):
            missing.append(r["path"])
        elif os.path.getsize(p) != r["bytes"] or sha256_file(p) != r["sha256"]:
            bad.append(r["path"])
    extra = [rel(base, p) for p in walk_files(base) if rel(base, p) not in listed and rel(base, p) != "MANIFEST.json"
             and "__pycache__" not in p]
    seal = hashlib.sha256(json.dumps(man["files"], sort_keys=True).encode()).hexdigest() == man.get("manifest_sha256")
    return {"files": len(man["files"]), "changed": bad, "missing": missing, "unlisted": extra[:20],
            "manifest_sealed": seal, "ok": not bad and not missing and seal}


def copy_files(root, files, dest):
    for f in files:
        dst = os.path.join(dest, *f["path"].split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(f["src"], dst)


def run_smoke(root, inv, selection):
    """Copy code + data into a temporary folder and run fast self-tests there (away from the original root)."""
    files = [f for f in inv.included(code_only=True) if not f.get("this_build")]
    t0 = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix="zecpath69_pkg_")
    try:
        copy_files(root, files, tmp)
        copy_s = time.perf_counter() - t0
        compiled, compile_fail = 0, []
        for f in files:
            if f["class"] == "code":
                p = os.path.join(tmp, *f["path"].split("/"))
                try:
                    compile(open(p, encoding="utf-8", errors="replace").read(), p, "exec")
                    compiled += 1
                except SyntaxError as e:
                    compile_fail.append({"path": f["path"], "error": str(e)[:120]})
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

        def one(path):
            p = os.path.join(tmp, *path.split("/"))
            s = time.perf_counter()
            try:
                cp = subprocess.run([sys.executable, "-X", "utf8", p, "--selftest"], cwd=os.path.dirname(p), env=env,
                                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    timeout=SMOKE_TIMEOUT_S)
                rc, out = cp.returncode, (cp.stdout + cp.stderr).strip().splitlines()
            except subprocess.TimeoutExpired:
                rc, out = "timeout", ["timeout"]
            lines = [x for x in out if x.strip()]
            return {"module": path, "rc": rc, "ok": rc == 0, "seconds": round(time.perf_counter() - s, 1),
                    "last_line": (lines[-1] if lines else "")[:120]}

        with cf.ThreadPoolExecutor(SMOKE_WORKERS) as ex:
            runs = list(ex.map(one, [p for p in selection if p in inv.by_path]))
        man = build_manifest(tmp, files)
        with open(os.path.join(tmp, "MANIFEST.json"), "w", encoding="utf-8") as fh:
            json.dump(man, fh)
        clean = verify_package(tmp)
        victim = next(f for f in files if f["class"] == "data")
        vp = os.path.join(tmp, *victim["path"].split("/"))
        with open(vp, "ab") as fh:
            fh.write(b" ")
        tampered = verify_package(tmp)
        return {"copy_dir": "temporary folder (deleted after the run)", "files_copied": len(files),
                "mb_copied": round(sum(f["bytes"] for f in files) / 1e6, 1), "copy_seconds": round(copy_s, 1),
                "compiled": compiled, "compile_failures": compile_fail, "selftests": runs,
                "selftests_passed": sum(r["ok"] for r in runs), "selftests_run": len(runs),
                "manifest_clean_ok": clean["ok"], "tamper_detected": victim["path"] in tampered["changed"],
                "seconds": round(time.perf_counter() - t0, 1)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def md_table(rows, cols):
    head = "| " + " | ".join(c[0] for c in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "".join("| " + " | ".join(str(c[1](r)).replace("|", "/") for c in cols) + " |\n" for r in rows)


def readme_md(b):
    pf, pk, rm = b["internship_portfolio"], b["code_documentation_package"], b["ai_roadmap"]
    t, prac = pf["totals"], pf["engineering_practice"]
    rel_ok = pk["release_status"]
    blocks = []
    for pkg in PACKAGES[:-1]:
        days = sorted({d for d, _, p in _layout().files() if p.startswith(pkg + "/") and p.endswith(".py")})
        ds = [d for d in pf["timeline"] if d["day"] in days]
        if ds:
            blocks.append({"folder": pkg + "/", "days": ", ".join(str(d["day"]) for d in ds),
                           "what": ", ".join(p["name"] for p in pf["phases"]
                                             if any(phase_of(d["day"]) == p["id"] for d in ds))})
    req = [r for r in pk["requirements"]["packages"]]
    text = f"""# ZecPath AI - Recruitment Intelligence Platform (internship submission)

{PROFILE['name']} - {PROFILE['role']} - {PROFILE['org']} - {PROFILE['product']}

Release **{rel_ok['release']}** - decision **{rel_ok['decision']}** on {rel_ok['gates_passed']} release gates (Day 68).
This package holds {t['days_built']} days of work: {t['modules']} Python modules ({t['code_lines']:,} lines), \
{t['artefacts']} JSON artefacts, {t['reports']} reports ({t['report_pages']} pages), {t['task_briefs']} task briefs \
and {t['decks']} presentation decks.

The system takes a candidate from resume to decision: resume parsing -> ATS scoring -> AI voice screening -> HR
interview -> technical interview and machine test -> integrity check -> cross-round aggregation -> final
recommendation (Selected / Hold / Rejected), with governance, an API gateway, observability and a recruiter card.

## What is in this package

{md_table(blocks, [("Folder", lambda r: r["folder"]), ("Days", lambda r: r["days"]), ("Phases", lambda r: r["what"])])}
Generated documents at the top level: `PORTFOLIO.md` (internship portfolio), `ROADMAP.md` (AI roadmap),
`CHANGELOG.md` (release lineage), `docs/DAY_INDEX.md` (day -> report -> code -> data), `requirements.txt` (measured
imports) and `MANIFEST.json` (sha256 of every file).

The code is arranged by pipeline stage (the folders above), every day's JSON artefacts sit in
`data/<stage>_data/day_NN/` (the data folder of the day's stage, e.g. `data/scoring_data/day_52/`) and
its task brief and report (`Emmanuvel Jose Day N.docx` / `.pdf`) in `docs/day_NN/`. `utils/layout.py` records the
day of every file and the day folder it was delivered in. Later days load earlier modules **by relative path**, so
keep the folders side by side.

## Setup

1. Install Python 3.14 (tested on {platform_line()}).
2. Open a terminal in this folder and create an environment:

```
python -m venv .venv
.venv\\Scripts\\activate            (Windows)     source .venv/bin/activate   (macOS / Linux)
pip install -r requirements.txt
```

3. Most modules use only the standard library. Release 1.2.0 (Day 68 and everything it loads) also needs
   {", ".join(sorted({r["package"] for r in req if r["release_path"]})) or "nothing else"}; the other entries in
   requirements.txt serve single days ({", ".join(sorted({r["package"] for r in req if not r["release_path"]}))}).
4. Check the setup: `python ai_platform/final_submission_package.py --doctor`

## Quick start (each command checked: script packaged, flags declared)

{md_table(pk["quickstart"], [("Purpose", lambda r: r["purpose"]), ("Command", lambda r: "`" + r["command"] + "`")])}
Most modules also offer `--selftest`; a full build of a day (no flag) rewrites that day's JSON artefact.

## Rebuild order

Modules depend on earlier days ({prac['load_by_path_edges']} load-by-path code edges, {prac['data_edges']} artefact
reads). Rebuild in this day order after a change upstream:
{", ".join(str(d) for d in prac["rebuild_order_days"])}.
The longest load chain (Day {LAST_BUILT_DAY} down): {" -> ".join(str(d) for d in prac["critical_chain_days"])}.

## Known limitations (release 1.2.0)

{md_table(pk["known_limitations"], [("Id", lambda r: r["id"]), ("Limitation", lambda r: r["what"]),
                                     ("Roadmap item", lambda r: ", ".join(r["roadmap_items"]) or "-")])}
## Privacy and confidentiality

Personal HR documents, local environments, caches, lock files and scratch output are not part of this package
(see the inventory in `ai_internship_portfolio.json`). Demo candidates are synthetic. The product requirement
document is company material and is referenced, not redistributed. The code and reports are covered by the
internship confidentiality agreement: internal use by {PROFILE['org']} only.
"""
    return text


def platform_line():
    import platform
    return f"Python {platform.python_version()} on {platform.system()} {platform.release()}"


def portfolio_md(b):
    pf = b["internship_portfolio"]
    t = pf["totals"]
    lines = [f"# Internship portfolio - {PROFILE['name']}", "",
             f"{PROFILE['role']}, {PROFILE['org']} - {pf['profile']['programme']}.",
             f"Reports saved {pf['profile']['period']['first_report_saved']} to "
             f"{pf['profile']['period']['last_report_saved']}.", "",
             f"**{t['days_built']} days built - {t['modules']} modules - {t['code_lines']:,} lines - "
             f"{t['artefacts']} artefacts - {t['report_pages']} report pages - {t['report_figures']} figures**", "",
             "## Phases", "",
             md_table(pf["phases"], [("Phase", lambda r: f"{r['id']} {r['name']}"),
                                     ("Days", lambda r: f"{r['days'][0]}-{r['days'][1]}"),
                                     ("Built", lambda r: r["built"]), ("Modules", lambda r: r["modules"]),
                                     ("Lines", lambda r: f"{r['code_lines']:,}"),
                                     ("Pages", lambda r: r["report_pages"])]),
             "## Results ledger (each number read from its artefact)", "",
             md_table(pf["results"], [("Day", lambda r: r["day"]), ("Area", lambda r: r["area"]),
                                      ("Result", lambda r: r["text"]), ("Source", lambda r: r["source"])]),
             "## Competency evidence (share of days with code in the phase)", "",
             md_table(pf["competencies"], [("Competency", lambda r: r["name"])] +
                      [(p["id"], (lambda pid: lambda r: "-" if r["by_phase"][pid] is None
                                  else f"{r['by_phase'][pid]:.0%}")(p["id"])) for p in PHASES]),
             "## Timeline", "",
             md_table(pf["timeline"], [("Day", lambda r: r["day"]), ("Title", lambda r: r["title"]),
                                       ("Pages", lambda r: r["report_pages"] or "-"),
                                       ("Modules", lambda r: ", ".join(m["file"] for m in r["modules"]) or "-"),
                                       ("Status", lambda r: r["status"])])]
    return "\n".join(lines)


def roadmap_md(b):
    rm = b["ai_roadmap"]
    sch = {s["id"]: s for s in rm["schedule"]["items"]}
    lines = ["# Zecpath AI roadmap (Day 69)", "", rm["vision"], "", "## Current state", ""]
    lines += [f"- {k}: {v}" for k, v in rm["current_state"].items()] + ["", "## Horizons", ""]
    lines.append(md_table(rm["horizons"], [("Horizon", lambda r: f"{r['id']} {r['name']}"),
                                           ("Weeks", lambda r: f"{r['weeks'][0]}-{r['weeks'][1]}"),
                                           ("Exit criteria", lambda r: "; ".join(r["exit"]))]))
    lines += ["## Items", "", md_table(rm["items"], [
        ("Id", lambda r: r["id"]), ("Item", lambda r: r["title"]), ("H", lambda r: r["horizon"]),
        ("Team", lambda r: r["team"]), ("Weeks", lambda r: f"{sch[r['id']]['start']}-{sch[r['id']]['end']}"),
        ("Depends on", lambda r: ", ".join(r["deps"]) or "-"), ("Sources", lambda r: ", ".join(r["sources"])),
        ("Done when", lambda r: r["exit"])])]
    lines += ["## KPIs", "", md_table(rm["kpis"], [("KPI", lambda r: r["kpi"]), ("Baseline", lambda r: r["baseline"]),
                                                    ("H1", lambda r: r["H1"]), ("H2", lambda r: r["H2"]),
                                                    ("H3", lambda r: r["H3"])])]
    lines += ["## Model evolution", "", md_table(rm["model_evolution"], [
        ("Stage", lambda r: r["stage"]), ("Now", lambda r: r["now"]), ("Next (H2)", lambda r: r["next"]),
        ("Later (H3)", lambda r: r["later"]), ("Guardrail", lambda r: r["guardrail"])])]
    lines += ["## Risks", "", md_table(rm["risks"], [("Id", lambda r: r["id"]), ("Risk", lambda r: r["risk"]),
                                                      ("Score", lambda r: r["score"]),
                                                      ("Mitigation", lambda r: r["mitigation"])])]
    return "\n".join(lines)


def changelog_md(b):
    rows = b["internship_portfolio"]["releases"]
    return "# Changelog (release lineage read from the day artefacts)\n\n" + md_table(
        rows, [("Release", lambda r: r["release"]), ("First seen", lambda r: f"Day {r['first_seen_day']}"),
               ("Artefact", lambda r: r["file"])])


def day_index_md(b):
    rows = b["internship_portfolio"]["timeline"]
    return "# Day index\n\n" + md_table(rows, [
        ("Day", lambda r: r["day"]), ("Title", lambda r: r["title"]),
        ("Report", lambda r: f"{r['report_file'].rsplit('/', 1)[1]} ({r['report_pages']} p)" if r["report_file"]
         else "-"),
        ("Code", lambda r: ", ".join(m["file"] for m in r["modules"]) or "-"),
        ("Artefacts", lambda r: r["artefacts"]),
        ("Self-test", lambda r: "yes" if any(m["selftest"] for m in r["modules"]) else "-")])


GENERATED = {"README.md": readme_md, "PORTFOLIO.md": portfolio_md, "ROADMAP.md": roadmap_md,
             "CHANGELOG.md": changelog_md, "docs/DAY_INDEX.md": day_index_md}


def write_package(root, built, inv, dest, code_only=False, make_zip=False):
    dest = os.path.abspath(dest)
    norm = os.path.normcase(dest) + os.sep
    if norm.startswith(os.path.normcase(os.path.abspath(root)) + os.sep):
        raise SetupError("write the package outside the project folder")
    if os.path.isdir(dest) and os.listdir(dest) and not os.path.isfile(os.path.join(dest, "MANIFEST.json")):
        raise SetupError(f"{dest} is not empty and holds no earlier package: choose an empty folder")
    files = inv.included(code_only)
    t0 = time.perf_counter()
    copy_files(root, files, dest)
    docs = []
    for name, fn in GENERATED.items():
        p = os.path.join(dest, *name.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(fn(built))
        docs.append({"path": name, "class": "generated_doc", "day": None})
    with open(os.path.join(dest, "requirements.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(requirements_txt(built["code_documentation_package"]["requirements"]))
    docs.append({"path": "requirements.txt", "class": "generated_doc", "day": None})
    man = build_manifest(dest, files + docs)
    with open(os.path.join(dest, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1)
    out = {"dest": dest, "files": man["totals"]["files"], "mb": round(man["totals"]["bytes"] / 1e6, 1),
           "seconds": round(time.perf_counter() - t0, 1), "verify": verify_package(dest)}
    if make_zip:
        out["zip"] = shutil.make_archive(dest, "zip", dest)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 4) AI roadmap: items traced to their sources, scheduled with dependencies and team capacity
# ---------------------------------------------------------------------------------------------------------------------
VISION = ("Move Zecpath AI from a validated release on synthetic and small labelled cohorts to a measured, fair and "
          "scalable hiring assistant: every automated outcome explained, every Hold read by a person, every model "
          "change shadowed against panel labels before it counts.")
HORIZONS = [
    {"id": "H1", "name": "Stabilise and pilot", "weeks": [0, 16],
     "exit": ["observer sign-off and handover complete", "CI runs every day module's self-test natively",
              "shadow pilot live with panel labels in two role families", "fairness dashboard live"]},
    {"id": "H2", "name": "Learn from real data", "weeks": [16, 30],
     "exit": [">= 200 labelled pilot candidates", "AI-panel agreement >= 80% (Wilson lower bound >= 70%)",
              "confidence ECE <= 5 points", "no group impact ratio < 0.8 with n >= 30"]},
    {"id": "H3", "name": "Scale and extend", "weeks": [30, 52],
     "exit": ["100k applications / month at 99.5% availability", "multilingual screening >= 90% extraction accuracy",
              "every model shadowed, canaried, rollback < 5 min"]},
]
TEAMS = {"AI team": 2, "Platform": 1, "AI ops": 1, "Compliance": 1, "TA ops": 1}
ROADMAP_ITEMS = [
    {"id": "R-01", "title": "Handover and observer sign-off of the demo", "track": "Delivery", "horizon": "H1",
     "team": "TA ops", "weeks": 1, "deps": [], "sources": ["Day 67 DR-14"],
     "exit": "real observers rate every feedback item >= 4 of 5 (DR-14 green)"},
    {"id": "R-02", "title": "CI pipeline: every day self-test natively on each commit, release manifest check",
     "track": "Engineering", "horizon": "H1", "team": "Platform", "weeks": 3, "deps": [],
     "sources": ["Day 68 FV-04", "Day 68 FV-09"],
     "exit": "69/69 modules green in CI without replay; flaky timing checks made deterministic"},
    {"id": "R-03", "title": "Machine-test scores independent of machine load (operation counts, async lanes)",
     "track": "Quality", "horizon": "H1", "team": "Platform", "weeks": 4, "deps": ["R-02"],
     "sources": ["Day 64 IM-19", "Day 64 IM-18", "Day 60 max_mt_score_drift"],
     "exit": "same submission gives the same score in any process and load (drift 0)"},
    {"id": "R-04", "title": "Real-data shadow pilot with panel labels (two role families)", "track": "Data",
     "horizon": "H1", "team": "TA ops", "weeks": 10, "deps": ["R-01", "R-18"], "sources": ["Day 58 M1", "Day 58 F-13"],
     "exit": ">= 200 real candidates scored in shadow mode with panel decisions recorded"},
    {"id": "R-05", "title": "Analytics and adverse-impact dashboard (drift, four-fifths ratio, min n)",
     "track": "Governance", "horizon": "H1", "team": "AI ops", "weeks": 6, "deps": [],
     "sources": ["Day 58 M2", "Day 58 M4", "Day 58 F-03"],
     "exit": "dashboard live on pilot data; impact ratio per group with n >= 30"},
    {"id": "R-06", "title": "Recalibrate technical and machine-test lines on pilot labels", "track": "Quality",
     "horizon": "H2", "team": "AI team", "weeks": 4, "deps": ["R-04", "R-03"],
     "sources": ["Day 68 K-01", "Day 64 IM-03"],
     "exit": "generic answers no longer pass the junior bar; Day 47 gold set stays >= 31/32"},
    {"id": "R-07", "title": "Numeric confidence calibrated to observed agreement", "track": "Quality",
     "horizon": "H2", "team": "AI team", "weeks": 3, "deps": ["R-04"], "sources": ["Day 68 K-03", "Day 64 IM-10"],
     "exit": "expected calibration error <= 5 points on the frozen pilot test split"},
    {"id": "R-08", "title": "Calibration loop and drift alerts (PSI, label agreement)", "track": "MLOps",
     "horizon": "H2", "team": "AI ops", "weeks": 6, "deps": ["R-04", "R-05"], "sources": ["Day 58 M6"],
     "exit": "monthly recalibration report; PSI and agreement alarms tested"},
    {"id": "R-09", "title": "Learned ranker in shadow behind the rule engine (monotonic constraints)",
     "track": "Models", "horizon": "H2", "team": "AI team", "weeks": 8, "deps": ["R-06", "R-07"],
     "sources": ["Day 52 R6", "Day 58 G-C"],
     "exit": "beats FRA-1.1 rules on the frozen split with no group ratio < 0.8; still shadow only"},
    {"id": "R-10", "title": "Recruiter review queue grouped by reason, candidate status updates", "track": "Product",
     "horizon": "H1", "team": "Platform", "weeks": 3, "deps": ["R-02"], "sources": ["Day 64 IM-16"],
     "exit": "every Hold reaches a person with its reason; median review time measured"},
    {"id": "R-11", "title": "Candidate improvement suggestions v1 (content guard)", "track": "Product",
     "horizon": "H2", "team": "AI team", "weeks": 5, "deps": ["R-05"], "sources": ["Day 58 M3", "Day 58 G-D"],
     "exit": "0 guard violations in 500 generated texts"},
    {"id": "R-12", "title": "Event backbone and streaming plane", "track": "Platform", "horizon": "H2",
     "team": "Platform", "weeks": 10, "deps": ["R-10"], "sources": ["Day 58 M7"],
     "exit": "rounds publish events; replay and dead-letter handling tested"},
    {"id": "R-13", "title": "Coaching beta: practice mode and delivery feedback", "track": "Product",
     "horizon": "H3", "team": "AI team", "weeks": 8, "deps": ["R-11"], "sources": ["Day 58 M5"],
     "exit": "practice pool retired from live use; beta NPS >= 30"},
    {"id": "R-14", "title": "Interviewer co-pilot and live captions", "track": "Product", "horizon": "H3",
     "team": "AI team", "weeks": 8, "deps": ["R-12"], "sources": ["Day 58 M8", "Day 58 M9"],
     "exit": "nudge p95 <= 1.5 s; must-cover skill coverage >= 95%"},
    {"id": "R-15", "title": "LLM-assisted extraction and summaries with schema validation and human review",
     "track": "Models", "horizon": "H3", "team": "AI team", "weeks": 8, "deps": ["R-08", "R-09"],
     "sources": ["Day 39 llm_prompt_example", "Day 58 G-D"],
     "exit": "LLM output only fills schema fields with evidence spans; disagreement with rules goes to a person"},
    {"id": "R-16", "title": "Multilingual voice screening", "track": "Models", "horizon": "H3", "team": "AI team",
     "weeks": 14, "deps": ["R-12", "R-05"], "sources": ["Day 58 M12", "Day 58 F-14"],
     "exit": ">= 90% extraction accuracy per language; impact audit per language"},
    {"id": "R-17", "title": "Multi-tenant scale-out to 100k applications / month", "track": "Platform",
     "horizon": "H3", "team": "Platform", "weeks": 12, "deps": ["R-12"], "sources": ["Day 58 M11"],
     "exit": "load test at 100k / month, 99.5% availability; reviewer staffing plan agreed"},
    {"id": "R-18", "title": "Compliance pack: DPIA, high-risk AI documentation, consent and rights flows",
     "track": "Governance", "horizon": "H1", "team": "Compliance", "weeks": 6, "deps": [],
     "sources": ["Day 55 controls", "Day 58 G-B", "Day 58 G-C"],
     "exit": "DPIA signed; pilot consent notice live; rights requests answered within SLA"},
    {"id": "R-19", "title": "Model registry, canary releases and continuous evaluation", "track": "MLOps",
     "horizon": "H3", "team": "AI ops", "weeks": 6, "deps": ["R-08", "R-17"], "sources": ["Day 58 M14"],
     "exit": "every model shadowed then canaried; rollback < 5 min"},
    {"id": "R-20", "title": "Identity continuity across rounds (consent, DPIA, human review)", "track": "Governance",
     "horizon": "H3", "team": "Compliance", "weeks": 8, "deps": ["R-18", "R-17"], "sources": ["Day 58 M13", "Day 58 G-B"],
     "exit": "explicit consent with a human alternative; every flag reviewed by a person"},
]
NOT_BUILT = [   # decided not to build (or deferred), with the reason - part of the roadmap, not an omission
    {"what": "Emotion / facial-expression scores (Day 58 F-09, F-10)", "decision": "will not build",
     "why": "gate G-A: inferred affect may never feed an assessment (EU AI Act Art. 5(1)(f))", "source": "Day 58 G-A"},
    {"what": "Screen and whiteboard capture (Day 58 M10, F-06)", "decision": "deferred beyond H3",
     "why": "lowest RICE of the GO features (9.4) and needs biometric-grade consent", "source": "Day 58 F-06"},
    {"what": "Recalibrating on the Day 56 cohort again", "decision": "not allowed",
     "why": "it is the calibration set; only the Day 63 test set and pilot labels may judge a change",
     "source": "Day 68 day56"},
]
SOURCE_FILES = {   # day -> artefact the roadmap's source ids are looked up in (plus the module for code ids)
    39: ("data", "interview_ai_data", "day_39", "interview_summary_reports.json"),
    52: ("scoring", "final_recommendation_engine.py"),
    55: ("data", "ai_platform_data", "day_55", "ai_governance_framework.json"),
    58: ("data", "ai_platform_data", "day_58", "ai_roadmap_innovation_proposal.json"),
    60: ("data", "ai_platform_data", "day_60", "performance_benchmark_report.json"),
    64: ("data", "ai_platform_data", "day_64", "internal_review_action_plan.json"),
    67: ("data", "ai_platform_data", "day_67", "demo_feedback_readiness.json"),
    68: DAY68_JSON,
}
STAGE_EVOLUTION = [
    {"stage": "Resume parsing", "days": "5, 8-11", "now": "rules, regex and dictionaries; section classifier",
     "next": "layout-aware section tagger trained on pilot resumes", "later": "LLM extraction into the Day 4 schema",
     "guardrail": "schema validation; rules as fallback; field confidence shown"},
    {"stage": "ATS matching", "days": "12-20", "now": "weighted formula, TF-IDF / fuzzy similarity, fairness norm",
     "next": "learning-to-rank with monotonic constraints", "later": "multilingual embeddings + ranker",
     "guardrail": "G-C shadow mode + adverse-impact audit before it counts"},
    {"stage": "Voice screening", "days": "21-32", "now": "STT cleaning, intent rules, answer extraction",
     "next": "ASR-confidence-aware extraction, more languages", "later": "LLM slot filling with evidence spans",
     "guardrail": "low confidence -> human review; verbatim evidence"},
    {"stage": "HR interview", "days": "33-45, 65", "now": "rubric heuristics + HR line fit (Day 65)",
     "next": "ordinal model calibrated on panel labels", "later": "LLM follow-up generation (scoring stays rubric)",
     "guardrail": "G-A: no inferred affect in any score"},
    {"stage": "Technical interview", "days": "46-47", "now": "rubric key points + grid posterior",
     "next": "recalibrated lines (K-01) on pilot labels", "later": "LLM second grader, disagreements to a person",
     "guardrail": "Day 47 gold set >= 31/32 on every change"},
    {"stage": "Machine test", "days": "50", "now": "real execution sandbox, AST rules, timing benchmark",
     "next": "load-independent efficiency (operation counts)", "later": "similarity / plagiarism signals",
     "guardrail": "sandbox; identical score in any process"},
    {"stage": "Integrity", "days": "49", "now": "noisy-OR over signals with gates -> Hold only",
     "next": "thresholds calibrated on confirmed cases", "later": "identity continuity (G-B, consent)",
     "guardrail": "never an automatic reject; every flag read by a person"},
    {"stage": "Decision", "days": "51-54, 65, 68", "now": "unified NRS + rules R1-R9, cards with reasons",
     "next": "calibrated confidence; learned ranker in shadow", "later": "registry, canary, continuous evaluation",
     "guardrail": "Hold always goes to a recruiter; test set frozen"},
]
RISKS = [
    {"id": "RK-01", "risk": "Calibrations fitted on 18 + 11 labelled candidates over-fit", "likelihood": 4,
     "impact": 4, "mitigation": "pilot labels (R-04), frozen test split, Wilson bounds on every claim",
     "items": ["R-04", "R-06", "R-07"]},
    {"id": "RK-02", "risk": "Adverse impact on a group goes unseen (no group data yet)", "likelihood": 3,
     "impact": 5, "mitigation": "four-fifths dashboard with min n (R-05); G-C before any model counts",
     "items": ["R-05", "R-09"]},
    {"id": "RK-03", "risk": "Regulatory: hiring AI is high-risk; consent and rights duties", "likelihood": 3,
     "impact": 5, "mitigation": "compliance pack and DPIA before the pilot (R-18)", "items": ["R-18", "R-20"]},
    {"id": "RK-04", "risk": "Timing-dependent machine-test scores differ between runs", "likelihood": 4,
     "impact": 3, "mitigation": "operation-count efficiency, async lanes (R-03)", "items": ["R-03"]},
    {"id": "RK-05", "risk": "Reviewer capacity: Holds need people at scale", "likelihood": 3, "impact": 4,
     "mitigation": "review queue by reason (R-10); hold-rate KPI; staffing plan in R-17", "items": ["R-10", "R-17"]},
    {"id": "RK-06", "risk": "ASR GPU cost and latency at 100k / month", "likelihood": 3, "impact": 3,
     "mitigation": "streaming plane (R-12), capacity plan from pilot measurements", "items": ["R-12", "R-17"]},
    {"id": "RK-07", "risk": "68 modules coupled by load-by-path: one change breaks a later day", "likelihood": 3,
     "impact": 3, "mitigation": "CI on every commit (R-02), impact analysis, release manifest", "items": ["R-02"]},
    {"id": "RK-08", "risk": "LLM hallucination or prompt injection in extraction", "likelihood": 3, "impact": 4,
     "mitigation": "schema-only outputs with evidence spans, rule cross-check, human review (R-15)",
     "items": ["R-15"]},
]


def source_exists(root, ref):
    """'Day 68 K-01' -> True when the id occurs as a token in that day's artefact (or module)."""
    m = re.match(r"^Day (\d+) (.+)$", ref)
    if not m or int(m.group(1)) not in SOURCE_FILES:
        return False
    p = os.path.join(root, *SOURCE_FILES[int(m.group(1))])
    if not os.path.isfile(p):
        return False
    text = open(p, encoding="utf-8", errors="replace").read()
    token = m.group(2)
    if token == "controls":
        return '"controls"' in text
    return re.search(r'(?<![\w-])' + re.escape(token) + r'(?![\w-])', text) is not None


def topo(items):
    ids = {i["id"] for i in items}
    need = {i["id"]: set(d for d in i["deps"] if d in ids) for i in items}
    order, ready = [], sorted(k for k, v in need.items() if not v)
    while ready:
        n = ready.pop(0)
        order.append(n)
        for k, v in need.items():
            if n in v:
                v.discard(n)
                if not v and k not in order and k not in ready:
                    ready.append(k)
                    ready.sort()
    return order


def schedule(items, teams, horizons=HORIZONS):
    """CPM (dependencies only) for slack and critical path, then serial list scheduling under team capacity."""
    by = {i["id"]: i for i in items}
    order = topo(items)
    if len(order) != len(items):
        raise ValueError("roadmap dependencies contain a cycle")
    es, ef = {}, {}
    for n in order:
        es[n] = max((ef[d] for d in by[n]["deps"]), default=0)
        ef[n] = es[n] + by[n]["weeks"]
    end = max(ef.values())
    succ = collections.defaultdict(list)
    for i in items:
        for d in i["deps"]:
            succ[d].append(i["id"])
    lf, ls = {}, {}
    for n in reversed(order):
        lf[n] = min((ls[s] for s in succ[n]), default=end)
        ls[n] = lf[n] - by[n]["weeks"]
    crit, n = [], min((x for x in order if es[x] == 0 and ls[x] == 0), default=None)
    while n:
        crit.append(n)
        n = next((s for s in sorted(succ[n]) if ls[s] == es[s] and es[s] == ef[n]), None)
    hz = {h["id"]: h for h in horizons}
    rank = {h["id"]: k for k, h in enumerate(horizons)}
    load = collections.defaultdict(lambda: collections.Counter())
    start, finish, done = {}, {}, set()
    while len(done) < len(items):
        ready = [by[x] for x in order if x not in done and all(d in done for d in by[x]["deps"])]
        it = min(ready, key=lambda i: (rank[i["horizon"]], ls[i["id"]], i["id"]))
        t = max((finish[d] for d in it["deps"]), default=0)
        cap = teams[it["team"]]
        while any(load[it["team"]][w] >= cap for w in range(t, t + it["weeks"])):
            t += 1
        for w in range(t, t + it["weeks"]):
            load[it["team"]][w] += 1
        start[it["id"]], finish[it["id"]] = t, t + it["weeks"]
        done.add(it["id"])
    rows = []
    for i in items:
        s, f = start[i["id"]], finish[i["id"]]
        h_end = hz[i["horizon"]]["weeks"][1]
        rows.append({"id": i["id"], "team": i["team"], "horizon": i["horizon"], "start": s, "end": f,
                     "start_date": str(ROADMAP_START + dt.timedelta(weeks=s)),
                     "end_date": str(ROADMAP_START + dt.timedelta(weeks=f) - dt.timedelta(days=3)),
                     "cpm_es": es[i["id"]], "slack_weeks": ls[i["id"]] - es[i["id"]],
                     "delay_from_capacity": s - es[i["id"]], "within_horizon": f <= h_end})
    peak = {t: max(c.values(), default=0) for t, c in load.items()}
    return {"items": rows, "critical_path": crit, "cpm_weeks": end, "finish_week": max(finish.values()),
            "finish_date": str(ROADMAP_START + dt.timedelta(weeks=max(finish.values()))),
            "team_peak": peak, "team_capacity": dict(teams),
            "capacity_ok": all(peak[t] <= teams[t] for t in peak),
            "deps_ok": all(start[i["id"]] >= max((finish[d] for d in i["deps"]), default=0) for i in items),
            "late_items": [r["id"] for r in rows if not r["within_horizon"]]}


def kpis(root):
    d68 = load_json(os.path.join(root, *DAY68_JSON))
    d64 = load_json(os.path.join(root, "data", "ai_platform_data", "day_64", "internal_review_action_plan.json"))
    d60 = load_json(os.path.join(root, "data", "ai_platform_data", "day_60", "performance_benchmark_report.json"))
    ag = d68["final_system_validation"]["agreement"]
    perf = d68["final_system_validation"]["performance"]
    g04 = next(g for g in d68["final_system_validation"]["gates"] if g["id"] == "FV-04")
    a63 = ag["day63"]
    return [
        {"kpi": "Final AI = panel agreement", "baseline": f"{a63['v1_2_0']}/{a63['n']} = "
                                                        f"{a63['v1_2_0'] / a63['n']:.0%} (Day 63 test set)",
         "H1": "measured on pilot labels", "H2": ">= 80% (Wilson LB >= 70%)", "H3": ">= 85%"},
        {"kpi": "Labelled candidates with panel decisions", "baseline": f"{a63['n']} test + {ag['day56']['n']} "
                                                                       "calibration",
         "H1": ">= 50", "H2": ">= 200", "H3": ">= 2,000"},
        {"kpi": "Confidence calibration error (ECE)", "baseline": f"{d64['summary']['ece_points']} points (Day 64)",
         "H1": "<= 15 points", "H2": "<= 5 points", "H3": "<= 5 points, monitored"},
        {"kpi": "Group impact ratio (four-fifths rule)", "baseline": "not measurable (no group data)",
         "H1": "dashboard live", "H2": ">= 0.8, n >= 30 per group", "H3": ">= 0.8 per language"},
        {"kpi": "Warm p95 per candidate", "baseline": f"{perf['warm_v1_2_0']['p95_ms']} ms (Day 68)",
         "H1": "< 1 s", "H2": "< 1 s", "H3": "< 1 s at 100k / month"},
        {"kpi": "Machine-test score drift across runs", "baseline": f"{d60['summary']['max_mt_score_drift']} points "
                                                                    "(Day 60)",
         "H1": "0", "H2": "0", "H3": "0"},
        {"kpi": "Day modules green in CI", "baseline": f"{g04['result']} (Day 68 FV-04)",
         "H1": "69/69 natively", "H2": "every commit", "H3": "every commit + canary"},
        {"kpi": "Availability", "baseline": "not in production", "H1": "pilot 99.0%", "H2": "99.5%",
         "H3": "99.5% at 100k / month"},
    ]


def build_roadmap(root):
    d68 = load_json(os.path.join(root, *DAY68_JSON))
    d58 = load_json(os.path.join(root, "data", "ai_platform_data", "day_58", "ai_roadmap_innovation_proposal.json"))
    s = d68["summary"]
    sched = schedule(ROADMAP_ITEMS, TEAMS)
    refs = [{"item": i["id"], "source": r, "found": source_exists(root, r)} for i in ROADMAP_ITEMS
            for r in i["sources"]] + [{"item": "not built", "source": n["source"], "found": source_exists(root,
                                                                                                      n["source"])}
                                      for n in NOT_BUILT]
    cited = {r["source"] for r in refs}
    owned = [k for k in d68["release_ready_system"]["known_limitations"] if "roadmap" in k.get("owner", "").lower()]
    milestones = [m["id"] for m in d58["roadmap"]["schedule"]["milestones"]]
    deferred = {"M10"}
    cap100k = d58["roadmap"]["capacity"]["rows"][-1]
    return {
        "vision": VISION,
        "principles": ["human decision on every Hold and every integrity finding",
                       "no model counts before shadow mode and an adverse-impact audit (G-C)",
                       "the test set is never used to fit; claims carry their n and interval",
                       "inferred affect never feeds a score (G-A); biometrics only with consent (G-B)",
                       "every number in a report is read from an artefact"],
        "current_state": {"release": s["release"], "decision": f"{s['decision']} ({s['gates_passed']} gates)",
                          "bugs fixed in 1.2.0": s["bugs_fixed"], "Day 63 test set": s["day63_test_set"],
                          "Day 56 calibration cohort": s["day56_calibration_cohort"],
                          "modules validated": s["modules"], "warm p95 ms": s["warm_p95_ms"]["v1_2_0"],
                          "known limitations": ", ".join(s["known_limitations"])},
        "horizons": HORIZONS, "teams": TEAMS, "items": ROADMAP_ITEMS, "not_built": NOT_BUILT,
        "schedule": sched, "kpis": kpis(root), "model_evolution": STAGE_EVOLUTION,
        "risks": [{**r, "score": r["likelihood"] * r["impact"]} for r in sorted(
            RISKS, key=lambda r: -r["likelihood"] * r["impact"])],
        "gates": d58["innovation_proposal"]["gates"],
        "capacity_at_100k": {"reviewer_fte": cap100k["reviewer_fte"], "asr_gpus": cap100k["asr_gpus"],
                             "source": "Day 58 capacity model (planning assumptions)"},
        "coverage": {"sources": refs, "sources_found": sum(r["found"] for r in refs), "sources_total": len(refs),
                     "day68_limitations_owned": [k["id"] for k in owned],
                     "day68_limitations_covered": [k["id"] for k in owned if f"Day 68 {k['id']}" in cited],
                     "day58_milestones": milestones,
                     "day58_milestones_covered": [m for m in milestones if f"Day 58 {m}" in cited],
                     "day58_milestones_deferred": sorted(deferred)}}


# ---------------------------------------------------------------------------------------------------------------------
# 5) Build, checks and output
# ---------------------------------------------------------------------------------------------------------------------
def known_limitations(root, items=ROADMAP_ITEMS):
    d68 = load_json(os.path.join(root, *DAY68_JSON))
    return [{"id": k["id"], "what": k["what"], "why_not_fixed": k["why_not_fixed"],
             "roadmap_items": [i["id"] for i in items if f"Day 68 {k['id']}" in i["sources"]]}
            for k in d68["release_ready_system"]["known_limitations"]]


def build(root=None, smoke=True, verbose=True):
    t0 = time.perf_counter()
    root = root or find_root()
    say = (lambda m: print(f"[{time.perf_counter() - t0:5.1f}s] {m}", flush=True)) if verbose else (lambda m: None)
    out_path = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_69"), OUT_FILE)
    inv = Inventory(root, own_out=out_path)
    say(f"inventory: {len(inv.files)} files in blocks + {len(inv.excluded_dirs)} excluded folders")
    d62, repo = scan_repo(root)
    say(f"Day 62 scan: {len(repo.modules)} modules, {len(repo.edges)} dependency edges")
    results = resolve_results(root)
    portfolio = Portfolio(root, inv, d62, repo).build(results)
    say(f"portfolio: {portfolio['totals']['days_built']} days, {portfolio['totals']['report_pages']} report pages")
    roadmap = build_roadmap(root)
    say(f"roadmap: {len(roadmap['items'])} items, finish week {roadmap['schedule']['finish_week']}")
    d68 = load_json(os.path.join(root, *DAY68_JSON))
    main68 = repo.main_module(LAST_BUILT_DAY)
    closure = d62.build_graph(repo).closure(main68["id"]) | {main68["id"]}
    req = requirements(root, inv, {repo.by_id[n]["path"] for n in closure})
    qs = check_quickstart(root, inv)
    selection, sel_from = smoke_selection(root)
    smoke_res = None
    if smoke:
        say(f"smoke: copying code + data and running {len(selection)} self-tests in a temporary folder")
        smoke_res = run_smoke(root, inv, selection)
        say(f"smoke: {smoke_res['selftests_passed']}/{smoke_res['selftests_run']} self-tests, "
            f"{smoke_res['compiled']} modules compiled")
    package = {
        "name": PACKAGE_NAME, "release_status": {k: d68["summary"][k] for k in ("release", "decision",
                                                                                  "gates_passed")},
        "inventory": inv.summary(), "excluded_folders": inv.excluded_dirs, "findings": inv.findings,
        "files": [{k: f.get(k) for k in ("path", "day", "class", "include", "reason", "bytes", "deliverable")}
                  | ({"sha256_16": f["sha256"][:16]} if f.get("sha256") else {}) for f in inv.files],
        "layout": {"top_level": list(PACKAGES) + ["data", "docs", "tests", "main.py"] + list(GENERATED)
                   + ["requirements.txt", "MANIFEST.json"],
                   "rule": "repository layout kept as is (code by stage, data/<stage>_data/day_NN, docs/day_NN): later days load "
                           "earlier modules by relative path"},
        "requirements": req, "quickstart": qs, "known_limitations": known_limitations(root),
        "smoke": {"selection_from": sel_from, "selection": selection, **(smoke_res or {"skipped": True})},
    }
    built = {"schema": SPEC_ID, "version": VERSION, "as_of": AS_OF, "release": RELEASE,
             "generated_by": os.path.basename(__file__),
             "builds_on": {"day62": "/".join(DAY62), "day68": "/".join(DAY68_JSON)},
             "internship_portfolio": portfolio, "code_documentation_package": package, "ai_roadmap": roadmap}
    package["generated_docs"] = [{"path": n, "lines": fn(built).count("\n") + 1, "sha256_16": sha16_text(fn(built))}
                                 for n, fn in GENERATED.items()]
    package["readme"] = readme_md(built)
    package["requirements_txt"] = requirements_txt(req)
    built["checks"] = checks(root, built, inv)
    pt, rm = portfolio["totals"], roadmap
    built["summary"] = {
        "days_built": pt["days_built"], "reports": pt["reports"], "report_pages": pt["report_pages"],
        "report_figures": pt["report_figures"], "modules": pt["modules"], "code_lines": pt["code_lines"],
        "artefacts": pt["artefacts"], "results_resolved": f"{sum(r['ok'] for r in results)}/{len(results)}",
        "package_files": package["inventory"]["included"], "package_mb": package["inventory"]["included_mb"],
        "excluded_folders": len(inv.excluded_dirs),
        "smoke_selftests": f"{smoke_res['selftests_passed']}/{smoke_res['selftests_run']}" if smoke_res else "skipped",
        "roadmap_items": len(rm["items"]), "roadmap_finish": rm["schedule"]["finish_date"],
        "critical_path": " -> ".join(rm["schedule"]["critical_path"]),
        "sources_found": f"{rm['coverage']['sources_found']}/{rm['coverage']['sources_total']}",
        "checks_passed": f"{sum(c['ok'] for c in built['checks'])}/{len(built['checks'])}"}
    built["deliverables"] = {
        "complete_ai_internship_portfolio": "internship_portfolio section + PORTFOLIO.md (--package) + Word report",
        "code_documentation_package": "code_documentation_package section; --package DIR writes README.md, docs, "
                                      "requirements.txt and MANIFEST.json next to the code and data folders",
        "ai_roadmap_document": "ai_roadmap section + ROADMAP.md (--package) + Word report"}
    built["build_seconds"] = round(time.perf_counter() - t0, 1)
    order = ["schema", "version", "as_of", "release", "generated_by", "builds_on", "summary", "deliverables",
             "internship_portfolio", "code_documentation_package", "ai_roadmap", "checks", "build_seconds"]
    return {k: built[k] for k in order}, inv


def checks(root, b, inv):
    pf, pk, rm = b["internship_portfolio"], b["code_documentation_package"], b["ai_roadmap"]
    built_days = [d for d in pf["timeline"] if d["status"] == "built"]
    inc = inv.included()
    personal = [f["path"] for f in inc if f["path"].split("/")[0] == "Documents"
                or re.search(r"aadhar|offer letter|passport|photograph", f["path"], re.I)]
    junk = [f["path"] for f in inc if f["class"] in ("lock", "cache") or "__pycache__" in f["path"]]
    code = [f for f in inc if f["class"] == "code"]
    compile_fail = []
    for f in code:
        try:
            compile(open(f["src"], encoding="utf-8", errors="replace").read(), f["path"], "exec")
        except SyntaxError:
            compile_fail.append(f["path"])
    sm = pk["smoke"]
    req_pk = {r["import"] for r in pk["requirements"]["packages"]}
    sch = rm["schedule"]
    cov = rm["coverage"]
    det = determinism_probe(root)
    rows = [
        ("SUB-01", "Every built day (1-68) has a report and a portfolio entry with a title",
         sum(1 for d in built_days if d["report_file"] and d["title"]) == len(built_days) == LAST_BUILT_DAY,
         f"{sum(1 for d in built_days if d['report_file'] and d['title'])}/{len(built_days)} days"),
        ("SUB-02", "Every headline result resolves from its artefact (value + sha)",
         all(r["ok"] for r in pf["results"]), f"{sum(r['ok'] for r in pf['results'])}/{len(pf['results'])}"),
        ("SUB-03", "Privacy: no personal document is packaged", not personal, f"{len(personal)} personal files"),
        ("SUB-04", "No lock, cache or environment file is packaged", not junk, f"{len(junk)} junk files"),
        ("SUB-05", "Every packaged module compiles", not compile_fail,
         f"{len(code) - len(compile_fail)}/{len(code)} compile"),
        ("SUB-06", "Package smoke test: self-tests pass inside the copied package (away from the original root)",
         bool(sm.get("selftests_run")) and sm.get("selftests_passed") == sm.get("selftests_run"),
         f"{sm.get('selftests_passed', 0)}/{sm.get('selftests_run', 0)}" if not sm.get("skipped") else "skipped"),
        ("SUB-07", "README quick start: every script packaged and every flag declared",
         all(q["ok"] for q in pk["quickstart"]), f"{sum(q['ok'] for q in pk['quickstart'])}/{len(pk['quickstart'])}"),
        ("SUB-08", "requirements.txt lists every third-party import; release 1.2.0's packages are installed",
         all(re.search(rf"^{re.escape(r['package'])}\b", pk["requirements_txt"], re.M)
             for r in pk["requirements"]["packages"])
         and all(r["installed"] for r in pk["requirements"]["packages"] if r["release_path"] and r["kind"] == "required"),
         f"{len(req_pk)} packages; release needs "
         f"{sorted(r['package'] for r in pk['requirements']['packages'] if r['release_path'] and r['kind'] == 'required')}"
         f" (+ optional {sorted(r['package'] for r in pk['requirements']['packages'] if r['kind'] == 'optional')});"
         f" not installed here "
         f"{sorted(r['package'] for r in pk['requirements']['packages'] if not r['installed']) or 'none'}"),
        ("SUB-09", "Manifest round trip: clean copy verifies, a one-byte change is detected",
         sm.get("skipped") or (sm.get("manifest_clean_ok") and sm.get("tamper_detected")),
         "skipped" if sm.get("skipped") else f"clean {sm.get('manifest_clean_ok')}, tamper {sm.get('tamper_detected')}"),
        ("SUB-10", "Roadmap schedule: acyclic, dependencies respected, team capacity never exceeded",
         sch["deps_ok"] and sch["capacity_ok"], f"finish week {sch['finish_week']}, late {sch['late_items'] or 'none'}"),
        ("SUB-11", "Roadmap traceability: every source id exists; Day 68 limitations and Day 58 milestones covered",
         cov["sources_found"] == cov["sources_total"]
         and set(cov["day68_limitations_covered"]) == set(cov["day68_limitations_owned"])
         and set(cov["day58_milestones_covered"]) | set(cov["day58_milestones_deferred"]) == set(cov["day58_milestones"]),
         f"sources {cov['sources_found']}/{cov['sources_total']}, K {cov['day68_limitations_covered']}, "
         f"M {len(cov['day58_milestones_covered'])}+{len(cov['day58_milestones_deferred'])}/{len(cov['day58_milestones'])}"),
        ("SUB-12", "Deterministic: portfolio facts and roadmap identical on a second pass",
         det["same"], f"{det['a']} / {det['b']}"),
    ]
    return [{"id": i, "check": c, "ok": bool(ok), "result": r} for i, c, ok, r in rows]


def determinism_probe(root):
    def once():
        rs = resolve_results(root)
        rm = build_roadmap(root)
        return sha16_text(json.dumps([rs, rm], sort_keys=True, default=str))
    a, b = once(), once()
    return {"a": a, "b": b, "same": a == b}


def write_out(built):
    path = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_69"), OUT_FILE)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(built, f, indent=1, ensure_ascii=False)
    return path


def load_built():
    path = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_69"), OUT_FILE)
    if not os.path.isfile(path):
        raise SetupError(f"{OUT_FILE} not found: run the full build first")
    return load_json(path)


# ---------------------------------------------------------------------------------------------------------------------
# 6) Command line views
# ---------------------------------------------------------------------------------------------------------------------
def show_portfolio(b):
    pf = b["internship_portfolio"]
    t = pf["totals"]
    print(f"{PROFILE['name']} - {PROFILE['role']} - {PROFILE['org']}")
    print(f"{t['days_built']} days built, {t['modules']} modules, {t['code_lines']:,} lines, {t['artefacts']} artefacts, "
          f"{t['reports']} reports / {t['report_pages']} pages / {t['report_figures']} figures\n")
    for p in pf["phases"]:
        print(f"  {p['id']} {p['name']:<36} days {p['days'][0]:>2}-{p['days'][1]:<2}  modules {p['modules']:>2}  "
              f"lines {p['code_lines']:>6,}  pages {p['report_pages']:>3}")
    print("\nResults ledger")
    for r in pf["results"]:
        print(f"  {r['id']} Day {r['day']:>2} {r['area']:<22} {r['text']}")
    print("\nCompetency evidence (days with >= 2 signals in the delivered code)")
    for c in pf["competencies"]:
        print(f"  {c['id']} {c['name']:<34} {c['days_evidenced']:>2} days, first Day {c['first_day']}")


def show_day(b, day):
    d = next((x for x in b["internship_portfolio"]["timeline"] if x["day"] == day), None)
    if not d:
        raise SetupError(f"Day {day} is not in the portfolio (1-{TOTAL_DAYS})")
    print(f"Day {d['day']} - {d['title']}  [{d['phase']}, {d['status']}]")
    print(f"  folder   {d['folder']}")
    if d["report_file"]:
        print(f"  report   {d['report_file']}  {d['report_pages']} pages, {d['report_words']} words, "
              f"{d['figures']} figures, {d['tables']} tables, saved {d['saved']}")
    for m in d["modules"]:
        print(f"  module   {m['file']}  {m['lines']} lines, {m['classes']} classes, {m['functions']} functions"
              f"{', --selftest' if m['selftest'] else ''}")
    print(f"  data     {d['artefacts']} artefacts; supporting files {d['supporting_files']}")
    names = {c["id"]: c["name"] for c in b["internship_portfolio"]["competencies"]}
    print("  shows    " + (", ".join(names[c] for c in d["competencies"]) or "-"))


def show_inventory(b):
    pk = b["code_documentation_package"]
    inv = pk["inventory"]
    print(f"{inv['files_in_blocks']} files in the day blocks: {inv['included']} packaged ({inv['included_mb']} MB), "
          f"{inv['excluded_in_blocks']} excluded; code-only package {inv['code_only_files']} files "
          f"({inv['code_only_mb']} MB)")
    for k, v in inv["by_class"].items():
        print(f"  {k:<24} {v['files']:>4} files {v['bytes'] / 1e6:>8.1f} MB")
    print("\nExcluded folders")
    for d in pk["excluded_folders"]:
        n = "-" if d["files"] is None else d["files"]
        print(f"  {d['path']:<32} {d['class']:<14} files {n:>5}  {d['reason']}")
    f = pk["findings"]
    print("\nFindings")
    print(f"  root README stale: {f.get('root_readme', {}).get('stale')} "
          f"({f.get('root_readme', {}).get('paths_missing')}/{f.get('root_readme', {}).get('paths_referenced')} paths missing)")
    print(f"  root requirements.txt: {pk['requirements']['root_requirements_listed']} listed, used "
          f"{pk['requirements']['root_listed_and_used']}")
    fc = f["flat_copies"]
    print(f"  flat copies: {fc['duplicate']} identical, {len(fc['diverged'])} diverged, {len(fc['only_here'])} only there")
    print(f"  duplicates inside blocks: {f['duplicates_inside_blocks']['groups']} groups (kept)")


def show_roadmap(b):
    rm = b["ai_roadmap"]
    sch = {s["id"]: s for s in rm["schedule"]["items"]}
    print(rm["vision"] + "\n")
    for h in rm["horizons"]:
        print(f"{h['id']} {h['name']} (weeks {h['weeks'][0]}-{h['weeks'][1]})")
        for i in rm["items"]:
            if i["horizon"] == h["id"]:
                s = sch[i["id"]]
                bar = " " * (s["start"] // 2) + "#" * max(1, (s["end"] - s["start"]) // 2)
                print(f"  {i['id']} {i['title'][:54]:<54} {i['team']:<10} w{s['start']:>2}-{s['end']:<2} {bar}")
    print(f"\ncritical path: {' -> '.join(rm['schedule']['critical_path'])} ({rm['schedule']['cpm_weeks']} weeks)")
    print(f"finish: week {rm['schedule']['finish_week']} ({rm['schedule']['finish_date']})")
    print("\nKPIs")
    for k in rm["kpis"]:
        print(f"  {k['kpi']:<40} {k['baseline']:<36} H2 {k['H2']}")


def doctor(root=None):
    rows = []
    try:
        root = root or find_root()
        rows.append(("root", True, root))
    except SetupError as e:
        return [("root", False, str(e))]
    rows.append(("python >= 3.14", sys.version_info >= (3, 14), sys.version.split()[0]))
    for b in PACKAGES:
        rows.append((f"package '{b}'", os.path.isdir(os.path.join(root, b)), ""))
    ws = _layout().workspace_root()
    rows.append(("day folders with the reports (optional)", True, ws or "not found: reports and decks are skipped"))
    for name, parts in (("Day 62 scanner", DAY62), ("Day 68 report", DAY68_JSON)):
        rows.append((name, os.path.isfile(os.path.join(root, *parts)), "/".join(parts)))
    try:
        load_json(os.path.join(root, *DAY68_JSON))["summary"]["release"]
        rows.append(("Day 68 report readable", True, ""))
    except (OSError, ValueError, KeyError) as e:
        rows.append(("Day 68 report readable", False, str(e)[:80]))
    tmp = tempfile.gettempdir()
    rows.append(("temp folder writable", os.access(tmp, os.W_OK), tmp))
    free = shutil.disk_usage(tmp).free / 1e9
    rows.append(("free space for a package (> 1 GB)", free > 1, f"{free:.0f} GB"))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# 7) Self-tests
# ---------------------------------------------------------------------------------------------------------------------
def selftest(root=None):
    root = root or find_root()
    out = []

    def t(name, fn):
        try:
            fn()
            out.append((name, True, ""))
        except Exception as e:      # noqa: BLE001 - a self-test reports every failure
            out.append((name, False, f"{type(e).__name__}: {e}"[:140]))

    def classify():
        assert classify_block_file("x", "~$llo.docx", [])[1] is False
        assert classify_block_file("x", "Day 7.pdf", [])[0] == "task_brief"
        assert classify_block_file("x", "Emmanuvel Jose Day 12.docx", [])[0] == "report"
        assert classify_block_file("x", "a.py", ["__pycache__"])[0] == "cache"
        assert top_rule("ZecPath Ai Code 1 to 20 Days")[0] == "flat_copy" and top_rule("Documents")[0] == "personal"

    def paths():
        d = {"a": {"b x": [{"c": 3}]}, "rows": [{"g": 1, "e": 1}, {"g": 1, "e": 2}]}
        assert get_path(d, "a.b x[0].c") == 3 and get_path(d, "count:rows:g==e") == "1/2"

    def titles():
        assert title_from(["Day 10", "Experience Parsing & Relevance Engine"], 10) == \
            "Experience Parsing & Relevance Engine"
        assert title_from(["Day1- Zecpath Product and AI", "Overview"], 1) == "Zecpath Product and AI Overview"
        assert title_from(["Day 52 – Final Recommendation AI      ZecPath AI"], 52) == "Final Recommendation AI"

    def docx_reader():
        tmp = tempfile.mkdtemp(prefix="zecpath69_st_")
        try:
            p = os.path.join(tmp, "t.docx")
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("docProps/app.xml", "<Properties><Pages>7</Pages><Words>1200</Words></Properties>")
                z.writestr("word/document.xml", "<w:body><w:p><w:r><w:t>Day 9 – Skill Extraction Engine</w:t>"
                                                "</w:r></w:p><w:tbl></w:tbl><w:drawing/></w:body>")
            f = docx_facts(p, 9)
            assert (f["pages"], f["words"], f["tables"], f["figures"], f["title"]) == \
                (7, 1200, 1, 1, "Skill Extraction Engine")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def manifest():
        tmp = tempfile.mkdtemp(prefix="zecpath69_st_")
        try:
            os.makedirs(os.path.join(tmp, "a"))
            for n in ("a/x.json", "b.py"):
                with open(os.path.join(tmp, *n.split("/")), "w") as fh:
                    fh.write("{}" if n.endswith("json") else "print(1)\n")
            files = [{"path": "a/x.json"}, {"path": "b.py"}]
            with open(os.path.join(tmp, "MANIFEST.json"), "w") as fh:
                json.dump(build_manifest(tmp, files), fh)
            assert verify_package(tmp)["ok"]
            with open(os.path.join(tmp, "b.py"), "a") as fh:
                fh.write("#")
            v = verify_package(tmp)
            assert not v["ok"] and v["changed"] == ["b.py"]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def scheduler():
        items = [{"id": "A", "weeks": 2, "deps": [], "team": "T", "horizon": "H1"},
                 {"id": "B", "weeks": 3, "deps": ["A"], "team": "T", "horizon": "H1"},
                 {"id": "C", "weeks": 2, "deps": [], "team": "T", "horizon": "H1"}]
        s = schedule(items, {"T": 1})
        st = {r["id"]: (r["start"], r["end"]) for r in s["items"]}
        assert s["capacity_ok"] and s["deps_ok"] and s["critical_path"] == ["A", "B"] and s["finish_week"] == 7
        assert st["B"][0] >= st["A"][1]
        try:
            schedule([{"id": "X", "weeks": 1, "deps": ["Y"], "team": "T", "horizon": "H1"},
                      {"id": "Y", "weeks": 1, "deps": ["X"], "team": "T", "horizon": "H1"}], {"T": 1})
            raise AssertionError("cycle not detected")
        except ValueError:
            pass

    def roadmap_sources():
        assert source_exists(root, "Day 68 K-01") and source_exists(root, "Day 58 M1")
        assert not source_exists(root, "Day 58 M99") and not source_exists(root, "Day 99 X")
        assert not source_exists(root, "Day 58 M1x")

    def results():
        rs = resolve_results(root)
        assert all(r["ok"] for r in rs), [r["id"] for r in rs if not r["ok"]]

    def readme_paths():
        inv = Inventory(root)
        rows = check_quickstart(root, inv)
        assert all(r["ok"] for r in rows), [r["command"] for r in rows if not r["ok"]]

    for name, fn in (("file classification rules", classify), ("JSON paths and counts", paths),
                     ("report titles", titles), ("docx reader", docx_reader), ("manifest tamper detection", manifest),
                     ("roadmap scheduler (CPM, capacity, cycle)", scheduler), ("roadmap source lookup", roadmap_sources),
                     ("results ledger resolves", results), ("README quick start valid", readme_paths)):
        t(name, fn)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 69 - final documentation submission (portfolio, package, roadmap)")
    ap.add_argument("--no-smoke", action="store_true", help="skip the packaged-copy smoke test")
    ap.add_argument("--portfolio", action="store_true", help="phases, results ledger, competencies")
    ap.add_argument("--day", type=int, help="one day's portfolio page")
    ap.add_argument("--inventory", action="store_true", help="file classes, exclusions and findings")
    ap.add_argument("--package", metavar="DIR", help="write the submission package to DIR")
    ap.add_argument("--zip", action="store_true", help="with --package: also write DIR.zip")
    ap.add_argument("--code-only", action="store_true", help="with --package: code, data and docs only")
    ap.add_argument("--verify-package", metavar="DIR", help="check DIR against its MANIFEST.json")
    ap.add_argument("--readme", action="store_true", help="print the generated README.md")
    ap.add_argument("--roadmap", action="store_true", help="roadmap schedule, critical path and KPIs")
    ap.add_argument("--doctor", action="store_true", help="environment and layout checks")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.selftest:
            res = selftest()
            for name, ok, note in res:
                print(f"  {'PASS' if ok else 'FAIL'}  {name}  {note}")
            print(f"{sum(r[1] for r in res)}/{len(res)} self-tests passed")
            return 0 if all(r[1] for r in res) else 1
        if a.doctor:
            rows = doctor()
            for name, ok, note in rows:
                print(f"  {'ok ' if ok else 'BAD'}  {name:<36} {note}")
            return 0 if all(r[1] for r in rows) else 1
        if a.verify_package:
            v = verify_package(a.verify_package)
            print(f"{v['files']} files: changed {len(v['changed'])}, missing {len(v['missing'])}, "
                  f"unlisted {len(v['unlisted'])}, manifest sealed {v['manifest_sealed']} -> {'OK' if v['ok'] else 'FAIL'}")
            for p in v["changed"][:20] + v["missing"][:20]:
                print("   ", p)
            return 0 if v["ok"] else 1
        if a.package:
            root = find_root()
            built = load_built()
            inv = Inventory(root, own_out=None)
            res = write_package(root, built, inv, a.package, code_only=a.code_only, make_zip=a.zip)
            print(f"package written: {res['dest']}  {res['files']} files, {res['mb']} MB, {res['seconds']} s")
            print(f"verify: {'OK' if res['verify']['ok'] else 'FAIL'}" + (f"; zip {res['zip']}" if res.get("zip") else ""))
            return 0 if res["verify"]["ok"] else 1
        if a.portfolio or a.day or a.inventory or a.readme or a.roadmap:
            b = load_built()
            if a.portfolio:
                show_portfolio(b)
            if a.day:
                show_day(b, a.day)
            if a.inventory:
                show_inventory(b)
            if a.readme:
                print(b["code_documentation_package"]["readme"])
            if a.roadmap:
                show_roadmap(b)
            return 0
        built, _ = build(smoke=not a.no_smoke)
        path = write_out(built)
        for c in built["checks"]:
            print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['id']} {c['check']}  ({c['result']})")
        print(f"wrote {path} in {built['build_seconds']} s - checks {built['summary']['checks_passed']}")
        return 0 if all(c["ok"] for c in built["checks"]) else 1
    except SetupError as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
