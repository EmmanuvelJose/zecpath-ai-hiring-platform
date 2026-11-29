"""
Day 62 - Documentation Master File
==================================
Zecpath AI Recruitment Platform. Days 4-61 left 64 Python modules and 69 JSON artefacts: resume parsing,
ATS scoring, voice screening, HR and technical interviews, behaviour and integrity checks, machine tests, cross-round
aggregation, final recommendation, governance, an API gateway, performance tuning and observability. Day 62 compiles
them into one technical handbook that is generated from the code itself and checked against it, so the documentation
cannot silently drift away from what the system does.

Nothing upstream is edited or imported. Every module is read with `ast` (never executed) and every artefact with
`json`. The only place where upstream code runs is the quick-start check (--smoke, also part of the full build),
which starts the documented onboarding commands in subprocesses with a time limit and records what they print.

One file covers the three Day 62 deliverables:

  1) Zecpath AI Technical Handbook    -> module catalogue (purpose, usage, CLI flags, classes, functions, constants,
       docstring coverage), API reference (gateway services, endpoints, schemas, error codes, events, clients),
       scoring logic reference (constants read from Days 13/26/37/47/49/50/51/52/54 plus ReferenceScorer, the
       documented formulas as code, which must reproduce the recorded Day 51 fits and Day 52/54 decisions), data
       models (tables, keys, entities, JSON schemas, artefact registry), glossary, and CLAIMS: every number the
       handbook states, checked against the source on every build
  2) System architecture documentation -> 7 layers, runtime services, dependency graph (load-by-path code edges and
       artefact data edges), build order, critical path, change impact, candidate workflow, request pipeline,
       deployment topology and capacity; setup and deployment guide (environment, layout, environment variables,
       ports, rebuild order, deployment profiles, release manifest, doctor checks)
  3) Developer onboarding guide        -> 4-week learning path with reading time per module, verified quick-start
       commands, conventions measured on the code, "where do I change X" map, known issues with fixes, new-module
       checklist and template, FAQ

Usage
-----
  python zecpath_handbook_builder.py                    # full build -> zecpath_technical_handbook.json (~15 s)
  python zecpath_handbook_builder.py --no-smoke         # same without running the quick-start commands (~5 s)
  python zecpath_handbook_builder.py --module 52        # one module page: purpose, usage, API, dependencies, users
  python zecpath_handbook_builder.py --impact 51        # what to re-run and re-check after changing Day 51
  python zecpath_handbook_builder.py --find WEIGHT_PROFILES   # where a class / function / constant is defined
  python zecpath_handbook_builder.py --score T04        # reference scoring model step by step vs the recorded decision
  python zecpath_handbook_builder.py --doctor           # setup check: Python, layout, dependencies, artefacts, renames
  python zecpath_handbook_builder.py --verify           # documentation claims + release manifest vs the current code
  python zecpath_handbook_builder.py --smoke            # run the onboarding quick-start commands
  python zecpath_handbook_builder.py --export DIR       # write the handbook as Markdown pages (docs-as-code site)
  python zecpath_handbook_builder.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error. Pure standard library.
"""
import argparse
import ast
import collections
import difflib
import hashlib
import heapq
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time

VERSION = "1.0.0"
SPEC_ID = "zecpath/technical-handbook/1.0"
OUT_FILE = "zecpath_technical_handbook.json"
AS_OF = "2026-10-22"
RELEASE = "zecpath-ai 1.1.0-stable"
BLOCKS = ("1 to 20 Days", "21 to 40 Days", "41 to 60 Days", "61 to 70 Days")     # where the days were delivered
PACKAGES = ("parsers", "ats_engine", "screening_ai", "interview_ai", "scoring", "ai_platform", "utils")
SKIP_DIRS = {"__pycache__", "files", "figures", ".idea", "venv"}
DAY_DIR = re.compile(r"^(?:Day ?)?(\d{1,2})$")
MIN_PYTHON = (3, 14)
READ_LOC_PER_HOUR = 600            # skim-reading pace used for the onboarding time budget
SMOKE_TIMEOUT_S = 120
ENV_NAME = re.compile(r"^(?:ZECPATH|ZP)[A-Z0-9]*_[A-Z0-9_]+$")
SRC = {      # artefacts the handbook reads (relative to the project root)
    "day51": ("data", "scoring_data", "day_51", "unified_candidate_scores.json"),
    "day52": ("data", "scoring_data", "day_52", "candidate_decisions.json"),
    "day54": ("data", "scoring_data", "day_54", "optimization_refinement_report.json"),
    "day57": ("data", "ai_platform_data", "day_57", "debugging_stabilization_report.json"),
    "day59": ("data", "ai_platform_data", "day_59", "ai_api_integration_spec.json"),
    "day60": ("data", "ai_platform_data", "day_60", "performance_benchmark_report.json"),
    "day61": ("data", "ai_platform_data", "day_61", "ai_observability_spec.json"),
}


class SetupError(RuntimeError):
    pass


def find_root(start=None):
    here = os.path.dirname(os.path.abspath(__file__))
    for c in ([start] if start else []) + [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)),
                                           os.getcwd()]:
        if c and os.path.isfile(os.path.join(c, "utils", "layout.py")) and os.path.isdir(os.path.join(c, "data")):
            return c
    raise SetupError("project root not found: expected utils/layout.py and data/ (the zecpath-ai-hiring-platform folder)")


def sha16(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def rel(root, path):
    return os.path.relpath(path, root).replace(os.sep, "/")


def mean(xs):
    return sum(xs) / len(xs) if xs else None

_THIS_FILE = os.path.abspath(__file__)
_LAYOUT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils", "layout.py")


def _layout():
    """utils/layout.py of this repository: the day of every file and the path it had in the day folders."""
    if "zecpath_layout" not in sys.modules:
        spec = importlib.util.spec_from_file_location("zecpath_layout", _LAYOUT_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["zecpath_layout"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["zecpath_layout"]


# ---------------------------------------------------------------------------------------------------------------------
# 1) Repository scanner: every module read with ast, every artefact with json (nothing is executed)
# ---------------------------------------------------------------------------------------------------------------------
def day_folders(root):
    """(block, folder, day) for every day folder the work was delivered in, in day order. 61-70 folders were named
    '61', earlier 'Day 8'. The files of a folder are found through utils/layout.py (files_in)."""
    return [(BLOCKS[min((d - 1) // 20, 3)], str(d) if d >= 61 else f"Day {d}", d) for d in range(1, 71)]


def files_in(root, block, folder, ext):
    """The files of one day folder at their places in this repository, in the order os.walk listed them in the day
    folder (files before sub-folders, both sorted; SKIP_DIRS skipped)."""
    base, hits = f"{block}/{folder}/", []
    for _, legacy, path in _layout().files():
        if not legacy or not legacy.startswith(base):
            continue
        parts = legacy[len(base):].split("/")
        if any(p in SKIP_DIRS for p in parts[:-1]) or not parts[-1].endswith(ext) or parts[-1].startswith("~$"):
            continue
        hits.append((tuple((1, p) for p in parts[:-1]) + ((0, parts[-1]),), os.path.join(root, *path.split("/"))))
    for _, p in sorted(hits):
        yield p


def title_of(doc):
    for line in (doc or "").splitlines():
        s = line.strip().strip("=").strip()
        if s:
            return s
    return ""


def summary_of(doc, limit=360):
    paras, cur = [], []
    for line in (doc or "").splitlines() + [""]:
        s = line.strip()
        if not s or set(s) <= set("=-~"):
            if cur:
                paras.append(" ".join(cur))
                cur = []
            continue
        cur.append(s)
    body = paras[1] if len(paras) > 1 else (paras[0] if paras else "")
    return body if len(body) <= limit else body[:limit - 3].rstrip() + "..."


USAGE_RE = re.compile(r"^\s*python3?\s+([\w.\-]+\.py)\b(.*)$")


def usage_of(doc):
    out = []
    for line in (doc or "").splitlines():
        m = USAGE_RE.match(line)
        if m:
            args, _, note = m.group(2).partition("  #")
            out.append({"command": f"python {m.group(1)}{args.rstrip()}", "note": note.strip(" #")})
    return out


def flat_strings(node):
    """A string constant, or os.path.join("File 1", "x.py") flattened to 'File 1/x.py'; None otherwise."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Call) and ast.unparse(node.func) in ("os.path.join", "join"):
        parts = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        return "/".join(parts) if len(parts) == len(node.args) else None
    return None


def repo_ref(parts):
    """A tuple that names a file at its place in this repository - ("interview_ai", "x.py"),
    ("data", "interview_ai_data", "day_47", "y.json"), (os.path.join("data", "interview_ai_data", "day_35"),
    "z.json", ...) - as the day-folder reference of that file."""
    for i, p in enumerate(parts):
        if not p:
            continue
        if p in PACKAGES or re.match(r"^data/\w+_data/day_\d\d$", p):
            base, rest = p, parts[i + 1:]
        elif (p == "data" and i + 2 < len(parts) and parts[i + 1] and parts[i + 2]
              and re.match(r"^\w+_data$", parts[i + 1]) and re.match(r"^day_\d\d$", parts[i + 2])):
            base, rest = f"data/{parts[i + 1]}/{parts[i + 2]}", parts[i + 3:]
        else:
            continue
        file = rest[0] if rest and rest[0] and rest[0].endswith((".py", ".json")) else None
        legacy = _layout().legacy_path(f"{base}/{file}") if file else None
        if legacy:
            block, folder, name = legacy.split("/", 2)
            return {"block": block, "folder": folder, "file": name}
        return None
    return None


def path_refs(tree):
    """Load-by-path references: string tuples that name a day folder and a file, e.g.
    ("41 to 60 Days", "Day 60", "x.py"), ("Day 35", "y.json", ...),
    ("Day 20", os.path.join("File 1", "z.py")), or the same file at its place in this repository (repo_ref)."""
    refs = []
    for n in ast.walk(tree):
        if not isinstance(n, (ast.Tuple, ast.List)):
            continue
        parts = [flat_strings(e) for e in n.elts]
        for i, p in enumerate(parts):
            block = parts[i - 1] if i and parts[i - 1] in BLOCKS else None
            if not p or not (re.match(r"^Day ?\d{1,2}$", p) or (block and DAY_DIR.match(p))):
                continue
            file = next((q for q in parts[i + 1:] if q and q.endswith((".py", ".json"))), None)
            refs.append({"block": block, "folder": p, "file": file, "line": n.lineno})
            break
        else:
            ref = repo_ref(parts)
            if ref:
                refs.append(dict(ref, line=n.lineno))
    return refs


def partial_literal(node):
    """ast.literal_eval that degrades gracefully: f-strings, lambdas and names become short '<...>' markers."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            key = partial_literal(k) if k is not None else "**"
            out[key if isinstance(key, (str, int, float, bool, tuple)) else repr(key)] = partial_literal(v)
        return out
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [partial_literal(e) for e in node.elts]
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{" + ast.unparse(v.value) + "}"
                       for v in node.values)
    if isinstance(node, ast.Lambda):
        return "<lambda>"
    return "<" + ast.unparse(node)[:60] + ">"


def kind_of(node):
    if isinstance(node, ast.Dict):
        return "dict", len(node.keys)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return "list", len(node.elts)
    if isinstance(node, ast.Constant):
        return type(node.value).__name__, None
    if isinstance(node, ast.Call):
        return "call", None
    return "expr", None


def is_const_name(name):
    return bool(re.match(r"^_?[A-Z][A-Z0-9_]*$", name)) and len(name.strip("_")) > 1


def doc1(node):
    return title_of(ast.get_docstring(node) or "")[:110]


def scan_module(root, path, block, folder, day, folder_stems, project_stems=frozenset()):
    src = open(path, encoding="utf-8", errors="replace").read()
    tree = ast.parse(src)
    doc = ast.get_docstring(tree) or ""
    classes, functions, consts = [], [], {}
    public = documented = 0
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            methods = [m for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            classes.append({"name": n.name, "bases": [ast.unparse(b) for b in n.bases], "doc": doc1(n),
                            "methods": [m.name for m in methods], "line": n.lineno})
            if not n.name.startswith("_"):
                public += 1
                documented += ast.get_docstring(n) is not None
                for m in methods:
                    if not m.name.startswith("_"):
                        public += 1
                        documented += ast.get_docstring(m) is not None
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({"name": n.name, "args": [a.arg for a in n.args.args], "doc": doc1(n),
                              "line": n.lineno})
            if not n.name.startswith("_"):
                public += 1
                documented += ast.get_docstring(n) is not None
        elif isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, ast.Name) and is_const_name(t.id):
                    consts[t.id] = (n.lineno, n.value)
    # imports: stdlib / third party (required or optional) / sibling modules / other days' modules via sys.path
    guarded = {id(x) for t in ast.walk(tree) if isinstance(t, ast.Try) for s in t.body for x in ast.walk(s)}
    std, third, optional, local, project = set(), set(), set(), set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names = [a.name.split(".")[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            names = [n.module.split(".")[0]]
        else:
            continue
        for name in names:
            if name in folder_stems:
                local.add(name)
            elif name in sys.stdlib_module_names or name == "__future__":
                std.add(name)
            elif name in project_stems:
                project.add(name)
            else:
                (optional if id(n) in guarded else third).add(name)
    flags = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument":
            opts = [a.value for a in n.args if isinstance(a, ast.Constant) and str(a.value).startswith("--")]
            if opts:
                kw = {k.arg: k.value for k in n.keywords}
                h = kw.get("help")
                flags[opts[0]] = {"flag": opts[0], "line": n.lineno,
                                  "help": str(h.value)[:100] if isinstance(h, ast.Constant) else ""}
    usage = usage_of(doc)
    for u in usage:
        for f in re.findall(r"(?<![\w-])--[a-z][\w-]*", u["command"]):
            flags.setdefault(f, {"flag": f, "line": None, "help": u["note"][:100]})
    env, ports = set(), {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and ENV_NAME.match(n.value):
            env.add(n.value)
        if isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if isinstance(k, ast.Constant) and k.value == "port" and isinstance(v, ast.Constant):
                    ports[v.value] = "default"
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args \
                and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--port":
            for k in n.keywords:
                if k.arg == "default" and isinstance(k.value, ast.Constant) and isinstance(k.value.value, int):
                    ports[k.value.value] = "default"
    for u in usage:
        for p in re.findall(r"--port (\d{2,5})", u["command"]):
            ports.setdefault(int(p), "usage example")
    meta = {k: consts[k][1].value for k in ("VERSION", "SPEC_ID", "SCHEMA_ID", "OUT_FILE", "MODEL_VERSION", "AS_OF",
                                             "RELEASE") if k in consts and isinstance(consts[k][1], ast.Constant)}
    lines = src.splitlines()
    py = re.search(r"Requires Python (3\.\d+)", src)
    mod = {
        "id": f"{day}:{os.path.splitext(os.path.basename(path))[0]}", "day": day, "block": block,
        "folder": folder, "path": rel(root, path), "file": os.path.basename(path), "sha256_16": sha16(path),
        "bytes": os.path.getsize(path), "lines": len(lines),
        "code_lines": sum(1 for x in lines if x.strip() and not x.strip().startswith("#")),
        "title": title_of(doc)[:140] or f"{os.path.basename(path)} (no module docstring)",
        "summary": summary_of(doc), "has_docstring": bool(doc.strip()),
        "usage": usage, "cli_flags": sorted(flags.values(), key=lambda f: f["flag"]),
        "classes": classes, "functions": functions,
        "constants": [{"name": k, "line": v[0], "kind": kind_of(v[1])[0], "size": kind_of(v[1])[1]}
                      for k, v in sorted(consts.items(), key=lambda kv: kv[1][0])],
        "meta": meta, "imports": {"stdlib": sorted(std), "third_party": sorted(third),
                                  "optional": sorted(optional), "local": sorted(local), "project": sorted(project)},
        "env_vars": sorted(env), "ports": [{"port": p, "source": s} for p, s in sorted(ports.items())],
        "python_required": py.group(1) if py else None,
        "has_selftest": "--selftest" in flags or any(f["name"] in ("selftest", "run_selftest") for f in functions),
        "doc_coverage": {"public": public, "documented": documented,
                         "share": round(documented / public, 3) if public else 1.0},
        "exit_codes_documented": "Exit codes" in doc,
        "path_refs": path_refs(tree),
    }
    return mod, tree, consts


def json_meta(root, path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        return {"path": rel(root, path), "error": f"{type(e).__name__}: {e}"[:160]}, None
    top = d if isinstance(d, dict) else {}
    sid = top.get("schema") if isinstance(top.get("schema"), str) else top.get("$id")
    is_schema = path.endswith("_schema.json") or "$schema" in top or ("properties" in top and "type" in top)
    return {"path": rel(root, path), "file": os.path.basename(path), "bytes": os.path.getsize(path),
            "sha256_16": sha16(path), "schema_id": sid, "version": top.get("version"),
            "title": str(top.get("title") or "")[:120], "top_keys": len(top), "is_json_schema": is_schema}, d


class Repo:
    """The scanned project: modules, artefacts, resolved dependencies and the parsed trees (kept out of the JSON)."""

    def __init__(self, root):
        self.root = root
        self.folders = day_folders(root)
        self.modules, self.trees, self.consts, self.artefacts, self.data = [], {}, {}, [], {}
        self.parse_errors = []
        self.layout = _layout()
        me = os.path.abspath(__file__)          # the handbook documents Days 4-61, not this builder or its output
        own = {me, os.path.join(self.layout.data_dir(62) if me == _THIS_FILE else os.path.dirname(me), OUT_FILE)}
        found = {(b, f, d): [p for p in files_in(root, b, f, ".py") if os.path.abspath(p) not in own]
                 for b, f, d in self.folders}
        project = {os.path.splitext(os.path.basename(p))[0] for ps in found.values() for p in ps}
        for (block, folder, day), pys in found.items():
            stems = {os.path.splitext(os.path.basename(p))[0] for p in pys}
            for p in pys:
                try:
                    mod, tree, consts = scan_module(root, p, block, folder, day, stems, project - stems)
                except SyntaxError as e:
                    self.parse_errors.append({"path": rel(root, p), "error": str(e)[:160]})
                    continue
                self.modules.append(mod)
                self.trees[mod["id"]] = tree
                self.consts[mod["id"]] = consts
            for p in files_in(root, block, folder, ".json"):
                if os.path.abspath(p) in own:
                    continue
                meta, d = json_meta(root, p)
                meta["day"] = day
                self.artefacts.append(meta)
                self.data[meta["path"]] = d
        self.by_id = {m["id"]: m for m in self.modules}
        self.by_path = {m["path"]: m for m in self.modules}
        self.art_by_path = {a["path"]: a for a in self.artefacts}
        self._resolve()

    # -- dependency resolution ---------------------------------------------------------------------------------------
    def folder_of(self, path):
        """The day folder a repository file was delivered in ('41 to 60 Days/Day 47'), so a module and the artefacts
        it writes still share a folder; a file added in this repository is its own folder."""
        return (self.layout.legacy_path(path) or path).rsplit("/", 1)[0]

    def folder_path(self, block, folder):
        day = int(DAY_DIR.match(folder).group(1))
        for b, f, d in self.folders:
            if d == day and (block is None or b == block):
                return f"{b}/{f}"
        return None

    def _resolve(self):
        self.edges, self.missing = [], []
        producers = {}
        for a in self.artefacts:
            folder = self.folder_of(a["path"])
            mods = [m for m in self.modules if self.folder_of(m["path"]) == folder]
            prod = [m for m in mods if m["meta"].get("OUT_FILE") == a["file"]]
            if not prod:
                prod = [m for m in mods if a["file"] in open(os.path.join(self.root, m["path"]), encoding="utf-8",
                                                             errors="replace").read()]
            if not prod and len(mods) == 1:
                prod = mods
            producers[a["path"]] = prod[0]["id"] if len(prod) == 1 else None
            a["producer"] = producers[a["path"]]
        for m in self.modules:
            seen = set()
            folder = m["path"].rsplit("/", 1)[0]
            for name in m["imports"]["local"]:
                tgt = f"{folder}/{name}.py"
                if tgt in self.by_path and tgt != m["path"]:
                    seen.add((self.by_path[tgt]["id"], "code", f"import {name}"))
            for name in m["imports"]["project"]:        # another day's module imported after a sys.path insert
                hits = [x for x in self.modules if x["file"] == f"{name}.py"]
                if len(hits) == 1:
                    seen.add((hits[0]["id"], "code", f"import {name} (sys.path)"))
            for r in m["path_refs"]:
                base = self.folder_path(r["block"], r["folder"])
                if base is None:
                    continue
                if r["file"] is None:
                    mods = [x for x in self.modules if self.folder_of(x["path"]) == base]
                    if len(mods) == 1 and mods[0]["path"] != m["path"]:
                        seen.add((mods[0]["id"], "code", f"folder {r['folder']}"))
                    continue
                legacy_tgt = f"{base}/{r['file']}"
                tgt = self.layout.repo_path(legacy_tgt) or legacy_tgt
                if tgt == m["path"]:
                    continue
                if tgt in self.by_path:
                    seen.add((self.by_path[tgt]["id"], "code", r["file"]))
                elif tgt in self.art_by_path:
                    seen.add((tgt, "data", r["file"]))
                else:
                    self.missing.append(self.explain_missing(m, legacy_tgt, r["line"]))
            for tgt, kind, via in sorted(seen):
                self.edges.append({"from": m["id"], "to": tgt, "kind": kind, "via": via})
        for e in self.edges:            # a data edge points at the artefact; the graph also needs its producer
            e["to_module"] = e["to"] if e["kind"] == "code" else producers.get(e["to"])
        self.consumers = collections.defaultdict(set)
        for e in self.edges:
            if e["kind"] == "data":
                self.consumers[e["to"]].add(e["from"])
        for a in self.artefacts:
            a["consumers"] = sorted(self.consumers.get(a["path"], ()))

    def explain_missing(self, mod, tgt, line):
        """A referenced file that is not there: look for a renamed artefact (same folder, similar name)."""
        folder, name = tgt.rsplit("/", 1)
        here = [a for a in self.artefacts if self.folder_of(a["path"]) == folder]
        best = max(here, key=lambda a: difflib.SequenceMatcher(None, a["file"], name).ratio(), default=None)
        ratio = difflib.SequenceMatcher(None, best["file"], name).ratio() if best else 0.0
        writer = [m["id"] for m in self.modules if m["meta"].get("OUT_FILE") == name
                  and self.folder_of(m["path"]) == folder]
        renamed = best["path"] if best and ratio >= 0.6 else None
        return {"module": mod["id"], "line": line, "expected": tgt, "renamed_to": renamed,
                "renamed_schema": self.art_by_path[renamed]["schema_id"] if renamed else None,
                "written_by": writer[0] if writer else None}

    # -- lookups -----------------------------------------------------------------------------------------------------
    def day_modules(self, day):
        return [m for m in self.modules if m["day"] == day]

    def main_module(self, day):
        mods = self.day_modules(day)
        return max(mods, key=lambda m: m["bytes"]) if mods else None

    def symbol(self, day, name):
        """(module id, kind, line) of a class / function / constant / Class.method defined in a day's modules."""
        cls, _, meth = name.partition(".")
        for m in self.day_modules(day):
            for c in m["classes"]:
                if c["name"] == cls:
                    if not meth:
                        return m["id"], "class", c["line"]
                    if meth in c["methods"]:
                        return m["id"], "method", c["line"]
            for f in m["functions"]:
                if f["name"] == name:
                    return m["id"], "function", f["line"]
            if name in self.consts[m["id"]]:
                return m["id"], "constant", self.consts[m["id"]][name][0]
        return None

    def literal(self, day, name):
        for m in self.day_modules(day):
            if name in self.consts[m["id"]]:
                return partial_literal(self.consts[m["id"]][name][1])
        raise KeyError(f"Day {day}: constant {name} not found")

    def call_kwargs(self, day, func):
        """{first positional arg: keyword args} for every call to `func` in a day's modules (e.g. WeightConfig)."""
        out = {}
        for m in self.day_modules(day):
            for n in ast.walk(self.trees[m["id"]]):
                if isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[-1] == func and n.args \
                        and isinstance(n.args[0], ast.Constant):
                    out[n.args[0].value] = {k.arg: partial_literal(k.value) for k in n.keywords}
        return out

    def json(self, key):
        path = "/".join(SRC[key])
        if path not in self.data or self.data[path] is None:
            raise SetupError(f"{key}: {path} not found or unreadable")
        return self.data[path]


# ---------------------------------------------------------------------------------------------------------------------
# 2) Architecture: layers, dependency graph, build order, critical path, change impact
# ---------------------------------------------------------------------------------------------------------------------
LAYERS = [
    {"id": "L1", "name": "Resume & job intelligence", "days": (1, 12),
     "role": "resume / JD parsing, section classification, skills, experience, education, semantic matching"},
    {"id": "L2", "name": "ATS scoring & ranking", "days": (13, 20),
     "role": "configurable ATS score, ranking and shortlisting, fairness normalisation, ATS API and tests"},
    {"id": "L3", "name": "AI voice screening", "days": (21, 32),
     "role": "eligibility, question sets, transcripts, cleaning, answer understanding, screening score, reports"},
    {"id": "L4", "name": "HR interview AI", "days": (33, 45),
     "role": "interview flow, follow-ups, communication / confidence, HR score, summaries, unified HR module"},
    {"id": "L5", "name": "Technical assessment", "days": (46, 50),
     "role": "technical interview, answer scoring, behaviour (context only), integrity, machine test"},
    {"id": "L6", "name": "Decision intelligence", "days": (51, 54),
     "role": "cross-round aggregation, final recommendation, hiring reports, threshold optimisation"},
    {"id": "L7", "name": "Platform & operations", "days": (55, 70),
     "role": "governance and security, system tests, stabilisation, roadmap, API gateway, performance, observability"},
]


def layer_of(day):
    return next(layer["id"] for layer in LAYERS if layer["days"][0] <= day <= layer["days"][1])


class Graph:
    """Directed graph: an edge a -> b means 'a needs b' (loads its code or reads its artefact)."""

    def __init__(self, nodes, edges):
        self.nodes = list(nodes)
        self.out = {n: set() for n in self.nodes}
        self.inc = {n: set() for n in self.nodes}
        for a, b in edges:
            if a in self.out and b in self.out and a != b:
                self.out[a].add(b)
                self.inc[b].add(a)

    def order(self, key):
        """Dependencies first (Kahn); ties broken by key. Shorter than nodes if there is a cycle."""
        need = {n: len(self.out[n]) for n in self.nodes}
        ready = [(key(n), n) for n in self.nodes if need[n] == 0]
        heapq.heapify(ready)
        done = []
        while ready:
            _, n = heapq.heappop(ready)
            done.append(n)
            for m in self.inc[n]:
                need[m] -= 1
                if need[m] == 0:
                    heapq.heappush(ready, (key(m), m))
        return done

    def closure(self, n, reverse=False):
        nxt = self.inc if reverse else self.out
        seen, stack = set(), [n]
        while stack:
            for m in nxt[stack.pop()]:
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        return seen

    def longest_chain(self, target, key):
        """The longest load chain that ends in target's dependencies (target first)."""
        depth, nxt = {}, {}
        for n in self.order(key):
            best = max(self.out[n], key=lambda d: (depth[d], key(d)), default=None)
            depth[n] = 1 + (depth[best] if best else 0)
            nxt[n] = best
        chain, n = [], target
        while n:
            chain.append(n)
            n = nxt.get(n)
        return chain


def build_graph(repo, kinds=("code", "data")):
    edges = [(e["from"], e["to_module"]) for e in repo.edges if e["kind"] in kinds and e["to_module"]]
    return Graph([m["id"] for m in repo.modules], edges)


def day_key(repo):
    return lambda n: (repo.by_id[n]["day"], n)


WORKFLOW = [   # candidate journey: stage, API, implementing symbols (day, symbol) - every symbol is checked
    {"stage": "Apply and upload resume", "api": "RP-1 POST /v1/resumes (async, 202 + job)",
     "refs": [(57, "ResumeIntake"), (59, "Gateway")]},
    {"stage": "Parse resume", "api": "resume.process job",
     "refs": [(8, "ResumeSectionClassifier"), (9, "SkillExtractionEngine"), (10, "parse_experience"),
              (11, "build_academic_profile"), (46, "experience_band")]},
    {"stage": "ATS match", "api": "ATS-1 POST /v1/ats/scores",
     "refs": [(13, "ATSScoringEngine"), (15, "mask_personal_attributes"), (51, "ats_round")]},
    {"stage": "AI voice screening", "api": "SCR-1 / SCR-2 (real time)",
     "refs": [(23, "VoiceTranscript"), (24, "clean_text"), (25, "AnswerUnderstandingEngine"), (26, "score_question"),
              (51, "screening_round")]},
    {"stage": "HR interview", "api": "INT-1..INT-3",
     "refs": [(33, "InterviewFlowController"), (34, "FollowUpGenerator"), (35, "CommunicationScorer"),
              (36, "BehavioralAnalyzer"), (37, "HRScoringEngine"), (39, "SummaryGenerator"), (45, "HRInterviewModule")]},
    {"stage": "Technical interview", "api": "INT-2 per answer (p95 300 ms)",
     "refs": [(46, "TechnicalInterviewSession"), (46, "Staircase"), (47, "TechnicalScorer")]},
    {"stage": "Behaviour and integrity", "api": "interview rounds job",
     "refs": [(48, "BehaviorAnalyzer"), (49, "LiveMonitor"), (49, "detect")]},
    {"stage": "Machine test", "api": "INT-3 rounds job",
     "refs": [(50, "Sandbox"), (50, "evaluate_correctness")]},
    {"stage": "Cross-round aggregation", "api": "DEC-1 POST /v1/decisions",
     "refs": [(51, "normalize"), (51, "CrossRoundAggregator"), (51, "HiringFitCalculator")]},
    {"stage": "Final recommendation", "api": "DEC-1 / DEC-2",
     "refs": [(52, "DecisionEngine"), (52, "RiskAssessor"), (54, "RefinedDecisionEngine")]},
    {"stage": "Hiring report", "api": "recruiter / panel views",
     "refs": [(53, "HiringReportGenerator")]},
    {"stage": "Human review, audit and monitoring", "api": "DEC-3 POST /v1/decisions/{id}/review",
     "refs": [(55, "ConsentGate"), (55, "AuditLog"), (61, "DecisionAuditLog"), (61, "ObservedGateway")]},
]


def architecture(repo):
    key = day_key(repo)
    g_all, g_code = build_graph(repo), build_graph(repo, ("code",))
    order = g_all.order(key)
    cycle_nodes = sorted(set(g_all.nodes) - set(order))
    top = repo.main_module(max(d for _, _, d in repo.folders if repo.day_modules(d)))
    chain = g_code.longest_chain(top["id"], key)
    dependants = {n: len(g_all.closure(n, reverse=True)) for n in g_all.nodes}
    load_bearing = sorted(g_all.nodes, key=lambda n: (-dependants[n], key(n)))[:12]
    layers = []
    for layer in LAYERS:
        mods = [m for m in repo.modules if layer_of(m["day"]) == layer["id"]]
        cov = [m["doc_coverage"] for m in mods]
        layers.append({"id": layer["id"], "name": layer["name"], "days": f"{layer['days'][0]}-{layer['days'][1]}",
                       "role": layer["role"], "modules": len(mods), "code_lines": sum(m["code_lines"] for m in mods),
                       "doc_coverage": round(sum(c["documented"] for c in cov) / max(1, sum(c["public"] for c in cov)),
                                             3),
                       "entry_points": [m["id"] for m in mods if m["usage"]][:12]})
    cross = collections.Counter()
    for e in repo.edges:
        if e["to_module"]:
            a, b = layer_of(repo.by_id[e["from"]]["day"]), layer_of(repo.by_id[e["to_module"]]["day"])
            cross[f"{a}->{b}"] += 1
    workflow = []
    for st in WORKFLOW:
        refs = [{"day": d, "symbol": s, "found": repo.symbol(d, s)} for d, s in st["refs"]]
        workflow.append({"stage": st["stage"], "api": st["api"],
                         "implemented_by": [{"day": r["day"], "symbol": r["symbol"],
                                             "module": r["found"][0] if r["found"] else None,
                                             "kind": r["found"][1] if r["found"] else None} for r in refs]})
    return {
        "layers": layers,
        "graph": {"nodes": len(g_all.nodes), "edges": len(repo.edges),
                  "code_edges": sum(e["kind"] == "code" for e in repo.edges),
                  "data_edges": sum(e["kind"] == "data" for e in repo.edges),
                  "edge_list": repo.edges, "cross_layer_edges": dict(sorted(cross.items())),
                  "acyclic": not cycle_nodes, "cycle_nodes": cycle_nodes, "build_order": order,
                  "roots": sorted((n for n in g_all.nodes if not g_all.out[n] and g_all.inc[n]), key=key),
                  "standalone": sorted((n for n in g_all.nodes if not g_all.out[n] and not g_all.inc[n]), key=key),
                  "critical_path": chain, "critical_path_length": len(chain),
                  "load_bearing": [{"module": n, "dependants": dependants[n]} for n in load_bearing]},
        "workflow": workflow,
    }


def impact(repo, day):
    """Modules that (transitively) need a day's modules, in rebuild order, and the artefacts they write."""
    g, key = build_graph(repo), day_key(repo)
    hit = set()
    for m in repo.day_modules(day):
        hit |= g.closure(m["id"], reverse=True)
    order = [n for n in g.order(key) if n in hit]
    arts = [a["path"] for a in repo.artefacts if a.get("producer") in hit]
    return {"day": day, "modules": order, "artefacts_to_rebuild": arts,
            "claims": [c["id"] for c in CLAIMS if c.get("day") == day]}


def runtime_view(repo):
    d59, d60, d61 = repo.json("day59"), repo.json("day60"), repo.json("day61")
    services = [{"id": k, "name": v["name"], "days": v["days"], "mode": v["mode"], "engines": v["engines"],
                 "role": v.get("role", "")} for k, v in d59["ai_apis"]["services"].items()]
    stores = d59["integration_map"]["stores"]
    plan = d60["scalability"]["capacity_plan"]
    m = re.search(r"Gateway \(([^)]*)\)", repo.main_module(59) and
                  open(os.path.join(repo.root, repo.main_module(59)["path"]), encoding="utf-8").read(4000) or "")
    pipeline = [s.strip() for s in re.split(r"->", m.group(1).replace("\n", " "))] if m else []
    obs = d61["observability_plan"]
    return {
        "services": services,
        "request_pipeline": pipeline,
        "stores": {"database_tables": len(stores["database"]), "object_store": stores["object_store"],
                   "queue": {"engine": stores["queue"]["engine"], "kinds": sorted(stores["queue"]["kinds"])},
                   "events": stores["events"], "ai_context": stores["ai_context"]},
        "deployment": {
            "capacity_plan": [{"applications_per_month": p["applications_per_month"],
                               "cpu_hours_per_month": p["cpu_hours_per_month"], "peak_vcpu": p["peak_vcpu"],
                               "peak_memory_gb": p["peak_memory_gb"],
                               "peak_replicas": {s: v["peak_replicas"] for s, v in p["services"].items()}}
                              for p in plan],
            "load_balancing": d60["summary"].get("best_lb_policy"),
            "throughput_apps_per_min": d60["summary"].get("throughput_apps_per_min"),
            "realtime_p95_ms_at_600rps": d60["summary"].get("realtime_p95_ms_at_600rps"),
        },
        "observability": {"log_streams": len(d61["logging_structure"]["streams"]),
                          "metrics": len(obs["metrics"]), "slos": len(obs["slos"]),
                          "alert_rules": len(obs["alert_rules"]), "runbooks": len(obs["runbooks"]),
                          "dashboards": len(d61["monitoring_dashboards"]["dashboards"]),
                          "audit": "hash chain + HMAC + Merkle checkpoints (Day 61 DecisionAuditLog)"},
    }


# ---------------------------------------------------------------------------------------------------------------------
# 3) Handbook references: API, scoring logic (+ reference model), data models, artefacts
# ---------------------------------------------------------------------------------------------------------------------
def api_reference(repo):
    d59, d60 = repo.json("day59"), repo.json("day60")
    defs = d59["schemas"]["$defs"]
    paths = d59["openapi"]["paths"]
    d60_src = open(os.path.join(repo.root, repo.main_module(60)["path"]), encoding="utf-8").read()
    eps = [dict(e, since="Day 59") for e in d59["ai_apis"]["endpoints"]]
    batch = d60["optimized_services"].get("batch_endpoint")
    if isinstance(batch, dict) and batch.get("path"):
        eps.append(dict(batch, since="Day 60"))
    rows, problems = [], []
    for e in eps:
        for s in (e.get("request"), e.get("response")):
            if s and s not in defs and f'"{s}"' not in d60_src:
                problems.append(f"{e['id']}: schema {s} not defined")
        if e["since"] == "Day 59" and e["method"].lower() not in paths.get(e["path"], {}):
            problems.append(f"{e['id']}: {e['method']} {e['path']} missing from the OpenAPI paths")
        rows.append({k: e.get(k) for k in ("id", "method", "path", "service", "mode", "scopes", "request",
                                           "response", "status", "idempotency", "slo_p95_ms", "timeout_ms",
                                           "summary", "since")} | {"errors": len(e.get("errors", []))})
    codes = d59["error_handling"]["codes"]
    clients = d59["integration_map"]["clients"]
    return {
        "base": "/v1", "auth": "OAuth2 client credentials -> JWT (HS256, kid rotation); scopes per endpoint",
        "services": sorted({e["service"] for e in eps}), "endpoints": rows,
        "schemas": len(defs), "openapi_paths": len(paths),
        "error_codes": [{k: c[k] for k in ("code", "http", "kind", "retryable", "title")} for c in codes],
        "error_kinds": dict(collections.Counter(c["kind"] for c in codes)),
        "events": d59["integration_map"]["stores"]["events"]["types"],
        "job_kinds": d59["integration_map"]["stores"]["queue"]["kinds"],
        "clients": {k: {"kind": v["kind"], "scopes": v["scopes"], "rate_limit": v["rate_limit"]}
                    for k, v in clients.items()},
        "flows": d59["integration_map"]["flows"],
        "problems": problems,
    }


class ReferenceScorer:
    """The documented scoring chain as code: round normalisation (NRS), role weights, hiring fit and gates (Day 51),
    the FRA-1.0 decision (Day 52) and the FRA-1.1 decision lines (Day 54). Every constant is read from the engines'
    source with ast, none is copied by hand, so a change in the engines shows up here as a verification failure."""

    def __init__(self, repo):
        lit = repo.literal
        self.rounds = lit(51, "ROUNDS")
        self.profiles, self.shifts = lit(51, "WEIGHT_PROFILES"), lit(51, "BAND_SHIFTS")
        self.must_pass, self.default_must = lit(51, "MUST_PASS"), lit(51, "DEFAULT_MUST_PASS")
        self.fit_bands, self.cap = lit(51, "FIT_BANDS"), lit(51, "MUST_PASS_CAP")
        self.claim_gap, self.min_cov = lit(51, "CLAIM_GAP"), lit(51, "MIN_COVERAGE")
        self.th, self.pen = lit(52, "THRESHOLDS"), lit(52, "INTEGRITY_PENALTY")
        self.conflict, self.risk_cap = lit(52, "CONFLICT_PENALTY"), lit(52, "RISK_CAP")
        self.policy = lit(54, "POLICY_V11")

    def nrs(self, rid, native):
        pts = self.rounds[rid]["anchors"]
        if native <= pts[0][0]:
            return float(pts[0][1])
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if native <= x1:
                return round(y0 + (y1 - y0) * (native - x0) / (x1 - x0), 1)
        return float(pts[-1][1])

    def weights(self, role, band):
        w = dict(self.profiles.get(role, self.profiles["default"]))
        for src, dst, amt in self.shifts.get(band, []):
            if w[src] > 0 and w[dst] > 0:
                w[src], w[dst] = round(w[src] - amt, 4), round(w[dst] + amt, 4)
        return w

    def fit(self, role, band, natives):
        """natives: {round: native score or None (not taken)} -> NRS, weights, fit, gates."""
        w = self.weights(role, band)
        done = {r: self.nrs(r, v) for r, v in natives.items()
                if v is not None and w.get(r, 0) > 0}
        cov = sum(w[r] for r in done)
        raw = round(sum(round(w[r] / cov, 4) * done[r] for r in done), 1)
        must = self.must_pass.get(role, self.default_must)
        failed = [r for r in must if r in done and done[r] < 50]
        score = min(raw, self.cap) if failed else raw
        claimed = [done[r] for r in done if self.rounds[r]["kind"] != "demonstrated"]
        shown = [done[r] for r in done if self.rounds[r]["kind"] == "demonstrated"]
        gap = mean(claimed) - mean(shown) if claimed and len(shown) >= 2 else None
        straddle = len(shown) >= 2 and max(shown) >= 70 and min(shown) < 50
        return {"nrs": done, "weights": w, "coverage": round(cov, 4), "raw": raw, "fit": score,
                "band": next(b for t, b in self.fit_bands if score >= t),
                "must_pass_failed": failed,
                "must_pass_pending": [r for r in must
                                      if natives.get(r) is None and w.get(r, 0) > 0],
                "g3": (gap is not None and round(gap, 1) >= self.claim_gap) or straddle,
                "gap": None if gap is None else round(gap, 1),
                "provisional": cov < self.min_cov}

    def decide(self, f, integrity=None):
        """FRA-1.0: decision score = fit - min(cap, integrity + conflict penalty);
        then the rules in engine order R1, R2, R3, R6, R4, R5."""
        level = integrity or "CLEAR"
        risk = self.pen.get(level, 0.0) + (self.conflict if f["g3"] else 0.0)
        penalty = round(min(self.risk_cap, risk), 1)
        d = round(f["fit"] - penalty, 1)
        if level == "HIGH":
            cat, rule = "HOLD_REVIEW", "R1"
        elif f["provisional"] or f["must_pass_pending"]:
            cat, rule = "HOLD_REVIEW", "R2"
        elif f["must_pass_failed"]:
            cat, rule = "REJECTED", "R3"
        else:
            rule = "R6"
            cat = ("SELECTED" if d >= self.th["select_at"] else
                   "HOLD_REVIEW" if d >= self.th["reject_below"] else "REJECTED")
            if cat == "SELECTED" and level == "MEDIUM":
                cat, rule = "HOLD_REVIEW", "R4"
            elif cat == "SELECTED" and f["g3"]:
                cat, rule = "HOLD_REVIEW", "R5"
        return {"penalty": penalty, "decision_score": d, "category": cat, "rule": rule}

    def lines_fra11(self, sd):
        """FRA-1.1 margin bars around the accept line, in calibrated decision-score sd."""
        p = self.policy
        return {"select_at": round(p["accept_line"] + p["select_margin_sd"] * sd, 1),
                "reject_below": round(p["accept_line"] - p["reject_margin_sd"] * sd, 1)}


def recorded_case(repo, cid):
    """Inputs and recorded outputs of one demo candidate (Day 51 unified score, Day 52 decision, Day 54 FRA-1.1)."""
    u = next(c for c in repo.json("day51")["candidates"] if c["candidate"]["candidate_id"] == cid)
    d = next(x for x in repo.json("day52")["decisions"] if x["candidate"]["candidate_id"] == cid)
    r54 = repo.json("day54")
    demo = next(x for x in r54["demo_candidates"] if x["candidate"] == cid)
    d11 = next(x for x in r54["decisions_fra11"] if x["candidate"]["candidate_id"] == cid)
    integ = next((f.get("level") for f in d["risk"]["factors"] if f["factor"] == "integrity"), None)
    return {"candidate": cid, "role": u["candidate"]["role"], "band": u["candidate"]["experience_band"],
            "natives": {r["round"]: (r["native"]["score"] if r["status"] == "completed" else None)
                        for r in u["rounds"]},
            "recorded_nrs": {r["round"]: r.get("normalized") for r in u["rounds"] if r["status"] == "completed"},
            "recorded_fit": u["hiring_fit"]["score"], "recorded_gates": [g["gate"] for g in u.get("gates", [])],
            "integrity": integ, "recorded_decision": {"decision_score": d["scores"]["decision_score"],
                                                      "penalty": d["scores"]["risk_penalty"],
                                                      "category": d["decision"]["category"],
                                                      "rule": d["decision"]["decisive_rule"]},
            "sd_fra11": d11["refinement"]["decision_sd_calibrated"], "recorded_lines_fra11": demo["fra11"]["lines"]}


def verify_scoring(repo, ref):
    rows, tallies = [], collections.Counter()
    for c in repo.json("day51")["candidates"]:
        case = recorded_case(repo, c["candidate"]["candidate_id"])
        f = ref.fit(case["role"], case["band"], case["natives"])
        dec = ref.decide(f, case["integrity"])
        lines = ref.lines_fra11(case["sd_fra11"])
        nrs_ok = sum(abs(f["nrs"][r] - v) <= 0.05 for r, v in case["recorded_nrs"].items())
        checks = {"nrs": nrs_ok == len(case["recorded_nrs"]),
                  "fit": abs(f["fit"] - case["recorded_fit"]) <= 0.05,
                  "g3": f["g3"] == ("G3" in case["recorded_gates"]),
                  "decision_score": abs(dec["decision_score"] - case["recorded_decision"]["decision_score"]) <= 0.05,
                  "category": dec["category"] == case["recorded_decision"]["category"],
                  "rule": dec["rule"] == case["recorded_decision"]["rule"],
                  "fra11_lines": lines == case["recorded_lines_fra11"]}
        tallies["nrs_values"] += len(case["recorded_nrs"])
        tallies["nrs_match"] += nrs_ok
        for k, ok in checks.items():
            tallies[k] += ok
        rows.append({"candidate": case["candidate"], "role": case["role"], "band": case["band"],
                     "integrity": case["integrity"], "fit": f["fit"], "recorded_fit": case["recorded_fit"],
                     "fit_band": f["band"], "g3": f["g3"], "penalty": dec["penalty"],
                     "decision_score": dec["decision_score"], "category": dec["category"], "rule": dec["rule"],
                     "recorded": case["recorded_decision"], "fra11_lines": lines, "checks": checks,
                     "all_match": all(checks.values())})
    n = len(rows)
    return {"candidates": n, "nrs": f"{tallies['nrs_match']}/{tallies['nrs_values']}",
            **{k: f"{tallies[k]}/{n}" for k in ("fit", "g3", "decision_score", "category", "rule", "fra11_lines")},
            "all_match": all(r["all_match"] for r in rows), "rows": rows}


def scoring_reference(repo, ref):
    lit = repo.literal
    ats = repo.call_kwargs(13, "WeightConfig")
    ver = verify_scoring(repo, ref)
    rules52 = [{k: r.get(k) for k in ("id", "kind", "name", "outcome")} for r in lit(52, "RULES")]
    rule9 = lit(54, "RULE_R9")
    chain = [
        {"id": "S1", "name": "ATS resume match", "day": 13, "output": "0-100",
         "formula": "sum(w_k x s_k) / sum(w_k) over the available parameters; a missing parameter is dropped and "
                    "the remaining weights are re-normalised",
         "constants": {"WeightConfig profiles (%)": ats}},
        {"id": "S2", "name": "Screening answer score", "day": 26, "output": "0-100 per answer, importance-weighted",
         "formula": "per answer: weighted sum of clarity, relevance, completeness and consistency (0-1) x 100",
         "constants": {"SCORING_WEIGHTS": lit(26, "SCORING_WEIGHTS")}},
        {"id": "S3", "name": "HR interview score", "day": 37, "output": "0-100 + band + decision (Day 45 module)",
         "formula": "weighted parameters per role profile, content gate (HR score <= relevance + 15, Day 42)",
         "constants": {"PARAMETERS": lit(37, "PARAMETERS")}},
        {"id": "S4", "name": "Technical answer score", "day": 47, "output": "parameters 0-4, demonstrated level",
         "formula": "rubric by question type and level; demonstrated level minus the band bar feeds Day 51",
         "constants": {"PARAMETERS": sorted(lit(47, "PARAMETERS")), "BAND_BAR (Day 51)": lit(51, "BAND_BAR")}},
        {"id": "S5", "name": "Machine test score", "day": 50, "output": "0-100 + band",
         "formula": "type-weighted components (correctness, efficiency, code quality, approach) with band caps",
         "constants": {"TYPE_WEIGHTS": lit(50, "TYPE_WEIGHTS"), "BANDS": lit(50, "BANDS"),
                       "BAND_CAPS": [c[1] for c in lit(50, "BAND_CAPS")]}},
        {"id": "S6", "name": "Integrity risk", "day": 49, "output": "risk 0-100 -> CLEAR / LOW / MEDIUM / HIGH",
         "formula": "noisy-OR over signal patterns with gates (no pattern -> at most LOW)",
         "constants": {"RISK_BANDS": lit(49, "RISK_BANDS")}},
        {"id": "S7", "name": "Round normalisation (NRS)", "day": 51, "output": "0-100, 50 = minimum bar, 70 = advance",
         "formula": "piecewise-linear interpolation between each round's anchor points, clamped at both ends",
         "constants": {"anchors": {r: v["anchors"] for r, v in lit(51, "ROUNDS").items()}}},
        {"id": "S8", "name": "Hiring fit", "day": 51, "output": "0-100 + fit band + gates G1-G4",
         "formula": "fit = sum(w_r / coverage x NRS_r) over completed rounds; band shift moves 0.05 between two "
                    "rounds; G2 caps a failed must-pass round at 59.9",
         "constants": {"WEIGHT_PROFILES": lit(51, "WEIGHT_PROFILES"), "BAND_SHIFTS": lit(51, "BAND_SHIFTS"),
                       "MUST_PASS": lit(51, "MUST_PASS"), "DEFAULT_MUST_PASS": lit(51, "DEFAULT_MUST_PASS"),
                       "FIT_BANDS": lit(51, "FIT_BANDS"), "MUST_PASS_CAP": lit(51, "MUST_PASS_CAP"),
                       "CLAIM_GAP": lit(51, "CLAIM_GAP"), "MIN_COVERAGE": lit(51, "MIN_COVERAGE")}},
        {"id": "S9", "name": "Final recommendation FRA-1.0", "day": 52, "output": "SELECTED / HOLD_REVIEW / REJECTED",
         "formula": "decision score = fit - min(15, integrity penalty + 3 if G3); overrides R1-R3, bands R6, "
                    "caps R4/R5, guards R7/R8",
         "constants": {"THRESHOLDS": lit(52, "THRESHOLDS"), "INTEGRITY_PENALTY": lit(52, "INTEGRITY_PENALTY"),
                       "CONFLICT_PENALTY": lit(52, "CONFLICT_PENALTY"), "RISK_CAP": lit(52, "RISK_CAP"),
                       "LOW_CONFIDENCE": lit(52, "LOW_CONFIDENCE"), "RULES": rules52}},
        {"id": "S10", "name": "Refined policy FRA-1.1 (production)", "day": 54, "output": "same categories",
         "formula": "Selected when score >= 65 + 1.0625 sd, Rejected when < 65 - 1.6875 sd (calibrated sd); "
                    "R9 holds work >> talk; R5 on the equated delta; R3 needs 80% confidence",
         "constants": {"POLICY_V11": lit(54, "POLICY_V11"),
                       "RULE_R9": {k: rule9.get(k) for k in ("id", "kind", "name", "outcome")}}},
    ]
    return {"chain": chain, "weight_principles": scoring_principles(repo), "reference_model": {
        "class": "ReferenceScorer", "reproduces": "Day 51 NRS + hiring fit, Day 52 FRA-1.0 decision, Day 54 FRA-1.1 lines",
        "not_reproduced": "confidence (R8) and calibrated sd come from the engines' models; they are read, not recomputed",
        "verification": ver}}


ENTITIES = [   # conceptual model -> tables (Day 59), schemas ($defs), artefact schema ids; all refs are checked
    {"entity": "Application", "meaning": "one candidate x one requisition; status drives what the API allows",
     "tables": ["applications"], "defs": [], "days": "59"},
    {"entity": "Resume", "meaning": "uploaded file (encrypted in the object store, D01) + metadata",
     "tables": ["resumes"], "defs": ["ResumeSubmitRequest"], "days": "57, 59"},
    {"entity": "ParsedProfile", "meaning": "sections, skills, jobs, years, band, education",
     "tables": ["parsed_profiles"], "defs": ["ParsedProfile"], "days": "8-11, 46"},
    {"entity": "ATSScore", "meaning": "0-100 match score, sub-scores, label",
     "tables": ["ats_scores"], "defs": ["ATSScore"], "days": "13"},
    {"entity": "ScreeningResult", "meaning": "per-answer understanding + screening round score",
     "tables": ["screening_answers", "screening_results"], "defs": ["ScreeningAnswerResult", "ScreeningResult"],
     "days": "23-26"},
    {"entity": "InterviewSession", "meaning": "HR / technical session with per-answer scores",
     "tables": ["interview_sessions", "interview_answer_scores"], "defs": ["InterviewSession",
                                                                          "InterviewAnswerScore"], "days": "45-47"},
    {"entity": "RoundScore", "meaning": "native score + NRS per round (ats, screening, hr, technical, machine_test)",
     "tables": ["round_scores"], "defs": ["RoundScore"], "days": "51"},
    {"entity": "UnifiedCandidateScore", "meaning": "hiring fit, interval, weights, rounds, gates",
     "tables": [], "defs": [], "schema_id": "zecpath/unified-candidate-score/1.0", "days": "51"},
    {"entity": "Decision", "meaning": "category, decisive rule, scores, risk, confidence, explanation",
     "tables": ["decisions"], "defs": ["Decision"], "schema_id": "zecpath/candidate-decision/1.0", "days": "52, 54"},
    {"entity": "Review", "meaning": "human reviewer action and final category",
     "tables": ["decision_reviews"], "defs": ["ReviewRequest", "ReviewResult"], "days": "52, 59"},
    {"entity": "Job", "meaning": "async work item with lease, attempts and dead-letter state",
     "tables": ["jobs"], "defs": ["JobAccepted", "JobStatus"], "days": "59"},
    {"entity": "Event", "meaning": "transactional outbox event and signed webhook delivery",
     "tables": ["outbox_events", "webhook_subscriptions", "webhook_deliveries"], "defs": ["WebhookEvent"],
     "days": "59"},
    {"entity": "AuditRecord", "meaning": "API audit row; decision audit chain with HMAC and checkpoints",
     "tables": ["api_audit"], "defs": [], "days": "55, 59, 61"},
]


def parse_columns(spec):
    cols, pk = [], []
    for part in re.split(r",\s*(?![^()]*\))", spec):
        part = part.strip()
        m = re.match(r"PRIMARY KEY\s*\(([^)]*)\)", part)
        if m:
            pk = [c.strip() for c in m.group(1).split(",")]
            continue
        bits = part.split()
        if not bits:
            continue
        if "PRIMARY KEY" in part:
            pk = [bits[0]]
        cols.append({"name": bits[0], "type": bits[1] if len(bits) > 1 and bits[1] != "PRIMARY" else ""})
    return cols, pk


def data_models(repo):
    d59 = repo.json("day59")
    db = d59["integration_map"]["stores"]["database"]
    tables = []
    for name, t in db.items():
        cols, pk = parse_columns(t["columns"])
        tables.append({"table": name, "columns": cols, "primary_key": pk, "purpose": t["purpose"],
                       "personal_data": t["personal_data"]})
    owners = {}
    for t in tables:
        if len(t["primary_key"]) == 1 and t["primary_key"][0].endswith("_id"):
            stem = t["primary_key"][0][:-3]
            if stem in t["table"]:
                owners[t["primary_key"][0]] = t["table"]
    links = []
    for t in tables:
        for c in t["columns"]:
            owner = owners.get(c["name"])
            if owner and owner != t["table"]:
                one = t["primary_key"] == [c["name"]]
                links.append({"from": t["table"], "column": c["name"], "to": owner,
                              "cardinality": "1:1" if one else "N:1"})
    defs = d59["schemas"]["$defs"]
    schemas = [{"name": k, "source": "Day 59 $defs", "properties": len(v.get("properties", {})),
                "required": len(v.get("required", []))} for k, v in defs.items()]
    for a in repo.artefacts:
        d = repo.data.get(a["path"])
        if a["is_json_schema"] and isinstance(d, dict):
            schemas.append({"name": a["file"], "source": a["path"], "properties": len(d.get("properties", {})),
                            "required": len(d.get("required", []))})
    for day, const in ((51, "UNIFIED_SCHEMA"), (52, "DECISION_SCHEMA")):
        v = repo.literal(day, const)
        schemas.append({"name": const, "source": f"Day {day} code", "properties": len(v.get("properties", {})),
                        "required": len(v.get("required", []))})
    ids = {a["schema_id"] for a in repo.artefacts if a["schema_id"]}
    ids |= {m["meta"][k] for m in repo.modules for k in ("SCHEMA_ID", "SPEC_ID") if k in m["meta"]}
    entities, problems = [], []
    names = {t["table"] for t in tables}
    for e in ENTITIES:
        miss = [t for t in e["tables"] if t not in names] + [d for d in e["defs"] if d not in defs]
        if e.get("schema_id") and e["schema_id"] not in ids:
            miss.append(e["schema_id"])
        problems += [f"{e['entity']}: {m} not found" for m in miss]
        entities.append(dict(e, found=not miss))
    registry = [{k: a.get(k) for k in ("path", "day", "bytes", "schema_id", "version", "producer", "consumers")}
                for a in repo.artefacts]
    return {"tables": tables, "links": links, "entities": entities, "schemas": schemas,
            "schema_ids": sorted(ids), "artefacts": registry, "problems": problems,
            "pii_classes": dict(collections.Counter(t["personal_data"] for t in tables))}


# ---------------------------------------------------------------------------------------------------------------------
# 4) Documentation claims: every fact the handbook states, checked against the code / artefacts on each build
# ---------------------------------------------------------------------------------------------------------------------
CLAIMS = [
    {"id": "C01", "day": 52, "text": "FRA-1.0 bands: Selected at decision score >= 70, Rejected below 60",
     "const": "THRESHOLDS", "expect": {"select_at": 70.0, "reject_below": 60.0}},
    {"id": "C02", "day": 52, "text": "Integrity penalty CLEAR 0 / LOW 0 / MEDIUM 6 / HIGH 12",
     "const": "INTEGRITY_PENALTY", "expect": {"CLEAR": 0.0, "LOW": 0.0, "MEDIUM": 6.0, "HIGH": 12.0}},
    {"id": "C03", "day": 52, "text": "Total risk penalty capped at 15; evidence conflict adds 3",
     "const": ["RISK_CAP", "CONFLICT_PENALTY"], "expect": [15.0, 3.0]},
    {"id": "C04", "day": 51, "text": "Fit bands: Strong 80, Good 70, Moderate 60, Weak 50",
     "const": "FIT_BANDS", "expect": [[80.0, "Strong fit"], [70.0, "Good fit"], [60.0, "Moderate fit"],
                                      [50.0, "Weak fit"], [0.0, "Not a fit"]]},
    {"id": "C05", "day": 51, "text": "Gates: must-pass cap 59.9, claims gap 15 NRS, provisional below 70% coverage",
     "const": ["MUST_PASS_CAP", "CLAIM_GAP", "MIN_COVERAGE"], "expect": [59.9, 15.0, 0.70]},
    {"id": "C06", "day": 51, "text": "NRS anchors: 50 = minimum bar, 70 = advance bar in every round",
     "check": "anchors"},
    {"id": "C07", "day": 51, "text": "Role weights sum to 1, no round above 0.45, demonstrated >= 0.70 (technical)",
     "check": "weights"},
    {"id": "C08", "day": 26, "text": "Screening answer weights clarity .20, relevance .30, completeness .30, "
                                     "consistency .20", "const": "SCORING_WEIGHTS",
     "expect": {"clarity": 0.20, "relevance": 0.30, "completeness": 0.30, "consistency": 0.20}},
    {"id": "C09", "day": 47, "text": "Technical answers scored on accuracy, depth, reasoning, applicability",
     "check": "keys", "const": "PARAMETERS", "expect": ["accuracy", "depth", "reasoning", "applicability"]},
    {"id": "C10", "day": 50, "text": "Machine-test bands Strong 80, Proficient 65, Developing 45",
     "const": "BANDS", "expect": [[80.0, "Strong"], [65.0, "Proficient"], [45.0, "Developing"], [0.0, "Insufficient"]]},
    {"id": "C11", "day": 49, "text": "Integrity tags HIGH >= 70, MEDIUM >= 45, LOW >= 25",
     "const": "RISK_BANDS", "expect": [[70.0, "HIGH"], [45.0, "MEDIUM"], [25.0, "LOW"], [0.0, "CLEAR"]]},
    {"id": "C12", "day": 54, "text": "FRA-1.1: accept line 65, select +1.0625 sd, reject -1.6875 sd, R3 at 80%",
     "check": "subset", "const": "POLICY_V11",
     "expect": {"accept_line": 65.0, "select_margin_sd": 1.0625, "reject_margin_sd": 1.6875, "r3_confidence": 80.0}},
    {"id": "C13", "day": 57, "text": "Release name zecpath-ai 1.1.0-stable", "const": "RELEASE",
     "expect": RELEASE},
    {"id": "C14", "day": 59, "text": "Day 59 gateway: 18 endpoints, 33 schemas, 18 tables, 10 event types",
     "check": "json59", "expect": [18, 33, 18, 10]},
    {"id": "C15", "day": 61, "text": "Observability: 5 log streams, 30 metrics, 14 alert rules, 5 dashboards",
     "check": "json61", "expect": [5, 30, 14, 5]},
    {"id": "C16", "day": 61, "text": "Day 61 resolves renamed inputs in memory (INPUT_ALIASES)",
     "check": "symbol", "const": "INPUT_ALIASES"},
    {"id": "C17", "day": 51, "text": "Customer success must pass HR; other roles technical + machine test",
     "const": ["MUST_PASS", "DEFAULT_MUST_PASS"], "expect": [{"customer_success": ["hr"]},
                                                             ["technical", "machine_test"]]},
]


def norm(v):
    return json.loads(json.dumps(v))      # tuples -> lists, so literals compare like JSON


def check_claim(repo, c):
    try:
        if c.get("check") == "anchors":
            got = {r: [y for _, y in v["anchors"]] for r, v in repo.literal(51, "ROUNDS").items()}
            ok = all(50 in ys and 70 in ys for ys in got.values())
        elif c.get("check") == "weights":
            got = [p["role"] for p in scoring_principles(repo) if not p["ok"]]
            ok = not got
        elif c.get("check") == "keys":
            got = list(repo.literal(c["day"], c["const"]))
            ok = got == c["expect"]
        elif c.get("check") == "subset":
            v = repo.literal(c["day"], c["const"])
            got = {k: v.get(k) for k in c["expect"]}
            ok = got == c["expect"]
        elif c.get("check") == "json59":
            s = repo.json("day59")["summary"]
            got = [s["endpoints"], s["schemas"], s["tables"], s["events"]]
            ok = got == c["expect"]
        elif c.get("check") == "json61":
            d = repo.json("day61")
            got = [len(d["logging_structure"]["streams"]), len(d["observability_plan"]["metrics"]),
                   len(d["observability_plan"]["alert_rules"]), len(d["monitoring_dashboards"]["dashboards"])]
            ok = got == c["expect"]
        elif c.get("check") == "symbol":
            got = repo.symbol(c["day"], c["const"])
            ok = got is not None
        else:
            names = c["const"] if isinstance(c["const"], list) else [c["const"]]
            vals = [norm(repo.literal(c["day"], n)) for n in names]
            got = vals if isinstance(c["const"], list) else vals[0]
            ok = got == norm(c["expect"])
    except (KeyError, SetupError, TypeError, AttributeError) as e:
        got, ok = f"{type(e).__name__}: {e}", False
    return {"id": c["id"], "day": c["day"], "text": c["text"], "holds": bool(ok),
            "source": f"Day {c['day']} " + (c["const"] if isinstance(c.get("const"), str)
                                            else ", ".join(c.get("const") or [c.get("check", "")])),
            "found": got if not ok else None}


def scoring_principles(repo):
    """Day 51 weight principles: sum 1, no round above 0.45, demonstrated rounds >= 0.70 for technical roles."""
    out = []
    for role, w in repo.literal(51, "WEIGHT_PROFILES").items():
        demo = round(w["hr"] + w["technical"] + w["machine_test"], 4)
        out.append({"role": role, "sum": round(sum(w.values()), 6), "max": max(w.values()), "demonstrated": demo,
                    "ok": abs(sum(w.values()) - 1) < 1e-9 and max(w.values()) <= 0.45
                    and (w["technical"] == 0 or demo >= 0.70)})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 5) Setup and deployment guide: environment, layout, env vars, ports, rebuild order, profiles, manifest, doctor
# ---------------------------------------------------------------------------------------------------------------------
ENV_PURPOSE = {
    "ZECPATH_ROOT": "folder that holds the day blocks; Days 44-45 refuse to guess another copy",
    "ZECPATH_DATA_DIR": "file store for the HR interview API (Days 44-45); unset = memory store",
    "ZECPATH_API_KEY": "API key the Day 44/45 HR interview server expects in X-API-Key",
    "ZECPATH_MANIFEST": "Day 45 handover manifest checked by --serve --manifest before the server starts",
    "ZP_CIPHER": "force the Day 55 vault cipher (AES-GCM needs the cryptography package; stdlib AEAD otherwise)",
    "ZECPATH60_ROLE": "'replica' processes load only the Day 47 scorer (Day 60 load-balanced replicas)",
    "ZECPATH60_PARTIAL": "resume a Day 60 build from a pickle of finished stages 1-2",
}
PROFILES = [
    {"id": "P1", "name": "Local developer", "what": "any module's CLI from its folder; read-only flags first",
     "steps": ["Python 3.14 on PATH (Days 35/36 require it)", "keep the four day blocks side by side",
               "python zecpath_handbook_builder.py --doctor", "run the quick-start commands",
               "rebuild an artefact only with the module's default command, in rebuild order"]},
    {"id": "P2", "name": "Demo servers (localhost)", "what": "HTTP demos of the stabilised API and the gateway",
     "steps": ["python stable_ai_system.py --serve --port 8057 (Day 57 v1 API)",
               "python ai_integration_gateway.py --serve --port 8059 (Day 59 gateway, demo clients)",
               "python hr_interview_api.py --serve (Day 44, port 8044, set ZECPATH_API_KEY)"]},
    {"id": "P3", "name": "Production topology", "what": "Day 59 contracts on the Day 60 scaling plan, Day 61 telemetry",
     "steps": ["API gateway replicas behind a least-outstanding-requests load balancer",
               "stateless AI services per Day 59 service, autoscaled from the Day 60 capacity plan",
               "sqlite3 -> managed SQL with the same 18 tables; jobs table -> SQS / RabbitMQ; outbox -> Kafka",
               "Day 55 vault for resume / transcript text (per-object data keys, KEK per bucket)",
               "Day 61 log streams, metrics, traces, alert rules and dashboards from day one",
               "human review queue for every Hold and every Rejected before the candidate is told"]},
]


def setup_guide(repo, arch):
    py_req = sorted({m["python_required"] for m in repo.modules if m["python_required"]})
    third = collections.defaultdict(set)
    for m in repo.modules:
        for p in m["imports"]["third_party"]:
            third[p].add(m["day"])
        for p in m["imports"]["optional"]:
            third[p + " (optional)"].add(m["day"])
    env = collections.defaultdict(set)
    for m in repo.modules:
        for v in m["env_vars"]:
            env[v].add(m["day"])
    ports = sorted(({"port": p["port"], "day": m["day"], "source": p["source"]} for m in repo.modules
                    for p in m["ports"]), key=lambda x: (x["port"], x["day"]))
    order = [n for n in arch["graph"]["build_order"]
             if any(a.get("producer") == n for a in repo.artefacts)]
    build_s = {}
    for a in repo.artefacts:
        d = repo.data.get(a["path"])
        if isinstance(d, dict) and isinstance(d.get("build_seconds"), (int, float)) and a.get("producer"):
            build_s[a["producer"]] = d["build_seconds"]
    pure = [m["id"] for m in repo.modules if not m["imports"]["third_party"]]
    return {
        "environment": {"python_required": py_req, "python_found": sys.version.split()[0],
                        "stdlib_only_modules": f"{len(pure)}/{len(repo.modules)}",
                        "third_party": {k: sorted(v) for k, v in sorted(third.items())},
                        "determinism": "set PYTHONHASHSEED when comparing JSON across processes; Day 50 "
                                       "machine-test timings drift by up to 0.6 points"},
        "layout": {"blocks": list(BLOCKS), "packages": list(PACKAGES), "data": "data/<stage>_data/day_NN, one folder per day in the data folder of its stage",
                   "folder_naming": "utils/layout.py maps every file to its day and to the 'Day N' (up to Day 60) "
                                    "or 'N' (from Day 61) folder it was delivered in",
                   "ignored": sorted(SKIP_DIRS), "folders": len(repo.folders),
                   "modules": len(repo.modules), "artefacts": len(repo.artefacts)},
        "env_vars": [{"name": k, "days": sorted(v), "purpose": ENV_PURPOSE.get(k, "see the module")}
                     for k, v in sorted(env.items())],
        "ports": ports,
        "rebuild_order": [{"module": n, "writes": [a["file"] for a in repo.artefacts if a.get("producer") == n],
                           "build_seconds": build_s.get(n)} for n in order],
        "profiles": PROFILES,
    }


def manifest(repo):
    files = {m["path"]: m["sha256_16"] for m in repo.modules}
    files.update({a["path"]: a["sha256_16"] for a in repo.artefacts})
    blob = json.dumps(files, sort_keys=True).encode()
    return {"files": len(files), "fingerprint": hashlib.sha256(blob).hexdigest()[:16], "sha256_16": files}


def doctor(repo):
    checks = []

    def add(cid, name, ok, detail, level="error"):
        checks.append({"id": cid, "check": name, "status": "ok" if ok else level, "detail": detail})

    add("D1", f"Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}", sys.version_info[:2] >= MIN_PYTHON,
        sys.version.split()[0])
    present = [p for p in PACKAGES if os.path.isdir(os.path.join(repo.root, p))]
    add("D2", "packages present", len(present) == len(PACKAGES), ", ".join(present))
    add("D3", "every module parses", not repo.parse_errors,
        f"{len(repo.modules)} modules" + ("" if not repo.parse_errors else f"; {repo.parse_errors}"))
    add("D4", "every code dependency resolves", all(e["to_module"] for e in repo.edges if e["kind"] == "code"),
        f"{sum(e['kind'] == 'code' for e in repo.edges)} code edges")
    bad = [a["path"] for a in repo.artefacts if "error" in a]
    add("D5", "every JSON artefact parses", not bad, f"{len(repo.artefacts)} artefacts" + (f"; {bad}" if bad else ""))
    miss = repo.missing
    add("D6", "every data dependency resolves", not miss,
        "; ".join(f"{m['module']} expects {m['expected'].rsplit('/', 1)[1]}"
                  + (f" -> renamed to {m['renamed_to'].rsplit('/', 1)[1]}" if m["renamed_to"] else "")
                  for m in miss) or "all present", "warning" if all(m["renamed_to"] for m in miss) else "error")
    for m in repo.modules:
        out = m["meta"].get("OUT_FILE")
        if out and not os.path.isfile(os.path.join(repo.layout.data_dir(m["day"]), out)):
            add("D7", f"{m['id']} output present", False, f"OUT_FILE {out} missing (renamed or never built)",
                "warning")
    import importlib.util
    need = collections.defaultdict(set)
    for m in repo.modules:
        for p in m["imports"]["third_party"]:
            need[p].add(m["day"])
    lacking = {p: sorted(d) for p, d in sorted(need.items()) if importlib.util.find_spec(p) is None}
    add("D8", "packages of the prototypes that use them", not lacking,
        "; ".join(f"{p} missing (Day {', '.join(map(str, d))})" for p, d in lacking.items()) or
        f"{len(need)} found", "warning")
    opt = sorted({p for m in repo.modules for p in m["imports"]["optional"]})
    have = {p: importlib.util.find_spec(p) is not None for p in opt}
    add("D9", "optional packages", True, ", ".join(f"{p}={'yes' if v else 'no (fallback used)'}"
                                                   for p, v in have.items()) or "none")
    add("D10", "output folder writable", os.access(repo.layout.data_dir(62), os.W_OK),
        repo.layout.rel(repo.layout.data_dir(62)))
    return checks


def known_issues(repo):
    out = []
    g = build_graph(repo, ("code",))
    groups = collections.defaultdict(list)
    for m in repo.missing:
        groups[m["expected"]].append(m)
    for i, (expected, ms) in enumerate(sorted(groups.items()), 1):
        m = ms[0]
        readers = set()
        for x in ms:
            readers |= {x["module"]} | g.closure(x["module"], reverse=True)
        fixed_by = sorted(n for n in readers if "INPUT_ALIASES" in repo.consts[n])
        protected = set(fixed_by)
        for n in fixed_by:
            protected |= g.closure(n, reverse=True)
        out.append({"id": f"K-{i:02d}", "source": "detected by this build", "severity": "high",
                    "issue": f"{', '.join(x['module'] for x in ms)} read {expected}, which is missing"
                             + (f"; the folder has {m['renamed_to'].rsplit('/', 1)[1]} "
                                f"(schema {m['renamed_schema']})" if m["renamed_to"] else ""),
                    "affected": sorted((n for n in readers - protected), key=day_key(repo)),
                    "resolved_in_memory_by": fixed_by,
                    "fix": (f"copy {m['renamed_to'].rsplit('/', 1)[1]} to {expected.rsplit('/', 1)[1]} in the same "
                            f"folder (keeps the renamed file), or re-run {m['written_by']}, whose OUT_FILE writes "
                            f"the expected name")
                    if m["renamed_to"] else "rebuild the producing module"})
    for x in repo.json("day57").get("open_issues", []):
        out.append({"id": x.get("id", "?"), "source": "Day 57 open issue", "severity": x.get("severity", "medium"),
                    "issue": x.get("title") or x.get("issue") or x.get("summary") or str(x)[:160],
                    "fix": x.get("plan") or x.get("next") or x.get("mitigation") or ""})
    for x in repo.json("day59").get("findings", []):
        out.append({"id": x.get("id", "?"), "source": "Day 59 finding", "severity": x.get("severity", "medium"),
                    "issue": x.get("finding") or x.get("title") or x.get("issue") or str(x)[:160],
                    "fix": x.get("fix") or x.get("action") or x.get("recommendation") or ""})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 6) Developer onboarding guide
# ---------------------------------------------------------------------------------------------------------------------
QUICKSTART = [   # read-only commands; each is run by --smoke from the module's folder
    {"id": "Q1", "day": 47, "args": ["--score", "JS-201", "A closure is an inner function that keeps access to the "
                                     "outer variables after the outer function returns, for example a counter"],
     "expect": "JS-201", "learn": "real-time technical answer scoring (rubric, parameters, level)"},
    {"id": "Q2", "day": 51, "args": ["--candidate", "T02"], "expect": "UNIFIED CANDIDATE SCORE",
     "learn": "unified score card: NRS per round, weights, gates G2/G3"},
    {"id": "Q3", "day": 51, "args": ["--calc", "java_backend", "senior", "ats=81", "screening=70", "hr=60.5",
                                     "technical=-1.4", "machine_test=60"],
     "expect": "java_backend", "learn": "what-if hiring fit calculator"},
    {"id": "Q4", "day": 52, "args": ["--candidate", "T05"], "expect": "CANDIDATE DECISION",
     "learn": "decision card: risk penalty, rule R4, confidence, next actions"},
    {"id": "Q5", "day": 52, "args": ["--decide", "frontend_react", "junior", "ats=60", "screening=75", "hr=72",
                                     "technical=0.3", "machine_test=85", "--integrity", "MEDIUM"],
     "expect": "HOLD", "learn": "the decision engine on your own inputs"},
    {"id": "Q6", "day": 59, "args": ["--catalog"], "expect": "API Gateway", "learn": "the 5 AI APIs and endpoints"},
    {"id": "Q7", "day": 61, "args": ["--dashboard", "D2"], "expect": "D2", "learn": "a monitoring dashboard design"},
    {"id": "Q8", "day": 57, "args": ["--journey", "E07"], "expect": "E07", "known_issue_pattern": r"not found",
     "learn": "one candidate through the stable system, stage by stage"},
]


def run_smoke(repo, items=QUICKSTART):
    rows = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for q in items:
        mod = repo.main_module(q["day"])
        cwd = os.path.join(repo.root, mod["path"].rsplit("/", 1)[0])
        cmd = [sys.executable, mod["file"]] + q["args"]
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=SMOKE_TIMEOUT_S, env=env)
            rc, out = p.returncode, (p.stdout or "") + (p.stderr or "")
        except subprocess.TimeoutExpired:
            rc, out = None, "timeout"
        secs = round(time.perf_counter() - t0, 2)
        if rc == 0 and q["expect"] in out:
            status = "pass"
        elif rc not in (0, None) and q.get("known_issue_pattern") and re.search(q["known_issue_pattern"], out):
            status = "known issue"
        else:
            status = "fail"
        last = [x for x in out.strip().splitlines() if x.strip()]
        rows.append({"id": q["id"], "day": q["day"], "command": " ".join(["python", mod["file"]] + [
            a if " " not in a else f'"{a[:40]}..."' for a in q["args"]]), "folder": mod["path"].rsplit("/", 1)[0],
                     "learn": q["learn"], "status": status, "exit_code": rc, "seconds": secs,
                     "first_line": (last[0] if last else "")[:120],
                     "error": (last[-1] if last else "")[:160] if status != "pass" else None})
    return rows


LEARNING_PATH = [
    {"week": 1, "theme": "Big picture and the decision core", "days": [59, 61, 51, 52, 54],
     "goals": ["read this handbook's architecture and API chapters", "run Q2-Q7",
               "explain why T04 is held and T02 rejected (--score T04 / T02)"]},
    {"week": 2, "theme": "Evaluation engines", "days": [13, 26, 45, 47, 49, 50],
     "goals": ["trace one round score from native to NRS", "run Q1", "read the Day 47 gold set and Day 50 band caps"]},
    {"week": 3, "theme": "Intake and conversation",
     "days": [8, "9:skill_extraction", 10, 11, "24:transcript_normalization", 25, 33, 34, 46],
     "goals": ["follow a resume through parsing", "follow a screening answer through cleaning and intent",
               "run a Day 46 simulated interview"]},
    {"week": 4, "theme": "Platform and first contribution", "days": [55, 57, 60],
     "goals": ["read the governance controls and the stabilisation bug registry", "fix K-01 or another known issue",
               "add a claim to this handbook for the constant you change"]},
]

WHERE_TO_CHANGE = [
    ("ATS weights per role", 13, "WeightRegistry"),
    ("Screening answer weights", 26, "SCORING_WEIGHTS"),
    ("Round normalisation anchors (NRS)", 51, "ROUNDS"),
    ("Hiring-fit role weights and band shifts", 51, "WEIGHT_PROFILES"),
    ("Must-pass rounds", 51, "MUST_PASS"),
    ("Production decision lines (FRA-1.1)", 54, "POLICY_V11"),
    ("Risk penalties and decision rules (FRA-1.0)", 52, "RULES"),
    ("Integrity thresholds and tags", 49, "THRESHOLD_RULES"),
    ("Machine-test bands and caps", 50, "BAND_CAPS"),
    ("Technical rubric parameters", 47, "PARAMETERS"),
    ("Error codes and stage policy", 57, "ZError"),
    ("API endpoints, schemas, scopes", 59, "Gateway"),
    ("Retention periods", 55, "RetentionEngine"),
    ("Access policy (roles x actions)", 55, "AccessController"),
    ("Alert rules and SLOs", 61, "ALERT_RULES"),
    ("Log streams and schemas", 61, "LOG_STREAMS"),
]

GLOSSARY = [
    ("NRS", "normalised round score 0-100: 50 = a round's minimum bar, 70 = its advance bar", 51, "normalize"),
    ("Hiring fit", "weighted NRS over completed rounds, with a 90% interval and fit band", 51, "HiringFitCalculator"),
    ("Weight profile", "per-role round weights; an experience band shifts 0.05 between two rounds", 51,
     "WEIGHT_PROFILES"),
    ("Gate G1-G4", "integrity hold, must-pass cap, evidence conflict, provisional fit", 51, "GATES"),
    ("Decision score", "hiring fit minus the risk penalty (integrity + conflict, capped at 15)", 52, "RiskAssessor"),
    ("FRA-1.0 / FRA-1.1", "decision policy versions: fixed 70/60 bars, then margin bars around 65", 54, "POLICY_V11"),
    ("Rules R1-R9", "overrides, score bands, caps and guards that pick the category", 52, "RULES"),
    ("Integrity tag", "CLEAR / LOW / MEDIUM / HIGH from the integrity risk score", 49, "RISK_BANDS"),
    ("Demonstrated level", "technical level shown in answers; minus the band bar it feeds the NRS", 47,
     "demonstrated_level"),
    ("Staircase", "adaptive difficulty policy of the technical interview", 46, "Staircase"),
    ("Band caps", "a machine-test score never claims a band its evidence does not support", 50, "BAND_CAPS"),
    ("ZError", "typed error with a ZE-xxx code, HTTP status and stage policy", 57, "ZError"),
    ("Refinement RM-xx", "in-memory fix of an upstream module, installed and fingerprinted", 57, "Refinements"),
    ("Consent gate", "no AI processing without recorded consent; a human alternative is offered", 55, "ConsentGate"),
    ("Envelope encryption", "per-object data key wrapped by a per-bucket key; crypto-shred on erasure", 55,
     "SecureVault"),
    ("Circuit breaker", "stops calling a failing engine and defers work to a job", 59, "CircuitBreaker"),
    ("Idempotency key", "client key that makes a retried POST safe (8-80 chars)", 59, "Gateway"),
    ("Tiered cache", "in-process + shared cache with versioned invalidation", 60, "TieredCache"),
    ("Trace", "W3C traceparent spans across gateway, AI service and engine stages", 61, "Tracer"),
    ("Decision audit log", "hash-chained, HMAC-signed decision records with Merkle checkpoints", 61,
     "DecisionAuditLog"),
]

NEW_MODULE_CHECKLIST = [
    "one file per day in its stage package (ai_platform/ from Day 55), named after the task, its JSON in "
    "data/<stage>_data/day_NN/ and a row in utils/layout.py; never change what an earlier day computes",
    "module docstring: title, what it builds on, the deliverables, a Usage block, exit codes",
    "constants VERSION, SPEC_ID / SCHEMA_ID, OUT_FILE, AS_OF at the top; SetupError for missing inputs",
    "load earlier days by path (find_root + importlib), not by sys.path; reuse Day 61 _install_aliases",
    "a default command that writes one JSON artefact with a top-level 'schema' id; deterministic seeds",
    "read-only flags for exploration (--candidate, --module ...) and a --selftest; exit 0 / 1 / 2",
    "add a CLAIMS entry here for every number the report states, and re-run this builder",
]

TEMPLATE = '''"""
Day NN - <task title>
=====================
Zecpath AI Recruitment Platform. <what this day adds, what it builds on>

Usage
-----
  python <module>.py              # full build -> <artefact>.json
  python <module>.py --selftest

Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
VERSION = "1.0.0"
SPEC_ID = "zecpath/<artefact>/1.0"
OUT_FILE = "<artefact>.json"
AS_OF = "YYYY-MM-DD"
'''

FAQ = [
    ("Why does a module import an earlier day by file path?",
     "loading by path keeps every day runnable on its own (python <package>/<module>.py) exactly as delivered; "
     "utils/layout.py says where every day's file lives"),
    ("A command fails with 'not found - run that day's engine first'.",
     "an input artefact is missing or renamed; run --doctor, then see the known issues table"),
    ("Are the JSON artefacts byte-identical between runs?",
     "decisions and categories are; Day 50 timing drifts machine-test scores by up to 0.6 and measured latencies vary"),
    ("Which decision policy is live?", "FRA-1.1 (Day 54) behind the Day 59 decision API; FRA-1.0 is its baseline"),
    ("Does behaviour affect decisions?", "no: Day 48 behaviour is context only (weight 0); rule R7 guards it"),
    ("Where are candidate texts stored?", "in the Day 55 encrypted object store; the database keeps pointers"),
]


def onboarding(repo, smoke):
    path = []
    for step in LEARNING_PATH:
        mods = [repo.main_module(d) if isinstance(d, int) else (pick_modules(repo, d) or [None])[0]
                for d in step["days"]]
        loc = sum(m["code_lines"] for m in mods if m)
        path.append({"week": step["week"], "theme": step["theme"],
                     "modules": [m["id"] for m in mods if m], "code_lines": loc,
                     "reading_hours": round(loc / READ_LOC_PER_HOUR, 1), "goals": step["goals"]})
    late = [m for m in repo.modules if m["day"] >= 41]

    def share(pred, mods):
        return f"{sum(1 for m in mods if pred(m))}/{len(mods)}"
    conventions = {
        "module docstring": share(lambda m: m["has_docstring"], repo.modules),
        "Usage block in docstring": share(lambda m: bool(m["usage"]), repo.modules),
        "pure standard library": share(lambda m: not m["imports"]["third_party"], repo.modules),
        "Days 41+: --selftest": share(lambda m: m["has_selftest"], late),
        "Days 41+: VERSION constant": share(lambda m: "VERSION" in m["meta"], late),
        "Days 41+: OUT_FILE constant": share(lambda m: "OUT_FILE" in m["meta"], late),
        "Days 41+: SCHEMA_ID or SPEC_ID": share(lambda m: "SCHEMA_ID" in m["meta"] or "SPEC_ID" in m["meta"], late),
        "Days 41+: exit codes documented": share(lambda m: m["exit_codes_documented"], late),
        "Days 41+: SetupError": share(lambda m: any(c["name"] == "SetupError" for c in m["classes"]), late),
    }
    where = []
    for task, day, sym in WHERE_TO_CHANGE:
        f = repo.symbol(day, sym)
        where.append({"task": task, "day": day, "symbol": sym, "module": f[0] if f else None,
                      "line": f[2] if f else None})
    glossary = []
    for term, meaning, day, sym in GLOSSARY:
        f = repo.symbol(day, sym)
        glossary.append({"term": term, "meaning": meaning, "day": day, "symbol": sym,
                         "module": f[0] if f else None})
    return {"learning_path": path, "quickstart": smoke, "conventions": conventions, "where_to_change": where,
            "glossary": glossary, "checklist": NEW_MODULE_CHECKLIST, "template": TEMPLATE,
            "faq": [{"q": q, "a": a} for q, a in FAQ]}


# ---------------------------------------------------------------------------------------------------------------------
# 7) Build, checks, export
# ---------------------------------------------------------------------------------------------------------------------
def module_page(repo, m, g):
    return {k: m[k] for k in ("id", "day", "path", "title", "summary", "lines", "code_lines", "sha256_16", "usage",
                              "env_vars", "ports", "meta", "doc_coverage", "has_selftest")} | {
        "layer": layer_of(m["day"]),
        "cli_flags": [f["flag"] for f in m["cli_flags"]],
        "classes": [{"name": c["name"], "bases": c["bases"], "doc": c["doc"], "methods": len(c["methods"])}
                    for c in m["classes"]],
        "functions": len(m["functions"]), "public_functions": [f["name"] for f in m["functions"]
                                                              if not f["name"].startswith("_")][:40],
        "constants": [c["name"] for c in m["constants"]][:40], "constant_count": len(m["constants"]),
        "imports": m["imports"],
        "needs": sorted({e["to_module"] or e["to"] for e in repo.edges if e["from"] == m["id"]}),
        "reads": sorted({e["to"] for e in repo.edges if e["from"] == m["id"] and e["kind"] == "data"}),
        "used_by": sorted(g.inc[m["id"]], key=day_key(repo)),
        "writes": [a["path"] for a in repo.artefacts if a.get("producer") == m["id"]],
    }


def build(root=None, smoke=True):
    t0 = time.perf_counter()
    repo = Repo(find_root(root))
    arch = architecture(repo)
    g = build_graph(repo)
    ref = ReferenceScorer(repo)
    api, scoring, models = api_reference(repo), scoring_reference(repo, ref), data_models(repo)
    claims = [check_claim(repo, c) for c in CLAIMS]
    runtime = runtime_view(repo)
    setup = setup_guide(repo, arch)
    pages = [module_page(repo, m, g) for m in repo.modules]
    smoke_rows = run_smoke(repo) if smoke else []
    onb = onboarding(repo, smoke_rows)
    issues = known_issues(repo)
    unresolved_wf = [f"{s['stage']}: Day {r['day']} {r['symbol']}" for s in arch["workflow"]
                     for r in s["implemented_by"] if not r["module"]]
    unresolved_refs = [f"{w['task']}: Day {w['day']} {w['symbol']}" for w in onb["where_to_change"]
                       if not w["module"]] + [f"glossary {x['term']}: Day {x['day']} {x['symbol']}"
                                              for x in onb["glossary"] if not x["module"]]
    ver = scoring["reference_model"]["verification"]
    checks = [
        ("CH-01", "every module parses", not repo.parse_errors, f"{len(repo.modules)} modules"),
        ("CH-02", "every code dependency resolves", all(e["to_module"] for e in repo.edges if e["kind"] == "code"),
         f"{arch['graph']['code_edges']} code edges"),
        ("CH-03", "data dependencies resolve or are documented as known issues",
         all(any(m["expected"] in i["issue"] for i in issues) for m in repo.missing),
         f"{arch['graph']['data_edges']} data edges, {len(repo.missing)} missing (documented)"),
        ("CH-04", "dependency graph is acyclic", arch["graph"]["acyclic"], f"{arch['graph']['nodes']} nodes"),
        ("CH-05", "every documented claim holds", all(c["holds"] for c in claims),
         f"{sum(c['holds'] for c in claims)}/{len(claims)} claims"),
        ("CH-06", "reference scorer reproduces Day 51 NRS and fits", ver["nrs"].split("/")[0] == ver["nrs"].split(
            "/")[1] and ver["fit"] == f"{ver['candidates']}/{ver['candidates']}", f"NRS {ver['nrs']}, fit {ver['fit']}"),
        ("CH-07", "reference scorer reproduces Day 52 decisions",
         all(ver[k] == f"{ver['candidates']}/{ver['candidates']}" for k in ("decision_score", "category", "rule")),
         f"score {ver['decision_score']}, category {ver['category']}, rule {ver['rule']}"),
        ("CH-08", "FRA-1.1 decision lines match Day 54", ver["fra11_lines"] == f"{ver['candidates']}/{ver['candidates']}",
         ver["fra11_lines"]),
        ("CH-09", "API reference consistent (schemas defined, paths in OpenAPI)", not api["problems"],
         f"{len(api['endpoints'])} endpoints" + (f"; {api['problems']}" if api["problems"] else "")),
        ("CH-10", "data model entities map to real tables / schemas", not models["problems"],
         f"{len(models['entities'])} entities, {len(models['tables'])} tables"),
        ("CH-11", "workflow, glossary and change-map symbols exist", not unresolved_wf and not unresolved_refs,
         "; ".join(unresolved_wf + unresolved_refs) or "all found"),
        ("CH-12", "quick-start commands pass (or hit a documented known issue)",
         all(r["status"] != "fail" for r in smoke_rows),
         ("skipped" if not smoke else ", ".join(f"{r['id']} {r['status']}" for r in smoke_rows))),
        ("CH-13", "module catalogue complete (page, layer, title) for every scanned module",
         len(pages) == len(repo.modules) and all(p["layer"] and p["title"] for p in pages),
         f"{len(pages)} pages; no module docstring: {', '.join(m['id'] for m in repo.modules if not m['has_docstring'])}"),
    ]
    checks = [{"id": i, "check": c, "passed": bool(ok), "detail": d} for i, c, ok, d in checks]
    cov_pub = sum(m["doc_coverage"]["public"] for m in repo.modules)
    cov_doc = sum(m["doc_coverage"]["documented"] for m in repo.modules)
    out = {
        "schema": SPEC_ID, "version": VERSION, "as_of": AS_OF, "release": RELEASE,
        "title": "Zecpath AI - Day 62 documentation master file: technical handbook, system architecture "
                 "documentation, developer onboarding guide",
        "builds_on": "Days 4-61 (read with ast and json; nothing upstream is edited or imported)",
        "summary": {
            "days_with_code": len({m["day"] for m in repo.modules}), "modules": len(repo.modules),
            "artefacts": len(repo.artefacts),
            "code_lines": sum(m["code_lines"] for m in repo.modules),
            "classes": sum(len(m["classes"]) for m in repo.modules),
            "functions": sum(len(m["functions"]) for m in repo.modules),
            "constants": sum(len(m["constants"]) for m in repo.modules),
            "docstring_coverage": round(cov_doc / cov_pub, 3), "dependency_edges": len(repo.edges),
            "critical_path_length": arch["graph"]["critical_path_length"],
            "endpoints": len(api["endpoints"]), "error_codes": len(api["error_codes"]),
            "tables": len(models["tables"]), "json_schemas": len(models["schemas"]),
            "claims": f"{sum(c['holds'] for c in claims)}/{len(claims)}",
            "scoring_reproduced": {k: ver[k] for k in ("nrs", "fit", "decision_score", "category", "rule",
                                                       "fra11_lines")},
            "quickstart": dict(collections.Counter(r["status"] for r in smoke_rows)),
            "known_issues": len(issues), "checks_passed": f"{sum(c['passed'] for c in checks)}/{len(checks)}",
        },
        "handbook": {"modules": pages, "api": api, "scoring": scoring,
                     "data_models": models, "claims": claims,
                     "doc_quality": {"by_layer": {x["id"]: x["doc_coverage"] for x in arch["layers"]},
                                     "no_docstring": [m["id"] for m in repo.modules if not m["has_docstring"]],
                                     "no_usage": [m["id"] for m in repo.modules if not m["usage"]]}},
        "architecture": arch | {"runtime": runtime, "setup_and_deployment": setup,
                                "doctor": doctor(repo), "manifest": manifest(repo)},
        "onboarding": onb | {"known_issues": issues},
        "checks": checks,
        "build_seconds": round(time.perf_counter() - t0, 1),
    }
    return out, repo


def verify(repo, built):
    """Drift report: claims against the code now, and files changed since the handbook was built."""
    claims = [check_claim(repo, c) for c in CLAIMS]
    now = manifest(repo)["sha256_16"]
    then = built["architecture"]["manifest"]["sha256_16"]
    changed = sorted(p for p in now if then.get(p) not in (None, now[p]))
    added = sorted(set(now) - set(then))
    removed = sorted(set(then) - set(now))
    stale = sorted({m["id"] for m in repo.modules if m["path"] in changed})
    return {"claims": claims, "claims_hold": all(c["holds"] for c in claims), "changed": changed, "added": added,
            "removed": removed, "stale_pages": stale, "in_sync": not (changed or added or removed)}


def md_table(rows, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |\n" for r in rows)


def export_markdown(out, folder):
    """The handbook as a small docs-as-code site: one page per chapter plus one page per module."""
    os.makedirs(os.path.join(folder, "modules"), exist_ok=True)
    hb, ar, onb = out["handbook"], out["architecture"], out["onboarding"]
    pages = {}
    pages["index.md"] = (f"# Zecpath AI Technical Handbook\n\n{out['release']} - generated {out['as_of']} by "
                         f"Day 62 v{out['version']}\n\n" + md_table([{"item": k, "value": v} for k, v in
                                                                     out["summary"].items()], ["item", "value"])
                         + "\n- [Architecture](architecture.md)\n- [API](api.md)\n- [Scoring](scoring.md)\n"
                           "- [Data models](data-models.md)\n- [Setup and deployment](setup.md)\n"
                           "- [Onboarding](onboarding.md)\n")
    lines = ["# System architecture\n", md_table(ar["layers"], ["id", "name", "days", "modules", "code_lines", "role"]),
             "\n## Dependency graph\n\n```mermaid\ngraph LR\n"]
    for e in ar["graph"]["edge_list"]:
        if e["to_module"]:
            a, b = e["from"].replace(":", "_"), e["to_module"].replace(":", "_")
            lines.append(f"  {a} {'-->' if e['kind'] == 'code' else '-.->'} {b}\n")
    lines.append("```\n\n## Critical path\n\n" + " -> ".join(ar["graph"]["critical_path"]) + "\n")
    lines.append("\n## Candidate workflow\n\n" + md_table(
        [{"stage": s["stage"], "api": s["api"], "implemented by": ", ".join(
            f"Day {r['day']} {r['symbol']}" for r in s["implemented_by"])} for s in ar["workflow"]],
        ["stage", "api", "implemented by"]))
    pages["architecture.md"] = "".join(lines)
    pages["api.md"] = "# API reference\n\n" + md_table(hb["api"]["endpoints"], [
        "id", "method", "path", "service", "mode", "request", "response", "slo_p95_ms"]) + "\n## Error codes\n\n" + \
        md_table(hb["api"]["error_codes"], ["code", "http", "kind", "retryable", "title"])
    ver = hb["scoring"]["reference_model"]["verification"]
    pages["scoring.md"] = "# Scoring logic\n\n" + md_table(
        [{"id": s["id"], "name": s["name"], "day": s["day"], "formula": s["formula"]} for s in hb["scoring"]["chain"]],
        ["id", "name", "day", "formula"]) + "\n## Reference model vs recorded results\n\n" + md_table(
        ver["rows"], ["candidate", "role", "fit", "recorded_fit", "decision_score", "category", "rule", "all_match"])
    er = ["# Data models\n\n```mermaid\nerDiagram\n"]
    for link in hb["data_models"]["links"]:
        rel_ = "||--||" if link["cardinality"] == "1:1" else "||--o{"
        er.append(f"  {link['to']} {rel_} {link['from']} : {link['column']}\n")
    er.append("```\n\n" + md_table([{"table": t["table"], "primary_key": ", ".join(t["primary_key"]),
                                     "columns": len(t["columns"]), "personal_data": t["personal_data"],
                                     "purpose": t["purpose"]} for t in hb["data_models"]["tables"]],
                                   ["table", "primary_key", "columns", "personal_data", "purpose"]))
    pages["data-models.md"] = "".join(er)
    st = ar["setup_and_deployment"]
    pages["setup.md"] = ("# Setup and deployment\n\n" + md_table(ar["doctor"], ["id", "check", "status", "detail"])
                         + "\n## Environment variables\n\n" + md_table(st["env_vars"], ["name", "days", "purpose"])
                         + "\n## Rebuild order\n\n" + md_table(st["rebuild_order"], ["module", "writes",
                                                                                       "build_seconds"]))
    pages["onboarding.md"] = ("# Developer onboarding\n\n" + md_table(onb["learning_path"], [
        "week", "theme", "modules", "reading_hours"]) + "\n## Quick start\n\n" + md_table(
        onb["quickstart"], ["id", "command", "folder", "status", "learn"]) + "\n## Where to change\n\n" + md_table(
        onb["where_to_change"], ["task", "day", "symbol", "module", "line"]) + "\n## Known issues\n\n" + md_table(
        onb["known_issues"], ["id", "source", "issue", "fix"]))
    for m in hb["modules"]:
        pages[f"modules/{m['id'].replace(':', '-')}.md"] = (
            f"# Day {m['day']} - {m['title']}\n\n`{m['path']}` ({m['code_lines']} code lines, layer {m['layer']})\n\n"
            f"{m['summary']}\n\n## Usage\n\n" + "".join(f"    {u['command']}\n" for u in m["usage"]) +
            f"\n## Needs\n\n{', '.join(m['needs']) or '-'}\n\n## Used by\n\n{', '.join(m['used_by']) or '-'}\n\n"
            f"## Classes\n\n" + md_table(m["classes"], ["name", "bases", "methods", "doc"]))
    for name, text in pages.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return sorted(pages)


# ---------------------------------------------------------------------------------------------------------------------
# 8) CLI views
# ---------------------------------------------------------------------------------------------------------------------
def pick_modules(repo, spec):
    day, _, stem = spec.partition(":")
    mods = repo.day_modules(int(day)) if day.isdigit() else []
    return [m for m in mods if not stem or m["id"].split(":")[1].startswith(stem)]


def show_module(repo, spec):
    g = build_graph(repo)
    mods = pick_modules(repo, spec)
    if not mods:
        print(f"no module for {spec!r}")
        return 1
    for m in mods:
        p = module_page(repo, m, g)
        print(f"Day {p['day']} [{p['layer']}] {p['title']}\n  {p['path']}  ({p['code_lines']} code lines, "
              f"docstring coverage {p['doc_coverage']['share']:.0%})\n  {p['summary']}")
        for u in p["usage"]:
            print(f"    {u['command']:<70} {u['note']}")
        print(f"  classes   : {', '.join(c['name'] for c in p['classes']) or '-'}")
        print(f"  constants : {', '.join(p['constants'][:16]) or '-'}")
        print(f"  needs     : {', '.join(p['needs']) or '-'}")
        print(f"  used by   : {', '.join(p['used_by']) or '-'}")
        print(f"  writes    : {', '.join(p['writes']) or '-'}\n")
    return 0


def show_impact(repo, day):
    r = impact(repo, day)
    print(f"Changing Day {day} affects {len(r['modules'])} module(s); re-run in this order:")
    for n in r["modules"]:
        print(f"  {n}")
    print(f"artefacts to rebuild: {len(r['artefacts_to_rebuild'])}")
    for a in r["artefacts_to_rebuild"]:
        print(f"  {a}")
    print(f"handbook claims to re-check: {', '.join(r['claims']) or '-'}")
    return 0


def show_find(repo, name):
    hits = []
    for m in repo.modules:
        for c in m["classes"]:
            if name.lower() in c["name"].lower():
                hits.append((m, "class", c["name"], c["line"]))
            hits += [(m, "method", f"{c['name']}.{x}", c["line"]) for x in c["methods"] if x.lower() == name.lower()]
        hits += [(m, "function", f["name"], f["line"]) for f in m["functions"] if name.lower() in f["name"].lower()]
        hits += [(m, "constant", c["name"], c["line"]) for c in m["constants"] if name.lower() in c["name"].lower()]
    for m, kind, n, line in hits[:60]:
        print(f"  Day {m['day']:>2}  {kind:<9} {n:<40} {m['path']}:{line}")
    print(f"{len(hits)} match(es)")
    return 0 if hits else 1


def show_score(repo, cid):
    ref = ReferenceScorer(repo)
    case = recorded_case(repo, cid)
    f = ref.fit(case["role"], case["band"], case["natives"])
    d = ref.decide(f, case["integrity"])
    print(f"{cid}  role {case['role']}  band {case['band']}  integrity {case['integrity'] or 'not assessed'}")
    for r, nat in case["natives"].items():
        if nat is None:
            print(f"  {r:<13} not applicable / not taken")
            continue
        print(f"  {r:<13} native {nat:>7}  -> NRS {f['nrs'].get(r, '-'):>5}  weight {f['weights'][r]:.2f}")
    print(f"  hiring fit {f['fit']} ({f['band']}), recorded {case['recorded_fit']}; G3 {f['g3']} (gap {f['gap']})")
    print(f"  decision score {f['fit']} - {d['penalty']} = {d['decision_score']} -> {d['category']} by {d['rule']}")
    print(f"  recorded Day 52: {case['recorded_decision']}")
    print(f"  FRA-1.1 lines (sd {case['sd_fra11']}): {ref.lines_fra11(case['sd_fra11'])}, "
          f"recorded {case['recorded_lines_fra11']}")
    same = d["category"] == case["recorded_decision"]["category"] and d["rule"] == case["recorded_decision"]["rule"]
    print("  reference model and engine agree" if same else "  MISMATCH: documentation and engine disagree")
    return 0 if same else 1


# ---------------------------------------------------------------------------------------------------------------------
# 9) Self-test
# ---------------------------------------------------------------------------------------------------------------------
def selftest(root=None):
    results = []

    def t(name, ok, detail=""):
        results.append({"test": name, "passed": bool(ok), "detail": str(detail)[:160]})

    src = ('X = ("41 to 60 Days", "Day 52", "a.py")\nY = {"k": ("Day 35", "b.json", "x", None)}\n'
           'Z = ("Day 20", os.path.join("File 1", "c.py"))\nW = ("41 to 60 Days", "Day 42")\n'
           'V = ("61 to 70 Days", "61", "d.py")\nU = ("not", "a ref")\n')
    refs = path_refs(ast.parse(src))
    got = sorted(((r["block"], r["folder"], r["file"]) for r in refs), key=str)
    t("path_refs finds block/day/file, os.path.join and folder-only refs", got == sorted([
        ("41 to 60 Days", "Day 52", "a.py"), (None, "Day 35", "b.json"), (None, "Day 20", "File 1/c.py"),
        ("41 to 60 Days", "Day 42", None), ("61 to 70 Days", "61", "d.py")], key=str), got)
    v = partial_literal(ast.parse('{"a": f"x{y}", "b": [1, lambda c: c], "c": (1.5, "s")}').body[0].value)
    t("partial_literal keeps literals and marks code",
      norm(v) == {"a": "x{y}", "b": [1, "<lambda>"], "c": [1.5, "s"]}, v)
    g = Graph(["a", "b", "c", "d"], [("a", "b"), ("b", "c"), ("a", "c"), ("d", "c")])
    t("graph order puts dependencies first", g.order(lambda n: n) == ["c", "b", "a", "d"], g.order(lambda n: n))
    t("graph closure and reverse closure", g.closure("a") == {"b", "c"} and g.closure("c", True) == {"a", "b", "d"})
    t("longest chain", g.longest_chain("a", lambda n: n) == ["a", "b", "c"], g.longest_chain("a", lambda n: n))
    cyc = Graph(["a", "b"], [("a", "b"), ("b", "a")])
    t("cycle detected (order shorter than nodes)", len(cyc.order(lambda n: n)) == 0)
    cols, pk = parse_columns("a TEXT, b INTEGER, c TEXT, PRIMARY KEY (a, b)")
    t("table columns and composite key", [c["name"] for c in cols] == ["a", "b", "c"] and pk == ["a", "b"], pk)
    u = usage_of("Usage\n  python x.py --demo E01   # one candidate\n  python x.py\n")
    t("usage lines parsed", [x["command"] for x in u] == ["python x.py --demo E01", "python x.py"], u)
    tree = ast.parse('CFG = {"server": {"port": 8044, "key_env": "ZECPATH_API_KEY"}}\nimport os\n'
                     'R = os.environ.get("ZECPATH60_ROLE")\n')
    env ={n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
           and ENV_NAME.match(n.value)}
    t("environment variable names found in config dicts and environ calls",
      env == {"ZECPATH_API_KEY", "ZECPATH60_ROLE"}, env)
    try:
        out, repo = build(root, smoke=False)
    except SetupError as e:
        t("build", False, e)
        return results
    t("build checks pass (without quick-start)", all(c["passed"] for c in out["checks"]),
      [c["id"] for c in out["checks"] if not c["passed"]])
    out2, _ = build(root, smoke=False)
    a, b = dict(out), dict(out2)
    a.pop("build_seconds"), b.pop("build_seconds")
    t("build is deterministic", json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True))
    ref = ReferenceScorer(repo)
    anchors_ok = all(ref.nrs(r, x) == float(y) for r, v in ref.rounds.items() for x, y in v["anchors"])
    t("reference NRS hits every anchor exactly", anchors_ok)
    mono = all(ref.nrs("technical", x / 10) <= ref.nrs("technical", (x + 1) / 10) for x in range(-40, 20))
    t("reference NRS is monotonic", mono)
    wrong = dict(CLAIMS[0], expect={"select_at": 75.0, "reject_below": 60.0})
    t("a wrong claim is caught (drift detection works)", not check_claim(repo, wrong)["holds"])
    fake = json.loads(json.dumps(out))
    first = next(iter(fake["architecture"]["manifest"]["sha256_16"]))
    fake["architecture"]["manifest"]["sha256_16"][first] = "0" * 16
    v = verify(repo, fake)
    t("verify flags a changed file and its stale page", first in v["changed"] and not v["in_sync"], v["changed"][:2])
    t("verify is clean right after a build", verify(repo, out)["in_sync"])
    with tempfile.TemporaryDirectory() as tmp:
        pages = export_markdown(out, tmp)
        t("markdown export writes chapters and module pages",
          {"index.md", "architecture.md", "api.md", "scoring.md", "setup.md", "onboarding.md"} <= set(pages)
          and sum(p.startswith("modules/") for p in pages) == len(repo.modules), len(pages))
    imp = impact(repo, 51)
    t("impact of Day 51 reaches Day 52 and Day 61", any(n.startswith("52:") for n in imp["modules"])
      and any(n.startswith("61:") for n in imp["modules"]), len(imp["modules"]))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zecpath AI Day 62 - documentation master file")
    ap.add_argument("--root", help="project folder (zecpath-ai-hiring-platform)")
    ap.add_argument("--out", default=None, help="output JSON path")
    ap.add_argument("--no-smoke", action="store_true", help="skip the quick-start commands in the full build")
    ap.add_argument("--module", help="module page: day number, optionally day:stem")
    ap.add_argument("--impact", type=int, help="change impact of a day")
    ap.add_argument("--find", help="where a class / function / constant is defined")
    ap.add_argument("--score", help="reference scoring model for a demo candidate (T01-T05, C01, C02)")
    ap.add_argument("--doctor", action="store_true", help="setup check")
    ap.add_argument("--verify", action="store_true", help="claims and manifest vs the current code")
    ap.add_argument("--smoke", action="store_true", help="run the onboarding quick-start commands")
    ap.add_argument("--export", metavar="DIR", help="write the handbook as Markdown pages")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.selftest:
            res = selftest(a.root)
            for r in res:
                print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['test']}" + (f"  ({r['detail']})"
                                                                                 if not r["passed"] else ""))
            print(f"{sum(r['passed'] for r in res)}/{len(res)} self-tests passed")
            return 0 if all(r["passed"] for r in res) else 1
        if a.module or a.impact is not None or a.find or a.score or a.doctor or a.smoke:
            repo = Repo(find_root(a.root))
            if a.module:
                return show_module(repo, a.module)
            if a.impact is not None:
                return show_impact(repo, a.impact)
            if a.find:
                return show_find(repo, a.find)
            if a.score:
                return show_score(repo, a.score)
            if a.doctor:
                rows = doctor(repo)
                for r in rows:
                    print(f"  {r['id']:<4} {r['status']:<7} {r['check']:<42} {r['detail']}")
                for k in known_issues(repo):
                    if k["source"].startswith("detected"):
                        print(f"\n  {k['id']}: {k['issue']}\n  affected standalone: {', '.join(k['affected'])}"
                              f"\n  fix: {k['fix']}")
                return 1 if any(r["status"] == "error" for r in rows) else 0
            rows = run_smoke(repo)
            for r in rows:
                print(f"  {r['id']}  {r['status']:<11} {r['seconds']:>6.1f}s  Day {r['day']:<3} {r['command']}")
                if r["error"]:
                    print(f"        {r['error']}")
            return 1 if any(r["status"] == "fail" for r in rows) else 0
        out_path = a.out or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_62"), OUT_FILE)
        if a.verify:
            repo = Repo(find_root(a.root))
            with open(out_path, encoding="utf-8") as f:
                built = json.load(f)
            v = verify(repo, built)
            for c in v["claims"]:
                print(f"  [{'ok' if c['holds'] else 'DRIFT'}] {c['id']} {c['text']}" +
                      ("" if c["holds"] else f"  (found {c['found']})"))
            print(f"files changed since the build: {len(v['changed'])}, added {len(v['added'])}, "
                  f"removed {len(v['removed'])}; stale module pages: {', '.join(v['stale_pages']) or '-'}")
            return 0 if v["claims_hold"] and v["in_sync"] else 1
        out, repo = build(a.root, smoke=not a.no_smoke)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        if a.export:
            pages = export_markdown(out, a.export)
            print(f"wrote {len(pages)} Markdown pages to {a.export}")
        s = out["summary"]
        print(f"{s['modules']} modules, {s['artefacts']} artefacts, {s['code_lines']} code lines, "
              f"{s['dependency_edges']} dependency edges; claims {s['claims']}; scoring reproduced "
              f"{s['scoring_reproduced']}; quick-start {s['quickstart']}")
        for c in out["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']} {c['check']}  ({c['detail']})")
        print(f"-> {out_path} ({out['build_seconds']} s)")
        return 0 if all(c["passed"] for c in out["checks"]) else 1
    except SetupError as e:
        print(f"setup error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
