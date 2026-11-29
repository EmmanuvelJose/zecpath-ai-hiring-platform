"""
runner.py

Runs the Day 1-70 modules from one place and records every run as an AI activity (utils/logger.py ->
logs/ai_activity.jsonl and logs/ai_system.log). main.py exposes it on the command line:

    python main.py list                          # every module: day, package, file, self-test
    python main.py run 47 --gold                 # a day's main module with its own arguments
    python main.py run technical_scoring_engine --selftest
    python main.py selftest [DAY ...]            # every module's self-test (or an import check)
    python main.py rebuild [FROM [TO]]           # regenerate the data/<stage>_data/day_NN artefacts in day order

The day modules are scripts: each one runs in its own process from its package folder, exactly as it ran from its
day folder (later days load earlier ones by file path). The Day 3 modules are a package and run with -m from the
project root.
"""

import ast
import concurrent.futures as cf
import os
import re
import shutil
import subprocess
import sys
import time

from utils import layout
from utils.logger import get_logger, log_ai_event

logger = get_logger(__name__)

SELFTEST_TIMEOUT_S = 1800
# Commands that rebuild a day's artefacts in its data folder ({data} = layout.data_dir(day)). A day not listed rebuilds with its
# main module's default command. Days 1-39 are kept as delivered unless asked for: their files do not depend on other
# days' code, and Day 36's sample predates its final code.
BUILD = {
    12: [("semantic_matching_engine", [])],
    14: [("candidate_ranking_system", [])],
    17: [("ats_testing", [])],
    18: [("ats_engine_optimized", [])],
    19: [("ats_documentation", [])],
    20: [("ats_production_system", []), ("ATS_AI_System", [])],
    22: [("hr_screening_dataset", [])],
    23: [("transcript_data_architecture", [])],
    24: [("clean_transcript_processor", []), ("stt_accuracy_test_report", [])],
    25: [("structured_answer_format", []), ("answer_understanding_engine", [])],
    26: [("per_question_score_breakdown", []), ("final_screening_score_object", []), ("screening_scoring_engine", [])],
    27: [("confidence_sentiment_analyzer", ["--json", "{data}/behavioral_indicators_report.json"])],
    28: [("screening_report_builder", ["--out", "{data}/sample_screening_reports", "--formats", "json,md,html,txt"])],
    29: [("conversation_flow_engine", ["--export-config", "{data}/conversation_flow_config.json"]),
         ("conversation_flow_engine", ["--results", "{data}/conversation_simulation_results.json"])],
    30: [("screening_optimization_suite", [])],
    31: [("edge_case_failure_handling", [])],
    32: [("ai_screening_system", [])],
    33: [("hr_interview_engine", [])],
    34: [("dynamic_followup_engine", [])],
    35: [("communication_scoring_model", ["--json", "{data}/communication_score_samples.json", "--quiet"])],
    36: [("confidence_stress_analyzer", ["--json", "{data}/behavioral_signals_sample.json", "--quiet"])],
    37: [("hr_interview_scoring_engine", ["--json", "{data}/hr_score_reports.json"])],
    38: [("aptitude_logic_engine", ["--json", "{data}/aptitude_reports.json"])],
    39: [("interview_summary_generator", ["--json", "{data}/interview_summary_reports.json"])],
}
NOT_BUILT = {6, 8, 9, 10, 11, 13, 15, 16, 21}    # no artefact-writing command (library / demo printing only)
LAST_DAY = max(day for day, _, _ in layout.FILES)
DEFAULT_REBUILD = (40, LAST_DAY)
# Day 54's report was also delivered under a second name that Days 61-69 read (Day 64 K-01 / IM-20); a rebuild
# refreshes both so every later day reads the same Day 54 report.
COPIES = {54: [("optimization_report.json", "optimization_refinement_report.json")]}


def _source(path):
    with open(layout.abspath(path), encoding="utf-8", errors="replace") as f:
        return f.read()


_FACTS = {}       # path -> (has a __main__ guard, takes --selftest, size): read from a module's source once per process


def _facts(path):
    """What the runner needs to know from a module's source. The sources are large (about 100,000 lines in all), so
    a file is parsed only when a caller needs that module, and at most once per process."""
    if path not in _FACTS:
        src = _source(path)
        try:
            tree = ast.parse(src)
            main_guard = any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test) for n in tree.body)
            selftest = any(isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args
                           and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--selftest"
                           for n in ast.walk(tree))
        except SyntaxError:
            main_guard = selftest = False
        _FACTS[path] = (main_guard, selftest, len(src.encode("utf-8")))
    return _FACTS[path]


def _is_module(path):
    name = os.path.basename(path)
    return name.endswith(".py") and name != "__init__.py" and not path.startswith("tests/")


def _module(day, legacy, path):
    main_guard, selftest, size = _facts(path)
    return {"day": day, "path": path, "name": os.path.basename(path)[:-3],
            "package": path.split("/")[0] if "/" in path else "", "selftest": selftest, "main_guard": main_guard,
            "bytes": size, "as_package": day == 3 or legacy is None, "legacy": legacy}


def modules(day=None):
    """Every Python module of the internship (not tests, not __init__), or only the modules of one day: day, path,
    name, package, how it runs."""
    return [_module(d, legacy, path) for d, legacy, path in layout.files(day) if _is_module(path)]


def main_module(day):
    """The day's main module: the largest one that sat directly in its day folder (as the Day 62 handbook picks)."""
    mods = modules(day)
    direct = [m for m in mods if m["legacy"] and m["legacy"].count("/") == 2] or mods
    return max(direct, key=lambda m: m["bytes"]) if direct else None


def resolve(target):
    """A module from a day number ('47'), a module name ('technical_scoring_engine') or a path."""
    if str(target).isdigit():
        day = int(target)
        if not LAST_DAY >= day >= 1:
            raise ValueError(f"there is no Day {target}: the internship has Days 1-{LAST_DAY}")
        m = main_module(day)
        if m is None:
            raise ValueError(f"Day {target} has no Python module (its deliverable is a report)")
        return m
    stem = os.path.splitext(os.path.basename(str(target).replace("\\", "/")))[0]
    hits = [row for row in layout.files() if _is_module(row[2]) and os.path.basename(row[2])[:-3] == stem]
    if not hits:
        raise ValueError(f"unknown module {target!r}: use 'python main.py list'")
    return _module(*hits[0])


def command(mod, args=()):
    """(argv, cwd) for running one module."""
    if mod["as_package"]:
        dotted = mod["path"][:-3].replace("/", ".")
        return [sys.executable, "-X", "utf8", "-m", dotted] + list(args), layout.PROJECT_ROOT
    path = layout.abspath(mod["path"])
    return [sys.executable, "-X", "utf8", path] + list(args), os.path.dirname(path)


def _env():
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def run(target, args=(), capture=False, timeout=None):
    """Run one module with its own arguments; the run is logged as an AI activity. Returns (exit code, output)."""
    mod = resolve(target)
    argv, cwd = command(mod, args)
    log_ai_event(mod["package"] or "main", mod["name"], "started", day=mod["day"], args=" ".join(args))
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(argv, cwd=cwd, env=_env(), timeout=timeout, text=True, encoding="utf-8",
                            errors="replace", capture_output=capture)
        rc, out = cp.returncode, ((cp.stdout or "") + (cp.stderr or "") if capture else "")
    except subprocess.TimeoutExpired:
        rc, out = "timeout", ""
    secs = round(time.perf_counter() - t0, 2)
    last = next((x.strip() for x in reversed(out.splitlines()) if x.strip()), "") if capture else ""
    log_ai_event(mod["package"] or "main", mod["name"], "ok" if rc == 0 else "failed", day=mod["day"],
                 args=" ".join(args), exit_code=rc, seconds=secs, **({"last_line": last[:200]} if last else {}))
    return rc, out


def check(mod, timeout=SELFTEST_TIMEOUT_S):
    """A module's built-in self-test, else an import check (main-guarded scripts), else a compile check."""
    t0 = time.perf_counter()
    if mod["selftest"]:
        kind, args = "self-test", ["--selftest"]
        argv, cwd = command(mod, args)
    elif mod["main_guard"] or mod["as_package"]:
        kind = "import"
        if mod["as_package"]:
            argv, cwd = [sys.executable, "-c", f"import {mod['path'][:-3].replace('/', '.')}"], layout.PROJECT_ROOT
        else:
            path = layout.abspath(mod["path"])
            code = ("import importlib.util,sys;sys.path.insert(0,sys.argv[2]);"
                    "s=importlib.util.spec_from_file_location('zecpath_import_check',sys.argv[1]);"
                    "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)")
            argv, cwd = [sys.executable, "-c", code, path, os.path.dirname(path)], os.path.dirname(path)
    else:
        kind = "compile"
        try:
            compile(_source(mod["path"]), mod["path"], "exec")
            ok, rc, out = True, 0, ""
        except SyntaxError as e:
            ok, rc, out = False, 1, str(e)
        return {**mod, "check": kind, "ok": ok, "exit_code": rc, "seconds": 0.0, "last_line": out[:200]}
    try:
        cp = subprocess.run(argv, cwd=cwd, env=_env(), capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
        rc, out = cp.returncode, (cp.stdout or "") + (cp.stderr or "")
    except subprocess.TimeoutExpired:
        rc, out = "timeout", ""
    last = next((x.strip() for x in reversed(out.splitlines()) if x.strip()), "")
    return {**mod, "check": kind, "ok": rc == 0, "exit_code": rc, "seconds": round(time.perf_counter() - t0, 1),
            "last_line": last[:200]}


def selftest(days=None, workers=2, say=print):
    """Check every module (or the modules of the given days) in parallel worker processes; logged per module."""
    mods = [m for d in sorted(set(days)) for m in modules(d)] if days else modules()
    results = []
    with cf.ThreadPoolExecutor(workers) as ex:
        for r in ex.map(check, mods):
            results.append(r)
            log_ai_event(r["package"] or "main", r["name"], "ok" if r["ok"] else "failed", action_kind=r["check"],
                         day=r["day"], exit_code=r["exit_code"], seconds=r["seconds"])
            say(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['check']:<9} {r['seconds']:>7.1f} s  Day {r['day']:<3} {r['path']}"
                + ("" if r["ok"] else f"\n        {r['last_line']}"))
    return results


def build_steps(day):
    """(module name, args) for the commands that rebuild a day's artefacts."""
    if day in BUILD:
        steps = BUILD[day]
    elif day in NOT_BUILT:
        return []
    else:
        m = main_module(day)
        steps = [(m["name"], [])] if m and m["main_guard"] and m["day"] >= 40 else []
    data = layout.data_dir(day).replace("\\", "/")
    return [(name, [a.replace("{data}", data) for a in args]) for name, args in steps]


def rebuild(first=DEFAULT_REBUILD[0], last=DEFAULT_REBUILD[1], say=print):
    """Regenerate the artefacts of Days first..last in day order (later days read earlier days' artefacts)."""
    results = []
    for day in range(first, last + 1):
        for name, args in build_steps(day):
            say(f"Day {day}: {name} {' '.join(args)}".rstrip())
            t0 = time.perf_counter()
            rc, out = run(name, args, capture=True)
            last_line = next((x for x in reversed(out.splitlines()) if x.strip()), "")
            results.append({"day": day, "module": name, "args": args, "exit_code": rc,
                            "seconds": round(time.perf_counter() - t0, 1), "last_line": last_line[:200]})
            say(f"   exit {rc} in {results[-1]['seconds']} s  {last_line[:150]}")
        for src, dst in COPIES.get(day, []):
            folder = layout.data_dir(day)
            shutil.copyfile(os.path.join(folder, src), os.path.join(folder, dst))
            log_ai_event("data", "copy", "ok", day=day, source=src, target=dst)
            say(f"   {src} -> {dst}")
    return results


def describe():
    """Rows for 'python main.py list'."""
    return [f"Day {m['day']:>2}  {m['package'] + '/' if m['package'] else '':<14}{m['name']:<36}"
            f"{'self-test' if m['selftest'] else 'import' if m['main_guard'] or m['as_package'] else 'library'}"
            for m in sorted(modules(), key=lambda m: (m["day"], m["path"]))]


def day_numbers(tokens):
    """['40', '45-47'] -> [40, 45, 46, 47]. A token that is not a day of the internship or a range of days written
    smaller day first is an error: it must not select nothing (which callers read as 'every day')."""
    out = []
    for t in tokens:
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", str(t))
        lo, hi = (int(m.group(1)), int(m.group(2) or m.group(1))) if m else (0, 0)
        if not LAST_DAY >= hi >= lo >= 1:
            raise ValueError(f"not a day or a range of days (1-{LAST_DAY}, e.g. 8 or 40-50): {t!r}")
        out += list(range(lo, hi + 1))
    return out
