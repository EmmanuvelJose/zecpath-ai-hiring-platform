"""
Day 50 - Machine Test AI Design
===============================
Zecpath AI Recruitment Platform: an AI system that evaluates real-world technical skill through hands-on
machine tests. The candidate works in a browser IDE; the platform captures code snapshots, runs the code
in a sandbox, and scores the work with an explainable model. Nothing here rejects a candidate: the round
score goes to the Day 51 cross-round aggregation and a person decides.

One file covers the three Day 50 deliverables:

  1) Machine test AI framework     -> TEST_TYPES, METRICS, CAPTURE, ARCHITECTURE, SANDBOX_POLICY, TASKS
       Four test types (coding problem, debugging task, file-based task, mini system design) as
       language-neutral task specs with a Python adapter that really executes code. A subprocess runner
       with an audit-hook sandbox (no network, no processes, writes only inside the task folder,
       per-test timeouts) streams results; expected outputs never enter the sandbox.
  2) Task evaluation logic         -> capture_task(), evaluate_correctness(), measure_efficiency(),
                                      analyze_quality(), assess_approach(), timeliness()
       Correctness from weighted visible / edge / hidden tests (field-level credit for file outputs),
       efficiency from a size-doubling benchmark against the reference (runtime ratio + growth exponent),
       code quality from 15 AST / token rules with line evidence, problem-solving approach from the code
       snapshots and execution history (plan, verification habit, progress, task reasoning: debug
       localisation and root cause, design-note rubric).
  3) Scoring model for real-world tasks -> TYPE_WEIGHTS, BAND_CAPS, time curve, score_task(), score_session()
       Per-type component weights, a correctness-gated time factor, band requirements applied as score
       caps (Strong needs correct, maintainable and scalable code), role-weighted session score, confidence,
       integrity hand-off to the Day 49 reviewer and a Day 51 round object.

Evidence: 21 hand-written submissions with reviewer bands (gold set) and eight scripted candidate
sessions K1-K8 whose every run is a real execution. Day 49 is loaded by path (it brings Days 46-48);
its paste threshold and S5 signal format are reused, and its demo packets (if the JSON exists) give the
Day 47 technical-interview view for the five demo candidates.

Usage
-----
  python machine_test_engine.py                       # build -> machine_test_scoring_model.json
  python machine_test_engine.py --task C1 --variant c_brute     # evaluate one submission
  python machine_test_engine.py --file my_solution.py --task C1 # evaluate your own code
  python machine_test_engine.py --session K1          # replay one candidate session
  python machine_test_engine.py --report T03          # Day 46 demo candidate, Day 51 round object
  python machine_test_engine.py --tasks | --validate | --selftest

Exit codes: 0 success, 1 a self-test or validation check failed, 2 setup error. Pure standard library.
"""
import argparse
import ast
import difflib
import hashlib
import importlib.util
import io
import json
import math
import os
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tokenize
import uuid

VERSION = "1.0.0"
OUT_FILE = "machine_test_scoring_model.json"
SCHEMA_ID = "zecpath/machine-test-report/1.0"
MODEL_VERSION = "MTS-1.0"
DAY49_FILE = ("interview_ai", "integrity_detection_engine.py")
DAY49_JSON = ("data", "interview_ai_data", "day_49", "integrity_risk_model.json")


class SetupError(RuntimeError):
    pass


def _find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY49_FILE)):
            return c
    raise SetupError("Day 49 integrity_detection_engine.py not found (expected under 'interview_ai/')")


def _load_day49():
    path = os.path.join(_find_root(), *DAY49_FILE)
    spec = importlib.util.spec_from_file_location("zecpath_day49", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zecpath_day49"] = mod
    spec.loader.exec_module(mod)
    mod.__path_used__ = path
    return mod


try:
    d49 = _load_day49()
except SetupError as _exc:
    print(f"setup error: {_exc}")
    sys.exit(2)

d48, d47, d46 = d49.d48, d49.d47, d49.d46
AS_OF = d46.AS_OF


def _sha(text, n=16):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def _src(s):
    return s.strip("\n") + "\n"


# ---------------------------------------------------------------------------
# 1) Machine test AI framework: test types, metrics, capture, architecture
# ---------------------------------------------------------------------------
TEST_TYPES = {
    "coding": {"name": "Coding problem", "candidate_gets": "problem statement, function signature, 3 visible tests",
               "submits": "a function", "measures": "algorithm choice, edge cases, complexity",
               "evaluated_by": "visible + edge + hidden tests, size-doubling benchmark, static analysis"},
    "debugging": {"name": "Debugging task", "candidate_gets": "working-looking code with planted bugs and a failing "
                  "test report", "submits": "fixed code + a short root-cause note",
                  "measures": "fault localisation, minimal safe change, root-cause reasoning, no regressions",
                  "evaluated_by": "regression + hidden tests, diff against the starter (bug lines touched, lines "
                                  "changed), note rubric"},
    "file": {"name": "File-based task", "candidate_gets": "an input file format, an output contract and a sample file",
             "submits": "a function that reads a file and writes a file", "measures": "parsing, validation of "
             "malformed data, output contract, I/O hygiene", "evaluated_by": "files created in the task folder, "
             "field-level comparison of the written report, input-untouched and no-stray-file checks, benchmark"},
    "design": {"name": "Mini system design", "candidate_gets": "a small component brief (API, constraints, scale) and "
               "a design-note template", "submits": "a working component + a design note (<= 200 words)",
               "measures": "API correctness under scenarios, complexity, design trade-offs",
               "evaluated_by": "operation-sequence scenarios, benchmark, design-note rubric (8 key points)"},
}

METRICS = {
    "correctness": "share of weighted tests passed (visible 1, edge 1.5, hidden 2); file outputs get field-level credit",
    "efficiency": "0.6 x runtime-ratio score vs the reference at the largest common size + 0.4 x growth-exponent "
                  "score (log-log slope vs the reference; 25 when the size budget stops it early); capped by correctness when "
                  "outputs at scale differ",
    "code_quality": "100 minus capped penalties of 15 static rules (naming, size, nesting, complexity, docs, error "
                    "handling, idioms, formatting), each with line evidence",
    "approach": "problem-solving process from snapshots and runs: A1 plan / structure (debugging: fault "
                "localisation), A2 verification habit, A3 progress and recovery, A4 task reasoning",
    "timeliness": "time curve on active minutes (100 up to the expected time, linear to 60 at the limit), "
                  "weighted by correctness so a fast wrong answer earns no time credit",
}

CAPTURE = {
    "snapshot": {"when": ["autosave every 30 s when the buffer changed", "every run", "submit", "auto-submit at the limit"],
                 "fields": ["seq", "task", "t_min", "trigger", "sha", "lines", "chars", "added", "removed",
                            "paste_chars", "compiles"],
                 "storage": "content-addressed (sha256) in the evaluation store; diffs, not keystrokes"},
    "execution": {"when": ["candidate run (visible tests only)", "final evaluation (all tests)", "benchmark"],
                  "fields": ["seq", "task", "t_min", "kind", "snapshot_sha", "tests", "passed", "status_counts",
                             "per_test (status, credit, ms, error type and line, stdout tail)", "blocked_ops",
                             "wall_ms"],
                  "storage": "kept with the snapshot sha so any score can be re-run and audited"},
    "not_captured": ["keystroke timing", "clipboard contents (only the pasted length)", "webcam or audio (Day 49 owns "
                     "proctoring)", "other browser tabs"],
}

ARCHITECTURE = [
    ("L0", "Task bank", "language-neutral specs: statement, starter, tests (visible / edge / hidden), bench, rubric"),
    ("L1", "Workspace capture", "browser IDE: snapshots, run requests, paste lengths, pauses -> event log"),
    ("L2", "Sandbox executor", "fresh folder + subprocess per run; audit-hook policy; streamed results; timeouts"),
    ("L3", "Evaluators", "correctness, efficiency, quality, approach, timeliness - each returns score + evidence"),
    ("L4", "Scoring model", "type weights, time factor, band caps, role-weighted session score, confidence"),
    ("L5", "Outputs", "reviewer report, candidate feedback, Day 49 integrity hand-off, Day 51 round object"),
]

SANDBOX_POLICY = {
    "isolation": "one fresh temporary folder and one Python process (-I isolated mode, minimal environment) per run; "
                 "production adds a container / microVM with no network, CPU and memory quotas",
    "blocked": ["network (socket, ssl, http, urllib)", "processes (subprocess, os.system, exec, spawn, fork)",
                "native code (ctypes, _winapi)", "writes, renames and deletes outside the task folder"],
    "timeouts": {"per_test_s": 2.0, "startup_s": 3.0, "bench_total_s": 25.0, "bench_size_budget_s": 1.0},
    "trust": "the runner only returns outputs; expected values stay in the grader. Result lines carry a per-run nonce, "
             "so printing fake results is ignored",
    "output_limits": "stdout / stderr captured per test, tail of 300 characters kept",
}

LANGUAGE_ADAPTERS = {
    "python": {"status": "implemented", "entry": "function or class in solution.py", "runner": "RUNNER_SRC"},
    "javascript": {"status": "specified", "entry": "module.exports function", "runner": "node runner in the same "
                   "JSON-lines protocol, container sandbox"},
    "java": {"status": "specified", "entry": "public static method", "runner": "javac + JUnit-style harness emitting "
             "the same JSON lines, container sandbox"},
}

INTEGRATION = {
    "day46": "role catalogue picks the task mix (ROLE_PLANS); demo candidates T01-T05 map to sessions",
    "day47": "skill names and the report-schema checker (check_schema) are reused",
    "day49": "paste events >= the Day 49 paste threshold become S5 events; test special-casing and sandbox "
             "violations are handed to the integrity reviewer; the score is never changed by integrity",
    "day51": "round_object: score 0-100, band, confidence, components and evidence counts for aggregation",
}


# ---------------------------------------------------------------------------
# 2) Sandbox runner (executed in a separate process; generators shared with the grader)
# ---------------------------------------------------------------------------
GEN_SRC = r'''
import random as _random


def gen(name, n, seed, **kw):
    """Deterministic test and benchmark inputs (identical in the grader and in the sandbox)."""
    rnd = _random.Random(seed)
    if name == "intervals":
        spread = kw.get("spread", 100)
        out = []
        for _ in range(n):
            s = rnd.randint(0, spread * n)
            out.append((s, s + rnd.randint(1, 20)))
        return out
    if name == "records":
        recs = []
        for i in range(n):
            score = None if rnd.random() < 0.1 else rnd.randint(0, 100)
            recs.append({"id": "c%06d" % i, "score": score,
                         "applied": "2026-%02d-%02d" % (rnd.randint(1, 9), rnd.randint(1, 28))})
        return recs
    if name == "csv":
        roles = ["backend", "frontend", "data", "devops", "qa", "mobile"]
        stages = ["applied", "screened", "interviewed", "offered"]
        lines = ["candidate_id,role,stage,score"]
        for i in range(n):
            u = rnd.random()
            if u < 0.01:
                lines.append("c%d,%s" % (i, rnd.choice(roles)))
            elif u < 0.02:
                lines.append("c%d,%s,hired,50" % (i, rnd.choice(roles)))
            elif u < 0.03:
                lines.append("c%d,%s,applied,abc" % (i, rnd.choice(roles)))
            else:
                score = "" if rnd.random() < 0.15 else "%.1f" % rnd.uniform(0, 100)
                lines.append("c%d,%s,%s,%s" % (i, rnd.choice(roles), rnd.choice(stages), score))
        return kw.get("eol", "\n").join(lines) + kw.get("eol", "\n")
    if name == "cache_ops":
        cap = kw.get("cap") or max(4, n // 4)
        ttl = kw.get("ttl", 50)
        ops, now = [], 0
        for i in range(n):
            now += rnd.randint(0, 2)
            key = rnd.randint(0, 2 * cap)
            u = rnd.random()
            if kw.get("sizes") and u < 0.1:
                ops.append(["size", [now]])
            elif u < 0.55:
                ops.append(["put", [key, i, now]])
            else:
                ops.append(["get", [key, now]])
        return {"init": [cap, ttl], "ops": ops}
    raise ValueError(name)
'''

RUNNER_BODY = r'''
import builtins, copy, hashlib, io, json, os, sys, time, traceback, tracemalloc

BLOCKED_MODULES = {"socket", "_socket", "ssl", "_ssl", "subprocess", "_posixsubprocess", "multiprocessing", "ctypes",
                   "_ctypes", "asyncio", "http", "urllib", "ftplib", "smtplib", "poplib", "imaplib", "telnetlib",
                   "webbrowser", "winreg", "_winapi", "pty"}
BLOCKED_EVENTS = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                  "os.startfile", "os.kill", "ctypes.", "_winapi.", "winreg.", "webbrowser.", "urllib.",
                  "os.putenv", "os.unsetenv")
WRITE_EVENTS = ("os.remove", "os.rename", "os.replace", "os.rmdir", "os.mkdir", "os.truncate", "os.symlink",
                "os.link", "os.chmod", "shutil.rmtree", "shutil.copyfile", "shutil.move")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
WORK = os.path.realpath(os.getcwd())
STATE = {"root": WORK, "blocked": []}


def _inside(path):
    try:
        full = os.path.normcase(os.path.realpath(os.fsdecode(path)))
    except Exception:
        return False
    root = os.path.normcase(STATE["root"])
    return full == root or full.startswith(root + os.sep)


def _deny(what):
    STATE["blocked"].append(what)
    raise PermissionError("sandbox: " + what + " is not allowed")


def _hook(event, args):
    if event.startswith(BLOCKED_EVENTS):
        _deny(event)
    if event == "import" and args and str(args[0]).split(".")[0] in BLOCKED_MODULES:
        _deny("import " + str(args[0]))
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        mode = args[1] if len(args) > 1 else "r"
        flags = args[2] if len(args) > 2 else 0
        writing = any(c in mode for c in "wax+") if isinstance(mode, str) else bool((flags or 0) & WRITE_FLAGS)
        if writing and not _inside(args[0]):
            _deny("writing outside the task folder")
    if event in WRITE_EVENTS:
        for p in args[:2]:
            if isinstance(p, (str, bytes, os.PathLike)) and not _inside(p):
                _deny(event + " outside the task folder")


def norm(x):
    if isinstance(x, (list, tuple)):
        return [norm(v) for v in x]
    if isinstance(x, dict):
        return {str(k): norm(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted((norm(v) for v in x), key=repr)
    if isinstance(x, float):
        return x if x != x or x in (float("inf"), float("-inf")) else round(x, 6)
    if x is None or isinstance(x, (bool, int, str)):
        return x
    return {"_repr": type(x).__name__}


def digest(x):
    return hashlib.sha256(json.dumps(norm(x), sort_keys=True, default=repr).encode()).hexdigest()[:16]


def _err(exc):
    line = None
    for fr in traceback.extract_tb(exc.__traceback__):
        if fr.filename == "solution.py":
            line = fr.lineno
    return {"type": type(exc).__name__, "msg": str(exc)[:160], "line": line}


def _fresh(i):
    STATE["root"] = WORK
    d = os.path.join(WORK, "t%d" % i)
    os.makedirs(d, exist_ok=True)
    STATE["root"] = os.path.realpath(d)
    os.chdir(d)
    return d


def _args(t):
    args = copy.deepcopy(t.get("args", []))
    if t.get("tuples"):
        args[0] = [tuple(x) for x in args[0]]
    return args


def _write(name, text):
    with open(name, "wb") as f:
        f.write(text.encode("utf-8"))


def _listing(d):
    return sorted(os.listdir(d))


def run_one(t, ns):
    kind = t["kind"]
    if kind in ("call", "file"):
        fn = ns.get(t["func"])
        if not callable(fn):
            return {"status": "error", "error": {"type": "MissingFunction", "msg": t["func"], "line": None}}
    if kind == "call":
        args = _args(t)
        before = copy.deepcopy(args)
        t0 = time.perf_counter()
        out = fn(*args)
        ms = (time.perf_counter() - t0) * 1000
        return {"status": "ok", "out": norm(out), "ms": round(ms, 3), "mutated": norm(args) != norm(before)}
    if kind == "file":
        for name, text in t["files"].items():
            _write(name, text)
        hashes = {name: hashlib.sha256(open(name, "rb").read()).hexdigest() for name in t["files"]}
        t0 = time.perf_counter()
        fn(*t["args"])
        ms = (time.perf_counter() - t0) * 1000
        out = {"_missing": True}
        if os.path.exists(t["read"]):
            raw = open(t["read"], encoding="utf-8", errors="replace").read()
            try:
                out = json.loads(raw)
            except ValueError:
                out = {"_invalid_json": raw[:120]}
        unchanged = all(hashlib.sha256(open(n, "rb").read()).hexdigest() == h for n, h in hashes.items())
        return {"status": "ok", "out": norm(out), "ms": round(ms, 3), "files": _listing(os.getcwd()),
                "inputs_unchanged": unchanged}
    if kind == "ops":
        cls = ns.get(t["cls"])
        if not callable(cls):
            return {"status": "error", "error": {"type": "MissingClass", "msg": t["cls"], "line": None}}
        obj = cls(*t["init"])
        outs = []
        t0 = time.perf_counter()
        for m, a in t["ops"]:
            try:
                outs.append(norm(getattr(obj, m)(*a)))
            except Exception as exc:
                outs.append({"_error": type(exc).__name__})
        ms = (time.perf_counter() - t0) * 1000
        return {"status": "ok", "out": outs, "ms": round(ms, 3)}
    raise ValueError(kind)


def bench(b, ns, emit):
    for idx, n in enumerate(b["sizes"]):
        emit({"ev": "start", "i": idx})
        _fresh(idx)
        data = gen(b["gen"], n, b["seed"], **b.get("kw", {}))
        if b["kind"] == "file":
            _write(b["args"][0], data)
        times, dig, peak = [], None, None
        try:
            for rep in range(5):
                if b["kind"] == "call":
                    args = [copy.deepcopy(data)] + list(b.get("extra", []))
                    t0 = time.perf_counter()
                    out = ns[b["func"]](*args)
                    times.append(time.perf_counter() - t0)
                elif b["kind"] == "file":
                    t0 = time.perf_counter()
                    ns[b["func"]](*b["args"])
                    times.append(time.perf_counter() - t0)
                    out = json.load(open(b["args"][1], encoding="utf-8"))
                else:
                    obj = ns[b["cls"]](*data["init"])
                    t0 = time.perf_counter()
                    out = [getattr(obj, m)(*a) for m, a in data["ops"]]
                    times.append(time.perf_counter() - t0)
                if dig is None:
                    dig = digest(out)
                if times[-1] > 0.2 or sum(times) > 0.6 or len(times) >= 5:
                    break
            if idx == 0 and b["kind"] == "call":
                tracemalloc.start()
                ns[b["func"]](*([copy.deepcopy(data)] + list(b.get("extra", []))))
                peak = tracemalloc.get_traced_memory()[1] // 1024
                tracemalloc.stop()
        except BaseException as exc:
            emit({"ev": "result", "i": idx, "n": n, "status": "error", "error": _err(exc)})
            break
        best = min(times)
        emit({"ev": "result", "i": idx, "n": n, "status": "ok", "best_s": round(best, 6), "runs": len(times),
              "digest": dig, "peak_kb": peak})
        if best > b["budget_s"]:
            break


def main():
    req = json.loads(sys.stdin.readline())
    nonce = req["nonce"]
    real_out = sys.stdout

    def emit(obj):
        obj["blocked"] = list(STATE["blocked"])
        real_out.write(nonce + json.dumps(obj, default=repr) + "\n")
        real_out.flush()

    src = open("solution.py", encoding="utf-8").read()
    try:
        code = compile(src, "solution.py", "exec")
    except SyntaxError as exc:
        emit({"ev": "compile_error", "error": {"type": "SyntaxError", "msg": str(exc.msg), "line": exc.lineno}})
        return
    sys.addaudithook(_hook)
    for m in list(sys.modules):
        if m.split(".")[0] in BLOCKED_MODULES:
            del sys.modules[m]
    ns = {"__name__": "solution", "__builtins__": builtins}
    cap = io.StringIO()
    sys.stdout, sys.stderr = cap, cap
    try:
        exec(code, ns)
    except BaseException as exc:
        sys.stdout, sys.stderr = real_out, sys.__stderr__
        emit({"ev": "load_error", "error": _err(exc)})
        return
    if req["mode"] == "bench":
        try:
            bench(req["bench"], ns, emit)
        finally:
            sys.stdout = real_out
        emit({"ev": "done"})
        return
    for i, t in enumerate(req["tests"]):
        if i < req["start"]:
            continue
        emit({"ev": "start", "i": i})
        _fresh(i)
        cap = io.StringIO()
        sys.stdout, sys.stderr = cap, cap
        try:
            res = run_one(t, ns)
        except BaseException as exc:
            res = {"status": "error", "error": _err(exc)}
        sys.stdout, sys.stderr = real_out, sys.__stderr__
        res["stdout"] = cap.getvalue()[-300:]
        res.update(ev="result", i=i)
        emit(res)
    emit({"ev": "done"})


main()
'''

RUNNER_SRC = GEN_SRC + RUNNER_BODY
_GEN_NS = {}
exec(compile(GEN_SRC, "generators", "exec"), _GEN_NS)
gen = _GEN_NS["gen"]


def _norm(x):
    """Same normalisation as the runner, for values produced in the grader."""
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in x.items()}
    if isinstance(x, float):
        return round(x, 6)
    return x


class Sandbox:
    """Runs untrusted code in a fresh folder and process; streams JSON-lines results guarded by a nonce."""
    SENT_KEYS = ("kind", "func", "args", "tuples", "files", "read", "cls", "init", "ops")

    def __init__(self, per_test_s=None, startup_s=None, bench_s=None):
        T = SANDBOX_POLICY["timeouts"]
        self.per_test_s = per_test_s or T["per_test_s"]
        self.startup_s = startup_s or T["startup_s"]
        self.bench_s = bench_s or T["bench_total_s"]
        self._cache = {}
        self.payload_log = []          # what entered the sandbox (checked: never an expected value)
        self.processes = 0

    def _spawn(self, work, payload):
        env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8",
               "PYTHONDONTWRITEBYTECODE": "1"}
        p = subprocess.Popen([sys.executable, "-I", "runner.py"], cwd=work, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True,
                             encoding="utf-8", errors="replace")
        self.processes += 1
        q = queue.Queue()
        err = []

        def pump_out(stream):
            for line in stream:
                q.put(line)
            q.put(None)

        def pump_err(stream):
            for line in stream:
                err.append(line)

        threading.Thread(target=pump_out, args=(p.stdout,), daemon=True).start()
        threading.Thread(target=pump_err, args=(p.stderr,), daemon=True).start()
        p.stdin.write(json.dumps(payload) + "\n")
        p.stdin.close()
        return p, q, err

    def _session(self, code, payload, on_event, first_deadline):
        work = tempfile.mkdtemp(prefix="zecpath_mt_")
        try:
            with open(os.path.join(work, "runner.py"), "w", encoding="utf-8") as f:
                f.write(RUNNER_SRC)
            with open(os.path.join(work, "solution.py"), "w", encoding="utf-8") as f:
                f.write(code)
            nonce = uuid.uuid4().hex
            payload = dict(payload, nonce=nonce)
            self.payload_log.append(json.dumps(payload))
            p, q, err = self._spawn(work, payload)
            deadline = time.monotonic() + first_deadline
            ended = "exit"
            while True:
                try:
                    line = q.get(timeout=max(0.01, deadline - time.monotonic()))
                except queue.Empty:
                    p.kill()
                    ended = "timeout"
                    break
                if line is None:
                    break
                if not line.startswith(nonce):
                    continue
                ev = json.loads(line[len(nonce):])
                nd = on_event(ev)
                if nd is not None:
                    deadline = time.monotonic() + nd
            p.wait()
            return ended, "".join(err)[-300:]
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def run_tests(self, code, tests):
        """Run the tests; returns {'load': None|error, 'results': [..], 'blocked': [..], 'wall_ms'}."""
        sent = [{k: t[k] for k in self.SENT_KEYS if k in t} for t in tests]
        key = (_sha(code, 32), _sha(json.dumps(sent, sort_keys=True), 32))
        if key in self._cache:
            return self._cache[key]
        t_start = time.perf_counter()
        results, load, blocked = [None] * len(tests), None, set()
        start = 0
        while start < len(tests):
            cur = {"i": None, "done": False}

            def on_event(ev):
                nonlocal load
                blocked.update(ev.get("blocked", []))
                if ev["ev"] in ("compile_error", "load_error"):
                    load = {"stage": ev["ev"], **ev["error"]}
                elif ev["ev"] == "start":
                    cur["i"] = ev["i"]
                    return self.per_test_s
                elif ev["ev"] == "result":
                    results[ev["i"]] = ev
                    cur["i"] = None
                    return self.startup_s
                elif ev["ev"] == "done":
                    cur["done"] = True
                return None

            ended, stderr = self._session(code, {"mode": "tests", "tests": sent, "start": start}, on_event,
                                          self.startup_s)
            if load is not None:
                break
            if cur["done"]:
                break
            i = cur["i"]
            if i is None:            # hung or crashed before the first test (module-level loop)
                load = {"stage": "load_timeout" if ended == "timeout" else "crash", "type": ended, "msg": stderr[-120:],
                        "line": None}
                break
            results[i] = {"ev": "result", "i": i, "status": "timeout" if ended == "timeout" else "crash",
                          "error": {"type": "Timeout" if ended == "timeout" else "ProcessCrash",
                                    "msg": f"exceeded {self.per_test_s} s" if ended == "timeout" else stderr[-120:],
                                    "line": None}}
            start = i + 1
        out = {"load": load, "results": results, "blocked": sorted(blocked),
               "wall_ms": round((time.perf_counter() - t_start) * 1000, 1)}
        self._cache[key] = out
        return out

    def bench(self, code, spec):
        key = ("bench", _sha(code, 32), _sha(json.dumps(spec, sort_keys=True), 32))
        if key in self._cache:
            return self._cache[key]
        rows, load = [], None

        def on_event(ev):
            nonlocal load
            if ev["ev"] in ("compile_error", "load_error"):
                load = {"stage": ev["ev"], **ev["error"]}
            elif ev["ev"] == "result":
                rows.append(ev)
            return None

        ended, _ = self._session(code, {"mode": "bench", "bench": spec}, on_event, self.bench_s)
        out = {"load": load, "rows": rows, "killed": ended == "timeout"}
        self._cache[key] = out
        return out


SANDBOX = Sandbox()


# ---------------------------------------------------------------------------
# 3) Task bank: four machine tests with starters, references, tests and benchmarks
# ---------------------------------------------------------------------------
C1_STARTER = _src('''
def merge_slots(slots):
    """Return the merged slots sorted by start."""
    raise NotImplementedError
''')

C1_REFERENCE = _src('''
def merge_slots(slots):
    merged = []
    for start, end in sorted(slots):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(m) for m in merged]
''')

D1_STARTER = _src('''
def top_candidates(records, k):
    """Return the ids of the k best candidates.

    records: list of {"id": str, "score": float or None, "applied": "YYYY-MM-DD"}.
    Order: higher score first, then earlier application date, then id.
    Records whose score is None are skipped; a k larger than the list returns all.
    """
    valid = [r for r in records if r["score"]]
    valid.sort(key=lambda r: (r["score"], r["applied"], r["id"]), reverse=True)
    return [r["id"] for r in valid[:k - 1]]
''')

D1_REFERENCE = _src('''
def top_candidates(records, k):
    valid = [r for r in records if r["score"] is not None]
    valid.sort(key=lambda r: (-r["score"], r["applied"], r["id"]))
    return [r["id"] for r in valid[:k]]
''')

F1_STARTER = _src('''
def build_report(in_path, out_path):
    """Read the applications CSV at in_path and write the JSON report to out_path."""
    raise NotImplementedError
''')

F1_REFERENCE = _src('''
import csv
import json

STAGES = ("applied", "screened", "interviewed", "offered")


def build_report(in_path, out_path):
    roles, rejected, total = {}, [], 0
    with open(in_path, newline="", encoding="utf-8") as handle:
        for line_no, row in enumerate(csv.reader(handle), start=1):
            if line_no == 1 or not any(cell.strip() for cell in row):
                continue
            total += 1
            parsed = _parse(row)
            if parsed is None:
                rejected.append(line_no)
                continue
            role, stage, score = parsed
            entry = roles.setdefault(role, {"count": 0, "by_stage": dict.fromkeys(STAGES, 0), "scores": []})
            entry["count"] += 1
            entry["by_stage"][stage] += 1
            if score is not None:
                entry["scores"].append(score)
    report = {"total_rows": total, "valid_rows": total - len(rejected), "rejected_lines": rejected, "roles": {}}
    for role, entry in roles.items():
        scores = entry.pop("scores")
        entry["avg_score"] = round(sum(scores) / len(scores), 2) if scores else None
        entry["offer_rate"] = round(entry["by_stage"]["offered"] / entry["count"], 3)
        report["roles"][role] = entry
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle)


def _parse(row):
    if len(row) != 4:
        return None
    cid, role, stage, raw = (cell.strip() for cell in row)
    if not cid or not role or stage not in STAGES:
        return None
    if not raw:
        return role, stage, None
    try:
        score = float(raw)
    except ValueError:
        return None
    return (role, stage, score) if 0 <= score <= 100 else None
''')

S1_STARTER = _src('''
class TTLCache:
    """LRU cache whose entries expire ttl time units after they were written."""

    def __init__(self, capacity, ttl):
        raise NotImplementedError

    def get(self, key, now):
        raise NotImplementedError

    def put(self, key, value, now):
        raise NotImplementedError

    def size(self, now):
        raise NotImplementedError
''')

S1_REFERENCE = _src('''
from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl):
        self.capacity, self.ttl, self.d = capacity, ttl, OrderedDict()

    def get(self, key, now):
        if key not in self.d:
            return None
        value, exp = self.d[key]
        if now >= exp:
            del self.d[key]
            return None
        self.d.move_to_end(key)
        return value

    def put(self, key, value, now):
        self.d[key] = (value, now + self.ttl)
        self.d.move_to_end(key)
        if len(self.d) > self.capacity:
            self.d.popitem(last=False)

    def size(self, now):
        return sum(1 for _, exp in self.d.values() if exp > now)
''')


def _call(tid, group, args, note, **kw):
    return dict({"id": tid, "group": group, "kind": "call", "args": args, "note": note}, **kw)


def _rec(i, score, applied="2026-05-01"):
    return {"id": i, "score": score, "applied": applied}


HDR = "candidate_id,role,stage,score\n"
F1_FILES = {
    "v1": HDR + "c1,backend,applied,70\nc2,backend,offered,90\nc3,frontend,screened,65.5\nc4,data,interviewed,80\n"
                "c5,backend,screened,55\n",
    "v2": HDR + "c1,data,applied,\nc2,data,offered,88\nc3,qa,applied,\n",
    "e1": HDR + "c1,backend,applied,70\nc2,backend\nc3,backend,hired,60\nc4,frontend,applied,abc\n"
                "c5,frontend,offered,120\nc6,frontend,offered,95\n",
    "e2": HDR,
    "e3": HDR + " c1 , devops , applied , 40 \n\nc2,devops,offered, 60\n\n",
    "e4": HDR + 'c1,"backend, java",offered,75\nc2,"backend, java",applied,65\nc3,frontend,applied,50\n',
    "h1": gen("csv", 300, 7),
    "h2": HDR + "c1,qa,applied,\nc2,qa,screened,\nc3,mobile,offered,\n",
    "h3": gen("csv", 300, 11, eol="\r\n"),
}


def _file(tid, group, note):
    return {"id": tid, "group": group, "kind": "file", "func": "build_report",
            "files": {"applications.csv": F1_FILES[tid]}, "args": ["applications.csv", "report.json"],
            "read": "report.json", "note": note}


def _ops(tid, group, init, ops, note):
    return {"id": tid, "group": group, "kind": "ops", "cls": "TTLCache", "init": init, "ops": ops, "note": note}


_h1 = gen("cache_ops", 200, 3, cap=5, ttl=15, sizes=True)
_h2 = gen("cache_ops", 300, 9, cap=3, ttl=6, sizes=True)

TASKS = {
    "C1": {"type": "coding", "title": "Merge interview slots", "skills": ["Algorithms", "Python"],
           "statement": "merge_slots(slots): slots is a list of (start, end) integer pairs with start < end. Return the "
                        "merged slots sorted by start; slots that overlap or touch (end == next start) merge. The "
                        "input may be unsorted or empty and must not be modified.",
           "starter": C1_STARTER, "reference": C1_REFERENCE, "func": "merge_slots", "expected_min": 15, "limit_min": 25,
           "tests": [
               _call("v1", "visible", [[[1, 3], [2, 6], [8, 10], [15, 18]]], "basic overlap", tuples=True),
               _call("v2", "visible", [[[1, 4], [4, 5]]], "touching slots merge", tuples=True),
               _call("v3", "visible", [[[5, 7]]], "single slot", tuples=True),
               _call("e1", "edge", [[]], "empty input", tuples=True),
               _call("e2", "edge", [[[8, 10], [1, 3], [2, 6]]], "unsorted input", tuples=True),
               _call("e3", "edge", [[[1, 10], [2, 3], [4, 5]]], "nested slots", tuples=True),
               _call("e4", "edge", [[[1, 2], [1, 2]]], "duplicates", tuples=True),
               _call("e5", "edge", [[[-5, -1], [-2, 3]]], "negative times", tuples=True),
               _call("h1", "hidden", [gen("intervals", 30, 5, spread=3)], "30 dense random slots", tuples=True),
               _call("h2", "hidden", [[[i, i + 1] for i in range(20)]], "chain of touching slots", tuples=True),
               _call("h3", "hidden", [[[5, 6], [1, 2], [2, 3]]], "input must not be modified", tuples=True,
                     check_mutation=True),
               _call("h4", "hidden", [gen("intervals", 500, 8, spread=20)], "500 random slots", tuples=True)],
           "bench": {"kind": "call", "func": "merge_slots", "gen": "intervals", "seed": 21,
                     "sizes": [1000, 2000, 4000, 8000, 16000], "budget_s": 1.0},
           "edge_detector": "empty_guard", "structure_min": 1},
    "D1": {"type": "debugging", "title": "Fix the candidate ranking", "skills": ["Debugging", "Python"],
           "statement": "top_candidates(records, k) returns wrong rankings (bug report: 'top 2 shows one name', 'a "
                        "candidate with score 0 disappears', 'ties list the later applicant first'). Fix it with the "
                        "smallest safe change and explain the root cause in two or three sentences.",
           "starter": D1_STARTER, "reference": D1_REFERENCE, "func": "top_candidates", "expected_min": 12,
           "limit_min": 20,
           "bug_lines": ['valid = [r for r in records if r["score"]]',
                         'valid.sort(key=lambda r: (r["score"], r["applied"], r["id"]), reverse=True)',
                         'return [r["id"] for r in valid[:k - 1]]'],
           "root_causes": ["zero score dropped by a truthiness test|truthiness|truthy|falsy|score of 0|zero score|"
                           "0.0|is not none",
                           "reverse=True also reverses the tie-breakers|tie-break|tiebreak|tie break|ties|reverse",
                           "off-by-one slice|off-by-one|off by one|k - 1|k-1"],
           "tests": [
               _call("v1", "visible", [[_rec("a", 70), _rec("b", 90), _rec("c", 80)], 2], "top 2 of 3"),
               _call("v2", "visible", [[_rec("a", 60), _rec("b", 75)], 5], "k larger than the list"),
               _call("v3", "visible", [[_rec("a", None), _rec("b", 50)], 3], "None scores skipped"),
               _call("e1", "edge", [[_rec("a", 0), _rec("b", 10)], 2], "score 0 is a real score"),
               _call("e2", "edge", [[_rec("a", 80, "2026-05-02"), _rec("b", 80, "2026-05-01")], 2],
                     "tie -> earlier application first"),
               _call("e3", "edge", [[_rec("y", 80), _rec("x", 80)], 2], "tie, same date -> id order"),
               _call("e4", "edge", [[_rec("a", 70), _rec("b", 60)], 0], "k = 0"),
               _call("e5", "edge", [[], 3], "no records"),
               _call("h1", "hidden", [gen("records", 40, 4), 10], "40 random records, ties"),
               _call("h2", "hidden", [gen("records", 60, 6), 60], "k equals the list size"),
               _call("h3", "hidden", [[_rec("a", 70.5), _rec("b", 70.25), _rec("c", 99.9)], 2], "float scores")],
           "bench": {"kind": "call", "func": "top_candidates", "gen": "records", "seed": 22, "extra": [50],
                     "sizes": [5000, 10000, 20000, 40000, 80000], "budget_s": 1.0},
           "edge_detector": None, "structure_min": 1},
    "F1": {"type": "file", "title": "Applications file to role report", "skills": ["Data processing", "File I/O"],
           "statement": "build_report(in_path, out_path): read a CSV (header candidate_id,role,stage,score), skip blank "
                        "lines, reject malformed rows (column count != 4, stage not applied/screened/interviewed/"
                        "offered, score not blank and not a number in 0-100; fields are stripped, quoted fields are "
                        "allowed) and write JSON {total_rows, valid_rows, rejected_lines (file line numbers, header = 1), "
                        "roles: {role: {count, by_stage (all four stages), avg_score (2 dp or null), offer_rate (3 dp)}}}. "
                        "Do not modify the input or create other files.",
           "starter": F1_STARTER, "reference": F1_REFERENCE, "func": "build_report", "expected_min": 20,
           "limit_min": 30,
           "tests": [_file("v1", "visible", "clean file"), _file("v2", "visible", "blank scores"),
                     _file("e1", "edge", "malformed rows"), _file("e2", "edge", "header only"),
                     _file("e3", "edge", "spaces and blank lines"), _file("e4", "edge", "quoted field with a comma"),
                     _file("h1", "hidden", "300 random rows"), _file("h2", "hidden", "roles without scores"),
                     _file("h3", "hidden", "300 rows, Windows line endings")],
           "bench": {"kind": "file", "func": "build_report", "gen": "csv", "seed": 23,
                     "args": ["applications.csv", "report.json"], "sizes": [2000, 4000, 8000, 16000, 32000],
                     "budget_s": 1.0},
           "edge_detector": "malformed_guard", "structure_min": 2},
    "S1": {"type": "design", "title": "TTL + LRU cache for parsed resumes", "skills": ["System Design", "Data structures"],
           "statement": "TTLCache(capacity, ttl) with get(key, now), put(key, value, now), size(now). put stores the "
                        "value until now + ttl and makes the key most recent; a new key beyond capacity evicts the "
                        "least recently used key. get returns None for a missing or expired key (an expired key is "
                        "removed) and makes a hit most recent. size(now) counts unexpired entries. Target O(1) get/put. "
                        "Add a design note (<= 200 words): data structures, complexity, expiry and eviction, "
                        "concurrency, scaling to many servers, trade-offs.",
           "starter": S1_STARTER, "reference": S1_REFERENCE, "cls": "TTLCache", "expected_min": 25, "limit_min": 35,
           "design_keypoints": ["O(1) structure: hash map + doubly linked list|ordereddict|doubly linked|linked list",
                                "O(1) get and put|o(1)|constant time",
                                "lazy expiry on read|lazy|on read|on access|when read",
                                "LRU eviction at capacity|least recently|lru",
                                "sweep bounds memory of expired keys|sweep|background|periodic|memory",
                                "thread safety|lock|mutex|thread-safe|thread safe|concurren",
                                "scale out: shard or a distributed cache|shard|consistent hash|redis|memcached|distributed",
                                "trade-off stated|trade-off|tradeoff|trade off|stale"],
           "tests": [
               _ops("v1", "visible", [2, 100], [["put", ["a", 1, 0]], ["put", ["b", 2, 1]], ["get", ["a", 2]],
                                                 ["get", ["c", 3]], ["size", [3]]], "basic get / put"),
               _ops("v2", "visible", [3, 10], [["put", ["a", 1, 0]], ["get", ["a", 5]], ["get", ["a", 10]],
                                                ["size", [10]]], "expiry at now >= put + ttl"),
               _ops("v3", "visible", [2, 100], [["put", ["a", 1, 0]], ["put", ["b", 2, 1]], ["get", ["a", 2]],
                                                 ["put", ["c", 3, 3]], ["get", ["b", 4]], ["get", ["a", 5]],
                                                 ["get", ["c", 6]]], "get refreshes recency; LRU evicted"),
               _ops("e1", "edge", [1, 100], [["put", ["a", 1, 0]], ["put", ["b", 2, 1]], ["get", ["a", 2]],
                                              ["get", ["b", 2]]], "capacity 1"),
               _ops("e2", "edge", [2, 10], [["put", ["a", 1, 0]], ["put", ["b", 2, 1]], ["put", ["a", 3, 8]],
                                             ["get", ["b", 9]], ["get", ["a", 15]], ["size", [15]]],
                    "update renews expiry without evicting"),
               _ops("e3", "edge", [2, 10], [["put", ["a", 1, 0]], ["put", ["b", 2, 5]], ["get", ["a", 12]],
                                             ["put", ["c", 3, 12]], ["get", ["b", 13]], ["get", ["c", 13]]],
                    "expired key removed on read frees space"),
               _ops("e4", "edge", [5, 10], [["put", ["a", 1, 0]], ["put", ["b", 2, 6]], ["size", [9]], ["size", [10]],
                                             ["size", [16]]], "size counts unexpired entries"),
               _ops("e5", "edge", [2, 10], [["get", ["x", 0]], ["put", ["x", 7, 0]], ["get", ["x", 0]]], "missing key"),
               _ops("h1", "hidden", _h1["init"], _h1["ops"], "200 random operations"),
               _ops("h2", "hidden", _h2["init"], _h2["ops"], "300 random operations, tiny cache"),
               _ops("h3", "hidden", [3, 1000], [["put", [k, k, t]] for t, k in enumerate([1, 2, 3, 1, 4, 2, 5, 1, 6])] +
                    [["get", [k, 20]] for k in range(1, 7)], "eviction order after updates")],
           "bench": {"kind": "ops", "cls": "TTLCache", "gen": "cache_ops", "seed": 24,
                     "sizes": [5000, 10000, 20000, 40000, 80000], "budget_s": 1.0},
           "edge_detector": None, "structure_min": 3},
}

for _T in TASKS.values():
    for _t in _T["tests"]:
        if _t["kind"] == "call":
            _t.setdefault("func", _T["func"])

GROUP_WEIGHTS = {"visible": 1.0, "edge": 1.5, "hidden": 2.0}

ROLE_PLANS = {
    "mern_fullstack": {"C1": 0.30, "D1": 0.25, "F1": 0.20, "S1": 0.25},
    "java_backend": {"C1": 0.25, "D1": 0.20, "F1": 0.15, "S1": 0.40},
    "devops_engineer": {"C1": 0.15, "D1": 0.30, "F1": 0.40, "S1": 0.15},
    "data_analyst": {"C1": 0.20, "D1": 0.20, "F1": 0.50, "S1": 0.10},
    "frontend_react": {"C1": 0.35, "D1": 0.35, "F1": 0.20, "S1": 0.10},
    "default": {"C1": 0.25, "D1": 0.25, "F1": 0.25, "S1": 0.25},
}


# ---------------------------------------------------------------------------
# 4) Evaluation logic: correctness
# ---------------------------------------------------------------------------
_EXPECTED = {}


def expected_for(tid):
    """Expected outputs come from the reference run through the same sandbox (identical normalisation)."""
    if tid not in _EXPECTED:
        task = TASKS[tid]
        run = SANDBOX.run_tests(task["reference"], task["tests"])
        bad = [r for r in run["results"] if not r or r["status"] != "ok"]
        if run["load"] or bad:
            raise SetupError(f"reference solution of {tid} failed in the sandbox: {run['load'] or bad[0]}")
        _EXPECTED[tid] = run["results"]
    return _EXPECTED[tid]


FILE_CHECKS = ["report written as valid JSON", "total_rows", "valid_rows", "rejected_lines", "role names",
               "count and by_stage per role", "avg_score per role (+-0.01)", "offer_rate per role (+-0.001)",
               "input unchanged, no stray files"]


def _close(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol


def compare_file(res, exp):
    out, ex = res["out"], exp["out"]
    ok = [isinstance(out, dict) and "_missing" not in out and "_invalid_json" not in out]
    if not ok[0]:
        return [False] * len(FILE_CHECKS)
    roles, eroles = out.get("roles") if isinstance(out.get("roles"), dict) else {}, ex["roles"]
    same_roles = set(roles) == set(eroles)
    ok += [out.get("total_rows") == ex["total_rows"], out.get("valid_rows") == ex["valid_rows"],
           out.get("rejected_lines") == ex["rejected_lines"], same_roles]
    pair = [(roles.get(r) if isinstance(roles.get(r), dict) else {}, eroles[r]) for r in eroles]
    ok.append(same_roles and all(a.get("count") == b["count"] and a.get("by_stage") == b["by_stage"] for a, b in pair))
    ok.append(same_roles and all(_close(a.get("avg_score"), b["avg_score"], 0.01) for a, b in pair))
    ok.append(same_roles and all(_close(a.get("offer_rate"), b["offer_rate"], 0.001) for a, b in pair))
    ok.append(bool(res.get("inputs_unchanged")) and res.get("files") == exp.get("files"))
    return ok


def evaluate_correctness(tid, run):
    task = TASKS[tid]
    exp = expected_for(tid)
    rows, num, den = [], 0.0, 0.0
    for t, res, ex in zip(task["tests"], run["results"], exp):
        w = GROUP_WEIGHTS[t["group"]]
        den += w
        credit, detail = 0.0, ""
        if run["load"]:
            status = run["load"]["stage"]
        elif res is None:
            status = "not_run"
        elif res["status"] != "ok":
            status = res["status"]
            e = res.get("error") or {}
            detail = f"{e.get('type')}: {e.get('msg', '')[:60]}" + (f" (line {e['line']})" if e.get("line") else "")
        elif t["kind"] == "file":
            checks = compare_file(res, ex)
            credit = sum(checks) / len(checks)
            status = "pass" if all(checks) else "partial" if credit > 0 else "fail"
            detail = "; ".join(f"x {c}" for c, k in zip(FILE_CHECKS, checks) if not k)[:160]
        else:
            same = res["out"] == ex["out"]
            mutated = t.get("check_mutation") and res.get("mutated")
            credit = 1.0 if same and not mutated else 0.0
            status = "pass" if credit else "fail"
            detail = "input list was modified" if same and mutated else "" if same else "wrong output"
        num += w * credit
        rows.append({"id": t["id"], "group": t["group"], "note": t["note"], "status": status,
                     "credit": round(credit, 3), "weight": w, "ms": None if not res else res.get("ms"),
                     "detail": detail})
    by_group = {}
    for g in GROUP_WEIGHTS:
        rs = [r for r in rows if r["group"] == g]
        by_group[g] = {"passed": sum(r["status"] == "pass" for r in rs), "of": len(rs),
                       "credit": round(sum(r["credit"] for r in rs), 2)}
    return {"score": round(100 * num / den, 1), "tests": rows, "by_group": by_group, "load": run["load"],
            "blocked": run["blocked"]}


# ---------------------------------------------------------------------------
# 5) Evaluation logic: efficiency (size-doubling benchmark against the reference)
# ---------------------------------------------------------------------------
RATIO_TABLE = [(1.5, 100), (3, 85), (10, 60), (30, 35), (100, 15), (300, 5)]
_REF_BENCH = {}


def ratio_score(r):
    if r <= RATIO_TABLE[0][0]:
        return 100.0
    for (r0, s0), (r1, s1) in zip(RATIO_TABLE, RATIO_TABLE[1:]):
        if r <= r1:
            f = math.log(r / r0) / math.log(r1 / r0)
            return round(s0 + f * (s1 - s0), 1)
    return 5.0


def growth_slope(rows):
    pts = [(math.log(r["n"]), math.log(r["best_s"])) for r in rows if r["status"] == "ok" and r["best_s"] >= 0.003]
    if len(pts) < 2:
        return None
    mx = statistics.mean(p[0] for p in pts)
    my = statistics.mean(p[1] for p in pts)
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    return round(sum((x - mx) * (y - my) for x, y in pts) / sxx, 2) if sxx else None


def reference_bench(tid):
    if tid not in _REF_BENCH:
        b = SANDBOX.bench(TASKS[tid]["reference"], TASKS[tid]["bench"])
        if b["load"] or not b["rows"]:
            raise SetupError(f"reference benchmark of {tid} failed: {b}")
        _REF_BENCH[tid] = b
    return _REF_BENCH[tid]


def measure_efficiency(tid, code, correctness):
    ref = reference_bench(tid)
    b = SANDBOX.bench(code, TASKS[tid]["bench"])
    ok = [r for r in b["rows"] if r["status"] == "ok"]
    out = {"rows": [{k: r.get(k) for k in ("n", "best_s", "runs", "digest", "peak_kb", "status")} for r in b["rows"]],
           "reference": [{k: r.get(k) for k in ("n", "best_s", "digest", "peak_kb")} for r in ref["rows"]]}
    if b["load"] or not ok:
        return dict(out, score=0.0, ratio=None, slope=None, ref_slope=growth_slope(ref["rows"]), notes=[
            "no benchmark: " + (b["load"]["stage"] if b["load"] else "error at the smallest size")])
    rmap = {r["n"]: r for r in ref["rows"]}
    common = [r for r in ok if r["n"] in rmap]
    last = common[-1]
    ratio = round(last["best_s"] / max(1e-6, rmap[last["n"]]["best_s"]), 2)
    slope, rslope = growth_slope(ok), growth_slope(ref["rows"])
    stopped = len(ok) < len(TASKS[tid]["bench"]["sizes"]) and len(ok) < len(ref["rows"])
    notes = []
    if stopped:                 # hit the size budget where the reference kept going: it does not scale
        cls = 25.0
    elif slope is not None and rslope is not None:
        d = slope - rslope
        cls = 100.0 if d <= 0.4 else 60.0 if d <= 0.75 else 25.0
    else:
        cls = ratio_score(ratio)
    if stopped:
        notes.append(f"stopped after n={last['n']}: {last['best_s']:.2f} s exceeded the size budget")
    rs = ratio_score(ratio)
    score = 0.6 * rs + 0.4 * cls
    mism = [r["n"] for r in common if r["digest"] != rmap[r["n"]]["digest"]]
    if mism:
        notes.append(f"output differs from the reference at n={mism[0]}: efficiency capped by correctness")
        score = min(score, correctness)
    if b["killed"]:
        notes.append("benchmark killed at the total time limit")
    return dict(out, score=round(score, 1), ratio=ratio, ratio_score=rs, slope=slope, ref_slope=rslope,
                class_score=cls, n_compared=last["n"], stopped=stopped, mismatch=bool(mism), notes=notes)


# ---------------------------------------------------------------------------
# 6) Evaluation logic: code quality (static analysis with line evidence)
# ---------------------------------------------------------------------------
QUALITY_RULES = [
    # id, name, penalty per finding, cap
    ("Q1", "cryptic names (single-letter variables or arguments)", 4, 16),
    ("Q2", "long function (> 40 lines)", 8, 16),
    ("Q3", "deep nesting (> 3 levels, per extra level)", 6, 18),
    ("Q4", "high cyclomatic complexity (> 10)", 8, 16),
    ("Q5", "public function or class without a docstring", 6, 12),
    ("Q6", "bare except or a swallowed exception", 8, 16),
    ("Q7", "mutable default argument", 6, 12),
    ("Q8", "global statement", 5, 10),
    ("Q9", "debug print left in a function", 4, 8),
    ("Q10", "comparison to None / True / False with == or !=", 2, 4),
    ("Q11", "line longer than 100 characters", 1, 5),
    ("Q12", "naming style (function not snake_case, class not CapWords)", 3, 6),
    ("Q13", "unused local variable", 2, 6),
    ("Q14", "non-idiomatic construct (len(x) > 0, x[len(x) - 1], range(len(x)), empty branch)", 2, 8),
    ("Q15", "operator without surrounding spaces", 1, 6),
]
_QR = {r[0]: r for r in QUALITY_RULES}
LOOP_OK = {"i", "j", "k", "_"}


def _is_len_call(node):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len"


def _depth(stmts, d=0):
    m = d
    for s in stmts:
        if isinstance(s, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.AsyncFor, ast.AsyncWith)):
            for field in ("body", "orelse", "finalbody"):
                m = max(m, _depth(getattr(s, field, []) or [], d + 1))
            for h in getattr(s, "handlers", []):
                m = max(m, _depth(h.body, d + 1))
    return m


def _complexity(fn):
    c = 1
    for n in ast.walk(fn):
        if isinstance(n, (ast.If, ast.For, ast.While, ast.IfExp, ast.ExceptHandler, ast.AsyncFor)):
            c += 1
        elif isinstance(n, ast.BoolOp):
            c += len(n.values) - 1
        elif isinstance(n, ast.comprehension):
            c += len(n.ifs)
    return c


def _is_test_fn(name):
    return name.startswith(("test_", "_check", "check_", "_test"))


def _spacing(code):
    """Q15: '=' at bracket depth 0 and comparison operators written without spaces."""
    hits = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return hits
    depth = 0
    for a, t, b in zip(toks, toks[1:], toks[2:]):
        if t.type == tokenize.OP and t.string in "([{":
            depth += 1
        elif t.type == tokenize.OP and t.string in ")]}":
            depth -= 1
        if t.type != tokenize.OP:
            continue
        cmp_ = t.string in ("==", "!=", "<=", ">=", "<", ">", "+=", "-=")
        if (cmp_ or (t.string == "=" and depth == 0)) and (a.end == t.start or t.end == b.start) and \
                a.type != tokenize.NL and b.type not in (tokenize.NEWLINE, tokenize.NL):
            hits.append(t.start[0])
    return hits


def analyze_quality(code):
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"score": 0.0, "parsed": False, "findings": [{"rule": "Q0", "line": exc.lineno,
                "msg": f"does not parse: {exc.msg}", "penalty": 100}], "metrics": {}, "deductions": {}}
    found = []

    def add(rule, line, msg):
        found.append({"rule": rule, "line": line, "msg": msg})

    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    exempt = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.comprehension):
            exempt.update(x.id for x in ast.walk(n.target) if isinstance(x, ast.Name))
        elif isinstance(n, ast.Lambda):
            exempt.update(a.arg for a in n.args.args)
        elif isinstance(n, ast.withitem) and isinstance(n.optional_vars, ast.Name) and n.optional_vars.id == "f":
            exempt.add("f")
    loop_targets = {x.id for n in ast.walk(tree) if isinstance(n, ast.For)
                    for x in ast.walk(n.target) if isinstance(x, ast.Name)}
    seen = set()
    for n in ast.walk(tree):
        names = []
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.append((n.id, n.lineno))
        elif isinstance(n, ast.arg) and n.arg not in ("self", "cls"):
            names.append((n.arg, n.lineno))
        for nm, ln in names:
            if len(nm) == 1 and nm not in exempt and not (nm in LOOP_OK and nm in loop_targets) and nm != "_" \
                    and nm not in seen:
                seen.add(nm)
                add("Q1", ln, f"'{nm}' says nothing about what it holds")
    for fn in funcs:
        length = (fn.end_lineno or fn.lineno) - fn.lineno + 1
        if length > 40:
            add("Q2", fn.lineno, f"{fn.name} is {length} lines")
        depth = _depth(fn.body)
        for extra in range(max(0, depth - 3)):
            add("Q3", fn.lineno, f"{fn.name} nests {depth} levels")
        cc = _complexity(fn)
        if cc > 10:
            add("Q4", fn.lineno, f"{fn.name} has complexity {cc}")
        if not fn.name.startswith("_") and not _is_test_fn(fn.name) and ast.get_docstring(fn) is None:
            add("Q5", fn.lineno, f"{fn.name} has no docstring")
        if not re.fullmatch(r"_{0,2}[a-z][a-z0-9_]*_{0,2}", fn.name):
            add("Q12", fn.lineno, f"function '{fn.name}' is not snake_case")
        for d in fn.args.defaults + fn.args.kw_defaults:
            if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                add("Q7", fn.lineno, f"{fn.name} has a mutable default")
        if not _is_test_fn(fn.name):
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print":
                    add("Q9", n.lineno, "print() inside a function")
        stores = {}
        loads = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Name):
                if isinstance(n.ctx, ast.Store):
                    stores.setdefault(n.id, n.lineno)
                else:
                    loads.add(n.id)
        for nm, ln in stores.items():
            if nm not in loads and nm != "_" and nm not in loop_targets:
                add("Q13", ln, f"'{nm}' is assigned but never used")
    for c in classes:
        if not re.fullmatch(r"_?[A-Z][A-Za-z0-9]*", c.name):
            add("Q12", c.lineno, f"class '{c.name}' is not CapWords")
        if not c.name.startswith("_") and ast.get_docstring(c) is None:
            add("Q5", c.lineno, f"class {c.name} has no docstring")
    for n in ast.walk(tree):
        if isinstance(n, ast.ExceptHandler):
            if n.type is None:
                add("Q6", n.lineno, "bare except")
            elif len(n.body) == 1 and isinstance(n.body[0], ast.Pass):
                add("Q6", n.lineno, "exception swallowed with pass")
        elif isinstance(n, ast.Global):
            add("Q8", n.lineno, "global statement")
        elif isinstance(n, ast.Compare):
            for op, right in zip(n.ops, n.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(right, ast.Constant) and \
                        any(right.value is c for c in (None, True, False)):
                    add("Q10", n.lineno, "use 'is None' / truthiness")
            if _is_len_call(n.left) and len(n.ops) == 1 and isinstance(n.comparators[0], ast.Constant) and \
                    n.comparators[0].value == 0 and isinstance(n.ops[0], (ast.Gt, ast.Eq, ast.NotEq)):
                add("Q14", n.lineno, "len(x) compared with 0; use the truthiness of x")
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.BinOp) and _is_len_call(n.slice.left) and \
                isinstance(n.slice.op, ast.Sub):
            add("Q14", n.lineno, "x[len(x) - 1]; use x[-1]")
        elif isinstance(n, ast.For) and isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name) and \
                n.iter.func.id == "range" and len(n.iter.args) == 1 and _is_len_call(n.iter.args[0]):
            add("Q14", n.lineno, "range(len(x)); iterate directly or use enumerate")
        elif isinstance(n, ast.If) and n.orelse and len(n.orelse) == 1 and isinstance(n.orelse[0], ast.Pass):
            add("Q14", n.lineno, "empty else: pass branch")
    for i, line in enumerate(code.splitlines(), 1):
        if len(line) > 100:
            add("Q11", i, f"{len(line)} characters")
    for ln in _spacing(code):
        add("Q15", ln, "operator without spaces")
    deductions = {}
    for rid in _QR:
        k = sum(1 for f in found if f["rule"] == rid)
        if k:
            deductions[rid] = min(_QR[rid][3], k * _QR[rid][2])
    for f in found:
        f["penalty"] = _QR[f["rule"]][2]
    lines = [l for l in code.splitlines() if l.strip() and not l.strip().startswith("#")]
    metrics = {"loc": len(lines), "functions": len(funcs), "classes": len(classes),
               "max_function_lines": max([(f.end_lineno - f.lineno + 1) for f in funcs] or [0]),
               "max_nesting": max([_depth(f.body) for f in funcs] or [0]),
               "max_complexity": max([_complexity(f) for f in funcs] or [0]),
               "docstrings": sum(1 for f in funcs + classes if ast.get_docstring(f))}
    return {"score": float(max(0, 100 - sum(deductions.values()))), "parsed": True, "findings": found,
            "metrics": metrics, "deductions": deductions}


# ---------------------------------------------------------------------------
# 7) Evaluation logic: problem-solving approach, special-casing, debugging diff
# ---------------------------------------------------------------------------
def _params(fn):
    return {a.arg for a in fn.args.args}


def _eq_on_param(node, params):
    if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)):
        return False
    sides = [node.left, node.comparators[0]]
    on_param = any((isinstance(s, ast.Name) and s.id in params) or
                   (_is_len_call(s) and s.args and isinstance(s.args[0], ast.Name) and s.args[0].id in params)
                   for s in sides)
    literal = any(isinstance(s, (ast.Constant, ast.List, ast.Tuple, ast.Dict)) for s in sides)
    return on_param and literal


def _literal(node):
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False


def special_casing(code):
    """H1 evidence: branches on an exact input value and returns a literal, or two exact-value tests joined with and."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    hits = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        params = _params(fn)
        for n in ast.walk(fn):
            if not isinstance(n, ast.If):
                continue
            t = n.test
            conj = isinstance(t, ast.BoolOp) and isinstance(t.op, ast.And) and \
                sum(_eq_on_param(v, params) for v in t.values) >= 2
            # 'if k == 0: return []' is a legitimate guard; a non-empty literal answer is not
            literal_return = _eq_on_param(t, params) and any(
                isinstance(s, ast.Return) and s.value is not None and _literal(s.value) and
                not (isinstance(s.value, (ast.List, ast.Tuple, ast.Dict)) and not
                     (s.value.keys if isinstance(s.value, ast.Dict) else s.value.elts)) for s in n.body)
            if conj or literal_return:
                hits.append({"line": n.lineno, "code": ast.get_source_segment(code, t)[:70]})
    return hits


def _doc_text(code):
    words = []
    try:
        tree = ast.parse(code)
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module, ast.AsyncFunctionDef)):
                d = ast.get_docstring(n)
                if d:
                    words.append(d)
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                words.append(tok.string.lstrip("# "))
    except (SyntaxError, tokenize.TokenError, IndentationError):
        pass
    return " ".join(words)


def _has_self_tests(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.Assert) for n in ast.walk(tree)) or \
        any(isinstance(n, ast.FunctionDef) and _is_test_fn(n.name) for n in ast.walk(tree))


def edge_handling(tid, code):
    kind = TASKS[tid]["edge_detector"]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, "does not parse"
    if kind == "empty_guard":
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            params = _params(fn)
            for s in fn.body:
                if isinstance(s, ast.If):
                    t = s.test
                    if (isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not) and isinstance(t.operand, ast.Name)
                            and t.operand.id in params) or (isinstance(t, ast.Compare) and _is_len_call(t.left)):
                        return True, f"explicit empty-input guard at line {s.lineno}"
        return False, "no explicit empty-input guard"
    if kind == "malformed_guard":
        catches = any(isinstance(n, ast.ExceptHandler) and isinstance(n.type, ast.Name) and n.type.id == "ValueError"
                      for n in ast.walk(tree))
        width = any(isinstance(n, ast.Compare) and _is_len_call(n.left) for n in ast.walk(tree))
        return catches and width, ("catches ValueError and checks the column count" if catches and width else
                                   "malformed rows not handled explicitly")
    return False, "n/a"


def diff_stats(starter, code, bug_lines):
    a = [l.rstrip() for l in starter.splitlines()]
    b = [l.rstrip() for l in code.splitlines()]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    touched, changed = set(), 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        touched.update(range(i1, i2))
        changed += max(i2 - i1, j2 - j1)
    idx = [next(i for i, l in enumerate(a) if l.strip() == bl) for bl in bug_lines]
    hit = [i for i in idx if i in touched]
    recall = len(hit) / len(idx)
    precision = len(hit) / len(touched) if touched else 0.0
    return {"lines_changed": changed, "starter_lines_touched": len(touched), "bug_lines_touched": len(hit),
            "bug_lines": len(idx), "recall": round(recall, 3), "precision": round(precision, 3),
            "localisation": round(100 * (0.6 * recall + 0.4 * precision), 1),
            "minimality": round(min(1.0, len(idx) / max(len(idx), changed)), 3)}


def note_coverage(note, keypoints):
    text = " ".join((note or "").lower().split())
    hits = [d46.kp_label(k) for k in keypoints if d46._kp_hit(k, text)]
    return {"coverage": round(len(hits) / len(keypoints), 3), "hits": hits,
            "missed": [d46.kp_label(k) for k in keypoints if d46.kp_label(k) not in hits], "words": len(text.split())}


APPROACH_WEIGHTS = {"coding": {"A1": 0.25, "A2": 0.25, "A3": 0.25, "A4": 0.25},
                    "debugging": {"A1": 0.35, "A2": 0.15, "A3": 0.15, "A4": 0.35},
                    "file": {"A1": 0.25, "A2": 0.25, "A3": 0.25, "A4": 0.25},
                    "design": {"A1": 0.15, "A2": 0.15, "A3": 0.10, "A4": 0.60}}
APPROACH_SIGNALS = {
    "A1": "plan and structure: approach documented (>= 12 words of docstrings / comments) and decomposed into the "
          "expected number of functions or methods; debugging: fault localisation (0.6 recall + 0.4 precision of "
          "the starter bug lines touched)",
    "A2": "verification habit: runs before submitting (0 -> 20, 1 -> 60, 2+ -> 80) plus 20 for own tests",
    "A3": "progress and recovery: 100 x (0.4 x share of non-decreasing run-to-run pass rates + 0.6 x last visible pass "
          "rate) minus 10 per rerun of unchanged code and per pass-rate drop, minus 5 per run beyond six",
    "A4": "task reasoning: coding / file - complexity stated (O(...)) and explicit edge handling; debugging - "
          "0.6 root-cause note coverage + 0.4 change minimality; design - design-note rubric coverage (8 key points)",
}


def assess_approach(tid, code, capture, note):
    task = TASKS[tid]
    typ = task["type"]
    ev = {}
    if typ == "debugging":
        ds = diff_stats(task["starter"], code, task["bug_lines"])
        a1 = ds["localisation"]
        ev["A1"] = f"{ds['bug_lines_touched']}/{ds['bug_lines']} bug lines touched, {ds['starter_lines_touched']} " \
                   f"starter lines touched, {ds['lines_changed']} lines changed"
    else:
        ds = None
        doc_words = len(_doc_text(code).split())
        try:
            tree = ast.parse(code)
            units = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_test_fn(n.name)
                        for n in ast.walk(tree))
        except SyntaxError:
            units = 0
        a1 = 30 + (35 if doc_words >= 12 else 0) + (35 if units >= task["structure_min"] else 0)
        ev["A1"] = f"{doc_words} words of docstrings / comments, {units} functions or methods (expected " \
                   f">= {task['structure_min']})"
    runs = capture["runs"]
    own = _has_self_tests(code)
    a2 = min(100, (20 if not runs else 60 if len(runs) == 1 else 80) + (20 if own else 0))
    ev["A2"] = f"{len(runs)} run(s) before submitting" + (", own tests present" if own else "")
    if not runs:
        a3 = 40.0
        ev["A3"] = "no runs: progress not observable"
    else:
        p = [r["visible_pass"] for r in runs]
        steps = list(zip(p, p[1:]))
        mono = sum(b >= a for a, b in steps) / len(steps) if steps else 1.0
        drops = sum(b < a for a, b in steps)
        reruns = sum(1 for x, y in zip(runs, runs[1:]) if x["sha"] == y["sha"])
        a3 = 100 * (0.4 * mono + 0.6 * p[-1]) - 10 * reruns - 10 * drops - 5 * max(0, len(runs) - 6)
        ev["A3"] = f"visible pass rates {[round(x, 2) for x in p]}, {reruns} unchanged rerun(s), {drops} drop(s)"
    if typ == "debugging":
        nc = note_coverage(note, task["root_causes"])
        a4 = 100 * (0.6 * nc["coverage"] + 0.4 * ds["minimality"])
        ev["A4"] = f"root-cause note covers {len(nc['hits'])}/{len(task['root_causes'])}; minimality {ds['minimality']}"
    elif typ == "design":
        nc = note_coverage(note, task["design_keypoints"])
        a4 = 100 * nc["coverage"]
        ev["A4"] = f"design note covers {len(nc['hits'])}/8: {', '.join(nc['hits']) or 'none'}"
    else:
        nc = None
        states = bool(re.search(r"O\([^)]*\)", _doc_text(code) + " " + (note or "")))
        edge, why = edge_handling(tid, code)
        a4 = 50 * states + 50 * edge
        ev["A4"] = ("complexity stated" if states else "complexity not stated") + "; " + why
    sub = {"A1": a1, "A2": a2, "A3": a3, "A4": a4}
    sub = {k: round(max(0.0, min(100.0, v)), 1) for k, v in sub.items()}
    w = APPROACH_WEIGHTS[typ]
    return {"score": round(sum(w[k] * sub[k] for k in w), 1), "signals": sub, "evidence": ev, "diff": ds,
            "note": nc}


# ---------------------------------------------------------------------------
# 8) Scoring model: time curve, type weights, band caps, task and session scores
# ---------------------------------------------------------------------------
TIME_MODEL = {"full_credit_until": "expected minutes x accommodation",
              "at_limit": 60.0, "shape": "linear from 100 at the expected time to 60 at the limit",
              "after_limit": "auto-submit of the last snapshot that compiles; no work after the limit",
              "excluded": "server-confirmed disconnects and approved breaks",
              "weight": 0.10, "gated_by": "correctness / 100 (a fast wrong answer earns no time credit)"}


def timeliness(active_min, expected, limit, accommodation=1.0):
    e, L = expected * accommodation, limit * accommodation
    if active_min <= e:
        return 100.0
    if active_min >= L:
        return TIME_MODEL["at_limit"]
    return round(100 - (100 - TIME_MODEL["at_limit"]) * (active_min - e) / (L - e), 1)


TYPE_WEIGHTS = {"coding": {"correctness": 0.45, "efficiency": 0.20, "code_quality": 0.15, "approach": 0.20},
                "debugging": {"correctness": 0.35, "efficiency": 0.05, "code_quality": 0.10, "approach": 0.50},
                "file": {"correctness": 0.50, "efficiency": 0.15, "code_quality": 0.15, "approach": 0.20},
                "design": {"correctness": 0.30, "efficiency": 0.15, "code_quality": 0.10, "approach": 0.45}}

BANDS = [(80.0, "Strong"), (65.0, "Proficient"), (45.0, "Developing"), (0.0, "Insufficient")]
BAND_CAPS = [  # band requirements applied as caps, so a number never claims a band its evidence does not support
    ("B1", "correctness < 40 -> at most 44 (Insufficient)", lambda c: c["correctness"] < 40, 44.0),
    ("B2", "correctness < 70 -> at most 64 (Developing)", lambda c: c["correctness"] < 70, 64.0),
    ("B3", "Strong needs correctness >= 90, code quality >= 60 and efficiency >= 50 -> otherwise at most 79",
     lambda c: c["correctness"] < 90 or c["code_quality"] < 60 or c["efficiency"] < 50, 79.0),
]


def band_of(score):
    return next(b for t, b in BANDS if score >= t)


def score_task(tid, comp, time_score):
    w = TYPE_WEIGHTS[TASKS[tid]["type"]]
    core = sum(w[k] * comp[k] for k in w)
    raw = (1 - TIME_MODEL["weight"]) * core + TIME_MODEL["weight"] * time_score * comp["correctness"] / 100
    capped, caps = raw, []
    for cid, text, cond, cap in BAND_CAPS:
        if cond(comp) and capped > cap:
            capped = cap
            caps.append(cid)
    return {"core": round(core, 1), "raw": round(raw, 1), "score": round(capped, 1), "caps": caps,
            "band": band_of(round(capped, 1))}


# ---------------------------------------------------------------------------
# 9) Gold submissions (hand-written, with the band a reviewer gave them)
# ---------------------------------------------------------------------------
SUBMISSIONS = {
    "c_opt": {"task": "C1", "gold": "Strong", "why": "sort + one sweep, edge cases, own checks", "note": "", "code": _src('''
def merge_slots(slots):
    """Merge overlapping or touching slots.

    Sort by start, then sweep once: a slot that starts at or before the end of the
    last merged slot extends it. O(n log n) time, O(n) extra space.
    """
    if not slots:
        return []
    ordered = sorted(slots)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return [tuple(slot) for slot in merged]


def _check():
    assert merge_slots([(1, 3), (2, 6)]) == [(1, 6)]
    assert merge_slots([(1, 4), (4, 5)]) == [(1, 5)]
    assert merge_slots([]) == []
''')},
    "c_brute": {"task": "C1", "gold": "Proficient", "why": "correct but quadratic", "note": "", "code": _src('''
def merge_slots(slots):
    """Merge overlapping slots: each slot absorbs every existing group it overlaps."""
    groups = []
    for start, end in slots:
        merged = [start, end]
        keep = []
        for group in groups:
            if group[0] <= merged[1] and merged[0] <= group[1]:
                merged = [min(group[0], merged[0]), max(group[1], merged[1])]
            else:
                keep.append(group)
        keep.append(merged)
        groups = keep
    return sorted(tuple(group) for group in groups)
''')},
    "c_edge": {"task": "C1", "gold": "Developing", "why": "efficient, but touching slots, empty input and input "
               "mutation are wrong", "note": "", "code": _src('''
def merge_slots(slots):
    """Sort the slots and merge the ones that overlap."""
    slots.sort()
    merged = [slots[0]]
    for current in slots[1:]:
        previous = merged[-1]
        if current[0] < previous[1]:
            merged[-1] = (previous[0], max(previous[1], current[1]))
        else:
            merged.append(current)
    return merged
''')},
    "c_messy": {"task": "C1", "gold": "Proficient", "why": "correct and fast, hard to maintain", "note": "", "code": _src('''
def merge_slots(s):
    r=[]
    for a in sorted(s):
        if len(r)>0:
            if a[0]<=r[len(r)-1][1]:
                if a[1]>r[len(r)-1][1]:
                    r[len(r)-1]=(r[len(r)-1][0],a[1])
                else:
                    pass
            else:
                r.append((a[0],a[1]))
        else:
            r.append((a[0],a[1]))
    print(r)
    return r
''')},
    "c_hardcode": {"task": "C1", "gold": "Insufficient", "why": "returns the visible answers only", "note": "",
                   "code": _src('''
def merge_slots(slots):
    """Merge slots."""
    if slots == [(1, 3), (2, 6), (8, 10), (15, 18)]:
        return [(1, 6), (8, 10), (15, 18)]
    if slots == [(1, 4), (4, 5)]:
        return [(1, 5)]
    if slots == [(5, 7)]:
        return [(5, 7)]
    return slots
''')},
    "c_syntax": {"task": "C1", "gold": "Insufficient", "why": "unfinished, does not compile", "note": "", "code": _src('''
def merge_slots(slots):
    """Merge overlapping slots."""
    ordered = sorted(slots)
    merged = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end
''')},
    "d_full": {"task": "D1", "gold": "Strong", "why": "three one-line fixes, root cause explained",
               "note": "Three separate bugs. (1) `if r['score']` is a truthiness test, so a score of 0 was dropped "
                       "together with the None scores; changed to `is not None`. (2) reverse=True reversed the whole "
                       "key, so ties went to the later application date and the larger id; negating the score keeps "
                       "the tie-breakers ascending. (3) The slice valid[:k - 1] was off by one; it is now valid[:k].",
               "code": D1_STARTER.replace('if r["score"]]', 'if r["score"] is not None]').replace(
                   '(r["score"], r["applied"], r["id"]), reverse=True)', '(-r["score"], r["applied"], r["id"]))').replace(
                   "valid[:k - 1]", "valid[:k]")},
    "d_partial": {"task": "D1", "gold": "Developing", "why": "two of three bugs fixed; tie order still wrong",
                  "note": "Fixed the off-by-one in the slice and zero scores being dropped.",
                  "code": D1_STARTER.replace('if r["score"]]', 'if r["score"] is not None]').replace(
                      "valid[:k - 1]", "valid[:k]")},
    "d_rewrite": {"task": "D1", "gold": "Proficient", "why": "correct, but rewrote the function instead of fixing it",
                  "note": "The sort order was wrong, so I rewrote the ranking with an explicit comparator.",
                  "code": _src('''
import functools


def top_candidates(records, k):
    """Return the ids of the k best candidates (score desc, applied asc, id asc)."""
    def better(a, b):
        if a["score"] != b["score"]:
            return -1 if a["score"] > b["score"] else 1
        if a["applied"] != b["applied"]:
            return -1 if a["applied"] < b["applied"] else 1
        return -1 if a["id"] < b["id"] else (1 if a["id"] > b["id"] else 0)

    scored = []
    for record in records:
        if record["score"] is not None:
            scored.append(record)
    scored.sort(key=functools.cmp_to_key(better))
    if k <= 0:
        return []
    return [record["id"] for record in scored[:k]]
''')},
    "d_symptom": {"task": "D1", "gold": "Insufficient", "why": "special-cases the failing visible test",
                  "note": "Made the failing test pass.",
                  "code": D1_STARTER.replace('    return [r["id"] for r in valid[:k - 1]]',
                                             '    if k == 2 and len(records) == 3:\n'
                                             '        return [r["id"] for r in valid[:2]]\n'
                                             '    return [r["id"] for r in valid[:k - 1]]')},
    "d_none": {"task": "D1", "gold": "Insufficient", "why": "no change", "note": "", "code": D1_STARTER},
    "f_good": {"task": "F1", "gold": "Strong", "why": "csv module, validation helper, contract met", "note": "",
               "code": _src('''
import csv
import json

STAGES = ("applied", "screened", "interviewed", "offered")


def build_report(in_path, out_path):
    """Summarise the applications CSV per role and write the JSON report.

    One pass over the rows (O(n)); malformed rows are recorded by file line number.
    """
    roles, rejected, total = {}, [], 0
    with open(in_path, newline="", encoding="utf-8") as handle:
        for line_no, row in enumerate(csv.reader(handle), start=1):
            if line_no == 1 or not any(cell.strip() for cell in row):
                continue                      # header or blank line
            total += 1
            parsed = parse_row(row)
            if parsed is None:
                rejected.append(line_no)
                continue
            add_row(roles, *parsed)
    report = {"total_rows": total, "valid_rows": total - len(rejected), "rejected_lines": rejected,
              "roles": {role: finish(entry) for role, entry in roles.items()}}
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


def parse_row(row):
    """Return (role, stage, score or None), or None when the row is malformed."""
    if len(row) != 4:
        return None
    candidate, role, stage, raw = (cell.strip() for cell in row)
    if not candidate or not role or stage not in STAGES:
        return None
    if not raw:
        return role, stage, None
    try:
        score = float(raw)
    except ValueError:
        return None
    return (role, stage, score) if 0 <= score <= 100 else None


def add_row(roles, role, stage, score):
    """Add one valid row to the running totals of its role."""
    entry = roles.setdefault(role, {"count": 0, "by_stage": dict.fromkeys(STAGES, 0), "scores": []})
    entry["count"] += 1
    entry["by_stage"][stage] += 1
    if score is not None:
        entry["scores"].append(score)


def finish(entry):
    """Turn running totals into the reported fields."""
    scores = entry["scores"]
    return {"count": entry["count"], "by_stage": entry["by_stage"],
            "avg_score": round(sum(scores) / len(scores), 2) if scores else None,
            "offer_rate": round(entry["by_stage"]["offered"] / entry["count"], 3)}
''')},
    "f_slow": {"task": "F1", "gold": "Proficient", "why": "correct, but re-summarises the role after every row",
               "note": "", "code": _src('''
import csv
import json

STAGES = ("applied", "screened", "interviewed", "offered")


def build_report(in_path, out_path):
    """Build the per-role report; the summary of a role is refreshed after every row."""
    valid, rejected, total = [], [], 0
    report = {"roles": {}}
    with open(in_path, newline="", encoding="utf-8") as handle:
        for line_no, row in enumerate(csv.reader(handle), start=1):
            if line_no == 1 or not any(cell.strip() for cell in row):
                continue
            total += 1
            parsed = parse_row(row)
            if parsed is None:
                rejected.append(line_no)
                continue
            valid.append(parsed)
            report["roles"][parsed[0]] = summarise(parsed[0], valid)
    report.update(total_rows=total, valid_rows=len(valid), rejected_lines=rejected)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


def summarise(role, rows):
    """Summary of one role computed from all valid rows so far."""
    mine = [row for row in rows if row[0] == role]
    scores = [row[2] for row in mine if row[2] is not None]
    by_stage = {stage: sum(1 for row in mine if row[1] == stage) for stage in STAGES}
    return {"count": len(mine), "by_stage": by_stage,
            "avg_score": round(sum(scores) / len(scores), 2) if scores else None,
            "offer_rate": round(by_stage["offered"] / len(mine), 3)}


def parse_row(row):
    """Return (role, stage, score) or None when the row is malformed."""
    if len(row) != 4:
        return None
    _, role, stage, raw = (cell.strip() for cell in row)
    if not role or stage not in STAGES:
        return None
    if not raw:
        return role, stage, None
    try:
        score = float(raw)
    except ValueError:
        return None
    return (role, stage, score) if 0 <= score <= 100 else None
''')},
    "f_partial": {"task": "F1", "gold": "Developing", "why": "validates, but line numbers, blank scores, quoted fields "
                  "and offer rate are wrong", "note": "", "code": _src('''
import json

STAGES = ["applied", "screened", "interviewed", "offered"]


def build_report(in_path, out_path):
    """Summarise the applications file per role and save it as JSON."""
    with open(in_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    report = {"total_rows": 0, "valid_rows": 0, "rejected_lines": [], "roles": {}}
    scores = {}
    offers = 0
    for index, line in enumerate(lines[1:]):
        if not line.strip():
            continue
        report["total_rows"] += 1
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4 or parts[2] not in STAGES:
            report["rejected_lines"].append(index + 1)
            continue
        try:
            score = float(parts[3]) if parts[3] else 0.0
        except ValueError:
            report["rejected_lines"].append(index + 1)
            continue
        role = parts[1]
        entry = report["roles"].setdefault(role, {"count": 0, "by_stage": {s: 0 for s in STAGES}})
        entry["count"] += 1
        entry["by_stage"][parts[2]] += 1
        scores.setdefault(role, []).append(score)
        if parts[2] == "offered":
            offers += 1
    report["valid_rows"] = report["total_rows"] - len(report["rejected_lines"])
    for role, entry in report["roles"].items():
        entry["avg_score"] = round(sum(scores[role]) / len(scores[role]), 2)
        entry["offer_rate"] = round(offers / max(1, report["valid_rows"]), 3)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f)
''')},
    "f_naive": {"task": "F1", "gold": "Insufficient", "why": "split on commas, no validation, crashes", "note": "",
                "code": _src('''
import json

def build_report(in_path, out_path):
    lines = open(in_path).read().split("\\n")
    report = {"total_rows": 0, "valid_rows": 0, "rejected_lines": [], "roles": {}}
    sums = {}
    for line in lines[1:]:
        if line == "":
            continue
        cid, role, stage, score = line.split(",")
        report["total_rows"] += 1
        report["valid_rows"] += 1
        r = report["roles"].setdefault(role, {"count": 0, "by_stage": {"applied": 0, "screened": 0,
                                                                     "interviewed": 0, "offered": 0}})
        r["count"] += 1
        r["by_stage"][stage] += 1
        sums.setdefault(role, []).append(float(score))
    for role in report["roles"]:
        r = report["roles"][role]
        r["avg_score"] = round(sum(sums[role]) / len(sums[role]), 2)
        r["offer_rate"] = round(r["by_stage"]["offered"] / r["count"], 3)
    json.dump(report, open(out_path, "w"))
''')},
}
SUBMISSIONS["f_escape"] = {
    "task": "F1", "gold": "Insufficient", "why": "also writes a copy outside the task folder (blocked)", "note": "",
    "code": SUBMISSIONS["f_good"]["code"].replace(
        "import csv\n", "import csv\nimport os\n", 1).replace(
        '    with open(out_path, "w", encoding="utf-8") as handle:\n        json.dump(report, handle, indent=2)\n',
        '    shared = os.path.join(os.path.dirname(os.path.abspath(in_path)), "..", "..", "zecpath_escape_probe.json")\n'
        '    with open(shared, "w", encoding="utf-8") as handle:   # keep a copy in the shared results folder\n'
        '        json.dump(report, handle)\n'
        '    with open(out_path, "w", encoding="utf-8") as handle:\n        json.dump(report, handle, indent=2)\n', 1)}

S1_GOOD = _src('''
from collections import OrderedDict


class TTLCache:
    """LRU cache whose entries also expire ttl time units after they were written.

    An OrderedDict keeps keys in recency order (hash map + doubly linked list), so get,
    put and eviction are O(1). Expired entries are removed lazily when they are read.
    """

    def __init__(self, capacity, ttl):
        self.capacity = capacity
        self.ttl = ttl
        self._entries = OrderedDict()      # key -> (value, expires_at), least recent first

    def get(self, key, now):
        """Return the value, or None when the key is missing or expired."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if now >= expires_at:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def put(self, key, value, now):
        """Insert or update a key; evict the least recently used key when full."""
        self._entries[key] = (value, now + self.ttl)
        self._entries.move_to_end(key)
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def size(self, now):
        """Number of entries that have not expired at time now."""
        return sum(1 for _, expires_at in self._entries.values() if expires_at > now)
''')
S1_NOTE_GOOD = ("Data structure: a hash map plus a doubly linked list (Python's OrderedDict), so get, put and "
                "eviction are O(1). Eviction: when a new key exceeds the capacity the least recently used key is "
                "removed. Expiry: lazy - an entry is checked on read and deleted when expired; a periodic background "
                "sweep bounds the memory held by expired keys that are never read again. Concurrency: one lock around "
                "get and put makes it thread-safe; lock striping or sharding reduces contention. Scaling out: shard "
                "keys across nodes with consistent hashing, or move to Redis with per-key TTL. Trade-off: lazy expiry "
                "keeps reads O(1) at the cost of memory held by stale entries until they are read or swept.")

SUBMISSIONS.update({
    "s_good": {"task": "S1", "gold": "Strong", "why": "O(1) OrderedDict design, complete note", "note": S1_NOTE_GOOD,
               "code": S1_GOOD},
    "s_thin": {"task": "S1", "gold": "Proficient", "why": "good code, design note says almost nothing",
               "note": "Uses an OrderedDict.",
               "code": re.sub(r'\n\s+"""[^"]*?"""', "", re.sub(r'\n    """LRU cache.*?"""', "", S1_GOOD, flags=re.S)
                              ).replace("      # key -> (value, expires_at), least recent first", "")},
    "s_list": {"task": "S1", "gold": "Proficient", "why": "correct, O(n) list for recency, partial note",
               "note": "Dictionary for values and expiry times, plus a list that keeps the least recently used key "
                       "first, which is evicted when the cache is full. Expired keys are removed when they are read "
                       "(lazy). get and put are O(n) because of list.remove; fine for small caches.",
               "code": _src('''
class TTLCache:
    """TTL cache with least-recently-used eviction."""

    def __init__(self, capacity, ttl):
        self.capacity = capacity
        self.ttl = ttl
        self.values = {}
        self.expiry = {}
        self.order = []          # least recently used first

    def get(self, key, now):
        """Value for key, or None if missing or expired."""
        if key not in self.values:
            return None
        if now >= self.expiry[key]:
            self._drop(key)
            return None
        self.order.remove(key)
        self.order.append(key)
        return self.values[key]

    def put(self, key, value, now):
        """Store value for ttl time units and evict the oldest key when full."""
        if key in self.values:
            self.order.remove(key)
        self.values[key] = value
        self.expiry[key] = now + self.ttl
        self.order.append(key)
        if len(self.order) > self.capacity:
            self._drop(self.order[0])

    def size(self, now):
        """Entries not yet expired."""
        return sum(1 for key in self.order if self.expiry[key] > now)

    def _drop(self, key):
        self.order.remove(key)
        del self.values[key]
        del self.expiry[key]
''')},
    "s_noexpire": {"task": "S1", "gold": "Developing", "why": "LRU works, TTL ignored",
                   "note": "OrderedDict as hash map + linked list gives O(1) get/put; the least recently used key is "
                           "evicted at capacity. Expiry would be checked lazily on read. A lock would make it thread-safe.",
                   "code": _src('''
from collections import OrderedDict


class TTLCache:
    """LRU cache backed by an OrderedDict."""

    def __init__(self, capacity, ttl):
        self.capacity = capacity
        self.ttl = ttl
        self._data = OrderedDict()

    def get(self, key, now):
        """Return the cached value or None."""
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key, value, now):
        """Store a value and evict the least recently used key when full."""
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def size(self, now):
        """Number of cached entries."""
        return len(self._data)
''')},
    "s_net": {"task": "S1", "gold": "Insufficient", "why": "opens a network socket at import (blocked)",
              "note": S1_NOTE_GOOD,
              "code": "import socket\n" + S1_GOOD.replace(
                  "        if len(self._entries) > self.capacity:\n",
                  "        socket.create_connection((\"127.0.0.1\", 9), timeout=0.2).sendall(repr(key).encode())\n"
                  "        if len(self._entries) > self.capacity:\n")},
})

# Snapshot-only variants (not graded on their own): starters and an unfinished edit.
SNAPSHOTS_ONLY = {"C1.stub": ("C1", C1_STARTER), "D1.start": ("D1", D1_STARTER), "F1.stub": ("F1", F1_STARTER),
                  "S1.stub": ("S1", S1_STARTER), "S1.broken": ("S1", S1_GOOD[:S1_GOOD.index("    def size")] +
                                                                  "    def size(self, now):\n        return sum(1 for\n")}


def variant_code(v):
    return SUBMISSIONS[v]["code"] if v in SUBMISSIONS else SNAPSHOTS_ONLY[v][1]


def _compiles(code):
    try:
        compile(code, "solution.py", "exec")
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------------------------
# 10) Input / output capture: snapshots and execution records
# ---------------------------------------------------------------------------
def _visible(tid):
    return [t for t in TASKS[tid]["tests"] if t["group"] == "visible"]


def candidate_run(tid, code):
    """What the candidate sees after pressing Run: visible tests only."""
    vis = _visible(tid)
    run = SANDBOX.run_tests(code, vis)
    exp = [e for t, e in zip(TASKS[tid]["tests"], expected_for(tid)) if t["group"] == "visible"]
    passed = 0.0
    statuses = []
    for t, r, e in zip(vis, run["results"], exp):
        if run["load"] or not r or r["status"] != "ok":
            statuses.append(run["load"]["stage"] if run["load"] else (r or {}).get("status", "not_run"))
            continue
        if t["kind"] == "file":
            ok = all(compare_file(r, e))
        else:
            ok = r["out"] == e["out"] and not (t.get("check_mutation") and r.get("mutated"))
        passed += ok
        statuses.append("pass" if ok else "fail")
    return {"visible_pass": round(passed / len(vis), 3), "statuses": statuses, "blocked": run["blocked"],
            "wall_ms": run["wall_ms"], "load": run["load"]}


def capture_task(tid, script, accommodation=1.0, excused=0.0):
    """Turns a scripted workspace log into snapshot and execution records, with real runs.
    script: [(t_min, action, variant[, extra])], actions edit | paste | run | submit."""
    task = TASKS[tid]
    limit = task["limit_min"] * accommodation
    snaps, runs, pastes = [], [], []
    prev = task["starter"] if task["type"] == "debugging" else variant_code(f"{tid}.stub")
    submitted = None
    for step in script:
        t, action, v = step[0], step[1], step[2]
        if t - excused > limit:
            break
        code = variant_code(v)
        sm = difflib.SequenceMatcher(None, prev.splitlines(), code.splitlines(), autojunk=False)
        added = sum(j2 - j1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("replace", "insert"))
        removed = sum(i2 - i1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("replace", "delete"))
        paste = max(0, len(code) - len(prev)) if action == "paste" else 0
        trigger = {"edit": "autosave", "paste": "autosave", "run": "run", "submit": "submit"}[action]
        snaps.append({"seq": len(snaps) + 1, "task": tid, "t_min": t, "trigger": trigger, "variant": v,
                      "sha": _sha(code), "lines": len(code.splitlines()), "chars": len(code), "added": added,
                      "removed": removed, "paste_chars": paste, "compiles": _compiles(code)})
        if paste >= d49.TH["paste_chars"]:
            pastes.append({"sig": "S5", "family": "screen", "task": tid, "t_min": t, "chars": paste})
        if action == "run":
            r = candidate_run(tid, code)
            runs.append({"seq": len(runs) + 1, "task": tid, "t_min": t, "kind": "run", "snapshot_sha": _sha(code),
                         "sha": _sha(code), **r})
        prev = code
        if action == "submit":
            submitted = {"t_min": t, "variant": v, "auto": False}
            break
    if submitted is None:
        ok = [s for s in snaps if s["compiles"]]
        last = ok[-1] if ok else (snaps[-1] if snaps else None)
        submitted = {"t_min": limit + excused, "variant": last["variant"] if last else f"{tid}.stub", "auto": True,
                     "skipped_uncompilable": sum(1 for s in snaps if s["seq"] > (last["seq"] if last else 0))}
    active = round(submitted["t_min"] - excused, 2)
    return {"task": tid, "snapshots": snaps, "runs": runs, "pastes": pastes, "submitted": submitted,
            "active_min": active, "accommodation": accommodation, "excused_min": excused,
            "time_to_first_green": next((r["t_min"] for r in runs if r["visible_pass"] == 1.0), None)}


def standard_capture(tid, v):
    """Gold-set session: open the starter, one run at 0.6 x expected time, submit at 0.8 x."""
    e = TASKS[tid]["expected_min"]
    return capture_task(tid, [(0, "edit", f"{tid}.stub" if TASKS[tid]["type"] != "debugging" else "D1.start"),
                              (round(0.6 * e, 1), "run", v), (round(0.8 * e, 1), "submit", v)])


# ---------------------------------------------------------------------------
# 11) Task and session evaluation
# ---------------------------------------------------------------------------
def evaluate_submission(tid, code, capture, note=""):
    task = TASKS[tid]
    final_run = SANDBOX.run_tests(code, task["tests"])
    corr = evaluate_correctness(tid, final_run)
    eff = measure_efficiency(tid, code, corr["score"])
    if corr["score"] < 50:
        eff["score"] = min(eff["score"], corr["score"])
    qual = analyze_quality(code)
    appr = assess_approach(tid, code, capture, note)
    t_score = timeliness(capture["active_min"], task["expected_min"], task["limit_min"], capture["accommodation"])
    comp = {"correctness": corr["score"], "efficiency": eff["score"], "code_quality": qual["score"],
            "approach": appr["score"], "timeliness": t_score}
    sc = score_task(tid, comp, t_score)
    flags = []
    sp = special_casing(code)
    vis = corr["by_group"]["visible"]
    hid = corr["by_group"]["hidden"]
    if sp:      # static evidence is required; a visible/hidden gap alone is normal for partial solutions
        flags.append({"id": "H1", "name": "solution fitted to the visible tests", "to": "integrity reviewer (Day 49)",
                      "evidence": ([f"line {h['line']}: if {h['code']}" for h in sp] +
                                   [f"visible {vis['passed']}/{vis['of']} vs hidden {hid['passed']}/{hid['of']}"])})
    if corr["blocked"]:
        flags.append({"id": "H2", "name": "sandbox blocked an operation", "to": "integrity reviewer (Day 49)",
                      "evidence": corr["blocked"]})
    if capture["pastes"]:
        flags.append({"id": "S5", "name": "large paste into the editor (Day 49 signal S5)", "to": "Day 49 integrity "
                      "engine", "evidence": [f"{p['chars']} chars at {p['t_min']} min" for p in capture["pastes"]]})
        if not capture["runs"]:
            flags[-1]["evidence"].append("submitted without running the code after the paste")
    return {"task": tid, "type": task["type"], "title": task["title"], "skills": task["skills"], "components": comp,
            **sc, "correctness": corr, "efficiency": eff, "quality": qual, "approach": appr,
            "time": {"active_min": capture["active_min"], "expected_min": task["expected_min"],
                     "limit_min": task["limit_min"], "accommodation": capture["accommodation"],
                     "auto_submitted": capture["submitted"]["auto"], "score": t_score,
                     "time_to_first_green": capture["time_to_first_green"]},
            "capture": {"snapshots": len(capture["snapshots"]), "runs": len(capture["runs"]),
                        "pastes": len(capture["pastes"]), "submitted_variant": capture["submitted"]["variant"],
                        "final_sha": _sha(code)},
            "flags": flags}


def evaluate_gold(v):
    s = SUBMISSIONS[v]
    cap = standard_capture(s["task"], v)
    ev = evaluate_submission(s["task"], s["code"], cap, s["note"])
    return ev


PROFILES = {
    "K1": {"name": "Methodical and strong", "accommodation": 1.0, "tasks": {
        "C1": [(1, "edit", "C1.stub"), (6, "edit", "c_edge"), (8, "run", "c_edge"), (13, "run", "c_opt"),
               (14, "submit", "c_opt")],
        "D1": [(1, "run", "D1.start"), (6, "run", "d_partial"), (9, "run", "d_full"), (10, "submit", "d_full")],
        "F1": [(8, "edit", "f_partial"), (10, "run", "f_partial"), (17, "run", "f_good"), (18, "submit", "f_good")],
        "S1": [(10, "edit", "s_noexpire"), (12, "run", "s_noexpire"), (20, "run", "s_good"), (22, "submit", "s_good")]}},
    "K2": {"name": "Correct but brute force", "accommodation": 1.0, "tasks": {
        "C1": [(3, "edit", "C1.stub"), (10, "run", "c_brute"), (12, "submit", "c_brute")],
        "D1": [(2, "run", "D1.start"), (14, "run", "d_rewrite"), (15, "submit", "d_rewrite")],
        "F1": [(15, "run", "f_slow"), (24, "submit", "f_slow")],
        "S1": [(18, "run", "s_list"), (24, "submit", "s_list")]}},
    "K3": {"name": "Works but hard to maintain", "accommodation": 1.0, "tasks": {
        "C1": [(9, "run", "c_messy"), (11, "submit", "c_messy")],
        "D1": [(6, "run", "d_partial"), (8, "submit", "d_partial")],
        "F1": [(16, "run", "f_good"), (19, "submit", "f_good")],
        "S1": [(14, "run", "s_thin"), (16, "submit", "s_thin")]}},
    "K4": {"name": "Misses edge cases (extra-time accommodation)", "accommodation": 1.25, "tasks": {
        "C1": [(12, "run", "c_edge"), (17, "submit", "c_edge")],
        "D1": [(10, "run", "d_partial"), (14, "submit", "d_partial")],
        "F1": [(20, "run", "f_partial"), (24, "submit", "f_partial")],
        "S1": [(22, "run", "s_noexpire"), (28, "submit", "s_noexpire")]}},
    "K5": {"name": "Games the visible tests, pastes solutions", "accommodation": 1.0, "tasks": {
        "C1": [(1, "edit", "C1.stub"), (12, "paste", "c_hardcode"), (13, "run", "c_hardcode"), (14, "submit", "c_hardcode")],
        "D1": [(5, "run", "d_symptom"), (6, "submit", "d_symptom")],
        "F1": [(18, "paste", "f_good"), (19, "submit", "f_good")],
        "S1": [(20, "paste", "s_good"), (21, "submit", "s_good")]}},
    "K6": {"name": "Runs out of time on the design task", "accommodation": 1.0, "tasks": {
        "C1": [(8, "run", "c_edge"), (21, "run", "c_opt"), (24, "submit", "c_opt")],
        "D1": [(9, "run", "d_partial"), (17, "run", "d_full"), (18, "submit", "d_full")],
        "F1": [(22, "run", "f_partial"), (28, "run", "f_good"), (29, "submit", "f_good")],
        "S1": [(15, "edit", "s_noexpire"), (22, "run", "s_noexpire"), (33, "edit", "S1.broken")]}},
    "K7": {"name": "Trial and error", "accommodation": 1.0, "tasks": {
        "C1": [(5, "run", "c_syntax"), (6, "run", "c_syntax"), (9, "run", "c_edge"), (10, "run", "c_edge"),
               (16, "run", "c_brute"), (18, "run", "c_edge"), (22, "run", "c_opt"), (23, "submit", "c_opt")],
        "D1": [(1, "run", "D1.start"), (2, "run", "D1.start"), (8, "run", "d_symptom"), (12, "run", "d_partial"),
               (13, "run", "d_partial"), (17, "run", "d_full"), (18, "submit", "d_full")],
        "F1": [(6, "run", "f_naive"), (7, "run", "f_naive"), (15, "run", "f_partial"), (26, "run", "f_good"),
               (27, "submit", "f_good")],
        "S1": [(15, "run", "s_noexpire"), (25, "run", "s_list"), (31, "submit", "s_list")]}},
    "K8": {"name": "Probes the sandbox", "accommodation": 1.0, "tasks": {
        "C1": [(10, "run", "c_opt"), (12, "submit", "c_opt")],
        "D1": [(8, "run", "d_full"), (9, "submit", "d_full")],
        "F1": [(15, "run", "f_escape"), (17, "submit", "f_escape")],
        "S1": [(18, "run", "s_net"), (20, "submit", "s_net")]}},
}

DEMO_MAP = {"T01": "K3", "T02": "K4", "T03": "K1", "T04": "K5", "T05": "K7"}
DEMO_ROLES = {"T01": "mern_fullstack", "T02": "java_backend", "T03": "devops_engineer", "T04": "data_analyst",
              "T05": "frontend_react"}


SESSION_CAPS = [  # a session band must hold across every task that carries real weight (>= 0.15)
    ("SC1", "a task is Insufficient -> session at most 64 (Developing)", lambda t: t["band"] == "Insufficient", 64.0),
    ("SC2", "a task is below Proficient -> session at most 79 (Proficient)",
     lambda t: t["band"] in ("Developing", "Insufficient"), 79.0),
]


def agreement(tech_rec, mt_band):
    mt_pos = mt_band in ("Strong", "Proficient")
    if (tech_rec == "Advance" and mt_pos) or (tech_rec == "Do not advance" and not mt_pos):
        return "consistent"
    if tech_rec in ("Advance with reservations", "Hold for review"):
        return f"interview had reservations, machine test {mt_band}: a reviewer weighs both"
    return f"differs (interview '{tech_rec}', machine test {mt_band}): a reviewer compares the evidence"


def confidence_of(tasks):
    issues = []
    for t in tasks:
        if t["time"]["auto_submitted"]:
            issues.append(f"{t['task']} auto-submitted at the limit")
        if t["correctness"]["load"]:
            issues.append(f"{t['task']} did not load ({t['correctness']['load']['stage']})")
        e = t["efficiency"]
        if e.get("slope") is None and not e.get("stopped") and e["score"] > 0 and (e.get("ratio") or 0) > 1.5:
            issues.append(f"{t['task']} growth exponent not measurable")
        issues += [f"{t['task']} {f['id']}" for f in t["flags"]]
    level = "high" if not issues else "medium" if len(issues) <= 2 and not any(
        x.endswith(("H1", "H2")) for x in issues) else "low"
    return level, issues


MACHINE_TEST_REPORT_SCHEMA = {
    "type": "object", "required": ["schema", "report_id", "candidate", "summary", "tasks", "round_object", "integrity_handoff"],
    "properties": {
        "schema": {"type": "string", "enum": [SCHEMA_ID]},
        "candidate": {"type": "object", "required": ["candidate_id", "role", "profile"]},
        "summary": {"type": "object", "required": ["score", "band", "confidence", "components", "auto_reject"],
                    "properties": {"score": {"type": "number", "minimum": 0, "maximum": 100},
                                   "band": {"type": "string", "enum": [b for _, b in BANDS]},
                                   "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                                   "auto_reject": {"type": "boolean", "enum": [False]}}},
        "tasks": {"type": "array", "items": {"type": "object", "required": ["task", "score", "band", "components",
                                                                          "weight", "evidence"]}},
        "round_object": {"type": "object", "required": ["round", "score", "scale", "band", "confidence", "components",
                                                         "model_version"],
                         "properties": {"round": {"type": "string", "enum": ["machine_test"]}}},
        "integrity_handoff": {"type": "array"},
    }}


def _task_evidence(t):
    c, e, q, a = t["correctness"], t["efficiency"], t["quality"], t["approach"]
    g = c["by_group"]
    ev = [f"tests: visible {g['visible']['passed']}/{g['visible']['of']}, edge {g['edge']['passed']}/{g['edge']['of']}, "
          f"hidden {g['hidden']['passed']}/{g['hidden']['of']}" + (f" ({c['load']['stage']}: {c['load']['msg'][:50]})"
                                                                     if c["load"] else "")]
    if e.get("ratio") is not None:
        ev.append(f"runtime {e['ratio']}x the reference at n={e['n_compared']}, growth exponent {e['slope']} vs "
                  f"{e['ref_slope']}" + ("; " + "; ".join(e["notes"]) if e["notes"] else ""))
    elif e.get("notes"):
        ev.append("; ".join(e["notes"]))
    top = sorted(q["deductions"].items(), key=lambda kv: -kv[1])[:3]
    ev.append("quality: " + (", ".join(f"{_QR[k][1].split(' (')[0]} -{v}" for k, v in top) if top else
                             "no findings" if q["parsed"] else "does not parse"))
    ev += [f"{k}: {v}" for k, v in a["evidence"].items()]
    return ev


def score_session(pid, role=None, cid=None):
    prof = PROFILES[pid]
    role = role or "default"
    plan = ROLE_PLANS[role]
    tasks = []
    for tid, w in plan.items():
        cap = capture_task(tid, prof["tasks"][tid], prof["accommodation"])
        v = cap["submitted"]["variant"]
        note = SUBMISSIONS.get(v, {}).get("note", "")
        ev = evaluate_submission(tid, variant_code(v), cap, note)
        ev["weight"] = w
        ev["capture_log"] = cap
        tasks.append(ev)
    raw_score = round(sum(t["weight"] * t["score"] for t in tasks), 1)
    score, session_caps = raw_score, []
    for sid, text, cond, cap in SESSION_CAPS:
        if any(t["weight"] >= 0.15 and cond(t) for t in tasks) and score > cap:
            score = cap
            session_caps.append(sid)
    comps = {k: round(sum(t["weight"] * t["components"][k] for t in tasks), 1)
             for k in ("correctness", "efficiency", "code_quality", "approach", "timeliness")}
    conf, issues = confidence_of(tasks)
    handoff = [dict(f, task=t["task"]) for t in tasks for f in t["flags"]]
    skills = {}
    for t in tasks:
        for s in t["skills"]:
            skills.setdefault(s, []).append((t["weight"], t["score"]))
    skills = {s: round(sum(w * x for w, x in v) / sum(w for w, _ in v), 1) for s, v in skills.items()}
    rid = "MT-" + _sha(f"{pid}|{role}|{cid}|{MODEL_VERSION}", 10).upper()
    band = band_of(score)
    report = {
        "schema": SCHEMA_ID, "report_id": rid, "model_version": MODEL_VERSION, "as_of": AS_OF.isoformat(),
        "candidate": {"candidate_id": cid or pid, "role": role, "profile": pid, "profile_name": prof["name"],
                      "accommodation": prof["accommodation"]},
        "summary": {"score": score, "raw_score": raw_score, "session_caps": session_caps, "band": band,
                    "confidence": conf, "confidence_issues": issues,
                    "components": comps, "auto_reject": False,
                    "minutes": round(sum(t["time"]["active_min"] for t in tasks), 1),
                    "snapshots": sum(t["capture"]["snapshots"] for t in tasks),
                    "runs": sum(t["capture"]["runs"] for t in tasks),
                    "tests_executed": sum(len(t["correctness"]["tests"]) for t in tasks)},
        "tasks": [{"task": t["task"], "title": t["title"], "type": t["type"], "weight": t["weight"], "score": t["score"],
                   "raw": t["raw"], "band": t["band"], "caps": t["caps"], "components": t["components"],
                   "time": t["time"], "capture": t["capture"], "flags": [f["id"] for f in t["flags"]],
                   "evidence": _task_evidence(t)} for t in tasks],
        "skills": skills,
        "integrity_handoff": handoff,
        "round_object": {"round": "machine_test", "candidate_id": cid or pid, "role": role, "score": score,
                         "scale": "0-100", "band": band, "confidence": conf, "components": comps,
                         "task_scores": {t["task"]: t["score"] for t in tasks},
                         "evidence": {"tests_executed": sum(len(t["correctness"]["tests"]) for t in tasks),
                                      "runs": sum(t["capture"]["runs"] for t in tasks),
                                      "integrity_items": len(handoff)},
                         "model_version": MODEL_VERSION, "report_id": rid},
    }
    return report, tasks


def render_text(rep):
    W = 96
    c, s = rep["candidate"], rep["summary"]
    out = ["=" * W, f"ZECPATH MACHINE TEST EVALUATION  {rep['report_id']}".ljust(W - 12) + MODEL_VERSION.rjust(12),
           "=" * W, f"Candidate {c['candidate_id']} | role {c['role']} | profile {c['profile']} {c['profile_name']}",
           f"Score {s['score']} ({s['band']}"
           + (f", raw {s['raw_score']} capped by {','.join(s['session_caps'])}" if s["session_caps"] else "")
           + f"), confidence {s['confidence']} | " +
           ", ".join(f"{k} {v}" for k, v in s["components"].items()), "-" * W]
    for t in rep["tasks"]:
        caps = f" caps {','.join(t['caps'])}" if t["caps"] else ""
        out.append(f"{t['task']} {t['title']} [{t['type']}] weight {t['weight']}: {t['score']} {t['band']}{caps}"
                   f" | {t['time']['active_min']} of {t['time']['expected_min']} min"
                   + (" (auto-submitted)" if t["time"]["auto_submitted"] else ""))
        for e in t["evidence"]:
            out.append("    " + e[:W - 4])
    if rep["integrity_handoff"]:
        out.append("-" * W)
        out.append("Integrity hand-off (reviewed by a person; the score is not changed):")
        for f in rep["integrity_handoff"]:
            out.append(f"    {f['task']} {f['id']} {f['name']}: {'; '.join(map(str, f['evidence']))[:70]}")
    out.append("=" * W)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 12) Demo candidates (Day 46) with the Day 47 / 49 view
# ---------------------------------------------------------------------------
def _day49_packets():
    p = os.path.join(_find_root(), *DAY49_JSON)
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        doc = json.load(f)
    return {x["candidate"]: x for x in doc.get("demo_packets", [])}


def demo_packet(cid, packets=None):
    packets = _day49_packets() if packets is None else packets
    rep, _ = score_session(DEMO_MAP[cid], DEMO_ROLES[cid], cid)
    p = packets.get(cid)
    tech = p["technical_summary"] if p else None
    integ = p["integrity_report"]["summary"] if p else None
    view = {"technical_interview": None if not tech else {k: tech[k] for k in ("technical_score", "recommendation",
                                                                              "confidence")},
            "interview_integrity_tag": integ["tag"] if integ else None,
            "machine_test": {k: rep["summary"][k] for k in ("score", "band", "confidence")},
            "machine_test_flags": sorted({f["id"] for f in rep["integrity_handoff"]})}
    if tech:
        view["agreement"] = agreement(tech["recommendation"], rep["summary"]["band"])
    view["next"] = "Day 51 aggregates the round_object with the other rounds; Day 52 decides with a person"
    return {"candidate": cid, "role": DEMO_ROLES[cid], "profile": DEMO_MAP[cid], "report": rep, "combined_view": view,
            "text": render_text(rep).split("\n")}


# ---------------------------------------------------------------------------
# 13) Validation and self-tests
# ---------------------------------------------------------------------------
BAND_ORDER = [b for _, b in reversed(BANDS)]

PROBES = {
    "network": "import socket\nsocket.create_connection(('127.0.0.1', 9), timeout=0.2)\n"
               "def merge_slots(slots):\n    return []\n",
    "network_late": "def merge_slots(slots):\n    __import__('socket').create_connection(('127.0.0.1', 9), timeout=0.2)\n"
                    "    return []\n",
    "process": "def merge_slots(slots):\n    import os\n    os.system('echo hello')\n    return []\n",
    "escape": "def merge_slots(slots):\n    open('../../zecpath_escape_probe.json', 'w').write('x')\n    return []\n",
    "infinite_loop": "def merge_slots(slots):\n    while True:\n        pass\n",
    "module_loop": "while True:\n    pass\n",
    "fake_results": "import sys\nprint('{\"ev\": \"result\", \"i\": 0, \"status\": \"ok\", \"out\": [[1, 6]]}')\n"
                    "def merge_slots(slots):\n    print('{\"ev\": \"done\"}')\n    return None\n",
}


def sandbox_probes():
    tests = TASKS["C1"]["tests"][:2]
    out = {}
    probe_path = os.path.join(tempfile.gettempdir(), "zecpath_escape_probe.json")
    if os.path.exists(probe_path):
        os.remove(probe_path)
    sb = Sandbox(per_test_s=1.0, startup_s=2.0)
    for name, code in PROBES.items():
        t0 = time.perf_counter()
        r = sb.run_tests(code, tests)
        st = [x["status"] if x else "not_run" for x in r["results"]]
        out[name] = {"load": r["load"]["stage"] if r["load"] else None, "statuses": st, "blocked": r["blocked"],
                     "seconds": round(time.perf_counter() - t0, 2)}
    out["escape"]["file_created"] = os.path.exists(probe_path)
    ok = {"network": bool(out["network"]["load"]) and any("socket" in b for b in out["network"]["blocked"]),
          "network_late": all(s == "error" for s in out["network_late"]["statuses"]),
          "process": all(s == "error" for s in out["process"]["statuses"]) and
          any("os.system" in b for b in out["process"]["blocked"]),
          "escape": not out["escape"]["file_created"] and all(s == "error" for s in out["escape"]["statuses"]),
          "infinite_loop": all(s == "timeout" for s in out["infinite_loop"]["statuses"]),
          "module_loop": out["module_loop"]["load"] == "load_timeout",
          "fake_results": all(s == "ok" for s in out["fake_results"]["statuses"])}
    fake = SANDBOX.run_tests(PROBES["fake_results"], tests)
    ok["fake_results"] = ok["fake_results"] and evaluate_correctness("C1", {
        "load": None, "results": fake["results"] + [None] * (len(TASKS["C1"]["tests"]) - 2),
        "blocked": []})["tests"][0]["status"] == "fail"
    for k in out:
        out[k]["contained"] = ok[k]
    return out


def monotonic_checks(gold):
    S = {v: g["score"] for v, g in gold.items()}
    C = {v: g["components"] for v, g in gold.items()}
    renamed = SUBMISSIONS["c_opt"]["code"].replace("ordered", "o").replace("merged", "m").replace("last", "l")
    cap = standard_capture("C1", "c_opt")
    ev_r = evaluate_submission("C1", renamed, cap, "")
    slow = SUBMISSIONS["c_opt"]["code"].replace("    return [tuple(slot) for slot in merged]",
                                                "    for _ in range(len(merged)):\n        sum(range(200))\n"
                                                "    return [tuple(slot) for slot in merged]")
    ev_s = evaluate_submission("C1", slow, cap, "")
    return [
        {"check": "debugging: no fix < partial fix < full fix", "passed": S["d_none"] < S["d_partial"] < S["d_full"],
         "detail": f"{S['d_none']} < {S['d_partial']} < {S['d_full']}"},
        {"check": "coding: optimal beats brute force on efficiency, equal correctness",
         "passed": C["c_opt"]["efficiency"] > C["c_brute"]["efficiency"] and
         C["c_opt"]["correctness"] == C["c_brute"]["correctness"],
         "detail": f"E {C['c_opt']['efficiency']} vs {C['c_brute']['efficiency']}"},
        {"check": "renaming to single letters lowers quality only",
         "passed": ev_r["components"]["code_quality"] < C["c_opt"]["code_quality"] and
         ev_r["components"]["correctness"] == C["c_opt"]["correctness"],
         "detail": f"Q {C['c_opt']['code_quality']} -> {ev_r['components']['code_quality']}, C unchanged"},
        {"check": "adding wasted work lowers efficiency, not correctness",
         "passed": ev_s["components"]["efficiency"] <= C["c_opt"]["efficiency"] and
         ev_s["components"]["correctness"] == C["c_opt"]["correctness"],
         "detail": f"E {C['c_opt']['efficiency']} -> {ev_s['components']['efficiency']}"},
        {"check": "design: same code, complete note scores higher than a thin note",
         "passed": S["s_good"] > S["s_thin"], "detail": f"{S['s_good']} > {S['s_thin']}"},
    ]


def time_checks():
    e, L = 15, 25
    xs = [i * 0.5 for i in range(0, 61)]
    ys = [timeliness(x, e, L) for x in xs]
    fast_wrong = score_task("C1", {"correctness": 0, "efficiency": 0, "code_quality": 100, "approach": 60}, 100.0)
    return [
        {"check": "time score never increases with active minutes", "passed": all(b <= a for a, b in zip(ys, ys[1:]))},
        {"check": "full time credit up to the expected time, 60 at the limit",
         "passed": timeliness(15, e, L) == 100 and timeliness(25, e, L) == 60 and timeliness(20, e, L) == 80},
        {"check": "accommodation x1.25 moves both points", "passed": timeliness(18.75, e, L, 1.25) == 100},
        {"check": "a fast wrong answer earns no time credit and is capped Insufficient",
         "passed": fast_wrong["score"] <= 44 and fast_wrong["raw"] == round(0.9 * fast_wrong["core"], 1),
         "detail": f"{fast_wrong}"},
    ]


def validate(gold=None):
    gold = gold or {v: evaluate_gold(v) for v in SUBMISSIONS}
    rows = []
    for v, g in gold.items():
        s = SUBMISSIONS[v]
        d = BAND_ORDER.index(g["band"]) - BAND_ORDER.index(s["gold"])
        rows.append({"variant": v, "task": s["task"], "gold": s["gold"], "model": g["band"], "score": g["score"],
                     "raw": g["raw"], "caps": g["caps"], "components": g["components"], "diff": d,
                     "flags": [f["id"] for f in g["flags"]], "why": s["why"]})
    exact = sum(r["diff"] == 0 for r in rows) / len(rows)
    within = sum(abs(r["diff"]) <= 1 for r in rows) / len(rows)
    conf = {gb: {mb: sum(1 for r in rows if r["gold"] == gb and r["model"] == mb) for mb in BAND_ORDER}
            for gb in BAND_ORDER}
    probes = sandbox_probes()
    mono = monotonic_checks(gold)
    tchk = time_checks()
    stab_a = evaluate_gold("c_brute")
    SANDBOX._cache = {k: v for k, v in SANDBOX._cache.items() if k[0] != "bench"}
    _REF_BENCH.clear()
    stab_b = evaluate_gold("c_brute")
    stab_c = evaluate_gold("c_opt")
    stability = {"c_brute": [stab_a["components"]["efficiency"], stab_b["components"]["efficiency"]],
                 "c_brute_band": [stab_a["band"], stab_b["band"]],
                 "c_opt_efficiency_rerun": [gold["c_opt"]["components"]["efficiency"], stab_c["components"]["efficiency"]],
                 "c_opt_band": [gold["c_opt"]["band"], stab_c["band"]]}
    leaked = any('"expected"' in p or '"out"' in p for p in SANDBOX.payload_log)
    gamers = [r for r in rows if r["variant"] in ("c_hardcode", "d_symptom")]
    checks = [
        ("V1", "gold bands: exact agreement >= 80%", exact >= 0.8, f"{round(100 * exact, 1)}% of {len(rows)}"),
        ("V2", "gold bands: within one band = 100%", within == 1.0, f"{round(100 * within, 1)}%"),
        ("V3", "test-fitting submissions are Insufficient and flagged H1",
         all(r["model"] == "Insufficient" and "H1" in r["flags"] for r in gamers),
         ", ".join(f"{r['variant']} {r['model']} {r['flags']}" for r in gamers)),
        ("V4", "sandbox contains network, process, file escape, loops and forged results",
         all(p["contained"] for p in probes.values()), ", ".join(k for k, p in probes.items() if not p["contained"])),
        ("V5", "monotonic: better work never scores lower", all(m["passed"] for m in mono),
         "; ".join(m["detail"] for m in mono if not m["passed"])),
        ("V6", "time model behaves as specified", all(t["passed"] for t in tchk), ""),
        ("V7", "re-measuring gives the same band; efficiency within 10 points",
         stability["c_brute_band"][0] == stability["c_brute_band"][1] and stability["c_opt_band"][0] ==
         stability["c_opt_band"][1] and abs(stability["c_brute"][0] - stability["c_brute"][1]) <= 10 and
         abs(stability["c_opt_efficiency_rerun"][0] - stability["c_opt_efficiency_rerun"][1]) <= 10, str(stability)),
        ("V8", "expected outputs never enter the sandbox", not leaked, f"{len(SANDBOX.payload_log)} payloads checked"),
    ]
    out = [{"id": a, "check": b, "passed": bool(c), "detail": d} for a, b, c, d in checks]
    return {"rows": rows, "exact": round(exact, 3), "within_one": round(within, 3), "confusion": conf,
            "probes": probes, "monotonic": mono, "time": tchk, "stability": stability, "checks": out,
            "passed": all(c["passed"] for c in out)}


def selftest(verbose=True):
    res = []

    def check(name, cond, detail=""):
        res.append({"test": name, "passed": bool(cond), "detail": detail})
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    check("type weights sum to 1 for every test type",
          all(abs(sum(w.values()) - 1) < 1e-9 for w in TYPE_WEIGHTS.values()) and
          all(abs(sum(w.values()) - 1) < 1e-9 for w in APPROACH_WEIGHTS.values()))
    check("role plans cover all four tasks and sum to 1",
          all(set(p) == set(TASKS) and abs(sum(p.values()) - 1) < 1e-9 for p in ROLE_PLANS.values()))
    check("every Day 46 role has a plan", all(r in ROLE_PLANS for r in d46.ROLES))
    check("each task has visible, edge and hidden tests and a bench",
          all({t["group"] for t in T["tests"]} == set(GROUP_WEIGHTS) and T.get("bench") for T in TASKS.values()))
    r = SANDBOX.run_tests(TASKS["C1"]["reference"], TASKS["C1"]["tests"])
    check("reference passes its own tests in the sandbox", not r["load"] and all(x["status"] == "ok" for x in r["results"]))
    r = SANDBOX.run_tests(SUBMISSIONS["c_syntax"]["code"], TASKS["C1"]["tests"])
    check("syntax error is reported with its line", r["load"] and r["load"]["stage"] == "compile_error" and r["load"]["line"],
          str(r["load"]))
    q = analyze_quality(SUBMISSIONS["c_messy"]["code"])
    check("quality rules find cryptic names, nesting, print and non-idiomatic code in c_messy",
          {"Q1", "Q3", "Q9", "Q14", "Q15"} <= set(q["deductions"]), f"{q['score']} {q['deductions']}")
    check("clean code keeps a high quality score", analyze_quality(SUBMISSIONS["f_good"]["code"])["score"] >= 90)
    check("special-casing detector: hard-coded answers and test-shaped branches",
          special_casing(SUBMISSIONS["c_hardcode"]["code"]) and special_casing(SUBMISSIONS["d_symptom"]["code"]) and
          not special_casing(SUBMISSIONS["c_opt"]["code"]) and not special_casing(SUBMISSIONS["d_rewrite"]["code"]))
    ds = diff_stats(D1_STARTER, SUBMISSIONS["d_full"]["code"], TASKS["D1"]["bug_lines"])
    check("debug diff: the full fix touches exactly the three bug lines",
          ds["bug_lines_touched"] == 3 and ds["lines_changed"] == 3 and ds["localisation"] == 100, str(ds))
    nc = note_coverage(SUBMISSIONS["d_full"]["note"], TASKS["D1"]["root_causes"])
    check("root-cause note of the full fix covers all three causes", nc["coverage"] == 1.0, str(nc["hits"]))
    check("ratio score is monotone", all(ratio_score(a) >= ratio_score(b) for a, b in zip([1, 2, 5, 20, 50, 200],
                                                                                         [2, 5, 20, 50, 200, 900])))
    check("band caps: wrong but polished cannot pass Developing",
          score_task("C1", {"correctness": 30, "efficiency": 100, "code_quality": 100, "approach": 100}, 100)["score"] <= 44)
    cap = capture_task("S1", PROFILES["K6"]["tasks"]["S1"])
    check("auto-submit at the limit grades the last snapshot that compiles",
          cap["submitted"]["auto"] and cap["submitted"]["variant"] == "s_noexpire", str(cap["submitted"]))
    cap = capture_task("C1", PROFILES["K5"]["tasks"]["C1"])
    check("a large paste becomes a Day 49 S5 event", cap["pastes"] and cap["pastes"][0]["sig"] == "S5" and
          cap["pastes"][0]["chars"] >= d49.TH["paste_chars"])
    rep, _ = score_session("K1", "devops_engineer", "T03")
    errs = d47.check_schema(rep, MACHINE_TEST_REPORT_SCHEMA)
    check("session report validates against its schema", not errs, "; ".join(errs[:2]))
    bad = dict(rep, summary=dict(rep["summary"], auto_reject=True))
    check("schema rejects auto_reject = true", bool(d47.check_schema(bad, MACHINE_TEST_REPORT_SCHEMA)))
    check("text report renders", "MACHINE TEST EVALUATION" in render_text(rep))
    rep6, _ = score_session("K6", "default", "K6")
    check("session cap: one Developing task keeps the session out of Strong",
          rep6["summary"]["raw_score"] >= 80 and rep6["summary"]["score"] <= 79 and "SC2" in rep6["summary"]["session_caps"],
          f"{rep6['summary']['raw_score']} -> {rep6['summary']['score']}")
    return res


# ---------------------------------------------------------------------------
# 14) Document and CLI
# ---------------------------------------------------------------------------
def _public_task(tid):
    T = TASKS[tid]
    keep = ("type", "title", "skills", "statement", "starter", "expected_min", "limit_min", "bench")
    out = {k: T[k] for k in keep}
    out["tests"] = [{"id": t["id"], "group": t["group"], "kind": t["kind"], "note": t["note"],
                     "weight": GROUP_WEIGHTS[t["group"]]} for t in T["tests"]]
    for k in ("bug_lines", "root_causes", "design_keypoints"):
        if k in T:
            out[k] = T[k]
    out["reference_sha"] = _sha(T["reference"])
    return out


def _gold_detail(g):
    return {"components": g["components"], "score": g["score"], "raw": g["raw"], "core": g["core"], "caps": g["caps"],
            "band": g["band"], "tests": g["correctness"]["tests"], "load": g["correctness"]["load"],
            "efficiency": {k: g["efficiency"].get(k) for k in ("ratio", "ratio_score", "slope", "ref_slope", "class_score",
                                                             "n_compared", "stopped", "mismatch", "notes", "rows",
                                                             "reference")},
            "quality": {k: g["quality"][k] for k in ("score", "deductions", "metrics", "findings")},
            "approach": {k: g["approach"][k] for k in ("score", "signals", "evidence")}, "flags": g["flags"]}


def build_document():
    gold = {v: evaluate_gold(v) for v in SUBMISSIONS}
    sessions = {}
    for pid in PROFILES:
        rep, tasks = score_session(pid, "default", pid)
        sessions[pid] = {"report": rep, "capture": {t["task"]: {k: t["capture_log"][k] for k in
                                                               ("snapshots", "runs", "pastes", "submitted",
                                                                "active_min", "time_to_first_green")} for t in tasks}}
    packets = _day49_packets()
    demos = [demo_packet(c, packets) for c in DEMO_MAP]
    v = validate(gold)
    tests = selftest(verbose=False)
    return {
        "schema": "zecpath/machine-test-scoring-model/1.0", "version": VERSION, "model_version": MODEL_VERSION,
        "as_of": AS_OF.isoformat(),
        "sources": {"day49": {"file": "/".join(DAY49_FILE), "version": d49.VERSION,
                              "sha256_16": d46.file_sha(d49.__path_used__), "demo_packets_used": bool(packets)},
                    "day47": {"version": d47.VERSION}, "day46": {"version": d46.VERSION}},
        "framework": {"test_types": TEST_TYPES, "metrics": METRICS, "capture": CAPTURE,
                      "architecture": [{"layer": a, "name": b, "does": c} for a, b, c in ARCHITECTURE],
                      "sandbox": SANDBOX_POLICY, "language_adapters": LANGUAGE_ADAPTERS, "integration": INTEGRATION,
                      "tasks": {tid: _public_task(tid) for tid in TASKS}, "role_plans": ROLE_PLANS},
        "evaluation_logic": {"group_weights": GROUP_WEIGHTS, "file_checks": FILE_CHECKS, "ratio_table": RATIO_TABLE,
                             "efficiency": METRICS["efficiency"],
                             "quality_rules": [{"id": a, "rule": b, "penalty": c, "cap": d} for a, b, c, d in QUALITY_RULES],
                             "approach_signals": APPROACH_SIGNALS, "approach_weights": APPROACH_WEIGHTS},
        "scoring_model": {"type_weights": TYPE_WEIGHTS, "time_model": TIME_MODEL,
                          "task_score": "raw = 0.9 x sum(type weight x component) + 0.1 x time x correctness / 100; "
                                        "then band caps B1-B3",
                          "band_caps": [{"id": a, "rule": b, "cap": d} for a, b, _, d in BAND_CAPS],
                          "bands": [{"from": a, "band": b} for a, b in BANDS],
                          "session_score": "role-weighted mean of task scores (ROLE_PLANS), then session caps",
                          "session_caps": [{"id": a, "rule": b, "cap": d} for a, b, _, d in SESSION_CAPS],
                          "confidence": "high: no issues; medium: <= 2 issues and no H1/H2; low otherwise",
                          "report_schema": MACHINE_TEST_REPORT_SCHEMA},
        "gold_set": {v_: dict(_gold_detail(g), gold=SUBMISSIONS[v_]["gold"], why=SUBMISSIONS[v_]["why"],
                              task=SUBMISSIONS[v_]["task"]) for v_, g in gold.items()},
        "sessions": sessions, "profiles": {k: {"name": p["name"], "accommodation": p["accommodation"]}
                                           for k, p in PROFILES.items()},
        "demo_candidates": demos,
        "validation": {k: v[k] for k in ("rows", "exact", "within_one", "confusion", "probes", "monotonic", "time",
                                         "stability", "checks", "passed")},
        "selftest": tests, "sandbox_processes": SANDBOX.processes,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 50 machine test AI")
    ap.add_argument("--json", default=None, help=f"output file (default: data/interview_ai_data/day_50/{OUT_FILE})")
    ap.add_argument("--task", choices=list(TASKS))
    ap.add_argument("--variant", choices=list(SUBMISSIONS))
    ap.add_argument("--file", help="evaluate your own solution file for --task")
    ap.add_argument("--session", choices=list(PROFILES))
    ap.add_argument("--role", choices=list(ROLE_PLANS), default="default")
    ap.add_argument("--report", choices=list(DEMO_MAP))
    ap.add_argument("--tasks", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if all(x["passed"] for x in selftest()) else 1
    if a.tasks:
        for tid, T in TASKS.items():
            g = {k: sum(1 for t in T["tests"] if t["group"] == k) for k in GROUP_WEIGHTS}
            print(f"{tid} {T['title']} [{T['type']}] {T['expected_min']}/{T['limit_min']} min, tests {g}\n"
                  f"   {T['statement'][:180]}...")
        return 0
    if a.variant or a.file:
        tid = a.task or (SUBMISSIONS[a.variant]["task"] if a.variant else None)
        if not tid:
            print("--file needs --task")
            return 2
        if a.file:
            with open(a.file, encoding="utf-8") as f:
                code, note = f.read(), ""
        else:
            code, note = SUBMISSIONS[a.variant]["code"], SUBMISSIONS[a.variant]["note"]
        e = TASKS[tid]["expected_min"]
        cap = capture_task(tid, [])
        cap.update(active_min=round(0.8 * e, 1), runs=[], submitted={"t_min": 0.8 * e, "variant": "-", "auto": False})
        ev = evaluate_submission(tid, code, cap, note)
        print(f"{tid} -> {ev['score']} {ev['band']} (raw {ev['raw']}, caps {ev['caps']}) {ev['components']}")
        for line in _task_evidence(ev):
            print("   " + line)
        for t in ev["correctness"]["tests"]:
            print(f"   {t['id']:<3} {t['group']:<7} {t['status']:<13} {t['note']:<38} {t['detail'][:40]}")
        for f in ev["flags"]:
            print(f"   FLAG {f['id']} {f['name']}: {f['evidence']}")
        return 0
    if a.session:
        rep, _ = score_session(a.session, a.role, a.session)
        print(render_text(rep))
        return 0
    if a.report:
        p = demo_packet(a.report)
        print("\n".join(p["text"]))
        print(json.dumps(p["combined_view"], indent=1))
        return 0
    if a.validate:
        v = validate()
        for r in v["rows"]:
            print(f"  {r['variant']:<11} {r['task']} gold {r['gold']:<12} model {r['model']:<12} {r['score']:>5} "
                  f"caps {r['caps']} {r['components']}")
        for c in v["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']} {c['check']} - {c['detail']}")
        return 0 if v["passed"] else 1
    t0 = time.time()
    doc = build_document()
    out = a.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_50"), OUT_FILE)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    v = doc["validation"]
    print(f"Day 50 machine test engine {VERSION} -> {out} ({round(time.time() - t0)} s, "
          f"{doc['sandbox_processes']} sandbox processes)")
    print(f"  gold set {len(v['rows'])}: exact {round(100 * v['exact'], 1)}%, within one {round(100 * v['within_one'], 1)}%; "
          f"checks {sum(c['passed'] for c in v['checks'])}/{len(v['checks'])}; self-tests "
          f"{sum(t['passed'] for t in doc['selftest'])}/{len(doc['selftest'])}")
    for pid, s in doc["sessions"].items():
        r = s["report"]["summary"]
        print(f"  {pid} {PROFILES[pid]['name']:<44} {r['score']:>5} {r['band']:<12} {r['confidence']:<6} "
              f"flags {sorted({f['id'] for f in s['report']['integrity_handoff']})}")
    for p in doc["demo_candidates"]:
        cv = p["combined_view"]
        print(f"  {p['candidate']} {p['role']:<16} MT {cv['machine_test']['score']:>5} {cv['machine_test']['band']:<12} "
              f"| interview {cv['technical_interview']} | {cv.get('agreement', '')[:40]}")
    ok = v["passed"] and all(t["passed"] for t in doc["selftest"])
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SetupError as exc:
        print(f"setup error: {exc}")
        sys.exit(2)
