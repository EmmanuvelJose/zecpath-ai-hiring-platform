"""
Day 60 - Performance Tuning & Scalability
=========================================
Zecpath AI Recruitment Platform. Day 57 stabilised the AI engines (release zecpath-ai 1.1.0-stable) and Day 59
put them behind one API gateway (5 AI APIs, job queue, outbox, webhooks). Day 60 makes that stack fast enough
for real hiring volumes and plans how it scales out. Nothing upstream is edited: Day 59 is loaded by path
(it loads Days 8-57) and every optimisation is installed in memory, can be uninstalled, and is checked against
the unoptimised result.

One file covers the three Day 60 deliverables:

  1) Optimized AI services
       - inference: OPT-01 exact fast statistics kernel (Days 46-49), OPT-02/03 Day 49 live-monitor hot loops
         rewritten (O(n^2) -> O(n log n)), OPT-04 parallel sandbox lanes for the Day 50 machine test, OPT-05
         round overlap (machine test runs beside the HR + technical rounds), OPT-06 warm start
       - API latency: OptimizedGateway (Day 59 Gateway subclass) with secondary indexes, indexed job claim,
         route index, JWT verification cache, versioned read cache for GET endpoints
       - batching: POST /v1/resumes/batch (<= 100 resumes, de-duplicated, chunked resume.batch jobs)
       - memory and caching: TieredCache (L1 LRU with byte budget + TTL, L2 shared sqlite file), bounded engine
         caches, AI-context retirement after the human decision, per-candidate trim of the Day 51 data
  2) Performance benchmarking report -> build(): baseline vs optimised pipeline (per stage), 1 vs 4 worker
       processes, API latency as the database grows, batch vs single ingestion, real-time scoring replicas
       behind a load balancer under Poisson load (3 policies), memory growth per application
  3) Scalability strategy document -> SERVICE_PLAN (microservices, scaling signals, limits), load-balancing
       design, ConsistentHashRing test, autoscaling cluster simulation calibrated with the measured service
       times (fixed vs autoscaled, monolith vs microservices), capacity plan for 10k / 100k / 1M applications

Usage
-----
  python performance_scaling_engine.py               # full build -> performance_benchmark_report.json (~6 min)
  python performance_scaling_engine.py --pipeline    # baseline vs optimised pipeline only
  python performance_scaling_engine.py --loadtest    # real-time scoring replicas under load
  python performance_scaling_engine.py --simulate    # cluster autoscaling simulation (uses defaults if no build)
  python performance_scaling_engine.py --selftest
Exit codes: 0 success, 1 a check failed, 2 setup error.
"""
import argparse
import bisect
import collections
import contextlib
import copy
import ctypes
import gc
import hashlib
import heapq
import importlib.util
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import sqlite3
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
import types
from concurrent.futures import ThreadPoolExecutor

VERSION = "1.0.0"
SPEC_ID = "zecpath/performance-scaling/1.0"
OUT_FILE = "performance_benchmark_report.json"
AS_OF = "2026-10-07"
DAY59 = ("ai_platform", "ai_integration_gateway.py")
DAY47 = ("interview_ai", "technical_scoring_engine.py")
SEED = 6006
ROLE = os.environ.get("ZECPATH60_ROLE", "main")       # 'replica' processes load only the Day 47 scorer


class SetupError(RuntimeError):
    pass


def find_root():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()):
        if os.path.isfile(os.path.join(c, *DAY59)):
            return c
    raise SetupError("Day 59 ai_integration_gateway.py not found (expected under 'ai_platform/')")


def _load(parts, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(find_root(), *parts))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


d59 = d57 = d56 = None
_SETUP_ERROR = None
if ROLE != "replica":
    try:
        d59 = _load(DAY59, "zecpath60_d59")
        d57, d56 = d59.d57, d59.d56
        if d57 is None:
            raise SetupError(d59._SETUP_ERROR)
    except Exception as _e:                             # reported by main() with exit code 2
        d59 = d57 = d56 = None
        _SETUP_ERROR = f"{type(_e).__name__}: {_e}"


# ---------------------------------------------------------------------------
# 1) Measurement helpers
# ---------------------------------------------------------------------------
def pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summ(xs, nd=2):
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), nd), "p50": round(pct(xs, 50), nd),
            "p95": round(pct(xs, 95), nd), "p99": round(pct(xs, 99), nd), "max": round(max(xs), nd)}


@contextlib.contextmanager
def gc_paused():
    on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if on:
            gc.enable()


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def process_memory():
    """Working set / private bytes of this process (Windows API; ru_maxrss elsewhere)."""
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                mb = 1 / 2 ** 20
                return {"working_set_mb": round(pmc.WorkingSetSize * mb, 1),
                        "peak_working_set_mb": round(pmc.PeakWorkingSetSize * mb, 1),
                        "private_mb": round(pmc.PagefileUsage * mb, 1)}
        except Exception:
            pass
    try:
        import resource
        return {"peak_working_set_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# 2) Inference optimizations (installed in memory, reversible, checked against the originals)
# ---------------------------------------------------------------------------
def _scaled(xs):
    """Numbers as integers over one power-of-two denominator: x_i = a_i / D exactly (None if not all finite)."""
    nums, dens = [], []
    for x in xs:
        t = type(x)
        if t is float:
            if not math.isfinite(x):
                return None
        elif t is not int:
            return None
        n, d = x.as_integer_ratio()
        nums.append(n)
        dens.append(d)
    if not nums:
        return None
    D = max(dens)
    return [n * (D // d) for n, d in zip(nums, dens)], D


def exact_mean(data):
    """statistics.mean, bit for bit, with integer arithmetic instead of Fractions."""
    xs = list(data)
    if not xs or not any(type(x) is float for x in xs):
        return statistics.mean(xs)
    s = _scaled(xs)
    if s is None:
        return statistics.mean(xs)
    a, D = s
    return sum(a) / (D * len(a))                        # int / int true division is correctly rounded


def exact_pstdev(data, mu=None):
    """statistics.pstdev, bit for bit: exact sum of squares N / (n^3 D^2), correctly rounded square root."""
    xs = list(data)
    if mu is not None or not xs or not any(type(x) is float for x in xs):
        return statistics.pstdev(xs, mu)
    s = _scaled(xs)
    if s is None:
        return statistics.pstdev(xs)
    a, D = s
    n, A = len(a), sum(a)
    N = sum((n * v - A) ** 2 for v in a)
    return statistics._float_sqrt_of_frac(N, n ** 3 * D * D)


def stats_shim():
    ns = types.SimpleNamespace(**{k: getattr(statistics, k) for k in dir(statistics) if not k.startswith("__")})
    ns.mean, ns.pstdev = exact_mean, exact_pstdev
    return ns


def make_fast_cluster(d49, orig):
    """Day 49 densest look-away box: candidates by bisect on x instead of all pairs (same members, same order)."""
    def _cluster(looks):
        n = len(looks)
        if n < 24:
            return orig(looks)
        box = d49.TH["cluster_box_deg"]
        pts = [e["where"] for e in looks]
        if not all(isinstance(p[0], (int, float)) and isinstance(p[1], (int, float)) and math.isfinite(p[0])
                   and math.isfinite(p[1]) for p in pts):
            return orig(looks)
        order = sorted(range(n), key=lambda i: pts[i][0])
        sx = [pts[i][0] for i in order]
        best = []
        for e in looks:
            cx, cy = e["where"]
            lo, hi = bisect.bisect_left(sx, cx - box - 1e-6), bisect.bisect_right(sx, cx + box + 1e-6)
            if hi - lo <= len(best):                    # cannot beat the current best
                continue
            m = [looks[i] for i in sorted(order[lo:hi]) if abs(pts[i][0] - cx) <= box and abs(pts[i][1] - cy) <= box]
            if len(m) > len(best):
                best = m
        centre = None
        if best:
            centre = [round(d49._median([x["where"][0] for x in best]), 1), round(d49._median([x["where"][1] for x in best]), 1)]
        return best, centre
    return _cluster


def make_fast_voice(d49, orig):
    """Day 49 pre-answer voice lift: one 'inside a window' mask per second instead of testing every window."""
    def _pre_answer_voice(evs, ctx, upto):
        back, fwd = d49.TH["pre_answer_s"]
        wins = {k: (ctx.qs[k]["answer"][0] - back, ctx.qs[k]["answer"][0] + fwd) for k in d49._answered(ctx, upto)}
        if not all(math.isfinite(a) and math.isfinite(b) for a, b in wins.values()):
            return orig(evs, ctx, upto)
        s3 = [e for e in evs if e["sig"] == "S3"]
        hits = {}
        for e in s3:
            for k, (a, b) in wins.items():
                if a <= e["start"] < b or (e["start"] < a < e["end"]):
                    hits.setdefault(k, []).append(e)
        other = set()
        for e in s3:
            other.update(range(int(e["start"]), int(e["end"])))
        limit = min(int(upto), len(ctx.silent))
        inside = bytearray(max(limit, 0))
        for a, b in wins.values():
            for s in range(max(0, math.floor(a - 0.5) - 1), min(limit, math.ceil(b) + 1)):
                if a <= s + 0.5 < b:
                    inside[s] = 1
        pre_o = pre_s = rest_o = rest_s = 0
        sil = ctx.silent
        for s in range(limit):
            if not sil[s]:
                continue
            if inside[s]:
                pre_s += 1
                pre_o += s in other
            else:
                rest_s += 1
                rest_o += s in other
        rate_pre = pre_o / max(pre_s, 1)
        rate_rest = (rest_o + 1) / (rest_s + 20)
        return hits, round(rate_pre / rate_rest, 2), {"pre": [pre_o, pre_s], "rest": [rest_o, rest_s]}
    return _pre_answer_voice


class SandboxLanes:
    """Day 50: the tasks of one machine test run in parallel lanes (each task = its own sandbox processes);
    at most `bench_slots` benchmarks run at once so measured timings do not compete for cores."""

    def __init__(self, d50, bench_slots=2):
        self.d50, self.slots = d50, bench_slots
        self.orig = {"bench": d50.Sandbox.__dict__["bench"], "cap": d50.capture_task,
                     "ev": d50.evaluate_submission, "ss": d50.score_session}
        self.memo, self.lock = {}, threading.Lock()

    def install(self, patches):
        d50, o, sem = self.d50, self.orig, threading.BoundedSemaphore(self.slots)

        def bench(sb, code, spec):
            with sem:
                return o["bench"](sb, code, spec)

        def cap(tid, task, acc):
            with self.lock:
                hit = self.memo.pop(("cap", tid, id(task), acc), None)
            return hit if hit is not None else o["cap"](tid, task, acc)

        def ev(tid, code, capd, note):
            with self.lock:
                hit = self.memo.pop(("ev", tid, id(capd)), None)
            return hit if hit is not None else o["ev"](tid, code, capd, note)

        def score_session(pid, role=None, cid=None):
            prof = d50.PROFILES[pid]
            plan = d50.ROLE_PLANS[role or "default"]

            def lane(tid):
                c = o["cap"](tid, prof["tasks"][tid], prof["accommodation"])
                v = c["submitted"]["variant"]
                return tid, c, o["ev"](tid, d50.variant_code(v), c, d50.SUBMISSIONS.get(v, {}).get("note", ""))
            with ThreadPoolExecutor(len(plan)) as ex:
                done = list(ex.map(lane, list(plan)))
            with self.lock:
                for tid, c, e in done:                  # the original function then picks them up in its own order
                    self.memo[("cap", tid, id(prof["tasks"][tid]), prof["accommodation"])] = c
                    self.memo[("ev", tid, id(c))] = e
            return o["ss"](pid, role, cid)
        patches.set(d50.Sandbox, "bench", bench)
        patches.set(d50, "capture_task", cap)
        patches.set(d50, "evaluate_submission", ev)
        patches.set(d50, "score_session", score_session)


_MISSING = object()

OPTIMIZATIONS = {
    "OPT-01": {"title": "Exact fast statistics kernel", "where": "Days 46-49 (statistics.mean / pstdev)",
               "kind": "inference", "exactness": "bit-identical (integer arithmetic, same rounding)",
               "why": "statistics.* sums Fractions; the gaze dispersion of every fixation called pstdev ~113k times "
                      "per cohort. A float shortcut changed one displayed value (74.3 -> 74.4), so the kernel is exact."},
    "OPT-02": {"title": "Densest look-away box by sort + bisect", "where": "Day 49 _cluster (live monitor)",
               "kind": "inference", "exactness": "identical members and order",
               "why": "all-pairs O(n^2) search re-run on every live evaluation (1,834 per cohort)"},
    "OPT-03": {"title": "Pre-answer voice windows as one per-second mask", "where": "Day 49 _pre_answer_voice",
               "kind": "inference", "exactness": "identical counts and lift",
               "why": "every silent second was tested against every answer window (2.6M generator steps)"},
    "OPT-04": {"title": "Parallel sandbox lanes", "where": "Day 50 score_session (machine test)",
               "kind": "inference", "exactness": "bands identical; scores within the Day 50 timing drift (<= 0.4)",
               "why": "the four tasks ran one after another although each runs in its own sandbox processes; "
                      "benchmarks are limited to 2 at a time so timings stay comparable"},
    "OPT-05": {"title": "Round overlap", "where": "interview rounds job / journey",
               "kind": "latency", "exactness": "same round results; rounds re-ordered to the original order",
               "why": "the machine test waits on sandbox processes while HR + technical use the CPU: run them together"},
    "OPT-06": {"title": "Warm start", "where": "worker start-up",
               "kind": "latency", "exactness": "no change in results",
               "why": "reference benchmarks, the first journey and regex compilation moved from the first request "
                      "to start-up; readiness is reported only after warm-up"},
    "OPT-07": {"title": "Bounded engine caches + per-candidate trim + context retirement", "where": "Days 50/51/56, Day 59 AIServices",
               "kind": "memory", "exactness": "no change in results",
               "why": "tech/machine-test caches, the Day 51 demo lists and every AI context grew with each application"},
}
API_OPTIMIZATIONS = {
    "API-01": "Secondary indexes on jobs(status, run_at), outbox(published), deliveries(status, next_at), sessions, audit",
    "API-02": "Indexed job claim: only due jobs, ORDER BY run_at, rowid LIMIT 1 (Day 59 read and decoded every job per claim)",
    "API-03": "Route index (resource segment -> candidate endpoints) instead of trying all 18 regexes",
    "API-04": "JWT verification cache: signature and JSON decode once per token; expiry, revocation and key checked every call",
    "API-05": "Versioned read cache for GET endpoints: the application's write version is part of the key",
    "API-06": "Batch ingestion: POST /v1/resumes/batch, one request / transaction for up to 100 resumes, chunked jobs",
    "API-07": "AI context retired after the human decision (reads are served from the database)",
}


class LRUDict(collections.OrderedDict):
    """A dict with a size limit (oldest entries evicted); used to bound the engines' memo caches."""

    def __init__(self, maxlen, *a, **kw):
        self.maxlen, self.evicted = maxlen, 0
        super().__init__(*a, **kw)

    def __getitem__(self, k):
        v = super().__getitem__(k)
        self.move_to_end(k)
        return v

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        self.move_to_end(k)
        while len(self) > self.maxlen:
            self.popitem(last=False)
            self.evicted += 1


class PerfPatches:
    """Installs OPT-01..OPT-04 and OPT-07 on a Day 57 system's modules; uninstall() restores every attribute."""

    def __init__(self, P):
        self.P, self.saved, self.installed = P, [], []

    def set(self, obj, name, value):
        self.saved.append((obj, name, vars(obj).get(name, _MISSING)))
        setattr(obj, name, value)

    def install(self, ids=("OPT-01", "OPT-02", "OPT-03", "OPT-04", "OPT-07")):
        P = self.P
        if "OPT-01" in ids:
            shim = stats_shim()
            for m in (P.d46, P.d47, P.d48, P.d49):
                self.set(m, "statistics", shim)
        if "OPT-02" in ids:
            self.set(P.d49, "_cluster", make_fast_cluster(P.d49, P.d49._cluster))
        if "OPT-03" in ids:
            self.set(P.d49, "_pre_answer_voice", make_fast_voice(P.d49, P.d49._pre_answer_voice))
        if "OPT-04" in ids:
            SandboxLanes(P.d50).install(self)
        if "OPT-07" in ids:
            self.set(P, "tech_cache", LRUDict(256, P.tech_cache))
            self.set(P, "mt_cache", LRUDict(256, P.mt_cache))
            self.set(P.d50.SANDBOX, "_cache", LRUDict(2048, P.d50.SANDBOX._cache))
        self.installed = list(ids)
        return self

    def uninstall(self):
        for obj, name, old in reversed(self.saved):
            if old is _MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, old)
        self.saved, self.installed = [], []


def trim_candidate(P, cid):
    """OPT-07: drop a decided candidate's entries from the shared Day 51 data (lists scanned on every round)."""
    s = P.s51.data
    s["day47"]["demo_reports"] = [r for r in s["day47"]["demo_reports"] if r["id"] != cid]
    s["day50"]["demo_candidates"] = [x for x in s["day50"]["demo_candidates"] if x["candidate"] != cid]
    s["day45"]["demo_results"]["candidates"].pop(cid, None)


def warm_up(S):
    """OPT-06: everything a first request would otherwise pay for, done at start-up (timed)."""
    P, out = S.P, {}
    t = time.perf_counter()
    for tid in P.d50.TASKS:
        P.d50.reference_bench(tid)
    out["reference_benchmarks_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    S.journey()
    out["first_journey_s"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    for g in P.d47.GOLD[:4]:
        P.scorer47.score(g[4], P.scorer47.item_for(g[1], stage=g[2], skill=g[3]))
    out["scorer_s"] = round(time.perf_counter() - t, 3)
    return out


def overlapped_run(J, c):
    """OPT-05 for a whole journey: StableJourney.run with the machine test started after screening in a thread."""
    J._cid = c.get("id")
    ctx = {"c": c, "rounds": {}, "gates": {}}
    lock = threading.RLock()
    gate, log = J._gate, J._log_round

    def g_locked(*a, **k):
        with lock:
            return gate(*a, **k)

    def l_locked(*a, **k):
        with lock:
            return log(*a, **k)
    J._gate, J._log_round = g_locked, l_locked
    out, fut = [], None
    ex = ThreadPoolExecutor(1)
    try:
        for stage in d56.STAGES:
            if stage == "machine_test" and fut is not None:
                rec = fut.result()
            else:
                rec = getattr(J, stage)(ctx)
            out.append(rec)
            if rec.status == "failed" and stage in ("upload", "parse"):
                break
            if stage == "screening":
                fut = ex.submit(J.machine_test, ctx)
            if stage == "machine_test":                 # rounds back in the original order
                order = [s for s in ("ats", "screening", "hr", "technical", "machine_test")]
                ctx["rounds"] = {k: ctx["rounds"][k] for k in order if k in ctx["rounds"]} | \
                                {k: v for k, v in ctx["rounds"].items() if k not in order}
    finally:
        ex.shutdown(wait=True)
        del J._gate, J._log_round
    j = {"id": c["id"], "records": out, "ctx": ctx}
    recs = {r.stage: r for r in out}                    # the same post-processing as StableJourney.run (RM-11)
    parse = recs.get("parse")
    dq = [k["id"] for k in (parse.checks if parse else []) if not k["ok"]]
    for s in ("ats", "screening"):
        r = recs.get(s)
        own = [k["id"] for k in (r.checks if r else []) if not k["ok"]]
        if r and r.label == "reject" and (dq or own):
            r.out["label_policy"] = f"reject -> review: data-quality checks failed ({', '.join(dq + own)})"
            r.label = "review"
    J.ctxs[c.get("id")] = ctx
    return j


# -- differential tests of the exact rewrites ----------------------------------------------------------
def kernel_equivalence(k=6000, seed=SEED):
    r = random.Random(seed)
    bad = 0
    for i in range(k):
        n = r.randint(1, 40)
        kind = i % 4
        if kind == 0:
            xs = [r.gauss(0, 10) for _ in range(n)]
        elif kind == 1:
            xs = [round(r.uniform(-50, 50), r.randint(0, 3)) for _ in range(n)]
        elif kind == 2:
            xs = [r.choice([0.1, 0.2, 0.3, 1e-9, 1e9, 74.35]) for _ in range(n)]
        else:
            xs = [r.randint(-5, 5) + 0.5 * r.random() for _ in range(n)] + [3]
        bad += exact_mean(xs) != statistics.mean(xs) or exact_pstdev(xs) != statistics.pstdev(xs)
    return {"cases": k, "mismatches": bad}


def cluster_equivalence(d49, k=300, seed=SEED):
    r = random.Random(seed)
    orig, fast = d49._cluster, make_fast_cluster(d49, d49._cluster)
    bad = 0
    for _ in range(k):
        n = r.randint(20, 160)
        cx, cy = r.uniform(-20, 20), r.uniform(-15, 15)
        looks = [{"where": [round(cx + r.gauss(0, r.choice([1, 3, 8])), 1), round(cy + r.gauss(0, 4), 1)]}
                 for _ in range(n)]
        bad += orig(looks) != fast(looks)
    return {"cases": k, "mismatches": bad}


# ---------------------------------------------------------------------------
# 3) Caching and memory
# ---------------------------------------------------------------------------
class TieredCache:
    """L1: in-process LRU with a byte budget and TTL (values stored pickled, so callers get private copies).
    L2 (optional): a sqlite file shared by every replica on the host (Redis in production)."""

    def __init__(self, name, max_bytes=8 << 20, ttl_s=300.0, l2_path=None, clock=time.monotonic):
        self.name, self.max_bytes, self.ttl, self.clock = name, max_bytes, ttl_s, clock
        self.l1, self.bytes = collections.OrderedDict(), 0
        self.st = collections.Counter()
        self.l2 = None
        if l2_path:
            self.l2 = sqlite3.connect(l2_path, check_same_thread=False, timeout=5)
            self.l2.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, exp REAL, v BLOB)")
            self.l2.commit()
        self.lock = threading.Lock()

    @staticmethod
    def _k(key):
        return hashlib.sha256(repr(key).encode()).hexdigest()

    def get(self, key):
        k, now = self._k(key), self.clock()
        with self.lock:
            hit = self.l1.get(k)
            if hit and hit[0] > now:
                self.l1.move_to_end(k)
                self.st["l1_hit"] += 1
                return pickle.loads(hit[2])
            if hit:
                self._drop(k)
            if self.l2 is not None:
                row = self.l2.execute("SELECT exp, v FROM kv WHERE k=?", (k,)).fetchone()
                if row and row[0] > time.time():
                    self.st["l2_hit"] += 1
                    self._put_l1(k, bytes(row[1]), now)
                    return pickle.loads(row[1])
            self.st["miss"] += 1
            return None

    def put(self, key, value):
        k, b = self._k(key), pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        with self.lock:
            self._put_l1(k, b, self.clock())
            if self.l2 is not None:
                self.l2.execute("INSERT OR REPLACE INTO kv VALUES (?,?,?)", (k, time.time() + self.ttl, b))
                self.l2.commit()

    def _put_l1(self, k, b, now):
        if k in self.l1:
            self._drop(k)
        if len(b) > self.max_bytes:
            return
        self.l1[k] = (now + self.ttl, len(b), b)
        self.bytes += len(b)
        while self.bytes > self.max_bytes:
            old = next(iter(self.l1))
            self._drop(old)
            self.st["evicted"] += 1

    def _drop(self, k):
        _, n, _ = self.l1.pop(k)
        self.bytes -= n

    def stats(self):
        h = self.st["l1_hit"] + self.st["l2_hit"]
        tot = h + self.st["miss"]
        return {"cache": self.name, "entries": len(self.l1), "bytes": self.bytes, "max_bytes": self.max_bytes,
                "l1_hits": self.st["l1_hit"], "l2_hits": self.st["l2_hit"], "misses": self.st["miss"],
                "evicted": self.st["evicted"], "hit_rate": round(h / tot, 3) if tot else None}


class ContextStore(dict):
    """Day 59 AIServices.ctx with a lifecycle: contexts are retired once the human decision is final."""

    def __init__(self):
        super().__init__()
        self.peak, self.retired = 0, 0

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        self.peak = max(self.peak, len(self))

    def retire(self, k):
        if self.pop(k, None) is not None:
            self.retired += 1


# ---------------------------------------------------------------------------
# 4) Optimized API layer (Day 59 Gateway subclass)
# ---------------------------------------------------------------------------
_DBBase = d59.Database if d59 else object
_TokBase = d59.TokenService if d59 else object
_AIBase = d59.AIServices if d59 else object
_GWBase = d59.Gateway if d59 else object

INDEXES = ["CREATE INDEX ix_jobs_due ON jobs(status, run_at)",
           "CREATE INDEX ix_outbox_pub ON outbox_events(published, created_at)",
           "CREATE INDEX ix_dlv_pending ON webhook_deliveries(status, next_at)",
           "CREATE INDEX ix_sessions_app ON interview_sessions(application_id)",
           "CREATE INDEX ix_audit_app ON api_audit(application_id)",
           "CREATE INDEX ix_reviews_app ON decision_reviews(application_id)"]


class FastDatabase(_DBBase):
    def __init__(self):
        super().__init__()
        for s in INDEXES:
            self.cx.execute(s)
        self.ver = collections.Counter()                # application / job id -> write version (read-cache key)

    def _bump(self, *dicts):
        for d in dicts:
            for k in ("application_id", "job_id"):
                if d.get(k):
                    self.ver[d[k]] += 1

    def insert(self, table, row):
        super().insert(table, row)
        self._bump(row)

    def update(self, table, where, fields):
        n = super().update(table, where, fields)
        self._bump(where, fields)
        return n

    def due_job(self, now):
        with self.lock:
            rows = self.cx.execute(
                "SELECT * FROM (SELECT rowid AS r_, * FROM jobs WHERE status IN ('queued','retry_scheduled') AND run_at <= ? "
                "UNION ALL SELECT rowid AS r_, * FROM jobs WHERE status = 'running' AND lease_until IS NOT NULL "
                "AND lease_until <= ?) ORDER BY run_at, r_ LIMIT 1", (now, now)).fetchall()
            self._log("jobs", "R")
            if not rows:
                return None
            d = self._dec(rows[0])
            d.pop("r_", None)
            return d


class CachedTokenService(_TokBase):
    def __init__(self, clock, db):
        super().__init__(clock, db)
        self.cache = LRUDict(20000)
        self.hits = 0

    def verify(self, token):
        hit = self.cache.get(token) if token in self.cache else None
        if hit is not None and hit[1] in self.keys:
            claims, now = hit[0], self.clock.now()
            if now > claims.get("exp", 0) + d59.TOKEN_LEEWAY_S:
                raise d57.ZError("ZE-402", "token expired", "auth", "Authorization")
            if now + d59.TOKEN_LEEWAY_S < claims.get("nbf", 0):
                raise d57.ZError("ZE-401", "token not valid yet", "auth", "Authorization")
            if claims.get("jti") in self.revoked:
                raise d57.ZError("ZE-401", "token revoked", "auth", "Authorization")
            self.hits += 1
            return claims
        claims = super().verify(token)
        kid = json.loads(d59.b64u_dec(token.split(".")[0])).get("kid")
        self.cache[token] = (claims, kid)
        return claims


class OptimizedAIServices(_AIBase):
    def __init__(self, gw, overlap=True):
        super().__init__(gw)
        self.ctx = ContextStore()
        self.overlap = overlap

    def interview_rounds(self, a, rounds, recording_ref):
        """OPT-05: the machine test runs beside the HR and technical rounds (same records, same order)."""
        rec_c = d56.COHORT_BY_ID.get(recording_ref)
        if not self.overlap or "machine_test" not in rounds or rec_c is None:
            return super().interview_rounds(a, rounds, recording_ref)
        for k in ("hr", "truth", "design"):
            a.ctx["c"][k] = copy.deepcopy(rec_c[k])
        J, lock = a.J, threading.RLock()
        gate, log, mt = J._gate, J._log_round, J.machine_test

        def locked(f):
            def w(*x, **k):
                with lock:
                    return f(*x, **k)
            return w
        J._gate, J._log_round = locked(gate), locked(log)
        ex = ThreadPoolExecutor(1)
        fut = ex.submit(mt, a.ctx)
        J.machine_test = lambda ctx: fut.result()
        try:
            out = super().interview_rounds(a, rounds, recording_ref)
        finally:
            ex.shutdown(wait=True)
            del J._gate, J._log_round, J.machine_test
        order = ("ats", "screening", "hr", "technical", "machine_test")
        a.ctx["rounds"] = {k: a.ctx["rounds"][k] for k in order if k in a.ctx["rounds"]} | \
                          {k: v for k, v in a.ctx["rounds"].items() if k not in order}
        return out


class OptimizedGateway(_GWBase):
    """Day 59 gateway + API-01..07. Same endpoints and envelopes; adds POST /v1/resumes/batch (RP-3)."""

    def __init__(self, system=None, clock=None, seed=None, overlap=True, read_cache=True, retire=True):
        super().__init__(system, clock, seed if seed is not None else d59.SEED)
        self.retire = retire
        self.db = FastDatabase()
        self.tokens = CachedTokenService(self.clock, self.db)
        self.tokens.register_clients()
        self.ai = OptimizedAIServices(self, overlap)
        self.rcache = TieredCache("read", 16 << 20, 60.0) if read_cache else None

    # API-03 route index
    @staticmethod
    def _route(method, path):
        parts = path.split("/")
        allowed = []
        for ep in ROUTES.get((len(parts), parts[2] if len(parts) > 2 else ""), ()):
            m = ep["_rx"].fullmatch(path)
            if m:
                if ep["method"] == method:
                    return ep, m.groupdict()
                allowed.append(ep["method"])
        if allowed:
            raise d57.ZError("ZE-110", f"{method} not allowed on {path} (allowed: {', '.join(allowed)})", "api")
        raise d57.ZError("ZE-109", f"no route {path}", "api")

    # API-02 indexed claim
    def claim(self):
        now = self.clock.now()
        with self.db.actor("worker"), self.db.lock:
            job = self.db.due_job(now)
            if job is None:
                return None
            spec = d59.JOB_KINDS[job["kind"]]
            self.db.update("jobs", {"job_id": job["job_id"]},
                           {"status": "running", "attempts": job["attempts"] + 1,
                            "lease_until": now + d59.LEASE_FACTOR * spec["timeout_s"], "updated_at": self.now_iso()})
            job.update(status="running", attempts=job["attempts"] + 1)
            return job

    # API-05 versioned read cache
    def _cached(self, name, req, fn):
        if self.rcache is None:
            return fn(req, None)
        app = req.params.get("application_id") or req.params.get("job_id")
        key = (name, req.tenant, app, self.db.ver[app])
        hit = self.rcache.get(key)
        if hit is not None:
            return hit
        out = fn(req, None)
        self.rcache.put(key, out)
        return out

    def h_get_profile(self, req, body):
        return self._cached("profile", req, super().h_get_profile)

    def h_get_ats(self, req, body):
        return self._cached("ats", req, super().h_get_ats)

    def h_get_rounds(self, req, body):
        return self._cached("rounds", req, super().h_get_rounds)

    def h_get_decision(self, req, body):
        return self._cached("decision", req, super().h_get_decision)

    # API-07 retire the AI context once the decision of record exists
    def h_review_decision(self, req, body):
        out = super().h_review_decision(req, body)
        app = req.params["application_id"]
        if not self.retire:
            return out
        a = self.ai.ctx.get(app)
        if a is not None:
            trim_candidate(self.S.P, a.ctx["c"]["id"])
        self.ai.ctx.retire(app)
        return out

    # API-06 batch ingestion
    def h_submit_batch(self, req, body):
        items, chunk = body["items"], int(body.get("chunk_size", 25))
        accepted, dups, rejected, seen = [], [], [], set()
        for i, it in enumerate(items):
            try:
                if ("resume_text" in it) == ("resume_b64" in it):
                    raise d57.ZError("ZE-107", "send exactly one of resume_text / resume_b64", "api", "resume_text")
                if it["requisition_id"] not in d56.REQUISITIONS:
                    raise d57.ZError("ZE-106", f"requisition {it['requisition_id']} is not open", "api", "requisition_id")
                if not it["consent"].get("P1", True):
                    raise d57.ZError("ZE-113", "P1 is required", "api", "consent.P1")
                raw = (it["resume_text"].encode("utf-8") if "resume_text" in it
                       else d59.base64.b64decode(it["resume_b64"], validate=True))
                app_id = d59._id("APP", req.tenant, it["candidate_ref"], it["requisition_id"])
                if app_id in seen or self.db.get("applications", application_id=app_id):
                    dups.append({"index": i, "application_id": app_id})
                    continue
                seen.add(app_id)
                cand = {"id": it["candidate_ref"], "requisition": it["requisition_id"], "file": it["file_name"],
                        "consent": dict(it["consent"])}
                a = self.ai.open(app_id, cand)
                a.ctx["psn"] = a.J.gov.ids.psn(cand["id"])
                oid = a.J.gov.vault.put(a.ctx["psn"], "D01", raw, d56.ts(0, 9), requisition=it["requisition_id"],
                                        stage="upload", actor="svc-api")
                a.vault_oid = oid
                accepted.append((app_id, oid, it, raw))
            except d57.ZError as e:
                rejected.append({"index": i, "code": e.code, "message": e.message[:200]})
            except (ValueError, TypeError):
                rejected.append({"index": i, "code": "ZE-107", "message": "resume_b64 is not valid base64"})
        jobs = []
        with self.db.tx():
            for app_id, oid, it, raw in accepted:
                self.db.insert("applications", {"application_id": app_id, "tenant": req.tenant,
                                                "candidate_ref": it["candidate_ref"], "requisition": it["requisition_id"],
                                                "status": "received", "client_id": req.client,
                                                "created_at": self.now_iso(), "updated_at": self.now_iso()})
                self.db.insert("resumes", {"application_id": app_id, "object_id": oid, "sha256_16": d59._sha(raw),
                                           "bytes": len(raw), "file_name": it["file_name"], "consent": it["consent"],
                                           "encoding": None, "created_at": self.now_iso()})
            for s in range(0, len(accepted), chunk):
                part = accepted[s:s + chunk]
                jobs.append(self.enqueue("resume.batch", part[0][0], req.client,
                                         {"applications": [p[0] for p in part]}))
        bid = d59._id("BAT", req.client, self.seq)
        return 202, {"batch_id": bid, "received": len(items), "accepted": len(accepted), "duplicates": dups,
                     "rejected": rejected, "applications": [p[0] for p in accepted], "jobs": jobs}, []

    def j_resume_batch(self, job):
        """One job parses a chunk; a failing resume fails alone (its own resume.failed event)."""
        done, failed = 0, []
        for app_id in job["payload"]["applications"]:
            try:
                self.j_resume_process({"application_id": app_id, "job_id": job["job_id"]})
                done += 1
            except Exception as e:
                err = d57.classify_exception(e, "resume.process")
                failed.append({"application_id": app_id, "code": err.code})
                with self.db.tx():
                    self.db.update("applications", {"application_id": app_id},
                                   {"status": "failed", "updated_at": self.now_iso()})
                    self.emit("resume.failed", app_id, {"job_id": job["job_id"], "code": err.code})
        return {"parsed": done, "failed": failed}


ROUTES = {}
if d59:
    d59.SCHEMAS["ResumeBatchRequest"] = d59._o(
        {"items": d59._a(d59._ref("ResumeSubmitRequest"), minItems=1, maxItems=100),
         "chunk_size": d59._n(1, 50, integer=True)}, req=["items"])
    d59.SCHEMAS["BatchAccepted"] = d59._o(
        {"batch_id": d59._s(), "received": d59._n(0, integer=True), "accepted": d59._n(0, integer=True),
         "duplicates": d59._a(d59._o({"index": d59._n(0, integer=True), "application_id": d59._s(pattern=d59.P_APP)})),
         "rejected": d59._a(d59._o({"index": d59._n(0, integer=True), "code": d59._s(pattern=d59.P_CODE),
                                    "message": d59._s()})),
         "applications": d59._a(d59._s(pattern=d59.P_APP)), "jobs": d59._a(d59._ref("JobAccepted"))})
    d59.JOB_KINDS["resume.batch"] = dict(d59.JOB_KINDS["resume.process"], timeout_s=300.0, estimated_s=30)
    RP3 = d59.EP("RP-3", "POST", "/v1/resumes/batch", "resume_parsing", "async", ["resume:write"], "ResumeBatchRequest",
                 "BatchAccepted", 202, "submit_batch", reads=["applications"], writes=["applications", "resumes", "jobs"],
                 idem="required", slo_ms=1000, timeout_ms=5000, errors=["ZE-106", "ZE-112", "ZE-113", "ZE-305"],
                 summary="up to 100 resumes in one call: de-duplicated, one transaction, chunked resume.batch jobs")
    import re as _re
    for _ep in d59.ENDPOINTS[:2] + [RP3] + d59.ENDPOINTS[2:]:     # RP-3 before RP-2 is harmless: methods differ
        _ep = dict(_ep, _rx=_re.compile(_ep["regex"]))
        _p = _ep["path"].split("/")
        ROUTES.setdefault((len(_p), _p[2]), []).append(_ep)


# ---------------------------------------------------------------------------
# 5) Benchmarks
# ---------------------------------------------------------------------------
# 5.1 pipeline: whole journeys in worker processes (baseline vs optimised, 1 vs N workers)
_W = {}


def _pool_init(cfg):
    t0 = time.perf_counter()
    S = d57.StableSystem()
    patches = None
    if cfg["optimized"]:
        patches = PerfPatches(S.P).install()
    harness = [0.0]
    sim = S.P.d48.simulate_session

    def timed_sim(*a, **k):                             # the simulated device feed, measured separately
        t = time.perf_counter()
        try:
            return sim(*a, **k)
        finally:
            harness[0] += time.perf_counter() - t
    S.P.d48.simulate_session = timed_sim
    warm = warm_up(S) if cfg["optimized"] else None
    _W.update(S=S, cfg=cfg, harness=harness, startup_s=round(time.perf_counter() - t0, 2), warm=warm,
              mem0=process_memory(), patches=patches)


def _pool_run(cid):
    S, cfg = _W["S"], _W["cfg"]
    c = copy.deepcopy(d56.COHORT_BY_ID[cid])
    _W["harness"][0] = 0.0
    t0 = time.perf_counter()
    J = S.journey()
    j = overlapped_run(J, c) if cfg["optimized"] else J.run(c)
    stab, _ = d57.stability_probe(J, j["ctx"])
    r = d57.result_of(j, stab)
    t1 = time.perf_counter()
    if cfg["optimized"]:
        trim_candidate(S.P, cid)
    dd = r["decision"] or {}
    mt = next((x for x in j["records"] if x.stage == "machine_test"), None)
    return {"candidate": cid, "pid": os.getpid(), "t0": t0, "t1": t1, "ms": round((t1 - t0) * 1000, 1),
            "stages": {x.stage: round(x.ms, 1) for x in j["records"] if getattr(x, "ms", None) is not None},
            "harness_ms": round(_W["harness"][0] * 1000, 1),
            "decision": {k: dd.get(k) for k in ("category", "rule", "fit", "decision_score")},
            "machine_test": {"score": mt.native, "band": (mt.out or {}).get("band")} if mt and mt.out else None,
            "startup_s": _W["startup_s"], "warm": _W["warm"], "mem0": _W["mem0"], "mem": process_memory()}


EXPECTED_COST = {"E01": 9, "E02": 9, "E05": 8, "E08": 8, "E04": 6, "E07": 6, "E03": 5, "E06": 5, "E11": 5,
                 "E09": 1, "E10": 1}                      # longest first (from the Day 56/57 stage timings)


def run_pool(optimized, workers, ids=None):
    ids = sorted(ids or [c["id"] for c in d56.COHORT], key=lambda k: -EXPECTED_COST.get(k, 5))
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(workers, initializer=_pool_init, initargs=({"optimized": optimized},)) as pool:
        t_ready = time.perf_counter()
        rows = list(pool.imap_unordered(_pool_run, ids, chunksize=1))
    t1 = time.perf_counter()
    first = min(r["t0"] for r in rows)
    makespan = max(r["t1"] for r in rows) - first
    busy = sum(r["t1"] - r["t0"] for r in rows)
    return {"optimized": optimized, "workers": workers, "applications": len(rows),
            "wall_s": round(t1 - t0, 1), "makespan_s": round(makespan, 1),
            "throughput_per_min": round(60 * len(rows) / makespan, 2),
            "worker_utilisation": round(busy / (makespan * workers), 3),
            "startup_s": summ([r["startup_s"] for r in rows]), "warm": rows[0]["warm"],
            "memory_after_start_mb": max(r["mem0"].get("working_set_mb", 0) for r in rows),
            "memory_peak_mb": max(r["mem"].get("peak_working_set_mb", 0) for r in rows),
            "rows": sorted(rows, key=lambda r: r["candidate"])}


def replay_static(durations, workers):
    """Trace replay: the same jobs dealt round-robin to fixed workers (no work stealing) vs a shared queue."""
    ids = sorted(durations, key=lambda k: -EXPECTED_COST.get(k, 5))
    static = [0.0] * workers
    for i, k in enumerate(sorted(durations)):
        static[i % workers] += durations[k]
    dyn = [0.0] * workers
    for k in ids:
        j = dyn.index(min(dyn))
        dyn[j] += durations[k]
    return {"static_round_robin_s": round(max(static), 1), "shared_queue_longest_first_s": round(max(dyn), 1)}


def pipeline_benchmark(verbose=True):
    runs = []
    for opt, w in ((False, 1), (True, 1), (True, 4)):
        t = time.perf_counter()
        r = run_pool(opt, w)
        runs.append(r)
        if verbose:
            print(f"  pipeline optimized={opt} workers={w}: makespan {r['makespan_s']} s "
                  f"({time.perf_counter() - t:.0f} s with start-up)")
    base, opt1 = runs[0], runs[1]
    stages = {}
    for s in d56.STAGES + ["harness"]:
        b = [r["harness_ms"] if s == "harness" else r["stages"].get(s, 0) for r in base["rows"]]
        o = [r["harness_ms"] if s == "harness" else r["stages"].get(s, 0) for r in opt1["rows"]]
        stages[s] = {"baseline_s": round(sum(b) / 1000, 2), "optimized_s": round(sum(o) / 1000, 2),
                     "speedup": round(sum(b) / sum(o), 2) if sum(o) else None}
    parity = []
    bmap = {r["candidate"]: r for r in base["rows"]}
    for run in runs[1:]:
        for r in run["rows"]:
            b = bmap[r["candidate"]]
            parity.append({"run": f"opt x{run['workers']}", "candidate": r["candidate"],
                           "category_rule_same": (b["decision"]["category"], b["decision"]["rule"])
                           == (r["decision"]["category"], r["decision"]["rule"]),
                           "fit_delta": round(abs((r["decision"]["fit"] or 0) - (b["decision"]["fit"] or 0)), 2),
                           "mt_band_same": (b["machine_test"] or {}).get("band") == (r["machine_test"] or {}).get("band"),
                           "mt_score_delta": round(abs(((r["machine_test"] or {}).get("score") or 0)
                                                       - ((b["machine_test"] or {}).get("score") or 0)), 2)})
    per_app = {r["candidate"]: {"baseline_s": round(bmap[r["candidate"]]["ms"] / 1000, 2), "optimized_s": round(r["ms"] / 1000, 2)}
               for r in opt1["rows"]}
    durations = {r["candidate"]: r["ms"] / 1000 for r in opt1["rows"]}
    return {"runs": [{k: v for k, v in r.items() if k != "rows"} for r in runs],
            "rows": {f"{'opt' if r['optimized'] else 'base'}x{r['workers']}": r["rows"] for r in runs},
            "stages": stages, "per_application": per_app, "parity": parity,
            "replay_4_workers": replay_static(durations, 4), "replay_2_workers": replay_static(durations, 2),
            "speedup_serial": round(base["makespan_s"] / opt1["makespan_s"], 2),
            "speedup_4_workers_vs_baseline": round(base["makespan_s"] / runs[2]["makespan_s"], 2)}


# 5.2 API latency as data grows, and the cohort through both gateways
def _seed_rows(gw, k):
    if k <= 0:
        return
    now = gw.clock.now()
    res = d59.canon({"application_id": "APP-0000000000", "profile_sha": "0" * 16, "skills": 9, "note": "x" * 160})
    with gw.db.lock, gw.db.cx:
        gw.db.cx.executemany(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(f"JOB-S{i:09d}", "resume.process", f"APP-S{i:09d}", "candidate-portal", "succeeded", 1, 4, now - 1e5 + i,
              None, None, d59.canon({"object_id": f"OBJ-{i}"}), res, "2026-10-01T00:00:00Z", "2026-10-01T00:00:00Z")
             for i in range(k)])
        gw.db.cx.executemany("INSERT INTO outbox_events VALUES (?,?,?,?,?,?)",
                             [(f"EVT-S{i:09d}", "resume.parsed", f"APP-S{i:09d}", res, "2026-10-01T00:00:00Z", 1)
                              for i in range(k)])
        gw.db.cx.executemany("INSERT INTO webhook_deliveries VALUES (?,?,?,?,?,?,?,?)",
                             [(f"DLV-S{i:09d}", "SUB-X", f"EVT-S{i:09d}", 1, "delivered", 200, None, "2026-10-01T00:00:00Z")
                              for i in range(k)])


def growth_test(S, sizes=(0, 20000, 100000), reps=15):
    """Same calls on Day 59 and on the optimised gateway with k historical jobs / events / deliveries."""
    out = []
    for k in sizes:
        row = {"historical_rows_per_table": k}
        for name, cls in (("day59", d59.Gateway), ("day60", OptimizedGateway)):
            gw = cls(S)
            _seed_rows(gw, k)
            portal = d59.Client(gw, "candidate-portal").login()
            c = d56.COHORT_BY_ID["E09"]
            sub, claim, poll, dlv = [], [], [], []
            for i in range(reps):
                gw.clock.advance(0.5)
                body = {"candidate_ref": f"G{k}x{i}", "requisition_id": c["requisition"], "file_name": "g.txt",
                        "resume_text": c["resume"], "consent": {"P1": True, "P2": True, "P3": True, "P4": True}}
                t = time.perf_counter()
                st, _, env = portal.call("POST", "/v1/resumes", body, key=f"growth-{k}-{i}-{name}")
                sub.append((time.perf_counter() - t) * 1000)
                jid = env["data"]["job_id"]
                t = time.perf_counter()
                job = gw.claim()
                claim.append((time.perf_counter() - t) * 1000)
                assert job and job["job_id"] == jid, (name, k, job and job["job_id"], jid)
                gw.db.update("jobs", {"job_id": jid}, {"status": "succeeded"})
                t = time.perf_counter()
                portal.call("GET", f"/v1/jobs/{jid}")
                poll.append((time.perf_counter() - t) * 1000)
                t = time.perf_counter()
                gw.deliver(max_rounds=1)
                dlv.append((time.perf_counter() - t) * 1000)
            row[name] = {"submit_ms": round(pct(sub, 50), 2), "claim_ms": round(pct(claim, 50), 2),
                         "job_poll_ms": round(pct(poll, 50), 2), "deliver_ms": round(pct(dlv, 50), 2)}
        out.append(row)
    return out


API_COHORT = ("E01", "E03", "E06", "E09", "E10", "E11")


def api_benchmark(S, verbose=True):
    """The cohort subset through Day 59 and through the optimised gateway (same system, warm engine caches)."""
    cohort = [d56.COHORT_BY_ID[k] for k in API_COHORT]
    warm = OptimizedGateway(S)
    t = time.perf_counter()
    d59.run_cohort(warm, cohort, faults=False)
    cold_s = time.perf_counter() - t
    res = {}
    for name, cls in (("day59", d59.Gateway), ("day60", OptimizedGateway)):
        gw = cls(S)
        t = time.perf_counter()
        run = d59.run_cohort(gw, cohort, faults=False)
        wall = time.perf_counter() - t
        rgw = gw
        if name == "day60":                             # E01's context was retired after review: a live one is needed
            rgw = OptimizedGateway(S, retire=False)
            d59.run_cohort(rgw, [d56.COHORT_BY_ID["E01"]], faults=False)
        rt = d59.realtime_benchmark(rgw, reps=3)
        lat = {k: summ(v, 3) for k, v in sorted(gw.latency.items()) if k != "none"}
        res[name] = {"wall_s": round(wall, 2), "latency_ms": lat, "realtime": {k: v for k, v in rt.items() if k != "samples_ms"},
                     "decisions": {cid: (r.get("decision") or {}).get("category") for cid, r in run["rows"].items()},
                     "rules": {cid: (r.get("decision") or {}).get("rule") for cid, r in run["rows"].items()},
                     "gw": gw}
        if verbose:
            print(f"  API cohort via {name}: {wall:.1f} s")
    g60 = res["day60"].pop("gw")
    g59 = res["day59"].pop("gw")
    sync = [e["id"] for e in d59.ENDPOINTS if e["mode"].startswith("sync")]
    table = []
    for eid in sync:
        a, b = res["day59"]["latency_ms"].get(eid), res["day60"]["latency_ms"].get(eid)
        if a and b and a.get("n"):
            table.append({"endpoint": eid, "n": b["n"], "day59_p50": a["p50"], "day60_p50": b["p50"],
                          "day59_p95": a["p95"], "day60_p95": b["p95"]})
    rows_per_app = {t: n / len(cohort) for t, n in g60.db.counts().items()}
    with g60.db.lock:
        bytes_db = 0
        for t in d59.TABLES:
            names = [r[1] for r in g60.db.cx.execute(f"PRAGMA table_info({t})").fetchall()]
            expr = "+".join(f"IFNULL(LENGTH({n}),0)" for n in names)
            bytes_db += g60.db.cx.execute(f"SELECT SUM({expr}) FROM {t}").fetchone()[0] or 0
    return {"cold_cohort_s": round(cold_s, 1), "endpoints": table,
            "same_decisions": res["day59"]["decisions"] == res["day60"]["decisions"] and res["day59"]["rules"] == res["day60"]["rules"],
            "decisions": res["day60"]["decisions"], "day59": {k: v for k, v in res["day59"].items() if k != "latency_ms"},
            "day60": {k: v for k, v in res["day60"].items() if k != "latency_ms"},
            "token_cache_hits": g60.tokens.hits, "read_cache": g60.rcache.stats(),
            "contexts": {"day59_live": len(g59.ai.ctx), "day60_live": len(g60.ai.ctx), "day60_retired": g60.ai.ctx.retired},
            "db_rows_per_application": {k: round(v, 1) for k, v in rows_per_app.items() if v},
            "db_bytes_per_application": round(bytes_db / len(cohort))}


# 5.3 batching: resume ingestion, single calls vs the batch endpoint
def synthetic_resumes(n, seed=SEED):
    r = random.Random(seed)
    base = [c for c in d56.COHORT]
    first = ["Asha", "Rahul", "Neha", "Vikram", "Fatima", "Joseph", "Meera", "Karthik", "Divya", "Imran", "Sneha", "Arun"]
    last = ["Nair", "Sharma", "Iyer", "Khan", "Das", "Reddy", "Thomas", "Pillai", "Gupta", "Joseph"]
    items = []
    for i in range(n):
        c = base[i % len(base)]
        name = f"{r.choice(first)} {r.choice(last)}"
        text = "\n".join(f"Name: {name}" if ln.startswith("Name:") else
                         (f"Email: {name.lower().replace(' ', '.')}{i}@example.com" if ln.startswith("Email:") else ln)
                         for ln in c["resume"].split("\n"))
        items.append({"candidate_ref": f"S{i:05d}", "requisition_id": c["requisition"], "file_name": f"S{i:05d}.txt",
                      "resume_text": text, "consent": {"P1": True, "P2": True, "P3": True, "P4": True}})
    dups = [dict(items[j]) for j in r.sample(range(n), max(1, n // 10))]   # network retries / double uploads
    return items, dups


def ingestion_benchmark(S, sizes=(100, 300), verbose=True):
    out = []
    for n in sizes:
        items, dups = synthetic_resumes(n)
        row = {"resumes": n, "duplicate_submissions": len(dups)}
        shas = {}
        for mode in ("day59_single", "day60_single", "day60_batch"):
            gw = (d59.Gateway if mode == "day59_single" else OptimizedGateway)(S)
            portal = d59.Client(gw, "candidate-portal").login()
            parse_t = [0.0]
            orig = gw.ai.parse_resume

            def timed(a, raw, _o=orig, _p=parse_t):
                t = time.perf_counter()
                try:
                    return _o(a, raw)
                finally:
                    _p[0] += time.perf_counter() - t
            gw.ai.parse_resume = timed
            t0 = time.perf_counter()
            calls = codes = 0
            if mode.endswith("single"):
                for k, it in enumerate(items + dups):
                    gw.clock.advance(0.06)
                    while True:                     # a real client honours 429 Retry-After
                        st, hd, _ = portal.call("POST", "/v1/resumes", it, key=f"ing-{mode}-{k:06d}")
                        calls += 1
                        if st != 429:
                            break
                        gw.clock.advance(float(hd.get("Retry-After", 1)))
                    codes += st == 202
            else:
                allx = items + dups
                for s in range(0, len(allx), 100):
                    gw.clock.advance(0.5)
                    while True:
                        st, hd, env = portal.call("POST", "/v1/resumes/batch", {"items": allx[s:s + 100], "chunk_size": 25},
                                                  key=f"ing-{mode}-{s:06d}")
                        calls += 1
                        if st != 429:
                            break
                        gw.clock.advance(float(hd.get("Retry-After", 1)))
                    codes += env["data"]["accepted"] if st == 202 else 0
            t1 = time.perf_counter()
            gw.drain(deliver=False)
            t2 = time.perf_counter()
            prof = {r["application_id"]: r["profile_sha"] for r in gw.db.all("parsed_profiles")}
            shas[mode] = prof
            total = t2 - t0
            row[mode] = {"api_calls": calls, "accepted": codes, "parsed": len(prof), "submit_s": round(t1 - t0, 2),
                         "drain_s": round(t2 - t1, 2), "total_s": round(total, 2), "parse_s": round(parse_t[0], 2),
                         "overhead_ms_per_resume": round((total - parse_t[0]) * 1000 / n, 2),
                         "throughput_per_s": round(n / total, 1),
                         "jobs": gw.db.counts()["jobs"]}
            if verbose:
                print(f"  ingestion n={n} {mode}: {total:.1f} s (parse {parse_t[0]:.1f} s)")
        row["profiles_identical"] = shas["day59_single"] == shas["day60_single"] == shas["day60_batch"]
        out.append(row)
    return out


# 5.4 memory growth per application
def memory_benchmark(S, n=12):
    mix = ["E09", "E10", "E09", "E10", "E04", "E09", "E10", "E07", "E09", "E10", "E09", "E10"][:n]
    res = {}
    for mode in ("day59_retained", "day60_retired"):
        patches = PerfPatches(S.P).install(("OPT-07",)) if mode == "day60_retired" else None
        keep = []
        gc.collect()
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
        curve = []
        for i, cid in enumerate(mix):
            c = copy.deepcopy(d56.COHORT_BY_ID[cid])
            J = S.journey()
            j = J.run(c)
            d57.stability_probe(J, j["ctx"])
            if mode == "day59_retained":
                keep.append((J, j))                     # Day 59 AIServices keeps every context for ever
            else:
                trim_candidate(S.P, cid)
            del J, j
            gc.collect()
            curve.append(round((tracemalloc.get_traced_memory()[0] - base) / 1024))
        tracemalloc.stop()
        keep.clear()
        if patches:
            patches.uninstall()
        xs = list(range(1, len(curve) + 1))
        mx, my = sum(xs) / len(xs), sum(curve) / len(curve)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, curve)) / sum((x - mx) ** 2 for x in xs)
        res[mode] = {"kib_after_each_application": curve, "kib_per_application": round(slope, 1),
                     "mb_per_10k_applications": round(slope * 10000 / 1024, 1)}
    return {"applications": mix, **res}


# 5.5 real-time scoring replicas behind a load balancer (separate processes, Poisson arrivals)
def replica_main(idx, inq, outq):
    t0 = time.perf_counter()
    d47 = _load(DAY47, f"zecpath60_rt_d47_{idx}")
    sc = d47.TechnicalScorer()
    items = {}
    outq.put(("ready", idx, round(time.perf_counter() - t0, 2), process_memory()))
    while True:
        msg = inq.get()
        if msg is None:
            break
        rid, qid, stage, skill, text = msg
        key = (qid, stage, skill)
        if key not in items:
            items[key] = sc.item_for(qid, stage=stage, skill=skill)
        s0 = time.perf_counter()
        r = sc.score(text, items[key])
        body = json.dumps({"grade": r.grade, "quality": r.quality, "parameters": {k: v["points"] for k, v in r.parameters.items()},
                           "explanation": list(r.explanation)})
        outq.put(("done", rid, idx, time.perf_counter() - s0, len(body)))


class ConsistentHashRing:
    def __init__(self, nodes, vnodes=100):
        self.vnodes, self.ring, self.keys = vnodes, [], []
        for n in nodes:
            self.add(n)

    @staticmethod
    def _h(s):
        return int(hashlib.sha1(s.encode()).hexdigest()[:15], 16)

    def add(self, node):
        for v in range(self.vnodes):
            h = self._h(f"{node}#{v}")
            i = bisect.bisect(self.keys, h)
            self.keys.insert(i, h)
            self.ring.insert(i, node)

    def remove(self, node):
        keep = [(k, n) for k, n in zip(self.keys, self.ring) if n != node]
        self.keys, self.ring = [k for k, _ in keep], [n for _, n in keep]

    def lookup(self, key, load=None, cap=None):
        """Owner of key; with load/cap: bounded loads (walk clockwise past nodes at capacity)."""
        i = bisect.bisect(self.keys, self._h(key)) % len(self.keys)
        if load is None:
            return self.ring[i]
        for step in range(len(self.keys)):
            n = self.ring[(i + step) % len(self.keys)]
            if load[n] < cap:
                return n
        return self.ring[i]


def ring_study(sessions=20000):
    keys = [f"SES-{i}" for i in range(sessions)]
    out = {"imbalance_max_over_mean": {}, "remapped_on_add_5th_node": {}}
    for vn in (1, 10, 100, 200):
        ring = ConsistentHashRing([f"r{i}" for i in range(4)], vn)
        cnt = collections.Counter(ring.lookup(k) for k in keys)
        out["imbalance_max_over_mean"][str(vn)] = round(max(cnt.values()) / (sessions / 4), 2)
    ring = ConsistentHashRing([f"r{i}" for i in range(4)], 100)
    before = {k: ring.lookup(k) for k in keys}
    ring.add("r4")
    moved = sum(before[k] != ring.lookup(k) for k in keys) / sessions
    mod_moved = sum((ConsistentHashRing._h(k) % 4) != (ConsistentHashRing._h(k) % 5) for k in keys) / sessions
    out["remapped_on_add_5th_node"] = {"consistent_hash": round(moved, 3), "modulo_hash": round(mod_moved, 3),
                                       "ideal": round(1 / 5, 3)}
    return out


def loadtest(replicas=(1, 2, 4), rates=(200, 400, 600, 800), duration=3.0, policies=("rr", "lor", "p2c", "chb"),
             policy_rate=650, verbose=True):
    gold = [tuple(g[1:5]) for g in _gold()]
    ctx = mp.get_context("spawn")
    os.environ["ZECPATH60_ROLE"] = "replica"
    try:
        n = max(replicas)
        inqs = [ctx.Queue() for _ in range(n)]
        outq = ctx.Queue()
        procs = [ctx.Process(target=replica_main, args=(i, inqs[i], outq), daemon=True) for i in range(n)]
        t = time.perf_counter()
        for p in procs:
            p.start()
    finally:
        os.environ["ZECPATH60_ROLE"] = ROLE
    ready = [outq.get(timeout=180) for _ in range(n)]
    start_all = time.perf_counter() - t
    rng = random.Random(SEED)

    def run(R, rate, policy, warm=False):
        outstanding = [0] * R
        lock = threading.Lock()
        sent, lat, svc, per = {}, [], [], collections.Counter()
        total = int(rate * duration)
        done_ev = threading.Event()
        got = [0]
        ring = ConsistentHashRing([str(i) for i in range(R)], 100)
        sessions = [f"SES-{i}" for i in range(max(8, rate // 20))]

        def collector():
            while got[0] < total:
                m = outq.get()
                if m[0] != "done":
                    continue
                _, rid, idx, s, _ = m
                now = time.perf_counter()
                with lock:
                    outstanding[idx] -= 1
                lat.append((now - sent[rid]) * 1000)
                svc.append(s * 1000)
                per[idx] += 1
                got[0] += 1
            done_ev.set()
        th = threading.Thread(target=collector, daemon=True)
        th.start()
        t0 = time.perf_counter()
        arrivals, ta = [], 0.0
        for _ in range(total):
            ta += rng.expovariate(rate)
            arrivals.append(ta)
        i = 0
        while i < total:
            now = time.perf_counter() - t0
            while i < total and arrivals[i] <= now:
                g = gold[i % len(gold)]
                with lock:
                    if policy == "rr":
                        k = i % R
                    elif policy == "lor":
                        k = min(range(R), key=lambda x: (outstanding[x], x))
                    elif policy == "p2c":
                        a, b = rng.sample(range(R), 2) if R > 1 else (0, 0)
                        k = a if outstanding[a] <= outstanding[b] else b
                    else:                                # chb: session affinity, bounded load 1.25 x mean
                        cap = max(2, math.ceil(1.25 * (sum(outstanding) + 1) / R))
                        k = int(ring.lookup(sessions[i % len(sessions)], {str(x): outstanding[x] for x in range(R)}, cap))
                    outstanding[k] += 1
                sent[i] = t0 + arrivals[i]
                inqs[k].put((i, *g))
                i += 1
            time.sleep(0.0005)
        done_ev.wait(timeout=60)
        span = time.perf_counter() - t0
        return {"replicas": R, "rate_per_s": rate, "policy": policy, "requests": total, "completed": got[0],
                "throughput_per_s": round(got[0] / span, 1), "latency_ms": summ(lat), "service_ms": summ(svc, 3),
                "per_replica": [per[x] for x in range(R)]}

    run(n, 300, "lor")                                  # warm every replica (item cache, code paths)
    scaling = []
    for R in replicas:
        for rate in rates:
            r = run(R, rate, "lor")
            scaling.append(r)
            if verbose:
                print(f"  load R={R} rate={rate}/s: p95 {r['latency_ms']['p95']} ms, {r['throughput_per_s']}/s")
    pol = []
    for p in policies:
        r = run(n, policy_rate, p)
        pol.append(r)
        if verbose:
            print(f"  load policy {p} R={n} rate={policy_rate}: p95 {r['latency_ms']['p95']} ms")
    for q in inqs:
        q.put(None)
    for p in procs:
        p.join(timeout=10)
    return {"replica_startup_s": [x[2] for x in ready], "replica_memory_mb": [x[3].get("working_set_mb") for x in ready],
            "all_replicas_ready_s": round(start_all, 1), "duration_s_per_point": duration,
            "scaling": scaling, "policies": pol}


def _gold():
    d47 = sys.modules.get("zecpath60_gold_d47") or _load(DAY47, "zecpath60_gold_d47")
    return d47.GOLD


# ---------------------------------------------------------------------------
# 6) Scalability strategy: service plan, autoscaling cluster simulation, capacity plan
# ---------------------------------------------------------------------------
SERVICE_PLAN = [
    {"service": "api-gateway", "engines": "Day 59 Gateway (auth, limits, schemas, idempotency, envelope)",
     "state": "stateless (tokens are JWT; idempotency + audit in Postgres)", "traffic": "sync",
     "lb": "L7 least-request across replicas", "signal": "CPU 60% / p95 latency", "min": 2, "max": 20,
     "vcpu": 1, "mem_gb": 0.5},
    {"service": "resume-parser", "engines": "Days 8-11 + 46 (parse stage)", "state": "stateless", "traffic": "async",
     "lb": "queue pull (competing consumers), batch jobs of 25", "signal": "queue depth / (25 x replicas)",
     "min": 1, "max": 30, "vcpu": 1, "mem_gb": 1.0},
    {"service": "ats-scorer", "engines": "Day 13", "state": "stateless", "traffic": "sync",
     "lb": "L7 least-request", "signal": "CPU 60%", "min": 2, "max": 10, "vcpu": 1, "mem_gb": 0.5},
    {"service": "screening-rt", "engines": "Days 24-26 (per answer + round)", "state": "session in Redis",
     "traffic": "real-time", "lb": "consistent hash on call id, bounded load 1.25", "signal": "concurrent calls",
     "min": 2, "max": 20, "vcpu": 1, "mem_gb": 0.75},
    {"service": "interview-scorer-rt", "engines": "Day 47 (per answer)", "state": "session in Redis",
     "traffic": "real-time", "lb": "consistent hash on session id, bounded load 1.25", "signal": "CPU 50% / p95",
     "min": 2, "max": 30, "vcpu": 1, "mem_gb": 0.5},
    {"service": "interview-analysis", "engines": "Days 45, 46-49 (HR, technical, integrity rounds)",
     "state": "stateless (inputs from object store)", "traffic": "async", "lb": "queue pull",
     "signal": "queue age (oldest job > 2 min -> scale up)", "min": 1, "max": 40, "vcpu": 1, "mem_gb": 1.5},
    {"service": "sandbox-runner", "engines": "Day 50 machine test (untrusted code)", "state": "stateless, isolated nodes",
     "traffic": "async", "lb": "queue pull, 2 benchmark slots per node", "signal": "queue depth",
     "min": 1, "max": 60, "vcpu": 2, "mem_gb": 2.0},
    {"service": "decision", "engines": "Days 51-54 (+57 stability probe)", "state": "stateless", "traffic": "sync",
     "lb": "L7 least-request", "signal": "CPU 60%", "min": 2, "max": 10, "vcpu": 1, "mem_gb": 0.75},
    {"service": "event-relay", "engines": "Day 59 outbox + webhooks", "state": "outbox in Postgres",
     "traffic": "async", "lb": "partitioned by tenant (one leader per partition)", "signal": "unpublished events",
     "min": 1, "max": 6, "vcpu": 0.5, "mem_gb": 0.25},
]
DATA_TIER = [
    {"store": "Postgres (primary + 2 read replicas)", "holds": "the 18 Day 59 tables",
     "scaling": "indexes API-01; GET reads to replicas; partition jobs / outbox / audit by month; tenant id in every key"},
    {"store": "Redis", "holds": "TieredCache L2 (read cache, token cache), real-time session state, rate-limit buckets",
     "scaling": "cluster mode, 3 shards; caches are versioned so a lost shard only costs misses"},
    {"store": "Object store", "holds": "encrypted resumes, transcripts, recordings (Day 55 vault)",
     "scaling": "unbounded; lifecycle rules from the Day 55 retention schedule"},
    {"store": "Queue (Postgres SKIP LOCKED now, SQS / Kafka later)", "holds": "resume.batch, interview.rounds, sandbox jobs",
     "scaling": "priority lanes: real-time > sync > async; QUEUE_LIMIT backpressure (ZE-305)"},
]
LB_DESIGN = [
    {"layer": "Edge", "what": "DNS + CDN / WAF in front of one regional L7 load balancer",
     "rule": "TLS termination, request size limit 3 MB, per-client rate limits as Day 59"},
    {"layer": "L7 gateway", "what": "api-gateway replicas behind the L7 balancer",
     "rule": "least outstanding requests (Envoy / NGINX 'least_request'): best p95 in the laptop test; the ranking "
             "of the policies moved between runs near the load generator's limit, so it is re-checked in staging"},
    {"layer": "Real-time", "what": "screening-rt / interview-scorer-rt",
     "rule": "consistent hashing on session id with bounded load 1.25 x mean (session state stays warm; "
             "adding a replica moves ~1/N sessions, not all)"},
    {"layer": "Async", "what": "parser, interview-analysis, sandbox-runner",
     "rule": "no balancer: workers pull from the queue (a busy worker never receives work), longest-first"},
    {"layer": "Health", "what": "readiness after warm start (OPT-06), liveness every 10 s",
     "rule": "a replica receives traffic only after its reference benchmarks and first journey are warm"},
]


def _poisson_profile(total, hours, shape):
    """Arrival times (s) for `total` events over `hours` with an hourly weight profile."""
    w = [shape(h) for h in range(hours)]
    s = sum(w)
    return [x / s * total for x in w]


class ClusterSim:
    """Discrete-event simulation of one service (M/G/c with autoscaling). Service times are bootstrap samples of
    measured times; replicas start after the measured start-up time; HPA-like control every 15 s."""

    def __init__(self, samples, workers_per_replica=1, startup_s=10.0, mn=1, mx=50, target=0.6, fixed=None,
                 stabilise_s=300.0, seed=SEED):
        self.samples, self.w, self.startup = samples, workers_per_replica, startup_s
        self.mn, self.mx, self.target, self.fixed, self.stab = mn, mx, target, fixed, stabilise_s
        self.rng = random.Random(seed)

    def run(self, arrivals, horizon):
        rng, ev, q = self.rng, [], collections.deque()
        ready = self.fixed or self.mn
        starting, busy, waits, rep_s, last_t = 0, 0, [], 0.0, 0.0
        low_since, peak = None, ready
        for t in arrivals:
            heapq.heappush(ev, (t, 1, "arr"))
        if not self.fixed:
            t = 0.0
            while t < horizon:
                heapq.heappush(ev, (t, 0, "tick"))
                t += 15.0
        while ev:
            t, _, kind = heapq.heappop(ev)
            rep_s += (ready + starting) * (t - last_t)
            last_t = t
            if kind == "arr":
                q.append(t)
            elif kind == "done":
                busy -= 1
            elif kind == "up":
                starting -= 1
                ready += 1
            elif kind == "tick":
                need = math.ceil((busy + len(q)) / (self.w * self.target)) if busy + len(q) else self.mn
                need = max(self.mn, min(self.mx, need))
                if need > ready + starting:
                    for _ in range(need - ready - starting):
                        starting += 1
                        heapq.heappush(ev, (t + self.startup, 0, "up"))
                    low_since = None
                elif need < ready:
                    low_since = low_since if low_since is not None else t
                    if t - low_since >= self.stab and busy <= (ready - 1) * self.w:
                        ready -= 1
                        low_since = t
                else:
                    low_since = None
                peak = max(peak, ready + starting)
            while q and busy < ready * self.w:
                a = q.popleft()
                waits.append(t - a)
                busy += 1
                heapq.heappush(ev, (t + rng.choice(self.samples), 2, "done"))
        return {"jobs": len(waits), "wait_p50_s": round(pct(waits, 50) or 0, 3), "wait_p95_s": round(pct(waits, 95) or 0, 3),
                "wait_max_s": round(max(waits) if waits else 0, 1), "replica_hours": round(rep_s / 3600, 1),
                "peak_replicas": peak}


def drive_day_arrivals(per_day, rng):
    """A campus hiring drive: applications arrive 08:00-14:00 (peak 10-12), interviews 10:00-18:00."""
    shape = lambda h: [0, 0, 0, 0, 0, 0, 0, 0, 3, 6, 10, 10, 7, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0][h] or 0.05
    counts = _poisson_profile(per_day, 24, shape)
    out = []
    for h, c in enumerate(counts):
        n = int(round(c))
        out += sorted(h * 3600 + rng.random() * 3600 for _ in range(n))
    return sorted(out)


def simulate_cluster(svc_samples, startup, per_day=200000, seed=SEED):
    """Per service: fixed capacity sized for the daily average, fixed for the peak, and autoscaled."""
    rng = random.Random(seed)
    apps = drive_day_arrivals(per_day, rng)
    funnel = {"resume-parser": (1.0, 0), "ats-scorer": (1.0, 0), "screening-rt": (0.6 * 7, 1800),
              "interview-scorer-rt": (0.25 * 12, 7200), "interview-analysis": (0.25, 7200),
              "sandbox-runner": (0.2, 7200), "decision": (0.25, 9000)}
    res = {}
    for svc, (per_app, delay) in funnel.items():
        smp = svc_samples[svc]
        arr = []
        for a in apps:
            k = int(per_app) + (rng.random() < per_app - int(per_app))
            arr += [a + delay + rng.random() * 3600 + j * 20 for j in range(k)]
        arr.sort()
        horizon = 26 * 3600
        mean_s = sum(smp) / len(smp)
        avg_load = len(arr) * mean_s / horizon
        peak_load = max(collections.Counter(int(x // 900) for x in arr).values()) * mean_s / 900
        w = 2 if svc == "sandbox-runner" else 1
        fixed_avg = max(1, math.ceil(avg_load / (w * 0.6)))
        fixed_peak = max(1, math.ceil(peak_load / (w * 0.6)))
        st = startup.get(svc, startup["default"])
        rows = {}
        for name, kw in (("fixed_for_average", {"fixed": fixed_avg}), ("fixed_for_peak", {"fixed": fixed_peak}),
                         ("autoscaled", {"mn": 1, "mx": 200, "startup_s": st})):
            rows[name] = ClusterSim(smp, w, seed=seed, **kw).run(arr, horizon)
            rows[name]["replicas"] = kw.get("fixed", f"1-{rows[name]['peak_replicas']}")
        res[svc] = {"requests": len(arr), "mean_service_s": round(mean_s, 4), "avg_busy_workers": round(avg_load, 2),
                    "peak_busy_workers_15min": round(peak_load, 2), **rows}
    return res


def monolith_vs_micro(svc_samples, mono_startup, micro_startup, mono_mem_gb, per_day=200000, seed=SEED):
    """The same day served by autoscaled monolith replicas (every replica loads every engine) vs per-service pools."""
    rng = random.Random(seed)
    apps = drive_day_arrivals(per_day, rng)
    work = []
    for a in apps:
        work.append(rng.choice(svc_samples["resume-parser"]) + rng.choice(svc_samples["ats-scorer"]))
        if rng.random() < 0.25:
            work.append(rng.choice(svc_samples["interview-analysis"]) + rng.choice(svc_samples["sandbox-runner"]) / 2)
    total_cpu_h = sum(work) / 3600
    mono = ClusterSim(work, 1, startup_s=mono_startup, mn=1, mx=400, seed=seed).run(
        sorted(a + rng.random() * 3600 for a in apps[:len(work)]), 26 * 3600)
    return {"cpu_hours_of_work": round(total_cpu_h, 1), "monolith_startup_s": mono_startup,
            "microservice_startup_s": micro_startup, "monolith_replica_memory_gb": mono_mem_gb,
            "monolith": mono, "monolith_memory_gb_hours": round(mono["replica_hours"] * mono_mem_gb, 1)}


def capacity_plan(svc_samples, months=(10_000, 100_000, 1_000_000), peak_factor=8.0, target=0.6):
    funnel = {"resume-parser": 1.0, "ats-scorer": 1.0, "screening-rt": 0.6 * 7, "interview-scorer-rt": 0.25 * 12,
              "interview-analysis": 0.25, "sandbox-runner": 0.2, "decision": 0.25, "api-gateway": 30}
    plan_by = {s["service"]: s for s in SERVICE_PLAN}
    rows = []
    for m in months:
        per_s = m / (30 * 86400)
        svc = {}
        vcpu = mem = 0.0
        for s, f in funnel.items():
            mean = sum(svc_samples[s]) / len(svc_samples[s])
            avg = per_s * f * mean
            peak = avg * peak_factor
            p = plan_by[s]
            reps = max(p["min"], math.ceil(peak / (p["vcpu"] * target)))
            svc[s] = {"avg_vcpu": round(avg, 3), "peak_replicas": reps}
            vcpu += reps * p["vcpu"]
            mem += reps * p["mem_gb"]
        cpu_hours = sum(per_s * f * (sum(svc_samples[s]) / len(svc_samples[s])) for s, f in funnel.items()) * 30 * 86400 / 3600
        rows.append({"applications_per_month": m, "cpu_hours_per_month": round(cpu_hours, 1),
                     "peak_vcpu": round(vcpu, 1), "peak_memory_gb": round(mem, 1), "services": svc})
    return rows


# ---------------------------------------------------------------------------
# 7) Build, self-test, CLI
# ---------------------------------------------------------------------------
def micro_benchmarks(S):
    """In-process A/B of the exact rewrites (interleaved, best of 5)."""
    P = S.P
    xs = [random.Random(i).gauss(0, 1) for i in range(30)]
    out = {}
    for name, a, b in (("pstdev (30 values)", statistics.pstdev, exact_pstdev), ("mean (30 values)", statistics.mean, exact_mean)):
        ta, tb = [], []
        for _ in range(5):
            for f, acc in ((a, ta), (b, tb)):
                t = time.perf_counter()
                for _ in range(2000):
                    f(xs)
                acc.append((time.perf_counter() - t) / 2000 * 1e6)
        out[name] = {"statistics_us": round(min(ta), 1), "exact_fast_us": round(min(tb), 1), "speedup": round(min(ta) / min(tb), 1)}
    r = random.Random(SEED)
    looks = [{"where": [round(r.gauss(0, 6), 1), round(r.gauss(0, 4), 1)]} for _ in range(150)]
    fast = make_fast_cluster(P.d49, P.d49._cluster)
    ta, tb = [], []
    for _ in range(5):
        for f, acc in ((P.d49._cluster, ta), (fast, tb)):
            t = time.perf_counter()
            for _ in range(20):
                f(looks)
            acc.append((time.perf_counter() - t) / 20 * 1000)
    out["densest box (150 look-aways)"] = {"day49_ms": round(min(ta), 2), "fast_ms": round(min(tb), 3),
                                           "speedup": round(min(ta) / min(tb), 1)}
    return out


def build(path=None, write=True, verbose=True, fast=False):
    t0 = time.perf_counter()
    if verbose:
        print("1/6 pipeline benchmark (worker processes)")
    cache = os.environ.get("ZECPATH60_PARTIAL")       # resume a build: reuse finished stages 1-2
    if cache and os.path.isfile(cache):
        with open(cache, "rb") as f:
            pipe, lt = pickle.load(f)
        if verbose:
            print("  stages 1-2 reused from", cache)
    else:
        pipe = pipeline_benchmark(verbose)
        if verbose:
            print("2/6 load test (real-time scoring replicas)")
        lt = loadtest(verbose=verbose, rates=(200, 400, 600, 800) if not fast else (200, 600))
        if cache:
            with open(cache, "wb") as f:
                pickle.dump((pipe, lt), f)
    S = d57.StableSystem()
    patches = PerfPatches(S.P).install(("OPT-01", "OPT-02", "OPT-03", "OPT-04"))
    warm = warm_up(S)
    if verbose:
        print("3/6 API benchmark")
    api = api_benchmark(S, verbose)
    growth = growth_test(S, sizes=(0, 20000, 100000) if not fast else (0, 20000))
    if verbose:
        print("4/6 ingestion benchmark (batching)")
    ing = ingestion_benchmark(S, sizes=(100, 300) if not fast else (60,), verbose=verbose)
    if verbose:
        print("5/6 memory + micro benchmarks")
    patches.uninstall()
    mem = memory_benchmark(S)
    micro = micro_benchmarks(S)
    eq = {"kernel": kernel_equivalence(), "cluster": cluster_equivalence(S.P.d49)}
    if verbose:
        print("6/6 scalability simulation")
    opt_rows = pipe["rows"]["optx1"]
    sec = lambda key: [max(1e-4, r["stages"].get(key, 0) / 1000) for r in opt_rows if r["stages"].get(key, 0) > 0.5]
    lat = {e["endpoint"]: e for e in api["endpoints"]}
    svc_samples = {
        "resume-parser": sec("parse") or [0.02], "ats-scorer": sec("ats") or [0.002], "decision": sec("decision") or [0.005],
        "screening-rt": [max(1e-4, lat.get("SCR-1", {}).get("day60_p50", 1) / 1000)] * 3 + [max(1e-4, lat.get("SCR-1", {}).get("day60_p95", 3) / 1000)],
        "interview-scorer-rt": [x / 1000 for x in [r["service_ms"]["p50"] for r in lt["scaling"]] + [r["service_ms"]["p95"] for r in lt["scaling"]]],
        "interview-analysis": [max(0.05, (r["stages"].get("hr", 0) + r["stages"].get("technical", 0) - r["harness_ms"]) / 1000)
                               for r in opt_rows if r["stages"].get("technical", 0) > 1],
        "sandbox-runner": [r["stages"]["machine_test"] / 1000 for r in opt_rows if r["stages"].get("machine_test", 0) > 200],
        "api-gateway": [max(1e-4, e["day60_p50"] / 1000) for e in api["endpoints"]],
    }
    mono_start = pipe["runs"][1]["startup_s"]["p50"]
    micro_start = summ(lt["replica_startup_s"])["p50"]
    startup = {"default": micro_start, "interview-analysis": mono_start * 0.6, "sandbox-runner": mono_start * 0.4}
    sim = simulate_cluster(svc_samples, startup)
    mono = monolith_vs_micro(svc_samples, mono_start, micro_start, round(pipe["runs"][1]["memory_peak_mb"] / 1024, 2))
    cap = capacity_plan(svc_samples)
    ring = ring_study()
    auto_rh = sum(v["autoscaled"]["replica_hours"] for v in sim.values())
    peak_rh = sum(v["fixed_for_peak"]["replica_hours"] for v in sim.values())
    best_policy = min(lt["policies"], key=lambda r: r["latency_ms"]["p95"])
    sc = {(r["replicas"], r["rate_per_s"]): r for r in lt["scaling"]}
    g_last = growth[-1]
    summary = {
        "pipeline_serial_speedup": pipe["speedup_serial"],
        "pipeline_4_workers_speedup_vs_baseline": pipe["speedup_4_workers_vs_baseline"],
        "throughput_apps_per_min": {r["optimized"] and f"opt x{r['workers']}" or "baseline x1": r["throughput_per_min"] for r in pipe["runs"]},
        "decisions_identical": all(p["category_rule_same"] for p in pipe["parity"]) and api["same_decisions"],
        "machine_test_bands_identical": all(p["mt_band_same"] for p in pipe["parity"]),
        "max_mt_score_drift": max(p["mt_score_delta"] for p in pipe["parity"]),
        "exact_rewrites": {k: f"{v['cases'] - v['mismatches']}/{v['cases']}" for k, v in eq.items()},
        "claim_ms_at_100k_rows": {"day59": g_last["day59"]["claim_ms"], "day60": g_last["day60"]["claim_ms"]},
        "ingestion_overhead_ms_per_resume": {k: ing[-1][k]["overhead_ms_per_resume"] for k in ("day59_single", "day60_single", "day60_batch")},
        "profiles_identical_batch_vs_single": all(r["profiles_identical"] for r in ing),
        "memory_kib_per_application": {k: mem[k]["kib_per_application"] for k in ("day59_retained", "day60_retired")},
        "realtime_p95_ms_at_600rps": {f"{r}_replicas": sc[(r, 600)]["latency_ms"]["p95"] for r in (1, 2, 4) if (r, 600) in sc},
        "best_lb_policy": best_policy["policy"],
        "autoscaled_vs_peak_replica_hours": f"{round(auto_rh)} vs {round(peak_rh)}",
    }
    doc = {
        "schema": SPEC_ID, "version": VERSION, "as_of": AS_OF, "builds_on": d57.RELEASE,
        "title": "Zecpath AI - Day 60 performance tuning & scalability: optimized services, benchmark report, scaling strategy",
        "machine": {"cpu_count": os.cpu_count(), "python": sys.version.split()[0], "platform": sys.platform,
                    "note": "single laptop (4 cores / 8 threads); wall-clock numbers vary between runs"},
        "summary": summary,
        "optimized_services": {"inference": OPTIMIZATIONS, "api": API_OPTIMIZATIONS, "warm_start": warm,
                               "exact_rewrite_tests": eq, "micro_benchmarks": micro,
                               "batch_endpoint": {k: v for k, v in RP3.items() if k not in ("regex", "handler")}},
        "benchmarks": {"pipeline": {k: v for k, v in pipe.items() if k != "rows"},
                       "pipeline_rows": {k: [{x: r[x] for x in ("candidate", "ms", "stages", "harness_ms", "decision", "machine_test")}
                                             for r in v] for k, v in pipe["rows"].items()},
                       "api": api, "data_growth": growth, "ingestion": ing, "memory": mem, "loadtest": lt},
        "scalability": {"services": SERVICE_PLAN, "data_tier": DATA_TIER, "load_balancing": LB_DESIGN,
                        "consistent_hashing": ring, "service_time_samples_s": {k: [round(x, 4) for x in v] for k, v in svc_samples.items()},
                        "startup_s": {"monolith_worker": mono_start, "realtime_microservice": micro_start},
                        "drive_day_simulation": {"applications": 200000, "services": sim}, "monolith": mono,
                        "capacity_plan": cap},
        "build_seconds": round(time.perf_counter() - t0, 1),
    }
    if write:
        path = path or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai_platform_data", "day_60"), OUT_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False, default=str)
        if verbose:
            print("wrote", path)
    return doc


def selftest(verbose=True):
    checks = []

    def c(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
    k = kernel_equivalence(3000)
    c("exact kernel = statistics (mean, pstdev)", k["mismatches"] == 0, str(k))
    S = d57.StableSystem()
    cl = cluster_equivalence(S.P.d49, 150)
    c("fast densest box = Day 49 _cluster", cl["mismatches"] == 0, str(cl))
    tc = TieredCache("t", max_bytes=600, ttl_s=60, l2_path=os.path.join(tempfile.gettempdir(), f"z60_{os.getpid()}.db"))
    for i in range(10):
        tc.put(("k", i), {"v": "x" * 50, "i": i})
    tc2 = TieredCache("t2", l2_path=tc.l2.execute("PRAGMA database_list").fetchone()[2])
    c("LRU byte budget evicts, L2 shared between replicas", tc.bytes <= 600 and tc.st["evicted"] > 0
      and tc2.get(("k", 0)) == {"v": "x" * 50, "i": 0}, str(tc.stats()))
    ring = ring_study(4000)
    c("consistent hash moves ~1/N sessions", abs(ring["remapped_on_add_5th_node"]["consistent_hash"] - 0.2) < 0.08, str(ring))
    cohort = [d56.COHORT_BY_ID[x] for x in ("E09", "E10", "E03")]
    gw = OptimizedGateway(S)
    run = d59.run_cohort(gw, cohort, faults=True)
    direct = d59.direct_decisions(S, cohort)
    par = d59.parity(run["rows"], direct)
    c("optimised gateway decisions = Day 57 journey", all(p["identical"] for p in par), f"{sum(p['identical'] for p in par)}/{len(par)}")
    c("contexts retired after review", gw.ai.ctx.retired == len(cohort), str(gw.ai.ctx.retired))
    items, dups = synthetic_resumes(30)
    portal = d59.Client(gw, "candidate-portal").login()
    st, _, env = portal.call("POST", "/v1/resumes/batch", {"items": items + dups, "chunk_size": 10}, key="selftest-batch-1")
    gw.drain(deliver=False)
    c("batch endpoint: 30 accepted, duplicates reported, 3 jobs", st == 202 and env["data"]["accepted"] == 30
      and len(env["data"]["duplicates"]) == len(dups) and len(env["data"]["jobs"]) == 3, str(st))
    g59 = d59.Gateway(S)
    p59 = d59.Client(g59, "candidate-portal").login()
    for i, it in enumerate(items[:10]):
        p59.call("POST", "/v1/resumes", it, key=f"selftest-single-{i:03d}")
    g59.drain(deliver=False)
    a = {r["application_id"]: r["profile_sha"] for r in g59.db.all("parsed_profiles")}
    b = {r["application_id"]: r["profile_sha"] for r in gw.db.all("parsed_profiles") if r["application_id"] in a}
    c("batch parse = single parse (profile hashes)", a == b and len(a) == 10, f"{len(a)}")
    st, _, env = portal.call("POST", "/v1/resumes/batch", {"items": []}, key="selftest-batch-2")
    c("empty batch rejected by the schema", st == 422 or st == 400, str(st))
    j = d59.Gateway(S)
    o = OptimizedGateway(S)
    for g in (j, o):
        pc = d59.Client(g, "candidate-portal").login()
        for i, it in enumerate(items[:6]):
            g.clock.advance(0.1)
            pc.call("POST", "/v1/resumes", it, key=f"selftest-order-{i:03d}")
    order = [[(g.claim() or {}).get("application_id") for _ in range(6)] for g in (j, o)]
    c("indexed claim takes jobs in the Day 59 order", order[0] == order[1], str(order[1][:2]))
    passed = sum(ok for _, ok, _ in checks)
    if verbose:
        for name, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail[:160]}")
        print(f"self-test: {passed}/{len(checks)} passed")
    return passed == len(checks)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 60 - performance tuning & scalability (Zecpath AI)")
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--loadtest", action="store_true")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fast", action="store_true", help="fewer load points / sizes")
    ap.add_argument("--out", metavar="FILE")
    a = ap.parse_args(argv)
    if _SETUP_ERROR:
        print("setup error:", _SETUP_ERROR)
        return 2
    try:
        if a.selftest:
            return 0 if selftest() else 1
        if a.pipeline:
            r = pipeline_benchmark()
            print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "parity")}, indent=1, default=str))
            return 0
        if a.loadtest:
            r = loadtest()
            print(json.dumps({"scaling": [(x["replicas"], x["rate_per_s"], x["latency_ms"]["p95"]) for x in r["scaling"]],
                              "policies": [(x["policy"], x["latency_ms"]["p95"]) for x in r["policies"]]}, indent=1))
            return 0
        if a.simulate:
            smp = {s: [0.02] for s in ("resume-parser", "ats-scorer", "decision", "screening-rt", "interview-scorer-rt",
                                       "api-gateway")}
            smp.update({"interview-analysis": [2.0, 4.0], "sandbox-runner": [5.0, 15.0]})
            print(json.dumps(simulate_cluster(smp, {"default": 3.0}), indent=1))
            return 0
        doc = build(a.out, fast=a.fast)
        for k, v in doc["summary"].items():
            print(f"  {k}: {v}")
        return 0 if doc["summary"]["decisions_identical"] else 1
    except SetupError as e:
        print("setup error:", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
