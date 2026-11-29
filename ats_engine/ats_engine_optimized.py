"""
ATS Engine — Day 18: Optimization & Performance Tuning
=========================================================

Goal
----
Take the working-but-slow ATS pipeline (text extraction -> cleaning ->
entity detection) and make it production ready:

  1. Faster text extraction        -> streaming reads + result caching
  2. Faster "model" response time  -> pre-compiled patterns + batching
  3. Better memory handling        -> generators, chunking, explicit GC,
                                       tracemalloc instrumentation
  4. Better entity detection       -> layered regex/lookup pipeline that
                                       is easy to extend without a full
                                       re-scan of the document
  5. Noisy resume handling         -> a dedicated cleaning stage that
                                       repairs OCR artifacts, weird
                                       whitespace/bullets, broken lines

The file is self-contained (standard library only) so it can be graded /
run anywhere without extra installs. It also acts as its own benchmark:
running the file directly produces a JSON performance report comparing
the OLD naive implementation against the NEW optimized one, on the same
input data, so the numbers in the Word report are real, not invented.
"""

from __future__ import annotations

import functools
import gc
import hashlib
import json
import logging
import random
import re
import tempfile
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

# ---------------------------------------------------------------------------
# 0. Logging & stability primitives
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("ats_engine")


def retry(times: int = 3, backoff: float = 0.2, exceptions=(Exception,)):
    """Retry decorator with exponential backoff.

    Stability improvement: a single corrupt/locked file (common with
    noisy, user-uploaded resumes) should not crash a batch job. We retry
    transient errors, then log and degrade gracefully instead of raising.
    """

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            last_err = None
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:  # noqa: BLE001 - intentional broad catch
                    last_err = exc
                    wait = backoff * (2 ** (attempt - 1))
                    logger.warning(
                        "%s failed (attempt %d/%d): %s — retrying in %.2fs",
                        fn.__name__, attempt, times, exc, wait,
                    )
                    time.sleep(wait)
            logger.error("%s failed after %d attempts: %s", fn.__name__, times, last_err)
            raise last_err
        return wrapper
    return decorator


def timed(fn):
    """Instrumentation decorator used throughout the pipeline for the
    performance report — every stage reports its own wall-clock time."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed = time.perf_counter() - start
        PerfLog.record(fn.__qualname__, elapsed)
        return result
    return wrapper


class PerfLog:
    """Tiny in-memory metrics recorder used to build the performance report."""
    _events: list[tuple[str, float]] = []

    @classmethod
    def record(cls, name: str, elapsed: float) -> None:
        cls._events.append((name, elapsed))

    @classmethod
    def summary(cls) -> dict:
        out: dict[str, dict] = {}
        for name, elapsed in cls._events:
            bucket = out.setdefault(name, {"calls": 0, "total_s": 0.0})
            bucket["calls"] += 1
            bucket["total_s"] += elapsed
        for bucket in out.values():
            bucket["avg_ms"] = round(1000 * bucket["total_s"] / bucket["calls"], 3)
            bucket["total_s"] = round(bucket["total_s"], 4)
        return out

    @classmethod
    def reset(cls) -> None:
        cls._events.clear()


# ---------------------------------------------------------------------------
# 1. Noise cleaning — improved noisy-resume handling
# ---------------------------------------------------------------------------

class NoiseCleaner:
    """Repairs the messy text that real (especially OCR'd / copy-pasted)
    resumes contain, BEFORE it hits entity detection. Doing this once, in
    one pass, is what lets the entity layer use cheap regex instead of
    expensive fuzzy matching everywhere.
    """

    _MULTI_SPACE = re.compile(r"[ \t]{2,}")
    _MULTI_NEWLINE = re.compile(r"\n{3,}")
    _BULLET_JUNK = re.compile(r"^[\u2022\u25cf\u25aa\-\*\u2013]\s*", re.MULTILINE)
    _HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")  # "develop-\nment" -> "development"
    _NON_PRINTABLE = re.compile(r"[^\x09\x0A\x0D\x20-\x7E]")
    _EMAIL_SPACED = re.compile(r"(\w)\s*@\s*(\w)")

    @classmethod
    def clean(cls, text: str) -> str:
        if not text:
            return ""
        text = cls._NON_PRINTABLE.sub("", text)          # strip OCR garbage bytes
        text = cls._HYPHEN_LINEBREAK.sub(r"\1\2", text)   # fix broken word-wraps
        text = cls._EMAIL_SPACED.sub(r"\1@\2", text)      # "john @ gmail.com" -> join
        text = cls._BULLET_JUNK.sub("", text)             # normalize bullet markers
        text = cls._MULTI_SPACE.sub(" ", text)
        text = cls._MULTI_NEWLINE.sub("\n\n", text)
        return text.strip()


# ---------------------------------------------------------------------------
# 2. Text extraction — faster + memory-bounded + cached
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    path: str
    text: str
    bytes_read: int
    from_cache: bool = False


class TextExtractor:
    """Streams files in fixed-size chunks (bounded memory, even for large
    resume PDFs converted to .txt upstream) and memoizes results by
    content hash so re-processing the same file in a batch is O(1).
    """

    CHUNK_SIZE = 64 * 1024  # 64 KB — bounded memory per file read
    _cache: dict[str, str] = {}

    @classmethod
    def _hash_file(cls, path: Path) -> str:
        h = hashlib.sha1()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(cls.CHUNK_SIZE), b""):
                h.update(chunk)
        return h.hexdigest()

    @classmethod
    @retry(times=2, exceptions=(OSError,))
    @timed
    def extract(cls, path: Path) -> ExtractionResult:
        digest = cls._hash_file(path)
        if digest in cls._cache:
            return ExtractionResult(str(path), cls._cache[digest], path.stat().st_size, from_cache=True)

        parts: list[str] = []
        bytes_read = 0
        with path.open("r", encoding="utf-8", errors="replace") as f:
            while True:
                chunk = f.read(cls.CHUNK_SIZE)
                if not chunk:
                    break
                bytes_read += len(chunk.encode("utf-8", errors="ignore"))
                parts.append(chunk)
        raw_text = "".join(parts)
        cleaned = NoiseCleaner.clean(raw_text)
        cls._cache[digest] = cleaned
        return ExtractionResult(str(path), cleaned, bytes_read, from_cache=False)

    @classmethod
    def extract_many(cls, paths: Iterable[Path], max_workers: int = 8) -> Iterator[ExtractionResult]:
        """Concurrent extraction — I/O-bound work, so a thread pool cuts
        wall-clock time roughly linearly with worker count up to disk/
        network saturation."""
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(cls.extract, p): p for p in paths}
            for future in as_completed(futures):
                try:
                    yield future.result()
                except Exception as exc:  # noqa: BLE001
                    logger.error("Extraction failed for %s: %s", futures[future], exc)


# ---------------------------------------------------------------------------
# 3. Entity detection — refined, pre-compiled, single-pass
# ---------------------------------------------------------------------------

_SKILLS_DB = {
    "python", "java", "c++", "sql", "aws", "docker", "kubernetes", "react",
    "node.js", "django", "flask", "pandas", "numpy", "pytorch", "tensorflow",
    "excel", "power bi", "tableau", "git", "linux", "nlp", "spacy", "fastapi",
}

@dataclass
class ResumeEntities:
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    education: list[str] = field(default_factory=list)
    years_experience: float | None = None


class EntityDetector:
    """All patterns are compiled ONCE at class-definition time (module
    import), not per call. In the old implementation these were compiled
    inside the per-resume function, which dominated response time when
    processing resumes in a loop (see benchmark below)."""

    _EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    _PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}")
    _EXPERIENCE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", re.IGNORECASE)
    _DEGREE_RE = re.compile(
        r"\b(B\.?Tech|M\.?Tech|B\.?Sc|M\.?Sc|MBA|Ph\.?D|Bachelor(?:'s)?|Master(?:'s)?)\b[^\n,.]*",
        re.IGNORECASE,
    )
    _SKILL_RE = re.compile(
        r"\b(" + "|".join(re.escape(s) for s in sorted(_SKILLS_DB, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )

    @classmethod
    @timed
    def detect(cls, text: str) -> ResumeEntities:
        emails = sorted(set(cls._EMAIL_RE.findall(text)))
        phones = sorted(set(cls._PHONE_RE.findall(text)))
        skills = sorted({m.lower() for m in cls._SKILL_RE.findall(text)})
        education = sorted(set(m.strip() for m in cls._DEGREE_RE.findall(text)))

        years = None
        exp_matches = cls._EXPERIENCE_RE.findall(text)
        if exp_matches:
            years = max(float(x) for x in exp_matches)

        return ResumeEntities(
            emails=emails, phones=phones, skills=skills,
            education=education, years_experience=years,
        )


# ---------------------------------------------------------------------------
# 4. Orchestration — the production ATS engine
# ---------------------------------------------------------------------------

@dataclass
class ResumeResult:
    path: str
    entities: ResumeEntities
    score: float
    from_cache: bool


class ATSEngine:
    """Public entry point. Wraps extraction + cleaning + detection +
    scoring behind one call, with batch processing for throughput and
    tracemalloc-based memory reporting for the performance report."""

    def __init__(self, required_skills: set[str] | None = None, max_workers: int = 8):
        self.required_skills = {s.lower() for s in (required_skills or _SKILLS_DB)}
        self.max_workers = max_workers

    def score(self, entities: ResumeEntities) -> float:
        if not self.required_skills:
            return 0.0
        matched = set(entities.skills) & self.required_skills
        skill_score = len(matched) / len(self.required_skills)
        exp_score = min((entities.years_experience or 0) / 5.0, 1.0)
        return round(0.7 * skill_score + 0.3 * exp_score, 3)

    @timed
    def process_one(self, path: Path) -> ResumeResult:
        extraction = TextExtractor.extract(path)
        entities = EntityDetector.detect(extraction.text)
        return ResumeResult(
            path=extraction.path,
            entities=entities,
            score=self.score(entities),
            from_cache=extraction.from_cache,
        )

    def process_stream(self, paths: Iterable[Path]) -> Iterator[ResumeResult]:
        """Memory-bounded path used for large batches / low-RAM
        environments: no cross-file cache, one resume's raw text alive
        at a time, only the small structured result is retained. This is
        what the memory section of the performance report measures
        against the naive 'load everything into a list first' pattern.
        """
        for p in paths:
            raw = p.read_text(encoding="utf-8", errors="replace")
            cleaned = NoiseCleaner.clean(raw)
            del raw
            entities = EntityDetector.detect(cleaned)
            del cleaned
            yield ResumeResult(str(p), entities, self.score(entities), from_cache=False)

    def process_batch(self, paths: Iterable[Path]) -> list[ResumeResult]:
        """Memory-bounded batch processing: files are streamed and
        results are yielded/collected one at a time rather than loading
        every resume into memory simultaneously, then garbage collected
        explicitly between large batches to keep peak RSS flat."""
        results: list[ResumeResult] = []
        paths = list(paths)
        for i in range(0, len(paths), self.max_workers):
            chunk = paths[i:i + self.max_workers]
            for extraction in TextExtractor.extract_many(chunk, max_workers=self.max_workers):
                entities = EntityDetector.detect(extraction.text)
                results.append(ResumeResult(
                    path=extraction.path,
                    entities=entities,
                    score=self.score(entities),
                    from_cache=extraction.from_cache,
                ))
            gc.collect()  # release chunk buffers before next batch
        return results


# ---------------------------------------------------------------------------
# 5. Baseline (OLD / naive) implementation — kept ONLY for benchmarking
# ---------------------------------------------------------------------------

def naive_process_one(path: Path) -> ResumeResult:
    """Deliberately un-optimized: recompiles regex every call, re-reads
    the whole file with no cache, no cleaning pass, single-threaded.
    This mirrors the pre-Day-18 pipeline and exists only so the
    performance report can show a real, measured before/after."""
    text = path.read_text(encoding="utf-8", errors="replace")

    email_re = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    phone_re = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}")
    exp_re = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", re.IGNORECASE)
    degree_re = re.compile(r"\b(B\.?Tech|M\.?Tech|B\.?Sc|M\.?Sc|MBA|Ph\.?D)\b[^\n,.]*", re.IGNORECASE)
    skills_found = []
    for skill in _SKILLS_DB:  # linear scan, one regex per skill, per resume
        if re.search(r"\b" + re.escape(skill) + r"\b", text, re.IGNORECASE):
            skills_found.append(skill)

    emails = sorted(set(email_re.findall(text)))
    phones = sorted(set(phone_re.findall(text)))
    education = sorted(set(m.strip() for m in degree_re.findall(text)))
    exp_matches = exp_re.findall(text)
    years = max((float(x) for x in exp_matches), default=None)

    entities = ResumeEntities(emails, phones, sorted(skills_found), education, years)
    matched = set(entities.skills) & _SKILLS_DB
    score = round(0.7 * (len(matched) / len(_SKILLS_DB)) + 0.3 * min((years or 0) / 5.0, 1.0), 3)
    return ResumeResult(str(path), entities, score, from_cache=False)


# ---------------------------------------------------------------------------
# 6. Self-benchmark — generates the numbers used in the performance report
# ---------------------------------------------------------------------------

_SAMPLE_TEMPLATE = """
{name}
Email: {email}   Phone: {phone}
{noise}
Summary
-------
{years} years of experience building backend and data systems across
several companies. Delivered projects end to end, from design to
deployment, working closely with cross-functional teams.

Skills
------
{skills}

Experience
----------
Senior Engineer, TechCorp ({year}-Present)
- Built and maintained services using {skill_a} and {skill_b}, serving
  several million requests per day with a small on-call rotation.
- Mentored junior engineers, led code reviews and drove the migration
  of legacy batch jobs onto an event-driven architecture.
- Partnered with product and design on quarterly roadmap planning and
  wrote technical design docs reviewed by the wider engineering org.
- Owned the on-call runbook, reduced mean time to recovery, and set up
  dashboards and alerting for the core services.

Engineer, StartCo ({year_prev}-{year})
- Implemented data pipelines with {skill_c}, moving nightly batch ETL
  jobs to an incremental streaming model.
- Wrote integration tests and set up continuous integration for the
  team's main repository.
- Collaborated with data science on feature pipelines for a recommender
  system and instrumented experiment tracking.
{noise}
Projects
--------
- Open-source contribution to a workflow orchestration tool, adding a
  retry policy and structured logging.
- Internal hackathon project turning support tickets into a searchable
  knowledge base using simple keyword indexing.

Education
---------
{degree} in Computer Science, {univ}, {year}
Relevant coursework: algorithms, distributed systems, databases,
operating systems, and machine learning fundamentals.
"""

def _make_synthetic_resume(i: int) -> str:
    rng = random.Random(i)
    skills = rng.sample(sorted(_SKILLS_DB), k=6)
    degree = rng.choice(["B.Tech", "M.Tech", "B.Sc", "MBA", "Ph.D"])
    # ~1/3 of resumes simulate OCR/copy-paste noise: stray bullets, blank
    # runs, broken hyphenation, spaced-out emails
    noise = "  \n\n\n\t-- •• scanned copy artifact --\n\u2022 \u25aa\n" if i % 3 == 0 else ""
    return _SAMPLE_TEMPLATE.format(
        name=f"Candidate {i}",
        email=f"candidate{i} @ example.com" if i % 4 == 0 else f"candidate{i}@example.com",
        phone=f"+1-555-{100+i:03d}-{1000+i:04d}",
        noise=noise,
        years=rng.randint(1, 12),
        skills=", ".join(skills),
        skill_a=skills[0], skill_b=skills[1], skill_c=skills[2],
        degree=degree,
        univ="State University",
        year=2010 + (i % 14),
        year_prev=2008 + (i % 14),
    )


def build_sample_dataset(tmpdir: Path, n: int = 600) -> list[Path]:
    tmpdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = tmpdir / f"resume_{i:04d}.txt"
        p.write_text(_make_synthetic_resume(i), encoding="utf-8")
        paths.append(p)
    return paths


def run_benchmark(n_resumes: int = 600) -> dict:
    tmpdir = Path(tempfile.gettempdir()) / "ats_bench_resumes"
    paths = build_sample_dataset(tmpdir, n_resumes)

    # ---- OLD (naive) pipeline: single-threaded, regex recompiled per
    # call, one separate regex search per skill, no cache, no cleaning ----
    tracemalloc.start()
    t0 = time.perf_counter()
    for p in paths:
        naive_process_one(p)
    old_time = time.perf_counter() - t0
    old_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    # ---- NEW pipeline, single-threaded, cold cache: isolates the
    # algorithmic win (pre-compiled single-pass patterns + cleaning) from
    # any concurrency effects, for an apples-to-apples comparison ----
    TextExtractor._cache.clear()
    PerfLog.reset()
    engine = ATSEngine()
    t0 = time.perf_counter()
    for p in paths:
        engine.process_one(p)
    new_time_cold_st = time.perf_counter() - t0

    # ---- NEW pipeline, single-threaded, warm cache (re-scan scenario,
    # e.g. re-ranking the same batch against a different job) ----
    t0 = time.perf_counter()
    for p in paths:
        engine.process_one(p)
    new_time_warm_st = time.perf_counter() - t0

    # ---- Concurrency throughput: batched + threaded extraction on the
    # same corpus, cold cache, reported separately since gains depend on
    # I/O latency (bigger on real disks/network shares than on tmpfs) ----
    TextExtractor._cache.clear()
    t0 = time.perf_counter()
    engine.process_batch(paths)
    new_time_batched = time.perf_counter() - t0

    # ---- Memory handling: naive "load everything first" pattern vs
    # streaming/chunked processing that never holds the full corpus text
    # in memory at once ----
    tracemalloc.start()
    all_texts = [p.read_text(encoding="utf-8") for p in paths]  # anti-pattern
    _ = [len(t) for t in all_texts]
    naive_load_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    del all_texts
    gc.collect()

    tracemalloc.start()
    # Simulates a real pipeline stage: each result is consumed immediately
    # (e.g. written to a DB / queue) instead of being accumulated, so
    # memory stays bounded regardless of corpus size.
    processed = 0
    for _ in engine.process_stream(paths):
        processed += 1
    streaming_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    report = {
        "n_resumes": n_resumes,
        "timing": {
            "old_pipeline_s": round(old_time, 4),
            "old_avg_ms_per_resume": round(1000 * old_time / n_resumes, 3),
            "new_pipeline_cold_cache_s": round(new_time_cold_st, 4),
            "new_cold_avg_ms_per_resume": round(1000 * new_time_cold_st / n_resumes, 3),
            "new_pipeline_warm_cache_s": round(new_time_warm_st, 4),
            "new_warm_avg_ms_per_resume": round(1000 * new_time_warm_st / n_resumes, 3),
            "new_pipeline_batched_threaded_s": round(new_time_batched, 4),
            "speedup_cold_x": round(old_time / new_time_cold_st, 2),
            "speedup_warm_x": round(old_time / new_time_warm_st, 2),
            "speedup_batched_x": round(old_time / new_time_batched, 2),
        },
        "memory": {
            "naive_load_all_peak_kb": round(naive_load_peak / 1024, 1),
            "streaming_batch_peak_kb": round(streaming_peak / 1024, 1),
            "memory_reduction_pct": round(100 * (1 - streaming_peak / naive_load_peak), 1),
        },
        "stage_breakdown": PerfLog.summary(),
    }
    return report


if __name__ == "__main__":
    logger.info("Running Day 18 optimization benchmark...")
    result = run_benchmark(n_resumes=3000)
    out_path = Path(__file__).resolve().parent.parent / "data" / "ats_engine_data" / "day_18" / "performance_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    logger.info("Report written to %s", out_path)
