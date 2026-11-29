"""
logger.py

Centralized logging configuration for all AI system activities.
Logs to both console and a rotating file under logs/.

Day 3 set up get_logger(): one logger per module, console + rotating file logs/ai_system.log (1 MB, 3 backups).
On top of it, every AI activity - a pipeline stage, a day module run through main.py, a self-test - is recorded as
one JSON object per line in logs/ai_activity.jsonl (what ran, with which inputs, how long it took, how it ended)
and mirrored into ai_system.log:

    from utils.logger import get_logger, ai_activity, log_ai_event

    logger = get_logger(__name__)
    with ai_activity("ats_engine.matcher", "match", candidate="Jordan Lee") as act:
        report = match_candidate_to_job(candidate, jd)
        act.record(coverage=report["required_coverage"])

The level comes from the LOG_LEVEL environment variable (default INFO). It can also be set in a .env file in the
project folder (copy .env.example to .env); a variable that is already set in the environment wins.
"""

import json
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "ai_system.log"
ACTIVITY_FILE = LOG_DIR / "ai_activity.jsonl"
ACTIVITY_MAX_BYTES = 5_000_000         # ai_activity.jsonl rolls over to ai_activity.jsonl.1 past this size

ENV_FILE = LOG_DIR.parent / ".env"

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def load_env_file(path=ENV_FILE) -> dict:
    """Read the KEY=VALUE lines of a .env file into os.environ and return the variables it added.
    Variables that are already set keep their value; a missing file, blank lines and # comments are skipped."""
    added = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return added
    for line in lines:
        key, sep, value = line.strip().partition("=")
        key = key.strip()
        if sep and key and not key.startswith("#") and key not in os.environ:
            os.environ[key] = added[key] = value.strip().strip("\"'")
    return added


def level_from_env(default: int = logging.INFO) -> int:
    """The logging level LOG_LEVEL names (DEBUG, INFO, WARNING, ERROR, CRITICAL); the default for anything else."""
    name = os.environ.get("LOG_LEVEL", "").strip().upper()
    return logging.getLevelNamesMapping().get(name, default)


load_env_file()
DEFAULT_LEVEL = level_from_env()

_ACTIVITY_LOCK = threading.Lock()


def get_logger(name: str, level: int = DEFAULT_LEVEL) -> logging.Logger:
    """Return a configured logger with console + rotating file handlers."""
    logger = logging.getLogger(name)

    if logger.handlers:
        # Avoid adding duplicate handlers if get_logger is called multiple times
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def _write_activity(record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _ACTIVITY_LOCK:
        try:
            if ACTIVITY_FILE.exists() and ACTIVITY_FILE.stat().st_size > ACTIVITY_MAX_BYTES:
                os.replace(ACTIVITY_FILE, ACTIVITY_FILE.with_name(ACTIVITY_FILE.name + ".1"))
        except OSError:
            pass
        with open(ACTIVITY_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def log_ai_event(component: str, action: str, status: str = "info", **fields) -> dict:
    """Record one AI activity event (JSON line in logs/ai_activity.jsonl, text line in logs/ai_system.log)."""
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
              "component": component, "action": action, "status": status, **fields}
    _write_activity(record)
    level = logging.ERROR if status in ("error", "failed") else logging.INFO
    detail = " ".join(f"{k}={v}" for k, v in fields.items() if k != "run_id")
    get_logger("ai_activity").log(level, "%s.%s %s %s", component, action, status, detail)
    return record


class AIActivity:
    """One running AI activity; record() adds result fields to the 'ok' event."""

    def __init__(self, component: str, action: str, inputs: dict):
        self.component, self.action, self.inputs = component, action, inputs
        self.run_id = uuid.uuid4().hex[:12]
        self.outputs = {}

    def record(self, **outputs) -> None:
        self.outputs.update(outputs)


@contextmanager
def ai_activity(component: str, action: str, **inputs):
    """Log the start and the end (ok / error, duration, recorded outputs) of one AI activity."""
    act = AIActivity(component, action, inputs)
    log_ai_event(component, action, "started", run_id=act.run_id, **inputs)
    t0 = time.perf_counter()
    try:
        yield act
    except Exception as exc:
        log_ai_event(component, action, "error", run_id=act.run_id, seconds=round(time.perf_counter() - t0, 3),
                     error=f"{type(exc).__name__}: {exc}"[:300], **act.outputs)
        raise
    log_ai_event(component, action, "ok", run_id=act.run_id, seconds=round(time.perf_counter() - t0, 3),
                 **act.outputs)


def read_activity(last: int = 20) -> list:
    """The most recent AI activity records (newest last)."""
    if not ACTIVITY_FILE.exists():
        return []
    with open(ACTIVITY_FILE, encoding="utf-8") as f:
        lines = f.readlines()[-last:]
    return [json.loads(x) for x in lines if x.strip()]
