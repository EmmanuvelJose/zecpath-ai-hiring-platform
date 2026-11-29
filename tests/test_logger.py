"""Tests for utils/logger.py: module loggers, the AI activity log and the LOG_LEVEL setting."""

import logging
import os

import pytest

from utils.logger import (LOG_FILE, ACTIVITY_FILE, ai_activity, get_logger, level_from_env, load_env_file,
                          log_ai_event, read_activity)


def test_get_logger_writes_to_ai_system_log():
    logger = get_logger("tests.logger")
    assert get_logger("tests.logger") is logger and len(logger.handlers) == 2     # no duplicate handlers
    logger.info("logger probe 7c1f")
    for h in logger.handlers:
        h.flush()
    assert "logger probe 7c1f" in LOG_FILE.read_text(encoding="utf-8")


def test_ai_activity_records_start_and_result():
    with ai_activity("tests", "probe", candidate="T-01") as act:
        act.record(score=87.5)
    records = [r for r in read_activity(50) if r.get("run_id") == act.run_id]
    assert [r["status"] for r in records] == ["started", "ok"]
    assert records[0]["candidate"] == "T-01" and records[1]["score"] == 87.5 and records[1]["seconds"] >= 0
    assert ACTIVITY_FILE.exists()


def test_ai_activity_records_errors():
    try:
        with ai_activity("tests", "failing_probe") as act:
            raise ValueError("bad input")
    except ValueError:
        pass
    last = [r for r in read_activity(50) if r.get("run_id") == act.run_id][-1]
    assert last["status"] == "error" and "ValueError: bad input" in last["error"]


def test_single_event():
    rec = log_ai_event("tests", "event", "info", note="hello")
    assert read_activity(5)[-1] == rec


def test_env_file_fills_in_variables_that_are_not_set(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("# logging\n\nLOG_LEVEL = 'debug'\nZECPATH_PROBE=from the file\nnot a setting\n",
                        encoding="utf-8")
    monkeypatch.setattr(os, "environ", {"ZECPATH_PROBE": "from the environment"})     # a private environment
    assert load_env_file(env_file) == {"LOG_LEVEL": "debug"}
    assert os.environ == {"ZECPATH_PROBE": "from the environment", "LOG_LEVEL": "debug"}
    assert level_from_env() == logging.DEBUG
    assert load_env_file(tmp_path / "missing.env") == {}


@pytest.mark.parametrize("value, level", [("WARNING", logging.WARNING), ("error", logging.ERROR),
                                          (" info ", logging.INFO), ("loud", logging.INFO), ("", logging.INFO)])
def test_log_level_from_environment(value, level, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", value)
    assert level_from_env() == level
