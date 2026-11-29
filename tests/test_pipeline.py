"""The Day 3 end-to-end pipeline (main.py) and the module runner entry points."""

import pytest

import main
from utils import layout, runner
from utils.logger import read_activity


def test_pipeline_end_to_end():
    out = main.run_pipeline()
    assert out["candidate"]["name"] == "Jordan Lee"
    assert out["match_report"]["required_coverage"] == 0.75 and out["match_report"]["missing_required"] == ["docker"]
    assert out["screening"]["decision"] == "ADVANCE"
    assert out["questions"] and 84 < out["final"]["final_score"] < 85
    stages = [r["component"] for r in read_activity(20) if r["status"] == "ok"][-5:]
    assert stages == ["parsers", "ats_engine", "screening_ai", "interview_ai", "scoring"]


def test_runner_knows_every_day_module():
    mods = runner.modules()
    days = {m["day"] for m in mods}
    assert days == {3, 6, 8, 9, 10, 11} | set(range(12, 71))      # Days 1, 2, 4, 5, 7 delivered reports / schemas
    assert runner.resolve("47")["path"] == "interview_ai/technical_scoring_engine.py"
    assert runner.resolve("final_recommendation_engine")["day"] == 52


def test_cli_list(capsys):
    assert main.cli(["list"]) == 0
    out = capsys.readouterr().out
    assert "ai_platform/" in out and "final_demo_handover" in out


def test_cli_run_a_day_module():
    rc, out = runner.run("52", ["--selftest"], capture=True)
    assert rc == 0, out[-500:]
    assert read_activity(1)[-1]["status"] == "ok"


def test_day_numbers():
    assert runner.day_numbers(["8", "40-42", "70"]) == [8, 40, 41, 42, 70]
    assert runner.day_numbers([]) == []
    for token in ("abc", "3-2", "0", "71", "5-80", "", "4-"):
        with pytest.raises(ValueError):
            runner.day_numbers([token])


@pytest.mark.parametrize("argv, message", [
    (["selftest", "abc"], "not a day or a range of days"),
    (["selftest", "3-2"], "not a day or a range of days"),      # a reversed range once selected every module
    (["selftest", "1"], "no Python module in the days given"),
    (["selftest", "--workers", "0", "40"], "--workers must be 1 or more"),
    (["rebuild", "99"], "rebuild takes a first and a last day"),
    (["rebuild", "50", "45"], "rebuild takes a first and a last day"),
    (["run", "999"], "there is no Day 999"),
    (["run", "1"], "Day 1 has no Python module"),
    (["run", "no_such_module"], "unknown module"),
])
def test_cli_rejects_days_and_modules_that_do_not_exist(argv, message, capsys):
    assert main.cli(argv) == 2
    assert message in capsys.readouterr().out


def test_resolving_a_day_reads_only_that_days_modules():
    runner._FACTS.clear()
    assert runner.resolve("47")["path"] == "interview_ai/technical_scoring_engine.py"
    assert runner._FACTS and {layout.day_of(path) for path in runner._FACTS} == {47}
