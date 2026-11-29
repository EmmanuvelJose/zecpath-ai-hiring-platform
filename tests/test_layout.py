"""Tests for utils/layout.py: every Day 1-70 file is where the layout says, and days map to the right places."""

import ast
import os

from utils import layout

PACKAGES = ("parsers", "ats_engine", "screening_ai", "interview_ai", "scoring", "ai_platform")
FIXTURE_FILES = {"a.py", "b.json", "c.py", "d.py"}       # day-folder paths used as self-test fixtures (Days 62, 70)


def test_every_listed_file_exists():
    report = layout.check()
    assert report["missing"] == []
    assert report["duplicate_module_names"] == []
    assert report["misplaced_data"] == []


def test_every_module_in_a_package_is_listed():
    listed = {p for _, _, p in layout.FILES}
    for pkg in PACKAGES:
        for name in os.listdir(os.path.join(layout.PROJECT_ROOT, pkg)):
            if name.endswith(".py"):
                assert f"{pkg}/{name}" in listed, f"{pkg}/{name} is missing from utils/layout.py"


def test_every_module_compiles():
    for _, _, path in layout.files():
        if path.endswith(".py"):
            with open(layout.abspath(path), encoding="utf-8") as f:
                compile(f.read(), path, "exec")


def test_day_mapping():
    assert layout.day_of("interview_ai/technical_scoring_engine.py") == 47
    assert layout.legacy_path("interview_ai/technical_scoring_engine.py") == \
        "41 to 60 Days/Day 47/technical_scoring_engine.py"
    assert layout.repo_path("61 to 70 Days/68/release_ready_system.py") == "ai_platform/release_ready_system.py"
    assert layout.day_of(layout.abspath("data/scoring_data/day_54/optimization_report.json")) == 54
    assert layout.day_of("41 to 60 Days/Day 51/a.py") == 51
    assert layout.day_of("61 to 70 Days/68/b.py") == 68
    assert layout.day_of("README.md") is None


def test_days_are_in_their_stage_packages():
    stages = [(range(6, 12), "parsers"), (range(12, 21), "ats_engine"), (range(21, 33), "screening_ai"),
              (list(range(33, 41)) + list(range(42, 51)), "interview_ai"), ([41, 51, 52, 53, 54], "scoring"),
              (range(55, 71), "ai_platform")]
    for days, pkg in stages:
        for day in days:
            for path in layout.modules(day):
                assert path.startswith(pkg + "/"), (day, path)


def test_data_is_grouped_by_stage():
    """data/<stage>_data/day_NN: a day's data sits in the data folder of the stage its code belongs to."""
    stages = [(range(3, 12), "parser_data"), (range(12, 21), "ats_engine_data"), (range(21, 33), "screening_ai_data"),
              (list(range(33, 41)) + list(range(42, 51)), "interview_ai_data"), ([41, 51, 52, 53, 54], "scoring_data"),
              (range(55, 71), "ai_platform_data")]
    for days, folder in stages:
        for day in days:
            assert layout.data_folder(day) == folder
            assert layout.rel(layout.data_dir(day)) == f"data/{folder}/day_{day:02d}"
            for _, _, path in layout.files(day):
                if path.startswith("data/"):
                    assert path.startswith(f"data/{folder}/day_{day:02d}/"), (day, path)
    data = os.path.join(layout.PROJECT_ROOT, "data")       # nothing is left in the old data/day_NN places
    assert not [d for d in os.listdir(data) if d.startswith("day_")]
    assert layout.day_of("data/day_54/optimization_report.json") == 54      # the form older reports recorded


def test_no_day_folder_paths_left_in_the_code():
    """Modules reach each other through the packages and data/<stage>_data/day_NN, not through the old day folders."""
    for _, _, path in layout.files():
        if not path.endswith(".py"):
            continue
        with open(layout.abspath(path), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Tuple) and len(node.elts) >= 3 and all(
                    isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts[:3]):
                block, _, name = (e.value for e in node.elts[:3])
                if block in layout.BLOCKS and name.endswith((".py", ".json")):
                    assert name in FIXTURE_FILES, f"{path}:{node.lineno} still points at {block}/.../{name}"
