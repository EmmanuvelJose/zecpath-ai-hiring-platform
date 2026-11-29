"""Every day module runs from its place in this repository: its built-in self-test (or, for modules without one,
an import check) passes in its own process, as the Day 68 module sweep runs them.

The quick modules run by default. The full sweep (all 70 days, about 10 minutes) runs with
ZECPATH_FULL_SELFTEST=1, or use: python main.py selftest
"""

import os

import pytest

from utils import runner

FULL = os.environ.get("ZECPATH_FULL_SELFTEST") == "1"
QUICK_DAYS = set(range(3, 50)) | {51, 52, 53, 54, 58, 67, 68, 69, 70}     # checks that finish in seconds
MODULES = [m for m in runner.modules() if FULL or m["day"] in QUICK_DAYS]


@pytest.mark.parametrize("mod", MODULES, ids=[m["path"] for m in MODULES])
def test_module_check(mod):
    result = runner.check(mod)
    assert result["ok"], f"{result['check']} failed (exit {result['exit_code']}): {result['last_line']}"


def test_release_files_match_their_manifests():
    """The Day 45 and Day 68 releases verify the sha256 of every module they load against the built report."""
    for module, args in (("release_ready_system", ["--verify-release"]), ("hr_interview_module", ["--verify-release"])):
        rc, out = runner.run(module, args, capture=True)
        assert rc == 0, out[-600:]


def test_release_gates_are_green():
    """The built Day 68 report records release 1.2.0 as GO: all of its release gates passed when it was built."""
    rc, out = runner.run("release_ready_system", ["--gates"], capture=True)
    assert rc == 0, out[-900:]
