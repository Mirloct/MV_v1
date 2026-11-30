"""The suite-wide policy in tests/conftest.py does what it promises.

Data sources / inputs: throw-away pytest projects run in a subprocess.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — browser gate (skip locally, fail when required) and
FutureWarning-as-error gate.
"""
from pathlib import Path

pytest_plugins = ["pytester"]

CONFTEST = (Path(__file__).parent / "conftest.py").read_text(encoding="utf-8")
BROWSER_TEST = """
import pytest

@pytest.mark.browser
def test_needs_browser():
    pass
"""


def _run_without_node(pytester, monkeypatch, required):
    monkeypatch.setenv("PATH", str(pytester.mkdir("empty-bin")))
    if required:
        monkeypatch.setenv("REQUIRE_BROWSER_TESTS", "1")
    else:
        monkeypatch.delenv("REQUIRE_BROWSER_TESTS", raising=False)
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile(BROWSER_TEST)
    return pytester.runpytest_subprocess("-rs")


def test_missing_node_skips_locally_and_says_how_to_fix_it(pytester, monkeypatch):
    result = _run_without_node(pytester, monkeypatch, required=False)
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["*Node.js is not on PATH*npx playwright install chromium*"])


def test_missing_node_fails_when_the_browser_is_required(pytester, monkeypatch):
    result = _run_without_node(pytester, monkeypatch, required=True)
    result.assert_outcomes(errors=1)  # setup failure: the test never ran
    result.stdout.fnmatch_lines(["*Browser test cannot run: Node.js is not on PATH*"])


def test_future_warning_from_code_under_test_fails_the_test(pytester):
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile("""
import warnings

def behaviour_that_changes_next_major():
    warnings.warn("default will change", FutureWarning)

def test_calls_it():
    behaviour_that_changes_next_major()
""")
    pytester.runpytest_subprocess().assert_outcomes(failed=1)
