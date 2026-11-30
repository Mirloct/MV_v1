"""Report page defects found by the live Playwright walk of a ``--no-suite`` run."""
import re
import subprocess
from pathlib import Path

import pytest

from src.reporting import report
from src.reporting.report import _prune_jump_nav

NAV = "<nav class='jump'><a href='#overview'>Resumen</a><a href='#sensitivity'>Sensibilidad</a></nav>"


def test_jump_nav_drops_links_to_chapters_that_did_not_render():
    page = NAV + "<h1 id='overview'>Resumen</h1>"
    pruned = _prune_jump_nav(page)
    assert "#sensitivity" not in pruned and "<a href='#overview'>Resumen</a>" in pruned
    assert pruned.endswith("<h1 id='overview'>Resumen</h1>")


def test_jump_nav_is_untouched_when_every_chapter_rendered():
    page = NAV + "<h1 id='overview'>R</h1><h2 id=\"sensitivity\">S</h2>"
    assert _prune_jump_nav(page) == page


def test_report_grids_never_demand_more_than_the_viewport():
    # A fixed minmax(420px, ...) column overflowed a 390px phone by 50px.
    fixed = re.findall(r"minmax\(\s*\d+px\s*,\s*1fr\)", report._HTML_CSS)
    assert fixed == [], fixed
    assert ".two-col > *, .model-grid > * { min-width: 0; }" in report._HTML_CSS


CHECKER = Path(__file__).resolve().parents[1] / "tools" / "live_page_check.cjs"


def _check(*pages):
    return subprocess.run(["node", str(CHECKER), *map(str, pages)], capture_output=True, text=True,
                          encoding="utf-8", timeout=180)


@pytest.mark.browser
def test_live_page_checker_catches_dead_links_overflow_and_errors(tmp_path):
    bad = tmp_path / "bad.html"
    bad.write_text("<!DOCTYPE html><html><head><meta name='viewport' content='width=device-width'></head><body>"
                   "<a href='#missing'>x</a><div style='width:600px'>wide</div><button></button>"
                   "<script>throw new Error('boom')</script></body></html>", encoding="utf-8")
    result = _check(bad)
    assert result.returncode == 1, result.stderr
    for needle in ("dead anchors #missing", "horizontal overflow", "unlabeled buttons", "pageerror boom"):
        assert needle in result.stdout, needle


@pytest.mark.browser
def test_fusion_dashboard_passes_the_live_page_checker(tmp_path):
    from tests.test_fusion_handoff import FUSION_ONLY, _decide, _package

    package, cases = _package(tmp_path)
    page = _decide(tmp_path, package, cases, [FUSION_ONLY, "PERSON_099", "PERSON_000"])["dashboard"]
    result = _check(page)
    assert result.returncode == 0, result.stdout + result.stderr
