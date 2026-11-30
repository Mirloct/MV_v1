"""The review ledger, issue wiki and recurrence log stay truthful.

These tests do not re-assert the ledger's own words: they check that each
proof it cites exists and that each document regex really matches, so deleting
or renaming a proving test, or dropping a section, fails here.
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs" / "score_fusion_review_ledger.md"
WIKI = ROOT / "docs" / "wiki" / "score-fusion-issues.md"
STAT_WIKI = ROOT / "docs" / "wiki" / "statistical-audit-issues.md"
RECURRENCE = ROOT / "docs" / "wiki" / "recurrence-log.md"
ISSUE_LOG = ROOT / "docs" / "wiki" / "issue-log.md"
SECTIONS = ("Context", "Symptom", "Diagnostics", "Root cause", "Fix", "Proof", "Replay", "Recurrence")


def _ledger_rows():
    rows = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        if len(cells) == 5 and re.fullmatch(r"[0-9U]+\.\d+", cells[0]):
            rows.append(dict(zip(("id", "substep", "dod", "proof", "status"), cells)))
    return rows


def _defined_tests(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}


def _check_test_ref(ref: str) -> None:
    file_part, _, name = ref.partition("::")
    path = ROOT / file_part
    assert path.is_file(), f"proof file {file_part} does not exist"
    if name:
        assert name in _defined_tests(path), f"{name} is not defined in {file_part}"


def _check_proof(row: dict, kind: str, ref: str) -> None:
    if kind == "test":
        _check_test_ref(ref)
    elif kind == "doc":
        file_part, _, pattern = ref.partition("::")
        text = (ROOT / file_part).read_text(encoding="utf-8")
        assert re.search(pattern.replace("\\|", "|"), text), f"{row['id']}: {pattern!r} not in {file_part}"
    else:
        # external checks need network; a "done" one would be an unverifiable claim here
        assert row["status"] == "open" or len(row["status"]) > len("done — ") + 6, \
            f"{row['id']}: external check marked done needs 'done — <date, sha or run>'"


def test_every_ledger_step_has_a_definition_of_done_and_a_live_proof():
    rows = _ledger_rows()
    assert len(rows) >= 30, "ledger table failed to parse"
    assert len({r["id"] for r in rows}) == len(rows), "duplicate step id"
    for row in rows:
        assert row["status"] in {"done", "open"} or row["status"].startswith("done — "), row
        assert len(row["dod"]) > 15, f"{row['id']}: definition of done is empty"
        proof = re.fullmatch(r"`(test|doc|cmd):(.+)`", row["proof"])
        assert proof, f"{row['id']}: proof must be test:, doc: or cmd:"
        _check_proof(row, *proof.groups())


def _wiki_entries():
    entries = {}
    for path, prefix in ((WIKI, "FUS"), (STAT_WIKI, "STAT")):
        text = path.read_text(encoding="utf-8")
        entries.update(re.findall(rf"^## ({prefix}-\d{{3}}) .*?\n(.*?)(?=^## {prefix}-|\Z)", text, flags=re.M | re.S))
    return entries


def test_issue_wiki_entries_are_complete_and_cite_real_tests():
    entries = _wiki_entries()
    assert len(entries) >= 9
    assert sum(k.startswith("STAT-") for k in entries) >= 9, "statistical audit wiki failed to parse"
    patterns = set(re.findall(r"^\| (P-\d{2}) \|", RECURRENCE.read_text(encoding="utf-8"), flags=re.M))
    for issue, body in entries.items():
        for section in SECTIONS:
            assert re.search(rf"^- \*\*{section}:\*\*\s*\S", body, flags=re.M), f"{issue} lacks {section}"
        proof = re.search(r"^- \*\*Proof:\*\*(.*?)(?=^- \*\*)", body, flags=re.M | re.S).group(1)
        refs = re.findall(r"`(tests/[^`]+)`", proof)
        assert refs, f"{issue} cites no test"
        for ref in refs:
            _check_test_ref(ref)
        pattern = re.search(r"^- \*\*Recurrence:\*\*\s*(P-\d{2})", body, flags=re.M)
        assert pattern and pattern.group(1) in patterns, f"{issue}: recurrence pattern missing from the log"


def test_recurrence_counts_match_occurrences_and_repeats_get_a_deep_dive():
    known = set(_wiki_entries()) | set(re.findall(r"\b(?:TRIAGE|STATE)-\d{3}\b", ISSUE_LOG.read_text(encoding="utf-8")))
    text = RECURRENCE.read_text(encoding="utf-8")
    rows = re.findall(r"^\| (P-\d{2}) \| [^|]+ \| ([^|]+) \| (\d+) \| ([^|]+) \|$", text, flags=re.M)
    assert len(rows) >= 8
    for pattern, occurrences, count, deep_dive in rows:
        ids = re.findall(r"[A-Z]+-\d{3}", occurrences)
        assert len(ids) == int(count), f"{pattern}: count {count} but {len(ids)} occurrence(s)"
        assert set(ids) <= known, f"{pattern}: unknown issue id(s) {set(ids) - known}"
        if int(count) >= 2:
            anchor = re.search(r"\(#(dd-\d{2}[^)]*)\)", deep_dive)
            assert anchor, f"{pattern} repeated {count}x without a deep dive"
            heading = anchor.group(1).split("-")[1]
            assert re.search(rf"^## DD-{heading} ", text, flags=re.M), f"{pattern}: deep dive section missing"


def test_no_test_hardcodes_a_machine_specific_path():
    offenders = []
    for path in (ROOT / "tests").iterdir():
        if path.suffix in {".py", ".cjs", ".js"} and path.name != Path(__file__).name:
            text = path.read_text(encoding="utf-8")
            if re.search(r"[A-Z]:/Users/|/home/[a-z]+/|/Users/[A-Za-z]+/", text):
                offenders.append(path.name)
    assert offenders == []


@pytest.mark.parametrize("infer_string", [False, True])
def test_episode_ids_survive_arrow_backed_strings(infer_string):
    from src.evaluation.event_labels import _derive_episodes

    with pd.option_context("future.infer_string", infer_string):
        entity = pd.array(["b", "a", "a", "a"], dtype="str" if infer_string else object).to_numpy()
        ids = _derive_episodes(entity, np.array([5, 1, 2, 9]), washout=3)
        empty = _derive_episodes(pd.array([], dtype="str" if infer_string else object).to_numpy(),
                                 np.array([], dtype=int), washout=3)
    # a's months 1,2 share an episode; month 9 is >= 3 months later, so a new one
    assert list(ids) == ["b#5", "a#1", "a#1", "a#9"]
    assert len(empty) == 0
