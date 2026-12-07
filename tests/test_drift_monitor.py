"""Input drift between runs: constructed shifts with known answers."""
import json
import logging

import numpy as np
import pandas as pd
import pytest

from src.evaluation import drift_monitor as dm


def _frame(shift_a=0.0, scale_b=1.0, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": rng.normal(shift_a, 1, n), "b": rng.normal(0, scale_b, n), "c": rng.normal(0, 1, n)})


def test_same_distribution_is_stable_and_a_mean_shift_is_flagged():
    prev = dm.summarise(_frame(seed=1), ["a", "b", "c"])
    rows = {r["variable"]: r for r in dm.compare(prev, _frame(shift_a=1.5, seed=2))}
    assert rows["a"]["verdict"] == "shifted" and rows["a"]["psi"] > dm.PSI_SHIFTED
    assert rows["b"]["verdict"] == "stable" and rows["c"]["verdict"] == "stable"
    assert rows["a"]["ks"] > rows["b"]["ks"]


def test_scale_change_alone_is_detected_even_with_the_same_median():
    prev = dm.summarise(_frame(seed=1), ["b"])
    row = dm.compare(prev, _frame(scale_b=3.0, seed=2))[0]
    assert row["verdict"] == "shifted"


def test_psi_of_identical_data_is_near_zero():
    frame = _frame(seed=3)
    row = dm.compare(dm.summarise(frame, ["a"]), frame)[0]
    assert row["psi"] < 0.01 and row["ks"] < 0.05


def test_constant_variable_with_tied_quantiles_does_not_break():
    frame = pd.DataFrame({"z": np.zeros(500)})
    row = dm.compare(dm.summarise(frame, ["z"]), frame)[0]
    assert row["verdict"] == "stable"
    moved = dm.compare(dm.summarise(frame, ["z"]), pd.DataFrame({"z": np.ones(500)}))[0]
    assert moved["verdict"] == "shifted"


def test_short_variables_are_skipped_and_summary_holds_no_rows():
    frame = _frame(n=10)
    assert dm.summarise(frame, ["a"]) == {}
    stored = dm.summarise(_frame(), ["a"])
    assert len(stored["a"]) == 21


def test_phase_first_run_then_compared_and_never_raises(tmp_path):
    hist, log = str(tmp_path / "h.jsonl"), logging.getLogger("t")
    base = _frame(seed=1)
    mask = np.ones(len(base), dtype=bool)
    first = dm.drift_phase(base, ["a", "b", "c"], mask, "r1", str(tmp_path), log, history_path=hist)
    assert first["status"] == "first_run"
    second = dm.drift_phase(_frame(shift_a=2.0, seed=2), ["a", "b", "c"], mask, "r2", str(tmp_path), log, history_path=hist)
    assert second["status"] == "compared" and second["variables"][0]["variable"] == "a"
    assert "shifted" in (tmp_path / "drift_report.md").read_text(encoding="utf-8")
    assert len(open(hist).read().splitlines()) == 2
    same_run = dm.drift_phase(base, ["a"], mask, "r2", str(tmp_path), log, history_path=hist)
    assert same_run["previous_run_id"] == "r1"          # the same run id is never its own baseline
    bad = dm.drift_phase(base, ["missing"], mask, "r3", str(tmp_path), log, history_path=hist)
    assert bad["status"] == "error"
