"""Ledger 9.8: the per-run planted-anomaly check recommends what the planted truth supports.

Data sources / inputs: small generated panels with known structure; no real data.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — known-answer tests from the statistical audit's spec.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.default_check import Panel, decide, measure, plant, run_check, to_markdown


def _panel(n_ent=240, periods=6, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "ent": np.repeat(np.arange(n_ent), periods),
        "t": np.tile(np.arange(periods), n_ent),
        "a": rng.normal(10, 1, n_ent * periods),
        "b": rng.normal(50, 5, n_ent * periods),
    })
    val = (frame["t"] == periods - 1).to_numpy()
    train = frame.loc[frame["t"] < periods - 2, ["a", "b"]]
    return Panel(frame=frame, val_rows=val, entity_col="ent", time_col="t", numeric_cols=("a", "b"),
                 train_max=train.max(), train_min=train.min(),
                 train_quantiles=train.quantile([0.02, 0.95, 0.98]))


def _z(frame, panel, cols):
    v = frame.loc[panel.val_rows, list(cols)]
    stats = panel.frame.loc[panel.frame["t"] < 4, list(cols)]
    return ((v - stats.mean()) / stats.std()).abs().max(axis=1).to_numpy()


def test_check_recommends_the_arm_that_can_see_the_planted_column():
    panel = _panel()

    def score(frame):   # "blind" never looks at column a; "sees" looks at both
        return {"blind": _z(frame, panel, ["b"]), "sees": _z(frame, panel, ["a", "b"])}

    result = run_check(panel, score, {"view": ("blind", ["blind", "sees"])}, n_plantings=10,
                       types=("global",), columns=["a"])
    decision = result["decisions"]["view"]
    assert decision["verdict"] == "switch" and decision["recommend"] == "sees"
    assert result["summary"]["sees"]["recall_global"] == pytest.approx(1.0)
    assert result["summary"]["blind"]["recall_global"] < 0.2


def test_check_keeps_the_default_when_the_default_is_the_arm_that_sees():
    panel = _panel(seed=1)

    def score(frame):
        return {"blind": _z(frame, panel, ["b"]), "sees": _z(frame, panel, ["a", "b"])}

    result = run_check(panel, score, {"view": ("sees", ["sees", "blind"])}, n_plantings=10,
                       types=("global",), columns=["a"])
    assert result["decisions"]["view"]["verdict"] == "keep"


def test_all_arms_at_chance_is_reported_as_inconclusive():
    panel = _panel(seed=2)
    rng = np.random.default_rng(0)

    def score(frame):
        n = int(panel.val_rows.sum())
        return {"x": rng.normal(size=n), "y": rng.normal(size=n)}

    result = run_check(panel, score, {"d": ("x", ["x", "y"])}, n_plantings=10, types=("global",))
    assert result["decisions"]["d"]["verdict"] == "inconclusive"
    assert "planted anomalies test sensitivity" in to_markdown(result).lower()


def test_planting_changes_only_planted_rows_and_never_the_original():
    panel = _panel(seed=3)
    before = panel.frame.copy()
    frame, planted = plant(panel, seed=5, per_type=6)
    pd.testing.assert_frame_equal(panel.frame, before)
    changed_rows = (frame[["a", "b"]] != before[["a", "b"]].astype(float)).any(axis=1)
    planted_ents = {e for ents in planted.values() for e in ents}
    assert set(frame.loc[changed_rows, "ent"]) <= planted_ents
    assert changed_rows[~panel.val_rows].sum() == 0          # history untouched
    counts = {k: len(v) for k, v in planted.items()}
    assert counts["global"] == counts["dependency"] == counts["clustered"] == 6 and 1 <= counts["local"] <= 6
    assert len(planted_ents) == sum(counts.values())         # disjoint types


def test_local_plant_stays_inside_the_population_band_but_far_from_the_entity():
    panel = _panel(seed=4)
    frame, planted = plant(panel, seed=7, per_type=10, types=("local",))
    q = panel.train_quantiles
    for ent in planted["local"]:
        row = frame[(frame["ent"] == ent) & panel.val_rows]
        hist = panel.frame[(panel.frame["ent"] == ent) & (panel.frame["t"] < row["t"].iloc[0])]
        for col in ("a", "b"):
            new, old = row[col].iloc[0], panel.frame.loc[row.index[0], col]
            if new != old:
                assert q.loc[0.02, col] <= new <= q.loc[0.95, col]
                assert abs(new - hist[col].mean()) >= 6 * hist[col].std(ddof=1) - 1e-9


def test_measure_counts_ties_into_the_queue_and_reports_chance():
    scores = pd.Series([5.0, 5.0] + [0.0] * 38, index=range(40))
    out = measure(scores, {"global": [0, 1]})
    assert out["recall_global"] == 1.0 and out["chance_recall"] == pytest.approx(2 / 40)


def test_decide_requires_the_practical_margin():
    runs = [{"arms": {"ref": {"macro_recall": 0.50, "chance_recall": 0.05},
                      "alt": {"macro_recall": 0.51, "chance_recall": 0.05}}} for _ in range(10)]
    assert decide(runs, "ref", ["ref", "alt"])["verdict"] == "keep"
