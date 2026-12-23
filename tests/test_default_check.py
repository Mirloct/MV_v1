"""Ledger 9.8: the per-run planted-anomaly check recommends what the planted truth supports.

Data sources / inputs: small generated panels with known structure; no real data.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — known-answer tests from the statistical audit's spec.
           2026-11-30 — Holm gate on a switch; fusion arms (known answers).
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.default_check import (Panel, decide, measure, plant, run_check, score_changed_entities,
                                          to_markdown, with_fusion_arms)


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


def test_decide_does_not_switch_without_a_significant_holm_p():
    # 5 plantings: the t-interval clears zero but the exact Wilcoxon p cannot go below 0.0625.
    gains = [0.10, 0.11, 0.09, 0.12, 0.10]
    runs = [{"arms": {"ref": {"macro_recall": 0.30, "chance_recall": 0.05},
                      "alt": {"macro_recall": 0.30 + g, "chance_recall": 0.05}}} for g in gains]
    decision = decide(runs, "ref", ["ref", "alt"])
    assert decision["comparisons"]["alt"]["ci_low"] > 0
    assert decision["verdict"] == "keep" and "Holm p" in decision["why"]


def test_fusion_arms_fuse_the_members_and_find_what_either_member_sees():
    panel = _panel(seed=4)

    def score(frame):   # "sees_a" only looks at a, "sees_b" only at b
        return {"sees_a": _z(frame, panel, ["a"]), "sees_b": _z(frame, panel, ["b"])}

    fused = with_fusion_arms(panel, score, ["sees_a", "sees_b"], ["max", "cauchy"])
    result = run_check(panel, fused, {"rule": ("fusion_cauchy", ["fusion_cauchy", "fusion_max"]),
                                      "vs_single": ("fusion_cauchy", ["fusion_cauchy", "sees_b"])},
                       n_plantings=10, types=("global",), columns=["a"])
    summary = result["summary"]
    assert summary["fusion_max"]["recall_global"] == pytest.approx(1.0)
    assert summary["fusion_cauchy"]["recall_global"] == pytest.approx(1.0)
    assert summary["sees_b"]["recall_global"] < 0.2
    assert result["decisions"]["vs_single"]["verdict"] == "keep"


def test_fusion_calibration_is_fixed_on_the_clean_block():
    panel = _panel(seed=5)
    calls = []

    def score(frame):
        calls.append(frame)
        return {"x": _z(frame, panel, ["a"]), "y": _z(frame, panel, ["b"])}

    fused = with_fusion_arms(panel, score, ["x", "y"], ["mean"])
    assert calls[0] is panel.frame          # calibration read the unplanted frame once
    base = fused(panel.frame)["fusion_mean"]
    planted, _ = plant(panel, seed=1, per_type=5, types=("global",), columns=["a"])
    after = fused(planted)["fusion_mean"]
    untouched = (planted.loc[panel.val_rows, ["a", "b"]].to_numpy()
                 == panel.frame.loc[panel.val_rows, ["a", "b"]].astype(float).to_numpy()).all(axis=1)
    np.testing.assert_allclose(after[untouched], base[untouched])


def test_fusion_members_must_be_arms():
    panel = _panel(seed=6)
    with pytest.raises(KeyError, match="not arms"):
        with_fusion_arms(panel, lambda f: {"x": _z(f, panel, ["a"])}, ["x", "missing"], ["mean"])


def _correlated_panel(n_ent=240, periods=6, seed=7):
    panel = _panel(n_ent, periods, seed)
    rng = np.random.default_rng(seed)
    frame = panel.frame.assign(b=lambda f: 5 * f["a"] + rng.normal(0, 0.2, len(f)))
    train = frame.loc[frame["t"] < periods - 2, ["a", "b"]]
    return Panel(frame=frame, val_rows=panel.val_rows, entity_col="ent", time_col="t",
                 numeric_cols=("a", "b"), train_max=train.max(), train_min=train.min(),
                 train_quantiles=train.quantile([0.02, 0.95, 0.98]))


def test_dependency_plant_keeps_marginals_and_breaks_the_joint_structure():
    panel = _correlated_panel()
    frame, planted = plant(panel, seed=3, per_type=6, types=("dependency",))
    period_values = {c: set(panel.frame.loc[panel.val_rows, c]) for c in ("a", "b")}
    rows = frame.loc[panel.val_rows & frame["ent"].isin(planted["dependency"]).to_numpy()]
    changed = rows[(rows[["a", "b"]] != panel.frame.loc[rows.index, ["a", "b"]]).any(axis=1)]
    assert len(changed) >= 5                                      # rows really moved
    moved_cols = (changed[["a", "b"]] != panel.frame.loc[changed.index, ["a", "b"]]).sum(axis=1)
    assert (moved_cols == 2).all()                                # every column replaced, not one
    assert all(v in period_values[c] for c in ("a", "b") for v in changed[c])   # marginals kept

    def score(f):
        v = f.loc[panel.val_rows]
        return {"joint": (v["b"] - 5 * v["a"]).abs().to_numpy(),   # sees the broken relation
                "marginal": _z(f, panel, ["a", "b"])}

    result = run_check(panel, score, {"d": ("marginal", ["marginal", "joint"])}, n_plantings=10,
                       types=("dependency",))
    assert result["summary"]["joint"]["recall_dependency"] > 0.9
    assert result["decisions"]["d"]["verdict"] == "switch"


def test_rescoring_only_the_planted_entities_gives_the_scores_of_the_whole_panel():
    panel = _panel(n_ent=60)
    scored = []

    def score_rows(frame, rows):   # a row depends on its entity's other months, like the lag features
        scored.append(len(frame))
        gap = frame["a"] - frame.groupby("ent")["a"].transform("mean")
        return {"own": (gap + frame["b"]).to_numpy()[rows]}

    quick = score_changed_entities(panel, score_rows)
    for kind in ("global", "dependency", "clustered"):
        planted, entities = plant(panel, seed=5, per_type=4, types=(kind,))
        assert entities[kind]
        assert quick(planted)["own"].tolist() == score_rows(planted, panel.val_rows)["own"].tolist()
    # First call: the clean panel; then 4 entities x 6 months a time, not all 60 entities.
    assert scored == [360, 24, 360, 24, 360, 24, 360]


def test_history_of_a_planted_entity_counts_even_when_only_a_past_month_changed():
    panel = _panel(n_ent=30)
    quick = score_changed_entities(panel, lambda f, rows: {
        "own": (f["a"] - f.groupby("ent")["a"].transform("mean")).to_numpy()[rows]})
    clean = quick(panel.frame)["own"]
    changed = panel.frame.copy()
    changed.loc[(changed["ent"] == 7) & (changed["t"] == 0), "a"] = 1000.0
    moved = np.flatnonzero(quick(changed)["own"] != clean)
    assert panel.frame.loc[panel.val_rows, "ent"].to_numpy()[moved].tolist() == [7]
