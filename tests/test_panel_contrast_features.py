"""R-10 / R-11 / contextual residual: each test fails if the feature is wrong or missing.

* robust ``own_z`` waits for ``own_z_min_history`` prior periods, sees a spike
  after a flat history (classic mean/std returns 0 there), uses only the past,
  and its scale floor is in the column's units;
* ``ctx_z`` measures distance from the same period's cross-section (or the peer
  cell), so a value that is ordinary overall but extreme for its month or its
  peer group scores high, and a common month shock scores ~0;
* the ``features:`` block of configs/pipeline.yaml reaches the engineer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.pipeline import PanelFeatureEngineer, _expanding_robust_z


def _panel(values_by_entity, start="2024-01-01"):
    rows = []
    for ent, vals in values_by_entity.items():
        for k, v in enumerate(vals):
            rows.append({"e": ent, "t": pd.Timestamp(start) + pd.DateOffset(months=k), "income": v})
    return pd.DataFrame(rows)


def _own_z(df, **kw):
    eng = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=(), **kw).fit(df)
    return eng, eng.transform(df)


def test_robust_own_z_sees_a_spike_after_a_flat_history_that_classic_hides():
    df = _panel({1: [10, 10, 10, 10, 10, 50]})
    _, robust = _own_z(df)
    _, classic = _own_z(df, own_z_method="classic")
    assert classic["income_own_z"].iloc[5] == 0.0          # the documented classic blind spot
    assert robust["income_own_z"].iloc[5] > 10.0


def test_own_z_is_neutral_until_min_history_prior_periods():
    df = _panel({1: [1.0, 2.0, 30.0, 4.0, 5.0, 6.0]})
    _, out = _own_z(df, own_z_min_history=3)
    z = out["income_own_z"].to_numpy()
    assert np.all(z[:3] == 0.0)      # 0, 1, 2 prior values: not enough
    assert z[3] != 0.0               # 3 prior values: defined
    _, classic = _own_z(df, own_z_method="classic")
    assert classic["income_own_z"].iloc[2] != 0.0   # classic fires on 2 priors: the R-10 defect


def test_own_z_is_causal_future_values_do_not_change_the_past():
    base = [5.0, 6.0, 5.5, 6.5, 5.0, 6.0, 5.5]
    _, a = _own_z(_panel({1: base + [6.0]}))
    _, b = _own_z(_panel({1: base + [9999.0]}))
    np.testing.assert_allclose(a["income_own_z"].iloc[:7], b["income_own_z"].iloc[:7])


def test_own_z_matches_the_median_mad_formula_by_hand():
    prior = np.array([4.0, 8.0, 6.0, 5.0])
    x = 20.0
    med = np.median(prior)
    mad = np.median(np.abs(prior - med))
    z = _expanding_robust_z(np.r_[prior, x], np.arange(5), np.zeros(5, dtype=int), 3, 1e-9)
    assert z[4] == pytest.approx((x - med) / (1.4826 * mad))
    assert np.isnan(z[:3]).all()


def test_scale_floor_is_in_the_columns_units_and_is_fitted_on_the_fit_window_only():
    flat = [100.0] * 5 + [101.0]
    other = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    df = _panel({1: flat, 2: other})
    eng, out = _own_z(df, scale_floor_fraction=0.1)
    v = df["income"].to_numpy()
    expected_floor = 0.1 * 1.4826 * np.median(np.abs(v - np.median(v)))
    assert eng.scale_floor_["income"] == pytest.approx(expected_floor)
    assert out["income_own_z"].iloc[5] == pytest.approx(1.0 / expected_floor)
    # Rescaling the column by 1000 leaves a unit-free z unchanged.
    big = df.assign(income=df["income"] * 1000)
    _, out_big = _own_z(big, scale_floor_fraction=0.1)
    np.testing.assert_allclose(out_big["income_own_z"], out["income_own_z"], rtol=1e-9)
    # A fit window that excludes entity 2 changes the floor: it is fitted there.
    mask = (df["e"] == 1).to_numpy()
    eng_w, _ = _own_z(df, fit_window_mask=mask)
    assert eng_w.scale_floor_["income"] != pytest.approx(eng.scale_floor_["income"])


def _cross_section(n=60, months=4, seed=0, peer=False):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(months):
        shock = 1000.0 * m                     # common month shock for everybody
        for i in range(n):
            group = "A" if i < n // 2 else "B"
            level = (100.0 if group == "A" else 1000.0) if peer else 500.0
            rows.append({"e": i, "t": pd.Timestamp("2024-01-01") + pd.DateOffset(months=m),
                         "seg": group, "income": level + shock + rng.normal(0, 5)})
    return pd.DataFrame(rows)


def test_period_residual_removes_a_common_month_shock_and_flags_a_month_outlier():
    df = _cross_section()
    target = (df["e"] == 3) & (df["t"] == df["t"].min())
    df.loc[target, "income"] = 2000.0          # ordinary for month 3 (≈3500), extreme for month 1 (≈500)
    eng = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=(),
                               contextual_residual="period").fit(df)
    out = eng.transform(df)
    ctx = out["income_ctx_z"].to_numpy()
    assert ctx[target.to_numpy()][0] > 50
    assert np.abs(np.delete(ctx, np.flatnonzero(target))).max() < 5   # the shock itself is not anomalous


def test_peer_residual_flags_a_value_normal_overall_but_extreme_for_its_peer_group():
    df = _cross_section(peer=True)
    target = (df["e"] == 2) & (df["t"] == df["t"].min())   # a group-A entity
    df.loc[target, "income"] = 1000.0                       # group B's level
    period = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=(),
                                  contextual_residual="period").fit(df).transform(df)
    peer = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=(),
                                contextual_residual="peer", peer_group_col="seg").fit(df).transform(df)
    i = np.flatnonzero(target)[0]
    assert abs(peer["income_ctx_z"].iloc[i]) > 20 * max(abs(period["income_ctx_z"].iloc[i]), 1e-3)


def test_thin_months_and_thin_peer_cells_get_the_neutral_value():
    df = _cross_section(n=10)                  # 10 rows per month < the 20-row minimum
    out = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=(),
                               contextual_residual="period").fit(df).transform(df)
    assert (out["income_ctx_z"] == 0.0).all()


def test_contextual_residual_is_off_by_default_and_options_are_validated():
    df = _cross_section()
    out = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=()).fit(df).transform(df)
    assert not any(c.endswith("_ctx_z") for c in out.columns)
    for bad in ({"contextual_residual": "seasonal"}, {"own_z_method": "z"}, {"own_z_min_history": 1},
                {"scale_floor_fraction": 0.0}, {"contextual_residual": "peer", "peer_group_col": "nope"}):
        with pytest.raises(ValueError):
            PanelFeatureEngineer("e", "t", feature_cols=["income"], **bad).fit(df)


def test_panel_columns_are_configurable_and_reach_the_engineer(tmp_path):
    import main
    from src.utils.config_file import apply_config_file

    cfg = tmp_path / "p.yaml"
    cfg.write_text("features:\n  panel_features: true\n  panel_columns: [saldo_real]\n"
                   "  own_z_min_history: 4\n  contextual_residual: peer\n  peer_group_column: seg\n",
                   encoding="utf-8")
    config = main.PipelineConfig()
    apply_config_file(config, str(cfg), frozenset())
    kw = main._panel_feature_kwargs(config)
    assert kw["add_panel_features"] is True and kw["panel_feature_cols"] == ("saldo_real",)
    assert kw["own_z_min_history"] == 4 and kw["contextual_residual"] == "peer"
    assert kw["peer_group_col"] == "seg"

    df = _cross_section().rename(columns={"income": "saldo_real"})
    from src.data.loader import PanelSchema
    from src.preprocessing.pipeline import fit_transform_panel
    schema = PanelSchema(entity_col="e", time_col="t", target_col=None)
    _X, _k, names = fit_transform_panel(df, schema, numeric_transform="standard", **kw)
    assert any(n.endswith("saldo_real_own_z") for n in names)
    assert any(n.endswith("saldo_real_ctx_z") for n in names)
    # Defaults: empty column list means the built-in list, which this panel lacks.
    assert main._panel_feature_kwargs(main.PipelineConfig())["panel_feature_cols"] is None


def test_bad_features_values_in_the_config_file_stop_the_run(tmp_path):
    import main
    from src.utils.config_file import ConfigFileError, apply_config_file

    cfg = tmp_path / "p.yaml"
    cfg.write_text("features:\n  contextual_residual: monthly\n", encoding="utf-8")
    with pytest.raises(ConfigFileError):
        apply_config_file(main.PipelineConfig(), str(cfg), frozenset())


def test_ctx_z_is_counted_as_a_panel_family_feature():
    from src.evaluation.ifvae_contract import feature_family, FEATURE_FAMILY_PANEL
    from src.evaluation.ifvae_experiments import _RE_PANEL_HIST

    assert feature_family("num__income_ctx_z", ()) == FEATURE_FAMILY_PANEL
    assert _RE_PANEL_HIST.match("num__income_ctx_z")


# -- history_depth (FUS-018, ledger 13.5) ------------------------------------- #
def test_history_depth_counts_prior_periods_caps_them_and_keeps_row_order():
    df = _panel({1: [10, 11, 12, 13, 14, 15, 16], 2: [5, 6]})
    shuffled = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    eng = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=(), lag_horizons=(1, 3),
                               own_z_min_history=4, history_depth=True).fit(shuffled)
    out = eng.transform(shuffled)
    assert eng.history_depth_cap() == 4                      # max(largest horizon 3, own_z_min_history 4)
    month = (shuffled["t"].dt.year - 2024) * 12 + shuffled["t"].dt.month - 1
    expected = np.minimum(month.to_numpy(), 4)               # prior periods, in time order, capped
    assert np.array_equal(out["history_depth"].to_numpy(), expected)
    # An OOT row far into the panel reads the same as one at the cap: no tenure clock.
    assert out["history_depth"].max() == 4


def test_history_depth_is_off_by_default_and_refuses_a_name_clash():
    df = _panel({1: [10, 11, 12, 13]})
    eng = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=()).fit(df)
    assert "history_depth" not in eng.get_feature_names_out()
    clash = df.assign(history_depth=1.0)
    with pytest.raises(ValueError, match="history_depth"):
        PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=(), history_depth=True).fit(clash)


def test_history_depth_separates_an_early_row_from_a_flat_row_that_share_the_neutral_fill():
    """The FUS-018 case: an entity's 2nd period and a long-history entity with no change
    have identical lag/diff/own_z features; only history_depth tells them apart."""
    df = _panel({"old": [10.0] * 8, "new": [10.0] * 2}, start="2024-01-01")
    df.loc[df["e"] == "new", "t"] = df.loc[df["e"] == "new", "t"] + pd.DateOffset(months=6)
    eng = PanelFeatureEngineer("e", "t", feature_cols=["income"], ratio_features=(), lag_horizons=(1,),
                               history_depth=True).fit(df)
    out = eng.transform(df)
    old_last, new_last = out.iloc[7], out.iloc[9]
    contrasts = ["income_diff1", "income_own_z"]
    assert np.allclose(old_last[contrasts].to_numpy(float), new_last[contrasts].to_numpy(float))
    assert (old_last["history_depth"], new_last["history_depth"]) == (3.0, 1.0)


def test_history_depth_config_key_reaches_the_pipeline_kwargs(tmp_path):
    import main
    from src.utils.config_file import apply_config_file

    cfg = tmp_path / "p.yaml"
    cfg.write_text("features:\n  panel_features: true\n  history_depth: true\n", encoding="utf-8")
    config = main.PipelineConfig()
    apply_config_file(config, str(cfg))
    assert main._panel_feature_kwargs(config)["history_depth"] is True
    assert main._panel_feature_kwargs(main.PipelineConfig())["history_depth"] is False
