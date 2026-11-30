"""Known-answer tests for the benchmark statistics, baselines and generator fix.

Every expected value below is computed by hand or by an independent oracle
(simulation, closed form) -- never by re-running the function's own formula.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from src.evaluation.benchmark_stats import (chance_recall, compare_family, exceedance_alarm_cut,
                                            exceedance_false_alarm_rate, holm_adjust, paired_comparison)
from src.evaluation.naive_baselines import ecod_scores, robust_z_max


def test_paired_comparison_matches_hand_computed_t_interval():
    ref = np.zeros(5)
    arm = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # mean 3, sd sqrt(2.5)=1.5811, se 0.70711, t_{0.975,4}=2.7764 -> half-width 1.9632
    res = paired_comparison(arm, ref)
    assert res.mean_diff == pytest.approx(3.0)
    assert res.ci_low == pytest.approx(1.0368, abs=1e-3)
    assert res.ci_high == pytest.approx(4.9632, abs=1e-3)
    assert (res.wins, res.ties, res.losses) == (5, 0, 0)
    assert res.p_sign == pytest.approx(2 * 0.5 ** 5)        # exact two-sided sign test
    assert res.p_wilcoxon == pytest.approx(0.0625)          # exact: all 5 ranks positive


def test_eight_of_ten_wins_is_not_significant():
    # The fusion doc's evidence: 8 wins, 2 losses. Two-sided exact sign test:
    # 2 * (C(10,0)+C(10,1)+C(10,2)) / 2**10 = 2*56/1024 = 0.109375.
    d = np.array([1, 1, 1, 1, 1, 1, 1, 1, -1, -1], dtype=float)
    res = paired_comparison(d, np.zeros(10))
    assert res.p_sign == pytest.approx(0.109375)
    assert res.p_sign > 0.05


def test_ties_are_not_counted_as_losses():
    d = np.array([0.1] * 8 + [0.0, 0.0])
    res = paired_comparison(d, np.zeros(10))
    assert (res.wins, res.ties, res.losses) == (8, 2, 0)
    assert res.p_sign == pytest.approx(2 * 0.5 ** 8)


def test_paired_comparison_refuses_mismatched_or_too_few_seeds():
    with pytest.raises(ValueError, match="same length"):
        paired_comparison([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="at least 2"):
        paired_comparison([1.0, np.nan], [0.0, 0.0])


def test_holm_adjustment_matches_hand_calculation():
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    out = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert out == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert np.isnan(holm_adjust([np.nan, 0.5])[0])


def test_compare_family_adjusts_across_arms():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=12)
    seeds = {"ref": ref, "same": ref + rng.normal(0, 1e-3, 12), "better": ref + 1.0 + rng.normal(0, 0.1, 12)}
    fam = compare_family(seeds, "ref")
    assert fam["better"].ci_excludes_zero and fam["better"].p_holm < 0.01
    assert fam["better"].p_holm >= fam["better"].p_wilcoxon     # adjustment never lowers p
    assert not fam["same"].ci_excludes_zero or abs(fam["same"].mean_diff) < 1e-2
    with pytest.raises(KeyError):
        compare_family(seeds, "missing")


def test_chance_recall_agrees_with_simulated_random_queues():
    n_entities, k = 2000, 100
    anomalous = np.arange(37)                       # any anomaly set size
    rng = np.random.default_rng(1)
    sims = [np.isin(anomalous, rng.choice(n_entities, k, replace=False)).mean() for _ in range(4000)]
    assert chance_recall(k, n_entities) == pytest.approx(0.05)
    assert np.mean(sims) == pytest.approx(0.05, abs=0.003)
    with pytest.raises(ValueError):
        chance_recall(10, 0)


def test_exceedance_false_alarm_rate_matches_binomial_hand_values():
    # n=20, p=0.05, alarm when share > 0.15, i.e. X >= 4.
    # P(X<=3) = .35849 + .37735 + .18868 + .05958 = .98410 -> 0.0159
    assert exceedance_false_alarm_rate(20) == pytest.approx(0.0159, abs=5e-4)
    # Design effect 3 (each entity in 3 OOT months): n_eff=6, alarm when X >= 1.
    assert exceedance_false_alarm_rate(20, design_effect=3) == pytest.approx(1 - 0.95 ** 6, abs=1e-9)
    assert exceedance_false_alarm_rate(6000) < 1e-12


def test_exceedance_alarm_cut_approaches_the_nominal_share_for_large_samples():
    big = exceedance_alarm_cut(1_000_000, false_alarm=0.001)
    small = exceedance_alarm_cut(50, false_alarm=0.001)
    assert 0.05 < big < 0.052
    assert small > 0.15                       # with 50 rows, 15% fires too easily
    assert exceedance_false_alarm_rate(50, alarm_share=small - 1e-9) <= 0.001 + 1e-12


def test_robust_z_max_hand_value_and_fit_rows_only():
    col = np.array([0.0, 1.0, 2.0, 3.0, 4.0])      # median 2, MAD 1 -> scale 1.4826
    X = np.column_stack([np.r_[col, 2 + 1.4826 * 10], np.zeros(6)])
    fit = np.r_[np.ones(5, bool), False]
    z = robust_z_max(X, fit)
    assert z[-1] == pytest.approx(10.0)
    assert z.argmax() == 5
    # A huge value in a NON-fit row must not change the scale of the others.
    assert z[:5] == pytest.approx(np.abs(col - 2) / 1.4826)


def test_ecod_puts_the_planted_outlier_first_and_is_affine_invariant():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 4))
    X[17, 2] = 9.0
    fit = np.ones(500, bool)
    s = ecod_scores(X, fit)
    assert s.argmax() == 17
    # ECDF ranks and skewness sign are unchanged by a positive affine map.
    assert ecod_scores(3.0 * X + 7.0, fit) == pytest.approx(s)
    with pytest.raises(ValueError, match="non-finite"):
        ecod_scores(np.full((5, 2), np.nan), np.ones(5, bool))


def test_collective_anomalies_can_land_outside_the_first_periods(tmp_path):
    """STAT-002: before the fix every collective group fell in periods 1..n_groups."""
    from src.data.synthetic import generate_synthetic_panel

    logging.disable(logging.INFO)
    try:
        seen = set()
        for seed in range(1, 16):
            res = generate_synthetic_panel(n_individuals=300, n_periods=16, seed=seed,
                                           out_path=str(tmp_path / f"d{seed}.csv"),
                                           ground_truth_path=str(tmp_path / f"g{seed}.parquet"))
            gt = pd.read_parquet(res.ground_truth_path)
            periods = sorted(gt["period"].unique())
            idx = {p: i for i, p in enumerate(periods)}
            seen |= {idx[p] for p in gt.loc[gt["anomaly_type"] == "collective", "period"].unique()}
    finally:
        logging.disable(logging.NOTSET)
    # Legacy behaviour: the first n_groups periods every time; at this size one
    # group per panel, so seen == {1}. Fixed: groups spread over periods 1..15.
    assert len(seen) >= 6 and max(seen) > 5
    assert seen & {13, 14, 15}, "no collective group ever reached the last three (OOT) months"


# --- STAT-004: drift alarm with a stated null --------------------------------

def _alarm(s_val, s_oot, design_effect=1.0):
    from main import _fusion_drift_alarm
    from src.models.fusion import fuse_detectors

    rng = np.random.default_rng(11)
    ref = np.r_[np.ones(len(s_val), bool), np.zeros(len(s_oot), bool)]
    other = rng.normal(0, 1, len(ref))
    _, scorer = fuse_detectors("mean", {"iforest": other, "vae": np.r_[s_val, s_oot]}, ref, {}, {}, {})
    verdicts: dict = {}
    _fusion_drift_alarm(scorer, ~ref, logging.getLogger("t"), design_effect=design_effect, verdicts_out=verdicts)
    return verdicts


def test_wilson_interval_hand_value():
    from src.evaluation.exceedance_alarm import wilson_interval

    # 10/100 at 95%: textbook Wilson interval (0.0552, 0.1744).
    lo, hi = wilson_interval(0.10, 100, 0.95)
    assert lo == pytest.approx(0.0552, abs=5e-4)
    assert hi == pytest.approx(0.1744, abs=5e-4)


def test_alarm_catches_a_moderate_shift_the_fixed_15_percent_rule_missed():
    # val N(0,1), OOT N(0.5,1): P(Z > 1.645 - 0.5) = P(Z > 1.145) = 0.126 by the
    # normal table, i.e. 2.5x the expected alert volume -- under the old 15% cut.
    rng = np.random.default_rng(5)
    v = _alarm(rng.normal(0, 1, 6000), rng.normal(0.5, 1, 6000))
    assert v["vae"]["share"] == pytest.approx(0.126, abs=0.012)
    assert v["vae"]["share"] < 0.15                      # old rule: silent
    assert v["vae"]["status"] == "high"                  # new rule: alarm
    assert v["iforest"]["status"] == "ok"


def test_alarm_flags_a_detector_whose_oot_scores_collapsed():
    rng = np.random.default_rng(6)
    s_val = rng.normal(0, 1, 3000)
    v = _alarm(s_val, np.full(3000, np.median(s_val)))   # constant OOT: nothing above P95
    assert v["vae"]["share"] == 0.0
    assert v["vae"]["status"] == "low"


def test_alarm_stays_quiet_without_drift_and_abstains_on_tiny_blocks():
    rng = np.random.default_rng(8)
    quiet = _alarm(rng.normal(0, 1, 6000), rng.normal(0, 1, 6000), design_effect=3)
    assert {d["status"] for d in quiet.values()} == {"ok"}
    tiny = _alarm(rng.normal(0, 1, 3000), rng.normal(0, 1, 60), design_effect=3)  # 20 effective rows
    assert {d["status"] for d in tiny.values()} == {"insufficient"}


def test_alarm_false_alarm_rate_under_no_drift_is_near_its_nominal_level():
    from src.evaluation.exceedance_alarm import exceedance_verdict

    # Independent oracle: simulate the binomial null directly.
    rng = np.random.default_rng(9)
    n = 500
    shares = rng.binomial(n, 0.05, 20000) / n
    fired = np.mean([exceedance_verdict(s, n).status != "ok" for s in shares])
    assert fired < 0.005


# --- STAT-006: a nonlinear transform before the forest changes what it can see ---

def test_isolation_forest_is_invariant_to_per_column_affine_scaling():
    """Robust and standard scaling give the forest identical scores (theory: split
    points are drawn uniformly between the node's min and max, and an increasing
    affine map preserves where every value sits in that interval)."""
    from sklearn.ensemble import IsolationForest

    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(1500, 4))
    a = IsolationForest(random_state=0).fit(X).score_samples(X)
    b = IsolationForest(random_state=0).fit(X * [3.0, 0.5, 10.0, 2.0] + [7.0, -1.0, 0.0, 4.0]).score_samples(
        X * [3.0, 0.5, 10.0, 2.0] + [7.0, -1.0, 0.0, 4.0])
    assert a == pytest.approx(b, rel=1e-9, abs=1e-12)


def test_yeo_johnson_shrinks_the_gap_that_isolates_a_planted_extreme():
    """On a right-skewed column, a value 20x the bulk's maximum sits far outside
    the bulk on the raw scale (gap/range ~ 0.95) and much closer after Yeo-Johnson,
    so a uniform random split lands in the gap far less often."""
    from sklearn.preprocessing import PowerTransformer

    rng = np.random.default_rng(1)
    bulk = rng.lognormal(mean=8, sigma=1, size=5000)
    col = np.r_[bulk, 20 * bulk.max()]
    yj = PowerTransformer(method="yeo-johnson").fit(bulk[:, None]).transform(col[:, None]).ravel()

    def gap_share(v):
        return (v[-1] - v[:-1].max()) / (v.max() - v.min())

    assert gap_share(col) == pytest.approx(19 / 20, abs=0.01)   # (20m - m) / (20m - ~0)
    assert gap_share(yj) < 0.5 * gap_share(col)
