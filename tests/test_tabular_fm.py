"""Opt-in tabular foundation-model challengers (src/models/tabular_fm.py, tools/foundation_model_benchmark.py).

The TabPFN-OD scoring rule is checked with a linear regressor on data whose answer
is known by construction; the real TabPFN path runs only when a local v2 checkpoint
is configured (MV_TABPFN_MODEL_PATH) and is skipped otherwise.
"""
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

from src.models import tabular_fm
from src.models.tabular_fm import FeatureWisePredictionDetector, probe_backend, weights_licence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import foundation_model_benchmark as fmb  # noqa: E402


def _dependency_case(n=2000, n_bad=40, seed=0):
    """x2 = x0 + x1 for normal rows; planted rows give x2 the wrong sign with every value inside its normal range."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    X[:, 2] = X[:, 0] + X[:, 1] + 0.05 * rng.normal(size=n)
    y = np.zeros(n, int)
    y[:n_bad] = 1
    X[:n_bad, :2] = rng.uniform(0.7, 1.5, size=(n_bad, 2))   # ordinary values, sum in [1.4, 3]
    X[:n_bad, 2] = -(X[:n_bad, 0] + X[:n_bad, 1])            # within x2's range, wrong sign
    return X, y


def test_feature_wise_rule_finds_dependency_anomalies_that_a_marginal_detector_misses():
    X, y = _dependency_case()
    ref = X[y == 0][:1000]
    s = FeatureWisePredictionDetector(LinearRegression, max_context=1000).fit(ref).score_samples(X)
    assert roc_auc_score(y, s) > 0.99                     # broken joint structure is found
    mask = np.zeros(len(X), bool)
    mask[np.flatnonzero(y == 0)[:1000]] = True
    marginal = fmb.robust_z_max(X, mask)
    assert roc_auc_score(y, marginal) < 0.75              # marginals alone cannot see it


def test_errors_are_scaled_per_feature_so_units_do_not_dominate():
    X, y = _dependency_case(seed=1)
    X_big = X.copy()
    X_big[:, 2] *= 1e6                                    # same data, one feature in micro-units
    det_a = FeatureWisePredictionDetector(LinearRegression).fit(X[y == 0])
    det_b = FeatureWisePredictionDetector(LinearRegression).fit(X_big[y == 0])
    np.testing.assert_allclose(det_a.score_samples(X), det_b.score_samples(X_big), rtol=1e-4)


class _Recorder:
    sizes: list = []

    def fit(self, X, y):
        _Recorder.sizes.append(X.shape)
        self.mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean)


def test_context_and_target_budgets_are_respected_and_seeded():
    X = np.random.default_rng(2).normal(size=(5000, 30))
    _Recorder.sizes = []
    a = FeatureWisePredictionDetector(_Recorder, max_context=200, max_targets=7, random_state=3).fit(X)
    assert _Recorder.sizes == [(200, 29)] * 7
    b = FeatureWisePredictionDetector(_Recorder, max_context=200, max_targets=7, random_state=3).fit(X)
    c = FeatureWisePredictionDetector(_Recorder, max_context=200, max_targets=7, random_state=4).fit(X)
    assert np.array_equal(a.targets_, b.targets_) and np.array_equal(a.context_rows_, b.context_rows_)
    assert not np.array_equal(a.context_rows_, c.context_rows_)


def test_constant_feature_gives_finite_scores_and_bad_input_stops():
    X = np.random.default_rng(3).normal(size=(300, 4))
    X[:, 1] = 7.0
    det = FeatureWisePredictionDetector(LinearRegression).fit(X)
    assert np.isfinite(det.score_samples(X)).all()
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        det.score_samples(bad)
    with pytest.raises(ValueError, match="fitted on 4 features"):
        det.score_samples(X[:, :3])
    with pytest.raises(RuntimeError, match="call fit"):
        FeatureWisePredictionDetector(LinearRegression).score_samples(X)


@pytest.mark.parametrize("name, licence", [
    ("tabpfn-v2-regressor.ckpt", "apache-2.0+attribution"),
    ("tabpfn-v2.5-regressor-v2.5_default.ckpt", "non-commercial"),
    ("tabpfn-v3.5-20260909.safetensors", "non-commercial"),
    ("my_model.ckpt", "unknown"),
])
def test_licence_is_read_from_the_official_file_name(name, licence):
    assert weights_licence(f"/models/{name}") == licence


def test_probe_never_touches_the_network_and_names_each_blocker(tmp_path, monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("probe opened a network connection")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(tabular_fm.importlib.util, "find_spec", lambda name: object())   # package "installed"
    missing = probe_backend("tabpfn_od", str(tmp_path / "absent.ckpt"))
    assert not missing.ready and "never downloads" in missing.reason
    nc = tmp_path / "tabpfn-v2.5-regressor-v2.5_default.ckpt"
    nc.write_bytes(b"x")
    assert not probe_backend("tabpfn_od", str(nc)).ready
    assert probe_backend("tabpfn_od", str(nc), allow_noncommercial=True).ready
    ok = tmp_path / "tabpfn-v2-regressor.ckpt"
    ok.write_bytes(b"x")
    assert probe_backend("tabpfn_od", str(ok)).licence == "apache-2.0+attribution"
    assert not probe_backend("outformer").ready


def test_probe_reports_a_missing_package(monkeypatch, tmp_path):
    monkeypatch.setattr(tabular_fm.importlib.util, "find_spec", lambda name: None)
    status = probe_backend("tabpfn_od", str(tmp_path / "tabpfn-v2-regressor.ckpt"))
    assert not status.ready and "not installed" in status.reason
    with pytest.raises(ValueError, match="unknown backend"):
        probe_backend("gpt")


def test_family_tests_holm_adjust_over_every_challenger_reference_pair():
    rng = np.random.default_rng(4)
    base = rng.uniform(0.2, 0.6, 11)
    units = {r: {"pr_auc": list(base + rng.normal(0, 0.01, 11))} for r in fmb.REFERENCES}
    units["tabpfn_od"] = {"pr_auc": list(base + 0.10)}    # wins on all 11 datasets by construction
    out = fmb.family_tests(units, ["tabpfn_od"], "pr_auc")
    assert set(out) == {f"tabpfn_od vs {r}" for r in fmb.REFERENCES}
    for c in out.values():
        assert c["family_size"] == 4 and (c["wins"], c["losses"]) == (11, 0)
        assert c["ci_low"] > 0.07 and c["ci_high"] < 0.13
        assert c["p_holm"] >= c["p_wilcoxon"]
    smallest = min(out.values(), key=lambda c: c["p_wilcoxon"])
    assert smallest["p_holm"] == pytest.approx(4 * smallest["p_wilcoxon"])


def test_per_dataset_averages_seeds_before_pairing():
    runs = [{"dataset": d, "arms": {"a": {"pr_auc": v}}} for d, v in
            [("x", 0.2), ("x", 0.4), ("y", 0.9), ("y", 0.7)]]
    assert fmb.per_dataset(runs, ("pr_auc",)) == {"a": {"pr_auc": [pytest.approx(0.3), pytest.approx(0.8)]}}


def test_benchmark_without_a_challenger_runs_classical_arms_and_reads_no_decision(tmp_path, monkeypatch):
    monkeypatch.delenv("MV_TABPFN_MODEL_PATH", raising=False)

    def fake_runner(opts, factories):
        assert factories == {}
        return {"mean": {}, "paired_tests": {}}
    out = fmb.main(["panel", "--seed-start", "711", "--seeds", "1", "--out", str(tmp_path)], runner=fake_runner)
    assert out["challengers"] == [] and "no decision read" in out["note"]
    assert {b["backend"]: b["ready"] for b in out["backends"]} == {"tabpfn_od": False, "outformer": False}
    with pytest.raises(SystemExit) as stop:
        fmb.main(["panel", "--seed-start", "711", "--require-challenger", "--out", str(tmp_path)], runner=fake_runner)
    assert stop.value.code == 2


def test_classical_arms_score_only_the_requested_rows_and_rank_a_far_point_first():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 4))
    X[-1] = 8.0
    fit, score = np.arange(300), np.arange(300, 400)
    arms = fmb.classical_arms(X, fit, score, seed=0)
    assert set(arms) == {"iforest", "ecod", "knn", "lof", "robust_z_max"}
    for name, s in arms.items():
        assert s.shape == (100,) and int(np.argmax(s)) == 99, name


TABPFN_PATH = os.environ.get("MV_TABPFN_MODEL_PATH")


@pytest.mark.skipif(not (TABPFN_PATH and os.path.isfile(TABPFN_PATH)),
                    reason="no local TabPFN v2 checkpoint (set MV_TABPFN_MODEL_PATH)")
def test_real_tabpfn_od_runs_offline_and_finds_dependency_anomalies(monkeypatch):
    pytest.importorskip("tabpfn")

    def refuse(*_a, **_k):
        raise AssertionError("TabPFN opened a network connection")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    X, y = _dependency_case(n=600, n_bad=20, seed=6)
    factory = tabular_fm.tabpfn_regressor_factory(TABPFN_PATH, n_estimators=1)
    s = FeatureWisePredictionDetector(factory, max_context=300).fit(X[y == 0][:300]).score_samples(X)
    assert roc_auc_score(y, s) > 0.9


def test_test_row_cap_keeps_prevalence_and_leaves_small_sets_alone():
    y = np.r_[np.ones(80, int), np.zeros(7920, int)]                 # 1% anomalies, 8,000 rows
    idx = np.arange(8000)
    kept = fmb.cap_rows(idx, y, 4000, seed=1)
    assert len(kept) == 4000 and len(np.unique(kept)) == 4000
    assert y[kept].sum() == 40                                       # stratified: exactly half the anomalies
    assert np.array_equal(fmb.cap_rows(idx[:500], y, 4000, seed=1), idx[:500])
    assert np.array_equal(fmb.cap_rows(idx, y, None, seed=1), idx)
