"""Score fusion (src/models/fusion.py) and its pipeline wiring in main.py.

Answers are known by construction: which rows each model ranks highest, what
share of a reference lies below a value, which model drove a row.
"""
import logging

import numpy as np
import pytest

from src.models.fusion import (
    FusionError,
    ScoreCalibrator,
    fuse_detectors,
    fuse_scores,
    round_robin_order,
)


def _ref(n=1000, seed=0):
    return np.random.default_rng(seed).normal(0.0, 1.0, n)


def test_calibrated_probability_matches_the_reference_share_below():
    ref = np.arange(1, 1001, dtype=float)                 # 1..1000
    cal = ScoreCalibrator.fit({"a": ref, "b": ref})
    p = cal.transform({"a": np.array([250.5, 750.5]), "b": np.array([1.0, 1000.0])})
    assert p["a"] == pytest.approx([250.5 / 1001, 750.5 / 1001], abs=1e-9)   # 250 of 1000 below 250.5
    assert 0.0 < p["b"][0] < p["b"][1] < 1.0


def test_scores_beyond_the_reference_stay_ordered_and_below_one():
    ref = _ref()
    cal = ScoreCalibrator.fit({"a": ref, "b": ref})
    far = np.array([ref.max() + 0.1, ref.max() + 1.0, ref.max() + 10.0])
    p = cal.transform({"a": far, "b": far})["a"]
    assert np.all(np.diff(p) > 0) and np.all(p < 1.0) and np.all(p > 1000 / 1001)
    low = cal.transform({"a": np.array([ref.min() - 5.0]), "b": np.array([0.0])})["a"]
    assert 0.0 < low[0] < 1 / 1001


def test_calibration_makes_different_scales_comparable():
    """A model with scores x1000 must not dominate the fused ranking."""
    rng = np.random.default_rng(1)
    a_ref, b_ref = rng.normal(0, 1, 2000), rng.normal(0, 1000, 2000)
    cal = ScoreCalibrator.fit({"a": a_ref, "b": b_ref})
    # row 0: extreme on a only; row 1: extreme on b only (same tail position)
    p = cal.transform({"a": np.array([3.0, 0.0]), "b": np.array([0.0, 3000.0])})
    fused = fuse_scores(p, "mean")
    assert fused[0] == pytest.approx(fused[1], abs=0.01)


def test_rules_order_rows_as_their_definitions_require():
    p = {"a": np.array([0.99, 0.90, 0.50]), "b": np.array([0.50, 0.90, 0.50])}
    mean, mx, fisher = (fuse_scores(p, r) for r in ("mean", "max", "fisher"))
    assert mean[1] > mean[0]                 # agreement beats one extreme model under the mean
    assert mx[0] > mx[1]                     # under the max one extreme model is enough
    assert fisher[0] > fisher[2] and fisher[1] > fisher[2]
    with pytest.raises(FusionError, match="unknown fusion rule"):
        fuse_scores(p, "median")


def test_calibrator_refuses_small_or_non_finite_inputs():
    with pytest.raises(FusionError, match=r"\[a\].*need >= 50"):
        ScoreCalibrator.fit({"a": np.arange(10.0), "b": _ref()})
    cal = ScoreCalibrator.fit({"a": _ref(), "b": _ref()})
    with pytest.raises(FusionError, match="non-finite"):
        cal.transform({"a": np.array([0.0, np.nan]), "b": np.zeros(2)})
    with pytest.raises(FusionError, match="no calibration"):
        cal.transform({"c": np.zeros(2)})


def test_fuse_detectors_uses_only_reference_rows_and_names_the_driver():
    rng = np.random.default_rng(2)
    n = 400
    s_if, s_vae = rng.normal(0, 1, n), rng.normal(0, 1, n)
    ref = np.zeros(n, dtype=bool)
    ref[:200] = True
    s_if[300], s_vae[301] = 8.0, 8.0                       # two outside-reference rows, one per model
    fused, scorer = fuse_detectors("mean", {"iforest": s_if, "vae": s_vae}, ref,
                                   detectors={"iforest": None, "vae": None},
                                   matrices={"iforest": None, "vae": None},
                                   feature_names={"iforest": [], "vae": []})
    assert scorer.calibrator.summary()["iforest"]["n_reference"] == 200
    assert scorer.driver()[300] == "iforest" and scorer.driver()[301] == "vae"
    # Changing non-reference rows cannot move the scale.
    s_if2 = s_if.copy()
    s_if2[250:] += 100.0
    _, scorer2 = fuse_detectors("mean", {"iforest": s_if2, "vae": s_vae}, ref, {}, {}, {})
    assert scorer2.calibrator.summary() == scorer.calibrator.summary()
    with pytest.raises(FusionError, match="empty reference"):
        fuse_detectors("mean", {"iforest": s_if, "vae": s_vae}, np.zeros(n, bool), {}, {}, {})


def test_round_robin_alternates_and_drops_repeats():
    assert round_robin_order(["a", "b", "c"], ["b", "d"]) == ["a", "b", "d", "c"]


# --------------------------------------------------------------------------- #
# Pipeline wiring                                                             #
# --------------------------------------------------------------------------- #
def test_default_config_ships_the_fused_queue_and_stacking_turns_it_off():
    from main import PipelineConfig

    assert PipelineConfig().deliverable_models == ("fusion",)
    stacked = PipelineConfig(stack_iforest_into_vae=True)
    assert stacked.score_fusion is False and stacked.deliverable_models == ("vae",)
    parallel = PipelineConfig(score_fusion=False)
    assert parallel.deliverable_models == ("iforest", "vae")
    with pytest.raises(ValueError, match="mutually exclusive"):
        PipelineConfig(stack_iforest_into_vae=True, score_fusion=True)
    with pytest.raises(ValueError, match="fusion-rule"):
        PipelineConfig(fusion_rule="median")


def test_cli_flags_reach_the_config():
    from main import build_arg_parser, config_from_args

    cfg = config_from_args(build_arg_parser().parse_args(["--quick", "--fusion-rule", "fisher"]))
    assert cfg.score_fusion is True and cfg.fusion_rule == "fisher"
    cfg = config_from_args(build_arg_parser().parse_args(["--quick", "--stack-iforest-into-vae"]))
    assert cfg.score_fusion is False and cfg.deliverable_models == ("vae",)


def test_skipped_detector_log_names_the_queue_that_replaces_it():
    from main import PipelineConfig, _no_deliverable_reason

    assert "oot_p95_fusion.xlsx" in _no_deliverable_reason(PipelineConfig())
    assert "stacked matrix" in _no_deliverable_reason(PipelineConfig(stack_iforest_into_vae=True))


def test_vae_input_is_standardised_on_train_rows_only():
    from main import PipelineConfig, _standardise_vae_input

    rng = np.random.default_rng(3)
    X = rng.normal(5.0, 3.0, size=(200, 4)).astype(np.float32)
    train = np.zeros(200, dtype=bool)
    train[:100] = True
    X_future = X.copy()
    X_future[100:] *= 50.0                                   # a shock outside train
    out1, sc1 = _standardise_vae_input(PipelineConfig(), X, train, None, logging.getLogger("t"))
    out2, _ = _standardise_vae_input(PipelineConfig(), X_future, train, None, logging.getLogger("t"))
    np.testing.assert_allclose(out1[:100], out2[:100], rtol=1e-5)          # train rows unaffected by the future
    assert abs(out1[:100].mean()) < 1e-5 and out1[:100].std() == pytest.approx(1.0, rel=1e-3)
    same, none = _standardise_vae_input(PipelineConfig(stack_iforest_into_vae=True), X, train, None,
                                        logging.getLogger("t"))
    assert none is None and same is X                         # stacking already standardises its own matrix


def test_sensitivity_rescales_perturbed_rows_like_training():
    from sklearn.preprocessing import StandardScaler

    from src.evaluation.sensitivity import _stacked_matrix

    X = np.arange(20.0).reshape(10, 2)
    scaler = StandardScaler().fit(X)
    np.testing.assert_allclose(_stacked_matrix(X, None, {"input_scaler": scaler}), scaler.transform(X))
    assert _stacked_matrix(X, None, None) is X
