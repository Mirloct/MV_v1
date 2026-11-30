"""ECOD matches its definition; the VAE-vs-ECOD comparison says only what the run supports.

Data sources / inputs: hand-built matrices with known answers; no real data.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — ECOD challenger and per-run comparison.
"""
import numpy as np
import pytest

from src.evaluation.detector_comparison import compare_detectors, recommend, to_markdown
from src.models.ecod import ECODDetector


def test_ecod_score_equals_hand_computed_tail_sum():
    # Train column 0 = 1..9 (skew 0 -> right tail), column 1 = 0..8 (skew 0).
    train = np.column_stack([np.arange(1, 10), np.arange(0, 9)]).astype(float)
    det = ECODDetector().fit(train)
    x = np.array([[9.0, 0.0]])
    # left counts (<=): 9 and 1; right counts (>=): 1 and 9; n = 9, smoothing (c+1)/(n+1).
    left = -np.log(10 / 10) - np.log(2 / 10)
    right = -np.log(2 / 10) - np.log(10 / 10)
    assert det.score_samples(x)[0] == pytest.approx(max(left, right, right))


def test_beyond_range_value_stays_finite_and_is_named_by_the_explanation():
    rng = np.random.default_rng(1)
    det = ECODDetector().fit(rng.normal(size=(500, 5)))
    test = rng.normal(size=(200, 5))
    test[17, 3] = 25.0                    # far beyond the training range
    terms = det.column_tail_scores(test)
    assert np.isfinite(det.score_samples(test)).all()
    assert int(np.argmax(terms[17])) == 3                       # the explanation names column 3
    assert terms[17, 3] == pytest.approx(-np.log(1 / 501))      # most extreme possible tail
    # Documented limit (not asserted as a virtue): ECOD SUMS column tails, so a row that is
    # moderately unusual on several columns can outrank this single-column extreme.


def test_tail_probabilities_are_invariant_to_increasing_transforms():
    # Only the skew-based side choice (O_auto) depends on scale; the two tails do not.
    rng = np.random.default_rng(2)
    train, test = rng.lognormal(size=(300, 4)), rng.lognormal(size=(50, 4))
    a = ECODDetector().fit(train)._tails(test)
    b = ECODDetector().fit(np.log(train))._tails(np.log(test))
    for left_or_right in (0, 1):
        np.testing.assert_allclose(a[left_or_right], b[left_or_right])


def test_ecod_refuses_non_finite_and_wrong_width():
    with pytest.raises(ValueError, match="NaN/inf"):
        ECODDetector().fit(np.array([[1.0], [np.nan]]))
    det = ECODDetector().fit(np.ones((3, 2)))
    with pytest.raises(ValueError, match="fitted on 2 columns"):
        det.score_samples(np.ones((1, 3)))


def _panel(n_ent=200, periods=6, seed=0):
    rng = np.random.default_rng(seed)
    ents = np.repeat(np.arange(n_ent), periods)
    period = np.tile(np.arange(periods), n_ent)
    val, oot = period == 3, period >= 4
    positives = np.isin(ents, np.arange(10)) & oot           # 10 anomalous entities in OOT
    return ents, val, oot, positives, rng


def test_comparison_prefers_the_detector_that_ranks_the_labelled_entities():
    ents, val, oot, y, rng = _panel()
    good = rng.normal(size=len(ents)) + 6 * y            # separates positives
    noise = rng.normal(size=len(ents))                   # chance
    result = compare_detectors({"iforest": noise, "vae": noise, "ecod": good}, val, oot, ents, y)
    rows = {r["detector"]: r for r in result["detectors"]}
    assert rows["ecod"]["oot_p95_entity_recall"] == pytest.approx(1.0)   # 10 positives, 10-entity queue
    assert result["paired_pr_auc"]["ci95"][1] < 0
    assert result["recommendation"]["choice"] == "ecod"
    assert result["recommendation"]["basis"] == "this run's labels"


def test_comparison_picks_the_vae_when_the_vae_is_the_one_that_works():
    ents, val, oot, y, rng = _panel(seed=4)
    good, noise = rng.normal(size=len(ents)) + 6 * y, rng.normal(size=len(ents))
    result = compare_detectors({"iforest": noise, "vae": good, "ecod": noise}, val, oot, ents, y)
    assert result["recommendation"]["choice"] == "vae"


def test_without_labels_it_says_it_cannot_measure_quality():
    ents, val, oot, _, rng = _panel(seed=5)
    s = rng.normal(size=len(ents))
    result = compare_detectors({"iforest": s, "vae": s, "ecod": -s}, val, oot, ents, None)
    assert result["labels_available"] is False
    assert "oot_entity_pr_auc" not in result["detectors"][0]
    assert result["recommendation"]["basis"].startswith("offline evidence")
    assert "No labels in this run" in to_markdown(result)
    pair = {a["pair"]: a for a in result["agreement"]}["vae~ecod"]
    assert pair["oot_row_spearman"] == pytest.approx(-1.0)


def test_drift_share_is_measured_against_the_validation_p95():
    ents, val, oot, _, rng = _panel(seed=6)
    s = rng.normal(size=len(ents))
    shifted = s + 10 * oot                               # every OOT row beyond val P95
    rows = compare_detectors({"iforest": s, "vae": shifted, "ecod": s}, val, oot, ents)["detectors"]
    assert {r["detector"]: r for r in rows}["vae"]["oot_share_above_val_p95"] == pytest.approx(1.0)


def test_tie_is_reported_as_a_preference_not_a_measurement():
    rec = recommend({"paired_pr_auc": {"ci95": [-0.05, 0.04]}})
    assert rec["choice"] == "ecod" and "preference" in rec["why"]
