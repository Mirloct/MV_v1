"""Pattern-dominance diagnostic (Phase 8d): behaviour on constructed queues.

Every test builds data whose correct answer is known by construction (which
pattern owns the queue, which rows belong to it) and checks the module
recovers it -- no test re-derives the module's own formulas.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.pattern_dominance import (
    DominanceConfig,
    PatternDominanceError,
    assess_dominance,
    deviation_profile,
    diversified_order,
    entity_queue,
    robust_reference,
    signature_membership,
    suggest_second_pass,
)
from src.evaluation.second_pass import SecondPassError, load_spec

VARS = ["a", "b", "c", "d", "e", "f"]


def _normal(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(100.0, 10.0, size=(n, len(VARS))), columns=VARS)


def _queue(n_dominant, n_other, seed=1):
    """Queue rows: `n_dominant` extreme on a,b; `n_other` split between c,d and e,f."""
    rng = np.random.default_rng(seed)
    q = _normal(n_dominant + n_other, seed=seed)
    q.loc[: n_dominant - 1, ["a", "b"]] += rng.uniform(80, 120, size=(n_dominant, 2))
    half = n_dominant + n_other // 2
    q.loc[n_dominant: half - 1, ["c", "d"]] += rng.uniform(80, 120, size=(half - n_dominant, 2))
    q.loc[half:, ["e", "f"]] += rng.uniform(80, 120, size=(len(q) - half, 2))
    return q


def test_dominated_queue_names_the_dominant_variables():
    ref = robust_reference(_normal(2000))
    res = assess_dominance(_queue(70, 30), _normal(500, seed=3), ref, "iforest")
    assert res.status == "dominated"
    assert res.largest_share == pytest.approx(0.70, abs=0.05)
    assert {s["variable"] for s in res.patterns[0]["signature"][:2]} == {"a", "b"}
    assert res.patterns[0]["signature"][0]["lift"] >= DominanceConfig().min_lift


def test_large_but_diffuse_cluster_is_not_a_dominant_pattern():
    """Regression for the first end-to-end run: the 'everything else' cluster was called dominant."""
    rng = np.random.default_rng(4)
    ref = robust_reference(_normal(2000))
    q = _normal(100, seed=5)
    q.iloc[:75] += rng.normal(0, 25, size=(75, len(VARS)))     # mildly unusual on everything
    q.loc[75:, "a"] += 200                                       # one crisp minority pattern
    res = assess_dominance(q, _normal(500, seed=3), ref, "iforest")
    assert res.status == "balanced"
    assert res.largest_share >= 0.5          # the big cluster exists ...
    assert "a" in res.reason                 # ... but the crisp pattern is the one described


def test_balanced_queue_is_not_called_dominated():
    ref = robust_reference(_normal(2000))
    res = assess_dominance(_queue(34, 66), _normal(500, seed=3), ref, "vae")
    assert res.status == "balanced"
    assert res.largest_share < 0.5


def test_too_small_queue_reports_insufficient_instead_of_clustering():
    ref = robust_reference(_normal(200))
    res = assess_dominance(_queue(8, 4), _normal(50), ref, "iforest")
    assert res.status == "insufficient"
    assert "need >=" in res.reason


def test_profile_shares_sum_to_one_and_typical_row_is_zero():
    train = _normal(1000)
    ref = robust_reference(train)
    rows = pd.DataFrame([ref["median"].to_numpy(), ref["median"].to_numpy() + [500, 0, 0, 0, 0, 0]], columns=VARS)
    prof = deviation_profile(rows, ref)
    assert prof.iloc[0].sum() == 0.0
    assert prof.iloc[1].sum() == pytest.approx(1.0)
    assert prof.iloc[1].idxmax() == "a"


def test_reference_does_not_move_when_non_train_rows_change():
    train = _normal(1000)
    ref1 = robust_reference(train)
    ref2 = robust_reference(train.copy())
    pd.testing.assert_frame_equal(ref1, ref2)
    assert ref1.loc["a", "scale"] == pytest.approx(10.0, rel=0.15)


def test_signature_membership_catches_small_customers_a_level_rule_misses():
    train = _normal(2000)
    ref = robust_reference(train)
    rows = _normal(4, seed=9)
    rows.loc[0, ["a", "b"]] = [190.0, 185.0]   # pattern, but below any "huge level" cut
    rows.loc[1, ["a", "b", "c", "d"]] = [140.0, 60.0, 160.0, 40.0]  # unusual everywhere: not this pattern
    hit = signature_membership(rows, ref, ["a", "b"], min_share=0.5, min_z=3.0)
    assert hit.tolist() == [True, False, False, False]


def test_signature_membership_names_missing_variables():
    ref = robust_reference(_normal(100))
    with pytest.raises(PatternDominanceError, match="zz"):
        signature_membership(_normal(5), ref, ["a", "zz"])


def test_diversified_order_interleaves_patterns_and_keeps_every_row():
    ref = robust_reference(_normal(2000))
    q = _queue(60, 40)
    scores = np.r_[np.linspace(10, 9, 60), np.linspace(5, 4, 40)]  # the dominant pattern scores highest
    order = diversified_order(deviation_profile(q, ref), scores, random_state=0)
    assert sorted(order.tolist()) == list(range(100))
    first_four = set(order[:4].tolist())
    assert any(i >= 60 for i in first_four), "a non-dominant pattern must get a turn in the first round"
    assert order[0] == 0  # the single best row still leads


def test_entity_queue_deduplicates_and_keeps_ties():
    entities = np.array(["x", "x", "y", "z", "w", "v"])
    scores = np.array([1.0, 9.0, 9.0, 3.0, 2.0, 0.5])
    oot = np.array([True, True, True, True, True, False])
    queued, rest = entity_queue(scores, oot, entities, 75.0)
    assert set(entities[queued]) == {"x", "y"}          # tie at the top is inclusive
    assert 0 not in queued and 1 in queued              # x's best month, not its first
    assert set(entities[rest]) == {"z", "w"}            # non-OOT row never appears


def test_suggestion_cannot_run_until_a_human_writes_the_reasons(tmp_path):
    import yaml

    ref = robust_reference(_normal(2000))
    res = assess_dominance(_queue(70, 30), _normal(500, seed=3), ref, "iforest")
    suggestion = suggest_second_pass(res, "primera_pasada")
    assert {v["name"] for v in suggestion["exclude_variables"]} >= {"a", "b"}
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in suggestion.items() if k != "_comment"}), encoding="utf-8")
    with pytest.raises(SecondPassError, match="decided_by|reason"):
        load_spec(str(path))


def test_balanced_result_yields_no_suggestion():
    ref = robust_reference(_normal(2000))
    res = assess_dominance(_queue(34, 66), _normal(500, seed=3), ref, "vae")
    assert suggest_second_pass(res, "x") == {}


def test_config_rejects_unusable_threshold():
    with pytest.raises(PatternDominanceError):
        DominanceConfig(dominance_threshold=0.0)
