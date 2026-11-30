"""tools/public_dataset_benchmark.py statistics, checked against independent oracles."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from public_dataset_benchmark import _metrics, holm, summarise  # noqa: E402


def test_holm_matches_the_textbook_step_down_example():
    # Holm (1979) step-down on p = .01, .03, .04: 3*.01, max(.03, 2*.03), max(.06, 1*.04)
    adjusted = holm({"a": {"p_value": 0.01}, "c": {"p_value": 0.03}, "b": {"p_value": 0.04}})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_holm_agrees_with_statsmodels():
    multipletests = pytest.importorskip("statsmodels.stats.multitest").multipletests
    p = np.random.default_rng(0).uniform(0, 0.2, 8)
    ours = holm({str(i): {"p_value": v} for i, v in enumerate(p)})
    assert [ours[str(i)] for i in range(8)] == pytest.approx(multipletests(p, method="holm")[1])


def test_summary_ranks_an_arm_that_always_wins_first_and_counts_its_wins():
    rng = np.random.default_rng(1)
    runs = [{"arms": {"iforest": {"pr_auc": b}, "vae": {"pr_auc": b - 0.1},
                      "fusion_mean": {"pr_auc": b + 0.05 + rng.uniform(0, 0.01)}}}
            for b in rng.uniform(0.2, 0.6, 12)]
    out = summarise(runs, "pr_auc")
    assert out["average_rank"] == {"iforest": 2.0, "vae": 3.0, "fusion_mean": 1.0}
    vs_if = out["wilcoxon"]["fusion_mean vs iforest"]
    assert (vs_if["wins"], vs_if["losses"]) == (12, 0)
    assert vs_if["p_value"] == pytest.approx(2 / 2 ** 12, abs=1e-5)   # exact two-sided, all 12 positive (stored to 5 dp)
    assert vs_if["p_holm"] >= vs_if["p_value"]


def test_metrics_on_a_known_ranking():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    s = -np.arange(20.0)                       # positives at ranks 1 and 3
    m = _metrics(y, s)
    assert m["precision_at_n"] == 0.5          # top-2 holds one positive
    assert m["pr_auc"] == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert m["recall_top5"] == 0.5             # top 5% of 20 rows = 1 row
