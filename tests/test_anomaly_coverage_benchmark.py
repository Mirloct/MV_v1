"""Capacity-free metrics, ceiling and false-positive taxonomy of tools/anomaly_coverage_benchmark.py.

Answers are known by construction (which entities are planted, which slice they
sit in) or by a hand calculation from the generator's constants.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

from anomaly_coverage_benchmark import contextual_ceiling, fp_taxonomy, type_separability  # noqa: E402


def _layout(n_clean=200):
    """One OOT row per entity: 200 clean, 20 contextual, 20 local, 20 global."""
    types = np.array(["none"] * n_clean + ["contextual"] * 20 + ["local"] * 20 + ["global"] * 20, dtype=object)
    ents = np.array([f"e{i}" for i in range(types.size)])
    return types, ents, np.ones(types.size, bool)


def test_separability_ignores_other_anomaly_types_and_queue_competition():
    types, ents, oot = _layout()
    rng = np.random.default_rng(0)
    s = rng.normal(size=types.size)
    s[types == "contextual"] = 3.0 + rng.uniform(size=20)    # above every clean entity
    s[types == "global"] = 100.0                             # would fill any small queue first
    out = type_separability(s, types, oot, ents)
    assert out["auc_contextual"] == pytest.approx(1.0)
    assert out["tpr5_contextual"] == pytest.approx(1.0)      # despite 20 globals scoring higher
    assert 0.35 < out["auc_local"] < 0.65                     # same distribution as clean
    assert out["tpr5_local"] < 0.2
    assert np.isnan(out["auc_collective"])                   # absent type: not a fake 0.5


def test_fp_taxonomy_counts_only_clean_entities_and_reports_their_slices():
    types, ents, oot = _layout()
    s = np.zeros(types.size)
    k = int(np.ceil(0.05 * types.size))                      # P95 entity queue: 13 of 260
    clean_idx = np.flatnonzero(types == "none")
    s[clean_idx[:8]] = 50.0                                  # 8 clean entities in the queue
    s[types == "global"] = 40.0                              # and 5 of the globals
    slices = pd.DataFrame({"depth": np.where(np.arange(types.size) < 8, "<3 prior", ">=6 prior")},
                          index=ents)
    out = fp_taxonomy({"fusion_shipped": s}, types, oot, ents, slices)["fusion_shipped"]
    assert out["n_queue"] == k and out["n_false_positives"] == 8
    depth = out["slices"]["depth"]
    assert depth["fp_share"] == {"<3 prior": 1.0}
    assert depth["clean_share"]["<3 prior"] == pytest.approx(8 / 200)


def test_contextual_ceiling_matches_the_generator_constants():
    c = contextual_ceiling(n=40_000)
    # Hand calculation: anomaly log-value minus entity level ~ N(log 2.5 - 0, sqrt(.6^2 + .45^2))
    # ~ N(0.92, 0.75), so P(below own level) = Phi(-0.92 / 0.75) ~ 0.11.
    assert c["share_below_own_level"] == pytest.approx(0.11, abs=0.02)
    assert 0.80 < c["entity_auc"] < 0.90                      # far from 1: the type is ambiguous by design
    assert 0.45 < c["tpr_at_5pct_fpr"] < 0.65
