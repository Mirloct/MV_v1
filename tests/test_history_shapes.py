"""Optional history shapes in the generator and the reserved-lane queue policy (round 2, F5-F7).

Each test fails if the shape is not what the pre-registration says it is, or if the
default generator output changes.
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np
import pandas as pd
import pytest

from src.data.synthetic import generate_synthetic_panel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _gen(tmp_path, name, **kw):
    r = generate_synthetic_panel(n_individuals=400, n_periods=16, out_path=str(tmp_path / f"{name}.csv"),
                                 ground_truth_path=str(tmp_path / f"{name}.parquet"), seed=11, **kw)
    df = pd.read_csv(r.out_path, parse_dates=["period"])
    gt = pd.read_parquet(r.ground_truth_path) if r.ground_truth_path.endswith(".parquet") \
        else pd.read_csv(r.ground_truth_path)
    return r, df, gt


SHAPES = dict(frac_flat_spike=0.05, frac_early_jump=0.05, frac_late_entry=0.05)


def test_shapes_off_leaves_the_default_panel_byte_identical(tmp_path):
    a, _, _ = _gen(tmp_path, "a")
    b, _, _ = _gen(tmp_path, "b", frac_flat_spike=0.0, frac_early_jump=0.0, frac_late_entry=0.0)
    digest = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in (a.out_path, b.out_path)]
    assert digest[0] == digest[1]


def test_flat_spike_has_a_constant_history_then_one_moderate_oot_jump(tmp_path):
    _, df, gt = _gen(tmp_path, "s", **SHAPES)
    hits = gt[gt["anomaly_type"] == "flat_spike"]
    assert len(hits) == 20
    last3 = sorted(df["period"].unique())[-3:]
    for e, p in zip(hits["entity_id"], pd.to_datetime(hits["period"])):
        rows = df[df["entity_id"] == e].sort_values("period")
        before = rows.loc[rows["period"] < p, "account_balance"].dropna()
        spike = float(rows.loc[rows["period"] == p, "account_balance"].iloc[0])
        assert p in last3
        assert before.nunique() == 1                                   # flat: zero prior variance
        assert 1.8 <= spike / before.iloc[0] <= 2.5                    # moderate, not a global extreme


def test_early_jump_comes_at_the_3rd_or_4th_observed_month_of_a_late_entrant(tmp_path):
    _, df, gt = _gen(tmp_path, "j", **SHAPES)
    hits = gt[gt["anomaly_type"] == "early_jump"]
    assert len(hits) == 20
    for e, p in zip(hits["entity_id"], pd.to_datetime(hits["period"])):
        rows = df[df["entity_id"] == e].sort_values("period")
        n_prior = int((rows["period"] < p).sum())
        assert n_prior in (2, 3)
        prior = rows.loc[rows["period"] < p, "account_balance"]
        ratio = float(rows.loc[rows["period"] == p, "account_balance"].iloc[0]) / float(prior.median())
        assert 4.0 <= ratio <= 6.0 or 1 / 6.0 <= ratio <= 1 / 4.0


def test_clean_late_entrants_exist_and_carry_no_label(tmp_path):
    r, df, gt = _gen(tmp_path, "l", **SHAPES)
    first = df.groupby("entity_id")["period"].min()
    late = set(first.index[first > df["period"].min()])
    labelled = set(gt.loc[gt["anomaly_type"] != "none", "entity_id"])
    assert len(late - labelled) == r.anomaly_counts["late_entry_clean"] == 20
    assert len(df) == len(gt)


@pytest.fixture(scope="module")
def bench():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import anomaly_coverage_benchmark as b
    return b


def test_lane_reserves_slots_for_entities_the_primary_queue_left_out(bench):
    n = 200
    ents = np.array([f"e{i}" for i in range(n)])
    oot = np.ones(n, dtype=bool)
    primary = np.linspace(1.0, 0.0, n)                 # queue = e0..e9 (k = 10)
    lane = np.zeros(n)
    lane[:5] = 9.0                                      # lane's top picks are already in the primary queue
    lane[150:153] = 5.0                                 # ... then three the primary ranks low
    s = bench.lane_scores(primary, lane, oot, ents, share=0.3)
    q, k = bench._entity_queue_rows(s, oot, ents)
    queued = {ents[r] for r in q}
    assert k == 10
    assert queued == {f"e{i}" for i in range(7)} | {"e150", "e151", "e152"}


def test_short_history_false_alarm_rate_is_the_share_above_the_clean_95th_percentile(bench):
    n = 100
    ents = np.array([f"e{i}" for i in range(n)])
    oot = np.ones(n, dtype=bool)
    types = np.array(["none"] * n, dtype=object)
    scores = np.arange(n, dtype=float)
    short = {f"e{i}" for i in range(90, 100)}          # the ten highest clean scores
    assert bench.short_history_fpr(scores, types, oot, ents, short) == pytest.approx(0.5)
    assert bench.short_history_fpr(scores, types, oot, ents, {"e1", "e2"}) == 0.0
