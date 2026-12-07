"""R-07 analyst worksheet: two random strata, blinded, and blanks never read as negatives.

Expected values are hand counts on constructed inputs; the round trip goes
through the real label loader and the real R-07 matcher, not this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loader import PanelSchema
from src.evaluation.audit_sample import audited_rows, draw_audit_sample
from src.evaluation.audit_worksheet import build_worksheet, read_tags, summarise_worksheet, write_worksheet
from src.evaluation.event_labels import load_event_labels

MONTHS = [pd.Timestamp(2025, 1, 1) + pd.DateOffset(months=i) for i in range(12)]


def _sheet(n_queue_pop=200, n_below=50, below_pop=1000, seed=11):
    queue = [f"q{i}" for i in range(n_queue_pop)]
    below = [f"b{i}" for i in range(n_below)]
    return build_worksheet(queue, {e: MONTHS[-2] for e in queue}, below, MONTHS[-1], n_below / below_pop,
                           seed=seed, draw_id="d9")


def test_fifty_random_queue_cases_and_the_below_cut_draw_in_a_blinded_order():
    sheet, key = _sheet()
    assert list(sheet.columns) == ["order", "entity_id", "codmes", "target", "notes"]   # no score, no stratum
    assert (key.stratum == "queue").sum() == 50 and (key.stratum == "below_cut").sum() == 50
    assert key.loc[key.stratum == "queue", "inclusion_probability"].iloc[0] == pytest.approx(50 / 200)
    assert key.loc[key.stratum == "below_cut", "n_stratum"].iloc[0] == 1000
    assert sorted(sheet["order"]) == list(range(1, 101))
    # Blinded: the strata are interleaved, so position on the sheet does not reveal the stratum.
    first_half = key.sort_values("order").stratum.iloc[:50]
    assert 10 < (first_half == "queue").sum() < 40
    # Reproducible from the seed; a different seed draws a different queue sample.
    assert _sheet()[0].equals(sheet)
    assert set(_sheet(seed=12)[1].entity_id) != set(key.entity_id)


def test_a_small_queue_is_reviewed_whole():
    sheet, key = _sheet(n_queue_pop=12)
    assert (key.stratum == "queue").sum() == 12
    assert key.loc[key.stratum == "queue", "inclusion_probability"].iloc[0] == 1.0


def test_strata_that_overlap_are_refused():
    with pytest.raises(ValueError, match="disjoint"):
        build_worksheet(["a", "b"], {"a": 1, "b": 1}, ["b"], 1, 0.5, seed=1)


def _filled(key):
    """Queue: 40 of 50 tagged, 20 positive, 10 blank. Below the cut: all 50 tagged, 1 positive."""
    q = key[key.stratum == "queue"].entity_id.tolist()
    b = key[key.stratum == "below_cut"].entity_id.tolist()
    tags = ["1"] * 20 + ["0"] * 20 + [""] * 10 + ["1"] + ["0"] * 49
    return pd.DataFrame({"entity_id": q + b, "target": tags})


def test_summary_uses_tagged_cases_only_hand_values():
    _, key = _sheet()
    s = summarise_worksheet(key, read_tags(_filled(key)))
    assert (s["queue"]["n_tagged"], s["queue"]["n_positive"]) == (40, 20)
    assert s["queue"]["rate"] == pytest.approx(0.5)            # 20/40; reading blanks as 0 would give 20/50
    assert s["queue"]["positives_est"][0] == pytest.approx(100)        # 0.5 x 200
    assert s["below_cut"]["positives_est"][0] == pytest.approx(20)     # 1/50 x 1000
    assert s["recall_at_capacity"]["estimate"] == pytest.approx(100 / 120, abs=1e-4)
    rc = s["recall_at_capacity"]
    assert rc["ci_low"] < rc["estimate"] < rc["ci_high"]


def test_nothing_tagged_gives_no_estimate_instead_of_zero():
    _, key = _sheet()
    blank = pd.DataFrame({"entity_id": key.entity_id, "target": ""})
    s = summarise_worksheet(key, read_tags(blank))
    assert s["queue"]["n_tagged"] == 0 and s["recall_at_capacity"] is None


def test_filled_sheet_loads_as_reviewed_labels_and_counts_for_r07(tmp_path):
    ents = [f"{i:04d}" for i in range(300)]
    keys = pd.DataFrame({"entity_id": np.repeat(ents, len(MONTHS)), "period": np.tile(MONTHS, len(ents))})
    schema = PanelSchema(time_col="period", entity_col="entity_id", target_col=None)
    scores = pd.Series(np.arange(300, dtype=float), index=ents)
    queue = ents[-15:]                                           # top 5% of 300 entities
    draw = draw_audit_sample(scores, cut=scores[queue].min(), n=50, seed=3, run_id="r", queue="fusion",
                             period=MONTHS[-1].strftime("%Y-%m"), log_path=None)
    sheet, key = build_worksheet(queue, {e: MONTHS[-1] for e in queue}, draw.entity_ids, MONTHS[-1],
                                 draw.inclusion_probability, seed=5, draw_id=draw.draw_id)
    below = key[key.stratum == "below_cut"].entity_id.tolist()
    sheet["target"] = sheet.entity_id.map({below[0]: 1, below[1]: 0, queue[0]: 1}).astype("Int64")
    paths = write_worksheet(sheet, key, str(tmp_path))
    labels = load_event_labels(paths["worksheet"], schema, keys)
    tgt = pd.Series(labels.target, index=pd.MultiIndex.from_frame(keys))
    last = MONTHS[-1]
    assert tgt[(below[0], last)] == 1 and tgt[(below[1], last)] == 0 and tgt[(queue[0], last)] == 1
    assert np.isnan(tgt[(below[2], last)])                       # on the sheet, left blank: unknown
    off_sheet = next(e for e in ents if e not in set(sheet.entity_id))
    assert np.isnan(tgt[(off_sheet, last)])                      # not on the sheet: unknown, never 0
    # The below-cut rows sit in the draw's logged month, so the R-07 matcher recognises them.
    month_idx = (keys.period.dt.year * 12 + keys.period.dt.month - 1).to_numpy()
    hit = audited_rows(keys.entity_id.to_numpy(), month_idx, [draw])
    assert set(keys.entity_id[hit]) == set(below)
