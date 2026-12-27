"""Reserved own-history lane as a queue-policy option (ledger 13.4).

Each fixture fixes the expected queue by construction: which entities the
primary score ranks first, which ones the lane detector ranks first, and which
of those the primary already took.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.models.fusion import FusionError, fuse_detectors, own_history_lane


def _queue(scores, ents, rows, pct=95.0):
    """The P95 entity queue as the OOT export builds it: entity max, top ceil(5%) entities."""
    idx = np.flatnonzero(rows)
    best = pd.Series(scores[idx]).groupby(ents[idx]).max().sort_values(ascending=False, kind="stable")
    return set(best.index[:int(np.ceil(len(best) * (100 - pct) / 100))])


def _two_rows_per_entity(n=100):
    """Entity e<i> has primary score 100 - i (rank i) and lane score 0 unless set."""
    ents = np.repeat([f"e{i}" for i in range(n)], 2)
    primary = np.repeat(100.0 - np.arange(n), 2) - np.tile([0.0, 0.5], n)
    return ents, primary, np.zeros(2 * n)


def test_lane_reserves_q_places_for_the_lane_detectors_best_entities_not_already_queued():
    ents, primary, lane = _two_rows_per_entity()
    rows = np.ones(len(ents), bool)
    lane[[0, 101, 121, 141]] = [9.0, 8.0, 7.0, 6.0]       # e0 (already queued), e50, e60, e70
    # k = ceil(100 * 0.05) = 5, q = round(0.4 * 5) = 2: e0..e2 from primary, then e50 and e60.
    out, picked = own_history_lane(primary, lane, ents, rows, share=0.4)
    assert _queue(out, ents, rows) == {"e0", "e1", "e2", "e50", "e60"}
    assert list(picked) == [101, 121]
    # Reserved places come after the primary's places, in lane order, above everyone left out.
    assert primary[4] > out[101] > out[121] > primary[6]   # e2's best row > e50 > e60 > e3's best row
    untouched = np.setdiff1d(np.arange(len(ents)), picked)
    assert np.array_equal(out[untouched], primary[untouched])   # every other row keeps the fused score


def test_lane_off_or_without_lane_evidence_leaves_the_primary_queue():
    ents, primary, lane = _two_rows_per_entity()
    rows = np.ones(len(ents), bool)
    out, picked = own_history_lane(primary, lane, ents, rows, share=0.0)
    assert np.array_equal(out, primary) and picked.size == 0
    lane[121] = 3.0                                        # only e60 has evidence; the rest abstain (0)
    out, picked = own_history_lane(primary, lane, ents, rows, share=0.4)
    assert list(picked) == [121]
    assert _queue(out, ents, rows) == {"e0", "e1", "e2", "e3", "e60"}   # the unused place stays with primary


def test_a_tie_at_the_queue_boundary_still_queues_the_reserved_entities_above_everyone_left_out():
    ents, primary, lane = _two_rows_per_entity()
    rows = np.ones(len(ents), bool)
    primary[[4, 6]] = 98.0                                  # e2 and e3 tie at the boundary
    lane[[101, 121]] = [8.0, 7.0]
    out, picked = own_history_lane(primary, lane, ents, rows, share=0.4)
    assert list(picked) == [101, 121]
    assert {"e50", "e60"} <= _queue(out, ents, rows)


def test_lane_only_reads_and_lifts_the_queue_rows():
    ents, primary, lane = _two_rows_per_entity()
    oot = np.tile([False, True], 100)                      # second row of each entity is OOT
    lane[100] = 50.0                                       # e50's NON-OOT row: must not be picked
    lane[121] = 4.0                                        # e60's OOT row
    out, picked = own_history_lane(primary, lane, ents, oot, share=0.4)
    assert list(picked) == [121]
    assert out[100] == primary[100]


@pytest.mark.parametrize("share", [-0.1, 0.6])
def test_lane_share_outside_0_to_half_is_refused(share):
    ents, primary, lane = _two_rows_per_entity()
    with pytest.raises(FusionError, match="share"):
        own_history_lane(primary, lane, ents, np.ones(len(ents), bool), share)


def test_config_validates_share_and_requires_fusion_with_own_history(tmp_path):
    import main
    from src.utils.config_file import apply_config_file

    cfg = tmp_path / "p.yaml"
    cfg.write_text("fusion:\n  own_history: true\n  own_history_lane_share: 0.25\n", encoding="utf-8")
    config = main.PipelineConfig()
    apply_config_file(config, str(cfg))
    assert config.own_history_lane_share == 0.25
    bad = tmp_path / "b.yaml"
    bad.write_text("fusion:\n  own_history_lane_share: 0.7\n", encoding="utf-8")
    with pytest.raises(Exception, match="own_history_lane_share"):
        apply_config_file(main.PipelineConfig(), str(bad))
    with pytest.raises(ValueError, match="fusion.own_history"):
        main._enforce_model_training_contract(main.PipelineConfig(own_history_lane_share=0.25))
    ok = main._enforce_model_training_contract(
        main.PipelineConfig(own_history_lane_share=0.25, fusion_own_history=True))
    assert ok.own_history_lane_share == 0.25
    args = main.build_arg_parser().parse_args(["--fusion-own-history", "--own-history-lane-share", "0.1"])
    assert main.config_from_args(args).own_history_lane_share == 0.1
    assert main.config_from_args(main.build_arg_parser().parse_args([])).own_history_lane_share == 0.0


def test_pipeline_option_reorders_only_the_shipped_fused_oot_queue():
    import main
    from src.models.own_history import OwnHistoryDetector

    rng = np.random.default_rng(3)
    n_ent, periods = 200, 8
    level = np.exp(rng.uniform(np.log(100), np.log(10_000), n_ent))
    df = pd.DataFrame({"ent": np.repeat([f"e{i}" for i in range(n_ent)], periods),
                       "t": np.tile(pd.date_range("2025-01-01", periods=periods, freq="MS"), n_ent),
                       "bal": np.repeat(level, periods) * np.exp(rng.normal(0, 0.03, n_ent * periods))})
    t = df["t"].unique()
    train, val, oot = (df["t"] < t[5]).to_numpy(), (df["t"] == t[5]).to_numpy(), (df["t"] >= t[6]).to_numpy()
    jump = int(np.flatnonzero((df["ent"] == "e7").to_numpy())[7])
    df.loc[jump, "bal"] *= 3.0                               # a local move both blind detectors miss
    det = OwnHistoryDetector("ent", "t", columns=["bal"], scale="log", context="none").fit(df, train)
    blind = {"iforest": rng.normal(size=len(df)), "vae": rng.normal(size=len(df))}
    # 30 decoy entities far beyond the validation range fill the 10-place fused queue on their own.
    decoys = np.isin(df["ent"].to_numpy(), [f"e{i}" for i in range(100, 130)]) & oot
    blind["iforest"][decoys] = 1e6
    fused, scorer = fuse_detectors("cauchy", {**blind, "own_history": det.score_samples(df)}, val,
                                   {"own_history": det}, {"own_history": df}, {"own_history": ["bal"]})
    schema = SimpleNamespace(entity_col="ent", time_col="t")
    ents = df["ent"].to_numpy()
    logger = main.setup_logging()
    for share, expect_e7 in ((0.0, False), (0.5, True)):
        models = {"fusion": (scorer, fused.copy(), {}, None, [])}
        config = main.PipelineConfig(score_fusion=True, fusion_own_history=True, own_history_lane_share=share)
        main._apply_own_history_lane(config, models, df, schema, oot, logger)
        shipped = models["fusion"][1]
        assert ("e7" in _queue(shipped, ents, oot)) is expect_e7
        assert np.array_equal(shipped[~oot], fused[~oot])     # train/validation scores never move
    assert models["fusion"][2]["own_history_lane"]["entities"][0] == "e7"


def test_recheck_offers_the_lane_and_measures_it_on_planted_local_anomalies():
    """Phase 7d decision ``own_history_lane``: the lane arm queues planted local
    anomalies that the fused queue (blind members) leaves out."""
    import main
    from src.evaluation.default_check import Panel, run_check

    rng = np.random.default_rng(5)
    n_ent, periods = 400, 8
    level = np.exp(rng.uniform(np.log(100), np.log(10_000), n_ent))
    df = pd.DataFrame({"ent": np.repeat([f"e{i}" for i in range(n_ent)], periods),
                       "t": np.tile(np.arange(periods), n_ent),
                       "bal": np.repeat(level, periods) * np.exp(rng.normal(0, 0.02, n_ent * periods))})
    df["t_date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(df["t"] * 31, unit="D")
    val = (df["t"] == 7).to_numpy()
    train = df.loc[df["t"] < 6, ["bal"]]
    panel = Panel(frame=df, val_rows=val, entity_col="ent", time_col="t", numeric_cols=("bal",),
                  train_max=train.max(), train_min=train.min(), train_quantiles=train.quantile([0.02, 0.95, 0.98]))
    from src.models.own_history import OwnHistoryDetector
    det = OwnHistoryDetector("ent", "t_date", columns=["bal"], scale="log", context="none").fit(df, df["t"] < 6)
    noise = {n: np.random.default_rng(9).normal(size=int(val.sum())) for n in ("iforest_untransformed", "vae", "ecod",
                                                                               "univariate_tail")}
    # Planted frames only: 40 decoy entities far beyond the clean calibration fill the 20-place
    # fused queue, so only a reserved lane can bring the planted local anomalies in.
    decoy = np.isin(df.loc[val, "ent"].to_numpy(), [f"e{i}" for i in range(40)])

    def score(frame):
        out = {**{n: v.copy() for n, v in noise.items()}, "own_history": det.score_samples(frame)[val]}
        if frame is not df:
            out["iforest_untransformed"][decoy] = 1e6
        return out

    config = main.PipelineConfig(score_fusion=True)
    frame_fn, decisions = main._fusion_check_decisions(config, panel, score, "iforest_untransformed")
    assert decisions["own_history_lane"] == ("fusion_cauchy_own_history",
                                             ["fusion_cauchy_own_history", "fusion_cauchy_own_history_lane25"])
    result = run_check(panel, frame_fn, {"own_history_lane": decisions["own_history_lane"]},
                       n_plantings=4, types=("local",), per_type=10)
    s = result["summary"]
    assert s["fusion_cauchy_own_history"]["recall_local"] <= 0.2
    assert s["fusion_cauchy_own_history_lane25"]["recall_local"] >= 0.4   # 5 reserved places, 10 planted
    on = main.PipelineConfig(score_fusion=True, fusion_own_history=True, own_history_lane_share=0.1)
    assert main._fusion_check_decisions(on, panel, score, "iforest_untransformed")[1]["own_history_lane"][0] \
        == "fusion_cauchy_own_history_lane10"
