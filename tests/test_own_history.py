"""Own-history detector and its optional place in the fusion (ledger 11.10).

Every fixture fixes the right answer by construction: which row moved, by how
much, and on which scale the move is symmetric.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluation.default_check import Panel, run_check
from src.models.fusion import fuse_detectors
from src.models.fusion_review import review_fusion_rule
from src.models.own_history import OwnHistoryDetector


def _panel(n_ent=60, periods=8, seed=0, sd=0.05):
    """Entities at different levels (100..10,000) with small multiplicative noise."""
    rng = np.random.default_rng(seed)
    level = np.exp(rng.uniform(np.log(100), np.log(10_000), n_ent))
    df = pd.DataFrame({
        "ent": np.repeat([f"e{i}" for i in range(n_ent)], periods),
        "t": np.tile(pd.date_range("2025-01-01", periods=periods, freq="MS"), n_ent),
        "bal": np.repeat(level, periods) * np.exp(rng.normal(0, sd, n_ent * periods)),
    })
    return df


def _row(df, ent, period_idx):
    return int(np.flatnonzero((df["ent"] == ent).to_numpy())[period_idx])


def _fit(df, **kw):
    kw = {"columns": ["bal"], "scale": "log", "context": "none", **kw}
    return OwnHistoryDetector("ent", "t", **kw).fit(df, np.ones(len(df), bool))


def test_log_scale_scores_a_drop_to_a_third_like_a_tripling_and_raw_does_not():
    df = _panel()
    e1, e2 = (df["ent"] == "e1").to_numpy(), (df["ent"] == "e2").to_numpy()
    df.loc[e2, "bal"] = df.loc[e1, "bal"].to_numpy()            # identical histories
    up, down = _row(df, "e1", 6), _row(df, "e2", 6)
    level = float(np.median(df.loc[e1, "bal"].to_numpy()[:6]))
    df.loc[up, "bal"] = 3.0 * level
    df.loc[down, "bal"] = level / 3.0
    log_s = _fit(df).score_samples(df)
    raw_s = _fit(df, scale="raw").score_samples(df)
    # Same history, same median: |log 3| / scale both ways (log1p vs log: < 1% at these levels)
    assert log_s[up] == pytest.approx(log_s[down], rel=0.02)
    assert min(log_s[up], log_s[down]) > 10                     # 1.1 / (1.4826 * ~0.034) ~ 20
    assert raw_s[up] > 2.5 * raw_s[down]                        # raw: +200% vs -67% of the level
    assert np.sort(log_s)[-2:].tolist() == sorted([log_s[up], log_s[down]])   # the two moves rank first


def test_period_context_ignores_a_shock_every_entity_shares():
    df = _panel(seed=1)
    december = (df["t"] == df["t"].max()).to_numpy()
    df.loc[december, "bal"] *= 2.5                              # every entity, same month
    lone = _row(df, "e7", 5)
    df.loc[lone, "bal"] *= 2.5                                  # one entity, another month
    plain = _fit(df).score_samples(df)
    ctx = _fit(df, context="period").score_samples(df)
    assert np.median(plain[december]) > 10                      # without context the shock looks anomalous
    assert np.median(ctx[december]) < 2                         # with it, that month is ordinary
    assert ctx[lone] > 10 and np.argmax(ctx) == lone


def test_no_score_before_min_history_and_scores_are_causal():
    df = _panel(seed=2)
    det = _fit(df)
    s = det.score_samples(df)
    first3 = df.groupby("ent").cumcount().to_numpy() < 3
    assert (s[first3] == 0).all() and (s[~first3] > 0).all()
    late = _row(df, "e3", 7)
    moved = df.copy()
    moved.loc[late, "bal"] *= 50
    s2 = det.score_samples(moved)
    early = (df["ent"] == "e3").to_numpy() & (df.groupby("ent").cumcount().to_numpy() < 7)
    assert np.array_equal(s[early], s2[early])                  # the future never changes the past
    assert s2[late] > s[late] + 50


def test_explain_names_the_column_that_moved():
    df = _panel(seed=3)
    df["other"] = np.random.default_rng(9).normal(1000, 10, len(df))
    r = _row(df, "e4", 6)
    df.loc[r, "other"] = 1500.0
    det = _fit(df, columns=["bal", "other"], scale="raw")
    text = det.explain(df, np.arange(len(df)) == r)[0]
    assert text.startswith("other: z=+"), text


def test_invalid_options_and_missing_columns_stop_with_a_reason():
    df = _panel()
    with pytest.raises(ValueError, match="scale"):
        OwnHistoryDetector("ent", "t", scale="sqrt")
    with pytest.raises(ValueError, match="numeric panel column"):
        OwnHistoryDetector("ent", "t", columns=["nope"]).fit(df, np.ones(len(df), bool))
    with pytest.raises(KeyError, match="key column"):
        OwnHistoryDetector("id", "t", columns=["bal"]).fit(df, np.ones(len(df), bool))


def test_third_member_lets_the_fusion_queue_a_local_anomaly_both_detectors_miss():
    df = _panel(n_ent=300, seed=4)
    val = (df["t"] == df["t"].unique()[5]).to_numpy()
    oot = (df["t"] >= df["t"].unique()[6]).to_numpy()
    targets = [_row(df, f"e{i}", 7) for i in range(5)]
    df.loc[targets, "bal"] *= 4.0                              # inside the population range
    det = _fit(df)
    rng = np.random.default_rng(0)
    blind = {"iforest": rng.normal(size=len(df)), "vae": rng.normal(size=len(df))}   # both blind
    two, _ = fuse_detectors("cauchy", blind, val, {}, {}, {})
    three, scorer = fuse_detectors("cauchy", {**blind, "own_history": det.score_samples(df)}, val,
                                   {"own_history": det}, {"own_history": df}, {"own_history": ["bal"]})
    k = int(0.05 * oot.sum())
    top = lambda s: set(np.flatnonzero(oot)[np.argsort(-s[oot])[:k]])  # noqa: E731
    assert len(top(three) & set(targets)) == 5
    assert len(top(two) & set(targets)) <= 1
    assert set(scorer.driver()[targets]) == {"own_history"}
    # The per-run rule review re-checks the members that shipped, own_history included.
    review = review_fusion_rule(scorer.surprisals, "cauchy", val_mask=val, eval_mask=oot, oot_mask=oot)
    assert "own_history" in review["label_free"]["oot_p95_overlap_with_detector_queue"]["cauchy"]


def test_planted_check_prefers_own_history_on_local_anomalies():
    df = _panel(n_ent=240, periods=8, seed=5, sd=0.02)
    df["t"] = df.groupby("ent").cumcount()                      # integer periods, as the check's fixtures
    df["t_date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(df["t"] * 31, unit="D")
    val = (df["t"] == 7).to_numpy()
    train = df.loc[df["t"] < 6, ["bal"]]
    panel = Panel(frame=df, val_rows=val, entity_col="ent", time_col="t", numeric_cols=("bal",),
                  train_max=train.max(), train_min=train.min(), train_quantiles=train.quantile([0.02, 0.95, 0.98]))
    det = OwnHistoryDetector("ent", "t_date", columns=["bal"], scale="log", context="none").fit(df, df["t"] < 6)
    ref = train["bal"]

    def score(frame):
        cross = np.abs(np.log(frame["bal"]) - np.log(ref).median())[val].to_numpy()
        return {"own_history": det.score_samples(frame)[val], "cross_section": cross}

    result = run_check(panel, score, {"d": ("cross_section", ["cross_section", "own_history"])},
                       n_plantings=6, types=("local",), per_type=5)
    s = result["summary"]
    assert s["own_history"]["recall_local"] >= 0.9
    assert s["cross_section"]["recall_local"] <= 0.3


def test_config_file_and_cli_reach_the_pipeline_config(tmp_path):
    from main import PipelineConfig, build_arg_parser, config_from_args
    from src.utils.config_file import apply_config_file

    cfg = tmp_path / "p.yaml"
    cfg.write_text("fusion:\n  own_history: true\n  own_history_scale: raw\n", encoding="utf-8")
    config = PipelineConfig()
    apply_config_file(config, str(cfg))
    assert (config.fusion_own_history, config.own_history_scale, config.own_history_context) == (True, "raw", "period")
    bad = tmp_path / "b.yaml"
    bad.write_text("fusion:\n  own_history_scale: sqrt\n", encoding="utf-8")
    with pytest.raises(Exception, match="own_history_scale"):
        apply_config_file(PipelineConfig(), str(bad))
    assert config_from_args(build_arg_parser().parse_args(["--fusion-own-history"])).fusion_own_history is True
    assert config_from_args(build_arg_parser().parse_args([])).fusion_own_history is False


def test_fusion_entry_ships_the_third_member_and_explains_its_rows():
    import main

    df = _panel(n_ent=200, seed=6)
    schema = SimpleNamespace(entity_col="ent", time_col="t", target_col=None, identification_columns=(),
                             excluded_feature_columns=())
    t = df["t"].unique()
    train, val, oot = (df["t"] < t[5]).to_numpy(), (df["t"] == t[5]).to_numpy(), (df["t"] >= t[6]).to_numpy()
    target = _row(df, "e9", 7)
    df.loc[target, "bal"] *= 5.0
    config = main.PipelineConfig(score_fusion=True, fusion_own_history=True, panel_feature_cols=("bal",))
    config.n_oot_periods = 2
    logger = main.setup_logging() if hasattr(main, "setup_logging") else None
    member = main._own_history_member(config, df, schema, train, logger)
    assert set(member) == {"own_history"}
    rng = np.random.default_rng(1)
    models = {n: (None, rng.normal(size=len(df)), {}, None, []) for n in ("iforest", "vae")}
    entry = main._fusion_entry(config, models, val, logger, oot, extra_members=member)
    scorer = entry["fusion"][0]
    assert set(scorer.surprisals) == {"iforest", "vae", "own_history"}
    rows = np.zeros(len(df), bool)
    rows[target] = True
    idx, text = main._explain_oot_rows("fusion", scorer, entry["fusion"][1], None, None, rows, df)
    assert list(idx) == [target] and text[0].startswith("bal: z=+")
    off = main.PipelineConfig(score_fusion=True)
    assert main._own_history_member(off, df, schema, train, logger) == {}


def test_recheck_compares_fusion_with_and_without_own_history_using_the_shipped_members():
    import main

    df = _panel(n_ent=200, seed=7)
    df["t"] = df.groupby("ent").cumcount()
    val = (df["t"] == 7).to_numpy()
    train = df.loc[df["t"] < 6, ["bal"]]
    panel = Panel(frame=df, val_rows=val, entity_col="ent", time_col="t", numeric_cols=("bal",),
                  train_max=train.max(), train_min=train.min(), train_quantiles=train.quantile([0.02, 0.95, 0.98]))
    rng = np.random.default_rng(2)
    fixed = {n: rng.normal(size=int(val.sum())) for n in ("iforest_untransformed", "vae", "ecod", "univariate_tail",
                                                          "own_history")}
    fixed["own_history"] = np.abs(fixed["own_history"])

    def score(frame):
        return dict(fixed)

    for on in (False, True):
        config = main.PipelineConfig(score_fusion=True, fusion_own_history=on)
        frame_fn, decisions = main._fusion_check_decisions(config, panel, score, "iforest_untransformed")
        arms = frame_fn(df)
        twin = "fusion_cauchy_own_history" if on else "fusion_cauchy_if_vae"
        other = "fusion_cauchy_if_vae" if on else "fusion_cauchy_own_history"
        assert decisions["fusion_own_history"] == (twin, ["fusion_cauchy_if_vae",
                                                          "fusion_cauchy_own_history"])
        assert np.allclose(arms["fusion_cauchy"], arms[twin])          # the reference IS what shipped
        assert not np.allclose(arms["fusion_cauchy"], arms[other])



def test_recheck_with_fusion_decisions_runs_end_to_end_for_both_settings():
    """Phase 7d end to end with the decisions main builds. `decide` pairs each arm
    with the decision's reference; a reference outside its arms made the phase fail
    with KeyError 'fusion_cauchy' on every default fusion run (found 2026-12-07)."""
    import main
    from src.evaluation.default_check import Panel, run_check

    df = _panel(n_ent=200, seed=7)
    df["t"] = df.groupby("ent").cumcount()
    val = (df["t"] == 7).to_numpy()
    train = df.loc[df["t"] < 6, ["bal"]]
    panel = Panel(frame=df, val_rows=val, entity_col="ent", time_col="t", numeric_cols=("bal",),
                  train_max=train.max(), train_min=train.min(), train_quantiles=train.quantile([0.02, 0.95, 0.98]))

    def score(frame):
        rows = frame.loc[val, "bal"].to_numpy(float)
        dev = np.abs(rows - np.median(rows))
        return {"iforest_untransformed": dev, "vae": dev + 0.1, "ecod": dev * 0.5, "own_history": dev ** 2,
                "univariate_tail": dev ** 3}

    for on in (False, True):
        config = main.PipelineConfig(score_fusion=True, fusion_own_history=on)
        frame_fn, decisions = main._fusion_check_decisions(config, panel, score, "iforest_untransformed")
        for name, (reference, arms) in decisions.items():
            assert reference in arms, name
        result = run_check(panel, frame_fn, decisions, n_plantings=3)
        assert set(result["decisions"]) == set(decisions)
        assert result["decisions"]["fusion_own_history"]["reference"] == decisions["fusion_own_history"][0]


@pytest.mark.parametrize("on", [False, True])
def test_recheck_compares_the_shipped_fusion_with_and_without_the_univariate_tail(on):
    """Ledger 21.3: the reference of the decision must be the fusion this run ships."""
    import main

    df = _panel(n_ent=200, seed=7)
    df["t"] = df.groupby("ent").cumcount()
    val = (df["t"] == 7).to_numpy()
    train = df.loc[df["t"] < 6, ["bal"]]
    panel = Panel(frame=df, val_rows=val, entity_col="ent", time_col="t", numeric_cols=("bal",),
                  train_max=train.max(), train_min=train.min(), train_quantiles=train.quantile([0.02, 0.95, 0.98]))
    rng = np.random.default_rng(3)
    fixed = {n: np.abs(rng.normal(size=int(val.sum())))
             for n in ("iforest_untransformed", "vae", "ecod", "univariate_tail", "own_history")}
    config = main.PipelineConfig(score_fusion=True, fusion_univariate_tail=on)
    score, decisions = main._fusion_check_decisions(config, panel, lambda f: dict(fixed), "iforest_untransformed")
    reference, arms = decisions["fusion_univariate_tail"]
    scores = score(df)
    assert np.allclose(scores["fusion_cauchy"], scores[reference])
    (other,) = set(arms) - {reference}
    assert not np.allclose(scores["fusion_cauchy"], scores[other])
