"""Validation scorecard, variable contribution and the univariate-tail detector.

Data sources / inputs: in-memory fixtures whose expected status is fixed by construction.
Created: 2026-12-27
Last modified: 2026-12-27
Changelog: 2026-12-27 — first version.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import validation_scorecard as sc
from src.evaluation import variable_contribution as vc
from src.models.univariate_tail import UnivariateTailDetector


def test_a_control_that_did_not_run_is_never_green():
    card = sc.build("r", True, {})
    measured = [c for c in card["controls"] if c["control"] != "Resultado con casos revisados"]
    assert {c["status"] for c in measured} == {"no medido"} and card["status"] == "no medido"
    assert all(c["action"] for c in card["controls"])


def _check(recalls, chance=0.05):
    runs = [{"arms": {"fusion_cauchy": {**{f"recall_{t}": v + 0.001 * i for t, v in recalls.items()},
                                        "chance_recall": chance}}} for i in range(5)]
    return {"runs": runs, "summary": {}, "decisions": {}}


@pytest.mark.parametrize("recalls,status", [
    ({"global": 0.5, "local": 0.3}, "verde"), ({"global": 0.5, "local": 0.03}, "amarillo"),
    ({"global": 0.04, "local": 0.03}, "rojo")])
def test_planted_detection_is_read_against_chance(recalls, status):
    assert sc.planted_detection(_check(recalls), "fusion_cauchy")["status"] == status


def test_queue_jaccard_uses_entities_not_rows():
    entities = np.repeat([f"e{i}" for i in range(40)], 2)
    base = np.repeat(np.arange(40.0), 2)
    # Same people on top in both refits, but each time through another of their months.
    first, second = base + np.tile([90.0, 0.0], 40), base + np.tile([0.0, 90.0], 40)
    assert sc.queue_jaccard([first, second], entities) == 1.0
    assert sc.queue_jaccard([base, -base], entities) == 0.0
    assert sc.queue_jaccard([base], entities) is None


@pytest.mark.parametrize("severity,status", [("ok", "verde"), ("warning", "amarillo"), ("critical", "rojo")])
def test_latent_health_follows_the_collapse_verdict(severity, status):
    assert sc.latent_health({"severity": severity, "reason": "x"})["status"] == status


def test_monthly_alert_rate_flags_only_the_month_that_moved():
    rng = np.random.default_rng(0)
    periods = np.repeat(pd.date_range("2026-01-01", periods=4, freq="MS").to_numpy(), 1000)
    scores = rng.normal(size=4000)
    scores[3000:] += 1.0
    val, later = periods == periods[0], periods > periods[0]
    months = sc.monthly_alert_rate(scores, periods, val, later)
    assert [m["month"] for m in months] == ["2026-02", "2026-03", "2026-04"]
    assert [m["status"] for m in months] == ["ok", "ok", "high"]
    assert sc.temporal_stability(months)["status"] == "amarillo"


def test_an_optional_detector_that_wins_does_not_block_promotion():
    decision = {"verdict": "switch", "recommend": "fusion_cauchy_con_cola", "why": "x"}
    card = sc.build("r", True, {"default_check": {"decisions": {"fusion_univariate_tail": decision}}})
    row = next(c for c in card["controls"] if "sola variable" in c["control"])
    assert row["status"] == "amarillo" and "fusion_cauchy_con_cola" in row["action"]


def test_univariate_tail_ranks_one_extreme_column_first_whatever_the_width():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 100))
    det = UnivariateTailDetector([f"v{i}" for i in range(100)]).fit(X)
    probe = np.vstack([X[:50], X[:1]])
    probe[-1, 37] = -8.0
    assert det.score_samples(probe).argmax() == 50
    rows = np.zeros(51, bool)
    rows[-1] = True
    assert det.explain(probe, rows)[0].startswith("v37: z=-")


def test_univariate_tail_survives_a_constant_column():
    X = np.column_stack([np.ones(50), np.arange(50.0)])
    assert np.isfinite(UnivariateTailDetector(["c", "x"]).fit(X).score_samples(X)).all()


@pytest.fixture(scope="module")
def contribution():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.lognormal(size=n)
    X = np.column_stack([x, x * (1 + 0.001 * rng.normal(size=n)), rng.normal(size=n), np.ones(n)])
    labels = np.full(n, np.nan)
    labels[:200] = (x[:200] > np.quantile(x[:200], 0.9)).astype(float)
    mask = np.ones(n, bool)
    return vc.study(X, ["a", "a_copy", "noise", "const"], mask, mask, np.arange(n), labels=labels, n_seeds=2,
                    params={"n_estimators": 50, "n_jobs": 1})


def test_contribution_names_the_copy_and_the_constant(contribution):
    actions = contribution["table"].set_index("variable")["action"]
    assert actions["const"] == "Retirar del modelo"
    assert sorted(actions[["a", "a_copy"]] == "Decidir su peso") == [False, True]
    assert contribution["n_clusters"] == 3


def test_contribution_ignores_people_nobody_reviewed(contribution):
    table = contribution["table"].set_index("variable")
    assert table.loc["a", "label_prevalence"] == pytest.approx(0.1)        # 20 of the 200 reviewed, not of 600
    assert table.loc["a", "label_ap"] > 0.9 > 0.4 > table.loc["noise", "label_ap"]
