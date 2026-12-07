"""Power, random audit below the cut (R-07) and their use in the per-run re-checks.

Expected values come from hand calculations, closed forms or simulation
oracles, never from re-running the function's own formula.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.evaluation.audit_sample import (audit_requirement, audit_summary, audited_rows, draw_audit_sample,
                                         load_audit_draws)
from src.evaluation.power import (mdd_paired_mean, mdd_two_proportions, n_paired_proportions, n_two_proportions,
                                  power_verdict, sample_size_plan)


# --- power --------------------------------------------------------------------

def test_mdd_paired_mean_hand_value_and_simulated_power():
    # t_{0.975,9} = 2.2622, t_{0.80,9} = 0.8834 -> (3.1456) * 1 / sqrt(10) = 0.9947
    mdd = mdd_paired_mean(1.0, 10)
    assert mdd == pytest.approx(0.9947, abs=1e-3)
    # Oracle: simulate the paired t test at that effect; power should be ~80%.
    rng = np.random.default_rng(0)
    d = rng.normal(mdd, 1.0, size=(20000, 10))
    p = stats.ttest_1samp(d, 0.0, axis=1).pvalue
    assert np.mean(p < 0.05) == pytest.approx(0.80, abs=0.03)


def test_mdd_grows_with_the_number_of_comparisons():
    assert mdd_paired_mean(1.0, 10, m=5) > mdd_paired_mean(1.0, 10, m=1)
    assert np.isnan(mdd_paired_mean(1.0, 1))


def test_mdd_two_proportions_hand_value():
    # (1.95996 + 0.84162) * sqrt(2 * 0.25 / 100) = 2.80158 * 0.070711 = 0.19810
    assert mdd_two_proportions(0.5, 100) == pytest.approx(0.1981, abs=5e-4)
    assert mdd_two_proportions(0.5, 400) == pytest.approx(0.1981 / 2, abs=5e-4)


def test_power_verdict_flags_underpowered_only_when_the_margin_is_below_the_mdd():
    assert power_verdict(0.198)["status"] == "underpowered"
    assert power_verdict(0.015)["status"] == "adequate"
    assert power_verdict(float("nan"))["status"] == "unknown"


# --- random audit below the cut (R-07) ------------------------------------------

def _scores(n=1000):
    return pd.Series(np.arange(n, dtype=float), index=[f"e{i:04d}" for i in range(n)])


def test_draw_samples_only_below_the_cut_is_reproducible_and_logged(tmp_path):
    log = tmp_path / "audit.jsonl"
    a = draw_audit_sample(_scores(), cut=950.0, n=40, seed=7, run_id="r1", queue="fusion",
                          period="2026-05-01", log_path=str(log))
    b = draw_audit_sample(_scores(), cut=950.0, n=40, seed=7, run_id="r1", queue="fusion",
                          period="2026-05-01", log_path=None)
    assert a.entity_ids == b.entity_ids                       # same seed, same cases
    assert len(set(a.entity_ids)) == 40
    assert all(int(e[1:]) < 950 for e in a.entity_ids)        # never from the queue
    assert a.n_population == 950 and a.inclusion_probability == pytest.approx(40 / 950)
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["seed"] == 7 and rec["period"] == "2026-05"
    assert load_audit_draws(str(log))[0].entity_ids == a.entity_ids
    assert load_audit_draws(str(tmp_path / "missing.jsonl")) == []


def test_draw_refuses_an_empty_population_or_duplicated_entities():
    with pytest.raises(ValueError, match="population"):
        draw_audit_sample(_scores(10), cut=-1.0, n=3, seed=1, run_id="r", queue="q", period="2026-01", log_path=None)
    dup = pd.Series([1.0, 2.0], index=["a", "a"])
    with pytest.raises(ValueError, match="one score per entity"):
        draw_audit_sample(dup, cut=5.0, n=1, seed=1, run_id="r", queue="q", period="2026-01", log_path=None)


def test_audited_rows_match_entity_and_month_from_the_log_only():
    draw = draw_audit_sample(_scores(10), cut=5.0, n=5, seed=2, run_id="r", queue="q", period="2026-03",
                             log_path=None)
    ent = np.array(list(draw.entity_ids) * 2, dtype=object)
    month = np.array([2026 * 12 + 2] * 5 + [2026 * 12 + 3] * 5)       # March, then April
    mask = audited_rows(ent, month, [draw])
    assert mask.tolist() == [True] * 5 + [False] * 5


def test_horvitz_thompson_recall_hand_value_and_unbiasedness():
    # Below the cut: 1,000 entities, 50 of them positive (5%). Queue: 50 positives.
    # Audit 200 at random -> expected 10 positives -> estimate 0.05 * 1000 = 50 missed
    # -> recall at capacity = 50 / (50 + 50) = 0.5.
    rng = np.random.default_rng(4)
    below_pos = np.zeros(1000, bool)
    below_pos[rng.choice(1000, 50, replace=False)] = True
    scores = pd.Series(rng.normal(size=1000), index=[f"b{i}" for i in range(1000)])
    estimates = []
    for seed in range(400):
        draw = draw_audit_sample(scores, cut=10.0, n=200, seed=seed, run_id="r", queue="q", period="2026-01",
                                 log_path=None)
        idx = np.array([int(e[1:]) for e in draw.entity_ids])
        y = np.r_[below_pos[idx].astype(float), np.ones(50)]
        aud = np.r_[np.ones(200, bool), np.zeros(50, bool)]
        s = audit_summary(y, np.r_[scores.to_numpy()[idx], np.full(50, 99.0)], aud, ~aud, [draw])
        estimates.append(s["estimated_positives_below_cut"]["estimate"])
    assert np.mean(estimates) == pytest.approx(50, rel=0.03)      # HT is unbiased
    exact = audit_summary(np.r_[np.ones(10), np.zeros(190), np.ones(50)], np.zeros(250),
                          np.r_[np.ones(200, bool), np.zeros(50, bool)], np.r_[np.zeros(200, bool), np.ones(50, bool)],
                          [draw])
    assert exact["recall_at_capacity"]["estimate"] == pytest.approx(0.5)
    assert exact["recall_at_capacity"]["ci_low"] < 0.5 < exact["recall_at_capacity"]["ci_high"]


def test_audit_requirement_threshold():
    assert audit_requirement(30)["sufficient"] and not audit_requirement(29)["sufficient"]
    assert "R-07" in audit_requirement(0)["reason"]


# --- use in the fusion rule re-check -------------------------------------------

def _review_fixture():
    from tests.test_fusion_review import EVAL, OOT, VAL, _labels, _null, _positives

    pos = _positives(2)
    z = {"iforest": np.where(pos, 6.0 + _null(3), _null(4)), "vae": _null(5)}
    return z, pos, dict(val_mask=VAL, eval_mask=EVAL, oot_mask=OOT, labels=_labels(pos))


def test_labels_without_a_random_audit_cannot_change_the_fusion_rule():
    from src.models.fusion_review import ReviewPolicy, render_review_markdown, review_fusion_rule

    z, pos, kw = _review_fixture()
    none = {"sufficient": False, "reason": "only 3 randomly audited entities (R-07)",
            "audited_mask": np.zeros(pos.size, bool)}
    review = review_fusion_rule(z, "mean", **kw, policy=ReviewPolicy(n_boot=200), audit=none)
    assert (review["recommendation"]["action"], review["recommendation"]["evidence"]) == ("keep", "labels_unaudited")
    # The same data with a sufficient audit reaches the evidence-based switch.
    rng = np.random.default_rng(1)
    ok = {"sufficient": True, "reason": "ok", "audited_mask": rng.uniform(size=pos.size) < 0.2}
    review = review_fusion_rule(z, "mean", **kw, policy=ReviewPolicy(n_boot=200), audit=ok)
    assert review["recommendation"]["action"] == "disable_fusion"
    assert review["labelled"]["audited"]["ap"]["iforest"] > review["labelled"]["audited"]["ap"]["vae"]
    assert "Auditoría aleatoria" in render_review_markdown(review)


def test_fusion_review_reports_power_and_calls_a_small_sample_underpowered():
    from src.models.fusion_review import ReviewPolicy, render_review_markdown, review_fusion_rule

    z, pos, kw = _review_fixture()
    review = review_fusion_rule(z, "mean", **kw, policy=ReviewPolicy(n_boot=200))
    power = review["labelled"]["power"]
    # ~40 positive episodes: a 0.02 recall difference is far below what 40 cases can show.
    assert power["status"] == "underpowered" and power["mdd_at_80_power"] > 0.1
    assert "Potencia" in render_review_markdown(review)


def test_default_check_decision_reports_power():
    from src.evaluation.default_check import decision_power

    ref = np.linspace(0.2, 0.4, 10)
    per = {"ref": ref, "alt": ref + np.array([0.05, -0.05] * 5)}
    # Paired differences +-0.05 alternating: sd = sqrt(10 * 0.0025 / 9) = 0.05270;
    # MDD = 0.9947 * 0.05270 = 0.0524 (hand value from the paired-t test above).
    power = decision_power(per, "ref")
    assert power["mdd_at_80_power"] == pytest.approx(0.0524, abs=5e-4)
    assert power["status"] == "underpowered" and power["n"] == 10


# --- sample size for the 0.02 margin (gap 22) ----------------------------------------

def test_n_two_proportions_hand_value_with_holm_first_step():
    # m = 5 challengers (4 fusion rules + 2 singles - the configured one), alpha/m = 0.01:
    # z_0.995 = 2.5758, z_0.8 = 0.8416 -> (3.4174)^2 * 2 * 0.25 / 0.02^2 = 14598.6 -> 14599 positives.
    assert n_two_proportions(0.5, 0.02, m=5) == 14599
    # One comparison: (1.9600 + 0.8416)^2 * 0.5 / 0.0004 = 9811.2 -> 9812.
    assert n_two_proportions(0.5, 0.02) == 9812
    # Consistent with the MDD the run already prints: at that n the MDD is the margin.
    assert mdd_two_proportions(0.5, 9812) == pytest.approx(0.02, abs=1e-5)


def test_n_paired_proportions_reaches_80_percent_power_by_simulation():
    psi, delta = 0.10, 0.02
    n = int(n_paired_proportions(psi, delta))
    # Connor (1987): (1.96*sqrt(.1) + 0.8416*sqrt(.1 - .0004))^2 / .0004 = 1959.7 -> 1960.
    assert n == 1960
    # Oracle: McNemar's z test on simulated paired outcomes with that discordance and gap.
    rng = np.random.default_rng(0)
    cells = rng.multinomial(n, [(psi + delta) / 2, (psi - delta) / 2, 1 - psi], size=20000)
    b, c = cells[:, 0], cells[:, 1]
    z = (b - c) / np.sqrt(b + c)
    assert np.mean(np.abs(z) > stats.norm.ppf(0.975)) == pytest.approx(0.80, abs=0.02)
    # A discordance below the gap is impossible (the gap is made of discordant pairs).
    assert np.isnan(n_paired_proportions(0.01, 0.02))


def test_sample_size_plan_without_labels_is_an_upper_bound_and_converts_to_cases():
    blind = sample_size_plan(recall=None, m=1)
    assert blind["recall_assumed"] == 0.5 and blind["independent"]["reviewed_cases_needed"] is None
    # Any other recall has a smaller binomial variance, so needs fewer positives.
    assert n_two_proportions(0.8, 0.02) < blind["independent"]["positives_needed"]
    # Pairing on the same positives always needs fewer than independent arms at these discordances.
    assert all(r["positives_needed"] < blind["independent"]["positives_needed"] for r in blind["paired"])
    # 1960 positives at 2% prevalence among reviewed cases -> 98,000 reviewed cases.
    plan = sample_size_plan(recall=0.6, m=1, prevalence=0.02, discordance=0.10, n_positives=40)
    row = next(r for r in plan["paired"] if r["discordance"] == 0.10)
    assert row["observed"] and row["positives_needed"] == 1960 and row["reviewed_cases_needed"] == 98000


def test_discordance_is_the_share_of_positives_queued_by_exactly_one_arm():
    from src.models.fusion_review import _discordance

    positive = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], bool)
    rule = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0], bool)
    near = rule.copy()
    near[5] = True                                   # 1 of 10 positives differs
    far = rule.copy()
    far[[0, 1, 6]] = [False, False, True]            # 3 of 10 positives differ
    far[11] = True                                   # a negative difference does not count
    assert _discordance({"mean": rule, "max": near, "vae": far}, positive, "mean") == pytest.approx(0.3)
    assert _discordance({"mean": rule, "max": near}, np.zeros(12, bool), "mean") is None


def test_fusion_review_prints_the_sample_size_plan_with_and_without_labels():
    from src.models.fusion_review import ReviewPolicy, render_review_markdown, review_fusion_rule

    z, pos, kw = _review_fixture()
    blind = review_fusion_rule(z, "mean", **{**kw, "labels": None}, policy=ReviewPolicy(n_boot=50))
    md = render_review_markdown(blind)
    assert "## Potencia y tamaño de muestra" in md and "14.599" in md      # m=5, recall 0.5 assumed
    labelled = review_fusion_rule(z, "mean", **kw, policy=ReviewPolicy(n_boot=50))
    plan = labelled["sample_size"]
    assert plan["n_positives_now"] == labelled["labelled"]["n_positive_episodes"]
    assert plan["prevalence"] == labelled["labelled"]["prevalence"]
    assert "(observada)" in render_review_markdown(labelled)


# --- decision visuals -----------------------------------------------------------

def test_monthly_alert_rates_hand_values():
    from src.reporting.decision_visuals import monthly_alert_rates

    months = ["2026-01-01"] * 10 + ["2026-02-01"] * 4
    flagged = np.r_[np.array([1, 1] + [0] * 8, bool), np.zeros(4, bool)]
    (m1, n1, r1, lo1, hi1), (m2, n2, r2, lo2, hi2) = monthly_alert_rates(months, flagged)
    assert (m1, n1, r1) == ("2026-01", 10, 0.2)
    assert lo1 == pytest.approx(0.0567, abs=5e-4) and hi1 == pytest.approx(0.5098, abs=5e-4)   # Wilson 2/10
    assert (m2, n2, r2, lo2) == ("2026-02", 4, 0.0, 0.0)


def test_threshold_target_rate_follows_the_calibration_method():
    from main import _threshold_target_rate

    assert _threshold_target_rate({"method": "pot", "target_far": 1e-3}) == pytest.approx(1e-3)
    assert _threshold_target_rate({"method": "percentile", "percentile": 99.0}) == pytest.approx(0.01)


def test_bootstrap_band_collapses_on_identical_replicates_and_widens_with_noise():
    from src.reporting.decision_visuals import bootstrap_band

    same = np.tile([0.1, 0.4, 0.8], (6, 1))
    mean, lo, hi = bootstrap_band(same)
    assert mean == pytest.approx([0.1, 0.4, 0.8]) and lo == pytest.approx(mean) and hi == pytest.approx(mean)
    noisy = same + np.random.default_rng(0).normal(0, 0.1, same.shape)
    _, lo2, hi2 = bootstrap_band(noisy)
    assert np.all(hi2 - lo2 > 0.02)


def test_recall_curve_known_ranks():
    from src.evaluation.default_check import CAPACITIES, recall_curve

    scores = pd.Series(np.arange(100, 0, -1, dtype=float), index=[f"e{i}" for i in range(100)])  # e0 highest
    planted = ["e0", "e3", "e15", "e60"]     # ranks 1, 4, 16, 61
    # top 1%: e0 -> 1/4; 2%: e0,e1 -> 1/4; 5%: +e3 -> 2/4; 10%: 2/4; 20%: +e15 -> 3/4
    assert dict(zip(CAPACITIES, recall_curve(scores, planted))) == {0.01: 0.25, 0.02: 0.25, 0.05: 0.5,
                                                                     0.10: 0.5, 0.20: 0.75}


def test_figures_are_written_or_refused_never_empty(tmp_path):
    from src.reporting.decision_visuals import (alert_rate_by_month, conformal_qq, forest_plot,
                                                recall_capacity_curve)

    rng = np.random.default_rng(1)
    z = {"iforest": -np.log(rng.uniform(size=300)), "vae": -np.log(rng.uniform(size=300))}
    assert conformal_qq(z, np.ones(300, bool), str(tmp_path / "qq.png"))
    assert conformal_qq(z, np.zeros(300, bool), str(tmp_path / "none.png")) is None
    assert recall_capacity_curve([0.01, 0.05], {"a": rng.uniform(size=(5, 2))}, str(tmp_path / "rc.png"))
    assert recall_capacity_curve([0.01, 0.05], {"a": rng.uniform(size=(1, 2))}, str(tmp_path / "x.png")) is None
    comps = {"alt": {"mean_diff": 0.03, "ci_low": 0.01, "ci_high": 0.05, "p_holm": 0.02}}
    assert forest_plot(comps, "ref", str(tmp_path / "fp.png"))
    assert alert_rate_by_month(["2026-01"] * 5, np.zeros(5, bool), float("nan"), str(tmp_path / "a.png")) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fp.png", "qq.png", "rc.png"]


def test_figure_links_are_relative_to_the_markdown_file(tmp_path):
    from src.reporting.decision_visuals import append_figure_links, figure_links_md

    assert figure_links_md([]) == ""
    md = tmp_path / "reports" / "r.md"
    md.parent.mkdir()
    md.write_text("# R\n", encoding="utf-8")
    fig = tmp_path / "reports" / "figures" / "a.png"
    append_figure_links(str(md), [("A plot", str(fig))])
    assert md.read_text(encoding="utf-8").endswith("- [A plot](figures/a.png)\n")
    append_figure_links(str(tmp_path / "missing.md"), [("A", str(fig))])  # no file -> no-op
    assert not (tmp_path / "missing.md").exists()


def test_decision_figures_are_not_filed_as_preprocessing_diagnostics():
    from src.reporting.report import _FIGURE_GROUP_FALLBACK, _group_figures

    names = ["default_check_recall_capacity.png", "oot_conformal_qq.png",
             "fusion_rule_forest.png", "alert_rate_by_month_vae.png", "age_hist.png"]
    groups = _group_figures([{"path": f"/x/{n}"} for n in names])
    assert [f["path"] for f in groups[_FIGURE_GROUP_FALLBACK]] == ["/x/age_hist.png"]


def test_entity_stability_counts_refits_not_rows():
    from src.evaluation.refit_stability import entity_stability

    # rows 0,1 -> entity a; 2 -> b; 3 -> c. a has two rows in refit 1 but counts once.
    ents = ["a", "a", "b", "c"]
    f = entity_stability([[0, 1], [0, 2], [1, 3]], ents, detector="iforest").set_index("entity")
    assert f.loc["a", "refits_in_top_k"] == 3 and f.loc["a", "stability_flag"] == "stable"
    assert f.loc["b", "inclusion_frequency"] == pytest.approx(1 / 3)
    assert f.loc["b", "stability_flag"] == "unstable"
    # Wilson 1/3 at n=3: hand value 0.0615-0.7923
    assert f.loc["b", "ci_low"] == pytest.approx(0.0615, abs=1e-3)
    assert f.loc["b", "ci_high"] == pytest.approx(0.7923, abs=1e-3)
    assert set(f.index) == {"a", "b", "c"}  # never-in-top-K entities are not cases


def test_stability_by_case_skips_detectors_that_did_not_run(tmp_path):
    import json

    from src.evaluation.refit_stability import stability_by_case, write_stability_by_case

    blocks = {"iforest": {"status": "EXECUTED", "top_k_rows": [[0], [0]]},
              "vae": {"status": "UNAVAILABLE", "reason": "x"}}
    f = stability_by_case(blocks, ["a", "b"])
    assert list(f["detector"]) == ["iforest"] and list(f["entity"]) == ["a"]
    paths = write_stability_by_case(f, str(tmp_path))
    assert json.loads(open(paths["json"]).read())["flags_by_detector"] == {"iforest": {"stable": 1}}
    assert stability_by_case({"vae": blocks["vae"]}, ["a"]).empty


def test_refit_top_k_rows_reproduce_the_reported_jaccard(monkeypatch):
    """Oracle: the per-refit rows exported for per-case stability give back the suite's own pairwise Jaccard."""
    pytest.importorskip("ifvae_diag")
    from src.evaluation import ifvae_diagnostic as d

    class Seeded:
        def __init__(self, random_state, **_):
            self.rng = np.random.default_rng(random_state)

        def fit(self, x, **_):
            return self

        def score_samples(self, x):
            return x[:, 0] + self.rng.normal(0, 0.5, len(x))

    monkeypatch.setattr(d, "_refit_tmp_root", lambda cls: None)
    monkeypatch.setattr(d, "_drop_tmp", lambda root: None)
    x = np.linspace(0, 3, 60).reshape(-1, 1)
    r = d._seeded_refit_stability(Seeded, object(), [], x, x, (1, 2, 3), 10)
    sets = [set(rows) for rows in r["top_k_rows"]]
    assert all(len(s) == 10 for s in sets)
    j01 = len(sets[0] & sets[1]) / len(sets[0] | sets[1])
    assert r["pairwise_jaccard"][0][1] == pytest.approx(j01)
