"""VAE-vs-ECOD evidence sheet and the pattern-dominance permutation null.

Data sources / inputs: seeded in-memory frames; hand-built comparison and
planted-check results shaped like detector_comparison / default_check output.
Created: 2026-11-30

(a) detector_comparison.md and real_data_default_check.md disagreed in one
run (ECOD on synthetic OOT labels vs a VAE/ECOD tie on planted anomalies) with
nothing saying which one counts. (b) With the untransformed forest, queues of
global extremes on amounts were called "dominated" and a second pass would
have excluded legitimate anomalies. Each test fails on the code before the fix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import pattern_dominance as pdm
from src.evaluation.detector_evidence import headline, reconcile, to_html, to_markdown
from src.reporting import report

# --------------------------------------------------------------------------- #
# (a) one evidence sheet                                                      #
# --------------------------------------------------------------------------- #
_COMPARISON = {"labels_available": True,
               "recommendation": {"choice": "ecod", "basis": "this run's labels",
                                  "why": "ECOD entity PR-AUC is higher (0.78 vs 0.27)."}}
_CHECK_KEEP = {"decisions": {"second_detector": {
    "verdict": "keep", "reference": "vae", "why": "No arm beats vae by >= 0.02 macro recall."}}}


def test_synthetic_labels_disagreeing_with_planted_check_are_flagged_and_planted_check_governs():
    ev = reconcile(_COMPARISON, _CHECK_KEEP, real_labels=False)
    assert ev["comparison"]["label_kind"] == "synthetic labels"
    assert ev["planted_check"]["choice"] == "vae"
    assert ev["agree"] is False and ev["governs"] == "planted_check"
    assert "DISAGREE" in headline(ev)


def test_real_labels_govern_over_the_planted_check():
    ev = reconcile(_COMPARISON, _CHECK_KEEP, real_labels=True)
    assert ev["governs"] == "comparison" and ev["comparison"]["label_kind"] == "real labels"


def test_inconclusive_planted_check_has_no_choice_and_cannot_govern():
    check = {"decisions": {"second_detector": {"verdict": "inconclusive", "reference": "vae",
                                               "why": "Every arm is at chance."}}}
    ev = reconcile({"labels_available": False, "recommendation": {"choice": "ecod"}}, check, False)
    assert ev["planted_check"]["choice"] is None and ev["agree"] is None
    assert ev["governs"] == "comparison" and ev["comparison"]["label_kind"] == "no labels"


def test_report_shows_both_sources_and_the_real_data_rule(tmp_path):
    ev = reconcile(_COMPARISON, _CHECK_KEEP, real_labels=False)
    md = report._build_markdown({"detector_evidence": ev}, str(tmp_path))
    assert "## VAE vs ECOD: las dos evidencias" in md
    assert "| ECOD |" in md and "KEEP VAE" in md and "Cuál decide con datos reales" in md
    html = to_html(ev)                        # header row + one row per source
    assert html.count("<tr>") == 3 and "synthetic labels" in html
    assert to_markdown(None) == "" and to_html(None) == ""


# --------------------------------------------------------------------------- #
# (b) dominance must beat a permutation null                                  #
# --------------------------------------------------------------------------- #
_COLS = list("abcde")


def _panel(kind: str, seed: int, n: int = 2000):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 5)), columns=_COLS)
    for c in "cde":                          # sparse counts, like most mart columns
        df[c] = rng.poisson(0.05, n).astype(float)
    oot = np.arange(n) >= n // 2
    if kind == "tail":                       # one heavy-tailed amount, no joint pattern
        df["a"] = rng.lognormal(0, 3, n)
    else:                                    # a joint pattern: a AND b high together
        idx = rng.choice(np.flatnonzero(oot), n // 20, replace=False)
        df.loc[idx, ["a", "b"]] = 8.0 + rng.normal(0, 0.2, (len(idx), 2))
    return df, oot


def _run(kind: str, seed: int, tmp_path, n_perm: int = 3):
    df, oot = _panel(kind, seed)
    ref = pdm.robust_reference(df.loc[~oot, _COLS])

    def scorer(frame):                       # the "fitted model": same function on any frame
        z = ((frame[_COLS] - ref["median"]) / ref["scale"]).abs()
        return {"m": (z.sum(axis=1) if kind == "tail" else frame["a"] + frame["b"]).to_numpy()}

    ctx = {"df": df, "numeric": _COLS, "oot_mask": oot, "entities": np.arange(len(df)).astype(str),
           "percentile": 95.0, "reference": ref, "out_dir": str(tmp_path), "run_label": "t",
           "nulls": pdm._lazy_nulls(df, [[c] for c in _COLS], oot, scorer, n_perm, seed)}
    return pdm._one_model("m", scorer(df)["m"], ctx, pdm.DominanceConfig(min_lift=1.0))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_heavy_tail_without_joint_pattern_is_tail_driven_not_dominated(seed, tmp_path):
    r = _run("tail", seed, tmp_path)
    assert r["status"] == "tail_driven", r["reason"]
    assert not (tmp_path / "second_pass_suggestion_m.yaml").exists()   # nothing suggested for exclusion


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_joint_pattern_survives_the_null(seed, tmp_path):
    r = _run("joint", seed, tmp_path)
    assert r["status"] == "dominated"
    assert r["null"]["observed_share"] > max(r["null"]["null_shares"]) + 0.05


def test_without_null_scorer_dominated_stays_and_report_says_untested(tmp_path):
    r = _run("tail", 0, tmp_path, n_perm=0)
    assert r["status"] == "dominated" and r["null"] == {}
    assert "Sin nulo de permutación" in (tmp_path / "pattern_dominance_m.md").read_text(encoding="utf-8")


def test_permutation_keeps_marginals_and_leaves_non_oot_rows_alone():
    df, oot = _panel("joint", 0)
    out = pdm.permute_numeric(df, [[c] for c in _COLS], np.flatnonzero(oot), np.random.default_rng(0))
    pd.testing.assert_frame_equal(out[~oot], df[~oot])
    for c in _COLS:
        assert sorted(out.loc[oot, c]) == sorted(df.loc[oot, c])
    joint_before = ((df.loc[oot, "a"] > 6) & (df.loc[oot, "b"] > 6)).sum()
    joint_after = ((out.loc[oot, "a"] > 6) & (out.loc[oot, "b"] > 6)).sum()
    assert joint_before == 100 and joint_after < 20


def test_derived_column_is_permuted_with_its_source_so_the_null_reproduces_its_tail(tmp_path):
    """avg = amount / count: permuting them apart invents a 'joint pattern' (the 96% false alarm)."""
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({"amount": rng.lognormal(0, 2, n), "count": rng.integers(1, 20, n).astype(float),
                       "c": rng.poisson(0.05, n).astype(float), "d": rng.poisson(0.05, n).astype(float)})
    df["avg"] = df["amount"] / df["count"]
    oot = np.arange(n) >= n // 2
    cols = ["amount", "count", "avg", "c", "d"]
    blocks = pdm.dependence_blocks(df.loc[~oot, cols], rho=0.7)
    assert ["amount", "avg"] in [sorted(b) for b in blocks]
    ref = pdm.robust_reference(df.loc[~oot, cols])

    def scorer(frame):
        z = ((frame[cols] - ref["median"]) / ref["scale"]).abs()
        return {"m": z.sum(axis=1).to_numpy()}

    def run(bl):
        ctx = {"df": df, "numeric": cols, "oot_mask": oot, "entities": np.arange(n).astype(str),
               "percentile": 95.0, "reference": ref, "out_dir": str(tmp_path), "run_label": "t",
               "nulls": pdm._lazy_nulls(df, bl, oot, scorer, 3, 0)}
        return pdm._one_model("m", scorer(df)["m"], ctx, pdm.DominanceConfig(min_lift=1.0))

    assert run(blocks)["status"] == "tail_driven"
    # Control: column-by-column permutation breaks avg = amount / count and calls it a pattern.
    assert run([[c] for c in cols])["status"] == "dominated"


def test_permuting_a_block_keeps_its_rows_together():
    df, oot = _panel("joint", 0)
    out = pdm.permute_numeric(df, [["a", "b"], ["c"], ["d"], ["e"]], np.flatnonzero(oot),
                              np.random.default_rng(0))
    joint = ((out.loc[oot, "a"] > 6) & (out.loc[oot, "b"] > 6)).sum()
    assert joint == 100                                  # (a, b) tuples moved as units
