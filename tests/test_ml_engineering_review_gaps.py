"""Review gaps R-03, R-04, R-05 and R-12 (docs/modeling_review_2026-11-30.md).

Data sources / inputs: seeded in-memory arrays and frames; tiny VAEs fitted in
temporary directories.
Created: 2026-11-30

Every test fails on the code before this change: metric keys were ``oot_*``
on the test block, the unsupervised headline was silhouette / CH / jitter
stability, the tuned VAE shipped without a default comparison, and transform
plots read the full panel.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
import pytest
import yaml

import main
from src.evaluation.validity_headline import attach_validity, validity_evidence
from src.models._reference_gate import beats_reference, paired_bootstrap_gain, paired_unit_gain
from src.reporting import report


# --------------------------------------------------------------------------- #
# R-03: test-block metrics are named test_*, all-row metrics in_sample_*.      #
# --------------------------------------------------------------------------- #
def _ranked_on_test_only(n=200, seed=0):
    """Scores rank positives first on the test rows and last on the rest."""
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.2).astype(int)
    test = np.zeros(n, bool)
    test[-60:] = True
    scores = np.where(labels == 1, 1.0, 0.0) + rng.random(n) * 0.1
    scores[~test] = -scores[~test]          # anti-ranked outside the test block
    return labels, scores, test


def test_model_metrics_reads_test_block_and_names_it_test():
    labels, scores, test = _ranked_on_test_only()
    X = np.random.default_rng(1).normal(size=(len(labels), 3))
    m = main._model_metrics(True, labels, scores, test, X)
    assert m["test_roc_auc"] == pytest.approx(1.0)
    assert m["in_sample_roc_auc"] < 0.8      # training rows included -> different number
    assert not [k for k in m if k.startswith(("oot_", "overall_"))]


def test_by_type_breakdown_uses_test_rows_and_key():
    labels, scores, test = _ranked_on_test_only()
    types = np.where(labels == 1, "global", "normal")
    X = np.zeros((len(labels), 2))
    m = main._model_metrics(True, labels, scores, test, X, label_types=types)
    assert m["test_by_type"]["global"]["n_positive"] == int(labels[test].sum())
    assert "oot_by_type" not in m


def test_prefix_split_keeps_alert_rate_out_of_test_group_and_reads_legacy_keys():
    groups = report._metric_prefix_split(
        {"test_alert_rate": 0.01, "oot_pr_auc": 0.3, "overall_roc_auc": 0.9, "test_mcc": 0.2})
    assert groups["test"] == {"pr_auc": 0.3, "mcc": 0.2}
    assert groups["in_sample"] == {"roc_auc": 0.9}
    assert groups["other"] == {"test_alert_rate": 0.01}


@pytest.mark.parametrize("key,scope", [("test_by_type", "bloque de test"),
                                       ("by_type", "dentro de muestra")])
def test_by_type_scope_label_names_the_rows(key, scope):
    block = {"global": {"n_positive": 3, "recall_at_1pct": 0.5}}
    label, rows = report._by_type_rows({key: block})
    assert scope in label and "fuera de tiempo" not in label
    assert rows[0][0] == "global"


def test_supervised_card_headline_is_test_block_not_shape_diagnostics():
    spec = {"metrics": {"test_roc_auc": 0.91, "test_pr_auc": 0.4, "unsup_silhouette": 0.7}}
    tiles = report._model_headline_tiles_html(spec)
    assert "ROC-AUC" in tiles and "bloque de test" in tiles
    assert "Silueta" not in tiles


# --------------------------------------------------------------------------- #
# R-05: unsupervised headline = refit Jaccard + planted recall.                #
# --------------------------------------------------------------------------- #
_UNSUP = {"unsup_silhouette": 0.8, "unsup_calinski_harabasz": 120.0,
          "unsup_rank_stability": 0.99, "unsup_n_flagged": 50}


def _tile_row(card_html: str) -> str:
    m = re.search(r"<div class='tile-row'>.*?</div></div></div>", card_html, re.S)
    return m.group(0) if m else ""


def test_unsupervised_card_headlines_validity_and_demotes_shape_metrics():
    spec = {"metrics": dict(_UNSUP),
            "validity": {"refit_topk_jaccard": 0.62, "refit_top_k": 30, "refit_n": 3,
                         "planted_macro_recall": 0.47, "planted_chance_recall": 0.05, "planted_n": 10}}
    card = report._model_card_html("iforest", spec)
    head, _, rest = card.partition("Diagnósticos de forma")
    tiles = _tile_row(head)
    assert "0.62" in tiles and "0.47" in tiles and "azar" in tiles
    assert "Silueta" not in tiles and "Calinski" not in tiles
    assert "no son medidas de validez" in rest and "Silueta" in rest
    # No good/serious verdict on a shape diagnostic.
    assert report._badge_for("silhouette", 0.99) is None


def test_unsupervised_card_without_evidence_says_so_instead_of_showing_silhouette():
    card = report._model_card_html("vae", {"metrics": dict(_UNSUP)})
    head = card.partition("Diagnósticos de forma")[0]
    assert report._NO_VALIDITY_NOTE[:40] in head
    assert "tile-row" not in head


def test_markdown_report_lists_shape_diagnostics_apart(tmp_path):
    ctx = {"models": {"iforest": {"metrics": dict(_UNSUP), "best_params": {},
                                  "validity": {"refit_topk_jaccard": 0.55, "refit_top_k": 10,
                                               "refit_n": 3}}}}
    md = report._build_markdown(ctx, str(tmp_path))
    main_block = md.split("**Métricas principales**")[1].split("**")[0]
    assert "Jaccard" in main_block and "Silueta" not in main_block
    assert "**Diagnósticos de forma (no son medidas de validez)**" in md


def _check(summary):
    return {"n_plantings": 10, "summary": summary}


def test_validity_evidence_picks_the_shipped_arm_and_skips_failed_stability():
    stability = {"iforest": {"status": "EXECUTED", "mean_jaccard": 0.6, "top_k": 20, "refits": 3},
                 "vae": {"status": "UNAVAILABLE", "reason": "x"}}
    summary = {"iforest_untransformed": {"macro_recall": 0.7, "chance_recall": 0.05},
               "iforest_shared": {"macro_recall": 0.2, "chance_recall": 0.05},
               "vae": {"macro_recall": 0.4, "chance_recall": 0.05}}
    ev = validity_evidence(["iforest", "vae", "fusion"], stability, _check(summary), "shared")
    assert ev["iforest"]["planted_macro_recall"] == 0.2          # the configured view, not the best arm
    assert ev["iforest"]["refit_topk_jaccard"] == 0.6
    assert "refit_topk_jaccard" not in ev["vae"] and ev["vae"]["planted_macro_recall"] == 0.4
    assert "fusion" not in ev


def test_attach_validity_writes_into_specs_only_when_evidence_exists():
    specs = {"iforest": {"metrics": {}}, "fusion": {"metrics": {}}}
    attach_validity(specs, None, _check({"iforest_untransformed": {"macro_recall": 0.3,
                                                                   "chance_recall": 0.05}}),
                    "untransformed")
    assert specs["iforest"]["validity"]["planted_n"] == 10
    assert "validity" not in specs["fusion"]


# --------------------------------------------------------------------------- #
# R-04: tuned VAE must beat the default by > 1 paired SE.                      #
# --------------------------------------------------------------------------- #
def test_paired_unit_gain_matches_hand_computation():
    g = paired_unit_gain(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0]), sign=-1.0)
    assert g["gain"] == pytest.approx(2.0)                 # minimise: lower tuned loss = gain
    assert g["se"] == pytest.approx(1.0 / np.sqrt(3))
    assert beats_reference(g, 1.0) and not beats_reference(g, 4.0)


def test_identical_models_never_beat_reference():
    s = np.random.default_rng(0).random(100)
    g = paired_bootstrap_gain(lambda x, _y: float(np.median(x)), s, s.copy(), sign=-1.0)
    assert g["gain"] == 0.0 and not beats_reference(g, 1.0)
    assert not beats_reference(paired_unit_gain(np.ones(1), np.zeros(1), 1.0), 1.0)  # SE undefined


def test_bootstrap_gain_detects_a_real_supervised_improvement():
    from src.models.vae import _supervised_score

    rng = np.random.default_rng(3)
    y = (rng.random(400) < 0.15).astype(float)
    good = y + rng.normal(0, 0.3, 400)
    bad = rng.normal(0, 1, 400)
    g = paired_bootstrap_gain(lambda s, yy: _supervised_score(yy, s, None), good, bad, 1.0, y=y)
    assert g["gain"] > 0.3 and beats_reference(g, 1.0)


def _tune(tmp_path, margin):
    from src.models.vae import VAEDetector, tune_vae

    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 5)).astype(np.float32)
    valid = np.zeros(240, bool)
    valid[-60:] = True
    d = str(tmp_path)
    tune_vae(X, n_trials=1, valid_mask=valid, random_state=0, max_epochs=2,
             storage="sqlite:///" + os.path.join(d, "s.db").replace("\\", "/"),
             best_params_path=os.path.join(d, "b.yaml"), model_out=os.path.join(d, "m.pt"),
             checkpoint_dir=os.path.join(d, "ck"), early_stopping_patience=None,
             reference_params={"latent_dim": 2, "hidden_dim": 8, "n_layers": 1},
             reference_margin_se=margin)
    return VAEDetector.load(os.path.join(d, "m.pt")), yaml.safe_load(open(os.path.join(d, "b.yaml")))


def test_tune_vae_deploys_default_when_gain_is_within_noise(tmp_path):
    det, payload = _tune(tmp_path, margin=1e9)      # no gain can clear a 1e9-SE margin
    assert det.latent_dim == 2                        # the default (search space starts at 4)
    gate = payload["reference_gate"]
    assert gate["deployed"] == "reference_default" and gate["objective"] == "elbo"
    # 60 validation rows -> 60 one-row units, so the SE is defined (one 256-row unit was not).
    assert gate["n_units"] == 60 and np.isfinite(gate["se"]) and gate["se"] > 0


def test_tune_vae_deploys_tuned_when_gain_clears_margin(tmp_path):
    det, payload = _tune(tmp_path, margin=-1e9)
    assert det.latent_dim >= 4 and payload["reference_gate"]["deployed"] == "tuned"


# --------------------------------------------------------------------------- #
# R-12: transform diagnostics plots read train rows only.                      #
# --------------------------------------------------------------------------- #
def test_transform_diagnostics_plot_only_train_rows(monkeypatch):
    import src.preprocessing as pre

    seen = {}
    monkeypatch.setattr(pre, "compute_transform_diagnostics",
                        lambda frame, schema, random_state: seen.setdefault("diag", frame) is None)
    monkeypatch.setattr(pre, "recommend_transform", lambda diag: pd.DataFrame())
    monkeypatch.setattr(pre, "plot_transform_diagnostics",
                        lambda frame, schema, random_state: seen.setdefault("plot", frame) is None and [])
    df = pd.DataFrame({"x": np.arange(10.0)})
    train = np.arange(10) < 6
    figures: list = []

    class _Cfg:
        seed = 0

    import logging
    main._transform_diagnostics_phase(df, train, None, _Cfg, figures, logging.getLogger("t"))
    assert list(seen["plot"].index) == list(range(6))
    assert list(seen["diag"].index) == list(range(6))


def test_fused_model_reads_its_own_rule_arm_only_in_fusion_runs():
    summary = {"iforest_untransformed": {"macro_recall": 0.3, "chance_recall": 0.05},
               "fusion_max": {"macro_recall": 0.5, "chance_recall": 0.05},
               "fusion_cauchy": {"macro_recall": 0.4, "chance_recall": 0.05}}
    ev = validity_evidence(["iforest", "fusion"], None, _check(summary), "untransformed", "cauchy")
    assert ev["fusion"]["planted_macro_recall"] == 0.4             # the run's rule, not the best rule
    ev = validity_evidence(["iforest", "fusion"], None, _check(summary), "untransformed")
    assert "fusion" not in ev
