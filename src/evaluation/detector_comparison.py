"""Every run: VAE vs ECOD (with the Isolation Forest as reference), so the user can choose.

Data sources / inputs: per-row scores of each detector, the validation/OOT masks,
entity ids and, when the run has them, row-level ground-truth labels.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — first version; writes detector_comparison.{json,md}.

What it can and cannot say
--------------------------
With labels (synthetic runs, or reviewed labels) it measures detection quality:
OOT P95 entity recall and entity PR-AUC, with a paired entity bootstrap CI for
the VAE − ECOD difference. Without labels (a normal real-data run) it can only
report agreement and drift; it then says so and falls back to the recorded
offline evidence instead of pretending to measure quality.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

CANDIDATES = ("vae", "ecod")
QUEUE_PCT = 95.0
_BOOT = 500

PROS_CONS = {
    "vae": {
        "pros": ["Models joint structure, so in principle it can see dependency/contextual anomalies.",
                 "Per-variable reconstruction explanations already exist in the report."],
        "cons": ["Many hyperparameters; label-free tuning cannot verify them (macrOData, KDD'26: deep "
                 "detectors trail classical ones mainly through hyperparameter sensitivity).",
                 "Reconstruction error can reconstruct anomalies too (Angiulli et al., Mach. Learn. 2023).",
                 "Synthetic benchmark (20 seeds): OOT P95 recall 0.04 vs chance 0.05.",
                 "Slow to train; GPU nondeterminism; heavier artifacts."],
    },
    "ecod": {
        "pros": ["No hyperparameters: nothing to tune, same result every run (Li et al., IEEE TKDE 2023).",
                 "Exact per-column explanation (each column's tail term).",
                 "Tail probabilities are rank-based (robust to scaling); linear time.",
                 "Synthetic benchmark (20 seeds): OOT P95 recall 0.23 (collective 0.85)."],
        "cons": ["Treats columns independently: blind to dependency and contextual anomalies.",
                 "An anomaly that is moderate on many columns can outrank one extreme column."],
    },
}


def entity_max(scores, entity_ids, rows) -> pd.Series:
    return pd.Series(np.asarray(scores, float)[rows]).groupby(np.asarray(entity_ids)[rows]).max()


def _queue(entity_scores: pd.Series) -> set:
    cut = np.percentile(entity_scores.to_numpy(), QUEUE_PCT)
    return set(entity_scores.index[entity_scores.to_numpy() >= cut])    # ties included


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else float("nan")


def _detector_row(name, scores, val, oot, ents, truth) -> dict:
    s = np.asarray(scores, float)
    p95_val = np.percentile(s[val], QUEUE_PCT)
    row = {"detector": name, "oot_share_above_val_p95": float(np.mean(s[oot] > p95_val))}
    if truth is not None and truth.any():
        queue = _queue(entity_max(s, ents, oot))
        positives = set(truth.index[truth.to_numpy()])
        row["oot_p95_entity_recall"] = len(queue & positives) / len(positives)
        es = entity_max(s, ents, oot).reindex(truth.index)
        row["oot_entity_pr_auc"] = float(average_precision_score(truth.to_numpy(), es.to_numpy()))
    return row


def _truth(labels, ents, oot):
    if labels is None:
        return None
    y = pd.Series(np.asarray(labels, bool)[oot]).groupby(np.asarray(ents)[oot]).max()
    return y if y.any() else None


def _paired_pr_auc_ci(a, b, ents, oot, truth, seed=0) -> dict:
    ea = entity_max(a, ents, oot).reindex(truth.index).to_numpy()
    eb = entity_max(b, ents, oot).reindex(truth.index).to_numpy()
    y = truth.to_numpy()
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].any() and not y[idx].all():
            diffs.append(average_precision_score(y[idx], ea[idx]) - average_precision_score(y[idx], eb[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"vae_minus_ecod": float(np.mean(diffs)), "ci95": [float(lo), float(hi)], "reps": len(diffs)}


def compare_detectors(scores: Mapping[str, np.ndarray], val_mask, oot_mask, entity_ids,
                      labels=None) -> dict:
    """Per-detector drift/quality rows, pairwise agreement and a recommendation."""
    val, oot = np.asarray(val_mask, bool), np.asarray(oot_mask, bool)
    truth = _truth(labels, entity_ids, oot)
    rows = [_detector_row(n, s, val, oot, entity_ids, truth) for n, s in scores.items()]
    queues = {n: _queue(entity_max(s, entity_ids, oot)) for n, s in scores.items()}
    names = list(scores)
    agreement = [{"pair": f"{a}~{b}", "oot_row_spearman": float(spearmanr(
                      np.asarray(scores[a])[oot], np.asarray(scores[b])[oot]).statistic),
                  "p95_entity_jaccard": _jaccard(queues[a], queues[b])}
                 for i, a in enumerate(names) for b in names[i + 1:]]
    result = {"labels_available": truth is not None, "detectors": rows, "agreement": agreement,
              "pros_cons": PROS_CONS}
    if truth is not None:
        result["paired_pr_auc"] = _paired_pr_auc_ci(scores["vae"], scores["ecod"], entity_ids, oot, truth)
    result["recommendation"] = recommend(result)
    return result


def recommend(result: dict) -> dict:
    ci = result.get("paired_pr_auc", {}).get("ci95")
    if ci is None:
        return {"choice": "ecod", "basis": "offline evidence (no labels in this run)",
                "why": "This run has no labels, so it cannot measure which detector finds more anomalies. "
                       "The recorded evidence (synthetic 20-seed benchmark; ADBench; macrOData) favours "
                       "ECOD. Confirm on the real panel with the planted-anomaly check before switching."}
    if ci[0] > 0:
        return {"choice": "vae", "basis": "this run's labels",
                "why": f"VAE entity PR-AUC is higher than ECOD's, 95% CI of the difference {ci[0]:+.3f} to {ci[1]:+.3f}."}
    if ci[1] < 0:
        return {"choice": "ecod", "basis": "this run's labels",
                "why": f"ECOD entity PR-AUC is higher than the VAE's, 95% CI of VAE−ECOD {ci[0]:+.3f} to {ci[1]:+.3f}."}
    return {"choice": "ecod", "basis": "tie on this run's labels; simplicity breaks it",
            "why": f"No measurable difference (CI {ci[0]:+.3f} to {ci[1]:+.3f}); ECOD needs no tuning and "
                   "explains itself per column. This tie-break is a stated preference, not a measurement."}


def write_comparison(result: dict, out_dir) -> tuple[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js, md = out / "detector_comparison.json", out / "detector_comparison.md"
    js.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
    md.write_text(to_markdown(result), encoding="utf-8")
    return str(js), str(md)


def to_markdown(result: dict) -> str:
    rec = result["recommendation"]
    lines = ["# VAE vs ECOD (this run)", "",
             f"**Recommendation: {rec['choice'].upper()}** ({rec['basis']}). {rec['why']}", "",
             "The fused queue still uses IF + VAE. ECOD runs alongside it for comparison only; making it the "
             "fusion partner is a separate, user-approved change "
             "(docs/deep_learning_architecture_review_2026-11-30.md).", "",
             "This file is one of two pieces of evidence; the planted-anomaly check "
             "(real_data_default_check.md) is the other. The report section \"VAE vs ECOD: las dos "
             "evidencias\" (detector_choice_evidence.json) shows both and which one governs on real data.", "",
             "| Detector | OOT rows above its val P95 (expect ~5%) | OOT P95 entity recall | Entity PR-AUC |",
             "|---|---|---|---|"]
    for r in result["detectors"]:
        lines.append(f"| {r['detector']} | {100 * r['oot_share_above_val_p95']:.1f}% | "
                     f"{_fmt(r.get('oot_p95_entity_recall'))} | {_fmt(r.get('oot_entity_pr_auc'))} |")
    lines += ["", "| Pair | OOT score Spearman | P95 queue Jaccard |", "|---|---|---|"]
    lines += [f"| {a['pair']} | {a['oot_row_spearman']:.2f} | {a['p95_entity_jaccard']:.2f} |"
              for a in result["agreement"]]
    for name, pc in result["pros_cons"].items():
        lines += ["", f"**{name.upper()}** pros: " + " ".join(pc["pros"]), "",
                  f"**{name.upper()}** cons: " + " ".join(pc["cons"])]
    if not result["labels_available"]:
        lines += ["", "_No labels in this run: quality columns are blank by design, not missing._"]
    return "\n".join(lines) + "\n"


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.3f}"
