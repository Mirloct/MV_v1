"""Label-free validity evidence for each model's headline tiles (review R-05).

Data sources / inputs: the IF-VAE diagnostic suite's multi-seed refit
stability block (``diagnostic_suite_result["stability"]``) and the ledger 9.8
planted-anomaly re-check (``run_check``'s result, also written as
``real_data_default_check.json``).

Silhouette, Calinski-Harabasz and jitter rank stability describe the shape of
the score distribution, not whether the detector finds anomalies, so they are
not headline material. The two numbers attached here are the closest
label-free evidence the run has: whether refitting with another seed gives the
same top-k queue, and what share of planted anomalies reach the P95 queue.
Planted recall measures sensitivity to synthetic anomaly types, not
real-world precision (see ``default_check.LIMIT_NOTE``).
"""
from __future__ import annotations

from typing import Mapping, Optional

def _planted_arm(model: str, iforest_view: str, fusion_rule: Optional[str] = None) -> Optional[str]:
    """The default-check arm that scores ``model`` as shipped.

    The fused model has a planted arm (``fusion_<rule>``) only in fusion runs, where
    the default check adds one per rule; pass the run's rule to look it up.
    """
    arms = {"iforest": f"iforest_{iforest_view}", "vae": "vae"}
    if fusion_rule:
        arms["fusion"] = f"fusion_{fusion_rule}"
    return arms.get(model)


def _refit_evidence(block: Optional[Mapping]) -> dict:
    if not block or block.get("status") != "EXECUTED" or block.get("mean_jaccard") is None:
        return {}
    return {"refit_topk_jaccard": float(block["mean_jaccard"]),
            "refit_top_k": block.get("top_k"), "refit_n": block.get("refits")}


def _planted_evidence(check: Optional[Mapping], arm: Optional[str]) -> dict:
    summary = (check or {}).get("summary") or {}
    if arm not in summary:
        return {}
    s = summary[arm]
    return {"planted_macro_recall": float(s["macro_recall"]),
            "planted_chance_recall": float(s["chance_recall"]),
            "planted_n": int(check.get("n_plantings", 0))}


def validity_evidence(models, stability: Optional[Mapping], default_check: Optional[Mapping],
                      iforest_view: str, fusion_rule: Optional[str] = None) -> dict:
    """``{model: {refit_topk_jaccard, ..., planted_macro_recall, ...}}``; models with no evidence are left out."""
    out = {}
    for name in models:
        ev = {**_refit_evidence((stability or {}).get(name)),
              **_planted_evidence(default_check, _planted_arm(name, iforest_view, fusion_rule))}
        if ev:
            out[name] = ev
    return out


def attach_validity(model_specs: dict, stability, default_check, iforest_view: str,
                    fusion_rule: Optional[str] = None) -> dict:
    """Store each model's evidence under ``model_specs[name]['validity']``; returns the evidence."""
    evidence = validity_evidence(model_specs, stability, default_check, iforest_view, fusion_rule)
    for name, ev in evidence.items():
        model_specs[name]["validity"] = ev
    return evidence
