"""Per-run re-check of the fusion rule on the data actually being scored.

The default rule was chosen on benchmarks (synthetic panels and the ADBench
public datasets; ``docs/score_fusion.md``). Those benchmarks disagree:
``mean`` won on the synthetic panel, while ``cauchy`` and ``max`` won on real
tabular data. So every run re-checks the choice on its own data, and the
output is a recommendation with its evidence. It never switches silently
(AGENTS.md, "Default, then re-check on the real data").

Two levels of evidence:

1. **Label-free diagnostics, every run.** These cover how much the two
   detectors agree, whether the configured rule's fused tail is calibrated on
   this run's validation rows, how far each detector drifted in OOT, and how
   much of each detector's own P95 queue every rule keeps. They describe the
   data. They cannot say which rule finds more real anomalies: agreement is not
   accuracy, so they never trigger a switch on their own.
2. **Reviewed labels, when gate 4.5 authorises them.** Every rule and each
   single detector is scored on labelled test + OOT rows. These rows are out of
   sample for both the detectors and the calibration. The primary metric is
   average precision. A switch is recommended only if the best alternative beats
   the configured rule with a Bonferroni-adjusted paired bootstrap interval
   whose lower bound is above zero. The bootstrap resamples whole entities,
   because a panel's rows are not independent. It also needs at least
   ``min_positive_episodes`` independent positive episodes. Otherwise the
   recommendation is to keep the configured rule, and the reason is stated.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from src.models.fusion import FUSION_RULES, fuse_surprisals, tail_exceedance

__all__ = ["ReviewPolicy", "review_fusion_rule", "render_review_markdown", "write_review"]

SINGLE = ("iforest", "vae")


@dataclass(frozen=True)
class ReviewPolicy:
    """Pre-registered decision rule; changing it is a methodology change, not a tuning knob."""

    min_positive_episodes: int = 20
    n_boot: int = 1000
    alpha: float = 0.05
    capacity_share: float = 0.05
    seed: int = 42


def _label_free(surprisals: Mapping[str, np.ndarray], rule: str, val: np.ndarray, oot: np.ndarray) -> dict:
    """What the data looks like to the fusion, without labels."""
    rho = float(spearmanr(surprisals["iforest"][oot], surprisals["vae"][oot]).statistic) if oot.any() else float("nan")
    tail_share = {r: float(np.mean(fuse_surprisals({n: z[val] for n, z in surprisals.items()}, r) > np.log(100)))
                  for r in FUSION_RULES}
    k = max(1, int(np.ceil(0.05 * oot.sum())))
    order = {n: set(np.flatnonzero(oot)[np.argsort(-z[oot], kind="stable")[:k]]) for n, z in surprisals.items()}
    keeps = {}
    for r in FUSION_RULES:
        f = fuse_surprisals(surprisals, r)
        top = set(np.flatnonzero(oot)[np.argsort(-f[oot], kind="stable")[:k]])
        keeps[r] = {n: round(len(top & order[n]) / k, 3) for n in SINGLE}
    return {"spearman_iforest_vae_oot": round(rho, 3),
            "validation_share_above_4_6": {r: round(v, 4) for r, v in tail_share.items()},
            "configured_rule_tail_calibrated": bool(0.005 <= tail_share[rule] <= 0.02),
            "oot_share_above_own_val_p95": {n: round(v, 3) for n, v in tail_exceedance(surprisals, oot).items()},
            "oot_p95_overlap_with_detector_queue": keeps}


def _arms(surprisals: Mapping[str, np.ndarray]) -> dict:
    arms = {r: fuse_surprisals(surprisals, r) for r in FUSION_RULES}
    arms.update({n: np.asarray(surprisals[n], dtype=float) for n in SINGLE})
    return arms


def _paired_bootstrap(arms: dict, y: np.ndarray, entity: np.ndarray, base: str, policy: ReviewPolicy) -> dict:
    """AP difference (arm - base), resampling whole entities; Bonferroni over the alternatives."""
    rng = np.random.default_rng(policy.seed)
    groups = {e: np.flatnonzero(entity == e) for e in np.unique(entity)}
    ids = np.array(list(groups))
    diffs = {a: [] for a in arms if a != base}
    for _ in range(policy.n_boot):
        rows = np.concatenate([groups[e] for e in rng.choice(ids, size=ids.size, replace=True)])
        if y[rows].min() == y[rows].max():
            continue
        ap_base = average_precision_score(y[rows], arms[base][rows])
        for a in diffs:
            diffs[a].append(average_precision_score(y[rows], arms[a][rows]) - ap_base)
    level = policy.alpha / max(1, len(diffs))
    return {a: {"ci_low": float(np.quantile(d, level / 2)), "ci_high": float(np.quantile(d, 1 - level / 2)),
                "n_boot": len(d)} for a, d in diffs.items() if d}


def _labelled(labels: Any, window: np.ndarray) -> Optional[tuple]:
    if labels is None:
        return None
    y = np.asarray(labels.target, dtype=float)
    keep = window & np.asarray(labels.usable, dtype=bool) & ~np.isnan(y)
    if not keep.any():
        return None
    episodes = {e for e in np.asarray(labels.episode_id)[keep & (y == 1)] if e}
    return keep, y, np.asarray(labels.entity), len(episodes)


def _supervised(arms: dict, rule: str, labelled: tuple, policy: ReviewPolicy) -> dict:
    keep, y, entity, n_episodes = labelled
    yy = y[keep].astype(int)
    k = max(1, int(np.ceil(policy.capacity_share * keep.sum())))
    metrics = {}
    for a, s in arms.items():
        top = np.argsort(-s[keep], kind="stable")[:k]
        metrics[a] = {"ap": round(float(average_precision_score(yy, s[keep])), 4),
                      "recall_at_capacity": round(float(yy[top].sum() / max(1, yy.sum())), 4)}
    out = {"n_rows": int(keep.sum()), "n_positive_rows": int(yy.sum()), "n_positive_episodes": n_episodes,
           "capacity_rows": k, "prevalence": round(float(yy.mean()), 5), "metrics": metrics}
    if n_episodes < policy.min_positive_episodes:
        return out
    out["paired_vs_configured"] = _paired_bootstrap({a: s[keep] for a, s in arms.items()}, yy, entity[keep],
                                                    rule, policy)
    return out


def _decide(rule: str, supervised: Optional[dict], reason_unlabelled: str, policy: ReviewPolicy) -> dict:
    if supervised is None:
        return {"action": "keep", "recommended": rule, "evidence": "label_free",
                "why": reason_unlabelled}
    if "paired_vs_configured" not in supervised:
        return {"action": "keep", "recommended": rule, "evidence": "labels_insufficient",
                "why": f"{supervised['n_positive_episodes']} positive episode(s); at least "
                       f"{policy.min_positive_episodes} are needed before a rule change can be distinguished from noise"}
    ap = {a: m["ap"] for a, m in supervised["metrics"].items()}
    best = max(ap, key=ap.get)
    ci = supervised["paired_vs_configured"].get(best)
    if best == rule or ci is None or ci["ci_low"] <= 0:
        return {"action": "keep", "recommended": rule, "evidence": "labels",
                "why": (f"configured rule {rule!r} has the best AP" if best == rule else
                        f"{best!r} has a higher AP ({ap[best]:.3f} vs {ap[rule]:.3f}) but the paired "
                        "interval includes zero, so the gain is not distinguishable from noise")}
    if best in SINGLE:
        return {"action": "disable_fusion", "recommended": best, "evidence": "labels",
                "why": f"{best} alone beats the fused {rule!r} (AP {ap[best]:.3f} vs {ap[rule]:.3f}, "
                       f"interval [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}]): on this data fusion "
                       "adds a weaker detector's noise instead of signal"}
    return {"action": "switch_rule", "recommended": best, "evidence": "labels",
            "why": f"{best!r} beats {rule!r} (AP {ap[best]:.3f} vs {ap[rule]:.3f}, "
                   f"interval [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}])"}


def review_fusion_rule(surprisals: Mapping[str, np.ndarray], rule: str, *, val_mask: np.ndarray,
                       eval_mask: np.ndarray, oot_mask: np.ndarray, labels: Any = None,
                       labels_note: str = "no reviewed labels for this run",
                       policy: ReviewPolicy = ReviewPolicy()) -> dict:
    """Recheck ``rule`` on this run's data. Returns diagnostics, metrics and a recommendation.

    ``labels`` is an ``EventLabels`` aligned with the panel rows, or ``None``. Pass it
    only when gate 4.5 authorises labels. ``eval_mask`` covers the out-of-sample rows
    (test + OOT) on which the labelled comparison runs.
    """
    val, oot = np.asarray(val_mask, bool), np.asarray(oot_mask, bool)
    surprisals = {n: np.asarray(surprisals[n], dtype=float) for n in SINGLE}
    diagnostics = _label_free(surprisals, rule, val, oot)
    labelled = _labelled(labels, np.asarray(eval_mask, bool))
    supervised = _supervised(_arms(surprisals), rule, labelled, policy) if labelled else None
    note = labels_note if labels is None else "labels loaded but no usable rows in test/OOT"
    return {"configured_rule": rule, "policy": policy.__dict__, "label_free": diagnostics,
            "labelled": supervised, "recommendation": _decide(rule, supervised, note, policy)}


_ACTIONS = {"keep": "Mantener la regla configurada", "switch_rule": "Cambiar la regla de fusión",
            "disable_fusion": "Desactivar la fusión y entregar un solo detector"}


def render_review_markdown(review: dict) -> str:
    """Analyst-facing explanation: result, diagnosis, recommendation, why, and context."""
    rec, lf, lab = review["recommendation"], review["label_free"], review["labelled"]
    rule = review["configured_rule"]
    lines = [f"# Re-chequeo de la regla de fusión ({rule})", "",
             f"**Recomendación:** {_ACTIONS[rec['action']]} → `{rec['recommended']}`.",
             f"**Por qué:** {rec['why']}.", f"**Evidencia:** {rec['evidence']}.", "",
             "## Diagnóstico sin etiquetas (esta corrida)", "",
             f"- Acuerdo IF–VAE en OOT (Spearman): {lf['spearman_iforest_vae_oot']}.",
             f"- Cola fusionada calibrada en validación (debería quedar 1% sobre 4.6): "
             f"{lf['validation_share_above_4_6'][rule]:.2%} con `{rule}` "
             f"({'sí' if lf['configured_rule_tail_calibrated'] else 'no'}).",
             f"- Deriva, es decir la parte del OOT sobre el P95 de validación de cada detector (esperado ~5%): "
             f"{lf['oot_share_above_own_val_p95']}.",
             f"- Parte de la cola P95 propia de cada detector que conserva `{rule}`: "
             f"{lf['oot_p95_overlap_with_detector_queue'][rule]}.", ""]
    if lab:
        lines += ["## Contra etiquetas revisadas (test + OOT)", "",
                  f"{lab['n_rows']} filas, {lab['n_positive_rows']} positivas, {lab['n_positive_episodes']} "
                  f"episodios; prevalencia {lab['prevalence']:.3%}; capacidad {lab['capacity_rows']} filas.", "",
                  "| Brazo | AP | Recall a capacidad |", "|---|---|---|"]
        lines += [f"| {a} | {m['ap']:.3f} | {m['recall_at_capacity']:.3f} |" for a, m in lab["metrics"].items()]
        lines.append("")
    lines += ["## Contexto", "",
              "Los benchmarks no coinciden: `mean` ganó en el panel sintético y `cauchy`/`max` en 11 datasets "
              "públicos reales. Por eso cada corrida re-chequea la regla con sus propios datos. Sin etiquetas, "
              "el diagnóstico describe los datos pero no decide: que los detectores coincidan no prueba que "
              "acierten. Con etiquetas autorizadas por la compuerta 4.5 solo se recomienda un cambio si el "
              "intervalo bootstrap pareado (por entidad, con corrección de Bonferroni) excluye el cero. "
              "Detalle en docs/score_fusion.md."]
    return "\n".join(lines) + "\n"


def write_review(review: dict, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {"json": os.path.join(out_dir, "fusion_rule_review.json"),
             "markdown": os.path.join(out_dir, "fusion_rule_review.md")}
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump(review, fh, indent=1, default=float)
    with open(paths["markdown"], "w", encoding="utf-8") as fh:
        fh.write(render_review_markdown(review))
    return paths
