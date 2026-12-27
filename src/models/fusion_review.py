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
   the configured rule with a Holm-adjusted paired bootstrap p-value below
   ``alpha`` and an interval above zero. The bootstrap resamples whole entities,
   because a panel's rows are not independent. It also needs at least
   ``min_positive_episodes`` independent positive episodes. Each arm is also
   compared with a random queue of the same capacity (AP = prevalence). When
   no arm beats chance, the recommendation is ``no_signal`` and not ``keep``,
   because no rule can fix detectors that do not see the labelled anomalies.
   Otherwise the recommendation is to keep the configured rule, and the
   reason is stated.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from src.evaluation.power import PRACTICAL_MARGIN, mdd_two_proportions, power_verdict, sample_size_plan
from src.models.fusion import FUSION_RULES, fuse_surprisals, tail_exceedance

__all__ = ["ReviewPolicy", "review_fusion_rule", "render_review_markdown", "write_review"]

SINGLE = ("iforest", "vae")
OPTIONAL_MEMBERS = ("own_history", "univariate_tail")   # src/models/, fused only when configured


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
        keeps[r] = {n: round(len(top & order[n]) / k, 3) for n in surprisals}
    return {"spearman_iforest_vae_oot": round(rho, 3),
            "validation_share_above_4_6": {r: round(v, 4) for r, v in tail_share.items()},
            "configured_rule_tail_calibrated": bool(0.005 <= tail_share[rule] <= 0.02),
            "oot_share_above_own_val_p95": {n: round(v, 3) for n, v in tail_exceedance(surprisals, oot).items()},
            "oot_p95_overlap_with_detector_queue": keeps}


def _arms(surprisals: Mapping[str, np.ndarray]) -> dict:
    arms = {r: fuse_surprisals(surprisals, r) for r in FUSION_RULES}
    arms.update({n: np.asarray(z, dtype=float) for n, z in surprisals.items()})
    return arms


def _holm(p_values: dict) -> dict:
    """Holm step-down adjusted p-values (family-wise error, never less powerful than Bonferroni)."""
    adjusted, running = {}, 0.0
    ordered = sorted(p_values, key=p_values.get)
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * p_values[key]))
        adjusted[key] = running
    return adjusted


def _resample(arms: dict, y: np.ndarray, entity: np.ndarray, base: str, policy: ReviewPolicy) -> tuple:
    """Entity-cluster bootstrap draws of AP(arm) - AP(base) and AP(arm) - prevalence."""
    rng = np.random.default_rng(policy.seed)
    groups = [np.flatnonzero(entity == e) for e in np.unique(entity)]
    diffs = {a: [] for a in arms if a != base}
    lift = {a: [] for a in arms}
    for _ in range(policy.n_boot):
        rows = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if y[rows].min() == y[rows].max():
            continue
        _record(arms, y, rows, base, diffs, lift)
    return diffs, lift


def _record(arms: dict, y: np.ndarray, rows: np.ndarray, base: str, diffs: dict, lift: dict) -> None:
    ap = {a: average_precision_score(y[rows], s[rows]) for a, s in arms.items()}
    prevalence = y[rows].mean()
    for a in arms:
        lift[a].append(ap[a] - prevalence)
        if a in diffs:
            diffs[a].append(ap[a] - ap[base])


def _two_sided_p(draws) -> float:
    d = np.asarray(draws)
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def _paired_bootstrap(arms: dict, y: np.ndarray, entity: np.ndarray, base: str, policy: ReviewPolicy) -> dict:
    """Paired AP differences vs the configured rule (Holm-adjusted two-sided bootstrap
    p-values) and each arm's AP lift over a random queue (AP = prevalence)."""
    diffs, lift = _resample(arms, y, entity, base, policy)
    diffs = {a: d for a, d in diffs.items() if d}
    p_raw = {a: _two_sided_p(d) for a, d in diffs.items()}
    p_holm = _holm(p_raw)
    q = policy.alpha / 2
    vs_base = {a: {"mean_diff": float(np.mean(d)), "ci_low": float(np.quantile(d, q)), "ci_high": float(np.quantile(d, 1 - q)),
                   "p_value": round(p_raw[a], 5), "p_holm": round(p_holm[a], 5), "n_boot": len(d)}
               for a, d in diffs.items()}
    return {"vs_configured": vs_base, "above_chance": {a: bool(np.quantile(v, q) > 0) for a, v in lift.items() if v}}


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
    metrics, caught = {}, {}
    for a, s in arms.items():
        top = np.argsort(-s[keep], kind="stable")[:k]
        caught[a] = np.zeros(len(yy), dtype=bool)
        caught[a][top] = True
        metrics[a] = {"ap": round(float(average_precision_score(yy, s[keep])), 4),
                      "recall_at_capacity": round(float(yy[top].sum() / max(1, yy.sum())), 4)}
    out = {"n_rows": int(keep.sum()), "n_positive_rows": int(yy.sum()), "n_positive_episodes": n_episodes,
           "capacity_rows": k, "prevalence": round(float(yy.mean()), 5), "metrics": metrics,
           "discordance_vs_configured": _discordance(caught, yy == 1, rule),
           "power": _power(metrics, rule, n_episodes, len(arms) - 1)}
    if n_episodes < policy.min_positive_episodes:
        return out
    boot = _paired_bootstrap({a: s[keep] for a, s in arms.items()}, yy, entity[keep], rule, policy)
    out["paired_vs_configured"], out["above_chance"] = boot["vs_configured"], boot["above_chance"]
    return out


def _discordance(caught: dict, positive: np.ndarray, rule: str) -> Optional[float]:
    """Largest share of labelled positives that exactly one of (rule, challenger) queues.

    The largest over challengers is the conservative input for the paired sample size.
    """
    if not positive.any():
        return None
    return round(max(float(np.mean(caught[a][positive] != caught[rule][positive])) for a in caught if a != rule), 4)


def _sample_size(arms: dict, rule: str, supervised: Optional[dict]) -> dict:
    """Reviewed positives (and cases) needed to see a 0.02 recall gain; printed with or without labels."""
    m = len(arms) - 1
    if supervised is None:
        return sample_size_plan(recall=None, m=m)
    return sample_size_plan(recall=supervised["metrics"][rule]["recall_at_capacity"], m=m,
                            n_positives=supervised["n_positive_episodes"], prevalence=supervised["prevalence"],
                            discordance=supervised.get("discordance_vs_configured"))


def _power(metrics: dict, rule: str, n_episodes: int, m: int) -> dict:
    """Recall-at-capacity MDD at 80% power on the run's positive episodes (Holm first step)."""
    p = metrics[rule]["recall_at_capacity"]
    return power_verdict(mdd_two_proportions(p, n_episodes, m=max(1, m)), PRACTICAL_MARGIN, n=n_episodes)


def _audited(arms: dict, labelled: tuple, audit: Optional[dict]) -> Optional[dict]:
    """R-07: AP on the randomly audited rows below the cut, reported apart from queue AP."""
    if not audit:
        return None
    keep, y = labelled[0], labelled[1]
    rows = keep & np.asarray(audit.get("audited_mask", np.zeros_like(keep)), bool)
    out = {"sufficient": bool(audit.get("sufficient")), "reason": audit.get("reason"), "n_rows": int(rows.sum()),
           "n_positive_rows": int((y[rows] == 1).sum())}
    if 0 < out["n_positive_rows"] < out["n_rows"]:
        out["ap"] = {a: round(float(average_precision_score(y[rows].astype(int), s[rows])), 4)
                     for a, s in arms.items()}
    return out


def _decide(rule: str, supervised: Optional[dict], reason_unlabelled: str, policy: ReviewPolicy) -> dict:
    if supervised is None:
        return {"action": "keep", "recommended": rule, "evidence": "label_free",
                "why": reason_unlabelled}
    audited = supervised.get("audited")
    if audited is not None and not audited["sufficient"]:
        return {"action": "keep", "recommended": rule, "evidence": "labels_unaudited",
                "why": f"las etiquetas no pueden cambiar la regla: {audited['reason']}"}
    if "paired_vs_configured" not in supervised:
        return {"action": "keep", "recommended": rule, "evidence": "labels_insufficient",
                "why": f"solo {supervised['n_positive_episodes']} episodio(s) positivo(s); se necesitan al menos "
                       f"{policy.min_positive_episodes} para distinguir un cambio de regla del ruido"}
    decision = _decide_with_labels(rule, supervised, policy)
    if decision["action"] == "keep" and supervised["power"]["status"] == "underpowered":
        decision["why"] += (f"; potencia insuficiente: solo se detectan diferencias de recall >= "
                            f"{supervised['power']['mdd_at_80_power']:.3f} con 80% de potencia, así que "
                            "'mantener' significa 'sin evidencia suficiente', no 'la regla es mejor'")
    return decision


def _decide_with_labels(rule: str, supervised: dict, policy: ReviewPolicy) -> dict:
    ap = {a: m["ap"] for a, m in supervised["metrics"].items()}
    if not any(supervised["above_chance"].values()):
        return {"action": "no_signal", "recommended": rule, "evidence": "labels",
                "why": f"ningún brazo ordena las anomalías etiquetadas mejor que una cola al azar (prevalencia "
                       f"{supervised['prevalence']:.3%}); cambiar la regla no puede ayudar: revisar las variables, "
                       "la definición de la etiqueta o los detectores"}
    best = max(ap, key=ap.get)
    test = supervised["paired_vs_configured"].get(best)
    if best == rule or test is None or test["p_holm"] >= policy.alpha or test["ci_low"] <= 0:
        return {"action": "keep", "recommended": rule, "evidence": "labels",
                "why": (f"la regla configurada {rule!r} tiene el mejor AP ({ap[rule]:.3f})" if best == rule else
                        f"{best!r} tiene mayor AP ({ap[best]:.3f} vs {ap[rule]:.3f}) pero la ganancia no se "
                        f"distingue del ruido (p de Holm = {test['p_holm'] if test else 'n/d'})")}
    return _change(rule, best, ap, test)


def _change(rule: str, best: str, ap: dict, test: dict) -> dict:
    detail = (f"AP {ap[best]:.3f} vs {ap[rule]:.3f}, intervalo pareado [{test['ci_low']:+.3f}, "
              f"{test['ci_high']:+.3f}], p de Holm = {test['p_holm']}")
    if best not in FUSION_RULES:          # a single member (iforest, vae, own_history) beat the fusion
        return {"action": "disable_fusion", "recommended": best, "evidence": "labels",
                "why": f"{best} solo supera a la fusión {rule!r} ({detail}): con estos datos la fusión suma el "
                       "ruido de un detector más débil en lugar de señal"}
    return {"action": "switch_rule", "recommended": best, "evidence": "labels",
            "why": f"{best!r} supera a {rule!r} ({detail})"}


def review_fusion_rule(surprisals: Mapping[str, np.ndarray], rule: str, *, val_mask: np.ndarray,
                       eval_mask: np.ndarray, oot_mask: np.ndarray, labels: Any = None,
                       labels_note: str = "esta corrida no tiene etiquetas revisadas",
                       policy: ReviewPolicy = ReviewPolicy(), audit: Optional[dict] = None) -> dict:
    """Recheck ``rule`` on this run's data. Returns diagnostics, metrics and a recommendation.

    ``labels`` is an ``EventLabels`` aligned with the panel rows, or ``None``. Pass it
    only when gate 4.5 authorises labels. ``audit`` is the ``random_audit`` block of
    ``prepare_event_labels`` (R-07); without a sufficient random audit below the
    cut, labels are reported but cannot change the rule. ``eval_mask`` covers the out-of-sample rows
    (test + OOT) on which the labelled comparison runs.
    """
    val, oot = np.asarray(val_mask, bool), np.asarray(oot_mask, bool)
    # Every member the run fused (IF + VAE, plus own_history when ledger 11.10's option is on).
    surprisals = {n: np.asarray(surprisals[n], dtype=float) for n in (*SINGLE, *OPTIONAL_MEMBERS) if n in surprisals}
    diagnostics = _label_free(surprisals, rule, val, oot)
    labelled = _labelled(labels, np.asarray(eval_mask, bool))
    arms = _arms(surprisals)
    supervised = _supervised(arms, rule, labelled, policy) if labelled else None
    if supervised is not None and audit is not None:
        supervised["audited"] = _audited(arms, labelled, audit)
    note = labels_note if labels is None else "hay etiquetas, pero ninguna fila utilizable en test/OOT"
    return {"configured_rule": rule, "policy": policy.__dict__, "label_free": diagnostics,
            "labelled": supervised, "sample_size": _sample_size(arms, rule, supervised),
            "recommendation": _decide(rule, supervised, note, policy)}


_ACTIONS = {"keep": "Mantener la regla configurada", "switch_rule": "Cambiar la regla de fusión",
            "no_signal": "Ninguna regla supera al azar: revisar variables, etiquetas o detectores",
            "disable_fusion": "Desactivar la fusión y entregar un solo detector"}


def _pct(shares: dict) -> str:
    return ", ".join(f"{name} {value:.1%}" for name, value in shares.items())


def _power_md(power: Optional[dict]) -> str:
    if not power or power.get("mdd_at_80_power") is None:
        return "Potencia: no calculable."
    text = (f"Potencia: diferencia mínima de recall detectable con 80% de potencia = {power['mdd_at_80_power']:.3f} "
            f"({power.get('n')} episodios; margen práctico {power['practical_margin']}).")
    return text + (" **Potencia insuficiente.**" if power["status"] == "underpowered" else "")


def _count(n) -> str:
    return "n/d" if n is None or not np.isfinite(n) else f"{int(n):,}".replace(",", ".")


def _sample_size_md(plan: Optional[dict]) -> list:
    """Planning table: reviewed positives and cases needed for the 0.02 margin at 80% power."""
    if not plan:
        return []
    lines = ["## Potencia y tamaño de muestra (planificación)", "",
             f"Para detectar una diferencia de recall a capacidad de {plan['delta']} con {plan['power']:.0%} de "
             f"potencia, comparando {plan['m']} brazos contra la regla configurada (Holm: alfa por prueba "
             f"{plan['alpha_per_test']:.4f}), con recall {plan['recall_assumed']:.2f} ({plan['recall_source']}). "
             f"Positivos revisados hoy: {plan['n_positives_now']}.", "",
             "| Diseño | Discordancia | Positivos necesarios | Casos revisados necesarios |", "|---|---|---|---|",
             f"| Brazos independientes (cota conservadora) | n/a | {_count(plan['independent']['positives_needed'])} | "
             f"{_count(plan['independent']['reviewed_cases_needed'])} |"]
    lines += [f"| Pareado, McNemar{' (observada)' if r['observed'] else ''} | {r['discordance']:.2f} | "
              f"{_count(r['positives_needed'])} | {_count(r['reviewed_cases_needed'])} |" for r in plan["paired"]]
    tail = ("Casos revisados = positivos / prevalencia entre los casos revisados." if plan["prevalence"] else
            "Sin etiquetas no hay prevalencia: los casos revisados necesarios son positivos / prevalencia, "
            "así que con 1% de positivos entre los revisados hacen falta 100 veces más casos que positivos.")
    return lines + ["", "Discordancia = parte de los positivos que entra en la cola de un solo brazo (Connor 1987). "
                    "Es un cálculo de diseño, no potencia observada. " + tail, ""]


def _audit_md(audited: Optional[dict]) -> str:
    if audited is None:
        return "Auditoría aleatoria bajo el corte: no hay registro de sorteos (R-07)."
    ap = audited.get("ap")
    detail = ", ".join(f"{a} {v:.3f}" for a, v in ap.items()) if ap else "sin positivos y negativos para calcular AP"
    return (f"Auditoría aleatoria bajo el corte: {audited['n_rows']} filas, {audited['n_positive_rows']} positivas; "
            f"AP en filas auditadas: {detail}. {'Suficiente' if audited['sufficient'] else audited['reason']}.")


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
             f"{_pct(lf['oot_share_above_own_val_p95'])}.",
             f"- Parte de la cola P95 propia de cada detector que conserva `{rule}`: "
             f"{_pct(lf['oot_p95_overlap_with_detector_queue'][rule])}.", ""]
    if lab:
        lines += ["## Contra etiquetas revisadas (test + OOT)", "",
                  f"{lab['n_rows']} filas, {lab['n_positive_rows']} positivas, {lab['n_positive_episodes']} "
                  f"episodios; prevalencia {lab['prevalence']:.3%}; capacidad {lab['capacity_rows']} filas.", "",
                  "| Brazo | AP | Recall a capacidad |", "|---|---|---|"]
        lines += [f"| {a} | {m['ap']:.3f} | {m['recall_at_capacity']:.3f} |" for a, m in lab["metrics"].items()]
        lines += ["", _power_md(lab.get("power")), _audit_md(lab.get("audited")), ""]
    lines += _sample_size_md(review.get("sample_size"))
    lines += ["## Contexto", "",
              "Los benchmarks no coinciden: `mean` ganó en el panel sintético y `cauchy`/`max` en 11 datasets "
              "públicos reales. Por eso cada corrida re-chequea la regla con sus propios datos. Sin etiquetas, "
              "el diagnóstico describe los datos pero no decide: que los detectores coincidan no prueba que "
              "acierten. Con etiquetas autorizadas por la compuerta 4.5 solo se recomienda un cambio si el "
              "p-valor bootstrap pareado (por entidad, ajustado por Holm) es significativo y además cada brazo se "
              "compara con una cola al azar de igual capacidad. "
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
