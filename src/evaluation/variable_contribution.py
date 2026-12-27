"""Label-free study of what each input variable does to the Isolation Forest queue.

Data sources / inputs: the run's own IF matrix (numeric view), its row masks,
the entity of each row, and optionally reviewed labels. Writes
``variable_contribution.{csv,json,md}``.
Created: 2026-12-27
Last modified: 2026-12-27
Changelog: 2026-12-27 — first version (about 100 inputs on the real panel).

Three questions per variable, none of which needs a label:

* influence: share of the P95 entity queue that changes when the variable is
  replaced by its training median, scored by the SAME forest, with a Student-t
  95% CI over seeds. The share that changes when only the forest's seed changes
  is reported once for the whole model (``seed_noise``), to read it against.
* visibility: a value far beyond the training range is written into ONE month of
  entities outside the queue; the share of them that then enters the queue. A
  low value means the model is blind to an extreme in that variable alone.
* redundancy: complete-linkage clusters on 1 - |Spearman| (training rows), so
  every pair inside a cluster is at least ``REDUNDANT_RHO`` correlated. Copies
  act as a hidden weight. Dropping them automatically is NOT recommended: on the
  100-variable benchmark it lost recall (docs/panel_100_variables.md).

With reviewed labels it adds each variable's own average precision next to the
prevalence. Without them NOTHING here says that a variable detects fraud:
influence is what moves the queue, right or wrong. The table therefore proposes
actions for a person to approve and never removes a column by itself.
Refs.: Lei et al. (2018, JASA) for leave-one-covariate-out; Hooker, Mentch &
Zhou (2021, Stat. Comput.) on why single-variable perturbation misleads when
inputs are correlated (hence the clusters).
"""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

QUEUE_PCT = 95.0
REDUNDANT_RHO = 0.90
BLIND_BELOW = 0.50        # fewer than half of the planted extremes reach the queue
DOMINANT_ABOVE = 0.25     # removing one variable replaces over a quarter of the queue
MAX_CORR_ROWS = 20_000
MAX_ENTITIES = 2_000
N_PLANTED = 40
COLUMNS = ["variable", "cluster", "representative", "max_abs_rho", "influence", "influence_low",
           "influence_high", "visibility", "label_ap", "label_prevalence", "action", "reason"]

ACTIONS = {
    "constant": "Retirar del modelo",
    "redundant": "Decidir su peso",
    "dominant": "Revisar dominancia",
    "blind": "Vigilar aparte",
    "keep": "Mantener",
}


def _dense(X) -> np.ndarray:
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)


def spearman_matrix(X: np.ndarray) -> np.ndarray:
    """|Spearman| between columns; a constant column is unrelated to everything."""
    ranks = np.apply_along_axis(stats.rankdata, 0, X)
    sd = ranks.std(axis=0)
    z = (ranks - ranks.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    rho = np.abs(z.T @ z / len(X))
    np.fill_diagonal(rho, 1.0)
    return np.clip(rho, 0.0, 1.0)


def redundancy_clusters(rho: np.ndarray, threshold: float = REDUNDANT_RHO) -> tuple[np.ndarray, np.ndarray]:
    """``(cluster_id, representative_index)`` per column; representative = most correlated with its cluster."""
    if len(rho) == 1:
        return np.array([1]), np.array([0])
    distance = squareform(1.0 - rho, checks=False)
    cluster = fcluster(linkage(distance, method="complete"), t=1.0 - threshold, criterion="distance")
    representative = np.empty(len(rho), dtype=int)
    for c in np.unique(cluster):
        members = np.flatnonzero(cluster == c)
        inner = rho[np.ix_(members, members)].mean(axis=1)
        representative[members] = members[int(np.argmax(np.round(inner, 9)))]
    return cluster, representative


def _entity_max(scores: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, -np.inf)
    np.maximum.at(out, codes, scores)
    return out


def _queue(entity_scores: np.ndarray) -> np.ndarray:
    return entity_scores >= np.percentile(entity_scores, QUEUE_PCT)


def _changed(a: np.ndarray, b: np.ndarray) -> float:
    """Share of queue ``a`` that is not in ``b``."""
    return float(1.0 - (a & b).sum() / max(1, a.sum()))


def _mean_ci(values: Sequence[float]) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    mean = float(v.mean())
    if len(v) < 2 or v.std() == 0:
        return mean, mean, mean
    half = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return mean, mean - half, mean + half


def _sample_entities(score_mask: np.ndarray, entities: np.ndarray, rng) -> np.ndarray:
    rows = np.flatnonzero(score_mask)
    unique = np.unique(entities[rows])
    if len(unique) > MAX_ENTITIES:
        unique = rng.choice(unique, MAX_ENTITIES, replace=False)
    return rows[np.isin(entities[rows], unique)]


def _extreme(column: np.ndarray) -> float:
    """Beyond the training maximum by the width of the top half of the training range."""
    top, mid = float(column.max()), float(np.median(column))
    return top + max(top - mid, 1e-9)


class _Scorer:
    """One forest per seed plus the sampled rows every scenario is scored on."""

    def __init__(self, X, fit_rows, rows, entities, params, seeds):
        self.base = X[rows]
        self.codes, unique = pd.factorize(entities[rows])
        self.n = len(unique)
        self.forests = [IsolationForest(**params, random_state=int(s)).fit(X[fit_rows]) for s in seeds]
        self.reference = [self.entity_scores(f, self.base) for f in self.forests]
        self.queues = [_queue(r) for r in self.reference]

    def entity_scores(self, forest, X) -> np.ndarray:
        return _entity_max(-forest.score_samples(X), self.codes, self.n)

    def seed_noise(self) -> float:
        """Mean share of the queue that differs between two seeds of the same forest."""
        pairs = [_changed(a, b) for i, a in enumerate(self.queues) for j, b in enumerate(self.queues) if i != j]
        return float(np.mean(pairs))

    def removal(self, column: int, neutral: float) -> list:
        X = self.base.copy()
        X[:, column] = neutral
        return [_changed(q, _queue(self.entity_scores(f, X))) for f, q in zip(self.forests, self.queues)]

    def visibility(self, extremes: Sequence[float], rng) -> np.ndarray:
        """Per column, mean over seeds of :func:`visibility_of` for this forest."""
        return np.mean([visibility_of(lambda M, f=f: -f.score_samples(M), self.base, self.codes, r, extremes, rng)
                        for f, r in zip(self.forests, self.reference)], axis=0)


def visibility_of(score, base: np.ndarray, codes: np.ndarray, reference: np.ndarray,
                  extremes: Sequence[float], rng, n_planted: int = N_PLANTED) -> np.ndarray:
    """Per column, share of entities outside the queue that enter it with one extreme month in that column.

    ``score(matrix)`` returns row scores (higher = more anomalous); ``reference``
    is each entity's score before planting, and the queue cut stays where it was.
    """
    cut = np.percentile(reference, QUEUE_PCT)
    outside = np.flatnonzero(np.isin(codes, np.flatnonzero(reference < cut)))
    rows = rng.choice(outside, (len(extremes), n_planted))
    planted = base[rows.ravel()].copy()
    column = np.repeat(np.arange(len(extremes)), n_planted)
    planted[np.arange(len(planted)), column] = np.asarray(extremes)[column]
    return (np.asarray(score(planted)) >= cut).reshape(len(extremes), n_planted).mean(axis=1)


def _label_ap(column: np.ndarray, train: np.ndarray, labels: Optional[np.ndarray]) -> tuple[float, float]:
    """Average precision of the variable alone (two-sided distance to its training median)."""
    known = np.zeros(0, dtype=bool) if labels is None else np.isfinite(labels)   # NaN = nobody reviewed it
    if not known.any() or len(np.unique(labels[known])) < 2:
        return float("nan"), float("nan")
    column, labels = column[known], labels[known].astype(int)
    return float(average_precision_score(labels, np.abs(column - np.median(train)))), float(labels.mean())


def recommend(row: dict) -> tuple[str, str]:
    """Action for one variable. Order matters: the first rule that applies wins."""
    if row["constant"]:
        return ACTIONS["constant"], "No varía en entrenamiento: el bosque no puede cortar por ella."
    if row["representative"] != row["variable"]:
        return ACTIONS["redundant"], (f"Repite a {row['representative']} (correlación de rangos de al menos "
                                      f"{REDUNDANT_RHO:.2f}) y le da más peso. Confirmar si ese peso es deseado "
                                      "antes de quitarla.")
    if row["influence_low"] > DOMINANT_ABOVE:
        return ACTIONS["dominant"], (f"Sin ella cambia {row['influence']:.0%} de la cola. "
                                     "Confirmar con negocio que ese es el riesgo buscado.")
    if row["visibility"] < BLIND_BELOW:
        return ACTIONS["blind"], (f"Solo {row['visibility']:.0%} de los extremos plantados en ella llega a la cola: "
                                  "necesita una regla o un detector propio si importa al negocio.")
    return ACTIONS["keep"], "Un extremo en esta variable llega a la cola y ninguna otra la duplica."


def study(X, names: Sequence[str], fit_mask, score_mask, entities, *, params: Optional[dict] = None,
          labels=None, n_seeds: int = 5, random_state: int = 0) -> dict:
    """Run the study; returns ``{"table": DataFrame, "seed_noise": float, ...}``."""
    if n_seeds < 2:
        raise ValueError("variable contribution needs n_seeds >= 2: the seed noise floor is a comparison of seeds")
    X, entities = _dense(X), np.asarray(entities).astype(str)
    if X.shape[1] != len(names):
        raise ValueError(f"matrix has {X.shape[1]} columns but {len(names)} names were given")
    rng = np.random.default_rng(random_state)
    fit_rows = np.flatnonzero(np.asarray(fit_mask, dtype=bool))
    rows = _sample_entities(np.asarray(score_mask, dtype=bool), entities, rng)
    train = X[fit_rows]
    corr_rows = rng.choice(fit_rows, min(MAX_CORR_ROWS, len(fit_rows)), replace=False)
    rho = spearman_matrix(X[corr_rows])
    cluster, representative = redundancy_clusters(rho)
    params = {"n_estimators": 100, "n_jobs": -1, "max_samples": min(4096, len(fit_rows)), **(params or {})}
    params["max_samples"] = _cap_samples(params["max_samples"], len(fit_rows))
    scorer = _Scorer(X, fit_rows, rows, entities, params, range(random_state, random_state + n_seeds))
    visibility = scorer.visibility([_extreme(train[:, j]) for j in range(len(names))], rng)
    y = None if labels is None else np.asarray(labels, dtype=float)[rows]
    out = []
    for j, name in enumerate(names):
        column = train[:, j]
        mean, low, high = _mean_ci(scorer.removal(j, float(np.median(column))))
        ap, prevalence = _label_ap(X[rows, j], column, y)
        row = {"variable": str(name), "cluster": int(cluster[j]), "representative": str(names[representative[j]]),
               "max_abs_rho": float(np.delete(rho[j], j).max()) if len(names) > 1 else 0.0,
               "influence": mean, "influence_low": low, "influence_high": high,
               "visibility": float(visibility[j]),
               "label_ap": ap, "label_prevalence": prevalence, "constant": bool(np.ptp(column) == 0)}
        row["action"], row["reason"] = recommend(row)
        out.append(row)
    table = pd.DataFrame(out).sort_values(["influence", "variable"], ascending=[False, True], ignore_index=True)
    return {"table": table[COLUMNS], "seed_noise": scorer.seed_noise(), "mean_visibility": float(visibility.mean()), "n_seeds": n_seeds, "n_variables": len(names),
            "n_clusters": int(len(np.unique(cluster))), "n_entities": scorer.n, "labels_used": y is not None}


def _cap_samples(value, n_rows: int):
    """An absolute ``max_samples`` cannot exceed the rows; a fraction or 'auto' passes through."""
    return min(value, n_rows) if isinstance(value, (int, np.integer)) else value


def _visibility_note(mean: float) -> str:
    if mean >= BLIND_BELOW:
        return "El bosque ve extremos de una sola variable."
    return ("El bosque está diluido: con tantas variables, un extremo aislado casi no cambia su puntaje. "
            "Acción: probar el detector por variable (`fusion.univariate_tail`) en el re-chequeo con anomalías plantadas.")


def to_markdown(result: dict) -> str:
    table = result["table"]
    counts = table["action"].value_counts()
    lines = ["# Aporte de cada variable a la cola del Isolation Forest", "",
             f"{result['n_variables']} variables en {result['n_clusters']} grupos de correlación; "
             f"{result['n_seeds']} semillas; {result['n_entities']} personas.",
             f"Ruido de semilla: {result['seed_noise']:.1%} de la cola cambia sin tocar ninguna variable.",
             f"Visibilidad media: {result['mean_visibility']:.0%} de los extremos plantados en una sola variable "
             "llega a la cola. " + _visibility_note(result["mean_visibility"]), "",
             "La influencia dice qué mueve la cola, no qué detecta fraude"
             + (". La columna AP usa las etiquetas revisadas." if result["labels_used"] else
                ": eso requiere casos revisados. Ninguna variable se retira sola."), "",
             "## Acciones propuestas", ""]
    lines += [f"- {action}: {n}" for action, n in counts.items()]
    lines += ["", "## Detalle", "", "| Variable | Influencia [IC 95 %] | Visibilidad | AP con etiquetas | Acción | Motivo |",
              "|---|---|---|---|---|---|"]
    for r in table.itertuples():
        ap = "sin etiquetas" if np.isnan(r.label_ap) else f"{r.label_ap:.3f} (azar {r.label_prevalence:.3f})"
        lines.append(f"| {r.variable} | {r.influence:.1%} [{max(0, r.influence_low):.1%}, {r.influence_high:.1%}] | "
                     f"{r.visibility:.0%} | {ap} | {r.action} | {r.reason} |")
    return "\n".join(lines) + "\n"


def write(result: dict, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {ext: os.path.join(out_dir, f"variable_contribution.{ext}") for ext in ("csv", "json", "md")}
    result["table"].to_csv(paths["csv"], index=False)
    summary = {k: v for k, v in result.items() if k != "table"}
    summary["actions"] = {k: int(v) for k, v in result["table"]["action"].value_counts().items()}
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(paths["md"], "w", encoding="utf-8") as fh:
        fh.write(to_markdown(result))
    return paths
