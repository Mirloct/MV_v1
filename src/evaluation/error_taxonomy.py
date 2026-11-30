"""Per-run error taxonomy of the shipped queue (gap review item 3, R-07).

Question
--------
When the queue is wrong, *where* is it wrong? A single recall or precision
number cannot say whether the misses are new entities with no history, rows
full of missing values, one segment, or the rows one detector drives. This
module puts the shipped queue (top ``k`` entities at the P95 entity cut) next
to a **simple random sample of the entities below the cut** (the R-07 audit
draw, ``src/evaluation/audit_sample.py``), and tabulates both against the
OOT population on label-free characteristics:

* ``driver``        -- which detector's calibrated tail probability is larger
                       on the entity's top row (fusion only);
* ``history``       -- periods of history the entity has at its top row
                       (``1-2``, ``3-5``, ``6+``): cold-start rows are the
                       classic source of false alarms in panel detectors;
* ``missing``       -- share of missing raw fields on that row
                       (``0``, ``(0, 20%]``, ``>20%``);
* ``segment``       -- the §8 segment column, when the panel has it.

Without labels the table is descriptive: ``lift_queue`` = share of the queue
in a category / share of the population, so a category the queue
over-represents stands out before anyone reviews a case. With review labels
(``{entity: 0/1}``) it adds, per category, the queue's precision and the
Horvitz-Thompson estimate of positives *below* the cut, from the audit draw:
``positives_in_sample / inclusion_probability`` (Horvitz & Thompson 1952).
That estimate is unbiased only because the draw is a simple random sample
with a known inclusion probability; a convenience sample of "interesting"
non-flagged cases would not be.

Nothing here changes the queue. Writes ``error_taxonomy.{csv,md}``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
import pandas as pd

__all__ = ["TaxonomyInputs", "entity_view", "taxonomy_table", "render_taxonomy_markdown", "write_taxonomy"]

HISTORY_BINS = (("1-2", 1, 2), ("3-5", 3, 5), ("6+", 6, np.inf))


@dataclass
class TaxonomyInputs:
    """Row-aligned arrays for the OOT block (any row order)."""

    entity: np.ndarray
    period: np.ndarray
    score: np.ndarray
    history: np.ndarray                    # periods observed for the entity up to and including the row
    missing_share: np.ndarray
    driver: Optional[np.ndarray] = None
    segment: Optional[np.ndarray] = None


def _history_bucket(h: float) -> str:
    for name, lo, hi in HISTORY_BINS:
        if lo <= h <= hi:
            return name
    return "1-2"


def _missing_bucket(m: float) -> str:
    if not m > 0:
        return "0"
    return "(0, 20%]" if m <= 0.2 else ">20%"


def entity_view(inputs: TaxonomyInputs) -> pd.DataFrame:
    """One row per entity: its top OOT row (the one the queue ranks) and that row's characteristics."""
    frame = pd.DataFrame({"entity": inputs.entity.astype(str), "score": inputs.score.astype(float),
                          "history": [_history_bucket(h) for h in inputs.history],
                          "missing": [_missing_bucket(m) for m in inputs.missing_share]})
    if inputs.driver is not None:
        frame["driver"] = inputs.driver.astype(str)
    if inputs.segment is not None:
        frame["segment"] = pd.Series(inputs.segment).astype("string").fillna("(vacío)").to_numpy()
    top = frame.sort_values("score", ascending=False, kind="stable").drop_duplicates("entity")
    return top.set_index("entity")


def _group_counts(view: pd.DataFrame, dim: str, ids) -> pd.Series:
    sub = view.loc[view.index.intersection(pd.Index([str(i) for i in ids]))]
    return sub[dim].value_counts()


def taxonomy_table(view: pd.DataFrame, queue_ids, audit_ids, inclusion_probability: float,
                   labels: Optional[Mapping[str, int]] = None) -> pd.DataFrame:
    """Long table: one row per (dimension, category). See the module docstring for the columns."""
    queue_ids = [str(i) for i in queue_ids]
    audit_ids = [str(i) for i in audit_ids]
    dims = [d for d in ("driver", "history", "missing", "segment") if d in view.columns]
    rows = []
    for dim in dims:
        pop, q, a = view[dim].value_counts(), _group_counts(view, dim, queue_ids), _group_counts(view, dim, audit_ids)
        for cat in pop.index:
            row = {"dimension": dim, "category": cat, "n_population": int(pop[cat]),
                   "n_queue": int(q.get(cat, 0)), "n_audit": int(a.get(cat, 0))}
            row["share_population"] = row["n_population"] / len(view)
            row["share_queue"] = row["n_queue"] / len(queue_ids) if queue_ids else np.nan
            row["share_audit"] = row["n_audit"] / len(audit_ids) if audit_ids else np.nan
            row["lift_queue"] = row["share_queue"] / row["share_population"]
            if labels is not None:
                row.update(_labelled(view, dim, cat, queue_ids, audit_ids, inclusion_probability, labels))
            rows.append(row)
    return pd.DataFrame(rows)


def _labelled(view, dim, cat, queue_ids, audit_ids, inclusion_probability, labels) -> dict:
    """Precision of the queue and HT-estimated misses below the cut, per category."""
    in_cat = set(view.index[view[dim] == cat])
    q_lab = [labels[e] for e in queue_ids if e in in_cat and e in labels]
    a_lab = [labels[e] for e in audit_ids if e in in_cat and e in labels]
    tp = int(np.sum(q_lab))
    est_missed = float(np.sum(a_lab)) / inclusion_probability if inclusion_probability > 0 else np.nan
    return {"queue_reviewed": len(q_lab), "queue_true_positives": tp,
            "queue_precision": tp / len(q_lab) if q_lab else np.nan,
            "audit_reviewed": len(a_lab), "audit_positives": int(np.sum(a_lab)),
            "est_positives_below_cut": est_missed,
            "est_recall": tp / (tp + est_missed) if (tp + est_missed) > 0 else np.nan}


_DIM_LABELS = {"driver": "Detector que dirige la fila", "history": "Periodos de historia",
               "missing": "Campos vacíos en la fila", "segment": "Segmento"}


def render_taxonomy_markdown(table: pd.DataFrame, *, k: int, n_audit: int, inclusion_probability: float,
                             labelled: bool, audit_note: str = "") -> str:
    """Spanish report: what the queue over-represents and, with labels, where it misses."""
    lines = ["# Taxonomía de errores de la cola", "",
             f"Cola: {k} entidades (corte P95 por entidad). Muestra de auditoría bajo el corte: "
             f"{n_audit} entidades al azar (probabilidad de inclusión {inclusion_probability:.4f}). {audit_note}".rstrip(),
             "",
             "**Cómo leerla.** `lift` > 1 significa que la cola tiene más casos de esa categoría que la "
             "población OOT. Un lift alto no es un error por sí mismo; dice dónde revisar primero si la "
             "precisión baja.", ""]
    if not labelled:
        lines += ["Sin etiquetas revisadas todavía: la tabla es descriptiva. Al revisar la cola y la muestra "
                  "de auditoría se agregan precisión por categoría y positivos estimados bajo el corte "
                  "(Horvitz-Thompson).", ""]
    cols = ["category", "n_population", "n_queue", "lift_queue", "n_audit"]
    if labelled:
        cols += ["queue_precision", "est_positives_below_cut", "est_recall"]
    for dim, sub in table.groupby("dimension", sort=False):
        lines += [f"## {_DIM_LABELS.get(dim, dim)}", "", "| " + " | ".join(cols) + " |",
                  "|" + "---|" * len(cols)]
        for _, r in sub.iterrows():
            lines.append("| " + " | ".join(_cell(r[c]) for c in cols) + " |")
        lines.append("")
    return "\n".join(lines)


def _cell(v) -> str:
    if isinstance(v, float):
        return "—" if not np.isfinite(v) else f"{v:.2f}"
    return str(v)


def write_taxonomy(table: pd.DataFrame, markdown: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {"csv": os.path.join(out_dir, "error_taxonomy.csv"), "md": os.path.join(out_dir, "error_taxonomy.md")}
    table.to_csv(paths["csv"], index=False)
    with open(paths["md"], "w", encoding="utf-8") as fh:
        fh.write(markdown)
    return paths
