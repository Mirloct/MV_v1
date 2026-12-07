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
* ``segment``       -- the §8 segment column, when the panel has it;
* ``document``      -- identity-document group of the holder
                       (``src/data/document_type.py``: own ID, tax ID,
                       fictitious ID 7/L, guardian or representative ID a/b),
                       when ``data.document_type_column`` is declared.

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

__all__ = ["AUDIT_SAMPLE_SIZE", "TaxonomyInputs", "entity_view", "taxonomy_table", "render_taxonomy_markdown",
           "write_taxonomy", "run_taxonomy"]

#: Size of the R-07 random audit draw below the queue's cut (shared design with
#: src/evaluation/audit_sample.py: one draw per run, simple random sample).
AUDIT_SAMPLE_SIZE = 50
#: The queue's entity cut: P95, as the stats audit and the agent export use.
QUEUE_SHARE = 0.05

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
    document: Optional[np.ndarray] = None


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
                          "missing": [_missing_bucket(m) for m in inputs.missing_share],
                          "period": inputs.period})
    if inputs.driver is not None:
        frame["driver"] = inputs.driver.astype(str)
    if inputs.segment is not None:
        frame["segment"] = pd.Series(inputs.segment).astype("string").fillna("(vacío)").to_numpy()
    if inputs.document is not None:
        from src.data.document_type import document_group

        frame["document"] = document_group(pd.Series(inputs.document)).to_numpy()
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
    dims = [d for d in ("driver", "history", "missing", "segment", "document") if d in view.columns]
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
               "missing": "Campos vacíos en la fila", "segment": "Segmento",
               "document": "Tipo de documento del titular"}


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


# --------------------------------------------------------------------------- #
# Pipeline hook (main._error_taxonomy_phase)                                  #
# --------------------------------------------------------------------------- #
def _entity_history(keys: pd.DataFrame, schema) -> np.ndarray:
    """Per row: periods the entity has been observed up to and including this row."""
    if schema.time_col not in keys.columns:
        return np.ones(len(keys))
    frame = pd.DataFrame({"e": keys[schema.entity_col].astype(str).to_numpy(),
                          "o": keys[schema.time_col].rank(method="first").to_numpy()})
    return (frame.sort_values("o").groupby("e").cumcount() + 1).reindex(frame.index).to_numpy()


def _row_missing_share(df: pd.DataFrame, schema) -> np.ndarray:
    cols = [c for c in df.columns if c not in (schema.entity_col, schema.time_col)]
    if not cols:
        return np.zeros(len(df))
    return df[cols].reset_index(drop=True).isna().mean(axis=1).to_numpy()


def _optional_column(df: pd.DataFrame, name: str):
    return df[name].reset_index(drop=True).to_numpy() if name and name in df.columns else None


def pipeline_inputs(models: dict, df: pd.DataFrame, keys: pd.DataFrame, schema, oot_mask,
                    segment_col: str = "", document_col: str = "") -> tuple:
    """``(shipped model name, TaxonomyInputs)`` for the OOT block of a pipeline run."""
    shipped = "fusion" if "fusion" in models else "vae"
    m = np.asarray(oot_mask, dtype=bool)
    driver = models["fusion"][0].driver()[m] if shipped == "fusion" else None
    segment = _optional_column(df, segment_col)
    document = _optional_column(df, document_col)
    period = keys[schema.time_col].to_numpy() if schema.time_col in keys.columns else np.zeros(len(keys))
    return shipped, TaxonomyInputs(
        entity=keys[schema.entity_col].astype(str).to_numpy()[m], period=period[m],
        score=np.asarray(models[shipped][1], dtype=float)[m], history=_entity_history(keys, schema)[m],
        missing_share=_row_missing_share(df, schema)[m], driver=driver,
        segment=None if segment is None else segment[m],
        document=None if document is None else document[m])


def period_label(period) -> str:
    """``YYYY-MM`` for the audit log: from a timestamp, a ``YYYYMM`` code or a date-like string."""
    text = str(period).strip()
    if text.isdigit() and len(text) == 6:
        return f"{text[:4]}-{text[4:]}"
    stamp = pd.to_datetime(text, errors="coerce")
    return stamp.strftime("%Y-%m") if not pd.isna(stamp) else text


def _audit_draw(view: pd.DataFrame, queue_ids, run_id: str, shipped: str, period) -> tuple:
    """The run's one R-07 draw (src/evaluation/audit_sample.py); ``(ids, p, note)``."""
    import zlib

    try:
        from src.evaluation.audit_sample import draw_audit_sample
    except ImportError:
        return [], 0.0, "Muestra de auditoría no disponible en esta versión."
    cut = float(view.loc[list(queue_ids), "score"].min()) if len(queue_ids) else float("inf")
    draw = draw_audit_sample(view["score"], cut, AUDIT_SAMPLE_SIZE, zlib.crc32(run_id.encode()) & 0x7FFFFFFF,
                             run_id=run_id, queue=shipped, period=period_label(period))
    return list(draw.entity_ids), float(draw.inclusion_probability), f"Sorteo {draw.draw_id}."


def _write_worksheet(view: pd.DataFrame, queue_ids, audit_ids, p: float, period, run_id: str, note: str,
                     out_dir: str) -> dict:
    """R-07 analyst sheet: 50 random queue cases + the 50 below-cut draw, blinded (audit_worksheet.py)."""
    import zlib

    from src.evaluation.audit_worksheet import build_worksheet, render_worksheet_markdown, write_worksheet

    seed = zlib.crc32(f"{run_id}:queue".encode()) & 0x7FFFFFFF
    sheet, key = build_worksheet(queue_ids, view["period"].to_dict(), audit_ids, period, p, seed=seed,
                                 draw_id=note.removeprefix("Sorteo ").rstrip("."))
    md = render_worksheet_markdown(key, k_queue=len(queue_ids), seed=seed, below_note=note)
    return write_worksheet(sheet, key, out_dir, md)


def run_taxonomy(models: dict, df: pd.DataFrame, keys: pd.DataFrame, schema, oot_mask, *, run_id: str,
                 segment_col: str, out_dir: str, logger=None, document_col: str = "") -> Optional[dict]:
    """Queue at the P95 entity cut, the run's audit draw below it, and the written table."""
    if not np.any(oot_mask) or not schema.entity_col:
        return None
    shipped, inputs = pipeline_inputs(models, df, keys, schema, oot_mask, segment_col, document_col)
    view = entity_view(inputs)
    k = int(np.ceil(len(view) * QUEUE_SHARE))
    queue_ids = list(view.sort_values("score", ascending=False, kind="stable").index[:k])
    audit_ids, p, note = _audit_draw(view, queue_ids, run_id, shipped, inputs.period.max())
    table = taxonomy_table(view, queue_ids, audit_ids, p)
    md = render_taxonomy_markdown(table, k=k, n_audit=len(audit_ids), inclusion_probability=p,
                                  labelled=False, audit_note=note)
    paths = write_taxonomy(table, md, out_dir)
    paths.update(_write_worksheet(view, queue_ids, audit_ids, p, inputs.period.max(), run_id, note, out_dir))
    if logger is not None:
        logger.info("Error taxonomy of the %s queue (k=%d, audit draw %d): %s", shipped, k, len(audit_ids), paths)
    return {"paths": paths, "k": k, "audit_ids": audit_ids, "inclusion_probability": p}
