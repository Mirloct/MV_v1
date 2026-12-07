"""Per-run analyst worksheet for review item R-07: 50 queue cases + 50 below the cut.

Why
---
``audit_sample.py`` draws and logs the random sample below the queue cut, but a
draw nobody reviews changes nothing. This module turns each run's draw into the
thing an analyst actually fills in, and reads it back without ever turning an
untagged case into a negative:

* **Two strata, both random.** ``queue``: a simple random sample of
  ``n_queue`` entities from the shipped queue (all of them when the queue is
  smaller); its precision estimates the queue's precision without reviewing
  every case. ``below_cut``: the run's logged R-07 draw (``n_below`` entities
  strictly below the cut). Known inclusion probabilities make both
  Horvitz-Thompson estimable (Horvitz & Thompson 1952).
* **Blinded.** The worksheet (``audit_worksheet.csv``) lists the cases in a
  seeded random order with no score, rank or stratum, so the analyst cannot
  tag "below the cut" cases as negative by expectation (review bias; the same
  reason diagnostic-accuracy studies blind the reference standard, STARD 2015
  item 15). The stratum and probabilities sit in ``audit_worksheet_key.csv``.
* **Already in the label contract.** Columns are ``entity_id, codmes, target``
  (plus ``order`` and ``notes``), what ``event_labels.load_event_labels`` reads,
  and tags are parsed by the loader's own ``_coerce_target``. A blank or
  unreadable ``target`` is *unknown* there and here. No ``status`` column on
  purpose: with one, the loader keeps only ``confirmed`` rows, so a tag typed
  without its status would be dropped silently.
  Dropped in ``data/reviewed_labels/`` the filled sheet feeds gate 4.5 and the
  R-07 count directly (the below-cut rows carry the draw's logged month, so
  ``audit_sample.audited_rows`` recognises them).
* **Unlisted is not negative.** ``summarise_worksheet`` uses tagged rows only and
  reports completion per stratum; entities that are not on the sheet are never
  read as 0.

Never shipped in the evidence packet: the sheet lists entity identifiers.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.evaluation.event_labels import _coerce_target
from src.evaluation.exceedance_alarm import wilson_interval

__all__ = ["N_QUEUE", "N_BELOW", "build_worksheet", "write_worksheet", "read_tags", "summarise_worksheet",
           "render_worksheet_markdown"]

N_QUEUE = 50
N_BELOW = 50


def _queue_sample(queue_ids: Sequence[str], n: int, seed: int) -> tuple:
    ids = [str(i) for i in queue_ids]
    if not ids:
        return [], 0.0
    k = min(n, len(ids))
    rng = np.random.default_rng(seed)
    return [str(i) for i in rng.choice(np.asarray(ids, dtype=object), size=k, replace=False)], k / len(ids)


def build_worksheet(queue_ids: Sequence[str], queue_period: dict, below_ids: Sequence[str], below_period,
                    below_probability: float, *, seed: int, n_queue: int = N_QUEUE,
                    draw_id: str = "") -> tuple:
    """``(worksheet, key)`` frames. ``queue_period[entity]`` is the month of its queued row."""
    q_ids, q_prob = _queue_sample(queue_ids, n_queue, seed)
    key = pd.DataFrame(
        [{"entity_id": e, "codmes": queue_period[e], "stratum": "queue", "inclusion_probability": q_prob,
          "n_stratum": len(queue_ids), "draw_id": f"queue-{seed}"} for e in q_ids]
        + [{"entity_id": str(e), "codmes": below_period, "stratum": "below_cut",
            "inclusion_probability": float(below_probability),
            "n_stratum": int(round(len(below_ids) / below_probability)) if below_probability > 0 else 0,
            "draw_id": draw_id} for e in below_ids])
    if key.empty:
        return key.assign(order=[]), key
    if key["entity_id"].duplicated().any():
        raise ValueError("an entity is both in the queue sample and below the cut: the strata must be disjoint")
    order = np.random.default_rng(seed + 1).permutation(len(key)) + 1
    key = key.assign(order=order).sort_values("order", kind="stable").reset_index(drop=True)
    sheet = key[["order", "entity_id", "codmes"]].assign(target="", notes="")
    return sheet, key


def write_worksheet(sheet: pd.DataFrame, key: pd.DataFrame, out_dir: str, markdown: str = "") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {"worksheet": os.path.join(out_dir, "audit_worksheet.csv"),
             "key": os.path.join(out_dir, "audit_worksheet_key.csv")}
    sheet.to_csv(paths["worksheet"], index=False)
    key.to_csv(paths["key"], index=False)
    if markdown:
        paths["md"] = os.path.join(out_dir, "audit_worksheet.md")
        with open(paths["md"], "w", encoding="utf-8") as fh:
            fh.write(markdown)
    return paths


def read_tags(filled: pd.DataFrame) -> pd.Series:
    """``entity_id -> 1.0 / 0.0 / NaN`` with the label loader's own parser: blank or invalid is unknown."""
    tags, _, _ = _coerce_target(filled["target"])
    return pd.Series(tags.to_numpy(dtype=float), index=filled["entity_id"].astype(str).to_numpy())


def _stratum(key: pd.DataFrame, tags: pd.Series, name: str, confidence: float) -> dict:
    sub = key[key["stratum"] == name]
    y = tags.reindex(sub["entity_id"].astype(str)).to_numpy(dtype=float)
    tagged = ~np.isnan(y)
    n, pos = int(tagged.sum()), int(np.nansum(y))
    out = {"n_sampled": len(sub), "n_tagged": n, "n_positive": pos,
           "n_population": int(sub["n_stratum"].iloc[0]) if len(sub) else 0}
    if n:
        lo, hi = wilson_interval(pos / n, n, confidence)
        out.update(rate=pos / n, rate_ci=(lo, hi), positives_est=(pos / n * out["n_population"],
                                                                   lo * out["n_population"], hi * out["n_population"]))
    return out


def summarise_worksheet(key: pd.DataFrame, tags: pd.Series, confidence: float = 0.95) -> dict:
    """Queue precision, positives estimated below the cut and recall at capacity, tagged rows only.

    Each stratum's positives = tagged positive rate x stratum population (Horvitz-Thompson with
    equal inclusion probabilities); recall at capacity = queue positives / (queue + below-cut
    positives), interval from the Wilson bounds of both strata (conservative corners). Untagged
    cases are assumed missing at random; completion is reported so a reader can judge that.
    """
    q, b = _stratum(key, tags, "queue", confidence), _stratum(key, tags, "below_cut", confidence)
    out = {"queue": q, "below_cut": b, "recall_at_capacity": None}
    if "positives_est" in q and "positives_est" in b:
        (tq, tq_lo, tq_hi), (mb, mb_lo, mb_hi) = q["positives_est"], b["positives_est"]
        out["recall_at_capacity"] = {"estimate": _share(tq, mb), "ci_low": _share(tq_lo, mb_hi),
                                     "ci_high": _share(tq_hi, mb_lo)}
    return out


def _share(a: float, b: float) -> Optional[float]:
    return round(a / (a + b), 4) if a + b > 0 else None


def render_worksheet_markdown(key: pd.DataFrame, *, k_queue: int, seed: int, below_note: str) -> str:
    """Analyst instructions written beside the sheet."""
    n_q, n_b = int((key["stratum"] == "queue").sum()), int((key["stratum"] == "below_cut").sum())
    return "\n".join([
        "# Hoja de auditoría R-07", "",
        f"`audit_worksheet.csv` tiene {n_q + n_b} casos en orden aleatorio: {n_q} sorteados de la cola "
        f"({k_queue} entidades) y {n_b} sorteados al azar bajo el corte. La hoja no dice cuáles son cuáles "
        "a propósito: se revisan todos igual. " + below_note, "",
        "**Cómo llenarla.** En `target` escribir 1 (anomalía confirmada) o 0 (revisado, no es anomalía). Lo "
        "que no se pudo revisar queda en blanco: se trata como desconocido, nunca como 0. Las entidades que "
        "no están en la hoja tampoco son negativas. `notes` es libre.", "",
        "**Después.** Copiar la hoja llena en `data/reviewed_labels/`. La siguiente corrida la lee como "
        "etiquetas revisadas (compuerta 4.5) y cuenta los casos bajo el corte para R-07: las etiquetas no "
        "ajustan umbrales ni cambian la regla de fusión hasta tener al menos 30 entidades auditadas bajo el "
        "corte.", "",
        f"Sorteos reproducibles: semilla de la cola {seed}; el sorteo bajo el corte queda en "
        "`artifacts/audit_samples.jsonl`. La clave de estratos y probabilidades está en "
        "`audit_worksheet_key.csv` (no abrirla antes de etiquetar).", ""])
