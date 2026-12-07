"""Where a filled zero and a real zero are the same number: the null/zero collision, per column.

Why
---
The pipeline fills a missing numeric with 0.0 and adds no missing indicator (explicit project decision, see
``_make_numeric_imputer``). The real mart's datasheet (docs/datasheets/datasheet_real_mart_202612.md, section 5)
says the only source of nulls is ratios whose denominator is null, and that a zero is a real value there. For
such a column a model input of 0 means either "the ratio is zero" or "there is no ratio", and the detectors
cannot tell which. That is the same "unknown reads as normal" pattern as FUS-018 (recurrence P-18).

What this measures (train block only, raw values before any imputation)
-----------------------------------------------------------------------
Per numeric column with at least one null: how many rows are null, how many are real zeros, and the
*ambiguity* = nulls / (nulls + real zeros): the share of the model's zeros that are really "no data". A column is
``material`` when its ambiguity is at least 20% and nulls are at least 1% of rows. The number says where a missing
indicator could matter; it does not say the indicator helps. That needs the planted-anomaly re-check on the real
panel, so this module recommends and never switches (AGENTS.md rule 9).

Diagnostic only; it changes no score, queue or default and never raises.
"""
from __future__ import annotations

import json
import os
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["MATERIAL_AMBIGUITY", "MATERIAL_NULL_SHARE", "collision_table", "render_markdown", "missing_zero_phase"]

MATERIAL_AMBIGUITY = 0.20
MATERIAL_NULL_SHARE = 0.01


def collision_table(train: pd.DataFrame, numeric: Sequence[str]) -> list:
    """One row per column with nulls: material ones first, then by ambiguity."""
    rows = []
    n = len(train)
    for col in numeric:
        values = pd.to_numeric(train[col], errors="coerce")
        n_null = int(values.isna().sum())
        if n_null == 0:
            continue
        n_zero = int((values == 0).sum())
        ambiguity = n_null / (n_null + n_zero)
        material = ambiguity >= MATERIAL_AMBIGUITY and n_null / n >= MATERIAL_NULL_SHARE
        rows.append({"variable": col, "n_rows": n, "n_null": n_null, "n_real_zero": n_zero,
                     "null_share": n_null / n, "ambiguity": ambiguity,
                     "verdict": "material" if material else "minor"})
    return sorted(rows, key=lambda r: (r["verdict"] != "material", -r["ambiguity"]))


def render_markdown(result: Mapping) -> str:
    rows = result["variables"]
    lines = ["# Nulos y ceros: cuándo el cero imputado se confunde con un cero real", ""]
    if not rows:
        return "\n".join(lines + ["Ninguna columna numérica tiene nulos en el bloque de entrenamiento: no hay "
                                  "nada que confundir.", ""])
    material = [r for r in rows if r["verdict"] == "material"]
    lines += [f"El pipeline imputa 0 a los nulos y no agrega indicador. {len(rows)} columna(s) tienen nulos; "
              f"{len(material)} son `material` (ambigüedad >= {MATERIAL_AMBIGUITY:.0%} y nulos >= "
              f"{MATERIAL_NULL_SHARE:.0%} de las filas). Ambigüedad = nulos / (nulos + ceros reales): qué parte de "
              "los ceros que ven los detectores en realidad es \"no hay dato\".", "",
              "| Variable | Nulos | Ceros reales | % nulos | Ambigüedad | Veredicto |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['variable']} | {r['n_null']} | {r['n_real_zero']} | {r['null_share']:.1%} | "
              f"{r['ambiguity']:.0%} | {r['verdict']} |" for r in rows[:20]]
    lines += ["", "Esto solo mide dónde importaría un indicador de faltante; no dice que ayude. Si hay columnas "
              "`material`, la recomendación es probarlo en esta corrida real con anomalías plantadas antes de "
              "cambiar nada (AGENTS.md, regla 9). Sin recomendación de cambio de default aquí."]
    return "\n".join(lines)


def missing_zero_phase(df: pd.DataFrame, numeric: Sequence[str], train_mask: np.ndarray, out_dir: str,
                       logger) -> dict:
    """Write ``missing_zero_collision.{json,md}``; never raises (diagnostic)."""
    try:
        result = {"variables": collision_table(df.loc[train_mask, list(numeric)], numeric)}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "missing_zero_collision.json"), "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        with open(os.path.join(out_dir, "missing_zero_collision.md"), "w", encoding="utf-8") as fh:
            fh.write(render_markdown(result))
        material = [r["variable"] for r in result["variables"] if r["verdict"] == "material"]
        if material:
            logger.warning("Null/zero collision: %d column(s) where a filled zero is often 'no data' (%s); see "
                           "missing_zero_collision.md.", len(material), ", ".join(material[:5]))
        return result
    except Exception as exc:  # noqa: BLE001 - diagnostic; the run continues
        logger.warning("Null/zero diagnostic failed (%s: %s); the run continues.", type(exc).__name__, exc)
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
