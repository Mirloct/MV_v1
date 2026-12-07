"""Input drift between consecutive runs: did the data the model is refit on move?

Why
---
Every run refits the detectors from scratch, so nothing is overwritten. What moves is the *reference*: the
train median and scale that define "unusual" (Phase 8d), the Isolation Forest's idea of dense space, the VAE's
reconstruction baseline. When the train window shifts, a pattern that was extreme last run can stop being
extreme. ``pattern_registry`` reports that on the output side; this module reports it on the input side, per
variable, so the cause is visible next to the symptom.

What it does
------------
Each run stores, per numeric variable, 21 quantiles (0, 5%, ..., 100%) of its train block in
``artifacts/drift_history.jsonl``. It holds no row, no identifier and no raw value besides those quantiles.
The next run measures its own train block against the *previous* run's quantiles:

* **PSI** (population stability index, Siddiqi 2006), with the previous run's deciles as bins: 0.10 and 0.25 are
  the usual "moderate" and "shifted" lines.
* **KS-like distance**: the largest gap between the new empirical CDF, read at the previous quantile points,
  and the CDF they define. A distance, not a test; no p-value is claimed.

Diagnostic only. It changes no score, queue or default, and never raises.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.utils import paths

__all__ = ["QUANTILES", "PSI_MODERATE", "PSI_SHIFTED", "summarise", "compare", "read_last", "drift_phase",
           "render_markdown", "seasonal_overlap"]

QUANTILES = np.linspace(0.0, 1.0, 21)
PSI_MODERATE, PSI_SHIFTED = 0.10, 0.25
_EPS = 1e-4
MIN_ROWS = 50


def summarise(train: pd.DataFrame, numeric: Sequence[str]) -> dict:
    """``{variable: 21 quantiles}`` of the train block (non-finite values dropped)."""
    out = {}
    for col in numeric:
        values = pd.to_numeric(train[col], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) >= MIN_ROWS:
            out[col] = [float(q) for q in np.quantile(values, QUANTILES)]
    return out


def _psi_and_ks(old_q: Sequence[float], values: np.ndarray) -> tuple:
    """PSI over the previous deciles and the largest CDF gap at the previous quantile points."""
    old = np.asarray(old_q, dtype=float)
    deciles, probs = old[::2], QUANTILES[::2]            # 0, 10%, ..., 100%
    inner = np.unique(deciles[1:-1])                     # tied deciles collapse into one edge
    counts = np.bincount(np.searchsorted(inner, values, side="left"), minlength=len(inner) + 1)
    cum_expected = [probs[deciles <= edge].max() for edge in inner]   # mass the old run put at or below the edge
    expected = np.diff(np.concatenate([[0.0], cum_expected, [1.0]]))
    actual = np.clip(counts / len(values), _EPS, None)
    expected = np.clip(expected, _EPS, None)
    psi = float(np.sum((actual - expected) * np.log(actual / expected)))
    cdf = np.searchsorted(np.sort(values), old, side="right") / len(values)
    return psi, float(np.max(np.abs(cdf - QUANTILES)))


def _verdict(psi: float) -> str:
    return "shifted" if psi >= PSI_SHIFTED else "moderate" if psi >= PSI_MODERATE else "stable"


def compare(previous: Mapping[str, Sequence[float]], train: pd.DataFrame) -> list:
    """Per variable present in both runs: PSI, KS-like distance and a verdict, most shifted first."""
    rows = []
    for col, old_q in previous.items():
        if col not in train.columns:
            continue
        values = pd.to_numeric(train[col], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < MIN_ROWS:
            continue
        psi, ks = _psi_and_ks(old_q, values)
        rows.append({"variable": col, "psi": psi, "ks": ks, "verdict": _verdict(psi)})
    return sorted(rows, key=lambda r: -r["psi"])


def read_last(history_path: str, run_id: str) -> Optional[dict]:
    """The latest stored summary from a run other than ``run_id``."""
    if not os.path.isfile(history_path):
        return None
    last = None
    with open(history_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                if rec.get("run_id") != run_id:
                    last = rec
    return last


def seasonal_overlap(oot_periods: Sequence, months: Sequence[int]) -> list:
    """The out-of-time periods that fall in a month the owner declared seasonal (``YYYY-MM`` strings)."""
    wanted = {int(m) for m in months}
    stamps = pd.to_datetime(pd.Series(list(oot_periods)), errors="coerce").dropna()
    return [f"{t.year}-{t.month:02d}" for t in stamps if t.month in wanted]


def _seasonal_lines(overlap: Sequence[str], months: Sequence[int]) -> list:
    if not months:
        return []
    if not overlap:
        return ["", f"Meses estacionales declarados ({', '.join(map(str, months))}): ninguno cae en la ventana OOT."]
    return ["", f"**Estacionalidad.** La ventana OOT incluye {', '.join(overlap)}, mes(es) que el dueño del mart declaró "
            f"estacionales ({', '.join(map(str, months))}). Una cola o un `oot_exceedance_verdict` alto en esos meses "
            "puede ser calendario y no anomalía: léelos junto con la corrida de otra ventana antes de actuar."]


def render_markdown(result: Mapping) -> str:
    lines = ["# Deriva de entrada entre corridas", ""]
    seasonal = _seasonal_lines(result.get("seasonal_overlap", []), result.get("seasonal_months", []))
    if result.get("status") == "first_run":
        lines += ["Es la primera corrida con historial: se guardó el resumen de este bloque de entrenamiento "
                  "y la próxima corrida lo compara.", ""]
        return "\n".join(lines + seasonal)
    rows = result["variables"]
    shifted = [r for r in rows if r["verdict"] != "stable"]
    lines += [f"Comparado con la corrida `{result['previous_run_id']}`. {len(shifted)} de {len(rows)} variables "
              f"con PSI >= {PSI_MODERATE} (moderado) o >= {PSI_SHIFTED} (desplazado). Solo informa: no cambia "
              "ningún score ni la cola.", "",
              "| Variable | PSI | Distancia KS | Veredicto |", "|---|---|---|---|"]
    lines += [f"| {r['variable']} | {r['psi']:.3f} | {r['ks']:.3f} | {r['verdict']} |" for r in rows[:15]]
    lines += ["", "Si un patrón confirmado aparece como `leaking` en `pattern_memory.md` y sus variables están "
              "aquí como `shifted`, la causa probable es que la ventana de entrenamiento se movió."]
    return "\n".join(lines + seasonal)


def _add_seasonality(result: dict, oot_periods: Sequence, months: Sequence[int], logger) -> None:
    result["seasonal_months"] = [int(m) for m in months]
    result["seasonal_overlap"] = seasonal_overlap(oot_periods, months) if months else []
    if result["seasonal_overlap"]:
        logger.warning("Seasonality: the OOT window includes %s, declared seasonal; read exceedance accordingly.",
                       ", ".join(result["seasonal_overlap"]))


def drift_phase(df: pd.DataFrame, numeric: Sequence[str], train_mask: np.ndarray, run_id: str, out_dir: str,
                logger, *, history_path: Optional[str] = None, oot_periods: Sequence = (),
                seasonal_months: Sequence[int] = ()) -> dict:
    """Compare with the previous run, write ``drift_report.{json,md}``, store this run's summary; never raises."""
    history_path = history_path or paths.DRIFT_HISTORY_PATH
    try:
        train = df.loc[train_mask, list(numeric)]
        previous = read_last(history_path, run_id)
        if previous is None:
            result = {"status": "first_run", "run_id": run_id, "variables": []}
        else:
            result = {"status": "compared", "run_id": run_id, "previous_run_id": previous["run_id"],
                      "variables": compare(previous["quantiles"], train)}
        _add_seasonality(result, oot_periods, seasonal_months, logger)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "drift_report.json"), "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        with open(os.path.join(out_dir, "drift_report.md"), "w", encoding="utf-8") as fh:
            fh.write(render_markdown(result))
        os.makedirs(os.path.dirname(history_path) or ".", exist_ok=True)
        with open(history_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"run_id": run_id, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "quantiles": summarise(train, numeric)}) + "\n")
        shifted = [r["variable"] for r in result["variables"] if r["verdict"] == "shifted"]
        if shifted:
            logger.warning("Input drift: %d variable(s) shifted since run %s (%s); see drift_report.md.",
                           len(shifted), result["previous_run_id"], ", ".join(shifted[:5]))
        return result
    except Exception as exc:  # noqa: BLE001 - diagnostic; the run continues
        logger.warning("Drift monitor failed (%s: %s); the run continues.", type(exc).__name__, exc)
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
