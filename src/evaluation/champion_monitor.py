"""Monthly monitoring of the frozen champion: one row per signal, with the action it asks for.

Data sources / inputs: the champion's training quantiles and dates
(``src/utils/champion.py``), this month's raw panel and the fusion's exceedance
verdicts. Writes ``champion_monitor.{json,md}``.
Created: 2026-12-27
Last modified: 2026-12-27
Changelog: 2026-12-27 — first version.

Thresholds. PSI 0.10/0.25 is the industry rule of thumb (Lewis 1994); it has no
error rate and ignores sample size (Yurdakul & Naranjo 2020), so the report also
prints the PSI pure sampling noise would give. Six months of maximum age and 20% of
drifted variables are judgement, not measured optima.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence

import pandas as pd

from src.evaluation.drift_monitor import PSI_MODERATE, PSI_SHIFTED, compare

MAX_AGE_MONTHS = 6
RED_SHARE_SHIFTED = 0.20
_BINS = 10


def _row(signal: str, value: str, threshold: str, status: str, action: str) -> dict:
    return {"signal": signal, "value": value, "threshold": threshold, "status": status, "action": action}


def age_signal(age: int) -> dict:
    status = "rojo" if age > MAX_AGE_MONTHS else "amarillo" if age >= MAX_AGE_MONTHS - 1 else "verde"
    action = {"verde": "Seguir con el campeón.",
              "amarillo": "Programar la suite completa (python main.py) para el próximo mes.",
              "rojo": "Correr la suite completa y decidir si el candidato reemplaza al campeón."}[status]
    return _row("Antigüedad del modelo", f"{age} meses", f"máximo {MAX_AGE_MONTHS}", status, action)


def drift_signal(rows: Sequence[Mapping], n_rows: int, seasonal: Sequence[str] = ()) -> dict:
    shifted = [r["variable"] for r in rows if r["psi"] >= PSI_SHIFTED]
    moderate = [r["variable"] for r in rows if PSI_MODERATE <= r["psi"] < PSI_SHIFTED]
    share = len(shifted) / len(rows) if rows else 0.0
    status = "rojo" if share > RED_SHARE_SHIFTED else "amarillo" if shifted else "verde"
    action = {"verde": "Ninguna.",
              "amarillo": f"Revisar la fuente de {', '.join(shifted[:5])}: ¿cambió el negocio o la extracción?",
              "rojo": "Validar la extracción. Si los datos son correctos, correr la suite completa y evaluar "
                      "reentrenar."}[status]
    if seasonal and shifted:
        action += f" El mes incluye temporada declarada ({', '.join(seasonal)}): comparar antes con el año anterior."
    noise = (_BINS - 1) / max(n_rows, 1)
    return _row("Deriva de variables (PSI)",
                f"{len(shifted)} de {len(rows)} con PSI de {PSI_SHIFTED:.2f} o más; {len(moderate)} moderadas",
                f"0 variables; rojo sobre {RED_SHARE_SHIFTED:.0%} (el azar solo daría PSI de {noise:.3f})", status, action)


def exceedance_signal(detector: str, verdict: Mapping) -> dict:
    state = verdict.get("status")
    status = {"high": "rojo", "low": "rojo", "ok": "verde"}.get(state, "amarillo")
    action = {"high": f"{detector} satura y ordena casi solo la cola: buscar cambio de escala o categoría nueva "
                      "antes de repartir los casos.",
              "low": f"{detector} dejó de aportar: revisar columnas rotas o constantes.",
              "ok": "Ninguna."}.get(state, "Muestra insuficiente para juzgar: acumular más meses.")
    return _row(f"Alertas de {detector} sobre su P95 de referencia", f"{verdict.get('share', float('nan')):.1%}",
                f"entre {verdict.get('ci_low', float('nan')):.1%} y {verdict.get('ci_high', float('nan')):.1%} "
                "(intervalo de no alarma 99.8%)", status, action)


def schema_signal(ignored: Sequence[str]) -> dict:
    return _row("Columnas nuevas que el modelo no conoce", str(len(ignored)), "0",
                "amarillo" if ignored else "verde",
                f"Evaluar en la próxima suite completa: {', '.join(ignored[:5])}." if ignored else "Ninguna.")


def monitor(champion, df: pd.DataFrame, score_mask, latest, verdicts: Mapping, ignored: Sequence[str],
            seasonal: Sequence[str] = ()) -> dict:
    recent = df.loc[score_mask]
    rows = compare(champion.state["train_quantiles"], recent)
    signals = [age_signal(champion.age_months(latest)), drift_signal(rows, len(recent), seasonal),
               schema_signal(ignored), *(exceedance_signal(n, v) for n, v in (verdicts or {}).items())]
    order = ("rojo", "amarillo", "verde")
    overall = min((s["status"] for s in signals), key=order.index)
    return {"status": overall, "champion": champion.manifest, "panel_through": str(pd.Timestamp(latest).date()),
            "signals": signals, "variables": rows}


def to_markdown(result: Mapping, run_id: str) -> str:
    m = result["champion"]
    lines = [f"# Monitoreo del modelo aprobado: {result['status']}", "",
             f"Corrida `{run_id}` con datos hasta {result['panel_through']}. Modelo `{m['run_id']}`, entrenado con "
             f"datos hasta {m['trained_through']} y aprobado por {m['approved_by']} el {m['approved_at'][:10]}.", "",
             "| Señal | Valor | Umbral | Estado | Acción |", "|---|---|---|---|---|"]
    lines += [f"| {s['signal']} | {s['value']} | {s['threshold']} | {s['status']} | {s['action']} |"
              for s in result["signals"]]
    top = sorted(result["variables"], key=lambda r: -r["psi"])[:10]
    lines += ["", "## Variables con mayor deriva", "", "| Variable | PSI | KS |", "|---|---|---|"]
    lines += [f"| {r['variable']} | {r['psi']:.3f} | {r['ks']:.3f} |" for r in top]
    lines += ["", "Una señal en rojo pide una decisión de una persona. Esta corrida no reentrena ni cambia el modelo."]
    return "\n".join(lines) + "\n"


def write(result: Mapping, run_id: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    out = {"json": os.path.join(out_dir, "champion_monitor.json"), "md": os.path.join(out_dir, "champion_monitor.md")}
    with open(out["json"], "w", encoding="utf-8") as fh:
        json.dump({"run_id": run_id, **result}, fh, indent=2, ensure_ascii=False, default=str)
    with open(out["md"], "w", encoding="utf-8") as fh:
        fh.write(to_markdown(result, run_id))
    return out
