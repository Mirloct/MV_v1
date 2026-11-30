"""One verdict sheet for the VAE-vs-ECOD choice: both evidence sources side by side.

Data sources / inputs: ``detector_comparison.compare_detectors`` (labelled
OOT comparison, or label-free agreement) and ``default_check.run_check``
(planted anomalies in a copy of the validation block, decision
``second_detector``).
Created: 2026-11-30

Why this exists: the two reports can disagree in the same run. On a
synthetic run the comparison reads the generator's OOT labels (PR-AUC) while
the planted check reads recall on planted anomaly types, so ECOD can win one
and tie the other. Each is right about what it measures; the reader needs to
see both and know which one decides on real data.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Mapping, Optional

GOVERNING_RULE = (
    "On real data the evidence ranks: (1) analyst-reviewed labels, when gate 4.5 "
    "authorises them, because they measure real anomalies; (2) otherwise the planted-anomaly "
    "check, because it measures this panel's sensitivity to the four anomaly types; "
    "(3) the offline benchmark only when neither exists. Synthetic ground-truth labels "
    "describe the generator, not the real panel, so they never decide a real-data choice. "
    "Nothing switches automatically: the user chooses after the real-data run."
)


def _comparison_view(comparison: Optional[Mapping], real_labels: bool) -> dict:
    if not comparison:
        return {"available": False}
    rec = comparison.get("recommendation") or {}
    kind = ("real labels" if comparison.get("labels_available") and real_labels
            else "synthetic labels" if comparison.get("labels_available") else "no labels")
    return {"available": True, "choice": rec.get("choice"), "basis": rec.get("basis"),
            "why": rec.get("why"), "label_kind": kind}


def _planted_view(check: Optional[Mapping]) -> dict:
    d = ((check or {}).get("decisions") or {}).get("second_detector")
    if not d:
        return {"available": False}
    choice = {"switch": d.get("recommend"), "keep": d.get("reference")}.get(d.get("verdict"))
    return {"available": True, "verdict": d.get("verdict"), "choice": choice, "why": d.get("why")}


def _governing(comp: dict, planted: dict) -> str:
    if comp.get("label_kind") == "real labels":
        return "comparison"
    if planted.get("choice"):
        return "planted_check"
    return "comparison" if comp.get("available") else "none"


def reconcile(comparison: Optional[Mapping], check: Optional[Mapping], real_labels: bool) -> dict:
    """Both recommendations, whether they agree, and which governs for this run's data."""
    comp, planted = _comparison_view(comparison, real_labels), _planted_view(check)
    both = comp.get("choice") and planted.get("choice")
    return {"comparison": comp, "planted_check": planted,
            "agree": (comp["choice"] == planted["choice"]) if both else None,
            "governs": _governing(comp, planted), "rule": GOVERNING_RULE}


_GOVERNS_TEXT = {"comparison": "the labelled comparison", "planted_check": "the planted-anomaly check",
                 "none": "no evidence in this run (offline benchmark only)"}


def headline(ev: dict) -> str:
    """One sentence for the log and the report."""
    comp, planted = ev["comparison"], ev["planted_check"]
    parts = [f"comparison -> {str(comp.get('choice') or 'n/a').upper()} ({comp.get('label_kind', 'not run')})",
             f"planted check -> {str(planted.get('verdict') or 'not run').upper()}"
             + (f" {str(planted['choice']).upper()}" if planted.get("choice") else "")]
    tail = {True: "They agree.", False: "They DISAGREE.", None: ""}[ev["agree"]]
    return f"VAE vs ECOD: {'; '.join(parts)}. {tail} Governs here: {_GOVERNS_TEXT[ev['governs']]}.".replace("  ", " ")


def _rows(ev: Mapping) -> list[tuple[str, str, str, str]]:
    c, p = ev["comparison"], ev["planted_check"]
    return [("Comparación VAE vs ECOD (detector_comparison.md)",
             str(c.get("choice") or "—").upper(), c.get("label_kind", "no ejecutada"), c.get("why") or "—"),
            ("Re-verificación con anomalías plantadas (real_data_default_check.md)",
             f"{str(p.get('verdict') or '—').upper()} {str(p.get('choice') or '').upper()}".strip(),
             "anomalías plantadas en validación", p.get("why") or "—")]


def to_markdown(ev: Optional[Mapping]) -> str:
    if not ev:
        return ""
    lines = ["## VAE vs ECOD: las dos evidencias", "", headline(ev), "",
             "| Fuente | Recomienda | Base | Por qué |", "|---|---|---|---|"]
    lines += ["| " + " | ".join(x.replace("|", "/") for x in r) + " |" for r in _rows(ev)]
    lines += ["", f"**Cuál decide con datos reales.** {ev['rule']}", ""]
    return "\n".join(lines)


def to_html(ev: Optional[Mapping]) -> str:
    if not ev:
        return ""
    body = "".join("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in r) + "</tr>" for r in _rows(ev))
    return ("<h2 id='vae-vs-ecod'>VAE vs ECOD: las dos evidencias</h2><div class='card'>"
            f"<p class='lead'>{html.escape(headline(ev))}</p><div class='table-wrap'><table><thead><tr>"
            "<th>Fuente</th><th>Recomienda</th><th>Base</th><th>Por qué</th></tr></thead><tbody>"
            f"{body}</tbody></table></div><p><strong>Cuál decide con datos reales.</strong> "
            f"{html.escape(ev['rule'])}</p></div>")


def write_evidence(ev: dict, out_dir) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "detector_choice_evidence.json"
    path.write_text(json.dumps(ev, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return str(path)
