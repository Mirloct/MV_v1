"""Per-case refit stability in the analyst dashboard (STAT-013 follow-up, gap 18).

The analyst sees, beside each case, whether a refit of the detector that queued
it with another seed would still have queued it at the same P95 rule
(``refit_stability.queue_inclusion_by_case``). The cell reads "Estable" only when
every measured detector that queued the case kept it in at least 80% of refits;
"Inestable" otherwise; "No medida" when no detector that queued it was refit
(fusion is never refit) or the run had no refits. Never blank, never a guess.
"""
from __future__ import annotations

import html
from typing import Optional

__all__ = ["queued_by", "stability_header", "stability_view"]

_SHORT = {"iforest": "IF", "vae": "VAE", "fusion": "Fusión"}
_TITLE = ("Estabilidad al reajustar con otras semillas: veces que el detector que trajo el caso lo vuelve "
          "a poner en su cola P95 (misma regla). Mide solo sensibilidad a la semilla.")


def queued_by(eid: str, **queues) -> list:
    """Detectors whose P95 queue holds ``eid``, in the order given."""
    return [name for name, ids in queues.items() if eid in ids]


def stability_header(stability: Optional[dict]) -> str:
    return "" if stability is None else f'<th title="{html.escape(_TITLE, quote=True)}">Estabilidad</th>'


def _part(stability: dict, eid: str, detector: str) -> dict:
    entry = (stability.get("cases") or {}).get(eid, {}).get(detector)
    if entry is None:
        return {"detector": detector, "text": f"{_SHORT.get(detector, detector)} no medida", "measured": False}
    text = f"{_SHORT.get(detector, detector)} {entry['refits_in_top_k']}/{entry['refits']}"
    return {"detector": detector, "text": text, "measured": True, "stable": entry["stability_flag"] == "stable",
            "ci": f"IC95% {entry['ci_low']:.2f}–{entry['ci_high']:.2f}"}


def _label(parts: list) -> str:
    measured = [p for p in parts if p["measured"]]
    if not measured:
        return "No medida"
    return "Estable" if all(p["stable"] for p in measured) else "Inestable"


def stability_view(stability: Optional[dict], eid: str, queued_by: list) -> tuple:
    """``(td_html, profile_entry)`` for one case; ``("", None)`` when the column is off."""
    if stability is None:
        return "", None
    if stability.get("status") != "measured":
        reason = stability.get("reason", "sin datos")
        cell = f'<td class="stabcell stab-none" title="{html.escape(reason, quote=True)}">No medida</td>'
        return cell, {"label": "No medida", "detail": reason}
    parts = [_part(stability, eid, d) for d in queued_by]
    label = _label(parts)
    detail = " · ".join(p["text"] + (f" ({p['ci']})" if p.get("ci") else "") for p in parts)
    css = {"Estable": "stab-ok", "Inestable": "stab-bad"}.get(label, "stab-none")
    cell = (f'<td class="stabcell {css}" title="{html.escape(detail, quote=True)}">{label}'
            f'<small>{html.escape(" · ".join(p["text"] for p in parts))}</small></td>')
    return cell, {"label": label, "detail": detail}
