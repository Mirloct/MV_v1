"""Self-contained page with the run's progress and why each case landed where it did.

Inputs: the trace assembled by ``agent.run_agent``.
Created: 2026-12-22

This is an audit view of every candidate, not the operational queue (scripts/build_triaged_dashboard.py).
Its Content-Security-Policy forbids any external request; every package value is escaped.
"""
from __future__ import annotations

import html

from src.triage_agent.experts import CONCEPT_LABELS, CONTEXT_EXPERTS

REFRESH_SECONDS = 3
PRIORITIES = {"high": "Alta", "medium": "Media", "low": "Baja", "needs_review": "Requiere revisión"}
STATES = {"pending": ("○", "Pendiente"), "running": ("◐", "En curso"), "done": ("✓", "Listo"), "failed": ("✕", "Falló")}
_CSP = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
_STYLE = """
:root{color-scheme:light dark;--bg:#fff;--ink:#191919;--soft:#666;--line:#e2e2e2;--track:#ededed;--mark:#257de0}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#333;--track:#2b2b2b;--mark:#338ced}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:0 auto;padding:24px 20px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px}
p{margin:4px 0;max-width:75ch}.soft{color:var(--soft)}.notice{border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:16px 0}
.stages{list-style:none;margin:0;padding:0}.stages li{display:grid;grid-template-columns:22px 260px 90px 1fr;gap:8px;padding:6px 0;border-bottom:1px solid var(--line)}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:900px}th{font-size:13px;color:var(--soft);font-weight:500}
th,td{text-align:left;padding:8px 10px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}td.n{font-variant-numeric:tabular-nums}
.bar{position:relative;width:110px;height:8px;border-radius:4px;background:var(--track);margin-top:7px}
.bar i{position:absolute;top:0;height:8px;border-radius:4px;background:var(--mark);min-width:4px}
.cell{display:flex;gap:8px}.cell span{min-width:44px;font-variant-numeric:tabular-nums}
tbody tr:first-child td{border-bottom:0;padding-bottom:2px}.why td{padding-top:0;color:var(--soft)}details{max-width:90ch}summary{cursor:pointer}code{font-size:12px;overflow-wrap:anywhere}
input{font:inherit;padding:7px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);width:min(100%,360px)}
@media(max-width:640px){.stages li{grid-template-columns:22px 1fr auto}.stages li span:last-child{grid-column:2/-1;color:var(--soft)}}
"""
_SCRIPT = """
const box=document.getElementById('find');
if(box)box.addEventListener('input',()=>{const q=box.value.trim().toLowerCase();
document.querySelectorAll('tbody').forEach(r=>{r.hidden=q!==''&&!r.textContent.toLowerCase().includes(q)})});
"""


def _text(value) -> str:
    return html.escape(str(value), quote=True)


def _name(expert: str) -> str:
    return CONCEPT_LABELS.get(expert) or CONTEXT_EXPERTS.get(expert, expert)


def _bar(left: float, width: float, title: str) -> str:
    return f'<div class="bar" title="{_text(title)}"><i style="left:{left:.1f}%;width:{width:.1f}%"></i></div>'


def _share_cell(value) -> str:
    if value is None:
        return "sin dato"
    return f'<div class="cell"><span>{value:.0%}</span>{_bar(0, 100 * value, f"{value:.1%}")}</div>'


def _range_cell(rank: dict, total: int) -> str:
    low, high = rank["rank_low"], rank["rank_high"]
    left = 100 * (low - 1) / total
    label = f"{low:.0f}–{high:.0f}"
    return (f'<div class="cell"><span>{label}</span>'
            f'{_bar(left, 100 * (high - low + 1) / total, f"Puesto {label} de {total} en el 90% de las ponderaciones")}</div>')


def _signal_line(signal: dict) -> str:
    name = _text(_name(signal["expert"])) + (f" · {_text(signal['column'])}" if signal["column"] else "")
    if signal["value"] is None:
        return f"<li>{name}: sin dato en la ventana</li>"
    unit = f" {_text(signal['unit'])}" if signal["unit"] else ""
    month = f" en {_text(signal['month'])}" if signal["month"] else ""
    paths = "".join(f" <code>{_text(p)}</code>" for p in signal["paths"][:4])
    return f"<li>{name}: {signal['value']:g}{unit}{month}; más extremo que el {signal['position']:.0%} de los demás.{paths}</li>"


def _why(case: dict, decision: dict) -> str:
    signals = "".join(_signal_line(s) for s in case["business"] + case["context"])
    doubts = "".join(f"<li>{_text(u)}</li>" for u in decision["uncertainties"]) or "<li>Ninguna registrada</li>"
    codes = ", ".join(_text(c) for c in decision["reason_codes"])
    return (f"<details><summary>{_text(decision['justification'])}</summary><p><b>Evidencia</b></p><ul>{signals}</ul>"
            f"<p><b>Incertidumbres</b></p><ul>{doubts}</ul>"
            f'<p class="soft">Códigos: {codes}. Acción propuesta: {_text(decision["proposed_action"])}</p></details>')


def _row(case: dict, trace: dict, axes: list, total: int) -> str:
    decision, rank = trace["decisions"][case["case_id"]], case.get("rank")
    position = rank["position"] if rank else "—"
    interval = _range_cell(rank, total) if rank else "—"
    inside = _share_cell(rank["acceptability"]) if rank and rank["acceptability"] is not None else "—"
    experts = "".join(f'<td class="n">{_share_cell(case["axes"].get(axis))}</td>' for axis in axes)
    chosen = "Sí" if decision["selected_for_review"] else "No"
    return (f'<tbody><tr><td class="n">{position}</td><td>{_text(trace["entities"][case["case_id"]])}</td><td>{chosen}</td>'
            f'<td>{PRIORITIES[decision["priority"]]}</td><td class="n">{interval}</td><td class="n">{inside}</td>{experts}'
            f'</tr><tr class="why"><td></td><td colspan="{5 + len(axes)}">{_why(case, decision)}</td></tr></tbody>')


def _table(trace: dict) -> str:
    cases = trace["cases"]
    if not cases:
        return ""
    axes, total = list(cases[0]["axes"]), max(1, trace["counts"]["ranked"])
    heads = "".join(f"<th>{_text(_name(axis))}</th>" for axis in axes)
    rows = "".join(_row(case, trace, axes, total) for case in cases)
    return ('<h2>Decisión por caso</h2><p class="soft">Cada señal muestra de qué parte de los demás candidatos es más extrema. '
            "El rango cubre el 90% de las ponderaciones probadas: si es ancho, el puesto depende de cuánto pese cada señal.</p>"
            '<p><label for="find">Buscar</label><br><input id="find" type="search"></p><div class="wide"><table><thead><tr>'
            "<th>Puesto</th><th>Persona</th><th>Seleccionado</th><th>Prioridad</th><th>Rango del puesto</th>"
            f"<th>Entra en capacidad</th>{heads}</tr></thead>{rows}</table></div>")


def _stages(trace: dict) -> str:
    items = "".join(f"<li><span aria-hidden=\"true\">{STATES[s['state']][0]}</span><span>{_text(s['name'])}</span>"
                    f"<span class=\"soft\">{STATES[s['state']][1]}</span><span>{_text(s['detail'])}</span></li>"
                    for s in trace["stages"])
    return f'<h2>Avance</h2><ul class="stages">{items}</ul>'


def _notice(trace: dict) -> str:
    lines = ["Vista de auditoría de todos los candidatos. No es la cola operativa del analista."]
    if trace["policy"]["status"] != "approved":
        lines.append("La política está en borrador: nadie queda seleccionado y el orden es una simulación.")
    if trace["basis"] == "technical":
        lines.append("Aún no hay columnas asignadas a desbalance patrimonial ni a listas negativas. "
                     "El orden usa solo atipicidad, persistencia y acuerdo entre detectores.")
    return '<div class="notice">' + "".join(f"<p>{line}</p>" for line in lines) + "</div>"


def _seal(trace: dict) -> str:
    if "record" not in trace:
        return ""
    network, record = trace["network"], trace["record"]
    return (f"<h2>Trazabilidad</h2><p>Intentos de conexión externa bloqueados: {network['blocked_attempts']}. "
            f"Llamadas dentro de este equipo: {network['loopback_calls']}.</p>"
            f"<p>Registro n.º {record['seq']}: <code>{_text(record['sha256'])}</code></p>")


def render(trace: dict) -> str:
    """The whole page; it reloads itself only while the run is in progress."""
    refresh = f'<meta http-equiv="refresh" content="{REFRESH_SECONDS}">' if trace["status"] == "running" else ""
    policy = trace["policy"]
    capacity = policy["review_capacity"] or "sin definir"
    return (f'<!doctype html><html lang="es"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="{_CSP}">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">{refresh}<title>Decisiones del agente local</title>'
            f"<style>{_STYLE}</style></head><body><main><h1>Decisiones del agente local</h1>"
            f'<p class="soft">Corrida {_text(trace["run_id"])}, {_text(trace["attempt"])}. Política {_text(policy["policy_version"])} '
            f'({_text(policy["status"])}/{_text(policy["mode"])}). Capacidad: {_text(capacity)}.</p>'
            f"{_notice(trace)}{_stages(trace)}{_table(trace)}{_seal(trace)}</main><script>{_SCRIPT}</script></body></html>")
