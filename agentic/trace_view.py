"""Self-contained page with the run's progress and why each case landed where it did.

Inputs: the trace assembled by ``agentic.run``.
Created: 2026-12-22

Its Content-Security-Policy forbids any external request; every package value is escaped.
"""
from __future__ import annotations

import html

from agentic.experts import LABELS as EXPERT_LABELS

REFRESH_SECONDS = 3
LABELS = {**EXPERT_LABELS, "critica": "Crítica", "alta": "Alta", "media": "Media", "baja": "Baja", "abstencion": "Sin datos suficientes"}
ACTION_LABELS = {"investigar_prioritario": "Investigar primero", "investigar": "Investigar", "monitorear": "Monitorear",
                 "descarte_sugerido": "Descarte sugerido", "solicitar_informacion": "Pedir información"}
RULES = {"AG-01": "confirmado antes", "AG-02": "varios meses marcados", "AG-03": "IF y VAE coinciden", "AG-04": "varias tipologías",
         "AG-05": "criterio de listas cumplido", "AG-07": "cambio material", "AT-01": "descartado antes", "AT-02": "mes estacional",
         "AT-03": "dato faltante en el mes", "AT-04": "un solo detector y un solo mes"}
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
.cut td{color:var(--soft);font-size:13px}tbody tr:first-child td{border-bottom:0;padding-bottom:2px}.why td{padding-top:0;color:var(--soft)}details{max-width:90ch}summary{cursor:pointer}code{font-size:12px;overflow-wrap:anywhere}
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


def _share_cell(value) -> str:
    if value is None:
        return "sin dato"
    return (f'<div class="cell"><span>{value:.0%}</span><div class="bar"><i style="left:0;width:{100 * value:.1f}%"></i></div></div>')


def _opinion_line(name: str, opinion: dict) -> str:
    paths = "".join(f" <code>{_text(p)}</code>" for p in opinion["evidence"][:6])
    return f"<li>{_text(LABELS[name])}: {_text(opinion['detail'])}.{paths}</li>"


def _sums(item: dict) -> str:
    """The points, term by term, so the position can be checked by hand."""
    config = item["config"]
    parts = [f"{t['points']:g} por {t['code']} con ajuste {t['fit']}" for t in item["typologies"][:1]]
    parts += [f"{value:g} por {LABELS[name].lower()}" for name, value in item["extra"].items() if value]
    for sign, codes, table in (("+", item["aggravating"], "agravantes"), ("−", item["mitigating"], "atenuantes")):
        parts += [f"{sign}{config[table][c]:g} por {RULES[c]}" for c in codes if config[table].get(c)]
    return "; ".join(parts) or "ningún punto"


def _why(item: dict, axes: list) -> str:
    opinions = "".join(_opinion_line(name, item["opinions"][name]) for name in axes + ["modelo_lenguaje"] * ("modelo_lenguaje" in item["opinions"]))
    return (f"<details><summary>{_text(item['decision']['narrative'])}</summary><p>Puntos: {_text(_sums(item))}.</p><ul>{opinions}</ul>"
            f"<p>{_text(item['review'])}. Acción propuesta: {ACTION_LABELS[item['recommended_action']]}.</p></details>")


def _row(item: dict, axes: list) -> str:
    experts = "".join(f'<td class="n">{_share_cell(item["opinions"][name]["intensity"])}</td>' for name in axes)
    return (f'<tbody><tr><td class="n">{item["position"]}</td><td>{_text(item["entity_ref"])}</td><td>{LABELS[item["criticality"]]}</td>'
            f'<td class="n">{item["points"]:.1f}</td>{experts}</tr><tr class="why"><td></td>'
            f'<td colspan="{3 + len(axes)}">{_why(item, axes)}</td></tr></tbody>')


def _table(trace: dict) -> str:
    if not trace["queue"]:
        return ""
    config = trace["config"]
    axes = [name for name, setting in config["expertos"].items() if setting["activo"]]
    heads = "".join(f"<th>{_text(LABELS[name])}</th>" for name in axes)
    rows, size = [_row({**item, "config": config}, axes) for item in trace["queue"]], config["tamano_cola"]
    if len(rows) > size:
        rows.insert(size, f'<tbody class="cut"><tr><td colspan="{4 + len(axes)}">En reserva: fuera de los {size} casos del mes</td></tr></tbody>')
    return ('<h2>Cola priorizada</h2><p class="soft">Cada experto opina de 0% a 100%. El orden es criticidad, puntos, confirmados '
            'antes y percentil del modelo. Abre un motivo para ver la suma y los datos.</p>'
            '<p><label for="find">Buscar</label><br><input id="find" type="search"></p><div class="wide"><table><thead><tr>'
            f"<th>Puesto</th><th>Persona</th><th>Criticidad</th><th>Puntos</th>{heads}</tr></thead>{''.join(rows)}</table></div>")


def _stages(trace: dict) -> str:
    items = "".join(f"<li><span aria-hidden=\"true\">{STATES[s['state']][0]}</span><span>{_text(s['name'])}</span>"
                    f"<span class=\"soft\">{STATES[s['state']][1]}</span><span>{_text(s['detail'])}</span></li>"
                    for s in trace["stages"])
    return f'<h2>Avance</h2><ul class="stages">{items}</ul>'


def _notice(trace: dict) -> str:
    lines = ["El orden es una propuesta para el equipo. No es un veredicto."]
    if trace.get("origin") == "synthetic":
        lines.append("Datos sintéticos: ninguna persona de esta página es real.")
    if trace.get("already_alerted"):
        lines.append(f"{trace['already_alerted']} personas del top 5% no aparecen porque ya se alertaron en corridas anteriores.")
    return '<div class="notice">' + "".join(f"<p>{line}</p>" for line in lines) + "</div>"


def _seal(trace: dict) -> str:
    if "record" not in trace:
        return ""
    return (f"<h2>Trazabilidad</h2><p>Intentos de conexión externa bloqueados: {trace['network']['blocked_attempts']}.</p>"
            f"<p>Registro n.º {trace['record']['seq']}: <code>{_text(trace['record']['sha256'])}</code></p>")


def render(trace: dict) -> str:
    """The whole page; it reloads itself only while the run is in progress."""
    refresh = f'<meta http-equiv="refresh" content="{REFRESH_SECONDS}">' if trace["status"] == "running" else ""
    return (f'<!doctype html><html lang="es"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="{_CSP}">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">{refresh}<title>Casos priorizados</title>'
            f"<style>{_STYLE}</style></head><body><main><h1>Casos priorizados</h1>"
            f'<p class="soft">Corrida {_text(trace["run_id"])}, {_text(trace["attempt"])}.</p>'
            f"{_notice(trace)}{_stages(trace)}{_table(trace)}{_seal(trace)}</main><script>{_SCRIPT}</script></body></html>")
