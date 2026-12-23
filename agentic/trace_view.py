"""Self-contained page with the run's progress and why each case landed where it did.

Inputs: the trace assembled by ``agentic.run``.
Created: 2026-12-22

Its Content-Security-Policy forbids any external request; every package value is escaped.
"""
from __future__ import annotations

import html

from agentic.indicators import LABELS as EXPERT_LABELS

REFRESH_SECONDS = 3
LABELS = {**EXPERT_LABELS, "critica": "Crítica", "alta": "Alta", "media": "Media", "baja": "Baja", "abstencion": "Sin datos suficientes"}
ACTION_LABELS = {"investigar_prioritario": "Investigar primero", "investigar": "Investigar", "monitorear": "Monitorear",
                 "descarte_sugerido": "Descarte sugerido", "solicitar_informacion": "Pedir información"}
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
        return "–"
    return (f'<div class="cell"><span>{value:.0%}</span><div class="bar"><i style="left:0;width:{100 * value:.1f}%"></i></div></div>')


def _amount(value) -> str:
    if value is None:
        return "sin dato"
    return f"{value:,.0f}" if abs(value) >= 100 or value == int(value) else f"{value:.1f}" if abs(value) >= 1 else f"{value:.2g}"


def _reading_line(variable: dict, reading: dict) -> str:
    name = f"{_text(variable['nombre'])}, importancia {_text(variable['importancia'])}"
    if reading["ahora"] is None and not reading["siempre_arriba"]:
        return f"<li>{name}: sin dato.</li>"
    paths = "".join(f" <code>{_text(p)}</code>" for p in reading["evidence"])
    level = "sin dato" if reading["nivel"] is None else f"{reading['nivel']:.0%}"
    change = "sin historia" if reading["cambio"] is None else f"{reading['cambio']:.0%}"
    pinned = f" Va arriba sí o sí: {', '.join(reading['meses_arriba'])}." if reading["siempre_arriba"] else ""
    return (f"<li>{name}: ahora {_amount(reading['ahora'])}, antes {_amount(reading['antes'])}. Nivel {level}, "
            f"cambio {change}.{pinned}{paths}</li>")


def _why(item: dict, variables: list) -> str:
    lines = "".join(_reading_line(v, r) for v, r in zip(variables, item["readings"]))
    action = ACTION_LABELS[item["decision"]["recommended_action"]]
    return (f"<details><summary>{_text(item['decision']['narrative'])}</summary><ul>{lines}</ul>"
            f"<p>{_text(item['review'])}. Percentil IF + VAE: {item['combined_percentile']:.1f}. Acción propuesta: {action}.</p></details>")


def _row(item: dict, experts: list, variables: list) -> str:
    cells = "".join(f'<td class="n">{_share_cell(item["opinions"][name])}</td>' for name in experts)
    control = ", control de depuración" if item.get("filter", {}).get("control") else ""
    return (f'<tbody><tr><td class="n">{item["position"]}</td><td>{_text(item["entity_ref"])}</td><td>{LABELS[item["criticality"]]}{control}</td>'
            f'<td class="n">{item["points"]:.1f}</td>{cells}</tr><tr class="why"><td></td>'
            f'<td colspan="{3 + len(experts)}">{_why(item, variables)}</td></tr></tbody>')


def _table(trace: dict) -> str:
    if not trace["queue"]:
        return ""
    experts = list(trace["weights"])
    heads = "".join(f"<th>{_text(EXPERT_LABELS.get(name, name))}</th>" for name in experts)
    rows = [_row(item, experts, trace["variables"]) for item in trace["queue"]]
    month = sum(item["mark"] == "investigar este mes" for item in trace["queue"])
    if len(rows) > month:
        rows.insert(month, f'<tbody class="cut"><tr><td colspan="{4 + len(experts)}">En reserva: fuera de los {month} casos del mes</td></tr></tbody>')
    return ('<h2>Cola priorizada</h2><p class="soft">Primero van los casos con una variable marcada como "siempre arriba". El resto sigue '
            'por criticidad, puntos, confirmados antes y percentil del modelo. Los puntos promedian lo que vota cada experto, de 0 a 10. '
            'Abre un motivo para ver tus variables una por una.</p>'
            '<p><label for="find">Buscar</label><br><input id="find" type="search"></p><div class="wide"><table><thead><tr>'
            f"<th>Puesto</th><th>Persona</th><th>Criticidad</th><th>Puntos</th>{heads}</tr></thead>{''.join(rows)}</table></div>")


def _indicators(trace: dict) -> str:
    """What each expert puts on top; the full comparison is in the run's report."""
    if not trace["queue"]:
        return ""
    data = trace["indicators"]
    rows = "".join(f"<tr><td>{_text(r['label'])}</td><td>{'Sí' if r['votes'] else 'No'}</td><td class=\"n\">{r['priority_in_top']} de {data['top_size']}</td>"
                   f"<td class=\"n\">{r['only_low_in_top']} de {data['top_size']}</td><td class=\"n\">{r['only_this_expert']}</td></tr>" for r in data["experts"])
    return ('<h2>Cómo se comportó cada modelo</h2><p class="soft">Se comparan los primeros casos de cada uno. La tabla completa, con cuánto se '
            'repiten entre ellos, está en el informe de la corrida.</p><div class="wide"><table><thead><tr><th>Modelo</th><th>Vota</th>'
            '<th>Con tus variables prioritarias</th><th>Solo variables de baja importancia</th><th>Casos que solo él sube</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div>")


def _filtered(trace: dict) -> str:
    """The cases that left the month's queue, with who voted and why."""
    if not trace.get("filtered"):
        return ""
    experts = list(trace["weights"])
    heads = "".join(f"<th>{_text(EXPERT_LABELS.get(name, name))}</th>" for name in experts)
    rows = "".join(
        f'<tbody><tr><td>{_text(item["entity_ref"])}{" (vuelve como control)" if item["filter"]["control"] else ""}</td>'
        f'<td class="n">{_share_cell(item["filter"]["share"])}</td><td class="n">{_text(item["filter"]["rule"] or "–")}</td>'
        + "".join(f'<td class="n">{_share_cell(item["filter"]["votes"].get(name))}</td>' for name in experts)
        + f'</tr><tr class="why"><td></td><td colspan="{2 + len(experts)}">{_text(item["decision"]["narrative"])}</td></tr></tbody>'
        for item in trace["filtered"])
    data = trace["indicators"]["depuracion"]
    return (f'<h2>Casos depurados</h2><p class="soft">Salieron de la cola porque el voto ponderado llegó a {data["umbral"]:.0%} '
            f'(criterio: {_text(data["criterio"])}). Cada experto vota de 0% (investigar) a 100% (sacar). Están en depurados.csv y no se guardan '
            'como alertados, así que pueden volver a salir.</p><div class="wide"><table><thead><tr><th>Persona</th><th>Voto</th>'
            f"<th>Regla</th>{heads}</tr></thead>{rows}</table></div>")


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
    if trace.get("missing_columns"):
        lines.append(f"Columnas de tu lista que no están en la base: {_text(', '.join(trace['missing_columns']))}.")
    if trace.get("missing_models"):
        lines.append(f"Modelos de lenguaje que no se pudieron cargar: {_text('; '.join(trace['missing_models']))}. La cola salió sin ellos.")
    lines.extend(_filter_notice(trace))
    return '<div class="notice">' + "".join(f"<p>{line}</p>" for line in lines) + "</div>"


def _filter_notice(trace: dict) -> list[str]:
    data = trace.get("indicators", {}).get("depuracion")
    if not data or "config" not in trace or not trace["config"]["depuracion"]["activa"]:
        return []
    if not data["filtered"]:
        if data["requiere_modelo"] and data["criterio"] == "sin modelo de lenguaje":
            return ["No se depuró ningún caso: tu criterio lo aplica un modelo de lenguaje y no hubo uno cargado."]
        return ["Ningún caso alcanzó el voto para salir de la cola."]
    return [f"{data['filtered'] - data['controls']} casos salieron de la cola por tu criterio. {data['controls']} casos depurados "
            "vuelven a la cola como control y en el dashboard se ven como cualquier otro."]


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
            f"{_notice(trace)}{_stages(trace)}{_table(trace)}{_filtered(trace)}{_indicators(trace)}{_seal(trace)}</main><script>{_SCRIPT}</script></body></html>")
