"""Report chapter on the local agent: how each expert and model behaved on this run's top 5%.

Inputs: ``context["agent_indicators"]`` (indicadores.json written by agentic/run.py) and the synthetic
benchmark agentic/evaluacion/resultados.json. Created: 2026-12-22

The chapter computes nothing. Both formats render the same blocks, so they cannot drift apart.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from agentic.indicators import LABELS

__all__ = ["agent_html", "agent_markdown"]

BENCHMARK = Path(__file__).resolve().parents[2] / "agentic" / "evaluacion" / "resultados.json"
TITLE = "Priorización: cómo se comportó cada modelo"
HEADERS = ("Modelo", "Vota", "Con tus variables prioritarias", "Solo variables de baja importancia", "Casos que solo él sube",
           "Casos que cambia en la cola", "Acierto con tus revisiones", "Segundos por caso")
READING = ("Con tus variables prioritarias: casos de sus primeros puestos con una variable de importancia alta o media claramente "
           "fuera de lo normal. Casos que solo él sube: están en sus primeros puestos y en los de ningún otro modelo que "
           "prioriza. Acierto con tus revisiones: probabilidad de poner un confirmado por encima de un descartado; 0.5 equivale "
           "al azar.")


def _number(value, digits: int = 2) -> str:
    return "n/d" if value is None else f"{value:.{digits}f}"


def _row(row: dict, size: int) -> tuple:
    changes = "n/d" if row["changes_the_queue"] is None else str(row["changes_the_queue"])
    return (row["label"], "Sí" if row["votes"] else "No", f"{row['priority_in_top']} de {size}", f"{row['only_low_in_top']} de {size}",
            str(row["only_this_expert"]), changes, _number(row["auc_reviewed"]), _number(row["seconds_per_case"]))


def _overlap_table(data: dict) -> tuple:
    names = {row["expert"]: row["label"] for row in data["experts"]}
    rows = [(label, *(f"{data['overlap'][name][other]:.0%}" for other in names)) for name, label in names.items()]
    return ("table", ("Modelo", *names.values()), rows)


def _repeated(data: dict) -> str:
    names = {row["expert"]: row["label"] for row in data["experts"]}
    pairs = [f"{names[a]} y {names[b]}" for a, b in data["repeated_pairs"]]
    if not pairs:
        return "Ningún par de modelos comparte 80% o más de sus primeros puestos."
    return "Alertan casi lo mismo (80% o más en común): " + "; ".join(pairs) + "."


def _reviews(data: dict) -> str:
    if data["confirmed"] and data["discarded"]:
        return f"El acierto usa {data['confirmed']} casos confirmados y {data['discarded']} descartados que volvieron a salir."
    return "Todavía no hay casos confirmados y descartados en esta cola, así que el acierto con tus revisiones sale n/d."


def _benchmark(path: Path) -> list[tuple]:
    if not path.exists():
        return []
    result = json.loads(path.read_text(encoding="utf-8"))
    names = result["distribuciones"]
    rows = [(LABELS.get(m["nombre"], m["nombre"]), *(f"{m['por_distribucion'][d]:.2f}" for d in names), f"{m['promedio']:.2f}", m["decision"]) for m in result["modelos"]]
    return [("heading", "Referencia con datos sintéticos"),
            ("text", f"{result['metrica']} Son casos inventados con la importancia conocida; no miden tu base."),
            ("table", ("Modelo", *(d.replace("_", " ").replace("senales", "señales").capitalize() for d in names), "Promedio", "Decisión"), rows)]


def _filter(data: dict) -> list[tuple]:
    """What the filter took out and what each expert would have taken out on its own."""
    gone = data.get("depuracion")
    if not gone:
        return []
    kept = ", ".join(f"{count} {why}" for why, count in gone["protected"].items()) or "ninguno"
    rows = [(LABELS.get(r["expert"], r["expert"]), "Sí" if r["votes"] else "No", str(r["would_filter"]), str(r["priority_would_filter"]),
             str(r["confirmed_would_filter"])) for r in gone["experts"]]
    return [("heading", "Depuración con tu criterio"),
            ("text", f"Salieron {gone['filtered'] - gone['controls']} de {gone['cases']} casos con voto ponderado desde "
                     f"{gone['umbral']:.0%} ({gone['criterio']}); {gone['controls']} depurados volvieron como control. "
                     f"Protegidos, que nunca salen: {kept}."),
            ("table", ("Modelo", "Vota", "Casos que sacaría", "Con tus variables prioritarias", "Confirmados"), rows)]


def _blocks(data: dict, benchmark: Path) -> list[tuple]:
    if data["status"] != "executed":
        return [("text", "El agente no terminó en esta corrida. La cola salió con el orden estadístico; el motivo está en execution.log.")]
    if not data["cases"]:
        return [("text", "No hubo casos nuevos que priorizar en esta corrida."), *_benchmark(benchmark)]
    absent = [("text", "No se pudieron cargar: " + "; ".join(data["missing_models"]) + ".")] if data["missing_models"] else []
    rows = [_row(row, data["top_size"]) for row in data["experts"]]
    return [("text", f"Se comparan los primeros {data['top_size']} casos de cada modelo sobre una cola de {data['cases']}. "
                     f"{data['priority_cases']} casos de la cola tienen alguna de tus variables prioritarias fuera de lo normal."),
            ("table", HEADERS, rows), ("text", READING), ("text", _reviews(data)), *absent, *_filter(data),
            ("heading", "Cuánto se repiten entre ellos"), ("text", _repeated(data)), _overlap_table(data), *_benchmark(benchmark)]


def _md(block: tuple) -> str:
    kind, *content = block
    if kind == "heading":
        return f"### {content[0]}\n"
    if kind == "text":
        return f"{content[0]}\n"
    lines = [content[0], ["---"] * len(content[0]), *content[1]]
    return "\n".join("| " + " | ".join(str(c).replace("|", "/") for c in line) + " |" for line in lines) + "\n"


def _html(block: tuple) -> str:
    kind, *content = block
    if kind != "table":
        tag = "h3" if kind == "heading" else "p"
        return f"<{tag}>{html.escape(content[0])}</{tag}>"
    cells = lambda tag, line: "<tr>" + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in line) + "</tr>"  # noqa: E731
    body = "".join(cells("td", line) for line in content[1])
    return f"<div class='table-wrap'><table><thead>{cells('th', content[0])}</thead><tbody>{body}</tbody></table></div>"


def agent_markdown(context: dict, benchmark: Path = BENCHMARK) -> str:
    data = context.get("agent_indicators")
    return "\n".join([f"## {TITLE}\n", *map(_md, _blocks(data, benchmark))]) if data else ""


def agent_html(context: dict, benchmark: Path = BENCHMARK) -> str:
    data = context.get("agent_indicators")
    return f"<h2 id='agent-models'>{TITLE}</h2><div class='card'>{''.join(map(_html, _blocks(data, benchmark)))}</div>" if data else ""
