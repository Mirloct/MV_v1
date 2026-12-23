"""The owner's priorities file: reads it, checks it and picks the list that matches the run.

Inputs: agentic/config/prioridades.yaml. Created: 2026-12-22

A mistake stops the agent with its reason; the order never changes silently.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from agentic.depuracion import load_criterion
from agentic.experts import number

ROOT = Path(__file__).resolve().parents[1]
PRIORITIES = ROOT / "agentic" / "config" / "prioridades.yaml"
LISTS = {"synthetic": "sintetica", "real": "real"}
_FIELDS = {"nombre", "columna", "importancia", "entre", "sentido", "siempre_arriba_desde", "nota"}


def _check_variable(variable: dict, levels: dict) -> None:
    name = variable.get("nombre")
    if not name or not variable.get("columna"):
        raise ValueError(f"every variable needs nombre and columna; found {variable}")
    if set(variable) - _FIELDS:
        raise ValueError(f"{name}: unknown fields {sorted(set(variable) - _FIELDS)}; available: {sorted(_FIELDS)}")
    if variable.get("importancia") not in levels:
        raise ValueError(f"{name}: importancia must be one of {sorted(levels)}")
    if variable.get("sentido", "sube") not in ("sube", "baja"):
        raise ValueError(f"{name}: sentido must be sube or baja")


def _check_numbers(config: dict) -> None:
    models = [m["peso"] for m in config["modelos_lenguaje"]]
    weights = [*config["importancia"].values(), *config["expertos"].values(), *models]
    if min(weights) < 0 or max(config["importancia"].values()) <= 0 or sum(config["expertos"].values()) <= 0:
        raise ValueError("no weight may be negative, and importancia and expertos need at least one above zero")
    for name in ("tamano_cola", "casos_por_modelo"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a whole number from 1")
    if not 0 <= config["criticidad"]["alta"] <= 10:
        raise ValueError("criticidad: alta goes from 0 to 10")
    _check_filter(config["depuracion"])


def _check_filter(setting: dict) -> None:
    if type(setting["activa"]) is not bool or type(setting["requiere_modelo"]) is not bool:
        raise ValueError("depuracion: activa and requiere_modelo are true or false")
    if not 0 < setting["umbral"] <= 1:
        raise ValueError("depuracion: umbral goes above 0 and up to 1")
    if type(setting["muestra_control"]) is not int or setting["muestra_control"] < 0:
        raise ValueError("depuracion: muestra_control must be a whole number from 0")
    if setting["activa"]:
        load_criterion(setting["criterio"])


def load_priorities(path: str | Path = PRIORITIES) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        for name in LISTS.values():
            for variable in config["variables"][name] or []:
                _check_variable(variable, config["importancia"])
        _check_numbers(config)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{Path(path).name}: missing or malformed setting ({error})") from error
    return config


def variables_for(config: dict, origin: str) -> list[dict]:
    """The list of this kind of run. Synthetic names never rank real people."""
    chosen = config["variables"][LISTS[origin]] or []
    if not chosen:
        raise ValueError(f"variables.{LISTS[origin]} is empty: fill it in agentic/config/prioridades.yaml")
    return chosen


def columns_for(path: str | Path, origin: str) -> set[str]:
    """Panel columns the agent needs in the top 5% file."""
    listed = load_priorities(path)["variables"][LISTS[origin]] or []
    return {v[key] for v in listed for key in ("columna", "entre") if v.get(key)}


def missing_columns(cases: list[dict], variables: list[dict]) -> list[str]:
    """Listed columns that no case carries; a run where no important variable exists is stopped."""
    present = {key for case in cases for row in case["history"] for key in row}
    absent = [v[k] for v in variables for k in ("columna", "entre") if v.get(k) and v[k] not in present]
    alive = [v for v in variables if v["importancia"] == "alta" and v["columna"] not in absent and v.get("entre") not in absent]
    if cases and not alive:
        raise ValueError(f"no variable of high importance is in the data; missing columns: {sorted(set(absent))}")
    _check_readable(cases, variables)
    return sorted(set(absent))


def _check_readable(cases: list[dict], variables: list[dict]) -> None:
    """A column that has values but no number would look like missing data, and "siempre arriba" would never act."""
    for column in {v[k] for v in variables for k in ("columna", "entre") if v.get(k)}:
        values = [row[column] for case in cases for row in case["history"] if row.get(column) not in (None, "")]
        if values and all(number(value) is None for value in values):
            raise ValueError(f"{column}: its values are not numbers (for example {values[0]!r}); use a numeric column or a 0/1 one")
