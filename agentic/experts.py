"""Experts that read the owner's variables. They know nothing about the business: the list says what matters.

Inputs: the cases of top5_investigation.json (contract v3) and one list of agentic/config/prioridades.yaml.
Created: 2026-12-22

For each listed variable every case gets how rare its recent level is among the months of the whole queue
(``nivel``) and how far it moved from the person's own past (``cambio``), both from 0 to 1.
``None`` means there is no data: it is never read as zero.
"""
from __future__ import annotations

import bisect
import math
import statistics

RECENT = 3        # months that describe the present
LONG = 12         # months used for the usual denominator and for "siempre_arriba_desde"
STRONG = 0.5       # reading from which a variable counts as clearly out of the ordinary


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


def number(value):
    """Numbers, yes/no flags and digits stored as text; anything else is missing."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _months(case: dict) -> list[tuple[int, dict]]:
    return [(i, row) for i, row in enumerate(case["history"]) if row["period"] <= case["representative_period"]]


def series(case: dict, variable: dict) -> list[tuple[int, str, float]]:
    """``(history index, month, value)``. A denominator is its yearly median, so one mis-loaded month does not distort it."""
    rows = _months(case)
    found = [(i, row["period"], number(row.get(variable["columna"]))) for i, row in rows]
    found = [(i, month, value) for i, month, value in found if value is not None]
    if not variable.get("entre"):
        return found
    below = [v for v in (number(row.get(variable["entre"])) for _, row in rows[-LONG:]) if v is not None]
    usual = statistics.median(below) if below else 0.0
    return [(i, month, value / usual) for i, month, value in found] if usual > 0 else []


def _present(values: list, seasonal: set) -> list:
    """Latest months without a legal bonus; when there are fewer than two, the latest months as they are."""
    last = values[-2 * RECENT:]
    plain = [v for v in last if int(v[1][4:]) not in seasonal][-RECENT:]
    return plain if len(plain) >= 2 else values[-RECENT:]


def _rarity(value: float, pool: list) -> float:
    """0 when one month in ten or more reaches the value, 1 when fewer than one in three hundred does."""
    share = (len(pool) - bisect.bisect_left(pool, value) + 1) / (len(pool) + 1)
    return _clip((-math.log10(share) - 1) / 1.5)


def _shift(now: float, past: list) -> float | None:
    """Robust deviations from the own past: 2 gives 0, 10 gives 1."""
    if len(past) < 4:
        return None
    middle = statistics.median(past)
    spread = max(1.4826 * statistics.median(abs(v - middle) for v in past), 0.2 * abs(middle), 1e-9)
    return _clip(((now - middle) / spread - 2) / 8)


def _pinned_months(case: dict, variable: dict) -> list[str]:
    """Months of the last year of history that reach the floor, also after the month the model flagged."""
    floor = variable.get("siempre_arriba_desde")
    if floor is None:
        return []
    last = {**case, "representative_period": case["history"][-1]["period"]}
    return [month for _, month, value in series(last, variable)[-LONG:] if value >= floor]


def _read(case: dict, variable: dict, pool: list, seasonal: set) -> dict:
    values, sign = series(case, variable), -1 if variable.get("sentido") == "baja" else 1
    pinned = _pinned_months(case, variable)
    if not values:
        return {"nivel": None, "cambio": None, "ahora": None, "antes": None, "siempre_arriba": bool(pinned), "meses_arriba": pinned, "evidence": []}
    present = _present(values, seasonal)
    past = [v for i, _, v in values if i < present[0][0]]
    now = statistics.median(v for _, _, v in present)
    return {"nivel": round(_rarity(sign * now, pool), 4), "cambio": _shift(sign * now, [sign * v for v in past]), "ahora": now,
            "antes": statistics.median(past) if past else None, "siempre_arriba": bool(pinned), "meses_arriba": pinned,
            "evidence": [f"/history/{i}/{variable['columna']}" for i, _, _ in present]}


def measure(cases: list[dict], variables: list[dict], seasonal: set) -> dict[str, list[dict]]:
    """Per case, one reading for each listed variable, in the order of the list."""
    pools = []
    for variable in variables:
        sign = -1 if variable.get("sentido") == "baja" else 1
        pools.append(sorted(sign * v for case in cases for _, _, v in series(case, variable)))
    return {case["case_id"]: [_read(case, v, pool, seasonal) for v, pool in zip(variables, pools)] for case in cases}


def strength(reading: dict) -> float:
    return max(reading["nivel"] or 0.0, reading["cambio"] or 0.0)


def is_priority(readings: list[dict], variables: list[dict]) -> bool:
    """The case has an important variable clearly out of the ordinary, or a "siempre arriba" one."""
    return any(r["siempre_arriba"] or (v["importancia"] != "baja" and strength(r) >= STRONG) for v, r in zip(variables, readings))


def opinion(readings: list[dict], variables: list[dict], weights: dict, expert: str) -> float | None:
    """Weighted sum of one expert's readings, from 0 to 1. Two important variables together count more than one."""
    known = [(weights[v["importancia"]], r[expert]) for v, r in zip(variables, readings) if r[expert] is not None]
    return min(1.0, sum(w * value for w, value in known) / max(weights.values())) if known else None
