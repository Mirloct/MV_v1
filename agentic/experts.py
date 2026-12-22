"""Experts of the mixture: each reads one case and returns an intensity from 0 to 1 with its evidence.

Inputs: a case of top5_investigation.json (contract v3) and the concept-to-column map of
configs/investigation_criteria.yaml.
Created: 2026-12-22

``None`` means the expert has no data: it is left out of the mixture, never read as zero.
"""
from __future__ import annotations

import math
import statistics

LABELS = {"patrimonial": "Desbalance patrimonial", "acumulacion": "Acumulación de saldo",
          "listas": "Listas negativas", "paso": "Cuenta de paso", "cambio": "Cambio frente a su historia",
          "atipicidad": "Atipicidad IF + VAE", "modelo_lenguaje": "Modelo de lenguaje"}
RECENT = 3        # months that describe the present
LONG = 12         # months over which a balance is compared with the salary received


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


class CaseView:
    """Months of one case up to its representative month, addressed by business concept."""

    def __init__(self, case: dict, columns: dict, seasonal: set):
        self.case, self.columns, self.seasonal = case, columns, seasonal
        self.rows = [(i, row) for i, row in enumerate(case["history"]) if row["period"] <= case["representative_period"]]

    def series(self, concept: str, rows=None) -> list[tuple[int, float]]:
        """``(history index, value)`` of the months that have the value."""
        column = self.columns.get(concept)
        found = [(i, _number(row.get(column))) for i, row in (self.rows if rows is None else rows)]
        return [(i, value) for i, value in found if value is not None]

    def regular_months(self) -> list:
        """Latest months without a legal bonus; when all are seasonal, the latest months as they are."""
        plain = [(i, row) for i, row in self.rows if int(row["period"][4:]) not in self.seasonal]
        return (plain or self.rows)[-RECENT:]

    def pointer(self, index: int, concept: str) -> str:
        return f"/history/{index}/{self.columns[concept]}"


def _signal(intensity, detail: str, evidence: list) -> dict:
    return {"intensity": None if intensity is None else round(_clip(intensity), 4), "detail": detail, "evidence": evidence}


_UNKNOWN = _signal(None, "sin dato en la ventana", [])


def _salary(view: CaseView) -> float | None:
    """Median salary of the last year: one mis-loaded month does not create an imbalance."""
    values = [v for _, v in view.series("haber_mensual", view.rows[-LONG:])]
    median = statistics.median(values) if values else 0.0
    return median if median > 0 else None


def patrimonial(view: CaseView) -> dict:
    """Typical recent inflow against the salary: 1x gives 0, about 3x gives 0.5, 10x gives 1."""
    inflow, salary = view.series("abonos_mes", view.regular_months()), _salary(view)
    if len(inflow) < 2 or salary is None:
        return _UNKNOWN
    ratio = statistics.median(v for _, v in inflow) / salary
    return _signal(math.log10(max(ratio, 1.0)), f"abonos {ratio:.1f} veces el haber",
                   [view.pointer(i, "abonos_mes") for i, _ in inflow]
                   + [view.pointer(view.series("haber_mensual")[-1][0], "haber_mensual")])


def acumulacion(view: CaseView) -> dict:
    """Balance gained in the year as a share of all salary received in it."""
    balance, salary = view.series("saldo_medio", view.rows[-LONG:]), _salary(view)
    if len(balance) < 6 or salary is None:
        return _UNKNOWN
    start, end = (statistics.median(v for _, v in part) for part in (balance[:3], balance[-3:]))
    share = (end - start) / (salary * len(balance))
    return _signal(share, f"el saldo creció {max(share, 0):.0%} de los haberes del periodo",
                   [view.pointer(balance[0][0], "saldo_medio"), view.pointer(balance[-1][0], "saldo_medio")])


def listas(view: CaseView) -> dict:
    """Listed depositors: one month with one person gives 0.4; more months and more people raise it."""
    seen = view.series("n_depositantes_lista_negativa", view.rows[-LONG:])
    if not seen:
        return _UNKNOWN
    hits = [(i, v) for i, v in seen if v >= 1]
    if not hits:
        return _signal(0.0, "sin depositantes en listas", [])
    peak = max(v for _, v in hits)
    return _signal(0.4 + 0.15 * (len(hits) - 1) + 0.1 * (peak - 1), f"{peak:.0f} depositantes en listas, {len(hits)} meses",
                   [view.pointer(i, "n_depositantes_lista_negativa") for i, _ in hits[-RECENT:]])


def _pass_through(inflow: float, outflow: float, balance: float, salary: float) -> float:
    leaves = _clip((outflow / inflow - 0.8) / 0.15) * _clip(1.5 - balance / inflow)
    return leaves * _clip(math.log10(max(inflow / salary, 1.0)) / 0.6)


def paso(view: CaseView) -> dict:
    """Money that leaves almost whole in the same month, scaled by how far it exceeds the salary."""
    rows, salary = view.regular_months(), _salary(view)
    parts = [dict(view.series(c, rows)) for c in ("abonos_mes", "cargos_mes", "saldo_medio")]
    months = [i for i, _ in rows if all(i in p for p in parts) and parts[0][i] > 0]
    if len(months) < 2 or salary is None:
        return _UNKNOWN
    value = statistics.median(_pass_through(*(p[i] for p in parts), salary) for i in months)
    out = statistics.median(parts[1][i] / parts[0][i] for i in months)
    return _signal(value, f"sale el {out:.0%} de lo que entra",
                   [view.pointer(i, c) for i in months for c in ("abonos_mes", "cargos_mes")])


def cambio(view: CaseView) -> dict:
    """Recent inflow per unit of salary against earlier months, in robust deviations: 2 gives 0, 10 gives 1.

    Dividing by the salary keeps a promotion from looking like a change.
    """
    salary = dict(view.series("haber_mensual"))
    series = [(i, v / salary[i]) for i, v in view.series("abonos_mes") if salary.get(i)]
    recent, past = series[-RECENT:], [v for _, v in series[:-RECENT]]
    if len(past) < 4:
        return _UNKNOWN
    median = statistics.median(past)
    spread = max(1.4826 * statistics.median(abs(v - median) for v in past), 0.05 * abs(median), 1e-9)
    z = (statistics.median(v for _, v in recent) - median) / spread
    return _signal((z - 2) / 8, f"abonos sobre haber a {z:.1f} desviaciones de su historia",
                   [view.pointer(i, c) for i, _ in recent for c in ("abonos_mes", "haber_mensual")])


def atipicidad(view: CaseView) -> dict:
    percentile = view.case["scores"]["combined"]["percentile"]
    return _signal((percentile - 95) / 5, f"percentil {percentile:.1f}", ["/scores/combined/percentile"])


EXPERTS = {f.__name__: f for f in (patrimonial, acumulacion, listas, paso, cambio, atipicidad)}


def consult(case: dict, columns: dict, seasonal: set, names) -> dict:
    """Every named expert's opinion on the case."""
    view = CaseView(case, columns, seasonal)
    return {name: EXPERTS[name](view) for name in names}
