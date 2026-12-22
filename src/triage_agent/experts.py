"""Read each expert's evidence from a P95 case: one raw value per expert, with JSON Pointers to its source.

Inputs: verified package cases, manifest, frozen policy and field dictionary.
Created: 2026-12-22

Business experts come only from ``policy.concept_mappings`` whose column has a complete dictionary entry; a
meaning is never guessed from a column name. Context experts (atypicality, persistence, agreement) come from
the detectors. A null is reported and skipped, never read as zero.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, datetime

import numpy as np

ENTRY_KEYS = ("column", "definition", "dtype", "unit", "window", "available_at", "source", "null_meaning",
              "zero_meaning", "derivation", "priority_axis", "limitations")
DIRECTIONS = {"higher": 1.0, "lower": -1.0}
STATISTICS = ("max", "last")
CONTEXT_EXPERTS = {"atypicality": "Atipicidad", "persistence": "Persistencia", "agreement": "Acuerdo entre detectores"}
CONCEPT_LABELS = {"patrimonial_imbalance": "Desbalance patrimonial",
                  "negative_list_interactions": "Interacciones con listas negativas"}


def _dictionary_entry(mapping: dict, entries: dict) -> dict:
    column = mapping["column"]
    entry = entries.get(column)
    if entry is None:
        raise ValueError(f"mapped column {column!r} has no dictionary entry; define it before ranking with it")
    blank = [key for key in ENTRY_KEYS if not str(entry.get(key) or "").strip()]
    if blank:
        raise ValueError(f"dictionary entry {column!r} is incomplete: {blank}")
    if entry["priority_axis"] != mapping["concept"]:
        raise ValueError(f"column {column!r} is mapped to {mapping['concept']!r} but its dictionary axis is "
                         f"{entry['priority_axis']!r}")
    return entry


def business_mappings(policy: dict, dictionary: dict, source_columns: list) -> list[dict]:
    """Validated ``concept_mappings``; an empty list means the investigator has not mapped any column yet."""
    entries = {entry.get("column"): entry for entry in dictionary.get("fields") or []}
    mappings = []
    for raw in policy.get("concept_mappings") or []:
        mapping = {"month_statistic": "max", **raw}
        if mapping.get("concept") not in policy["business_priorities"]:
            raise ValueError(f"concept {mapping.get('concept')!r} is not one of the policy's business_priorities")
        if mapping.get("direction") not in DIRECTIONS or mapping["month_statistic"] not in STATISTICS:
            raise ValueError(f"mapping {mapping.get('column')!r} needs direction in {sorted(DIRECTIONS)} and "
                             f"month_statistic in {STATISTICS}")
        if mapping.get("column") not in source_columns:
            raise ValueError(f"mapped column {mapping.get('column')!r} is not in the package's source_columns")
        mappings.append({**mapping, "unit": _dictionary_entry(mapping, entries)["unit"]})
    return mappings


def month_key(period) -> str:
    """``YYYY-MM`` for ISO dates, ``yyyyMM`` and ``YYYY-MM`` periods."""
    match = re.match(r"^(\d{4})-?(\d{2})(?!\d{3})", str(period))
    if not match or not 1 <= int(match[2]) <= 12:
        raise ValueError(f"period {period!r} is not a month; repair the package's time column")
    return f"{match[1]}-{match[2]}"


def _closed_by(month: str, cutoff: str | None) -> bool:
    """A month counts only if it had ended by the decision cutoff."""
    if not cutoff:
        return True
    year, number = map(int, month.split("-"))
    last_day = date(year, number, calendar.monthrange(year, number)[1])
    return last_day <= datetime.fromisoformat(cutoff).date()


def usable_months(case: dict, cutoff: str | None) -> set[str]:
    return {m for m in map(month_key, case["oot_periods"]) if _closed_by(m, cutoff)}


def pointer(*parts) -> str:
    return "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in parts)


def _numeric(value, column: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"mapped column {column!r} holds {value!r}, which is not a number; fix the mapping")
    return float(value)


def _observations(case: dict, column: str, time_col: str, months: set) -> tuple[list, list]:
    """``([(month, value, history index)], [months with a null])`` inside the decision window."""
    seen, nulls = [], []
    for index, row in enumerate(case["history"]):
        month = month_key(row[time_col])
        if month not in months:
            continue
        if row.get(column) is None:
            nulls.append(month)
        else:
            seen.append((month, _numeric(row[column], column), index))
    return sorted(seen), sorted(nulls)


def column_signal(case: dict, mapping: dict, time_col: str, months: set) -> dict:
    """The month that represents this column for this person, where it is, and which months were null."""
    column, sign = mapping["column"], DIRECTIONS[mapping["direction"]]
    seen, nulls = _observations(case, column, time_col, months)
    base = {"expert": mapping["concept"], "column": column, "unit": mapping["unit"], "null_months": nulls}
    if not seen:
        return {**base, "value": None, "oriented": None, "month": None, "paths": []}
    month, value, index = seen[-1] if mapping["month_statistic"] == "last" else max(seen, key=lambda o: sign * o[1])
    return {**base, "value": value, "oriented": sign * value, "month": month, "paths": [pointer("history", index, column)]}


def _atypicality(detectors: dict) -> tuple:
    names = ["fusion"] if (detectors.get("fusion") or {}).get("percentile") is not None else ["iforest", "vae"]
    found = [(detectors[n]["percentile"], n) for n in names if detectors[n]["percentile"] is not None]
    if not found:
        return None, []
    value, name = max(found)
    return value, [pointer("detectors", name, "percentile")]


def _months_over(detector: dict, months: set) -> list[int]:
    cutoff = detector["cutoff"]
    return [i for i, row in enumerate(detector["score_history"])
            if cutoff is not None and row["score"] is not None and row["score"] >= cutoff
            and month_key(row["period"]) in months]


def _persistence(detectors: dict, months: set) -> tuple:
    """Share of the window's months over the detector's own cut, for the detector where it is highest."""
    counted = [(len(over), name, over) for name, d in detectors.items() if d["score_history"]
               for over in [_months_over(d, months)]]
    if not counted or not months:
        return None, []
    count, name, over = max(counted)
    return count / len(months), [pointer("detectors", name, "score_history", i, "score") for i in over]


def context_signals(case: dict, months: set) -> list[dict]:
    detectors = case["detectors"]
    single = [n for n in ("iforest", "vae") if n in detectors]
    agreement = sum(detectors[n]["selected"] for n in single) / len(single)
    values = {"atypicality": _atypicality(detectors), "persistence": _persistence(detectors, months),
              "agreement": (agreement, [pointer("detectors", n, "selected") for n in single])}
    return [{"expert": name, "column": None, "unit": None, "null_months": [], "value": value, "oriented": value,
             "month": None, "paths": paths} for name, (value, paths) in values.items()]


def read_case(case: dict, mappings: list, time_col: str, cutoff: str | None) -> dict:
    months = usable_months(case, cutoff)
    return {"case_id": case["case_id"], "months": sorted(months),
            "business": [column_signal(case, m, time_col, months) for m in mappings],
            "context": context_signals(case, months)}


def relative_position(values: list) -> np.ndarray:
    """Share of the other candidates with a strictly lower value: 0 = the lowest (all ties at the bottom stay 0)."""
    array = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    known = np.sort(array[~np.isnan(array)])
    out = np.searchsorted(known, array, side="left") / max(1, len(known) - 1)
    return np.where(np.isnan(array), np.nan, out)
