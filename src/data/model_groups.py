"""One complete modelling run per group of people, instead of one over everyone.

Data sources / inputs: the panel and the ``groups:`` block of ``configs/pipeline.yaml``.
Created: 2026-12-28
Last modified: 2026-12-28
Changelog: 2026-12-28 — first version (``main_por_grupos.py``).

A person belongs to exactly one group: the one of the last month in which the column
has a value. Assigning row by row would cut the history of whoever changes group and
could put the same person in both queues. How many people change is reported.

Whatever would produce a wrong split in silence stops before anything is trained: a
column that is not there, people without a group, a group without people, or a group
that does not reach the panel's last month (its OOT block would be another month).
"""
from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any, Optional

import numpy as np
import pandas as pd

__all__ = ["ModelGroupError", "apply_model_group_phase", "assign_groups", "check_groups", "parse_definitions", "titled"]

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")


class ModelGroupError(ValueError):
    """The group configuration does not fit the panel; nothing was trained."""


def titled(title: str, group: Optional[str]) -> str:
    return f"{title} — {group}" if group else title


def _value(raw: Any) -> str:
    """One configured value as text. YAML turns an unquoted NO into False: refuse it instead of guessing."""
    if isinstance(raw, bool):
        raise ValueError("write SI/NO/TRUE/FALSE values between quotes, for example [\"NO\"]")
    if raw is None or isinstance(raw, (dict, list, tuple)) or not str(raw).strip():
        raise ValueError("each group needs a list of non-empty values")
    return _text_values(pd.Series([raw]))[0]


def _group_values(name: str, raw: Any) -> tuple:
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    if not items:
        raise ValueError(f"group {name!r} has no values")
    return tuple(dict.fromkeys(_value(v) for v in items))


def _check_names(names: list) -> None:
    bad = [n for n in names if not _NAME.match(n)]
    # Windows and macOS folders ignore case: two such names would share one folder.
    if bad or len({n.lower() for n in names}) < len(names):
        raise ValueError(f"group names must be different folder names (letters, digits, _ or -): {bad or names}")


def _check_no_shared_value(groups: tuple) -> None:
    repeated = sorted(v for v, n in Counter(v for _, values in groups for v in values).items() if n > 1)
    if repeated:
        raise ValueError(f"values {repeated} are in more than one group")


def parse_definitions(value: Any) -> tuple:
    """``{name: [values]}`` -> ``((name, (value, ...)), ...)``: two or more groups that share no value."""
    if value is None:
        return ()
    if not isinstance(value, dict) or len(value) < 2:
        raise ValueError("expected at least two groups, for example {grupo_1: [\"1\"], grupo_2: [\"2\"]}")
    _check_names([str(n) for n in value])
    groups = tuple((str(n), _group_values(str(n), raw)) for n, raw in value.items())
    _check_no_shared_value(groups)
    return groups


def _text_values(series: pd.Series) -> np.ndarray:
    """Values as trimmed text, None when missing. 1, 1.0 and "1" are the same value: a column of
    integers with one empty cell is read as decimals."""
    text = series.astype("string").str.strip().str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
    return text.where(text.notna() & (text != ""), None).astype(object).to_numpy(dtype=object, na_value=None)


def _rehearsal_values(df: pd.DataFrame, entity: str, groups: tuple) -> pd.Series:
    """The generated panel has no such column: deal its people out between the groups, in ID order."""
    order = pd.factorize(df[entity], sort=True)[0]
    return pd.Series(np.array([values[0] for _, values in groups], dtype=object)[order % len(groups)], index=df.index)


def _missing_column(column: str, df: pd.DataFrame) -> ModelGroupError:
    import difflib

    close = difflib.get_close_matches(column.lower(), [str(c).lower() for c in df.columns], 1, 0.6)
    hint = f" ¿Quisiste decir {next(c for c in df.columns if str(c).lower() == close[0])!r}?" if close else ""
    return ModelGroupError(f"La columna de grupo {column!r} no existe en el panel.{hint} Corrígela en "
                           f"configs/pipeline.yaml (groups.column). Columnas: {', '.join(map(str, df.columns))}.")


def _group_column(config, df: pd.DataFrame, schema) -> pd.Series:
    column = config.group_column
    if not column or not config.model_groups:
        raise ModelGroupError("Faltan groups.column y groups.definitions en configs/pipeline.yaml.")
    if column in (schema.entity_col, schema.time_col):
        raise ModelGroupError(f"groups.column no puede ser una llave del panel ({column!r}).")
    if column in df.columns:
        return df[column]
    if schema.is_synthetic:
        return _rehearsal_values(df, schema.entity_col, config.model_groups)
    raise _missing_column(column, df)


def assign_groups(config, df: pd.DataFrame, schema) -> tuple[np.ndarray, dict]:
    """``(group name per row or None, counts)``. One group per person: that of its last informed month."""
    names = {v: name for name, values in config.model_groups for v in values}
    entity, time = schema.entity_col, schema.time_col
    seen = pd.DataFrame({"person": df[entity].to_numpy(), "month": df[time].to_numpy(),
                         "value": _text_values(_group_column(config, df, schema))})
    informed = seen.dropna(subset=["value"]).sort_values("month", kind="stable")
    last = informed.groupby("person")["value"].last()
    value = seen["person"].map(last)
    group = value.map(names).astype(object).to_numpy(dtype=object, na_value=None)
    known = informed.assign(group=informed["value"].map(names)).groupby("person")["group"].nunique(dropna=False)
    unassigned = pd.Series(group).isna().to_numpy()
    lost = pd.DataFrame({"person": seen["person"], "value": value.astype(object).where(value.notna(), "(vacío)")})[unassigned]
    return group, {
        "people_total": int(seen["person"].nunique()), "changed_group": int((known > 1).sum()),
        "unassigned_people": int(lost["person"].nunique()), "unassigned_rows": int(unassigned.sum()),
        "unassigned_values": {str(k): int(n) for k, n in lost.groupby("value")["person"].nunique()
                              .sort_values(ascending=False).head(10).items()}}


def _check_population(config, df, schema, group: np.ndarray, counts: dict) -> None:
    if counts["unassigned_people"] and config.group_unassigned == "stop":
        detail = ", ".join(f"{v!r}: {n:,} personas" for v, n in counts["unassigned_values"].items())
        raise ModelGroupError(f"{counts['unassigned_people']:,} personas no están en ningún grupo ({detail}). Agrega "
                              "esos valores en groups.definitions o usa groups.unassigned: exclude.")
    last_month = df[schema.time_col].max()
    for name, values in config.model_groups:
        months = df.loc[group == name, schema.time_col]
        if months.empty:
            raise ModelGroupError(f"El grupo {name!r} no tiene personas: ningún último valor de "
                                  f"{config.group_column!r} está en {list(values)}.")
        if months.max() != last_month:
            raise ModelGroupError(f"El grupo {name!r} termina en {str(months.max())[:10]} y el panel en "
                                  f"{str(last_month)[:10]}: su cola sería de otro mes.")


def check_groups(config, df: pd.DataFrame, schema) -> tuple[np.ndarray, dict]:
    """:func:`assign_groups`, stopping when the split is not usable. Adds the size of each group."""
    group, counts = assign_groups(config, df, schema)
    _check_population(config, df, schema, group, counts)
    counts["rehearsal"] = config.group_column not in df.columns
    counts["groups"] = {name: {"people": int(df.loc[group == name, schema.entity_col].nunique()),
                               "rows": int((group == name).sum())} for name, _ in config.model_groups}
    return group, counts


def _refuse_shared_outputs(name: str) -> None:
    from src.utils import paths

    if os.path.normpath(paths.ARTIFACTS_DIR) != os.path.normpath(os.path.join(paths.GROUPS_DIR, name)):
        raise ModelGroupError("--model-group no se usa directo en main.py: sobrescribiría la corrida normal. "
                              "Usa `python main_por_grupos.py`.")


def apply_model_group_phase(config, df: pd.DataFrame, schema, logger) -> tuple:
    """No-op without ``config.model_group``; otherwise ``(rows of that group, what was kept)``.

    The group column stops being a model input here: it only says which run a person is in.
    """
    name = config.model_group
    if not name:
        return df, None
    if name not in dict(config.model_groups):
        raise ModelGroupError(f"El grupo {name!r} no está en groups.definitions: {[n for n, _ in config.model_groups]}.")
    _refuse_shared_outputs(name)
    group, counts = check_groups(config, df, schema)
    if not counts["rehearsal"]:
        config.identification_columns = tuple(dict.fromkeys((*config.identification_columns, config.group_column)))
    config.past_alerts_dir = config.group_past_alerts_dir
    record = {"name": name, "column": config.group_column, "values": list(dict(config.model_groups)[name]),
              **counts["groups"][name], **{k: counts[k] for k in ("people_total", "changed_group", "rehearsal")}}
    logger.warning("CORRIDA POR GRUPO %r (%s en %s): %d de %d personas, %d filas; %d personas cambiaron de grupo.",
                   name, record["column"], record["values"], record["people"], record["people_total"],
                   record["rows"], record["changed_group"])
    return df.loc[group == name].reset_index(drop=True), record
