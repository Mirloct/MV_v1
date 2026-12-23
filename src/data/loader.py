"""Conditional loading of the banking panel dataset.

If the target CSV does not exist yet, it is generated on the fly via
`src.data.synthetic.generate_synthetic_panel`. Either way, the panel schema
(time column, entity column, optional target column) is inferred and logged
so downstream modules can consume the data without hardcoding column names.

Schema inference is name-hint-first, with structural fallbacks used only when no column
name matches:

* Time column: a column whose name contains "period"/"date"/"time"/"codmes" wins first.
  Otherwise, the first already-datetime-dtype column; otherwise, an `object` column that
  parses as a date for >95% of its non-null values. Both fallbacks require the column to
  already be `datetime`- or `object`-typed, so an all-digit numeric period column that the
  name hint misses (e.g. an integer `codmes` like `202401`, read from CSV as `int64`) would
  not be found by either fallback -- the name hint is the only thing that catches it.
* Entity column: the first name containing "entity"/"individual"/"id"/"codclavepartycli".
  Otherwise, the highest-cardinality remaining column whose value count is strictly between
  1 and the row count: more entities than "everyone shares one value" (a plain constant or
  near-constant category), fewer than "every row is its own value" (a per-row unique key).

Either can come back `None`, and callers must handle that.

Ground truth is never expected inside the panel itself. For a generated
panel the loader takes the path the generator actually wrote; for a
pre-existing panel it probes `ground_truth.parquet` / `ground_truth.csv` next
to the data file. `PanelSchema.target_col` therefore stays None for synthetic
data and the pipeline runs unsupervised by default.
"""

from __future__ import annotations

import json
import re
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.synthetic import generate_synthetic_panel
from src.utils import paths
from src.utils.logging_config import log_phase, setup_logging

_TIME_NAME_HINTS = ("period", "date", "time", "codmes")
_ENTITY_NAME_HINTS = ("entity", "individual", "id", "codclavepartycli")
_TARGET_NAME_HINTS = ("target", "ground_truth", "groundtruth")

# Names probed for a sibling ground-truth file when the panel already exists.
_GROUND_TRUTH_BASENAMES = ("ground_truth.parquet", "ground_truth.csv")


@dataclass
class PanelSchema:
    """Inferred structure of a loaded panel DataFrame.

    Attributes:
        time_col: Name of the column identifying the time period, or None
            if it could not be inferred.
        entity_col: Name of the column identifying the individual/entity, or
            None if it could not be inferred.
        target_col: Name of a supervised target / ground-truth column found
            directly in the loaded DataFrame, or None if absent. Note: the
            synthetic generator writes ground truth to a *separate* file, so
            this will normally be None for generated data -- it exists to
            support future real datasets that may ship labels inline, and
            later modules branch supervised/unsupervised behavior on it.
        ground_truth_path: Path of the separate ground-truth file that goes
            with this panel, if one is known -- the path the generator
            actually wrote (it falls back from parquet to CSV when no
            parquet engine is installed), or a discovered sibling file.
            None when no ground truth could be located.
        is_synthetic: True when this panel came from
            `src.data.synthetic.generate_synthetic_panel` -- either generated
            in this very call, or loaded from a CSV that carries the
            provenance marker written alongside it. Consumers use it to keep
            development artifacts out of the official ones; see
            `paths.SYNTHETIC_MARKER` and `main.py`'s tuning phases.
        identification_columns: Columns that are in the raw panel purely to
            identify or describe a record for a human reader (job title, name,
            area, an internal reference number, ...) and carry no modelling
            signal. Set once, by `main.py`, from `data.identification_columns`
            of `configs/pipeline.yaml` (plus every field in
            `dashboard.identity_columns`, folded in automatically -- no need
            to list them twice). Every
            phase that decides what the model sees calls :func:`key_columns`
            instead of re-deriving its own column list, so adding a name here
            is the *only* edit needed to keep it out of feature building, the
            VAE's categorical sources, the exact-zero-row filter, the
            transform-diagnostic scope and the post-training sensitivity
            study. It is never hidden from a *display* context (the analyst
            dashboard, the OOT Excel "VARIABLES" columns, the raw data
            profile) -- identification is exactly what those are for.
    """

    time_col: Optional[str]
    entity_col: Optional[str]
    target_col: Optional[str]
    ground_truth_path: Optional[str] = None
    is_synthetic: bool = False
    identification_columns: tuple = ()
    # Model features removed by a human second-pass decision (see
    # src/evaluation/second_pass.py). Kept apart from `identification_columns`
    # on purpose: those *identify* a record (and feed the identity health
    # check / dashboard card); these are ordinary variables deliberately
    # withheld from modelling, with a logged reason.
    excluded_feature_columns: tuple = ()


def key_columns(schema: "PanelSchema") -> set:
    """Every column no modelling phase may see: the structural keys, the target (if inline),
    `schema.identification_columns` and the second-pass `schema.excluded_feature_columns`.
    The one place this set is assembled -- see `PanelSchema.identification_columns`.
    """
    return {c for c in (schema.entity_col, schema.time_col, schema.target_col,
                       *getattr(schema, "identification_columns", ()),
                       *_column_names(getattr(schema, "excluded_feature_columns", ()))) if c}


def _column_names(value) -> tuple:
    """A column-name collection as a tuple; anything else (e.g. a duck-typed schema stub) as empty."""
    return tuple(value) if isinstance(value, (tuple, list, set, frozenset)) else ()


class PanelKeyError(ValueError):
    """A panel key (time/entity) cannot be resolved safely; the message names the fix."""


class AmbiguousPanelKeyError(PanelKeyError):
    """More than one column matches the same key's name hints at the same strength."""


def _hint_matches(columns, hints: tuple) -> list:
    """Columns matching `hints`, strongest tier first: exact name, whole token, substring.

    Only the first non-empty tier is returned. Before 2026-11-30 the first *substring*
    match in column order won, so a new upstream column such as ``grace_period_days``
    placed before ``period`` silently became the time key, and ``paid_amount``
    (contains "id") silently became the entity key; both passed every gate.
    """
    for tier in (_exact_hint, _token_hint, _substring_hint):
        matches = [c for c in columns if tier(str(c).lower(), hints)]
        if matches:
            return matches
    return []


def _exact_hint(name: str, hints: tuple) -> bool:
    return name in hints


def _token_hint(name: str, hints: tuple) -> bool:
    return bool(set(re.split(r"[^a-z0-9]+", name)) & set(hints))


def _substring_hint(name: str, hints: tuple) -> bool:
    return any(hint in name for hint in hints)


def _single_hint_match(columns, hints: tuple, key: str) -> Optional[str]:
    matches = _hint_matches(columns, hints)
    if len(matches) > 1:
        raise AmbiguousPanelKeyError(
            f"Cannot tell which column is the panel's {key} key: {matches} all match the "
            f"name hints {list(hints)} equally. Declare it in configs/pipeline.yaml as "
            f"data.{key}_column: <name> and rerun.")
    return matches[0] if matches else None


def _infer_time_col(df: pd.DataFrame, logger: logging.Logger) -> Optional[str]:
    hinted = _single_hint_match(df.columns, _TIME_NAME_HINTS, "time")
    if hinted is not None:
        return hinted

    # Fall back: already-datetime dtype, or an object column that parses as
    # a date for the vast majority of its (non-null) values.
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        if _text_parses_as_dates(df[col]):
            return col
    logger.warning("Could not infer a time column")
    return None


def _text_parses_as_dates(series: pd.Series) -> bool:
    # pandas >= 3 reads text as the ``str`` dtype, not ``object``; checking
    # ``== object`` alone silently skipped every CSV text column there.
    if not (series.dtype == object or isinstance(series.dtype, pd.StringDtype)):
        return False
    sample = series.dropna()
    if sample.empty:
        return False
    return bool(pd.to_datetime(sample, errors="coerce").notna().mean() > 0.95)


def _infer_entity_col(df: pd.DataFrame, time_col: Optional[str], logger: logging.Logger) -> Optional[str]:
    candidates = [c for c in df.columns if c != time_col]

    hinted = _single_hint_match(candidates, _ENTITY_NAME_HINTS, "entity")
    if hinted is not None:
        return hinted

    # Fall back: pick the candidate with the highest cardinality that is
    # still strictly below the row count and above 1 (i.e. "far fewer
    # unique values than rows, but more than a plain constant/near-constant
    # low-cardinality category").
    n_rows = len(df)
    nunique = {col: df[col].nunique(dropna=True) for col in candidates}
    filtered = {col: n for col, n in nunique.items() if 1 < n < n_rows}
    if filtered:
        return max(filtered, key=filtered.get)

    logger.warning("Could not infer an entity/individual column")
    return None


def _infer_target_col(df: pd.DataFrame, logger: logging.Logger) -> Optional[str]:
    for col in df.columns:
        if any(hint in col.lower() for hint in _TARGET_NAME_HINTS):
            return col
    return None


#: Compact period formats that ``pd.to_datetime`` cannot infer on its own.
#: A bare 6-digit ``202401`` raises ("month must be in 1..12") because the
#: parser reads it as a year; an 8-digit ``20240115`` *is* inferred, but
#: naming it explicitly keeps the parse deterministic instead of relying on
#: dateutil's heuristics. Order matters: longest pattern first.
_COMPACT_PERIOD_FORMATS: tuple[tuple[str, str], ...] = (
    (r"^\d{8}$", "%Y%m%d"),   # 20240115
    (r"^\d{6}$", "%Y%m"),     # 202401  <- the yyyyMM case
)


def detect_period_format(series: pd.Series) -> Optional[str]:
    """Return the ``strftime`` format of a compact period column, else ``None``.

    ``None`` means "not a compact all-digit format" -- either it is already
    datetime-typed, or it carries separators (``2024-01-01``) that
    ``pd.to_datetime`` infers correctly on its own.
    """
    import re

    if pd.api.types.is_datetime64_any_dtype(series):
        return None
    sample = series.dropna()
    if sample.empty:
        return None
    # Ints and floats-that-are-really-ints both stringify with a stray
    # ``.0`` under ``astype(str)``, so normalise through Int64 first.
    if pd.api.types.is_numeric_dtype(sample):
        try:
            sample = sample.astype("Int64")
        except (TypeError, ValueError):
            return None
    as_text = sample.astype(str).str.strip()
    for pattern, fmt in _COMPACT_PERIOD_FORMATS:
        if as_text.str.match(pattern).all():
            return fmt
    return None


def parse_period_column(
    series: pd.Series, col_name: str, logger: logging.Logger
) -> pd.Series:
    """Parse a period column to datetime, handling compact ``yyyyMM`` inputs.

    ``pd.to_datetime(["202401"])`` raises rather than returning ``2024-01-01``:
    a 6-digit string is ambiguous, so pandas reads it as a year and rejects
    the impossible month. Real banking panels routinely ship the period this
    way, so the format is detected explicitly (see
    :func:`detect_period_format`) and passed to ``pd.to_datetime`` instead of
    being left to inference.

    A failure is logged and the column is returned **unchanged** rather than
    coerced -- ``errors="coerce"`` here would silently turn every period into
    ``NaT``, and downstream code (``chronological_split``, the panel feature
    engineer) would then split/lag on missing timestamps without ever
    raising. The assumption gate (``src.utils.assumptions.validate_panel``)
    is what turns an unparsed period column into a hard stop.
    """
    fmt = detect_period_format(series)
    try:
        if fmt is not None:
            # Numeric yyyyMM goes through text: pandas 4 reads numbers given with a
            # format as epochs (Pandas4Warning), which would turn 202401 into 1970.
            text = series.astype("Int64").astype("string") if pd.api.types.is_numeric_dtype(series) else series
            parsed = pd.to_datetime(text, format=fmt)
            logger.info(
                "Parsed time column '%s' with explicit format %r (compact period "
                "format detected, e.g. %r -> %s).",
                col_name, fmt, str(series.dropna().iloc[0]),
                parsed.dropna().iloc[0].date() if len(parsed.dropna()) else "?",
            )
            return parsed
        return pd.to_datetime(series)
    except (ValueError, TypeError) as exc:
        logger.warning(
            "Column '%s' looked like a time column but failed to parse as datetime "
            "(%s); leaving it unchanged. The assumption gate will flag this before "
            "any model runs.", col_name, exc,
        )
        return series


def _discover_ground_truth(data_path: str, hint: Optional[str] = None) -> Optional[str]:
    """Return an existing ground-truth file for an already-present panel.

    Tries the requested path first (plus its `.csv` fallback sibling, which
    is what the generator writes when no parquet engine is installed), then
    the conventional names next to `data_path`.
    """
    parent = os.path.dirname(data_path) or "."
    candidates = []
    if hint:
        candidates += [hint, os.path.splitext(hint)[0] + ".csv"]
    candidates += [os.path.join(parent, name) for name in _GROUND_TRUTH_BASENAMES]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def _read_synthetic_marker(data_path: str, logger: logging.Logger,
                           n_rows: Optional[int] = None) -> bool:
    """True when ``data_path`` is a panel written by the synthetic generator."""
    return _marker_status(data_path, logger, n_rows) == "synthetic"


def _marker_status(data_path: str, logger: logging.Logger, n_rows: Optional[int] = None) -> str:
    """``absent``, ``synthetic``, ``real`` or ``stale`` for the panel at ``data_path``.

    Three checks, because misclassifying in either direction is
    costly: calling real data synthetic silently sends the official tuned
    parameters to `_dev/`, and calling synthetic data real lets invented
    numbers overwrite them.

    1. A marker file named after this exact panel must exist.
    2. Its ``panel`` field must name this exact file. Guards the case where a
       marker is copied, renamed, or left behind next to a different CSV.
    3. Its fingerprint (or, for older markers, its row count) must match the
       file. Guards the usual handover from a smoke test to real data: the
       real CSV is copied over the same ``data.csv`` and the old marker stays.
       ``stale`` tells the caller to drop the generator's ground truth too.
    """
    marker = paths.synthetic_marker_for(data_path)
    if not os.path.exists(marker):
        return "absent"
    try:
        with open(marker, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError) as exc:
        # Unreadable marker: assume REAL. The conservative direction is the
        # one that protects the official artifacts from being bypassed
        # silently -- and it is loud, so it gets noticed and fixed.
        logger.warning(
            "Synthetic-provenance marker %s exists but could not be read (%s); "
            "treating this panel as REAL data. Delete the marker if the panel "
            "is generated.", marker, exc,
        )
        return "real"

    stamped = str(payload.get("panel", ""))
    actual = os.path.basename(data_path)
    if stamped and stamped != actual:
        logger.warning(
            "Synthetic marker %s was written for panel %r but sits beside %r; "
            "ignoring it and treating this panel as REAL data.",
            marker, stamped, actual,
        )
        return "real"

    if _marker_is_stale(payload, data_path, n_rows):
        logger.warning(
            "Synthetic marker %s describes a different file than the current %r "
            "(the panel was replaced after it was generated); ignoring the marker "
            "and treating this panel as REAL data. Delete the marker to silence this.",
            marker, actual,
        )
        return "stale"

    logger.info(
        "Panel carries a synthetic-provenance marker (%s); this run is NOT "
        "official and will not persist tuned parameters.", marker,
    )
    return "synthetic" if bool(payload.get("synthetic", True)) else "real"


def _ground_truth_for(status: str, ground_truth_path: Optional[str], logger: logging.Logger) -> Optional[str]:
    """Drop the generator's labels when the panel beside them was replaced."""
    if status == "stale" and ground_truth_path:
        logger.warning(
            "Ignoring %s: it holds the planted labels of the replaced synthetic "
            "panel, not labels of this one.", ground_truth_path,
        )
        return None
    return ground_truth_path


def _marker_is_stale(payload: dict, data_path: str, n_rows: Optional[int]) -> bool:
    """True when the marker was written for other bytes than ``data_path`` holds.

    Markers written since 2026-12-07 carry the panel's size and SHA-256; older
    ones only the row count, checked when the caller knows it.
    """
    if "panel_sha256" in payload:
        if os.path.getsize(data_path) != payload.get("panel_bytes"):
            return True
        return paths.panel_fingerprint(data_path)["panel_sha256"] != payload["panel_sha256"]
    recorded = payload.get("n_rows")
    return n_rows is not None and recorded is not None and int(recorded) != int(n_rows)


def _declared_key(df: pd.DataFrame, name: Optional[str], key: str, synthetic: bool = False,
                  logger: Optional[logging.Logger] = None) -> Optional[str]:
    """A key column declared in config (data.<key>_column): exact name, must exist.

    The synthetic fallback panel never carries the real mart's names, so there an absent
    declared key only warns and inference takes over; a real panel still stops.
    """
    if not name:
        return None
    if name not in df.columns and synthetic:
        (logger or logging.getLogger(__name__)).warning("data.%s_column %r is not in the synthetic panel; inferring the key.", key, name)
        return None
    if name not in df.columns:
        raise PanelKeyError(
            f"data.{key}_column is {name!r}, which is not a column of this panel. "
            f"Columns: {list(df.columns)}. Fix the name in configs/pipeline.yaml or remove the "
            f"key to fall back to inference.")
    return name


def _key_source(declared: Optional[str]) -> str:
    return "declared in config" if declared else "inferred from names"


def _infer_schema(
    df: pd.DataFrame, logger: logging.Logger, ground_truth_path: Optional[str] = None,
    is_synthetic: bool = False, *, time_column: Optional[str] = None,
    entity_column: Optional[str] = None,
) -> PanelSchema:
    time_col = _declared_key(df, time_column, "time", is_synthetic, logger) or _infer_time_col(df, logger)
    entity_col = (_declared_key(df, entity_column, "entity", is_synthetic, logger)
                  or _infer_entity_col(df, time_col, logger))
    target_col = _infer_target_col(df, logger)

    logger.info(
        "Panel schema: time_col=%r (%s), entity_col=%r (%s), target_col=%r",
        time_col, _key_source(time_column), entity_col, _key_source(entity_column), target_col,
    )
    if target_col is None:
        logger.info(
            "No target/ground_truth column found in the loaded data -- "
            "treating this as unsupervised (ground truth, if any, lives in a separate file)"
        )
    else:
        logger.info("Target/ground_truth column '%s' found -- supervised evaluation is possible", target_col)

    if ground_truth_path is not None:
        logger.info("Ground-truth labels for this panel live at '%s'", ground_truth_path)
    return PanelSchema(
        time_col=time_col,
        entity_col=entity_col,
        target_col=target_col,
        ground_truth_path=ground_truth_path,
        is_synthetic=is_synthetic,
    )


def drop_exact_zero_rows(
    df: pd.DataFrame, schema: "PanelSchema", logger: logging.Logger,
    cutoff: float = 0.90,
) -> tuple[pd.DataFrame, dict]:
    """Drop rows where at least `cutoff` of the input columns are an exact 0.

    Such a row carries no usable signal for either detector -- the Isolation
    Forest isolates it fast and the VAE reconstructs it trivially, purely
    because it is nearly empty, not because it describes anomalous behavior.
    It is removed here, before the caller does anything else with `df`
    (chronological split, fitting, scoring, export), so it is never
    considered anywhere downstream.

    Only numeric and boolean columns are checked: "exactly 0" has no meaning
    for a text category, and counting categoricals in the denominator would
    cap a row's zero share below the cutoff on any panel that has them (a
    panel with 8 of 20 categorical inputs could never exceed 60%).

    Only an exact 0 counts -- a missing value (`NaN`) never does, even though
    both can mean "no data" in this domain. That distinction is deliberate:
    the diagnostic suite's `sensitivity_high_zero_cutoff` post-hoc study also
    counts missing values as zero-like when *measuring* the effect of such
    rows on already-fitted models, but this function *removes* rows from the
    panel itself, so it only acts on what is unambiguously a literal 0.

    Args:
        df: The panel, as loaded (before any split).
        schema: The panel's `PanelSchema`; `key_columns(schema)` (structural
            keys, target, `identification_columns`) is excluded from the
            checked columns, as is anything that is not numeric or boolean.
        logger: Logger the caller already has, so this reuses the caller's
            phase context instead of opening a new one.
        cutoff: Minimum share (0, 1] of checked columns that must equal 0 for
            the row to be dropped.

    Returns:
        A `(df, stats)` tuple. `df` is a fresh, index-reset frame with the
        matching rows removed (or the original frame, uncopied, if none
        matched). `stats` has `n_rows_before`, `n_rows_dropped`,
        `n_rows_after`, `n_columns_checked`, and `cutoff`.
    """
    key_cols = key_columns(schema)
    check_cols = [
        c for c in df.columns
        if c not in key_cols
        and (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
    ]
    n_before = int(df.shape[0])
    if check_cols:
        zero_share = (df[check_cols] == 0).mean(axis=1)
        drop_mask = (zero_share >= cutoff).to_numpy()
    else:
        drop_mask = np.zeros(n_before, dtype=bool)
    n_dropped = int(drop_mask.sum())
    stats = {
        "n_rows_before": n_before,
        "n_rows_dropped": n_dropped,
        "n_rows_after": n_before - n_dropped,
        "n_columns_checked": len(check_cols),
        "cutoff": cutoff,
    }
    if n_dropped:
        logger.warning(
            "Filtro de filas en cero exacto: %d/%d filas (%.1f%%) tienen >= %.0f%% "
            "de sus %d columnas numéricas en 0 exacto y se excluyen antes de cualquier "
            "split, ajuste o exportación; quedan %d filas.",
            n_dropped, n_before, 100.0 * n_dropped / max(n_before, 1),
            100.0 * cutoff, len(check_cols), stats["n_rows_after"],
        )
        df = df.loc[~drop_mask].reset_index(drop=True)
    else:
        logger.info(
            "Filtro de filas en cero exacto: 0/%d filas alcanzan >= %.0f%% de sus %d "
            "columnas numéricas en 0 exacto; no se excluye ninguna.",
            n_before, 100.0 * cutoff, len(check_cols),
        )
    return df, stats


def load_or_generate_panel(
    data_path: str = paths.DATA_PATH, *, time_column: Optional[str] = None,
    entity_column: Optional[str] = None, **generator_kwargs: Any
) -> tuple[pd.DataFrame, PanelSchema]:
    """Load the banking panel from `data_path`, generating it first if absent.

    Args:
        data_path: Path to the main panel CSV.
        time_column, entity_column: Declared key names (``data.time_column`` /
            ``data.entity_column``). When given they are used verbatim and must
            exist; otherwise the keys are inferred and an ambiguous inference stops.
        **generator_kwargs: Forwarded to
            `src.data.synthetic.generate_synthetic_panel` if the file needs
            to be generated (e.g. `n_individuals`, `n_periods`,
            `ground_truth_path`, `seed`). `out_path` is always set to
            `data_path` and any `out_path` passed here is ignored. If no
            `ground_truth_path` is given, it defaults to a
            `ground_truth.parquet` *next to `data_path`* rather than to the
            generator's CWD-relative default.

    Returns:
        A `(df, schema)` tuple, where `schema` is a `PanelSchema` with the
        inferred `time_col`, `entity_col`, `target_col` (or None), and the
        real `ground_truth_path` if one is known.
    """
    logger = setup_logging()
    with log_phase("load_or_generate_panel", logger):
        generator_kwargs = dict(generator_kwargs)
        generator_kwargs.pop("out_path", None)
        # Keep the hidden labels with the data they describe: the generator's
        # own default is relative to the CWD, which would silently scatter
        # ground truth away from a `data_path` in another directory.
        generator_kwargs.setdefault(
            "ground_truth_path",
            os.path.join(os.path.dirname(data_path) or ".", "ground_truth.parquet"),
        )

        if not os.path.exists(data_path):
            logger.info("'%s' not found; generating synthetic panel", data_path)
            result = generate_synthetic_panel(out_path=data_path, **generator_kwargs)
            # Use the path the writer really produced (it may have fallen
            # back from parquet to CSV) instead of assuming the requested one.
            ground_truth_path = result.ground_truth_path
            is_synthetic = True
        else:
            logger.info("Loading existing panel from '%s'", data_path)
            ground_truth_path = _discover_ground_truth(
                data_path, hint=generator_kwargs.get("ground_truth_path")
            )
            is_synthetic = None

        # A declared ID is text: read as a number it loses its leading zeros and stops matching the
        # review memory and the past alerts, which are read as text.
        df = pd.read_csv(data_path, dtype={entity_column: str} if entity_column else None)
        logger.info("Loaded panel: %d rows x %d columns from '%s'", len(df), df.shape[1], data_path)
        if is_synthetic is None:
            # A panel generated by an earlier run is still synthetic. The
            # marker is the only thing that survives to say so -- on disk the
            # CSV is indistinguishable from real data.
            status = _marker_status(data_path, logger, n_rows=len(df))
            is_synthetic = status == "synthetic"
            ground_truth_path = _ground_truth_for(status, ground_truth_path, logger)

        schema = _infer_schema(
            df, logger, ground_truth_path=ground_truth_path,
            is_synthetic=is_synthetic, time_column=time_column, entity_column=entity_column,
        )
        if schema.time_col is not None:
            df[schema.time_col] = parse_period_column(
                df[schema.time_col], schema.time_col, logger
            )

        return df, schema
