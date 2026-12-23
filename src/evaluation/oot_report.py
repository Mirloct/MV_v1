"""The OOT P95+ control workbook export.

Business requirement: export individuals at or above **P95 by
anomaly score in the out-of-time population**, sorted descending, laid out as
**ID - PERIOD - SCORE - BAND - VARIABLES**. This module produces that ``.xlsx`` artifact
under ``reports/`` and returns the table for programmatic use.

Column layout (hard requirement):

* column 1  -- the entity identifier (``entity_id``),
* column 2  -- the period of the entity's highest-scoring OOT row,
* column 3  -- the anomaly ``SCORE``,
* column 4  -- the percentile band (optional calibrated alert follows),
* remaining columns -- the individual's VARIABLES: the *original*, human-readable
  feature values carried by the scored frame (never the preprocessed/scaled
  matrix). Cutoffs use the full OOT population after keeping each entity's
  highest-scoring row; scores equal to the cutoff are included.
Data sources / inputs: scored panel rows, panel schema, OOT-period count, and
the configured selection percentile; writes a risk-ranked Excel workbook.
Created: 2026-08-22
Last modified: 2026-11-26
Changelog:
- 2026-11-26: Default Excel control selection to P95; retain P99 dashboard policy.
- 2026-11-25: Validate OOT export inputs before workbook creation.
- 2026-11-22: Clarified that this P90+ workbook is the broad control base;
  the analyst dashboard applies the separate official P99 operating point.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
import zipfile
from typing import Optional

import numpy as np
import pandas as pd

from src.data.loader import PanelSchema
from src.evaluation.splits import oot_period
from src.utils import observability, paths
from src.utils.assumptions import ArtifactGenerationError
from src.utils.logging_config import log_phase, setup_logging

__all__ = [
    "export_oot_top_anomalies", "export_oot_top_decile", "DEFAULT_TOP_N",
    "export_p95_checkpoint", "months_present_by_entity", "BAND_COL",
    "PERCENTILE_BANDS",
]

_DEFAULT_OUT = paths.OOT_REPORT_DEFAULT

# Business default: the review queue is a fixed headcount, not a percentage.
DEFAULT_TOP_N = 50

#: Percentile bands used to grade the exported queue, ascending. An
#: individual is graded by the highest band its score clears, so the labels
#: partition the export: `p90` means "at or above P90 but below P95".
#:
#: Only three, deliberately: the point of the band is to let a reviewer sort
#: a queue by urgency, and more than three grades stop being actionable --
#: nobody triages ten tiers differently. P99 is the "look at this today" tier,
#: P95 the "review this cycle" one, P90 the wider "keep an eye on it" one.
PERCENTILE_BANDS: tuple[float, ...] = (90.0, 95.0, 99.0)
#: Column added to the export carrying that grade.
BAND_COL = "percentil"


def _validate_export_inputs(
    scored_df: pd.DataFrame, required: list[str], min_percentile: Optional[float],
) -> Optional[float]:
    missing = [col for col in required if col not in scored_df.columns]
    if missing:
        raise ValueError(f"OOT export missing required columns: {missing}")
    if not scored_df.columns.is_unique:
        raise ValueError("OOT export requires unique column names")
    return _validate_min_percentile(min_percentile)


def _validate_min_percentile(min_percentile: Optional[float]) -> Optional[float]:
    if min_percentile is None:
        return None
    try:
        if np.ndim(min_percentile) != 0 or isinstance(min_percentile, (bool, np.bool_)):
            raise ValueError
        percentile = float(min_percentile)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("min_percentile must be a finite number in [0, 100]") from exc
    if not np.isfinite(percentile) or not 0 <= percentile <= 100:
        raise ValueError("min_percentile must be a finite number in [0, 100]")
    return percentile


def _validated_oot_scores(
    oot: pd.DataFrame, entity_col: str, score_col: str,
) -> np.ndarray:
    if oot[entity_col].isna().any():
        raise ValueError(f"OOT export column {entity_col!r} contains null entity identifiers")
    try:
        numeric_scores = pd.to_numeric(oot[score_col], errors="raise")
        if np.iscomplexobj(numeric_scores):
            raise ValueError
        scores = numeric_scores.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"OOT export column {score_col!r} must contain finite numeric scores") from exc
    if not np.isfinite(scores).all():
        raise ValueError(f"OOT export column {score_col!r} must contain finite numeric scores")
    return scores


def _resolve_out_path(
    out_path: str, top_fraction: float, model_name: str, top_n: Optional[int],
    min_percentile: Optional[float] = 95.0,
) -> str:
    """Fold the selection size and ``model_name`` into the default filename.

    ``oot_p95_iforest.xlsx`` for the default percentile export, ``oot_top50_iforest.xlsx``
    for a top-N one, ``oot_top10_iforest.xlsx`` for a top-fraction one.
    """
    if out_path == _DEFAULT_OUT and model_name and model_name != "model":
        if min_percentile is not None:
            tag = f"p{int(round(min_percentile))}"
        else:
            tag = f"top{int(top_n) if top_n is not None else int(round(top_fraction * 100))}"
        return os.path.join(paths.REPORTS_DIR, f"oot_{tag}_{model_name}.xlsx")
    return out_path


def _percentile_band_labels(
    scores: np.ndarray, reference: np.ndarray,
    bands: "tuple[float, ...]" = PERCENTILE_BANDS,
) -> tuple[np.ndarray, dict]:
    """Grade each score by the highest percentile band it clears.

    Args:
        scores: Scores of the rows being exported.
        reference: The score population the percentiles are computed from.
            Passed separately (rather than reusing ``scores``) because the
            cut-offs must describe the *whole* OOT block: computing them from
            the already-filtered selection would make the bands circular --
            the top 5% of the top 5% is not P99.

    Returns:
        ``(labels, cutoffs)`` -- a string array like ``"p90"``/``"p95"``/
        ``"p99"`` aligned to ``scores``, and the numeric cut-off per band.
    """
    ordered = tuple(sorted(bands))
    cutoffs = {p: float(np.percentile(reference, p)) for p in ordered}
    labels = np.full(len(scores), "", dtype=object)
    # Ascending assignment: each higher band overwrites the previous, so a
    # score ends up labelled with the highest band it clears.
    for p in ordered:
        labels[scores >= cutoffs[p]] = f"p{int(round(p))}"
    return labels, cutoffs


def months_present_by_entity(
    scored_df: pd.DataFrame,
    schema: PanelSchema,
    oot_periods,
    cutoff: float,
    score_col: str = "anomaly_score",
) -> dict:
    """Which of the OOT months each entity's score cleared ``cutoff`` in.

    Unlike :func:`export_oot_top_anomalies` (which deliberately collapses to
    one row per entity -- its single best-scoring OOT month), this looks at
    *every* OOT row: an entity flagged in more than one month is a materially
    different case (recurring, not a one-off), and the deliverable's own
    dedup throws that signal away. Additive -- does not change what
    ``export_oot_top_anomalies`` exports, only reports a second view of the
    same OOT block.

    Args:
        scored_df: The full scored frame (every period), as built by
            :func:`src.evaluation.scoring.build_scored_frame` -- NOT the
            already-deduplicated table `export_oot_top_anomalies` returns.
        schema: Panel schema (for ``entity_col``/``time_col``).
        oot_periods: The OOT period value(s) to check, e.g. from
            :func:`src.evaluation.splits.oot_period`.
        cutoff: Score threshold a month counts as "present" at or above.
            Pass the same P95 cut-off used elsewhere so this stays "which of
            these months was this entity in the top 5% for," not an
            unrelated threshold.
        score_col: Name of the score column.

    Returns:
        ``{entity_id: [period_str, ...]}``, ascending -- only entities with
        at least one qualifying month appear. Period values are stringified
        (``str(period)[:10]``, a clean date for a Timestamp column) so the
        result is directly JSON/HTML-safe.
    """
    entity_col = schema.entity_col or "entity_id"
    time_col = schema.time_col or "period"
    oot_mask = scored_df[time_col].isin(np.atleast_1d(oot_periods)).to_numpy()
    sub = scored_df.loc[oot_mask, [entity_col, time_col, score_col]]
    hits = sub.loc[sub[score_col].to_numpy(dtype=float) >= float(cutoff)]

    result: dict = {}
    for eid, period_val in zip(hits[entity_col], hits[time_col]):
        result.setdefault(str(eid), []).append(str(period_val)[:10])
    for key in result:
        result[key].sort()
    return result


def export_oot_top_anomalies(
    scored_df: pd.DataFrame,
    schema: PanelSchema,
    out_path: str = _DEFAULT_OUT,
    top_n: Optional[int] = None,
    top_fraction: float = 0.10,
    min_percentile: Optional[float] = 95.0,
    model_name: str = "model",
    n_oot_periods: int = 1,
    score_col: str = "anomaly_score",
    threshold: Optional[float] = None,
) -> tuple[str, pd.DataFrame]:
    """Export the riskiest out-of-time **individuals** as an ID-SCORE-VARIABLES xlsx.

    This is the project's headline business deliverable: the alert queue an
    analyst actually works through.

    Selection size -- the first of these that is set wins:

    * ``min_percentile=95.0`` (**the default**) -> every individual at or above
      the 95th percentile of the OOT score distribution. Percentile rather than
      a fixed headcount because the queue then scales with the portfolio and
      the cut has a distributional meaning: "the riskiest 5%" holds whether
      the panel has 2,000 customers or 200,000. Each exported row also carries
      a :data:`BAND_COL` grade (``p90``/``p95``/``p99``) so the queue can be
      triaged by urgency.
    * ``top_n=50`` -> the 50 highest-scoring individuals: a fixed headcount for
      a team that works N cases a month regardless of portfolio size. Set
      ``min_percentile=None`` to use it.
    * ``top_fraction=0.10`` -> the top decile, used when both others are None.

    **One row per individual.** When ``n_oot_periods > 1`` an entity appears in
    several test months; the export keeps that entity's single highest-scoring
    month, and the ``time_col`` of that month is part of the output -- so a
    reviewer can see *which* period triggered the alert.

    Args:
        scored_df: Output of :func:`src.evaluation.scoring.build_scored_frame`
            (``entity_id``, ``period``, ``score_col``, then raw feature columns).
        schema: Panel schema (for ``entity_col`` / ``time_col``).
        out_path: Destination ``.xlsx``. If left at the default and a
            ``model_name`` is given, it becomes
            ``artifacts/reports/oot_p95_<model>.xlsx`` (or ``oot_top<N>_...``).
        min_percentile: Percentile cut-off on the OOT score distribution
            (default 95.0). ``None`` falls back to ``top_n``/``top_fraction``.
        top_n: Number of individuals to export. Used only when
            ``min_percentile`` is None.
        top_fraction: Fraction of OOT individuals to keep when both
            ``min_percentile`` and ``top_n`` are None.
        model_name: Detector name, folded into the default filename.
        n_oot_periods: Trailing distinct periods treated as OOT (default 1).
        score_col: Name of the score column in ``scored_df``.
        threshold: Optional calibrated cut-off (see
            :mod:`src.evaluation.thresholds`). When given, an ``alert`` column
            flags rows at or above it and the counts are logged -- so the export
            shows both the fixed-size queue *and* how many of those cases the
            calibrated rule would actually have raised.

    Returns:
        ``(path, table_df)`` -- the written path and the exported table DataFrame.
    """
    log = setup_logging()
    entity_col = schema.entity_col or "entity_id"
    time_col = schema.time_col or "period"
    min_percentile = _validate_export_inputs(
        scored_df, [entity_col, time_col, score_col], min_percentile,
    )
    out_path = _resolve_out_path(
        out_path, top_fraction, model_name, top_n, min_percentile,
    )

    with log_phase("evaluation.export_oot_top_anomalies", log):
        oot_vals = oot_period(scored_df, time_col=time_col, n_oot_periods=n_oot_periods)
        oot_mask = scored_df[time_col].isin(oot_vals).to_numpy()
        oot = scored_df.loc[oot_mask].copy()
        n_oot_rows = len(oot)
        if n_oot_rows == 0:
            raise ValueError(
                f"No rows found for OOT period(s) {list(np.atleast_1d(oot_vals))}"
            )

        oot[score_col] = _validated_oot_scores(oot, entity_col, score_col)

        # Deterministic ordering: score descending, ties broken by entity_id
        # ascending, via a stable sort so the result is fully reproducible.
        oot = oot.sort_values(
            by=[score_col, entity_col], ascending=[False, True], kind="stable"
        ).reset_index(drop=True)

        # One row per individual: the sort above already put each entity's worst
        # month first, so keeping the first occurrence keeps the max score.
        n_rows_before_dedup = len(oot)
        oot = oot.drop_duplicates(subset=[entity_col], keep="first").reset_index(drop=True)
        n_individuals = len(oot)
        if n_individuals < n_rows_before_dedup:
            log.info(
                "Collapsed %d OOT rows to %d distinct individuals (kept each "
                "entity's highest-scoring test month)",
                n_rows_before_dedup, n_individuals,
            )

        # Percentile cut-offs come from the FULL de-duplicated OOT population,
        # before any selection. Deriving them from the exported subset instead
        # would be circular: the top 5% of the top 5% is not P99.
        all_oot_scores = oot[score_col].to_numpy(dtype=float)

        if min_percentile is not None:
            cut = float(np.percentile(all_oot_scores, float(min_percentile)))
            # `>=` so ties at the cut-off are kept: dropping half a tie group
            # would make the export depend on sort order among equal scores.
            keep = all_oot_scores >= cut
            k = int(keep.sum())
            top = oot.loc[keep].copy()
            selection = (
                f"{k} individuals at or above P{min_percentile:g} "
                f"(score >= {cut:.6f})"
            )
        else:
            if top_n is not None:
                k = min(n_individuals, max(1, int(top_n)))
                selection = f"top {k} individuals (requested top_n={int(top_n)})"
            else:
                k = min(n_individuals, max(1, math.ceil(top_fraction * n_individuals)))
                selection = f"top {k} = ceil({top_fraction:.4g} x {n_individuals})"
            top = oot.iloc[:k].copy()

        # ID - PERIOD - SCORE - BAND - VARIABLES.
        #
        # `time_col` is part of the output, not stripped as a key: with more
        # than one OOT period the export keeps each entity's worst month, and
        # without the period a reviewer cannot tell *when* the alert fired --
        # which is the first thing needed to go look at the case.
        variable_cols = [
            c for c in scored_df.columns
            if c not in (entity_col, time_col, score_col)
        ]
        table = top[[entity_col, time_col, score_col] + variable_cols].reset_index(drop=True)

        # Percentile band per exported row, graded against the full OOT
        # population computed above.
        bands, cutoffs = _percentile_band_labels(
            top[score_col].to_numpy(dtype=float), all_oot_scores,
        )
        table.insert(3, BAND_COL, bands)
        band_counts = {b: int((bands == b).sum()) for b in sorted(set(bands)) if b}
        log.info(
            "Percentile bands (cut-offs from the %d-individual OOT block): %s; "
            "exported counts: %s",
            n_individuals,
            {f"p{int(p)}": round(v, 6) for p, v in cutoffs.items()},
            band_counts,
        )

        if threshold is not None and np.isfinite(threshold):
            alerts = (top[score_col].to_numpy(dtype=float) >= float(threshold)).astype(int)
            table.insert(4, "alert", alerts)
            log.info(
                "Calibrated threshold %.6f: %d of the exported %d individuals "
                "are above it",
                float(threshold), int(alerts.sum()), k,
            )

        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        table.to_excel(out_path, index=False, engine="openpyxl")

        score_lo = float(top[score_col].min())
        score_hi = float(top[score_col].max())
        log.info(
            "OOT export: period(s)=%s, %d individuals in the OOT block, %s, "
            "selected score range [%.6f, %.6f], layout=ID-%s-SCORE-%s-%d variables -> %s",
            [str(v) for v in np.atleast_1d(oot_vals)], n_individuals, selection,
            score_lo, score_hi, time_col, BAND_COL, len(variable_cols), out_path,
        )

    return out_path, table


def export_oot_top_decile(
    scored_df: pd.DataFrame,
    schema: PanelSchema,
    out_path: str = _DEFAULT_OUT,
    top_fraction: float = 0.10,
    model_name: str = "model",
    n_oot_periods: int = 1,
    score_col: str = "anomaly_score",
) -> tuple[str, pd.DataFrame]:
    """Percentage-based export -- thin wrapper kept for backwards compatibility.

    Equivalent to :func:`export_oot_top_anomalies` with ``min_percentile=None``
    and ``top_n=None``. The standard control workbook uses the P95 default.
    """
    return export_oot_top_anomalies(
        scored_df, schema, out_path=out_path, min_percentile=None, top_n=None,
        top_fraction=top_fraction,
        model_name=model_name, n_oot_periods=n_oot_periods, score_col=score_col,
    )


def _workbook_shape(path: str) -> tuple[int, int]:
    """``(rows, columns)`` really stored in the first sheet, header excluded.

    Reads the sheet's own XML, whose checksum the zip verifies; parsing every cell back into pandas took
    as long as writing them.
    """
    with zipfile.ZipFile(path) as book:
        sheet = book.read("xl/worksheets/sheet1.xml")
    header = sheet[:sheet.index(b"</row>")]
    return sheet.count(b"</row>") - 1, header.count(b"<c ")


def export_p95_checkpoint(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    in_mask: np.ndarray,
    schema: PanelSchema,
    split_masks: dict,
    percentile: float = 95.0,
    out_path: Optional[str] = None,
    model_name: str = "iforest",
) -> tuple[str, pd.DataFrame, float]:
    """Gate checkpoint: export the P95 highest-scoring records right after a
    detector finishes, with every original column, before the next layer runs.

    **Score definition** (documented, not assumed): ``scores`` is expected to
    be ``detector.score_samples(X)`` under this project's convention, **higher
    = more anomalous** -- see `docs/models_isolation_forest.md`. This function
    takes the array directly (not the detector) because that is all a P95
    selection needs; ``decision_function``/``predict`` were considered as
    extra diagnostic columns and deliberately left out here, since either
    would require threading the preprocessed feature matrix ``X`` through a
    function whose contract is otherwise just "a df and its row-aligned
    scores" -- add them at the call site in `main.py` if a future need
    justifies that.

    **P95 rule, made explicit** (the mega-brief asks this be a decision, not a
    default): the threshold is the ``percentile``-th percentile (default 95,
    i.e. the top 5%) of scores **restricted to `in_mask` (train+val, the rows
    the detector was allowed to see)** -- never the OOT/test rows, mirroring
    how `src.evaluation.thresholds.calibrate_threshold` is fitted on
    validation only elsewhere in this pipeline. That fixed threshold is then
    **applied to every row of the panel**, in-time and OOT alike -- scoring a
    row is not fitting on it, so this does not leak. Ties at the threshold are
    **included** (`score >= threshold`), so the exported set can be slightly
    larger than exactly 5% when scores repeat.

    Every original column of ``df`` is preserved (this never overwrites or
    subsets the source data) plus: ``isolation_forest_score``,
    ``p95_threshold``, ``run_id``, ``split`` (train/val/test per row, from
    ``split_masks``).

    Validates the written artifact before returning: exists, non-empty,
    row/column counts match the in-memory table exactly, and a re-read of the
    file reproduces the same shape (catches silent truncation). Raises
    `ArtifactGenerationError` on any validation failure -- **by design, this
    is not caught here**, so a failure propagates out of this function and
    the caller (`main.py`) does not proceed to the next layer.

    Returns:
        ``(path, table_df, threshold)``.
    """
    log = setup_logging()
    entity_col = schema.entity_col or "entity_id"
    scores = np.asarray(scores, dtype=float).ravel()
    in_mask = np.asarray(in_mask, dtype=bool).ravel()

    if len(scores) != len(df):
        raise ArtifactGenerationError(
            f"scores has {len(scores)} entries but df has {len(df)} rows -- "
            f"they must be row-aligned for a P95 checkpoint export.",
            check=f"{model_name}.p95_checkpoint.row_alignment",
            observed={"len_scores": len(scores), "len_df": len(df)},
        )

    with log_phase(f"evaluation.export_p95_checkpoint[{model_name}]", log):
        in_time_scores = scores[in_mask]
        threshold = float(np.percentile(in_time_scores, percentile))
        select_mask = scores >= threshold
        n_selected = int(select_mask.sum())

        split_col = np.full(len(df), "unknown", dtype=object)
        for name, mask in split_masks.items():
            split_col[np.asarray(mask, dtype=bool)] = name

        ctx = observability.current_run()
        run_id = ctx.run_id if ctx is not None else None

        # Every diagnostic column is attached *before* the single final sort,
        # so score/threshold/run_id/split all stay row-aligned with `table`
        # regardless of how the sort reorders it.
        table = df.loc[select_mask].copy().reset_index(drop=True)
        table["isolation_forest_score"] = scores[select_mask]
        table["p95_threshold"] = threshold
        table["run_id"] = run_id
        table["split"] = split_col[select_mask]

        sort_cols = [c for c in ("isolation_forest_score", entity_col) if c in table.columns]
        table = table.sort_values(
            by=sort_cols, ascending=[False, True][: len(sort_cols)], kind="stable",
        ).reset_index(drop=True)

        resolved_out = out_path or os.path.join(
            paths.REPORTS_DIR, f"p95_checkpoint_{model_name}.xlsx"
        )
        parent = os.path.dirname(os.path.abspath(resolved_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        table.to_excel(resolved_out, index=False, engine="openpyxl")

        # -- Artifact validation (blocking) ---------------------------------- #
        exists = os.path.isfile(resolved_out)
        size_bytes = os.path.getsize(resolved_out) if exists else 0
        reread_ok, reread_shape = False, None
        if exists and size_bytes > 0:
            try:
                reread_shape = _workbook_shape(resolved_out)
                reread_ok = reread_shape == table.shape
            except Exception as exc:
                log.warning("Could not re-read %s for validation: %s", resolved_out, exc)

        checksum = None
        if exists:
            with open(resolved_out, "rb") as fh:
                checksum = hashlib.sha256(fh.read()).hexdigest()[:16]
        generated_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        valid = exists and size_bytes > 0 and reread_ok

        observability.check(
            name=f"{model_name}.p95_checkpoint_export", category="artifact",
            definition="P95 checkpoint Excel exists, is non-empty, and a re-read "
                        "reproduces the in-memory table's exact shape.",
            expected="exists and size_bytes > 0 and reread_shape == table.shape",
            severity="critical", passed=valid,
            observed={
                "path": resolved_out, "size_bytes": size_bytes, "checksum_sha256_16": checksum,
                "rows": int(table.shape[0]), "cols": int(table.shape[1]),
                "reread_shape": reread_shape, "threshold": threshold, "percentile": percentile,
                "generated_at": generated_at, "run_id": run_id,
            },
            failure_action="Raise ArtifactGenerationError -- the VAE layer must not start "
                            "without a validated P95 checkpoint from this layer.",
            evidence=resolved_out,
        )
        if not valid:
            raise ArtifactGenerationError(
                f"P95 checkpoint export for {model_name!r} failed validation: "
                f"exists={exists}, size_bytes={size_bytes}, reread_shape={reread_shape} "
                f"(expected {table.shape}).",
                check=f"{model_name}.p95_checkpoint_export",
                observed={"path": resolved_out, "size_bytes": size_bytes, "reread_shape": reread_shape},
            )

        log.info(
            "[%s] P95 checkpoint: threshold=%.6f (percentile=%.1f, fitted on %d in-time "
            "scores) -> %d/%d rows selected -> %s (checksum=%s)",
            model_name, threshold, percentile, int(in_mask.sum()),
            n_selected, len(df), resolved_out, checksum,
        )

    return resolved_out, table, threshold
