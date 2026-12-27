"""End-to-end orchestrator for the banking-panel anomaly-detection framework.

Wires the project's existing public APIs into a single pipeline:

    data -> preprocessing (+ statistical justification) -> OOT split ->
    Isolation Forest + VAE (tune/fit) -> evaluation -> OOT P95+ control Excel ->
    interpretability -> HTML/MD report + technical documentation.

Every phase is wrapped in ``log_phase`` and all runtime output lands in
``logs/execution.log`` (with console echo). Optional steps (SHAP, UMAP) are
guarded so the pipeline always emits the OOT Excel and the report even if an
optional artifact fails.

Run ``python main.py --help`` for the CLI. ``python main.py`` performs a quick
CPU run; ``--full`` triggers the spec-scale run deliberately.

Data sources / inputs: configured panel data, reviewed-label files, model
artifacts, and ``configs/pipeline.yaml``; writes run models, diagnostics, and
reporting context under the project artifact tree.
Created: 2026-08-22
Last modified: 2026-12-14
Changelog:
- 2026-12-14: Phase 9a2 review memory flags reviewed P95 candidates after selection (ADR-002).
- 2026-12-14: Phase 9b builds the analyst dashboard from the statistical P95 queue; no agent gate.
- 2026-12-22: Phases 9a4/9b2: the local agent orders the top 5% before the dashboards; alerted person-months do not repeat (ADR-003).
- 2026-12-14: Phase 9a3 writes the top 5% JSON v3 with deterministic investigation criteria.
- 2026-11-30: Agent JSON/instructions and pending-page failures no longer block diagnostics or reports.
- 2026-11-29: Bind publication to the successful current run; latent acceptance uses in-time evidence.
- 2026-11-29: P95 agent packages; operational dashboard awaits validated selections.
- 2026-11-26: Raised the Excel control default to P95; analyst queue stays P99.
- 2026-11-25: Reconciled the report headline with the actual detector union
  and disclosed split-count fallback cohorts.
- 2026-09-26: Enforced the fixed IF/VAE training contract at dataclass, CLI,
  YAML and full-run entry points.
- 2026-11-22: Separated the broad P90+ control workbook from the official P99
  analyst dashboard, report KPI, and recurrence policy.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import wraps
from typing import Optional

import numpy as np

# Operator preference: keep Python/library warnings out of console and report
# artifacts. Runtime failures still use structured logging at ERROR/CRITICAL;
# diagnostic non-execution remains explicit in the §9 status matrix.
warnings.filterwarnings("ignore")

from src.utils import console_ui, observability, paths
from src.utils.dependency_check import check_dependencies
from src.utils.logging_config import log_phase, setup_logging
from src.utils.run_lock import serialized_artifacts

# --------------------------------------------------------------------------- #
# Project-relative artifact locations (never hardcode absolute paths).        #
#                                                                             #
# Everything the pipeline *writes* lives under a single `artifacts/` tree, so #
# the repository root holds only source (main.py, src/, tests/, docs/) and    #
# the whole generated state can be inspected -- or deleted -- in one place.   #
# `src.utils.paths` is the single source of truth; these names are kept as    #
# module-level aliases so existing references keep working.                   #
# --------------------------------------------------------------------------- #
DATA_PATH = paths.DATA_PATH
TUNING_DIR = paths.TUNING_DIR
MODELS_DIR = paths.MODELS_DIR
REPORTS_DIR = paths.REPORTS_DIR
FIGURES_DIR = paths.FIGURES_DIR
LOGS_DIR = paths.LOGS_DIR

IFOREST_MODEL = paths.IFOREST_MODEL
VAE_MODEL = paths.VAE_MODEL
IFOREST_BEST_PARAMS = paths.IFOREST_BEST_PARAMS
VAE_BEST_PARAMS = paths.VAE_BEST_PARAMS

_VAE_MAX_EPOCHS = 15
_IFOREST_CONTAMINATION = 0.005


def _enforce_model_training_contract(config: "PipelineConfig") -> "PipelineConfig":
    """Normalize fixed training controls after every configuration entry point."""
    config.vae_epochs = max(1, min(int(config.vae_epochs), _VAE_MAX_EPOCHS))
    config.diagnostic_experiment_epoch_cap = max(
        1, min(int(config.diagnostic_experiment_epoch_cap), _VAE_MAX_EPOCHS)
    )
    config.iforest_params["n_estimators"] = 300
    config.iforest_params["contamination"] = _IFOREST_CONTAMINATION
    config.vae_params["kl_anneal_epochs"] = 3
    config.vae_params["early_stopping_patience"] = 3
    _check_ensemble_mode(config)
    if config.champion_dir:
        config.tune, config.reuse_trained = False, True
    return config


def _check_ensemble_mode(config: "PipelineConfig") -> None:
    """Stacking and score fusion are two answers to the same question; refuse both at once."""
    from src.models.fusion import FUSION_RULES

    if config.score_fusion is None:
        config.score_fusion = not config.stack_iforest_into_vae
    if config.stack_iforest_into_vae and config.score_fusion:
        raise ValueError(
            "--stack-iforest-into-vae and --score-fusion are mutually exclusive: stacking feeds the "
            "forest's score into the VAE, fusion combines the two scores. Pick one "
            "(fusion is the default; see docs/score_fusion.md).")
    if config.fusion_rule not in FUSION_RULES:
        raise ValueError(f"--fusion-rule {config.fusion_rule!r} is not one of {FUSION_RULES}")
    _check_lane(config)
    from src.models.fusion import LANE_MAX_SHARE

    if not 0.0 <= float(config.pattern_lane_share) <= LANE_MAX_SHARE:
        raise ValueError(f"fusion.pattern_lane_share={config.pattern_lane_share!r}: expected a share between 0 "
                         f"and {LANE_MAX_SHARE} of the P95 queue (0 = off).")


def _check_lane(config: "PipelineConfig") -> None:
    """The own-history lane reorders the fused queue, so it needs fusion with the own-history member."""
    from src.models.fusion import LANE_MAX_SHARE

    share = float(config.own_history_lane_share)
    if not 0.0 <= share <= LANE_MAX_SHARE:
        raise ValueError(f"fusion.own_history_lane_share={share!r}: expected a share between 0 and "
                         f"{LANE_MAX_SHARE} of the P95 queue (0 = off).")
    if share > 0 and not (config.score_fusion and config.fusion_own_history):
        raise ValueError("fusion.own_history_lane_share > 0 reserves part of the FUSED queue for the "
                         "own-history detector: turn on score fusion and fusion.own_history too.")


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #
@dataclass
class PipelineConfig:
    """Effective configuration for a single pipeline run."""

    n_individuals: int = 2000
    # 16 periods: enough for a 10/2/3/1 chronological split (train/val/test/OOT)
    # and for the 6-period contrast horizon to exist.
    n_periods: int = 16
    seed: int = 42
    # Strategy default: unsupervised. Ground-truth labels are always loaded
    # (Phase 3) when a ground-truth file exists -- ground_truth.parquet is
    # still read for diagnostics either way -- but they only feed the tuning
    # objective and the metrics computed as "supervised" (PR-AUC/ROC-AUC
    # against true labels) when this is explicitly turned on. Auto-detecting
    # "supervised" from label availability (the previous behavior) meant a
    # run's strategy silently depended on whether a ground-truth file
    # happened to be present, not on an explicit choice. Pass --supervised
    # to opt in; still requires n_pos > 0 (see Phase 3), so an explicit
    # request against a label-free dataset degrades to unsupervised with a
    # logged warning rather than raising.
    supervised: bool = False
    # Open a local-only live progress view (127.0.0.1, a background HTTP
    # server, no external network exposure) in the default browser at the
    # start of the run. Never published as a claude.ai Artifact or otherwise
    # -- purely local. See src/reporting/flow_visualization.py::start_live_view.
    live_view: bool = True
    # Live terminal dashboard (progress bar, per-phase timing, run stats,
    # log tail) in place of scrolling log lines. Auto-disables when `rich` is
    # missing or stdout is not a TTY (piped/redirected/CI), so it never
    # corrupts a captured log. See src/utils/console_ui.py.
    console_ui: bool = True
    # Startup check (src/utils/dependency_check.py): requirements.txt packages
    # below their minimum get installed automatically via pip. `--no-auto-install-deps`
    # switches to check-only; `skip_dependency_check` disables the check.
    skip_dependency_check: bool = False
    auto_install_deps: bool = True
    numeric_transform: str = "yeo-johnson"
    # The Isolation Forest's numeric scale (src/preprocessing/iforest_view.py).
    # "untransformed": imputed source values (IF is affine-invariant and splits
    # on gaps, which a Gaussianising transform compresses); "shared": the VAE's
    # `numeric_transform` output, the behaviour before 2026-11-30.
    iforest_numeric_view: str = "untransformed"
    # Ledger 9.8: planted-anomaly re-check of defaults on every run (diagnostic only).
    run_default_check: bool = True
    default_check_plantings: int = 10
    categorical_encoding: str = "onehot"
    # Categories below this fraction of rows collapse into one "infrequent"
    # bucket before encoding (`fit_transform_panel`'s own default, previously
    # only reachable by calling the preprocessing module directly). Raising
    # this shrinks how many one-hot columns a high-cardinality categorical
    # expands into -- without abandoning one-hot's category-identity signal
    # for the VAE the way switching to "frequency"/"ordinal" encoding would
    # -- when the granularity is inflating the VAE's per-feature attribution
    # or score contribution; see CONTEXT.md "VAE feature attribution:
    # categorical granularity".
    rare_min_frequency: float = 0.001
    # Numeric NaN fill. "zero" (default) is statistic-free: nothing is
    # estimated from the data, so it cannot leak across the train/test
    # boundary or shift when the fit window changes. `--no-zero-impute`
    # switches to "median".
    impute_numeric: str = "zero"
    # Within-entity lag/diff/ratio/own-z + seasonality features. Off by default:
    # this pipeline's own real-data usage computes those features in a separate
    # upstream flow, so generating them here would duplicate/conflict with that.
    # Still available for the synthetic-data workflow via --panel-features.
    panel_features: bool = False
    # Panel-feature options (only used when panel_features is on); all set in the
    # `features:` block of configs/pipeline.yaml. `panel_feature_cols` empty = the
    # built-in synthetic column list (R-11: real panels name their own columns).
    panel_feature_cols: tuple = ()
    own_z_method: str = "robust"          # R-10: median/MAD, >= own_z_min_history prior periods
    own_z_min_history: int = 3
    panel_scale_floor_fraction: float = 0.01
    contextual_residual: str = "none"     # "period" | "peer": same-month cross-section residual
    peer_group_column: str = ""
    # Ledger 13.5 (FUS-018): a capped `history_depth` column so the model can tell
    # "no history yet" (neutral fill) from "no change". Off until tested.
    panel_history_depth: bool = False
    tune: bool = True
    # On-demand suite mode: load the already-tuned, already-fitted detectors
    # from `artifacts/models/` instead of tuning/fitting new ones (see
    # `--reuse-trained`, or the combined `--best-params` -- see
    # `config_from_args`, which also folds `--no-suite`/`--best-params` into
    # `run_diagnostic_suite`/`run_sensitivity_analysis` below). `config_from_args`
    # forces `tune=False` whenever this is on -- reuse and tune are mutually
    # exclusive, not independent knobs.
    reuse_trained: bool = False
    # Folder of the approved, frozen model (src/utils/champion.py). Set only by produccion.py:
    # nothing is tuned or fitted, and the panel may carry months the model never saw.
    champion_dir: Optional[str] = None
    # Variable contribution and validation scorecard (complete runs; production monitors instead).
    run_validation_study: bool = True
    iforest_trials: int = 15
    vae_trials: int = 10
    vae_epochs: int = 15
    # Chronological split: trailing test months, and the validation months
    # immediately before them (used for tuning AND threshold calibration).
    n_val_periods: int = 2
    n_test_periods: int = 3
    # Trailing periods reserved AFTER test, exclusively for the OOT business
    # deliverable (Phase 9's Excel export). Kept strictly separate from
    # `test_mask` -- test is the once-touched block model metrics are reported
    # on; OOT is data neither training, tuning, nor test-set reporting has
    # seen, so the "OOT Excel" never describes the same rows as "test".
    # `0` would collapse OOT back onto test (the historical, since-removed
    # behaviour) -- see `src.evaluation.splits.chronological_split`.
    # Explicit business requirement (2026-08-30): the OOT window is the last
    # 3 months, not 1 -- wide enough to see whether an individual is a
    # one-off or a recurring case across the window, which the last-3-months
    # analyst dashboard depends on. `--n-oot-periods` overrides.
    n_oot_periods: int = 3
    # Fields shown below the entity ID in the analyst profile, one row each
    # (`dashboard.identity_columns`). Not model features: folded into
    # `identification_columns` below automatically. A missing column renders
    # "No disponible"; a value that varies across periods shows the latest
    # non-empty one (`analyst_dashboard._identities_for`).
    analyst_identity_columns: tuple = ("puesto",)
    # Columns that only identify/describe a record: never a model feature, never
    # checked by the zero-row filter or sensitivity study. Superset of
    # `analyst_identity_columns` (folded in automatically) -- a column named only
    # here is excluded from modelling but not shown on the dashboard card.
    # See CONTEXT.md "Identification columns".
    identification_columns: tuple = ()
    # Declared panel keys (`data.time_column` / `data.entity_column`). Empty means
    # "infer from name hints"; an ambiguous inference stops the run and names both.
    time_column: str = ""
    entity_column: str = ""
    # Identity-document type column (`data.document_type_column`). Empty = not
    # declared. When set, the column is read as text codes (never a number) and
    # checked against the codebook in src/data/document_type.py.
    document_type_column: str = ""
    # Calendar months the mart owner declared seasonal (`data.seasonal_months`). Only used to say, in
    # drift_report.md, when the OOT window includes one; changes no score.
    seasonal_months: tuple = ()
    # Headline deliverable: everyone at or above this percentile of the OOT
    # score distribution, each row graded p90/p95/p99 so the queue can be
    # triaged. A percentile rather than a fixed headcount because the cut then
    # scales with the portfolio and keeps its distributional meaning.
    # `--top-n N` overrides it with a fixed-size queue instead.
    oot_min_percentile: Optional[float] = 95.0
    analyst_review_percentile: float = 99.0
    top_n: Optional[int] = None
    top_fraction: float = 0.10
    threshold_method: str = "pot"
    threshold_percentile: float = 99.0
    threshold_target_far: float = 1e-3
    # IF -> VAE stacking: append the Isolation Forest's anomaly score to the
    # matrix the VAE trains on. When on, the VAE ships the only queue. OFF by
    # default since 2026-11-30: measured to add nothing over a standardised VAE
    # input and to lose the forest's ranking (docs/score_fusion.md). Kept as an
    # explicit opt-in for comparison with earlier runs.
    stack_iforest_into_vae: bool = False
    # Score-level fusion (default): IF and VAE score separately; each score is
    # mapped to its empirical CDF on the VALIDATION rows and combined with
    # `fusion_rule`; the fused score ships the single queue ("fusion").
    # Mutually exclusive with stacking. None = automatic: on unless stacking
    # was asked for. See src/models/fusion.py.
    score_fusion: Optional[bool] = None
    fusion_rule: str = "cauchy"
    # Ledger 11.10: the own-history detector (src/models/own_history.py) as an
    # optional THIRD fused score. Off by default (project rule: no default
    # switch before the real-data run); the planted-anomaly re-check reports
    # fusion with and without it on every run (decision "fusion_own_history").
    fusion_own_history: bool = False
    # Ledger 21.3: largest robust deviation over single variables (src/models/univariate_tail.py), an
    # optional fused score for wide panels. OFF; the planted re-check reports it on every run.
    fusion_univariate_tail: bool = False
    own_history_scale: str = "log"        # "raw" | "log" (sign(x) * log1p|x|)
    own_history_context: str = "period"   # "none" | "period" (minus the period median)
    # Ledger 13.4: reserve this share of the P95 entity queue for the own-history
    # detector's best entities the fusion did not queue (round 2, F5: local
    # recall 0.05 -> 0.17 at 0.25, collective 0.95 -> 0.88). 0 = off (default).
    # Needs fusion_own_history. The planted re-check reports the queue with and
    # without it on every run (decision "own_history_lane").
    own_history_lane_share: float = 0.0
    # Pattern lane (ledger 17.1), ON by default at 10% by decision of the project owner (2026-12-07): reserve
    # this share of the fused P95 queue for entities that match a *confirmed* pattern in the register and
    # fell below the cut. Inert while the register has no confirmed pattern. 0 = off.
    pattern_lane_share: float = 0.1
    # Review memory (ADR-002): folders of cases the team already discarded/confirmed, applied after
    # selection only (never a model input). A discarded case is in grace for this many months after
    # its review; inside the grace it is "flag"ged (default, owner's proposal pending) or "hide"n.
    review_memory_dir: str = "review_memory"
    review_grace_months: int = 1
    review_in_grace_action: str = "flag"
    # Past alerts (ADR-003): person-months alerted by earlier runs do not come out again.
    past_alerts_enabled: bool = True
    past_alerts_dir: str = "alertas_pasadas"
    # Local agent (ADR-003): re-orders the top 5% before the dashboards; priorities file is the owner's.
    agent_enabled: bool = True
    agent_priorities: str = "agentic/config/prioridades.yaml"
    # Standardise the VAE's one-hot input on the train rows when not stacking.
    # Stacking always did this implicitly (build_stacked_matrix rescales every
    # column); measured to be what made the stacked VAE beat the parallel one.
    vae_standardize_input: bool = True
    # Cross-validate this run's IF+VAE against the vendored, optional
    # IF-VAE Diagnostic Suite (`tools/if_vae_diagnostic_suite`, `pip install
    # -e` required -- not a core dependency) and add the "Diagnóstico
    # cruzado IF-VAE" + "Interpretación y recomendaciones" chapters to the
    # report. ON by default as of 2026-09-05 (explicit request: this is now
    # part of the official run) -- see CONTEXT.md "IF-VAE Diagnostic Suite
    # integration". TRADE-OFF: this requires the vendored package installed
    # and adds real runtime -- most of it from `diagnostic_stability_refits`
    # below, which refits both detectors several times. Pass
    # --no-run-diagnostic-suite to skip it (e.g. on a machine without the
    # package installed). Also forced off by `--no-suite`/`--best-params`
    # (see `config_from_args`), which turn this off together with
    # `run_sensitivity_analysis` as "the suite" in one shot.
    run_diagnostic_suite: bool = True
    # Threshold grid the diagnostic chapter's sensitivity section sweeps.
    # Defaults to this project's own P90/P95/P99 operating points (the same
    # bands `PERCENTILE_BANDS`/the OOT Excel already use), not an arbitrary
    # choice -- so the section runs by default instead of sitting at
    # NOT_REQUESTED. Values are percentile thresholds in (0, 1).
    diagnostic_sensitivity_grid: tuple = (0.90, 0.95, 0.99)
    # Add the entity-aggregated view to the chapter's scope section. ON by
    # default: the aggregation rule (max score per entity across the OOT
    # window) is the same one `true_oot_entity_scores` already applies
    # elsewhere in this pipeline, so showing it here is not a new rule.
    diagnostic_entity_view: bool = True
    # Seed refits for IF/VAE alert-set stability (top-K Jaccard). Each VAE
    # unit is a full retrain -- real cost on large real-data runs. Minimum 2,
    # 0 disables (reports UNAVAILABLE).
    diagnostic_stability_refits: int = 3
    # Column in the raw panel (`df`) used for the diagnostic chapter's §8
    # per-segment breakdown (temporal/segmentación). Default `"segment"`
    # matches this project's own synthetic panel; point it at any other
    # categorical column the real panel carries (e.g. `"region"`,
    # `"product_type"`, `"channel"`) via `--diagnostic-segment-column NAME`,
    # or pass `--diagnostic-segment-column ""` to disable the breakdown
    # even if a column named "segment" happens to exist. A configured name
    # that is not one of `df`'s columns logs a warning and falls back to
    # NOT_APPLICABLE for that run -- never a silent no-op.
    diagnostic_segment_column: Optional[str] = "segment"
    # The single user-editable file (`configs/pipeline.yaml`, or `--config PATH`) that
    # can set the segment column, the analyst identity columns and the diagnostic
    # grids in ONE place. `cli_explicit` = fields given on the command line (never
    # overridden by the file); `config_sources` records where each file-managed value
    # came from (cli / code / file / default) and lands in the run's resolved config.
    # See `src/utils/config_file.py` for the precedence rules.
    config_file: Optional[str] = None
    cli_explicit: tuple = ()
    config_sources: dict = field(default_factory=dict)
    # Auto-install the vendored IF-VAE Diagnostic Suite
    # (`tools/if_vae_diagnostic_suite`) into this environment on first use if
    # it is not already importable, instead of requiring a manual
    # `pip install -e` beforehand. Always installs from THIS repo's own
    # vendored copy, never from an index. `--no-auto-install-suite` disables
    # it (the run then fails Phase 9c with a clear "not installed" reason
    # instead of installing anything).
    diagnostic_auto_install_suite: bool = True
    # §9 "Experimentos diagnósticos" grids. Contamination is cheap (a forest
    # refit is fast) so it runs by default; capacity/beta are VAE refits --
    # a FULL retrain per grid point -- so they default to an empty grid
    # (NOT_REQUESTED) and only run when explicitly configured.
    diagnostic_experiment_contamination_grid: tuple = (0.02, 0.01, 0.005)
    # Section 9 families that used to be NOT_REQUESTED are ACTIVE BY DEFAULT: latent
    # capacity, beta + KL schedule, loss by feature type, feature-family ablation,
    # temporal backtests and window stability (src/evaluation/ifvae_experiments.py).
    # Grids: `None` = automatic points derived from the production detector; `()` =
    # that sweep is switched off; values = explicit points. All of these live in the
    # `experiments:` block of configs/pipeline.yaml. The VAE retrains share ONE
    # budget (`..._vae_fit_budget`, 0 = no retrains), epochs are capped and very large
    # fits subsampled so a default run stays affordable; what was capped is written
    # into each row of the report.
    diagnostic_experiment_capacity_grid: Optional[tuple] = None
    diagnostic_experiment_beta_grid: Optional[tuple] = None
    diagnostic_experiment_kl_grid: Optional[tuple] = None
    diagnostic_experiment_families: tuple = (
        "capacity", "beta_kl", "loss_by_type", "ablation", "backtest", "window_stability")
    # 1 noise control + 5 capacity + 4 beta/KL + 3 ablation + 2 backtest + 1 one-hot control (embedding mode)
    diagnostic_experiment_vae_fit_budget: int = 16
    diagnostic_experiment_epoch_cap: int = 15
    diagnostic_experiment_max_fit_rows: int = 300_000
    diagnostic_backtest_origins: int = 6
    diagnostic_backtest_vae_origins: int = 2
    diagnostic_backtest_min_fit_periods: int = 4
    # Post-training robustness analysis. It reuses the already fitted
    # preprocessor and detectors (never refits) and introduces labels only for
    # post-hoc performance comparison when they exist. Also forced off by
    # `--no-suite`/`--best-params` -- see `run_diagnostic_suite` above.
    run_sensitivity_analysis: bool = True
    sensitivity_max_test_rows: int = 5000
    sensitivity_combination_top_k: int = 6
    sensitivity_random_subsets_per_level: int = 5
    sensitivity_missing_levels: tuple = (0.10, 0.25, 0.50, 0.75, 0.90)
    sensitivity_high_zero_cutoff: float = 0.90
    # Hard, pre-split exclusion (Phase 2): rows where at least this share of
    # input columns are an exact 0 are dropped from `df` itself, before any
    # split, fit, or export -- see the "exact-zero row filter" block above.
    # Distinct from `sensitivity_high_zero_cutoff`, which only studies such
    # rows post-hoc without removing them.
    exact_zero_row_cutoff: float = 0.90
    # -- Reviewed event labels (Phase 8c) ------------------------------------ #
    # data.csv has NO target column. A separate CSV (default folder
    # `data/reviewed_labels/`, or an explicit file via `--labels-path`) gives
    # (entity_id, codmes) rows a reviewed target; it is read only AFTER the
    # detectors are fitted, to evaluate IF/VAE, decide gate 4.5 (how many
    # mature independent positive episodes exist) and, if the gate allows it,
    # run small supervised challengers. No file, an unusable file or a red gate
    # all fall back to the unsupervised IF/VAE run. See
    # `src/evaluation/event_supervision.py`.
    run_event_supervision: bool = True
    labels_path: Optional[str] = None
    labels_dir: str = paths.REVIEWED_LABELS_DIR
    labels_entity_col: Optional[str] = None
    labels_period_col: Optional[str] = None
    labels_target_col: Optional[str] = None
    labels_status_col: Optional[str] = None
    labels_usable_statuses: tuple = ("confirmed", "adjudicated")
    # Rows the file does not mention are UNKNOWN by default ("unreviewed" is never
    # a negative). Turn this on only for a file that is an exhaustive base, and
    # attest the audit, or the gate vetoes it.
    labels_unlisted_as_negative: bool = False
    labels_audit_attested: bool = False
    labels_formal_calc_ok: bool = False
    label_horizon_months: int = 1
    label_confirm_delay_months: int = 0
    label_maturity_buffer_months: int = 0
    label_washout_months: int = 1
    labels_as_of: Optional[str] = None
    review_capacity_k: Optional[int] = None
    hazard_horizon_months: int = 3
    event_challengers: str = "auto"     # off | auto (gate decides) | force
    event_bootstrap_reps: int = 100
    data_path: str = DATA_PATH
    # P95 checkpoint gate (Phase 6c, between the Isolation Forest fit and the
    # VAE layer): percentile of the in-time score distribution above which a
    # row is exported. See CONTEXT.md "Panel features default OFF..." / P95
    # section for why the threshold is fitted on in-time rows only.
    p95_percentile: float = 95.0
    # Second pass: path to a spec (configs/second_pass.example.yaml). Set by
    # second_pass.py, which also redirects every output under
    # artifacts/passes/<run_label>/. None = ordinary first pass.
    second_pass_spec: Optional[str] = None
    # Largest-pattern share of the OOT queue reported as "dominated" (Phase 8d).
    dominance_threshold: float = 0.5
    # Permutation null for the dominance verdict: each permutation re-scores the
    # whole panel once with the fitted models (cost ~ one sensitivity scenario).
    # 0 skips the null; a "dominated" verdict then says it was not tested.
    dominance_null_permutations: int = 3
    # Isolation Forest params. `contamination` here is the single source of
    # truth for BOTH paths: the tuned path passes it explicitly to
    # `tune_iforest` and the untuned fallback constructs the detector with it
    # directly -- before this centralization, `tune_iforest` silently used
    # its own internal default (0.10) whenever `--tune` was on, while the
    # fallback path used this dict's 0.02, so the effective contamination
    # changed depending on --tune/--no-tune with no warning. `max_samples`/
    # `max_features`/`bootstrap` apply to the untuned fallback fit only (the
    # tuned path searches `max_samples`/`max_features` on its own, see
    # docs/models_isolation_forest.md §2b). `n_estimators` is FIXED for both paths
    # (tuning it only inflated the old objective). `max_samples` is an ABSOLUTE
    # row count (rows per tree), never a fraction: the untuned default 4096 is the
    # value the lab found robust on the synthetic panel, but the best size is
    # regime-dependent -- run `--tune` on real data (the paper's 256 is the
    # tuner's reference and is capped to the rows available).
    iforest_params: dict = field(
        default_factory=lambda: {
            "n_estimators": 300, "contamination": 0.005,
            "max_samples": 4096, "max_features": 1.0, "bootstrap": False,
        }
    )
    # Absolute `max_samples` range and `max_features` range of the IF tuner.
    iforest_max_samples_range: tuple = (1024, 32768)
    iforest_max_features_range: tuple = (0.5, 1.0)
    # -- Post-tuning selection (src/models/iforest.py::tune_iforest, "Selection rule") --
    # What it guarantees: the tuner's single-seed "winner" can just be a lucky random
    # forest draw, not a genuinely better configuration. Before deploying it, this step
    # re-evaluates the untuned paper default (max_samples=256) AND the top
    # `iforest_selection_top_k` trials on `iforest_noise_seeds` different seeds each,
    # and only deploys the tuned pick if (a) it is not statistically distinguishable
    # from a cheaper near-tied trial (picks the cheaper one instead) and (b) it beats
    # the untuned default by more than 1 noise standard error -- otherwise the untuned
    # default ships. Without it, a "win" that is really just noise could get deployed.
    # Cost: (min(iforest_selection_top_k, iforest_trials) + 1) * iforest_noise_seeds
    # full Isolation Forest fit+score cycles -- bounded independent of `iforest_trials`,
    # but each cycle still scores the FULL validation set (unlike `max_samples`, which
    # is capped absolute), so it is not free on a large real panel. Lower
    # `iforest_selection_top_k` (down to 1, which keeps the default-margin check but
    # drops the "prefer the cheaper near-tied trial" refinement) or `iforest_noise_seeds`
    # (minimum 2) to bound it further; `--iforest-selection-top-k 0` skips the whole
    # step (deploys the tuner's single-seed winner directly, with none of the guarantees
    # above -- only do this if the extra wall-clock time genuinely cannot be spared).
    iforest_selection_top_k: int = 5
    iforest_noise_seeds: int = 3
    # Model selection against reviewed labels. `auto`: when gate 4.5 authorises labels
    # and the validation months hold >= `tune_min_positive_rows` mature positive rows,
    # the IF tuner maximises average precision against them (the only real signal);
    # otherwise it stays label-free (`tail_separation`). `off` never uses them.
    # An explicit `--supervised` (ground-truth column) has priority over both.
    tune_with_labels: str = "auto"
    tune_min_positive_rows: int = 10
    # Held-out fraction of each Optuna trial's fit set, used by `tune_iforest`
    # for its rank-agreement objective (see docs/models_isolation_forest.md §3).
    iforest_holdout_frac: float = 0.3
    # Trial-level early stopping for both Optuna studies (src/models/_tuning_stop.py,
    # distinct from the VAE's own *per-epoch* stopping in `vae_params` below).
    # `patience=None` disables it; defaults mirror tune_iforest/tune_vae's own
    # function defaults, so leaving these alone changes nothing.
    iforest_tuning_early_stopping: dict = field(
        default_factory=lambda: {"patience": 10, "min_delta": 0.005, "min_trials": 10}
    )
    vae_tuning_early_stopping: dict = field(
        default_factory=lambda: {"patience": 10, "min_delta": 0.005, "min_trials": 10}
    )
    # -- How the VAE sees categorical variables (src/models/mixed_vae.py) ---------------
    # `onehot`: the original MLP VAE over the one-hot matrix (kept as the migration path and
    # as the control of the A/B comparison). `embedding`: continuous + binary + ONE integer index
    # per categorical variable (explicit MISSING / UNKNOWN tokens), a learned embedding per variable
    # and one softmax head per variable, so each original variable yields exactly one
    # reconstruction contribution. The IF is unaffected. Edit these in `vae:` of configs/pipeline.yaml.
    vae_categorical_representation: str = "onehot"
    vae_embedding_dimension_strategy: str = "auto"
    vae_embedding_dimension: Optional[int] = None
    vae_embedding_min_dimension: int = 2
    vae_embedding_max_dimension: int = 32
    vae_numeric_loss: str = "huber"
    vae_boolean_loss: str = "binary_cross_entropy"
    vae_categorical_loss: str = "cross_entropy"
    vae_aggregate_by_original_feature: bool = True
    vae_weight_numeric: float = 1.0
    vae_weight_boolean: float = 1.0
    vae_weight_categorical: float = 1.0
    vae_unknown_category_policy: str = "explicit_token"
    vae_missing_category_policy: str = "explicit_token"
    # VAE architecture/training params for the untuned fallback fit (the tuned
    # path searches its own values for most of these -- see
    # docs/models_vae.md §2b). Defaults mirror VAEDetector's own class
    # defaults (src/models/vae.py:315) exactly, so leaving these alone
    # changes nothing; edit here, not in vae.py, to change a pipeline run.
    vae_params: dict = field(
        default_factory=lambda: {
            "latent_dim": 8, "hidden_dim": 64, "n_layers": 2, "dropout": 0.0,
            "beta": 1.0, "lr": 1e-3, "optimizer": "adam", "batch_size": 256,
            "weight_decay": 0.0, "activation": "relu", "kl_anneal_epochs": 3,
            "early_stopping_patience": 3,
        }
    )

    def __post_init__(self) -> None:
        _enforce_model_training_contract(self)

    @property
    def deliverable_models(self) -> tuple:
        """Detectors that get a risk-ranked Excel.

        Fusion (default): one queue from the fused score.
        Stacked: only the VAE, since it already carries the forest's score.
        Parallel: both, because they rank genuinely different people.
        """
        if self.stack_iforest_into_vae:
            return ("vae",)
        return ("fusion",) if self.score_fusion else ("iforest", "vae")


# --------------------------------------------------------------------------- #
# Small helpers                                                               #
# --------------------------------------------------------------------------- #
def _ensure_dirs() -> None:
    for d in (
        os.path.dirname(DATA_PATH),
        TUNING_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        LOGS_DIR,
    ):
        if d:
            os.makedirs(d, exist_ok=True)


def _read_best_params(path: str) -> dict:
    """Read the ``best_params`` block from a tuning YAML (empty dict on failure)."""
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return data.get("best_params", {}) or {}
    except Exception:
        return {}


def _panel_feature_kwargs(config: "PipelineConfig") -> dict:
    """The panel-feature arguments of ``fit_transform_panel``, one place for every caller."""
    return {
        "add_panel_features": config.panel_features,
        "panel_feature_cols": tuple(config.panel_feature_cols) or None,
        "own_z_method": config.own_z_method,
        "own_z_min_history": config.own_z_min_history,
        "scale_floor_fraction": config.panel_scale_floor_fraction,
        "contextual_residual": config.contextual_residual,
        "peer_group_col": config.peer_group_column or None,
        "history_depth": config.panel_history_depth,
    }


def _panel_feature_record(config: "PipelineConfig") -> Optional[dict]:
    """The panel-feature options for run metadata; ``None`` when panel features are off."""
    return _panel_feature_kwargs(config) if config.panel_features else None


def _event_supervision_config(config: "PipelineConfig"):
    """Build the Phase 5b / 8c :class:`EventSupervisionConfig` from the pipeline config."""
    from src.evaluation.event_labels import LabelSpec
    from src.evaluation.event_supervision import EventSupervisionConfig
    from src.models.event_challenger import ChallengerConfig

    return EventSupervisionConfig(
        labels_path=config.labels_path,
        labels_dir=config.labels_dir,
        spec=LabelSpec(
            entity_col=config.labels_entity_col,
            period_col=config.labels_period_col,
            target_col=config.labels_target_col,
            status_col=config.labels_status_col,
            usable_statuses=tuple(s.lower() for s in config.labels_usable_statuses),
            unlisted_as_negative=config.labels_unlisted_as_negative,
            horizon_months=config.label_horizon_months,
            confirm_delay_months=config.label_confirm_delay_months,
            maturity_buffer_months=config.label_maturity_buffer_months,
            washout_months=config.label_washout_months,
            as_of=config.labels_as_of,
        ),
        challenger=ChallengerConfig(
            hazard_horizon_months=config.hazard_horizon_months,
            review_capacity_k=config.review_capacity_k,
            n_boot=config.event_bootstrap_reps, seed=config.seed,
        ),
        challenger_mode=config.event_challengers,
        formal_calculation_ok=config.labels_formal_calc_ok,
        unlisted_attested=config.labels_audit_attested,
        out_dir=REPORTS_DIR,
    )


#: Real-data alternate names for the §8 grouping column, tried (in order, exact
#: case-insensitive match -- never a substring: a segment name is specific enough that
#: substring matching would risk a false positive) only when `diagnostic_segment_column`
#: is still at its built-in default and that default is not a column of this panel. An
#: *explicit* request (file/CLI/code) never falls back here -- it is validated as given.
_SEGMENT_NAME_FALLBACKS: tuple = ("despuestocolaboradoragrupado",)


def _validate_segment_column(config: "PipelineConfig", df, logger) -> None:
    """Fail EARLY (before any fitting) when a segment the user asked for is missing.

    A segment given by the user (config file / CLI / code) that is not a column of
    the panel used to degrade to a one-line warning and an unexplained NOT_APPLICABLE
    section at the very end of the run. Now an *explicit* request that cannot be met
    stops the run up front, naming the column asked for, the closest match ignoring
    case/whitespace and every available column; only the built-in default degrades
    (warning + observability incident) -- but first tries `_SEGMENT_NAME_FALLBACKS`,
    this project's own real-data name(s) for the same grouping.
    """
    import difflib

    name = (config.diagnostic_segment_column or "").strip()
    if not name or name in df.columns:
        return
    source = config.config_sources.get("diagnostic_segment_column", "default")
    if source == "default":
        norm_cols = {str(c).strip().lower(): c for c in df.columns}
        for candidate in _SEGMENT_NAME_FALLBACKS:
            hit = norm_cols.get(candidate.strip().lower())
            if hit:
                logger.info(
                    "diagnostic.segment_column default %r is not in this panel; using "
                    "%r instead (known alternate name for the same §8 grouping).",
                    name, hit,
                )
                observability.check(
                    name="config.segment_column_present", category="data",
                    definition="The configured segment column (or a known alternate "
                               "name for it) exists in the panel.",
                    expected=f"{name!r} or an alternate name in panel columns",
                    severity="warning", passed=True,
                    observed={"requested": name, "resolved": hit, "source": source},
                    evidence="configs/pipeline.yaml",
                )
                config.diagnostic_segment_column = hit
                return
    norm = {str(c).strip().lower(): c for c in df.columns}
    close = norm.get(name.lower()) or next(
        iter(difflib.get_close_matches(name, [str(c) for c in df.columns], 1, 0.6)), None)
    msg = (f"La columna de segmento {name!r} no existe en el panel. "
           + (f"¿Quisiste decir {close!r}? " if close else "")
           + f"Columnas disponibles: {', '.join(map(str, df.columns))}. "
           "Corrígela en configs/pipeline.yaml (diagnostic.segment_column) o usa '' para desactivar.")
    source = config.config_sources.get("diagnostic_segment_column", "default")
    explicit = source != "default"
    observability.check(
        name="config.segment_column_present", category="data",
        definition="The configured segment column exists in the panel.",
        expected=f"{name!r} in panel columns", severity="critical" if explicit else "warning",
        passed=False, observed={"requested": name, "closest": close, "source": source},
        evidence="configs/pipeline.yaml",
    )
    if explicit:
        raise ValueError(msg)
    logger.warning("%s La sección 8 por segmento quedará NOT_APPLICABLE.", msg)


def _apply_document_type(config: "PipelineConfig", df, schema, logger) -> Optional[dict]:
    """Read the declared document-type column as text codes and report its groups.

    A declared column missing from a real panel stops the run (like the segment
    column): a silent no-op would let the codes reach the model as numbers in a
    later panel. The synthetic panel has no such column, so there it is skipped
    with a warning (the shipped config declares the mart's column). Codes outside the codebook are a warning plus a health check.
    """
    name = (config.document_type_column or "").strip()
    if not name:
        return None
    if name not in df.columns:
        if getattr(schema, "is_synthetic", False):
            # The synthetic panel has no document column; the real mart does (ledger 12.3).
            logger.warning("Tipo de documento: %r no está en el panel sintético; se omite en esta corrida.", name)
            return None
        raise ValueError(f"data.document_type_column {name!r} no existe en el panel. "
                         f"Columnas disponibles: {', '.join(map(str, df.columns))}.")
    from src.data.document_type import normalise_document_type, summarise_document_types

    df[name] = normalise_document_type(df[name])
    summary = summarise_document_types(df, name, schema.entity_col).as_dict()
    observability.check(
        name="data.document_type_codes_known", category="data",
        definition="Every value of the document-type column is a code of the approved codebook "
                   "(1-6 documents, 7/L fictitious IDs, a/b guardian or representative IDs).",
        expected="no unknown codes", severity="warning", passed=not summary["unknown_codes"],
        observed=summary, evidence="src/data/document_type.py (codebook)",
    )
    logger.info("Tipo de documento (%s): filas por grupo %s; entidades por grupo %s.",
                name, summary["rows_by_group"], summary["entities_by_group"])
    if summary["unknown_codes"]:
        logger.warning("Tipo de documento: códigos fuera del diccionario %s.", summary["unknown_codes"])
    return summary


def _resolve_identification_columns(config: "PipelineConfig", df, logger, *, synthetic: bool = False) -> tuple:
    """The columns no modelling phase may see: ``identification_columns`` plus every
    field in ``analyst_identity_columns`` (folded in automatically -- an identity
    column is by definition "for identification, not for the model", so none of them
    needs to be listed twice). A configured name absent from this panel only warns:
    unlike the segment column, nothing downstream breaks if it is a no-op here, and
    the same config file is meant to run against panels that do not all carry the
    same optional columns. On a generated (synthetic) panel the real-data identity
    fields cannot exist, so the check records them but does not fail the run.
    """
    requested = tuple(dict.fromkeys(  # de-dup, keep order
        [c for c in config.identification_columns if c]
        + [c for c in config.analyst_identity_columns if c]
    ))
    missing = [c for c in requested if c not in df.columns]
    if missing:
        logger.warning(
            "identification_columns/dashboard.identity_columns %s not in this panel; "
            "ignored (no effect on feature building). Available columns: %s.",
            missing, ", ".join(map(str, df.columns)),
        )
    resolved = tuple(c for c in requested if c in df.columns)
    _record_identification_check(requested, resolved, missing, synthetic)
    return resolved


def _record_identification_check(requested, resolved, missing, synthetic: bool) -> None:
    """Health check for configured identity fields; a generated panel cannot carry them."""
    observability.check(
        name="config.identification_columns_present", category="data",
        definition="Every configured identification column exists in the panel and is "
                   "excluded from every modelling phase (features, VAE categorical "
                   "sources, exact-zero-row filter, transform diagnostics, sensitivity).",
        expected="requested ⊆ panel columns (not applicable to a synthetic panel)",
        severity="warning", passed=not missing or synthetic,
        observed={"requested": list(requested), "resolved": list(resolved), "missing": missing,
                  "synthetic_panel": synthetic},
        evidence="configs/pipeline.yaml (data.identification_columns, dashboard.identity_columns)",
    )


def _existing_identity_columns(identity_columns: tuple, resolved_identification_columns: tuple) -> tuple:
    """Dashboard display fields trimmed to those that survived
    ``_resolve_identification_columns`` (i.e. actually exist in this panel), order
    preserved. A configured field absent from the real panel must never reach
    ``build_analyst_dashboard`` -- the warning for it was already logged by
    ``_resolve_identification_columns`` above, so this only drops it, it does not
    warn a second time.
    """
    return tuple(c for c in identity_columns if c in resolved_identification_columns)


def _mixed_vae_config(config: "PipelineConfig"):
    """The embedding / loss / token settings of the mixed-type VAE (validated on construction)."""
    from src.models.mixed_vae import MixedVAEConfig

    return MixedVAEConfig(
        embedding_dimension_strategy=config.vae_embedding_dimension_strategy,
        embedding_dimension=config.vae_embedding_dimension,
        embedding_min_dimension=config.vae_embedding_min_dimension,
        embedding_max_dimension=config.vae_embedding_max_dimension,
        numeric_loss=config.vae_numeric_loss, boolean_loss=config.vae_boolean_loss,
        categorical_loss=config.vae_categorical_loss,
        aggregate_by_original_feature=config.vae_aggregate_by_original_feature,
        weight_numeric=config.vae_weight_numeric, weight_boolean=config.vae_weight_boolean,
        weight_categorical=config.vae_weight_categorical,
        unknown_category_policy=config.vae_unknown_category_policy,
        missing_category_policy=config.vae_missing_category_policy,
    )


def _champion_inputs(champion, df, schema, iforest_path, vae_path, logger) -> tuple:
    """Model files to load and the panel columns the champion ignores; unchanged paths without a champion."""
    if champion is None:
        return iforest_path, vae_path, []
    ignored = champion.check_panel(df, bool(schema.is_synthetic))
    logger.info("Modelo aprobado %s (%s): no se ajusta ni se busca nada en esta corrida.",
                champion.manifest["run_id"], champion.directory)
    return champion.path("iforest"), champion.path("vae"), ignored


def _preprocess(config, df, schema, train_mask, champion) -> tuple:
    """``(X, keys, feature_names, preprocessor)``: fitted on the train rows, or the champion's frozen one."""
    if champion is not None:
        return champion.transform(df, schema)
    from src.preprocessing import fit_transform_panel

    return fit_transform_panel(
        df, schema, fit_mask=train_mask, numeric_transform=config.numeric_transform,
        categorical_encoding=config.categorical_encoding, rare_min_frequency=config.rare_min_frequency,
        impute_numeric=config.impute_numeric, random_state=config.seed, return_pipeline=True,
        **_panel_feature_kwargs(config))


def _validate_reuse(config, champion, path, fingerprint, models) -> None:
    """``--reuse-trained`` needs the exact training matrix; a champion was already verified on load."""
    from src.utils.reuse_contract import validate_if_reusing

    validate_if_reusing(config.reuse_trained and champion is None, path, fingerprint, models)


def _fitted_extras(models: dict) -> dict:
    """The optional fused detectors this run fitted (own history, univariate tail)."""
    members = models["fusion"][0].detectors if "fusion" in models else {}
    return {n: d for n, d in members.items() if n not in ("iforest", "vae")}


def _save_champion_candidate(config, schema, df, model_dir, logger, **fitted) -> None:
    """Leave the fitted state next to the detectors so a person can promote this run (produccion.py)."""
    if config.reuse_trained:
        return
    from src.data.loader import key_columns
    from src.evaluation.pattern_dominance import _numeric_columns
    from src.utils.champion import save_candidate

    keys = key_columns(schema)
    path = save_candidate(model_dir, config=config, df=df, synthetic=bool(schema.is_synthetic),
                          model_columns=[c for c in df.columns if c not in keys], key_columns=sorted(keys),
                          numeric_columns=_numeric_columns(df, schema), time_col=schema.time_col or "period", **fitted)
    logger.info("Candidato a producción guardado en %s. Para aprobarlo: python produccion.py --promover.", path)


def _champion_monitor_phase(champion, config, df, schema, oot_mask, models, ignored, run_id, logger) -> None:
    """Production runs only: ``champion_monitor.{json,md}``, one row per signal with its action."""
    if champion is None:
        return
    from src.evaluation import champion_monitor
    from src.evaluation.drift_monitor import seasonal_overlap

    params = models["fusion"][2] if "fusion" in models else {}
    time_col = schema.time_col or "period"
    result = champion_monitor.monitor(
        champion, df, oot_mask, df[time_col].max(), params.get("oot_exceedance_verdict", {}), ignored,
        seasonal_overlap(df.loc[oot_mask, time_col].unique(), config.seasonal_months))
    out = champion_monitor.write(result, run_id, REPORTS_DIR)
    log = logger.info if result["status"] == "verde" else logger.warning
    log("Monitoreo del modelo aprobado: %s. Señales y acciones en %s", result["status"], out["md"])


def _variable_contribution(config, models, in_mask, oot_mask, entities, event_prepared, logger) -> Optional[dict]:
    """``variable_contribution.{csv,json,md}`` on the matrix the shipped forest saw; None when it fails."""
    from src.evaluation import variable_contribution as vc

    _, _, params, X_if, names = models["iforest"]
    labels, _ = _review_labels(event_prepared)
    try:
        result = vc.study(X_if, names, in_mask, oot_mask, entities, random_state=config.seed,
                          labels=None if labels is None else np.where(labels.usable, labels.target, np.nan),
                          params={k: params[k] for k in ("max_samples", "max_features") if k in params})
        logger.info("Contribución de variables: %s", vc.write(result, REPORTS_DIR)["md"])
    except Exception as exc:  # noqa: BLE001 - the scorecard then shows this control as not measured
        logger.warning("Variable contribution failed (%s: %s).", type(exc).__name__, exc)
        return None
    return {**{k: v for k, v in result.items() if k != "table"}, "rows": result["table"].to_dict("records")}


def _validation_scorecard_phase(config, models, keys, schema, masks, results, run_id, logger) -> Optional[dict]:
    """Every validation control of this run in one table; ``produccion.py --promover`` reads it."""
    if not config.run_validation_study:
        return None
    from src.evaluation import validation_scorecard as card

    entities = keys[schema.entity_col or "entity_id"].to_numpy()
    oot = np.asarray(masks["oot"], dtype=bool)
    labels, note = _review_labels(results["event_prepared"])
    shipped = models[config.deliverable_models[-1]]
    fused = _shipped_fusion_rule(config)
    evidence = {
        "default_check": results["default_check"], "arm": f"fusion_{fused}" if fused else "vae",
        "stability": (results["diagnostic_suite"] or {}).get("stability"), "oot_entities": entities[oot], "latent": results["latent"],
        "months": card.monthly_alert_rate(shipped[1], keys[schema.time_col or "period"].to_numpy(), masks["val"],
                                          oot | np.asarray(masks["test"], dtype=bool)),
        "variables": _variable_contribution(config, models, masks["in"], oot, entities,
                                            results["event_prepared"], logger),
        "labels_authorised": labels is not None, "labels_note": note,
    }
    result = card.build(run_id, bool(schema.is_synthetic), evidence)
    logger.info("Tablero de validación: %s. %s", result["status"], card.write(result, REPORTS_DIR)["md"])
    return result


def _standardise_vae_input(config, X_vae, train_mask, vae_layout, logger, champion=None):
    """Train-fitted StandardScaler on the one-hot VAE input when it is not stacked.

    ``build_stacked_matrix`` rescales every column of the stacked matrix on the
    train rows, so the stacked VAE always trained on standardised inputs. The
    parallel VAE did not, and lost most of its accuracy for that reason alone
    (``tools/score_fusion_benchmark.py``: recall of all anomaly types at P95
    0.049 raw vs 0.116 standardised). Returns ``(X_vae, scaler_or_None)``.
    Trade-off, stated: one-hot columns are rescaled too, so a rare category
    weighs more in the reconstruction error -- exactly what the stacked default
    did, kept for parity; the embedding view is left untouched.
    """
    if config.stack_iforest_into_vae or not config.vae_standardize_input or vae_layout is not None:
        return X_vae, None
    from sklearn.preprocessing import StandardScaler

    import scipy.sparse as sparse_mod

    sparse = sparse_mod.issparse(X_vae)
    scaler = (StandardScaler(with_mean=not sparse).fit(X_vae[np.asarray(train_mask, dtype=bool)])
              if champion is None else champion.vae_input_scaler)
    out = scaler.transform(X_vae)
    logger.info("VAE input standardised on %d train rows (%d columns).", int(np.sum(train_mask)), out.shape[1])
    return (out if sparse else np.asarray(out, dtype=np.float32)), scaler


def _explain_detector_rows(name, detector, scores, X_model, names_model, row_mask, df):
    """Per-row top-5 variables from one detector (``name`` in iforest / vae)."""
    if name == "iforest":
        from src.interpretability import explain_rows_iforest

        # Explain highest-score-first (see `_oot_rows_by_score_desc`): a budget
        # cut-off then drops the least anomalous rows, not an arbitrary
        # panel-order prefix unrelated to who actually gets reviewed.
        assign_idx = _oot_rows_by_score_desc(row_mask, scores)
        with log_phase("interpretability.explain_rows_iforest"):
            return assign_idx, explain_rows_iforest(detector, X_model[assign_idx], feature_names=names_model)
    from src.interpretability import explain_rows_vae

    from src.preprocessing.pipeline import CATEGORICAL_DTYPES

    categorical_columns = df.select_dtypes(include=list(CATEGORICAL_DTYPES)).columns.tolist()
    # No budget/truncation risk for the VAE path (always exactly computable --
    # see `explain_rows_vae`'s docstring), so panel order is fine as-is here.
    assign_idx = np.flatnonzero(row_mask)
    with log_phase("interpretability.explain_rows_vae"):
        return assign_idx, explain_rows_vae(detector, X_model[row_mask], feature_names=names_model,
                                            categorical_columns=categorical_columns)


def _explain_oot_rows(name, detector, scores, X_model, names_model, oot_row_mask, df):
    """``(row positions, top-5 strings)`` for the OOT rows of one deliverable.

    The fused queue has no attribution of its own; each row is explained by
    the detector that drove it (larger calibrated tail probability), so the
    analyst reads the reason that actually put the row in the queue.
    """
    if name != "fusion":
        return _explain_detector_rows(name, detector, scores, X_model, names_model, oot_row_mask, df)
    driver = detector.driver()
    idx_parts, text_parts = [], []
    for extra in ("own_history", "univariate_tail"):   # ledgers 11.10, 21.3: rows an optional score queued
        own = np.asarray(oot_row_mask, dtype=bool) & (driver == extra)
        if own.any():
            idx_parts.append(np.flatnonzero(own))
            text_parts.extend(detector.detectors[extra].explain(detector.matrices[extra], own))
    for model in ("iforest", "vae"):
        rows = np.asarray(oot_row_mask, dtype=bool) & (driver == model)
        if rows.any():
            idx, text = _explain_detector_rows(
                model, detector.detectors[model], detector.surprisals[model],
                detector.matrices[model], detector.feature_names[model], rows, df,
            )
            idx_parts.append(np.asarray(idx))
            text_parts.extend(list(text))
    return (np.concatenate(idx_parts) if idx_parts else np.array([], dtype=int)), text_parts


def _architecture_label(config) -> str:
    """How the two detectors relate, in the report's words."""
    if config.stack_iforest_into_vae:
        return "Apilado"
    return "Paralelo con fusión de puntajes" if config.score_fusion else "Paralelo"


def _no_deliverable_reason(config) -> str:
    """Why a detector ships no Excel of its own, for the Phase 9 log line."""
    if config.stack_iforest_into_vae:
        return "the VAE trains on the stacked matrix, so its queue already reflects this detector's score."
    return "score fusion ships one combined queue (oot_p95_fusion.xlsx) that ranks by both detectors."


def _agent_score_maps(chart_data: dict) -> dict:
    """Per-entity OOT max score per model for the agent package.

    Includes ``fusion`` when the run shipped a fused queue, so every individual
    in ``oot_p95_fusion.xlsx`` is also a triage candidate (about a quarter of
    the fused P95 is in neither detector's own P95 with the mean rule).
    """
    return {name: chart_data["models"][name]["true_oot_entity_scores"]
            for name in ("iforest", "vae", "fusion") if name in chart_data["models"]}


def _vae_input_kind(config) -> str:
    """For the agent manifest: did the VAE carry the forest's score? Drives its dashboard label."""
    return "stacked" if config.stack_iforest_into_vae else "standalone"


def _agent_score_records(keys, models: dict) -> dict:
    return {name: keys.assign(anomaly_score=models[name][1])
            for name in ("iforest", "vae", "fusion") if name in models}


def _input_scaler_context(scaler) -> dict:
    """Sensitivity context entry so perturbed rows reach the VAE on the scale it was trained on."""
    return {} if scaler is None else {"input_scaler": scaler}


def _detector_models(models: dict) -> dict:
    """The real detectors only: the fused entry has no SHAP, latent space or refit of its own."""
    return {name: spec for name, spec in models.items() if name in ("iforest", "vae")}


def _fusion_drift_alarm(scorer, oot_mask, logger, design_effect: float = 1.0, verdicts_out: dict | None = None) -> dict:
    """Per-detector OOT tail exceedance; WARNING when it is materially and significantly off 5%.

    ``high``: the detector calls far more of OOT extreme than validation (scale
    shift, new category) -- the fused queue is then ranked by the other detector
    and 'driver' attributions to this one are unreliable. ``low``: its OOT scores
    collapsed toward the bulk (broken or constant feature) and it has stopped
    contributing. Rule and false-alarm rate: ``src/evaluation/exceedance_alarm.py``
    (replaces the fixed 15% cut, audit STAT-004). ``design_effect`` is the number
    of OOT rows per entity (their rows are correlated).
    """
    from src.evaluation.exceedance_alarm import exceedance_verdict
    from src.models.fusion import tail_exceedance

    shares = tail_exceedance(scorer.surprisals, oot_mask, 0.95)
    n_rows = int(np.sum(oot_mask))
    for name, share in shares.items():
        verdict = exceedance_verdict(share, n_rows, 0.95, design_effect=design_effect)
        if verdicts_out is not None:
            verdicts_out[name] = verdict.as_dict()
        if verdict.status in ("high", "low"):
            logger.warning(
                "[fusion] %s puts %.1f%% of OOT rows above its own validation P95 (expected 5%%; 99.8%% interval "
                "%.1f-%.1f%%, %d effective rows): drift %s. %s Check new categories, scale shifts or broken "
                "features in OOT and retrain/recalibrate before trusting this queue.", name, 100 * share,
                100 * verdict.ci_low, 100 * verdict.ci_high, verdict.n_effective, verdict.status,
                _DRIFT_CONSEQUENCE[verdict.status].format(name=name),
            )
    return shares


_DRIFT_CONSEQUENCE = {
    "high": "Its tail saturated, so the fused queue is ranked mostly by the other detector and per-row "
            "'driver' attributions to {name} are unreliable.",
    "low": "Its OOT scores collapsed toward the bulk, so {name} has stopped contributing to the fused queue.",
}


def _own_history_detector(config, df, schema, train_mask):
    """The own-history detector of ledger 11.10, fitted on train rows (scale floor only)."""
    from src.data.loader import key_columns
    from src.models.own_history import OwnHistoryDetector
    from src.preprocessing.pipeline import _DEFAULT_PANEL_FEATURE_COLS

    # features.panel_columns, else the built-in list if this panel has it, else every
    # numeric non-key column (a real panel with unconfigured columns still gets a score).
    numeric = [c for c in df.select_dtypes("number").columns if c not in key_columns(schema)]
    columns = (list(config.panel_feature_cols) or [c for c in _DEFAULT_PANEL_FEATURE_COLS if c in numeric]
               or numeric)
    return OwnHistoryDetector(schema.entity_col, schema.time_col, columns=columns,
                              scale=config.own_history_scale, context=config.own_history_context,
                              min_history=config.own_z_min_history,
                              floor_fraction=config.panel_scale_floor_fraction).fit(df, train_mask)


def _optional_members(config, df, schema, X_if, names_if, train_mask, logger, champion) -> dict:
    """The fused scores beyond IF + VAE that the configuration asks for; frozen ones in production."""
    frozen = {} if champion is None else champion.state["extra_detectors"]
    return {**_own_history_member(config, df, schema, train_mask, logger, frozen.get("own_history")),
            **_univariate_tail_member(config, X_if, names_if, train_mask, frozen.get("univariate_tail"))}


def _univariate_tail_member(config, X_if, names_if, train_mask, frozen=None) -> dict:
    """``{"univariate_tail": (...)}`` when configured (ledger 21.3), else ``{}``."""
    if not (config.score_fusion and config.fusion_univariate_tail):
        return {}
    from src.models.univariate_tail import UnivariateTailDetector

    det = frozen or UnivariateTailDetector(names_if).fit(X_if[np.asarray(train_mask, dtype=bool)])
    return {"univariate_tail": (det, det.score_samples(X_if), det.params(), X_if, names_if)}


def _own_history_member(config, df, schema, train_mask, logger, frozen=None) -> dict:
    """``{"own_history": (detector, scores, params, frame, columns)}`` when configured, else ``{}``.

    Ledger 11.10: a third fused score, off by default. A failure is blocking for
    the same reason as the fusion itself: the user asked for this queue.
    """
    if not (config.score_fusion and config.fusion_own_history):
        return {}
    with log_phase("Phase 7b: own-history detector (third fused score)"):
        det = frozen or _own_history_detector(config, df, schema, train_mask)
        scores = det.score_samples(df)
        logger.info("Own-history detector on %d columns (%s scale, context=%s): %.1f%% of rows have history",
                    len(det.columns_), det.scale, det.context, 100.0 * float(np.mean(scores > 0)))
    return {"own_history": (det, scores, det.params(), df.reset_index(drop=True), list(det.columns_))}


def _fusion_entry(config, models: dict, val_mask, logger, oot_mask=None, extra_members=None) -> dict:
    """``{"fusion": (FusedScorer, fused_scores, params, X_if, names_if)}``, or ``{}`` when fusion is off.

    Each model's score is mapped to its empirical CDF on the validation rows
    (the block thresholds are already calibrated on) and combined with
    ``config.fusion_rule``. A failure here is blocking: in fusion mode the
    fused queue IS the deliverable, so shipping without it would be silent.
    """
    if not config.score_fusion:
        return {}
    import pandas as pd

    from src.models.fusion import fuse_detectors

    members = {**{n: models[n] for n in ("iforest", "vae")}, **(extra_members or {})}
    with log_phase("Phase 7b: score fusion"):
        fused, scorer = fuse_detectors(
            config.fusion_rule, {n: m[1] for n, m in members.items()}, val_mask,
            detectors={n: m[0] for n, m in members.items()},
            matrices={n: m[3] for n, m in members.items()},
            feature_names={n: m[4] for n, m in members.items()},
        )
        drivers = pd.Series(scorer.driver()).value_counts(normalize=True).round(3).to_dict()
        logger.info("Score fusion (%s, calibrated on %d validation rows): rows driven by %s",
                    config.fusion_rule, int(np.sum(val_mask)), drivers)
        params = {**scorer.params(), "driver_share_all_rows": drivers}
        if oot_mask is not None:
            verdicts: dict = {}
            params["oot_share_above_val_p95"] = _fusion_drift_alarm(
                scorer, oot_mask, logger, design_effect=max(1, int(config.n_oot_periods)), verdicts_out=verdicts)
            params["oot_exceedance_verdict"] = verdicts
    return {"fusion": (scorer, fused, params, models["iforest"][3], models["iforest"][4])}


def _apply_own_history_lane(config, models: dict, df, schema, oot_mask, logger) -> None:
    """Ledger 13.4: reserve part of the fused OOT queue for the own-history detector (off by default).

    Rewrites the shipped fused score on OOT rows only (see
    ``src.models.fusion.own_history_lane``) and records the picks in the fusion
    params. The pattern-dominance null and the fusion-rule review still read
    the plain fused score: they test the fusion, not the queue policy.
    """
    share = float(getattr(config, "own_history_lane_share", 0.0) or 0.0)
    if share <= 0 or "fusion" not in models:
        return
    from src.models.fusion import own_history_lane

    scorer, fused, params, X_if, names_if = models["fusion"]
    # The raw score, not its surprisal: 0 means "abstained" and must stay 0.
    own = scorer.detectors["own_history"].score_samples(scorer.matrices["own_history"])
    entities = df[schema.entity_col].to_numpy()
    lifted, picked = own_history_lane(fused, own, entities, np.asarray(oot_mask, dtype=bool), share)
    params = {**params, "own_history_lane": {
        "share": share, "n_reserved_entities": int(len(picked)),
        "entities": [str(e) for e in entities[picked]],
        "evidence": "docs/panel_features.md, F5 (seeds 701-720)"}}
    logger.info("[fusion] own-history lane: %d of the OOT P95 queue's places reserved (share %.2f).",
                len(picked), share)
    models["fusion"] = (scorer, lifted, params, X_if, names_if)


def _apply_pattern_lane(config, models: dict, df, schema, train_mask, oot_mask, logger) -> None:
    """Ledger 17.1: reserve part of the fused OOT queue for entities carrying a confirmed pattern.

    Same mechanism as the own-history lane (``own_history_lane``), with the lane score taken from the register
    (``pattern_lane_scores``). Inert without a confirmed pattern; never raises, because a damaged register must
    not stop a run. Pattern entities the queue already holds consume none of the reserved places.
    """
    share = float(getattr(config, "pattern_lane_share", 0.0) or 0.0)
    if share <= 0 or "fusion" not in models:
        return
    try:
        from src.evaluation.pattern_dominance import _numeric_columns
        from src.evaluation.pattern_registry import current_patterns, pattern_lane_scores, read_registry
        from src.models.fusion import own_history_lane

        patterns = current_patterns(read_registry(paths.PATTERN_REGISTRY_PATH))
        lane = pattern_lane_scores(df, _numeric_columns(df, schema), train_mask, oot_mask, patterns)
        if not np.any(lane > 0):
            return
        scorer, fused, params, X_if, names_if = models["fusion"]
        entities = df[schema.entity_col].to_numpy()
        lifted, picked = own_history_lane(fused, lane, entities, np.asarray(oot_mask, dtype=bool), share)
        params = {**params, "pattern_lane": {"share": share, "n_reserved_entities": int(len(picked)),
                                             "entities": [str(e) for e in entities[picked]]}}
        logger.info("[fusion] pattern lane: %d of the OOT P95 queue's places went to confirmed-pattern "
                    "entities the fusion had left out (share %.2f).", len(picked), share)
        models["fusion"] = (scorer, lifted, params, X_if, names_if)
    except Exception as exc:  # noqa: BLE001 - the lane is a queue policy, never a reason to stop the run
        logger.warning("Pattern lane skipped (%s: %s); the queue is the fused queue.", type(exc).__name__, exc)


def _model_card_phase(context: dict, config, run_id: str, synthetic: bool, logger) -> Optional[str]:
    """Write ``model_card.md`` (Mitchell et al. 2019) from this run's evidence; None on failure.

    A run without a model card is not reportable (AGENTS.md): the failure is an
    critical health check and the report shows a "no reportable" banner
    instead of the card link. It never blocks the OOT deliverables.
    """
    from src.reporting.model_card import write_model_card

    deliverable = config.deliverable_models[-1]
    try:
        path = write_model_card(context, REPORTS_DIR, deliverable=deliverable, run_id=run_id,
                                synthetic=bool(synthetic))
        observed: dict = {"path": path, "deliverable": deliverable}
    except Exception as exc:  # noqa: BLE001 - reported as a critical check and a report banner
        logger.error("Model card failed (%s: %s): this run is NOT reportable until it is written.",
                     type(exc).__name__, exc)
        path, observed = None, {"error": f"{type(exc).__name__}: {exc}"}
    observability.check(
        name="artifact.model_card_written", category="artifact",
        definition="model_card.md (Mitchell et al. 2019 sections) was written for this run.",
        expected="model_card.md exists in the reports directory", severity="critical",
        passed=path is not None, observed=observed,
        failure_action="Fix the cause in the log and rerun; do not circulate the report without a model card.",
        evidence=path or "src/reporting/model_card.py",
    )
    return path


def _datasheet_phase(df, schema, config, run_id: str, *, label_types, event_supervision,
                     row_filter, logger) -> tuple:
    """Write this run's ``datasheet.md`` (Gebru et al. 2021); returns ``(path, owner_sheet)``.

    The sheet is measured on the panel this run modelled; a failure is a critical
    check and the model card then says the datasheet is missing (never invented).
    """
    from src.data.loader import _column_names
    from src.reporting import datasheet as ds

    synthetic = bool(schema.is_synthetic)
    try:
        profile = ds.profile_dataset(
            df, entity_col=schema.entity_col or "entity_id", time_col=schema.time_col or "period",
            identification_columns=_column_names(getattr(schema, "identification_columns", ())),
            excluded_columns=_column_names(getattr(schema, "excluded_feature_columns", ())))
        facts = ds.build_facts(synthetic=synthetic, marker_path=paths.synthetic_marker_for(config.data_path),
                               label_types=label_types, event_supervision=event_supervision,
                               row_filter=row_filter, data_file=config.data_path)
        path = ds.write_datasheet(profile, facts, REPORTS_DIR, run_id=run_id)
        observed = {"path": path, "synthetic": synthetic}
    except Exception as exc:  # noqa: BLE001 - reported as a critical check and in the model card
        logger.error("Datasheet failed (%s: %s): the model card will say it is missing.", type(exc).__name__, exc)
        path, facts, observed = None, {}, {"error": f"{type(exc).__name__}: {exc}"}
    observability.check(
        name="artifact.datasheet_written", category="artifact",
        definition="datasheet.md (Gebru et al. 2021 sections) was measured on this run's panel and written.",
        expected="datasheet.md exists in the reports directory", severity="critical",
        passed=path is not None, observed=observed,
        failure_action="Fix the cause in the log and rerun; the card marks the datasheet as missing.",
        evidence=path or "src/reporting/datasheet.py",
    )
    return path, facts.get("owner_sheet")


def _review_labels(event_prepared) -> tuple:
    """Reviewed labels for the rule recheck: only when gate 4.5 authorises them."""
    if not event_prepared or event_prepared.get("status") != "loaded":
        return None, "esta corrida no tiene etiquetas revisadas (ver Phase 5b / compuerta 4.5)"
    gate = event_prepared["gate"]
    if not gate.get("supervised_challengers_allowed"):
        return None, f"la compuerta 4.5 en nivel {gate.get('level')!r} no autoriza usar etiquetas"
    return event_prepared["labels"], "la compuerta 4.5 autoriza las etiquetas"


def _fusion_rule_review(config, models: dict, masks: dict, event_prepared, logger) -> Optional[dict]:
    """Re-check the configured fusion rule on this run's data (src/models/fusion_review.py).

    Writes ``fusion_rule_review.{json,md}``. It never switches the rule: a
    recommendation to change is logged as a WARNING, with its evidence, for a
    person to act on. Non-blocking, because the queue was already produced with
    the configured rule.
    """
    if "fusion" not in models:
        return None
    from src.models.fusion_review import review_fusion_rule, write_review

    try:
        labels, note = _review_labels(event_prepared)
        review = review_fusion_rule(models["fusion"][0].surprisals, config.fusion_rule,
                                    val_mask=masks["val"], eval_mask=masks["test"] | masks["oot"],
                                    oot_mask=masks["oot"], labels=labels, labels_note=note,
                                    audit=(event_prepared or {}).get("random_audit"))
        paths = write_review(review, REPORTS_DIR)
    except Exception as exc:  # noqa: BLE001 - diagnostic only; the queue is already built
        logger.warning("[fusion] rule recheck failed (%s); the fused queue is unaffected.", exc)
        return None
    rec = review["recommendation"]
    log = logger.warning if rec["action"] != "keep" else logger.info
    log("[fusion] rule recheck on this run's data: %s -> %s (%s evidence): %s. See %s",
        rec["action"], rec["recommended"], rec["evidence"], rec["why"], paths["markdown"])
    models["fusion"][2]["rule_review"] = {**rec, "report": paths["markdown"]}
    return review



def _error_taxonomy_phase(config, models: dict, df, keys, schema, oot_mask, run_id: str, logger) -> Optional[dict]:
    """Gap review item 3 / R-07: ``error_taxonomy.{csv,md}`` plus the run's random audit draw.

    Non-blocking: the queue is already final. See src/evaluation/error_taxonomy.py.
    """
    from src.evaluation.error_taxonomy import run_taxonomy

    try:
        return run_taxonomy(models, df, keys, schema, oot_mask, run_id=run_id,
                            segment_col=config.diagnostic_segment_column, out_dir=REPORTS_DIR, logger=logger,
                            document_col=config.document_type_column)
    except Exception as exc:  # evidence, not load-bearing
        logger.warning("Error taxonomy failed (%s); the queue is unaffected.", exc)
        return None

def _metric_matrix(detector, X_model):
    """Distance-based views (silhouette, PCA/UMAP) must not read category *indices* as magnitudes:
    for the mixed VAE they use the continuous / binary block only."""
    layout = getattr(detector, "layout", None)
    if layout is None:
        return X_model
    keep = np.concatenate([layout.positions("num"), layout.positions("bool")])
    return np.asarray(X_model)[:, np.sort(keep)]


def _add_fig(figs: list, title: str, path: Optional[str]) -> None:
    """Append a figure entry if its file actually exists on disk."""
    if path and os.path.isfile(path):
        figs.append({"title": title, "path": path})


def _add_figs(figs: list, items) -> None:
    """``_add_fig`` for each ``(title, path)``; ``items`` may be None (nothing to add)."""
    for title, path in items or []:
        _add_fig(figs, title, path)


def _threshold_target_rate(cal: dict) -> float:
    """The alert rate a calibrated threshold promises: POT's target FAR, else the percentile's tail."""
    if cal.get("method") == "pot":
        return float(cal.get("target_far", float("nan")))
    return 1.0 - float(cal.get("percentile", float("nan"))) / 100.0


def _alert_rate_figure(name: str, scores, cal: dict, rows, keys, schema) -> list:
    """R-08: realised vs target alert rate per test/OOT month (decision visual; never blocks)."""
    from src.reporting.decision_visuals import alert_rate_by_month

    rows = np.asarray(rows, bool)
    months = keys[schema.time_col or "period"]
    if not rows.any() or not np.isfinite(cal.get("threshold", float("nan"))):
        return []
    try:
        path = alert_rate_by_month(np.asarray(months)[rows], np.asarray(scores)[rows] >= cal["threshold"],
                                   _threshold_target_rate(cal),
                                   os.path.join(FIGURES_DIR, f"alert_rate_by_month_{name}.png"),
                                   title=f"{name}: realised vs target alert rate (test + OOT months)")
    except Exception as exc:  # noqa: BLE001 - a figure must never sink the run
        setup_logging().warning("[%s] alert-rate figure failed: %s", name, exc)
        return []
    return [(f"{name}: realised vs target alert rate by month", path)]


def _write_case_stability(stability: dict, keys, schema, oot_mask) -> Optional[dict]:
    """Per-case refit-stability flag (src/evaluation/refit_stability.py) beside the run reports.

    The suite scores the OOT rows in panel order, so ``keys[oot_mask]`` gives each scored
    row's entity. Best-effort: a failure is logged and never blocks the report.
    """
    from src.evaluation.refit_stability import stability_by_case, write_stability_by_case

    try:
        entities = keys.loc[np.asarray(oot_mask), schema.entity_col or "entity_id"].to_numpy()
        frame = stability_by_case(stability, entities)
        paths = write_stability_by_case(frame, REPORTS_DIR)
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        setup_logging().warning("Per-case refit stability failed: %s", exc)
        return None
    setup_logging().info("Per-case refit stability (%d entity-detector rows): %s", len(frame), paths["csv"])
    return paths


def _write_queue_stability(stability: dict, keys, schema, oot_mask, agent_export_result: dict) -> Optional[dict]:
    """STAT-013 follow-up: per queued case, share of seeded refits whose own P95 queue keeps it.

    Written as a sidecar bound to the sealed package's manifest hash (never inside the
    package); the triaged dashboard shows it per case. Best-effort, like the suite.
    """
    from src.evaluation.agent_handoff import result_path
    from src.evaluation.refit_stability import write_queue_stability

    package = result_path(agent_export_result, "package_dir", None)
    if not package or not os.path.isdir(package):
        return None
    try:
        entities = keys.loc[np.asarray(oot_mask), schema.entity_col or "entity_id"].to_numpy()
        out = write_queue_stability(stability, entities, package)
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        setup_logging().warning("Per-case queue stability failed: %s", exc)
        return None
    setup_logging().info("Per-case queue stability (%d case-detector rows): %s", out["rows"], out["path"])
    return out


def _review_figures(review: Optional[dict], models: dict, oot_mask) -> list:
    """Conformal QQ of OOT p-values and, with labels, the forest plot of the rule re-check."""
    from src.reporting.decision_visuals import append_figure_links, conformal_qq, forest_plot

    if review is None or "fusion" not in models:
        return []
    try:
        figs = [("Calibration of OOT conformal p-values (per detector)",
                 conformal_qq(models["fusion"][0].surprisals, oot_mask,
                              os.path.join(FIGURES_DIR, "oot_conformal_qq.png")))]
        paired = (review.get("labelled") or {}).get("paired_vs_configured")
        if paired:
            figs.append(("Fusion rule re-check: paired AP contrasts (labels)",
                         forest_plot(paired, review["configured_rule"],
                                     os.path.join(FIGURES_DIR, "fusion_rule_forest.png"), metric="AP")))
    except Exception as exc:  # noqa: BLE001
        setup_logging().warning("Fusion review figures failed: %s", exc)
        return []
    figs = [(t, p) for t, p in figs if p]
    append_figure_links(os.path.join(REPORTS_DIR, "fusion_rule_review.md"), figs)
    return figs


def _flagged_rows_for_split_count(
    oot_mask: np.ndarray, scores: np.ndarray, threshold: float,
    *, min_rows: int = 10, fallback_n: int = 50, logger=None,
) -> np.ndarray:
    """Which OOT rows count as "flagged" for `split_count_analysis`: normally the
    calibrated-threshold alert set, so the chart answers "how are THIS run's real
    alerts isolated" -- but a strict business threshold (this project's default POT
    calibration targets a 0.1% false-alarm rate) can legitimately flag zero rows in a
    small OOT window, which is real, not a bug, and would leave nothing to analyse.
    Falls back to the top OOT rows by score instead of skipping the chart outright;
    logged, never silent about which one happened.
    """
    flagged_mask = (
        oot_mask & (scores >= threshold) if np.isfinite(threshold) else np.zeros_like(oot_mask)
    )
    if int(flagged_mask.sum()) >= min_rows or not oot_mask.any():
        return flagged_mask
    oot_idx = np.flatnonzero(oot_mask)
    n_fallback = min(oot_idx.size, max(min_rows, fallback_n))
    top_idx = oot_idx[np.argsort(-scores[oot_idx])[:n_fallback]]
    if logger is not None:
        logger.info(
            "split_count_analysis: only %d OOT row(s) above the calibrated threshold; "
            "using the top %d OOT row(s) by score instead so the per-feature reading has "
            "enough rows to be meaningful.", int(flagged_mask.sum()), n_fallback,
        )
    result = np.zeros_like(oot_mask)
    result[top_idx] = True
    return result


def _oot_rows_by_score_desc(oot_mask: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Integer positions of ``oot_mask``'s ``True`` rows, sorted by ``scores`` descending.

    `explain_rows_iforest` (SHAP-based) only explains as many rows as fit in its
    time budget, *in the order it is given them* -- its own docstring says to pass
    it "the rows that actually need an answer... not the whole panel". Handing it
    OOT rows in panel order means a budget cut-off truncates an arbitrary
    chronological/entity-ordered prefix, which has no reason to overlap with the
    P90+ rows the OOT deliverable and dashboard actually display -- on a large
    real OOT block this silently leaves every reviewed individual with an empty
    "top 5 variables" column, because the rows that *did* get explained within
    budget are scattered elsewhere in panel order, not the ones anyone is looking
    at. Sorting by score first means a cut-off (if one happens) drops the LEAST
    anomalous rows, so the rows that actually end up in the review queue are
    explained first and preferentially survive any truncation.
    """
    oot_idx = np.flatnonzero(oot_mask)
    return oot_idx[np.argsort(-scores[oot_idx])]


def _model_metrics(supervised, labels, scores, test_mask, X, label_types=None) -> dict:
    """Assemble supervised (test block + in-sample) and unsupervised metrics into one dict.

    ``test_*`` keys are computed on the TEST block (``eval_mask``), which is
    later than validation and earlier than the genuine OOT block; they were
    historically named ``oot_*``, which described the wrong rows (review R-03).
    ``in_sample_*`` keys use every row, training rows included, so they are
    optimistic by construction and are kept only as a fit diagnostic.

    When ``label_types`` is given, also attaches ``by_type`` / ``test_by_type``
    recall breakdowns: an aggregate PR-AUC cannot say *which* anomaly geometry
    a detector is blind to, and the four injected types call for different
    remedies.
    """
    from src.evaluation import (
        metrics_by_anomaly_type,
        supervised_metrics,
        unsupervised_metrics,
    )

    metrics: dict = {}
    if supervised:
        with log_phase("evaluation.supervised_metrics"):
            test = supervised_metrics(labels[test_mask], scores[test_mask])
            in_sample = supervised_metrics(labels, scores)
        for k in (
            "roc_auc", "pr_auc", "best_f1", "mcc",
            "precision_at_10pct", "recall_at_10pct", "lift_at_10pct",
        ):
            metrics[f"test_{k}"] = test.get(k)
        metrics["in_sample_pr_auc"] = in_sample.get("pr_auc")
        metrics["in_sample_roc_auc"] = in_sample.get("roc_auc")
        if label_types is not None:
            with log_phase("evaluation.metrics_by_anomaly_type"):
                metrics["by_type"] = metrics_by_anomaly_type(labels, label_types, scores)
                metrics["test_by_type"] = metrics_by_anomaly_type(
                    labels[test_mask], np.asarray(label_types)[test_mask], scores[test_mask]
                )
    with log_phase("evaluation.unsupervised_metrics"):
        unsup = unsupervised_metrics(X, scores)
    for k in ("silhouette", "calinski_harabasz", "rank_stability", "n_flagged"):
        metrics[f"unsup_{k}"] = unsup.get(k)
    return metrics


# --------------------------------------------------------------------------- #
# Pipeline                                                                    #
# --------------------------------------------------------------------------- #
def _report_headline_counts(queue_status, review_count, review_rate, n_pos, anomaly_rate) -> dict:
    """Dataset-table headline fields for the report, or none while no queue exists.

    With the agent package pending (or unavailable) there is no operational
    queue yet; a literal 0 would read as "no anomalies", so the fields are left
    out and the report shows the pending hero instead.
    """
    if queue_status in {"pending_agent", "package_unavailable"}:
        return {}
    if review_count is not None:
        return {"anomaly_rate": review_rate, "n_anomalies": review_count}
    return {"anomaly_rate": anomaly_rate, "n_anomalies": n_pos}


def _finalize_failed_pipeline(function):
    """Release this call's run on API and CLI failures while preserving parent contexts."""
    @wraps(function)
    def wrapped(config):
        previous = observability.current_run()
        try:
            return function(config)
        except BaseException as exc:
            console_ui.stop_dashboard()
            current = observability.current_run()
            if current is not None and current is not previous:
                status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
                _close_run_as(status, f"{type(exc).__name__}: {exc}", config.live_view)
            raise
    return wrapped


def _iforest_view_phase(config, df, X, feature_names, preprocessor, train_mask, logger):
    """Build the IF matrix and record the per-run evidence for its numeric scale.

    Pablo's standing rule: a methodological default follows the evidence, and
    every real-data run re-checks it. The diagnostic below says, for THIS
    panel, how much the shared transform compresses the upper tails the forest
    isolates on; a median ratio near 1 means the choice barely matters here.
    """
    from src.preprocessing.iforest_view import IForestView, view_diagnostics

    view = IForestView(config.iforest_numeric_view).fit(preprocessor, feature_names)
    X_if = view.transform(df, X)
    # Both candidate views over the FULL panel (panel features need history),
    # compared on the fit rows only.
    X_shared = IForestView("shared").fit(preprocessor, feature_names).transform(df, X)
    X_untransformed = IForestView("untransformed").fit(preprocessor, feature_names).transform(df, X)
    fit_rows = np.asarray(train_mask, dtype=bool)
    diag = view_diagnostics(X_shared[fit_rows], X_untransformed[fit_rows], view.feature_names_)
    ratio = diag["median_compression_ratio"]
    logger.info("IF numeric view=%s; shared transform keeps %.2f of the untransformed upper-tail "
                "stretch (median over %d numeric columns, fit rows; <1 = tails compressed).",
                config.iforest_numeric_view, ratio, diag["n_numeric"])
    observability.check(
        name="preprocessing.iforest_numeric_view", category="data",
        definition="Median (shared / untransformed) upper-tail stretch, (max-p99)/(p99-p50), on fit rows.",
        expected="the configured IF view matches this panel: 'untransformed' when tails are "
                 "compressed (ratio well below 1); either is fine near 1",
        severity="info", passed=True,
        observed={"view": config.iforest_numeric_view, "median_compression_ratio": ratio,
                  "n_numeric": diag["n_numeric"]},
        failure_action="If the ratio is near 1 on real data, the shared view costs nothing; if it "
                       "is far below 1 and the run used 'shared', switch to 'untransformed'.",
        evidence="src/preprocessing/iforest_view.py::view_diagnostics",
    )
    return X_if, view.feature_names_, view


def _detector_comparison_phase(models, train_mask, val_mask, oot_mask, keys, schema, labels, logger):
    """Fit ECOD on the IF matrix (train rows) and compare it with the VAE and IF.

    Writes ``detector_comparison.{json,md}`` next to the report. Diagnostic only:
    a failure is logged loudly and recorded as a failed check, the run goes on.
    """
    from src.evaluation.detector_comparison import compare_detectors, write_comparison
    from src.models.ecod import ECODDetector

    with log_phase("Phase 7c: VAE vs ECOD comparison"):
        try:
            X_if = models["iforest"][3]
            ecod = ECODDetector().fit(X_if[np.asarray(train_mask, bool)])
            scores = {"iforest": models["iforest"][1], "vae": models["vae"][1],
                      "ecod": ecod.score_samples(X_if)}
            entity_ids = keys[schema.entity_col or "entity_id"].to_numpy()
            result = compare_detectors(scores, val_mask, oot_mask, entity_ids, labels)
            json_path, md_path = write_comparison(result, REPORTS_DIR)
            rec = result["recommendation"]
            logger.info("VAE vs ECOD: recommend %s (%s). %s Details: %s",
                        rec["choice"].upper(), rec["basis"], rec["why"], md_path)
            ok, observed = True, {"recommendation": rec, "detectors": result["detectors"]}
        except Exception as exc:  # noqa: BLE001 - diagnostic must not sink the run, but must be loud
            logger.error("VAE vs ECOD comparison failed: %s: %s", type(exc).__name__, exc)
            ok, observed, json_path, result = False, {"error": f"{type(exc).__name__}: {exc}"}, None, None
        observability.check(
            name="evaluation.vae_vs_ecod", category="training",
            definition="ECOD (parameter-free) fitted on train rows of the IF matrix and compared with the VAE.",
            expected="comparison written; recommendation stated with its basis",
            severity="warning", passed=ok, observed=observed,
            failure_action="Read the error above; the queue is unaffected (comparison only).",
            evidence=json_path or "src/evaluation/detector_comparison.py",
        )
    return result


def _detector_evidence(comparison, default_check, labels, schema, logger) -> Optional[dict]:
    """Put the VAE-vs-ECOD comparison and the planted check side by side; say which governs.

    The two can disagree in one run (labelled OOT PR-AUC vs planted recall);
    the report shows both and the rule for real data instead of two
    contradicting files.
    """
    from src.evaluation.detector_evidence import headline, reconcile, write_evidence

    if comparison is None and default_check is None:
        return None
    ev = reconcile(comparison, default_check,
                   real_labels=labels is not None and not bool(getattr(schema, "is_synthetic", False)))
    path = write_evidence(ev, REPORTS_DIR)
    logger.log(30 if ev["agree"] is False else 20, "%s (%s)", headline(ev), path)
    return ev


def _scoring_context(config, stack_detector, stack_scaler, vae_input_scaler, iforest_view, vae_builder):
    """Everything needed to score a new or perturbed frame exactly like the trained detectors."""
    return {
        **({"detector": stack_detector, "scaler": stack_scaler}
           if config.stack_iforest_into_vae else {}),
        # Parallel/fusion: the VAE was trained on standardised input.
        **_input_scaler_context(vae_input_scaler),
        # IF re-derives its own numeric view from the frame.
        "iforest_view": iforest_view,
        # Mixed VAE view: frames are re-encoded with the SAME vocabularies (nulls -> MISSING,
        # unseen levels -> UNKNOWN); only the score column is scaled.
        **({"vae_view": vae_builder, "score_only_scaler": True} if vae_builder is not None else {}),
    }


def _transform_diagnostics_phase(df, train_mask, schema, config, figures, logger) -> None:
    """Per-feature transform recommendation and before/after plots, from TRAIN rows only.

    Both the recommendation and the plots read ``df[train_mask]`` (review
    R-12: the plots used the full panel, so the figure justifying a transform
    showed validation, test and OOT rows the transform never saw). Evidence,
    not load-bearing: a failure is logged and the run continues.
    """
    from src.preprocessing import (
        compute_transform_diagnostics,
        plot_transform_diagnostics,
        recommend_transform,
    )

    train_df = df[np.asarray(train_mask, dtype=bool)]
    try:
        diagnostics = compute_transform_diagnostics(train_df, schema, random_state=config.seed)
        rec = recommend_transform(diagnostics)
        logger.info(
            "Transform recommendation (per feature, train rows only):\n%s",
            rec.to_string(index=False) if len(rec) else "(none)",
        )
        # Static PNGs only, linked from model_documentation.md: one interactive
        # chart per raw column would not scale to a 50+ column feature mart.
        for p in plot_transform_diagnostics(train_df, schema, random_state=config.seed):
            _add_fig(figures, f"Preprocessing diagnostics: {os.path.basename(p)}", p)
    except Exception as exc:  # diagnostics are evidence, not load-bearing
        logger.warning("Transform diagnostics/plots failed (%s); continuing.", exc)


def _dominance_null_scorer(models, preprocessor, feature_names, scoring_context, oot_mask):
    """``frame -> {model: full-length scores}`` with the fitted IF, VAE and fusion (OOT rows scored).

    The pattern-dominance null re-scores a panel whose numeric columns were
    permuted within OOT, through each detector's own view (the IF's
    untransformed/shared matrix, the VAE's input), so the null queue is the
    one THIS detector would build from the same marginal tails.
    """
    from src.evaluation.sensitivity import _ModelRuntime, _score_frame
    from src.models.fusion import fuse_surprisals

    oot = np.asarray(oot_mask, dtype=bool)
    runtimes = {n: _ModelRuntime(models[n][0], np.zeros(0), 0.0) for n in ("iforest", "vae")}

    def score(frame):
        part = _score_frame(frame, preprocessor, feature_names, runtimes, scoring_context, oot)
        if "fusion" in models:
            scorer = models["fusion"][0]
            members = {n: part[n] for n in ("iforest", "vae")}
            if "own_history" in scorer.detectors:   # ledger 11.10: same members as the shipped fusion
                members["own_history"] = scorer.detectors["own_history"].score_samples(frame)[oot]
            if "univariate_tail" in scorer.detectors:   # ledger 21.3
                view = scoring_context["iforest_view"].transform(frame, preprocessor.transform(frame))
                members["univariate_tail"] = scorer.detectors["univariate_tail"].score_samples(view[oot])
            part["fusion"] = fuse_surprisals(scorer.calibrator.transform_surprisal(members), scorer.rule)
        out = {}
        for name, values in part.items():
            full = np.zeros(len(frame))
            full[oot] = values
            out[name] = full
        return out
    return score


def _default_check_arms(config, ctx):
    """Arms fitted on TRAIN rows only; returns ``score_frame(frame) -> {arm: val-row scores}``."""
    from src.evaluation.default_check import build_panel, score_changed_entities
    from src.evaluation.sensitivity import _ModelRuntime, _score_frame
    from src.models import IsolationForestDetector
    from src.models.ecod import ECODDetector
    from src.models.univariate_tail import UnivariateTailDetector
    from src.preprocessing.iforest_view import IForestView
    from src.utils.reuse_contract import iforest_parameters

    panel = build_panel(ctx["df"], ctx["schema"], ctx["train_mask"], ctx["val_mask"])
    pre, names, train = ctx["preprocessor"], ctx["feature_names"], np.asarray(ctx["train_mask"], bool)
    X_full = pre.transform(ctx["df"])
    views = {v: IForestView(v).fit(pre, names) for v in ("untransformed", "shared")}
    params = {**iforest_parameters(ctx["if_detector"]), "random_state": config.seed}
    forests = {v: IsolationForestDetector(**params).fit(view.transform(ctx["df"], X_full)[train])
               for v, view in views.items()}
    ecod = ECODDetector().fit(views["untransformed"].transform(ctx["df"], X_full)[train])
    tail_view = views[config.iforest_numeric_view]
    tail = UnivariateTailDetector(tail_view.feature_names_).fit(tail_view.transform(ctx["df"], X_full)[train])
    vae_runtime = {"vae": _ModelRuntime(ctx["vae_detector"], np.zeros(0), 0.0)}

    def score_rows(frame, rows):
        X = pre.transform(frame)
        x = {v: view.transform(frame, X)[rows] for v, view in views.items()}
        x_u = x["untransformed"]
        return {"iforest_untransformed": forests["untransformed"].score_samples(x_u),
                "iforest_shared": forests["shared"].score_samples(x["shared"]),
                "ecod": ecod.score_samples(x_u),
                "univariate_tail": tail.score_samples(x[config.iforest_numeric_view]),
                "vae": _score_frame(frame, pre, names, vae_runtime, ctx["scoring_context"], rows)["vae"]}

    # Contextual residuals compare a row with its whole month: there every row has to be rescored.
    whole = pre.named_steps["panel_features"].contextual_residual != "none"
    detectors = ((lambda frame: score_rows(frame, panel.val_rows)) if whole
                 else score_changed_entities(panel, score_rows))

    def score_frame(frame):
        return {**detectors(frame), "own_history": own_history.score_samples(frame)[panel.val_rows]}

    # Ledger 11.10: always an arm here, whether or not the run fuses it, so the
    # re-check can recommend turning it on (or off) from this panel's numbers.
    own_history = _own_history_detector(config, ctx["df"], ctx["schema"], train)
    return panel, score_frame


def _fusion_check_decisions(config, panel, score_frame, if_arm):
    """Fusion arms and decisions of the re-check, with the members the run ships.

    ``fusion_<rule>`` fuses the shipped members (IF view in use + VAE, plus
    own_history when ``fusion_own_history`` is on); ``fusion_<rule>_own_history``
    always adds it and ``fusion_<rule>_if_vae`` never does, so the decision
    ``fusion_own_history`` compares the two on this panel (ledger 11.10), and
    ``own_history_lane`` compares that fusion's queue with and without the
    reserved own-history lane (ledger 13.4).
    """
    from src.evaluation.default_check import with_fusion_arms
    from src.models.fusion import FUSION_RULES

    base = [if_arm, "vae"] + (["own_history"] if config.fusion_own_history else [])
    shipped = base + (["univariate_tail"] if config.fusion_univariate_tail else [])
    score_frame = with_fusion_arms(panel, score_frame, shipped, FUSION_RULES)
    score_frame = with_fusion_arms(panel, score_frame, [if_arm, "vae", "own_history"],
                                   [config.fusion_rule], suffix="_own_history")
    score_frame = with_fusion_arms(panel, score_frame, [if_arm, "vae"], [config.fusion_rule], suffix="_if_vae")
    fused = f"fusion_{config.fusion_rule}"
    # The reference of a decision must be one of its arms (`decide` pairs every arm
    # with it); `fused` itself is not, so the shipped twin stands in for it.
    shipped_twin = f"{fused}_own_history" if config.fusion_own_history else f"{fused}_if_vae"
    decisions = {
        "fusion_rule": (fused, [f"fusion_{r}" for r in FUSION_RULES]),
        "fusion_vs_single_detector": (fused, [fused, if_arm, "vae", "ecod", "own_history"]),
        "fusion_own_history": (shipped_twin, [f"{fused}_if_vae", f"{fused}_own_history"]),
    }
    score_frame, decisions["fusion_univariate_tail"] = _tail_check_decision(config, panel, score_frame, base, fused)
    score_frame, decisions["own_history_lane"] = _lane_check_decision(config, panel, score_frame, fused)
    return score_frame, decisions


def _tail_check_decision(config, panel, score_frame, base, fused):
    """Ledger 21.3: the shipped fusion with and without the univariate-tail score."""
    from src.evaluation.default_check import with_fusion_arms

    without, with_tail = f"{fused}_sin_cola", f"{fused}_con_cola"
    score_frame = with_fusion_arms(panel, score_frame, base, [config.fusion_rule], suffix="_sin_cola")
    score_frame = with_fusion_arms(panel, score_frame, [*base, "univariate_tail"], [config.fusion_rule],
                                   suffix="_con_cola")
    return score_frame, (with_tail if config.fusion_univariate_tail else without, [without, with_tail])


#: Share the re-check tests when the lane is off: the share F5 measured (docs/panel_features.md).
_LANE_CHECK_SHARE = 0.25


def _lane_check_decision(config, panel, score_frame, fused):
    """Ledger 13.4: the fused queue (with own history) with and without the reserved own-history lane."""
    from src.evaluation.default_check import with_lane_arm

    on = float(config.own_history_lane_share or 0.0)
    share = on if on > 0 else _LANE_CHECK_SHARE
    lane_arm = f"{fused}_own_history_lane{int(round(100 * share))}"
    score_frame = with_lane_arm(panel, score_frame, f"{fused}_own_history", "own_history", share, lane_arm)
    reference = lane_arm if on > 0 else f"{fused}_own_history"
    return score_frame, (reference, [f"{fused}_own_history", lane_arm])


def _shipped_fusion_rule(config) -> Optional[str]:
    """The fusion rule the run ships, or ``None`` when the run does not fuse."""
    return config.fusion_rule if config.score_fusion else None


def _default_check_phase(config, ctx, logger, figures: list):
    """Plant anomalies in a copy of the validation block; say whether each default should switch.

    Returns the check's result (``None`` when skipped or failed) so the report
    can headline each model's planted-anomaly recall (review R-05). Its figures
    (recall at capacity, forest plots) are appended to ``figures``.
    """
    if not config.run_default_check:
        logger.info("Default re-check (ledger 9.8) skipped: --no-default-check.")
        return None
    result = None
    from src.evaluation.default_check import run_check, write_check, write_figures

    with log_phase("Phase 7d: re-check defaults with planted anomalies"):
        try:
            panel, score_frame = _default_check_arms(config, ctx)
            if_arm = f"iforest_{config.iforest_numeric_view}"
            decisions = {
                "iforest_numeric_view": (if_arm, ["iforest_untransformed", "iforest_shared"]),
                "second_detector": ("vae", ["vae", "ecod"]),
            }
            if config.score_fusion:
                # Audit §6: the fusion rule and fusion-vs-single-detector are re-checked on this
                # panel too, fusing the same members the run ships; ledger 11.10 adds own_history.
                score_frame, fusion_decisions = _fusion_check_decisions(config, panel, score_frame, if_arm)
                decisions.update(fusion_decisions)
            result = run_check(panel, score_frame, decisions, n_plantings=config.default_check_plantings)
            check_figures = write_figures(result, FIGURES_DIR)
            json_path, md_path = write_check(result, REPORTS_DIR, check_figures)
            _add_figs(figures, check_figures)
            for name, d in result["decisions"].items():
                logger.info("Default re-check %s: %s%s. %s (%s)", name, d["verdict"].upper(),
                            f" -> {d['recommend']}" if d.get("recommend") else "", d["why"], md_path)
            ok, observed = True, {n: d["verdict"] for n, d in result["decisions"].items()}
        except Exception as exc:  # noqa: BLE001 - diagnostic must be loud but must not sink the run
            logger.error("Default re-check failed: %s: %s", type(exc).__name__, exc)
            ok, observed, json_path = False, {"error": f"{type(exc).__name__}: {exc}"}, None
        observability.check(
            name="evaluation.default_recheck", category="training",
            definition="Planted-anomaly re-check of the IF view and the VAE-vs-ECOD choice on this panel.",
            expected="each decision reported as keep / switch / inconclusive with its numbers",
            severity="warning", passed=ok, observed=observed,
            failure_action="Read the error above; the queue is unaffected (diagnostic only).",
            evidence=json_path or "src/evaluation/default_check.py",
        )
    return result


def _pattern_memory_phase(config, df, schema, keys, models, masks, pattern_dominance, run_id, logger):
    """Phase 8e: check that confirmed/cleared patterns in the registry still reach (or fill) the queue.

    The queue is the union of every model's entity-deduplicated OOT queue, like the agent candidate set.
    Diagnostic only: it never changes a score or the queue. See ``src/evaluation/pattern_registry.py``.
    """
    from src.evaluation.pattern_dominance import _numeric_columns, entity_queue
    from src.evaluation.pattern_registry import pattern_memory_phase

    try:
        entities = keys[schema.entity_col or "entity_id"].astype(str).to_numpy()
        percentile = float(getattr(config, "oot_min_percentile", None) or 95.0)
        queued: set = set()
        for value in models.values():
            scores = value[1] if isinstance(value, tuple) else value
            rows, _ = entity_queue(scores, masks["oot"], entities, percentile)
            queued |= {str(e) for e in entities[rows]}
        lane = ((models.get("fusion") or (None, None, {}))[2] or {}).get("pattern_lane", {}).get("entities", [])
        return pattern_memory_phase(df, _numeric_columns(df, schema), masks, entities, queued,
                                    pattern_dominance, run_id, REPORTS_DIR, logger, lane_entities=lane)
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        logger.warning("Pattern memory skipped (%s: %s); the run continues.", type(exc).__name__, exc)
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _review_memory_phase(config, agent_export_result: dict, oot_periods, run_id: str, logger) -> dict:
    """Phase 9a2: flag P95 candidates the team already reviewed (after selection; ADR-002)."""
    from src.evaluation.agent_handoff import attempt_and_record, result_path
    from src.evaluation.review_memory import write_review_annotations

    out_dir = os.path.join(REPORTS_DIR, "review_memory", run_id)
    with log_phase("Phase 9a2: review memory"):
        result = attempt_and_record(
            name="review_memory",
            writer=lambda: write_review_annotations(
                cases_json=result_path(agent_export_result, "cases_json", ""), oot_periods=oot_periods,
                folder=config.review_memory_dir, grace_months=int(config.review_grace_months),
                in_grace_action=config.review_in_grace_action, out_dir=out_dir),
            logger=logger,
            definition="Every P95 candidate carries its review state from the review memory folders.",
            expected="review memory annotations written",
            failure_action=f"Fix the file named in the error under {config.review_memory_dir}/ and rerun.",
            evidence=out_dir,
            continuation="Model outputs, dashboards and reports are unaffected.",
        )
        if result["value"]:
            logger.info("Review memory: %s -> %s", result["value"]["counts"], result["value"]["csv"])
    return result


def _config_file_sha256(config) -> Optional[str]:
    import hashlib

    from src.utils.config_file import find_config_file

    path = find_config_file(config.config_file)
    if not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def _agent_columns(config, synthetic: bool, logger) -> set:
    """Panel columns of the agent's list; a broken file is reported here and stops only the agent."""
    if not config.agent_enabled:
        return set()
    from agentic.priorities import columns_for

    try:
        return columns_for(config.agent_priorities, "synthetic" if synthetic else "real")
    except (OSError, ValueError) as error:
        logger.warning("Agent priorities not read (%s); the top 5%% is exported without them", error)
        return set()


def _top5_export_phase(config, agent_export_result: dict, review_result: dict, run_id: str,
                       synthetic: bool, logger) -> dict:
    """Phase 9a3: top 5% JSON v3 with deterministic investigation criteria (ADR-002, no LLM)."""
    from src.evaluation.agent_handoff import attempt_and_record, result_path
    from src.evaluation.investigation_export import build_top5_export

    from src.evaluation.past_alerts import alerted_months, alerts_file

    out_dir = os.path.join(REPORTS_DIR, "top5_investigation", run_id)
    alerts = alerts_file(config.past_alerts_dir, synthetic)
    with log_phase("Phase 9a3: top 5% export for stage B"):
        result = attempt_and_record(
            name="top5_investigation",
            writer=lambda: build_top5_export(
                cases_path=result_path(agent_export_result, "cases_json", ""),
                review_path=result_path(review_result, "json", None), out_dir=out_dir,
                synthetic=synthetic, config_sha256=_config_file_sha256(config),
                alerted=alerted_months(alerts, run_id) if config.past_alerts_enabled else None,
                agent_columns=_agent_columns(config, synthetic, logger)),
            logger=logger,
            definition="The top 5% JSON (contract v3) validates against schemas/top5_investigation.schema.json.",
            expected="top5_investigation.json written",
            failure_action=f"Fix configs/investigation_criteria.yaml, {alerts} or Phase 9a and rerun.",
            evidence=out_dir,
            continuation="Model outputs, dashboards and reports are unaffected.",
        )
        if result["value"]:
            logger.info("Top 5%% export: %d cases (%d people already alerted left out), %d criteria met -> %s",
                        result["value"]["cases"], result["value"]["already_alerted"],
                        result["value"]["criteria_met"], result["value"]["json"])
    return result


def _agent_phase(config, top5_result: dict, logger) -> dict:
    """Phase 9a4: the local mixture of experts orders the top 5% by business priorities (ADR-003)."""
    from src.evaluation.agent_handoff import attempt_and_record, result_path

    def _prioritize():
        from agentic.run import prioritize
        return prioritize(top5_path=result_path(top5_result, "json", ""), priorities_path=config.agent_priorities,
                          out_root=os.path.join(REPORTS_DIR, "agent_decisions"),
                          log_path=os.path.join(paths.ARTIFACTS_DIR, "agent_audit.jsonl"))

    if not config.agent_enabled or not top5_result["value"]:
        return {"value": None}
    with log_phase("Phase 9a4: local agent prioritizes the top 5%"):
        result = attempt_and_record(
            name="agent_priorities", writer=_prioritize, logger=logger,
            definition="Every top 5% case has a validated criticality, points and position.",
            expected="agent queue written",
            failure_action=f"Fix {config.agent_priorities} with the reason in the log and rerun.",
            evidence=os.path.join(REPORTS_DIR, "agent_decisions"),
            continuation="The dashboard falls back to the statistical order.",
        )
        if result["value"]:
            logger.info("Agent queue: %d cases, %d for this month -> %s",
                        result["value"]["cases"], result["value"]["this_month"], result["value"]["page"])
    return result


def _agent_indicators(config, agent_result: dict) -> Optional[dict]:
    """How each expert behaved in this run, for the report; a status without rows when the agent did not finish."""
    from src.evaluation.triage_results import read_strict_json

    if not config.agent_enabled:
        return None
    if not agent_result["value"]:
        return {"status": "failed"}
    return {"status": "executed", **read_strict_json(agent_result["value"]["indicators"])}


def _dashboard_queue(agent_export_result: dict, top5_result: dict, agent_result: dict) -> Optional[list]:
    """Cases to list, in order: the agent's queue, else the export's own order; None when there is no export."""
    from src.evaluation.agent_handoff import result_path
    from src.evaluation.investigation_export import entities_by_case_id
    from src.evaluation.triage_results import read_strict_json

    if not top5_result["value"]:
        return None
    people = entities_by_case_id(read_strict_json(result_path(agent_export_result, "cases_json", "")))
    items = (agent_result["value"] or {}).get("queue")
    if items is None:
        exported = read_strict_json(result_path(top5_result, "json", ""))["cases"]
        items = [{"case_id": case["case_id"], "note": None} for case in exported]
    return [{"entity_id": people[item["case_id"]], "note": item["note"]} for item in items]


def _record_alerts_phase(config, agent_export_result: dict, top5_result: dict, dashboard: Optional[str],
                         run_id: str, synthetic: bool, logger) -> dict:
    """Phase 9b2: remember the person-months this run alerted. Nothing is stored if no dashboard was published."""
    from src.evaluation.agent_handoff import attempt_and_record, result_path
    from src.evaluation.investigation_export import entities_by_case_id
    from src.evaluation.past_alerts import alerts_file, record_alerts
    from src.evaluation.triage_results import read_strict_json

    if not config.past_alerts_enabled or not dashboard or not top5_result["value"]:
        return {"value": None}
    path = alerts_file(config.past_alerts_dir, synthetic)

    def _store() -> dict:
        people = entities_by_case_id(read_strict_json(result_path(agent_export_result, "cases_json", "")))
        cases = read_strict_json(result_path(top5_result, "json", ""))["cases"]
        added = record_alerts(path, run_id, {people[c["case_id"]]: c["flagged_periods"] for c in cases})
        return {"csv": str(path), "added": added}

    with log_phase("Phase 9b2: past alerts"):
        result = attempt_and_record(
            name="past_alerts", writer=_store, logger=logger,
            definition="Every person-month shown by this run is stored so that it does not come out again.",
            expected="past alerts stored", failure_action=f"Fix or close {path} and rerun.", evidence=str(path),
            continuation="These cases will come out again in the next run.",
        )
        if result["value"]:
            logger.info("Past alerts: %d new person-months -> %s", result["value"]["added"], path)
    return result


def _statistical_dashboard_phase(config, agent_export_result: dict, review_result: dict, queue: Optional[list],
                                 logger) -> tuple:
    """Phase 9b: analyst dashboard = top 5% in the agent's order, with review marks (ADR-003).

    Returns (dashboard path or None, queue status, rows shown, rows shown / OOT population).
    """
    from src.evaluation.agent_handoff import analyst_queue_status, attempt_and_record, result_path
    from src.reporting.statistical_dashboard import build_statistical_dashboard

    with log_phase("Phase 9b: analyst dashboard (top 5% queue)"):
        result = attempt_and_record(
            name="analyst_dashboard",
            writer=lambda: build_statistical_dashboard(
                cases_path=result_path(agent_export_result, "cases_json", ""),
                review_path=result_path(review_result, "json", None), queue=queue,
                identity_columns=config.analyst_identity_columns),
            logger=logger,
            definition="The analyst dashboard shows this run's P95 candidate union with review marks.",
            expected="analyst dashboard available",
            failure_action="Inspect Phase 9a/9b; the page stays pending until the package is valid.",
            evidence=paths.ANALYST_DASHBOARD_DEFAULT,
            continuation="Diagnostic suite and reports will continue.",
        )
    built = result["value"]
    if not built:
        return None, analyst_queue_status(agent_export_result), 0, 0.0
    logger.info("Analyst dashboard: %d of %d P95 candidates shown (%s)",
                built["shown"], built["candidates"], built["dashboard"])
    return built["dashboard"], "statistical_p95", built["shown"], built["shown"] / max(1, built["population"])


@serialized_artifacts
@_finalize_failed_pipeline
def run_pipeline(config: PipelineConfig) -> dict:
    """Run the full anomaly-detection pipeline end to end.

    Returns a dict of the key output artifact paths (OOT Excels, report files,
    model checkpoints, best-param YAMLs, log file).
    """
    # -- Phase 1: environment / logging ------------------------------------- #
    logger = setup_logging()
    _ensure_dirs()
    # Before any phase does real work: fixes a missing/outdated package here
    # rather than an opaque ImportError later (most third-party imports in
    # this codebase are deferred, not at module top, so a fix still applies
    # to the rest of this run).
    if not config.skip_dependency_check:
        requirements_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "requirements.txt"
        )
        if not check_dependencies(
            requirements_path, logger=logger, auto_install=config.auto_install_deps,
        ):
            raise SystemExit(
                "No se pudieron asegurar las dependencias del pipeline -- revisa "
                "execution.log para el detalle (pip falló o --no-auto-install-deps "
                "está activo) y el comando `pip install` exacto para resolverlo a mano."
            )
    # Mirrors ERROR/CRITICAL records for the report's "Qué no se ejecutó o
    # falló" section. Warnings stay out of the report by operator request;
    # `execution.log` remains the complete runtime record. It is detached
    # before the final summary so a second in-process run never inherits
    # the first run's incidents.
    from src.utils.logging_config import IncidentCollector

    # Idempotent: drop any collector left attached by a PRIOR failed
    # `run_pipeline` call in this same process (e.g. repeated calls in a
    # test session) before adding this run's own, so incidents never leak
    # across runs sharing the process-global logger.
    for _h in list(logger.handlers):
        if isinstance(_h, IncidentCollector):
            logger.removeHandler(_h)
    incident_collector = IncidentCollector()
    logger.addHandler(incident_collector)
    from src.utils.config_file import apply_config_file, find_config_file

    _cfg_report = apply_config_file(
        config, find_config_file(config.config_file), frozenset(config.cli_explicit)
    )
    _enforce_model_training_contract(config)
    config.config_sources = dict(_cfg_report["sources"])
    logger.info("=" * 72)
    logger.info("Anomaly-detection pipeline starting")
    logger.info("Configuration file: %s | sources: %s",
                _cfg_report["path"] or "(none found)", config.config_sources)
    logger.info("Effective config: %s", asdict(config))
    ctx = observability.start_run(config=asdict(config), seed=config.seed)
    logger.info("Run ID: %s (config_hash=%s) -- structured events: %s",
                ctx.run_id, ctx.config_hash, ctx.events_path)
    from src.reporting.triaged_dashboard import write_pending_dashboard
    from src.reporting.publication_state import begin_publication_run

    begin_publication_run(ctx.run_id)
    write_pending_dashboard(os.path.join(REPORTS_DIR, "agent_triage", ctx.run_id, "cases.json"))
    observability.check(
        name="reproducibility.seed_recorded", category="reproducibility",
        definition="A fixed random seed is set for this run.",
        expected="seed is not None", severity="info",
        passed=config.seed is not None, observed=config.seed,
        evidence="PipelineConfig.seed",
    )

    # Live local view: a background HTTP server on 127.0.0.1 only (never
    # published anywhere -- no claude.ai Artifact, no network exposure
    # beyond this machine), opened in the default browser immediately so
    # progress is visible from the very first phase, not only after the run
    # ends. Best-effort: a browser/server failure must never break the run
    # it's only supposed to be showing.
    live_url = ""
    if config.live_view:
        try:
            from src.reporting import start_live_view

            live_url = start_live_view(events_path=ctx.events_path, run_id=ctx.run_id)
            logger.info("Live flow view: %s", live_url)
            import webbrowser

            webbrowser.open(live_url)
        except Exception as exc:
            logger.warning("Live flow view failed to start (%s); continuing without it.", exc)

    # Terminal dashboard. Started after the live view so it can show that URL,
    # and torn down in `main`'s finally-block so the terminal is always
    # restored -- including on Ctrl-C or an exception mid-phase.
    console_ui.start_dashboard(
        enabled=config.console_ui, run_id=ctx.run_id, live_url=live_url
    )
    console_ui.set_stat("Semilla", config.seed)
    console_ui.set_stat("Modo", "supervisado" if config.supervised else "no supervisado")

    from src.utils.champion import load_if_configured

    champion = load_if_configured(config)
    figures: list = []
    oot_excels: dict = {}
    deliverable_tables: dict = {}
    # One representative, explained OOT row per entity and detector.  Unlike
    # ``deliverable_tables`` these are not P90/P95 filtered: the dashboard's
    # P99 union can contain a VAE-only entity below IF's export threshold (or
    # vice versa), and its profile must still show both detectors' variables.
    dashboard_explanation_tables: dict = {}
    analyst_dashboard_path: Optional[str] = None
    diagnostic_suite_result: Optional[dict] = None
    sensitivity_result: Optional[dict] = None
    model_specs: dict = {}
    chart_data: dict = {"models": {}}
    # Numeric payloads behind the charts that used to be embedded PNGs. The
    # report renders 100% Plotly, so it needs the arrays rather than an image;
    # the PNGs are still written to artifacts/ as run evidence.
    chart_static: dict = {}
    # Posterior-collapse diagnostics, per model. Keyed by model so the report
    # renders them beside that model's other numbers.
    model_latent_diagnostics: dict = {}
    # Full per-feature attribution, per model -- the uncropped counterpart to
    # the top-20 SHAP/reconstruction-error figures. Exported as a workbook
    # after the interpretability phase; see attribution_export.py.
    model_attributions: dict = {}
    generated_at = datetime.now().isoformat(timespec="seconds")

    # Artifact destinations for THIS run. Locals, not the module constants:
    # a synthetic run redirects them into `_dev/` (see Phase 2) so it can never
    # overwrite the official model or tuned parameters. Bound here, before any
    # read, because assigning them later in the function would make every
    # earlier read an UnboundLocalError.
    IFOREST_MODEL = paths.IFOREST_MODEL
    VAE_MODEL = paths.VAE_MODEL
    IFOREST_BEST_PARAMS = paths.IFOREST_BEST_PARAMS
    VAE_BEST_PARAMS = paths.VAE_BEST_PARAMS
    IFOREST_STUDY_DB = paths.IFOREST_STUDY_DB
    VAE_STUDY_DB = paths.VAE_STUDY_DB

    # -- Phase 2: data ------------------------------------------------------ #
    with log_phase("Phase 2: data load/generate"):
        from src.data import drop_exact_zero_rows, load_or_generate_panel

        df, schema = load_or_generate_panel(
            data_path=config.data_path,
            time_column=config.time_column,
            entity_column=config.entity_column,
            n_individuals=config.n_individuals,
            n_periods=config.n_periods,
            seed=config.seed,
            business_columns=True,
        )
        # Set once, here, before anything reads `schema`: every phase that decides what
        # the model sees (feature building, VAE categorical sources, the exact-zero-row
        # filter below, transform diagnostics, post-training sensitivity) calls
        # `src.data.loader.key_columns(schema)` instead of keeping its own column list,
        # so this is the only place identification columns need to be resolved.
        schema.identification_columns = _resolve_identification_columns(
            config, df, logger, synthetic=bool(schema.is_synthetic))
        # Trim the dashboard display list to fields that actually exist in this
        # panel, before `build_analyst_dashboard` sees it -- an absent field is
        # dropped silently, never a permanent "No disponible" row.
        config.analyst_identity_columns = _existing_identity_columns(
            config.analyst_identity_columns, schema.identification_columns
        )
        # -- exact-zero row filter ------------------------------------------- #
        # Hard exclusion, applied to `df` itself before the chronological
        # split, any fit, and every export: a row whose input columns are
        # (almost) all a literal 0 is nearly empty, so both detectors would
        # score it as extreme (or trivially normal) for that reason alone.
        # Unlike the post-training `sensitivity_high_zero_cutoff` study in
        # Phase 9d -- which only *measures* such rows' effect on fitted
        # models -- this removes them, so nothing downstream ever sees them.
        # The helper logs rows before / dropped / after to execution.log.
        _validate_segment_column(config, df, logger)
        _apply_document_type(config, df, schema, logger)
        df, zero_filter_stats = drop_exact_zero_rows(
            df, schema, logger, cutoff=config.exact_zero_row_cutoff,
        )
        # -- second pass (human-authorised exclusion of a known pattern) ----- #
        # No-op unless --second-pass-spec is given (normally via second_pass.py,
        # which isolates the outputs). Validates the spec, removes the named
        # variables/rows BEFORE the split and every fit, and appends the
        # decision, with its reasons, to artifacts/modeling_decisions.{jsonl,md}.
        # Any problem raises SecondPassError here, before anything is fitted.
        from src.evaluation.second_pass import apply_second_pass_phase

        df, second_pass_decision = apply_second_pass_phase(config, df, schema, logger)
        entity_col = schema.entity_col or "entity_id"
        time_col = schema.time_col or "period"
        n_entities = int(df[entity_col].nunique()) if entity_col in df.columns else -1
        n_periods = int(df[time_col].nunique()) if time_col in df.columns else -1
        logger.info(
            "Panel: %d rows x %d cols; %d entities x %d periods; ground_truth=%s",
            df.shape[0], df.shape[1], n_entities, n_periods,
            schema.ground_truth_path,
        )
        console_ui.set_stat("Filas", f"{df.shape[0]:,}")
        console_ui.set_stat("Entidades", f"{n_entities:,}")
        console_ui.set_stat("Períodos", f"{n_periods:,}")
        console_ui.set_stat(
            "Filas excluidas (cero exacto)", f"{zero_filter_stats['n_rows_dropped']:,}"
        )

        # -- official vs development run ------------------------------------ #
        # A run on generated data is a rehearsal, not the real thing. Its tuned
        # parameters describe invented structure, so letting it write
        # `best_params_*.yaml` (or the model checkpoint, or the Optuna study)
        # would put development output exactly where the deployed artifacts
        # live -- and the next reader has no way to tell which is which.
        # Everything writable is redirected under `_dev/` instead; the run
        # still works end to end, it just cannot contaminate the official tree.
        official_run = not schema.is_synthetic
        if not official_run:
            IFOREST_MODEL = paths.dev_variant(IFOREST_MODEL)
            VAE_MODEL = paths.dev_variant(VAE_MODEL)
            IFOREST_BEST_PARAMS = paths.dev_variant(IFOREST_BEST_PARAMS)
            VAE_BEST_PARAMS = paths.dev_variant(VAE_BEST_PARAMS)
            IFOREST_STUDY_DB = paths.dev_variant(IFOREST_STUDY_DB)
            VAE_STUDY_DB = paths.dev_variant(VAE_STUDY_DB)
            for p in (IFOREST_MODEL, IFOREST_BEST_PARAMS, IFOREST_STUDY_DB):
                os.makedirs(os.path.dirname(p), exist_ok=True)
            logger.warning(
                "CORRIDA DE DESARROLLO (datos sintéticos): los parámetros "
                "ajustados, los modelos y los estudios de Optuna se escriben "
                "en '%s/', no en los artefactos oficiales.", paths.DEV_SEGMENT,
            )
        else:
            logger.info("Corrida OFICIAL (datos reales): los artefactos "
                        "ajustados se persisten en su ubicación definitiva.")
        IFOREST_MODEL, VAE_MODEL, champion_ignored = _champion_inputs(
            champion, df, schema, IFOREST_MODEL, VAE_MODEL, logger)
        console_ui.set_stat("Tipo de corrida",
                            "oficial" if official_run else "desarrollo (sintética)")
        observability.check(
            name="run.official", category="reproducibility",
            definition="Whether this run used real data, and therefore whether "
                       "its tuned parameters and model checkpoints are the "
                       "official ones.",
            expected="informational; synthetic runs write under _dev/",
            severity="info", passed=True,
            observed={"official": official_run,
                      "is_synthetic": schema.is_synthetic,
                      "data_path": config.data_path},
            evidence=config.data_path,
        )

        ctx.set_dataset(observability.DatasetFingerprint.from_path(config.data_path, df=df))
        observability.check(
            name="data.non_empty", category="data",
            definition="The loaded panel has at least one row and one column.",
            expected="rows > 0 and cols > 0", severity="critical",
            passed=bool(df.shape[0] > 0 and df.shape[1] > 0),
            observed={"rows": int(df.shape[0]), "cols": int(df.shape[1])},
            failure_action="Stop before preprocessing -- every downstream phase assumes a non-empty panel.",
            evidence=config.data_path,
        )

    # -- Phase 3b: assumption validation ------------------------------------ #
    # Blocking: checks `schema.entity_col`/`schema.time_col` as *inferred*
    # (not the "entity_id"/"period" display fallback above, which would mask
    # a real inference failure), duplicate panel keys, unparseable periods,
    # infinite values. Non-blocking: null rates, constant features, full-row
    # duplicates -- logged as warnings, execution continues. Must run before
    # Phase 4 (preprocessing is undefined over a panel with duplicate keys or
    # unparseable periods) and after Phase 2 (needs the loaded frame).
    with log_phase("Phase 3b: assumption validation"):
        from src.utils import assumptions

        assumptions.validate_panel(df, schema.entity_col, schema.time_col)

    # -- Phase 3a: chronological split (computed on the RAW panel) ---------- #
    # The split must be known *before* preprocessing so the estimated part of
    # the pipeline can be fitted on train rows only. It is derivable from the
    # raw frame because `keys` is just df[[entity_col, time_col]] in row order,
    # so the masks are identical either way (re-verified in Phase 5).
    #
    # Four blocks, four distinct jobs: train fits preprocessing + models,
    # validation selects hyperparameters and calibrates the alert threshold,
    # test is read exactly once at the end (model metrics/ROC-PR/threshold
    # diagnostics), and OOT -- strictly later than test, never touched by any
    # of the above -- is reserved for the Phase 9 business deliverable Excel.
    # `eval_mask` (== test_mask) and `oot_mask` are deliberately DIFFERENT
    # blocks: aliasing them (the historical behaviour) made the "OOT Excel"
    # describe the exact same rows as the reported test metrics, which is the
    # confusion `n_oot_periods` exists to remove.
    with log_phase("Phase 3a: chronological split"):
        from src.evaluation import chronological_split

        split = chronological_split(
            df, time_col=time_col,
            n_val_periods=config.n_val_periods,
            n_test_periods=config.n_test_periods,
            n_oot_periods=config.n_oot_periods,
        )
        train_mask, val_mask, test_mask = split.train_mask, split.val_mask, split.test_mask
        oot_mask, oot_periods = split.oot_mask, split.oot_periods
        # Preprocessing may only learn from train; tuning may see train+val.
        in_mask = train_mask | val_mask     # everything the models may touch
        # `eval_mask` feeds every `test_*` ROC-AUC/PR-AUC/threshold-alert
        # metric below -- historically named for this block ("test is read
        # exactly once, at the end") and kept on `test_mask` so those numbers
        # are unaffected by adding the separate `oot_mask` block above.
        eval_mask = test_mask
        eval_period_str = ", ".join(str(v)[:10] for v in np.atleast_1d(split.test_periods))
        oot_period_str = (
            ", ".join(str(v)[:10] for v in np.atleast_1d(oot_periods))
            if oot_periods.size else "(none)"
        )
        assert not np.any(test_mask & oot_mask), (
            "test_mask and oot_mask overlap -- chronological_split must guarantee "
            "OOT periods are strictly later than test periods."
        )
        person_overlap = assumptions.measure_person_overlap(
            df, entity_col, train_mask, val_mask, test_mask
        )
        logger.info(
            "Person overlap (diagnostic, not pass/fail -- see CONTEXT.md Finding #4): "
            "train/test=%.1f%%, val/test=%.1f%%, test entities never in train/val=%d",
            100.0 * (person_overlap["train_test_person_overlap"] or 0),
            100.0 * (person_overlap["val_test_person_overlap"] or 0),
            person_overlap["entities_in_test_never_seen_in_train_or_val"],
        )

    # -- Phase 4: preprocessing (diagnostics + transform) ------------------- #
    # (Preprocessing runs before ground-truth labels because the labels are
    # joined onto the keys that preprocessing produces.)
    with log_phase("Phase 4: preprocessing + statistical justification"):
        _transform_diagnostics_phase(df, train_mask, schema, config, figures, logger)

        # `fit_mask` fits the estimated stage (imputers, scalers, encoders, the
        # "auto" per-column choice) on in-time rows only, while the causal panel
        # features are still computed over the whole panel -- see the
        # `fit_transform_panel` docstring for why the naive alternative would
        # zero out every lag on exactly the OOT rows.
        X, keys, feature_names, fitted_preprocessor = _preprocess(config, df, schema, train_mask, champion)
        n_features = len(feature_names)
        from src.utils.reuse_contract import (
            input_fingerprint, save_if_training,
        )
        reuse_models = {"iforest": IFOREST_MODEL, "vae": VAE_MODEL}
        reuse_path = IFOREST_MODEL + ".inputs.json"
        reuse_fingerprint = input_fingerprint(
            X[train_mask | val_mask], feature_names,
            (fitted_preprocessor, config.seed, config.stack_iforest_into_vae, config.iforest_numeric_view,
             config.vae_categorical_representation, config.vae_standardize_input),
        )
        _validate_reuse(config, champion, reuse_path, reuse_fingerprint, reuse_models)
        console_ui.set_stat("Features", f"{n_features:,}")
        logger.info(
            "Preprocessing: %d input cols -> %d features (%d rows)",
            df.shape[1], n_features, X.shape[0],
        )

        # Per-model feature views. Categorical columns are detected purely by
        # dtype upstream (object/category -> the ColumnTransformer's `cat__`
        # branch), so a new string column in the source data is handled with
        # no code change here. The Isolation Forest is fitted on the numeric
        # view only; the VAE keeps the full matrix -- see
        # `split_matrix_for_model` for the reasoning behind the asymmetry.
        from src.preprocessing import categorical_feature_mask

        X_if, names_if, iforest_view = _iforest_view_phase(config, df, X, feature_names,
                                                           fitted_preprocessor, train_mask, logger)
        n_cat = int(categorical_feature_mask(feature_names).sum())
        logger.info(
            "Feature routing by dtype: %d categorical-derived column(s) -> "
            "Isolation Forest sees %d numeric feature(s), VAE sees all %d.",
            n_cat, len(names_if), n_features,
        )
        observability.check(
            name="data.categorical_routing", category="data",
            definition="Categorical-derived features are withheld from the Isolation "
                       "Forest and kept for the VAE, identified by source dtype.",
            expected="iforest feature count == total - categorical count",
            severity="info", passed=(len(names_if) == n_features - n_cat),
            observed={"total_features": n_features, "categorical_features": n_cat,
                      "iforest_features": len(names_if), "vae_features": n_features},
            evidence="src.preprocessing.split_matrix_for_model",
        )

    # -- Phase 3: ground-truth labels --------------------------------------- #
    with log_phase("Phase 3: ground-truth labels"):
        from src.evaluation import load_ground_truth_labels, load_ground_truth_types

        labels = load_ground_truth_labels(schema, keys)
        label_types = load_ground_truth_types(schema, keys)
        n_pos = int(labels.sum())
        if config.supervised and n_pos == 0:
            logger.warning(
                "config.supervised=True but ground truth has 0 positive labels; "
                "falling back to unsupervised evaluation -- there is nothing to supervise with."
            )
        supervised = bool(config.supervised) and n_pos > 0
        anomaly_rate = float(labels.mean()) if len(labels) else float("nan")
        logger.info(
            "Labels: %d positives / %d rows (rate=%.4f%%) -> %s evaluation (strategy=%s)",
            n_pos, len(labels), 100.0 * anomaly_rate,
            "SUPERVISED" if supervised else "UNSUPERVISED",
            "explicitly requested via --supervised" if config.supervised else "default",
        )
        console_ui.set_stat("Modo", "supervisado" if supervised else "no supervisado")
        if n_pos:
            console_ui.set_stat("Anomalías (verdad base)",
                                f"{n_pos:,} · {anomaly_rate:.2%}")

    # -- Phase 5: split verification + model-facing slices ------------------ #
    with log_phase("Phase 5: split verification"):
        # Recompute from `keys` and assert it matches the mask preprocessing was
        # actually fitted with. If preprocessing ever stops preserving row
        # order, this fails loudly instead of silently misaligning the split.
        keys_split = chronological_split(
            keys, time_col=time_col,
            n_val_periods=config.n_val_periods,
            n_test_periods=config.n_test_periods,
            n_oot_periods=config.n_oot_periods,
        )
        if not np.array_equal(keys_split.train_mask, train_mask):
            n_disagree = int(np.sum(keys_split.train_mask != train_mask))
            raise assumptions.LeakageAssumptionError(
                f"Split recomputed from `keys` disagrees with the mask preprocessing "
                f"was actually fitted with on {n_disagree} row(s) -- preprocessing did "
                f"not preserve row order, so `fit_mask` may have fitted estimators on "
                f"rows the split intends as validation/test.",
                check="leakage.split_row_order_preserved",
                observed={"n_disagreeing_rows": n_disagree, "total_rows": len(train_mask)},
            )
        if not np.array_equal(keys_split.oot_mask, oot_mask):
            n_disagree = int(np.sum(keys_split.oot_mask != oot_mask))
            raise assumptions.LeakageAssumptionError(
                f"OOT split recomputed from `keys` disagrees with the mask scoring will "
                f"use on {n_disagree} row(s) -- the OOT business deliverable would no "
                f"longer be guaranteed disjoint from test.",
                check="leakage.oot_split_row_order_preserved",
                observed={"n_disagreeing_rows": n_disagree, "total_rows": len(oot_mask)},
            )
        # Models see train+val; `valid_local` marks the validation rows *within*
        # that slice, which is what tune_* uses as its held-out block.
        # `X_in` is the Isolation Forest's slice: numeric-only view, in-time rows.
        # The VAE's slice is taken from the full matrix in Phase 7.
        X_in = X_if[in_mask]
        labels_in = labels[in_mask]
        valid_local = val_mask[in_mask]
        entities_in = (
            keys[entity_col].to_numpy()[in_mask] if entity_col in keys.columns else None
        )
        logger.info(
            "Model input: %d rows (train %d + val %d) | test rows=%d (period(s)=%s) | "
            "OOT deliverable rows=%d (period(s)=%s)",
            int(in_mask.sum()), int(train_mask.sum()), int(val_mask.sum()),
            int(eval_mask.sum()), eval_period_str,
            int(oot_mask.sum()), oot_period_str,
        )

    # -- Phase 5b: reviewed labels + gate 4.5, BEFORE tuning ----------------- #
    # The labels file is read here (not only in Phase 8c) because gate 4.5 decides
    # whether the IF tuner may select hyper-parameters against reviewed labels --
    # the only real signal available. Labels reach the tuner as a held-out target
    # for the validation months only (never as training data). Any failure or a
    # red gate leaves tuning label-free; Phase 8c reuses this same load.
    event_prepared = None
    tuning_labels = {"y": None, "used": False, "reason": "not evaluated"}
    if config.run_event_supervision and config.tune and config.tune_with_labels != "off" \
            and not supervised:
        with log_phase("Phase 5b: reviewed labels for tuning (gate 4.5)"):
            try:
                from src.evaluation.event_labels import LabelSpec
                from src.evaluation.event_supervision import (
                    labels_for_tuning,
                    prepare_event_labels,
                )

                event_prepared = prepare_event_labels(
                    cfg=_event_supervision_config(config), schema=schema, keys=keys,
                    masks={"train": train_mask, "val": val_mask,
                           "test": test_mask, "oot": oot_mask},
                )
                tuning_labels = labels_for_tuning(
                    event_prepared, in_mask=in_mask, val_mask=val_mask,
                    min_positive_rows=config.tune_min_positive_rows,
                )
            except Exception as exc:  # noqa: BLE001 - labels are optional, never block tuning
                event_prepared = None
                tuning_labels = {"y": None, "used": False, "reason": f"labels step failed: {exc}"}
                logger.warning("Reviewed labels for tuning failed (%s); tuning stays label-free.", exc)
            logger.info(
                "Tuning objective: %s (%s)",
                "reviewed labels (AP on validation months)" if tuning_labels["used"] else "label-free (tail_separation)",
                tuning_labels["reason"],
            )
            observability.check(
                name="tuning.objective_source", category="training",
                definition="Which signal selects the IF hyper-parameters: reviewed labels "
                           "(only when gate 4.5 authorises them) or the label-free proxy.",
                expected="labels used only when authorised by gate 4.5 and enough validation positives",
                severity="info", passed=True,
                observed={k: v for k, v in tuning_labels.items() if k != "y"},
                evidence="src.evaluation.event_supervision.labels_for_tuning",
            )

    # -- Phase 6: Isolation Forest ------------------------------------------ #
    with log_phase("Phase 6: Isolation Forest"):
        from src.models import (
            IsolationForestDetector,
            plot_score_distribution,
            tune_iforest,
        )

        # Blocking gate: validates the *fallback* config (used verbatim when
        # --no-tune); a bad contamination value here would otherwise surface
        # only much later as a silently-wrong threshold.
        assumptions.validate_iforest_config(
            contamination=config.iforest_params.get("contamination", 0.005),
            n_estimators=config.iforest_params.get("n_estimators", 300),
            max_samples=config.iforest_params.get("max_samples", 4096),
        )
        assumptions.validate_matrix_for_fit(X_in, "iforest")

        # Absolute `max_samples` never exceeds the rows the forest is fitted on.
        fallback_if_params = dict(config.iforest_params)
        if isinstance(fallback_if_params.get("max_samples"), int):
            fallback_if_params["max_samples"] = min(fallback_if_params["max_samples"], X_in.shape[0])

        if_detector = None
        if_tuning_ok = False
        if config.tune:
            try:
                # Priority: explicit ground truth (--supervised) > reviewed labels
                # authorised by gate 4.5 > label-free tail_separation.
                if supervised:
                    tune_y, tune_label_source = labels_in, "ground_truth"
                elif tuning_labels["used"]:
                    tune_y, tune_label_source = tuning_labels["y"], "reviewed_labels"
                else:
                    tune_y, tune_label_source = None, "labels"
                tune_iforest(
                    X_in,
                    n_trials=config.iforest_trials,
                    y=tune_y,
                    label_source=tune_label_source,
                    random_state=config.seed,
                    # Passed explicitly, not left to the module defaults: on a
                    # synthetic run these point under `_dev/`.
                    best_params_path=IFOREST_BEST_PARAMS,
                    model_out=IFOREST_MODEL,
                    storage="sqlite:///" + IFOREST_STUDY_DB.replace("\\", "/"),
                    # Temporal holdout: trials are scored on the validation
                    # MONTHS, which is what deployment looks like. `groups` is
                    # kept as the fallback for callers with no time split.
                    valid_mask=valid_local,
                    groups=entities_in,
                    feature_names=names_if,
                    # Only the deployed detector's operating point; it does not
                    # take part in model selection.
                    contamination=config.iforest_params.get("contamination", 0.005),
                    n_estimators=config.iforest_params.get("n_estimators", 300),
                    max_samples_range=tuple(config.iforest_max_samples_range),
                    max_features_range=tuple(config.iforest_max_features_range),
                    bootstrap=bool(config.iforest_params.get("bootstrap", False)),
                    # See the comment on `iforest_selection_top_k` above for exactly
                    # what this step guarantees and what it costs.
                    selection_top_k=config.iforest_selection_top_k,
                    noise_seeds=config.iforest_noise_seeds,
                    holdout_frac=config.iforest_holdout_frac,
                    early_stopping_patience=config.iforest_tuning_early_stopping["patience"],
                    early_stopping_min_delta=config.iforest_tuning_early_stopping["min_delta"],
                    early_stopping_min_trials=config.iforest_tuning_early_stopping["min_trials"],
                )
                if_detector = IsolationForestDetector.load(IFOREST_MODEL)
                if_tuning_ok = True
            except Exception as exc:
                logger.error(
                    "iForest tuning/load failed (%s); fitting the default detector %s.",
                    exc, {k: fallback_if_params[k] for k in ("n_estimators", "max_samples", "max_features")},
                )
            observability.check(
                name="tuning.iforest_completed", category="training",
                definition="The IF tuning study finished and its refit model was loaded.",
                expected="tuning completes; otherwise the run falls back to the default forest",
                severity="warning", passed=if_tuning_ok,
                observed={"tuned": if_tuning_ok, "fallback_params": fallback_if_params},
                failure_action="The default forest was used; its parameters are recorded, and any "
                               "stale best-params YAML from an earlier run is ignored.",
                evidence=IFOREST_BEST_PARAMS,
            )
        if if_detector is None and config.reuse_trained:
            if not os.path.isfile(IFOREST_MODEL):
                raise RuntimeError(
                    f"--reuse-trained: no saved Isolation Forest at {IFOREST_MODEL!r}. "
                    "Run `python main.py` once without --reuse-trained first so it exists."
                )
            if_detector = IsolationForestDetector.load(IFOREST_MODEL)
            n_expected = getattr(if_detector.model_, "n_features_in_", None)
            if n_expected is not None and X_in.shape[1] != n_expected:
                raise ValueError(
                    f"the saved Isolation Forest expects {n_expected} features; the current "
                    f"preprocessing produced {X_in.shape[1]}. The data or preprocessing "
                    "config changed since it was trained -- rerun without --reuse-trained."
                )
            if_tuning_ok = True
            logger.info("--reuse-trained: loaded Isolation Forest from %s (no fit/tune this run).", IFOREST_MODEL)
        if if_detector is None:
            if_detector = IsolationForestDetector(
                random_state=config.seed, **fallback_if_params
            )
            if_detector.fit(X_in)
            if_detector.save(IFOREST_MODEL)

        if_scores = if_detector.score_samples(X_if)
        # Loaded detector parameters are authoritative for every execution
        # mode, including reuse after a no-tune run with an older YAML present.
        from src.utils.reuse_contract import iforest_parameters
        if_best_params = iforest_parameters(if_detector)
        _add_fig(
            figures,
            "Isolation Forest score distribution",
            plot_score_distribution(
                if_scores, y=(labels if supervised else None), filename="iforest_scores.png"
            ),
        )

    # -- Phase 6c: IF P95 checkpoint export (gate) --------------------------- #
    # Not wrapped in a lenient try/except on purpose: `export_p95_checkpoint`
    # raises `ArtifactGenerationError` (unblocked, propagates) on any
    # validation failure, and by not catching it here the VAE genuinely does
    # not start when this gate fails -- the non-negotiable constraint this
    # phase exists to enforce.
    with log_phase("Phase 6c: IF P95 checkpoint export"):
        from src.evaluation import export_p95_checkpoint

        p95_path, p95_table, p95_threshold = export_p95_checkpoint(
            df, if_scores,
            in_mask=in_mask, schema=schema,
            split_masks={"train": train_mask, "val": val_mask, "test": test_mask, "oot": oot_mask},
            percentile=config.p95_percentile, model_name="iforest",
        )
        logger.info(
            "IF P95 checkpoint: %d/%d rows >= threshold %.6f -> %s",
            len(p95_table), len(df), p95_threshold, p95_path,
        )

    # -- Phase 6d: IF OOT export (validation, stacked mode only) ------------ #
    # Answers a concrete risk of stacking: once the forest's score becomes
    # just one input feature to the VAE, the VAE's own ranking could in
    # principle "lose" OOT individuals the forest alone would have flagged.
    # Exported here -- right after the forest is fit, before its score is
    # folded into the VAE's matrix below -- so it reflects the forest alone,
    # not the stacked model. Only meaningful when stacking would otherwise
    # hide IF's own queue entirely (`"iforest" not in
    # config.deliverable_models`); in parallel mode IF already ships this
    # exact export via Phase 9's per-model loop, so doing it again here would
    # just recompute and overwrite an identical file.
    if config.stack_iforest_into_vae:
        with log_phase("Phase 6d: IF OOT export (validation)"):
            try:
                from src.evaluation import (
                    build_scored_frame,
                    calibrate_threshold,
                    export_oot_top_anomalies,
                )

                # Calibrated on validation only, exactly like Phase 8b does
                # per model later -- this is the forest's own threshold, not
                # borrowed from the VAE.
                if_cal = calibrate_threshold(
                    if_scores[val_mask],
                    method=config.threshold_method,
                    percentile=config.threshold_percentile,
                    target_far=config.threshold_target_far,
                )
                if_scored_df = build_scored_frame(df, keys, if_scores, schema)
                try:
                    if oot_mask.any():
                        from src.interpretability import explain_rows_iforest

                        # Explain highest-score-first (see `_oot_rows_by_score_desc`):
                        # a budget cut-off then drops the least anomalous rows, not an
                        # arbitrary panel-order prefix unrelated to who gets reviewed.
                        priority_idx = _oot_rows_by_score_desc(oot_mask, if_scores)
                        top_vars = explain_rows_iforest(
                            if_detector, X_if[priority_idx], feature_names=names_if,
                        )
                        if_scored_df.loc[if_scored_df.index[priority_idx], "top_5_variables"] = top_vars
                        dashboard_explanation_tables["iforest"] = (
                            if_scored_df.loc[oot_mask]
                            .sort_values("anomaly_score", ascending=False)
                            .drop_duplicates(schema.entity_col or "entity_id", keep="first")
                            .reset_index(drop=True)
                        )
                except Exception as exc:  # noqa: BLE001 - never block this export
                    logger.warning(
                        "[iforest] per-row explanation for the OOT validation "
                        "export failed (%s); continuing without it.", exc,
                    )
                if_oot_path, if_oot_table = export_oot_top_anomalies(
                    if_scored_df, schema,
                    min_percentile=(None if config.top_n is not None
                                    else config.oot_min_percentile),
                    top_n=config.top_n, top_fraction=config.top_fraction,
                    model_name="iforest", n_oot_periods=config.n_oot_periods,
                    threshold=if_cal["threshold"],
                )
                oot_excels["iforest"] = if_oot_path
                deliverable_tables["iforest"] = if_oot_table
                logger.info(
                    "IF OOT validation export (pre-stacking, threshold=%.6f) -> %s "
                    "(%d rows). Compare against the VAE's stacked queue to check "
                    "whether stacking dropped individuals the forest alone flags.",
                    if_cal["threshold"], if_oot_path, len(if_oot_table),
                )
                _if_oot_ok = (os.path.isfile(if_oot_path)
                             and os.path.getsize(if_oot_path) > 0)
                observability.check(
                    name="artifact.oot_excel_written[iforest_validation]",
                    category="artifact",
                    definition="The Isolation Forest's own pre-stacking OOT "
                               "risk-ranked Excel exists and is non-empty, so it "
                               "can be compared against the VAE's stacked queue.",
                    expected="file exists and size_bytes > 0", severity="warning",
                    passed=_if_oot_ok,
                    observed={"path": if_oot_path,
                              "size_bytes": os.path.getsize(if_oot_path) if _if_oot_ok else 0,
                              "rows": int(len(if_oot_table))},
                    failure_action="Best-effort validation artifact; the P95 "
                                   "checkpoint above and the VAE's own OOT "
                                   "deliverable below are unaffected.",
                    evidence=if_oot_path,
                )
            except Exception as exc:  # noqa: BLE001 - never block stacking/VAE below
                logger.warning(
                    "IF OOT validation export failed (%s); the P95 checkpoint "
                    "above and the VAE deliverable below are unaffected.", exc,
                )

    # -- Phase 6b: IF -> VAE stacking --------------------------------------- #
    # The forest's score becomes an extra column of the matrix the VAE trains
    # on, so the VAE models the normal manifold *including* how isolated the
    # forest finds each row.
    X_vae, vae_feature_names = X, feature_names
    stack_info = None
    # -- VAE view. IF keeps its own matrix (`X_if`, one-hot withheld). `onehot`: the VAE gets the
    # full matrix as before. `embedding`: continuous + binary columns taken from the same causal
    # preprocessing, plus ONE integer index per categorical variable (MISSING / UNKNOWN tokens;
    # vocabularies learned on the train rows only) -- no one-hot column enters the VAE.
    vae_layout = vae_builder = vae_mixed_cfg = None
    _stack_scaler = stack_detector = None
    if config.vae_categorical_representation == "embedding":
        with log_phase("Phase 6a: VAE mixed-type view (embeddings)"):
            from src.preprocessing.mixed_view import (
                MixedViewBuilder,
                MixedViewConfig,
                assert_no_onehot,
                categorical_sources,
            )

            vae_mixed_cfg = _mixed_vae_config(config)
            vae_builder = MixedViewBuilder(MixedViewConfig(
                min_frequency=config.rare_min_frequency,
                unknown_category_policy=config.vae_unknown_category_policy,
                missing_category_policy=config.vae_missing_category_policy,
            ))
            X_vae = vae_builder.fit_transform(df, X, feature_names, train_mask, categorical_sources(df, schema))
            vae_layout = vae_builder.layout
            vae_feature_names = list(vae_layout.columns)
            assert_no_onehot(vae_layout)
            logger.info(
                "VAE view: %d columns (%d numeric, %d binary, %d categorical index) "
                "instead of %d one-hot-expanded columns; cardinalities %s; layout %s",
                vae_layout.n_columns, len(vae_layout.names("num")), len(vae_layout.names("bool")),
                len(vae_layout.names("cat")), len(feature_names),
                {s.name: s.cardinality for s in vae_layout.cat_specs()}, vae_layout.fingerprint(),
            )
            observability.check(
                name="vae.no_onehot_input", category="data",
                definition="No one-hot dummy column enters the VAE: every categorical variable is one index column.",
                expected="no cat__ column with a role other than 'cat'", severity="critical", passed=True,
                observed={"columns": vae_layout.n_columns, "categorical_variables": len(vae_layout.names("cat")),
                          "onehot_columns_replaced": int(sum(n.startswith("cat__") for n in feature_names))},
                evidence="src/preprocessing/mixed_view.py",
            )
    if config.stack_iforest_into_vae:
        with log_phase("Phase 6b: IF -> VAE stacking"):
            from src.models import build_stacked_matrix, score_shift_report

            # The stacked feature comes from a forest fitted on TRAIN ONLY.
            # `if_detector` above was refit on train+val (correct for its own
            # ranking), but a column that is in-sample over train+val would let
            # the VAE's threshold — calibrated on val — see a distribution the
            # forest had already memorised.
            stack_detector = IsolationForestDetector(
                random_state=config.seed, n_jobs=-1,
                **{k: v for k, v in (if_best_params or {}).items()
                   if k in {"n_estimators", "max_samples", "max_features",
                            "contamination", "bootstrap"}}
            )
            # Same numeric-only view the main forest uses -- a stacked score
            # produced from a different feature set than the forest being
            # reported would not be the same quantity.
            stack_detector.fit(X_if[train_mask])
            stack_scores = stack_detector.score_samples(X_if)

            stack_info = score_shift_report(
                stack_scores, train_mask,
                {"validation": val_mask, "test": test_mask, "oot": oot_mask},
            )
            if vae_layout is None:
                stacked = build_stacked_matrix(
                    X, stack_scores, fit_mask=train_mask, feature_names=feature_names,
                )
                X_vae, vae_feature_names = stacked.X, stacked.feature_names
                _stack_score_name = stacked.score_name
                _stack_scaler = stacked.scaler
            else:
                # Mixed matrix: only the appended score is standardised (train rows only); the
                # category indices and binary flags must stay as they are.
                from sklearn.preprocessing import StandardScaler
                from src.models.stacking import DEFAULT_SCORE_FEATURE

                _stack_scaler = StandardScaler().fit(np.asarray(stack_scores, float)[train_mask].reshape(-1, 1))
                col = _stack_scaler.transform(np.asarray(stack_scores, float).reshape(-1, 1)).astype(np.float32)
                X_vae = np.hstack([X_vae, col])
                _stack_score_name = DEFAULT_SCORE_FEATURE
                vae_layout = vae_layout.with_extra_numeric(_stack_score_name)
                vae_feature_names = list(vae_layout.columns)
            logger.info(
                "VAE input: %d columns (last column = %r)", X_vae.shape[1], _stack_score_name,
            )

    # Parallel / fusion: same train-fitted standardisation the stacked matrix
    # always had, without the forest column (no-op when stacking or embedding).
    X_vae, _vae_input_scaler = _standardise_vae_input(config, X_vae, train_mask, vae_layout, logger, champion)

    # -- Phase 7: VAE ------------------------------------------------------- #
    with log_phase("Phase 7: VAE"):
        from src.models import (
            VAEDetector,
            plot_latent_space,
            plot_reconstruction_error,
            tune_vae,
        )

        X_vae_in = X_vae[in_mask]
        assumptions.validate_matrix_for_fit(X_vae_in, "vae")
        vae_detector = None
        vae_tuning_ok = False
        # Architecture the run is configured for: a checkpoint of the other one is REJECTED on load.
        _vae_arch = "mixed_v1" if vae_layout is not None else "onehot_v1"
        _vae_fp = None if vae_layout is None else vae_mixed_cfg.fingerprint(vae_layout)
        _vae_kwargs = {} if vae_layout is None else {"layout": vae_layout, "mixed_config": vae_mixed_cfg}
        if config.tune:
            try:
                tune_vae(
                    X_vae_in,
                    n_trials=config.vae_trials,
                    # Ground truth (--supervised) > reviewed labels authorised by gate 4.5 (partial: NaN =
                    # unknown, validation months only) > label-free ELBO.
                    y=(labels_in if supervised else (tuning_labels["y"] if tuning_labels["used"] else None)),
                    label_source=("ground_truth" if supervised else "reviewed_labels"),
                    max_epochs=config.vae_epochs,
                    random_state=config.seed,
                    # Explicit, so a synthetic run writes under `_dev/`.
                    best_params_path=VAE_BEST_PARAMS,
                    model_out=VAE_MODEL,
                    storage="sqlite:///" + VAE_STUDY_DB.replace("\\", "/"),
                    # Same temporal holdout as the iForest: trials, early
                    # stopping and best-epoch selection all judged on the
                    # validation months.
                    valid_mask=valid_local,
                    early_stopping_patience=config.vae_tuning_early_stopping["patience"],
                    early_stopping_min_delta=config.vae_tuning_early_stopping["min_delta"],
                    early_stopping_min_trials=config.vae_tuning_early_stopping["min_trials"],
                    feature_names=vae_feature_names,
                    # Review R-04: the tuned VAE ships only if it beats this default
                    # by > 1 paired SE on the validation months; the gain is logged.
                    reference_params=config.vae_params,
                    **_vae_kwargs,
                )
                vae_detector = VAEDetector.load(VAE_MODEL, expect_architecture=_vae_arch,
                                                expect_fingerprint=_vae_fp)
                vae_tuning_ok = True
            except Exception as exc:
                logger.error(
                    "VAE tuning/load failed (%s); fitting the default detector.", exc
                )
            observability.check(
                name="tuning.vae_completed", category="training",
                definition="The VAE tuning study finished and its refit model was loaded.",
                expected="tuning completes; otherwise the run falls back to the default VAE",
                severity="warning", passed=vae_tuning_ok,
                observed={"tuned": vae_tuning_ok},
                failure_action="The default VAE was used; a best-params YAML left by an "
                               "earlier run is ignored.",
                evidence=VAE_BEST_PARAMS,
            )
        if vae_detector is None and config.reuse_trained:
            if not os.path.isfile(VAE_MODEL):
                raise RuntimeError(
                    f"--reuse-trained: no saved VAE at {VAE_MODEL!r}. "
                    "Run `python main.py` once without --reuse-trained first so it exists."
                )
            # `expect_architecture`/`expect_fingerprint` make this loud, not silent, if the
            # data/preprocessing config changed since the checkpoint was written: a mismatch
            # raises IncompatibleCheckpointError here instead of scoring with a stale layout.
            vae_detector = VAEDetector.load(VAE_MODEL, expect_architecture=_vae_arch, expect_fingerprint=_vae_fp)
            vae_tuning_ok = True
            logger.info("--reuse-trained: loaded VAE from %s (no fit/tune this run).", VAE_MODEL)
        if vae_detector is None:
            vae_detector = VAEDetector(
                random_state=config.seed, epochs=config.vae_epochs, **config.vae_params, **_vae_kwargs
            )
            # `valid_mask=valid_local` is NOT optional here. Without it `fit`
            # falls back to a shuffled 10% split, which in a panel draws its
            # validation rows from every period -- including ones later than
            # the rows it trains on. Early stopping and best-epoch selection
            # would then be judged on the future. The tuned path above already
            # passes it; omitting it here made the two paths disagree on
            # something load-bearing, and left `--no-tune` (a documented mode)
            # silently leaking.
            vae_detector.fit(X_vae_in, valid_mask=valid_local)
            vae_detector.save(VAE_MODEL)

        vae_scores = vae_detector.score_samples(X_vae)
        vae_best_params = vae_detector._arch_config()
        _add_fig(
            figures,
            "VAE reconstruction-error distribution",
            plot_reconstruction_error(
                vae_scores, y=(labels if supervised else None), filename="vae_recon.png"
            ),
        )
        try:
            _add_fig(
                figures,
                "VAE latent space",
                plot_latent_space(
                    vae_detector, X_vae, y=(labels if supervised else None)
                ),
            )
        except Exception as exc:
            logger.warning("plot_latent_space failed (%s); continuing.", exc)

        verdict = {}
        # -- Posterior-collapse gate ---------------------------------------- #
        # The one VAE failure this pipeline could not previously see. The
        # anomaly score IS the reconstruction error, so a decoder that has
        # learned to ignore the latent code still emits finite scores, still
        # ranks rows, and still writes a populated best_params.yaml -- the run
        # looks healthy end to end while the score has stopped meaning
        # anything. Measured here (right after the fit, on the matrix the model
        # was actually fitted on) rather than in Phase 10, so a collapsed model
        # is flagged before its scores are used for the Excel deliverable.
        try:
            from src.models import collapse_verdict
            from src.evaluation.model_acceptance import measure_training_health

            latent_diag = measure_training_health(vae_detector, X_vae, in_mask)
            verdict = collapse_verdict(latent_diag)
            model_latent_diagnostics["vae"] = {**latent_diag, **verdict}
            logger.info(
                "VAE latent health: %d/%d active units (delta=%.3g), mean KL=%.4f -- %s",
                latent_diag["active_units"], latent_diag["latent_dim"],
                latent_diag["delta"], latent_diag["mean_kl"], verdict["reason"],
            )
            console_ui.set_stat(
                "vae dims. latentes activas",
                f"{latent_diag['active_units']}/{latent_diag['latent_dim']}",
            )
            observability.check(
                name="vae.posterior_collapse", category="training",
                definition="The VAE's latent space has enough active dimensions "
                           "(A_j = Var_x(E_q[z_j|x]) > delta, Burda et al. 2016) "
                           "for the reconstruction error to remain a meaningful "
                           "anomaly score.",
                expected=f"active_fraction >= 1/3 and not degenerate "
                         f"(delta={latent_diag['delta']})",
                severity="critical" if verdict["severity"] == "critical" else "warning",
                passed=not verdict["collapsed"],
                observed={k: latent_diag[k] for k in
                          ("active_units", "inactive_units", "latent_dim",
                           "active_fraction", "mean_kl", "delta")},
                failure_action="The VAE score is no longer discriminative -- retune "
                               "with a lower beta or a smaller latent_dim before "
                               "trusting its OOT queue.",
                evidence="src/models/vae.py::latent_diagnostics",
            )
        except Exception as exc:  # noqa: BLE001 - acceptance below rejects unknown health
            verdict = {}
            logger.warning("VAE latent acceptance diagnostics failed (%s); publication will be blocked.", exc)

        from src.evaluation.model_acceptance import require_acceptable_health
        require_acceptable_health(verdict)
    save_if_training(config.reuse_trained, reuse_path, reuse_fingerprint, reuse_models)

    # -- Phases 8-10 per model: evaluation, OOT export, interpretability ---- #
    # Each detector carries the matrix it was actually fitted on: under
    # stacking the VAE lives in a wider space than the forest, and its
    # unsupervised metrics / embeddings / interpretability must use that one.
    models = {
        "iforest": (if_detector, if_scores, if_best_params, X_if, names_if),
        "vae": (vae_detector, vae_scores, vae_best_params, X_vae, vae_feature_names),
    }
    # Score fusion (default): a third, shipped "model" built from the two scores.
    models.update(_fusion_entry(config, models, val_mask, logger, oot_mask,
                                extra_members=_optional_members(config, df, schema, X_if, names_if, train_mask,
                                                                logger, champion)))
    _save_champion_candidate(config, schema, df, os.path.dirname(IFOREST_MODEL), logger, run_id=ctx.run_id,
                             preprocessor=fitted_preprocessor, vae_input_scaler=_vae_input_scaler,
                             feature_names=feature_names, train_mask=train_mask,
                             extra_detectors=_fitted_extras(models))
    _apply_own_history_lane(config, models, df, schema, oot_mask, logger)
    _apply_pattern_lane(config, models, df, schema, train_mask, oot_mask, logger)
    # VAE vs ECOD side by side on every run (user's choice, 2026-11-30); never changes the queue.
    comparison_result = _detector_comparison_phase(models, train_mask, val_mask, oot_mask, keys, schema,
                                                   labels, logger)
    # How a NEW frame reaches each detector on the scale it was trained on (sensitivity, 9.8 check).
    scoring_context = _scoring_context(config, stack_detector, _stack_scaler, _vae_input_scaler,
                                       iforest_view, vae_builder)
    # Ledger 9.8: re-check the IF view and the VAE-vs-ECOD choice on THIS panel (planted anomalies).
    default_check_result = _default_check_phase(config, dict(df=df, schema=schema, train_mask=train_mask, val_mask=val_mask,
                                      preprocessor=fitted_preprocessor, feature_names=feature_names,
                                      if_detector=if_detector, vae_detector=vae_detector,
                                      scoring_context=scoring_context), logger, figures)
    detector_evidence = _detector_evidence(comparison_result, default_check_result, labels, schema, logger)
    fusion_review = _fusion_rule_review(config, models, {"val": val_mask, "test": test_mask, "oot": oot_mask},
                                        event_prepared, logger)
    _add_figs(figures, _review_figures(fusion_review, models, oot_mask))
    # Gap review item 3 / R-07: where the shipped queue errs, next to a random audit draw below its cut.
    _error_taxonomy_phase(config, models, df, keys, schema, oot_mask, ctx.run_id, logger)
    # Headline "flagged for review" count for the report's hero figure --
    # deliberately NOT the ground-truth positive count (`n_pos` above): that
    # answers "how many are truly anomalous," which is unknowable on real,
    # unlabeled data and is exactly why this number came back 0 on a real
    # run with no ground-truth file. Set from the deliverable model's own
    # OOT export below (last deliverable processed wins, i.e. the VAE's
    # under stacking or in parallel mode, since it always runs last in this
    # loop) and left None if no deliverable ran, so Phase 11 can fall back
    # to the ground-truth count rather than showing nothing.
    oot_review_count: Optional[int] = None
    oot_review_rate: Optional[float] = None

    for name, (detector, scores, best_params, X_model, names_model) in models.items():
        # -- Phase 8: evaluation -------------------------------------------- #
        with log_phase(f"Phase 8: evaluation [{name}]"):
            from src.evaluation import plot_embedding, plot_roc_pr

            X_metric = _metric_matrix(detector, X_model)
            metrics = _model_metrics(
                supervised, labels, scores, eval_mask, X_metric, label_types=label_types
            )
            model_specs[name] = {"best_params": best_params, "metrics": metrics}
            if name in model_latent_diagnostics:
                model_specs[name]["latent_health"] = model_latent_diagnostics[name]
            # Headline KPIs for the console dashboard, published the moment
            # each model's evaluation finishes rather than only at the end.
            if supervised and metrics.get("test_roc_auc") is not None:
                console_ui.set_stat(
                    f"{name} ROC-AUC / PR-AUC (test)",
                    f"{metrics['test_roc_auc']:.3f} / {metrics.get('test_pr_auc', float('nan')):.3f}",
                )
            else:
                sil, ch = metrics.get("unsup_silhouette"), metrics.get("unsup_calinski_harabasz")
                if sil is not None:
                    console_ui.set_stat(f"{name} Silhouette / CH", f"{sil:.3f} / {ch:.1f}")
            # Chart inputs. Labels are attached ONLY when the run is actually
            # supervised: this pipeline's default strategy is unsupervised, and
            # a report that quietly showed ROC/PR against ground truth would be
            # claiming an evaluation the run did not perform. In the default
            # mode the report gets scores + threshold and nothing label-derived.
            #
            # `true_oot_entity_scores` is deliberately NOT `scores[eval_mask]`:
            # `eval_mask` is the test block (see the Phase 3a comment on why
            # `eval_mask`/`oot_mask` are kept distinct), and it is not
            # deduplicated by entity -- an entity can appear more than once
            # when `n_oot_periods > 1`. This dict is keyed by `entity_id` and
            # holds each entity's max score across the genuine OOT window,
            # the same dedup Phase 9's `export_oot_top_anomalies` applies --
            # so the model-agreement chart below describes the exact same
            # population as the alert queue: one row per real individual,
            # drawn only from held-out OOT rows.
            oot_ids = keys[entity_col].to_numpy()[oot_mask]
            oot_entity_scores = scores[oot_mask]
            true_oot_entity_scores: dict = {}
            for eid, sc in zip(oot_ids, oot_entity_scores):
                k = str(eid)
                prev = true_oot_entity_scores.get(k)
                if prev is None or sc > prev:
                    true_oot_entity_scores[k] = float(sc)

            chart_data["models"][name] = {
                "oot_scores": [float(v) for v in scores[eval_mask]],
                "oot_labels": ([int(v) for v in labels[eval_mask]] if supervised else None),
                "true_oot_entity_scores": true_oot_entity_scores,
                "metrics": metrics,
                "supervised": bool(supervised),
            }

            test_by_type = metrics.get("test_by_type") or {}
            for type_name in sorted(k for k in test_by_type if k != "__overall__"):
                block = test_by_type[type_name]
                logger.info(
                    "[%s] Test-block recall by type -- %-11s n_pos=%3d  recall@1%%=%.3f  "
                    "recall@5%%=%.3f  recall@10%%=%.3f  mean_pctile=%.3f",
                    name, type_name, int(block["n_positive"]),
                    block["recall_at_1pct"], block["recall_at_5pct"],
                    block["recall_at_10pct"], block["mean_score_percentile"],
                )

            try:
                _add_fig(
                    figures,
                    f"{name} PCA embedding",
                    plot_embedding(
                        X_metric, scores, method="pca",
                        y=(labels if supervised else None),
                        filename=f"embedding_{name}_pca.png",
                    ),
                )
            except Exception as exc:
                logger.warning("plot_embedding(pca) failed for %s (%s).", name, exc)
            try:  # UMAP is optional; falls back internally but guard the import too
                emb_path, emb_data = plot_embedding(
                    X_metric, scores, method="umap",
                    y=(labels if supervised else None),
                    filename=f"embedding_{name}_umap.png",
                    return_data=True,
                )
                _add_fig(figures, f"{name} UMAP embedding", emb_path)
                # UMAP (not PCA) feeds the interactive chart: it preserves local
                # neighbourhood structure, which is what the plot is read for.
                chart_static[f"embedding_{name}"] = emb_data
            except Exception as exc:
                logger.warning("plot_embedding(umap) failed for %s (%s).", name, exc)
            if supervised:
                try:
                    _add_fig(
                        figures,
                        f"{name} ROC/PR (OOT)",
                        plot_roc_pr(
                            labels[eval_mask], scores[eval_mask],
                            filename=f"roc_pr_{name}.png",
                        ),
                    )
                except Exception as exc:
                    logger.warning("plot_roc_pr failed for %s (%s).", name, exc)

        # -- Phase 8b: threshold calibration (on VALIDATION only) ----------- #
        with log_phase(f"Phase 8b: threshold calibration [{name}]"):
            from src.evaluation import calibrate_threshold

            # The cut-off is fitted on the validation months and only ever
            # applied to test. Calibrating on test would be reporting the best
            # threshold in hindsight -- a leak no deployed system can reproduce.
            cal = calibrate_threshold(
                scores[val_mask],
                method=config.threshold_method,
                percentile=config.threshold_percentile,
                target_far=config.threshold_target_far,
            )
            model_specs[name]["threshold"] = cal
            _add_figs(figures, _alert_rate_figure(name, scores, cal, test_mask | oot_mask, keys, schema))
            if name in chart_data["models"]:
                chart_data["models"][name]["threshold"] = cal["threshold"]
            test_scores = scores[eval_mask]
            n_alerts = int((test_scores >= cal["threshold"]).sum()) if np.isfinite(cal["threshold"]) else 0
            model_specs[name]["metrics"]["threshold_value"] = cal["threshold"]
            model_specs[name]["metrics"]["threshold_method"] = cal["method"]
            model_specs[name]["metrics"]["test_alert_count"] = float(n_alerts)
            model_specs[name]["metrics"]["test_alert_rate"] = (
                float(n_alerts) / len(test_scores) if len(test_scores) else float("nan")
            )
            logger.info(
                "[%s] threshold=%.6f (%s, calibrated on %d validation rows) -> "
                "%d/%d test rows alert (%.2f%%)",
                name, cal["threshold"], cal["method"], int(val_mask.sum()),
                n_alerts, len(test_scores),
                100.0 * n_alerts / max(len(test_scores), 1),
            )
            console_ui.set_stat(
                f"Alertas OOT [{name}]",
                f"{n_alerts:,} · {100.0 * n_alerts / max(len(test_scores), 1):.2f}%",
            )

        # -- Phase 9: top-N risk-ranked Excel deliverable ------------------- #
        # Under stacking only the VAE ships a queue: its ranking already carries
        # the forest's score as an input feature. The forest still gets metrics
        # and interpretability below, because those are how you tell whether the
        # stacked feature is doing any work.
        if name in config.deliverable_models:
            with log_phase(f"Phase 9: top-N Excel deliverable [{name}]"):
                from src.evaluation import (
                    BAND_COL,
                    build_scored_frame,
                    export_oot_top_anomalies,
                    oot_period,
                )

                scored_df = build_scored_frame(df, keys, scores, schema)

                # Per-row "why is this individual flagged" explanation, for
                # exactly the OOT rows this deliverable can select from (not
                # the whole panel -- an alert queue is small, a real panel
                # is not). `build_scored_frame` returns one row per `keys`
                # row in `keys` order, so `oot_mask` computed against `keys`
                # indexes `scored_df`/`X_model` positionally correctly.
                try:
                    time_col = schema.time_col or "period"
                    oot_periods = oot_period(
                        keys, time_col=time_col, n_oot_periods=config.n_oot_periods
                    )
                    oot_row_mask = keys[time_col].isin(oot_periods).to_numpy()
                    if oot_row_mask.any():
                        assign_idx, top_vars = _explain_oot_rows(
                            name, detector, scores, X_model, names_model, oot_row_mask, df,
                        )
                        scored_df.loc[scored_df.index[assign_idx], "top_5_variables"] = top_vars
                        dashboard_explanation_tables[name] = (
                            scored_df.loc[oot_row_mask]
                            .sort_values("anomaly_score", ascending=False)
                            .drop_duplicates(schema.entity_col or "entity_id", keep="first")
                            .reset_index(drop=True)
                        )
                        logger.info(
                            "[%s] per-row top-5 explanation computed for %d OOT row(s).",
                            name, int(oot_row_mask.sum()),
                        )
                except Exception as exc:  # noqa: BLE001 - never block the deliverable
                    logger.warning(
                        "[%s] per-row explanation failed (%s); the Excel export "
                        "will not carry a top_5_variables column.", name, exc,
                    )

                # `n_oot_periods=config.n_oot_periods` (NOT `n_test_periods`):
                # `export_oot_top_anomalies` derives its own OOT population as
                # the trailing `n_oot_periods` distinct periods of `scored_df`
                # (the whole panel). Passing the true OOT period count here is
                # what makes this deliverable draw from `oot_mask`'s rows --
                # strictly later than, and disjoint from, `test_mask`/`eval_mask`.
                out_path, _table = export_oot_top_anomalies(
                    scored_df,
                    schema,
                    # An explicit --top-n switches off the percentile cut, so
                    # the two selection modes can never both apply.
                    min_percentile=(None if config.top_n is not None
                                    else config.oot_min_percentile),
                    top_n=config.top_n,
                    top_fraction=config.top_fraction,
                    model_name=name,
                    n_oot_periods=config.n_oot_periods,
                    threshold=cal["threshold"],
                )
                oot_excels[name] = out_path
                logger.info("Top-N deliverable [%s] -> %s", name, out_path)
                _exported_ok = os.path.isfile(out_path) and os.path.getsize(out_path) > 0
                observability.check(
                    name=f"artifact.oot_excel_written[{name}]", category="artifact",
                    definition="The top-N risk-ranked Excel deliverable exists and is non-empty.",
                    expected="file exists and size_bytes > 0", severity="critical",
                    passed=_exported_ok,
                    observed={
                        "path": out_path,
                        "size_bytes": os.path.getsize(out_path) if _exported_ok else 0,
                        "rows_expected": int(len(_table)),
                    },
                    failure_action="The headline deliverable for this model is missing or empty -- treat the run as failed.",
                    evidence=out_path,
                )

                # Headline "flagged for review" count for the report -- read
                # directly off the exported table's own `percentil` column
                # rather than recomputed independently, so the number on the
                # report always matches what a reviewer gets by opening this
                # exact control file. Informational only: the operational
                # dashboard is the validated agent selection over the P95
                # union, so this P99-band count is reset in Phase 9b.
                # Deliberately NOT the calibrated
                # `threshold`/`alert` count above: that can degenerate to
                # zero on real data with no floor, which is the exact bug
                # this replaces. Denominator is this model's own
                # `true_oot_entity_scores` (Phase 8, same OOT dedup rule).
                oot_review_count = int(_table[BAND_COL].eq("p99").sum())
                oot_review_rate = (
                    oot_review_count / len(true_oot_entity_scores)
                    if true_oot_entity_scores else None
                )
                logger.info(
                    "[%s] control workbook P%.2f band (informational, not the operational queue; from %s): "
                    "%d of %d unique OOT individuals.",
                    name, float(config.analyst_review_percentile), out_path,
                    oot_review_count, len(true_oot_entity_scores),
                )
                # Kept for the single, unified analyst dashboard built after
                # this loop -- see below. Not built per-model: the dashboard
                # shows both detectors' scores for the same individual side
                # by side, so it is one file, not one per deliverable.
                deliverable_tables[name] = _table
        else:
            logger.info("[%s] no Excel deliverable: %s", name, _no_deliverable_reason(config))

    # -- Phase 8d: pattern dominance (label-free diagnostic, never a gate) --- #
    # Does one pattern own each model's OOT P95 queue? Writes
    # pattern_dominance_<model>.{json,md}, a non-destructive diversified queue
    # and, when dominated, a *suggested* second-pass spec. Nothing is excluded
    # automatically. See src/evaluation/pattern_dominance.py.
    with log_phase("Phase 8d: pattern dominance"):
        from src.evaluation.pattern_dominance import dominance_phase

        pattern_dominance = dominance_phase(
            config, df, schema, keys, models,
            {"train": train_mask, "oot": oot_mask}, REPORTS_DIR, logger,
            null_scorer=_dominance_null_scorer(models, fitted_preprocessor, feature_names,
                                               scoring_context, oot_mask),
        )
        # Kept out of model_specs (iterated as {model: {metrics, ...}} by the report).

    # -- Phase 8e: pattern memory (registry of confirmed/cleared patterns) --- #
    with log_phase("Phase 8e: pattern memory"):
        _pattern_memory_phase(config, df, schema, keys, models,
                              {"train": train_mask, "oot": oot_mask}, pattern_dominance, ctx.run_id, logger)

    # -- Phase 8f: input drift against the previous run (diagnostic) -------- #
    with log_phase("Phase 8f: input drift"):
        from src.evaluation.drift_monitor import drift_phase
        from src.evaluation.pattern_dominance import _numeric_columns

        drift_phase(df, _numeric_columns(df, schema), train_mask, ctx.run_id, REPORTS_DIR, logger,
                    oot_periods=oot_periods, seasonal_months=config.seasonal_months)

    # -- Phase 8f-bis: the approved model against this month (production runs) -- #
    _champion_monitor_phase(champion, config, df, schema, oot_mask, models, champion_ignored, ctx.run_id, logger)

    # -- Phase 8g: where an imputed zero is indistinguishable from a real zero (diagnostic) -- #
    with log_phase("Phase 8g: null/zero collision"):
        from src.evaluation.missing_zero import missing_zero_phase

        missing_zero_phase(df, _numeric_columns(df, schema), train_mask, REPORTS_DIR, logger)

    # -- Phase 8c: reviewed event labels, gate 4.5, challengers ------------- #
    # data.csv carries no target; a separate reviewed-labels CSV is read HERE,
    # after both detectors are fitted and scored, so labels can never touch
    # training. Best-effort: no file, an unusable file or a red gate all leave
    # the unsupervised IF/VAE run exactly as it was. See
    # `src/evaluation/event_supervision.py` and CONTEXT.md.
    event_supervision_result = None
    if config.run_event_supervision:
        with log_phase("Phase 8c: event labels, gate 4.5 and challengers"):
            try:
                from src.evaluation.event_supervision import run_event_supervision

                event_supervision_result = run_event_supervision(
                    cfg=_event_supervision_config(config),
                    prepared=event_prepared,
                    schema=schema, keys=keys,
                    masks={"train": train_mask, "val": val_mask,
                           "test": test_mask, "oot": oot_mask},
                    scores={"if_score": if_scores, "vae_score": vae_scores},
                    X=X_if, feature_names=names_if,
                )
                _es = event_supervision_result
                if _es["status"] == "executed":
                    _gate = _es["gate"]
                    console_ui.set_stat("Compuerta de labels 4.5", _gate["level"])
                    console_ui.set_stat(
                        "Episodios positivos maduros",
                        f"{_gate['metrics']['n_mature_positive_episodes']:,} · "
                        f"{_gate['metrics']['n_positive_entities']:,} entidades",
                    )
                    observability.check(
                        name="artifact.event_supervision_written", category="artifact",
                        definition="The gate 4.5 acta, the event evaluation table and the "
                                   "challenger summary exist and are non-empty.",
                        expected="all three artifacts exist and size_bytes > 0",
                        severity="warning",
                        passed=all(os.path.isfile(p) and os.path.getsize(p) > 0
                                   for p in _es["artifacts"].values()),
                        observed={"gate": _gate["level"], "vetoes": [v["code"] for v in _gate["vetoes"]],
                                  "artifacts": _es["artifacts"]},
                        failure_action="Best-effort artifact; IF/VAE results and the OOT "
                                       "deliverables are unaffected.",
                        evidence=REPORTS_DIR,
                    )
                else:
                    logger.info("Phase 8c: %s", _es.get("reason"))
            except Exception as exc:  # noqa: BLE001 - never invalidate fitted models
                logger.warning(
                    "Event-label supervision failed (%s); IF/VAE results and the OOT "
                    "deliverables are unaffected.", exc,
                )

    # -- Local evidence for external triage (no AI calls, non-blocking) ------ #
    with log_phase("Phase 9a: P95 agent evidence export"):
        from src.evaluation.agent_export import export_agent_package
        from src.evaluation.agent_handoff import attempt_and_record

        agent_export_result = attempt_and_record(
            name="agent_package",
            writer=lambda: export_agent_package(
                entity_records=df, schema=schema,
                model_scores=_agent_score_maps(chart_data),
                model_tables=dashboard_explanation_tables,
                score_records=_agent_score_records(keys, models),
                vae_input=_vae_input_kind(config),
                identity_columns=config.analyst_identity_columns,
                oot_periods=split.oot_periods, run_id=ctx.run_id,
                out_dir=os.path.join(REPORTS_DIR, "agent_triage"),
            ),
            logger=logger,
            definition="The P95 cases and versioned agent instructions were published atomically.",
            expected="agent package available",
            failure_action="Inspect Phase 9a and rerun the export. Other dashboards and reports remain valid.",
            evidence=os.path.join(REPORTS_DIR, "agent_triage"),
            continuation="Diagnostic suite, interpretability and reports will continue.",
        )
        agent_package = agent_export_result["value"]
        from src.evaluation.agent_handoff import result_path
        logger.info(
            "P95 investigative evidence and instructions: %s",
            result_path(agent_export_result, "manifest", "unavailable; see Phase 9a"),
        )
    review_result = _review_memory_phase(config, agent_export_result, split.oot_periods, ctx.run_id, logger)
    top5_result = _top5_export_phase(config, agent_export_result, review_result, ctx.run_id,
                                     bool(schema.is_synthetic), logger)
    agent_result = _agent_phase(config, top5_result, logger)

    # ADR-003: the local agent orders the top 5% first and the dashboards show that queue. If the agent
    # fails they show the statistical order. If the package or the page fails, the pending page written
    # at run start stays, so no stale queue survives.
    analyst_dashboard_path, analyst_queue_status, oot_review_count, oot_review_rate = (
        _statistical_dashboard_phase(config, agent_export_result, review_result,
                                     _dashboard_queue(agent_export_result, top5_result, agent_result), logger))
    _record_alerts_phase(config, agent_export_result, top5_result, analyst_dashboard_path, ctx.run_id,
                         bool(schema.is_synthetic), logger)

    # -- Phase 9c: IF-VAE diagnostic suite (on by default) ------------------- #
    # Cross-validates this run's own already-fitted IF+VAE against the
    # vendored, optional diagnostic package -- reusing the live detectors and
    # matrices above for scoring (no refit, no CSV round-trip there). The
    # stability sub-check DOES refit both detectors a few times with
    # different seeds -- see `diagnostic_stability_refits`'s docstring above
    # for that cost. Label-free: this project's official runs carry no
    # target, so this is the only mode wired into the pipeline (see
    # CONTEXT.md "IF-VAE Diagnostic Suite integration"). Pass
    # `--no-run-diagnostic-suite` to skip entirely (e.g. package not
    # installed on this machine).
    if config.run_diagnostic_suite:
        with log_phase("Phase 9c: IF-VAE diagnostic suite"):
            try:
                from src.evaluation import run_ifvae_diagnostic_suite

                # Run metadata the chapter's contract reports as-is. Every
                # value is read from this run's own state -- the architecture
                # mode from the config that produced it, the derived-feature
                # list by differencing the VAE's feature space against the
                # pre-stacking one -- so nothing about the detectors is
                # asserted that the run did not actually do.
                _stacked = bool(config.stack_iforest_into_vae)
                _derived = [_stack_score_name] if config.stack_iforest_into_vae else []
                _run_meta = {
                    "run_id": ctx.run_id,
                    "generated_at": generated_at,
                    "architecture_mode": _architecture_label(config),
                    "detector_dependency": (
                        "El VAE recibe el puntaje del Isolation Forest como feature "
                        "de entrada; los detectores no son independientes."
                        if _stacked else
                        "Los detectores se ajustan por separado sobre la misma "
                        "matriz base; ninguno recibe el puntaje del otro."
                    ),
                    "derived_features": _derived,
                    "entity_aggregation_rule": (
                        "Máximo puntaje de la entidad dentro de la ventana OOT"
                        if config.diagnostic_entity_view else None
                    ),
                    "detectors": {
                        "iforest": {
                            "label": "Isolation Forest",
                            "model_id": os.path.basename(IFOREST_MODEL),
                            "score_origin": "Precalculado por el pipeline "
                                            "(IsolationForestDetector.score_samples)",
                            "score_column": "if_score",
                            "score_direction": "Mayor = más anómalo",
                        },
                        "vae": {
                            "label": "VAE",
                            "model_id": os.path.basename(VAE_MODEL),
                            "score_origin": "Reconstrucción y latentes calculados en "
                                            "proceso desde el detector ajustado",
                            "score_column": "recon__<feature>, mu__<i>, logvar__<i>",
                            "score_direction": "Mayor residual = más anómalo",
                        },
                    },
                }
                _segment_col = (config.diagnostic_segment_column or "").strip()
                if not _segment_col:
                    _segment = None
                elif _segment_col in df.columns:
                    _segment = df[_segment_col].to_numpy()
                else:
                    logger.warning(
                        "diagnostic_segment_column=%r no existe en el panel "
                        "(columnas disponibles: %s); la sección 8 quedará "
                        "NOT_APPLICABLE para esta corrida.",
                        _segment_col, ", ".join(df.columns[:20]),
                    )
                    _segment = None
                # Context for the section-9 experiment families (retrains, ablations,
                # rolling-origin backtests); built by the same function the tests use.
                from src.evaluation.ifvae_experiments import build_experiment_context

                _experiment_ctx = build_experiment_context(
                    df=df, schema=schema, keys=keys,
                    x_if_all=models["iforest"][3], if_feature_names=names_if,
                    x_vae_all=models["vae"][3], vae_feature_names=models["vae"][4],
                    if_detector=models["iforest"][0], vae_detector=models["vae"][0],
                    train_mask=train_mask, in_mask=in_mask, oot_mask=oot_mask,
                    valid_local=valid_local, n_val_periods=config.n_val_periods,
                    derived_features=_derived, fitted_preprocessor=fitted_preprocessor,
                    x_onehot_all=X, onehot_feature_names=feature_names,
                    vae_builder=vae_builder, mixed_config=vae_mixed_cfg,
                    stack_scaler=_stack_scaler if config.stack_iforest_into_vae else None,
                    iforest_numeric_view=config.iforest_numeric_view,
                    prep_kwargs={
                        "numeric_transform": config.numeric_transform,
                        "categorical_encoding": config.categorical_encoding,
                        "rare_min_frequency": config.rare_min_frequency,
                        "impute_numeric": config.impute_numeric,
                        "random_state": config.seed,
                        **_panel_feature_kwargs(config),
                    },
                )
                _experiment_settings = {
                    "families": tuple(config.diagnostic_experiment_families),
                    "vae_fit_budget": config.diagnostic_experiment_vae_fit_budget,
                    "epoch_cap": config.diagnostic_experiment_epoch_cap,
                    "max_fit_rows": config.diagnostic_experiment_max_fit_rows,
                    "capacity_grid": config.diagnostic_experiment_capacity_grid,
                    "beta_grid": config.diagnostic_experiment_beta_grid,
                    "kl_anneal_grid": config.diagnostic_experiment_kl_grid,
                    "backtest_origins": config.diagnostic_backtest_origins,
                    "backtest_vae_origins": config.diagnostic_backtest_vae_origins,
                    "backtest_min_fit_periods": config.diagnostic_backtest_min_fit_periods,
                    "seed": config.seed,
                }
                diagnostic_suite_result = run_ifvae_diagnostic_suite(
                    keys, schema,
                    models["iforest"][0], models["iforest"][1], models["iforest"][3],
                    in_mask, valid_local,
                    models["vae"][0], models["vae"][3], models["vae"][4],
                    train_mask, oot_mask,
                    out_dir=os.path.join(REPORTS_DIR, "ifvae_diagnostics"),
                    run_meta=_run_meta,
                    sensitivity_grid=config.diagnostic_sensitivity_grid,
                    entity_view=config.diagnostic_entity_view,
                    stability_refits=config.diagnostic_stability_refits,
                    base_seed=config.seed,
                    segment=_segment,
                    segment_name=_segment_col or None,
                    auto_install_suite=config.diagnostic_auto_install_suite,
                    experiment_contamination_grid=config.diagnostic_experiment_contamination_grid,
                    experiment_capacity_grid=config.diagnostic_experiment_capacity_grid,
                    experiment_beta_grid=config.diagnostic_experiment_beta_grid,
                    experiment_ctx=_experiment_ctx,
                    experiment_settings=_experiment_settings,
                )
                _n_files = sum(
                    1 for name_ in (
                        "report.md", "disagreement.png", "summary.json",
                        "drift.csv", "scored_diagnostics.csv", "warnings.json",
                    )
                    if os.path.isfile(os.path.join(diagnostic_suite_result["report_dir"], name_))
                )
                observability.check(
                    name="artifact.diagnostic_suite_written", category="artifact",
                    definition="The IF-VAE Diagnostic Suite's report and core "
                               "artifact files exist in its output directory.",
                    expected="report.md, disagreement.png and 4 other core files exist",
                    severity="warning", passed=_n_files == 6,
                    observed={"report_dir": diagnostic_suite_result["report_dir"],
                              "files_found": _n_files,
                              "rows_scored": diagnostic_suite_result["rows_scored"]},
                    failure_action="Best-effort artifact; the OOT Excel deliverable(s) "
                                   "and report above are unaffected. Check the log for "
                                   "the diagnostic-suite error.",
                    evidence=diagnostic_suite_result["report_dir"],
                )
                logger.info(
                    "IF-VAE diagnostic suite: %d OOT rows scored against %d reference "
                    "rows, quadrants=%s -> %s",
                    diagnostic_suite_result["rows_scored"],
                    diagnostic_suite_result["rows_reference"],
                    diagnostic_suite_result["quadrants"],
                    diagnostic_suite_result["report_dir"],
                )
                # Per-seed breakdown (§7's aggregate mean/min are computed over exactly
                # this matrix -- see `_seeded_refit_stability`) for the report's seed x
                # seed Jaccard heatmap: visual stability, not only one summary number.
                _stability = diagnostic_suite_result.get("stability") or {}
                chart_static["stability_seeds"] = {
                    key: {
                        "seeds": block.get("seeds"),
                        "pairwise_jaccard": block.get("pairwise_jaccard"),
                        "per_seed_mean_jaccard": block.get("per_seed_mean_jaccard"),
                    }
                    for key, block in _stability.items()
                    if block.get("status") == "EXECUTED" and block.get("pairwise_jaccard")
                }
                _write_case_stability(_stability, keys, schema, oot_mask)
                _write_queue_stability(_stability, keys, schema, oot_mask, agent_export_result)
            except Exception as exc:  # noqa: BLE001 - never block the report above
                logger.warning(
                    "IF-VAE diagnostic suite failed (%s); the report chapter for it "
                    "will be omitted. Review the auto-install result and vendored "
                    "suite path in execution.log.", exc,
                )

    # Review R-05: the unsupervised headline is refit stability + planted recall,
    # never silhouette / CH / jitter stability (shown apart as shape diagnostics).
    from src.evaluation.validity_headline import attach_validity
    attach_validity(model_specs, (diagnostic_suite_result or {}).get("stability"),
                    default_check_result, config.iforest_numeric_view,
                    _shipped_fusion_rule(config))

    # -- Phase 9c-bis: every validation control in one table, with its action -- #
    with log_phase("Phase 9c-bis: validation scorecard"):
        _validation_scorecard_phase(
            config, models, keys, schema,
            {"in": in_mask, "val": val_mask, "test": test_mask, "oot": oot_mask},
            {"default_check": default_check_result, "diagnostic_suite": diagnostic_suite_result,
             "latent": model_latent_diagnostics.get("vae"), "event_prepared": event_prepared}, ctx.run_id, logger)

    # -- Phase 9d: post-training sensitivity and data-quality stress test --- #
    # Reuses the fitted preprocessor and fitted detectors. Labels are allowed
    # here even for an unsupervised training run because they are consumed only
    # after fitting to assess hit/miss degradation; they never influence a
    # scenario, transformation, threshold or score.
    if config.run_sensitivity_analysis:
        with log_phase("Phase 9d: post-training sensitivity analysis"):
            try:
                from src.evaluation import run_post_training_sensitivity

                sensitivity_result = run_post_training_sensitivity(
                    df=df,
                    schema=schema,
                    preprocessor=fitted_preprocessor,
                    feature_names=feature_names,
                    models={name: spec[0] for name, spec in _detector_models(models).items()},
                    baseline_scores={name: spec[1] for name, spec in _detector_models(models).items()},
                    thresholds={
                        name: model_specs[name]["threshold"]["threshold"]
                        for name in _detector_models(models)
                    },
                    train_mask=train_mask,
                    test_mask=test_mask,
                    labels=(labels if n_pos > 0 else None),
                    stack_context=scoring_context,
                    max_test_rows=config.sensitivity_max_test_rows,
                    combination_top_k=config.sensitivity_combination_top_k,
                    random_subsets_per_level=config.sensitivity_random_subsets_per_level,
                    missing_levels=config.sensitivity_missing_levels,
                    high_zero_cutoff=config.sensitivity_high_zero_cutoff,
                    random_state=config.seed,
                    out_dir=REPORTS_DIR,
                )
                _sens_artifacts = sensitivity_result.get("artifacts", {})
                _sens_ok = all(
                    path and os.path.isfile(path) and os.path.getsize(path) > 0
                    for path in _sens_artifacts.values()
                )
                observability.check(
                    name="artifact.sensitivity_analysis_written", category="artifact",
                    definition="Post-training sensitivity workbook, tables, summary and "
                               "interactive report exist and are non-empty.",
                    expected="all sensitivity artifacts exist and size_bytes > 0",
                    severity="warning", passed=_sens_ok,
                    observed={"artifacts": _sens_artifacts,
                              "required_variables": sensitivity_result.get("required_variables")},
                    failure_action="Review Phase 9d logs; fitted models and OOT deliverables "
                                   "remain valid but robustness conclusions are unavailable.",
                    evidence=REPORTS_DIR,
                )
            except Exception as exc:  # noqa: BLE001 - never invalidate fitted models
                logger.warning(
                    "Post-training sensitivity analysis failed (%s); fitted models, "
                    "OOT deliverables and the analyst dashboard remain available.", exc,
                )

    # -- Phase 10: interpretability, AFTER every Excel deliverable ---------- #
    # Deliberately outside the per-model loop above. Interpretability is the
    # slowest stage in the pipeline (SHAP over the forest, UMAP's one-time
    # numba compilation) and produces no deliverable of its own, so running it
    # per model inside the loop delayed the VAE's Excel queue behind the
    # forest's SHAP computation. Hoisted here, every Excel export is on disk
    # and reviewable before any interpretability work starts.
    for name, (detector, scores, best_params, X_model, names_model) in _detector_models(models).items():
        with log_phase(f"Phase 10: interpretability [{name}]"):
            if name == "iforest":
                from src.interpretability import (
                    path_length_analysis,
                    shap_summary_iforest,
                    split_count_analysis,
                )

                try:
                    imp = shap_summary_iforest(detector, X_model, feature_names=names_model)
                    _add_fig(
                        figures, "iForest SHAP summary",
                        os.path.join(FIGURES_DIR, "iforest_shap_summary.png"),
                    )
                    # Also feeds the report's interactive version of this chart
                    # (both capped at the top 20 there) and the uncropped
                    # per-variable Excel workbook below.
                    chart_static["shap_importance"] = imp
                    model_attributions["iforest"] = imp
                except Exception as exc:
                    logger.warning("shap_summary_iforest failed (%s); continuing.", exc)
                try:
                    summary = path_length_analysis(detector, X_model)
                    _add_fig(figures, "iForest path-length analysis", summary.get("figure_path"))
                    chart_static["path_length"] = {
                        "scores": summary.get("plot_scores"),
                        "path_lengths": summary.get("plot_path_lengths"),
                        "corr": summary.get("score_pathlen_corr"),
                    }
                except Exception as exc:
                    logger.warning("path_length_analysis failed (%s); continuing.", exc)
                try:
                    # Which features the OOT ALERT QUEUE actually gets isolated by, and
                    # with how much help: the calibrated threshold on the OOT window is
                    # this run's own definition of "flagged", so that -- not every row --
                    # is what "cuántos cortes para detectar outliers" means here.
                    threshold_if = model_specs["iforest"]["threshold"]["threshold"]
                    flagged_mask = _flagged_rows_for_split_count(
                        oot_mask, scores, threshold_if, logger=logger,
                    )
                    split_result = split_count_analysis(
                        detector, X_model, row_mask=flagged_mask, feature_names=names_model,
                    )
                    _add_fig(figures, "iForest split-count analysis",
                            split_result.get("figure_path"))
                    # A feature absent from `per_feature` never helped isolate any
                    # flagged row this run -- the strongest signal this analysis can
                    # give for "safe to consider dropping" (see the report's
                    # "Variables que menos aportan..." section). Only meaningful when
                    # the analysis actually found rows/features to walk: an empty
                    # `per_feature` from zero analysed rows would otherwise look like
                    # every feature is unused, which is a data-availability artefact,
                    # not a signal about the features themselves.
                    per_feature = split_result.get("per_feature") or {}
                    analysis_ran = bool(split_result.get("top_clear") or split_result.get("top_noisy"))
                    from src.evaluation.review_policy import split_cohort_mode
                    chart_static["iforest_splits"] = {
                        "selection_mode": split_cohort_mode(oot_mask, scores, threshold_if),
                        "top_clear": split_result.get("top_clear"),
                        "top_noisy": split_result.get("top_noisy"),
                        "n_rows_analyzed": split_result.get("n_rows_analyzed"),
                        "n_trees": split_result.get("n_trees"),
                        "mean_path_length": split_result.get("mean_path_length"),
                        "n_features_total": len(names_model),
                        "unused_features": (
                            sorted(set(names_model) - set(per_feature.keys()))
                            if analysis_ran else []
                        ),
                    }
                except Exception as exc:
                    logger.warning("split_count_analysis failed (%s); continuing.", exc)
            else:
                from src.interpretability import (
                    latent_space_plot,
                    reconstruction_error_by_feature,
                )

                try:
                    p, latent_data = latent_space_plot(
                        detector, X_model, y=(labels if supervised else None),
                        return_data=True,
                    )
                    _add_fig(figures, "VAE latent space (interpretability)", p)
                    chart_static["latent_vae"] = latent_data
                except Exception as exc:
                    logger.warning("latent_space_plot failed (%s); continuing.", exc)
                try:
                    # Original (pre-transform) categorical column names, so
                    # the chart/diagnostic can sum one-hot-derived columns
                    # back under their source variable instead of letting a
                    # high-cardinality categorical dominate the ranking by
                    # column count alone -- see CONTEXT.md "VAE feature
                    # attribution: categorical granularity".
                    from src.preprocessing.pipeline import CATEGORICAL_DTYPES

                    categorical_columns = df.select_dtypes(
                        include=list(CATEGORICAL_DTYPES)
                    ).columns.tolist()
                    recon = reconstruction_error_by_feature(
                        detector, X_model, feature_names=names_model,
                        categorical_columns=categorical_columns,
                    )
                    _add_fig(
                        figures, "VAE per-feature reconstruction error",
                        os.path.join(FIGURES_DIR, "vae_recon_by_feature.png"),
                    )
                    chart_static["recon_by_feature"] = recon
                    chart_static["recon_by_feature_kind"] = (
                        "contribution" if getattr(detector, "layout", None) is not None else "squared_error")
                    model_attributions["vae"] = recon
                except Exception as exc:
                    logger.warning("reconstruction_error_by_feature failed (%s); continuing.", exc)

    # -- Phase 10b: full per-feature attribution workbook ------------------- #
    # Outside the per-model loop: this needs both models' dicts together (one
    # sheet each), not one at a time.
    attribution_path = None
    if model_attributions:
        with log_phase("Phase 10b: attribution workbook"):
            from src.interpretability import export_attribution_workbook

            try:
                from src.preprocessing.pipeline import CATEGORICAL_DTYPES

                categorical_columns = df.select_dtypes(
                    include=list(CATEGORICAL_DTYPES)
                ).columns.tolist()
                attribution_path = export_attribution_workbook(
                    model_attributions, categorical_columns=categorical_columns,
                )
                observability.check(
                    name="artifact.attribution_workbook_written", category="artifact",
                    definition="The full per-feature SHAP/reconstruction-error "
                               "workbook exists and is non-empty.",
                    expected="attribution_path is not None", severity="warning",
                    passed=attribution_path is not None,
                    observed={"path": attribution_path,
                              "models": sorted(model_attributions)},
                    failure_action="Best-effort artifact; the report and figures "
                                   "are unaffected. Check the log for which "
                                   "model's attribution failed upstream.",
                    evidence=paths.REPORTS_DIR,
                )
            except Exception as exc:
                logger.warning("export_attribution_workbook failed (%s); continuing.", exc)

    # -- Phase 11: report --------------------------------------------------- #
    report_paths: dict = {"html": None, "md": None, "model_doc": None}
    with log_phase("Phase 11: report"):
        from src.reporting import build_report

        oot_note = "; ".join(f"{k}: {v}" for k, v in oot_excels.items())
        # The report's hero figure ("anomalías marcadas para revisión") is a
        # review-queue count, not a ground-truth count: `n_pos`/`anomaly_rate`
        # (Phase 3) answer "how many rows are truly anomalous," which is
        # unknown on real, unlabeled data and is why this hero showed 0 on a
        # real run with no ground-truth file. `oot_review_count` (Phase 9,
        # read directly off the deliverable's own P95/P99 band) is what a
        # reviewer would actually work from, so it takes priority; falling
        # back to the ground-truth count only if no deliverable ran at all.
        headline_counts = _report_headline_counts(
            analyst_queue_status, oot_review_count, oot_review_rate, n_pos, anomaly_rate,
        )
        context = {
            "title": "Reporte de Detección de Anomalías del Panel Bancario",
            "generated_at": generated_at,
            "dataset": {
                "analyst_queue_status": analyst_queue_status,
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "entities": n_entities,
                "periods": n_periods,
                "features": n_features,
                "oot_period": oot_period_str,
                **headline_counts,
                "evaluation_mode": "supervised" if supervised else "unsupervised",
                "in_time_rows": int(in_mask.sum()),
                "oot_rows": int(oot_mask.sum()),
                "train_rows": int(train_mask.sum()),
                "val_rows": int(val_mask.sum()),
                "test_rows": int(test_mask.sum()),
                "split": split.describe(),
            },
            "models": model_specs,
            "figures": figures,
            "chart_data": {**chart_data, "anomaly_rate": anomaly_rate,
                            "review_percentile": config.analyst_review_percentile,
                            "static": chart_static},
            "oot_excel": oot_excels,
            "diagnostic_suite": diagnostic_suite_result,
            "detector_evidence": detector_evidence,
            "sensitivity_analysis": sensitivity_result,
            "event_supervision": event_supervision_result,
            "agent_indicators": _agent_indicators(config, agent_result),
            # Quick-glance mirror of ERROR/CRITICAL lines logged so far this
            # run. Routine warnings are intentionally excluded from reports.
            # `execution.log` is always the complete, authoritative record;
            # this is additive, never a replacement.
            "incidents": list(incident_collector.records),
            "row_filter": zero_filter_stats,
            "preprocessing": {
                "numeric_transform": config.numeric_transform,
                "iforest_numeric_view": config.iforest_numeric_view,
                "categorical_encoding": config.categorical_encoding,
                "panel_features": config.panel_features,
                "panel_feature_options": _panel_feature_record(config),
                "tuning": config.tune,
                "threshold_method": config.threshold_method,
                "threshold_percentile": config.threshold_percentile,
                "threshold_target_far": config.threshold_target_far,
                "post_training_sensitivity": config.run_sensitivity_analysis,
            },
            "notes": (
                f"Entregables Excel "
                f"{'top-' + str(config.top_n) if config.top_n is not None else 'P' + str(int(config.oot_min_percentile))} "
                f"clasificados por riesgo -> {oot_note}. "
                f"División cronológica: {split.describe()}. "
                f"Umbral calibrado en validación vía {config.threshold_method}. "
                f"Transformación numérica={config.numeric_transform}, "
                f"codificación categórica={config.categorical_encoding}, "
                f"features de panel={'activado' if config.panel_features else 'desactivado'}, "
                f"tuning={'activado' if config.tune else ('reutiliza modelo ya entrenado' if config.reuse_trained else 'desactivado')}."
            ),
        }
        context["datasheet"], context["owner_datasheet"] = _datasheet_phase(
            df, schema, config, ctx.run_id, label_types=label_types,
            event_supervision=event_supervision_result, row_filter=zero_filter_stats, logger=logger)
        context["model_card"] = _model_card_phase(context, config, ctx.run_id, schema.is_synthetic, logger)
        try:
            report_paths = build_report(
                context, out_dir=REPORTS_DIR, basename="anomaly_report",
                formats=("html", "md", "model_doc"),
            )
            observability.check(
                name="artifact.report_written", category="artifact",
                definition="At least one report format (html/md/model_doc) was written.",
                expected="report_paths has >=1 non-None entry", severity="warning",
                passed=any(v for v in report_paths.values()),
                observed=report_paths,
                failure_action="Report is best-effort by design (see module docstring) -- "
                               "OOT Excel deliverables are still authoritative; investigate build_report.",
                evidence=REPORTS_DIR,
            )
        except Exception as exc:
            logger.warning("Report build failed (%s); OOT deliverables still emitted.", exc)
            observability.check(
                name="artifact.report_written", category="artifact",
                definition="At least one report format (html/md/model_doc) was written.",
                expected="report_paths has >=1 non-None entry", severity="warning",
                passed=False, observed={"exception": str(exc)},
                failure_action="Report is best-effort by design -- OOT Excel deliverables are still authoritative.",
                evidence=REPORTS_DIR,
            )

    # -- Phase 12: final summary -------------------------------------------- #
    # Detach the incident collector now that the report has already read it
    # (Phase 11, above) -- nothing later needs it, and leaving it attached
    # would let a second in-process `run_pipeline` call inherit this run's
    # records.
    logger.removeHandler(incident_collector)
    # Tear the dashboard down *before* printing: the summary is the one thing
    # that must survive in the scrollback, and a Live display owns the bottom
    # of the terminal until it is stopped.
    console_ui.stop_dashboard()

    artifacts = {
        "oot_excels": oot_excels,
        "agent_package": agent_package,
        "agent_package_status": agent_export_result["status"],
        "analyst_dashboard": analyst_dashboard_path,
        "analyst_dashboard_status": analyst_queue_status,
        "ifvae_diagnostic_report": (
            diagnostic_suite_result["report_md_path"] if diagnostic_suite_result else None
        ),
        "sensitivity_analysis": (
            sensitivity_result.get("artifacts", {}) if sensitivity_result else {}
        ),
        "event_supervision": (
            event_supervision_result.get("artifacts", {})
            if event_supervision_result and event_supervision_result.get("status") == "executed" else {}
        ),
        "p95_checkpoint": p95_path,
        "attribution_workbook": attribution_path,
        "reports": report_paths,
        "figures_dir": os.path.abspath(FIGURES_DIR),
        "log_file": os.path.abspath(os.path.join(LOGS_DIR, "execution.log")),
        "best_params": {"iforest": IFOREST_BEST_PARAMS, "vae": VAE_BEST_PARAMS},
        "models": {"iforest": IFOREST_MODEL, "vae": VAE_MODEL},
    }
    summary_lines = [
        "=" * 72,
        "PIPELINE COMPLETE - artifact locations:",
        f"  IF P95 checkpoint: {p95_path}",
        f"  OOT Excel(s)   : {', '.join(oot_excels.values()) or '(none)'}",
        f"  P95 agent evidence: {result_path(agent_export_result, 'manifest', '(unavailable; see Phase 9a)')}",
        f"  Agent instructions: {result_path(agent_export_result, 'instructions', '(unavailable; see Phase 9a)')}",
        f"  Analyst dashboard: {analyst_dashboard_path or '(none)'}",
        f"  IF-VAE diagnostic suite: {artifacts['ifvae_diagnostic_report'] or '(not run)'}",
        f"  Sensitivity analysis: {artifacts['sensitivity_analysis'].get('html', '(not run)')}",
        f"  Event-label gate 4.5: {(artifacts['event_supervision'] or {}).get('label_gate', '(not run / no labels file)')}",
        f"  Feature attribution (xlsx): {attribution_path}",
        f"  Report (html)  : {report_paths.get('html')}",
        f"  Report (md)    : {report_paths.get('md')}",
        f"  Model docs     : {report_paths.get('model_doc')}",
        f"  Figures        : {os.path.abspath(FIGURES_DIR)}",
        f"  Best params    : {IFOREST_BEST_PARAMS}, {VAE_BEST_PARAMS}",
        f"  Model ckpts    : {IFOREST_MODEL}, {VAE_MODEL}",
        f"  Log file       : {artifacts['log_file']}",
        "=" * 72,
    ]
    summary = "\n".join(summary_lines)
    logger.info("Final summary:\n%s", summary)
    print(summary)
    from src.evaluation.agent_handoff import register_current_agent_state
    registration_result = attempt_and_record(
        name="agent_package_registration",
        writer=lambda: register_current_agent_state(agent_package),
        logger=logger,
        definition="Current-run publication state matches package availability.",
        expected="awaiting_agent or package_unavailable recorded",
        failure_action="Repair active_run.json by rerunning main; do not publish a historical package.",
        evidence=os.path.join(REPORTS_DIR, "agent_triage", "active_run.json"),
        continuation="Reports were generated, but operational publication remains disabled.",
    )
    health_summary = observability.end_run(ctx, status="success")
    if health_summary["failed_checks"]:
        logger.warning(
            "Run %s completed with %d failed health check(s): %s (see %s)",
            ctx.run_id, len(health_summary["failed_checks"]),
            health_summary["failed_checks"], ctx.events_path,
        )
    artifacts["run_id"] = ctx.run_id
    artifacts["events_log"] = ctx.events_path
    artifacts["pattern_dominance"] = pattern_dominance
    artifacts["second_pass_decision"] = second_pass_decision

    # -- Phase 12b: flow visualization --------------------------------------- #
    # Best-effort by design (like the report above): a visualization bug must
    # never mask a successful pipeline run. Built from `ctx.events_path`,
    # which by this point already contains the `run_ended` event this run
    # just wrote, so the diagram's own summary panel reflects final status.
    try:
        from src.reporting import build_flow_visualization

        flow_path = build_flow_visualization(events_path=ctx.events_path, run_id=ctx.run_id)
        artifacts["flow_visualization"] = flow_path
        if flow_path:
            logger.info("Flow visualization -> %s", flow_path)
    except Exception as exc:
        logger.warning("Flow visualization failed (%s); continuing.", exc)

    return artifacts


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
# Preset knobs affected by --quick / --full (resolved against explicit flags).
_BASE = {
    "n_individuals": 2000, "n_periods": 16,
    "iforest_trials": 15, "vae_trials": 10, "vae_epochs": 15, "tune": True,
}
# --quick still needs `n_periods >= n_oot_periods + 3` for the chronological
# split (train/val/test/OOT); with the default `n_oot_periods=3`, 13 periods
# gives a 5/2/3/3 split (train/val/test/OOT) -- short enough that
# PanelFeatureEngineer automatically drops the h=6 contrast horizon (needs a
# deeper training block), which is expected for a quick smoke test, not a bug.
_QUICK = {
    "n_individuals": 500, "n_periods": 13,
    "iforest_trials": 5, "vae_trials": 5, "vae_epochs": 5,
}
_FULL = {
    "n_individuals": 100_000, "n_periods": 16,
    "iforest_trials": 50, "vae_trials": 30, "vae_epochs": 15,
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,   # an abbreviated flag would not count as explicit for the config file
        prog="main.py",
        description=(
            "End-to-end banking-panel anomaly-detection pipeline: data -> "
            "preprocessing -> Isolation Forest + VAE (tune/fit) -> evaluation "
            "-> OOT P95+ control Excel + agent evidence -> pending analyst dashboard -> HTML/MD report. "
            "Defaults perform a quick CPU run; use --full for the spec-scale run."
        ),
    )
    # Preset-affected args default to None so an explicit value wins over a preset.
    parser.add_argument("--n-individuals", type=int, default=None,
                        help="Number of individuals in the synthetic panel (default 2000).")
    parser.add_argument("--n-periods", type=int, default=None,
                        help="Number of monthly periods (default 16).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Master seed for reproducibility (default 42).")
    parser.add_argument("--numeric-transform", default="yeo-johnson",
                        help="Numeric transform for preprocessing (default 'yeo-johnson').")
    parser.add_argument("--iforest-numeric-view", default="untransformed",
                        choices=("untransformed", "shared"),
                        help="Isolation Forest numeric scale: 'untransformed' (default; imputed "
                             "source values) or 'shared' (the VAE's --numeric-transform output). "
                             "Each run logs a tail-compression diagnostic to re-check this choice.")
    parser.add_argument("--no-default-check", dest="run_default_check", action="store_false",
                        default=True,
                        help="Skip the per-run planted-anomaly re-check of defaults (ledger 9.8).")
    parser.add_argument("--default-check-plantings", type=int, default=10,
                        help="Independent plantings for the default re-check (default 10).")
    parser.add_argument("--categorical-encoding", default="onehot",
                        help="Categorical encoding for preprocessing (default 'onehot').")
    parser.add_argument("--rare-min-frequency", type=float, default=0.001,
                        help="Categories below this fraction of rows collapse into one "
                             "'infrequent' bucket before encoding (default 0.001 = 0.1%%). "
                             "Raise this if a high-cardinality categorical is inflating the "
                             "VAE's per-feature attribution/score via one-hot column count "
                             "-- see the 'vae_by_source' sheet in feature_attribution.xlsx "
                             "to check first.")
    parser.add_argument("--no-zero-impute", action="store_true",
                        help="Fill numeric NaNs with the column MEDIAN instead of 0.0. "
                             "Zero-fill is the default because it estimates nothing "
                             "from the data (so it cannot leak across the train/test "
                             "split); use this when a filled 0 would be confused with "
                             "a real 0 in a column where that distinction matters.")
    parser.add_argument("--live-view", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Open a local-only live progress view (127.0.0.1, no external "
                             "network exposure) in the default browser at the start of the "
                             "run (default on). --no-live-view disables it, e.g. for a "
                             "headless/CI environment.")
    parser.add_argument("--console-ui", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Live terminal dashboard -- progress bar, per-phase timing, "
                             "run stats and a log tail -- instead of scrolling log lines "
                             "(default on). Auto-disables when stdout is not a terminal "
                             "(piped/redirected/CI) or 'rich' is missing, so it never "
                             "corrupts a captured log; --no-console-ui forces it off.")
    parser.add_argument("--supervised", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Use ground-truth labels for the tuning objective and for "
                             "supervised metrics (PR-AUC/ROC-AUC against true labels) "
                             "(default off -- unsupervised strategy unless explicitly "
                             "requested here). Falls back to unsupervised with a warning "
                             "if the ground truth has zero positive labels.")
    parser.add_argument("--panel-features", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Generate within-entity lag/diff/ratio/own-z + seasonality "
                             "features (default off -- this pipeline's real-data usage "
                             "computes those upstream in a separate flow; pass "
                             "--panel-features to turn them back on, e.g. for the "
                             "synthetic-data workflow).")
    parser.add_argument("--tune", action=argparse.BooleanOptionalAction, default=None,
                        help="Optuna tuning of both detectors (default on; --no-tune to disable).")
    parser.add_argument("--reuse-trained", action="store_true", default=False,
                        help="On-demand suite mode: load the Isolation Forest and VAE already "
                             "saved under artifacts/models/ (and their best_params_*.yaml) "
                             "instead of tuning/fitting new ones. Forces --no-tune. Fails loudly "
                             "if no trained model is found, or if the saved VAE's architecture "
                             "doesn't match the current data/config -- it never silently falls "
                             "back to training. See suite_plus_sensitivity.py for a dedicated "
                             "entry point that sets this automatically.")
    parser.add_argument("--no-suite", action="store_true", default=False,
                        help="Skip the IF-VAE diagnostic suite (Phase 9c) and the post-training "
                             "sensitivity analysis (Phase 9d); every other phase (tuning/fitting, "
                             "evaluation, OOT Excel exports, report, dashboard) runs as usual. "
                             "Shorthand for --no-run-diagnostic-suite --no-run-sensitivity-analysis "
                             "combined -- forces both off regardless of those flags' own value. "
                             "See train_no_suite.py for a dedicated entry point.")
    parser.add_argument("--best-params", action="store_true", default=False,
                        help="Shorthand for --reuse-trained --no-suite combined: load the "
                             "already-tuned, already-fitted detectors and produce the core "
                             "deliverables (evaluation, OOT Excel, report, dashboard) without "
                             "tuning, fitting, or running the diagnostic/sensitivity suite. "
                             "See best_params_no_suite.py for a dedicated entry point.")
    parser.add_argument("--iforest-trials", type=int, default=None,
                        help="Isolation Forest Optuna trials (default 15).")
    parser.add_argument("--vae-trials", type=int, default=None,
                        help="VAE Optuna trials (default 10).")
    parser.add_argument("--vae-epochs", type=int, default=None,
                        help="Max VAE epochs per trial / for the fit (default 15).")
    parser.add_argument("--stack-iforest-into-vae", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Feed the Isolation Forest score to the VAE as an extra "
                             "feature; the VAE then ships the only Excel queue. Off by "
                             "default since 2026-11-30 (score fusion replaces it; see "
                             "docs/score_fusion.md). Turns --score-fusion off.")
    parser.add_argument("--score-fusion", action=argparse.BooleanOptionalAction, default=None,
                        help="Ship one queue from the fused IF+VAE score (default unless "
                             "--stack-iforest-into-vae). --no-score-fusion with no stacking "
                             "ships one queue per detector (parallel).")
    parser.add_argument("--fusion-rule", choices=["mean", "max", "fisher", "cauchy"], default="cauchy",
                        help="How calibrated scores are combined: cauchy (default) = Cauchy combination, "
                             "the only rule whose fused tail stays calibrated when the detectors are "
                             "correlated, best fusion rule on 11 public datasets; mean = both models "
                             "must agree (best on the synthetic panel); max = either model alone; "
                             "fisher = in between. Every run re-checks the rule on its own data "
                             "(fusion_rule_review.md) and recommends a change when the data disagree.")
    parser.add_argument("--fusion-own-history", action=argparse.BooleanOptionalAction, default=None,
                        help="Add the own-history detector (largest robust deviation of a row from its "
                             "entity's own past) as a third fused score. Off by default; the planted-"
                             "anomaly re-check reports fusion with and without it on every run "
                             "(docs/panel_features.md, ledger 11.10).")
    parser.add_argument("--own-history-lane-share", type=float, default=None,
                        help="Reserve this share of the P95 queue (0-0.5) for the own-history detector's "
                             "best entities that the fusion did not queue. 0 = off (default). Needs "
                             "--fusion-own-history. The planted-anomaly re-check reports the queue with "
                             "and without it on every run (docs/panel_features.md, ledger 13.4).")
    parser.add_argument("--pattern-lane-share", type=float, default=None,
                        help="Share of the fused P95 queue (0-0.5) reserved for entities that match a "
                             "CONFIRMED pattern of the register (tools/pattern_memory.py) and fell below the "
                             "cut. Default 0.1; does nothing while no pattern is confirmed. 0 = off.")
    parser.add_argument("--vae-standardize-input", action=argparse.BooleanOptionalAction, default=True,
                        help="Standardise the VAE's one-hot input on the train rows when not "
                             "stacking (default on; stacking always did this).")
    parser.add_argument("--run-diagnostic-suite", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Cross-validate this run's IF+VAE against the vendored, "
                             "optional IF-VAE Diagnostic Suite (tools/if_vae_diagnostic_suite; "
                             "auto-installed from that local path when needed) and add the "
                             "'Diagnóstico cruzado IF-VAE' and "
                             "'Interpretación y recomendaciones' report chapters (default ON "
                             "as of 2026-09-05). Runs label-free -- see CONTEXT.md "
                             "\"IF-VAE Diagnostic Suite integration\". "
                             "--no-run-diagnostic-suite skips the whole phase.")
    parser.add_argument("--diagnostic-sensitivity-grid", type=float, nargs="*",
                        default=None, metavar="P",
                        help="Percentile thresholds (each in (0,1)) the diagnostic "
                             "chapter's sensitivity section sweeps (default 0.90 0.95 0.99, "
                             "this project's own P90/P95/P99 operating points). Pass with no "
                             "values to disable that section (NOT_REQUESTED).")
    parser.add_argument("--diagnostic-entity-view", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Add the entity-aggregated view to the diagnostic chapter's "
                             "scope section (default ON; the aggregation rule is the same "
                             "max-per-entity rule already used elsewhere in this pipeline).")
    parser.add_argument("--diagnostic-stability-refits", type=int, default=None,
                        help="Independent seed refits used to measure IF/VAE alert-set "
                             "stability (default 3). VAE refits are full training runs -- "
                             "this is the most expensive part of the diagnostic chapter. "
                             "Pass 0 to disable (reports UNAVAILABLE with a stated reason).")
    parser.add_argument("--diagnostic-segment-column", type=str, default=None,
                        help="Column in the raw panel used for the diagnostic chapter's "
                             "per-segment breakdown (default 'segment', falling back to "
                             "'despuestocolaboradoragrupado' if 'segment' is absent -- only "
                             "for that built-in default, see _SEGMENT_NAME_FALLBACKS). "
                             "Point this at any other categorical column your real panel "
                             "carries, e.g. --diagnostic-segment-column region -- an "
                             "explicit value here never falls back, it must exist as given. "
                             "Pass an empty string (--diagnostic-segment-column '') to "
                             "disable the breakdown.")
    parser.add_argument("--auto-install-suite", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Auto-install the vendored IF-VAE Diagnostic Suite "
                             "(tools/if_vae_diagnostic_suite) into this environment if it "
                             "is not already importable (default ON; always installs from "
                             "this repo's own vendored copy, never from an index). "
                             "--no-auto-install-suite requires it pre-installed instead.")
    parser.add_argument("--skip-dependency-check", action="store_true", default=False,
                        help="Skip the startup check that every package in requirements.txt "
                             "is installed at or above its minimum version (default: check "
                             "runs). Use on a pre-vetted environment (a pinned Docker image, "
                             "an air-gapped machine without pip index access) where the check "
                             "itself is unnecessary or cannot succeed.")
    parser.add_argument("--auto-install-deps", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="If the dependency check above finds a missing or outdated "
                             "package, install it automatically (`pip install --upgrade`) "
                             "(default ON -- a missing/outdated dependency is fixed directly "
                             "instead of stopping the run). --no-auto-install-deps switches to "
                             "check-only: log the problem and the exact `pip install` command, "
                             "then stop, without modifying the active Python environment.")
    parser.add_argument("--diagnostic-experiment-contamination-grid", type=float, nargs="*",
                        default=None, metavar="C",
                        help="Isolation Forest operating points (top-c%% of the score) compared "
                             "in the diagnostic chapter's §9 'Sensibilidad del punto de "
                             "operación' experiment (default 0.02 0.01 0.005). Score cut-offs "
                             "only: contamination does not change the forest, so nothing is "
                             "refitted. Pass with no values to disable.")
    parser.add_argument("--diagnostic-experiment-capacity-grid", type=int, nargs="*",
                        default=None, metavar="DIM",
                        help="VAE latent_dim values for §9 'Capacidad y dimensión latente'. "
                             "Default: automatic points around the production width (½x, 2x, "
                             "4x latent_dim and ½x/2x hidden width). Each point is a VAE "
                             "retrain drawn from the shared budget. Pass with no values to "
                             "switch the sweep off.")
    parser.add_argument("--diagnostic-experiment-beta-grid", type=float, nargs="*",
                        default=None, metavar="BETA",
                        help="VAE beta values for §9 'Beta y programación KL'. Default: "
                             "automatic (0.25x and 4x the production beta, plus kl_anneal_epochs "
                             "0 and =epochs). Pass with no values to skip the beta points.")
    parser.add_argument("--diagnostic-experiment-vae-fit-budget", type=int, default=None,
                        metavar="N",
                        help="Total VAE retrains the §9 experiments may use (default 16: 1 noise control + 1 one-hot control + "
                             "5 + 4 + 3 + 2; 0 = none, the VAE-based points become NOT_REQUESTED).")
    parser.add_argument("--diagnostic-experiment-families", type=str, nargs="*", default=None,
                        metavar="FAMILY",
                        help="§9 families to run (default all): capacity beta_kl loss_by_type "
                             "ablation backtest window_stability.")
    parser.add_argument("--run-sensitivity-analysis", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Run the post-training variable/data-quality sensitivity study "
                             "without refitting either detector (default ON).")
    parser.add_argument("--sensitivity-max-test-rows", type=int, default=5000,
                        help="Maximum test records sampled for perturbation scoring "
                             "(default 5000; full entity histories are retained).")
    parser.add_argument("--sensitivity-combination-top-k", type=int, default=6,
                        help="Highest-leverage variables used for pairwise-removal scenarios "
                             "(default 6).")
    parser.add_argument("--sensitivity-random-subsets", type=int, default=5,
                        help="Random variable subsets per missing-information level for the "
                             "fan chart (default 5).")
    parser.add_argument("--sensitivity-missing-levels", type=float, nargs="*", default=None,
                        metavar="P",
                        help="Fractions of inputs removed/zeroed in data-quality stress tests "
                             "(default 0.10 0.25 0.50 0.75 0.90).")
    parser.add_argument("--sensitivity-high-zero-cutoff", type=float, default=0.90,
                        help="Record-level share of zero-or-missing inputs used for the "
                             "exclusion analysis (default 0.90).")
    parser.add_argument("--exact-zero-row-cutoff", type=float, default=0.90,
                        help="Record-level share of input columns that must be an exact 0 "
                             "for the row to be dropped from the panel before the split, "
                             "fitting, and every downstream artifact (default 0.90).")
    parser.add_argument("--run-event-supervision", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Phase 8c: evaluate IF/VAE against reviewed event labels, decide "
                             "gate 4.5 and (if authorised) run supervised challengers. Does "
                             "nothing when no labels file is found (default ON).")
    parser.add_argument("--labels-path", type=str, default=None,
                        help="CSV (comma or semicolon), xlsx or parquet with at least entity_id, codmes and target (plus "
                             "optional label_status, episode_id, maturity_date). Default: the "
                             "newest file under data/reviewed_labels/.")
    parser.add_argument("--labels-dir", type=str, default=None,
                        help="Folder searched when --labels-path is not given "
                             "(default data/reviewed_labels/).")
    parser.add_argument("--labels-entity-column", type=str, default=None,
                        help="Entity column in the labels file (default: auto-detect entity_id/...).")
    parser.add_argument("--labels-period-column", type=str, default=None,
                        help="Month column in the labels file (default: auto-detect codmes/period/...).")
    parser.add_argument("--labels-target-column", type=str, default=None,
                        help="Target column in the labels file (default: auto-detect target/label/...).")
    parser.add_argument("--labels-status-column", type=str, default=None,
                        help="Status column (default: auto-detect label_status).")
    parser.add_argument("--labels-usable-statuses", type=str, nargs="+",
                        default=None,
                        help="label_status values that count as a usable decision "
                             "(default: confirmed adjudicated). pending/uncertain/conflict/"
                             "superseded/withdrawn are never negatives.")
    parser.add_argument("--labels-unlisted-as-negative", action="store_true",
                        help="Treat panel rows the labels file does not mention as confirmed "
                             "negatives. Only for an exhaustive base; vetoed by the gate unless "
                             "--labels-audit-attested.")
    parser.add_argument("--labels-audit-attested", action="store_true",
                        help="Attest that unlisted rows were audited as negatives.")
    parser.add_argument("--labels-formal-calc-ok", action="store_true",
                        help="Attest that the formal sample-size calculation (Riley/pmsampsize) "
                             "is satisfied; required for the green gate level.")
    parser.add_argument("--label-horizon-months", type=int, default=1,
                        help="Months a label needs to be mature (default 1).")
    parser.add_argument("--label-confirm-delay-months", type=int, default=0,
                        help="Operational delay to confirm a label, in months (default 0).")
    parser.add_argument("--label-maturity-buffer-months", type=int, default=0,
                        help="Extra maturity buffer, in months (default 0).")
    parser.add_argument("--label-washout-months", type=int, default=1,
                        help="Non-positive months that close an episode (default 1: only "
                             "consecutive positive months collapse into one episode).")
    parser.add_argument("--labels-as-of", type=str, default=None,
                        help="Point-in-time cut-off (YYYYMM or YYYY-MM-DD) for maturity and "
                             "label availability (default: last panel month).")
    parser.add_argument("--review-capacity-k", type=int, default=None,
                        help="Rows the business can review per evaluation window (K for "
                             "precision@K/recall@K). Default: 5%% of eligible rows (an assumption).")
    parser.add_argument("--hazard-horizon-months", type=int, default=3,
                        help="Horizon H of the discrete-hazard challenger: 'a new episode "
                             "starts within H months' (default 3).")
    parser.add_argument("--tune-with-labels", choices=("auto", "off"), default="auto",
                        help="IF tuning objective: 'auto' uses average precision against the "
                             "reviewed labels of the validation months when gate 4.5 authorises "
                             "them (and there are enough positives), otherwise the label-free "
                             "tail_separation; 'off' never uses labels for model selection.")
    parser.add_argument("--tune-min-positive-rows", type=int, default=10,
                        help="Minimum mature positive rows in the validation months for the "
                             "labelled tuning objective (default 10).")
    parser.add_argument("--iforest-max-samples-range", type=int, nargs=2, default=None,
                        metavar=("LO", "HI"),
                        help="Absolute rows-per-tree range searched by the IF tuner "
                             "(default 1024 32768, capped to the rows available).")
    parser.add_argument("--iforest-selection-top-k", type=int, default=None, metavar="K",
                        help="How many of the completed IF tuning trials get replicated "
                             "with --iforest-noise-seeds seeds each before deploying one "
                             "(default 5; bounds the post-tuning selection phase's cost "
                             "independent of --iforest-trials). 1 keeps the "
                             "margin-vs-untuned-default check but drops the "
                             "prefer-the-cheaper-near-tied-trial refinement. 0 skips the "
                             "whole phase and deploys the tuner's single-seed winner "
                             "directly -- no noise-floor or margin check at all. See "
                             "PipelineConfig.iforest_selection_top_k for what each level "
                             "guarantees; lower it on a large real panel where the "
                             "wall-clock cost of this phase matters.")
    parser.add_argument("--iforest-noise-seeds", type=int, default=None, metavar="N",
                        help="Seeds used to replicate the IF tuning selection (default 3, "
                             "minimum 2). Multiplies the selection phase's cost together "
                             "with --iforest-selection-top-k.")
    parser.add_argument("--event-challengers", choices=("off", "auto", "force"), default="auto",
                        help="Supervised challengers: off; auto = only if gate 4.5 authorises "
                             "them (default); force = exploratory run despite a red gate.")
    parser.add_argument("--event-bootstrap-reps", type=int, default=100,
                        help="Entity-cluster bootstrap replicates for the intervals (0 = off).")
    parser.add_argument("--contamination", type=float, default=None,
                        help="Isolation Forest operating-point contamination, used by both "
                             "the tuned and untuned paths (default 0.02; must be in (0, 0.5]). "
                             "Does not affect score_samples()/ranking, only predict()/"
                             "decision_function() and the P95 checkpoint export's downstream "
                             "consumers -- see docs/models_isolation_forest.md §2b.")
    parser.add_argument("--p95-percentile", type=float, default=None,
                        help="Percentile of in-time IF scores above which a row is exported "
                             "in the Phase 6c checkpoint gate before the VAE runs (default 95).")
    parser.add_argument("--oot-min-percentile", type=float, default=95.0,
                        help="Percentile of the OOT score distribution above which an "
                             "individual is exported in the risk-ranked Excel (default "
                             "95, for the control workbook). Ties at the cutoff are retained. Each row is also "
                             "graded p90/p95/p99. Overridden by "
                             "--top-n when that is set.")
    parser.add_argument("--top-n", type=int, default=None,
                        help="Export a FIXED headcount instead of the percentile cut "
                             "(default: unset, percentile mode). Pass 0 or a negative "
                             "value to force percentile mode explicitly.")
    parser.add_argument("--n-val-periods", type=int, default=2,
                        help="Validation months for tuning + threshold calibration (default 2).")
    parser.add_argument("--n-test-periods", type=int, default=3,
                        help="Trailing test months, reported but never tuned on (default 3).")
    parser.add_argument("--n-oot-periods", type=int, default=3,
                        help="Trailing months reserved AFTER test, exclusively for the OOT "
                             "Excel deliverable -- never used for fitting, tuning, threshold "
                             "calibration, or test-set metrics (default 3: the last 3 months).")
    parser.add_argument("--analyst-identity-columns", type=str, nargs="*", default=None,
                        metavar="COLUMN",
                        help="Source column(s) shown below the entity ID in the analyst profile, "
                             "one row per field in the order given (default: 'puesto', or "
                             "dashboard.identity_columns of configs/pipeline.yaml). Missing values "
                             "are shown as unavailable. Folded into --identification-columns "
                             "automatically: none of them is ever a model feature either.")
    parser.add_argument("--identification-columns", type=str, nargs="*", default=None,
                        metavar="COLUMN",
                        help="Panel columns that identify/describe a record for a human reader "
                             "(job title, name, area, an internal reference number, a segment/"
                             "grouping column used elsewhere in the report, ...) and must never be "
                             "a model feature, in ANY phase (default: none besides "
                             "--analyst-identity-columns, which is folded in automatically). This "
                             "list is a SUPERSET of --analyst-identity-columns: a column named only "
                             "here is excluded from modelling but NOT shown in the dashboard card. "
                             "Columns named here ARE still shown wherever identification is the "
                             "point regardless: the OOT Excel export, the raw data profile. "
                             "Default: data.identification_columns of configs/pipeline.yaml.")
    parser.add_argument("--vae-categorical-representation", choices=("onehot", "embedding"), default=None,
                        help="How the VAE receives categorical variables: 'embedding' (one index per "
                             "variable, learned embeddings, one contribution per variable) or 'onehot' "
                             "(original MLP over dummy columns; migration/control). Default: vae."
                             "categorical_representation of configs/pipeline.yaml.")
    parser.add_argument("--config", type=str, default=None, metavar="PATH",
                        help="Single configuration file for the diagnostic knobs (segment "
                             "column, analyst identity columns, experiment grids). Default: "
                             "configs/pipeline.yaml next to main.py if it exists. Precedence: "
                             "CLI flag > value set in code > file > built-in default.")
    parser.add_argument("--second-pass-spec", type=str, default=None, metavar="PATH",
                        help="Second modelling pass: YAML spec of variables/rows to exclude, each "
                             "with a written reason (see configs/second_pass.example.yaml). Use "
                             "`python second_pass.py --spec PATH`, which isolates the outputs "
                             "under artifacts/passes/<run_label>/; main.py refuses it otherwise.")
    parser.add_argument("--dominance-threshold", type=float, default=0.5, metavar="SHARE",
                        help="Phase 8d: share of the OOT queue held by its largest pattern above "
                             "which the queue is reported as dominated (default 0.5).")
    parser.add_argument("--threshold-method", default="pot", choices=["pot", "percentile"],
                        help="Threshold calibration on validation scores (default 'pot').")
    parser.add_argument("--threshold-percentile", type=float, default=99.0,
                        help="Percentile for --threshold-method percentile (default 99).")
    parser.add_argument("--threshold-target-far", type=float, default=1e-3,
                        help="Target false-alarm rate for POT calibration (default 1e-3).")
    parser.add_argument("--top-fraction", type=float, default=0.10,
                        help="OOT top fraction exported to Excel (default 0.10 = top decile).")
    parser.add_argument("--quick", action="store_true",
                        help="Tiny fast smoke run (500 individuals, 13 periods, 5 trials, 5 epochs).")
    parser.add_argument("--full", action="store_true",
                        help="Spec-scale run (100000 individuals, 10 periods, more trials).")
    return parser


#: argparse dest -> the file-managed PipelineConfig attribute it sets.
_FILE_MANAGED_DESTS = {
    "fusion_own_history": "fusion_own_history",
    "own_history_lane_share": "own_history_lane_share",
    "pattern_lane_share": "pattern_lane_share",
    "run_diagnostic_suite": "run_diagnostic_suite",
    "auto_install_suite": "diagnostic_auto_install_suite",
    "diagnostic_segment_column": "diagnostic_segment_column",
    "diagnostic_entity_view": "diagnostic_entity_view",
    "diagnostic_stability_refits": "diagnostic_stability_refits",
    "diagnostic_sensitivity_grid": "diagnostic_sensitivity_grid",
    "analyst_identity_columns": "analyst_identity_columns",
    "identification_columns": "identification_columns",
    "diagnostic_experiment_contamination_grid": "diagnostic_experiment_contamination_grid",
    "diagnostic_experiment_capacity_grid": "diagnostic_experiment_capacity_grid",
    "diagnostic_experiment_beta_grid": "diagnostic_experiment_beta_grid",
    "diagnostic_experiment_vae_fit_budget": "diagnostic_experiment_vae_fit_budget",
    "diagnostic_experiment_families": "diagnostic_experiment_families",
    "vae_categorical_representation": "vae_categorical_representation",
    "iforest_selection_top_k": "iforest_selection_top_k",
    "iforest_noise_seeds": "iforest_noise_seeds",
}


def _cli_explicit_fields(args: argparse.Namespace) -> set:
    """File-managed attributes the user gave on the command line (so the file never wins).

    ``main()`` records the dests actually present in argv; without that (programmatic
    callers, tests) a value different from the parser's default counts as explicit.
    """
    seen = getattr(args, "_explicit_dests", None)
    if seen is None:
        parser = build_arg_parser()
        seen = {d for d in _FILE_MANAGED_DESTS
                if getattr(args, d, None) != parser.get_default(d)}
    return {_FILE_MANAGED_DESTS[d] for d in seen if d in _FILE_MANAGED_DESTS}


def _explicit_dests(parser: argparse.ArgumentParser, argv: Optional[list]) -> set:
    tokens = list(sys.argv[1:] if argv is None else argv)
    out = set()
    for action in parser._actions:  # noqa: SLF001 - stable argparse internals
        for opt in action.option_strings:
            if any(tok == opt or tok.startswith(opt + "=") for tok in tokens):
                out.add(action.dest)
    return out


def _lane_share_arg(args: argparse.Namespace) -> float:
    """``--own-history-lane-share``; absent (None) means off (0)."""
    value = getattr(args, "own_history_lane_share", None)
    return 0.0 if value is None else float(value)


def _pattern_lane_arg(args: argparse.Namespace) -> float:
    """``--pattern-lane-share``; absent (None) means the default, 0.1 (on)."""
    value = getattr(args, "pattern_lane_share", None)
    return 0.1 if value is None else float(value)


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    if args.quick and args.full:
        raise SystemExit("--quick and --full are mutually exclusive.")
    preset = _QUICK if args.quick else (_FULL if args.full else {})
    # --best-params is sugar for --reuse-trained --no-suite combined; either the
    # shorthand or the two underlying flags (also combinable on their own) have
    # the same effect from here on.
    reuse_trained = args.reuse_trained or args.best_params
    no_suite = args.no_suite or args.best_params

    def resolve(name):
        explicit = getattr(args, name)
        if explicit is not None:
            return explicit
        if name in preset:
            return preset[name]
        return _BASE[name]

    config = PipelineConfig(
        n_individuals=resolve("n_individuals"),
        n_periods=resolve("n_periods"),
        seed=args.seed,
        numeric_transform=args.numeric_transform,
        iforest_numeric_view=args.iforest_numeric_view,
        run_default_check=args.run_default_check,
        default_check_plantings=args.default_check_plantings,
        categorical_encoding=args.categorical_encoding,
        rare_min_frequency=args.rare_min_frequency,
        impute_numeric=("median" if args.no_zero_impute else "zero"),
        supervised=args.supervised,
        live_view=args.live_view,
        console_ui=args.console_ui,
        panel_features=args.panel_features,
        tune=(False if reuse_trained else resolve("tune")),
        reuse_trained=reuse_trained,
        iforest_trials=resolve("iforest_trials"),
        vae_trials=resolve("vae_trials"),
        vae_epochs=resolve("vae_epochs"),
        # --top-n 0 (or negative) is the explicit "use percentile mode" escape
        # hatch; unset (None) already means percentile mode by default.
        top_n=(None if args.top_n is not None and args.top_n <= 0 else args.top_n),
        oot_min_percentile=args.oot_min_percentile,
        top_fraction=args.top_fraction,
        n_val_periods=args.n_val_periods,
        n_test_periods=args.n_test_periods,
        n_oot_periods=args.n_oot_periods,
        threshold_method=args.threshold_method,
        threshold_percentile=args.threshold_percentile,
        threshold_target_far=args.threshold_target_far,
        stack_iforest_into_vae=args.stack_iforest_into_vae,
        score_fusion=args.score_fusion,
        fusion_rule=args.fusion_rule,
        fusion_own_history=bool(args.fusion_own_history),
        own_history_lane_share=_lane_share_arg(args),
        pattern_lane_share=_pattern_lane_arg(args),
        vae_standardize_input=args.vae_standardize_input,
        run_diagnostic_suite=(False if no_suite else args.run_diagnostic_suite),
        diagnostic_entity_view=args.diagnostic_entity_view,
        diagnostic_auto_install_suite=args.auto_install_suite,
        skip_dependency_check=args.skip_dependency_check,
        auto_install_deps=args.auto_install_deps,
        run_sensitivity_analysis=(False if no_suite else args.run_sensitivity_analysis),
        sensitivity_max_test_rows=args.sensitivity_max_test_rows,
        sensitivity_combination_top_k=args.sensitivity_combination_top_k,
        sensitivity_random_subsets_per_level=args.sensitivity_random_subsets,
        sensitivity_high_zero_cutoff=args.sensitivity_high_zero_cutoff,
        exact_zero_row_cutoff=args.exact_zero_row_cutoff,
        run_event_supervision=args.run_event_supervision,
        labels_path=args.labels_path,
        labels_entity_col=args.labels_entity_column,
        labels_period_col=args.labels_period_column,
        labels_target_col=args.labels_target_column,
        labels_status_col=args.labels_status_column,
        labels_unlisted_as_negative=args.labels_unlisted_as_negative,
        labels_audit_attested=args.labels_audit_attested,
        labels_formal_calc_ok=args.labels_formal_calc_ok,
        label_horizon_months=args.label_horizon_months,
        label_confirm_delay_months=args.label_confirm_delay_months,
        label_maturity_buffer_months=args.label_maturity_buffer_months,
        label_washout_months=args.label_washout_months,
        labels_as_of=args.labels_as_of,
        review_capacity_k=args.review_capacity_k,
        hazard_horizon_months=args.hazard_horizon_months,
        event_challengers=args.event_challengers,
        event_bootstrap_reps=args.event_bootstrap_reps,
        tune_with_labels=args.tune_with_labels,
        tune_min_positive_rows=args.tune_min_positive_rows,
    )
    config.config_file = args.config
    if args.vae_categorical_representation is not None:
        config.vae_categorical_representation = args.vae_categorical_representation
    config.cli_explicit = tuple(sorted(_cli_explicit_fields(args)))
    if args.iforest_max_samples_range is not None:
        lo, hi = args.iforest_max_samples_range
        if not 2 <= lo <= hi:
            raise SystemExit("--iforest-max-samples-range needs 2 <= LO <= HI.")
        config.iforest_max_samples_range = (int(lo), int(hi))
    if args.iforest_selection_top_k is not None:
        if args.iforest_selection_top_k < 0:
            raise SystemExit("--iforest-selection-top-k must be >= 0 (0 = skip the phase).")
        config.iforest_selection_top_k = args.iforest_selection_top_k
    if args.iforest_noise_seeds is not None:
        if args.iforest_noise_seeds < 2:
            raise SystemExit("--iforest-noise-seeds must be >= 2 (needs a standard deviation).")
        config.iforest_noise_seeds = args.iforest_noise_seeds
    if args.tune_min_positive_rows < 1:
        raise SystemExit("--tune-min-positive-rows must be at least 1.")
    if args.labels_dir is not None:
        config.labels_dir = args.labels_dir
    if args.labels_usable_statuses is not None:
        config.labels_usable_statuses = tuple(args.labels_usable_statuses)
    if args.identification_columns is not None:
        config.identification_columns = tuple(args.identification_columns)
    if args.analyst_identity_columns is not None:
        config.analyst_identity_columns = tuple(args.analyst_identity_columns)
    for _flag, _val in (("--label-horizon-months", args.label_horizon_months),
                        ("--label-confirm-delay-months", args.label_confirm_delay_months),
                        ("--label-maturity-buffer-months", args.label_maturity_buffer_months),
                        ("--hazard-horizon-months", args.hazard_horizon_months)):
        if _val < 0 or (_flag == "--hazard-horizon-months" and _val < 1):
            raise SystemExit(f"{_flag} must be a non-negative number of months (hazard: at least 1).")
    if args.label_washout_months < 1:
        raise SystemExit("--label-washout-months must be at least 1.")
    if args.review_capacity_k is not None and args.review_capacity_k < 1:
        raise SystemExit("--review-capacity-k must be a positive number of rows.")
    if args.event_bootstrap_reps < 0:
        raise SystemExit("--event-bootstrap-reps cannot be negative.")
    # Validated here rather than inside the diagnostic bridge: a malformed
    # grid should stop the run at argument-parsing time, not halfway through
    # a fitted pipeline. `is not None` (not truthiness): `--diagnostic-
    # sensitivity-grid` with no values parses to `[]`, which must override
    # the dataclass default to "disabled", not be indistinguishable from the
    # flag never being passed.
    if args.diagnostic_sensitivity_grid is not None:
        grid = tuple(float(p) for p in args.diagnostic_sensitivity_grid)
        if any(not 0.0 < p < 1.0 for p in grid):
            raise SystemExit(
                "--diagnostic-sensitivity-grid takes percentile thresholds in (0, 1)."
            )
        config.diagnostic_sensitivity_grid = grid
    if args.diagnostic_stability_refits is not None:
        if args.diagnostic_stability_refits < 0:
            raise SystemExit("--diagnostic-stability-refits cannot be negative.")
        config.diagnostic_stability_refits = args.diagnostic_stability_refits
    # `is not None` here too: an explicit empty string ("disable the
    # breakdown") must override the "segment" default, and must be told
    # apart from the flag never being passed at all.
    if args.diagnostic_segment_column is not None:
        config.diagnostic_segment_column = args.diagnostic_segment_column
    if args.diagnostic_experiment_contamination_grid is not None:
        grid = tuple(float(c) for c in args.diagnostic_experiment_contamination_grid)
        if any(not 0.0 < c < 0.5 for c in grid):
            raise SystemExit(
                "--diagnostic-experiment-contamination-grid takes values in (0, 0.5)."
            )
        config.diagnostic_experiment_contamination_grid = grid
    if args.diagnostic_experiment_capacity_grid is not None:
        grid = tuple(int(d) for d in args.diagnostic_experiment_capacity_grid)
        if any(d <= 0 for d in grid):
            raise SystemExit(
                "--diagnostic-experiment-capacity-grid takes positive integers."
            )
        config.diagnostic_experiment_capacity_grid = grid
    if args.diagnostic_experiment_beta_grid is not None:
        grid = tuple(float(b) for b in args.diagnostic_experiment_beta_grid)
        if any(b <= 0 for b in grid):
            raise SystemExit("--diagnostic-experiment-beta-grid takes positive values.")
        config.diagnostic_experiment_beta_grid = grid
    if args.diagnostic_experiment_vae_fit_budget is not None:
        if args.diagnostic_experiment_vae_fit_budget < 0:
            raise SystemExit("--diagnostic-experiment-vae-fit-budget cannot be negative.")
        config.diagnostic_experiment_vae_fit_budget = args.diagnostic_experiment_vae_fit_budget
    if args.diagnostic_experiment_families is not None:
        from src.evaluation.ifvae_experiments import ALL_FAMILIES

        bad = [f for f in args.diagnostic_experiment_families if f not in ALL_FAMILIES]
        if bad:
            raise SystemExit(f"Unknown §9 family {bad}; valid: {list(ALL_FAMILIES)}.")
        config.diagnostic_experiment_families = tuple(args.diagnostic_experiment_families)
    if args.sensitivity_max_test_rows <= 0:
        raise SystemExit("--sensitivity-max-test-rows must be positive.")
    if args.sensitivity_combination_top_k < 2:
        raise SystemExit("--sensitivity-combination-top-k must be at least 2.")
    if args.sensitivity_random_subsets <= 0:
        raise SystemExit("--sensitivity-random-subsets must be positive.")
    if not 0.0 < args.sensitivity_high_zero_cutoff <= 1.0:
        raise SystemExit("--sensitivity-high-zero-cutoff must be in (0, 1].")
    if not 0.0 < args.exact_zero_row_cutoff <= 1.0:
        raise SystemExit("--exact-zero-row-cutoff must be in (0, 1].")
    if args.sensitivity_missing_levels is not None:
        levels = tuple(float(p) for p in args.sensitivity_missing_levels)
        if any(not 0.0 < p <= 1.0 for p in levels):
            raise SystemExit("--sensitivity-missing-levels values must be in (0, 1].")
        config.sensitivity_missing_levels = levels
    # Both apply after construction so they override the dataclass's own
    # `default_factory` dict rather than requiring the CLI to rebuild it.
    if args.contamination is not None:
        config.iforest_params["contamination"] = args.contamination
    if args.p95_percentile is not None:
        config.p95_percentile = args.p95_percentile
    config.second_pass_spec = args.second_pass_spec
    config.dominance_threshold = args.dominance_threshold
    return _enforce_model_training_contract(config)


def _close_run_as(status: str, error: Optional[str], live_view: bool) -> None:
    """Close the active run's event stream and refresh the flow diagram.

    Shared by the failure and cancellation paths so both leave a complete,
    parseable `run_events.jsonl` (ending in a real `run_ended` event) plus an
    up-to-date static diagram, instead of a stream that simply stops.
    """
    ctx = observability.current_run()
    if ctx is None:
        return
    observability.end_run(ctx, status=status, error=error)
    try:
        from src.reporting import build_flow_visualization

        # Runs on the abnormal paths especially: seeing exactly which phase
        # stopped is the whole point of the diagram here.
        build_flow_visualization(events_path=ctx.events_path, run_id=ctx.run_id)
    except Exception:
        pass
    if live_view:
        # The live view's HTTP server dies with this process. Hold briefly so
        # its 1s poll can read the final `run_ended` state and render
        # "cancelled"/"failed" before the connection drops -- otherwise the
        # page's last successful poll is a stale "running" snapshot. The page
        # also detects a dropped connection on its own (see
        # `flow_visualization._LIVE_HTML`), so this is a nicety, not the
        # mechanism it depends on.
        time.sleep(1.5)


def _install_sigbreak_handler() -> None:
    """Route Ctrl+Break (Windows `SIGBREAK`) through the same clean shutdown
    as Ctrl+C (`SIGINT`/`KeyboardInterrupt`).

    Verified empirically 2026-08-19, not assumed: `signal.getsignal(signal.
    SIGBREAK)` reads `0` (`SIG_DFL`) by default on this interpreter -- unlike
    `SIGINT`, which CPython wires to `default_int_handler` (i.e. `raise
    KeyboardInterrupt`) out of the box. Left at its default, a Ctrl+Break
    hard-kills the process at the OS level (`STATUS_CONTROL_C_EXIT`) before
    any Python `except` clause ever runs -- confirmed by reproducing it on a
    bare `time.sleep()` script with no application code involved. SIGBREAK is
    Windows-only, so this is a no-op (the `hasattr` guard) everywhere else,
    where Ctrl+C alone already raises `KeyboardInterrupt` correctly.
    """
    if not hasattr(signal, "SIGBREAK"):
        return

    def _raise_keyboard_interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGBREAK, _raise_keyboard_interrupt)


def main(argv: Optional[list] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args._explicit_dests = _explicit_dests(parser, argv)
    config = config_from_args(args)
    _install_sigbreak_handler()
    try:
        run_pipeline(config)
    except KeyboardInterrupt:
        # NOTE: KeyboardInterrupt inherits from BaseException, *not* Exception,
        # so the `except Exception` below never saw a Ctrl+C. The run's event
        # stream was left without a terminating `run_ended` event, and the live
        # view kept showing the interrupted phase as "running" forever.
        #
        # The dashboard is stopped first on every abnormal path: a Live display
        # owns the bottom of the terminal until it is torn down, so anything
        # logged or printed before that gets interleaved with its repaints.
        console_ui.stop_dashboard()
        logger = setup_logging()
        logger.warning("Run cancelled by user (KeyboardInterrupt).")
        _close_run_as("cancelled", "KeyboardInterrupt: cancelled by user", config.live_view)
        raise SystemExit(130)  # 128 + SIGINT, the conventional shell exit code
    except Exception as exc:
        # The API wrapper already closes its own run. Keep this defensive call
        # for CLI setup failures; closure is idempotent and never reopens a run.
        console_ui.stop_dashboard()
        _close_run_as("failed", f"{type(exc).__name__}: {exc}", config.live_view)
        raise
    finally:
        # Belt and braces: SystemExit/GeneratorExit and any path that skipped
        # the handlers above still leave the terminal usable. Idempotent.
        console_ui.stop_dashboard()


if __name__ == "__main__":
    main()
