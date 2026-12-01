"""Phase 8c: reviewed event labels -> evaluation of IF/VAE, gate 4.5, challengers.

The single entry point ``main.py`` calls after the detectors are fitted and
scored. It never trains IF/VAE and never lets labels influence a score:

1. **Load** the external labels file (``entity_id``, ``codmes``, ``target`` plus
   optional status/episode/maturity columns) and align it to the panel.
2. **Gate 4.5**: count mature independent positive episodes, entities, temporal
   origins and out-of-sample positives; decide the level and the authorised
   families (:mod:`src.evaluation.label_gate`).
3. **Evaluate** the frozen IF and VAE scores against those labels on the test and
   OOT windows, for two targets: the *current-month* label and *a new episode
   starts within H months*. Results are descriptive unless a window has enough
   positive episodes (:mod:`src.evaluation.event_evaluation`).
4. **Challengers** (:mod:`src.models.event_challenger`) only when the gate
   authorises them (or ``force``), each family with its own fallback.

Fallbacks, so a missing or unusable file never stops the run: no file found ->
``no_labels_file``; unreadable/contract-violating file -> ``contract_error``;
red gate -> IF/VAE evaluation only. In every case the pipeline continues
unsupervised exactly as before.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.loader import PanelSchema
from src.evaluation.event_evaluation import evaluate_ranking
from src.evaluation.event_labels import (
    EventLabels,
    EventLabelsContractError,
    EventLabelsEmptyError,
    EventLabelsError,
    LabelSpec,
    find_labels_file,
    load_event_labels,
)
from src.evaluation.label_gate import GateThresholds, decide_gate, sufficiency_metrics
from src.models.event_challenger import ChallengerConfig, run_event_challengers
from src.utils import paths
from src.utils.logging_config import log_phase, setup_logging

__all__ = ["EventSupervisionConfig", "prepare_event_labels", "labels_for_tuning",
           "run_event_supervision"]

CHALLENGER_MODES = ("off", "auto", "force")


@dataclass(frozen=True)
class EventSupervisionConfig:
    labels_path: Optional[str] = None
    labels_dir: Optional[str] = paths.REVIEWED_LABELS_DIR
    spec: LabelSpec = field(default_factory=LabelSpec)
    thresholds: GateThresholds = field(default_factory=GateThresholds)
    challenger: ChallengerConfig = field(default_factory=ChallengerConfig)
    challenger_mode: str = "auto"
    formal_calculation_ok: bool = False
    unlisted_attested: bool = False
    out_dir: str = paths.REPORTS_DIR
    # R-07: logged random draws below the queue cut (src/evaluation/audit_sample.py).
    audit_log_path: Optional[str] = os.path.join(paths.ARTIFACTS_DIR, "audit_samples.jsonl")
    min_audited_entities: int = 30


def _windows(masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"test": masks["test"], "oot": masks["oot"]}


def _evaluate_baselines(labels: EventLabels, scores: dict[str, np.ndarray],
                        masks: dict[str, np.ndarray], cfg: EventSupervisionConfig) -> dict[str, Any]:
    """IF/VAE scores against the current-month target and the onset-in-H target."""
    ch = cfg.challenger
    y_haz, elig_haz, epi_haz = labels.horizon_target(ch.hazard_horizon_months)
    targets = {
        "current_month": (np.nan_to_num(labels.target), labels.usable, labels.episode_id),
        f"onset_within_{ch.hazard_horizon_months}m": (y_haz, elig_haz, epi_haz),
    }
    out: dict[str, Any] = {}
    for target_name, (y, eligible, episode) in targets.items():
        out[target_name] = {}
        for model, s in scores.items():
            out[target_name][model] = {
                window: evaluate_ranking(
                    np.asarray(s, dtype=float), y, eligible & mask, labels.entity, episode,
                    k=ch.review_capacity_k, n_boot=ch.n_boot, seed=ch.seed,
                    min_positive_episodes=ch.min_positive_episodes_conclusive,
                ) for window, mask in _windows(masks).items()
            }
    return out


def _flatten(evaluation: dict, challengers: dict) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(target, model, window, res, kind):
        ci = res.get("ci") or {}
        cal = res.get("calibration") or {}
        rows.append({
            "kind": kind, "target": target, "model": model, "window": window,
            **{k: res.get(k) for k in (
                "status", "eligible_rows", "n_positive_rows", "n_positive_episodes",
                "n_positive_entities", "event_rate_row", "k", "ap", "ap_baseline", "roc_auc",
                "precision_at_k", "recall_at_k", "episode_recall_at_k", "lift_at_k",
                "false_positives_at_k", "fp_per_1000_eligible", "conclusive")},
            "ap_ci_low": (ci.get("ap") or [None, None])[0], "ap_ci_high": (ci.get("ap") or [None, None])[1],
            "precision_at_k_ci_low": (ci.get("precision_at_k") or [None, None])[0],
            "precision_at_k_ci_high": (ci.get("precision_at_k") or [None, None])[1],
            **{f"cal_{k}": v for k, v in cal.items()}, "note": res.get("note"),
        })

    for target, by_model in evaluation.items():
        for model, by_window in by_model.items():
            for window, res in by_window.items():
                add(target, model, window, res, "detector")
    for family, result in (challengers.get("families") or {}).items():
        if result.get("status") != "executed":
            continue
        target = (f"onset_within_{challengers.get('hazard_horizon_months')}m"
                  if family == "discrete_hazard" else "current_month")
        for window, res in result["windows"].items():
            add(target, family, window, res, "challenger")
    return pd.DataFrame(rows)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def prepare_event_labels(
    *,
    cfg: EventSupervisionConfig,
    schema: PanelSchema,
    keys: pd.DataFrame,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Load the labels file, align it to the panel and decide gate 4.5.

    Split out of :func:`run_event_supervision` so the same loaded labels serve
    two consumers: hyper-parameter selection *before* the detectors are tuned
    (:func:`labels_for_tuning`, only when the gate authorises labels) and the
    post-hoc evaluation of Phase 8c. Never raises for a missing/empty/unusable
    file: it returns ``{"status": <no_labels_file|empty_labels_file|contract_error>,
    "reason": ...}`` and the pipeline carries on unsupervised.
    """
    log = setup_logging()
    with log_phase("event_supervision.load_labels"):
        path = find_labels_file(cfg.labels_path, cfg.labels_dir)
        if path is None:
            where = cfg.labels_path or cfg.labels_dir
            reason = (f"No se encontró el archivo de labels ({where!r}); la corrida sigue sin "
                      "supervisión, solo con IF/VAE.")
            log.info(reason)
            return {"status": "no_labels_file", "reason": reason, "searched": [cfg.labels_path, cfg.labels_dir]}
        try:
            labels = load_event_labels(path, schema, keys, cfg.spec)
        except EventLabelsEmptyError as exc:
            reason = (f"El archivo de labels {path!r} no tiene contenido utilizable ({exc}); se "
                      "ignora y la corrida sigue solo con IF/VAE.")
            log.warning(reason)
            return {"status": "empty_labels_file", "reason": reason, "source_path": path}
        except EventLabelsContractError as exc:
            reason = (f"El archivo de labels {path!r} no cumple el contrato mínimo: {exc}; se "
                      "ignora y la corrida sigue solo con IF/VAE.")
            log.warning(reason)
            return {"status": "contract_error", "reason": reason, "source_path": path}
        except EventLabelsError as exc:  # any future subclass: ignore, never crash
            reason = f"Labels no utilizables ({exc}); se ignoran y la corrida sigue solo con IF/VAE."
            log.warning(reason)
            return {"status": "contract_error", "reason": reason, "source_path": path}

    with log_phase("event_supervision.gate_4_5"):
        eval_rows = masks["test"] | masks["oot"]
        metrics = sufficiency_metrics(labels, eval_rows, cfg.thresholds)
        random_audit = _random_audit(labels, cfg)
        metrics["n_audited_nonalerts"] = random_audit["n_audited_nonalerts"]
        gate = decide_gate(metrics, labels.audit, cfg.thresholds,
                           formal_calculation_ok=cfg.formal_calculation_ok,
                           unlisted_attested=cfg.unlisted_attested)
        log.info("Compuerta 4.5: nivel %s (por conteo: %s) con %d episodio(s) positivo(s) maduro(s), "
                 "%d entidad(es); vetos: %s.", gate["level"], gate["level_by_count"],
                 metrics["n_mature_positive_episodes"], metrics["n_positive_entities"],
                 [v["code"] for v in gate["vetoes"]] or "ninguno")
    gate["random_audit"] = {k: v for k, v in random_audit.items() if k != "audited_mask"}
    return {"status": "loaded", "labels": labels, "gate": gate, "metrics": metrics,
            "random_audit": random_audit, "source_path": labels.source_path}


def _random_audit(labels: EventLabels, cfg: EventSupervisionConfig) -> dict[str, Any]:
    """Which usable labelled rows come from a logged random draw below the cut (R-07)."""
    from src.evaluation.audit_sample import audit_requirement, audited_rows, load_audit_draws

    draws = load_audit_draws(cfg.audit_log_path)
    mask = audited_rows(labels.entity, labels.month, draws) & np.asarray(labels.usable, dtype=bool)
    n_ent = int(pd.Series(labels.entity[mask]).nunique())
    return {**audit_requirement(n_ent, cfg.min_audited_entities), "audited_mask": mask,
            "n_draws": len(draws), "n_audited_rows": int(mask.sum()),
            "n_audited_negative_rows": int((mask & (labels.target == 0)).sum()),
            # None = no audit stream at all (the gate's note), 0 = a stream with no negatives yet.
            "n_audited_nonalerts": int((mask & (labels.target == 0)).sum()) if draws else None,
            "log_path": cfg.audit_log_path}


def _tuning_refusal(prepared: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Why reviewed labels may not tune this run, or None when they may (gate 4.5 and R-07)."""
    if not prepared:
        return {"reason": "labels not loaded (feature disabled)"}
    if prepared.get("status") != "loaded":
        return {"reason": f"labels unavailable ({prepared.get('status')})"}
    gate = prepared["gate"]
    if not gate.get("supervised_challengers_allowed"):
        return {"reason": f"gate 4.5 level {gate.get('level')!r} does not authorise labels",
                "gate_level": gate.get("level"), "vetoes": [v["code"] for v in gate.get("vetoes", [])]}
    audit = prepared.get("random_audit") or {}
    if not audit.get("sufficient"):
        return {"reason": f"labels may not tune: {audit.get('reason', 'no random audit sample below the cut (R-07)')}",
                "gate_level": gate.get("level")}
    return None


def labels_for_tuning(
    prepared: Optional[dict[str, Any]],
    *,
    in_mask: np.ndarray,
    val_mask: np.ndarray,
    min_positive_rows: int = 10,
) -> dict[str, Any]:
    """Reviewed labels as a model-selection target for the IF/VAE tuners.

    Used **only** when gate 4.5 authorises labels (level above ``rojo``, i.e.
    no veto and enough mature independent episodes) and the *validation months*
    hold at least ``min_positive_rows`` mature positive rows. The vector is aligned
    to the in-time rows (``in_mask``) and is ``NaN`` everywhere except the mature
    known rows of the validation window, so a tuner can neither train on labels
    nor score on rows whose outcome is not yet known. Anything else returns
    ``y=None`` with the reason, and tuning stays label-free.
    """
    def off(reason: str, **extra: Any) -> dict[str, Any]:
        return {"y": None, "used": False, "reason": reason, **extra}

    refusal = _tuning_refusal(prepared)
    if refusal is not None:
        return off(**refusal)
    gate = prepared["gate"]
    labels: EventLabels = prepared["labels"]
    in_mask = np.asarray(in_mask, dtype=bool)
    val_in = np.asarray(val_mask, dtype=bool)[in_mask]
    usable = np.asarray(labels.usable, dtype=bool)[in_mask]
    target = np.asarray(labels.target, dtype=float)[in_mask]
    y = np.full(target.shape[0], np.nan)
    keep = usable & val_in & ~np.isnan(target)
    y[keep] = target[keep]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    eps = labels.episode_id[in_mask][keep & (target == 1)]
    n_epi = int(len({e for e in eps if e}))
    if n_pos < min_positive_rows or n_neg < 1:
        return off(f"validation months hold {n_pos} mature positive row(s) and {n_neg} negative(s) "
                   f"(need >= {min_positive_rows} positives)", gate_level=gate.get("level"),
                   n_positive_rows=n_pos, n_negative_rows=n_neg)
    return {"y": y, "used": True, "reason": "gate 4.5 authorises labels", "gate_level": gate.get("level"),
            "n_positive_rows": n_pos, "n_negative_rows": n_neg, "n_positive_episodes": n_epi,
            "source_path": prepared.get("source_path")}


def run_event_supervision(
    *,
    cfg: EventSupervisionConfig,
    schema: PanelSchema,
    keys: pd.DataFrame,
    masks: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    X: Any,
    feature_names: list[str],
    prepared: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run the whole phase (see module docstring) and write its artifacts.

    Args:
        masks: Boolean row masks ``train``, ``val``, ``test`` and ``oot``.
        scores: ``{"if_score": ..., "vae_score": ...}``, higher = more anomalous.
        X, feature_names: The matrix the ridge/hazard challengers may use.
        prepared: Output of :func:`prepare_event_labels` when the caller already
            loaded the labels (e.g. before tuning); loaded here when ``None``.
    """
    log = setup_logging()
    if cfg.challenger_mode not in CHALLENGER_MODES:
        raise ValueError(f"challenger_mode must be one of {CHALLENGER_MODES}")

    if prepared is None:
        prepared = prepare_event_labels(cfg=cfg, schema=schema, keys=keys, masks=masks)
    if prepared["status"] != "loaded":
        return {k: v for k, v in prepared.items() if k not in ("labels", "gate", "metrics")}
    labels: EventLabels = prepared["labels"]
    gate = prepared["gate"]

    with log_phase("event_supervision.evaluate_detectors"):
        evaluation = _evaluate_baselines(labels, scores, masks, cfg)

    challengers: dict[str, Any] = {"status": "skipped", "reason": "Modo de challengers desactivado.", "families": {}}
    if cfg.challenger_mode != "off":
        with log_phase("event_supervision.challengers"):
            challengers = run_event_challengers(
                X=X, feature_names=feature_names, labels=labels, masks=masks,
                frozen_scores=scores, gate=gate, cfg=cfg.challenger,
                force=(cfg.challenger_mode == "force"),
            )

    with log_phase("event_supervision.write_artifacts"):
        os.makedirs(cfg.out_dir, exist_ok=True)
        gate_path = os.path.join(cfg.out_dir, os.path.basename(paths.LABEL_GATE_JSON))
        eval_path = os.path.join(cfg.out_dir, os.path.basename(paths.EVENT_EVALUATION_CSV))
        chal_path = os.path.join(cfg.out_dir, os.path.basename(paths.EVENT_CHALLENGERS_JSON))
        acta = {"source_path": labels.source_path, "audit": labels.audit, "gate": gate,
                "spec": {k: v for k, v in labels.spec.__dict__.items()}}
        with open(gate_path, "w", encoding="utf-8") as fh:
            json.dump(acta, fh, ensure_ascii=False, indent=2, default=_json_default)
        _flatten(evaluation, challengers).to_csv(eval_path, index=False)
        with open(chal_path, "w", encoding="utf-8") as fh:
            json.dump(challengers, fh, ensure_ascii=False, indent=2, default=_json_default)
    return {
        "status": "executed", "source_path": labels.source_path, "audit": labels.audit, "gate": gate,
        "evaluation": evaluation, "challengers": challengers,
        "artifacts": {"label_gate": os.path.abspath(gate_path),
                      "event_evaluation": os.path.abspath(eval_path),
                      "event_challengers": os.path.abspath(chal_path)},
    }
