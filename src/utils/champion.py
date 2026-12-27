"""The frozen, approved model ("champion") that ``produccion.py`` runs each month.

Data sources / inputs: the detectors saved by a complete run (``iforest.joblib``,
``vae_best.pt``), the fitted preprocessing state of that same run
(``candidate.joblib``) and its ``validation_scorecard.json``. Writes
``artifacts/champion/`` (models, state, scorecard, ``manifest.json``) and the
append-only ``promotions.jsonl``.
Created: 2026-12-27
Last modified: 2026-12-27
Changelog: 2026-12-27 — first version: candidate, promotion, verified load.

Why ``--reuse-trained`` is not enough: its contract hashes the training matrix, so
it (correctly) refuses any panel with a new month. Production needs the opposite
guarantee: the data moves every month and the MODEL does not. Here the contract
covers the model files, the fitted preprocessing, the configuration, the input
columns and the library versions, and says nothing about the rows.

What stays frozen: imputers, scalers, encoders, both detectors, every setting that
can change the queue. What is recomputed each month, on purpose: the fusion's
reference distribution and the alert thresholds, on the panel's validation months.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from src.utils import paths
from src.utils.reuse_contract import _check_environment, _model_hashes, runtime_environment

STATE_FILE = "candidate.joblib"
MANIFEST_FILE = "manifest.json"
SCORECARD_FILE = "validation_scorecard.json"
PROMOTIONS_FILE = "promotions.jsonl"
HISTORY_DIR = "history"
MODEL_FILES = {"iforest": os.path.basename(paths.IFOREST_MODEL), "vae": os.path.basename(paths.VAE_MODEL),
               "state": STATE_FILE}
CHAMPION_DIR = os.path.join(paths.ARTIFACTS_DIR, "champion")

#: Settings that belong to one execution, not to the approved model.
OPERATIONAL_FIELDS = frozenset({
    "data_path", "live_view", "console_ui", "skip_dependency_check", "auto_install_deps", "config_file",
    "cli_explicit", "config_sources", "tune", "reuse_trained", "champion_dir", "run_diagnostic_suite",
    "run_sensitivity_analysis", "run_default_check", "run_validation_study", "event_challengers", "labels_path",
    "labels_dir", "labels_as_of"})


class ChampionError(RuntimeError):
    """The champion cannot be promoted or used; the message says what to do."""


def champion_dir(synthetic: bool) -> str:
    """Synthetic champions live under ``_dev``: a rehearsal can never score the real panel."""
    return os.path.join(CHAMPION_DIR, paths.DEV_SEGMENT) if synthetic else CHAMPION_DIR


def frozen_config(config) -> dict:
    return {f.name: getattr(config, f.name) for f in dataclasses.fields(config)
            if f.name not in OPERATIONAL_FIELDS}


def _column_kinds(df: pd.DataFrame, columns) -> dict:
    return {str(c): "numeric" if pd.api.types.is_numeric_dtype(df[c]) else "text" for c in columns}


# --------------------------------------------------------------------------- #
# 1. The complete run leaves a candidate                                      #
# --------------------------------------------------------------------------- #
def save_candidate(model_dir: str, *, run_id: str, config, preprocessor, vae_input_scaler, feature_names,
                   df: pd.DataFrame, model_columns, key_columns, numeric_columns, train_mask, time_col: str,
                   synthetic: bool, extra_detectors: Mapping) -> str:
    """Write ``candidate.joblib`` next to the two detectors this run has just saved."""
    from src.evaluation.drift_monitor import summarise

    train = df.loc[np.asarray(train_mask, dtype=bool)]
    periods = pd.to_datetime(df[time_col])
    state = {
        "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic": bool(synthetic), "config": frozen_config(config), "preprocessor": preprocessor,
        "vae_input_scaler": vae_input_scaler, "feature_names": list(feature_names),
        "columns": _column_kinds(df, model_columns), "key_columns": list(map(str, key_columns)),
        "extra_detectors": dict(extra_detectors),
        "train_quantiles": summarise(train, list(numeric_columns)),
        "trained_through": str(pd.to_datetime(train[time_col]).max().date()),
        "panel_through": str(periods.max().date()),
        "detector_hashes": _model_hashes({k: os.path.join(model_dir, MODEL_FILES[k]) for k in ("iforest", "vae")}),
    }
    path = os.path.join(model_dir, STATE_FILE)
    joblib.dump(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


# --------------------------------------------------------------------------- #
# 2. A person promotes it                                                     #
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _load_candidate(candidate_dir: str) -> dict:
    path = os.path.join(candidate_dir, STATE_FILE)
    if not os.path.isfile(path):
        raise ChampionError(f"No hay modelo candidato en {candidate_dir!r}. Corra primero la suite completa: "
                            "python main.py")
    state = joblib.load(path)
    current = _model_hashes({k: os.path.join(candidate_dir, MODEL_FILES[k]) for k in ("iforest", "vae")})
    if current != state["detector_hashes"]:
        raise ChampionError("Los modelos guardados no son los de la corrida "
                            f"{state['run_id']} (cambió su huella SHA-256). Repita la suite completa.")
    return state


def _refuse_unsupported(config: Mapping) -> None:
    """These modes fit extra state that ``candidate.joblib`` does not carry yet."""
    blocked = [name for name, on in (
        ("stacking (--stack-iforest-into-vae)", config.get("stack_iforest_into_vae")),
        ("embeddings en el VAE (vae_categorical_representation)",
         config.get("vae_categorical_representation") != "onehot"),
        ("una segunda pasada (second_pass.py)", config.get("second_pass_spec"))) if on]
    if blocked:
        raise ChampionError(f"El modelo congelado todavía no admite {', '.join(blocked)}.")


def _check_scorecard(card: Mapping, state: Mapping, exception: Optional[str]) -> list:
    """The red controls being accepted. Raises when they lack a written reason."""
    if card.get("run_id") != state["run_id"]:
        raise ChampionError("El tablero de validación no corresponde a la corrida "
                            f"{state['run_id']}: un modelo sin sus controles no se aprueba. Repita python main.py.")
    red = [c["control"] for c in card.get("controls", []) if c.get("status") in ("rojo", "no medido")]
    if red and not (exception or "").strip():
        raise ChampionError("Controles en rojo o sin medir: " + "; ".join(red) + ". Corrija el modelo o documente la "
                            "excepción con --excepcion \"motivo\".")
    return red


def _archive(target: str) -> Optional[str]:
    """Move the current champion to ``history/<run_id>`` (that folder can be promoted again: rollback)."""
    manifest = _read_json(os.path.join(target, MANIFEST_FILE))
    if not manifest:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    destination = os.path.join(target, HISTORY_DIR, f"{manifest['run_id']}_{stamp}")
    os.makedirs(destination)
    for name in (*MODEL_FILES.values(), SCORECARD_FILE, MANIFEST_FILE):
        if os.path.isfile(os.path.join(target, name)):
            shutil.move(os.path.join(target, name), os.path.join(destination, name))
    return destination


def promote(candidate_dir: str, scorecard_path: str, *, approved_by: str, reason: str,
            exception: Optional[str] = None, target: Optional[str] = None) -> dict:
    """Copy the candidate to the champion folder and record who approved it and why."""
    approved_by, reason, exception = (str(v or "").strip() for v in (approved_by, reason, exception))
    if not (approved_by and reason):
        raise ChampionError("La promoción exige quién aprueba y por qué (--aprobado-por y --motivo).")
    state = _load_candidate(candidate_dir)
    _refuse_unsupported(state["config"])
    accepted = _check_scorecard(_read_json(scorecard_path), state, exception)
    target = target or champion_dir(state["synthetic"])
    staging = target + ".nuevo"
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    for name in MODEL_FILES.values():
        shutil.copy2(os.path.join(candidate_dir, name), staging)
    shutil.copy2(scorecard_path, os.path.join(staging, SCORECARD_FILE))
    manifest = {
        "run_id": state["run_id"], "synthetic": state["synthetic"], "trained_through": state["trained_through"],
        "panel_through": state["panel_through"], "approved_by": approved_by, "reason": reason,
        "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "red_controls_accepted": accepted, "exception": exception or None,
        "environment": runtime_environment(),
        "models": _model_hashes({k: os.path.join(staging, name) for k, name in MODEL_FILES.items()}),
    }
    with open(os.path.join(staging, MANIFEST_FILE), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    os.makedirs(target, exist_ok=True)
    archived = _archive(target)
    for name in os.listdir(staging):
        os.replace(os.path.join(staging, name), os.path.join(target, name))
    os.rmdir(staging)
    with open(os.path.join(target, PROMOTIONS_FILE), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**manifest, "previous": archived}, ensure_ascii=False) + "\n")
    return manifest


# --------------------------------------------------------------------------- #
# 3. Production loads it                                                      #
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class Champion:
    """A verified champion: every hash in the manifest was checked before unpickling."""

    directory: str
    manifest: dict
    state: dict

    def path(self, name: str) -> str:
        return os.path.join(self.directory, MODEL_FILES[name])

    @property
    def vae_input_scaler(self) -> Any:
        return self.state["vae_input_scaler"]

    def check_panel(self, df: pd.DataFrame, synthetic: bool) -> list:
        """Refuse a panel the model was not built for; return the columns it will ignore."""
        if bool(synthetic) != self.state["synthetic"]:
            raise ChampionError("El campeón se entrenó con datos "
                                f"{'sintéticos' if self.state['synthetic'] else 'reales'} y el panel es "
                                f"{'sintético' if synthetic else 'real'}: no se puntúa.")
        expected = self.state["columns"]
        missing = sorted(set(expected) - set(map(str, df.columns)))
        if missing:
            raise ChampionError(f"Faltan {len(missing)} columnas que el modelo usa: {missing}. Corrija la "
                                "extracción o entrene de nuevo con python main.py.")
        kinds = _column_kinds(df, expected)
        changed = sorted(c for c, kind in expected.items() if kinds[c] != kind)
        if changed:
            raise ChampionError(f"Cambió el tipo (número/texto) de: {changed}. Corrija la extracción.")
        return sorted(set(map(str, df.columns)) - set(expected) - set(self.state["key_columns"]))

    def transform(self, df: pd.DataFrame, schema) -> tuple:
        """``(X, keys, feature_names, preprocessor)`` with the frozen preprocessing; nothing is fitted."""
        from src.preprocessing.pipeline import _extract_keys

        preprocessor = self.state["preprocessor"]
        return preprocessor.transform(df), _extract_keys(df, schema), list(self.state["feature_names"]), preprocessor

    def age_months(self, latest) -> int:
        """Months of data the panel has gained since the one the model was approved on."""
        now, then = pd.Timestamp(latest), pd.Timestamp(self.state["panel_through"])
        return (now.year - then.year) * 12 + now.month - then.month


def load(directory: str) -> Champion:
    manifest = _read_json(os.path.join(directory, MANIFEST_FILE))
    if not manifest:
        raise ChampionError(f"No hay modelo aprobado en {directory!r}. Pasos: 1) python main.py; 2) python "
                            "produccion.py --promover --aprobado-por \"Nombre\" --motivo \"...\".")
    _check_environment(manifest)
    current = _model_hashes({k: os.path.join(directory, name) for k, name in MODEL_FILES.items()})
    changed = sorted(k for k in current if current[k] != manifest["models"].get(k))
    if changed:
        raise ChampionError(f"La huella SHA-256 no coincide con la aprobada en: {changed}. Restaure el campeón "
                            f"desde {os.path.join(directory, HISTORY_DIR)!r} o promueva de nuevo.")
    return Champion(directory, manifest, joblib.load(os.path.join(directory, STATE_FILE)))


def load_if_configured(config) -> Optional[Champion]:
    directory = getattr(config, "champion_dir", None)
    return load(directory) if directory else None


def apply_to_config(config, champion: Champion):
    """Give ``config`` the approved settings and switch off everything that trains or searches."""
    known = {f.name for f in dataclasses.fields(config)}
    unknown = sorted(set(champion.state["config"]) - known)
    if unknown:
        raise ChampionError(f"El código ya no tiene las opciones {unknown} con las que se aprobó el modelo. "
                            "Entrene y promueva de nuevo.")
    for name, value in champion.state["config"].items():
        setattr(config, name, value)
    config.champion_dir = champion.directory
    config.tune, config.reuse_trained = False, True
    config.run_diagnostic_suite = config.run_sensitivity_analysis = False
    config.run_default_check = config.run_validation_study = False
    config.event_challengers = "off"
    # Listed as explicit so configs/pipeline.yaml cannot override an approved setting.
    config.cli_explicit = tuple(sorted({*champion.state["config"], "run_diagnostic_suite", "event_challengers",
                                        "run_sensitivity_analysis", "run_default_check", "run_validation_study"}))
    return config
