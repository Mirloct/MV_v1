"""Validate preprocessing identity and model integrity before trained reuse.

Data sources / inputs: in-time preprocessed matrix, ordered features, fitted
preprocessor and local detector files; writes a versioned SHA-256 manifest.
Created: 2026-11-25
Last modified: 2026-11-30
Changelog: 2026-11-25 — added atomic manifests and fail-closed reuse validation.
2026-11-30 — manifests also record per-component fingerprints and library
versions, so a refused reuse names what changed; a scikit-learn version change
is refused (pickles are not portable across versions). Older manifests without
these fields still validate exactly as before.
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
from collections.abc import Mapping, Sequence
from importlib import metadata
from os import PathLike, fsync
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib

from src.utils.atomic_io import atomic_replace

__all__ = [
    "input_fingerprint", "save_contract", "validate_contract",
    "validate_if_reusing", "save_if_training", "iforest_parameters",
    "InputFingerprint", "runtime_environment",
]

logger = logging.getLogger(__name__)

_RETRAIN = "Retrain the models and save a new reuse contract before reuse."
_VERSION = 1


def iforest_parameters(detector) -> dict:
    return {
        name: getattr(detector, name)
        for name in ("n_estimators", "max_samples", "max_features", "contamination", "bootstrap")
    }


# Libraries whose version is recorded. A change in a REFUSING one makes reuse
# fail: scikit-learn documents that pickled estimators are not supported across
# versions (https://scikit-learn.org/stable/model_persistence.html). The others
# are logged; a change that alters the matrix is caught by the fingerprint.
_TRACKED_LIBRARIES = ("numpy", "pandas", "scikit-learn", "torch", "joblib")
_REFUSING_LIBRARIES = ("scikit-learn",)


class InputFingerprint(str):
    """The combined digest (unchanged since v1) plus one digest per component.

    It is a ``str`` so every existing caller and manifest keeps working; the
    ``components`` let a refused reuse say *which* input changed.
    """

    components: dict[str, str]

    def __new__(cls, combined: str, components: Mapping[str, str]):
        obj = super().__new__(cls, combined)
        obj.components = dict(components)
        return obj


def input_fingerprint(X, feature_names: Sequence[str], preprocessor=None) -> InputFingerprint:
    names = tuple(feature_names)
    if len(X.shape) != 2 or X.shape[1] != len(names):
        raise ValueError("Reuse input matrix width must match ordered feature names. " + _RETRAIN)
    components = {
        "matrix": joblib.hash(X),
        "feature_names": joblib.hash(names),
        "preprocessor_and_config": joblib.hash(preprocessor),
    }
    return InputFingerprint(joblib.hash((X, names, preprocessor)), components)


def runtime_environment() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in _TRACKED_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _changed_components(manifest: Mapping, fingerprint: str) -> str:
    saved = manifest.get("components")
    current = getattr(fingerprint, "components", None)
    if not isinstance(saved, Mapping) or not current:
        return "unknown (manifest written before component tracking)"
    changed = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
    return ", ".join(changed) or "none individually (component set differs)"


def _check_environment(manifest: Mapping) -> None:
    saved = manifest.get("environment")
    if not isinstance(saved, Mapping):
        logger.warning("Reuse contract predates library-version tracking; versions cannot be "
                       "compared. Retrain once to record them.")
        return
    current = runtime_environment()
    drift = {k: (saved.get(k), current.get(k)) for k in current if saved.get(k) != current.get(k)}
    refused = {k: v for k, v in drift.items() if k in _REFUSING_LIBRARIES}
    if refused:
        detail = "; ".join(f"{k} {old} -> {new}" for k, (old, new) in sorted(refused.items()))
        raise ValueError(f"Reuse refused: library version changed since training ({detail}). "
                         "Pickled models are not portable across these versions. " + _RETRAIN)
    if drift:
        logger.warning("Reuse: library versions differ from training (%s); the input "
                       "fingerprint still matched.",
                       "; ".join(f"{k} {old} -> {new}" for k, (old, new) in sorted(drift.items())))


def _check_fingerprint(fingerprint: str) -> None:
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise ValueError("Reuse input fingerprint must be a non-empty string. " + _RETRAIN)


def _model_hashes(model_paths: Mapping[str, str | PathLike]) -> dict[str, str]:
    if not isinstance(model_paths, Mapping) or not model_paths:
        raise ValueError("Reuse model_paths must be a non-empty mapping of model names to files. " + _RETRAIN)
    hashes = {}
    for name, path in model_paths.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Reuse model names must be non-empty strings. " + _RETRAIN)
        digest = hashlib.sha256()
        try:
            with open(path, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(f"Reuse model {name!r} cannot be read at {path!r}. " + _RETRAIN) from exc
        hashes[name] = digest.hexdigest()
    return hashes


def save_contract(
    path: str | PathLike, fingerprint: str, model_paths: Mapping[str, str | PathLike],
) -> None:
    _check_fingerprint(fingerprint)
    manifest = {"version": _VERSION, "fingerprint": str(fingerprint), "models": _model_hashes(model_paths),
                "environment": runtime_environment()}
    if getattr(fingerprint, "components", None):
        manifest["components"] = dict(fingerprint.components)
    destination = Path(path)
    temporary = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                prefix=f".{destination.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(manifest, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            fsync(stream.fileno())
        atomic_replace(str(temporary), str(destination))
    except OSError as exc:
        raise ValueError(f"Reuse contract could not be saved at {destination}. " + _RETRAIN) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_contract(
    path: str | PathLike, fingerprint: str, model_paths: Mapping[str, str | PathLike],
) -> None:
    _check_fingerprint(fingerprint)
    try:
        with open(path, encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Reuse contract is missing or unreadable at {path!r}. " + _RETRAIN) from exc
    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int:
        raise ValueError("Reuse contract format/version is invalid. " + _RETRAIN)
    if manifest["version"] != _VERSION:
        raise ValueError("Reuse contract format/version is invalid. " + _RETRAIN)
    # Library versions first: an upgrade usually changes the fingerprint too, and
    # the version is the root cause the user needs to see.
    _check_environment(manifest)
    if manifest.get("fingerprint") != fingerprint:
        raise ValueError("Reuse input fingerprint changed (matrix, ordered features or fitted preprocessor). "
                         f"Changed component(s): {_changed_components(manifest, fingerprint)}. " + _RETRAIN)
    if manifest.get("models") != _model_hashes(model_paths):
        raise ValueError("Reuse model SHA-256 hashes or model names changed. " + _RETRAIN)


def validate_if_reusing(enabled, path, fingerprint, models) -> None:
    if enabled:
        validate_contract(path, fingerprint, models)


def save_if_training(reuse, path, fingerprint, models) -> None:
    if reuse:
        return
    save_contract(path, fingerprint, models)
