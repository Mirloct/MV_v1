"""Block operational publication after a critical latent-health verdict.

Data sources / inputs: VAE latent-health diagnostic verdict.
Created: 2026-11-25
Last modified: 2026-11-29
Changelog: 2026-11-25 — separate a computed diagnostic from release acceptance.
2026-11-29 — in-time-only acceptance; unavailable health cannot authorize release.
"""

import numpy as np


def _validate_measurement(diagnostics: dict) -> None:
    fields = {"active_units", "inactive_units", "latent_dim", "active_fraction", "mean_kl", "delta"}
    if not isinstance(diagnostics, dict) or not fields.issubset(diagnostics):
        raise ValueError("latent health measurement is incomplete; repair diagnostics before acceptance")
    if not np.isfinite([diagnostics[key] for key in fields]).all():
        raise ValueError("latent health measurement is non-finite; repair diagnostics before acceptance")
    if diagnostics["latent_dim"] <= 0 or not 0 <= diagnostics["active_units"] <= diagnostics["latent_dim"]:
        raise ValueError("latent health dimensions are invalid; repair diagnostics before acceptance")


def measure_training_health(detector, matrix, in_time_mask) -> dict:
    """Hold test/OOT fixed outside the decision that accepts a fitted model."""
    mask = np.asarray(in_time_mask)
    if mask.dtype != bool or mask.shape != (matrix.shape[0],):
        raise ValueError("health acceptance requires an aligned boolean in-time mask")
    if int(mask.sum()) < 2:
        raise ValueError("health acceptance needs at least two in-time rows; repair the temporal split")
    diagnostics = detector.latent_diagnostics(matrix[mask])
    _validate_measurement(diagnostics)
    return {**diagnostics, "cohort": "train_and_validation", "acceptance_rows": int(mask.sum())}


def require_acceptable_health(verdict: dict) -> None:
    """Required acceptance cannot pass without a measured, interpretable verdict."""
    if not isinstance(verdict, dict) or type(verdict.get("collapsed")) is not bool:
        raise RuntimeError("Phase 7 model acceptance unavailable: no valid latent-health verdict. "
                           "Publication is blocked; inspect latent diagnostics and retry before release.")
    if verdict.get("severity") not in {"ok", "info", "warning", "critical"}:
        raise RuntimeError("Phase 7 model acceptance unavailable: invalid health severity; repair diagnostics and retry")
    if verdict["severity"] == "critical":
        raise RuntimeError(
            "Phase 7 model acceptance failed: critical VAE latent-collapse check. "
            "Official OOT publication is blocked. Inspect latent diagnostics and "
            "retrain with validated beta/latent capacity before publishing."
        )
