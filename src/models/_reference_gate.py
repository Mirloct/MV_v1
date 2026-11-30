"""Must beat the default" gate for a tuned detector (review R-04).

Label-free tuning objectives (ELBO, reconstruction quantiles) barely beat
random model selection on average (Ma, Zhao & Akoglu 2023), so a tuned
configuration is deployed only when its gain over the project default is
larger than ``margin_se`` paired standard errors of that gain on the same
held-out rows. Otherwise the default is kept: a tuned model that cannot be
told apart from the default is not a finding. The Isolation Forest tuner
applies the same rule with seed replicates (``iforest._select_trial``).

Two paired-SE estimators, both on the SAME held-out rows for both models:

* ``paired_unit_gain`` -- units whose objective is a mean (ELBO per batch):
  SE = sd(differences) / sqrt(n_units).
* ``paired_bootstrap_gain`` -- objectives that are not a mean of per-row
  values (PR-AUC, median): SE = sd of the statistic's difference over
  row-bootstrap resamples drawn identically for both models.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def paired_unit_gain(tuned: np.ndarray, reference: np.ndarray, sign: float) -> dict:
    """Mean and SE of ``sign * (tuned - reference)`` over paired units (positive = tuned better)."""
    d = sign * (np.asarray(tuned, float) - np.asarray(reference, float))
    n = d.size
    se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"gain": float(np.mean(d)) if n else float("nan"), "se": se, "n_units": int(n),
            "estimator": "paired units"}


def paired_bootstrap_gain(stat: Callable[[np.ndarray, Optional[np.ndarray]], float],
                          tuned: np.ndarray, reference: np.ndarray, sign: float,
                          y: Optional[np.ndarray] = None, n_boot: int = 200, seed: int = 0) -> dict:
    """Point gain and bootstrap SE of ``sign * (stat(tuned) - stat(reference))``."""
    tuned, reference = np.asarray(tuned, float), np.asarray(reference, float)
    n = tuned.size
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(int(n_boot)):
        i = rng.integers(0, n, n)
        yi = None if y is None else y[i]
        try:
            boots.append(sign * (stat(tuned[i], yi) - stat(reference[i], yi)))
        except ValueError:  # e.g. a resample with one class only
            continue
    se = float(np.std(boots, ddof=1)) if len(boots) > 1 else float("nan")
    return {"gain": float(sign * (stat(tuned, y) - stat(reference, y))), "se": se,
            "n_units": int(n), "n_boot": len(boots), "estimator": "paired row bootstrap"}


def beats_reference(gain: dict, margin_se: float) -> bool:
    """True only when the gain exceeds ``margin_se`` SEs; an undefined SE never passes."""
    return bool(np.isfinite(gain["se"]) and gain["gain"] > margin_se * gain["se"])
