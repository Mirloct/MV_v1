"""Opt-in tabular foundation-model challengers for anomaly detection (criterion 13).

Why this module exists
----------------------
Prior-fitted networks (PFNs) are the 2025-2026 state of the art for zero-shot
tabular outlier detection: FoMo-0D (Shen et al., ICML 2025), TabPFN repurposed
for outlier detection ("TabPFN-OD") and OutFormer (Ding et al., ICML 2026,
arXiv:2602.03018), which reports average ADBench ranks of 4.02 (OutFormer),
4.74 (TabPFN-OD), 5.05 (kNN), 6.04 (LOF) and 8.46 (IForest). A skeptical
reviewer would ask whether the shipped forest leaves that gain on the table.
This module lets the benchmarks answer that, on this project's own splits,
**without** changing any default (project rule: no default switch before the
real-data run, ledger 9.8).

Backends
--------
``tabpfn_od``
    The TabPFN-OD scoring rule as described by Ding et al. 2026 (section 5):
    every feature in turn is the regression target, TabPFN predicts it in
    context from the other features of the reference rows, and the outlier
    score is the mean prediction error over features. Every feature is first
    centred and scaled by the reference rows' median and MAD (falling back to
    the standard deviation), so the score does not depend on units and a
    feature measured in large units does not dominate. The regressor is pluggable: the tests drive the same rule with a
    linear model on data whose answer is known by construction.
``outformer``
    Recorded as unavailable, with the reason: as of 2026-12-07 the public code
    (github.com/psorus/Outformer) has no inference entry point (``eval.py`` is
    empty) and no licence file, and the checkpoints are only on Hugging Face.

Offline and on premise
----------------------
Nothing here downloads anything. The TabPFN backend needs a local checkpoint
path; ``HF_HUB_OFFLINE`` and ``TABPFN_NO_BROWSER`` are set before the package
is imported, and no data leaves the process. Weights whose licence is
non-commercial (TabPFN 2.5 and later) are refused unless the caller opts in
explicitly, because the deployment is a bank's own use; TabPFN v2 weights are
Apache 2.0 with an attribution requirement ("Built with TabPFN").

Nothing in the pipeline imports this module; benchmarks and tests do.
"""
from __future__ import annotations

import importlib.util
import os
import re
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

__all__ = ["BACKENDS", "BackendStatus", "FeatureWisePredictionDetector", "probe_backend",
           "tabpfn_regressor_factory", "weights_licence"]

BACKENDS = ("tabpfn_od", "outformer")
OUTFORMER_REASON = ("OutFormer has no published inference entry point (eval.py is empty) and no "
                    "licence file in github.com/psorus/Outformer as of 2026-12-07; its checkpoints "
                    "are only on Hugging Face. Not wired: a licence and an inference API are needed first.")
_NONCOMMERCIAL = re.compile(r"v2\.5|v2\.6|v3", re.IGNORECASE)
_TABPFN_V2 = re.compile(r"tabpfn-v2-regressor", re.IGNORECASE)


@dataclass(frozen=True)
class BackendStatus:
    """Whether a challenger can run here, and why not when it cannot."""

    backend: str
    ready: bool
    reason: str
    licence: str = "unknown"
    model_path: Optional[str] = None

    def as_dict(self) -> dict:
        return {"backend": self.backend, "ready": self.ready, "reason": self.reason,
                "licence": self.licence, "model_path": self.model_path}


def weights_licence(model_path: str) -> str:
    """Licence class of a TabPFN checkpoint, from its file name (the package infers the version the same way)."""
    name = os.path.basename(model_path)
    if _NONCOMMERCIAL.search(name):
        return "non-commercial"
    if _TABPFN_V2.search(name):
        return "apache-2.0+attribution"
    return "unknown"


def _force_offline() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TABPFN_NO_BROWSER"] = "1"
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"


def _probe_tabpfn(model_path: Optional[str], allow_noncommercial: bool) -> BackendStatus:
    if importlib.util.find_spec("tabpfn") is None:
        return BackendStatus("tabpfn_od", False, "package 'tabpfn' is not installed (pip install tabpfn)")
    if not model_path or not os.path.isfile(model_path):
        return BackendStatus("tabpfn_od", False, f"no local checkpoint at {model_path!r}; this module never "
                             "downloads weights (set --tabpfn-model-path to a tabpfn-v2-regressor*.ckpt file)",
                             model_path=model_path)
    licence = weights_licence(model_path)
    if licence == "non-commercial" and not allow_noncommercial:
        return BackendStatus("tabpfn_od", False, "checkpoint licence is non-commercial; pass "
                             "allow_noncommercial=True only for research use", licence, model_path)
    if licence == "unknown":
        return BackendStatus("tabpfn_od", False, "cannot tell the checkpoint's licence from its file name; "
                             "keep the official file name", licence, model_path)
    return BackendStatus("tabpfn_od", True, "ready", licence, model_path)


def probe_backend(backend: str, model_path: Optional[str] = None,
                  allow_noncommercial: bool = False) -> BackendStatus:
    """Check, without any network access, whether ``backend`` can run in this environment."""
    if backend == "outformer":
        return BackendStatus("outformer", False, OUTFORMER_REASON)
    if backend == "tabpfn_od":
        return _probe_tabpfn(model_path, allow_noncommercial)
    raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")


def tabpfn_regressor_factory(model_path: str, random_state: int = 0, n_estimators: int = 4,
                             device: str = "cpu") -> Callable[[], object]:
    """A zero-argument constructor of an offline TabPFN regressor on a local checkpoint."""
    _force_offline()
    from tabpfn import TabPFNRegressor

    def make():
        return TabPFNRegressor(model_path=model_path, n_estimators=n_estimators, device=device,
                               random_state=random_state, ignore_pretraining_limits=True)
    return make


def _robust_scale(column: np.ndarray) -> float:
    mad = 1.4826 * float(np.median(np.abs(column - np.median(column))))
    if mad > 0:
        return mad
    sd = float(np.std(column))
    return sd if sd > 0 else 1.0


class FeatureWisePredictionDetector:
    """Outlier score = mean squared, robustly scaled error of predicting each feature from the others.

    Parameters
    ----------
    regressor_factory : callable returning an unfitted regressor with ``fit``/``predict``.
    max_context : reference rows kept as the in-context set (PFNs scale quadratically in rows).
    max_targets : features used as targets; a seeded random subset when there are more.
    """

    def __init__(self, regressor_factory: Callable[[], object], max_context: int = 1000,
                 max_targets: int = 20, random_state: int = 0):
        if max_context < 10 or max_targets < 1:
            raise ValueError("max_context must be >= 10 and max_targets >= 1")
        self.regressor_factory = regressor_factory
        self.max_context, self.max_targets, self.random_state = max_context, max_targets, random_state
        self.models_: list = []

    def _check(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] < 2:
            raise ValueError(f"need a 2-D matrix with at least 2 features, got shape {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("non-finite values in X; impute before scoring")
        return X

    def fit(self, X) -> "FeatureWisePredictionDetector":
        X = self._check(X)
        rng = np.random.default_rng(self.random_state)
        rows = np.arange(len(X)) if len(X) <= self.max_context else \
            np.sort(rng.choice(len(X), self.max_context, replace=False))
        p = X.shape[1]
        self.center_ = np.median(X[rows], axis=0)
        self.scale_ = np.array([_robust_scale(X[rows, j]) for j in range(p)])
        C = (X[rows] - self.center_) / self.scale_
        targets = np.arange(p) if p <= self.max_targets else np.sort(rng.choice(p, self.max_targets, replace=False))
        self.n_features_, self.context_rows_, self.targets_ = p, rows, targets
        self.models_ = []
        for j in targets:
            others = np.delete(np.arange(p), j)
            model = self.regressor_factory()
            model.fit(C[:, others], C[:, j])
            self.models_.append((int(j), others, model))
        return self

    def score_samples(self, X) -> np.ndarray:
        """Higher = more anomalous (the repo's convention for every detector)."""
        if not self.models_:
            raise RuntimeError("call fit before score_samples")
        X = self._check(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"fitted on {self.n_features_} features, got {X.shape[1]}")
        Z = (X - self.center_) / self.scale_
        total = np.zeros(len(X))
        for j, others, model in self.models_:
            total += (Z[:, j] - np.asarray(model.predict(Z[:, others]), dtype=float)) ** 2
        return total / len(self.models_)
