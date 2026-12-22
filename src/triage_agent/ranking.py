"""Rank cases without an approved set of weights: SMAA-2 rank acceptability.

Inputs: a cases x experts matrix in [0, 1], larger = look earlier.
Created: 2026-12-22

The investigator has approved which dimensions matter but not how much each one weighs. Instead of inventing
weights, every weighting is tried (uniform draws on the simplex) and the output says how the case fares across
them (Lahdelma & Salminen 2001, SMAA-2, Operations Research 49(3)). A case that enters the capacity under 95%
of the weightings is a robust choice; one at 40% depends on a preference nobody has stated yet.
"""
from __future__ import annotations

import numpy as np

DRAWS = 4000


def weightings(n_experts: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.ones(n_experts), size=draws)


def _ranks(scores: np.ndarray) -> np.ndarray:
    """Competition ranks per column (1 = highest); ties share the best rank."""
    out = np.empty(scores.shape, dtype=np.int64)
    for j in range(scores.shape[1]):
        column = np.round(scores[:, j], 12)  # float noise must not break a genuine tie
        out[:, j] = len(column) - np.searchsorted(np.sort(column), column, side="right") + 1
    return out


def acceptability(matrix: np.ndarray, capacity: int | None, seed: int, draws: int = DRAWS) -> dict:
    """Per case: mean rank, its 5-95% range, and the share of weightings that place it within ``capacity``."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("the ranking needs a complete finite matrix; abstain on cases with missing evidence first")
    if not len(matrix):
        empty = np.empty(0)
        return {"mean_rank": empty, "rank_low": empty, "rank_high": empty, "acceptability": empty}
    ranks = _ranks(matrix @ weightings(matrix.shape[1], draws, seed).T)
    low, high = np.percentile(ranks, [5, 95], axis=1, method="nearest")
    inside = (ranks <= capacity).mean(axis=1) if capacity else np.full(len(matrix), np.nan)
    return {"mean_rank": ranks.mean(axis=1), "rank_low": low, "rank_high": high, "acceptability": inside}
