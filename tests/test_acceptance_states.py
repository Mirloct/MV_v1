"""Counterfactual acceptance probes: holdout drift must not decide model acceptance.

Data sources / inputs: synthetic matrices and a deterministic diagnostic test double.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — unavailable/invalid health and test/OOT isolation.
"""
import numpy as np
import pytest

from src.evaluation.model_acceptance import measure_training_health, require_acceptable_health
from src.models.vae import collapse_verdict


class VarianceDiagnostic:
    def latent_diagnostics(self, matrix):
        active = int((matrix.var(axis=0) > 0.01).sum())
        return {"active_units": active, "inactive_units": 3 - active, "latent_dim": 3, "active_fraction": active / 3,
                "mean_kl": 1.0, "delta": 0.01}


def test_future_variation_cannot_rescue_a_collapsed_in_time_model():
    earlier = np.zeros((4, 3))
    later = np.arange(12).reshape(4, 3) * 1000
    matrix = np.vstack([earlier, later])
    model = VarianceDiagnostic()
    assert collapse_verdict(model.latent_diagnostics(matrix))["collapsed"] is False
    diagnostics = measure_training_health(model, matrix, np.array([True] * 4 + [False] * 4))
    assert diagnostics["active_units"] == 0
    assert diagnostics["acceptance_rows"] == 4
    assert diagnostics["cohort"] == "train_and_validation"
    with pytest.raises(RuntimeError, match="critical"):
        require_acceptable_health(collapse_verdict(diagnostics))


@pytest.mark.parametrize("mask", [[1, 0, 0], [True], [False, False, False]])
def test_health_mask_rejects_ambiguous_or_empty_cohorts(mask):
    with pytest.raises(ValueError, match="mask|in-time rows"):
        measure_training_health(VarianceDiagnostic(), np.zeros((3, 3)), mask)


@pytest.mark.parametrize("verdict", [{}, None, {"collapsed": "false", "severity": "ok"},
                                     {"collapsed": False, "severity": "unknown"}])
def test_unavailable_or_malformed_health_does_not_authorize_publication(verdict):
    with pytest.raises(RuntimeError, match="acceptance unavailable"):
        require_acceptable_health(verdict)


@pytest.mark.parametrize("result", [{}, {"latent_dim": 0},
                                    {"active_units": 3, "inactive_units": 0, "latent_dim": 3,
                                     "active_fraction": 1.0, "mean_kl": float("nan"), "delta": 0.01}])
def test_empty_or_nonfinite_measurement_is_not_a_healthy_verdict(result):
    class BrokenDiagnostic:
        def latent_diagnostics(self, matrix):
            return result

    with pytest.raises(ValueError, match="measurement"):
        measure_training_health(BrokenDiagnostic(), np.zeros((3, 3)), np.ones(3, dtype=bool))
