"""Per-case refit stability of the shipped P95 queue, its sidecar and the dashboard cell.

Hand-built refit scores with known queue membership; the package and the
dashboard are the real ones (export_agent_package, build_triaged_dashboard).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.refit_stability import (SIDECAR_SUFFIX, load_queue_stability, queue_inclusion_by_case,
                                            write_queue_stability)
from src.evaluation.triage_results import verified_package
from src.reporting.case_stability_view import stability_view
from src.reporting.triaged_dashboard import build_triaged_dashboard
from tests.test_triaged_dashboard import flow  # noqa: F401  (pytest fixture)


def _unstable_runs():
    """100 entities, one row each, scores rising with the id: the P95 queue is the top 5
    (95..99). Refit 0 keeps PERSON_095 there; refits 1-2 push it to 0, so it is queued 1/3."""
    runs = np.tile(np.arange(100, dtype=float), (3, 1))
    runs[1:, 95] = 0.0
    return runs


def test_inclusion_uses_the_queue_rule_entity_max_and_ties():
    # 40 rows, entities e0..e19 with two rows each (rows i and i+20). P95 of 20 entity
    # maxima keeps the top one (np.percentile linear: 19*0.95 = 18.05 -> between 18th and 19th).
    ents = [f"e{i}" for i in range(20)] * 2
    runs = np.tile(np.r_[np.arange(20.0), np.zeros(20)], (3, 1))
    runs[:, 25] = 50.0             # e5's *second* row tops every refit -> entity max must see it
    runs[1, 26] = 50.0             # refit 1: e6 ties e5 at the top -> both queued (ties included)
    frame = queue_inclusion_by_case(runs, ents, ["e5", "e6", "e19"], "iforest").set_index("entity")
    assert frame.loc["e5", "refits_in_top_k"] == 3 and frame.loc["e5", "stability_flag"] == "stable"
    assert frame.loc["e6", "refits_in_top_k"] == 1 and frame.loc["e6", "stability_flag"] == "unstable"
    assert frame.loc["e19", "refits_in_top_k"] == 0
    # Wilson 95% for 1/3 (hand value): [0.0615, 0.7923].
    assert frame.loc["e6", "ci_low"] == pytest.approx(0.0615, abs=1e-3)
    assert frame.loc["e6", "ci_high"] == pytest.approx(0.7923, abs=1e-3)


def _flow_sidecar(flow, runs):  # noqa: F811
    package = Path(flow["cases_path"]).parent
    ids = [f"PERSON_{i:03d}" for i in range(100)]
    block = {"status": "EXECUTED", "seeds": [1, 2, 3], "score_runs": runs}
    return write_queue_stability({"iforest": block, "vae": dict(block)}, ids, str(package))


def test_sidecar_sits_beside_the_sealed_package_and_binds_to_its_manifest(flow):  # noqa: F811
    package = Path(flow["cases_path"]).parent
    before = {p.name: p.read_bytes() for p in package.rglob("*") if p.is_file()}
    out = _flow_sidecar(flow, _unstable_runs())
    assert Path(out["path"]) == Path(str(package) + SIDECAR_SUFFIX) and not Path(out["path"]).is_relative_to(package)
    assert {p.name: p.read_bytes() for p in package.rglob("*") if p.is_file()} == before
    verified_package(flow["cases_path"])                     # the seal still verifies
    loaded = load_queue_stability(flow["cases_path"])
    assert loaded["status"] == "measured"
    assert loaded["cases"]["PERSON_095"]["iforest"]["refits_in_top_k"] == 1
    # A sidecar written for another package is refused, not shown.
    data = json.loads(Path(out["path"]).read_text(encoding="utf-8"))
    Path(out["path"]).write_text(json.dumps({**data, "manifest_sha256": "0" * 64}), encoding="utf-8")
    assert load_queue_stability(flow["cases_path"])["status"] == "unavailable"


def test_dashboard_shows_the_flag_per_case_and_says_when_it_was_not_measured(flow):  # noqa: F811
    build_triaged_dashboard(**flow)
    page = Path(flow["out_path"]).read_text(encoding="utf-8")
    assert ">Estabilidad</th>" in page and "No medida" in page
    # PERSON_095 is in 1 of 3 refit queues: the only published case is unstable.
    _flow_sidecar(flow, _unstable_runs())
    build_triaged_dashboard(**flow)
    page = Path(flow["out_path"]).read_text(encoding="utf-8")
    assert "Inestable" in page and "IF 1/3 · VAE 1/3" in page


def test_fusion_only_case_is_never_called_stable():
    measured = {"status": "measured", "cases": {"a": {"iforest": {"refits_in_top_k": 3, "refits": 3,
                                                                  "ci_low": 0.44, "ci_high": 1.0,
                                                                  "stability_flag": "stable"}}}}
    assert stability_view(measured, "a", ["fusion"])[1]["label"] == "No medida"
    assert stability_view(measured, "a", ["iforest"])[1]["label"] == "Estable"
    assert stability_view(measured, "a", ["iforest", "vae"])[1]["label"] == "Estable"   # vae not measured
    assert stability_view(None, "a", ["iforest"]) == ("", None)


class _StubDetector:
    """Deterministic 'detector': scores are a seeded permutation, so refits disagree by design."""

    def __init__(self, random_state, **_):
        self.seed = random_state

    def fit(self, x, **_):
        return self

    def score_samples(self, x):
        return np.random.default_rng(self.seed).permutation(len(x)).astype(float)


def test_suite_refits_return_the_raw_scores_behind_their_top_k_rows():
    from src.evaluation.ifvae_diagnostic import _seeded_refit_stability

    x = np.zeros((30, 2))
    result = _seeded_refit_stability(_StubDetector, _StubDetector(0), (), x, x, (11, 22, 33), k=5)
    runs = np.asarray(result["score_runs"])
    assert runs.shape == (3, 30)
    assert [sorted(np.argsort(-r, kind="stable")[:5].tolist()) for r in runs] == result["top_k_rows"]


def test_pipeline_hook_writes_the_sidecar_for_this_runs_package(flow):  # noqa: F811
    import pandas as pd

    import main
    from src.data.loader import PanelSchema

    ids = [f"PERSON_{i:03d}" for i in range(100)]
    keys = pd.DataFrame({"id": ids, "month": ["2026-11"] * 100})
    block = {"status": "EXECUTED", "seeds": [1, 2, 3], "score_runs": _unstable_runs()}
    package = str(Path(flow["cases_path"]).parent)
    out = main._write_queue_stability({"iforest": block}, keys, PanelSchema("month", "id", None),
                                      np.ones(100, bool), {"value": {"package_dir": package}})
    assert out["measured_detectors"] == {"iforest": True, "vae": False}
    assert load_queue_stability(flow["cases_path"])["cases"]["PERSON_095"]["iforest"]["refits_in_top_k"] == 1
    assert main._write_queue_stability({}, keys, None, None, {"status": "unavailable"}) is None
