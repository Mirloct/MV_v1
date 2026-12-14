"""Stage A analyst dashboard: the P95 candidate union, without any agent, with review marks.

Data sources / inputs: the verified P95 package (cases.json + manifest.json from Phase 9a) and,
when present, ``review_memory.json`` from Phase 9a2.
Created: 2026-12-14
Last modified: 2026-12-14
Changelog: 2026-12-14 — first version (ADR-002): the dashboard no longer waits for the agent.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from src.evaluation.refit_stability import load_queue_stability
from src.evaluation.triage_results import read_strict_json, verified_package
from src.reporting.triaged_dashboard import _candidate_ids, render_from_package
from src.utils import paths
from src.utils.atomic_io import atomic_replace


def _max_percentile(case: dict) -> float:
    values = [d.get("percentile") for d in case["detectors"].values() if d.get("percentile") is not None]
    return max(values, default=-1.0)


def statistical_selection(cases: dict, review: dict | None) -> dict:
    """P95 union ordered by its highest detector percentile; hidden review cases left out."""
    marks = {str(c["entity_id"]): c for c in (review or {}).get("cases", [])}
    hidden = {key for key, mark in marks.items() if mark.get("review_hidden_in_dashboard")}
    ranked = sorted(cases["cases"], key=lambda c: (-_max_percentile(c), str(c["entity_id"])))
    return {"status": "statistical", "run_id": cases["run_id"],
            "ordered_entity_ids": [str(c["entity_id"]) for c in ranked if str(c["entity_id"]) not in hidden],
            **{f"{short}_candidate_ids": _candidate_ids(cases, name)
               for short, name in (("if", "iforest"), ("vae", "vae"), ("fusion", "fusion"))},
            "review_labels": {key: mark["review_label"] for key, mark in marks.items()
                              if mark.get("review_state") != "nuevo"}}


def build_statistical_dashboard(*, cases_path: str, review_path: str | None = None,
                                out_path: str | None = None, identity_columns=None) -> dict:
    """Write the analyst dashboard for this run's P95 union; returns its path and row counts."""
    cases = verified_package(cases_path)
    manifest = read_strict_json(Path(cases_path).parent / "manifest.json")
    review = (json.loads(Path(review_path).read_text(encoding="utf-8"))
              if review_path and Path(review_path).exists() else None)
    selection = statistical_selection(cases, review)
    destination = Path(out_path or paths.ANALYST_DASHBOARD_DEFAULT).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(suffix=".html", dir=destination.parent)
    os.close(handle)
    try:
        render_from_package(cases, manifest, selection, temporary, identity_columns, load_queue_stability(cases_path))
        atomic_replace(temporary, str(destination))
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"dashboard": str(destination), "shown": len(selection["ordered_entity_ids"]),
            "candidates": len(cases["cases"]), "population": int(manifest["oot_population_count"])}
