"""Bind canonical analyst publication to the current model run, not event logs.

Data sources / inputs: artifacts/reports/agent_triage/active_run.json and cases.json.
Created: 2026-11-29
Last modified: 2026-11-30
Changelog: 2026-11-29 — atomic current-run ownership, explicit historical replay.
2026-11-30 — record unavailable agent packages without blocking independent reports.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src.evaluation.triage_results import read_strict_json
from src.utils import paths
from src.utils.atomic_io import atomic_replace


class StalePublicationError(ValueError):
    """A known different/currently preparing run must not be disturbed by this request."""


def _state_path() -> Path:
    return Path(paths.REPORTS_DIR).resolve() / "agent_triage" / "active_run.json"


def _write_state(value: dict) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".active-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False, sort_keys=True)
        atomic_replace(temporary, str(path))
    finally:
        Path(temporary).unlink(missing_ok=True)


def begin_publication_run(run_id: str) -> None:
    """Called under the pipeline lock before data/model work; old packages lose ownership."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", run_id):
        raise ValueError("active run_id must be a safe nonempty component")
    _write_state({"schema_version": 1, "run_id": run_id, "status": "preparing",
                  "started_at": datetime.now(timezone.utc).isoformat(), "cases_path": None})


def _active_state() -> dict:
    try:
        state = read_strict_json(_state_path())
    except (OSError, ValueError) as error:
        raise ValueError("No valid active run registered; execute main.py or use a separate --out for historical replay") from error
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        raise ValueError("active run registry is invalid; execute main.py to rebuild it")
    if state.get("status") not in {"preparing", "awaiting_agent", "package_unavailable"}:
        raise ValueError("active run registry has unknown status; execute main.py to rebuild it")
    if not isinstance(state.get("run_id"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", state["run_id"]):
        raise ValueError("active run registry has invalid identity; execute main.py to rebuild it")
    return state


def register_agent_package(cases_path: str) -> None:
    """Finish run preparation; require the same owner and a readable versioned package."""
    state = _active_state()
    envelope = read_strict_json(cases_path)
    if envelope.get("run_id") != state.get("run_id"):
        raise ValueError("package does not belong to the active run; preserve the current run")
    _write_state({**state, "status": "awaiting_agent", "cases_path": str(Path(cases_path).resolve())})


def register_agent_package_unavailable() -> None:
    """Close successful ML/report work while keeping analyst publication disabled."""
    state = _active_state()
    _write_state({**state, "status": "package_unavailable", "cases_path": None})


def require_current_package(cases_path: str, destination: Path) -> str | None:
    """Guard only canonical publication; explicit isolated outputs support historical replay."""
    if destination.resolve() != Path(paths.ANALYST_DASHBOARD_DEFAULT).resolve():
        return
    state = _active_state()
    if state["status"] == "package_unavailable":
        raise StalePublicationError(
            "active run agent package is unavailable; inspect Phase 9a and rerun main.py"
        )
    if state["status"] != "awaiting_agent":
        raise StalePublicationError("active run is still preparing; wait for main.py to finish its agent package")
    if state.get("cases_path") != str(Path(cases_path).resolve()):
        raise StalePublicationError("package is not the current active run; use separate --out for historical replay")
    return state["run_id"]
