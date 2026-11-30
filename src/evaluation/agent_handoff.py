"""Capture agent-handoff artifact failures without stopping independent outputs.

Data sources / inputs: injected local artifact writers used by main.py Phase 9a/9b.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — explicit available/unavailable result for non-blocking handoff.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.utils import observability


def attempt_artifact(name: str, writer: Callable[[], Any]) -> dict:
    """Run one handoff writer and return evidence instead of propagating failure."""
    try:
        value = writer()
    except Exception as error:  # noqa: BLE001 - caller records the explicit degraded state
        return {
            "name": name,
            "status": "unavailable",
            "value": None,
            "error_type": type(error).__name__,
            "error": str(error),
        }
    return {
        "name": name,
        "status": "available",
        "value": value,
        "error_type": None,
        "error": None,
    }


def attempt_and_record(
    *, name: str, writer: Callable[[], Any], logger, definition: str,
    expected: str, failure_action: str, evidence: str, continuation: str,
) -> dict:
    """Capture one artifact, log degradation and persist a health check."""
    result = attempt_artifact(name, writer)
    if result["status"] == "unavailable":
        logger.error(
            "%s unavailable (%s: %s). %s",
            name, result["error_type"], result["error"], continuation,
        )
    observability.check(
        name=f"artifact.{name}_written", category="artifact",
        definition=definition, expected=expected, severity="warning",
        passed=result["status"] == "available", observed=result,
        failure_action=failure_action, evidence=evidence,
    )
    return result


def result_path(result: dict, key: str, fallback: str) -> str:
    """Read a path from a successful artifact result or return explicit fallback text."""
    return (result.get("value") or {}).get(key, fallback)


def analyst_queue_status(agent_result: dict) -> str:
    """Map evidence availability to the report/dashboard state vocabulary."""
    return {
        "available": "pending_agent",
        "unavailable": "package_unavailable",
    }[agent_result["status"]]


def register_current_agent_state(package: dict | None) -> None:
    """Record package availability only after all independent outputs finish."""
    from src.reporting.publication_state import (
        register_agent_package,
        register_agent_package_unavailable,
    )

    if package is None:
        register_agent_package_unavailable()
        return
    register_agent_package(package["cases_json"])
