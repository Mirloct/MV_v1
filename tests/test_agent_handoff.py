"""Behavioral checks for non-blocking agent handoff artifacts.

Data sources / inputs: injected package/dashboard writers and synthetic paths.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — verify agent handoff failures do not abort later artifacts.
"""

from src.evaluation.agent_handoff import attempt_artifact


def test_agent_export_failure_is_returned_as_explicit_unavailable_status():
    downstream = []

    def failed_export():
        raise OSError("agent package disk unavailable")

    result = attempt_artifact("agent_package", failed_export)
    downstream.append("diagnostic_suite")
    downstream.append("report")

    assert result == {
        "name": "agent_package",
        "status": "unavailable",
        "value": None,
        "error_type": "OSError",
        "error": "agent package disk unavailable",
    }
    assert downstream == ["diagnostic_suite", "report"]


def test_successful_handoff_preserves_artifact_value():
    package = {"cases_json": "run/cases.json", "manifest": "run/manifest.json"}
    result = attempt_artifact("agent_package", lambda: package)

    assert result["status"] == "available"
    assert result["value"] is package
    assert result["error"] is None
    assert result["error_type"] is None
