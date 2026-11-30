"""Validate investigative agent decisions; publication is a separate gated step.

Inputs: local P95 cases, external JSON decisions, versioned policy and schema.
Created: 2026-11-29
Last modified: 2026-11-30
Changelog: 2026-11-29 — strict parsing, exact coverage and evidence references.
2026-11-30 — require the versioned instruction bundle in every agent package.
2026-11-30 — approved review policies must carry a verified, non-draft field dictionary.
"""
from __future__ import annotations

import json
import math
import hashlib
from datetime import datetime
from pathlib import Path

from jsonschema import Draft202012Validator


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON property {key!r}; regenerate the response")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant {value}; use null for missing evidence")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number overflows finite precision; correct its source encoding")
    return number


def read_strict_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=_unique_object, parse_constant=_reject_constant,
                      parse_float=_finite_float)


def _verify_file(root: Path, name: str, record: dict) -> None:
    source = (root / name).resolve()
    if not source.is_relative_to(root):
        raise ValueError("manifest path escapes package; restore the authorized manifest")
    content = source.read_bytes()
    if len(content) != record["bytes"] or hashlib.sha256(content).hexdigest() != record["sha256"]:
        raise ValueError(f"package integrity mismatch for {name!r}; restore the frozen package")


def _required_files(manifest: dict) -> set:
    size = manifest["batch_size"]
    if type(size) is not int or not 1 <= size <= 25:
        raise ValueError("manifest batch_size must be an integer in [1,25]")
    batches = manifest["batches"]
    expected_count = (manifest["case_count"] + size - 1) // size
    if len(batches) != expected_count or len(set(batches)) != expected_count or manifest["batch_count"] != expected_count:
        raise ValueError("manifest batch coverage/count mismatch; restore the original package")
    if manifest.get("instructions") != "instructions.json":
        raise ValueError("manifest instruction bundle is missing; restore the original package")
    return {"cases.json", "schema.json", "cases.jsonl", "instructions.json", *batches}


def verified_package(cases_path: str | Path) -> dict:
    """Verify local package contents before accepting an external response."""
    path = Path(cases_path).resolve()
    if path.name != "cases.json":
        raise ValueError("use the consolidated cases.json beside its original manifest")
    root = path.parent
    manifest = read_strict_json(root / "manifest.json")
    if not _required_files(manifest).issubset(manifest["files"]):
        raise ValueError("manifest omits required package files; restore the original manifest")
    for name, record in manifest["files"].items():
        _verify_file(root, name, record)
    cases = read_strict_json(path)
    Draft202012Validator(read_strict_json(root / "schema.json")).validate(cases)
    actual_ids = [case["case_id"] for case in cases["cases"]]
    if (cases["run_id"], len(actual_ids), actual_ids) != (
        manifest["run_id"], manifest["case_count"], manifest["ordered_case_ids"]
    ):
        raise ValueError("manifest run/count/ordered IDs mismatch; restore the frozen package")
    return cases


def _resolve_pointer(case: dict, pointer: str):
    if not pointer.startswith("/"):
        raise ValueError(f"evidence path {pointer!r} must be a case-relative JSON Pointer")
    current = case
    for part in pointer[1:].split("/"):
        if "~" in part.replace("~1", "").replace("~0", ""):
            raise ValueError("invalid JSON Pointer escape")
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list) and (not key.isascii() or not key.isdecimal() or (len(key) > 1 and key[0] == "0")):
            raise ValueError("JSON Pointer array index must be canonical and nonnegative")
        current = current[int(key)] if isinstance(current, list) else current[key]
    return current


def _evidence(decision: dict, case: dict) -> None:
    if (decision["priority"] != "needs_review" or decision["selected_for_review"]) and not decision["evidence_paths"]:
        raise ValueError("non-abstaining decisions require evidence; regenerate or abstain")
    for pointer in decision["evidence_paths"]:
        try:
            value = _resolve_pointer(case, pointer)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"unknown evidence pointer {pointer!r}; regenerate the response") from error
        if value is None:
            raise ValueError(f"null evidence at {pointer!r}; missing evidence is not a finding")


def _approved_policy(policy: dict) -> None:
    if not all(isinstance(policy.get(key), str) and policy[key].strip()
               for key in ("approved_by", "approved_at", "decision_cutoff")):
        raise ValueError("approved policy requires approver, approval timestamp and decision cutoff")
    for key in ("approved_at", "decision_cutoff"):
        try:
            stamp = datetime.fromisoformat(policy[key])
        except ValueError as error:
            raise ValueError(f"policy {key} must be an ISO-8601 timestamp with timezone") from error
        if stamp.tzinfo is None:
            raise ValueError(f"policy {key} requires an explicit timezone")


def _verified_dictionary(policy: dict) -> None:
    """Operational review needs the approved field dictionary the agent reasoned with."""
    dictionary = policy.get("variable_dictionary")
    version = dictionary.get("dictionary_version") if isinstance(dictionary, dict) else None
    if not (isinstance(dictionary, dict) and dictionary.get("verified_complete") is True
            and isinstance(version, str) and version.strip()
            and not version.strip().upper().startswith("DRAFT")):
        raise ValueError("approved review policy requires variable_dictionary.verified_complete=true "
                         "and a non-draft dictionary_version; attach the approved dictionary")


def _policy_gate(policy: dict, decisions: list) -> None:
    if policy.get("mode") not in {"shadow", "review"} or policy.get("status") not in {"draft", "approved"}:
        raise ValueError("policy requires explicit shadow/review mode and draft/approved status")
    if policy["status"] == "approved":
        _approved_policy(policy)
        if policy["mode"] == "review":
            _verified_dictionary(policy)
        return
    _draft_policy(policy, decisions)


def _draft_policy(policy: dict, decisions: list) -> None:
    if policy["mode"] != "shadow":
        raise ValueError("draft policy cannot select operational cases; retain shadow mode")
    for decision in decisions:
        if decision["priority"] != "needs_review" or "policy_incomplete" not in decision["reason_codes"]:
            raise ValueError("draft policy requires needs_review and policy_incomplete; complete the approved policy before ranking")
        if decision["proposed_action"] != "request_information":
            raise ValueError("draft policy requires request_information; actions cannot be invented")
        if decision["selected_for_review"]:
            raise ValueError("draft policy cannot select operational cases; retain shadow mode")


def validate_decisions(*, cases: dict, response: dict, policy: dict, schema: dict) -> dict:
    """Validate complete results and authorized mode; never approve business conclusions."""
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(response)
    if response["run_id"] != cases["run_id"]:
        raise ValueError("run_id mismatch; use the response for this exact exported run")
    if response["policy_version"] != policy["policy_version"]:
        raise ValueError("policy_version mismatch; replay with the frozen policy")
    _policy_gate(policy, response["decisions"])
    expected = {case["case_id"]: case for case in cases["cases"]}
    if len(expected) != len(cases["cases"]):
        raise ValueError("duplicate input case IDs; restore the original package")
    supplied = [decision["case_id"] for decision in response["decisions"]]
    if len(set(supplied)) != len(supplied) or set(supplied) != set(expected):
        raise ValueError("case coverage mismatch (missing, duplicate or foreign IDs); replay incomplete batches")
    for decision in response["decisions"]:
        if not decision["justification"].strip():
            raise ValueError("each agent decision requires a nonblank justification")
        _evidence(decision, expected[decision["case_id"]])
    return {"status": "validated_" + policy["mode"], "run_id": cases["run_id"],
            "policy_version": policy["policy_version"], "case_count": len(expected),
            "business_correctness": "requires_investigator_review", "dashboard_changed": False}
