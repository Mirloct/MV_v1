"""Check external shadow/review decisions; this command never publishes a dashboard.

Inputs: --cases, --response, --policy and --schema local JSON files.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — explicit diagnostic CLI for the shadow contract.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jsonschema import SchemaError, ValidationError
from src.evaluation.triage_results import read_strict_json, validate_decisions, verified_package


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--response", required=True)
    parser.add_argument("--policy", default="triage/policy.template.json")
    parser.add_argument("--schema", default="triage/decision.schema.json")
    args = parser.parse_args(argv)
    try:
        result = validate_decisions(cases=verified_package(args.cases),
                                    response=read_strict_json(args.response),
                                    policy=read_strict_json(args.policy),
                                    schema=read_strict_json(args.schema))
    except (OSError, ValueError, KeyError, TypeError, ValidationError, SchemaError) as error:
        print(f"TRIAGE VALIDATION FAILED: {error}; correct the contract and replay; queue unchanged", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
