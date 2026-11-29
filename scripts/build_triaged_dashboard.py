"""Publish the analyst dashboard only after validated external agent filtering.

Inputs: P95 cases.json, decisions.json and approved review-mode policy JSON.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — separate post-agent execution; no model retraining.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jsonschema import SchemaError, ValidationError
from src.reporting.triaged_dashboard import build_triaged_dashboard


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--response", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--out")
    parser.add_argument("--identity-columns", nargs="*", default=None,
                        help="Override the configured fields saved in the package; empty list hides them")
    args = parser.parse_args(argv)
    try:
        result = build_triaged_dashboard(cases_path=args.cases, response_path=args.response,
                                         policy_path=args.policy, out_path=args.out,
                                         identity_columns=args.identity_columns)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, SchemaError, ValidationError) as error:
        print(f"TRIAGED DASHBOARD BLOCKED: {error}; correct inputs and replay; no new queue was published", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
