"""Decide the P95 candidates of a run on this machine, with no external service.

Inputs: --cases (default: the active run's package), --policy, --dictionary; optional local model server.
Created: 2026-12-22

Next step with an approved review policy: scripts/build_triaged_dashboard.py with the decisions.json printed here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jsonschema import SchemaError, ValidationError
from src.evaluation.triage_results import read_strict_json
from src.triage_agent.agent import run_agent
from src.triage_agent.narrator import LocalNarrator
from src.utils import paths


def _active_cases() -> str:
    state = read_strict_json(Path(paths.REPORTS_DIR) / "agent_triage" / "active_run.json")
    if not state.get("cases_path"):
        raise ValueError(f"the active run is {state.get('status')!r} and has no package; finish main.py or pass --cases")
    return state["cases_path"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", help="cases.json of the package; default: the active run")
    parser.add_argument("--policy", default="triage/policy.template.json")
    parser.add_argument("--dictionary", default="triage/dictionary.template.json")
    parser.add_argument("--out", default=str(Path(paths.REPORTS_DIR) / "agent_decisions"))
    parser.add_argument("--audit-log", default=str(Path(paths.ARTIFACTS_DIR) / "agent_audit.jsonl"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--narrator-url", help="local model server, e.g. http://127.0.0.1:11434")
    parser.add_argument("--narrator-model", help="downloaded model name, e.g. ibm/granite4:tiny-h-q4_K_M")
    args = parser.parse_args(argv)
    if bool(args.narrator_url) != bool(args.narrator_model):
        parser.error("--narrator-url and --narrator-model go together")
    try:
        narrator = LocalNarrator(args.narrator_url, args.narrator_model) if args.narrator_url else None
        result = run_agent(cases_path=args.cases or _active_cases(), policy_path=args.policy,
                           dictionary_path=args.dictionary, out_root=args.out, log_path=args.audit_log,
                           narrator=narrator, seed=args.seed)
    except (OSError, ValueError, KeyError, TypeError, ValidationError, SchemaError) as error:
        print(f"LOCAL TRIAGE AGENT STOPPED: {type(error).__name__}: {error}; no decisions were accepted", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
