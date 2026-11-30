"""Second modelling pass: re-run the full pipeline without a dominant pattern.

When the first pass's OOT queue is owned by one pattern (Phase 8d writes
``artifacts/reports/pattern_dominance_<model>.md`` and, if dominated, a
``second_pass_suggestion_<model>.yaml``), an analyst can exclude that
pattern's variables and/or rows -- each with a written reason -- and re-model,
so the queue's fixed capacity goes to the patterns it was hiding.

Usage::

    python second_pass.py --spec configs/second_pass.yaml [any main.py flag]

What this wrapper guarantees (the reason it exists instead of a main.py flag):

* Every output (models, Optuna studies, logs, Excel, report, dashboard,
  agent package) goes to ``artifacts/passes/<run_label>/``. The environment
  variable that redirects them must be set BEFORE ``src`` is imported, which
  only a separate entry point can do. The first pass is never overwritten.
* The input panel is still ``artifacts/data/data.csv`` (same data, re-modelled).
* The spec is validated before anything runs; an invalid spec exits with the
  reason and nothing is written.
* The decision (who, why, what, effect, spec hash, data fingerprint, commit)
  is appended to ``artifacts/modeling_decisions.jsonl`` and re-rendered to
  ``artifacts/modeling_decisions.md``.
"""
from __future__ import annotations

import argparse
import os
import sys


def _parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=True)
    parser.add_argument("--spec", required=True, help="Second-pass YAML (see configs/second_pass.example.yaml)")
    return parser.parse_known_args(argv)


def _forward_argv(spec_path: str, rest: list[str]) -> list[str]:
    if "--second-pass-spec" in rest or "--reuse-trained" in rest or "--best-params" in rest:
        raise SystemExit("second_pass.py: do not pass --second-pass-spec/--reuse-trained/--best-params; "
                         "a second pass always refits on the filtered data.")
    return [*rest, "--second-pass-spec", spec_path]


def _run_label(spec_path: str) -> str:
    """Read ONLY ``run_label`` (stdlib + yaml) so the output root is set before ``src`` is imported."""
    import re

    import yaml

    if not os.path.isfile(spec_path):
        raise SystemExit(f"second_pass.py: spec file not found: {spec_path!r}")
    with open(spec_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    label = str(raw.get("run_label", "")) if isinstance(raw, dict) else ""
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_\-]{1,63}$", label):
        raise SystemExit(f"second_pass.py: run_label {label!r} is missing or not a safe folder name "
                         "(letters, digits, '_' or '-', 2-64 chars).")
    return label


def main(argv: list[str] | None = None) -> None:
    args, rest = _parse(sys.argv[1:] if argv is None else argv)
    spec_path = os.path.abspath(args.spec)
    if "src.utils.paths" in sys.modules:
        raise SystemExit("second_pass.py: src.utils.paths was imported before the output root was set; "
                         "outputs would hit the first pass. Run this file as a script.")
    os.environ["MV_ARTIFACTS_DIR"] = os.path.join("artifacts", "passes", _run_label(spec_path))
    from src.evaluation.second_pass import SecondPassError, load_spec

    try:
        spec = load_spec(spec_path)
    except SecondPassError as exc:
        raise SystemExit(f"second_pass.py: invalid spec {spec_path!r}:\n  {exc}") from None
    print(f"[second pass] '{spec.run_label}' by {spec.decided_by}: outputs -> {os.environ['MV_ARTIFACTS_DIR']}")
    from main import main as run_main

    run_main(_forward_argv(spec_path, rest))


if __name__ == "__main__":
    main()
