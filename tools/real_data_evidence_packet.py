"""Run the real-data diagnostics and package them for an independent reviewer in the isolated environment.

Data sources / inputs: the run's artifacts tree, its panel (``artifacts/data/data.csv`` by
default, read only to learn identifier values) and ``configs/pipeline.yaml``.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — first version.
           2026-12-01 — build and scan print the next steps for their outcome (runbook section 6).

The real panel never leaves its isolated environment, so the evaluation happens there:

    # 1. run the pipeline on the real panel and build the packet
    python tools/real_data_evidence_packet.py build --run
    # (extra main.py flags go after --, e.g. -- --labels-path reviewed.xlsx)

    # 2. hand artifacts/evidence_packet/<stamp>/PROMPT.md to the Claude instance there.
    #    It writes results/EVAL_RESULTS.md and results/eval_results.json.

    # 3. before anything leaves the environment, scan what will leave
    python tools/real_data_evidence_packet.py scan artifacts/evidence_packet/<stamp>/results

``build`` stops (exit 2) when redaction leaves an identifier behind, and the packet is
then not zipped. ``scan`` exits 2 when it finds one. Defaults are never changed here:
the packet carries recommendations for a person to decide on (AGENTS.md rule 9).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.reporting import evidence_packet as ep  # noqa: E402
from src.utils import paths  # noqa: E402

PROMPT_TEMPLATE = ROOT / "src" / "reporting" / "evidence_prompt_template.md"
REFUSED_MAIN_FLAGS = ("--no-default-check", "--no-score-fusion", "--stack-iforest-into-vae")
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "torch", "optuna")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def _load_config(path: Path) -> dict:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def declared_identifier_columns(config: dict, extra) -> list:
    data, dash = config.get("data") or {}, config.get("dashboard") or {}
    cols = [data.get("entity_column"), *(data.get("identification_columns") or []),
            *(dash.get("identity_columns") or []), *extra]
    return [c for c in cols if c]


def _panel_tokens(panel: Path, config: dict, extra, min_numeric_len: int) -> tuple:
    """``(sensitive tokens, column names used, synthetic?)`` from the run's panel."""
    from src.data.loader import load_or_generate_panel

    if not panel.is_file():
        raise SystemExit(f"panel {panel} not found: the packet needs it to know which values "
                         "identify someone (nothing was generated in its place)")
    data = config.get("data") or {}
    df, schema = load_or_generate_panel(str(panel), time_column=data.get("time_column"),
                                        entity_column=data.get("entity_column"))
    declared = [schema.entity_col, *declared_identifier_columns(config, extra)]
    cols = ep.sensitive_columns(df, declared)
    synthetic = Path(paths.synthetic_marker_for(str(panel))).is_file()
    return ep.sensitive_tokens(df, cols, min_numeric_len=min_numeric_len), cols, synthetic


def _run_main(config: Path, extra: list) -> int:
    refused = [f for f in extra if f in REFUSED_MAIN_FLAGS]
    if refused:
        raise SystemExit(f"{refused} would skip a diagnostic the reviewer needs; remove it")
    cmd = [sys.executable, str(ROOT / "main.py"), "--config", str(config),
           "--no-live-view", "--no-console-ui", *extra]
    print("Running:", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def _context(args, run_rc, cols, synthetic) -> dict:
    return {
        "packet_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "versions": _versions(),
        "pipeline_exit_code": run_rc,
        "main_extra_args": args.main_args,
        "panel_is_synthetic": synthetic,
        "identifier_columns_redacted": cols,
        "config": _load_config(args.config),
    }


def write_prompt(out: Path, manifest: dict) -> Path:
    """Fill the reviewer prompt with this packet's facts."""
    files = "\n".join(f"- `{name}`" for name in sorted(manifest["files"])) or "- (none)"
    missing = ", ".join(f"`{m}`" for m in manifest["missing_expected"]) or "none"
    text = PROMPT_TEMPLATE.read_text(encoding="utf-8")
    for key, value in {"{{GIT_COMMIT}}": manifest["git_commit"], "{{FILES}}": files,
                       "{{MISSING}}": missing, "{{CREATED}}": manifest["created_utc"],
                       "{{SYNTHETIC}}": "yes" if manifest["panel_is_synthetic"] else "no",
                       "{{EXIT}}": str(manifest["pipeline_exit_code"])}.items():
        text = text.replace(key, value)
    path = out / "PROMPT.md"
    path.write_text(text, encoding="utf-8")
    (out / "results").mkdir(exist_ok=True)
    return path


RUNBOOK = "docs/execution_ml_agents_copilot.md, section 6"


def build_next_steps(out: Path, manifest: dict | None, run_rc) -> list:
    """What the operator does after ``build``, for the outcome this run had.

    The same steps are in the runbook; printing them here means the person at the
    isolated environment's console does not need the repository docs open.
    """
    if manifest is None:
        return [f"Do not move {out} or its contents: it still holds identifiers.",
                "Read the REFUSED line: it names the file that still holds them.",
                "If that file is new, add it to ALLOWLIST only as an aggregate; if an identifier "
                "column is missing, add it with --extra-sensitive-columns. Then build again.",
                f"Runbook: {RUNBOOK}."]
    if run_rc not in (None, 0) or manifest["missing_expected"]:
        return [f"The run did not finish (exit {run_rc}) or a core diagnostic is missing "
                f"({', '.join(manifest['missing_expected']) or 'none'}).",
                "Fix the cause from evidence/logs/execution_warnings.log and build again with --run. "
                "The reviewer can still read this packet, but no default may be decided from it.",
                f"Runbook: {RUNBOOK}."]
    return [f"Give {out / 'PROMPT.md'} to the Claude instance in this environment, with this "
            "repository checkout and the packet folder. It writes results/EVAL_RESULTS.md and "
            "results/eval_results.json and changes nothing.",
            f"When it is done, run: {Path(sys.executable).name} tools/real_data_evidence_packet.py "
            f"scan {out / 'results'}",
            "Only results/ may leave this environment, and only after a clean scan. evidence/ stays "
            "unless the data owner approves.",
            "Bring results/ to the model owner (Pablo). A default changes only by that decision "
            "(AGENTS.md rule 9); "
            "record the outcome in ledger row 9.12.",
            "If this mart version has no filled datasheet yet (ledger 10.4), ask the mart owner to "
            "copy docs/datasheets/datasheet_template_real_mart.md to "
            "docs/datasheets/datasheet_real_mart_<YYYY-MM>.md and fill it (no individual data).",
            f"Runbook: {RUNBOOK}."]


def scan_next_steps(directory: Path, findings: dict) -> list:
    """What the operator does after ``scan``."""
    if findings:
        return [f"Do not move {directory} out of this environment.",
                "Remove or aggregate what each finding names (identifiers, e-mails, home paths, "
                "non-text files), then scan again until it prints clean.",
                f"Runbook: {RUNBOOK}."]
    return [f"{directory} may leave this environment. Hand it to Pablo for the decision on defaults.",
            f"Runbook: {RUNBOOK}."]


def cmd_build(args) -> int:
    config = _load_config(args.config)
    run_rc = _run_main(args.config, args.main_args) if args.run else None
    tokens, cols, synthetic = _panel_tokens(args.panel, config, args.extra_sensitive_columns,
                                            args.min_numeric_id_length)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path(paths.ARTIFACTS_DIR) / "evidence_packet" / stamp
    try:
        manifest = ep.build_packet(args.artifacts, out, tokens, _context(args, run_rc, cols, synthetic))
    except ep.PacketLeak as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        print(json.dumps({"next_steps": build_next_steps(out, None, run_rc)}, indent=2))
        return 2
    prompt = write_prompt(out, manifest)
    archive = shutil.make_archive(str(out), "zip", root_dir=out)
    print(json.dumps({"packet": str(out), "zip": archive, "prompt": str(prompt),
                      "files": len(manifest["files"]), "redactions": manifest["redactions"],
                      "missing_expected": manifest["missing_expected"],
                      "pipeline_exit_code": run_rc,
                      "next_steps": build_next_steps(out, manifest, run_rc)}, indent=2))
    return 0 if run_rc in (None, 0) and not manifest["missing_expected"] else 1


def cmd_scan(args) -> int:
    config = _load_config(args.config)
    tokens = frozenset()
    if args.panel.is_file():
        tokens, _, _ = _panel_tokens(args.panel, config, args.extra_sensitive_columns,
                                     args.min_numeric_id_length)
    findings = ep.scan(args.directory, tokens)
    print(json.dumps({"directory": str(args.directory), "checked_identifiers": len(tokens),
                      "findings": findings or "clean",
                      "next_steps": scan_next_steps(args.directory, findings)}, indent=2))
    return 2 if findings else 0


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "pipeline.yaml")
    p.add_argument("--panel", type=Path, default=Path(paths.DATA_PATH))
    p.add_argument("--extra-sensitive-columns", nargs="*", default=[],
                   help="More columns whose values identify someone (redacted like the entity id).")
    p.add_argument("--min-numeric-id-length", type=int, default=6,
                   help="Purely numeric values shorter than this are not treated as identifiers.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="(optionally run main.py, then) build the evidence packet")
    _common(build)
    build.add_argument("--run", action="store_true", help="run main.py on the panel first")
    build.add_argument("--artifacts", type=Path, default=Path(paths.ARTIFACTS_DIR))
    build.add_argument("--out", type=Path, default=None)
    build.add_argument("main_args", nargs=argparse.REMAINDER,
                       help="after --, extra flags passed to main.py")
    scan = sub.add_parser("scan", help="leak-scan a folder before it leaves the environment")
    _common(scan)
    scan.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    if getattr(args, "main_args", None) and args.main_args[0] == "--":
        args.main_args = args.main_args[1:]
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    return cmd_build(args) if args.command == "build" else cmd_scan(args)


if __name__ == "__main__":
    sys.exit(main())
