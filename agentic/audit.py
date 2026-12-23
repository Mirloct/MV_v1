"""Append-only, hash-chained record of every agent run.

Inputs: digests of the package, policy, dictionary, agent code and outputs of one run.
Created: 2026-12-22
Limit: the chain detects edits, removals in the middle and reordering; it is not a signature.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.evaluation.pattern_registry import read_registry


def digest(value) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_digest() -> str:
    """One digest over the agent's own source, so a decision can be tied to the code that made it."""
    root = Path(__file__).parent
    return digest({p.name: p.read_text(encoding="utf-8") for p in sorted(root.glob("*.py"))})


def append_run(log_path: str | Path, record: dict) -> dict:
    """Verify the existing chain, then append. A broken chain stops the run instead of extending it."""
    log = Path(log_path)
    previous = read_registry(str(log))
    stored = {**record, "seq": len(previous) + 1,
              "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "prev_sha256": previous[-1]["sha256"] if previous else "0" * 64}
    stored["sha256"] = digest(stored)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(stored, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return stored
