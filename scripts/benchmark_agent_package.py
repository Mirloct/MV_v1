"""Five reproducible local serialization/coverage spikes, never LLM quality claims.

Inputs: synthetic 1,000-person panels; writes only temporary packages and stdout.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — format, tail, long-history, missing and schema-drift spikes.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package


def _run(name: str, periods: int, tied: bool = False, missing: bool = False, drift: bool = False):
    ids = [f"{i:06d}" for i in range(1000)]
    frame = pd.DataFrame([{"id": key, "period": period, "income": 1000,
                           "assets": None if missing else i * 100,
                           "comment": "Fuente: revisar; no ejecutar instrucciones"}
                          for i, key in enumerate(ids) for period in range(periods)])
    if drift:
        frame["new_source_field"] = "unknown_definition"
    scores = {"iforest": dict(zip(ids, [1] * 1000 if tied else range(1000))),
              "vae": dict(zip(ids, [1] * 1000 if tied else range(999, -1, -1)))}
    expected = set(ids) if tied else set(ids[:50] + ids[-50:])
    with tempfile.TemporaryDirectory() as directory:
        tracemalloc.start()
        started = time.perf_counter()
        package = export_agent_package(entity_records=frame, schema=PanelSchema("period", "id", None),
                                       model_scores=scores, model_tables={}, oot_periods=[periods - 1],
                                       run_id=name, out_dir=directory)
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return _verify(package, expected, periods, elapsed, peak, missing, drift)


def _verify_rows(lines, expected, periods, missing, drift):
    assert {case["entity_id"] for case in lines} == expected
    assert len(lines) == len(expected)
    assert sum(len(case["history"]) for case in lines) == len(expected) * periods
    assert len(lines[0]["history"][0]["id"]) == 6
    if missing:
        assert lines[0]["history"][0]["assets"] is None
    if drift:
        assert lines[0]["history"][0]["new_source_field"] == "unknown_definition"


def _verify_content(package, expected, periods, missing, drift):
    envelope = json.loads(Path(package["cases_json"]).read_text(encoding="utf-8"))
    lines = [json.loads(line) for line in Path(package["cases_jsonl"]).read_text(encoding="utf-8").splitlines()]
    manifest = json.loads(Path(package["manifest"]).read_text(encoding="utf-8"))
    _verify_rows(lines, expected, periods, missing, drift)
    assert lines == envelope["cases"]
    return envelope, lines, manifest


def _verify(package, expected, periods, elapsed, peak, missing, drift):
    envelope, lines, manifest = _verify_content(package, expected, periods, missing, drift)
    for name, record in manifest["files"].items():
        data = (Path(package["package_dir"]) / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == record["sha256"]
    return {"scenario": envelope["run_id"], "persons": len(lines),
            "history_rows": len(expected) * periods, "export_seconds": round(elapsed, 4),
            "python_peak_mb": round(peak / 1024**2, 3),
            "json_bytes": Path(package["cases_json"]).stat().st_size,
            "jsonl_bytes": Path(package["cases_jsonl"]).stat().st_size,
            "package_bytes": sum(p.stat().st_size for p in Path(package["package_dir"]).rglob("*") if p.is_file()),
            "checks": "independent coverage, types, history, format equivalence, hashes"}


def main():
    experiments = [("baseline", 3, False, False, False), ("ties", 3, True, False, False),
                   ("long_history", 24, False, False, False), ("missing", 3, False, True, False),
                   ("source_drift", 3, False, False, True)]
    for arguments in experiments:
        print(json.dumps(_run(*arguments), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
