"""Run terminal transitions must be immutable, idempotent and context-isolated.

Data sources / inputs: synthetic run contexts and isolated JSONL event streams.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — reject post-terminal events and contradictory finalization.
"""
import json
from pathlib import Path

import pytest

from src.utils import observability as obs
from src.utils import progress


@pytest.fixture
def ctx(tmp_path):
    run = obs.start_run({}, events_path=str(tmp_path / "events.jsonl"))
    yield run
    if run.terminal_status is None:
        obs.end_run(run, "cancelled")
    obs._ACTIVE_RUN.set(None)


def _events(ctx):
    return [json.loads(line) for line in Path(ctx.events_path).read_text(encoding="utf-8").splitlines()]


def test_end_releases_context_and_ignores_late_events(ctx):
    obs.end_run(ctx, "success")
    obs.phase_event("Phase late", "phase_started")
    obs.emit(ctx, "phase_started", phase="Phase stale reference")
    assert obs.current_run() is None
    assert [event["event"] for event in _events(ctx)] == ["run_started", "run_ended"]


def test_end_retry_is_idempotent_and_contradiction_does_not_rewrite_terminal(ctx):
    first = obs.end_run(ctx, "success")
    second = obs.end_run(ctx, "success")
    assert second == first
    with pytest.raises(ValueError, match="already ended"):
        obs.end_run(ctx, "failed")
    assert [event["status"] for event in _events(ctx) if event["event"] == "run_ended"] == ["success"]


def test_invalid_terminal_status_does_not_close_active_run(ctx):
    with pytest.raises(ValueError, match="terminal status"):
        obs.end_run(ctx, "unexpected")
    assert obs.current_run() is ctx
    assert [event["event"] for event in _events(ctx)] == ["run_started"]


def test_closing_old_run_does_not_detach_or_stop_new_run_tracing(ctx, tmp_path):
    obs.end_run(ctx, "success")
    newer = obs.start_run({}, events_path=str(tmp_path / "newer.jsonl"))
    obs.end_run(ctx, "success")
    assert obs.current_run() is newer
    assert obs.tracemalloc.is_tracing()
    obs.end_run(newer, "cancelled")


def test_overlapping_context_runs_are_rejected_before_creating_new_stream(ctx, tmp_path):
    destination = tmp_path / "second.jsonl"
    with pytest.raises(RuntimeError, match="active run already exists"):
        obs.start_run({}, events_path=str(destination))
    assert obs.current_run() is ctx
    assert not destination.exists()


def test_explicit_stale_context_cannot_change_frozen_metadata(ctx):
    obs.end_run(ctx, "success")
    before = Path(ctx.events_path).read_bytes()
    with pytest.raises(ValueError, match="metadata is frozen"):
        ctx.set_dataset(obs.DatasetFingerprint(path="late.csv", exists=False))
    assert ctx.dataset is None
    assert Path(ctx.events_path).read_bytes() == before


def test_caller_cannot_mutate_the_cached_terminal_summary(ctx):
    first = obs.end_run(ctx, "success")
    first["failed_checks"].append("not-a-real-check")
    second = obs.end_run(ctx, "success")
    assert second["failed_checks"] == []
    assert _events(ctx)[-1]["summary"]["failed_checks"] == []


def test_closed_progress_cannot_reopen_or_change_its_terminal_counters():
    events = []
    obs.add_progress_observer(events.append)
    previous = progress._SETTINGS["min_interval_s"]
    progress.configure(min_interval_s=0)
    try:
        bar = progress.Bar(total=2, desc="closed-progress-probe")
        bar.update(1)
        bar.close()
        bar.update(1)
        bar.set_postfix_str("late")
        bar.close()
        assert [(event["state"], event["n"]) for event in events] == [("start", 0), ("update", 1), ("end", 1)]
        assert bar.n == 1
        assert bar.current == ""
    finally:
        obs.remove_progress_observer(events.append)
        progress.configure(min_interval_s=previous)


@pytest.mark.parametrize("error_type,status", [(RuntimeError, "failed"), (KeyboardInterrupt, "cancelled")])
def test_direct_pipeline_failure_releases_context_and_allows_retry(tmp_path, monkeypatch, error_type, status):
    import main as pipeline
    import src.data

    monkeypatch.chdir(tmp_path)
    attempts = []

    def unavailable_source(*args, **kwargs):
        attempts.append(len(attempts))
        raise error_type("source offline")

    monkeypatch.setattr(src.data, "load_or_generate_panel", unavailable_source)
    config = pipeline.PipelineConfig(skip_dependency_check=True, live_view=False, console_ui=False)
    try:
        for _ in range(2):
            with pytest.raises(error_type, match="source offline"):
                pipeline.run_pipeline(config)
            assert obs.current_run() is None
        records = [json.loads(line) for line in Path("artifacts/logs/run_events.jsonl").read_text().splitlines()]
        assert [event["status"] for event in records if event["event"] == "run_ended"] == [status, status]
        assert len(attempts) == 2
    finally:
        active = obs.current_run()
        if active is not None:
            obs.end_run(active, "cancelled")


def test_run_pipeline_keeps_its_lock_and_failure_finalizer_decorators():
    # Regression (2026-11-30): a helper inserted right above `def run_pipeline(` took
    # both decorators with it; run_pipeline then ran unlocked and unfinalized.
    import inspect

    import main as pipeline

    layers, fn = [], pipeline.run_pipeline
    while hasattr(fn, "__wrapped__"):
        layers.append(fn)
        fn = fn.__wrapped__
    assert len(layers) == 2, "run_pipeline must be wrapped by serialized_artifacts and _finalize_failed_pipeline"
    assert fn.__name__ == "run_pipeline" and inspect.signature(fn).parameters.keys() == {"config"}
