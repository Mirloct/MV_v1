"""Pattern memory: the register, the per-run check and the intake tool, on constructed data.

Each test builds a panel where the right answer is known by construction (which entities carry the planted
pattern, which of them the queue holds) and checks the module recovers it.
"""
import importlib.util
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import pattern_registry as pr

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pattern_memory_cli", ROOT / "tools" / "pattern_memory.py")
cli = importlib.util.module_from_spec(_spec)
sys.modules["pattern_memory_cli"] = cli
_spec.loader.exec_module(cli)

VARS = ["a", "b", "c", "d", "e", "f"]
REASON = "Confirmado por el comité en 12 casos"
NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)


def _record(name="Ruleteo", status="confirmed", variables=("a", "b")):
    return {"name": name, "status": status, "decided_by": "Ana Perez", "reason": REASON,
            "signature": {"variables": list(variables), "min_share": 0.5, "min_z": 3.0}}


def _panel(n_train=400, n_pattern=10, seed=0):
    """Train rows are ordinary; the last ``n_pattern`` OOT entities are extreme on a and b only."""
    rng = np.random.default_rng(seed)
    n_oot = 40
    df = pd.DataFrame(rng.normal(100, 10, size=(n_train + n_oot, len(VARS))), columns=VARS)
    oot = np.arange(len(df)) >= n_train
    df.loc[len(df) - n_pattern:, ["a", "b"]] += 400
    entities = [f"T{i}" for i in range(n_train)] + [f"E{i}" for i in range(n_oot)]
    train = ~oot
    pattern_entities = {f"E{i}" for i in range(n_oot - n_pattern, n_oot)}
    return df, train, oot, entities, pattern_entities


# ---- register --------------------------------------------------------------------------------------------
def test_ids_are_sequential_and_status_change_is_a_new_record(tmp_path):
    path = str(tmp_path / "reg.jsonl")
    first = pr.append_record(path, _record(), now=NOW)
    second = pr.append_record(path, _record("Otro", "watch", ("c", "d")), now=NOW)
    assert (first["pattern_id"], second["pattern_id"]) == ("P-0001", "P-0002")
    pr.append_record(path, {**_record(), "pattern_id": "P-0001", "status": "retired", "reason": "Ya no ocurre en el mart"})
    records = pr.read_registry(path)
    assert len(records) == 3
    now = pr.current_patterns(records)
    assert now["P-0001"]["status"] == "retired" and now["P-0001"]["n_records"] == 2


def test_editing_a_line_is_detected(tmp_path):
    path = tmp_path / "reg.jsonl"
    pr.append_record(str(path), _record(), now=NOW)
    pr.append_record(str(path), _record("Otro", "watch", ("c",)), now=NOW)
    path.write_text(path.read_text().replace("Ruleteo", "Ruleteo2"), encoding="utf-8")
    with pytest.raises(pr.PatternRegistryError, match="hash chain"):
        pr.read_registry(str(path))


def test_deleting_the_first_line_is_detected(tmp_path):
    path = tmp_path / "reg.jsonl"
    pr.append_record(str(path), _record(), now=NOW)
    pr.append_record(str(path), _record("Otro", "watch", ("c",)), now=NOW)
    path.write_text(path.read_text().splitlines()[1] + "\n", encoding="utf-8")
    with pytest.raises(pr.PatternRegistryError):
        pr.read_registry(str(path))


@pytest.mark.parametrize("change, match", [
    ({"status": "maybe"}, "status"),
    ({"reason": "ok"}, "reason"),
    ({"reason": "<ESCRIBIR MOTIVO AQUÍ>"}, "placeholder"),
    ({"decided_by": ""}, "decided_by"),
    ({"signature": {"variables": []}}, "variables"),
    ({"signature": {"variables": ["a", "a"]}}, "repeats"),
    ({"pattern_id": "P-0099"}, "unknown pattern_id"),
])
def test_invalid_records_are_refused_and_nothing_is_written(tmp_path, change, match):
    path = tmp_path / "reg.jsonl"
    with pytest.raises(pr.PatternRegistryError, match=match):
        pr.append_record(str(path), {**_record(), **change})
    assert not path.exists()


# ---- signature derivation --------------------------------------------------------------------------------
def test_derive_signature_picks_the_planted_variables():
    df, train, oot, ents, planted = _panel()
    ref = pr.robust_reference(df.loc[train, VARS])
    case = pr.deviation_profile(df.iloc[-10:][VARS], ref)
    pop = pr.deviation_profile(df.loc[train, VARS], ref)
    sig = pr.derive_signature(case, pop, size=2)
    assert set(sig["variables"]) == {"a", "b"}


def test_derive_signature_refuses_a_diffuse_case_set():
    df, train, *_ = _panel()
    ref = pr.robust_reference(df.loc[train, VARS])
    ordinary = pr.deviation_profile(df.loc[train, VARS].iloc[:20], ref)
    with pytest.raises(pr.PatternRegistryError, match="crisp"):
        pr.derive_signature(ordinary, pr.deviation_profile(df.loc[train, VARS], ref))


# ---- per-run check ---------------------------------------------------------------------------------------
def _check(queue, status="confirmed", variables=("a", "b")):
    df, train, oot, ents, planted = _panel()
    patterns = {"P-0001": {**_record(status=status, variables=variables), "pattern_id": "P-0001"}}
    return pr.memory_check(df, VARS, train, oot, ents, queue, patterns), planted


def test_queue_holding_the_whole_pattern_is_held():
    _, _, _, _, planted = _panel()
    check, _ = _check(planted)
    row = check["patterns"][0]
    assert (row["n_match"], row["n_in_queue"], row["n_below_cut"], row["verdict"]) == (10, 10, 0, "held")
    assert check["leaks"] == []


def test_pattern_entities_missing_from_the_queue_are_leaks_and_named():
    _, _, _, _, planted = _panel()
    kept = sorted(planted)[:4]
    check, _ = _check(kept)
    row = check["patterns"][0]
    assert (row["n_match"], row["n_in_queue"], row["n_below_cut"], row["verdict"]) == (10, 4, 6, "leaking")
    assert {leak["entity_id"] for leak in check["leaks"]} == planted - set(kept)
    assert row["capture"] == pytest.approx(0.4)


def test_a_pattern_not_in_the_window_is_absent_not_leaking():
    check, _ = _check(set(), variables=("c", "d"))
    assert check["patterns"][0]["verdict"] == "absent"
    assert check["leaks"] == []


def test_benign_pattern_reports_the_queue_share_it_consumes_and_never_leaks():
    _, _, _, _, planted = _panel()
    check, _ = _check(set(sorted(planted)[:5]) | {"E0", "E1", "E2", "E3", "E4"}, status="benign")
    row = check["patterns"][0]
    assert row["verdict"] == "benign" and row["queue_share"] == pytest.approx(0.5)
    assert check["leaks"] == []


def test_retired_patterns_are_not_checked():
    df, train, oot, ents, _ = _panel()
    out = pr.memory_check(df, VARS, train, oot, ents, set(), {"P-0001": {**_record(status="retired"), "pattern_id": "P-0001"}})
    assert out["patterns"] == []


def test_small_match_counts_are_flagged_thin():
    df, train, oot, ents, _ = _panel(n_pattern=3)
    out = pr.memory_check(df, VARS, train, oot, ents, set(), {"P-0001": {**_record(), "pattern_id": "P-0001"}})
    assert out["patterns"][0]["thin"] is True


def test_signature_with_a_variable_missing_from_the_panel_matches_nothing():
    df, train, oot, ents, _ = _panel()
    out = pr.memory_check(df, VARS, train, oot, ents, set(), {"P-0001": {**_record(variables=("a", "zz")), "pattern_id": "P-0001"}})
    assert out["patterns"][0]["n_match"] == 0


# ---- history / regression --------------------------------------------------------------------------------
def test_capture_that_falls_between_runs_is_flagged_even_above_threshold(tmp_path):
    _, _, _, _, planted = _panel()
    hist = str(tmp_path / "h.jsonl")
    pr.with_history(_check(planted)[0], hist, "run1", now=NOW)
    second = pr.with_history(_check(sorted(planted)[:7])[0], hist, "run2", now=NOW)   # 100% -> 70%
    row = second["patterns"][0]
    assert row["previous_capture"] == 1.0 and row["regressed"] is True
    third = pr.with_history(_check(sorted(planted)[:7])[0], hist, "run2", now=NOW)    # same run id: not compared to itself
    assert third["patterns"][0]["previous_capture"] == 1.0


def test_benign_pattern_never_counts_as_regressed(tmp_path):
    _, _, _, _, planted = _panel()
    hist = str(tmp_path / "h.jsonl")
    pr.with_history(_check(planted, status="benign")[0], hist, "run1", now=NOW)
    out = pr.with_history(_check(set(), status="benign")[0], hist, "run2", now=NOW)
    assert out["patterns"][0]["regressed"] is False


# ---- novelty ---------------------------------------------------------------------------------------------
def test_novelty_reports_only_unregistered_variable_sets():
    dom = {"if": {"patterns": [
        {"signature": [{"variable": "a", "lift": 5}, {"variable": "b", "lift": 4}], "share": 0.6, "n_rows": 30},
        {"signature": [{"variable": "e", "lift": 6}, {"variable": "f", "lift": 3}], "share": 0.4, "n_rows": 20}]},
        "_error": "x"}
    patterns = {"P-0001": {**_record(), "pattern_id": "P-0001"}}
    fresh = pr.novelty(dom, patterns)
    assert [f["variables"] for f in fresh] == [["e", "f"]]
    assert pr.novelty(dom, {**patterns, "P-0001": {**patterns["P-0001"], "status": "retired"}}).__len__() == 2


# ---- phase end to end ------------------------------------------------------------------------------------
def test_phase_writes_reports_and_leak_list_and_never_raises(tmp_path):
    df, train, oot, ents, planted = _panel()
    reg = str(tmp_path / "reg.jsonl")
    pr.append_record(reg, _record(), now=NOW)
    out = tmp_path / "reports"
    log = logging.getLogger("t")
    res = pr.pattern_memory_phase(df, VARS, {"train": train, "oot": oot}, ents, sorted(planted)[:6], {}, "r1",
                                  str(out), log, registry_path=reg, history_path=str(tmp_path / "h.jsonl"))
    assert res["patterns"][0]["verdict"] == "leaking"
    leaks = pd.read_csv(out / "pattern_memory_leaks.csv")
    assert set(leaks["entity_id"]) == planted - set(sorted(planted)[:6])
    assert "leaking" in (out / "pattern_memory.md").read_text(encoding="utf-8")
    assert json.loads((out / "pattern_memory.json").read_text())["n_registered"] == 1
    # a tampered register must not stop the run
    Path(reg).write_text("not json\n", encoding="utf-8")
    bad = pr.pattern_memory_phase(df, VARS, {"train": train, "oot": oot}, ents, [], {}, "r2", str(out), log,
                                  registry_path=reg, history_path=str(tmp_path / "h.jsonl"))
    assert bad["status"] == "error"


def test_empty_registry_says_there_is_nothing_to_check(tmp_path):
    df, train, oot, ents, _ = _panel()
    res = pr.pattern_memory_phase(df, VARS, {"train": train, "oot": oot}, ents, [], {}, "r1", str(tmp_path),
                                  logging.getLogger("t"), registry_path=str(tmp_path / "none.jsonl"),
                                  history_path=str(tmp_path / "h.jsonl"))
    assert res["n_registered"] == 0
    assert "no hay nada que comprobar" in (tmp_path / "pattern_memory.md").read_text(encoding="utf-8")


# ---- intake tool -----------------------------------------------------------------------------------------
def _write(tmp_path, rows, name="casos.csv"):
    p = tmp_path / name
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


def test_intake_maps_outcomes_and_unknown_is_never_a_negative(tmp_path):
    src = _write(tmp_path, [
        {"entity_id": "A", "codmes": "202406", "resultado": "confirmado", "patron": "ruleteo"},
        {"entity_id": "B", "codmes": "202406", "resultado": "descartado"},
        {"entity_id": "C", "codmes": "202406", "resultado": "indeterminado"}])
    res = cli.intake(src, str(tmp_path / "labels"), now=NOW)
    out = pd.read_csv(tmp_path / "labels" / "reviewed_labels.csv", dtype=str, keep_default_na=False)
    by = out.set_index("entity_id")
    assert by.loc["A", "target"] == "1.0" or by.loc["A", "target"] == "1"
    assert by.loc["B", "target"] in ("0", "0.0")
    assert by.loc["C", "target"] == "" and by.loc["C", "label_status"] == "uncertain"
    assert (res["n_confirmed"], res["n_cleared"], res["n_uncertain"]) == (1, 1, 1)


def test_intake_output_is_read_by_the_run_loader_with_unknown_as_unknown(tmp_path):
    from src.data.loader import PanelSchema
    from src.evaluation.event_labels import load_event_labels
    src = _write(tmp_path, [
        {"entity_id": "A", "codmes": "202406", "resultado": "confirmado"},
        {"entity_id": "B", "codmes": "202406", "resultado": "descartado"},
        {"entity_id": "C", "codmes": "202406", "resultado": "indeterminado"}])
    cli.intake(src, str(tmp_path / "labels"), now=NOW)
    keys = pd.DataFrame({"entity_id": ["A", "B", "C", "D"], "codmes": [pd.Timestamp("2024-06-01")] * 4})
    schema = PanelSchema(time_col="codmes", entity_col="entity_id", target_col=None)
    labels = load_event_labels(str(tmp_path / "labels" / "reviewed_labels.csv"), schema, keys)
    target = dict(zip(keys["entity_id"], labels.target))
    assert target["A"] == 1.0 and target["B"] == 0.0
    assert np.isnan(target["C"]) and np.isnan(target["D"])


def test_dashboard_export_without_outcome_is_refused_with_the_reason(tmp_path):
    src = _write(tmp_path, [{"entity_id": "A", "estado": "Cerrado", "codmes": "202406"}])
    with pytest.raises(cli.IntakeError, match="Cerrado"):
        cli.intake(src, str(tmp_path / "labels"))
    assert not (tmp_path / "labels" / "reviewed_labels.csv").exists()


def test_invalid_outcome_value_and_missing_month_are_refused(tmp_path):
    with pytest.raises(cli.IntakeError, match="no válidos"):
        cli.intake(_write(tmp_path, [{"entity_id": "A", "codmes": "202406", "resultado": "tal vez"}]), str(tmp_path / "l"))
    with pytest.raises(cli.IntakeError, match="codmes"):
        cli.intake(_write(tmp_path, [{"entity_id": "A", "resultado": "confirmado"}], "b.csv"), str(tmp_path / "l"))
    cli.intake(_write(tmp_path, [{"entity_id": "A", "resultado": "confirmado"}], "c.csv"), str(tmp_path / "l"), default_codmes="202406")


def test_conflicting_rows_inside_a_file_are_refused(tmp_path):
    src = _write(tmp_path, [{"entity_id": "A", "codmes": "202406", "resultado": "confirmado"},
                            {"entity_id": "A", "codmes": "202406", "resultado": "descartado"}])
    with pytest.raises(cli.IntakeError, match="distintos"):
        cli.intake(src, str(tmp_path / "labels"))


def test_second_batch_accumulates_and_same_file_twice_is_a_noop(tmp_path):
    lab = str(tmp_path / "labels")
    one = _write(tmp_path, [{"entity_id": "A", "codmes": "202406", "resultado": "confirmado"}], "1.csv")
    two = _write(tmp_path, [{"entity_id": "B", "codmes": "202407", "resultado": "confirmado"}], "2.csv")
    cli.intake(one, lab, now=NOW)
    assert cli.intake(one, lab)["status"] == "already_ingested"
    res = cli.intake(two, lab, now=NOW)
    assert res["n_total"] == 2 and res["n_total_confirmed"] == 2
    assert len(pd.read_csv(Path(lab) / "reviewed_labels.csv")) == 2


def test_changing_a_known_outcome_needs_supersede_and_is_logged(tmp_path):
    lab = str(tmp_path / "labels")
    cli.intake(_write(tmp_path, [{"entity_id": "A", "codmes": "202406", "resultado": "confirmado"}], "1.csv"), lab, now=NOW)
    flip = _write(tmp_path, [{"entity_id": "A", "codmes": "202406", "resultado": "descartado"}], "2.csv")
    with pytest.raises(cli.IntakeError, match="supersede"):
        cli.intake(flip, lab)
    res = cli.intake(flip, lab, supersede=True, now=NOW)
    assert res["n_superseded"] == 1
    assert pd.read_csv(Path(lab) / "reviewed_labels.csv")["target"].tolist() == [0.0]
    assert "n_superseded" in (Path(lab) / "intake_log.jsonl").read_text()


def test_cli_register_list_set_status_verify_round_trip(tmp_path, capsys):
    reg = str(tmp_path / "reg.jsonl")
    base = ["--registry", reg]
    assert cli.main(base + ["register", "--name", "Ruleteo", "--status", "confirmed", "--variables", "a,b",
                            "--decided-by", "Ana Perez", "--reason", REASON]) == 0
    assert cli.main(base + ["set-status", "P-0001", "retired", "--decided-by", "Ana Perez",
                            "--reason", "Ya no ocurre en el mart"]) == 0
    assert cli.main(base + ["list"]) == 0 and "retired" in capsys.readouterr().out
    assert cli.main(base + ["verify"]) == 0
    assert cli.main(base + ["set-status", "P-0042", "watch", "--decided-by", "Ana Perez", "--reason", REASON]) == 2
    assert cli.main(base + ["register", "--name", "X", "--status", "confirmed", "--variables", "a",
                            "--decided-by", "Ana Perez", "--reason", "corto"]) == 2


# ---- main.py hook ----------------------------------------------------------------------------------------
def test_main_hook_builds_the_union_queue_from_every_model_and_writes_the_report(tmp_path, monkeypatch):
    """Calls the real ``main._pattern_memory_phase`` (a stray decorator once made it uncallable)."""
    import main
    from types import SimpleNamespace

    df, train, oot, ents, planted = _panel()
    reg = tmp_path / "reg.jsonl"
    pr.append_record(str(reg), _record(), now=NOW)
    monkeypatch.setattr(pr.paths, "PATTERN_REGISTRY_PATH", str(reg))
    monkeypatch.setattr(pr.paths, "PATTERN_HISTORY_PATH", str(tmp_path / "h.jsonl"))
    monkeypatch.setattr(main, "REPORTS_DIR", str(tmp_path / "reports"))
    schema = SimpleNamespace(entity_col="entity_id", time_col="period", target_col=None, is_synthetic=True)
    keys = pd.DataFrame({"entity_id": ents})
    score_a = np.where(np.isin(ents, sorted(planted)[:3]), 10.0, 0.0)      # one model queues 3 pattern entities
    score_b = np.where(np.isin(ents, sorted(planted)[3:5]), 10.0, 0.0)     # another queues 2 other ones
    frame = df.assign(entity_id=ents)
    out = main._pattern_memory_phase(SimpleNamespace(oot_min_percentile=95.0), frame, schema, keys,
                                     {"m1": ("det", score_a), "m2": score_b}, {"train": train, "oot": oot},
                                     {}, "r1", logging.getLogger("t"))
    row = out["patterns"][0]
    assert row["n_in_queue"] == 5 and row["n_below_cut"] == 5   # union of both models' queues
    assert (tmp_path / "reports" / "pattern_memory.md").is_file()


# ---- pattern lane ----------------------------------------------------------------------------------------
def test_lane_scores_are_positive_only_for_confirmed_pattern_rows_in_the_window():
    df, train, oot, ents, planted = _panel()
    pats = {"P-0001": {**_record(), "pattern_id": "P-0001"}}
    lane = pr.pattern_lane_scores(df, VARS, train, oot, pats)
    assert {ents[i] for i in np.flatnonzero(lane > 0)} == planted
    assert lane[train].max() == 0.0
    for status in ("benign", "watch", "retired"):
        quiet = pr.pattern_lane_scores(df, VARS, train, oot, {"P-0001": {**pats["P-0001"], "status": status}})
        assert quiet.max() == 0.0


def test_main_lane_fills_reserved_places_with_missed_pattern_entities_and_is_inert_without_register(tmp_path, monkeypatch):
    import main
    from types import SimpleNamespace

    df, train, oot, ents, planted = _panel()
    frame = df.assign(entity_id=ents)
    schema = SimpleNamespace(entity_col="entity_id", time_col="period", target_col=None)
    fused = np.zeros(len(df))
    fused[400:] = np.linspace(0.0, 1.0, 40)           # OOT entities E0..E39 ranked by position; planted ones are the top 10
    fused[400:410] = np.linspace(2.0, 3.0, 10)        # ten ordinary entities hold the top places
    models = {"fusion": (None, fused.copy(), {}, None, [])}
    log = logging.getLogger("t")
    cfg = SimpleNamespace(pattern_lane_share=0.5)
    monkeypatch.setattr(pr.paths, "PATTERN_REGISTRY_PATH", str(tmp_path / "none.jsonl"))
    main._apply_pattern_lane(cfg, models, frame, schema, train, oot, log)
    assert np.array_equal(models["fusion"][1], fused) and "pattern_lane" not in models["fusion"][2]
    reg = tmp_path / "reg.jsonl"
    pr.append_record(str(reg), _record(), now=NOW)
    monkeypatch.setattr(pr.paths, "PATTERN_REGISTRY_PATH", str(reg))
    main._apply_pattern_lane(cfg, models, frame, schema, train, oot, log)
    picked = set(models["fusion"][2]["pattern_lane"]["entities"])
    k = int(np.ceil(40 * 0.05))                         # P95 of 40 entities = 2 places, half reserved
    assert len(picked) == round(0.5 * k) == 1 and picked <= planted
    # a damaged register never stops the run and leaves the queue as it was
    reg.write_text("garbage\n", encoding="utf-8")
    before = models["fusion"][1].copy()
    main._apply_pattern_lane(cfg, models, frame, schema, train, oot, log)
    assert np.array_equal(models["fusion"][1], before)


def test_lane_is_on_by_default_and_validated():
    import main
    assert main.PipelineConfig().pattern_lane_share == 0.1
    args = main.build_arg_parser().parse_args([])
    assert main.config_from_args(args).pattern_lane_share == 0.1
    off = main.build_arg_parser().parse_args(["--pattern-lane-share", "0"])
    assert main.config_from_args(off).pattern_lane_share == 0.0
    with pytest.raises(ValueError, match="pattern_lane_share"):
        main._enforce_model_training_contract(main.PipelineConfig(pattern_lane_share=0.9))


# ---- golden set ------------------------------------------------------------------------------------------
def test_golden_check_counts_confirmed_entities_present_in_the_window(tmp_path):
    labels = tmp_path / "reviewed_labels.csv"
    pd.DataFrame({"entity_id": ["A", "B", "C", "D", "Z"], "codmes": "202406",
                  "target": ["1", "1", "1", "0", "1"],
                  "label_status": ["confirmed", "confirmed", "uncertain", "confirmed", "confirmed"]}).to_csv(labels, index=False)
    out = pr.golden_check(str(labels), oot_entities=["A", "B", "C", "D"], queue_entities=["A", "D"])
    assert (out["n_golden"], out["n_present"], out["n_in_queue"], out["missing"]) == (3, 2, 1, ["B"])
    assert out["capture"] == pytest.approx(0.5)
    assert pr.golden_check(str(tmp_path / "none.csv"), ["A"], ["A"])["status"] == "no_labels"


def test_register_and_set_status_print_what_the_lane_will_do(tmp_path, capsys):
    base = ["--registry", str(tmp_path / "reg.jsonl")]
    cli.main(base + ["register", "--name", "Ruleteo", "--status", "confirmed", "--variables", "a,b",
                     "--decided-by", "Ana Perez", "--reason", REASON])
    assert "Carril de patrones" in capsys.readouterr().out
    cli.main(base + ["set-status", "P-0001", "benign", "--decided-by", "Ana Perez", "--reason", "Revisado de nuevo"])
    assert "no lo promueve" in capsys.readouterr().out
