"""One run per group: who goes to which run, what stops it, and that nothing is shared with main.py.

Inputs: hand-built panels whose split is known by construction; temporary config files.
Created: 2026-12-28
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import main_por_grupos
from main import PipelineConfig
from src.data import PanelSchema, model_groups as mg
from src.utils import paths
from src.utils.config_file import ConfigFileError, apply_config_file

ROOT = Path(__file__).resolve().parents[1]
MONTHS = pd.to_datetime(["2026-09-01", "2026-10-01", "2026-11-01"])
LOG = logging.getLogger("t")


def _panel(**values):
    """One person per keyword, with the group value of each of the three months."""
    return pd.DataFrame([{"id": p, "month": m, "grupo": v, "saldo": 1.0}
                         for p, per_month in values.items() for m, v in zip(MONTHS, per_month)])


def _config(**over):
    base = {"group_column": "grupo", "model_groups": (("uno", ("A",)), ("dos", ("B", "C")))}
    return PipelineConfig(**{**base, **over})


def _schema(synthetic=False):
    return PanelSchema(time_col="month", entity_col="id", target_col=None, is_synthetic=synthetic)


def _people(df, group, name):
    return set(df.loc[group == name, "id"])


def test_a_person_who_changes_group_goes_whole_to_the_group_of_the_last_informed_month():
    df = _panel(p1="AAA", p2="BBC", p3="AAB", p4=["B", "A", None])
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)     # the file order must not decide
    group, counts = mg.check_groups(_config(), df, _schema())
    assert _people(df, group, "uno") == {"p1", "p4"} and _people(df, group, "dos") == {"p2", "p3"}
    assert counts["changed_group"] == 2          # p3 and p4; p2 moves inside group "dos"
    assert counts["groups"] == {"uno": {"people": 2, "rows": 6}, "dos": {"people": 2, "rows": 6}}


def test_integers_read_as_decimals_because_of_an_empty_cell_still_match():
    df = _panel(p1=[1, 1, 1], p2=[2, 2, None])
    assert df["grupo"].dtype == float
    group, _ = mg.check_groups(_config(model_groups=(("uno", ("1",)), ("dos", ("2",)))), df, _schema())
    assert _people(df, group, "uno") == {"p1"} and _people(df, group, "dos") == {"p2"}


def test_people_without_a_group_stop_the_run_or_are_left_out_and_counted():
    df = _panel(p1="AAA", p2="BBB", p3="ZZZ", p4=[None, None, None])
    with pytest.raises(mg.ModelGroupError, match=r"2 personas.*'Z': 1"):
        mg.check_groups(_config(), df, _schema())
    group, counts = mg.check_groups(_config(group_unassigned="exclude"), df, _schema())
    assert counts["unassigned_people"] == 2 and counts["unassigned_values"] == {"Z": 1, "(vacío)": 1}
    assert _people(df, group, "uno") | _people(df, group, "dos") == {"p1", "p2"}


@pytest.mark.parametrize("over, frame, message", [
    ({"group_column": "Grupo_"}, _panel(p1="AAA", p2="BBB"), "Quisiste decir 'grupo'"),
    ({"group_column": "id"}, _panel(p1="AAA", p2="BBB"), "llave"),
    ({}, _panel(p1="AAA", p2="AAA"), "'dos' no tiene personas"),
    ({}, _panel(p1="AAA", p2="BB"), "'dos' termina en 2026-10-01"),
])
def test_an_unusable_split_stops_and_says_why(over, frame, message):
    with pytest.raises(mg.ModelGroupError, match=message):
        mg.check_groups(_config(**over), frame, _schema())


def test_only_a_synthetic_panel_may_lack_the_column():
    df = _panel(p1="AAA", p2="AAA", p3="AAA", p4="AAA").drop(columns="grupo")
    with pytest.raises(mg.ModelGroupError, match="no existe"):
        mg.check_groups(_config(), df, _schema())
    group, counts = mg.check_groups(_config(), df, _schema(synthetic=True))
    assert counts["rehearsal"] and _people(df, group, "uno") == {"p1", "p3"}


def test_the_phase_keeps_one_group_and_the_column_is_no_longer_a_model_input(monkeypatch):
    df = _panel(p1="AAA", p2="BBB")
    monkeypatch.setattr(paths, "ARTIFACTS_DIR", os.path.join("artifacts", "grupos", "dos"))
    config = _config(model_group="dos", identification_columns=("dni",))
    out, record = mg.apply_model_group_phase(config, df, _schema(), LOG)
    assert set(out["id"]) == {"p2"} and list(out.index) == [0, 1, 2]
    assert config.identification_columns == ("dni", "grupo")
    assert config.past_alerts_dir == "alertas_pasadas/por_grupo"
    assert (record["name"], record["people"], record["people_total"]) == ("dos", 1, 2)


def test_the_normal_run_is_untouched_and_a_group_never_writes_over_it():
    df, config = _panel(p1="ZZZ"), _config()
    out, record = mg.apply_model_group_phase(config, df, _schema(), LOG)
    assert out is df and record is None and config.past_alerts_dir == "alertas_pasadas"
    with pytest.raises(mg.ModelGroupError, match="main_por_grupos.py"):
        mg.apply_model_group_phase(_config(model_group="uno"), _panel(p1="AAA", p2="BBB"), _schema(), LOG)


@pytest.mark.parametrize("body, message", [
    ("{uno: [A]}", "at least two"),
    ("{uno: [A], dos: [A, B]}", "more than one group"),
    ("{uno: [SI], dos: [NO]}", "between quotes"),
    ("{../x: [A], dos: [B]}", "folder names"),
    ("{Uno: [A], uno: [B]}", "folder names"),
    ("{uno: [A], dos: []}", "no values"),
])
def test_bad_definitions_are_refused(tmp_path, body, message):
    path = tmp_path / "p.yaml"
    path.write_text(f"groups:\n  definitions: {body}\n", encoding="utf-8")
    with pytest.raises(ConfigFileError, match=message):
        apply_config_file(PipelineConfig(), str(path))


def test_the_shipped_config_declares_two_groups():
    config = PipelineConfig()
    apply_config_file(config, str(ROOT / "configs" / "pipeline.yaml"))
    assert config.group_column == "grupo_modelo" and config.group_unassigned == "stop"
    assert config.model_groups == (("grupo_1", ("1",)), ("grupo_2", ("2",)))


@pytest.mark.parametrize("root, history", [
    (None, "artifacts"), (os.path.join("artifacts", "passes", "x"), "artifacts"),
    (os.path.join("artifacts", "grupos", "uno"), os.path.join("artifacts", "grupos", "uno")),
])
def test_only_group_runs_keep_their_own_histories(root, history):
    env = {k: v for k, v in os.environ.items() if k != "MV_ARTIFACTS_DIR"}
    code = "from src.utils import paths as p; print(p.DRIFT_HISTORY_PATH, p.PATTERN_HISTORY_PATH, p.PATTERN_REGISTRY_PATH)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**env, **({"MV_ARTIFACTS_DIR": root} if root else {})}).stdout.split()
    assert out == [os.path.join(history, "drift_history.jsonl"), os.path.join(history, "pattern_memory_history.jsonl"),
                   os.path.join("artifacts", "pattern_registry.jsonl")]


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    """main_por_grupos.py over a real CSV, with the training process replaced by a recorder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MV_ARTIFACTS_DIR", raising=False)
    Path(paths.DATA_DIR).mkdir(parents=True)
    _panel(p1="AAA", p2="BBB").rename(columns={"id": "entity_id", "month": "period"}).to_csv(paths.DATA_PATH, index=False)
    Path("c.yaml").write_text("groups:\n  column: grupo\n  definitions: {uno: [A], dos: [B]}\n", encoding="utf-8")
    calls, codes = [], {}

    def fake(command, env):
        name = command[-1]
        calls.append((name, env["MV_ARTIFACTS_DIR"], command[2:-2]))
        return subprocess.CompletedProcess(command, codes.get(name, 0))

    monkeypatch.setattr(main_por_grupos.subprocess, "run", fake)
    return calls, codes


ARGS = ["--config", "c.yaml", "--no-suite"]


def test_each_group_gets_its_own_process_folder_and_the_same_flags(launcher):
    calls, _ = launcher
    assert main_por_grupos.main(ARGS) == 0
    assert calls == [(n, os.path.join("artifacts", "grupos", n), ARGS) for n in ("uno", "dos")]


def test_one_failed_group_does_not_stop_the_other_and_is_reported(launcher):
    calls, codes = launcher
    codes["uno"] = 1
    assert main_por_grupos.main(ARGS) == 1
    assert [c[0] for c in calls] == ["uno", "dos"]
    summary = Path("artifacts/grupos/resumen_grupos.md").read_text(encoding="utf-8")
    assert "| uno | A | 1 | 3 | FALLÓ (código 1)" in summary and "| dos | B | 1 | 3 | terminó" in summary


def test_nothing_is_trained_when_only_reviewing_or_when_the_split_is_wrong(launcher, capsys):
    calls, _ = launcher
    assert main_por_grupos.main([*ARGS, "--solo-revisar"]) == 0
    Path("c.yaml").write_text("groups:\n  column: grupo\n  definitions: {uno: [A], dos: [X]}\n", encoding="utf-8")
    assert main_por_grupos.main(ARGS) == 2
    assert calls == [] and "'B': 1 personas" in capsys.readouterr().out
