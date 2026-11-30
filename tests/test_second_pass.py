"""Second pass: spec validation, application, isolation and the decision log."""
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import PanelSchema
from src.data.loader import key_columns
from src.evaluation import second_pass as sp

ROOT = Path(__file__).resolve().parents[1]
REASON = "Patrón ruleteo ya investigado en la primera pasada."


def _spec(tmp_path, **over):
    base = {"version": 1, "run_label": "sin_ruleteo", "decided_by": "Analista Uno",
            "exclude_variables": [{"name": "amount", "reason": REASON}]}
    base.update(over)
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
    return str(path)


def _panel(n_ent=20, n_per=8):
    rng = np.random.default_rng(0)
    periods = pd.date_range("2025-01-01", periods=n_per, freq="MS")
    df = pd.DataFrame([(f"E{e}", p) for e in range(n_ent) for p in periods], columns=["entity_id", "period"])
    df["amount"] = rng.normal(100, 10, len(df))
    df["count"] = rng.normal(20, 2, len(df))
    df["other"] = rng.normal(5, 1, len(df))
    df.loc[df["entity_id"] == "E0", ["amount", "count"]] *= 12      # the pattern: one entity, all months
    df.loc[(df["entity_id"] == "E1") & (df["period"] == periods[-1]), "amount"] *= 12
    return df


def _schema():
    return PanelSchema(time_col="period", entity_col="entity_id", target_col=None,
                       identification_columns=("puesto",))


def test_example_spec_in_repo_is_valid():
    spec = sp.load_spec(str(ROOT / "configs" / "second_pass.example.yaml"))
    assert spec.run_label == "sin_ruleteo" and spec.exclude_rows[0]["kind"] == "signature"
    assert len(spec.sha256) == 64


@pytest.mark.parametrize("over, fragment", [
    ({"exclude_variables": [{"name": "amount", "reason": "short"}]}, "reason"),
    ({"exclude_variables": [{"name": "amount", "reason": "<POR QUÉ — obligatorio>"}]}, "reason"),
    ({"decided_by": "<NOMBRE>"}, "decided_by"),
    ({"version": 2}, "version"),
    ({"run_label": "../escape"}, "run_label"),
    ({"surprise": 1}, "unknown key"),
    ({"exclude_variables": []}, "excludes nothing"),
    ({"exclude_rows": [{"all_of": [{"column": "amount", "op": ">", "value": 1}],
                        "scope": "queue_only", "reason": REASON}]}, "scope"),
    ({"exclude_rows": [{"all_of": [{"column": "amount", "op": "~", "value": 1}], "reason": REASON}]}, "op"),
    ({"exclude_rows": [{"reason": REASON}]}, "exactly one of"),
])
def test_invalid_specs_fail_before_anything_runs_and_say_why(tmp_path, over, fragment):
    with pytest.raises(sp.SecondPassError, match=fragment):
        sp.load_spec(_spec(tmp_path, **over))


def test_variable_exclusion_is_a_feature_exclusion_not_an_identity(tmp_path):
    schema = _schema()
    df = _panel()
    out, rec = sp.apply_second_pass(df, schema, sp.load_spec(_spec(tmp_path)), np.ones(len(df), bool))
    assert len(out) == len(df) and rec["variables_excluded"] == ["amount"]
    assert schema.excluded_feature_columns == ("amount",)
    assert schema.identification_columns == ("puesto",)          # identity semantics untouched
    assert "amount" in key_columns(schema)


def test_excluded_variable_never_reaches_the_feature_matrix(tmp_path):
    from src.preprocessing import fit_transform_panel

    schema = _schema()
    schema.identification_columns = ()
    df = _panel()
    out, _ = sp.apply_second_pass(df, schema, sp.load_spec(_spec(tmp_path)), np.ones(len(df), bool))
    _X, _keys, names = fit_transform_panel(out, schema, fit_mask=np.ones(len(out), bool))
    assert not any("amount" in n for n in names) and any("count" in n for n in names)


def test_unknown_column_error_suggests_the_close_match(tmp_path):
    spec = sp.load_spec(_spec(tmp_path, exclude_variables=[{"name": "amout", "reason": REASON}]))
    with pytest.raises(sp.SecondPassError, match="amount"):
        sp.apply_second_pass(_panel(), _schema(), spec, np.ones(160, bool))


def test_row_rules_remove_rows_and_expand_to_entity_removes_every_month(tmp_path):
    rule = {"all_of": [{"column": "amount", "op": ">", "value": 600}], "reason": REASON}
    df = _panel()
    out, rec = sp.apply_second_pass(df, _schema(), sp.load_spec(_spec(
        tmp_path, exclude_variables=[], exclude_rows=[rule])), np.ones(len(df), bool))
    assert rec["rows_excluded"] == 9 and rec["entities_excluded_fully"] == 1   # E0 x8 + E1 x1
    assert (out["entity_id"] == "E1").sum() == 7
    out2, rec2 = sp.apply_second_pass(df, _schema(), sp.load_spec(_spec(
        tmp_path, exclude_variables=[], exclude_rows=[{**rule, "expand_to_entity": True}])), np.ones(len(df), bool))
    assert set(out2["entity_id"]).isdisjoint({"E0", "E1"}) and rec2["rows_excluded"] == 16


def test_signature_rule_selects_the_pattern_entity(tmp_path):
    rule = {"signature": {"variables": ["amount", "count"], "min_share": 0.6, "min_z": 4}, "reason": REASON}
    df = _panel()
    # reference must describe normal behaviour: earlier months, pattern entity left out
    train = (df["period"] < df["period"].max()).to_numpy() & (df["entity_id"] != "E0").to_numpy()
    out, rec = sp.apply_second_pass(df, _schema(), sp.load_spec(_spec(
        tmp_path, exclude_variables=[], exclude_rows=[rule])), train)
    assert "E0" not in set(out["entity_id"])
    assert rec["row_rules"][0]["entities_matched"] <= 3


def test_safety_caps_stop_overreaching_rules(tmp_path):
    df = _panel()
    too_much = {"all_of": [{"column": "other", "op": ">", "value": -1e9}], "reason": REASON}
    with pytest.raises(sp.SecondPassError, match="max_excluded_row_share"):
        sp.apply_second_pass(df, _schema(), sp.load_spec(_spec(
            tmp_path, exclude_variables=[], exclude_rows=[too_much])), np.ones(len(df), bool))
    # Dates are matched as dates: "2025-08-01" must hit a datetime64 column.
    one_period = {"all_of": [{"column": "period", "op": "in", "value": [str(df["period"].max().date())]}],
                  "reason": REASON}
    with pytest.raises(sp.SecondPassError, match="empty period"):
        sp.apply_second_pass(df, _schema(), sp.load_spec(_spec(
            tmp_path, exclude_variables=[], exclude_rows=[one_period], max_excluded_row_share=0.9)),
            np.ones(len(df), bool))


def test_phase_refuses_to_write_into_first_pass_artifacts(tmp_path, monkeypatch):
    from src.utils import paths

    monkeypatch.setattr(paths, "ARTIFACTS_DIR", paths.DEFAULT_ARTIFACTS_DIR)

    class Cfg:
        second_pass_spec = _spec(tmp_path)
    with pytest.raises(sp.SecondPassError, match="second_pass.py"):
        sp.apply_second_pass_phase(Cfg(), _panel(), _schema(), logging.getLogger("t"))


def test_phase_is_a_no_op_without_spec():
    class Cfg:
        second_pass_spec = None
    df = _panel()
    out, entry = sp.apply_second_pass_phase(Cfg(), df, _schema(), logging.getLogger("t"))
    assert out is df and entry is None


def test_phase_applies_logs_and_appends_history(tmp_path, monkeypatch):
    from src.utils import paths

    monkeypatch.setattr(paths, "ARTIFACTS_DIR", str(tmp_path / "passes" / "sin_ruleteo"))
    monkeypatch.setattr(paths, "REPORTS_DIR", str(tmp_path / "passes" / "sin_ruleteo" / "reports"))
    monkeypatch.setattr(paths, "MODELING_DECISIONS_JSONL", str(tmp_path / "decisions.jsonl"))
    monkeypatch.setattr(paths, "MODELING_DECISIONS_MD", str(tmp_path / "decisions.md"))

    class Cfg:
        second_pass_spec = _spec(tmp_path)
        n_val_periods, n_test_periods, n_oot_periods = 1, 1, 1
        data_path = str(tmp_path / "missing.csv")
    for _ in range(2):
        out, entry = sp.apply_second_pass_phase(Cfg(), _panel(), _schema(), logging.getLogger("t"))
    lines = (tmp_path / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["decided_by"] == "Analista Uno"
    md = (tmp_path / "decisions.md").read_text(encoding="utf-8")
    assert md.count("sin_ruleteo") >= 2 and REASON in md
    assert (tmp_path / "passes" / "sin_ruleteo" / "reports" / "second_pass_decision.json").is_file()


def test_entrypoint_rejects_bad_label_before_running(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 1\nrun_label: '../x'\n", encoding="utf-8")
    proc = subprocess.run([sys.executable, str(ROOT / "second_pass.py"), "--spec", str(bad)],
                          capture_output=True, text=True, cwd=tmp_path, timeout=120,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode != 0 and "run_label" in proc.stderr
    assert not (tmp_path / "artifacts").exists()


def test_entrypoint_refuses_model_reuse_flags():
    sys.path.insert(0, str(ROOT))
    import second_pass

    with pytest.raises(SystemExit, match="refits"):
        second_pass._forward_argv("s.yaml", ["--reuse-trained"])
    assert second_pass._forward_argv("s.yaml", ["--quick"]) == ["--quick", "--second-pass-spec", "s.yaml"]
