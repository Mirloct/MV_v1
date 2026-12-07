"""Null/zero collision, seasonal months and the inert `target` column, on constructed panels."""
import logging

import numpy as np
import pandas as pd
import pytest

from src.evaluation import drift_monitor as dm
from src.evaluation import missing_zero as mz


def _train(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ratio = rng.uniform(0.5, 2.0, n)
    ratio[:300] = np.nan          # 30% "no data" (denominator null)
    ratio[300:400] = 0.0          # 10% real zeros
    rare = rng.uniform(0.5, 2.0, n)
    rare[:5] = np.nan             # 0.5% null, no zeros
    return pd.DataFrame({"ratio": ratio, "rare": rare, "clean": rng.normal(0, 1, n)})


def test_ambiguity_is_nulls_over_nulls_plus_real_zeros_and_flags_only_material_columns():
    rows = {r["variable"]: r for r in mz.collision_table(_train(), ["ratio", "rare", "clean"])}
    assert set(rows) == {"ratio", "rare"}                       # a column without nulls is not listed
    assert rows["ratio"]["n_null"] == 300 and rows["ratio"]["n_real_zero"] == 100
    assert rows["ratio"]["ambiguity"] == pytest.approx(0.75)
    assert rows["ratio"]["verdict"] == "material"
    assert rows["rare"]["verdict"] == "minor"                   # 0.5% nulls is below the 1% floor


def test_no_nulls_says_there_is_nothing_to_confuse(tmp_path):
    frame = pd.DataFrame({"a": np.arange(100.0)})
    out = mz.missing_zero_phase(frame, ["a"], np.ones(100, bool), str(tmp_path), logging.getLogger("t"))
    assert out["variables"] == []
    assert "nada que confundir" in (tmp_path / "missing_zero_collision.md").read_text(encoding="utf-8")


def test_phase_writes_both_files_and_never_raises(tmp_path):
    df = _train()
    mask = np.ones(len(df), bool)
    out = mz.missing_zero_phase(df, ["ratio", "rare"], mask, str(tmp_path), logging.getLogger("t"))
    assert out["variables"][0]["variable"] == "ratio"
    assert "material" in (tmp_path / "missing_zero_collision.md").read_text(encoding="utf-8")
    bad = mz.missing_zero_phase(df, ["absent"], mask, str(tmp_path), logging.getLogger("t"))
    assert bad["status"] == "error"


def test_seasonal_overlap_lists_only_declared_months():
    periods = pd.to_datetime(["2026-10-01", "2026-11-01", "2026-12-01"])
    assert dm.seasonal_overlap(periods, [12, 3, 7]) == ["2026-12"]
    assert dm.seasonal_overlap(periods, [3, 7]) == []
    assert dm.seasonal_overlap([], [12]) == []


def test_drift_report_says_when_the_oot_window_is_seasonal(tmp_path):
    frame = pd.DataFrame({"a": np.random.default_rng(0).normal(size=200)})
    mask = np.ones(200, bool)
    dm.drift_phase(frame, ["a"], mask, "r1", str(tmp_path), logging.getLogger("t"), history_path=str(tmp_path / "h.jsonl"),
                   oot_periods=pd.to_datetime(["2026-11-01", "2026-12-01"]), seasonal_months=[12, 3, 7])
    text = (tmp_path / "drift_report.md").read_text(encoding="utf-8")
    assert "Estacionalidad" in text and "2026-12" in text
    dm.drift_phase(frame, ["a"], mask, "r2", str(tmp_path), logging.getLogger("t"), history_path=str(tmp_path / "h.jsonl"),
                   oot_periods=pd.to_datetime(["2026-09-01"]), seasonal_months=[12, 3, 7])
    assert "ninguno cae" in (tmp_path / "drift_report.md").read_text(encoding="utf-8")


def test_config_file_accepts_months_and_rejects_nonsense(tmp_path):
    import main
    from src.utils.config_file import apply_config_file

    good = tmp_path / "a.yaml"
    good.write_text("data:\n  seasonal_months: [12, 3, 7]\n", encoding="utf-8")
    config = main.PipelineConfig()
    assert config.seasonal_months == ()
    apply_config_file(config, str(good))
    assert config.seasonal_months == (12, 3, 7)
    bad = tmp_path / "b.yaml"
    bad.write_text("data:\n  seasonal_months: [13]\n", encoding="utf-8")
    with pytest.raises(Exception, match="seasonal_months"):
        apply_config_file(main.PipelineConfig(), str(bad))


def test_an_inline_target_column_is_never_a_model_input():
    """The real mart carries a `target` reference column: it must stay out of every feature set."""
    from types import SimpleNamespace

    from src.data.loader import key_columns
    from src.evaluation.pattern_dominance import _numeric_columns

    df = pd.DataFrame({"codmes": [1, 2], "codclavepartycli": ["a", "b"], "target": [0, 1], "monto": [1.0, 2.0]})
    schema = SimpleNamespace(entity_col="codclavepartycli", time_col="codmes", target_col="target",
                             identification_columns=(), excluded_feature_columns=())
    assert "target" in key_columns(schema)
    assert _numeric_columns(df, schema) == ["monto"]
