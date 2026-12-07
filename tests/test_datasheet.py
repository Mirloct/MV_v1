"""Per-run datasheet (Gebru et al. 2021): measured composition, pending owner answers, privacy, hook."""
from __future__ import annotations

import json
import logging
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.reporting import datasheet as ds


def _panel(entities=("P_SECRET_1", "P_SECRET_2", "P_SECRET_3"), periods=("2024-01", "2024-02", "2024-03", "2024-04")):
    rows = [{"entity_id": e, "period": p} for e in entities for p in periods]
    df = pd.DataFrame(rows)
    df["balance"] = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, np.nan, np.nan, np.nan, 4.0, 5.0, 6.0]
    df["segment"] = ["a"] * 12
    df["dni"] = range(12)
    return df


def test_profile_measures_known_counts():
    # 3 persons x 4 months, balanced. balance: 3 of 12 missing (0.25); of the 9 observed, 3 are 0.
    p = ds.profile_dataset(_panel(), entity_col="entity_id", time_col="period", identification_columns=("dni",))
    assert (p["rows"], p["entities"], p["periods"]) == (12, 3, 4)
    assert (p["first_period"], p["last_period"]) == ("2024-01", "2024-04")
    assert p["balanced"] is True and p["duplicate_keys"] == 0
    cols = {c["name"]: c for c in p["column_profile"]}
    assert cols["balance"]["missing_rate"] == pytest.approx(0.25)
    assert cols["balance"]["zero_share"] == pytest.approx(3 / 9)
    assert cols["segment"]["zero_share"] is None  # text column: no zero share
    assert (cols["dni"]["role"], cols["entity_id"]["role"]) == ("identificación", "clave")


def test_duplicate_keys_make_the_panel_unbalanced():
    df = _panel()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    p = ds.profile_dataset(df, entity_col="entity_id", time_col="period")
    assert p["duplicate_keys"] == 1 and p["balanced"] is False
    assert (p["rows_per_period_min"], p["rows_per_period_max"]) == (3, 4)


def test_missing_key_columns_are_reported_not_guessed():
    p = ds.profile_dataset(_panel().drop(columns=["period"]), entity_col="entity_id", time_col="period")
    assert p["periods"] is None and p["balanced"] is None
    assert "panel balanceado: —" in ds.render_datasheet(p, ds.build_facts(synthetic=False, repo_root="/nonexistent"),
                                                        run_id="r")


def _real_sheet(tmp_path, **kw):
    p = ds.profile_dataset(_panel(), entity_col="entity_id", time_col="period", identification_columns=("dni",))
    facts = ds.build_facts(synthetic=False, repo_root=str(tmp_path), data_file="/secret/dir/mart.csv",
                           event_supervision={"status": "no_labels_file", "labels": "ROW-LEVEL"}, **kw)
    return p, facts, ds.render_datasheet(p, facts, run_id="run7")


def test_real_mart_sheet_has_every_section_and_marks_owner_answers_pending(tmp_path):
    _, facts, text = _real_sheet(tmp_path)
    positions = [text.index(f"## {t}\n") for t in ds.REQUIRED_SECTIONS]
    assert positions == sorted(positions)
    assert "Datasheet — mart real, corrida `run7`" in text
    assert text.count("**Pendiente**: lo responde el dueño del mart (ledger 10.4") >= 5
    assert "| `balance` | float64 | variable | 25.00% | 33.33% | 7 | pendiente (10.4) |" in text
    assert "MNAR:" not in text and "MCAR 2%" not in text  # generator mechanisms never claimed for the real mart
    assert facts["data_file"] == "mart.csv"  # basename only, no local path


def test_owner_filled_sheet_replaces_pending(tmp_path):
    (tmp_path / "docs" / "datasheets").mkdir(parents=True)
    (tmp_path / "docs" / "datasheets" / "datasheet_real_mart_202611.md").write_text("x", encoding="utf-8")
    _, facts, text = _real_sheet(tmp_path)
    assert facts["owner_sheet"] == "docs/datasheets/datasheet_real_mart_202611.md"
    assert "Pendiente" not in text
    assert "Ver `docs/datasheets/datasheet_real_mart_202611.md` (ficha del dueño)." in text


def test_sheet_never_contains_entity_ids_or_row_level_labels(tmp_path):
    profile, facts, text = _real_sheet(tmp_path)
    ds.write_datasheet(profile, facts, str(tmp_path), run_id="run7")
    stored = (tmp_path / ds.DATASHEET_JSON).read_text(encoding="utf-8")
    for blob in (text, stored):
        assert "P_SECRET" not in blob and "ROW-LEVEL" not in blob and "/secret/dir" not in blob


def test_planted_counts_exclude_clean_rows():
    assert ds.planted_counts(["none", "global", "local", "global", "none"]) == {"global": 2, "local": 1}
    assert ds.planted_counts(None) == {}


def test_synthetic_sheet_cites_marker_ground_truth_and_declared_mechanisms(tmp_path):
    marker = tmp_path / "data.csv.synthetic.json"
    marker.write_text(json.dumps({"generator": "gen", "seed": 7, "n_entities": 3, "n_periods": 4, "n_rows": 12}),
                      encoding="utf-8")
    df = _panel().rename(columns={"balance": "account_balance"})
    p = ds.profile_dataset(df, entity_col="entity_id", time_col="period")
    facts = ds.build_facts(synthetic=True, marker_path=str(marker), label_types=["none", "global", "collective"],
                           repo_root=str(tmp_path))
    text = ds.render_datasheet(p, facts, run_id="r")
    assert "semilla 7, 3 personas × 4 periodos (12 filas)" in text
    assert "2 filas anómalas (collective 1, global 1)" in text
    assert "| `account_balance` | float64 | variable | 25.00% | 33.33% | 7 | MNAR: 1% base, +15% sobre el p95" in text
    assert "Pendiente" not in text  # nothing is owed by a mart owner for generated data


def test_synthetic_sheet_without_marker_says_so(tmp_path):
    p = ds.profile_dataset(_panel(), entity_col="entity_id", time_col="period")
    text = ds.render_datasheet(p, ds.build_facts(synthetic=True, marker_path=str(tmp_path / "nope.json")), run_id="r")
    assert "Marcador de procedencia no legible" in text
    assert "sin archivo de verdad de terreno" in text


def test_generated_panel_matches_its_declared_missingness(tmp_path):
    # End to end on the real generator: MCAR columns realise ~2% missing, the panel is
    # balanced, and the planted counts equal what the ground-truth file holds.
    from src.data.synthetic import MCAR_COLUMNS, generate_synthetic_panel

    res = generate_synthetic_panel(n_individuals=400, n_periods=6, out_path=str(tmp_path / "data.csv"),
                                   ground_truth_path=str(tmp_path / "gt.csv"), seed=3)
    df = pd.read_csv(res.out_path)
    gt = pd.read_parquet(res.ground_truth_path)  # the generator writes parquet whatever the suffix
    p = ds.profile_dataset(df, entity_col="entity_id", time_col="period")
    facts = ds.build_facts(synthetic=True, marker_path=str(tmp_path / "data.csv.synthetic.json"),
                           label_types=gt["anomaly_type"].tolist())
    assert (p["rows"], p["entities"], p["periods"], p["balanced"]) == (2400, 400, 6, True)
    cols = {c["name"]: c for c in p["column_profile"]}
    for col in MCAR_COLUMNS:
        assert 0.01 <= cols[col]["missing_rate"] <= 0.03  # 2% of 2400 rows: ~48 +/- 7
    assert sum(facts["planted"].values()) == int(gt["is_anomaly"].sum()) > 0
    assert facts["marker"]["seed"] == 3


def test_pipeline_hook_records_a_critical_check_when_the_sheet_fails():
    import main

    recorded = []
    real_check = main.observability.check

    def record(**kw):
        recorded.append(kw)
        return real_check(**kw)

    schema = mock.Mock(is_synthetic=False, entity_col="entity_id", time_col="period",
                       identification_columns=(), excluded_feature_columns=())
    with mock.patch("src.reporting.datasheet.write_datasheet", side_effect=OSError("disk full")), \
            mock.patch.object(main.observability, "check", side_effect=record):
        out = main._datasheet_phase(_panel(), schema, main.PipelineConfig(), "r1", label_types=None,
                                    event_supervision=None, row_filter=None, logger=logging.getLogger("t"))
    assert out == (None, None)
    assert [(c["name"], c["severity"], c["passed"]) for c in recorded] == \
        [("artifact.datasheet_written", "critical", False)]


def test_pipeline_hook_writes_the_sheet(tmp_path):
    import main

    schema = mock.Mock(is_synthetic=False, entity_col="entity_id", time_col="period",
                       identification_columns=("dni",), excluded_feature_columns=())
    with mock.patch.object(main, "REPORTS_DIR", str(tmp_path)):
        path, owner = main._datasheet_phase(_panel(), schema, main.PipelineConfig(), "r2", label_types=None,
                                            event_supervision={"status": "loaded"}, row_filter={"n_rows_dropped": 2,
                                            "n_rows_before": 14, "cutoff": 0.9}, logger=logging.getLogger("t"))
    text = open(path, encoding="utf-8").read()
    assert "2 de 14 filas excluidas (umbral 0.900)" in text
    assert "`dni` (identificación)" in text
