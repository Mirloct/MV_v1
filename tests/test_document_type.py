"""Identity-document type (Pablo's codebook, 2026-12-05): each test fails if the field is mishandled.

* a column that arrives as integers must reach the model as categories, not as a quantity;
* 7/L are fictitious IDs and a/b are guardian/representative IDs, never the holder's own document;
* a code outside the codebook (including a different letter case) is reported, not guessed;
* the error taxonomy shows when the queue over-represents fictitious IDs.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from src.data.document_type import document_group, normalise_document_type, summarise_document_types


def test_integer_and_float_codes_become_text_and_letters_are_kept_exactly():
    s = pd.Series([1, 2.0, " 6 ", "L", "a", "b", None, np.nan])
    out = normalise_document_type(s)
    assert out.tolist()[:6] == ["1", "2", "6", "L", "a", "b"]
    assert out.iloc[6:].isna().all()
    assert not pd.api.types.is_numeric_dtype(out)


def test_groups_follow_the_codebook():
    s = pd.Series(["1", "2", "3", "4", "5", "6", "7", "L", "a", "b"])
    assert document_group(s).tolist() == (["identidad"] * 4 + ["tributario"] * 2
                                         + ["ficticio"] * 2 + ["tutor_representante"] * 2)


@pytest.mark.parametrize("code", ["8", "0", "l", "A", "B", "x"])
def test_codes_outside_the_codebook_are_unknown_not_guessed(code):
    df = pd.DataFrame({"e": [1, 2], "doc": ["1", code]})
    summary = summarise_document_types(df, "doc", "e")
    assert summary.unknown_codes == {code: 1}
    assert summary.rows_by_group == {"identidad": 1, "desconocido": 1}


def test_summary_counts_entities_with_fictitious_and_guardian_ids():
    df = pd.DataFrame({"e": [1, 1, 2, 3, 4], "doc": ["7", "7", "L", "a", 1]})
    summary = summarise_document_types(df, "doc", "e")
    assert summary.entities_by_group == {"ficticio": 2, "identidad": 1, "tutor_representante": 1}
    assert summary.rows_by_group["ficticio"] == 3


def _panel(n=60, months=4):
    rng = np.random.default_rng(0)
    rows = [{"e": i, "t": pd.Timestamp("2024-01-01") + pd.DateOffset(months=m),
             "doc": int(rng.integers(1, 7)), "x": rng.normal()} for i in range(n) for m in range(months)]
    return pd.DataFrame(rows)


def test_declared_column_reaches_the_model_as_categories_not_as_a_number():
    import main
    from src.data.loader import PanelSchema
    from src.preprocessing.pipeline import fit_transform_panel

    schema = PanelSchema(entity_col="e", time_col="t", target_col=None)
    undeclared = _panel()
    _X, _k, names = fit_transform_panel(undeclared, schema, numeric_transform="standard", add_panel_features=False)
    assert "num__doc" in names                       # the defect: an integer code scaled as a quantity

    declared = _panel()
    config = main.PipelineConfig()
    config.document_type_column = "doc"
    main._apply_document_type(config, declared, schema, logging.getLogger("t"))
    _X, _k, names = fit_transform_panel(declared, schema, numeric_transform="standard", add_panel_features=False)
    assert "num__doc" not in names
    assert {n for n in names if n.startswith("cat__doc")} >= {f"cat__doc_{c}" for c in "123456"}


def test_unknown_codes_warn_and_a_missing_declared_column_stops_the_run(caplog):
    import main
    from src.data.loader import PanelSchema

    schema = PanelSchema(entity_col="e", time_col="t", target_col=None)
    config = main.PipelineConfig()
    config.document_type_column = "doc"
    df = pd.DataFrame({"e": [1, 2, 3], "t": [1, 1, 1], "doc": ["1", "Z", "a"]})
    with caplog.at_level(logging.WARNING):
        summary = main._apply_document_type(config, df, schema, logging.getLogger("t"))
    assert summary["unknown_codes"] == {"Z": 1}
    assert any("fuera del diccionario" in r.getMessage() for r in caplog.records)

    config.document_type_column = "tipdoc"
    with pytest.raises(ValueError, match="tipdoc"):
        main._apply_document_type(config, df, schema, logging.getLogger("t"))
    config.document_type_column = ""
    assert main._apply_document_type(config, df, schema, logging.getLogger("t")) is None


def test_the_declared_mart_column_is_skipped_on_the_synthetic_panel_and_required_on_a_real_one(caplog):
    """configs/pipeline.yaml declares the mart's column (ledger 12.3); the synthetic smoke run has none."""
    import main
    from src.data.loader import PanelSchema
    from src.utils.config_file import apply_config_file

    config = main.PipelineConfig()
    apply_config_file(config, "configs/pipeline.yaml")
    assert config.document_type_column == "tippartyidentificacion"
    df = pd.DataFrame({"e": [1, 2], "t": [1, 1], "x": [0.1, 0.2]})
    synthetic = PanelSchema(entity_col="e", time_col="t", target_col=None, is_synthetic=True)
    with caplog.at_level(logging.WARNING):
        assert main._apply_document_type(config, df, synthetic, logging.getLogger("t")) is None
    assert any("tippartyidentificacion" in r.getMessage() for r in caplog.records)
    real = PanelSchema(entity_col="e", time_col="t", target_col=None)
    with pytest.raises(ValueError, match="tippartyidentificacion"):
        main._apply_document_type(config, df, real, logging.getLogger("t"))


def test_config_file_key_sets_the_column(tmp_path):
    import main
    from src.utils.config_file import apply_config_file

    cfg = tmp_path / "p.yaml"
    cfg.write_text("data:\n  document_type_column: tipdoc\n", encoding="utf-8")
    config = main.PipelineConfig()
    apply_config_file(config, str(cfg), frozenset())
    assert config.document_type_column == "tipdoc"


def test_taxonomy_shows_a_queue_that_over_represents_fictitious_ids():
    from src.evaluation.error_taxonomy import TaxonomyInputs, entity_view, taxonomy_table

    n = 200
    doc = np.where(np.arange(n) < 20, "7", "1")              # 10% fictitious IDs
    score = np.where(doc == "7", 5.0, 0.0) + np.random.default_rng(1).normal(size=n)
    inp = TaxonomyInputs(entity=np.array([f"e{i}" for i in range(n)]), period=np.zeros(n), score=score,
                         history=np.full(n, 8), missing_share=np.zeros(n), document=doc)
    view = entity_view(inp)
    queue = view.sort_values("score", ascending=False).index[:10]
    table = taxonomy_table(view, queue, [], 0.0)
    row = table[(table.dimension == "document") & (table.category == "ficticio")].iloc[0]
    assert row["lift_queue"] > 5
