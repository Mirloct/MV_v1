"""Text columns must reach the models whatever pandas string dtype they arrive in.

Data sources / inputs: small generated panel; no real data.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — StringDtype columns were silently dropped by
``remainder="drop"``; pandas 3 ``str`` columns were invisible to time-column
inference; pandas 4 would drop every inferred text column (Pandas4Warning).
"""
import logging
import warnings

import numpy as np
import pandas as pd
import pytest

from src.data.loader import _infer_time_col, load_or_generate_panel
from src.preprocessing.mixed_view import categorical_sources
from src.preprocessing.pipeline import fit_transform_panel

_PANDAS4_WARNING = getattr(pd.errors, "Pandas4Warning", None)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    path = tmp_path_factory.mktemp("panel") / "data.csv"
    df, schema = load_or_generate_panel(data_path=str(path), n_individuals=40, n_periods=6, seed=3)
    return df, schema


def _levels(df, column):
    return sorted(df[column].dropna().astype(str).unique())


@pytest.mark.parametrize("dtype", ["string", "category", "object"])
def test_every_text_dtype_is_one_hot_encoded_with_one_column_per_level(panel, dtype):
    df, schema = panel
    df = df.copy()
    df["region"] = df["region"].astype(dtype)
    _, _, names = fit_transform_panel(df, schema)
    encoded = sorted(n for n in names if n.startswith("cat__region_"))
    # Known by construction: one dummy per distinct region level in the panel.
    assert encoded == [f"cat__region_{level}" for level in _levels(df, "region")]


def test_pyarrow_backed_strings_reach_the_vae_categorical_sources(panel):
    pytest.importorskip("pyarrow")
    df, schema = panel
    df = df.copy()
    df["segment"] = df["segment"].astype("string[pyarrow]")
    assert "segment" in categorical_sources(df, schema)


def test_a_column_no_branch_handles_is_named_in_a_warning(panel, caplog):
    df, schema = panel
    df = df.copy()
    df["tiempo_en_cola"] = pd.to_timedelta(np.arange(len(df)), unit="D")
    with caplog.at_level(logging.WARNING):
        _, _, names = fit_transform_panel(df, schema)
    assert not any("tiempo_en_cola" in n for n in names)
    dropped = [r.getMessage() for r in caplog.records if "DROPPED" in r.getMessage()]
    assert len(dropped) == 1 and "tiempo_en_cola" in dropped[0]


def test_no_warning_when_every_column_is_routed(panel, caplog):
    df, schema = panel
    with caplog.at_level(logging.WARNING):
        fit_transform_panel(df, schema)
    assert not [r for r in caplog.records if "DROPPED" in r.getMessage()]


@pytest.mark.skipif(_PANDAS4_WARNING is None, reason="pandas < 3 has no Pandas4Warning")
def test_preprocessing_raises_no_pandas4_deprecation(panel):
    df, schema = panel
    with warnings.catch_warnings():
        warnings.simplefilter("error", _PANDAS4_WARNING)
        fit_transform_panel(df, schema)


@pytest.mark.parametrize("dtype", ["string", "object"])
def test_time_column_without_a_name_hint_is_inferred_from_text_dates(dtype):
    df = pd.DataFrame({
        "cliente": pd.Series(["a", "b", "c", "d"], dtype=dtype),
        "corte": pd.Series(["2024-01-31", "2024-02-29", "2024-03-31", "2024-04-30"], dtype=dtype),
        "saldo": [1.0, 2.0, 3.0, 4.0],
    })
    assert _infer_time_col(df, logging.getLogger("test")) == "corte"


def test_numeric_column_arriving_as_text_is_named_in_a_warning(panel, caplog):
    df, schema = panel
    df = df.copy()
    df["income"] = df["income"].round(2).astype(str)   # amounts exported as text
    with caplog.at_level(logging.WARNING):
        fit_transform_panel(df, schema)
    flagged = [r.getMessage() for r in caplog.records if "ONE-HOT ENCODED" in r.getMessage()]
    assert len(flagged) == 1 and "'income'" in flagged[0]
    assert "'region'" not in flagged[0]          # genuine categoricals are not flagged
