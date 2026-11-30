"""Nullable boolean inputs (pd.NA) must be scored as missing, not crash preprocessing.

Data sources / inputs: small generated panel; no real data.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — pd.NA in a boolean column raised TypeError in _to_float32.
"""
import numpy as np
import pandas as pd

from src.data.loader import load_or_generate_panel
from src.preprocessing.mixed_view import MixedViewBuilder, MixedViewConfig, categorical_sources
from src.preprocessing.pipeline import _to_float32, fit_transform_panel


def test_to_float32_turns_pd_na_into_nan_and_keeps_values():
    frame = pd.DataFrame({"flag": pd.array([True, pd.NA, False], dtype="boolean")})
    out = _to_float32(frame)
    assert out.dtype == np.float32
    assert out[0, 0] == 1.0 and out[2, 0] == 0.0 and np.isnan(out[1, 0])


def test_oot_row_with_pd_na_boolean_is_scored_as_missing(tmp_path):
    df, schema = load_or_generate_panel(data_path=str(tmp_path / "data.csv"),
                                        n_individuals=40, n_periods=13, seed=3)
    times = pd.to_datetime(df[schema.time_col])
    fit_mask = (times < times.max()).to_numpy()
    X, _keys, names, pipe = fit_transform_panel(df, schema, fit_mask=fit_mask, return_pipeline=True)
    view = MixedViewBuilder(MixedViewConfig())
    view.fit_transform(df, X, names, fit_mask, categorical_sources(df, schema))
    later = df.copy()
    later["is_digital_active"] = later["is_digital_active"].astype("boolean")
    later.loc[~fit_mask, "is_digital_active"] = pd.NA
    X_later = pipe.transform(later)
    X_later = X_later.toarray() if hasattr(X_later, "toarray") else np.asarray(X_later, dtype=float)
    column = names.index("bool__is_digital_active")
    assert np.isnan(X_later[~fit_mask, column]).all()
    assert not np.isnan(X_later[fit_mask, column]).any()
    assert np.isfinite(view.transform(later, X_later)).all()   # VAE binary block: neutral value
