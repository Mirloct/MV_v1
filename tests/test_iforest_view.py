"""The Isolation Forest sees imputed source values, not the VAE's Gaussianised ones.

Data sources / inputs: small generated panel and hand-built columns; no real data.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — IForestView ("untransformed" default, "shared" opt-out)
and its per-run tail-compression diagnostic.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_or_generate_panel
from src.models.iforest import IsolationForestDetector
from src.preprocessing.iforest_view import IForestView, view_diagnostics
from src.preprocessing.pipeline import fit_transform_panel


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    path = tmp_path_factory.mktemp("panel") / "data.csv"
    df, schema = load_or_generate_panel(data_path=str(path), n_individuals=60, n_periods=6, seed=5)
    times = pd.to_datetime(df[schema.time_col])
    fit = (times < times.max()).to_numpy()
    X, _keys, names, pipe = fit_transform_panel(df, schema, fit_mask=fit, return_pipeline=True)
    return df, X, names, pipe, fit


def test_untransformed_numeric_columns_equal_the_source_values(fitted):
    df, X, names, pipe, _ = fitted
    view = IForestView("untransformed").fit(pipe, names)
    X_if = view.transform(df, X)
    column = view.feature_names_.index("num__income")
    # Known by construction: the default imputer fills NaN with 0, nothing else changes.
    np.testing.assert_allclose(X_if[:, column], df["income"].fillna(0.0).to_numpy(), rtol=0, atol=1e-9)


def test_shared_view_is_the_old_matrix_without_one_hot(fitted):
    df, X, names, pipe, _ = fitted
    X_if = IForestView("shared").fit(pipe, names).transform(df, X)
    keep = [i for i, n in enumerate(names) if not n.startswith("cat__")]
    dense = X.toarray() if hasattr(X, "toarray") else X
    np.testing.assert_array_equal(np.asarray(X_if.toarray() if hasattr(X_if, "toarray") else X_if),
                                  dense[:, keep])


def test_non_numeric_columns_are_identical_in_both_views(fitted):
    df, X, names, pipe, _ = fitted
    a = IForestView("untransformed").fit(pipe, names)
    shared = IForestView("shared").fit(pipe, names).transform(df, X)
    untransformed = a.transform(df, X)
    shared = shared.toarray() if hasattr(shared, "toarray") else shared
    other = [i for i, n in enumerate(a.feature_names_) if not n.startswith("num__")]
    assert other, "fixture must have bool/cyclical columns for this test to mean anything"
    np.testing.assert_array_equal(untransformed[:, other], shared[:, other])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_planted_extreme_ranks_higher_untransformed_than_after_yeo_johnson(seed):
    # Oracle by construction: row 0 is 50x the 99th percentile of one heavy-tailed
    # (lognormal) column, ordinary elsewhere. The forest finds it in the top 1%
    # on the raw values; Yeo-Johnson pulls it toward the bulk and it drops.
    # Measured ranks (seeds 0-2): raw 19/6/8, YJ 618/144/18 of 2,000.
    from sklearn.preprocessing import PowerTransformer

    rng = np.random.default_rng(seed)
    bulk = rng.lognormal(mean=0.0, sigma=1.0, size=(2000, 6))
    bulk[0, 0] = 50 * np.percentile(bulk[:, 0], 99)
    raw_rank = _rank_of_row0(bulk)
    assert raw_rank <= 20                                  # top 1% of 2,000
    assert _rank_of_row0(PowerTransformer().fit_transform(bulk)) > raw_rank


def _rank_of_row0(X):
    det = IsolationForestDetector(random_state=3, n_estimators=200, max_samples=256)
    det.fit(X)
    scores = det.score_samples(X)          # higher = more anomalous in this project
    return int((scores > scores[0]).sum()) + 1


def test_diagnostic_reports_compression_below_one_for_yeo_johnson(fitted):
    df, X, names, pipe, fit = fitted
    shared = IForestView("shared").fit(pipe, names).transform(df, X)
    view = IForestView("untransformed").fit(pipe, names)
    diag = view_diagnostics(shared[fit], view.transform(df, X)[fit], view.feature_names_)
    assert diag["n_numeric"] == sum(n.startswith("num__") for n in view.feature_names_)
    assert diag["median_compression_ratio"] < 1.0


def test_diagnostic_is_one_when_the_views_are_the_same(fitted):
    df, X, names, pipe, fit = fitted
    view = IForestView("untransformed").fit(pipe, names)
    m = view.transform(df, X)[fit]
    assert view_diagnostics(m, m, view.feature_names_)["median_compression_ratio"] == pytest.approx(1.0)


def test_unknown_view_is_refused_with_the_allowed_values():
    with pytest.raises(ValueError, match="untransformed.*shared"):
        IForestView("robust")
