"""Regression tests for the anti-leakage checklist (docs/leakage_free_pipeline.md).

The suite that guarded these guarantees was deleted on 2026-08-22 (commit
c54c4d4) and never rebuilt; the doc still lists its test names. These tests
restore the core guarantees with oracles independent of the implementation:
perturbing data the estimators must NOT see cannot change what they learned.
"""
import numpy as np
import pandas as pd

from src.data import PanelSchema
from src.evaluation.splits import chronological_split
from src.preprocessing import fit_transform_panel


def _panel(n_ent=30, n_per=12, seed=0):
    rng = np.random.default_rng(seed)
    periods = pd.date_range("2025-01-01", periods=n_per, freq="MS")
    df = pd.DataFrame([(f"E{e:02d}", p) for e in range(n_ent) for p in periods], columns=["entity_id", "period"])
    # Names matter: panel features only use _DEFAULT_PANEL_FEATURE_COLS (see review R-11).
    df["account_balance"] = rng.lognormal(8, 1, len(df))
    df["monthly_transactions_amount"] = rng.gamma(2.0, 300.0, len(df))
    df["channel"] = rng.choice(["app", "web", "branch"], len(df))
    return df


def _schema():
    return PanelSchema(time_col="period", entity_col="entity_id", target_col=None)


def test_split_is_a_strictly_ordered_partition():
    df = _panel()
    s = chronological_split(df, time_col="period", n_val_periods=2, n_test_periods=2, n_oot_periods=2)
    blocks = [s.train_mask, s.val_mask, s.test_mask, s.oot_mask]
    assert (np.sum(blocks, axis=0) == 1).all()                       # every row exactly once
    last = [df.loc[m, "period"].max() for m in blocks]
    first = [df.loc[m, "period"].min() for m in blocks]
    assert all(last[i] < first[i + 1] for i in range(3))              # strictly later blocks


def test_estimated_stage_ignores_every_non_train_row():
    """Train-row features must be identical whatever the val/test/OOT values are."""
    df = _panel()
    s = chronological_split(df, time_col="period", n_val_periods=2, n_test_periods=2, n_oot_periods=2)
    X1, _, names1 = fit_transform_panel(df, _schema(), fit_mask=s.train_mask, random_state=0)
    shocked = df.copy()
    future = ~s.train_mask
    shocked.loc[future, ["account_balance", "monthly_transactions_amount"]] *= 1000.0               # a massive future shift
    shocked.loc[future, "channel"] = "new_future_channel"              # an unseen category
    X2, _, names2 = fit_transform_panel(shocked, _schema(), fit_mask=s.train_mask, random_state=0)
    assert names1 == names2                                            # no category learned from the future
    np.testing.assert_allclose(np.asarray(X1)[s.train_mask], np.asarray(X2)[s.train_mask], rtol=1e-6)


def test_fitting_on_everything_would_change_train_rows():
    """Control for the test above: the oracle can detect leakage when it exists."""
    df = _panel()
    s = chronological_split(df, time_col="period", n_val_periods=2, n_test_periods=2, n_oot_periods=2)
    shocked = df.copy()
    shocked.loc[~s.train_mask, ["account_balance", "monthly_transactions_amount"]] *= 1000.0
    X1, _, _ = fit_transform_panel(df, _schema(), fit_mask=None, random_state=0)
    X2, _, _ = fit_transform_panel(shocked, _schema(), fit_mask=None, random_state=0)
    assert not np.allclose(np.asarray(X1)[s.train_mask], np.asarray(X2)[s.train_mask])


def test_panel_lags_use_only_the_past():
    """A shock in the last period must not alter any earlier row's lag/diff features."""
    df = _panel()
    s = chronological_split(df, time_col="period", n_val_periods=2, n_test_periods=2, n_oot_periods=2)
    X1, _, names = fit_transform_panel(df, _schema(), fit_mask=s.train_mask, add_panel_features=True,
                                       random_state=0)
    shocked = df.copy()
    last = shocked["period"] == shocked["period"].max()
    shocked.loc[last, "account_balance"] *= 50.0
    X2, _, _ = fit_transform_panel(shocked, _schema(), fit_mask=s.train_mask, add_panel_features=True,
                                   random_state=0)
    earlier = ~last.to_numpy()
    assert any("lag" in n for n in names)
    np.testing.assert_allclose(np.asarray(X1)[earlier], np.asarray(X2)[earlier], rtol=1e-6)
