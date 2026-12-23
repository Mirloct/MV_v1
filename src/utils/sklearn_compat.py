"""One spelling of the logistic penalty for the scikit-learn versions in use.

Inputs: the inverse strength ``C`` the project reports.
Created: 2026-12-22
"""
from __future__ import annotations


def logistic_regression(c: float, **options):
    """``LogisticRegression`` with inverse strength ``c``; scikit-learn 1.10 replaced ``C`` by ``alpha = 1 / C``."""
    from sklearn.linear_model import LogisticRegression

    strength = {"alpha": 1.0 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
    return LogisticRegression(**strength, **options)
