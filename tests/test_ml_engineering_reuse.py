"""A refused --reuse-trained must say what changed; reuse must survive a new process.

Data sources / inputs: small generated panel and opaque model files; no real data.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — component fingerprints, library versions, cross-process
determinism of the real fitted preprocessor's fingerprint.
"""
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils.reuse_contract import (
    input_fingerprint, runtime_environment, save_contract, validate_contract,
)

ROOT = Path(__file__).resolve().parents[1]
X = np.array([[1., 2.], [3., 8.], [9., 4.]])
NAMES = ["balance", "income"]


@pytest.fixture
def contract(tmp_path):
    models = {"iforest": tmp_path / "iforest.pkl", "vae": tmp_path / "vae.pt"}
    for name, path in models.items():
        path.write_bytes(name.encode())
    manifest = tmp_path / "reuse.json"
    save_contract(manifest, input_fingerprint(X, NAMES, MinMaxScaler().fit(X)), models)
    return manifest, models


def _rewrite(manifest, edit):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    edit(data)
    manifest.write_text(json.dumps(data), encoding="utf-8")


def test_refusal_names_the_preprocessor_and_not_the_unchanged_matrix(contract):
    manifest, models = contract
    with pytest.raises(ValueError) as caught:
        validate_contract(manifest, input_fingerprint(X, NAMES, StandardScaler().fit(X)), models)
    message = str(caught.value)
    assert "Changed component(s): preprocessor_and_config." in message
    assert "matrix" not in message.split("Changed component(s):")[1]


def test_refusal_names_feature_order_when_only_the_order_changed(contract):
    manifest, models = contract
    with pytest.raises(ValueError, match=r"Changed component\(s\): feature_names\."):
        validate_contract(manifest, input_fingerprint(X, NAMES[::-1], MinMaxScaler().fit(X)), models)


def test_scikit_learn_version_change_is_refused_and_names_both_versions(contract):
    manifest, models = contract
    _rewrite(manifest, lambda d: d["environment"].update({"scikit-learn": "0.0.1"}))
    current = runtime_environment()["scikit-learn"]
    with pytest.raises(ValueError, match=rf"scikit-learn 0\.0\.1 -> {current}"):
        validate_contract(manifest, input_fingerprint(X, NAMES, MinMaxScaler().fit(X)), models)


def test_other_library_drift_warns_but_reuse_proceeds(contract, caplog):
    manifest, models = contract
    _rewrite(manifest, lambda d: d["environment"].update({"numpy": "0.0.1"}))
    with caplog.at_level(logging.WARNING, logger="src.utils.reuse_contract"):
        validate_contract(manifest, input_fingerprint(X, NAMES, MinMaxScaler().fit(X)), models)
    assert any("numpy 0.0.1 ->" in r.getMessage() for r in caplog.records)


def test_manifest_written_before_tracking_still_validates_with_a_warning(contract, caplog):
    manifest, models = contract
    _rewrite(manifest, lambda d: [d.pop("environment"), d.pop("components")])
    with caplog.at_level(logging.WARNING, logger="src.utils.reuse_contract"):
        validate_contract(manifest, input_fingerprint(X, NAMES, MinMaxScaler().fit(X)), models)
    assert any("predates library-version tracking" in r.getMessage() for r in caplog.records)
    with pytest.raises(ValueError, match=r"unknown \(manifest written before component tracking\)"):
        validate_contract(manifest, input_fingerprint(X, NAMES, StandardScaler().fit(X)), models)


_FINGERPRINT_SCRIPT = r"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from src.data.loader import load_or_generate_panel
from src.preprocessing.pipeline import fit_transform_panel
from src.utils.reuse_contract import input_fingerprint
df, schema = load_or_generate_panel(data_path=sys.argv[2], n_individuals=40, n_periods=6, seed=3)
times = pd.to_datetime(df[schema.time_col]); fit = (times < times.max()).to_numpy()
X, _, names, pipe = fit_transform_panel(df, schema, fit_mask=fit, return_pipeline=True)
print("FP=" + input_fingerprint(X[fit], names, (pipe, 42, False)))
"""


def _fingerprint_in_new_process(data_path, hash_seed):
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    out = subprocess.run([sys.executable, "-c", _FINGERPRINT_SCRIPT, str(ROOT), str(data_path)],
                         capture_output=True, text=True, encoding="utf-8", env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return [line for line in out.stdout.splitlines() if line.startswith("FP=")][-1]


def test_real_preprocessor_fingerprint_is_identical_in_a_fresh_process(tmp_path):
    # --reuse-trained always runs in a later process than training; string-hash
    # randomisation (PYTHONHASHSEED) must not change the fingerprint, or reuse
    # would be refused forever.
    data_path = tmp_path / "data.csv"
    first = _fingerprint_in_new_process(data_path, 1)
    assert _fingerprint_in_new_process(data_path, 2) == first
