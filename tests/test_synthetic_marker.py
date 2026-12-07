"""Synthetic-provenance marker vs a real panel copied over the same file.

The handover a tester follows is: run once with no CSV (the generator writes
``data.csv``, its marker and ``ground_truth.parquet``), then copy the real
panel over ``data.csv``. The marker is matched by file NAME, so before
2026-12-07 the real panel kept reading as synthetic (tuned parameters routed to
``_dev``) and was scored against the replaced panel's planted labels.
"""
import json
import os

import pandas as pd
import pytest

from src.data.loader import load_or_generate_panel
from src.utils import paths


@pytest.fixture()
def generated(tmp_path):
    data_path = str(tmp_path / "data.csv")
    df, schema = load_or_generate_panel(data_path, n_individuals=40, n_periods=6, seed=3)
    return data_path, df, schema


def _replace_with_other_panel(data_path, df):
    other = df.head(len(df) - 7).copy()
    other["extra_real_column"] = 1.0
    other.to_csv(data_path, index=False)


def test_unchanged_generated_panel_still_reads_as_synthetic_with_its_labels(generated):
    data_path, _, first = generated
    _, again = load_or_generate_panel(data_path)
    assert first.is_synthetic and again.is_synthetic
    assert again.ground_truth_path == first.ground_truth_path is not None


def test_marker_records_the_bytes_it_was_written_for(generated):
    data_path, _, _ = generated
    with open(paths.synthetic_marker_for(data_path), encoding="utf-8") as fh:
        marker = json.load(fh)
    assert marker["panel_bytes"] == os.path.getsize(data_path)
    assert marker["panel_sha256"] == paths.panel_fingerprint(data_path)["panel_sha256"]


def test_real_panel_copied_over_the_smoke_test_file_reads_as_real_without_planted_labels(generated):
    data_path, df, _ = generated
    _replace_with_other_panel(data_path, df)
    _, schema = load_or_generate_panel(data_path)
    assert schema.is_synthetic is False
    assert schema.ground_truth_path is None


def test_same_size_different_bytes_is_still_caught_by_the_hash(generated):
    data_path, _, _ = generated
    with open(data_path, "rb") as fh:
        raw = bytearray(fh.read())
    last_digit = max(i for i, b in enumerate(raw) if chr(b).isdigit())
    raw[last_digit] = ord("1") if raw[last_digit] != ord("1") else ord("2")
    with open(data_path, "wb") as fh:
        fh.write(bytes(raw))
    _, schema = load_or_generate_panel(data_path)
    assert schema.is_synthetic is False


def _strip_fingerprint(data_path):
    marker_path = paths.synthetic_marker_for(data_path)
    with open(marker_path, encoding="utf-8") as fh:
        marker = json.load(fh)
    marker.pop("panel_bytes")
    marker.pop("panel_sha256")
    with open(marker_path, "w", encoding="utf-8") as fh:
        json.dump(marker, fh)


def test_older_marker_without_fingerprint_falls_back_to_the_row_count(generated):
    data_path, df, _ = generated
    _strip_fingerprint(data_path)
    _, kept = load_or_generate_panel(data_path)
    assert kept.is_synthetic, "an older marker on its own unchanged panel must still count"
    _replace_with_other_panel(data_path, df)
    _, replaced = load_or_generate_panel(data_path)
    assert replaced.is_synthetic is False
    assert replaced.ground_truth_path is None
    assert len(pd.read_csv(data_path)) != len(df)
