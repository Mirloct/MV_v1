"""Reviewed-label files as an analyst actually saves them from Excel.

The R-07 worksheet (``audit_worksheet.csv``) is filled in Excel. On a Spanish
locale "Save as CSV" writes ``;`` separators, and "Save" keeps an ``.xlsx``.
Before 2026-12-07 the first read as a single column (contract error: key
columns missing) and the second as undecodable text, so the run silently fell
back to label-free.
"""
import os

import pandas as pd

from src.evaluation import event_labels as el

TAGS = pd.DataFrame({"entity_id": ["000123", "000456"], "codmes": ["202501", "202502"],
                     "target": ["1", "0"], "notes": ["monto, raro", ""]})


def test_semicolon_csv_reads_as_columns_and_keeps_commas_inside_fields(tmp_path):
    path = tmp_path / "audit_worksheet.csv"
    TAGS.to_csv(path, sep=";", index=False)
    frame = el._read_table(str(path))
    assert list(frame.columns) == list(TAGS.columns)
    assert frame.loc[0, "entity_id"] == "000123"
    assert frame.loc[0, "notes"] == "monto, raro"


def test_comma_csv_is_unchanged(tmp_path):
    path = tmp_path / "labels.csv"
    TAGS.to_csv(path, index=False)
    frame = el._read_table(str(path))
    assert list(frame.columns) == list(TAGS.columns)
    assert frame.loc[1, "target"] == "0"


def test_excel_workbook_reads_as_text(tmp_path):
    path = tmp_path / "audit_worksheet.xlsx"
    TAGS.to_excel(path, index=False)
    frame = el._read_table(str(path))
    assert frame.loc[0, "entity_id"] == "000123", "ids typed as text keep their leading zeros"
    assert frame.loc[0, "target"] == "1"


def test_directory_search_finds_a_workbook_and_skips_excel_lock_files(tmp_path):
    TAGS.to_excel(tmp_path / "audit_2026-12.xlsx", index=False)
    (tmp_path / "~$audit_2026-12.xlsx").write_bytes(b"lock")
    os.utime(tmp_path / "~$audit_2026-12.xlsx", (4_000_000_000, 4_000_000_000))
    found = el.find_labels_file(None, str(tmp_path))
    assert os.path.basename(found) == "audit_2026-12.xlsx"
