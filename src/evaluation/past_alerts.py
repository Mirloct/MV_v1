"""Past alerts: person-months already alerted by an earlier run do not come out again.

Data sources / inputs: ``<folder>/alertas_pasadas.csv`` (columns codclavepartycli, codmes, run_id,
fecha_alerta), written by this module at the end of each run and editable by the owner.
Created: 2026-12-22

It runs after scoring and selection, so it never reaches fitting, tuning or the threshold. A person
comes back only when a month that was never alerted is flagged. Synthetic runs use their own file, so
a test cannot hide real people.
"""
from __future__ import annotations

import csv
import io
import re
from datetime import datetime, timezone
from pathlib import Path

from src.utils.atomic_io import atomic_replace

COLUMNS = ("codclavepartycli", "codmes", "run_id", "fecha_alerta")
_MONTH = re.compile(r"\d{4}(0[1-9]|1[0-2])")


def alerts_file(folder: str | Path, synthetic: bool) -> Path:
    return Path(folder) / ("alertas_pasadas_sintetico.csv" if synthetic else "alertas_pasadas.csv")


def _checked(row: dict, line: int, path: Path) -> dict:
    clean = {key: str(row.get(key) or "").strip() for key in COLUMNS}
    if not clean["codclavepartycli"] or not _MONTH.fullmatch(clean["codmes"]):
        raise ValueError(f"{path.name} line {line}: needs codclavepartycli and codmes as AAAAMM; found "
                         f"codmes={clean['codmes']!r}. Fix or delete that line.")
    return clean


def read_alerts(path: str | Path) -> list[dict]:
    """Rows of the file; an absent file is an empty memory. Accepts the ';' Excel writes in Spanish."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text), delimiter=";" if ";" in text.split("\n", 1)[0] else ",")
    missing = [c for c in COLUMNS[:2] if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    return [_checked(row, number, path) for number, row in enumerate(reader, 2)]


def alerted_months(path: str | Path, run_id: str) -> dict[str, set[str]]:
    """Months already alerted per person by other runs; repeating a run_id does not hide its own cases."""
    months: dict[str, set[str]] = {}
    for row in read_alerts(path):
        if row["run_id"] != run_id:
            months.setdefault(row["codclavepartycli"], set()).add(row["codmes"])
    return months


def record_alerts(path: str | Path, run_id: str, alerts: dict[str, list[str]]) -> int:
    """Add this run's person-months to the file and return how many were new."""
    path, rows = Path(path), read_alerts(path)
    known = {(r["codclavepartycli"], r["codmes"]) for r in rows}
    stamp = datetime.now(timezone.utc).date().isoformat()
    fresh = [dict(zip(COLUMNS, (person, month, run_id, stamp)))
             for person in sorted(alerts) for month in sorted(alerts[person]) if (person, month) not in known]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        writer.writerows(rows + fresh)
    atomic_replace(str(temporary), str(path))
    return len(fresh)
