"""Review memory: mark the already-selected top-5% cases the team reviewed before.

Data sources / inputs: ``<review_memory_dir>/descartados/*.csv|xlsx`` and
``<review_memory_dir>/confirmados/*.csv|xlsx`` (columns ``id_entidad``, ``periodo``
AAAAMM, ``fecha_revision`` AAAA-MM-DD; files starting with ``plantilla_`` are skipped),
the entity IDs of this run's P95 candidate union and the last OOT period.
Created: 2026-12-14
Last modified: 2026-12-14
Changelog: 2026-12-14 — first version (ADR-002): flag discarded and confirmed cases,
grace period counted from the review date, flag or hide inside the grace.

Leakage rule: this runs after scoring and selection and only adds columns. It never
sees the panel, the scores or the models, so a review label cannot reach fitting,
tuning, calibration or the threshold (``tests/test_review_memory.py``).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

REQUIRED = ("id_entidad", "periodo", "fecha_revision")
FOLDERS = ("descartados", "confirmados")
COLUMNS = ("review_state", "review_discarded_periods", "review_confirmed_periods",
           "review_last_date", "review_in_grace", "review_hidden_in_dashboard", "review_label")


def _read_csv(path: Path) -> pd.DataFrame:
    """Comma, or the ';' Excel writes when it saves a CSV in Spanish."""
    with path.open(encoding="utf-8-sig") as stream:
        separator = ";" if ";" in stream.readline() else ","
    return pd.read_csv(path, dtype=str, sep=separator, encoding="utf-8-sig")


def _read_file(path: Path) -> pd.DataFrame:
    frame = _read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path, dtype=str)
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"review memory {path.name}: missing columns {missing}; see review_memory/README.md")
    return frame.dropna(subset=list(REQUIRED))


def _clean(frame: pd.DataFrame, folder: str) -> pd.DataFrame:
    out = frame[list(REQUIRED)].apply(lambda s: s.str.strip())
    out["periodo"] = out["periodo"].str.replace("-", "", regex=False).str[:6]
    bad = ~out["periodo"].str.fullmatch(r"\d{4}(0[1-9]|1[0-2])")
    if bad.any():
        raise ValueError(f"review memory {folder}: {int(bad.sum())} rows with periodo not AAAAMM")
    out["fecha_revision"] = pd.to_datetime(out["fecha_revision"], errors="raise", format="%Y-%m-%d")
    out["folder"] = folder
    return out


def load_review_memory(root: str | Path) -> tuple[pd.DataFrame, list[dict]]:
    """All reviews in both folders, plus each file's name, folder, rows and sha256."""
    frames, files = [], []
    for folder in FOLDERS:
        paths = sorted(p for p in (Path(root) / folder).glob("*")
                       if p.suffix.lower() in (".csv", ".xlsx") and not p.name.startswith("plantilla_"))
        for path in paths:
            frame = _clean(_read_file(path), folder)
            frames.append(frame)
            files.append({"folder": folder, "name": path.name, "rows": int(len(frame)),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    empty = pd.DataFrame(columns=[*REQUIRED, "folder"])
    return (pd.concat(frames, ignore_index=True) if frames else empty), files


def _months_between(earlier: pd.Timestamp, later: pd.Timestamp) -> int:
    return (later.year - earlier.year) * 12 + (later.month - earlier.month)


def _label(state: str, discarded: list, confirmed: list, last: str) -> str:
    if state == "previamente_descartado":
        return f"Caso revisado y descartado en {', '.join(discarded)} (revisión del {last})"
    if state == "previamente_confirmado":
        return f"Caso confirmado previamente en {', '.join(confirmed)}; vuelve a salir: agravante"
    return f"Descartado en {', '.join(discarded)} y confirmado en {', '.join(confirmed)}; última revisión {last}"


def _annotation(reviews: pd.DataFrame | None, run_month: pd.Timestamp,
                grace_months: int, in_grace_action: str) -> tuple:
    if reviews is None:
        return ("nuevo", [], [], None, False, False, "Caso nuevo")
    by_folder = {f: reviews[reviews["folder"] == f] for f in FOLDERS}
    discarded = sorted(by_folder["descartados"]["periodo"].unique())
    confirmed = sorted(by_folder["confirmados"]["periodo"].unique())
    state = ("descartado_y_confirmado" if discarded and confirmed
             else "previamente_confirmado" if confirmed else "previamente_descartado")
    in_grace = (state == "previamente_descartado" and
                _months_between(by_folder["descartados"]["fecha_revision"].max(), run_month) <= grace_months)
    last = reviews["fecha_revision"].max().date().isoformat()
    return (state, discarded, confirmed, last, in_grace,
            in_grace and in_grace_action == "hide", _label(state, discarded, confirmed, last))


def annotate_cases(entity_ids, memory: pd.DataFrame, run_period: str,
                   grace_months: int = 1, in_grace_action: str = "flag") -> pd.DataFrame:
    """One row per entity ID, in the given order, with the review columns.

    ``run_period`` is the last scored month (AAAAMM). A discarded case is in grace while
    the months from its latest discard review to ``run_period`` are <= ``grace_months``;
    ``in_grace_action`` "hide" then sets ``review_hidden_in_dashboard``. Confirmed cases
    are never hidden.
    """
    if in_grace_action not in ("flag", "hide"):
        raise ValueError("review memory: in_grace_action must be 'flag' or 'hide'")
    run_month = pd.Timestamp(f"{run_period[:4]}-{run_period[4:6]}-01")
    groups = dict(tuple(memory.groupby("id_entidad"))) if len(memory) else {}
    ids = [str(e) for e in entity_ids]
    rows = [_annotation(groups.get(e), run_month, grace_months, in_grace_action) for e in ids]
    return pd.DataFrame(rows, columns=list(COLUMNS)).assign(entity_id=ids)[["entity_id", *COLUMNS]]


def write_review_annotations(*, cases_json: str, oot_periods, folder: str, grace_months: int,
                             in_grace_action: str, out_dir: str) -> dict:
    """Annotate the P95 candidate union of ``cases_json`` and write CSV + JSON to ``out_dir``."""
    import json

    if not cases_json:
        raise ValueError("no P95 package to annotate (Phase 9a failed); fix Phase 9a first")
    cases = json.loads(Path(cases_json).read_text(encoding="utf-8"))["cases"]
    run_period = pd.Timestamp(max(pd.to_datetime(pd.Series([str(p) for p in oot_periods])))).strftime("%Y%m")
    reviews, files = load_review_memory(folder)
    table = annotate_cases([c["entity_id"] for c in cases], reviews, run_period, grace_months, in_grace_action)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    table.to_csv(target / "review_memory.csv", index=False)
    summary = {"run_period": run_period, "grace_months": grace_months, "in_grace_action": in_grace_action,
               "folder": str(folder), "files": files,
               "counts": table["review_state"].value_counts().to_dict(),
               "hidden_in_dashboard": int(table["review_hidden_in_dashboard"].sum()),
               "cases": json.loads(table.to_json(orient="records", force_ascii=False))}
    (target / "review_memory.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"csv": str(target / "review_memory.csv"), "json": str(target / "review_memory.json"),
            "counts": summary["counts"]}
