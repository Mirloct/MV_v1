"""Per-run datasheet (Gebru et al., "Datasheets for Datasets", CACM 64(12), 2021).

Data sources / inputs: the panel this run modelled (after the exact-zero filter and
any second-pass exclusion), its ``PanelSchema``, the synthetic provenance marker
(``<panel>.synthetic.json``), the hidden ground-truth types (synthetic only), the
event-supervision summary (reviewed labels) and the declared missingness mechanisms
in ``src/data/synthetic.py``.
Created: 2026-12-07
Last modified: 2026-12-07
Changelog: 2026-12-07 — first version (gap analysis item 20: datasheet as a generated
artifact, one per run, for the real mart and for the synthetic generator).

``docs/datasheets/`` holds the narrative sheets (the real-mart template the owner
fills, and the generator's design sheet). This module writes the measured
counterpart for *this* run: rows, persons, months, window, key integrity, per-column
type, missing rate and zero share, label provenance. A question only the mart owner
can answer is printed as **pending** with the ledger row that tracks it (10.4); it is
never filled with a guess. Only aggregates are written: no entity id or raw value
leaves the run (AGENTS.md, "never publish raw individual data").
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

DATASHEET_NAME = "datasheet.md"
DATASHEET_JSON = "datasheet.json"
DATASHEETS_DIR = "docs/datasheets"

#: Gebru et al. 2021 question groups, in order. Tests pin this list.
REQUIRED_SECTIONS = (
    "Motivación",
    "Composición (medida en esta corrida)",
    "Proceso de recolección",
    "Preprocesamiento antes del modelo",
    "Faltantes por variable",
    "Etiquetas y su procedencia",
    "Usos",
    "Mantenimiento",
)

PENDING_OWNER = "**Pendiente**: lo responde el dueño del mart (ledger 10.4, `{template}`)."
_TEMPLATE = f"{DATASHEETS_DIR}/datasheet_template_real_mart.md"
_SYNTHETIC_SHEET = f"{DATASHEETS_DIR}/datasheet_synthetic_generator.md"


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def _role(name: str, entity_col: str, time_col: str, ident: Sequence[str], excluded: Sequence[str]) -> str:
    if name in (entity_col, time_col):
        return "clave"
    if name in ident:
        return "identificación"
    return "excluida (segunda pasada)" if name in excluded else "variable"


def _zero_share(series: pd.Series) -> Optional[float]:
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    observed = series.dropna()
    return float((observed == 0).mean()) if len(observed) else None


def _column_profile(df: pd.DataFrame, roles: dict) -> list:
    return [{"name": str(col), "dtype": str(df[col].dtype), "role": roles[col],
             "missing_rate": float(df[col].isna().mean()) if len(df) else None,
             "zero_share": _zero_share(df[col]), "n_unique": int(df[col].nunique(dropna=True))}
            for col in df.columns]


def _period_bounds(values: pd.Series) -> tuple:
    try:
        observed = values.dropna()
        return (str(observed.min()), str(observed.max())) if len(observed) else (None, None)
    except TypeError:  # mixed types in the time column: report, don't guess an order
        return None, None


def _keys_profile(df: pd.DataFrame, entity_col: str, time_col: str) -> dict:
    if entity_col not in df.columns or time_col not in df.columns:
        return {"entities": None, "periods": None, "first_period": None, "last_period": None,
                "duplicate_keys": None, "rows_per_period_min": None, "rows_per_period_max": None,
                "balanced": None}
    per_period = df.groupby(time_col, dropna=False).size()
    entities, periods = int(df[entity_col].nunique()), int(df[time_col].nunique())
    dups = int(df.duplicated([entity_col, time_col]).sum())
    first, last = _period_bounds(df[time_col])
    return {"entities": entities, "periods": periods, "first_period": first, "last_period": last,
            "duplicate_keys": dups,
            "rows_per_period_min": int(per_period.min()) if len(per_period) else None,
            "rows_per_period_max": int(per_period.max()) if len(per_period) else None,
            "balanced": bool(dups == 0 and len(df) == entities * periods)}


def profile_dataset(df: pd.DataFrame, *, entity_col: str, time_col: str,
                    identification_columns: Sequence[str] = (),
                    excluded_columns: Sequence[str] = ()) -> dict:
    """Aggregate, non-identifying facts about ``df``; every value is measured here."""
    roles = {c: _role(str(c), entity_col, time_col, identification_columns, excluded_columns)
             for c in df.columns}
    return {"rows": int(len(df)), "columns": int(df.shape[1]), "entity_column": entity_col,
            "time_column": time_col, **_keys_profile(df, entity_col, time_col),
            "column_profile": _column_profile(df, roles)}


def planted_counts(label_types: Optional[Sequence]) -> dict:
    """Rows per planted anomaly type in the generator's ground truth (``none`` excluded)."""
    if label_types is None:
        return {}
    counts = pd.Series(list(label_types), dtype=object).value_counts()
    return {str(k): int(v) for k, v in counts.items() if str(k) != "none"}


def _read_marker(marker_path: Optional[str]) -> Optional[dict]:
    if not marker_path:
        return None
    try:
        with open(marker_path, encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def filled_real_mart_sheets(repo_root: str = ".") -> list:
    """Owner-filled real-mart datasheets (ledger 10.4), newest name last."""
    return sorted(glob.glob(os.path.join(repo_root, DATASHEETS_DIR, "datasheet_real_mart_2*.md")))


def declared_missingness() -> dict:
    """``{column: mechanism}`` as the synthetic generator declares it."""
    from src.data import synthetic as gen

    out = {c: f"MCAR {gen.MCAR_RATE:.0%}" for c in gen.MCAR_COLUMNS}
    out.update({c: (f"MNAR: {gen.MNAR_BASE_RATE:.0%} base, +{gen.MNAR_TOP_EXTRA_RATE:.0%} sobre el "
                    f"p{gen.MNAR_TOP_QUANTILE * 100:.0f} de la propia columna") for c in gen.MNAR_COLUMNS})
    return out


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "—" if value is None else str(value)


def _pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{100 * value:.2f}%"


def _pending(facts: dict) -> str:
    sheet = facts.get("owner_sheet")
    return f"Ver `{sheet}` (ficha del dueño)." if sheet else PENDING_OWNER.format(template=_TEMPLATE)


def _motivation(facts: dict) -> list:
    if facts["synthetic"]:
        return ["- Panel sintético del generador del proyecto: ensayo del pipeline y medición de "
                "mecanismos con verdad de terreno. **No** es evidencia de detección de fraude real.",
                f"- Diseño del generador: `{_SYNTHETIC_SHEET}`."]
    return ["- Mart real de entrada. Uso en este pipeline: cola de triaje para revisión humana, "
            "no veredicto de fraude.",
            f"- Quién lo construyó, para qué y quién lo financia: {_pending(facts)}"]


def _composition(p: dict) -> list:
    return [f"- Una fila = una persona (`{p['entity_column']}`) × un periodo (`{p['time_column']}`).",
            f"- {_fmt(p['rows'])} filas, {_fmt(p['columns'])} columnas, {_fmt(p['entities'])} personas, "
            f"{_fmt(p['periods'])} periodos.",
            f"- Ventana: {_fmt(p['first_period'])} a {_fmt(p['last_period'])}.",
            f"- Filas por periodo: mín {_fmt(p['rows_per_period_min'])}, máx {_fmt(p['rows_per_period_max'])}; "
            f"claves duplicadas: {_fmt(p['duplicate_keys'])}; panel balanceado: "
            f"{ {True: 'sí', False: 'no', None: '—'}[p['balanced']] }."]


def _collection(facts: dict) -> list:
    marker = facts.get("marker")
    if facts["synthetic"]:
        if not marker:
            return ["- Generado, no recolectado. Marcador de procedencia no legible: "
                    "no se puede citar semilla ni tamaño pedido."]
        return [f"- Generado por `{_fmt(marker.get('generator'))}` el {_fmt(marker.get('generated_at'))}: "
                f"semilla {_fmt(marker.get('seed'))}, {_fmt(marker.get('n_entities'))} personas × "
                f"{_fmt(marker.get('n_periods'))} periodos ({_fmt(marker.get('n_rows'))} filas)."]
    return [f"- Sistemas fuente, consulta de extracción, cadencia y corrección punto-en-el-tiempo: "
            f"{_pending(facts)}",
            f"- Archivo leído: `{_fmt(facts.get('data_file'))}`."]


def _preprocessing(p: dict, facts: dict) -> list:
    zero = facts.get("row_filter") or {}
    roles = [c for c in p["column_profile"] if c["role"] != "variable"]
    lines = [f"- Filtro de cero exacto: {_fmt(zero.get('n_rows_dropped'))} de {_fmt(zero.get('n_rows_before'))} "
             f"filas excluidas (umbral {_fmt(zero.get('cutoff'))}).",
             "- Columnas fuera del modelo: " + (", ".join(f"`{c['name']}` ({c['role']})" for c in roles) or "ninguna") + "."]
    if not facts["synthetic"]:
        lines.append(f"- Filtros, agregaciones e imputaciones aguas arriba del repositorio: {_pending(facts)}")
    return lines


def _missingness(p: dict, facts: dict) -> list:
    declared = facts.get("declared_missingness") or {}
    owner = "declarado por el generador" if facts["synthetic"] else "según el dueño del mart"
    lines = [f"El pipeline imputa cero sin indicador; una variable MNAR necesita su consecuencia escrita. "
             f"Mecanismo {owner}.", "",
             "| Variable | Tipo | Rol | Faltantes | Ceros (de observados) | Únicos | Mecanismo |",
             "|---|---|---|---|---|---|---|"]
    fallback = "no declarado" if facts["synthetic"] else "pendiente (10.4)"
    for c in p["column_profile"]:
        mech = declared.get(c["name"], fallback if c["missing_rate"] else "sin faltantes")
        lines.append(f"| `{c['name']}` | {c['dtype']} | {c['role']} | {_pct(c['missing_rate'])} | "
                     f"{_pct(c['zero_share'])} | {c['n_unique']} | {mech} |")
    return lines


def _labels(facts: dict) -> list:
    sup = facts.get("event_supervision") or {}
    lines = [f"- Etiquetas revisadas: estado `{_fmt(sup.get('status', 'no ejecutado'))}`, "
             f"fuente `{_fmt(sup.get('source_path'))}`. Una persona no listada no es un negativo."]
    planted = facts.get("planted") or {}
    if facts["synthetic"]:
        total = sum(planted.values())
        detail = ", ".join(f"{k} {v}" for k, v in sorted(planted.items())) or "sin archivo de verdad de terreno"
        lines.append(f"- Verdad de terreno del generador: {total} filas anómalas ({detail}). "
                     "Solo evaluación, nunca tuning.")
    else:
        lines.append(f"- Quién adjudica, demora evento→etiqueta, selección por alertas previas: {_pending(facts)}")
    return lines


_USES = ["- Previsto: priorizar personas para revisión humana (ver `model_card.md`, mismas listas de uso).",
         "- Fuera de alcance: veredicto de fraude, sanción automática, tasas operativas a partir de "
         "anomalías plantadas, publicar filas individuales."]


def _maintenance(facts: dict) -> list:
    if facts["synthetic"]:
        return [f"- Dueño: este repositorio. Un cambio del generador actualiza `{_SYNTHETIC_SHEET}`."]
    return [f"- Dueño, contacto, versionado y anuncio de cambios de esquema: {_pending(facts)}"]


def render_datasheet(profile: dict, facts: dict, *, run_id: str) -> str:
    """The datasheet as Markdown; every section of ``REQUIRED_SECTIONS`` appears, in order."""
    bodies = (_motivation(facts), _composition(profile), _collection(facts), _preprocessing(profile, facts),
              _missingness(profile, facts), _labels(facts), _USES, _maintenance(facts))
    kind = "panel sintético" if facts["synthetic"] else "mart real"
    header = (f"# Datasheet — {kind}, corrida `{run_id}`\n\nFormato: Gebru et al., *Datasheets for "
              "Datasets*, CACM 64(12), 2021. Los números se miden sobre el panel que modeló esta corrida; "
              "lo que solo el dueño puede responder figura como pendiente.\n")
    return header + "\n" + "\n".join(f"## {t}\n\n" + "\n".join(b) + "\n" for t, b in zip(REQUIRED_SECTIONS, bodies))


def build_facts(*, synthetic: bool, marker_path: Optional[str] = None, label_types=None,
                event_supervision: Optional[dict] = None, row_filter: Optional[dict] = None,
                data_file: Optional[str] = None, repo_root: str = ".") -> dict:
    """Everything the sheet states besides the profile, gathered from this run's sources."""
    if synthetic:
        origin = {"marker": _read_marker(marker_path), "planted": planted_counts(label_types),
                  "declared_missingness": declared_missingness(), "owner_sheet": None}
    else:
        owner = filled_real_mart_sheets(repo_root)
        origin = {"marker": None, "planted": {}, "declared_missingness": {},
                  "owner_sheet": Path(os.path.relpath(owner[-1], repo_root)).as_posix() if owner else None}
    # Only status and file path of the labels: never the row-level labels themselves.
    supervision = {k: v for k, v in (event_supervision or {}).items() if k in ("status", "source_path")}
    return {"synthetic": bool(synthetic), **origin, "event_supervision": supervision,
            "row_filter": row_filter or {}, "data_file": os.path.basename(data_file) if data_file else None}


def write_datasheet(profile: dict, facts: dict, reports_dir: str, *, run_id: str) -> str:
    """Write ``datasheet.md`` and ``datasheet.json`` into ``reports_dir``; return the md path."""
    os.makedirs(reports_dir, exist_ok=True)
    md = os.path.join(reports_dir, DATASHEET_NAME)
    with open(md, "w", encoding="utf-8") as fh:
        fh.write(render_datasheet(profile, facts, run_id=run_id))
    with open(os.path.join(reports_dir, DATASHEET_JSON), "w", encoding="utf-8") as fh:
        json.dump({"run_id": run_id, "profile": profile, "facts": facts}, fh, indent=2, default=str)
    return os.path.abspath(md)
