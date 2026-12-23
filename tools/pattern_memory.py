"""Intake of reviewed cases and the register of patterns analysts decided on.

Data sources / inputs: an analyst's file of reviewed cases (CSV/XLSX), ``artifacts/reports/pattern_dominance_*.json``
(candidate signatures from Phase 8d) and the append-only register ``artifacts/pattern_registry.jsonl``.
Created: 2026-12-07
Last modified: 2026-12-07
Changelog: 2026-12-07 — first version.

    python tools/pattern_memory.py intake casos_resueltos.xlsx          # reviewed cases -> labels the run reads
    python tools/pattern_memory.py candidates                          # signatures Phase 8d found, to register
    python tools/pattern_memory.py register --name "Ruleteo" --status confirmed \\
        --variables v1,v2 --decided-by "Ana Perez" --reason "Confirmado en 12 casos, ver acta"
    python tools/pattern_memory.py set-status P-0001 retired --decided-by "Ana Perez" --reason "..."
    python tools/pattern_memory.py list
    python tools/pattern_memory.py verify

Nothing here changes a score, the queue or a default. ``intake`` only prepares the label file that the next run
reads through gate 4.5 (labels never change scores; a supervised family needs >= 30 mature episodes);
the register is what lets every run check that a confirmed pattern still reaches the queue.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import pattern_registry as pr  # noqa: E402
from src.evaluation.event_labels import EventLabelsError, _read_table  # noqa: E402
from src.utils import paths  # noqa: E402

LABELS_FILE = "reviewed_labels.csv"
INTAKE_LOG = "intake_log.jsonl"
OUTCOMES = {"confirmado": (1, "confirmed"), "descartado": (0, "confirmed"), "indeterminado": (None, "uncertain")}
ALIASES = {
    "entity_id": ("entity_id", "id_entidad", "entidad", "cliente_id", "id"),
    "outcome": ("resultado", "outcome"),
    "codmes": ("codmes", "periodo", "period", "mes"),
    "pattern": ("patron", "pattern"),
    "reviewer": ("revisor", "reviewer"),
    "reviewed_at": ("fecha_revision", "reviewed_at"),
}
OUT_COLUMNS = ["entity_id", "codmes", "target", "label_status", "pattern", "reviewer", "reviewed_at", "source_sha256"]


class IntakeError(ValueError):
    """The reviewed-cases file cannot become labels (the message says what to fix)."""


def _pick(frame: pd.DataFrame, key: str):
    lowered = {str(c).strip().lower(): c for c in frame.columns}
    return next((lowered[a] for a in ALIASES[key] if a in lowered), None)


def _required_columns(frame: pd.DataFrame, default_codmes: str) -> tuple:
    entity, outcome = _pick(frame, "entity_id"), _pick(frame, "outcome")
    if entity is None:
        raise IntakeError(f"Falta la columna de la entidad (una de {ALIASES['entity_id']}); hay {list(frame.columns)}.")
    if outcome is None:
        raise IntakeError(
            "Falta la columna `resultado` (confirmado / descartado / indeterminado). El export del dashboard "
            "solo trae el estado de trabajo (Sin revisión / En revisión / Cerrado): 'Cerrado' significa que "
            "el analista terminó, no que el caso sea una anomalía real, y no se convierte en etiqueta. "
            "Agregue la columna `resultado` a cada caso cerrado y vuelva a ejecutar.")
    codmes = _pick(frame, "codmes")
    if codmes is None and not default_codmes:
        raise IntakeError("Falta `codmes` (mes del caso, p. ej. 202406). Agregue la columna o pase --codmes.")
    return entity, outcome, codmes


def _outcomes(raw: pd.Series) -> pd.Series:
    result = raw.astype(str).str.strip().str.lower()
    unknown = sorted(set(result) - set(OUTCOMES))
    if unknown:
        raise IntakeError(f"`resultado` solo admite {sorted(OUTCOMES)}; valores no válidos: {unknown}. "
                          "Un caso sin decisión no se escribe como descartado: déjelo fuera o márquelo indeterminado.")
    return result


def _reject_conflicts(out: pd.DataFrame) -> None:
    outcomes = out.groupby(["entity_id", "codmes"])["target"].apply(lambda t: t.fillna(-1).nunique())
    if (outcomes > 1).any():
        names = sorted({e for e, _m in outcomes[outcomes > 1].index})[:5]
        raise IntakeError(f"El mismo caso (entidad, mes) aparece con resultados distintos en el archivo: {names}. "
                          "Resuelva el conflicto antes de cargarlo.")


def normalise(frame: pd.DataFrame, source_sha: str, default_codmes: str = "") -> pd.DataFrame:
    """Reviewed cases -> canonical label rows; refuses anything that would invent a label."""
    entity, outcome, codmes = _required_columns(frame, default_codmes)
    out = pd.DataFrame({"entity_id": frame[entity].astype(str).str.strip()})
    out["codmes"] = frame[codmes].astype(str).str.strip() if codmes is not None else default_codmes
    result = _outcomes(frame[outcome])
    out["target"] = result.map(lambda r: OUTCOMES[r][0])
    out["label_status"] = result.map(lambda r: OUTCOMES[r][1])
    for key in ("pattern", "reviewer", "reviewed_at"):
        col = _pick(frame, key)
        out[key] = frame[col].astype(str).str.strip().replace({"nan": ""}) if col is not None else ""
    out["source_sha256"] = source_sha
    if (out["entity_id"] == "").any() or (out["codmes"] == "").any():
        raise IntakeError("Hay filas sin entidad o sin codmes.")
    _reject_conflicts(out)
    return out.drop_duplicates(["entity_id", "codmes"]).reset_index(drop=True)


def merge(existing: pd.DataFrame, new: pd.DataFrame, supersede: bool) -> tuple:
    """Add ``new`` to ``existing``; a different outcome for a known case needs ``supersede``."""
    key = ["entity_id", "codmes"]
    both = existing.merge(new, on=key, suffixes=("_old", ""))
    both["same"] = both["target_old"].fillna(-1).astype(float) == both["target"].fillna(-1).astype(float)
    changed = both[~both["same"]][key]
    if len(changed) and not supersede:
        raise IntakeError(f"{len(changed)} caso(s) ya tienen otro resultado registrado (p. ej. entidad "
                          f"{changed.iloc[0]['entity_id']}). Una corrección deliberada exige --supersede "
                          "(queda en intake_log.jsonl); si no es una corrección, revise el archivo.")
    drop = pd.MultiIndex.from_frame(new[key])
    kept = existing[~pd.MultiIndex.from_frame(existing[key]).isin(drop)]
    filled = [frame for frame in (kept, new) if len(frame)] or [new]  # pandas 2 warns when one side is empty
    return pd.concat(filled, ignore_index=True)[OUT_COLUMNS], int(len(changed))


def _read_labels(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=OUT_COLUMNS)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).reindex(columns=OUT_COLUMNS).fillna("")
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
    return frame


def intake(source: str, labels_dir: str, supersede: bool = False, default_codmes: str = "", now=None) -> dict:
    """Validate ``source`` and merge it into the single cumulative ``reviewed_labels.csv``.

    One cumulative file, because a run reads exactly one labels file: a new batch written beside the old
    one would shadow it.
    """
    raw = Path(source).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    folder = Path(labels_dir)
    log = folder / INTAKE_LOG
    if log.is_file() and any(json.loads(ln).get("source_sha256") == sha for ln in log.read_text("utf-8").splitlines() if ln.strip()):
        return {"status": "already_ingested", "source_sha256": sha}
    try:
        frame = _read_table(source)
    except EventLabelsError as exc:
        raise IntakeError(str(exc)) from exc
    new = normalise(frame, sha, default_codmes)
    target_path = folder / LABELS_FILE
    merged, n_changed = merge(_read_labels(target_path), new, supersede)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    if target_path.is_file():
        archive = folder / "archive"
        archive.mkdir(exist_ok=True)
        (archive / f"reviewed_labels_{stamp.replace(':', '')}.csv").write_bytes(target_path.read_bytes())
    tmp = target_path.with_suffix(".tmp")
    merged.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, target_path)
    summary = {"status": "ingested", "source_sha256": sha, "recorded_at": stamp, "n_rows": int(len(new)),
               "n_confirmed": int((new["target"] == 1).sum()), "n_cleared": int((new["target"] == 0).sum()),
               "n_uncertain": int(new["target"].isna().sum()), "n_superseded": n_changed,
               "n_total": int(len(merged)), "n_total_confirmed": int((merged["target"] == 1).sum()),
               "labels_file": str(target_path)}
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return summary


def _print_intake(res: dict) -> None:
    if res["status"] == "already_ingested":
        print("Este archivo ya se cargó antes (mismo contenido): no se hizo nada.")
        return
    print(f"Cargados {res['n_rows']} casos: {res['n_confirmed']} confirmados, {res['n_cleared']} descartados, "
          f"{res['n_uncertain']} indeterminados (no cuentan como negativos). Archivo: {res['labels_file']}")
    print(f"Acumulado: {res['n_total']} casos, {res['n_total_confirmed']} confirmados.")
    print("Qué pasa ahora: la próxima corrida de main.py lee este archivo (compuerta 4.5). Con menos de 30 "
          "episodios maduros la compuerta queda en rojo y las etiquetas no cambian el modelo; "
          "sí sirven para la auditoría y para la memoria de patrones.")
    print("Siguiente paso: si los confirmados comparten un patrón, regístrelo: "
          "python tools/pattern_memory.py candidates  y luego  register. Un patrón `confirmed` activa el "
          "carril de patrones (10% de la cola) en la próxima corrida; el conjunto de oro (estos casos "
          "confirmados) se comprueba en pattern_memory.md.")


def candidates(reports_dir: str) -> list:
    out = []
    for f in sorted(Path(reports_dir).glob("pattern_dominance_*.json")):
        data = json.loads(f.read_text("utf-8"))
        for i, pat in enumerate(data.get("patterns") or []):
            variables = [s["variable"] for s in pat.get("signature", []) if s.get("lift", 0) > 1.0]
            out.append({"model": f.stem.replace("pattern_dominance_", ""), "index": i, "variables": variables,
                        "share": pat.get("share"), "mass": pat.get("signature_mass")})
    return out


def _registry(args) -> str:
    return args.registry or paths.PATTERN_REGISTRY_PATH


_LANE_HINTS = {
    "confirmed": "Carril de patrones (encendido por defecto, 10% de la cola): desde la próxima corrida las entidades que "
                 "coinciden con este patrón y quedaron bajo el corte entran por el carril. Antes de confiar, mire "
                 "`n_match` en pattern_memory.md: si coinciden muchas más entidades que la cola completa, la firma es "
                 "floja; corrija con `register` más variables o pase a `watch`. Apagar el carril: --pattern-lane-share 0.",
    "watch": "En observación: se vigila en pattern_memory.md pero el carril no lo promueve. Pase a `confirmed` cuando haya evidencia.",
    "benign": "Descartado por analistas: el carril no lo promueve; pattern_memory.md muestra cuánto de la cola consume.",
    "retired": "Retirado: ya no se comprueba ni se promueve.",
}


def cmd_register(args) -> int:
    rec = {"name": args.name, "status": args.status, "decided_by": args.decided_by, "reason": args.reason,
           "signature": {"variables": [v for v in args.variables.split(",") if v.strip()],
                         "min_share": args.min_share, "min_z": args.min_z},
           "evidence": {"n_cases": args.n_cases} if args.n_cases else {}}
    stored = pr.append_record(_registry(args), rec)
    print(f"Registrado {stored['pattern_id']} ({stored['status']}): {stored['name']}. La próxima corrida "
          "comprueba si la cola todavía lo retiene (reports/pattern_memory.md).")
    print(_LANE_HINTS[stored["status"]])
    return 0


def cmd_set_status(args) -> int:
    current = pr.current_patterns(pr.read_registry(_registry(args)))
    if args.pattern_id not in current:
        raise pr.PatternRegistryError(f"{args.pattern_id} no existe; use `list`.")
    base = current[args.pattern_id]
    stored = pr.append_record(_registry(args), {
        "pattern_id": args.pattern_id, "name": base["name"], "status": args.status, "signature": base["signature"],
        "decided_by": args.decided_by, "reason": args.reason, "evidence": base.get("evidence", {})})
    print(f"{stored['pattern_id']}: {base['status']} -> {stored['status']} (registro #{stored['seq']}).")
    print(_LANE_HINTS[stored["status"]])
    return 0


def cmd_list(args) -> int:
    patterns = pr.current_patterns(pr.read_registry(_registry(args)))
    if not patterns:
        print("El registro está vacío.")
    for pid, p in sorted(patterns.items()):
        print(f"{pid}  {p['status']:<9} {p['name']}  vars={','.join(p['signature']['variables'])}  "
              f"decidido por {p['decided_by']} ({p['n_records']} registro(s))")
    return 0


def cmd_verify(args) -> int:
    records = pr.read_registry(_registry(args))
    print(f"Cadena de hashes íntegra: {len(records)} registro(s).")
    return 0


def cmd_intake(args) -> int:
    res = intake(args.file, args.labels_dir or paths.REVIEWED_LABELS_DIR, args.supersede, args.codmes or "")
    _print_intake(res)
    return 0


def cmd_candidates(args) -> int:
    rows = candidates(args.reports_dir or os.path.join(paths.ARTIFACTS_DIR, "reports"))
    if not rows:
        print("No hay pattern_dominance_*.json: ejecute main.py primero.")
    for r in rows:
        print(f"{r['model']}#{r['index']}  {r['share']:.0%} de la cola  variables: {','.join(r['variables'])}")
    if rows:
        print("Para registrar uno: python tools/pattern_memory.py register --variables <lista> --name ... "
              "--status confirmed|benign|watch --decided-by ... --reason ...")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registry", help="ruta del registro (por defecto artifacts/pattern_registry.jsonl)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("intake"); p.add_argument("file"); p.add_argument("--labels-dir")
    p.add_argument("--supersede", action="store_true"); p.add_argument("--codmes"); p.set_defaults(fn=cmd_intake)
    p = sub.add_parser("candidates"); p.add_argument("--reports-dir"); p.set_defaults(fn=cmd_candidates)
    p = sub.add_parser("register")
    for flag in ("--name", "--decided-by", "--reason", "--variables"):
        p.add_argument(flag, required=True)
    p.add_argument("--status", required=True, choices=pr.STATUSES)
    p.add_argument("--min-share", type=float, default=0.5); p.add_argument("--min-z", type=float, default=3.0)
    p.add_argument("--n-cases", type=int); p.set_defaults(fn=cmd_register)
    p = sub.add_parser("set-status"); p.add_argument("pattern_id"); p.add_argument("status", choices=pr.STATUSES)
    p.add_argument("--decided-by", required=True); p.add_argument("--reason", required=True)
    p.set_defaults(fn=cmd_set_status)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (IntakeError, pr.PatternRegistryError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
