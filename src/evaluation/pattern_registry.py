"""Pattern memory: a durable register of the patterns analysts confirmed or cleared, and a per-run check
that the model still surfaces them.

Why
---
Phase 8d (``pattern_dominance``) describes the patterns in *this* run's queue and then forgets them. A
pattern an analyst confirmed in March can silently fall below the cut after a retrain in June (the window
moved, a detector was re-tuned, another pattern took the capacity) and nothing says so: the run only
reports what it finds, never what it stopped finding. Software calls the missing piece a regression test
(Breck et al. 2017, ML Test Score; behavioural tests of known cases, Ribeiro et al. 2020, CheckList). In
continual learning the same failure is "forgetting" and the standard remedy is rehearsal of old cases
(McCloskey & Cohen 1989; Kirkpatrick et al. 2017). Here the old cases are patterns, stored as signatures
(variables, minimum share, minimum robust z), so no entity identifier is ever kept in the register.

What this module does
---------------------
1. **Register** (append-only JSONL). Each record: pattern id, name, status (``confirmed`` / ``benign`` /
   ``watch`` / ``retired``), signature, who decided it and why (>= 15 characters, no placeholders, like
   ``second_pass``), the evidence counts behind it. A status change is a *new* record for the same id; the
   history stays. Records are hash-chained, so an edit in the middle is detected on every read.
2. **Per-run check** (``memory_check``). For every registered pattern, over the run's OOT rows: how many
   entities match its signature, how many of them are in the queue the agent sees, how many sit below the
   cut. ``confirmed``/``watch``: verdict ``held`` / ``leaking`` / ``absent`` (a window with no match says
   nothing about whether the model still detects the pattern). ``benign``: the share of the queue it
   consumes, so a cleared pattern that keeps filling the queue is visible. Nothing is excluded or boosted.
3. **History** (``pattern_memory_history.jsonl``): one line per pattern per run, so a capture rate that
   falls between runs is flagged ``regressed`` even when it is still above the threshold.
4. **Novelty**: patterns Phase 8d found in the queue that match no registered signature, with the command
   to register or dismiss them.

What it does not do
-------------------
It never changes a score, the queue or a default. Learning from reviewed cases is the label gate
(``label_gate``: >= 30 mature episodes before any supervised family); a pattern with fewer confirmed cases
cannot train anything, but it can be remembered and checked here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.evaluation.exceedance_alarm import wilson_interval
from src.evaluation.pattern_dominance import deviation_profile, robust_reference, signature_membership
from src.utils import paths

__all__ = ["STATUSES", "MIN_REASON_CHARS", "DEFAULT_MIN_CAPTURE", "REGRESSION_DROP", "PatternRegistryError",
           "validate_record", "append_record", "read_registry", "current_patterns", "derive_signature",
           "memory_check", "pattern_lane_scores", "golden_check", "with_history", "novelty", "render_memory_markdown", "pattern_memory_phase"]

STATUSES = ("confirmed", "benign", "watch", "retired")
MIN_REASON_CHARS = 15
DEFAULT_MIN_CAPTURE = 0.8     # share of the matching entities the queue must hold for "held"
REGRESSION_DROP = 0.2         # a fall of this much in capture since the previous run is "regressed"
SMALL_N = 5                   # fewer matching entities than this: the verdict is flagged as thin
_GENESIS = "0" * 64
_PLACEHOLDER = re.compile(r"<[^>]*>")


class PatternRegistryError(ValueError):
    """The register or a record is not valid (named, never silent)."""


def _digest(record: Mapping) -> str:
    body = {k: v for k, v in record.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _text(value, field: str, minimum: int = 1) -> str:
    text = str(value or "").strip()
    if len(text) < minimum or _PLACEHOLDER.search(text):
        raise PatternRegistryError(f"{field} must be written text of at least {minimum} characters "
                                   f"(no <placeholders>); got {text!r}")
    return text


def _clean_signature(sig: Mapping) -> dict:
    variables = [str(v) for v in ((sig or {}).get("variables") or [])]
    if not variables or len(set(variables)) != len(variables):
        raise PatternRegistryError("signature.variables must list at least one variable, without repeats")
    min_share, min_z = float(sig.get("min_share", 0.5)), float(sig.get("min_z", 3.0))
    if not 0.0 < min_share <= 1.0 or min_z <= 0.0:
        raise PatternRegistryError("signature.min_share must be in (0, 1] and signature.min_z positive")
    return {"variables": variables, "min_share": min_share, "min_z": min_z}


def validate_record(record: Mapping) -> dict:
    """A clean copy of ``record`` or a :class:`PatternRegistryError` naming the first problem."""
    status = str(record.get("status", ""))
    if status not in STATUSES:
        raise PatternRegistryError(f"status must be one of {STATUSES}; got {status!r}")
    return {
        "pattern_id": str(record.get("pattern_id") or ""),
        "name": _text(record.get("name"), "name", 3),
        "status": status,
        "signature": _clean_signature(record.get("signature") or {}),
        "decided_by": _text(record.get("decided_by"), "decided_by", 2),
        "reason": _text(record.get("reason"), "reason", MIN_REASON_CHARS),
        "evidence": dict(record.get("evidence") or {}),
    }


def read_registry(path: str) -> list:
    """Every record in order, with the hash chain verified."""
    if not os.path.isfile(path):
        return []
    records, prev = [], _GENESIS
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate((ln for ln in fh if ln.strip()), 1):
            try:
                rec = json.loads(line)
            except ValueError as exc:
                raise PatternRegistryError(f"{path}: line {n} is not JSON ({exc})") from exc
            if rec.get("prev_sha256") != prev or rec.get("sha256") != _digest(rec):
                raise PatternRegistryError(
                    f"{path}: record {n} breaks the hash chain; the register is append-only, so a line was "
                    "edited, removed or reordered. Restore it from backup rather than editing it.")
            records.append(rec)
            prev = rec["sha256"]
    return records


def current_patterns(records: Iterable[Mapping]) -> dict:
    """``pattern_id -> latest record`` plus ``n_records`` (its history length)."""
    latest: dict = {}
    for rec in records:
        entry = dict(rec)
        entry["n_records"] = latest.get(rec["pattern_id"], {}).get("n_records", 0) + 1
        latest[rec["pattern_id"]] = entry
    return latest


def _next_id(records: Sequence[Mapping]) -> str:
    numbers = [int(m.group(1)) for r in records if (m := re.fullmatch(r"P-(\d{4})", str(r.get("pattern_id", ""))))]
    return f"P-{(max(numbers) if numbers else 0) + 1:04d}"


def append_record(path: str, record: Mapping, *, now: Optional[datetime] = None) -> dict:
    """Validate and append; a new pattern gets the next id, an existing id gets a status/signature update."""
    clean = validate_record(record)
    records = read_registry(path)
    known = current_patterns(records)
    if clean["pattern_id"] and clean["pattern_id"] not in known:
        raise PatternRegistryError(f"unknown pattern_id {clean['pattern_id']!r}; leave it empty to register a new one")
    if not clean["pattern_id"]:
        clean["pattern_id"] = _next_id(records)
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    stored = {**clean, "seq": len(records) + 1, "recorded_at": stamp,
              "prev_sha256": records[-1]["sha256"] if records else _GENESIS}
    stored["sha256"] = _digest(stored)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(stored, ensure_ascii=False, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return stored


def derive_signature(case_profile: pd.DataFrame, population_profile: pd.DataFrame, size: int = 3,
                     min_mass: float = 0.5, min_lift: float = 2.0) -> dict:
    """The variables that make confirmed cases unusual, from their deviation profiles.

    Same reading as Phase 8d: mean share of each variable over the cases, and its lift over the rest of
    the population. Returns ``{"variables", "mass", "lift", "min_share", "min_z"}``; raises when the cases
    do not share a crisp signature (mass or lift too low), because a vague signature would match
    everything and make the per-run check meaningless.
    """
    if len(case_profile) < 2:
        raise PatternRegistryError("at least 2 confirmed cases are needed to derive a signature")
    mean = case_profile.mean().sort_values(ascending=False)
    base = population_profile.reindex(columns=case_profile.columns).mean().clip(lower=1e-6)
    top = mean.head(size)
    variables = [str(v) for v in top.index if float(top[v]) > 0]
    mass = float(top.sum())
    lift = float((top / base[top.index]).max())
    if mass < min_mass or lift < min_lift:
        raise PatternRegistryError(
            f"the cases do not share a crisp signature (top-{size} variables hold {mass:.0%} of their "
            f"deviation, need >= {min_mass:.0%}; strongest lift x{lift:.1f}, need >= x{min_lift:.1f}). "
            "Pass the variables explicitly if an analyst knows them.")
    return {"variables": variables, "mass": mass, "lift": lift,
            "min_share": float(min(0.5, round(mass * 0.8, 2))), "min_z": 3.0}


def _entity_match(rows: pd.DataFrame, reference: pd.DataFrame, sig: Mapping, entities: np.ndarray) -> set:
    present = [v for v in sig["variables"] if v in rows.columns and v in reference.index]
    if len(present) != len(sig["variables"]):
        return set()
    hit = signature_membership(rows, reference, sig["variables"], sig["min_share"], sig["min_z"])
    return {str(e) for e in entities[hit]}


def _capture(n_match: int, n_queue: int) -> dict:
    if n_match == 0:
        return {"capture": None, "capture_ci": None}
    lo, hi = wilson_interval(n_queue / n_match, n_match, 0.95)
    return {"capture": n_queue / n_match, "capture_ci": (float(lo), float(hi))}


def _verdict(pattern: Mapping, n_match: int, capture: Optional[float], min_capture: float) -> str:
    if pattern["status"] == "benign":
        return "benign"
    if n_match == 0:
        return "absent"
    return "held" if capture >= min_capture else "leaking"


def memory_check(df: pd.DataFrame, numeric: Sequence[str], train_mask: np.ndarray, oot_mask: np.ndarray,
                 entities: Sequence, queue_entities: Iterable, patterns: Mapping[str, Mapping],
                 min_capture: float = DEFAULT_MIN_CAPTURE, lane_entities: Iterable = ()) -> dict:
    """Per registered pattern: matching OOT entities, how many the queue holds, how many it leaks.

    ``lane_entities`` are the entities the pattern lane placed in the queue; ``n_by_lane`` says how many of a
    pattern's queued entities got there only through the lane, so the lane's contribution is on record.
    """
    ent = np.asarray([str(e) for e in entities])
    queue = {str(e) for e in queue_entities}
    lane = {str(e) for e in lane_entities}
    reference = robust_reference(df.loc[train_mask, list(numeric)])
    oot_idx = np.flatnonzero(oot_mask)
    rows, oot_ent = df.iloc[oot_idx], ent[oot_idx]
    out, leaks = [], []
    for pid, pat in sorted(patterns.items()):
        if pat["status"] == "retired":
            continue
        matched = _entity_match(rows, reference, pat["signature"], oot_ent)
        in_queue = matched & queue
        below = sorted(matched - queue)
        cap = _capture(len(matched), len(in_queue))
        out.append({"pattern_id": pid, "name": pat["name"], "status": pat["status"],
                    "signature": pat["signature"], "n_match": len(matched), "n_in_queue": len(in_queue),
                    "n_below_cut": len(below), "n_by_lane": len(matched & lane), "queue_share": len(in_queue) / max(1, len(queue)),
                    "thin": 0 < len(matched) < SMALL_N,
                    "verdict": _verdict(pat, len(matched), cap["capture"], min_capture), **cap})
        if pat["status"] in ("confirmed", "watch"):
            leaks += [{"pattern_id": pid, "entity_id": e} for e in below]
    return {"patterns": out, "n_queue": len(queue), "min_capture": min_capture, "leaks": leaks}


def pattern_lane_scores(df: pd.DataFrame, numeric: Sequence[str], train_mask: np.ndarray, oot_mask: np.ndarray,
                        patterns: Mapping[str, Mapping]) -> np.ndarray:
    """Per row, how strongly it carries a *confirmed* pattern (0 = none), for the queue lane.

    Only OOT rows that match a confirmed signature score above 0; the value is the share of the row's
    deviation that sits on the signature variables (best pattern wins). ``benign``, ``watch`` and
    ``retired`` patterns never lift anything.
    """
    out = np.zeros(len(df), dtype=float)
    confirmed = [p for p in patterns.values() if p["status"] == "confirmed"]
    if not confirmed or not np.any(oot_mask):
        return out
    reference = robust_reference(df.loc[train_mask, list(numeric)])
    idx = np.flatnonzero(oot_mask)
    rows = df.iloc[idx]
    for pat in confirmed:
        sig = pat["signature"]
        if any(v not in rows.columns or v not in reference.index for v in sig["variables"]):
            continue
        hit = signature_membership(rows, reference, sig["variables"], sig["min_share"], sig["min_z"])
        mass = deviation_profile(rows, reference)[sig["variables"]].sum(axis=1).to_numpy()
        out[idx] = np.maximum(out[idx], np.where(hit, mass, 0.0))
    return out


def golden_check(labels_path: str, oot_entities: Iterable, queue_entities: Iterable) -> dict:
    """Entities analysts confirmed that are present in this run's OOT rows: how many the queue still holds."""
    if not os.path.isfile(labels_path):
        return {"status": "no_labels", "n_present": 0, "n_in_queue": 0, "missing": []}
    frame = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    if not {"entity_id", "target"} <= set(frame.columns):
        return {"status": "no_labels", "n_present": 0, "n_in_queue": 0, "missing": []}
    target = pd.to_numeric(frame["target"], errors="coerce")
    status_ok = frame["label_status"].isin(["confirmed", "adjudicated"]) if "label_status" in frame else True
    golden = set(frame.loc[(target == 1) & status_ok, "entity_id"].astype(str))
    present = golden & {str(e) for e in oot_entities}
    queue = {str(e) for e in queue_entities}
    cap = _capture(len(present), len(present & queue))
    return {"status": "checked" if golden else "no_confirmed", "n_golden": len(golden), "n_present": len(present),
            "n_in_queue": len(present & queue), "missing": sorted(present - queue), **cap}


def _previous_captures(history_path: str, run_id: str) -> dict:
    """Latest history line per pattern from runs other than ``run_id``."""
    previous: dict = {}
    if os.path.isfile(history_path):
        with open(history_path, encoding="utf-8") as fh:
            for rec in (json.loads(line) for line in fh if line.strip()):
                if rec.get("run_id") != run_id:
                    previous[rec["pattern_id"]] = rec
    return previous


def _regressed(row: Mapping) -> bool:
    before, now = row["previous_capture"], row["capture"]
    return bool(before is not None and now is not None and before - now >= REGRESSION_DROP
                and row["status"] in ("confirmed", "watch"))


def with_history(check: dict, history_path: str, run_id: str, *, now: Optional[datetime] = None) -> dict:
    """Compare each capture with the previous run's and append this run's lines to the history file."""
    previous = _previous_captures(history_path, run_id)
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    lines = []
    for row in check["patterns"]:
        row["previous_capture"] = (previous.get(row["pattern_id"]) or {}).get("capture")
        row["regressed"] = _regressed(row)
        lines.append({"run_id": run_id, "recorded_at": stamp, "pattern_id": row["pattern_id"],
                      "n_match": row["n_match"], "n_in_queue": row["n_in_queue"], "capture": row["capture"],
                      "verdict": row["verdict"]})
    if lines:
        os.makedirs(os.path.dirname(history_path) or ".", exist_ok=True)
        with open(history_path, "a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(line) + "\n" for line in lines)
    return check


def _queue_patterns(dominance: Mapping):
    for model, res in dominance.items():
        if not model.startswith("_") and isinstance(res, Mapping):
            for pat in res.get("patterns") or []:
                yield model, pat


def novelty(dominance: Mapping, patterns: Mapping[str, Mapping], min_overlap: float = 0.5) -> list:
    """Patterns of Phase 8d's queue clusters that match no registered signature (variable-set Jaccard)."""
    registered = [set(p["signature"]["variables"]) for p in patterns.values() if p["status"] != "retired"]
    fresh = []
    for model, pat in _queue_patterns(dominance):
        variables = [s["variable"] for s in pat.get("signature", []) if s.get("lift", 0) > 1.0]
        have = set(variables)
        if have and not any(len(have & r) / len(have | r) >= min_overlap for r in registered):
            fresh.append({"model": model, "variables": variables, "share": float(pat.get("share", float("nan"))),
                          "n_rows": int(pat.get("n_rows", 0))})
    return fresh


def _golden_lines(gold: Mapping) -> list:
    if gold.get("status") != "checked":
        return []
    cap = "—" if gold["capture"] is None else f"{gold['capture']:.0%}"
    return ["## Casos confirmados (conjunto de oro)", "",
            f"De {gold['n_golden']} entidades confirmadas por analistas, {gold['n_present']} están en la ventana "
            f"de esta corrida y {gold['n_in_queue']} están en la cola (captura {cap}). Las que no están "
            "figuran en `pattern_memory_leaks.csv` con patrón `golden`.", ""]


def _fresh_lines(fresh: Sequence[Mapping]) -> list:
    if not fresh:
        return []
    lines = ["## Patrones nuevos en la cola (no registrados)", "",
             "| Modelo | Variables | Parte de la cola |", "|---|---|---|"]
    lines += [f"| {f['model']} | {', '.join(f['variables'])} | {f['share']:.0%} |" for f in fresh]
    return lines + ["", "Cuando un analista los revise: `register` si se confirman o si se descartan (estado "
                    "`benign`). Si no se registran, la próxima corrida no sabrá que ya se vieron.", ""]


def _row_line(r: Mapping) -> str:
    cap = "—" if r["capture"] is None else f"{r['capture']:.0%} [{r['capture_ci'][0]:.0%}, {r['capture_ci'][1]:.0%}]"
    flags = (" (n pequeño)" if r["thin"] else "") + (" REGRESIÓN" if r.get("regressed") else "")
    return (f"| {r['pattern_id']} {r['name']} | {r['status']} | {r['n_match']} | {r['n_in_queue']} | "
            f"{r['n_by_lane']} | {r['n_below_cut']} | {cap} | {r['verdict']}{flags} |")


_LEGEND = ("* **held**: la cola retiene el patrón confirmado. **leaking**: parte de las entidades que coinciden quedó "
           "bajo el corte; la lista está en `pattern_memory_leaks.csv` para revisión humana. **absent**: ninguna "
           "entidad coincide en esta ventana, lo que no prueba que el modelo siga detectándolo. **benign**: patrón "
           "descartado por analistas; la columna 'En la cola' dice cuánto de la cola consume (no se excluye nada sin "
           "segunda pasada con motivo escrito). **Por el carril**: entidades que están en la cola solo por el carril "
           "de patrones; si son casi todas, los detectores ya no ordenan ese patrón.")


def render_memory_markdown(check: Optional[Mapping], fresh: Sequence[Mapping], registry_path: str) -> str:
    lines = ["# Memoria de patrones", "",
             f"Registro: `{registry_path}` (solo se agrega; cada línea encadena el hash de la anterior). "
             "Este informe no cambia la cola ni ningún score.", ""]
    rows = (check or {}).get("patterns", [])
    if not rows:
        lines += ["El registro no tiene patrones activos: no hay nada que comprobar todavía. Un patrón se "
                  "registra con `python tools/pattern_memory.py register ...` (ver `docs/pattern_memory.md`).", ""]
    else:
        lines += [f"Cola que ve el agente: {check['n_queue']} entidades. Umbral de captura de un patrón "
                  f"confirmado: {check['min_capture']:.0%}.", "",
                  "| Patrón | Estado | Coinciden (OOT) | En la cola | Por el carril | Bajo el corte | Captura [IC 95%] | Veredicto |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [_row_line(r) for r in rows] + ["", _LEGEND, ""]
    return "\n".join(lines + _golden_lines((check or {}).get("golden") or {}) + _fresh_lines(fresh))


def _write_outputs(out_dir: str, summary: Mapping, check: Mapping, fresh: Sequence, registry_path: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "pattern_memory.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=float)
    with open(os.path.join(out_dir, "pattern_memory.md"), "w", encoding="utf-8") as fh:
        fh.write(render_memory_markdown(check, fresh, registry_path))
    golden_missing = [{"pattern_id": "golden", "entity_id": e} for e in (check.get("golden") or {}).get("missing", [])]
    pd.DataFrame(check["leaks"] + golden_missing, columns=["pattern_id", "entity_id"]).to_csv(
        os.path.join(out_dir, "pattern_memory_leaks.csv"), index=False)


def _log_rows(logger, check: Mapping, fresh: Sequence) -> None:
    for row in check["patterns"]:
        logger.log(30 if row["verdict"] == "leaking" or row.get("regressed") else 20,
                   "Pattern memory %s %s: %s (%d match, %d in queue)", row["pattern_id"], row["name"],
                   row["verdict"] + (" REGRESSED" if row.get("regressed") else ""), row["n_match"], row["n_in_queue"])
    if fresh:
        logger.info("Pattern memory: %d queue pattern(s) are not registered; see pattern_memory.md.", len(fresh))


def pattern_memory_phase(df: pd.DataFrame, numeric: Sequence[str], masks: Mapping[str, np.ndarray],
                         entities: Sequence, queue_entities: Iterable, dominance: Mapping, run_id: str,
                         out_dir: str, logger, *, registry_path: Optional[str] = None,
                         history_path: Optional[str] = None, lane_entities: Iterable = (),
                         labels_path: Optional[str] = None) -> dict:
    """Run the check, write ``pattern_memory.{json,md}`` and the leak list; never raises (diagnostic)."""
    registry_path = registry_path or paths.PATTERN_REGISTRY_PATH
    history_path = history_path or paths.PATTERN_HISTORY_PATH
    try:
        patterns = current_patterns(read_registry(registry_path))
        check = memory_check(df, numeric, masks["train"], masks["oot"], entities, queue_entities, dict(patterns),
                             lane_entities=lane_entities)
        check["golden"] = golden_check(labels_path or os.path.join(paths.REVIEWED_LABELS_DIR, "reviewed_labels.csv"),
                                       entities, queue_entities)
        check = with_history(check, history_path, run_id)
        fresh = novelty(dominance or {}, patterns)
        summary = {"run_id": run_id, "registry": registry_path, "n_registered": len(patterns),
                   "patterns": check["patterns"], "golden": check["golden"], "novel": fresh, "n_queue": check["n_queue"],
                   "min_capture": check["min_capture"]}
        _write_outputs(out_dir, summary, check, fresh, registry_path)
        _log_rows(logger, check, fresh)
        return summary
    except Exception as exc:  # noqa: BLE001 - diagnostic; the log and the result say why
        logger.warning("Pattern memory failed (%s: %s); the run continues.", type(exc).__name__, exc)
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
