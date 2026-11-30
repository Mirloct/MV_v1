"""Second modelling pass: a human-authorised, logged exclusion of a known pattern.

When the first pass's queue is owned by one pattern (see
``src/evaluation/pattern_dominance.py``), the analyst may re-run the whole
pipeline with that pattern's **variables** and/or **rows** removed, so the
fixed-capacity queue goes to the patterns it was hiding. This module is the
contract for that decision:

* **A spec file, not flags.** ``configs/second_pass.example.yaml`` documents
  every key. Every exclusion carries a written ``reason`` and the spec a
  ``decided_by``; placeholders (``<...>``) and reasons under 15 characters are
  rejected. A modelling decision without a recorded rationale is not allowed
  to run.
* **Strict validation, verbose failure.** Unknown keys, missing columns
  (with close-match suggestions), empty rule sets, or an exclusion that would
  remove more than ``max_excluded_row_share`` of the panel or empty a period
  stop the run *before* anything is fitted, naming the problem.
* **Isolation.** A second pass writes under ``artifacts/passes/<run_label>/``
  (``second_pass.py`` sets ``MV_ARTIFACTS_DIR`` before import). Calling
  ``main.py --second-pass-spec`` without that redirect is refused: it would
  overwrite the first pass's models and reports.
* **Audit trail.** Each applied spec is appended to
  ``artifacts/modeling_decisions.jsonl`` (append-only, project-wide) with the
  spec's SHA-256, the data fingerprint, per-rule row/entity counts and the git
  commit, and ``artifacts/modeling_decisions.md`` is re-rendered from it.

Row rules
---------
``all_of`` -- AND of ``{column, op, value}`` comparisons on raw values
    (``op`` in ``> >= < <= == != in not_in``). Transparent, but a level
    threshold misses the pattern in small customers: measured in
    ``tools/second_pass_route_benchmark.py``, "both variables above train P99"
    caught 1-2% of injected pattern rows.
``signature`` -- rows whose unusualness is *explained by* the given variables
    (their share of the robust deviation profile >= ``min_share`` and one of
    them >= ``min_z`` robust SDs out; reference fitted on the train periods).
    Same benchmark: >99% recall of the pattern, ~50% precision; the cost is
    that a few other anomalies living on the same variables are removed too,
    which the log reports as an explicit count of excluded rows.
``entities_file`` -- a CSV with an ``entity_id`` column (e.g. entities the
    first pass already sent to investigation).

Scope. Matching rows are removed from the panel before the split, i.e. from
fitting, threshold calibration AND every queue. A "queue only" scope was
measured to give the same recovery as removing the rows from the fit as well
(benchmark routes C vs D) while touching every exporter, so it is not offered.
``expand_to_entity: true`` removes the matched entities' *every* period.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

__all__ = [
    "SecondPassError",
    "SecondPassSpec",
    "load_spec",
    "apply_second_pass",
    "apply_second_pass_phase",
    "append_decision",
    "render_decisions_markdown",
]

SPEC_VERSION = 1
_OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal,
        "==": np.equal, "!=": np.not_equal}
_SET_OPS = ("in", "not_in")
_TOP_KEYS = {"version", "run_label", "decided_by", "based_on_run", "exclude_variables",
             "exclude_rows", "max_excluded_row_share", "notes", "_comment"}
_ROW_KEYS = {"reason", "scope", "expand_to_entity", "all_of", "signature", "entities_file"}
_MIN_REASON = 15
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{1,63}$")


class SecondPassError(ValueError):
    """The second-pass spec is invalid or unsafe to apply (message names the fix)."""


@dataclass
class SecondPassSpec:
    run_label: str
    decided_by: str
    exclude_variables: list = field(default_factory=list)
    exclude_rows: list = field(default_factory=list)
    based_on_run: Optional[str] = None
    max_excluded_row_share: float = 0.5
    notes: str = ""
    source_path: str = ""
    sha256: str = ""
    raw: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Validation                                                                  #
# --------------------------------------------------------------------------- #
def _reason_ok(text: Any, where: str) -> str:
    s = str(text or "").strip()
    if len(s) < _MIN_REASON or s.startswith("<"):
        raise SecondPassError(f"{where}: a written reason of >= {_MIN_REASON} characters is required "
                              f"(got {s!r}). Explain WHY this exclusion is justified.")
    return s


def _check_keys(obj: dict, allowed: set, where: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise SecondPassError(f"{where}: unknown key(s) {unknown}; valid keys: {sorted(allowed)}")


def _validate_variables(items: Any) -> list:
    if not isinstance(items, list):
        raise SecondPassError("exclude_variables must be a list of {name, reason}")
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not str(item.get("name", "")).strip():
            raise SecondPassError(f"exclude_variables[{i}] needs a 'name'")
        _check_keys(item, {"name", "reason"}, f"exclude_variables[{i}]")
        out.append({"name": str(item["name"]).strip(), "reason": _reason_ok(item.get("reason"),
                                                                           f"exclude_variables[{i}]")})
    return out


def _validate_condition(cond: Any, where: str) -> dict:
    if not isinstance(cond, dict) or set(cond) != {"column", "op", "value"}:
        raise SecondPassError(f"{where}: each condition is exactly {{column, op, value}}")
    op = str(cond["op"])
    if op not in _OPS and op not in _SET_OPS:
        raise SecondPassError(f"{where}: op {op!r} not in {sorted(_OPS) + list(_SET_OPS)}")
    if op in _SET_OPS and not isinstance(cond["value"], list):
        raise SecondPassError(f"{where}: op {op!r} needs a list value")
    return {"column": str(cond["column"]), "op": op, "value": cond["value"]}


def _validate_signature(sig: Any, where: str) -> dict:
    if not isinstance(sig, dict) or not sig.get("variables"):
        raise SecondPassError(f"{where}.signature needs 'variables' (non-empty list)")
    _check_keys(sig, {"variables", "min_share", "min_z"}, f"{where}.signature")
    share, z = float(sig.get("min_share", 0.5)), float(sig.get("min_z", 3.0))
    if not 0.0 < share <= 1.0 or z <= 0:
        raise SecondPassError(f"{where}.signature: need 0 < min_share <= 1 and min_z > 0")
    return {"variables": [str(v) for v in sig["variables"]], "min_share": share, "min_z": z}


def _validate_row_rule(rule: Any, i: int) -> dict:
    where = f"exclude_rows[{i}]"
    if not isinstance(rule, dict):
        raise SecondPassError(f"{where} must be a mapping")
    _check_keys(rule, _ROW_KEYS, where)
    kinds = [k for k in ("all_of", "signature", "entities_file") if rule.get(k)]
    if len(kinds) != 1:
        raise SecondPassError(f"{where}: give exactly one of all_of / signature / entities_file (got {kinds})")
    scope = rule.get("scope", "fit_and_queue")
    if scope != "fit_and_queue":
        raise SecondPassError(f"{where}: scope {scope!r} is not supported; only 'fit_and_queue' "
                              "(see module docstring for the measured reason)")
    out = {"reason": _reason_ok(rule.get("reason"), where), "kind": kinds[0],
           "expand_to_entity": bool(rule.get("expand_to_entity", False))}
    if kinds[0] == "all_of":
        out["all_of"] = [_validate_condition(c, f"{where}.all_of[{j}]") for j, c in enumerate(rule["all_of"])]
    elif kinds[0] == "signature":
        out["signature"] = _validate_signature(rule["signature"], where)
    else:
        out["entities_file"] = str(rule["entities_file"])
    return out


def _parse_top(raw: dict) -> dict:
    _check_keys(raw, _TOP_KEYS, "spec")
    if raw.get("version") != SPEC_VERSION:
        raise SecondPassError(f"spec: version must be {SPEC_VERSION}")
    label = str(raw.get("run_label", ""))
    if not _LABEL_RE.match(label):
        raise SecondPassError(f"spec: run_label {label!r} must match {_LABEL_RE.pattern} (it names a folder)")
    who = str(raw.get("decided_by", "")).strip()
    if not who or who.startswith("<"):
        raise SecondPassError("spec: decided_by is required (who takes responsibility for this decision)")
    share = float(raw.get("max_excluded_row_share", 0.5))
    if not 0.0 < share < 1.0:
        raise SecondPassError("spec: max_excluded_row_share must be in (0, 1)")
    return {"run_label": label, "decided_by": who, "max_excluded_row_share": share}


def load_spec(path: str) -> SecondPassSpec:
    """Read and strictly validate a second-pass spec (raises :class:`SecondPassError`)."""
    if not os.path.isfile(path):
        raise SecondPassError(f"spec file not found: {path!r}")
    with open(path, "rb") as fh:
        blob = fh.read()
    raw = yaml.safe_load(blob.decode("utf-8")) or {}
    if not isinstance(raw, dict):
        raise SecondPassError("spec must be a YAML mapping")
    top = _parse_top(raw)
    variables = _validate_variables(raw.get("exclude_variables") or [])
    rows = [_validate_row_rule(r, i) for i, r in enumerate(raw.get("exclude_rows") or [])]
    if not variables and not rows:
        raise SecondPassError("spec excludes nothing: give exclude_variables and/or exclude_rows")
    return SecondPassSpec(**top, exclude_variables=variables, exclude_rows=rows,
                          based_on_run=raw.get("based_on_run"), notes=str(raw.get("notes", "")),
                          source_path=os.path.abspath(path), sha256=hashlib.sha256(blob).hexdigest(), raw=raw)


# --------------------------------------------------------------------------- #
# Application                                                                 #
# --------------------------------------------------------------------------- #
def _require_columns(df: pd.DataFrame, names: list, where: str) -> None:
    missing = [n for n in names if n not in df.columns]
    if missing:
        hints = {m: difflib.get_close_matches(m, list(df.columns), n=3) for m in missing}
        raise SecondPassError(f"{where}: column(s) not in the panel: {missing}; closest: {hints}")


def _set_hit(col: pd.Series, values: list) -> np.ndarray:
    """Membership that compares dates as dates ("2025-08-01" hits a datetime64 column)."""
    if pd.api.types.is_datetime64_any_dtype(col):
        wanted = pd.to_datetime(pd.Series(values), errors="coerce")
        if wanted.isna().any():
            raise SecondPassError(f"cannot read {list(pd.Series(values)[wanted.isna()])} as dates for "
                                  f"column {col.name!r}")
        return col.isin(set(wanted)).to_numpy()
    return col.astype(str).isin([str(v) for v in values]).to_numpy()


def _condition_mask(df: pd.DataFrame, cond: dict) -> np.ndarray:
    col = df[cond["column"]]
    if cond["op"] in _SET_OPS:
        hit = _set_hit(col, cond["value"])
        return hit if cond["op"] == "in" else ~hit
    num = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        return _OPS[cond["op"]](num, float(cond["value"])) & ~np.isnan(num)


def _signature_mask(df: pd.DataFrame, sig: dict, train_mask: np.ndarray, numeric: list) -> np.ndarray:
    from src.evaluation.pattern_dominance import robust_reference, signature_membership

    ref = robust_reference(df.loc[train_mask, numeric])
    return signature_membership(df[numeric], ref, sig["variables"], sig["min_share"], sig["min_z"])


def _entities_mask(df: pd.DataFrame, path: str, entity_col: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise SecondPassError(f"entities_file not found: {path!r}")
    ids = pd.read_csv(path, dtype=str)
    if "entity_id" not in ids.columns:
        raise SecondPassError(f"entities_file {path!r} needs an 'entity_id' column (has {list(ids.columns)})")
    return df[entity_col].astype(str).isin(set(ids["entity_id"].str.strip())).to_numpy()


def _rule_mask(df: pd.DataFrame, rule: dict, ctx: dict) -> np.ndarray:
    if rule["kind"] == "all_of":
        _require_columns(df, [c["column"] for c in rule["all_of"]], "exclude_rows.all_of")
        mask = np.ones(len(df), dtype=bool)
        for cond in rule["all_of"]:
            mask &= _condition_mask(df, cond)
    elif rule["kind"] == "signature":
        _require_columns(df, rule["signature"]["variables"], "exclude_rows.signature")
        mask = _signature_mask(df, rule["signature"], ctx["train_mask"], ctx["numeric"])
    else:
        mask = _entities_mask(df, rule["entities_file"], ctx["entity_col"])
    if rule["expand_to_entity"]:
        ents = set(df.loc[mask, ctx["entity_col"]].astype(str))
        mask = df[ctx["entity_col"]].astype(str).isin(ents).to_numpy()
    return mask


def _check_safety(df: pd.DataFrame, drop: np.ndarray, spec: SecondPassSpec, time_col: str) -> None:
    share = float(drop.mean()) if len(drop) else 0.0
    if share > spec.max_excluded_row_share:
        raise SecondPassError(f"the row rules would remove {share:.1%} of the panel (> max_excluded_row_share="
                              f"{spec.max_excluded_row_share:.0%}). That is no longer a 'known pattern' -- "
                              "tighten the rules or raise the limit with a reason in 'notes'.")
    kept = df.loc[~drop, time_col].astype(str).value_counts()
    empty = sorted(set(df[time_col].astype(str)) - set(kept.index))
    if empty:
        raise SecondPassError(f"the row rules would empty period(s) {empty}; the chronological split needs them")


def apply_second_pass(df: pd.DataFrame, schema, spec: SecondPassSpec, train_mask: np.ndarray) -> tuple:
    """Return ``(filtered_df, record)``; variables go to ``schema.excluded_feature_columns``."""
    from src.data.loader import key_columns

    entity_col, time_col = schema.entity_col or "entity_id", schema.time_col or "period"
    var_names = [v["name"] for v in spec.exclude_variables]
    _require_columns(df, var_names, "exclude_variables")
    protected = sorted(set(var_names) & {entity_col, time_col})
    if protected:
        raise SecondPassError(f"exclude_variables names key column(s) {protected}; keys cannot be excluded")
    numeric = [c for c in df.select_dtypes("number").columns if c not in key_columns(schema)]
    ctx = {"train_mask": np.asarray(train_mask, dtype=bool), "numeric": numeric, "entity_col": entity_col}
    drop = np.zeros(len(df), dtype=bool)
    rule_stats = []
    for i, rule in enumerate(spec.exclude_rows):
        mask = _rule_mask(df, rule, ctx)
        rule_stats.append({"rule": i, "kind": rule["kind"], "reason": rule["reason"],
                           "rows_matched": int(mask.sum()), "rows_new": int((mask & ~drop).sum()),
                           "entities_matched": int(df.loc[mask, entity_col].nunique())})
        drop |= mask
    _check_safety(df, drop, spec, time_col)
    schema.excluded_feature_columns = tuple(dict.fromkeys([*getattr(schema, "excluded_feature_columns", ()),
                                                           *var_names]))
    record = {"rows_before": int(len(df)), "rows_excluded": int(drop.sum()), "rows_after": int((~drop).sum()),
              "entities_excluded_fully": int(_fully_removed(df, drop, entity_col)),
              "variables_excluded": var_names, "row_rules": rule_stats}
    return df.loc[~drop].reset_index(drop=True), record


def _fully_removed(df: pd.DataFrame, drop: np.ndarray, entity_col: str) -> int:
    before = set(df[entity_col].astype(str))
    after = set(df.loc[~drop, entity_col].astype(str))
    return len(before - after)


# --------------------------------------------------------------------------- #
# Decision log                                                                #
# --------------------------------------------------------------------------- #
def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=os.path.dirname(os.path.abspath(__file__)))
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _data_fingerprint(path: str) -> dict:
    try:
        st = os.stat(path)
        return {"path": os.path.abspath(path), "bytes": int(st.st_size), "mtime": float(st.st_mtime)}
    except OSError:
        return {"path": path, "bytes": None, "mtime": None}


def append_decision(entry: dict, jsonl_path: str, md_path: str) -> None:
    """Append one decision (JSONL, append-only) and re-render the Markdown history."""
    os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)), exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        entries = [json.loads(line) for line in fh if line.strip()]
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_decisions_markdown(entries))


def _entry_lines(e: dict) -> list[str]:
    rec = e.get("effect", {})
    lines = [f"## {e['timestamp_utc']} — `{e['run_label']}` ({e['kind']})", "",
             f"- **Decidido por:** {e['decided_by']}", f"- **Basado en:** {e.get('based_on_run') or '—'}",
             f"- **Spec:** `{e['spec_path']}` (sha256 `{e['spec_sha256'][:12]}`), commit `{e.get('git_commit')}`",
             f"- **Artefactos:** `{e['artifacts_dir']}`",
             f"- **Filas:** {rec.get('rows_before')} → {rec.get('rows_after')} "
             f"(excluidas {rec.get('rows_excluded')}; entidades eliminadas por completo "
             f"{rec.get('entities_excluded_fully')})", ""]
    for v in e.get("exclude_variables", []):
        lines.append(f"- Variable excluida `{v['name']}` — {v['reason']}")
    for r in rec.get("row_rules", []):
        lines.append(f"- Regla de filas #{r['rule']} ({r['kind']}): {r['rows_matched']} filas, "
                     f"{r['entities_matched']} entidades — {r['reason']}")
    if e.get("notes"):
        lines.append(f"- Notas: {e['notes']}")
    return lines + [""]


def render_decisions_markdown(entries: list) -> str:
    head = ["# Registro de decisiones de modelado", "",
            "Generado desde `modeling_decisions.jsonl` (solo anexado; no editar a mano). "
            "Cada entrada es una exclusión autorizada por una persona, con su motivo.", ""]
    body = [line for e in reversed(entries) for line in _entry_lines(e)]
    return "\n".join(head + body) + "\n"


# --------------------------------------------------------------------------- #
# Pipeline hook (kept out of run_pipeline to respect its complexity ceiling)   #
# --------------------------------------------------------------------------- #
def _refuse_unisolated_run() -> None:
    from src.utils import paths

    if os.path.normpath(paths.ARTIFACTS_DIR) == os.path.normpath(paths.DEFAULT_ARTIFACTS_DIR):
        raise SecondPassError(
            "a second pass must not write into the first pass's artifacts/. Run it through "
            "`python second_pass.py --spec <file>` (it isolates outputs under artifacts/passes/<run_label>/).")


def _train_mask_for(df: pd.DataFrame, config, time_col: str) -> np.ndarray:
    from src.evaluation.splits import chronological_split

    split = chronological_split(df, time_col=time_col, n_val_periods=config.n_val_periods,
                                n_test_periods=config.n_test_periods, n_oot_periods=config.n_oot_periods)
    return split.train_mask


def apply_second_pass_phase(config, df: pd.DataFrame, schema, logger) -> tuple:
    """No-op unless ``config.second_pass_spec`` is set; otherwise validate, apply, log.

    Raises :class:`SecondPassError` (blocking, verbose) on any problem: a
    half-applied decision is worse than none.
    """
    path = getattr(config, "second_pass_spec", None)
    if not path:
        return df, None
    from src.utils import paths

    _refuse_unisolated_run()
    spec = load_spec(path)
    time_col = schema.time_col or "period"
    out, effect = apply_second_pass(df, schema, spec, _train_mask_for(df, config, time_col))
    entry = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": "second_pass",
             "run_label": spec.run_label, "decided_by": spec.decided_by, "based_on_run": spec.based_on_run,
             "spec_path": spec.source_path, "spec_sha256": spec.sha256, "spec": spec.raw,
             "exclude_variables": spec.exclude_variables, "notes": spec.notes, "effect": effect,
             "data": _data_fingerprint(config.data_path), "git_commit": _git_commit(),
             "artifacts_dir": os.path.abspath(paths.ARTIFACTS_DIR)}
    append_decision(entry, paths.MODELING_DECISIONS_JSONL, paths.MODELING_DECISIONS_MD)
    os.makedirs(paths.REPORTS_DIR, exist_ok=True)
    with open(os.path.join(paths.REPORTS_DIR, "second_pass_decision.json"), "w", encoding="utf-8") as fh:
        json.dump(entry, fh, indent=2, ensure_ascii=False, default=str)
    logger.warning("SECOND PASS %r by %s: %d -> %d rows, variables excluded %s (decision logged to %s)",
                   spec.run_label, spec.decided_by, effect["rows_before"], effect["rows_after"],
                   effect["variables_excluded"], paths.MODELING_DECISIONS_MD)
    return out, entry
