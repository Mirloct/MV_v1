"""Top 5% export for stage B (contract v3): scores, drivers, criteria and review state per case.

Data sources / inputs: the verified P95 package (cases.json + manifest.json from Phase 9a),
``review_memory.json`` from Phase 9a2 when present, ``configs/investigation_criteria.yaml`` and
the optional pseudonym key in the environment variable ``MV_PSEUDONYM_KEY``.
Created: 2026-12-14
Last modified: 2026-12-14
Changelog: 2026-12-14 — first version (ADR-002). Criteria are evaluated after selection and
never feed the models; no LLM is called.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from src.evaluation.triage_results import read_strict_json, verified_package

REPO = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO / "schemas" / "top5_investigation.schema.json"
CRITERIA_PATH = REPO / "configs" / "investigation_criteria.yaml"
SOURCES = {"iforest": "iforest_shap", "vae": "vae_reconstruction", "fusion": "vae_reconstruction"}
_PREFIXES = ("num__", "cat__", "cyc__", "bool__")


# --------------------------------------------------------------------------- #
# Small helpers                                                               #
# --------------------------------------------------------------------------- #
def _period(value) -> str:
    return pd.Timestamp(str(value)[:10]).strftime("%Y%m")


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def _entity_ref(entity_id: str, key: bytes | None) -> str:
    if key is None:
        return entity_id
    return hmac.new(key, entity_id.encode("utf-8"), hashlib.sha256).hexdigest()


def _case_id(entity_ref: str) -> str:
    """Stable across runs for the same entity (and the same key)."""
    return "C" + hashlib.sha256(entity_ref.encode("utf-8")).hexdigest()[:24]


def pseudonym_key() -> bytes | None:
    return os.environ.get("MV_PSEUDONYM_KEY", "").encode("utf-8") or None


def entities_by_case_id(cases: dict) -> dict[str, str]:
    """Real person behind each v3 ``case_id``, for local outputs that need it."""
    key = pseudonym_key()
    return {_case_id(_entity_ref(str(c["entity_id"]), key)): str(c["entity_id"]) for c in cases["cases"]}


def _combined_name(case: dict) -> str:
    return "fusion" if "fusion" in case["detectors"] else "vae"


def _max_percentile(case: dict) -> float:
    values = [d.get("percentile") for d in case["detectors"].values() if d.get("percentile") is not None]
    return max(values, default=-1.0)


# --------------------------------------------------------------------------- #
# Per-case blocks                                                             #
# --------------------------------------------------------------------------- #
def _monthly(case: dict, time_col: str) -> list[dict]:
    """History rows sorted by month, each with its AAAAMM period."""
    rows = [{**row, "period": _period(row[time_col])} for row in case["history"]]
    return sorted(rows, key=lambda row: row["period"])


def _months_over_cutoff(detector: dict) -> set[str]:
    cutoff = detector.get("cutoff")
    if cutoff is None:
        return set()
    return {_period(item["period"]) for item in detector.get("score_history") or []
            if _number(item.get("score")) is not None and item["score"] >= cutoff}


def _flagged_periods(case: dict, scored: list[str]) -> list[str]:
    """Scored months in which any detector put the person over its P95 cutoff, as the union that selects cases does.

    Every scored month only when the package carries no monthly scores.
    """
    hits = set().union(*map(_months_over_cutoff, case["detectors"].values()))
    return sorted(hits & set(scored)) or list(scored)


def _score(detector: dict | None) -> dict:
    detector = detector or {}
    return {"raw": _number(detector.get("score")) or 0.0,
            "percentile": _number(detector.get("percentile")) or 0.0, "p_value": None}


def _named_variables(detector: dict) -> list[str]:
    """``top_5_variables`` without the preprocessing prefix the analyst never sees."""
    text = str((detector.get("explanation") or {}).get("top_5_variables") or "")
    names = [v.strip() for v in text.split(",") if v.strip()]
    return [next((n[len(p):] for p in _PREFIXES if n.startswith(p)), n) for n in names]


def _drivers(case: dict, rows: list[dict], period: str) -> list[dict]:
    """Top variables named by each detector, with the month's value against the entity's own past."""
    current = next((row for row in rows if row["period"] == period), rows[-1])
    past = [row for row in rows if row["period"] < period]
    named = {}
    for name, detector in case["detectors"].items():
        for feature in _named_variables(detector):
            named.setdefault(feature, SOURCES[name])
    return [_driver(feature, current.get(feature), [r.get(feature) for r in past], source)
            for feature, source in list(named.items())[:10]]


def _robust_z(value, history: list):
    """(robust z of ``value`` against ``history``, median of history); z is None below 3 months or MAD 0."""
    numbers = [n for n in map(_number, history) if n is not None]
    median = statistics.median(numbers) if numbers else None
    value = _number(value)
    if value is None or len(numbers) < 3:
        return None, median
    mad = statistics.median(abs(n - median) for n in numbers) * 1.4826
    return (value - median) / mad if mad else None, median


def _driver(feature: str, value, history: list, source: str) -> dict:
    z, reference = _robust_z(value, history)
    shown = value if isinstance(value, str) else _number(value)
    return {"feature": feature, "value": shown, "reference": reference, "robust_z": z,
            "contribution": None, "source": source}


def _review_block(mark: dict | None) -> dict:
    mark = mark or {}
    periods = lambda key: [str(p) for p in mark.get(key) or []]  # noqa: E731
    return {"state": mark.get("review_state", "nuevo"),
            "discarded_periods": periods("review_discarded_periods"),
            "confirmed_periods": periods("review_confirmed_periods"),
            "last_review_date": mark.get("review_last_date") or None,
            "in_grace": bool(mark.get("review_in_grace", False)), "material_change": None,
            "hidden_in_dashboard": bool(mark.get("review_hidden_in_dashboard", False)),
            "label": mark.get("review_label") or "Caso nuevo: sin revisiones previas"}


def _data_quality(rows: list[dict], columns: list[str]) -> list[str]:
    return [f"nulo en {column} {row['period']}" for row in rows for column in columns
            if column in row and _number(row[column]) is None and not isinstance(row[column], str)]


# --------------------------------------------------------------------------- #
# Investigation criteria (deterministic; a null gives not_evaluable)          #
# --------------------------------------------------------------------------- #
def _result(rule: dict, status: str, value=None, window=(), evidence=(), reason=None) -> dict:
    return {"id": rule["id"], "status": status, "value": value, "threshold": _threshold(rule),
            "window": list(window), "evidence": list(evidence), "reason_not_evaluable": reason}


def _threshold(rule: dict):
    value = rule["threshold"]
    return ", ".join(str(v) for v in value) if isinstance(value, list) else value


def _window(rows: list[dict], period: str, months: int) -> list[tuple[int, dict]]:
    """(history index, row) of the ``months`` rows up to and including ``period``."""
    indexed = [(i, row) for i, row in enumerate(rows) if row["period"] <= period]
    return indexed[-months:]


def _values(window, column: str) -> list:
    return [_number(row.get(column)) for _, row in window]


def _ratios(window, num: str, den: str):
    """(index, row, num/den) per month, or None when any month lacks either value or has den 0."""
    pairs = [(i, row, _number(row.get(num)), _number(row.get(den))) for i, row in window]
    if any(n is None or not d for _, _, n, d in pairs):
        return None
    return [(i, row, n / d) for i, row, n, d in pairs]


def _ratio_k_of_n(rule, window, cols, seasonal):
    ratios = _ratios(window, *cols)
    if ratios is None:
        return "not_evaluable", None, "faltan valores en la ventana"
    skip = seasonal if rule.get("exclude_seasonal") else set()
    hits = [i for i, row, ratio in ratios if ratio > rule["threshold"] and int(row["period"][4:]) not in skip]
    status = "met" if len(hits) >= rule.get("min_months", 1) else "not_met"
    return status, len(hits), [f"/history/{i}/{cols[0]}" for i in hits]


def _any_at_least(rule, window, cols, _seasonal):
    values = _values(window, cols[0])
    if any(v is None for v in values):
        return "not_evaluable", None, "faltan valores en la ventana"
    peak = max(values)
    hits = [f"/history/{i}/{cols[0]}" for (i, _), v in zip(window, values) if v >= rule["threshold"]]
    return ("met" if hits else "not_met"), peak, hits


def _robust_z_rule(rule, window, cols, _seasonal):
    *past, (index, current) = window
    z, _ = _robust_z(current.get(cols[0]), [row.get(cols[0]) for _, row in past])
    if z is None:
        return "not_evaluable", None, "historia insuficiente o sin variación"
    return ("met" if z > rule["threshold"] else "not_met"), round(z, 3), [f"/history/{index}/{cols[0]}"]


def _flow_through(rule, window, cols, _seasonal):
    index, row = window[-1]
    inflow, outflow, balance = (_number(row.get(c)) for c in cols)
    if not inflow or outflow is None or balance is None:
        return "not_evaluable", None, "faltan valores o abonos en cero"
    out_ratio, bal_ratio = outflow / inflow, balance / inflow
    met = out_ratio > rule["threshold"][0] and bal_ratio < rule["threshold"][1]
    return ("met" if met else "not_met"), f"{out_ratio:.3f}, {bal_ratio:.3f}", [f"/history/{index}/{c}" for c in cols]


def _exit_near(rule, window, cols, _seasonal):
    index, row = window[-1]
    raw = row.get(cols[0])
    if raw in (None, ""):
        return "not_met", None, []
    try:
        exit_month = pd.Timestamp(str(raw)[:10])
    except ValueError:
        return "not_evaluable", None, "fecha de retiro ilegible"
    month = pd.Timestamp(f"{row['period'][:4]}-{row['period'][4:]}-01")
    gap = abs((exit_month.year - month.year) * 12 + exit_month.month - month.month)
    return ("met" if gap <= rule["threshold"] else "not_met"), gap, [f"/history/{index}/{cols[0]}"]


RULES = {"ratio_k_of_n": _ratio_k_of_n, "any_at_least": _any_at_least, "robust_z": _robust_z_rule,
         "flow_through": _flow_through, "exit_near": _exit_near}


def _scores_up_to(detector: dict, period: str, months: int) -> list[tuple]:
    by_month = {_period(item["period"]): _number(item.get("score")) for item in detector.get("score_history") or []}
    return sorted((m, v) for m, v in by_month.items() if m <= period)[-months:]


def _persistence(rule: dict, case: dict, period: str) -> dict:
    detector = case["detectors"][_combined_name(case)]
    cutoff = detector.get("cutoff")
    months = _scores_up_to(detector, period, rule["window_months"])
    if cutoff is None or not months:
        return _result(rule, "not_evaluable", reason="sin historia de scores")
    hits = sum(1 for _, score in months if score is not None and score >= cutoff)
    status = "met" if hits >= rule["threshold"] else "not_met"
    return _result(rule, status, hits, [m for m, _ in months], ["/scores/combined"])


def _evaluate(rule: dict, case: dict, rows: list[dict], period: str, config: dict) -> dict:
    if rule["kind"] == "persistence":
        return _persistence(rule, case, period)
    if rule["kind"] not in RULES:
        return _result(rule, "not_evaluable", reason="necesita la población del segmento; "
                       "se evalúa en la etapa B o en un PR posterior")
    cols = [config["columns"].get(name) for name in rule["inputs"]]
    window = _window(rows, period, rule["window_months"])
    if not window or any(c is None or c not in rows[0] for c in cols):
        return _result(rule, "not_evaluable", reason="columna sin mapear o ausente en el panel")
    status, value, extra = RULES[rule["kind"]](rule, window, cols, set(config.get("seasonal_months", [])))
    months = [row["period"] for _, row in window]
    if status == "not_evaluable":
        return _result(rule, status, value, months, reason=extra)
    return _result(rule, status, value, months, extra)


def evaluate_criteria(case: dict, rows: list[dict], period: str, config: dict) -> list[dict]:
    """Every catalogued criterion for one case; unmapped columns and nulls give not_evaluable."""
    return [_evaluate(rule, case, rows, period, config) for rule in config["criteria"]]


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def _history_block(rows: list[dict], columns: set[str]) -> list[dict]:
    return [{"period": row["period"], **{c: row.get(c) for c in sorted(columns) if c in row}} for row in rows]


def _new_periods(case: dict, ctx: dict) -> list[str]:
    """Flagged months that no earlier run alerted for this person (past_alerts.py)."""
    seen = ctx["alerted"].get(str(case["entity_id"]), set())
    return [p for p in _flagged_periods(case, ctx["scored"]) if p not in seen]


def _v3_case(case: dict, rank: int, ctx: dict) -> dict:
    rows = _monthly(case, ctx["time_col"])
    flagged = _new_periods(case, ctx)
    period = flagged[-1]
    drivers = _drivers(case, rows, period)
    mapped = [c for c in ctx["config"]["columns"].values() if c]
    ref = _entity_ref(str(case["entity_id"]), ctx["key"])
    return {"case_id": _case_id(ref), "entity_ref": ref, "rank": rank, "flagged_periods": flagged,
            "representative_period": period,
            "scores": {"iforest": _score(case["detectors"].get("iforest")),
                       "vae": _score(case["detectors"].get("vae")),
                       "combined": _score(case["detectors"].get(_combined_name(case)))},
            "detectors": {"in_if_top": bool(case["detectors"]["iforest"].get("selected")),
                          "in_vae_top": bool(case["detectors"]["vae"].get("selected")),
                          "selected_by": "combined"},
            "drivers": drivers,
            "history": _history_block(rows, set(mapped) | ctx["agent_columns"] | {d["feature"] for d in drivers}),
            "criteria": evaluate_criteria(case, rows, period, ctx["config"]),
            "review": _review_block(ctx["marks"].get(str(case["entity_id"]))),
            "data_quality": _data_quality(rows, mapped)}


def _code_version() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _run_block(cases: dict, manifest: dict, rows_periods: list[str], meta: dict) -> dict:
    scored = sorted({_period(p) for p in cases["oot_periods"]})
    rows_periods = rows_periods or scored
    return {"run_id": cases["run_id"], "created_at": manifest.get("created") or datetime.now(timezone.utc).isoformat(),
            "data_origin": "synthetic" if meta.get("synthetic") else "real",
            "entity_ref_method": "hmac_sha256" if meta.get("pseudonymized") else "plain",
            "periods": {"panel_start": min(rows_periods), "panel_end": max(rows_periods),
                        "scored_periods": scored},
            "models": {"combiner": "fusion_cauchy" if meta.get("fusion") else manifest.get("vae_input", "stacked")},
            "config_sha256": meta.get("config_sha256"), "code_version": _code_version()}


def _review_summary(review: dict | None) -> dict:
    if not review:
        return {"applied": False, "grace_months": 0, "discarded_action": "flag", "files": []}
    return {"applied": True, "grace_months": int(review["grace_months"]),
            "discarded_action": review["in_grace_action"],
            "files": [{k: f[k] for k in ("folder", "name", "sha256", "rows")} for f in review["files"]]}


def _read_review(review_path: str | None) -> dict | None:
    if not review_path or not Path(review_path).exists():
        return None
    return json.loads(Path(review_path).read_text(encoding="utf-8"))


def _write_validated(document: dict, out_dir: str) -> Path:
    import jsonschema

    jsonschema.validate(document, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / "top5_investigation.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    return path


def _catalog(config: dict) -> list[dict]:
    return [{"id": r["id"], "version": str(config["version"]), "name": r["name"], "family": r["family"],
             "inputs": r["inputs"], "rule": r["rule"]} for r in config["criteria"]]


def _context(cases: dict, manifest: dict, config: dict, review: dict | None, key: bytes | None,
             alerted: dict, agent_columns: set) -> dict:
    return {"time_col": manifest["panel_schema"]["time_col"], "config": config, "key": key,
            "alerted": alerted, "agent_columns": agent_columns,
            "scored": sorted({_period(p) for p in cases["oot_periods"]}),
            "marks": {str(m["entity_id"]): m for m in (review or {}).get("cases", [])}}


def _v3_cases(cases: dict, ctx: dict) -> list[dict]:
    """Highest detector percentile first, ties by entity; people with nothing new to alert are left out."""
    fresh = [case for case in cases["cases"] if _new_periods(case, ctx)]
    ranked = sorted(fresh, key=lambda c: (-_max_percentile(c), str(c["entity_id"])))
    return [_v3_case(case, rank, ctx) for rank, case in enumerate(ranked, start=1)]


def _panel_periods(v3_cases: list[dict]) -> list[str]:
    return [row["period"] for case in v3_cases for row in case["history"]]


def build_top5_export(*, cases_path: str, review_path: str | None, out_dir: str, synthetic: bool,
                      config_sha256: str | None = None, criteria_path: str | Path = CRITERIA_PATH,
                      alerted: dict | None = None, agent_columns: set | None = None) -> dict:
    """Write ``top5_investigation.json`` (contract v3) beside the run's other reports.

    Reads the package only; scores, selection and the package files are never changed.
    ``alerted`` holds the months earlier runs already alerted per person; they do not come out again.
    ``agent_columns`` are the columns the local agent ranks by; each case carries their history.
    ``MV_PSEUDONYM_KEY`` set: entity references are HMAC-SHA256 pseudonyms; unset: real IDs.
    """
    cases = verified_package(cases_path)
    manifest = read_strict_json(Path(cases_path).parent / "manifest.json")
    config = yaml.safe_load(Path(criteria_path).read_text(encoding="utf-8"))
    review = _read_review(review_path)
    key = pseudonym_key()
    v3_cases = _v3_cases(cases, _context(cases, manifest, config, review, key, alerted or {}, agent_columns or set()))
    meta = {"synthetic": synthetic, "pseudonymized": key is not None, "config_sha256": config_sha256,
            "fusion": any("fusion" in c["detectors"] for c in cases["cases"])}
    document = {"schema_version": "3.0.0", "run": _run_block(cases, manifest, _panel_periods(v3_cases), meta),
                "selection": {"percentile": 95, "unit": "entity", "entity_aggregation": "max",
                              "population_entities": int(manifest["oot_population_count"]),
                              "selected_entities": len(v3_cases), "tie_rule": "include_ties",
                              "already_alerted_entities": len(cases["cases"]) - len(v3_cases)},
                "review_memory": _review_summary(review),
                "criteria_catalog": _catalog(config), "cases": v3_cases}
    path = _write_validated(document, out_dir)
    met = sum(1 for case in v3_cases for c in case["criteria"] if c["status"] == "met")
    return {"json": str(path), "cases": len(v3_cases), "criteria_met": met, "pseudonymized": key is not None,
            "already_alerted": len(cases["cases"]) - len(v3_cases)}
