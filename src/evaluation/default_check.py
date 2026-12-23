"""Per-run re-check of methodological defaults with planted anomalies (ledger row 9.8).

Data sources / inputs: the run's own panel (a COPY of the real validation block
and the history before it), models trained on train rows only, and a scoring
callback per arm. Writes ``real_data_default_check.{json,md}``.
Created: 2026-11-30
Last modified: 2026-12-23
Changelog: 2026-12-23 — rows indexed by person once. 2026-11-30 — first version (spec from the statistical audit thread).
           2026-11-30 — fusion arms (rule and fusion-vs-single re-check, audit §6);
                        a switch also needs Holm p < ALPHA, not only a CI above zero;
                        dependency planting draws every column from a different donor.

Why: a default chosen on synthetic data must be re-checked on the data it is
used on (standing project rule). Labels are absent on a real run, so we plant
anomalies of known types into a copy of the real validation block and measure
which arm puts them in the P95 queue. Models are never refit on the planted
copy and the real OOT block is never touched.

Limit, stated in every output: planted anomalies measure sensitivity to the
anomaly types WE define (ADBench-style generators, Han et al. NeurIPS 2022),
not detection of real fraud.

Types: global (beyond the train max), local (inside the population band but
>= 6 sd from the entity's own history; entities with >= 3 prior periods),
dependency (every column of the row taken from a different entity in the same
period: marginals kept, joint structure broken), clustered (a near-identical small group
in one period). Contextual is reported "not tested" unless a seasonal column is
configured.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluation.benchmark_stats import chance_recall, compare_family, paired_comparison
from src.reporting.decision_visuals import figure_links_md
from src.evaluation.power import mdd_paired_mean, power_verdict

TYPES = ("global", "local", "dependency", "clustered")
QUEUE_PCT = 95.0
PRACTICAL_MARGIN = 0.02
CAPACITIES = (0.01, 0.02, 0.05, 0.10, 0.20)   # share of entities; 0.05 is the P95 queue
ALPHA = 0.05
LIMIT_NOTE = ("Planted anomalies test sensitivity to the anomaly types defined here, "
              "not detection of real fraud.")


@dataclass(frozen=True)
class Panel:
    """The slice of the run's panel the check works on (history + validation block)."""

    frame: pd.DataFrame          # rows of validation entities up to the last validation period
    val_rows: np.ndarray         # bool, rows of `frame` in the validation block
    entity_col: str
    time_col: str
    numeric_cols: tuple
    train_max: pd.Series         # per numeric column, train rows only
    train_min: pd.Series
    train_quantiles: pd.DataFrame  # index: 0.02, 0.95, 0.98

    @cached_property
    def entities(self) -> np.ndarray:
        """Entity of each row as plain objects: pandas 3 copies its text column again on every ``to_numpy``."""
        return self.frame[self.entity_col].to_numpy(dtype=object)

    @cached_property
    def rows_of(self) -> dict:
        """``{entity: its row numbers, ascending}``, so finding a person does not read the whole panel."""
        return pd.Series(self.entities).groupby(self.entities, sort=False).indices


def plant(panel: Panel, seed: int, per_type: int, types: Sequence[str] = TYPES,
          columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Return a planted copy of ``panel.frame`` and ``{type: [entity ids]}``."""
    rng = np.random.default_rng(seed)
    frame = panel.frame.copy()
    cols = list(columns or panel.numeric_cols)
    # Planted values are real-valued; integer source columns become float in the copy only.
    frame[list(panel.numeric_cols)] = frame[list(panel.numeric_cols)].astype(float)
    val_idx = np.flatnonzero(panel.val_rows)
    pool = list(rng.permutation(pd.unique(panel.entities[val_idx])))
    planted = {}
    for kind in types:
        planter = _PLANTERS[kind]
        planted[kind] = planter(frame, panel, rng, pool, per_type, cols)
    return frame, planted


def _val_row_of(panel, entity, rng):
    rows = panel.rows_of[entity]
    return int(rng.choice(rows[panel.val_rows[rows]]))


def _plant_global(frame, panel, rng, pool, k, cols):
    chosen = [pool.pop() for _ in range(min(k, len(pool)))]
    for ent in chosen:
        col = cols[rng.integers(len(cols))]
        span = panel.train_max[col] - panel.train_min[col]
        frame.iat[_val_row_of(panel, ent, rng), frame.columns.get_loc(col)] = \
            panel.train_max[col] + max(span, 1.0) * rng.uniform(0.5, 1.5)
    return chosen


def _local_value(history: np.ndarray, lo: float, hi: float):
    mean, sd = history.mean(), history.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        return None
    for target in (mean + 6 * sd, mean - 6 * sd):
        if lo <= target <= hi:
            return target
    return None


def _plant_local(frame, panel, rng, pool, k, cols):
    chosen, times = [], frame[panel.time_col].to_numpy()
    for ent in list(pool):
        if len(chosen) >= k:
            break
        row = _val_row_of(panel, ent, rng)
        rows = panel.rows_of[ent]
        prior = rows[times[rows] < times[row]]
        if len(prior) < 3:
            continue
        col = cols[rng.integers(len(cols))]
        value = _local_value(frame[col].to_numpy(float)[prior],
                             panel.train_quantiles.loc[0.02, col], panel.train_quantiles.loc[0.95, col])
        if value is None:
            continue
        frame.iat[row, frame.columns.get_loc(col)] = value
        pool.remove(ent)
        chosen.append(ent)
    return chosen


def _plant_dependency(frame, panel, rng, pool, k, cols):
    """Every column of the row from a different random donor in the same period.

    Each value is a real value of its column (marginals kept) but the row's joint
    structure is that of independent columns, the dependency anomaly of ADBench
    (Han et al. 2022). The first version swapped one column from one donor, which
    leaves the row almost unchanged and was at chance for every arm.
    """
    chosen = [pool.pop() for _ in range(min(k, len(pool)))]
    ents, times = panel.entities, frame[panel.time_col].to_numpy()
    for ent in chosen:
        row = _val_row_of(panel, ent, rng)
        donors = np.flatnonzero((times == times[row]) & (ents != ent))
        for col in cols:
            loc = frame.columns.get_loc(col)
            frame.iat[row, loc] = frame.iat[int(rng.choice(donors)), loc]
    return chosen


def _plant_clustered(frame, panel, rng, pool, k, cols):
    ents, times = panel.entities, frame[panel.time_col].to_numpy()
    period = times[np.flatnonzero(panel.val_rows)[0]]
    present = set(ents[(times == period) & panel.val_rows])
    members = [e for e in pool if e in present][:k]
    picked = list(rng.choice(cols, size=min(3, len(cols)), replace=False))
    centre = {c: panel.train_quantiles.loc[0.98, c] for c in picked}
    for ent in members:
        row = int(np.flatnonzero((ents == ent) & (times == period))[0])
        for c in picked:
            frame.iat[row, frame.columns.get_loc(c)] = centre[c] * (1 + 1e-3 * rng.standard_normal())
        pool.remove(ent)
    return members


_PLANTERS = {"global": _plant_global, "local": _plant_local,
             "dependency": _plant_dependency, "clustered": _plant_clustered}


def score_changed_entities(panel: Panel, score_rows: Callable) -> Callable[[pd.DataFrame], dict]:
    """``score_frame`` that rescores only the entities a planting changed.

    ``score_rows(frame, rows)`` returns ``{arm: scores of rows}``. A planting touches a few tens of
    entities, so on a 20,000-entity panel rescoring all of them repeats almost all of the work. Only for
    arms whose score of a row depends on that row's own entity alone (no cross-entity statistics).
    """
    ents, _ = pd.factorize(panel.frame[panel.entity_col])
    clean: dict = {}

    def score_frame(frame: pd.DataFrame) -> dict:
        if not clean:
            clean.update(score_rows(panel.frame, panel.val_rows))
        touched = np.isin(ents, np.unique(ents[_changed_rows(panel, frame)]))
        scores = {arm: np.array(values, dtype=float) for arm, values in clean.items()}
        if touched.any():
            part = score_rows(frame.loc[touched].reset_index(drop=True), panel.val_rows[touched])
            for arm, values in part.items():
                scores[arm][touched[panel.val_rows]] = values
        return scores

    return score_frame


def _changed_rows(panel: Panel, frame: pd.DataFrame) -> np.ndarray:
    changed = np.zeros(len(frame), dtype=bool)
    for col in panel.numeric_cols:
        old = pd.to_numeric(panel.frame[col]).to_numpy(dtype=float, na_value=np.nan)
        new = frame[col].to_numpy(dtype=float, na_value=np.nan)
        changed |= (old != new) & ~(np.isnan(old) & np.isnan(new))
    return changed


def _entity_scores(scores, panel: Panel) -> pd.Series:
    ents = panel.entities[panel.val_rows]
    return pd.Series(np.asarray(scores, float)).groupby(ents).max()


def measure(entity_scores: pd.Series, planted: Mapping[str, list]) -> dict:
    cut = np.percentile(entity_scores.to_numpy(), QUEUE_PCT)
    queue = set(entity_scores.index[entity_scores.to_numpy() >= cut])
    out = {f"recall_{t}": (len(queue & set(e)) / len(e) if e else float("nan")) for t, e in planted.items()}
    tested = [out[f"recall_{t}"] for t, e in planted.items() if e]
    out["macro_recall"] = float(np.mean(tested)) if tested else float("nan")
    y = entity_scores.index.isin([e for ents in planted.values() for e in ents])
    out["entity_pr_auc"] = float(average_precision_score(y, entity_scores.to_numpy())) if y.any() else float("nan")
    out["chance_recall"] = chance_recall(len(queue), len(entity_scores))
    return out


def run_check(panel: Panel, score_frame: Callable[[pd.DataFrame], Mapping[str, np.ndarray]],
              decisions: Mapping[str, tuple[str, Sequence[str]]], n_plantings: int = 10,
              per_type: int = 20, seed0: int = 9800, types: Sequence[str] = TYPES,
              columns: Sequence[str] | None = None) -> dict:
    """Plant ``n_plantings`` times, score every arm, decide each default.

    Each type is planted and scored in its own pass, so types never compete for
    the same P95 queue slots; ``per_type`` is capped at half the queue so a
    perfect arm can reach recall 1. ``score_frame(frame)`` returns per-arm
    scores for ``frame``'s validation rows. ``decisions`` maps a decision name to
    ``(current_default_arm, [arms])``.
    """
    per_type = _budget(panel, per_type)
    runs = [_one_planting(panel, score_frame, seed0 + i, per_type, types, columns)
            for i in range(n_plantings)]
    result = {"limit": LIMIT_NOTE, "n_plantings": n_plantings, "per_type": per_type,
              "contextual": "not tested (no seasonal column configured)", "runs": runs,
              "summary": _summary(runs)}
    result["decisions"] = {name: decide(runs, ref, arms) for name, (ref, arms) in decisions.items()}
    return result


def _one_planting(panel, score_frame, seed, per_type, types, columns) -> dict:
    arms: dict[str, dict] = {}
    counts = {}
    for kind in types:
        frame, planted = plant(panel, seed, per_type, types=(kind,), columns=columns)
        counts[kind] = len(planted[kind])
        if not planted[kind]:
            continue
        for arm, scores in score_frame(frame).items():
            ent_scores = _entity_scores(scores, panel)
            m = measure(ent_scores, planted)
            arms.setdefault(arm, {}).setdefault("_curves", []).append(recall_curve(ent_scores, planted[kind]))
            arms.setdefault(arm, {})[f"recall_{kind}"] = m[f"recall_{kind}"]
            arms[arm].setdefault("_pr", []).append(m["entity_pr_auc"])
            arms[arm]["chance_recall"] = m["chance_recall"]
    for arm, m in arms.items():
        m["entity_pr_auc"] = float(np.mean(m.pop("_pr")))
        curves = m.pop("_curves")
        m["macro_recall"] = float(np.mean([v for k, v in m.items() if k.startswith("recall_")]))
        m["recall_curve"] = np.mean(curves, axis=0).round(4).tolist()
    return {"seed": seed, "planted": counts, "arms": arms}


def recall_curve(entity_scores: pd.Series, planted: Sequence) -> list:
    """Recall of ``planted`` entities in the top ``c`` share of entities, for each c in CAPACITIES."""
    order = entity_scores.sort_values(ascending=False, kind="stable").index
    target = set(planted)
    out = []
    for c in CAPACITIES:
        top = set(order[:max(1, int(np.ceil(c * len(order))))])
        out.append(len(top & target) / len(target) if target else float("nan"))
    return out


def _budget(panel: Panel, per_type: int) -> int:
    n_ent = pd.unique(panel.frame[panel.entity_col].to_numpy()[panel.val_rows]).size
    queue = int(np.floor(n_ent * (1 - QUEUE_PCT / 100)))
    return int(max(1, min(per_type, queue // 2)))


def _summary(runs) -> dict:
    arms = runs[0]["arms"].keys()
    return {a: {k: float(np.nanmean([r["arms"][a][k] for r in runs])) for k in runs[0]["arms"][a]
                if k != "recall_curve"} for a in arms}


def write_figures(result: dict, out_dir) -> list:
    """Recall-at-capacity curves (bootstrap band over plantings) and one forest plot per decision."""
    from src.reporting.decision_visuals import forest_plot, recall_capacity_curve

    out = Path(out_dir)
    curves = {a: np.array([r["arms"][a]["recall_curve"] for r in result["runs"]]) for a in result["summary"]}
    figs = [("Default re-check: recall at queue capacity (planted anomalies)",
             recall_capacity_curve(CAPACITIES, curves, str(out / "default_check_recall_capacity.png")))]
    for name, d in result["decisions"].items():
        if d.get("comparisons"):
            figs.append((f"Default re-check: {name} paired contrasts",
                         forest_plot(d["comparisons"], d["reference"], str(out / f"default_check_forest_{name}.png"),
                                     margin=PRACTICAL_MARGIN)))
    return [(t, p) for t, p in figs if p]


def decide(runs, reference: str, arms: Sequence[str]) -> dict:
    per = {a: [r["arms"][a]["macro_recall"] for r in runs] for a in arms}
    chance = [r["arms"][reference]["chance_recall"] for r in runs]
    power = decision_power(per, reference)
    # "At chance" = macro recall not significantly above a random queue's (CI includes it).
    if not any(paired_comparison(v, chance).ci_low > 0 for v in per.values()):
        return {"verdict": "inconclusive", "reference": reference, "power": power,
                "why": f"Every arm is at chance (~{np.mean(chance):.2f}) on this panel's planted anomalies."}
    comparisons = {a: c.as_dict() for a, c in compare_family(per, reference).items()}
    return {**_verdict(reference, comparisons), "power": power}


def decision_power(per: Mapping[str, Sequence[float]], reference: str) -> dict:
    """MDD of the paired macro-recall comparison at 80% power, Holm's first step (alpha/m).

    Uses the largest per-arm SD of paired differences (conservative) and the
    number of plantings; never the observed effect.
    """
    ref = np.asarray(per[reference], float)
    others = [a for a in per if a != reference]
    sds = [float(np.std(np.asarray(per[a], float) - ref, ddof=1)) for a in others] or [float("nan")]
    mdd = mdd_paired_mean(max(sds), len(ref), m=max(1, len(others)))
    return power_verdict(mdd, PRACTICAL_MARGIN, n=len(ref))


def _verdict(reference: str, comparisons: dict) -> dict:
    better = {a: c for a, c in comparisons.items()
              if c["ci_low"] > 0 and c["mean_diff"] >= PRACTICAL_MARGIN and c["p_holm"] < ALPHA}
    if not better:
        return {"verdict": "keep", "reference": reference, "comparisons": comparisons,
                "why": f"No arm beats {reference} by >= {PRACTICAL_MARGIN} macro recall with a CI above "
                       f"zero and Holm p < {ALPHA}."}
    best = max(better, key=lambda a: better[a]["mean_diff"])
    c = better[best]
    return {"verdict": "switch", "reference": reference, "recommend": best, "comparisons": comparisons,
            "why": f"{best} beats {reference} by {c['mean_diff']:+.3f} macro recall "
                   f"(95% CI {c['ci_low']:+.3f} to {c['ci_high']:+.3f}, Holm p={c['p_holm']:.3g}, "
                   f"{c['wins']}/{c['n']} plantings)."}


def with_fusion_arms(panel: Panel, score_frame: Callable[[pd.DataFrame], Mapping[str, np.ndarray]],
                     members: Sequence[str], rules: Sequence[str], suffix: str = "") -> Callable[[pd.DataFrame], dict]:
    """Add ``fusion_<rule><suffix>`` arms that fuse ``members`` exactly as the pipeline does.

    ``suffix`` lets one check hold fusions of different member sets side by side
    (ledger 11.10: with and without the own-history detector).

    Each member is calibrated on its scores for the CLEAN (unplanted) validation
    block, as Phase 7b calibrates on validation rows, then planted frames are
    mapped through that fixed calibration and combined with each rule. Planted
    rows never move the calibration, so a planted anomaly cannot calibrate itself away.
    """
    from src.models.fusion import ScoreCalibrator, fuse_surprisals

    clean = score_frame(panel.frame)
    missing = [m for m in members if m not in clean]
    if missing:
        raise KeyError(f"fusion members {missing} are not arms of score_frame ({sorted(clean)})")
    calibrator = ScoreCalibrator.fit({m: clean[m] for m in members})

    def fused_frame(frame: pd.DataFrame) -> dict:
        scores = dict(score_frame(frame))
        z = calibrator.transform_surprisal({m: scores[m] for m in members})
        for rule in rules:
            scores[f"fusion_{rule}{suffix}"] = fuse_surprisals(z, rule)
        return scores

    return fused_frame


def with_lane_arm(panel: Panel, score_frame: Callable[[pd.DataFrame], Mapping[str, np.ndarray]],
                  primary: str, lane: str, share: float, name: str) -> Callable[[pd.DataFrame], dict]:
    """Add arm ``name``: the P95 queue of ``primary`` with ``share`` of it reserved for ``lane`` (ledger 13.4).

    Same queue policy as the shipped option (``src.models.fusion.own_history_lane``),
    applied to each planted frame's validation rows with the panel's entities.
    """
    from src.models.fusion import own_history_lane

    def laned_frame(frame: pd.DataFrame) -> dict:
        scores = dict(score_frame(frame))
        ents = panel.entities[panel.val_rows]
        rows = np.ones(len(ents), dtype=bool)
        scores[name] = own_history_lane(scores[primary], scores[lane], ents, rows, share,
                                        queue_pct=QUEUE_PCT)[0]
        return scores

    return laned_frame


def write_check(result: dict, out_dir, figures: Sequence = ()) -> tuple[str, str]:
    """JSON + Markdown; ``figures`` are ``(title, path)`` pairs linked relative to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js, md = out / "real_data_default_check.json", out / "real_data_default_check.md"
    js.write_text(json.dumps(result, indent=2, default=float, allow_nan=True), encoding="utf-8")
    links = [(t, os.path.relpath(p, out).replace(os.sep, "/")) for t, p in figures]
    md.write_text(to_markdown(result) + figure_links_md(links), encoding="utf-8")
    return str(js), str(md)


def _power_line(power: dict | None) -> str:
    if not power or power.get("mdd_at_80_power") is None:
        return "Power: not computable for this run."
    text = (f"Power: smallest detectable macro-recall difference at 80% power = {power['mdd_at_80_power']:.3f} "
            f"(n = {power.get('n')} plantings; practical margin {power['practical_margin']}).")
    return text + (" **Underpowered:** " + power["note"] if power["status"] == "underpowered" else "")


def to_markdown(result: dict) -> str:
    lines = ["# Re-check of defaults on this run's data (planted anomalies)", "",
             f"_{result['limit']}_ {result['n_plantings']} plantings, {result['per_type']} entities "
             f"per type; contextual: {result['contextual']}.", ""]
    for name, d in result["decisions"].items():
        head = f"**{name}: {d['verdict'].upper()}**" + (f" → {d['recommend']}" if d.get("recommend") else "")
        lines += [f"{head} (current: {d['reference']}). {d['why']}", _power_line(d.get("power")), ""]
    lines += ["| Arm | Macro recall | " + " | ".join(TYPES) + " | Entity PR-AUC | Chance |",
              "|---|---|" + "---|" * len(TYPES) + "---|---|"]
    for arm, s in result["summary"].items():
        cells = " | ".join(f"{s.get('recall_' + t, float('nan')):.2f}" for t in TYPES)
        lines.append(f"| {arm} | {s['macro_recall']:.3f} | {cells} | {s['entity_pr_auc']:.3f} | "
                     f"{s['chance_recall']:.2f} |")
    return "\n".join(lines) + "\n"


def build_panel(df: pd.DataFrame, schema, train_mask, val_mask) -> Panel:
    """History + validation block of the validation entities, with train-only column stats."""
    from src.data.loader import key_columns

    ent_col, time_col = schema.entity_col, schema.time_col
    val = np.asarray(val_mask, bool)
    last = df.loc[val, time_col].max()
    keep = df[ent_col].isin(df.loc[val, ent_col]).to_numpy() & (df[time_col] <= last).to_numpy()
    frame = df.loc[keep].reset_index(drop=True)
    numeric = [c for c in df.select_dtypes("number").columns if c not in key_columns(schema)]
    train = df.loc[np.asarray(train_mask, bool), numeric]
    return Panel(frame=frame, val_rows=val[keep], entity_col=ent_col, time_col=time_col,
                 numeric_cols=tuple(numeric), train_max=train.max(), train_min=train.min(),
                 train_quantiles=train.quantile([0.02, 0.95, 0.98]))
