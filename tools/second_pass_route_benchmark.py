"""Pre-execution benchmark: which second-pass route recovers the patterns a
dominant one hides?

Question
--------
Analysts report that one strong pattern ("ruleteo": money cycled through the
account -- large, many, in-and-out transactions) fills the whole review queue.
The hypothesis is *masking by queue saturation*: the pattern is real, but its
rows are so extreme on a few variables that every other anomaly type falls
below the P95 cut.

This script injects such a pattern into the project's own synthetic panel
(which already carries four labelled anomaly types: global, local, contextual,
collective), then measures, on the OOT block, how much of the *other* anomaly
mass each candidate route puts back into a fixed-capacity queue (P95 of the
entity-deduplicated OOT population -- the project's control cut).

Routes compared (all on the Isolation Forest, the cheaper detector, with the
project's own leak-free preprocessing):

A  baseline            -- no action (first pass)
B  drop_variables      -- remove the pattern's variables, refit
C  queue_only          -- keep the model, remove pattern rows from the queue
D  fit_and_queue       -- remove pattern rows from fit AND queue, refit
E  diversified_queue   -- keep the model, fill the queue round-robin across
                          deviation-profile clusters (no exclusion at all)
F  drop_vars_and_rows  -- B + D together

Pattern rows are identified two ways, because in production nobody has the
oracle: ``oracle`` (the injected truth) and ``rule`` (a transparent threshold
rule an analyst could write: both pattern variables above their train P99).

Usage::

    python tools/second_pass_route_benchmark.py --seeds 3 --n-individuals 3000

Prints a table and writes ``second_pass_route_benchmark.json`` to ``--out``.
Nothing here is imported by the pipeline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.ensemble import IsolationForest  # noqa: E402

from src.data.loader import load_or_generate_panel  # noqa: E402
from src.data.synthetic import generate_synthetic_panel  # noqa: E402
from src.evaluation.pattern_dominance import (  # noqa: E402
    assess_dominance,
    entity_queue,
    deviation_profile,
    signature_membership,
    diversified_order,
    robust_reference,
)
from src.evaluation.splits import chronological_split  # noqa: E402
from src.preprocessing import fit_transform_panel, split_matrix_for_model  # noqa: E402

PATTERN_VARS = ("monthly_transactions_amount", "monthly_transactions_count", "withdrawal_amount")


def _inject_pattern(df: pd.DataFrame, gt: pd.DataFrame, frac: float, rng) -> np.ndarray:
    """Multiply the pattern variables for a fraction of entities in OOT-ish months."""
    ents = df["entity_id"].unique()
    chosen = set(rng.choice(ents, size=max(1, int(frac * len(ents))), replace=False))
    clean = gt["anomaly_type"].to_numpy() == "none"
    # Recurrent behaviour across the WHOLE panel (train included): an entity
    # "ruletea" in ~half of its months, so the pattern also contaminates the fit.
    active = rng.random(len(df)) < 0.5
    mask = df["entity_id"].isin(chosen).to_numpy() & active & clean
    mult = rng.uniform(8.0, 15.0, size=int(mask.sum()))
    for col in PATTERN_VARS:
        vals = df.loc[mask, col].astype(float).to_numpy()
        df.loc[mask, col] = np.round(vals * mult) if col.endswith("count") else vals * mult
    return mask


def _queue(scores, oot_mask, entities, excluded=None, order=None, pct=95.0):
    """Entity-deduplicated OOT queue at the P95 cut; returns the set of queued row indices."""
    idx = np.flatnonzero(oot_mask)
    frame = pd.DataFrame({"row": idx, "entity": entities[idx], "score": scores[idx]})
    best = frame.sort_values("score", ascending=False).drop_duplicates("entity")
    k = int(np.ceil(len(best) * (100.0 - pct) / 100.0))  # capacity fixed by the FIRST pass
    if excluded is not None:
        best = best[~excluded[best["row"].to_numpy()]]
    if order is not None:
        rank = {r: i for i, r in enumerate(order)}
        best = best.assign(_o=best["row"].map(lambda r: rank.get(r, 10**9))).sort_values("_o")
    return set(best["row"].head(k).tolist()), k


def _fit_scores(X, fit_rows, seed):
    model = IsolationForest(n_estimators=300, max_samples=256, random_state=seed, n_jobs=-1)
    model.fit(X[fit_rows])
    return -model.score_samples(X)


def _recall(queue, types, oot_mask, entities, exclude_type="ruleteo"):
    """Entity-level recall of each non-pattern anomaly type inside the queue."""
    out = {}
    qe = {entities[r] for r in queue}
    for t in sorted(set(types[oot_mask]) - {"none", exclude_type}):
        ents = {entities[i] for i in np.flatnonzero(oot_mask & (types == t))}
        out[t] = len(ents & qe) / len(ents) if ents else float("nan")
    other = {entities[i] for i in np.flatnonzero(oot_mask & ~np.isin(types, ["none", exclude_type]))}
    out["other_total"] = len(other & qe) / len(other) if other else float("nan")
    pat = {entities[i] for i in np.flatnonzero(oot_mask & (types == exclude_type))}
    out["queue_share_pattern"] = len(pat & qe) / max(len(qe), 1)
    return out


def run_once(seed: int, n_individuals: int, frac: float, workdir: str) -> dict:
    rng = np.random.default_rng(seed)
    data_path = os.path.join(workdir, f"data_{seed}.csv")
    gt_path = os.path.join(workdir, f"gt_{seed}.parquet")
    res = generate_synthetic_panel(n_individuals=n_individuals, n_periods=16, out_path=data_path,
                                   ground_truth_path=gt_path, seed=seed)
    df, schema = load_or_generate_panel(data_path=res.out_path)
    gt = pd.read_parquet(res.ground_truth_path) if res.ground_truth_path.endswith(".parquet") \
        else pd.read_csv(res.ground_truth_path)
    gt = df[["entity_id", "period"]].astype(str).merge(
        gt.assign(entity_id=gt["entity_id"].astype(str), period=gt["period"].astype(str)),
        on=["entity_id", "period"], how="left")
    pattern = _inject_pattern(df, gt, frac, rng)
    types = gt["anomaly_type"].fillna("none").to_numpy(dtype=object)
    types[pattern] = "ruleteo"

    split = chronological_split(df, time_col=schema.time_col, n_val_periods=2,
                                n_test_periods=3, n_oot_periods=3)
    train, oot = split.train_mask, split.oot_mask
    ents = df[schema.entity_col].astype(str).to_numpy()

    def matrix(drop_cols=()):
        sub = df.drop(columns=list(drop_cols))
        X, _keys, names = fit_transform_panel(sub, schema, fit_mask=train, numeric_transform="yeo-johnson",
                                              impute_numeric="zero", add_panel_features=False,
                                              random_state=seed)
        X_if, _ = split_matrix_for_model(X, names, "iforest")
        return np.asarray(X_if)

    numeric = [c for c in df.select_dtypes("number").columns]
    ref = robust_reference(df.loc[train, numeric])
    p99 = df.loc[train, list(PATTERN_VARS[:1]) + [PATTERN_VARS[2]]].quantile(0.99)
    rule = ((df[PATTERN_VARS[0]] > p99[PATTERN_VARS[0]]) & (df[PATTERN_VARS[2]] > p99[PATTERN_VARS[2]])).to_numpy()
    signature = signature_membership(df[numeric], ref, list(PATTERN_VARS), min_share=0.5, min_z=3.0)

    X = matrix()
    base = _fit_scores(X, train, seed)
    results = {}
    q, k = _queue(base, oot, ents)
    results["A_baseline"] = _recall(q, types, oot, ents)
    Xb = matrix(PATTERN_VARS)
    results["B_drop_variables"] = _recall(_queue(_fit_scores(Xb, train, seed), oot, ents)[0], types, oot, ents)
    for label, excl in (("oracle", pattern), ("p99_rule", rule), ("signature_rule", signature)):
        results[f"C_queue_only[{label}]"] = _recall(_queue(base, oot, ents, excluded=excl)[0], types, oot, ents)
        sD = _fit_scores(X, train & ~excl, seed)
        results[f"D_fit_and_queue[{label}]"] = _recall(_queue(sD, oot, ents, excluded=excl)[0], types, oot, ents)
        sF = _fit_scores(Xb, train & ~excl, seed)
        results[f"F_drop_vars_and_rows[{label}]"] = _recall(_queue(sF, oot, ents, excluded=excl)[0], types, oot, ents)
    def verdict(scores, keep):
        q_rows, rest_rows = entity_queue(scores, oot & keep, ents, 95.0)
        r = assess_dominance(df.iloc[q_rows][numeric], df.iloc[rest_rows][numeric], ref, "iforest")
        return {"status": r.status, "largest_share": r.largest_share, "reason": r.reason}

    dominance = {"first_pass": verdict(base, np.ones(len(df), bool)),
                 "second_pass_signature": verdict(_fit_scores(X, train & ~signature, seed), ~signature)}
    dominance["first_pass_without_injected_pattern"] = verdict(base, ~pattern)
    cand = np.flatnonzero(oot)
    cand = cand[np.argsort(-base[cand])][: 4 * k]
    prof = deviation_profile(df.iloc[cand][numeric], ref)
    order = diversified_order(prof, base[cand], random_state=seed)
    results["E_diversified_queue"] = _recall(
        _queue(base, oot, ents, order=cand[order])[0], types, oot, ents)
    def pr(m):
        return {"precision": float((m & pattern).sum() / max(m.sum(), 1)),
                "recall": float((m & pattern).sum() / max(pattern.sum(), 1)),
                "flags_other_anomalies": int((m & ~np.isin(types, ["none", "ruleteo"])).sum())}
    return {"seed": seed, "queue_capacity": k, "dominance": dominance, "row_rules": {"p99_rule": pr(rule), "signature_rule": pr(signature)},
            "routes": results}


def _summary_table(runs: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """Mean and sample sd over seeds for every route metric, plus the display column order."""
    rows = []
    for r in runs[0]["routes"].keys():
        vals = pd.DataFrame([run["routes"][r] for run in runs])
        rows.append({"route": r, **{f"{c}_mean": vals[c].mean() for c in vals.columns},
                     **{f"{c}_sd": vals[c].std(ddof=1) for c in vals.columns}})
    table = pd.DataFrame(rows)
    lead = ("queue_share_pattern_mean", "other_total_mean")
    cols = ["route", *lead, "other_total_sd"] + [c for c in table.columns if c.endswith("_mean") and c not in lead]
    return table, cols


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1,
                    help="first seed; confirm a route on seeds that were not used to choose it")
    ap.add_argument("--n-individuals", type=int, default=3000)
    ap.add_argument("--pattern-frac", type=float, default=0.06)
    ap.add_argument("--out", default=".")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        seeds = range(args.seed_start, args.seed_start + args.seeds)
        runs = [run_once(s, args.n_individuals, args.pattern_frac, tmp) for s in seeds]
    table, cols = _summary_table(runs)
    pd.set_option("display.width", 200)
    print(table[cols].round(3).to_string(index=False))
    for run in runs:
        print("seed", run["seed"], "row-rule quality:", run["row_rules"])
        for key, val in run["dominance"].items():
            print("   dominance", key, "->", val["status"], "|", val["reason"])
    paired = _paired_vs_baseline(runs)
    _print_paired(paired)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "second_pass_route_benchmark.json"), "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "runs": runs, "summary": table.to_dict("records"), "paired_tests": paired},
                  fh, indent=2, default=float)


def _print_paired(paired: dict) -> None:
    print("\nRecall of other anomalies, paired vs baseline (95% CI, Wilcoxon p Holm-adjusted over routes):")
    for route, c in paired.items():
        print(f"  {route:24s} {c['mean_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] "
              f"W/T/L {c['wins']}/{c['ties']}/{c['losses']}  p_holm={c['p_holm']:.3f}")


def _paired_vs_baseline(runs, metric: str = "other_total") -> dict:
    """Each route against the first pass on the same seed (audit STAT-001/STAT-009)."""
    from src.evaluation.benchmark_stats import compare_family

    per_seed = {r: [run["routes"][r][metric] for run in runs] for r in runs[0]["routes"]}
    baseline = next(iter(per_seed))
    return {r: c.as_dict() for r, c in compare_family(per_seed, baseline).items()}


if __name__ == "__main__":
    main()
