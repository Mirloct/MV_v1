"""Pre-execution benchmark: score-level fusion versus IF -> VAE stacking.

Question
--------
The pipeline ships one queue. By default the Isolation Forest's score is fed
to the VAE as an extra input column ("stacking") and only the VAE ranks.
The appendix of ``docs/leakage_free_pipeline.md`` measured that this costs the
VAE accuracy and does not carry the forest's ranking into the queue. The
literature's alternative is *score-level* combination: score each detector
separately, put the scores on a common scale, and combine them (Aggarwal &
Sathe 2017, *Outlier Ensembles*; Zimek, Campello & Sander 2014; Kriegel et al.
2011 on score unification).

This script measures the arms on the project's own synthetic panel (four
labelled anomaly types) with the project's own leak-free preprocessing and
both detectors at their default settings (no tuning):

* ``stacked_vae``   -- today's default: train-only IF score appended to the VAE input
* ``if_only``, ``vae_only`` -- the parallel detectors on their own
* ``fusion_mean``   -- mean of the two calibrated tail probabilities
* ``fusion_max``    -- max of the two (an entity enters if either model flags it)
* ``fusion_fisher`` -- ``-log(1-p_if) - log(1-p_vae)`` (Fisher-style; rewards one
  very extreme model more than the mean does, less than the max)
* ``round_robin``   -- alternate the two models' own queues (per-model capacity floor)

Calibration (the common scale): each model's score is mapped to its empirical
CDF on the **validation** rows (``fusion.ScoreCalibrator``), so neither the
labels nor any OOT/test row is used to build the scale.

Metric: entity-level recall of each anomaly type inside the OOT P95 queue
(entity-deduplicated, the project's control cut), plus row-level PR-AUC on the
OOT block. Usage::

    python tools/score_fusion_benchmark.py --seeds 3 --n-individuals 2000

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

from sklearn.metrics import average_precision_score  # noqa: E402

from src.data.loader import load_or_generate_panel  # noqa: E402
from src.data.synthetic import generate_synthetic_panel  # noqa: E402
from src.evaluation.splits import chronological_split  # noqa: E402
from src.models import IsolationForestDetector, VAEDetector, build_stacked_matrix  # noqa: E402
from src.models.fusion import FUSION_RULES, ScoreCalibrator, fuse_scores, round_robin_order  # noqa: E402
from src.preprocessing import fit_transform_panel, split_matrix_for_model  # noqa: E402


def _entity_queue_rows(scores, oot, ents, pct=95.0):
    idx = np.flatnonzero(oot)
    frame = pd.DataFrame({"row": idx, "entity": ents[idx], "score": scores[idx]})
    best = frame.sort_values("score", ascending=False, kind="stable").drop_duplicates("entity")
    k = int(np.ceil(len(best) * (100.0 - pct) / 100.0))
    return best["row"].to_numpy()[:k], k


def _recall(queue_rows, types, oot, ents):
    qe = {ents[r] for r in queue_rows}
    out = {}
    for t in sorted(set(types[oot]) - {"none"}):
        e = {ents[i] for i in np.flatnonzero(oot & (types == t))}
        out[t] = len(e & qe) / len(e) if e else float("nan")
    anyt = {ents[i] for i in np.flatnonzero(oot & (types != "none"))}
    out["all_types"] = len(anyt & qe) / len(anyt) if anyt else float("nan")
    return out


def _vae(X, train, val, seed, workdir, tag):
    det = VAEDetector(random_state=seed)
    fit_rows = train | val
    det.fit(X[fit_rows], checkpoint_dir=os.path.join(workdir, f"ckpt_{tag}_{seed}"), resume=False,
            valid_mask=val[fit_rows])
    return det.score_samples(X)


def _load_case(seed: int, n_individuals: int, workdir: str):
    """Synthetic panel, its schema, per-row anomaly types and the chronological split."""
    res = generate_synthetic_panel(n_individuals=n_individuals, n_periods=16,
                                   out_path=os.path.join(workdir, f"d{seed}.csv"),
                                   ground_truth_path=os.path.join(workdir, f"g{seed}.parquet"), seed=seed)
    df, schema = load_or_generate_panel(data_path=res.out_path)
    gt = pd.read_parquet(res.ground_truth_path) if res.ground_truth_path.endswith(".parquet") \
        else pd.read_csv(res.ground_truth_path)
    gt = df[["entity_id", "period"]].astype(str).merge(
        gt.assign(entity_id=gt["entity_id"].astype(str), period=gt["period"].astype(str)),
        on=["entity_id", "period"], how="left")
    types = gt["anomaly_type"].fillna("none").to_numpy(dtype=object)
    split = chronological_split(df, time_col=schema.time_col, n_val_periods=2, n_test_periods=3, n_oot_periods=3)
    return df, schema, types, split


def _round_robin_arm(s_if, s_vae_std, oot, ents, types):
    """Each model's own entity queue, alternated, at the IF queue's capacity k."""
    k = _entity_queue_rows(s_if, oot, ents)[1]
    full_if, _ = _entity_queue_rows(s_if, oot, ents, 0.0)
    full_vae, _ = _entity_queue_rows(s_vae_std, oot, ents, 0.0)
    chosen = set(round_robin_order([ents[r] for r in full_if], [ents[r] for r in full_vae])[:k])
    rr_rows = [r for r in full_if if ents[r] in chosen]  # one row per entity; recall is entity-level
    return chosen, {**_recall(rr_rows, types, oot, ents), "oot_pr_auc": float("nan")}


def run_once(seed: int, n_individuals: int, workdir: str) -> dict:
    df, schema, types, split = _load_case(seed, n_individuals, workdir)
    train, val, oot = split.train_mask, split.val_mask, split.oot_mask
    ents = df[schema.entity_col].astype(str).to_numpy()

    X, _keys, names = fit_transform_panel(df, schema, fit_mask=train, numeric_transform="yeo-johnson",
                                          impute_numeric="zero", add_panel_features=False, random_state=seed)
    X = np.asarray(X, dtype=np.float32)
    X_if, _ = split_matrix_for_model(X, names, "iforest")
    X_if = np.asarray(X_if)

    if_det = IsolationForestDetector(random_state=seed).fit(X_if[train | val])
    s_if = if_det.score_samples(X_if)
    s_vae = _vae(X, train, val, seed, workdir, "par")
    stack_det = IsolationForestDetector(random_state=seed).fit(X_if[train])
    stacked = build_stacked_matrix(X, stack_det.score_samples(X_if), fit_mask=train, feature_names=names)
    s_stacked = _vae(np.asarray(stacked.X, dtype=np.float32), train, val, seed, workdir, "stk")
    # Control for the confound inside stacking: build_stacked_matrix also
    # re-standardises EVERY column on train. Same scaler, no forest column.
    from sklearn.preprocessing import StandardScaler
    X_std = StandardScaler().fit(X[train]).transform(X).astype(np.float32)
    s_vae_std = _vae(X_std, train, val, seed, workdir, "std")

    cal = ScoreCalibrator.fit({"iforest": s_if[val], "vae": s_vae[val]})
    p = cal.transform({"iforest": s_if, "vae": s_vae})
    cal_std = ScoreCalibrator.fit({"iforest": s_if[val], "vae": s_vae_std[val]})
    p_std = cal_std.transform({"iforest": s_if, "vae": s_vae_std})
    arms = {"stacked_vae": s_stacked, "if_only": s_if, "vae_only": s_vae, "vae_std_only": s_vae_std}
    for rule in FUSION_RULES:
        arms[f"fusion_{rule}"] = fuse_scores(p, rule)
        arms[f"fusion_std_{rule}"] = fuse_scores(p_std, rule)
    y = (types != "none")
    out = {}
    for name, s in arms.items():
        q, k = _entity_queue_rows(s, oot, ents)
        out[name] = {**_recall(q, types, oot, ents), "oot_pr_auc": float(average_precision_score(y[oot], s[oot]))}
    k = _entity_queue_rows(s_if, oot, ents)[1]
    chosen, out["round_robin"] = _round_robin_arm(s_if, s_vae_std, oot, ents, types)
    if_entities = {ents[r] for r in _entity_queue_rows(s_if, oot, ents)[0]}
    queues = {n: {ents[r] for r in _entity_queue_rows(s, oot, ents)[0]} for n, s in arms.items()}
    queues["round_robin"] = chosen
    overlap = {n: len(q & if_entities) / k for n, q in queues.items()}
    return {"seed": seed, "queue_capacity": k, "arms": out, "share_of_if_queue_kept": overlap}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-individuals", type=int, default=2000)
    ap.add_argument("--out", default=".")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        runs = [run_once(s, args.n_individuals, tmp) for s in range(1, args.seeds + 1)]
    paired = {arm: [r["arms"][arm]["all_types"] - r["arms"]["stacked_vae"]["all_types"] for r in runs]
              for arm in runs[0]["arms"]}
    rows = []
    for arm in runs[0]["arms"]:
        vals = pd.DataFrame([r["arms"][arm] for r in runs])
        rows.append({"arm": arm, **{f"{c}": vals[c].mean() for c in vals.columns},
                     "all_types_sd": vals["all_types"].std(ddof=1),
                     "vs_stacked_mean": float(np.mean(paired[arm])),
                     "vs_stacked_wins": f"{sum(d > 0 for d in paired[arm])}/{len(runs)}",
                     "keeps_if_queue": float(np.mean([r["share_of_if_queue_kept"].get(arm, np.nan) for r in runs]))})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "score_fusion_benchmark.json"), "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "runs": runs, "summary": table.to_dict("records")}, fh, indent=2,
                  default=float)


if __name__ == "__main__":
    main()
