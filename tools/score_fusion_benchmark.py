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

Statistical audit additions (2026-11-30, docs/statistical_audit_2026-11-30.md):

* chance level of every queue metric (random queue recall = k / N entities) and
  row prevalence / entity prevalence next to PR-AUC;
* entity-level PR-AUC (entity score = max over its OOT rows), the unit the
  queue actually ranks, next to the row-level one;
* parameter-free references fitted on train only: ``robust_z_max`` and ``ecod``;
* ``fusion_std_mean_if_train``: fusion whose forest is fitted on train only, so
  its validation reference is out-of-sample (measures the in-sample bias);
* per-detector share of OOT and test rows above the validation P95 with no
  injected drift (the empirical null of the 15% drift alarm);
* paired 95% CIs, exact sign and Wilcoxon tests, Holm-adjusted over the arms
  (``src/evaluation/benchmark_stats.py``), against ``stacked_vae``, ``if_only``
  and ``ecod``;
* ``--seed-start`` so a default chosen on seeds 1..10 can be confirmed on fresh
  seeds (e.g. ``--seed-start 101 --seeds 20``).

Gap-review additions (2026-11-30, docs/panel_features.md):

* ``if_panel_classic`` / ``if_panel_robust`` / ``if_panel_robust_ctx``: the same
  forest with within-entity contrast features (classic mean/std own_z, robust
  median/MAD own_z, and robust + same-month residual), R-10/R-11, on the
  forest's shipped numeric view, so their reference is ``if_robust``;
* ``knn`` and ``lof``: local-density references (PyOD defaults) on the
  standardised (Yeo-Johnson) matrix, where distances are comparable across
  columns, fitted on the forest's rows. Registered seeds 401-420.
* ``own_z_max`` and ``fusion_if_panel_ownz``: an own-history detector alone and
  fused (Cauchy) with the panel forest; pre-registered hypothesis, confirmed or
  refuted on seeds 501-520 against ``if_panel_robust``.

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
from src.evaluation.benchmark_stats import chance_recall, compare_family  # noqa: E402
from src.evaluation.naive_baselines import ecod_scores, robust_z_max  # noqa: E402
from src.models.fusion import (FUSION_RULES, ScoreCalibrator, fuse_scores, fuse_surprisals,  # noqa: E402
                               round_robin_order, tail_exceedance)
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
    # Equal weight per type: "all_types" is weighted by how many entities each
    # type happens to have in OOT, which changes with the seed (collective
    # groups of 20-50 entities land in OOT on some seeds only).
    out["macro_types"] = float(np.nanmean(list(out.values()))) if out else float("nan")
    anyt = {ents[i] for i in np.flatnonzero(oot & (types != "none"))}
    out["all_types"] = len(anyt & qe) / len(anyt) if anyt else float("nan")
    return out


def _entity_ap(scores, y, oot, ents):
    """PR-AUC with one point per entity (its max OOT score): the unit the queue ranks."""
    frame = pd.DataFrame({"e": ents[oot], "s": scores[oot], "y": y[oot]}).groupby("e").agg(s=("s", "max"), y=("y", "max"))
    return float(average_precision_score(frame["y"], frame["s"]))


def _population(types, oot, ents):
    """Denominators that every metric must be read against."""
    n_ent = len(set(ents[oot]))
    per_type = {t: len({ents[i] for i in np.flatnonzero(oot & (types == t))}) for t in sorted(set(types[oot]) - {"none"})}
    anyt = len({ents[i] for i in np.flatnonzero(oot & (types != "none"))})
    return {"n_entities_oot": n_ent, "n_anomalous_entities": {**per_type, "all_types": anyt},
            "row_prevalence_oot": float(np.mean(types[oot] != "none")), "entity_prevalence_oot": anyt / n_ent}


def _exceedance(scores_by_model, val, blocks):
    """Share of each block above each model's own validation P95 (no drift injected)."""
    cal = ScoreCalibrator.fit({n: s[val] for n, s in scores_by_model.items()})
    z = cal.transform_surprisal(scores_by_model)
    return {b: {**tail_exceedance(z, m), "n_rows": int(m.sum())} for b, m in blocks.items()}


IF_TRANSFORMS = ("robust", "quantile", "standard")


def _if_transform_arms(df, schema, train, val, seed):
    """IF on its own numeric transform (R-06): Yeo-Johnson pulls tails toward the bulk.

    Same columns, same forest, only the numeric transform of the IF view changes.
    ``quantile`` maps every value beyond the training range to the same cap, so
    it is expected to lose global anomalies; it is here to show that, not to win.
    """
    out = {}
    for name in IF_TRANSFORMS:
        Xt, _k, nt = fit_transform_panel(df, schema, fit_mask=train, numeric_transform=name,
                                         impute_numeric="zero", add_panel_features=False, random_state=seed)
        Xt_if = np.asarray(split_matrix_for_model(np.asarray(Xt, dtype=np.float32), nt, "iforest")[0])
        out[f"if_{name}"] = IsolationForestDetector(random_state=seed).fit(Xt_if[train | val]).score_samples(Xt_if)
    return out


PANEL_ARMS = {
    # name: (own_z_method, contextual_residual). Same forest and numeric view as
    # `if_robust` (robust scaling = the shipped untransformed view up to a
    # per-column affine map, to which the forest is invariant); only the
    # within-entity contrast features are added (R-10/R-11). Compare with `if_robust`.
    "if_panel_classic": ("classic", "none"),
    "if_panel_robust": ("robust", "none"),
    "if_panel_robust_ctx": ("robust", "period"),
}


def _if_panel_arms(df, schema, train, val, seed):
    """IF with panel contrast features: classic own_z vs robust own_z vs + month residual."""
    out = {}
    for name, (method, context) in PANEL_ARMS.items():
        Xt, _k, nt = fit_transform_panel(df, schema, fit_mask=train, numeric_transform="robust",
                                         impute_numeric="zero", add_panel_features=True, random_state=seed,
                                         own_z_method=method, contextual_residual=context)
        Xt_if = np.asarray(split_matrix_for_model(np.asarray(Xt, dtype=np.float32), nt, "iforest")[0])
        out[name] = IsolationForestDetector(random_state=seed).fit(Xt_if[train | val]).score_samples(Xt_if)
    return out


def _own_history_arms(df, schema, train, val, seed, s_if_panel):
    """Own-history detector (gap review, pre-registered on seeds 501-520).

    Diagnostic on an unregistered seed: ``account_balance_own_z`` alone ranks
    the planted local anomalies at AUC 0.93, yet the forest that receives it
    among ~70 columns finds them at chance. ``own_z_max`` scores each row by
    its largest robust |own_z|; ``fusion_if_panel_ownz`` combines it with the
    panel forest by the shipped Cauchy rule, both calibrated on validation.
    """
    Xt, _k, nt = fit_transform_panel(df, schema, fit_mask=train, numeric_transform="passthrough",
                                     impute_numeric="zero", add_panel_features=True, random_state=seed)
    cols = [i for i, n in enumerate(nt) if n.endswith("_own_z")]
    own = np.abs(np.asarray(Xt, dtype=float)[:, cols]).max(axis=1)
    cal = ScoreCalibrator.fit({"iforest": s_if_panel[val], "own": own[val]})
    fused = fuse_surprisals(cal.transform_surprisal({"iforest": s_if_panel, "own": own}), "cauchy")
    return {"own_z_max": own, "fusion_if_panel_ownz": fused}


def _local_arms(X_if, fit_rows):
    """Local-density references (Breunig et al. 2000 LOF; Ramaswamy et al. 2000 kNN distance).

    PyOD defaults: kNN = distance to the 5th neighbour ("largest"), LOF with 20
    neighbours. Both fitted on the same rows as the forest (train + validation),
    so OOT rows are always scored out of sample.
    """
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

    ref = X_if[fit_rows]
    knn = NearestNeighbors(n_neighbors=5).fit(ref)
    dist, _ = knn.kneighbors(X_if)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(ref)
    return {"knn": dist[:, -1], "lof": -lof.score_samples(X_if)}


def _vae(X, train, val, seed, workdir, tag):
    det = VAEDetector(random_state=seed)
    fit_rows = train | val
    det.fit(X[fit_rows], checkpoint_dir=os.path.join(workdir, f"ckpt_{tag}_{seed}"), resume=False,
            valid_mask=val[fit_rows])
    return det.score_samples(X)


def _load_seed(seed: int, n_individuals: int, workdir: str, **generator_options):
    """Synthetic panel, its hidden labels aligned to panel rows, and the chronological split.

    ``generator_options`` go to ``generate_synthetic_panel`` (e.g. the optional
    history shapes); none given reproduces every earlier benchmark exactly.
    """
    res = generate_synthetic_panel(n_individuals=n_individuals, n_periods=16,
                                   out_path=os.path.join(workdir, f"d{seed}.csv"),
                                   ground_truth_path=os.path.join(workdir, f"g{seed}.parquet"), seed=seed,
                                   **generator_options)
    df, schema = load_or_generate_panel(data_path=res.out_path)
    gt = pd.read_parquet(res.ground_truth_path) if res.ground_truth_path.endswith(".parquet") \
        else pd.read_csv(res.ground_truth_path)
    gt = df[["entity_id", "period"]].astype(str).merge(
        gt.assign(entity_id=gt["entity_id"].astype(str), period=gt["period"].astype(str)),
        on=["entity_id", "period"], how="left")
    types = gt["anomaly_type"].fillna("none").to_numpy(dtype=object)
    split = chronological_split(df, time_col=schema.time_col, n_val_periods=2, n_test_periods=3, n_oot_periods=3)
    ents = df[schema.entity_col].astype(str).to_numpy()
    return df, schema, types, split, ents


def _round_robin(s_if, s_vae_std, types, oot, ents):
    """Each model's own entity queue, alternated, same capacity k (recall is entity-level)."""
    k = _entity_queue_rows(s_if, oot, ents)[1]
    full_if, _ = _entity_queue_rows(s_if, oot, ents, 0.0)
    full_vae, _ = _entity_queue_rows(s_vae_std, oot, ents, 0.0)
    chosen = set(round_robin_order([ents[r] for r in full_if], [ents[r] for r in full_vae])[:k])
    rr_rows = [r for r in full_if if ents[r] in chosen]
    metrics = {**_recall(rr_rows, types, oot, ents), "oot_pr_auc": float("nan"), "oot_entity_pr_auc": float("nan")}
    return metrics, chosen


def _arm_metrics(arms, types, oot, ents):
    y = (types != "none")
    out = {}
    for name, s in arms.items():
        q, _k = _entity_queue_rows(s, oot, ents)
        out[name] = {**_recall(q, types, oot, ents), "oot_pr_auc": float(average_precision_score(y[oot], s[oot])),
                     "oot_entity_pr_auc": _entity_ap(s, y, oot, ents)}
    return out


def run_once(seed: int, n_individuals: int, workdir: str) -> dict:
    df, schema, types, split, ents = _load_seed(seed, n_individuals, workdir)
    train, val, oot = split.train_mask, split.val_mask, split.oot_mask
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
    s_if_train = stack_det.score_samples(X_if)          # forest fitted on train only
    cal_oos = ScoreCalibrator.fit({"iforest": s_if_train[val], "vae": s_vae_std[val]})
    arms["fusion_std_mean_if_train"] = fuse_surprisals(
        cal_oos.transform_surprisal({"iforest": s_if_train, "vae": s_vae_std}), "mean")
    arms["robust_z_max"] = robust_z_max(X, train)
    arms["ecod"] = ecod_scores(X, train)
    arms.update(_if_transform_arms(df, schema, train, val, seed))
    arms.update(_if_panel_arms(df, schema, train, val, seed))
    arms.update(_own_history_arms(df, schema, train, val, seed, arms["if_panel_robust"]))
    arms.update(_local_arms(X_if, train | val))
    out = _arm_metrics(arms, types, oot, ents)
    out["round_robin"], chosen = _round_robin(s_if, s_vae_std, types, oot, ents)
    k = _entity_queue_rows(s_if, oot, ents)[1]
    if_entities = {ents[r] for r in _entity_queue_rows(s_if, oot, ents)[0]}
    queues = {n: {ents[r] for r in _entity_queue_rows(s, oot, ents)[0]} for n, s in arms.items()}
    queues["round_robin"] = chosen
    overlap = {n: len(q & if_entities) / k for n, q in queues.items()}
    pop = _population(types, oot, ents)
    blocks = {"test": split.test_mask, "oot": oot}
    drift_null = {"in_sample_if": _exceedance({"iforest": s_if, "vae": s_vae_std}, val, blocks),
                  "train_only_if": _exceedance({"iforest": s_if_train, "vae": s_vae_std}, val, blocks)}
    return {"seed": seed, "queue_capacity": k, "chance_recall": chance_recall(k, pop["n_entities_oot"]),
            "population": pop, "arms": out, "share_of_if_queue_kept": overlap,
            "exceedance_above_val_p95": drift_null}


REFERENCES = ("stacked_vae", "if_only", "ecod", "if_robust", "if_panel_robust")


def _per_seed(runs, metric):
    """Per-arm list over seeds; arms without the metric (round robin has no score) are left out."""
    vals = {arm: [r["arms"][arm][metric] for r in runs] for arm in runs[0]["arms"]}
    return {arm: v for arm, v in vals.items() if np.isfinite(v).any()}


def summarise(runs) -> pd.DataFrame:
    """Mean per arm and metric, with the chance level and prevalence beside them."""
    rows = []
    for arm in runs[0]["arms"]:
        vals = pd.DataFrame([r["arms"][arm] for r in runs])
        rows.append({"arm": arm, **{c: vals[c].mean() for c in vals.columns},
                     "all_types_sd": vals["all_types"].std(ddof=1),
                     "keeps_if_queue": float(np.mean([r["share_of_if_queue_kept"].get(arm, np.nan) for r in runs]))})
    table = pd.DataFrame(rows)
    table["chance_recall"] = float(np.mean([r["chance_recall"] for r in runs]))
    table["row_prevalence"] = float(np.mean([r["population"]["row_prevalence_oot"] for r in runs]))
    table["entity_prevalence"] = float(np.mean([r["population"]["entity_prevalence_oot"] for r in runs]))
    return table


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1,
                    help="first seed; use seeds never used to choose a default for confirmation (e.g. 101)")
    ap.add_argument("--n-individuals", type=int, default=2000)
    ap.add_argument("--out", default=".")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        runs = [run_once(s, args.n_individuals, tmp) for s in range(args.seed_start, args.seed_start + args.seeds)]
    table = summarise(runs)
    tests = {ref: {metric: {a: c.as_dict() for a, c in compare_family(_per_seed(runs, metric), ref).items()}
                   for metric in ("all_types", "macro_types", "oot_entity_pr_auc")}
             for ref in REFERENCES}
    pd.set_option("display.width", 240)
    print(table.round(3).to_string(index=False))
    for ref in REFERENCES:
        print(f"\nPaired vs {ref} (all_types recall; 95% CI; Wilcoxon p Holm-adjusted over {len(tests[ref]['all_types'])} arms)")
        for arm, c in tests[ref]["all_types"].items():
            print(f"  {arm:26s} {c['mean_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] "
                  f"W/T/L {c['wins']}/{c['ties']}/{c['losses']}  p_holm={c['p_holm']:.3f}")
    os.makedirs(args.out, exist_ok=True)
    name = f"score_fusion_benchmark_seeds{args.seed_start}-{args.seed_start + args.seeds - 1}.json"
    with open(os.path.join(args.out, name), "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "runs": runs, "summary": table.to_dict("records"), "paired_tests": tests},
                  fh, indent=2, default=float)


if __name__ == "__main__":
    main()
