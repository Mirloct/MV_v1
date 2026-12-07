"""Coverage of the contextual and local anomaly types: capacity-free metrics, an
information ceiling, local-density references on the panel view, the optional
own-history fusion member (ledger 11.10) and a top-k false-positive taxonomy.

Gap analysis of 2026-11-30, items 12, 13 and 17. Pre-registration (fixed before
seeds 601-620 were generated): ``docs/panel_features.md``, section
"Pre-registered: seeds 601-620". Development seeds 901-905 chose nothing that is
tested here except the own-history scale and context, which were picked on them
and are therefore re-tested on 601-620.

Why new metrics
---------------
The P95 entity queue holds k = 5% of the OOT entities (100 of 2,000), while the
synthetic panel plants ~150 anomalous entities, ~100 of them global or
collective. Recall of a hard type inside that queue mixes two things: whether a
detector can tell the type from normal entities, and whether the easy types
already filled the queue. Each type is therefore also scored against CLEAN
entities only (other anomalous entities removed): entity ROC-AUC and recall at a
5% false-positive rate. Those measure detection, not queue competition.

Ceiling
-------
The generator plants a contextual anomaly as a December-sized withdrawal drawn
independently of the entity's level (``src/data/synthetic.py``). Even a detector
that knows every entity's true level and the generator's distributions cannot
separate all of them: about 1 in 9 lands BELOW the entity's usual level.
``contextual_ceiling`` computes that Bayes-optimal entity AUC by simulation
from the generator's own constants, so every arm is read against what is
possible, not against 1.0.

Arms (all fitted on train rows, scored out of sample on OOT)
------------------------------------------------------------
* ``if_robust``: the shipped forest view (untransformed up to an affine map).
* ``vae``: the shipped VAE input (standardised on train), default settings.
* ``fusion_shipped``: Cauchy fusion of the two, calibrated on validation (shipped default).
* ``own_raw``: own-history detector, raw scale, no context (PR #18's ``own_z_max``).
* ``own_history``: own-history detector, log scale, period context (ledger 11.10 option).
* ``fusion_shipped_own_history``: the shipped fusion plus ``own_history`` (third member).
* ``if_panel_ctx`` / ``if_panel_peer``: forest with panel features and the month
  or peer-group (``segment``) residual (PR #18).
* ``knn_panel`` / ``lof_panel``: kNN distance and LOF on the standardised panel
  view (the same columns as ``if_panel_ctx``), so local-density methods see the
  within-entity contrasts. PR #18 benchmarked them without panel features only.

Usage::

    python tools/anomaly_coverage_benchmark.py --seed-start 601 --seeds 20 --out docs/validation/...

Synthetic benchmarks establish mechanism, not operational detection rates.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from score_fusion_benchmark import _entity_queue_rows, _load_seed, _population, _recall, _vae  # noqa: E402
from src.evaluation.benchmark_stats import chance_recall, compare_family, holm_adjust, paired_comparison  # noqa: E402
from src.models import IsolationForestDetector  # noqa: E402
from src.models.fusion import ScoreCalibrator, fuse_surprisals  # noqa: E402
from src.models.own_history import OwnHistoryDetector  # noqa: E402
from src.preprocessing import fit_transform_panel, split_matrix_for_model  # noqa: E402

TYPES = ("contextual", "local", "global", "collective", "flat_spike", "early_jump")
#: Optional history shapes for families F6/F7 (`--shapes`), fractions of entities.
SHAPES = {"frac_flat_spike": 0.015, "frac_early_jump": 0.015, "frac_late_entry": 0.03}
#: Reserved-capacity lanes for the own-history detector (family F5): share of the queue.
LANES = {"lane10_own_history": 0.10, "lane25_own_history": 0.25}
SHORT_HISTORY_MAX_PRIOR = 3
FPR = 0.05
TAXONOMY_ARMS = ("fusion_shipped", "fusion_shipped_own_history", "own_history", "if_robust")
PANEL_COLS = ("account_balance", "monthly_transactions_amount", "withdrawal_amount", "income",
              "avg_transaction_amount", "monthly_transactions_count")


# -- information ceiling ------------------------------------------------------ #
def contextual_ceiling(n: int = 200_000, oot_periods: int = 3, seed: int = 0) -> dict:
    """Bayes-optimal entity AUC / TPR at 5% FPR for the generator's contextual type.

    Oracle knows each entity's true log level and every distribution; it scores
    an entity by the largest likelihood ratio over its OOT rows. Constants are
    read from ``src/data/synthetic.py`` so a generator change moves the ceiling.
    """
    from scipy.stats import norm

    from src.data import synthetic as g

    rng = np.random.default_rng(seed)
    sd_e, sd_m = g._WITHDRAWAL_SIGMA_ENTITY, g._WITHDRAWAL_SIGMA_MONTH
    shift = np.log(np.linspace(2.0, 3.0, 201))                      # December multiplier U(2, 3)

    def log_lr(x, mu):
        anom = np.mean(norm.pdf(x[..., None] - 6.3 - shift, scale=0.6), axis=-1)
        return np.log(anom + 1e-300) - norm.logpdf(x, mu[:, None], sd_m)

    mu = rng.normal(6.3, sd_e, n)
    clean = mu[:, None] + rng.normal(0, sd_m, (n, oot_periods))
    anom = clean.copy()
    anom[:, 0] = 6.3 + rng.normal(0, 0.6, n) + rng.choice(shift, n)
    s0, s1 = log_lr(clean, mu).max(1), log_lr(anom, mu).max(1)
    y = np.r_[np.zeros(n), np.ones(n)]
    return {"entity_auc": float(roc_auc_score(y, np.r_[s0, s1])),
            "tpr_at_5pct_fpr": float(np.mean(s1 > np.quantile(s0, 1 - FPR))),
            "share_below_own_level": float(np.mean(anom[:, 0] < mu)), "n_simulated": n}


# -- arms ---------------------------------------------------------------------- #
def _forest(df, schema, train, val, seed, **panel):
    X, _k, names = fit_transform_panel(df, schema, fit_mask=train, numeric_transform="robust",
                                       impute_numeric="zero", random_state=seed, **panel)
    X_if = np.asarray(split_matrix_for_model(np.asarray(X, dtype=np.float32), names, "iforest")[0])
    return X_if, IsolationForestDetector(random_state=seed).fit(X_if[train | val]).score_samples(X_if)


def _density(X, fit_rows):
    """kNN (5th-neighbour distance) and LOF (20 neighbours) on the train-standardised view."""
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    Z = StandardScaler().fit(X[fit_rows]).transform(X)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    dist, _ = NearestNeighbors(n_neighbors=5).fit(Z[fit_rows]).kneighbors(Z)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Z[fit_rows])
    return {"knn_panel": dist[:, -1], "lof_panel": -lof.score_samples(Z)}


def _own(df, schema, train, scale, context):
    det = OwnHistoryDetector(schema.entity_col, schema.time_col, columns=list(PANEL_COLS),
                             scale=scale, context=context).fit(df, train)
    return det.score_samples(df), det


def _fuse(scores: dict, val) -> np.ndarray:
    cal = ScoreCalibrator.fit({n: s[val] for n, s in scores.items()})
    return fuse_surprisals(cal.transform_surprisal(scores), "cauchy")


def _vae_scores(df, schema, train, val, seed, workdir):
    from sklearn.preprocessing import StandardScaler

    X, _k, _n = fit_transform_panel(df, schema, fit_mask=train, numeric_transform="yeo-johnson",
                                    impute_numeric="zero", add_panel_features=False, random_state=seed)
    X = np.asarray(X, dtype=np.float32)
    X_std = StandardScaler().fit(X[train]).transform(X).astype(np.float32)
    return _vae(X_std, train, val, seed, workdir, "cov")


def _own_z_feature_max(df, schema, train, seed, method, min_history=3):
    """Largest |own_z| of the pipeline's panel features, classic (mean/std) or robust (R-10)."""
    X, _k, names = fit_transform_panel(df, schema, fit_mask=train, numeric_transform="passthrough",
                                       impute_numeric="zero", add_panel_features=True, random_state=seed,
                                       panel_feature_cols=PANEL_COLS, own_z_method=method,
                                       own_z_min_history=min_history)
    cols = [i for i, n in enumerate(names) if n.endswith("_own_z")]
    return np.abs(np.asarray(X, dtype=float)[:, cols]).max(axis=1)


def lane_scores(primary, lane, oot, ents, share) -> np.ndarray:
    """Scores whose P95 entity queue = top (k - q) by ``primary``, then the q best by ``lane`` not yet in it.

    Queue policy, not a new detector. q = round(share * k) slots are reserved for
    the lane detector's highest entities that the primary queue did not already
    take (a lane that re-queued the primary's own picks would add nothing: the
    own-history detector's top entities are mostly globals the fusion already
    has). The chosen entities' OOT rows are lifted above every other row, in
    queue order, so the entity-deduplicated P95 queue is exactly this set.
    """
    k = _entity_queue_rows(primary, oot, ents)[1]
    q = int(round(share * k))
    idx = np.flatnonzero(oot)

    def by_entity(s):
        return pd.Series(s[idx], index=idx).groupby(ents[idx]).max().sort_values(ascending=False, kind="stable")

    first = list(by_entity(primary).index[:k - q])
    taken = set(first)
    extra = [e for e in by_entity(lane).index if e not in taken][:q]
    order = {e: i for i, e in enumerate(first + extra)}
    base = pd.Series(primary).rank(pct=True).to_numpy()          # in (0, 1]
    bonus = np.array([len(order) - order[e] if (o and e in order) else 0.0 for e, o in zip(ents, oot)])
    return np.where(bonus > 0, 2.0 + bonus, base)


def build_arms(df, schema, train, val, seed, workdir, with_vae=True) -> tuple[dict, OwnHistoryDetector]:
    arms = {"if_robust": _forest(df, schema, train, val, seed, add_panel_features=False)[1]}
    X_ctx, arms["if_panel_ctx"] = _forest(df, schema, train, val, seed, add_panel_features=True,
                                          contextual_residual="period")
    arms["if_panel_peer"] = _forest(df, schema, train, val, seed, add_panel_features=True,
                                    contextual_residual="peer", peer_group_col="segment")[1]
    arms.update(_density(X_ctx, train | val))
    arms["own_raw"], _ = _own(df, schema, train, "raw", "none")
    arms["own_history"], det = _own(df, schema, train, "log", "period")
    if with_vae:
        arms["vae"] = _vae_scores(df, schema, train, val, seed, workdir)
        pair = {"iforest": arms["if_robust"], "vae": arms["vae"]}
        arms["fusion_shipped"] = _fuse(pair, val)
        arms["fusion_shipped_own_history"] = _fuse({**pair, "own_history": arms["own_history"]}, val)
    arms["own_z_feat_classic"] = _own_z_feature_max(df, schema, train, seed, "classic")
    arms["own_z_feat_robust"] = _own_z_feature_max(df, schema, train, seed, "robust")
    arms["own_z_feat_robust_h5"] = _own_z_feature_max(df, schema, train, seed, "robust", min_history=5)
    arms["if_panel_classic"] = _forest(df, schema, train, val, seed, add_panel_features=True,
                                       contextual_residual="period", own_z_method="classic")[1]
    return arms, det


def add_lanes(arms, oot, ents) -> None:
    """Family F5 arms: the shipped fusion with own-history, plus a reserved own-history lane."""
    if "fusion_shipped_own_history" not in arms:
        return
    for name, share in LANES.items():
        arms[name] = lane_scores(arms["fusion_shipped_own_history"], arms["own_history"], oot, ents, share)


# -- metrics -------------------------------------------------------------------- #
def _entity_frame(scores, types, oot, ents) -> pd.DataFrame:
    """One row per OOT entity: max score and its anomaly type ("none" if clean)."""
    f = pd.DataFrame({"e": ents[oot], "s": scores[oot], "t": types[oot]})
    typ = f.loc[f["t"] != "none"].groupby("e")["t"].first()
    out = f.groupby("e")["s"].max().to_frame()
    out["t"] = typ.reindex(out.index).fillna("none")
    return out


def type_separability(scores, types, oot, ents) -> dict:
    """Per type, against CLEAN entities only: entity ROC-AUC and recall at a 5% FPR."""
    ent = _entity_frame(scores, types, oot, ents)
    clean = ent.loc[ent["t"] == "none", "s"].to_numpy()
    cut = np.quantile(clean, 1 - FPR)
    out = {}
    for t in TYPES:
        pos = ent.loc[ent["t"] == t, "s"].to_numpy()
        if pos.size == 0:
            out[f"auc_{t}"] = out[f"tpr5_{t}"] = float("nan")
            continue
        y = np.r_[np.zeros(clean.size), np.ones(pos.size)]
        out[f"auc_{t}"] = float(roc_auc_score(y, np.r_[clean, pos]))
        out[f"tpr5_{t}"] = float(np.mean(pos > cut))
    out["auc_macro"] = float(np.nanmean([out[f"auc_{t}"] for t in TYPES[:4]]))
    return out


def short_history_fpr(scores, types, oot, ents, short) -> float:
    """Share of clean short-history entities above the clean entities' 95% quantile (0.05 = no bias)."""
    ent = _entity_frame(scores, types, oot, ents)
    clean = ent.loc[ent["t"] == "none", "s"]
    sel = clean[clean.index.isin(short)]
    if sel.empty:
        return float("nan")
    return float(np.mean(sel.to_numpy() > np.quantile(clean.to_numpy(), 1 - FPR)))


def arm_metrics(arms, types, oot, ents, short=()) -> dict:
    y = types != "none"
    out = {}
    for name, s in arms.items():
        q, _k = _entity_queue_rows(s, oot, ents)
        ent = _entity_frame(s, types, oot, ents)
        out[name] = {**_recall(q, types, oot, ents), **type_separability(s, types, oot, ents),
                     "fpr5_short": short_history_fpr(s, types, oot, ents, short),
                     "oot_entity_pr_auc": float(average_precision_score(ent["t"] != "none", ent["s"])),
                     "oot_pr_auc": float(average_precision_score(y[oot], s[oot]))}
    return out


# -- false-positive taxonomy --------------------------------------------------- #
def _entity_slices(df, schema, oot, det) -> pd.DataFrame:
    """Per OOT entity: history depth, driver column of its own-history max, segment, size tercile."""
    ents = df[schema.entity_col].astype(str).to_numpy()
    depth = df.groupby(schema.entity_col).cumcount().to_numpy()
    z = det.column_z(df).abs()
    driver = np.where(z.max(axis=1).to_numpy() > 0, z.idxmax(axis=1).to_numpy(), "no_history")
    f = pd.DataFrame({"e": ents, "depth": depth, "driver": driver, "zmax": z.max(axis=1).to_numpy(),
                      "segment": df["segment"].astype(str).to_numpy(),
                      "size": df["account_balance"].to_numpy()})[oot]
    top = f.sort_values("zmax", ascending=False, kind="stable").drop_duplicates("e").set_index("e")
    size = f.groupby("e")["size"].median()
    top["size"] = pd.qcut(size.reindex(top.index).rank(method="first"), 3, labels=["small", "mid", "large"])
    top["depth"] = pd.cut(top["depth"], [-1, 2, 5, 10_000], labels=["<3 prior", "3-5 prior", ">=6 prior"])
    top["driver"] = top["driver"].where(top["zmax"] >= 3.0, "none (max |z| < 3)")
    return top[["depth", "driver", "segment", "size"]].astype(str)


def fp_taxonomy(arms, types, oot, ents, slices) -> dict:
    """Share of each slice among top-k false positives vs among all clean entities."""
    out = {}
    for name in [a for a in TAXONOMY_ARMS if a in arms]:
        q, _k = _entity_queue_rows(arms[name], oot, ents)
        ent = _entity_frame(arms[name], types, oot, ents)
        clean = ent.index[ent["t"] == "none"]
        fps = [e for e in {ents[r] for r in q} if e in set(clean)]
        out[name] = {"n_false_positives": len(fps), "n_queue": int(len(q)), "slices": {
            dim: {"fp_share": slices.loc[fps, dim].value_counts(normalize=True).to_dict() if fps else {},
                  "clean_share": slices.loc[clean, dim].value_counts(normalize=True).to_dict()}
            for dim in slices.columns}}
    return out


# -- driver ---------------------------------------------------------------------- #
def _short_history_entities(df, schema, oot) -> set:
    """OOT entities with at most ``SHORT_HISTORY_MAX_PRIOR`` prior periods at their last OOT row."""
    prior = df.groupby(schema.entity_col).cumcount().to_numpy()
    f = pd.DataFrame({"e": df[schema.entity_col].astype(str).to_numpy(), "p": prior})[oot]
    last = f.groupby("e")["p"].max()
    return set(last.index[last <= SHORT_HISTORY_MAX_PRIOR])


def run_once(seed: int, n_individuals: int, workdir: str, with_vae: bool = True, shapes: bool = False) -> dict:
    df, schema, types, split, ents = _load_seed(seed, n_individuals, workdir, **(SHAPES if shapes else {}))
    train, val, oot = split.train_mask, split.val_mask, split.oot_mask
    arms, det = build_arms(df, schema, train, val, seed, workdir, with_vae)
    add_lanes(arms, oot, ents)
    short = _short_history_entities(df, schema, oot)
    pop = _population(types, oot, ents)
    k = _entity_queue_rows(arms["if_robust"], oot, ents)[1]
    slices = _entity_slices(df, schema, oot, det)
    return {"seed": seed, "queue_capacity": k, "chance_recall": chance_recall(k, pop["n_entities_oot"]),
            "population": pop, "validation_months": sorted(set(pd.to_datetime(df.loc[val, schema.time_col]).dt.month)),
            "n_short_history_clean": len(short), "shapes": bool(shapes),
            "arms": arm_metrics(arms, types, oot, ents, short), "fp_taxonomy": fp_taxonomy(arms, types, oot, ents, slices)}


# Pre-registered families: (reference, [arms], [metrics]); Holm over arms x metrics in each.
FAMILIES = {
    "F1_own_history_in_fusion": ("fusion_shipped", ["fusion_shipped_own_history"],
                                 ["macro_types", "local", "contextual"]),
    "F2_log_period_vs_raw": ("own_raw", ["own_history"], ["auc_local", "auc_contextual"]),
    "F3_density_on_panel_view": ("if_panel_ctx", ["knn_panel", "lof_panel"], ["auc_macro", "auc_local"]),
    "F4_peer_vs_month_residual": ("if_panel_ctx", ["if_panel_peer"], ["auc_contextual"]),
    # Round 2 (2026-12-07), pre-registered in docs/panel_features.md before seeds 701-720 / 801-820.
    "F5_reserved_own_history_lane": ("fusion_shipped_own_history", list(LANES),
                                     ["local", "contextual", "macro_types"]),
    "F6_robust_vs_classic_own_z": ("own_z_feat_classic", ["own_z_feat_robust", "own_z_feat_robust_h5"],
                                   ["auc_flat_spike", "auc_early_jump", "fpr5_short"]),
    "F7_forest_robust_vs_classic_own_z": ("if_panel_classic", ["if_panel_ctx"], ["auc_flat_spike", "fpr5_short"]),
}


def _family_applies(runs, ref, arms, metrics) -> bool:
    """Every arm was run and the reference has every metric (shape metrics need --shapes)."""
    first = runs[0]["arms"]
    return all(a in first for a in [ref, *arms]) and all(np.isfinite(first[ref].get(m, np.nan)) for m in metrics)


def family_tests(runs) -> dict:
    out = {}
    for fam, (ref, arms, metrics) in FAMILIES.items():
        if not _family_applies(runs, ref, arms, metrics):
            continue
        cells = {(a, m): paired_comparison([r["arms"][a][m] for r in runs], [r["arms"][ref][m] for r in runs])
                 for a in arms for m in metrics}
        adj = holm_adjust([c.p_wilcoxon for c in cells.values()])
        out[fam] = {"reference": ref, "m": len(cells),
                    "tests": {f"{a} | {m}": {**c.as_dict(), "p_holm": float(p)}
                              for (a, m), c, p in zip(cells, cells.values(), adj)}}
    return out


def summarise(runs) -> pd.DataFrame:
    rows = [{"arm": arm, **pd.DataFrame([r["arms"][arm] for r in runs]).mean().to_dict()}
            for arm in runs[0]["arms"]]
    return pd.DataFrame(rows)


def taxonomy_summary(runs) -> dict:
    """Pooled over seeds: per arm, slice and level, FP share vs clean share, lift and a paired CI."""
    out = {}
    for arm in runs[0]["fp_taxonomy"]:
        dims = runs[0]["fp_taxonomy"][arm]["slices"]
        out[arm] = {"n_false_positives": int(sum(r["fp_taxonomy"][arm]["n_false_positives"] for r in runs)),
                    "slices": {d: _slice_rows(runs, arm, d) for d in dims}}
    return out


def _slice_rows(runs, arm, dim) -> dict:
    levels = sorted({lv for r in runs for lv in r["fp_taxonomy"][arm]["slices"][dim]["clean_share"]})
    rows = {}
    for lv in levels:
        fp = [r["fp_taxonomy"][arm]["slices"][dim]["fp_share"].get(lv, 0.0) for r in runs]
        cl = [r["fp_taxonomy"][arm]["slices"][dim]["clean_share"].get(lv, 0.0) for r in runs]
        c = paired_comparison(fp, cl) if len(runs) > 1 else None
        rows[lv] = {"fp_share": float(np.mean(fp)), "clean_share": float(np.mean(cl)),
                    "lift": float(np.mean(fp) / np.mean(cl)) if np.mean(cl) > 0 else float("nan"),
                    "diff_ci": [c.ci_low, c.ci_high] if c else None}
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=901, help="901-905 are the spent development seeds")
    ap.add_argument("--n-individuals", type=int, default=2000)
    ap.add_argument("--no-vae", action="store_true", help="skip the VAE and both fusion arms (fast)")
    ap.add_argument("--shapes", action="store_true",
                    help="plant the optional history shapes (flat spikes, early jumps, late entrants) for F6/F7")
    ap.add_argument("--out", default=".")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        runs = [run_once(s, args.n_individuals, tmp, not args.no_vae, args.shapes)
                for s in range(args.seed_start, args.seed_start + args.seeds)]
    table = summarise(runs)
    tests = family_tests(runs)
    result = {"args": vars(args), "contextual_ceiling": contextual_ceiling(), "summary": table.to_dict("records"),
              "family_tests": tests, "fp_taxonomy": taxonomy_summary(runs), "runs": runs}
    pd.set_option("display.width", 260)
    print(table.round(3).to_string(index=False))
    print("ceiling", result["contextual_ceiling"])
    for fam, f in tests.items():
        print(f"\n{fam} (vs {f['reference']}, Holm over {f['m']})")
        for k, c in f["tests"].items():
            print(f"  {k:42s} {c['mean_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] "
                  f"W/T/L {c['wins']}/{c['ties']}/{c['losses']} p_holm={c['p_holm']:.3g}")
    os.makedirs(args.out, exist_ok=True)
    name = (f"anomaly_coverage_benchmark{'_shapes' if args.shapes else ''}"
            f"_seeds{args.seed_start}-{args.seed_start + args.seeds - 1}.json")
    with open(os.path.join(args.out, name), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()
