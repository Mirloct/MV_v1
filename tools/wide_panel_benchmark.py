"""What about 100 inputs do to the detectors, on synthetic panels with known anomalies.

The shipped generator gives 20 model inputs. This benchmark widens them to 100:
30 noisy copies of real inputs (redundant) and 50 variables unrelated to the
planted anomalies (nuisance: Gaussian, heavy-tailed, zero-inflated counts, each
with a persistent person level). Every arm is scored on the same OOT months.

    python tools/wide_panel_benchmark.py --seeds 1711-1730 --out docs/validation/2026-12-27_wide_panel

Synthetic data: this measures mechanism, not detection of real fraud.
Pre-registration, seeds and results: docs/panel_100_variables.md.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.evaluation.benchmark_stats import chance_recall, compare_family  # noqa: E402
from src.evaluation.naive_baselines import ecod_scores, robust_z_max  # noqa: E402
from src.evaluation.variable_contribution import (  # noqa: E402
    _extreme, redundancy_clusters, spearman_matrix, study, visibility_of,
)
from src.models import IsolationForestDetector, VAEDetector  # noqa: E402
from src.models.fusion import ScoreCalibrator, fuse_surprisals  # noqa: E402
from src.models.own_history import OwnHistoryDetector  # noqa: E402
from src.preprocessing import fit_transform_panel  # noqa: E402
from src.preprocessing.iforest_view import IForestView  # noqa: E402

N_REDUNDANT, N_NUISANCE, N_PERIODS = 30, 50, 24
TRAIN_END, VAL_END, OOT_START = 15, 17, 21       # 0-based month index, inclusive ends
TYPES = ("global", "local", "contextual", "collective")
VAE_SEEDS = 5


def widen(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    """Add redundant and nuisance columns; returns the frame and each added column's role."""
    rng = np.random.default_rng(seed + 90_000)
    person = pd.factorize(df["entity_id"])[0]
    n_people = person.max() + 1
    numeric = [c for c in df.select_dtypes("number").columns]
    new, roles = {}, {}
    for i in range(N_REDUNDANT):
        source = numeric[i % len(numeric)]
        x = df[source].astype(float)
        spread = float(x.quantile(0.75) - x.quantile(0.25)) or float(x.std())
        new[f"red_{i:02d}"] = x * rng.uniform(0.5, 3) + rng.normal(0, 0.05 * spread, len(df))
        roles[f"red_{i:02d}"] = f"redundant:{source}"
    for i in range(N_NUISANCE):
        level = rng.normal(size=n_people)[person]
        z = 0.7 * level + 0.7 * rng.normal(size=len(df))
        kind = ("gauss", "heavy", "count")[i % 3]
        value = {"gauss": lambda: 50 + 10 * z, "heavy": lambda: np.exp(6 + 1.2 * z),
                 "count": lambda: rng.poisson(np.exp(0.8 * z)) * (rng.random(len(df)) < 0.3)}[kind]()
        new[f"nui_{i:02d}"] = value
        roles[f"nui_{i:02d}"] = f"nuisance:{kind}"
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), roles


def _load(seed: int, n: int, workdir: str):
    from src.data.loader import load_or_generate_panel
    from src.data.synthetic import generate_synthetic_panel

    g = generate_synthetic_panel(n_individuals=n, n_periods=N_PERIODS, out_path=f"{workdir}/d.csv",
                                 ground_truth_path=f"{workdir}/g.parquet", seed=seed)
    df, schema = load_or_generate_panel(data_path=g.out_path)
    truth = pd.read_parquet(g.ground_truth_path)
    def key(f):
        return f["entity_id"].astype(str) + "|" + pd.to_datetime(f["period"]).dt.strftime("%Y%m")
    types = key(df).map(dict(zip(key(truth), truth["anomaly_type"]))).fillna("none").to_numpy(object)
    month = pd.to_datetime(df["period"]).rank(method="dense").astype(int).to_numpy() - 1
    return df, schema, types, month


def _views(df, schema, train, seed):
    X, _, names, pipe = fit_transform_panel(df, schema, fit_mask=train, numeric_transform="yeo-johnson",
                                            categorical_encoding="onehot", rare_min_frequency=0.001,
                                            impute_numeric="zero", add_panel_features=False,
                                            random_state=seed, return_pipeline=True)
    dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    view = IForestView("untransformed").fit(pipe, names)
    scaled = StandardScaler().fit(dense[train]).transform(dense).astype(np.float32)
    return scaled, np.asarray(view.transform(df, X)), view.feature_names_


def _fit_forest(X, fit, seed, **kwargs):
    params = {"n_estimators": 300, "max_samples": min(4096, int(fit.sum())), "max_features": 1.0,
              "contamination": "auto", "n_jobs": 1, **kwargs}
    return IsolationForestDetector(random_state=seed, **params).fit(X[fit])


def _forest(X, fit, seed, **kwargs):
    return _fit_forest(X, fit, seed, **kwargs).score_samples(X)


def _visibility(X, train, val, fit, oot, ents, seed) -> dict:
    """Mean visibility of a one-variable extreme: forest, per-variable tail, and both fused."""
    det = _fit_forest(X, fit, seed)
    def tail(M):
        return robust_z_max(np.vstack([X[train], M]), np.arange(len(X[train]) + len(M)) < train.sum())[train.sum():]
    cal = ScoreCalibrator.fit({"iforest": det.score_samples(X[val]), "tail": tail(X[val])})
    def both(M):
        return fuse_surprisals(cal.transform_surprisal({"iforest": det.score_samples(M), "tail": tail(M)}), "cauchy")
    base, codes = X[oot], pd.factorize(ents[oot])[0]
    extremes = [_extreme(X[train][:, j]) for j in range(X.shape[1])]
    out = {}
    for name, score in {"iforest": det.score_samples, "tail": tail, "iforest_tail": both}.items():
        reference = pd.Series(score(base)).groupby(codes).max().to_numpy()
        rng = np.random.default_rng(seed)
        out[name] = float(visibility_of(score, base, codes, reference, extremes, rng, 20).mean())
    return out


def _vae(X, train, val, seed, workdir):
    fit = train | val
    det = VAEDetector(random_state=seed, epochs=15, latent_dim=8, hidden_dim=64, n_layers=2, dropout=0.0,
                      beta=1.0, lr=1e-3, optimizer="adam", batch_size=256, kl_anneal_epochs=3,
                      early_stopping_patience=3)
    det.fit(X[fit], checkpoint_dir=f"{workdir}/vae_{seed}", resume=False, valid_mask=val[fit])
    return det.score_samples(X)


def _gmm(X, train, seed):
    """Ensemble of Gaussian mixtures (k = 1..5, shared-size subsamples): MacrOData's strongest classical detector."""
    rng, total = np.random.default_rng(seed), np.zeros(len(X))
    rows = np.flatnonzero(train)
    for k in range(1, 6):
        take = rng.choice(rows, min(8000, len(rows)), replace=False)
        total -= GaussianMixture(k, reg_covar=1e-2, random_state=seed + k).fit(X[take]).score_samples(X)
    return total / 5


def _fuse(val, **scores):
    cal = ScoreCalibrator.fit({k: v[val] for k, v in scores.items()})
    return fuse_surprisals(cal.transform_surprisal(scores), "cauchy")


def _mean_rank(val, runs):
    """Average of the calibrated surprisals of several refits of one detector."""
    named = {f"m{i}": r for i, r in enumerate(runs)}
    z = ScoreCalibrator.fit({k: v[val] for k, v in named.items()}).transform_surprisal(named)
    return np.mean(list(z.values()), axis=0)


def _entity(scores, oot, ents):
    return pd.Series(scores[oot]).groupby(ents[oot]).max()


def _queue(e):
    return set(e.index[e >= np.percentile(e, 95.0)])


def _metrics(scores, oot, ents, types) -> dict:
    e = _entity(scores, oot, ents)
    q = _queue(e)
    y = pd.Series((types != "none")[oot]).groupby(ents[oot]).max().loc[e.index]
    recalls = {t: len(q & set(ents[oot & (types == t)])) / max(1, len(set(ents[oot & (types == t)]))) for t in TYPES}
    return {"macro_recall": float(np.mean(list(recalls.values()))), "ap": float(average_precision_score(y, e)),
            "prevalence": float(y.mean()), "chance_recall": chance_recall(len(q), len(e)),
            "precision": float(y.loc[list(q)].mean()), **{f"recall_{t}": r for t, r in recalls.items()}}


def _jaccard(a, b, oot, ents):
    qa, qb = _queue(_entity(a, oot, ents)), _queue(_entity(b, oot, ents))
    return len(qa & qb) / len(qa | qb)


def _roles(names, roles) -> list:
    return [roles.get(str(n).split("__", 1)[-1], "generator") for n in names]


def run_seed(seed: int, n: int) -> dict:
    import torch
    torch.set_num_threads(1)
    logging.disable(logging.CRITICAL)
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        base, schema, types, month = _load(seed, n, tmp)
        wide, roles = widen(base, seed)
        train, val = month <= TRAIN_END, (month > TRAIN_END) & (month <= VAL_END)
        fit, oot, ents = train | val, month >= OOT_START, base["entity_id"].astype(str).to_numpy()
        _, X20, _ = _views(base, schema, train, seed)
        Xv, X100, names = _views(wide, schema, train, seed)
        _, rep = redundancy_clusters(spearman_matrix(X100[train]))
        keep = np.unique(rep)
        a = {"if_20": _forest(X20, fit, seed), "if_100": _forest(X100, fit, seed),
             "if_100_seedB": _forest(X100, fit, seed + 5000),
             "tail_100": robust_z_max(X100, train),
             "if_dedup": _forest(X100[:, keep], fit, seed),
             "if_colsample": _forest(X100, fit, seed, max_features=0.25),
             "ecod_100": ecod_scores(X100, train), "egmm_100": _gmm(Xv, train, seed)}
        numeric = [c for c in wide.select_dtypes("number").columns]
        own = OwnHistoryDetector(schema.entity_col, schema.time_col, columns=numeric).fit(wide, fit)
        a["own_100"] = own.score_samples(wide)
        va = [_vae(Xv, train, val, seed + i, tmp) for i in range(VAE_SEEDS)]
        vb = [_vae(Xv, train, val, seed + 5000 + i, tmp) for i in range(VAE_SEEDS)]
        a["vae"], a["vae5"] = va[0], _mean_rank(val, va)
        b = {"iforest": a["if_100_seedB"], "vae": vb[0], "vae5": _mean_rank(val, vb)}
        a["fusion"] = _fuse(val, iforest=a["if_100"], vae=a["vae"])
        a["fusion5"] = _fuse(val, iforest=a["if_100"], vae=a["vae5"])
        a["fusion_own"] = _fuse(val, iforest=a["if_100"], vae=a["vae"], own=a["own_100"])
        a["if_tail"] = _fuse(val, iforest=a["if_100"], tail=a["tail_100"])
        a["fusion_tail"] = _fuse(val, iforest=a["if_100"], vae=a["vae"], tail=a["tail_100"])
        visible = {"20": _visibility(X20, train, val, fit, oot, ents, seed),
                   "100": _visibility(X100, train, val, fit, oot, ents, seed)}
        stability = {"iforest": _jaccard(a["if_100"], b["iforest"], oot, ents),
                     "vae": _jaccard(a["vae"], b["vae"], oot, ents),
                     "vae5": _jaccard(a["vae5"], b["vae5"], oot, ents),
                     "fusion": _jaccard(a["fusion"], _fuse(val, iforest=b["iforest"], vae=b["vae"]), oot, ents),
                     "fusion5": _jaccard(a["fusion5"], _fuse(val, iforest=b["iforest"], vae=b["vae5"]), oot, ents)}
        table = study(X100, names, fit, oot, ents, n_seeds=3, random_state=seed, params={"n_jobs": 1},
                      labels=(types != "none"))["table"]
        table["role"] = _roles(table["variable"], roles)
    return {"seed": seed, "seconds": round(time.time() - started), "n_kept": int(len(keep)), "n_inputs": len(names),
            "arms": {k: _metrics(s, oot, ents, types) for k, s in a.items()}, "stability": stability, "visibility": visible,
            "variables": table.to_dict("records")}


FAMILIES = {
    "macro_recall": ("if_100", ["if_100", "if_20", "if_dedup", "if_colsample", "egmm_100", "ecod_100", "if_tail"]),
    "macro_recall#fusion": ("fusion", ["fusion", "fusion5", "fusion_own", "fusion_tail", "if_100"]),
}


def _mean_of(rows) -> dict:
    return pd.DataFrame(list(rows)).mean().round(4).to_dict()


def _stability_test(runs: list, reference: str, other: str) -> dict:
    return compare_family({a: [r["stability"][a] for r in runs] for a in (reference, other)}, reference)


def summarise(runs: list) -> dict:
    families = {}
    for key, (reference, arms) in FAMILIES.items():
        metric = key.split("#")[0]
        families[key] = compare_family({a: [r["arms"][a][metric] for r in runs] for a in arms}, reference)
    means = pd.DataFrame([{"arm": a, **m} for r in runs for a, m in r["arms"].items()]).groupby("arm").mean()
    return {"seeds": [r["seed"] for r in runs], "means": means.round(4).to_dict("index"), "families": families,
            "stability_means": _mean_of(r["stability"] for r in runs),
            "visibility_means": {w: _mean_of(r["visibility"][w] for r in runs) for w in ("20", "100")},
            "stability_tests": {"vae": _stability_test(runs, "vae", "vae5"),
                                "fusion": _stability_test(runs, "fusion", "fusion5")}}


def _seed_list(text: str) -> list:
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",")]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--n-individuals", type=int, default=2000)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    seeds = _seed_list(args.seeds)
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(run_seed, seeds, [args.n_individuals] * len(seeds)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variables = pd.DataFrame([{"seed": r["seed"], **v} for r in runs for v in r.pop("variables")])
    variables.to_csv(out / "variables.csv", index=False)
    result = {"n_individuals": args.n_individuals, "summary": summarise(runs), "runs": runs}
    (out / "wide_panel.json").write_text(json.dumps(result, indent=1, default=lambda o: getattr(o, "as_dict", lambda: str(o))()))
    print(pd.DataFrame(result["summary"]["means"]).T.round(3).to_string())
    print(result["summary"]["stability_means"], result["summary"]["visibility_means"], [r["seconds"] for r in runs])


if __name__ == "__main__":
    main()
