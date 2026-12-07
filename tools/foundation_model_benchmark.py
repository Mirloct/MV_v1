"""Tabular foundation-model challengers (TabPFN-OD) against IF, ECOD, kNN and LOF.

Gap criterion 13 (state of the art): do zero-shot prior-fitted networks beat the
classical detectors on this project's own splits? The challengers are opt-in
(``src/models/tabular_fm.py``); nothing here changes a default, and no default
may switch before the real-data run (ledger 9.8).

Two settings, both unsupervised (labels only score the test/OOT block):

``public``  ADBench "Classical" ``.npz`` files, the same protocol as
            ``tools/public_dataset_benchmark.py`` (stratified 60/20/20 split,
            ``StandardScaler`` on train, every detector fitted on train +
            validation, metrics on test only). **Unit of analysis: the
            dataset** (Demsar 2006): each arm's metric is averaged over the
            seeds of a dataset, and arms are paired across datasets. Seeds
            within a dataset are not independent replicates.
``panel``   The synthetic monthly panel with the project's chronological split
            (``tools/score_fusion_benchmark.py``: 2 validation, 3 test and 3
            OOT periods), entity-level recall in the OOT P95 queue and entity
            PR-AUC. **Unit: the seed** (each seed draws a new panel).

Arms: ``iforest`` (shipped untransformed/robust view on the panel), ``ecod``,
``knn`` (distance to the 5th neighbour), ``lof`` (20 neighbours), the naive
baseline ``robust_z_max``, and ``tabpfn_od`` when its backend is ready.
Statistics (``src/evaluation/benchmark_stats.py``): every challenger against
every classical arm, paired difference with a 95% t interval, exact sign and
Wilcoxon tests, Wilcoxon p Holm-adjusted over the whole family
(challengers x 4 references) per metric. Chance levels are reported beside the
metrics (PR-AUC baseline = prevalence; random-queue recall = queue share).

Seeds (registry in docs/statistical_audit_2026-11-30.md): 701-705 public (reserve for a rerun: 1001-1010; 706-710 were read by round 2 F5),
711-720 panel, pre-registered for this comparison only.

    python tools/foundation_model_benchmark.py public --data-dir DIR --seed-start 701 \
        --seeds 5 --max-test-rows 4000 --tabpfn-model-path PATH/tabpfn-v2-regressor.ckpt
    python tools/foundation_model_benchmark.py panel --seed-start 711 --seeds 10 \
        --tabpfn-model-path PATH/tabpfn-v2-regressor.ckpt

Synthetic panels establish mechanism, not operational detection rates.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile
import time
from typing import Callable, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.evaluation.benchmark_stats import holm_adjust, paired_comparison  # noqa: E402
from src.evaluation.naive_baselines import ecod_scores, robust_z_max  # noqa: E402
from src.models import IsolationForestDetector  # noqa: E402
from src.models.tabular_fm import (FeatureWisePredictionDetector, probe_backend,  # noqa: E402
                                   tabpfn_regressor_factory)

REFERENCES = ("iforest", "ecod", "knn", "lof")
PUBLIC_METRICS = ("pr_auc", "roc_auc", "precision_at_n", "recall_top5")
PANEL_METRICS = ("all_types", "macro_types", "oot_entity_pr_auc")
# The eleven ADBench sets of the 2026-11-30 public run (docs/validation/2026-11-30_score_fusion).
DEFAULT_DATASETS = ("13_fraud", "23_mammography", "29_Pima", "2_annthyroid", "31_satimage-2", "32_shuttle",
                    "38_thyroid", "40_vowels", "44_Wilt", "4_breastw", "6_cardio")


def classical_arms(X: np.ndarray, fit: np.ndarray, score: np.ndarray, seed: int,
                   X_forest: Optional[np.ndarray] = None) -> dict:
    """IF, ECOD, kNN, LOF and robust z fitted on ``fit`` rows, scored on ``score`` rows.

    ``X_forest`` lets the forest read its own shipped view (the panel's
    untransformed/robust matrix); the distance methods need comparable scales.
    """
    Xf = X if X_forest is None else X_forest
    ref = X[fit]
    knn = NearestNeighbors(n_neighbors=5).fit(ref)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(ref)
    mask = np.zeros(len(X), bool)
    mask[fit] = True
    return {"iforest": IsolationForestDetector(random_state=seed).fit(Xf[fit]).score_samples(Xf[score]),
            "ecod": ecod_scores(X, mask)[score],
            "knn": knn.kneighbors(X[score])[0][:, -1],
            "lof": -lof.score_samples(X[score]),
            "robust_z_max": robust_z_max(X, mask)[score]}


def challenger_arms(X: np.ndarray, fit: np.ndarray, score: np.ndarray, factories: dict, seed: int,
                    max_context: int, max_targets: int) -> dict:
    """Each ready challenger fitted in context on ``fit`` rows and scored on ``score`` rows."""
    out = {}
    for name, factory in factories.items():
        det = FeatureWisePredictionDetector(factory(seed), max_context=max_context,
                                            max_targets=max_targets, random_state=seed)
        out[name] = det.fit(X[fit]).score_samples(X[score])
    return out


def family_tests(per_unit: dict, challengers: list, metric: str) -> dict:
    """Challenger minus reference, paired over units; Wilcoxon p Holm-adjusted over the whole family."""
    pairs = [(c, r) for c in challengers for r in REFERENCES if r in per_unit]
    results = [paired_comparison(per_unit[c][metric], per_unit[r][metric]) for c, r in pairs]
    adjusted = holm_adjust([res.p_wilcoxon for res in results])
    out = {}
    for (c, r), res, p in zip(pairs, results, adjusted):
        out[f"{c} vs {r}"] = {**res.as_dict(), "p_holm": float(p), "family_size": len(pairs)}
    return out


# --------------------------------------------------------------------- public
def _public_one(path: str, seed: int, factories: dict, opts: argparse.Namespace) -> dict:
    from public_dataset_benchmark import _metrics, _split

    data = np.load(path, allow_pickle=False)
    X, y = np.asarray(data["X"], dtype=float), np.asarray(data["y"]).astype(int)
    train, val, test = _split(y, seed, len(y))
    test = cap_rows(test, y, opts.max_test_rows, seed)
    Z = np.nan_to_num(StandardScaler().fit(X[train]).transform(X))
    fit = np.concatenate([train, val])
    t0 = time.perf_counter()
    arms = classical_arms(Z, fit, test, seed)
    arms.update(challenger_arms(Z, fit, test, factories, seed, opts.max_context, opts.max_targets))
    return {"dataset": os.path.basename(path)[:-4], "seed": seed, "n_test": int(len(test)),
            "n_features": int(X.shape[1]), "prevalence": float(y[test].mean()),
            "seconds": round(time.perf_counter() - t0, 1),
            "arms": {name: _metrics(y[test], s) for name, s in arms.items()}}


def cap_rows(idx: np.ndarray, y: np.ndarray, cap: Optional[int], seed: int) -> np.ndarray:
    """Stratified subsample of ``idx`` to ``cap`` rows (prevalence kept); ``None`` keeps all."""
    if cap is None or len(idx) <= cap:
        return idx
    from sklearn.model_selection import train_test_split

    kept, _ = train_test_split(idx, train_size=cap, stratify=y[idx], random_state=seed)
    return np.sort(kept)


def per_dataset(runs: list, metrics=PUBLIC_METRICS) -> dict:
    """arm -> metric -> list over datasets (seed-averaged), datasets in sorted order."""
    datasets = sorted({r["dataset"] for r in runs})
    arms = list(runs[0]["arms"])
    return {a: {m: [float(np.mean([r["arms"][a][m] for r in runs if r["dataset"] == d])) for d in datasets]
                for m in metrics} for a in arms}


def _prevalence_by_dataset(runs: list) -> dict:
    """PR-AUC chance level per dataset: the test prevalence, averaged over seeds."""
    out: dict = {}
    for r in runs:
        out.setdefault(r["dataset"], []).append(r["prevalence"])
    return {d: float(np.mean(v)) for d, v in sorted(out.items())}


def run_public(opts: argparse.Namespace, factories: dict) -> dict:
    files = [os.path.join(opts.data_dir, f"{d}.npz") for d in opts.datasets]
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        raise SystemExit(f"missing ADBench files: {missing}")
    runs = []
    for path in files:
        for seed in range(opts.seed_start, opts.seed_start + opts.seeds):
            runs.append(_public_one(path, seed, factories, opts))
            print(json.dumps({k: runs[-1][k] for k in ("dataset", "seed", "seconds")}), flush=True)
    units = per_dataset(runs)
    chance = _prevalence_by_dataset(runs)
    return {"runs": runs, "unit": "dataset (seed-averaged)", "datasets": sorted(chance),
            "chance": {"pr_auc_baseline_prevalence": chance, "roc_auc": 0.5},
            "per_unit": units, "mean": _means(units),
            "paired_tests": {m: family_tests(units, list(factories), m) for m in PUBLIC_METRICS}}


# ---------------------------------------------------------------------- panel
def _panel_views(df, schema, train, seed):
    from src.preprocessing import fit_transform_panel, split_matrix_for_model

    def view(transform):
        Xt, _k, names = fit_transform_panel(df, schema, fit_mask=train, numeric_transform=transform,
                                            impute_numeric="zero", add_panel_features=False, random_state=seed)
        return np.asarray(split_matrix_for_model(np.asarray(Xt, dtype=np.float32), names, "iforest")[0], float)
    return view("yeo-johnson"), view("robust")


def _panel_one(seed: int, factories: dict, opts: argparse.Namespace, workdir: str) -> dict:
    from score_fusion_benchmark import _arm_metrics, _entity_queue_rows, _load_seed, _population
    from src.evaluation.benchmark_stats import chance_recall

    df, schema, types, split, ents = _load_seed(seed, opts.n_individuals, workdir)
    train, val, oot = split.train_mask, split.val_mask, split.oot_mask
    X, X_forest = _panel_views(df, schema, train, seed)
    fit, score = np.flatnonzero(train | val), np.flatnonzero(oot)
    t0 = time.perf_counter()
    arms = classical_arms(X, fit, score, seed, X_forest=X_forest)
    arms.update(challenger_arms(X, fit, score, factories, seed, opts.max_context, opts.max_targets))
    full = {}
    for name, s in arms.items():
        full[name] = np.full(len(df), np.nan)
        full[name][score] = s
    pop = _population(types, oot, ents)
    k = _entity_queue_rows(full["iforest"], oot, ents)[1]
    return {"seed": seed, "seconds": round(time.perf_counter() - t0, 1), "queue_capacity": k,
            "chance_recall": chance_recall(k, pop["n_entities_oot"]), "population": pop,
            "arms": _arm_metrics(full, types, oot, ents)}


def per_seed(runs: list, metrics=PANEL_METRICS) -> dict:
    arms = list(runs[0]["arms"])
    return {a: {m: [float(r["arms"][a][m]) for r in runs] for m in metrics} for a in arms}


def run_panel(opts: argparse.Namespace, factories: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        runs = []
        for seed in range(opts.seed_start, opts.seed_start + opts.seeds):
            runs.append(_panel_one(seed, factories, opts, tmp))
            print(json.dumps({k: runs[-1][k] for k in ("seed", "seconds")}), flush=True)
    units = per_seed(runs)
    return {"runs": runs, "unit": "seed (one synthetic panel each)",
            "chance": {"random_queue_recall": float(np.mean([r["chance_recall"] for r in runs])),
                       "entity_prevalence_oot": float(np.mean([r["population"]["entity_prevalence_oot"]
                                                               for r in runs]))},
            "per_unit": units, "mean": _means(units),
            "paired_tests": {m: family_tests(units, list(factories), m) for m in PANEL_METRICS}}


# ----------------------------------------------------------------------- main
def _means(units: dict) -> dict:
    return {a: {m: float(np.nanmean(v)) for m, v in ms.items()} for a, ms in units.items()}


def build_factories(opts: argparse.Namespace) -> tuple:
    """Ready challengers as ``name -> (seed -> regressor factory)``, plus every backend's status."""
    status = [probe_backend("tabpfn_od", opts.tabpfn_model_path, opts.allow_noncommercial_weights),
              probe_backend("outformer")]
    factories: dict = {}
    if status[0].ready:
        path, n_est = opts.tabpfn_model_path, opts.tabpfn_estimators
        factories["tabpfn_od"] = lambda seed: tabpfn_regressor_factory(path, random_state=seed, n_estimators=n_est)
    return factories, [s.as_dict() for s in status]


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("setting", choices=("public", "panel"))
    ap.add_argument("--data-dir", help="folder with ADBench Classical .npz files (public)")
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, required=True, help="registered block: 701 public, 711 panel")
    ap.add_argument("--n-individuals", type=int, default=2000)
    ap.add_argument("--tabpfn-model-path", default=os.environ.get("MV_TABPFN_MODEL_PATH"))
    ap.add_argument("--tabpfn-estimators", type=int, default=2)
    ap.add_argument("--allow-noncommercial-weights", action="store_true")
    ap.add_argument("--max-context", type=int, default=1000)
    ap.add_argument("--max-targets", type=int, default=10)
    ap.add_argument("--max-test-rows", type=int, default=None,
                    help="public: stratified cap on scored test rows per dataset and seed (CPU budget)")
    ap.add_argument("--require-challenger", action="store_true",
                    help="exit 2 instead of running the classical arms alone when no challenger is ready")
    ap.add_argument("--out", default="docs/validation/2026-12-07_foundation_models")
    return ap


def main(argv=None, runner: Optional[Callable] = None) -> dict:
    opts = _parser().parse_args(argv)
    factories, status = build_factories(opts)
    for s in status:
        print(json.dumps(s), flush=True)
    if not factories and opts.require_challenger:
        raise SystemExit(2)
    runner = runner or (run_public if opts.setting == "public" else run_panel)
    result = {"args": {k: v for k, v in vars(opts).items() if k != "tabpfn_model_path"},
              "backends": status, "challengers": list(factories), **runner(opts, factories)}
    if not factories:
        result["note"] = "no challenger ready: classical arms only, descriptive; no decision read from these seeds"
    os.makedirs(opts.out, exist_ok=True)
    name = f"foundation_model_{opts.setting}_seeds{opts.seed_start}-{opts.seed_start + opts.seeds - 1}.json"
    with open(os.path.join(opts.out, name), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, default=float)
    print(json.dumps(result["mean"], indent=1))
    return result


if __name__ == "__main__":
    main()
