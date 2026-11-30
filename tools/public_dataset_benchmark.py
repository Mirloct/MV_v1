"""Score fusion on real, labelled public anomaly datasets (ADBench "Classical").

The synthetic panel benchmark (`tools/score_fusion_benchmark.py`) plants its
own anomalies, so it cannot tell whether fusion helps on data nobody designed.
This runs the repo's own detectors on the ODDS/ADBench classics, including
the credit-card fraud set published on Kaggle (ULB, 284,807 transactions).

Protocol (unsupervised, as deployed: no labels in training or calibration):
* stratified random split 60% train / 20% validation / 20% test, contaminated;
* `StandardScaler` fit on train; `IsolationForestDetector` and `VAEDetector`
  (repo defaults) fit on train + validation; the VAE uses validation for early
  stopping, as `main.py` does;
* `ScoreCalibrator` fit on validation scores only; every rule in FUSION_RULES;
* metrics on test only: average precision (PR-AUC), ROC-AUC, precision at
  n = number of test anomalies (ADBench), recall in the top 5%.
Across datasets x seeds: average rank (Demsar 2006) and a paired Wilcoxon
signed-rank test of each fused arm against each single detector, Holm-adjusted
within each metric (8 comparisons).

Data: download the ``.npz`` files from
https://github.com/Minqi824/ADBench/tree/main/adbench/datasets/Classical
into one folder and pass it as ``--data-dir``. They are loaded with
``allow_pickle=False``.

    python tools/public_dataset_benchmark.py --data-dir /path/npz --seeds 5 \
        --out docs/validation/2026-11-30_score_fusion
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy.stats import rankdata, wilcoxon  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.models import IsolationForestDetector, VAEDetector  # noqa: E402
from src.models.fusion import FUSION_RULES, ScoreCalibrator, fuse_surprisals  # noqa: E402

MAX_ROWS = 40_000   # larger sets (fraud, shuttle) are subsampled, stratified, per seed


def _split(y: np.ndarray, seed: int, n: int) -> tuple:
    idx = np.arange(len(y))
    if len(y) > MAX_ROWS:
        idx, _ = train_test_split(idx, train_size=MAX_ROWS, stratify=y, random_state=seed)
    train, rest = train_test_split(idx, test_size=0.4, stratify=y[idx], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    return train, val, test


def _metrics(y: np.ndarray, s: np.ndarray) -> dict:
    order = np.argsort(-s, kind="stable")
    n_pos = int(y.sum())
    top5 = order[: max(1, int(np.ceil(0.05 * len(y))))]
    return {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            "precision_at_n": float(y[order[:n_pos]].mean()),
            "recall_top5": float(y[top5].sum() / n_pos)}


def run_dataset(path: str, seed: int, workdir: str) -> dict:
    data = np.load(path, allow_pickle=False)
    X, y = np.asarray(data["X"], dtype=float), np.asarray(data["y"]).astype(int)
    train, val, test = _split(y, seed, len(y))
    scaler = StandardScaler().fit(X[train])
    Z = np.nan_to_num(scaler.transform(X)).astype(np.float32)
    fit = np.concatenate([train, val])
    s_if = IsolationForestDetector(random_state=seed).fit(Z[fit]).score_samples(Z)
    vae = VAEDetector(random_state=seed)
    valid_mask = np.r_[np.zeros(len(train), bool), np.ones(len(val), bool)]
    vae.fit(Z[fit], checkpoint_dir=os.path.join(workdir, f"ckpt_{os.path.basename(path)}_{seed}"),
            resume=False, valid_mask=valid_mask)
    s_vae = vae.score_samples(Z)
    cal = ScoreCalibrator.fit({"iforest": s_if[val], "vae": s_vae[val]})
    z = cal.transform_surprisal({"iforest": s_if, "vae": s_vae})
    arms = {"iforest": s_if, "vae": s_vae}
    arms.update({f"fusion_{r}": fuse_surprisals(z, r) for r in FUSION_RULES})
    yt = y[test]
    corr = float(np.corrcoef(rankdata(s_if[test]), rankdata(s_vae[test]))[0, 1])
    return {"dataset": os.path.basename(path)[:-4], "seed": seed, "n_test": int(len(test)),
            "contamination": float(yt.mean()), "spearman_if_vae": corr,
            "arms": {name: _metrics(yt, s[test]) for name, s in arms.items()}}


def summarise(runs: list[dict], metric: str = "pr_auc") -> dict:
    arms = list(runs[0]["arms"])
    M = np.array([[r["arms"][a][metric] for a in arms] for r in runs])
    ranks = np.vstack([rankdata(-row) for row in M])
    out = {"metric": metric, "n_pairs": len(runs), "mean": dict(zip(arms, M.mean(0).round(4).tolist())),
           "average_rank": dict(zip(arms, ranks.mean(0).round(3).tolist())), "wilcoxon": {}}
    for a in (x for x in arms if x.startswith("fusion_")):
        for b in ("iforest", "vae"):
            d = M[:, arms.index(a)] - M[:, arms.index(b)]
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            out["wilcoxon"][f"{a} vs {b}"] = {"median_diff": float(np.median(d)), "wins": int((d > 0).sum()),
                                              "losses": int((d < 0).sum()), "p_value": round(p, 5)}
    for key, p_holm in holm(out["wilcoxon"]).items():
        out["wilcoxon"][key]["p_holm"] = round(p_holm, 5)
    return out


def holm(tests: dict) -> dict:
    """Holm-Bonferroni adjusted p-values over one metric's family of comparisons."""
    keys = sorted(tests, key=lambda k: tests[k]["p_value"])
    m, running, adjusted = len(keys), 0.0, {}
    for i, key in enumerate(keys):
        running = max(running, min(1.0, (m - i) * tests[key]["p_value"]))
        adjusted[key] = running
    return adjusted


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="docs/validation/2026-11-30_score_fusion")
    args = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.npz")))
    if not files:
        raise SystemExit(f"no .npz files in {args.data_dir}")
    runs = []
    with tempfile.TemporaryDirectory() as work:
        for path in files:
            for seed in range(args.seeds):
                runs.append(run_dataset(path, seed, work))
                print(json.dumps({k: runs[-1][k] for k in ("dataset", "seed", "spearman_if_vae")}), flush=True)
    result = {"protocol": __doc__.split("Protocol")[1].split("Data:")[0].strip(), "runs": runs,
              "summary": {m: summarise(runs, m) for m in ("pr_auc", "roc_auc", "precision_at_n", "recall_top5")}}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "public_dataset_benchmark.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result["summary"]["pr_auc"], indent=1))


if __name__ == "__main__":
    main()
