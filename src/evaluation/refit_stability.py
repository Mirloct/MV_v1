"""Per-case refit stability: how often an entity stays in the top-K across seeded refits.

The diagnostic suite refits IF and the VAE with several seeds and reports the
aggregate top-K Jaccard. An analyst needs the per-case version: "would this
case still be in the queue if the model were refit with another seed?".

For each detector, an entity's inclusion frequency is the share of refits in
which at least one of its OOT rows is in that refit's top-K. Its 95% Wilson
interval is reported because the number of refits is small (default 3, so the
frequency can only be 0, 1/3, 2/3 or 1).

Flag: ``stable`` when the frequency is at least :data:`STABLE_SHARE`, else
``unstable``. With 3 refits, ``stable`` means "in the top-K on every refit".
Entities that never entered any refit's top-K are omitted (they are not cases).

Trade-off stated: the frequency measures seed sensitivity only. It does not
measure sensitivity to the training window or to the features (the suite's
backtests and ablations cover those).
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.evaluation.exceedance_alarm import wilson_interval

#: Minimum share of refits that keep the entity in the top-K to call it stable.
STABLE_SHARE = 0.8
COLUMNS = ["detector", "entity", "refits_in_top_k", "refits", "inclusion_frequency",
           "ci_low", "ci_high", "stability_flag"]


def entity_stability(top_k_rows: Sequence[Sequence[int]], row_entities: Sequence,
                     detector: str = "", threshold: float = STABLE_SHARE) -> pd.DataFrame:
    """One row per entity that was in the top-K of at least one refit.

    Args:
        top_k_rows: per refit, the indices (into ``row_entities``) of its top-K rows.
        row_entities: entity of each scored row, in score order.
    """
    entities = np.asarray(row_entities).astype(str)
    refits = len(top_k_rows)
    counts = Counter(e for rows in top_k_rows for e in set(entities[np.asarray(rows, int)]))
    out = []
    for entity, hits in counts.items():
        lo, hi = wilson_interval(hits / refits, refits, 0.95)
        share = hits / refits
        out.append({"detector": detector, "entity": entity, "refits_in_top_k": hits, "refits": refits,
                    "inclusion_frequency": share, "ci_low": float(lo), "ci_high": float(hi),
                    "stability_flag": "stable" if share >= threshold else "unstable"})
    frame = pd.DataFrame(out, columns=COLUMNS)
    return frame.sort_values(["inclusion_frequency", "entity"], ascending=[False, True], ignore_index=True)


def stability_by_case(stability: Mapping[str, dict], row_entities: Sequence) -> pd.DataFrame:
    """:func:`entity_stability` for every detector whose refits ran and kept their top-K rows."""
    frames = [entity_stability(block["top_k_rows"], row_entities, detector=name)
              for name, block in stability.items()
              if block.get("status") == "EXECUTED" and block.get("top_k_rows")]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def write_stability_by_case(frame: pd.DataFrame, out_dir: str) -> dict:
    """``refit_stability_by_case.{csv,json}`` beside the other run reports."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {"csv": os.path.join(out_dir, "refit_stability_by_case.csv"),
             "json": os.path.join(out_dir, "refit_stability_by_case.json")}
    frame.to_csv(paths["csv"], index=False)
    summary = {d: g["stability_flag"].value_counts().to_dict() for d, g in frame.groupby("detector")}
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump({"stable_share": STABLE_SHARE, "flags_by_detector": summary,
                   "cases": frame.to_dict(orient="records")}, fh, indent=1)
    return paths


# --------------------------------------------------------------------------- #
# Queue-level stability: the shipped P95 queue's own rule, per case            #
# --------------------------------------------------------------------------- #
#: Sidecar written next to the sealed agent package (never inside it).
SIDECAR_SUFFIX = "_case_stability.json"
QUEUE_PERCENTILE = 95.0


def queue_inclusion_by_case(score_runs: np.ndarray, row_entities: Sequence, queue_entities: Sequence,
                            detector: str, percentile: float = QUEUE_PERCENTILE,
                            threshold: float = STABLE_SHARE) -> pd.DataFrame:
    """Per queued entity: share of seeded refits whose own P95 queue still holds it.

    Each refit is scored exactly like the shipped queue (``agent_export._detectors``):
    entity score = max over its OOT rows, then ``review_policy.review_ids`` at the
    95th percentile, ties included. So "3/3" means "a refit with another seed would
    still have sent this case to the agent", at the same capacity rule.
    """
    from src.evaluation.review_policy import review_ids

    runs = np.atleast_2d(np.asarray(score_runs, dtype=float))
    ents = pd.Series(np.asarray(row_entities).astype(str))
    queued = [str(e) for e in queue_entities]
    hits = Counter()
    for run in runs:
        per_entity = pd.Series(run).groupby(ents.to_numpy()).max().to_dict()
        hits.update(set(queued) & review_ids(per_entity, percentile))
    out = []
    for entity in queued:
        share = hits[entity] / len(runs)
        lo, hi = wilson_interval(share, len(runs), 0.95)
        out.append({"detector": detector, "entity": entity, "refits_in_top_k": hits[entity], "refits": len(runs),
                    "inclusion_frequency": share, "ci_low": float(lo), "ci_high": float(hi),
                    "stability_flag": "stable" if share >= threshold else "unstable"})
    return pd.DataFrame(out, columns=COLUMNS)


def _queued_by_detector(cases: dict) -> dict:
    queued = {}
    for case in cases["cases"]:
        for name, block in case["detectors"].items():
            if block.get("selected"):
                queued.setdefault(name, []).append(str(case["entity_id"]))
    return queued


def write_queue_stability(stability: Mapping[str, dict], row_entities: Sequence, package_dir: str) -> dict:
    """Per-case queue stability for the sealed package, as a sidecar bound to its manifest hash.

    The package is sealed (SHA-256 per file) before the diagnostic suite refits, so this
    never edits it: it writes ``<run_id>_case_stability.json`` beside it, carrying the
    manifest's own SHA-256. A reader checks that hash, so a sidecar can never be shown
    against another run's cases. Detectors without refit scores (fusion: the fused
    score is not refit) are listed as not measured, never as stable.
    """
    import hashlib

    package = os.path.abspath(package_dir)
    with open(os.path.join(package, "cases.json"), encoding="utf-8") as fh:
        cases = json.load(fh)
    with open(os.path.join(package, "manifest.json"), "rb") as fh:
        manifest_sha = hashlib.sha256(fh.read()).hexdigest()
    frames, measured = [], {}
    for name, entities in _queued_by_detector(cases).items():
        block = stability.get(name) or {}
        runs = block.get("score_runs")
        measured[name] = runs is not None and block.get("status") == "EXECUTED"
        if measured[name]:
            frames.append(queue_inclusion_by_case(runs, row_entities, entities, name))
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    by_entity = {}
    for row in frame.to_dict(orient="records"):
        by_entity.setdefault(row["entity"], {})[row["detector"]] = {
            k: row[k] for k in ("refits_in_top_k", "refits", "inclusion_frequency", "ci_low", "ci_high",
                                "stability_flag")}
    path = package + SIDECAR_SUFFIX
    payload = {"run_id": cases["run_id"], "manifest_sha256": manifest_sha, "stable_share": STABLE_SHARE,
               "rule": "entity max over OOT rows, P95 with ties, per refit (same rule as the shipped queue)",
               "measured_detectors": measured,
               "seeds": {n: (stability.get(n) or {}).get("seeds") for n in measured}, "cases": by_entity}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    return {"path": path, "rows": len(frame), "measured_detectors": measured}


def load_queue_stability(cases_path: str) -> dict:
    """The sidecar for this package, or an explicit ``unavailable`` with the reason (never a guess)."""
    import hashlib

    package = os.path.dirname(os.path.abspath(cases_path))
    path = package + SIDECAR_SUFFIX
    if not os.path.isfile(path):
        return {"status": "unavailable", "reason": "sin reajustes multisemilla en esta corrida", "cases": {}}
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    with open(os.path.join(package, "manifest.json"), "rb") as fh:
        if hashlib.sha256(fh.read()).hexdigest() != payload.get("manifest_sha256"):
            return {"status": "unavailable", "reason": "la estabilidad pertenece a otro paquete", "cases": {}}
    return {"status": "measured", **payload}
