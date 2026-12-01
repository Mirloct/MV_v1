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
