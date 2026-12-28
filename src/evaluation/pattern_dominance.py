"""Pattern-dominance diagnostic: does one pattern own the review queue?

Problem
-------
A detector that ranks by *how* anomalous a row is (Isolation Forest path
length, VAE reconstruction error) gives a fixed-capacity queue (P95, P99) to
whichever pattern is most extreme. When one real pattern -- e.g. *ruleteo*,
funds cycled in and out of an account -- is both frequent and extreme on a few
variables, it fills the queue and every other pattern falls below the cut. This
is *masking by queue saturation*: the other anomalies are still scored above
normal rows, they just never reach an analyst. (The classic statistical
"masking effect" -- one outlier hiding another by distorting the estimates --
is related but not identical; see Hadi & Simonoff 1993 and Ben-Gal 2005.)

What this module measures (label-free, no refit, cheap)
-------------------------------------------------------
1. **Deviation profile.** For each queued row and each raw numeric variable,
   the robust z-score ``|x - median_train| / scale_train`` (MAD x 1.4826, with
   IQR and std fallbacks), clipped and normalised so the row's profile sums
   to 1: *which variables make this row unusual, as shares*. The reference is
   fitted on the **train block only**, like every other estimated statistic.
2. **Patterns.** Profiles are clustered with k-means on the Hellinger
   embedding (``sqrt(share)``), which is the appropriate geometry for
   compositional vectors; ``k`` in ``[2, max_k]`` is picked by silhouette.
3. **Dominance verdict.** The queue is *dominated* when the largest pattern
   holds at least ``dominance_threshold`` of the queue (default 0.5). Its
   *signature* is the variables with the highest mean share in the cluster
   and their *lift* over the non-queued OOT population.

Why not the models' own attributions?
  SHAP for the forest and per-variable reconstruction error for the VAE exist
  in this repo, but they differ per detector, are expensive on large OOT
  blocks, and SHAP is a budget-bounded subprocess. The robust z-profile is
  detector-agnostic, deterministic and reads in the analyst's own units. The
  trade-off, stated: it measures *marginal* unusualness, so a purely
  interaction-driven anomaly (each value ordinary, the combination not) has a
  flat profile and lands in a diffuse cluster rather than a crisp one. That
  biases the diagnostic toward *under*-reporting dominance, never toward
  inventing it.

What this module does NOT do
  It never excludes anything. It writes a verdict and a *suggested*
  second-pass specification; a human decides, with a written reason, through
  ``src/evaluation/second_pass.py``. Automatic suppression of a pattern an
  analyst has not reviewed would be a silent modelling decision.

References
  Lazarevic & Kumar 2005 (feature bagging); Keller, Müller & Böhm 2012 (HiCS,
  subspace outliers); Das et al. 2016/2017 (active anomaly discovery with
  analyst feedback); Song et al. 2007 (conditional anomaly detection);
  Carbonell & Goldstein 1998 (MMR diversification); Aitchison 1986 /
  Hellinger geometry for compositional data.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "DominanceConfig",
    "PatternDominanceError",
    "robust_reference",
    "deviation_profile",
    "find_patterns",
    "diversified_order",
    "signature_membership",
    "assess_dominance",
    "suggest_second_pass",
    "render_markdown",
    "write_dominance_report",
]

_MAD_TO_SD = 1.4826
_IQR_TO_SD = 1.349
_EPS = 1e-12


class PatternDominanceError(ValueError):
    """The inputs cannot support a dominance diagnosis (named, never silent)."""


@dataclass(frozen=True)
class DominanceConfig:
    """Knobs of the diagnostic. Defaults are conservative and documented."""

    dominance_threshold: float = 0.5   # largest pattern share of the queue that counts as "dominant"
    max_k: int = 6                     # most patterns considered
    min_queue_rows: int = 20           # below this, clustering is not credible -> "insufficient"
    clip_z: float = 50.0               # cap per-variable |z| so one absurd value cannot be 100% of a profile
    signature_size: int = 3            # variables named per pattern
    # A large cluster is only a *pattern* when it is crisp: its signature
    # variables carry most of its rows' deviation AND are over-represented
    # versus the non-queued population. Without these two guards the
    # "everything else" cluster (diffuse, lift ~1) was reported as dominant on
    # the plain synthetic panel -- a false positive found in the first
    # end-to-end run (see docs/second_pass.md, red-team log).
    min_signature_mass: float = 0.5    # top-`signature_size` variables hold >= this share of the deviation
    min_lift: float = 2.0              # strongest signature variable is >= this x its share outside the queue
    # Permutation null (see `apply_null`): a crisp pattern must beat the largest
    # crisp share found after permuting every numeric column independently
    # within the OOT block and re-scoring with the SAME fitted detector, by this
    # margin. Permuting keeps each variable's marginal tail and destroys joint
    # structure, so a share the null reproduces is a heavy tail, not a pattern.
    null_margin: float = 0.05
    # Variables with |Spearman| >= this on the train block are permuted together
    # (one block), so a deterministic or strong dependence (avg = amount / count)
    # survives the null. Trade-off, stated: a pattern living entirely inside one
    # such block is indistinguishable from that block's tail and is reported
    # "tail_driven" (no exclusion suggested) -- the safe direction.
    block_rho: float = 0.7
    random_state: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.dominance_threshold <= 1.0:
            raise PatternDominanceError("dominance_threshold must be in (0, 1]")
        if self.max_k < 2 or self.min_queue_rows < 2 * self.max_k:
            raise PatternDominanceError("need max_k >= 2 and min_queue_rows >= 2 * max_k")


# --------------------------------------------------------------------------- #
# Profiles                                                                    #
# --------------------------------------------------------------------------- #
def _scale(col: pd.Series) -> float:
    """Robust scale with explicit fallbacks: MAD, then IQR, then SD, then 1."""
    x = col.dropna().to_numpy(dtype=float)
    if x.size == 0:
        return 1.0
    med = np.median(x)
    for value in (_MAD_TO_SD * np.median(np.abs(x - med)),
                  float(np.subtract(*np.percentile(x, [75, 25]))) / _IQR_TO_SD,
                  float(np.std(x))):
        if value > _EPS:
            return float(value)
    return 1.0


def robust_reference(train_numeric: pd.DataFrame) -> pd.DataFrame:
    """Per-variable ``median`` and robust ``scale`` fitted on the train rows only."""
    if train_numeric.shape[1] == 0:
        raise PatternDominanceError("no numeric variables to build a reference from")
    num = train_numeric.apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame({"median": num.median(), "scale": num.apply(_scale)})


def deviation_profile(rows: pd.DataFrame, reference: pd.DataFrame, clip_z: float = 50.0) -> pd.DataFrame:
    """Row-normalised shares of robust |z| per variable (rows sum to 1, or 0 if all-typical)."""
    cols = [c for c in reference.index if c in rows.columns]
    if not cols:
        raise PatternDominanceError("rows share no variable with the reference")
    x = rows[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    z = np.abs(x - reference.loc[cols, "median"].to_numpy()) / reference.loc[cols, "scale"].to_numpy()
    z = np.nan_to_num(np.clip(z, 0.0, clip_z), nan=0.0)
    total = z.sum(axis=1, keepdims=True)
    shares = np.divide(z, total, out=np.zeros_like(z), where=total > _EPS)
    return pd.DataFrame(shares, index=rows.index, columns=cols)


# --------------------------------------------------------------------------- #
# Patterns                                                                    #
# --------------------------------------------------------------------------- #
def _cluster(profile: np.ndarray, max_k: int, random_state: int) -> np.ndarray:
    """k-means on the Hellinger embedding, k chosen by silhouette (labels returned)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    emb = np.sqrt(profile)
    best_labels, best_sil = np.zeros(len(emb), dtype=int), -1.0
    for k in range(2, min(max_k, len(emb) - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(emb)
        if len(set(labels)) < 2:
            continue
        sil = float(silhouette_score(emb, labels))
        if sil > best_sil:
            best_labels, best_sil = labels, sil
    return best_labels


def find_patterns(profile: pd.DataFrame, reference_profile: Optional[pd.DataFrame] = None,
                  cfg: DominanceConfig = DominanceConfig()) -> list[dict]:
    """Patterns in the queue, largest first, each with share, signature and lift."""
    labels = _cluster(profile.to_numpy(), cfg.max_k, cfg.random_state)
    base = (reference_profile if reference_profile is not None else profile).mean(axis=0) + _EPS
    patterns = []
    for lab in np.unique(labels):
        members = profile[labels == lab]
        mean = members.mean(axis=0)
        top = mean.sort_values(ascending=False).head(cfg.signature_size)
        patterns.append({
            "pattern_id": int(lab),
            "n_rows": int(len(members)),
            "share": float(len(members) / len(profile)),
            "signature": [{"variable": str(v), "mean_share": float(top[v]), "lift": float(top[v] / base[v])}
                          for v in top.index],
            "signature_mass": float(top.sum()),
            "row_index": [str(i) for i in members.index],
        })
    return sorted(patterns, key=lambda p: -p["share"])


def diversified_order(profile: pd.DataFrame, scores: Sequence[float], random_state: int = 0,
                      max_k: int = 6) -> np.ndarray:
    """Positions of ``profile`` rows interleaved round-robin across patterns, by score within each.

    A non-destructive alternative to exclusion: every pattern gets a turn in the
    queue, highest-scoring member first. Nothing is removed, so no pattern can be
    hidden by the user's own filter. Measured against exclusion in
    ``tools/second_pass_route_benchmark.py``.
    """
    s = np.asarray(scores, dtype=float)
    labels = _cluster(profile.to_numpy(), max_k, random_state)
    queues = [list(np.flatnonzero(labels == lab)[np.argsort(-s[labels == lab])]) for lab in np.unique(labels)]
    queues.sort(key=lambda q: -s[q[0]])
    order: list[int] = []
    while any(queues):
        for q in queues:
            if q:
                order.append(int(q.pop(0)))
    return np.asarray(order, dtype=int)


# --------------------------------------------------------------------------- #
# Verdict                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class DominanceResult:
    model: str
    status: str                      # dominated | tail_driven | balanced | insufficient
    n_queue_rows: int
    dominance_threshold: float
    largest_share: float = float("nan")
    patterns: list = field(default_factory=list)
    top_variable_concentration: dict = field(default_factory=dict)
    reason: str = ""
    null: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _top_variable_concentration(profile: pd.DataFrame) -> dict:
    """How often each variable is a row's single largest deviation; plus the HHI of that distribution."""
    leaders = profile.idxmax(axis=1)[profile.sum(axis=1) > 0]
    if leaders.empty:
        return {"hhi": float("nan"), "leaders": {}}
    freq = leaders.value_counts(normalize=True)
    return {"hhi": float((freq ** 2).sum()), "leaders": {str(k): float(v) for k, v in freq.head(10).items()}}


def assess_dominance(queue_rows: pd.DataFrame, rest_rows: pd.DataFrame, reference: pd.DataFrame,
                     model: str, cfg: DominanceConfig = DominanceConfig()) -> DominanceResult:
    """Full diagnostic for one model's queue. ``rest_rows`` = non-queued OOT rows (for lift)."""
    n = len(queue_rows)
    if n < cfg.min_queue_rows:
        return DominanceResult(model, "insufficient", n, cfg.dominance_threshold,
                               reason=f"queue holds {n} rows; need >= {cfg.min_queue_rows} to cluster credibly")
    prof = deviation_profile(queue_rows, reference, cfg.clip_z)
    rest = deviation_profile(rest_rows, reference, cfg.clip_z) if len(rest_rows) else None
    patterns = find_patterns(prof, rest, cfg)
    status, reason = _verdict(patterns, cfg)
    return DominanceResult(model, status, n, cfg.dominance_threshold, patterns[0]["share"], patterns,
                           _top_variable_concentration(prof), reason)


def _crisp(pattern: dict, cfg: DominanceConfig) -> bool:
    top_lift = max(s["lift"] for s in pattern["signature"])
    return pattern["signature_mass"] >= cfg.min_signature_mass and top_lift >= cfg.min_lift


def _verdict(patterns: list, cfg: DominanceConfig) -> tuple[str, str]:
    """The largest *crisp* pattern decides; a large but diffuse cluster is not a pattern."""
    crisp = [p for p in patterns if _crisp(p, cfg)]
    if not crisp:
        return "balanced", ("no crisp pattern: every cluster's deviation is spread over many variables "
                            f"(signature mass < {cfg.min_signature_mass:.0%} or lift < {cfg.min_lift:g})")
    top = crisp[0]
    sig = ", ".join(f"{s['variable']} (x{s['lift']:.1f})" for s in top["signature"])
    detail = (f"largest crisp pattern holds {top['share']:.0%} of the queue (threshold "
              f"{cfg.dominance_threshold:.0%}; signature mass {top['signature_mass']:.0%}); signature: {sig}")
    return ("dominated" if top["share"] >= cfg.dominance_threshold else "balanced"), detail


def largest_crisp_share(result: DominanceResult, cfg: DominanceConfig) -> float:
    crisp = [p for p in result.patterns if _crisp(p, cfg)]
    return float(crisp[0]["share"]) if crisp else 0.0


def apply_null(result: DominanceResult, null_shares: Sequence[float], cfg: DominanceConfig) -> DominanceResult:
    """Downgrade "dominated" to "tail_driven" when the permutation null reproduces the share.

    Without this, a forest that reads untransformed amounts fills its queue
    with global extremes on those amounts and the queue was called dominated
    (96% on a panel with no injected pattern). Excluding that "pattern" would
    drop legitimate global anomalies.
    """
    if result.status != "dominated" or not len(null_shares):
        return result
    observed, bar = largest_crisp_share(result, cfg), float(max(null_shares)) + cfg.null_margin
    result.null = {"method": ("blocks of strongly dependent numeric columns (|Spearman| >= "
                              f"{cfg.block_rho:g} on train) permuted independently within OOT, "
                              "re-scored by the fitted model"),
                   "n_permutations": len(null_shares), "null_shares": [float(x) for x in null_shares],
                   "observed_share": observed, "bar": bar}
    if observed > bar:
        result.reason += f"; above the permutation null (max {max(null_shares):.0%} + {cfg.null_margin:.0%})"
        return result
    result.status = "tail_driven"
    result.reason = (f"the largest pattern ({observed:.0%} of the queue) also appears with independent "
                     f"blocks of numeric columns permuted (null max {max(null_shares):.0%}): it is the tail "
                     f"of its signature variables, i.e. global extremes, not a joint pattern. "
                     f"Do not exclude it. ({result.reason})")
    return result


def suggest_second_pass(result: DominanceResult, run_label: str) -> dict:
    """A *suggested* spec (never applied automatically): reasons are left for a human to write."""
    if result.status != "dominated":
        return {}
    top = next(p for p in result.patterns if p["share"] >= result.dominance_threshold)
    sig = [s["variable"] for s in top["signature"] if s["lift"] > 1.0]
    return {
        "version": 1,
        "run_label": f"{run_label}_sin_patron_dominante",
        "decided_by": "<NOMBRE — obligatorio>",
        "based_on_run": run_label,
        "exclude_variables": [{"name": v, "reason": "<POR QUÉ — obligatorio>"} for v in sig],
        "exclude_rows": [{
            "signature": {"variables": sig, "min_share": 0.5, "min_z": 3.0},
            "scope": "fit_and_queue",
            "expand_to_entity": False,
            "reason": "<POR QUÉ — obligatorio>",
        }],
        "_comment": ("Sugerencia automática del diagnóstico de dominancia. Elija UNA vía (variables o filas), "
                     "edite los motivos y ejecute: python second_pass.py --spec <este archivo>."),
    }


# --------------------------------------------------------------------------- #
# Reporting                                                                   #
# --------------------------------------------------------------------------- #
def _pattern_lines(patterns: list) -> list[str]:
    lines = ["| Patrón | Filas | % cola | Firma (variable: % del desvío, lift) |", "|---|---:|---:|---|"]
    for p in patterns:
        sig = "; ".join(f"{s['variable']}: {s['mean_share']:.0%}, x{s['lift']:.1f}" for s in p["signature"])
        lines.append(f"| {p['pattern_id']} | {p['n_rows']} | {p['share']:.0%} | {sig} |")
    return lines


def render_markdown(result: DominanceResult) -> str:
    verdict = {"dominated": "DOMINADA por un patrón", "balanced": "equilibrada",
               "tail_driven": "llena por la cola marginal de unas variables (extremos globales, no un patrón)",
               "insufficient": "insuficiente para diagnosticar"}[result.status]
    lines = [f"# Dominancia de patrones — {result.model}", "",
             f"**Veredicto:** cola {verdict}. {result.reason}", "",
             f"Filas en la cola: {result.n_queue_rows}. Umbral de dominancia: {result.dominance_threshold:.0%}.", ""]
    if result.patterns:
        lines += _pattern_lines(result.patterns) + [""]
    if result.status == "dominated" and not result.null:
        lines += ["Sin nulo de permutación en esta corrida: no se comprobó si la cola marginal de las "
                  "variables de la firma basta para producir esta proporción.", ""]
    if result.status == "dominated":
        lines += ["Siguiente paso opcional: revisar `second_pass_suggestion_<modelo>.yaml`, escribir los motivos "
                  "y ejecutar `python second_pass.py --spec <archivo>`. Nada se excluye automáticamente.", ""]
    lines += ["Método: perfil de desvío robusto (|z| mediana/MAD de train) normalizado por fila, k-means sobre "
              "la raíz (Hellinger), k por silueta. Mide desvío marginal: anomalías puramente de interacción "
              "quedan en patrones difusos (sesgo hacia NO declarar dominancia)."]
    return "\n".join(lines) + "\n"


def write_dominance_report(result: DominanceResult, suggestion: dict, out_dir: str) -> dict:
    """Write ``pattern_dominance_<model>.{json,md}`` and, when dominated, the suggested spec."""
    import yaml

    os.makedirs(out_dir, exist_ok=True)
    paths = {"json": os.path.join(out_dir, f"pattern_dominance_{result.model}.json"),
             "md": os.path.join(out_dir, f"pattern_dominance_{result.model}.md")}
    payload = result.to_dict()
    for p in payload["patterns"]:
        p["row_index"] = p["row_index"][:2000]
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=float)
    with open(paths["md"], "w", encoding="utf-8") as fh:
        fh.write(render_markdown(result))
    if suggestion:
        paths["suggestion"] = os.path.join(out_dir, f"second_pass_suggestion_{result.model}.yaml")
        with open(paths["suggestion"], "w", encoding="utf-8") as fh:
            yaml.safe_dump(suggestion, fh, sort_keys=False, allow_unicode=True)
    return paths


def signature_membership(rows: pd.DataFrame, reference: pd.DataFrame, signature: Sequence[str],
                         min_share: float = 0.5, min_z: float = 3.0, clip_z: float = 50.0) -> np.ndarray:
    """Rows whose unusualness is *explained by* the signature variables.

    True when (a) the signature variables hold at least ``min_share`` of the row's
    deviation profile and (b) at least one of them sits ``>= min_z`` robust SDs
    from the train median. This targets "rows that are anomalous *because of*
    this pattern" -- unlike a fixed level threshold (e.g. ``> train P99``), which
    misses pattern rows of small customers and catches large ordinary ones.
    """
    missing = [v for v in signature if v not in reference.index or v not in rows.columns]
    if missing:
        raise PatternDominanceError(f"signature variables absent from the panel/reference: {missing}")
    prof = deviation_profile(rows, reference, clip_z)
    sig = list(signature)
    x = rows[sig].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    z = np.abs(x - reference.loc[sig, "median"].to_numpy()) / reference.loc[sig, "scale"].to_numpy()
    strong = np.nan_to_num(z, nan=0.0).max(axis=1) >= float(min_z)
    return (prof[sig].sum(axis=1).to_numpy() >= float(min_share)) & strong


# --------------------------------------------------------------------------- #
# Pipeline hook                                                               #
# --------------------------------------------------------------------------- #
def entity_queue(scores: np.ndarray, oot_mask: np.ndarray, entities: np.ndarray,
                 min_percentile: float) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of the entity-deduplicated OOT queue (>= percentile, ties inclusive) and of the rest.

    Mirrors the control export: one row per entity (its highest-scoring OOT
    month), cut at the percentile of that deduplicated population.
    """
    idx = np.flatnonzero(oot_mask)
    if idx.size == 0:
        raise PatternDominanceError("no OOT rows: the queue is undefined")
    frame = pd.DataFrame({"row": idx, "entity": np.asarray(entities)[idx], "score": np.asarray(scores)[idx]})
    best = frame.sort_values("score", ascending=False, kind="stable").drop_duplicates("entity")
    cut = float(np.percentile(best["score"].to_numpy(), float(min_percentile)))
    queued = best["score"].to_numpy() >= cut
    return best["row"].to_numpy()[queued], best["row"].to_numpy()[~queued]


def _numeric_columns(df: pd.DataFrame, schema) -> list:
    from src.data.loader import key_columns

    keys = key_columns(schema)
    return [c for c in df.select_dtypes("number").columns if c not in keys]


def _compare_with_first_pass(result_entities: list, model: str) -> Optional[dict]:
    """When running as a second pass, compare this queue with the first pass's queue."""
    from src.utils import paths

    if os.path.normpath(paths.ARTIFACTS_DIR) == os.path.normpath(paths.DEFAULT_ARTIFACTS_DIR) or paths.is_group_run():
        return None   # a group is another population, not a second pass over the same one
    first = os.path.join(paths.DEFAULT_ARTIFACTS_DIR, "reports", f"pattern_dominance_{model}.json")
    if not os.path.isfile(first):
        return {"available": False, "reason": f"first-pass report not found: {first}"}
    with open(first, encoding="utf-8") as fh:
        before = set(json.load(fh).get("queue_entities", []))
    now = set(result_entities)
    return {"available": True, "first_pass_queue": len(before), "second_pass_queue": len(now),
            "overlap": len(before & now), "new_entities": len(now - before),
            "jaccard": (len(before & now) / len(before | now)) if before | now else float("nan")}


def dependence_blocks(train_numeric: pd.DataFrame, rho: float, max_rows: int = 20_000,
                      seed: int = 0) -> list:
    """Connected components of the graph ``|Spearman| >= rho`` between columns (train rows only)."""
    frame = train_numeric.apply(pd.to_numeric, errors="coerce")
    if len(frame) > max_rows:
        frame = frame.sample(max_rows, random_state=seed)
    adj = (frame.corr(method="spearman").abs().fillna(0.0) >= rho).to_numpy()
    cols, seen, blocks = list(frame.columns), set(), []
    for start in range(len(cols)):
        if start in seen:
            continue
        stack, block = [start], []
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                block.append(cols[i])
                stack.extend(np.flatnonzero(adj[i]).tolist())
        blocks.append(block)
    return blocks


def permute_numeric(df: pd.DataFrame, blocks: Sequence[Sequence[str]], rows: np.ndarray, rng) -> pd.DataFrame:
    """Copy of ``df`` with each column block shuffled over ``rows`` as a unit (block joints and marginals kept)."""
    out = df.copy()
    for block in blocks:
        js = [out.columns.get_loc(c) for c in block]
        out.iloc[rows, js] = out.iloc[rows, js].to_numpy()[rng.permutation(len(rows))]
    return out


def _assess(name: str, frame: pd.DataFrame, scores, ctx: dict, cfg: DominanceConfig):
    q_rows, rest_rows = entity_queue(scores, ctx["oot_mask"], ctx["entities"], ctx["percentile"])
    numeric = ctx["numeric"]
    result = assess_dominance(frame.iloc[q_rows][numeric], frame.iloc[rest_rows[:20_000]][numeric],
                              ctx["reference"], name, cfg)
    return result, q_rows, rest_rows


def _null_shares(name: str, ctx: dict, cfg: DominanceConfig) -> list:
    """Largest crisp share of ``name``'s queue on each permuted panel (empty when no null scorer)."""
    nulls = ctx["nulls"]() if ctx.get("nulls") else []
    return [largest_crisp_share(_assess(name, frame, scores[name], ctx, cfg)[0], cfg)
            for frame, scores in nulls if name in scores]


def _one_model(name: str, scores, ctx: dict, cfg: DominanceConfig) -> dict:
    result, q_rows, rest_rows = _assess(name, ctx["df"], scores, ctx, cfg)
    if result.status == "dominated":
        result = apply_null(result, _null_shares(name, ctx, cfg), cfg)
    payload_entities = sorted({str(e) for e in np.asarray(ctx["entities"])[q_rows]})
    suggestion = suggest_second_pass(result, ctx["run_label"])
    paths_out = write_dominance_report(result, suggestion, ctx["out_dir"])
    comparison = _compare_with_first_pass(payload_entities, name)
    with open(paths_out["json"], "r+", encoding="utf-8") as fh:
        payload = json.load(fh)
        payload.update(queue_entities=payload_entities, first_pass_comparison=comparison)
        fh.seek(0)
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=float)
        fh.truncate()
    _write_diversified(name, q_rows, rest_rows, scores, ctx, cfg)
    return {"status": result.status, "largest_share": result.largest_share, "reason": result.reason,
            "null": result.null, "paths": paths_out, "first_pass_comparison": comparison}


def _write_diversified(name, q_rows, rest_rows, scores, ctx, cfg) -> None:
    """Non-destructive alternative queue: same capacity, round-robin across patterns."""
    pool = np.concatenate([q_rows, rest_rows])
    pool = pool[np.argsort(-np.asarray(scores)[pool], kind="stable")][: 3 * len(q_rows)]
    if len(pool) < cfg.min_queue_rows:
        return
    prof = deviation_profile(ctx["df"].iloc[pool][ctx["numeric"]], ctx["reference"], cfg.clip_z)
    order = pool[diversified_order(prof, np.asarray(scores)[pool], cfg.random_state, cfg.max_k)][: len(q_rows)]
    out = pd.DataFrame({"entity_id": np.asarray(ctx["entities"])[order], "row": order,
                        "score": np.asarray(scores)[order], "rank_diversified": np.arange(1, len(order) + 1)})
    out.to_csv(os.path.join(ctx["out_dir"], f"pattern_dominance_{name}_diversified_queue.csv"), index=False)


def _run_label() -> str:
    from src.utils import paths

    if os.path.normpath(paths.ARTIFACTS_DIR) == os.path.normpath(paths.DEFAULT_ARTIFACTS_DIR):
        return "primera_pasada"
    return os.path.basename(os.path.normpath(paths.ARTIFACTS_DIR))


def _lazy_nulls(df, blocks, oot_mask, null_scorer, n_permutations: int, seed: int):
    """Callable building the permuted panels and their scores once, on first need."""
    cache: list = []

    def build() -> list:
        if not cache and null_scorer is not None and n_permutations > 0:
            rows = np.flatnonzero(oot_mask)
            for r in range(n_permutations):
                frame = permute_numeric(df, blocks, rows, np.random.default_rng(seed + r))
                cache.append((frame, null_scorer(frame)))
        return cache
    return build


def dominance_phase(config, df: pd.DataFrame, schema, keys: pd.DataFrame, model_scores: dict,
                    masks: dict, out_dir: str, logger, null_scorer=None) -> dict:
    """Run the diagnostic for every model; never raises (diagnostic, not a gate).

    ``model_scores`` maps model name to its score vector, or to main.py's
    ``(detector, scores, ...)`` tuple (the scores are then the second item).
    ``null_scorer(frame) -> {model: full-length scores}`` re-scores a permuted
    panel with the fitted models; a "dominated" verdict must beat that null
    (``apply_null``). ``None`` skips the null and the result says so.
    """
    model_scores = {n: (v[1] if isinstance(v, tuple) else v) for n, v in model_scores.items()}
    results = {}
    try:
        numeric = _numeric_columns(df, schema)
        ctx = {"df": df, "numeric": numeric, "oot_mask": masks["oot"], "train_mask": masks["train"],
               "entities": keys[schema.entity_col or "entity_id"].astype(str).to_numpy(),
               "percentile": float(getattr(config, "oot_min_percentile", None) or 95.0),
               "reference": robust_reference(df.loc[masks["train"], numeric]), "out_dir": out_dir,
               "run_label": _run_label()}
        cfg = DominanceConfig(dominance_threshold=float(getattr(config, "dominance_threshold", 0.5)),
                              random_state=int(config.seed))
        blocks = dependence_blocks(df.loc[masks["train"], numeric], cfg.block_rho, seed=int(config.seed))
        ctx["nulls"] = _lazy_nulls(df, blocks, masks["oot"], null_scorer,
                                   int(getattr(config, "dominance_null_permutations", 3)), int(config.seed))
        for name, scores in model_scores.items():
            results[name] = _one_model(name, scores, ctx, cfg)
            logger.log(30 if results[name]["status"] == "dominated" else 20,
                       "[%s] pattern dominance: %s -- %s", name, results[name]["status"], results[name]["reason"])
    except Exception as exc:  # noqa: BLE001 - diagnostic only; named in the log and the result
        logger.warning("Pattern-dominance diagnostic failed (%s: %s); the run continues.", type(exc).__name__, exc)
        results["_error"] = f"{type(exc).__name__}: {exc}"
    return results
