"""Synthetic banks with known stories, to see how each expert behaves when the data changes.

Inputs: a seed and the name of a distribution. Created: 2026-12-22

A case is important when its story touches the variables the owner ranks high (negative lists, inflow against
salary, balance against salary). Debt and overdrafts are planted on purpose: detectors score them high and
the owner does not want them on top. The top 5% comes from a real Isolation Forest and the repository's VAE.
Limit: the stories are invented, so results compare experts; they do not predict performance on real people.
"""
from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd

MONTHS = [f"{2025 + (m // 12)}{m % 12 + 1:02d}" for m in range(24)]
OOT = MONTHS[-3:]
SEASONAL = {3, 4, 5, 7, 11, 12}
# story: (importance for the owner 0 to 3, share of people)
STORIES = {"listas": (3, 0.007), "listas_y_deuda": (3, 0.004), "desbalance": (3, 0.010), "desbalance_y_deuda": (3, 0.005),
           "desbalance_leve": (2, 0.008), "acumula": (2, 0.007), "venta_unica": (1, 0.010),
           "deuda": (0, 0.020), "sobregiros": (0, 0.012), "ascenso": (0, 0.010), "bono_alto": (0, 0.012),
           "haber_mal_cargado": (0, 0.008), "operaciones_raras": (0, 0.012), "normal": (0, None)}
# distribution: what changes against the mixed bank
DISTRIBUTIONS = {
    "mixta": {},
    "muchos_endeudados": {"shares": {"deuda": 0.060, "sobregiros": 0.030}},
    "montos_muy_dispersos": {"noise": 0.9, "salary_spread": 0.9},
    "senales_debiles": {"strength": 0.45, "start": (19, 23)},
    "datos_incompletos": {"missing": 0.15, "months": 10},
}
PRIORITIES = [
    {"nombre": "Interacciones con listas negativas", "columna": "listas", "importancia": "alta", "siempre_arriba_desde": 1,
     "nota": "Personas en listas negativas que le depositan o reciben de él."},
    {"nombre": "Desbalance patrimonial", "columna": "abonos", "entre": "haber", "importancia": "alta",
     "nota": "Recibe mucho más de lo que gana, sostenido por varios meses. Un solo mes suele ser una venta o una gratificación."},
    {"nombre": "Saldo frente al haber", "columna": "saldo", "entre": "haber", "importancia": "media",
     "nota": "Acumula más de lo que su haber explica."},
    {"nombre": "Endeudamiento", "columna": "deuda", "entre": "haber", "importancia": "baja",
     "nota": "Sale atípico, pero por sí solo no me interesa."},
    {"nombre": "Sobregiros", "columna": "sobregiros", "importancia": "baja", "nota": "Saldo negativo; por sí solo no me interesa."},
]
FEATURES = ["abonos", "haber", "cargos", "saldo", "listas", "deuda", "sobregiros", "ops"]


def _base(rng, spec: dict) -> dict:
    n = len(MONTHS)
    salary = float(np.exp(rng.normal(8.4, spec.get("salary_spread", 0.45)))) * np.ones(n)
    season = np.array([{"07": 2.0, "12": 2.0, "05": 1.5, "11": 1.5, "03": 1.3}.get(m[4:], 1.0) for m in MONTHS])
    other = rng.uniform(0.0, 0.35) * salary * rng.lognormal(0, spec.get("noise", 0.35) + 0.15, n)
    return {"haber": salary, "abonos": salary * season * rng.normal(1, 0.03, n) + other, "gasto": rng.uniform(0.85, 1.0),
            "listas": np.zeros(n), "ops": rng.poisson(rng.uniform(8, 40), n).astype(float), "saldo0": salary[0] * rng.uniform(0.3, 3),
            "deuda": salary * rng.uniform(0, 4) * rng.lognormal(0, 0.05, n), "sobregiros": rng.binomial(1, 0.04, n).astype(float)}


def _inflow(p, late, rng, spec, low, high):
    noise = rng.lognormal(0, spec.get("noise", 0.35), len(MONTHS))
    p["abonos"] = p["abonos"] + late * p["haber"] * rng.uniform(low, high) * spec.get("strength", 1.0) * noise


def _debt(p, late, rng):
    p["deuda"] = p["deuda"] + late * p["haber"] * rng.uniform(15, 60)


def _listed(p, late, rng, spec):
    p["listas"] = late * np.maximum(rng.binomial(3, 0.6 * spec.get("strength", 1.0), len(MONTHS)), 0).astype(float)
    p["listas"][-1] = max(p["listas"][-1], 1.0)
    _inflow(p, late, rng, spec, 0.2, 1.0)


def _one_off(story, p, rng):
    n = len(MONTHS)
    if story == "venta_unica":
        p["abonos"][int(rng.integers(n - 3, n))] += p["haber"][0] * rng.uniform(6, 25)
    elif story == "bono_alto":
        p["abonos"] += np.array([m[4:] in ("03", "12") for m in MONTHS]) * p["haber"] * rng.uniform(3, 9)
    elif story == "haber_mal_cargado":
        p["haber"][int(rng.integers(n - 3, n))] *= rng.uniform(0.01, 0.1)


def _tell(story: str, p: dict, rng, spec: dict) -> dict:
    start = int(rng.integers(*spec.get("start", (12, 22))))
    late = np.arange(len(MONTHS)) >= start
    if story.startswith("listas"):
        _listed(p, late, rng, spec)
    elif story in ("desbalance", "desbalance_y_deuda"):
        _inflow(p, late, rng, spec, 2.5, 8)
    elif story == "desbalance_leve":
        _inflow(p, late, rng, spec, 1.2, 2.2)
    elif story == "acumula":
        _inflow(p, late, rng, spec, 0.7, 1.2)
        p["gasto"] = rng.uniform(0.3, 0.5)
    elif story == "sobregiros":
        p["sobregiros"] = p["sobregiros"] + late * rng.poisson(5, len(MONTHS))
    elif story == "ascenso":
        factor = np.where(late, rng.uniform(1.6, 2.8), 1.0)
        p["haber"], p["abonos"] = p["haber"] * factor, p["abonos"] * factor
    elif story == "operaciones_raras":
        p["ops"] = p["ops"] * np.where(late, rng.uniform(3, 7), 1.0)
    _one_off(story, p, rng)
    if story == "deuda" or story.endswith("_y_deuda"):
        _debt(p, late, rng)
    return p


def _rows(person: str, p: dict) -> list[dict]:
    rows, balance = [], p["saldo0"]
    for i, month in enumerate(MONTHS):
        inflow, outflow = p["abonos"][i], p["abonos"][i] * p["gasto"]
        balance = max(balance + inflow - outflow, 0.02 * p["saldo0"])
        rows.append({"id": person, "period": month, "abonos": round(inflow, 2), "haber": round(p["haber"][i], 2),
                     "cargos": round(outflow, 2), "saldo": round(balance, 2), "listas": p["listas"][i],
                     "deuda": round(p["deuda"][i], 2), "sobregiros": p["sobregiros"][i], "ops": p["ops"][i]})
    return rows


def panel(seed: int, people: int, distribution: str) -> tuple[pd.DataFrame, dict]:
    rng, spec = np.random.default_rng(seed), DISTRIBUTIONS[distribution]
    names = list(STORIES)
    shares = [spec.get("shares", {}).get(s, STORIES[s][1]) for s in names]
    shares[-1] = 1 - sum(shares[:-1])
    told = rng.choice(names, size=people, p=shares)
    frame = pd.DataFrame([row for i, story in enumerate(told) for row in _rows(f"P{i:05d}", _tell(story, _base(rng, spec), rng, spec))])
    return frame, {f"P{i:05d}": story for i, story in enumerate(told)}


def _scores(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    import torch

    from src.models.vae import VAEDetector

    torch.set_num_threads(1)  # the same bank must come out in every process, or stored answers would not match it
    values = np.log1p(frame[FEATURES].to_numpy(float))
    train = ~frame["period"].isin(OOT).to_numpy()
    scaled = StandardScaler().fit(values[train]).transform(values)
    forest = IsolationForest(n_estimators=200, random_state=seed, n_jobs=1).fit(scaled[train])
    with tempfile.TemporaryDirectory() as folder:
        vae = VAEDetector(latent_dim=3, hidden_dim=32, epochs=15, random_state=seed, device="cpu", batch_size=512)
        vae.fit(scaled[train], checkpoint_dir=folder, resume=False)
        return -forest.score_samples(scaled), vae.score_samples(scaled)


def _percentile(series: pd.Series) -> pd.Series:
    return 100 * series.rank(method="max") / len(series)


def cases(seed: int, people: int = 1000, distribution: str = "mixta") -> list[dict]:
    """The P95 union of one synthetic bank as v3 cases, each with its hidden ``story`` and ``importance``."""
    frame, told = panel(seed, people, distribution)
    frame["if"], frame["vae"] = _scores(frame, seed)
    oot = frame[frame["period"].isin(OOT)].copy()
    ranks = oot[["if", "vae"]].rank(pct=True) - 0.5 / len(oot)
    oot["comb"] = np.tan((ranks - 0.5) * np.pi).mean(axis=1)  # Cauchy combination, as the repository's fusion
    top = oot.groupby("id")[["if", "vae", "comb"]].max().apply(_percentile)
    chosen = top[(top > 95).any(axis=1)]
    history = {person: rows for person, rows in frame.groupby("id")}
    rng, spec = np.random.default_rng(seed + 1), DISTRIBUTIONS[distribution]
    return [_case(person, row, _seen(history[person], rng, spec), told[person]) for person, row in chosen.iterrows()]


def _seen(rows: pd.DataFrame, rng, spec: dict) -> list[dict]:
    """What the agent receives: fewer months and missing values when the distribution says so."""
    kept = rows.drop(columns=["id", "if", "vae"]).tail(spec.get("months", len(MONTHS))).to_dict("records")
    return [{k: None if k != "period" and rng.random() < spec.get("missing", 0) else v for k, v in row.items()} for row in kept]


def _case(person, top, history, story) -> dict:
    score = {"raw": 1.0, "percentile": float(top["comb"]), "p_value": None}
    return {"case_id": f"C{person}", "representative_period": OOT[-1], "flagged_periods": [OOT[-1]], "scores": {"combined": score},
            "detectors": {"in_if_top": bool(top["if"] > 95), "in_vae_top": bool(top["vae"] > 95)}, "history": history,
            "review": {"state": "nuevo", "material_change": None}, "data_quality": [], "story": story, "importance": STORIES[story][0]}
