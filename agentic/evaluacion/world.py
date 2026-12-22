"""Synthetic bank with known stories, to measure whether an expert improves the queue.

Inputs: a seed. Created: 2026-12-22

Every person has a story that sets how much an investigator would care (relevance 0 to 3). The stories
include innocent look-alikes: bonuses, promotions, a sold asset, a second job, a mis-loaded salary.
The top 5% comes from a real Isolation Forest and the repository's VAE fitted on that same panel.
Limit: the stories were written by the same author as the rules, so results rank experts among
themselves; they do not predict performance on real people.
"""
from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd

MONTHS = [f"{2025 + (m // 12)}{m % 12 + 1:02d}" for m in range(24)]
OOT = MONTHS[-3:]
# story: (relevance, share of people)
STORIES = {"desbalance": (3, 0.010), "acumula": (3, 0.006), "listas": (3, 0.007), "paso": (3, 0.007),
           "desbalance_leve": (2, 0.010), "venta_unica": (1, 0.010), "lista_aislada": (1, 0.010),
           "segundo_empleo": (1, 0.012), "ascenso": (0, 0.015), "bono_alto": (0, 0.015), "haber_mal_cargado": (0, 0.012),
           "transferencias_propias": (0, 0.015), "operaciones_raras": (0, 0.020), "normal": (0, None)}


def _base(rng) -> dict:
    n = len(MONTHS)
    salary = float(np.exp(rng.normal(8.4, 0.45))) * np.ones(n)
    season = np.array([{"07": 2.0, "12": 2.0, "05": 1.5, "11": 1.5, "03": 1.3}.get(m[4:], 1.0) for m in MONTHS])
    other = rng.uniform(0.0, 0.35) * salary * rng.lognormal(0, 0.5, n)
    inflow = salary * season * rng.normal(1, 0.03, n) + other
    return {"haber": salary, "abonos": inflow, "gasto": rng.uniform(0.85, 1.0), "listas": np.zeros(n),
            "ops": rng.poisson(rng.uniform(8, 40), n).astype(float), "saldo0": salary[0] * rng.uniform(0.3, 3), "paso": np.zeros(n)}


def _tell(story: str, p: dict, rng) -> dict:
    n, start = len(MONTHS), int(rng.integers(12, 22))
    late = np.arange(n) >= start
    salary = p["haber"].copy()
    noise = rng.lognormal(0, 0.35, n)
    if story in ("desbalance", "desbalance_leve"):
        low, high = (2.5, 8) if story == "desbalance" else (1.2, 2.2)
        p["abonos"] += late * salary * rng.uniform(low, high) * noise
        p["gasto"] = rng.uniform(0.6, 0.98)
    elif story == "acumula":
        p["abonos"] += late * salary * rng.uniform(0.9, 2.0) * noise
        p["gasto"] = rng.uniform(0.3, 0.5)
    elif story == "listas":
        p["listas"] = late * rng.binomial(3, rng.uniform(0.3, 0.8), n).astype(float)
        p["abonos"] += late * salary * rng.uniform(0.3, 2.5) * noise
    elif story == "paso":
        p["paso"] = late * salary * rng.uniform(1.5, 7) * noise
        p["ops"] += late * rng.poisson(15, n)
        p["saldo0"] *= 0.2
    elif story == "venta_unica":
        p["abonos"][int(rng.integers(n - 3, n))] += salary[0] * rng.uniform(6, 25)
    elif story == "lista_aislada":
        p["listas"][int(rng.integers(n - 4, n))] = 1.0
    elif story == "segundo_empleo":
        p["abonos"] += salary * rng.uniform(0.8, 1.6) * rng.lognormal(0, 0.1, n)
    elif story == "ascenso":
        factor = np.where(late, rng.uniform(1.6, 2.8), 1.0)
        p["haber"], p["abonos"] = p["haber"] * factor, p["abonos"] * factor
    elif story == "bono_alto":
        p["abonos"] += np.array([m[4:] in ("03", "12") for m in MONTHS]) * salary * rng.uniform(3, 9)
    elif story == "haber_mal_cargado":
        p["haber"][int(rng.integers(n - 3, n))] = salary[0] * rng.uniform(0.01, 0.1)
    elif story == "transferencias_propias":
        p["paso"] = salary * rng.uniform(0.2, 0.6) * noise
        p["ops"] += rng.poisson(20, n)
    elif story == "operaciones_raras":
        p["ops"] *= np.where(late, rng.uniform(3, 7), 1.0)
    return p


def _rows(person: str, p: dict) -> list[dict]:
    rows, balance = [], p["saldo0"]
    for i, month in enumerate(MONTHS):
        inflow = p["abonos"][i] + p["paso"][i]
        outflow = p["abonos"][i] * p["gasto"] + p["paso"][i] * 0.98
        balance = max(balance + inflow - outflow, 0.02 * p["haber"][0])
        rows.append({"id": person, "period": month, "abonos": round(inflow, 2), "haber": round(p["haber"][i], 2),
                     "cargos": round(outflow, 2), "saldo": round(balance, 2), "listas": p["listas"][i], "ops": p["ops"][i]})
    return rows


COLUMNS = {"abonos_mes": "abonos", "haber_mensual": "haber", "cargos_mes": "cargos", "saldo_medio": "saldo",
           "n_depositantes_lista_negativa": "listas"}
SEASONAL = {3, 4, 5, 7, 11, 12}


def panel(seed: int, people: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    names, shares = list(STORIES), [STORIES[s][1] for s in STORIES]
    shares[-1] = 1 - sum(s for s in shares if s)
    told = rng.choice(names, size=people, p=shares)
    rows = [row for i, story in enumerate(told) for row in _rows(f"P{i:05d}", _tell(story, _base(rng), rng))]
    return pd.DataFrame(rows), {f"P{i:05d}": story for i, story in enumerate(told)}


def _scores(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    from src.models.vae import VAEDetector

    values = np.log1p(frame[["abonos", "haber", "cargos", "saldo", "listas", "ops"]].to_numpy(float))
    train = ~frame["period"].isin(OOT).to_numpy()
    scaled = StandardScaler().fit(values[train]).transform(values)
    forest = IsolationForest(n_estimators=200, random_state=seed, n_jobs=2).fit(scaled[train])
    with tempfile.TemporaryDirectory() as folder:
        vae = VAEDetector(latent_dim=3, hidden_dim=32, epochs=15, random_state=seed, device="cpu", batch_size=512)
        vae.fit(scaled[train], checkpoint_dir=folder, resume=False)
        return -forest.score_samples(scaled), vae.score_samples(scaled)


def _percentile(series: pd.Series) -> pd.Series:
    return 100 * series.rank(method="max") / len(series)


def cases(seed: int, people: int = 1000) -> list[dict]:
    """The P95 union of one synthetic bank as v3 cases, each with its hidden ``story``."""
    frame, told = panel(seed, people)
    frame["if"], frame["vae"] = _scores(frame, seed)
    oot = frame[frame["period"].isin(OOT)].copy()
    ranks = oot[["if", "vae"]].rank(pct=True) - 0.5 / len(oot)
    oot["comb"] = np.tan((ranks - 0.5) * np.pi).mean(axis=1)  # Cauchy combination, as the repository's fusion
    top = oot.groupby("id")[["if", "vae", "comb"]].max().apply(_percentile)
    chosen = top[(top > 95).any(axis=1)]
    cut = oot.groupby("id")["comb"].max().quantile(0.95)
    history = {person: rows for person, rows in frame.groupby("id")}
    return [_case(person, row, oot[(oot["id"] == person)], cut, history[person], told[person])
            for person, row in chosen.iterrows()]


def _case(person, top, oot, cut, rows, story) -> dict:
    flagged = sorted(oot.loc[oot["comb"] >= cut, "period"]) or [oot.loc[oot["comb"].idxmax(), "period"]]
    history = rows.drop(columns=["id", "if", "vae"]).to_dict("records")
    listed = [r["listas"] for r in history if r["period"] <= flagged[-1]][-3:]
    return {"case_id": f"C{person}", "representative_period": flagged[-1], "flagged_periods": flagged,
            "scores": {"combined": {"percentile": float(top["comb"])}},
            "detectors": {"in_if_top": bool(top["if"] > 95), "in_vae_top": bool(top["vae"] > 95)},
            "history": history, "criteria": [{"id": "CR-02", "status": "met" if max(listed) >= 1 else "not_met"}],
            "review": {"state": "nuevo", "material_change": None}, "data_quality": [], "story": story,
            "relevance": STORIES[story][0]}
