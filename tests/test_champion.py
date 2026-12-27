"""The frozen champion: candidate, promotion, verified load, production config, monitoring.

Data sources / inputs: small in-memory panels; no pipeline run.
Created: 2026-12-27
Last modified: 2026-12-27
Changelog: 2026-12-27 — first version.
"""
import dataclasses
import json
import os

import numpy as np
import pandas as pd
import pytest

from main import PipelineConfig, _enforce_model_training_contract
from src.data.loader import PanelSchema
from src.evaluation import champion_monitor as cm
from src.preprocessing import fit_transform_panel
from src.utils import champion as ch


def _panel(n_months, seed=0, n=80):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2026-01-01", periods=n_months, freq="MS")
    return pd.concat([pd.DataFrame({"entity_id": [f"e{i}" for i in range(n)], "period": m,
                                    "saldo": rng.normal(100, 10, n), "deuda": rng.normal(50, 5, n),
                                    "zona": rng.choice(["a", "b"], n)}) for m in months], ignore_index=True)


SCHEMA = PanelSchema(entity_col="entity_id", time_col="period", target_col=None)


@pytest.fixture
def candidate(tmp_path):
    """A complete run's leftovers: two detector files, the fitted state and a passing scorecard."""
    models = tmp_path / "models"
    models.mkdir()
    (models / "iforest.joblib").write_bytes(b"forest")
    (models / "vae_best.pt").write_bytes(b"vae")
    df = _panel(6)
    train = (df["period"] < "2026-05-01").to_numpy()
    X, _, names, pre = fit_transform_panel(df, SCHEMA, fit_mask=train, return_pipeline=True)
    ch.save_candidate(str(models), run_id="r1", config=PipelineConfig(fusion_rule="mean"), preprocessor=pre,
                      vae_input_scaler=None, feature_names=names, df=df, model_columns=["saldo", "deuda", "zona"],
                      key_columns=["entity_id", "period"], numeric_columns=["saldo", "deuda"], train_mask=train,
                      time_col="period", synthetic=True, extra_detectors={})
    card = tmp_path / "validation_scorecard.json"
    card.write_text(json.dumps({"run_id": "r1", "controls": [{"control": "c", "status": "amarillo"}]}))
    return {"models": str(models), "card": str(card), "target": str(tmp_path / "champion"), "df": df, "X": X}


def _promote(c, **kw):
    args = {"approved_by": "Ana", "reason": "primera versión", "target": c["target"], **kw}
    return ch.promote(c["models"], c["card"], **args)


def test_a_new_month_is_scored_with_the_frozen_preprocessing(candidate):
    _promote(candidate)
    model = ch.load(candidate["target"])
    # Month 7 has a tripled balance: a refitted scaler would absorb part of it.
    new = _panel(1, seed=9).assign(period=pd.Timestamp("2026-07-01"), saldo=lambda d: d["saldo"] * 3)
    longer = pd.concat([candidate["df"], new], ignore_index=True)
    X, keys, _, _ = model.transform(longer, SCHEMA)
    dense = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)
    old = np.asarray(candidate["X"].toarray() if hasattr(candidate["X"], "toarray") else candidate["X"], dtype=float)
    np.testing.assert_allclose(dense[:len(old)], old)          # the old months keep their exact values
    assert len(keys) == len(longer)
    assert model.age_months(longer["period"].max()) == 1


@pytest.mark.parametrize("name", ["iforest.joblib", "vae_best.pt", "candidate.joblib"])
def test_a_changed_file_is_refused_before_it_is_unpickled(candidate, name):
    _promote(candidate)
    with open(os.path.join(candidate["target"], name), "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ch.ChampionError, match="SHA-256"):
        ch.load(candidate["target"])


def test_promotion_needs_a_person_a_reason_and_this_runs_scorecard(candidate):
    with pytest.raises(ch.ChampionError, match="quién aprueba"):
        _promote(candidate, approved_by=" ")
    with open(candidate["card"], "w") as fh:
        json.dump({"run_id": "otra", "controls": []}, fh)
    with pytest.raises(ch.ChampionError, match="no corresponde a la corrida"):
        _promote(candidate)
    assert not os.path.exists(candidate["target"])


@pytest.mark.parametrize("status", ["rojo", "no medido"])
def test_a_blocking_control_needs_a_written_exception(candidate, status):
    with open(candidate["card"], "w") as fh:
        json.dump({"run_id": "r1", "controls": [{"control": "Semillas VAE", "status": status}]}, fh)
    with pytest.raises(ch.ChampionError, match="Semillas VAE"):
        _promote(candidate)
    manifest = _promote(candidate, exception="piloto de un mes")
    assert manifest["red_controls_accepted"] == ["Semillas VAE"] and manifest["exception"] == "piloto de un mes"


def test_models_from_another_run_cannot_be_promoted(candidate):
    with open(os.path.join(candidate["models"], "iforest.joblib"), "wb") as fh:
        fh.write(b"another forest")
    with pytest.raises(ch.ChampionError, match="no son los de la corrida"):
        _promote(candidate)


def test_replacing_a_champion_archives_it_and_the_archive_can_be_promoted_back(candidate):
    _promote(candidate)
    _promote(candidate, reason="segunda")
    archived = os.path.join(candidate["target"], ch.HISTORY_DIR)
    (folder,) = os.listdir(archived)
    previous = os.path.join(archived, folder)
    ch.promote(previous, os.path.join(previous, ch.SCORECARD_FILE), approved_by="Ana", reason="volver",
               target=candidate["target"])
    assert ch.load(candidate["target"]).manifest["reason"] == "volver"
    with open(os.path.join(candidate["target"], ch.PROMOTIONS_FILE)) as fh:
        assert [json.loads(line)["reason"] for line in fh] == ["primera versión", "segunda", "volver"]


def test_the_panel_is_refused_when_it_is_not_what_the_model_learned(candidate):
    _promote(candidate)
    model, df = ch.load(candidate["target"]), candidate["df"]
    assert model.check_panel(df.assign(nueva=1), synthetic=True) == ["nueva"]      # keys are not "new" columns
    with pytest.raises(ch.ChampionError, match="deuda"):
        model.check_panel(df.drop(columns="deuda"), synthetic=True)
    with pytest.raises(ch.ChampionError, match="tipo.*saldo"):
        model.check_panel(df.assign(saldo=df["saldo"].astype(str)), synthetic=True)
    with pytest.raises(ch.ChampionError, match="sintéticos"):
        model.check_panel(df, synthetic=False)


def test_production_config_keeps_the_approved_settings_and_trains_nothing(candidate):
    from src.utils.config_file import apply_config_file

    _promote(candidate)
    config = ch.apply_to_config(PipelineConfig(), ch.load(candidate["target"]))
    path = os.path.join(candidate["target"], "other.yaml")
    with open(path, "w") as fh:
        fh.write("fusion:\n  own_history: true\ndiagnostic:\n  run_suite: true\n")
    apply_config_file(config, path, frozenset(config.cli_explicit))
    _enforce_model_training_contract(config)
    assert config.fusion_rule == "mean" and config.fusion_own_history is False
    assert (config.tune, config.reuse_trained, config.run_diagnostic_suite, config.run_sensitivity_analysis,
            config.run_default_check, config.run_validation_study) == (False, True, False, False, False, False)


def test_every_config_field_is_either_frozen_or_operational():
    names = {f.name for f in dataclasses.fields(PipelineConfig)}
    assert ch.OPERATIONAL_FIELDS <= names, "a renamed field would silently stop being excluded"


@pytest.mark.parametrize("age,status", [(0, "verde"), (4, "verde"), (5, "amarillo"), (6, "amarillo"), (7, "rojo")])
def test_age_signal(age, status):
    assert cm.age_signal(age)["status"] == status


def test_monitor_flags_the_shifted_variable_and_a_saturated_detector(candidate):
    _promote(candidate)
    model = ch.load(candidate["target"])
    df = _panel(1, seed=3, n=400).assign(saldo=lambda d: d["saldo"] + 40)
    verdicts = {"iforest": {"status": "high", "share": .3, "ci_low": .02, "ci_high": .09},
                "vae": {"status": "ok", "share": .05, "ci_low": .02, "ci_high": .09}}
    result = cm.monitor(model, df, np.ones(len(df), bool), "2026-07-01", verdicts, [])
    by = {s["signal"]: s for s in result["signals"]}
    drift = by["Deriva de variables (PSI)"]
    assert drift["status"] == "rojo" and drift["value"].startswith("1 de 2")      # 50% of variables > 20%
    assert by["Alertas de iforest sobre su P95 de referencia"]["status"] == "rojo"
    assert by["Alertas de vae sobre su P95 de referencia"]["status"] == "verde"
    assert result["status"] == "rojo" and all(s["action"] for s in result["signals"])
