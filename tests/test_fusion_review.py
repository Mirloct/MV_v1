"""Per-run fusion-rule recheck (src/models/fusion_review.py).

Each fixture fixes by construction which arm is truly best, so the test knows
the right recommendation without asking the code under test.
"""
from types import SimpleNamespace

import numpy as np

from src.models.fusion_review import ReviewPolicy, render_review_markdown, review_fusion_rule, write_review

N_ENT, T = 400, 6                     # 400 entities x 6 months
ENT = np.repeat(np.arange(N_ENT), T).astype(str)
MONTH = np.tile(np.arange(T), N_ENT)
VAL, EVAL = MONTH == 1, MONTH >= 3
OOT = MONTH >= 4
FAST = ReviewPolicy(n_boot=200)


def _null(seed, n=N_ENT * T):
    return -np.log(np.random.default_rng(seed).uniform(size=n))     # calibrated null surprisal


def _labels(pos):
    episode = np.where(pos, np.char.add(ENT, "#"), "")
    return SimpleNamespace(target=pos.astype(float), usable=np.ones(pos.size, bool), episode_id=episode, entity=ENT)


def _positives(seed, share=0.05):
    rng = np.random.default_rng(seed)
    hit_entities = rng.choice(N_ENT, size=int(share * N_ENT * 2), replace=False)   # ~40 entities
    return np.isin(np.repeat(np.arange(N_ENT), T), hit_entities) & EVAL


def test_without_labels_it_keeps_the_rule_and_says_why():
    z = {"iforest": _null(0), "vae": _null(1)}
    review = review_fusion_rule(z, "cauchy", val_mask=VAL, eval_mask=EVAL, oot_mask=OOT, policy=FAST)
    rec = review["recommendation"]
    assert (rec["action"], rec["recommended"], rec["evidence"]) == ("keep", "cauchy", "label_free")
    shares = review["label_free"]["validation_share_above_4_6"]
    assert 0.002 < shares["cauchy"] < 0.025          # 400 null rows: ~1% expected
    assert shares["fisher"] > shares["cauchy"]        # independent nulls: fisher ~5.6%
    assert abs(review["label_free"]["spearman_iforest_vae_oot"]) < 0.15


def test_a_useless_vae_makes_it_recommend_the_forest_alone():
    pos = _positives(2)
    z_if = np.where(pos, 6.0 + _null(3), _null(4))   # the forest separates positives
    z = {"iforest": z_if, "vae": _null(5)}           # the VAE is pure noise
    review = review_fusion_rule(z, "mean", val_mask=VAL, eval_mask=EVAL, oot_mask=OOT, labels=_labels(pos),
                                policy=FAST)
    rec = review["recommendation"]
    assert (rec["action"], rec["recommended"]) == ("disable_fusion", "iforest"), rec
    ap = review["labelled"]["metrics"]
    assert ap["iforest"]["ap"] > ap["mean"]["ap"] > ap["vae"]["ap"]
    assert review["labelled"]["paired_vs_configured"]["iforest"]["ci_low"] > 0


def test_complementary_detectors_make_it_recommend_a_rule_that_lets_either_one_flag():
    pos = _positives(6)
    half = np.random.default_rng(7).uniform(size=pos.size) < 0.5
    z = {"iforest": np.where(pos & half, 8.0 + _null(8), _null(9)),        # each detector sees
         "vae": np.where(pos & ~half, 8.0 + _null(10), _null(11))}         # only half the positives
    review = review_fusion_rule(z, "mean", val_mask=VAL, eval_mask=EVAL, oot_mask=OOT, labels=_labels(pos),
                                policy=FAST)
    rec = review["recommendation"]
    assert rec["action"] == "switch_rule" and rec["recommended"] in {"max", "cauchy", "fisher"}, rec
    ap = review["labelled"]["metrics"]
    assert ap[rec["recommended"]]["ap"] > max(ap["iforest"]["ap"], ap["vae"]["ap"], ap["mean"]["ap"])


def test_too_few_positive_episodes_never_trigger_a_change():
    pos = _positives(2, share=0.01)                  # ~8 entities, below the 20-episode floor
    z = {"iforest": np.where(pos, 6.0 + _null(3), _null(4)), "vae": _null(5)}
    review = review_fusion_rule(z, "mean", val_mask=VAL, eval_mask=EVAL, oot_mask=OOT, labels=_labels(pos),
                                policy=FAST)
    rec = review["recommendation"]
    assert (rec["action"], rec["evidence"]) == ("keep", "labels_insufficient")
    assert "paired_vs_configured" not in review["labelled"]
    assert review["labelled"]["metrics"]["iforest"]["ap"] > review["labelled"]["metrics"]["mean"]["ap"]


def test_report_explains_result_diagnosis_and_context(tmp_path):
    pos = _positives(2)
    z = {"iforest": np.where(pos, 6.0 + _null(3), _null(4)), "vae": _null(5)}
    review = review_fusion_rule(z, "mean", val_mask=VAL, eval_mask=EVAL, oot_mask=OOT, labels=_labels(pos),
                                policy=FAST)
    text = render_review_markdown(review)
    for needle in ("Desactivar la fusión", "Por qué:", "Diagnóstico sin etiquetas", "| iforest |", "Contexto"):
        assert needle in text, needle
    paths = write_review(review, str(tmp_path))
    assert '"disable_fusion"' in open(paths["json"], encoding="utf-8").read()


def _pipeline_models(z):
    scorer = SimpleNamespace(surprisals=z)
    return {"fusion": (scorer, None, {}, None, None)}


def test_pipeline_hook_uses_labels_only_when_gate_4_5_authorises_them(tmp_path, monkeypatch, caplog):
    import logging

    import main
    from main import PipelineConfig, _fusion_rule_review

    monkeypatch.setattr(main, "REPORTS_DIR", str(tmp_path))
    pos = _positives(2)
    z = {"iforest": np.where(pos, 6.0 + _null(3), _null(4)), "vae": _null(5)}
    masks = {"val": VAL, "test": MONTH == 3, "oot": OOT}
    cfg = PipelineConfig(fusion_rule="mean")
    logger = logging.getLogger("fusion-review-test")

    red = {"status": "loaded", "gate": {"level": "rojo", "supervised_challengers_allowed": False},
           "labels": _labels(pos)}
    models = _pipeline_models(z)
    review = _fusion_rule_review(cfg, models, masks, red, logger)
    assert review["labelled"] is None and review["recommendation"]["action"] == "keep"
    assert "no autoriza" in review["recommendation"]["why"]

    green = {**red, "gate": {"level": "verde", "supervised_challengers_allowed": True}}
    models = _pipeline_models(z)
    with caplog.at_level(logging.WARNING, logger="fusion-review-test"):
        review = _fusion_rule_review(cfg, models, masks, green, logger)
    assert review["recommendation"]["action"] == "disable_fusion"
    assert models["fusion"][2]["rule_review"]["recommended"] == "iforest"
    assert "rule recheck on this run's data: disable_fusion" in caplog.text
    assert (tmp_path / "fusion_rule_review.md").is_file()
    assert _fusion_rule_review(cfg, {}, masks, green, logger) is None      # fusion off: nothing to review


def test_when_no_arm_beats_a_random_queue_it_says_no_signal_instead_of_keep():
    pos = _positives(12)
    z = {"iforest": _null(13), "vae": _null(14)}            # neither detector sees the positives
    review = review_fusion_rule(z, "cauchy", val_mask=VAL, eval_mask=EVAL, oot_mask=OOT, labels=_labels(pos),
                                policy=FAST)
    assert review["recommendation"]["action"] == "no_signal", review["recommendation"]
    assert not any(review["labelled"]["above_chance"].values())


def test_holm_step_down_matches_the_textbook_example():
    from src.models.fusion_review import _holm

    assert _holm({"a": 0.01, "c": 0.03, "b": 0.04}) == {"a": 0.03, "c": 0.06, "b": 0.06}
