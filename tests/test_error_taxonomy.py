"""Error taxonomy: lift must expose an over-represented category, the HT estimate must be unbiased."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.error_taxonomy import (TaxonomyInputs, entity_view, render_taxonomy_markdown,
                                           taxonomy_table)


def _population(n=400, seed=0):
    rng = np.random.default_rng(seed)
    ents = np.array([f"e{i}" for i in range(n)])
    history = np.where(np.arange(n) < 40, 1, 8)            # 10% cold-start entities
    score = rng.normal(size=n) + np.where(history == 1, 3.0, 0.0)   # the detector loves cold starts
    return TaxonomyInputs(entity=ents, period=np.zeros(n), score=score, history=history,
                          missing_share=np.zeros(n), driver=np.where(np.arange(n) % 2, "iforest", "vae"))


def test_entity_view_keeps_each_entitys_top_row():
    inp = TaxonomyInputs(entity=np.array(["a", "a", "b"]), period=np.array([1, 2, 1]),
                         score=np.array([0.1, 5.0, 1.0]), history=np.array([1, 7, 3]),
                         missing_share=np.array([0.5, 0.0, 0.1]))
    view = entity_view(inp)
    assert view.loc["a", "history"] == "6+" and view.loc["a", "missing"] == "0"
    assert view.loc["b", "missing"] == "(0, 20%]"


def test_lift_flags_the_category_the_queue_over_represents():
    view = entity_view(_population())
    queue = view.sort_values("score", ascending=False).index[:20]
    table = taxonomy_table(view, queue, [], 0.0)
    cold = table[(table.dimension == "history") & (table.category == "1-2")].iloc[0]
    warm = table[(table.dimension == "history") & (table.category == "6+")].iloc[0]
    assert cold["lift_queue"] > 5 and warm["lift_queue"] < 0.5
    assert table.groupby("dimension")["n_population"].sum().eq(400).all()


def test_horvitz_thompson_estimate_of_misses_below_the_cut_is_unbiased():
    view = entity_view(_population())
    order = view.sort_values("score", ascending=False).index
    queue, below = list(order[:20]), np.array(order[20:])
    truth = {e: int(i % 9 == 0) for i, e in enumerate(order)}          # positives spread below the cut
    true_missed = sum(truth[e] for e in below)
    n = 60
    p = n / len(below)
    rng = np.random.default_rng(1)
    est = []
    for _ in range(400):
        draw = rng.choice(below, size=n, replace=False)
        t = taxonomy_table(view, queue, draw, p, labels=truth)
        est.append(t[t.dimension == "driver"]["est_positives_below_cut"].sum())
    assert np.mean(est) == pytest.approx(true_missed, rel=0.05)
    # Ignoring the inclusion probability (counting only sampled positives) is badly biased.
    assert np.mean(est) * p < 0.5 * true_missed


def test_queue_precision_counts_only_reviewed_queue_entities():
    view = entity_view(_population())
    queue = list(view.sort_values("score", ascending=False).index[:10])
    labels = {queue[0]: 1, queue[1]: 0}
    t = taxonomy_table(view, queue, [], 0.1, labels=labels)
    rows = t[t.dimension == "driver"]
    assert rows["queue_reviewed"].sum() == 2 and rows["queue_true_positives"].sum() == 1


def test_markdown_says_whether_it_is_descriptive_or_labelled():
    view = entity_view(_population())
    queue = view.index[:5]
    plain = render_taxonomy_markdown(taxonomy_table(view, queue, [], 0.1), k=5, n_audit=0,
                                     inclusion_probability=0.1, labelled=False)
    assert "Sin etiquetas" in plain and "Periodos de historia" in plain and "est_recall" not in plain
    lab = render_taxonomy_markdown(taxonomy_table(view, queue, [], 0.1, labels={}), k=5, n_audit=0,
                                   inclusion_probability=0.1, labelled=True)
    assert "est_recall" in lab and "Sin etiquetas" not in lab


def _fake_models(n_ent=200, months=3, seed=0):
    import pandas as pd
    from src.data.loader import PanelSchema

    rng = np.random.default_rng(seed)
    keys = pd.DataFrame({"e": np.repeat([f"e{i}" for i in range(n_ent)], months),
                         "t": np.tile(np.arange(months), n_ent)})
    df = keys.assign(x=rng.normal(size=len(keys)), seg=np.where(keys.index % 2, "A", "B"))
    df.loc[df.index[:30], "x"] = np.nan
    scores = rng.normal(size=len(keys))
    models = {"vae": (None, scores, {}, None, None)}
    schema = PanelSchema(entity_col="e", time_col="t", target_col=None)
    oot = (keys["t"] == months - 1).to_numpy()
    return models, df, keys, schema, oot


def _run_phase(tmp_path, monkeypatch):
    """Run main's taxonomy phase on the fake panel with a recording stand-in for the shared sampler."""
    import sys
    import types
    import logging
    import main

    calls = {}

    def draw_audit_sample(entity_scores, cut, n, seed, *, run_id, queue, period, **_kw):
        below = entity_scores[entity_scores < cut]
        calls.update(cut=cut, n=n, seed=seed, run_id=run_id, queue=queue, period=period, n_below=len(below),
                     max_below=float(below.max()))
        ids = list(below.sample(n=n, random_state=seed).index)
        return types.SimpleNamespace(entity_ids=ids, inclusion_probability=n / len(below), draw_id="d1")

    monkeypatch.setitem(sys.modules, "src.evaluation.audit_sample",
                        types.SimpleNamespace(draw_audit_sample=draw_audit_sample))
    monkeypatch.setattr(main, "REPORTS_DIR", str(tmp_path))
    models, df, keys, schema, oot = _fake_models()
    cfg = main.PipelineConfig()
    cfg.diagnostic_segment_column = "seg"
    out = main._error_taxonomy_phase(cfg, models, df, keys, schema, oot, "run-7", logging.getLogger("t"))
    return out, calls


def test_pipeline_phase_ships_the_table_and_calls_the_shared_audit_sampler(tmp_path, monkeypatch):
    out, calls = _run_phase(tmp_path, monkeypatch)
    assert out is not None and out["k"] == 10                      # 5% of 200 entities
    from src.evaluation.error_taxonomy import AUDIT_SAMPLE_SIZE
    assert calls["n"] == AUDIT_SAMPLE_SIZE and calls["run_id"] == "run-7" and calls["queue"] == "vae"
    assert calls["period"] == "2"          # integer period index in this fake panel, passed through
    assert calls["n_below"] == 190 and calls["max_below"] < calls["cut"]   # strictly below the queue's cut
    assert out["inclusion_probability"] == pytest.approx(50 / 190)
    md = (tmp_path / "error_taxonomy.md").read_text(encoding="utf-8")
    assert "Segmento" in md and "Sorteo d1" in md
    import pandas as pd
    table = pd.read_csv(tmp_path / "error_taxonomy.csv")
    assert table[table.dimension == "history"]["category"].tolist() == ["3-5"]   # OOT is the 3rd period
    assert table[table.dimension == "segment"]["n_audit"].sum() == 50


def test_pipeline_phase_writes_the_blinded_r07_worksheet(tmp_path, monkeypatch):
    import pandas as pd

    out, _ = _run_phase(tmp_path, monkeypatch)
    # R-07 worksheet: the whole 10-entity queue (smaller than 50) plus the 50 drawn below the cut, blinded.
    sheet = pd.read_csv(tmp_path / "audit_worksheet.csv", dtype=str)
    key = pd.read_csv(tmp_path / "audit_worksheet_key.csv", dtype={"entity_id": str})
    assert len(sheet) == 60 and "stratum" not in sheet.columns and "score" not in sheet.columns
    assert key.groupby("stratum").size().to_dict() == {"below_cut": 50, "queue": 10}
    assert set(key[key.stratum == "below_cut"].entity_id) == set(map(str, out["audit_ids"]))
    assert (key.draw_id[key.stratum == "below_cut"] == "d1").all()
    assert "Hoja de auditoría R-07" in (tmp_path / "audit_worksheet.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("raw, expected", [(202504, "2025-04"), ("2025-04-01 00:00:00", "2025-04"),
                                           (np.datetime64("2024-12-01"), "2024-12"), ("2025-07", "2025-07")])
def test_audit_period_is_written_as_year_month(raw, expected):
    from src.evaluation.error_taxonomy import period_label

    assert period_label(raw) == expected
