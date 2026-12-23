"""Source-drift simulation for the panel keys (architecture review, 2026-11-30).

Each case injects one realistic upstream change into a valid monthly panel and
asserts the outcome that is correct by construction: either the right key is
still chosen, or the run stops naming the cause and the fix. Before this review
the first four drifts below were accepted silently (wrong time or entity key,
every gate green).
"""
from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.data.loader import AmbiguousPanelKeyError, PanelKeyError, load_or_generate_panel
from src.utils import assumptions
from src.utils.assumptions import SchemaAssumptionError, TemporalSplitAssumptionError

N_ENTITIES, N_PERIODS = 30, 6


def valid_panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = [{"entity_id": f"E{e:03d}", "period": f"2024{p + 1:02d}",
             "monthly_transactions_amount": float(rng.gamma(2, 100)),
             "withdrawal_amount": float(rng.gamma(2, 50))}
            for e in range(N_ENTITIES) for p in range(N_PERIODS)]
    return pd.DataFrame(rows)


class DriftCase(unittest.TestCase):
    def load(self, df: pd.DataFrame, **declared):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "panel.csv"
            df.to_csv(path, index=False)
            return load_or_generate_panel(data_path=str(path), **declared)

    def load_and_validate(self, df: pd.DataFrame, **declared):
        loaded, schema = self.load(df, **declared)
        assumptions.validate_panel(loaded, schema.entity_col, schema.time_col)
        return loaded, schema


class KeyInferenceUnderDrift(DriftCase):
    def test_new_period_like_column_before_the_key_does_not_hijack_time(self):
        df = valid_panel()
        df.insert(0, "grace_period_days", np.arange(len(df)) % 90)
        loaded, schema = self.load_and_validate(df)
        self.assertEqual(schema.time_col, "period")
        self.assertEqual(loaded["period"].min(), pd.Timestamp("2024-01-01"))

    def test_new_column_containing_id_does_not_hijack_entity(self):
        df = valid_panel()
        df.insert(0, "paid_amount", np.linspace(1.0, 2.0, len(df)))
        _, schema = self.load_and_validate(df)
        self.assertEqual(schema.entity_col, "entity_id")

    def test_two_equally_good_time_candidates_stop_and_name_both(self):
        df = valid_panel().rename(columns={"period": "start_date"})
        df["end_date"] = df["start_date"]
        with self.assertRaises(AmbiguousPanelKeyError) as caught:
            self.load(df)
        message = str(caught.exception)
        self.assertIn("'start_date'", message)
        self.assertIn("'end_date'", message)
        self.assertIn("data.time_column", message)

    def test_declared_keys_win_over_hints(self):
        df = valid_panel().rename(columns={"period": "mes", "entity_id": "cliente"})
        df.insert(0, "grace_period_days", 30)
        loaded, schema = self.load_and_validate(df, time_column="mes", entity_column="cliente")
        self.assertEqual((schema.time_col, schema.entity_col), ("mes", "cliente"))
        self.assertEqual(loaded["mes"].nunique(), N_PERIODS)

    def test_declared_key_absent_from_panel_stops_with_the_name(self):
        with self.assertRaises(PanelKeyError) as caught:
            self.load(valid_panel(), time_column="codmes")
        self.assertIn("data.time_column is 'codmes'", str(caught.exception))


    def test_declared_entity_absent_from_synthetic_panel_falls_back_to_inference(self):
        from src.data.loader import _infer_schema
        schema = _infer_schema(valid_panel(), logging.getLogger("test"), is_synthetic=True,
                               entity_column="codclavepartycli")
        self.assertEqual(schema.entity_col, "entity_id")

    def test_project_config_declares_the_confirmed_person_id(self):
        import main
        from src.utils.config_file import apply_config_file
        cfg = main.PipelineConfig()
        apply_config_file(cfg, str(Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"), frozenset())
        self.assertEqual(cfg.entity_column, "codclavepartycli")


class KeyPlausibilityGate(DriftCase):
    def test_day_count_taken_as_time_key_stops(self):
        # The real period column was renamed to a name no hint knows, so the only
        # hinted column left is a day count: it parses as 1970 epoch nanoseconds.
        df = valid_panel().rename(columns={"period": "mes"})
        df.insert(0, "grace_period_days", np.arange(len(df)) % 90)
        with self.assertRaises(SchemaAssumptionError) as caught:
            self.load_and_validate(df)
        self.assertEqual(caught.exception.check, "schema.time_key_is_calendar")
        self.assertEqual(caught.exception.observed["min_year"], 1970)

    def test_per_row_value_declared_as_entity_stops(self):
        df = valid_panel()
        df["row_ref"] = np.arange(len(df))
        with self.assertRaises(SchemaAssumptionError) as caught:
            self.load_and_validate(df, entity_column="row_ref")
        self.assertEqual(caught.exception.check, "schema.entity_key_repeats")
        self.assertEqual(caught.exception.observed["median_periods_per_entity"], 1.0)

    def test_null_entity_is_reported_as_null_not_as_duplicate(self):
        df = valid_panel()
        df.loc[[0, 7, 13], "entity_id"] = None
        with self.assertRaises(SchemaAssumptionError) as caught:
            self.load_and_validate(df)
        self.assertEqual(caught.exception.check, "schema.no_null_keys")
        self.assertEqual(caught.exception.observed, {"entity_id": 3, "period": 0})

    def test_malformed_periods_are_counted_and_named(self):
        df = valid_panel()
        df.loc[[2, 40, 99], "period"] = "2024-13"
        with self.assertRaises(TemporalSplitAssumptionError) as caught:
            self.load_and_validate(df)
        self.assertEqual(caught.exception.observed["n_unparseable"], 3)
        self.assertEqual(caught.exception.observed["examples"], ["2024-13"])

    def test_missing_month_is_flagged_but_does_not_stop(self):
        df = valid_panel()
        df = df[df["period"] != "202403"]
        recorded = []
        with mock.patch.object(assumptions.observability, "check",
                               side_effect=lambda **kw: recorded.append(kw)):
            self.load_and_validate(df)
        gaps = [kw for kw in recorded if kw["name"] == "schema.no_period_gaps"]
        self.assertEqual(len(gaps), 1)
        self.assertFalse(gaps[0]["passed"])
        self.assertEqual(gaps[0]["observed"], {"missing_months": ["2024-03"]})

    def test_complete_panel_records_no_gap(self):
        recorded = []
        with mock.patch.object(assumptions.observability, "check",
                               side_effect=lambda **kw: recorded.append(kw)):
            self.load_and_validate(valid_panel())
        gaps = [kw for kw in recorded if kw["name"] == "schema.no_period_gaps"]
        self.assertEqual([kw["passed"] for kw in gaps], [True])



class DeclaredKeysConfig(unittest.TestCase):
    def test_yaml_keys_reach_the_pipeline_config(self):
        import main
        from src.utils.config_file import apply_config_file
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.yaml"
            path.write_text("data:\n  time_column: codmes\n  entity_column: codclavepartycli\n",
                            encoding="utf-8")
            cfg = main.PipelineConfig()
            apply_config_file(cfg, str(path), frozenset())
        self.assertEqual((cfg.time_column, cfg.entity_column), ("codmes", "codclavepartycli"))

    def test_defaults_leave_keys_to_inference(self):
        import main
        cfg = main.PipelineConfig()
        self.assertEqual((cfg.time_column, cfg.entity_column), ("", ""))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    unittest.main()
