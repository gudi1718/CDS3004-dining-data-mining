"""Verification tests for the 500-case educational demonstration."""

from __future__ import annotations

import hashlib
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic" / "education_demo_500"
RAW = SYNTHETIC_DIR / "SYNTHETIC_500_messy_raw.csv"
GROUND_TRUTH = SYNTHETIC_DIR / "INTERNAL_ground_truth_500.csv"
BENCHMARK = (
    PROJECT_ROOT
    / "stages"
    / "stage_01_data_quality_preprocessing"
    / "outputs"
    / "synthetic_demo"
)
CLEAN = BENCHMARK / "SYNTHETIC_500_analysis_ready.csv"
MODEL_OUTPUT = (
    PROJECT_ROOT
    / "stages"
    / "stage_03_classification_model_evaluation"
    / "outputs"
    / "synthetic_demo"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RawPreservationTests(unittest.TestCase):
    def test_real_raw_snapshot_matches_project_original(self) -> None:
        originals = list(PROJECT_ROOT.glob("嶺南大學生校內外餐飲消費習慣與偏好調查*.csv"))
        self.assertTrue(originals, "Original Google Forms CSV is missing")
        raw_snapshot = PROJECT_ROOT / "data" / "raw" / "survey_responses.csv"
        self.assertTrue(raw_snapshot.exists())
        self.assertEqual(digest(originals[0]), digest(raw_snapshot))

    def test_real_pilot_still_has_17_rows(self) -> None:
        raw_snapshot = pd.read_csv(
            PROJECT_ROOT / "data" / "raw" / "survey_responses.csv",
            encoding="utf-8-sig",
        )
        self.assertEqual(len(raw_snapshot), 17)


class SyntheticDatasetTests(unittest.TestCase):
    def test_base_and_exported_counts(self) -> None:
        ground_truth = pd.read_csv(GROUND_TRUTH, encoding="utf-8-sig")
        raw = pd.read_csv(RAW, encoding="utf-8-sig")
        self.assertEqual(len(ground_truth), 500)
        self.assertEqual(len(raw), 518)
        self.assertEqual(raw.shape[1], 20)
        self.assertNotIn("synthetic_case_id", raw.columns)

    def test_messy_data_contains_controlled_problems(self) -> None:
        raw = pd.read_csv(RAW, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        self.assertTrue((raw.iloc[:, 3] == "0").any())
        self.assertTrue(raw.iloc[:, 10].map(lambda value: len(value.split(",")) == 1).any())
        self.assertTrue(raw.duplicated(subset=raw.columns[1:19]).any())


class CleaningBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.clean = pd.read_csv(CLEAN, encoding="utf-8-sig")
        cls.metrics = pd.read_json(
            BENCHMARK / "benchmark_metrics.json",
            typ="series",
        )

    def test_cleaned_row_count_and_schema(self) -> None:
        self.assertEqual(len(self.clean), 461)
        self.assertEqual(self.clean.shape[1], 47)
        self.assertTrue(self.clean["response_id"].is_unique)
        self.assertFalse(
            self.clean["venue_group"].isin(["Campus", "Fu Tai"]).eq(False).any()
        )

    def test_class_counts(self) -> None:
        self.assertEqual(
            self.clean["venue_group"].value_counts().to_dict(),
            {"Fu Tai": 273, "Campus": 188},
        )

    def test_injected_defect_recall(self) -> None:
        self.assertGreaterEqual(float(self.metrics["recall"]), 0.95)
        self.assertEqual(int(self.metrics["appended_duplicate_rows"]), 18)
        self.assertEqual(int(self.metrics["duplicate_copy_rows_flagged"]), 18)


class ModelingPreparationTests(unittest.TestCase):
    def test_stratified_split_shapes_and_classes(self) -> None:
        x_train = pd.read_csv(MODEL_OUTPUT / "X_train_scaled.csv")
        x_test = pd.read_csv(MODEL_OUTPUT / "X_test_scaled.csv")
        y_train = pd.read_csv(MODEL_OUTPUT / "y_train.csv").iloc[:, 0]
        y_test = pd.read_csv(MODEL_OUTPUT / "y_test.csv").iloc[:, 0]
        self.assertEqual(x_train.shape, (368, 34))
        self.assertEqual(x_test.shape, (93, 34))
        self.assertEqual(y_train.value_counts().to_dict(), {1: 218, 0: 150})
        self.assertEqual(y_test.value_counts().to_dict(), {1: 55, 0: 38})

    def test_training_scaling_and_no_leakage(self) -> None:
        x_train = pd.read_csv(MODEL_OUTPUT / "X_train_scaled.csv")
        numeric = x_train.filter(regex="^num__")
        self.assertLess(float(numeric.mean().abs().max()), 0.01)
        self.assertTrue(((numeric.std(ddof=0) - 1).abs() < 0.02).all())
        forbidden = ("main_venue", "venue_group", "satisfaction", "meal_spend", "comment")
        self.assertFalse(any(term in column.lower() for column in x_train.columns for term in forbidden))
        self.assertEqual(int(x_train.isna().sum().sum()), 0)


if __name__ == "__main__":
    unittest.main()
