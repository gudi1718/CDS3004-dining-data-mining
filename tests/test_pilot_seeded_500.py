"""Verification tests for the active pilot-seeded synthetic demonstration."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data" / "synthetic" / "pilot_seeded_500"
STAGE1 = (
    PROJECT_ROOT
    / "stages"
    / "stage_01_data_quality_preprocessing"
    / "outputs"
    / "pilot_seeded_demo"
)
STAGE3 = (
    PROJECT_ROOT
    / "stages"
    / "stage_03_classification_model_evaluation"
    / "outputs"
    / "pilot_seeded_demo"
)


class PilotSeededGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = pd.read_csv(
            DATA / "SYNTHETIC_PILOT_SEEDED_500_messy_raw.csv",
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )
        cls.truth = pd.read_csv(
            DATA / "INTERNAL_pilot_seeded_ground_truth_500.csv",
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )
        cls.issues = pd.read_csv(
            DATA / "INTERNAL_pilot_seeded_injected_issues.csv",
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )

    def test_seed_provenance_and_unique_cases(self) -> None:
        self.assertEqual(self.truth.shape[0], 500)
        self.assertEqual(self.truth["pilot_seed_id"].nunique(), 17)
        self.assertEqual(self.truth["synthetic_case_id"].nunique(), 500)
        answer_columns = self.truth.columns[2:]
        self.assertFalse(self.truth[answer_columns].duplicated().any())

    def test_ratio_is_not_forced_to_exact_pilot_counts(self) -> None:
        venue = self.truth.iloc[:, 7]
        futai = int(venue.str.startswith("富泰").sum())
        campus = int(venue.str.startswith("校內").sum())
        self.assertEqual(futai + campus, 500)
        self.assertEqual((campus, futai), (148, 352))
        self.assertNotEqual((campus, futai), (147, 353))

    def test_controlled_defects_are_present(self) -> None:
        self.assertEqual(len(self.raw), 518)
        self.assertEqual(self.raw.shape[1], 20)
        self.assertGreaterEqual(len(self.issues), 100)
        required = {
            "duplicate_answers",
            "missing_required",
            "invalid_likert",
            "invalid_numeric",
            "negative_numeric",
            "q10_item_count",
            "zero_budget",
            "spend_over_budget",
        }
        self.assertTrue(required.issubset(set(self.issues["issue_type"])))


class PilotSeededCleaningTests(unittest.TestCase):
    def test_cleaning_accounting_and_recall(self) -> None:
        clean = pd.read_csv(
            STAGE1 / "SYNTHETIC_500_analysis_ready.csv",
            encoding="utf-8-sig",
        )
        metrics = json.loads(
            (STAGE1 / "benchmark_metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(clean), 461)
        self.assertEqual(clean["venue_group"].value_counts().to_dict(), {"Fu Tai": 321, "Campus": 140})
        self.assertEqual(metrics["injected_defect_checks"], 95)
        self.assertEqual(metrics["detected_defect_checks"], 95)
        self.assertEqual(metrics["recall"], 1.0)


class PilotSeededModelingTests(unittest.TestCase):
    def test_split_and_training_only_scaling(self) -> None:
        train_x = pd.read_csv(STAGE3 / "X_train_scaled.csv")
        test_x = pd.read_csv(STAGE3 / "X_test_scaled.csv")
        train_y = pd.read_csv(STAGE3 / "y_train.csv").iloc[:, 0]
        test_y = pd.read_csv(STAGE3 / "y_test.csv").iloc[:, 0]
        self.assertEqual(train_x.shape, (369, 34))
        self.assertEqual(test_x.shape, (92, 34))
        self.assertEqual(train_y.value_counts().to_dict(), {1: 257, 0: 112})
        self.assertEqual(test_y.value_counts().to_dict(), {1: 64, 0: 28})
        numeric = train_x.filter(regex="^num__")
        self.assertLess(float(numeric.mean().abs().max()), 0.01)
        self.assertTrue(((numeric.std(ddof=0) - 1).abs() < 0.02).all())
        forbidden = ("main_venue", "venue_group", "satisfaction", "meal_spend", "comment")
        self.assertFalse(any(term in column.lower() for column in train_x.columns for term in forbidden))


if __name__ == "__main__":
    unittest.main()
