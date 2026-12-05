"""Verification tests for Section 3 classification outputs."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE3 = (
    PROJECT_ROOT
    / "stages"
    / "stage_03_classification_model_evaluation"
    / "outputs"
    / "pilot_seeded_demo"
)


class Stage3ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(
            (STAGE3 / "classification_manifest.json").read_text(encoding="utf-8")
        )
        cls.tree_cv = pd.read_csv(STAGE3 / "classification_cv_decision_tree.csv")
        cls.knn_cv = pd.read_csv(STAGE3 / "classification_cv_knn.csv")
        cls.svm_cv = pd.read_csv(STAGE3 / "classification_cv_svm.csv")
        cls.comparison = pd.read_csv(STAGE3 / "classification_model_comparison.csv")
        cls.test_metrics = pd.read_csv(STAGE3 / "classification_test_metrics.csv").set_index("model")
        cls.importance = pd.read_csv(STAGE3 / "decision_tree_feature_importance.csv")
        cls.predictions = pd.read_csv(STAGE3 / "classification_test_predictions.csv")

    def test_protocol_and_data_boundary(self) -> None:
        self.assertTrue(self.manifest["synthetic"])
        self.assertFalse(self.manifest["real_data_used"])
        self.assertEqual(self.manifest["train_rows"], 369)
        self.assertEqual(self.manifest["test_rows"], 92)
        self.assertEqual(self.manifest["cv"]["n_splits"], 5)
        self.assertTrue(self.manifest["cv"]["shuffle"])
        self.assertTrue(self.manifest["preprocessing_fitted_inside_each_fold"])
        self.assertEqual(self.manifest["positive_class"], "Campus")

    def test_candidate_grids_and_selected_hyperparameters(self) -> None:
        self.assertEqual(len(self.tree_cv), 14)
        self.assertEqual(set(self.tree_cv["criterion"]), {"gini", "entropy"})
        self.assertEqual(set(self.tree_cv["max_depth"]), set(range(2, 9)))
        self.assertEqual(len(self.knn_cv), 14)
        self.assertEqual(set(self.knn_cv["k"]), {3, 5, 7, 9, 11, 15, 21})
        self.assertEqual(set(self.knn_cv["metric"]), {"euclidean", "manhattan"})
        self.assertEqual(self.manifest["selected_decision_tree"]["criterion"], "entropy")
        self.assertEqual(self.manifest["selected_decision_tree"]["max_depth"], 4)
        self.assertEqual(self.manifest["selected_knn"]["k"], 3)
        self.assertEqual(self.manifest["selected_knn"]["metric"], "euclidean")
        self.assertEqual(len(self.svm_cv), 12)
        self.assertEqual(set(self.svm_cv["kernel"]), {"linear", "rbf"})
        self.assertEqual(set(self.svm_cv["C"]), {0.1, 1.0, 10.0})
        self.assertEqual(set(self.svm_cv["gamma"].astype(str)), {"scale", "0.01", "0.1"})
        self.assertEqual(self.manifest["selected_svm"]["kernel"], "rbf")
        self.assertEqual(self.manifest["selected_svm"]["C"], 1.0)
        self.assertEqual(self.manifest["selected_svm"]["gamma"], "scale")
        self.assertEqual(set(self.comparison["model_family"]), {"decision_tree", "knn", "svm"})
        required_metrics = {
            "cv_accuracy_mean",
            "cv_precision_mean",
            "cv_sensitivity_mean",
            "cv_f1_mean",
            "cv_roc_auc_mean",
            "test_accuracy",
            "test_precision",
            "test_sensitivity",
            "test_f1",
            "test_roc_auc",
        }
        self.assertTrue(required_metrics.issubset(self.comparison.columns))

    def test_selected_models_beat_dummy_and_metrics_are_valid(self) -> None:
        for model in ("selected_decision_tree", "selected_knn", "selected_svm"):
            row = self.test_metrics.loc[model]
            self.assertGreater(row["accuracy"], self.test_metrics.loc["dummy_baseline", "accuracy"])
            self.assertGreater(
                row["sensitivity"],
                self.test_metrics.loc["dummy_baseline", "sensitivity"],
            )
            for metric in ("accuracy", "precision", "sensitivity", "f1_score", "roc_auc"):
                self.assertGreaterEqual(row[metric], 0.0)
                self.assertLessEqual(row[metric], 1.0)

    def test_test_predictions_are_unique_and_complete(self) -> None:
        counts = self.predictions.groupby("model").size().to_dict()
        self.assertEqual(
            counts,
            {
                "dummy_baseline": 92,
                "selected_decision_tree": 92,
                "selected_knn": 92,
                "selected_svm": 92,
            },
        )
        for _, group in self.predictions.groupby("model"):
            self.assertEqual(group["response_id"].nunique(), 92)
            self.assertTrue(group["predicted_label"].isin([0, 1]).all())
            score_type = group["score_type"].iloc[0]
            self.assertIn(score_type, {"probability", "decision_function"})
            if score_type == "probability":
                self.assertTrue(group["score_campus"].between(0, 1).all())

    def test_svm_preprocessing_is_fold_safe(self) -> None:
        self.assertEqual(
            self.manifest["preprocessing"]["svm"],
            "median imputation + min-max scaling + one-hot encoding",
        )
        self.assertTrue(self.manifest["preprocessing_fitted_inside_each_fold"])

    def test_feature_importance_sums_and_leakage_exclusions(self) -> None:
        self.assertAlmostEqual(float(self.importance["importance"].sum()), 1.0, places=8)
        forbidden = ("main_venue", "venue_group", "satisfaction", "meal_spend", "comment")
        self.assertFalse(
            any(term in feature.lower() for feature in self.importance["feature"] for term in forbidden)
        )


if __name__ == "__main__":
    unittest.main()
