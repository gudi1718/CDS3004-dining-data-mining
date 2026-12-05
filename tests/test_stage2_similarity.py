"""Verification tests for the Stage 2 mixed-profile similarity analysis."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE2 = (
    PROJECT_ROOT
    / "stages"
    / "stage_02_similarity_distance"
    / "outputs"
    / "pilot_seeded_demo"
)


class Stage2SimilarityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(
            (STAGE2 / "run_manifest.json").read_text(encoding="utf-8")
        )
        cls.metrics = pd.read_csv(STAGE2 / "label_separation_metrics.csv")
        cls.features = pd.read_csv(STAGE2 / "feature_specification.csv")
        cls.neighbors = pd.read_csv(STAGE2 / "nearest_neighbors_top10.csv")
        cls.responses = pd.read_csv(STAGE2 / "response_level_similarity.csv")
        cls.matrices = np.load(
            STAGE2 / "gower_distance_matrices.npz", allow_pickle=False
        )
        cls.worked = json.loads(
            (STAGE2 / "worked_pair_summary.json").read_text(encoding="utf-8")
        )
        cls.contributions = pd.read_csv(
            STAGE2 / "worked_pair_feature_contributions.csv"
        )
        cls.standardization = pd.read_csv(
            STAGE2 / "raw_vs_standardized_distance.csv"
        )
        cls.scaling_neighbors = pd.read_csv(
            STAGE2 / "numeric_scaling_nearest_neighbors.csv"
        )

    def test_input_and_matrix_integrity(self) -> None:
        self.assertTrue(self.manifest["synthetic"])
        self.assertFalse(self.manifest["real_data_used"])
        self.assertFalse(self.manifest["outcome_used_in_distance"])
        self.assertEqual(self.manifest["source_cleaned_rows"], 461)
        self.assertEqual(set(self.manifest["scenarios"]), set(self.metrics["weighting"]))

        for name in self.manifest["scenarios"]:
            matrix = self.matrices[name]
            self.assertEqual(matrix.shape, (461, 461))
            self.assertEqual(float(np.max(np.abs(matrix - matrix.T))), 0.0)
            self.assertEqual(float(np.max(np.abs(np.diag(matrix)))), 0.0)
            self.assertGreaterEqual(float(matrix.min()), 0.0)
            self.assertLessEqual(float(matrix.max()), 1.0)

    def test_feature_policy_excludes_outcome_and_leakage(self) -> None:
        self.assertEqual(len(self.features), 26)
        forbidden = ("main_venue", "venue_group", "satisfaction", "meal_spend", "comment")
        self.assertFalse(
            any(term in feature.lower() for feature in self.features["feature"] for term in forbidden)
        )
        crowd = self.features.loc[
            self.features["feature"].eq("crowd_transfer_score")
        ].iloc[0]
        self.assertTrue(bool(crowd["included_primary"]))
        self.assertFalse(bool(crowd["included_without_crowd_transfer"]))

    def test_course_required_worked_pair_and_scaling(self) -> None:
        self.assertEqual(self.worked["query_response_id"], "R001")
        self.assertEqual(self.worked["nearest_neighbor_response_id"], "R014")
        self.assertEqual(self.worked["query_row_position_one_based"], 1)
        self.assertEqual(self.worked["nearest_neighbor_row_position_one_based"], 13)
        self.assertTrue(self.worked["same_venue_group"])
        self.assertAlmostEqual(self.worked["gower_distance"], 0.0147220296, places=9)
        self.assertAlmostEqual(
            self.worked["raw_euclidean_numeric_distance"], 5.0990195136, places=9
        )
        self.assertAlmostEqual(
            self.worked["standardized_euclidean_numeric_distance"], 1.1782881905, places=9
        )
        self.assertEqual(len(self.contributions), 26)
        self.assertAlmostEqual(
            float(self.contributions["normalized_contribution"].sum()),
            self.worked["gower_distance"],
            places=9,
        )
        self.assertEqual(len(self.standardization), 9)

    def test_scaling_changes_nearest_neighbour(self) -> None:
        indexed = self.scaling_neighbors.set_index(["scaling", "metric"])
        self.assertEqual(indexed.loc[("raw", "euclidean"), "nearest_response_id"], "R390")
        self.assertEqual(indexed.loc[("raw", "manhattan"), "nearest_response_id"], "R390")
        self.assertEqual(
            indexed.loc[("standardized", "euclidean"), "nearest_response_id"], "R135"
        )
        self.assertEqual(
            indexed.loc[("standardized", "manhattan"), "nearest_response_id"], "R135"
        )
        self.assertTrue(
            bool(indexed.loc[("standardized", "euclidean"), "changed_from_raw_euclidean"])
        )

    def test_sensitivity_outputs_and_descriptive_metrics(self) -> None:
        self.assertEqual(len(self.responses), 461 * 3)
        self.assertEqual(len(self.neighbors), 461 * 10 * 3)
        primary = self.metrics.set_index("weighting").loc["primary"]
        ablation = self.metrics.set_index("weighting").loc["without_crowd_transfer"]
        self.assertAlmostEqual(float(primary["knn10_same_group_rate"]), 0.9989154013, places=8)
        self.assertAlmostEqual(float(ablation["knn10_same_group_rate"]), 0.9989154013, places=8)
        self.assertGreater(float(primary["between_minus_within"]), 0.0)
        self.assertGreater(float(ablation["between_minus_within"]), 0.0)


if __name__ == "__main__":
    unittest.main()
