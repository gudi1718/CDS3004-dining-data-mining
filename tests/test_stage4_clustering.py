"""Verification tests for Section 4 clustering outputs."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE4 = (
    PROJECT_ROOT
    / "stages"
    / "stage_04_clustering"
    / "outputs"
    / "pilot_seeded_demo"
)


class Stage4ClusteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(
            (STAGE4 / "clustering_manifest.json").read_text(encoding="utf-8")
        )
        cls.features = pd.read_csv(STAGE4 / "clustering_feature_specification.csv")
        cls.kmeans = pd.read_csv(STAGE4 / "kmeans_model_selection.csv")
        cls.linkage = pd.read_csv(STAGE4 / "hierarchical_linkage_comparison.csv")
        cls.dbscan = pd.read_csv(STAGE4 / "dbscan_parameter_grid.csv")
        cls.methods = pd.read_csv(STAGE4 / "cluster_method_comparison.csv").set_index("method")
        cls.assignments = pd.read_csv(STAGE4 / "cluster_assignments.csv")
        cls.profiles = pd.read_csv(STAGE4 / "cluster_profiles.csv")
        cls.venue = pd.read_csv(STAGE4 / "cluster_venue_association.csv", index_col=0)
        cls.agreement = pd.read_csv(STAGE4 / "cluster_method_agreement.csv")
        cls.slide_outline = (STAGE4 / "stage4_slide_outline.md").read_text(encoding="utf-8")

    def test_data_boundary_and_outcome_are_posthoc_only(self) -> None:
        self.assertTrue(self.manifest["synthetic"])
        self.assertFalse(self.manifest["real_data_used"])
        self.assertEqual(self.manifest["source_rows"], 461)
        self.assertFalse(self.manifest["outcome_used_in_clustering"])
        self.assertTrue(self.manifest["outcome_used_only_posthoc"])
        self.assertEqual(len(self.assignments), 461)
        self.assertEqual(self.assignments["response_id"].nunique(), 461)

    def test_features_exclude_outcome_proxies_and_consequences(self) -> None:
        self.assertEqual(len(self.features), 10)
        forbidden = (
            "main_venue",
            "venue_group",
            "satisfaction",
            "meal_spend",
            "comment",
            "order_",
            "year_of_study",
            "residence",
        )
        self.assertFalse(
            any(
                term in feature.lower()
                for feature in self.features["feature"]
                for term in forbidden
            )
        )
        self.assertIn("weekly_budget_hkd", set(self.features["feature"]))
        self.assertIn("dining_company", set(self.features["feature"]))

    def test_all_three_methods_and_course_gates_are_present(self) -> None:
        self.assertEqual(set(self.methods.index), {"K-Means", "Ward", "DBSCAN"})
        self.assertEqual(set(self.kmeans["k"]), set(range(2, 9)))
        self.assertEqual(set(self.linkage["linkage"]), {"single", "complete", "average", "ward"})
        self.assertGreaterEqual(len(self.dbscan), 20)
        self.assertEqual(self.manifest["selected_method"], "K-Means")
        self.assertEqual(self.manifest["selected_k"], 3)
        self.assertEqual(self.manifest["ward_selected_k"], 3)
        self.assertEqual(int(self.methods.loc["DBSCAN", "n_clusters"]), 3)
        self.assertEqual(int(self.methods.loc["DBSCAN", "noise_rows"]), 12)

    def test_cross_method_agreement_is_quantified(self) -> None:
        self.assertEqual(len(self.agreement), 3)
        pairs = set(zip(self.agreement["method_a"], self.agreement["method_b"]))
        self.assertEqual(
            pairs,
            {("K-Means", "Ward"), ("K-Means", "DBSCAN"), ("Ward", "DBSCAN")},
        )
        for column in ("adjusted_rand_index", "normalized_mutual_info"):
            self.assertTrue(self.agreement[column].between(0.0, 1.0).all(), column)
        km_ward = self.agreement.loc[
            self.agreement["method_a"].eq("K-Means")
            & self.agreement["method_b"].eq("Ward"),
            "adjusted_rand_index",
        ].iloc[0]
        self.assertGreater(float(km_ward), 0.90)
        self.assertEqual(len(self.manifest["method_agreement"]), 3)

    def test_stability_and_internal_metrics_are_valid(self) -> None:
        for method, row in self.methods.iterrows():
            self.assertGreaterEqual(row["silhouette"], 0.0)
            self.assertLessEqual(row["silhouette"], 1.0)
            self.assertGreaterEqual(row["stability_mean_ari"], 0.0)
            self.assertLessEqual(row["stability_mean_ari"], 1.0)
            self.assertGreaterEqual(row["stability_min_ari"], 0.0)
            self.assertGreaterEqual(row["davies_bouldin"], 0.0)
        self.assertGreater(
            self.methods.loc["K-Means", "stability_mean_ari"],
            self.methods.loc["Ward", "stability_mean_ari"],
        )
        self.assertGreater(
            self.methods.loc["K-Means", "stability_mean_ari"],
            self.methods.loc["DBSCAN", "stability_mean_ari"],
        )

    def test_cluster_profiles_cover_every_row_exactly_once(self) -> None:
        counts = self.assignments["kmeans_cluster"].value_counts().sort_index().to_dict()
        self.assertEqual(counts, {0: 80, 1: 349, 2: 32})
        self.assertEqual(int(self.profiles["n"].sum()), 461)
        self.assertAlmostEqual(float(self.profiles["share"].sum()), 1.0, places=10)
        self.assertEqual(len(self.profiles), 3)
        self.assertEqual(self.assignments["kmeans_profile"].nunique(), 3)
        self.assertEqual(len(self.assignments), self.assignments["response_id"].nunique())

    def test_posthoc_venue_table_is_descriptive_and_complete(self) -> None:
        self.assertEqual(self.venue.shape[0], 3)
        self.assertEqual(self.venue.shape[1], 5)
        shares = self.venue.sum(axis=1)
        for value in shares:
            self.assertAlmostEqual(float(value), 1.0, places=10)
        self.assertNotIn("main_venue_group", set(self.features["feature"]))
        self.assertEqual(
            set(self.venue.index),
            set(self.assignments["kmeans_profile"].unique()),
        )

    def test_required_figures_exist(self) -> None:
        expected = (
            "kmeans_model_selection.png",
            "ward_dendrogram.png",
            "dbscan_k_distance.png",
            "cluster_method_comparison.png",
            "cluster_pca_comparison.png",
            "cluster_profile_heatmap.png",
            "cluster_venue_association.png",
            "cluster_method_agreement.png",
            "stage4_dashboard.png",
        )
        for filename in expected:
            path = STAGE4 / filename
            self.assertTrue(path.exists(), filename)
            self.assertGreater(path.stat().st_size, 10_000, filename)

    def test_slide_outline_has_caveats_and_required_evidence(self) -> None:
        required = (
            "Synthetic demonstration only",
            "Silhouette peaks at k=3",
            "K-Means vs Ward ARI",
            "Dining-company composition",
            "post-hoc",
            "No held-out test applies",
        )
        for phrase in required:
            self.assertIn(phrase, self.slide_outline)


if __name__ == "__main__":
    unittest.main()
