"""Verification tests for Section 5 association-rule mining."""

from __future__ import annotations

import importlib.util
import json
from itertools import combinations
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE5 = PROJECT_ROOT / "stages" / "stage_05_association_rule_mining"
OUTPUTS = STAGE5 / "outputs" / "pilot_seeded_demo"
SCRIPT = STAGE5 / "scripts" / "run_association_rules.py"
INPUT = (
    PROJECT_ROOT
    / "stages"
    / "stage_01_data_quality_preprocessing"
    / "outputs"
    / "pilot_seeded_demo"
    / "SYNTHETIC_500_analysis_ready.csv"
)


def load_module():
    spec = importlib.util.spec_from_file_location("stage5_rules", SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Stage5AssociationRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module()
        cls.source = pd.read_csv(INPUT, encoding="utf-8-sig")
        cls.manifest = json.loads(
            (OUTPUTS / "association_manifest.json").read_text(encoding="utf-8")
        )
        cls.venue_rules = pd.read_csv(OUTPUTS / "association_rules.csv")
        cls.dining_rules = pd.read_csv(OUTPUTS / "dining_combination_rules.csv")
        cls.frequent = pd.read_csv(OUTPUTS / "frequent_itemsets.csv")
        cls.sensitivity = pd.read_csv(OUTPUTS / "threshold_sensitivity.csv")
        cls.summary = pd.read_csv(OUTPUTS / "rule_summary.csv")
        cls.report = (OUTPUTS / "stage5_association_report.md").read_text(encoding="utf-8")
        cls.outline = (OUTPUTS / "stage5_slide_outline.md").read_text(encoding="utf-8")
        cls.venue_transactions = cls.module.build_decision_transactions(cls.source)
        cls.dining_transactions = cls.module.build_dining_transactions(cls.source)
        cls.q10_transactions = cls.module.build_q10_transactions(cls.source)
        cls.q10_rules = pd.read_csv(OUTPUTS / "q10_food_to_venue_rules.csv")
        cls.q10_reverse_rules = pd.read_csv(OUTPUTS / "q10_venue_to_food_rules.csv")
        cls.q10_itemsets = pd.read_csv(OUTPUTS / "q10_food_venue_itemsets.csv")
        cls.q10_2itemsets = pd.read_csv(OUTPUTS / "q10_2itemsets.csv")
        cls.q10_3itemsets = pd.read_csv(OUTPUTS / "q10_3itemsets.csv")
        cls.q10_profiles = pd.read_csv(OUTPUTS / "q10_food_venue_profiles.csv")
        cls.q10_sensitivity = pd.read_csv(OUTPUTS / "q10_itemset_sensitivity.csv")
        cls.q10_exclusions = pd.read_csv(OUTPUTS / "q10_excluded_rows.csv")
        cls.q10_report = (OUTPUTS / "q10_food_venue_report.md").read_text(encoding="utf-8")

    def test_synthetic_boundary_and_one_basket_per_row(self) -> None:
        self.assertTrue(self.manifest["synthetic"])
        self.assertFalse(self.manifest["real_data_used"])
        self.assertEqual(self.manifest["source_rows"], 461)
        self.assertEqual(len(self.source), 461)
        self.assertEqual(
            self.manifest["transaction_counts"],
            {
                "decision_context_to_venue": 461,
                "meal_and_order_combination": 461,
                "q10_order_to_venue": 447,
            },
        )
        self.assertEqual(len(self.venue_transactions), 461)
        self.assertEqual(len(self.dining_transactions), 461)
        self.assertEqual(len(self.q10_transactions), 447)
        for transactions in (
            self.venue_transactions,
            self.dining_transactions,
            self.q10_transactions,
        ):
            self.assertTrue(transactions.map(lambda value: isinstance(value, frozenset)).all())

    def test_feature_policy_separates_context_and_dining_views(self) -> None:
        venue_items = set().union(*self.venue_transactions)
        dining_items = set().union(*self.dining_transactions)
        self.assertFalse(any(item.startswith("order=") for item in venue_items))
        self.assertFalse(any(item.startswith("satisfaction") for item in venue_items))
        self.assertFalse(any(item.startswith("spend") for item in venue_items))
        self.assertFalse(any(item.startswith("venue=") for item in dining_items))
        self.assertTrue(any(item.startswith("order=") for item in dining_items))
        self.assertTrue(any(item.startswith("meal=") for item in dining_items))
        self.assertEqual(
            {item for item in venue_items if item.startswith("venue=")},
            {"venue=Campus", "venue=Fu_Tai"},
        )
        self.assertEqual(
            {item for item in venue_items if item.startswith("company=")},
            {"company=alone", "company=small_group", "company=large_group"},
        )

    def test_apriori_matches_bruteforce_support(self) -> None:
        transactions = pd.Series(
            [
                frozenset({"a", "b", "c"}),
                frozenset({"a", "b"}),
                frozenset({"a", "c"}),
                frozenset({"b", "c"}),
                frozenset({"a", "b", "c"}),
                frozenset({"a"}),
            ]
        )
        frequent, min_count = self.module.mine_frequent_itemsets(
            transactions, min_support=0.5, max_itemset_size=3
        )
        self.assertEqual(min_count, 3)
        unique_items = sorted(set().union(*transactions))
        expected = {}
        for size in range(1, 4):
            for combo in combinations(unique_items, size):
                candidate = frozenset(combo)
                count = sum(candidate.issubset(basket) for basket in transactions)
                if count >= min_count:
                    expected[candidate] = count
        self.assertEqual(frequent, expected)

    def test_rule_metrics_follow_definitions(self) -> None:
        rules = self.venue_rules.copy()
        self.assertTrue(rules["support"].between(0, 1).all())
        self.assertTrue(rules["confidence"].between(0, 1).all())
        self.assertTrue((rules["lift"] > 0).all())
        self.assertTrue(rules["leverage"].notna().all())
        for row in rules.head(40).itertuples():
            self.assertAlmostEqual(
                row.support,
                row.support_count / 461,
                places=12,
            )
            self.assertAlmostEqual(
                row.confidence,
                row.support_count / row.antecedent_count,
                places=12,
            )
            self.assertAlmostEqual(
                row.lift,
                row.confidence / row.consequent_support,
                places=12,
            )
            self.assertAlmostEqual(
                row.leverage,
                row.support - row.antecedent_support * row.consequent_support,
                places=12,
            )

    def test_thresholds_and_consequent_baselines(self) -> None:
        selected_support = float(self.manifest["thresholds"]["min_support"])
        selected_confidence = float(self.manifest["thresholds"]["min_confidence"])
        selected_lift = float(self.manifest["thresholds"]["min_lift"])
        self.assertTrue(self.venue_rules["support"].ge(selected_support - 1e-12).all())
        self.assertTrue(self.venue_rules["confidence"].ge(selected_confidence - 1e-12).all())
        self.assertTrue(self.venue_rules["lift"].ge(selected_lift - 1e-12).all())
        self.assertTrue(self.venue_rules["consequent"].str.startswith("venue=").all())
        self.assertTrue(self.dining_rules["consequent"].str.startswith("order=").all())
        baselines = self.venue_rules.groupby("consequent")["consequent_support"].first().to_dict()
        self.assertAlmostEqual(baselines["venue=Campus"], 140 / 461, places=12)
        self.assertAlmostEqual(baselines["venue=Fu_Tai"], 321 / 461, places=12)
        self.assertEqual(
            self.manifest["consequent_baseline"],
            {
                "venue=Campus": 140 / 461,
                "venue=Fu_Tai": 321 / 461,
            },
        )

    def test_redundancy_flags_are_consistent(self) -> None:
        for frame in (self.venue_rules, self.dining_rules):
            self.assertIn("is_redundant", frame.columns)
            self.assertIn("simpler_rule", frame.columns)
            self.assertGreater(int((~frame["is_redundant"]).sum()), 0)
            for row in frame.loc[frame["is_redundant"]].itertuples():
                self.assertIsInstance(row.simpler_rule, str)
                self.assertIn("=>", row.simpler_rule)
        redundant = self.venue_rules.loc[self.venue_rules["is_redundant"]].iloc[0]
        simpler_antecedent, simpler_consequent = redundant.simpler_rule.split(" => ", 1)
        simpler = self.venue_rules.loc[
            self.venue_rules["antecedent"].eq(simpler_antecedent)
            & self.venue_rules["consequent"].eq(simpler_consequent)
        ]
        self.assertEqual(len(simpler), 1)
        simpler = simpler.iloc[0]
        self.assertGreaterEqual(simpler.support + 1e-12, redundant.support)
        self.assertGreaterEqual(simpler.confidence + 1e-12, redundant.confidence)
        self.assertGreaterEqual(simpler.lift + 1e-12, redundant.lift)

    def test_sensitivity_grid_and_selected_point(self) -> None:
        self.assertEqual(len(self.sensitivity), 12)
        self.assertEqual(set(self.sensitivity["min_support"]), {0.02, 0.03, 0.05, 0.10})
        self.assertEqual(set(self.sensitivity["min_confidence"]), {0.60, 0.70, 0.80})
        selected = self.sensitivity.loc[self.sensitivity["selected_threshold"]]
        self.assertEqual(len(selected), 1)
        row = selected.iloc[0]
        self.assertAlmostEqual(float(row["min_support"]), 0.03)
        self.assertAlmostEqual(float(row["min_confidence"]), 0.60)
        self.assertEqual(int(row["min_support_count"]), 14)
        self.assertEqual(int(row["nonredundant_rules"]), 279)
        self.assertTrue(
            (
                self.sensitivity.sort_values(["min_support", "min_confidence"])
                .groupby("min_support")["nonredundant_rules"]
                .apply(lambda values: values.is_monotonic_decreasing)
            ).all()
        )

    def test_frequent_itemsets_and_summary_are_complete(self) -> None:
        self.assertEqual(
            set(self.frequent["view"]),
            {
                "decision_context_to_venue",
                "meal_and_order_combination",
                "q10_order_to_venue",
            },
        )
        self.assertTrue((self.frequent["support_count"] >= 14).all())
        n_by_view = {
            "decision_context_to_venue": 461,
            "meal_and_order_combination": 461,
            "q10_order_to_venue": 447,
        }
        for row in self.frequent.sample(100, random_state=7).itertuples():
            self.assertAlmostEqual(
                float(row.support), row.support_count / n_by_view[row.view], places=12
            )
        self.assertGreaterEqual(len(self.summary), 11)
        self.assertEqual(
            set(self.summary["consequent"]),
            {"venue=Campus", "venue=Fu_Tai"}
            | {
                "order=cold_drink",
                "order=dim_sum",
                "order=free_or_hot_drink",
                "order=light_food",
                "order=noodles",
                "order=rice_plate",
                "order=side_dish",
                "order=two_or_three_dishes",
                "order=western_fast_food",
            },
        )

    def test_q10_itemsets_are_food_plus_venue(self) -> None:
        self.assertEqual(len(self.q10_transactions), 447)
        for transaction in self.q10_transactions:
            venues = {item for item in transaction if item.startswith("venue=")}
            foods = {item for item in transaction if item.startswith("order=")}
            self.assertIn(venues, ({"venue=Campus"}, {"venue=Fu_Tai"}))
            self.assertGreaterEqual(len(foods), 1)
            self.assertEqual(
                set(transaction),
                venues | foods,
            )

        two = self.q10_2itemsets
        three = self.q10_3itemsets
        self.assertTrue(two["itemset_size"].eq(2).all())
        self.assertTrue(three["itemset_size"].eq(3).all())
        self.assertTrue(two["food_count"].eq(1).all())
        self.assertTrue(three["food_count"].eq(2).all())
        self.assertTrue(two["venue"].isin({"Campus", "Fu_Tai"}).all())
        self.assertTrue(three["venue"].isin({"Campus", "Fu_Tai"}).all())
        self.assertTrue(two["itemset"].str.count("venue=").eq(1).all())
        self.assertTrue(three["itemset"].str.count("venue=").eq(1).all())
        self.assertTrue(two["itemset"].str.count("order=").eq(1).all())
        self.assertTrue(three["itemset"].str.count("order=").eq(2).all())

    def test_q10_food_to_venue_metrics_and_direction(self) -> None:
        rules = self.q10_rules
        self.assertEqual(len(rules), 22)
        self.assertTrue(rules["view"].eq("q10_order_to_venue").all())
        self.assertTrue(rules["consequent"].str.startswith("venue=").all())
        self.assertTrue(rules["antecedent"].str.contains("order=").all())
        self.assertEqual(set(rules["itemset_size"]), {2, 3})
        for row in rules.itertuples():
            self.assertAlmostEqual(row.support, row.support_count / 447, places=12)
            self.assertAlmostEqual(
                row.confidence, row.support_count / row.antecedent_count, places=12
            )
            self.assertAlmostEqual(
                row.lift, row.confidence / row.consequent_support, places=12
            )
            self.assertAlmostEqual(
                row.leverage,
                row.support - row.antecedent_support * row.consequent_support,
                places=12,
            )

    def test_q10_reverse_rules_keep_the_opposite_direction(self) -> None:
        rules = self.q10_reverse_rules
        self.assertGreater(len(rules), 0)
        self.assertTrue(rules["antecedent"].str.startswith("venue=").all())
        self.assertTrue(rules["consequent"].str.startswith("order=").all())
        self.assertTrue(rules["view"].eq("q10_venue_to_order").all())

    def test_q10_incremental_lift_is_correct(self) -> None:
        singles = self.q10_profiles.set_index(["venue", "food_item"])["lift"]
        for row in self.q10_rules.loc[self.q10_rules["food_count"].eq(2)].itertuples():
            candidates = [
                singles[(row.venue, food)]
                for food in str(row.food_items).split(" + ")
                if (row.venue, food) in singles.index
            ]
            self.assertGreater(len(candidates), 0)
            expected_best = max(candidates)
            self.assertAlmostEqual(
                row.best_single_food_lift, expected_best, places=12
            )
            self.assertAlmostEqual(
                row.incremental_lift,
                row.lift - expected_best,
                places=12,
            )
            if row.incremental_lift > 0.01:
                self.assertEqual(row.incremental_status, "positive")
                self.assertTrue(row.pair_adds_information)
            elif row.incremental_lift < -0.01:
                self.assertEqual(row.incremental_status, "negative")
                self.assertFalse(row.pair_adds_information)
            else:
                self.assertEqual(row.incremental_status, "flat")

    def test_q10_heatmap_profiles_cover_every_food_venue_cell(self) -> None:
        self.assertEqual(len(self.q10_profiles), len(self.module.ORDER_COLUMNS) * 2)
        self.assertEqual(
            set(zip(self.q10_profiles["food_item"], self.q10_profiles["venue"])),
            {
                (food, venue)
                for food in self.module.ORDER_COLUMNS.values()
                for venue in ("Campus", "Fu_Tai")
            },
        )
        self.assertTrue(self.q10_profiles["within_venue_share"].between(0, 1).all())
        self.assertTrue(self.q10_profiles["lift"].notna().all())

    def test_q10_invalid_item_counts_are_excluded(self) -> None:
        self.assertEqual(len(self.q10_exclusions), 14)
        self.assertTrue(
            (~self.q10_exclusions["q10_item_count"].between(2, 4)).all()
        )
        self.assertEqual(
            self.q10_exclusions["exclusion_reason"].nunique(), 1
        )
        self.assertEqual(
            self.manifest["q10_data_boundary"]["valid_transactions"], 447
        )
        self.assertEqual(
            self.manifest["q10_data_boundary"]["excluded_transactions"], 14
        )

    def test_q10_threshold_sensitivity_is_monotone(self) -> None:
        self.assertEqual(len(self.q10_sensitivity), 9)
        self.assertEqual(set(self.q10_sensitivity["min_support"]), {0.03, 0.05, 0.10})
        self.assertEqual(
            set(self.q10_sensitivity["min_confidence"]), {0.60, 0.70, 0.80}
        )
        selected = self.q10_sensitivity.loc[
            self.q10_sensitivity["selected_threshold"]
        ]
        self.assertEqual(len(selected), 1)
        self.assertEqual(int(selected.iloc[0]["nonredundant_rules"]), 17)
        for column in ("nonredundant_rules", "positive_increment_pairs"):
            grouped = (
                self.q10_sensitivity.sort_values(["min_support", "min_confidence"])
                .groupby("min_support")[column]
                .apply(lambda values: values.is_monotonic_decreasing)
            )
            self.assertTrue(grouped.all(), column)

    def test_required_outputs_and_claim_boundaries(self) -> None:
        expected = (
            "frequent_itemsets.csv",
            "transaction_item_support.csv",
            "association_rules.csv",
            "dining_combination_rules.csv",
            "association_rules_all_views.csv",
            "rule_summary.csv",
            "threshold_sensitivity.csv",
            "venue_rule_lift.png",
            "association_support_confidence.png",
            "threshold_sensitivity.png",
            "dining_combination_rules.png",
            "stage5_dashboard.png",
            "stage5_slide_outline.md",
            "association_manifest.json",
            "q10_food_to_venue_rules.csv",
            "q10_venue_to_food_rules.csv",
            "q10_food_venue_itemsets.csv",
            "q10_2itemsets.csv",
            "q10_3itemsets.csv",
            "q10_food_venue_profiles.csv",
            "q10_itemset_sensitivity.csv",
            "q10_food_to_venue_lift.png",
            "q10_incremental_lift.png",
            "q10_food_venue_heatmap.png",
            "q10_threshold_sensitivity.png",
            "q10_food_venue_report.md",
            "q10_excluded_rows.csv",
        )
        for filename in expected:
            path = OUTPUTS / filename
            self.assertTrue(path.exists(), filename)
            minimum = 10_000 if path.suffix == ".png" else 100
            self.assertGreater(path.stat().st_size, minimum, filename)
        required_phrases = (
            "Synthetic demonstration only",
            "not causal",
            "Support 0.03",
            "Order items are post-outcome dining information",
            "Campus **30.4%**",
            "Fu Tai **69.6%**",
            "is_redundant",
        )
        for phrase in required_phrases:
            self.assertIn(phrase, self.report)
        for phrase in (
            "Synthetic demonstration only",
            "Dining view includes meal and order items only; venue is excluded",
            "Lift > 1 means positive sample co-occurrence, not causation",
        ):
            self.assertIn(phrase, self.outline)
        for phrase in (
            "Text and figures only",
            "one food/drink + venue",
            "two foods/drinks + venue",
            "incremental lift",
            "not causal evidence",
        ):
            haystack = self.q10_report.lower() if phrase in {"one food/drink + venue", "two foods/drinks + venue", "incremental lift"} else self.q10_report
            self.assertIn(phrase, haystack)


if __name__ == "__main__":
    unittest.main()
