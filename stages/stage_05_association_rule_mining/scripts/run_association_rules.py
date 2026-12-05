"""Stage 5: descriptive association-rule mining with a transparent Apriori workflow.

Three transaction views are mined from the pilot-seeded synthetic survey data:

1. Decision context -> reported venue group. Only antecedent-side context items are used;
   order items, satisfaction, spend, comments, identifiers, and timestamps are excluded.
2. Meal period + ordered items -> ordered item. This is a descriptive dining-basket view and
   does not include venue.
3. Q10 food/drink items + venue. One-food-plus-venue forms 2-itemsets; two-foods-plus-venue
   forms 3-itemsets. This directly connects Q10 multi-select answers to venue.

The results are method-demonstration evidence only. They are not causal findings or evidence
about Lingnan students.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
from typing import Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from q10_reporting import write_q10_report

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "stages"
    / "stage_01_data_quality_preprocessing"
    / "outputs"
    / "pilot_seeded_demo"
    / "SYNTHETIC_500_analysis_ready.csv"
)
DEFAULT_OUTPUT_DIR = STAGE_ROOT / "outputs" / "pilot_seeded_demo"

SEED = 5005
VIEW_VENUE = "decision_context_to_venue"
VIEW_DINING = "meal_and_order_combination"
VIEW_Q10 = "q10_order_to_venue"
VIEW_Q10_REVERSE = "q10_venue_to_order"
SENSITIVITY_SUPPORTS = (0.02, 0.03, 0.05, 0.10)
SENSITIVITY_CONFIDENCES = (0.60, 0.70, 0.80)
Q10_SENSITIVITY_SUPPORTS = (0.03, 0.05, 0.10)
Q10_SENSITIVITY_CONFIDENCES = (0.60, 0.70, 0.80)

IMPORTANCE_COLUMNS = {
    "importance_price": "price",
    "importance_taste": "taste",
    "importance_convenience": "convenience",
    "importance_speed": "speed",
    "importance_variety": "variety",
    "importance_ambience": "ambience",
}
MEAL_COLUMNS = {
    "meal_breakfast": "breakfast",
    "meal_lunch_peak": "lunch_peak",
    "meal_afternoon_tea": "afternoon_tea",
    "meal_dinner": "dinner",
    "meal_late_night": "late_night",
}
ORDER_COLUMNS = {
    "order_rice_plate": "rice_plate",
    "order_two_or_three_dishes": "two_or_three_dishes",
    "order_noodles": "noodles",
    "order_western_fast_food": "western_fast_food",
    "order_dim_sum": "dim_sum",
    "order_light_food": "light_food",
    "order_side_dish": "side_dish",
    "order_cold_drink": "cold_drink",
    "order_free_or_hot_drink": "free_or_hot_drink",
}
Q10_LABELS_EN = {
    "rice_plate": "Rice plate",
    "two_or_three_dishes": "2/3 dishes",
    "noodles": "Noodles",
    "western_fast_food": "Western fast food",
    "dim_sum": "Dim sum",
    "light_food": "Light food",
    "side_dish": "Side dish",
    "cold_drink": "Cold drink",
    "free_or_hot_drink": "Free/hot drink",
}

DECISION_REQUIRED_COLUMNS = {
    "year_of_study",
    "residence",
    "weekly_budget_hkd",
    "dining_company",
    "walk_queue_score",
    "crowd_transfer_score",
    "venue_group",
    *IMPORTANCE_COLUMNS,
    *MEAL_COLUMNS,
}
DINING_REQUIRED_COLUMNS = {*MEAL_COLUMNS, *ORDER_COLUMNS}
Q10_REQUIRED_COLUMNS = {"venue_group", "q10_item_count", *ORDER_COLUMNS}


def stable_text(value: object) -> str:
    """Normalize category text without depending on exact punctuation."""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    return re.sub(r"\s+", " ", text)


def slug_text(value: object) -> str:
    text = stable_text(value).lower().replace("–", "-").replace("—", "-")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "unknown"


def normalize_company(value: object) -> str:
    text = stable_text(value)
    if text.startswith("自己") or "alone" in text.lower():
        return "alone"
    if re.match(r"^2\s*[-–—]\s*3\b", text) or "small_group" in text.lower():
        return "small_group"
    if text.startswith("4") or "4 人" in text or "large_group" in text.lower():
        return "large_group"
    return f"other_{slug_text(text)}"


def normalize_year(value: object) -> str:
    text = stable_text(value)
    match = re.search(r"(\d+)", text)
    if not match:
        return f"other_{slug_text(text)}"
    year = int(match.group(1))
    return str(year) if year < 4 else "4_plus"


def normalize_residence(value: object) -> str:
    text = stable_text(value)
    if "校內" in text:
        return "on_campus"
    if "校外" in text:
        return "off_campus_rental"
    if "走讀" in text or "跨區" in text:
        return "commuter"
    return f"other_{slug_text(text)}"


def normalize_venue(value: object) -> str:
    text = stable_text(value)
    if text.lower() == "fu tai":
        return "Fu_Tai"
    if text.lower() == "campus":
        return "Campus"
    return slug_text(text)


def bool_value(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return stable_text(value).lower() in {"true", "1", "yes", "y"}


def numeric_value(value: object) -> float | None:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(number) else float(number)


def importance_tier(value: object) -> str | None:
    number = numeric_value(value)
    if number is None:
        return None
    return "high" if number >= 4 else "low_mid"


def budget_band_series(frame: pd.DataFrame) -> pd.Series:
    budget = pd.to_numeric(frame["weekly_budget_hkd"], errors="coerce")
    if budget.notna().sum() < 3:
        return pd.Series(index=frame.index, dtype=object)
    bands = pd.qcut(
        budget.dropna(),
        q=3,
        labels=["low_budget", "medium_budget", "high_budget"],
        duplicates="drop",
    )
    return bands.astype(str).reindex(frame.index)


def itemset_text(itemset: frozenset[str]) -> str:
    return " + ".join(sorted(itemset))


def build_decision_transactions(frame: pd.DataFrame) -> pd.Series:
    """Build one pre-outcome/context basket per respondent, plus the venue outcome."""
    missing = sorted(DECISION_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing decision-context columns: {missing}")

    budget_bands = budget_band_series(frame)
    transactions: list[frozenset[str]] = []
    for index, row in frame.iterrows():
        venue = normalize_venue(row["venue_group"])
        if venue not in {"Campus", "Fu_Tai"}:
            raise ValueError(f"Unexpected venue_group value at row {index}: {row['venue_group']!r}")
        items: set[str] = {
            f"venue={venue}",
            f"company={normalize_company(row['dining_company'])}",
            f"year={normalize_year(row['year_of_study'])}",
            f"residence={normalize_residence(row['residence'])}",
        }
        if pd.notna(budget_bands.loc[index]):
            items.add(f"budget={budget_bands.loc[index]}")
        walk = numeric_value(row["walk_queue_score"])
        if walk is not None:
            items.add(f"walk_tolerance={int(walk)}")
        crowd = numeric_value(row["crowd_transfer_score"])
        if crowd is not None:
            items.add(f"crowd_transfer={int(crowd)}")
        for column, label in IMPORTANCE_COLUMNS.items():
            tier = importance_tier(row[column])
            if tier is not None:
                items.add(f"importance_{label}={tier}")
        for column, label in MEAL_COLUMNS.items():
            if bool_value(row[column]):
                items.add(f"meal={label}")
        transactions.append(frozenset(items))
    return pd.Series(transactions, index=frame.index, name="items")


def build_dining_transactions(frame: pd.DataFrame) -> pd.Series:
    """Build a venue-free meal-period and ordered-item transaction per respondent."""
    missing = sorted(DINING_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing dining-basket columns: {missing}")

    transactions: list[frozenset[str]] = []
    for _, row in frame.iterrows():
        items: set[str] = set()
        for column, label in MEAL_COLUMNS.items():
            if bool_value(row[column]):
                items.add(f"meal={label}")
        for column, label in ORDER_COLUMNS.items():
            if bool_value(row[column]):
                items.add(f"order={label}")
        transactions.append(frozenset(items))
    return pd.Series(transactions, name="items")


def build_q10_transactions(frame: pd.DataFrame) -> pd.Series:
    """Build Q10 transactions for valid 2-4 item answers plus one venue item."""
    missing = sorted(Q10_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing Q10 venue-screening columns: {missing}")

    item_count = pd.to_numeric(frame["q10_item_count"], errors="coerce")
    valid = item_count.between(2, 4)

    transactions: list[frozenset[str]] = []
    for index, row in frame.loc[valid].iterrows():
        venue = normalize_venue(row["venue_group"])
        if venue not in {"Campus", "Fu_Tai"}:
            raise ValueError(f"Unexpected venue_group value at row {index}: {row['venue_group']!r}")
        selected = {
            f"order={label}"
            for column, label in ORDER_COLUMNS.items()
            if bool_value(row[column])
        }
        if len(selected) != int(item_count.loc[index]):
            raise ValueError(
                f"Q10 count mismatch at row {index}: count={int(item_count.loc[index])}, "
                f"selected={len(selected)}"
            )
        transactions.append(frozenset({f"venue={venue}", *selected}))
    return pd.Series(transactions, index=frame.index[valid], name="items")


def q10_exclusion_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return Q10 rows excluded from the 2-4 item analysis."""
    required = {"response_id", "q10_item_count", "order_items", "venue_group"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing Q10 exclusion columns: {missing}")
    item_count = pd.to_numeric(frame["q10_item_count"], errors="coerce")
    excluded = frame.loc[~item_count.between(2, 4), list(required)].copy()
    excluded["exclusion_reason"] = "Q10 item count is outside the required 2-4 range"
    return excluded.sort_values(["q10_item_count", "response_id"]).reset_index(drop=True)

def mine_frequent_itemsets(
    transactions: pd.Series,
    *,
    min_support: float,
    max_itemset_size: int,
) -> tuple[dict[frozenset[str], int], int]:
    """Mine frequent itemsets with Apriori level-wise candidate pruning."""
    row_items = [frozenset(items) for items in transactions]
    n_rows = len(row_items)
    if n_rows == 0:
        raise ValueError("Association-rule mining requires at least one transaction")
    if not 0 < min_support <= 1:
        raise ValueError("min_support must be in (0, 1]")
    if max_itemset_size < 2:
        raise ValueError("max_itemset_size must be at least 2")

    min_count = max(1, math.ceil(min_support * n_rows - 1e-12))
    unique_items = sorted(set().union(*row_items))
    previous_counts: dict[frozenset[str], int] = {}
    all_frequent: dict[frozenset[str], int] = {}

    for item in unique_items:
        itemset = frozenset((item,))
        count = sum(item in basket for basket in row_items)
        if count >= min_count:
            previous_counts[itemset] = count
    all_frequent.update(previous_counts)

    for size in range(2, max_itemset_size + 1):
        previous_keys = set(previous_counts)
        previous_sorted = sorted(previous_counts, key=lambda value: tuple(sorted(value)))
        candidates: set[frozenset[str]] = set()
        for left, right in combinations(previous_sorted, 2):
            left_tuple = tuple(sorted(left))
            right_tuple = tuple(sorted(right))
            if left_tuple[:-1] != right_tuple[:-1]:
                continue
            candidate_tuple = left_tuple + (right_tuple[-1],)
            candidate = frozenset(candidate_tuple)
            if len(candidate) != size:
                continue
            if all(
                frozenset(candidate_tuple[:position] + candidate_tuple[position + 1 :])
                in previous_keys
                for position in range(size)
            ):
                candidates.add(candidate)

        current_counts: dict[frozenset[str], int] = {}
        for candidate in sorted(candidates, key=lambda value: tuple(sorted(value))):
            count = sum(candidate.issubset(basket) for basket in row_items)
            if count >= min_count:
                current_counts[candidate] = count
        if not current_counts:
            break
        all_frequent.update(current_counts)
        previous_counts = current_counts

    return all_frequent, min_count


def frequent_itemsets_frame(
    support_counts: dict[frozenset[str], int],
    *,
    n_rows: int,
    view: str,
) -> pd.DataFrame:
    records = [
        {
            "view": view,
            "itemset": itemset_text(itemset),
            "item_count": len(itemset),
            "support_count": count,
            "support": count / n_rows,
        }
        for itemset, count in support_counts.items()
    ]
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    return frame.sort_values(
        ["support", "item_count", "itemset"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def extract_rules(
    support_counts: dict[frozenset[str], int],
    *,
    n_rows: int,
    consequent_predicate: Callable[[str], bool],
) -> pd.DataFrame:
    """Generate single-consequent rules from frequent itemsets."""
    records: list[dict[str, object]] = []
    for itemset, union_count in support_counts.items():
        if len(itemset) < 2:
            continue
        for consequent_item in sorted(itemset):
            if not consequent_predicate(consequent_item):
                continue
            antecedent = itemset - {consequent_item}
            consequent = frozenset((consequent_item,))
            antecedent_count = support_counts.get(antecedent)
            consequent_count = support_counts.get(consequent)
            if not antecedent_count or not consequent_count:
                continue
            antecedent_support = antecedent_count / n_rows
            consequent_support = consequent_count / n_rows
            support = union_count / n_rows
            confidence = union_count / antecedent_count
            lift = confidence / consequent_support
            leverage = support - antecedent_support * consequent_support
            conviction = (
                (1 - consequent_support) / (1 - confidence)
                if confidence < 1
                else math.inf
            )
            union_support = antecedent_support + consequent_support - support
            jaccard = support / union_support if union_support else 0.0
            records.append(
                {
                    "antecedent": itemset_text(antecedent),
                    "consequent": consequent_item,
                    "antecedent_item_count": len(antecedent),
                    "antecedent_count": antecedent_count,
                    "consequent_count": consequent_count,
                    "support_count": union_count,
                    "support": support,
                    "antecedent_support": antecedent_support,
                    "consequent_support": consequent_support,
                    "confidence": confidence,
                    "lift": lift,
                    "leverage": leverage,
                    "conviction": conviction,
                    "jaccard": jaccard,
                    "rule": f"{itemset_text(antecedent)} => {consequent_item}",
                }
            )
    return pd.DataFrame(records)


def sort_rules(rules: pd.DataFrame) -> pd.DataFrame:
    if rules.empty:
        return rules.copy()
    return rules.sort_values(
        ["lift", "confidence", "support", "antecedent_item_count", "antecedent"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)


def filter_rules(
    rules: pd.DataFrame,
    *,
    min_support: float,
    min_confidence: float,
    min_lift: float,
) -> pd.DataFrame:
    if rules.empty:
        return rules.copy()
    mask = (
        rules["support"].ge(min_support - 1e-12)
        & rules["confidence"].ge(min_confidence - 1e-12)
        & rules["lift"].ge(min_lift - 1e-12)
    )
    return sort_rules(rules.loc[mask].copy())


def iter_proper_subsets(itemset: frozenset[str]) -> Iterable[frozenset[str]]:
    ordered = sorted(itemset)
    for size in range(1, len(itemset)):
        for subset in combinations(ordered, size):
            yield frozenset(subset)


def mark_redundant_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Flag when a simpler antecedent is no weaker on support and confidence."""
    frame = rules.copy()
    if frame.empty:
        frame["is_redundant"] = pd.Series(dtype=bool)
        frame["simpler_rule"] = pd.Series(dtype=object)
        return frame

    lookup: dict[tuple[str, frozenset[str]], pd.Series] = {}
    for _, row in frame.iterrows():
        antecedent_set = frozenset(str(row["antecedent"]).split(" + "))
        lookup[(str(row["consequent"]), antecedent_set)] = row

    redundant: list[bool] = []
    simpler_rules: list[str] = []
    epsilon = 1e-12
    for _, row in frame.iterrows():
        antecedent_set = frozenset(str(row["antecedent"]).split(" + "))
        redundant_flag = False
        simpler_rule = ""
        for subset in iter_proper_subsets(antecedent_set):
            candidate = lookup.get((str(row["consequent"]), subset))
            if candidate is None:
                continue
            if (
                float(candidate["support"]) >= float(row["support"]) - epsilon
                and float(candidate["confidence"]) >= float(row["confidence"]) - epsilon
                and float(candidate["lift"]) >= float(row["lift"]) - epsilon
            ):
                redundant_flag = True
                simpler_rule = f"{itemset_text(subset)} => {row['consequent']}"
                break
        redundant.append(redundant_flag)
        simpler_rules.append(simpler_rule)

    frame["is_redundant"] = redundant
    frame["simpler_rule"] = simpler_rules
    return frame


def add_rank_columns(rules: pd.DataFrame) -> pd.DataFrame:
    if rules.empty:
        return rules.copy()
    frame = sort_rules(rules).copy()
    frame["rank_within_consequent"] = (
        frame.groupby("consequent", sort=False).cumcount() + 1
    )
    return sort_rules(frame)


def select_top_rules(rules: pd.DataFrame, per_consequent: int = 8) -> pd.DataFrame:
    if rules.empty:
        return rules.copy()
    eligible = rules.loc[~rules["is_redundant"]].copy()
    if eligible.empty:
        eligible = rules.copy()
    return (
        eligible.sort_values(
            ["consequent", "lift", "confidence", "support", "antecedent_item_count"],
            ascending=[True, False, False, False, True],
        )
        .groupby("consequent", sort=True, group_keys=False)
        .head(per_consequent)
        .reset_index(drop=True)
    )


def extract_q10_rules(
    support_counts: dict[frozenset[str], int],
    *,
    n_rows: int,
    direction: str,
) -> pd.DataFrame:
    """Extract food -> venue or venue -> food rules from Q10 + venue itemsets."""
    if direction not in {"food_to_venue", "venue_to_food"}:
        raise ValueError(f"Unknown Q10 rule direction: {direction}")

    records: list[dict[str, object]] = []
    for itemset, union_count in support_counts.items():
        if len(itemset) not in {2, 3}:
            continue
        venue_items = sorted(item for item in itemset if item.startswith("venue="))
        food_items = sorted(item for item in itemset if item.startswith("order="))
        if len(venue_items) != 1 or len(food_items) != len(itemset) - 1 or not food_items:
            continue

        venue_item = venue_items[0]
        if direction == "food_to_venue":
            antecedent = frozenset(food_items)
            consequent = frozenset((venue_item,))
        else:
            antecedent = frozenset((venue_item,))
            consequent = frozenset(food_items)

        antecedent_count = support_counts.get(antecedent)
        consequent_count = support_counts.get(consequent)
        if not antecedent_count or not consequent_count:
            continue

        antecedent_support = antecedent_count / n_rows
        consequent_support = consequent_count / n_rows
        support = union_count / n_rows
        confidence = union_count / antecedent_count
        lift = confidence / consequent_support
        leverage = support - antecedent_support * consequent_support
        conviction = (
            (1 - consequent_support) / (1 - confidence)
            if confidence < 1
            else math.inf
        )
        union_support = antecedent_support + consequent_support - support
        jaccard = support / union_support if union_support else 0.0
        food_labels = sorted(item.removeprefix("order=") for item in food_items)
        records.append(
            {
                "rule_type": direction,
                "itemset_size": len(itemset),
                "food_count": len(food_items),
                "itemset": itemset_text(itemset),
                "food_items": " + ".join(food_labels),
                "venue": venue_item.removeprefix("venue="),
                "antecedent": itemset_text(antecedent),
                "consequent": itemset_text(consequent),
                "antecedent_item_count": len(antecedent),
                "consequent_item_count": len(consequent),
                "antecedent_count": antecedent_count,
                "consequent_count": consequent_count,
                "support_count": union_count,
                "support": support,
                "antecedent_support": antecedent_support,
                "consequent_support": consequent_support,
                "confidence": confidence,
                "lift": lift,
                "leverage": leverage,
                "conviction": conviction,
                "jaccard": jaccard,
                "rule": f"{itemset_text(antecedent)} => {itemset_text(consequent)}",
            }
        )
    return pd.DataFrame(records)


def annotate_q10_incremental_lift(rules: pd.DataFrame) -> pd.DataFrame:
    """Compare each food-pair rule with the best single-food rule for the same venue."""
    frame = rules.copy()
    if frame.empty:
        for column in (
            "best_single_food",
            "best_single_food_lift",
            "incremental_lift",
            "incremental_status",
            "pair_adds_information",
        ):
            frame[column] = pd.Series(dtype=object if column in {"best_single_food", "incremental_status"} else float)
        return frame

    single_lookup: dict[tuple[str, str], float] = {}
    for row in frame.loc[frame["food_count"].eq(1)].itertuples():
        single_lookup[(str(row.venue), str(row.food_items))] = float(row.lift)

    best_foods: list[str] = []
    best_lifts: list[float] = []
    increments: list[float] = []
    statuses: list[str] = []
    adds_information: list[bool] = []
    for row in frame.itertuples():
        foods = str(row.food_items).split(" + ")
        available = [
            (single_lookup[(str(row.venue), food)], food)
            for food in foods
            if (str(row.venue), food) in single_lookup
        ]
        if row.food_count == 1:
            best_food = foods[0]
            best_lift = float(row.lift)
            increment = 0.0
            status = "single_food"
            adds = False
        elif available:
            best_lift, best_food = max(available, key=lambda value: (value[0], value[1]))
            increment = float(row.lift) - best_lift
            if increment > 0.01:
                status = "positive"
                adds = True
            elif increment < -0.01:
                status = "negative"
                adds = False
            else:
                status = "flat"
                adds = False
        else:
            best_food = ""
            best_lift = math.nan
            increment = math.nan
            status = "unavailable"
            adds = False
        best_foods.append(best_food)
        best_lifts.append(best_lift)
        increments.append(increment)
        statuses.append(status)
        adds_information.append(adds)

    frame["best_single_food"] = best_foods
    frame["best_single_food_lift"] = best_lifts
    frame["incremental_lift"] = increments
    frame["incremental_status"] = statuses
    frame["pair_adds_information"] = adds_information
    return frame


def q10_itemsets_frame(
    support_counts: dict[frozenset[str], int],
    *,
    n_rows: int,
    candidates: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
) -> pd.DataFrame:
    """Return readable 2-itemsets and 3-itemsets containing one venue and food items."""
    lookup: dict[tuple[str, str], pd.Series] = {}
    if not candidates.empty:
        for _, row in candidates.loc[candidates["rule_type"].eq("food_to_venue")].iterrows():
            lookup[(str(row["venue"]), str(row["food_items"]))] = row

    records: list[dict[str, object]] = []
    for itemset, support_count in support_counts.items():
        if len(itemset) not in {2, 3}:
            continue
        venue_items = sorted(item for item in itemset if item.startswith("venue="))
        food_items = sorted(item.removeprefix("order=") for item in itemset if item.startswith("order="))
        if len(venue_items) != 1 or len(food_items) != len(itemset) - 1 or not food_items:
            continue
        venue = venue_items[0].removeprefix("venue=")
        food_text = " + ".join(food_items)
        candidate = lookup.get((venue, food_text))
        support = support_count / n_rows
        records.append(
            {
                "itemset_size": len(itemset),
                "food_count": len(food_items),
                "itemset": itemset_text(itemset),
                "food_items": food_text,
                "venue": venue,
                "support_count": support_count,
                "support": support,
                "confidence": float(candidate["confidence"]) if candidate is not None else math.nan,
                "lift": float(candidate["lift"]) if candidate is not None else math.nan,
                "best_single_food": str(candidate["best_single_food"]) if candidate is not None else "",
                "best_single_food_lift": (
                    float(candidate["best_single_food_lift"]) if candidate is not None else math.nan
                ),
                "incremental_lift": (
                    float(candidate["incremental_lift"]) if candidate is not None else math.nan
                ),
                "incremental_status": (
                    str(candidate["incremental_status"]) if candidate is not None else ""
                ),
                "qualifies_selected_threshold": bool(
                    candidate is not None
                    and support >= min_support - 1e-12
                    and float(candidate["confidence"]) >= min_confidence - 1e-12
                    and float(candidate["lift"]) >= min_lift - 1e-12
                ),
            }
        )
    return pd.DataFrame(records).sort_values(
        ["itemset_size", "venue", "support", "food_items"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)


def q10_food_venue_profiles(transactions: pd.Series) -> pd.DataFrame:
    """Compute every food/drink by venue cell directly from Q10 transactions."""
    n_rows = len(transactions)
    venue_counts: Counter[str] = Counter()
    food_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for transaction in transactions:
        venues = [item for item in transaction if item.startswith("venue=")]
        foods = [item for item in transaction if item.startswith("order=")]
        if len(venues) != 1:
            continue
        venue = venues[0].removeprefix("venue=")
        venue_counts[venue] += 1
        for food_item in foods:
            food = food_item.removeprefix("order=")
            food_counts[food] += 1
            pair_counts[(food, venue)] += 1

    records: list[dict[str, object]] = []
    for food, food_count in food_counts.items():
        food_support = food_count / n_rows
        for venue in ("Campus", "Fu_Tai"):
            venue_count = venue_counts[venue]
            pair_count = pair_counts[(food, venue)]
            within_venue_share = pair_count / venue_count if venue_count else math.nan
            records.append(
                {
                    "food_item": food,
                    "venue": venue,
                    "food_count": food_count,
                    "venue_count": venue_count,
                    "pair_count": pair_count,
                    "overall_food_support": food_support,
                    "within_venue_share": within_venue_share,
                    "lift": (
                        within_venue_share / food_support
                        if food_support and math.isfinite(within_venue_share)
                        else math.nan
                    ),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["venue", "lift", "food_item"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

def q10_threshold_sensitivity(
    transactions: pd.Series,
    *,
    min_lift: float,
    selected_support: float,
    selected_confidence: float,
    support_grid: tuple[float, ...] = Q10_SENSITIVITY_SUPPORTS,
    confidence_grid: tuple[float, ...] = Q10_SENSITIVITY_CONFIDENCES,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    n_rows = len(transactions)
    support_grid = tuple(sorted(set(support_grid) | {selected_support}))
    confidence_grid = tuple(sorted(set(confidence_grid) | {selected_confidence}))
    for support in support_grid:
        support_counts, min_count = mine_frequent_itemsets(
            transactions,
            min_support=support,
            max_itemset_size=3,
        )
        candidates = extract_q10_rules(
            support_counts,
            n_rows=n_rows,
            direction="food_to_venue",
        )
        candidates = annotate_q10_incremental_lift(candidates)
        for confidence in confidence_grid:
            qualified = filter_rules(
                candidates,
                min_support=support,
                min_confidence=confidence,
                min_lift=min_lift,
            )
            marked = mark_redundant_rules(qualified)
            if marked.empty:
                nonredundant = marked
            else:
                nonredundant = marked.loc[~marked["is_redundant"]]
            records.append(
                {
                    "min_support": support,
                    "min_support_count": min_count,
                    "min_confidence": confidence,
                    "min_lift": min_lift,
                    "frequent_itemsets": len(support_counts),
                    "qualifying_rules": len(marked),
                    "nonredundant_rules": len(nonredundant),
                    "single_food_rules": int(nonredundant["food_count"].eq(1).sum()) if not nonredundant.empty else 0,
                    "food_pair_rules": int(nonredundant["food_count"].eq(2).sum()) if not nonredundant.empty else 0,
                    "positive_increment_pairs": int(
                        (
                            nonredundant["food_count"].eq(2)
                            & nonredundant["incremental_lift"].gt(0.01)
                        ).sum()
                    )
                    if not nonredundant.empty
                    else 0,
                    "max_lift": float(marked["lift"].max()) if not marked.empty else 0.0,
                    "selected_threshold": bool(
                        math.isclose(support, selected_support)
                        and math.isclose(confidence, selected_confidence)
                    ),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["min_support", "min_confidence"]
    ).reset_index(drop=True)


def transaction_item_support(transactions: pd.Series, *, view: str) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    for transaction in transactions:
        counts.update(transaction)
    n_rows = len(transactions)
    frame = pd.DataFrame(
        [
            {
                "view": view,
                "item": item,
                "support_count": count,
                "support": count / n_rows,
            }
            for item, count in counts.items()
        ]
    )
    return frame.sort_values(["support", "item"], ascending=[False, True]).reset_index(drop=True)


def threshold_sensitivity(
    transactions: pd.Series,
    *,
    min_lift: float,
    max_itemset_size: int,
    selected_support: float,
    selected_confidence: float,
    support_grid: tuple[float, ...] = SENSITIVITY_SUPPORTS,
    confidence_grid: tuple[float, ...] = SENSITIVITY_CONFIDENCES,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    n_rows = len(transactions)
    support_grid = tuple(sorted(set(support_grid) | {selected_support}))
    confidence_grid = tuple(sorted(set(confidence_grid) | {selected_confidence}))
    for support in support_grid:
        support_counts, min_count = mine_frequent_itemsets(
            transactions,
            min_support=support,
            max_itemset_size=max_itemset_size,
        )
        candidates = extract_rules(
            support_counts,
            n_rows=n_rows,
            consequent_predicate=lambda item: item.startswith("venue="),
        )
        for confidence in confidence_grid:
            qualified = filter_rules(
                candidates,
                min_support=support,
                min_confidence=confidence,
                min_lift=min_lift,
            )
            marked = mark_redundant_rules(qualified)
            nonredundant = int((~marked["is_redundant"]).sum()) if not marked.empty else 0
            records.append(
                {
                    "min_support": support,
                    "min_support_count": min_count,
                    "min_confidence": confidence,
                    "min_lift": min_lift,
                    "frequent_itemsets": len(support_counts),
                    "candidate_rules": len(candidates),
                    "qualifying_rules": len(marked),
                    "nonredundant_rules": nonredundant,
                    "max_lift": float(marked["lift"].max()) if not marked.empty else 0.0,
                    "median_confidence": (
                        float(marked["confidence"].median()) if not marked.empty else 0.0
                    ),
                    "selected_threshold": bool(
                        math.isclose(support, selected_support)
                        and math.isclose(confidence, selected_confidence)
                    ),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["min_support", "min_confidence"]
    ).reset_index(drop=True)


def rule_summary(rules: pd.DataFrame) -> pd.DataFrame:
    if rules.empty:
        return pd.DataFrame()
    records: list[dict[str, object]] = []
    for consequent, group in rules.groupby("consequent", sort=True):
        strongest = sort_rules(group).iloc[0]
        records.append(
            {
                "consequent": consequent,
                "consequent_support": float(group["consequent_support"].iloc[0]),
                "qualifying_rules": len(group),
                "nonredundant_rules": int((~group["is_redundant"]).sum()),
                "max_lift": float(group["lift"].max()),
                "median_confidence": float(group["confidence"].median()),
                "strongest_rule": strongest["rule"],
            }
        )
    return pd.DataFrame(records)


def short_label(value: object, max_chars: int = 54) -> str:
    """Trim long labels while preserving the venue or ordered-item outcome."""
    text = str(value)
    if len(text) <= max_chars:
        return text
    if " => " in text:
        antecedent, consequent = text.split(" => ", 1)
        consequent_short = consequent
        room = max_chars - len(consequent_short) - 6
        if room >= 10:
            clipped = antecedent if len(antecedent) <= room else antecedent[:room].rstrip() + "…"
            return f"{clipped} => {consequent_short}"
    return text[: max_chars - 1] + "…"


def _new_figure(width: float, height: float, *, nrows: int = 1, ncols: int = 1):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#9ca3af",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return plt.subplots(nrows=nrows, ncols=ncols, figsize=(width, height))


def _bar_rule_lift(ax: plt.Axes, rules: pd.DataFrame, *, title: str, limit: int) -> None:
    if rules.empty:
        ax.text(0.5, 0.5, "No qualifying rules", ha="center", va="center")
        ax.set_axis_off()
        return
    selected = sort_rules(rules).head(limit).iloc[::-1]
    colors = ["#2f80c7" if "Campus" in value else "#d46b3f" for value in selected["consequent"]]
    positions = np.arange(len(selected))
    ax.barh(positions, selected["lift"], color=colors, alpha=0.9)
    ax.set_yticks(positions, [short_label(value) for value in selected["rule"]], fontsize=8)
    ax.axvline(1.0, color="#d69a2d", linestyle="--", linewidth=1.4)
    ax.set_xlabel("Lift")
    ax.set_title(title, loc="left")
    ax.grid(axis="x", alpha=0.18)
    for position, (_, row) in zip(positions, selected.iterrows()):
        ax.text(
            float(row["lift"]) + 0.015,
            position,
            f"conf {row['confidence']:.2f} | sup {row['support']:.2f}",
            va="center",
            fontsize=7.5,
        )


def save_venue_rule_figure(rules: pd.DataFrame, path: Path) -> None:
    selected = select_top_rules(rules, per_consequent=8)
    fig, ax = _new_figure(13, 8.2)
    _bar_rule_lift(ax, selected, title="Strongest non-redundant context-to-venue rules", limit=16)
    fig.text(
        0.01,
        0.012,
        "Synthetic data only. Lift > 1 means positive co-occurrence, not causation.",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_rule_scatter(rules: pd.DataFrame, path: Path) -> None:
    eligible = rules.loc[~rules["is_redundant"]].copy()
    if eligible.empty:
        eligible = rules.copy()
    fig, ax = _new_figure(10.5, 7)
    sizes = 25 + 550 * eligible["leverage"].clip(lower=0)
    scatter = ax.scatter(
        eligible["support"],
        eligible["confidence"],
        c=eligible["lift"],
        cmap="viridis",
        s=sizes,
        alpha=0.72,
        edgecolors="white",
        linewidths=0.35,
    )
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.015)
    colorbar.set_label("Lift")
    for _, row in sort_rules(eligible).head(7).iterrows():
        ax.annotate(
            short_label(row["rule"], 40),
            (float(row["support"]), float(row["confidence"])),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            color="#173b46",
        )
    ax.set_xlabel("Support (share of all transactions)")
    ax.set_ylabel("Confidence")
    ax.set_title("Context-to-venue rules: support, confidence, and lift", loc="left")
    ax.set_xlim(left=0)
    ax.grid(alpha=0.2)
    fig.text(
        0.01,
        0.012,
        "Synthetic data only. Marker size reflects leverage; labels show top rules by lift.",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_sensitivity_figure(sensitivity: pd.DataFrame, path: Path) -> None:
    selected_row = sensitivity.loc[sensitivity["selected_threshold"]].iloc[0]
    fig, ax = _new_figure(10.5, 6.6)
    for confidence, group in sensitivity.groupby("min_confidence", sort=True):
        group = group.sort_values("min_support")
        ax.plot(
            group["min_support"],
            group["nonredundant_rules"],
            marker="o",
            linewidth=2,
            label=f"min confidence = {confidence:.2f}",
        )
    selected = sensitivity.loc[sensitivity["selected_threshold"]]
    if not selected.empty:
        row = selected.iloc[0]
        ax.scatter(
            [row["min_support"]],
            [row["nonredundant_rules"]],
            s=130,
            facecolors="none",
            edgecolors="#d62728",
            linewidths=2,
            zorder=5,
            label="selected threshold",
        )
    ax.set_xscale("log")
    ticks = sorted(sensitivity["min_support"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{value:.2f}" for value in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Minimum support (log scale)")
    ax.set_ylabel("Non-redundant qualifying rules")
    ax.set_title("Threshold sensitivity for context-to-venue rules", loc="left")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.text(
        0.01,
        0.012,
        f"Synthetic data only. Minimum support {selected_row['min_support']:.2f} "
        f"corresponds to at least {int(selected_row['min_support_count'])} transactions.",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_dining_figure(rules: pd.DataFrame, path: Path) -> None:
    eligible = rules.loc[~rules["is_redundant"]].copy()
    if eligible.empty:
        eligible = rules.copy()
    top = sort_rules(eligible).head(12).iloc[::-1]
    fig, ax = _new_figure(12, 7.4)
    positions = np.arange(len(top))
    ax.barh(positions, top["lift"], color="#4c956c", alpha=0.9)
    ax.set_yticks(positions, [short_label(value) for value in top["rule"]], fontsize=8)
    ax.axvline(1.0, color="#d69a2d", linestyle="--", linewidth=1.4)
    ax.set_xlabel("Lift")
    ax.set_title("Strongest non-redundant meal/order co-occurrence rules", loc="left")
    ax.grid(axis="x", alpha=0.18)
    for position, (_, row) in zip(positions, top.iterrows()):
        ax.text(
            float(row["lift"]) + 0.015,
            position,
            f"conf {row['confidence']:.2f} | sup {row['support']:.2f}",
            va="center",
            fontsize=7.5,
        )
    fig.text(
        0.01,
        0.012,
        "Synthetic data only. Venue is excluded from this dining-basket view.",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_dashboard(
    venue_rules: pd.DataFrame,
    dining_rules: pd.DataFrame,
    sensitivity: pd.DataFrame,
    path: Path,
) -> None:
    fig, axes = _new_figure(16, 11, nrows=2, ncols=2)
    _bar_rule_lift(
        axes[0, 0],
        select_top_rules(venue_rules, per_consequent=5),
        title="A. Top context-to-venue rules by lift",
        limit=10,
    )
    eligible = venue_rules.loc[~venue_rules["is_redundant"]]
    if eligible.empty:
        eligible = venue_rules
    scatter = axes[0, 1].scatter(
        eligible["support"],
        eligible["confidence"],
        c=eligible["lift"],
        cmap="viridis",
        s=45,
        alpha=0.7,
        edgecolors="white",
        linewidths=0.3,
    )
    axes[0, 1].set_xlabel("Support")
    axes[0, 1].set_ylabel("Confidence")
    axes[0, 1].set_title("B. Support, confidence, and lift", loc="left")
    axes[0, 1].set_xlim(left=0)
    axes[0, 1].grid(alpha=0.2)
    fig.colorbar(scatter, ax=axes[0, 1], pad=0.01).set_label("Lift")

    for confidence, group in sensitivity.groupby("min_confidence", sort=True):
        group = group.sort_values("min_support")
        axes[1, 0].plot(
            group["min_support"],
            group["nonredundant_rules"],
            marker="o",
            label=f"conf {confidence:.2f}",
        )
    axes[1, 0].set_xscale("log")
    ticks = sorted(sensitivity["min_support"].unique())
    axes[1, 0].set_xticks(ticks)
    axes[1, 0].set_xticklabels([f"{value:.2f}" for value in ticks])
    axes[1, 0].minorticks_off()
    axes[1, 0].set_xlabel("Minimum support")
    axes[1, 0].set_ylabel("Non-redundant rules")
    axes[1, 0].set_title("C. Threshold sensitivity", loc="left")
    axes[1, 0].grid(alpha=0.2)
    axes[1, 0].legend(frameon=False, fontsize=8)

    top_dining = sort_rules(
        dining_rules.loc[~dining_rules["is_redundant"]]
        if not dining_rules.empty
        else dining_rules
    ).head(10).iloc[::-1]
    positions = np.arange(len(top_dining))
    axes[1, 1].barh(positions, top_dining["lift"], color="#4c956c", alpha=0.9)
    axes[1, 1].set_yticks(
        positions,
        [short_label(value, 42) for value in top_dining["rule"]],
        fontsize=7,
    )
    axes[1, 1].axvline(1.0, color="#d69a2d", linestyle="--", linewidth=1.2)
    axes[1, 1].set_xlabel("Lift")
    axes[1, 1].set_title("D. Top meal/order rules", loc="left")
    axes[1, 1].grid(axis="x", alpha=0.18)

    fig.suptitle(
        "Section 5 association-rule mining | pilot-seeded synthetic data",
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.012,
        "Descriptive co-occurrence only: not causal evidence and not a population claim.",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_q10_rule_figure(rules: pd.DataFrame, path: Path) -> None:
    eligible = rules.loc[~rules["is_redundant"]].copy()
    if eligible.empty:
        eligible = rules.copy()
    top = sort_rules(eligible).head(16).iloc[::-1]
    fig, ax = _new_figure(13.5, 8.2)
    positions = np.arange(len(top))
    colors = ["#2f80c7" if value == "Campus" else "#d46b3f" for value in top["venue"]]
    ax.barh(positions, top["lift"], color=colors, alpha=0.9)
    labels = [
        short_label(f"[{int(row.itemset_size)}-item] {row.food_items} => {row.venue}", 62)
        for row in top.itertuples()
    ]
    ax.set_yticks(positions, labels, fontsize=8)
    ax.axvline(1.0, color="#d69a2d", linestyle="--", linewidth=1.4)
    ax.set_xlabel("Lift")
    ax.set_title("Q10 food/drink combinations associated with reported venue", loc="left")
    ax.grid(axis="x", alpha=0.18)
    for position, (_, row) in zip(positions, top.iterrows()):
        suffix = f"sup {row['support']:.2f} | conf {row['confidence']:.2f}"
        if int(row["itemset_size"]) == 3 and pd.notna(row["incremental_lift"]):
            suffix += f" | gain {row['incremental_lift']:+.2f}"
        ax.text(float(row["lift"]) + 0.015, position, suffix, va="center", fontsize=7.2)
    fig.text(
        0.01,
        0.012,
        "Synthetic data only. 2-item set = one food/drink + venue; 3-item set = two foods/drinks + venue.",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_q10_incremental_figure(rules: pd.DataFrame, path: Path) -> None:
    pairs = rules.loc[rules["food_count"].eq(2)].copy()
    if pairs.empty:
        fig, ax = _new_figure(10, 5)
        ax.text(0.5, 0.5, "No qualifying food-pair rules", ha="center", va="center")
        ax.set_axis_off()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return
    pairs = pairs.sort_values(
        ["incremental_lift", "lift"], ascending=[False, False]
    ).head(16).iloc[::-1]
    fig, ax = _new_figure(15.5, 8.4)
    positions = np.arange(len(pairs))
    colors = [
        "#3f8f5f" if value > 0.01 else ("#b33a3a" if value < -0.01 else "#8d99a6")
        for value in pairs["incremental_lift"]
    ]
    ax.barh(positions, pairs["incremental_lift"], color=colors, alpha=0.9)
    labels = []
    for row in pairs.itertuples():
        labels.append(
            f"{row.food_items} => {row.venue}\n"
            f"pair {row.lift:.3f}; best single {row.best_single_food} {row.best_single_food_lift:.3f}"
        )
    ax.set_yticks(positions, labels, fontsize=7.4)
    ax.axvline(0.0, color="#222222", linewidth=1)
    ax.set_xlabel("Incremental lift over the best single-food rule")
    ax.set_title("Does a food pair add information beyond one food item?", loc="left")
    ax.grid(axis="x", alpha=0.18)
    limit = max(
        abs(float(pairs["incremental_lift"].min())),
        abs(float(pairs["incremental_lift"].max())),
    )
    pad = max(0.04, limit * 0.12)
    ax.set_xlim(
        min(0.0, float(pairs["incremental_lift"].min())) - pad,
        max(0.0, float(pairs["incremental_lift"].max())) + pad,
    )
    for position, (_, row) in zip(positions, pairs.iterrows()):
        value = float(row["incremental_lift"])
        ax.text(
            value + (0.008 if value >= 0 else -0.008),
            position,
            f"{value:+.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=7.8,
            color="#173b46",
        )
    fig.text(
        0.01,
        0.012,
        "Green > +0.01, grey flat, red < -0.01. Synthetic data only.",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def save_q10_heatmap(profiles: pd.DataFrame, path: Path) -> None:
    food_order = list(ORDER_COLUMNS.values())
    venue_order = ["Campus", "Fu_Tai"]
    pivot = profiles.pivot(index="food_item", columns="venue", values="lift").reindex(
        index=food_order,
        columns=venue_order,
    )
    values = pivot.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    vmin = min(0.75, float(finite.min())) if finite.size else 0.0
    vmax = max(1.25, float(finite.max())) if finite.size else 2.0
    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    fig, ax = _new_figure(8.5, 8.2)
    image = ax.imshow(np.ma.masked_invalid(values), cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(venue_order)), venue_order)
    labels = [Q10_LABELS_EN.get(food, food) for food in food_order]
    ax.set_yticks(np.arange(len(food_order)), labels)
    ax.set_title("Food/drink lift within each reported venue", loc="left")
    ax.set_xlabel("Reported main venue")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if np.isfinite(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=9)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.05)
    colorbar.set_label("Lift = within-venue share / overall food support")
    fig.text(
        0.01,
        0.012,
        "Synthetic data only. Lift > 1 means the food/drink is more common in that venue than overall.",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_q10_sensitivity_figure(sensitivity: pd.DataFrame, path: Path) -> None:
    fig, axes = _new_figure(12.5, 6.8, nrows=1, ncols=2)
    supports = sorted(sensitivity["min_support"].unique())
    confidences = sorted(sensitivity["min_confidence"].unique())
    width = 0.24
    colors = ["#2f80c7", "#d69a2d", "#3f8f5f"]
    for offset, (confidence, color) in enumerate(zip(confidences, colors)):
        group = sensitivity.loc[sensitivity["min_confidence"].eq(confidence)].set_index("min_support")
        locations = np.arange(len(supports)) + (offset - 1) * width
        for axis, column in zip(
            axes,
            ("nonredundant_rules", "positive_increment_pairs"),
        ):
            values = [int(group.loc[support, column]) for support in supports]
            bars = axis.bar(
                locations,
                values,
                width=width,
                color=color,
                alpha=0.86,
                label=f"conf {confidence:.2f}",
            )
            axis.bar_label(bars, padding=2, fontsize=7)
    for axis, title in zip(
        axes,
        ("A. Non-redundant food-to-venue rules", "B. Pairs with positive incremental lift"),
    ):
        axis.set_xticks(np.arange(len(supports)), [f"{value:.2f}" for value in supports])
        axis.set_xlabel("Minimum support")
        axis.set_ylabel("Rule count")
        axis.set_title(title, loc="left")
        axis.grid(axis="y", alpha=0.18)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Q10 threshold sensitivity", fontsize=16, fontweight="bold")
    fig.text(
        0.01,
        0.012,
        "Synthetic data only. Positive incremental lift is above 0.01.",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def markdown_q10_rule_table(rules: pd.DataFrame, limit: int, *, pairs: bool = False) -> str:
    if rules.empty:
        return "No qualifying rules."
    if pairs:
        lines = [
            "| Foods/drinks | Venue | Itemset | Support | Confidence | Lift | Best single food | Single lift | Incremental lift |",
            "|---|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for _, row in rules.head(limit).iterrows():
            lines.append(
                f"| {row['food_items']} | {row['venue']} | {int(row['itemset_size'])}-item | "
                f"{row['support']:.3f} | {row['confidence']:.3f} | {row['lift']:.3f} | "
                f"{row['best_single_food']} | {row['best_single_food_lift']:.3f} | "
                f"{row['incremental_lift']:+.3f} |"
            )
        return "\n".join(lines)
    lines = [
        "| Antecedent | Consequent | Itemset | Support | Confidence | Lift |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in rules.head(limit).iterrows():
        lines.append(
            f"| {row['antecedent']} | {row['consequent']} | {int(row['itemset_size'])}-item | "
            f"{row['support']:.3f} | {row['confidence']:.3f} | {row['lift']:.3f} |"
        )
    return "\n".join(lines)


def markdown_rule_table(rules: pd.DataFrame, limit: int) -> str:
    if rules.empty:
        return "No qualifying rules."
    lines = [
        "| Antecedent | Consequent | Support | Confidence | Lift | Leverage |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in rules.head(limit).iterrows():
        lines.append(
            f"| {row['antecedent']} | {row['consequent']} | {row['support']:.3f} | "
            f"{row['confidence']:.3f} | {row['lift']:.3f} | {row['leverage']:.3f} |"
        )
    return "\n".join(lines)


def markdown_sensitivity_table(sensitivity: pd.DataFrame) -> str:
    lines = [
        "| Min support | Min rows | Min confidence | Frequent itemsets | Qualifying rules | Non-redundant | Max lift |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in sensitivity.iterrows():
        marker = " (selected)" if row["selected_threshold"] else ""
        lines.append(
            f"| {row['min_support']:.2f} | {int(row['min_support_count'])} | "
            f"{row['min_confidence']:.2f}{marker} | {int(row['frequent_itemsets'])} | "
            f"{int(row['qualifying_rules'])} | {int(row['nonredundant_rules'])} | "
            f"{row['max_lift']:.3f} |"
        )
    return "\n".join(lines)


def write_report(
    path: Path,
    *,
    source_rows: int,
    min_support_count: int,
    venue_rules: pd.DataFrame,
    dining_rules: pd.DataFrame,
    frequent_venue: pd.DataFrame,
    frequent_dining: pd.DataFrame,
    sensitivity: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    venue_nonredundant = venue_rules.loc[~venue_rules["is_redundant"]]
    dining_nonredundant = dining_rules.loc[~dining_rules["is_redundant"]]
    top_overall = select_top_rules(venue_rules, per_consequent=8)
    top_campus = top_overall.loc[top_overall["consequent"].eq("venue=Campus")].head(5)
    top_futai = top_overall.loc[top_overall["consequent"].eq("venue=Fu_Tai")].head(5)
    top_dining = sort_rules(dining_nonredundant).head(10)
    baseline_campus = float(
        venue_rules.loc[venue_rules["consequent"].eq("venue=Campus"), "consequent_support"].iloc[0]
    )
    baseline_futai = float(
        venue_rules.loc[venue_rules["consequent"].eq("venue=Fu_Tai"), "consequent_support"].iloc[0]
    )
    campus_rule_count = int(venue_rules["consequent"].eq("venue=Campus").sum())
    futai_rule_count = int(venue_rules["consequent"].eq("venue=Fu_Tai").sum())
    single_items = (
        frequent_venue.loc[frequent_venue["item_count"].eq(1)]
        .sort_values("support", ascending=False)
        .head(10)
    )
    single_rows = "\n".join(
        f"| {row.itemset} | {row.support:.3f} |" for row in single_items.itertuples()
    )

    report = f"""# Section 5: Association Rule Mining

**Synthetic demonstration only. Every rule below describes co-occurrence in the pilot-seeded simulation. The rules are not causal explanations, observed student opinions, or population evidence about Lingnan students.**

## 5.1 Association-rule question and transaction design

The analysis asks which pre-outcome context items co-occur with the reported venue group, and separately which meal periods and ordered items co-occur with each other. Two transaction views keep those questions separate.

| View | Transaction | Consequent restriction | Role |
|---|---|---|---|
| {VIEW_VENUE} | Year, residence, budget band, dining company, walk tolerance, crowd-transfer score, importance tiers, meal periods, and reported venue group | Exactly one venue item | Descriptive venue association |
| {VIEW_DINING} | Meal-period and order items only | Exactly one order item | Descriptive dining-basket combination |

- Source rows: **{source_rows}**
- Transactions in each view: **{source_rows}** (one per respondent)
- Venue baselines: Campus **{baseline_campus:.1%}**, Fu Tai **{baseline_futai:.1%}**

## 5.2 Feature policy

Included in the venue view: year of study, residence, weekly-budget tertile, dining company, walk/queue tolerance, crowd-transfer score, six importance ratings grouped as high (4-5) versus low/mid (1-3), and meal periods.

Excluded from venue antecedents: venue fields, all order-item flags, satisfaction ratings, meal spend, comments, identifiers, timestamps, and source metadata. Order items are post-outcome dining information. They appear only in the separate dining view, where venue is excluded. This prevents order item -> venue rules from being presented as reasons for venue choice.

## 5.3 Method and thresholds

The implementation uses Apriori level-wise candidate generation with support-based pruning. Every rule has one consequent item.

- Minimum support: **{args.min_support:.2f}** = at least **{min_support_count}** of {source_rows} transactions
- Minimum confidence: **{args.min_confidence:.2f}**
- Minimum lift: **{args.min_lift:.2f}**
- Maximum itemset size: **{args.max_itemset_size}** (antecedents of at most two items)
- Ranking: lift, then confidence, then support
- Redundancy rule: a longer rule is flagged when its simpler one-item antecedent already has no lower support, confidence, and lift

Support {args.min_support:.2f} is a selected sensitivity point, not a universal law. It keeps a minimum cell of {min_support_count} synthetic respondents, which is still small.

{markdown_sensitivity_table(sensitivity)}

## 5.4 Frequent items

The venue view produced **{len(frequent_venue)}** frequent itemsets; the dining view produced **{len(frequent_dining)}** at the selected thresholds.

Most frequent single items in the venue view:

| Item | Support |
|---|---:|
{single_rows}

## 5.5 Context-to-venue rules

There are **{len(venue_rules)}** qualifying venue rules before the redundancy flag (**{campus_rule_count}** Campus, **{futai_rule_count}** Fu Tai). **{len(venue_nonredundant)}** have no simpler antecedent that is at least as strong.

Top non-redundant rules for Campus:

{markdown_rule_table(top_campus, 5)}

Top non-redundant rules for Fu Tai:

{markdown_rule_table(top_futai, 5)}

### Reading the venue results

- The antecedent and Campus item occur together more often than expected from their separate prevalences.
- Confidence is conditional on the antecedent. It is not the overall probability that a student chooses a venue.
- Lift is the appropriate comparison to the venue baseline. With Fu Tai at **{baseline_futai:.1%}**, a high confidence can still imply modest lift.
- Several top rules concentrate in Campus because Campus is the smaller group. This is a property of the synthetic seed expansion, not empirical evidence about the real campus.

## 5.6 Meal/order combination rules

There are **{len(dining_rules)}** qualifying dining-view rules before the redundancy flag and **{len(dining_nonredundant)}** non-redundant rules.

Top non-redundant meal/order rules:

{markdown_rule_table(top_dining, 10)}

These rules describe which meal periods and ordered items occur in the same responder basket. They do not establish that a meal period causes a food choice, and venue is not used.

## 5.7 Rule-quality interpretation

- Support is the share of all transactions containing both sides of the rule.
- Confidence is P(consequent | antecedent).
- Lift compares confidence with the consequent baseline. Lift > 1 means positive co-occurrence in this sample.
- Leverage is the absolute excess co-occurrence above independence.
- Conviction is exported for completeness; infinite values occur when confidence equals 1.
- These are descriptive associations, not causal effects. No p-values or population confidence intervals are attached.

## 5.8 Limitations and claim boundary

1. All 461 analysis-ready rows are pilot-seeded synthetic cases.
2. The 17 real pilot responses are not enlarged by simulation into a representative sample.
3. Support cells are small: the selected threshold starts at {min_support_count} rows.
4. Many rules are alternative descriptions of the same synthetic patterns; the is_redundant field makes this visible but does not solve multiplicity.
5. Apriori finds items occurring together; it cannot separate confounding, reverse causation, or selection effects.
6. The dining rules could reflect artificial survey-answer combinations and are not student dietary behaviour.
7. Association rules should be repeated on a larger real sample before student-facing recommendations.

## Outputs

- frequent_itemsets.csv
- transaction_item_support.csv
- association_rules.csv (venue view)
- dining_combination_rules.csv
- association_rules_all_views.csv
- rule_summary.csv
- threshold_sensitivity.csv
- venue_rule_lift.png
- association_support_confidence.png
- threshold_sensitivity.png
- dining_combination_rules.png
- stage5_dashboard.png
- stage5_slide_outline.md
- association_manifest.json
"""
    path.write_text(report, encoding="utf-8")


def write_slide_outline(
    path: Path,
    *,
    venue_rules: pd.DataFrame,
    dining_rules: pd.DataFrame,
    sensitivity: pd.DataFrame,
    args: argparse.Namespace,
    source_rows: int,
) -> None:
    top = select_top_rules(venue_rules, per_consequent=8)
    campus = top.loc[top["consequent"].eq("venue=Campus")].head(3)
    futai = top.loc[top["consequent"].eq("venue=Fu_Tai")].head(3)
    dining = sort_rules(dining_rules.loc[~dining_rules["is_redundant"]]).head(4)
    selected = sensitivity.loc[sensitivity["selected_threshold"]].iloc[0]
    futai_baseline = float(
        venue_rules.loc[
            venue_rules["consequent"].eq("venue=Fu_Tai"), "consequent_support"
        ].iloc[0]
    )

    def bullets(frame: pd.DataFrame) -> str:
        return "\n".join(
            f"- {row.rule} - support {row.support:.3f}, confidence {row.confidence:.3f}, lift {row.lift:.3f}"
            for row in frame.itertuples()
        )

    outline = f"""# Section 5: Association Rule Mining - slide-ready outline

> **Synthetic demonstration only.** These rules describe simulated co-occurrence, not causal reasons or observed Lingnan student behaviour.

## Slide 1 - What association-rule mining adds

**Key message:** Association rules describe which answer combinations appear together, while classification predicts an outcome and clustering groups respondents.

- One transaction per synthetic respondent
- Two views: pre-outcome context to venue, and meal/order combinations
- Main metrics: support, confidence, and lift

## Slide 2 - Transaction design and leakage boundary

**Key message:** Order items are not allowed to explain venue choice because they are post-outcome dining information.

- Venue view includes year, residence, budget, company, tolerance, crowd response, importance, and meal periods
- Venue view excludes order items, satisfaction, spend, comments, and identifiers
- Dining view includes meal and order items only; venue is excluded

## Slide 3 - Apriori thresholds

**Key message:** Thresholds are sensitivity-tested rather than treated as universal rules.

- Selected: support >= {args.min_support:.2f}, confidence >= {args.min_confidence:.2f}, lift >= {args.min_lift:.2f}
- Minimum support count: {int(selected['min_support_count'])} of {source_rows} respondents
- Non-redundant venue rules at selected point: {int(selected['nonredundant_rules'])}

![Threshold sensitivity](threshold_sensitivity.png)

## Slide 4 - Context rules associated with Campus

**Key message:** Several context combinations are disproportionately concentrated in the synthetic Campus group.

{bullets(campus)}

**Speaker note:** These rules are descriptive and should not be phrased as reasons why students choose Campus.

## Slide 5 - Context rules associated with Fu Tai

**Key message:** Fu Tai rules need careful comparison with its high baseline prevalence.

- Fu Tai baseline: {futai_baseline:.1%} of transactions
- Lift compares each rule with this baseline, not merely with 50%
- Confidence alone would overstate the distinctiveness of a Fu Tai rule

{bullets(futai)}

![Top rules by lift](venue_rule_lift.png)

## Slide 6 - Meal and order combinations

**Key message:** The separate dining-basket view finds co-occurring meal periods and ordered items without using venue.

{bullets(dining)}

![Dining combination rules](dining_combination_rules.png)

## Slide 7 - Interpretation and limits

**Key message:** The workflow is reproducible and interpretable, but the synthetic sample cannot support population or causal claims.

- Support starts at only {int(selected['min_support_count'])} synthetic rows
- Redundancy flags show where a longer rule has no advantage over a simpler rule
- Lift > 1 means positive sample co-occurrence, not causation
- Venue baselines differ sharply, so confidence must not be compared without lift
- Repeat on a larger real sample before making student-facing recommendations

## One-sentence conclusion

> Apriori reveals several reproducible co-occurrence patterns in the synthetic survey, but their small support, synthetic provenance, and descriptive nature do not justify causal or population claims; they are a method demonstration and hypothesis-generation step.
"""
    path.write_text(outline, encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_arguments(args: argparse.Namespace) -> None:
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    if not 0 < args.min_support <= 1:
        raise ValueError("--min-support must be in (0, 1]")
    if not 0 < args.min_confidence <= 1:
        raise ValueError("--min-confidence must be in (0, 1]")
    if args.min_lift <= 0:
        raise ValueError("--min-lift must be positive")
    if args.max_itemset_size < 2:
        raise ValueError("--max-itemset-size must be at least 2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-support", type=float, default=0.03)
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--min-lift", type=float, default=1.10)
    parser.add_argument("--max-itemset-size", type=int, default=3)
    args = parser.parse_args()
    validate_arguments(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(args.input, encoding="utf-8-sig")
    missing_decision = sorted(DECISION_REQUIRED_COLUMNS - set(source.columns))
    missing_dining = sorted(DINING_REQUIRED_COLUMNS - set(source.columns))
    missing_q10 = sorted(Q10_REQUIRED_COLUMNS - set(source.columns))
    if missing_decision or missing_dining or missing_q10:
        raise ValueError(
            f"Missing association-rule columns. Decision view: {missing_decision}; "
            f"dining view: {missing_dining}; Q10 view: {missing_q10}"
        )
    if source.empty:
        raise ValueError("Input dataset is empty")

    venue_transactions = build_decision_transactions(source)
    dining_transactions = build_dining_transactions(source)
    q10_transactions = build_q10_transactions(source)
    q10_exclusions = q10_exclusion_frame(source)
    if not dining_transactions.map(len).gt(0).all():
        raise ValueError("At least one dining transaction has no meal or order items")
    if not q10_transactions.map(len).between(3, 5).all():
        raise ValueError("Each valid Q10 transaction must contain 2-4 food items and one venue")

    venue_support_counts, min_support_count = mine_frequent_itemsets(
        venue_transactions,
        min_support=args.min_support,
        max_itemset_size=args.max_itemset_size,
    )
    dining_support_counts, _ = mine_frequent_itemsets(
        dining_transactions,
        min_support=args.min_support,
        max_itemset_size=args.max_itemset_size,
    )
    q10_support_counts, _ = mine_frequent_itemsets(
        q10_transactions,
        min_support=args.min_support,
        max_itemset_size=3,
    )
    venue_candidates = extract_rules(
        venue_support_counts,
        n_rows=len(venue_transactions),
        consequent_predicate=lambda item: item.startswith("venue="),
    )
    dining_candidates = extract_rules(
        dining_support_counts,
        n_rows=len(dining_transactions),
        consequent_predicate=lambda item: item.startswith("order="),
    )
    venue_rules = filter_rules(
        venue_candidates,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
    )
    dining_rules = filter_rules(
        dining_candidates,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
    )
    q10_candidates = extract_q10_rules(
        q10_support_counts,
        n_rows=len(q10_transactions),
        direction="food_to_venue",
    )
    q10_candidates = annotate_q10_incremental_lift(q10_candidates)
    q10_rule_candidates = filter_rules(
        q10_candidates,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
    )
    q10_reverse_candidates = extract_q10_rules(
        q10_support_counts,
        n_rows=len(q10_transactions),
        direction="venue_to_food",
    )
    q10_reverse_rules = filter_rules(
        q10_reverse_candidates,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
    )
    if venue_rules.empty:
        raise ValueError("No venue association rules met the requested thresholds")
    if dining_rules.empty:
        raise ValueError("No dining combination rules met the requested thresholds")
    if q10_rule_candidates.empty:
        raise ValueError("No Q10 food-to-venue rules met the requested thresholds")
    if q10_reverse_rules.empty:
        raise ValueError("No Q10 venue-to-food rules met the requested thresholds")

    q10_rules = add_rank_columns(mark_redundant_rules(q10_rule_candidates))
    q10_reverse_rules = add_rank_columns(mark_redundant_rules(q10_reverse_rules))
    venue_rules = add_rank_columns(mark_redundant_rules(venue_rules))
    dining_rules = add_rank_columns(mark_redundant_rules(dining_rules))
    venue_rules.insert(0, "view", VIEW_VENUE)
    dining_rules.insert(0, "view", VIEW_DINING)
    q10_rules.insert(0, "view", VIEW_Q10)
    q10_reverse_rules.insert(0, "view", VIEW_Q10_REVERSE)

    frequent_venue = frequent_itemsets_frame(
        venue_support_counts,
        n_rows=len(venue_transactions),
        view=VIEW_VENUE,
    )
    frequent_dining = frequent_itemsets_frame(
        dining_support_counts,
        n_rows=len(dining_transactions),
        view=VIEW_DINING,
    )
    frequent_q10 = frequent_itemsets_frame(
        q10_support_counts,
        n_rows=len(q10_transactions),
        view=VIEW_Q10,
    )
    q10_itemsets = q10_itemsets_frame(
        q10_support_counts,
        n_rows=len(q10_transactions),
        candidates=q10_candidates,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
    )
    q10_2itemsets = q10_itemsets.loc[q10_itemsets["itemset_size"].eq(2)].copy()
    q10_3itemsets = q10_itemsets.loc[q10_itemsets["itemset_size"].eq(3)].copy()
    q10_profiles = q10_food_venue_profiles(q10_transactions)
    q10_sensitivity = q10_threshold_sensitivity(
        q10_transactions,
        min_lift=args.min_lift,
        selected_support=args.min_support,
        selected_confidence=args.min_confidence,
    )
    all_frequent = pd.concat(
        [frequent_venue, frequent_dining, frequent_q10], ignore_index=True
    )
    transaction_support = pd.concat(
        [
            transaction_item_support(venue_transactions, view=VIEW_VENUE),
            transaction_item_support(dining_transactions, view=VIEW_DINING),
            transaction_item_support(q10_transactions, view=VIEW_Q10),
        ],
        ignore_index=True,
    )
    sensitivity = threshold_sensitivity(
        venue_transactions,
        min_lift=args.min_lift,
        max_itemset_size=args.max_itemset_size,
        selected_support=args.min_support,
        selected_confidence=args.min_confidence,
    )
    summary = pd.concat(
        [
            rule_summary(venue_rules).assign(view=VIEW_VENUE),
            rule_summary(dining_rules).assign(view=VIEW_DINING),
            rule_summary(q10_rules).assign(view=VIEW_Q10),
        ],
        ignore_index=True,
    )

    all_frequent.to_csv(args.output_dir / "frequent_itemsets.csv", index=False, encoding="utf-8-sig")
    transaction_support.to_csv(
        args.output_dir / "transaction_item_support.csv", index=False, encoding="utf-8-sig"
    )
    venue_rules.to_csv(args.output_dir / "association_rules.csv", index=False, encoding="utf-8-sig")
    dining_rules.to_csv(
        args.output_dir / "dining_combination_rules.csv", index=False, encoding="utf-8-sig"
    )
    q10_rules.to_csv(
        args.output_dir / "q10_food_to_venue_rules.csv", index=False, encoding="utf-8-sig"
    )
    q10_reverse_rules.to_csv(
        args.output_dir / "q10_venue_to_food_rules.csv", index=False, encoding="utf-8-sig"
    )
    q10_itemsets.to_csv(
        args.output_dir / "q10_food_venue_itemsets.csv", index=False, encoding="utf-8-sig"
    )
    q10_2itemsets.to_csv(
        args.output_dir / "q10_2itemsets.csv", index=False, encoding="utf-8-sig"
    )
    q10_3itemsets.to_csv(
        args.output_dir / "q10_3itemsets.csv", index=False, encoding="utf-8-sig"
    )
    q10_profiles.to_csv(
        args.output_dir / "q10_food_venue_profiles.csv", index=False, encoding="utf-8-sig"
    )
    q10_sensitivity.to_csv(
        args.output_dir / "q10_itemset_sensitivity.csv", index=False, encoding="utf-8-sig"
    )
    q10_exclusions.to_csv(
        args.output_dir / "q10_excluded_rows.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(
        [venue_rules, dining_rules, q10_rules, q10_reverse_rules], ignore_index=True
    ).to_csv(
        args.output_dir / "association_rules_all_views.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(args.output_dir / "rule_summary.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(
        args.output_dir / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig"
    )

    save_venue_rule_figure(venue_rules, args.output_dir / "venue_rule_lift.png")
    save_rule_scatter(venue_rules, args.output_dir / "association_support_confidence.png")
    save_sensitivity_figure(sensitivity, args.output_dir / "threshold_sensitivity.png")
    save_dining_figure(dining_rules, args.output_dir / "dining_combination_rules.png")
    save_dashboard(venue_rules, dining_rules, sensitivity, args.output_dir / "stage5_dashboard.png")
    save_q10_rule_figure(q10_rules, args.output_dir / "q10_food_to_venue_lift.png")
    save_q10_incremental_figure(
        q10_rules, args.output_dir / "q10_incremental_lift.png"
    )
    save_q10_heatmap(q10_profiles, args.output_dir / "q10_food_venue_heatmap.png")
    save_q10_sensitivity_figure(
        q10_sensitivity, args.output_dir / "q10_threshold_sensitivity.png"
    )

    write_report(
        args.output_dir / "stage5_association_report.md",
        source_rows=len(source),
        min_support_count=min_support_count,
        venue_rules=venue_rules,
        dining_rules=dining_rules,
        frequent_venue=frequent_venue,
        frequent_dining=frequent_dining,
        sensitivity=sensitivity,
        args=args,
    )
    write_slide_outline(
        args.output_dir / "stage5_slide_outline.md",
        venue_rules=venue_rules,
        dining_rules=dining_rules,
        sensitivity=sensitivity,
        args=args,
        source_rows=len(source),
    )
    write_q10_report(
        args.output_dir / "q10_food_venue_report.md",
        source_rows=len(q10_transactions),
        excluded_rows=len(q10_exclusions),
        min_support_count=min_support_count,
        q10_rules=q10_rules,
        q10_reverse_rules=q10_reverse_rules,
        q10_sensitivity=q10_sensitivity,
        args=args,
    )

    selected = sensitivity.loc[sensitivity["selected_threshold"]].iloc[0]
    manifest = {
        "dataset_label": "pilot-seeded synthetic simulation",
        "synthetic": True,
        "real_data_used": False,
        "input_file": str(args.input.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "input_sha256": file_sha256(args.input),
        "source_rows": int(len(source)),
        "transaction_counts": {
            VIEW_VENUE: int(len(venue_transactions)),
            VIEW_DINING: int(len(dining_transactions)),
            VIEW_Q10: int(len(q10_transactions)),
        },
        "algorithm": "custom Apriori level-wise candidate generation",
        "seed_reference": SEED,
        "thresholds": {
            "min_support": args.min_support,
            "min_support_count": int(min_support_count),
            "min_confidence": args.min_confidence,
            "min_lift": args.min_lift,
            "max_itemset_size": args.max_itemset_size,
        },
        "threshold_sensitivity": {
            "min_support_grid": list(SENSITIVITY_SUPPORTS),
            "min_confidence_grid": list(SENSITIVITY_CONFIDENCES),
            "selected_nonredundant_rules": int(selected["nonredundant_rules"]),
        },
        "frequent_itemsets": {
            VIEW_VENUE: int(len(frequent_venue)),
            VIEW_DINING: int(len(frequent_dining)),
            VIEW_Q10: int(len(frequent_q10)),
        },
        "rules": {
            VIEW_VENUE: int(len(venue_rules)),
            VIEW_DINING: int(len(dining_rules)),
            VIEW_Q10: int(len(q10_rules)),
            VIEW_Q10_REVERSE: int(len(q10_reverse_rules)),
            "total": int(len(venue_rules) + len(dining_rules) + len(q10_rules)),
        },
        "nonredundant_rules": {
            VIEW_VENUE: int((~venue_rules["is_redundant"]).sum()),
            VIEW_DINING: int((~dining_rules["is_redundant"]).sum()),
            VIEW_Q10: int((~q10_rules["is_redundant"]).sum()),
        },
        "consequent_baseline": {
            "venue=Campus": float(
                venue_rules.loc[
                    venue_rules["consequent"].eq("venue=Campus"), "consequent_support"
                ].iloc[0]
            ),
            "venue=Fu_Tai": float(
                venue_rules.loc[
                    venue_rules["consequent"].eq("venue=Fu_Tai"), "consequent_support"
                ].iloc[0]
            ),
        },
        "q10_data_boundary": {
            "valid_transactions": int(len(q10_transactions)),
            "excluded_transactions": int(len(q10_exclusions)),
            "required_q10_item_count": [2, 4],
            "exclusion_file": "q10_excluded_rows.csv",
        },
        "q10_itemset_summary": {
            "two_itemsets": int(len(q10_2itemsets)),
            "three_itemsets": int(len(q10_3itemsets)),
            "nonredundant_single_food_rules": int(
                q10_rules.loc[
                    (~q10_rules["is_redundant"]) & q10_rules["food_count"].eq(1)
                ].shape[0]
            ),
            "nonredundant_food_pair_rules": int(
                q10_rules.loc[
                    (~q10_rules["is_redundant"]) & q10_rules["food_count"].eq(2)
                ].shape[0]
            ),
            "positive_increment_pairs": int(
                q10_rules.loc[
                    (~q10_rules["is_redundant"])
                    & q10_rules["food_count"].eq(2)
                    & q10_rules["incremental_lift"].gt(0.01)
                ].shape[0]
            ),
        },
        "q10_threshold_sensitivity": {
            "min_support_grid": list(Q10_SENSITIVITY_SUPPORTS),
            "min_confidence_grid": list(Q10_SENSITIVITY_CONFIDENCES),
            "selected_nonredundant_rules": int(
                q10_sensitivity.loc[
                    q10_sensitivity["selected_threshold"], "nonredundant_rules"
                ].iloc[0]
            ),
        },
        "feature_policy": {
            "venue_antecedent_excludes": [
                "order_*",
                "satisfaction_*",
                "meal_spend_*",
                "comment",
                "identifiers",
                "timestamps",
            ],
            "dining_view_excludes": ["venue_group", "venue-derived fields"],
            "q10_view": "Q10 food/drink item flags plus venue_group only",
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": (
            "Descriptive synthetic association rules; not causal, not observed student "
            "opinion, and not population evidence."
        ),
    }
    (args.output_dir / "association_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
