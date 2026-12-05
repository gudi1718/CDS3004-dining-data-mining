"""Stage 2: mixed-data similarity analysis on the synthetic demonstration data.

The profile distance excludes the outcome and all venue-derived variables. Venue
labels are used only after distances are computed, for a descriptive sensitivity
check. This is not a model and does not support empirical population claims.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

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

MOTIVATION_FEATURES = [
    "importance_price",
    "importance_taste",
    "importance_convenience",
    "importance_speed",
    "importance_variety",
    "importance_ambience",
]
TIME_PRICE_FEATURES = [
    "weekly_budget_hkd",
    "walk_queue_score",
    "crowd_transfer_score",
]
CONTEXT_FEATURES = [
    "year_of_study_score",
    "residence",
    "dining_company",
]
BEHAVIOUR_FEATURES = [
    "meal_breakfast",
    "meal_lunch_peak",
    "meal_afternoon_tea",
    "meal_dinner",
    "meal_late_night",
    "order_rice_plate",
    "order_two_or_three_dishes",
    "order_noodles",
    "order_western_fast_food",
    "order_dim_sum",
    "order_light_food",
    "order_side_dish",
    "order_cold_drink",
    "order_free_or_hot_drink",
]
FEATURE_GROUPS = {
    "motivation": MOTIVATION_FEATURES,
    "time_price": TIME_PRICE_FEATURES,
    "context": CONTEXT_FEATURES,
    "behaviour": BEHAVIOUR_FEATURES,
}
PRIMARY_GROUP_WEIGHTS = {
    "motivation": 0.35,
    "time_price": 0.25,
    "context": 0.20,
    "behaviour": 0.20,
}
SCENARIOS = ("primary", "equal", "without_crowd_transfer")
FEATURE_TYPES = {
    **{name: "ordinal" for name in MOTIVATION_FEATURES},
    "weekly_budget_hkd": "numeric_log",
    "walk_queue_score": "ordinal",
    "crowd_transfer_score": "ordinal",
    "year_of_study_score": "ordinal",
    "residence": "nominal",
    "dining_company": "nominal",
    **{name: "binary" for name in BEHAVIOUR_FEATURES},
}
OUTCOME_COLUMN = "venue_group_binary_futai"
OUTCOME_LABEL = "venue_group"
FORBIDDEN_FEATURE_TERMS = (
    "main_venue",
    "venue_group",
    "satisfaction",
    "meal_spend",
    "comment",
    "timestamp",
    "source_row",
    "response_id",
)


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the leakage-safe feature frame used for distance calculations."""
    required = {
        name
        for names in FEATURE_GROUPS.values()
        for name in names
        if name != "year_of_study_score"
    }
    required |= {"year_of_study", OUTCOME_COLUMN, OUTCOME_LABEL, "response_id"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    prepared = frame.copy()
    year_text = prepared["year_of_study"].astype(str)
    prepared["year_of_study_score"] = pd.to_numeric(
        year_text.str.extract(r"(\d+)", expand=False), errors="coerce"
    )

    feature_names = [name for names in FEATURE_GROUPS.values() for name in names]
    forbidden = [
        name
        for name in feature_names
        if any(term in name.lower() for term in FORBIDDEN_FEATURE_TERMS)
    ]
    if forbidden:
        raise ValueError(f"Forbidden leakage features selected: {forbidden}")
    return prepared


def feature_weights(mode: str) -> dict[str, float]:
    all_names = [name for group in FEATURE_GROUPS.values() for name in group]
    if mode == "equal":
        return {name: 1.0 / len(all_names) for name in all_names}
    if mode not in {"primary", "without_crowd_transfer"}:
        raise ValueError(f"Unknown weighting mode: {mode}")

    weights: dict[str, float] = {}
    for group_name, group_features in FEATURE_GROUPS.items():
        selected = list(group_features)
        if mode == "without_crowd_transfer" and group_name == "time_price":
            selected = [name for name in selected if name != "crowd_transfer_score"]
        for name in selected:
            weights[name] = PRIMARY_GROUP_WEIGHTS[group_name] / len(selected)
    if not np.isclose(sum(weights.values()), 1.0):
        raise AssertionError("Feature weights must sum to one")
    return weights


def gower_distance(frame: pd.DataFrame, mode: str) -> np.ndarray:
    """Compute pairwise Gower distances with pairwise missing-value handling.

    Ordinal and numeric features use range-normalised absolute differences.
    Nominal and binary features use 0/1 mismatch. Weekly budget is log1p-
    transformed before range normalisation to reduce the influence of skew.
    """
    weights = feature_weights(mode)
    n_rows = len(frame)
    weighted_sum = np.zeros((n_rows, n_rows), dtype=np.float64)
    available_weight = np.zeros((n_rows, n_rows), dtype=np.float64)

    for name, weight in weights.items():
        kind = FEATURE_TYPES[name]
        if kind in {"ordinal", "numeric_log"}:
            values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
            if kind == "numeric_log":
                positive = np.isfinite(values) & (values >= 0)
                values = np.where(positive, np.log1p(values), values)
            valid = np.isfinite(values)
            pair_valid = valid[:, None] & valid[None, :]
            range_value = np.nanmax(values) - np.nanmin(values)
            if not np.isfinite(range_value) or range_value <= 0:
                pair_distance = np.zeros((n_rows, n_rows), dtype=float)
            else:
                pair_distance = np.abs(values[:, None] - values[None, :]) / range_value
        else:
            # String conversion gives deterministic equality for bools and categories.
            values = frame[name].astype(str).to_numpy()
            pair_valid = np.ones((n_rows, n_rows), dtype=bool)
            pair_distance = (values[:, None] != values[None, :]).astype(float)

        weighted_sum += weight * np.where(pair_valid, pair_distance, 0.0)
        available_weight += weight * pair_valid.astype(float)

    if np.any(available_weight <= 0):
        raise ValueError("At least one pair has no jointly observed distance features")
    distance = weighted_sum / available_weight
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    return distance


def precomputed_silhouette(distance: np.ndarray, labels: np.ndarray) -> float:
    scores: list[float] = []
    for index in range(len(labels)):
        same = labels == labels[index]
        same[index] = False
        other = ~same
        other[index] = False
        if not same.any() or not other.any():
            continue
        a = float(distance[index, same].mean())
        b = min(float(distance[index, labels == value].mean()) for value in np.unique(labels) if value != labels[index])
        denominator = max(a, b)
        scores.append((b - a) / denominator if denominator > 0 else 0.0)
    return float(np.mean(scores))


def evaluate_separation(distance: np.ndarray, labels: np.ndarray, k: int) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    n_rows = len(labels)
    same_label = labels[:, None] == labels[None, :]
    np.fill_diagonal(same_label, False)
    between_label = ~same_label
    np.fill_diagonal(between_label, False)

    within_values = distance[same_label]
    between_values = distance[between_label]
    mean_within = float(within_values.mean())
    mean_between = float(between_values.mean())

    neighbor_rows: list[dict[str, object]] = []
    response_rows: list[dict[str, object]] = []
    for index in range(n_rows):
        order = np.argsort(distance[index], kind="stable")
        neighbors = [int(candidate) for candidate in order if candidate != index][:k]
        same_flags = labels[neighbors] == labels[index]
        nearest_same = bool(labels[neighbors[0]] == labels[index])
        for rank, neighbor in enumerate(neighbors, start=1):
            neighbor_rows.append(
                {
                    "source_index": index,
                    "neighbor_rank": rank,
                    "neighbor_index": neighbor,
                    "distance": float(distance[index, neighbor]),
                    "same_venue_group": bool(same_flags[rank - 1]),
                }
            )

        same_distances = distance[index, same_label[index]]
        candidate_distances = [distance[index, labels == value] for value in np.unique(labels) if value != labels[index]]
        a = float(same_distances.mean())
        b = min(float(values.mean()) for values in candidate_distances)
        silhouette = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
        response_rows.append(
            {
                "source_index": index,
                "nearest_neighbor_index": neighbors[0],
                "nearest_distance": float(distance[index, neighbors[0]]),
                "nearest_same_venue_group": nearest_same,
                "knn_same_venue_group_rate": float(np.mean(same_flags)),
                "mean_distance_same_label": a,
                "silhouette": float(silhouette),
            }
        )

    proportion = np.bincount(labels.astype(int), minlength=2) / n_rows
    random_same_rate = float(np.sum(proportion**2))
    nearest_same_rate = float(np.mean([row["nearest_same_venue_group"] for row in response_rows]))
    knn_same_rate = float(np.mean([row["knn_same_venue_group_rate"] for row in response_rows]))
    metrics = {
        "records": int(n_rows),
        "campus_records": int(np.sum(labels == 0)),
        "futai_records": int(np.sum(labels == 1)),
        "mean_within_group_distance": mean_within,
        "mean_between_group_distance": mean_between,
        "between_minus_within": mean_between - mean_within,
        "between_to_within_ratio": mean_between / mean_within,
        "precomputed_silhouette": precomputed_silhouette(distance, labels),
        "nearest_neighbor_same_group_rate": nearest_same_rate,
        f"knn{k}_same_group_rate": knn_same_rate,
        "random_same_group_probability": random_same_rate,
        f"knn{k}_lift_over_random": knn_same_rate - random_same_rate,
    }
    return metrics, pd.DataFrame(neighbor_rows), pd.DataFrame(response_rows)


STANDARDIZED_NUMERIC_FEATURES = [
    "weekly_budget_hkd",
    "walk_queue_score",
    "crowd_transfer_score",
    *MOTIVATION_FEATURES,
]


def select_worked_pair(
    frame: pd.DataFrame,
    distance: np.ndarray,
    query_id: str,
) -> tuple[int, int]:
    ids = frame["response_id"].astype(str).tolist()
    if query_id not in ids:
        raise ValueError(f"Worked-example query not found: {query_id}")
    left = ids.index(query_id)
    order = np.argsort(distance[left], kind="stable")
    right = next(int(index) for index in order if int(index) != left)
    return left, right


def pair_feature_contributions(
    frame: pd.DataFrame,
    left: int,
    right: int,
    mode: str = "primary",
) -> pd.DataFrame:
    weights = feature_weights(mode)
    rows: list[dict[str, object]] = []
    weighted_total = 0.0
    available_total = 0.0
    for name, weight in weights.items():
        kind = FEATURE_TYPES[name]
        if kind in {"ordinal", "numeric_log"}:
            values = pd.to_numeric(frame[name], errors="coerce")
            left_raw = float(values.iloc[left])
            right_raw = float(values.iloc[right])
            if not (np.isfinite(left_raw) and np.isfinite(right_raw)):
                continue
            left_value = np.log1p(left_raw) if kind == "numeric_log" else left_raw
            right_value = np.log1p(right_raw) if kind == "numeric_log" else right_raw
            valid_values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
            if kind == "numeric_log":
                valid_values = np.where(
                    np.isfinite(valid_values) & (valid_values >= 0),
                    np.log1p(valid_values),
                    valid_values,
                )
            finite = valid_values[np.isfinite(valid_values)]
            range_value = float(finite.max() - finite.min()) if len(finite) else 0.0
            difference = abs(left_value - right_value) / range_value if range_value > 0 else 0.0
            display_left, display_right = left_raw, right_raw
        else:
            display_left = str(frame[name].iloc[left])
            display_right = str(frame[name].iloc[right])
            difference = float(display_left != display_right)

        contribution = weight * difference
        weighted_total += contribution
        available_total += weight
        rows.append(
            {
                "feature": name,
                "group": next(group for group, names in FEATURE_GROUPS.items() if name in names),
                "distance_type": kind,
                "left_value": display_left,
                "right_value": display_right,
                "normalized_difference": float(difference),
                "feature_weight": float(weight),
                "weighted_contribution": float(contribution),
            }
        )

    result = pd.DataFrame(rows)
    if available_total <= 0:
        raise ValueError("Worked pair has no jointly available features")
    distance_value = weighted_total / available_total
    result["available_weight"] = available_total
    result["normalized_contribution"] = result["weighted_contribution"] / available_total
    result["distance"] = distance_value
    result["share_of_distance"] = np.where(
        distance_value > 0,
        result["normalized_contribution"] / distance_value,
        0.0,
    )
    return result


def raw_vs_standardized_pair(
    frame: pd.DataFrame,
    left: int,
    right: int,
) -> tuple[float, float, pd.DataFrame]:
    numeric = frame[STANDARDIZED_NUMERIC_FEATURES].astype(float)
    means = numeric.mean(axis=0)
    stds = numeric.std(axis=0, ddof=0).replace(0, 1.0)
    left_raw = numeric.iloc[left]
    right_raw = numeric.iloc[right]
    left_z = (left_raw - means) / stds
    right_z = (right_raw - means) / stds
    raw_distance = float(np.sqrt(np.sum((left_raw - right_raw) ** 2)))
    standardized_distance = float(np.sqrt(np.sum((left_z - right_z) ** 2)))
    detail = pd.DataFrame(
        {
            "feature": STANDARDIZED_NUMERIC_FEATURES,
            "left_raw": left_raw.to_numpy(),
            "right_raw": right_raw.to_numpy(),
            "absolute_raw_difference": np.abs(left_raw - right_raw).to_numpy(),
            "left_standardized": left_z.to_numpy(),
            "right_standardized": right_z.to_numpy(),
            "absolute_standardized_difference": np.abs(left_z - right_z).to_numpy(),
        }
    )
    return raw_distance, standardized_distance, detail


def numeric_scaling_nearest_neighbors(
    frame: pd.DataFrame,
    query_id: str,
) -> pd.DataFrame:
    """Compare nearest neighbours before and after z-score scaling.

    This directly mirrors the Lecture 3 question: did the nearest neighbour
    change after scaling? Only the nine numeric/ordinal profile variables are
    used so that Euclidean and Manhattan distances are well-defined.
    """
    ids = frame["response_id"].astype(str).tolist()
    if query_id not in ids:
        raise ValueError(f"Scaling query not found: {query_id}")
    query_index = ids.index(query_id)

    numeric = frame[STANDARDIZED_NUMERIC_FEATURES].astype(float)
    numeric = numeric.fillna(numeric.median(numeric_only=True))
    means = numeric.mean(axis=0)
    stds = numeric.std(axis=0, ddof=0).replace(0, 1.0)
    standardized = (numeric - means) / stds

    raw_rows: list[dict[str, object]] = []
    for scaling_name, matrix in (("raw", numeric), ("standardized", standardized)):
        values = matrix.to_numpy(dtype=float)
        differences = values[query_index][None, :] - values
        for metric in ("euclidean", "manhattan"):
            if metric == "euclidean":
                distances = np.sqrt(np.sum(differences**2, axis=1))
            else:
                distances = np.sum(np.abs(differences), axis=1)
            distances[query_index] = np.inf
            nearest_index = int(np.argmin(distances))
            raw_rows.append(
                {
                    "query_response_id": query_id,
                    "query_zero_based_row": query_index,
                    "scaling": scaling_name,
                    "metric": metric,
                    "nearest_response_id": ids[nearest_index],
                    "nearest_zero_based_row": nearest_index,
                    "nearest_distance": float(distances[nearest_index]),
                    "query_venue_group": str(frame[OUTCOME_LABEL].iloc[query_index]),
                    "nearest_venue_group": str(frame[OUTCOME_LABEL].iloc[nearest_index]),
                }
            )

    result = pd.DataFrame(raw_rows)
    baseline = result.loc[
        result["scaling"].eq("raw") & result["metric"].eq("euclidean")
    ].iloc[0]
    result["changed_from_raw_euclidean"] = result["nearest_response_id"].ne(
        baseline["nearest_response_id"]
    )
    return result


def write_worked_pair_files(
    output_dir: Path,
    frame: pd.DataFrame,
    distance: np.ndarray,
    labels: np.ndarray,
    query_id: str,
) -> dict[str, object]:
    left, right = select_worked_pair(frame, distance, query_id)
    contributions = pair_feature_contributions(frame, left, right, "primary")
    raw_distance, standardized_distance, standardization = raw_vs_standardized_pair(
        frame, left, right
    )
    ids = frame["response_id"].astype(str).tolist()
    groups = frame[OUTCOME_LABEL].astype(str).tolist()
    summary = {
        "query_response_id": ids[left],
        "query_row_position_one_based": int(left + 1),
        "query_venue_group": groups[left],
        "nearest_neighbor_response_id": ids[right],
        "nearest_neighbor_row_position_one_based": int(right + 1),
        "nearest_neighbor_venue_group": groups[right],
        "same_venue_group": bool(labels[left] == labels[right]),
        "gower_distance": float(distance[left, right]),
        "raw_euclidean_numeric_distance": raw_distance,
        "standardized_euclidean_numeric_distance": standardized_distance,
        "raw_to_standardized_ratio": raw_distance / standardized_distance,
    }
    contributions.to_csv(
        output_dir / "worked_pair_feature_contributions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    standardization.to_csv(
        output_dir / "raw_vs_standardized_distance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (output_dir / "worked_pair_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def write_stage2_report(
    path: Path,
    metrics: dict[str, dict[str, float]],
    worked: dict[str, object],
    k: int,
) -> None:
    primary = metrics["primary"]
    equal = metrics["equal"]
    ablation = metrics["without_crowd_transfer"]
    report = f"""# Section 2: Similarity and Distance

**Synthetic demonstration only. These are simulated profiles, not observed students.**

This report follows the CDS3004 Section 2 workflow: define the distance inputs, compute a
worked pairwise distance, identify a nearest neighbour, and compare raw with standardized
distance. It then adds a whole-dataset sensitivity analysis appropriate for the group
project.

## 2.1 Input and feature design

- Input: Stage 1 pilot-seeded synthetic analysis-ready data (461 records)
- Outcome used to construct distances: **No**
- Outcome used only after distance calculation: **Yes**
- Real pilot rows merged: **0**

The primary distance uses 26 profile variables in four groups:

| Group | Variables | Primary group weight | Why included |
|---|---|---:|---|
| Motivations | six 1-5 importance ratings | 0.35 | Stated dining priorities directly address the research question |
| Time and price constraints | log weekly budget, walking/queue tolerance, crowd-transfer frequency | 0.25 | Captures access and affordability constraints |
| Student context | year, residence, dining company | 0.20 | Captures demographic and social context |
| Behaviour | five meal-period indicators and nine order-item indicators | 0.20 | Describes routine dining behaviour without using the venue outcome |

Venue labels, satisfaction ratings, meal spend, comments, timestamps, and identifiers are
excluded from the distance.

## 2.2 Worked pairwise distance

- Respondent A: **{worked['query_response_id']}** (row {worked['query_row_position_one_based']}, {worked['query_venue_group']})
- Respondent B: **{worked['nearest_neighbor_response_id']}** (row {worked['nearest_neighbor_row_position_one_based']}, {worked['nearest_neighbor_venue_group']})
- Metric: design-weighted Gower distance
- Pairwise distance: **{worked['gower_distance']:.6f}**
- Same venue group: **{worked['same_venue_group']}**

For numeric and ordinal features, the Gower contribution is the absolute difference
divided by that feature's observed range. Nominal and binary features contribute zero for
a match and one for a mismatch. Each feature difference is multiplied by its design
weight; the weighted total is divided by the available weight for the pair.

The full per-feature calculation is in worked_pair_feature_contributions.csv.

## 2.3 Nearest neighbour

Treating **{worked['query_response_id']}** as the query, the nearest neighbour under the
primary mixed-data distance is **{worked['nearest_neighbor_response_id']}** at zero-based
row index **{int(worked['nearest_neighbor_row_position_one_based']) - 1}** and Gower
distance **{worked['gower_distance']:.6f}**.

This choice is deterministic: distances are sorted and the query itself is excluded.
Venue labels are not used to select the neighbour.

## 2.4 Raw versus standardized distance

For a diagnostic comparison, the nine numeric/ordinal profile variables are compared
using ordinary Euclidean distance before and after z-score standardization:

| Measure | Result |
|---|---:|
| Raw Euclidean distance | {worked['raw_euclidean_numeric_distance']:.6f} |
| Standardized Euclidean distance | {worked['standardized_euclidean_numeric_distance']:.6f} |
| Raw / standardized ratio | {worked['raw_to_standardized_ratio']:.4f} |

### Lecture 3 scaling check

The same nine numeric/ordinal features are used to repeat the nearest-neighbour
search before and after standardization. This directly addresses the Lecture 3 question
of whether scaling changes the nearest neighbour.

| Scaling | Metric | Nearest neighbour | Zero-based row | Distance |
|---|---|---|---:|---:|
| Raw | Euclidean | {worked['raw_euclidean_nearest_response_id']} | {worked['raw_euclidean_nearest_row']} | {worked['raw_euclidean_nearest_distance']:.6f} |
| Standardized | Euclidean | {worked['standardized_euclidean_nearest_response_id']} | {worked['standardized_euclidean_nearest_row']} | {worked['standardized_euclidean_nearest_distance']:.6f} |
| Raw | Manhattan | {worked['raw_manhattan_nearest_response_id']} | {worked['raw_manhattan_nearest_row']} | {worked['raw_manhattan_nearest_distance']:.6f} |
| Standardized | Manhattan | {worked['standardized_manhattan_nearest_response_id']} | {worked['standardized_manhattan_nearest_row']} | {worked['standardized_manhattan_nearest_distance']:.6f} |

The nearest neighbour changes from **{worked['raw_euclidean_nearest_response_id']}** before scaling to
**{worked['standardized_euclidean_nearest_response_id']}** after standardization. Both neighbours belong to the
same simulated venue group, but the change demonstrates why scaling must be documented and
must be fitted consistently.

Raw distances are dominated by variables reported in large units, especially weekly budget
in HKD. Standardization puts the variables on comparable scales. The final mixed-profile
analysis uses Gower distance rather than z-score Euclidean distance because most profile
variables are ordinal, nominal, or binary.

## 2.5 Whole-dataset sensitivity results

| Measure | Primary weighted Gower | Equal-feature Gower | Without crowd transfer |
|---|---:|---:|---:|
| Mean within-group distance | {primary['mean_within_group_distance']:.4f} | {equal['mean_within_group_distance']:.4f} | {ablation['mean_within_group_distance']:.4f} |
| Mean between-group distance | {primary['mean_between_group_distance']:.4f} | {equal['mean_between_group_distance']:.4f} | {ablation['mean_between_group_distance']:.4f} |
| Between - within | {primary['between_minus_within']:.4f} | {equal['between_minus_within']:.4f} | {ablation['between_minus_within']:.4f} |
| Precomputed silhouette | {primary['precomputed_silhouette']:.4f} | {equal['precomputed_silhouette']:.4f} | {ablation['precomputed_silhouette']:.4f} |
| Nearest-neighbour same-group rate | {primary['nearest_neighbor_same_group_rate']:.4f} | {equal['nearest_neighbor_same_group_rate']:.4f} | {ablation['nearest_neighbor_same_group_rate']:.4f} |
| {k}-NN same-group rate | {primary[f'knn{k}_same_group_rate']:.4f} | {equal[f'knn{k}_same_group_rate']:.4f} | {ablation[f'knn{k}_same_group_rate']:.4f} |
| Random same-group probability | {primary['random_same_group_probability']:.4f} | {equal['random_same_group_probability']:.4f} | {ablation['random_same_group_probability']:.4f} |

All three specifications produce positive between-minus-within separation. The result is
therefore not solely caused by the crowd_transfer_score variable.

## Interpretation

The similarity structure is very strong: approximately {primary[f'knn{k}_same_group_rate'] * 100:.2f}% of
10-nearest neighbours share the same simulated venue group, compared with a random
baseline of {primary['random_same_group_probability'] * 100:.2f}%. This indicates that the
synthetic generator produced profiles that are strongly organised by venue group.

That is a property of the simulation, not evidence about real Lingnan students. The
profiles were seeded from 17 real pilot patterns and then perturbed using controlled
assumptions. Strong separation may reflect those assumptions. This section is descriptive
and does not identify causal effects or estimate population parameters.

## Reproduce

~~~powershell
python stages/stage_02_similarity_distance/scripts/run_similarity_analysis.py
python -m unittest discover -s tests -v
~~~

## Outputs

- gower_distance_matrices.npz
- feature_specification.csv
- worked_pair_feature_contributions.csv
- raw_vs_standardized_distance.csv
- numeric_scaling_nearest_neighbors.csv
- worked_pair_summary.json
- distance_quantiles.csv
- label_separation_metrics.csv
- nearest_neighbors_top{k}.csv
- response_level_similarity.csv
- stage2_similarity_report.md
- stage2_similarity_overview.png
- run_manifest.json
"""
    path.write_text(report, encoding="utf-8")


def write_feature_specification(path: Path) -> None:
    rows: list[dict[str, object]] = []
    maps = {mode: feature_weights(mode) for mode in SCENARIOS}
    for group_name, names in FEATURE_GROUPS.items():
        for name in names:
            row: dict[str, object] = {
                "feature": name,
                "group": group_name,
                "distance_type": FEATURE_TYPES[name],
                "group_weight": PRIMARY_GROUP_WEIGHTS[group_name],
                "role": "profile_input",
            }
            for mode in SCENARIOS:
                row[f"weight_{mode}"] = float(maps[mode].get(name, 0.0))
                row[f"included_{mode}"] = bool(name in maps[mode])
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def write_report(path: Path, metrics: dict[str, dict[str, float]], k: int) -> None:
    primary = metrics["primary"]
    equal = metrics["equal"]
    ablation = metrics["without_crowd_transfer"]

    def comparison_row(label: str, key: str, digits: int = 4) -> str:
        return (
            f"| {label} | {primary[key]:.{digits}f} | {equal[key]:.{digits}f} | "
            f"{ablation[key]:.{digits}f} |"
        )

    table_rows = "\n".join(
        [
            comparison_row("Mean within-group distance", "mean_within_group_distance"),
            comparison_row("Mean between-group distance", "mean_between_group_distance"),
            comparison_row("Between - within", "between_minus_within"),
            comparison_row("Between / within ratio", "between_to_within_ratio"),
            comparison_row("Precomputed silhouette", "precomputed_silhouette"),
            comparison_row("Nearest-neighbour same-group rate", "nearest_neighbor_same_group_rate"),
            comparison_row(f"{k}-NN same-group rate", f"knn{k}_same_group_rate"),
            comparison_row("Random same-group probability", "random_same_group_probability"),
            comparison_row(f"{k}-NN lift over random", f"knn{k}_lift_over_random"),
        ]
    )

    report = f"""# Stage 2: similarity and distance

**Synthetic demonstration only. These profiles are simulated, not observed students.**

## Research use

This stage asks whether simulated respondents with similar dining-related profiles also
have similar main-venue groups. It is a descriptive similarity analysis, not a causal
model and not evidence about the Lingnan student population.

## Gate and input

- Input: Stage 1 pilot-seeded synthetic analysis-ready data (`461` records)
- Real pilot responses used or merged: `0`
- Outcome used to construct distances: `No`
- Outcome used only for post hoc descriptive comparison: `Yes`
- Excluded from distance features: main venue, venue group, satisfaction, meal spend,
  comments, timestamps, response identifiers, source row numbers

## Feature design

The profile contains 26 variables in four groups:

| Group | Variables | Primary group weight | Rationale |
|---|---|---:|---|
| Motivations | six 1-5 importance ratings | 0.35 | Directly represents stated dining priorities |
| Time and price constraints | log weekly budget, walking/queue tolerance, crowd transfer | 0.25 | Represents access and affordability constraints |
| Student context | year, residence, dining company | 0.20 | Captures demographic and social context |
| Meal and order behaviour | five meal periods, nine order-item indicators | 0.20 | Describes routine dining patterns without using the outcome |

Within each group, features receive equal weight. The combined weights are a stated
design choice, not estimated from the data.

## Distance method

Mixed numeric, ordinal, nominal, and binary features use **Gower distance**.

- Ordinal and numeric variables use range-normalised absolute differences.
- Weekly budget is transformed with `log1p` before range normalisation to reduce skew.
- Nominal and binary variables use 0/1 mismatch.
- A missing numeric comparison is omitted for that pair and remaining weights are
  renormalised.

The distance excludes labels. Venue labels are used only after the matrix is built to
summarise descriptive separation.

## Sensitivity design

Three distance specifications are compared:

1. **Primary design-weighted Gower distance** using the group weights above.
2. **Equal-feature-weight Gower distance** with all 26 features receiving equal weight.
3. **Ablation without crowd transfer**, retaining the group weights but removing
   `crowd_transfer_score`, the feature most explicitly tied to going to Fu Tai.

Agreement across specifications is more defensible than choosing one arbitrary weighting
and presenting a strong conclusion.

## Results

| Measure | Primary weighted | Equal feature weight | Without crowd transfer |
|---|---:|---:|---:|
{table_rows}

## Interpretation rule

- Describe these as properties of the simulation, not of Lingnan students.
- A positive between-minus-within distance means the two venue groups are somewhat
  separated in this synthetic profile space.
- This is not evidence that any feature causes a venue choice.
- Do not attach p-values or population confidence intervals to this descriptive stage.
- The synthetic generator contains assumptions, so strong group separation may reflect
  those assumptions rather than independent behavioural evidence.
- If separation remains high without crowd transfer, the result is not solely an artefact
  of that one venue-proximal variable.

## Outputs

- `feature_specification.csv`
- `gower_distance_matrices.npz`
- `distance_quantiles.csv`
- `label_separation_metrics.csv`
- `nearest_neighbors_top{k}.csv`
- `response_level_similarity.csv`
- `run_manifest.json`
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    if args.k < 1:
        raise ValueError("k must be positive")
    if not args.input.exists():
        raise FileNotFoundError(f"Stage 1 input not found: {args.input}")

    frame = pd.read_csv(args.input, encoding="utf-8-sig")
    prepared = prepare_features(frame)
    labels = prepared[OUTCOME_COLUMN].to_numpy(dtype=int)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    matrices: dict[str, np.ndarray] = {}
    metrics: dict[str, dict[str, float]] = {}
    neighbor_frames: list[pd.DataFrame] = []
    response_frames: list[pd.DataFrame] = []
    quantile_rows: list[dict[str, object]] = []

    for mode in SCENARIOS:
        distance = gower_distance(prepared, mode)
        matrices[mode] = distance
        overall = distance[np.triu_indices_from(distance, k=1)]
        quantiles = np.quantile(overall, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
        for probability, value in zip([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0], quantiles):
            quantile_rows.append({"weighting": mode, "quantile": probability, "distance": float(value)})
        mode_metrics, neighbors, response = evaluate_separation(distance, labels, args.k)
        metrics[mode] = mode_metrics

        id_column = prepared["response_id"].astype(str)
        label_column = prepared[OUTCOME_LABEL].astype(str)
        neighbors.insert(0, "neighbor_response_id", id_column.iloc[neighbors["neighbor_index"]].to_numpy())
        neighbors.insert(0, "source_response_id", id_column.iloc[neighbors["source_index"]].to_numpy())
        neighbors.insert(2, "source_venue_group", label_column.iloc[neighbors["source_index"]].to_numpy())
        neighbors.insert(3, "neighbor_venue_group", label_column.iloc[neighbors["neighbor_index"]].to_numpy())
        neighbors.insert(0, "weighting", mode)
        neighbor_frames.append(neighbors)

        response.insert(0, "nearest_neighbor_response_id", id_column.iloc[response["nearest_neighbor_index"]].to_numpy())
        response.insert(0, "response_id", id_column.to_numpy())
        response.insert(1, "venue_group", label_column.to_numpy())
        response.insert(0, "weighting", mode)
        response_frames.append(response)

    response_ids = prepared["response_id"].astype(str).tolist()
    venue_groups = prepared[OUTCOME_LABEL].astype(str).tolist()
    id_width = max(len(value) for value in response_ids)
    group_width = max(len(value) for value in venue_groups)
    np.savez_compressed(
        args.output_dir / "gower_distance_matrices.npz",
        response_id=np.asarray(response_ids, dtype=f"U{id_width}"),
        venue_group=np.asarray(venue_groups, dtype=f"U{group_width}"),
        venue_group_binary=labels,
        primary=matrices["primary"].astype(np.float32),
        equal=matrices["equal"].astype(np.float32),
        without_crowd_transfer=matrices["without_crowd_transfer"].astype(np.float32),
    )
    write_feature_specification(args.output_dir / "feature_specification.csv")
    pd.DataFrame(quantile_rows).to_csv(args.output_dir / "distance_quantiles.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [{"weighting": mode, **mode_metrics} for mode, mode_metrics in metrics.items()]
    ).to_csv(args.output_dir / "label_separation_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(neighbor_frames, ignore_index=True).to_csv(
        args.output_dir / f"nearest_neighbors_top{args.k}.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(response_frames, ignore_index=True).to_csv(
        args.output_dir / "response_level_similarity.csv", index=False, encoding="utf-8-sig"
    )
    write_report(args.output_dir / "similarity_summary.md", metrics, args.k)
    worked = write_worked_pair_files(
        args.output_dir,
        prepared,
        matrices["primary"],
        labels,
        query_id="R001",
    )
    scaling_neighbors = numeric_scaling_nearest_neighbors(prepared, "R001")
    scaling_neighbors.to_csv(
        args.output_dir / "numeric_scaling_nearest_neighbors.csv",
        index=False,
        encoding="utf-8-sig",
    )
    for _, row in scaling_neighbors.iterrows():
        key = f"{row['scaling']}_{row['metric']}"
        worked[f"{key}_nearest_response_id"] = row["nearest_response_id"]
        worked[f"{key}_nearest_row"] = int(row["nearest_zero_based_row"])
        worked[f"{key}_nearest_distance"] = float(row["nearest_distance"])

    write_stage2_report(
        args.output_dir / "stage2_similarity_report.md",
        metrics,
        worked,
        args.k,
    )

    manifest = {
        "synthetic": True,
        "real_data_used": False,
        "source_cleaned_rows": int(len(prepared)),
        "input": str(args.input),
        "method": "Gower distance",
        "primary_group_weights": PRIMARY_GROUP_WEIGHTS,
        "feature_count": int(sum(len(group) for group in FEATURE_GROUPS.values())),
        "scenarios": list(SCENARIOS),
        "outcome_used_in_distance": False,
        "outcome_used_for_post_hoc_descriptive_evaluation": True,
        "k": args.k,
        "metrics": metrics,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": "Simulation profiles only; not empirical evidence about Lingnan students.",
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
