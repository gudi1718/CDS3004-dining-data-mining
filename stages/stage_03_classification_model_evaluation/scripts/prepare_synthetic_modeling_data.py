"""Prepare a leakage-safe demonstration split from cleaned synthetic data.

This script performs stratified sampling and fits imputation/scaling on the training
partition only. It does not train a classifier and it does not touch real responses.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "stages"
    / "stage_01_data_quality_preprocessing"
    / "outputs"
    / "synthetic_demo"
    / "SYNTHETIC_500_analysis_ready.csv"
)
DEFAULT_OUTPUT_DIR = STAGE_ROOT / "outputs" / "synthetic_demo"

TARGET = "venue_group_binary_futai"
NUMERIC_FEATURES = [
    "weekly_budget_hkd",
    "walk_queue_score",
    "crowd_transfer_score",
    "importance_price",
    "importance_taste",
    "importance_convenience",
    "importance_speed",
    "importance_variety",
    "importance_ambience",
]
CATEGORICAL_FEATURES = [
    "year_of_study",
    "residence",
    "dining_company",
]
BOOLEAN_FEATURES = [
    "crowd_transfer_often",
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


def stratified_split(
    frame: pd.DataFrame,
    target: str,
    test_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for class_value in sorted(frame[target].dropna().unique()):
        class_positions = frame.index[frame[target].eq(class_value)].to_numpy(copy=True)
        rng.shuffle(class_positions)
        test_count = max(1, int(round(len(class_positions) * test_fraction)))
        test_indices.extend(int(position) for position in class_positions[:test_count])
        train_indices.extend(int(position) for position in class_positions[test_count:])
    train = frame.loc[sorted(train_indices)].copy().reset_index(drop=True)
    test = frame.loc[sorted(test_indices)].copy().reset_index(drop=True)
    return train, test


def fit_transform(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    numeric_medians = train_raw[NUMERIC_FEATURES].median(numeric_only=True)
    numeric_means = train_raw[NUMERIC_FEATURES].mean(numeric_only=True)
    numeric_stds = train_raw[NUMERIC_FEATURES].std(ddof=0, numeric_only=True).replace(0, 1)
    categorical_modes = {
        column: str(train_raw[column].mode(dropna=True).iloc[0])
        for column in CATEGORICAL_FEATURES
    }

    def transform(part: pd.DataFrame) -> pd.DataFrame:
        numeric = part[NUMERIC_FEATURES].astype(float).fillna(numeric_medians)
        numeric = (numeric - numeric_means) / numeric_stds
        numeric.columns = [f"num__{column}" for column in numeric.columns]

        categorical = part[CATEGORICAL_FEATURES].copy()
        for column, mode in categorical_modes.items():
            categorical[column] = categorical[column].fillna(mode).astype(str)
        categorical = pd.get_dummies(
            categorical,
            columns=CATEGORICAL_FEATURES,
            dtype=float,
        )

        booleans = part[BOOLEAN_FEATURES].fillna(False).astype(float)
        booleans.columns = [f"bool__{column}" for column in booleans.columns]
        return pd.concat([numeric, categorical, booleans], axis=1)

    train_features = transform(train_raw)
    test_features = transform(test_raw)
    test_features = test_features.reindex(columns=train_features.columns, fill_value=0.0)

    parameters = {
        "numeric_medians": {key: float(value) for key, value in numeric_medians.items()},
        "numeric_means": {key: float(value) for key, value in numeric_means.items()},
        "numeric_std_devs": {key: float(value) for key, value in numeric_stds.items()},
        "categorical_modes": categorical_modes,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "boolean_features": BOOLEAN_FEATURES,
        "transformed_feature_names": list(train_features.columns),
    }
    return train_features, test_features, parameters


def write_report(
    path: Path,
    source: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    parameters: dict[str, object],
) -> None:
    train_counts = train[TARGET].value_counts().sort_index()
    test_counts = test[TARGET].value_counts().sort_index()
    report = f"""# Synthetic modelling-data preparation

**Synthetic demonstration only. Do not interpret these rows as observed students.**

## Input

- Source: Stage 1 cleaned synthetic dataset
- Cleaned cases available: **{len(source)}**
- Excluded cases are documented in the corresponding Stage 1 cleaning output.
- Target: {TARGET}
  - 0 = Campus main venue
  - 1 = Fu Tai main venue

## Stratified sample split

- Training rows: **{len(train)}**
- Test rows: **{len(test)}**
- Training outcome counts: Campus={int(train_counts.get(0, 0))}, Fu Tai={int(train_counts.get(1, 0))}
- Test outcome counts: Campus={int(test_counts.get(0, 0))}, Fu Tai={int(test_counts.get(1, 0))}
- Split performed before imputation and scaling.

## Preprocessing fitted on training data only

Numeric imputation medians:

{json.dumps(parameters["numeric_medians"], ensure_ascii=False, indent=2)}

Categorical modes:

{json.dumps(parameters["categorical_modes"], ensure_ascii=False, indent=2)}

The test partition was transformed with the training means, standard deviations, medians,
and category columns. No test statistic was used to fit a transformation.

## Feature policy

Included:

- weekly budget
- walking/queue tolerance
- crowd-transfer frequency
- six stated importance factors
- year, residence, dining company
- meal-period indicators
- order-item indicators

Deliberately excluded from predictive features:

- exact main venue labels and venue group
- campus/Fu Tai satisfaction ratings
- satisfaction gap
- meal spend, because it is plausibly a consequence of venue choice
- comments
- timestamps and source identifiers

## Important caution

The synthetic generator produced cases from pilot-seeded perturbations and controlled
assumptions. A classifier trained on this dataset can recover patterns built into the
simulation, but that is not evidence about real Lingnan students.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=3004)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Cleaned synthetic input not found: {args.input}. Run the Stage 1 benchmark first."
        )
    if not 0.1 <= args.test_fraction <= 0.4:
        raise ValueError("test-fraction must be between 0.10 and 0.40")

    source = pd.read_csv(args.input, encoding="utf-8-sig")
    missing = [
        column
        for column in [TARGET, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *BOOLEAN_FEATURES]
        if column not in source.columns
    ]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    train_raw, test_raw = stratified_split(
        source,
        TARGET,
        args.test_fraction,
        args.seed,
    )
    train_x, test_x, parameters = fit_transform(train_raw, test_raw)
    train_y = train_raw[[TARGET]].astype(int)
    test_y = test_raw[[TARGET]].astype(int)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_raw.to_csv(args.output_dir / "train_split_raw_audit.csv", index=False, encoding="utf-8-sig")
    test_raw.to_csv(args.output_dir / "test_split_raw_audit.csv", index=False, encoding="utf-8-sig")
    train_x.to_csv(args.output_dir / "X_train_scaled.csv", index=False, encoding="utf-8-sig")
    test_x.to_csv(args.output_dir / "X_test_scaled.csv", index=False, encoding="utf-8-sig")
    train_y.to_csv(args.output_dir / "y_train.csv", index=False, encoding="utf-8-sig")
    test_y.to_csv(args.output_dir / "y_test.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "preprocessing_parameters.json").write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path = args.output_dir / "modeling_data_summary.md"
    write_report(report_path, source, train_raw, test_raw, parameters)

    manifest = {
        "synthetic": True,
        "real_data_used": False,
        "source_cleaned_rows": len(source),
        "train_rows": len(train_raw),
        "test_rows": len(test_raw),
        "target": TARGET,
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "imputation_fitted_on": "training only",
        "scaling_fitted_on": "training only",
        "transformed_features": len(train_x.columns),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": "Simulation data only; not empirical evidence about Lingnan students.",
    }
    (args.output_dir / "modeling_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Training matrix: {args.output_dir / 'X_train_scaled.csv'}")
    print(f"Test matrix: {args.output_dir / 'X_test_scaled.csv'}")
    print(f"Summary: {report_path}")


if __name__ == "__main__":
    main()
