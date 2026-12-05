"""Train and evaluate classification models on the synthetic pilot-seeded data.

The modelling protocol follows Lectures 4-7:

* Define X and the binary class label y.
* Hold out the pre-existing stratified test split.
* Compare candidate decision trees using stratified 5-fold CV.
* Refit the selected tree on the full training set and evaluate once on test.
* Compare Decision Tree, k-NN, and SVM using the fair-comparison workflow in Lecture 7.
* Keep a majority-class dummy baseline only as a reference point.

All preprocessing is fitted inside each CV fold through a scikit-learn Pipeline.
The test set is never used for hyperparameter selection.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = "Microsoft YaHei"
matplotlib.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = STAGE_ROOT / "outputs" / "pilot_seeded_demo"
DEFAULT_TRAIN = DEFAULT_OUTPUT_DIR / "train_split_raw_audit.csv"
DEFAULT_TEST = DEFAULT_OUTPUT_DIR / "test_split_raw_audit.csv"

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
FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *BOOLEAN_FEATURES]
EXCLUDED = [
    "response_id",
    "source_row_number",
    "response_timestamp_original",
    "response_timestamp",
    "main_venue",
    "main_venue_group",
    "venue_group",
    "satisfaction_campus",
    "satisfaction_futai",
    "satisfaction_gap_futai_minus_campus",
    "meal_spend_hkd",
    "meal_spend_missing",
    "comment",
]
SEED = 3004
N_SPLITS = 5
POSITIVE_LABEL = 0
POSITIVE_CLASS = "Campus"
METRIC_KEYS = ("accuracy", "precision", "sensitivity", "f1", "roc_auc")


def build_preprocessor(numeric_scaler: str | None = "standard") -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if numeric_scaler == "standard":
        numeric_steps.append(("scaler", StandardScaler()))
    elif numeric_scaler == "minmax":
        numeric_steps.append(("scaler", MinMaxScaler()))
    elif numeric_scaler is not None:
        raise ValueError(f"Unknown numeric_scaler: {numeric_scaler}")
    numeric = Pipeline(steps=numeric_steps)
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    boolean = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
            ("bool", boolean, BOOLEAN_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(model: Any, numeric_scaler: str | None = "standard") -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(numeric_scaler)),
            ("model", model),
        ]
    )


def read_split(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in [TARGET, *FEATURES] if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    if TARGET not in frame.columns:
        raise ValueError(f"Target missing from {path}")
    return frame


def prepare_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = frame[FEATURES].copy()
    for column in BOOLEAN_FEATURES:
        features[column] = (
            features[column]
            .astype("boolean")
            .astype("Int64")
            .astype(float)
        )
    target = frame[TARGET].astype(int)
    return features, target


def cross_validate_candidate(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    metadata: dict[str, Any],
    complexity: int,
) -> dict[str, Any]:
    scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": make_scorer(
                precision_score,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            ),
            "sensitivity": make_scorer(
                recall_score,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            ),
            "f1": make_scorer(
                f1_score,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            ),
            "roc_auc": "roc_auc",
        },
        n_jobs=-1,
        error_score="raise",
        return_train_score=False,
    )
    row: dict[str, Any] = dict(metadata)
    row["complexity"] = complexity
    for key in METRIC_KEYS:
        values = np.asarray(scores[f"test_{key}"], dtype=float)
        row[f"cv_{key}_mean"] = float(values.mean())
        row[f"cv_{key}_std"] = float(values.std(ddof=0))
        for fold_index, value in enumerate(values, start=1):
            row[f"fold_{fold_index}_{key}"] = float(value)
    return row


def select_best(frame: pd.DataFrame) -> pd.Series:
    """Select by mean CV accuracy, then F1, sensitivity, and lower complexity."""
    ordered = frame.sort_values(
        by=[
            "cv_accuracy_mean",
            "cv_f1_mean",
            "cv_sensitivity_mean",
            "complexity",
        ],
        ascending=[False, False, False, True],
        kind="stable",
    )
    return ordered.iloc[0]


def evaluate_test(
    model_name: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    response_ids: pd.Series,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, Pipeline]:
    fitted = clone(pipeline).fit(x_train, y_train)
    model = fitted.named_steps["model"]
    classes = list(model.classes_)
    positive_index = classes.index(POSITIVE_LABEL)
    predictions = fitted.predict(x_test)
    if hasattr(model, "predict_proba"):
        scores = np.asarray(fitted.predict_proba(x_test))[:, positive_index]
        score_type = "probability"
    elif hasattr(model, "decision_function"):
        decision = np.asarray(fitted.decision_function(x_test), dtype=float)
        if decision.ndim == 1:
            # Binary SVM scores the class in classes_[1]. Flip the sign when the
            # requested positive class is classes_[0].
            scores = decision if positive_index == 1 else -decision
        else:
            scores = decision[:, positive_index]
        score_type = "decision_function"
    else:
        scores = predictions.astype(float)
        score_type = "predicted_label"
    metrics = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "sensitivity": float(
            recall_score(
                y_test,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "roc_auc": float(roc_auc_score((y_test == POSITIVE_LABEL).astype(int), scores)),
    }
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Campus", "Fu Tai"],
        output_dict=True,
        zero_division=0,
    )
    report_rows = []
    for label, values in report.items():
        if not isinstance(values, dict):
            continue
        report_rows.append(
            {
                "model": model_name,
                "label": label,
                **{key: float(value) for key, value in values.items()},
            }
        )
    confusion = confusion_matrix(y_test, predictions, labels=[0, 1])
    predictions_frame = pd.DataFrame(
        {
            "response_id": response_ids.astype(str).to_numpy(),
            "true_label": y_test.to_numpy(dtype=int),
            "predicted_label": predictions.astype(int),
            "score_campus": scores,
            "score_type": score_type,
            "model": model_name,
        }
    )
    confusion_frame = pd.DataFrame(
        confusion,
        index=["true_campus", "true_futai"],
        columns=["pred_campus", "pred_futai"],
    )
    return metrics, pd.DataFrame(report_rows), predictions_frame, fitted


def write_report(
    path: Path,
    train: pd.DataFrame,
    test: pd.DataFrame,
    tree_cv: pd.DataFrame,
    knn_cv: pd.DataFrame,
    svm_cv: pd.DataFrame,
    selected_tree: pd.Series,
    selected_knn: pd.Series,
    selected_svm: pd.Series,
    test_metrics: pd.DataFrame,
    confusion_tables: dict[str, pd.DataFrame],
    feature_importance: pd.DataFrame,
) -> None:
    display_names = {
        "selected_decision_tree": "Decision Tree",
        "selected_knn": "k-NN",
        "selected_svm": "SVM",
        "dummy_baseline": "Majority baseline",
    }
    metric_table = test_metrics.copy()
    metric_table["model"] = metric_table["model"].map(display_names).fillna(metric_table["model"])
    for column in ["accuracy", "precision", "sensitivity", "f1_score", "roc_auc"]:
        metric_table[column] = metric_table[column].map(lambda value: f"{value:.4f}")
    metric_rows = "\n".join(
        "| {model} | {accuracy} | {precision} | {sensitivity} | {f1_score} | {roc_auc} |".format(**row)
        for row in metric_table.to_dict("records")
    )
    top_features = feature_importance.head(12)
    feature_rows = "\n".join(
        f"| {row.feature} | {row.importance:.4f} |"
        for row in top_features.itertuples(index=False)
    )
    confusion_text = ""
    for name, table in confusion_tables.items():
        headers = [""] + [str(column) for column in table.columns]
        rows = []
        for index, row in table.iterrows():
            rows.append("| " + " | ".join([str(index), *[str(int(value)) for value in row]]) + " |")
        confusion_text += (
            f"### {display_names.get(name, name)}\n\n"
            + "| " + " | ".join(headers) + " |\n"
            + "|" + "|".join(["---"] * len(headers)) + "|\n"
            + "\n".join(rows)
            + "\n\n"
        )

    report = f"""# Section 3: Classification and Model Evaluation

**Synthetic demonstration only. The classifiers can recover patterns built into the simulation; this is not empirical evidence about Lingnan students.**

## 3.1 Classification data

- Target: `{TARGET}`
  - 0 = Campus main venue
  - 1 = Fu Tai main venue
- Training rows: **{len(train)}**
  - Campus: **{int((train[TARGET] == 0).sum())}**
  - Fu Tai: **{int((train[TARGET] == 1).sum())}**
- Test rows: **{len(test)}**
  - Campus: **{int((test[TARGET] == 0).sum())}**
  - Fu Tai: **{int((test[TARGET] == 1).sum())}**
- Predictors: 9 numeric, 3 categorical, 14 binary (26 raw predictors; 33 encoded model inputs)
- Excluded: exact venue labels, satisfaction ratings, meal spend, comments, timestamps, identifiers

The pre-existing stratified split is reused, so the test rows remain the same across Sections 2 and 3.

## 3.2 Validation protocol

- **Stratified 5-fold cross-validation on the training set only**
- Fold-specific median/mode imputation and one-hot encoding
- Decision Tree uses no numeric scaling; k-NN standardizes numeric features; SVM min-max scales numeric features
- Hyperparameters selected by mean CV accuracy, following the course template
- The 92-row test set is evaluated only after model selection
- Positive class for precision, sensitivity, F1-score, and ROC-AUC is **{POSITIVE_CLASS} (=0)**
- Primary comparison models: **Decision Tree, k-NN, and SVM**

## 3.3 Decision-tree selection

Following Lecture 5, both Gini and entropy criteria are evaluated. Candidate depths are 2 through 8. Selection uses 5-fold mean accuracy; precision, sensitivity, F1-score, and ROC-AUC are also reported. Lower depth wins when CV scores tie.

| Criterion | Depth | CV accuracy | CV precision | CV sensitivity | CV F1 | CV ROC-AUC | Selected |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(f"| {row['criterion']} | {int(row['max_depth'])} | {row['cv_accuracy_mean']:.4f} +/- {row['cv_accuracy_std']:.4f} | {row['cv_precision_mean']:.4f} | {row['cv_sensitivity_mean']:.4f} | {row['cv_f1_mean']:.4f} | {row['cv_roc_auc_mean']:.4f} | {'YES' if row.name == selected_tree.name else ''} |" for _, row in tree_cv.sort_values(['criterion','max_depth']).iterrows())}

Selected tree: **criterion={selected_tree['criterion']}, max_depth={int(selected_tree['max_depth'])}**.

## 3.4 k-NN selection

k-NN is the nearest-neighbour comparator from Lecture 7. Candidate k values are 3, 5, 7, 9, 11, 15, and 21; Euclidean and Manhattan distances are both checked with uniform weights. Selection uses mean CV accuracy, with smaller k breaking ties.

| k | Metric | CV accuracy | CV precision | CV sensitivity | CV F1 | CV ROC-AUC | Selected |
|---:|---|---:|---:|---:|---:|---|
{chr(10).join(f"| {int(row['k'])} | {row['metric']} | {row['cv_accuracy_mean']:.4f} | {row['cv_precision_mean']:.4f} | {row['cv_sensitivity_mean']:.4f} | {row['cv_f1_mean']:.4f} | {row['cv_roc_auc_mean']:.4f} | {'YES' if row.name == selected_knn.name else ''} |" for _, row in knn_cv.sort_values(['metric','k']).iterrows())}

Selected k-NN: **k={int(selected_knn['k'])}, metric={selected_knn['metric']}**.

## 3.5 SVM selection

SVM is the maximum-margin classifier from Lecture 7. Linear and RBF kernels are compared. The RBF grid checks `C` in {{0.1, 1, 10}} and `gamma` in {{scale, 0.01, 0.1}}. Numeric features use min-max scaling inside each CV fold, as recommended in Lecture 7. Selection uses mean CV accuracy; exact ties prefer stronger regularisation (lower C), then a smoother RBF kernel.

| Kernel | C | Gamma | CV accuracy | CV precision | CV sensitivity | CV F1 | CV ROC-AUC | Selected |
|---|---:|---|---:|---:|---:|---:|---|
{chr(10).join(f"| {row['kernel']} | {float(row['C']):g} | {row['gamma']} | {row['cv_accuracy_mean']:.4f} +/- {row['cv_accuracy_std']:.4f} | {row['cv_precision_mean']:.4f} | {row['cv_sensitivity_mean']:.4f} | {row['cv_f1_mean']:.4f} | {row['cv_roc_auc_mean']:.4f} | {'YES' if row.name == selected_svm.name else ''} |" for _, row in svm_cv.sort_values(['complexity']).iterrows())}

Selected SVM: **kernel={selected_svm['kernel']}, C={float(selected_svm['C']):g}, gamma={selected_svm['gamma']}**.

## 3.6 Final held-out model comparison

The primary comparison uses Decision Tree, k-NN, and SVM on the same 92-row held-out synthetic test set. The majority baseline is retained only as a reference point.

| Model | Accuracy | Precision | Sensitivity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
{metric_rows}

{confusion_text}

## 3.7 Decision-tree interpretation

Top feature importances from the selected tree:

| Feature | Importance |
|---|---:|
{feature_rows}

The full tree rules and feature-importance table are saved with the outputs. Feature importance describes the fitted synthetic model; it does not establish a real-world cause.

## Interpretation

The synthetic profiles are strongly separable. High classification performance therefore demonstrates that the workflow can recover patterns deliberately built into the generator. It does **not** estimate how accurately real Lingnan students can be classified. Decision Tree is the most interpretable model; k-NN and SVM are predictive comparators. Model choice should account for both performance and interpretability, not accuracy alone.

## Reproduce

```powershell
python stages/stage_03_classification_model_evaluation/scripts/run_classification_models.py
python -m unittest discover -s tests -v
```

## Outputs

- `classification_cv_decision_tree.csv`
- `classification_cv_knn.csv`
- `classification_cv_svm.csv`
- `classification_model_comparison.csv`
- `classification_test_metrics.csv`
- `classification_test_predictions.csv`
- `classification_confusion_matrices.json`
- `decision_tree_feature_importance.csv`
- `decision_tree_rules.txt`
- `decision_tree.png`
- `classification_model_comparison.png`
- `classification_confusion_matrix.png`
- `classification_manifest.json`
"""
    path.write_text(report, encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = read_split(args.train)
    test = read_split(args.test)
    x_train, y_train = prepare_xy(train)
    x_test, y_test = prepare_xy(test)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    tree_rows: list[dict[str, Any]] = []
    tree_pipelines: dict[tuple[str, int], Pipeline] = {}
    for criterion in ("gini", "entropy"):
        for max_depth in range(2, 9):
            pipeline = build_pipeline(
                DecisionTreeClassifier(
                    criterion=criterion,
                    max_depth=max_depth,
                    random_state=SEED,
                    class_weight="balanced",
                ),
                numeric_scaler=None,
            )
            row = cross_validate_candidate(
                pipeline,
                x_train,
                y_train,
                cv,
                {"model_family": "decision_tree", "criterion": criterion, "max_depth": max_depth},
                max_depth,
            )
            tree_rows.append(row)
            tree_pipelines[(criterion, max_depth)] = pipeline
    tree_cv = pd.DataFrame(tree_rows)
    selected_tree = select_best(tree_cv)
    selected_tree_pipeline = tree_pipelines[
        (str(selected_tree["criterion"]), int(selected_tree["max_depth"]))
    ]

    knn_rows: list[dict[str, Any]] = []
    knn_pipelines: dict[tuple[int, str], Pipeline] = {}
    for k in (3, 5, 7, 9, 11, 15, 21):
        for metric in ("euclidean", "manhattan"):
            pipeline = build_pipeline(
                KNeighborsClassifier(
                    n_neighbors=k,
                    metric=metric,
                    weights="uniform",
                    n_jobs=-1,
                )
            )
            row = cross_validate_candidate(
                pipeline,
                x_train,
                y_train,
                cv,
                {"model_family": "knn", "k": k, "metric": metric},
                k,
            )
            knn_rows.append(row)
            knn_pipelines[(k, metric)] = pipeline
    knn_cv = pd.DataFrame(knn_rows)
    selected_knn = select_best(knn_cv)
    selected_knn_pipeline = knn_pipelines[
        (int(selected_knn["k"]), str(selected_knn["metric"]))
    ]

    svm_rows: list[dict[str, Any]] = []
    svm_pipelines: dict[tuple[str, float, str], Pipeline] = {}
    svm_specs: list[tuple[str, float, str, float | str]] = []
    for kernel in ("linear", "rbf"):
        for c_value in (0.1, 1.0, 10.0):
            gammas: tuple[float | str, ...] = ("scale",) if kernel == "linear" else ("scale", 0.01, 0.1)
            for gamma_value in gammas:
                gamma_label = str(gamma_value)
                svm_specs.append((kernel, c_value, gamma_label, gamma_value))
    # Candidate order is also the parsimony tie-break: stronger regularisation first,
    # then smoother RBF kernels; exact CV ties therefore do not silently pick an arbitrary model.
    for candidate_order, (kernel, c_value, gamma_label, gamma_value) in enumerate(svm_specs):
        pipeline = build_pipeline(
            SVC(
                kernel=kernel,
                C=c_value,
                gamma=gamma_value,
                class_weight="balanced",
                cache_size=1000,
            ),
            numeric_scaler="minmax",
        )
        row = cross_validate_candidate(
            pipeline,
            x_train,
            y_train,
            cv,
            {
                "model_family": "svm",
                "kernel": kernel,
                "C": c_value,
                "gamma": gamma_label,
            },
            candidate_order,
        )
        svm_rows.append(row)
        svm_pipelines[(kernel, c_value, gamma_label)] = pipeline
    svm_cv = pd.DataFrame(svm_rows)
    selected_svm = select_best(svm_cv)
    selected_svm_pipeline = svm_pipelines[
        (
            str(selected_svm["kernel"]),
            float(selected_svm["C"]),
            str(selected_svm["gamma"]),
        )
    ]

    dummy_pipeline = build_pipeline(DummyClassifier(strategy="most_frequent"))

    candidates = {
        "selected_decision_tree": selected_tree_pipeline,
        "selected_knn": selected_knn_pipeline,
        "selected_svm": selected_svm_pipeline,
        "dummy_baseline": dummy_pipeline,
    }
    test_metric_rows: list[dict[str, Any]] = []
    report_frames: list[pd.DataFrame] = []
    predictions_frames: list[pd.DataFrame] = []
    confusion_tables: dict[str, pd.DataFrame] = {}
    fitted_models: dict[str, Pipeline] = {}
    for name, pipeline in candidates.items():
        metrics, report, predictions, fitted = evaluate_test(
            name,
            pipeline,
            x_train,
            y_train,
            x_test,
            y_test,
            test["response_id"],
        )
        test_metric_rows.append(metrics)
        report_frames.append(report)
        predictions_frames.append(predictions)
        fitted_models[name] = fitted
        prediction_labels = predictions["predicted_label"].to_numpy(dtype=int)
        confusion_tables[name] = pd.DataFrame(
            confusion_matrix(y_test, prediction_labels, labels=[0, 1]),
            index=["true_campus", "true_futai"],
            columns=["pred_campus", "pred_futai"],
        )

    test_metrics = pd.DataFrame(test_metric_rows)
    report_frame = pd.concat(report_frames, ignore_index=True)
    predictions_frame = pd.concat(predictions_frames, ignore_index=True)

    tree_cv.to_csv(args.output_dir / "classification_cv_decision_tree.csv", index=False, encoding="utf-8-sig")
    knn_cv.to_csv(args.output_dir / "classification_cv_knn.csv", index=False, encoding="utf-8-sig")
    svm_cv.to_csv(args.output_dir / "classification_cv_svm.csv", index=False, encoding="utf-8-sig")
    test_by_model = test_metrics.set_index("model")
    comparison_rows = [
        {
            "model_family": "decision_tree",
            "selected_model": "selected_decision_tree",
            "criterion": selected_tree["criterion"],
            "max_depth": int(selected_tree["max_depth"]),
            **{f"cv_{metric}_mean": selected_tree[f"cv_{metric}_mean"] for metric in METRIC_KEYS},
        },
        {
            "model_family": "knn",
            "selected_model": "selected_knn",
            "k": int(selected_knn["k"]),
            "metric": selected_knn["metric"],
            **{f"cv_{metric}_mean": selected_knn[f"cv_{metric}_mean"] for metric in METRIC_KEYS},
        },
        {
            "model_family": "svm",
            "selected_model": "selected_svm",
            "kernel": selected_svm["kernel"],
            "C": float(selected_svm["C"]),
            "gamma": selected_svm["gamma"],
            **{f"cv_{metric}_mean": selected_svm[f"cv_{metric}_mean"] for metric in METRIC_KEYS},
        },
    ]
    for row in comparison_rows:
        selected_metrics = test_by_model.loc[row["selected_model"]]
        row["positive_class"] = POSITIVE_CLASS
        for metric in METRIC_KEYS:
            output_metric = "f1_score" if metric == "f1" else metric
            row[f"test_{metric}"] = float(selected_metrics[output_metric])
    comparison = pd.DataFrame(comparison_rows)[
        [
            "model_family",
            "selected_model",
            "positive_class",
            "criterion",
            "max_depth",
            "k",
            "metric",
            "kernel",
            "C",
            "gamma",
            *[f"cv_{metric}_mean" for metric in METRIC_KEYS],
            *[f"test_{metric}" for metric in METRIC_KEYS],
        ]
    ]
    comparison.to_csv(args.output_dir / "classification_model_comparison.csv", index=False, encoding="utf-8-sig")
    test_metrics.to_csv(args.output_dir / "classification_test_metrics.csv", index=False, encoding="utf-8-sig")
    primary_names = {
        "selected_decision_tree": "Decision Tree",
        "selected_knn": "k-NN",
        "selected_svm": "SVM",
    }
    five_metric = (
        test_metrics[test_metrics["model"].isin(primary_names)]
        .copy()
        .rename(columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "sensitivity": "Sensitivity",
            "f1_score": "F1-score",
            "roc_auc": "ROC-AUC",
        })
    )
    five_metric["Model"] = five_metric["Model"].map(primary_names)
    five_metric = five_metric[
        ["Model", "Accuracy", "Precision", "Sensitivity", "F1-score", "ROC-AUC"]
    ]
    five_metric.to_csv(
        args.output_dir / "classification_five_metric_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    five_metric_display = five_metric.copy()
    for column in ["Accuracy", "Precision", "Sensitivity", "F1-score", "ROC-AUC"]:
        five_metric_display[column] = five_metric_display[column].map(lambda value: f"{value:.2%}")
    five_metric_md = (
        "| Model | Accuracy | Precision | Sensitivity | F1-score | ROC-AUC |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        + "\n".join(
            "| {Model} | {Accuracy} | {Precision} | {Sensitivity} | {F1-score} | {ROC-AUC} |".format(**row)
            for row in five_metric_display.to_dict("records")
        )
        + f"\n\nPositive class: {POSITIVE_CLASS}. ROC-AUC is threshold-independent; the other metrics use the default 0.50 threshold.\n"
    )
    (args.output_dir / "classification_five_metric_comparison.md").write_text(
        five_metric_md,
        encoding="utf-8",
    )
    report_frame.to_csv(args.output_dir / "classification_report.csv", index=False, encoding="utf-8-sig")
    predictions_frame.to_csv(args.output_dir / "classification_test_predictions.csv", index=False, encoding="utf-8-sig")
    confusion_json = {name: table.to_dict() for name, table in confusion_tables.items()}
    (args.output_dir / "classification_confusion_matrices.json").write_text(
        json.dumps(confusion_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    best_pipeline = fitted_models["selected_decision_tree"]
    preprocess = best_pipeline.named_steps["preprocess"]
    tree_model = best_pipeline.named_steps["model"]
    feature_names = list(preprocess.get_feature_names_out())
    importance = pd.DataFrame(
        {"feature": feature_names, "importance": tree_model.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance.to_csv(args.output_dir / "decision_tree_feature_importance.csv", index=False, encoding="utf-8-sig")
    rules = export_text(tree_model, feature_names=feature_names, show_weights=True)
    (args.output_dir / "decision_tree_rules.txt").write_text(rules, encoding="utf-8")

    plt.figure(figsize=(20, 10))
    plot_tree(
        tree_model,
        feature_names=feature_names,
        class_names=["Campus", "Fu Tai"],
        filled=True,
        rounded=True,
        proportion=False,
        fontsize=8,
    )
    plt.title(
        f"Selected decision tree: {selected_tree['criterion']}, max_depth={int(selected_tree['max_depth'])}"
    )
    plt.tight_layout()
    plt.savefig(args.output_dir / "decision_tree.png", dpi=180, bbox_inches="tight")
    plt.close()

    plot_frame = (
        test_metrics.set_index("model")[
            ["accuracy", "precision", "sensitivity", "f1_score", "roc_auc"]
        ]
        .loc[["selected_decision_tree", "selected_knn", "selected_svm"]]
        .rename(
            index={
                "selected_decision_tree": "Decision Tree",
                "selected_knn": "k-NN",
                "selected_svm": "SVM",
            }
        )
        .rename(
            columns={
                "accuracy": "Accuracy",
                "precision": "Precision",
                "sensitivity": "Sensitivity",
                "f1_score": "F1-score",
                "roc_auc": "ROC-AUC",
            }
        )
    )
    colors = ["#2f80c7", "#1f9d8a", "#7d5fb2", "#e59a3a", "#c85b55"]
    fig, ax = plt.subplots(figsize=(12, 6.6))
    plot_frame.plot(
        kind="bar",
        ax=ax,
        width=0.78,
        color=colors,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_title(
        "Held-out test performance: Decision Tree vs k-NN vs SVM\n"
        "Synthetic demonstration only",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Score")
    ax.set_xlabel(f"Positive class: {POSITIVE_CLASS}    |    Test rows: {len(test)}")
    ax.set_ylim(0, 1.16)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_yticklabels([f"{value:.0%}" for value in np.arange(0, 1.01, 0.2)])
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(
        title=None,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=5,
        frameon=False,
        fontsize=10,
    )
    ax.tick_params(axis="x", labelsize=11, rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", labels=[f"{v:.1%}" for v in container.datavalues], fontsize=8.5, padding=2)
    plt.tight_layout()
    plt.savefig(args.output_dir / "classification_model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Confusion-matrix panel for the selected tree.
    cm = confusion_tables["selected_decision_tree"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Campus", "Fu Tai"])
    ax.set_yticks([0, 1], ["Campus", "Fu Tai"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Selected decision tree: test confusion matrix")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(cm[row, column]), ha="center", va="center", color="black", fontsize=16)
    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    plt.savefig(args.output_dir / "classification_confusion_matrix.png", dpi=180)
    plt.close()

    write_report(
        args.output_dir / "stage3_classification_report.md",
        train,
        test,
        tree_cv,
        knn_cv,
        svm_cv,
        selected_tree,
        selected_knn,
        selected_svm,
        test_metrics,
        confusion_tables,
        importance,
    )

    manifest = {
        "synthetic": True,
        "real_data_used": False,
        "train_rows": len(train),
        "test_rows": len(test),
        "target": TARGET,
        "positive_class": POSITIVE_CLASS,
        "features": FEATURES,
        "excluded": EXCLUDED,
        "cv": {
            "type": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": SEED,
            "selection_metric": "cv_accuracy_mean",
        },
        "selected_decision_tree": {
            "criterion": str(selected_tree["criterion"]),
            "max_depth": int(selected_tree["max_depth"]),
        },
        "selected_knn": {
            "k": int(selected_knn["k"]),
            "metric": str(selected_knn["metric"]),
        },
        "selected_svm": {
            "kernel": str(selected_svm["kernel"]),
            "C": float(selected_svm["C"]),
            "gamma": str(selected_svm["gamma"]),
        },
        "test_metrics": test_metrics.to_dict("records"),
        "preprocessing": {
            "decision_tree": "median/mode imputation + one-hot encoding",
            "knn": "median imputation + standardization + one-hot encoding",
            "svm": "median imputation + min-max scaling + one-hot encoding",
        },
        "preprocessing_fitted_inside_each_fold": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": "Synthetic demonstration only; not empirical evidence about Lingnan students.",
    }
    (args.output_dir / "classification_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
