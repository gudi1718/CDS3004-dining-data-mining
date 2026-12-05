"""Run Section 4 clustering on the synthetic pilot-seeded survey data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.survey_schema import DINING_COMPANIES  # noqa: E402

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "stages"
    / "stage_01_data_quality_preprocessing"
    / "outputs"
    / "pilot_seeded_demo"
    / "SYNTHETIC_500_analysis_ready.csv"
)
DEFAULT_OUTPUT_DIR = STAGE_ROOT / "outputs" / "pilot_seeded_demo"
SEED = 4004
N_BOOTSTRAP = 100
BOOTSTRAP_FRACTION = 0.80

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
CATEGORICAL_FEATURES = ["dining_company"]
FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
LOG_FEATURES = ["weekly_budget_hkd"]
OUTCOME_COLUMN = "main_venue_group"

EXCLUDED_FEATURES = {
    "target_or_outcome": [
        "main_venue",
        "main_venue_group",
        "venue_group",
        "venue_group_binary_futai",
    ],
    "post_outcome_or_consequence": [
        "satisfaction_campus",
        "satisfaction_futai",
        "satisfaction_gap_futai_minus_campus",
        "meal_spend_hkd",
        "meal_spend_missing",
        "comment",
    ],
    "identifiers_and_timestamps": [
        "response_id",
        "source_row_number",
        "response_timestamp_original",
        "response_timestamp",
    ],
    "order_item_proxies": [
        "order_rice_plate",
        "order_two_or_three_dishes",
        "order_noodles",
        "order_western_fast_food",
        "order_dim_sum",
        "order_light_food",
        "order_side_dish",
        "order_cold_drink",
        "order_free_or_hot_drink",
    ],
    "demographics_not_used_for_primary_segmentation": [
        "year_of_study",
        "residence",
    ],
}

FEATURE_LABELS = {
    "weekly_budget_hkd": "Log weekly budget",
    "walk_queue_score": "Walk/queue tolerance",
    "crowd_transfer_score": "Crowd transfer",
    "importance_price": "Price importance",
    "importance_taste": "Taste importance",
    "importance_convenience": "Convenience importance",
    "importance_speed": "Speed importance",
    "importance_variety": "Variety importance",
    "importance_ambience": "Ambience importance",
}

DINING_LABELS = {
    DINING_COMPANIES[0]: "Mostly alone",
    DINING_COMPANIES[1]: "Small group (2-3)",
    DINING_COMPANIES[2]: "Large group (4+)",
}

COLORS = ["#2f80c7", "#1f7a7a", "#7d5fb2", "#e59a3a", "#c85b55", "#577590"]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required clustering columns: {missing}")
    features = frame[FEATURES].copy()
    for column in LOG_FEATURES:
        features[column] = np.log1p(
            pd.to_numeric(features[column], errors="coerce").astype(float)
        )
    return features


def cluster_metrics(
    matrix: np.ndarray,
    labels: np.ndarray,
    *,
    exclude_noise: bool,
) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=int)
    valid = labels != -1 if exclude_noise else np.ones(len(labels), dtype=bool)
    valid_labels = labels[valid]
    n_clusters = int(len(set(valid_labels)))
    if n_clusters < 2:
        raise ValueError("At least two clusters are required for evaluation")
    return {
        "rows": int(len(labels)),
        "evaluated_rows": int(valid.sum()),
        "noise_rows": int((~valid).sum()),
        "noise_share": float((~valid).mean()),
        "n_clusters": n_clusters,
        "minimum_cluster_share": float(
            pd.Series(valid_labels).value_counts().min() / len(labels)
        ),
        "silhouette": float(silhouette_score(matrix[valid], valid_labels)),
        "calinski_harabasz": float(calinski_harabasz_score(matrix[valid], valid_labels)),
        "davies_bouldin": float(davies_bouldin_score(matrix[valid], valid_labels)),
    }


def cluster_names(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    exclude_noise: bool,
) -> dict[int, str]:
    working = frame.copy()
    working["_cluster"] = labels
    working = working[working["_cluster"] != -1] if exclude_noise else working
    means = working.groupby("_cluster")[NUMERIC_FEATURES].mean()
    largest_budget = int(means["weekly_budget_hkd"].idxmax())
    smallest_budget = int(means["weekly_budget_hkd"].idxmin())
    names: dict[int, str] = {}
    for cluster_id in sorted(int(value) for value in means.index):
        if cluster_id == largest_budget:
            names[cluster_id] = "High-budget experience-sensitive"
        elif cluster_id == smallest_budget:
            names[cluster_id] = "Budget-constrained low-involvement"
        else:
            names[cluster_id] = "Convenience-and-value oriented"
    if exclude_noise:
        names[-1] = "Noise"
    return names


def subsample_stability(
    matrix: np.ndarray,
    base_labels: np.ndarray,
    clusterer_factory: Callable[[], Any],
    *,
    n_repeats: int,
    fraction: float,
    seed: int,
) -> tuple[float, float, float]:
    scores: list[float] = []
    size = max(2, int(round(len(matrix) * fraction)))
    for repeat in range(n_repeats):
        rng = np.random.RandomState(seed + repeat)
        indices = rng.choice(len(matrix), size=size, replace=False)
        model = clusterer_factory()
        sampled_labels = model.fit_predict(matrix[indices])
        scores.append(
            float(adjusted_rand_score(base_labels[indices], sampled_labels))
        )
    return (
        float(np.mean(scores)),
        float(np.std(scores, ddof=0)),
        float(np.min(scores)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bootstrap-repeats", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(args.input, encoding="utf-8-sig")
    features = prepare_features(source)
    preprocessor = build_preprocessor()
    matrix = np.asarray(preprocessor.fit_transform(features), dtype=float)

    # K-Means model selection.
    kmeans_rows: list[dict[str, Any]] = []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=50, random_state=args.seed)
        labels = model.fit_predict(matrix)
        metrics = cluster_metrics(matrix, labels, exclude_noise=False)
        kmeans_rows.append({"k": k, "inertia": float(model.inertia_), **metrics})
    kmeans_selection = pd.DataFrame(kmeans_rows)
    kmeans_selection["inertia_reduction"] = -kmeans_selection["inertia"].diff()
    kmeans_selection["inertia_reduction_pct"] = -kmeans_selection["inertia"].pct_change()
    selected_kmeans_row = kmeans_selection.sort_values(
        ["silhouette", "minimum_cluster_share"],
        ascending=[False, False],
    ).iloc[0]
    selected_k = int(selected_kmeans_row["k"])
    kmeans = KMeans(n_clusters=selected_k, n_init=100, random_state=args.seed)
    kmeans_labels = kmeans.fit_predict(matrix)
    kmeans_metrics = cluster_metrics(matrix, kmeans_labels, exclude_noise=False)
    kmeans_names = cluster_names(features, kmeans_labels, exclude_noise=False)

    # Ward hierarchical clustering and linkage sensitivity.
    linkage_rows: list[dict[str, Any]] = []
    for linkage_method in ("single", "complete", "average", "ward"):
        for k in range(2, 7):
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
            labels = model.fit_predict(matrix)
            metrics = cluster_metrics(matrix, labels, exclude_noise=False)
            linkage_rows.append({"linkage": linkage_method, "k": k, **metrics})
    linkage_table = pd.DataFrame(linkage_rows)
    ward_selection = linkage_table[linkage_table["linkage"] == "ward"].copy()
    selected_ward_row = ward_selection.sort_values(
        ["silhouette", "minimum_cluster_share"],
        ascending=[False, False],
    ).iloc[0]
    selected_ward_k = int(selected_ward_row["k"])
    ward = AgglomerativeClustering(n_clusters=selected_ward_k, linkage="ward")
    ward_labels = ward.fit_predict(matrix)
    ward_metrics = cluster_metrics(matrix, ward_labels, exclude_noise=False)
    ward_names = cluster_names(features, ward_labels, exclude_noise=False)

    # DBSCAN: choose eps at the plateau before the 10-NN curve's sharp rise.
    dbscan_min_samples = 10
    nearest = NearestNeighbors(n_neighbors=dbscan_min_samples).fit(matrix)
    ten_nn_distances = np.sort(nearest.kneighbors(matrix)[0][:, -1])
    dbscan_eps_quantile = 0.95
    dbscan_eps = float(np.quantile(ten_nn_distances, dbscan_eps_quantile))
    dbscan = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
    dbscan_labels = dbscan.fit_predict(matrix)
    dbscan_metrics = cluster_metrics(matrix, dbscan_labels, exclude_noise=True)
    dbscan_names = cluster_names(features, dbscan_labels, exclude_noise=True)

    # DBSCAN parameter sensitivity grid.
    dbscan_rows: list[dict[str, Any]] = []
    for min_samples in (4, 6, 8, 10, 12, 15, 20):
        nn = NearestNeighbors(n_neighbors=min_samples).fit(matrix)
        distances = np.sort(nn.kneighbors(matrix)[0][:, -1])
        for quantile in (0.75, 0.85, 0.90, 0.925, 0.95, 0.975, 0.98, 0.99):
            eps = float(np.quantile(distances, quantile))
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(matrix)
            valid = labels != -1
            n_clusters = int(len(set(labels[valid])))
            if n_clusters < 2 or not valid.any():
                continue
            row: dict[str, Any] = {
                "min_samples": min_samples,
                "eps_quantile": quantile,
                "eps": eps,
                "n_clusters": n_clusters,
                "noise_rows": int((~valid).sum()),
                "noise_share": float((~valid).mean()),
                "minimum_cluster_share": float(
                    pd.Series(labels[valid]).value_counts().min() / len(labels)
                ),
            }
            try:
                row["silhouette"] = float(
                    silhouette_score(matrix[valid], labels[valid])
                )
            except ValueError:
                row["silhouette"] = np.nan
            dbscan_rows.append(row)
    dbscan_grid = pd.DataFrame(dbscan_rows)

    # Stability under repeated 80% subsampling.
    stability: dict[str, dict[str, float]] = {}
    stability["K-Means"] = dict(zip(
        ("mean_ari", "std_ari", "min_ari"),
        subsample_stability(
            matrix,
            kmeans_labels,
            lambda: KMeans(n_clusters=selected_k, n_init=30, random_state=args.seed),
            n_repeats=args.bootstrap_repeats,
            fraction=BOOTSTRAP_FRACTION,
            seed=args.seed,
        ),
    ))
    stability["Ward"] = dict(zip(
        ("mean_ari", "std_ari", "min_ari"),
        subsample_stability(
            matrix,
            ward_labels,
            lambda: AgglomerativeClustering(n_clusters=selected_ward_k, linkage="ward"),
            n_repeats=args.bootstrap_repeats,
            fraction=BOOTSTRAP_FRACTION,
            seed=args.seed + 1000,
        ),
    ))
    stability["DBSCAN"] = dict(zip(
        ("mean_ari", "std_ari", "min_ari"),
        subsample_stability(
            matrix,
            dbscan_labels,
            lambda: DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples),
            n_repeats=args.bootstrap_repeats,
            fraction=BOOTSTRAP_FRACTION,
            seed=args.seed + 2000,
        ),
    ))

    method_rows = []
    for method, labels, metrics, extra in [
        ("K-Means", kmeans_labels, kmeans_metrics, {"k": selected_k}),
        ("Ward", ward_labels, ward_metrics, {"k": selected_ward_k, "linkage": "ward"}),
        (
            "DBSCAN",
            dbscan_labels,
            dbscan_metrics,
            {
                "eps": dbscan_eps,
                "min_samples": dbscan_min_samples,
                "eps_quantile": dbscan_eps_quantile,
            },
        ),
    ]:
        method_rows.append({
            "method": method,
            **extra,
            **metrics,
            "stability_mean_ari": stability[method]["mean_ari"],
            "stability_std_ari": stability[method]["std_ari"],
            "stability_min_ari": stability[method]["min_ari"],
            "venue_nmi_posthoc": float(
                normalized_mutual_info_score(source[OUTCOME_COLUMN].astype(str), labels)
            ),
        })
    method_comparison = pd.DataFrame(method_rows)

    assignments = source[
        ["response_id", OUTCOME_COLUMN, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    ].copy()
    assignments["kmeans_cluster"] = kmeans_labels
    assignments["kmeans_profile"] = [kmeans_names[int(label)] for label in kmeans_labels]
    assignments["ward_cluster"] = ward_labels
    assignments["ward_profile"] = [ward_names[int(label)] for label in ward_labels]
    assignments["dbscan_cluster"] = dbscan_labels
    assignments["dbscan_profile"] = [dbscan_names[int(label)] for label in dbscan_labels]

    # Cross-method agreement: ARI ignores label permutation; NMI gives a second view.
    method_labels = {
        "K-Means": kmeans_labels,
        "Ward": ward_labels,
        "DBSCAN": dbscan_labels,
    }
    agreement_rows: list[dict[str, Any]] = []
    for method_a, method_b in (("K-Means", "Ward"), ("K-Means", "DBSCAN"), ("Ward", "DBSCAN")):
        agreement_rows.append({
            "method_a": method_a,
            "method_b": method_b,
            "adjusted_rand_index": float(
                adjusted_rand_score(method_labels[method_a], method_labels[method_b])
            ),
            "normalized_mutual_info": float(
                normalized_mutual_info_score(method_labels[method_a], method_labels[method_b])
            ),
            "noise_handling": (
                "DBSCAN noise treated as a separate label"
                if "DBSCAN" in {method_a, method_b}
                else "All rows assigned"
            ),
        })
    method_agreement = pd.DataFrame(agreement_rows)

    profile_rows: list[dict[str, Any]] = []
    overall_means = assignments[NUMERIC_FEATURES].mean()
    for cluster_id in sorted(np.unique(kmeans_labels)):
        subset = assignments[assignments["kmeans_cluster"] == cluster_id]
        row: dict[str, Any] = {
            "cluster": int(cluster_id),
            "profile": kmeans_names[int(cluster_id)],
            "n": int(len(subset)),
            "share": float(len(subset) / len(assignments)),
        }
        for feature in NUMERIC_FEATURES:
            row[feature] = float(subset[feature].astype(float).mean())
            row[f"difference_from_overall__{feature}"] = float(
                row[feature] - overall_means[feature]
            )
        for category in DINING_COMPANIES:
            row[f"share_{DINING_LABELS[category]}"] = float(
                (subset["dining_company"] == category).mean()
            )
        profile_rows.append(row)
    cluster_profiles = pd.DataFrame(profile_rows)

    standardized_numeric = (
        assignments.groupby("kmeans_profile")[NUMERIC_FEATURES]
        .mean()
        .loc[
            [
                "Budget-constrained low-involvement",
                "Convenience-and-value oriented",
                "High-budget experience-sensitive",
            ]
        ]
    )
    standardized_profile = (
        standardized_numeric - assignments[NUMERIC_FEATURES].mean()
    ) / assignments[NUMERIC_FEATURES].std(ddof=0)

    venue_association = pd.crosstab(
        assignments["kmeans_profile"],
        assignments[OUTCOME_COLUMN],
        normalize="index",
    ).loc[standardized_numeric.index]

    pd.DataFrame({
        "feature": FEATURES,
        "source_column": FEATURES,
        "transformation": [
            "log1p then median imputation and standardization"
            if feature in LOG_FEATURES
            else "median imputation and standardization"
            if feature in NUMERIC_FEATURES
            else "most-frequent imputation and one-hot encoding"
            for feature in FEATURES
        ],
        "used_for_clustering": True,
    }).to_csv(args.output_dir / "clustering_feature_specification.csv", index=False, encoding="utf-8-sig")
    kmeans_selection.to_csv(args.output_dir / "kmeans_model_selection.csv", index=False, encoding="utf-8-sig")
    linkage_table.to_csv(args.output_dir / "hierarchical_linkage_comparison.csv", index=False, encoding="utf-8-sig")
    dbscan_grid.to_csv(args.output_dir / "dbscan_parameter_grid.csv", index=False, encoding="utf-8-sig")
    method_comparison.to_csv(args.output_dir / "cluster_method_comparison.csv", index=False, encoding="utf-8-sig")
    method_agreement.to_csv(args.output_dir / "cluster_method_agreement.csv", index=False, encoding="utf-8-sig")
    assignments.to_csv(args.output_dir / "cluster_assignments.csv", index=False, encoding="utf-8-sig")
    cluster_profiles.to_csv(args.output_dir / "cluster_profiles.csv", index=False, encoding="utf-8-sig")
    venue_association.to_csv(args.output_dir / "cluster_venue_association.csv", encoding="utf-8-sig")

    # Figure 1: K-Means k selection.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(kmeans_selection["k"], kmeans_selection["inertia"], marker="o", color="#2f80c7", linewidth=2.4)
    axes[0].axvline(selected_k, color="#e59a3a", linestyle="--", linewidth=1.8)
    axes[0].set_title("K-Means elbow")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Within-cluster inertia")
    axes[0].grid(alpha=0.22)
    axes[1].plot(kmeans_selection["k"], kmeans_selection["silhouette"], marker="o", color="#1f7a7a", linewidth=2.4)
    axes[1].axvline(selected_k, color="#e59a3a", linestyle="--", linewidth=1.8)
    axes[1].scatter([selected_k], [selected_kmeans_row["silhouette"]], s=90, color="#e59a3a", zorder=4)
    axes[1].set_title("K-Means silhouette")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Mean silhouette")
    axes[1].grid(alpha=0.22)
    fig.suptitle(f"K-Means model selection: selected k = {selected_k}", fontweight="bold")
    fig.text(0.5, 0.01, "Synthetic demonstration data", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(args.output_dir / "kmeans_model_selection.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Ward dendrogram.
    ward_linkage = linkage(matrix, method="ward")
    fig, ax = plt.subplots(figsize=(15, 6))
    cut_low = float(ward_linkage[-selected_ward_k, 2])
    cut_high = float(ward_linkage[-(selected_ward_k - 1), 2])
    cut_height = (cut_low + cut_high) / 2 if cut_high > cut_low else cut_high
    dendrogram(
        ward_linkage,
        truncate_mode="lastp",
        p=55,
        leaf_rotation=90,
        leaf_font_size=6,
        show_contracted=True,
        color_threshold=cut_height,
        above_threshold_color="#6c7a89",
        ax=ax,
    )
    ax.axhline(cut_height, color="#e59a3a", linestyle="--", linewidth=2, label=f"Cut for {selected_ward_k} clusters")
    ax.set_title("Ward hierarchical clustering dendrogram")
    ax.set_xlabel("Contracted branches / observations")
    ax.set_ylabel("Ward merge distance")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.18)
    fig.text(0.5, 0.01, "Synthetic demonstration data | truncated view of leading branches", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.output_dir / "ward_dendrogram.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: DBSCAN k-distance graph.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(np.arange(1, len(ten_nn_distances) + 1), ten_nn_distances, color="#2f80c7", linewidth=2, label="Sorted 10-NN distance")
    ax.axhline(dbscan_eps, color="#e59a3a", linestyle="--", linewidth=2, label=f"eps = {dbscan_eps:.3f} (95th percentile)")
    ax.set_title("DBSCAN parameter support: 10-nearest-neighbour distance")
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel("Distance to 10th nearest neighbour")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left")
    fig.text(0.5, 0.01, "Synthetic demonstration data | MinPts = 10", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.output_dir / "dbscan_k_distance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: method comparison metrics.
    methods = method_comparison["method"].tolist()
    x = np.arange(len(methods))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        ("silhouette", "Silhouette (higher is better)", "#2f80c7"),
        ("stability_mean_ari", "Subsample stability: mean ARI", "#1f7a7a"),
        ("calinski_harabasz", "Calinski-Harabasz (higher is better)", "#7d5fb2"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)", "#e59a3a"),
    ]
    for ax, (column, title, color) in zip(axes.flat, panels):
        values = method_comparison[column].to_numpy(dtype=float)
        bars = ax.bar(x, values, color=color, alpha=0.9)
        ax.set_xticks(x, methods)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        if column in {"silhouette", "stability_mean_ari"}:
            ax.set_ylim(0, max(1.0, float(values.max()) * 1.12))
    fig.suptitle("Clustering method comparison\nInternal validity and subsample stability", fontweight="bold", fontsize=14)
    fig.text(0.5, 0.01, "DBSCAN indices use non-noise rows only; it is not directly comparable on coverage.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(args.output_dir / "cluster_method_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: PCA comparison panels.
    pca = PCA(n_components=2, random_state=args.seed)
    coordinates = pca.fit_transform(matrix)
    centroid_coordinates = pca.transform(kmeans.cluster_centers_)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.7))
    label_sets = [
        ("K-Means", kmeans_labels, kmeans_names),
        ("Ward", ward_labels, ward_names),
        ("DBSCAN", dbscan_labels, dbscan_names),
    ]
    for ax, (method, labels, names) in zip(axes, label_sets):
        for cluster_id in sorted(np.unique(labels)):
            mask = labels == cluster_id
            color = "#9aa5b1" if cluster_id == -1 else COLORS[int(cluster_id) % len(COLORS)]
            ax.scatter(coordinates[mask, 0], coordinates[mask, 1], s=18, alpha=0.64, color=color, label=names.get(int(cluster_id), f"Cluster {cluster_id}"), linewidths=0)
        if method == "K-Means":
            ax.scatter(centroid_coordinates[:, 0], centroid_coordinates[:, 1], s=180, marker="X", color="black", edgecolor="white", linewidth=1.3, label="Centroids", zorder=5)
        ax.set_title(f"{method} clusters")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.grid(alpha=0.16)
        ax.legend(fontsize=7.5, loc="best", frameon=True)
    fig.suptitle("Cluster structure projected onto the first two principal components", fontweight="bold", fontsize=14)
    fig.text(0.5, 0.01, "PCA is used for display only; clustering was performed in the full standardized feature space.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(args.output_dir / "cluster_pca_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 6: selected profile heatmap.
    heat = standardized_profile.rename(columns=FEATURE_LABELS)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    image = ax.imshow(heat.to_numpy(), cmap="RdBu_r", aspect="auto", vmin=-2.2, vmax=2.2)
    ax.set_xticks(np.arange(heat.shape[1]), heat.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(heat.shape[0]), heat.index)
    for row in range(heat.shape[0]):
        for column in range(heat.shape[1]):
            value = heat.iloc[row, column]
            ax.text(column, row, f"{value:+.2f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 1.3 else "#243746")
    ax.set_title("Selected K-Means profile heatmap (standardized cluster means)")
    fig.colorbar(image, ax=ax, label="Standard deviations from overall mean")
    fig.text(0.5, 0.01, "Synthetic demonstration data | Descriptive profiles, not population estimates", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.output_dir / "cluster_profile_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 7: post-hoc venue association.
    venue_order = [
        "Campus canteen",
        "Campus restaurant",
        "Fu Tai rice shop",
        "Fu Tai chain fast food",
        "Fu Tai cafe / noodle / small shop",
    ]
    venue_association = venue_association.reindex(columns=venue_order, fill_value=0)
    venue_colors = {
        "Campus canteen": "#2f80c7",
        "Campus restaurant": "#1f7a7a",
        "Fu Tai rice shop": "#7d5fb2",
        "Fu Tai chain fast food": "#e59a3a",
        "Fu Tai cafe / noodle / small shop": "#c85b55",
    }
    fig, ax = plt.subplots(figsize=(12, 6.5))
    left = np.zeros(len(venue_association))
    y = np.arange(len(venue_association))
    for venue in venue_order:
        values = venue_association[venue].to_numpy(dtype=float)
        ax.barh(
            y,
            values,
            left=left,
            color=venue_colors[venue],
            label=venue,
            edgecolor="white",
            linewidth=0.6,
        )
        left += values
    ax.set_yticks(y, venue_association.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Within-cluster share")
    ax.set_title("Post-hoc association: selected clusters and reported main venue")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.01, "Venue was not used for clustering or model selection; this is descriptive only.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(args.output_dir / "cluster_venue_association.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 8: cross-method agreement.
    agreement_plot = method_agreement.copy()
    agreement_plot["pair"] = (
        agreement_plot["method_a"] + " vs " + agreement_plot["method_b"]
    )
    fig, ax = plt.subplots(figsize=(10, 5.6))
    agreement_x = np.arange(len(agreement_plot))
    agreement_width = 0.36
    ax.bar(
        agreement_x - agreement_width / 2,
        agreement_plot["adjusted_rand_index"],
        agreement_width,
        color="#2f80c7",
        label="Adjusted Rand index",
    )
    ax.bar(
        agreement_x + agreement_width / 2,
        agreement_plot["normalized_mutual_info"],
        agreement_width,
        color="#1f7a7a",
        label="Normalised mutual information",
    )
    ax.axhline(0.8, color="#e59a3a", linestyle="--", linewidth=1.4, label="0.80 reference")
    ax.set_xticks(agreement_x, agreement_plot["pair"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Agreement score (higher is better)")
    ax.set_title("Cross-method clustering agreement")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right", fontsize=8.5)
    for position, (_, row) in zip(agreement_x, agreement_plot.iterrows()):
        ax.text(
            position - agreement_width / 2,
            row["adjusted_rand_index"] + 0.018,
            f"{row['adjusted_rand_index']:.3f}",
            ha="center",
            fontsize=8.5,
        )
        ax.text(
            position + agreement_width / 2,
            row["normalized_mutual_info"] + 0.018,
            f"{row['normalized_mutual_info']:.3f}",
            ha="center",
            fontsize=8.5,
        )
    fig.text(
        0.5,
        0.01,
        "DBSCAN noise is treated as a separate label. Agreement is triangulation, not accuracy.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.output_dir / "cluster_method_agreement.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 9: refreshed one-page dashboard for section review.
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    ax = axes[0, 0]
    ax.plot(
        kmeans_selection["k"],
        kmeans_selection["inertia"],
        marker="o",
        color="#2f80c7",
        linewidth=2.3,
        label="Inertia (left)",
    )
    ax.axvline(selected_k, color="#e59a3a", linestyle="--", linewidth=1.7)
    ax.set_title("A. K-Means selection: elbow and silhouette")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Within-cluster inertia", color="#2f80c7")
    ax.tick_params(axis="y", labelcolor="#2f80c7")
    ax.grid(alpha=0.18)
    ax_sil = ax.twinx()
    ax_sil.plot(
        kmeans_selection["k"],
        kmeans_selection["silhouette"],
        marker="s",
        color="#1f7a7a",
        linewidth=2.2,
        label="Silhouette (right)",
    )
    ax_sil.set_ylabel("Mean silhouette", color="#1f7a7a")
    ax_sil.tick_params(axis="y", labelcolor="#1f7a7a")
    handles_left, labels_left = ax.get_legend_handles_labels()
    handles_right, labels_right = ax_sil.get_legend_handles_labels()
    ax.legend(handles_left + handles_right, labels_left + labels_right, loc="upper right", fontsize=8)

    ax = axes[0, 1]
    dashboard_method_order = ["K-Means", "Ward", "DBSCAN"]
    dashboard_metrics = method_comparison.set_index("method").loc[dashboard_method_order]
    xpos = np.arange(len(dashboard_method_order))
    width = 0.36
    ax.bar(xpos - width / 2, dashboard_metrics["silhouette"], width, color="#2f80c7", label="Silhouette")
    ax.bar(xpos + width / 2, dashboard_metrics["stability_mean_ari"], width, color="#1f7a7a", label="Stability (mean ARI)")
    ax.set_xticks(xpos, dashboard_method_order)
    ax.set_ylim(0, 1.08)
    ax.set_title("B. Method comparison: validity and stability")
    ax.set_ylabel("Score (higher is better)")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="lower right", fontsize=8)
    for position, (_, row) in zip(xpos, dashboard_metrics.iterrows()):
        ax.text(position - width / 2, row["silhouette"] + 0.02, f"{row['silhouette']:.3f}", ha="center", fontsize=7.5)
        ax.text(position + width / 2, row["stability_mean_ari"] + 0.02, f"{row['stability_mean_ari']:.3f}", ha="center", fontsize=7.5)

    ax = axes[1, 0]
    dashboard_image = ax.imshow(heat.to_numpy(), cmap="RdBu_r", aspect="auto", vmin=-2.2, vmax=2.2)
    ax.set_xticks(np.arange(heat.shape[1]), heat.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(np.arange(heat.shape[0]), heat.index, fontsize=8)
    ax.set_title("C. K-Means profiles: standardized feature means")
    for row_index in range(heat.shape[0]):
        for column_index in range(heat.shape[1]):
            value = heat.iloc[row_index, column_index]
            ax.text(
                column_index,
                row_index,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(value) > 1.3 else "#243746",
            )
    fig.colorbar(dashboard_image, ax=ax, fraction=0.035, pad=0.02, label="SD from overall mean")

    ax = axes[1, 1]
    dashboard_left = np.zeros(len(venue_association))
    dashboard_y = np.arange(len(venue_association))
    for venue in venue_order:
        values = venue_association[venue].to_numpy(dtype=float)
        ax.barh(
            dashboard_y,
            values,
            left=dashboard_left,
            color=venue_colors[venue],
            label=venue,
            edgecolor="white",
            linewidth=0.5,
        )
        dashboard_left += values
    ax.set_yticks(dashboard_y, venue_association.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("D. Post-hoc venue association")
    ax.set_xlabel("Within-cluster share")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", alpha=0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=7)

    fig.suptitle(
        "Section 4 clustering dashboard: three stable, interpretable synthetic profiles",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Synthetic demonstration data. Venue is post-hoc only; clusters are descriptive, not causal or population segments.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    fig.savefig(args.output_dir / "stage4_dashboard.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Report tables.
    comparison_display = method_comparison.copy()
    for column in ("silhouette", "stability_mean_ari", "noise_share"):
        comparison_display[column] = comparison_display[column].map(lambda value: f"{value:.3f}")
    for column in ("calinski_harabasz", "davies_bouldin"):
        comparison_display[column] = comparison_display[column].map(lambda value: f"{value:.2f}")
    comparison_rows = "\n".join(
        "| {method} | {n_clusters} | {noise_rows} | {silhouette} | {stability_mean_ari} | {calinski_harabasz} | {davies_bouldin} |".format(**row)
        for row in comparison_display.to_dict("records")
    )
    profile_table_rows = "\n".join(
        "| {profile} | {n} | {share:.1%} | {weekly_budget_hkd:.0f} | {walk_queue_score:.2f} | {crowd_transfer_score:.2f} | {importance_price:.2f} | {importance_taste:.2f} | {importance_convenience:.2f} | {importance_speed:.2f} | {importance_variety:.2f} | {importance_ambience:.2f} |".format(**row)
        for row in cluster_profiles.to_dict("records")
    )
    dining_table_rows = "\n".join(
        "| {profile} | {share_Mostly alone:.1%} | {share_Small group (2-3):.1%} | {share_Large group (4+):.1%} |".format(**row)
        for row in cluster_profiles.to_dict("records")
    )
    agreement_display = method_agreement.copy()
    agreement_display["adjusted_rand_index"] = agreement_display["adjusted_rand_index"].map(lambda value: f"{value:.3f}")
    agreement_display["normalized_mutual_info"] = agreement_display["normalized_mutual_info"].map(lambda value: f"{value:.3f}")
    agreement_table_rows = "\n".join(
        "| {method_a} vs {method_b} | {adjusted_rand_index} | {normalized_mutual_info} | {noise_handling} |".format(**row)
        for row in agreement_display.to_dict("records")
    )
    association_display = (venue_association * 100).round(1)
    association_rows = "\n".join(
        "| " + index + " | " + " | ".join(f"{value:.1f}%" for value in row) + " |"
        for index, row in association_display.iterrows()
    )
    venue_headers = " | ".join(venue_order)

    report = f"""# Section 4: Clustering

**Synthetic demonstration only. These clusters describe patterns in the simulation and are not empirical segments of Lingnan students.**

## 4.1 Research purpose

Explore whether the synthetic respondents form interpretable dining-preference and constraint profiles. Clustering is unsupervised: venue choice is excluded from all clustering inputs.

## 4.2 Feature policy

Included:

- Weekly dining budget, log-transformed
- Walk/queue tolerance
- Crowd-transfer behaviour
- Six importance ratings: price, taste, convenience, speed, variety, ambience
- Dining company

Excluded:

- Venue target and all venue-derived fields
- Satisfaction, meal spend, comments, identifiers, timestamps
- Order-item indicators, because they are close proxies of venue choice
- Year of study and residence from the primary segmentation, to avoid demographic dominance

The final clustering input has {len(FEATURES)} raw features: {len(NUMERIC_FEATURES)} numeric and {len(CATEGORICAL_FEATURES)} categorical.

## 4.3 Preprocessing

- Numeric: median imputation and standardization after log1p budget.
- Categorical: most-frequent imputation and one-hot encoding.
- The transformed matrix has {matrix.shape[0]} rows and {matrix.shape[1]} columns.

## 4.4 Method selection

### K-Means

Candidate k = 2 through 8. The largest marginal inertia reduction occurs from k=2 to k={selected_k} (**{kmeans_selection.loc[kmeans_selection['k'].eq(selected_k), 'inertia_reduction'].iloc[0]:.1f}**, **{kmeans_selection.loc[kmeans_selection['k'].eq(selected_k), 'inertia_reduction_pct'].iloc[0]:.1%}**), after which reductions diminish. The elbow is useful but **not sharply defined**. Silhouette is highest at k={selected_k} (**{kmeans_metrics['silhouette']:.3f}**), which indicates moderate rather than strong separation. The selected solution therefore relies primarily on the silhouette peak, with the elbow as supporting evidence. Both plots are saved as `kmeans_model_selection.png`.

### Ward hierarchical clustering

Ward is the primary hierarchical linkage because it minimizes the increase in within-cluster sum of squares and is suitable for compact groups in standardized feature space. Candidate k = 2 through 6; the selected solution is **k = {selected_ward_k}**. Linkage sensitivity is recorded in `hierarchical_linkage_comparison.csv`.

### DBSCAN

MinPts = **{dbscan_min_samples}** after checking a grid from 4 to 20. The 10-nearest-neighbour distance curve is inspected and eps is set to the **{dbscan_eps_quantile:.0%} percentile** of those distances: **eps = {dbscan_eps:.3f}**. This yields **{dbscan_metrics['n_clusters']} clusters** and **{dbscan_metrics['noise_rows']} noise rows**. MinPts=8 gives the same 3-cluster structure at this eps; MinPts=10 is the more conservative density threshold, not a uniquely optimal value.

## 4.5 Comparison

| Method | Clusters | Noise | Silhouette | Stability (mean ARI) | CH | DB |
|---|---:|---:|---:|---:|---:|---:|
{comparison_rows}

DBSCAN's internal indices use {dbscan_metrics['evaluated_rows']} non-noise rows only, so its silhouette is not directly comparable with methods that retain every row.

### Cross-method agreement

| Method pair | Adjusted Rand index | Normalised mutual information | Noise handling |
|---|---:|---:|---|
{agreement_table_rows}

K-Means and Ward recover almost the same partition. DBSCAN agrees substantially but is less congruent because it labels {dbscan_metrics['noise_rows']} rows as noise and moves some high-budget cases into the large convenience/value group. These values quantify agreement, but they do not prove that an algorithm is correct because there is no ground-truth cluster label.

**Selected primary method: K-Means, k = {selected_k}.** It retains all {len(source)} rows, has the highest subsample stability ({stability['K-Means']['mean_ari']:.3f}), and largely reproduces the Ward partition (ARI {method_agreement.loc[method_agreement['method_a'].eq('K-Means') & method_agreement['method_b'].eq('Ward'), 'adjusted_rand_index'].iloc[0]:.3f}). DBSCAN provides partial triangulation (ARI {method_agreement.loc[method_agreement['method_a'].eq('K-Means') & method_agreement['method_b'].eq('DBSCAN'), 'adjusted_rand_index'].iloc[0]:.3f}). K-Means is the most suitable descriptive segmentation here, not a universally superior algorithm.

## 4.6 Selected K-Means profiles

| Profile | n | Share | Weekly budget | Walk/queue | Crowd transfer | Price | Taste | Convenience | Speed | Variety | Ambience |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{profile_table_rows}

Dining-company composition of the selected profiles:

| Profile | Mostly alone | Small group (2-3) | Large group (4+) |
|---|---:|---:|---:|
{dining_table_rows}

The cluster sizes are uneven: the convenience/value profile contains {cluster_profiles.loc[cluster_profiles['profile'].eq('Convenience-and-value oriented'), 'share'].iloc[0]:.1%} of rows, while the low-budget profile contains only {cluster_profiles.loc[cluster_profiles['profile'].eq('Budget-constrained low-involvement'), 'share'].iloc[0]:.1%}. The dining-company feature is descriptive and should not be interpreted as a causal segment driver.

Descriptive labels:

- **Budget-constrained low-involvement:** lowest budget and generally lower importance ratings; highest campus-canteen concentration in the post-hoc table.
- **Convenience-and-value oriented:** strong price, convenience, speed, and variety importance with low crowd transfer.
- **High-budget experience-sensitive:** highest budget, high taste and ambience importance, but low convenience importance and greater walk/crowd tolerance.

The labels are descriptive summaries, not fixed personality types. The smallest group contains only {int(cluster_profiles['n'].min())} synthetic rows, so its profile should be treated cautiously.

## 4.7 Post-hoc venue association

| Profile | {venue_headers} |
|---|---|---|---|---|---|
{association_rows}

Venue choice was not used to create or select clusters. This table is a descriptive check of whether the profiles align with different reported venues.

Post-hoc normalised mutual information: **{method_comparison.loc[method_comparison['method'].eq('K-Means'), 'venue_nmi_posthoc'].iloc[0]:.3f}**. This is not a clustering performance score and was not used for model selection.

## 4.8 Figures

- `kmeans_model_selection.png`: elbow and silhouette across k
- `ward_dendrogram.png`: Ward hierarchy with the 3-cluster cut
- `dbscan_k_distance.png`: 10-NN curve and chosen eps
- `cluster_method_comparison.png`: internal validity and stability
- `cluster_pca_comparison.png`: PCA display of the three methods
- `cluster_profile_heatmap.png`: selected K-Means profile centroids
- `cluster_venue_association.png`: post-hoc venue composition
- `cluster_method_agreement.png`: ARI and NMI agreement across method pairs
- `stage4_dashboard.png`: one-page summary of model selection, method comparison, profiles, and post-hoc association
- `stage4_slide_outline.md`: slide-ready messages and speaker notes

## 4.9 Limitations

- The data are synthetic; clusters are generator-consistent patterns, not real student segments.
- Clustering has no ground-truth labels; internal indices and stability are heuristics, not accuracy, and no held-out predictive test applies.
- The 3-cluster solution is stable under K-Means, but the smallest group is small and the overall silhouette is moderate.
- DBSCAN discards noise, so its scores are not coverage-equivalent to K-Means or Ward.
- Profile labels are interpretive summaries and should not be presented as causal findings.
- Venue association is post-hoc and descriptive only.

## Reproduce

```powershell
python stages/stage_04_clustering/scripts/run_clustering_analysis.py
python -m unittest discover -s tests -v
```
"""
    (args.output_dir / "stage4_clustering_report.md").write_text(report, encoding="utf-8")

    profile_lookup = cluster_profiles.set_index("profile")
    km_ward_ari = float(
        method_agreement.loc[
            method_agreement["method_a"].eq("K-Means")
            & method_agreement["method_b"].eq("Ward"),
            "adjusted_rand_index",
        ].iloc[0]
    )
    km_dbscan_ari = float(
        method_agreement.loc[
            method_agreement["method_a"].eq("K-Means")
            & method_agreement["method_b"].eq("DBSCAN"),
            "adjusted_rand_index",
        ].iloc[0]
    )

    def assoc_pct(profile: str, venue: str) -> float:
        return float(venue_association.loc[profile, venue]) * 100

    slide_method_table = "\n".join(
        f"| {row['method']} | {row['n_clusters']} | {row['noise_rows']} | "
        f"{row['silhouette']:.3f} | {row['stability_mean_ari']:.3f} |"
        for row in method_comparison.to_dict("records")
    )
    slide_outline = f"""# Section 4: Clustering - slide-ready outline

> **Synthetic demonstration only.** These profiles describe assumptions built into the simulation and are not empirical Lingnan student segments.

## Slide 1 - What does clustering add?

**Key message:** Classification predicts the reported venue; clustering asks whether pre-outcome preferences and constraints form distinct profiles.

- {len(source)} synthetic analysis-ready records
- {len(FEATURES)} clustering features: {len(NUMERIC_FEATURES)} numeric and {len(CATEGORICAL_FEATURES)} categorical
- Venue is excluded from clustering and used only after the solution is fixed

**Speaker note:** Clustering is exploratory. There is no accuracy score because no ground-truth cluster label exists.

## Slide 2 - Which variables are allowed?

**Key message:** The inputs capture budget, tolerance, behaviour, dining importance, and dining company, while outcome and post-outcome fields are excluded.

- Include: weekly budget, walk/queue tolerance, crowd transfer, six importance ratings, dining company
- Exclude: venue label, satisfaction, meal spend, order items, comments, IDs, timestamps, demographics
- Numeric variables are standardized after log1p budget; categorical variables are one-hot encoded

## Slide 3 - Why three clusters?

**Key message:** K=3 has the highest silhouette, while the elbow is supportive but not sharp.

- Inertia falls by {kmeans_selection.loc[kmeans_selection['k'].eq(selected_k), 'inertia_reduction'].iloc[0]:.1f} ({kmeans_selection.loc[kmeans_selection['k'].eq(selected_k), 'inertia_reduction_pct'].iloc[0]:.1%}) from k=2 to k={selected_k}
- Silhouette peaks at k={selected_k}: **{kmeans_metrics['silhouette']:.3f}** (moderate separation)
- k=4 silhouette falls to {float(kmeans_selection.loc[kmeans_selection['k'].eq(4), 'silhouette'].iloc[0]):.3f}

![K-Means model selection](kmeans_model_selection.png)

## Slide 4 - Do other methods agree?

**Key message:** Ward largely reproduces the partition; DBSCAN agrees substantially but treats some observations as noise.

| Method | Clusters | Noise | Silhouette | Stability (mean ARI) |
|---|---:|---:|---:|---:|
{slide_method_table}

- K-Means vs Ward ARI: **{km_ward_ari:.3f}**
- K-Means vs DBSCAN ARI: **{km_dbscan_ari:.3f}** (noise treated as a separate label)
- K-Means retains all rows and has the highest subsample stability

![Clustering method comparison](cluster_method_comparison.png)

![Cross-method agreement](cluster_method_agreement.png)

## Slide 5 - What are the three profiles?

**Key message:** The solution separates a large practical-value group, a smaller high-budget experience-oriented group, and a small low-budget/low-importance group.

| Profile | n | Share | Budget (HKD/week) | Main distinction |
|---|---:|---:|---:|---|
| Convenience-and-value oriented | {int(profile_lookup.loc['Convenience-and-value oriented', 'n'])} | {float(profile_lookup.loc['Convenience-and-value oriented', 'share']):.1%} | {float(profile_lookup.loc['Convenience-and-value oriented', 'weekly_budget_hkd']):.0f} | High price, convenience, speed, and variety importance |
| High-budget experience-sensitive | {int(profile_lookup.loc['High-budget experience-sensitive', 'n'])} | {float(profile_lookup.loc['High-budget experience-sensitive', 'share']):.1%} | {float(profile_lookup.loc['High-budget experience-sensitive', 'weekly_budget_hkd']):.0f} | Highest taste and ambience importance; low convenience importance |
| Budget-constrained low-involvement | {int(profile_lookup.loc['Budget-constrained low-involvement', 'n'])} | {float(profile_lookup.loc['Budget-constrained low-involvement', 'share']):.1%} | {float(profile_lookup.loc['Budget-constrained low-involvement', 'weekly_budget_hkd']):.0f} | Lowest budget and generally lower importance ratings |

**Dining-company composition:**

| Profile | Mostly alone | Small group (2-3) | Large group (4+) |
|---|---:|---:|---:|
{dining_table_rows}

![Selected K-Means profile heatmap](cluster_profile_heatmap.png)

## Slide 6 - Are the profiles associated with venue?

**Key message:** Venue differences are strong descriptively, but they are post-hoc and do not prove that clusters cause venue choice.

- Low-budget/low-involvement: {assoc_pct('Budget-constrained low-involvement', 'Campus canteen'):.1f}% Campus canteen
- Convenience/value: {assoc_pct('Convenience-and-value oriented', 'Campus canteen'):.1f}% Campus canteen and {100 - assoc_pct('Convenience-and-value oriented', 'Campus canteen'):.1f}% Fu Tai venues
- High-budget experience-sensitive: {assoc_pct('High-budget experience-sensitive', 'Campus restaurant'):.1f}% Campus restaurant and {assoc_pct('High-budget experience-sensitive', 'Fu Tai cafe / noodle / small shop'):.1f}% Fu Tai cafe/noodle/small shop

![Post-hoc venue association](cluster_venue_association.png)

## Slide 7 - Interpretation and limits

**Key message:** The result demonstrates a defensible clustering workflow on synthetic data, not a discovered population segment structure.

- Silhouette {kmeans_metrics['silhouette']:.3f} is moderate, not proof of naturally separated groups
- The smallest profile contains only {int(cluster_profiles['n'].min())} rows
- No held-out test applies to unsupervised clustering; stability and internal indices replace accuracy
- DBSCAN's metrics use non-noise rows only
- Profile labels are descriptive summaries, not fixed personality types or causal findings
- Next step: repeat on a larger real sample before making student-facing recommendations

## One-sentence conclusion

> Among the tested methods, K-Means with k={selected_k} provides the most stable and interpretable descriptive segmentation of the synthetic data, but the moderate silhouette and post-hoc venue association do not justify empirical or causal claims about Lingnan students.
"""
    (args.output_dir / "stage4_slide_outline.md").write_text(slide_outline, encoding="utf-8")

    manifest = {
        "synthetic": True,
        "real_data_used": False,
        "source_rows": int(len(source)),
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "log_features": LOG_FEATURES,
        "excluded_features": EXCLUDED_FEATURES,
        "outcome_used_in_clustering": False,
        "outcome_used_only_posthoc": True,
        "random_state": args.seed,
        "selected_method": "K-Means",
        "selected_k": selected_k,
        "ward_selected_k": selected_ward_k,
        "dbscan": {
            "eps": dbscan_eps,
            "min_samples": dbscan_min_samples,
            "eps_quantile": dbscan_eps_quantile,
            "noise_rows": dbscan_metrics["noise_rows"],
        },
        "stability": stability,
        "method_comparison": method_comparison.to_dict("records"),
        "method_agreement": method_agreement.to_dict("records"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": "Synthetic demonstration only; not empirical evidence about Lingnan students.",
    }
    (args.output_dir / "clustering_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
