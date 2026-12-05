# Section 4: Clustering

Status: implemented and validated on the synthetic educational track.

## Purpose

Explore whether the synthetic respondents form interpretable dining-preference and
constraint profiles. Clustering is unsupervised, so venue choice is excluded from every
clustering input and used only for descriptive post-hoc comparison.

This is a method demonstration. The clusters reflect assumptions built into the synthetic
generator, not observed segments of Lingnan students.

## Data and feature policy

Input: `stages/stage_01_data_quality_preprocessing/outputs/pilot_seeded_demo/SYNTHETIC_500_analysis_ready.csv`

Outputs: `stages/stage_04_clustering/outputs/pilot_seeded_demo/`

Included (10 raw features):

- Weekly dining budget, log-transformed
- Walk/queue tolerance and crowd-transfer behaviour
- Six importance ratings: price, taste, convenience, speed, variety, ambience
- Dining company

Excluded:

- Venue target and all venue-derived labels
- Satisfaction, meal spend, comments, identifiers, timestamps
- Order-item flags, which are close proxies of venue choice
- Year of study and residence from primary segmentation, to avoid demographic dominance

## Methods

| Method | Search | Selected |
|---|---|---|
| K-Means | k = 2-8, 50 initialisations | k=3, 100 final initialisations |
| Ward hierarchical | k = 2-6; single/complete/average/ward linkage sensitivity checked | k=3 |
| DBSCAN | MinPts=10; eps from the 95th percentile of 10-NN distances | eps=1.999, 3 clusters, 12 noise rows |

All numeric features are median-imputed and standardized after log1p budget. Categorical
data use most-frequent imputation and non-redundant one-hot encoding.

## Results

| Method | Clusters | Noise | Silhouette | Stability (mean ARI) | CH | DB |
|---|---:|---:|---:|---:|---:|---:|
| K-Means | 3 | 0 | 0.343 | 0.999 | 147.69 | 1.05 |
| Ward | 3 | 0 | 0.338 | 0.946 | 143.36 | 1.03 |
| DBSCAN | 3 | 12 | 0.361 | 0.887 | 141.15 | 0.89 |

DBSCAN's indices use only the 449 non-noise rows, so its scores are not directly
coverage-equivalent to K-Means and Ward.

Selected primary segmentation: **K-Means, k=3**.

- Retains all 461 rows.
- Highest repeated-subsample stability: mean ARI 0.999; minimum ARI 0.978.
- Closely matches the Ward partition: ARI 0.967; NMI 0.935.
- Partially agrees with DBSCAN when noise is treated as a separate label: ARI 0.749;
  NMI 0.690.
- The silhouette of 0.343 is moderate, so the result is a useful descriptive solution,
  not proof of naturally separated population groups.

## Cross-method agreement

| Method pair | ARI | NMI | Interpretation |
|---|---:|---:|---|
| K-Means vs Ward | 0.967 | 0.935 | Almost the same partition |
| K-Means vs DBSCAN | 0.749 | 0.690 | Substantial but weaker agreement |
| Ward vs DBSCAN | 0.738 | 0.704 | Substantial but weaker agreement |

DBSCAN metrics are computed on non-noise rows; these agreements treat all 12 DBSCAN noise
points as one additional label for the ARI/NMI calculation.

## Selected profiles

| Profile | n | Share | Budget (HKD/week) | Price | Taste | Convenience | Speed | Variety | Ambience |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| High-budget experience-sensitive | 80 | 17.4% | 1131 | 3.69 | 4.61 | 1.43 | 2.06 | 3.30 | 4.62 |
| Convenience-and-value oriented | 349 | 75.7% | 528 | 4.30 | 4.26 | 4.14 | 3.67 | 4.56 | 4.08 |
| Budget-constrained low-involvement | 32 | 6.9% | 194 | 2.03 | 1.91 | 1.91 | 2.91 | 3.09 | 2.06 |

Labels are descriptive summaries. The smallest group has only 32 synthetic rows and should
be interpreted cautiously.

Dining-company composition also differs descriptively: the high-budget profile is 62.5%
mostly alone, the convenience/value profile is 53.0% small-group, and the low-budget
profile is 93.8% small-group. Dining company is one clustering input, so these shares are
profile description rather than an independent post-hoc finding.

## Post-hoc venue association

Venue was not used for clustering or model selection. K-Means profiles show a descriptive
association with reported main venue:

- Budget-constrained profile: 90.6% Campus canteen.
- Convenience/value profile: 59.0% Fu Tai, with 22.1% Campus canteen.
- High-budget profile: 60.0% Fu Tai cafe/noodle/small shop and 35.0% Campus restaurant.

Post-hoc normalised mutual information with venue: 0.271. This is not a clustering
performance score and was not used to select models.

## Four-slide presentation set

The slide-ready clustering sequence is stored in `outputs/clustering_four_slides/`. The editable deck is `clustering_section_4_slides_v2.pptx`; the four rendered PNGs and a combined preview are alongside it.

1. K-Means scatter plot and three-profile interpretation.
2. Ward scatter plot and a legible nested-cluster dendrogram.
3. DBSCAN scatter plot with core, border, and noise points separated.
4. Method selection using cluster count, silhouette, stability, coverage, and cross-method agreement.

The scatter plots and four-slide selection table are native, editable PowerPoint objects. Speaker notes
explain the PCA display, the three-cluster dendrogram cut, DBSCAN point roles, and the synthetic-data
limitation. The deck has four total slides and does not add a cover.

## Lecture alignment

See `docs/LECTURE8-9_CLUSTERING_ALIGNMENT.md` for the L8/L9 mapping and claim boundaries.

## Run

```powershell
python stages/stage_04_clustering/scripts/run_clustering_analysis.py
python -m unittest discover -s tests -v
```

Current suite: **37/37 tests passed**.

## Main outputs

- `outputs/pilot_seeded_demo/stage4_clustering_report.md`
- `outputs/pilot_seeded_demo/cluster_method_comparison.csv`
- `outputs/pilot_seeded_demo/kmeans_model_selection.csv`
- `outputs/pilot_seeded_demo/hierarchical_linkage_comparison.csv`
- `outputs/pilot_seeded_demo/dbscan_parameter_grid.csv`
- `outputs/pilot_seeded_demo/cluster_assignments.csv`
- `outputs/pilot_seeded_demo/cluster_profiles.csv`
- `outputs/pilot_seeded_demo/cluster_venue_association.csv`
- `outputs/pilot_seeded_demo/cluster_method_agreement.csv`
- `outputs/pilot_seeded_demo/kmeans_model_selection.png`
- `outputs/pilot_seeded_demo/ward_dendrogram.png`
- `outputs/pilot_seeded_demo/dbscan_k_distance.png`
- `outputs/pilot_seeded_demo/cluster_method_comparison.png`
- `outputs/pilot_seeded_demo/cluster_pca_comparison.png`
- `outputs/pilot_seeded_demo/cluster_profile_heatmap.png`
- `outputs/pilot_seeded_demo/cluster_venue_association.png`
- `outputs/pilot_seeded_demo/cluster_method_agreement.png`
- `outputs/pilot_seeded_demo/stage4_dashboard.png`
- `outputs/pilot_seeded_demo/stage4_slide_outline.md`
