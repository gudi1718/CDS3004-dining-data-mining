# Section 2: Similarity and Distance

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

- Respondent A: **R001** (row 1, Fu Tai)
- Respondent B: **R014** (row 13, Fu Tai)
- Metric: design-weighted Gower distance
- Pairwise distance: **0.014722**
- Same venue group: **True**

For numeric and ordinal features, the Gower contribution is the absolute difference
divided by that feature's observed range. Nominal and binary features contribute zero for
a match and one for a mismatch. Each feature difference is multiplied by its design
weight; the weighted total is divided by the available weight for the pair.

The full per-feature calculation is in worked_pair_feature_contributions.csv.

## 2.3 Nearest neighbour

Treating **R001** as the query, the nearest neighbour under the
primary mixed-data distance is **R014** at zero-based
row index **12** and Gower
distance **0.014722**.

This choice is deterministic: distances are sorted and the query itself is excluded.
Venue labels are not used to select the neighbour.

## 2.4 Raw versus standardized distance

For a diagnostic comparison, the nine numeric/ordinal profile variables are compared
using ordinary Euclidean distance before and after z-score standardization:

| Measure | Result |
|---|---:|
| Raw Euclidean distance | 5.099020 |
| Standardized Euclidean distance | 1.178288 |
| Raw / standardized ratio | 4.3275 |

### Lecture 3 scaling check

The same nine numeric/ordinal features are used to repeat the nearest-neighbour
search before and after standardization. This directly addresses the Lecture 3 question
of whether scaling changes the nearest neighbour.

| Scaling | Metric | Nearest neighbour | Zero-based row | Distance |
|---|---|---|---:|---:|
| Raw | Euclidean | R390 | 366 | 1.732051 |
| Standardized | Euclidean | R135 | 126 | 0.979656 |
| Raw | Manhattan | R390 | 366 | 3.000000 |
| Standardized | Manhattan | R135 | 126 | 1.041114 |

The nearest neighbour changes from **R390** before scaling to
**R135** after standardization. Both neighbours belong to the
same simulated venue group, but the change demonstrates why scaling must be documented and
must be fitted consistently.

Raw distances are dominated by variables reported in large units, especially weekly budget
in HKD. Standardization puts the variables on comparable scales. The final mixed-profile
analysis uses Gower distance rather than z-score Euclidean distance because most profile
variables are ordinal, nominal, or binary.

## 2.5 Whole-dataset sensitivity results

| Measure | Primary weighted Gower | Equal-feature Gower | Without crowd transfer |
|---|---:|---:|---:|
| Mean within-group distance | 0.3392 | 0.3463 | 0.3306 |
| Mean between-group distance | 0.3903 | 0.4077 | 0.3855 |
| Between - within | 0.0511 | 0.0614 | 0.0549 |
| Precomputed silhouette | 0.1142 | 0.1415 | 0.1224 |
| Nearest-neighbour same-group rate | 1.0000 | 0.9978 | 0.9978 |
| 10-NN same-group rate | 0.9989 | 0.9976 | 0.9989 |
| Random same-group probability | 0.5771 | 0.5771 | 0.5771 |

All three specifications produce positive between-minus-within separation. The result is
therefore not solely caused by the crowd_transfer_score variable.

## Interpretation

The similarity structure is very strong: approximately 99.89% of
10-nearest neighbours share the same simulated venue group, compared with a random
baseline of 57.71%. This indicates that the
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
- nearest_neighbors_top10.csv
- response_level_similarity.csv
- stage2_similarity_report.md
- stage2_similarity_overview.png
- run_manifest.json
