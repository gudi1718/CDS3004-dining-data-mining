# Section 2: Similarity and Distance

Status: implemented on the synthetic educational track; real-data analysis is gated by
completion of the 17-response pilot cleaning decisions.

## Alignment with CDS3004

This folder follows the five-section course workflow from `SpecialTutorial.pdf`:

1. Data Quality and Preprocessing
2. Similarity and Distance
3. Classification and Model Evaluation
4. Clustering
5. Association Rule Mining

Section 2 addresses the three graded tasks in the course template:

| Course task | Project implementation | Output |
|---|---|---|
| 2.1 Pairwise distance | Worked Gower pair R001 vs nearest R014, with per-feature contributions | `worked_pair_feature_contributions.csv`, `worked_pair_summary.json` |
| 2.2 Nearest neighbour | Query R001, deterministic nearest neighbour excluding itself | `nearest_neighbors_top10.csv` |
| 2.3 Raw vs standardized distance | Nine numeric/ordinal features compared under raw and z-score Euclidean distance | `raw_vs_standardized_distance.csv`, `worked_pair_summary.json` |

The group project adds a whole-dataset similarity analysis beyond the assignment template:

- design-weighted Gower distance for mixed numeric, ordinal, nominal, and binary variables;
- equal-feature weighting as a sensitivity check;
- ablation without `crowd_transfer_score`, the feature most explicitly tied to Fu Tai;
- nearest-neighbour and 10-NN same-group agreement;
- within-group vs between-group distance;
- precomputed silhouette for descriptive separation.

## Run

```powershell
python stages/stage_02_similarity_distance/scripts/run_similarity_analysis.py
python stages/stage_02_similarity_distance/scripts/make_stage2_figure.py
python -m unittest discover -s tests -v
```

Input:

```text
stages/stage_01_data_quality_preprocessing/outputs/pilot_seeded_demo/SYNTHETIC_500_analysis_ready.csv
```

Output directory:

```text
stages/stage_02_similarity_distance/outputs/pilot_seeded_demo/
```

## Method

The primary profile distance uses 26 variables in four groups:

| Group | Variables | Weight |
|---|---|---:|
| Motivations | six importance ratings | 0.35 |
| Time and price constraints | log budget, walk/queue tolerance, crowd transfer | 0.25 |
| Context | year, residence, dining company | 0.20 |
| Behaviour | meal periods and order-item indicators | 0.20 |

Feature differences are normalized by observed range for numeric and ordinal variables,
and by exact mismatch for nominal and binary variables. Missing numeric comparisons are
omitted and the remaining weights are renormalized.

The outcome, venue labels, satisfaction ratings, meal spend, comments, timestamps, and
identifiers are excluded from distance construction. Venue labels are used only after
distances are calculated for the descriptive same-group checks.

## Current result

The primary 10-NN same-group rate is **99.89%**, compared with a random baseline of
**57.71%**. The between-minus-within distance is **+0.0511**. Removing
`crowd_transfer_score` leaves these conclusions essentially unchanged.

This is a property of the synthetic generator, not evidence about Lingnan students. The
strong structure is expected because the generator imposes assumptions on the simulated
profiles.

## Presentation-ready report

- `outputs/pilot_seeded_demo/stage2_similarity_report.md`
- `outputs/pilot_seeded_demo/stage2_similarity_overview.png`

## Boundary

This section is descriptive. It does not establish causality, estimate a population
parameter, or validate a classifier. Those claims require a larger real sample and a
separate modelling/evaluation stage.
