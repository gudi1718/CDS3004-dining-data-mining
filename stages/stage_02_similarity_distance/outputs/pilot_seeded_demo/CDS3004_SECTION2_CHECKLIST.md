# CDS3004 Section 2 submission checklist

**Synthetic demonstration only. Rows are simulated, not observed student responses.**

## Aligned graded tasks

- [x] **2.1 Pairwise distance:** query R001 vs R014; metric and distance shown.
- [x] **2.2 Nearest neighbour:** nearest response ID, zero-based row index, and distance shown.
- [x] **2.3 Raw vs standardized distance:** same pair compared before and after z-score standardization.

## Numerical evidence

| Check | Result | File |
|---|---:|---|
| Query | R001 | `worked_pair_summary.json` |
| Nearest neighbour | R014 | `worked_pair_summary.json` |
| Query row, zero-based | 0 | `worked_pair_summary.json` |
| Nearest-neighbour row, zero-based | 12 | `worked_pair_summary.json` |
| Gower distance | 0.014722 | `worked_pair_summary.json` |
| Raw Euclidean distance | 5.099020 | `worked_pair_summary.json` |
| Standardized Euclidean distance | 1.178288 | `worked_pair_summary.json` |
| Raw / standardized ratio | 4.3275 | `worked_pair_summary.json` |
| Raw nearest neighbour (Euclidean/Manhattan) | R390 | `numeric_scaling_nearest_neighbors.csv` |
| Standardized nearest neighbour (Euclidean/Manhattan) | R135 | `numeric_scaling_nearest_neighbors.csv` |

The zero-based row positions correspond to one-based rows 1 and 13 in
`SYNTHETIC_500_analysis_ready.csv`.

## Whole-dataset checks

- [x] Outcome excluded from distance construction.
- [x] Venue labels used only after the matrix is computed.
- [x] Equal-feature weighting sensitivity completed.
- [x] Crowd-transfer ablation completed.
- [x] Lecture 3 scaling comparison completed; nearest neighbour changes from R390 to R135.
- [x] Distance matrix symmetric with a zero diagonal.
- [x] Automated checks pass.

## Claims

- [x] Described as a property of the synthetic generator.
- [x] No causal claim.
- [x] No population claim.
- [x] No claim that 500 synthetic cases are real respondents.

## Files to show or cite

- `stage2_similarity_report.md`
- `stage2_similarity_overview.png`
- `worked_pair_summary.json`
- `worked_pair_feature_contributions.csv`
- `raw_vs_standardized_distance.csv`
- `numeric_scaling_nearest_neighbors.csv`
- `label_separation_metrics.csv`
- `run_manifest.json`

## Remaining limitation

The real pilot has only 17 responses, and its cleaning has not yet been completed. This
section therefore demonstrates the method on the pilot-seeded synthetic track and does not
answer the research question empirically.
