# Project stages

The raw survey snapshot is kept at:

```text
data/raw/survey_responses.csv
```

Do not edit, overwrite, or manually clean this file. Every stage reads an explicit input
and writes to its own outputs folder.

## CDS3004 five-section workflow

The course workflow in `SpecialTutorial.pdf` uses five analytical sections:

| Section | Project folder | Purpose |
|---|---|---|
| 1 | `stage_01_data_quality_preprocessing` | Data quality, cleaning, feature preparation |
| 2 | `stage_02_similarity_distance` | Pairwise distance, nearest neighbour, scale comparison |
| 3 | `stage_03_classification_model_evaluation` | Classification, validation, evaluation |
| 4 | `stage_04_clustering` | Cluster discovery and interpretation |
| 5 | `stage_05_association_rule_mining` | Co-occurrence rules and thresholds |

Stage 0 is an internal audit gate before cleaning. Stages 6 and 7 handle visualization and
submission, but they are not additional CDS3004 analysis sections.

## Full stage map

| Stage | Folder | Main purpose | Gate before proceeding |
|---|---|---|---|
| 0 | stage_00_data_audit | Read-only review of suspicious values | Human decisions recorded |
| 1 | stage_01_data_quality_preprocessing | Missing values, invalid codes, duplicates, approved corrections, cleaned analysis data | Raw data preserved and exclusions documented |
| 2 | stage_02_similarity_distance | Pairwise distance, nearest neighbour, scale sensitivity | Features and scaling justified |
| 3 | stage_03_classification_model_evaluation | Predict campus versus Fu Tai main-venue group if sample size permits | Proper train/test or cross-validation |
| 4 | stage_04_clustering | Explore student segments if sample size permits | Cluster evaluation and interpretation |
| 5 | stage_05_association_rule_mining | Mine co-occurring reasons, food choices, and behaviours | Support and confidence interpreted cautiously |
| 6 | stage_06_visualization_interpretation | Prepare report-ready figures and interpretations | Claims supported by evidence |
| 7 | stage_07_final_report_submission | Report, presentation, reproducibility, GitHub and ZIP | All claims, limitations, and contributions documented |

## Rules

1. Preserve raw evidence.
2. Flag first; do not delete automatically.
3. Record every exclusion with a reason.
4. Do not merge synthetic data with real responses.
5. Do not make population claims from the current pilot sample.
6. Synthetic data are a method demonstration, not observed student opinion.
7. Each section must produce a reviewable artifact before the next begins.
