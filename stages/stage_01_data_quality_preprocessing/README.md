# Stage 1: Data quality and preprocessing

Status: active preprocessing stage with separate real-data and synthetic-data paths

## A. Real pilot data path

The real-data preprocessor is:

    scripts/preprocess_survey.py

It is gated by human decisions in:

    stages/stage_00_data_audit/review_decisions.csv

It does not modify raw data and produces no cleaned real dataset until all Stage 0 decisions are completed.

## B. Educational synthetic demonstration

The synthetic pathway is separate from the real survey.

### 1. Generate 500 simulated cases

    python stages\stage_01_data_quality_preprocessing\scripts\generate_synthetic_500.py

Outputs:

    data/synthetic/education_demo_500/
      SYNTHETIC_500_messy_raw.csv
      INTERNAL_ground_truth_500.csv
      INTERNAL_injected_issues.csv
      manifest.json

The presentation CSV has 20 questionnaire columns. The ground-truth and injected-issue files are internal benchmark references and must not be used as model features.

### 2. Run the cleaning benchmark

    python stages\stage_01_data_quality_preprocessing\scripts\run_synthetic_cleaning_benchmark.py

Outputs:

    stages/stage_01_data_quality_preprocessing/outputs/synthetic_demo/
      SYNTHETIC_500_analysis_ready.csv
      cleaning_decisions_applied.csv
      detected_issues.csv
      excluded_records.csv
      data_dictionary.csv
      cleaning_benchmark.md
      benchmark_metrics.json
      run_manifest.json

## Current synthetic results

| Measure | Result |
|---|---:|
| Generated base cases | 500 |
| Raw exports after duplicate injection | 518 |
| Retained analysis rows | 461 |
| Excluded raw exports | 57 |
| Plausible extreme rows retained | 14 |
| Planted-defect recall | 100.0% |

The cleaned synthetic dataset contains:

- 140 Campus main-venue cases
- 321 Fu Tai main-venue cases
- 8 missing weekly-budget values retained for later training-only imputation

## Cleaning policy used in the simulation

- Missing required, invalid category, invalid ordinal, invalid Likert, invalid numeric, and negative numeric values exclude the affected record.
- Appended duplicate exports are excluded while the earliest answer set remains.
- Zero budget becomes missing rather than HK$0.
- Q10 item-count issues are retained and logged.
- Spend-above-budget cues are retained and logged.
- IQR extreme values are retained and logged.
- A duplicate timestamp alone does not remove a record.

## Boundary

This stage does not perform train/test sampling, imputation, standardisation, model fitting, or model evaluation. These are modelling-stage operations.

Synthetic data must remain separate from the 17 real pilot responses.

