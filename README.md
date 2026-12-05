# Lingnan campus dining data-mining project

## Public project repository

[https://github.com/gudi1718/CDS3004-dining-data-mining](https://github.com/gudi1718/CDS3004-dining-data-mining)

The repository must remain public until marking is complete.

Research question:

> Which factors are associated with Lingnan University students' choice between campus dining and restaurants in Fu Tai Estate?

## Current status

- Stage 0 real-data audit: complete
- Stage 1 real-data preprocessor: implemented and gated by human decisions
- Real-data cleaning: not run
- 500-case pilot-seeded synthetic educational dataset: generated
- Synthetic data quality audit: validated (95/95 planted defects detected)
- Section 2 similarity analysis: complete and validated
- Section 3 classification, 5-fold CV, and held-out evaluation: complete and validated
- Decision Tree, k-NN, and SVM comparison: complete
- Section 4 clustering, stability, profiles, agreement analysis, and figures: complete
- Section 5 association rules, three transaction views, Q10 2/3-itemsets, incremental lift, sensitivity, text and PNG deliverables: complete (53/53 tests passed)

Read the synthetic notice before preparing slides:

    docs/SYNTHETIC_DATA_NOTICE.md

## Data separation

Real pilot responses:

    data/raw/survey_responses.csv

Synthetic educational cases:

    data/synthetic/pilot_seeded_500/SYNTHETIC_PILOT_SEEDED_500_messy_raw.csv

Never merge these datasets. The 500 cases are simulation data, not observed student responses.

## Stage folders

    stages/
      stage_00_data_audit/
      stage_01_data_quality_preprocessing/
      stage_02_similarity_distance/
      stage_03_classification_model_evaluation/
      stage_04_clustering/
      stage_05_association_rule_mining/
      stage_06_visualization_interpretation/
      stage_07_final_report_submission/

See [stages/README.md](stages/README.md) for the stage map and
[docs/CDS3004_PROJECT_ALIGNMENT.md](docs/CDS3004_PROJECT_ALIGNMENT.md) for the course
rubric mapping.

## Course structure

The project follows the five analytical sections in `SpecialTutorial.pdf`:

1. Data Quality and Preprocessing
2. Similarity and Distance
3. Classification and Model Evaluation
4. Clustering
5. Association Rule Mining

## Pilot-seeded synthetic workflow

Generate 500 messy cases from the 17 real pilot response seeds:

    python stages\stage_01_data_quality_preprocessing\scripts\generate_pilot_seeded_500.py

Run the cleaning benchmark with the pilot-seeded paths:

    python stages\stage_01_data_quality_preprocessing\scripts\run_synthetic_cleaning_benchmark.py --raw data\synthetic\pilot_seeded_500\SYNTHETIC_PILOT_SEEDED_500_messy_raw.csv --ground-truth data\synthetic\pilot_seeded_500\INTERNAL_pilot_seeded_ground_truth_500.csv --issues data\synthetic\pilot_seeded_500\INTERNAL_pilot_seeded_injected_issues.csv --output-dir stages\stage_01_data_quality_preprocessing\outputs\pilot_seeded_demo

Run the Section 2 similarity and distance analysis:

    python stages/stage_02_similarity_distance/scripts/run_similarity_analysis.py
    python stages/stage_02_similarity_distance/scripts/make_stage2_figure.py

Train and compare Decision Tree, k-NN, and SVM:

    python stages/stage_03_classification_model_evaluation/scripts/run_classification_models.py

Run the Section 4 clustering analysis:

    python stages/stage_04_clustering/scripts/run_clustering_analysis.py

Run the Section 5 association-rule analysis:

    python stages/stage_05_association_rule_mining/scripts/run_association_rules.py

Generated results:

- 500 base simulation cases
- 518 exported rows after duplicate injection
- 461 analysis rows after cleaning
- 369 training rows
- 92 test rows
- Section 2 worked pair: R001 to R014, Gower distance 0.014722
- Section 2 similarity figure and report generated under `stage_02_similarity_distance/outputs/pilot_seeded_demo`
- Section 5 outputs: 343 context/venue rules, 81 meal/order rules, and 22 Q10 food-to-venue rules before redundancy flags
- Q10 view: 16 frequent 2-itemsets, 41 frequent 3-itemsets, 17 non-redundant rules, 15 non-redundant pairs, and 13 pairs with positive incremental lift
- Q10 exclusions: 14 of 461 rows outside the required 2-4 item count; 447 valid Q10 transactions
- No PowerPoint is generated for Stage 5; use the Markdown report, CSV tables, and PNG figures directly

## Real pilot workflow

Complete human decisions in:

    stages/stage_00_data_audit/review_decisions.csv

Then run the gate check:

    python stages\stage_01_data_quality_preprocessing\scripts\preprocess_survey.py --check-only

The real-data cleaning script intentionally produces no analysis file while decisions are incomplete.

## Setup

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Tests

    python -m unittest discover -s tests -v

Tests in the active suite use synthetic data only. The current suite has 53 passing tests,
including the Section 2 worked pair, nearest neighbour, scaling comparison,
leakage-policy checks, cross-method clustering agreement, Apriori support correctness,
association-rule metric definitions, Q10 2/3-itemset integrity, incremental-lift
calculation, feature-view isolation, and required Stage 5 text/CSV/PNG outputs.

## Main cautions

1. The real sample has 17 responses and is a pilot.
2. The 500 cases are pilot-seeded simulation cases and must be labelled as simulation.
3. The generator contains deliberate assumptions about price, convenience, taste, variety, and crowd response.
4. Classifiers can recover those assumptions; this does not create empirical evidence.
5. Do not use synthetic results to claim why real Lingnan students choose Fu Tai.

