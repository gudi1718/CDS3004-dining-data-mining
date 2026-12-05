# CDS3004 project alignment and rubric checklist

Source reviewed: `C:\Users\Administrator\Downloads\SpecialTutorial.pdf` (20 pages).

Reference timestamp: 15 November 2026.

## Required project workflow

The tutorial presents six project activities and a five-section data-mining workflow.

Project activities:

1. Identify an interesting real-world problem.
2. Obtain, prepare, or generate appropriate data.
3. Apply appropriate data-mining techniques.
4. Evaluate the results.
5. Visualize and interpret findings.
6. Communicate what was learned.

The Section 2 template specifies these five analytical sections:

| Course section | Project folder | Current status |
|---|---|---|
| 1. Data Quality and Preprocessing | `stages/stage_01_data_quality_preprocessing` | Synthetic path complete and tested; real 17-row path gated |
| 2. Similarity and Distance | `stages/stage_02_similarity_distance` | Implemented and validated |
| 3. Classification and Model Evaluation | `stages/stage_03_classification_model_evaluation` | Implemented and validated: Decision Tree, k-NN, SVM, 5-fold CV, held-out test |
| 4. Clustering | `stages/stage_04_clustering` | Implemented and validated: K-Means, Ward, DBSCAN, stability and profile interpretation |
| 5. Association Rule Mining | `stages/stage_05_association_rule_mining` | Implemented and validated: Apriori, three transaction views, Q10 2/3-itemsets, incremental lift, redundancy flags, threshold sensitivity |

Stage 0 is an internal audit gate, not one of the five graded analysis sections. Stages 6
and 7 remain the communication and final-submission phases.

## Section 2 mapping

| CDS3004 task | Required evidence | Project evidence |
|---|---|---|
| 2.1 Pairwise distance | Show the selected pair, metric, and calculated distance | `worked_pair_summary.json`; `worked_pair_feature_contributions.csv` |
| 2.2 Nearest neighbour | Query object, nearest ID, row position, and distance | `nearest_neighbors_top10.csv`; `stage2_similarity_report.md` |
| 2.3 Raw vs standardized distance | Compare the same pair before and after standardization | `raw_vs_standardized_distance.csv`; `worked_pair_summary.json` |

Our group project extends the template with Gower distance, equal-weight sensitivity, a
crowd-transfer ablation, within/between-group distance, and 10-NN label agreement.

## Rubric: project itself

The tutorial's project rubric is worth 22% and contains 11 criteria. The table maps each
criterion to the evidence we need to retain.

| Rubric criterion | Weight in rubric | Required project evidence | Current project plan |
|---|---:|---|---|
| Problem definition | ~2% | Clear problem, constraints, alternatives | Separate Fu Tai from campus canteen as one binary choice; distinguish pilot evidence from simulation |
| Solution design | ~2% | Method linked to the question, with justified design | Five-section workflow; mixed-data Gower; leakage-safe classification; documented clustering and association-rule stages |
| Collect/load data and handle missing/noisy data | ~2% | All features characterized; missing/noisy data handled correctly | Stage 1 dictionary, issue log, exclusions, repairs, flags, raw preservation, benchmark |
| Feature selection | ~2% | Relevant features selected and irrelevant ones removed | Feature-policy tables in Sections 2 and 3; outcome and consequence variables excluded |
| Feature transformations | ~2% | Appropriate transformations and generated features | Budget log transform; ordinal scores; multi-select indicators; train-only imputation and scaling |
| Data visualization | ~2% | Appropriate, accurate visualizations | Stage 2 overview figure; later EDA/model/cluster figures |
| Apply different techniques | ~2% | Multiple appropriate methods used consistently | Similarity, classification, clustering, association-rule mining |
| Use techniques to learn models | ~2% | Correct procedure and settings; sound learned models | Decision Tree, k-NN, and SVM compared under one train/test protocol |
| Evaluate model performance | ~2% | Correct validation and testing | Stratified train/test split; 5-fold CV for model selection; untouched test set |
| Interpret results | ~2% | Correct interpretation with critical limitations | Every result labelled synthetic; no population or causal claims from 17 respondents |
| Apply models to new examples | ~2% | Apply model to new cases and explain decisions | Intended holdout/exemplar demonstration, only if a defensible fitted model exists |

## Rubric: presentation

The presentation rubric is worth 8% and emphasises:

1. Pacing and use of time.
2. Clear, logical organization and relevant content.
3. Effective, balanced use of presentation tools.
4. Body language, eye contact, and voice.
5. Attention and audience motivation.
6. Professional role and appropriate dress.
7. Clear speech, grammatical accuracy, and pronunciation.

Deck implications:

- Put the research question and data limitation on the first content slide.
- Use one slide per analytical section, not four questionnaire screenshots.
- Show code evidence for each required output.
- Keep full audit tables and questionnaire screens in the appendix.
- Rehearse to the allocated time; the rubric deducts for significant under/overruns.

## Submission requirements

The tutorial states one ZIP should contain:

- a README including the public GitHub repository URL;
- the downloaded project code folder;
- the project report as PDF only;
- each member's contribution statement;
- each member's agent-use trajectory/history.

The notebook assignment separately requires both `.ipynb` and compiled PDF, but that is the
individual take-home assignment, not the group-project submission. Do not conflate the two
submission formats.

## Required separation

- The 17 real pilot responses and 500 synthetic cases remain separate.
- Synthetic data are pilot-seeded simulation, not observed student responses.
- Synthetic benchmark performance is not empirical evidence about Lingnan students.
- Raw evidence remains unchanged; every cleaning rule and exclusion remains reproducible.
- Agent use must be documented and human-verified, not presented as a substitute for
  judgement.

## Section 5 evidence

- `association_rules.csv`: context-to-venue rules with no order-item antecedents
- `dining_combination_rules.csv`: venue-free meal/order rules
- `threshold_sensitivity.csv`: 12 support/confidence combinations
- `stage5_association_report.md`: metric definitions, baseline comparison, and limitations
- `stage5_dashboard.png`: report-ready summary figure
- `association_manifest.json`: input hash, thresholds, counts, and claim boundary
- `q10_food_venue_report.md`: Q10 food/drink plus venue result, interpretation, and caveats
- `q10_2itemsets.csv` and `q10_3itemsets.csv`: the requested one-food and two-food venue views
- `q10_incremental_lift.png`: food-pair gain over the best single-food rule

The Stage 5 gate requires the views to remain separate: order items cannot explain venue in the
context view, while the dedicated Q10 view may combine order items with venue because that is
the explicit research question. Q10 results are descriptive, not causal.

## Immediate next gate

Section 6 should begin only after this checklist is accepted:

- all 53 tests remain green;
- Stage 5 rules have support, confidence, and lift interpreted together;
- redundancy and threshold sensitivity are visible in the report;
- every synthetic claim is labelled as a method demonstration rather than empirical evidence.
