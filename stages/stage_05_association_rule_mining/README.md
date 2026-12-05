# Section 5: Association Rule Mining

Status: implemented and validated on the synthetic educational track.

## Purpose

Find answer combinations that occur together more often than expected from their separate
prevalences. The analysis uses association rules to generate descriptive hypotheses, not to
claim that one survey answer causes another.

This is a method demonstration on pilot-seeded simulation data. It is not evidence about the
population of Lingnan students.

## Data boundary

Input:

    stages/stage_01_data_quality_preprocessing/outputs/pilot_seeded_demo/SYNTHETIC_500_analysis_ready.csv

Outputs:

    stages/stage_05_association_rule_mining/outputs/pilot_seeded_demo/

The input has 461 analysis-ready synthetic records. The Q10 view uses 447 rows that satisfy the required 2-4 item count and records the 14 excluded rows separately. The 17 real pilot responses remain separate and are not used by this stage.

## Three transaction views

| View | Basket content | Consequent | Purpose |
|---|---|---|---|
| Decision context to venue | Year, residence, budget tertile, dining company, walk tolerance, crowd response, importance tiers, meal periods, and reported venue | One venue item | Descriptive context/venue association |
| Meal and order combination | Meal-period and ordered-item indicators only | One ordered item | Descriptive dining-basket co-occurrence |
| Q10 food/drink + venue | Q10 selected food/drink items plus reported venue | One venue item for the primary direction; food item(s) for the reverse view | Direct 2-itemset and 3-itemset screening |

The views are deliberately separate:

- Order items are excluded from the venue antecedents because they are post-outcome dining
  information.
- Venue is excluded from the dining view.
- Satisfaction, meal spend, comments, identifiers, and timestamps are excluded.
- Each respondent contributes exactly one transaction to each view.

## Method

The script implements Apriori level-wise candidate generation with support-based pruning.
Every retained rule has exactly one item on the consequent side.

Selected thresholds:

| Threshold | Value |
|---|---:|
| Minimum support | 0.03 |
| Minimum support count | 14 of 461 |
| Minimum confidence | 0.60 |
| Minimum lift | 1.10 |
| Maximum itemset size | 3 |

Rules are ranked by lift, confidence, and support. A longer rule is marked `is_redundant`
when a simpler one-item antecedent has no lower support, confidence, or lift. The selected
threshold is also compared across 12 support/confidence combinations.

## Q10 2-itemset and 3-itemset analysis

Q10 is a multi-select food/drink question and Q5 is the single-select venue question. The dedicated Q10 transaction therefore contains the selected food/drink items plus one venue item:

- 2-itemset: one food/drink + venue
- 3-itemset: two foods/drinks + venue

The main direction is `food/drink -> venue`, while `venue -> food/drink` is exported as a separate descriptive view. For every food-pair rule, the script compares its lift with the stronger of the two single-food rules and reports `incremental_lift`.

Results at support 0.03, confidence 0.60, and lift 1.10:

- 16 frequent 2-itemsets containing one food and one venue
- 41 frequent 3-itemsets containing two foods and one venue
- 22 qualifying food-to-venue rules; 17 are non-redundant
- 15 non-redundant food-pair rules; 13 have positive incremental lift
- The strongest incremental pair is `light_food + two_or_three_dishes -> Campus`, with lift 2.733 and incremental lift +1.462

That last result has support 0.076 and should be treated as exploratory. One pair rule has support below 0.05. Full details are in `outputs/pilot_seeded_demo/q10_food_venue_report.md`.

## Results

At the selected thresholds:

- Venue view: 5,101 frequent itemsets and 343 qualifying rules
- Venue rules after redundancy check: 279 non-redundant rules
- Dining view: 278 frequent itemsets and 81 qualifying rules
- Dining rules after redundancy check: 79 non-redundant rules
- Venue baselines: Campus 30.4%, Fu Tai 69.6%

Strongest non-redundant Campus rules include:

| Rule | Support | Confidence | Lift |
|---|---:|---:|---:|
| budget=low_budget + year=3 => venue=Campus | 0.065 | 1.000 | 3.293 |
| residence=commuter + year=3 => venue=Campus | 0.065 | 0.968 | 3.187 |
| importance_taste=low_mid + meal=breakfast => venue=Campus | 0.063 | 0.967 | 3.183 |
| importance_price=low_mid + residence=commuter => venue=Campus | 0.121 | 0.966 | 3.179 |

Strongest non-redundant Fu Tai rules include:

| Rule | Support | Confidence | Lift |
|---|---:|---:|---:|
| company=alone + year=4_plus => venue=Fu_Tai | 0.210 | 1.000 | 1.436 |
| budget=medium_budget + year=4_plus => venue=Fu_Tai | 0.182 | 1.000 | 1.436 |
| budget=medium_budget + importance_speed=low_mid => venue=Fu_Tai | 0.141 | 1.000 | 1.436 |
| company=alone + residence=commuter => venue=Fu_Tai | 0.115 | 1.000 | 1.436 |

The difference between confidence and lift is important. Fu Tai already accounts for 69.6%
of the synthetic transactions, so a confidence of 1.00 corresponds to a lift of only 1.436.
Comparing confidence alone would overstate how distinctive these Fu Tai rules are.

## Reading the results

- Support is the share of all transactions containing both sides of the rule.
- Confidence is P(consequent | antecedent).
- Lift compares confidence with the consequent's baseline prevalence.
- Lift > 1 means positive co-occurrence in this sample, not causation.
- Leverage is the absolute excess co-occurrence above independence.
- The selected support threshold starts at only 14 synthetic respondents.
- Redundancy flags reduce clutter but do not solve multiple-testing or small-cell problems.
- The dining rules reflect artificial answer combinations in the simulation, not observed diets.

Do not phrase a rule as a reason for choosing a venue. Use wording such as “in the synthetic
data, this combination co-occurs with Campus” and explicitly state that it is descriptive.

## Outputs

- `frequent_itemsets.csv`: frequent sets across both views
- `transaction_item_support.csv`: item-level supports
- `association_rules.csv`: context-to-venue rules
- `dining_combination_rules.csv`: venue-free meal/order rules
- `association_rules_all_views.csv`: combined rule table
- `rule_summary.csv`: rule counts and strongest rule per consequent
- `threshold_sensitivity.csv`: 12-point support/confidence grid
- `venue_rule_lift.png`: top non-redundant venue rules
- `association_support_confidence.png`: support/confidence/lift view
- `threshold_sensitivity.png`: rule-count sensitivity
- `dining_combination_rules.png`: top meal/order rules
- `stage5_dashboard.png`: four-panel summary
- `stage5_association_report.md`: full narrative report
- `stage5_slide_outline.md`: seven-slide presentation outline
- `association_manifest.json`: provenance, thresholds, counts, and claim boundary
- `q10_food_venue_report.md`: text report for manual use
- `q10_food_to_venue_rules.csv` and `q10_venue_to_food_rules.csv`
- `q10_2itemsets.csv`, `q10_3itemsets.csv`, and `q10_food_venue_itemsets.csv`
- `q10_food_venue_profiles.csv`, `q10_itemset_sensitivity.csv`, and `q10_excluded_rows.csv`
- `q10_food_to_venue_lift.png`, `q10_incremental_lift.png`, `q10_food_venue_heatmap.png`, and `q10_threshold_sensitivity.png`

No PowerPoint is generated for this stage. The Markdown, CSV, and PNG files are intended to be inserted manually into the report or presentation.

The initial prototype is preserved in `archive/stage5_initial_20261118/` for comparison.

## Run

    python stages/stage_05_association_rule_mining/scripts/run_association_rules.py
    python -m unittest tests.test_stage5_association_rules -v

Current Stage 5 verification: 16/16 Stage 5 tests passed; the full project suite has 53 passing tests.

## Related documentation

- `docs/SYNTHETIC_DATA_NOTICE.md`
- `data/synthetic/pilot_seeded_500/README.md`
- `docs/CDS3004_PROJECT_ALIGNMENT.md`
