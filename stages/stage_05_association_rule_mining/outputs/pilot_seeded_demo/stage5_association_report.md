# Section 5: Association Rule Mining

**Synthetic demonstration only. Every rule below describes co-occurrence in the pilot-seeded simulation. The rules are not causal explanations, observed student opinions, or population evidence about Lingnan students.**

## 5.1 Association-rule question and transaction design

The analysis asks which pre-outcome context items co-occur with the reported venue group, and separately which meal periods and ordered items co-occur with each other. Two transaction views keep those questions separate.

| View | Transaction | Consequent restriction | Role |
|---|---|---|---|
| decision_context_to_venue | Year, residence, budget band, dining company, walk tolerance, crowd-transfer score, importance tiers, meal periods, and reported venue group | Exactly one venue item | Descriptive venue association |
| meal_and_order_combination | Meal-period and order items only | Exactly one order item | Descriptive dining-basket combination |

- Source rows: **461**
- Transactions in each view: **461** (one per respondent)
- Venue baselines: Campus **30.4%**, Fu Tai **69.6%**

## 5.2 Feature policy

Included in the venue view: year of study, residence, weekly-budget tertile, dining company, walk/queue tolerance, crowd-transfer score, six importance ratings grouped as high (4-5) versus low/mid (1-3), and meal periods.

Excluded from venue antecedents: venue fields, all order-item flags, satisfaction ratings, meal spend, comments, identifiers, timestamps, and source metadata. Order items are post-outcome dining information. They appear only in the separate dining view, where venue is excluded. This prevents order item -> venue rules from being presented as reasons for venue choice.

## 5.3 Method and thresholds

The implementation uses Apriori level-wise candidate generation with support-based pruning. Every rule has one consequent item.

- Minimum support: **0.03** = at least **14** of 461 transactions
- Minimum confidence: **0.60**
- Minimum lift: **1.10**
- Maximum itemset size: **3** (antecedents of at most two items)
- Ranking: lift, then confidence, then support
- Redundancy rule: a longer rule is flagged when its simpler one-item antecedent already has no lower support, confidence, and lift

Support 0.03 is a selected sensitivity point, not a universal law. It keeps a minimum cell of 14 synthetic respondents, which is still small.

| Min support | Min rows | Min confidence | Frequent itemsets | Qualifying rules | Non-redundant | Max lift |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 10 | 0.60 | 5360 | 353 | 283 | 3.293 |
| 0.02 | 10 | 0.70 | 5360 | 318 | 261 | 3.293 |
| 0.02 | 10 | 0.80 | 5360 | 278 | 228 | 3.293 |
| 0.03 | 14 | 0.60 (selected) | 5101 | 343 | 279 | 3.293 |
| 0.03 | 14 | 0.70 | 5101 | 309 | 257 | 3.293 |
| 0.03 | 14 | 0.80 | 5101 | 271 | 224 | 3.293 |
| 0.05 | 24 | 0.60 | 4222 | 303 | 248 | 3.293 |
| 0.05 | 24 | 0.70 | 4222 | 274 | 229 | 3.293 |
| 0.05 | 24 | 0.80 | 4222 | 237 | 197 | 3.293 |
| 0.10 | 47 | 0.60 | 1975 | 143 | 113 | 3.179 |
| 0.10 | 47 | 0.70 | 1975 | 123 | 102 | 3.179 |
| 0.10 | 47 | 0.80 | 1975 | 100 | 84 | 3.179 |

## 5.4 Frequent items

The venue view produced **5101** frequent itemsets; the dining view produced **278** at the selected thresholds.

Most frequent single items in the venue view:

| Item | Support |
|---|---:|
| importance_taste=high | 0.872 |
| meal=lunch_peak | 0.816 |
| importance_variety=high | 0.777 |
| importance_ambience=high | 0.746 |
| venue=Fu_Tai | 0.696 |
| importance_price=high | 0.694 |
| importance_convenience=high | 0.633 |
| year=2 | 0.564 |
| importance_speed=low_mid | 0.523 |
| importance_speed=high | 0.477 |

## 5.5 Context-to-venue rules

There are **343** qualifying venue rules before the redundancy flag (**129** Campus, **214** Fu Tai). **279** have no simpler antecedent that is at least as strong.

Top non-redundant rules for Campus:

| Antecedent | Consequent | Support | Confidence | Lift | Leverage |
|---|---|---:|---:|---:|---:|
| budget=low_budget + year=3 | venue=Campus | 0.065 | 1.000 | 3.293 | 0.045 |
| residence=commuter + year=3 | venue=Campus | 0.065 | 0.968 | 3.187 | 0.045 |
| importance_taste=low_mid + meal=breakfast | venue=Campus | 0.063 | 0.967 | 3.183 | 0.043 |
| importance_taste=low_mid + walk_tolerance=2 | venue=Campus | 0.063 | 0.967 | 3.183 | 0.043 |
| importance_price=low_mid + residence=commuter | venue=Campus | 0.121 | 0.966 | 3.179 | 0.083 |

Top non-redundant rules for Fu Tai:

| Antecedent | Consequent | Support | Confidence | Lift | Leverage |
|---|---|---:|---:|---:|---:|
| company=alone + year=4_plus | venue=Fu_Tai | 0.210 | 1.000 | 1.436 | 0.064 |
| budget=medium_budget + year=4_plus | venue=Fu_Tai | 0.182 | 1.000 | 1.436 | 0.055 |
| budget=medium_budget + importance_speed=low_mid | venue=Fu_Tai | 0.141 | 1.000 | 1.436 | 0.043 |
| company=alone + residence=commuter | venue=Fu_Tai | 0.115 | 1.000 | 1.436 | 0.035 |
| company=alone + importance_price=low_mid | venue=Fu_Tai | 0.108 | 1.000 | 1.436 | 0.033 |

### Reading the venue results

- The antecedent and Campus item occur together more often than expected from their separate prevalences.
- Confidence is conditional on the antecedent. It is not the overall probability that a student chooses a venue.
- Lift is the appropriate comparison to the venue baseline. With Fu Tai at **69.6%**, a high confidence can still imply modest lift.
- Several top rules concentrate in Campus because Campus is the smaller group. This is a property of the synthetic seed expansion, not empirical evidence about the real campus.

## 5.6 Meal/order combination rules

There are **81** qualifying dining-view rules before the redundancy flag and **79** non-redundant rules.

Top non-redundant meal/order rules:

| Antecedent | Consequent | Support | Confidence | Lift | Leverage |
|---|---|---:|---:|---:|---:|
| order=free_or_hot_drink + order=light_food | order=side_dish | 0.048 | 0.917 | 4.357 | 0.037 |
| meal=late_night + order=side_dish | order=light_food | 0.046 | 0.840 | 4.351 | 0.035 |
| meal=breakfast + meal=late_night | order=light_food | 0.048 | 0.815 | 4.221 | 0.036 |
| order=dim_sum + order=free_or_hot_drink | order=side_dish | 0.056 | 0.867 | 4.119 | 0.043 |
| order=dim_sum + order=noodles | order=light_food | 0.067 | 0.795 | 4.117 | 0.051 |
| meal=afternoon_tea + meal=late_night | order=light_food | 0.048 | 0.786 | 4.070 | 0.036 |
| meal=late_night + order=free_or_hot_drink | order=light_food | 0.048 | 0.786 | 4.070 | 0.036 |
| meal=late_night + order=light_food | order=side_dish | 0.046 | 0.840 | 3.992 | 0.034 |
| meal=afternoon_tea + meal=late_night | order=side_dish | 0.050 | 0.821 | 3.904 | 0.037 |
| meal=dinner + meal=late_night | order=light_food | 0.052 | 0.750 | 3.885 | 0.039 |

These rules describe which meal periods and ordered items occur in the same responder basket. They do not establish that a meal period causes a food choice, and venue is not used.

## 5.7 Rule-quality interpretation

- Support is the share of all transactions containing both sides of the rule.
- Confidence is P(consequent | antecedent).
- Lift compares confidence with the consequent baseline. Lift > 1 means positive co-occurrence in this sample.
- Leverage is the absolute excess co-occurrence above independence.
- Conviction is exported for completeness; infinite values occur when confidence equals 1.
- These are descriptive associations, not causal effects. No p-values or population confidence intervals are attached.

## 5.8 Limitations and claim boundary

1. All 461 analysis-ready rows are pilot-seeded synthetic cases.
2. The 17 real pilot responses are not enlarged by simulation into a representative sample.
3. Support cells are small: the selected threshold starts at 14 rows.
4. Many rules are alternative descriptions of the same synthetic patterns; the is_redundant field makes this visible but does not solve multiplicity.
5. Apriori finds items occurring together; it cannot separate confounding, reverse causation, or selection effects.
6. The dining rules could reflect artificial survey-answer combinations and are not student dietary behaviour.
7. Association rules should be repeated on a larger real sample before student-facing recommendations.

## Outputs

- frequent_itemsets.csv
- transaction_item_support.csv
- association_rules.csv (venue view)
- dining_combination_rules.csv
- association_rules_all_views.csv
- rule_summary.csv
- threshold_sensitivity.csv
- venue_rule_lift.png
- association_support_confidence.png
- threshold_sensitivity.png
- dining_combination_rules.png
- stage5_dashboard.png
- stage5_slide_outline.md
- association_manifest.json
