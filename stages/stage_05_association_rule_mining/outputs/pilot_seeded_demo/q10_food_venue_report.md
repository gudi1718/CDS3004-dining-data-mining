# Section 5B: Q10 food/drink combinations and venue

> **Text and figures only. Synthetic demonstration; no PowerPoint deck was produced.**

## What this analysis does

Each respondent becomes one Apriori transaction: Q10 selected food/drink items plus the reported venue.

| Pattern | Itemset size | Meaning |
|---|---:|---|
| One food/drink + venue | 2-itemset | Does one food/drink co-occur with a venue? |
| Two foods/drinks + venue | 3-itemset | Does a pair add information beyond either food alone? |

Main direction: food/drink -> venue, including one-food and two-food antecedents.
A reverse descriptive view, venue -> food/drink, is exported separately.

## Apriori setup

- Valid Q10 transactions: **447**
- Excluded Q10 rows: **14** (outside the required 2-4 item count)
- Apriori maximum itemset size: **3**
- Minimum support: **0.03** = **14** respondents
- Minimum confidence: **0.60**
- Minimum lift: **1.10**
- Redundancy: a longer rule is flagged when a simpler food rule has no lower support, confidence, or lift.
- For 3-item pair rules, incremental lift = pair lift minus the best corresponding single-food lift.
- Positive > 0.01; flat is -0.01 to +0.01; negative < -0.01.

## Counts at the selected threshold

- Frequent itemsets mined: **128**
- Qualifying food-to-venue rules: **22**
- Non-redundant food-to-venue rules: **17**
- Non-redundant single-food rules: **2**
- Non-redundant food-pair rules: **15**
- Pairs with positive incremental lift: **13**
- Pairs with flat incremental lift: **2**

**Small-cell warning:** 1 of 15 non-redundant pair rules have support below 0.05 (fewer than 24 respondents). Their large lift and incremental lift should be treated as exploratory, not stable.

## Single food/drink rules

| Antecedent | Consequent | Itemset | Support | Confidence | Lift |
|---|---|---:|---:|---:|---:|
| order=dim_sum | venue=Campus | 2-item | 0.195 | 0.906 | 2.914 |
| order=western_fast_food | venue=Fu_Tai | 2-item | 0.438 | 0.990 | 1.437 |

![Q10 food-to-venue rules by lift](q10_food_to_venue_lift.png)

## Food-pair rules and incremental value

| Foods/drinks | Venue | Itemset | Support | Confidence | Lift | Best single food | Single lift | Incremental lift |
|---|---|---:|---:|---:|---:|---|---:|---:|
| light_food + two_or_three_dishes | Campus | 3-item | 0.076 | 0.850 | 2.733 | light_food | 1.271 | +1.462 |
| free_or_hot_drink + noodles | Campus | 3-item | 0.040 | 0.783 | 2.517 | free_or_hot_drink | 1.260 | +1.257 |
| free_or_hot_drink + two_or_three_dishes | Campus | 3-item | 0.098 | 0.603 | 1.938 | free_or_hot_drink | 1.260 | +0.679 |
| free_or_hot_drink + light_food | Fu_Tai | 3-item | 0.054 | 1.000 | 1.451 | free_or_hot_drink | 0.883 | +0.568 |
| light_food + side_dish | Fu_Tai | 3-item | 0.058 | 0.963 | 1.398 | side_dish | 0.973 | +0.425 |
| cold_drink + side_dish | Fu_Tai | 3-item | 0.072 | 0.941 | 1.366 | cold_drink | 0.990 | +0.376 |
| dim_sum + light_food | Campus | 3-item | 0.072 | 1.000 | 3.216 | dim_sum | 2.914 | +0.301 |
| cold_drink + free_or_hot_drink | Fu_Tai | 3-item | 0.063 | 0.875 | 1.270 | cold_drink | 0.990 | +0.280 |
| cold_drink + light_food | Fu_Tai | 3-item | 0.054 | 0.857 | 1.244 | cold_drink | 0.990 | +0.254 |
| dim_sum + free_or_hot_drink | Campus | 3-item | 0.060 | 0.964 | 3.101 | dim_sum | 2.914 | +0.187 |

The largest incremental lift was **light_food + two_or_three_dishes => Campus**: support 0.076, confidence 0.850, lift 2.733, which was **+1.462** above the best single-food rule (light_food, lift 1.271).

A positive incremental lift means the pair describes the venue better than the strongest
of its two single-food rules. A flat result mainly repeats an existing single-food signal.

![Incremental lift of food-pair rules](q10_incremental_lift.png)

## Venue-to-food descriptive rules

These rules answer which foods are common within a reported venue; they do not replace
the food-to-venue direction.

| Antecedent | Consequent | Itemset | Support | Confidence | Lift |
|---|---|---:|---:|---:|---:|
| venue=Campus | order=dim_sum + order=two_or_three_dishes | 3-item | 0.192 | 0.619 | 2.942 |
| venue=Campus | order=dim_sum | 2-item | 0.195 | 0.626 | 2.914 |
| venue=Fu_Tai | order=western_fast_food | 2-item | 0.438 | 0.636 | 1.437 |
| venue=Campus | order=two_or_three_dishes | 2-item | 0.298 | 0.957 | 1.243 |

## Food/drink profile by venue

![Food and drink lift within each venue](q10_food_venue_heatmap.png)

## Threshold sensitivity

![Q10 threshold sensitivity](q10_threshold_sensitivity.png)

## Copy-ready interpretation

> Using L10/L11 Apriori, each synthetic respondent was represented as one transaction
> containing their Q10 food/drink selections and reported venue. Two-item sets examined
> one food/drink plus venue, while three-item sets examined two foods/drinks plus venue.
> Support measures prevalence, confidence measures the venue share among people selecting
> that food combination, and lift compares confidence with the venue baseline. Because
> several three-item rules repeat a strong single-food signal, each pair was also compared
> with the best corresponding single-food rule.

## Claim boundary

1. The analysis uses 447 valid Q10 rows from pilot-seeded synthetic data, not observed Lingnan students.
2. 14 rows outside the required 2-4 item count were excluded from this view.
3. Q10 requires 2-4 selected items, so food co-occurrence is partly built into the questionnaire.
4. The selected support threshold starts at 14 synthetic respondents.
5. Lift is descriptive co-occurrence, not causal evidence.
6. A flat-increment pair should not be presented as a new finding.
7. Repeat on a larger real sample before student-facing decisions.

## Files for manual use

- q10_food_to_venue_rules.csv
- q10_venue_to_food_rules.csv
- q10_food_venue_itemsets.csv
- q10_2itemsets.csv
- q10_3itemsets.csv
- q10_food_venue_profiles.csv
- q10_itemset_sensitivity.csv
- q10_excluded_rows.csv
- q10_food_to_venue_lift.png
- q10_incremental_lift.png
- q10_food_venue_heatmap.png
- q10_threshold_sensitivity.png
