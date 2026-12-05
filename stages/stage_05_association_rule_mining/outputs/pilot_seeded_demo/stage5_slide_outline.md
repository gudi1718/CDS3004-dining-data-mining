# Section 5: Association Rule Mining - slide-ready outline

> **Synthetic demonstration only.** These rules describe simulated co-occurrence, not causal reasons or observed Lingnan student behaviour.

## Slide 1 - What association-rule mining adds

**Key message:** Association rules describe which answer combinations appear together, while classification predicts an outcome and clustering groups respondents.

- One transaction per synthetic respondent
- Two views: pre-outcome context to venue, and meal/order combinations
- Main metrics: support, confidence, and lift

## Slide 2 - Transaction design and leakage boundary

**Key message:** Order items are not allowed to explain venue choice because they are post-outcome dining information.

- Venue view includes year, residence, budget, company, tolerance, crowd response, importance, and meal periods
- Venue view excludes order items, satisfaction, spend, comments, and identifiers
- Dining view includes meal and order items only; venue is excluded

## Slide 3 - Apriori thresholds

**Key message:** Thresholds are sensitivity-tested rather than treated as universal rules.

- Selected: support >= 0.03, confidence >= 0.60, lift >= 1.10
- Minimum support count: 14 of 461 respondents
- Non-redundant venue rules at selected point: 279

![Threshold sensitivity](threshold_sensitivity.png)

## Slide 4 - Context rules associated with Campus

**Key message:** Several context combinations are disproportionately concentrated in the synthetic Campus group.

- budget=low_budget + year=3 => venue=Campus - support 0.065, confidence 1.000, lift 3.293
- residence=commuter + year=3 => venue=Campus - support 0.065, confidence 0.968, lift 3.187
- importance_taste=low_mid + meal=breakfast => venue=Campus - support 0.063, confidence 0.967, lift 3.183

**Speaker note:** These rules are descriptive and should not be phrased as reasons why students choose Campus.

## Slide 5 - Context rules associated with Fu Tai

**Key message:** Fu Tai rules need careful comparison with its high baseline prevalence.

- Fu Tai baseline: 69.6% of transactions
- Lift compares each rule with this baseline, not merely with 50%
- Confidence alone would overstate the distinctiveness of a Fu Tai rule

- company=alone + year=4_plus => venue=Fu_Tai - support 0.210, confidence 1.000, lift 1.436
- budget=medium_budget + year=4_plus => venue=Fu_Tai - support 0.182, confidence 1.000, lift 1.436
- budget=medium_budget + importance_speed=low_mid => venue=Fu_Tai - support 0.141, confidence 1.000, lift 1.436

![Top rules by lift](venue_rule_lift.png)

## Slide 6 - Meal and order combinations

**Key message:** The separate dining-basket view finds co-occurring meal periods and ordered items without using venue.

- order=free_or_hot_drink + order=light_food => order=side_dish - support 0.048, confidence 0.917, lift 4.357
- meal=late_night + order=side_dish => order=light_food - support 0.046, confidence 0.840, lift 4.351
- meal=breakfast + meal=late_night => order=light_food - support 0.048, confidence 0.815, lift 4.221
- order=dim_sum + order=free_or_hot_drink => order=side_dish - support 0.056, confidence 0.867, lift 4.119

![Dining combination rules](dining_combination_rules.png)

## Slide 7 - Interpretation and limits

**Key message:** The workflow is reproducible and interpretable, but the synthetic sample cannot support population or causal claims.

- Support starts at only 14 synthetic rows
- Redundancy flags show where a longer rule has no advantage over a simpler rule
- Lift > 1 means positive sample co-occurrence, not causation
- Venue baselines differ sharply, so confidence must not be compared without lift
- Repeat on a larger real sample before making student-facing recommendations

## One-sentence conclusion

> Apriori reveals several reproducible co-occurrence patterns in the synthetic survey, but their small support, synthetic provenance, and descriptive nature do not justify causal or population claims; they are a method demonstration and hypothesis-generation step.
