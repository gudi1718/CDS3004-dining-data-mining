# Stage 0 decision guide

The Stage 1 script is gated by review_decisions.csv. Each detected issue must receive one decision.

## Decision codes

| Decision | Meaning | corrected_value | Effect in Stage 1 |
|---|---|---:|---|
| Keep | Human reviewed the value and accepts it as reported | blank | Value remains unchanged |
| Correct | Human confirmed the correct value | required | Field is replaced before parsing |
| Set missing | Value is not usable and should be blank for later imputation | blank | Field becomes missing; record remains |
| Exclude | The whole response is invalid | blank | Record is removed from the analysis copy and logged |

## Current review recommendations

These are recommendations, not completed decisions. Review and record the actual decision in the CSV.

### R001 - Q3 weekly budget = 0

Recommended decision:

- Set missing, if the respondent means "no fixed budget" and the original value cannot be converted to a number.
- Correct, only if the respondent confirms the intended numeric budget.
- Do not choose Keep unless a HK$0 weekly budget is genuinely confirmed.

Suggested note for Set missing:

    No fixed weekly budget reported; value not interpretable as HK$0.

### R003 - Q10 contains one item

Recommended decision:

- Keep, if the respondent confirms that they genuinely order only a drink.
- Correct, only if the respondent confirms omitted items.

Suggested note for Keep:

    Respondent confirmed single-item drink order; instruction mismatch retained as reported.

### R010 - Q6 meal spend = HK$100

Recommended decision:

- Keep unless the value is confirmed as an entry error.

Suggested note:

    High spend verified as plausible for a sit-down meal.

### R012 - Q3 budget = HK$2,500 and Q6 spend = HK$200

Recommended decision:

- Keep both values unless confirmed as entry errors.

Suggested note:

    High values verified as plausible for group dining at the Chinese restaurant.

## Invalid decisions

The Stage 1 script rejects:

- Keep for a mandatory structural error such as an invalid Likert code or unknown category.
- Correct without corrected_value.
- Set missing for fields other than weekly_budget_hkd, meal_spend_hkd, or comment.
- Exclude without a reason in notes.

## What not to do

Do not delete an entire response because of one unusual but plausible numeric value.

Do not remove R010 or R012 just because IQR identified them. With 17 responses, the IQR rule is sensitive and not evidence of an error.
