# Stage 0 review queue

Source: data/raw/survey_responses.csv  
Records reviewed: 17  
Raw rows removed: **0**  
Full responses recommended for removal: **0**

## Stage 0 decision

Do not remove any complete response yet. Two fields need clarification, and two records contain unusually high but plausible spending values.

## Fields that need confirmation or correction

### 1. R001 - Q3 weekly food budget

- Current value: 0
- Q6 meal spend: HK$45
- Why it matters: a zero weekly budget while reporting a positive meal spend is logically inconsistent if 0 means HK$0.
- Possible meanings: no fixed budget, a blank-like answer entered as zero, or a data-entry error.
- Recommended action: ask the respondent if possible.
  - If the answer means no fixed budget, record it as "no fixed budget" rather than treating it as HK$0 in numeric analysis.
  - If it was a mistake, enter the confirmed value.
  - If it cannot be verified, keep the response but mark Q3 as missing for budget-related analysis.
- Do not remove the whole response: its other answers are complete and internally usable.

### 2. R003 - Q10 food/drink combination

- Current value: only "凍飲（加錢轉凍飲 / 汽水 / 咖啡）"
- Instruction: select the usual combination of 2-4 items.
- Why it matters: only one item was selected.
- Recommended action: ask whether one or more selections were omitted.
  - If selections were omitted, correct Q10.
  - If the respondent genuinely orders only a drink, keep the answer and flag Q10 as a valid single-item response.
  - Do not remove the whole response.

## Statistical outlier candidates: retain unless verified as erroneous

The following values are outside the 1.5 x IQR bounds. That is a review rule, not a deletion rule.

### 3. R010 - Q6 meal spend

- Current value: HK$100 per meal
- Weekly budget: HK$500
- Main venue: Fu Tai cafe / noodle shop / small shop
- IQR upper threshold in this pilot: HK$82.50
- Assessment: high but plausible for a sit-down restaurant or a larger meal.
- Recommended action: keep. Ask the respondent only if there is a practical way to verify the value.

### 4. R012 - Q3 weekly budget and Q6 meal spend

- Current value: HK$2,500 weekly budget; HK$200 per meal
- Main venue: Lingnan Chinese restaurant / restaurant
- Dining group: four or more people
- IQR upper thresholds in this pilot: HK$1,125 weekly budget and HK$82.50 meal spend
- Assessment: both values are high but plausible for group dining at a Chinese restaurant.
- Recommended action: keep. Do not remove merely because of the IQR result.

## Checks that passed

- All 20 questionnaire columns are present.
- No required question is blank.
- No duplicate timestamps.
- No duplicate complete answer sets.
- All Likert values parse within 1-5.
- Every other Q10 response contains 2-4 items.
- No negative spending values.
- No unknown venue category.

## What should be fixed versus removed

| Record | Field | Current value | Required stage 0 decision | Remove row? |
|---|---|---|---:|---|---|
| R001 | Q3 weekly budget | 0 | Confirm meaning; set to missing or corrected value | No |
| R003 | Q10 order combination | 1 selected item | Confirm missing selections or accept as a one-item response | No |
| R010 | Q6 meal spend | HK$100 | Keep unless confirmed incorrect | No |
| R012 | Q3 weekly budget | HK$2,500 | Keep unless confirmed incorrect | No |
| R012 | Q6 meal spend | HK$200 | Keep unless confirmed incorrect | No |

## Stage 0 conclusion

Proceed to Stage 1 with all 17 responses after recording the decisions above. Stage 1 should create a separate analysis copy and apply only approved changes. The raw CSV must remain untouched.
