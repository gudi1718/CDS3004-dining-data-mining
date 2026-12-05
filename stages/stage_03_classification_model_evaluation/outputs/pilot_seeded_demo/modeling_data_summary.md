# Synthetic modelling-data preparation

**Synthetic demonstration only. Do not interpret these rows as observed students.**

## Input

- Source: Stage 1 cleaned synthetic dataset
- Cleaned cases available: **461**
- Excluded cases are documented in the corresponding Stage 1 cleaning output.
- Target: venue_group_binary_futai
  - 0 = Campus main venue
  - 1 = Fu Tai main venue

## Stratified sample split

- Training rows: **369**
- Test rows: **92**
- Training outcome counts: Campus=112, Fu Tai=257
- Test outcome counts: Campus=28, Fu Tai=64
- Split performed before imputation and scaling.

## Preprocessing fitted on training data only

Numeric imputation medians:

{
  "weekly_budget_hkd": 520.0,
  "walk_queue_score": 1.0,
  "crowd_transfer_score": 2.0,
  "importance_price": 4.0,
  "importance_taste": 4.0,
  "importance_convenience": 4.0,
  "importance_speed": 3.0,
  "importance_variety": 4.0,
  "importance_ambience": 4.0
}

Categorical modes:

{
  "year_of_study": "Year 2",
  "residence": "跨區走讀（每日搭車返屋企）",
  "dining_company": "2–3 人小圈子一齊食"
}

The test partition was transformed with the training means, standard deviations, medians,
and category columns. No test statistic was used to fit a transformation.

## Feature policy

Included:

- weekly budget
- walking/queue tolerance
- crowd-transfer frequency
- six stated importance factors
- year, residence, dining company
- meal-period indicators
- order-item indicators

Deliberately excluded from predictive features:

- exact main venue labels and venue group
- campus/Fu Tai satisfaction ratings
- satisfaction gap
- meal spend, because it is plausibly a consequence of venue choice
- comments
- timestamps and source identifiers

## Important caution

The synthetic generator produced cases from pilot-seeded perturbations and controlled
assumptions. A classifier trained on this dataset can recover patterns built into the
simulation, but that is not evidence about real Lingnan students.
