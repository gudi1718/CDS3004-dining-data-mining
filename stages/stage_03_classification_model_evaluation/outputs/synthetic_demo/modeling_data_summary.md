# Synthetic modelling-data preparation

**Synthetic demonstration only. Do not interpret these rows as observed students.**

## Input

- Source: Stage 1 cleaned synthetic dataset
- Cleaned cases available: **461**
- Excluded cases already documented in Stage 1: **55** raw exports
- Target: venue_group_binary_futai
  - 0 = Campus main venue
  - 1 = Fu Tai main venue

## Stratified sample split

- Training rows: **368**
- Test rows: **93**
- Training outcome counts: Campus=150, Fu Tai=218
- Test outcome counts: Campus=38, Fu Tai=55
- Split performed before imputation and scaling.

## Preprocessing fitted on training data only

Numeric imputation medians:

{
  "weekly_budget_hkd": 470.0,
  "walk_queue_score": 1.0,
  "crowd_transfer_score": 2.0,
  "importance_price": 3.0,
  "importance_taste": 3.0,
  "importance_convenience": 3.0,
  "importance_speed": 3.0,
  "importance_variety": 3.0,
  "importance_ambience": 3.0
}

Categorical modes:

{
  "year_of_study": "Year 2",
  "residence": "校內宿生（南宿 / 北宿）",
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

The synthetic generator used a deliberate latent relationship between importance factors,
crowd response, convenience, and venue choice. A classifier trained on this dataset can
recover assumptions built into the simulation, but that is not evidence about real
Lingnan students.
