# Stage 2: similarity and distance

**Synthetic demonstration only. These profiles are simulated, not observed students.**

## Research use

This stage asks whether simulated respondents with similar dining-related profiles also
have similar main-venue groups. It is a descriptive similarity analysis, not a causal
model and not evidence about the Lingnan student population.

## Gate and input

- Input: Stage 1 pilot-seeded synthetic analysis-ready data (`461` records)
- Real pilot responses used or merged: `0`
- Outcome used to construct distances: `No`
- Outcome used only for post hoc descriptive comparison: `Yes`
- Excluded from distance features: main venue, venue group, satisfaction, meal spend,
  comments, timestamps, response identifiers, source row numbers

## Feature design

The profile contains 26 variables in four groups:

| Group | Variables | Primary group weight | Rationale |
|---|---|---:|---|
| Motivations | six 1-5 importance ratings | 0.35 | Directly represents stated dining priorities |
| Time and price constraints | log weekly budget, walking/queue tolerance, crowd transfer | 0.25 | Represents access and affordability constraints |
| Student context | year, residence, dining company | 0.20 | Captures demographic and social context |
| Meal and order behaviour | five meal periods, nine order-item indicators | 0.20 | Describes routine dining patterns without using the outcome |

Within each group, features receive equal weight. The combined weights are a stated
design choice, not estimated from the data.

## Distance method

Mixed numeric, ordinal, nominal, and binary features use **Gower distance**.

- Ordinal and numeric variables use range-normalised absolute differences.
- Weekly budget is transformed with `log1p` before range normalisation to reduce skew.
- Nominal and binary variables use 0/1 mismatch.
- A missing numeric comparison is omitted for that pair and remaining weights are
  renormalised.

The distance excludes labels. Venue labels are used only after the matrix is built to
summarise descriptive separation.

## Sensitivity design

Three distance specifications are compared:

1. **Primary design-weighted Gower distance** using the group weights above.
2. **Equal-feature-weight Gower distance** with all 26 features receiving equal weight.
3. **Ablation without crowd transfer**, retaining the group weights but removing
   `crowd_transfer_score`, the feature most explicitly tied to going to Fu Tai.

Agreement across specifications is more defensible than choosing one arbitrary weighting
and presenting a strong conclusion.

## Results

| Measure | Primary weighted | Equal feature weight | Without crowd transfer |
|---|---:|---:|---:|
| Mean within-group distance | 0.3392 | 0.3463 | 0.3306 |
| Mean between-group distance | 0.3903 | 0.4077 | 0.3855 |
| Between - within | 0.0511 | 0.0614 | 0.0549 |
| Between / within ratio | 1.1507 | 1.1773 | 1.1662 |
| Precomputed silhouette | 0.1142 | 0.1415 | 0.1224 |
| Nearest-neighbour same-group rate | 1.0000 | 0.9978 | 0.9978 |
| 10-NN same-group rate | 0.9989 | 0.9976 | 0.9989 |
| Random same-group probability | 0.5771 | 0.5771 | 0.5771 |
| 10-NN lift over random | 0.4218 | 0.4205 | 0.4218 |

## Interpretation rule

- Describe these as properties of the simulation, not of Lingnan students.
- A positive between-minus-within distance means the two venue groups are somewhat
  separated in this synthetic profile space.
- This is not evidence that any feature causes a venue choice.
- Do not attach p-values or population confidence intervals to this descriptive stage.
- The synthetic generator contains assumptions, so strong group separation may reflect
  those assumptions rather than independent behavioural evidence.
- If separation remains high without crowd transfer, the result is not solely an artefact
  of that one venue-proximal variable.

## Outputs

- `feature_specification.csv`
- `gower_distance_matrices.npz`
- `distance_quantiles.csv`
- `label_separation_metrics.csv`
- `nearest_neighbors_top10.csv`
- `response_level_similarity.csv`
- `run_manifest.json`
