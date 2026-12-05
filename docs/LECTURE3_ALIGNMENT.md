# Lecture 3 alignment: Know the Data II

Source: `C:\Users\Administrator\Downloads\L3_Data-II.pdf` (42 slides).

## Short answer

Yes. The project is directly related to Lecture 3. The lecture is divided into:

- Part I: Data Preprocessing, slides 4-28.
- Part II: Similarity and Distance, slides 29-42.

Section 1 of the project maps to Part I, and Section 2 maps to Part II.

## Part I: Data preprocessing

| Lecture slides | Lecture concept | Project evidence | Status |
|---|---|---|---|
| 5-6 | Why preprocess; reduce, transform, select, create | Raw data preserved; cleaning decisions; analysis-ready synthetic data | Covered |
| 7 | Aggregation | Multi-select answers converted into binary indicators and ordinal scores | Partly covered |
| 8-9 | Sampling and representativeness | Stratified 80/20 split for modelling; pilot limitation stated | Covered for modelling, not population representativeness |
| 11-16 | Discretization: equal width and equal frequency | Likert variables retained as ordinal; no equal-width/frequency binning | Not used; justify retaining ordinal information |
| 17 | Binarization and one-hot encoding | Multi-select meal and order items converted to binary flags; categorical one-hot encoding in Stage 3 | Covered |
| 19-21 | Attribute transformation, normalization, standardization, scale dominance | Budget log transform; z-score standardization; raw vs standardized distance | Covered strongly |
| 22 | Feature selection | Outcome, satisfaction, spend, comments, timestamp, and identifiers excluded from predictors/distances | Covered |
| 23 | Feature creation | `walk_queue_score`, `crowd_transfer_score`, venue binary target, item indicators | Covered |
| 24-27 | Curse of dimensionality and PCA | PCA is not yet run | Gap, planned for clustering visualization |
| 28 | Scaling and feature engineering demo | Training-only scaling and documented feature specification | Covered |

## Part II: Similarity and distance

| Lecture slides | Lecture concept | Project evidence | Status |
|---|---|---|---|
| 29-31 | Why similarity; similarity vs dissimilarity | Lower Gower distance means more similar; nearest neighbours identified | Covered |
| 32 | Different attributes need different distance notions | Gower handles numeric, ordinal, nominal, and binary variables | Covered by extension |
| 33 | Euclidean distance | Raw and standardized Euclidean pair calculation | Covered |
| 34 | Distance matrix: symmetric and zero diagonal | 461-by-461 Gower matrices; symmetry and zero diagonal tested | Covered |
| 35-36 | Manhattan and Minkowski distance | Added Manhattan nearest-neighbour comparison; Minkowski p=2 corresponds to Euclidean | Covered for L1/L2, no general p sweep |
| 37 | Did the nearest neighbour change after scaling? | R001 nearest changes from R390 (raw) to R135 (standardized) | Covered explicitly |
| 38-40 | Cosine similarity | Not used | Appropriately omitted: this is not document-vector analysis |
| 41 | Metric properties | Non-negativity, zero self-distance, and symmetry checked | Triangle inequality not verified, so avoid calling the result a proven metric |
| 42 | Takeaways | Mixed data types, scaling, distance matrices, nearest neighbours | Covered |

## Important distinction: Gower is an extension

The lecture says there is no single distance measure that is meaningful for every data type,
but it does not teach Gower distance directly. The project uses Gower because the survey
contains all four data types:

- numeric: weekly budget;
- ordinal: Likert ratings and tolerance scores;
- nominal: residence and dining company;
- binary: meal periods and order-item selections.

This is a defensible extension of the lecture's principle, not a technique explicitly
listed in the slides. The report should state that plainly.

## Strongest lecture-to-project example

Lecture 3 asks whether the nearest neighbour changes after scaling. The project now gives a
concrete answer:

| Analysis | Scaling | Metric | Nearest neighbour |
|---|---|---|---|
| Numeric profile distance | Raw | Euclidean | R390 |
| Numeric profile distance | Standardized | Euclidean | R135 |
| Numeric profile distance | Raw | Manhattan | R390 |
| Numeric profile distance | Standardized | Manhattan | R135 |

This demonstrates why raw weekly budget in HKD can dominate distances and why scale must be
handled deliberately.

## What to say in the presentation

> Section 2 follows the Lecture 3 distance workflow. We define a mixed-data profile distance,
> compute pairwise distances, identify nearest neighbours, and show that raw versus
> standardized scaling changes the nearest neighbour. Because the survey mixes numeric,
> ordinal, nominal, and binary features, we extend the lecture's principle using Gower
> distance.

## What not to claim

- Do not claim that Gower distance was taught in Lecture 3.
- Do not call the Gower result a metric unless triangle inequality is separately verified.
- Do not say the synthetic similarity result is evidence about real Lingnan students.
- Do not present cosine similarity as part of this analysis; it is not appropriate here.

## Recommended additions, if the instructor expects strict lecture alignment

1. Keep the Euclidean and Manhattan baseline table in the appendix.
2. Add a short paragraph explaining why Gower is needed for mixed data.
3. If PCA is required, use it later for clustering visualization and explain that it is a
   projection, not feature selection.
4. If discretization is required, add an optional equal-frequency version of weekly budget
   as a sensitivity analysis; do not replace the original numeric variable.
