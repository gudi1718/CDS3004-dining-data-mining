# Pilot-seeded synthetic data calibration

**The 17 real pilot responses are seeds, not multiplied real respondents.**

## Method

1. Each synthetic case starts from one of the 17 real pilot response patterns.
2. The synthetic case inherits the seed's main venue group and approximate preferences.
3. Small controlled perturbations are applied to spending, demographics, importance ratings, meal periods, and order combinations.
4. The generator samples all 17 pilot seeds with replacement without forcing the Campus/Fu Tai counts to match the pilot ratio.
5. The resulting Campus/Fu Tai ratio is allowed to vary naturally across runs, and all 500 answer patterns are unique before data-quality defects are injected.

This is a transparent educational expansion. It is not statistical evidence that the synthetic rows represent the Lingnan student population.

## Pilot versus generated data

| Measure | 17 real pilot responses | 500 synthetic clean cases |
|---|---:|---:|
| Campus main venue | 5 | 148 |
| Fu Tai main venue | 12 | 352 |
| Fu Tai share | 70.6% | 70.4% |
| Mean price importance | 4.12 | 4.04 |
| Mean convenience importance | 3.53 | 3.50 |
| Mean campus satisfaction | 2.65 | 2.61 |
| Mean Fu Tai satisfaction | 3.47 | 3.46 |

## Venue distribution comparison

| Venue category | Pilot share | Synthetic share |
|---|---:|---:|
| Campus canteen | 23.5% | 22.4% |
| Campus restaurant | 5.9% | 7.2% |
| Fu Tai cafe / noodle / small shop | 23.5% | 24.0% |
| Fu Tai chain fast food | 23.5% | 22.4% |
| Fu Tai rice shop | 23.5% | 24.0% |

## Reproducibility

- Random seed: 20261115
- Source pilot rows: 17
- Synthetic base cases: 500
- Public presentation columns: same 20 questionnaire columns
- Internal provenance fields: synthetic_case_id and pilot_seed_id

## Required presentation statement

> We used 17 real pilot responses as seeds to generate 500 synthetic cases for an educational data-mining demonstration.

Do not say:

> We expanded the survey to 517 real respondents.

or:

> The 500 records are statistically representative of Lingnan students.
