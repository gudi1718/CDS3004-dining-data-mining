# Synthetic data notice

The active 500-case dataset in this project is **simulated**.

It was generated from the 17 real pilot response patterns to demonstrate the complete data-mining workflow for an educational presentation. It is not a survey of Lingnan University students and must not be presented as one.

## Correct description

> We collected 17 real pilot responses to refine the questionnaire. For the educational method demonstration, we used those 17 response patterns as seeds to generate 500 synthetic cases and demonstrate data cleaning, sampling, and preprocessing.

Do not say that the 17 responses were statistically expanded into 500 real respondents.

## Incorrect descriptions

Do not write:

- We collected 500 student responses.
- Our final sample contains 517 students.
- The synthetic analysis proves that Lingnan students prefer Fu Tai.
- The model explains why real students choose Fu Tai.
- The 500 records represent the Lingnan student population.

## Required chart caption

> Simulated data for educational method demonstration. Not observed student responses.

## Separation rule

- Real pilot data: data/raw/survey_responses.csv
- Active synthetic demonstration data: data/synthetic/pilot_seeded_500/
- Never merge the two files.
- Never use synthetic ground-truth files as model inputs.
- Never use synthetic results as empirical evidence about students.

## Reproducibility

- Generator: stages/stage_01_data_quality_preprocessing/scripts/generate_pilot_seeded_500.py
- Random seed: 20261115
- Pilot seed responses: 17
- Synthetic base cases: 500
- Clean synthetic base split: 148 Campus / 352 Fu Tai
- Raw exports after duplicate injection: 518
- Stage 1 retained rows: 461
- Clean retained split: 140 Campus / 321 Fu Tai
- Stage 3 training rows: 369
- Stage 3 test rows: 92
