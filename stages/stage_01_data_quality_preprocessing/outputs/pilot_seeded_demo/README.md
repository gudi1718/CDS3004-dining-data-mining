# Stage 1 pilot-seeded cleaning result

**Synthetic demonstration only.**

## Data flow

| Step | Records |
|---|---:|
| Real pilot response seeds | 17 |
| Synthetic base cases generated | 500 |
| Injected duplicate exports | +18 |
| Raw synthetic rows | 518 |
| Duplicate exports removed | -18 |
| Structurally invalid base cases removed | -39 |
| Analysis-ready synthetic records | 461 |

## Why the class ratio is not 5:12

The generator samples the 17 seed patterns without forcing the pilot's Campus/Fu Tai ratio. The current clean synthetic base draw is:

- Campus: 148
- Fu Tai: 352

After cleaning and invalid-case removal, the analysis-ready distribution is:

- Campus: 140
- Fu Tai: 321

This distribution is a property of the simulation and cleaning process, not evidence about real Lingnan students.

## Injected cleaning defects

| Defect | Count |
|---|---:|
| Duplicate answer exports | 18 |
| Missing required answers | 16 |
| Q10 item-count violations | 14 |
| Invalid Likert values | 8 |
| Zero weekly budgets | 8 |
| Spend greater than weekly budget | 10 |
| Duplicate-timestamp pairs | 6 |
| Invalid numeric values | 5 |
| Negative numeric values | 4 |
| Invalid category labels | 4 |
| Invalid ordinal labels | 2 |
| Plausible extremes retained | 14 |

## Cleaning performance

- Planted defect checks: 95
- Correctly detected: 95
- Recall: 100%

## Correct presentation wording

> We used 17 real pilot responses as seeds to generate 500 synthetic cases for an educational data-mining demonstration. We injected controlled data-quality problems, cleaned them, and retained 461 analysis-ready synthetic records.

## Incorrect wording

> We collected 517 real responses.

> The 500 synthetic cases are 500 real students.
