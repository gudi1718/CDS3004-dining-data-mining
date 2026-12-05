# Why Stage 1 retains 461 records

**Synthetic educational demonstration only.**

## Exact accounting

| Step | Rows |
|---|---:|
| Base simulation cases | 500 |
| Appended duplicate exports | +18 |
| Raw exported rows | 518 |
| Remove duplicate exports | -18 |
| Unique simulation cases | 500 |
| Remove structurally invalid cases | -39 |
| Analysis-ready records | 461 |

The 461 is therefore not an unexplained loss of data. It is the result of removing
duplicates and structurally invalid simulation cases under an explicit cleaning policy.

## Reasons for removing the 39 base cases

| Primary structural issue | Cases |
|---|---:|
| Missing required answer | 16 |
| Invalid Likert value | 8 |
| Invalid numeric value | 5 |
| Negative numeric value | 4 |
| Invalid category label | 4 |
| Invalid ordinal label | 2 |

## Issues handled without deleting the record

| Issue | Handling | Count |
|---|---|---:|
| Zero weekly budget | Set to missing; record retained | 8 |
| Q10 item-count mismatch | Flagged and retained | 14 |
| Spend greater than weekly budget | Flagged and retained | 10 |
| Duplicate timestamp | Flagged and retained | 6 |
| Plausible extreme value | Retained and documented | 14 |

## Cleaning benchmark

- Planted defect checks: **95**
- Correctly detected: **95**
- Detection recall: **100.0%**

## Presentation wording

Use:

> We generated 500 simulation cases and deliberately injected data-quality issues for the
> cleaning demonstration. After removing 18 duplicate exports and 39 structurally invalid
> cases, 461 records remained for analysis.

Do not use:

> We collected 518 student responses.

That would be false. The data are simulated.
