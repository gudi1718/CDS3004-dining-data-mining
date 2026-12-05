# Synthetic cleaning benchmark

**Synthetic data only. This is not evidence about Lingnan students.**

## Run provenance

- Base synthetic cases generated: **500**
- Raw rows after duplicate injection: **518**
- Random seed: **20261115**
- Real survey rows used or merged: **0**
- Raw real survey modified: **No**
- Ground-truth and issue files were used only for benchmarking, never as model features.

## Cleaning result

### Record accounting

The rows removed are not all rejected respondents. They consist of duplicate exported
rows and structurally invalid simulation cases.

| Step | Rows |
|---|---:|
| Raw exported rows after duplicate injection | 518 |
| Less: appended duplicate exports | 18 |
| Unique synthetic base cases | 500 |
| Less: structurally invalid base cases | 39 |
| Analysis-ready records | 461 |

The 39 invalid base cases are excluded because controlling the demonstration requires a
well-defined cleaning policy for unparseable or impossible answers. They are not evidence
of a real-world non-response rate.

| Measure | Result |
|---|---:|
| Included analysis rows | 461 |
| Excluded raw exported rows | 57 |
| Structurally invalid base cases | 39 |
| Appended duplicate exports | 18 |
| Retained plausible extreme rows | 14 |
| Missing weekly budget after approved Set missing | 8 |
| Campus outcome rows | 140 |
| Fu Tai outcome rows | 321 |

## Automated policy decisions

| decision | rows |
|---|---|
| Keep | 175 |
| Exclude | 60 |
| Set missing | 8 |

The policy is deliberately explicit:

- Structural invalidity excludes a record.
- Duplicate exports are excluded while the earliest identical answer set is retained.
- A zero budget becomes missing, not HK$0.
- Q10 item-count issues, spend-above-budget cues, duplicate timestamps, and IQR extremes are retained and documented.

## Detected issue counts

| issue_type | detected |
|---|---|
| iqr_outlier | 127 |
| duplicate_answers | 36 |
| missing_required | 18 |
| q10_item_count | 14 |
| duplicate_timestamp | 12 |
| spend_over_budget | 10 |
| invalid_likert | 9 |
| zero_budget | 8 |
| invalid_numeric | 5 |
| negative_numeric | 4 |
| invalid_category | 4 |
| invalid_ordinal | 2 |

## Detection benchmark against injected defects

| issue_type | injected_defects | detected | recall |
|---|---|---|---|
| duplicate_answers | 18 | 18 | 1.0 |
| duplicate_timestamp | 6 | 6 | 1.0 |
| invalid_category | 4 | 4 | 1.0 |
| invalid_likert | 8 | 8 | 1.0 |
| invalid_numeric | 5 | 5 | 1.0 |
| invalid_ordinal | 2 | 2 | 1.0 |
| missing_required | 16 | 16 | 1.0 |
| negative_numeric | 4 | 4 | 1.0 |
| q10_item_count | 14 | 14 | 1.0 |
| spend_over_budget | 10 | 10 | 1.0 |
| zero_budget | 8 | 8 | 1.0 |

| appended_duplicate_rows | duplicate_copy_rows_flagged |
|---|---|
| 18 | 18 |

Overall planted-defect recall: **100.0%** across 95 checks.

## Excluded records

| response_id | source_data_row | exclusion_reason |
|---|---|---|
| R007 | 7 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R033 | 33 | invalid_ordinal: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R037 | 37 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R068 | 68 | invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R077 | 77 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R102 | 102 | invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R109 | 109 | iqr_outlier; negative_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R134 | 134 | invalid_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R137 | 137 | invalid_category: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R157 | 157 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R163 | 163 | invalid_category: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R175 | 175 | negative_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R184 | 184 | invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R206 | 206 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R211 | 211 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R220 | 220 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R276 | 276 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R296 | 296 | invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R313 | 313 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R356 | 356 | iqr_outlier; negative_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R357 | 357 | invalid_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R361 | 361 | invalid_category: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R374 | 374 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R392 | 392 | invalid_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R415 | 415 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R426 | 426 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R437 | 437 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R441 | 441 | invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R452 | 452 | invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R455 | 455 | iqr_outlier; negative_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R457 | 457 | invalid_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R458 | 458 | invalid_ordinal: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R459 | 459 | invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R463 | 463 | invalid_numeric: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R485 | 485 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R492 | 492 | invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R493 | 493 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R494 | 494 | invalid_category: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R495 | 495 | missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R501 | 501 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R502 | 502 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R503 | 503 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R504 | 504 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R505 | 505 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set.; missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R506 | 506 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R507 | 507 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set.; invalid_likert: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R508 | 508 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R509 | 509 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R510 | 510 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R511 | 511 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R512 | 512 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R513 | 513 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set.; missing_required: Exclude the record because a required field cannot be parsed or is invalid; the benchmark records this as an invalid simulation case. |
| R514 | 514 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R515 | 515 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R516 | 516 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R517 | 517 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |
| R518 | 518 | duplicate_answers: Exclude an appended duplicate export; keep the earliest identical answer set. |

## Interpretation for the presentation

1. This benchmark measures whether the cleaning workflow detects controlled defects and whether its exclusion policy removes valid cases.
2. It does not measure real-world data quality or student preferences.
3. The 500 cases and their relationships were generated from assumptions, so model results later reflect those assumptions.
4. Any charts or models produced from this dataset must be labelled as simulation.
5. Do not merge these rows with the 17 real pilot responses.

## Stage 1 boundary

This benchmark produces analysis-ready synthetic data, but it does not perform train/test sampling, imputation, or standardisation. Those operations belong in the later modelling stage and must be fitted on training data only.
