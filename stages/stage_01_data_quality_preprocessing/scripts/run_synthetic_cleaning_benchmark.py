"""Run a controlled Stage 1 cleaning benchmark on the 500 synthetic cases.

This is an educational simulation. It is not a real-data preprocessing run and does
not read, modify, or merge the 17 real pilot responses.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREPROCESS_PATH = Path(__file__).with_name("preprocess_survey.py")
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic" / "education_demo_500"
DEFAULT_RAW = SYNTHETIC_DIR / "SYNTHETIC_500_messy_raw.csv"
DEFAULT_GROUND_TRUTH = SYNTHETIC_DIR / "INTERNAL_ground_truth_500.csv"
DEFAULT_ISSUES = SYNTHETIC_DIR / "INTERNAL_injected_issues.csv"
DEFAULT_OUTPUT_DIR = STAGE_ROOT / "outputs" / "synthetic_demo"

STRUCTURAL_ISSUES = {
    "invalid_datetime",
    "invalid_likert",
    "invalid_category",
    "invalid_ordinal",
    "invalid_numeric",
    "negative_numeric",
    "missing_required",
}

SHORT_TO_CANONICAL = {
    "timestamp": "response_timestamp",
    "year": "year_of_study",
    "residence": "residence",
    "budget": "weekly_budget_hkd",
    "company": "dining_company",
    "venue": "main_venue",
    "spend": "meal_spend_hkd",
    "periods": "meal_periods",
    "walk": "walk_queue_tolerance",
    "crowd": "crowd_transfer",
    "order": "order_items",
    "price": "importance_price",
    "taste": "importance_taste",
    "convenience": "importance_convenience",
    "speed": "importance_speed",
    "variety": "importance_variety",
    "ambience": "importance_ambience",
    "campus_satisfaction": "satisfaction_campus",
    "futai_satisfaction": "satisfaction_futai",
    "comment": "comment",
}


def load_preprocessor():
    spec = importlib.util.spec_from_file_location("preprocess_survey", PREPROCESS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import the Stage 1 preprocessor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pre = load_preprocessor()


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_None._"
    view = frame.copy()
    view.columns = [str(column) for column in view.columns]
    lines = [
        "| " + " | ".join(view.columns) + " |",
        "|" + "|".join(["---"] * len(view.columns)) + "|",
    ]
    for _, row in view.iterrows():
        values = []
        for value in row:
            text = "" if pd.isna(value) else str(value)
            values.append(text.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def normalise_issue_field(issue_type: str, field: str) -> str:
    if issue_type in {"duplicate_answers", "duplicate_timestamp"}:
        return "record_level"
    if issue_type == "spend_over_budget":
        return "meal_spend_hkd"
    return SHORT_TO_CANONICAL.get(field, field)


def make_synthetic_decisions(raw: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Create an explicit, documented automatic policy for the simulation."""

    answer_duplicate = raw.iloc[:, 3:21].duplicated(keep="first")
    grouped = candidates.groupby(["response_id", "field"], sort=False)
    rows = []
    for (response_id, field), group in grouped:
        issues = set(group["issue_type"].astype(str))
        source_row = int(group["source_data_row"].iloc[0])
        is_duplicate_copy = bool(answer_duplicate.iloc[source_row - 1])

        if field == "record_level" and "duplicate_answers" in issues:
            decision = "Exclude" if is_duplicate_copy else "Keep"
            note = (
                "Exclude an appended duplicate export; keep the earliest identical answer set."
                if decision == "Exclude"
                else "Keep the earliest copy of an identical answer set."
            )
        elif issues.intersection(STRUCTURAL_ISSUES):
            decision = "Exclude"
            note = (
                "Exclude the record because a required field cannot be parsed or is invalid; "
                "the benchmark records this as an invalid simulation case."
            )
        elif "zero_budget" in issues:
            decision = "Set missing"
            note = "Zero budget is not interpretable as HK$0; set the field missing for modelling."
        elif "q10_item_count" in issues:
            decision = "Keep"
            note = "Q10 instruction mismatch retained as reported; do not remove the whole record."
        elif "spend_over_budget" in issues:
            decision = "Keep"
            note = "Spend-above-budget review cue retained; it is not automatically an error."
        elif "iqr_outlier" in issues:
            decision = "Keep"
            note = "Plausible extreme retained; IQR is a review rule, not a deletion rule."
        elif "duplicate_timestamp" in issues:
            decision = "Keep"
            note = "Duplicate timestamp alone does not invalidate the answers."
        else:
            decision = "Keep"
            note = "Retained after review."

        rows.append(
            {
                "response_id": response_id,
                "source_data_row": source_row,
                "question": "",
                "field": field,
                "current_value": group["current_value"].iloc[0],
                "issue_type": "; ".join(sorted(issues)),
                "recommended_action": "Automatic policy for synthetic benchmark",
                "decision": decision,
                "corrected_value": "",
                "reviewer": "synthetic_benchmark_policy",
                "decision_date": "2026-11-15",
                "notes": note,
            }
        )
    return pd.DataFrame(rows, columns=pre.DECISION_COLUMNS)


def benchmark_detection(
    candidates: pd.DataFrame,
    issue_log: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    issues = issue_log.loc[
        issue_log["classification"].eq("injected_defect")
    ].copy()
    issues = issues.loc[
        ~issues["issue_type"].eq("duplicate_answer_exports_appended")
    ].copy()
    issues["field"] = [
        normalise_issue_field(str(issue), str(field))
        for issue, field in zip(issues["issue_type"], issues["field"])
    ]
    issues["source_data_row"] = pd.to_numeric(issues["source_data_row"], errors="coerce")

    detected_keys = {
        (int(row.source_data_row), str(row.field), str(row.issue_type))
        for row in candidates.itertuples(index=False)
        if pd.notna(row.source_data_row)
    }

    rows = []
    for issue_type, group in issues.groupby("issue_type"):
        keys = [
            (int(row.source_data_row), str(row.field), str(row.issue_type))
            for row in group.itertuples(index=False)
        ]
        found = sum(key in detected_keys for key in keys)
        rows.append(
            {
                "issue_type": issue_type,
                "injected_defects": len(keys),
                "detected": found,
                "recall": round(found / len(keys), 3) if keys else 0.0,
            }
        )
    by_type = pd.DataFrame(rows).sort_values("issue_type").reset_index(drop=True)

    # Duplicate-answer groups are reported as groups because the detector flags both
    # the earliest answer set and the appended copy.
    duplicate_copy_rows = issue_log.loc[
        issue_log["issue_type"].eq("duplicate_answers"), "source_data_row"
    ].astype(int)
    duplicate_groups_detected = int(
        candidates.loc[candidates["issue_type"].eq("duplicate_answers"), "source_data_row"]
        .isin(duplicate_copy_rows)
        .sum()
    )
    duplicate_group_summary = pd.DataFrame(
        [
            {
                "appended_duplicate_rows": len(duplicate_copy_rows),
                "duplicate_copy_rows_flagged": duplicate_groups_detected,
            }
        ]
    )

    matched = int(by_type["detected"].sum())
    total = int(by_type["injected_defects"].sum())
    metrics = {
        "injected_defect_checks": total,
        "detected_defect_checks": matched,
        "recall": round(matched / total, 3) if total else 0.0,
        "appended_duplicate_rows": len(duplicate_copy_rows),
        "duplicate_copy_rows_flagged": duplicate_groups_detected,
    }
    return by_type, duplicate_group_summary, metrics


def write_report(
    path: Path,
    raw: pd.DataFrame,
    clean: pd.DataFrame,
    excluded: pd.DataFrame,
    candidates: pd.DataFrame,
    decisions: pd.DataFrame,
    detection_by_type: pd.DataFrame,
    duplicate_summary: pd.DataFrame,
    metrics: dict[str, float],
    issue_log: pd.DataFrame,
) -> None:
    decision_counts = decisions["decision"].value_counts().rename_axis("decision").reset_index(name="rows")
    issue_counts = candidates["issue_type"].value_counts().rename_axis("issue_type").reset_index(name="detected")
    extreme_rows = issue_log.loc[
        issue_log["classification"].eq("review_cue_retain"),
        "source_data_row",
    ].astype(int)
    included_source_rows = set(
        raw.loc[~raw["_response_id"].isin(excluded["response_id"]), "_source_row_number"].astype(int)
    )
    retained_extremes = sum(source_row in included_source_rows for source_row in extreme_rows)
    class_counts = clean["venue_group"].value_counts()
    missing_budget = int(clean["weekly_budget_hkd"].isna().sum())
    duplicate_export_count = int(excluded["source_data_row"].gt(500).sum()) if not excluded.empty else 0
    invalid_base_count = int(excluded["source_data_row"].le(500).sum()) if not excluded.empty else 0

    report = f"""# Synthetic cleaning benchmark

**Synthetic data only. This is not evidence about Lingnan students.**

## Run provenance

- Base synthetic cases generated: **500**
- Raw rows after duplicate injection: **{len(raw)}**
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
| Raw exported rows after duplicate injection | {len(raw)} |
| Less: appended duplicate exports | {duplicate_export_count} |
| Unique synthetic base cases | {len(raw) - duplicate_export_count} |
| Less: structurally invalid base cases | {invalid_base_count} |
| Analysis-ready records | {len(clean)} |

The {invalid_base_count} invalid base cases are excluded because controlling the demonstration requires a
well-defined cleaning policy for unparseable or impossible answers. They are not evidence
of a real-world non-response rate.

| Measure | Result |
|---|---:|
| Included analysis rows | {len(clean)} |
| Excluded raw exported rows | {len(excluded)} |
| Structurally invalid base cases | {invalid_base_count} |
| Appended duplicate exports | {duplicate_export_count} |
| Retained plausible extreme rows | {retained_extremes} |
| Missing weekly budget after approved Set missing | {missing_budget} |
| Campus outcome rows | {int(class_counts.get("Campus", 0))} |
| Fu Tai outcome rows | {int(class_counts.get("Fu Tai", 0))} |

## Automated policy decisions

{markdown_table(decision_counts)}

The policy is deliberately explicit:

- Structural invalidity excludes a record.
- Duplicate exports are excluded while the earliest identical answer set is retained.
- A zero budget becomes missing, not HK$0.
- Q10 item-count issues, spend-above-budget cues, duplicate timestamps, and IQR extremes are retained and documented.

## Detected issue counts

{markdown_table(issue_counts)}

## Detection benchmark against injected defects

{markdown_table(detection_by_type)}

{markdown_table(duplicate_summary)}

Overall planted-defect recall: **{metrics['recall']:.1%}** across {int(metrics['injected_defect_checks'])} checks.

## Excluded records

{markdown_table(excluded)}

## Interpretation for the presentation

1. This benchmark measures whether the cleaning workflow detects controlled defects and whether its exclusion policy removes valid cases.
2. It does not measure real-world data quality or student preferences.
3. The 500 cases and their relationships were generated from assumptions, so model results later reflect those assumptions.
4. Any charts or models produced from this dataset must be labelled as simulation.
5. Do not merge these rows with the 17 real pilot responses.

## Stage 1 boundary

This benchmark produces analysis-ready synthetic data, but it does not perform train/test sampling, imputation, or standardisation. Those operations belong in the later modelling stage and must be fitted on training data only.
"""
    path.write_text(report, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    if not args.raw.exists():
        raise FileNotFoundError(f"Synthetic raw data not found: {args.raw}")
    if not args.issues.exists():
        raise FileNotFoundError(f"Injected issue log not found: {args.issues}")

    raw = pre.load_raw(args.raw)
    candidates = pre.detect_review_candidates(raw)
    decisions = make_synthetic_decisions(raw, candidates)
    pre.validate_complete_decisions(candidates, decisions)
    included_raw, decision_log, excluded = pre.apply_approved_decisions(raw, decisions)
    clean = pre.canonicalize(included_raw)
    pre.validate_output(clean, original_count=len(raw), excluded=excluded)

    issue_log = pd.read_csv(args.issues, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    detection_by_type, duplicate_summary, metrics = benchmark_detection(candidates, issue_log)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean_path = args.output_dir / "SYNTHETIC_500_analysis_ready.csv"
    decision_path = args.output_dir / "cleaning_decisions_applied.csv"
    detected_path = args.output_dir / "detected_issues.csv"
    excluded_path = args.output_dir / "excluded_records.csv"
    dictionary_path = args.output_dir / "data_dictionary.csv"
    report_path = args.output_dir / "cleaning_benchmark.md"
    metrics_path = args.output_dir / "benchmark_metrics.json"
    manifest_path = args.output_dir / "run_manifest.json"

    clean.to_csv(clean_path, index=False, encoding="utf-8-sig")
    decision_log.to_csv(decision_path, index=False, encoding="utf-8-sig")
    candidates.to_csv(detected_path, index=False, encoding="utf-8-sig")
    excluded.to_csv(excluded_path, index=False, encoding="utf-8-sig")
    pre.data_dictionary(clean).to_csv(dictionary_path, index=False, encoding="utf-8-sig")
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(
        report_path,
        raw,
        clean,
        excluded,
        candidates,
        decisions,
        detection_by_type,
        duplicate_summary,
        metrics,
        issue_log,
    )

    manifest = {
        "synthetic": True,
        "real_data_used": False,
        "raw_synthetic_input": str(args.raw.relative_to(PROJECT_ROOT)),
        "raw_synthetic_rows": len(raw),
        "analysis_ready_rows": len(clean),
        "excluded_rows": len(excluded),
        "analysis_columns": len(clean.columns),
        "detected_issue_rows": len(candidates),
        "benchmark_metrics": metrics,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_real_survey_unchanged": True,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Analysis-ready synthetic CSV: {clean_path}")
    print(f"Benchmark report: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--issues", type=Path, default=DEFAULT_ISSUES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    try:
        run(args)
    except (FileNotFoundError, ValueError) as error:
        print(f"SYNTHETIC BENCHMARK ERROR\n{error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
