"""Apply approved Stage 0 decisions and build the analysis-ready survey data.

This script is deliberately gated. It will not produce analysis data while any review
decision is blank or while a detected issue has not been reviewed. It never edits the
raw Google Forms export.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from survey_schema import (  # noqa: E402
    CROWD_TRANSFER,
    DINING_COMPANIES,
    EXPECTED_COLUMN_COUNT,
    LIKERT_FIELDS,
    MEAL_PERIOD_FLAGS,
    ORDER_ITEM_FLAGS,
    ORDER_ITEMS,
    QUESTIONS,
    RESIDENCES,
    VENUES,
    WALK_QUEUE_TOLERANCE,
    YEARS,
    classify_crowd_transfer,
    classify_venue,
    classify_walk_queue,
)

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "survey_responses.csv"
DECISIONS_PATH = PROJECT_ROOT / "stages" / "stage_00_data_audit" / "review_decisions.csv"
OUTPUT_DIR = STAGE_ROOT / "outputs"

DECISION_COLUMNS = [
    "response_id",
    "source_data_row",
    "question",
    "field",
    "current_value",
    "issue_type",
    "recommended_action",
    "decision",
    "corrected_value",
    "reviewer",
    "decision_date",
    "notes",
]
ALLOWED_DECISIONS = {"Keep", "Correct", "Set missing", "Exclude"}
ALLOWED_SET_MISSING_FIELDS = {"weekly_budget_hkd", "meal_spend_hkd", "comment"}
RECORD_LEVEL_FIELD = "record_level"

SOURCE_COLUMN_BY_FIELD = {
    spec.field: spec.source_index for spec in QUESTIONS
}
FIELD_BY_SOURCE_COLUMN = {
    spec.source_index: spec.field for spec in QUESTIONS
}
FIELD_SPEC = {spec.field: spec for spec in QUESTIONS}

FIELD_LABELS = {
    "response_timestamp": "Response timestamp",
    "source_row_number": "One-based source data row",
    "response_id": "Stable respondent ID assigned in raw row order",
    "year_of_study": "Year of study",
    "residence": "Residence arrangement",
    "weekly_budget_hkd": "Weekly dining budget near campus (HKD)",
    "dining_company": "Typical dining companions",
    "main_venue": "Most frequent main dining venue",
    "meal_spend_hkd": "Typical lunch or dinner spend (HKD)",
    "meal_periods": "Usual meal periods, original multi-select text",
    "order_items": "Usual food and drink combination, original multi-select text",
    "walk_queue_tolerance": "Acceptable walking plus queue time",
    "crowd_transfer": "Frequency of transferring to Fu Tai because campus is crowded",
    "importance_price": "Importance of price and value",
    "importance_taste": "Importance of taste and quality",
    "importance_convenience": "Importance of location convenience",
    "importance_speed": "Importance of speed and short queues",
    "importance_variety": "Importance of menu variety",
    "importance_ambience": "Importance of dining ambience",
    "satisfaction_campus": "Overall satisfaction with campus dining",
    "satisfaction_futai": "Overall satisfaction with Fu Tai dining",
    "comment": "Optional comment",
    "walk_queue_score": "Ordinal walking/queuing tolerance, 0=fastest to 3=longest",
    "crowd_transfer_score": "Ordinal crowd-transfer frequency, 0=never to 3=often",
    "crowd_transfer_often": "Binary flag for occasional or frequent transfer to Fu Tai",
    "q10_item_count": "Number of selected Q10 food/drink items",
    "main_venue_group": "Detailed main dining venue category",
    "venue_group": "Binary venue group: Campus or Fu Tai",
    "venue_group_binary_futai": "Classification target: 1=Fu Tai, 0=Campus",
    "satisfaction_gap_futai_minus_campus": "Paired satisfaction gap: Fu Tai minus campus",
    "weekly_budget_missing": "Weekly budget is blank after approved preprocessing",
    "meal_spend_missing": "Meal spend is blank after approved preprocessing",
}

PSEUDO_FIELDS = {RECORD_LEVEL_FIELD}
MANDATORY_FIX_ISSUES = {
    "missing_required",
    "invalid_datetime",
    "invalid_likert",
    "invalid_category",
    "invalid_ordinal",
    "invalid_numeric",
    "negative_numeric",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def parse_google_timestamp(value: object) -> pd.Timestamp | pd.NaT:
    value_text = str(value).strip()
    match = re.fullmatch(
        r"(?P<year>\d{4})年(?P<month>\d{1,2})月(?P<day>\d{1,2})日\s*"
        r"(?P<period>上午|下午)(?P<hour>\d{1,2}):(?P<minute>\d{2}):(?P<second>\d{2})",
        value_text,
    )
    if not match:
        return pd.NaT
    parts = {
        key: int(match.group(key))
        for key in ("year", "month", "day", "hour", "minute", "second")
    }
    if match.group("period") == "下午" and parts["hour"] != 12:
        parts["hour"] += 12
    elif match.group("period") == "上午" and parts["hour"] == 12:
        parts["hour"] = 0
    return pd.Timestamp(**parts)


def parse_likert(value: object) -> float:
    match = re.fullmatch(r"\s*([1-5])(?:\s*\([^()]*\))?\s*", str(value))
    if not match:
        return np.nan
    return float(match.group(1))


def split_items(value: object) -> tuple[str, ...]:
    return tuple(item.strip() for item in str(value).split(",") if item.strip())


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}")
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if raw.shape[1] != EXPECTED_COLUMN_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COLUMN_COUNT} columns in the raw CSV, found {raw.shape[1]}."
        )
    raw = raw.copy()
    raw.insert(0, "_source_row_number", np.arange(1, len(raw) + 1))
    raw.insert(1, "_response_id", [f"R{index:03d}" for index in range(1, len(raw) + 1)])
    return raw


def raw_value(raw: pd.DataFrame, row_position: int, field: str) -> str:
    if field == RECORD_LEVEL_FIELD:
        return ""
    column_index = SOURCE_COLUMN_BY_FIELD[field] + 2
    return str(raw.iloc[row_position, column_index]).strip()


def add_candidate(
    candidates: list[dict[str, object]],
    response_id: str,
    source_row: int,
    field: str,
    issue_type: str,
    current_value: object,
    message: str,
) -> None:
    candidates.append(
        {
            "response_id": response_id,
            "source_data_row": source_row,
            "field": field,
            "issue_type": issue_type,
            "current_value": current_value,
            "message": message,
        }
    )


def detect_review_candidates(raw: pd.DataFrame) -> pd.DataFrame:
    """Detect issues that require a Stage 0 human decision."""

    candidates: list[dict[str, object]] = []

    duplicate_timestamps = text(raw.iloc[:, 2]).duplicated(keep=False)
    duplicate_answers = raw.iloc[:, 3:21].duplicated(keep=False)

    for position in range(len(raw)):
        response_id = str(raw.iloc[position, 1])
        source_row = int(raw.iloc[position, 0])

        if bool(duplicate_timestamps.iloc[position]):
            add_candidate(
                candidates,
                response_id,
                source_row,
                RECORD_LEVEL_FIELD,
                "duplicate_timestamp",
                raw.iloc[position, 2],
                "Timestamp appears more than once.",
            )
        if bool(duplicate_answers.iloc[position]):
            add_candidate(
                candidates,
                response_id,
                source_row,
                RECORD_LEVEL_FIELD,
                "duplicate_answers",
                "",
                "All required survey answers are identical to another record.",
            )

        for spec in QUESTIONS:
            value = raw_value(raw, position, spec.field)
            if spec.required and value == "":
                add_candidate(
                    candidates,
                    response_id,
                    source_row,
                    spec.field,
                    "missing_required",
                    value,
                    "A required survey answer is blank.",
                )

        timestamp = parse_google_timestamp(raw_value(raw, position, "response_timestamp"))
        if pd.isna(timestamp):
            add_candidate(
                candidates,
                response_id,
                source_row,
                "response_timestamp",
                "invalid_datetime",
                raw_value(raw, position, "response_timestamp"),
                "Timestamp could not be parsed.",
            )

        for field, allowed in [
            ("year_of_study", YEARS),
            ("residence", RESIDENCES),
            ("dining_company", DINING_COMPANIES),
            ("main_venue", VENUES),
            ("walk_queue_tolerance", WALK_QUEUE_TOLERANCE),
            ("crowd_transfer", CROWD_TRANSFER),
        ]:
            value = raw_value(raw, position, field)
            if value and value not in allowed:
                add_candidate(
                    candidates,
                    response_id,
                    source_row,
                    field,
                    "invalid_category" if field not in {"walk_queue_tolerance", "crowd_transfer"} else "invalid_ordinal",
                    value,
                    "Value is not one of the expected questionnaire labels.",
                )

        for field in ("weekly_budget_hkd", "meal_spend_hkd"):
            value = raw_value(raw, position, field)
            if value:
                numeric = pd.to_numeric(value, errors="coerce")
                if pd.isna(numeric):
                    add_candidate(
                        candidates,
                        response_id,
                        source_row,
                        field,
                        "invalid_numeric",
                        value,
                        "Value cannot be parsed as a number.",
                    )
                elif numeric < 0:
                    add_candidate(
                        candidates,
                        response_id,
                        source_row,
                        field,
                        "negative_numeric",
                        value,
                        "Value is negative.",
                    )

        for field in LIKERT_FIELDS:
            value = raw_value(raw, position, field)
            if value and pd.isna(parse_likert(value)):
                add_candidate(
                    candidates,
                    response_id,
                    source_row,
                    field,
                    "invalid_likert",
                    value,
                    "Likert value is not an integer from 1 to 5.",
                )

        item_count = len(split_items(raw_value(raw, position, "order_items")))
        if not 2 <= item_count <= 4:
            add_candidate(
                candidates,
                response_id,
                source_row,
                "order_items",
                "q10_item_count",
                raw_value(raw, position, "order_items"),
                f"Q10 contains {item_count} items instead of the requested 2-4.",
            )

        budget_text = raw_value(raw, position, "weekly_budget_hkd")
        spend_text = raw_value(raw, position, "meal_spend_hkd")
        budget = pd.to_numeric(budget_text, errors="coerce")
        spend = pd.to_numeric(spend_text, errors="coerce")

        if pd.notna(budget) and budget == 0:
            add_candidate(
                candidates,
                response_id,
                source_row,
                "weekly_budget_hkd",
                "zero_budget",
                budget_text,
                "Weekly budget is zero; confirm whether this means no fixed budget or an error.",
            )
        if pd.notna(budget) and pd.notna(spend) and budget > 0 and spend > budget:
            add_candidate(
                candidates,
                response_id,
                source_row,
                "meal_spend_hkd",
                "spend_over_budget",
                spend_text,
                "Reported meal spend exceeds the reported weekly budget.",
            )

    for field in ("weekly_budget_hkd", "meal_spend_hkd"):
        column_position = SOURCE_COLUMN_BY_FIELD[field] + 2
        numeric = pd.to_numeric(text(raw.iloc[:, column_position]), errors="coerce").dropna()
        if len(numeric) < 4:
            continue
        q1, q3 = numeric.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        for position in range(len(raw)):
            numeric_value = pd.to_numeric(raw.iloc[position, column_position], errors="coerce")
            if pd.notna(numeric_value) and (numeric_value < lower or numeric_value > upper):
                add_candidate(
                    candidates,
                    str(raw.iloc[position, 1]),
                    int(raw.iloc[position, 0]),
                    field,
                    "iqr_outlier",
                    raw.iloc[position, column_position],
                    f"Value lies outside the 1.5 x IQR review bounds [{lower:.2f}, {upper:.2f}].",
                )

    frame = pd.DataFrame(
        candidates,
        columns=[
            "response_id",
            "source_data_row",
            "field",
            "issue_type",
            "current_value",
            "message",
        ],
    )
    if frame.empty:
        return frame
    return frame.drop_duplicates(subset=["response_id", "field", "issue_type"]).reset_index(drop=True)


def load_decisions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Stage 0 decision file not found: {path}. Complete the human review first."
        )
    decisions = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing_columns = [column for column in DECISION_COLUMNS if column not in decisions.columns]
    if missing_columns:
        raise ValueError(f"Decision file is missing columns: {missing_columns}")
    decisions = decisions[DECISION_COLUMNS].copy()
    for column in decisions.columns:
        decisions[column] = decisions[column].astype(str).str.strip()
    return decisions


def candidate_key(row: pd.Series) -> tuple[str, str]:
    return str(row["response_id"]), str(row["field"])


def validate_complete_decisions(candidates: pd.DataFrame, decisions: pd.DataFrame) -> None:
    if decisions["decision"].eq("").any():
        blank = decisions.loc[decisions["decision"].eq(""), ["response_id", "field"]]
        details = "\n".join(
            f"  - {row.response_id}: {row.field}" for row in blank.itertuples(index=False)
        )
        raise ValueError(
            "Stage 1 is blocked because one or more Stage 0 decisions are blank.\n"
            f"{details}"
        )

    unknown = set(decisions["decision"]) - ALLOWED_DECISIONS
    if unknown:
        raise ValueError(
            f"Unknown decision values: {sorted(unknown)}. "
            f"Allowed values: {sorted(ALLOWED_DECISIONS)}"
        )

    candidate_keys = {candidate_key(row) for _, row in candidates.iterrows()}
    candidate_issues: dict[tuple[str, str], set[str]] = {}
    for _, candidate in candidates.iterrows():
        key = candidate_key(candidate)
        candidate_issues.setdefault(key, set()).add(str(candidate["issue_type"]))
    excluded_ids = set(decisions.loc[decisions["decision"].eq("Exclude"), "response_id"])
    decided_keys = {candidate_key(row) for _, row in decisions.iterrows()}
    missing = sorted(
        key
        for key in candidate_keys
        if key[0] not in excluded_ids and key not in decided_keys
    )
    if missing:
        details = "\n".join(f"  - {response_id}: {field}" for response_id, field in missing)
        raise ValueError(
            "Stage 1 is blocked because detected issues have no Stage 0 decision.\n"
            f"{details}"
        )

    for row in decisions.itertuples(index=False):
        field = str(row.field)
        decision = str(row.decision)
        corrected = str(row.corrected_value)
        detected_issues = candidate_issues.get((str(row.response_id), field), {str(row.issue_type)})

        if field not in FIELD_SPEC and field not in PSEUDO_FIELDS:
            raise ValueError(f"Unknown decision field for {row.response_id}: {field}")
        if decision == "Correct" and corrected == "":
            raise ValueError(f"Correct requires corrected_value for {row.response_id} / {field}")
        if decision != "Correct" and corrected != "":
            raise ValueError(
                f"corrected_value must be blank unless decision is Correct: "
                f"{row.response_id} / {field}"
            )
        if decision == "Set missing" and field not in ALLOWED_SET_MISSING_FIELDS:
            raise ValueError(
                f"Set missing is only allowed for {sorted(ALLOWED_SET_MISSING_FIELDS)}; "
                f"got {row.response_id} / {field}"
            )
        mandatory_issues = detected_issues.intersection(MANDATORY_FIX_ISSUES)
        if decision == "Keep" and mandatory_issues:
            raise ValueError(
                f"{row.response_id} / {field} has structural issue "
                f"{sorted(mandatory_issues)}, which cannot be kept unchanged. "
                "Choose Correct, Set missing where allowed, or Exclude."
            )


def validate_corrected_value(field: str, value: str) -> None:
    if field == "year_of_study" and value not in YEARS:
        raise ValueError(f"Corrected year_of_study is not a valid label: {value}")
    if field == "residence" and value not in RESIDENCES:
        raise ValueError(f"Corrected residence is not a valid label: {value}")
    if field == "dining_company" and value not in DINING_COMPANIES:
        raise ValueError(f"Corrected dining_company is not a valid label: {value}")
    if field == "main_venue" and value not in VENUES:
        raise ValueError(f"Corrected main_venue is not a valid label: {value}")
    if field == "walk_queue_tolerance" and value not in WALK_QUEUE_TOLERANCE:
        raise ValueError(f"Corrected walk_queue_tolerance is not a valid label: {value}")
    if field == "crowd_transfer" and value not in CROWD_TRANSFER:
        raise ValueError(f"Corrected crowd_transfer is not a valid label: {value}")
    if field in LIKERT_FIELDS and pd.isna(parse_likert(value)):
        raise ValueError(f"Corrected {field} must contain a Likert value from 1 to 5.")
    if field in {"weekly_budget_hkd", "meal_spend_hkd"}:
        numeric = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric) or numeric < 0:
            raise ValueError(f"Corrected {field} must be a non-negative number.")
    if field == "order_items":
        items = split_items(value)
        if len(items) < 1 or any(item not in ORDER_ITEMS for item in items):
            raise ValueError("Corrected order_items contains an unknown or empty item.")
        if not 2 <= len(items) <= 4:
            raise ValueError(
                "Corrected order_items must contain 2-4 items. "
                "Use Keep if the respondent genuinely selected only one item."
            )
    if field == "meal_periods":
        items = split_items(value)
        if not items or any(item not in MEAL_PERIOD_FLAGS.values() for item in items):
            raise ValueError("Corrected meal_periods contains an unknown or empty period.")


def apply_approved_decisions(
    raw: pd.DataFrame,
    decisions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    corrected_raw = raw.copy(deep=True)
    decision_log: list[dict[str, object]] = []
    excluded_ids: set[str] = set()

    for row in decisions.itertuples(index=False):
        if str(row.decision) == "Exclude":
            excluded_ids.add(str(row.response_id))

    for row in decisions.itertuples(index=False):
        response_id = str(row.response_id)
        field = str(row.field)
        decision = str(row.decision)
        corrected_value = str(row.corrected_value)
        analysis_status = "Excluded" if response_id in excluded_ids else "Included"

        if decision == "Correct":
            validate_corrected_value(field, corrected_value)
        elif decision == "Set missing":
            corrected_value = ""
        elif decision == "Keep":
            corrected_value = ""

        if response_id not in excluded_ids and decision in {"Correct", "Set missing"}:
            matches = corrected_raw.index[corrected_raw["_response_id"].eq(response_id)]
            if len(matches) != 1:
                raise ValueError(f"Could not uniquely locate {response_id} in raw data.")
            raw_position = int(corrected_raw.index.get_loc(matches[0]))
            column_index = SOURCE_COLUMN_BY_FIELD[field] + 2
            corrected_raw.iat[raw_position, column_index] = corrected_value

        decision_log.append(
            {
                "response_id": response_id,
                "source_data_row": row.source_data_row,
                "question": row.question,
                "field": field,
                "issue_type": row.issue_type,
                "current_value": row.current_value,
                "decision": decision,
                "corrected_value": corrected_value,
                "reviewer": row.reviewer,
                "decision_date": row.decision_date,
                "notes": row.notes,
                "analysis_status": analysis_status,
                "applied_action": (
                    "Whole record excluded"
                    if decision == "Exclude"
                    else "Corrected"
                    if decision == "Correct"
                    else "Set to missing"
                    if decision == "Set missing"
                    else "Retained as reported"
                ),
            }
        )

    included = corrected_raw.loc[~corrected_raw["_response_id"].isin(excluded_ids)].copy()
    excluded = corrected_raw.loc[
        corrected_raw["_response_id"].isin(excluded_ids),
        ["_response_id", "_source_row_number"],
    ].copy()
    if not excluded.empty:
        reasons = (
            decisions.loc[decisions["decision"].eq("Exclude")]
            .groupby("response_id")
            .apply(
                lambda group: "; ".join(
                    f"{row.issue_type}: {row.notes or 'Stage 0 exclusion'}"
                    for row in group.itertuples(index=False)
                ),
                include_groups=False,
            )
            .to_dict()
        )
        excluded["exclusion_reason"] = excluded["_response_id"].map(reasons)
    else:
        excluded["exclusion_reason"] = pd.Series(dtype=str)

    excluded = excluded.rename(
        columns={"_response_id": "response_id", "_source_row_number": "source_data_row"}
    )
    return included, pd.DataFrame(decision_log), excluded


def canonicalize(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    field_names = [spec.field for spec in QUESTIONS]
    frame = frame.rename(columns={frame.columns[2 + index]: name for index, name in enumerate(field_names)})
    frame = frame.rename(columns={"_response_id": "response_id", "_source_row_number": "source_row_number"})

    for field in [
        "year_of_study",
        "residence",
        "dining_company",
        "main_venue",
        "meal_periods",
        "order_items",
        "walk_queue_tolerance",
        "crowd_transfer",
        "comment",
    ]:
        frame[field] = text(frame[field])

    frame["response_timestamp_original"] = frame["response_timestamp"]
    frame["response_timestamp"] = frame["response_timestamp"].map(parse_google_timestamp)
    if frame["response_timestamp"].isna().any():
        bad_ids = frame.loc[frame["response_timestamp"].isna(), "response_id"].tolist()
        raise ValueError(f"Invalid response timestamps remain after decisions: {bad_ids}")

    for field in ["weekly_budget_hkd", "meal_spend_hkd"]:
        frame[field] = pd.to_numeric(frame[field], errors="coerce").astype("Float64")
    frame["weekly_budget_missing"] = frame["weekly_budget_hkd"].isna()
    frame["meal_spend_missing"] = frame["meal_spend_hkd"].isna()

    frame["walk_queue_score"] = frame["walk_queue_tolerance"].map(classify_walk_queue).astype("Int64")
    frame["crowd_transfer_score"] = frame["crowd_transfer"].map(classify_crowd_transfer).astype("Int64")
    frame["crowd_transfer_often"] = frame["crowd_transfer_score"].ge(2)

    for field in LIKERT_FIELDS:
        frame[field] = frame[field].map(parse_likert).astype("Float64")

    frame["q10_item_count"] = frame["order_items"].map(lambda value: len(split_items(value))).astype(int)

    for flag, label in MEAL_PERIOD_FLAGS.items():
        frame[flag] = frame["meal_periods"].map(lambda value: label in split_items(value))
    for flag, label in ORDER_ITEM_FLAGS.items():
        frame[flag] = frame["order_items"].map(lambda value: label in split_items(value))

    venue_details = frame["main_venue"].map(classify_venue)
    frame["main_venue_group"] = venue_details.map(lambda value: value[0])
    frame["venue_group"] = venue_details.map(lambda value: value[1])
    if frame["venue_group"].eq("Unknown").any():
        bad_ids = frame.loc[frame["venue_group"].eq("Unknown"), "response_id"].tolist()
        raise ValueError(f"Unknown venue groups remain after decisions: {bad_ids}")
    frame["venue_group_binary_futai"] = frame["venue_group"].map(
        {"Campus": 0, "Fu Tai": 1}
    ).astype("Int64")

    frame["satisfaction_gap_futai_minus_campus"] = (
        frame["satisfaction_futai"] - frame["satisfaction_campus"]
    ).astype("Float64")

    ordered_columns = [
        "response_id",
        "source_row_number",
        "response_timestamp_original",
        "response_timestamp",
        "year_of_study",
        "residence",
        "weekly_budget_hkd",
        "weekly_budget_missing",
        "dining_company",
        "main_venue",
        "main_venue_group",
        "venue_group",
        "venue_group_binary_futai",
        "meal_spend_hkd",
        "meal_spend_missing",
        "meal_periods",
        *[flag for flag in MEAL_PERIOD_FLAGS],
        "walk_queue_tolerance",
        "walk_queue_score",
        "crowd_transfer",
        "crowd_transfer_score",
        "crowd_transfer_often",
        "order_items",
        "q10_item_count",
        *[flag for flag in ORDER_ITEM_FLAGS],
        *LIKERT_FIELDS,
        "satisfaction_gap_futai_minus_campus",
        "comment",
    ]
    return frame[ordered_columns]


def validate_output(clean: pd.DataFrame, original_count: int, excluded: pd.DataFrame) -> None:
    if len(clean) + len(excluded) != original_count:
        raise ValueError(
            f"Record accounting failed: {len(clean)} included + {len(excluded)} excluded "
            f"!= {original_count} raw records."
        )
    if clean["response_id"].duplicated().any():
        raise ValueError("Included records contain duplicate response_id values.")
    for field in LIKERT_FIELDS:
        invalid = clean[field].notna() & ~clean[field].between(1, 5)
        if invalid.any():
            raise ValueError(f"Invalid Likert values remain in {field}: {clean.loc[invalid, 'response_id'].tolist()}")
    for field in ["weekly_budget_hkd", "meal_spend_hkd"]:
        invalid = clean[field].notna() & clean[field].lt(0)
        if invalid.any():
            raise ValueError(f"Negative values remain in {field}: {clean.loc[invalid, 'response_id'].tolist()}")


def data_dictionary(clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    target_fields = {
        "main_venue",
        "venue_group",
        "venue_group_binary_futai",
        "main_venue_group",
    }
    for column in clean.columns:
        if column == "response_id":
            role = "identifier"
        elif column in target_fields:
            role = "outcome"
        elif column in {"source_row_number", "response_timestamp_original", "response_timestamp"}:
            role = "metadata"
        elif column.endswith("_missing") or column.startswith("order_") or column.startswith("meal_") or column == "crowd_transfer_often":
            role = "derived_predictor"
        elif column in {"walk_queue_score", "crowd_transfer_score", "q10_item_count", "satisfaction_gap_futai_minus_campus"}:
            role = "derived_predictor"
        else:
            role = "predictor"

        if pd.api.types.is_bool_dtype(clean[column]):
            data_type = "boolean"
        elif pd.api.types.is_numeric_dtype(clean[column]):
            data_type = "number"
        elif pd.api.types.is_datetime64_any_dtype(clean[column]):
            data_type = "datetime"
        else:
            data_type = "text"

        rows.append(
            {
                "variable": column,
                "label": FIELD_LABELS.get(column, column.replace("_", " ").title()),
                "data_type": data_type,
                "role": role,
                "non_missing": int(clean[column].notna().sum()),
                "missing": int(clean[column].isna().sum()),
                "notes": (
                    "Original multi-select option flag"
                    if column.startswith("order_")
                    else "Meal-period option flag"
                    if column.startswith("meal_")
                    else ""
                ),
            }
        )
    return pd.DataFrame(rows)


def write_summary_report(
    output_path: Path,
    raw: pd.DataFrame,
    clean: pd.DataFrame,
    decisions: pd.DataFrame,
    excluded: pd.DataFrame,
    candidates: pd.DataFrame,
    output_dir: Path,
) -> None:
    decision_counts = decisions["decision"].value_counts()
    issue_counts = candidates["issue_type"].value_counts()
    missing_cost = {
        field: int(clean[field].isna().sum())
        for field in ["weekly_budget_hkd", "meal_spend_hkd"]
    }
    review_rows = decisions.loc[
        :,
        ["response_id", "field", "issue_type", "decision", "corrected_value", "notes"],
    ]
    excluded_rows = excluded.copy()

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
            values = ["" if pd.isna(value) else str(value).replace("|", "\\|") for value in row]
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    report = f"""# Stage 1 preprocessing summary

Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}

## Record accounting

- Raw records: **{len(raw)}**
- Included records: **{len(clean)}**
- Excluded records: **{len(excluded)}**
- Raw records modified in place: **0**
- Synthetic records merged or used: **0**

## Decisions applied

{markdown_table(decision_counts.rename_axis('decision').reset_index(name='count'))}

## Review items

{markdown_table(review_rows)}

## Excluded records

{markdown_table(excluded_rows)}

## Missing values after approved preprocessing

- Weekly budget missing: **{missing_cost['weekly_budget_hkd']}**
- Meal spend missing: **{missing_cost['meal_spend_hkd']}**

No missing values were imputed at this stage. Imputation, if needed, must be fitted inside a later modelling pipeline using training data only.

## Derived fields

- Binary outcome: venue_group_binary_futai (0 = Campus, 1 = Fu Tai)
- Ordinal features: walk_queue_score, crowd_transfer_score
- Multi-select features: meal_* and order_* boolean flags
- Paired satisfaction feature: satisfaction_gap_futai_minus_campus

## Important preprocessing boundaries

1. Outliers are retained unless a Stage 0 decision says otherwise.
2. The raw survey export is never changed.
3. No records are deleted without an explicit Exclude decision.
4. Standard scaling and missing-value imputation are not performed here; they belong inside the later modelling pipeline to prevent data leakage.
5. The current sample remains a pilot and cannot support population-level conclusions.
"""
    output_path.write_text(report, encoding="utf-8")


def run() -> None:
    raw = load_raw(RAW_PATH)
    candidates = detect_review_candidates(raw)
    decisions = load_decisions(DECISIONS_PATH)
    validate_complete_decisions(candidates, decisions)
    included_raw, decision_log, excluded = apply_approved_decisions(raw, decisions)
    clean = canonicalize(included_raw)
    validate_output(clean, original_count=len(raw), excluded=excluded)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = OUTPUT_DIR / "survey_analysis_ready.csv"
    decisions_log_path = OUTPUT_DIR / "preprocessing_decisions_applied.csv"
    excluded_path = OUTPUT_DIR / "excluded_records.csv"
    candidates_path = OUTPUT_DIR / "detected_issues.csv"
    dictionary_path = OUTPUT_DIR / "data_dictionary.csv"
    summary_path = OUTPUT_DIR / "preprocessing_summary.md"
    manifest_path = OUTPUT_DIR / "preprocessing_manifest.json"

    clean.to_csv(clean_path, index=False, encoding="utf-8-sig")
    decision_log.to_csv(decisions_log_path, index=False, encoding="utf-8-sig")
    excluded.to_csv(excluded_path, index=False, encoding="utf-8-sig")
    candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    data_dictionary(clean).to_csv(dictionary_path, index=False, encoding="utf-8-sig")
    write_summary_report(summary_path, raw, clean, decisions, excluded, candidates, OUTPUT_DIR)

    manifest = {
        "raw_input": str(RAW_PATH.relative_to(PROJECT_ROOT)),
        "raw_sha256": sha256(RAW_PATH),
        "decisions_input": str(DECISIONS_PATH.relative_to(PROJECT_ROOT)),
        "decisions_sha256": sha256(DECISIONS_PATH),
        "raw_records": len(raw),
        "included_records": len(clean),
        "excluded_records": len(excluded),
        "analysis_columns": len(clean.columns),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file_modified": False,
        "synthetic_data_used": False,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Included {len(clean)} of {len(raw)} raw records.")
    print(f"Excluded {len(excluded)} records; see {excluded_path}")
    print(f"Analysis-ready data: {clean_path}")
    print(f"Summary: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate Stage 0 decisions without writing analysis outputs.",
    )
    args = parser.parse_args()

    try:
        if args.check_only:
            raw = load_raw(RAW_PATH)
            candidates = detect_review_candidates(raw)
            decisions = load_decisions(DECISIONS_PATH)
            validate_complete_decisions(candidates, decisions)
            print("Stage 1 gate passed: decisions are complete and valid.")
            print("No preprocessing outputs were written.")
            return
        run()
    except (FileNotFoundError, ValueError) as error:
        print("STAGE 1 BLOCKED" if "blocked" in str(error).lower() else "STAGE 1 ERROR", file=sys.stderr)
        print(str(error), file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
