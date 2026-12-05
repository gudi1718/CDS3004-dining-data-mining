"""Generate 500 synthetic dining-survey cases for an educational demonstration.

The generated raw file intentionally contains a controlled set of data-quality defects.
A separate internal ground-truth file and issue log make it possible to benchmark the
cleaning workflow. This is simulation data, not observed student opinion.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from survey_schema import (  # noqa: E402
    CROWD_TRANSFER,
    DINING_COMPANIES,
    MEAL_PERIODS,
    ORDER_ITEMS,
    RESIDENCES,
    VENUES,
    WALK_QUEUE_TOLERANCE,
    YEARS,
)

RAW_SCHEMA_PATH = PROJECT_ROOT / "data" / "raw" / "survey_responses.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic" / "education_demo_500"

SEGMENTS = (
    "Price-sensitive",
    "Convenience-first",
    "Taste-and-variety",
    "Social-diner",
    "Habit-driven",
)
SEGMENT_PROBABILITIES = np.array([0.27, 0.22, 0.21, 0.15, 0.15])

COMMENTS = {
    "canteen_positive": [
        "校內夠近，落雨都方便",
        "趕時間會揀校內飯堂",
        "希望校內增加更多平價套餐",
        "如果排隊短啲會多啲幫襯",
        "校內晚市選擇可以再多啲",
    ],
    "futai_positive": [
        "富泰選擇多，性價比高",
        "富泰兩餸飯份量足夠",
        "希望富泰多啲健康餐選擇",
        "校內太迫就會去富泰",
        "富泰茶餐廳適合同朋友一齊食",
    ],
    "neutral": [
        "最緊要快、飽同價錢合理",
        "希望兩邊都有更多學生優惠",
        "落雨天通常會留喺校內",
        "希望增加米線同素食選擇",
        "邊邊少人排隊就去邊邊",
    ],
}


def google_timestamp(timestamp: pd.Timestamp) -> str:
    period = "上午" if timestamp.hour < 12 else "下午"
    hour12 = timestamp.hour % 12 or 12
    return (
        f"{timestamp.year}年{timestamp.month}月{timestamp.day}日 "
        f"{period}{hour12:02d}:{timestamp.minute:02d}:{timestamp.second:02d}"
    )


def importance_label(value: int) -> str:
    if value == 1:
        return "1 (非常不重要)"
    if value == 5:
        return "5 (非常重要)"
    return str(value)


def satisfaction_label(value: int) -> str:
    if value == 1:
        return "1 (非常不滿意)"
    if value == 5:
        return "5 (非常滿意)"
    return str(value)


def clip_likert(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 1, 5).astype(int)


def choose_periods(
    rng: np.random.Generator,
    residence_index: int,
    venue_index: int,
    segment_index: int,
) -> str:
    probabilities = np.array(
        [
            0.10 + 0.04 * (residence_index == 0),
            0.84 + 0.05 * (segment_index == 1),
            0.18 + 0.05 * (segment_index == 3),
            0.35 + 0.25 * (residence_index == 0) + 0.05 * (venue_index in [3, 4]),
            0.04 + 0.05 * (residence_index == 0),
        ]
    )
    selected = rng.random(5) < probabilities
    if not selected.any():
        selected[1] = True
    return ", ".join(
        period for period, keep in zip(MEAL_PERIODS, selected) if bool(keep)
    )


def choose_order_items(
    rng: np.random.Generator,
    venue_index: int,
    segment_index: int,
) -> str:
    base = {
        0: np.array([0.34, 0.31, 0.34, 0.06, 0.04, 0.09, 0.19, 0.34, 0.44]),
        1: np.array([0.30, 0.10, 0.18, 0.03, 0.64, 0.04, 0.30, 0.28, 0.62]),
        2: np.array([0.18, 0.74, 0.27, 0.03, 0.04, 0.04, 0.30, 0.32, 0.52]),
        3: np.array([0.15, 0.07, 0.12, 0.72, 0.03, 0.05, 0.48, 0.58, 0.25]),
        4: np.array([0.22, 0.12, 0.44, 0.12, 0.10, 0.08, 0.35, 0.52, 0.37]),
    }[venue_index].copy()
    if segment_index == 0:
        base[0] += 0.05
        base[1] += 0.08
        base[8] += 0.12
    elif segment_index == 2:
        base[2] += 0.08
        base[3] += 0.06
        base[5] += 0.07
    elif segment_index == 3:
        base[4] += 0.08
        base[6] += 0.08
    base = np.maximum(base, 0.01)
    base = base / base.sum()
    count = int(rng.choice([2, 3, 4], p=[0.31, 0.46, 0.23]))
    picked = sorted(rng.choice(len(ORDER_ITEMS), size=count, replace=False, p=base))
    return ", ".join(ORDER_ITEMS[position] for position in picked)


def generate_clean_cases(records: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if records != 500:
        raise ValueError("This educational demo is configured for exactly 500 base cases.")

    rng = np.random.default_rng(seed)
    n = records
    segment_index = rng.choice(
        len(SEGMENTS), size=n, p=SEGMENT_PROBABILITIES
    )

    year_index = rng.choice(4, size=n, p=[0.24, 0.30, 0.28, 0.18])
    residence_probabilities = np.array(
        [
            [0.62, 0.18, 0.20],
            [0.46, 0.27, 0.27],
            [0.34, 0.31, 0.35],
            [0.20, 0.25, 0.55],
        ]
    )
    residence_index = np.array(
        [rng.choice(3, p=residence_probabilities[year]) for year in year_index]
    )
    company_probabilities = np.array(
        [
            [0.24, 0.45, 0.31],
            [0.31, 0.47, 0.22],
            [0.39, 0.44, 0.17],
            [0.50, 0.36, 0.14],
        ]
    )
    company_index = np.array(
        [rng.choice(3, p=company_probabilities[year]) for year in year_index]
    )

    price_latent = rng.normal(0, 0.65, n)
    taste_latent = rng.normal(0, 0.65, n)
    convenience_latent = rng.normal(0, 0.65, n)
    speed_latent = rng.normal(0, 0.65, n)
    variety_latent = rng.normal(0, 0.65, n)
    ambience_latent = rng.normal(0, 0.65, n)

    for index in range(n):
        segment = segment_index[index]
        if segment == 0:
            price_latent[index] += 1.10
            speed_latent[index] += 0.30
        elif segment == 1:
            convenience_latent[index] += 1.25
            speed_latent[index] += 0.75
        elif segment == 2:
            taste_latent[index] += 1.10
            variety_latent[index] += 0.95
            ambience_latent[index] += 0.35
        elif segment == 3:
            ambience_latent[index] += 1.05
            variety_latent[index] += 0.55
            taste_latent[index] += 0.25
        else:
            price_latent[index] += 0.15
            convenience_latent[index] += 0.25
            variety_latent[index] -= 0.35
            ambience_latent[index] -= 0.30

    importance_price = clip_likert(3.15 + 0.65 * price_latent + rng.normal(0, 0.38, n))
    importance_taste = clip_likert(3.22 + 0.65 * taste_latent + rng.normal(0, 0.38, n))
    importance_convenience = clip_likert(
        3.10 + 0.65 * convenience_latent + rng.normal(0, 0.38, n)
    )
    importance_speed = clip_likert(3.08 + 0.65 * speed_latent + rng.normal(0, 0.38, n))
    importance_variety = clip_likert(3.15 + 0.65 * variety_latent + rng.normal(0, 0.38, n))
    importance_ambience = clip_likert(
        3.05 + 0.65 * ambience_latent + rng.normal(0, 0.38, n)
    )

    crowd_latent = (
        0.30
        + 0.45 * speed_latent
        + 0.20 * variety_latent
        - 0.35 * convenience_latent
        - 0.15 * ambience_latent
        + rng.normal(0, 0.62, n)
    )
    crowd_index = np.digitize(crowd_latent, [-0.45, 0.30, 1.05]).astype(int)

    walk_latent = (
        -0.55 * convenience_latent
        - 0.30 * speed_latent
        + 0.35 * taste_latent
        + 0.20 * ambience_latent
        + 0.15 * (company_index == 2)
        + rng.normal(0, 0.55, n)
    )
    walk_index = np.digitize(walk_latent, [-0.65, 0.25, 1.15]).astype(int)

    budget_center = np.array([420, 430, 520, 590, 470])[segment_index]
    budget_center += np.array([-35, -20, 10])[company_index]
    budget_center += 55 * (year_index >= 2)
    budget_center -= 35 * (residence_index == 2)
    weekly_budget = np.clip(
        np.rint(rng.normal(budget_center, 150) / 10) * 10,
        120,
        1300,
    ).astype(int)

    fu_tai_score = (
        0.35
        + 0.25 * (importance_price - 3)
        + 0.35 * (importance_taste - 3)
        - 0.52 * (importance_convenience - 3)
        + 0.24 * (importance_speed - 3)
        + 0.40 * (importance_variety - 3)
        + 0.16 * (importance_ambience - 3)
        + 0.38 * (crowd_index - 1.3)
        - 0.18 * (residence_index == 0)
        + 0.12 * (residence_index == 2)
        + rng.normal(0, 0.60, n)
    )
    fu_tai_threshold = np.quantile(fu_tai_score, 0.40)
    is_fu_tai = fu_tai_score >= fu_tai_threshold
    # Exact 60/40 balance is useful for a stable educational classification demo.
    while int(is_fu_tai.sum()) > 300:
        candidate = np.where(is_fu_tai & (fu_tai_score == fu_tai_score[is_fu_tai].min()))[0][0]
        is_fu_tai[candidate] = False
    while int(is_fu_tai.sum()) < 300:
        candidate = np.where(~is_fu_tai & (fu_tai_score == fu_tai_score[~is_fu_tai].max()))[0][0]
        is_fu_tai[candidate] = True

    venue_index = np.empty(n, dtype=int)
    for index in range(n):
        if is_fu_tai[index]:
            if segment_index[index] == 0:
                weights = np.array([0, 0, 0.55, 0.20, 0.25])
            elif segment_index[index] == 1:
                weights = np.array([0, 0, 0.20, 0.55, 0.25])
            elif segment_index[index] == 2:
                weights = np.array([0, 0, 0.18, 0.25, 0.57])
            elif segment_index[index] == 3:
                weights = np.array([0, 0, 0.25, 0.20, 0.55])
            else:
                weights = np.array([0, 0, 0.42, 0.33, 0.25])
        else:
            restaurant_share = 0.08 + 0.05 * (segment_index[index] in [2, 3])
            weights = np.array([1 - restaurant_share, restaurant_share, 0, 0, 0])
        weights = weights / weights.sum()
        venue_index[index] = int(rng.choice(5, p=weights))

    meal_spend_center = np.array([45, 95, 44, 58, 63])[venue_index]
    meal_spend_center += 6 * (segment_index == 2) + 5 * (segment_index == 3)
    meal_spend_center += 10 * (company_index == 2)
    meal_spend = np.clip(
        np.rint(rng.normal(meal_spend_center, 12) / 5) * 5,
        30,
        135,
    ).astype(int)

    campus_satisfaction = clip_likert(
        2.85
        - 0.28 * (crowd_index - 1.4)
        - 0.10 * (importance_variety - 3)
        - 0.08 * (company_index == 2)
        + rng.normal(0, 0.58, n)
    )
    futai_satisfaction = clip_likert(
        3.48
        + 0.09 * (importance_taste - 3)
        + 0.07 * (importance_variety - 3)
        + 0.04 * (importance_ambience - 3)
        - 0.05 * (importance_convenience - 3)
        + rng.normal(0, 0.55, n)
    )

    start = pd.Timestamp("2026-09-15 09:00:00")
    end = pd.Timestamp("2026-11-15 18:00:00")
    total_seconds = int((end - start).total_seconds())
    offsets = np.sort(rng.choice(total_seconds, size=n, replace=False))
    timestamps = start + pd.to_timedelta(offsets, unit="s")

    rows = []
    for index in range(n):
        if is_fu_tai[index]:
            comment_pool = COMMENTS["futai_positive"] + COMMENTS["neutral"]
        else:
            comment_pool = COMMENTS["canteen_positive"] + COMMENTS["neutral"]
        comment = "" if rng.random() < 0.34 else str(rng.choice(comment_pool))
        rows.append(
            {
                "timestamp": google_timestamp(pd.Timestamp(timestamps[index])),
                "year": YEARS[year_index[index]],
                "residence": RESIDENCES[residence_index[index]],
                "budget": int(weekly_budget[index]),
                "company": DINING_COMPANIES[company_index[index]],
                "venue": VENUES[venue_index[index]],
                "spend": int(meal_spend[index]),
                "periods": choose_periods(
                    rng,
                    int(residence_index[index]),
                    int(venue_index[index]),
                    int(segment_index[index]),
                ),
                "walk": WALK_QUEUE_TOLERANCE[walk_index[index]],
                "crowd": CROWD_TRANSFER[crowd_index[index]],
                "order": choose_order_items(
                    rng,
                    int(venue_index[index]),
                    int(segment_index[index]),
                ),
                "price": importance_label(int(importance_price[index])),
                "taste": importance_label(int(importance_taste[index])),
                "convenience": importance_label(int(importance_convenience[index])),
                "speed": importance_label(int(importance_speed[index])),
                "variety": importance_label(int(importance_variety[index])),
                "ambience": importance_label(int(importance_ambience[index])),
                "campus_satisfaction": satisfaction_label(int(campus_satisfaction[index])),
                "futai_satisfaction": satisfaction_label(int(futai_satisfaction[index])),
                "comment": comment,
            }
        )

    clean = pd.DataFrame(rows)
    clean.insert(0, "synthetic_case_id", [f"SYN{index:04d}" for index in range(1, n + 1)])
    clean.insert(1, "latent_segment", [SEGMENTS[index] for index in segment_index])
    clean["_case_id"] = [f"SYN{index:04d}" for index in range(1, n + 1)]
    clean["_latent_segment"] = [SEGMENTS[index] for index in segment_index]
    return clean


def _set_value(
    frame: pd.DataFrame,
    row_position: int,
    column: str,
    value: str,
    issues: list[dict[str, object]],
    issue_type: str,
    defect: bool = True,
) -> None:
    original = str(frame.iat[row_position, frame.columns.get_loc(column)])
    frame.iat[row_position, frame.columns.get_loc(column)] = value
    case_id = str(frame.iat[row_position, frame.columns.get_loc("_case_id")])
    issues.append(
        {
            "synthetic_case_id": case_id,
            "source_data_row": row_position + 1,
            "field": column,
            "issue_type": issue_type,
            "original_value": original,
            "corrupted_value": value,
            "classification": "injected_defect" if defect else "review_cue_retain",
        }
    )


def inject_controlled_issues(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(501)
    messy = clean.drop(columns=["_latent_segment"]).astype(object).copy()
    issues: list[dict[str, object]] = []
    used_rows: set[int] = set()

    def fresh_rows(count: int) -> np.ndarray:
        available = np.array([index for index in range(len(messy)) if index not in used_rows])
        selected = rng.choice(available, size=count, replace=False)
        used_rows.update(int(index) for index in selected)
        return selected

    # Missing required answers.
    missing_fields = [
        "year",
        "residence",
        "company",
        "walk",
        "crowd",
        "periods",
    ]
    for index, field in zip(fresh_rows(16), rng.choice(missing_fields, size=16)):
        _set_value(messy, int(index), field, "", issues, "missing_required")

    # Invalid Likert values.
    likert_fields = [
        "price",
        "taste",
        "convenience",
        "speed",
        "variety",
        "ambience",
        "campus_satisfaction",
        "futai_satisfaction",
    ]
    invalid_likert_values = ["6", "0", "Very important", "N/A", "5.5"]
    for index, field in zip(
        fresh_rows(8),
        rng.choice(likert_fields, size=8),
    ):
        _set_value(
            messy,
            int(index),
            field,
            str(rng.choice(invalid_likert_values)),
            issues,
            "invalid_likert",
        )

    # Invalid categories and ordinal labels.
    category_fields = {
        "year": "Unknown year",
        "residence": "Staying near campus",
        "company": "Usually with classmates",
        "venue": "Some restaurant",
        "walk": "About 15 minutes",
        "crowd": "Sometimes",
    }
    supplied_fields = list(category_fields)
    for index, field in zip(fresh_rows(6), rng.choice(supplied_fields, size=6)):
        _set_value(
            messy,
            int(index),
            field,
            category_fields[field],
            issues,
            "invalid_ordinal" if field in {"walk", "crowd"} else "invalid_category",
        )

    # Invalid numeric strings.
    numeric_fields = ["budget", "spend"]
    invalid_numbers = ["forty-five", "HK$50", "N/A", "unknown", "60 dollars"]
    for index, field in zip(fresh_rows(5), rng.choice(numeric_fields, size=5)):
        _set_value(
            messy,
            int(index),
            field,
            str(rng.choice(invalid_numbers)),
            issues,
            "invalid_numeric",
        )

    # Negative numeric values.
    for index in fresh_rows(4):
        field = str(rng.choice(numeric_fields))
        _set_value(
            messy,
            int(index),
            field,
            "-" + str(int(10 + rng.integers(0, 40))),
            issues,
            "negative_numeric",
        )

    # Q10 item-count violations.
    for index in fresh_rows(14):
        if rng.random() < 0.5:
            value = ORDER_ITEMS[int(rng.integers(0, len(ORDER_ITEMS)))]
        else:
            selected = rng.choice(len(ORDER_ITEMS), size=5, replace=False)
            value = ", ".join(ORDER_ITEMS[int(position)] for position in sorted(selected))
        _set_value(messy, int(index), "order", value, issues, "q10_item_count")

    # Zero-budget issues.
    for index in fresh_rows(8):
        _set_value(messy, int(index), "budget", "0", issues, "zero_budget")

    # Meal spend greater than weekly budget.
    for index in fresh_rows(10):
        _set_value(messy, int(index), "budget", "20", issues, "spend_over_budget")
        messy.iat[int(index), messy.columns.get_loc("spend")] = str(int(rng.integers(60, 111)))

    # Plausible extreme values that should be retained.
    for index in fresh_rows(7):
        _set_value(
            messy,
            int(index),
            "budget",
            str(int(rng.choice([1800, 2000, 2200, 2500]))),
            issues,
            "iqr_outlier",
            defect=False,
        )
    for index in fresh_rows(7):
        _set_value(
            messy,
            int(index),
            "spend",
            str(int(rng.choice([120, 140, 160, 180, 200]))),
            issues,
            "iqr_outlier",
            defect=False,
        )

    # Create duplicate answer sets by appending copied rows with unique timestamps.
    duplicate_source_rows = rng.choice(len(messy), size=18, replace=False)
    duplicate_rows = []
    duplicate_issue_rows: list[dict[str, object]] = []
    base_timestamp = pd.Timestamp("2026-11-16 09:00:00")
    for copy_number, source_position in enumerate(duplicate_source_rows, start=1):
        copied = messy.iloc[int(source_position)].copy()
        copied.loc["timestamp"] = google_timestamp(
            base_timestamp + pd.Timedelta(minutes=4 * copy_number)
        )
        duplicate_rows.append(copied)
        duplicate_issue_rows.append(
            {
                "synthetic_case_id": "DUPLICATE",
                "source_data_row": len(messy) + copy_number,
                "field": "record_level",
                "issue_type": "duplicate_answers",
                "original_value": "",
                "corrupted_value": "",
                "classification": "injected_defect",
            }
        )
    if duplicate_rows:
        messy = pd.concat([messy, pd.DataFrame(duplicate_rows)], ignore_index=True)

    # Duplicate timestamps without duplicating answer sets.
    timestamp_rows = rng.choice(len(clean) - 2, size=6, replace=False)
    for position in timestamp_rows:
        position = int(position) + 1
        duplicate_timestamp = str(messy.iat[position - 1, messy.columns.get_loc("timestamp")])
        _set_value(
            messy,
            position,
            "timestamp",
            duplicate_timestamp,
            issues,
            "duplicate_timestamp",
        )

    issues.append(
        {
            "synthetic_case_id": "EXPORT",
            "source_data_row": "",
            "field": "",
            "issue_type": "duplicate_answer_exports_appended",
            "original_value": "",
            "corrupted_value": str(len(duplicate_rows)),
            "classification": "injected_defect",
        }
    )
    issue_frame = pd.concat([pd.DataFrame(issues), pd.DataFrame(duplicate_issue_rows)], ignore_index=True)
    return messy, issue_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean = generate_clean_cases(args.records, args.seed)
    messy, issues = inject_controlled_issues(clean)

    source_columns = list(
        pd.read_csv(RAW_SCHEMA_PATH, encoding="utf-8-sig", nrows=0).columns
    )
    short_columns = [
        "timestamp",
        "year",
        "residence",
        "budget",
        "company",
        "venue",
        "spend",
        "periods",
        "walk",
        "crowd",
        "order",
        "price",
        "taste",
        "convenience",
        "speed",
        "variety",
        "ambience",
        "campus_satisfaction",
        "futai_satisfaction",
        "comment",
    ]
    if len(source_columns) != len(short_columns):
        raise ValueError("Source schema and generator short-name schema have different lengths.")
    column_map = dict(zip(short_columns, source_columns))

    ground_truth = clean.drop(columns=["_case_id", "_latent_segment"]).rename(
        columns=column_map
    ).copy()
    messy_public = messy.drop(columns=["synthetic_case_id", "latent_segment", "_case_id"]).rename(
        columns=column_map
    ).copy()
    raw_path = args.output_dir / "SYNTHETIC_500_messy_raw.csv"
    ground_truth_path = args.output_dir / "INTERNAL_ground_truth_500.csv"
    issues_path = args.output_dir / "INTERNAL_injected_issues.csv"
    manifest_path = args.output_dir / "manifest.json"

    messy_public.to_csv(raw_path, index=False, encoding="utf-8-sig")
    ground_truth.to_csv(ground_truth_path, index=False, encoding="utf-8-sig")
    issues.to_csv(issues_path, index=False, encoding="utf-8-sig")

    venue = messy["venue"]
    campus_count = int(venue.str.startswith("校內").sum())
    futai_count = int(venue.str.startswith("富泰").sum())
    manifest = {
        "dataset": raw_path.name,
        "synthetic": True,
        "intended_use": "Educational presentation and data-mining method demonstration only.",
        "warning": (
            "This is simulated data. Do not present it as observed Lingnan student opinion, "
            "do not merge it with the 17 real pilot responses, and do not call it a real sample."
        ),
        "base_cases": args.records,
        "exported_rows_after_duplicate_injection": len(messy_public),
        "questionnaire_columns": messy_public.shape[1],
        "random_seed": args.seed,
        "campus_main_venue_rows": campus_count,
        "fu_tai_main_venue_rows": futai_count,
        "injected_issue_records": len(issues),
        "generated_on_utc": datetime.now(timezone.utc).isoformat(),
        "ground_truth_file": ground_truth_path.name,
        "issue_log_file": issues_path.name,
        "important_files": {
            raw_path.name: "Messy data for the cleaning demonstration. Safe to show as simulation.",
            ground_truth_path.name: "Internal benchmark reference. Not an input to analysis.",
            issues_path.name: "Internal injected-defect key. Not an input to analysis.",
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Messy synthetic CSV: {raw_path}")
    print(f"Ground truth: {ground_truth_path}")
    print(f"Issue log: {issues_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
