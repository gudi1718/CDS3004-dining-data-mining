"""Generate clearly labelled synthetic survey data for pipeline testing only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from survey_schema import (
    CROWD_TRANSFER,
    DINING_COMPANIES,
    MEAL_PERIODS,
    ORDER_ITEMS,
    RESIDENCES,
    VENUES,
    WALK_QUEUE_TOLERANCE,
    YEARS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_SOURCE = PROJECT_ROOT / "data" / "raw" / "survey_responses.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "synthetic" / "futai_survey_synthetic_180.csv"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "synthetic" / "futai_survey_synthetic_180_manifest.json"

COMMENTS = {
    "canteen": [
        "希望校內多啲平價選擇",
        "午市真係太迫，等位時間長",
        "校內晚市選擇偏少",
        "希望增加米線同粉麵選擇",
        "座位不足，繁忙時間好難搵位",
        "食物味道可以再改善",
        "希望營業時間延長",
        "份量可以大啲",
    ],
    "futai": [
        "富泰兩餸飯性價比高",
        "希望富泰多啲素食選擇",
        "富泰選擇多，但落雨來回唔方便",
        "希望引入日式快餐",
        "茶餐廳午市有時都要等好耐",
        "連鎖快餐價格偏高",
        "希望多啲健康餐同沙律",
        "小店選擇唔錯，希望保持水準",
    ],
    "neutral": [
        "希望兩邊都增加平價套餐",
        "最緊要快、飽同價錢合理",
        "希望有更多學生優惠",
        "如果校內唔使排隊會多啲喺校內食",
        "落雨天會優先揀校內",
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


def generate(records: int, seed: int) -> pd.DataFrame:
    """Generate variables with plausible artificial associations."""

    rng = np.random.default_rng(seed)
    n = records

    year_idx = rng.choice(4, size=n, p=[0.24, 0.31, 0.27, 0.18])
    residence_probs = np.array(
        [
            [0.62, 0.18, 0.20],
            [0.46, 0.27, 0.27],
            [0.34, 0.31, 0.35],
            [0.20, 0.25, 0.55],
        ]
    )
    residence_idx = np.array([rng.choice(3, p=residence_probs[y]) for y in year_idx])

    company_probs = np.array(
        [
            [0.24, 0.44, 0.32],
            [0.32, 0.46, 0.22],
            [0.40, 0.43, 0.17],
            [0.52, 0.35, 0.13],
        ]
    )
    company_idx = np.array([rng.choice(3, p=company_probs[y]) for y in year_idx])

    price_sens = rng.normal(0, 1, n)
    taste_sens = rng.normal(0, 1, n)
    conv_sens = rng.normal(0, 1, n)
    speed_sens = rng.normal(0, 1, n)
    variety_sens = rng.normal(0, 1, n)
    ambience_sens = rng.normal(0, 1, n)

    def importance(latent: np.ndarray, noise_scale: float = 0.55) -> np.ndarray:
        raw = 3.20 + 0.70 * latent + rng.normal(0, noise_scale, n)
        return np.clip(np.rint(raw), 1, 5).astype(int)

    imp_price = importance(price_sens)
    imp_taste = importance(taste_sens)
    imp_convenience = importance(conv_sens)
    imp_speed = importance(speed_sens)
    imp_variety = importance(variety_sens)
    imp_ambience = importance(ambience_sens)

    crowd_latent = (
        0.65
        + 0.58 * speed_sens
        + 0.24 * variety_sens
        - 0.30 * conv_sens
        + rng.normal(0, 0.70, n)
    )
    crowd_idx = np.digitize(crowd_latent, [-0.35, 0.45, 1.25]).astype(int)

    residence_shift = np.array([0.08, 0.02, -0.22])[residence_idx]
    fu_utility = (
        0.48
        + 0.22 * (imp_price - 3)
        + 0.38 * (imp_taste - 3)
        - 0.52 * (imp_convenience - 3)
        + 0.28 * (imp_speed - 3)
        + 0.46 * (imp_variety - 3)
        + 0.22 * (imp_ambience - 3)
        + 0.48 * (crowd_idx - 1.5)
        + residence_shift
        + rng.normal(0, 0.70, n)
    )
    fu_prob = 1 / (1 + np.exp(-fu_utility))
    is_futai = rng.random(n) < fu_prob

    venue_idx = np.empty(n, dtype=int)
    for index in range(n):
        if is_futai[index]:
            weights = np.array(
                [
                    0.0,
                    0.0,
                    0.37 + 0.04 * (price_sens[index] + taste_sens[index]),
                    0.24 + 0.06 * (speed_sens[index] + ambience_sens[index]),
                    0.39 + 0.05 * (taste_sens[index] + variety_sens[index]),
                ]
            )
        else:
            weights = np.array(
                [
                    0.87 - 0.03 * speed_sens[index] - 0.02 * variety_sens[index],
                    0.13 + 0.03 * ambience_sens[index] + 0.02 * variety_sens[index],
                    0.0,
                    0.0,
                    0.0,
                ]
            )
        weights = np.maximum(weights, 0)
        venue_idx[index] = rng.choice(5, p=weights / weights.sum())

    walk_latent = (
        -0.42 * conv_sens
        + 0.30 * taste_sens
        + 0.18 * ambience_sens
        + 0.30 * is_futai
        + rng.normal(0, 0.80, n)
    )
    walk_idx = np.digitize(walk_latent, [-0.55, 0.35, 1.30]).astype(int)

    budget_base = np.array([430, 470, 390])[residence_idx]
    budget_base += 70 * (year_idx >= 2) + 45 * (company_idx == 2)
    budget = np.clip(np.rint(rng.normal(budget_base, 190) / 10) * 10, 100, 1600).astype(int)
    high_budget_mask = rng.random(n) < 0.035
    budget[high_budget_mask] = rng.choice([1800, 2000, 2500], size=high_budget_mask.sum())

    spend_center = np.array([45, 88, 43, 56, 60])[venue_idx]
    spend_spread = np.array([8, 26, 8, 14, 15])[venue_idx]
    spend = np.clip(np.rint(rng.normal(spend_center, spend_spread) / 5) * 5, 30, 200).astype(int)
    spend += (budget >= 900) * np.where(is_futai, 3, 1)
    spend = np.clip(spend, 30, 200)

    sat_campus_raw = (
        3.05
        - 0.31 * (crowd_idx - 1.5)
        + 0.12 * (imp_variety - 3)
        - 0.08 * (company_idx == 2)
        + rng.normal(0, 0.72, n)
    )
    sat_futai_raw = (
        3.55
        + 0.12 * (imp_taste - 3)
        + 0.10 * (imp_ambience - 3)
        - 0.06 * (imp_convenience - 3)
        + rng.normal(0, 0.63, n)
    )
    sat_campus = np.clip(np.rint(sat_campus_raw), 1, 5).astype(int)
    sat_futai = np.clip(np.rint(sat_futai_raw), 1, 5).astype(int)

    meal_period_rows = []
    for index in range(n):
        selected = [
            rng.random() < 0.12 + 0.05 * (residence_idx[index] == 0),
            rng.random() < 0.88 - 0.05 * (year_idx[index] == 3),
            rng.random() < 0.22 + 0.08 * (year_idx[index] <= 1),
            rng.random() < 0.34 + 0.24 * (residence_idx[index] == 0) + 0.05 * (venue_idx[index] in [3, 4]),
            rng.random() < 0.04 + 0.05 * (residence_idx[index] == 0),
        ]
        if not any(selected):
            selected[1] = True
        meal_period_rows.append(", ".join(label for label, keep in zip(MEAL_PERIODS, selected) if keep))

    item_probs_by_venue = {
        0: [0.34, 0.30, 0.32, 0.06, 0.04, 0.10, 0.18, 0.34, 0.45],
        1: [0.27, 0.10, 0.17, 0.03, 0.62, 0.04, 0.32, 0.28, 0.62],
        2: [0.18, 0.72, 0.28, 0.03, 0.04, 0.04, 0.30, 0.33, 0.50],
        3: [0.15, 0.07, 0.12, 0.70, 0.03, 0.05, 0.48, 0.58, 0.25],
        4: [0.23, 0.12, 0.43, 0.12, 0.10, 0.08, 0.36, 0.52, 0.36],
    }
    order_rows = []
    for index in range(n):
        count = rng.choice([2, 3, 4], p=[0.31, 0.45, 0.24])
        probabilities = np.asarray(item_probs_by_venue[venue_idx[index]], dtype=float)
        probabilities = probabilities / probabilities.sum()
        picked = sorted(rng.choice(len(ORDER_ITEMS), size=count, replace=False, p=probabilities))
        order_rows.append(", ".join(ORDER_ITEMS[position] for position in picked))

    comment_rows = []
    for index in range(n):
        if rng.random() < 0.36:
            comment_rows.append("")
            continue
        category = "futai" if is_futai[index] else ("canteen" if venue_idx[index] <= 1 else "neutral")
        comment_rows.append(str(rng.choice(COMMENTS[category] + COMMENTS["neutral"])))

    start = pd.Timestamp("2026-11-09 09:00:00")
    end = pd.Timestamp("2026-11-15 17:40:00")
    seconds = rng.integers(0, int((end - start).total_seconds()), size=n)
    timestamps = sorted(start + pd.to_timedelta(seconds, unit="s"))

    rows = []
    for index in range(n):
        rows.append(
            {
                "timestamp": google_timestamp(timestamps[index]),
                "year": YEARS[year_idx[index]],
                "residence": RESIDENCES[residence_idx[index]],
                "budget": int(budget[index]),
                "company": DINING_COMPANIES[company_idx[index]],
                "venue": VENUES[venue_idx[index]],
                "spend": int(spend[index]),
                "period": meal_period_rows[index],
                "walk": WALK_QUEUE_TOLERANCE[walk_idx[index]],
                "crowd": CROWD_TRANSFER[crowd_idx[index]],
                "order": order_rows[index],
                "price": importance_label(imp_price[index]),
                "taste": importance_label(imp_taste[index]),
                "convenience": importance_label(imp_convenience[index]),
                "speed": importance_label(imp_speed[index]),
                "variety": importance_label(imp_variety[index]),
                "ambience": importance_label(imp_ambience[index]),
                "campus_satisfaction": satisfaction_label(sat_campus[index]),
                "futai_satisfaction": satisfaction_label(sat_futai[index]),
                "comment": comment_rows[index],
            }
        )

    frame = pd.DataFrame(rows)
    frame.columns = list(pd.read_csv(DEFAULT_SCHEMA_SOURCE, encoding="utf-8-sig", nrows=0).columns)
    return frame


def validate(frame: pd.DataFrame) -> dict[str, object]:
    schema = pd.read_csv(DEFAULT_SCHEMA_SOURCE, encoding="utf-8-sig", nrows=0)
    if len(frame.columns) != schema.shape[1]:
        raise ValueError("Synthetic frame does not match the questionnaire column count")

    required = frame.iloc[:, :19]
    likert = frame.iloc[:, 11:19].apply(lambda column: column.astype(str).str.extract(r"^(\d)")[0])
    likert_numeric = pd.to_numeric(likert.stack(), errors="coerce")
    venue_counts = frame.iloc[:, 5].value_counts()
    futai_count = int(venue_counts.reindex(VENUES[2:]).fillna(0).sum())

    if required.apply(lambda column: column.astype(str).str.strip().eq("").any()).any():
        raise ValueError("Synthetic required fields contain blanks")
    if not likert_numeric.between(1, 5).all():
        raise ValueError("Synthetic Likert values fall outside 1-5")
    if not frame.iloc[:, 10].map(lambda value: 2 <= len(value.split(", ")) <= 4).all():
        raise ValueError("Synthetic Q10 rows do not contain 2-4 items")

    return {
        "records": len(frame),
        "fu_tai_records": futai_count,
        "campus_records": len(frame) - futai_count,
        "optional_comments_blank": int(frame.iloc[:, 19].astype(str).str.strip().eq("").sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=180)
    parser.add_argument("--seed", type=int, default=3004)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    if not 150 <= args.records <= 200:
        raise ValueError("Use 150-200 records as requested for this synthetic pilot")
    if not DEFAULT_SCHEMA_SOURCE.exists():
        raise FileNotFoundError(f"Schema source not found: {DEFAULT_SCHEMA_SOURCE}")

    frame = generate(args.records, args.seed)
    summary = validate(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, encoding="utf-8-sig")

    manifest = {
        "dataset": args.output.name,
        "synthetic": True,
        "records": args.records,
        "random_seed": args.seed,
        "generated_on": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "schema_source": DEFAULT_SCHEMA_SOURCE.name,
        "purpose": "Coding, data-quality testing, exploratory analysis, and method demonstration only.",
        "warning": (
            "This dataset is artificial. Do not report it as observed student opinion, "
            "do not merge it with the real survey, and do not use it as empirical evidence."
        ),
        "validation": summary,
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Synthetic CSV: {args.output}")
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()

