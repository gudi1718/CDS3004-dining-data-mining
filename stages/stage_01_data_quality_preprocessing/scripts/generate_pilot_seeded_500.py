"""Generate 500 pilot-seeded synthetic cases from the 17 real pilot responses.

Each synthetic case is derived from one real pilot response using controlled perturbation.
This does not create 500 real students and must never be described that way.

The public raw CSV has the same 20 questionnaire columns as Google Forms. Internal files
retain the pilot seed ID and a ground-truth clean row for cleaning benchmarks.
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

PILOT_PATH = PROJECT_ROOT / "data" / "raw" / "survey_responses.csv"
GENERATOR_PATH = Path(__file__).with_name("generate_synthetic_500.py")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic" / "pilot_seeded_500"

SHORT_COLUMNS = [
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
LIKERT_COLUMNS = [
    "price",
    "taste",
    "convenience",
    "speed",
    "variety",
    "ambience",
    "campus_satisfaction",
    "futai_satisfaction",
]
ORDINAL_OPTIONS = {
    "walk": WALK_QUEUE_TOLERANCE,
    "crowd": CROWD_TRANSFER,
}
CATEGORICAL_OPTIONS = {
    "year": YEARS,
    "residence": RESIDENCES,
    "company": DINING_COMPANIES,
}


def load_generator_module():
    spec = importlib.util.spec_from_file_location("independent_generator", GENERATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {GENERATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


basegen = load_generator_module()


def google_timestamp(timestamp: pd.Timestamp) -> str:
    period = "上午" if timestamp.hour < 12 else "下午"
    hour12 = timestamp.hour % 12 or 12
    return (
        f"{timestamp.year}年{timestamp.month}月{timestamp.day}日 "
        f"{period}{hour12:02d}:{timestamp.minute:02d}:{timestamp.second:02d}"
    )


def parse_likert(value: object) -> int:
    text = str(value).strip()
    for number in range(1, 6):
        if text.startswith(str(number)):
            return number
    raise ValueError(f"Invalid pilot Likert value: {value!r}")


def likert_label(value: int) -> str:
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


def split_items(value: object) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def load_pilot() -> pd.DataFrame:
    if not PILOT_PATH.exists():
        raise FileNotFoundError(f"Real pilot data not found: {PILOT_PATH}")
    raw = pd.read_csv(PILOT_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if len(raw) != 17:
        raise ValueError(f"Expected exactly 17 real pilot responses; found {len(raw)}")
    if raw.shape[1] != 20:
        raise ValueError(f"Expected 20 questionnaire columns; found {raw.shape[1]}")

    pilot = raw.copy()
    pilot.columns = SHORT_COLUMNS
    pilot.insert(0, "pilot_seed_id", [f"R{index:03d}" for index in range(1, len(pilot) + 1)])
    for column in ("budget", "spend"):
        pilot[column] = pd.to_numeric(pilot[column], errors="coerce").astype(float)
    return pilot


def mutate_likert(value: object, rng: np.random.Generator, probability: float = 0.20) -> int:
    number = parse_likert(value)
    if rng.random() < probability:
        number += int(rng.choice([-1, 1]))
    return int(np.clip(number, 1, 5))


def mutate_ordinal(
    value: str,
    options: tuple[str, ...],
    rng: np.random.Generator,
    probability: float = 0.16,
) -> str:
    index = options.index(value)
    if rng.random() < probability:
        index = int(np.clip(index + rng.choice([-1, 1]), 0, len(options) - 1))
    return options[index]


def mutate_categorical(
    value: str,
    options: tuple[str, ...],
    rng: np.random.Generator,
    probability: float = 0.08,
) -> str:
    if rng.random() >= probability:
        return value
    return str(rng.choice(options))


def mutate_meal_periods(value: str, rng: np.random.Generator) -> str:
    selected = set(split_items(value))
    if rng.random() < 0.22:
        option = str(rng.choice(MEAL_PERIODS))
        if option in selected and len(selected) > 1:
            selected.remove(option)
        else:
            selected.add(option)
    if not selected:
        selected.add("午市高峰 (12:00 - 14:00)")
    ordered = [period for period in MEAL_PERIODS if period in selected]
    return ", ".join(ordered)


def mutate_order_items(value: str, rng: np.random.Generator) -> str:
    selected = set(split_items(value))
    if not 2 <= len(selected) <= 4:
        selected = {"兩餸飯 / 三餸飯", "湯粉麵 / 米線"}
    if rng.random() < 0.24:
        option = str(rng.choice(ORDER_ITEMS))
        if option in selected and len(selected) > 2:
            selected.remove(option)
        elif option not in selected and len(selected) < 4:
            selected.add(option)
        else:
            fallback = str(rng.choice([item for item in ORDER_ITEMS if item not in selected]))
            selected.add(fallback)
            if len(selected) > 4:
                selected.remove(str(rng.choice(sorted(selected))))
    ordered = [item for item in ORDER_ITEMS if item in selected]
    return ", ".join(ordered)


def mutate_venue(value: str, rng: np.random.Generator) -> str:
    if value.startswith("校內"):
        options = [VENUES[0], VENUES[1]]
    else:
        options = [VENUES[2], VENUES[3], VENUES[4]]
    if rng.random() < 0.10:
        return str(rng.choice(options))
    return value


def generate_seeded_cases(pilot: pd.DataFrame, records: int, seed: int) -> pd.DataFrame:
    if records != 500:
        raise ValueError("Pilot-seeded educational expansion is configured for exactly 500 cases.")

    rng = np.random.default_rng(seed)
    campus_seeds = pilot.loc[pilot["venue"].str.startswith("校內"), "pilot_seed_id"].tolist()
    futai_seeds = pilot.loc[pilot["venue"].str.startswith("富泰"), "pilot_seed_id"].tolist()
    if not campus_seeds or not futai_seeds:
        raise ValueError("Pilot must contain both campus and Fu Tai seed responses")

    # Sample from all 17 pilot seeds with replacement, without forcing the
    # campus/Fu Tai counts to reproduce the pilot ratio exactly. The observed
    # ratio is therefore a random outcome of the seed draw.
    seed_ids = list(rng.choice(pilot["pilot_seed_id"].to_numpy(), size=records, replace=True))

    pilot_by_id = pilot.set_index("pilot_seed_id", drop=False)
    budget_median = float(pilot.loc[pilot["budget"] > 0, "budget"].median())
    spend_median = float(pilot["spend"].median())

    start = pd.Timestamp("2026-09-15 09:00:00")
    end = pd.Timestamp("2026-11-15 18:00:00")
    total_seconds = int((end - start).total_seconds())
    offsets = np.sort(rng.choice(total_seconds, size=records, replace=False))

    rows: list[dict[str, object]] = []
    seen_answer_sets: set[tuple[str, ...]] = set()

    for index, pilot_seed_id in enumerate(seed_ids):
        source = pilot_by_id.loc[pilot_seed_id]
        budget_seed = float(source["budget"]) if float(source["budget"]) > 0 else budget_median
        spend_seed = float(source["spend"]) if float(source["spend"]) > 0 else spend_median

        budget = int(max(120, min(2500, round(budget_seed * (1 + rng.normal(0, 0.075)) / 5) * 5)))
        spend = int(max(30, min(200, round(spend_seed * (1 + rng.normal(0, 0.075)) / 5) * 5)))

        row = {
            "year": mutate_categorical(str(source["year"]), YEARS, rng),
            "residence": mutate_categorical(str(source["residence"]), RESIDENCES, rng),
            "budget": budget,
            "company": mutate_categorical(str(source["company"]), DINING_COMPANIES, rng),
            "venue": mutate_venue(str(source["venue"]), rng),
            "spend": spend,
            "periods": mutate_meal_periods(str(source["periods"]), rng),
            "walk": mutate_ordinal(str(source["walk"]), WALK_QUEUE_TOLERANCE, rng),
            "crowd": mutate_ordinal(str(source["crowd"]), CROWD_TRANSFER, rng),
            "order": mutate_order_items(str(source["order"]), rng),
            "comment": str(source["comment"]),
        }

        for column in LIKERT_COLUMNS:
            value = mutate_likert(source[column], rng)
            row[column] = (
                satisfaction_label(value)
                if column in {"campus_satisfaction", "futai_satisfaction"}
                else likert_label(value)
            )

        answer_key = tuple(str(row[column]) for column in SHORT_COLUMNS if column != "timestamp")
        retries = 0
        while answer_key in seen_answer_sets and retries < 20:
            row["budget"] = int(max(120, min(2500, row["budget"] + int(rng.integers(-25, 26)))))
            row["spend"] = int(max(30, min(200, row["spend"] + int(rng.integers(-5, 6)))))
            answer_key = tuple(str(row[column]) for column in SHORT_COLUMNS if column != "timestamp")
            retries += 1
        if answer_key in seen_answer_sets:
            raise ValueError("Could not produce 500 unique pilot-seeded answer patterns")
        seen_answer_sets.add(answer_key)

        row["timestamp"] = google_timestamp(start + pd.Timedelta(seconds=int(offsets[index])))
        row["synthetic_case_id"] = f"PSYN{index + 1:04d}"
        row["pilot_seed_id"] = str(pilot_seed_id)
        row["latent_segment"] = "Pilot-seeded"
        row["_case_id"] = f"PSYN{index + 1:04d}"
        row["_latent_segment"] = "Pilot-seeded"
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame = frame[["synthetic_case_id", "pilot_seed_id", "latent_segment", *SHORT_COLUMNS, "_case_id", "_latent_segment"]]
    return frame


def write_calibration_report(
    path: Path,
    pilot: pd.DataFrame,
    clean: pd.DataFrame,
    seed: int,
) -> None:
    def pct(series: pd.Series) -> dict[str, float]:
        counts = series.value_counts(normalize=True).sort_index()
        return {str(key): round(100 * float(value), 1) for key, value in counts.items()}

    venue_short = {
        VENUES[0]: "Campus canteen",
        VENUES[1]: "Campus restaurant",
        VENUES[2]: "Fu Tai rice shop",
        VENUES[3]: "Fu Tai chain fast food",
        VENUES[4]: "Fu Tai cafe / noodle / small shop",
    }
    pilot_venue = pilot["venue"].map(venue_short)
    clean_venue = clean["venue"].map(venue_short)
    pilot_group = pilot_venue.str.startswith("Fu Tai")
    clean_group = clean_venue.str.startswith("Fu Tai")

    def mean_likert(frame: pd.DataFrame, column: str) -> float:
        return round(float(frame[column].map(parse_likert).mean()), 2)

    lines = [
        "# Pilot-seeded synthetic data calibration",
        "",
        "**The 17 real pilot responses are seeds, not multiplied real respondents.**",
        "",
        "## Method",
        "",
        "1. Each synthetic case starts from one of the 17 real pilot response patterns.",
        "2. The synthetic case inherits the seed's main venue group and approximate preferences.",
        "3. Small controlled perturbations are applied to spending, demographics, importance ratings, meal periods, and order combinations.",
        "4. The generator samples all 17 pilot seeds with replacement without forcing the Campus/Fu Tai counts to match the pilot ratio.",
        "5. The resulting Campus/Fu Tai ratio is allowed to vary naturally across runs, and all 500 answer patterns are unique before data-quality defects are injected.",
        "",
        "This is a transparent educational expansion. It is not statistical evidence that the synthetic rows represent the Lingnan student population.",
        "",
        "## Pilot versus generated data",
        "",
        "| Measure | 17 real pilot responses | 500 synthetic clean cases |",
        "|---|---:|---:|",
        f"| Campus main venue | {int((~pilot_group).sum())} | {int((~clean_group).sum())} |",
        f"| Fu Tai main venue | {int(pilot_group.sum())} | {int(clean_group.sum())} |",
        f"| Fu Tai share | {100 * pilot_group.mean():.1f}% | {100 * clean_group.mean():.1f}% |",
        f"| Mean price importance | {mean_likert(pilot, 'price'):.2f} | {mean_likert(clean, 'price'):.2f} |",
        f"| Mean convenience importance | {mean_likert(pilot, 'convenience'):.2f} | {mean_likert(clean, 'convenience'):.2f} |",
        f"| Mean campus satisfaction | {mean_likert(pilot, 'campus_satisfaction'):.2f} | {mean_likert(clean, 'campus_satisfaction'):.2f} |",
        f"| Mean Fu Tai satisfaction | {mean_likert(pilot, 'futai_satisfaction'):.2f} | {mean_likert(clean, 'futai_satisfaction'):.2f} |",
        "",
        "## Venue distribution comparison",
        "",
        "| Venue category | Pilot share | Synthetic share |",
        "|---|---:|---:|",
    ]
    pilot_venue_pct = pct(pilot_venue)
    clean_venue_pct = pct(clean_venue)
    for category in sorted(set(pilot_venue_pct) | set(clean_venue_pct)):
        lines.append(
            f"| {category} | {pilot_venue_pct.get(category, 0.0):.1f}% | "
            f"{clean_venue_pct.get(category, 0.0):.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Random seed: {seed}",
            "- Source pilot rows: 17",
            "- Synthetic base cases: 500",
            "- Public presentation columns: same 20 questionnaire columns",
            "- Internal provenance fields: synthetic_case_id and pilot_seed_id",
            "",
            "## Required presentation statement",
            "",
            "> We used 17 real pilot responses as seeds to generate 500 synthetic cases for an educational data-mining demonstration.",
            "",
            "Do not say:",
            "",
            "> We expanded the survey to 517 real respondents.",
            "",
            "or:",
            "",
            "> The 500 records are statistically representative of Lingnan students.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    pilot = load_pilot()
    clean = generate_seeded_cases(pilot, args.records, args.seed)

    messy, issues = basegen.inject_controlled_issues(clean)
    public_messy = messy.drop(
        columns=["synthetic_case_id", "pilot_seed_id", "latent_segment", "_case_id"]
    ).copy()
    source_columns = list(
        pd.read_csv(PILOT_PATH, encoding="utf-8-sig", nrows=0).columns
    )
    public_messy.columns = source_columns

    ground_truth = clean.drop(columns=["latent_segment", "_case_id"]).rename(
        columns=dict(zip(SHORT_COLUMNS, source_columns))
    )
    ground_truth = ground_truth[
        ["synthetic_case_id", "pilot_seed_id", *source_columns]
    ].copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "SYNTHETIC_PILOT_SEEDED_500_messy_raw.csv"
    truth_path = args.output_dir / "INTERNAL_pilot_seeded_ground_truth_500.csv"
    issues_path = args.output_dir / "INTERNAL_pilot_seeded_injected_issues.csv"
    calibration_path = args.output_dir / "pilot_seed_calibration.md"
    manifest_path = args.output_dir / "manifest.json"

    public_messy.to_csv(raw_path, index=False, encoding="utf-8-sig")
    ground_truth.to_csv(truth_path, index=False, encoding="utf-8-sig")
    issues.to_csv(issues_path, index=False, encoding="utf-8-sig")
    write_calibration_report(calibration_path, pilot, clean, args.seed)

    manifest = {
        "dataset": raw_path.name,
        "synthetic": True,
        "pilot_seeded": True,
        "method": "Controlled perturbation of 17 real pilot response patterns",
        "real_pilot_seed_responses": 17,
        "synthetic_base_cases": args.records,
        "raw_exported_rows_after_injected_duplicates": len(public_messy),
        "questionnaire_columns": len(source_columns),
        "random_seed": args.seed,
        "warning": (
            "Synthetic cases are not real students. The 17 pilot responses are used as seeds, "
            "not multiplied into statistically valid observations."
        ),
        "ground_truth_file": truth_path.name,
        "issue_log_file": issues_path.name,
        "calibration_report": calibration_path.name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Messy public CSV: {raw_path}")
    print(f"Ground truth: {truth_path}")
    print(f"Calibration report: {calibration_path}")


if __name__ == "__main__":
    main()
