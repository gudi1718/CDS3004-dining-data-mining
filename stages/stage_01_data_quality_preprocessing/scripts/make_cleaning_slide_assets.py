"""Create slide-ready assets explaining the Stage 1 synthetic cleaning result."""

from __future__ import annotations

from pathlib import Path
import csv
import json

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEMO_DIR = STAGE_ROOT / "outputs" / "synthetic_demo"
RAW_PATH = PROJECT_ROOT / "data" / "synthetic" / "education_demo_500" / "SYNTHETIC_500_messy_raw.csv"
ISSUES_PATH = PROJECT_ROOT / "data" / "synthetic" / "education_demo_500" / "INTERNAL_injected_issues.csv"

FONT_REGULAR = Path(r"C:\Windows\Fonts\segoeui.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\segoeuib.ttf")

CANVAS = (1920, 1080)
BG = "#F6FAFB"
INK = "#173B46"
MUTED = "#58727B"
TEAL = "#4E9CAE"
TEAL_DARK = "#32788A"
TEAL_LIGHT = "#DDEEF2"
GREEN = "#3C8C72"
GREEN_LIGHT = "#DDF0E7"
CORAL = "#C46C42"
CORAL_LIGHT = "#F8E5DB"
RED = "#B4534B"
RED_LIGHT = "#F7E1DE"
WHITE = "#FFFFFF"
GRID = "#D8E6EA"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REGULAR
    if not path.exists():
        raise FileNotFoundError(f"Required Windows font not found: {path}")
    return ImageFont.truetype(str(path), size)


def draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    size: int,
    color: str = INK,
    bold: bool = False,
    anchor: str | None = None,
) -> None:
    draw.text(xy, text, font=font(size, bold), fill=color, anchor=anchor)


def rounded_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str,
    *,
    radius: int = 24,
    outline: str | None = GRID,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    *,
    fill: str,
    text_color: str,
    size: int = 22,
    bold: bool = True,
) -> None:
    draw.rounded_rectangle(box, radius=(box[3] - box[1]) // 2, fill=fill)
    draw_text(
        draw,
        ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2),
        text,
        size=size,
        color=text_color,
        bold=bold,
        anchor="mm",
    )


def exclusion_reason(value: str) -> str:
    if value.startswith("missing_required"):
        return "Missing required answer"
    if value.startswith("invalid_likert"):
        return "Invalid Likert value"
    if value.startswith("invalid_numeric"):
        return "Invalid numeric value"
    if value.startswith("iqr_outlier; negative_numeric"):
        return "Negative numeric value"
    if value.startswith("invalid_category"):
        return "Invalid category label"
    if value.startswith("invalid_ordinal"):
        return "Invalid ordinal label"
    return "Other structural error"


def load_counts() -> tuple[dict[str, int], pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
    excluded = pd.read_csv(DEMO_DIR / "excluded_records.csv", encoding="utf-8-sig")
    decisions = pd.read_csv(DEMO_DIR / "cleaning_decisions_applied.csv", encoding="utf-8-sig")
    issues = pd.read_csv(ISSUES_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    metrics = json.loads((DEMO_DIR / "benchmark_metrics.json").read_text(encoding="utf-8"))

    duplicate_exports = excluded.loc[excluded["source_data_row"].gt(500)].copy()
    invalid_base = excluded.loc[excluded["source_data_row"].le(500)].copy()
    invalid_base["primary_reason"] = invalid_base["exclusion_reason"].map(exclusion_reason)
    reason_counts = (
        invalid_base["primary_reason"]
        .value_counts()
        .reindex(
            [
                "Missing required answer",
                "Invalid Likert value",
                "Invalid numeric value",
                "Negative numeric value",
                "Invalid category label",
                "Invalid ordinal label",
            ],
            fill_value=0,
        )
        .astype(int)
    )

    zero_budget = int(
        decisions.loc[
            decisions["decision"].eq("Set missing")
            & decisions["field"].eq("weekly_budget_hkd")
        ]["response_id"].nunique()
    )
    q10_retained = int(
        decisions.loc[
            decisions["issue_type"].str.contains("q10_item_count", na=False)
            & decisions["decision"].eq("Keep")
        ]["response_id"].nunique()
    )
    spend_retained = int(
        decisions.loc[
            decisions["issue_type"].str.contains("spend_over_budget", na=False)
            & decisions["decision"].eq("Keep")
        ]["response_id"].nunique()
    )
    duplicate_timestamps = int(
        (
            issues.loc[
                issues["issue_type"].eq("duplicate_timestamp")
                & issues["classification"].eq("injected_defect")
            ]
            .shape[0]
        )
    )
    plausible_extremes = int(
        issues.loc[issues["classification"].eq("review_cue_retain")].shape[0]
    )

    counts = {
        "raw_rows": len(raw),
        "base_cases": 500,
        "duplicate_exports": len(duplicate_exports),
        "unique_cases": len(raw) - len(duplicate_exports),
        "invalid_base_cases": len(invalid_base),
        "analysis_ready": int(len(raw) - len(excluded)),
        "zero_budget_set_missing": zero_budget,
        "q10_retained": q10_retained,
        "spend_over_budget_retained": spend_retained,
        "duplicate_timestamps_retained": duplicate_timestamps,
        "plausible_extremes_retained": plausible_extremes,
        "planted_checks": int(metrics["injected_defect_checks"]),
        "planted_detected": int(metrics["detected_defect_checks"]),
    }
    assert counts["unique_cases"] == 500
    assert counts["invalid_base_cases"] + counts["analysis_ready"] == 500
    assert int(reason_counts.sum()) == counts["invalid_base_cases"]
    return counts, reason_counts.rename_axis("reason").reset_index(name="rows"), invalid_base


def draw_figure(counts: dict[str, int], reasons: pd.DataFrame) -> Image.Image:
    image = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(image)

    draw_text(draw, (90, 56), "STAGE 1  •  DATA CLEANING", size=22, color=TEAL_DARK, bold=True)
    draw_text(
        draw,
        (90, 92),
        "From 500 simulated cases to 461 analysis-ready records",
        size=50,
        color=INK,
        bold=True,
    )
    draw_text(
        draw,
        (92, 158),
        "Controlled data-quality issues were injected, detected and handled with an explicit cleaning policy.",
        size=24,
        color=MUTED,
    )

    rounded_panel(draw, (80, 218, 880, 748), WHITE, radius=28)
    rounded_panel(draw, (920, 218, 1840, 748), WHITE, radius=28)

    draw_text(draw, (120, 250), "Record flow", size=30, color=TEAL_DARK, bold=True)
    draw_text(draw, (960, 250), "Why 39 base cases were excluded", size=30, color=TEAL_DARK, bold=True)

    # Funnel card 1.
    rounded_panel(draw, (120, 306, 830, 410), TEAL_LIGHT, radius=18, outline=None)
    draw_text(draw, (160, 326), f"{counts['raw_rows']}  exported rows", size=34, color=INK, bold=True)
    draw_text(
        draw,
        (160, 374),
        f"{counts['base_cases']} simulated cases + {counts['duplicate_exports']} duplicate exports",
        size=21,
        color=MUTED,
    )

    pill(
        draw,
        (322, 426, 628, 470),
        f"−  {counts['duplicate_exports']} duplicate exports",
        fill=CORAL_LIGHT,
        text_color=CORAL,
        size=21,
    )
    draw.line((475, 410, 475, 426), fill=CORAL, width=3)
    draw.line((475, 470, 475, 486), fill=CORAL, width=3)

    rounded_panel(draw, (120, 486, 830, 590), "#EDF5F7", radius=18, outline=None)
    draw_text(draw, (160, 506), f"{counts['unique_cases']}  unique simulated cases", size=34, color=INK, bold=True)
    draw_text(
        draw,
        (160, 554),
        "Each base case now appears exactly once.",
        size=21,
        color=MUTED,
    )

    pill(
        draw,
        (294, 606, 656, 650),
        f"−  {counts['invalid_base_cases']} structurally invalid cases",
        fill=RED_LIGHT,
        text_color=RED,
        size=21,
    )
    draw.line((475, 590, 475, 606), fill=RED, width=3)
    draw.line((475, 650, 475, 666), fill=RED, width=3)

    rounded_panel(draw, (120, 666, 830, 720), GREEN_LIGHT, radius=18, outline=None)
    draw_text(
        draw,
        (475, 693),
        f"{counts['analysis_ready']}  analysis-ready records",
        size=32,
        color=GREEN,
        bold=True,
        anchor="mm",
    )

    # Exclusion reasons bars.
    max_rows = int(reasons["rows"].max())
    bar_x = 1318
    bar_max = 360
    y_positions = [324, 382, 440, 498, 556, 614]
    colors = [TEAL_DARK, TEAL, "#5CAFAF", "#7EBBAB", CORAL, "#D39A55"]
    for y, (_, row), color in zip(y_positions, reasons.iterrows(), colors):
        label = str(row["reason"])
        value = int(row["rows"])
        width = int(bar_max * value / max_rows)
        draw_text(draw, (960, y), label, size=22, color=INK)
        draw.rounded_rectangle((bar_x, y + 7, bar_x + width, y + 35), radius=12, fill=color)
        draw_text(draw, (bar_x + width + 18, y), str(value), size=24, color=INK, bold=True)
        share = value / counts["invalid_base_cases"]
        draw_text(draw, (bar_x + bar_max + 72, y + 2), f"{share:.0%}", size=20, color=MUTED)

    draw.line((960, 666, 1800, 666), fill=GRID, width=2)
    draw_text(
        draw,
        (960, 686),
        "Structural exclusions only. Q10 mismatches, spend-above-budget cues,",
        size=20,
        color=MUTED,
    )
    draw_text(
        draw,
        (960, 715),
        "duplicate timestamps and plausible extremes were retained and documented.",
        size=20,
        color=MUTED,
    )

    # Retained handling panel.
    rounded_panel(draw, (80, 774, 1840, 982), "#EAF5F7", radius=26, outline=None)
    draw_text(draw, (120, 800), "Cleaning handled without deleting valid records", size=28, color=TEAL_DARK, bold=True)

    chips = [
        (f"{counts['zero_budget_set_missing']} zero budgets", "set missing", TEAL_LIGHT, TEAL_DARK),
        (f"{counts['q10_retained']} Q10 violations", "retained", TEAL_LIGHT, TEAL_DARK),
        (f"{counts['spend_over_budget_retained']} spend > budget", "retained", TEAL_LIGHT, TEAL_DARK),
        (f"{counts['duplicate_timestamps_retained']} duplicate timestamps", "retained", TEAL_LIGHT, TEAL_DARK),
        (f"{counts['plausible_extremes_retained']} plausible extremes", "retained", TEAL_LIGHT, TEAL_DARK),
        (f"{counts['planted_detected']}/{counts['planted_checks']} planted defects", "detected", GREEN_LIGHT, GREEN),
    ]
    x_positions = [120, 690, 1260]
    y_positions_chip = [852, 916]
    for index, (label, action, fill, text_color) in enumerate(chips):
        x = x_positions[index % 3]
        y = y_positions_chip[index // 3]
        rounded_panel(draw, (x, y, x + 520, y + 52), fill, radius=16, outline=None)
        draw_text(draw, (x + 22, y + 14), label, size=20, color=text_color, bold=True)
        draw_text(draw, (x + 492, y + 14), action, size=18, color=MUTED, anchor="ra")

    draw_text(
        draw,
        (90, 1028),
        "Simulation only  •  17 real pilot responses are separate and are not included in these 461 records.",
        size=20,
        color=MUTED,
    )
    return image


def write_breakdown(counts: dict[str, int], reasons: pd.DataFrame, invalid_base: pd.DataFrame) -> None:
    rows = [
        ("flow", "Raw exported rows", counts["raw_rows"], "Starting set"),
        ("flow", "Duplicate exports removed", counts["duplicate_exports"], "Removed"),
        ("flow", "Unique simulated cases", counts["unique_cases"], "After duplicate removal"),
        ("flow", "Structurally invalid base cases removed", counts["invalid_base_cases"], "Removed"),
        ("flow", "Analysis-ready records", counts["analysis_ready"], "Retained"),
    ]
    for row in reasons.itertuples(index=False):
        rows.append(("exclusion_reason", str(row.reason), int(row.rows), "Removed base case"))
    rows.extend(
        [
            ("retained_issue", "Zero budgets set missing", counts["zero_budget_set_missing"], "Rows retained"),
            ("retained_issue", "Q10 item-count mismatches", counts["q10_retained"], "Rows retained"),
            ("retained_issue", "Spend greater than weekly budget", counts["spend_over_budget_retained"], "Rows retained"),
            ("retained_issue", "Duplicate timestamps", counts["duplicate_timestamps_retained"], "Rows retained"),
            ("retained_issue", "Plausible extreme values", counts["plausible_extremes_retained"], "Rows retained"),
            ("quality_check", "Planted defects detected", counts["planted_detected"], f"of {counts['planted_checks']}"),
        ]
    )
    path = DEMO_DIR / "stage1_cleaning_breakdown.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["section", "label", "count", "action"])
        writer.writerows(rows)
    invalid_base[["response_id", "source_data_row", "primary_reason"]].to_csv(
        DEMO_DIR / "invalid_base_cases_by_reason.csv",
        index=False,
        encoding="utf-8-sig",
    )


def write_explanation(counts: dict[str, int], reasons: pd.DataFrame) -> None:
    reason_lines = "\n".join(
        f"| {row.reason} | {int(row.rows)} |" for row in reasons.itertuples(index=False)
    )
    report = f"""# Why Stage 1 retains 461 records

**Synthetic educational demonstration only.**

## Exact accounting

| Step | Rows |
|---|---:|
| Base simulation cases | {counts['base_cases']} |
| Appended duplicate exports | +{counts['duplicate_exports']} |
| Raw exported rows | {counts['raw_rows']} |
| Remove duplicate exports | -{counts['duplicate_exports']} |
| Unique simulation cases | {counts['unique_cases']} |
| Remove structurally invalid cases | -{counts['invalid_base_cases']} |
| Analysis-ready records | {counts['analysis_ready']} |

The 461 is therefore not an unexplained loss of data. It is the result of removing
duplicates and structurally invalid simulation cases under an explicit cleaning policy.

## Reasons for removing the 39 base cases

| Primary structural issue | Cases |
|---|---:|
{reason_lines}

## Issues handled without deleting the record

| Issue | Handling | Count |
|---|---|---:|
| Zero weekly budget | Set to missing; record retained | {counts['zero_budget_set_missing']} |
| Q10 item-count mismatch | Flagged and retained | {counts['q10_retained']} |
| Spend greater than weekly budget | Flagged and retained | {counts['spend_over_budget_retained']} |
| Duplicate timestamp | Flagged and retained | {counts['duplicate_timestamps_retained']} |
| Plausible extreme value | Retained and documented | {counts['plausible_extremes_retained']} |

## Cleaning benchmark

- Planted defect checks: **{counts['planted_checks']}**
- Correctly detected: **{counts['planted_detected']}**
- Detection recall: **100.0%**

## Presentation wording

Use:

> We generated 500 simulation cases and deliberately injected data-quality issues for the
> cleaning demonstration. After removing 18 duplicate exports and 39 structurally invalid
> cases, 461 records remained for analysis.

Do not use:

> We collected 518 student responses.

That would be false. The data are simulated.
"""
    (DEMO_DIR / "stage1_cleaning_explanation.md").write_text(report, encoding="utf-8")


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Synthetic raw data not found: {RAW_PATH}")
    if not (DEMO_DIR / "excluded_records.csv").exists():
        raise FileNotFoundError("Run the Stage 1 synthetic cleaning benchmark first.")
    counts, reasons, invalid_base = load_counts()
    image = draw_figure(counts, reasons)
    image.save(DEMO_DIR / "stage1_cleaning_flow.png", quality=95)
    write_breakdown(counts, reasons, invalid_base)
    write_explanation(counts, reasons)
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    print(f"Slide graphic: {DEMO_DIR / 'stage1_cleaning_flow.png'}")
    print(f"Breakdown CSV: {DEMO_DIR / 'stage1_cleaning_breakdown.csv'}")
    print(f"Explanation: {DEMO_DIR / 'stage1_cleaning_explanation.md'}")


if __name__ == "__main__":
    main()
