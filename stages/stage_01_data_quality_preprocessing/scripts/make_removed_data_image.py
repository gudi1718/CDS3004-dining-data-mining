"""Create a presentation image of removed versus repaired versus retained data."""

from __future__ import annotations

from pathlib import Path
import argparse
import math

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEMO = STAGE_ROOT / "outputs" / "synthetic_demo"
RAW = PROJECT_ROOT / "data" / "synthetic" / "education_demo_500" / "SYNTHETIC_500_messy_raw.csv"

FONT_REG = Path(r"C:\Windows\Fonts\segoeui.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\segoeuib.ttf")
CANVAS = (1920, 1080)
BG = "#F5F9FA"
INK = "#173B46"
MUTED = "#5D7580"
TEAL = "#438FA3"
TEAL_DARK = "#2C7182"
TEAL_PALE = "#DDEEF2"
RED = "#B8564D"
RED_PALE = "#F7E3DF"
AMBER = "#A97825"
AMBER_PALE = "#F9EEDC"
GREEN = "#347E66"
GREEN_PALE = "#DDEFE7"
WHITE = "#FFFFFF"
BORDER = "#D6E3E7"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REG
    if not path.exists():
        raise FileNotFoundError(path)
    return ImageFont.truetype(str(path), size)


def text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    value: str,
    *,
    size: int,
    color: str = INK,
    bold: bool = False,
    anchor: str | None = None,
) -> None:
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str,
    *,
    radius: int = 22,
    outline: str = BORDER,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def truncate(draw: ImageDraw.ImageDraw, value: str, width: int, size: int) -> str:
    value = str(value).replace("\n", " ").strip()
    if not value:
        return "—"
    f = font(size)
    if draw.textlength(value, font=f) <= width:
        return value
    suffix = "…"
    while value and draw.textlength(value + suffix, font=f) > width:
        value = value[:-1]
    return value + suffix


def issue_label(value: str) -> str:
    if "negative_numeric" in value:
        return "Negative numeric value"
    value = value.split(";")[0].strip()
    labels = {
        "missing_required": "Missing required answer",
        "invalid_likert": "Invalid Likert value",
        "invalid_numeric": "Invalid numeric value",
        "negative_numeric": "Negative numeric value",
        "invalid_category": "Invalid category label",
        "invalid_ordinal": "Invalid ordinal label",
        "duplicate_answers": "Duplicate export",
    }
    return labels.get(value, value.replace("_", " ").title())


def main() -> None:
    global DEMO, RAW
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=DEMO)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    DEMO = args.demo
    RAW = args.raw

    raw = pd.read_csv(RAW, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    decisions = pd.read_csv(DEMO / "cleaning_decisions_applied.csv", encoding="utf-8-sig")
    excluded = pd.read_csv(DEMO / "excluded_records.csv", encoding="utf-8-sig")

    invalid_base = decisions.loc[
        decisions["decision"].eq("Exclude")
        & decisions["source_data_row"].le(500)
    ].copy()
    invalid_base = invalid_base.drop_duplicates(subset=["response_id"])
    invalid_base["issue_label"] = invalid_base["issue_type"].map(issue_label)
    invalid_base["field_label"] = invalid_base["field"].str.replace("_", " ", regex=False)
    invalid_base["value_label"] = invalid_base["current_value"].fillna("blank").replace("", "blank")
    invalid_base = invalid_base.sort_values("source_data_row").reset_index(drop=True)

    duplicate_exports = decisions.loc[
        decisions["decision"].eq("Exclude")
        & decisions["source_data_row"].gt(500)
    ].drop_duplicates(subset=["response_id"])
    duplicate_count = len(duplicate_exports)

    set_missing = decisions.loc[decisions["decision"].eq("Set missing")]
    retained = decisions.loc[decisions["decision"].eq("Keep")]
    q10_retained = retained.loc[retained["issue_type"].str.contains("q10_item_count", na=False)]
    spend_retained = retained.loc[retained["issue_type"].str.contains("spend_over_budget", na=False)]
    timestamp_retained = retained.loc[retained["issue_type"].str.contains("duplicate_timestamp", na=False)]

    image = Image.new("RGB", CANVAS, BG)
    draw = ImageDraw.Draw(image)

    # Header.
    text(draw, (78, 48), "STAGE 1  •  SYNTHETIC DATA CLEANING AUDIT", size=21, color=TEAL_DARK, bold=True)
    text(draw, (78, 82), "What was wrong with the simulated data?", size=48, color=INK, bold=True)
    text(
        draw,
        (80, 144),
        "500 simulated cases only. The 17 real pilot responses are separate and are not included in these counts.",
        size=23,
        color=MUTED,
    )

    # Summary counters.
    cards = [
        (78, 200, 390, 306, "500", "base simulation cases", TEAL_PALE, TEAL_DARK),
        (410, 200, 722, 306, f"{duplicate_count}", "duplicate exports added for testing", AMBER_PALE, AMBER),
        (742, 200, 1054, 306, f"{len(invalid_base)}", "invalid base cases removed", RED_PALE, RED),
        (1074, 200, 1386, 306, "461", "analysis-ready records", GREEN_PALE, GREEN),
        (1406, 200, 1842, 306, "95 / 95", "planted defects detected", GREEN_PALE, GREEN),
    ]
    for x1, y1, x2, y2, value, label, fill, color in cards:
        panel(draw, (x1, y1, x2, y2), fill, outline=None, radius=20)
        text(draw, (x1 + 26, y1 + 20), value, size=40, color=color, bold=True)
        text(draw, (x1 + 26, y1 + 72), label, size=18, color=MUTED)

    # Left: exact removed cases.
    left = (78, 332, 1207, 1004)
    panel(draw, left, WHITE)
    text(draw, (108, 356), "Cases removed from the analysis dataset", size=29, color=RED, bold=True)
    text(
        draw,
        (108, 395),
        "Every excluded base case is listed with its specific structural problem.",
        size=19,
        color=MUTED,
    )

    # Two-column audit: every excluded base case remains visible.
    column_x = [108, 650]
    column_width = 525
    header_y = 432
    for x in column_x:
        draw.rounded_rectangle(
            (x - 10, header_y, x + column_width, header_y + 42),
            radius=11,
            fill=TEAL_PALE,
            outline=None,
        )
        text(draw, (x, header_y + 7), "Case", size=16, color=TEAL_DARK, bold=True)
        text(draw, (x + 62, header_y + 7), "Removal reason", size=16, color=TEAL_DARK, bold=True)
        text(draw, (x + 286, header_y + 7), "Field / invalid value", size=16, color=TEAL_DARK, bold=True)

    rows_per_column = math.ceil(len(invalid_base) / 2)
    row_height = 24
    row_start = 482
    for position, row in invalid_base.iterrows():
        column = 0 if position < rows_per_column else 1
        local_row = position if column == 0 else position - rows_per_column
        x = column_x[column]
        y = row_start + local_row * row_height
        if local_row % 2 == 0:
            draw.rectangle((x - 10, y - 3, x + column_width, y + row_height - 3), fill="#F8FBFC")
        text(draw, (x, y), str(row["response_id"]), size=15, color=INK, bold=True)
        text(draw, (x + 62, y), truncate(draw, row["issue_label"], 214, 15), size=15, color=INK)
        detail = f"{row['field_label']}: {row['value_label']}"
        text(draw, (x + 286, y), truncate(draw, detail, 231, 15), size=15, color=RED)

    bottom_y = row_start + rows_per_column * row_height + 5
    text(
        draw,
        (108, bottom_y),
        f"Also removed: {duplicate_count} appended duplicate exports (rows 501–518).",
        size=17,
        color=MUTED,
    )


    # Right: repaired issues.
    right_x1, right_x2 = 1233, 1842
    panel(draw, (right_x1, 332, right_x2, 620), WHITE)
    text(draw, (1263, 356), "Values repaired, not rows deleted", size=28, color=GREEN, bold=True)
    text(
        draw,
        (1263, 396),
        "Zero weekly budget → missing",
        size=21,
        color=INK,
        bold=True,
    )
    text(
        draw,
        (1263, 429),
        f"{len(set_missing)} cases retained. The record stays;",
        size=18,
        color=MUTED,
    )
    text(
        draw,
        (1263, 455),
        "the invalid HK$0 value becomes missing.",
        size=18,
        color=MUTED,
    )
    panel(draw, (1263, 492, 1812, 584), GREEN_PALE, outline=None, radius=16)
    text(draw, (1288, 509), "Why not delete these rows?", size=18, color=GREEN, bold=True)
    text(
        draw,
        (1288, 540),
        "All other answers remain usable. Deleting them",
        size=17,
        color=INK,
    )
    text(
        draw,
        (1288, 563),
        "would discard valid evidence and shrink the sample.",
        size=17,
        color=INK,
    )

    # Right: retained issues.
    panel(draw, (right_x1, 646, right_x2, 1004), WHITE)
    text(draw, (1263, 670), "Flagged but retained", size=28, color=AMBER, bold=True)
    text(
        draw,
        (1263, 709),
        "These are review cues, not automatic deletion rules.",
        size=18,
        color=MUTED,
    )

    retained_rows = [
        (f"{q10_retained['response_id'].nunique()}", "Q10 selections outside 2–4", "Kept"),
        (f"{len(spend_retained)}", "Spend greater than weekly budget", "Kept"),
        (f"{len(timestamp_retained) // 2}", "Duplicate timestamp pairs", "Kept"),
        ("14", "Plausible high-value outliers", "Kept"),
    ]
    for index, (count, label, action) in enumerate(retained_rows):
        y = 746 + index * 54
        draw.rounded_rectangle(
            (1263, y, 1812, y + 45),
            radius=12,
            fill=AMBER_PALE if index % 2 == 0 else "#FCF8F0",
            outline=None,
        )
        text(draw, (1281, y + 10), count, size=20, color=AMBER, bold=True)
        text(draw, (1325, y + 11), label, size=18, color=INK)
        text(draw, (1793, y + 12), action, size=15, color=MUTED, anchor="ra")

    text(
        draw,
        (1263, 949),
        "Removal is the last resort: only structurally unusable records",
        size=17,
        color=MUTED,
    )
    text(
        draw,
        (1263, 972),
        "were excluded from the 461-record analysis set.",
        size=17,
        color=MUTED,
    )

    text(
        draw,
        (78, 1042),
        "Synthetic data for educational method demonstration  •  Not observed student responses  •  Real pilot data are separate.",
        size=17,
        color=MUTED,
    )
    output = args.output or (DEMO / "stage1_removed_data_by_reason.png")
    image.save(output, quality=95)

    audit = decisions.loc[
        decisions["decision"].eq("Exclude"),
        ["response_id", "source_data_row", "field", "issue_type", "current_value", "decision"],
    ].copy()
    audit.to_csv(DEMO / "stage1_excluded_value_audit.csv", index=False, encoding="utf-8-sig")
    print(output)


if __name__ == "__main__":
    main()
