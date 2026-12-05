"""Create the Stage 2 overview chart from the saved similarity outputs."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

STAGE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = STAGE_ROOT / "outputs" / "pilot_seeded_demo"
FONT_PATH = Path(r"C:/Windows/Fonts/arial.ttf")
FONT_BOLD_PATH = Path(r"C:/Windows/Fonts/arialbd.ttf")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD_PATH if bold else FONT_PATH
    return ImageFont.truetype(str(path), size=size)


def centered_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fnt: ImageFont.FreeTypeFont, fill: str) -> None:
    box = draw.textbbox((0, 0), text, font=fnt)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1]), text, font=fnt, fill=fill)


def draw_bar_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    labels: list[str],
    values: list[float],
    colors: list[str],
    value_format: str,
) -> None:
    x0, y0, x1, y1 = box
    draw.text((x0, y0), title, font=font(25, True), fill="#17324d")
    chart_top = y0 + 65
    chart_bottom = y1 - 65
    max_value = max(values) * 1.18 if max(values) > 0 else 1.0
    baseline = chart_bottom
    draw.line((x0 + 18, baseline, x1 - 18, baseline), fill="#9eb1c1", width=2)
    count = len(values)
    usable = (x1 - x0) - 50
    slot = usable / count
    width = min(92, int(slot * 0.58))
    for index, (label, value, color) in enumerate(zip(labels, values, colors)):
        cx = x0 + 25 + slot * (index + 0.5)
        height = int((value / max_value) * (chart_bottom - chart_top - 15))
        left = int(cx - width / 2)
        right = int(cx + width / 2)
        top = baseline - height
        draw.rounded_rectangle((left, top, right, baseline), radius=10, fill=color)
        shown = value_format.format(value)
        centered_text(draw, (int(cx), top - 34), shown, font(23, True), "#17324d")
        centered_text(draw, (int(cx), baseline + 14), label, font(20), "#334e68")


def main() -> None:
    metrics = pd.read_csv(OUTPUT_DIR / "label_separation_metrics.csv").set_index("weighting")
    summary = json.loads((OUTPUT_DIR / "worked_pair_summary.json").read_text(encoding="utf-8"))
    matrices = np.load(OUTPUT_DIR / "gower_distance_matrices.npz", allow_pickle=False)
    distance = matrices["primary"]
    pairwise = distance[np.triu_indices_from(distance, k=1)]

    scale = 2
    width, height = 1800, 920
    image = Image.new("RGB", (width * scale, height * scale), "#f7f3ec")
    draw = ImageDraw.Draw(image)
    teal = "#1f7a7a"
    navy = "#17324d"
    muted = "#64748b"

    draw.rounded_rectangle((55 * scale, 45 * scale, (width - 55) * scale, (height - 45) * scale), radius=28 * scale, fill="#fffdf9", outline="#d5dfe6", width=2 * scale)
    draw.text((90 * scale, 80 * scale), "Section 2 | Similarity and Distance", font=font(46, True), fill=teal)
    draw.text((92 * scale, 147 * scale), "Design-weighted Gower profiles with sensitivity checks", font=font(25), fill=navy)
    draw.rounded_rectangle((90 * scale, 200 * scale, 580 * scale, 248 * scale), radius=24 * scale, fill="#e5f1f1")
    draw.text((115 * scale, 211 * scale), "SYNTHETIC DEMONSTRATION ONLY", font=font(21, True), fill=teal)

    # Distance histogram.
    panel1 = (90 * scale, 300 * scale, 620 * scale, 720 * scale)
    x0, y0, x1, y1 = panel1
    draw.text((x0, y0), "Pairwise Gower distances", font=font(25, True), fill=navy)
    hist, edges = np.histogram(pairwise, bins=24, range=(0.0, float(np.ceil(pairwise.max() * 20) / 20)))
    chart_top, chart_bottom = y0 + 70 * scale, y1 - 55 * scale
    chart_left, chart_right = x0 + 25 * scale, x1 - 20 * scale
    draw.line((chart_left, chart_bottom, chart_right, chart_bottom), fill="#9eb1c1", width=2 * scale)
    max_count = max(int(hist.max()), 1)
    bar_gap = 3 * scale
    bar_width = max(3, int((chart_right - chart_left - bar_gap * (len(hist) - 1)) / len(hist)))
    for index, count in enumerate(hist):
        bx = chart_left + index * (bar_width + bar_gap)
        bh = int(count / max_count * (chart_bottom - chart_top))
        draw.rectangle((bx, chart_bottom - bh, bx + bar_width, chart_bottom), fill="#2f80c7")
    draw.text((chart_left, chart_bottom + 12 * scale), "0", font=font(16), fill=muted)
    draw.text((chart_right - 20 * scale, chart_bottom + 12 * scale), f"{edges[-1]:.2f}", font=font(16), fill=muted)
    draw.text((x0, y1 - 35 * scale), f"Median {np.median(pairwise):.3f} | Max {pairwise.max():.3f}", font=font(18), fill=muted)

    # Rate panel.
    primary = metrics.loc["primary"]
    k = 10
    draw_bar_panel(
        draw,
        (680 * scale, 300 * scale, 1170 * scale, 720 * scale),
        "Neighbour label agreement",
        ["Nearest", f"{k}-NN", "Random"],
        [
            float(primary["nearest_neighbor_same_group_rate"]),
            float(primary[f"knn{k}_same_group_rate"]),
            float(primary["random_same_group_probability"]),
        ],
        ["#1f9d8a", "#2f80c7", "#9aa7b4"],
        "{:.1%}",
    )

    # Worked pair scale panel.
    raw_distance = float(summary["raw_euclidean_numeric_distance"])
    standardized_distance = float(summary["standardized_euclidean_numeric_distance"])
    draw_bar_panel(
        draw,
        (1230 * scale, 300 * scale, 1710 * scale, 720 * scale),
        "Worked pair scale check",
        ["Raw", "Standardized"],
        [raw_distance, standardized_distance],
        ["#e59a3a", "#7d5fb2"],
        "{:.2f}",
    )
    pair_id = f"{summary['query_response_id']} vs {summary['nearest_neighbor_response_id']}"
    draw.text((1248 * scale, 686 * scale), pair_id, font=font(17, True), fill=navy)
    draw.text((1248 * scale, 708 * scale), f"Gower distance {summary['gower_distance']:.4f}", font=font(17), fill=muted)

    draw.line((90 * scale, 790 * scale, 1710 * scale, 790 * scale), fill="#d5dfe6", width=2 * scale)
    draw.text(
        (90 * scale, 820 * scale),
        "Distances exclude venue labels, satisfaction, spend, comments, and identifiers. Labels are used only after distance calculation.",
        font=font(19),
        fill=muted,
    )
    draw.text(
        (90 * scale, 854 * scale),
        "Interpretation: synthetic profiles cluster strongly by venue group; this is a property of the simulation, not empirical student evidence.",
        font=font(19, True),
        fill=navy,
    )

    output = OUTPUT_DIR / "stage2_similarity_overview.png"
    image.resize((width, height), Image.Resampling.LANCZOS).save(output)
    print(output)


if __name__ == "__main__":
    main()
