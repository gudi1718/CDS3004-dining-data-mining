"""Render selected original Codex conversation exchanges as submission screenshots."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from manual_thread_data import DFDC_EVENTS, DFDC_THREAD_ID


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STAGE7 = PROJECT_ROOT / "stages" / "stage_07_final_report_submission"
TRAJECTORY_DIR = STAGE7 / "outputs" / "agent_trajectories"
OUTPUT_DIR = TRAJECTORY_DIR / "screenshots"

WIDTH = 1536
MARGIN_X = 86
HEADER_HEIGHT = 210
FOOTER_HEIGHT = 78
BODY_FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 27)
BOLD_FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 28)
SMALL_FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
SMALL_BOLD = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 20)
TINY_FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 17)
TITLE_FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 39)

NAVY = "#17324D"
TEAL = "#0E6F6A"
LIGHT_BLUE = "#EAF3FB"
LIGHT_TEAL = "#E8F4F2"
LIGHT_GREY = "#F4F6F8"
BORDER = "#D7DEE5"
TEXT = "#24313A"
MUTED = "#607080"
WHITE = "#FFFFFF"


@dataclass
class Event:
    role: str
    timestamp: str
    content: str


@dataclass
class ScreenshotSpec:
    filename: str
    trajectory: str
    thread_id: str
    thread_title: str
    user_match: str
    assistant_matches: list[str]
    caption: str


SPECS = [
    ScreenshotSpec(
        filename="01_data_mining_1_scope_correction.png",
        trajectory="01_data_mining_foundation.md",
        thread_id="01a1de85-748b-73b3-a2f9-1e3febd31ea7",
        thread_title="data mining 1",
        user_match="You did the cleaning for me? Don't do it",
        assistant_matches=[
            "You’re right — I overstepped",
            "Yes — that was my mistake.",
        ],
        caption="The user corrected an overstep; the agent stopped changing the analysis and preserved the raw data.",
    ),
    ScreenshotSpec(
        filename="02_data_mining_1_500_vs_17_records.png",
        trajectory="01_data_mining_foundation.md",
        thread_id="01a1de85-748b-73b3-a2f9-1e3febd31ea7",
        thread_title="data mining 1",
        user_match="Why 500+ 17= 518?",
        assistant_matches=["**500 + 17 唔係 518，而係 517。**"],
        caption="Agent corrected the user's arithmetic and separated 17 real pilot responses from the synthetic dataset.",
    ),
    ScreenshotSpec(
        filename="03_data_mining_2_label_and_leakage.png",
        trajectory="02_preprocessing_similarity.md",
        thread_id="01a1deec-5c99-7682-be35-6b37ef7beea9",
        thread_title="data mining 2",
        user_match="我有一個問題，他每一個raw沒有label",
        assistant_matches=[
            "**Raw file 不是「沒有 label」",
        ],
        caption="Agent explained how Q5 becomes the classification target and why venue-derived fields cause leakage.",
    ),
    ScreenshotSpec(
        filename="04_data_mining_3_2_elbow_method.png",
        trajectory="03b_data_mining_3_2.md",
        thread_id="01a1dfdc-1db1-72e1-96f1-bc3e5e3561fd",
        thread_title="data mining 3 (2)",
        user_match="elbow method?",
        assistant_matches=["**有做 elbow method"],
        caption="Agent explained elbow selection together with silhouette, stability, and cross-method agreement.",
    ),
    ScreenshotSpec(
        filename="05_clustering_four_page_plan.png",
        trajectory="04_clustering_continuation.md",
        thread_id="01a1dfe0-15f2-7a91-af98-28f0126b147e",
        thread_title="data mining 3 - Clustering continuation",
        user_match="我想Clustering有四頁",
        assistant_matches=[
            "四頁方向係對嘅",
            "四頁內容我會用同一個主線",
            "PPTX 內嘅三張 scatter plot",
        ],
        caption="The user specified a four-page structure; the agent implemented it and verified the editable presentation.",
    ),
    ScreenshotSpec(
        filename="06_colab_workflow_request.png",
        trajectory="04_clustering_continuation.md",
        thread_id="01a1dfe0-15f2-7a91-af98-28f0126b147e",
        thread_title="data mining 3 - Clustering continuation",
        user_match="我想製作一個colab",
        assistant_matches=[
            "我會先盤點現有 stage",
            "目前 Stage 5 仍然只有骨架",
        ],
        caption="The user requested an end-to-end Colab demonstration; the agent audited the stages and identified missing work.",
    ),
]


def parse_events(path: Path) -> tuple[str, list[Event]]:
    text = path.read_text(encoding="utf-8")
    thread_id_match = re.search(r"- Thread ID: `([^`]+)`", text)
    thread_id = thread_id_match.group(1) if thread_id_match else ""
    pattern = re.compile(
        r"^### (User|Assistant|Tool action) - ([^\n]+)\n\n(.*?)(?=^### (?:User|Assistant|Tool action) - |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    events = [Event(match.group(1), match.group(2), match.group(3).strip()) for match in pattern.finditer(text)]
    if not events and thread_id == DFDC_THREAD_ID:
        events = [Event(item["role"], item["timestamp"], item["content"]) for item in DFDC_EVENTS]
    return thread_id, events


def find_user_index(events: list[Event], needle: str) -> int:
    for index, event in enumerate(events):
        if event.role == "User" and needle in event.content:
            return index
    raise ValueError(f"User message not found: {needle}")


def find_assistant_event(events: list[Event], needle: str, start: int) -> int:
    for index in range(start, len(events)):
        event = events[index]
        if event.role == "Assistant" and needle in event.content:
            return index
    raise ValueError(f"Assistant message not found: {needle}")


def clean_markdown(text: str) -> str:
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("—", "-")
        .replace("–", "-")
        .replace("…", "...")
    )
    text = re.sub(r":codex-[^\n]+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("```"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines():
        if not paragraph:
            lines.append("")
            continue
        current = ""
        tokens = re.split(r"(\s+)", paragraph)
        for token in tokens:
            if not token:
                continue
            if not token.isspace() and draw.textlength(token, font=font) > max_width:
                for char in token:
                    trial = current + char
                    if draw.textlength(trial, font=font) <= max_width:
                        current = trial
                    else:
                        if current:
                            lines.append(current.rstrip())
                        current = char
                continue
            trial = current + token
            if draw.textlength(trial, font=font) <= max_width:
                current = trial
                continue
            if current:
                lines.append(current.rstrip())
            current = "" if token.isspace() else token
        if current:
            lines.append(current.rstrip())
    return lines


def event_bubble_height(draw: ImageDraw.ImageDraw, event: Event, max_width: int) -> tuple[int, list[str]]:
    body = clean_markdown(event.content)
    if event.role == "Assistant" and len(body) > 4800:
        body = body[:4800].rstrip() + "\n\n[Excerpt ends here; full history is in the submitted trajectory file.]"
    lines = wrap_text(draw, body, BODY_FONT, max_width - 48)
    height = 68 + max(1, len(lines)) * 40 + 28
    return max(height, 150), lines


def rounded(draw: ImageDraw.ImageDraw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def render_spec(spec: ScreenshotSpec, index: int) -> Path:
    thread_id, events = parse_events(TRAJECTORY_DIR / spec.trajectory)
    if thread_id != spec.thread_id:
        raise ValueError(f"Thread ID mismatch for {spec.trajectory}: {thread_id}")
    user_index = find_user_index(events, spec.user_match)
    user_event = events[user_index]

    assistant_events = []
    for needle in spec.assistant_matches:
        event_index = find_assistant_event(events, needle, user_index + 1)
        assistant_events.append(events[event_index])

    next_user_index = next(
        (idx for idx in range(user_index + 1, len(events)) if events[idx].role == "User"),
        len(events),
    )
    tool_count = sum(1 for event in events[user_index + 1 : next_user_index] if event.role == "Tool action")

    scratch = Image.new("RGB", (WIDTH, 200), WHITE)
    scratch_draw = ImageDraw.Draw(scratch)
    user_height, user_lines = event_bubble_height(scratch_draw, user_event, 930)
    assistant_heights = []
    assistant_lines = []
    for event in assistant_events:
        height, lines = event_bubble_height(scratch_draw, event, 1250)
        assistant_heights.append(height)
        assistant_lines.append(lines)

    gap = 34
    activity_height = 84 if tool_count else 0
    content_height = (
        user_height
        + sum(assistant_heights)
        + gap * (len(assistant_heights) + 2)
        + activity_height
    )
    total_height = HEADER_HEIGHT + 70 + content_height + FOOTER_HEIGHT
    image = Image.new("RGB", (WIDTH, total_height), "#F7F9FB")
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, WIDTH, HEADER_HEIGHT), fill=NAVY)
    draw.rectangle((0, HEADER_HEIGHT, WIDTH, HEADER_HEIGHT + 8), fill=TEAL)
    draw.text((MARGIN_X, 30), "CODEX AGENT-USE EVIDENCE", font=SMALL_BOLD, fill="#9FD4CF")
    draw.text((MARGIN_X, 66), spec.thread_title, font=TITLE_FONT, fill=WHITE)
    draw.text(
        (MARGIN_X, 126),
        f"Thread ID: {spec.thread_id}",
        font=SMALL_FONT,
        fill="#DCE8F2",
    )
    draw.text(
        (MARGIN_X, 162),
        f"Original conversation: {user_event.timestamp}  |  Submission export: 6 December 2026",
        font=TINY_FONT,
        fill="#B8CAD9",
    )
    draw.text((WIDTH - MARGIN_X - 170, 42), f"EVIDENCE {index:02d}", font=SMALL_BOLD, fill="#9FD4CF")

    y = HEADER_HEIGHT + 46
    user_x = WIDTH - MARGIN_X - 930
    rounded(draw, (user_x, y, WIDTH - MARGIN_X, y + user_height), 24, LIGHT_BLUE, "#B9D4ED", 2)
    draw.ellipse((user_x + 22, y + 22, user_x + 58, y + 58), fill="#2B6CB0")
    draw.text((user_x + 33, y + 27), "U", font=SMALL_BOLD, fill=WHITE)
    draw.text((user_x + 72, y + 23), "USER", font=SMALL_BOLD, fill="#2B6CB0")
    text_y = y + 68
    for line in user_lines:
        draw.text((user_x + 24, text_y), line, font=BODY_FONT, fill=TEXT)
        text_y += 40
    y += user_height + gap

    if tool_count:
        activity_text = f"Agent activity in this turn: {tool_count} tool actions executed"
        rounded(draw, (MARGIN_X, y, MARGIN_X + 590, y + 48), 24, LIGHT_GREY, BORDER, 1)
        draw.ellipse((MARGIN_X + 16, y + 12, MARGIN_X + 40, y + 36), fill=TEAL)
        draw.text((MARGIN_X + 52, y + 11), activity_text, font=SMALL_FONT, fill=MUTED)
        y += activity_height

    for event, height, lines in zip(assistant_events, assistant_heights, assistant_lines):
        x1, x2 = MARGIN_X, WIDTH - MARGIN_X
        draw.rounded_rectangle((x1 + 4, y + 5, x2 + 4, y + height + 5), radius=26, fill="#E8ECEF")
        rounded(draw, (x1, y, x2, y + height), 26, WHITE, BORDER, 2)
        draw.ellipse((x1 + 22, y + 22, x1 + 58, y + 58), fill=TEAL)
        draw.text((x1 + 30, y + 27), "C", font=SMALL_BOLD, fill=WHITE)
        draw.text((x1 + 72, y + 23), "CODEX", font=SMALL_BOLD, fill=TEAL)
        text_y = y + 68
        for line in lines:
            draw.text((x1 + 24, text_y), line, font=BODY_FONT, fill=TEXT)
            text_y += 40
        y += height + gap

    footer_y = total_height - FOOTER_HEIGHT
    draw.line((MARGIN_X, footer_y, WIDTH - MARGIN_X, footer_y), fill=BORDER, width=2)
    draw.text(
        (MARGIN_X, footer_y + 20),
        "Exported from the original local Codex conversation record. Hidden reasoning and raw tool output are excluded.",
        font=TINY_FONT,
        fill=MUTED,
    )
    draw.text((WIDTH - MARGIN_X - 76, footer_y + 20), f"{index:02d}", font=SMALL_BOLD, fill=MUTED)
    output_path = OUTPUT_DIR / spec.filename
    image.save(output_path, optimize=True)
    return output_path


def make_contact_sheet(paths: list[Path]) -> Path:
    thumb_width = 700
    margin = 30
    label_height = 50
    images = [Image.open(path).convert("RGB") for path in paths]
    thumbs = []
    for image in images:
        height = round(image.height * thumb_width / image.width)
        thumbs.append(image.resize((thumb_width, height), Image.Resampling.LANCZOS))
    columns = 2
    rows = (len(thumbs) + columns - 1) // columns
    cell_height = max(image.height for image in thumbs) + label_height
    sheet = Image.new(
        "RGB",
        (columns * (thumb_width + margin) + margin, rows * (cell_height + margin) + margin),
        "#E5EBF0",
    )
    draw = ImageDraw.Draw(sheet)
    for index, (path, thumb) in enumerate(zip(paths, thumbs), start=1):
        row = (index - 1) // columns
        col = (index - 1) % columns
        x = margin + col * (thumb_width + margin)
        y = margin + row * (cell_height + margin)
        draw.text((x, y + 6), f"{index:02d}  {path.stem}", font=SMALL_BOLD, fill=NAVY)
        sheet.paste(thumb, (x, y + label_height))
    output = OUTPUT_DIR / "00_contact_sheet.png"
    sheet.save(output, optimize=True)
    return output


def make_index(paths: list[Path], contact_sheet: Path) -> None:
    rows = [
        "# Agent-use conversation screenshots",
        "",
        "These PNG images contain selected original exchanges from the submitted Codex threads.",
        "They retain the user prompts, agent responses, thread ID, and original message timestamp.",
        "Hidden reasoning, developer instructions, and raw tool outputs are excluded.",
        "",
        f"![Contact sheet]({contact_sheet.name})",
        "",
        "| Screenshot | Thread ID | Purpose |",
        "|---|---|---|",
    ]
    for spec, path in zip(SPECS, paths):
        rows.append(f"| [{path.name}]({path.name}) | `{spec.thread_id}` | {spec.caption} |")
    rows.extend(
        [
            "",
            "## Source threads",
            "",
            "- [data mining 1](codex://threads/01a1de85-748b-73b3-a2f9-1e3febd31ea7)",
            "- [data mining 2](codex://threads/01a1deec-5c99-7682-be35-6b37ef7beea9)",
            "- [data mining 3 (2)](codex://threads/01a1dfdc-1db1-72e1-96f1-bc3e5e3561fd)",
            "- [data mining 3 - Clustering continuation](codex://threads/01a1dfe0-15f2-7a91-af98-28f0126b147e)",
            "",
        ]
    )
    (OUTPUT_DIR / "README.md").write_text("\n".join(rows), encoding="utf-8")


def make_manifest(paths: list[Path]) -> None:
    entries = {
        path.name: {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in paths
    }
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps({"screenshots": entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in OUTPUT_DIR.glob("*"):
        if old_file.is_file():
            old_file.unlink()
    paths = [render_spec(spec, index) for index, spec in enumerate(SPECS, start=1)]
    contact = make_contact_sheet(paths)
    make_index(paths, contact)
    make_manifest([contact, *paths])
    for path in [contact, *paths]:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
