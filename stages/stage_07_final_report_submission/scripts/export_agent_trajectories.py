"""Export project-related Codex sessions as submission-safe markdown trajectories.

Only user-visible messages and compact tool-action summaries are retained. Developer
instructions, model reasoning, and raw tool outputs are intentionally excluded.
"""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import zstandard

from manual_thread_data import DFDC_EVENTS, DFDC_THREAD_ID


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "stages" / "stage_07_final_report_submission" / "outputs" / "agent_trajectories"
SESSIONS_ROOT = Path(os.environ.get("USERPROFILE", Path.home())) / ".codex" / "sessions"

THREADS = [
    {
        "id": "01a1de85-748b-73b3-a2f9-1e3febd31ea7",
        "slug": "01_data_mining_foundation",
        "title": "Data-mining foundation",
        "scope": "Problem framing, data audit, synthetic workflow, early analysis",
    },
    {
        "id": "01a1deec-5c99-7682-be35-6b37ef7beea9",
        "slug": "02_preprocessing_similarity",
        "title": "Preprocessing and similarity",
        "scope": "Cleaning decisions, similarity, distance, and early modelling",
    },
    {
        "id": "01a1df66-af66-71c0-b506-fad28b7703bf",
        "slug": "03_classification_clustering",
        "title": "Classification and clustering",
        "scope": "Model construction, evaluation, clustering, and interpretation",
    },
    {
        "id": "01a1dfdc-1db1-72e1-96f1-bc3e5e3561fd",
        "slug": "03b_data_mining_3_2",
        "title": "Data mining 3 (2)",
        "scope": "Clustering evaluation, elbow method, and PCA scatter figures",
    },
    {
        "id": "01a1dfe0-15f2-7a91-af98-28f0126b147e",
        "slug": "04_clustering_continuation",
        "title": "Clustering continuation",
        "scope": "Clustering refinement, comparison, profiles, and review figures",
    },
    {
        "id": "01a1e51d-4598-7fc3-bc12-e4447a748276",
        "slug": "05_presentation_preparation",
        "title": "Presentation preparation",
        "scope": "Presentation assembly, slide content, and visual review",
    },
    {
        "id": "01a1ed67-f272-7530-9515-030690ae7d8f",
        "slug": "06_stage5_association",
        "title": "Association-rule analysis",
        "scope": "Apriori implementation, transaction views, thresholds, and outputs",
    },
    {
        "id": "01a1f403-2e4a-7db0-ac0b-7b17f2fd5f4f",
        "slug": "07_stage5_q10",
        "title": "Q10 association and reporting",
        "scope": "Food/drink itemsets, incremental lift, sensitivity, and report figures",
    },
    {
        "id": "01a1f428-c543-7290-b633-47ca73ef3334",
        "slug": "08_presentation_completion",
        "title": "Presentation completion",
        "scope": "Final visual checks and presentation completion",
    },
    {
        "id": "01a2451a-94bd-7f90-b786-893d946f61b5",
        "slug": "09_submission_packaging",
        "title": "Submission packaging",
        "scope": "Final report generation, ZIP assembly, and submission checks",
    },
]


def redact(text: str) -> str:
    """Remove common credential shapes before export."""
    text = re.sub(
        r"(?i)\b(OPENAI_API_KEY|API_KEY|ACCESS_TOKEN|AUTH_TOKEN|PASSWORD|SECRET)\s*[:=]\s*[^\s]+",
        r"\1=<REDACTED>",
        text,
    )
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}\b", "<REDACTED_KEY>", text)
    text = re.sub(r"\bAIza[A-Za-z0-9_-]{20,}\b", "<REDACTED_KEY>", text)
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer <REDACTED>", text)
    return text


def compact(text: str, limit: int) -> str:
    text = redact(text.replace("\x00", "")).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n\n[Truncated for trajectory size.]"


def read_session(path: Path) -> str:
    if path.suffix == ".zst":
        with path.open("rb") as stream:
            return zstandard.ZstdDecompressor().stream_reader(stream).read().decode("utf-8", "replace")
    return path.read_text(encoding="utf-8", errors="replace")


def find_session(session_id: str) -> Path | None:
    pattern = str(SESSIONS_ROOT / "**" / f"*{session_id}*")
    matches = [Path(item) for item in glob.glob(pattern, recursive=True)]
    return matches[0] if matches else None


def message_text(payload: dict) -> str:
    parts = []
    for item in payload.get("content", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") in {"input_text", "output_text", "text"}:
            text = item.get("text", "")
            if text:
                parts.append(text)
    return "\n".join(parts)


def action_summary(name: str, arguments: str) -> str:
    """Keep the intent of a tool action while dropping bulky payloads and outputs."""
    try:
        parsed = json.loads(arguments)
    except (TypeError, json.JSONDecodeError):
        parsed = None

    if isinstance(parsed, dict):
        if "cmd" in parsed:
            command = compact(str(parsed["cmd"]).replace("\n", " "), 700)
            return f"`{name}` - {command}"
        for key in ("path", "file", "url", "query", "title"):
            if key in parsed:
                return f"`{name}` - {key}: {compact(str(parsed[key]), 300)}"
        return f"`{name}` - {compact(json.dumps(parsed, ensure_ascii=False), 500)}"

    file_refs = re.findall(r"\*\*\* (?:Add|Delete|Update) File: ([^\n]+)", arguments or "")
    if file_refs:
        return f"`{name}` - files: {', '.join(file_refs[:8])}"
    return f"`{name}` - payload omitted"


def export_thread(thread: dict) -> Path | None:
    session_path = find_session(thread["id"])
    if session_path is None:
        print(f"Missing session: {thread['title']} ({thread['id']})")
        return None

    events = []
    meta = {}
    for line in read_session(session_path).splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("type") == "session_meta":
            meta = record.get("payload", {})
            continue
        if record.get("type") != "response_item":
            continue

        payload = record.get("payload", {})
        item_type = payload.get("type")
        timestamp = record.get("timestamp", "")

        if item_type == "message" and payload.get("role") == "user":
            text = message_text(payload)
            if text.startswith("# AGENTS.md instructions") or text.startswith("<environment_context>"):
                text = ""
            if text:
                events.append((timestamp, "User", compact(text, 4500)))
        elif item_type == "message" and payload.get("role") == "assistant":
            text = message_text(payload)
            if text:
                events.append((timestamp, "Assistant", compact(text, 4500)))
        elif item_type == "function_call":
            name = payload.get("name", "tool")
            arguments = payload.get("arguments", "")
            events.append((timestamp, "Tool action", action_summary(name, arguments)))

    if not events and thread["id"] == DFDC_THREAD_ID:
        events = [(item["timestamp"], item["role"], item["content"]) for item in DFDC_EVENTS]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{thread['slug']}.md"
    lines = [
        f"# Agent-use trajectory: {thread['title']}",
        "",
        f"- Thread ID: `{thread['id']}`",
        f"- Original session start: `{meta.get('timestamp', 'unknown')}`",
        f"- Scope: {thread['scope']}",
        "- Export policy: user-visible prompts, assistant messages, and compact tool actions only.",
        "- Excluded: system/developer instructions, hidden reasoning, raw tool outputs, credentials.",
        "",
        "> This is a cleaned project-use history. Technical results were verified through the",
        "> report's tests, manifests, tables, and figures rather than accepted from agent text alone.",
        "",
        "## Trajectory",
        "",
    ]

    for timestamp, role, content in events:
        lines.extend(
            [
                f"### {role} - {timestamp or 'time unavailable'}",
                "",
                content,
                "",
            ]
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_path}")
    return output_path


def write_index(paths: list[Path]) -> None:
    lines = [
        "# Agent-use trajectories",
        "",
        "These files document the project's Codex-assisted work. They retain user prompts,",
        "visible assistant responses, and compact tool actions while excluding hidden model",
        "reasoning and raw tool outputs.",
        "",
        "The group must add or replace histories for members who used a different account.",
        "Persistent share URLs can be appended here when available.",
        "",
        "| Trajectory | Scope |",
        "|---|---|",
    ]
    for thread, path in zip(THREADS, paths):
        lines.append(f"| [{path.stem}]({path.name}) | {thread['scope']} |")
    screenshots_dir = OUTPUT_DIR / "screenshots"
    if screenshots_dir.exists():
        lines.extend(
            [
                "",
                "## Conversation screenshots",
                "",
                "Selected original exchanges are also available as submission-ready PNG images.",
                "See [screenshots/README.md](screenshots/README.md).",
            ]
        )
    lines.extend(
        [
            "",
            "## Verification statement",
            "",
            "The agents helped draft code, reports, and visual material. The team remains",
            "responsible for checking the research question, feature policy, metrics,",
            "synthetic-data wording, and reproducibility results.",
            "",
        ]
    )
    (OUTPUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if OUTPUT_DIR.exists():
        for old_file in OUTPUT_DIR.glob("*.md"):
            old_file.unlink()
    paths = [path for thread in THREADS if (path := export_thread(thread)) is not None]
    write_index(paths)
    print(f"Exported {len(paths)} trajectories to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
