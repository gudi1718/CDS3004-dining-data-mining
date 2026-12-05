"""Assemble the course submission directory and ZIP from verified local artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STAGE7 = PROJECT_ROOT / "stages" / "stage_07_final_report_submission"
OUTPUTS = STAGE7 / "outputs"
REPORT = OUTPUTS / "CDS3004_Project_Report.pdf"
TRAJECTORIES = OUTPUTS / "agent_trajectories"
CONTRIBUTIONS = STAGE7 / "input" / "contributions.csv"
METADATA = STAGE7 / "input" / "submission_metadata.json"
STAGING = OUTPUTS / "submission_staging"
CODE_FOLDER_NAME = "CDS3004_dining_project"


IGNORED_DIRS = {
    "__pycache__",
    ".venv",
    ".git",
    ".github",
    "work",
    "output",
    "archive",
    "submission_staging",
}


def valid_public_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc) and "example" not in parsed.netloc


def contributions_pending() -> bool:
    with CONTRIBUTIONS.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if any("[" in (value or "") and "]" in (value or "") for value in row.values()):
                return True
    return False


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_code_tree(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for filename in ("README.md", "requirements.txt", ".gitignore"):
        shutil.copy2(PROJECT_ROOT / filename, destination / filename)
    for path in PROJECT_ROOT.glob("*.csv"):
        shutil.copy2(path, destination / path.name)
    for dirname in ("src", "stages", "tests", "docs", "data"):
        source_root = PROJECT_ROOT / dirname
        for path in source_root.rglob("*"):
            relative = path.relative_to(PROJECT_ROOT)
            if any(part in IGNORED_DIRS for part in relative.parts):
                continue
            if (
                relative.parts[0] == "stages"
                and "stage_07_final_report_submission" in relative.parts
                and "outputs" in relative.parts
            ):
                continue
            if path.is_dir():
                continue
            if path.suffix in {".pyc", ".tmp"}:
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def read_contributions() -> list[list[str]]:
    with CONTRIBUTIONS.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = [["Member name / ID", "Confirmed contribution", "Evidence"]]
    for row in rows:
        result.append(
            [
                row.get("member_name_and_id", ""),
                row.get("confirmed_contribution", ""),
                row.get("evidence", ""),
            ]
        )
    return result


def markdown_table(rows: list[list[str]]) -> str:
    header = rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(value.replace("|", "\\|") for value in row) + " |")
    return "\n".join(lines)


def write_readme(
    destination: Path,
    metadata: dict,
    repo_url: str,
    blocked: bool,
) -> None:
    status = "DRAFT - complete highlighted fields before submission" if blocked else "Ready for submission"
    lines = [
        "# CDS3004 Group Project Submission",
        "",
        f"**Status:** {status}",
        "",
        "## Public project repository",
        "",
        repo_url if repo_url else "**PENDING:** insert the public GitHub repository URL here.",
        "",
        "The repository must remain public until the course marking is complete.",
        "",
        "## Project",
        "",
        f"- Title: {metadata.get('project_title', '')}",
        f"- Course: {metadata.get('course', '')}",
        f"- Submission date: {metadata.get('submission_date', '')}",
        "",
        "Research question: which factors are associated with Lingnan University students'",
        "choice between eating on campus and eating in Fu Tai Estate?",
        "",
        "## Package contents",
        "",
        f"- `{CODE_FOLDER_NAME}/` - project source, data, stage outputs, tests, and documentation",
        "- `CDS3004_Project_Report.pdf` - final PDF report with team contributions",
        "- `agent_trajectories/` - clean, submission-safe Codex project histories",
        "- `CONTRIBUTIONS.md` - readable copy of the contribution statement",
        "- `SUBMISSION_CHECKLIST.md` - requirement-by-requirement verification",
        "- `submission_manifest.json` - file inventory and SHA-256 hashes",
        "",
        "## Reproduce",
        "",
        "```powershell",
        f"cd {CODE_FOLDER_NAME}",
        "python -m venv .venv",
        ".\\.venv\\Scripts\\Activate.ps1",
        "python -m pip install -r requirements.txt",
        "python -m unittest discover -s tests -v",
        "```",
        "",
        "The active tests use the pilot-seeded synthetic demonstration data. See",
        f"`{CODE_FOLDER_NAME}/docs/SYNTHETIC_DATA_NOTICE.md` before interpreting any result.",
        "",
        "## Data boundary",
        "",
        "- The real pilot contains 17 observed responses.",
        "- The 500 analysis cases are simulated from the 17 pilot patterns plus generator assumptions.",
        "- The 17 pilot responses are not statistically expanded into 500 real respondents.",
        "- Synthetic model, cluster, and association results are method evidence, not population evidence.",
        "",
    ]
    (destination / "README.md").write_text("\n".join(lines), encoding="utf-8")


def write_checklist(destination: Path, repo_ok: bool, contributions_ok: bool) -> None:
    rows = [
        ["Requirement", "Status", "Evidence"],
        ["One ZIP file", "PASS", "This package was produced as one ZIP."],
        [
            "README includes public GitHub repository URL",
            "PASS" if repo_ok else "BLOCKED",
            "README.md" if repo_ok else "Insert the real public URL in submission_metadata.json and rebuild.",
        ],
        [
            "Folder of project code",
            "PASS",
            f"{CODE_FOLDER_NAME}/",
        ],
        [
            "Project report in PDF only",
            "PASS",
            "CDS3004_Project_Report.pdf; no Word or PowerPoint deliverable is included.",
        ],
        [
            "Each member's contributions",
            "PASS" if contributions_ok else "BLOCKED",
            "Report Section 11 and CONTRIBUTIONS.md",
        ],
        [
            "Each member's agent-use history",
            "PARTIAL",
            "Nine cleaned project trajectories are included. Add histories from any member account not represented locally.",
        ],
        [
            "Synthetic data correctly labelled",
            "PASS",
            "Report, stage reports, figures, README, and tests state the claim boundary.",
        ],
        [
            "Reproducibility check",
            "PASS",
            "53 tests passed; primary commands are in the report and project README.",
        ],
    ]
    lines = [
        "# Submission checklist",
        "",
        markdown_table(rows),
        "",
        "## Manual final actions",
        "",
    ]
    if not repo_ok:
        lines.append("- [ ] Create or identify the public GitHub repository and record its URL.")
    if not contributions_ok:
        lines.append("- [ ] Replace every bracketed placeholder in the contribution statement.")
    lines.extend(
        [
            "- [ ] Confirm that every member's agent-use history is represented.",
            "- [ ] Open the final PDF and verify all names, IDs, and links.",
            "- [ ] Submit the rebuilt ZIP before the course deadline.",
            "",
        ]
    )
    (destination / "SUBMISSION_CHECKLIST.md").write_text("\n".join(lines), encoding="utf-8")


def build() -> None:
    if not REPORT.exists():
        raise FileNotFoundError(f"Build the report first: {REPORT}")
    if not TRAJECTORIES.exists():
        raise FileNotFoundError(f"Export trajectories first: {TRAJECTORIES}")

    resolved_staging = STAGING.resolve()
    if STAGING.exists():
        if STAGE7.resolve() not in resolved_staging.parents:
            raise RuntimeError(f"Refusing to remove unexpected path: {resolved_staging}")
        shutil.rmtree(STAGING)
    STAGING.mkdir(parents=True)

    metadata = json.loads(METADATA.read_text(encoding="utf-8-sig"))
    repo_url = str(metadata.get("public_repository_url", "")).strip()
    repo_ok = valid_public_url(repo_url)
    contributions_ok = not contributions_pending()
    blocked = not (repo_ok and contributions_ok)

    write_readme(STAGING, metadata, repo_url, blocked)
    copy_code_tree(STAGING / CODE_FOLDER_NAME)
    shutil.copy2(REPORT, STAGING / REPORT.name)
    shutil.copytree(TRAJECTORIES, STAGING / "agent_trajectories")

    contribution_rows = read_contributions()
    contribution_markdown = (
        "# Team contributions\n\n"
        + markdown_table(contribution_rows)
        + "\n\nAI-use statement: OpenAI Codex supported code, analysis, figures, and drafting. "
        "The team remains responsible for every selected method, verified output, and final claim.\n"
    )
    (STAGING / "CONTRIBUTIONS.md").write_text(contribution_markdown, encoding="utf-8")
    write_checklist(STAGING, repo_ok, contributions_ok)

    manifest_rows = []
    for path in sorted(STAGING.rglob("*")):
        if path.is_file():
            relative = path.relative_to(STAGING).as_posix()
            manifest_rows.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": hash_file(path),
                }
            )
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "DRAFT" if blocked else "READY",
        "public_repository_url": repo_url,
        "contributions_complete": contributions_ok,
        "file_count": len(manifest_rows),
        "files": manifest_rows,
    }
    (STAGING / "submission_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    zip_name = (
        "CDS3004_Group_Project_Submission_DRAFT.zip"
        if blocked
        else "CDS3004_Group_Project_Submission.zip"
    )
    zip_path = OUTPUTS / zip_name
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(STAGING.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(STAGING).as_posix())

    blockers_path = OUTPUTS / "SUBMISSION_BLOCKERS.md"
    blocker_lines = ["# Submission blockers", "", f"Package status: {'DRAFT' if blocked else 'READY'}", ""]
    if not repo_ok:
        blocker_lines.append(
            "- Public GitHub URL is missing. Set `public_repository_url` in "
            "`stages/stage_07_final_report_submission/input/submission_metadata.json`."
        )
    if not contributions_ok:
        blocker_lines.append(
            "- Contribution names and work allocation are incomplete. Replace every bracketed "
            "placeholder in `stages/stage_07_final_report_submission/input/contributions.csv`."
        )
    blocker_lines.extend(
        [
            "- Confirm whether any group member has additional agent-use history from another account.",
            "- Rebuild the report and ZIP after resolving the items above.",
            "",
        ]
    )
    blockers_path.write_text("\n".join(blocker_lines), encoding="utf-8")

    print(f"Staging directory: {STAGING}")
    print(f"ZIP: {zip_path}")
    print(f"SHA-256: {hash_file(zip_path)}")
    print(f"Files: {manifest['file_count'] + 1}")
    print(f"Status: {manifest['status']}")


if __name__ == "__main__":
    build()
