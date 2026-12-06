"""Validate the structure and core claim boundaries of the generated submission ZIP."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS = PROJECT_ROOT / "stages" / "stage_07_final_report_submission" / "outputs"
ZIP_PATH = OUTPUTS / "CDS3004_Group_Project_Submission_DRAFT.zip"
FINAL_ZIP_PATH = OUTPUTS / "CDS3004_Group_Project_Submission.zip"


def main() -> None:
    zip_path = FINAL_ZIP_PATH if FINAL_ZIP_PATH.exists() else ZIP_PATH
    if not zip_path.exists():
        raise FileNotFoundError("No submission ZIP has been built.")

    errors = []
    warnings = []
    with zipfile.ZipFile(zip_path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        name_set = set(names)

        if "README.md" not in name_set:
            errors.append("Root README.md is missing.")
        if "CDS3004_Project_Report.pdf" not in name_set:
            errors.append("Root PDF report is missing.")
        if not any(name.startswith("CDS3004_dining_project/") for name in names):
            errors.append("Project code folder is missing.")
        if not any(name.startswith("agent_trajectories/") for name in names):
            errors.append("Agent trajectories are missing.")

        office = [name for name in names if name.lower().endswith((".docx", ".doc", ".pptx", ".ppt"))]
        if office:
            errors.append(f"Office documents must not be included: {office}")
        caches = [name for name in names if "__pycache__" in name or name.endswith(".pyc")]
        if caches:
            errors.append(f"Generated Python cache files are included: {caches[:5]}")

        readme = archive.read("README.md").decode("utf-8")
        if "PENDING" in readme:
            warnings.append("Public GitHub URL is still pending.")
        elif not re.search(r"https://github\.com/[^/\s]+/[^/\s]+", readme):
            errors.append("README does not contain a GitHub repository URL.")

        report_bytes = archive.read("CDS3004_Project_Report.pdf")
        report_copy = OUTPUTS / "_report_validation.pdf"
        report_copy.write_bytes(report_bytes)
        try:
            reader = PdfReader(str(report_copy))
            if len(reader.pages) < 10:
                errors.append(f"Report has only {len(reader.pages)} pages.")
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        finally:
            report_copy.unlink(missing_ok=True)
        for phrase in (
            "Critical claim boundary",
            "pilot-seeded",
            "Team contributions",
        ):
            if phrase not in text:
                errors.append(f"PDF is missing required content: {phrase}")
        if (
            "Final action required before submission" not in text
            and "Contribution statement verified" not in text
        ):
            errors.append("PDF is missing a contribution-statement status.")
        if "Final action required before submission" in text:
            warnings.append("Contribution names and allocation are still placeholders.")

        contributions_text = archive.read("CONTRIBUTIONS.md").decode("utf-8")
        if "[" in contributions_text and "]" in contributions_text:
            warnings.append("CONTRIBUTIONS.md still contains bracketed placeholders.")
        warnings.append(
            "The local archive cannot prove that every member's external account history is included."
        )

        trajectory_count = len(
            [
                name
                for name in names
                if name.startswith("agent_trajectories/")
                and name.endswith(".md")
                and not name.endswith("/README.md")
            ]
        )
        if trajectory_count < 5:
            errors.append(f"Only {trajectory_count} trajectory files were found.")
        screenshot_count = len(
            [
                name
                for name in names
                if name.startswith("agent_trajectories/screenshots/")
                and name.endswith(".png")
                and not name.endswith("00_contact_sheet.png")
            ]
        )
        if screenshot_count < 6:
            errors.append(f"Only {screenshot_count} conversation screenshots were found.")

        code_tests = [
            name
            for name in names
            if name.startswith("CDS3004_dining_project/tests/test_") and name.endswith(".py")
        ]
        if len(code_tests) != 7:
            errors.append(f"Expected 7 project test modules, found {len(code_tests)}.")

        manifest = json.loads(archive.read("submission_manifest.json").decode("utf-8"))
        if manifest.get("file_count") != len(names) - 1:
            warnings.append("Manifest file count differs because the manifest counts files before itself.")

    print(f"ZIP: {zip_path}")
    print(f"Files: {len(names)}")
    print(f"Trajectory files: {trajectory_count}")
    print(f"Conversation screenshots: {screenshot_count}")
    print(f"Test modules: {len(code_tests)}")
    print(f"Errors: {len(errors)}")
    for error in errors:
        print(f"ERROR: {error}")
    print(f"Warnings: {len(warnings)}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
