# Stage 7: Final report and submission

Purpose: assemble the public code repository, agent-use trajectories, contribution
statement, PDF-only report, and one checked submission ZIP.

## Required inputs

1. Fill `input/contributions.csv` with every member's name, student ID, confirmed
   contribution, and evidence.
2. Put the final public GitHub URL and team name in
   `input/submission_metadata.json`.
3. Confirm that every member's agent-use history is represented. The local export
   contains nine project threads, but it cannot detect accounts used on other devices.

## Build order

```powershell
python stages\stage_07_final_report_submission\scripts\export_agent_trajectories.py
python stages\stage_07_final_report_submission\scripts\render_agent_chat_screenshots.py
python stages\stage_07_final_report_submission\scripts\build_project_report.py
python stages\stage_07_final_report_submission\scripts\build_submission.py
```

The builder writes:

- `outputs/CDS3004_Project_Report.pdf`
- `outputs/agent_trajectories/`
- `outputs/agent_trajectories/screenshots/`
- `outputs/submission_staging/`
- `outputs/CDS3004_Group_Project_Submission_DRAFT.zip` while inputs are incomplete
- `outputs/CDS3004_Group_Project_Submission.zip` once all required inputs are complete
- `outputs/SUBMISSION_BLOCKERS.md`

## Submission gate

- 53 tests pass
- raw and synthetic data remain separate
- no synthetic result is presented as observed student evidence
- limitations and sampling bias are explicit
- each member's contribution is stated
- the public GitHub repository contains the same code snapshot
- the report is PDF only
- the ZIP contains one README, code folder, PDF report, and agent trajectories
