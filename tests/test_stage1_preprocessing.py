"""Synthetic-only tests for the gated Stage 1 preprocessor."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    PROJECT_ROOT
    / "stages"
    / "stage_01_data_quality_preprocessing"
    / "scripts"
    / "preprocess_survey.py"
)
SPEC = importlib.util.spec_from_file_location("preprocess_survey", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
preprocess = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preprocess)


class StageOneSyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.synthetic_path = (
            PROJECT_ROOT / "data" / "synthetic" / "futai_survey_synthetic_180.csv"
        )
        cls.raw = preprocess.load_raw(cls.synthetic_path)
        cls.candidates = preprocess.detect_review_candidates(cls.raw)
        rows = []
        for row in cls.candidates.itertuples(index=False):
            rows.append(
                {
                    "response_id": row.response_id,
                    "source_data_row": row.source_data_row,
                    "question": "",
                    "field": row.field,
                    "current_value": row.current_value,
                    "issue_type": row.issue_type,
                    "recommended_action": "Synthetic test: retain",
                    "decision": "Keep",
                    "corrected_value": "",
                    "reviewer": "synthetic_test",
                    "decision_date": "2026-11-15",
                    "notes": "Synthetic data only",
                }
            )
        cls.decisions = pd.DataFrame(rows, columns=preprocess.DECISION_COLUMNS)

    def test_timestamp_parser(self) -> None:
        value = preprocess.parse_google_timestamp("2026年11月15日 下午01:54:10")
        self.assertEqual(value, pd.Timestamp("2026-11-15 13:54:10"))

    def test_synthetic_decisions_are_complete(self) -> None:
        preprocess.validate_complete_decisions(self.candidates, self.decisions)

    def test_synthetic_pipeline_accounting(self) -> None:
        included_raw, decision_log, excluded = preprocess.apply_approved_decisions(
            self.raw, self.decisions
        )
        clean = preprocess.canonicalize(included_raw)
        preprocess.validate_output(clean, original_count=len(self.raw), excluded=excluded)
        self.assertEqual(len(clean), 180)
        self.assertEqual(len(excluded), 0)
        self.assertFalse(decision_log.empty)
        self.assertTrue(clean["response_id"].is_unique)
        self.assertEqual(
            clean["venue_group"].value_counts().to_dict(),
            {"Fu Tai": 117, "Campus": 63},
        )


if __name__ == "__main__":
    unittest.main()
