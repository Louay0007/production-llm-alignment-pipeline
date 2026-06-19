from __future__ import annotations

import unittest

from data_pipeline.build_sft_dataset import build_sft_records, split_records
from data_pipeline.deduplicate import deduplicate_records
from data_pipeline.redact_pii import redact_text


class DataPipelineTests(unittest.TestCase):
    def test_redact_text_removes_email_and_phone(self) -> None:
        redacted, counts = redact_text("Contact privacy@example.com or +1 555-123-4567 for notices.")

        self.assertNotIn("privacy@example.com", redacted)
        self.assertNotIn("555-123-4567", redacted)
        self.assertEqual(counts["email"], 1)
        self.assertEqual(counts["phone"], 1)

    def test_deduplicate_records_removes_exact_duplicate(self) -> None:
        records = [
            {"id": "a", "text": "The same contract clause appears here."},
            {"id": "b", "text": "The same contract clause appears here."},
        ]

        accepted, rejected = deduplicate_records(records)

        self.assertEqual(len(accepted), 1)
        self.assertEqual(rejected[0]["reason"], "exact_duplicate")

    def test_build_sft_records_uses_metadata(self) -> None:
        curated = [
            {
                "id": "raw_1",
                "source": "synthetic_template",
                "license": "project_seed_data",
                "text": "The vendor may terminate at any time without notice to customer.",
                "metadata": {
                    "clause_type": "termination",
                    "risk_level": "high",
                    "risk_factors": ["unilateral_termination", "no_notice_period"],
                },
            }
        ]

        sft_records = build_sft_records(curated)

        self.assertEqual(len(sft_records), 1)
        self.assertEqual(sft_records[0]["task"], "clause_risk_explanation")
        self.assertIn("Risk level: High", sft_records[0]["messages"][-1]["content"])

    def test_split_records_keeps_validation_and_test_for_small_dataset(self) -> None:
        records = [{"id": f"sft_{index}"} for index in range(12)]

        splits = split_records(records, {"train": 0.8, "validation": 0.1, "test": 0.1})

        self.assertEqual(len(splits["train"]), 10)
        self.assertEqual(len(splits["validation"]), 1)
        self.assertEqual(len(splits["test"]), 1)


if __name__ == "__main__":
    unittest.main()