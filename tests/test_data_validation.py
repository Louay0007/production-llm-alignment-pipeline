from __future__ import annotations

import unittest

from data_pipeline.schemas import validate_preference_record
from data_pipeline.validate_dataset import validate_jsonl


class DatasetValidationTests(unittest.TestCase):
    def test_valid_sft_jsonl_passes(self) -> None:
        report = validate_jsonl("data/samples/sft_example.jsonl", "sft")

        self.assertTrue(report["valid"])
        self.assertEqual(report["records"], 1)

    def test_preference_requires_different_answers(self) -> None:
        record = {
            "id": "pref_1",
            "prompt": [{"role": "user", "content": "Review this clause."}],
            "chosen": "Same answer.",
            "rejected": "Same answer.",
        }

        errors = validate_preference_record(record)

        self.assertIn("chosen and rejected must differ", errors)


if __name__ == "__main__":
    unittest.main()
