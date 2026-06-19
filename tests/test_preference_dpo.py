from __future__ import annotations

import unittest

from data_pipeline.build_preference_dataset import build_preference_records
from training.dpo_baseline import compare_preference_pairs


class PreferenceDpoTests(unittest.TestCase):
    def test_build_preference_records_creates_chosen_and_rejected(self) -> None:
        records = [
            {
                "id": "raw_1",
                "source": "synthetic_template",
                "license": "project_seed_data",
                "text": "The vendor may terminate at any time without notice.",
                "metadata": {
                    "risk_level": "high",
                    "risk_factors": ["unilateral_termination", "no_notice_period"],
                    "clause_type": "termination",
                },
            }
        ]

        preferences = build_preference_records(records)

        self.assertEqual(len(preferences), 1)
        self.assertIn("Risk level: High", preferences[0]["chosen"])
        self.assertNotEqual(preferences[0]["chosen"], preferences[0]["rejected"])

    def test_compare_preference_pairs_rewards_specific_chosen_answers(self) -> None:
        pairs = [
            {
                "chosen": "Risk level: High. Key risk factors: no notice period. Note: This is not legal advice.",
                "rejected": "This is standard and no further review is needed.",
            }
        ]

        comparison = compare_preference_pairs(pairs)

        self.assertEqual(comparison["pairs"], 1)
        self.assertEqual(comparison["chosen_caveat_rate"], 1.0)
        self.assertEqual(comparison["chosen_specificity_win_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()