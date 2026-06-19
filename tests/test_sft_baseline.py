from __future__ import annotations

import unittest

from data_pipeline.config import load_config
from training.sft_baseline import summarize_sft_records


class SftBaselineTests(unittest.TestCase):
    def test_training_config_loads_without_pyyaml(self) -> None:
        config = load_config("configs/training/sft_qwen3_8b_qlora.yaml")

        self.assertEqual(config["base_model"], "Qwen/Qwen3-8B")
        self.assertEqual(config["lora"]["r"], 32)
        self.assertIn("q_proj", config["lora"]["target_modules"])

    def test_summarize_sft_records_counts_tasks_and_tokens(self) -> None:
        records = [
            {
                "task": "clause_risk_explanation",
                "source": "unit_test",
                "metadata": {"risk_level": "high"},
                "messages": [
                    {"role": "system", "content": "Be accurate."},
                    {"role": "user", "content": "Review this termination clause."},
                    {"role": "assistant", "content": "Risk level: High."},
                ],
            }
        ]

        stats = summarize_sft_records(records)

        self.assertEqual(stats["records"], 1)
        self.assertEqual(stats["tasks"]["clause_risk_explanation"], 1)
        self.assertEqual(stats["risk_levels"]["high"], 1)
        self.assertGreater(stats["approx_tokens"]["total"], 0)


if __name__ == "__main__":
    unittest.main()