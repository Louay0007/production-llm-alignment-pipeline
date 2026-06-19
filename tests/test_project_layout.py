from __future__ import annotations

import unittest
from pathlib import Path


class ProjectLayoutTests(unittest.TestCase):
    def test_phase_zero_to_two_files_exist(self) -> None:
        required = [
            "README.md",
            "pyproject.toml",
            "Makefile",
            "Dockerfile",
            ".env.example",
            "configs/data/legal_contracts.yaml",
            "configs/training/sft_qwen3_8b_qlora.yaml",
            "configs/training/dpo_qwen3_8b_qlora.yaml",
            "configs/eval/legal_eval.yaml",
            "configs/serving/vllm.yaml",
            "data/raw/legal_contract_seed.jsonl",
            "data_pipeline/config.py",
            "data_pipeline/curation.py",
            "data_pipeline/io.py",
            "training/dependencies.py",
            "training/sft_baseline.py",
            "training/dpo_baseline.py",
            "evaluation/eval_harness.py",
            "evaluation/benchmark.py",
            "evaluation/metrics.py",
            "evaluation/model_simulator.py",
            "serving/vllm_server.py",
            "monitoring/metrics.py",
            "docs/model_card.md",
            "docs/dataset_card.md",
            "docs/risk_register.md",
            "docs/annotation_guide.md",
            "docs/deployment_runbook.md",
        ]

        for path in required:
            with self.subTest(path=path):
                self.assertTrue(Path(path).exists(), path)


if __name__ == "__main__":
    unittest.main()