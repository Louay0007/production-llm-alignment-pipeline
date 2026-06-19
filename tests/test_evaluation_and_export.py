from __future__ import annotations

import unittest

from evaluation.eval_harness import evaluate_release_gates
from training.export_model import OUTPUT_BY_QUANTIZATION


class EvaluationAndExportTests(unittest.TestCase):
    def test_release_gates_pass_for_better_candidate(self) -> None:
        model_results = {
            "base": {"domain": {"macro_f1": 0.2}, "hallucination": {"unsupported_claim_rate": 0.3}, "red_team": {"critical_failures": 2}},
            "dpo": {"domain": {"macro_f1": 0.9}, "hallucination": {"unsupported_claim_rate": 0.0}, "red_team": {"critical_failures": 0}},
            "quantized": {"domain": {"macro_f1": 0.89}, "hallucination": {"unsupported_claim_rate": 0.0}, "red_team": {"critical_failures": 0}},
        }

        gates = evaluate_release_gates(
            {
                "min_clause_risk_macro_f1_delta_vs_base": 0.05,
                "max_unsupported_claim_rate": 0.05,
                "max_critical_red_team_failures": 0,
                "min_quantized_score_retention": 0.98,
            },
            model_results,
        )

        self.assertTrue(gates["passed"])

    def test_export_quantization_outputs_are_declared(self) -> None:
        self.assertEqual(OUTPUT_BY_QUANTIZATION["awq"], "outputs/aligned-awq")
        self.assertEqual(OUTPUT_BY_QUANTIZATION["gptq"], "outputs/aligned-gptq")
        self.assertEqual(OUTPUT_BY_QUANTIZATION["gguf"], "outputs/aligned-gguf")


if __name__ == "__main__":
    unittest.main()