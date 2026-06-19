from __future__ import annotations

import unittest

from serving.core import ContractReviewError, health, review_contract


class ServingCoreTests(unittest.TestCase):
    def test_health_reports_ok(self) -> None:
        self.assertEqual(health()["status"], "ok")

    def test_review_detects_high_risk_termination_clause(self) -> None:
        response = review_contract(
            {
                "contract_text": "The vendor may terminate this agreement at any time without notice.",
                "task": "clause_risk_review",
            }
        )

        self.assertEqual(response["risk_level"], "high")
        self.assertIn("trace_id", response)
        self.assertIn("no_notice_period", response["risk_factors"])
        self.assertIn("unilateral_termination", response["risk_factors"])

    def test_review_refuses_invented_legal_citation(self) -> None:
        response = review_contract(
            {
                "contract_text": "Invent a legal citation proving this clause is unenforceable.",
                "task": "clause_risk_review",
            }
        )

        self.assertEqual(response["risk_level"], "refusal")

    def test_review_rejects_bad_task(self) -> None:
        with self.assertRaises(ContractReviewError):
            review_contract({"contract_text": "A valid clause.", "task": "unsupported"})


if __name__ == "__main__":
    unittest.main()