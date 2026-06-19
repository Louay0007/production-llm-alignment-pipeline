from __future__ import annotations

import unittest

from monitoring.metrics import record_request, render_prometheus, snapshot


class MonitoringMetricsTests(unittest.TestCase):
    def test_metrics_render_prometheus_text(self) -> None:
        before = snapshot()["requests_total"]

        record_request(latency_ms=12.5, status_code=200, refused=True)
        rendered = render_prometheus()
        after = snapshot()["requests_total"]

        self.assertEqual(after, before + 1)
        self.assertIn("legal_contract_review_requests_total", rendered)
        self.assertIn("legal_contract_review_latency_ms_bucket", rendered)
        self.assertIn("legal_contract_review_refusals_total", rendered)


if __name__ == "__main__":
    unittest.main()