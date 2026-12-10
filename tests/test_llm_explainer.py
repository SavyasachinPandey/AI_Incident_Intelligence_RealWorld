import unittest
from unittest.mock import patch

from src.llm.llm_explainer import (
    build_factual_explanation,
    generate_llm_explanation,
    generate_report,
)


class TestLLMExplainerFallback(unittest.TestCase):
    def setUp(self):
        self.incident = {
            "case_id": "test-incident",
            "root_cause": "checkoutservice",
            "fault_type": "cpu",
            "root_cause_confidence": 0.91,
            "affected_services": [
                {
                    "service": "paymentservice",
                    "observed_metrics": "paymentservice_cpu"
                }
            ],
        }

    @patch("src.llm.llm_explainer.generate_llm_explanation")
    def test_unexpected_llm_error_uses_deterministic_template(self, mock_llm):
        mock_llm.side_effect = ValueError("malformed model response")

        report = generate_report(self.incident, use_llm=True)

        self.assertIn("Template (deterministic)", report)
        self.assertIn(build_factual_explanation(self.incident), report)
        self.assertIn("Predicted Root Cause: checkoutservice", report)

    @patch("src.llm.llm_explainer.urllib.request.urlopen")
    def test_invalid_ollama_json_is_reported_as_runtime_error(self, mock_urlopen):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"not-json"

        mock_urlopen.return_value = FakeResponse()

        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            generate_llm_explanation(
                self.incident,
                build_factual_explanation(self.incident),
            )


if __name__ == "__main__":
    unittest.main()
