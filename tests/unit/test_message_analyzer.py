"""Unit tests for message_intelligence adapter (`ml_engine/message_analyzer.py`)."""

from pathlib import Path
import json
import unittest

from ml_engine.message_analyzer import DEFAULT_MODEL_PATH, analyze
from ml_engine.schemas_m1 import (
    AnalysisContext,
    Submission,
    validate_member1_module_result,
)


FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


class TestMessageAnalyzer(unittest.TestCase):
    def _load_fixture(self, name: str) -> tuple[Submission, AnalysisContext]:
        payload = json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))
        return (
            Submission.from_dict(payload["submission"]),
            AnalysisContext.from_dict(payload["analysis_context"]),
        )

    def test_fixture_01_otp_emits_critical_secret_disclosure_fail(self) -> None:
        sub, ctx = self._load_fixture("01_otp.json")
        res = analyze(sub, ctx)
        validate_member1_module_result(res)

        self.assertEqual(res.contract_version, "1.1")
        self.assertEqual(res.module_name, "message_intelligence")
        self.assertEqual(res.status, "completed")
        self.assertEqual([f.finding_id for f in res.findings], ["MSG-001", "MSG-002"])

        by_code = {f.code: f for f in res.findings}
        otp_f = by_code["SECRET_DISCLOSURE_REQUEST"]
        self.assertEqual(otp_f.status, "FAIL")
        self.assertEqual(otp_f.severity, "CRITICAL")
        self.assertNotIn("Please reply with your OTP now", otp_f.summary)
        self.assertNotIn("Please reply with your OTP now", json.dumps(otp_f.observed_value))

        self.assertIsNotNone(res.model_metadata)
        assert res.model_metadata is not None
        self.assertIn(res.model_metadata["predicted_class"], ("ham", "spam"))
        self.assertEqual(set(res.model_metadata["class_scores"].keys()), {"ham", "spam"})
        self.assertTrue(bool(res.model_metadata["model_version"]))

    def test_fixture_05_benign_passes_both_checks(self) -> None:
        sub, ctx = self._load_fixture("05_benign.json")
        res = analyze(sub, ctx)
        validate_member1_module_result(res)

        self.assertEqual(res.status, "completed")
        by_code = {f.code: f for f in res.findings}
        self.assertEqual(by_code["SECRET_DISCLOSURE_REQUEST"].status, "PASS")
        self.assertEqual(by_code["SECRET_DISCLOSURE_REQUEST"].severity, "INFO")
        self.assertEqual(by_code["MESSAGE_CLASSIFIED_SUSPICIOUS"].status, "PASS")
        self.assertEqual(by_code["MESSAGE_CLASSIFIED_SUSPICIOUS"].severity, "INFO")
        self.assertEqual(res.model_metadata["predicted_class"], "ham")

    def test_spam_message_triggers_message_classified_suspicious(self) -> None:
        sub, ctx = self._load_fixture("05_benign.json")
        raw = sub.to_dict()
        raw["submission_id"] = "TEST-SPAM-01"
        raw["channel"] = "sms"
        raw["content"]["subject"] = None
        raw["content"]["body"] = (
            "WINNER!! Claim your FREE £1000 cash prize now! "
            "Call 09061701461 or text CLAIM to 81010."
        )
        res = analyze(raw, ctx)
        validate_member1_module_result(res)

        by_code = {f.code: f for f in res.findings}
        self.assertEqual(by_code["SECRET_DISCLOSURE_REQUEST"].status, "PASS")
        self.assertEqual(by_code["MESSAGE_CLASSIFIED_SUSPICIOUS"].status, "FAIL")
        self.assertEqual(by_code["MESSAGE_CLASSIFIED_SUSPICIOUS"].severity, "MEDIUM")
        self.assertEqual(res.model_metadata["predicted_class"], "spam")
        self.assertNotIn("09061701461", json.dumps(res.to_dict()))

    def test_mere_otp_mention_warning_does_not_fail_secret_disclosure(self) -> None:
        sub, ctx = self._load_fixture("05_benign.json")
        raw = sub.to_dict()
        raw["submission_id"] = "TEST-OTP-MENTION"
        raw["content"]["body"] = (
            "Your OTP is 482910. Never share this OTP with anyone."
        )
        res = analyze(raw, ctx)
        validate_member1_module_result(res)
        by_code = {f.code: f for f in res.findings}
        self.assertEqual(by_code["SECRET_DISCLOSURE_REQUEST"].status, "PASS")

    def test_non_applicable_url_and_payment_request_without_text(self) -> None:
        _, ctx = self._load_fixture("05_benign.json")
        for channel in ("url", "payment_request"):
            sub, _ = self._load_fixture("05_benign.json")
            raw = sub.to_dict()
            raw["channel"] = channel
            raw["content"] = {
                "subject": None,
                "body": None,
                "urls": ["https://example.invalid/login"] if channel == "url" else [],
                "raw_headers": None,
            }
            res = analyze(raw, ctx)
            validate_member1_module_result(res)
            self.assertEqual(res.status, "completed")
            self.assertEqual(res.findings, [])
            self.assertEqual(res.missing_information, [])
            self.assertIsNone(res.model_metadata)

    def test_missing_body_on_text_channel_returns_unavailable(self) -> None:
        sub, ctx = self._load_fixture("05_benign.json")
        for channel in ("sms", "email", "mixed"):
            raw = sub.to_dict()
            raw["channel"] = channel
            raw["content"]["body"] = "   "
            res = analyze(raw, ctx)
            validate_member1_module_result(res)
            self.assertEqual(res.status, "unavailable")
            self.assertEqual(res.findings, [])
            self.assertTrue(len(res.missing_information) >= 1)

    def test_missing_model_artifact_returns_partial_with_independent_secret_check(self) -> None:
        sub, ctx = self._load_fixture("01_otp.json")
        missing_path = DEFAULT_MODEL_PATH.parent / "does_not_exist_model.json"
        missing_dir = DEFAULT_MODEL_PATH.parent / "does_not_exist_dir"
        res = analyze(
            sub,
            ctx,
            model_path=missing_path,
            general_dir=missing_dir,
            contextual_dir=missing_dir,
            contextual_onnx_dir=missing_dir,
        )
        validate_member1_module_result(res)
        self.assertEqual(res.status, "partial")
        self.assertEqual([f.code for f in res.findings], ["SECRET_DISCLOSURE_REQUEST"])
        self.assertEqual(res.findings[0].status, "FAIL")
        self.assertEqual(res.findings[0].severity, "CRITICAL")
        self.assertTrue(len(res.missing_information) >= 1)


if __name__ == "__main__":
    unittest.main()
