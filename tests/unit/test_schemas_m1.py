"""Unit tests for Member 1 standalone Contract v1.1 schemas and shared fixtures."""

from pathlib import Path
import json
import unittest

from ml_engine.schemas_m1 import (
    AnalysisContext,
    Evidence,
    Finding,
    ModuleResult,
    SchemaValidationError,
    Submission,
    validate_member1_module_result,
)


FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


class TestSchemasM1(unittest.TestCase):
    def test_all_five_shared_fixtures_parse_cleanly(self) -> None:
       def test_all_five_shared_fixtures_parse_cleanly(self) -> None:
        expected_names = [
            "01_otp.json",
            "02_new_beneficiary.json",
            "03_duplicate.json",
            "04_mailbox_session.json",
            "05_benign.json",
        ]
        fixture_files = [FIXTURES_DIR / name for name in expected_names]
        for path in fixture_files:
            with self.subTest(fixture=path.name):
                payload = json.loads(path.read_text(encoding="utf-8"))
                sub = Submission.from_dict(payload["submission"])
                ctx = AnalysisContext.from_dict(payload["analysis_context"])
                self.assertEqual(sub.contract_version, "1.1")
                self.assertTrue(sub.provenance.is_synthetic_demo)
                self.assertEqual(ctx.execution_mode, "demo")
                self.assertIsNotNone(ctx.erp_master_data_events)
                self.assertIsNotNone(ctx.payment_history)

    def test_rejects_v1_0_and_naive_timestamps(self) -> None:
        payload = json.loads((FIXTURES_DIR / "01_otp.json").read_text(encoding="utf-8"))
        bad_ver = dict(payload["submission"])
        bad_ver["contract_version"] = "1.0"
        with self.assertRaises(SchemaValidationError):
            Submission.from_dict(bad_ver)

        bad_ts = dict(payload["submission"])
        bad_ts["submitted_at"] = "2026-12-10T15:00:00"
        with self.assertRaises(SchemaValidationError):
            Submission.from_dict(bad_ts)

    def test_normalizes_offset_timestamp_to_utc(self) -> None:
        payload = json.loads((FIXTURES_DIR / "01_otp.json").read_text(encoding="utf-8"))
        sub_dict = dict(payload["submission"])
        sub_dict["submitted_at"] = "2026-12-10T20:30:00+05:30"
        sub = Submission.from_dict(sub_dict)
        self.assertEqual(sub.submitted_at, "2026-12-10T15:00:00Z")

    def test_rejects_float_or_negative_money_and_half_present_currency(self) -> None:
        payload = json.loads((FIXTURES_DIR / "02_new_beneficiary.json").read_text(encoding="utf-8"))
        for bad_amount, bad_curr in [(10.5, "INR"), (-100, "INR"), (1000, None), (None, "INR")]:
            sub_dict = json.loads(json.dumps(payload["submission"]))
            sub_dict["context"]["amount_minor"] = bad_amount
            sub_dict["context"]["currency"] = bad_curr
            with self.assertRaises(SchemaValidationError):
                Submission.from_dict(sub_dict)

    def test_analysis_context_distinguishes_absent_none_from_empty_list(self) -> None:
        ctx = AnalysisContext.from_dict({"execution_mode": "test", "payment_history": []})
        self.assertIsNone(ctx.erp_master_data_events)
        self.assertEqual(ctx.payment_history, [])

        with self.assertRaises(SchemaValidationError):
            AnalysisContext.from_dict({"execution_mode": "production"})

    def test_member1_module_result_validation(self) -> None:
        valid = ModuleResult(
            module_name="message_intelligence",
            status="completed",
            findings=[
                Finding(
                    finding_id="MSG-001",
                    code="SECRET_DISCLOSURE_REQUEST",
                    title="Secret disclosure request detected",
                    severity="CRITICAL",
                    status="FAIL",
                    summary="Message asks recipient to reply with OTP.",
                    observed_value={"secret_types": ["otp"]},
                    expected_or_baseline="No secret disclosure request",
                    source_reference=None,
                    timestamp="2026-12-10T15:00:00Z",
                    module_confidence=None,
                )
            ],
            evidence=[
                Evidence(
                    evidence_id="MSG-EVD-001",
                    evidence_type="derived",
                    description="Matched request_verb:otp rule.",
                    source_type="RULE_ENGINE",
                    source_reference=None,
                    observed_at="2026-12-10T15:00:00Z",
                )
            ],
            missing_information=[],
            model_metadata=None,
        )
        validate_member1_module_result(valid)

        # Disallow Member 2 code in Member 1 result
        bad_code = ModuleResult(
            module_name="message_intelligence",
            status="completed",
            findings=[
                Finding(
                    finding_id="MSG-001",
                    code="ORG_DOMAIN_MISMATCH",
                    title="Wrong owner",
                    severity="HIGH",
                    status="FAIL",
                    summary="Should fail validation.",
                    observed_value=None,
                    expected_or_baseline=None,
                    source_reference=None,
                    timestamp=None,
                    module_confidence=None,
                )
            ],
        )
        with self.assertRaises(SchemaValidationError):
            validate_member1_module_result(bad_code)

        # Failed module must include missing_information and no findings
        with self.assertRaises(SchemaValidationError):
            ModuleResult(module_name="message_intelligence", status="failed", missing_information=[])


if __name__ == "__main__":
    unittest.main()
