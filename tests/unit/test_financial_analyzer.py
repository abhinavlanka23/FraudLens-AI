"""Unit tests for financial_intelligence (`ml_engine/financial_analyzer.py`) and
shared fixtures end-to-end across Member 1's two adapters.
"""

from copy import deepcopy
from pathlib import Path
import json
import unittest

from ml_engine.financial_analyzer import analyze as analyze_financial
from ml_engine.message_analyzer import analyze as analyze_message
from ml_engine.schemas_m1 import (
    MEMBER_1_CODE_MODULE_MAP,
    AnalysisContext,
    Submission,
    validate_member1_module_result,
)


FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _make_paid_record(
    payment_id: str,
    *,
    vendor_id: str = "VENDOR-101",
    invoice_id: str = "INV-HIST",
    beneficiary_id: str = "BEN-001",
    amount_minor: int = 100000,
    currency: str = "INR",
    occurred_at: str = "2026-11-01T10:00:00Z",
    status: str = "PAID",
) -> dict:
    return {
        "payment_id": payment_id,
        "vendor_id": vendor_id,
        "invoice_id": invoice_id,
        "beneficiary_id": beneficiary_id,
        "amount_minor": amount_minor,
        "currency": currency,
        "occurred_at": occurred_at,
        "status": status,
        "source_type": "SYNTHETIC_DEMO",
        "source_reference": f"REF-{payment_id}",
    }


def _verified_erp_base(
    *,
    vendor_id: str = "VENDOR-101",
    beneficiary_id: str = "BEN-001",
    occurred_at: str = "2026-12-01T09:00:00Z",
    verified_at: str = "2026-12-01T10:00:00Z",
) -> dict:
    return {
        "event_id": "ERP-BASE",
        "event_type": "BENEFICIARY_ADDED",
        "vendor_id": vendor_id,
        "occurred_at": occurred_at,
        "field_name": "beneficiary_id",
        "old_value_reference": None,
        "new_value_reference": beneficiary_id,
        "changed_by": "USER-07",
        "independently_verified": "yes",
        "source_type": "SYNTHETIC_DEMO",
        "source_reference": "ERP-BASE",
        "verified_at": verified_at,
        "verification_method": "out_of_band_known_contact",
        "verification_reference": "VERIFY-001",
    }


class TestSharedFixturesEndToEndMember1(unittest.TestCase):
    def test_all_five_shared_fixtures_with_both_member1_adapters(self) -> None:
        fixture_names = [
            "01_otp.json",
            "02_new_beneficiary.json",
            "03_duplicate.json",
            "04_mailbox_session.json",
            "05_benign.json",
        ]
        for fname in fixture_names:
            with self.subTest(fixture=fname):
                payload = json.loads((FIXTURES_DIR / fname).read_text(encoding="utf-8"))
                sub = Submission.from_dict(payload["submission"])
                ctx = AnalysisContext.from_dict(payload["analysis_context"])
                expected = payload["expected"]

                msg_res = analyze_message(sub, ctx)
                fin_res = analyze_financial(sub, ctx)
                validate_member1_module_result(msg_res)
                validate_member1_module_result(fin_res)

                all_findings = msg_res.findings + fin_res.findings
                fail_codes = {f.code for f in all_findings if f.status == "FAIL"}
                unknown_codes = {f.code for f in all_findings if f.status == "UNKNOWN"}

                # Check every Member-1-owned expected FAIL and UNKNOWN code
                m1_expected_fails = {
                    code
                    for code in expected["required_fail_codes"]
                    if code in MEMBER_1_CODE_MODULE_MAP
                }
                m1_expected_unknowns = {
                    code
                    for code in expected["required_unknown_codes"]
                    if code in MEMBER_1_CODE_MODULE_MAP
                }
                self.assertTrue(
                    m1_expected_fails.issubset(fail_codes),
                    msg=f"{fname}: expected {m1_expected_fails} in {fail_codes}",
                )
                self.assertTrue(
                    m1_expected_unknowns.issubset(unknown_codes),
                    msg=f"{fname}: expected {m1_expected_unknowns} in {unknown_codes}",
                )

                if fname in ("01_otp.json", "05_benign.json"):
                    self.assertEqual(fin_res.status, "completed")
                    self.assertEqual(fin_res.findings, [])
                if fname == "02_new_beneficiary.json":
                    self.assertIn("NEW_BENEFICIARY", fail_codes)
                    self.assertIn("INSUFFICIENT_HISTORY", unknown_codes)
                    self.assertIn(
                        "Independent verification result not supplied.",
                        fin_res.missing_information,
                    )
                if fname == "03_duplicate.json":
                    self.assertIn("DUPLICATE_INVOICE", fail_codes)
                    self.assertNotIn("NEW_BENEFICIARY", fail_codes)
                if fname == "04_mailbox_session.json":
                    # Member 1 should NOT emit Member 2 failures; BEN-001 matches ERP-BASE
                    self.assertEqual(fail_codes, set())


class TestFinancialAnalyzerEdgeCases(unittest.TestCase):
    def _base_financial_fixture(self) -> tuple[dict, dict]:
        payload = json.loads(
            (FIXTURES_DIR / "03_duplicate.json").read_text(encoding="utf-8")
        )
        return payload["submission"], payload["analysis_context"]

    def test_verified_beneficiary_passes_and_future_events_ignored(self) -> None:
        sub, ctx = self._base_financial_fixture()
        ctx["payment_history"] = []
        # Add a future unverified beneficiary change AFTER submitted_at -> must be ignored
        ctx["erp_master_data_events"].append(
            {
                "event_id": "ERP-FUTURE",
                "event_type": "BENEFICIARY_BANK_DETAILS_CHANGED",
                "vendor_id": "VENDOR-101",
                "occurred_at": "2026-12-10T16:00:00Z",
                "field_name": "beneficiary_id",
                "old_value_reference": "BEN-001",
                "new_value_reference": "BEN-999",
                "changed_by": "USER-07",
                "independently_verified": "unknown",
                "source_type": "SYNTHETIC_DEMO",
                "source_reference": "ERP-FUTURE",
                "verified_at": None,
                "verification_method": None,
                "verification_reference": None,
            }
        )
        res = analyze_financial(sub, ctx)
        validate_member1_module_result(res)
        by_code = {f.code: f for f in res.findings}
        self.assertEqual(by_code["NEW_BENEFICIARY"].status, "PASS")
        self.assertEqual(by_code["NEW_BENEFICIARY"].severity, "INFO")

    def test_reverted_unverified_beneficiary_still_fails(self) -> None:
        sub, ctx = self._base_financial_fixture()
        ctx["payment_history"] = []
        ctx["erp_master_data_events"].extend(
            [
                {
                    "event_id": "ERP-002",
                    "event_type": "BENEFICIARY_BANK_DETAILS_CHANGED",
                    "vendor_id": "VENDOR-101",
                    "occurred_at": "2026-12-05T10:00:00Z",
                    "field_name": "beneficiary_id",
                    "old_value_reference": "BEN-001",
                    "new_value_reference": "BEN-002",
                    "changed_by": "USER-07",
                    "independently_verified": "unknown",
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "ERP-002",
                    "verified_at": None,
                    "verification_method": None,
                    "verification_reference": None,
                },
                {
                    "event_id": "ERP-003",
                    "event_type": "BENEFICIARY_BANK_DETAILS_CHANGED",
                    "vendor_id": "VENDOR-101",
                    "occurred_at": "2026-12-06T10:00:00Z",
                    "field_name": "beneficiary_id",
                    "old_value_reference": "BEN-002",
                    "new_value_reference": "BEN-001",
                    "changed_by": "USER-07",
                    "independently_verified": "unknown",
                    "source_type": "SYNTHETIC_DEMO",
                    "source_reference": "ERP-003",
                    "verified_at": None,
                    "verification_method": None,
                    "verification_reference": None,
                },
            ]
        )
        res = analyze_financial(sub, ctx)
        by_code = {f.code: f for f in res.findings}
        self.assertEqual(by_code["NEW_BENEFICIARY"].status, "FAIL")
        self.assertEqual(by_code["NEW_BENEFICIARY"].severity, "HIGH")

    def test_no_baseline_unverified_add_fails_while_no_events_is_unknown(self) -> None:
        sub, ctx = self._base_financial_fixture()
        ctx["payment_history"] = []
        # No events -> UNKNOWN
        ctx["erp_master_data_events"] = []
        res_unknown = analyze_financial(sub, ctx)
        self.assertEqual(
            {f.code: f.status for f in res_unknown.findings}["NEW_BENEFICIARY"],
            "UNKNOWN",
        )

        # Unverified add of requested beneficiary without baseline -> FAIL
        ctx["erp_master_data_events"] = [
            {
                "event_id": "ERP-UNV",
                "event_type": "BENEFICIARY_ADDED",
                "vendor_id": "VENDOR-101",
                "occurred_at": "2026-12-09T10:00:00Z",
                "field_name": "beneficiary_id",
                "old_value_reference": None,
                "new_value_reference": "BEN-001",
                "changed_by": "USER-07",
                "independently_verified": "unknown",
                "source_type": "SYNTHETIC_DEMO",
                "source_reference": "ERP-UNV",
                "verified_at": None,
                "verification_method": None,
                "verification_reference": None,
            }
        ]
        res_fail = analyze_financial(sub, ctx)
        self.assertEqual(
            {f.code: f.status for f in res_fail.findings}["NEW_BENEFICIARY"],
            "FAIL",
        )

    def test_conflicting_same_time_verifications_yield_unknown(self) -> None:
        sub, ctx = self._base_financial_fixture()
        ctx["payment_history"] = []
        ev1 = _verified_erp_base(beneficiary_id="BEN-001")
        ev2 = deepcopy(ev1)
        ev2["event_id"] = "ERP-BASE-2"
        ev2["new_value_reference"] = "BEN-002"
        ctx["erp_master_data_events"] = [ev1, ev2]
        res = analyze_financial(sub, ctx)
        self.assertEqual(
            {f.code: f.status for f in res.findings}["NEW_BENEFICIARY"],
            "UNKNOWN",
        )

    def test_duplicate_invoice_edge_cases(self) -> None:
        sub, ctx = self._base_financial_fixture()
        # Same invoice, different vendor -> PASS
        ctx_diff_vendor = deepcopy(ctx)
        ctx_diff_vendor["payment_history"][0]["vendor_id"] = "VENDOR-999"
        res_diff = analyze_financial(sub, ctx_diff_vendor)
        self.assertEqual(
            {f.code: f.status for f in res_diff.findings}["DUPLICATE_INVOICE"],
            "PASS",
        )

        # Matching claimed_transaction_id excluded -> PASS
        sub_self_tx = deepcopy(sub)
        sub_self_tx["context"]["claimed_transaction_id"] = "PAY-001"
        res_self = analyze_financial(sub_self_tx, ctx)
        self.assertEqual(
            {f.code: f.status for f in res_self.findings}["DUPLICATE_INVOICE"],
            "PASS",
        )

        # Case/whitespace normalized invoice -> FAIL
        sub_ws = deepcopy(sub)
        sub_ws["context"]["invoice_id"] = "  inv-104  "
        res_ws = analyze_financial(sub_ws, ctx)
        self.assertEqual(
            {f.code: f.status for f in res_ws.findings}["DUPLICATE_INVOICE"],
            "FAIL",
        )

        # Future payment excluded -> PASS
        ctx_future = deepcopy(ctx)
        ctx_future["payment_history"][0]["occurred_at"] = "2026-12-10T16:00:00Z"
        res_future = analyze_financial(sub, ctx_future)
        self.assertEqual(
            {f.code: f.status for f in res_future.findings}["DUPLICATE_INVOICE"],
            "PASS",
        )

        # Absent payment_history (None) -> UNKNOWN
        ctx_none = deepcopy(ctx)
        ctx_none["payment_history"] = None
        res_none = analyze_financial(sub, ctx_none)
        self.assertEqual(
            {f.code: f.status for f in res_none.findings}["DUPLICATE_INVOICE"],
            "UNKNOWN",
        )

        # Conflicting duplicate payment_id -> failed ModuleResult
        ctx_conflict = deepcopy(ctx)
        dup_bad = deepcopy(ctx_conflict["payment_history"][0])
        dup_bad["amount_minor"] = 999999
        ctx_conflict["payment_history"].append(dup_bad)
        res_conflict = analyze_financial(sub, ctx_conflict)
        validate_member1_module_result(res_conflict)
        self.assertEqual(res_conflict.status, "failed")
        self.assertEqual(res_conflict.findings, [])

    def test_amount_anomaly_robust_z_and_mad_zero_and_zero_median(self) -> None:
        sub, ctx = self._base_financial_fixture()
        sub["context"]["invoice_id"] = "INV-NEW"
        # 5 prior PAID records around 100,000 with non-zero MAD (amounts: 90k, 95k, 100k, 105k, 110k -> med=100k, MAD=5k)
        ctx["payment_history"] = [
            _make_paid_record("P1", amount_minor=90000, occurred_at="2026-11-01T10:00:00Z"),
            _make_paid_record("P2", amount_minor=95000, occurred_at="2026-11-05T10:00:00Z"),
            _make_paid_record("P3", amount_minor=100000, occurred_at="2026-11-10T10:00:00Z"),
            _make_paid_record("P4", amount_minor=105000, occurred_at="2026-11-15T10:00:00Z"),
            _make_paid_record("P5", amount_minor=110000, occurred_at="2026-11-20T10:00:00Z"),
        ]

        # Normal amount -> PASS
        sub_ok = deepcopy(sub)
        sub_ok["context"]["amount_minor"] = 108000
        res_ok = analyze_financial(sub_ok, ctx)
        amt_ok = [f for f in res_ok.findings if f.code == "AMOUNT_ANOMALY" and f.observed_value["metric"] == "amount"][0]
        self.assertEqual(amt_ok.status, "PASS")

        # Spike -> z = 0.6745 * |200000 - 100000| / 5000 = 13.49 > 3.5 -> FAIL
        sub_spike = deepcopy(sub)
        sub_spike["context"]["amount_minor"] = 200000
        res_spike = analyze_financial(sub_spike, ctx)
        amt_spike = [f for f in res_spike.findings if f.code == "AMOUNT_ANOMALY" and f.observed_value["metric"] == "amount"][0]
        self.assertEqual(amt_spike.status, "FAIL")
        self.assertEqual(amt_spike.severity, "MEDIUM")

        # MAD == 0: 5 identical payments of 100,000
        ctx_mad0 = deepcopy(ctx)
        ctx_mad0["payment_history"] = [
            _make_paid_record(f"M{i}", amount_minor=100000, occurred_at=f"2026-11-0{i+1}T10:00:00Z")
            for i in range(5)
        ]
        sub_mad0_pass = deepcopy(sub)
        sub_mad0_pass["context"]["amount_minor"] = 140000  # +40% <= 50% -> PASS
        res_mad0_pass = analyze_financial(sub_mad0_pass, ctx_mad0)
        amt_m0p = [f for f in res_mad0_pass.findings if f.code == "AMOUNT_ANOMALY" and f.observed_value["metric"] == "amount"][0]
        self.assertEqual(amt_m0p.status, "PASS")

        sub_mad0_fail = deepcopy(sub)
        sub_mad0_fail["context"]["amount_minor"] = 160000  # +60% > 50% -> FAIL
        res_mad0_fail = analyze_financial(sub_mad0_fail, ctx_mad0)
        amt_m0f = [f for f in res_mad0_fail.findings if f.code == "AMOUNT_ANOMALY" and f.observed_value["metric"] == "amount"][0]
        self.assertEqual(amt_m0f.status, "FAIL")

        # Zero median -> UNKNOWN
        ctx_zero = deepcopy(ctx)
        ctx_zero["payment_history"] = [
            _make_paid_record(f"Z{i}", amount_minor=0, occurred_at=f"2026-11-0{i+1}T10:00:00Z")
            for i in range(5)
        ]
        res_zero = analyze_financial(sub_ok, ctx_zero)
        amt_zero = [f for f in res_zero.findings if f.code == "AMOUNT_ANOMALY" and f.observed_value["metric"] == "amount"][0]
        self.assertEqual(amt_zero.status, "UNKNOWN")

    def test_frequency_anomaly_7_day_window_spike(self) -> None:
        sub, ctx = self._base_financial_fixture()
        sub["context"]["invoice_id"] = "INV-FREQ"
        sub["context"]["amount_minor"] = 100000
        # submitted_at = 2026-12-10T15:00:00Z
        # 4 preceding 7-day windows: 1 payment per window -> median = 1
        # Current 7-day window (2026-12-03T15:00:00Z .. 2026-12-10T15:00:00Z]: 3 payments (> 2*1 and >= 3)
        ctx["payment_history"] = [
            _make_paid_record("W4", amount_minor=100000, occurred_at="2026-11-07T10:00:00Z"),
            _make_paid_record("W3", amount_minor=100000, occurred_at="2026-11-14T10:00:00Z"),
            _make_paid_record("W2", amount_minor=100000, occurred_at="2026-11-21T10:00:00Z"),
            _make_paid_record("W1", amount_minor=100000, occurred_at="2026-11-28T10:00:00Z"),
            _make_paid_record("C1", amount_minor=100000, occurred_at="2026-12-05T10:00:00Z"),
            _make_paid_record("C2", amount_minor=100000, occurred_at="2026-12-07T10:00:00Z"),
            _make_paid_record("C3", amount_minor=100000, occurred_at="2026-12-09T10:00:00Z"),
        ]
        res = analyze_financial(sub, ctx)
        validate_member1_module_result(res)
        self.assertEqual(res.status, "completed")

        freq_findings = [
            f
            for f in res.findings
            if f.code == "AMOUNT_ANOMALY"
            and isinstance(f.observed_value, dict)
            and f.observed_value.get("metric") == "frequency"
        ]
        self.assertEqual(len(freq_findings), 1)
        self.assertEqual(freq_findings[0].status, "FAIL")
        self.assertEqual(freq_findings[0].severity, "MEDIUM")
        self.assertEqual(freq_findings[0].observed_value["current_7d_count"], 3)

    def test_payment_request_with_missing_fields_graceful_partial(self) -> None:
        sub, ctx = self._base_financial_fixture()
        sub["channel"] = "payment_request"
        sub["context"] = {
            "user_initiated_contact": "unknown",
            "expected_communication": "unknown",
            "claimed_transaction_id": None,
            "vendor_id": None,
            "invoice_id": None,
            "beneficiary_id": None,
            "amount_minor": None,
            "currency": None,
        }
        res = analyze_financial(sub, ctx)
        validate_member1_module_result(res)
        self.assertEqual(res.status, "partial")
        self.assertTrue(len(res.missing_information) >= 1)


if __name__ == "__main__":
    unittest.main()
