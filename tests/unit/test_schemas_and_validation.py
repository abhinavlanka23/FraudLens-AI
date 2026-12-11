"""Unit tests for canonical v1.1 schemas and strict validation (Member 3)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest

from backend.context_loader import exclude_future_events
from backend.schemas import (
    CONTRACT_VERSION,
    AnalysisContext,
    FindingCode,
    FindingStatus,
    ModuleName,
    ModuleResult,
    ModuleStatus,
    Severity,
)
from backend.validation import (
    InputValidationError,
    PayloadTooLargeError,
    parse_raw_json_body,
    validate_analysis_context,
    validate_module_result,
    validate_submission,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _base_submission() -> dict:
    return json.loads((FIXTURES_DIR / "01_otp.json").read_text(encoding="utf-8"))["submission"]


def test_valid_submission_normalizes_offset_to_utc() -> None:
    sub_dict = _base_submission()
    sub_dict["submitted_at"] = "2026-12-10T20:30:00+05:30"
    sub = validate_submission(sub_dict)
    assert sub.submitted_at == "2026-12-10T15:00:00Z"


def test_optional_null_sender_and_context_normalize_to_objects() -> None:
    minimal = {
        "contract_version": "1.1",
        "submission_id": "SUB-MIN-01",
        "submitted_at": "2026-12-10T15:00:00Z",
        "channel": "sms",
        "content": {"body": "Hello"},
        "sender": None,
        "context": None,
        "provenance": {"input_mode": "user_submitted", "is_synthetic_demo": False},
    }
    sub = validate_submission(minimal)
    assert sub.sender.known_sender == "unknown"
    assert sub.context.user_initiated_contact == "unknown"
    assert sub.attachments == []
    assert sub.content.urls == []


def test_rejects_invalid_contract_version_and_unknown_fields() -> None:
    bad_ver = _base_submission()
    bad_ver["contract_version"] = "1.0"
    with pytest.raises(InputValidationError):
        validate_submission(bad_ver)

    extra_field = _base_submission()
    extra_field["unexpected_key"] = "nope"
    with pytest.raises(InputValidationError):
        validate_submission(extra_field)


def test_rejects_invalid_enums_and_malformed_timestamps() -> None:
    bad_enum = _base_submission()
    bad_enum["channel"] = "telegram"
    with pytest.raises(InputValidationError):
        validate_submission(bad_enum)

    naive_ts = _base_submission()
    naive_ts["submitted_at"] = "2026-12-10T15:00:00"
    with pytest.raises(InputValidationError):
        validate_submission(naive_ts)

    bad_ts = _base_submission()
    bad_ts["submitted_at"] = "not-a-timestamp"
    with pytest.raises(InputValidationError):
        validate_submission(bad_ts)


def test_rejects_float_negative_unpaired_money_and_bad_currency() -> None:
    float_money = _base_submission()
    float_money["context"]["amount_minor"] = 100.5
    float_money["context"]["currency"] = "INR"
    with pytest.raises(InputValidationError):
        validate_submission(float_money)

    neg_money = _base_submission()
    neg_money["context"]["amount_minor"] = -10
    neg_money["context"]["currency"] = "INR"
    with pytest.raises(InputValidationError):
        validate_submission(neg_money)

    unpaired = _base_submission()
    unpaired["context"]["amount_minor"] = 1000
    unpaired["context"]["currency"] = None
    with pytest.raises(InputValidationError):
        validate_submission(unpaired)

    bad_curr = _base_submission()
    bad_curr["context"]["amount_minor"] = 1000
    bad_curr["context"]["currency"] = "XYZ"
    with pytest.raises(InputValidationError):
        validate_submission(bad_curr)


def test_rejects_oversized_strings_requests_arrays_and_attachments() -> None:
    big_str = _base_submission()
    big_str["content"]["body"] = "A" * 65_537
    with pytest.raises(InputValidationError):
        validate_submission(big_str)

    big_arr = _base_submission()
    big_arr["content"]["urls"] = ["https://example.invalid"] * 1001
    with pytest.raises(InputValidationError):
        validate_submission(big_arr)

    bad_att = _base_submission()
    bad_att["attachments"] = ["invoice.pdf"]
    with pytest.raises(InputValidationError):
        validate_submission(bad_att)

    oversized_bytes = b'{"a":"' + (b"x" * 1_048_580) + b'"}'
    with pytest.raises(PayloadTooLargeError):
        parse_raw_json_body(oversized_bytes)


def test_finding_ownership_severity_status_and_duplicate_ids() -> None:
    # Wrong module owning a finding code
    bad_owner = {
        "contract_version": CONTRACT_VERSION,
        "module_name": ModuleName.SENDER_INTELLIGENCE.value,
        "status": ModuleStatus.COMPLETED.value,
        "findings": [
            {
                "finding_id": "SEND-001",
                "code": FindingCode.NEW_BENEFICIARY.value,
                "title": "Wrong owner",
                "severity": Severity.HIGH.value,
                "status": FindingStatus.FAIL.value,
                "summary": "Owned by financial_intelligence, not sender_intelligence.",
                "observed_value": None,
                "expected_or_baseline": None,
                "source_reference": None,
                "timestamp": None,
                "module_confidence": None,
            }
        ],
        "evidence": [],
        "missing_information": [],
        "model_metadata": None,
    }
    with pytest.raises(Exception):
        validate_module_result(bad_owner, ModuleName.SENDER_INTELLIGENCE)

    # Wrong severity for PASS
    bad_sev = copy.deepcopy(bad_owner)
    bad_sev["module_name"] = ModuleName.FINANCIAL_INTELLIGENCE.value
    bad_sev["findings"][0]["status"] = FindingStatus.PASS.value
    bad_sev["findings"][0]["severity"] = Severity.HIGH.value
    with pytest.raises(Exception):
        validate_module_result(bad_sev, ModuleName.FINANCIAL_INTELLIGENCE)

    # Duplicate finding IDs
    dup_ids = copy.deepcopy(bad_owner)
    dup_ids["module_name"] = ModuleName.FINANCIAL_INTELLIGENCE.value
    dup_ids["findings"].append(copy.deepcopy(dup_ids["findings"][0]))
    with pytest.raises(Exception):
        validate_module_result(dup_ids, ModuleName.FINANCIAL_INTELLIGENCE)


def test_context_null_vs_empty_conflicting_duplicates_and_future_events() -> None:
    ctx = validate_analysis_context({"execution_mode": "demo", "payment_history": []})
    assert ctx.mailbox_events is None
    assert ctx.payment_history == []

    # Conflicting duplicate event_id
    ev1 = {
        "event_id": "SE-001",
        "event_type": "LOGIN_SUCCESS",
        "actor_id": "SENDER-01",
        "occurred_at": "2026-12-10T09:05:00Z",
        "ip_address": "203.0.113.10",
        "device_id": "DEVICE-NEW",
        "device_known": "no",
        "geo_context": "unknown",
        "source_type": "SYNTHETIC_DEMO",
        "source_reference": "IDP-LOG-001",
    }
    ev2 = dict(ev1)
    ev2["device_id"] = "DEVICE-OTHER"
    with pytest.raises(InputValidationError):
        validate_analysis_context({"session_events": [ev1, ev2], "execution_mode": "demo"})

    # Future event exclusion
    future_ev = dict(ev1)
    future_ev["event_id"] = "SE-002"
    future_ev["occurred_at"] = "2026-12-10T16:00:00Z"
    ctx_with_future = validate_analysis_context({"session_events": [ev1, future_ev], "execution_mode": "demo"})
    filtered = exclude_future_events(ctx_with_future, "2026-12-10T15:00:00Z")
    assert len(filtered.session_events or []) == 1
    assert filtered.session_events[0].event_id == "SE-001"
