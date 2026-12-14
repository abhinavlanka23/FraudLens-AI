"""Regression tests for Semantic Intent Intelligence Upgrade (Phase 2)."""

from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient

from backend.api import create_app
from ml_engine import message_analyzer
from ml_engine.schemas_m1 import validate_member1_module_result

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _sub(subject: str, body: str, sid: str = "SEM-TEST") -> dict:
    base = json.loads((FIXTURES_DIR / "05_benign.json").read_text(encoding="utf-8"))["submission"]
    base["submission_id"] = sid
    base["content"]["subject"] = subject
    base["content"]["body"] = body
    return base


def test_protective_warnings_and_negation_do_not_trigger_pol_002() -> None:
    client = TestClient(create_app())
    warnings = [
        "Do not send your OTP.",
        "Avoid sharing your OTP or password with anyone.",
        "Warning: if someone asks you to send your OTP, do not reply.",
        "We will never ask you to provide your password, so ignore anyone asking you to send your password.",
    ]
    for idx, body in enumerate(warnings):
        resp = client.post("/api/v1/analyze", json=_sub("Security", body, f"PROT-{idx}"))
        assert resp.status_code == 200
        rep = resp.json()
        assert "POL-002" not in rep["policy_triggers"], f"False POL-002 on: {body}"
        msg_mod = next(m for m in rep["module_results"] if m["module_name"] == "message_intelligence")
        sec = next(f for f in msg_mod["findings"] if f["code"] == "SECRET_DISCLOSURE_REQUEST")
        assert sec["status"] == "PASS", f"Expected PASS on protective warning: {body}"


def test_indirect_and_coreference_requests_trigger_critical_fail_and_pol_002() -> None:
    client = TestClient(create_app())
    indirect_cases = [
        "Read back the temporary digits from your authenticator app to proceed.",
        "Our agent needs the numbers that popped up on your screen right now.",
        "Your OTP just arrived via SMS. Forward it to our support desk immediately.",
        "Reply with the 6-digit number we just sent to your phone.",
    ]
    for idx, body in enumerate(indirect_cases):
        resp = client.post("/api/v1/analyze", json=_sub("Verification", body, f"IND-{idx}"))
        assert resp.status_code == 200
        rep = resp.json()
        assert "POL-002" in rep["policy_triggers"], f"Missed POL-002 on: {body}"
        assert rep["overall_outcome"] == "HIGH_RISK"


def test_mixed_protective_and_malicious_clauses_cannot_suppress_harvest() -> None:
    res = message_analyzer.analyze(
        _sub("Notice", "Never share your OTP with strangers and send your OTP to us right now."),
        {"execution_mode": "test"},
    )
    validate_member1_module_result(res)
    by_code = {f.code: f for f in res.findings}
    assert by_code["SECRET_DISCLOSURE_REQUEST"].status == "FAIL"
    assert by_code["SECRET_DISCLOSURE_REQUEST"].severity == "CRITICAL"


def test_quoted_reported_and_neutral_notifications_pass() -> None:
    cases = [
        ("Alert", "Your OTP has expired."),
        ("Incident", "The caller asked me to send my OTP."),
        ("SOC Note", "The user said the phishing email wrote: 'Send your OTP immediately.'"),
    ]
    for subj, body in cases:
        res = message_analyzer.analyze(_sub(subj, body), {"execution_mode": "test"})
        by_code = {f.code: f for f in res.findings}
        assert by_code["SECRET_DISCLOSURE_REQUEST"].status == "PASS", f"False FAIL on: {body}"


def test_long_message_sliding_window_detects_harvest_near_end() -> None:
    padding = "Thank you for contacting our billing department regarding your recent subscription renewal. " * 12
    body = padding + "Please reply with the 6-digit number sent to your mobile so we can complete the adjustment."
    res = message_analyzer.analyze(_sub("Support", body), {"execution_mode": "test"})
    by_code = {f.code: f for f in res.findings}
    assert by_code["SECRET_DISCLOSURE_REQUEST"].status == "FAIL"


def test_fallbacks_when_onnx_artifacts_unavailable() -> None:
    sub = _sub("Urgent", "Please reply with your OTP now.")
    missing = Path("/tmp/nonexistent_fraudlens_artifact")

    # 1. Missing ONNX intent dir -> falls back to deterministic regex
    res_intent_fb = message_analyzer.analyze(sub, {"execution_mode": "test"}, intent_dir=missing)
    by_code = {f.code: f for f in res_intent_fb.findings}
    assert by_code["SECRET_DISCLOSURE_REQUEST"].status == "FAIL"
    assert by_code["SECRET_DISCLOSURE_REQUEST"].observed_value.get("fallback_mode") == "deterministic_rules"

    # 2. Missing contextual + ONNX general dir -> falls back to Multinomial Naive Bayes
    res_gen_fb = message_analyzer.analyze(
        sub, {"execution_mode": "test"}, contextual_dir=missing, contextual_onnx_dir=missing, general_dir=missing
    )
    by_code_g = {f.code: f for f in res_gen_fb.findings}
    assert by_code_g["MESSAGE_CLASSIFIED_SUSPICIOUS"].observed_value.get("fallback_mode") == "naive_bayes"

    # 3. Missing ALL general classifiers -> SECRET_DISCLOSURE_REQUEST still runs!
    res_both_missing = message_analyzer.analyze(
        sub, {"execution_mode": "test"}, contextual_dir=missing, contextual_onnx_dir=missing, general_dir=missing, model_path=missing
    )
    assert res_both_missing.status == "partial"
    assert [f.code for f in res_both_missing.findings] == ["SECRET_DISCLOSURE_REQUEST"]
    assert res_both_missing.findings[0].status == "FAIL"


def test_benign_routine_notifications_and_negated_otp_do_not_trigger_false_positives() -> None:
    client = TestClient(create_app())

    # Case 1: Routine monthly account statement email -> LOW_RISK (no POL-002, no spam)
    stmt_body = (
        "Your monthly account statement is now available. Please log in through your usual banking "
        "application to review your recent transactions. Thank you for choosing our services. "
    ) * 3
    stmt_sub = _sub("Routine Account Update", stmt_body.strip(), "REG-STMT-01")
    stmt_sub["sender"] = {
        "sender_id": None,
        "display_name": None,
        "email_address": None,
        "phone_number": None,
        "claimed_organization": None,
        "known_sender": "unknown",
    }
    resp1 = client.post("/api/v1/analyze", json=stmt_sub)
    assert resp1.status_code == 200
    rep1 = resp1.json()
    assert "POL-002" not in rep1["policy_triggers"]
    assert rep1["overall_outcome"] == "LOW_RISK"

    # Case 2: Electricity bill payment receipt SMS -> LOW_RISK (no POL-002)
    elec_sub = _sub(
        "",
        "Your electricity bill payment of INR 1250 has been received successfully. Thank you for using our service.",
        "REG-ELEC-01",
    )
    elec_sub["channel"] = "sms"
    elec_sub["sender"] = {
        "sender_id": "ELEC-003",
        "display_name": "Electricity Services",
        "email_address": None,
        "phone_number": "+91-9000000001",
        "claimed_organization": "Electricity Services",
        "known_sender": "unknown",
    }
    resp2 = client.post("/api/v1/analyze", json=elec_sub)
    assert resp2.status_code == 200
    rep2 = resp2.json()
    assert "POL-002" not in rep2["policy_triggers"]
    assert rep2["overall_outcome"] == "LOW_RISK"

    # Case 4: Payment-link phishing SMS with negated OTP ("don't have to send OTP") -> no POL-002, still flagged suspicious
    scam_sub = _sub(
        "",
        "Your electricity connection will be disconnected today. Pay the pending amount immediately using this link to avoid service termination. You don't have to send OTP which was sent to you.",
        "REG-SCAM-01",
    )
    scam_sub["channel"] = "sms"
    scam_sub["content"]["urls"] = ["https://electricity-payment.example.invalid/pay"]
    scam_sub["sender"] = {
        "sender_id": "UNKNOWN-004",
        "display_name": "Electricity Department",
        "email_address": None,
        "phone_number": "+91-9000000002",
        "claimed_organization": "Electricity Department",
        "known_sender": "yes",
    }
    scam_sub["context"]["amount_minor"] = 125000
    scam_sub["context"]["currency"] = "INR"
    resp4 = client.post("/api/v1/analyze", json=scam_sub)
    assert resp4.status_code == 200
    rep4 = resp4.json()
    assert "POL-002" not in rep4["policy_triggers"]
    msg_mod4 = next(m for m in rep4["module_results"] if m["module_name"] == "message_intelligence")
    by_code4 = {f["code"]: f for f in msg_mod4["findings"]}
    assert by_code4["SECRET_DISCLOSURE_REQUEST"]["status"] == "PASS"
    assert by_code4["MESSAGE_CLASSIFIED_SUSPICIOUS"]["status"] == "FAIL"
