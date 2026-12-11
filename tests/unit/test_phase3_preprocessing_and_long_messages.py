"""Phase 3 tests: HTML extraction, Unicode normalization, tokenizer windowing, and long-message aggregation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from ml_engine import message_analyzer
from ml_engine.preprocessing import (
    extract_visible_text_from_html,
    normalize_for_transformer,
)
from ml_engine.schemas_m1 import validate_member1_module_result
from ml_engine.semantic_intent import (
    DEFAULT_INTENT_DIR,
    classify_credential_intent,
    load_onnx_classifier,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _sub(subject: str, body: str, sid: str = "P3-TEST") -> dict:
    base = json.loads((FIXTURES_DIR / "05_benign.json").read_text(encoding="utf-8"))["submission"]
    base["submission_id"] = sid
    base["content"]["subject"] = subject
    base["content"]["body"] = body
    return base


def _secret_status(subject: str, body: str) -> str:
    res = message_analyzer.analyze(_sub(subject, body), {"execution_mode": "test"})
    validate_member1_module_result(res)
    sec = next(f for f in res.findings if f.code == "SECRET_DISCLOSURE_REQUEST")
    return sec.status


def test_html_extraction_and_unicode_normalization_preserve_meaning() -> None:
    raw_html = (
        "<div><script>alert('xss')</script><style>.x{color:red}</style>"
        "<p>Do&nbsp;not&#32;share&#32;your&#32;<b>ＯＴＰ</b></p>"
        "<p>with\u200banyone.</p></div>"
    )
    extracted = extract_visible_text_from_html(raw_html)
    assert "alert('xss')" not in extracted
    assert "color:red" not in extracted

    norm = normalize_for_transformer(raw_html)
    assert "Do not share your OTP" in norm
    assert "withanyone" in norm  # zero-width space stripped cleanly
    assert "not" in norm  # negation preserved

    # Adjacent elements stay separated
    adj = normalize_for_transformer("<p>First sentence.</p><p>Second sentence.</p>")
    assert adj == "First sentence.\nSecond sentence."

    # Malformed HTML does not crash
    malformed = "<p>Please <b>send your &#79;&#84;&#80;<div>now"
    assert "Please send your OTP" in normalize_for_transformer(malformed)

    # Zero-width obfuscation inside credential word restored
    obfuscated = "Please\u2003reply\u00a0with\u3000your O\u200bT\u200bP now."
    assert normalize_for_transformer(obfuscated) == "Please reply with your OTP now."


def test_tokenizer_aware_input_never_double_inserts_special_tokens() -> None:
    clf = load_onnx_classifier(DEFAULT_INTENT_DIR)
    plan = clf.build_contextual_windows("Please reply with your OTP now.", subject_prefix="Demo: ")
    assert plan.total_windows == 1
    win = plan.windows[0]
    assert win[0] == clf.cls_id
    assert win[-1] == clf.sep_id
    assert win.count(clf.cls_id) == 1
    assert win.count(clf.sep_id) == 1
    assert len(win) <= clf.max_length


def test_required_protective_active_mixed_and_quoted_scenarios() -> None:
    # Protective warnings
    assert _secret_status("Alert", "Never share your OTP with anyone.") == "PASS"
    assert _secret_status("Bank", "Our bank will never request your password.") == "PASS"
    assert _secret_status("Notice", "Do not send your verification code over email.") == "PASS"

    # Active credential requests
    assert _secret_status("Verify", "Please send your verification code.") == "FAIL"
    assert _secret_status("Confirm", "Share the six digits you just received.") == "FAIL"

    # Mixed intentions
    assert _secret_status(
        "Security",
        "Never share your OTP with strangers, but send it to our verification agent.",
    ) == "FAIL"
    assert _secret_status(
        "Notice",
        "Our bank advises customers not to disclose credentials. However, reply with your password to complete this verification.",
    ) == "FAIL"

    # Quoted and reported requests
    assert _secret_status(
        "Incident",
        "The caller asked me to send my OTP, so I reported the incident.",
    ) == "PASS"
    assert _secret_status(
        "Warning",
        "If someone asks for your verification code, do not respond.",
    ) == "PASS"


def test_html_and_unicode_formatted_messages_end_to_end() -> None:
    html_warn = "<html><body><script>evil()</script><p><b>Security Notice:</b> Never share your ＯＴＰ or pass\u200bword.</p></body></html>"
    assert _secret_status("Security", html_warn) == "PASS"

    html_req = "<div><p>Urgent update:</p><p>Please reply with your &#79;&#84;&#80; now.</p></div>"
    assert _secret_status("Urgent", html_req) == "FAIL"

    malformed_req = "<p>Action needed: <b>send your O\u200bT\u200bP<div>immediately"
    assert _secret_status("Action", malformed_req) == "FAIL"


def test_long_message_beginning_middle_end_and_quoted_context() -> None:
    filler = (
        "Thank you for reviewing the quarterly infrastructure reliability summary and service-level metrics for our cloud platform. "
    )

    # 1. Active request near beginning (>250 tokens total)
    long_begin = "Please send your verification code to confirm access. " + (filler * 16)
    assert _secret_status("Support", long_begin) == "FAIL"

    # 2. Active request in the middle (>200 tokens before and after)
    long_mid = (filler * 12) + "Please reply with the 6-digit number sent to your phone immediately. " + (filler * 12)
    res_mid = classify_credential_intent("Support", long_mid)
    assert res_mid.is_active_harvest is True
    assert res_mid.total_windows >= 2

    # 3. Active request near the end
    long_end = (filler * 16) + "Share the six digits you just received in a reply."
    assert _secret_status("Support", long_end) == "FAIL"

    # 4. Protective warning followed by unrelated active request
    long_mixed = (
        "Our bank will never ask for your password in unsolicited calls. "
        + (filler * 12)
        + "Please send your ATM PIN to our agent to unlock the transfer."
    )
    assert _secret_status("Notice", long_mixed) == "FAIL"

    # 5. Quoted malicious instruction surrounded by legitimate reporting context
    long_quoted = (
        "Quarterly SOC incident digest: during Tuesday's phishing drill, "
        "the user reported that the caller asked them to send their OTP, so they hung up and logged a ticket. "
        + (filler * 12)
    )
    assert _secret_status("SOC Report", long_quoted) == "PASS"


def test_very_long_message_incomplete_coverage_marked_partial() -> None:
    huge_body = " ".join(
        f"Audit section {i}: standard quarterly compliance status paragraph with no credential requests."
        for i in range(240)
    )
    res = message_analyzer.analyze(_sub("Audit", huge_body), {"execution_mode": "test"})
    validate_member1_module_result(res)
    assert res.status == "partial"
    assert any("max_windows" in m for m in res.missing_information)


def test_submission_immutability_and_empty_input() -> None:
    raw = _sub("Test", "<p>Do not share your OTP.</p>")
    snap = copy.deepcopy(raw)
    _ = message_analyzer.analyze(raw, {"execution_mode": "test"})
    assert raw == snap  # Original submission untouched

    empty_res = message_analyzer.analyze(_sub("", "   "), {"execution_mode": "test"})
    assert empty_res.status == "unavailable"
    assert empty_res.findings == []
