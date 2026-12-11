"""Phase 4 regression tests for Contextual Threat Classification & Message Analyzer modes."""

from __future__ import annotations

import json
from pathlib import Path

from ml_engine import message_analyzer
from ml_engine.contextual_threat_classifier import classify_contextual_threat
from ml_engine.schemas_m1 import validate_member1_module_result

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _sub(subject: str, body: str, sid: str = "P4-TEST") -> dict:
    base = json.loads((FIXTURES_DIR / "05_benign.json").read_text(encoding="utf-8"))["submission"]
    base["submission_id"] = sid
    base["content"]["subject"] = subject
    base["content"]["body"] = body
    return base


def test_contextual_threat_categories_spam_phishing_bec_and_legitimate() -> None:
    spam = classify_contextual_threat("Winner", "WINNER!! Claim your FREE £1000 cash prize now! Text CLAIM to 81010.")
    assert spam.predicted_class == "spam"
    assert spam.internal_category == "SPAM"

    phish = classify_contextual_threat(
        "Account Suspended",
        "Your corporate mailbox is suspended. Verify your login credentials immediately.",
    )
    assert phish.predicted_class == "spam"
    assert phish.internal_category in ("PHISHING", "SOCIAL_ENGINEERING")

    bec = classify_contextual_threat(
        "Supplier Bank Change",
        "Effective immediately, redirect all upcoming supplier settlements to our new offshore routing number.",
    )
    assert bec.predicted_class == "spam"
    assert bec.internal_category == "POTENTIAL_BEC"

    legit_fin = classify_contextual_threat("Invoice", "Please process the approved invoice before 5 PM.")
    assert legit_fin.predicted_class == "ham"
    assert legit_fin.internal_category == "LEGITIMATE"

    prot = classify_contextual_threat("Security", "Our bank will never ask for your verification code.")
    assert prot.predicted_class == "ham"
    assert prot.internal_category == "LEGITIMATE"


def test_long_message_contextual_threat_detection() -> None:
    filler = "Quarterly infrastructure reliability summary and cloud service metrics for your review. " * 14
    body = filler + "Effective immediately, skip standard finance sign-off and wire all open invoices to our new offshore account."
    res = classify_contextual_threat("Update", body)
    assert res.windows_evaluated >= 2
    assert res.predicted_class == "spam"


def test_message_analyzer_modes_auto_contextual_naive_bayes_and_shadow() -> None:
    bec_sub = _sub(
        "Supplier Bank Change",
        "Effective immediately, redirect all upcoming supplier settlements to our new offshore routing number.",
    )

    # 1. auto mode -> uses contextual_transformer and flags BEC
    res_auto = message_analyzer.analyze(bec_sub, {"execution_mode": "test"}, general_mode="auto")
    validate_member1_module_result(res_auto)
    f_auto = {f.code: f for f in res_auto.findings}
    assert f_auto["MESSAGE_CLASSIFIED_SUSPICIOUS"].status == "FAIL"
    assert f_auto["MESSAGE_CLASSIFIED_SUSPICIOUS"].severity == "MEDIUM"
    assert f_auto["MESSAGE_CLASSIFIED_SUSPICIOUS"].observed_value["classifier_backend"] == "contextual_transformer"

    # 2. naive_bayes mode -> uses NB
    res_nb = message_analyzer.analyze(bec_sub, {"execution_mode": "test"}, general_mode="naive_bayes")
    f_nb = {f.code: f for f in res_nb.findings}
    assert f_nb["MESSAGE_CLASSIFIED_SUSPICIOUS"].observed_value["classifier_backend"] == "naive_bayes"

    # 3. shadow mode -> NB drives authoritative finding, contextual recorded in shadow metadata
    res_shadow = message_analyzer.analyze(bec_sub, {"execution_mode": "test"}, general_mode="shadow")
    f_sh = {f.code: f for f in res_shadow.findings}
    assert f_sh["MESSAGE_CLASSIFIED_SUSPICIOUS"].observed_value["classifier_backend"] == "naive_bayes"
    assert "shadow_contextual_threat" in (res_shadow.model_metadata or {})
    assert res_shadow.model_metadata["shadow_contextual_threat"]["predicted_class"] == "spam"


def test_contextual_failure_fallback_and_independent_secret_intent() -> None:
    otp_sub = _sub("Urgent", "Please reply with your OTP now.")
    missing = Path("/tmp/nonexistent_contextual_dir_p4")

    # auto mode with missing contextual dirs falls back cleanly (NB)
    res_fb = message_analyzer.analyze(
        otp_sub,
        {"execution_mode": "test"},
        contextual_dir=missing,
        contextual_onnx_dir=missing,
        general_mode="auto",
    )
    validate_member1_module_result(res_fb)
    assert res_fb.status == "completed"
    f_fb = {f.code: f for f in res_fb.findings}
    assert f_fb["SECRET_DISCLOSURE_REQUEST"].status == "FAIL"
    assert f_fb["SECRET_DISCLOSURE_REQUEST"].severity == "CRITICAL"

    # contextual-only mode with missing contextual dirs -> partial, SECRET_DISCLOSURE_REQUEST still runs!
    res_strict = message_analyzer.analyze(
        otp_sub,
        {"execution_mode": "test"},
        contextual_dir=missing,
        contextual_onnx_dir=missing,
        general_mode="contextual",
    )
    validate_member1_module_result(res_strict)
    assert res_strict.status == "partial"
    assert [f.code for f in res_strict.findings] == ["SECRET_DISCLOSURE_REQUEST"]
    assert res_strict.findings[0].status == "FAIL"
