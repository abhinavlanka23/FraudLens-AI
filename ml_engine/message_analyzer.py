"""Message intelligence adapter (Contract v1.1: `message_intelligence`).

Owned by Member 1.
Exposes ``analyze(submission, context) -> ModuleResult`` emitting only:
- ``SECRET_DISCLOSURE_REQUEST`` (CRITICAL on FAIL, POL-002; INFO on PASS)
- ``MESSAGE_CLASSIFIED_SUSPICIOUS`` (MEDIUM on FAIL, context; INFO on PASS)

No raw message text or raw headers are echoed in summaries, evidence, or
observed values (Contract v1.1 Sections B & C3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

from ml_engine.naive_bayes import MultinomialNaiveBayes
from ml_engine.preprocessing import detect_secret_disclosure_request
from ml_engine.schemas_m1 import (
    CONTRACT_VERSION,
    AnalysisContext,
    Channel,
    Evidence,
    EvidenceType,
    Finding,
    FindingStatus,
    ModuleName,
    ModuleResult,
    ModuleStatus,
    Severity,
    Submission,
    coerce_analysis_context,
    coerce_submission,
    validate_member1_module_result,
)
from ml_engine.vectorizer import TextVectorizer


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "data" / "processed" / "nb_spam_model_v1.json"

_TEXT_CHANNELS = frozenset(
    {
        Channel.SMS.value,
        Channel.EMAIL.value,
        Channel.MIXED.value,
    }
)

# Simple mtime-keyed cache so frozen artifact loads once per process
_MODEL_CACHE: dict[tuple[str, int], tuple[TextVectorizer, MultinomialNaiveBayes, str]] = {}


def load_frozen_message_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> tuple[TextVectorizer, MultinomialNaiveBayes, str]:
    """Load frozen TextVectorizer and MultinomialNaiveBayes from JSON artifact."""
    path = Path(model_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frozen model artifact not found: {path}")

    stat = path.stat()
    cache_key = (str(path), stat.st_mtime_ns)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    payload = json.loads(path.read_text(encoding="utf-8"))
    vectorizer = TextVectorizer.from_dict(payload["vectorizer"])
    model = MultinomialNaiveBayes.from_dict(payload["naive_bayes"])
    model_version = str(payload.get("model_version") or model.model_version)

    # Keep cache bounded to latest loaded entry per path
    stale_keys = [k for k in _MODEL_CACHE if k[0] == str(path)]
    for k in stale_keys:
        del _MODEL_CACHE[k]
    _MODEL_CACHE[cache_key] = (vectorizer, model, model_version)
    return vectorizer, model, model_version


def analyze(
    submission: Submission | Mapping[str, Any],
    context: AnalysisContext | Mapping[str, Any],
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> ModuleResult:
    """Analyze message content under Contract v1.1 (`message_intelligence`)."""
    sub = coerce_submission(submission)
    _ = coerce_analysis_context(context)

    subject_text = (sub.content.subject or "").strip()
    body_text = (sub.content.body or "").strip()

    # Non-text channels with no text content have no applicable checks
    if sub.channel not in _TEXT_CHANNELS and not body_text and not subject_text:
        result = ModuleResult(
            contract_version=CONTRACT_VERSION,
            module_name=ModuleName.MESSAGE_INTELLIGENCE.value,
            status=ModuleStatus.COMPLETED.value,
            findings=[],
            evidence=[],
            missing_information=[],
            model_metadata=None,
        )
        validate_member1_module_result(result)
        return result

    # Text channels require non-empty content.body
    if sub.channel in _TEXT_CHANNELS and not body_text:
        result = ModuleResult(
            contract_version=CONTRACT_VERSION,
            module_name=ModuleName.MESSAGE_INTELLIGENCE.value,
            status=ModuleStatus.UNAVAILABLE.value,
            findings=[],
            evidence=[],
            missing_information=[
                "Message body is missing or empty; required for message_intelligence on sms/email/mixed channels."
            ],
            model_metadata=None,
        )
        validate_member1_module_result(result)
        return result

    # Load frozen NB artifact; fail gracefully to unavailable if missing/corrupt
    try:
        vectorizer, model, model_version = load_frozen_message_model(model_path)
    except Exception as exc:
        result = ModuleResult(
            contract_version=CONTRACT_VERSION,
            module_name=ModuleName.MESSAGE_INTELLIGENCE.value,
            status=ModuleStatus.UNAVAILABLE.value,
            findings=[],
            evidence=[],
            missing_information=[
                f"Frozen message classifier model unavailable: {exc}"
            ],
            model_metadata=None,
        )
        validate_member1_module_result(result)
        return result

    # 1. Explicit secret disclosure request check (POL-002)
    secret_det = detect_secret_disclosure_request(
        sub.content.subject, sub.content.body
    )
    if secret_det.detected:
        secret_finding = Finding(
            finding_id="MSG-001",
            code="SECRET_DISCLOSURE_REQUEST",
            title="Secret disclosure request detected",
            severity=Severity.CRITICAL.value,
            status=FindingStatus.FAIL.value,
            summary=(
                "Message contains an explicit request to disclose an OTP, "
                "password, PIN, or recovery secret."
            ),
            observed_value={
                "secret_types": list(secret_det.secret_types),
                "matched_rules": list(secret_det.matched_rules),
            },
            expected_or_baseline=(
                "No request to disclose OTP, password, PIN, or recovery secrets"
            ),
            source_reference=None,
            timestamp=sub.submitted_at,
            module_confidence=None,
        )
        secret_ev_desc = (
            "Rule detector matched explicit secret disclosure request pattern(s): "
            f"{', '.join(secret_det.matched_rules)}."
        )
    else:
        secret_finding = Finding(
            finding_id="MSG-001",
            code="SECRET_DISCLOSURE_REQUEST",
            title="No secret disclosure request detected",
            severity=Severity.INFO.value,
            status=FindingStatus.PASS.value,
            summary=(
                "No explicit request to disclose an OTP, password, PIN, or "
                "recovery secret was detected."
            ),
            observed_value={
                "secret_types": [],
                "matched_rules": [],
            },
            expected_or_baseline=(
                "No request to disclose OTP, password, PIN, or recovery secrets"
            ),
            source_reference=None,
            timestamp=sub.submitted_at,
            module_confidence=None,
        )
        secret_ev_desc = (
            "Rule detector evaluated subject/body and found no explicit "
            "secret disclosure request."
        )

    secret_evidence = Evidence(
        evidence_id="MSG-EVD-001",
        evidence_type=EvidenceType.DERIVED.value,
        description=secret_ev_desc,
        source_type="RULE_ENGINE",
        source_reference=None,
        observed_at=sub.submitted_at,
    )

    # 2. Frozen Multinomial Naive Bayes classification
    combined_text = "\n".join(part for part in (subject_text, body_text) if part)
    sparse_row = vectorizer.transform_row(combined_text)
    pred = model.predict_one(sparse_row)
    class_scores = {
        "ham": round(float(pred.class_scores.get("ham", 0.0)), 6),
        "spam": round(float(pred.class_scores.get("spam", 0.0)), 6),
    }

    if pred.predicted_class == "spam":
        clf_status = FindingStatus.FAIL.value
        clf_severity = Severity.MEDIUM.value
        clf_title = "Message classified as suspicious"
        clf_summary = (
            "From-scratch Multinomial Naive Bayes classifier scored message "
            "content in the spam class."
        )
    else:
        clf_status = FindingStatus.PASS.value
        clf_severity = Severity.INFO.value
        clf_title = "Message classified as benign (ham)"
        clf_summary = (
            "From-scratch Multinomial Naive Bayes classifier scored message "
            "content in the ham class."
        )

    clf_finding = Finding(
        finding_id="MSG-002",
        code="MESSAGE_CLASSIFIED_SUSPICIOUS",
        title=clf_title,
        severity=clf_severity,
        status=clf_status,
        summary=clf_summary,
        observed_value={
            "predicted_class": pred.predicted_class,
            "class_scores": class_scores,
            "in_vocab_token_count": len(sparse_row),
        },
        expected_or_baseline="ham",
        source_reference=model_version,
        timestamp=sub.submitted_at,
        module_confidence=round(float(pred.model_confidence), 6),
    )

    clf_evidence = Evidence(
        evidence_id="MSG-EVD-002",
        evidence_type=EvidenceType.DERIVED.value,
        description=(
            f"Frozen Multinomial Naive Bayes ({model_version}) classified message "
            f"as '{pred.predicted_class}' with normalized posterior score "
            f"{class_scores[pred.predicted_class]:.4f} across {len(sparse_row)} "
            "in-vocabulary feature(s)."
        ),
        source_type="ML_CLASSIFIER",
        source_reference=model_version,
        observed_at=sub.submitted_at,
    )

    model_metadata: dict[str, Any] = {
        "predicted_class": pred.predicted_class,
        "class_scores": class_scores,
        "model_version": model_version,
    }

    result = ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=ModuleName.MESSAGE_INTELLIGENCE.value,
        status=ModuleStatus.COMPLETED.value,
        findings=[secret_finding, clf_finding],
        evidence=[secret_evidence, clf_evidence],
        missing_information=[],
        model_metadata=model_metadata,
    )
    validate_member1_module_result(result)
    return result
