"""Message intelligence adapter (Contract v1.1: `message_intelligence`).

Owned by Member 1, upgraded with contextual semantic intent & general threat
ONNX INT8 inference (with deterministic regex and Multinomial Naive Bayes fallbacks).

Exposes ``analyze(submission, context) -> ModuleResult`` emitting only:
- ``SECRET_DISCLOSURE_REQUEST`` (CRITICAL on FAIL, POL-002; INFO on PASS)
- ``MESSAGE_CLASSIFIED_SUSPICIOUS`` (MEDIUM on FAIL, context; INFO on PASS)

No raw message text or raw headers are echoed in summaries, evidence, or
observed values (Contract v1.1 Sections B & C3).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from ml_engine.contextual_threat_classifier import (
    DEFAULT_CONTEXTUAL_THREAT_DIR,
    DEFAULT_CONTEXTUAL_THREAT_ONNX_DIR,
    DEFAULT_THRESHOLD,
    classify_contextual_threat,
)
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
from ml_engine.semantic_intent import (
    DEFAULT_GENERAL_DIR,
    DEFAULT_INTENT_DIR,
    classify_credential_intent,
    classify_general_threat,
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

# Simple mtime-keyed cache so frozen NB artifact loads once per process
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
    intent_dir: str | Path = DEFAULT_INTENT_DIR,
    general_dir: str | Path = DEFAULT_GENERAL_DIR,
    contextual_dir: str | Path = DEFAULT_CONTEXTUAL_THREAT_DIR,
    contextual_onnx_dir: str | Path = DEFAULT_CONTEXTUAL_THREAT_ONNX_DIR,
    general_mode: Optional[str] = None,
    inference_mode: Optional[str] = None,
    general_threshold: float = DEFAULT_THRESHOLD,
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

    findings: list[Finding] = []
    evidence: list[Evidence] = []
    missing_info: list[str] = []

    inf_mode = (inference_mode or os.getenv("FRAUDLENS_INFERENCE_MODE", "auto")).strip().lower()
    if inf_mode not in ("auto", "onnx_int8", "onnx_fp32", "original", "fallback"):
        inf_mode = "auto"

    # ------------------------------------------------------------------
    # 1. Independent Credential-Disclosure Intent Check (POL-002)
    #    Semantic ONNX INT8 model primary; deterministic rules fallback.
    #    Decoupled from general threat / NB model availability.
    # ------------------------------------------------------------------
    intent_meta: Optional[dict[str, Any]] = None
    try:
        if inf_mode == "fallback":
            raise RuntimeError("Explicit fallback mode requested.")
        intent_precision = "fp32" if inf_mode == "onnx_fp32" else "int8"
        sem = classify_credential_intent(
            sub.content.subject,
            sub.content.body,
            artifact_dir=intent_dir,
            precision=intent_precision,
        )
        intent_meta = {
            "predicted_intent": sem.predicted_intent,
            "intent_scores": sem.intent_scores,
            "evaluation_scope": sem.evaluation_scope,
            "windows_evaluated": sem.windows_evaluated,
            "total_windows": sem.total_windows,
            "incomplete_coverage": sem.incomplete_coverage,
            "model_version": sem.model_version,
        }
        if sem.incomplete_coverage:
            missing_info.append(
                f"Long message exceeded max_windows budget ({sem.windows_evaluated}/{sem.total_windows} contextual windows evaluated)."
            )
        secret_detected = sem.is_active_harvest
        secret_observed = {
            "predicted_intent": sem.predicted_intent,
            "intent_scores": sem.intent_scores,
            "evaluation_scope": sem.evaluation_scope,
            "windows_evaluated": sem.windows_evaluated,
        }
        secret_src_ref: Optional[str] = sem.model_version
        secret_src_type = "SEMANTIC_INTENT_ONNX"
        secret_conf: Optional[float] = round(
            float(sem.intent_scores.get(sem.predicted_intent, 0.0)), 6
        )
        if secret_detected:
            secret_ev_desc = (
                f"Semantic intent classifier ({sem.model_version}, scope={sem.evaluation_scope}) "
                f"detected ACTIVE_HARVEST intent (score={sem.intent_scores['ACTIVE_HARVEST']:.4f})."
            )
        else:
            secret_ev_desc = (
                f"Semantic intent classifier ({sem.model_version}, scope={sem.evaluation_scope}) "
                f"classified message intent as {sem.predicted_intent} "
                f"(score={sem.intent_scores.get(sem.predicted_intent, 0.0):.4f})."
            )
    except Exception:
        # Deterministic regex fallback when ONNX intent artifact is unavailable
        secret_det = detect_secret_disclosure_request(
            sub.content.subject, sub.content.body
        )
        secret_detected = secret_det.detected
        secret_observed = {
            "secret_types": list(secret_det.secret_types),
            "matched_rules": list(secret_det.matched_rules),
            "fallback_mode": "deterministic_rules",
        }
        secret_src_ref = "deterministic-rules-fallback"
        secret_src_type = "RULE_ENGINE"
        secret_conf = None
        if secret_detected:
            secret_ev_desc = (
                "Deterministic fallback rule detector matched explicit secret disclosure pattern(s): "
                f"{', '.join(secret_det.matched_rules)}."
            )
        else:
            secret_ev_desc = (
                "Deterministic fallback rule detector evaluated subject/body and found no "
                "explicit secret disclosure request."
            )

    if secret_detected:
        secret_finding = Finding(
            finding_id="MSG-001",
            code="SECRET_DISCLOSURE_REQUEST",
            title="Secret disclosure request detected",
            severity=Severity.CRITICAL.value,
            status=FindingStatus.FAIL.value,
            summary=(
                "Message requests disclosure of an OTP, password, PIN, or "
                "sensitive authentication credential."
            ),
            observed_value=secret_observed,
            expected_or_baseline=(
                "No request to disclose OTP, password, PIN, or recovery secrets"
            ),
            source_reference=secret_src_ref,
            timestamp=sub.submitted_at,
            module_confidence=secret_conf,
        )
    else:
        secret_finding = Finding(
            finding_id="MSG-001",
            code="SECRET_DISCLOSURE_REQUEST",
            title="No secret disclosure request detected",
            severity=Severity.INFO.value,
            status=FindingStatus.PASS.value,
            summary=(
                "No active request to disclose an OTP, password, PIN, or "
                "recovery secret was detected."
            ),
            observed_value=secret_observed,
            expected_or_baseline=(
                "No request to disclose OTP, password, PIN, or recovery secrets"
            ),
            source_reference=secret_src_ref,
            timestamp=sub.submitted_at,
            module_confidence=secret_conf,
        )

    findings.append(secret_finding)
    evidence.append(
        Evidence(
            evidence_id="MSG-EVD-001",
            evidence_type=EvidenceType.DERIVED.value,
            description=secret_ev_desc,
            source_type=secret_src_type,
            source_reference=secret_src_ref,
            observed_at=sub.submitted_at,
        )
    )

    # ------------------------------------------------------------------
    # 2. Independent General Threat Classification (phishing, BEC, spam)
    #    Modes: auto (contextual -> ONNX -> NB), contextual, naive_bayes, shadow
    # ------------------------------------------------------------------
    effective_mode = (general_mode or os.getenv("FRAUDLENS_GENERAL_CLASSIFIER_MODE", "auto")).strip().lower()
    if effective_mode not in ("auto", "contextual", "naive_bayes", "shadow"):
        effective_mode = "auto"
    if inf_mode == "fallback":
        effective_mode = "naive_bayes"

    model_metadata: Optional[dict[str, Any]] = None
    predicted_class: Optional[str] = None
    class_scores: Optional[dict[str, float]] = None
    gen_version: Optional[str] = None
    gen_confidence: Optional[float] = None
    gen_observed_extra: dict[str, Any] = {}
    gen_ev_desc = ""
    shadow_meta: Optional[dict[str, Any]] = None

    def _run_nb() -> tuple[str, dict[str, float], str, float, dict[str, Any], str]:
        vectorizer, model, nb_version = load_frozen_message_model(model_path)
        combined_text = "\n".join(part for part in (subject_text, body_text) if part)
        sparse_row = vectorizer.transform_row(combined_text)
        pred = model.predict_one(sparse_row)
        c_scores = {
            "ham": round(float(pred.class_scores.get("ham", 0.0)), 6),
            "spam": round(float(pred.class_scores.get("spam", 0.0)), 6),
        }
        p_cls = pred.predicted_class
        desc = (
            f"Multinomial Naive Bayes ({nb_version}) classified message "
            f"as '{p_cls}' with normalized posterior score "
            f"{c_scores[p_cls]:.4f} across {len(sparse_row)} in-vocabulary feature(s)."
        )
        return p_cls, c_scores, nb_version, round(float(pred.model_confidence), 6), {
            "in_vocab_token_count": len(sparse_row),
            "classifier_backend": "naive_bayes",
        }, desc

    if effective_mode == "naive_bayes":
        try:
            predicted_class, class_scores, gen_version, gen_confidence, gen_observed_extra, gen_ev_desc = _run_nb()
        except Exception as exc:
            missing_info.append(f"Naive Bayes classifier unavailable: {exc}")
    elif effective_mode == "shadow":
        # Shadow mode: NB drives authoritative decision, contextual runs in shadow metadata
        try:
            predicted_class, class_scores, gen_version, gen_confidence, gen_observed_extra, gen_ev_desc = _run_nb()
        except Exception as exc:
            missing_info.append(f"Naive Bayes classifier unavailable in shadow mode: {exc}")
        try:
            ct_shadow = classify_contextual_threat(
                sub.content.subject,
                sub.content.body,
                artifact_dir=contextual_dir,
                threshold=general_threshold,
            )
            shadow_meta = {
                "internal_category": ct_shadow.internal_category,
                "suspicious_score": ct_shadow.suspicious_score,
                "predicted_class": ct_shadow.predicted_class,
                "category_scores": ct_shadow.category_scores,
                "model_version": ct_shadow.model_version,
            }
        except Exception:
            shadow_meta = None
    else:
        # "auto" or "contextual"
        try:
            ct_backend = inf_mode if inf_mode in ("onnx_int8", "onnx_fp32", "original") else "auto"
            ct = classify_contextual_threat(
                sub.content.subject,
                sub.content.body,
                artifact_dir=contextual_dir,
                onnx_dir=contextual_onnx_dir,
                backend=ct_backend,
                threshold=general_threshold,
            )
            predicted_class = ct.predicted_class
            class_scores = ct.class_scores
            gen_version = ct.model_version
            gen_confidence = ct.model_confidence
            gen_observed_extra = {
                "internal_category": ct.internal_category,
                "category_scores": ct.category_scores,
                "suspicious_score": ct.suspicious_score,
                "windows_evaluated": ct.windows_evaluated,
                "classifier_backend": "contextual_transformer",
            }
            if ct.incomplete_coverage:
                missing_info.append(
                    f"Contextual threat classifier evaluated {ct.windows_evaluated}/{ct.total_windows} windows on long message."
                )
            gen_ev_desc = (
                f"Contextual threat classifier ({ct.model_version}) classified message "
                f"as '{ct.internal_category}' (predicted_class='{ct.predicted_class}', "
                f"suspicious_score={ct.suspicious_score:.4f})."
            )
        except Exception as ctx_exc:
            if effective_mode == "contextual" or inf_mode in ("onnx_int8", "onnx_fp32", "original"):
                missing_info.append(f"Contextual threat classifier unavailable ({inf_mode}): {ctx_exc}")
            else:
                # Auto fallback chain: ONNX general_threat_v1 -> Multinomial Naive Bayes
                try:
                    gen = classify_general_threat(
                        sub.content.subject,
                        sub.content.body,
                        artifact_dir=general_dir,
                    )
                    predicted_class = gen.predicted_class
                    class_scores = gen.class_scores
                    gen_version = gen.model_version
                    gen_confidence = gen.model_confidence
                    gen_observed_extra = {"classifier_backend": "general_onnx_fallback"}
                    gen_ev_desc = (
                        f"Semantic ONNX fallback ({gen.model_version}) classified message "
                        f"as '{gen.predicted_class}' with score {gen.class_scores[gen.predicted_class]:.4f}."
                    )
                except Exception:
                    try:
                        predicted_class, class_scores, gen_version, gen_confidence, gen_observed_extra, gen_ev_desc = _run_nb()
                        gen_observed_extra["fallback_mode"] = "naive_bayes"
                    except Exception as nb_exc:
                        missing_info.append(
                            f"General message threat classifier unavailable (contextual, ONNX, and Naive Bayes failed: {nb_exc})."
                        )

    if predicted_class is not None and class_scores is not None and gen_version is not None:
        if predicted_class == "spam":
            clf_status = FindingStatus.FAIL.value
            clf_severity = Severity.MEDIUM.value
            clf_title = "Message classified as suspicious"
            clf_summary = (
                "General threat classifier flagged message content as suspicious "
                "(phishing, BEC, or spam pattern)."
            )
        else:
            clf_status = FindingStatus.PASS.value
            clf_severity = Severity.INFO.value
            clf_title = "Message classified as benign (ham)"
            clf_summary = (
                "General threat classifier scored message content in the benign (ham) class."
            )

        observed_clf: dict[str, Any] = {
            "predicted_class": predicted_class,
            "class_scores": class_scores,
            **gen_observed_extra,
        }
        findings.append(
            Finding(
                finding_id="MSG-002",
                code="MESSAGE_CLASSIFIED_SUSPICIOUS",
                title=clf_title,
                severity=clf_severity,
                status=clf_status,
                summary=clf_summary,
                observed_value=observed_clf,
                expected_or_baseline="ham",
                source_reference=gen_version,
                timestamp=sub.submitted_at,
                module_confidence=gen_confidence,
            )
        )
        evidence.append(
            Evidence(
                evidence_id="MSG-EVD-002",
                evidence_type=EvidenceType.DERIVED.value,
                description=gen_ev_desc,
                source_type="ML_CLASSIFIER",
                source_reference=gen_version,
                observed_at=sub.submitted_at,
            )
        )
        model_metadata = {
            "predicted_class": predicted_class,
            "class_scores": class_scores,
            "model_version": gen_version,
        }
        if intent_meta is not None:
            model_metadata["intent_classification"] = intent_meta
        if shadow_meta is not None:
            model_metadata["shadow_contextual_threat"] = shadow_meta

    status = ModuleStatus.PARTIAL.value if missing_info else ModuleStatus.COMPLETED.value
    result = ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=ModuleName.MESSAGE_INTELLIGENCE.value,
        status=status,
        findings=findings,
        evidence=evidence,
        missing_information=missing_info,
        model_metadata=model_metadata,
    )
    validate_member1_module_result(result)
    return result
