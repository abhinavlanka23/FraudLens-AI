"""Financial intelligence adapter (Contract v1.1: `financial_intelligence`).

Owned by Member 1.
Exposes ``analyze(submission, context) -> ModuleResult`` emitting only:
- ``NEW_BENEFICIARY`` (HIGH on FAIL, POL-001; INFO on PASS/UNKNOWN)
- ``DUPLICATE_INVOICE`` (HIGH on FAIL, POL-004; INFO on PASS/UNKNOWN)
- ``AMOUNT_ANOMALY`` (MEDIUM on FAIL, context; INFO on PASS/UNKNOWN;
  frequency anomaly uses ``observed_value.metric = 'frequency'``)
- ``INSUFFICIENT_HISTORY`` (INFO on UNKNOWN only, missing)
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from ml_engine.schemas_m1 import (
    CONTRACT_VERSION,
    AnalysisContext,
    ErpMasterDataEvent,
    Evidence,
    EvidenceType,
    Finding,
    FindingStatus,
    ModuleName,
    ModuleResult,
    ModuleStatus,
    PaymentRecord,
    Severity,
    Submission,
    coerce_analysis_context,
    coerce_submission,
    validate_member1_module_result,
)
from ml_engine.transaction_anomaly import (
    check_duplicate_invoice,
    evaluate_amount_anomaly,
    evaluate_frequency_anomaly,
    verify_beneficiary,
)


def _evidence_type_for_source(source_type: str, is_synthetic_demo: bool) -> str:
    if source_type == "SYNTHETIC_DEMO" or is_synthetic_demo:
        return EvidenceType.SYNTHETIC.value
    return EvidenceType.OBSERVED.value


def _severity_for_finding(code: str, status: str) -> str:
    if status != FindingStatus.FAIL.value:
        return Severity.INFO.value
    if code in ("NEW_BENEFICIARY", "DUPLICATE_INVOICE"):
        return Severity.HIGH.value
    if code == "AMOUNT_ANOMALY":
        return Severity.MEDIUM.value
    return Severity.INFO.value


def _append_unique(items: list[str], additions: list[str]) -> None:
    seen = set(items)
    for msg in additions:
        if msg and msg not in seen:
            items.append(msg)
            seen.add(msg)


def _add_record_evidence(
    evidence_list: list[Evidence],
    seen_keys: set[tuple[str, Optional[str], Optional[str], str]],
    *,
    evidence_type: str,
    description: str,
    source_type: str,
    source_reference: Optional[str],
    observed_at: Optional[str],
) -> None:
    key = (source_type, source_reference, observed_at, description)
    if key in seen_keys:
        return
    seen_keys.add(key)
    ev_id = f"FIN-EVD-{len(evidence_list) + 1:03d}"
    evidence_list.append(
        Evidence(
            evidence_id=ev_id,
            evidence_type=evidence_type,
            description=description,
            source_type=source_type,
            source_reference=source_reference,
            observed_at=observed_at,
        )
    )


def _erp_description(ev: ErpMasterDataEvent) -> str:
    return (
        f"ERP event {ev.event_type} for vendor {ev.vendor_id} "
        f"(field={ev.field_name}, independently_verified={ev.independently_verified})."
    )


def _payment_description(rec: PaymentRecord, context_label: str) -> str:
    return (
        f"Payment record {rec.payment_id} ({rec.status}) for vendor {rec.vendor_id} "
        f"checked for {context_label}."
    )


def analyze(
    submission: Submission | Mapping[str, Any],
    context: AnalysisContext | Mapping[str, Any],
) -> ModuleResult:
    """Analyze financial request context against ERP events and payment history."""
    sub = coerce_submission(submission)
    ctx = coerce_analysis_context(context)

    if not sub.is_financial_request:
        result = ModuleResult(
            contract_version=CONTRACT_VERSION,
            module_name=ModuleName.FINANCIAL_INTELLIGENCE.value,
            status=ModuleStatus.COMPLETED.value,
            findings=[],
            evidence=[],
            missing_information=[],
            model_metadata=None,
        )
        validate_member1_module_result(result)
        return result

    try:
        submitted_dt = sub.submitted_at_dt
        is_syn = sub.provenance.is_synthetic_demo

        ben_res = verify_beneficiary(
            sub.context.vendor_id,
            sub.context.beneficiary_id,
            submitted_dt,
            ctx.erp_master_data_events,
        )
        dup_res = check_duplicate_invoice(
            sub.context.vendor_id,
            sub.context.invoice_id,
            sub.context.currency,
            sub.context.amount_minor,
            sub.context.claimed_transaction_id,
            submitted_dt,
            ctx.payment_history,
        )
        amt_res = evaluate_amount_anomaly(
            sub.context.vendor_id,
            sub.context.currency,
            sub.context.amount_minor,
            submitted_dt,
            ctx.payment_history,
            claimed_transaction_id=sub.context.claimed_transaction_id,
        )
        freq_res = evaluate_frequency_anomaly(
            sub.context.vendor_id,
            submitted_dt,
            ctx.payment_history,
            claimed_transaction_id=sub.context.claimed_transaction_id,
        )
    except Exception as exc:
        result = ModuleResult(
            contract_version=CONTRACT_VERSION,
            module_name=ModuleName.FINANCIAL_INTELLIGENCE.value,
            status=ModuleStatus.FAILED.value,
            findings=[],
            evidence=[],
            missing_information=[f"financial_intelligence execution failed: {exc}"],
            model_metadata=None,
        )
        validate_member1_module_result(result)
        return result

    findings: list[Finding] = []
    evidence: list[Evidence] = []
    seen_ev_keys: set[tuple[str, Optional[str], Optional[str], str]] = set()
    missing_info: list[str] = []

    def _next_finding_id() -> str:
        return f"FIN-{len(findings) + 1:03d}"

    # 1. NEW_BENEFICIARY (Section D1)
    ben_title = (
        "Unverified beneficiary change"
        if ben_res.status == FindingStatus.FAIL.value
        else (
            "Beneficiary verified against ERP baseline"
            if ben_res.status == FindingStatus.PASS.value
            else "Beneficiary verification status unknown"
        )
    )
    findings.append(
        Finding(
            finding_id=_next_finding_id(),
            code="NEW_BENEFICIARY",
            title=ben_title,
            severity=_severity_for_finding("NEW_BENEFICIARY", ben_res.status),
            status=ben_res.status,
            summary=ben_res.summary,
            observed_value=ben_res.observed_value,
            expected_or_baseline=ben_res.expected_or_baseline,
            source_reference=ben_res.source_reference,
            timestamp=ben_res.timestamp,
            module_confidence=None,
        )
    )
    _append_unique(missing_info, ben_res.missing_information)
    for erp_ev in ben_res.evidence_records:
        _add_record_evidence(
            evidence,
            seen_ev_keys,
            evidence_type=_evidence_type_for_source(erp_ev.source_type, is_syn),
            description=_erp_description(erp_ev),
            source_type=erp_ev.source_type,
            source_reference=erp_ev.source_reference,
            observed_at=erp_ev.occurred_at,
        )

    # 2. DUPLICATE_INVOICE (Section D2)
    dup_title = (
        "Duplicate invoice detected"
        if dup_res.status == FindingStatus.FAIL.value
        else (
            "No duplicate invoice detected"
            if dup_res.status == FindingStatus.PASS.value
            else "Duplicate invoice check incomplete"
        )
    )
    findings.append(
        Finding(
            finding_id=_next_finding_id(),
            code="DUPLICATE_INVOICE",
            title=dup_title,
            severity=_severity_for_finding("DUPLICATE_INVOICE", dup_res.status),
            status=dup_res.status,
            summary=dup_res.summary,
            observed_value=dup_res.observed_value,
            expected_or_baseline=dup_res.expected_or_baseline,
            source_reference=dup_res.source_reference,
            timestamp=dup_res.timestamp,
            module_confidence=None,
        )
    )
    _append_unique(missing_info, dup_res.missing_information)
    for pay_rec in dup_res.matched_records:
        _add_record_evidence(
            evidence,
            seen_ev_keys,
            evidence_type=_evidence_type_for_source(pay_rec.source_type, is_syn),
            description=_payment_description(pay_rec, "duplicate invoice matching"),
            source_type=pay_rec.source_type,
            source_reference=pay_rec.source_reference,
            observed_at=pay_rec.occurred_at,
        )

    # 3. AMOUNT_ANOMALY / INSUFFICIENT_HISTORY (Amount baseline, Section D2)
    if amt_res.code == "INSUFFICIENT_HISTORY":
        amt_title = "Insufficient vendor payment history"
    elif amt_res.status == FindingStatus.FAIL.value:
        amt_title = "Vendor-relative payment amount anomaly"
    elif amt_res.status == FindingStatus.PASS.value:
        amt_title = "Payment amount within vendor baseline"
    else:
        amt_title = "Payment amount baseline indeterminate"

    findings.append(
        Finding(
            finding_id=_next_finding_id(),
            code=amt_res.code,
            title=amt_title,
            severity=_severity_for_finding(amt_res.code, amt_res.status),
            status=amt_res.status,
            summary=amt_res.summary,
            observed_value=amt_res.observed_value,
            expected_or_baseline=amt_res.expected_or_baseline,
            source_reference=amt_res.source_reference,
            timestamp=amt_res.timestamp,
            module_confidence=None,
        )
    )
    _append_unique(missing_info, amt_res.missing_information)
    if amt_res.evidence_records:
        latest_amt_rec = amt_res.evidence_records[-1]
        _add_record_evidence(
            evidence,
            seen_ev_keys,
            evidence_type=_evidence_type_for_source(latest_amt_rec.source_type, is_syn),
            description=(
                f"Vendor {sub.context.vendor_id} ({sub.context.currency}) PAID history "
                f"baseline computed across {len(amt_res.evidence_records)} record(s)."
            ),
            source_type=latest_amt_rec.source_type,
            source_reference=latest_amt_rec.source_reference,
            observed_at=latest_amt_rec.occurred_at,
        )

    # 4. Frequency baseline (AMOUNT_ANOMALY with observed_value.metric='frequency')
    if freq_res.code == "AMOUNT_ANOMALY":
        freq_title = (
            "Vendor payment frequency spike detected"
            if freq_res.status == FindingStatus.FAIL.value
            else "Vendor payment frequency within baseline"
        )
        findings.append(
            Finding(
                finding_id=_next_finding_id(),
                code="AMOUNT_ANOMALY",
                title=freq_title,
                severity=_severity_for_finding("AMOUNT_ANOMALY", freq_res.status),
                status=freq_res.status,
                summary=freq_res.summary,
                observed_value=freq_res.observed_value,
                expected_or_baseline=freq_res.expected_or_baseline,
                source_reference=freq_res.source_reference,
                timestamp=freq_res.timestamp,
                module_confidence=None,
            )
        )
        _append_unique(missing_info, freq_res.missing_information)
        if freq_res.evidence_records:
            latest_freq_rec = max(
                freq_res.evidence_records,
                key=lambda r: (r.occurred_at_dt, r.payment_id),
            )
            _add_record_evidence(
                evidence,
                seen_ev_keys,
                evidence_type=_evidence_type_for_source(
                    latest_freq_rec.source_type, is_syn
                ),
                description=_payment_description(
                    latest_freq_rec, "7-day frequency baseline"
                ),
                source_type=latest_freq_rec.source_type,
                source_reference=latest_freq_rec.source_reference,
                observed_at=latest_freq_rec.occurred_at,
            )
    else:
        # Frequency baseline missing: emit INSUFFICIENT_HISTORY if amount didn't already
        _append_unique(missing_info, freq_res.missing_information)
        if amt_res.code != "INSUFFICIENT_HISTORY":
            findings.append(
                Finding(
                    finding_id=_next_finding_id(),
                    code="INSUFFICIENT_HISTORY",
                    title="Insufficient vendor frequency history",
                    severity=Severity.INFO.value,
                    status=FindingStatus.UNKNOWN.value,
                    summary=freq_res.summary,
                    observed_value=freq_res.observed_value,
                    expected_or_baseline=freq_res.expected_or_baseline,
                    source_reference=None,
                    timestamp=None,
                    module_confidence=None,
                )
            )

    has_unknown = any(f.status == FindingStatus.UNKNOWN.value for f in findings)
    module_status = (
        ModuleStatus.PARTIAL.value if has_unknown else ModuleStatus.COMPLETED.value
    )

    result = ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=ModuleName.FINANCIAL_INTELLIGENCE.value,
        status=module_status,
        findings=findings,
        evidence=evidence,
        missing_information=missing_info,
        model_metadata=None,
    )
    validate_member1_module_result(result)
    return result
