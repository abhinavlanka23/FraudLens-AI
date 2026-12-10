"""Evidence fusion and deterministic final risk classification for FraudLens AI v1.1.

Owned by Member 3. Implements Section B4 and C3 of the FraudLens AI v1.1 contract.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from backend.policy_engine import DEFAULT_CORRELATION_WINDOW_HOURS, evaluate_policies
from backend.schemas import (
    CONTRACT_VERSION,
    AnalysisContext,
    Channel,
    EvidenceType,
    FindingCode,
    FindingStatus,
    FlattenedFinding,
    FusionReport,
    ModuleName,
    ModuleResult,
    ModuleStatus,
    OverallOutcome,
    Severity,
    Submission,
)


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        text = item.strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _is_synthetic(
    submission: Submission,
    context: AnalysisContext,
    module_results: List[ModuleResult],
) -> bool:
    if submission.provenance.is_synthetic_demo:
        return True
    for ref in context.organization_reference_data or []:
        if ref.is_synthetic or ref.source_type == "SYNTHETIC_DEMO":
            return True
    for group in (
        context.mailbox_events,
        context.session_events,
        context.erp_master_data_events,
        context.payment_history,
    ):
        for rec in group or []:
            if getattr(rec, "source_type", None) == "SYNTHETIC_DEMO":
                return True
    for mr in module_results:
        for ev in mr.evidence:
            if ev.evidence_type == EvidenceType.SYNTHETIC.value or ev.source_type == "SYNTHETIC_DEMO":
                return True
    return False


def evaluate_key_missing(
    submission: Submission,
    context: AnalysisContext,
    module_results: List[ModuleResult],
) -> Tuple[bool, List[str]]:
    """Determine key_missing per Section B4 and return backend missing-information notes."""
    by_mod: Dict[str, ModuleResult] = {mr.module_name: mr for mr in module_results}
    backend_missing: List[str] = []
    key_missing = False

    # 1. Message intelligence (critical for sms, email, mixed)
    if submission.channel in (Channel.SMS.value, Channel.EMAIL.value, Channel.MIXED.value):
        if not (submission.content.body or "").strip():
            key_missing = True
            backend_missing.append("Submission content.body is missing for text channel.")
        msg_res = by_mod.get(ModuleName.MESSAGE_INTELLIGENCE.value)
        if msg_res is None or msg_res.status in (ModuleStatus.FAILED.value, ModuleStatus.UNAVAILABLE.value):
            key_missing = True
            backend_missing.append("Critical module message_intelligence is unavailable or failed.")

    # 2. Technical intelligence (critical for url channel)
    if submission.channel == Channel.URL.value:
        if not submission.content.urls:
            key_missing = True
            backend_missing.append("Submission content.urls is empty for url channel.")
        tech_res = by_mod.get(ModuleName.TECHNICAL_INTELLIGENCE.value)
        if tech_res is None or tech_res.status in (ModuleStatus.FAILED.value, ModuleStatus.UNAVAILABLE.value):
            key_missing = True
            backend_missing.append("Critical module technical_intelligence is unavailable or failed.")

    # 3. Sender intelligence (critical when organization is claimed and email sender is present)
    claimed_org = (submission.sender.claimed_organization or "").strip()
    sender_email = (submission.sender.email_address or "").strip()
    if claimed_org and sender_email:
        sender_res = by_mod.get(ModuleName.SENDER_INTELLIGENCE.value)
        if sender_res is None or sender_res.status in (ModuleStatus.FAILED.value, ModuleStatus.UNAVAILABLE.value):
            key_missing = True
            backend_missing.append("Critical module sender_intelligence is unavailable or failed.")
        else:
            has_org_unknown = any(
                f.code == FindingCode.ORG_REFERENCE_UNAVAILABLE.value
                or (f.code == FindingCode.ORG_DOMAIN_MISMATCH.value and f.status == FindingStatus.UNKNOWN.value)
                for f in sender_res.findings
            )
            if has_org_unknown or context.organization_reference_data is None:
                key_missing = True
                backend_missing.append(
                    "Authoritative organization reference data is missing for claimed organization with email sender."
                )

    # 4. Financial intelligence (critical for financial requests)
    if submission.is_financial_request:
        ctx = submission.context
        if not ctx.vendor_id:
            key_missing = True
            backend_missing.append("Financial request is missing vendor_id.")
        if not ctx.invoice_id:
            key_missing = True
            backend_missing.append("Financial request is missing invoice_id.")
        if not ctx.beneficiary_id:
            key_missing = True
            backend_missing.append("Financial request is missing beneficiary_id.")
        if ctx.amount_minor is None or not ctx.currency:
            key_missing = True
            backend_missing.append("Financial request is missing amount_minor and currency.")

        fin_res = by_mod.get(ModuleName.FINANCIAL_INTELLIGENCE.value)
        if fin_res is None or fin_res.status in (ModuleStatus.FAILED.value, ModuleStatus.UNAVAILABLE.value):
            key_missing = True
            backend_missing.append("Critical module financial_intelligence is unavailable or failed.")
        else:
            # Check verified beneficiary baseline from Member 1's output & context
            beneficiary_unknown = any(
                f.code == FindingCode.NEW_BENEFICIARY.value and f.status == FindingStatus.UNKNOWN.value
                for f in fin_res.findings
            )
            if beneficiary_unknown or context.erp_master_data_events is None:
                key_missing = True
                backend_missing.append("Verified beneficiary baseline is unavailable.")

            # Preserve distinction between None (missing) and [] (supplied empty)
            if context.payment_history is None:
                key_missing = True
                backend_missing.append("Payment history source is unavailable.")

    return key_missing, backend_missing


def _build_rationale(
    outcome: OverallOutcome,
    flattened_findings: List[FlattenedFinding],
    policy_triggers: List[str],
    key_missing: bool,
    module_results: List[ModuleResult],
) -> List[str]:
    rationale: List[str] = []
    fail_findings = [f for f in flattened_findings if f.status == FindingStatus.FAIL.value]

    for f in fail_findings:
        rationale.append(f"[{f.severity}] {f.module_name} ({f.code}): {f.title} — {f.summary}")

    if policy_triggers:
        rationale.append(
            f"Mandatory policy triggers activated: {', '.join(policy_triggers)}."
        )

    failed_or_unavail = [
        mr.module_name
        for mr in module_results
        if mr.status in (ModuleStatus.FAILED.value, ModuleStatus.UNAVAILABLE.value)
    ]
    if failed_or_unavail:
        rationale.append(
            f"Incomplete analysis: {', '.join(failed_or_unavail)} failed or unavailable."
        )

    if key_missing and not fail_findings:
        rationale.append(
            "Required verification evidence is missing; conservative review is required."
        )

    if not rationale and outcome == OverallOutcome.LOW_RISK:
        rationale.append(
            "No significant threat indicators or policy triggers were detected in the supplied evidence. "
            "LOW_RISK indicates no significant evidence detected, not guaranteed safety."
        )

    return rationale


def _build_recommended_actions(
    outcome: OverallOutcome,
    flattened_findings: List[FlattenedFinding],
    policy_triggers: List[str],
    key_missing: bool,
) -> List[str]:
    actions: List[str] = []
    fail_codes = {
        f.code for f in flattened_findings if f.status == FindingStatus.FAIL.value
    }

    if "POL-002" in policy_triggers or FindingCode.SECRET_DISCLOSURE_REQUEST.value in fail_codes:
        actions.append(
            "Do not share any OTP, password, or recovery code. Treat the request as high-risk credential harvesting."
        )
    if "POL-001" in policy_triggers or FindingCode.NEW_BENEFICIARY.value in fail_codes:
        actions.append(
            "Verify the beneficiary change through a previously established independent out-of-band contact before any payment."
        )
    if "POL-004" in policy_triggers or FindingCode.DUPLICATE_INVOICE.value in fail_codes:
        actions.append(
            "Hold payment and reconcile the invoice against existing ERP payment records to prevent duplicate disbursement."
        )
    if "POL-003" in policy_triggers or FindingCode.ORG_DOMAIN_MISMATCH.value in fail_codes:
        actions.append(
            "Confirm sender identity via official organizational channels; sender domain does not match authoritative reference."
        )
    if "POL-005" in policy_triggers or fail_codes.intersection({
        FindingCode.SUSPICIOUS_FORWARDING_RULE.value,
        FindingCode.ANOMALOUS_SESSION.value,
    }):
        actions.append(
            "Investigate recent mailbox forwarding rules and unfamiliar session logins with IT security before acting on the financial request."
        )
    if FindingCode.SUSPICIOUS_URL_FEATURES.value in fail_codes:
        actions.append(
            "Do not open or follow supplied URLs; inspect destination domains in an isolated environment if needed."
        )
    if FindingCode.AMOUNT_ANOMALY.value in fail_codes:
        actions.append(
            "Review unusual transaction amount or frequency against historical vendor invoices and contracts."
        )
    if key_missing:
        actions.append(
            "Supply missing required context or verification records and perform manual triage before proceeding."
        )
    if not actions:
        if outcome == OverallOutcome.LOW_RISK:
            actions.append(
                "No immediate threat indicators found; continue standard verification practices before sensitive actions."
            )
        else:
            actions.append(
                "Perform independent manual verification before acting on this submission."
            )

    return _dedupe_preserve_order(actions)


def fuse_results(
    submission: Submission,
    context: AnalysisContext,
    module_results: List[ModuleResult],
    *,
    correlation_window_hours: float = DEFAULT_CORRELATION_WINDOW_HOURS,
) -> FusionReport:
    """Combine all five validated ModuleResults, mandatory policies, and key_missing into a FusionReport."""
    flattened: List[FlattenedFinding] = []
    all_missing: List[str] = []

    for mr in module_results:
        for f in mr.findings:
            flattened.append(
                FlattenedFinding(
                    **f.model_dump(),
                    module_name=mr.module_name,
                )
            )
        all_missing.extend(mr.missing_information)

    policy_triggers = evaluate_policies(
        submission,
        module_results,
        correlation_window_hours=correlation_window_hours,
    )

    key_missing, backend_missing = evaluate_key_missing(submission, context, module_results)
    all_missing.extend(backend_missing)
    deduped_missing = _dedupe_preserve_order(all_missing)

    # Exact Section B4 classification logic
    any_critical_fail = any(
        f.status == FindingStatus.FAIL.value and f.severity == Severity.CRITICAL.value
        for f in flattened
    )
    high_fail_modules = {
        f.module_name
        for f in flattened
        if f.status == FindingStatus.FAIL.value and f.severity == Severity.HIGH.value
    }
    any_medium_or_high_fail = any(
        f.status == FindingStatus.FAIL.value
        and f.severity in (Severity.MEDIUM.value, Severity.HIGH.value)
        for f in flattened
    )

    if any_critical_fail:
        outcome = OverallOutcome.HIGH_RISK
    elif len(high_fail_modules) >= 2:
        outcome = OverallOutcome.HIGH_RISK
    elif policy_triggers or any_medium_or_high_fail or key_missing:
        outcome = OverallOutcome.REVIEW_REQUIRED
    else:
        outcome = OverallOutcome.LOW_RISK

    rationale = _build_rationale(outcome, flattened, policy_triggers, key_missing, module_results)
    recommended_actions = _build_recommended_actions(outcome, flattened, policy_triggers, key_missing)
    is_synthetic = _is_synthetic(submission, context, module_results)

    return FusionReport(
        contract_version=CONTRACT_VERSION,
        submission_id=submission.submission_id,
        overall_outcome=outcome,
        risk_score=None,
        risk_score_scale=None,
        rationale=rationale,
        findings=flattened,
        missing_information=deduped_missing,
        recommended_actions=recommended_actions,
        policy_triggers=policy_triggers,
        module_results=module_results,
        is_synthetic_demo=is_synthetic,
    )
