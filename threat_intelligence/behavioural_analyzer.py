"""Behavioural intelligence adapter (behavioural_intelligence).

Combines mailbox event analysis and session event analysis into a
Contract v1.1 ModuleResult.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from threat_intelligence.contracts_compat import (
    CONTRACT_VERSION,
    AnalysisContext,
    Evidence,
    Finding,
    ModuleResult,
    Submission,
    build_finding,
    coerce_context,
    coerce_submission,
    is_financial_request,
    parse_iso8601_utc,
)
from threat_intelligence.mailbox_event_analyzer import (
    DEFAULT_LOOKBACK_HOURS,
    analyze_mailbox_events,
)
from threat_intelligence.session_analyzer import analyze_session_events


def analyze(
    submission: Union[Submission, Dict[str, Any], Any],
    context: Optional[Union[AnalysisContext, Dict[str, Any], Any]] = None,
    *,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
) -> ModuleResult:
    """Analyze mailbox and session events for behavioural_intelligence."""
    sub = coerce_submission(submission)
    ctx = coerce_context(context)

    submitted_dt = parse_iso8601_utc(sub.submitted_at)
    fin_req = is_financial_request(sub)

    findings: List[Finding] = []
    evidence: List[Evidence] = []
    missing_info: List[str] = []

    f_idx = 0
    e_idx = 0

    def next_fid() -> str:
        nonlocal f_idx
        f_idx += 1
        return f"BEH-{f_idx:03d}"

    def next_eid() -> str:
        nonlocal e_idx
        e_idx += 1
        return f"BEH-EVD-{e_idx:03d}"

    mailbox_summary = analyze_mailbox_events(
        ctx.mailbox_events,
        sender_id=sub.sender.sender_id,
        sender_email=sub.sender.email_address,
        submitted_at=submitted_dt,
        financial_request=fin_req,
        lookback_hours=lookback_hours,
    )
    session_summary = analyze_session_events(
        ctx.session_events,
        sender_id=sub.sender.sender_id,
        submitted_at=submitted_dt,
        financial_request=fin_req,
        lookback_hours=lookback_hours,
    )

    for item in mailbox_summary.assessments:
        evd_type = "synthetic" if item.source_type == "SYNTHETIC_DEMO" else "observed"
        findings.append(
            build_finding(
                finding_id=next_fid(),
                code="SUSPICIOUS_FORWARDING_RULE",
                title="Suspicious mailbox forwarding rule activity",
                status=item.status,
                summary=item.reason,
                observed_value=item.observed_value,
                expected_or_baseline=item.expected_or_baseline,
                source_reference=item.source_reference or item.event_id,
                timestamp=item.occurred_at or None,
            )
        )
        evidence.append(
            Evidence(
                evidence_id=next_eid(),
                evidence_type=evd_type,
                description=item.reason,
                source_type=item.source_type,
                source_reference=item.source_reference or item.event_id,
                observed_at=item.occurred_at or None,
            )
        )

    for item in session_summary.assessments:
        evd_type = "synthetic" if item.source_type == "SYNTHETIC_DEMO" else "observed"
        findings.append(
            build_finding(
                finding_id=next_fid(),
                code="ANOMALOUS_SESSION",
                title="Anomalous session activity",
                status=item.status,
                summary=item.reason,
                observed_value=item.observed_value,
                expected_or_baseline=item.expected_or_baseline,
                source_reference=item.source_reference or item.event_id,
                timestamp=item.occurred_at or None,
            )
        )
        evidence.append(
            Evidence(
                evidence_id=next_eid(),
                evidence_type=evd_type,
                description=item.reason,
                source_type=item.source_type,
                source_reference=item.source_reference or item.event_id,
                observed_at=item.occurred_at or None,
            )
        )

    missing_info.extend(mailbox_summary.missing_information)
    missing_info.extend(session_summary.missing_information)

    has_partial = mailbox_summary.has_incomplete_data or session_summary.has_incomplete_data
    status = "partial" if has_partial else "completed"

    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name="behavioural_intelligence",
        status=status,
        findings=findings,
        evidence=evidence,
        missing_information=list(dict.fromkeys(missing_info)),
        model_metadata=None,
    )
