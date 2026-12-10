"""Mailbox event analyzer for suspicious forwarding and hiding rules.

Implements FraudLens AI v1.1 (Section D2 & Member 2):
- Evaluates explicitly supplied MailboxEvent records only.
- Enforces configurable correlation window (default 48 hours inclusive before submitted_at).
- Excludes future events and events outside the window.
- Matches actor_id == sender_id (never display_name).
- Rule created/modified with external forwarding plus DELETE or hidden or
  invoice/payment/refund/wire/overpayment condition -> FAIL when linked to
  a financial request. Deletion alone is not suspicious.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence

from threat_intelligence.contracts_compat import format_utc_iso8601, parse_iso8601_utc
from threat_intelligence.domain_analyzer import normalize_domain
from threat_intelligence.sender_analyzer import parse_sender_email

DEFAULT_LOOKBACK_HOURS = 48.0
_SUSPICIOUS_ACTIONS = frozenset({"DELETE", "PERMANENT_DELETE", "ARCHIVE"})
_FINANCIAL_CONDITION_KEYWORDS = (
    "invoice",
    "payment",
    "refund",
    "wire",
    "overpayment",
)


@dataclass
class MailboxRuleAssessment:
    """Assessment of a single relevant mailbox event."""

    event_id: str
    event_type: str
    occurred_at: str
    source_type: str
    source_reference: Optional[str]
    status: str  # "FAIL" | "UNKNOWN" | "NOT_APPLICABLE"
    reason: str
    observed_value: Dict[str, Any]
    expected_or_baseline: Any


@dataclass
class MailboxAnalysisSummary:
    """Aggregated result of analyzing supplied mailbox events."""

    assessments: List[MailboxRuleAssessment] = field(default_factory=list)
    missing_information: List[str] = field(default_factory=list)
    has_incomplete_data: bool = False


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_destination_domain(destination: Optional[str]) -> Optional[str]:
    """Extract and normalize the domain from a forwarding destination."""
    if not destination or not isinstance(destination, str):
        return None
    trimmed = destination.strip()
    if not trimmed:
        return None
    if "@" in trimmed:
        parsed = parse_sender_email(trimmed)
        return parsed.normalized_domain if parsed.is_valid else None
    nd = normalize_domain(trimmed)
    return nd.normalized if nd.is_valid else None


def analyze_mailbox_events(
    mailbox_events: Optional[Sequence[Any]],
    *,
    sender_id: Optional[str],
    sender_email: Optional[str],
    submitted_at: Optional[datetime],
    financial_request: bool,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
) -> MailboxAnalysisSummary:
    """Analyze supplied mailbox events within the correlation window."""
    if mailbox_events is None:
        return MailboxAnalysisSummary(
            assessments=[],
            missing_information=["Mailbox events source is unavailable."],
            has_incomplete_data=True,
        )

    if len(mailbox_events) == 0:
        return MailboxAnalysisSummary()

    if submitted_at is None:
        return MailboxAnalysisSummary(
            assessments=[],
            missing_information=[
                "Submission timestamp is missing or invalid; mailbox event chronology cannot be evaluated."
            ],
            has_incomplete_data=True,
        )

    if not sender_id or not str(sender_id).strip():
        return MailboxAnalysisSummary(
            assessments=[],
            missing_information=[
                "Sender ID is missing; mailbox events cannot be linked to an actor."
            ],
            has_incomplete_data=True,
        )

    sender_id_norm = str(sender_id).strip()
    window_start = submitted_at - timedelta(hours=lookback_hours)
    parsed_sender = parse_sender_email(sender_email)
    sender_domain = parsed_sender.normalized_domain if parsed_sender.is_valid else None

    assessments: List[MailboxRuleAssessment] = []
    missing_info: List[str] = []
    has_incomplete = False

    for ev in mailbox_events:
        ev_id = str(_get(ev, "event_id", "UNKNOWN-EV"))
        ev_type = str(_get(ev, "event_type", ""))
        actor_id = _get(ev, "actor_id")
        occurred_raw = _get(ev, "occurred_at")
        src_type = str(_get(ev, "source_type", "SYNTHETIC_DEMO"))
        src_ref = _get(ev, "source_reference")

        if not actor_id or not str(actor_id).strip():
            has_incomplete = True
            missing_info.append(
                f"Mailbox event '{ev_id}' is missing actor_id and cannot be correlated."
            )
            assessments.append(
                MailboxRuleAssessment(
                    event_id=ev_id,
                    event_type=ev_type,
                    occurred_at=str(occurred_raw or ""),
                    source_type=src_type,
                    source_reference=src_ref,
                    status="UNKNOWN",
                    reason="Mailbox event lacks actor_id for sender linkage.",
                    observed_value={"event_id": ev_id, "actor_id": None},
                    expected_or_baseline=sender_id_norm,
                )
            )
            continue

        if str(actor_id).strip() != sender_id_norm:
            continue

        occurred_dt = parse_iso8601_utc(occurred_raw)
        if occurred_dt is None:
            has_incomplete = True
            missing_info.append(
                f"Mailbox event '{ev_id}' has missing or invalid occurred_at timestamp."
            )
            assessments.append(
                MailboxRuleAssessment(
                    event_id=ev_id,
                    event_type=ev_type,
                    occurred_at="",
                    source_type=src_type,
                    source_reference=src_ref,
                    status="UNKNOWN",
                    reason="Mailbox event lacks a valid ISO 8601 timestamp.",
                    observed_value={"event_id": ev_id, "occurred_at": occurred_raw},
                    expected_or_baseline="Valid UTC ISO 8601 timestamp",
                )
            )
            continue

        # Exclude future events and events outside the lookback window.
        if occurred_dt > submitted_at or occurred_dt < window_start:
            continue

        # Rule deletion alone is not suspicious (Section D2).
        if ev_type == "FORWARDING_RULE_DELETED":
            continue

        if ev_type not in ("FORWARDING_RULE_CREATED", "FORWARDING_RULE_MODIFIED"):
            continue

        rule = _get(ev, "rule") or {}
        destination = _get(rule, "destination")
        actions = [str(a).upper() for a in (_get(rule, "actions") or [])]
        conditions = [str(c) for c in (_get(rule, "conditions") or [])]
        is_hidden = bool(_get(rule, "is_hidden", False))

        dest_domain = _extract_destination_domain(destination)
        has_delete_or_archive = any(act in _SUSPICIOUS_ACTIONS for act in actions)
        matched_keywords = [
            kw
            for kw in _FINANCIAL_CONDITION_KEYWORDS
            if any(kw in cond.lower() for cond in conditions)
        ]
        has_financial_condition = bool(matched_keywords)
        has_suspicious_modifier = (
            has_delete_or_archive or is_hidden or has_financial_condition
        )

        obs_ts = format_utc_iso8601(occurred_dt) or ""

        if sender_domain is None or dest_domain is None:
            if has_suspicious_modifier:
                has_incomplete = True
                missing_info.append(
                    f"Mailbox event '{ev_id}' has unknown sender or destination domain."
                )
                assessments.append(
                    MailboxRuleAssessment(
                        event_id=ev_id,
                        event_type=ev_type,
                        occurred_at=obs_ts,
                        source_type=src_type,
                        source_reference=src_ref,
                        status="UNKNOWN",
                        reason=(
                            "Suspicious mailbox rule actions/conditions observed, but "
                            "external forwarding status is unknown due to missing domain."
                        ),
                        observed_value={
                            "event_id": ev_id,
                            "destination_domain": dest_domain,
                            "sender_domain": sender_domain,
                            "actions": actions,
                            "conditions": conditions,
                            "is_hidden": is_hidden,
                        },
                        expected_or_baseline=sender_domain,
                    )
                )
            continue

        is_external = dest_domain != sender_domain
        if not is_external or not has_suspicious_modifier:
            continue

        observed = {
            "event_id": ev_id,
            "event_type": ev_type,
            "destination_domain": dest_domain,
            "sender_domain": sender_domain,
            "actions": actions,
            "conditions": conditions,
            "is_hidden": is_hidden,
            "matched_financial_conditions": matched_keywords,
            "financial_request_context": financial_request,
        }

        if not financial_request:
            assessments.append(
                MailboxRuleAssessment(
                    event_id=ev_id,
                    event_type=ev_type,
                    occurred_at=obs_ts,
                    source_type=src_type,
                    source_reference=src_ref,
                    status="NOT_APPLICABLE",
                    reason=(
                        "External forwarding rule with suspicious modifiers observed "
                        "within window, but submission is not a financial request "
                        "(POL-005 requires financial context)."
                    ),
                    observed_value=observed,
                    expected_or_baseline=sender_domain,
                )
            )
        else:
            assessments.append(
                MailboxRuleAssessment(
                    event_id=ev_id,
                    event_type=ev_type,
                    occurred_at=obs_ts,
                    source_type=src_type,
                    source_reference=src_ref,
                    status="FAIL",
                    reason=(
                        f"External forwarding rule ({ev_type}) to '{dest_domain}' with "
                        "suspicious modifiers (delete/archive, hidden rule, or "
                        "financial condition) occurred within the correlation window "
                        "prior to a financial request."
                    ),
                    observed_value=observed,
                    expected_or_baseline=f"Internal/no suspicious forwarding for {sender_domain}",
                )
            )

    return MailboxAnalysisSummary(
        assessments=assessments,
        missing_information=list(dict.fromkeys(missing_info)),
        has_incomplete_data=has_incomplete,
    )
