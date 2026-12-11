"""Deterministic mandatory policy engine for FraudLens AI v1.1.

Owned by Member 3. Implements POL-001 through POL-005 per Section B4.
Policies may raise the final risk classification, never lower it.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List, Set

from backend.schemas import (
    FindingCode,
    FindingStatus,
    ModuleName,
    ModuleResult,
    Submission,
)

DEFAULT_CORRELATION_WINDOW_HOURS = 48.0


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _within_correlation_window(
    finding_timestamp: str | None,
    submitted_at: str,
    window_hours: float,
) -> bool:
    if finding_timestamp is None:
        return True
    sub_dt = _parse_utc(submitted_at)
    evt_dt = _parse_utc(finding_timestamp)
    earliest = sub_dt - timedelta(hours=window_hours)
    return earliest <= evt_dt <= sub_dt


def evaluate_policies(
    submission: Submission,
    module_results: List[ModuleResult],
    *,
    correlation_window_hours: float = DEFAULT_CORRELATION_WINDOW_HOURS,
) -> List[str]:
    """Evaluate mandatory policies POL-001..POL-005 and return sorted unique policy IDs."""
    triggered: Set[str] = set()

    for mr in module_results:
        for finding in mr.findings:
            if finding.status != FindingStatus.FAIL.value:
                continue

            code = finding.code

            # POL-001: NEW_BENEFICIARY FAIL
            if code == FindingCode.NEW_BENEFICIARY.value and mr.module_name == ModuleName.FINANCIAL_INTELLIGENCE.value:
                triggered.add("POL-001")

            # POL-002: SECRET_DISCLOSURE_REQUEST FAIL
            elif code == FindingCode.SECRET_DISCLOSURE_REQUEST.value and mr.module_name == ModuleName.MESSAGE_INTELLIGENCE.value:
                triggered.add("POL-002")

            # POL-003: ORG_DOMAIN_MISMATCH FAIL (only FAIL triggers; UNKNOWN does not)
            elif code == FindingCode.ORG_DOMAIN_MISMATCH.value and mr.module_name == ModuleName.SENDER_INTELLIGENCE.value:
                triggered.add("POL-003")

            # POL-004: DUPLICATE_INVOICE FAIL
            elif code == FindingCode.DUPLICATE_INVOICE.value and mr.module_name == ModuleName.FINANCIAL_INTELLIGENCE.value:
                triggered.add("POL-004")

            # POL-005: SUSPICIOUS_FORWARDING_RULE or ANOMALOUS_SESSION FAIL linked to financial request within window
            elif (
                code in (
                    FindingCode.SUSPICIOUS_FORWARDING_RULE.value,
                    FindingCode.ANOMALOUS_SESSION.value,
                )
                and mr.module_name == ModuleName.BEHAVIOURAL_INTELLIGENCE.value
                and submission.is_financial_request
                and _within_correlation_window(
                    finding.timestamp,
                    submission.submitted_at,
                    correlation_window_hours,
                )
            ):
                triggered.add("POL-005")

    return sorted(triggered, key=lambda p: int(p.split("-")[1]))
