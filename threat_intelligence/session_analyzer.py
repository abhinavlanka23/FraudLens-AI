"""Session event analyzer for unfamiliar device/IP and session anomalies.

Implements FraudLens AI v1.1 (Section D2 & Member 2):
- Evaluates explicitly supplied SessionEvent records only.
- Enforces configurable correlation window (default 48 hours inclusive before submitted_at).
- Excludes future events and events outside the window.
- Matches actor_id == sender_id (never display_name).
- Session LOGIN_SUCCESS with device_known=no -> FAIL when linked to financial request.
- Unfamiliar IP alone without baseline is UNKNOWN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence

from threat_intelligence.contracts_compat import format_utc_iso8601, parse_iso8601_utc

DEFAULT_LOOKBACK_HOURS = 48.0


@dataclass
class SessionAssessment:
    """Assessment of a single relevant session event."""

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
class SessionAnalysisSummary:
    """Aggregated result of analyzing supplied session events."""

    assessments: List[SessionAssessment] = field(default_factory=list)
    missing_information: List[str] = field(default_factory=list)
    has_incomplete_data: bool = False


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def analyze_session_events(
    session_events: Optional[Sequence[Any]],
    *,
    sender_id: Optional[str],
    submitted_at: Optional[datetime],
    financial_request: bool,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
    known_ip_baseline: Optional[Sequence[str]] = None,
) -> SessionAnalysisSummary:
    """Analyze supplied session events within the correlation window."""
    if session_events is None:
        return SessionAnalysisSummary(
            assessments=[],
            missing_information=["Session events source is unavailable."],
            has_incomplete_data=True,
        )

    if len(session_events) == 0:
        return SessionAnalysisSummary()

    if submitted_at is None:
        return SessionAnalysisSummary(
            assessments=[],
            missing_information=[
                "Submission timestamp is missing or invalid; session event chronology cannot be evaluated."
            ],
            has_incomplete_data=True,
        )

    if not sender_id or not str(sender_id).strip():
        return SessionAnalysisSummary(
            assessments=[],
            missing_information=[
                "Sender ID is missing; session events cannot be linked to an actor."
            ],
            has_incomplete_data=True,
        )

    sender_id_norm = str(sender_id).strip()
    window_start = submitted_at - timedelta(hours=lookback_hours)
    baseline_ips = {ip.strip() for ip in (known_ip_baseline or []) if ip and ip.strip()}

    assessments: List[SessionAssessment] = []
    missing_info: List[str] = []
    has_incomplete = False

    for ev in session_events:
        ev_id = str(_get(ev, "event_id", "UNKNOWN-SE"))
        ev_type = str(_get(ev, "event_type", ""))
        actor_id = _get(ev, "actor_id")
        occurred_raw = _get(ev, "occurred_at")
        src_type = str(_get(ev, "source_type", "SYNTHETIC_DEMO"))
        src_ref = _get(ev, "source_reference")

        if not actor_id or not str(actor_id).strip():
            has_incomplete = True
            missing_info.append(
                f"Session event '{ev_id}' is missing actor_id and cannot be correlated."
            )
            assessments.append(
                SessionAssessment(
                    event_id=ev_id,
                    event_type=ev_type,
                    occurred_at=str(occurred_raw or ""),
                    source_type=src_type,
                    source_reference=src_ref,
                    status="UNKNOWN",
                    reason="Session event lacks actor_id for sender linkage.",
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
                f"Session event '{ev_id}' has missing or invalid occurred_at timestamp."
            )
            assessments.append(
                SessionAssessment(
                    event_id=ev_id,
                    event_type=ev_type,
                    occurred_at="",
                    source_type=src_type,
                    source_reference=src_ref,
                    status="UNKNOWN",
                    reason="Session event lacks a valid ISO 8601 timestamp.",
                    observed_value={"event_id": ev_id, "occurred_at": occurred_raw},
                    expected_or_baseline="Valid UTC ISO 8601 timestamp",
                )
            )
            continue

        if occurred_dt > submitted_at or occurred_dt < window_start:
            continue

        if ev_type != "LOGIN_SUCCESS":
            continue

        device_known = str(_get(ev, "device_known", "unknown")).lower()
        device_id = _get(ev, "device_id")
        ip_address = _get(ev, "ip_address")
        geo_context = _get(ev, "geo_context", "unknown")
        obs_ts = format_utc_iso8601(occurred_dt) or ""

        observed = {
            "event_id": ev_id,
            "event_type": ev_type,
            "device_id": device_id,
            "device_known": device_known,
            "ip_address": ip_address,
            "geo_context": geo_context,
            "financial_request_context": financial_request,
        }

        if device_known == "no":
            if financial_request:
                assessments.append(
                    SessionAssessment(
                        event_id=ev_id,
                        event_type=ev_type,
                        occurred_at=obs_ts,
                        source_type=src_type,
                        source_reference=src_ref,
                        status="FAIL",
                        reason=(
                            "Successful login from an unfamiliar device (device_known='no') "
                            "occurred within the correlation window prior to a financial request. "
                            "Correlation is an indicator, not proof of compromise."
                        ),
                        observed_value=observed,
                        expected_or_baseline="Known device (device_known='yes')",
                    )
                )
            else:
                assessments.append(
                    SessionAssessment(
                        event_id=ev_id,
                        event_type=ev_type,
                        occurred_at=obs_ts,
                        source_type=src_type,
                        source_reference=src_ref,
                        status="NOT_APPLICABLE",
                        reason=(
                            "Unfamiliar device login observed within window, but "
                            "submission is not a financial request (POL-005 requires "
                            "financial context)."
                        ),
                        observed_value=observed,
                        expected_or_baseline="Known device (device_known='yes')",
                    )
                )
        elif device_known == "unknown" and ip_address and not baseline_ips:
            # Per Section D2: unfamiliar IP alone without baseline is UNKNOWN.
            has_incomplete = True
            missing_info.append(
                f"No IP baseline supplied to evaluate session event '{ev_id}' IP address."
            )
            assessments.append(
                SessionAssessment(
                    event_id=ev_id,
                    event_type=ev_type,
                    occurred_at=obs_ts,
                    source_type=src_type,
                    source_reference=src_ref,
                    status="UNKNOWN",
                    reason=(
                        "Session IP address observed without an established IP baseline; "
                        "cannot classify IP familiarity."
                    ),
                    observed_value=observed,
                    expected_or_baseline="Established IP baseline",
                )
            )

    return SessionAnalysisSummary(
        assessments=assessments,
        missing_information=list(dict.fromkeys(missing_info)),
        has_incomplete_data=has_incomplete,
    )
