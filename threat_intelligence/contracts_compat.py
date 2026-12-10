"""Temporary contract compatibility layer for FraudLens AI v1.1.

This module provides lightweight dataclasses and serialization helpers matching
Shared Contract v1.1 (Sections B2, B3, C, C1, C2, D) for standalone development
and testing when Member 3's ``backend/schemas.py`` is not yet present in the
repository.

Integration note:
- Do NOT treat this file as the official ``backend/schemas.py``.
- Member 2 adapters accept either ``backend.schemas`` objects, instances of these
  dataclasses, or plain dictionaries conforming to Contract v1.1.
- Once ``backend/schemas.py`` is available, ``to_contract_dict`` and
  ``coerce_submission`` / ``coerce_context`` ensure seamless interoperability,
  and this compatibility layer can be retired or replaced by direct imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

CONTRACT_VERSION = "1.1"

VALID_MODULE_NAMES = frozenset(
    {
        "message_intelligence",
        "sender_intelligence",
        "technical_intelligence",
        "behavioural_intelligence",
        "financial_intelligence",
    }
)

VALID_MODULE_STATUSES = frozenset({"completed", "partial", "failed", "unavailable"})
VALID_FINDING_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE"})
VALID_SEVERITIES = frozenset({"INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"})
VALID_EVIDENCE_TYPES = frozenset({"observed", "derived", "user_provided", "synthetic"})
VALID_TRISTATE = frozenset({"yes", "no", "unknown"})
VALID_CHANNELS = frozenset({"sms", "email", "url", "payment_request", "mixed"})

MEMBER2_FINDING_CODES = frozenset(
    {
        "ORG_DOMAIN_MISMATCH",
        "ORG_REFERENCE_UNAVAILABLE",
        "DISPLAY_NAME_DOMAIN_MISMATCH",
        "LOOKALIKE_DOMAIN",
        "SUSPICIOUS_URL_FEATURES",
        "AUTH_HEADERS_MISSING",
        "SPF_DKIM_DMARC_RESULT",
        "SUSPICIOUS_FORWARDING_RULE",
        "ANOMALOUS_SESSION",
    }
)

MEMBER2_FAIL_SEVERITY_MAP: Dict[str, str] = {
    "ORG_DOMAIN_MISMATCH": "HIGH",
    "DISPLAY_NAME_DOMAIN_MISMATCH": "MEDIUM",
    "LOOKALIKE_DOMAIN": "MEDIUM",
    "SUSPICIOUS_URL_FEATURES": "MEDIUM",
    "SPF_DKIM_DMARC_RESULT": "MEDIUM",
    "SUSPICIOUS_FORWARDING_RULE": "HIGH",
    "ANOMALOUS_SESSION": "HIGH",
}

MISSING_ONLY_CODES = frozenset(
    {
        "ORG_REFERENCE_UNAVAILABLE",
        "AUTH_HEADERS_MISSING",
        "INSUFFICIENT_HISTORY",
    }
)


def parse_iso8601_utc(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO 8601 timestamp with explicit offset and normalize to UTC.

    Returns None if ``value`` is None, empty, or lacks an explicit timezone offset.
    """
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def format_utc_iso8601(dt: Optional[datetime]) -> Optional[str]:
    """Format a timezone-aware datetime as canonical UTC ISO 8601 (``Z``)."""
    if dt is None:
        return None
    utc_dt = dt.astimezone(timezone.utc).replace(microsecond=0)
    return utc_dt.isoformat().replace("+00:00", "Z")


@dataclass
class SubmissionContent:
    """Content section of a v1.1 Submission."""

    subject: Optional[str] = None
    body: Optional[str] = None
    urls: List[str] = field(default_factory=list)
    raw_headers: Optional[str] = None


@dataclass
class SubmissionSender:
    """Sender section of a v1.1 Submission."""

    sender_id: Optional[str] = None
    display_name: Optional[str] = None
    email_address: Optional[str] = None
    phone_number: Optional[str] = None
    claimed_organization: Optional[str] = None
    known_sender: str = "unknown"


@dataclass
class SubmissionContext:
    """Context section of a v1.1 Submission."""

    user_initiated_contact: str = "unknown"
    expected_communication: str = "unknown"
    claimed_transaction_id: Optional[str] = None
    vendor_id: Optional[str] = None
    invoice_id: Optional[str] = None
    beneficiary_id: Optional[str] = None
    amount_minor: Optional[int] = None
    currency: Optional[str] = None


@dataclass
class SubmissionProvenance:
    """Provenance section of a v1.1 Submission."""

    input_mode: str = "synthetic_demo"
    is_synthetic_demo: bool = True


@dataclass
class Submission:
    """Canonical v1.1 Submission."""

    contract_version: str
    submission_id: str
    submitted_at: str
    channel: str
    content: SubmissionContent
    provenance: SubmissionProvenance
    sender: SubmissionSender = field(default_factory=SubmissionSender)
    context: SubmissionContext = field(default_factory=SubmissionContext)
    attachments: List[Any] = field(default_factory=list)


@dataclass
class OrganizationReference:
    """Authoritative organization domain reference record."""

    organization_name: str
    authoritative_domains: List[str]
    source_type: str = "SYNTHETIC_DEMO"
    source_reference: str = "ORG-REF"
    is_synthetic: bool = True


@dataclass
class MailboxRule:
    """Mailbox forwarding/filtering rule details."""

    destination: Optional[str] = None
    actions: List[str] = field(default_factory=list)
    conditions: List[str] = field(default_factory=list)
    is_hidden: bool = False


@dataclass
class MailboxEvent:
    """Mailbox audit event record."""

    event_id: str
    event_type: str
    actor_id: Optional[str]
    occurred_at: Optional[str]
    rule: MailboxRule
    source_type: str = "SYNTHETIC_DEMO"
    source_reference: Optional[str] = None


@dataclass
class SessionEvent:
    """Identity provider / session audit event record."""

    event_id: str
    event_type: str
    actor_id: Optional[str]
    occurred_at: Optional[str]
    ip_address: Optional[str] = None
    device_id: Optional[str] = None
    device_known: str = "unknown"
    geo_context: str = "unknown"
    source_type: str = "SYNTHETIC_DEMO"
    source_reference: Optional[str] = None


@dataclass
class AnalysisContext:
    """Canonical v1.1 AnalysisContext.

    Note: ``None`` represents an absent/unavailable source, whereas ``[]``
    represents a supplied empty dataset.
    """

    mailbox_events: Optional[List[Union[MailboxEvent, Dict[str, Any]]]] = field(
        default_factory=list
    )
    session_events: Optional[List[Union[SessionEvent, Dict[str, Any]]]] = field(
        default_factory=list
    )
    erp_master_data_events: Optional[List[Dict[str, Any]]] = field(
        default_factory=list
    )
    payment_history: Optional[List[Dict[str, Any]]] = field(default_factory=list)
    organization_reference_data: Optional[
        List[Union[OrganizationReference, Dict[str, Any]]]
    ] = field(default_factory=list)
    execution_mode: str = "demo"


@dataclass
class Finding:
    """Canonical v1.1 Finding."""

    finding_id: str
    code: str
    title: str
    severity: str
    status: str
    summary: str
    observed_value: Any = None
    expected_or_baseline: Any = None
    source_reference: Optional[str] = None
    timestamp: Optional[str] = None
    module_confidence: Optional[float] = None


@dataclass
class Evidence:
    """Canonical v1.1 Evidence item."""

    evidence_id: str
    evidence_type: str
    description: str
    source_type: str
    source_reference: Optional[str] = None
    observed_at: Optional[str] = None


@dataclass
class ModuleResult:
    """Canonical v1.1 ModuleResult."""

    contract_version: str
    module_name: str
    status: str
    findings: List[Finding] = field(default_factory=list)
    evidence: List[Evidence] = field(default_factory=list)
    missing_information: List[str] = field(default_factory=list)
    model_metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a contract-compliant JSON-ready dictionary."""
        return asdict(self)


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or dictionary key safely."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def coerce_submission(raw: Union[Submission, Dict[str, Any], Any]) -> Submission:
    """Convert a dict, Pydantic model, or dataclass into a Submission."""
    if isinstance(raw, Submission):
        return raw

    content_raw = _get_attr(raw, "content") or {}
    sender_raw = _get_attr(raw, "sender") or {}
    context_raw = _get_attr(raw, "context") or {}
    prov_raw = _get_attr(raw, "provenance") or {}

    content = SubmissionContent(
        subject=_get_attr(content_raw, "subject"),
        body=_get_attr(content_raw, "body"),
        urls=list(_get_attr(content_raw, "urls") or []),
        raw_headers=_get_attr(content_raw, "raw_headers"),
    )
    sender = SubmissionSender(
        sender_id=_get_attr(sender_raw, "sender_id"),
        display_name=_get_attr(sender_raw, "display_name"),
        email_address=_get_attr(sender_raw, "email_address"),
        phone_number=_get_attr(sender_raw, "phone_number"),
        claimed_organization=_get_attr(sender_raw, "claimed_organization"),
        known_sender=_get_attr(sender_raw, "known_sender") or "unknown",
    )
    context = SubmissionContext(
        user_initiated_contact=_get_attr(context_raw, "user_initiated_contact")
        or "unknown",
        expected_communication=_get_attr(context_raw, "expected_communication")
        or "unknown",
        claimed_transaction_id=_get_attr(context_raw, "claimed_transaction_id"),
        vendor_id=_get_attr(context_raw, "vendor_id"),
        invoice_id=_get_attr(context_raw, "invoice_id"),
        beneficiary_id=_get_attr(context_raw, "beneficiary_id"),
        amount_minor=_get_attr(context_raw, "amount_minor"),
        currency=_get_attr(context_raw, "currency"),
    )
    provenance = SubmissionProvenance(
        input_mode=_get_attr(prov_raw, "input_mode") or "synthetic_demo",
        is_synthetic_demo=bool(_get_attr(prov_raw, "is_synthetic_demo", True)),
    )
    return Submission(
        contract_version=str(_get_attr(raw, "contract_version", CONTRACT_VERSION)),
        submission_id=str(_get_attr(raw, "submission_id", "")),
        submitted_at=str(_get_attr(raw, "submitted_at", "")),
        channel=str(_get_attr(raw, "channel", "email")),
        content=content,
        provenance=provenance,
        sender=sender,
        context=context,
        attachments=list(_get_attr(raw, "attachments") or []),
    )


def coerce_context(
    raw: Optional[Union[AnalysisContext, Dict[str, Any], Any]]
) -> AnalysisContext:
    """Convert a dict, Pydantic model, or dataclass into an AnalysisContext."""
    if raw is None:
        return AnalysisContext(
            mailbox_events=None,
            session_events=None,
            erp_master_data_events=None,
            payment_history=None,
            organization_reference_data=None,
            execution_mode="demo",
        )
    if isinstance(raw, AnalysisContext):
        return raw

    return AnalysisContext(
        mailbox_events=_get_attr(raw, "mailbox_events"),
        session_events=_get_attr(raw, "session_events"),
        erp_master_data_events=_get_attr(raw, "erp_master_data_events"),
        payment_history=_get_attr(raw, "payment_history"),
        organization_reference_data=_get_attr(raw, "organization_reference_data"),
        execution_mode=str(_get_attr(raw, "execution_mode", "demo")),
    )


def build_finding(
    *,
    finding_id: str,
    code: str,
    title: str,
    status: str,
    summary: str,
    observed_value: Any = None,
    expected_or_baseline: Any = None,
    source_reference: Optional[str] = None,
    timestamp: Optional[str] = None,
    module_confidence: Optional[float] = None,
) -> Finding:
    """Construct a Finding with severity strictly enforced by Contract v1.1 B3."""
    if code not in MEMBER2_FINDING_CODES:
        raise ValueError(f"Invalid Member 2 finding code: {code}")
    if status not in VALID_FINDING_STATUSES:
        raise ValueError(f"Invalid finding status: {status}")
    if code in MISSING_ONLY_CODES and status != "UNKNOWN":
        raise ValueError(f"Missing-only code {code} must use status UNKNOWN")

    if status == "FAIL":
        severity = MEMBER2_FAIL_SEVERITY_MAP[code]
    else:
        severity = "INFO"

    return Finding(
        finding_id=finding_id,
        code=code,
        title=title,
        severity=severity,
        status=status,
        summary=summary,
        observed_value=observed_value,
        expected_or_baseline=expected_or_baseline,
        source_reference=source_reference,
        timestamp=timestamp,
        module_confidence=module_confidence,
    )


def is_financial_request(submission: Submission) -> bool:
    """Return True if submission is a financial request per Contract v1.1 C1."""
    if submission.channel == "payment_request":
        return True
    ctx = submission.context
    return any(
        val is not None
        for val in (ctx.vendor_id, ctx.invoice_id, ctx.beneficiary_id, ctx.amount_minor)
    )
