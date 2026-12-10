"""Standalone Contract v1.1 mirror schemas for Member 1 modules.

These lightweight dataclass schemas mirror Contract v1.1 (Sections B, C, D)
with strict validation and UTC ISO-8601 normalization so Member 1 modules
run independently even before Member 3 pushes ``backend/schemas.py``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import re
from typing import Any, Mapping, Optional, Sequence


CONTRACT_VERSION = "1.1"
MAX_STRING_BYTES = 64 * 1024  # 64 KiB per Contract Section C
MAX_ARRAY_LEN = 1000  # 1000 items per Contract Section C

_ISO_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


class SchemaValidationError(ValueError):
    """Raised when an input or output violates Contract v1.1 rules."""


class ModuleName(str, Enum):
    MESSAGE_INTELLIGENCE = "message_intelligence"
    SENDER_INTELLIGENCE = "sender_intelligence"
    TECHNICAL_INTELLIGENCE = "technical_intelligence"
    BEHAVIOURAL_INTELLIGENCE = "behavioural_intelligence"
    FINANCIAL_INTELLIGENCE = "financial_intelligence"


class ModuleStatus(str, Enum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


class FindingStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class Severity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Channel(str, Enum):
    SMS = "sms"
    EMAIL = "email"
    URL = "url"
    PAYMENT_REQUEST = "payment_request"
    MIXED = "mixed"


class TriState(str, Enum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class InputMode(str, Enum):
    USER_SUBMITTED = "user_submitted"
    IMPORTED_FILE = "imported_file"
    SYNTHETIC_DEMO = "synthetic_demo"
    TEST_FIXTURE = "test_fixture"


class EvidenceType(str, Enum):
    OBSERVED = "observed"
    DERIVED = "derived"
    USER_PROVIDED = "user_provided"
    SYNTHETIC = "synthetic"


class ExecutionMode(str, Enum):
    DEMO = "demo"
    TEST = "test"
    PRODUCTION = "production"


class MailboxEventType(str, Enum):
    FORWARDING_RULE_CREATED = "FORWARDING_RULE_CREATED"
    FORWARDING_RULE_MODIFIED = "FORWARDING_RULE_MODIFIED"
    FORWARDING_RULE_DELETED = "FORWARDING_RULE_DELETED"


class SessionEventType(str, Enum):
    LOGIN_SUCCESS = "LOGIN_SUCCESS"
    LOGIN_FAILURE = "LOGIN_FAILURE"
    MFA_METHOD_CHANGED = "MFA_METHOD_CHANGED"
    PASSWORD_RESET = "PASSWORD_RESET"
    SESSION_REVOKED = "SESSION_REVOKED"


class ErpEventType(str, Enum):
    VENDOR_CREATED = "VENDOR_CREATED"
    VENDOR_UPDATED = "VENDOR_UPDATED"
    BENEFICIARY_BANK_DETAILS_CHANGED = "BENEFICIARY_BANK_DETAILS_CHANGED"
    BENEFICIARY_ADDED = "BENEFICIARY_ADDED"
    BENEFICIARY_DISABLED = "BENEFICIARY_DISABLED"


class PaymentStatus(str, Enum):
    DRAFT = "DRAFT"
    REQUESTED = "REQUESTED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    PAID = "PAID"
    CANCELLED = "CANCELLED"
    REVERSED = "REVERSED"


MEMBER_1_ALLOWED_CODES = frozenset(
    {
        "SECRET_DISCLOSURE_REQUEST",
        "MESSAGE_CLASSIFIED_SUSPICIOUS",
        "NEW_BENEFICIARY",
        "DUPLICATE_INVOICE",
        "AMOUNT_ANOMALY",
        "INSUFFICIENT_HISTORY",
    }
)

MEMBER_1_CODE_MODULE_MAP: dict[str, ModuleName] = {
    "SECRET_DISCLOSURE_REQUEST": ModuleName.MESSAGE_INTELLIGENCE,
    "MESSAGE_CLASSIFIED_SUSPICIOUS": ModuleName.MESSAGE_INTELLIGENCE,
    "NEW_BENEFICIARY": ModuleName.FINANCIAL_INTELLIGENCE,
    "DUPLICATE_INVOICE": ModuleName.FINANCIAL_INTELLIGENCE,
    "AMOUNT_ANOMALY": ModuleName.FINANCIAL_INTELLIGENCE,
    "INSUFFICIENT_HISTORY": ModuleName.FINANCIAL_INTELLIGENCE,
}

MEMBER_1_FAIL_SEVERITY_MAP: dict[str, Severity] = {
    "SECRET_DISCLOSURE_REQUEST": Severity.CRITICAL,
    "MESSAGE_CLASSIFIED_SUSPICIOUS": Severity.MEDIUM,
    "NEW_BENEFICIARY": Severity.HIGH,
    "DUPLICATE_INVOICE": Severity.HIGH,
    "AMOUNT_ANOMALY": Severity.MEDIUM,
}


def _check_unknown_keys(
    data: Mapping[str, Any], allowed_keys: set[str], context_name: str
) -> None:
    extra = set(data.keys()) - allowed_keys
    if extra:
        raise SchemaValidationError(
            f"Unknown keys in {context_name}: {sorted(extra)}"
        )


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{name} must be an object/mapping.")
    return value


def _validate_str(
    value: Any,
    name: str,
    *,
    nullable: bool = False,
    nonempty: bool = False,
) -> Optional[str]:
    if value is None:
        if nullable:
            return None
        raise SchemaValidationError(f"{name} is required and cannot be null.")
    if not isinstance(value, str):
        raise SchemaValidationError(f"{name} must be a string.")
    if len(value.encode("utf-8")) > MAX_STRING_BYTES:
        raise SchemaValidationError(
            f"{name} exceeds maximum string size of {MAX_STRING_BYTES} bytes."
        )
    if nonempty and not value.strip():
        raise SchemaValidationError(f"{name} must be a non-empty string.")
    return value


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise SchemaValidationError(f"{name} must be a boolean.")
    return value


def _validate_enum(value: Any, enum_cls: type[Enum], name: str) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError(f"{name} must be a string enum.")
    try:
        return enum_cls(value).value
    except ValueError as exc:
        valid = [item.value for item in enum_cls]
        raise SchemaValidationError(
            f"Invalid {name}={value!r}; expected one of {valid}."
        ) from exc


def _validate_str_list(
    value: Any, name: str, *, nonempty_items: bool = False
) -> list[str]:
    if not isinstance(value, list):
        raise SchemaValidationError(f"{name} must be a list of strings.")
    if len(value) > MAX_ARRAY_LEN:
        raise SchemaValidationError(
            f"{name} exceeds max array length {MAX_ARRAY_LEN}."
        )
    result: list[str] = []
    for idx, item in enumerate(value):
        validated = _validate_str(
            item, f"{name}[{idx}]", nullable=False, nonempty=nonempty_items
        )
        assert validated is not None
        result.append(validated)
    return result


def parse_utc_timestamp(value: str, name: str = "timestamp") -> datetime:
    """Parse an ISO-8601 timestamp with explicit offset and normalize to UTC."""
    _validate_str(value, name, nullable=False, nonempty=True)
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise SchemaValidationError(
            f"Malformed ISO-8601 timestamp for {name}: {value!r}"
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise SchemaValidationError(
            f"Timestamp {name} must include an explicit timezone offset: {value!r}"
        )
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical UTC ISO-8601 with trailing Z."""
    if dt.tzinfo is None:
        raise SchemaValidationError("Cannot format naive datetime without timezone.")
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_utc_timestamp(
    value: Optional[str], name: str = "timestamp", *, nullable: bool = False
) -> Optional[str]:
    """Validate and normalize an ISO-8601 timestamp string to canonical UTC."""
    if value is None:
        if nullable:
            return None
        raise SchemaValidationError(f"{name} cannot be null.")
    return format_utc_timestamp(parse_utc_timestamp(value, name=name))


def _validate_amount_minor(
    amount_minor: Any, currency: Any
) -> tuple[Optional[int], Optional[str]]:
    if (amount_minor is None) != (currency is None):
        raise SchemaValidationError(
            "context.amount_minor and context.currency must both be present or both null."
        )
    if amount_minor is None:
        return None, None
    if isinstance(amount_minor, bool) or not isinstance(amount_minor, int):
        raise SchemaValidationError(
            "context.amount_minor must be an integer (no floats for money)."
        )
    if amount_minor < 0:
        raise SchemaValidationError("context.amount_minor cannot be negative.")
    validated_currency = _validate_str(
        currency, "context.currency", nullable=False, nonempty=True
    )
    assert validated_currency is not None
    if not _ISO_CURRENCY_RE.match(validated_currency):
        raise SchemaValidationError(
            f"context.currency must be a 3-letter uppercase ISO 4217 code, got {validated_currency!r}."
        )
    return amount_minor, validated_currency


@dataclass(frozen=True)
class Content:
    subject: Optional[str] = None
    body: Optional[str] = None
    urls: list[str] = field(default_factory=list)
    raw_headers: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Content:
        mapping = _require_mapping(data, "content")
        _check_unknown_keys(
            mapping, {"subject", "body", "urls", "raw_headers"}, "content"
        )
        subject = _validate_str(mapping.get("subject"), "content.subject", nullable=True)
        body = _validate_str(mapping.get("body"), "content.body", nullable=True)
        urls_raw = mapping.get("urls", [])
        if urls_raw is None:
            urls_raw = []
        urls = _validate_str_list(urls_raw, "content.urls", nonempty_items=True)
        raw_headers = _validate_str(
            mapping.get("raw_headers"), "content.raw_headers", nullable=True
        )
        return cls(subject=subject, body=body, urls=urls, raw_headers=raw_headers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "body": self.body,
            "urls": list(self.urls),
            "raw_headers": self.raw_headers,
        }


@dataclass(frozen=True)
class Sender:
    sender_id: Optional[str] = None
    display_name: Optional[str] = None
    email_address: Optional[str] = None
    phone_number: Optional[str] = None
    claimed_organization: Optional[str] = None
    known_sender: str = TriState.UNKNOWN.value

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> Sender:
        if data is None:
            return cls()
        mapping = _require_mapping(data, "sender")
        _check_unknown_keys(
            mapping,
            {
                "sender_id",
                "display_name",
                "email_address",
                "phone_number",
                "claimed_organization",
                "known_sender",
            },
            "sender",
        )
        known_raw = mapping.get("known_sender", TriState.UNKNOWN.value)
        if known_raw is None:
            known_raw = TriState.UNKNOWN.value
        return cls(
            sender_id=_validate_str(
                mapping.get("sender_id"), "sender.sender_id", nullable=True
            ),
            display_name=_validate_str(
                mapping.get("display_name"), "sender.display_name", nullable=True
            ),
            email_address=_validate_str(
                mapping.get("email_address"), "sender.email_address", nullable=True
            ),
            phone_number=_validate_str(
                mapping.get("phone_number"), "sender.phone_number", nullable=True
            ),
            claimed_organization=_validate_str(
                mapping.get("claimed_organization"),
                "sender.claimed_organization",
                nullable=True,
            ),
            known_sender=_validate_enum(known_raw, TriState, "sender.known_sender"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sender_id": self.sender_id,
            "display_name": self.display_name,
            "email_address": self.email_address,
            "phone_number": self.phone_number,
            "claimed_organization": self.claimed_organization,
            "known_sender": self.known_sender,
        }


@dataclass(frozen=True)
class SubmissionContext:
    user_initiated_contact: str = TriState.UNKNOWN.value
    expected_communication: str = TriState.UNKNOWN.value
    claimed_transaction_id: Optional[str] = None
    vendor_id: Optional[str] = None
    invoice_id: Optional[str] = None
    beneficiary_id: Optional[str] = None
    amount_minor: Optional[int] = None
    currency: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> SubmissionContext:
        if data is None:
            return cls()
        mapping = _require_mapping(data, "context")
        _check_unknown_keys(
            mapping,
            {
                "user_initiated_contact",
                "expected_communication",
                "claimed_transaction_id",
                "vendor_id",
                "invoice_id",
                "beneficiary_id",
                "amount_minor",
                "currency",
            },
            "context",
        )
        uic_raw = mapping.get("user_initiated_contact", TriState.UNKNOWN.value)
        if uic_raw is None:
            uic_raw = TriState.UNKNOWN.value
        ec_raw = mapping.get("expected_communication", TriState.UNKNOWN.value)
        if ec_raw is None:
            ec_raw = TriState.UNKNOWN.value
        amount_minor, currency = _validate_amount_minor(
            mapping.get("amount_minor"), mapping.get("currency")
        )
        return cls(
            user_initiated_contact=_validate_enum(
                uic_raw, TriState, "context.user_initiated_contact"
            ),
            expected_communication=_validate_enum(
                ec_raw, TriState, "context.expected_communication"
            ),
            claimed_transaction_id=_validate_str(
                mapping.get("claimed_transaction_id"),
                "context.claimed_transaction_id",
                nullable=True,
            ),
            vendor_id=_validate_str(
                mapping.get("vendor_id"), "context.vendor_id", nullable=True
            ),
            invoice_id=_validate_str(
                mapping.get("invoice_id"), "context.invoice_id", nullable=True
            ),
            beneficiary_id=_validate_str(
                mapping.get("beneficiary_id"), "context.beneficiary_id", nullable=True
            ),
            amount_minor=amount_minor,
            currency=currency,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_initiated_contact": self.user_initiated_contact,
            "expected_communication": self.expected_communication,
            "claimed_transaction_id": self.claimed_transaction_id,
            "vendor_id": self.vendor_id,
            "invoice_id": self.invoice_id,
            "beneficiary_id": self.beneficiary_id,
            "amount_minor": self.amount_minor,
            "currency": self.currency,
        }


@dataclass(frozen=True)
class Provenance:
    input_mode: str
    is_synthetic_demo: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Provenance:
        mapping = _require_mapping(data, "provenance")
        _check_unknown_keys(
            mapping, {"input_mode", "is_synthetic_demo"}, "provenance"
        )
        if "input_mode" not in mapping or "is_synthetic_demo" not in mapping:
            raise SchemaValidationError(
                "provenance.input_mode and provenance.is_synthetic_demo are required."
            )
        return cls(
            input_mode=_validate_enum(
                mapping["input_mode"], InputMode, "provenance.input_mode"
            ),
            is_synthetic_demo=_validate_bool(
                mapping["is_synthetic_demo"], "provenance.is_synthetic_demo"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_mode": self.input_mode,
            "is_synthetic_demo": self.is_synthetic_demo,
        }


@dataclass(frozen=True)
class Submission:
    contract_version: str
    submission_id: str
    submitted_at: str
    channel: str
    content: Content
    provenance: Provenance
    sender: Sender = field(default_factory=Sender)
    context: SubmissionContext = field(default_factory=SubmissionContext)
    attachments: list[Any] = field(default_factory=list)

    @property
    def submitted_at_dt(self) -> datetime:
        return parse_utc_timestamp(self.submitted_at, name="submission.submitted_at")

    @property
    def is_financial_request(self) -> bool:
        """Contract Section C1: payment_request channel or any non-null financial field."""
        return (
            self.channel == Channel.PAYMENT_REQUEST.value
            or self.context.vendor_id is not None
            or self.context.invoice_id is not None
            or self.context.beneficiary_id is not None
            or self.context.amount_minor is not None
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Submission:
        mapping = _require_mapping(data, "submission")
        _check_unknown_keys(
            mapping,
            {
                "contract_version",
                "submission_id",
                "submitted_at",
                "channel",
                "content",
                "sender",
                "context",
                "attachments",
                "provenance",
            },
            "submission",
        )
        for req in (
            "contract_version",
            "submission_id",
            "submitted_at",
            "channel",
            "content",
            "provenance",
        ):
            if req not in mapping:
                raise SchemaValidationError(f"submission.{req} is required.")

        contract_version = _validate_str(
            mapping["contract_version"], "submission.contract_version", nonempty=True
        )
        if contract_version != CONTRACT_VERSION:
            raise SchemaValidationError(
                f"Unsupported contract_version={contract_version!r}; expected {CONTRACT_VERSION!r}."
            )
        submission_id = _validate_str(
            mapping["submission_id"], "submission.submission_id", nonempty=True
        )
        assert submission_id is not None
        submitted_at = normalize_utc_timestamp(
            mapping["submitted_at"], name="submission.submitted_at"
        )
        assert submitted_at is not None
        channel = _validate_enum(mapping["channel"], Channel, "submission.channel")
        attachments = mapping.get("attachments", [])
        if attachments is None:
            attachments = []
        if not isinstance(attachments, list) or len(attachments) != 0:
            raise SchemaValidationError(
                "submission.attachments is reserved in v1.1 and must be []."
            )

        return cls(
            contract_version=CONTRACT_VERSION,
            submission_id=submission_id,
            submitted_at=submitted_at,
            channel=channel,
            content=Content.from_dict(mapping["content"]),
            sender=Sender.from_dict(mapping.get("sender")),
            context=SubmissionContext.from_dict(mapping.get("context")),
            attachments=[],
            provenance=Provenance.from_dict(mapping["provenance"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "submission_id": self.submission_id,
            "submitted_at": self.submitted_at,
            "channel": self.channel,
            "content": self.content.to_dict(),
            "sender": self.sender.to_dict(),
            "context": self.context.to_dict(),
            "attachments": list(self.attachments),
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class OrganizationReference:
    organization_name: str
    authoritative_domains: list[str]
    source_type: str
    source_reference: str
    is_synthetic: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OrganizationReference:
        mapping = _require_mapping(data, "organization_reference")
        _check_unknown_keys(
            mapping,
            {
                "organization_name",
                "authoritative_domains",
                "source_type",
                "source_reference",
                "is_synthetic",
            },
            "organization_reference",
        )
        for req in (
            "organization_name",
            "authoritative_domains",
            "source_type",
            "source_reference",
            "is_synthetic",
        ):
            if req not in mapping:
                raise SchemaValidationError(f"organization_reference.{req} is required.")
        domains = _validate_str_list(
            mapping["authoritative_domains"],
            "organization_reference.authoritative_domains",
            nonempty_items=True,
        )
        if not domains:
            raise SchemaValidationError(
                "organization_reference.authoritative_domains must be non-empty."
            )
        return cls(
            organization_name=_validate_str(
                mapping["organization_name"],
                "organization_reference.organization_name",
                nonempty=True,
            )
            or "",
            authoritative_domains=domains,
            source_type=_validate_str(
                mapping["source_type"], "organization_reference.source_type", nonempty=True
            )
            or "",
            source_reference=_validate_str(
                mapping["source_reference"],
                "organization_reference.source_reference",
                nonempty=True,
            )
            or "",
            is_synthetic=_validate_bool(
                mapping["is_synthetic"], "organization_reference.is_synthetic"
            ),
        )


@dataclass(frozen=True)
class MailboxRule:
    destination: Optional[str]
    actions: list[str]
    conditions: list[str]
    is_hidden: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MailboxRule:
        mapping = _require_mapping(data, "mailbox_event.rule")
        _check_unknown_keys(
            mapping, {"destination", "actions", "conditions", "is_hidden"}, "mailbox_event.rule"
        )
        for req in ("destination", "actions", "conditions", "is_hidden"):
            if req not in mapping:
                raise SchemaValidationError(f"mailbox_event.rule.{req} is required.")
        return cls(
            destination=_validate_str(
                mapping["destination"], "mailbox_event.rule.destination", nullable=True
            ),
            actions=_validate_str_list(mapping["actions"], "mailbox_event.rule.actions"),
            conditions=_validate_str_list(
                mapping["conditions"], "mailbox_event.rule.conditions"
            ),
            is_hidden=_validate_bool(
                mapping["is_hidden"], "mailbox_event.rule.is_hidden"
            ),
        )


@dataclass(frozen=True)
class MailboxEvent:
    event_id: str
    event_type: str
    actor_id: str
    occurred_at: str
    rule: MailboxRule
    source_type: str
    source_reference: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MailboxEvent:
        mapping = _require_mapping(data, "mailbox_event")
        _check_unknown_keys(
            mapping,
            {
                "event_id",
                "event_type",
                "actor_id",
                "occurred_at",
                "rule",
                "source_type",
                "source_reference",
            },
            "mailbox_event",
        )
        for req in (
            "event_id",
            "event_type",
            "actor_id",
            "occurred_at",
            "rule",
            "source_type",
            "source_reference",
        ):
            if req not in mapping:
                raise SchemaValidationError(f"mailbox_event.{req} is required.")
        return cls(
            event_id=_validate_str(
                mapping["event_id"], "mailbox_event.event_id", nonempty=True
            )
            or "",
            event_type=_validate_enum(
                mapping["event_type"], MailboxEventType, "mailbox_event.event_type"
            ),
            actor_id=_validate_str(
                mapping["actor_id"], "mailbox_event.actor_id", nonempty=True
            )
            or "",
            occurred_at=normalize_utc_timestamp(
                mapping["occurred_at"], name="mailbox_event.occurred_at"
            )
            or "",
            rule=MailboxRule.from_dict(mapping["rule"]),
            source_type=_validate_str(
                mapping["source_type"], "mailbox_event.source_type", nonempty=True
            )
            or "",
            source_reference=_validate_str(
                mapping["source_reference"],
                "mailbox_event.source_reference",
                nonempty=True,
            )
            or "",
        )


@dataclass(frozen=True)
class SessionEvent:
    event_id: str
    event_type: str
    actor_id: str
    occurred_at: str
    ip_address: Optional[str]
    device_id: Optional[str]
    device_known: str
    geo_context: str
    source_type: str
    source_reference: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionEvent:
        mapping = _require_mapping(data, "session_event")
        _check_unknown_keys(
            mapping,
            {
                "event_id",
                "event_type",
                "actor_id",
                "occurred_at",
                "ip_address",
                "device_id",
                "device_known",
                "geo_context",
                "source_type",
                "source_reference",
            },
            "session_event",
        )
        for req in (
            "event_id",
            "event_type",
            "actor_id",
            "occurred_at",
            "ip_address",
            "device_id",
            "device_known",
            "geo_context",
            "source_type",
            "source_reference",
        ):
            if req not in mapping:
                raise SchemaValidationError(f"session_event.{req} is required.")
        return cls(
            event_id=_validate_str(
                mapping["event_id"], "session_event.event_id", nonempty=True
            )
            or "",
            event_type=_validate_enum(
                mapping["event_type"], SessionEventType, "session_event.event_type"
            ),
            actor_id=_validate_str(
                mapping["actor_id"], "session_event.actor_id", nonempty=True
            )
            or "",
            occurred_at=normalize_utc_timestamp(
                mapping["occurred_at"], name="session_event.occurred_at"
            )
            or "",
            ip_address=_validate_str(
                mapping["ip_address"], "session_event.ip_address", nullable=True
            ),
            device_id=_validate_str(
                mapping["device_id"], "session_event.device_id", nullable=True
            ),
            device_known=_validate_enum(
                mapping["device_known"], TriState, "session_event.device_known"
            ),
            geo_context=_validate_str(
                mapping["geo_context"], "session_event.geo_context", nullable=False
            )
            or "",
            source_type=_validate_str(
                mapping["source_type"], "session_event.source_type", nonempty=True
            )
            or "",
            source_reference=_validate_str(
                mapping["source_reference"],
                "session_event.source_reference",
                nonempty=True,
            )
            or "",
        )


@dataclass(frozen=True)
class ErpMasterDataEvent:
    event_id: str
    event_type: str
    vendor_id: str
    occurred_at: str
    field_name: str
    old_value_reference: Optional[str]
    new_value_reference: Optional[str]
    changed_by: str
    independently_verified: str
    source_type: str
    source_reference: str
    verified_at: Optional[str]
    verification_method: Optional[str]
    verification_reference: Optional[str]

    @property
    def occurred_at_dt(self) -> datetime:
        return parse_utc_timestamp(
            self.occurred_at, name="erp_master_data_event.occurred_at"
        )

    @property
    def verified_at_dt(self) -> Optional[datetime]:
        if self.verified_at is None:
            return None
        return parse_utc_timestamp(
            self.verified_at, name="erp_master_data_event.verified_at"
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ErpMasterDataEvent:
        mapping = _require_mapping(data, "erp_master_data_event")
        _check_unknown_keys(
            mapping,
            {
                "event_id",
                "event_type",
                "vendor_id",
                "occurred_at",
                "field_name",
                "old_value_reference",
                "new_value_reference",
                "changed_by",
                "independently_verified",
                "source_type",
                "source_reference",
                "verified_at",
                "verification_method",
                "verification_reference",
            },
            "erp_master_data_event",
        )
        for req in (
            "event_id",
            "event_type",
            "vendor_id",
            "occurred_at",
            "field_name",
            "old_value_reference",
            "new_value_reference",
            "changed_by",
            "independently_verified",
            "source_type",
            "source_reference",
            "verified_at",
            "verification_method",
            "verification_reference",
        ):
            if req not in mapping:
                raise SchemaValidationError(f"erp_master_data_event.{req} is required.")
        return cls(
            event_id=_validate_str(
                mapping["event_id"], "erp_master_data_event.event_id", nonempty=True
            )
            or "",
            event_type=_validate_enum(
                mapping["event_type"],
                ErpEventType,
                "erp_master_data_event.event_type",
            ),
            vendor_id=_validate_str(
                mapping["vendor_id"], "erp_master_data_event.vendor_id", nonempty=True
            )
            or "",
            occurred_at=normalize_utc_timestamp(
                mapping["occurred_at"], name="erp_master_data_event.occurred_at"
            )
            or "",
            field_name=_validate_str(
                mapping["field_name"], "erp_master_data_event.field_name", nonempty=True
            )
            or "",
            old_value_reference=_validate_str(
                mapping["old_value_reference"],
                "erp_master_data_event.old_value_reference",
                nullable=True,
            ),
            new_value_reference=_validate_str(
                mapping["new_value_reference"],
                "erp_master_data_event.new_value_reference",
                nullable=True,
            ),
            changed_by=_validate_str(
                mapping["changed_by"], "erp_master_data_event.changed_by", nonempty=True
            )
            or "",
            independently_verified=_validate_enum(
                mapping["independently_verified"],
                TriState,
                "erp_master_data_event.independently_verified",
            ),
            source_type=_validate_str(
                mapping["source_type"],
                "erp_master_data_event.source_type",
                nonempty=True,
            )
            or "",
            source_reference=_validate_str(
                mapping["source_reference"],
                "erp_master_data_event.source_reference",
                nonempty=True,
            )
            or "",
            verified_at=normalize_utc_timestamp(
                mapping["verified_at"],
                name="erp_master_data_event.verified_at",
                nullable=True,
            ),
            verification_method=_validate_str(
                mapping["verification_method"],
                "erp_master_data_event.verification_method",
                nullable=True,
            ),
            verification_reference=_validate_str(
                mapping["verification_reference"],
                "erp_master_data_event.verification_reference",
                nullable=True,
            ),
        )


@dataclass(frozen=True)
class PaymentRecord:
    payment_id: str
    vendor_id: str
    invoice_id: str
    beneficiary_id: str
    amount_minor: int
    currency: str
    occurred_at: str
    status: str
    source_type: str
    source_reference: str

    @property
    def occurred_at_dt(self) -> datetime:
        return parse_utc_timestamp(self.occurred_at, name="payment_record.occurred_at")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PaymentRecord:
        mapping = _require_mapping(data, "payment_record")
        _check_unknown_keys(
            mapping,
            {
                "payment_id",
                "vendor_id",
                "invoice_id",
                "beneficiary_id",
                "amount_minor",
                "currency",
                "occurred_at",
                "status",
                "source_type",
                "source_reference",
            },
            "payment_record",
        )
        for req in (
            "payment_id",
            "vendor_id",
            "invoice_id",
            "beneficiary_id",
            "amount_minor",
            "currency",
            "occurred_at",
            "status",
            "source_type",
            "source_reference",
        ):
            if req not in mapping:
                raise SchemaValidationError(f"payment_record.{req} is required.")
        amount_minor, currency = _validate_amount_minor(
            mapping["amount_minor"], mapping["currency"]
        )
        assert amount_minor is not None and currency is not None
        return cls(
            payment_id=_validate_str(
                mapping["payment_id"], "payment_record.payment_id", nonempty=True
            )
            or "",
            vendor_id=_validate_str(
                mapping["vendor_id"], "payment_record.vendor_id", nonempty=True
            )
            or "",
            invoice_id=_validate_str(
                mapping["invoice_id"], "payment_record.invoice_id", nonempty=True
            )
            or "",
            beneficiary_id=_validate_str(
                mapping["beneficiary_id"], "payment_record.beneficiary_id", nonempty=True
            )
            or "",
            amount_minor=amount_minor,
            currency=currency,
            occurred_at=normalize_utc_timestamp(
                mapping["occurred_at"], name="payment_record.occurred_at"
            )
            or "",
            status=_validate_enum(
                mapping["status"], PaymentStatus, "payment_record.status"
            ),
            source_type=_validate_str(
                mapping["source_type"], "payment_record.source_type", nonempty=True
            )
            or "",
            source_reference=_validate_str(
                mapping["source_reference"],
                "payment_record.source_reference",
                nonempty=True,
            )
            or "",
        )


@dataclass(frozen=True)
class AnalysisContext:
    """AnalysisContext per Contract Section D.

    Note: Absent source is ``None`` internally, whereas ``[]`` represents a
    supplied empty source.
    """

    mailbox_events: Optional[list[MailboxEvent]] = None
    session_events: Optional[list[SessionEvent]] = None
    erp_master_data_events: Optional[list[ErpMasterDataEvent]] = None
    payment_history: Optional[list[PaymentRecord]] = None
    organization_reference_data: Optional[list[OrganizationReference]] = None
    execution_mode: str = ExecutionMode.DEMO.value

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnalysisContext:
        mapping = _require_mapping(data, "analysis_context")
        _check_unknown_keys(
            mapping,
            {
                "mailbox_events",
                "session_events",
                "erp_master_data_events",
                "payment_history",
                "organization_reference_data",
                "execution_mode",
            },
            "analysis_context",
        )
        if "execution_mode" not in mapping:
            raise SchemaValidationError("analysis_context.execution_mode is required.")
        execution_mode = _validate_enum(
            mapping["execution_mode"], ExecutionMode, "analysis_context.execution_mode"
        )
        if execution_mode == ExecutionMode.PRODUCTION.value:
            raise SchemaValidationError(
                "execution_mode='production' is reserved and disallowed in MVP."
            )

        def _parse_optional_list(
            key: str, item_cls: type[Any]
        ) -> Optional[list[Any]]:
            if key not in mapping or mapping[key] is None:
                return None
            raw_list = mapping[key]
            if not isinstance(raw_list, list):
                raise SchemaValidationError(
                    f"analysis_context.{key} must be a list or null."
                )
            if len(raw_list) > MAX_ARRAY_LEN:
                raise SchemaValidationError(
                    f"analysis_context.{key} exceeds max array length {MAX_ARRAY_LEN}."
                )
            return [item_cls.from_dict(item) for item in raw_list]

        return cls(
            mailbox_events=_parse_optional_list("mailbox_events", MailboxEvent),
            session_events=_parse_optional_list("session_events", SessionEvent),
            erp_master_data_events=_parse_optional_list(
                "erp_master_data_events", ErpMasterDataEvent
            ),
            payment_history=_parse_optional_list("payment_history", PaymentRecord),
            organization_reference_data=_parse_optional_list(
                "organization_reference_data", OrganizationReference
            ),
            execution_mode=execution_mode,
        )


@dataclass(frozen=True)
class Finding:
    finding_id: str
    code: str
    title: str
    severity: str
    status: str
    summary: str
    observed_value: Any
    expected_or_baseline: Any
    source_reference: Optional[str]
    timestamp: Optional[str]
    module_confidence: Optional[float]

    def __post_init__(self) -> None:
        _validate_str(self.finding_id, "finding.finding_id", nonempty=True)
        _validate_str(self.code, "finding.code", nonempty=True)
        _validate_str(self.title, "finding.title", nonempty=True)
        _validate_enum(self.severity, Severity, "finding.severity")
        _validate_enum(self.status, FindingStatus, "finding.status")
        _validate_str(self.summary, "finding.summary", nonempty=True)
        _validate_str(
            self.source_reference, "finding.source_reference", nullable=True
        )
        if self.timestamp is not None:
            normalized = normalize_utc_timestamp(
                self.timestamp, name="finding.timestamp"
            )
            object.__setattr__(self, "timestamp", normalized)
        if self.module_confidence is not None:
            if isinstance(self.module_confidence, bool) or not isinstance(
                self.module_confidence, (int, float)
            ):
                raise SchemaValidationError(
                    "finding.module_confidence must be a float in [0, 1] or null."
                )
            conf = float(self.module_confidence)
            if not (0.0 <= conf <= 1.0):
                raise SchemaValidationError(
                    f"finding.module_confidence must be in [0, 1], got {conf}."
                )
            object.__setattr__(self, "module_confidence", conf)

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "code": self.code,
            "title": self.title,
            "severity": self.severity,
            "status": self.status,
            "summary": self.summary,
            "observed_value": self.observed_value,
            "expected_or_baseline": self.expected_or_baseline,
            "source_reference": self.source_reference,
            "timestamp": self.timestamp,
            "module_confidence": self.module_confidence,
        }

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return self.to_dict()


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    evidence_type: str
    description: str
    source_type: str
    source_reference: Optional[str]
    observed_at: Optional[str]

    def __post_init__(self) -> None:
        _validate_str(self.evidence_id, "evidence.evidence_id", nonempty=True)
        _validate_enum(
            self.evidence_type, EvidenceType, "evidence.evidence_type"
        )
        _validate_str(self.description, "evidence.description", nonempty=True)
        _validate_str(self.source_type, "evidence.source_type", nonempty=True)
        _validate_str(
            self.source_reference, "evidence.source_reference", nullable=True
        )
        if self.observed_at is not None:
            normalized = normalize_utc_timestamp(
                self.observed_at, name="evidence.observed_at"
            )
            object.__setattr__(self, "observed_at", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "evidence_type": self.evidence_type,
            "description": self.description,
            "source_type": self.source_type,
            "source_reference": self.source_reference,
            "observed_at": self.observed_at,
        }

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return self.to_dict()


@dataclass(frozen=True)
class ModuleResult:
    module_name: str
    status: str
    findings: list[Finding] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    model_metadata: Optional[dict[str, Any]] = None
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CONTRACT_VERSION:
            raise SchemaValidationError(
                f"ModuleResult.contract_version must be {CONTRACT_VERSION!r}."
            )
        _validate_enum(self.module_name, ModuleName, "module_result.module_name")
        _validate_enum(self.status, ModuleStatus, "module_result.status")
        if not isinstance(self.findings, list):
            raise SchemaValidationError("module_result.findings must be a list.")
        if not isinstance(self.evidence, list):
            raise SchemaValidationError("module_result.evidence must be a list.")
        _validate_str_list(
            self.missing_information,
            "module_result.missing_information",
            nonempty_items=True,
        )
        if self.model_metadata is not None and not isinstance(
            self.model_metadata, dict
        ):
            raise SchemaValidationError(
                "module_result.model_metadata must be a dict or null."
            )
        if self.status in (
            ModuleStatus.FAILED.value,
            ModuleStatus.UNAVAILABLE.value,
        ):
            if not self.missing_information:
                raise SchemaValidationError(
                    f"ModuleResult with status={self.status!r} must include explanatory missing_information."
                )
            if self.findings:
                raise SchemaValidationError(
                    f"ModuleResult with status={self.status!r} must not invent findings."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "module_name": self.module_name,
            "status": self.status,
            "findings": [f.to_dict() for f in self.findings],
            "evidence": [e.to_dict() for e in self.evidence],
            "missing_information": list(self.missing_information),
            "model_metadata": self.model_metadata,
        }

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return self.to_dict()


def validate_member1_module_result(result: ModuleResult) -> None:
    """Validate Member 1 ownership, allowed codes, severity rules, and ID uniqueness."""
    if result.module_name not in (
        ModuleName.MESSAGE_INTELLIGENCE.value,
        ModuleName.FINANCIAL_INTELLIGENCE.value,
    ):
        raise SchemaValidationError(
            f"Member 1 cannot emit module_name={result.module_name!r}."
        )

    seen_finding_ids: set[str] = set()
    for finding in result.findings:
        if finding.finding_id in seen_finding_ids:
            raise SchemaValidationError(
                f"Duplicate finding_id={finding.finding_id!r}."
            )
        seen_finding_ids.add(finding.finding_id)

        if finding.code not in MEMBER_1_ALLOWED_CODES:
            raise SchemaValidationError(
                f"Finding code {finding.code!r} is not allowed for Member 1."
            )
        expected_mod = MEMBER_1_CODE_MODULE_MAP[finding.code].value
        if expected_mod != result.module_name:
            raise SchemaValidationError(
                f"Finding code {finding.code!r} belongs to {expected_mod!r}, not {result.module_name!r}."
            )
        if finding.code == "INSUFFICIENT_HISTORY":
            if finding.status != FindingStatus.UNKNOWN.value:
                raise SchemaValidationError(
                    "INSUFFICIENT_HISTORY must have status='UNKNOWN'."
                )
            if finding.severity != Severity.INFO.value:
                raise SchemaValidationError(
                    "INSUFFICIENT_HISTORY must have severity='INFO'."
                )
        elif finding.status == FindingStatus.FAIL.value:
            expected_sev = MEMBER_1_FAIL_SEVERITY_MAP[finding.code].value
            if finding.severity != expected_sev:
                raise SchemaValidationError(
                    f"FAIL finding {finding.code!r} must have fixed severity={expected_sev!r}, got {finding.severity!r}."
                )
        else:
            if finding.severity != Severity.INFO.value:
                raise SchemaValidationError(
                    f"Non-FAIL finding {finding.code!r} ({finding.status}) must have severity='INFO', got {finding.severity!r}."
                )

    seen_evidence_ids: set[str] = set()
    for ev in result.evidence:
        if ev.evidence_id in seen_evidence_ids:
            raise SchemaValidationError(
                f"Duplicate evidence_id={ev.evidence_id!r}."
            )
        seen_evidence_ids.add(ev.evidence_id)


def _normalize_external_value(value: Any) -> Any:
    """Recursively convert Pydantic models, dataclasses, Enums, datetimes, and duck-typed objects."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return format_utc_timestamp(value)
    if isinstance(value, Mapping):
        return {str(k): _normalize_external_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_external_value(item) for item in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            dumped = value.model_dump(mode="json")
        except TypeError:
            dumped = value.model_dump()
        return _normalize_external_value(dumped)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _normalize_external_value(value.to_dict())
    if hasattr(value, "dict") and callable(value.dict):
        return _normalize_external_value(value.dict())
    if is_dataclass(value) and not isinstance(value, type):
        return _normalize_external_value(asdict(value))
    if hasattr(value, "__dict__"):
        return {
            str(k): _normalize_external_value(v)
            for k, v in vars(value).items()
            if not str(k).startswith("_") and not callable(v)
        }
    return value


def coerce_submission(submission: Any) -> Submission:
    """Accept a Submission instance, mapping, Pydantic model, dataclass, or duck-typed object."""
    if isinstance(submission, Submission):
        return submission
    normalized = _normalize_external_value(submission)
    return Submission.from_dict(normalized)


def coerce_analysis_context(context: Any) -> AnalysisContext:
    """Accept an AnalysisContext instance, mapping, Pydantic model, dataclass, or duck-typed object."""
    if isinstance(context, AnalysisContext):
        return context
    normalized = _normalize_external_value(context)
    return AnalysisContext.from_dict(normalized)
