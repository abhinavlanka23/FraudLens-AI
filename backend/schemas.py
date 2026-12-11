"""Canonical Contract v1.1 Pydantic schemas for FraudLens AI.

Owned by Member 3. Defines the frozen v1.1 data contracts from Sections B, C, D,
and E of the FraudLens AI v1.1 specification.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

CONTRACT_VERSION = "1.1"
MAX_STRING_BYTES = 65_536  # 64 KiB
MAX_ARRAY_LENGTH = 1_000
MAX_REQUEST_BYTES = 1_048_576  # 1 MiB

# Comprehensive ISO 4217 currency codes (active + standard test/demo codes)
ISO_4217_CODES = frozenset({
    "AED", "AFN", "ALL", "AMD", "ANG", "AOA", "ARS", "AUD", "AWG", "AZN",
    "BAM", "BBD", "BDT", "BGN", "BHD", "BIF", "BMD", "BND", "BOB", "BRL",
    "BSD", "BTN", "BWP", "BYN", "BZD", "CAD", "CDF", "CHF", "CLP", "CNY",
    "COP", "CRC", "CUP", "CVE", "CZK", "DJF", "DKK", "DOP", "DZD", "EGP",
    "ERN", "ETB", "EUR", "FJD", "FKP", "GBP", "GEL", "GHS", "GIP", "GMD",
    "GNF", "GTQ", "GYD", "HKD", "HNL", "HTG", "HUF", "IDR", "ILS", "INR",
    "IQD", "IRR", "ISK", "JMD", "JOD", "JPY", "KES", "KGS", "KHR", "KMF",
    "KPW", "KRW", "KWD", "KYD", "KZT", "LAK", "LBP", "LKR", "LRD", "LSL",
    "LYD", "MAD", "MDL", "MGA", "MKD", "MMK", "MNT", "MOP", "MRU", "MUR",
    "MVR", "MWK", "MXN", "MYR", "MZN", "NAD", "NGN", "NIO", "NOK", "NPR",
    "NZD", "OMR", "PAB", "PEN", "PGK", "PHP", "PKR", "PLN", "PYG", "QAR",
    "RON", "RSD", "RUB", "RWF", "SAR", "SBD", "SCR", "SDG", "SEK", "SGD",
    "SHP", "SLE", "SLL", "SOS", "SRD", "SSP", "STN", "SYP", "SZL", "THB",
    "TJS", "TMT", "TND", "TOP", "TRY", "TTD", "TWD", "TZS", "UAH", "UGX",
    "USD", "UYU", "UZS", "VED", "VES", "VND", "VUV", "WST", "XAF", "XCD",
    "XOF", "XPF", "XXX", "YER", "ZAR", "ZMW", "ZWL",
})

_ISO_TS_OFFSET_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)


class ModuleName(str, Enum):
    MESSAGE_INTELLIGENCE = "message_intelligence"
    SENDER_INTELLIGENCE = "sender_intelligence"
    TECHNICAL_INTELLIGENCE = "technical_intelligence"
    BEHAVIOURAL_INTELLIGENCE = "behavioural_intelligence"
    FINANCIAL_INTELLIGENCE = "financial_intelligence"


REGISTRY_MODULE_ORDER: Tuple[ModuleName, ...] = (
    ModuleName.MESSAGE_INTELLIGENCE,
    ModuleName.SENDER_INTELLIGENCE,
    ModuleName.TECHNICAL_INTELLIGENCE,
    ModuleName.BEHAVIOURAL_INTELLIGENCE,
    ModuleName.FINANCIAL_INTELLIGENCE,
)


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


class OverallOutcome(str, Enum):
    LOW_RISK = "LOW_RISK"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    HIGH_RISK = "HIGH_RISK"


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


class ErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class FindingCode(str, Enum):
    SECRET_DISCLOSURE_REQUEST = "SECRET_DISCLOSURE_REQUEST"
    MESSAGE_CLASSIFIED_SUSPICIOUS = "MESSAGE_CLASSIFIED_SUSPICIOUS"
    ORG_DOMAIN_MISMATCH = "ORG_DOMAIN_MISMATCH"
    ORG_REFERENCE_UNAVAILABLE = "ORG_REFERENCE_UNAVAILABLE"
    DISPLAY_NAME_DOMAIN_MISMATCH = "DISPLAY_NAME_DOMAIN_MISMATCH"
    LOOKALIKE_DOMAIN = "LOOKALIKE_DOMAIN"
    SUSPICIOUS_URL_FEATURES = "SUSPICIOUS_URL_FEATURES"
    AUTH_HEADERS_MISSING = "AUTH_HEADERS_MISSING"
    SPF_DKIM_DMARC_RESULT = "SPF_DKIM_DMARC_RESULT"
    SUSPICIOUS_FORWARDING_RULE = "SUSPICIOUS_FORWARDING_RULE"
    ANOMALOUS_SESSION = "ANOMALOUS_SESSION"
    NEW_BENEFICIARY = "NEW_BENEFICIARY"
    DUPLICATE_INVOICE = "DUPLICATE_INVOICE"
    AMOUNT_ANOMALY = "AMOUNT_ANOMALY"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"


# Authoritative mapping: FindingCode -> (ModuleName, fail_severity)
FINDING_CODE_SPEC: Dict[FindingCode, Tuple[ModuleName, Severity]] = {
    FindingCode.SECRET_DISCLOSURE_REQUEST: (ModuleName.MESSAGE_INTELLIGENCE, Severity.CRITICAL),
    FindingCode.MESSAGE_CLASSIFIED_SUSPICIOUS: (ModuleName.MESSAGE_INTELLIGENCE, Severity.MEDIUM),
    FindingCode.ORG_DOMAIN_MISMATCH: (ModuleName.SENDER_INTELLIGENCE, Severity.HIGH),
    FindingCode.ORG_REFERENCE_UNAVAILABLE: (ModuleName.SENDER_INTELLIGENCE, Severity.INFO),
    FindingCode.DISPLAY_NAME_DOMAIN_MISMATCH: (ModuleName.SENDER_INTELLIGENCE, Severity.MEDIUM),
    FindingCode.LOOKALIKE_DOMAIN: (ModuleName.SENDER_INTELLIGENCE, Severity.MEDIUM),
    FindingCode.SUSPICIOUS_URL_FEATURES: (ModuleName.TECHNICAL_INTELLIGENCE, Severity.MEDIUM),
    FindingCode.AUTH_HEADERS_MISSING: (ModuleName.TECHNICAL_INTELLIGENCE, Severity.INFO),
    FindingCode.SPF_DKIM_DMARC_RESULT: (ModuleName.TECHNICAL_INTELLIGENCE, Severity.MEDIUM),
    FindingCode.SUSPICIOUS_FORWARDING_RULE: (ModuleName.BEHAVIOURAL_INTELLIGENCE, Severity.HIGH),
    FindingCode.ANOMALOUS_SESSION: (ModuleName.BEHAVIOURAL_INTELLIGENCE, Severity.HIGH),
    FindingCode.NEW_BENEFICIARY: (ModuleName.FINANCIAL_INTELLIGENCE, Severity.HIGH),
    FindingCode.DUPLICATE_INVOICE: (ModuleName.FINANCIAL_INTELLIGENCE, Severity.HIGH),
    FindingCode.AMOUNT_ANOMALY: (ModuleName.FINANCIAL_INTELLIGENCE, Severity.MEDIUM),
    FindingCode.INSUFFICIENT_HISTORY: (ModuleName.FINANCIAL_INTELLIGENCE, Severity.INFO),
}

MISSING_ONLY_CODES = frozenset({
    FindingCode.ORG_REFERENCE_UNAVAILABLE,
    FindingCode.AUTH_HEADERS_MISSING,
    FindingCode.INSUFFICIENT_HISTORY,
})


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


def _check_string_limit(value: str, field_name: str = "string") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if len(value.encode("utf-8")) > MAX_STRING_BYTES:
        raise ValueError(f"{field_name} exceeds maximum length of {MAX_STRING_BYTES} bytes (64 KiB)")
    return value


def _check_nonempty_id(value: str, field_name: str = "id") -> str:
    _check_string_limit(value, field_name)
    if not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string")
    return value


def normalize_utc_timestamp(value: str, field_name: str = "timestamp") -> str:
    """Validate ISO 8601 timestamp with explicit offset and normalize to UTC Z format."""
    _check_string_limit(value, field_name)
    raw = value.strip()
    if not _ISO_TS_OFFSET_RE.match(raw):
        raise ValueError(
            f"{field_name} must be a valid ISO 8601 timestamp with explicit UTC offset (e.g. Z or +05:30)"
        )
    iso_input = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(iso_input)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid ISO 8601 timestamp: {exc}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must include an explicit timezone offset")
    utc_dt = dt.astimezone(timezone.utc)
    if utc_dt.microsecond:
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_array_limit(items: list[Any], field_name: str = "array") -> list[Any]:
    if not isinstance(items, list):
        raise ValueError(f"{field_name} must be a list")
    if len(items) > MAX_ARRAY_LENGTH:
        raise ValueError(f"{field_name} exceeds maximum length of {MAX_ARRAY_LENGTH} elements")
    return items


class StrictContractModel(BaseModel):
    """Base model enforcing Contract v1.1 strictness: no unknown keys, no unsafe coercion."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        use_enum_values=True,
        populate_by_name=True,
    )


class SubmissionContent(StrictContractModel):
    subject: Optional[str] = None
    body: Optional[str] = None
    urls: List[str] = Field(default_factory=list)
    raw_headers: Optional[str] = None

    @field_validator("subject", "body", "raw_headers")
    @classmethod
    def _validate_optional_strings(cls, v: Optional[str], info: Any) -> Optional[str]:
        if v is None:
            return None
        return _check_string_limit(v, info.field_name)

    @field_validator("urls")
    @classmethod
    def _validate_urls(cls, v: List[str]) -> List[str]:
        _check_array_limit(v, "content.urls")
        return [_check_string_limit(u, "content.urls[]") for u in v]


class SubmissionSender(StrictContractModel):
    sender_id: Optional[str] = None
    display_name: Optional[str] = None
    email_address: Optional[str] = None
    phone_number: Optional[str] = None
    claimed_organization: Optional[str] = None
    known_sender: TriState = TriState.UNKNOWN

    @field_validator("known_sender", mode="before")
    @classmethod
    def _validate_known_sender(cls, v: Any) -> TriState:
        if isinstance(v, TriState):
            return v
        if isinstance(v, str):
            return TriState(v)
        raise ValueError("known_sender must be one of: yes, no, unknown")

    @field_validator("sender_id")
    @classmethod
    def _validate_sender_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _check_nonempty_id(v, "sender.sender_id")

    @field_validator("display_name", "email_address", "phone_number", "claimed_organization")
    @classmethod
    def _validate_optional_strings(cls, v: Optional[str], info: Any) -> Optional[str]:
        if v is None:
            return None
        return _check_string_limit(v, f"sender.{info.field_name}")


class SubmissionContext(StrictContractModel):
    user_initiated_contact: TriState = TriState.UNKNOWN
    expected_communication: TriState = TriState.UNKNOWN
    claimed_transaction_id: Optional[str] = None
    vendor_id: Optional[str] = None
    invoice_id: Optional[str] = None
    beneficiary_id: Optional[str] = None
    amount_minor: Optional[int] = None
    currency: Optional[str] = None

    @field_validator("user_initiated_contact", "expected_communication", mode="before")
    @classmethod
    def _validate_tristate(cls, v: Any, info: Any) -> TriState:
        if isinstance(v, TriState):
            return v
        if isinstance(v, str):
            return TriState(v)
        raise ValueError(f"{info.field_name} must be one of: yes, no, unknown")

    @field_validator("claimed_transaction_id", "vendor_id", "invoice_id", "beneficiary_id")
    @classmethod
    def _validate_ids(cls, v: Optional[str], info: Any) -> Optional[str]:
        if v is None:
            return None
        return _check_nonempty_id(v, f"context.{info.field_name}")

    @field_validator("amount_minor")
    @classmethod
    def _validate_amount_minor(cls, v: Optional[int]) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("context.amount_minor must be an integer (minor units), never float or bool")
        if v < 0:
            raise ValueError("context.amount_minor must be non-negative")
        return v

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        _check_string_limit(v, "context.currency")
        if v != v.upper() or v not in ISO_4217_CODES:
            raise ValueError(f"context.currency '{v}' is not a valid uppercase ISO 4217 currency code")
        return v

    @model_validator(mode="after")
    def _validate_money_pair(self) -> "SubmissionContext":
        has_amount = self.amount_minor is not None
        has_currency = self.currency is not None
        if has_amount != has_currency:
            raise ValueError("context.amount_minor and context.currency must both be present or both be null")
        return self


class Provenance(StrictContractModel):
    input_mode: InputMode
    is_synthetic_demo: bool

    @field_validator("input_mode", mode="before")
    @classmethod
    def _validate_input_mode(cls, v: Any) -> InputMode:
        if isinstance(v, InputMode):
            return v
        if isinstance(v, str):
            return InputMode(v)
        raise ValueError("provenance.input_mode must be a valid InputMode")


class Submission(StrictContractModel):
    contract_version: str
    submission_id: str
    submitted_at: str
    channel: Channel
    content: SubmissionContent
    sender: SubmissionSender = Field(default_factory=SubmissionSender)
    context: SubmissionContext = Field(default_factory=SubmissionContext)
    attachments: List[Any] = Field(default_factory=list)
    provenance: Provenance

    @field_validator("contract_version")
    @classmethod
    def _validate_contract_version(cls, v: str) -> str:
        if v != CONTRACT_VERSION:
            raise ValueError(f"Unsupported contract_version '{v}'; expected '{CONTRACT_VERSION}'")
        return v

    @field_validator("submission_id")
    @classmethod
    def _validate_submission_id(cls, v: str) -> str:
        return _check_nonempty_id(v, "submission_id")

    @field_validator("submitted_at")
    @classmethod
    def _validate_submitted_at(cls, v: str) -> str:
        return normalize_utc_timestamp(v, "submitted_at")

    @field_validator("channel", mode="before")
    @classmethod
    def _validate_channel(cls, v: Any) -> Channel:
        if isinstance(v, Channel):
            return v
        if isinstance(v, str):
            return Channel(v)
        raise ValueError("channel must be a valid Channel")

    @field_validator("sender", mode="before")
    @classmethod
    def _normalize_optional_sender(cls, v: Any) -> Any:
        return {} if v is None else v

    @field_validator("context", mode="before")
    @classmethod
    def _normalize_optional_context(cls, v: Any) -> Any:
        return {} if v is None else v

    @field_validator("attachments")
    @classmethod
    def _validate_attachments(cls, v: List[Any]) -> List[Any]:
        if v != []:
            raise ValueError("attachments is reserved in v1.1 and must be []")
        return v

    @property
    def is_financial_request(self) -> bool:
        if self.channel == Channel.PAYMENT_REQUEST.value:
            return True
        ctx = self.context
        return any(
            x is not None
            for x in (ctx.vendor_id, ctx.invoice_id, ctx.beneficiary_id, ctx.amount_minor)
        )


class Finding(StrictContractModel):
    finding_id: str
    code: FindingCode
    title: str
    severity: Severity
    status: FindingStatus
    summary: str
    observed_value: Any = None
    expected_or_baseline: Any = None
    source_reference: Optional[str] = None
    timestamp: Optional[str] = None
    module_confidence: Optional[float] = None

    @field_validator("finding_id")
    @classmethod
    def _validate_finding_id(cls, v: str) -> str:
        return _check_nonempty_id(v, "finding_id")

    @field_validator("code", mode="before")
    @classmethod
    def _validate_code(cls, v: Any) -> FindingCode:
        if isinstance(v, FindingCode):
            return v
        if isinstance(v, str):
            return FindingCode(v)
        raise ValueError("Invalid finding code")

    @field_validator("severity", mode="before")
    @classmethod
    def _validate_severity(cls, v: Any) -> Severity:
        if isinstance(v, Severity):
            return v
        if isinstance(v, str):
            return Severity(v)
        raise ValueError("Invalid severity")

    @field_validator("status", mode="before")
    @classmethod
    def _validate_status(cls, v: Any) -> FindingStatus:
        if isinstance(v, FindingStatus):
            return v
        if isinstance(v, str):
            return FindingStatus(v)
        raise ValueError("Invalid finding status")

    @field_validator("title", "summary")
    @classmethod
    def _validate_strings(cls, v: str, info: Any) -> str:
        return _check_string_limit(v, info.field_name)

    @field_validator("source_reference")
    @classmethod
    def _validate_source_ref(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _check_string_limit(v, "source_reference")

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return normalize_utc_timestamp(v, "finding.timestamp")

    @field_validator("module_confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("module_confidence must be a number in [0, 1] or null")
        val = float(v)
        if math.isnan(val) or math.isinf(val) or val < 0.0 or val > 1.0:
            raise ValueError("module_confidence must be finite and between 0.0 and 1.0")
        return val

    @model_validator(mode="after")
    def _validate_code_status_severity(self) -> "Finding":
        code_enum = FindingCode(self.code)
        status_enum = FindingStatus(self.status)
        severity_enum = Severity(self.severity)

        if code_enum in MISSING_ONLY_CODES and status_enum != FindingStatus.UNKNOWN:
            raise ValueError(
                f"Finding code {code_enum.value} is missing-only and must have status UNKNOWN, got {status_enum.value}"
            )

        _, fail_severity = FINDING_CODE_SPEC[code_enum]
        if status_enum == FindingStatus.FAIL:
            if severity_enum != fail_severity:
                raise ValueError(
                    f"Finding code {code_enum.value} with status FAIL must have severity {fail_severity.value}, got {severity_enum.value}"
                )
        else:
            if severity_enum != Severity.INFO:
                raise ValueError(
                    f"Finding code {code_enum.value} with status {status_enum.value} must have severity INFO, got {severity_enum.value}"
                )
        return self


class FlattenedFinding(Finding):
    module_name: ModuleName

    @field_validator("module_name", mode="before")
    @classmethod
    def _validate_module_name(cls, v: Any) -> ModuleName:
        if isinstance(v, ModuleName):
            return v
        if isinstance(v, str):
            return ModuleName(v)
        raise ValueError("Invalid module_name")


class Evidence(StrictContractModel):
    evidence_id: str
    evidence_type: EvidenceType
    description: str
    source_type: str
    source_reference: Optional[str] = None
    observed_at: Optional[str] = None

    @field_validator("evidence_id")
    @classmethod
    def _validate_evidence_id(cls, v: str) -> str:
        return _check_nonempty_id(v, "evidence_id")

    @field_validator("evidence_type", mode="before")
    @classmethod
    def _validate_evidence_type(cls, v: Any) -> EvidenceType:
        if isinstance(v, EvidenceType):
            return v
        if isinstance(v, str):
            return EvidenceType(v)
        raise ValueError("Invalid evidence_type")

    @field_validator("description", "source_type")
    @classmethod
    def _validate_req_strings(cls, v: str, info: Any) -> str:
        return _check_string_limit(v, info.field_name)

    @field_validator("source_reference")
    @classmethod
    def _validate_source_ref(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _check_string_limit(v, "evidence.source_reference")

    @field_validator("observed_at")
    @classmethod
    def _validate_observed_at(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return normalize_utc_timestamp(v, "evidence.observed_at")


class ModuleResult(StrictContractModel):
    contract_version: str
    module_name: ModuleName
    status: ModuleStatus
    findings: List[Finding]
    evidence: List[Evidence]
    missing_information: List[str]
    model_metadata: Optional[Dict[str, Any]] = None

    @field_validator("contract_version")
    @classmethod
    def _validate_contract_version(cls, v: str) -> str:
        if v != CONTRACT_VERSION:
            raise ValueError(f"Unsupported module contract_version '{v}'; expected '{CONTRACT_VERSION}'")
        return v

    @field_validator("module_name", mode="before")
    @classmethod
    def _validate_module_name(cls, v: Any) -> ModuleName:
        if isinstance(v, ModuleName):
            return v
        if isinstance(v, str):
            return ModuleName(v)
        raise ValueError("Invalid module_name")

    @field_validator("status", mode="before")
    @classmethod
    def _validate_status(cls, v: Any) -> ModuleStatus:
        if isinstance(v, ModuleStatus):
            return v
        if isinstance(v, str):
            return ModuleStatus(v)
        raise ValueError("Invalid module status")

    @field_validator("findings", "evidence", "missing_information")
    @classmethod
    def _validate_arrays(cls, v: list[Any], info: Any) -> list[Any]:
        return _check_array_limit(v, f"module_result.{info.field_name}")

    @field_validator("missing_information")
    @classmethod
    def _validate_missing_strings(cls, v: List[str]) -> List[str]:
        return [_check_string_limit(item, "missing_information[]") for item in v]

    @model_validator(mode="after")
    def _validate_module_semantics(self) -> "ModuleResult":
        mod = ModuleName(self.module_name)
        status = ModuleStatus(self.status)

        # Enforce finding-code ownership
        for finding in self.findings:
            code_enum = FindingCode(finding.code)
            owner, _ = FINDING_CODE_SPEC[code_enum]
            if owner != mod:
                raise ValueError(
                    f"Module '{mod.value}' cannot emit finding code '{code_enum.value}' (owned by '{owner.value}')"
                )

        # Failed / unavailable must include explanatory missing_information and no invented findings
        if status in (ModuleStatus.FAILED, ModuleStatus.UNAVAILABLE):
            if not self.missing_information:
                raise ValueError(
                    f"ModuleResult with status '{status.value}' must include non-empty missing_information"
                )
            if self.findings:
                raise ValueError(
                    f"ModuleResult with status '{status.value}' must not invent findings"
                )

        # Unique IDs within module
        f_ids = [f.finding_id for f in self.findings]
        if len(f_ids) != len(set(f_ids)):
            raise ValueError(f"Duplicate finding_id within module '{mod.value}'")
        e_ids = [e.evidence_id for e in self.evidence]
        if len(e_ids) != len(set(e_ids)):
            raise ValueError(f"Duplicate evidence_id within module '{mod.value}'")

        return self


class OrganizationReference(StrictContractModel):
    organization_name: str
    authoritative_domains: List[str]
    source_type: str
    source_reference: str
    is_synthetic: bool

    @field_validator("organization_name", "source_type")
    @classmethod
    def _validate_strings(cls, v: str, info: Any) -> str:
        return _check_string_limit(v, info.field_name)

    @field_validator("source_reference")
    @classmethod
    def _validate_source_ref(cls, v: str) -> str:
        return _check_nonempty_id(v, "organization_reference.source_reference")

    @field_validator("authoritative_domains")
    @classmethod
    def _validate_domains(cls, v: List[str]) -> List[str]:
        _check_array_limit(v, "authoritative_domains")
        if not v:
            raise ValueError("authoritative_domains must be a nonempty list")
        return [_check_nonempty_id(d, "authoritative_domains[]") for d in v]


class MailboxRule(StrictContractModel):
    destination: Optional[str] = None
    actions: List[str]
    conditions: List[str]
    is_hidden: bool

    @field_validator("destination")
    @classmethod
    def _validate_dest(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _check_string_limit(v, "rule.destination")

    @field_validator("actions", "conditions")
    @classmethod
    def _validate_lists(cls, v: List[str], info: Any) -> List[str]:
        _check_array_limit(v, f"rule.{info.field_name}")
        return [_check_string_limit(x, f"rule.{info.field_name}[]") for x in v]


class MailboxEvent(StrictContractModel):
    event_id: str
    event_type: MailboxEventType
    actor_id: str
    occurred_at: str
    rule: MailboxRule
    source_type: str
    source_reference: str

    @field_validator("event_id", "actor_id", "source_reference")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _check_nonempty_id(v, f"mailbox_event.{info.field_name}")

    @field_validator("event_type", mode="before")
    @classmethod
    def _validate_event_type(cls, v: Any) -> MailboxEventType:
        if isinstance(v, MailboxEventType):
            return v
        if isinstance(v, str):
            return MailboxEventType(v)
        raise ValueError("Invalid mailbox_event.event_type")

    @field_validator("occurred_at")
    @classmethod
    def _validate_occurred_at(cls, v: str) -> str:
        return normalize_utc_timestamp(v, "mailbox_event.occurred_at")

    @field_validator("source_type")
    @classmethod
    def _validate_source_type(cls, v: str) -> str:
        return _check_string_limit(v, "mailbox_event.source_type")


class SessionEvent(StrictContractModel):
    event_id: str
    event_type: SessionEventType
    actor_id: str
    occurred_at: str
    ip_address: Optional[str] = None
    device_id: Optional[str] = None
    device_known: TriState
    geo_context: str
    source_type: str
    source_reference: str

    @field_validator("event_id", "actor_id", "source_reference")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _check_nonempty_id(v, f"session_event.{info.field_name}")

    @field_validator("event_type", mode="before")
    @classmethod
    def _validate_event_type(cls, v: Any) -> SessionEventType:
        if isinstance(v, SessionEventType):
            return v
        if isinstance(v, str):
            return SessionEventType(v)
        raise ValueError("Invalid session_event.event_type")

    @field_validator("device_known", mode="before")
    @classmethod
    def _validate_device_known(cls, v: Any) -> TriState:
        if isinstance(v, TriState):
            return v
        if isinstance(v, str):
            return TriState(v)
        raise ValueError("Invalid session_event.device_known")

    @field_validator("occurred_at")
    @classmethod
    def _validate_occurred_at(cls, v: str) -> str:
        return normalize_utc_timestamp(v, "session_event.occurred_at")

    @field_validator("ip_address", "device_id")
    @classmethod
    def _validate_opt_strings(cls, v: Optional[str], info: Any) -> Optional[str]:
        if v is None:
            return None
        return _check_string_limit(v, f"session_event.{info.field_name}")

    @field_validator("geo_context", "source_type")
    @classmethod
    def _validate_req_strings(cls, v: str, info: Any) -> str:
        return _check_string_limit(v, f"session_event.{info.field_name}")


class ErpMasterDataEvent(StrictContractModel):
    event_id: str
    event_type: ErpEventType
    vendor_id: str
    occurred_at: str
    field_name: str
    old_value_reference: Optional[str] = None
    new_value_reference: Optional[str] = None
    changed_by: str
    independently_verified: TriState
    source_type: str
    source_reference: str
    verified_at: Optional[str] = None
    verification_method: Optional[str] = None
    verification_reference: Optional[str] = None

    @field_validator("event_id", "vendor_id", "source_reference")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _check_nonempty_id(v, f"erp_event.{info.field_name}")

    @field_validator("event_type", mode="before")
    @classmethod
    def _validate_event_type(cls, v: Any) -> ErpEventType:
        if isinstance(v, ErpEventType):
            return v
        if isinstance(v, str):
            return ErpEventType(v)
        raise ValueError("Invalid erp_event.event_type")

    @field_validator("independently_verified", mode="before")
    @classmethod
    def _validate_verified(cls, v: Any) -> TriState:
        if isinstance(v, TriState):
            return v
        if isinstance(v, str):
            return TriState(v)
        raise ValueError("Invalid erp_event.independently_verified")

    @field_validator("occurred_at")
    @classmethod
    def _validate_occurred_at(cls, v: str) -> str:
        return normalize_utc_timestamp(v, "erp_event.occurred_at")

    @field_validator("verified_at")
    @classmethod
    def _validate_verified_at(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return normalize_utc_timestamp(v, "erp_event.verified_at")

    @field_validator(
        "field_name",
        "changed_by",
        "source_type",
        "old_value_reference",
        "new_value_reference",
        "verification_method",
        "verification_reference",
    )
    @classmethod
    def _validate_strings(cls, v: Optional[str], info: Any) -> Optional[str]:
        if v is None:
            return None
        return _check_string_limit(v, f"erp_event.{info.field_name}")


class PaymentRecord(StrictContractModel):
    payment_id: str
    vendor_id: str
    invoice_id: str
    beneficiary_id: str
    amount_minor: int
    currency: str
    occurred_at: str
    status: PaymentStatus
    source_type: str
    source_reference: str

    @field_validator("payment_id", "vendor_id", "invoice_id", "beneficiary_id", "source_reference")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _check_nonempty_id(v, f"payment_record.{info.field_name}")

    @field_validator("amount_minor")
    @classmethod
    def _validate_amount(cls, v: int) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("payment_record.amount_minor must be an integer")
        if v < 0:
            raise ValueError("payment_record.amount_minor must be non-negative")
        return v

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, v: str) -> str:
        _check_string_limit(v, "payment_record.currency")
        if v != v.upper() or v not in ISO_4217_CODES:
            raise ValueError(f"payment_record.currency '{v}' is not a valid uppercase ISO 4217 code")
        return v

    @field_validator("occurred_at")
    @classmethod
    def _validate_occurred_at(cls, v: str) -> str:
        return normalize_utc_timestamp(v, "payment_record.occurred_at")

    @field_validator("status", mode="before")
    @classmethod
    def _validate_status(cls, v: Any) -> PaymentStatus:
        if isinstance(v, PaymentStatus):
            return v
        if isinstance(v, str):
            return PaymentStatus(v)
        raise ValueError("Invalid payment_record.status")

    @field_validator("source_type")
    @classmethod
    def _validate_source_type(cls, v: str) -> str:
        return _check_string_limit(v, "payment_record.source_type")


def _check_conflicting_duplicates(
    records: Optional[List[Any]],
    id_attr: str,
    label: str,
) -> None:
    if not records:
        return
    seen: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        rec_id = getattr(rec, id_attr)
        dumped = rec.model_dump()
        if rec_id in seen:
            if seen[rec_id] != dumped:
                raise ValueError(f"Conflicting duplicate {label} '{rec_id}'")
        else:
            seen[rec_id] = dumped


class AnalysisContext(StrictContractModel):
    mailbox_events: Optional[List[MailboxEvent]] = None
    session_events: Optional[List[SessionEvent]] = None
    erp_master_data_events: Optional[List[ErpMasterDataEvent]] = None
    payment_history: Optional[List[PaymentRecord]] = None
    organization_reference_data: Optional[List[OrganizationReference]] = None
    execution_mode: ExecutionMode = ExecutionMode.DEMO

    @field_validator("execution_mode", mode="before")
    @classmethod
    def _validate_execution_mode(cls, v: Any) -> ExecutionMode:
        if isinstance(v, ExecutionMode):
            mode = v
        elif isinstance(v, str):
            mode = ExecutionMode(v)
        else:
            raise ValueError("execution_mode must be 'demo' or 'test'")
        if mode == ExecutionMode.PRODUCTION:
            raise ValueError("execution_mode='production' is reserved and disabled in MVP")
        return mode

    @field_validator(
        "mailbox_events",
        "session_events",
        "erp_master_data_events",
        "payment_history",
        "organization_reference_data",
    )
    @classmethod
    def _validate_context_arrays(cls, v: Optional[List[Any]], info: Any) -> Optional[List[Any]]:
        if v is None:
            return None
        return _check_array_limit(v, f"analysis_context.{info.field_name}")

    @model_validator(mode="after")
    def _validate_no_conflicting_duplicates(self) -> "AnalysisContext":
        _check_conflicting_duplicates(self.mailbox_events, "event_id", "mailbox event_id")
        _check_conflicting_duplicates(self.session_events, "event_id", "session event_id")
        _check_conflicting_duplicates(self.erp_master_data_events, "event_id", "ERP event_id")
        _check_conflicting_duplicates(self.payment_history, "payment_id", "payment_id")
        return self


class FusionReport(StrictContractModel):
    contract_version: str = CONTRACT_VERSION
    submission_id: str
    overall_outcome: OverallOutcome
    risk_score: None = None
    risk_score_scale: None = None
    rationale: List[str]
    findings: List[FlattenedFinding]
    missing_information: List[str]
    recommended_actions: List[str]
    policy_triggers: List[str]
    module_results: List[ModuleResult]
    is_synthetic_demo: bool

    @field_validator("contract_version")
    @classmethod
    def _validate_cv(cls, v: str) -> str:
        if v != CONTRACT_VERSION:
            raise ValueError(f"Unsupported contract_version '{v}'")
        return v

    @field_validator("overall_outcome", mode="before")
    @classmethod
    def _validate_outcome(cls, v: Any) -> OverallOutcome:
        if isinstance(v, OverallOutcome):
            return v
        if isinstance(v, str):
            return OverallOutcome(v)
        raise ValueError("Invalid overall_outcome")

    @model_validator(mode="after")
    def _validate_report_invariants(self) -> "FusionReport":
        if len(self.module_results) != len(REGISTRY_MODULE_ORDER):
            raise ValueError(
                f"FusionReport must always contain all {len(REGISTRY_MODULE_ORDER)} module results"
            )
        expected_names = [m.value for m in REGISTRY_MODULE_ORDER]
        actual_names = [mr.module_name for mr in self.module_results]
        if actual_names != expected_names:
            raise ValueError(
                f"module_results must be in registry order {expected_names}, got {actual_names}"
            )
        # Global uniqueness of finding_id and evidence_id across the entire report
        all_fids = [f.finding_id for mr in self.module_results for f in mr.findings]
        if len(all_fids) != len(set(all_fids)):
            raise ValueError("Duplicate finding_id across module_results")
        all_eids = [e.evidence_id for mr in self.module_results for e in mr.evidence]
        if len(all_eids) != len(set(all_eids)):
            raise ValueError("Duplicate evidence_id across module_results")
        return self


class ErrorResponse(StrictContractModel):
    error_code: ErrorCode
    message: str
    field_errors: List[str] = Field(default_factory=list)


class HealthResponse(StrictContractModel):
    status: str
    contract_version: str = CONTRACT_VERSION
