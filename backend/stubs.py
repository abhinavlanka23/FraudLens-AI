"""Contract-compliant stub adapters for isolated policy, orchestration, and contract tests.

Owned by Member 3.
IMPORTANT: These stubs are strictly for isolated testing and must NEVER replace
real Member 1 or Member 2 implementations in the production/demo runtime.
"""

from __future__ import annotations

from typing import Dict

from backend.registry import AdapterCallable, RegisteredModule, build_custom_registry
from backend.schemas import (
    CONTRACT_VERSION,
    AnalysisContext,
    Evidence,
    EvidenceType,
    Finding,
    FindingCode,
    FindingStatus,
    ModuleName,
    ModuleResult,
    ModuleStatus,
    Severity,
    Submission,
)


def _evd_type(sub: Submission) -> EvidenceType:
    return EvidenceType.SYNTHETIC if sub.provenance.is_synthetic_demo else EvidenceType.OBSERVED


def _src_type(sub: Submission) -> str:
    return "SYNTHETIC_DEMO" if sub.provenance.is_synthetic_demo else "USER_PROVIDED"


def stub_message_analyzer(sub: Submission, ctx: AnalysisContext) -> ModuleResult:
    findings = []
    evidence = []
    if sub.submission_id == "DEMO-01":
        findings.append(
            Finding(
                finding_id="STUB-MSG-001",
                code=FindingCode.SECRET_DISCLOSURE_REQUEST,
                title="Secret disclosure request detected",
                severity=Severity.CRITICAL,
                status=FindingStatus.FAIL,
                summary="Message requests disclosure of an OTP.",
                observed_value={"matched_category": "otp_request"},
                expected_or_baseline="No secret disclosure request",
                source_reference=sub.submission_id,
                timestamp=sub.submitted_at,
                module_confidence=None,
            )
        )
        evidence.append(
            Evidence(
                evidence_id="STUB-MSG-EVD-001",
                evidence_type=_evd_type(sub),
                description="Stub detected OTP request pattern.",
                source_type=_src_type(sub),
                source_reference=sub.submission_id,
                observed_at=sub.submitted_at,
            )
        )
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=ModuleName.MESSAGE_INTELLIGENCE,
        status=ModuleStatus.COMPLETED,
        findings=findings,
        evidence=evidence,
        missing_information=[],
        model_metadata=None,
    )


def stub_sender_analyzer(sub: Submission, ctx: AnalysisContext) -> ModuleResult:
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=ModuleName.SENDER_INTELLIGENCE,
        status=ModuleStatus.COMPLETED,
        findings=[],
        evidence=[],
        missing_information=[],
        model_metadata=None,
    )


def stub_technical_analyzer(sub: Submission, ctx: AnalysisContext) -> ModuleResult:
    if sub.content.raw_headers is None and sub.channel in ("email", "mixed"):
        return ModuleResult(
            contract_version=CONTRACT_VERSION,
            module_name=ModuleName.TECHNICAL_INTELLIGENCE,
            status=ModuleStatus.PARTIAL,
            findings=[
                Finding(
                    finding_id="STUB-TECH-001",
                    code=FindingCode.AUTH_HEADERS_MISSING,
                    title="Email authentication headers missing",
                    severity=Severity.INFO,
                    status=FindingStatus.UNKNOWN,
                    summary="Raw email headers were not supplied.",
                    observed_value=None,
                    expected_or_baseline="Raw Authentication-Results header",
                    source_reference=sub.submission_id,
                    timestamp=sub.submitted_at,
                    module_confidence=None,
                ),
                Finding(
                    finding_id="STUB-TECH-002",
                    code=FindingCode.SPF_DKIM_DMARC_RESULT,
                    title="SPF/DKIM/DMARC authentication status unknown",
                    severity=Severity.INFO,
                    status=FindingStatus.UNKNOWN,
                    summary="Cannot evaluate SPF/DKIM/DMARC without raw headers.",
                    observed_value={"mechanism": "spf", "result": "unknown"},
                    expected_or_baseline="Trusted Authentication-Results",
                    source_reference=sub.submission_id,
                    timestamp=sub.submitted_at,
                    module_confidence=None,
                ),
            ],
            evidence=[],
            missing_information=["Raw email headers were not supplied."],
            model_metadata=None,
        )
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=ModuleName.TECHNICAL_INTELLIGENCE,
        status=ModuleStatus.COMPLETED,
        findings=[],
        evidence=[],
        missing_information=[],
        model_metadata=None,
    )


def stub_behavioural_analyzer(sub: Submission, ctx: AnalysisContext) -> ModuleResult:
    findings = []
    evidence = []
    if sub.submission_id == "DEMO-04":
        findings.extend([
            Finding(
                finding_id="STUB-BEH-001",
                code=FindingCode.SUSPICIOUS_FORWARDING_RULE,
                title="Suspicious mailbox forwarding rule activity",
                severity=Severity.HIGH,
                status=FindingStatus.FAIL,
                summary="External forwarding with DELETE action within 48h window.",
                observed_value={"event_id": "EV-001"},
                expected_or_baseline="No external forwarding+delete rule",
                source_reference="MAIL-AUDIT-001",
                timestamp="2026-12-10T09:00:00Z",
                module_confidence=None,
            ),
            Finding(
                finding_id="STUB-BEH-002",
                code=FindingCode.ANOMALOUS_SESSION,
                title="Anomalous session activity",
                severity=Severity.HIGH,
                status=FindingStatus.FAIL,
                summary="Unfamiliar device login within 48h window.",
                observed_value={"event_id": "SE-001"},
                expected_or_baseline="Known device",
                source_reference="IDP-LOG-001",
                timestamp="2026-12-10T09:05:00Z",
                module_confidence=None,
            ),
        ])
        evidence.extend([
            Evidence(
                evidence_id="STUB-BEH-EVD-001",
                evidence_type=_evd_type(sub),
                description="Stub mailbox forwarding rule.",
                source_type=_src_type(sub),
                source_reference="MAIL-AUDIT-001",
                observed_at="2026-12-10T09:00:00Z",
            ),
            Evidence(
                evidence_id="STUB-BEH-EVD-002",
                evidence_type=_evd_type(sub),
                description="Stub unfamiliar device login.",
                source_type=_src_type(sub),
                source_reference="IDP-LOG-001",
                observed_at="2026-12-10T09:05:00Z",
            ),
        ])
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=ModuleName.BEHAVIOURAL_INTELLIGENCE,
        status=ModuleStatus.COMPLETED,
        findings=findings,
        evidence=evidence,
        missing_information=[],
        model_metadata=None,
    )


def stub_financial_analyzer(sub: Submission, ctx: AnalysisContext) -> ModuleResult:
    findings = []
    evidence = []
    if sub.submission_id == "DEMO-02":
        findings.append(
            Finding(
                finding_id="STUB-FIN-001",
                code=FindingCode.NEW_BENEFICIARY,
                title="Unverified beneficiary change",
                severity=Severity.HIGH,
                status=FindingStatus.FAIL,
                summary="Requested beneficiary differs from verified baseline.",
                observed_value="BEN-002",
                expected_or_baseline="BEN-001",
                source_reference="ERP-AUDIT-17",
                timestamp="2026-12-10T10:30:00Z",
                module_confidence=None,
            )
        )
        evidence.append(
            Evidence(
                evidence_id="STUB-FIN-EVD-001",
                evidence_type=_evd_type(sub),
                description="Stub unverified beneficiary change.",
                source_type=_src_type(sub),
                source_reference="ERP-AUDIT-17",
                observed_at="2026-12-10T10:30:00Z",
            )
        )
    elif sub.submission_id == "DEMO-03":
        findings.append(
            Finding(
                finding_id="STUB-FIN-002",
                code=FindingCode.DUPLICATE_INVOICE,
                title="Duplicate invoice payment request",
                severity=Severity.HIGH,
                status=FindingStatus.FAIL,
                summary="Invoice INV-104 already paid in PAY-001.",
                observed_value="INV-104",
                expected_or_baseline="No duplicate invoice",
                source_reference="ERP-PAY-001",
                timestamp="2026-12-10T11:00:00Z",
                module_confidence=None,
            )
        )
        evidence.append(
            Evidence(
                evidence_id="STUB-FIN-EVD-002",
                evidence_type=_evd_type(sub),
                description="Stub duplicate invoice.",
                source_type=_src_type(sub),
                source_reference="ERP-PAY-001",
                observed_at="2026-12-10T11:00:00Z",
            )
        )
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=ModuleName.FINANCIAL_INTELLIGENCE,
        status=ModuleStatus.COMPLETED,
        findings=findings,
        evidence=evidence,
        missing_information=[],
        model_metadata=None,
    )


def get_stub_registry() -> list[RegisteredModule]:
    """Return a registry wired exclusively to contract-compliant test stubs."""
    adapters: Dict[ModuleName, AdapterCallable] = {
        ModuleName.MESSAGE_INTELLIGENCE: stub_message_analyzer,
        ModuleName.SENDER_INTELLIGENCE: stub_sender_analyzer,
        ModuleName.TECHNICAL_INTELLIGENCE: stub_technical_analyzer,
        ModuleName.BEHAVIOURAL_INTELLIGENCE: stub_behavioural_analyzer,
        ModuleName.FINANCIAL_INTELLIGENCE: stub_financial_analyzer,
    }
    return build_custom_registry(adapters)
