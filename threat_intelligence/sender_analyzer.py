"""Sender identity & domain alignment analyzer (sender_intelligence).

Implements Member 2's sender_intelligence module per FraudLens AI v1.1:
- Sender email parsing and validation.
- Domain extraction and IDNA/casefold/trailing-dot normalization.
- Claimed organization comparison against authoritative reference records.
- Display-name/domain mismatch detection.
- Typographical and lookalike domain indicators.
- Conservative handling of unavailable or conflicting reference data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from email.utils import parseaddr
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
    format_utc_iso8601,
    parse_iso8601_utc,
)
from threat_intelligence.domain_analyzer import (
    detect_lookalike_domain,
    is_exact_or_subdomain,
    lookup_organization_reference,
    normalize_domain,
)

MAX_EMAIL_LENGTH = 320
MAX_DISPLAY_NAME_LENGTH = 512
_LOCAL_PART_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+$")
_EMBEDDED_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_EMBEDDED_DOMAIN_RE = re.compile(
    r"\b([A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.(?:[A-Za-z]{2,}|invalid))\b",
    re.IGNORECASE,
)


@dataclass
class ParsedEmail:
    """Parsed and validated sender email address."""

    raw: str
    local_part: Optional[str]
    raw_domain: Optional[str]
    normalized_domain: Optional[str]
    is_valid: bool
    error: Optional[str] = None


def parse_sender_email(raw_email: Optional[str]) -> ParsedEmail:
    """Parse and validate an email address safely without crashing on malformed input."""
    if raw_email is None or not isinstance(raw_email, str):
        return ParsedEmail(
            raw="",
            local_part=None,
            raw_domain=None,
            normalized_domain=None,
            is_valid=False,
            error="Email address is missing.",
        )

    trimmed = raw_email.strip()
    if not trimmed:
        return ParsedEmail(
            raw=raw_email,
            local_part=None,
            raw_domain=None,
            normalized_domain=None,
            is_valid=False,
            error="Email address is empty.",
        )

    if len(trimmed) > MAX_EMAIL_LENGTH:
        return ParsedEmail(
            raw=trimmed[:64] + "...",
            local_part=None,
            raw_domain=None,
            normalized_domain=None,
            is_valid=False,
            error="Email address exceeds maximum length.",
        )

    _, addr = parseaddr(trimmed)
    candidate = addr or trimmed
    if candidate.count("@") != 1:
        return ParsedEmail(
            raw=trimmed,
            local_part=None,
            raw_domain=None,
            normalized_domain=None,
            is_valid=False,
            error="Email address must contain exactly one '@' separator.",
        )

    local_part, raw_domain = candidate.split("@", 1)
    if not local_part or len(local_part) > 64 or not _LOCAL_PART_RE.match(local_part):
        return ParsedEmail(
            raw=trimmed,
            local_part=None,
            raw_domain=raw_domain,
            normalized_domain=None,
            is_valid=False,
            error="Email local-part is invalid.",
        )

    nd = normalize_domain(raw_domain)
    if not nd.is_valid or not nd.normalized:
        return ParsedEmail(
            raw=trimmed,
            local_part=local_part,
            raw_domain=raw_domain,
            normalized_domain=None,
            is_valid=False,
            error=nd.error or "Email domain is invalid.",
        )

    return ParsedEmail(
        raw=trimmed,
        local_part=local_part,
        raw_domain=raw_domain,
        normalized_domain=nd.normalized,
        is_valid=True,
    )


def extract_display_name_domains(display_name: Optional[str]) -> List[str]:
    """Extract any domain-like or email-embedded domains from a display name."""
    if not display_name or not isinstance(display_name, str):
        return []
    text = display_name.strip()[:MAX_DISPLAY_NAME_LENGTH]
    if not text:
        return []

    found: List[str] = []
    for match in _EMBEDDED_EMAIL_RE.findall(text):
        nd = normalize_domain(match)
        if nd.is_valid and nd.normalized and nd.normalized not in found:
            found.append(nd.normalized)

    for match in _EMBEDDED_DOMAIN_RE.findall(text):
        nd = normalize_domain(match)
        if nd.is_valid and nd.normalized and nd.normalized not in found:
            found.append(nd.normalized)

    return found


def analyze(
    submission: Union[Submission, Dict[str, Any], Any],
    context: Optional[Union[AnalysisContext, Dict[str, Any], Any]] = None,
) -> ModuleResult:
    """Analyze sender identity, claimed organization, display name, and domain lookalikes."""
    sub = coerce_submission(submission)
    ctx = coerce_context(context)

    submitted_dt = parse_iso8601_utc(sub.submitted_at)
    obs_ts = format_utc_iso8601(submitted_dt)
    src_type = "SYNTHETIC_DEMO" if sub.provenance.is_synthetic_demo else "USER_PROVIDED"
    evd_type = "synthetic" if sub.provenance.is_synthetic_demo else "derived"

    findings: List[Finding] = []
    evidence: List[Evidence] = []
    missing_info: List[str] = []
    has_partial = False

    f_idx = 0
    e_idx = 0

    def next_fid() -> str:
        nonlocal f_idx
        f_idx += 1
        return f"SND-{f_idx:03d}"

    def next_eid() -> str:
        nonlocal e_idx
        e_idx += 1
        return f"SND-EVD-{e_idx:03d}"

    has_email = bool(sub.sender.email_address and str(sub.sender.email_address).strip())
    has_claimed_org = bool(
        sub.sender.claimed_organization and str(sub.sender.claimed_organization).strip()
    )
    has_display_name = bool(
        sub.sender.display_name and str(sub.sender.display_name).strip()
    )

    if not has_email and not has_claimed_org and not has_display_name:
        return ModuleResult(
            contract_version=CONTRACT_VERSION,
            module_name="sender_intelligence",
            status="completed",
            findings=[],
            evidence=[],
            missing_information=[],
            model_metadata=None,
        )

    parsed_email = parse_sender_email(sub.sender.email_address)
    if has_email and not parsed_email.is_valid:
        has_partial = True
        missing_info.append(
            f"Sender email address could not be parsed: {parsed_email.error}"
        )

    # 1. Display-name vs sender domain check
    if has_display_name and parsed_email.is_valid and parsed_email.normalized_domain:
        claimed_domains_in_name = extract_display_name_domains(sub.sender.display_name)
        mismatched = [
            d
            for d in claimed_domains_in_name
            if not is_exact_or_subdomain(parsed_email.normalized_domain, d)
        ]
        if mismatched:
            findings.append(
                build_finding(
                    finding_id=next_fid(),
                    code="DISPLAY_NAME_DOMAIN_MISMATCH",
                    title="Display name references a different domain",
                    status="FAIL",
                    summary=(
                        "Sender display name contains a domain reference that does not "
                        "match the actual sender email domain."
                    ),
                    observed_value={
                        "display_name_domains": mismatched,
                        "sender_domain": parsed_email.normalized_domain,
                    },
                    expected_or_baseline=parsed_email.normalized_domain,
                    source_reference=sub.submission_id,
                    timestamp=obs_ts,
                )
            )
            evidence.append(
                Evidence(
                    evidence_id=next_eid(),
                    evidence_type=evd_type,
                    description=(
                        "Display name contains domain/email token differing from sender "
                        f"domain '{parsed_email.normalized_domain}'."
                    ),
                    source_type=src_type,
                    source_reference=sub.submission_id,
                    observed_at=obs_ts,
                )
            )

    # 2. Claimed organization vs authoritative reference data
    org_domains_for_lookalike: List[str] = []
    if has_claimed_org:
        if not parsed_email.is_valid or not parsed_email.normalized_domain:
            has_partial = True
            findings.append(
                build_finding(
                    finding_id=next_fid(),
                    code="ORG_REFERENCE_UNAVAILABLE",
                    title="Organization domain comparison unavailable",
                    status="UNKNOWN",
                    summary=(
                        "Claimed organization cannot be compared because sender email "
                        "domain is missing or invalid."
                    ),
                    observed_value=sub.sender.claimed_organization,
                    expected_or_baseline=None,
                    source_reference=sub.submission_id,
                    timestamp=obs_ts,
                )
            )
            missing_info.append(
                "Valid sender email domain required for claimed organization comparison."
            )
        else:
            lookup = lookup_organization_reference(
                sub.sender.claimed_organization, ctx.organization_reference_data
            )
            if lookup.status in ("unavailable", "conflict"):
                has_partial = True
                findings.append(
                    build_finding(
                        finding_id=next_fid(),
                        code="ORG_REFERENCE_UNAVAILABLE",
                        title="Authoritative organization reference unavailable",
                        status="UNKNOWN",
                        summary=lookup.reason
                        or "Authoritative organization reference data is unavailable.",
                        observed_value={
                            "claimed_organization": lookup.organization_name,
                            "sender_domain": parsed_email.normalized_domain,
                        },
                        expected_or_baseline=None,
                        source_reference=(
                            ",".join(lookup.source_references)
                            if lookup.source_references
                            else None
                        ),
                        timestamp=obs_ts,
                    )
                )
                evidence.append(
                    Evidence(
                        evidence_id=next_eid(),
                        evidence_type="synthetic" if lookup.is_synthetic else evd_type,
                        description=lookup.reason
                        or "Organization reference lookup did not yield a unique record.",
                        source_type="SYNTHETIC_DEMO" if lookup.is_synthetic else src_type,
                        source_reference=(
                            ",".join(lookup.source_references)
                            if lookup.source_references
                            else sub.submission_id
                        ),
                        observed_at=obs_ts,
                    )
                )
                missing_info.append(
                    lookup.reason
                    or "Authoritative organization reference data not supplied."
                )
            else:
                org_domains_for_lookalike = lookup.authoritative_domains
                aligned = any(
                    is_exact_or_subdomain(parsed_email.normalized_domain, auth_dom)
                    for auth_dom in lookup.authoritative_domains
                )
                ref_id = ",".join(lookup.source_references)
                if aligned:
                    findings.append(
                        build_finding(
                            finding_id=next_fid(),
                            code="ORG_DOMAIN_MISMATCH",
                            title="Domain alignment check passed",
                            status="PASS",
                            summary=(
                                "Domain alignment check passed: sender domain matches an "
                                "authoritative domain for the claimed organization. "
                                "Domain alignment does not establish safe intent."
                            ),
                            observed_value=parsed_email.normalized_domain,
                            expected_or_baseline=lookup.authoritative_domains,
                            source_reference=ref_id,
                            timestamp=obs_ts,
                        )
                    )
                else:
                    findings.append(
                        build_finding(
                            finding_id=next_fid(),
                            code="ORG_DOMAIN_MISMATCH",
                            title="Sender domain does not match claimed organization",
                            status="FAIL",
                            summary=(
                                "Sender domain does not match any authoritative domain "
                                "recorded for the claimed organization."
                            ),
                            observed_value=parsed_email.normalized_domain,
                            expected_or_baseline=lookup.authoritative_domains,
                            source_reference=ref_id,
                            timestamp=obs_ts,
                        )
                    )
                evidence.append(
                    Evidence(
                        evidence_id=next_eid(),
                        evidence_type="synthetic" if lookup.is_synthetic else evd_type,
                        description=(
                            f"Compared sender domain '{parsed_email.normalized_domain}' "
                            f"against authoritative domains {lookup.authoritative_domains} "
                            f"for '{lookup.organization_name}'."
                        ),
                        source_type="SYNTHETIC_DEMO" if lookup.is_synthetic else src_type,
                        source_reference=ref_id,
                        observed_at=obs_ts,
                    )
                )

    # 3. Typographical / lookalike domain indicators
    if parsed_email.is_valid and parsed_email.normalized_domain:
        all_ref_domains: List[str] = list(org_domains_for_lookalike)
        if not all_ref_domains and ctx.organization_reference_data:
            for rec in ctx.organization_reference_data:
                doms = (
                    rec.get("authoritative_domains", [])
                    if isinstance(rec, dict)
                    else getattr(rec, "authoritative_domains", [])
                )
                for d in doms or []:
                    if d not in all_ref_domains:
                        all_ref_domains.append(d)

        lookalike = detect_lookalike_domain(
            parsed_email.raw_domain or parsed_email.normalized_domain,
            all_ref_domains,
        )
        if lookalike.is_lookalike:
            findings.append(
                build_finding(
                    finding_id=next_fid(),
                    code="LOOKALIKE_DOMAIN",
                    title="Lookalike or typographical domain indicators detected",
                    status="FAIL",
                    summary=(
                        "Sender domain exhibits typographical, homoglyph, or punycode "
                        "lookalike indicators."
                    ),
                    observed_value={
                        "sender_domain": parsed_email.normalized_domain,
                        "indicators": lookalike.indicators,
                        "similarity_score": lookalike.similarity_score,
                    },
                    expected_or_baseline=lookalike.matched_reference_domain,
                    source_reference=sub.submission_id,
                    timestamp=obs_ts,
                )
            )
            evidence.append(
                Evidence(
                    evidence_id=next_eid(),
                    evidence_type=evd_type,
                    description=(
                        f"Lookalike domain indicators {lookalike.indicators} detected "
                        f"for '{parsed_email.normalized_domain}'."
                    ),
                    source_type=src_type,
                    source_reference=sub.submission_id,
                    observed_at=obs_ts,
                )
            )

    status = "partial" if has_partial else "completed"
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name="sender_intelligence",
        status=status,
        findings=findings,
        evidence=evidence,
        missing_information=missing_info,
        model_metadata=None,
    )
