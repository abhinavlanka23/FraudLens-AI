"""Technical intelligence adapter (technical_intelligence).

Combines safe local URL analysis and email header authentication parsing
into a Contract v1.1 ModuleResult.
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
    format_utc_iso8601,
    parse_iso8601_utc,
)
from threat_intelligence.email_header_parser import parse_email_headers
from threat_intelligence.url_analyzer import analyze_urls


def analyze(
    submission: Union[Submission, Dict[str, Any], Any],
    context: Optional[Union[AnalysisContext, Dict[str, Any], Any]] = None,
) -> ModuleResult:
    """Analyze URLs and raw email headers for technical_intelligence."""
    sub = coerce_submission(submission)
    _ = coerce_context(context)

    submitted_dt = parse_iso8601_utc(sub.submitted_at)
    obs_ts = format_utc_iso8601(submitted_dt)
    src_type = "SYNTHETIC_DEMO" if sub.provenance.is_synthetic_demo else "USER_PROVIDED"
    evd_type = "synthetic" if sub.provenance.is_synthetic_demo else "observed"

    findings: List[Finding] = []
    evidence: List[Evidence] = []
    missing_info: List[str] = []
    has_partial = False

    f_idx = 0
    e_idx = 0

    def next_fid() -> str:
        nonlocal f_idx
        f_idx += 1
        return f"TECH-{f_idx:03d}"

    def next_eid() -> str:
        nonlocal e_idx
        e_idx += 1
        return f"TECH-EVD-{e_idx:03d}"

    # 1. URL analysis (applicable when URLs are supplied or channel is 'url')
    urls = sub.content.urls or []
    if urls:
        url_results = analyze_urls(urls)
        suspicious_items = [r for r in url_results if r.is_suspicious]
        invalid_items = [r for r in url_results if not r.is_valid and not r.is_suspicious]

        if suspicious_items:
            findings.append(
                build_finding(
                    finding_id=next_fid(),
                    code="SUSPICIOUS_URL_FEATURES",
                    title="Suspicious URL features detected",
                    status="FAIL",
                    summary=(
                        f"{len(suspicious_items)} of {len(url_results)} URL(s) exhibited "
                        "suspicious structural or syntax features during local parsing."
                    ),
                    observed_value=[
                        {
                            "host": item.normalized_host or item.hostname,
                            "features": item.features,
                            "redirect_targets": item.redirect_targets,
                        }
                        for item in suspicious_items
                    ],
                    expected_or_baseline="Standard HTTPS URL without obfuscated host or userinfo",
                    source_reference=sub.submission_id,
                    timestamp=obs_ts,
                )
            )
            evidence.append(
                Evidence(
                    evidence_id=next_eid(),
                    evidence_type=evd_type,
                    description=(
                        "Local URL parser flagged features: "
                        + ", ".join(
                            sorted(
                                {feat for item in suspicious_items for feat in item.features}
                            )
                        )
                    ),
                    source_type=src_type,
                    source_reference=sub.submission_id,
                    observed_at=obs_ts,
                )
            )
        elif invalid_items:
            has_partial = True
            findings.append(
                build_finding(
                    finding_id=next_fid(),
                    code="SUSPICIOUS_URL_FEATURES",
                    title="URL could not be parsed cleanly",
                    status="UNKNOWN",
                    summary="One or more supplied URLs were empty or malformed.",
                    observed_value=[
                        {"error": item.error} for item in invalid_items
                    ],
                    expected_or_baseline=None,
                    source_reference=sub.submission_id,
                    timestamp=obs_ts,
                )
            )
            missing_info.append("One or more supplied URLs were empty or malformed.")
        else:
            findings.append(
                build_finding(
                    finding_id=next_fid(),
                    code="SUSPICIOUS_URL_FEATURES",
                    title="No suspicious URL syntax features detected",
                    status="PASS",
                    summary=(
                        f"Parsed {len(url_results)} URL(s) locally with no suspicious "
                        "syntax features. Local parsing does not verify destination safety."
                    ),
                    observed_value=[
                        {"host": item.normalized_host, "scheme": item.scheme}
                        for item in url_results
                    ],
                    expected_or_baseline="No suspicious local URL features",
                    source_reference=sub.submission_id,
                    timestamp=obs_ts,
                )
            )
            evidence.append(
                Evidence(
                    evidence_id=next_eid(),
                    evidence_type=evd_type,
                    description=f"Locally parsed {len(url_results)} URL(s) without network access.",
                    source_type=src_type,
                    source_reference=sub.submission_id,
                    observed_at=obs_ts,
                )
            )
    elif sub.channel == "url":
        has_partial = True
        missing_info.append("URL channel submission contained no URLs to analyze.")

    # 2. Email header analysis (applicable for email/mixed or when raw_headers supplied)
    header_applicable = sub.channel in ("email", "mixed") or sub.content.raw_headers is not None
    if header_applicable:
        hdr_res = parse_email_headers(
            sub.content.raw_headers, trusted_verifier_provenance=False
        )
        if not hdr_res.headers_present:
            has_partial = True
            findings.append(
                build_finding(
                    finding_id=next_fid(),
                    code="AUTH_HEADERS_MISSING",
                    title="Email authentication headers missing",
                    status="UNKNOWN",
                    summary=(
                        "Raw email headers were not supplied; email authentication "
                        "cannot be evaluated."
                    ),
                    observed_value=None,
                    expected_or_baseline="Authentication-Results header with trusted provenance",
                    source_reference=sub.submission_id,
                    timestamp=obs_ts,
                )
            )
        elif hdr_res.parse_error:
            has_partial = True

        for obs in hdr_res.observations:
            if obs.effective_status == "UNKNOWN":
                has_partial = True
            findings.append(
                build_finding(
                    finding_id=next_fid(),
                    code="SPF_DKIM_DMARC_RESULT",
                    title=f"{obs.mechanism.upper()} authentication observation",
                    status=obs.effective_status,
                    summary=obs.summary,
                    observed_value={
                        "mechanism": obs.mechanism,
                        "claimed_result": obs.claimed_result,
                        "trusted_provenance": obs.trusted_provenance,
                        "effective_status": obs.effective_status,
                    },
                    expected_or_baseline="Trusted verifier PASS",
                    source_reference=sub.submission_id,
                    timestamp=obs_ts,
                )
            )

        if hdr_res.headers_present:
            evidence.append(
                Evidence(
                    evidence_id=next_eid(),
                    evidence_type=evd_type,
                    description=(
                        f"Parsed supplied raw headers ({hdr_res.authentication_results_count} "
                        "Authentication-Results header(s)); untrusted claims cannot establish PASS."
                    ),
                    source_type=src_type,
                    source_reference=sub.submission_id,
                    observed_at=obs_ts,
                )
            )
        missing_info.extend(hdr_res.missing_information)

    status = "partial" if has_partial else "completed"
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name="technical_intelligence",
        status=status,
        findings=findings,
        evidence=evidence,
        missing_information=list(dict.fromkeys(missing_info)),
        model_metadata=None,
    )
