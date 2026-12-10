"""Safe email header parser for SPF, DKIM, and DMARC observations.

Parses explicitly supplied raw email headers locally and extracts
Authentication-Results claims without fabricating missing results or
treating untrusted headers as verified PASS.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from email.parser import Parser
from email.policy import compat32
from typing import Dict, List, Optional

MAX_RAW_HEADERS_LENGTH = 65536
MECHANISMS = ("spf", "dkim", "dmarc")

_MECH_RESULT_RE = re.compile(
    r"\b(spf|dkim|dmarc)\s*=\s*(pass|fail|softfail|neutral|none|temperror|permerror|bestguesspass)\b",
    re.IGNORECASE,
)


@dataclass
class MechanismObservation:
    """Observation for a single email authentication mechanism."""

    mechanism: str  # "spf" | "dkim" | "dmarc"
    claimed_result: Optional[str]  # raw result from header, or None if absent
    effective_status: str  # "FAIL" | "UNKNOWN" (never PASS without trusted provenance)
    trusted_provenance: bool
    summary: str


@dataclass
class HeaderParseResult:
    """Parsed email header authentication observations."""

    headers_present: bool
    parse_error: Optional[str] = None
    authentication_results_count: int = 0
    observations: List[MechanismObservation] = field(default_factory=list)
    missing_information: List[str] = field(default_factory=list)


def parse_email_headers(
    raw_headers: Optional[str],
    *,
    trusted_verifier_provenance: bool = False,
) -> HeaderParseResult:
    """Parse raw email headers and extract SPF/DKIM/DMARC observations.

    Per FraudLens AI v1.1 (Section D2):
    - Missing headers emit UNKNOWN for each mechanism.
    - Untrusted headers cannot establish PASS; claimed 'pass' without
      trusted verifier provenance is downgraded to UNKNOWN.
    - Never infers authentication from the visible From address.
    """
    if raw_headers is None or not isinstance(raw_headers, str) or not raw_headers.strip():
        obs = [
            MechanismObservation(
                mechanism=mech,
                claimed_result=None,
                effective_status="UNKNOWN",
                trusted_provenance=False,
                summary=f"{mech.upper()} authentication status is unknown because raw email headers were not supplied.",
            )
            for mech in MECHANISMS
        ]
        return HeaderParseResult(
            headers_present=False,
            observations=obs,
            missing_information=[
                "Raw email headers not supplied; SPF, DKIM, and DMARC results are unknown."
            ],
        )

    if len(raw_headers) > MAX_RAW_HEADERS_LENGTH:
        obs = [
            MechanismObservation(
                mechanism=mech,
                claimed_result=None,
                effective_status="UNKNOWN",
                trusted_provenance=False,
                summary=f"{mech.upper()} status unknown because raw headers exceeded maximum allowed size.",
            )
            for mech in MECHANISMS
        ]
        return HeaderParseResult(
            headers_present=True,
            parse_error="Raw headers exceed maximum 64 KiB limit.",
            observations=obs,
            missing_information=[
                "Supplied raw headers exceeded 64 KiB limit and could not be safely parsed."
            ],
        )

    try:
        msg = Parser(policy=compat32).parsestr(raw_headers, headersonly=True)
    except Exception as exc:  # pragma: no cover - defensive guard
        obs = [
            MechanismObservation(
                mechanism=mech,
                claimed_result=None,
                effective_status="UNKNOWN",
                trusted_provenance=False,
                summary=f"{mech.upper()} status unknown due to malformed email headers.",
            )
            for mech in MECHANISMS
        ]
        return HeaderParseResult(
            headers_present=True,
            parse_error=f"Malformed raw headers: {exc}",
            observations=obs,
            missing_information=["Supplied raw email headers could not be parsed."],
        )

    auth_headers = msg.get_all("Authentication-Results") or []
    found_claims: Dict[str, str] = {}
    _fail_results = {"fail", "softfail", "permerror"}
    for hdr in auth_headers:
        for mech, result in _MECH_RESULT_RE.findall(str(hdr)):
            mech_l = mech.lower()
            res_l = result.lower()
            if mech_l not in found_claims:
                found_claims[mech_l] = res_l
            elif res_l in _fail_results and found_claims[mech_l] not in _fail_results:
                # Preserve negative auth claims if multiple headers exist
                found_claims[mech_l] = res_l

    observations: List[MechanismObservation] = []
    missing_info: List[str] = []

    if not auth_headers:
        missing_info.append(
            "Authentication-Results header not found in supplied raw headers."
        )

    untrusted_pass_seen = False
    for mech in MECHANISMS:
        claimed = found_claims.get(mech)
        if claimed is None:
            observations.append(
                MechanismObservation(
                    mechanism=mech,
                    claimed_result=None,
                    effective_status="UNKNOWN",
                    trusted_provenance=trusted_verifier_provenance,
                    summary=f"{mech.upper()} result not present in supplied Authentication-Results headers.",
                )
            )
        elif claimed in ("fail", "softfail", "permerror"):
            observations.append(
                MechanismObservation(
                    mechanism=mech,
                    claimed_result=claimed,
                    effective_status="FAIL",
                    trusted_provenance=trusted_verifier_provenance,
                    summary=(
                        f"{mech.upper()} reported '{claimed}' in supplied "
                        "Authentication-Results header."
                    ),
                )
            )
        elif claimed == "pass":
            if trusted_verifier_provenance:
                observations.append(
                    MechanismObservation(
                        mechanism=mech,
                        claimed_result=claimed,
                        effective_status="PASS",
                        trusted_provenance=True,
                        summary=f"{mech.upper()} passed with trusted verifier provenance.",
                    )
                )
            else:
                untrusted_pass_seen = True
                observations.append(
                    MechanismObservation(
                        mechanism=mech,
                        claimed_result=claimed,
                        effective_status="UNKNOWN",
                        trusted_provenance=False,
                        summary=(
                            f"Supplied header claims {mech.upper()}='pass', but trusted "
                            "verifier provenance is unavailable in Contract v1.1; "
                            "treated conservatively as UNKNOWN."
                        ),
                    )
                )
        else:
            observations.append(
                MechanismObservation(
                    mechanism=mech,
                    claimed_result=claimed,
                    effective_status="UNKNOWN",
                    trusted_provenance=trusted_verifier_provenance,
                    summary=f"{mech.upper()} reported non-conclusive result '{claimed}'.",
                )
            )

    if untrusted_pass_seen:
        missing_info.append(
            "Trusted email-authentication verifier provenance is unavailable; "
            "header 'pass' claims cannot establish PASS."
        )

    return HeaderParseResult(
        headers_present=True,
        authentication_results_count=len(auth_headers),
        observations=observations,
        missing_information=missing_info,
    )
