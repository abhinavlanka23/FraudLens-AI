"""Domain normalization, authoritative matching, and lookalike analysis.

Implements safe, deterministic domain comparison rules per FraudLens AI v1.1:
- IDNA normalization, lowercasing, and trailing-dot removal.
- Exact domain matching or valid dot-boundary subdomain matching only.
- Never uses substring matching for domain trust.
- Conflicting organization reference records yield UNKNOWN.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

MAX_DOMAIN_LENGTH = 253
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

# Common ASCII homoglyph/typosquatting substitutions for comparison only.
_CONFUSABLE_TRANS = str.maketrans(
    {
        "0": "o",
        "1": "l",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
    }
)


@dataclass
class NormalizedDomain:
    """Result of normalizing a raw domain string."""

    raw: str
    normalized: Optional[str]
    has_non_ascii: bool
    is_punycode: bool
    is_valid: bool
    error: Optional[str] = None


@dataclass
class OrgLookupResult:
    """Result of looking up a claimed organization in reference data."""

    status: str  # "found" | "unavailable" | "conflict"
    organization_name: str
    authoritative_domains: List[str]
    source_references: List[str]
    is_synthetic: bool
    reason: Optional[str] = None


@dataclass
class LookalikeResult:
    """Result of checking a domain for typographical/lookalike indicators."""

    is_lookalike: bool
    matched_reference_domain: Optional[str]
    indicators: List[str]
    similarity_score: float


def normalize_domain(raw_domain: Optional[str]) -> NormalizedDomain:
    """Normalize a DNS hostname with IDNA, lowercase, and trailing-dot removal."""
    if raw_domain is None or not isinstance(raw_domain, str):
        return NormalizedDomain(
            raw="",
            normalized=None,
            has_non_ascii=False,
            is_punycode=False,
            is_valid=False,
            error="Domain is missing or not a string.",
        )

    trimmed = raw_domain.strip()
    if not trimmed:
        return NormalizedDomain(
            raw=raw_domain,
            normalized=None,
            has_non_ascii=False,
            is_punycode=False,
            is_valid=False,
            error="Domain is empty.",
        )

    if len(trimmed) > MAX_DOMAIN_LENGTH * 2:
        return NormalizedDomain(
            raw=trimmed[:64] + "...",
            normalized=None,
            has_non_ascii=any(ord(ch) > 127 for ch in trimmed[:256]),
            is_punycode=False,
            is_valid=False,
            error="Domain exceeds maximum length.",
        )

    has_non_ascii = any(ord(ch) > 127 for ch in trimmed)
    stripped_dot = trimmed.rstrip(".")
    if not stripped_dot:
        return NormalizedDomain(
            raw=trimmed,
            normalized=None,
            has_non_ascii=has_non_ascii,
            is_punycode=False,
            is_valid=False,
            error="Domain contains only dots.",
        )

    try:
        # Unicode NFC normalization before IDNA encoding for deterministic handling.
        nfc = unicodedata.normalize("NFC", stripped_dot)
        ascii_domain = nfc.encode("idna").decode("ascii").lower().rstrip(".")
    except UnicodeError:
        return NormalizedDomain(
            raw=trimmed,
            normalized=None,
            has_non_ascii=has_non_ascii,
            is_punycode=False,
            is_valid=False,
            error="Malformed internationalized domain (IDNA encoding failed).",
        )

    if not ascii_domain or len(ascii_domain) > MAX_DOMAIN_LENGTH:
        return NormalizedDomain(
            raw=trimmed,
            normalized=None,
            has_non_ascii=has_non_ascii,
            is_punycode="xn--" in (ascii_domain or ""),
            is_valid=False,
            error="Normalized domain is empty or exceeds 253 characters.",
        )

    labels = ascii_domain.split(".")
    if len(labels) < 2 or any(not _DNS_LABEL_RE.match(lbl) for lbl in labels):
        return NormalizedDomain(
            raw=trimmed,
            normalized=None,
            has_non_ascii=has_non_ascii,
            is_punycode=any(lbl.startswith("xn--") for lbl in labels),
            is_valid=False,
            error="Domain has invalid DNS label syntax.",
        )

    is_punycode = any(lbl.startswith("xn--") for lbl in labels)
    return NormalizedDomain(
        raw=trimmed,
        normalized=ascii_domain,
        has_non_ascii=has_non_ascii,
        is_punycode=is_punycode,
        is_valid=True,
    )


def is_exact_or_subdomain(candidate_domain: str, authoritative_domain: str) -> bool:
    """Return True iff candidate_domain equals authoritative_domain or is a dot-boundary subdomain.

    Never performs substring matching (e.g. 'notexample.invalid' does NOT match
    'example.invalid').
    """
    cand = normalize_domain(candidate_domain).normalized
    auth = normalize_domain(authoritative_domain).normalized
    if not cand or not auth:
        return False
    return cand == auth or cand.endswith("." + auth)


def _get_field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def lookup_organization_reference(
    claimed_organization: Optional[str],
    organization_reference_data: Optional[Sequence[Any]],
) -> OrgLookupResult:
    """Look up a claimed organization by trimmed casefold name.

    Handles unavailable sources, missing records, and conflicting records.
    """
    org_name = (claimed_organization or "").strip()
    if not org_name:
        return OrgLookupResult(
            status="unavailable",
            organization_name="",
            authoritative_domains=[],
            source_references=[],
            is_synthetic=False,
            reason="No claimed organization provided.",
        )

    if organization_reference_data is None:
        return OrgLookupResult(
            status="unavailable",
            organization_name=org_name,
            authoritative_domains=[],
            source_references=[],
            is_synthetic=False,
            reason="Organization reference data source is unavailable.",
        )

    target_key = org_name.casefold()
    matches: List[Tuple[Set[str], str, bool]] = []

    for record in organization_reference_data:
        rec_name = (_get_field(record, "organization_name") or "").strip()
        if rec_name.casefold() != target_key:
            continue
        raw_domains = _get_field(record, "authoritative_domains") or []
        norm_domains: Set[str] = set()
        for dom in raw_domains:
            nd = normalize_domain(dom)
            if nd.is_valid and nd.normalized:
                norm_domains.add(nd.normalized)
        src_ref = str(_get_field(record, "source_reference") or "ORG-REF")
        is_synth = bool(_get_field(record, "is_synthetic", False))
        if norm_domains:
            matches.append((norm_domains, src_ref, is_synth))

    if not matches:
        return OrgLookupResult(
            status="unavailable",
            organization_name=org_name,
            authoritative_domains=[],
            source_references=[],
            is_synthetic=False,
            reason=f"No authoritative reference record found for '{org_name}'.",
        )

    first_domains = matches[0][0]
    for dom_set, _, _ in matches[1:]:
        if dom_set != first_domains:
            return OrgLookupResult(
                status="conflict",
                organization_name=org_name,
                authoritative_domains=[],
                source_references=[m[1] for m in matches],
                is_synthetic=any(m[2] for m in matches),
                reason=f"Conflicting authoritative domain records found for '{org_name}'.",
            )

    return OrgLookupResult(
        status="found",
        organization_name=org_name,
        authoritative_domains=sorted(first_domains),
        source_references=[m[1] for m in matches],
        is_synthetic=any(m[2] for m in matches),
    )


def _levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two short strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _skeleton(domain: str) -> str:
    """Normalize common ASCII confusables (0->o, 1->l, rn->m, etc.) for typo checks."""
    return domain.translate(_CONFUSABLE_TRANS).replace("rn", "m").replace("vv", "w")


def detect_lookalike_domain(
    raw_or_norm_domain: str,
    reference_domains: Sequence[str],
) -> LookalikeResult:
    """Detect typographical, punycode/IDN homoglyph, and combo-squatting indicators."""
    nd = normalize_domain(raw_or_norm_domain)
    if not nd.is_valid or not nd.normalized:
        return LookalikeResult(
            is_lookalike=False,
            matched_reference_domain=None,
            indicators=[],
            similarity_score=0.0,
        )

    cand = nd.normalized
    indicators: List[str] = []

    # Check if candidate is already an exact or valid subdomain of any reference domain.
    for ref in reference_domains:
        if is_exact_or_subdomain(cand, ref):
            return LookalikeResult(
                is_lookalike=False,
                matched_reference_domain=ref,
                indicators=[],
                similarity_score=1.0,
            )

    if nd.is_punycode:
        indicators.append("punycode_xn_label")
    if nd.has_non_ascii:
        indicators.append("internationalized_non_ascii_characters")

    best_ref: Optional[str] = None
    best_score = 0.0
    cand_skel = _skeleton(cand)
    cand_sld = cand.split(".")[0]

    for raw_ref in reference_domains:
        ref_nd = normalize_domain(raw_ref)
        if not ref_nd.is_valid or not ref_nd.normalized:
            continue
        ref = ref_nd.normalized
        ratio = difflib.SequenceMatcher(None, cand, ref).ratio()
        edit_dist = _levenshtein_distance(cand, ref)
        ref_skel = _skeleton(ref)
        ref_sld = ref.split(".")[0]

        local_indicators: List[str] = []
        if ratio >= 0.80 or (0 < edit_dist <= 2):
            local_indicators.append("high_string_similarity_to_authoritative_domain")
        if cand_skel == ref_skel and cand != ref:
            local_indicators.append("homoglyph_or_digit_substitution")
        if (
            len(ref_sld) >= 4
            and ref_sld in cand_sld
            and cand_sld != ref_sld
            and "-" in cand_sld
        ):
            local_indicators.append("hyphenated_brand_combosquatting")

        if local_indicators and ratio >= best_score:
            best_score = ratio
            best_ref = ref
            for ind in local_indicators:
                if ind not in indicators:
                    indicators.append(ind)

    # Punycode alone is only flagged as lookalike if it's not an authoritative domain
    # (which we already checked above) or if similarity/IDN indicator is present.
    is_lookalike = bool(indicators) and (
        best_ref is not None or nd.is_punycode or nd.has_non_ascii
    )
    return LookalikeResult(
        is_lookalike=is_lookalike,
        matched_reference_domain=best_ref,
        indicators=indicators,
        similarity_score=round(best_score, 4),
    )
