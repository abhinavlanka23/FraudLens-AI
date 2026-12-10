"""Safe, local URL parsing and suspicious feature extraction.

Never fetches, opens, navigates to, or executes user-supplied URLs.
Handles malformed, empty, and oversized URLs gracefully.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlsplit

from threat_intelligence.domain_analyzer import normalize_domain

MAX_URL_LENGTH = 4096
_DANGEROUS_SCHEMES = frozenset({"javascript", "data", "vbscript", "file"})
_STANDARD_PORTS = frozenset({80, 443})
_REDIRECT_PARAM_NAMES = frozenset(
    {"redirect", "redirect_uri", "redirect_url", "next", "url", "target", "dest", "return"}
)
_IP_IN_PATH_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


@dataclass
class UrlAnalysisResult:
    """Result of analyzing a single URL locally."""

    raw_url: str
    is_valid: bool
    is_suspicious: bool
    scheme: Optional[str] = None
    hostname: Optional[str] = None
    normalized_host: Optional[str] = None
    features: List[str] = field(default_factory=list)
    redirect_targets: List[str] = field(default_factory=list)
    error: Optional[str] = None


def _is_ip_literal(host: str) -> bool:
    """Return True if host is an IPv4 or IPv6 literal."""
    cleaned = host.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def analyze_url(
    raw_url: Optional[str],
    redirect_evidence: Optional[Sequence[str]] = None,
) -> UrlAnalysisResult:
    """Parse a URL locally and extract suspicious syntax/structural features."""
    if raw_url is None or not isinstance(raw_url, str):
        return UrlAnalysisResult(
            raw_url="",
            is_valid=False,
            is_suspicious=False,
            error="URL is missing or not a string.",
        )

    trimmed = raw_url.strip()
    if not trimmed:
        return UrlAnalysisResult(
            raw_url="",
            is_valid=False,
            is_suspicious=False,
            error="URL is empty.",
        )

    if len(trimmed) > MAX_URL_LENGTH:
        return UrlAnalysisResult(
            raw_url=trimmed[:64] + "...",
            is_valid=False,
            is_suspicious=True,
            features=["oversized_url"],
            error=f"URL exceeds maximum length of {MAX_URL_LENGTH} characters.",
        )

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in trimmed):
        return UrlAnalysisResult(
            raw_url=trimmed[:128],
            is_valid=False,
            is_suspicious=True,
            features=["control_characters_in_url"],
            error="URL contains control characters.",
        )

    candidate = trimmed
    if "://" not in candidate and not candidate.lower().startswith(
        tuple(f"{s}:" for s in _DANGEROUS_SCHEMES)
    ):
        candidate = "http://" + candidate

    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        return UrlAnalysisResult(
            raw_url=trimmed[:128],
            is_valid=False,
            is_suspicious=True,
            features=["malformed_url_syntax"],
            error=f"URL parsing failed: {exc}",
        )

    scheme = (parts.scheme or "").lower()
    features: List[str] = []

    if scheme in _DANGEROUS_SCHEMES:
        features.append(f"dangerous_scheme:{scheme}")
        return UrlAnalysisResult(
            raw_url=trimmed,
            is_valid=True,
            is_suspicious=True,
            scheme=scheme,
            features=features,
        )

    if scheme not in ("http", "https"):
        features.append(f"non_http_scheme:{scheme or 'none'}")

    netloc = parts.netloc
    if not netloc:
        return UrlAnalysisResult(
            raw_url=trimmed[:128],
            is_valid=False,
            is_suspicious=True,
            scheme=scheme,
            features=features + ["missing_host"],
            error="URL has no network location / host.",
        )

    # Embedded userinfo detection (e.g. https://trusted.com@evil.invalid/login)
    if "@" in netloc or parts.username is not None or parts.password is not None:
        features.append("embedded_userinfo_in_url")

    # Port validation
    try:
        port = parts.port
        if port is not None and port not in _STANDARD_PORTS:
            features.append(f"non_standard_port:{port}")
    except ValueError:
        features.append("invalid_port_syntax")

    hostname = parts.hostname
    if not hostname:
        return UrlAnalysisResult(
            raw_url=trimmed[:128],
            is_valid=False,
            is_suspicious=True,
            scheme=scheme,
            features=features + ["missing_hostname"],
            error="Hostname could not be extracted.",
        )

    is_ip = _is_ip_literal(hostname)
    norm_host: Optional[str] = hostname.lower()
    if is_ip:
        features.append("ip_literal_host")
    else:
        nd = normalize_domain(hostname)
        if nd.has_non_ascii:
            features.append("unicode_non_ascii_domain")
        if nd.is_punycode:
            features.append("punycode_idn_domain")
        if not nd.is_valid:
            features.append("malformed_hostname")
        else:
            norm_host = nd.normalized
            labels = (norm_host or "").split(".")
            if len(labels) >= 4:
                features.append("excessive_subdomains")

    # Misleading syntax indicators
    if "%" in netloc:
        features.append("percent_encoded_netloc")
    if "@" in parts.path or "@" in parts.query:
        features.append("at_symbol_in_path_or_query")
    if "//" in parts.path:
        features.append("double_slash_in_path")
    if _IP_IN_PATH_RE.search(unquote(parts.path or "")):
        features.append("ip_address_in_path")

    # Safe redirect evidence from query parameters or explicitly supplied redirect chain
    redirect_targets: List[str] = []
    if parts.query:
        qs = parse_qs(parts.query, keep_blank_values=False)
        for key, vals in qs.items():
            if key.lower() in _REDIRECT_PARAM_NAMES:
                for val in vals:
                    if "://" in val or val.startswith("//"):
                        redirect_targets.append(val)
                        features.append("open_redirect_query_parameter")

    if redirect_evidence:
        for hop in redirect_evidence:
            if isinstance(hop, str) and hop.strip():
                redirect_targets.append(hop.strip())
                hop_parts = urlsplit(hop.strip())
                if hop_parts.hostname and norm_host:
                    hop_nd = normalize_domain(hop_parts.hostname)
                    if hop_nd.normalized and hop_nd.normalized != norm_host:
                        features.append("cross_domain_redirect_evidence")

    # Deduplicate features preserving order
    unique_features = list(dict.fromkeys(features))
    return UrlAnalysisResult(
        raw_url=trimmed,
        is_valid=True,
        is_suspicious=bool(unique_features),
        scheme=scheme,
        hostname=hostname,
        normalized_host=norm_host,
        features=unique_features,
        redirect_targets=list(dict.fromkeys(redirect_targets)),
    )


def analyze_urls(urls: Optional[Sequence[str]]) -> List[UrlAnalysisResult]:
    """Analyze a sequence of URLs locally."""
    if not urls:
        return []
    return [analyze_url(u) for u in urls]
