"""Deterministic text normalization, tokenization, and secret disclosure detection.

Owned by Member 1 (`message_intelligence` pipeline).
Rules:
- Preserve original content separately; never mutate raw caller text.
- Deterministic Unicode NFKC normalization, casefolding, and token extraction.
- Distinguish explicit requests to disclose OTP/password/recovery secrets
  (`SECRET_DISCLOSURE_REQUEST`) from mere mentions or anti-fraud warnings.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
from html.parser import HTMLParser
import re
import unicodedata
from typing import Optional


# Common UTF-8/Latin-1 mojibake artifacts present in public SMS corpora (e.g., spam.csv)
_MOJIBAKE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("å£", "£"),
    ("â€™", "'"),
    ("â€œ", '"'),
    ("â€\x9d", '"'),
    ("â€“", "-"),
    ("â€”", "-"),
)

_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", re.IGNORECASE)
_CURRENCY_NUM_RE = re.compile(
    r"(?:[$£€₹]\s*\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s*(?:inr|rs|usd|gbp|eur)\b)",
    re.IGNORECASE,
)
_LONG_DIGIT_RE = re.compile(r"\b\d{4,}\b")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:'[a-z0-9]+)?")

# Clause splitter for separating protective warnings from actionable requests
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;,\n]+")

_PROTECTIVE_WARNING_RE = re.compile(
    r"\b(?:"
    r"(?:do\s+not|don'?t|never|please\s+do\s+not|kindly\s+do\s+not|"
    r"should\s+not|shouldn'?t|must\s+not|mustn'?t|can\s*not|can'?t|"
    r"(?:do\s+not|don'?t|doesn'?t|does\s+not)\s+(?:have|need)\s+to|"
    r"(?:need|ought)\s+not(?:\s+to)?|no\s+need\s+to|"
    r"(?:is|are|you'?re)\s+not\s+(?:required|supposed|expected)\s+to)\s+"
    r"(?:share|disclose|give|send|forward|tell|reveal|reply\s+with|provide|enter|submit)"
    r"|we\s+(?:will\s+)?never\s+ask\s+(?:you\s+)?(?:for|to\s+(?:share|provide|send))"
    r"|no\s+(?:one|representative|employee|staff|bank)\s+will\s+(?:ever\s+)?ask"
    r"|for\s+your\s+security\s+(?:do\s+not|never)"
    r")\b",
    re.IGNORECASE,
)

# Secret noun patterns mapped to canonical category tags
_SECRET_CATEGORIES: tuple[tuple[str, str], ...] = (
    (
        "otp",
        r"(?:o\.?\s*t\.?\s*p\.?|one[\s-]+time\s+(?:pass(?:word|code)|pin)|"
        r"verification\s+code|security\s+code|2fa\s+code|mfa\s+code|"
        r"auth(?:entication)?\s+code|sms\s+code)",
    ),
    (
        "password",
        r"(?:pass\s*word|pass\s*code|pass\s*phrase|login\s+credentials?|"
        r"account\s+credentials?)",
    ),
    (
        "pin",
        r"(?:atm\s+pin|upi\s+pin|m[\s-]?pin|t[\s-]?pin|debit\s+pin|card\s+pin|"
        r"(?<!\w)pin(?:\s+number|\s+code)?(?!\w))",
    ),
    (
        "card_secret",
        r"(?:c\.?\s*v\.?\s*v\.?|c\.?\s*v\.?\s*c\.?|card\s+security\s+code)",
    ),
    (
        "recovery_secret",
        r"(?:recovery\s+(?:code|key|phrase|token)|backup\s+code|"
        r"seed\s+phrase|secret\s+(?:key|phrase|token|code)|reset\s+code)",
    ),
)

_REQUEST_VERB_RE = (
    r"(?:reply(?:\s+back)?(?:\s+with)?|send(?:\s+(?:us|me|back))?|"
    r"share(?:\s+with\s+(?:us|me))?|provide|enter|submit|confirm|verify\s+with|"
    r"forward(?:\s+(?:us|me))?|tell(?:\s+(?:us|me))?|give(?:\s+(?:us|me))?|"
    r"type(?:\s+in)?|text(?:\s+back)?|sms(?:\s+back)?|email(?:\s+(?:us|me))?|"
    r"dm(?:\s+(?:us|me))?|read\s+out|disclose|reveal|post|pass\s+on)"
)

_REQUEST_INTERROGATIVE_RE = (
    r"(?:what\s+(?:is|'s)\s+(?:your|the)|could\s+you\s+(?:please\s+)?(?:share|send|reply|provide|tell|give|confirm)|"
    r"can\s+you\s+(?:please\s+)?(?:share|send|reply|provide|tell|give|confirm)|"
    r"need\s+(?:your|the)|require\s+(?:your|the)|asking\s+for\s+(?:your|the)|"
    r"requesting\s+(?:your|the))"
)

_COMPILED_SECRET_PATTERNS: list[tuple[str, re.Pattern[str], re.Pattern[str]]] = [
    (
        category,
        re.compile(
            rf"\b{_REQUEST_VERB_RE}\b(?:\s+\w+){{0,4}}\s+(?:the\s+|your\s+|a\s+)?{noun_pat}\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b{_REQUEST_INTERROGATIVE_RE}\s+(?:the\s+|your\s+)?{noun_pat}\b",
            re.IGNORECASE,
        ),
    )
    for category, noun_pat in _SECRET_CATEGORIES
]

# Also catch reverse order: "<secret> is required / please <verb>" or "your OTP please"
_COMPILED_REVERSE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        category,
        re.compile(
            rf"\b(?:your|the)\s+{noun_pat}\s+(?:please|now|immediately|asap|"
            rf"to\s+(?:complete|verify|unlock|avoid|proceed))\b",
            re.IGNORECASE,
        ),
    )
    for category, noun_pat in _SECRET_CATEGORIES
]


@dataclass(frozen=True)
class NormalizedText:
    """Container holding raw text separately from normalized text and tokens."""

    original_text: str
    normalized_text: str
    tokens: list[str]


@dataclass(frozen=True)
class SecretDisclosureDetection:
    """Result of explicit secret disclosure request detection (POL-002)."""

    detected: bool
    secret_types: list[str]
    matched_rules: list[str]
    reason: str


def _fix_mojibake(text: str) -> str:
    cleaned = text
    for bad, good in _MOJIBAKE_REPLACEMENTS:
        if bad in cleaned:
            cleaned = cleaned.replace(bad, good)
    return cleaned


def normalize_text(text: Optional[str]) -> str:
    """Deterministically normalize text without mutating caller data.

    Steps:
    1. Unicode NFKC normalization and mojibake repair.
    2. Lowercasing.
    3. Canonical placeholders for URLs, email addresses, currency amounts,
       long numeric strings, and standalone numbers.
    4. Whitespace collapsing.
    """
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", _fix_mojibake(str(text)))
    cleaned = cleaned.lower()
    cleaned = _URL_RE.sub(" __url__ ", cleaned)
    cleaned = _EMAIL_RE.sub(" __email__ ", cleaned)
    cleaned = _CURRENCY_NUM_RE.sub(" __curr__ ", cleaned)
    cleaned = _LONG_DIGIT_RE.sub(" __num_long__ ", cleaned)
    cleaned = _NUMBER_RE.sub(" __num__ ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def tokenize(
    text: Optional[str],
    *,
    ngram_range: tuple[int, int] = (1, 1),
    min_token_len: int = 1,
    already_normalized: bool = False,
) -> list[str]:
    """Deterministically tokenize text into unigrams and optional n-grams.

    Empty or punctuation-only text returns ``[]``.
    """
    if ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]:
        raise ValueError(f"Invalid ngram_range={ngram_range!r}.")
    if min_token_len < 1:
        raise ValueError(f"min_token_len must be >= 1, got {min_token_len}.")

    norm = str(text) if already_normalized and text is not None else normalize_text(text)
    if not norm:
        return []

    raw_tokens = _TOKEN_RE.findall(norm)
    unigrams = [tok for tok in raw_tokens if len(tok) >= min_token_len]
    if not unigrams:
        return []

    if ngram_range == (1, 1):
        return unigrams

    tokens: list[str] = []
    min_n, max_n = ngram_range
    n_uni = len(unigrams)
    for n in range(min_n, max_n + 1):
        if n == 1:
            tokens.extend(unigrams)
        elif n <= n_uni:
            for idx in range(n_uni - n + 1):
                tokens.append(" ".join(unigrams[idx : idx + n]))
    return tokens


def preprocess_text(
    text: Optional[str],
    *,
    ngram_range: tuple[int, int] = (1, 1),
    min_token_len: int = 1,
) -> NormalizedText:
    """Normalize and tokenize text while preserving the original string separately."""
    original = "" if text is None else str(text)
    normalized = normalize_text(original)
    tokens = tokenize(
        normalized,
        ngram_range=ngram_range,
        min_token_len=min_token_len,
        already_normalized=True,
    )
    return NormalizedText(
        original_text=original,
        normalized_text=normalized,
        tokens=tokens,
    )


def detect_secret_disclosure_request(
    subject: Optional[str], body: Optional[str]
) -> SecretDisclosureDetection:
    """Detect an explicit request to disclose OTP, password, PIN, or recovery secret.

    Contract v1.1 (Section B4 / POL-002):
    Triggers ONLY on an actionable request to disclose a secret, NOT on a mere
    mention (e.g., 'Your OTP is 123456. Do not share it with anyone.').
    """
    combined = " ".join(part.strip() for part in (subject, body) if part and part.strip())
    if not combined:
        return SecretDisclosureDetection(
            detected=False,
            secret_types=[],
            matched_rules=[],
            reason="No text content supplied.",
        )

    cleaned = unicodedata.normalize("NFKC", _fix_mojibake(combined))
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]

    detected_types: list[str] = []
    matched_rules: list[str] = []

    for clause in clauses:
        # Skip clauses that explicitly warn the user NOT to share secrets.
        if _PROTECTIVE_WARNING_RE.search(clause):
            continue

        for category, verb_pat, interrogative_pat in _COMPILED_SECRET_PATTERNS:
            if verb_pat.search(clause):
                if category not in detected_types:
                    detected_types.append(category)
                rule_id = f"request_verb:{category}"
                if rule_id not in matched_rules:
                    matched_rules.append(rule_id)
            if interrogative_pat.search(clause):
                if category not in detected_types:
                    detected_types.append(category)
                rule_id = f"interrogative:{category}"
                if rule_id not in matched_rules:
                    matched_rules.append(rule_id)

        for category, rev_pat in _COMPILED_REVERSE_PATTERNS:
            if rev_pat.search(clause):
                if category not in detected_types:
                    detected_types.append(category)
                rule_id = f"urgent_secret_request:{category}"
                if rule_id not in matched_rules:
                    matched_rules.append(rule_id)

    if detected_types:
        return SecretDisclosureDetection(
            detected=True,
            secret_types=detected_types,
            matched_rules=matched_rules,
            reason=(
                "Explicit request to disclose sensitive credential/secret detected "
                f"({', '.join(detected_types)})."
            ),
        )

    return SecretDisclosureDetection(
        detected=False,
        secret_types=[],
        matched_rules=[],
        reason="No explicit secret disclosure request detected.",
    )


# ---------------------------------------------------------------------------
# Phase 3: Transformer-Safe HTML Extraction & Unicode Normalization
# ---------------------------------------------------------------------------

_IGNORED_HTML_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "head"})
_BLOCK_HTML_TAGS = frozenset({
    "p", "div", "br", "hr", "li", "ul", "ol", "tr", "td", "th",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "section",
    "article", "header", "footer", "pre", "table",
})
_HTML_LIKELY_RE = re.compile(r"<[a-zA-Z!/][^>]*>|&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060\u00ad]")
_UNUSUAL_WS_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_INLINE_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class _HtmlVisibleTextExtractor(HTMLParser):
    """Lightweight, safe HTML-to-text extractor using Python stdlib HTMLParser.

    - Never executes embedded HTML/JavaScript or fetches remote resources.
    - Strips <script>, <style>, <noscript>, <template>, <svg>, <head>.
    - Preserves block/paragraph boundaries and separates adjacent elements.
    - Gracefully handles malformed HTML without raising.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._ignore_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _IGNORED_HTML_TAGS:
            self._ignore_depth += 1
        elif self._ignore_depth == 0:
            if t in _BLOCK_HTML_TAGS:
                self._chunks.append("\n")
            else:
                self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _IGNORED_HTML_TAGS:
            if self._ignore_depth > 0:
                self._ignore_depth -= 1
        elif self._ignore_depth == 0:
            if t in _BLOCK_HTML_TAGS:
                self._chunks.append("\n")
            else:
                self._chunks.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if self._ignore_depth == 0 and t in _BLOCK_HTML_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth == 0 and data:
            self._chunks.append(data)

    def handle_comment(self, data: str) -> None:
        return

    def get_text(self) -> str:
        return "".join(self._chunks)


def extract_visible_text_from_html(text: Optional[str]) -> str:
    """Extract visible text from HTML while preserving paragraph/sentence boundaries.

    Plain-text messages without HTML tags or entities pass through cleanly.
    """
    if not text:
        return ""
    raw = str(text)
    if not _HTML_LIKELY_RE.search(raw):
        return raw

    parser = _HtmlVisibleTextExtractor()
    try:
        parser.feed(raw)
        parser.close()
        extracted = parser.get_text()
    except Exception:
        extracted = re.sub(r"<[^>]+>", " ", raw)

    # Decode any remaining nested entities safely
    extracted = html.unescape(extracted)
    return extracted


def normalize_for_transformer(text: Optional[str]) -> str:
    """Dedicated transformer-safe Unicode & HTML normalization pipeline.

    Preserves negation ('not', 'never', 'don't', 'unless', 'but'), punctuation,
    casing, sentence boundaries, and financial terminology. Does NOT remove
    stopwords, stem, lemmatize, or replace URLs/numbers with placeholders.
    """
    if not text:
        return ""
    cleaned = extract_visible_text_from_html(text)
    cleaned = _fix_mojibake(cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _UNUSUAL_WS_RE.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    # Normalize line endings and collapse excessive spaces while keeping paragraph breaks
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _INLINE_WS_RE.sub(" ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))
    cleaned = _MULTI_NEWLINE_RE.sub("\n", cleaned)
    return cleaned.strip()


def split_sentences_preserve_context(text: str) -> list[str]:
    """Split normalized text into sentences without breaking mid-clause."""
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_BOUNDARY_RE.split(text) if p.strip()]
    return parts
