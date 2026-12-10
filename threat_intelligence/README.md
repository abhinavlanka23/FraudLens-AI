# FraudLens AI v1.1 — Member 2: Threat Intelligence

**Owner:** Member 2 (Sender & Technical Threat Intelligence Lead)  
**Contract Version:** `1.1`  
**Modules Owned:** `sender_intelligence`, `technical_intelligence`, `behavioural_intelligence`

---

## 1. Module Purpose

Member 2 provides deterministic, explainable, offline threat-intelligence analysis for FraudLens AI. It evaluates:

1. **Sender Identity & Domain Alignment (`sender_intelligence`)**: Validates sender email addresses, normalizes domains (IDNA, casefold, trailing-dot removal), compares against authoritative organization reference records, detects display-name/domain mismatches, and flags lookalike/typographical domains.
2. **Technical Signals (`technical_intelligence`)**: Parses URLs locally without network access (detecting IP literals, embedded userinfo, punycode, non-standard ports, and redirect parameters) and parses supplied raw email headers (`Authentication-Results` for SPF/DKIM/DMARC) without fabricating missing results or trusting unverified `pass` claims.
3. **Behavioural Signals (`behavioural_intelligence`)**: Correlates explicitly supplied mailbox forwarding rules and session login events against the sender (`actor_id == sender_id`) within a configurable lookback window (default 48 hours inclusive before `submitted_at`), excluding future events and requiring financial request context for `POL-005` `FAIL` findings.

Member 2 **does not** calculate final risk scores, final risk classifications (`LOW_RISK` / `REVIEW_REQUIRED` / `HIGH_RISK`), or policy triggers (`POL-001..005`). Those belong to Member 3.

---

## 2. Architecture & Folder Structure

```text
FraudLens/
├── data/
│   ├── fixtures/
│   │   ├── 04_mailbox_session.json     # Shared Contract v1.1 Fixture 04
│   │   ├── 05_benign.json              # Shared Contract v1.1 Fixture 05
│   │   └── m2_demo_scenarios.json      # Additional Member 2 demo scenarios
│   └── reference/
│       ├── README.md                   # Synthetic reference data disclosure
│       └── organizations.json          # Synthetic OrganizationReference records
├── docs/
│   └── MEMBER2_PRESENTATION_GUIDE.md   # 5-minute student presentation guide
├── tests/
│   ├── contract/
│   │   └── test_member2_contract.py    # Contract v1.1 & shared fixture tests
│   └── unit/
│       ├── test_sender_and_domain.py
│       ├── test_technical_intelligence.py
│       └── test_behavioural_intelligence.py
├── threat_intelligence/
│   ├── __init__.py
│   ├── contracts_compat.py             # Temporary Contract v1.1 compatibility layer
│   ├── domain_analyzer.py              # IDNA normalization, org lookup, lookalikes
│   ├── sender_analyzer.py              # Public adapter: sender_intelligence
│   ├── url_analyzer.py                 # Safe local URL parsing & feature extraction
│   ├── email_header_parser.py          # Raw header & Authentication-Results parser
│   ├── technical_analyzer.py           # Public adapter: technical_intelligence
│   ├── mailbox_event_analyzer.py       # Mailbox forwarding/hiding rule analyzer
│   ├── session_analyzer.py             # Session login/device/IP analyzer
│   ├── behavioural_analyzer.py         # Public adapter: behavioural_intelligence
│   └── demo_runner.py                  # Standalone CLI demonstration runner
├── requirements.txt
└── threat_intelligence/README.md       # This file
```

---

## 3. Explanation of Analyzers

| File | Role | Key Behaviour |
|---|---|---|
| `domain_analyzer.py` | Domain helper | IDNA + lowercase + trailing-dot normalization; exact or dot-boundary subdomain matching (never substring); trimmed-casefold org lookup; conflicting reference detection -> `UNKNOWN`; edit-distance / homoglyph / punycode lookalike detection. |
| `sender_analyzer.py` | `sender_intelligence` adapter | Parses/validates sender email; checks display-name embedded domains (`DISPLAY_NAME_DOMAIN_MISMATCH`); checks claimed org (`ORG_DOMAIN_MISMATCH` / `ORG_REFERENCE_UNAVAILABLE`); checks lookalikes (`LOOKALIKE_DOMAIN`). |
| `url_analyzer.py` | URL helper | Local `urlsplit` + `ipaddress` parsing (zero network calls); detects IP literals, userinfo (`user@host`), punycode/Unicode, non-standard ports, open-redirect query params, malformed/oversized URLs. |
| `email_header_parser.py` | Header helper | Parses `raw_headers` with `email.parser`; emits `AUTH_HEADERS_MISSING` + 3x `SPF_DKIM_DMARC_RESULT` (`UNKNOWN`) when absent; downgrades untrusted `pass` claims to `UNKNOWN` when verifier provenance is unavailable. |
| `technical_analyzer.py` | `technical_intelligence` adapter | Combines `url_analyzer` (`SUSPICIOUS_URL_FEATURES`) and `email_header_parser` (`AUTH_HEADERS_MISSING`, `SPF_DKIM_DMARC_RESULT`). |
| `mailbox_event_analyzer.py` | Mailbox helper | Filters `FORWARDING_RULE_CREATED` / `MODIFIED` by `actor_id == sender_id` within `[submitted_at - 48h, submitted_at]`; flags external forwarding + `DELETE`/hidden/financial condition when financial context exists. Ignores deletion alone and future events. |
| `session_analyzer.py` | Session helper | Filters `LOGIN_SUCCESS` by `actor_id == sender_id` within window; flags `device_known == "no"` when linked to financial request; treats unfamiliar IP without baseline as `UNKNOWN`. |
| `behavioural_analyzer.py` | `behavioural_intelligence` adapter | Combines mailbox (`SUSPICIOUS_FORWARDING_RULE`) and session (`ANOMALOUS_SESSION`) assessments; distinguishes `None` (unavailable) from `[]` (empty). |

---

## 4. Installation & Execution

### Prerequisites
- Python **3.9+** (uses Python standard library only; no external packages or API keys required).

### Install (optional test runner)
```bash
pip install -r requirements.txt
```

### Run Unit & Contract Tests
Using standard library `unittest`:
```bash
python3 -m unittest discover -s tests -v
```
Or using `pytest` (if installed):
```bash
pytest -v
```

### Run Standalone Demonstration
Readable output for all synthetic demo scenarios:
```bash
python3 -m threat_intelligence.demo_runner
```
Complete Contract v1.1 JSON output:
```bash
python3 -m threat_intelligence.demo_runner --json
```
Single scenario (e.g., Shared Fixture 04):
```bash
python3 -m threat_intelligence.demo_runner --scenario 04_mailbox_session
```

---

## 5. Example Input & Output

Running `python3 -m threat_intelligence.demo_runner --json --scenario 04_mailbox_session` produces Contract v1.1 `ModuleResult` JSON for all three Member 2 modules, including:
- `sender_intelligence`: `ORG_DOMAIN_MISMATCH` (`PASS`, `INFO`) — *"Domain alignment check passed..."*
- `technical_intelligence`: `AUTH_HEADERS_MISSING` (`UNKNOWN`, `INFO`) + 3x `SPF_DKIM_DMARC_RESULT` (`UNKNOWN`, `INFO`)
- `behavioural_intelligence`: `SUSPICIOUS_FORWARDING_RULE` (`FAIL`, `HIGH`) + `ANOMALOUS_SESSION` (`FAIL`, `HIGH`)

---

## 6. Integration Instructions for Member 3

All three adapters expose the exact Contract v1.1 signature:
```python
from threat_intelligence import sender_analyzer, technical_analyzer, behavioural_analyzer

sender_result = sender_analyzer.analyze(submission, analysis_context)
technical_result = technical_analyzer.analyze(submission, analysis_context)
behavioural_result = behavioural_analyzer.analyze(submission, analysis_context)
```
- Adapters accept `backend/schemas.py` Pydantic/dataclass objects, `contracts_compat` dataclasses, or plain `dict` objects, and return `ModuleResult` (call `.to_dict()` for JSON serialization).
- **Temporary Compatibility Layer**: Because `backend/schemas.py` does not yet exist in this repository, `threat_intelligence/contracts_compat.py` provides an isolated Contract v1.1 schema layer. Once Member 3 commits `backend/schemas.py`, Member 3 can either pass Pydantic models directly into `analyze(...)` or update `contracts_compat.py` to re-export `backend.schemas`.

---

## 7. Detection Limitations & Synthetic Data Disclosure

- **Email Authentication Provenance**: Contract v1.1 `Submission.content.raw_headers` is a raw string without a trusted verifier provenance field. Consequently, `email_header_parser.py` conservatively treats supplied `pass` claims as `UNKNOWN` rather than `PASS`.
- **No Live External Lookups**: No live DNS, WHOIS, reputation APIs, Gmail/IMAP, or URL fetching are performed.
- **Behavioural Correlation**: Correlation within the 48-hour window is an indicator, not proof of account compromise. Unfamiliar IP addresses without an established IP baseline remain `UNKNOWN`.
- **Synthetic Data**: All reference records in `data/reference/` and fixtures in `data/fixtures/` are 100% synthetic (`.invalid` TLD, `source_type = "SYNTHETIC_DEMO"`).
