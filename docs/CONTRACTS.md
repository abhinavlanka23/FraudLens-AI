# FraudLens AI — Frozen Contract v1.1 Reference

This document summarizes the authoritative **Contract v1.1** implemented in `backend/schemas.py` and `backend/validation.py`.

## 1. Frozen Enums

- `contract_version`: `"1.1"` (reject `"1.0"`)
- `module_name` (registry order): `message_intelligence`, `sender_intelligence`, `technical_intelligence`, `behavioural_intelligence`, `financial_intelligence`
- `ModuleResult.status`: `completed | partial | failed | unavailable`
- `Finding.status`: `PASS | FAIL | UNKNOWN | NOT_APPLICABLE`
- `severity`: `INFO | LOW | MEDIUM | HIGH | CRITICAL`
- `overall_outcome`: `LOW_RISK | REVIEW_REQUIRED | HIGH_RISK`
- `channel`: `sms | email | url | payment_request | mixed`
- `TriState`: `yes | no | unknown`
- `input_mode`: `user_submitted | imported_file | synthetic_demo | test_fixture`
- `evidence_type`: `observed | derived | user_provided | synthetic`
- `execution_mode`: `demo | test` (`production` reserved/disabled in MVP)

## 2. Exactly 15 Finding Codes & Ownership

| Finding Code | Producer Module | `FAIL` Severity | Policy / Role |
| --- | --- | --- | --- |
| `SECRET_DISCLOSURE_REQUEST` | `message_intelligence` | `CRITICAL` | `POL-002` |
| `MESSAGE_CLASSIFIED_SUSPICIOUS` | `message_intelligence` | `MEDIUM` | context |
| `ORG_DOMAIN_MISMATCH` | `sender_intelligence` | `HIGH` | `POL-003` |
| `ORG_REFERENCE_UNAVAILABLE` | `sender_intelligence` | `UNKNOWN` only (`INFO`) | `POL-003` unknown |
| `DISPLAY_NAME_DOMAIN_MISMATCH` | `sender_intelligence` | `MEDIUM` | context |
| `LOOKALIKE_DOMAIN` | `sender_intelligence` | `MEDIUM` | context |
| `SUSPICIOUS_URL_FEATURES` | `technical_intelligence` | `MEDIUM` | context |
| `AUTH_HEADERS_MISSING` | `technical_intelligence` | `UNKNOWN` only (`INFO`) | missing |
| `SPF_DKIM_DMARC_RESULT` | `technical_intelligence` | `MEDIUM` | context |
| `SUSPICIOUS_FORWARDING_RULE` | `behavioural_intelligence` | `HIGH` | `POL-005` |
| `ANOMALOUS_SESSION` | `behavioural_intelligence` | `HIGH` | `POL-005` |
| `NEW_BENEFICIARY` | `financial_intelligence` | `HIGH` | `POL-001` |
| `DUPLICATE_INVOICE` | `financial_intelligence` | `HIGH` | `POL-004` |
| `AMOUNT_ANOMALY` | `financial_intelligence` | `MEDIUM` | context |
| `INSUFFICIENT_HISTORY` | `financial_intelligence` | `UNKNOWN` only (`INFO`) | missing |

Non-`FAIL` findings (`PASS`, `UNKNOWN`, `NOT_APPLICABLE`) must use `severity = "INFO"`.

## 3. Validation Constraints

- Unknown keys rejected (`extra="forbid"`), except arbitrary JSON in `observed_value`, `expected_or_baseline`, and `model_metadata`.
- Nonempty identifiers; ISO 8601 timestamps with explicit offset normalized to UTC `Z`.
- Money: `amount_minor` non-negative `int` (no `float` or `bool`) paired with uppercase ISO 4217 `currency`.
- Limits: strings ≤ 64 KiB, arrays ≤ 1000 elements, request body ≤ 1 MiB.
- `attachments` must be `[]`.
- API errors: `{"error_code": "INVALID_INPUT" | "PAYLOAD_TOO_LARGE" | "INTERNAL_ERROR", "message": str, "field_errors": list[str]}`.
