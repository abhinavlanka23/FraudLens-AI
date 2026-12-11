# FraudLens AI v1.1 — Project Overview

FraudLens AI is an explainable multi-signal fraud and financial-threat triage prototype built for local demonstration (Demo Date: December 15, 2026).

## Design Principles

1. **Explainability over opaque scores**: No fabricated percentage risk scores (`risk_score = null`). Every decision traces back to concrete findings, evidence provenance, and deterministic policies.
2. **Authentic identity ≠ safe intent**: A valid organizational domain (`sender_intelligence`) or ham classification never suppresses `POL-001` (unverified beneficiary) or `POL-002` (OTP/secret disclosure).
3. **Conservative handling of missing data**: `UNKNOWN` is neither safe nor malicious; `PASS` never cancels `FAIL`; missing critical evidence triggers `REVIEW_REQUIRED`.
4. **Strict privacy & safety**: Local-only execution, no live URL fetching, no payment execution/blocking, no raw message/header persistence.
