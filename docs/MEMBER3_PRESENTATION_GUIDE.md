# Member 3 — 5-Minute Presentation & Judge Q&A Guide

## 5-Minute Presentation Script

1. **Overall Architecture (0:45)**:
   - FraudLens AI follows a single-process, local-first pipeline: React UI → FastAPI (`POST /api/v1/analyze`) → Strict v1.1 Validation → Local Context Loader → 5-Module Orchestrator → Mandatory Policy Engine → Deterministic Fusion Engine → `FusionReport`.
2. **How the Five Modules Communicate (1:00)**:
   - Every module (`message`, `sender`, `technical`, `behavioural`, `financial`) exposes `analyze(submission, context) -> ModuleResult` under Contract v1.1.
   - A centralized registry (`backend/registry.py`) invokes all five in deterministic order and validates every output against its assigned finding codes and severities.
3. **API & Schema Validation (0:45)**:
   - Rejects unknown fields, v1.0 payloads, floating-point money, naive timestamps, and oversized payloads (>1 MiB -> HTTP 413, invalid input -> HTTP 400 `ErrorResponse`).
   - Public `POST /api/v1/analyze` never accepts arbitrary `AnalysisContext`; the backend selects local context by `submission_id`.
4. **Policy Precedence & Evidence Fusion (1:00)**:
   - `POL-001`..`POL-005` are deterministic and can only raise risk. A reassuring domain match or `ham` ML prediction never overrides `POL-001` or `POL-002`.
   - Classification rule: `CRITICAL` FAIL or `>=2` distinct modules with `HIGH` FAIL → `HIGH_RISK`; policy trigger, `MEDIUM`/`HIGH` FAIL, or `key_missing` → `REVIEW_REQUIRED`; else `LOW_RISK`. No fabricated numeric risk score (`risk_score = null`).
5. **Failure Handling & Live Frontend Demo (1:00)**:
   - Module exceptions or timeouts are isolated into `failed` `ModuleResult`s without crashing the report.
   - Walk through `DEMO-01` (`HIGH_RISK`), `DEMO-02` (`REVIEW_REQUIRED`), `DEMO-04` (same-module two `HIGH`s = `REVIEW_REQUIRED`), and `DEMO-05` (`LOW_RISK` with missing optional headers).
6. **Project Limitations (0:30)**:
   - Local prototype with synthetic enterprise records; `LOW_RISK` means no significant evidence detected, never guaranteed safety.

---

## Concise Judge Q&A Guide

- **Q: Why is `risk_score` null instead of a 0–100% score?**
  - *A:* Uncalibrated weighted averages give a false sense of precision. FraudLens uses deterministic policy precedence (`POL-001`..`POL-005`) and severity rules so every triage decision is auditable.
- **Q: Why did `DEMO-04` (two HIGH findings) result in `REVIEW_REQUIRED` instead of `HIGH_RISK`?**
  - *A:* By Contract v1.1 Section B4, `HIGH_RISK` requires either a `CRITICAL` finding or `HIGH` `FAIL` findings from **at least two distinct modules**. In `DEMO-04`, both `HIGH` findings come from `behavioural_intelligence`.
- **Q: What happens if a module crashes or times out during the demo?**
  - *A:* The orchestrator isolates the failure within its bounded timeout, marks that module `failed` with an explanatory `missing_information` entry, preserves the other four modules, and conservatively sets `REVIEW_REQUIRED` if the failed module was critical.
- **Q: Can a user inject fake ERP or mailbox events in the API request?**
  - *A:* No. `backend/validation.py` explicitly rejects `analysis_context` on `POST /api/v1/analyze` with HTTP 400 `INVALID_INPUT`.
