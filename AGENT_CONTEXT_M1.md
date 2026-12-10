# AGENT_CONTEXT_M1.md — Member 1 (ML & Financial Intelligence Lead)

This file defines the strict architectural, contract, and ownership rules for **Member 1** in **FraudLens AI (Contract v1.1)**, derived from `docs/FraudLens_AI_v1.1_Member_1.pdf`.

---

## 1. Strict Ownership Boundaries

**Build ONLY Member 1 deliverables:**
- `ml_engine/` modules:
  - `ml_engine/__init__.py`
  - `ml_engine/schemas_m1.py` (standalone Contract v1.1 mirror schemas)
  - `ml_engine/preprocessing.py`
  - `ml_engine/vectorizer.py`
  - `ml_engine/naive_bayes.py`
  - `ml_engine/logistic_regression.py` (optional second from-scratch baseline)
  - `ml_engine/message_analyzer.py` (owns `message_intelligence`)
  - `ml_engine/transaction_anomaly.py` (internal helper: beneficiary verification, duplicate invoice check, median/MAD amount & frequency anomaly baselines)
  - `ml_engine/financial_analyzer.py` (owns `financial_intelligence`)
  - `ml_engine/evaluation.py`
- `data/README.md` (dataset documentation)
- `data/fixtures/01_otp.json` through `05_benign.json` (shared Contract v1.1 demo fixtures)
- Member 1 unit tests in `tests/` (e.g., `tests/unit/`)

**DO NOT build or modify other members' modules:**
- **Member 2 (`threat_intelligence/`)**: Do NOT implement `sender_intelligence`, `technical_intelligence`, `behavioural_intelligence`, domain/URL/header/mailbox/session analyzers.
- **Member 3 (`backend/`, `frontend/`)**: Do NOT implement `backend/schemas.py`, validation, orchestration, fusion, policy engine, API endpoints, or frontend UI.

---

## 2. Contract v1.1 Compliance

- **Module Adapter Signature:**
  Both owned adapters MUST expose:
  `analyze(submission: Submission, context: AnalysisContext) -> ModuleResult`
- **Contract Version:** Always `"1.1"`. Reject v1.0 requests; no silent conversion.
- **Owned `module_name` values:**
  - `message_intelligence` (`ml_engine/message_analyzer.py`)
  - `financial_intelligence` (`ml_engine/financial_analyzer.py`)
- **`ModuleResult` Semantics:**
  - `status`: `"completed" | "partial" | "failed" | "unavailable"`
  - `completed` = all applicable checks executed (`non-applicable` checks do not cause `partial`).
  - A module with no applicable checks returns `completed` with empty `findings`.
  - `failed` / `unavailable` MUST include explanatory strings in `missing_information` (`list[str]`) and NO invented findings.
  - `missing_information` is ALWAYS `list[str]` (never `null` or dict).
  - IDs (`finding_id`, `evidence_id`) must be unique across the report; prefix with module-specific prefix (e.g., `MSG-001`, `FIN-001`, `MSG-EVD-001`, `FIN-EVD-001`).
  - `model_metadata`: `null` or dict; for classifier use `{"predicted_class": "ham"|"spam", "class_scores": {"ham": float, "spam": float}, "model_version": str}`.
  - Never call model output `"fraud probability"` unless probability calibration is measured and documented. Confidence is NOT fraud probability.
- **Data Contract Constraints:**
  - Timestamps: ISO 8601 with explicit offset, normalized to UTC.
  - Money: integer minor units (`amount_minor >= 0`) + ISO 4217 `currency` together; NEVER floats for money.
  - Missing history (`None`) vs supplied empty history (`[]`): `None` means absent source (`UNKNOWN` / `INSUFFICIENT_HISTORY`), whereas `[]` means supplied empty source.
  - Future events (`occurred_at > submitted_at`) MUST be excluded.
  - Never store raw messages or raw headers by default; never follow URLs or make network calls.

---

## 3. Allowed Finding Codes (Member 1 Only)

Member 1 may ONLY emit these **6** finding codes (out of the 15 contract codes):

| Code | Module | Fixed `FAIL` Severity | Policy / Role | Notes |
| --- | --- | --- | --- | --- |
| `SECRET_DISCLOSURE_REQUEST` | `message_intelligence` | `CRITICAL` | `POL-002` | Request to disclose OTP/password/recovery secret (NOT mere mention). |
| `MESSAGE_CLASSIFIED_SUSPICIOUS` | `message_intelligence` | `MEDIUM` | context | Classifier/heuristic suspicious message signal. |
| `NEW_BENEFICIARY` | `financial_intelligence` | `HIGH` | `POL-001` | Unverified new/changed beneficiary per Section D1. |
| `DUPLICATE_INVOICE` | `financial_intelligence` | `HIGH` | `POL-004` | Duplicate `(vendor_id, invoice_id.strip().upper(), currency, amount_minor)` against prior REQUESTED/APPROVED/PAID records. |
| `AMOUNT_ANOMALY` | `financial_intelligence` | `MEDIUM` | context | Vendor-relative median/MAD amount check (`robust_z > 3.5`), or frequency check with `observed_value.metric = "frequency"`. |
| `INSUFFICIENT_HISTORY` | `financial_intelligence` | `INFO` (`UNKNOWN` only) | missing | Missing history/baseline; `UNKNOWN` status only. |

**Severity & Status Rules:**
- Fixed severities above apply ONLY when `Finding.status == "FAIL"`.
- For `PASS`, `UNKNOWN`, or `NOT_APPLICABLE`, `severity` MUST be `"INFO"`.
- `INSUFFICIENT_HISTORY` MUST use `status == "UNKNOWN"` and `severity == "INFO"` only.
- `UNKNOWN` never counts as `FAIL`. `PASS` never cancels `FAIL`.
- Keep message classification and transaction anomaly detection as separate module findings; fusion is owned by Member 3.

---

## 4. ML & Statistical Standards

- **From-Scratch Implementations:** No black-box sklearn classifiers for core Naive Bayes / Vectorizer.
- **Train-Only Fitting:** Fit vocabulary, IDF weights, and any learned parameters ONLY on training data. Apply frozen transform to validation/test data.
- **Leakage Prevention:** Stratified seeded splits (`train`/`val`/`test`) with near-duplicate leakage prevention across splits.
- **Evaluation:** Report class distribution, confusion matrix, precision, recall, F1, PR-AUC (when appropriate), and at least 5 false-positive / false-negative error analysis examples (measured results only, never fabricated).
- **Prohibited Assumptions:**
  - SMS spam labels are NOT fraud, sender, or enterprise BEC labels. Never train sender legitimacy from message labels.
  - Do not treat a large amount as inherently fraudulent; compare against the same vendor's historical `PAID` distribution (`>= 5` distinct payments) and do not claim an anomaly is fraud.
