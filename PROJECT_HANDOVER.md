# FraudLens AI v1.1 — Project Handover & Technical Reference

**Target Demonstration Date:** December 15, 2026  
**Contract Version:** `1.1` (Authoritative)  
**Repository:** `https://github.com/abhinavlanka23/FraudLens-AI`

---

## 1. Complete Folder Structure & File Purpose

```text
FraudLens-AI/
├── README.md                              # Root setup, startup, test, and demo guide
├── PROJECT_HANDOVER.md                    # This comprehensive team handover document
├── AGENT_CONTEXT_M1.md                    # Member 1 contract & ownership context
├── requirements.txt                       # Backend & test Python dependencies
├── .env.example                           # Optional local environment configuration template
├── .gitignore                             # Ignores __pycache__, .venv/, frontend/node_modules/, dist/, .env
│
├── backend/                               # Member 3: Contract authority, orchestration, fusion & API
│   ├── __init__.py                        # Backend package marker
│   ├── schemas.py                         # Frozen v1.1 Pydantic schemas, enums, limits, 15 finding-code specs
│   ├── validation.py                      # 1 MiB body limit, UTF-8 JSON parsing, Submission/ModuleResult validation
│   ├── registry.py                        # Deterministic 5-module registry mapping to M1 & M2 adapters
│   ├── context_loader.py                  # Selects local AnalysisContext by submission_id; excludes future events
│   ├── orchestrator.py                    # Bounded-timeout ThreadPoolExecutor execution & failure isolation
│   ├── policy_engine.py                   # Deterministic mandatory policies POL-001 through POL-005
│   ├── fusion.py                          # key_missing logic, deterministic risk classification & FusionReport builder
│   ├── api.py                             # FastAPI app (/api/v1/analyze, /api/v1/health, /api/v1/demos)
│   └── stubs.py                           # Test-only contract-compliant stubs (never used in runtime)
│
├── ml_engine/                             # Member 1: Message & Financial Intelligence
│   ├── __init__.py
│   ├── schemas_m1.py                      # Standalone v1.1 dataclass schemas + duck-typed coercion helpers
│   ├── preprocessing.py                   # Deterministic text normalization, tokenization, secret-disclosure detector
│   ├── vectorizer.py                      # From-scratch count/TF-IDF TextVectorizer (train-only fit)
│   ├── naive_bayes.py                     # From-scratch MultinomialNaiveBayes (Laplace smoothing, log-space)
│   ├── message_analyzer.py                # message_intelligence adapter (analyze(submission, context))
│   ├── transaction_anomaly.py             # Beneficiary verification (D1), duplicate invoice, median/MAD & frequency
│   ├── financial_analyzer.py              # financial_intelligence adapter (analyze(submission, context))
│   └── evaluation.py                      # Deduplicated stratified split, PR-AUC, metrics, error analysis
│
├── threat_intelligence/                   # Member 2: Sender, Technical & Behavioural Intelligence
│   ├── __init__.py
│   ├── README.md                          # Member 2 module documentation
│   ├── contracts_compat.py                # Standalone v1.1 dataclass schemas + duck-typed coercion helpers
│   ├── domain_analyzer.py                 # IDNA/lowercase/trailing-dot normalization, org lookup, lookalikes
│   ├── sender_analyzer.py                 # sender_intelligence adapter (email parsing, display-name & org checks)
│   ├── url_analyzer.py                    # Local URL parsing (IP-literal, userinfo, punycode, suspicious syntax)
│   ├── email_header_parser.py             # Authentication-Results / SPF / DKIM / DMARC parser (no fabrication)
│   ├── technical_analyzer.py              # technical_intelligence adapter combining URL & header analysis
│   ├── mailbox_event_analyzer.py          # Forwarding+delete/hidden/condition rules within lookback window
│   ├── session_analyzer.py                # Unfamiliar device/IP session analysis within lookback window
│   ├── behavioural_analyzer.py            # behavioural_intelligence adapter combining mailbox & session analysis
│   └── demo_runner.py                     # Member 2 standalone CLI demo runner
│
├── frontend/                              # Member 3: React + Vite Explainable Triage Dashboard
│   ├── package.json                       # React 19 + Vite 6 dependencies and build scripts
│   ├── vite.config.js                     # Vite dev server (5173) with /api proxy to 127.0.0.1:8000
│   ├── index.html
│   └── src/
│       ├── main.jsx                       # React root mount
│       ├── App.jsx                        # Top-level state, health check, demo selector, submission flow
│       ├── styles.css                     # Responsive desktop/mobile styling and semantic risk treatments
│       ├── utils/
│       │   ├── api.js                     # Fetch API wrapper for /health, /demos, /analyze
│       │   └── currency.js                # Exact string-to-integer minor-unit currency conversion
│       └── components/
│           ├── SubmissionForm.jsx         # 5-channel form with progressive disclosure & client validation
│           └── ThreatReport.jsx           # Risk banner, policies, rationale, 5 modules, evidence provenance
│
├── data/
│   ├── README.md                          # Dataset source, license, preprocessing, limitations (Member 1)
│   ├── raw/spam.csv                       # SMS Spam Collection dataset
│   ├── processed/nb_spam_model_v1.json    # Frozen Multinomial Naive Bayes artifact (nb-spam-v1.0)
│   ├── reference/
│   │   ├── README.md                      # Synthetic org reference documentation (Member 2)
│   │   └── organizations.json             # Synthetic authoritative domain reference records
│   └── fixtures/
│       ├── 01_otp.json                    # Canonical fixture DEMO-01 (POL-002 -> HIGH_RISK)
│       ├── 02_new_beneficiary.json        # Canonical fixture DEMO-02 (POL-001 -> REVIEW_REQUIRED)
│       ├── 03_duplicate.json              # Canonical fixture DEMO-03 (POL-004 -> REVIEW_REQUIRED)
│       ├── 04_mailbox_session.json        # Canonical fixture DEMO-04 (POL-005 -> REVIEW_REQUIRED)
│       ├── 05_benign.json                 # Canonical fixture DEMO-05 (LOW_RISK)
│       └── m2_demo_scenarios.json         # Member 2 supplemental scenarios
│
├── docs/
│   ├── CONTRACTS.md                       # Frozen Contract v1.1 reference
│   ├── DATA_SOURCES.md                    # Index of dataset, reference data, and synthetic fixtures
│   ├── INTEGRATION.md                     # Registry, context, orchestration, timeout, policy & fusion guide
│   ├── PROJECT_OVERVIEW.md                # Design principles & triage scope
│   ├── MEMBER3_PRESENTATION_GUIDE.md      # 5-minute Member 3 presentation script & judge Q&A
│   ├── M1_EVALUATION_REPORT.md            # Measured Naive Bayes metrics & error analysis (Member 1)
│   ├── M1_HANDOFF_AND_DEMO.md             # Member 1 handoff notes
│   └── MEMBER2_PRESENTATION_GUIDE.md      # Member 2 presentation notes
│
└── tests/
    ├── unit/                              # Module, schema, policy, fusion, orchestrator unit tests
    │   ├── test_schemas_and_validation.py # Member 3: v1.1 schema & validation edge cases (8 tests)
    │   ├── test_policy_and_fusion.py      # Member 3: POL-001..005, fusion & stub fixture tests (6 tests)
    │   ├── test_orchestrator.py           # Member 3: exception/timeout/invalid-output isolation (2 tests)
    │   ├── test_preprocessing.py          # Member 1
    │   ├── test_vectorizer.py             # Member 1
    │   ├── test_naive_bayes.py            # Member 1
    │   ├── test_evaluation.py             # Member 1
    │   ├── test_message_analyzer.py       # Member 1
    │   ├── test_financial_analyzer.py     # Member 1
    │   ├── test_schemas_m1.py             # Member 1
    │   ├── test_sender_and_domain.py      # Member 2
    │   ├── test_technical_intelligence.py # Member 2
    │   ├── test_behavioural_intelligence.py # Member 2
    │   └── test_adapter_compatibility.py  # Member 2
    ├── contract/
    │   ├── test_api_contract.py           # Member 3: HTTP 200/400/413/500/503 & ErrorResponse (5 tests)
    │   └── test_member2_contract.py       # Member 2 contract tests
    └── integration/
        └── test_end_to_end.py             # Member 3: 5 canonical fixtures through real M1 & M2 modules (1 test)
```

---

## 2. Actual Technology Stack & Dependencies

- **Backend**: Python 3.9+, `fastapi>=0.115.0,<1.0.0`, `pydantic>=2.9.0,<3.0.0`, `uvicorn>=0.30.0,<1.0.0`.
- **ML & Threat Intelligence**:
  - **Runtime (`requirements.txt`)**: `onnxruntime>=1.19.0,<2.0.0`, `tokenizers>=0.20.0`, `numpy>=1.26.0`, plus Python 3.9+ standard library (`ml_engine/onnx_inference.py`, `ml_engine/preprocessing.py`, `threat_intelligence/`). Zero PyTorch or network dependency at runtime.
  - **Training & Export (`requirements-export.txt`)**: `torch`, `transformers`, `onnx`, `scikit-learn` (used offline in `scripts/export_onnx_models.py` to produce `ml_engine/models/*_onnx/model_int8.onnx`).
- **Frontend**: React `^19.0.0`, React DOM `^19.0.0`, Vite `^6.0.0`, `@vitejs/plugin-react ^4.3.4`, plain CSS (`frontend/src/styles.css`), native `fetch` API.
- **Testing**: `pytest>=7.0.0`, `httpx>=0.27.0` (for FastAPI `TestClient`), and standard-library `unittest`.

---

## 3. System Architecture & Data Flow

1. **Submission**: User or demo selector submits a `Submission` JSON (`contract_version: "1.1"`) via `POST /api/v1/analyze`.
2. **Validation**: `backend/validation.py` enforces the 1 MiB raw body limit before JSON parsing, rejects malformed JSON, unknown keys, `analysis_context` injection, v1.0 payloads, float/negative money, naive timestamps, and non-empty `attachments`.
3. **Context Selection**: `backend/context_loader.py` looks up `submission.submission_id` in `data/fixtures/0*.json`. Known demo IDs load their synthetic `AnalysisContext` with future events (`occurred_at > submitted_at`) excluded; unknown IDs receive an `AnalysisContext` where all five sources are `None` (unavailable).
4. **Orchestration**: `backend/orchestrator.py` invokes all five registered modules sequentially in deterministic `REGISTRY_MODULE_ORDER`, each inside a bounded `ThreadPoolExecutor` (`FRAUDLENS_MODULE_TIMEOUT_SECONDS`, default `5.0s`). Exceptions, timeouts, or invalid outputs become `failed` `ModuleResult`s without crashing healthy modules.
5. **Policy & Fusion**: `backend/policy_engine.py` evaluates `POL-001`..`POL-005`; `backend/fusion.py` checks `key_missing`, applies deterministic severity/policy precedence, flattens findings, deduplicates `missing_information`, sets `risk_score=None`, and returns a `FusionReport` (HTTP 200).

---

## 4. Implementation Details for All Five Intelligence Modules

1. **`message_intelligence` (`ml_engine/message_analyzer.py`, Member 1)**
   - Applicable on `sms`, `email`, `mixed` (or non-text channels if text is supplied); returns `completed` with empty findings if non-text without text, or `unavailable` if `body` is empty on a text channel.
   - Runs rule-based `detect_secret_disclosure_request` (distinguishes actual OTP/password/recovery-secret requests from mere warnings/mentions) → `SECRET_DISCLOSURE_REQUEST` (`CRITICAL` on `FAIL`).
   - Runs frozen `TextVectorizer` + `MultinomialNaiveBayes` (`data/processed/nb_spam_model_v1.json`) → `MESSAGE_CLASSIFIED_SUSPICIOUS` (`MEDIUM` on `FAIL`) and populates `model_metadata` (`predicted_class`, `class_scores`, `model_version`).

2. **`sender_intelligence` (`threat_intelligence/sender_analyzer.py`, Member 2)**
   - Parses `sender.email_address`, normalizes domain (IDNA, lowercase, strip trailing dot), and compares against `context.organization_reference_data` using exact domain or dot-boundary subdomain matching (never substring matching).
   - Emits `ORG_DOMAIN_MISMATCH` (`HIGH` on `FAIL`), `ORG_REFERENCE_UNAVAILABLE` (`UNKNOWN` only when reference data is missing or conflicting), `DISPLAY_NAME_DOMAIN_MISMATCH` (`MEDIUM` on `FAIL`), and `LOOKALIKE_DOMAIN` (`MEDIUM` on `FAIL`).

3. **`technical_intelligence` (`threat_intelligence/technical_analyzer.py`, Member 2)**
   - Local-only URL parser (`url_analyzer.py`) flags IP-literal hosts, userinfo (`user@host`), punycode (`xn--`), and misleading syntax without ever fetching URLs → `SUSPICIOUS_URL_FEATURES` (`MEDIUM` on `FAIL`).
   - Header parser (`email_header_parser.py`) parses `content.raw_headers` for `Authentication-Results` (`spf`, `dkim`, `dmarc`). Missing headers on `email`/`mixed` emit `AUTH_HEADERS_MISSING` (`UNKNOWN`) and three `SPF_DKIM_DMARC_RESULT` (`UNKNOWN`) findings (`partial` module status).

4. **`behavioural_intelligence` (`threat_intelligence/behavioural_analyzer.py`, Member 2)**
   - Filters `mailbox_events` and `session_events` by `actor_id == sender.sender_id` within a 48-hour inclusive lookback before `submitted_at` (excluding future events).
   - `SUSPICIOUS_FORWARDING_RULE` (`HIGH` on `FAIL`): external forwarding rule created/modified with `DELETE` action, `is_hidden=True`, or financial keywords (`invoice`, `payment`, `refund`, `wire`, `overpayment`) linked to a financial request.
   - `ANOMALOUS_SESSION` (`HIGH` on `FAIL`): `LOGIN_SUCCESS` with `device_known="no"` linked to a financial request.

5. **`financial_intelligence` (`ml_engine/financial_analyzer.py`, Member 1)**
   - Returns `completed` with empty findings when `not submission.is_financial_request`.
   - `NEW_BENEFICIARY` (`HIGH` on `FAIL`, Section D1): verifies `beneficiary_id` against `ErpMasterDataEvent`s (`independently_verified="yes"`, `verification_method="out_of_band_known_contact"`, `verified_at` between `occurred_at` and `submitted_at`, nonempty `verification_reference`); later unverified change/disable invalidates prior state.
   - `DUPLICATE_INVOICE` (`HIGH` on `FAIL`): matches `(vendor_id, invoice_id.strip().upper(), currency, amount_minor)` against prior `REQUESTED`/`APPROVED`/`PAID` records.
   - `AMOUNT_ANOMALY` (`MEDIUM` on `FAIL`): vendor/currency `PAID` baseline (≥5 distinct payments) using median & MAD (`robust_z = 0.6745 * |x - median| / MAD > 3.5`, or `>50%` of positive median if `MAD == 0`), plus optional 7-day frequency spike check (`observed_value.metric="frequency"`). Missing baseline emits `INSUFFICIENT_HISTORY` (`UNKNOWN`).

---

## 5. How the Three Members' Implementations Communicate

- **No Shared Mutable State**: Member 3's `backend/registry.py` imports each module's `analyze(submission, context)` directly in-process.
- **Duck-Typed Schema Bridging**: Member 3 passes validated Pydantic `backend.schemas.Submission` and `backend.schemas.AnalysisContext` instances. Member 1's `ml_engine/schemas_m1.py` (`coerce_submission`, `coerce_analysis_context`) and Member 2's `threat_intelligence/contracts_compat.py` (`coerce_submission`, `coerce_context`) transparently coerce those Pydantic objects into their internal dataclasses without requiring Member 1 or Member 2 to depend on Pydantic.
- **Return Validation**: Each adapter returns its own `ModuleResult` object; `backend/validation.py` (`validate_module_result`) converts it via `_coerce_to_dict` and validates it against `backend.schemas.ModuleResult` (checking `contract_version == "1.1"`, `module_name`, finding-code ownership, status/severity invariants, and ID uniqueness).

---

## 6. API Request and Response Examples

### `GET /api/v1/health`
- **Ready (`HTTP 200`)**: `{"status": "ready", "contract_version": "1.1"}`
- **Unavailable (`HTTP 503`)**: `{"status": "unavailable", "contract_version": "1.1"}`

### `POST /api/v1/analyze`
- **Request (`01_otp.json` submission)**:
```json
{
  "contract_version": "1.1",
  "submission_id": "DEMO-01",
  "submitted_at": "2026-12-10T15:00:00Z",
  "channel": "email",
  "content": { "subject": "Demo", "body": "Please reply with your OTP now.", "urls": [], "raw_headers": null },
  "sender": { "sender_id": "SENDER-01", "display_name": "Accounts Team", "email_address": "accounts@example.invalid", "phone_number": null, "claimed_organization": "Example Ltd", "known_sender": "unknown" },
  "context": { "user_initiated_contact": "unknown", "expected_communication": "unknown", "claimed_transaction_id": null, "vendor_id": null, "invoice_id": null, "beneficiary_id": null, "amount_minor": null, "currency": null },
  "attachments": [],
  "provenance": { "input_mode": "synthetic_demo", "is_synthetic_demo": true }
}
```
- **Error (`HTTP 400` / `413` / `500`)**:
```json
{
  "error_code": "INVALID_INPUT",
  "message": "Submission failed Contract v1.1 validation.",
  "field_errors": ["contract_version: Value error, Unsupported contract_version '1.0'; expected '1.1'"]
}
```

---

## 7. All Five Mandatory Policies (`backend/policy_engine.py`)

| Policy ID | Trigger Condition | Producer Module | Notes |
| --- | --- | --- | --- |
| `POL-001` | `NEW_BENEFICIARY` with `status == "FAIL"` | `financial_intelligence` | Cannot be suppressed by domain alignment. |
| `POL-002` | `SECRET_DISCLOSURE_REQUEST` with `status == "FAIL"` | `message_intelligence` | Cannot be suppressed by `ham` ML classification. |
| `POL-003` | `ORG_DOMAIN_MISMATCH` with `status == "FAIL"` | `sender_intelligence` | Authoritative reference only; `UNKNOWN` does not trigger. |
| `POL-004` | `DUPLICATE_INVOICE` with `status == "FAIL"` | `financial_intelligence` | Exact `(vendor_id, invoice_id.strip().upper(), currency, amount_minor)` match. |
| `POL-005` | `SUSPICIOUS_FORWARDING_RULE` or `ANOMALOUS_SESSION` (`FAIL`) | `behavioural_intelligence` | Requires `submission.is_financial_request` and timestamp within 48h window. |

Policies are returned as a unique, numerically sorted list and can only raise the final outcome, never lower it.

---

## 8. Fusion Algorithm & Worked Examples (`backend/fusion.py`)

```python
if any_critical_fail:
    outcome = "HIGH_RISK"
elif len(distinct_modules_with_high_fail) >= 2:
    outcome = "HIGH_RISK"
elif policy_triggers or any_medium_or_high_fail or key_missing:
    outcome = "REVIEW_REQUIRED"
else:
    outcome = "LOW_RISK"
risk_score = None
risk_score_scale = None
```

- **Worked Example 1 (`DEMO-01`)**: `SECRET_DISCLOSURE_REQUEST` is `FAIL` with `CRITICAL` severity → triggers `POL-002` and `any_critical_fail=True` → **`HIGH_RISK`**.
- **Worked Example 2 (`DEMO-04`)**: `SUSPICIOUS_FORWARDING_RULE` (`HIGH` `FAIL`) and `ANOMALOUS_SESSION` (`HIGH` `FAIL`) are both emitted by `behavioural_intelligence`. `len(distinct_modules_with_high_fail) == 1` (not `>= 2`), so it falls through to `policy_triggers=["POL-005"]` → **`REVIEW_REQUIRED`**.
- **Worked Example 3 (Two Distinct Modules)**: `ORG_DOMAIN_MISMATCH` (`HIGH` `FAIL` in `sender_intelligence`) + `NEW_BENEFICIARY` (`HIGH` `FAIL` in `financial_intelligence`) → `len(distinct_modules_with_high_fail) == 2` → **`HIGH_RISK`**.
- **Worked Example 4 (`DEMO-05`)**: `technical_intelligence` is `partial` with `AUTH_HEADERS_MISSING` (`UNKNOWN`) and `SPF_DKIM_DMARC_RESULT` (`UNKNOWN`). Optional raw headers are not key evidence (`key_missing=False`), no `FAIL`s, no policies → **`LOW_RISK`**.

---

## 9. Actual Automated Test Results

- **Member 3 Suite** (`.venv/bin/pytest tests/unit/test_schemas_and_validation.py tests/unit/test_policy_and_fusion.py tests/unit/test_orchestrator.py tests/contract/test_api_contract.py tests/integration/test_end_to_end.py -v`):
  - **22 passed, 0 failed** in `0.32s` (run after all final edits).
- **Full Repository Suite** (`.venv/bin/pytest -v`, run prior to final CSS-only edit):
  - **87 passed, 1 failed** in `0.43s`.
  - The 1 failure is pre-existing in Member 1's `tests/unit/test_schemas_m1.py::TestSchemasM1::test_all_five_shared_fixtures_parse_cleanly` (`AssertionError: 6 != 5`) because `data/fixtures/` contains both `01_otp.json`–`05_benign.json` and Member 2's `m2_demo_scenarios.json`.
- **Frontend Production Build** (`cd frontend && npm run build`):
  - **Succeeded** in `317ms` (`dist/index.html`, `dist/assets/index-AFfE4ke9.css`, `dist/assets/index-DknkmEyy.js`).

---

## 10. Actual Outputs of All Five Demonstration Scenarios

Executed through `TestClient(app)` → `POST /api/v1/analyze` → all 5 real modules:

1. **`01_otp.json` (`DEMO-01`)**: `overall_outcome="HIGH_RISK"`, `policy_triggers=["POL-002"]`
   - `message_intelligence` (`completed`): `SECRET_DISCLOSURE_REQUEST` (`FAIL`/`CRITICAL`), `MESSAGE_CLASSIFIED_SUSPICIOUS` (`FAIL`/`MEDIUM`)
   - `sender_intelligence` (`completed`): `ORG_DOMAIN_MISMATCH` (`PASS`/`INFO`)
   - `technical_intelligence` (`partial`): `AUTH_HEADERS_MISSING` (`UNKNOWN`), 3× `SPF_DKIM_DMARC_RESULT` (`UNKNOWN`)
   - `behavioural_intelligence` (`completed`): `[]`
   - `financial_intelligence` (`completed`): `[]`
2. **`02_new_beneficiary.json` (`DEMO-02`)**: `overall_outcome="REVIEW_REQUIRED"`, `policy_triggers=["POL-001"]`
   - `financial_intelligence` (`partial`): `NEW_BENEFICIARY` (`FAIL`/`HIGH`), `DUPLICATE_INVOICE` (`PASS`/`INFO`), `INSUFFICIENT_HISTORY` (`UNKNOWN`/`INFO`)
3. **`03_duplicate.json` (`DEMO-03`)**: `overall_outcome="REVIEW_REQUIRED"`, `policy_triggers=["POL-004"]`
   - `financial_intelligence` (`partial`): `NEW_BENEFICIARY` (`PASS`/`INFO`), `DUPLICATE_INVOICE` (`FAIL`/`HIGH`), `INSUFFICIENT_HISTORY` (`UNKNOWN`/`INFO`)
4. **`04_mailbox_session.json` (`DEMO-04`)**: `overall_outcome="REVIEW_REQUIRED"`, `policy_triggers=["POL-005"]`
   - `behavioural_intelligence` (`completed`): `SUSPICIOUS_FORWARDING_RULE` (`FAIL`/`HIGH`), `ANOMALOUS_SESSION` (`FAIL`/`HIGH`)
   - `financial_intelligence` (`partial`): `NEW_BENEFICIARY` (`PASS`), `DUPLICATE_INVOICE` (`PASS`), `INSUFFICIENT_HISTORY` (`UNKNOWN`)
5. **`05_benign.json` (`DEMO-05`)**: `overall_outcome="LOW_RISK"`, `policy_triggers=[]`
   - `message_intelligence` (`completed`): both `PASS`/`INFO`; `sender_intelligence` (`completed`): `ORG_DOMAIN_MISMATCH` `PASS`/`INFO`; `technical_intelligence` (`partial`): auth headers `UNKNOWN`; `behavioural_intelligence` & `financial_intelligence` (`completed`): `[]`.

---

## 11. Measured ML Evaluation Metrics (`docs/M1_EVALUATION_REPORT.md`)

- **Model**: From-scratch `MultinomialNaiveBayes` (`model_version: nb-spam-v1.0`, seed `42`, `alpha=0.5` tuned on validation split).
- **Dataset**: `data/raw/spam.csv` (5572 raw rows → 5097 deduplicated: 4497 `ham`, 600 `spam`; 70/15/15 stratified split; train-only vocabulary = 6620 tokens).
- **Held-Out Test Split (`n = 764`)**:
  - **Accuracy**: `0.9856` | **Precision**: `0.9647` | **Recall**: `0.9111` | **F1**: `0.9371` | **PR-AUC**: `0.9507`
  - **Confusion Matrix**: `TN = 671`, `FP = 3`, `FN = 8`, `TP = 82`.
  - *Note*: `class_scores` are normalized Naive Bayes posterior scores, **not** calibrated fraud probabilities.

---

## 12. Exact Installation & Execution Commands

```bash
# 1. Backend setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Frontend setup
cd frontend && npm install && cd ..

# 3. Start Backend (Terminal 1)
source .venv/bin/activate
uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload

# 4. Start Frontend (Terminal 2)
cd frontend && npm run dev -- --host 127.0.0.1 --port 5173

# 5. Run Member 3 Tests
.venv/bin/pytest tests/unit/test_schemas_and_validation.py tests/unit/test_policy_and_fusion.py tests/unit/test_orchestrator.py tests/contract/test_api_contract.py tests/integration/test_end_to_end.py -v
```

---

## 13. Known Limitations & Unresolved Issues

- **Local Prototype Only**: No live Gmail, SMS, ERP, banking, DNS, or WHOIS integrations; `execution_mode="production"` is rejected.
- **Synthetic Enterprise Data**: All enterprise records in `01_otp.json`–`05_benign.json` and `data/reference/organizations.json` are synthetic.
- **Unresolved Teammate Test Glob**: `tests/unit/test_schemas_m1.py` fails (`6 != 5`) due to `data/fixtures/m2_demo_scenarios.json` sharing `data/fixtures/`.
- **Thread Timeout Behavior**: Python `ThreadPoolExecutor` cannot forcibly kill a stalled thread; on timeout, the orchestrator calls `future.cancel()`, `executor.shutdown(wait=False)`, and returns a `failed` `ModuleResult` immediately.

---

## 14. Git Branch & Merge Status

- `main` (`65e6e38`): Includes PR #1 (`Swaroop-PJ/ml-financial-engine`) and PR #2 (`Srujan_member_2`).
- `abhinav` (current HEAD): Contains all Member 3 deliverables in the working tree (uncommitted, ready for review and commit before merging to `main`).

---

## 15. Key Functions Each Member Should Understand

- **Member 1**:
  - `ml_engine/message_analyzer.py`: `analyze()`, `load_frozen_message_model()`
  - `ml_engine/financial_analyzer.py`: `analyze()`
  - `ml_engine/transaction_anomaly.py`: `verify_beneficiary()`, `check_duplicate_invoice()`, `evaluate_amount_anomaly()`, `evaluate_frequency_anomaly()`
  - `ml_engine/preprocessing.py`: `normalize_text()`, `detect_secret_disclosure_request()`
  - `ml_engine/naive_bayes.py`: `MultinomialNaiveBayes`
- **Member 2**:
  - `threat_intelligence/sender_analyzer.py`: `analyze()`, `parse_sender_email()`, `extract_display_name_domains()`
  - `threat_intelligence/domain_analyzer.py`: `normalize_domain()`, `is_exact_or_subdomain()`, `lookup_organization_reference()`, `detect_lookalike_domain()`
  - `threat_intelligence/technical_analyzer.py`: `analyze()` (uses `analyze_urls()`, `parse_email_headers()`)
  - `threat_intelligence/behavioural_analyzer.py`: `analyze()` (uses `analyze_mailbox_events()`, `analyze_session_events()`)
- **Member 3**:
  - `backend/validation.py`: `parse_raw_json_body()`, `validate_submission()`, `validate_module_result()`
  - `backend/context_loader.py`: `select_context_for_submission()`, `exclude_future_events()`, `list_demo_scenarios()`
  - `backend/orchestrator.py`: `run_all_modules()`
  - `backend/policy_engine.py`: `evaluate_policies()`
  - `backend/fusion.py`: `fuse_results()`, `evaluate_key_missing()`
  - `backend/api.py`: `create_app()`
  - `frontend/src/utils/currency.js`: `decimalStringToMinorUnits()`, `minorUnitsToDecimalString()`
