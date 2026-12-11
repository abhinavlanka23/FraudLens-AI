# FraudLens AI (v1.1)

**Explainable Multi-Signal Fraud and Financial-Threat Triage Prototype**

FraudLens AI is a local-first, explainable triage prototype that combines message classification, sender identity verification, URL and email authentication parsing, mailbox/session behaviour correlation, and ERP beneficiary/invoice/payment checks under a strict **Contract v1.1** architecture.

> **Important Scope Notice:** FraudLens AI is a local triage demonstration prototype. It recommends independent verification and **never** certifies safety (`SAFE` / `GUARANTEED LEGITIMATE`), accuses a sender, executes or blocks payments, or connects to live private email/banking systems.

---

## Architecture

```text
User Submission (Frontend React UI / API Client)
        │
        ▼  POST /api/v1/analyze (Submission JSON only, <= 1 MiB)
FastAPI Backend (backend/api.py)
        │
        ├──► Strict Input Validation (backend/validation.py, backend/schemas.py)
        ├──► Local Context Selection by submission_id (backend/context_loader.py)
        │
        ▼
Module Orchestrator (backend/orchestrator.py, backend/registry.py)
  ├── 1. message_intelligence     ──► ml_engine/message_analyzer.py       (Member 1)
  ├── 2. sender_intelligence      ──► threat_intelligence/sender_analyzer.py      (Member 2)
  ├── 3. technical_intelligence   ──► threat_intelligence/technical_analyzer.py   (Member 2)
  ├── 4. behavioural_intelligence ──► threat_intelligence/behavioural_analyzer.py (Member 2)
  └── 5. financial_intelligence   ──► ml_engine/financial_analyzer.py     (Member 1)
        │
        ▼  5 Validated ModuleResults (in registry order)
Mandatory Policy Engine (backend/policy_engine.py: POL-001 .. POL-005)
        │
        ▼
Deterministic Evidence Fusion (backend/fusion.py)
        │
        ▼
FusionReport (HTTP 200 JSON) ──► Explainable Threat Report UI (frontend/)
```

---

## Team Ownership

| Member | Role | Owned Modules & Deliverables |
| --- | --- | --- |
| **Member 1** | ML & Financial Intelligence Lead | `message_intelligence` (`ml_engine/message_analyzer.py`), `financial_intelligence` (`ml_engine/financial_analyzer.py`), Multinomial Naive Bayes, preprocessing, transaction anomaly baselines, `data/README.md` |
| **Member 2** | Sender & Technical Threat Intelligence Lead | `sender_intelligence` (`threat_intelligence/sender_analyzer.py`), `technical_intelligence` (`threat_intelligence/technical_analyzer.py`), `behavioural_intelligence` (`threat_intelligence/behavioural_analyzer.py`), `data/reference/` |
| **Member 3** | Backend, Fusion & Product Integration Lead | `backend/schemas.py`, `backend/validation.py`, `backend/registry.py`, `backend/context_loader.py`, `backend/orchestrator.py`, `backend/policy_engine.py`, `backend/fusion.py`, `backend/api.py`, `backend/stubs.py`, `frontend/`, `data/fixtures/`, integration tests & documentation |

---

## Prerequisites

- **Python**: 3.9+ (tested on Python 3.9.6)
- **Node.js & npm**: Node 18+ / npm 9+ (tested on Node v24.13.0, npm 11.6.2)
- **Offline Runtime**: Once dependencies in `requirements.txt` (`fastapi`, `pydantic`, `uvicorn`, `onnxruntime`, `tokenizers`, `numpy`) and `ml_engine/models/` ONNX INT8 artifacts are installed, the entire application runs **100% locally and offline** with no PyTorch, external APIs, databases, Redis, or Docker required.

> **Upgraded Message Intelligence (Phases 2–5):** `ml_engine/message_analyzer.py` uses two independent ONNX INT8 `nreimers/MiniLM-L6-H384-uncased` models (`ml_engine/models/semantic_intent_onnx/` and `ml_engine/models/contextual_threat_onnx/`, `21.99 MB` each) with Phase 3 HTML/Unicode preprocessing and contextual windowing, plus automatic fallbacks to deterministic rules and Multinomial Naive Bayes (`FRAUDLENS_INFERENCE_MODE=auto|onnx_int8|onnx_fp32|original|fallback`).

---

## Installation

### 1. Backend Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` if you want to customize timeouts or CORS origins.

### 2. Frontend Setup

```bash
cd frontend
npm install
cd ..
```

---

## Running the Application

Open two terminals in the repository root:

### Terminal 1 — Start Backend API (Port 8000)

```bash
source .venv/bin/activate
uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload
```

Verify readiness:
```bash
curl http://127.0.0.1:8000/api/v1/health
# {"status":"ready","contract_version":"1.1"}
```

### Terminal 2 — Start Frontend Dashboard (Port 5173)

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser. Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000`.

### Production Frontend Build

```bash
cd frontend
npm run build
```

---

## Running Tests

Run Member 3's unit, contract, and end-to-end integration tests:

```bash
.venv/bin/pytest tests/unit/test_schemas_and_validation.py tests/unit/test_policy_and_fusion.py tests/unit/test_orchestrator.py tests/contract/test_api_contract.py tests/integration/test_end_to_end.py -v
```

Run the full repository test suite:

```bash
.venv/bin/pytest -q
```

*(Note: `tests/unit/test_schemas_m1.py::TestSchemasM1::test_all_five_shared_fixtures_parse_cleanly` asserts `len(data/fixtures/*.json) == 5`, whereas Member 2 also placed `data/fixtures/m2_demo_scenarios.json` in that directory.)*

---

## Live Demonstration Instructions

1. Start both the backend (`uvicorn backend.api:app --port 8000`) and frontend (`npm run dev`).
2. In the **Canonical Demonstration Scenarios** bar at the top of the UI, click any of the five synthetic scenarios:
   - **DEMO-01 (`01_otp.json`)**: OTP disclosure request → `POL-002` → `HIGH_RISK`
   - **DEMO-02 (`02_new_beneficiary.json`)**: Genuine-looking domain + unverified beneficiary change → `POL-001` → `REVIEW_REQUIRED`
   - **DEMO-03 (`03_duplicate.json`)**: Duplicate invoice against paid record → `POL-004` → `REVIEW_REQUIRED`
   - **DEMO-04 (`04_mailbox_session.json`)**: External forwarding+delete rule & unfamiliar device login (same module) → `POL-005` → `REVIEW_REQUIRED`
   - **DEMO-05 (`05_benign.json`)**: Benign message without optional auth headers → no policies → `LOW_RISK`
3. Every demo scenario sends its canonical `Submission` to `POST /api/v1/analyze` and executes all five real intelligence modules.

---

## API Examples

### `GET /api/v1/health`

```json
{
  "status": "ready",
  "contract_version": "1.1"
}
```

### `POST /api/v1/analyze`

Request (`01_otp.json` submission):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d @<(python3 -c 'import json; print(json.dumps(json.load(open("data/fixtures/01_otp.json"))["submission"]))')
```

Error Response (`HTTP 400` / `413` / `500`):
```json
{
  "error_code": "INVALID_INPUT",
  "message": "Submission failed Contract v1.1 validation.",
  "field_errors": ["contract_version: Value error, Unsupported contract_version '1.0'; expected '1.1'"]
}
```

---

## Project Limitations

- Local triage prototype only; no live Gmail, SMS, ERP, banking, DNS, or WHOIS integrations.
- Enterprise context records (`01_otp.json`–`05_benign.json`) are synthetic demo data.
- `risk_score` and `risk_score_scale` are intentionally `null`; classifier `class_scores` are not calibrated fraud probabilities.
- `LOW_RISK` means no significant threat evidence was detected in supplied inputs, never guaranteed safety.

---

## Troubleshooting

- **Backend shows `UNREACHABLE` in UI**: Ensure `uvicorn backend.api:app --host 127.0.0.1 --port 8000` is running.
- **`ModuleNotFoundError` when running Uvicorn**: Run from the repository root with `.venv` activated (`source .venv/bin/activate`).
- **Port 8000 or 5173 already in use**: Stop the existing process or pass `--port` to Uvicorn / Vite.
