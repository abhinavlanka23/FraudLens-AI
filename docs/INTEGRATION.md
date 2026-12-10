# FraudLens AI v1.1 — Integration Guide (Member 3)

## 1. Module Registry & Import Paths

All five intelligence modules are registered in `backend/registry.py` in deterministic `REGISTRY_MODULE_ORDER`:

| Order | `module_name` | Import Path | Owner | Signature |
| --- | --- | --- | --- | --- |
| 1 | `message_intelligence` | `ml_engine.message_analyzer` | Member 1 | `analyze(submission: Submission, context: AnalysisContext) -> ModuleResult` |
| 2 | `sender_intelligence` | `threat_intelligence.sender_analyzer` | Member 2 | `analyze(submission: Submission, context: AnalysisContext) -> ModuleResult` |
| 3 | `technical_intelligence` | `threat_intelligence.technical_analyzer` | Member 2 | `analyze(submission: Submission, context: AnalysisContext) -> ModuleResult` |
| 4 | `behavioural_intelligence` | `threat_intelligence.behavioural_analyzer` | Member 2 | `analyze(submission: Submission, context: AnalysisContext) -> ModuleResult` |
| 5 | `financial_intelligence` | `ml_engine.financial_analyzer` | Member 1 | `analyze(submission: Submission, context: AnalysisContext) -> ModuleResult` |

Both Member 1 (`ml_engine/schemas_m1.py`) and Member 2 (`threat_intelligence/contracts_compat.py`) accept canonical `backend.schemas.Submission` and `backend.schemas.AnalysisContext` objects via duck-typed coercion without requiring any changes to their detection algorithms.

## 2. Context Selection (`backend/context_loader.py`)

- `POST /api/v1/analyze` accepts `Submission` JSON only (arbitrary `analysis_context` keys are rejected with HTTP 400 `INVALID_INPUT`).
- In `demo`/`test` mode, `select_context_for_submission(submission)` looks up `submission.submission_id` in `data/fixtures/0*.json`.
- For unknown `submission_id` values, all five context sources are set to `None` (unavailable, distinct from `[]` supplied-empty) and `execution_mode="demo"`.
- Future events (`occurred_at > submitted_at`) are excluded prior to module invocation.

## 3. Orchestration, Timeouts & Failure Isolation (`backend/orchestrator.py`)

- Each module runs inside a bounded `ThreadPoolExecutor` with timeout `FRAUDLENS_MODULE_TIMEOUT_SECONDS` (default `5.0` seconds).
- **Timeout cleanup behavior**: Python threads cannot be forcibly terminated mid-execution; on timeout, the orchestrator calls `future.cancel()` and `executor.shutdown(wait=False)` so the HTTP request is never blocked, and records a `failed` `ModuleResult` with an explanatory `missing_information` entry.
- **Exception & validation isolation**: Any uncaught exception, mismatched `module_name`, unsupported `contract_version`, or schema violation produces a `failed` `ModuleResult` prefixed with `<module_name>:` and zero fabricated findings.
- **Unavailable modules**: Import or prerequisite failures produce `unavailable` `ModuleResult`s.
- All five `ModuleResult`s are always returned in registry order.

## 4. Mandatory Policy Engine (`backend/policy_engine.py`)

Deterministic evaluation of `POL-001` through `POL-005` (sorted numerically, unique):
- `POL-001`: `NEW_BENEFICIARY` `FAIL` (`financial_intelligence`)
- `POL-002`: `SECRET_DISCLOSURE_REQUEST` `FAIL` (`message_intelligence`)
- `POL-003`: `ORG_DOMAIN_MISMATCH` `FAIL` (`sender_intelligence`, authoritative reference only)
- `POL-004`: `DUPLICATE_INVOICE` `FAIL` (`financial_intelligence`)
- `POL-005`: `SUSPICIOUS_FORWARDING_RULE` or `ANOMALOUS_SESSION` `FAIL` (`behavioural_intelligence`) linked to `submission.is_financial_request` within the 48-hour correlation window.

Policies only raise risk; they never lower it.

## 5. Evidence Fusion & Classification (`backend/fusion.py`)

Exact Section B4 classification:
1. Any `CRITICAL` `FAIL` → `HIGH_RISK`
2. `count(distinct module_name with HIGH FAIL) >= 2` → `HIGH_RISK`
3. `policy_triggers` or any `MEDIUM`/`HIGH` `FAIL` or `key_missing` → `REVIEW_REQUIRED`
4. Otherwise → `LOW_RISK`

`risk_score` and `risk_score_scale` are always `None`.

## 6. Dependencies & Known Integration Notes

- Backend dependencies: `fastapi`, `pydantic`, `uvicorn`, `pytest`, `httpx` (in `requirements.txt`).
- Frontend dependencies: `react`, `react-dom`, `vite`, `@vitejs/plugin-react` (in `frontend/package.json`).
- **Known test note**: `tests/unit/test_schemas_m1.py::test_all_five_shared_fixtures_parse_cleanly` globs `data/fixtures/*.json` expecting 5 files, while Member 2's `data/fixtures/m2_demo_scenarios.json` is also present in `data/fixtures/`. Both Member 1 and Member 2 directories were preserved untouched.
