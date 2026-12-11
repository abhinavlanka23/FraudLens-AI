"""API contract tests for FastAPI endpoints (/api/v1/health, /api/v1/analyze)."""

from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient

from backend.api import create_app
from backend.schemas import ErrorCode, ModuleName, ModuleStatus
from backend.registry import build_custom_registry
from backend.stubs import (
    stub_financial_analyzer,
    stub_message_analyzer,
    stub_sender_analyzer,
    stub_technical_analyzer,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _fixture_sub(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))["submission"]


def test_health_ready_and_unavailable() -> None:
    app = create_app()
    client = TestClient(app)

    r_ok = client.get("/api/v1/health")
    assert r_ok.status_code == 200
    assert r_ok.json() == {"status": "ready", "contract_version": "1.1"}

    app.state.ready = False
    r_down = client.get("/api/v1/health")
    assert r_down.status_code == 503
    assert r_down.json()["status"] == "unavailable"


def test_analyze_invalid_input_returns_400_not_422() -> None:
    client = TestClient(create_app())

    # Malformed JSON
    r_json = client.post("/api/v1/analyze", content=b"{bad json", headers={"Content-Type": "application/json"})
    assert r_json.status_code == 400
    assert r_json.json()["error_code"] == ErrorCode.INVALID_INPUT.value

    # v1.0 contract rejected
    sub = _fixture_sub("05_benign.json")
    sub["contract_version"] = "1.0"
    r_v10 = client.post("/api/v1/analyze", json=sub)
    assert r_v10.status_code == 400
    assert r_v10.json()["error_code"] == ErrorCode.INVALID_INPUT.value
    assert len(r_v10.json()["field_errors"]) > 0

    # Arbitrary analysis_context rejected
    sub_ctx = _fixture_sub("05_benign.json")
    sub_ctx["analysis_context"] = {"execution_mode": "demo"}
    r_ctx = client.post("/api/v1/analyze", json=sub_ctx)
    assert r_ctx.status_code == 400
    assert r_ctx.json()["error_code"] == ErrorCode.INVALID_INPUT.value


def test_analyze_oversized_payload_returns_413() -> None:
    client = TestClient(create_app())
    oversized = b'{"data":"' + (b"x" * 1_048_600) + b'"}'
    r = client.post("/api/v1/analyze", content=oversized, headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert r.json()["error_code"] == ErrorCode.PAYLOAD_TOO_LARGE.value


def test_analyze_partial_failure_returns_200_and_unrecoverable_returns_500(monkeypatch) -> None:
    app = create_app()

    def _boom(s, c):
        raise RuntimeError("fail")

    app.state.registry = build_custom_registry({
        ModuleName.MESSAGE_INTELLIGENCE: stub_message_analyzer,
        ModuleName.SENDER_INTELLIGENCE: stub_sender_analyzer,
        ModuleName.TECHNICAL_INTELLIGENCE: stub_technical_analyzer,
        ModuleName.BEHAVIOURAL_INTELLIGENCE: _boom,
        ModuleName.FINANCIAL_INTELLIGENCE: stub_financial_analyzer,
    })
    client = TestClient(app)
    r_partial = client.post("/api/v1/analyze", json=_fixture_sub("05_benign.json"))
    assert r_partial.status_code == 200
    body = r_partial.json()
    assert len(body["module_results"]) == 5
    beh = next(m for m in body["module_results"] if m["module_name"] == "behavioural_intelligence")
    assert beh["status"] == ModuleStatus.FAILED.value

    # Unrecoverable error in fusion -> 500 INTERNAL_ERROR
    monkeypatch.setattr("backend.api.fuse_results", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fatal")))
    r_500 = client.post("/api/v1/analyze", json=_fixture_sub("05_benign.json"))
    assert r_500.status_code == 500
    assert r_500.json()["error_code"] == ErrorCode.INTERNAL_ERROR.value


def test_unknown_submission_id_uses_unavailable_context_sources() -> None:
    client = TestClient(create_app())
    sub = _fixture_sub("05_benign.json")
    sub["submission_id"] = "UNKNOWN-USER-SUB-999"
    sub["provenance"] = {"input_mode": "user_submitted", "is_synthetic_demo": False}
    r = client.post("/api/v1/analyze", json=sub)
    assert r.status_code == 200
    body = r.json()
    # Claimed org "Example Ltd" + email sender with unavailable org reference -> REVIEW_REQUIRED
    assert body["overall_outcome"] == "REVIEW_REQUIRED"
    assert body["is_synthetic_demo"] is False
