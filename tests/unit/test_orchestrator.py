"""Unit tests for module registry and orchestrator failure/timeout isolation."""

from __future__ import annotations

import json
import time
from pathlib import Path

from backend.context_loader import select_context_for_submission
from backend.orchestrator import run_all_modules
from backend.registry import build_custom_registry
from backend.schemas import (
    CONTRACT_VERSION,
    REGISTRY_MODULE_ORDER,
    ModuleName,
    ModuleResult,
    ModuleStatus,
)
from backend.stubs import (
    stub_behavioural_analyzer,
    stub_financial_analyzer,
    stub_message_analyzer,
    stub_sender_analyzer,
    stub_technical_analyzer,
)
from backend.validation import validate_submission

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _sub_05():
    data = json.loads((FIXTURES_DIR / "05_benign.json").read_text(encoding="utf-8"))
    return validate_submission(data["submission"])


def test_orchestrator_isolates_exceptions_timeouts_and_invalid_outputs() -> None:
    sub = _sub_05()
    ctx = select_context_for_submission(sub)

    def _raising_adapter(s, c):
        raise RuntimeError("Simulated crash with secret_internal_token")

    def _slow_adapter(s, c):
        time.sleep(0.35)
        return stub_technical_analyzer(s, c)

    def _wrong_module_adapter(s, c):
        return ModuleResult(
            contract_version=CONTRACT_VERSION,
            module_name=ModuleName.MESSAGE_INTELLIGENCE,  # wrong!
            status=ModuleStatus.COMPLETED,
            findings=[],
            evidence=[],
            missing_information=[],
            model_metadata=None,
        )

    def _bad_version_adapter(s, c):
        return {
            "contract_version": "1.0",
            "module_name": ModuleName.FINANCIAL_INTELLIGENCE.value,
            "status": "completed",
            "findings": [],
            "evidence": [],
            "missing_information": [],
            "model_metadata": None,
        }

    reg = build_custom_registry({
        ModuleName.MESSAGE_INTELLIGENCE: _raising_adapter,
        ModuleName.SENDER_INTELLIGENCE: None,  # unavailable
        ModuleName.TECHNICAL_INTELLIGENCE: _slow_adapter,
        ModuleName.BEHAVIOURAL_INTELLIGENCE: _wrong_module_adapter,
        ModuleName.FINANCIAL_INTELLIGENCE: _bad_version_adapter,
    })

    results = run_all_modules(sub, ctx, registry=reg, timeout_seconds=0.05)
    assert len(results) == 5
    assert [r.module_name for r in results] == [m.value for m in REGISTRY_MODULE_ORDER]

    by_name = {r.module_name: r for r in results}
    assert by_name["message_intelligence"].status == ModuleStatus.FAILED.value
    assert "secret_internal_token" not in by_name["message_intelligence"].missing_information[0]
    assert by_name["sender_intelligence"].status == ModuleStatus.UNAVAILABLE.value
    assert by_name["technical_intelligence"].status == ModuleStatus.FAILED.value
    assert "timed out" in by_name["technical_intelligence"].missing_information[0]
    assert by_name["behavioural_intelligence"].status == ModuleStatus.FAILED.value
    assert by_name["financial_intelligence"].status == ModuleStatus.FAILED.value


def test_successful_modules_survive_single_module_failure() -> None:
    sub = _sub_05()
    ctx = select_context_for_submission(sub)

    def _boom(s, c):
        raise ValueError("boom")

    reg = build_custom_registry({
        ModuleName.MESSAGE_INTELLIGENCE: stub_message_analyzer,
        ModuleName.SENDER_INTELLIGENCE: stub_sender_analyzer,
        ModuleName.TECHNICAL_INTELLIGENCE: stub_technical_analyzer,
        ModuleName.BEHAVIOURAL_INTELLIGENCE: _boom,
        ModuleName.FINANCIAL_INTELLIGENCE: stub_financial_analyzer,
    })
    results = run_all_modules(sub, ctx, registry=reg)
    by_name = {r.module_name: r for r in results}
    assert by_name["message_intelligence"].status == ModuleStatus.COMPLETED.value
    assert by_name["behavioural_intelligence"].status == ModuleStatus.FAILED.value
    assert by_name["financial_intelligence"].status == ModuleStatus.COMPLETED.value
