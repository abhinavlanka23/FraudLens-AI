"""Module orchestration with bounded timeouts and failure isolation for FraudLens AI v1.1.

Owned by Member 3.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import List, Optional

from backend.registry import RegisteredModule, load_default_registry
from backend.schemas import (
    CONTRACT_VERSION,
    AnalysisContext,
    ModuleName,
    ModuleResult,
    ModuleStatus,
    Submission,
)
from backend.validation import validate_module_result

DEFAULT_MODULE_TIMEOUT_SECONDS = 5.0


def get_configured_timeout_seconds() -> float:
    raw = os.getenv("FRAUDLENS_MODULE_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_MODULE_TIMEOUT_SECONDS
    try:
        val = float(raw)
        return val if val > 0 else DEFAULT_MODULE_TIMEOUT_SECONDS
    except ValueError:
        return DEFAULT_MODULE_TIMEOUT_SECONDS


def _make_error_result(
    module_name: ModuleName,
    status: ModuleStatus,
    reason: str,
) -> ModuleResult:
    prefixed = reason if reason.startswith(f"{module_name.value}:") else f"{module_name.value}: {reason}"
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=module_name,
        status=status,
        findings=[],
        evidence=[],
        missing_information=[prefixed],
        model_metadata=None,
    )


def _invoke_single_module(
    entry: RegisteredModule,
    submission: Submission,
    context: AnalysisContext,
    timeout_seconds: float,
) -> ModuleResult:
    """Execute one registered module with bounded timeout and strict output validation.

    Timeout cancellation note: Python threads cannot be forcibly terminated mid-execution;
    on timeout we call ``future.cancel()`` and ``executor.shutdown(wait=False)`` so the
    stalled worker does not block the HTTP request, and return a conservative ``failed``
    ModuleResult.
    """
    if not entry.is_available or entry.adapter is None:
        return _make_error_result(
            entry.module_name,
            ModuleStatus.UNAVAILABLE,
            entry.unavailable_reason or "module implementation or prerequisite unavailable.",
        )

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"fl-{entry.module_name.value}")
    future = executor.submit(entry.adapter, submission, context)
    try:
        raw_output = future.result(timeout=timeout_seconds)
    except FuturesTimeoutError:
        future.cancel()
        executor.shutdown(wait=False)
        return _make_error_result(
            entry.module_name,
            ModuleStatus.FAILED,
            f"module execution timed out after {timeout_seconds:.2f}s.",
        )
    except Exception as exc:
        executor.shutdown(wait=False)
        return _make_error_result(
            entry.module_name,
            ModuleStatus.FAILED,
            f"module execution raised {type(exc).__name__}.",
        )
    else:
        executor.shutdown(wait=False)

    try:
        return validate_module_result(raw_output, entry.module_name)
    except Exception as exc:
        return _make_error_result(
            entry.module_name,
            ModuleStatus.FAILED,
            f"module output failed contract validation ({type(exc).__name__}).",
        )


def run_all_modules(
    submission: Submission,
    context: AnalysisContext,
    *,
    registry: Optional[List[RegisteredModule]] = None,
    timeout_seconds: Optional[float] = None,
) -> List[ModuleResult]:
    """Invoke all five registered modules in deterministic registry order."""
    modules = registry if registry is not None else load_default_registry()
    effective_timeout = (
        timeout_seconds if timeout_seconds is not None else get_configured_timeout_seconds()
    )
    results: List[ModuleResult] = []
    for entry in modules:
        results.append(_invoke_single_module(entry, submission, context, effective_timeout))
    return results
