"""Strict Contract v1.1 request and module-output validation for FraudLens AI.

Owned by Member 3.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any, List, Mapping, Optional

from pydantic import ValidationError

from backend.schemas import (
    CONTRACT_VERSION,
    MAX_REQUEST_BYTES,
    AnalysisContext,
    ModuleName,
    ModuleResult,
    Submission,
)


class PayloadTooLargeError(ValueError):
    """Raised when raw request payload exceeds MAX_REQUEST_BYTES (1 MiB)."""


class InputValidationError(ValueError):
    """Raised when input fails Contract v1.1 validation."""

    def __init__(self, message: str, field_errors: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.field_errors = field_errors or []


def format_pydantic_errors(exc: ValidationError) -> List[str]:
    """Convert Pydantic ValidationError into concise field_errors list."""
    errors: List[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "Invalid value")
        if loc:
            errors.append(f"{loc}: {msg}")
        else:
            errors.append(msg)
    return errors


def parse_raw_json_body(raw_bytes: bytes, max_bytes: int = MAX_REQUEST_BYTES) -> Any:
    """Enforce payload size limit before parsing UTF-8 JSON."""
    if len(raw_bytes) > max_bytes:
        raise PayloadTooLargeError(
            f"Request payload size ({len(raw_bytes)} bytes) exceeds maximum limit of {max_bytes} bytes (1 MiB)."
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputValidationError("Request body must be valid UTF-8.", [f"body: {exc}"]) from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputValidationError("Malformed JSON in request body.", [f"json: {exc.msg} (line {exc.lineno}, col {exc.colno})"]) from exc
    if not isinstance(data, dict):
        raise InputValidationError("Request body must be a JSON object.", ["body: expected JSON object"])
    return data


def validate_submission(payload: Any) -> Submission:
    """Validate a raw dict/mapping against the frozen v1.1 Submission schema."""
    if not isinstance(payload, Mapping):
        raise InputValidationError("Submission must be a JSON object.", ["submission: expected object"])
    if "analysis_context" in payload:
        raise InputValidationError(
            "Arbitrary analysis_context cannot be supplied through the submission endpoint.",
            ["analysis_context: Extra inputs are not permitted"],
        )
    try:
        return Submission.model_validate(dict(payload))
    except ValidationError as exc:
        raise InputValidationError(
            "Submission failed Contract v1.1 validation.",
            format_pydantic_errors(exc),
        ) from exc


def validate_analysis_context(payload: Any) -> AnalysisContext:
    """Validate a raw dict/mapping against the frozen v1.1 AnalysisContext schema."""
    if not isinstance(payload, Mapping):
        raise InputValidationError("AnalysisContext must be a JSON object.", ["analysis_context: expected object"])
    try:
        return AnalysisContext.model_validate(dict(payload))
    except ValidationError as exc:
        raise InputValidationError(
            "AnalysisContext failed Contract v1.1 validation.",
            format_pydantic_errors(exc),
        ) from exc


def _coerce_to_dict(obj: Any) -> Any:
    """Convert Pydantic model, dataclass, or duck-typed object to plain dict/primitives."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Mapping):
        return {k: _coerce_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_coerce_to_dict(v) for v in obj]
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return _coerce_to_dict(obj.model_dump())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _coerce_to_dict(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _coerce_to_dict(asdict(obj))
    if hasattr(obj, "__dict__"):
        return _coerce_to_dict(vars(obj))
    return obj


def validate_module_result(raw_result: Any, expected_module: ModuleName) -> ModuleResult:
    """Validate an adapter's output against Contract v1.1 ModuleResult and expected module_name."""
    coerced = _coerce_to_dict(raw_result)
    if not isinstance(coerced, dict):
        raise ValueError(f"Module '{expected_module.value}' returned non-object result: {type(raw_result).__name__}")
    result = ModuleResult.model_validate(coerced)
    if result.contract_version != CONTRACT_VERSION:
        raise ValueError(
            f"Module '{expected_module.value}' returned unsupported contract_version '{result.contract_version}'"
        )
    if result.module_name != expected_module.value:
        raise ValueError(
            f"Module '{expected_module.value}' returned mismatched module_name '{result.module_name}'"
        )
    return result
