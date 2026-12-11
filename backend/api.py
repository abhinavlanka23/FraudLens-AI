"""FastAPI application for FraudLens AI v1.1.

Owned by Member 3. Exposes:
- POST /api/v1/analyze
- GET /api/v1/health
- GET /api/v1/demos (canonical demo submission payloads for UI selector)
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.context_loader import list_demo_scenarios, select_context_for_submission
from backend.fusion import fuse_results
from backend.orchestrator import run_all_modules
from backend.registry import RegisteredModule, load_default_registry
from backend.schemas import (
    CONTRACT_VERSION,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
)
from backend.validation import (
    InputValidationError,
    PayloadTooLargeError,
    parse_raw_json_body,
    validate_submission,
)

logger = logging.getLogger("fraudlens.api")


def _default_allowed_origins() -> List[str]:
    raw = os.getenv("FRAUDLENS_CORS_ORIGINS", "")
    if raw.strip():
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def create_app() -> FastAPI:
    app = FastAPI(
        title="FraudLens AI Backend",
        version=CONTRACT_VERSION,
        description="Explainable multi-signal fraud and financial-threat triage API (Contract v1.1).",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_default_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    app.state.ready = True
    try:
        app.state.registry = load_default_registry()
    except Exception:
        app.state.registry = None
        app.state.ready = False

    def _error_response(
        status_code: int,
        error_code: ErrorCode,
        message: str,
        field_errors: List[str] | None = None,
    ) -> JSONResponse:
        body = ErrorResponse(
            error_code=error_code,
            message=message,
            field_errors=field_errors or [],
        )
        return JSONResponse(status_code=status_code, content=body.model_dump())

    @app.get("/api/v1/health", response_model=HealthResponse)
    async def health_check() -> JSONResponse:
        if not getattr(app.state, "ready", False) or getattr(app.state, "registry", None) is None:
            payload = HealthResponse(status="unavailable", contract_version=CONTRACT_VERSION)
            return JSONResponse(status_code=503, content=payload.model_dump())
        payload = HealthResponse(status="ready", contract_version=CONTRACT_VERSION)
        return JSONResponse(status_code=200, content=payload.model_dump())

    @app.get("/api/v1/demos")
    async def get_demos() -> Dict[str, Any]:
        return {"contract_version": CONTRACT_VERSION, "scenarios": list_demo_scenarios()}

    @app.post("/api/v1/analyze")
    async def analyze_submission(request: Request) -> JSONResponse:
        # Check Content-Length header early if present
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > 1_048_576:
                    return _error_response(
                        413,
                        ErrorCode.PAYLOAD_TOO_LARGE,
                        "Request payload exceeds maximum allowed size of 1 MiB.",
                        ["body: exceeds 1048576 bytes"],
                    )
            except ValueError:
                pass

        raw_bytes = await request.body()
        try:
            raw_json = parse_raw_json_body(raw_bytes)
            submission = validate_submission(raw_json)
        except PayloadTooLargeError as exc:
            return _error_response(
                413,
                ErrorCode.PAYLOAD_TOO_LARGE,
                str(exc),
                ["body: exceeds 1048576 bytes"],
            )
        except InputValidationError as exc:
            return _error_response(
                400,
                ErrorCode.INVALID_INPUT,
                exc.message,
                exc.field_errors,
            )

        try:
            context = select_context_for_submission(submission)
            registry: List[RegisteredModule] | None = getattr(app.state, "registry", None)
            module_results = run_all_modules(submission, context, registry=registry)
            report = fuse_results(submission, context, module_results)
            logger.info(
                "Analyzed submission_id=%s channel=%s outcome=%s policies=%s",
                submission.submission_id,
                submission.channel,
                report.overall_outcome,
                report.policy_triggers,
            )
            return JSONResponse(status_code=200, content=report.model_dump())
        except Exception as exc:
            logger.error(
                "Unrecoverable internal error analyzing submission_id=%s: %s",
                submission.submission_id,
                type(exc).__name__,
            )
            return _error_response(
                500,
                ErrorCode.INTERNAL_ERROR,
                "Internal error occurred while producing analysis report.",
                [],
            )

    return app


app = create_app()
