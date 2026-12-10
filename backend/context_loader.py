"""Local AnalysisContext selection and future-event filtering for FraudLens AI v1.1.

Owned by Member 3.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.schemas import (
    AnalysisContext,
    ExecutionMode,
    Submission,
)
from backend.validation import validate_analysis_context

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"

_DEMO_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "DEMO-01": {
        "title": "01 — OTP Disclosure Request",
        "description": "Email asking the recipient to reply with an OTP immediately.",
    },
    "DEMO-02": {
        "title": "02 — Unverified New Beneficiary",
        "description": "Genuine-looking domain sender requesting payment to an unverified beneficiary change.",
    },
    "DEMO-03": {
        "title": "03 — Duplicate Invoice Request",
        "description": "Payment request matching an already-paid invoice for the same vendor and amount.",
    },
    "DEMO-04": {
        "title": "04 — Mailbox Rule & Anomalous Session",
        "description": "External forwarding + delete rule and unfamiliar-device login linked to a payment request.",
    },
    "DEMO-05": {
        "title": "05 — Benign Message (Missing Headers)",
        "description": "Benign meeting reminder without optional email authentication headers.",
    },
}


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def exclude_future_events(context: AnalysisContext, submitted_at: str) -> AnalysisContext:
    """Exclude events whose occurred_at is strictly after submitted_at while preserving None vs []."""
    cutoff = _parse_utc(submitted_at)

    def _filter_list(items: Optional[List[Any]]) -> Optional[List[Any]]:
        if items is None:
            return None
        return [item for item in items if _parse_utc(item.occurred_at) <= cutoff]

    return AnalysisContext(
        mailbox_events=_filter_list(context.mailbox_events),
        session_events=_filter_list(context.session_events),
        erp_master_data_events=_filter_list(context.erp_master_data_events),
        payment_history=_filter_list(context.payment_history),
        organization_reference_data=context.organization_reference_data,
        execution_mode=context.execution_mode,
    )


def load_demo_fixtures(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> Dict[str, Dict[str, Any]]:
    """Load canonical 01..05 demo fixtures keyed by submission_id."""
    fixtures: Dict[str, Dict[str, Any]] = {}
    if not fixtures_dir.is_dir():
        return fixtures
    for path in sorted(fixtures_dir.glob("0*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sub = payload.get("submission", {})
        sid = sub.get("submission_id")
        if sid:
            fixtures[sid] = {
                "filename": path.name,
                "submission": sub,
                "analysis_context": payload.get("analysis_context", {}),
            }
    return fixtures


def select_context_for_submission(
    submission: Submission,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
) -> AnalysisContext:
    """Select local AnalysisContext by submission_id in demo/test mode.

    For unknown submission_id, returns unavailable context sources (all None),
    never attaching synthetic enterprise records to ordinary user submissions.
    """
    fixtures = load_demo_fixtures(fixtures_dir)
    entry = fixtures.get(submission.submission_id)
    if entry is not None:
        ctx = validate_analysis_context(entry["analysis_context"])
        return exclude_future_events(ctx, submission.submitted_at)

    return AnalysisContext(
        mailbox_events=None,
        session_events=None,
        erp_master_data_events=None,
        payment_history=None,
        organization_reference_data=None,
        execution_mode=ExecutionMode.DEMO,
    )


def list_demo_scenarios(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> List[Dict[str, Any]]:
    """Return canonical demo submissions (without expected results) for the frontend selector."""
    fixtures = load_demo_fixtures(fixtures_dir)
    scenarios: List[Dict[str, Any]] = []
    for sid, entry in sorted(fixtures.items()):
        meta = _DEMO_DESCRIPTIONS.get(sid, {"title": sid, "description": "Canonical synthetic demo scenario."})
        scenarios.append(
            {
                "submission_id": sid,
                "filename": entry["filename"],
                "title": meta["title"],
                "description": meta["description"],
                "submission": entry["submission"],
            }
        )
    return scenarios
