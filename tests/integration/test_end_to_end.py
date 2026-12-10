"""End-to-end integration tests executing all 5 canonical fixtures through real M1 & M2 modules."""

from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient

from backend.api import create_app
from backend.schemas import REGISTRY_MODULE_ORDER

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def test_all_five_canonical_demos_end_to_end_real_modules() -> None:
    client = TestClient(create_app())
    fixture_files = sorted(FIXTURES_DIR.glob("0*.json"))
    assert len(fixture_files) == 5

    for path in fixture_files:
        fixture = json.loads(path.read_text(encoding="utf-8"))
        sub = fixture["submission"]
        expected = fixture["expected"]

        resp = client.post("/api/v1/analyze", json=sub)
        assert resp.status_code == 200, f"{path.name} failed with {resp.status_code}: {resp.text}"
        report = resp.json()

        assert report["contract_version"] == "1.1"
        assert report["submission_id"] == sub["submission_id"]
        assert report["overall_outcome"] == expected["overall_outcome"], f"Mismatch in {path.name}"
        assert report["policy_triggers"] == expected["policy_triggers"], f"Policy mismatch in {path.name}"
        assert report["risk_score"] is None
        assert report["risk_score_scale"] is None
        assert report["is_synthetic_demo"] is expected["is_synthetic_demo"]

        # All 5 modules in exact registry order
        assert [m["module_name"] for m in report["module_results"]] == [
            m.value for m in REGISTRY_MODULE_ORDER
        ]

        # Required FAIL and UNKNOWN codes present
        fail_codes = {f["code"] for f in report["findings"] if f["status"] == "FAIL"}
        unknown_codes = {f["code"] for f in report["findings"] if f["status"] == "UNKNOWN"}
        for req_fail in expected["required_fail_codes"]:
            assert req_fail in fail_codes, f"{path.name} missing required FAIL code {req_fail}"
        for req_unk in expected["required_unknown_codes"]:
            assert req_unk in unknown_codes, f"{path.name} missing required UNKNOWN code {req_unk}"

        # Raw body should never be echoed in rationale or finding summaries
        raw_body = (sub["content"].get("body") or "").strip()
        if raw_body:
            for item in report["rationale"]:
                assert raw_body not in item
            for f in report["findings"]:
                assert raw_body not in f["summary"]
