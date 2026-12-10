"""Unit tests for mandatory policies (POL-001..POL-005) and fusion classification."""

from __future__ import annotations

import json
from pathlib import Path

from backend.context_loader import select_context_for_submission
from backend.fusion import fuse_results
from backend.orchestrator import run_all_modules
from backend.schemas import (
    CONTRACT_VERSION,
    AnalysisContext,
    ExecutionMode,
    Finding,
    FindingCode,
    FindingStatus,
    ModuleName,
    ModuleResult,
    ModuleStatus,
    OverallOutcome,
    Severity,
)
from backend.stubs import get_stub_registry
from backend.validation import validate_submission

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _load_fixture_submission(name: str):
    data = json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))
    return validate_submission(data["submission"]), data["expected"]


def _clean_module(mod: ModuleName, findings=None, status=ModuleStatus.COMPLETED, missing=None) -> ModuleResult:
    return ModuleResult(
        contract_version=CONTRACT_VERSION,
        module_name=mod,
        status=status,
        findings=findings or [],
        evidence=[],
        missing_information=missing or [],
        model_metadata=None,
    )


def _all_clean_results(**overrides: ModuleResult) -> list[ModuleResult]:
    order = [
        ModuleName.MESSAGE_INTELLIGENCE,
        ModuleName.SENDER_INTELLIGENCE,
        ModuleName.TECHNICAL_INTELLIGENCE,
        ModuleName.BEHAVIOURAL_INTELLIGENCE,
        ModuleName.FINANCIAL_INTELLIGENCE,
    ]
    return [overrides.get(m, _clean_module(m)) for m in order]


def test_isolated_stubs_match_all_five_canonical_fixtures() -> None:
    stub_reg = get_stub_registry()
    for fname in ["01_otp.json", "02_new_beneficiary.json", "03_duplicate.json", "04_mailbox_session.json", "05_benign.json"]:
        sub, exp = _load_fixture_submission(fname)
        ctx = select_context_for_submission(sub)
        mod_results = run_all_modules(sub, ctx, registry=stub_reg)
        report = fuse_results(sub, ctx, mod_results)

        assert report.overall_outcome == exp["overall_outcome"]
        assert report.policy_triggers == exp["policy_triggers"]
        assert report.risk_score is None
        assert report.risk_score_scale is None
        assert report.is_synthetic_demo is True


def test_pol_001_cannot_be_suppressed_by_reassuring_sender() -> None:
    sub, _ = _load_fixture_submission("02_new_beneficiary.json")
    ctx = select_context_for_submission(sub)
    results = _all_clean_results(
        **{
            ModuleName.SENDER_INTELLIGENCE: _clean_module(
                ModuleName.SENDER_INTELLIGENCE,
                findings=[
                    Finding(
                        finding_id="SND-1",
                        code=FindingCode.ORG_DOMAIN_MISMATCH,
                        title="Domain aligned",
                        severity=Severity.INFO,
                        status=FindingStatus.PASS,
                        summary="Authoritative domain matches.",
                    )
                ],
            ),
            ModuleName.FINANCIAL_INTELLIGENCE: _clean_module(
                ModuleName.FINANCIAL_INTELLIGENCE,
                findings=[
                    Finding(
                        finding_id="FIN-1",
                        code=FindingCode.NEW_BENEFICIARY,
                        title="Unverified beneficiary",
                        severity=Severity.HIGH,
                        status=FindingStatus.FAIL,
                        summary="Unverified beneficiary change.",
                    )
                ],
            ),
        }
    )
    report = fuse_results(sub, ctx, results)
    assert report.policy_triggers == ["POL-001"]
    assert report.overall_outcome == OverallOutcome.REVIEW_REQUIRED.value


def test_pol_002_cannot_be_suppressed_by_ham_classification() -> None:
    sub, _ = _load_fixture_submission("01_otp.json")
    ctx = select_context_for_submission(sub)
    results = _all_clean_results(
        **{
            ModuleName.MESSAGE_INTELLIGENCE: _clean_module(
                ModuleName.MESSAGE_INTELLIGENCE,
                findings=[
                    Finding(
                        finding_id="MSG-1",
                        code=FindingCode.SECRET_DISCLOSURE_REQUEST,
                        title="OTP request",
                        severity=Severity.CRITICAL,
                        status=FindingStatus.FAIL,
                        summary="Requests OTP.",
                    ),
                    Finding(
                        finding_id="MSG-2",
                        code=FindingCode.MESSAGE_CLASSIFIED_SUSPICIOUS,
                        title="Classifier ham",
                        severity=Severity.INFO,
                        status=FindingStatus.PASS,
                        summary="Classifier predicted ham.",
                    ),
                ],
            )
        }
    )
    report = fuse_results(sub, ctx, results)
    assert report.policy_triggers == ["POL-002"]
    assert report.overall_outcome == OverallOutcome.HIGH_RISK.value


def test_two_high_from_distinct_modules_is_high_risk_vs_same_module_review_required() -> None:
    sub, _ = _load_fixture_submission("04_mailbox_session.json")
    ctx = select_context_for_submission(sub)

    # Same module (behavioural) -> REVIEW_REQUIRED
    same_mod = _all_clean_results(
        **{
            ModuleName.BEHAVIOURAL_INTELLIGENCE: _clean_module(
                ModuleName.BEHAVIOURAL_INTELLIGENCE,
                findings=[
                    Finding(
                        finding_id="BEH-1",
                        code=FindingCode.SUSPICIOUS_FORWARDING_RULE,
                        title="Rule",
                        severity=Severity.HIGH,
                        status=FindingStatus.FAIL,
                        summary="External forwarding.",
                        timestamp="2026-12-10T09:00:00Z",
                    ),
                    Finding(
                        finding_id="BEH-2",
                        code=FindingCode.ANOMALOUS_SESSION,
                        title="Session",
                        severity=Severity.HIGH,
                        status=FindingStatus.FAIL,
                        summary="New device.",
                        timestamp="2026-12-10T09:05:00Z",
                    ),
                ],
            )
        }
    )
    rep_same = fuse_results(sub, ctx, same_mod)
    assert rep_same.overall_outcome == OverallOutcome.REVIEW_REQUIRED.value
    assert rep_same.policy_triggers == ["POL-005"]

    # Two distinct modules (sender + financial) -> HIGH_RISK and sorted policies POL-001, POL-003
    diff_mod = _all_clean_results(
        **{
            ModuleName.FINANCIAL_INTELLIGENCE: _clean_module(
                ModuleName.FINANCIAL_INTELLIGENCE,
                findings=[
                    Finding(
                        finding_id="FIN-1",
                        code=FindingCode.NEW_BENEFICIARY,
                        title="New beneficiary",
                        severity=Severity.HIGH,
                        status=FindingStatus.FAIL,
                        summary="Unverified.",
                    )
                ],
            ),
            ModuleName.SENDER_INTELLIGENCE: _clean_module(
                ModuleName.SENDER_INTELLIGENCE,
                findings=[
                    Finding(
                        finding_id="SND-1",
                        code=FindingCode.ORG_DOMAIN_MISMATCH,
                        title="Domain mismatch",
                        severity=Severity.HIGH,
                        status=FindingStatus.FAIL,
                        summary="Mismatch.",
                    )
                ],
            ),
        }
    )
    rep_diff = fuse_results(sub, ctx, diff_mod)
    assert rep_diff.overall_outcome == OverallOutcome.HIGH_RISK.value
    assert rep_diff.policy_triggers == ["POL-001", "POL-003"]


def test_unknown_does_not_count_as_fail_and_missing_optional_headers_stays_low_risk() -> None:
    sub, _ = _load_fixture_submission("05_benign.json")
    ctx = select_context_for_submission(sub)
    results = _all_clean_results(
        **{
            ModuleName.TECHNICAL_INTELLIGENCE: _clean_module(
                ModuleName.TECHNICAL_INTELLIGENCE,
                status=ModuleStatus.PARTIAL,
                findings=[
                    Finding(
                        finding_id="TECH-1",
                        code=FindingCode.AUTH_HEADERS_MISSING,
                        title="Headers missing",
                        severity=Severity.INFO,
                        status=FindingStatus.UNKNOWN,
                        summary="Optional headers absent.",
                    )
                ],
                missing=["Raw email headers were not supplied."],
            )
        }
    )
    report = fuse_results(sub, ctx, results)
    assert report.overall_outcome == OverallOutcome.LOW_RISK.value
    assert report.policy_triggers == []


def test_missing_critical_evidence_triggers_review_required() -> None:
    sub, _ = _load_fixture_submission("05_benign.json")
    # Claimed org + email sender, but organization_reference_data is None (unavailable)
    ctx = AnalysisContext(
        mailbox_events=None,
        session_events=None,
        erp_master_data_events=None,
        payment_history=None,
        organization_reference_data=None,
        execution_mode=ExecutionMode.DEMO,
    )
    results = _all_clean_results()
    report = fuse_results(sub, ctx, results)
    assert report.overall_outcome == OverallOutcome.REVIEW_REQUIRED.value
