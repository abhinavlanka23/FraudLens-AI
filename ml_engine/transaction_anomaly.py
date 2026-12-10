"""Internal financial helper: beneficiary verification, duplicate invoice, and anomaly baselines.

Owned by Member 1 (internal helper for ``ml_engine/financial_analyzer.py``).
Implements Contract v1.1 Sections D1 & D2:
1. Beneficiary verification (Section D1)
2. Duplicate invoice check (Section D2)
3. Vendor-relative amount & 7-day frequency anomaly baselines (Section D2)

All event timestamps strictly exclude future events (``occurred_at > submitted_at``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import statistics
from typing import Any, Optional, Sequence

from ml_engine.schemas_m1 import (
    ErpEventType,
    ErpMasterDataEvent,
    FindingStatus,
    PaymentRecord,
    PaymentStatus,
    TriState,
)


MIN_PAID_HISTORY_FOR_AMOUNT_BASELINE = 5
ROBUST_Z_THRESHOLD = 3.5
MAD_SCALE_CONSTANT = 0.6745
MAD_ZERO_REL_THRESHOLD = 0.50
FREQUENCY_LOOKBACK_DAYS = 7
FREQUENCY_PRIOR_WINDOWS = 4
FREQUENCY_MIN_COUNT = 3
FREQUENCY_MEDIAN_MULTIPLIER = 2.0

_ACTIVE_DUPLICATE_STATUSES = frozenset(
    {
        PaymentStatus.REQUESTED.value,
        PaymentStatus.APPROVED.value,
        PaymentStatus.PAID.value,
    }
)

_VERIFICATION_EVENT_TYPES = frozenset(
    {
        ErpEventType.BENEFICIARY_ADDED.value,
        ErpEventType.BENEFICIARY_BANK_DETAILS_CHANGED.value,
    }
)

_INVALIDATING_EVENT_TYPES = frozenset(
    {
        ErpEventType.BENEFICIARY_ADDED.value,
        ErpEventType.BENEFICIARY_BANK_DETAILS_CHANGED.value,
        ErpEventType.BENEFICIARY_DISABLED.value,
    }
)


class ConflictingPaymentHistoryError(ValueError):
    """Raised when payment_history contains conflicting records with the same payment_id."""


@dataclass(frozen=True)
class BeneficiaryVerificationResult:
    """Result of Section D1 beneficiary verification evaluation."""

    status: str  # PASS | FAIL | UNKNOWN
    summary: str
    observed_value: Any
    expected_or_baseline: Any
    source_reference: Optional[str]
    timestamp: Optional[str]
    evidence_records: tuple[ErpMasterDataEvent, ...]
    missing_information: list[str]


@dataclass(frozen=True)
class DuplicateInvoiceResult:
    """Result of Section D2 duplicate invoice detection."""

    status: str  # PASS | FAIL | UNKNOWN
    summary: str
    observed_value: Any
    expected_or_baseline: Any
    source_reference: Optional[str]
    timestamp: Optional[str]
    matched_records: tuple[PaymentRecord, ...]
    missing_information: list[str]


@dataclass(frozen=True)
class AmountAnomalyResult:
    """Result of Section D2 vendor-relative amount or frequency baseline checks."""

    status: str  # PASS | FAIL | UNKNOWN
    code: str  # AMOUNT_ANOMALY | INSUFFICIENT_HISTORY
    summary: str
    observed_value: Any
    expected_or_baseline: Any
    source_reference: Optional[str]
    timestamp: Optional[str]
    evidence_records: tuple[PaymentRecord, ...]
    missing_information: list[str]


def _is_valid_verification_event(
    event: ErpMasterDataEvent, submitted_at: datetime
) -> bool:
    """Contract Section D1 validity check for supplied out-of-band audit assertions."""
    if event.event_type not in _VERIFICATION_EVENT_TYPES:
        return False
    if event.independently_verified != TriState.YES.value:
        return False
    if event.verification_method != "out_of_band_known_contact":
        return False
    if not event.verification_reference or not event.verification_reference.strip():
        return False
    if not event.new_value_reference or not event.new_value_reference.strip():
        return False
    verified_dt = event.verified_at_dt
    if verified_dt is None:
        return False
    if not (event.occurred_at_dt <= verified_dt <= submitted_at):
        return False
    return True


def verify_beneficiary(
    vendor_id: Optional[str],
    requested_beneficiary_id: Optional[str],
    submitted_at: datetime,
    erp_events: Optional[Sequence[ErpMasterDataEvent]],
) -> BeneficiaryVerificationResult:
    """Evaluate Section D1 beneficiary verification against ERP master data."""
    if not vendor_id or not vendor_id.strip():
        return BeneficiaryVerificationResult(
            status=FindingStatus.UNKNOWN.value,
            summary="Vendor ID is missing; beneficiary cannot be verified.",
            observed_value=requested_beneficiary_id,
            expected_or_baseline=None,
            source_reference=None,
            timestamp=None,
            evidence_records=(),
            missing_information=["vendor_id is missing for beneficiary verification."],
        )

    if not requested_beneficiary_id or not requested_beneficiary_id.strip():
        return BeneficiaryVerificationResult(
            status=FindingStatus.UNKNOWN.value,
            summary="Requested beneficiary_id is missing; cannot verify against ERP state.",
            observed_value=None,
            expected_or_baseline=None,
            source_reference=None,
            timestamp=None,
            evidence_records=(),
            missing_information=[
                "beneficiary_id is missing for beneficiary verification."
            ],
        )

    if erp_events is None:
        return BeneficiaryVerificationResult(
            status=FindingStatus.UNKNOWN.value,
            summary="ERP master data source was not supplied.",
            observed_value=requested_beneficiary_id,
            expected_or_baseline=None,
            source_reference=None,
            timestamp=None,
            evidence_records=(),
            missing_information=["ERP master data source not supplied."],
        )

    # Filter by vendor_id, field_name == 'beneficiary_id', and occurred_at <= submitted_at
    relevant = [
        ev
        for ev in erp_events
        if ev.vendor_id == vendor_id
        and ev.field_name == "beneficiary_id"
        and ev.occurred_at_dt <= submitted_at
    ]
    relevant.sort(key=lambda ev: (ev.occurred_at_dt, ev.event_id))

    valid_verified = [
        ev for ev in relevant if _is_valid_verification_event(ev, submitted_at)
    ]

    if valid_verified:
        latest_verified_dt = max(
            ev.verified_at_dt for ev in valid_verified if ev.verified_at_dt is not None
        )
        same_time_records = [
            ev for ev in valid_verified if ev.verified_at_dt == latest_verified_dt
        ]
        distinct_values = {ev.new_value_reference for ev in same_time_records}
        if len(distinct_values) > 1:
            return BeneficiaryVerificationResult(
                status=FindingStatus.UNKNOWN.value,
                summary=(
                    "Conflicting ERP beneficiary verification assertions share the "
                    "same latest verified_at timestamp."
                ),
                observed_value=requested_beneficiary_id,
                expected_or_baseline=None,
                source_reference=None,
                timestamp=same_time_records[-1].verified_at,
                evidence_records=tuple(same_time_records),
                missing_information=[
                    "Conflicting same-time verified beneficiary records in ERP history."
                ],
            )

        same_time_records.sort(key=lambda ev: (ev.occurred_at_dt, ev.event_id))
        baseline_event = same_time_records[-1]
        verified_id = baseline_event.new_value_reference

        # Any later change or disable after baseline_event invalidates the prior state,
        # even if a subsequent unverified event reverts back to the same beneficiary_id.
        later_events = [
            ev
            for ev in relevant
            if ev.event_id != baseline_event.event_id
            and ev.event_type in _INVALIDATING_EVENT_TYPES
            and (ev.occurred_at_dt, ev.event_id)
            > (baseline_event.occurred_at_dt, baseline_event.event_id)
            and not _is_valid_verification_event(ev, submitted_at)
        ]

        if later_events:
            latest_change = later_events[-1]
            return BeneficiaryVerificationResult(
                status=FindingStatus.FAIL.value,
                summary=(
                    "A beneficiary change or disable event occurred after the last "
                    "verified baseline without independent out-of-band verification."
                ),
                observed_value=requested_beneficiary_id,
                expected_or_baseline=verified_id,
                source_reference=latest_change.source_reference,
                timestamp=latest_change.occurred_at,
                evidence_records=(latest_change,),
                missing_information=["Independent verification result not supplied."],
            )

        if requested_beneficiary_id != verified_id:
            return BeneficiaryVerificationResult(
                status=FindingStatus.FAIL.value,
                summary="Requested beneficiary differs from verified ERP baseline.",
                observed_value=requested_beneficiary_id,
                expected_or_baseline=verified_id,
                source_reference=baseline_event.source_reference,
                timestamp=baseline_event.verified_at,
                evidence_records=(baseline_event,),
                missing_information=[],
            )

        return BeneficiaryVerificationResult(
            status=FindingStatus.PASS.value,
            summary="Requested beneficiary matches verified ERP baseline with no later unverified change.",
            observed_value=requested_beneficiary_id,
            expected_or_baseline=verified_id,
            source_reference=baseline_event.source_reference,
            timestamp=baseline_event.verified_at,
            evidence_records=(baseline_event,),
            missing_information=[],
        )

    # No verified baseline exists: FAIL if an unverified event adds/changes requested beneficiary
    unverified_matches = [
        ev
        for ev in relevant
        if ev.event_type in _VERIFICATION_EVENT_TYPES
        and ev.new_value_reference == requested_beneficiary_id
    ]
    if unverified_matches:
        latest_match = unverified_matches[-1]
        return BeneficiaryVerificationResult(
            status=FindingStatus.FAIL.value,
            summary=(
                "Requested beneficiary was added or changed in ERP without "
                "independent out-of-band verification."
            ),
            observed_value=requested_beneficiary_id,
            expected_or_baseline=None,
            source_reference=latest_match.source_reference,
            timestamp=latest_match.occurred_at,
            evidence_records=(latest_match,),
            missing_information=["Independent verification result not supplied."],
        )

    return BeneficiaryVerificationResult(
        status=FindingStatus.UNKNOWN.value,
        summary="No verified ERP beneficiary baseline is available for this vendor.",
        observed_value=requested_beneficiary_id,
        expected_or_baseline=None,
        source_reference=None,
        timestamp=None,
        evidence_records=(),
        missing_information=["Verified beneficiary baseline not supplied."],
    )


def deduplicate_payment_history(
    payment_history: Sequence[PaymentRecord],
) -> list[PaymentRecord]:
    """Deduplicate identical PaymentRecord entries; reject conflicting duplicate payment_ids."""
    seen: dict[str, PaymentRecord] = {}
    for rec in payment_history:
        existing = seen.get(rec.payment_id)
        if existing is None:
            seen[rec.payment_id] = rec
            continue
        if existing != rec:
            raise ConflictingPaymentHistoryError(
                f"Conflicting duplicate payment_id={rec.payment_id!r} in payment_history."
            )
    return list(seen.values())


def check_duplicate_invoice(
    vendor_id: Optional[str],
    invoice_id: Optional[str],
    currency: Optional[str],
    amount_minor: Optional[int],
    claimed_transaction_id: Optional[str],
    submitted_at: datetime,
    payment_history: Optional[Sequence[PaymentRecord]],
) -> DuplicateInvoiceResult:
    """Evaluate Section D2 duplicate invoice check against prior payment history."""
    if payment_history is None:
        return DuplicateInvoiceResult(
            status=FindingStatus.UNKNOWN.value,
            summary="Payment history source was not supplied; cannot check duplicate invoices.",
            observed_value=None,
            expected_or_baseline=None,
            source_reference=None,
            timestamp=None,
            matched_records=(),
            missing_information=["Payment history source not supplied."],
        )

    missing_fields = [
        name
        for name, val in (
            ("vendor_id", vendor_id),
            ("invoice_id", invoice_id),
            ("currency", currency),
            ("amount_minor", amount_minor),
        )
        if val is None or (isinstance(val, str) and not val.strip())
    ]
    if missing_fields:
        return DuplicateInvoiceResult(
            status=FindingStatus.UNKNOWN.value,
            summary=(
                "Required financial fields are missing for duplicate invoice check: "
                f"{', '.join(missing_fields)}."
            ),
            observed_value=None,
            expected_or_baseline=None,
            source_reference=None,
            timestamp=None,
            matched_records=(),
            missing_information=[
                f"Missing required field(s) for duplicate invoice check: {', '.join(missing_fields)}."
            ],
        )

    assert vendor_id is not None and invoice_id is not None and currency is not None and amount_minor is not None

    deduped = deduplicate_payment_history(payment_history)
    target_key = (vendor_id, invoice_id.strip().upper(), currency, amount_minor)

    matches = [
        rec
        for rec in deduped
        if rec.occurred_at_dt <= submitted_at
        and rec.status in _ACTIVE_DUPLICATE_STATUSES
        and (claimed_transaction_id is None or rec.payment_id != claimed_transaction_id)
        and (
            rec.vendor_id,
            rec.invoice_id.strip().upper(),
            rec.currency,
            rec.amount_minor,
        )
        == target_key
    ]
    matches.sort(key=lambda r: (r.occurred_at_dt, r.payment_id))

    if matches:
        first = matches[0]
        return DuplicateInvoiceResult(
            status=FindingStatus.FAIL.value,
            summary=(
                "Duplicate invoice request or possible duplicate payment matched "
                "prior REQUESTED/APPROVED/PAID record(s)."
            ),
            observed_value={
                "vendor_id": vendor_id,
                "invoice_id": invoice_id.strip().upper(),
                "currency": currency,
                "amount_minor": amount_minor,
                "matched_payment_ids": [m.payment_id for m in matches],
                "matched_statuses": [m.status for m in matches],
            },
            expected_or_baseline="No prior active payment matching (vendor_id, invoice_id, currency, amount_minor)",
            source_reference=first.source_reference,
            timestamp=first.occurred_at,
            matched_records=tuple(matches),
            missing_information=[],
        )

    return DuplicateInvoiceResult(
        status=FindingStatus.PASS.value,
        summary="No prior matching REQUESTED/APPROVED/PAID invoice record found.",
        observed_value={
            "vendor_id": vendor_id,
            "invoice_id": invoice_id.strip().upper(),
            "currency": currency,
            "amount_minor": amount_minor,
            "matched_payment_ids": [],
        },
        expected_or_baseline="No prior active payment matching (vendor_id, invoice_id, currency, amount_minor)",
        source_reference=None,
        timestamp=None,
        matched_records=(),
        missing_information=[],
    )


def evaluate_amount_anomaly(
    vendor_id: Optional[str],
    currency: Optional[str],
    amount_minor: Optional[int],
    submitted_at: datetime,
    payment_history: Optional[Sequence[PaymentRecord]],
    *,
    claimed_transaction_id: Optional[str] = None,
) -> AmountAnomalyResult:
    """Evaluate Section D2 vendor-relative median/MAD amount anomaly baseline."""
    if payment_history is None:
        return AmountAnomalyResult(
            status=FindingStatus.UNKNOWN.value,
            code="INSUFFICIENT_HISTORY",
            summary="Payment history source was not supplied for amount baseline.",
            observed_value={"metric": "amount", "prior_paid_count": 0},
            expected_or_baseline={"min_paid_payments": MIN_PAID_HISTORY_FOR_AMOUNT_BASELINE},
            source_reference=None,
            timestamp=None,
            evidence_records=(),
            missing_information=["Payment history source not supplied for amount baseline."],
        )

    missing_fields = [
        name
        for name, val in (
            ("vendor_id", vendor_id),
            ("currency", currency),
            ("amount_minor", amount_minor),
        )
        if val is None or (isinstance(val, str) and not val.strip())
    ]
    if missing_fields:
        return AmountAnomalyResult(
            status=FindingStatus.UNKNOWN.value,
            code="INSUFFICIENT_HISTORY",
            summary=(
                "Missing required fields for amount anomaly check: "
                f"{', '.join(missing_fields)}."
            ),
            observed_value={"metric": "amount"},
            expected_or_baseline={"min_paid_payments": MIN_PAID_HISTORY_FOR_AMOUNT_BASELINE},
            source_reference=None,
            timestamp=None,
            evidence_records=(),
            missing_information=[
                f"Missing required field(s) for amount anomaly check: {', '.join(missing_fields)}."
            ],
        )

    assert vendor_id is not None and currency is not None and amount_minor is not None

    deduped = deduplicate_payment_history(payment_history)
    paid_records = [
        rec
        for rec in deduped
        if rec.occurred_at_dt <= submitted_at
        and rec.status == PaymentStatus.PAID.value
        and rec.vendor_id == vendor_id
        and rec.currency == currency
        and (claimed_transaction_id is None or rec.payment_id != claimed_transaction_id)
    ]
    paid_records.sort(key=lambda r: (r.occurred_at_dt, r.payment_id))

    if len(paid_records) < MIN_PAID_HISTORY_FOR_AMOUNT_BASELINE:
        return AmountAnomalyResult(
            status=FindingStatus.UNKNOWN.value,
            code="INSUFFICIENT_HISTORY",
            summary=(
                f"Only {len(paid_records)} prior PAID payment(s) found for vendor "
                f"{vendor_id} ({currency}); at least {MIN_PAID_HISTORY_FOR_AMOUNT_BASELINE} required."
            ),
            observed_value={
                "metric": "amount",
                "prior_paid_count": len(paid_records),
                "required_min_count": MIN_PAID_HISTORY_FOR_AMOUNT_BASELINE,
            },
            expected_or_baseline={"min_paid_payments": MIN_PAID_HISTORY_FOR_AMOUNT_BASELINE},
            source_reference=None,
            timestamp=None,
            evidence_records=tuple(paid_records),
            missing_information=[
                f"Insufficient prior PAID payment history for vendor {vendor_id} ({currency}): "
                f"found {len(paid_records)}, require at least {MIN_PAID_HISTORY_FOR_AMOUNT_BASELINE}."
            ],
        )

    amounts = [rec.amount_minor for rec in paid_records]
    med = float(statistics.median(amounts))

    if med == 0.0:
        return AmountAnomalyResult(
            status=FindingStatus.UNKNOWN.value,
            code="AMOUNT_ANOMALY",
            summary="Vendor historical PAID median amount is zero; relative deviation is undefined.",
            observed_value={
                "metric": "amount",
                "amount_minor": amount_minor,
                "currency": currency,
                "prior_paid_count": len(paid_records),
            },
            expected_or_baseline={"median_minor": 0.0},
            source_reference=paid_records[-1].source_reference,
            timestamp=paid_records[-1].occurred_at,
            evidence_records=tuple(paid_records),
            missing_information=["Vendor historical PAID median amount is zero."],
        )

    mad = float(statistics.median([abs(a - med) for a in amounts]))
    if mad == 0.0:
        rel_deviation = abs(amount_minor - med) / med
        is_anomaly = rel_deviation > MAD_ZERO_REL_THRESHOLD
        robust_z: Optional[float] = None
    else:
        rel_deviation = abs(amount_minor - med) / med
        robust_z = MAD_SCALE_CONSTANT * abs(amount_minor - med) / mad
        is_anomaly = robust_z > ROBUST_Z_THRESHOLD

    obs = {
        "metric": "amount",
        "amount_minor": amount_minor,
        "currency": currency,
        "robust_z": round(robust_z, 6) if robust_z is not None else None,
        "relative_deviation": round(rel_deviation, 6),
    }
    baseline = {
        "median_minor": med,
        "mad": mad,
        "prior_paid_count": len(paid_records),
        "robust_z_threshold": ROBUST_Z_THRESHOLD,
        "mad_zero_relative_threshold": MAD_ZERO_REL_THRESHOLD,
    }

    if is_anomaly:
        return AmountAnomalyResult(
            status=FindingStatus.FAIL.value,
            code="AMOUNT_ANOMALY",
            summary=(
                "Requested payment amount deviates significantly from vendor-specific "
                "PAID median/MAD baseline (heuristic anomaly indicator, not proof of fraud)."
            ),
            observed_value=obs,
            expected_or_baseline=baseline,
            source_reference=paid_records[-1].source_reference,
            timestamp=paid_records[-1].occurred_at,
            evidence_records=tuple(paid_records),
            missing_information=[],
        )

    return AmountAnomalyResult(
        status=FindingStatus.PASS.value,
        code="AMOUNT_ANOMALY",
        summary="Requested payment amount is within vendor-specific PAID median/MAD baseline.",
        observed_value=obs,
        expected_or_baseline=baseline,
        source_reference=paid_records[-1].source_reference,
        timestamp=paid_records[-1].occurred_at,
        evidence_records=tuple(paid_records),
        missing_information=[],
    )


def evaluate_frequency_anomaly(
    vendor_id: Optional[str],
    submitted_at: datetime,
    payment_history: Optional[Sequence[PaymentRecord]],
    *,
    claimed_transaction_id: Optional[str] = None,
) -> AmountAnomalyResult:
    """Evaluate Section D2 7-day payment frequency against 4 preceding 7-day windows."""
    if payment_history is None:
        return AmountAnomalyResult(
            status=FindingStatus.UNKNOWN.value,
            code="INSUFFICIENT_HISTORY",
            summary="Payment history source was not supplied for frequency baseline.",
            observed_value={"metric": "frequency"},
            expected_or_baseline={"prior_windows": FREQUENCY_PRIOR_WINDOWS},
            source_reference=None,
            timestamp=None,
            evidence_records=(),
            missing_information=[
                "Payment history source not supplied for frequency baseline."
            ],
        )

    if not vendor_id or not vendor_id.strip():
        return AmountAnomalyResult(
            status=FindingStatus.UNKNOWN.value,
            code="INSUFFICIENT_HISTORY",
            summary="vendor_id is missing for frequency baseline check.",
            observed_value={"metric": "frequency"},
            expected_or_baseline={"prior_windows": FREQUENCY_PRIOR_WINDOWS},
            source_reference=None,
            timestamp=None,
            evidence_records=(),
            missing_information=["vendor_id is missing for frequency baseline check."],
        )

    deduped = deduplicate_payment_history(payment_history)
    vendor_payments = [
        rec
        for rec in deduped
        if rec.occurred_at_dt <= submitted_at
        and rec.vendor_id == vendor_id
        and rec.status in _ACTIVE_DUPLICATE_STATUSES
        and (claimed_transaction_id is None or rec.payment_id != claimed_transaction_id)
    ]

    window_delta = timedelta(days=FREQUENCY_LOOKBACK_DAYS)
    current_start = submitted_at - window_delta
    current_window_recs = [
        rec
        for rec in vendor_payments
        if current_start < rec.occurred_at_dt <= submitted_at
    ]
    current_count = len(current_window_recs)

    prior_counts: list[int] = []
    for idx in range(1, FREQUENCY_PRIOR_WINDOWS + 1):
        w_end = submitted_at - timedelta(days=FREQUENCY_LOOKBACK_DAYS * idx)
        w_start = submitted_at - timedelta(days=FREQUENCY_LOOKBACK_DAYS * (idx + 1))
        cnt = sum(
            1
            for rec in vendor_payments
            if w_start < rec.occurred_at_dt <= w_end
        )
        prior_counts.append(cnt)

    prior_median = float(statistics.median(prior_counts))
    if prior_median <= 0.0:
        return AmountAnomalyResult(
            status=FindingStatus.UNKNOWN.value,
            code="INSUFFICIENT_HISTORY",
            summary=(
                "No positive 7-day payment frequency baseline across the four "
                "preceding non-overlapping 7-day windows."
            ),
            observed_value={
                "metric": "frequency",
                "current_7d_count": current_count,
                "prior_window_counts": prior_counts,
            },
            expected_or_baseline={
                "prior_window_median": prior_median,
                "prior_windows": FREQUENCY_PRIOR_WINDOWS,
            },
            source_reference=None,
            timestamp=None,
            evidence_records=(),
            missing_information=[
                f"Insufficient preceding 7-day frequency baseline for vendor {vendor_id}."
            ],
        )

    is_anomaly = (
        current_count > (FREQUENCY_MEDIAN_MULTIPLIER * prior_median)
        and current_count >= FREQUENCY_MIN_COUNT
    )
    obs = {
        "metric": "frequency",
        "current_7d_count": current_count,
        "prior_window_counts": prior_counts,
    }
    baseline = {
        "prior_window_median": prior_median,
        "multiplier_threshold": FREQUENCY_MEDIAN_MULTIPLIER,
        "min_count_threshold": FREQUENCY_MIN_COUNT,
    }
    latest_ref = (
        max(current_window_recs, key=lambda r: (r.occurred_at_dt, r.payment_id))
        if current_window_recs
        else None
    )

    if is_anomaly:
        return AmountAnomalyResult(
            status=FindingStatus.FAIL.value,
            code="AMOUNT_ANOMALY",
            summary=(
                "Recent 7-day payment frequency exceeds 2x the preceding 4-window "
                "median and minimum count threshold (heuristic anomaly indicator)."
            ),
            observed_value=obs,
            expected_or_baseline=baseline,
            source_reference=latest_ref.source_reference if latest_ref else None,
            timestamp=latest_ref.occurred_at if latest_ref else None,
            evidence_records=tuple(current_window_recs),
            missing_information=[],
        )

    return AmountAnomalyResult(
        status=FindingStatus.PASS.value,
        code="AMOUNT_ANOMALY",
        summary="Recent 7-day payment frequency is within the preceding 4-window baseline.",
        observed_value=obs,
        expected_or_baseline=baseline,
        source_reference=latest_ref.source_reference if latest_ref else None,
        timestamp=latest_ref.occurred_at if latest_ref else None,
        evidence_records=tuple(current_window_recs),
        missing_information=[],
    )
