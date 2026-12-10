# Member 1 Handoff, Integration & Judge Demo Guide (`docs/M1_HANDOFF_AND_DEMO.md`)

**Owner:** Member 1 — ML & Financial Intelligence Lead  
**Contract Version:** `1.1`  
**Owned Modules:** `message_intelligence` (`ml_engine/message_analyzer.py`), `financial_intelligence` (`ml_engine/financial_analyzer.py`)

---

## 1. Setup, Training/Evaluation & Test Commands

Member 1's ML pipeline and financial adapters run purely on the Python standard library (zero external runtime dependencies required; tested on Python `3.15.2`).

```powershell
# 1. Train from-scratch Multinomial Naive Bayes on deduplicated spam.csv,
#    tune alpha on validation split, freeze model artifact, and write evaluation report:
python -m ml_engine.evaluation

# Outputs generated:
# - data/processed/nb_spam_model_v1.json  (frozen vectorizer + NB parameters)
# - docs/M1_EVALUATION_REPORT.md          (measured metrics, confusion matrix, FP/FN error analysis)

# 2. Run all Member 1 deterministic unit & contract tests:
python -m unittest discover -s tests/unit -v
```

---

## 2. Member 3 Integration (`backend/orchestrator.py`)

Member 3's `backend/orchestrator.py` can import and call both Member 1 adapters directly using the frozen Contract `1.1` signature:

```python
from ml_engine.message_analyzer import analyze as analyze_message
from ml_engine.financial_analyzer import analyze as analyze_financial

# Works seamlessly whether submission/context are:
# - ml_engine.schemas_m1 dataclasses (Submission, AnalysisContext)
# - Member 3 Pydantic v2 / v1 models (.model_dump() / .dict())
# - arbitrary dataclasses or duck-typed objects
# - raw Contract v1.1 dicts
msg_result = analyze_message(submission, context)
fin_result = analyze_financial(submission, context)

# Serialize to plain Contract v1.1 dict (or call .model_dump()):
msg_payload = msg_result.to_dict()
fin_payload = fin_result.to_dict()
```

**Integration Guarantees:**
- Both adapters accept `ml_engine.schemas_m1` dataclasses, raw dicts, Pydantic v2 (`model_dump`) / v1 (`dict`) models, external dataclasses, and duck-typed objects (including `Enum` values and timezone-aware `datetime` objects).
- Both adapters return a validated `ModuleResult` (`contract_version="1.1"`) with `.to_dict()` and `.model_dump()` serialization helpers.
- Member 1 emits **only** its 6 Contract `1.1` codes:
  - `message_intelligence`: `SECRET_DISCLOSURE_REQUEST` (`CRITICAL` on `FAIL`, `POL-002`), `MESSAGE_CLASSIFIED_SUSPICIOUS` (`MEDIUM` on `FAIL`)
  - `financial_intelligence`: `NEW_BENEFICIARY` (`HIGH` on `FAIL`, `POL-001`), `DUPLICATE_INVOICE` (`HIGH` on `FAIL`, `POL-004`), `AMOUNT_ANOMALY` (`MEDIUM` on `FAIL`, including `observed_value.metric="frequency"`), `INSUFFICIENT_HISTORY` (`INFO`, `UNKNOWN` only)
- No raw message text or raw headers are echoed in findings or evidence.

---

## 3. Sample `ModuleResult` JSON Outputs (Shared Demo Fixtures)

### A. `message_analyzer.analyze()` on `DEMO-01` (`data/fixtures/01_otp.json`)

```json
{
  "contract_version": "1.1",
  "module_name": "message_intelligence",
  "status": "completed",
  "findings": [
    {
      "finding_id": "MSG-001",
      "code": "SECRET_DISCLOSURE_REQUEST",
      "title": "Secret disclosure request detected",
      "severity": "CRITICAL",
      "status": "FAIL",
      "summary": "Message contains an explicit request to disclose an OTP, password, PIN, or recovery secret.",
      "observed_value": {
        "secret_types": [
          "otp"
        ],
        "matched_rules": [
          "request_verb:otp",
          "urgent_secret_request:otp"
        ]
      },
      "expected_or_baseline": "No request to disclose OTP, password, PIN, or recovery secrets",
      "source_reference": null,
      "timestamp": "2026-12-10T15:00:00Z",
      "module_confidence": null
    },
    {
      "finding_id": "MSG-002",
      "code": "MESSAGE_CLASSIFIED_SUSPICIOUS",
      "title": "Message classified as suspicious",
      "severity": "MEDIUM",
      "status": "FAIL",
      "summary": "From-scratch Multinomial Naive Bayes classifier scored message content in the spam class.",
      "observed_value": {
        "predicted_class": "spam",
        "class_scores": {
          "ham": 0.068862,
          "spam": 0.931138
        },
        "in_vocab_token_count": 5
      },
      "expected_or_baseline": "ham",
      "source_reference": "nb-spam-v1.0",
      "timestamp": "2026-12-10T15:00:00Z",
      "module_confidence": 0.931138
    }
  ],
  "evidence": [
    {
      "evidence_id": "MSG-EVD-001",
      "evidence_type": "derived",
      "description": "Rule detector matched explicit secret disclosure request pattern(s): request_verb:otp, urgent_secret_request:otp.",
      "source_type": "RULE_ENGINE",
      "source_reference": null,
      "observed_at": "2026-12-10T15:00:00Z"
    },
    {
      "evidence_id": "MSG-EVD-002",
      "evidence_type": "derived",
      "description": "Frozen Multinomial Naive Bayes (nb-spam-v1.0) classified message as 'spam' with normalized posterior score 0.9311 across 5 in-vocabulary feature(s).",
      "source_type": "ML_CLASSIFIER",
      "source_reference": "nb-spam-v1.0",
      "observed_at": "2026-12-10T15:00:00Z"
    }
  ],
  "missing_information": [],
  "model_metadata": {
    "predicted_class": "spam",
    "class_scores": {
      "ham": 0.068862,
      "spam": 0.931138
    },
    "model_version": "nb-spam-v1.0"
  }
}
```

### B. `financial_analyzer.analyze()` on `DEMO-02` (`data/fixtures/02_new_beneficiary.json`)

```json
{
  "contract_version": "1.1",
  "module_name": "financial_intelligence",
  "status": "partial",
  "findings": [
    {
      "finding_id": "FIN-001",
      "code": "NEW_BENEFICIARY",
      "title": "Unverified beneficiary change",
      "severity": "HIGH",
      "status": "FAIL",
      "summary": "A beneficiary change or disable event occurred after the last verified baseline without independent out-of-band verification.",
      "observed_value": "BEN-002",
      "expected_or_baseline": "BEN-001",
      "source_reference": "ERP-AUDIT-17",
      "timestamp": "2026-12-10T10:30:00Z",
      "module_confidence": null
    },
    {
      "finding_id": "FIN-002",
      "code": "DUPLICATE_INVOICE",
      "title": "No duplicate invoice detected",
      "severity": "INFO",
      "status": "PASS",
      "summary": "No prior matching REQUESTED/APPROVED/PAID invoice record found.",
      "observed_value": {
        "vendor_id": "VENDOR-101",
        "invoice_id": "INV-104",
        "currency": "INR",
        "amount_minor": 3200000,
        "matched_payment_ids": []
      },
      "expected_or_baseline": "No prior active payment matching (vendor_id, invoice_id, currency, amount_minor)",
      "source_reference": null,
      "timestamp": null,
      "module_confidence": null
    },
    {
      "finding_id": "FIN-003",
      "code": "INSUFFICIENT_HISTORY",
      "title": "Insufficient vendor payment history",
      "severity": "INFO",
      "status": "UNKNOWN",
      "summary": "Only 0 prior PAID payment(s) found for vendor VENDOR-101 (INR); at least 5 required.",
      "observed_value": {
        "metric": "amount",
        "prior_paid_count": 0,
        "required_min_count": 5
      },
      "expected_or_baseline": {
        "min_paid_payments": 5
      },
      "source_reference": null,
      "timestamp": null,
      "module_confidence": null
    }
  ],
  "evidence": [
    {
      "evidence_id": "FIN-EVD-001",
      "evidence_type": "synthetic",
      "description": "ERP event BENEFICIARY_BANK_DETAILS_CHANGED for vendor VENDOR-101 (field=beneficiary_id, independently_verified=unknown).",
      "source_type": "SYNTHETIC_DEMO",
      "source_reference": "ERP-AUDIT-17",
      "observed_at": "2026-12-10T10:30:00Z"
    }
  ],
  "missing_information": [
    "Independent verification result not supplied.",
    "Insufficient prior PAID payment history for vendor VENDOR-101 (INR): found 0, require at least 5.",
    "Insufficient preceding 7-day frequency baseline for vendor VENDOR-101."
  ],
  "model_metadata": null
}
```

### C. `financial_analyzer.analyze()` on `DEMO-03` (`data/fixtures/03_duplicate.json`)

```json
{
  "contract_version": "1.1",
  "module_name": "financial_intelligence",
  "status": "partial",
  "findings": [
    {
      "finding_id": "FIN-001",
      "code": "NEW_BENEFICIARY",
      "title": "Beneficiary verified against ERP baseline",
      "severity": "INFO",
      "status": "PASS",
      "summary": "Requested beneficiary matches verified ERP baseline with no later unverified change.",
      "observed_value": "BEN-001",
      "expected_or_baseline": "BEN-001",
      "source_reference": "ERP-BASE",
      "timestamp": "2026-12-01T10:00:00Z",
      "module_confidence": null
    },
    {
      "finding_id": "FIN-002",
      "code": "DUPLICATE_INVOICE",
      "title": "Duplicate invoice detected",
      "severity": "HIGH",
      "status": "FAIL",
      "summary": "Duplicate invoice request or possible duplicate payment matched prior REQUESTED/APPROVED/PAID record(s).",
      "observed_value": {
        "vendor_id": "VENDOR-101",
        "invoice_id": "INV-104",
        "currency": "INR",
        "amount_minor": 3200000,
        "matched_payment_ids": [
          "PAY-001"
        ],
        "matched_statuses": [
          "PAID"
        ]
      },
      "expected_or_baseline": "No prior active payment matching (vendor_id, invoice_id, currency, amount_minor)",
      "source_reference": "ERP-PAY-001",
      "timestamp": "2026-12-10T11:00:00Z",
      "module_confidence": null
    },
    {
      "finding_id": "FIN-003",
      "code": "INSUFFICIENT_HISTORY",
      "title": "Insufficient vendor payment history",
      "severity": "INFO",
      "status": "UNKNOWN",
      "summary": "Only 1 prior PAID payment(s) found for vendor VENDOR-101 (INR); at least 5 required.",
      "observed_value": {
        "metric": "amount",
        "prior_paid_count": 1,
        "required_min_count": 5
      },
      "expected_or_baseline": {
        "min_paid_payments": 5
      },
      "source_reference": null,
      "timestamp": null,
      "module_confidence": null
    }
  ],
  "evidence": [
    {
      "evidence_id": "FIN-EVD-001",
      "evidence_type": "synthetic",
      "description": "ERP event BENEFICIARY_ADDED for vendor VENDOR-101 (field=beneficiary_id, independently_verified=yes).",
      "source_type": "SYNTHETIC_DEMO",
      "source_reference": "ERP-BASE",
      "observed_at": "2026-12-01T09:00:00Z"
    },
    {
      "evidence_id": "FIN-EVD-002",
      "evidence_type": "synthetic",
      "description": "Payment record PAY-001 (PAID) for vendor VENDOR-101 checked for duplicate invoice matching.",
      "source_type": "SYNTHETIC_DEMO",
      "source_reference": "ERP-PAY-001",
      "observed_at": "2026-12-10T11:00:00Z"
    },
    {
      "evidence_id": "FIN-EVD-003",
      "evidence_type": "synthetic",
      "description": "Vendor VENDOR-101 (INR) PAID history baseline computed across 1 record(s).",
      "source_type": "SYNTHETIC_DEMO",
      "source_reference": "ERP-PAY-001",
      "observed_at": "2026-12-10T11:00:00Z"
    }
  ],
  "missing_information": [
    "Insufficient prior PAID payment history for vendor VENDOR-101 (INR): found 1, require at least 5.",
    "Insufficient preceding 7-day frequency baseline for vendor VENDOR-101."
  ],
  "model_metadata": null
}
```

---

## 4. Explicit Limitations (Member 1)

1. **Domain Shift (SMS Spam vs. Enterprise BEC & Local Scams):**  
   The Multinomial Naive Bayes classifier is trained exclusively on the public UCI/Kaggle SMS Spam Collection (`data/raw/spam.csv`, 5,572 raw SMS messages; 5,097 after near-duplicate deduplication). Its labels indicate conversational `ham` vs. commercial/promotional `spam`—**not** enterprise Business Email Compromise (BEC), sender identity legitimacy, or modern Indian UPI/OTP social-engineering phrasing.
2. **`confidence` / `class_scores` Is NOT Calibrated Fraud Probability:**  
   Naive Bayes assumes conditional token independence, which pushes posterior scores toward `0.0` or `1.0` on multi-token messages. `class_scores` (`ham` / `spam`) and `module_confidence` represent normalized log-posterior scores from the SMS classifier—never calibrated probability of financial fraud.
3. **Heuristic Financial Thresholds & Minimum History Requirement:**  
   Vendor amount anomalies require at least **5 distinct prior `PAID` records** for the same `(vendor_id, currency)` and use heuristic defaults (`robust_z > 3.5`, or `> 50%` relative deviation when `MAD == 0`, and `> 2x` 4-week median with count `>= 3` for 7-day frequency). These are interpretable baseline heuristics, not empirically validated fraud thresholds. When history is absent or `< 5` payments, the module explicitly emits `INSUFFICIENT_HISTORY` (`UNKNOWN`), never a normal score.
4. **ERP Assertions Are Not Self-Verified by FraudLens:**  
   `independently_verified`, `verified_at`, `verification_method`, and `verification_reference` are treated as supplied enterprise audit assertions, not out-of-band calls executed by FraudLens.

---

## 5. Five-Minute Judge Walkthrough Script

### Minute 0:00–1:00 — Architecture & Strict Separation of Concerns
> "I'm Member 1, responsible for `message_intelligence` and `financial_intelligence` in FraudLens AI. Under Contract v1.1, detection modules never make final approve/block decisions or invent scores—each adapter takes a canonical `Submission` and `AnalysisContext` and emits structured `Finding` and `Evidence` records into Member 3's policy engine. Crucially, FraudLens recommends independent out-of-band verification rather than accusing senders or certifying safety."

### Minute 1:00–2:30 — From-Scratch ML Pipeline & Leakage Prevention (`message_intelligence`)
> "Instead of importing a black-box classifier, we built our text normalizer, Count/TF-IDF vectorizer, and log-space Multinomial Naive Bayes with Laplace smoothing completely from scratch in `ml_engine/`. To prevent inflated metrics from repeated SMS messages in the Kaggle corpus, `evaluation.py` hashes canonical normalized tokens and deduplicates **before** stratified splitting—removing 473 near-duplicates and 2 empty rows out of 5,572, leaving 5,097 unique messages split 70/15/15 with seed 42. Vocabulary is fit strictly on the 3,568 training rows, `alpha = 0.5` is selected exclusively on validation (`Val F1 = 0.9239`), and the frozen model achieves `0.9647` precision, `0.9111` recall, `0.9371` F1, and `0.9507` PR-AUC on the held-out test set—with real false-positive and false-negative examples documented in `M1_EVALUATION_REPORT.md`."

### Minute 2:30–3:30 — Explicit Secret Disclosure vs. Mere Mention (`DEMO-01`)
> "In `message_analyzer.py`, we pair the Naive Bayes signal (`MESSAGE_CLASSIFIED_SUSPICIOUS`, `MEDIUM`) with a deterministic secret-disclosure detector (`SECRET_DISCLOSURE_REQUEST`, `CRITICAL`, `POL-002`). On `DEMO-01` (*'Please reply with your OTP now.'*), it triggers `POL-002` without echoing raw message text. Conversely, protective warnings like *'Your OTP is 482910. Do not share this OTP with anyone.'* are explicitly guarded so mere mentions do not false-alarm."

### Minute 3:30–4:30 — ERP Beneficiary State & Vendor-Relative Baselines (`DEMO-02` & `DEMO-03`)
> "In `financial_analyzer.py`, we keep financial checks completely separate from message text. On `DEMO-02`, `ERP-BASE` verified `BEN-001` out-of-band, but `ERP-001` later changed the beneficiary to `BEN-002` with `independently_verified='unknown'`, triggering `NEW_BENEFICIARY` (`HIGH`, `POL-001`)—and our logic also catches unverified reverts back to `BEN-001` and ignores future-dated events. On `DEMO-03`, canonical matching on `(vendor_id, invoice_id.strip().upper(), currency, amount_minor)` catches `DUPLICATE_INVOICE` (`HIGH`, `POL-004`). For amount and 7-day frequency spikes, we compare against the **same vendor's** `PAID` median and MAD (`robust_z > 3.5`), emitting `INSUFFICIENT_HISTORY` (`UNKNOWN`) whenever fewer than 5 prior `PAID` records exist."

### Minute 4:30–5:00 — Honest Limitations & Verification
> "We explicitly state our limits: SMS spam labels are not enterprise BEC labels, Naive Bayes posteriors are not calibrated fraud probabilities, and missing history always surfaces as `UNKNOWN`—never a safe score. All 40+ unit and fixture tests run deterministically offline via `python -m unittest discover -s tests/unit -v`."
