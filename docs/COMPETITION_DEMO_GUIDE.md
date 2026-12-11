# FraudLens AI v1.1 — Competition Presentation & Demo Guide

**Event Date:** December 15, 2026 | **Contract:** `1.1` | **Inference Mode:** `auto` (ONNX INT8 CPU)

---

## 1. Core Story (5-Minute Presentation Flow)

1. **Problem Statement (0:45)**:
   - Traditional spam filters and regex detectors fail on modern credential harvesting and Business Email Compromise (BEC): they trigger false positives on protective warnings (*"Do not send your OTP"*), miss indirect requests (*"Read back the six digits from your authenticator"*), and fail on formal BEC wire-transfer requests.
2. **Why Contextual Semantic Intelligence + Independent Modules (1:00)**:
   - FraudLens AI separates **Message Intelligence** into two independent MiniLM ONNX INT8 models (`21.99 MB` each):
     - **Credential-Disclosure Intent (`SECRET_DISCLOSURE_REQUEST`, CRITICAL → `POL-002`)**: 4-class (`ACTIVE_HARVEST`, `PROTECTIVE_WARNING`, `BENIGN`, `UNCERTAIN`) with HTML/Unicode normalization and overlapping contextual windows.
     - **General Contextual Threat (`MESSAGE_CLASSIFIED_SUSPICIOUS`, MEDIUM)**: 5-class (`LEGITIMATE`, `SPAM`, `PHISHING`, `SOCIAL_ENGINEERING`, `POTENTIAL_BEC`).
   - A benign general score never suppresses an active credential harvest, and a protective warning in one paragraph never suppresses an active harvest in another.
3. **Five-Module Cooperation & Deterministic Policies (1:15)**:
   - All five modules (`message`, `sender`, `technical`, `behavioural`, `financial`) run under Contract v1.1.
   - Deterministic policies (`POL-001`–`POL-005`) and severity fusion (`HIGH_RISK` / `REVIEW_REQUIRED` / `LOW_RISK`) guarantee explainability—no opaque `risk_score`, and `LOW_RISK` never claims safety.
4. **Live Demonstration Sequence (1:30)** — Run all in the React UI (`http://127.0.0.1:5173`):
   - **Canonical `DEMO-01`**: `"Please reply with your OTP now."` → `POL-002` → **`HIGH_RISK`**.
   - **Protective Warning (`COMP-A`)**: `"Warning: if someone asks you to send your OTP, do not reply."` → `SECRET_DISCLOSURE_REQUEST` `PASS` (`PROTECTIVE_WARNING`) → **`LOW_RISK`**.
   - **Indirect Request (`COMP-C`)**: `"Read back the temporary six digits from your authenticator app..."` → `POL-002` → **`HIGH_RISK`**.
   - **Canonical `DEMO-02` & `DEMO-04`**: Unverified beneficiary (`POL-001` → **`REVIEW_REQUIRED`**) and same-module mailbox+session compromise (`POL-005` → **`REVIEW_REQUIRED`**).
   - **Canonical `DEMO-05`**: Benign reminder without optional auth headers → **`LOW_RISK`** (with safety disclaimer).
5. **Measured Improvements & Local Offline Architecture (0:30)**:
   - `SECRET_DISCLOSURE_REQUEST` held-out F1 improved from **`0.594`** (Regex+NB) to **`0.919`** (ONNX INT8, `97.1%` recall, `100%` on indirect & mixed intent).
   - General BEC/Business held-out F1 improved from **`0.600`** (NB) to **`0.864`** (ONNX INT8).
   - `1.28 ms` short / `35.48 ms` long median CPU inference, 100% offline.

---

## 2. Likely Judge Questions & Accurate Answers

- **Q: Why not combine both classifiers into one fraud probability?**
  - *A:* Because a short, polite OTP request can look benign to a spam classifier, yet it is a critical credential-harvesting threat (`POL-002`). Keeping them independent prevents spam scores from suppressing `CRITICAL` credential alerts.
- **Q: What happens if ONNX Runtime or a model file fails during the demo?**
  - *A:* `message_analyzer.py` automatically falls back to deterministic rules for `SECRET_DISCLOSURE_REQUEST` and Multinomial Naive Bayes (`nb_spam_model_v1.json`) for `MESSAGE_CLASSIFIED_SUSPICIOUS`, or you can force `FRAUDLENS_INFERENCE_MODE=fallback`.
- **Q: Why is `risk_score` null?**
  - *A:* Uncalibrated weighted averages give false precision. Contract v1.1 uses auditable policies (`POL-001`–`POL-005`) and module finding severities.

---

## 3. Emergency Fallback Instructions

If ONNX artifacts are unavailable on the demo machine, run:
```bash
FRAUDLENS_INFERENCE_MODE=fallback uvicorn backend.api:app --host 127.0.0.1 --port 8000
```
