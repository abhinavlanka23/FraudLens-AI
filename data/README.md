# FraudLens AI — Dataset Documentation (`data/README.md`)

This document tracks all datasets used (or evaluated for context) by **Member 1 (ML & Financial Intelligence Lead)** under Contract v1.1 Section G.

> **Core Policy:** Never fabricate metrics or misrepresent dataset label semantics. SMS spam labels indicate `ham` vs `spam`, **not** enterprise fraud, sender legitimacy, or BEC intent.

---

## 1. SMS Spam Collection (`data/raw/spam.csv`)

- **Purpose in FraudLens AI:** Training and evaluating the from-scratch Multinomial Naive Bayes message classifier (`message_intelligence` -> `ham` / `spam` scores).
- **Local Path:** `data/raw/spam.csv`
- **Source:** UCI Machine Learning Repository / Kaggle SMS Spam Collection Dataset (Almeida, Hidalgo, & Yamakami, 2011).
- **License / Terms Checked:** Publicly distributed for research/educational use (CC0 / UCI dataset terms; verify Kaggle competition/dataset page attribution before external redistribution).
- **Acquisition Date:** `2026-12-10` (pre-populated in `data/raw/spam.csv`).
- **Raw Schema:**
  - CSV with header `v1,v2,,,` (5,572 data rows; trailing empty columns from original CSV export).
  - `v1`: class label (`"ham"` or `"spam"`).
  - `v2`: raw SMS message text string (UTF-8 / Latin-1 characters such as `£` encoded in source).
- **Label Meaning & Limitations:**
  - `ham`: legitimate personal/conversational SMS messages collected in the original corpus.
  - `spam`: unsolicited commercial/promotional/prize/ringtone SMS messages.
  - **Known Limitations:**
    1. Does **not** contain sender identity, email headers, ERP vendor IDs, or enterprise payment context.
    2. Heavily UK/2005-2011 SMS slang (`"wkly"`, `"txt"`, `"å£"` artifacts); does **not** represent modern local Indian UPI/OTP scam phrasing or enterprise Business Email Compromise (BEC).
    3. Imbalanced classes (~86.6% `ham`, ~13.4% `spam` — exact measured counts reported by `ml_engine/evaluation.py`).
- **Preprocessing Steps:**
  1. Deterministic text normalization (`ml_engine/preprocessing.py`): Unicode NFKC normalization, mojibake cleanup if needed, casefolding/lowercasing, URL/number/currency placeholder mapping (while preserving raw original text separately).
  2. Deterministic tokenization with optional n-grams / punctuation handling.
  3. Near-duplicate deduplication across splits before stratified train/validation/test partitioning (`ml_engine/evaluation.py`).
  4. Vocabulary and TF/TF-IDF weights fit **strictly on training split only** (`ml_engine/vectorizer.py`).

---

## 2. URL Feature Datasets *(Optional / Reference Only — Owned by Member 2 for `technical_intelligence`)*

- **Purpose in FraudLens AI:** URL feature analysis only after checking license and label semantics (`technical_intelligence` is owned by Member 2; Member 1 does **not** train URL models inside `message_intelligence` unless explicitly agreed).
- **Status:** Not acquired in `data/raw/` for Member 1 baseline.
- **Template Fields (fill if acquired):**
  - **Source:** `<TBD — e.g., PhishTank / OpenPhish / Kaggle Malicious URLs>`
  - **License / Terms Checked:** `<TBD — verify commercial/academic terms>`
  - **Acquisition Date:** `<YYYY-MM-DD>`
  - **Schema & Label Meaning:** `<TBD — distinguish phishing/defacement/malware vs benign>`
  - **Known Limitations:** `<TBD — label staleness, parked domains, shorteners>`

---

## 3. India Cyber-Crime Aggregate Statistics *(Context & Slides Only)*

- **Purpose in FraudLens AI:** Background motivation and problem-context framing in presentation slides and documentation only. **Not** used for model training unless an actual row-level labeled schema supports training.
- **Potential Sources:**
  - National Crime Records Bureau (NCRB) *Crime in India* annual reports (Cyber Crimes chapter)
  - Indian Cyber Crime Coordination Centre (I4C) / National Cyber Crime Reporting Portal (`cybercrime.gov.in`) public advisories & annual summaries
  - Reserve Bank of India (RBI) Annual Report — Payment & Banking Fraud aggregate statistics
- **License / Terms Checked:** Government of India / RBI public statistical publications (attribution required; aggregate tabular summaries only).
- **Acquisition Date:** `<YYYY-MM-DD if cited in slides>`
- **Known Limitations:** Aggregate national/state reporting counts only; reflects reported incidents (under-reporting bias), no message-level or transaction-level features suitable for ML training.

---

## 4. Synthetic Enterprise Demo Data & Shared Fixtures (`data/fixtures/`)

- **Files:** `data/fixtures/01_otp.json` through `data/fixtures/05_benign.json`
- **Source:** Contract v1.1 Section F specification (`SYNTHETIC_DEMO` / `test_fixture`).
- **Label & Provenance Rules:** All enterprise records carry `source_type: "SYNTHETIC_DEMO"` and `is_synthetic: true` / `is_synthetic_demo: true`. They are deterministic contract verification fixtures, **not** empirical training data.
