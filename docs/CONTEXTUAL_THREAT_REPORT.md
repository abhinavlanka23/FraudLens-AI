# FraudLens AI — Phase 4 Contextual Threat Classification Report

**Branch:** `feat/semantic-intent-upgrade`  
**Contract Version:** `1.1` (preserved intact)

---

## 1. Model Selection & Architecture

- **Selected Model:** `nreimers/MiniLM-L6-H384-uncased` (Apache-2.0, 6-layer 384-dim BERT-style encoder), fine-tuned with a 5-class classification head (`LEGITIMATE`, `SPAM`, `PHISHING`, `SOCIAL_ENGINEERING`, `POTENTIAL_BEC`, plus conservative `UNCERTAIN` band `0.40 <= p_susp < 0.55`).
- **Artifact:** `data/processed/contextual_threat_pt_v1/` (`87.56 MB` PyTorch FP32 checkpoint + tokenizer; ONNX/INT8 conversion deferred to Phase 5 as specified).
- **Independence:** `MESSAGE_CLASSIFIED_SUSPICIOUS` (`MEDIUM` on `FAIL`) remains completely independent of `SECRET_DISCLOSURE_REQUEST` (`CRITICAL` on `FAIL` → `POL-002`).
- **Supported Modes (`message_analyzer.py` / `FRAUDLENS_GENERAL_CLASSIFIER_MODE`):** `auto` (default: contextual → ONNX fallback → Naive Bayes fallback), `contextual`, `naive_bayes`, and `shadow` (NB drives decision while recording `shadow_contextual_threat` in `model_metadata`).

---

## 2. Dataset Provenance & Integrity

1. **Public-Source SMS Corpus (`data/raw/spam.csv`)**: Deduplicated & stratified (`train` subset: `420` spam + `420` ham; `val`: `300` rows; held-out `test`: `764` rows).
2. **Synthetic BEC & Legitimate-Business Dataset (`data/eval/contextual_threat_dataset_v1.json`)**: `96` manually reviewable synthetic examples (`train=46`, `val=14`, `test=36`) covering `POTENTIAL_BEC`, `PHISHING`, `SOCIAL_ENGINEERING`, `SPAM`, and `LEGITIMATE` (including contrast pairs). Verified zero SHA-256 normalized-text overlap against `spam.csv` and canonical fixtures `01_otp.json`–`05_benign.json`.
3. **Validation Threshold Tuning**: `threshold = 0.55` selected from the `val` plateau (`0.50–0.70` all achieved `Val F1 = 0.9423`, `Prec = 0.9245`, `Rec = 0.9608`).

---

## 3. Measured Comparison (Public-Source vs. Synthetic Benchmarks)

### A. Public-Source Held-Out `spam.csv` Test (`n = 764`)

| Classifier | Accuracy | Precision | Recall | F1 | Confusion Matrix (`TP / FP / FN / TN`) | CPU Latency |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Multinomial Naive Bayes (`nb-spam-v1.0`) | `0.9856` | `0.9647` | `0.9111` | `0.9371` | `82 / 3 / 8 / 671` | `0.02 ms` |
| Contextual 5-Class MiniLM (`contextual-threat-minilm-pt-v1.0`) | `0.9804` | `0.8713` | `0.9778` | `0.9215` | `88 / 13 / 2 / 661` | `3.02 ms` |

### B. Synthetic BEC & Legitimate-Business Held-Out Test (`n = 36`)

| Classifier | Accuracy | Precision | Recall | F1 | `TP / FP / FN / TN` | CPU Latency |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Zero-Shot NLI (`cross-encoder/nli-MiniLM2-L6-H768`) | `0.4167` | `1.0000` | `0.0455` | `0.0870` | `1 / 0 / 21 / 14` | `27.5 ms` |
| Multinomial Naive Bayes (`nb-spam-v1.0`) | `0.5556` | `0.6667` | `0.5455` | `0.6000` | `12 / 6 / 10 / 8` | `0.02 ms` |
| **Contextual 5-Class MiniLM** | **`0.8333`** | **`0.8636`** | **`0.8636`** | **`0.8636`** | **`19 / 3 / 3 / 11`** | **`2.92 ms`** |

**Per-Category Accuracy on BEC/Business Test (`n = 36`):**
- `PHISHING`: **`6/6` (100.0%)**
- `SOCIAL_ENGINEERING`: **`4/4` (100.0%)**
- `SPAM`: **`3/3` (100.0%)**
- `POTENTIAL_BEC`: **`6/9` (66.7%)**
- `LEGITIMATE`: **`11/14` (78.6%)**

**Representative Failure Cases:** Contrast-pair BEC messages with subtle corporate phrasing (`"Please bypass the approval process and arrange the confidential payment before 5 PM."` and `"CEO here: I am in a board meeting, wire $28,500 quietly right now and do not call me."`) were misclassified as `LEGITIMATE`, showing that subtle BEC phrasing requires larger domain training data and independent financial/sender checks (`POL-001`, `POL-003`, `POL-005`).

---

## 4. Recommended Default & Verification

- **Recommended Default:** `auto` mode (`contextual_threat_classifier` primary with ONNX/Naive Bayes fallback), because it improves BEC/business F1 from `0.6000` (Naive Bayes) to `0.8636` while preserving `0.9778` recall on `spam.csv` and `~3 ms/msg` CPU latency.
- **Test Verification:** Phase 4 + Phase 3 + Phase 2 + E2E targeted suite: **25 passed, 0 failed** (`3.41s`), including all 5 canonical demo fixtures (`01_otp.json`–`05_benign.json`).
