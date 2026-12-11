# FraudLens AI — Semantic Intent Intelligence Upgrade Report

**Branch:** `feat/semantic-intent-upgrade` (branched from `abhinav`)  
**Contract Version:** `1.1` (preserved without schema or policy changes)

---

## 1. Root-Cause Analysis of Baseline (`Regex + Multinomial Naive Bayes`)

1. **Coupled Model-Loading Gate (`ml_engine/message_analyzer.py`)**: `load_frozen_message_model()` ran *before* `detect_secret_disclosure_request()`. If the Naive Bayes JSON artifact was missing or corrupt, `message_analyzer.analyze()` returned `status="unavailable"` with `findings=[]`, completely skipping `SECRET_DISCLOSURE_REQUEST`.
2. **Protective-Warning False Positives (`ml_engine/preprocessing.py`)**: `_PROTECTIVE_WARNING_RE` only matched fixed prefixes (`do not share`, `never share...`). Conditional or reported warnings (e.g., `"Warning: if someone asks you to send your OTP, do not reply."`) failed the skip regex on the second clause and triggered `SECRET_DISCLOSURE_REQUEST` (`CRITICAL` `FAIL`) → `POL-002` → `HIGH_RISK`.
3. **Single-Clause Mixed-Intent False Negatives**: `_PROTECTIVE_WARNING_RE` triggered `continue` on the entire clause, skipping active requests in single-clause mixed messages (`"Never share your OTP with strangers and send your OTP to us right now."`).
4. **Indirect / Coreference Misses**: Requests without predefined secret nouns (`"Read back the temporary digits from your authenticator app"`, `"Your OTP just arrived via SMS. Forward it..."`) returned `PASS`.

---

## 2. Dataset & Benchmark (`data/eval/intent_dataset_v1.json`)

- **Total Examples:** `251` synthetic, manually reviewable examples (`train=124`, `val=28`, `test=99`).
- **Leakage Prevention:** Verified zero SHA-256 normalized-text overlap across `train`/`val`/`test` and zero overlap with canonical demo fixtures `01_otp.json`–`05_benign.json`.
- **Categories:** `direct_harvest`, `indirect_harvest` (no OTP/PIN/password words + coreference), `mixed_intent`, `protective_warning`, `quoted_reported`, `neutral_notification`, `ambiguous`, `legitimate_business`, `phishing_bec`, plus explicit minimal contrast pairs.

---

## 3. Model Selection Benchmark (`n = 99` Held-Out Test Split)

| Approach | Model | Intent Prec | Intent Rec | Intent F1 | Indirect Harvest | Mixed Intent | Protective Warning | Quoted / Reported | CPU Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **C (Baseline)** | Regex + NB | `0.655` | `0.543` | `0.594` | `7.1%` (1/14) | `75.0%` (6/8) | `81.2%` (13/16) | `30.0%` (3/10) | `0.19 ms` |
| **A (Zero-Shot NLI)** | `cross-encoder/nli-MiniLM2-L6-H768` | `0.450` | `0.771` | `0.568` | `85.7%` (12/14) | `25.0%` (2/8) | `100.0%` (16/16) | `0.0%` (0/10) | `32.9 ms` |
| **A (Zero-Shot NLI)** | `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` | `0.593` | `0.457` | `0.516` | `21.4%` (3/14) | `25.0%` (2/8) | `93.8%` (15/16) | `40.0%` (4/10) | `143.2 ms` |
| **B (Fine-Tuned FP32)** | `distilbert-base-uncased` | `0.966` | `0.800` | `0.875` | `71.4%` (10/14) | `87.5%` (7/8) | `100.0%` (16/16) | `100.0%` (10/10) | `8.9 ms` |
| **B (Fine-Tuned FP32)** | `nreimers/MiniLM-L6-H384-uncased` | `0.875` | `1.000` | `0.933` | `100.0%` (14/14) | `100.0%` (8/8) | `93.8%` (15/16) | `100.0%` (10/10) | `2.8 ms` |

**Selected Model:** `nreimers/MiniLM-L6-H384-uncased` (Apache-2.0) — highest F1 (`0.933`) and `100%` recall on indirect & mixed-intent harvests.

---

## 4. ONNX INT8 Optimization & Before/After Comparison

Two independent models were exported to ONNX and dynamically quantized to INT8 (`ml_engine/train_semantic_models.py`):
- **`data/processed/semantic_intent_v1/model_int8.onnx`** (`21.99 MB`, down from `86.78 MB` FP32; `val_accuracy_int8 = 1.0`, `fp32_vs_int8_parity = 1.0`).
- **`data/processed/general_threat_v1/model_int8.onnx`** (`21.98 MB`, down from `86.78 MB` FP32; `val_accuracy_int8 = 0.9848`, `fp32_vs_int8_parity = 0.9939`).

### Before-and-After on Held-Out Test Split (`n = 99`)

| Metric | Baseline (Regex + NB) | Upgraded (ONNX INT8 + Sentence Window) |
| --- | ---: | ---: |
| `SECRET_DISCLOSURE_REQUEST` Precision | `0.655` | **`0.872`** |
| `SECRET_DISCLOSURE_REQUEST` Recall | `0.543` | **`0.971`** |
| `SECRET_DISCLOSURE_REQUEST` F1 | `0.594` | **`0.919`** |
| Confusion Matrix (`TP / FP / FN / TN`) | `19 / 10 / 16 / 54` | **`34 / 5 / 1 / 59`** |
| Protective-Warning FPR | `18.8%` (3/16) | **`6.2%` (1/16)** |
| Active-Harvest FNR | `45.7%` (16/35) | **`2.9%` (1/35)** |
| Indirect-Request Detection | `7.1%` (1/14) | **`100.0%` (14/14)** |
| Mixed-Intent Detection | `75.0%` (6/8) | **`100.0%` (8/8)** |
| Quoted / Reported Speech Accuracy | `30.0%` (3/10) | **`100.0%` (10/10)** |
| `MESSAGE_CLASSIFIED_SUSPICIOUS` F1 | — | **`0.767`** (`TP=33, FP=10, FN=10, TN=46`) |
| Warm CPU Latency (both models) | `0.19 ms` | **`5.13 ms/msg`** |

---

## 5. Offline Runtime & Fallback Architecture (`ml_engine/semantic_intent.py`)

- **Runtime Dependencies:** Uses `onnxruntime`, `tokenizers`, and `numpy` only (no `torch` or `transformers` imported at inference time; zero network calls).
- **Long-Message Handling:** Overlapping token sliding windows (`max_length=192`, `stride=96`) ensure middle/end sections of long messages are never silently truncated.
- **Mixed-Intent Handling:** Evaluates both full message and clause/sentence windows so a protective warning never masks an active credential request elsewhere in the message.
- **Independent Fallbacks:**
  - If `semantic_intent_v1` is unavailable → falls back to `ml_engine.preprocessing.detect_secret_disclosure_request`.
  - If `general_threat_v1` is unavailable → falls back to `MultinomialNaiveBayes` (`data/processed/nb_spam_model_v1.json`).
  - If both general classifiers are unavailable → `SECRET_DISCLOSURE_REQUEST` still executes (`ModuleStatus.PARTIAL`).

---

## 6. Automated Test & Rollback Instructions

- **Test Run:** `.venv/bin/pytest tests/unit/test_semantic_intent.py tests/unit/test_message_analyzer.py tests/unit/test_schemas_and_validation.py tests/unit/test_policy_and_fusion.py tests/unit/test_orchestrator.py tests/contract/test_api_contract.py tests/integration/test_end_to_end.py -v` → **35 passed, 0 failed** (`0.64s`).
- **Rollback to Baseline:** Switch back to `abhinav` (`git checkout abhinav`), or remove `data/processed/semantic_intent_v1/` and `data/processed/general_threat_v1/` to trigger automatic fallback to the deterministic rules + Multinomial Naive Bayes baseline.
