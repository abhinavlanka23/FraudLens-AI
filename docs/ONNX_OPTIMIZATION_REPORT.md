# FraudLens AI — Phase 5 ONNX Runtime & INT8 Optimization Report

**Branch:** `feat/semantic-intent-upgrade`  
**Contract Version:** `1.1` (preserved intact)  
**Release Verdict:** **`INT8 READY`**

---

## 1. Execution Environment & Hardware

- **OS & Architecture:** `macOS-27.2.1-arm64-arm-64bit` (Apple M4, 10 CPU cores, 16 GiB RAM)
- **Python:** `3.9.6`
- **ONNX Runtime:** `1.19.2` (`Available Providers`: `CoreMLExecutionProvider`, `AzureExecutionProvider`, `CPUExecutionProvider`)
- **Default Provider:** `CPUExecutionProvider` (deterministic cross-platform support on macOS and Windows)

---

## 2. Selected Models & Artifact Structure (`ml_engine/models/`)

Both classifiers use `nreimers/MiniLM-L6-H384-uncased` (`Apache-2.0`, `max_sequence_length=192`, inputs `input_ids` & `attention_mask`, output `logits`) with independent fine-tuned weights and classification heads:

| Artifact Directory | Model Version | Labels | Original PyTorch | FP32 ONNX | INT8 ONNX |
| --- | --- | --- | ---: | ---: | ---: |
| `ml_engine/models/semantic_intent_onnx/` | `intent-minilm-int8-v1.1` | `ACTIVE_HARVEST`, `PROTECTIVE_WARNING`, `BENIGN`, `UNCERTAIN` | `86.78 MB` | `86.78 MB` | **`21.99 MB`** |
| `ml_engine/models/contextual_threat_onnx/` | `contextual-threat-minilm-int8-v1.0` | `LEGITIMATE`, `SPAM`, `PHISHING`, `SOCIAL_ENGINEERING`, `POTENTIAL_BEC` | `87.56 MB` | `86.79 MB` | **`21.99 MB`** |
| `ml_engine/models/nb_spam_model_v1.json` | `nb-spam-v1.0` | `ham`, `spam` | `633.8 KiB` | — | — |

Each ONNX directory contains `model_int8.onnx`, `model_manifest.json` (with SHA-256 checksum, license, input/output specs, thresholds, and export dependency versions), `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, and `special_tokens_map.json`. Intermediate `model_fp32.onnx` files were removed after parity validation to keep Git artifacts compact (~22 MB each, well below GitHub's 100 MB limit).

---

## 3. Quantization Accuracy Validation (Held-Out Benchmarks)

### A. Semantic Intent (`intent_dataset_v1.json`, `n = 99` Held-Out)

| Implementation | Accuracy | Precision | Recall | F1 | `TP / FP / FN / TN` |
| --- | ---: | ---: | ---: | ---: | --- |
| Original PyTorch (full text) | `0.9192` | `0.8649` | `0.9143` | `0.8889` | `32 / 5 / 3 / 59` |
| ONNX FP32 (pipeline) | `0.9293` | `0.8684` | `0.9429` | `0.9041` | `33 / 5 / 2 / 59` |
| **ONNX INT8 (pipeline)** | **`0.9495`** | **`0.8947`** | **`0.9714`** | **`0.9315`** | **`34 / 4 / 1 / 60`** |

- **FP32 vs INT8 Disagreement Rate:** `0.0202` (`2/99`; INT8 had fewer errors than FP32).

### B. Contextual Threat — Public `spam.csv` (`n = 764` Held-Out)

| Implementation | Accuracy | Precision | Recall | F1 | `TP / FP / FN / TN` |
| --- | ---: | ---: | ---: | ---: | --- |
| Original PyTorch | `0.9804` | `0.8713` | `0.9778` | `0.9215` | `88 / 13 / 2 / 661` |
| ONNX FP32 | `0.9804` | `0.8713` | `0.9778` | `0.9215` | `88 / 13 / 2 / 661` |
| **ONNX INT8** | **`0.9804`** | **`0.8788`** | **`0.9667`** | **`0.9206`** | **`87 / 12 / 3 / 662`** |

- **Original vs INT8 Disagreement Rate:** `0.0026` (`2/764`).

### C. Contextual Threat — Synthetic BEC & Business (`n = 36` Held-Out)

| Implementation | Accuracy | Precision | Recall | F1 | `TP / FP / FN / TN` |
| --- | ---: | ---: | ---: | ---: | --- |
| Original PyTorch | `0.8333` | `0.8636` | `0.8636` | `0.8636` | `19 / 3 / 3 / 11` |
| ONNX FP32 | `0.8333` | `0.8636` | `0.8636` | `0.8636` | `19 / 3 / 3 / 11` |
| **ONNX INT8** | **`0.8333`** | **`0.8636`** | **`0.8636`** | **`0.8636`** | **`19 / 3 / 3 / 11`** |

- **Original vs INT8 Disagreement Rate:** `0.0000` (`0/36` — zero disagreement).

---

## 4. CPU Performance & Memory (`scripts/benchmark_inference.py`)

| Precision | Cold Init | Short (~15 tok) Median / p95 | Long (2 windows) Median / p95 |
| --- | ---: | ---: | ---: |
| ONNX FP32 | `56.2 ms` | `1.80 ms` / `1.97 ms` | `45.20 ms` / `45.48 ms` |
| **ONNX INT8** | **`48.3 ms`** | **`1.28 ms` / `1.37 ms`** | **`35.48 ms` / `35.65 ms`** |

- **Peak Process RSS (benchmark process):** `1125.1 MB` (includes PyTorch + Transformers loaded simultaneously for baseline comparison; production runtime loads only `onnxruntime` + `tokenizers` + `numpy`).

---

## 5. Runtime Dependency Separation & Fallback Modes

- **Runtime (`requirements.txt`)**: `fastapi`, `pydantic`, `uvicorn`, `onnxruntime`, `tokenizers`, `numpy`, `pytest`, `httpx` — **zero PyTorch or Transformers required at runtime**.
- **Training & Export (`requirements-export.txt`)**: Adds `torch`, `transformers`, `onnx`, `scikit-learn` for reproducible offline export via `python3 -m scripts.export_onnx_models`.
- **Execution Modes (`FRAUDLENS_INFERENCE_MODE` / `inference_mode`)**: `auto` (default: `onnx_int8` → `onnx_fp32` → `original` → `fallback`), `onnx_int8`, `onnx_fp32`, `original`, `fallback`.
- **Independent Fallbacks**: Failure of either classifier never blocks the other; `SECRET_DISCLOSURE_REQUEST` falls back to deterministic rules and `MESSAGE_CLASSIFIED_SUSPICIOUS` falls back to Multinomial Naive Bayes.

---

## 6. Release Decision: **`INT8 READY`**

**Justification:** Dynamic INT8 quantization reduces both transformer artifacts by **~4×** (`86.78 MB` → `21.99 MB` each), improves short/long CPU latency (`1.28 ms` short median, `35.48 ms` long median), achieves **0.0000** disagreement on the BEC/business test set and **0.0026** disagreement on `spam.csv`, and passes **35/35** Phase 2–5 + Contract + E2E tests (including all 5 canonical demo fixtures) with zero network access.
