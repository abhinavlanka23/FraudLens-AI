# FraudLens AI — Phase 3 NLP Preprocessing & Long-Message Analysis Report

**Branch:** `feat/semantic-intent-upgrade`  
**Selected Model:** `nreimers/MiniLM-L6-H384-uncased` (`intent-minilm-int8-v1.0` & `threat-minilm-int8-v1.0`, `max_length = 192`, `content_budget = 190`)  
**Contract Version:** `1.1` (preserved intact)

---

## 1. Preprocessing Architecture (`ml_engine/preprocessing.py`)

Two strictly separated preprocessing paths are maintained:
1. **Naive Bayes Fallback Path (`normalize_text`, `tokenize`, `preprocess_text`)**: Preserved untouched for backward compatibility with `nb_spam_model_v1.json`.
2. **Transformer-Safe Path (`extract_visible_text_from_html`, `normalize_for_transformer`, `split_sentences_preserve_context`)**:
   - **HTML Extraction**: Stdlib `HTMLParser` (`_HtmlVisibleTextExtractor`) strips `<script>`, `<style>`, `<noscript>`, `<template>`, `<svg>`, `<head>`; decodes HTML entities (`html.unescape`); preserves block/paragraph boundaries (`\n` on `<p>`, `<div>`, `<br>`, `<li>`, etc.) so adjacent elements never merge; handles malformed HTML gracefully without executing JS or fetching remote URLs.
   - **Unicode Normalization**: Strips zero-width/invisible format characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u2060`, `\u00ad`), normalizes unusual whitespace (`\u00a0`, `\u2000`–`\u200a`, `\u3000`), applies NFKC normalization (restoring fullwidth `ＯＴＰ` → `OTP`), and repairs mojibake.
   - **Context Preservation**: Does **not** remove stopwords or negation (`not`, `never`, `don't`, `unless`, `but`), does **not** stem/lemmatize, and does **not** mutate the original `Submission` object (URLs and headers remain intact for Member 2).

---

## 2. Tokenizer-Aware Windowing & Batched Inference (`ml_engine/semantic_intent.py`)

- **Special Token Safety**: Encodes with `add_special_tokens=False` and explicitly wraps `[cls_id] + content_ids + [sep_id]` (`content_budget = max_length - 2 = 190` tokens), preventing double insertion of `[CLS]` / `[SEP]`.
- **Contextual Windowing (`build_contextual_windows`)**:
  - **Short/Medium (`<= 190` tokens)**: Processed in 1 complete window without truncation.
  - **Long (`> 190` tokens)**: Packs sentences into sentence-aligned overlapping windows (`sentence_overlap = 1`, or token sliding window `stride = 96` if a single sentence exceeds `body_budget`).
  - **Very Long (`> max_windows = 16`)**: Evenly samples `16` windows across beginning, middle, and end, sets `incomplete_coverage = True`, and surfaces `ModuleStatus.PARTIAL` + explanatory `missing_information` in `message_analyzer.py`.
- **Batched CPU Inference**: All windows run in a single batched `onnxruntime.InferenceSession.run` call with cached sessions and tokenizers.

---

## 3. Validated Contextual Aggregation

- **Harvest Confirmation (`_is_validated_harvest`)**: Requires `p(ACTIVE_HARVEST) >= 0.60`, `p(ACTIVE_HARVEST) - p(PROTECTIVE_WARNING) >= 0.15`, `p(ACTIVE_HARVEST) - p(BENIGN) >= 0.10`, and `p(ACTIVE_HARVEST) > p(UNCERTAIN)`.
- **Protective Non-Suppression**: A protective warning in one window never suppresses an active credential request in another window.
- **Mixed-Clause & Multi-Sentence Handling (`_extract_mixed_clause_candidates`)**: Evaluates individual sentences on multi-sentence messages and splits explicit contrast/coordinating clauses (`;`, `and`, `but`, `however`, `yet`, `instead`) while keeping conditional/reported framing (`if...`, `warning...`, `reported...`) intact.
- **Non-Harvest Aggregation**: Averages probabilities across windows when no harvest is detected to prevent noisy single-window spikes.

---

## 4. Before-and-After Benchmark Results (`n = 99` Held-Out Test Split)

| Metric | Phase 1 Baseline (Regex + NB) | Phase 2 (ONNX INT8) | Phase 3 (HTML/Unicode + Windowing + Aggregation) |
| --- | ---: | ---: | ---: |
| `SECRET_DISCLOSURE_REQUEST` Precision | `0.655` | `0.872` | **`0.895`** |
| `SECRET_DISCLOSURE_REQUEST` Recall | `0.543` | `0.971` | **`0.971`** |
| `SECRET_DISCLOSURE_REQUEST` F1 | `0.594` | `0.919` | **`0.932`** |
| Confusion Matrix (`TP / FP / FN / TN`) | `19 / 10 / 16 / 54` | `34 / 5 / 1 / 59` | **`34 / 4 / 1 / 60`** |
| Protective-Warning FPR | `18.8%` (3/16) | `6.2%` (1/16) | **`6.2%` (1/16)** |
| Indirect-Request Detection | `7.1%` (1/14) | `100.0%` (14/14) | **`100.0%` (14/14)** |
| Mixed-Intent Detection | `75.0%` (6/8) | `100.0%` (8/8) | **`100.0%` (8/8)** |
| Legitimate Business Accuracy | `100.0%` (11/11) | `90.9%` (10/11) | **`100.0%` (11/11)** |
| Quoted / Reported Speech | `30.0%` (3/10) | `100.0%` (10/10) | **`100.0%` (10/10)** |
| CPU Latency (median / p95 on `n=99`) | `0.19 ms` avg | `5.13 ms` avg | **`4.06 ms` / `8.16 ms`** |

### Latency by Message Length (Warm ONNX CPU Session, 10 runs each)
- **Short (~15 tokens, 1 window)**: median `1.23 ms`, p95 `1.42 ms`
- **Medium (~160 tokens, 1 window)**: median `10.28 ms`, p95 `10.40 ms`
- **Long (~600 tokens, 2 windows)**: median `38.82 ms`, p95 `39.22 ms`

---

## 5. Limitations & Verification

- Unicode NFKC normalization restores compatibility/fullwidth characters and strips zero-width characters, but does not resolve all visual homoglyph substitutions (e.g., Cyrillic `о` vs Latin `o`).
- Very long messages (>16 contextual windows) are bounded for CPU responsiveness and explicitly reported as `partial` with `incomplete_coverage=True`.
