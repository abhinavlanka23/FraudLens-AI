# Member 1 Evaluation Report — Multinomial Naive Bayes (`message_intelligence`)

- **Generated (UTC):** `2026-12-10T17:28:37Z`
- **Model Version:** `nb-spam-v1.0`
- **Frozen Artifact:** `C:/Users/jyoth/Documents/FraudLens-AI/data/processed/nb_spam_model_v1.json`
- **Source Dataset:** `C:/Users/jyoth/Documents/FraudLens-AI/data/raw/spam.csv`
- **Random Seed:** `42`
- **Scope Disclaimer:** Trained solely on SMS `ham`/`spam` labels. Class scores reflect normalized Naive Bayes posterior scores, **not** calibrated fraud probability.

---

## 1. Dataset Counts, Deduplication & Stratified Split

Near-duplicate deduplication is performed **before** splitting using SHA-256 hashes of deterministically normalized message text (`ml_engine.preprocessing.normalize_text`) so identical/near-duplicate messages never leak across train, validation, and test splits.

| Stage / Split | Total | `ham` | `spam` | Spam % |
| --- | ---: | ---: | ---: | ---: |
| Raw CSV rows | 5572 | — | — | — |
| Removed (near-duplicate normalized text) | 473 | — | — | — |
| Removed (empty after normalization) | 2 | — | — | — |
| Conflicting-label duplicates skipped | 0 | — | — | — |
| **Deduplicated corpus** | **5097** | **4497** | **600** | **11.77%** |
| Train split (70%) | 3568 | 3148 | 420 | 11.77% |
| Validation split (15%) | 765 | 675 | 90 | 11.76% |
| Held-out Test split (15%) | 764 | 674 | 90 | 11.78% |

- **Train-only vocabulary size (`TextVectorizer`, mode=`count`, unigrams):** `6620` tokens

---

## 2. Validation Hyperparameter Tuning (Smoothing `alpha`)

Vocabulary and token counts were fit **strictly on the training split**. Smoothing `alpha` was tuned **exclusively on the validation split** (criterion: highest validation F1, tie-broken by validation PR-AUC).

| `alpha` | Val Accuracy | Val Precision | Val Recall | Val F1 | Val PR-AUC | Selected |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.05 | 0.9752 | 0.8901 | 0.9000 | 0.8950 | 0.9594 |  |
| 0.10 | 0.9765 | 0.8830 | 0.9222 | 0.9022 | 0.9648 |  |
| 0.25 | 0.9778 | 0.8763 | 0.9444 | 0.9091 | 0.9702 |  |
| 0.50 | 0.9817 | 0.9043 | 0.9444 | 0.9239 | 0.9700 | YES |
| 1.00 | 0.9817 | 0.9222 | 0.9222 | 0.9222 | 0.9676 |  |
| 2.00 | 0.9791 | 0.9625 | 0.8556 | 0.9059 | 0.9557 |  |
| 5.00 | 0.9739 | 1.0000 | 0.7778 | 0.8750 | 0.9258 |  |

- **Selected `alpha`:** `0.5` (Val F1 = `0.9239`, Val PR-AUC = `0.9700`)

---

## 3. Held-Out Test Split Evaluation (Frozen Model)

Evaluated **once** on the held-out test split (`n = 764`) using the frozen training-split model:

| Metric (`spam` positive class) | Measured Value |
| --- | ---: |
| Accuracy | 0.9856 |
| Precision | 0.9647 |
| Recall | 0.9111 |
| F1 Score | 0.9371 |
| PR-AUC (Average Precision) | 0.9507 |

### Confusion Matrix (Held-Out Test)

| Actual \ Predicted | Predicted `ham` | Predicted `spam` |
| --- | ---: | ---: |
| **Actual `ham`** | 671 (TN) | 3 (FP) |
| **Actual `spam`** | 8 (FN) | 82 (TP) |

---

## 4. Test Error Analysis (Real False Positives & False Negatives)

- Total False Positives in held-out test: **3**
- Total False Negatives in held-out test: **8**

### False Positives (`ham` misclassified as `spam`)

> Note: Only 3 false positive(s) occurred in the held-out test split; all are reported below.

| Row ID | `spam` score | Top Driving Tokens (LLR) | Snippet | Root Cause |
| ---: | ---: | --- | --- | --- |
| 2279 | 0.9909 | `__curr__` (+7.85), `news` (+1.57), `hmm` (-1.45) | Hmm...Bad news...Hype park plaza $700 studio taken...Only left 2 bedrm-$900... | Ham message contains numeric/URL placeholder tokens strongly correlated with spam in the SMS corpus. |
| 4599 | 0.9482 | `laid` (+3.46), `line` (+2.62), `rest` (-1.30) | Have you laid your airtel line to rest? | Ham phrasing shares high-spam-LLR vocabulary tokens (laid, line, your). |
| 1589 | 0.5892 | `let's` (+2.87), `at` (-1.52), `__num__` (+1.08) | At 4. Let's go to bill millers | Ham message contains numeric/URL placeholder tokens strongly correlated with spam in the SMS corpus. |

### False Negatives (`spam` misclassified as `ham`)

| Row ID | `spam` score | Top Driving Tokens (LLR) | Snippet | Root Cause |
| ---: | ---: | --- | --- | --- |
| 3418 | 0.0000 | `much` (-3.76), `life` (-3.33), `i` (-2.88) | LIFE has never been this much fun and great until you came in. You made it truly special for me. I won't forget you! ... | Spam message uses conversational or polite phrasing whose ham-leaning tokens outweigh sparse spam indicators. |
| 3459 | 0.0000 | `__num_long__` (+5.25), `me` (-4.00), `my` (-2.76) | Not heard from U4 a while. Call me now am here all night with just my knickers on. Make me beg for it like U did last... | Spam message uses conversational or polite phrasing whose ham-leaning tokens outweigh sparse spam indicators. |
| 3573 | 0.0000 | `it's` (-5.12), `txt` (+4.07), `txts` (+3.83) | You won't believe it but it's true. It's Incredible Txts! Reply G now to learn truly amazing things that will blow yo... | Spam message uses conversational or polite phrasing whose ham-leaning tokens outweigh sparse spam indicators. |
| 4948 | 0.0000 | `free` (+2.40), `will` (-2.11), `access` (+1.85) | Hi this is Amy, we will be sending you a free phone number in a couple of days, which will give you an access to all ... | Spam message uses conversational or polite phrasing whose ham-leaning tokens outweigh sparse spam indicators. |
| 4675 | 0.0000 | `was` (-7.32), `150p` (+5.58), `stop` (+5.01) | Hi babe its Chloe, how r u? I was smashed on saturday night, it was great! How was your weekend? U been missing me? S... | Spam message uses conversational or polite phrasing whose ham-leaning tokens outweigh sparse spam indicators. |

---

## 5. Mathematical Derivation Summary

- **Class prior:** $P(c) = N_c / N$
- **Additive (Laplace) smoothed likelihood:** $P(w_j \mid c) = \frac{\text{count}(w_j, c) + \alpha}{\sum_{k=1}^{|V|} \text{count}(w_k, c) + \alpha |V|}$
- **Log posterior score:** $\text{score}(c \mid x) = \log P(c) + \sum_{j: x_j > 0} x_j \log P(w_j \mid c)$
- **Normalized class scores:** Computed via log-sum-exp across `ham` and `spam`.
