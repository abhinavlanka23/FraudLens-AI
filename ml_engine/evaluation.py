"""Dataset splitting, validation tuning, frozen model export, and evaluation report.

Owned by Member 1.
Requirements (Contract v1.1 Section G & Part A):
- Load ``data/raw/spam.csv``.
- Deterministic near-duplicate deduplication (normalized text SHA-256 hash)
  BEFORE splitting so near-duplicates never leak across splits.
- Seeded, stratified 70/15/15 train/validation/test split.
- Fit ``TextVectorizer`` and ``MultinomialNaiveBayes`` strictly on the training split.
- Tune smoothing ``alpha`` ONLY on the validation split.
- Freeze the winning model to ``data/processed/nb_spam_model_v1.json`` and
  evaluate once on the held-out test split.
- Generate ``docs/M1_EVALUATION_REPORT.md`` with measured metrics and real FP/FN examples.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Optional, Sequence

from ml_engine.naive_bayes import MultinomialNaiveBayes
from ml_engine.preprocessing import normalize_text, tokenize
from ml_engine.vectorizer import TextVectorizer


DEFAULT_SEED = 42
DEFAULT_MODEL_VERSION = "nb-spam-v1.0"
DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = REPO_ROOT / "data" / "raw" / "spam.csv"
DEFAULT_MODEL_PATH = REPO_ROOT / "data" / "processed" / "nb_spam_model_v1.json"
DEFAULT_REPORT_PATH = REPO_ROOT / "docs" / "M1_EVALUATION_REPORT.md"


@dataclass(frozen=True)
class DatasetRecord:
    """Single labeled SMS record loaded from data/raw/spam.csv."""

    record_id: int
    label: str
    text: str
    normalized_text: str
    normalized_hash: str


@dataclass(frozen=True)
class DeduplicationStats:
    """Counts tracked during near-duplicate deduplication."""

    raw_rows: int
    deduplicated_rows: int
    duplicates_removed: int
    empty_normalized_removed: int
    conflicting_label_duplicates: int


@dataclass(frozen=True)
class SplitDataset:
    """Stratified leak-free train/validation/test split."""

    train: list[DatasetRecord]
    val: list[DatasetRecord]
    test: list[DatasetRecord]
    seed: int
    dedup_stats: DeduplicationStats


@dataclass(frozen=True)
class ClassificationMetrics:
    """Measured classification evaluation metrics (positive class = 'spam')."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    tp: int
    fp: int
    tn: int
    fn: int
    confusion_matrix: dict[str, dict[str, int]]
    class_distribution: dict[str, int]


@dataclass(frozen=True)
class ErrorExample:
    """Single false-positive or false-negative test example with explanation."""

    record_id: int
    actual_label: str
    predicted_label: str
    spam_score: float
    text: str
    normalized_text: str
    top_tokens: list[tuple[str, float]]
    root_cause: str


def _canonical_dedup_key(normalized_text: str) -> str:
    """Canonical token-level representation for punctuation-invariant deduplication."""
    return " ".join(tokenize(normalized_text, already_normalized=True))


def _hash_normalized(normalized_text: str) -> str:
    canonical = _canonical_dedup_key(normalized_text)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_sms_spam_csv(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    *,
    encoding: str = "latin-1",
) -> list[DatasetRecord]:
    """Load raw spam.csv preserving original text and normalized form."""
    path = Path(csv_path)
    records: list[DatasetRecord] = []
    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Empty CSV file: {path}")
        for idx, row in enumerate(reader, start=1):
            if len(row) < 2:
                continue
            label = row[0].strip().lower()
            text = row[1]
            if label not in ("ham", "spam"):
                raise ValueError(f"Unexpected label {label!r} at data row {idx}.")
            norm = normalize_text(text)
            records.append(
                DatasetRecord(
                    record_id=idx,
                    label=label,
                    text=text,
                    normalized_text=norm,
                    normalized_hash=_hash_normalized(norm),
                )
            )
    return records


def deduplicate_records(
    records: Sequence[DatasetRecord],
) -> tuple[list[DatasetRecord], DeduplicationStats]:
    """Deterministically remove empty and near-duplicate normalized texts."""
    seen_by_hash: dict[str, DatasetRecord] = {}
    conflicting = 0
    empty_removed = 0
    dup_removed = 0

    for rec in records:
        if not _canonical_dedup_key(rec.normalized_text):
            empty_removed += 1
            continue
        existing = seen_by_hash.get(rec.normalized_hash)
        if existing is not None:
            dup_removed += 1
            if existing.label != rec.label:
                conflicting += 1
            continue
        seen_by_hash[rec.normalized_hash] = rec

    deduped = list(seen_by_hash.values())
    stats = DeduplicationStats(
        raw_rows=len(records),
        deduplicated_rows=len(deduped),
        duplicates_removed=dup_removed,
        empty_normalized_removed=empty_removed,
        conflicting_label_duplicates=conflicting,
    )
    return deduped, stats


def stratified_split_deduplicated(
    records: Sequence[DatasetRecord],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> SplitDataset:
    """Deduplicate by normalized text hash and perform seeded stratified split."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total_ratio:.6f}."
        )

    deduped, dedup_stats = deduplicate_records(records)
    by_label: dict[str, list[DatasetRecord]] = {}
    for rec in deduped:
        by_label.setdefault(rec.label, []).append(rec)

    rng = random.Random(seed)
    train: list[DatasetRecord] = []
    val: list[DatasetRecord] = []
    test: list[DatasetRecord] = []

    for label in sorted(by_label.keys()):
        group = sorted(
            by_label[label],
            key=lambda r: (r.normalized_hash, r.record_id),
        )
        rng.shuffle(group)
        n = len(group)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)

        train.extend(group[:n_train])
        val.extend(group[n_train : n_train + n_val])
        test.extend(group[n_train + n_val :])

    # Deterministic ordering within splits
    train.sort(key=lambda r: (r.normalized_hash, r.record_id))
    val.sort(key=lambda r: (r.normalized_hash, r.record_id))
    test.sort(key=lambda r: (r.normalized_hash, r.record_id))

    # Assert zero leakage across splits
    train_hashes = {r.normalized_hash for r in train}
    val_hashes = {r.normalized_hash for r in val}
    test_hashes = {r.normalized_hash for r in test}
    assert not (train_hashes & val_hashes), "Train/val hash overlap detected."
    assert not (train_hashes & test_hashes), "Train/test hash overlap detected."
    assert not (val_hashes & test_hashes), "Val/test hash overlap detected."

    return SplitDataset(
        train=train,
        val=val,
        test=test,
        seed=seed,
        dedup_stats=dedup_stats,
    )


def compute_pr_auc(
    y_true: Sequence[str],
    y_scores_positive: Sequence[float],
    *,
    positive_label: str = "spam",
) -> float:
    """Compute tie-invariant step Average Precision (PR-AUC) for positive_label."""
    if len(y_true) != len(y_scores_positive):
        raise ValueError("y_true and y_scores_positive must have equal length.")
    total_positives = sum(1 for label in y_true if label == positive_label)
    if total_positives == 0:
        return 0.0

    # Group by identical score descending so tied predictions are evaluated together
    pairs = sorted(
        zip(y_scores_positive, y_true),
        key=lambda item: item[0],
        reverse=True,
    )

    tp = 0
    fp = 0
    prev_recall = 0.0
    pr_auc = 0.0

    i = 0
    n = len(pairs)
    while i < n:
        score = pairs[i][0]
        j = i
        while j < n and pairs[j][0] == score:
            if pairs[j][1] == positive_label:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / total_positives
        precision = tp / (tp + fp)
        pr_auc += (recall - prev_recall) * precision
        prev_recall = recall
        i = j

    return pr_auc


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_scores_positive: Sequence[float],
    *,
    positive_label: str = "spam",
) -> ClassificationMetrics:
    """Compute confusion matrix, precision, recall, F1, accuracy, and PR-AUC."""
    if not (len(y_true) == len(y_pred) == len(y_scores_positive)):
        raise ValueError("All evaluation sequences must have equal length.")
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty evaluation sequence.")

    negative_label = "ham" if positive_label == "spam" else "negative"
    tp = fp = tn = fn = 0
    dist: dict[str, int] = {}

    for actual, pred in zip(y_true, y_pred):
        dist[actual] = dist.get(actual, 0) + 1
        if actual == positive_label and pred == positive_label:
            tp += 1
        elif actual != positive_label and pred == positive_label:
            fp += 1
        elif actual != positive_label and pred != positive_label:
            tn += 1
        else:
            fn += 1

    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    pr_auc = compute_pr_auc(y_true, y_scores_positive, positive_label=positive_label)

    return ClassificationMetrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        pr_auc=pr_auc,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        confusion_matrix={
            negative_label: {negative_label: tn, positive_label: fp},
            positive_label: {negative_label: fn, positive_label: tp},
        },
        class_distribution=dist,
    )


def _infer_error_root_cause(
    rec: DatasetRecord,
    actual: str,
    predicted: str,
    row: dict[int, float],
    top_tokens: list[tuple[str, float]],
) -> str:
    tokens = tokenize(rec.normalized_text, already_normalized=True)
    in_vocab = len(row)
    if actual == "ham" and predicted == "spam":
        if "__num_long__" in tokens or "__num__" in tokens or "__url__" in tokens:
            return (
                "Ham message contains numeric/URL placeholder tokens strongly "
                "correlated with spam in the SMS corpus."
            )
        if len(tokens) <= 4:
            return (
                "Very short ham message where 1-2 ambiguous tokens outweighed "
                "the ham class prior."
            )
        if in_vocab == 0:
            return "No in-vocabulary tokens; prediction fell back to class prior."
        pos_drivers = [tok for tok, llr in top_tokens if llr > 0]
        return (
            "Ham phrasing shares high-spam-LLR vocabulary tokens "
            f"({', '.join(pos_drivers[:3]) or 'mixed tokens'})."
        )
    # False negative: actual == "spam" and predicted == "ham"
    if in_vocab == 0 or len(row) < max(1, len(set(tokens)) // 2):
        return (
            "Spam message relies heavily on out-of-vocabulary slang/obfuscation "
            "not seen in training, weakening spam likelihood."
        )
    if len(tokens) <= 6:
        return (
            "Short/conversational spam wording lacks classic promotional keywords "
            "and falls below the ham prior."
        )
    return (
        "Spam message uses conversational or polite phrasing whose ham-leaning "
        "tokens outweigh sparse spam indicators."
    )


def collect_error_examples(
    records: Sequence[DatasetRecord],
    features: Sequence[dict[int, float]],
    y_pred: Sequence[str],
    y_scores_spam: Sequence[float],
    vectorizer: TextVectorizer,
    model: MultinomialNaiveBayes,
) -> tuple[list[ErrorExample], list[ErrorExample]]:
    """Collect real false-positive and false-negative examples with root-cause notes."""
    fps: list[ErrorExample] = []
    fns: list[ErrorExample] = []

    for rec, row, pred, score in zip(records, features, y_pred, y_scores_spam):
        if rec.label == pred:
            continue
        top_tokens = model.explain_row(
            row, vectorizer.vocabulary_, positive_class="spam", negative_class="ham", top_k=5
        )
        cause = _infer_error_root_cause(rec, rec.label, pred, row, top_tokens)
        ex = ErrorExample(
            record_id=rec.record_id,
            actual_label=rec.label,
            predicted_label=pred,
            spam_score=score,
            text=rec.text,
            normalized_text=rec.normalized_text,
            top_tokens=top_tokens,
            root_cause=cause,
        )
        if rec.label == "ham" and pred == "spam":
            fps.append(ex)
        elif rec.label == "spam" and pred == "ham":
            fns.append(ex)

    fps.sort(key=lambda e: (-e.spam_score, e.record_id))
    fns.sort(key=lambda e: (e.spam_score, e.record_id))
    return fps, fns


def _class_counts(records: Sequence[DatasetRecord]) -> dict[str, int]:
    counts: dict[str, int] = {"ham": 0, "spam": 0}
    for rec in records:
        counts[rec.label] = counts.get(rec.label, 0) + 1
    return counts


def _escape_md_cell(text: str, max_len: int = 120) -> str:
    cleaned = " ".join(text.split()).replace("|", "\\|").replace("`", "'")
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _format_evaluation_report(
    *,
    csv_path: Path,
    model_path: Path,
    model_version: str,
    split: SplitDataset,
    vocab_size: int,
    tuning_results: Sequence[tuple[float, ClassificationMetrics]],
    best_alpha: float,
    val_metrics: ClassificationMetrics,
    test_metrics: ClassificationMetrics,
    fps: Sequence[ErrorExample],
    fns: Sequence[ErrorExample],
    generated_at: str,
) -> str:
    train_dist = _class_counts(split.train)
    val_dist = _class_counts(split.val)
    test_dist = _class_counts(split.test)
    dedup = split.dedup_stats
    total_dedup = dedup.deduplicated_rows
    total_ham = train_dist["ham"] + val_dist["ham"] + test_dist["ham"]
    total_spam = train_dist["spam"] + val_dist["spam"] + test_dist["spam"]

    lines: list[str] = [
        "# Member 1 Evaluation Report — Multinomial Naive Bayes (`message_intelligence`)",
        "",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **Model Version:** `{model_version}`",
        f"- **Frozen Artifact:** `{model_path.as_posix()}`",
        f"- **Source Dataset:** `{csv_path.as_posix()}`",
        f"- **Random Seed:** `{split.seed}`",
        "- **Scope Disclaimer:** Trained solely on SMS `ham`/`spam` labels. "
        "Class scores reflect normalized Naive Bayes posterior scores, **not** calibrated fraud probability.",
        "",
        "---",
        "",
        "## 1. Dataset Counts, Deduplication & Stratified Split",
        "",
        "Near-duplicate deduplication is performed **before** splitting using SHA-256 hashes of deterministically normalized message text (`ml_engine.preprocessing.normalize_text`) so identical/near-duplicate messages never leak across train, validation, and test splits.",
        "",
        "| Stage / Split | Total | `ham` | `spam` | Spam % |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Raw CSV rows | {dedup.raw_rows} | — | — | — |",
        f"| Removed (near-duplicate normalized text) | {dedup.duplicates_removed} | — | — | — |",
        f"| Removed (empty after normalization) | {dedup.empty_normalized_removed} | — | — | — |",
        f"| Conflicting-label duplicates skipped | {dedup.conflicting_label_duplicates} | — | — | — |",
        f"| **Deduplicated corpus** | **{total_dedup}** | **{total_ham}** | **{total_spam}** | **{100.0 * total_spam / total_dedup:.2f}%** |",
        f"| Train split (70%) | {len(split.train)} | {train_dist['ham']} | {train_dist['spam']} | {100.0 * train_dist['spam'] / len(split.train):.2f}% |",
        f"| Validation split (15%) | {len(split.val)} | {val_dist['ham']} | {val_dist['spam']} | {100.0 * val_dist['spam'] / len(split.val):.2f}% |",
        f"| Held-out Test split (15%) | {len(split.test)} | {test_dist['ham']} | {test_dist['spam']} | {100.0 * test_dist['spam'] / len(split.test):.2f}% |",
        "",
        f"- **Train-only vocabulary size (`TextVectorizer`, mode=`count`, unigrams):** `{vocab_size}` tokens",
        "",
        "---",
        "",
        "## 2. Validation Hyperparameter Tuning (Smoothing `alpha`)",
        "",
        "Vocabulary and token counts were fit **strictly on the training split**. Smoothing `alpha` was tuned **exclusively on the validation split** (criterion: highest validation F1, tie-broken by validation PR-AUC).",
        "",
        "| `alpha` | Val Accuracy | Val Precision | Val Recall | Val F1 | Val PR-AUC | Selected |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for alpha, m in tuning_results:
        sel = "YES" if alpha == best_alpha else ""
        lines.append(
            f"| {alpha:.2f} | {m.accuracy:.4f} | {m.precision:.4f} | "
            f"{m.recall:.4f} | {m.f1:.4f} | {m.pr_auc:.4f} | {sel} |"
        )

    lines.extend(
        [
            "",
            f"- **Selected `alpha`:** `{best_alpha}` (Val F1 = `{val_metrics.f1:.4f}`, Val PR-AUC = `{val_metrics.pr_auc:.4f}`)",
            "",
            "---",
            "",
            "## 3. Held-Out Test Split Evaluation (Frozen Model)",
            "",
            "Evaluated **once** on the held-out test split (`n = "
            f"{len(split.test)}`) using the frozen training-split model:",
            "",
            "| Metric (`spam` positive class) | Measured Value |",
            "| --- | ---: |",
            f"| Accuracy | {test_metrics.accuracy:.4f} |",
            f"| Precision | {test_metrics.precision:.4f} |",
            f"| Recall | {test_metrics.recall:.4f} |",
            f"| F1 Score | {test_metrics.f1:.4f} |",
            f"| PR-AUC (Average Precision) | {test_metrics.pr_auc:.4f} |",
            "",
            "### Confusion Matrix (Held-Out Test)",
            "",
            "| Actual \\ Predicted | Predicted `ham` | Predicted `spam` |",
            "| --- | ---: | ---: |",
            f"| **Actual `ham`** | {test_metrics.tn} (TN) | {test_metrics.fp} (FP) |",
            f"| **Actual `spam`** | {test_metrics.fn} (FN) | {test_metrics.tp} (TP) |",
            "",
            "---",
            "",
            "## 4. Test Error Analysis (Real False Positives & False Negatives)",
            "",
            f"- Total False Positives in held-out test: **{len(fps)}**",
            f"- Total False Negatives in held-out test: **{len(fns)}**",
            "",
            "### False Positives (`ham` misclassified as `spam`)",
            "",
        ]
    )

    if len(fps) < 5:
        lines.append(
            f"> Note: Only {len(fps)} false positive(s) occurred in the held-out test split; all are reported below."
        )
        lines.append("")

    if fps:
        lines.extend(
            [
                "| Row ID | `spam` score | Top Driving Tokens (LLR) | Snippet | Root Cause |",
                "| ---: | ---: | --- | --- | --- |",
            ]
        )
        for ex in fps[:5]:
            tok_str = ", ".join(f"`{t}` ({v:+.2f})" for t, v in ex.top_tokens[:3])
            lines.append(
                f"| {ex.record_id} | {ex.spam_score:.4f} | {tok_str} | "
                f"{_escape_md_cell(ex.text)} | {ex.root_cause} |"
            )
    else:
        lines.append("No false positives occurred on the held-out test split.")

    lines.extend(
        [
            "",
            "### False Negatives (`spam` misclassified as `ham`)",
            "",
        ]
    )

    if len(fns) < 5:
        lines.append(
            f"> Note: Only {len(fns)} false negative(s) occurred in the held-out test split; all are reported below."
        )
        lines.append("")

    if fns:
        lines.extend(
            [
                "| Row ID | `spam` score | Top Driving Tokens (LLR) | Snippet | Root Cause |",
                "| ---: | ---: | --- | --- | --- |",
            ]
        )
        for ex in fns[:5]:
            tok_str = ", ".join(f"`{t}` ({v:+.2f})" for t, v in ex.top_tokens[:3])
            lines.append(
                f"| {ex.record_id} | {ex.spam_score:.4f} | {tok_str} | "
                f"{_escape_md_cell(ex.text)} | {ex.root_cause} |"
            )
    else:
        lines.append("No false negatives occurred on the held-out test split.")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Mathematical Derivation Summary",
            "",
            "- **Class prior:** $P(c) = N_c / N$",
            "- **Additive (Laplace) smoothed likelihood:** "
            "$P(w_j \\mid c) = \\frac{\\text{count}(w_j, c) + \\alpha}{\\sum_{k=1}^{|V|} \\text{count}(w_k, c) + \\alpha |V|}$",
            "- **Log posterior score:** "
            "$\\text{score}(c \\mid x) = \\log P(c) + \\sum_{j: x_j > 0} x_j \\log P(w_j \\mid c)$",
            "- **Normalized class scores:** Computed via log-sum-exp across `ham` and `spam`.",
            "",
        ]
    )

    return "\n".join(lines)


def run_training_and_evaluation(
    *,
    csv_path: str | Path = DEFAULT_CSV_PATH,
    model_output_path: str | Path = DEFAULT_MODEL_PATH,
    report_output_path: str | Path = DEFAULT_REPORT_PATH,
    seed: int = DEFAULT_SEED,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> dict[str, Any]:
    """Run leak-free training, validation tuning, frozen export, and test evaluation."""
    csv_p = Path(csv_path)
    model_p = Path(model_output_path)
    report_p = Path(report_output_path)

    raw_records = load_sms_spam_csv(csv_p)
    split = stratified_split_deduplicated(raw_records, seed=seed)

    train_texts = [r.text for r in split.train]
    train_labels = [r.label for r in split.train]
    val_texts = [r.text for r in split.val]
    val_labels = [r.label for r in split.val]
    test_texts = [r.text for r in split.test]
    test_labels = [r.label for r in split.test]

    # Fit vectorizer strictly on training texts
    vectorizer = TextVectorizer(mode="count", ngram_range=(1, 1), min_df=1)
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)

    # Tune smoothing alpha strictly on validation split
    tuning_results: list[tuple[float, ClassificationMetrics]] = []
    best_alpha: Optional[float] = None
    best_model: Optional[MultinomialNaiveBayes] = None
    best_val_metrics: Optional[ClassificationMetrics] = None
    best_key: Optional[tuple[float, float, float]] = None

    for alpha in alpha_grid:
        candidate = MultinomialNaiveBayes(alpha=alpha, model_version=model_version)
        candidate.fit(X_train, train_labels, n_features=vectorizer.vocab_size)
        val_preds = candidate.predict(X_val)
        val_scores = [p["spam"] for p in candidate.predict_proba(X_val)]
        val_m = compute_metrics(val_labels, val_preds, val_scores, positive_label="spam")
        tuning_results.append((float(alpha), val_m))

        score_key = (
            round(val_m.f1, 12),
            round(val_m.pr_auc, 12),
            -abs(float(alpha) - 1.0),
        )
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_alpha = float(alpha)
            best_model = candidate
            best_val_metrics = val_m

    assert best_model is not None and best_alpha is not None and best_val_metrics is not None

    # Evaluate the frozen model once on the held-out test split
    test_preds = best_model.predict(X_test)
    test_scores = [p["spam"] for p in best_model.predict_proba(X_test)]
    test_metrics = compute_metrics(
        test_labels, test_preds, test_scores, positive_label="spam"
    )
    fps, fns = collect_error_examples(
        split.test, X_test, test_preds, test_scores, vectorizer, best_model
    )

    generated_at = (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )

    artifact = {
        "model_version": model_version,
        "generated_at": generated_at,
        "training_metadata": {
            "dataset": str(csv_p.as_posix()),
            "seed": seed,
            "best_alpha": best_alpha,
            "dedup_stats": {
                "raw_rows": split.dedup_stats.raw_rows,
                "deduplicated_rows": split.dedup_stats.deduplicated_rows,
                "duplicates_removed": split.dedup_stats.duplicates_removed,
                "empty_normalized_removed": split.dedup_stats.empty_normalized_removed,
                "conflicting_label_duplicates": split.dedup_stats.conflicting_label_duplicates,
            },
            "split_counts": {
                "train": len(split.train),
                "val": len(split.val),
                "test": len(split.test),
            },
            "val_metrics": {
                "accuracy": best_val_metrics.accuracy,
                "precision": best_val_metrics.precision,
                "recall": best_val_metrics.recall,
                "f1": best_val_metrics.f1,
                "pr_auc": best_val_metrics.pr_auc,
            },
            "test_metrics": {
                "accuracy": test_metrics.accuracy,
                "precision": test_metrics.precision,
                "recall": test_metrics.recall,
                "f1": test_metrics.f1,
                "pr_auc": test_metrics.pr_auc,
                "tp": test_metrics.tp,
                "fp": test_metrics.fp,
                "tn": test_metrics.tn,
                "fn": test_metrics.fn,
            },
        },
        "vectorizer": vectorizer.to_dict(),
        "naive_bayes": best_model.to_dict(),
    }

    model_p.parent.mkdir(parents=True, exist_ok=True)
    model_p.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    report_md = _format_evaluation_report(
        csv_path=csv_p,
        model_path=model_p,
        model_version=model_version,
        split=split,
        vocab_size=vectorizer.vocab_size,
        tuning_results=tuning_results,
        best_alpha=best_alpha,
        val_metrics=best_val_metrics,
        test_metrics=test_metrics,
        fps=fps,
        fns=fns,
        generated_at=generated_at,
    )
    report_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.write_text(report_md, encoding="utf-8")

    return {
        "model_path": str(model_p),
        "report_path": str(report_p),
        "best_alpha": best_alpha,
        "vocab_size": vectorizer.vocab_size,
        "test_metrics": test_metrics,
        "fp_count": len(fps),
        "fn_count": len(fns),
    }


if __name__ == "__main__":
    summary = run_training_and_evaluation()
    m: ClassificationMetrics = summary["test_metrics"]
    print(
        f"Saved model: {summary['model_path']}\n"
        f"Saved report: {summary['report_path']}\n"
        f"Best alpha={summary['best_alpha']}, vocab={summary['vocab_size']}\n"
        f"Test Precision={m.precision:.4f}, Recall={m.recall:.4f}, "
        f"F1={m.f1:.4f}, PR-AUC={m.pr_auc:.4f}, "
        f"FP={summary['fp_count']}, FN={summary['fn_count']}"
    )
