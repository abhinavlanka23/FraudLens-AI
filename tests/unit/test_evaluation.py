"""Unit tests for evaluation splitting, deduplication, and metrics."""

import json
from pathlib import Path
import unittest

from ml_engine.evaluation import (
    DEFAULT_CSV_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORT_PATH,
    DatasetRecord,
    compute_metrics,
    compute_pr_auc,
    stratified_split_deduplicated,
)
from ml_engine.preprocessing import normalize_text, tokenize
import hashlib


class TestEvaluation(unittest.TestCase):
    def _make_rec(self, idx: int, label: str, text: str) -> DatasetRecord:
        norm = normalize_text(text)
        canonical = " ".join(tokenize(norm, already_normalized=True))
        h = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return DatasetRecord(
            record_id=idx,
            label=label,
            text=text,
            normalized_text=norm,
            normalized_hash=h,
        )

    def test_deduplication_prevents_near_duplicate_split_leakage(self) -> None:
        records = [
            self._make_rec(1, "spam", "Free prize call 12345 now!"),
            self._make_rec(2, "spam", "FREE prize call 99999 now!!!"),
            self._make_rec(3, "spam", "Claim cash reward today"),
            self._make_rec(4, "spam", "Win bonus gift voucher"),
            self._make_rec(5, "ham", "See you at lunch tomorrow"),
            self._make_rec(6, "ham", "See you at lunch tomorrow!!"),
            self._make_rec(7, "ham", "Meeting moved to 3pm"),
            self._make_rec(8, "ham", "Please review the attached notes"),
            self._make_rec(9, "ham", "Running five minutes late"),
        ]
        split = stratified_split_deduplicated(records, seed=42)
        self.assertEqual(split.dedup_stats.duplicates_removed, 2)
        train_h = {r.normalized_hash for r in split.train}
        val_h = {r.normalized_hash for r in split.val}
        test_h = {r.normalized_hash for r in split.test}
        self.assertFalse(train_h & val_h)
        self.assertFalse(train_h & test_h)
        self.assertFalse(val_h & test_h)

    def test_metrics_and_pr_auc(self) -> None:
        y_true = ["spam", "spam", "ham", "ham"]
        y_pred = ["spam", "ham", "ham", "spam"]
        y_scores = [0.95, 0.30, 0.10, 0.80]
        m = compute_metrics(y_true, y_pred, y_scores, positive_label="spam")
        self.assertEqual((m.tp, m.fp, m.tn, m.fn), (1, 1, 1, 1))
        self.assertAlmostEqual(m.precision, 0.5)
        self.assertAlmostEqual(m.recall, 0.5)
        self.assertAlmostEqual(m.f1, 0.5)
        self.assertAlmostEqual(compute_pr_auc(y_true, y_scores), 5.0 / 6.0)

    def test_frozen_artifact_and_report_exist_and_are_valid(self) -> None:
        self.assertTrue(DEFAULT_CSV_PATH.is_file())
        self.assertTrue(DEFAULT_MODEL_PATH.is_file())
        self.assertTrue(DEFAULT_REPORT_PATH.is_file())

        artifact = json.loads(DEFAULT_MODEL_PATH.read_text(encoding="utf-8"))
        self.assertIn("model_version", artifact)
        self.assertIn("vectorizer", artifact)
        self.assertIn("naive_bayes", artifact)
        meta = artifact["training_metadata"]
        self.assertEqual(meta["seed"], 42)
        self.assertEqual(
            meta["split_counts"]["train"]
            + meta["split_counts"]["val"]
            + meta["split_counts"]["test"],
            meta["dedup_stats"]["deduplicated_rows"],
        )


if __name__ == "__main__":
    unittest.main()
