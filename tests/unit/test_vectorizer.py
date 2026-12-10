"""Unit tests for from-scratch TextVectorizer (Count & TF-IDF)."""

import math
import unittest

from ml_engine.vectorizer import TextVectorizer


class TestTextVectorizer(unittest.TestCase):
    def test_train_only_fit_and_unseen_tokens_ignored(self) -> None:
        train_texts = ["free prize claim", "meeting tomorrow morning"]
        vec = TextVectorizer(mode="count").fit(train_texts)
        vocab_before = dict(vec.vocabulary_)

        rows = vec.transform(["unseen token free xyzzy"])
        self.assertEqual(vec.vocabulary_, vocab_before)
        self.assertEqual(rows[0], {vec.vocabulary_["free"]: 1.0})

    def test_empty_and_punctuation_only_docs_produce_zero_vectors(self) -> None:
        vec = TextVectorizer(mode="tfidf").fit(["hello world", "spam message"])
        rows = vec.transform(["", "!!! --- ???", "totallyunseentoken"])
        self.assertEqual(rows, [{}, {}, {}])
        dense = vec.to_dense(rows)
        self.assertEqual(dense, [[0.0] * vec.vocab_size] * 3)

    def test_empty_training_corpus_raises_and_punctuation_corpus_safe(self) -> None:
        with self.assertRaises(ValueError):
            TextVectorizer().fit([])

        vec = TextVectorizer(mode="tfidf").fit(["...", "!!!"])
        self.assertEqual(vec.vocab_size, 0)
        self.assertEqual(vec.transform(["hello"]), [{}])

    def test_tfidf_l2_norm_and_serialization_roundtrip(self) -> None:
        train_texts = ["free cash prize", "cash now", "meeting at ten"]
        vec = TextVectorizer(mode="tfidf", norm="l2").fit(train_texts)
        rows = vec.transform(["free cash"])
        sq_sum = sum(v * v for v in rows[0].values())
        self.assertAlmostEqual(sq_sum, 1.0, places=6)

        restored = TextVectorizer.from_dict(vec.to_dict())
        self.assertEqual(restored.vocabulary_, vec.vocabulary_)
        self.assertEqual(restored.transform(["free cash"]), rows)

    def test_unfitted_transform_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            TextVectorizer().transform(["hello"])


if __name__ == "__main__":
    unittest.main()
