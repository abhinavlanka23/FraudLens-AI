"""Unit tests for from-scratch MultinomialNaiveBayes classifier."""

import math
import unittest

from ml_engine.naive_bayes import MultinomialNaiveBayes
from ml_engine.vectorizer import TextVectorizer


class TestMultinomialNaiveBayes(unittest.TestCase):
    def test_exact_log_space_math_with_laplace_smoothing(self) -> None:
        # 2 classes, 2 features:
        # doc0 (ham):  [2, 0]
        # doc1 (spam): [0, 2]
        X = [{0: 2.0}, {1: 2.0}]
        y = ["ham", "spam"]
        nb = MultinomialNaiveBayes(alpha=1.0).fit(X, y, n_features=2)

        # Prior = 0.5 each -> log(0.5)
        # For ham: total_tokens = 2, denom = 2 + 1*2 = 4 -> P(f0|ham)=3/4, P(f1|ham)=1/4
        # For spam: total_tokens = 2, denom = 4 -> P(f0|spam)=1/4, P(f1|spam)=3/4
        res = nb.predict_one({0: 1.0})
        expected_ham_log = math.log(0.5) + math.log(3.0 / 4.0)
        expected_spam_log = math.log(0.5) + math.log(1.0 / 4.0)
        self.assertAlmostEqual(res.log_posteriors["ham"], expected_ham_log, places=9)
        self.assertAlmostEqual(res.log_posteriors["spam"], expected_spam_log, places=9)
        self.assertEqual(res.predicted_class, "ham")
        self.assertAlmostEqual(sum(res.class_scores.values()), 1.0, places=9)
        self.assertAlmostEqual(res.class_scores["ham"], 0.75, places=9)

    def test_zero_count_and_unseen_tokens_fall_back_to_prior(self) -> None:
        vec = TextVectorizer(mode="count").fit(["free prize", "meeting today", "team lunch"])
        X = vec.transform(["free prize", "meeting today", "team lunch"])
        y = ["spam", "ham", "ham"]
        nb = MultinomialNaiveBayes(alpha=1.0).fit(X, y, n_features=vec.vocab_size)

        # Unseen / empty doc -> zero vector -> class_scores equal priors (2/3 ham, 1/3 spam)
        empty_row = vec.transform(["zzzzz unseen ???"])[0]
        res = nb.predict_one(empty_row)
        self.assertEqual(res.predicted_class, "ham")
        self.assertAlmostEqual(res.class_scores["ham"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(res.class_scores["spam"], 1.0 / 3.0, places=9)

    def test_one_class_and_empty_vocab_edge_cases(self) -> None:
        nb_one = MultinomialNaiveBayes(alpha=1.0).fit([{0: 1.0}, {0: 2.0}], ["ham", "ham"], n_features=1)
        res = nb_one.predict_one({0: 1.0})
        self.assertEqual(res.predicted_class, "ham")
        self.assertEqual(res.class_scores, {"ham": 1.0})

        nb_empty_vocab = MultinomialNaiveBayes(alpha=1.0).fit([{}, {}], ["ham", "spam"], n_features=0)
        res_empty = nb_empty_vocab.predict_one({})
        self.assertAlmostEqual(res_empty.class_scores["ham"], 0.5, places=9)
        self.assertAlmostEqual(res_empty.class_scores["spam"], 0.5, places=9)

    def test_rejects_empty_training_bad_alpha_and_negative_features(self) -> None:
        with self.assertRaises(ValueError):
            MultinomialNaiveBayes(alpha=0.0)
        with self.assertRaises(ValueError):
            MultinomialNaiveBayes().fit([], [])
        with self.assertRaises(ValueError):
            MultinomialNaiveBayes().fit([{0: -1.0}], ["ham"], n_features=1)

    def test_serialization_and_explain_row(self) -> None:
        vec = TextVectorizer(mode="count").fit(["free cash win", "see you at lunch"])
        X = vec.transform(["free cash win", "see you at lunch"])
        nb = MultinomialNaiveBayes(alpha=1.0).fit(X, ["spam", "ham"], n_features=vec.vocab_size)

        restored = MultinomialNaiveBayes.from_dict(nb.to_dict())
        row = vec.transform(["free win"])[0]
        self.assertEqual(restored.predict_one(row).predicted_class, "spam")
        top = restored.explain_row(row, vec.vocabulary_, top_k=2)
        self.assertEqual({tok for tok, _ in top}, {"free", "win"})


if __name__ == "__main__":
    unittest.main()
