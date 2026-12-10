"""From-scratch Multinomial Naive Bayes classifier with Laplace smoothing.

Owned by Member 1 (`message_intelligence` pipeline).
Mathematical formulation:
- Class prior:
    P(c) = N_c / N
    log P(c) = log(N_c) - log(N)
- Token likelihood with additive (Laplace) smoothing alpha > 0:
    P(w_j | c) = (count(w_j, c) + alpha) / (sum_k count(w_k, c) + alpha * |V|)
- Log posterior score for sparse document vector x:
    log_score(c | x) = log P(c) + sum_{j: x_j > 0} x_j * log P(w_j | c)
- Normalized class scores via log-sum-exp (NOT calibrated fraud probability).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

from ml_engine.vectorizer import SparseFeatureRow


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output compatible with Contract v1.1 model_metadata."""

    predicted_class: str
    class_scores: dict[str, float]
    log_posteriors: dict[str, float]
    model_confidence: float


def _log_sum_exp(values: Sequence[float]) -> float:
    max_val = max(values)
    total = sum(math.exp(v - max_val) for v in values)
    return max_val + math.log(total)


class MultinomialNaiveBayes:
    """From-scratch Multinomial Naive Bayes in log-space."""

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        model_version: str = "nb-m1-v1.1",
    ) -> None:
        if alpha <= 0.0:
            raise ValueError(f"Smoothing parameter alpha must be > 0, got {alpha}.")
        self.alpha = float(alpha)
        self.model_version = model_version

        self.classes_: list[str] = []
        self.class_counts_: dict[str, int] = {}
        self.class_log_priors_: dict[str, float] = {}
        self.feature_log_probs_: dict[str, list[float]] = {}
        self.class_token_totals_: dict[str, float] = {}
        self.n_features_: int = 0
        self.n_train_samples_: int = 0
        self.is_fitted_: bool = False

    def _row_to_sparse(
        self, row: SparseFeatureRow | Sequence[float]
    ) -> SparseFeatureRow:
        if isinstance(row, dict):
            return row
        return {idx: float(val) for idx, val in enumerate(row) if val > 0.0}

    def fit(
        self,
        X: Sequence[SparseFeatureRow | Sequence[float]],
        y: Sequence[str],
        *,
        n_features: Optional[int] = None,
    ) -> MultinomialNaiveBayes:
        """Fit Multinomial Naive Bayes parameters from training feature rows and labels."""
        if len(X) == 0:
            raise ValueError("Cannot fit MultinomialNaiveBayes on empty training data.")
        if len(X) != len(y):
            raise ValueError(
                f"Mismatched lengths: len(X)={len(X)} != len(y)={len(y)}."
            )

        sparse_rows = [self._row_to_sparse(row) for row in X]

        if n_features is None:
            max_idx = -1
            for row in sparse_rows:
                if row:
                    max_idx = max(max_idx, max(row.keys()))
            inferred_features = max_idx + 1 if max_idx >= 0 else 0
            # Handle dense rows if passed directly
            if X and not isinstance(X[0], dict):
                inferred_features = max(inferred_features, len(X[0]))
            n_features = inferred_features

        if n_features < 0:
            raise ValueError(f"n_features must be >= 0, got {n_features}.")

        classes = sorted({str(label) for label in y})
        n_docs = len(y)

        class_counts: dict[str, int] = {c: 0 for c in classes}
        feature_counts: dict[str, list[float]] = {
            c: [0.0] * n_features for c in classes
        }
        token_totals: dict[str, float] = {c: 0.0 for c in classes}

        for row, label in zip(sparse_rows, y):
            c = str(label)
            class_counts[c] += 1
            counts_c = feature_counts[c]
            for idx, weight in row.items():
                if weight < 0.0:
                    raise ValueError(
                        f"MultinomialNaiveBayes requires non-negative feature values, got {weight}."
                    )
                if 0 <= idx < n_features and weight > 0.0:
                    counts_c[idx] += weight
                    token_totals[c] += weight

        log_n_docs = math.log(n_docs)
        class_log_priors = {
            c: math.log(class_counts[c]) - log_n_docs for c in classes
        }

        feature_log_probs: dict[str, list[float]] = {}
        alpha = self.alpha
        for c in classes:
            if n_features == 0:
                feature_log_probs[c] = []
            else:
                denom = token_totals[c] + alpha * n_features
                log_denom = math.log(denom)
                feature_log_probs[c] = [
                    math.log(count + alpha) - log_denom
                    for count in feature_counts[c]
                ]

        self.classes_ = classes
        self.class_counts_ = class_counts
        self.class_log_priors_ = class_log_priors
        self.feature_log_probs_ = feature_log_probs
        self.class_token_totals_ = token_totals
        self.n_features_ = n_features
        self.n_train_samples_ = n_docs
        self.is_fitted_ = True
        return self

    def predict_log_posteriors_row(
        self, row: SparseFeatureRow | Sequence[float]
    ) -> dict[str, float]:
        """Compute unnormalized log-posterior scores log P(c) + sum x_j log P(w_j | c)."""
        if not self.is_fitted_:
            raise RuntimeError(
                "MultinomialNaiveBayes must be fitted before predicting."
            )

        sparse = self._row_to_sparse(row)
        scores: dict[str, float] = {}
        n_features = self.n_features_

        for c in self.classes_:
            score = self.class_log_priors_[c]
            log_probs_c = self.feature_log_probs_[c]
            if n_features > 0:
                for idx, val in sparse.items():
                    if 0 <= idx < n_features and val > 0.0:
                        score += val * log_probs_c[idx]
            scores[c] = score
        return scores

    def predict_one(
        self, row: SparseFeatureRow | Sequence[float]
    ) -> PredictionResult:
        """Predict class, normalized class_scores, and confidence for one row."""
        log_posteriors = self.predict_log_posteriors_row(row)
        lse = _log_sum_exp(list(log_posteriors.values()))
        class_scores = {
            c: math.exp(score - lse) for c, score in log_posteriors.items()
        }
        # Deterministic max with alphabetical tie-breaking via self.classes_ order
        best_class = max(
            self.classes_, key=lambda c: (log_posteriors[c], c)
        )
        return PredictionResult(
            predicted_class=best_class,
            class_scores=class_scores,
            log_posteriors=log_posteriors,
            model_confidence=class_scores[best_class],
        )

    def predict_proba(
        self, X: Sequence[SparseFeatureRow | Sequence[float]]
    ) -> list[dict[str, float]]:
        """Return normalized posterior class_scores for each row in X."""
        return [self.predict_one(row).class_scores for row in X]

    def predict(
        self, X: Sequence[SparseFeatureRow | Sequence[float]]
    ) -> list[str]:
        """Return predicted class labels for each row in X."""
        return [self.predict_one(row).predicted_class for row in X]

    def explain_row(
        self,
        row: SparseFeatureRow | Sequence[float],
        vocabulary: Mapping[str, int],
        *,
        positive_class: str = "spam",
        negative_class: str = "ham",
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Return top contributing tokens by weighted log-likelihood ratio."""
        if not self.is_fitted_:
            raise RuntimeError("MultinomialNaiveBayes must be fitted before explaining.")
        if (
            positive_class not in self.feature_log_probs_
            or negative_class not in self.feature_log_probs_
        ):
            return []

        inv_vocab = {idx: tok for tok, idx in vocabulary.items()}
        sparse = self._row_to_sparse(row)
        pos_lp = self.feature_log_probs_[positive_class]
        neg_lp = self.feature_log_probs_[negative_class]

        contributions: list[tuple[str, float]] = []
        for idx, weight in sparse.items():
            if 0 <= idx < self.n_features_ and weight > 0.0:
                tok = inv_vocab.get(idx)
                if tok is not None:
                    llr = weight * (pos_lp[idx] - neg_lp[idx])
                    contributions.append((tok, llr))

        contributions.sort(key=lambda item: (-abs(item[1]), item[0]))
        return contributions[:top_k]

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted Multinomial Naive Bayes parameters."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted MultinomialNaiveBayes.")
        return {
            "alpha": self.alpha,
            "model_version": self.model_version,
            "classes": list(self.classes_),
            "class_counts": dict(self.class_counts_),
            "class_log_priors": dict(self.class_log_priors_),
            "feature_log_probs": {
                c: list(vals) for c, vals in self.feature_log_probs_.items()
            },
            "class_token_totals": dict(self.class_token_totals_),
            "n_features": self.n_features_,
            "n_train_samples": self.n_train_samples_,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MultinomialNaiveBayes:
        """Restore a frozen MultinomialNaiveBayes from serialized parameters."""
        model = cls(
            alpha=float(payload["alpha"]),
            model_version=str(payload["model_version"]),
        )
        model.classes_ = [str(c) for c in payload["classes"]]
        model.class_counts_ = {
            str(k): int(v) for k, v in payload["class_counts"].items()
        }
        model.class_log_priors_ = {
            str(k): float(v) for k, v in payload["class_log_priors"].items()
        }
        model.feature_log_probs_ = {
            str(k): [float(x) for x in v]
            for k, v in payload["feature_log_probs"].items()
        }
        model.class_token_totals_ = {
            str(k): float(v) for k, v in payload["class_token_totals"].items()
        }
        model.n_features_ = int(payload["n_features"])
        model.n_train_samples_ = int(payload["n_train_samples"])
        model.is_fitted_ = True
        return model
