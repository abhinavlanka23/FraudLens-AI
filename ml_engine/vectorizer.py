"""From-scratch Count and TF-IDF text vectorizer with train-only fitting.

Owned by Member 1 (`message_intelligence` pipeline).
Rules:
- Vocabulary and IDF weights are learned strictly in `fit()` on training data.
- `transform()` is strictly frozen and ignores out-of-vocabulary tokens.
- Uses sparse `{feature_idx: value}` rows for memory efficiency and speed,
  with dense conversion helpers for inspection and testing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

from ml_engine.preprocessing import tokenize


SparseFeatureRow = dict[int, float]


@dataclass(frozen=True)
class VectorizerConfig:
    """Configuration parameters for TextVectorizer."""

    mode: str = "tfidf"  # "count" | "tfidf"
    ngram_range: tuple[int, int] = (1, 1)
    min_df: int = 1
    max_df: float = 1.0
    max_features: Optional[int] = None
    min_token_len: int = 1
    sublinear_tf: bool = False
    smooth_idf: bool = True
    norm: Optional[str] = "l2"  # None | "l2"


class TextVectorizer:
    """From-scratch deterministic Count / TF-IDF vectorizer."""

    def __init__(
        self,
        *,
        mode: str = "tfidf",
        ngram_range: tuple[int, int] = (1, 1),
        min_df: int = 1,
        max_df: float = 1.0,
        max_features: Optional[int] = None,
        min_token_len: int = 1,
        sublinear_tf: bool = False,
        smooth_idf: bool = True,
        norm: Optional[str] = "l2",
    ) -> None:
        if mode not in ("count", "tfidf"):
            raise ValueError(f"mode must be 'count' or 'tfidf', got {mode!r}.")
        if min_df < 1:
            raise ValueError(f"min_df must be >= 1, got {min_df}.")
        if not (0.0 < max_df <= 1.0):
            raise ValueError(f"max_df must be in (0.0, 1.0], got {max_df}.")
        if max_features is not None and max_features < 1:
            raise ValueError(f"max_features must be >= 1 or None, got {max_features}.")
        if norm not in (None, "l2"):
            raise ValueError(f"norm must be None or 'l2', got {norm!r}.")

        self.config = VectorizerConfig(
            mode=mode,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            min_token_len=min_token_len,
            sublinear_tf=sublinear_tf,
            smooth_idf=smooth_idf,
            norm=norm,
        )
        self.vocabulary_: dict[str, int] = {}
        self.idf_: list[float] = []
        self.document_frequencies_: dict[str, int] = {}
        self.n_train_docs_: int = 0
        self.is_fitted_: bool = False

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary_)

    def _tokenize(self, text: Optional[str]) -> list[str]:
        return tokenize(
            text,
            ngram_range=self.config.ngram_range,
            min_token_len=self.config.min_token_len,
        )

    def fit(self, texts: Sequence[Optional[str]]) -> TextVectorizer:
        """Fit vocabulary and IDF weights strictly on training texts."""
        n_docs = len(texts)
        if n_docs == 0:
            raise ValueError("Cannot fit TextVectorizer on an empty training sequence.")

        doc_freq: Counter[str] = Counter()
        term_freq_total: Counter[str] = Counter()

        for text in texts:
            tokens = self._tokenize(text)
            if not tokens:
                continue
            term_freq_total.update(tokens)
            doc_freq.update(set(tokens))

        max_df_count = self.config.max_df * n_docs
        candidates = [
            tok
            for tok, df in doc_freq.items()
            if df >= self.config.min_df and df <= max_df_count
        ]

        # Deterministic ordering: if truncating by max_features, keep highest corpus TF
        # with lexicographical tie-break; final vocabulary indices are sorted by token.
        if (
            self.config.max_features is not None
            and len(candidates) > self.config.max_features
        ):
            candidates.sort(key=lambda t: (-term_freq_total[t], t))
            candidates = candidates[: self.config.max_features]

        candidates.sort()
        self.vocabulary_ = {tok: idx for idx, tok in enumerate(candidates)}
        self.document_frequencies_ = {tok: doc_freq[tok] for tok in candidates}
        self.n_train_docs_ = n_docs

        if self.config.mode == "tfidf":
            idf_values: list[float] = []
            for tok in candidates:
                df = doc_freq[tok]
                if self.config.smooth_idf:
                    # Standard smooth IDF: log((1 + N) / (1 + df)) + 1
                    idf = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
                else:
                    idf = math.log(n_docs / df) + 1.0
                idf_values.append(idf)
            self.idf_ = idf_values
        else:
            self.idf_ = []

        self.is_fitted_ = True
        return self

    def transform_row(self, text: Optional[str]) -> SparseFeatureRow:
        """Transform a single document into a frozen sparse feature vector."""
        if not self.is_fitted_:
            raise RuntimeError("TextVectorizer must be fitted before calling transform().")

        tokens = self._tokenize(text)
        if not tokens or not self.vocabulary_:
            return {}

        counts: dict[int, float] = {}
        vocab = self.vocabulary_
        for tok in tokens:
            idx = vocab.get(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0.0) + 1.0

        if not counts:
            return {}

        if self.config.mode == "count":
            if self.config.norm == "l2" and self.config.mode != "count":
                pass
            return counts

        # TF-IDF weighting
        idf = self.idf_
        row: SparseFeatureRow = {}
        for idx, raw_tf in counts.items():
            tf = (1.0 + math.log(raw_tf)) if self.config.sublinear_tf else raw_tf
            row[idx] = tf * idf[idx]

        if self.config.norm == "l2":
            sq_norm = sum(val * val for val in row.values())
            if sq_norm > 0.0:
                inv_norm = 1.0 / math.sqrt(sq_norm)
                for idx in row:
                    row[idx] *= inv_norm

        return row

    def transform(self, texts: Sequence[Optional[str]]) -> list[SparseFeatureRow]:
        """Transform a sequence of texts using the frozen vocabulary/IDF."""
        if not self.is_fitted_:
            raise RuntimeError("TextVectorizer must be fitted before calling transform().")
        return [self.transform_row(text) for text in texts]

    def fit_transform(self, texts: Sequence[Optional[str]]) -> list[SparseFeatureRow]:
        """Fit on training texts and transform those same texts."""
        self.fit(texts)
        return self.transform(texts)

    def to_dense(self, rows: Sequence[SparseFeatureRow]) -> list[list[float]]:
        """Convert sparse feature rows to dense 2D Python lists."""
        if not self.is_fitted_:
            raise RuntimeError("TextVectorizer must be fitted before calling to_dense().")
        width = len(self.vocabulary_)
        dense: list[list[float]] = []
        for row in rows:
            vec = [0.0] * width
            for idx, val in row.items():
                if 0 <= idx < width:
                    vec[idx] = val
            dense.append(vec)
        return dense

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted vectorizer state to a JSON-compatible dictionary."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted TextVectorizer.")
        return {
            "config": {
                "mode": self.config.mode,
                "ngram_range": list(self.config.ngram_range),
                "min_df": self.config.min_df,
                "max_df": self.config.max_df,
                "max_features": self.config.max_features,
                "min_token_len": self.config.min_token_len,
                "sublinear_tf": self.config.sublinear_tf,
                "smooth_idf": self.config.smooth_idf,
                "norm": self.config.norm,
            },
            "vocabulary": dict(self.vocabulary_),
            "idf": list(self.idf_),
            "document_frequencies": dict(self.document_frequencies_),
            "n_train_docs": self.n_train_docs_,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TextVectorizer:
        """Restore a frozen TextVectorizer from serialized state."""
        cfg = payload["config"]
        vec = cls(
            mode=cfg["mode"],
            ngram_range=(int(cfg["ngram_range"][0]), int(cfg["ngram_range"][1])),
            min_df=int(cfg["min_df"]),
            max_df=float(cfg["max_df"]),
            max_features=cfg["max_features"],
            min_token_len=int(cfg["min_token_len"]),
            sublinear_tf=bool(cfg["sublinear_tf"]),
            smooth_idf=bool(cfg["smooth_idf"]),
            norm=cfg["norm"],
        )
        vec.vocabulary_ = {str(k): int(v) for k, v in payload["vocabulary"].items()}
        vec.idf_ = [float(x) for x in payload.get("idf", [])]
        vec.document_frequencies_ = {
            str(k): int(v) for k, v in payload.get("document_frequencies", {}).items()
        }
        vec.n_train_docs_ = int(payload["n_train_docs"])
        vec.is_fitted_ = True
        return vec
