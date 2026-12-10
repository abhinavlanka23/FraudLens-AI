"""Member 1 (ML & Financial Intelligence Lead) package for FraudLens AI v1.1."""

from ml_engine.naive_bayes import MultinomialNaiveBayes, PredictionResult
from ml_engine.preprocessing import (
    NormalizedText,
    SecretDisclosureDetection,
    detect_secret_disclosure_request,
    normalize_text,
    preprocess_text,
    tokenize,
)
from ml_engine.schemas_m1 import (
    CONTRACT_VERSION,
    AnalysisContext,
    Evidence,
    Finding,
    ModuleResult,
    SchemaValidationError,
    Submission,
)
from ml_engine.vectorizer import SparseFeatureRow, TextVectorizer

__all__ = [
    "CONTRACT_VERSION",
    "AnalysisContext",
    "Evidence",
    "Finding",
    "ModuleResult",
    "MultinomialNaiveBayes",
    "NormalizedText",
    "PredictionResult",
    "SchemaValidationError",
    "SecretDisclosureDetection",
    "SparseFeatureRow",
    "Submission",
    "TextVectorizer",
    "detect_secret_disclosure_request",
    "normalize_text",
    "preprocess_text",
    "tokenize",
]
