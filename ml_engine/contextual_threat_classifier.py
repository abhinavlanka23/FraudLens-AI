"""Local 5-class Contextual Threat Classifier for FraudLens AI (Phase 4).

Evaluates phishing, spam, social engineering, and Business Email Compromise (BEC)
against legitimate business and security communications using a local PyTorch
MiniLM checkpoint (`data/processed/contextual_threat_pt_v1/`) and Phase 3
preprocessing + tokenizer-aware contextual windowing.

Zero network calls during inference. Does not independently assign risk outcomes.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml_engine.onnx_inference import load_onnx_session
from ml_engine.preprocessing import (
    normalize_for_transformer,
    split_sentences_preserve_context,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTEXTUAL_THREAT_ONNX_DIR = REPO_ROOT / "ml_engine" / "models" / "contextual_threat_onnx"
DEFAULT_CONTEXTUAL_THREAT_DIR = REPO_ROOT / "data" / "processed" / "contextual_threat_pt_v1"

DEFAULT_THRESHOLD = 0.55
UNCERTAIN_FLOOR = 0.40
DEFAULT_MAX_WINDOWS = 16

_URL_IN_TEXT_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
_SPAM_CTA_OR_THREAT_RE = re.compile(
    r"\b(?:free|win|winner|prize|claim|cash|reward|bonus|offer|discount|click|"
    r"urgent|immediately|suspended|blocked|terminated|termination|disconnected|"
    r"otp|pin|cvv|password|passcode|reply\s+with|text\s+\w+\s+to|call\s+\+?\d)\b",
    re.IGNORECASE,
)
_ROUTINE_SELF_SERVICE_RE = re.compile(
    r"(?:\b(?:monthly|account|bank|billing)\s+statement\s+is\s+(?:now\s+)?(?:available|ready)\b|"
    r"\b(?:log\s*in|sign\s*in)\s+(?:through|via|using)\s+your\s+(?:usual|official)\s+"
    r"(?:banking\s+)?(?:app|application|portal|website)\b)",
    re.IGNORECASE,
)


def _is_benign_routine_notification(text: str, cat_scores: Dict[str, float]) -> bool:
    """Guard against false SPAM-only flags on routine self-service notifications without URLs/CTAs."""
    if (
        cat_scores.get("PHISHING", 0.0) >= 0.15
        or cat_scores.get("SOCIAL_ENGINEERING", 0.0) >= 0.15
        or cat_scores.get("POTENTIAL_BEC", 0.0) >= 0.15
    ):
        return False
    if _URL_IN_TEXT_RE.search(text) or _SPAM_CTA_OR_THREAT_RE.search(text):
        return False
    return bool(_ROUTINE_SELF_SERVICE_RE.search(text))

_MODEL_CACHE: Dict[Tuple[str, int], "_LoadedContextualModel"] = {}


class _LoadedContextualModel:
    def __init__(self, artifact_dir: Path) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        meta_path = artifact_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Contextual threat metadata not found: {meta_path}")
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.categories: List[str] = list(self.meta["categories"])
        self.max_length: int = int(self.meta.get("max_length", 192))
        self.content_budget: int = max(16, self.max_length - 2)
        self.model_version: str = str(self.meta["model_version"])

        self.tokenizer = AutoTokenizer.from_pretrained(str(artifact_dir), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(artifact_dir), local_files_only=True
        )
        self.model.eval()

        self.cls_id = int(self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else 101)
        self.sep_id = int(self.tokenizer.sep_token_id if self.tokenizer.sep_token_id is not None else 102)
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)

    def _encode_raw(self, text: str) -> List[int]:
        if not text:
            return []
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def build_windows(
        self,
        text: str,
        *,
        subject_prefix: str = "",
        sentence_overlap: int = 1,
        token_stride: int = 96,
        max_windows: int = DEFAULT_MAX_WINDOWS,
    ) -> Tuple[List[List[int]], int, bool]:
        prefix_ids = self._encode_raw(subject_prefix) if subject_prefix else []
        if len(prefix_ids) >= self.content_budget // 2:
            prefix_ids = prefix_ids[: self.content_budget // 4]
        body_budget = max(16, self.content_budget - len(prefix_ids))

        full_ids = self._encode_raw(text)
        if len(full_ids) <= body_budget:
            return [[self.cls_id] + prefix_ids + full_ids + [self.sep_id]], 1, False

        sentences = split_sentences_preserve_context(text)
        sent_tokens = [self._encode_raw(s) for s in sentences]

        all_windows: List[List[int]] = []
        idx = 0
        while idx < len(sent_tokens):
            cur: List[int] = []
            start_idx = idx
            while idx < len(sent_tokens):
                s_ids = sent_tokens[idx]
                if not cur and len(s_ids) > body_budget:
                    pos = 0
                    while pos < len(s_ids):
                        chunk = s_ids[pos : pos + body_budget]
                        all_windows.append([self.cls_id] + prefix_ids + chunk + [self.sep_id])
                        if pos + body_budget >= len(s_ids):
                            break
                        pos += token_stride
                    idx += 1
                    cur = []
                    break
                if len(cur) + len(s_ids) <= body_budget:
                    cur.extend(s_ids)
                    idx += 1
                else:
                    break
            if cur:
                all_windows.append([self.cls_id] + prefix_ids + cur + [self.sep_id])
                if idx < len(sent_tokens):
                    idx = max(start_idx + 1, idx - sentence_overlap)

        if not all_windows:
            all_windows = [[self.cls_id] + prefix_ids + full_ids[:body_budget] + [self.sep_id]]

        total = len(all_windows)
        if total <= max_windows:
            return all_windows, total, False

        indices = sorted({int(round(i * (total - 1) / (max_windows - 1))) for i in range(max_windows)})
        return [all_windows[i] for i in indices], total, True

    def predict_windows(self, windows: List[List[int]]) -> np.ndarray:
        import torch

        max_w = max(len(w) for w in windows)
        batch_ids = np.full((len(windows), max_w), self.pad_id, dtype=np.int64)
        batch_mask = np.zeros((len(windows), max_w), dtype=np.int64)
        for i, w in enumerate(windows):
            batch_ids[i, : len(w)] = w
            batch_mask[i, : len(w)] = 1

        with torch.no_grad():
            logits = self.model(
                input_ids=torch.from_numpy(batch_ids),
                attention_mask=torch.from_numpy(batch_mask),
            ).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        if probs.ndim != 2 or probs.shape[1] != len(self.categories) or not np.all(np.isfinite(probs)):
            raise ValueError("Contextual threat model produced invalid probability output.")
        return probs


def load_contextual_threat_model(
    artifact_dir: str | Path = DEFAULT_CONTEXTUAL_THREAT_DIR,
) -> _LoadedContextualModel:
    path = Path(artifact_dir).resolve()
    weights_file = path / "model.safetensors"
    if not weights_file.is_file():
        weights_file = path / "pytorch_model.bin"
    if not weights_file.is_file():
        raise FileNotFoundError(f"Model weights not found in {path}")

    mtime = weights_file.stat().st_mtime_ns
    key = (str(path), mtime)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    loaded = _LoadedContextualModel(path)
    for k in [k for k in _MODEL_CACHE if k[0] == str(path)]:
        del _MODEL_CACHE[k]
    _MODEL_CACHE[key] = loaded
    return loaded


@dataclass(frozen=True)
class ContextualThreatResult:
    internal_category: str  # LEGITIMATE | SPAM | PHISHING | SOCIAL_ENGINEERING | POTENTIAL_BEC | UNCERTAIN
    category_scores: Dict[str, float]
    suspicious_score: float
    predicted_class: str  # "ham" | "spam" (Contract v1.1 model_metadata)
    class_scores: Dict[str, float]
    model_confidence: float
    model_version: str
    threshold: float
    windows_evaluated: int
    total_windows: int
    incomplete_coverage: bool


def classify_contextual_threat(
    subject: Optional[str],
    body: Optional[str],
    *,
    artifact_dir: str | Path = DEFAULT_CONTEXTUAL_THREAT_DIR,
    onnx_dir: str | Path = DEFAULT_CONTEXTUAL_THREAT_ONNX_DIR,
    backend: str = "auto",
    threshold: float = DEFAULT_THRESHOLD,
    max_windows: int = DEFAULT_MAX_WINDOWS,
) -> ContextualThreatResult:
    """Classify general message threat using ONNX INT8/FP32 or original PyTorch checkpoint."""
    if not (0.0 < threshold < 1.0) or math.isnan(threshold):
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")

    subj_clean = normalize_for_transformer(subject)
    body_clean = normalize_for_transformer(body)
    subject_prefix = f"{subj_clean}: " if subj_clean and body_clean else ""
    target_text = body_clean if body_clean else subj_clean

    use_onnx_precision: Optional[str] = None
    if backend == "onnx_int8":
        use_onnx_precision = "int8"
    elif backend == "onnx_fp32":
        use_onnx_precision = "fp32"
    elif backend == "auto":
        onnx_path = Path(onnx_dir)
        if (onnx_path / "model_int8.onnx").is_file():
            use_onnx_precision = "int8"
        elif (onnx_path / "model_fp32.onnx").is_file():
            use_onnx_precision = "fp32"
    elif backend != "original":
        raise ValueError(f"Unsupported backend '{backend}'")

    if use_onnx_precision is not None:
        sess = load_onnx_session(onnx_dir, precision=use_onnx_precision)
        plan = sess.build_contextual_windows(
            target_text,
            subject_prefix=subject_prefix,
            max_windows=max_windows,
        )
        probs_mat = sess.predict_batch_windows(plan.windows)
        categories = sess.labels
        model_version = sess.model_version
        total_windows = plan.total_windows
        windows_evaluated = plan.windows_evaluated
        incomplete = plan.incomplete_coverage
    else:
        loaded = load_contextual_threat_model(artifact_dir)
        windows, total_windows, incomplete = loaded.build_windows(
            target_text,
            subject_prefix=subject_prefix,
            max_windows=max_windows,
        )
        probs_mat = loaded.predict_windows(windows)
        categories = loaded.categories
        model_version = loaded.model_version
        windows_evaluated = len(windows)

    legit_idx = categories.index("LEGITIMATE")
    susp_per_win = 1.0 - probs_mat[:, legit_idx]
    max_susp = float(np.max(susp_per_win))

    if max_susp >= threshold:
        row = probs_mat[int(np.argmax(susp_per_win))]
    else:
        row = np.mean(probs_mat, axis=0)

    cat_scores = {cat: round(float(row[idx]), 6) for idx, cat in enumerate(categories)}
    p_legit = float(row[legit_idx])
    p_susp = max(0.0, min(1.0, 1.0 - p_legit))

    if p_susp >= threshold:
        non_legit = {c: cat_scores[c] for c in categories if c != "LEGITIMATE"}
        internal_cat = max(non_legit, key=lambda c: non_legit[c])
        if internal_cat == "SPAM" and _is_benign_routine_notification(target_text, cat_scores):
            internal_cat = "LEGITIMATE"
            pred_class = "ham"
            p_legit = max(p_legit, 0.5)
            p_susp = max(0.0, 1.0 - p_legit)
            conf = p_legit
        else:
            pred_class = "spam"
            conf = p_susp
    elif p_susp >= UNCERTAIN_FLOOR:
        internal_cat = "UNCERTAIN"
        pred_class = "ham"
        conf = p_legit
    else:
        internal_cat = "LEGITIMATE"
        pred_class = "ham"
        conf = p_legit

    return ContextualThreatResult(
        internal_category=internal_cat,
        category_scores=cat_scores,
        suspicious_score=round(p_susp, 6),
        predicted_class=pred_class,
        class_scores={"ham": round(p_legit, 6), "spam": round(p_susp, 6)},
        model_confidence=round(float(conf), 6),
        model_version=model_version,
        threshold=threshold,
        windows_evaluated=windows_evaluated,
        total_windows=total_windows,
        incomplete_coverage=incomplete,
    )
