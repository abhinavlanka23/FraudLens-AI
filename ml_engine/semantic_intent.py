"""Local ONNX INT8 semantic intent and general threat inference for FraudLens AI.

Phase 3 upgrade:
- Uses transformer-safe HTML extraction & Unicode normalization (`normalize_for_transformer`).
- Tokenizer-aware input construction (`add_special_tokens=False`, explicit `[CLS]`/`[SEP]`,
  never double-inserts special tokens).
- Sentence-aligned overlapping contextual windowing with bounded workload (`max_windows`)
  covering beginning, middle, and end.
- Batched CPU ONNX inference with cached sessions and tokenizers.
- Validated contextual aggregation preventing multi-window false positives while
  ensuring protective warnings never suppress separate active harvest requests.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml_engine.onnx_inference import load_onnx_session
from ml_engine.preprocessing import (
    detect_secret_disclosure_request,
    normalize_for_transformer,
    split_sentences_preserve_context,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INTENT_DIR = REPO_ROOT / "ml_engine" / "models" / "semantic_intent_onnx"
DEFAULT_GENERAL_DIR = REPO_ROOT / "ml_engine" / "models" / "contextual_threat_onnx"

DEFAULT_MAX_WINDOWS = 16
_MIXED_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:;|\b(?:and|but|however|yet|instead)\b)\s*",
    re.IGNORECASE,
)
_CONDITIONAL_OR_REPORTED_RE = re.compile(
    r"^\s*(?:if|when|whenever|unless|reported|said|wrote|asked|warning)\b",
    re.IGNORECASE,
)
_REPORTED_SPEECH_RE = re.compile(
    r"\b(?:caller\s+asked|someone\s+asked|asked\s+me\s+to|reported|phishing\s+(?:email|sample|text|sms)|"
    r"scammer|scam\s+message|during\s+the\s+drill|ticket\s*#|incident\s+log|witness\s+stated)\b",
    re.IGNORECASE,
)
_CREDENTIAL_SIGNAL_RE = re.compile(
    r"\b(?:"
    r"o\.?\s*t\.?\s*p\.?|one[\s-]+time|"
    r"pass\s*word|pass\s*code|pass\s*phrase|"
    r"[mt]?[\s-]?pin|p\.?\s*i\.?\s*n\.?|"
    r"c\.?\s*v\.?\s*[vc]|"
    r"2fa|mfa|totp|"
    r"secrets?|credentials?|recovery|backup|seed|"
    r"authenticator|hardware\s+key|"
    r"digits?|codes?|tokens?|phrases?|keys?|challenges?|"
    r"confirmation\s+string|"
    r"(?:approval|confirmation|security|verification|one[\s-]+time|temporary|secret)\s+numbers?|"
    r"(?:three|four|five|six|eight|\d+)[\s-]+digit|"
    r"numbers?\b(?=\s+(?:that|you|we|from|on|sent|printed|received|popped))|"
    r"(?:12|24)[\s-]+words?"
    r")\b",
    re.IGNORECASE,
)


def _has_credential_signal(text: str) -> bool:
    """Return True if text mentions any credential, secret, code, digit, or token concept."""
    return bool(text and _CREDENTIAL_SIGNAL_RE.search(text))

_SESSION_CACHE: Dict[Tuple[str, int], "OnnxTextClassifier"] = {}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


@dataclass(frozen=True)
class WindowPlan:
    windows: List[List[int]]
    total_windows: int
    windows_evaluated: int
    incomplete_coverage: bool


class OnnxTextClassifier:
    """Cached local ONNX Runtime + HuggingFace Tokenizers text classifier."""

    def __init__(self, artifact_dir: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        meta_path = artifact_dir / "metadata.json"
        onnx_path = artifact_dir / "model_int8.onnx"
        tok_path = artifact_dir / "tokenizer.json"

        if not (meta_path.is_file() and onnx_path.is_file() and tok_path.is_file()):
            raise FileNotFoundError(f"Incomplete ONNX artifact directory: {artifact_dir}")

        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.labels: List[str] = list(self.meta["labels"])
        self.max_length: int = int(self.meta.get("max_length", 192))
        self.content_budget: int = max(16, self.max_length - 2)  # Reserve [CLS] and [SEP]
        self.model_version: str = str(self.meta["model_version"])

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        cls_id = self.tokenizer.token_to_id("[CLS]")
        sep_id = self.tokenizer.token_to_id("[SEP]")
        pad_id = self.tokenizer.token_to_id("[PAD]")
        self.cls_id: int = int(cls_id if cls_id is not None else 101)
        self.sep_id: int = int(sep_id if sep_id is not None else 102)
        self.pad_id: int = int(pad_id if pad_id is not None else 0)

        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        sess_opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def _encode_raw(self, text: str) -> List[int]:
        """Encode text WITHOUT inserting [CLS]/[SEP] so special tokens are never duplicated."""
        if not text:
            return []
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def build_contextual_windows(
        self,
        text: str,
        *,
        subject_prefix: str = "",
        sentence_overlap: int = 1,
        token_stride: int = 96,
        max_windows: int = DEFAULT_MAX_WINDOWS,
    ) -> WindowPlan:
        """Construct tokenizer-aware, sentence-aligned overlapping contextual windows."""
        prefix_ids = self._encode_raw(subject_prefix) if subject_prefix else []
        if len(prefix_ids) >= self.content_budget // 2:
            prefix_ids = prefix_ids[: self.content_budget // 4]
        body_budget = max(16, self.content_budget - len(prefix_ids))

        full_body_ids = self._encode_raw(text)
        if len(full_body_ids) <= body_budget:
            win = [self.cls_id] + prefix_ids + full_body_ids + [self.sep_id]
            return WindowPlan(
                windows=[win],
                total_windows=1,
                windows_evaluated=1,
                incomplete_coverage=False,
            )

        sentences = split_sentences_preserve_context(text)
        sent_tokens = [(s, self._encode_raw(s)) for s in sentences]

        all_windows: List[List[int]] = []
        idx = 0
        while idx < len(sent_tokens):
            cur_ids: List[int] = []
            start_idx = idx
            while idx < len(sent_tokens):
                _, s_ids = sent_tokens[idx]
                if not cur_ids and len(s_ids) > body_budget:
                    # Single sentence exceeds budget: use overlapping token sliding windows
                    pos = 0
                    while pos < len(s_ids):
                        chunk = s_ids[pos : pos + body_budget]
                        all_windows.append([self.cls_id] + prefix_ids + chunk + [self.sep_id])
                        if pos + body_budget >= len(s_ids):
                            break
                        pos += token_stride
                    idx += 1
                    cur_ids = []
                    break
                if len(cur_ids) + len(s_ids) <= body_budget:
                    cur_ids.extend(s_ids)
                    idx += 1
                else:
                    break
            if cur_ids:
                all_windows.append([self.cls_id] + prefix_ids + cur_ids + [self.sep_id])
                if idx < len(sent_tokens):
                    # Overlap by `sentence_overlap` sentences when advancing
                    idx = max(start_idx + 1, idx - sentence_overlap)

        if not all_windows:
            all_windows = [[self.cls_id] + prefix_ids + full_body_ids[:body_budget] + [self.sep_id]]

        total_windows = len(all_windows)
        if total_windows <= max_windows:
            return WindowPlan(
                windows=all_windows,
                total_windows=total_windows,
                windows_evaluated=total_windows,
                incomplete_coverage=False,
            )

        # Bounded workload: evenly sample windows covering beginning, middle, and end
        indices = sorted({
            int(round(i * (total_windows - 1) / (max_windows - 1)))
            for i in range(max_windows)
        })
        sampled = [all_windows[i] for i in indices]
        return WindowPlan(
            windows=sampled,
            total_windows=total_windows,
            windows_evaluated=len(sampled),
            incomplete_coverage=True,
        )

    def predict_batch_windows(self, windows: List[List[int]]) -> np.ndarray:
        """Run a single batched CPU ONNX inference pass across all windows."""
        max_w = max(len(w) for w in windows)
        batch_size = len(windows)
        input_ids = np.full((batch_size, max_w), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_w), dtype=np.int64)
        for i, w in enumerate(windows):
            input_ids[i, : len(w)] = w
            attention_mask[i, : len(w)] = 1

        logits = self.session.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        return _softmax(logits)

    def predict_batch_texts(self, texts: List[str]) -> List[Dict[str, float]]:
        """Batch-predict single-window texts (e.g. clause candidates)."""
        windows: List[List[int]] = []
        for t in texts:
            ids = self._encode_raw(t)[: self.content_budget]
            windows.append([self.cls_id] + ids + [self.sep_id])
        probs = self.predict_batch_windows(windows)
        return [
            {label: float(probs[i, idx]) for idx, label in enumerate(self.labels)}
            for i in range(len(texts))
        ]


def load_onnx_classifier(artifact_dir: str | Path) -> Any:
    """Backward-compatible alias delegating to Phase 5 `load_onnx_session`."""
    return load_onnx_session(artifact_dir, precision="int8")


@dataclass(frozen=True)
class SemanticIntentResult:
    predicted_intent: str
    intent_scores: Dict[str, float]
    is_active_harvest: bool
    model_version: str
    evaluation_scope: str  # "full_message" | "contextual_window" | "clause_window"
    windows_evaluated: int
    total_windows: int
    incomplete_coverage: bool


def _is_validated_harvest(
    probs: Dict[str, float],
    *,
    harvest_threshold: float,
    protective_margin: float = 0.15,
    benign_margin: float = 0.10,
) -> bool:
    p_harv = probs.get("ACTIVE_HARVEST", 0.0)
    p_prot = probs.get("PROTECTIVE_WARNING", 0.0)
    p_ben = probs.get("BENIGN", 0.0)
    p_unc = probs.get("UNCERTAIN", 0.0)
    return (
        p_harv >= harvest_threshold
        and (p_harv - p_prot) >= protective_margin
        and (p_harv - p_ben) >= benign_margin
        and p_harv > p_unc
    )


def _extract_mixed_clause_candidates(body_clean: str, max_clauses: int = 32) -> List[str]:
    """Extract individual sentences (for multi-sentence messages) and mixed-clause candidates."""
    sentences = split_sentences_preserve_context(body_clean)
    clauses: List[str] = []
    seen = set()

    def _add(text: str) -> None:
        t = text.strip()
        if t and len(t.split()) >= 3 and t not in seen and len(clauses) < max_clauses:
            seen.add(t)
            clauses.append(t)

    # For multi-sentence messages, include each individual sentence so localized
    # active requests are not diluted by surrounding benign/protective paragraphs.
    if len(sentences) > 1:
        for sent in sentences:
            _add(sent)

    # Also split sentences containing explicit coordinating/contrast conjunctions
    for sent in sentences:
        if _CONDITIONAL_OR_REPORTED_RE.match(sent):
            continue
        parts = [p.strip() for p in _MIXED_CLAUSE_SPLIT_RE.split(sent) if len(p.strip().split()) >= 4]
        if len(parts) > 1:
            for p in parts:
                _add(p)

    return clauses


def classify_credential_intent(
    subject: Optional[str],
    body: Optional[str],
    *,
    artifact_dir: str | Path = DEFAULT_INTENT_DIR,
    precision: str = "int8",
    harvest_threshold: float = 0.60,
    max_windows: int = DEFAULT_MAX_WINDOWS,
) -> SemanticIntentResult:
    """Evaluate full/windowed message and mixed-clause context for credential intent."""
    clf = load_onnx_session(artifact_dir, precision=precision)
    subj_clean = normalize_for_transformer(subject)
    body_clean = normalize_for_transformer(body)

    subject_prefix = f"{subj_clean}: " if subj_clean and body_clean else ""
    target_text = body_clean if body_clean else subj_clean

    plan = clf.build_contextual_windows(
        target_text,
        subject_prefix=subject_prefix,
        max_windows=max_windows,
    )
    win_probs_mat = clf.predict_batch_windows(plan.windows)
    win_probs_list = [
        {label: float(win_probs_mat[i, idx]) for idx, label in enumerate(clf.labels)}
        for i in range(len(plan.windows))
    ]

    scope = "full_message" if plan.total_windows == 1 else "contextual_window"

    # 1. Check validated ACTIVE_HARVEST across contextual windows (protective window never suppresses harvest)
    harvest_windows = (
        [
            p for p in win_probs_list
            if _is_validated_harvest(p, harvest_threshold=harvest_threshold)
        ]
        if _has_credential_signal(target_text)
        else []
    )
    if harvest_windows:
        best = max(harvest_windows, key=lambda p: p["ACTIVE_HARVEST"])
        return SemanticIntentResult(
            predicted_intent="ACTIVE_HARVEST",
            intent_scores={k: round(v, 6) for k, v in best.items()},
            is_active_harvest=True,
            model_version=clf.model_version,
            evaluation_scope=scope,
            windows_evaluated=plan.windows_evaluated,
            total_windows=plan.total_windows,
            incomplete_coverage=plan.incomplete_coverage,
        )

    # 2. Check mixed-clause candidates when a single sentence/window mixes protective + harvest
    if body_clean:
        clauses = [c for c in _extract_mixed_clause_candidates(body_clean) if _has_credential_signal(c)]
        if clauses:
            # Evaluate clauses both with and without subject prefix so benign subjects don't dilute localized requests
            clause_texts = list(clauses)
            if subject_prefix:
                clause_texts.extend(f"{subject_prefix}{c}" for c in clauses)
            clause_probs_list = clf.predict_batch_texts(clause_texts)
            harvest_clauses = [
                p for p in clause_probs_list
                if _is_validated_harvest(p, harvest_threshold=0.72, protective_margin=0.20, benign_margin=0.15)
            ]
            if harvest_clauses:
                best_c = max(harvest_clauses, key=lambda p: p["ACTIVE_HARVEST"])
                return SemanticIntentResult(
                    predicted_intent="ACTIVE_HARVEST",
                    intent_scores={k: round(v, 6) for k, v in best_c.items()},
                    is_active_harvest=True,
                    model_version=clf.model_version,
                    evaluation_scope="clause_window",
                    windows_evaluated=plan.windows_evaluated,
                    total_windows=plan.total_windows,
                    incomplete_coverage=plan.incomplete_coverage,
                )

    # 3. Supporting deterministic check for clear, explicit requests (e.g. SMS without subject)
    #    Only when not protective warning and not quoted/reported speech.
    if len(win_probs_list) == 1:
        agg = win_probs_list[0]
    else:
        agg = {
            label: float(np.mean([p[label] for p in win_probs_list]))
            for label in clf.labels
        }
    if (
        agg.get("PROTECTIVE_WARNING", 0.0) < 0.25
        and not _REPORTED_SPEECH_RE.search(target_text)
        and not _CONDITIONAL_OR_REPORTED_RE.match(target_text)
    ):
        det = detect_secret_disclosure_request(subj_clean, body_clean)
        if det.detected:
            return SemanticIntentResult(
                predicted_intent="ACTIVE_HARVEST",
                intent_scores={k: round(v, 6) for k, v in agg.items()},
                is_active_harvest=True,
                model_version=f"{clf.model_version}+rule-support",
                evaluation_scope="supporting_rule",
                windows_evaluated=plan.windows_evaluated,
                total_windows=plan.total_windows,
                incomplete_coverage=plan.incomplete_coverage,
            )

    top_intent = max(agg, key=lambda k: agg[k])
    return SemanticIntentResult(
        predicted_intent=top_intent,
        intent_scores={k: round(v, 6) for k, v in agg.items()},
        is_active_harvest=False,
        model_version=clf.model_version,
        evaluation_scope=scope,
        windows_evaluated=plan.windows_evaluated,
        total_windows=plan.total_windows,
        incomplete_coverage=plan.incomplete_coverage,
    )


@dataclass(frozen=True)
class GeneralThreatResult:
    predicted_class: str  # "ham" | "spam"
    class_scores: Dict[str, float]
    model_confidence: float
    model_version: str
    windows_evaluated: int
    incomplete_coverage: bool


def classify_general_threat(
    subject: Optional[str],
    body: Optional[str],
    *,
    artifact_dir: str | Path = DEFAULT_GENERAL_DIR,
    max_windows: int = DEFAULT_MAX_WINDOWS,
) -> GeneralThreatResult:
    """Independent general threat classification (phishing, BEC, spam vs. benign)."""
    clf = load_onnx_classifier(artifact_dir)
    subj_clean = normalize_for_transformer(subject)
    body_clean = normalize_for_transformer(body)

    subject_prefix = f"{subj_clean}: " if subj_clean and body_clean else ""
    target_text = body_clean if body_clean else subj_clean

    plan = clf.build_contextual_windows(
        target_text,
        subject_prefix=subject_prefix,
        max_windows=max_windows,
    )
    probs_mat = clf.predict_batch_windows(plan.windows)
    # Use max spam probability across windows if >= 0.70, else mean
    spam_idx = clf.labels.index("spam")
    ham_idx = clf.labels.index("ham")
    max_spam = float(np.max(probs_mat[:, spam_idx]))
    if max_spam >= 0.70:
        best_row = probs_mat[int(np.argmax(probs_mat[:, spam_idx]))]
        p_ham, p_spam = float(best_row[ham_idx]), float(best_row[spam_idx])
    else:
        mean_row = np.mean(probs_mat, axis=0)
        p_ham, p_spam = float(mean_row[ham_idx]), float(mean_row[spam_idx])

    pred_class = "spam" if p_spam >= p_ham else "ham"
    return GeneralThreatResult(
        predicted_class=pred_class,
        class_scores={"ham": round(p_ham, 6), "spam": round(p_spam, 6)},
        model_confidence=round(float(p_spam if pred_class == "spam" else p_ham), 6),
        model_version=clf.model_version,
        windows_evaluated=plan.windows_evaluated,
        incomplete_coverage=plan.incomplete_coverage,
    )
