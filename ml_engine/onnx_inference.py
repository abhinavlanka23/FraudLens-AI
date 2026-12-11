"""Lightweight, offline ONNX Runtime inference engine for FraudLens AI (Phase 5).

Requires only `onnxruntime`, `tokenizers`, and `numpy` at runtime (no PyTorch or
Transformers dependency). Supports:
- Manifest & SHA-256 artifact integrity verification.
- Dynamic input/output signature inspection (`input_ids`, `attention_mask`, optional `token_type_ids`).
- Cached `InferenceSession` and `Tokenizer` instances.
- Phase 3 sentence-aligned contextual windowing with duplicate window elimination.
- Batched dynamic-padded CPU inference and validated probability output.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ml_engine.preprocessing import split_sentences_preserve_context

DEFAULT_MAX_WINDOWS = 16
_SESSION_CACHE: Dict[Tuple[str, str, int, Tuple[str, ...]], "OnnxModelSession"] = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


@dataclass(frozen=True)
class ContextualWindowPlan:
    windows: List[List[int]]
    total_windows: int
    windows_evaluated: int
    incomplete_coverage: bool


class OnnxModelSession:
    """Cached ONNX Runtime session + local Tokenizer with integrity validation."""

    def __init__(
        self,
        artifact_dir: Path,
        *,
        precision: str = "int8",
        providers: Optional[Sequence[str]] = None,
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
        verify_checksum: bool = True,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if precision not in ("int8", "fp32"):
            raise ValueError(f"Unsupported ONNX precision '{precision}'; expected 'int8' or 'fp32'.")

        manifest_path = artifact_dir / "model_manifest.json"
        if not manifest_path.is_file():
            manifest_path = artifact_dir / "metadata.json"
        tok_path = artifact_dir / "tokenizer.json"
        onnx_filename = "model_int8.onnx" if precision == "int8" else "model_fp32.onnx"
        onnx_path = artifact_dir / onnx_filename

        if not manifest_path.is_file() or not tok_path.is_file() or not onnx_path.is_file():
            raise FileNotFoundError(
                f"Missing ONNX artifact files in {artifact_dir} (precision={precision})."
            )

        self.manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.labels: List[str] = list(self.manifest["labels"])
        self.max_length: int = int(
            self.manifest.get("max_sequence_length") or self.manifest.get("max_length", 192)
        )
        self.content_budget: int = max(16, self.max_length - 2)
        self.model_version: str = str(self.manifest["model_version"])
        self.precision: str = precision
        self.validated_threshold: float = float(self.manifest.get("validated_threshold", 0.55))
        self.output_type: str = str(self.manifest.get("output_type", "logits"))

        if verify_checksum and precision == "int8" and self.manifest.get("artifact_sha256"):
            actual_hash = _sha256_file(onnx_path)
            if actual_hash != self.manifest["artifact_sha256"]:
                raise ValueError(
                    f"ONNX artifact checksum mismatch for {onnx_path.name}; artifact may be corrupted."
                )

        requested_providers = list(providers) if providers else ["CPUExecutionProvider"]
        available = set(ort.get_available_providers())
        unsupported = [p for p in requested_providers if p not in available]
        if unsupported:
            raise RuntimeError(
                f"Requested ONNX execution provider(s) unavailable: {unsupported}"
            )

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        cls_id = self.tokenizer.token_to_id("[CLS]")
        sep_id = self.tokenizer.token_to_id("[SEP]")
        pad_id = self.tokenizer.token_to_id("[PAD]")
        self.cls_id: int = int(cls_id if cls_id is not None else 101)
        self.sep_id: int = int(sep_id if sep_id is not None else 102)
        self.pad_id: int = int(pad_id if pad_id is not None else 0)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = inter_op_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=requested_providers,
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        if not self.output_names:
            raise ValueError("ONNX model has no outputs.")

    def encode_raw(self, text: str) -> List[int]:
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
    ) -> ContextualWindowPlan:
        prefix_ids = self.encode_raw(subject_prefix) if subject_prefix else []
        if len(prefix_ids) >= self.content_budget // 2:
            prefix_ids = prefix_ids[: self.content_budget // 4]
        body_budget = max(16, self.content_budget - len(prefix_ids))

        full_ids = self.encode_raw(text)
        if len(full_ids) <= body_budget:
            return ContextualWindowPlan(
                windows=[[self.cls_id] + prefix_ids + full_ids + [self.sep_id]],
                total_windows=1,
                windows_evaluated=1,
                incomplete_coverage=False,
            )

        sentences = split_sentences_preserve_context(text)
        sent_tokens = [self.encode_raw(s) for s in sentences]

        all_windows: List[List[int]] = []
        seen_windows = set()

        def _append_win(win: List[int]) -> None:
            key = tuple(win)
            if key not in seen_windows:
                seen_windows.add(key)
                all_windows.append(win)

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
                        _append_win([self.cls_id] + prefix_ids + chunk + [self.sep_id])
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
                _append_win([self.cls_id] + prefix_ids + cur + [self.sep_id])
                if idx < len(sent_tokens):
                    idx = max(start_idx + 1, idx - sentence_overlap)

        if not all_windows:
            _append_win([self.cls_id] + prefix_ids + full_ids[:body_budget] + [self.sep_id])

        total = len(all_windows)
        if total <= max_windows:
            return ContextualWindowPlan(
                windows=all_windows,
                total_windows=total,
                windows_evaluated=total,
                incomplete_coverage=False,
            )

        indices = sorted({int(round(i * (total - 1) / (max_windows - 1))) for i in range(max_windows)})
        sampled = [all_windows[i] for i in indices]
        return ContextualWindowPlan(
            windows=sampled,
            total_windows=total,
            windows_evaluated=len(sampled),
            incomplete_coverage=True,
        )

    def predict_batch_windows(self, windows: List[List[int]]) -> np.ndarray:
        if not windows:
            raise ValueError("windows must be non-empty.")
        max_w = max(len(w) for w in windows)
        batch_size = len(windows)
        input_ids = np.full((batch_size, max_w), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_w), dtype=np.int64)
        for i, w in enumerate(windows):
            input_ids[i, : len(w)] = w
            attention_mask[i, : len(w)] = 1

        feed: Dict[str, np.ndarray] = {}
        for name in self.input_names:
            if name == "input_ids":
                feed[name] = input_ids
            elif name == "attention_mask":
                feed[name] = attention_mask
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(input_ids, dtype=np.int64)
            else:
                raise ValueError(f"Unsupported ONNX model input '{name}'.")

        raw_out = self.session.run([self.output_names[0]], feed)[0]
        if self.output_type == "probabilities":
            probs = np.asarray(raw_out, dtype=np.float64)
        else:
            probs = _softmax(np.asarray(raw_out, dtype=np.float64))

        if probs.ndim != 2 or probs.shape[1] != len(self.labels) or not np.all(np.isfinite(probs)):
            raise ValueError("ONNX model produced invalid probability distribution.")
        return probs

    def predict_batch_texts(self, texts: List[str]) -> List[Dict[str, float]]:
        windows: List[List[int]] = []
        for t in texts:
            ids = self.encode_raw(t)[: self.content_budget]
            windows.append([self.cls_id] + ids + [self.sep_id])
        probs = self.predict_batch_windows(windows)
        return [
            {label: float(probs[i, idx]) for idx, label in enumerate(self.labels)}
            for i in range(len(texts))
        ]


def load_onnx_session(
    artifact_dir: str | Path,
    *,
    precision: str = "int8",
    providers: Optional[Sequence[str]] = None,
    intra_op_threads: int = 2,
    inter_op_threads: int = 1,
    verify_checksum: bool = True,
) -> OnnxModelSession:
    """Load and cache an OnnxModelSession by directory, precision, mtime, and providers."""
    path = Path(artifact_dir).resolve()
    onnx_filename = "model_int8.onnx" if precision == "int8" else "model_fp32.onnx"
    onnx_file = path / onnx_filename
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX model artifact not found: {onnx_file}")

    mtime = onnx_file.stat().st_mtime_ns
    prov_key = tuple(providers) if providers else ("CPUExecutionProvider",)
    key = (str(path), precision, mtime, prov_key)
    cached = _SESSION_CACHE.get(key)
    if cached is not None:
        return cached

    sess = OnnxModelSession(
        path,
        precision=precision,
        providers=providers,
        intra_op_threads=intra_op_threads,
        inter_op_threads=inter_op_threads,
        verify_checksum=verify_checksum,
    )
    for k in [k for k in _SESSION_CACHE if k[0] == str(path) and k[1] == precision and k[3] == prov_key]:
        del _SESSION_CACHE[k]
    _SESSION_CACHE[key] = sess
    return sess
