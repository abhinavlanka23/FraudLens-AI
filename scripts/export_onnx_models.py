"""Reproducible ONNX export and INT8 dynamic quantization for FraudLens AI (Phase 5).

Exports both validated models to `ml_engine/models/`:
1. `ml_engine/models/semantic_intent_onnx/` (4-class credential-disclosure intent)
2. `ml_engine/models/contextual_threat_onnx/` (5-class phishing/SPAM/SE/BEC/legitimate)
3. `ml_engine/models/nb_spam_model_v1.json` (copy of frozen Multinomial Naive Bayes fallback)

Validates ONNX graphs with `onnx.checker.check_model`, checks PyTorch -> FP32 ONNX
-> INT8 ONNX parity on validation splits, and writes `model_manifest.json` with SHA-256
checksums, dependency versions, and license metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from torch.utils.data import DataLoader, Dataset
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml_engine.evaluation import load_sms_spam_csv, stratified_split_deduplicated
from ml_engine.preprocessing import normalize_for_transformer

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "ml_engine" / "models"
INTENT_DATASET_PATH = REPO_ROOT / "data" / "eval" / "intent_dataset_v1.json"
CT_DATASET_PATH = REPO_ROOT / "data" / "eval" / "contextual_threat_dataset_v1.json"
SPAM_CSV_PATH = REPO_ROOT / "data" / "raw" / "spam.csv"

BASE_MODEL_ID = "nreimers/MiniLM-L6-H384-uncased"
BASE_LICENSE = "Apache-2.0"
INTENT_LABELS = ["ACTIVE_HARVEST", "PROTECTIVE_WARNING", "BENIGN", "UNCERTAIN"]
THREAT_LABELS = ["LEGITIMATE", "SPAM", "PHISHING", "SOCIAL_ENGINEERING", "POTENTIAL_BEC"]
MAX_LENGTH = 192
SEED = 42


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _DS(Dataset):
    def __init__(self, texts: Sequence[str], labels: Sequence[int], tok: Any) -> None:
        self.enc = tok(
            list(texts),
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        return {k: v[idx] for k, v in self.enc.items()}, self.labels[idx]


def ensure_semantic_intent_pt_checkpoint() -> Path:
    """Ensure the reproducible PyTorch checkpoint for semantic_intent_pt_v1 exists."""
    pt_dir = PROCESSED_DIR / "semantic_intent_pt_v1"
    if (pt_dir / "model.safetensors").is_file() or (pt_dir / "pytorch_model.bin").is_file():
        return pt_dir

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = json.loads(INTENT_DATASET_PATH.read_text(encoding="utf-8"))
    l2i = {l: i for i, l in enumerate(INTENT_LABELS)}
    train_recs = [r for r in ds["records"] if r["split"] == "train"]
    val_recs = [r for r in ds["records"] if r["split"] == "val"]

    def _fmt(r: Dict[str, Any]) -> str:
        s = normalize_for_transformer(r.get("subject"))
        b = normalize_for_transformer(r.get("body"))
        return f"{s}: {b}" if s and b else (b or s)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_ID,
        num_labels=len(INTENT_LABELS),
        id2label={i: l for i, l in enumerate(INTENT_LABELS)},
        label2id=l2i,
        local_files_only=True,
    )
    loader = DataLoader(
        _DS([_fmt(r) for r in train_recs], [l2i[r["intent_label"]] for r in train_recs], tok),
        batch_size=16,
        shuffle=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0.01)

    best_acc = -1.0
    best_state = None
    v_texts = [_fmt(r) for r in val_recs]
    v_labels = [l2i[r["intent_label"]] for r in val_recs]
    for _ in range(12):
        model.train()
        for batch, y in loader:
            opt.zero_grad()
            model(**batch, labels=y).loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v_enc = tok(v_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            v_preds = model(**v_enc).logits.argmax(dim=-1).tolist()
            acc = sum(1 for p, y in zip(v_preds, v_labels) if p == y) / len(v_labels)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    pt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(pt_dir))
    tok.save_pretrained(str(pt_dir))
    return pt_dir


def export_model_to_onnx(
    *,
    pt_dir: Path,
    out_dir: Path,
    model_identifier: str,
    model_version: str,
    labels: List[str],
    validated_threshold: float,
    val_texts: List[str],
    keep_fp32: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(pt_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(pt_dir), local_files_only=True)
    model.eval()

    # Save full tokenizer & config files required for offline execution
    tokenizer.save_pretrained(str(out_dir))
    model.config.save_pretrained(str(out_dir))

    fp32_path = out_dir / "model_fp32.onnx"
    int8_path = out_dir / "model_int8.onnx"

    dummy = tokenizer("Sample text for ONNX graph export.", return_tensors="pt")
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=14,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    onnx.checker.check_model(onnx.load(str(int8_path)))

    # Validate PyTorch vs FP32 ONNX vs INT8 ONNX parity on validation texts
    v_pt = tokenizer(val_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        logits_pt = model(**v_pt).logits.cpu().numpy()

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    ort_in = {
        "input_ids": v_pt["input_ids"].numpy().astype(np.int64),
        "attention_mask": v_pt["attention_mask"].numpy().astype(np.int64),
    }
    logits_fp32 = sess_fp32.run(["logits"], ort_in)[0]
    logits_int8 = sess_int8.run(["logits"], ort_in)[0]

    preds_pt = logits_pt.argmax(axis=-1)
    preds_fp32 = logits_fp32.argmax(axis=-1)
    preds_int8 = logits_int8.argmax(axis=-1)

    pt_vs_fp32_parity = float(np.mean(preds_pt == preds_fp32))
    fp32_vs_int8_parity = float(np.mean(preds_fp32 == preds_int8))
    max_abs_logit_diff_fp32 = float(np.max(np.abs(logits_pt - logits_fp32)))

    fp32_bytes = fp32_path.stat().st_size
    int8_bytes = int8_path.stat().st_size
    int8_sha256 = _sha256(int8_path)

    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)

    manifest = {
        "model_identifier": model_identifier,
        "model_version": model_version,
        "base_model": BASE_MODEL_ID,
        "model_revision": getattr(model.config, "_commit_hash", None) or "local-fine-tuned",
        "architecture": model.config.model_type,
        "license": BASE_LICENSE,
        "labels": labels,
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "output_type": "logits",
        "quantization_method": "dynamic_int8",
        "max_sequence_length": MAX_LENGTH,
        "validated_threshold": validated_threshold,
        "fp32_size_bytes": fp32_bytes,
        "int8_size_bytes": int8_bytes,
        "artifact_filename": "model_int8.onnx",
        "artifact_sha256": int8_sha256,
        "pt_vs_fp32_val_parity": round(pt_vs_fp32_parity, 4),
        "fp32_vs_int8_val_parity": round(fp32_vs_int8_parity, 4),
        "max_abs_logit_diff_pt_fp32": round(max_abs_logit_diff_fp32, 6),
        "export_dependencies": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
    }
    (out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[{model_identifier}] INT8={int8_bytes/(1024*1024):.2f}MB (FP32={fp32_bytes/(1024*1024):.2f}MB) | PT=FP32 parity={pt_vs_fp32_parity:.4f} | FP32=INT8 parity={fp32_vs_int8_parity:.4f}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FraudLens AI models to ONNX INT8.")
    parser.add_argument("--keep-fp32", action="store_true", help="Retain intermediate model_fp32.onnx files.")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Semantic Intent Model
    intent_pt = ensure_semantic_intent_pt_checkpoint()
    intent_ds = json.loads(INTENT_DATASET_PATH.read_text(encoding="utf-8"))
    intent_val = [
        f"{r['subject']}: {r['body']}" for r in intent_ds["records"] if r["split"] == "val"
    ]
    export_model_to_onnx(
        pt_dir=intent_pt,
        out_dir=MODELS_DIR / "semantic_intent_onnx",
        model_identifier="semantic_intent_onnx",
        model_version="intent-minilm-int8-v1.1",
        labels=INTENT_LABELS,
        validated_threshold=0.60,
        val_texts=intent_val,
        keep_fp32=args.keep_fp32,
    )

    # 2. Contextual Threat Model
    ct_pt = PROCESSED_DIR / "contextual_threat_pt_v1"
    ct_ds = json.loads(CT_DATASET_PATH.read_text(encoding="utf-8"))
    spam_split = stratified_split_deduplicated(load_sms_spam_csv(SPAM_CSV_PATH), seed=SEED)
    ct_val = [r.text for r in spam_split.val[:100]] + [
        f"{r['subject']}: {r['body']}" for r in ct_ds["records"] if r["split"] == "val"
    ]
    export_model_to_onnx(
        pt_dir=ct_pt,
        out_dir=MODELS_DIR / "contextual_threat_onnx",
        model_identifier="contextual_threat_onnx",
        model_version="contextual-threat-minilm-int8-v1.0",
        labels=THREAT_LABELS,
        validated_threshold=0.55,
        val_texts=ct_val,
        keep_fp32=args.keep_fp32,
    )

    # 3. Copy Naive Bayes fallback artifact into ml_engine/models/
    nb_src = PROCESSED_DIR / "nb_spam_model_v1.json"
    nb_dst = MODELS_DIR / "nb_spam_model_v1.json"
    if nb_src.is_file():
        shutil.copy2(nb_src, nb_dst)
        print(f"[nb_spam_model_v1.json] Copied to {nb_dst} ({nb_dst.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
