"""Train, export to ONNX, and INT8-quantize FraudLens AI semantic models.

Produces two independent local ONNX INT8 artifacts under `data/processed/`:
1. `semantic_intent_v1/` — 4-class credential-disclosure intent classifier
   (`ACTIVE_HARVEST`, `PROTECTIVE_WARNING`, `BENIGN`, `UNCERTAIN`).
2. `general_threat_v1/` — 2-class general threat classifier (`ham`, `spam`)
   trained on deduplicated `spam.csv` train split + BEC/formal-business train split.

Neither model ever sees `data/fixtures/01_otp.json`..`05_benign.json` or any
held-out `val`/`test` split during training.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml_engine.evaluation import load_sms_spam_csv, stratified_split_deduplicated

REPO_ROOT = Path(__file__).resolve().parents[1]
INTENT_DATASET_PATH = REPO_ROOT / "data" / "eval" / "intent_dataset_v1.json"
SPAM_CSV_PATH = REPO_ROOT / "data" / "raw" / "spam.csv"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

BASE_MODEL_ID = "nreimers/MiniLM-L6-H384-uncased"
INTENT_LABELS = ["ACTIVE_HARVEST", "PROTECTIVE_WARNING", "BENIGN", "UNCERTAIN"]
GENERAL_LABELS = ["ham", "spam"]
MAX_LENGTH = 192
SEED = 42


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _TextDataset(Dataset):
    def __init__(self, texts: Sequence[str], labels: Sequence[int], tokenizer: Any) -> None:
        self.enc = tokenizer(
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


def _train_and_export_onnx_int8(
    *,
    name: str,
    model_version: str,
    labels: List[str],
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    out_dir: Path,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 4e-5,
) -> Dict[str, Any]:
    _set_seed(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_ID,
        num_labels=len(labels),
    )

    loader = DataLoader(_TextDataset(train_texts, train_labels, tokenizer), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    best_val_acc = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch, y in loader:
            opt.zero_grad()
            loss = model(**batch, labels=y).loss
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            v_enc = tokenizer(val_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            v_preds = model(**v_enc).logits.argmax(dim=-1).tolist()
            v_acc = sum(1 for p, y in zip(v_preds, val_labels) if p == y) / max(1, len(val_labels))
        if v_acc >= best_val_acc:
            best_val_acc = v_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Save tokenizer locally for offline runtime
    tokenizer.save_pretrained(str(out_dir))

    # Export FP32 ONNX
    fp32_path = out_dir / "model_fp32.onnx"
    int8_path = out_dir / "model_int8.onnx"
    dummy = tokenizer("Sample text for ONNX export.", return_tensors="pt")
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
    )

    # Apply dynamic INT8 quantization
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    # Validate INT8 vs FP32 parity on validation split
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    v_np = tokenizer(val_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="np")
    ort_inputs = {
        "input_ids": v_np["input_ids"].astype(np.int64),
        "attention_mask": v_np["attention_mask"].astype(np.int64),
    }
    logits_fp32 = sess_fp32.run(["logits"], ort_inputs)[0]
    logits_int8 = sess_int8.run(["logits"], ort_inputs)[0]
    preds_fp32 = logits_fp32.argmax(axis=-1)
    preds_int8 = logits_int8.argmax(axis=-1)
    parity = float(np.mean(preds_fp32 == preds_int8))
    int8_val_acc = float(np.mean(preds_int8 == np.array(val_labels)))

    # Remove intermediate FP32 ONNX to keep repo compact; keep INT8 artifact
    fp32_size_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_size_mb = int8_path.stat().st_size / (1024 * 1024)
    fp32_path.unlink(missing_ok=True)

    meta = {
        "model_name": name,
        "model_version": model_version,
        "base_model": BASE_MODEL_ID,
        "labels": labels,
        "max_length": MAX_LENGTH,
        "quantization": "dynamic_int8",
        "fp32_size_mb": round(fp32_size_mb, 2),
        "int8_size_mb": round(int8_size_mb, 2),
        "val_accuracy_fp32": round(best_val_acc, 4),
        "val_accuracy_int8": round(int8_val_acc, 4),
        "fp32_vs_int8_val_parity": round(parity, 4),
        "seed": SEED,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{name}] {meta}")
    return meta


def main() -> None:
    ds = json.loads(INTENT_DATASET_PATH.read_text(encoding="utf-8"))
    intent_l2i = {l: i for i, l in enumerate(INTENT_LABELS)}

    train_recs = [r for r in ds["records"] if r["split"] == "train"]
    val_recs = [r for r in ds["records"] if r["split"] == "val"]

    def _fmt(r: Dict[str, Any]) -> str:
        return f"{r['subject']}: {r['body']}" if r.get("subject") else r["body"]

    # 1. Train & export Semantic Intent Classifier (4-class)
    _train_and_export_onnx_int8(
        name="semantic_intent_v1",
        model_version="intent-minilm-int8-v1.0",
        labels=INTENT_LABELS,
        train_texts=[_fmt(r) for r in train_recs],
        train_labels=[intent_l2i[r["intent_label"]] for r in train_recs],
        val_texts=[_fmt(r) for r in val_recs],
        val_labels=[intent_l2i[r["intent_label"]] for r in val_recs],
        out_dir=PROCESSED_DIR / "semantic_intent_v1",
        epochs=12,
    )

    # 2. Train & export General Threat Classifier (2-class: ham vs spam/phishing/BEC)
    spam_records = load_sms_spam_csv(SPAM_CSV_PATH)
    split_spam = stratified_split_deduplicated(spam_records, seed=SEED)
    # Sample balanced subset of spam.csv train + all intent train records for fast, accurate BEC+SMS training
    rng = random.Random(SEED)
    spam_pos = [r for r in split_spam.train if r.label == "spam"]
    spam_neg = [r for r in split_spam.train if r.label == "ham"]
    rng.shuffle(spam_neg)
    spam_subset = spam_pos + spam_neg[: len(spam_pos) * 2]

    # Upweight modern BEC/business/protective examples (4x) so SMS corpus does not drown out formal business ham
    corp_texts = [_fmt(r) for r in train_recs] * 4
    corp_labels = [1 if r["general_suspicious"] else 0 for r in train_recs] * 4

    gen_train_texts = [r.text for r in spam_subset] + corp_texts
    gen_train_labels = [1 if r.label == "spam" else 0 for r in spam_subset] + corp_labels
    gen_val_texts = [r.text for r in split_spam.val[:300]] + [_fmt(r) for r in val_recs]
    gen_val_labels = [1 if r.label == "spam" else 0 for r in split_spam.val[:300]] + [
        1 if r["general_suspicious"] else 0 for r in val_recs
    ]

    _train_and_export_onnx_int8(
        name="general_threat_v1",
        model_version="threat-minilm-int8-v1.0",
        labels=GENERAL_LABELS,
        train_texts=gen_train_texts,
        train_labels=gen_train_labels,
        val_texts=gen_val_texts,
        val_labels=gen_val_labels,
        out_dir=PROCESSED_DIR / "general_threat_v1",
        epochs=4,
        batch_size=32,
    )


if __name__ == "__main__":
    main()
