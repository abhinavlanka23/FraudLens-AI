"""Reproducible ONNX vs Original vs INT8 benchmark for FraudLens AI (Phase 5).

Measures:
- Quantization accuracy & disagreement rates on held-out test splits:
  1. `intent_dataset_v1.json` test (`n=99`)
  2. `spam.csv` test (`n=764`)
  3. `contextual_threat_dataset_v1.json` test (`n=36`)
- Cold init time, warm median & p95 latency (short & long messages), peak RSS, and sizes.
"""

from __future__ import annotations

import json
import platform
import resource
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml_engine.contextual_threat_classifier import classify_contextual_threat
from ml_engine.evaluation import load_sms_spam_csv, stratified_split_deduplicated
from ml_engine.onnx_inference import OnnxModelSession
from ml_engine.semantic_intent import classify_credential_intent

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "ml_engine" / "models"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
INTENT_DS = REPO_ROOT / "data" / "eval" / "intent_dataset_v1.json"
CT_DS = REPO_ROOT / "data" / "eval" / "contextual_threat_dataset_v1.json"
SPAM_CSV = REPO_ROOT / "data" / "raw" / "spam.csv"


def _metrics(preds: List[bool], labels: List[bool]) -> Dict[str, Any]:
    tp = sum(1 for p, y in zip(preds, labels) if p and y)
    fp = sum(1 for p, y in zip(preds, labels) if p and not y)
    fn = sum(1 for p, y in zip(preds, labels) if not p and y)
    tn = sum(1 for p, y in zip(preds, labels) if not p and not y)
    acc = (tp + tn) / max(1, len(labels))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "acc": round(acc, 4),
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _eval_pt_batch(pt_dir: Path, texts: List[str], labels: List[str]) -> List[Dict[str, float]]:
    tok = AutoTokenizer.from_pretrained(str(pt_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(pt_dir), local_files_only=True)
    model.eval()
    out: List[Dict[str, float]] = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            enc = tok(batch, padding=True, truncation=True, max_length=192, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
            for row in probs:
                out.append({l: float(row[idx]) for idx, l in enumerate(labels)})
    return out


def main() -> None:
    print(f"Hardware: {platform.platform()} | Python {platform.python_version()} | ORT {ort.__version__} | Providers={ort.get_available_providers()}")

    # 1. Semantic Intent Quantization Accuracy (n=99)
    intent_ds = json.loads(INTENT_DS.read_text(encoding="utf-8"))
    intent_test = [r for r in intent_ds["records"] if r["split"] == "test"]
    intent_labels_bool = [r["intent_label"] == "ACTIVE_HARVEST" for r in intent_test]

    # Compare FP32 ONNX vs INT8 ONNX via actual classify_credential_intent pipeline
    preds_fp32 = [
        classify_credential_intent(r["subject"], r["body"], precision="fp32").is_active_harvest
        for r in intent_test
    ]
    preds_int8 = [
        classify_credential_intent(r["subject"], r["body"], precision="int8").is_active_harvest
        for r in intent_test
    ]
    # Also original PyTorch on full text
    pt_intent_probs = _eval_pt_batch(
        PROCESSED_DIR / "semantic_intent_pt_v1",
        [f"{r['subject']}: {r['body']}" for r in intent_test],
        ["ACTIVE_HARVEST", "PROTECTIVE_WARNING", "BENIGN", "UNCERTAIN"],
    )
    preds_pt_raw = [p["ACTIVE_HARVEST"] >= 0.60 for p in pt_intent_probs]

    disagree_fp32_int8_intent = sum(1 for a, b in zip(preds_fp32, preds_int8) if a != b) / len(intent_test)
    print("\n--- Semantic Intent (n=99 held-out) ---")
    print("  Original PyTorch (full):", _metrics(preds_pt_raw, intent_labels_bool))
    print("  ONNX FP32 (pipeline)  :", _metrics(preds_fp32, intent_labels_bool))
    print("  ONNX INT8 (pipeline)  :", _metrics(preds_int8, intent_labels_bool))
    print(f"  FP32 vs INT8 disagreement rate: {disagree_fp32_int8_intent:.4f}")

    # 2. Contextual Threat Quantization Accuracy (spam.csv n=764 & BEC/Business n=36)
    spam_split = stratified_split_deduplicated(load_sms_spam_csv(SPAM_CSV), seed=42)
    spam_labels = [r.label == "spam" for r in spam_split.test]
    ct_ds = json.loads(CT_DS.read_text(encoding="utf-8"))
    ct_test = [r for r in ct_ds["records"] if r["split"] == "test"]
    ct_labels = [bool(r["is_suspicious"]) for r in ct_test]

    print("\n--- Contextual Threat: spam.csv (n=764) ---")
    spam_preds = {}
    for b in ("original", "onnx_fp32", "onnx_int8"):
        spam_preds[b] = [
            classify_contextual_threat(None, r.text, backend=b).predicted_class == "spam"
            for r in spam_split.test
        ]
        print(f"  {b:10s}:", _metrics(spam_preds[b], spam_labels))
    print(f"  Original vs INT8 disagreement: {sum(a!=b for a,b in zip(spam_preds['original'], spam_preds['onnx_int8']))/len(spam_labels):.4f}")

    print("\n--- Contextual Threat: BEC/Business (n=36) ---")
    ct_preds = {}
    for b in ("original", "onnx_fp32", "onnx_int8"):
        ct_preds[b] = [
            classify_contextual_threat(r["subject"], r["body"], backend=b).predicted_class == "spam"
            for r in ct_test
        ]
        print(f"  {b:10s}:", _metrics(ct_preds[b], ct_labels))
    print(f"  Original vs INT8 disagreement: {sum(a!=b for a,b in zip(ct_preds['original'], ct_preds['onnx_int8']))/len(ct_labels):.4f}")

    # 3. Cold Init & Warm Latency Benchmark (Short & Long)
    print("\n--- Latency & Cold Init Benchmark ---")
    for label, precision in [("ONNX FP32", "fp32"), ("ONNX INT8", "int8")]:
        t_cold = time.perf_counter()
        sess = OnnxModelSession(MODELS_DIR / "semantic_intent_onnx", precision=precision)
        cold_ms = (time.perf_counter() - t_cold) * 1000.0

        short_win = sess.build_contextual_windows("Please reply with your OTP now.", subject_prefix="Demo: ").windows
        long_text = "Quarterly infrastructure reliability summary and cloud service metrics for your review. " * 24
        long_win = sess.build_contextual_windows(long_text, subject_prefix="Report: ").windows

        for _ in range(5):
            sess.predict_batch_windows(short_win)
            sess.predict_batch_windows(long_win)

        short_times = []
        long_times = []
        for _ in range(25):
            t0 = time.perf_counter()
            sess.predict_batch_windows(short_win)
            short_times.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            sess.predict_batch_windows(long_win)
            long_times.append((time.perf_counter() - t0) * 1000.0)

        print(
            f"  {label}: cold={cold_ms:.1f}ms | short med={np.median(short_times):.2f}ms p95={np.percentile(short_times,95):.2f}ms | "
            f"long({len(long_win)}w) med={np.median(long_times):.2f}ms p95={np.percentile(long_times,95):.2f}ms"
        )

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"\nPeak RSS memory (benchmark process): {rss_mb:.1f} MB")


if __name__ == "__main__":
    main()
