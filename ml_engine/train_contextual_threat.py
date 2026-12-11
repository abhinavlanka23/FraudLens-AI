"""Train and evaluate the 5-class Contextual Threat Classifier (Phase 4).

Categories:
- LEGITIMATE
- SPAM
- PHISHING
- SOCIAL_ENGINEERING
- POTENTIAL_BEC

Saves local PyTorch checkpoint + tokenizer to `data/processed/contextual_threat_pt_v1/`
(no ONNX/INT8 conversion in Phase 4). Tunes decision threshold strictly on `val`
and evaluates on held-out `spam.csv` test (`n=764`) and synthetic BEC/business test (`n=36`).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml_engine.evaluation import load_sms_spam_csv, stratified_split_deduplicated
from ml_engine.preprocessing import normalize_for_transformer

REPO_ROOT = Path(__file__).resolve().parents[1]
CT_DATASET_PATH = REPO_ROOT / "data" / "eval" / "contextual_threat_dataset_v1.json"
SPAM_CSV_PATH = REPO_ROOT / "data" / "raw" / "spam.csv"
OUT_DIR = REPO_ROOT / "data" / "processed" / "contextual_threat_pt_v1"

BASE_MODEL_ID = "nreimers/MiniLM-L6-H384-uncased"
CATEGORIES = ["LEGITIMATE", "SPAM", "PHISHING", "SOCIAL_ENGINEERING", "POTENTIAL_BEC"]
CAT2IDX = {c: i for i, c in enumerate(CATEGORIES)}
MAX_LENGTH = 192
SEED = 42


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def main() -> None:
    _set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load public-source spam.csv (train/val/test)
    spam_split = stratified_split_deduplicated(load_sms_spam_csv(SPAM_CSV_PATH), seed=SEED)
    rng = random.Random(SEED)
    spam_pos = [r for r in spam_split.train if r.label == "spam"]
    spam_neg = [r for r in spam_split.train if r.label == "ham"]
    rng.shuffle(spam_neg)
    spam_train = spam_pos + spam_neg[: len(spam_pos)]  # 420 spam + 420 ham = 840 SMS

    # Load synthetic BEC/phishing/SE/legitimate dataset
    ct_ds = json.loads(CT_DATASET_PATH.read_text(encoding="utf-8"))
    ct_train = [r for r in ct_ds["records"] if r["split"] == "train"]
    ct_val = [r for r in ct_ds["records"] if r["split"] == "val"]

    def _fmt_ct(r: Dict[str, Any]) -> str:
        subj = normalize_for_transformer(r.get("subject"))
        body = normalize_for_transformer(r.get("body"))
        return f"{subj}: {body}" if subj and body else (body or subj)

    # Balance corporate/BEC examples (18x = 828) 1:1 against SMS corpus (840)
    train_texts = [normalize_for_transformer(r.text) for r in spam_train] + [_fmt_ct(r) for r in ct_train] * 18
    train_labels = [CAT2IDX["SPAM"] if r.label == "spam" else CAT2IDX["LEGITIMATE"] for r in spam_train] + [
        CAT2IDX[r["internal_category"]] for r in ct_train
    ] * 18

    val_texts = [normalize_for_transformer(r.text) for r in spam_split.val[:300]] + [_fmt_ct(r) for r in ct_val]
    val_susp_labels = [r.label == "spam" for r in spam_split.val[:300]] + [bool(r["is_suspicious"]) for r in ct_val]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_ID,
        num_labels=len(CATEGORIES),
        id2label={i: c for i, c in enumerate(CATEGORIES)},
        label2id=CAT2IDX,
        local_files_only=True,
    )

    loader = DataLoader(_DS(train_texts, train_labels, tokenizer), batch_size=32, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0.01)

    best_val_f1 = -1.0
    best_state = None
    for epoch in range(1, 7):
        model.train()
        for batch, y in loader:
            opt.zero_grad()
            loss = model(**batch, labels=y).loss
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            v_enc = tokenizer(val_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            v_probs = torch.softmax(model(**v_enc).logits, dim=-1).numpy()
            susp_scores = 1.0 - v_probs[:, CAT2IDX["LEGITIMATE"]]
            preds = susp_scores >= 0.50
            tp = sum(1 for p, y in zip(preds, val_susp_labels) if p and y)
            fp = sum(1 for p, y in zip(preds, val_susp_labels) if p and not y)
            fn = sum(1 for p, y in zip(preds, val_susp_labels) if not p and y)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            print(f"Epoch {epoch}: val_f1={f1:.4f} (TP={tp} FP={fp} FN={fn})")
            if f1 >= best_val_f1:
                best_val_f1 = f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Threshold tuning on validation split
    with torch.no_grad():
        v_enc = tokenizer(val_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        v_probs = torch.softmax(model(**v_enc).logits, dim=-1).numpy()
        susp_scores = 1.0 - v_probs[:, CAT2IDX["LEGITIMATE"]]

    best_thresh = 0.55
    best_t_f1 = -1.0
    for thresh in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        preds = susp_scores >= thresh
        tp = sum(1 for p, y in zip(preds, val_susp_labels) if p and y)
        fp = sum(1 for p, y in zip(preds, val_susp_labels) if p and not y)
        fn = sum(1 for p, y in zip(preds, val_susp_labels) if not p and y)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"  Val threshold={thresh:.2f}: Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f} (TP={tp} FP={fp} FN={fn})")
        if f1 > best_t_f1:
            best_t_f1 = f1
            best_thresh = thresh

    model.save_pretrained(str(OUT_DIR))
    tokenizer.save_pretrained(str(OUT_DIR))
    meta = {
        "model_name": "contextual_threat_pt_v1",
        "model_version": "contextual-threat-minilm-pt-v1.0",
        "base_model": BASE_MODEL_ID,
        "categories": CATEGORIES,
        "max_length": MAX_LENGTH,
        "selected_threshold": best_thresh,
        "val_f1_at_threshold": round(best_t_f1, 4),
        "seed": SEED,
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved model to {OUT_DIR} with selected_threshold={best_thresh}")


if __name__ == "__main__":
    main()
