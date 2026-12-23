"""
Fine-Tuning Local CPU du Reranker Multilingue (Livrable L2.4)
— PROJET MAINTiDOC (Partie 3)

Adapte le Cross-Encoder multilingue `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
sur le jeu de données vérifié de maintenance industrielle (`reranker_train.jsonl`).

Optimisé pour CPU 8 cœurs / 8 Go RAM :
  - Gel des embeddings (250k vocabulaire XLMR) et des 8 premières couches
  - Fine-tuning des 4 couches supérieures + tête de classification (PEFT couche-haute)
  - Perte `BCEWithLogitsLoss(pos_weight=3.0)` adaptée au ratio positifs / hard negatives
  - Sauvegarde versionnée dans `models/maintidoc-reranker-v1/` + `model_card.json`
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from multimodal_config import (
    BASE_RERANKER_MODEL_NAME,
    DATASET_STATS_PATH,
    DATASET_TRAIN_PATH,
    DATASET_VAL_PATH,
    FINETUNED_RERANKER_DIR,
    FINETUNED_RERANKER_VERSION,
    MODEL_CARD_PATH,
)


class PairDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        return {"query": r["query"], "passage": r["passage"], "label": float(r["label"])}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _freeze_lower_layers(model: AutoModelForSequenceClassification, unfreeze_top_n: int = 4) -> Tuple[int, int]:
    """Gèle les embeddings et les couches basses pour un entraînement rapide et léger en RAM sur CPU."""
    for param in model.parameters():
        param.requires_grad = False

    # Dégeler la tête de classification
    for name, param in model.named_parameters():
        if "classifier" in name or "pooler" in name:
            param.requires_grad = True

    # Dégeler les N dernières couches Transformer (encoder.layer.8..11)
    layers = None
    if hasattr(model, "deberta") and hasattr(model.deberta, "encoder"):
        layers = model.deberta.encoder.layer
    elif hasattr(model, "roberta") and hasattr(model.roberta, "encoder"):
        layers = model.roberta.encoder.layer
    elif hasattr(model, "bert") and hasattr(model.bert, "encoder"):
        layers = model.bert.encoder.layer
    elif hasattr(model, "base_model") and hasattr(model.base_model, "encoder"):
        layers = model.base_model.encoder.layer

    if layers is not None:
        total_layers = len(layers)
        for layer in layers[max(0, total_layers - unfreeze_top_n) :]:
            for param in layer.parameters():
                param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _evaluate_val(model, loader, loss_fn, device) -> Dict[str, float]:
    model.eval()
    losses = []
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits.squeeze(-1)
            loss = loss_fn(logits, labels)
            losses.append(float(loss.item()))
            probs = torch.sigmoid(logits).cpu().numpy().tolist()
            all_probs.extend(probs if isinstance(probs, list) else [probs])
            all_labels.extend(labels.cpu().numpy().tolist())
    auc = float(roc_auc_score(all_labels, all_probs)) if len(set(all_labels)) > 1 else 0.0
    return {"val_loss": float(np.mean(losses)), "val_roc_auc": round(auc, 4)}


def train_reranker(
    epochs: int = 2,
    batch_size: int = 16,
    max_length: int = 160,
    learning_rate: float = 5e-5,
    unfreeze_top_n: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not DATASET_TRAIN_PATH.exists():
        from dataset_builder import build_datasets
        build_datasets(seed=seed)

    train_rows = _load_jsonl(DATASET_TRAIN_PATH)
    val_rows = _load_jsonl(DATASET_VAL_PATH)
    print(f"[*] Chargement du reranker de base : {BASE_RERANKER_MODEL_NAME} (device={device})")

    tokenizer = AutoTokenizer.from_pretrained(BASE_RERANKER_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_RERANKER_MODEL_NAME, num_labels=1
    ).to(device)

    trainable_params, total_params = _freeze_lower_layers(model, unfreeze_top_n=unfreeze_top_n)
    print(
        f"[*] Paramètres entraînables : {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / total_params:.2f} % — top {unfreeze_top_n} couches + tête)"
    )

    def collate_fn(batch_items: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        queries = [x["query"] for x in batch_items]
        passages = [x["passage"] for x in batch_items]
        labels = torch.tensor([x["label"] for x in batch_items], dtype=torch.float32)
        enc = tokenizer(
            queries,
            passages,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    train_loader = DataLoader(PairDataset(train_rows), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(PairDataset(val_rows), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0], device=device))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )

    # Baseline validation avant fine-tuning
    pre_val = _evaluate_val(model, val_loader, loss_fn, device)
    print(f"[Baseline avant fine-tuning] val_loss={pre_val['val_loss']:.4f} | val_roc_auc={pre_val['val_roc_auc']:.4f}")

    best_auc = -1.0
    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_losses = []
        ep_t0 = time.perf_counter()

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits.squeeze(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_losses.append(float(loss.item()))

            if step % 20 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch}/{epochs} | step {step}/{len(train_loader)} | train_loss={np.mean(ep_losses):.4f}")

        val_metrics = _evaluate_val(model, val_loader, loss_fn, device)
        ep_sec = round(time.perf_counter() - ep_t0, 2)
        ep_record = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "val_loss": round(val_metrics["val_loss"], 4),
            "val_roc_auc": val_metrics["val_roc_auc"],
            "duration_sec": ep_sec,
        }
        history.append(ep_record)
        print(
            f"[Epoch {epoch} terminé en {ep_sec}s] train_loss={ep_record['train_loss']:.4f} | "
            f"val_loss={ep_record['val_loss']:.4f} | val_roc_auc={ep_record['val_roc_auc']:.4f}"
        )

        if val_metrics["val_roc_auc"] >= best_auc:
            best_auc = val_metrics["val_roc_auc"]
            FINETUNED_RERANKER_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(FINETUNED_RERANKER_DIR))
            tokenizer.save_pretrained(str(FINETUNED_RERANKER_DIR))

    total_duration = round(time.perf_counter() - t_start, 2)
    dataset_stats = json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8")) if DATASET_STATS_PATH.exists() else {}

    model_card = {
        "model_name": "maintidoc-reranker-v1",
        "version": FINETUNED_RERANKER_VERSION,
        "base_model": BASE_RERANKER_MODEL_NAME,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "max_length": max_length,
            "learning_rate": learning_rate,
            "unfreeze_top_n_layers": unfreeze_top_n,
            "pos_weight": 3.0,
            "seed": seed,
        },
        "parameters": {
            "trainable": trainable_params,
            "total": total_params,
            "trainable_pct": round(100.0 * trainable_params / total_params, 2),
        },
        "dataset": {
            "train_examples": len(train_rows),
            "val_examples": len(val_rows),
            "sha256_train": dataset_stats.get("sha256_train"),
        },
        "validation_baseline": pre_val,
        "best_val_roc_auc": best_auc,
        "training_history": history,
        "total_training_sec": total_duration,
    }
    MODEL_CARD_PATH.write_text(json.dumps(model_card, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[✓] Modèle adapté versionné sauvegardé dans : {FINETUNED_RERANKER_DIR} ({total_duration}s)")
    return model_card


if __name__ == "__main__":
    train_reranker()
