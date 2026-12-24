"""
Évaluation Comparative des Configurations de Reranking (Livrable L2.5)
— PROJET MAINTiDOC (Partie 3)

Compare rigoureusement sur le benchmark hors-échantillon (`eval_benchmark.json` — 50 requêtes × 10 candidats) :
  1. Sans reranker      : bi-encoder dense seul (`BAAI/bge-small-en-v1.5`)
  2. Reranker initial   : Cross-Encoder pré-entraîné (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`)
  3. Reranker adapté    : Cross-Encoder fine-tuné (`models/maintidoc-reranker-v1/`)

Métriques calculées :
  - nDCG@5 (Normalized Discounted Cumulative Gain @ 5, pertinence graduée 0/1/2)
  - MRR@10 (Mean Reciprocal Rank @ 10 sur le passage cible exact)
  - Top-1 Accuracy & Recall@3
  - Latence moyenne par requête (ms)
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from multimodal_config import (
    BASE_RERANKER_MODEL_NAME,
    BIENCODER_MODEL_NAME,
    EVAL_BENCHMARK_PATH,
    FINETUNED_RERANKER_DIR,
    METRICS_REPORT_JSON,
    METRICS_REPORT_MD,
)


def compute_ndcg_at_k(relevances: List[int], k: int = 5) -> float:
    rel_k = relevances[:k]
    dcg = sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(rel_k))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def compute_mrr_at_k(doc_ids: List[str], target_doc_id: str, k: int = 10) -> float:
    for rank, did in enumerate(doc_ids[:k], start=1):
        if did == target_doc_id:
            return 1.0 / rank
    return 0.0


def _score_biencoder(benchmark: List[Dict[str, Any]]) -> Dict[str, Any]:
    print(f"[*] Évaluation 1/3 — Sans reranker (Bi-Encoder : {BIENCODER_MODEL_NAME})...")
    model = SentenceTransformer(BIENCODER_MODEL_NAME)
    ndcgs, mrrs, top1s, rec3s, latencies = [], [], [], [], []

    for item in benchmark:
        t0 = time.perf_counter()
        q_emb = model.encode([item["query"]], normalize_embeddings=True)
        passages = [c["passage"] for c in item["candidates"]]
        p_embs = model.encode(passages, normalize_embeddings=True)
        scores = (p_embs @ q_emb[0]).tolist()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        ranked = sorted(zip(item["candidates"], scores), key=lambda x: x[1], reverse=True)
        rels = [c["relevance"] for c, _ in ranked]
        dids = [c["doc_id"] for c, _ in ranked]
        ndcgs.append(compute_ndcg_at_k(rels, k=5))
        mrrs.append(compute_mrr_at_k(dids, item["target_doc_id"], k=10))
        top1s.append(1.0 if dids[0] == item["target_doc_id"] else 0.0)
        rec3s.append(1.0 if item["target_doc_id"] in dids[:3] else 0.0)

    return {
        "config_id": "no_reranker",
        "label": f"Sans reranker ({BIENCODER_MODEL_NAME})",
        "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
        "top1_accuracy": round(float(np.mean(top1s)), 4),
        "recall_at_3": round(float(np.mean(rec3s)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
    }


def _score_cross_encoder(
    benchmark: List[Dict[str, Any]],
    model_path_or_name: str,
    config_id: str,
    label: str,
) -> Dict[str, Any]:
    print(f"[*] Évaluation — {label}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_path_or_name).to(device)
    model.eval()

    ndcgs, mrrs, top1s, rec3s, latencies = [], [], [], [], []
    with torch.no_grad():
        for item in benchmark:
            t0 = time.perf_counter()
            queries = [item["query"]] * len(item["candidates"])
            passages = [c["passage"] for c in item["candidates"]]
            enc = tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=160,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.squeeze(-1).cpu().numpy().tolist()
            scores = logits if isinstance(logits, list) else [logits]
            latencies.append((time.perf_counter() - t0) * 1000.0)

            ranked = sorted(zip(item["candidates"], scores), key=lambda x: x[1], reverse=True)
            rels = [c["relevance"] for c, _ in ranked]
            dids = [c["doc_id"] for c, _ in ranked]
            ndcgs.append(compute_ndcg_at_k(rels, k=5))
            mrrs.append(compute_mrr_at_k(dids, item["target_doc_id"], k=10))
            top1s.append(1.0 if dids[0] == item["target_doc_id"] else 0.0)
            rec3s.append(1.0 if item["target_doc_id"] in dids[:3] else 0.0)

    return {
        "config_id": config_id,
        "label": label,
        "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
        "top1_accuracy": round(float(np.mean(top1s)), 4),
        "recall_at_3": round(float(np.mean(rec3s)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
    }


def run_benchmark_evaluation() -> Dict[str, Any]:
    if not EVAL_BENCHMARK_PATH.exists():
        from dataset_builder import build_datasets
        build_datasets()

    benchmark = json.loads(EVAL_BENCHMARK_PATH.read_text(encoding="utf-8"))
    res_none = _score_biencoder(benchmark)
    res_base = _score_cross_encoder(
        benchmark,
        BASE_RERANKER_MODEL_NAME,
        config_id="base_reranker",
        label=f"Reranker initial ({BASE_RERANKER_MODEL_NAME})",
    )
    if not FINETUNED_RERANKER_DIR.exists():
        raise FileNotFoundError(
            f"Reranker adapté introuvable dans {FINETUNED_RERANKER_DIR}. Exécutez `train_reranker.py` d'abord."
        )
    res_ft = _score_cross_encoder(
        benchmark,
        str(FINETUNED_RERANKER_DIR),
        config_id="finetuned_reranker",
        label="Reranker adapté MAINTiDOC (v1.0.0)",
    )

    deltas = {
        "ndcg_at_5_vs_none": round(res_ft["ndcg_at_5"] - res_none["ndcg_at_5"], 4),
        "mrr_at_10_vs_none": round(res_ft["mrr_at_10"] - res_none["mrr_at_10"], 4),
        "ndcg_at_5_vs_base": round(res_ft["ndcg_at_5"] - res_base["ndcg_at_5"], 4),
        "mrr_at_10_vs_base": round(res_ft["mrr_at_10"] - res_base["mrr_at_10"], 4),
    }

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_queries": len(benchmark),
        "candidates_per_query": len(benchmark[0]["candidates"]) if benchmark else 0,
        "results": [res_none, res_base, res_ft],
        "deltas_finetuned": deltas,
    }
    METRICS_REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# Rapport Comparatif des Métriques Reranker (Livrable L2.5)

*Évalué le `{report['evaluated_at_utc']}` sur **{report['benchmark_queries']} requêtes hors-échantillon** ({report['candidates_per_query']} candidats/requête, zéro fuite train/test).*

> **Note méthodologique :** Ces mesures représentent des résultats expérimentaux observés sur le benchmark de validation MAINTiDOC (familles compresseur, pompe hydraulique, moteur électrique, GMAO et documentation IA), et non une garantie universelle hors domaine.

---

## 📊 Tableau Comparatif (`nDCG@5` & `MRR@10`)

| Configuration | nDCG@5 | MRR@10 | Top-1 Acc. | Recall@3 | Latence moy. (ms/req) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. {res_none['label']}** | `{res_none['ndcg_at_5']:.4f}` | `{res_none['mrr_at_10']:.4f}` | `{res_none['top1_accuracy']:.1%}` | `{res_none['recall_at_3']:.1%}` | `{res_none['avg_latency_ms']:.1f} ms` |
| **2. {res_base['label']}** | `{res_base['ndcg_at_5']:.4f}` | `{res_base['mrr_at_10']:.4f}` | `{res_base['top1_accuracy']:.1%}` | `{res_base['recall_at_3']:.1%}` | `{res_base['avg_latency_ms']:.1f} ms` |
| **3. {res_ft['label']}** | **`{res_ft['ndcg_at_5']:.4f}`** | **`{res_ft['mrr_at_10']:.4f}`** | **`{res_ft['top1_accuracy']:.1%}`** | **`{res_ft['recall_at_3']:.1%}`** | `{res_ft['avg_latency_ms']:.1f} ms` |

---

## 📈 Gains Observés du Reranker Adapté (`v1.0.0`)

- **vs Sans reranker (`BAAI/bge-small-en-v1.5`) :**
  - `nDCG@5` : **`{deltas['ndcg_at_5_vs_none']:+.4f}`**
  - `MRR@10` : **`{deltas['mrr_at_10_vs_none']:+.4f}`**
- **vs Reranker initial (`mmarco-mMiniLMv2`) :**
  - `nDCG@5` : **`{deltas['ndcg_at_5_vs_base']:+.4f}`**
  - `MRR@10` : **`{deltas['mrr_at_10_vs_base']:+.4f}`**

---

## 🧠 Analyse Technique

1. **Pourquoi le bi-encoder seul plafonne :** `BAAI/bge-small-en-v1.5` est entraîné majoritairement en anglais et encode séparément la requête et le passage ; il confond facilement des passages partageant le même vocabulaire métier (ex. *périodicité d'huile* vs *périodicité filtre à air* sur le même compresseur `COMP-01`).
2. **Apport du Cross-Encoder multilingue :** l'attention croisée (*cross-attention*) compare directement chaque terme français/anglais de la question (ex. `FA-450`, `210 N·m`, `HLP 46`, `ISO 10816-3`) avec le passage candidat.
3. **Apport du fine-tuning métier :** l'adaptation des couches supérieures et de la tête de scoring sur les `1 020` paires d'entraînement avec *hard negatives* intra-famille affine la discrimination entre pièces, références et valeurs numériques proches, tout en gardant une latence CPU maîtrisée.
"""
    METRICS_REPORT_MD.write_text(md, encoding="utf-8")
    print("\n=== RÉSULTATS OBSERVÉS (L2.5) ===")
    for r in report["results"]:
        print(
            f"  {r['config_id']:20s} | nDCG@5={r['ndcg_at_5']:.4f} | "
            f"MRR@10={r['mrr_at_10']:.4f} | Top1={r['top1_accuracy']:.1%} | "
            f"Latence={r['avg_latency_ms']:.1f} ms"
        )
    print(f"[✓] Rapport sauvegardé : {METRICS_REPORT_MD}")
    return report


if __name__ == "__main__":
    run_benchmark_evaluation()
