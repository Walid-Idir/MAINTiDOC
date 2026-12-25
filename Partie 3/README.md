# PROJET MAINTiDOC — Partie 3 : IA Multimodale, VLM & Fine-Tuning Reranker

Extension multimodale et adaptation de domaine (100 % locale sur CPU) couvrant l'analyse d'images d'équipements, la fusion RRF, le fine-tuning d'un reranker multilingue, les sorties structurées **Pydantic v2** et l'évaluation comparative **`nDCG@5` / `MRR@10`**.

---

## 🎯 Livrables Réalisés (`L2.1` à `L2.6`)

| Référence | Livrable attendu | Fichier(s) | Statut |
| :--- | :--- | :--- | :---: |
| **L2.1** | Module d'analyse d'images avec VLM | `vlm_analyzer.py` (Ollama VLM + fallback CLIP ViT-B/32 & détection d'ambiguïté) | ✅ |
| **L2.2** | Pipeline RAG multimodal & Pydantic | `multimodal_rag.py`, `schemas.py` (`MultimodalRAGResponse`, `DocumentCitation`, `ImageAnalysisResult`) | ✅ |
| **L2.3** | Jeu de données d'adaptation vérifié | `dataset_builder.py`, `data/reranker_train.jsonl` (1 020), `data/reranker_val.jsonl` (180), `data/eval_benchmark.json` (50 req.) | ✅ |
| **L2.4** | Reranker adapté et versionné | `train_reranker.py`, `models/maintidoc-reranker-v1/` (`v1.0.0`, `model_card.json`) | ✅ |
| **L2.5** | Rapport comparatif des métriques | `evaluate_reranker.py`, `reports/RAPPORT_METRIQUES.md`, `reports/metrics_comparison.json` | ✅ |
| **L2.6** | Application V2 texte + photographie | `ui_multimodal.py` intégré dans `Partie 1/app.py` (onglet **🔬 VLM & Reranker**) | ✅ |

---

## 📊 Résultats Observés (`L2.5`)

Benchmark hors-échantillon (**50 requêtes × 10 candidats**, zéro fuite train/test) :

| Configuration | nDCG@5 | MRR@10 | Top-1 Acc. | Recall@3 | Latence moy. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Sans reranker (`BAAI/bge-small-en-v1.5`)** | `0.9329` | `0.9700` | `94.0 %` | `100.0 %` | `422.9 ms` |
| **2. Reranker initial (`mmarco-mMiniLMv2`)** | `0.9426` | `0.9900` | `98.0 %` | `100.0 %` | `529.4 ms` |
| **3. Reranker adapté (`maintidoc-reranker-v1`)** | **`0.9522`** | **`1.0000`** | **`100.0 %`** | **`100.0 %`** | `528.4 ms` |

- **Validation ROC-AUC** durant l'entraînement : `0.9756` (baseline) → `0.9933` (Époque 1) → **`0.9940`** (Époque 2), en 7 min sur CPU 8 cœurs (`7,24 M` paramètres entraînables — 6.16 % des poids).
- Rapport complet : [`reports/RAPPORT_METRIQUES.md`](reports/RAPPORT_METRIQUES.md).

---

## 🏗️ Structure du Dossier `Partie 3/`

```text
Partie 3/
├── multimodal_config.py        # Chemins, modèles, seuils d'ambiguïté
├── schemas.py                  # Modèles Pydantic v2 (citations, incertitudes, clarification)
├── vlm_analyzer.py             # Analyse photo VLM Ollama / CLIP Zero-Shot + contrôle qualité
├── dataset_builder.py          # Génération & vérification des 1 200 exemples + benchmark 50 req.
├── train_reranker.py           # Fine-tuning CPU top-4 couches + versionnage model_card.json
├── evaluate_reranker.py        # Benchmark comparatif nDCG@5 / MRR@10
├── multimodal_rag.py           # Fusion RRF + Reranker switchable + sortie Pydantic
├── ui_multimodal.py            # Onglet VLM & Reranker embarqué dans Partie 1/app.py
├── test_multimodal_e2e.py      # Suite de validation automatisée (5 scénarios)
├── data/                       # Dataset vérifié JSONL + stats SHA-256 + benchmark
├── models/maintidoc-reranker-v1/  # Modèle fine-tuné versionné (model_card.json)
└── reports/                    # RAPPORT_METRIQUES.md & metrics_comparison.json
```

---

## 🚀 Exécution Rapide

```powershell
cd "C:\Users\user\PROJET MAINTiDOC\Partie 3"

# 1. Regénérer le jeu de données vérifié (1 200 exemples)
& "..\venv\Scripts\python.exe" dataset_builder.py

# 2. Fine-tuner le reranker multilingue sur CPU (~7 min)
& "..\venv\Scripts\python.exe" train_reranker.py

# 3. Évaluer Sans vs Initial vs Adapté (nDCG@5 & MRR@10)
& "..\venv\Scripts\python.exe" evaluate_reranker.py

# 4. Lancer la validation E2E (Pydantic, photo réelle, ambiguïté)
& "..\venv\Scripts\python.exe" test_multimodal_e2e.py
```

L'interface graphique V2 est directement accessible dans l'application unifiée (`Partie 1/app.py` → **`http://localhost:8501`**, onglet **🔬 VLM & Reranker**).
