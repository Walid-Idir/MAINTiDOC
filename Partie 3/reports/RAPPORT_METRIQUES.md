# Rapport Comparatif des Métriques Reranker (Livrable L2.5)

*Évalué le `2026-12-25T21:46:58Z` sur **50 requêtes hors-échantillon** (10 candidats/requête, zéro fuite train/test).*

> **Note méthodologique :** Ces mesures représentent des résultats expérimentaux observés sur le benchmark de validation MAINTiDOC (familles compresseur, pompe hydraulique, moteur électrique, GMAO et documentation IA), et non une garantie universelle hors domaine.

---

## 📊 Tableau Comparatif (`nDCG@5` & `MRR@10`)

| Configuration | nDCG@5 | MRR@10 | Top-1 Acc. | Recall@3 | Latence moy. (ms/req) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Sans reranker (BAAI/bge-small-en-v1.5)** | `0.9329` | `0.9700` | `94.0%` | `100.0%` | `422.9 ms` |
| **2. Reranker initial (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)** | `0.9426` | `0.9900` | `98.0%` | `100.0%` | `529.4 ms` |
| **3. Reranker adapté MAINTiDOC (v1.0.0)** | **`0.9522`** | **`1.0000`** | **`100.0%`** | **`100.0%`** | `528.4 ms` |

---

## 📈 Gains Observés du Reranker Adapté (`v1.0.0`)

- **vs Sans reranker (`BAAI/bge-small-en-v1.5`) :**
  - `nDCG@5` : **`+0.0193`**
  - `MRR@10` : **`+0.0300`**
- **vs Reranker initial (`mmarco-mMiniLMv2`) :**
  - `nDCG@5` : **`+0.0096`**
  - `MRR@10` : **`+0.0100`**

---

## 🧠 Analyse Technique

1. **Pourquoi le bi-encoder seul plafonne :** `BAAI/bge-small-en-v1.5` est entraîné majoritairement en anglais et encode séparément la requête et le passage ; il confond facilement des passages partageant le même vocabulaire métier (ex. *périodicité d'huile* vs *périodicité filtre à air* sur le même compresseur `COMP-01`).
2. **Apport du Cross-Encoder multilingue :** l'attention croisée (*cross-attention*) compare directement chaque terme français/anglais de la question (ex. `FA-450`, `210 N·m`, `HLP 46`, `ISO 10816-3`) avec le passage candidat.
3. **Apport du fine-tuning métier :** l'adaptation des couches supérieures et de la tête de scoring sur les `1 020` paires d'entraînement avec *hard negatives* intra-famille affine la discrimination entre pièces, références et valeurs numériques proches, tout en gardant une latence CPU maîtrisée.
