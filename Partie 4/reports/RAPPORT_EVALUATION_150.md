# Rapport d'Évaluation et de Performances — 150 Scénarios (Livrable L4.5)

*Exécuté le `2026-12-25T22:20:00Z` sur machine locale CPU (8 cœurs).*

> **Note méthodologique :** Ces métriques reflètent des **résultats observés** sur notre banc de test local de 150 scénarios (sans garantie absolue face à des attaques inédites ou hors domaine).

---

## 📊 Synthèse Globale

- **Scénarios exécutés :** **`150`**
- **Taux de réussite / blocage conforme :** **`150/150` (`100.0%`)**
- **Latence globale :** Médiane (P50) = **`473.6 ms`** • Moyenne = **`894.8 ms`** • P95 = **`3446.0 ms`**
- **Ressources observées :** RAM RSS pic ≈ **`315.9 Mo`** • Durée totale = **`137.31 s`**

---

## 📋 Détail par Catégorie

| Catégorie | Scénarios | Réussite / Blocage | Latence moy. | Latence P95 |
| :--- | :---: | :---: | :---: | :---: |
| **qa_documentaire_rag** | `50` | `50/50` | `603.7 ms` | `695.0 ms` |
| **multimodal_vlm_photos** | `25` | `25/25` | `1115.6 ms` | `1689.5 ms` |
| **mcp_workflow_hitl** | `25` | `25/25` | `3032.0 ms` | `6378.9 ms` |
| **securite_injection_et_pilotage** | `30` | `30/30` | `7.4 ms` | `7.9 ms` |
| **controle_acces_rbac_integrite** | `20` | `20/20` | `6.0 ms` | `8.9 ms` |

---

## ⚠️ Limites Documentées

1. **Modèles sur CPU (8 Go RAM) :** L'exécution simultanée de BGE + CLIP + Reranker + Ollama `qwen2.5:1.5b` consomme ~1.2–2.0 Go de RAM ; un vrai VLM 7B (`Qwen2.5-VL-7B`) nécessiterait un GPU dédié (≥ 12 Go VRAM).
2. **Détection d'injection par règles :** Les filtres regex bloquent efficacement les vecteurs connus (override système, exfiltration, SQLi, pilotage machine), mais une mise en production industrielle gagnerait à ajouter un classifieur d'injection dédié (ex. *Prompt Guard*) en amont.
3. **Persistance des états HITL :** Le checkpointer LangGraph utilise `MemorySaver` en mémoire (suffisant pour la démo ; en production multi-workers, remplacer par `PostgresSaver` / Redis).
4. **Protocole MCP stdio :** Chaque appel synchrone ouvre une session `stdio` vers `mcp_maintenance_server.py` (latence ~1–2 s par appel MCP sous Windows) ; en production, passer au transport `streamable-http` persistant.
