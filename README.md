# MAINTiDOC — Intelligence Documentaire & Maintenance Industrielle

Plateforme **100 % open source et locale** en 4 incréments unifiés :
1. **Partie 1 — Socle Documentaire & RAG Multimodal** (`PyMuPDF`, `BGE 384D`, `CLIP 512D`, **PostgreSQL PGVector**, Agent LangChain & **Qwen 2.5** via Ollama).
2. **Partie 2 — Orchestration Agentique LangGraph & MCP** (serveur/client MCP GMAO, brouillons de tickets, **approbation humaine HITL `interrupt()`**, RBAC, signature `HMAC-SHA256` et **idempotence**).
3. **Partie 3 — IA Multimodale, VLM & Fine-Tuning Reranker** (analyse photo VLM/CLIP avec détection d'ambiguïté, sorties structurées **Pydantic v2**, dataset vérifié `1 200` exemples, reranker multilingue fine-tuné `v1.0.0`, benchmark `nDCG@5` / `MRR@10`).
4. **Partie 4 — Backend FastAPI, Bot Telegram, Sécurité & Déploiement** (API REST unifiée `:8000`, bot Telegram 8 commandes + boutons HITL, protection anti-injection/pilotage machine, Docker Compose, tests `pytest` & benchmark **150 scénarios**).

---

## 🎯 Modules & Livrables

### Partie 1 — Socle Documentaire et RAG Multimodal
- **Extraction & Indexation :** `PyMuPDF` (texte, tableaux Markdown, figures PNG), embeddings `BAAI/bge-small-en-v1.5` (384D) et `openai/clip-vit-base-patch32` (512D) dans **PostgreSQL 16 + PGVector**.
- **Interrogation unifiée :** bascule **Agent LangChain (ReAct)** vs **RAG Direct (LlamaIndex)**, recherche visuelle *Text-to-Image* et upload de photo *Image-to-Image* dans le chat.
- **Documentation :** [`Partie 1/NOTE_TECHNIQUE.md`](Partie%201/NOTE_TECHNIQUE.md) • [`Partie 1/README.md`](Partie%201/README.md).

### Partie 2 — Orchestration Agentique LangGraph & MCP (GMAO)
- **Workflow contrôlé (`workflow_langgraph.py`) :** graphe d'états **LangGraph** avec interruption humaine (`interrupt()` / `Command(resume=...)`) avant toute création de ticket.
- **Serveur & Client MCP (`mcp_maintenance_server.py` / `mcp_client.py`) :** expose `list_equipments`, `get_equipment_history(equipment_id)`, `get_open_tickets(equipment_id)` et `create_ticket(equipment_id, title, description, approval_token)`.
- **Sécurité & Audit (`security.py` / `maintenance_db.py`) :** jeton signé **`HMAC-SHA256`** lié à l'utilisateur, son rôle **RBAC** (`supervisor`/`technician` autorisés, `viewer` refusé) et au **contenu exact (`SHA-256`)** ; anti-doublon par **idempotence** ; journal `security_audit_log`.
- **Interface unifiée :** intégrée directement dans **`Partie 1/app.py`** via l'onglet **🛠️ Tickets & GMAO (MCP)** et le sélecteur RBAC dans la barre latérale.
- **Documentation & Tests :** [`Partie 2/README.md`](Partie%202/README.md) • [`Partie 2/WORKFLOW_LANGGRAPH.md`](Partie%202/WORKFLOW_LANGGRAPH.md) • [`Partie 2/demo_e2e.py`](Partie%202/demo_e2e.py).

### Partie 3 — IA Multimodale, VLM & Fine-Tuning Reranker
- **VLM & Ambiguïté (`vlm_analyzer.py`) :** analyse de photographies via VLM Ollama (`qwen2.5vl:3b`) ou fallback CLIP ViT-B/32 avec contrôle qualité et demande explicite de clarification en cas d'ambiguïté.
- **Reranker Adapté (`train_reranker.py` / `evaluate_reranker.py`) :** fine-tuning CPU de `mmarco-mMiniLMv2` sur `1 200` paires vérifiées → **`nDCG@5 = 0.9522`** (`+0.0193` vs sans reranker) et **`MRR@10 = 1.0000`** (`Top-1 = 100 %`) sur 50 requêtes hors-échantillon.
- **Sorties Structurées Pydantic (`schemas.py` / `multimodal_rag.py`) :** citations vérifiables, confiance, notes d'incertitude et onglet intégré **🔬 VLM & Reranker**.
- **Documentation :** [`Partie 3/README.md`](Partie%203/README.md) • [`Partie 3/reports/RAPPORT_METRIQUES.md`](Partie%203/reports/RAPPORT_METRIQUES.md).

### Partie 4 — Backend FastAPI, Bot Telegram, Sécurité & Déploiement
- **API FastAPI Unifiée (`api_server.py`) :** endpoints `/health`, `/me`, `/ask`, `/analyze`, `/equipment/{id}/history`, `/equipment/{id}/tickets`, `/tickets/draft`, `/tickets/approve`, `/tickets/cancel`, `/audit`.
- **Bot Telegram (`telegram_bot.py`) :** commandes `/start`, `/ask`, `/analyze` (photo), `/history`, `/tickets`, `/create_ticket`, `/approve`, `/cancel` + boutons inline d'approbation humaine.
- **Sécurité & Évaluation (`security_guard.py`, `evaluate_150_scenarios.py`) :** blocage anti-injection de prompt & interdiction de pilotage machine, RBAC par ID Telegram, rate limiting, `13/13` tests `pytest` et **`150/150` scénarios** validés.
- **Documentation & Déploiement :** [`Partie 4/README.md`](Partie%204/README.md) • [`Partie 4/reports/RAPPORT_EVALUATION_150.md`](Partie%204/reports/RAPPORT_EVALUATION_150.md) • [`docker-compose.yml`](docker-compose.yml).

---

## 🏗️ Architecture Détaillée par Partie

### 📐 Architecture — Partie 1 : RAG Multimodal & Agent LangChain
![Architecture Partie 1 — RAG Multimodal & Agent LangChain](docs/architecture_partie1.jpg)

### 📐 Architecture — Partie 2 : Orchestration Agentique LangGraph & MCP
![Architecture Partie 2 — Orchestration Agentique LangGraph & MCP](docs/architecture_partie2.jpg)

---

## 🏗️ Arborescence du Projet

```text
MAINTiDOC/
│
├── docker-compose.yml              # Déploiement multi-conteneurs (Postgres PGVector + Streamlit)
├── Dockerfile                      # Conteneurisation de l'application Streamlit
├── .dockerignore                   # Optimisation du build Docker
├── requirements.txt                # Dépendances Python du projet
├── README.md                       # Présentation globale du dépôt
├── docs/screenshots/               # Captures d'écran de l'interface
│
├── Partie 1/                       # 🚀 RAG Multimodal & Interface Unifiée
│   ├── app.py                      # Interface Web Streamlit unifiée (RAG + GMAO/MCP)
│   ├── agentic_rag.py              # 🤖 Agent LangChain (ReAct & Outils)
│   ├── rag_pipeline.py             # Pipeline RAG Direct LlamaIndex + Qwen 2.5 (Ollama)
│   ├── image_processor.py          # Modèle CLIP (512D), Zero-Shot & Image-to-Image
│   ├── extractor.py                # Extracteur multimodal PyMuPDF
│   ├── indexer.py                  # Indexeur vectoriel BGE (384D) dans PGVector
│   ├── search_engine.py            # Moteur de recherche sémantique multi-type
│   ├── cli_search.py               # Interface en ligne de commande unifiée
│   ├── main.py                     # Pipeline automatisé de bout en bout
│   ├── config.py                   # Paramètres DB PGVector, modèles et chemins
│   ├── schema_pgvector.sql         # Schémas DDL PostgreSQL
│   ├── NOTE_TECHNIQUE.md           # Note technique complète
│   └── extracted_assets/           # Images PNG, tableaux MD et uploads chat
│
└── Partie 2/                       # 🛠️ Orchestration Agentique LangGraph & MCP
    ├── ui_etape3.py                # Composant UI GMAO/MCP embarqué dans app.py
    ├── app_etape3.py               # Lanceur standalone optionnel (:8502)
    ├── workflow_langgraph.py       # Graphe LangGraph avec interruption humaine HITL
    ├── mcp_maintenance_server.py   # Serveur MCP (stdio JSON-RPC) + contrôles serveur
    ├── mcp_client.py               # Client MCP intégré (async + sync)
    ├── security.py                 # Tokens HMAC-SHA256, hash SHA-256, RBAC, idempotence
    ├── maintenance_db.py           # Base GMAO SQLite + journal d'audit sécurité
    ├── etape3_config.py            # Configuration GMAO, RBAC et clés HMAC
    ├── config.py                   # Alias de rétrocompatibilité
    ├── demo_e2e.py                 # Validation automatisée de bout en bout (7 tests)
    ├── WORKFLOW_LANGGRAPH.md       # Documentation détaillée du graphe & de la sécurité
    └── README.md                   # Guide détaillé de la Partie 2

├── Partie 3/                       # 🔬 IA Multimodale, VLM & Fine-Tuning Reranker
│   ├── vlm_analyzer.py             # Analyse photo VLM Ollama / CLIP + ambiguïté
│   ├── schemas.py                  # Modèles Pydantic v2 (citations, incertitudes, clarification)
│   ├── dataset_builder.py          # Dataset vérifié (1 200 exemples) + benchmark 50 req.
│   ├── train_reranker.py           # Fine-tuning CPU mmarco-mMiniLMv2 + model_card.json
│   ├── evaluate_reranker.py        # Benchmark comparatif nDCG@5 / MRR@10
│   ├── multimodal_rag.py           # Fusion RRF + Reranker switchable + Pydantic
│   ├── ui_multimodal.py            # Onglet VLM & Reranker intégré dans app.py
│   ├── test_multimodal_e2e.py      # Suite de validation E2E (5 scénarios)
│   └── reports/                    # RAPPORT_METRIQUES.md & metrics_comparison.json
│
└── Partie 4/                       # 🤖 Backend FastAPI, Bot Telegram, Sécurité & Eval
    ├── api_server.py               # API FastAPI unifiée (:8000 / Swagger /docs)
    ├── telegram_bot.py             # Bot Telegram 8 commandes + boutons HITL
    ├── security_guard.py           # Anti-injection prompt, anti-pilotage, RBAC, rate limit
    ├── partie4_config.py           # Versionnage prompts/modèles & mapping Telegram IDs
    ├── evaluate_150_scenarios.py   # Benchmark 150 scénarios (latence, sécurité, RAM)
    ├── tests/                      # Suite pytest sécurité & intégration (13 tests)
    └── reports/                    # RAPPORT_EVALUATION_150.md & JSON
```

---

## 🚀 Démarrage Rapide

### 1. Installation
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Lancer l'interface unifiée Streamlit (Partie 1 + Partie 2)
```powershell
cd "Partie 1"
python -m streamlit run app.py
```
Accès navigateur : **`http://localhost:8501`**

### 3. Exécuter la validation automatisée de bout en bout (LangGraph + MCP)
```powershell
cd "Partie 2"
python demo_e2e.py
```

### 4. Exécuter l'Agent LangChain en ligne de commande (RAG)
```powershell
cd "Partie 1"
python agentic_rag.py --query "Quels sont les couples de serrage pour la culasse et le flasque ?"
```

---

## 🐳 Déploiement avec Docker Compose (Optionnel)

```powershell
docker compose up --build
```
L'interface est accessible sur **`http://localhost:8501`** avec la base PostgreSQL PGVector initialisée.

---

## 📸 Aperçu de l'Interface (Captures d'écran)

### 1. Tableau de bord unifié (MAINTiDOC Enterprise)
![Tableau de bord unifié MAINTiDOC Enterprise](docs/screenshots/00_dashboard_unifie.jpg)

### 2. Assistant RAG Multimodal & Trace Agentique LangChain
![Assistant RAG Multimodal & Agent LangChain](docs/screenshots/01_assistant_rag_agent.jpg)

### 3. Orchestration LangGraph, Pipeline & Diagnostic MCP
![Orchestration LangGraph & Diagnostic MCP](docs/screenshots/02_workflow_langgraph_mcp.jpg)

### 4. Validation Humaine Explicite (HITL), Hash SHA-256 & Approbation
![Validation Humaine HITL & Sécurité Cryptographique](docs/screenshots/03_validation_humaine_hitl.jpg)

### 5. Bot Telegram — Q&A RAG Sourcé & Analyse Visuelle Multimodale (Partie 4)
<table>
  <tr>
    <td align="center"><b>Q&amp;A Documentaire (Reranker v1 + Ollama)</b></td>
    <td align="center"><b>Analyse Photo Multimodale (CLIP + Citations)</b></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/04_telegram_rag_qa.jpg" alt="Bot Telegram — Question documentaire RAG sourcée" width="320" /></td>
    <td align="center"><img src="docs/screenshots/05_telegram_multimodal_vlm.jpg" alt="Bot Telegram — Analyse visuelle multimodale Transformer" width="320" /></td>
  </tr>
</table>
