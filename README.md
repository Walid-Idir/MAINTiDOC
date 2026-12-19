# MAINTiDOC — Intelligence Documentaire & Maintenance Industrielle

Plateforme **100 % open source et locale** combinant :
1. **RAG multimodal** (extraction PDF, texte, tableaux Markdown, vision **CLIP 512D**, **BGE 384D**, **PostgreSQL PGVector** et **Qwen 2.5** via Ollama).
2. **Orchestration agentique LangGraph & MCP** (consultation d'outils GMAO, génération de brouillons de tickets, **approbation humaine explicite HITL**, **RBAC**, signature `HMAC-SHA256` et **idempotence**).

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

---

## 🏗️ Architecture Détaillée par Partie

### 📐 Architecture — Partie 1 : RAG Multimodal & Agent LangChain

```mermaid
flowchart TD
    PDF["📄 Documents PDF<br/>(Manuels & Articles)"] --> EXT["PyMuPDF Extractor<br/>(extractor.py)"]
    PHOTO["📷 Photo uploadée<br/>dans le chat"] --> CLIP_Q["CLIP ViT-B/32<br/>(512D Image-to-Image)"]

    EXT --> TXT["Texte & Tableaux MD"]
    EXT --> IMG["Figures PNG"]

    TXT --> BGE["BAAI/bge-small-en-v1.5<br/>(384D)"]
    IMG --> CLIP["CLIP ViT-B/32<br/>(512D + Zero-Shot)"]

    BGE --> PGV[("PostgreSQL 16 + PGVector<br/>data_document_embeddings (384D)")]
    CLIP --> PGC[("PostgreSQL 16 + PGVector<br/>image_clip_embeddings (512D)")]
    CLIP_Q --> PGC

    Q["💬 Question Utilisateur"] --> MODE{"Mode choisi"}
    MODE -->|"RAG Direct"| LLAMA["LlamaIndex Retriever<br/>(rag_pipeline.py)"]
    MODE -->|"Agent ReAct"| AGENT["Agent LangChain<br/>(agentic_rag.py)"]

    LLAMA --> PGV
    AGENT -->|"search_text_and_tables"| PGV
    AGENT -->|"search_visual_clip"| PGC
    AGENT -->|"inspect_documents_in_db"| PGV

    PGV --> LLM["Ollama — qwen2.5:1.5b"]
    PGC --> LLM
    LLM --> UI["🖥️ Interface Streamlit Unifiée<br/>(Partie 1/app.py :8501)"]
```

### 📐 Architecture — Partie 2 : Orchestration Agentique LangGraph & MCP

```mermaid
flowchart TD
    OP["👤 Opérateur (RBAC)<br/>supervisor | technician | viewer"] --> UI2["Onglet Tickets & GMAO (MCP)<br/>(ui_etape3.py)"]
    UI2 -->|"invoke()"| N1["parse_request<br/>Équipement & intention"]

    N1 --> N2["consult_mcp_tools<br/>(mcp_client.py)"]
    N2 -->|"JSON-RPC stdio"| SRV["Serveur MCP GMAO<br/>(mcp_maintenance_server.py)"]
    SRV -->|"get_equipment_history / get_open_tickets"| DB[("SQLite GMAO<br/>maintenance_cmms.db")]

    N2 --> N3["analyze_and_draft<br/>Qwen 2.5 / Règles + SHA-256"]
    N3 -->|"consultation seule"| N7["finalize_response"]
    N3 -->|"brouillon proposé"| N4["⏸️ human_approval_gate<br/>LangGraph interrupt()"]

    N4 -->|"Command(resume: Rejeté)"| N6["handle_rejection<br/>(0 ticket créé)"]
    N4 -->|"Command(resume: Approuvé + Token HMAC)"| N5["execute_create_ticket"]

    N5 -->|"create_ticket(eq, title, desc, token)"| SRV
    SRV --> SEC{"Contrôles sécurité.py<br/>HMAC • TTL • RBAC • SHA-256 • Idempotence"}
    SEC -->|"Valide & Unique"| DB
    SEC -->|"Refusé / Doublon"| AUDIT[("security_audit_log")]
    DB --> AUDIT

    N5 --> N7
    N6 --> N7
    N7 --> UI2
```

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

### 1. Tableau de bord & Assistant Multimodal
![Dashboard MAINTiDOC Enterprise](docs/screenshots/01_dashboard_accueil.jpg)

### 2. Orchestration Agentique LangChain (ReAct & Trace PGVector)
![Agent LangChain & Trace PGVector](docs/screenshots/02_agent_langchain_rag.jpg)

### 3. Upload de Photo dans le Chat & Identification CLIP (Image-to-Image)
![Upload Photo dans le Chat & CLIP](docs/screenshots/03_chat_upload_photo_clip.jpg)

### 4. Recherche Visuelle CLIP (Text-to-Image)
![Recherche Visuelle CLIP Text-to-Image](docs/screenshots/04_recherche_visuelle_clip.jpg)

### 5. Galerie des Figures & Tableaux Structurés Markdown
![Galerie des Tableaux Structurés Markdown](docs/screenshots/05_galerie_tableaux_markdown.jpg)
