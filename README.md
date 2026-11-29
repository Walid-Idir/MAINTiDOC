# MAINTiDOC - Intelligence Documentaire & Maintenance Industrielle

Projet d'extraction multimodale, indexation vectorielle et Question-Réponse (RAG) avec orchestration agentique LangChain, 100% open source et local.

---

## 🎯 Livrables Attendus - Partie 1 : Socle Documentaire et RAG Textuel

- **Code source documenté** : Extraction, indexation, recherche multimodale, génération et orchestration agentique.
- **Base PGVector alimentée** : Stockage PostgreSQL 16 des embeddings denses (BGE 384D) et visuels (CLIP 512D) avec métadonnées associées.
- **Interface Streamlit fonctionnelle** : Application web interactive (`app.py`) avec upload PDF, bascule de mode (Agent LangChain vs RAG Direct), vision CLIP et monitoring.
- **Note technique détaillée** : [`Partie 1/NOTE_TECHNIQUE.md`](Partie%201/NOTE_TECHNIQUE.md) décrivant les modèles choisis (BGE, CLIP, Qwen 2.5), les outils, les limites et 4 cas concrets de test validés.

---

## 🏗️ Architecture du Projet

```
MAINTiDOC/
│
├── docker-compose.yml          # Déploiement multi-conteneurs (Postgres PGVector + Streamlit)
├── Dockerfile                  # Conteneurisation de l'application Streamlit
├── .dockerignore               # Optimisation du build Docker
├── requirements.txt            # Dépendances Python du projet
├── README.md                   # Présentation du dépôt
│
└── Partie 1/                   # 🚀 Partie 1 : Socle Documentaire & RAG Textuel
    ├── app.py                  # Interface Web Streamlit (Pro UI)
    ├── agentic_rag.py          # 🤖 Orchestrateur Agentique LangChain (ReAct & Outils)
    ├── rag_pipeline.py         # Pipeline RAG Direct LlamaIndex + Qwen 2.5 (Ollama)
    ├── image_processor.py      # Modèle CLIP (512D), Zero-Shot & Descriptions enrichies
    ├── extractor.py            # Extracteur multimodal PyMuPDF (Texte, Tables MD, Images PNG)
    ├── indexer.py              # Indexeur vectoriel BGE (384D) dans PostgreSQL PGVector
    ├── search_engine.py        # Moteur de recherche sémantique multi-type
    ├── cli_search.py           # Interface en ligne de commande unifiée
    ├── main.py                 # Pipeline d'exécution automatisé de bout en bout
    ├── config.py               # Paramètres DB, modèles et chemins
    ├── schema_pgvector.sql     # Schémas DDL des tables PostgreSQL
    ├── NOTE_TECHNIQUE.md       # 📄 Note technique complète (Modèles, Limites, Cas de test)
    ├── README.md               # Guide d'utilisation détaillé de la Partie 1
    │
    ├── Attention is all you need.pdf                  # Document 1 (Article IA Transformer)
    ├── manuel_maintenance_compresseur_industriel.pdf  # Document 2 (Manuel technique industriel)
    └── extracted_assets/                              # Images PNG et tableaux Markdown extraits
```

---

## 🚀 Démarrage Rapide

### 1. Installation
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Démarrage de l'interface Streamlit
```powershell
cd "Partie 1"
python -m streamlit run app.py
```
Accès navigateur : **`http://localhost:8501`**

### 3. Exécution de l'Agent LangChain en ligne de commande
```powershell
python agentic_rag.py --query "Quels sont les couples de serrage pour la culasse et le flasque ?"
```

---

## 🐳 Déploiement avec Docker Compose (Optionnel)

Pour exécuter l'ensemble de la solution dans des conteneurs isolés et portables :

```powershell
# Lancement de la base PostgreSQL PGVector et de l'application Streamlit :
docker compose up --build
```
L'interface est accessible immédiatement sur **`http://localhost:8501`** avec la base PGVector prête et initialisée.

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


