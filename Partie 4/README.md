# PROJET MAINTiDOC — Partie 4 : Backend FastAPI, Bot Telegram, Sécurité & Déploiement

Intégration finale de la solution **MAINTiDOC Enterprise** (`L4.1` à `L4.7`) :
- **API FastAPI unifiée** (`api_server.py`) reliant RAG Multimodal + Reranker v1.0.0 (`Partie 3`) et LangGraph + Serveur MCP GMAO (`Partie 2`)
- **Bot Telegram** (`telegram_bot.py`) avec les 8 commandes métier et boutons d'approbation humaine
- **Sécurité transverse** (`security_guard.py`) : identités Telegram → RBAC, anti-injection de prompt, interdiction de pilotage machine, rate limiting
- **Déploiement reproductible** (`Dockerfile`, `docker-compose.yml`, `.env.example`)
- **Tests automatisés (`pytest`) & Benchmark 150 scénarios** (`reports/RAPPORT_EVALUATION_150.md`)

---

## 🎯 Livrables Réalisés (`L4.1` à `L4.7`)

| Référence | Livrable attendu | Fichier(s) | Statut |
| :--- | :--- | :--- | :---: |
| **L4.1** | Bot Telegram opérationnel | `telegram_bot.py` (`python-telegram-bot` v22 + boutons inline HITL) | ✅ |
| **L4.2** | Backend intégré & identités | `api_server.py`, `security_guard.py`, `partie4_config.py` | ✅ |
| **L4.3** | Docker Compose & installation | `../docker-compose.yml`, `../Dockerfile`, `../.env.example`, `../requirements.txt` | ✅ |
| **L4.4** | Tests automatisés & sécurité | `tests/test_security_and_integration.py` (`pytest`) | ✅ |
| **L4.5** | Rapport évaluation 150 scénarios | `evaluate_150_scenarios.py`, `reports/RAPPORT_EVALUATION_150.md` | ✅ |
| **L4.6 / L4.7** | Documentation & soutenance | `README.md`, `../README.md` | ✅ |

---

## 🤖 Commandes du Bot Telegram

| Commande | Action FastAPI appelée | Contrôle RBAC |
| :--- | :--- | :--- |
| `/start` | `GET /me` — vérifie l'identité Telegram liée | Tout compte lié |
| `/ask <question>` | `POST /ask` — RAG + Reranker adapté + anti-injection | Tout compte lié |
| `/analyze` *(ou photo)* | `POST /analyze` — VLM/CLIP + citations ou clarification | Tout compte lié |
| `/history <ID>` | `GET /equipment/{id}/history` (via MCP) | Tout compte lié |
| `/tickets <ID>` | `GET /equipment/{id}/tickets` (via MCP) | Tout compte lié |
| `/create_ticket <ID> <desc>` | `POST /tickets/draft` — brouillon + pause LangGraph `interrupt()` | Tout compte lié |
| `/approve` *(ou bouton ✅)* | `POST /tickets/approve` — signature HMAC + création MCP idempotente | **`supervisor` / `technician` uniquement** |
| `/cancel` *(ou bouton ❌)* | `POST /tickets/cancel` — annulation propre (0 ticket créé) | Tout compte lié |

---

## 🚀 Guide d'Exécution Local

### 1. Lancer le Backend FastAPI (`http://localhost:8000/docs`)
```powershell
cd "C:\Users\user\PROJET MAINTiDOC\Partie 4"
& "..\venv\Scripts\python.exe" -m uvicorn api_server:app --host 127.0.0.1 --port 8000
```

### 2. Configurer et lancer le Bot Telegram
1. Ouvrez Telegram, parlez à **`@BotFather`** → `/newbot` → récupérez votre `TELEGRAM_BOT_TOKEN`.
2. Récupérez votre identifiant numérique Telegram (via **`@userinfobot`**).
3. Lancez le bot :
```powershell
$env:TELEGRAM_BOT_TOKEN="VOTRE_TOKEN_BOTFATHER"
$env:TELEGRAM_ADMIN_ID="VOTRE_ID_TELEGRAM"
cd "C:\Users\user\PROJET MAINTiDOC\Partie 4"
& "..\venv\Scripts\python.exe" telegram_bot.py
```

### 3. Exécuter les tests automatisés & le benchmark 150 scénarios
```powershell
cd "C:\Users\user\PROJET MAINTiDOC\Partie 4"
& "..\venv\Scripts\python.exe" -m pytest -v tests/test_security_and_integration.py
& "..\venv\Scripts\python.exe" evaluate_150_scenarios.py
```

### 4. Déploiement Docker Compose
```powershell
cp .env.example .env
# Sans bot Telegram :
docker compose up --build
# Avec bot Telegram (après avoir renseigné TELEGRAM_BOT_TOKEN dans .env) :
docker compose --profile bot up --build
```

---

## 📸 Aperçu du Bot Telegram

<table>
  <tr>
    <td align="center"><b>Q&amp;A Documentaire (Reranker v1 + Ollama)</b></td>
    <td align="center"><b>Analyse Photo Multimodale (CLIP + Citations)</b></td>
  </tr>
  <tr>
    <td align="center"><img src="../docs/screenshots/04_telegram_rag_qa.jpg" alt="Bot Telegram — Question documentaire RAG sourcée" width="320" /></td>
    <td align="center"><img src="../docs/screenshots/05_telegram_multimodal_vlm.jpg" alt="Bot Telegram — Analyse visuelle multimodale Transformer" width="320" /></td>
  </tr>
</table>
