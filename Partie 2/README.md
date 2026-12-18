# PROJET MAINTiDOC — Étape 3 : Orchestration Agentique LangGraph & MCP

Système d'orchestration agentique contrôlée combinant **LangGraph** (graphe d'états avec interruption humaine `interrupt()` / `Command(resume=...)`) et un **serveur MCP (Model Context Protocol)** simulant un service de maintenance (GMAO) avec contrôles d'autorisation côté serveur et idempotence.

---

## 🎯 Livrables Réalisés (Étape 3 — Semaine 4)

| Référence | Livrable attendu | Fichier(s) | Statut |
| :--- | :--- | :--- | :---: |
| **L3.1** | Workflow LangGraph documenté | `workflow_langgraph.py`, `WORKFLOW_LANGGRAPH.md` | ✅ |
| **L3.2** | Serveur MCP de démonstration | `mcp_maintenance_server.py`, `maintenance_db.py` | ✅ |
| **L3.3** | Client MCP intégré | `mcp_client.py` (`ClientSession` + `stdio_client`) | ✅ |
| **L3.4** | Génération de brouillons de tickets | `workflow_langgraph.py` (nœud `analyze_and_draft`) | ✅ |
| **L3.5** | Validation humaine et contrôles d'accès | `security.py` (HMAC-SHA256, SHA-256 contenu, RBAC, idempotence) + `interrupt()` | ✅ |
| **L3.6** | Démonstration de bout en bout | `demo_e2e.py` (7 tests automatisés) + `app_etape3.py` (UI Streamlit) | ✅ |

---

## 🏛️ Architecture Globale

L'architecture repose sur une **séparation stricte des responsabilités** entre l'orchestration agentique (LangGraph), l'accès aux outils métier (protocole MCP), et la validation humaine / sécurité côté serveur :

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  1. INTERFACE UTILISATEUR (app_etape3.py / demo_e2e.py)                 │
│     • Saisie opérateur, sélection identité RBAC, validation HITL        │
│     • Émission du token signé HMAC-SHA256 lors du clic "Approuver"      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ invoke() / Command(resume=...)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  2. ORCHESTRATEUR LANGGRAPH (workflow_langgraph.py + MemorySaver)       │
│     • parse_request          → Détecte l'équipement & l'intention       │
│     • consult_mcp_tools      → Appelle les outils MCP en lecture        │
│     • analyze_and_draft      → Diagnostic (Qwen 2.5 / règles) + SHA-256 │
│     • human_approval_gate    → ⏸️ interrupt() (bloque avant écriture)   │
│     • execute_create_ticket  → Appelle create_ticket avec token signé   │
│     • handle_rejection       → Annule proprement en cas de refus        │
│     • finalize_response      → Synthèse finale & journal d'audit        │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ JSON-RPC sur stdio
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  3. CLIENT & SERVEUR MCP (mcp_client.py ↔ mcp_maintenance_server.py)    │
│     • Lecture : list_equipments, get_equipment_history, get_open_tickets│
│     • Écriture protégée : create_ticket(eq, title, desc, approval_token)│
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Vérifications cryptographiques (security.py)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  4. SÉCURITÉ & GMAO SQLITE (security.py + maintenance_db.py)            │
│     • Vérifie signature HMAC-SHA256, expiration, rôle RBAC, SHA-256     │
│     • Empêche les doublons via clé d'idempotence UNIQUE                 │
│     • Persiste équipements, historique, tickets & security_audit_log    │
└─────────────────────────────────────────────────────────────────────────┘
```

### Flux d'Exécution du Graphe LangGraph

```mermaid
flowchart LR
    A([START]) --> B[parse_request]
    B --> C[consult_mcp_tools]
    C --> D[analyze_and_draft]
    D -->|consultation seule| H[finalize_response]
    D -->|brouillon créé| E["human_approval_gate (interrupt)"]
    E -->|Approuvé + Token| F[execute_create_ticket]
    E -->|Rejeté| G[handle_rejection]
    F --> H
    G --> H
    H --> I([END])
```

---

## 🏗️ Structure du Dossier `Partie 2/`

```text
Partie 2/
├── config.py                   # Configuration GMAO, RBAC, secrets HMAC & Ollama
├── security.py                 # Tokens signés HMAC-SHA256, hash contenu SHA-256, RBAC, idempotence
├── maintenance_db.py           # Base GMAO SQLite (équipements, historique, tickets, audit sécurité)
├── mcp_maintenance_server.py   # Serveur MCP (get_equipment_history, get_open_tickets, create_ticket)
├── mcp_client.py               # Client MCP stdio JSON-RPC (async + sync)
├── workflow_langgraph.py       # Graphe LangGraph avec interruption humaine HITL
├── demo_e2e.py                 # Démonstration et suite de validation E2E (7 scénarios)
├── app_etape3.py               # Interface Streamlit interactive (validation humaine & audit)
├── WORKFLOW_LANGGRAPH.md       # Documentation complète du graphe d'états et de la sécurité
└── data/                       # Base SQLite `maintenance_cmms.db` créée automatiquement
```

---

## 🚀 Exécution Rapide

### 1. Lancer la démonstration & vérification automatisée de bout en bout (`L3.6`)
```powershell
cd "C:\Users\user\PROJET MAINTiDOC\Partie 2"
& "..\venv\Scripts\python.exe" demo_e2e.py
```

### 2. Lancer l'interface Web interactive Streamlit (Validation Humaine & Audit)
```powershell
cd "C:\Users\user\PROJET MAINTiDOC\Partie 2"
& "..\venv\Scripts\python.exe" -m streamlit run app_etape3.py --server.port 8502
```
Accès navigateur : **`http://localhost:8502`**

### 3. Tester le serveur MCP en standalone (transport stdio)
```powershell
& "..\venv\Scripts\python.exe" mcp_maintenance_server.py
```

---

## ✅ Critère de Validation Vérifié

> *« L'assistant consulte l'historique, propose un ticket et ne crée celui-ci qu'après approbation explicite. »*

- Avant `Command(resume={"approved": True, ...})`, aucun appel à `create_ticket` n'est émis et le nombre de tickets en base reste strictement inchangé.
- Côté serveur MCP, toute tentative sans token valide, avec rôle non autorisé (`viewer`), avec contenu altéré (`CONTENT_MISMATCH`) ou en double (`DUPLICATE_PREVENTED`) est bloquée et tracée dans `security_audit_log`.
