# Workflow LangGraph & Protocole MCP — Étape 3 (Livrable L3.1)

## 1. Objectif du Workflow

Le workflow `workflow_langgraph.py` orchestre les consultations d'outils MCP et la préparation de tickets de maintenance dans un graphe d'états **strictement contrôlé**, garantissant qu'**aucune action d'écriture (`create_ticket`) n'est exécutée sans approbation humaine explicite**.

---

## 2. Graphe d'États et de Transitions (LangGraph)

```mermaid
flowchart TD
    START([START]) --> parse_request["parse_request<br/>Extraction equipment_id & intention"]
    parse_request --> consult_mcp_tools["consult_mcp_tools<br/>MCP: get_equipment_history & get_open_tickets"]
    consult_mcp_tools --> analyze_and_draft["analyze_and_draft<br/>Diagnostic + Brouillon de ticket + SHA-256"]

    analyze_and_draft -->|"intent == consult_only"| finalize_response["finalize_response<br/>Synthèse finale & audit trail"]
    analyze_and_draft -->|"brouillon proposé"| human_approval_gate["human_approval_gate<br/>⏸️ LangGraph interrupt() (HITL)"]

    human_approval_gate -->|"Command(resume: approved=True + approval_token)"| execute_create_ticket["execute_create_ticket<br/>MCP: create_ticket(eq, title, desc, token)"]
    human_approval_gate -->|"Command(resume: approved=False)"| handle_rejection["handle_rejection<br/>Annulation tracée (0 ticket créé)"]

    execute_create_ticket --> finalize_response
    handle_rejection --> finalize_response
    finalize_response --> END([END])
```

---

## 3. Description de l'État (`MaintenanceWorkflowState`)

| Champ | Type | Rôle |
| :--- | :--- | :--- |
| `user_query` | `str` | Demande en langage naturel de l'opérateur |
| `user_id` / `user_role` | `str` | Identité et rôle RBAC (`supervisor`, `technician`, `viewer`) |
| `equipment_id` | `str` | Identifiant de l'équipement cible (`COMP-01`, `PUMP-02`, `MOT-03`) |
| `intent` | `Literal` | `"create_ticket"` ou `"consult_only"` |
| `equipment_info` | `dict` | Fiche équipement retournée par le serveur MCP |
| `equipment_history` | `list[dict]` | Historique des interventions retourné par `get_equipment_history` |
| `open_tickets` | `list[dict]` | Tickets en cours retournés par `get_open_tickets` |
| `diagnosis` | `str` | Analyse technique contextualisée |
| `ticket_draft` | `TicketDraft \| None` | Brouillon structuré (`title`, `description`, `priority`, `content_hash`, `idempotency_key`) |
| `approval_decision` | `dict \| None` | Décision humaine injectée via `Command(resume=...)` |
| `ticket_result` | `dict \| None` | Réponse du serveur MCP (`CREATED`, `DUPLICATE_PREVENTED`, `UNAUTHORIZED` ou `REJECTED_BY_HUMAN`) |
| `final_response` | `str` | Réponse finale présentée à l'utilisateur |
| `audit_trail` | `list[dict]` | Journal chronologique de toutes les transitions du graphe |

---

## 4. Contrat des Outils MCP (`mcp_maintenance_server.py`)

| Outil MCP | Paramètres | Type | Contrôles côté serveur |
| :--- | :--- | :--- | :--- |
| `get_equipment_history` | `equipment_id: str` | Lecture | Vérification d'existence + journalisation audit |
| `get_open_tickets` | `equipment_id: str` | Lecture | Filtrage `OPEN` / `IN_PROGRESS` + journalisation audit |
| `create_ticket` | `equipment_id`, `title`, `description`, `approval_token` | **Écriture** | **HMAC-SHA256 + Expiration + RBAC + Liaison contenu exact SHA-256 + Idempotence UNIQUE** |
| `list_equipments` | *(aucun)* | Lecture | Liste des équipements suivis en GMAO |

---

## 5. Modèle de Sécurité & Idempotence (`security.py`)

1. **Interruption explicite (HITL) :** Le nœud `human_approval_gate` appelle `langgraph.types.interrupt(...)` avec un `MemorySaver` checkpointer. L'exécution est gelée avant tout appel à `create_ticket`.
2. **Liaison au contenu exact et à l'utilisateur :** Lors de la validation, `issue_approval_token(...)` génère un token signé `HMAC-SHA256` scellant :
   - `user_id` & `role` (identité de l'approbateur),
   - `content_hash = SHA-256(equipment_id | title | description)` (forme canonique),
   - `token_id` unique et date d'expiration `exp`.
3. **Contrôles côté serveur MCP :** Avant toute insertion SQLite, le serveur recalcule l'empreinte du contenu reçu et vérifie :
   - Signature HMAC (`INVALID_SIGNATURE` si forgé),
   - Expiration (`TOKEN_EXPIRED`),
   - Rôle RBAC (`FORBIDDEN_ROLE` pour `viewer` ; seuls `supervisor` et `technician` sont autorisés),
   - Correspondance exacte du contenu (`CONTENT_MISMATCH` si le titre ou la description a été modifié après approbation).
4. **Idempotence anti-doublons :** La table `tickets` impose une contrainte `UNIQUE` sur `idempotency_key = IDEM-<EQUIPMENT_ID>-<SHA256[:16]>`. En cas de double soumission ou de retry, le serveur renvoie le ticket existant avec `idempotent_replay: true` et `status: "DUPLICATE_PREVENTED"`.
