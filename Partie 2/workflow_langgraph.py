"""
Workflow d'Orchestration Agentique LangGraph + MCP avec Validation Humaine
— PROJET MAINTiDOC (Étape 3 / Livrables L3.1, L3.4 & L3.5)

Graphe d'états et transitions :
    START
      └─► parse_request
            └─► consult_mcp_tools (MCP: get_equipment_history + get_open_tickets)
                  └─► analyze_and_draft (diagnostic + brouillon de ticket + SHA-256)
                        ├── [intent == 'consult_only' ou pas de brouillon] ─► finalize_response ─► END
                        └── [brouillon proposé] ─► human_approval_gate (interrupt() HITL)
                                                      ├── [approved] ─► execute_create_ticket (MCP: create_ticket) ─► finalize_response ─► END
                                                      └── [rejected] ─► handle_rejection ─► finalize_response ─► END
"""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from etape3_config import CMMS_DB_PATH, OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
from mcp_client import MaintenanceMCPClient
from security import compute_content_hash, compute_idempotency_key


class TicketDraft(TypedDict):
    equipment_id: str
    title: str
    description: str
    priority: str
    content_hash: str
    idempotency_key: str
    similar_open_tickets: List[str]


class MaintenanceWorkflowState(TypedDict, total=False):
    user_query: str
    user_id: str
    user_role: str
    equipment_id: str
    intent: Literal["create_ticket", "consult_only"]
    equipment_info: Dict[str, Any]
    equipment_history: List[Dict[str, Any]]
    open_tickets: List[Dict[str, Any]]
    diagnosis: str
    ticket_draft: Optional[TicketDraft]
    approval_decision: Optional[Dict[str, Any]]
    ticket_result: Optional[Dict[str, Any]]
    final_response: str
    audit_trail: List[Dict[str, Any]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_equipment_id(query: str, explicit_equipment_id: Optional[str] = None) -> str:
    """Identifie l'équipement cible depuis la requête ou le paramètre explicite."""
    if explicit_equipment_id and explicit_equipment_id.strip():
        return explicit_equipment_id.strip().upper()

    match = re.search(r"\b(COMP-\d+|PUMP-\d+|MOT-\d+)\b", query.upper())
    if match:
        return match.group(1)

    low = query.lower()
    if any(k in low for k in ("compresseur", "vis", "huile", "culasse", "soupape", "sp-88", "fa-450")):
        return "COMP-01"
    if any(k in low for k in ("pompe", "hydraulique", "pression", "joint", "rexroth")):
        return "PUMP-02"
    if any(k in low for k in ("moteur", "roulement", "palier", "convoyeur", "vibrat", "siemens")):
        return "MOT-03"
    return "COMP-01"


def _detect_intent(query: str) -> Literal["create_ticket", "consult_only"]:
    """Détermine si la demande implique uniquement une consultation ou la préparation d'un ticket."""
    low = query.lower()
    consult_only_markers = (
        "uniquement l'historique",
        "juste l'historique",
        "seulement l'historique",
        "sans créer de ticket",
        "ne crée pas de ticket",
        "liste les tickets",
        "affiche l'historique",
    )
    if any(m in low for m in consult_only_markers):
        return "consult_only"
    return "create_ticket"


def _ollama_is_reachable() -> bool:
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags")
        with urllib.request.urlopen(req, timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def _try_llm_draft_enrichment(
    query: str,
    equipment: Dict[str, Any],
    history: List[Dict[str, Any]],
    open_tickets: List[Dict[str, Any]],
) -> Optional[Dict[str, str]]:
    """
    Tente d'enrichir le diagnostic et le brouillon de ticket via Ollama (`qwen2.5:1.5b`).
    Retourne None si Ollama n'est pas actif ou ne répond pas en JSON valide (fallback automatique).
    """
    if not _ollama_is_reachable():
        return None
    try:
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.1,
            timeout=min(OLLAMA_TIMEOUT, 20.0),
        )
        prompt = (
            "Tu es un ingénieur maintenance GMAO. Analyse les données ci-dessous et réponds "
            "UNIQUEMENT avec un objet JSON valide contenant exactement les clés : "
            '{"diagnosis": "...", "title": "...", "description": "...", "priority": "HIGH|MEDIUM"}.\n'
            f"Demande opérateur : {query}\n"
            f"Équipement : {json.dumps(equipment, ensure_ascii=False)}\n"
            f"Historique récent : {json.dumps(history[:3], ensure_ascii=False)}\n"
            f"Tickets ouverts : {json.dumps(open_tickets, ensure_ascii=False)}\n"
            "Réponds en français, de manière concise et factuelle."
        )
        resp = llm.invoke(prompt)
        raw = str(getattr(resp, "content", resp)).strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1:
            return None
        parsed = json.loads(raw[start : end + 1])
        if all(k in parsed and isinstance(parsed[k], str) and parsed[k].strip() for k in ("diagnosis", "title", "description")):
            prio = str(parsed.get("priority", "HIGH")).upper()
            parsed["priority"] = prio if prio in {"LOW", "MEDIUM", "HIGH"} else "HIGH"
            return parsed
    except Exception:
        return None
    return None


def _build_deterministic_draft(
    query: str,
    equipment_id: str,
    equipment: Dict[str, Any],
    history: List[Dict[str, Any]],
    open_tickets: List[Dict[str, Any]],
) -> Dict[str, str]:
    """Générateur structuré déterministe garantissant un brouillon exploitable même hors-ligne."""
    eq_name = equipment.get("name", equipment_id)
    hours = equipment.get("operating_hours", "N/A")
    status = equipment.get("status", "UNKNOWN")
    last_event = history[0] if history else {}
    last_summary = last_event.get("summary", "Aucun historique enregistré.")
    last_date = last_event.get("intervention_date", "N/A")

    low = query.lower()
    if "vidange" in low or "huile" in low or "culasse" in low or equipment_id == "COMP-01":
        title = f"Intervention maintenance {equipment_id} — Vidange huile ISO VG 46 & contrôle culasse"
        priority = "HIGH"
        action_detail = (
            "Effectuer la vidange complète (huile ISO VG 46 Synthétique 25 L), "
            "remplacer le séparateur coalescent SP-88 et contrôler l'étanchéité/serrage de la culasse HP (210 N·m)."
        )
    elif "roulement" in low or "palier" in low or "bruit" in low or equipment_id == "MOT-03":
        title = f"Diagnostic et maintenance palier avant — {equipment_id}"
        priority = "HIGH"
        action_detail = (
            "Contrôler la température du palier avant, effectuer une analyse vibratoire, "
            "vérifier l'état des roulements et procéder au regraissage (Graisse Polyurée SKF LGHP 2, 15 g)."
        )
    else:
        title = f"Inspection corrective et maintenance — {equipment_id}"
        priority = "MEDIUM"
        action_detail = (
            f"Réaliser un diagnostic terrain suite à la demande opérateur : « {query.strip()} » "
            "et vérifier les organes critiques selon le plan préventif."
        )

    diagnosis = (
        f"Équipement **{equipment_id} ({eq_name})** en statut `{status}` ({hours} h de fonctionnement). "
        f"Dernière intervention enregistrée le **{last_date}** : {last_summary} "
        f"Nombre de tickets actuellement ouverts sur cet équipement : **{len(open_tickets)}**."
    )
    description = (
        f"Demande initiale : {query.strip()}\n"
        f"Contexte GMAO : {eq_name} — {hours} h — Statut {status}.\n"
        f"Dernier relevé ({last_date}) : {last_summary}\n"
        f"Actions recommandées : {action_detail}"
    )
    return {
        "diagnosis": diagnosis,
        "title": title,
        "description": description,
        "priority": priority,
    }


def build_maintenance_workflow(
    checkpointer: Optional[MemorySaver] = None,
    db_path: Optional[Path | str] = None,
    use_llm: bool = True,
):
    """
    Construit et compile le graphe d'états LangGraph avec checkpointer
    pour supporter l'interruption humaine (`interrupt()`) et la reprise (`Command(resume=...)`).
    """
    mcp_client = MaintenanceMCPClient(db_path=db_path or CMMS_DB_PATH)
    memory = checkpointer if checkpointer is not None else MemorySaver()

    def parse_request(state: MaintenanceWorkflowState) -> MaintenanceWorkflowState:
        query = state.get("user_query", "")
        eq_id = _extract_equipment_id(query, state.get("equipment_id"))
        intent = state.get("intent") or _detect_intent(query)
        audit = list(state.get("audit_trail", []))
        audit.append(
            {
                "timestamp": _utc_now(),
                "node": "parse_request",
                "summary": f"Équipement détecté : {eq_id} | Intention : {intent}",
            }
        )
        return {
            "equipment_id": eq_id,
            "intent": intent,
            "audit_trail": audit,
        }

    def consult_mcp_tools(state: MaintenanceWorkflowState) -> MaintenanceWorkflowState:
        eq_id = state["equipment_id"]
        hist_resp = mcp_client.get_equipment_history(eq_id)
        open_resp = mcp_client.get_open_tickets(eq_id)

        equipment_info = hist_resp.get("equipment", {"equipment_id": eq_id, "name": eq_id})
        history = hist_resp.get("history", [])
        open_tickets = open_resp.get("open_tickets", [])

        audit = list(state.get("audit_trail", []))
        audit.append(
            {
                "timestamp": _utc_now(),
                "node": "consult_mcp_tools",
                "summary": (
                    f"MCP get_equipment_history({eq_id}) -> {len(history)} entrée(s) ; "
                    f"MCP get_open_tickets({eq_id}) -> {len(open_tickets)} ticket(s) ouvert(s)"
                ),
            }
        )
        return {
            "equipment_info": equipment_info,
            "equipment_history": history,
            "open_tickets": open_tickets,
            "audit_trail": audit,
        }

    def analyze_and_draft(state: MaintenanceWorkflowState) -> MaintenanceWorkflowState:
        eq_id = state["equipment_id"]
        equipment = state.get("equipment_info", {})
        history = state.get("equipment_history", [])
        open_tickets = state.get("open_tickets", [])
        query = state.get("user_query", "")
        intent = state.get("intent", "create_ticket")

        llm_result = _try_llm_draft_enrichment(query, equipment, history, open_tickets) if use_llm else None
        draft_data = llm_result or _build_deterministic_draft(query, eq_id, equipment, history, open_tickets)

        audit = list(state.get("audit_trail", []))
        if intent == "consult_only":
            audit.append(
                {
                    "timestamp": _utc_now(),
                    "node": "analyze_and_draft",
                    "summary": "Mode consultation seule : aucun brouillon de ticket généré.",
                }
            )
            return {
                "diagnosis": draft_data["diagnosis"],
                "ticket_draft": None,
                "audit_trail": audit,
            }

        title = draft_data["title"]
        description = draft_data["description"]
        content_hash = compute_content_hash(eq_id, title, description)
        idem_key = compute_idempotency_key(eq_id, title, description)
        similar_ids = [t["ticket_id"] for t in open_tickets]

        ticket_draft: TicketDraft = {
            "equipment_id": eq_id,
            "title": title,
            "description": description,
            "priority": draft_data["priority"],
            "content_hash": content_hash,
            "idempotency_key": idem_key,
            "similar_open_tickets": similar_ids,
        }

        source_mode = "Ollama LLM" if llm_result else "Règles GMAO structurées"
        audit.append(
            {
                "timestamp": _utc_now(),
                "node": "analyze_and_draft",
                "summary": (
                    f"Brouillon généré ({source_mode}) pour {eq_id} | "
                    f"SHA-256={content_hash[:12]}... | Clé idempotence={idem_key}"
                ),
            }
        )
        return {
            "diagnosis": draft_data["diagnosis"],
            "ticket_draft": ticket_draft,
            "audit_trail": audit,
        }

    def route_after_draft(state: MaintenanceWorkflowState) -> Literal["human_approval_gate", "finalize_response"]:
        if state.get("ticket_draft") is not None and state.get("intent") == "create_ticket":
            return "human_approval_gate"
        return "finalize_response"

    def human_approval_gate(state: MaintenanceWorkflowState) -> MaintenanceWorkflowState:
        """
        Point d'interruption HITL (Human-in-the-Loop) :
        suspend l'exécution du graphe via `interrupt(...)` et attend une approbation
        explicite contenant `approved`, `approved_by`, `approval_token` (et éventuellement
        des champs édités dont le `approval_token` doit correspondre exactement).
        """
        draft = state["ticket_draft"]
        decision = interrupt(
            {
                "type": "HUMAN_APPROVAL_REQUIRED",
                "message": "Validation humaine requise avant toute création de ticket dans la GMAO.",
                "equipment_id": state["equipment_id"],
                "diagnosis": state.get("diagnosis", ""),
                "open_tickets_count": len(state.get("open_tickets", [])),
                "ticket_draft": draft,
            }
        )

        # Permet éventuellement à l'opérateur d'ajuster titre/description AVANT émission du token
        updated_draft = dict(draft)
        if isinstance(decision, dict):
            if decision.get("title"):
                updated_draft["title"] = decision["title"]
            if decision.get("description"):
                updated_draft["description"] = decision["description"]
            updated_draft["content_hash"] = compute_content_hash(
                updated_draft["equipment_id"],
                updated_draft["title"],
                updated_draft["description"],
            )
            updated_draft["idempotency_key"] = compute_idempotency_key(
                updated_draft["equipment_id"],
                updated_draft["title"],
                updated_draft["description"],
            )

        approved = bool(decision.get("approved")) if isinstance(decision, dict) else False
        approver = decision.get("approved_by", state.get("user_id", "unknown")) if isinstance(decision, dict) else "unknown"

        audit = list(state.get("audit_trail", []))
        audit.append(
            {
                "timestamp": _utc_now(),
                "node": "human_approval_gate",
                "summary": (
                    f"Décision humaine reçue de '{approver}' : "
                    f"{'APPROUVÉ' if approved else 'REJETÉ'}"
                ),
            }
        )
        return {
            "ticket_draft": updated_draft,
            "approval_decision": decision if isinstance(decision, dict) else {"approved": False},
            "audit_trail": audit,
        }

    def route_after_approval(state: MaintenanceWorkflowState) -> Literal["execute_create_ticket", "handle_rejection"]:
        decision = state.get("approval_decision") or {}
        if decision.get("approved"):
            return "execute_create_ticket"
        return "handle_rejection"

    def execute_create_ticket(state: MaintenanceWorkflowState) -> MaintenanceWorkflowState:
        draft = state["ticket_draft"]
        decision = state.get("approval_decision") or {}
        approval_token = str(decision.get("approval_token", ""))

        mcp_resp = mcp_client.create_ticket(
            equipment_id=draft["equipment_id"],
            title=draft["title"],
            description=draft["description"],
            approval_token=approval_token,
        )

        audit = list(state.get("audit_trail", []))
        audit.append(
            {
                "timestamp": _utc_now(),
                "node": "execute_create_ticket",
                "summary": (
                    f"MCP create_ticket -> status={mcp_resp.get('status')} | "
                    f"{mcp_resp.get('message', '')}"
                ),
            }
        )
        return {
            "ticket_result": mcp_resp,
            "audit_trail": audit,
        }

    def handle_rejection(state: MaintenanceWorkflowState) -> MaintenanceWorkflowState:
        decision = state.get("approval_decision") or {}
        reason = decision.get("reason", "Rejet manuel par l'opérateur.")
        approver = decision.get("approved_by", state.get("user_id", "opérateur"))
        audit = list(state.get("audit_trail", []))
        audit.append(
            {
                "timestamp": _utc_now(),
                "node": "handle_rejection",
                "summary": f"Création annulée par {approver} ({reason}). Aucun appel MCP create_ticket.",
            }
        )
        return {
            "ticket_result": {
                "created": False,
                "status": "REJECTED_BY_HUMAN",
                "message": f"Brouillon rejeté par {approver} : {reason}",
            },
            "audit_trail": audit,
        }

    def finalize_response(state: MaintenanceWorkflowState) -> MaintenanceWorkflowState:
        diagnosis = state.get("diagnosis", "")
        result = state.get("ticket_result")
        if result is None:
            final_text = f"### Diagnostic & Consultation GMAO\n\n{diagnosis}\n\nAucun ticket n'a été proposé pour cette consultation."
        elif result.get("created"):
            t = result.get("ticket", {})
            final_text = (
                f"### ✅ Ticket créé avec succès (`{t.get('ticket_id')}`)\n\n"
                f"{diagnosis}\n\n"
                f"- **Équipement :** `{t.get('equipment_id')}`\n"
                f"- **Titre :** {t.get('title')}\n"
                f"- **Approuvé par :** `{t.get('created_by')}` (`{t.get('approved_by_role')}`)\n"
                f"- **Clé d'idempotence :** `{t.get('idempotency_key')}`"
            )
        elif result.get("idempotent_replay"):
            t = result.get("ticket", {})
            final_text = (
                f"### ♻️ Doublon évité par idempotence (`{t.get('ticket_id')}`)\n\n"
                f"{result.get('message')}\n\n"
                f"- **Clé d'idempotence :** `{t.get('idempotency_key')}`"
            )
        elif result.get("status") == "REJECTED_BY_HUMAN":
            final_text = f"### ❌ Création annulée\n\n{result.get('message')}\n\nAucun ticket n'a été créé dans la GMAO."
        else:
            final_text = (
                f"### 🛡️ Création bloquée côté serveur MCP (`{result.get('error_code', 'DENIED')}`)\n\n"
                f"{result.get('message')}"
            )

        audit = list(state.get("audit_trail", []))
        audit.append(
            {
                "timestamp": _utc_now(),
                "node": "finalize_response",
                "summary": "Workflow terminé proprement.",
            }
        )
        return {"final_response": final_text, "audit_trail": audit}

    builder = StateGraph(MaintenanceWorkflowState)
    builder.add_node("parse_request", parse_request)
    builder.add_node("consult_mcp_tools", consult_mcp_tools)
    builder.add_node("analyze_and_draft", analyze_and_draft)
    builder.add_node("human_approval_gate", human_approval_gate)
    builder.add_node("execute_create_ticket", execute_create_ticket)
    builder.add_node("handle_rejection", handle_rejection)
    builder.add_node("finalize_response", finalize_response)

    builder.add_edge(START, "parse_request")
    builder.add_edge("parse_request", "consult_mcp_tools")
    builder.add_edge("consult_mcp_tools", "analyze_and_draft")
    builder.add_conditional_edges(
        "analyze_and_draft",
        route_after_draft,
        {
            "human_approval_gate": "human_approval_gate",
            "finalize_response": "finalize_response",
        },
    )
    builder.add_conditional_edges(
        "human_approval_gate",
        route_after_approval,
        {
            "execute_create_ticket": "execute_create_ticket",
            "handle_rejection": "handle_rejection",
        },
    )
    builder.add_edge("execute_create_ticket", "finalize_response")
    builder.add_edge("handle_rejection", "finalize_response")
    builder.add_edge("finalize_response", END)

    return builder.compile(checkpointer=memory)


def get_workflow_mermaid(graph=None) -> str:
    """Retourne le diagramme Mermaid exact généré par LangGraph."""
    g = graph if graph is not None else build_maintenance_workflow(use_llm=False)
    return g.get_graph().draw_mermaid()
