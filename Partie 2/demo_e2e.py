"""
Démonstration et Validation Automatisée de Bout en Bout (E2E)
— PROJET MAINTiDOC (Étape 3 / Livrable L3.6)

Valide automatiquement tous les critères du cahier des charges :
  1. Découverte des outils MCP (get_equipment_history, get_open_tickets, create_ticket)
  2. Scénario nominal : consultation historique -> brouillon -> interruption humaine (0 ticket créé)
     -> approbation explicite -> reprise LangGraph -> ticket créé en GMAO
  3. Idempotence : prévention des doublons lors d'un double envoi du même contenu exact
  4. Intégrité du contenu : rejet serveur MCP (`CONTENT_MISMATCH`) si contenu altéré après approbation
  5. Contrôle d'accès RBAC : rejet serveur MCP (`FORBIDDEN_ROLE`) pour un utilisateur `viewer`
  6. Rejet humain explicite : annulation propre sans appel `create_ticket`
  7. Token forgé / absent : rejet serveur MCP (`INVALID_SIGNATURE`)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from etape3_config import CMMS_DB_PATH
from maintenance_db import MaintenanceDatabase
from mcp_client import MaintenanceMCPClient
from security import issue_approval_token
from workflow_langgraph import build_maintenance_workflow


def _banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def run_e2e_demo(db_path: Path, use_llm: bool = False) -> bool:
    db = MaintenanceDatabase(db_path=db_path)
    mcp_client = MaintenanceMCPClient(db_path=db_path)
    checkpointer = MemorySaver()
    graph = build_maintenance_workflow(checkpointer=checkpointer, db_path=db_path, use_llm=use_llm)

    # ------------------------------------------------------------------
    # Test 1 : Découverte des outils exposés par le serveur MCP
    # ------------------------------------------------------------------
    _banner("TEST 1 — Découverte dynamique des outils du Serveur MCP")
    tools = mcp_client.list_tools()
    tool_names = {t["name"] for t in tools}
    print("Outils MCP découverts :", sorted(tool_names))
    required_tools = {"get_equipment_history", "get_open_tickets", "create_ticket"}
    assert required_tools.issubset(tool_names), f"Outils manquants : {required_tools - tool_names}"
    print("[OK] Les 3 outils requis sont bien exposés par le serveur MCP.")

    # ------------------------------------------------------------------
    # Test 2 : Scénario nominal — Historique -> Brouillon -> Interruption -> Approbation -> Création
    # ------------------------------------------------------------------
    _banner("TEST 2 — Scénario nominal avec interruption humaine (HITL)")
    tickets_before = len(db.list_all_tickets())
    cfg_nominal = {"configurable": {"thread_id": "demo-thread-nominal"}}

    state_paused = graph.invoke(
        {
            "user_query": (
                "Le compresseur COMP-01 a dépassé 12 000 h avec un suintement sur la culasse HP. "
                "Vérifie l'historique et prépare un ticket de maintenance."
            ),
            "user_id": "walid.idir",
            "user_role": "supervisor",
        },
        config=cfg_nominal,
    )

    assert "__interrupt__" in state_paused, "Le workflow aurait dû s'interrompre pour approbation humaine !"
    interrupt_payload = state_paused["__interrupt__"][0].value
    draft = interrupt_payload["ticket_draft"]
    print(f"[PAUSE HITL] Workflow suspendu avant création.")
    print(f"  - Équipement   : {draft['equipment_id']}")
    print(f"  - Titre        : {draft['title']}")
    print(f"  - SHA-256      : {draft['content_hash'][:24]}...")
    print(f"  - Idempotence  : {draft['idempotency_key']}")

    # Critère de validation : AUCUN ticket créé avant approbation explicite
    tickets_during_pause = len(db.list_all_tickets())
    assert tickets_during_pause == tickets_before, "ERREUR : un ticket a été créé avant approbation humaine !"
    print(f"[OK] Aucun ticket créé pendant la pause ({tickets_during_pause} == {tickets_before}).")

    # Émission du token cryptographique lié à l'utilisateur ET au contenu exact
    token_nominal = issue_approval_token(
        user_id="walid.idir",
        role="supervisor",
        equipment_id=draft["equipment_id"],
        title=draft["title"],
        description=draft["description"],
    )

    state_done = graph.invoke(
        Command(
            resume={
                "approved": True,
                "approved_by": "walid.idir",
                "approval_token": token_nominal,
            }
        ),
        config=cfg_nominal,
    )

    res_nominal = state_done["ticket_result"]
    assert res_nominal.get("created") is True, f"Création attendue réussie : {res_nominal}"
    created_ticket_id = res_nominal["ticket"]["ticket_id"]
    assert len(db.list_all_tickets()) == tickets_before + 1
    print(f"[OK] Ticket créé après approbation explicite : {created_ticket_id}")

    # ------------------------------------------------------------------
    # Test 3 : Idempotence — Prévention des doublons sur contenu identique
    # ------------------------------------------------------------------
    _banner("TEST 3 — Prévention des doublons par idempotence")
    replay_token = issue_approval_token(
        user_id="walid.idir",
        role="supervisor",
        equipment_id=draft["equipment_id"],
        title=draft["title"],
        description=draft["description"],
    )
    res_replay = mcp_client.create_ticket(
        equipment_id=draft["equipment_id"],
        title=draft["title"],
        description=draft["description"],
        approval_token=replay_token,
    )
    assert res_replay.get("created") is False
    assert res_replay.get("idempotent_replay") is True
    assert res_replay.get("status") == "DUPLICATE_PREVENTED"
    assert res_replay["ticket"]["ticket_id"] == created_ticket_id
    assert len(db.list_all_tickets()) == tickets_before + 1
    print(f"[OK] Doublon bloqué par idempotence : retour du ticket existant {created_ticket_id}.")

    # ------------------------------------------------------------------
    # Test 4 : Altération du contenu après approbation (Tampering)
    # ------------------------------------------------------------------
    _banner("TEST 4 — Détection d'altération du contenu après approbation")
    res_tampered = mcp_client.create_ticket(
        equipment_id=draft["equipment_id"],
        title=draft["title"] + " [MODIFIÉ SANS APPROBATION]",
        description=draft["description"],
        approval_token=token_nominal,
    )
    assert res_tampered.get("created") is False
    assert res_tampered.get("error_code") == "CONTENT_MISMATCH"
    assert len(db.list_all_tickets()) == tickets_before + 1
    print(f"[OK] Altération détectée et bloquée côté serveur MCP : {res_tampered['error_code']}")

    # ------------------------------------------------------------------
    # Test 5 : Contrôle d'accès RBAC (rôle `viewer` refusé côté serveur)
    # ------------------------------------------------------------------
    _banner("TEST 5 — Contrôle d'accès RBAC côté serveur (utilisateur 'viewer')")
    cfg_rbac = {"configurable": {"thread_id": "demo-thread-rbac"}}
    paused_rbac = graph.invoke(
        {
            "user_query": "Bruit anormal sur le palier avant du moteur MOT-03, préparer un ticket.",
            "user_id": "invite.audit",
            "user_role": "viewer",
        },
        config=cfg_rbac,
    )
    draft_rbac = paused_rbac["__interrupt__"][0].value["ticket_draft"]
    token_viewer = issue_approval_token(
        user_id="invite.audit",
        role="viewer",
        equipment_id=draft_rbac["equipment_id"],
        title=draft_rbac["title"],
        description=draft_rbac["description"],
    )
    done_rbac = graph.invoke(
        Command(
            resume={
                "approved": True,
                "approved_by": "invite.audit",
                "approval_token": token_viewer,
            }
        ),
        config=cfg_rbac,
    )
    res_rbac = done_rbac["ticket_result"]
    assert res_rbac.get("created") is False
    assert res_rbac.get("error_code") == "FORBIDDEN_ROLE"
    assert len(db.list_all_tickets()) == tickets_before + 1
    print(f"[OK] Utilisateur 'invite.audit' (viewer) bloqué côté serveur : {res_rbac['error_code']}")

    # ------------------------------------------------------------------
    # Test 6 : Rejet humain explicite lors de l'interruption
    # ------------------------------------------------------------------
    _banner("TEST 6 — Rejet humain explicite du brouillon")
    cfg_reject = {"configurable": {"thread_id": "demo-thread-reject"}}
    graph.invoke(
        {
            "user_query": "Vérifier pression pompe PUMP-02 et préparer un ticket.",
            "user_id": "karim.tech",
            "user_role": "technician",
        },
        config=cfg_reject,
    )
    done_reject = graph.invoke(
        Command(
            resume={
                "approved": False,
                "approved_by": "karim.tech",
                "reason": "Inspection déjà planifiée en maintenance préventive demain matin.",
            }
        ),
        config=cfg_reject,
    )
    assert done_reject["ticket_result"]["status"] == "REJECTED_BY_HUMAN"
    assert len(db.list_all_tickets()) == tickets_before + 1
    print("[OK] Brouillon rejeté proprement : aucun ticket créé.")

    # ------------------------------------------------------------------
    # Test 7 : Token forgé / absent
    # ------------------------------------------------------------------
    _banner("TEST 7 — Rejet d'un token d'approbation forgé")
    res_forged = mcp_client.create_ticket(
        equipment_id="PUMP-02",
        title="Ticket non autorisé",
        description="Tentative sans approbation humaine valide.",
        approval_token="eyJ1c2VyX2lkIjoiYWRtaW4ifQ.fakesignature",
    )
    assert res_forged.get("created") is False
    assert res_forged.get("error_code") == "INVALID_SIGNATURE"
    assert len(db.list_all_tickets()) == tickets_before + 1
    print(f"[OK] Token forgé rejeté côté serveur : {res_forged['error_code']}")

    # ------------------------------------------------------------------
    # Résumé final + Audit Trail
    # ------------------------------------------------------------------
    _banner("SYNTHÈSE — Tous les 7 tests E2E ont réussi !")
    audit_logs = db.get_audit_logs(limit=10)
    print(f"Dernières entrées du journal d'audit sécurité ({len(audit_logs)} affichées) :")
    for entry in audit_logs[:8]:
        print(
            f"  [{entry['timestamp']}] {entry['tool_name']:22s} | "
            f"{entry['outcome']:18s} | user={str(entry['user_id']):12s} | {entry['reason']}"
        )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Démonstration E2E Étape 3 (LangGraph + MCP)")
    parser.add_argument(
        "--live-db",
        action="store_true",
        help="Exécute la démo sur la base SQLite persistante de Partie 3 au lieu d'une base temporaire.",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Active l'enrichissement Ollama si disponible (par défaut déterministe pour la vitesse).",
    )
    args = parser.parse_args()

    if args.live_db:
        run_e2e_demo(db_path=CMMS_DB_PATH, use_llm=args.use_llm)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "e2e_test_cmms.db"
            run_e2e_demo(db_path=tmp_db, use_llm=args.use_llm)


if __name__ == "__main__":
    main()
