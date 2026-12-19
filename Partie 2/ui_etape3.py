"""
Composant UI Réutilisable — PROJET MAINTiDOC Enterprise
Orchestration Agentique LangGraph, Connecteur MCP GMAO & Validation Humaine (HITL)
"""

from __future__ import annotations

import html
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

PARTIE3_DIR = Path(__file__).resolve().parent
if str(PARTIE3_DIR) not in sys.path:
    sys.path.append(str(PARTIE3_DIR))

from etape3_config import ALLOWED_TICKET_CREATOR_ROLES, CMMS_DB_PATH, KNOWN_USERS
from maintenance_db import MaintenanceDatabase
from mcp_client import MaintenanceMCPClient
from security import compute_content_hash, compute_idempotency_key, issue_approval_token
from workflow_langgraph import build_maintenance_workflow, get_workflow_mermaid


GMAO_UI_CSS = """
<style>
    /* Bandeau KPIs GMAO */
    .e3-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 18px;
    }
    @media (max-width: 900px) {
        .e3-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .e3-kpi-card {
        background: linear-gradient(160deg, rgba(30, 41, 59, 0.72), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid var(--accent, #6366f1);
        border-radius: 14px;
        padding: 15px 18px;
        box-shadow: 0 10px 24px -14px rgba(2, 6, 23, 0.8);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .e3-kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(165, 180, 252, 0.35);
    }
    .e3-kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 6px;
    }
    .e3-kpi-icon {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    .e3-kpi-val {
        font-size: 1.7rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        color: #f8fafc;
        line-height: 1.1;
    }
    .e3-kpi-lbl {
        font-size: 0.71rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-top: 4px;
    }

    /* Cartes Parc Équipements */
    .eq-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin: 10px 0 18px 0;
    }
    @media (max-width: 900px) {
        .eq-grid { grid-template-columns: 1fr; }
    }
    .eq-card {
        background: rgba(15, 23, 42, 0.62);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 12px 15px;
    }
    .eq-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 4px;
    }
    .eq-id {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.80rem;
        font-weight: 700;
        color: #a5b4fc;
        background: rgba(99, 102, 241, 0.18);
        border: 1px solid rgba(129, 140, 248, 0.32);
        padding: 2px 8px;
        border-radius: 6px;
    }
    .eq-name {
        font-size: 0.88rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: 4px 0 2px 0;
    }
    .eq-meta {
        font-size: 0.76rem;
        color: #94a3b8;
    }

    /* Stepper Pipeline LangGraph */
    .pipeline-stepper {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 10px;
        margin: 14px 0 18px 0;
    }
    @media (max-width: 900px) {
        .pipeline-stepper { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .pipe-step {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 11px;
        padding: 10px 12px;
        text-align: center;
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748b;
    }
    .pipe-step-done {
        background: rgba(16, 185, 129, 0.12);
        border-color: rgba(52, 211, 153, 0.38);
        color: #a7f3d0;
    }
    .pipe-step-paused {
        background: rgba(245, 158, 11, 0.16);
        border-color: rgba(251, 191, 36, 0.52);
        color: #fde68a;
        box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.25);
    }
    .pipe-step-denied {
        background: rgba(239, 68, 68, 0.14);
        border-color: rgba(248, 113, 113, 0.45);
        color: #fecaca;
    }

    /* Panneau HITL Approbation */
    .hitl-banner {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.16), rgba(217, 119, 6, 0.10));
        border: 1px solid rgba(251, 191, 36, 0.48);
        border-left: 4px solid #f59e0b;
        border-radius: 14px;
        padding: 16px 20px;
        margin: 14px 0;
        box-shadow: 0 12px 24px -16px rgba(245, 158, 11, 0.45);
    }
    .crypto-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin: 8px 0 14px 0;
    }
    .crypto-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        color: #cbd5e1;
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.22);
        padding: 4px 10px;
        border-radius: 8px;
    }

    /* Cartes Trace & Architecture */
    .e3-step-card {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-left: 3px solid #6366f1;
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.85rem;
        color: #e2e8f0;
    }
    .arch-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 18px;
    }
    @media (max-width: 900px) {
        .arch-grid { grid-template-columns: 1fr; }
    }
    .arch-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 13px;
        padding: 15px 18px;
    }
    .arch-card h5 {
        margin: 0 0 6px 0;
        color: #f8fafc;
        font-size: 0.94rem;
    }
    .arch-card p {
        margin: 0;
        color: #94a3b8;
        font-size: 0.83rem;
        line-height: 1.5;
    }
    .e3-badge-ok { background: rgba(16, 185, 129, 0.16); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.35); padding: 3px 10px; border-radius: 9999px; font-size: 0.72rem; font-weight: 700; display: inline-block; }
    .e3-badge-warn { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(251, 191, 36, 0.38); padding: 3px 10px; border-radius: 9999px; font-size: 0.72rem; font-weight: 700; display: inline-block; }
    .e3-badge-err { background: rgba(239, 68, 68, 0.16); color: #fca5a5; border: 1px solid rgba(248, 113, 113, 0.38); padding: 3px 10px; border-radius: 9999px; font-size: 0.72rem; font-weight: 700; display: inline-block; }
</style>
"""


def _init_etape3_session_state() -> None:
    if "e3_checkpointer" not in st.session_state:
        st.session_state.e3_checkpointer = MemorySaver()
    if "e3_active_thread_id" not in st.session_state:
        st.session_state.e3_active_thread_id = None
    if "e3_workflow_state" not in st.session_state:
        st.session_state.e3_workflow_state = None
    if "e3_pending_interrupt" not in st.session_state:
        st.session_state.e3_pending_interrupt = None
    if "e3_last_created_payload" not in st.session_state:
        st.session_state.e3_last_created_payload = None


def _render_pipeline_stepper(state: Optional[Dict[str, Any]], pending: Optional[Dict[str, Any]]) -> None:
    """Affiche une barre de progression visuelle des états du graphe LangGraph."""
    visited = {s.get("node") for s in (state or {}).get("audit_trail", [])}
    ticket_res = (state or {}).get("ticket_result") or {}
    res_status = ticket_res.get("status", "")

    def cls_for(step_key: str) -> str:
        if step_key == "parse":
            return "pipe-step pipe-step-done" if "parse_request" in visited else "pipe-step"
        if step_key == "mcp":
            return "pipe-step pipe-step-done" if "consult_mcp_tools" in visited else "pipe-step"
        if step_key == "draft":
            return "pipe-step pipe-step-done" if "analyze_and_draft" in visited else "pipe-step"
        if step_key == "hitl":
            if pending:
                return "pipe-step pipe-step-paused"
            if "human_approval_gate" in visited:
                return "pipe-step pipe-step-denied" if res_status == "REJECTED_BY_HUMAN" else "pipe-step pipe-step-done"
            return "pipe-step"
        if step_key == "write":
            if res_status in ("CREATED", "DUPLICATE_PREVENTED"):
                return "pipe-step pipe-step-done"
            if res_status in ("UNAUTHORIZED", "REJECTED_BY_HUMAN"):
                return "pipe-step pipe-step-denied"
            return "pipe-step"
        return "pipe-step"

    st.markdown(
        f"""
        <div class="pipeline-stepper">
            <div class="{cls_for('parse')}">1. Analyse Requête</div>
            <div class="{cls_for('mcp')}">2. Lecture MCP</div>
            <div class="{cls_for('draft')}">3. Brouillon &amp; Hash</div>
            <div class="{cls_for('hitl')}">4. Validation Humaine</div>
            <div class="{cls_for('write')}">5. Création GMAO</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_etape3_sidebar_rbac() -> Tuple[str, str]:
    """Affiche le sélecteur d'identité RBAC dans la barre latérale."""
    _init_etape3_session_state()
    user_ids = list(KNOWN_USERS.keys())
    selected_user = st.selectbox(
        "Opérateur connecté :",
        options=user_ids,
        format_func=lambda uid: f"{KNOWN_USERS[uid]['display_name']} ({KNOWN_USERS[uid]['role']})",
        key="e3_sidebar_user",
    )
    user_role = KNOWN_USERS[selected_user]["role"]
    if user_role in ALLOWED_TICKET_CREATOR_ROLES:
        st.markdown(f'<span class="e3-badge-ok">✓ Accès écriture ({user_role})</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="e3-badge-err">✕ Lecture seule ({user_role})</span>', unsafe_allow_html=True)
    return selected_user, user_role


def render_etape3_workspace(selected_user: str, user_role: str) -> None:
    """Rend l'espace complet GMAO & MCP (LangGraph, validation humaine, audit sécurité)."""
    _init_etape3_session_state()
    st.markdown(GMAO_UI_CSS, unsafe_allow_html=True)

    db = MaintenanceDatabase(db_path=CMMS_DB_PATH)
    mcp_client = MaintenanceMCPClient(db_path=CMMS_DB_PATH)
    equipments = db.list_equipments()
    all_tickets = db.list_all_tickets()
    open_tickets_total = sum(1 for t in all_tickets if t["status"] in ("OPEN", "IN_PROGRESS"))
    audit_logs = db.get_audit_logs(limit=50)
    denied_count = sum(1 for a in audit_logs if a["outcome"] == "DENIED")

    def get_compiled_graph(use_llm_flag: bool):
        return build_maintenance_workflow(
            checkpointer=st.session_state.e3_checkpointer,
            db_path=CMMS_DB_PATH,
            use_llm=use_llm_flag,
        )

    # Bandeau KPIs GMAO temps réel
    st.markdown(
        f'<div class="e3-kpi-grid">'
        f'<div class="e3-kpi-card" style="--accent:#6366f1;">'
        f'<div class="e3-kpi-top"><span class="e3-kpi-lbl">Équipements Suivis</span><span class="e3-kpi-icon">🏭</span></div>'
        f'<div class="e3-kpi-val">{len(equipments)}</div></div>'
        f'<div class="e3-kpi-card" style="--accent:#06b6d4;">'
        f'<div class="e3-kpi-top"><span class="e3-kpi-lbl">Tickets Ouverts</span><span class="e3-kpi-icon">🎫</span></div>'
        f'<div class="e3-kpi-val">{open_tickets_total}</div></div>'
        f'<div class="e3-kpi-card" style="--accent:#10b981;">'
        f'<div class="e3-kpi-top"><span class="e3-kpi-lbl">Total Tickets GMAO</span><span class="e3-kpi-icon">✅</span></div>'
        f'<div class="e3-kpi-val">{len(all_tickets)}</div></div>'
        f'<div class="e3-kpi-card" style="--accent:#f59e0b;">'
        f'<div class="e3-kpi-top"><span class="e3-kpi-lbl">Tentatives Bloquées</span><span class="e3-kpi-icon">🛡️</span></div>'
        f'<div class="e3-kpi-val">{denied_count}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    sub_wf, sub_mcp, sub_audit, sub_arch = st.tabs(
        [
            "🤖 Orchestration & Approbation",
            "🔌 Outils & Connecteur MCP",
            "🛡️ Tickets & Audit Sécurité",
            "🗺️ Architecture du Workflow",
        ]
    )

    # ------------------------------------------------------------------
    # Sous-onglet 1 : Orchestration LangGraph + Validation Humaine HITL
    # ------------------------------------------------------------------
    with sub_wf:
        opt_c1, opt_c2, opt_c3 = st.columns([1.2, 1.4, 1.0])
        with opt_c1:
            eq_options = ["Auto-détection"] + [e["equipment_id"] for e in equipments]
            selected_eq = st.selectbox("Équipement cible :", options=eq_options, key="e3_target_eq")
        with opt_c2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            use_llm = st.toggle("Enrichir le brouillon avec Ollama (qwen2.5:1.5b)", value=False, key="e3_use_llm")
        with opt_c3:
            st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Réinitialiser GMAO", width="stretch", key="e3_reset_db"):
                if CMMS_DB_PATH.exists():
                    CMMS_DB_PATH.unlink()
                MaintenanceDatabase(db_path=CMMS_DB_PATH)
                st.session_state.e3_active_thread_id = None
                st.session_state.e3_workflow_state = None
                st.session_state.e3_pending_interrupt = None
                st.session_state.e3_last_created_payload = None
                st.success("Base GMAO réinitialisée !")
                st.rerun()

        st.markdown("##### 💡 Actions rapides")
        c1, c2, c3 = st.columns(3)
        preset_query = None
        with c1:
            if st.button("🔧 Vidange & culasse COMP-01", width="stretch", key="e3_preset_comp"):
                preset_query = (
                    "Le compresseur COMP-01 a dépassé 12 000 h avec un suintement sur la culasse HP. "
                    "Consulte son historique et prépare un ticket de maintenance."
                )
        with c2:
            if st.button("⚙️ Palier moteur MOT-03", width="stretch", key="e3_preset_mot"):
                preset_query = (
                    "Température élevée (84°C) et bruit mécanique sur le palier avant du moteur MOT-03. "
                    "Vérifie l'historique et propose un ticket."
                )
        with c3:
            if st.button("📋 Historique seul PUMP-02 (sans ticket)", width="stretch", key="e3_preset_pump"):
                preset_query = "Affiche uniquement l'historique de la pompe PUMP-02 sans créer de ticket."

        with st.form("e3_workflow_form", clear_on_submit=False):
            query_input = st.text_area(
                "Demande d'intervention ou de diagnostic :",
                value=preset_query or "Le compresseur COMP-01 a dépassé 12 000 h avec un suintement sur la culasse HP. Prépare un ticket.",
                height=78,
                key="e3_query_input",
            )
            submitted = st.form_submit_button("🚀 Lancer le Workflow LangGraph", type="primary")

        run_query = preset_query if preset_query else (query_input if submitted else None)

        if run_query:
            thread_id = f"ui-thread-{uuid.uuid4().hex[:8]}"
            st.session_state.e3_active_thread_id = thread_id
            st.session_state.e3_last_created_payload = None
            graph = get_compiled_graph(use_llm_flag=use_llm)

            init_state = {
                "user_query": run_query,
                "user_id": selected_user,
                "user_role": user_role,
            }
            if selected_eq != "Auto-détection":
                init_state["equipment_id"] = selected_eq

            with st.spinner("Exécution du graphe LangGraph et interrogation du serveur MCP..."):
                result_state = graph.invoke(init_state, config={"configurable": {"thread_id": thread_id}})

            st.session_state.e3_workflow_state = result_state
            if "__interrupt__" in result_state and result_state["__interrupt__"]:
                st.session_state.e3_pending_interrupt = result_state["__interrupt__"][0].value
            else:
                st.session_state.e3_pending_interrupt = None

        state = st.session_state.e3_workflow_state
        pending = st.session_state.e3_pending_interrupt

        if state:
            _render_pipeline_stepper(state, pending)

            col_left, col_right = st.columns([1.2, 1])

            with col_left:
                st.markdown("#### 🔍 Diagnostic & Données MCP consultées")
                if state.get("diagnosis"):
                    st.info(state["diagnosis"])

                with st.expander(f"📜 Historique MCP ({len(state.get('equipment_history', []))} interventions)", expanded=False):
                    for h in state.get("equipment_history", []):
                        st.markdown(
                            f"- **{h['intervention_date']}** `{h['intervention_type']}` (*{h['technician']}*) : {h['summary']}"
                        )

                with st.expander(f"🎫 Tickets déjà ouverts MCP ({len(state.get('open_tickets', []))})", expanded=False):
                    open_t = state.get("open_tickets", [])
                    if not open_t:
                        st.caption("Aucun ticket ouvert sur cet équipement.")
                    for t in open_t:
                        st.markdown(f"- **`{t['ticket_id']}`** (`{t['status']}`) — {t['title']}")

            with col_right:
                st.markdown("#### 🧭 Journal des Transitions LangGraph")
                for step in state.get("audit_trail", []):
                    st.markdown(
                        f"""
                        <div class="e3-step-card">
                            <b>{html.escape(step['node'])}</b>
                            <span style="color:#94a3b8; font-size:0.75rem;"> • {html.escape(step['timestamp'])}</span><br/>
                            {html.escape(step['summary'])}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            if pending:
                draft = pending["ticket_draft"]
                st.markdown(
                    """
                    <div class="hitl-banner">
                        <b>⏸️ VALIDATION HUMAINE REQUISE — WORKFLOW EN PAUSE</b><br/>
                        <span style="font-size:0.86rem; color:#fde68a;">
                            Aucun ticket n'est créé avant votre accord explicite. Relisez ou ajustez le brouillon ci-dessous,
                            puis approuvez pour émettre un jeton cryptographique signé lié à ce contenu exact.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                edited_title = st.text_input("Titre du brouillon de ticket :", value=draft["title"], key="e3_draft_title_edit")
                edited_desc = st.text_area("Description détaillée :", value=draft["description"], height=120, key="e3_draft_desc_edit")

                live_hash = compute_content_hash(draft["equipment_id"], edited_title, edited_desc)
                live_idem = compute_idempotency_key(draft["equipment_id"], edited_title, edited_desc)
                st.markdown(
                    f"""
                    <div class="crypto-bar">
                        <span class="crypto-pill">🔐 SHA-256 : {live_hash[:24]}…</span>
                        <span class="crypto-pill">♻️ Clé : {html.escape(live_idem)}</span>
                        <span class="crypto-pill">👤 Approbateur : {html.escape(selected_user)} ({html.escape(user_role)})</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button("✅ Approuver & Créer le Ticket", type="primary", width="stretch", key="e3_btn_approve"):
                        token = issue_approval_token(
                            user_id=selected_user,
                            role=user_role,
                            equipment_id=draft["equipment_id"],
                            title=edited_title,
                            description=edited_desc,
                        )
                        graph = get_compiled_graph(use_llm_flag=use_llm)
                        resumed = graph.invoke(
                            Command(
                                resume={
                                    "approved": True,
                                    "approved_by": selected_user,
                                    "approval_token": token,
                                    "title": edited_title,
                                    "description": edited_desc,
                                }
                            ),
                            config={"configurable": {"thread_id": st.session_state.e3_active_thread_id}},
                        )
                        st.session_state.e3_workflow_state = resumed
                        st.session_state.e3_pending_interrupt = None
                        st.session_state.e3_last_created_payload = {
                            "equipment_id": draft["equipment_id"],
                            "title": edited_title,
                            "description": edited_desc,
                            "approval_token": token,
                        }
                        st.rerun()

                with b2:
                    if st.button("❌ Rejeter le Brouillon", width="stretch", key="e3_btn_reject"):
                        graph = get_compiled_graph(use_llm_flag=use_llm)
                        resumed = graph.invoke(
                            Command(
                                resume={
                                    "approved": False,
                                    "approved_by": selected_user,
                                    "reason": "Rejeté manuellement par l'opérateur dans l'interface.",
                                }
                            ),
                            config={"configurable": {"thread_id": st.session_state.e3_active_thread_id}},
                        )
                        st.session_state.e3_workflow_state = resumed
                        st.session_state.e3_pending_interrupt = None
                        st.rerun()

                with b3:
                    if st.button("🛡️ Tester Altération Contenu", width="stretch", key="e3_btn_tamper"):
                        token_original = issue_approval_token(
                            user_id=selected_user,
                            role=user_role,
                            equipment_id=draft["equipment_id"],
                            title=edited_title,
                            description=edited_desc,
                        )
                        graph = get_compiled_graph(use_llm_flag=use_llm)
                        resumed = graph.invoke(
                            Command(
                                resume={
                                    "approved": True,
                                    "approved_by": selected_user,
                                    "approval_token": token_original,
                                    "title": edited_title + " [ALTÉRÉ]",
                                    "description": edited_desc,
                                }
                            ),
                            config={"configurable": {"thread_id": st.session_state.e3_active_thread_id}},
                        )
                        st.session_state.e3_workflow_state = resumed
                        st.session_state.e3_pending_interrupt = None
                        st.rerun()

            elif state.get("final_response"):
                st.markdown("---")
                st.markdown(state["final_response"])

                if st.session_state.e3_last_created_payload:
                    if st.button("♻️ Tester l'Idempotence (Double Envoi MCP)", key="e3_btn_idempotency"):
                        p = st.session_state.e3_last_created_payload
                        replay_resp = mcp_client.create_ticket(
                            equipment_id=p["equipment_id"],
                            title=p["title"],
                            description=p["description"],
                            approval_token=p["approval_token"],
                        )
                        if replay_resp.get("idempotent_replay"):
                            st.warning(f"♻️ {replay_resp['message']}")
                        else:
                            st.json(replay_resp)

    # ------------------------------------------------------------------
    # Sous-onglet 2 : Connecteur & Outils MCP
    # ------------------------------------------------------------------
    with sub_mcp:
        st.subheader("🔌 Connecteur MCP Maintenance (`mcp_maintenance_server.py`)")
        if st.button("🔍 Découvrir les Outils MCP (`list_tools`)", key="e3_btn_list_tools"):
            with st.spinner("Connexion JSON-RPC stdio au serveur MCP..."):
                tools = mcp_client.list_tools()
            for t in tools:
                with st.expander(f"🛠️ {t['name']}", expanded=True):
                    st.write(t["description"])
                    st.json(t["input_schema"])

        st.markdown("---")
        st.subheader("📋 Consultation directe des outils MCP")
        test_eq = st.selectbox("Choisir un équipement :", [e["equipment_id"] for e in equipments], key="e3_mcp_test_eq")
        mc1, mc2 = st.columns(2)
        with mc1:
            if st.button("📜 Appeler get_equipment_history(equipment_id)", width="stretch", key="e3_btn_hist"):
                st.json(mcp_client.get_equipment_history(test_eq))
        with mc2:
            if st.button("🎫 Appeler get_open_tickets(equipment_id)", width="stretch", key="e3_btn_open"):
                st.json(mcp_client.get_open_tickets(test_eq))

    # ------------------------------------------------------------------
    # Sous-onglet 3 : Tickets GMAO & Audit Sécurité
    # ------------------------------------------------------------------
    with sub_audit:
        st.subheader("🎫 Tickets enregistrés dans la GMAO")
        st.dataframe(all_tickets, width="stretch", hide_index=True)

        st.markdown("---")
        st.subheader("🛡️ Journal d'Audit Sécurité côté Serveur MCP")
        st.dataframe(audit_logs, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Sous-onglet 4 : Architecture du Workflow & Sécurité
    # ------------------------------------------------------------------
    with sub_arch:
        st.subheader("🗺️ Architecture de l'Orchestration LangGraph & MCP")
        st.markdown(
            """
            <div class="arch-grid">
                <div class="arch-card">
                    <h5>🧭 Orchestrateur d'États (LangGraph)</h5>
                    <p>Enchaîne de manière déterministe l'analyse, la lecture MCP, le diagnostic, l'interruption humaine (<code>interrupt()</code>) et l'exécution contrôlée.</p>
                </div>
                <div class="arch-card">
                    <h5>🔌 Protocole MCP (JSON-RPC stdio)</h5>
                    <p>Isole le service GMAO derrière des outils standardisés : <code>get_equipment_history</code>, <code>get_open_tickets</code> et <code>create_ticket</code>.</p>
                </div>
                <div class="arch-card">
                    <h5>🔐 Approbation Scellée &amp; RBAC</h5>
                    <p>Chaque validation génère un jeton signé <code>HMAC-SHA256</code> liant l'opérateur, son rôle RBAC et l'empreinte <code>SHA-256</code> exacte du ticket.</p>
                </div>
                <div class="arch-card">
                    <h5>♻️ Idempotence Anti-Doublons</h5>
                    <p>Une clé unique dérivée de l'équipement et du contenu empêche toute création en double lors d'un double-clic ou d'une reprise réseau.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### Graphe d'états et transitions")
        mermaid_src = get_workflow_mermaid()
        st.code(mermaid_src, language="mermaid")
