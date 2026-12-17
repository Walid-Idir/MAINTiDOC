"""
Point d'entrée Standalone — PROJET MAINTiDOC Enterprise (Module GMAO & MCP)
Réutilise le composant `ui_etape3.py` intégré dans l'interface principale (`Partie 1/app.py`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from ui_etape3 import render_etape3_sidebar_rbac, render_etape3_workspace

st.set_page_config(
    page_title="MAINTiDOC Enterprise — GMAO & MCP",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.markdown("### 🛡️ MAINTiDOC Enterprise")
    st.caption("Orchestration LangGraph • Connecteur MCP • Validation Humaine")
    st.markdown("---")
    st.markdown("#### 👤 Identité & Contrôle d'Accès (RBAC)")
    selected_user, user_role = render_etape3_sidebar_rbac()

st.markdown("## 🛠️ MAINTiDOC — Orchestration GMAO & MCP")
render_etape3_workspace(selected_user=selected_user, user_role=user_role)
