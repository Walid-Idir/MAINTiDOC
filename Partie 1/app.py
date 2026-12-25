"""
Interface Utilisateur Professionnelle - PROJET MAINTiDOC Enterprise
Pipeline RAG Multimodal & Orchestration Agentique avec LangChain, PGVector & CLIP
"""

import html
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import psycopg2
from psycopg2.extras import RealDictCursor
import streamlit as st

# Encodage UTF-8 pour Windows et ajout du dossier local au sys.path
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

PARTIE2_DIR = CURRENT_DIR.parent / "Partie 2"
if PARTIE2_DIR.exists() and str(PARTIE2_DIR) not in sys.path:
    sys.path.append(str(PARTIE2_DIR))

PARTIE3_DIR = CURRENT_DIR.parent / "Partie 3"
if PARTIE3_DIR.exists() and str(PARTIE3_DIR) not in sys.path:
    sys.path.append(str(PARTIE3_DIR))

try:
    from ui_etape3 import render_etape3_sidebar_rbac, render_etape3_workspace
    ETAPE3_AVAILABLE = True
except Exception as _e3_err:
    ETAPE3_AVAILABLE = False
    _ETAPE3_IMPORT_ERROR = str(_e3_err)

try:
    from ui_multimodal import render_multimodal_workspace
    MULTIMODAL_V2_AVAILABLE = True
except Exception as _mm_err:
    MULTIMODAL_V2_AVAILABLE = False
    _MULTIMODAL_V2_ERROR = str(_mm_err)

from config import (
    PG_HOST,
    PG_PORT,
    PG_USER,
    PG_PASSWORD,
    PG_DB,
    PG_TABLE,
    CLIP_TABLE,
    OLLAMA_MODEL,
    OLLAMA_BASE_URL,
    EMBEDDING_MODEL_NAME,
    CLIP_MODEL_NAME,
    PROJECT_DIR,
    ASSETS_DIR,
    IMAGES_DIR,
    TABLES_DIR,
)
from extractor import PDFMultiModalExtractor
from image_processor import CLIPImageProcessor
from indexer import PGVectorIndexer
from rag_pipeline import TechnicalRAGPipeline


# -----------------------------------------------------------------------------
# Configuration de la page Streamlit
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MAINTiDOC Enterprise - Agentic RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Style CSS Professionnel & Thème Industriel Moderne
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    code, pre, .mono-font {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Ajustement global du conteneur principal */
    .main .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1320px;
    }

    /* Sidebar Glass & Clean Spacing */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1120 0%, #0f172a 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem !important;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(14, 165, 233, 0.10));
        border: 1px solid rgba(129, 140, 248, 0.28);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }
    .sidebar-brand-title {
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 4px;
        margin-bottom: 0;
    }
    .sidebar-section-title {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #818cf8;
        margin: 14px 0 8px 0;
    }

    /* Hero Banner */
    .hero-container {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.18), transparent 42%),
            radial-gradient(circle at 12% 85%, rgba(99, 102, 241, 0.22), transparent 48%),
            linear-gradient(135deg, #0b1120 0%, #17153b 48%, #172554 100%);
        border: 1px solid rgba(129, 140, 248, 0.28);
        border-radius: 18px;
        padding: 26px 30px;
        color: #ffffff;
        margin-bottom: 22px;
        box-shadow: 0 20px 35px -15px rgba(2, 6, 23, 0.75), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .hero-top-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 10px;
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(99, 102, 241, 0.22);
        border: 1px solid rgba(129, 140, 248, 0.42);
        padding: 5px 13px;
        border-radius: 9999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #c7d2fe;
    }
    .hero-env-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(52, 211, 153, 0.35);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.74rem;
        font-weight: 600;
        color: #a7f3d0;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
        line-height: 1.15;
        background: linear-gradient(95deg, #ffffff 0%, #e0e7ff 55%, #7dd3fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin-top: 8px;
        margin-bottom: 0;
        line-height: 1.55;
        max-width: 860px;
    }

    /* KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-top: 20px;
    }
    @media (max-width: 900px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.58);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid var(--kpi-accent, #6366f1);
        border-radius: 13px;
        padding: 15px 18px;
        backdrop-filter: blur(10px);
        transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(165, 180, 252, 0.38);
        box-shadow: 0 10px 20px -10px rgba(0, 0, 0, 0.6);
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        color: #f8fafc;
        margin: 0;
        line-height: 1.1;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-top: 6px;
    }

    /* Navigation par Onglets */
    div[data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 6px;
        margin-bottom: 16px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
    }
    button[data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 8px 14px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        color: #94a3b8 !important;
        transition: all 0.18s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #f8fafc !important;
        background: rgba(255, 255, 255, 0.06) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.32), rgba(14, 165, 233, 0.22)) !important;
        color: #ffffff !important;
        border: 1px solid rgba(129, 140, 248, 0.45) !important;
        box-shadow: 0 6px 16px -6px rgba(99, 102, 241, 0.55);
    }
    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Expanders & Champs de Formulaire */
    div[data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.48);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        overflow: hidden;
    }
    div[data-testid="stForm"] {
        background: rgba(15, 23, 42, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 16px 18px;
    }
    ::-webkit-scrollbar { width: 7px; height: 7px; }
    ::-webkit-scrollbar-track { background: rgba(15, 23, 42, 0.4); }
    ::-webkit-scrollbar-thumb { background: rgba(100, 116, 139, 0.45); border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(129, 140, 248, 0.65); }

    /* Boutons & Suggestions */
    div.stButton > button {
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(30, 41, 59, 0.65);
        color: #e2e8f0;
        font-weight: 600;
        font-size: 0.86rem;
        padding: 0.55rem 0.9rem;
        transition: all 0.18s ease;
    }
    div.stButton > button:hover {
        border-color: rgba(129, 140, 248, 0.6);
        background: rgba(51, 65, 85, 0.85);
        color: #ffffff;
        transform: translateY(-1px);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%) !important;
        border: 1px solid rgba(165, 180, 252, 0.35) !important;
        color: #ffffff !important;
        box-shadow: 0 6px 16px -4px rgba(79, 70, 229, 0.5);
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #4338ca 0%, #1d4ed8 100%) !important;
        box-shadow: 0 8px 20px -4px rgba(79, 70, 229, 0.65);
    }

    /* Messages de Chat */
    div[data-testid="stChatMessage"] {
        background: rgba(15, 23, 42, 0.52);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }

    /* Badges de Type (Dark-Mode Native) */
    .type-chip {
        display: inline-block;
        font-size: 0.70rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 9999px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .chip-text { background: rgba(59, 130, 246, 0.18); color: #93c5fd; border: 1px solid rgba(96, 165, 250, 0.35); }
    .chip-table { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.35); }
    .chip-image { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(251, 191, 36, 0.35); }

    /* Service Status Card (Dark Glass) */
    .status-panel {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 10px 13px;
    }
    .status-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 5px 0;
        font-size: 0.82rem;
        color: #cbd5e1;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    }
    .status-row:last-child {
        border-bottom: none;
    }
    .status-state-ok {
        color: #34d399;
        font-weight: 600;
        font-size: 0.76rem;
    }
    .status-state-err {
        color: #f87171;
        font-weight: 600;
        font-size: 0.76rem;
    }
    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
        animation: pulse 2s infinite;
        display: inline-block;
        margin-right: 7px;
    }
    .pulse-dot-err {
        width: 8px;
        height: 8px;
        background-color: #ef4444;
        border-radius: 50%;
        display: inline-block;
        margin-right: 7px;
    }
    @keyframes pulse {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    /* Agent Thought Step (Dark Glass) */
    .agent-step-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-left: 3px solid #6366f1;
        border-radius: 10px;
        padding: 12px 15px;
        margin-bottom: 12px;
    }
    .agent-step-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 8px;
    }
    .agent-step-title {
        font-weight: 700;
        font-size: 0.88rem;
        color: #f1f5f9;
    }
    .agent-tool-tag {
        background: rgba(99, 102, 241, 0.22);
        border: 1px solid rgba(129, 140, 248, 0.42);
        color: #c7d2fe;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        font-size: 0.74rem;
        padding: 3px 9px;
        border-radius: 6px;
    }
    .agent-args-line {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #7dd3fc;
        background: rgba(2, 6, 23, 0.45);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 6px;
        padding: 6px 10px;
        margin-bottom: 8px;
        word-break: break-word;
    }
    .agent-obs-box {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        line-height: 1.5;
        color: #cbd5e1;
        background: rgba(2, 6, 23, 0.62);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 8px;
        padding: 10px 12px;
        max-height: 220px;
        overflow-y: auto;
        white-space: pre-wrap;
        word-break: break-word;
    }

    /* Source Card & Image Card (Dark Glass) */
    .source-card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        padding: 8px 12px;
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        margin-bottom: 8px;
    }
    .score-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        color: #a7f3d0;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(52, 211, 153, 0.3);
        padding: 2px 8px;
        border-radius: 9999px;
    }
    .img-result-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 12px;
        box-shadow: 0 8px 16px -8px rgba(0, 0, 0, 0.55);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .img-result-card:hover {
        transform: translateY(-2px);
        border-color: rgba(129, 140, 248, 0.45);
    }

    /* Monitoring Cards */
    .monitor-card {
        background: rgba(15, 23, 42, 0.62);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .monitor-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.1);
        font-size: 0.88rem;
        color: #e2e8f0;
    }
    .monitor-row:last-child {
        border-bottom: none;
    }
    .monitor-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        color: #c7d2fe;
        background: rgba(99, 102, 241, 0.2);
        border: 1px solid rgba(129, 140, 248, 0.32);
        padding: 2px 10px;
        border-radius: 9999px;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Caching des Services & Modèles (Singletons)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initialisation du Moteur RAG Direct (Qwen via Ollama & BGE)...")
def get_rag_pipeline():
    return TechnicalRAGPipeline()


@st.cache_resource(show_spinner="Chargement du Modèle Multimodal CLIP (512D)...")
def get_clip_processor():
    return CLIPImageProcessor()


@st.cache_resource(show_spinner="Initialisation de l'Orchestrateur Agentique LangChain...")
def get_agentic_orchestrator():
    from agentic_rag import AgenticRAGOrchestrator
    return AgenticRAGOrchestrator()


def check_ollama_online() -> bool:
    """Vérifie rapidement si le serveur Ollama local répond."""
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags")
        with urllib.request.urlopen(req, timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_pgvector_stats():
    """Interroge PostgreSQL pour récupérer les métriques de la base vectorielle."""
    stats = {"total": 0, "by_type": {}, "clip_total": 0, "documents": []}
    try:
        conn = psycopg2.connect(
            dbname=PG_DB,
            user=PG_USER,
            password=PG_PASSWORD,
            host=PG_HOST,
            port=PG_PORT,
            connect_timeout=3
        )
        cur = conn.cursor(cursor_factory=RealDictCursor)
        real_table = f"data_{PG_TABLE}"

        cur.execute(f"SELECT COUNT(*) AS total FROM {real_table};")
        row = cur.fetchone()
        stats["total"] = row["total"] if row else 0

        cur.execute(f"""
            SELECT metadata_->>'type' AS doc_type, COUNT(*) AS count
            FROM {real_table}
            GROUP BY metadata_->>'type'
            ORDER BY count DESC;
        """)
        for r in cur.fetchall():
            if r["doc_type"]:
                stats["by_type"][r["doc_type"]] = r["count"]

        cur.execute(f"""
            SELECT metadata_->>'source_file' AS doc_name, COUNT(*) AS count
            FROM {real_table}
            WHERE metadata_->>'source_file' IS NOT NULL
            GROUP BY metadata_->>'source_file'
            ORDER BY count DESC;
        """)
        stats["documents"] = cur.fetchall()

        cur.execute(f"SELECT COUNT(*) AS total FROM {CLIP_TABLE};")
        row_clip = cur.fetchone()
        stats["clip_total"] = row_clip["total"] if row_clip else 0

        cur.close()
        conn.close()
    except Exception as e:
        stats["error"] = str(e)
    return stats


def render_agent_trace(trace: List[Dict[str, Any]], action_count: int, expanded: bool = False):
    """Affiche proprement la trace de raisonnement ReAct / appels d'outils."""
    if not trace:
        return
    with st.expander(f"🛠️ Trace du Raisonnement Agentique ({action_count} actions d'outils)", expanded=expanded):
        for step in trace:
            step_num = html.escape(str(step.get("step", "?")))
            action = html.escape(str(step.get("action", "tool")))
            args = html.escape(str(step.get("args", "{}")))
            obs_raw = str(step.get("observation", ""))
            obs_preview = obs_raw[:1200] + ("\n... [tronqué]" if len(obs_raw) > 1200 else "")
            obs_escaped = html.escape(obs_preview)

            st.markdown(f"""
            <div class="agent-step-card">
                <div class="agent-step-header">
                    <span class="agent-step-title">Étape {step_num}</span>
                    <span class="agent-tool-tag">OUTIL : {action}</span>
                </div>
                <div class="agent-args-line">args → {args}</div>
                <div class="agent-obs-box">{obs_escaped}</div>
            </div>
            """, unsafe_allow_html=True)


def render_sources_cards(sources: List[Dict[str, Any]], expanded: bool = False):
    """Affiche les sources documentaires PGVector dans un format structuré."""
    if not sources:
        return
    with st.expander(f"📚 {len(sources)} sources documentaires retrouvées (PGVector)", expanded=expanded):
        for src in sources:
            src_type = str(src.get("type", "TEXT")).upper()
            chip_class = f"chip-{src_type.lower()}"
            file_name = html.escape(str(src.get("file", "Document")))
            page = html.escape(str(src.get("page", "?")))
            score = float(src.get("score", 0.0))

            st.markdown(
                f"""
                <div class="source-card-header">
                    <div>
                        <span class="type-chip {chip_class}">{html.escape(src_type)}</span>
                        <span style="margin-left:8px; font-weight:700; color:#f1f5f9;">Page {page}</span>
                        <span style="margin-left:6px; color:#94a3b8; font-size:0.84rem;">• {file_name}</span>
                    </div>
                    <span class="score-pill">Similarité : {score:.4f}</span>
                </div>
                """,
                unsafe_allow_html=True
            )
            if src.get("caption"):
                st.caption(f"📌 {src['caption']}")

            meta = src.get("metadata", {})
            asset_path = meta.get("asset_path")

            if src_type == "IMAGE" and asset_path and os.path.exists(asset_path):
                col_img, col_txt = st.columns([1, 2])
                with col_img:
                    st.image(asset_path, caption=meta.get("image_filename", "Figure"), width="stretch")
                with col_txt:
                    st.markdown(f"**Tags visuels CLIP :** `{meta.get('visual_tags', 'N/A')}`")
                    st.markdown(f"**Description contextuelle :**\n{meta.get('generated_description', src.get('text', ''))}")
            elif src_type == "TABLE":
                st.markdown(src.get("text", src.get("text_snippet", "")))
            else:
                st.markdown(f"> {src.get('text', src.get('text_snippet', ''))}")


def analyze_chat_image(uploaded_file) -> Dict[str, Any]:
    """Sauvegarde la photo envoyée dans le chat et lance l'analyse CLIP + recherche Image-to-Image."""
    upload_dir = ASSETS_DIR / "chat_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{int(time.time() * 1000)}_{Path(uploaded_file.name).name}"
    saved_path = upload_dir / safe_name
    with open(saved_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    clip_proc = get_clip_processor()
    tags = clip_proc.classify_visual_tags(saved_path, top_k=2)
    matches = clip_proc.search_by_image(saved_path, top_k=2)
    return {
        "image_path": str(saved_path),
        "tags": tags,
        "matches": matches,
    }


def render_visual_matches(visual_info: Dict[str, Any], expanded: bool = False):
    """Affiche les résultats d'analyse CLIP (tags zero-shot + schémas similaires)."""
    if not visual_info:
        return
    matches = visual_info.get("matches", [])
    tags = visual_info.get("tags", [])
    with st.expander(f"🖼️ Analyse Visuelle CLIP & {len(matches)} schéma(s) similaire(s)", expanded=expanded):
        if tags:
            st.markdown("**Concepts détectés (CLIP Zero-Shot) :** " + " • ".join(f"`{t}`" for t in tags))
        if not matches:
            st.info("Aucun schéma similaire trouvé dans `image_clip_embeddings`.")
            return
        cols = st.columns(len(matches))
        for idx, res in enumerate(matches):
            with cols[idx]:
                st.markdown(
                    f"""
                    <div class="img-result-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                            <span style="font-weight:700; color:#f8fafc;">Correspondance #{idx + 1}</span>
                            <span class="score-pill">CLIP : {res['similarity_score']:.4f}</span>
                        </div>
                        <div style="font-size:0.82rem; color:#94a3b8;">
                            📄 {html.escape(str(res['source_file']))} • Page {res['page_number']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                img_path = res.get("image_path")
                if img_path and os.path.exists(img_path):
                    st.image(img_path, width="stretch")
                if res.get("caption"):
                    st.caption(f"📌 {res['caption']}")


def process_uploaded_pdf(pdf_path: Path):
    """Exécute l'extraction multimodale et l'indexation PGVector en temps réel."""
    status = st.status(f"⚙️ Indexation de '{pdf_path.name}' en cours...", expanded=True)
    with status:
        st.write("📄 **Phase 1/3** : Analyse du PDF et extraction contextuelle (PyMuPDF)...")
        extractor = PDFMultiModalExtractor(pdf_path=pdf_path)
        nodes, report = extractor.extract()
        st.write(
            f"✓ `{report['total_pages']}` pages • "
            f"`{report['text_chunks']}` paragraphes • "
            f"`{report['tables_extracted']}` tableaux structurés • "
            f"`{report['images_extracted']}` figures isolées"
        )

        st.write("🖼️ **Phase 2/3** : Encodage CLIP ViT-B/32 & classification visuelle zero-shot...")
        clip_proc = get_clip_processor()
        extracted_images = report.get("extracted_images", [])
        page_texts = report.get("page_texts", {})
        enriched_image_nodes = []
        if extracted_images:
            enriched_image_nodes = clip_proc.process_and_index_images(
                extracted_images=extracted_images,
                doc_pages_text=page_texts
            )
            st.write(f"✓ `{len(enriched_image_nodes)}` figures encodées en 512 dimensions et stockées dans `{CLIP_TABLE}`.")
        else:
            st.write("✓ Aucune image raster détectée dans ce document.")

        st.write("🧠 **Phase 3/3** : Calcul des vecteurs denses BGE (384D) & écriture PostgreSQL...")
        final_nodes = [n for n in nodes if n.metadata.get("type") != "image"] + enriched_image_nodes
        indexer = PGVectorIndexer()
        indexer.index_nodes(final_nodes)
        st.write(f"✓ `{len(final_nodes)}` nœuds vectorisés avec succès dans la table `data_{PG_TABLE}`.")

        status.update(label=f"✅ Document '{pdf_path.name}' indexé et prêt à l'interrogation !", state="complete", expanded=False)


# -----------------------------------------------------------------------------
# État Temps Réel des Services
# -----------------------------------------------------------------------------
stats = get_pgvector_stats()
pg_online = "error" not in stats
ollama_online = check_ollama_online()


# -----------------------------------------------------------------------------
# Barre Latérale (Sidebar Professionnelle)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-title">⚡ MAINTiDOC Enterprise</div>
        <p class="sidebar-brand-sub">Plateforme d'Intelligence Technique Industrielle</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-title">📥 Chargement de Document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Importer un nouveau manuel technique (PDF)",
        type=["pdf"],
        help="Téléversez un manuel de maintenance, un schéma mécanique ou un rapport technique."
    )

    existing_pdfs = list(PROJECT_DIR.glob("*.pdf"))
    existing_pdf_names = [p.name for p in existing_pdfs]
    selected_existing = st.selectbox(
        "Ou sélectionner un document déjà présent :",
        options=["-- Aucun --"] + existing_pdf_names,
        index=0
    )

    if st.button("🚀 Lancer l'Indexation PGVector", width="stretch", type="primary"):
        target_path = None
        if uploaded_file is not None:
            target_path = PROJECT_DIR / uploaded_file.name
            with open(target_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        elif selected_existing != "-- Aucun --":
            target_path = PROJECT_DIR / selected_existing

        if target_path:
            process_uploaded_pdf(target_path)
            st.success(f"Indexation finalisée pour '{target_path.name}' !")
            st.rerun()
        else:
            st.warning("Veuillez sélectionner ou importer un document PDF.")

    st.markdown('<div class="sidebar-section-title">⚙️ Configuration du RAG</div>', unsafe_allow_html=True)
    rag_mode = st.radio(
        "Mode d'Orchestration :",
        options=[
            "🤖 Agent LangChain (ReAct & Multi-Outils)",
            "⚡ RAG Direct (LlamaIndex & Dense Search)"
        ],
        index=0,
        help="L'Agent LangChain sélectionne dynamiquement ses outils (BGE texte, CLIP visuel, inspection DB) avant de formuler une réponse fondée."
    )

    top_k = st.slider("Passages Documentaires (Top-K)", min_value=1, max_value=6, value=3)
    filter_type = st.selectbox(
        "Filtre de type de contenu :",
        options=["Tous", "text", "table", "image"],
        format_func=lambda x: {
            "Tous": "🌐 Tous les contenus",
            "text": "📝 Texte documentaire",
            "table": "📊 Tableaux de spécifications",
            "image": "🖼️ Schémas & Figures"
        }.get(x, x)
    )

    if st.session_state.get("messages"):
        st.markdown("")
        if st.button("🗑️ Effacer la conversation", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    e3_selected_user, e3_user_role = "walid.idir", "supervisor"
    if ETAPE3_AVAILABLE:
        st.markdown('<div class="sidebar-section-title">🛡️ Identité &amp; Accès (RBAC)</div>', unsafe_allow_html=True)
        e3_selected_user, e3_user_role = render_etape3_sidebar_rbac()

    st.markdown('<div class="sidebar-section-title">🟢 État des Services Locaux</div>', unsafe_allow_html=True)
    pg_dot = "pulse-dot" if pg_online else "pulse-dot-err"
    pg_cls = "status-state-ok" if pg_online else "status-state-err"
    pg_lbl = "Connecté" if pg_online else "Hors ligne"

    ol_dot = "pulse-dot" if ollama_online else "pulse-dot-err"
    ol_cls = "status-state-ok" if ollama_online else "status-state-err"
    ol_lbl = "Actif" if ollama_online else "Inactif"

    mcp_dot = "pulse-dot" if ETAPE3_AVAILABLE else "pulse-dot-err"
    mcp_cls = "status-state-ok" if ETAPE3_AVAILABLE else "status-state-err"
    mcp_lbl = "Connecté" if ETAPE3_AVAILABLE else "Indisponible"

    mm_dot = "pulse-dot" if MULTIMODAL_V2_AVAILABLE else "pulse-dot-err"
    mm_cls = "status-state-ok" if MULTIMODAL_V2_AVAILABLE else "status-state-err"
    mm_lbl = "Actif" if MULTIMODAL_V2_AVAILABLE else "Indisponible"

    st.markdown(f"""
    <div class="status-panel">
        <div class="status-row">
            <span><span class="{pg_dot}"></span><b>PostgreSQL 16</b> (PGVector)</span>
            <span class="{pg_cls}">{pg_lbl}</span>
        </div>
        <div class="status-row">
            <span><span class="{ol_dot}"></span><b>LLM {html.escape(OLLAMA_MODEL)}</b> (Ollama)</span>
            <span class="{ol_cls}">{ol_lbl}</span>
        </div>
        <div class="status-row">
            <span><span class="pulse-dot"></span><b>CLIP ViT-B/32</b> (512D)</span>
            <span class="status-state-ok">Prêt</span>
        </div>
        <div class="status-row">
            <span><span class="{mm_dot}"></span><b>VLM &amp; Reranker</b> (v1.0)</span>
            <span class="{mm_cls}">{mm_lbl}</span>
        </div>
        <div class="status-row">
            <span><span class="{mcp_dot}"></span><b>LangGraph &amp; MCP</b> (GMAO)</span>
            <span class="{mcp_cls}">{mcp_lbl}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# En-tête Hero & Ruban de Métriques
# -----------------------------------------------------------------------------
total_vecs = stats.get("total", 0)
clip_vecs = stats.get("clip_total", 0)
num_docs = len(stats.get("documents", []))
tables_count = stats.get("by_type", {}).get("table", 0)

env_label = "Système Local Opérationnel" if (pg_online and ollama_online) else "Mode Dégradé (Vérifier Services)"

st.markdown(f"""
<div class="hero-container">
    <div class="hero-top-row">
        <div class="hero-badge">⚡ RAG Multimodal (CLIP &amp; PGVector) • Orchestration LangGraph &amp; MCP</div>
        <div class="hero-env-pill">● {env_label}</div>
    </div>
    <h1 class="hero-title">MAINTiDOC Enterprise</h1>
    <p class="hero-subtitle">
        Plateforme unifiée d'intelligence documentaire et de maintenance industrielle : interrogation augmentée (RAG),
        recherche visuelle CLIP et gestion sécurisée des tickets GMAO sous contrôle humain.
    </p>
    <div class="kpi-grid">
        <div class="kpi-card" style="--kpi-accent: #6366f1;">
            <div class="kpi-value">{num_docs}</div>
            <div class="kpi-label">Documents Indexés</div>
        </div>
        <div class="kpi-card" style="--kpi-accent: #06b6d4;">
            <div class="kpi-value">{total_vecs}</div>
            <div class="kpi-label">Fragments Vectorisés (PGVector)</div>
        </div>
        <div class="kpi-card" style="--kpi-accent: #10b981;">
            <div class="kpi-value">{tables_count}</div>
            <div class="kpi-label">Tableaux Techniques</div>
        </div>
        <div class="kpi-card" style="--kpi-accent: #f59e0b;">
            <div class="kpi-value">{clip_vecs}</div>
            <div class="kpi-label">Schémas Vectorisés (CLIP)</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Navigation Principale par Onglets
# -----------------------------------------------------------------------------
tab_agent, tab_multimodal, tab_etape3, tab_clip, tab_explorer, tab_monitoring = st.tabs([
    "💬 Assistant & Q&A",
    "🔬 VLM & Reranker",
    "🛠️ Tickets & GMAO (MCP)",
    "🎯 Recherche CLIP",
    "📑 Figures & Tableaux",
    "📊 Base Vectorielle"
])

# =============================================================================
# Onglet 2 : VLM, Reranker Adapté & Sorties Structurées Pydantic
# =============================================================================
with tab_multimodal:
    if MULTIMODAL_V2_AVAILABLE:
        render_multimodal_workspace()
    else:
        st.error(f"Module VLM & Reranker indisponible : {_MULTIMODAL_V2_ERROR}")

# =============================================================================
# Onglet 3 : Orchestration Agentique LangGraph & Serveur MCP GMAO
# =============================================================================
with tab_etape3:
    if ETAPE3_AVAILABLE:
        render_etape3_workspace(selected_user=e3_selected_user, user_role=e3_user_role)
    else:
        st.error(f"Module GMAO & MCP indisponible : {_ETAPE3_IMPORT_ERROR}")


# =============================================================================
# Onglet 1 : Assistant Intelligent & Q&A
# =============================================================================
with tab_agent:
    st.markdown("##### 💡 Suggestions de questions techniques")
    col_q1, col_q2, col_q3 = st.columns(3)
    sample_q = None
    with col_q1:
        if st.button("🔧 Vidange huile compresseur", width="stretch"):
            sample_q = "Quelle est la periodicite de vidange de l'huile du compresseur et quelle reference d'huile utiliser ?"
    with col_q2:
        if st.button("🔩 Couples de serrage mécanique", width="stretch"):
            sample_q = "Quels sont les couples de serrage pour la culasse et le flasque ?"
    with col_q3:
        if st.button("📐 Attention Transformer & Formule", width="stretch"):
            sample_q = "Quelle est la formule de la Scaled Dot-Product Attention et comment est-elle calculee ?"

    # Historique de conversation
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Conteneur dédié aux échanges pour garantir que la barre de saisie reste en bas
    chat_container = st.container()

    with chat_container:
        if not st.session_state.messages:
            st.info(
                "👋 Posez une question, joignez une photo (trombone 📎) ou cliquez sur une suggestion "
                "pour interroger vos manuels techniques (texte, tableaux et schémas)."
            )
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg.get("image_path") and os.path.exists(msg["image_path"]):
                    st.image(msg["image_path"], width=320)

                if msg.get("visual_info"):
                    render_visual_matches(msg["visual_info"], expanded=False)

                if msg.get("agentic") and msg.get("trace"):
                    tools_count = len(msg.get("tools") or msg["trace"])
                    render_agent_trace(msg["trace"], tools_count, expanded=False)

                st.markdown(msg["content"])

                if msg.get("sources"):
                    render_sources_cards(msg["sources"], expanded=False)

    # Champ de saisie positionné en bas sous les messages (texte + photo)
    chat_submission = st.chat_input(
        "Posez votre question technique ou joignez une photo...",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
    )

    user_text = ""
    uploaded_photos = []
    if sample_q:
        user_text = sample_q
    elif chat_submission:
        user_text = (chat_submission.text or "").strip()
        uploaded_photos = list(chat_submission.files or [])

    if user_text or uploaded_photos:
        saved_image_path = None
        visual_info = None
        effective_query = user_text

        with chat_container:
            with st.chat_message("user"):
                if uploaded_photos:
                    with st.spinner("🖼️ Analyse visuelle CLIP de la photo envoyée..."):
                        visual_info = analyze_chat_image(uploaded_photos[0])
                        saved_image_path = visual_info["image_path"]
                    st.image(saved_image_path, width=320)

                display_text = user_text or "📷 Photo envoyée pour identification et analyse dans les manuels techniques."
                st.markdown(display_text)

            st.session_state.messages.append({
                "role": "user",
                "content": display_text,
                "image_path": saved_image_path,
            })

            # Enrichir la requête avec le contexte visuel CLIP si une photo est jointe
            if visual_info:
                tags_str = ", ".join(visual_info.get("tags", []))
                top_matches = visual_info.get("matches", [])
                match_ctx = ""
                if top_matches:
                    best = top_matches[0]
                    match_ctx = (
                        f"Schéma le plus proche dans PGVector : '{best.get('source_file')}' "
                        f"(Page {best.get('page_number')}, similarité CLIP {best.get('similarity_score', 0):.3f}). "
                        f"Légende : {best.get('caption') or 'N/A'}. "
                        f"Description : {str(best.get('generated_description', ''))[:400]}"
                    )
                base_q = user_text or "Identifie cet équipement ou schéma à partir des manuels techniques et explique son rôle."
                effective_query = (
                    f"{base_q}\n\n"
                    f"[Contexte photo uploadée par l'utilisateur — Tags CLIP : {tags_str}. {match_ctx}]"
                )

            with st.chat_message("assistant"):
                if visual_info:
                    render_visual_matches(visual_info, expanded=True)

                if rag_mode.startswith("🤖"):
                    with st.spinner("🤖 L'Agent LangChain analyse la demande et sélectionne les outils PGVector..."):
                        try:
                            agent = get_agentic_orchestrator()
                            result = agent.run(effective_query)
                            answer = result.get("answer", "")
                            trace = result.get("trace", [])
                            tools_exec = result.get("tools_executed", [])

                            render_agent_trace(trace, len(tools_exec), expanded=True)
                            st.markdown(answer)

                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": answer,
                                "trace": trace,
                                "tools": tools_exec,
                                "visual_info": visual_info,
                                "agentic": True
                            })
                        except Exception as e:
                            st.error(f"Erreur Agentique : {e}")
                else:
                    with st.spinner("⚡ Recherche directe dans PGVector & Génération factuelle par Qwen..."):
                        try:
                            rag_pipe = get_rag_pipeline()
                            selected_type = None if filter_type == "Tous" else filter_type
                            result = rag_pipe.ask(query=effective_query, top_k=top_k, node_type=selected_type)

                            answer = result.get("answer", "")
                            sources = result.get("sources", [])

                            st.markdown(answer)
                            render_sources_cards(sources, expanded=False)

                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                                "visual_info": visual_info,
                                "agentic": False
                            })
                        except Exception as e:
                            st.error(f"Erreur lors de la génération RAG : {e}")


# =============================================================================
# Onglet 2 : Recherche Visuelle Zero-Shot CLIP (Text-to-Image)
# =============================================================================
with tab_clip:
    st.subheader("🎯 Recherche Visuelle Text-to-Image avec CLIP (512D)")
    st.markdown(
        "Interrogez directement l'espace vectoriel d'images stocké dans la table PostgreSQL `image_clip_embeddings`. "
        "Le modèle **CLIP** projette votre description textuelle et les pixels des schémas dans un même espace sémantique."
    )

    c_col1, c_col2 = st.columns([3, 1])
    with c_col1:
        clip_query = st.text_input(
            "Décrivez visuellement le schéma recherché :",
            value="schéma compresseur industriel et moteur électrique",
            help="Exemples: 'transformer model architecture diagram', 'circuit de lubrification', 'scaled dot-product attention'"
        )
    with c_col2:
        clip_top = st.number_input("Nombre de figures max :", min_value=1, max_value=6, value=2)

    col_v1, col_v2, col_v3 = st.columns(3)
    if col_v1.button("🖼️ Schéma Compresseur à Vis", width="stretch"):
        clip_query = "industrial screw compressor mechanical flow and piping schematic"
    if col_v2.button("📐 Architecture Transformer", width="stretch"):
        clip_query = "transformer model architecture diagram with encoder and decoder blocks"
    if col_v3.button("🔍 Mécanisme Attention", width="stretch"):
        clip_query = "scaled dot-product attention and multi-head attention mechanism diagram"

    if st.button("🔍 Exécuter la Recherche Visuelle CLIP", type="primary"):
        with st.spinner("Calcul du vecteur CLIP de la requête & interrogation cosinus dans PGVector..."):
            try:
                clip_proc = get_clip_processor()
                results = clip_proc.search_images_clip(query=clip_query, top_k=int(clip_top))

                if not results:
                    st.info("Aucune figure ne correspond à cette description visuelle.")
                else:
                    st.success(f"{len(results)} figure(s) identifiée(s) avec succès via distance cosinus !")
                    cols = st.columns(len(results))
                    for idx, res in enumerate(results):
                        with cols[idx]:
                            st.markdown(f"""
                            <div class="img-result-card">
                                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                                    <span style="font-weight:700; color:#f8fafc;">Figure #{idx + 1}</span>
                                    <span class="score-pill">CLIP : {res['similarity_score']:.4f}</span>
                                </div>
                                <div style="font-size:0.82rem; color:#94a3b8;">
                                    📄 {html.escape(str(res['source_file']))} • Page {res['page_number']}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            img_path = res.get("image_path")
                            if img_path and os.path.exists(img_path):
                                st.image(img_path, width="stretch")

                            if res.get("caption"):
                                st.markdown(f"**Légende :** *{res['caption']}*")
                            if res.get("visual_tags"):
                                st.caption(f"🏷️ **Tags Zero-Shot :** {res['visual_tags']}")
                            with st.expander("Voir la description technique générée"):
                                st.write(res.get("generated_description", "N/A"))
            except Exception as e:
                st.error(f"Erreur recherche CLIP : {e}")


# =============================================================================
# Onglet 3 : Galerie des Figures & Tableaux
# =============================================================================
with tab_explorer:
    st.subheader("📑 Galerie des Schémas et Tableaux Extraits")
    sub_t1, sub_t2 = st.tabs(["🖼️ Galerie des Schémas Techniques", "📊 Tableaux Structurés Markdown"])

    with sub_t1:
        images_found = list(IMAGES_DIR.glob("*.*"))
        if not images_found:
            st.info("Aucune figure extraite pour le moment.")
        else:
            st.caption(f"Total : {len(images_found)} figures sauvegardées dans `{IMAGES_DIR.name}` :")
            img_cols = st.columns(3)
            for idx, img_p in enumerate(images_found):
                with img_cols[idx % 3]:
                    st.image(str(img_p), caption=img_p.name, width="stretch")

    with sub_t2:
        tables_found = list(TABLES_DIR.glob("*.md"))
        if not tables_found:
            st.info("Aucun tableau extrait pour le moment.")
        else:
            st.caption(f"Total : {len(tables_found)} tableaux convertis en Markdown structuré :")
            for tbl_p in tables_found:
                with st.expander(f"📋 {tbl_p.name}"):
                    with open(tbl_p, "r", encoding="utf-8") as tf:
                        st.markdown(tf.read())


# =============================================================================
# Onglet 4 : Monitoring de la Base Vectorielle
# =============================================================================
with tab_monitoring:
    st.subheader("📊 Monitoring Technique de la Base PostgreSQL PGVector")

    m_col1, m_col2 = st.columns([1, 1])

    with m_col1:
        st.markdown("#### Répartition par Type d'Élément")
        by_type = stats.get("by_type", {})
        if by_type:
            rows_html = "".join(
                f'<div class="monitor-row"><span><b>{html.escape(str(t_name).upper())}</b> '
                f'<span style="color:#94a3b8; font-size:0.78rem;">(data_{html.escape(PG_TABLE)})</span></span>'
                f'<span class="monitor-badge">{count} vecteurs</span></div>'
                for t_name, count in by_type.items()
            )
            st.markdown(f'<div class="monitor-card">{rows_html}</div>', unsafe_allow_html=True)
        else:
            st.info("Aucune statistique disponible.")

    with m_col2:
        st.markdown("#### Documents Déposés")
        docs = stats.get("documents", [])
        if docs:
            docs_html = "".join(
                f'<div class="monitor-row"><span>📄 <b>{html.escape(str(d["doc_name"]))}</b></span>'
                f'<span class="monitor-badge">{d["count"]} fragments</span></div>'
                for d in docs
            )
            st.markdown(f'<div class="monitor-card">{docs_html}</div>', unsafe_allow_html=True)
        else:
            st.info("Aucun document chargé.")

    st.markdown("---")
    st.markdown("#### Schémas des Tables PostgreSQL")
    st.code(f"""
-- Table Principale LlamaIndex (Embeddings BGE 384D)
CREATE TABLE data_{PG_TABLE} (
    id VARCHAR PRIMARY KEY,
    text TEXT,
    metadata_ JSONB,
    node_id VARCHAR,
    embedding vector(384)
);

-- Table Multimodale Dédiée aux Images (Vecteurs CLIP 512D)
CREATE TABLE {CLIP_TABLE} (
    id SERIAL PRIMARY KEY,
    image_filename VARCHAR(255) UNIQUE,
    image_path TEXT NOT NULL,
    source_file VARCHAR(255) NOT NULL,
    page_number INT NOT NULL,
    dimensions VARCHAR(50),
    caption TEXT,
    visual_tags TEXT,
    generated_description TEXT NOT NULL,
    clip_embedding vector(512) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
    """, language="sql")
