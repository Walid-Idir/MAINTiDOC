"""
Composant UI Réutilisable — PROJET MAINTiDOC Enterprise
Interface V2 : Analyse Photo VLM/CLIP, Reranker Fine-Tuné, Sorties Structurées Pydantic & Benchmark
"""

from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path

import streamlit as st

PARTIE3_DIR = Path(__file__).resolve().parent
if str(PARTIE3_DIR) not in sys.path:
    sys.path.append(str(PARTIE3_DIR))

from multimodal_config import (
    DATA_DIR,
    DATASET_STATS_PATH,
    FINETUNED_RERANKER_DIR,
    METRICS_REPORT_JSON,
    MODEL_CARD_PATH,
)
from multimodal_rag import MultimodalRerankedRAG


@st.cache_resource(show_spinner="Chargement du pipeline RAG Multimodal & Reranker...")
def _get_multimodal_pipeline() -> MultimodalRerankedRAG:
    return MultimodalRerankedRAG()


def render_multimodal_workspace() -> None:
    """Rend l'espace complet VLM + Reranker + Sorties Pydantic + Benchmark."""
    sub_qa, sub_bench = st.tabs(
        [
            "📷 Analyse Photo & RAG Structuré (Pydantic)",
            "📈 Benchmark Reranker (nDCG@5 & MRR@10)",
        ]
    )

    # ------------------------------------------------------------------
    # Sous-onglet 1 : Interrogation Texte + Photo avec Reranker & Pydantic
    # ------------------------------------------------------------------
    with sub_qa:
        col_left, col_right = st.columns([1.15, 1.0])

        with col_left:
            uploaded_img = st.file_uploader(
                "Photographie d'équipement ou schéma technique (optionnel) :",
                type=["png", "jpg", "jpeg", "webp"],
                key="mm_photo_upload",
            )
            if uploaded_img is not None:
                st.image(uploaded_img, caption=uploaded_img.name, width=320)

        with col_right:
            reranker_options = {
                "finetuned": "🚀 Reranker adapté MAINTiDOC (v1.0.0)",
                "base": "⚖️ Reranker initial (mmarco-mMiniLMv2)",
                "none": "🔹 Sans reranker (Bi-Encoder BGE seul)",
            }
            reranker_mode = st.selectbox(
                "Configuration de Reranking :",
                options=list(reranker_options.keys()),
                format_func=lambda k: reranker_options[k],
                key="mm_reranker_mode",
            )
            top_k = st.slider("Nombre de citations (Top-K) :", 1, 5, 3, key="mm_top_k")
            use_ollama = st.toggle("Synthèse fluide avec Ollama (qwen2.5:1.5b)", value=False, key="mm_use_ollama")

        st.markdown("##### 💡 Exemples rapides")
        q1, q2, q3 = st.columns(3)
        preset = None
        with q1:
            if st.button("🔧 Couple culasse HP (CPX-450)", width="stretch", key="mm_ex1"):
                preset = "Quel couple dynamométrique et quelle graisse appliquer sur les vis M16 de la culasse HP ?"
        with q2:
            if st.button("💧 Fluide & filtre PUMP-02", width="stretch", key="mm_ex2"):
                preset = "Quel fluide hydraulique et quelle finesse de filtration retour utiliser sur PUMP-02 ?"
        with q3:
            if st.button("⚡ Seuils vibratoires MOT-03", width="stretch", key="mm_ex3"):
                preset = "À partir de quel seuil vibratoire ISO 10816-3 arrêter le moteur MOT-03 ?"

        with st.form("mm_query_form", clear_on_submit=False):
            query_text = st.text_input(
                "Question technique (texte seul ou combiné avec la photo) :",
                value=preset or "",
                placeholder="Ex: Quelle huile utiliser pour la vidange du compresseur et tous les combien d'heures ?",
                key="mm_query_text",
            )
            run_btn = st.form_submit_button("🔬 Analyser & Répondre (Sortie Pydantic)", type="primary")

        final_q = preset if preset else (query_text if run_btn else None)

        if final_q is not None or (run_btn and uploaded_img is not None):
            img_saved = None
            if uploaded_img is not None:
                up_dir = DATA_DIR / "ui_uploads"
                up_dir.mkdir(parents=True, exist_ok=True)
                img_saved = up_dir / f"{int(time.time() * 1000)}_{Path(uploaded_img.name).name}"
                img_saved.write_bytes(uploaded_img.getbuffer())

            with st.spinner("Exécution de l'analyse visuelle, fusion RRF et reranking..."):
                pipe = _get_multimodal_pipeline()
                resp = pipe.answer(
                    query=final_q or "",
                    image_path=img_saved,
                    reranker_mode=reranker_mode,
                    top_k=top_k,
                    use_ollama=use_ollama,
                )

            # Affichage de l'analyse visuelle si photo fournie
            if resp.image_analysis is not None:
                ia = resp.image_analysis
                if ia.is_ambiguous:
                    st.warning(f"⚠️ **Ambiguïté visuelle détectée** — {ia.visual_summary}")
                else:
                    st.success(f"🖼️ **Analyse visuelle ({ia.model_used})** — {ia.visual_summary}")

            if resp.needs_clarification and resp.clarification_request:
                st.warning(f"❓ **Demande de clarification :** {resp.clarification_request}")

            # Métriques clés de la réponse
            m1, m2, m3 = st.columns(3)
            m1.metric("Confiance estimée", f"{resp.confidence:.1%}")
            m2.metric("Mode Reranker", resp.reranker_mode)
            m3.metric("Latence observée", f"{resp.latency_ms:.0f} ms")

            st.markdown("#### ✅ Réponse documentaire sourcée")
            st.markdown(resp.answer)

            if resp.uncertainty_notes:
                with st.expander("⚠️ Notes d'incertitude & limites", expanded=False):
                    for note in resp.uncertainty_notes:
                        st.markdown(f"- {note}")

            if resp.citations:
                st.markdown("#### 📚 Citations vérifiables (avant / après Reranking)")
                for idx, c in enumerate(resp.citations, start=1):
                    rr_txt = f" • Rerank : `{c.rerank_score:.4f}`" if c.rerank_score is not None else ""
                    st.markdown(
                        f"**#{idx} — `{c.source_file}` (Page {c.page_number}, `{c.content_type.upper()}`)** "
                        f"• Bi-Encoder : `{c.retrieval_score:.4f}`{rr_txt}"
                    )
                    st.markdown(f"> {c.excerpt}")

            with st.expander("🧾 Sortie structurée Pydantic (`MultimodalRAGResponse` JSON)", expanded=False):
                st.json(resp.model_dump())

    # ------------------------------------------------------------------
    # Sous-onglet 2 : Benchmark Comparatif (nDCG@5 & MRR@10)
    # ------------------------------------------------------------------
    with sub_bench:
        st.subheader("📈 Évaluation Comparative du Reranker (`nDCG@5` & `MRR@10`)")
        if METRICS_REPORT_JSON.exists():
            report = json.loads(METRICS_REPORT_JSON.read_text(encoding="utf-8"))
            deltas = report.get("deltas_finetuned", {})

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Requêtes benchmark", str(report.get("benchmark_queries", 0)))
            d2.metric("Gain nDCG@5 vs Sans", f"{deltas.get('ndcg_at_5_vs_none', 0):+.4f}")
            d3.metric("Gain MRR@10 vs Sans", f"{deltas.get('mrr_at_10_vs_none', 0):+.4f}")
            d4.metric("Gain nDCG@5 vs Initial", f"{deltas.get('ndcg_at_5_vs_base', 0):+.4f}")

            st.markdown("#### Tableau des résultats observés")
            st.dataframe(report.get("results", []), width="stretch", hide_index=True)

            # Bar chart comparatif simple
            chart_data = {
                r["config_id"]: {"nDCG@5": r["ndcg_at_5"], "MRR@10": r["mrr_at_10"]}
                for r in report.get("results", [])
            }
            st.bar_chart(chart_data)
        else:
            st.info("Exécutez `train_reranker.py` puis `evaluate_reranker.py` pour générer le rapport comparatif.")

        col_ds, col_mc = st.columns(2)
        with col_ds:
            st.markdown("#### 📦 Jeu de données d'adaptation vérifié")
            if DATASET_STATS_PATH.exists():
                st.json(json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8")))
        with col_mc:
            st.markdown("#### 🏷️ Fiche du Reranker Versionné")
            if MODEL_CARD_PATH.exists():
                st.json(json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8")))
            elif not FINETUNED_RERANKER_DIR.exists():
                st.caption("Modèle adapté non encore généré.")
