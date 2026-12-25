"""
Pipeline RAG Multimodal avec Fusion (RRF), Reranker Adapté & Sorties Structurées Pydantic
— PROJET MAINTiDOC (Partie 3 / Livrable L2.2)

Combine :
  1. Analyse visuelle d'une photographie (VLM Ollama ou CLIP Zero-Shot + contrôle qualité)
  2. Recherche dense (Bi-Encoder `BAAI/bge-small-en-v1.5`) + Recherche lexicale/métadonnées
     fusionnées via Reciprocal Rank Fusion (RRF)
  3. Reranking configurable :
       - "none"      : sans reranker (bi-encoder + RRF seul)
       - "base"      : reranker pré-entraîné (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`)
       - "finetuned" : reranker adapté MAINTiDOC (`models/maintidoc-reranker-v1/`)
  4. Génération factuelle sourcée (Ollama `qwen2.5:1.5b` si actif, sinon synthèse structurée)
     strictement validée par `MultimodalRAGResponse` (Pydantic v2), incluant citations,
     confiance, incertitudes et demande explicite de clarification en cas d'ambiguïté.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset_builder import KNOWLEDGE_UNITS
from multimodal_config import (
    BASE_RERANKER_MODEL_NAME,
    BIENCODER_MODEL_NAME,
    FINETUNED_RERANKER_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_TEXT_MODEL,
)
from schemas import DocumentCitation, ImageAnalysisResult, MultimodalRAGResponse
from vlm_analyzer import VLMImageAnalyzer


class MultimodalRerankedRAG:
    """Pipeline RAG multimodal complet avec fusion RRF, reranker versionné et sortie Pydantic."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.biencoder = SentenceTransformer(BIENCODER_MODEL_NAME, local_files_only=True)
        except Exception:
            self.biencoder = SentenceTransformer(BIENCODER_MODEL_NAME)
        self.vlm = VLMImageAnalyzer()
        self._rerankers: Dict[str, Tuple[Any, Any]] = {}
        self._synthesis_cache: Dict[Tuple[str, str], str] = {}

        # Corpus technique en mémoire (base vérifiée + extraits Partie 1)
        self.corpus: List[Dict[str, Any]] = list(KNOWLEDGE_UNITS)
        self.corpus_embeddings = self.biencoder.encode(
            [u["passage"] for u in self.corpus],
            normalize_embeddings=True,
        )

    def _get_reranker(self, mode: Literal["base", "finetuned"]) -> Tuple[Any, Any]:
        if mode in self._rerankers:
            return self._rerankers[mode]
        if mode == "finetuned" and FINETUNED_RERANKER_DIR.exists():
            model_ref = str(FINETUNED_RERANKER_DIR)
        else:
            model_ref = BASE_RERANKER_MODEL_NAME
        try:
            tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_ref, local_files_only=True).to(self.device)
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_ref)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_ref).to(self.device)
        mdl.eval()
        self._rerankers[mode] = (tok, mdl)
        return tok, mdl

    @staticmethod
    def _lexical_overlap_score(query: str, passage: str) -> float:
        q_tokens = set(re.findall(r"[a-zA-Z0-9éèêëàâîïôùûç\-]{3,}", query.lower()))
        p_tokens = set(re.findall(r"[a-zA-Z0-9éèêëàâîïôùûç\-]{3,}", passage.lower()))
        if not q_tokens:
            return 0.0
        return len(q_tokens & p_tokens) / len(q_tokens)

    def retrieve_and_fuse(
        self,
        query: str,
        image_analysis: Optional[ImageAnalysisResult] = None,
        candidate_k: int = 8,
    ) -> List[Dict[str, Any]]:
        """
        Fusionne le classement dense (Bi-Encoder), le classement lexical (références pièces)
        et le contexte visuel VLM/CLIP via Reciprocal Rank Fusion (RRF, k=60).
        """
        effective_q = query.strip()
        if image_analysis and not image_analysis.is_ambiguous:
            effective_q = (
                f"{effective_q} | {image_analysis.equipment_family} "
                f"{' '.join(image_analysis.detected_components)}"
            ).strip()

        q_emb = self.biencoder.encode([effective_q], normalize_embeddings=True)[0]
        dense_scores = (self.corpus_embeddings @ q_emb).tolist()
        lex_scores = [self._lexical_overlap_score(effective_q, u["passage"]) for u in self.corpus]

        dense_ranks = {
            idx: rank
            for rank, idx in enumerate(np.argsort(dense_scores)[::-1], start=1)
        }
        lex_ranks = {
            idx: rank
            for rank, idx in enumerate(np.argsort(lex_scores)[::-1], start=1)
        }

        fused: List[Dict[str, Any]] = []
        for idx, unit in enumerate(self.corpus):
            rrf = (1.0 / (60 + dense_ranks[idx])) + (0.8 / (60 + lex_ranks[idx]))
            # Bonus modéré si la famille détectée sur la photo correspond exactement
            if image_analysis and not image_analysis.is_ambiguous:
                if unit["family"].lower() in image_analysis.equipment_family.lower():
                    rrf += 0.012
            fused.append(
                {
                    "unit": unit,
                    "dense_score": float(dense_scores[idx]),
                    "rrf_score": float(rrf),
                }
            )

        fused.sort(key=lambda x: x["rrf_score"], reverse=True)
        return fused[:candidate_k]

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        mode: Literal["none", "base", "finetuned"] = "finetuned",
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        if mode == "none" or not candidates:
            for c in candidates:
                c["rerank_score"] = None
            return candidates[:top_k]

        tokenizer, model = self._get_reranker(mode)
        queries = [query] * len(candidates)
        passages = [c["unit"]["passage"] for c in candidates]
        with torch.no_grad():
            enc = tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=160,
                return_tensors="pt",
            ).to(self.device)
            logits = model(**enc).logits.squeeze(-1).cpu().numpy().tolist()
            probs = torch.sigmoid(torch.tensor(logits if isinstance(logits, list) else [logits])).tolist()

        for c, prob in zip(candidates, probs):
            c["rerank_score"] = round(float(prob), 4)

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_k]

    def _try_ollama_synthesis(
        self,
        query: str,
        citations: List[DocumentCitation],
        image_analysis: Optional[ImageAnalysisResult],
        followup_instruction: Optional[str] = None,
    ) -> Optional[str]:
        """Synthèse rapide (~1.5–3s CPU) style LLM conversationnel via Ollama `/api/chat`."""
        cache_key = (query.strip().lower(), (followup_instruction or "").strip().lower())
        if not image_analysis and cache_key in self._synthesis_cache:
            return self._synthesis_cache[cache_key]

        try:
            # Dédupliquer les extraits et ne garder que le meilleur (ou top 2) pour réduire le temps CPU
            unique_citations: List[DocumentCitation] = []
            seen_excerpts = set()
            for c in citations:
                if c.excerpt not in seen_excerpts:
                    seen_excerpts.add(c.excerpt)
                    unique_citations.append(c)
            limit = 1 if (unique_citations and (unique_citations[0].rerank_score or 0.0) >= 0.88) else 2
            selected_citations = unique_citations[:limit]

            ctx_lines = [
                f"[{c.source_file}, p.{c.page_number}] {c.excerpt}"
                for c in selected_citations
            ]
            img_txt = f"\nPhoto : {image_analysis.equipment_family}" if image_analysis else ""

            if followup_instruction:
                system_prompt = (
                    "Tu es MAINTiDOC, ingénieur pédagogue. Réexplique en français très simple et fluide, "
                    "sans dire Bonjour. Donne une phrase claire puis 3 puces courtes en **gras** expliquant chaque "
                    "terme technique (couple N·m = force de serrage clé dynamométrique, M16 = diamètre 16 mm, "
                    "Classe 10.9 = solidité acier, MoS2 = graisse anti-grippage). 100% fidèle à la source."
                )
                user_prompt = (
                    f"Sujet : {query}{img_txt}\n"
                    "Source :\n" + "\n".join(ctx_lines)
                )
                max_tokens = 260
            else:
                system_prompt = (
                    "Tu es MAINTiDOC, assistant IA expert en maintenance industrielle (style ChatGPT). "
                    "Réponds directement en français naturel et fluide : commence par une phrase complète donnant "
                    "la réponse principale, puis liste en 2 ou 3 puces courtes les détails utiles de la source "
                    "(en mettant les noms des caractéristiques et valeurs clés en **gras**). "
                    "Aucune invention, aucun ordre de pilotage machine."
                )
                user_prompt = (
                    f"Question : {query}{img_txt}\n"
                    "Source :\n" + "\n".join(ctx_lines)
                )
                max_tokens = 200

            payload = {
                "model": OLLAMA_TEXT_MODEL,
                "keep_alive": "30m",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.2 if followup_instruction else 0.1,
                    "num_ctx": 1024,
                    "num_predict": max_tokens,
                    "num_thread": 6,
                },
            }
            req = urllib.request.Request(
                f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ans = str((data.get("message") or {}).get("content", "")).strip()
            if ans and not image_analysis:
                if len(self._synthesis_cache) > 128:
                    self._synthesis_cache.clear()
                self._synthesis_cache[cache_key] = ans
            return ans if ans else None
        except Exception:
            return None

    def answer(
        self,
        query: str = "",
        image_path: Optional[str | Path] = None,
        reranker_mode: Literal["none", "base", "finetuned"] = "finetuned",
        top_k: int = 3,
        use_ollama: bool = True,
        followup_instruction: Optional[str] = None,
    ) -> MultimodalRAGResponse:
        """Exécute le pipeline multimodal complet et retourne un `MultimodalRAGResponse` Pydantic."""
        t0 = time.perf_counter()
        clean_q = (query or "").strip()

        image_analysis: Optional[ImageAnalysisResult] = None
        if image_path is not None:
            image_analysis = self.vlm.analyze_image(image_path, user_hint=clean_q)

        # Cas 1 : Photo hors périmètre (même avec légende) ou photo ambiguë sans question précise
        is_oos_photo = bool(image_analysis and "hors périmètre" in image_analysis.equipment_family.lower())
        if image_analysis and image_analysis.is_ambiguous and (is_oos_photo or len(clean_q) < 12):
            clarif_msg = (
                "L'analyse visuelle de la photographie présente une ambiguïté — "
                + " ".join(image_analysis.clarification_questions)
            )
            return MultimodalRAGResponse(
                query=clean_q or "[Photographie soumise sans texte]",
                answer=clarif_msg,
                citations=[],
                confidence=round(image_analysis.confidence_score, 4),
                uncertainty_notes=[
                    "Confiance visuelle insuffisante pour un diagnostic documentaire fiable.",
                    "Aucune procédure de maintenance n'est recommandée sans confirmation de l'équipement.",
                ],
                needs_clarification=True,
                clarification_request=clarif_msg,
                image_analysis=image_analysis,
                reranker_mode=reranker_mode,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        effective_query = clean_q
        if not effective_query and image_analysis:
            effective_query = (
                f"Spécifications et maintenance pour {image_analysis.equipment_family} "
                f"({' '.join(image_analysis.detected_components)})"
            )

        rerank_query = effective_query
        if image_analysis and not image_analysis.is_ambiguous:
            comps = ", ".join(image_analysis.detected_components)
            rerank_query = f"{effective_query} — {image_analysis.equipment_family}" + (f" ({comps})" if comps else "")

        candidates = self.retrieve_and_fuse(effective_query, image_analysis=image_analysis, candidate_k=5)
        ranked = self.rerank(rerank_query, candidates, mode=reranker_mode, top_k=top_k)

        citations = [
            DocumentCitation(
                source_file=c["unit"]["source_file"],
                page_number=int(c["unit"]["page"]),
                content_type=c["unit"]["type"],
                excerpt=c["unit"]["passage"],
                retrieval_score=round(c["dense_score"], 4),
                rerank_score=c.get("rerank_score"),
            )
            for c in ranked
        ]

        top_score = (
            citations[0].rerank_score
            if (citations and citations[0].rerank_score is not None)
            else (citations[0].retrieval_score if citations else 0.0)
        )

        uncertainty_notes: List[str] = [
            "L'assistant fournit une aide documentaire uniquement : toute intervention doit être validée par un technicien habilité."
        ]
        needs_clarification = False
        clarification_request: Optional[str] = None

        if image_analysis and image_analysis.is_ambiguous:
            needs_clarification = True
            clarification_request = " ".join(image_analysis.clarification_questions)
            uncertainty_notes.append(
                f"Ambiguïté visuelle détectée ({image_analysis.confidence_score:.0%}) : réponse appuyée principalement sur la question textuelle."
            )

        if top_score < 0.35:
            needs_clarification = True
            clarification_request = (
                "Les passages retrouvés ont un faible score de pertinence. "
                "Pouvez-vous préciser l'équipement cible (COMP-01, PUMP-02, MOT-03) ou la pièce concernée ?"
            )
            uncertainty_notes.append(f"Score de pertinence maximal faible ({top_score:.2f}).")

        answer_text = (
            self._try_ollama_synthesis(
                effective_query,
                citations,
                image_analysis,
                followup_instruction=followup_instruction,
            )
            if (use_ollama and not needs_clarification)
            else None
        )
        if not answer_text:
            top_c = citations[0] if citations else None
            if top_c:
                answer_text = (
                    f"D'après **{top_c.source_file}** (Page {top_c.page_number}) :\n\n"
                    f"{top_c.excerpt}"
                )
            else:
                answer_text = "Aucun passage pertinent trouvé dans la base documentaire."

        confidence = float(top_score)
        if image_analysis:
            confidence = 0.65 * confidence + 0.35 * image_analysis.confidence_score
        confidence = round(min(max(confidence, 0.0), 1.0), 4)

        return MultimodalRAGResponse(
            query=effective_query,
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            uncertainty_notes=uncertainty_notes,
            needs_clarification=needs_clarification,
            clarification_request=clarification_request,
            image_analysis=image_analysis,
            reranker_mode=reranker_mode,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
