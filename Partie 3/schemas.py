"""
Schémas de Sorties Structurées Pydantic v2 — PROJET MAINTiDOC (Partie 3 / Livrable L2.2)

Garantit que toute réponse multimodale (texte + photographie) comporte :
  - une réponse factuelle structurée,
  - des citations vérifiables (fichier, page, extrait, score avant/après reranking),
  - un indicateur de confiance et des notes d'incertitude explicites,
  - une demande de clarification structurée en cas d'ambiguïté visuelle ou documentaire.
"""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class DocumentCitation(BaseModel):
    source_file: str = Field(..., description="Nom du document source vérifiable.")
    page_number: int = Field(default=1, ge=1, description="Numéro de page dans le document.")
    content_type: Literal["text", "table", "image"] = Field(
        default="text", description="Modalité du passage cité."
    )
    excerpt: str = Field(..., description="Extrait pertinent issu du document.")
    retrieval_score: float = Field(..., description="Score initial (bi-encoder / fusion RRF).")
    rerank_score: Optional[float] = Field(
        default=None, description="Score après passage dans le reranker Cross-Encoder."
    )


class ImageAnalysisResult(BaseModel):
    model_used: str = Field(..., description="Modèle VLM ou CLIP utilisé pour analyser la photo.")
    equipment_family: str = Field(..., description="Famille d'équipement identifiée.")
    detected_components: List[str] = Field(
        default_factory=list, description="Composants ou éléments visibles détectés."
    )
    observed_anomalies: List[str] = Field(
        default_factory=list, description="Indices visuels d'anomalie ou points de vigilance."
    )
    visual_summary: str = Field(..., description="Description technique structurée de l'image.")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Indice de confiance (0 à 1).")
    is_ambiguous: bool = Field(
        default=False,
        description="Vrai si l'image est trop floue, hors périmètre ou ambiguë entre plusieurs familles.",
    )
    clarification_questions: List[str] = Field(
        default_factory=list,
        description="Questions de clarification posées au technicien en cas d'ambiguïté.",
    )


class MultimodalRAGResponse(BaseModel):
    query: str = Field(..., description="Question ou demande technique initiale.")
    answer: str = Field(..., description="Réponse technique sourcée ou demande de clarification.")
    citations: List[DocumentCitation] = Field(
        default_factory=list, description="Sources documentaires vérifiables."
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confiance globale estimée (0 à 1).")
    uncertainty_notes: List[str] = Field(
        default_factory=list,
        description="Limites, hypothèses ou points d'incertitude à vérifier sur le terrain.",
    )
    needs_clarification: bool = Field(
        default=False,
        description="Indique qu'une clarification du technicien est requise avant diagnostic.",
    )
    clarification_request: Optional[str] = Field(
        default=None, description="Message explicite de clarification si needs_clarification=True."
    )
    image_analysis: Optional[ImageAnalysisResult] = Field(
        default=None, description="Résultat structuré de l'analyse visuelle si une photo a été fournie."
    )
    reranker_mode: Literal["none", "base", "finetuned"] = Field(
        default="finetuned", description="Configuration de reranking utilisée."
    )
    latency_ms: float = Field(default=0.0, ge=0.0, description="Latence totale observée en ms.")
