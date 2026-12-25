"""
Module d'Analyse d'Images avec VLM (Vision-Language Model) & Détection d'Ambiguïté
— PROJET MAINTiDOC (Partie 3 / Livrable L2.1)

Stratégie adaptative 100% locale :
  1. Détecte automatiquement si un VLM open-weight (ex: `qwen2.5vl:3b`, `qwen2.5vl:7b`,
     `moondream`, `llava`) est disponible sur le serveur Ollama local.
  2. Si un VLM est disponible : envoie l'image encodée en Base64 à `/api/chat` avec un
     prompt structuré JSON validé par Pydantic (`ImageAnalysisResult`).
  3. Sinon (fallback 100% local léger CPU) : utilise `CLIP ViT-B/32` en classification
     multi-concept (famille d'équipement, composants, anomalies) + contrôle de netteté/résolution
     pour produire un `ImageAnalysisResult` complet avec détection réelle d'ambiguïté.
"""

from __future__ import annotations

import base64
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from multimodal_config import (
    AMBIGUITY_CONFIDENCE_THRESHOLD,
    AMBIGUITY_MARGIN_THRESHOLD,
    CLIP_MODEL_NAME,
    OLLAMA_BASE_URL,
    PREFERRED_VLM_MODELS,
)
from schemas import ImageAnalysisResult


EQUIPMENT_PROMPTS: List[Tuple[str, str]] = [
    ("Compresseur industriel à vis (CPX-450 / COMP-01)", "industrial rotary screw air compressor machine schematic with motor, rotors and oil separator"),
    ("Pompe hydraulique haute pression (PUMP-02)", "industrial high pressure hydraulic piston pump assembly with piping and pressure gauge"),
    ("Moteur électrique triphasé (MOT-03)", "three-phase industrial electric motor with cooling fins, rotor shaft and bearing housing"),
    ("Architecture réseau de neurones Transformer", "transformer neural network architecture diagram with multi-head attention, encoder and decoder blocks"),
    ("Tableau / fiche de spécifications techniques", "printed technical maintenance table, torque specification chart or equipment nameplate"),
    ("Hors périmètre / animal ou nature", "a photo of a dog, cat, animal, pet, wildlife, grass, trees or outdoor nature"),
    ("Hors périmètre / personne ou visage", "a photo of a person, human face, selfie, portrait or crowd"),
    ("Hors périmètre / scène non technique", "everyday household object, food, cup, desk, street, building, furniture or blurry unrecognizable photo"),
]

# Seuil minimal de logit CLIP brut (~similarité cosinus * 100) pour accepter une image comme technique
MIN_TECHNICAL_CLIP_LOGIT = 22.5

COMPONENT_PROMPTS: List[Tuple[str, str]] = [
    ("Bloc compresseur / rotors", "screw compressor rotor block and air intake"),
    ("Séparateur d'huile / filtre", "oil separator tank and coalescing filter cartridge"),
    ("Moteur électrique / palier", "electric motor stator, shaft coupling and bearing"),
    ("Circuit hydraulique / soupape", "hydraulic valve, piping manifold and pressure sensor"),
    ("Bloc Scaled Dot-Product / Multi-Head Attention", "scaled dot-product attention, softmax, matmul and linear projection diagram"),
]

ANOMALY_PROMPTS: List[Tuple[str, str]] = [
    ("Fuite ou suintement d'huile visible", "oil leak, grease stain or fluid seepage on metal housing"),
    ("Corrosion, usure ou surchauffe thermique", "rust, mechanical wear, burnt wire or thermal damage on machinery"),
    ("Schéma nominal sans défaut physique visible", "clean engineering diagram or normal industrial equipment without visible damage"),
]


class VLMImageAnalyzer:
    """Analyseur multimodal d'images d'équipements retournant un `ImageAnalysisResult` Pydantic."""

    def __init__(self, ollama_base_url: str = OLLAMA_BASE_URL):
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self._clip_model = None
        self._clip_processor = None

    def detect_available_vlm(self) -> Optional[str]:
        """Vérifie si un VLM open-weight est installé sur Ollama local."""
        try:
            req = urllib.request.Request(f"{self.ollama_base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=0.8) as resp:
                if resp.status != 200:
                    return None
                data = json.loads(resp.read().decode("utf-8"))
                installed = {m.get("name", "") for m in data.get("models", [])}
                for candidate in PREFERRED_VLM_MODELS:
                    if candidate in installed:
                        return candidate
                    for name in installed:
                        if candidate.split(":")[0] in name.lower():
                            return name
        except Exception:
            return None
        return None

    def _analyze_with_ollama_vlm(
        self, image_path: Path, model_name: str, user_hint: str = ""
    ) -> Optional[ImageAnalysisResult]:
        """Appelle un VLM local via Ollama `/api/chat` avec image Base64."""
        try:
            img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
            prompt = (
                "Tu es un expert en maintenance industrielle. Analyse cette image et réponds UNIQUEMENT "
                "en JSON valide avec les clés exactes : "
                '{"equipment_family": "...", "detected_components": ["..."], '
                '"observed_anomalies": ["..."], "visual_summary": "...", '
                '"confidence_score": 0.0-1.0, "is_ambiguous": true|false, '
                '"clarification_questions": ["..."]}.\n'
                f"Contexte technicien : {user_hint or 'Aucun contexte supplémentaire.'}"
            )
            payload = {
                "model": model_name,
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [img_b64],
                    }
                ],
                "options": {"temperature": 0.1},
            }
            req = urllib.request.Request(
                f"{self.ollama_base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            content = raw.get("message", {}).get("content", "")
            start, end = content.find("{"), content.rfind("}")
            if start == -1 or end == -1:
                return None
            parsed = json.loads(content[start : end + 1])
            parsed["model_used"] = f"Ollama VLM ({model_name})"
            return ImageAnalysisResult.model_validate(parsed)
        except Exception:
            return None

    def _ensure_clip_loaded(self) -> None:
        if self._clip_model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self._clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME, local_files_only=True).to(self._device)
            self._clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME, local_files_only=True)
        except Exception:
            self._clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(self._device)
            self._clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        self._clip_model.eval()

    def _clip_rank(self, image: Image.Image, candidates: List[Tuple[str, str]]) -> List[Tuple[str, float, float]]:
        import torch

        self._ensure_clip_loaded()
        texts = [c[1] for c in candidates]
        inputs = self._clip_processor(
            text=texts, images=image, return_tensors="pt", padding=True
        ).to(self._device)
        with torch.no_grad():
            outputs = self._clip_model(**inputs)
            raw_logits = outputs.logits_per_image.squeeze().cpu().tolist()
            probs = outputs.logits_per_image.softmax(dim=1).squeeze().cpu().tolist()
        if isinstance(probs, float):
            probs = [probs]
            raw_logits = [raw_logits]
        scored = [(candidates[i][0], float(probs[i]), float(raw_logits[i])) for i in range(len(candidates))]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    @staticmethod
    def _estimate_image_quality(image: Image.Image) -> Tuple[bool, str]:
        """Détecte les images trop petites ou quasi uniformes (flou extrême / illisibles)."""
        w, h = image.size
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        contrast_std = float(gray.std())
        if w < 64 or h < 64:
            return False, f"Résolution très faible ({w}×{h} px)"
        if contrast_std < 8.0:
            return False, f"Image quasi uniforme ou illisible (écart-type contraste={contrast_std:.1f})"
        return True, f"{w}×{h} px (contraste={contrast_std:.1f})"

    def analyze_image(
        self, image_path: str | Path, user_hint: str = ""
    ) -> ImageAnalysisResult:
        """
        Analyse une photographie ou un schéma technique et retourne un `ImageAnalysisResult`
        validé par Pydantic (incluant la détection d'ambiguïté et les questions de clarification).
        """
        path = Path(image_path)
        if not path.exists():
            return ImageAnalysisResult(
                model_used="none",
                equipment_family="Inconnu",
                visual_summary=f"Fichier image introuvable : {path}",
                confidence_score=0.0,
                is_ambiguous=True,
                clarification_questions=["Pouvez-vous renvoyer une photographie valide de l'équipement ?"],
            )

        # 1. Essai prioritaire avec un VLM open-weight Ollama si présent (ex: qwen2.5vl:3b)
        vlm_model = self.detect_available_vlm()
        if vlm_model:
            vlm_res = self._analyze_with_ollama_vlm(path, vlm_model, user_hint=user_hint)
            if vlm_res is not None:
                return vlm_res

        # 2. Fallback 100% local avec CLIP ViT-B/32 + contrôle qualité d'image
        image = Image.open(path).convert("RGB")
        quality_ok, quality_note = self._estimate_image_quality(image)

        eq_scores = self._clip_rank(image, EQUIPMENT_PROMPTS)
        comp_scores = self._clip_rank(image, COMPONENT_PROMPTS)
        anom_scores = self._clip_rank(image, ANOMALY_PROMPTS)

        top_eq, top_conf, top_logit = eq_scores[0]
        second_eq, second_conf, _ = eq_scores[1] if len(eq_scores) > 1 else ("", 0.0, 0.0)
        margin = top_conf - second_conf

        oos_prob = sum(prob for label, prob, _ in eq_scores if "hors périmètre" in label.lower())
        best_tech_logit = max(
            (logit for label, _, logit in eq_scores if "hors périmètre" not in label.lower()),
            default=0.0,
        )
        out_of_scope = (
            ("hors périmètre" in top_eq.lower())
            or (oos_prob >= 0.35)
            or (best_tech_logit < MIN_TECHNICAL_CLIP_LOGIT)
        )
        is_ambiguous = (
            (not quality_ok)
            or out_of_scope
            or (top_conf < AMBIGUITY_CONFIDENCE_THRESHOLD)
            or (margin < AMBIGUITY_MARGIN_THRESHOLD)
        )

        if out_of_scope:
            top_eq = "Image hors périmètre industriel"
            detected_components = []
            observed_anomalies = ["Image non reconnue comme équipement industriel ou schéma technique."]
            effective_conf = round(max(0.0, min(1.0 - oos_prob, 0.25)), 4)
        else:
            detected_components = [name for name, score, _ in comp_scores[:2] if score >= 0.18]
            top_anom, anom_score, _ = anom_scores[0]
            observed_anomalies = [f"{top_anom} (indice CLIP={anom_score:.2f})"]
            effective_conf = round(min(max(top_conf, 0.0), 1.0), 4)

        clarification_questions: List[str] = []
        if is_ambiguous:
            if not quality_ok:
                clarification_questions.append(
                    f"La qualité visuelle est insuffisante ({quality_note}). Pouvez-vous prendre une photo plus nette et mieux éclairée ?"
                )
            elif out_of_scope:
                clarification_questions.append(
                    "Cette image ne semble pas correspondre à un équipement industriel ou à un schéma technique du corpus MAINTiDOC. "
                    "Veuillez envoyer une photo d'un équipement (COMP-01, PUMP-02, MOT-03) ou d'un schéma technique."
                )
            else:
                clarification_questions.append(
                    f"Hésitation entre « {top_eq} » ({top_conf:.0%}) et « {second_eq} » ({second_conf:.0%}). "
                    "Pouvez-vous préciser l'identifiant équipement (ex: COMP-01, PUMP-02, MOT-03) ou photographier la plaque signalétique ?"
                )

        if out_of_scope:
            summary = (
                f"Image détectée hors périmètre technique (probabilité hors domaine={oos_prob:.0%}, "
                f"indice technique max={best_tech_logit:.1f}). Qualité image : {quality_note}."
            )
        else:
            summary = (
                f"Famille principale détectée : {top_eq} (confiance={top_conf:.0%}, marge={margin:.2f}). "
                f"Qualité image : {quality_note}. "
                f"Éléments repérés : {', '.join(detected_components) or 'non spécifiques'}."
            )

        return ImageAnalysisResult(
            model_used=f"CLIP Vision Zero-Shot ({CLIP_MODEL_NAME})",
            equipment_family=top_eq,
            detected_components=detected_components,
            observed_anomalies=observed_anomalies,
            visual_summary=summary,
            confidence_score=effective_conf,
            is_ambiguous=is_ambiguous,
            clarification_questions=clarification_questions,
        )
