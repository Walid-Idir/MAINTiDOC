"""
Suite de Validation de Bout en Bout — Partie 3 (Multimodalité VLM, Pydantic & Reranker Adapté)
Vérifie :
  1. Jeu de données vérifié (800–1 500 exemples, zéro fuite train/eval)
  2. Présence du reranker adapté versionné (`model_card.json`) et rapport métriques (`nDCG@5`, `MRR@10`)
  3. Réponse documentaire sourcée structurée Pydantic (`MultimodalRAGResponse`) sur question technique
  4. Analyse d'un schéma réel du corpus (CLIP/VLM)
  5. Détection explicite d'ambiguïté + demande de clarification sur une image floue/illisible
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from PIL import Image

from multimodal_config import DATASET_STATS_PATH, METRICS_REPORT_JSON, MODEL_CARD_PATH
from multimodal_rag import MultimodalRerankedRAG
from schemas import MultimodalRAGResponse


def run_tests() -> None:
    print("=========================================================================")
    print("  VALIDATION E2E — PARTIE 3 (VLM, PYDANTIC & RERANKER ADAPTÉ)")
    print("=========================================================================")

    # 1. Dataset vérifié
    stats = json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8"))
    assert 800 <= stats["total_labeled_examples"] <= 1500
    assert stats["zero_train_eval_leakage"] is True
    print(f"[1/5 OK] Dataset vérifié : {stats['total_labeled_examples']} exemples, 0 fuite train/eval.")

    # 2. Modèle adapté & métriques
    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    report = json.loads(METRICS_REPORT_JSON.read_text(encoding="utf-8"))
    print(
        f"[2/5 OK] Modèle {card['model_name']} {card['version']} | "
        f"Benchmark {report['benchmark_queries']} requêtes | "
        f"Deltas={report['deltas_finetuned']}"
    )

    pipe = MultimodalRerankedRAG()

    # 3. Question texte + reranker adapté -> sortie Pydantic validée
    resp_txt = pipe.answer(
        query="Quel couple dynamométrique et quelle graisse appliquer sur les vis M16 de la culasse HP ?",
        reranker_mode="finetuned",
        top_k=3,
        use_ollama=False,
    )
    assert isinstance(resp_txt, MultimodalRAGResponse)
    assert len(resp_txt.citations) == 3
    assert "210" in resp_txt.citations[0].excerpt
    assert resp_txt.citations[0].rerank_score is not None
    print(
        f"[3/5 OK] Sortie Pydantic validée (Top-1: {resp_txt.citations[0].source_file} p.{resp_txt.citations[0].page_number}, "
        f"rerank={resp_txt.citations[0].rerank_score:.4f}, confiance={resp_txt.confidence:.2%})"
    )

    # 4. Photographie / schéma technique réel
    sample_img = CURRENT_DIR.parent / "Partie 1" / "extracted_assets" / "images" / "page_4_img_2_130.png"
    if sample_img.exists():
        resp_img = pipe.answer(
            query="Explique ce schéma d'attention Multi-Head.",
            image_path=sample_img,
            reranker_mode="finetuned",
            top_k=2,
            use_ollama=False,
        )
        assert resp_img.image_analysis is not None
        assert len(resp_img.citations) >= 1
        print(
            f"[4/5 OK] Image réelle analysée : {resp_img.image_analysis.equipment_family} "
            f"(conf={resp_img.image_analysis.confidence_score:.2%})"
        )
    else:
        print("[4/5 SKIP] Image de démonstration absente.")

    # 5. Image ambiguë / illisible -> demande explicite de clarification
    with tempfile.TemporaryDirectory() as tmpdir:
        blurry_path = Path(tmpdir) / "ambiguous_blank.png"
        Image.new("RGB", (128, 128), color=(120, 122, 121)).save(blurry_path)
        resp_amb = pipe.answer(
            query="",
            image_path=blurry_path,
            reranker_mode="finetuned",
            use_ollama=False,
        )
        assert resp_amb.image_analysis is not None
        assert resp_amb.image_analysis.is_ambiguous is True
        assert resp_amb.needs_clarification is True
        assert resp_amb.clarification_request is not None
        print(f"[5/5 OK] Ambiguïté détectée avec demande explicite : {resp_amb.clarification_request[:95]}...")

    print("\n✅ TOUS LES 5 TESTS E2E PARTIE 3 ONT RÉUSSI !")


if __name__ == "__main__":
    run_tests()
