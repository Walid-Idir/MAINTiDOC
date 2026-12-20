"""
Configuration centrale — PROJET MAINTiDOC (Partie 3 : IA Multimodale, VLM & Fine-Tuning Reranker)
Nommé `multimodal_config.py` pour éviter toute collision avec `Partie 1/config.py` et `Partie 2/etape3_config.py`.
"""

import os
from pathlib import Path

PARTIE3_DIR = Path(__file__).resolve().parent
DATA_DIR = PARTIE3_DIR / "data"
MODELS_DIR = PARTIE3_DIR / "models"
REPORTS_DIR = PARTIE3_DIR / "reports"

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Fichiers du jeu de données vérifié (L2.3)
DATASET_TRAIN_PATH = DATA_DIR / "reranker_train.jsonl"
DATASET_VAL_PATH = DATA_DIR / "reranker_val.jsonl"
EVAL_BENCHMARK_PATH = DATA_DIR / "eval_benchmark.json"
DATASET_STATS_PATH = DATA_DIR / "dataset_stats.json"

# Modèles (L2.1, L2.2, L2.4)
BIENCODER_MODEL_NAME = os.getenv("MAINTIDOC_BIENCODER", "BAAI/bge-small-en-v1.5")
BASE_RERANKER_MODEL_NAME = os.getenv(
    "MAINTIDOC_BASE_RERANKER",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
)
FINETUNED_RERANKER_VERSION = "v1.0.0"
FINETUNED_RERANKER_DIR = MODELS_DIR / "maintidoc-reranker-v1"
MODEL_CARD_PATH = FINETUNED_RERANKER_DIR / "model_card.json"

# Configuration VLM & LLM via Ollama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_TEXT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
PREFERRED_VLM_MODELS = (
    os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:3b"),
    "qwen2.5vl:7b",
    "moondream:latest",
    "moondream",
    "llava:latest",
    "llama3.2-vision:latest",
)
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Rapports d'évaluation (L2.5)
METRICS_REPORT_JSON = REPORTS_DIR / "metrics_comparison.json"
METRICS_REPORT_MD = REPORTS_DIR / "RAPPORT_METRIQUES.md"

# Seuil d'ambiguïté pour déclencher une demande explicite de clarification
AMBIGUITY_CONFIDENCE_THRESHOLD = 0.55
AMBIGUITY_MARGIN_THRESHOLD = 0.08
