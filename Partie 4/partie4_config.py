"""
Configuration centrale — PROJET MAINTiDOC (Partie 4 : FastAPI Unifié, Bot Telegram, Sécurité & Déploiement)
Versionne les prompts, modèles, limites d'appels et le mapping d'identités Telegram → RBAC.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

PARTIE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PARTIE4_DIR.parent
PARTIE2_DIR = ROOT_DIR / "Partie 2"
PARTIE3_DIR = ROOT_DIR / "Partie 3"
REPORTS_DIR = PARTIE4_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Versionnage explicite (L4.3)
APP_VERSION = "4.0.0"
PROMPT_VERSION = "maintidoc-prompt-v4.0"
MODEL_MANIFEST = {
    "biencoder": "BAAI/bge-small-en-v1.5",
    "clip": "openai/clip-vit-base-patch32",
    "reranker": "maintidoc-reranker-v1 (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)",
    "llm_local": os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"),
    "vlm_preferred": os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:3b"),
}

# Backend FastAPI
API_HOST = os.getenv("MAINTIDOC_API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("MAINTIDOC_API_PORT", "8000"))
API_BASE_URL = os.getenv("MAINTIDOC_API_URL", f"http://127.0.0.1:{API_PORT}")

# Bot Telegram (secret chargé depuis l'environnement — jamais codé en dur)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# Limites d'appels anti-abus (contraintes transversales)
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("MAINTIDOC_RATE_LIMIT", "120"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("MAINTIDOC_RATE_WINDOW", "60"))

# Mapping comptes Telegram (ID numérique ou username) -> identité applicative MAINTiDOC
# Surchargeable via la variable d'environnement JSON `TELEGRAM_IDENTITY_MAP`
DEFAULT_TELEGRAM_IDENTITY_MAP: Dict[str, str] = {
    "100001": "walid.idir",
    "100002": "karim.tech",
    "100003": "invite.audit",
    "walid_idir": "walid.idir",
    "karim_tech": "karim.tech",
    "invite_audit": "invite.audit",
}


def load_telegram_identity_map() -> Dict[str, str]:
    mapping = dict(DEFAULT_TELEGRAM_IDENTITY_MAP)
    raw = os.getenv("TELEGRAM_IDENTITY_MAP", "").strip()
    if raw:
        try:
            extra = json.loads(raw)
            if isinstance(extra, dict):
                for k, v in extra.items():
                    mapping[str(k).strip().lstrip("@").lower()] = str(v).strip()
        except Exception:
            pass
    # Option pratique : définir un seul ID admin Telegram via TELEGRAM_ADMIN_ID
    admin_tg = os.getenv("TELEGRAM_ADMIN_ID", "").strip()
    if admin_tg:
        mapping[admin_tg.lstrip("@").lower()] = "walid.idir"
    return mapping
