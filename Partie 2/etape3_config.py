"""
Configuration centrale — PROJET MAINTiDOC (Étape 3 : Orchestration Agentique & MCP)
Nommé `etape3_config.py` pour éviter tout conflit de nom de module avec `Partie 1/config.py`
lors de l'intégration dans l'interface unifiée.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Base SQLite simulant le SI de maintenance (GMAO / CMMS)
CMMS_DB_PATH = Path(os.getenv("MAINTIDOC_CMMS_DB", str(DATA_DIR / "maintenance_cmms.db")))

# Chemin vers le script du serveur MCP
MCP_SERVER_SCRIPT = BASE_DIR / "mcp_maintenance_server.py"

# Clé secrète HMAC partagée pour signer et vérifier les tokens d'approbation humaine
APPROVAL_SECRET_KEY = os.getenv(
    "MAINTIDOC_APPROVAL_SECRET",
    "maintidoc-etape3-hmac-secret-key-2026-dev"
)
APPROVAL_TOKEN_TTL_SECONDS = int(os.getenv("MAINTIDOC_APPROVAL_TTL", "600"))

# Contrôle d'accès RBAC côté serveur MCP
ALLOWED_TICKET_CREATOR_ROLES = {"supervisor", "technician"}
KNOWN_USERS = {
    "walid.idir": {"display_name": "Walid Idir", "role": "supervisor"},
    "karim.tech": {"display_name": "Karim Benali", "role": "technician"},
    "invite.audit": {"display_name": "Invité Audit (Lecture seule)", "role": "viewer"},
}

# Configuration LLM Ollama (optionnel — fallback déterministe intégré si inactif)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "45.0"))
