"""
Sécurité, Contrôles d'Autorisation (RBAC), Liaison au Contenu Exact et Idempotence
— PROJET MAINTiDOC (Étape 3 / Livrable L3.5)

Chaque approbation humaine émet un token signé HMAC-SHA256 liant cryptographiquement :
  1. L'utilisateur approbateur (`user_id`) et son rôle (`role`)
  2. Le contenu exact du ticket (`content_hash` = SHA-256 canonique de equipment_id + title + description)
  3. Un identifiant unique (`token_id`) et une date d'expiration (`exp`)

Côté serveur MCP, `verify_approval_token(...)` vérifie :
  - l'intégrité de la signature HMAC-SHA256,
  - la non-expiration du token,
  - le rôle RBAC autorisé (`supervisor` ou `technician`),
  - la correspondance bit-à-bit entre le `content_hash` du token et les champs soumis.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Dict, Tuple

from etape3_config import (
    ALLOWED_TICKET_CREATOR_ROLES,
    APPROVAL_SECRET_KEY,
    APPROVAL_TOKEN_TTL_SECONDS,
    KNOWN_USERS,
)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * ((4 - len(encoded) % 4) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


def normalize_ticket_fields(equipment_id: str, title: str, description: str) -> Tuple[str, str, str]:
    """Normalisation canonique des champs avant hachage pour garantir une empreinte stable."""
    eq = (equipment_id or "").strip().upper()
    t = " ".join((title or "").strip().split())
    d = "\n".join(line.rstrip() for line in (description or "").strip().splitlines())
    return eq, t, d


def compute_content_hash(equipment_id: str, title: str, description: str) -> str:
    """
    Calcule l'empreinte SHA-256 du contenu exact du ticket.
    Utilisée à la fois pour :
      - sceller l'approbation humaine au contenu exact ;
      - générer la clé d'idempotence anti-doublons côté serveur MCP.
    """
    eq, t, d = normalize_ticket_fields(equipment_id, title, description)
    canonical_payload = json.dumps(
        {"equipment_id": eq, "title": t, "description": d},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


def compute_idempotency_key(equipment_id: str, title: str, description: str) -> str:
    """Clé d'idempotence déterministe dérivée de l'équipement et du contenu exact du ticket."""
    eq, _, _ = normalize_ticket_fields(equipment_id, title, description)
    content_hash = compute_content_hash(equipment_id, title, description)
    return f"IDEM-{eq}-{content_hash[:16]}"


def issue_approval_token(
    user_id: str,
    role: str,
    equipment_id: str,
    title: str,
    description: str,
    ttl_seconds: int = APPROVAL_TOKEN_TTL_SECONDS,
    secret_key: str = APPROVAL_SECRET_KEY,
) -> str:
    """
    Émet un token d'approbation humaine signé HMAC-SHA256 liant l'utilisateur
    au contenu exact du brouillon approuvé.
    """
    now = int(time.time())
    content_hash = compute_content_hash(equipment_id, title, description)
    payload = {
        "token_id": f"apr_{secrets.token_hex(8)}",
        "user_id": user_id.strip(),
        "role": role.strip().lower(),
        "equipment_id": equipment_id.strip().upper(),
        "content_hash": content_hash,
        "iat": now,
        "exp": now + int(ttl_seconds),
    }
    payload_bytes = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(
        secret_key.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{payload_b64}.{sig_b64}"


def verify_approval_token(
    approval_token: str,
    equipment_id: str,
    title: str,
    description: str,
    secret_key: str = APPROVAL_SECRET_KEY,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Vérifie côté serveur MCP un `approval_token` avant toute création de ticket.

    Retourne :
        (is_valid, error_code_or_ok, payload_dict)
    """
    if not approval_token or not isinstance(approval_token, str) or "." not in approval_token:
        return False, "MISSING_OR_MALFORMED_TOKEN", {}

    parts = approval_token.split(".")
    if len(parts) != 2:
        return False, "MALFORMED_TOKEN", {}

    payload_b64, provided_sig_b64 = parts
    expected_sig = hmac.new(
        secret_key.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    expected_sig_b64 = _b64url_encode(expected_sig)

    if not hmac.compare_digest(provided_sig_b64, expected_sig_b64):
        return False, "INVALID_SIGNATURE", {}

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return False, "CORRUPTED_PAYLOAD", {}

    # 1. Vérification expiration
    now = int(time.time())
    if int(payload.get("exp", 0)) < now:
        return False, "TOKEN_EXPIRED", payload

    # 2. Vérification identité utilisateur et RBAC côté serveur
    user_id = str(payload.get("user_id", "")).strip()
    token_role = str(payload.get("role", "")).strip().lower()
    if not user_id:
        return False, "MISSING_USER_IDENTITY", payload

    # Si l'utilisateur est référencé côté serveur, on vérifie son rôle effectif (anti-élévation)
    effective_role = KNOWN_USERS[user_id]["role"] if user_id in KNOWN_USERS else token_role
    if effective_role not in ALLOWED_TICKET_CREATOR_ROLES:
        return False, "FORBIDDEN_ROLE", payload

    # 3. Vérification liaison stricte au contenu exact
    expected_hash = compute_content_hash(equipment_id, title, description)
    token_hash = str(payload.get("content_hash", ""))
    if not hmac.compare_digest(expected_hash, token_hash):
        return False, "CONTENT_MISMATCH", payload

    if str(payload.get("equipment_id", "")).upper() != equipment_id.strip().upper():
        return False, "EQUIPMENT_MISMATCH", payload

    return True, "OK", payload
