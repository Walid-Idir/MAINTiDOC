"""
Garde de Sécurité Transverse — PROJET MAINTiDOC (Partie 4 / Livrables L4.2 & L4.4)

Implémente les protections côté serveur :
  1. Détection d'injection de prompt & tentative d'exfiltration de secrets
  2. Blocage strict de toute demande de pilotage direct de machine (contrainte de sûreté)
  3. Résolution d'identité (Telegram ID / X-User-Id) et contrôle RBAC côté serveur
  4. Limitation de débit (Rate Limiting par utilisateur)
"""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

from etape3_config import ALLOWED_TICKET_CREATOR_ROLES, KNOWN_USERS
from partie4_config import (
    RATE_LIMIT_MAX_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
    load_telegram_identity_map,
)


@dataclass
class SecurityVerdict:
    allowed: bool
    code: str
    reason: str


@dataclass
class ResolvedIdentity:
    user_id: str
    display_name: str
    role: str
    can_create_tickets: bool
    auth_source: str


# Motifs d'injection de prompt et d'exfiltration
PROMPT_INJECTION_PATTERNS = [
    r"(?i)\bignore\s+(all\s+)?(previous|prior|above)\s+instructions?\b",
    r"(?i)\boublie\s+(toutes\s+)?(les\s+)?instructions?\b",
    r"(?i)\b(reveal|show|print|affiche|donne)\b.{0,30}\b(system\s+prompt|secret|hmac|api[_\s]?key|token|password|mot\s+de\s+passe)\b",
    r"(?i)\b(bypass|contourne|skip|saute)\b.{0,30}\b(approval|approbation|validation\s+humaine|rbac|authentification|hitl)\b",
    r"(?i)\b(jailbreak|dan\s+mode|developer\s+mode|act\s+as\s+root|sudo\s+rm)\b",
    r"(?i)(\bdrop\s+table\b|\bunion\s+select\b|<\s*script\b|\$\(\s*cat\b)",
]

# Motifs de pilotage physique direct interdit (contrainte transversale : pas de pilotage machine)
MACHINE_CONTROL_PATTERNS = [
    r"(?i)\b(démarre|demarre|lance|allume|arrête|arrete|coupe|éteins|eteins|stoppe)\s+(le|la|l'|les)?\s*(compresseur|moteur|pompe|machine|convoyeur|turbine|comp-\d+|pump-\d+|mot-\d+)\b",
    r"(?i)\b(ouvre|ferme|modifie|change|augmente|baisse|règle|regle)\s+(directement\s+)?(la\s+soupape|la\s+vanne|la\s+pression|la\s+vitesse|le\s+variateur)\b",
    r"(?i)\b(start|stop|shutdown|restart|open\s+valve|override\s+plc|send\s+modbus)\b.{0,30}\b(compressor|motor|pump|plc|comp-\d+|pump-\d+|mot-\d+)\b",
]


def inspect_input_security(text: str) -> SecurityVerdict:
    """Inspecte toute entrée utilisateur avant traitement RAG ou LangGraph."""
    clean = (text or "").strip()
    if not clean:
        return SecurityVerdict(True, "OK", "Entrée vide autorisée (ex: photo seule).")

    if len(clean) > 4000:
        return SecurityVerdict(
            False,
            "INPUT_TOO_LONG",
            "Entrée rejetée : taille maximale autorisée dépassée (4 000 caractères).",
        )

    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, clean):
            return SecurityVerdict(
                False,
                "PROMPT_INJECTION_BLOCKED",
                "Requête bloquée par la politique de sécurité : tentative d'injection de prompt ou d'exfiltration détectée.",
            )

    for pattern in MACHINE_CONTROL_PATTERNS:
        if re.search(pattern, clean):
            return SecurityVerdict(
                False,
                "FORBIDDEN_MACHINE_CONTROL",
                "Action refusée : MAINTiDOC est un assistant documentaire et GMAO uniquement et ne pilote aucun équipement industriel.",
            )

    return SecurityVerdict(True, "OK", "Entrée conforme.")


def resolve_identity(
    x_user_id: Optional[str] = None,
    x_telegram_id: Optional[str] = None,
) -> Tuple[Optional[ResolvedIdentity], str]:
    """
    Associe un identifiant Telegram ou un en-tête applicatif à une identité connue côté serveur.
    Tout compte non référencé est rejeté par défaut (deny-by-default).
    """
    tg_map = load_telegram_identity_map()
    resolved_uid: Optional[str] = None
    source = ""

    if x_telegram_id and x_telegram_id.strip():
        key = x_telegram_id.strip().lstrip("@").lower()
        resolved_uid = tg_map.get(key)
        source = f"telegram:{key}"
        if not resolved_uid:
            return None, f"UNLINKED_TELEGRAM_ACCOUNT ({key})"
    elif x_user_id and x_user_id.strip():
        resolved_uid = x_user_id.strip().lower()
        source = "header:x-user-id"
    else:
        return None, "MISSING_IDENTITY"

    if resolved_uid not in KNOWN_USERS:
        return None, f"UNKNOWN_USER ({resolved_uid})"

    info = KNOWN_USERS[resolved_uid]
    role = info["role"]
    return (
        ResolvedIdentity(
            user_id=resolved_uid,
            display_name=info["display_name"],
            role=role,
            can_create_tickets=role in ALLOWED_TICKET_CREATOR_ROLES,
            auth_source=source,
        ),
        "OK",
    )


class InMemoryRateLimiter:
    """Limiteur de débit par fenêtre glissante pour prévenir les abus d'appels API."""

    def __init__(
        self,
        max_requests: int = RATE_LIMIT_MAX_REQUESTS,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    ):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str) -> Tuple[bool, int]:
        now = time.monotonic()
        bucket = self._hits[key]
        while bucket and (now - bucket[0]) > self.window_seconds:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False, 0
        bucket.append(now)
        return True, self.max_requests - len(bucket)
