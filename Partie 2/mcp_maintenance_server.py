"""
Serveur MCP de Démonstration — Service de Maintenance (GMAO)
— PROJET MAINTiDOC (Étape 3 / Livrable L3.2)

Outils exposés via le protocole Model Context Protocol (MCP v2 / MCPServer) :
  1. get_equipment_history(equipment_id)
  2. get_open_tickets(equipment_id)
  3. create_ticket(equipment_id, title, description, approval_token)
  4. list_equipments()

Contrôles de sécurité appliqués CÔTÉ SERVEUR sur `create_ticket` :
  - Validation cryptographique HMAC-SHA256 du `approval_token`
  - Contrôle RBAC (`supervisor` ou `technician` uniquement ; `viewer` refusé)
  - Liaison au contenu exact (`SHA-256(equipment_id | title | description)`)
  - Prévention des doublons par idempotence (`idempotency_key` UNIQUE)
  - Journalisation complète dans `security_audit_log`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from mcp.server.mcpserver import MCPServer

from maintenance_db import MaintenanceDatabase
from security import verify_approval_token

# Initialisation du serveur MCP et de la base GMAO SQLite
mcp = MCPServer("maintidoc-maintenance-mcp")
db = MaintenanceDatabase()


@mcp.tool()
def list_equipments() -> str:
    """Retourne la liste des équipements industriels suivis dans la GMAO."""
    equipments = db.list_equipments()
    return json.dumps({"count": len(equipments), "equipments": equipments}, ensure_ascii=False, indent=2)


@mcp.tool()
def get_equipment_history(equipment_id: str) -> str:
    """
    Consulte la fiche technique et l'historique complet des interventions
    de maintenance pour un équipement donné (ex: 'COMP-01', 'PUMP-02', 'MOT-03').
    """
    result = db.get_equipment_history(equipment_id)
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool()
def get_open_tickets(equipment_id: str) -> str:
    """
    Retourne les tickets de maintenance actuellement ouverts ou en cours
    pour un équipement donné afin d'évaluer le contexte et éviter les doublons.
    """
    result = db.get_open_tickets(equipment_id)
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
) -> str:
    """
    Crée un ticket de maintenance dans la GMAO UNIQUEMENT si `approval_token`
    est cryptographiquement valide, autorisé (RBAC) et scellé au contenu exact
    (equipment_id, title, description). Garanti idempotent contre les doublons.
    """
    is_valid, status_code, payload = verify_approval_token(
        approval_token=approval_token,
        equipment_id=equipment_id,
        title=title,
        description=description,
    )

    if not is_valid:
        db.log_audit(
            tool_name="create_ticket",
            equipment_id=(equipment_id or "").strip().upper(),
            user_id=payload.get("user_id") if isinstance(payload, dict) else None,
            role=payload.get("role") if isinstance(payload, dict) else None,
            outcome="DENIED",
            reason=status_code,
            details=json.dumps({"title": title[:120]}, ensure_ascii=False),
        )
        error_messages = {
            "MISSING_OR_MALFORMED_TOKEN": "Création refusée : token d'approbation humaine absent ou mal formé.",
            "MALFORMED_TOKEN": "Création refusée : format de token d'approbation invalide.",
            "INVALID_SIGNATURE": "Création refusée : signature HMAC du token d'approbation invalide.",
            "CORRUPTED_PAYLOAD": "Création refusée : charge utile du token illisible.",
            "TOKEN_EXPIRED": "Création refusée : le token d'approbation humaine a expiré.",
            "MISSING_USER_IDENTITY": "Création refusée : identité de l'approbateur absente du token.",
            "FORBIDDEN_ROLE": "Création refusée : le rôle de l'utilisateur n'est pas autorisé à créer un ticket (RBAC).",
            "CONTENT_MISMATCH": "Création refusée : le contenu du ticket a été modifié après approbation humaine.",
            "EQUIPMENT_MISMATCH": "Création refusée : l'équipement ne correspond pas à celui approuvé.",
        }
        return json.dumps(
            {
                "created": False,
                "authorized": False,
                "status": "UNAUTHORIZED",
                "error_code": status_code,
                "message": error_messages.get(status_code, f"Autorisation refusée ({status_code})."),
            },
            ensure_ascii=False,
            indent=2,
        )

    # Priorité déduite du titre/description si non explicite
    lower_blob = f"{title} {description}".lower()
    priority = "HIGH" if any(k in lower_blob for k in ("urgent", "fuite", "surchauffe", "dépassé", "critique", "culasse", "vidange")) else "MEDIUM"

    result = db.create_ticket_record(
        equipment_id=equipment_id,
        title=title,
        description=description,
        created_by=payload["user_id"],
        approved_by_role=payload["role"],
        approval_token_id=payload["token_id"],
        priority=priority,
    )
    result["authorized"] = True
    result["approved_by"] = payload["user_id"]
    return json.dumps(result, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
