"""
Couche de persistance SQLite simulant la GMAO / CMMS de Maintenance
— PROJET MAINTiDOC (Étape 3 / Livrables L3.2 & L3.5)

Gère :
  - Le référentiel des équipements industriels (`equipments`)
  - L'historique des interventions passées (`maintenance_history`)
  - Les tickets de maintenance ouverts et créés (`tickets`) avec contrainte UNIQUE d'idempotence
  - Le journal d'audit sécurité côté serveur (`security_audit_log`)
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from etape3_config import CMMS_DB_PATH
from security import compute_content_hash, compute_idempotency_key, normalize_ticket_fields


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MaintenanceDatabase:
    """Base SQLite du service de maintenance simulé (GMAO)."""

    def __init__(self, db_path: Path | str = CMMS_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema_and_seed()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema_and_seed(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS equipments (
                    equipment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    location TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    operating_hours INTEGER NOT NULL,
                    last_service_date TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS maintenance_history (
                    history_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    intervention_date TEXT NOT NULL,
                    intervention_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    parts_replaced TEXT,
                    technician TEXT NOT NULL,
                    duration_hours REAL NOT NULL,
                    FOREIGN KEY (equipment_id) REFERENCES equipments(equipment_id)
                );

                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    priority TEXT NOT NULL DEFAULT 'MEDIUM',
                    created_by TEXT NOT NULL,
                    approved_by_role TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    approval_token_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (equipment_id) REFERENCES equipments(equipment_id)
                );

                CREATE TABLE IF NOT EXISTS security_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    equipment_id TEXT,
                    user_id TEXT,
                    role TEXT,
                    outcome TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    details TEXT
                );
                """
            )

            count = conn.execute("SELECT COUNT(*) FROM equipments").fetchone()[0]
            if count == 0:
                self._seed_demo_data(conn)

    def _seed_demo_data(self, conn: sqlite3.Connection) -> None:
        equipments = [
            (
                "COMP-01",
                "Compresseur Industriel à Vis HP-45",
                "Atelier A - Zone Air Comprimé",
                "Atlas-Vis GA45 VSD+",
                "WARNING",
                12050,
                "2026-08-14",
            ),
            (
                "PUMP-02",
                "Pompe Hydraulique Haute Pression",
                "Atelier B - Presse #2",
                "Rexroth A10VSO-71",
                "OPERATIONAL",
                6420,
                "2026-10-03",
            ),
            (
                "MOT-03",
                "Moteur Électrique Principal 90 kW",
                "Ligne 1 - Entraînement Convoyeur",
                "Siemens SIMOTICS 1LE1",
                "WARNING",
                18300,
                "2026-09-19",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO equipments (
                equipment_id, name, location, model, status, operating_hours, last_service_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            equipments,
        )

        history = [
            (
                "HIST-101",
                "COMP-01",
                "2026-03-10",
                "PREVENTIVE",
                "Vidange complète huile ISO VG 46 Synthétique (25 L) et remplacement séparateur SP-88 à 8 000 h.",
                "Huile ISO VG 46 Synthétique (25 L), Séparateur coalescent SP-88",
                "karim.tech",
                3.5,
            ),
            (
                "HIST-102",
                "COMP-01",
                "2026-08-14",
                "CORRECTIVE",
                "Nettoyage filtre à air FA-450 et contrôle tension courroies (450 N). Légère hausse température huile observée (92°C).",
                "Cartouche plissée FA-450",
                "karim.tech",
                2.0,
            ),
            (
                "HIST-103",
                "COMP-01",
                "2026-11-28",
                "INSPECTION",
                "Alerte capteur : 12 050 h atteintes (intervalle de vidange 4 000 h dépassé de 50 h) et suintement détecté au niveau de la culasse HP.",
                "Aucune (diagnostic uniquement)",
                "walid.idir",
                1.0,
            ),
            (
                "HIST-201",
                "PUMP-02",
                "2026-10-03",
                "PREVENTIVE",
                "Remplacement joint torique d'aspiration et contrôle pression de refoulement (210 bar nominal).",
                "Kit joints Viton HP-71",
                "karim.tech",
                2.5,
            ),
            (
                "HIST-301",
                "MOT-03",
                "2026-09-19",
                "PREVENTIVE",
                "Graissage roulements palier moteur (Graisse Polyurée SKF LGHP 2, 15 g) et analyse vibratoire (3.8 mm/s).",
                "Graisse SKF LGHP 2 (15 g)",
                "karim.tech",
                1.5,
            ),
            (
                "HIST-302",
                "MOT-03",
                "2026-12-10",
                "INSPECTION",
                "Température palier avant en hausse (84°C) et bruit mécanique anormal au démarrage.",
                "Aucune (diagnostic uniquement)",
                "walid.idir",
                0.75,
            ),
        ]
        conn.executemany(
            """
            INSERT INTO maintenance_history (
                history_id, equipment_id, intervention_date, intervention_type,
                summary, parts_replaced, technician, duration_hours
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            history,
        )

        # Tickets déjà ouverts dans la GMAO pour démonstration de consultation
        seed_tickets = [
            (
                "TCK-2026-0001",
                "COMP-01",
                "Vérification soupape de sécurité tarée (11.5 bar)",
                "Test mensuel d'ouverture manuelle de la soupape de sécurité et vérification de la pression d'échappement à 11.5 bar.",
                "OPEN",
                "MEDIUM",
                "walid.idir",
                "supervisor",
                compute_content_hash(
                    "COMP-01",
                    "Vérification soupape de sécurité tarée (11.5 bar)",
                    "Test mensuel d'ouverture manuelle de la soupape de sécurité et vérification de la pression d'échappement à 11.5 bar.",
                ),
                compute_idempotency_key(
                    "COMP-01",
                    "Vérification soupape de sécurité tarée (11.5 bar)",
                    "Test mensuel d'ouverture manuelle de la soupape de sécurité et vérification de la pression d'échappement à 11.5 bar.",
                ),
                "apr_seed_0001",
                "2026-12-01T09:00:00Z",
            ),
            (
                "TCK-2026-0002",
                "MOT-03",
                "Contrôle thermographique armoire variateur",
                "Inspection infrarouge des borniers puissance suite aux pics de courant observés sur la ligne 1.",
                "IN_PROGRESS",
                "HIGH",
                "karim.tech",
                "technician",
                compute_content_hash(
                    "MOT-03",
                    "Contrôle thermographique armoire variateur",
                    "Inspection infrarouge des borniers puissance suite aux pics de courant observés sur la ligne 1.",
                ),
                compute_idempotency_key(
                    "MOT-03",
                    "Contrôle thermographique armoire variateur",
                    "Inspection infrarouge des borniers puissance suite aux pics de courant observés sur la ligne 1.",
                ),
                "apr_seed_0002",
                "2026-12-12T14:30:00Z",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO tickets (
                ticket_id, equipment_id, title, description, status, priority,
                created_by, approved_by_role, content_hash, idempotency_key,
                approval_token_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_tickets,
        )
        conn.commit()

    def list_equipments(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM equipments ORDER BY equipment_id").fetchall()
            return [dict(r) for r in rows]

    def get_equipment_history(self, equipment_id: str) -> Dict[str, Any]:
        eq_id = (equipment_id or "").strip().upper()
        with self._connect() as conn:
            eq_row = conn.execute(
                "SELECT * FROM equipments WHERE equipment_id = ?", (eq_id,)
            ).fetchone()
            if not eq_row:
                self.log_audit(
                    tool_name="get_equipment_history",
                    equipment_id=eq_id,
                    user_id=None,
                    role=None,
                    outcome="NOT_FOUND",
                    reason=f"Équipement '{eq_id}' introuvable dans la GMAO.",
                )
                return {
                    "found": False,
                    "equipment_id": eq_id,
                    "error": f"Équipement '{eq_id}' introuvable.",
                    "history": [],
                }

            hist_rows = conn.execute(
                """
                SELECT * FROM maintenance_history
                WHERE equipment_id = ?
                ORDER BY intervention_date DESC
                """,
                (eq_id,),
            ).fetchall()

            self.log_audit(
                tool_name="get_equipment_history",
                equipment_id=eq_id,
                user_id=None,
                role=None,
                outcome="ALLOWED",
                reason=f"{len(hist_rows)} intervention(s) retournée(s).",
            )
            return {
                "found": True,
                "equipment": dict(eq_row),
                "history": [dict(r) for r in hist_rows],
            }

    def get_open_tickets(self, equipment_id: str) -> Dict[str, Any]:
        eq_id = (equipment_id or "").strip().upper()
        with self._connect() as conn:
            eq_exists = conn.execute(
                "SELECT 1 FROM equipments WHERE equipment_id = ?", (eq_id,)
            ).fetchone()
            if not eq_exists:
                return {
                    "found": False,
                    "equipment_id": eq_id,
                    "error": f"Équipement '{eq_id}' introuvable.",
                    "open_tickets": [],
                }

            rows = conn.execute(
                """
                SELECT ticket_id, equipment_id, title, description, status, priority,
                       created_by, approved_by_role, idempotency_key, created_at
                FROM tickets
                WHERE equipment_id = ? AND status IN ('OPEN', 'IN_PROGRESS')
                ORDER BY created_at DESC
                """,
                (eq_id,),
            ).fetchall()

            self.log_audit(
                tool_name="get_open_tickets",
                equipment_id=eq_id,
                user_id=None,
                role=None,
                outcome="ALLOWED",
                reason=f"{len(rows)} ticket(s) ouvert(s) consulté(s).",
            )
            return {
                "found": True,
                "equipment_id": eq_id,
                "count": len(rows),
                "open_tickets": [dict(r) for r in rows],
            }

    def create_ticket_record(
        self,
        equipment_id: str,
        title: str,
        description: str,
        created_by: str,
        approved_by_role: str,
        approval_token_id: str,
        priority: str = "HIGH",
    ) -> Dict[str, Any]:
        """
        Crée un ticket de maintenance de manière idempotente :
        si la `idempotency_key` (dérivée de equipment_id + contenu exact) existe déjà,
        aucun doublon n'est créé et le ticket existant est retourné avec `idempotent_replay=True`.
        """
        eq_id, norm_title, norm_desc = normalize_ticket_fields(equipment_id, title, description)
        content_hash = compute_content_hash(eq_id, norm_title, norm_desc)
        idem_key = compute_idempotency_key(eq_id, norm_title, norm_desc)

        with self._connect() as conn:
            eq_exists = conn.execute(
                "SELECT 1 FROM equipments WHERE equipment_id = ?", (eq_id,)
            ).fetchone()
            if not eq_exists:
                self.log_audit(
                    tool_name="create_ticket",
                    equipment_id=eq_id,
                    user_id=created_by,
                    role=approved_by_role,
                    outcome="REJECTED",
                    reason="UNKNOWN_EQUIPMENT",
                )
                return {
                    "created": False,
                    "status": "ERROR",
                    "error_code": "UNKNOWN_EQUIPMENT",
                    "message": f"Équipement '{eq_id}' inexistant dans la GMAO.",
                }

            # Vérification d'idempotence (anti-doublon)
            existing = conn.execute(
                "SELECT * FROM tickets WHERE idempotency_key = ?", (idem_key,)
            ).fetchone()
            if existing:
                ticket_dict = dict(existing)
                self.log_audit(
                    tool_name="create_ticket",
                    equipment_id=eq_id,
                    user_id=created_by,
                    role=approved_by_role,
                    outcome="IDEMPOTENT_REPLAY",
                    reason=f"Doublon prévenu par idempotence ({idem_key}) -> {ticket_dict['ticket_id']}",
                    details=json.dumps({"ticket_id": ticket_dict["ticket_id"], "token_id": approval_token_id}),
                )
                return {
                    "created": False,
                    "idempotent_replay": True,
                    "status": "DUPLICATE_PREVENTED",
                    "message": (
                        f"Doublon évité par idempotence : le ticket {ticket_dict['ticket_id']} "
                        f"existe déjà pour ce contenu exact."
                    ),
                    "ticket": ticket_dict,
                }

            # Génération d'un identifiant séquentiel lisible
            total_tickets = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
            ticket_id = f"TCK-2026-{total_tickets + 1:04d}"
            created_at = _utc_now_iso()

            conn.execute(
                """
                INSERT INTO tickets (
                    ticket_id, equipment_id, title, description, status, priority,
                    created_by, approved_by_role, content_hash, idempotency_key,
                    approval_token_id, created_at
                ) VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    eq_id,
                    norm_title,
                    norm_desc,
                    priority,
                    created_by,
                    approved_by_role,
                    content_hash,
                    idem_key,
                    approval_token_id,
                    created_at,
                ),
            )
            conn.commit()

            created_row = dict(
                conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
            )
            self.log_audit(
                tool_name="create_ticket",
                equipment_id=eq_id,
                user_id=created_by,
                role=approved_by_role,
                outcome="CREATED",
                reason=f"Ticket {ticket_id} créé après vérification cryptographique de l'approbation.",
                details=json.dumps({"ticket_id": ticket_id, "idempotency_key": idem_key, "token_id": approval_token_id}),
            )
            return {
                "created": True,
                "idempotent_replay": False,
                "status": "CREATED",
                "message": f"Ticket {ticket_id} créé avec succès par {created_by} ({approved_by_role}).",
                "ticket": created_row,
            }

    def list_all_tickets(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_audit_logs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM security_audit_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def log_audit(
        self,
        tool_name: str,
        equipment_id: Optional[str],
        user_id: Optional[str],
        role: Optional[str],
        outcome: str,
        reason: str,
        details: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO security_audit_log (
                    timestamp, tool_name, equipment_id, user_id, role, outcome, reason, details
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (_utc_now_iso(), tool_name, equipment_id, user_id, role, outcome, reason, details),
            )
            conn.commit()
