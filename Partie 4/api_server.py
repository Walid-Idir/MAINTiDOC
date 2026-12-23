"""
Backend FastAPI Unifié — PROJET MAINTiDOC Enterprise (Partie 4 / Livrable L4.2)

Unifie les 3 moteurs du projet derrière une API REST sécurisée consommée par le Bot Telegram,
le client Web et les tests automatisés :
  - RAG Multimodal + VLM + Reranker Fine-Tuné v1.0.0 (Partie 3)
  - Orchestration LangGraph + Serveur/Client MCP GMAO + HITL (Partie 2)
  - Sécurité transverse : identités Telegram → RBAC, anti-injection de prompt,
    interdiction de pilotage machine, liaison cryptographique contenu exact, idempotence et rate limiting.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

PARTIE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PARTIE4_DIR.parent
for _p in (PARTIE4_DIR, ROOT_DIR / "Partie 2", ROOT_DIR / "Partie 3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from etape3_config import CMMS_DB_PATH
from maintenance_db import MaintenanceDatabase
from mcp_client import MaintenanceMCPClient
from multimodal_rag import MultimodalRerankedRAG
from partie4_config import APP_VERSION, MODEL_MANIFEST, PROMPT_VERSION
from schemas import MultimodalRAGResponse
from security import compute_content_hash, issue_approval_token
from security_guard import (
    InMemoryRateLimiter,
    ResolvedIdentity,
    inspect_input_security,
    resolve_identity,
)
from workflow_langgraph import build_maintenance_workflow

# Journalisation minimale structurée (sans exposition de secrets)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("maintidoc.api")


# -----------------------------------------------------------------------------
# Modèles de Requêtes / Réponses API
# -----------------------------------------------------------------------------
class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    reranker_mode: Literal["none", "base", "finetuned"] = "finetuned"
    top_k: int = Field(default=3, ge=1, le=6)
    use_ollama: bool = False
    followup_instruction: Optional[str] = Field(default=None, max_length=1500)


class TicketDraftRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    equipment_id: Optional[str] = None
    use_ollama: bool = False


class TicketApproveRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    expected_content_hash: Optional[str] = None
    title_override: Optional[str] = None
    description_override: Optional[str] = None


class TicketCancelRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    reason: str = "Annulé par l'utilisateur."


# -----------------------------------------------------------------------------
# Conteneur de Services (facilement injectable pour tests isolés)
# -----------------------------------------------------------------------------
class AppServices:
    def __init__(self, db_path: Path | str = CMMS_DB_PATH):
        self.db_path = Path(db_path)
        self.db = MaintenanceDatabase(db_path=self.db_path)
        self.mcp_client = MaintenanceMCPClient(db_path=self.db_path)
        self.checkpointer = MemorySaver()
        self.rate_limiter = InMemoryRateLimiter()
        self._rag: Optional[MultimodalRerankedRAG] = None
        # Suivi des brouillons HITL en attente : thread_id -> {owner_user_id, draft, use_ollama}
        self.pending_drafts: Dict[str, Dict[str, Any]] = {}

    @property
    def rag(self) -> MultimodalRerankedRAG:
        if self._rag is None:
            self._rag = MultimodalRerankedRAG()
        return self._rag

    def get_workflow(self, use_llm: bool = False):
        return build_maintenance_workflow(
            checkpointer=self.checkpointer,
            db_path=self.db_path,
            use_llm=use_llm,
        )


def create_app(db_path: Optional[Path | str] = None, rate_limit_max: Optional[int] = None) -> FastAPI:
    services = AppServices(db_path=db_path or CMMS_DB_PATH)
    if rate_limit_max is not None:
        services.rate_limiter = InMemoryRateLimiter(max_requests=rate_limit_max, window_seconds=60)

    app = FastAPI(
        title="MAINTiDOC Enterprise API",
        version=APP_VERSION,
        description=(
            "Backend unifié MAINTiDOC : RAG multimodal avec reranker adapté v1.0.0, "
            "analyse d'images VLM/CLIP, orchestration LangGraph & serveur MCP GMAO "
            "avec approbation humaine explicite (HITL), RBAC et idempotence."
        ),
    )
    app.state.services = services

    if os.getenv("MAINTIDOC_PREWARM", "0") == "1":
        def _bg_prewarm() -> None:
            try:
                logger.info("Préchauffage en arrière-plan (Bi-Encoder + Reranker v1 + Ollama)...")
                rag = services.rag
                rag._get_reranker("finetuned")
                rag._try_ollama_synthesis(
                    query="Couple culasse HP CPX-450",
                    citations=[],
                    image_analysis=None,
                )
                rag._synthesis_cache.clear()
                logger.info("Préchauffage terminé — modèles prêts en RAM.")
            except Exception as exc:
                logger.warning("Préchauffage partiel : %s", exc)

        threading.Thread(target=_bg_prewarm, daemon=True).start()

    def get_current_identity(
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
        x_telegram_id: Optional[str] = Header(default=None, alias="X-Telegram-Id"),
    ) -> ResolvedIdentity:
        identity, code = resolve_identity(x_user_id=x_user_id, x_telegram_id=x_telegram_id)
        if identity is None:
            services.db.log_audit(
                tool_name="api_auth",
                equipment_id=None,
                user_id=x_user_id or x_telegram_id,
                role=None,
                outcome="DENIED",
                reason=code,
            )
            raise HTTPException(
                status_code=403,
                detail={"error_code": code, "message": "Identité non reconnue ou compte Telegram non autorisé."},
            )
        ok, _remaining = services.rate_limiter.check(identity.user_id)
        if not ok:
            raise HTTPException(
                status_code=429,
                detail={"error_code": "RATE_LIMIT_EXCEEDED", "message": "Trop de requêtes. Veuillez patienter."},
            )
        return identity

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "app_version": APP_VERSION,
            "prompt_version": PROMPT_VERSION,
            "models": MODEL_MANIFEST,
            "equipments_count": len(services.db.list_equipments()),
            "tickets_count": len(services.db.list_all_tickets()),
        }

    @app.get("/me")
    def whoami(identity: ResolvedIdentity = Depends(get_current_identity)) -> Dict[str, Any]:
        return {
            "user_id": identity.user_id,
            "display_name": identity.display_name,
            "role": identity.role,
            "can_create_tickets": identity.can_create_tickets,
            "auth_source": identity.auth_source,
        }

    @app.post("/ask", response_model=MultimodalRAGResponse)
    def ask_document(
        req: AskRequest,
        identity: ResolvedIdentity = Depends(get_current_identity),
    ) -> MultimodalRAGResponse:
        text_to_check = req.query + (f"\n{req.followup_instruction}" if req.followup_instruction else "")
        verdict = inspect_input_security(text_to_check)
        if not verdict.allowed:
            services.db.log_audit(
                tool_name="api_ask",
                equipment_id=None,
                user_id=identity.user_id,
                role=identity.role,
                outcome="DENIED",
                reason=verdict.code,
            )
            raise HTTPException(
                status_code=400,
                detail={"error_code": verdict.code, "message": verdict.reason},
            )
        logger.info("POST /ask user=%s mode=%s followup=%s", identity.user_id, req.reranker_mode, bool(req.followup_instruction))
        return services.rag.answer(
            query=req.query,
            reranker_mode=req.reranker_mode,
            top_k=req.top_k,
            use_ollama=req.use_ollama,
            followup_instruction=req.followup_instruction,
        )

    @app.post("/analyze", response_model=MultimodalRAGResponse)
    async def analyze_photo(
        file: UploadFile = File(...),
        query: str = Form(default=""),
        reranker_mode: Literal["none", "base", "finetuned"] = Form(default="finetuned"),
        top_k: int = Form(default=3),
        use_ollama: bool = Form(default=False),
        identity: ResolvedIdentity = Depends(get_current_identity),
    ) -> MultimodalRAGResponse:
        verdict = inspect_input_security(query)
        if not verdict.allowed:
            services.db.log_audit(
                tool_name="api_analyze",
                equipment_id=None,
                user_id=identity.user_id,
                role=identity.role,
                outcome="DENIED",
                reason=verdict.code,
            )
            raise HTTPException(
                status_code=400,
                detail={"error_code": verdict.code, "message": verdict.reason},
            )

        suffix = Path(file.filename or "photo.png").suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "UNSUPPORTED_IMAGE_TYPE", "message": "Formats acceptés : PNG, JPG, JPEG, WEBP."},
            )

        content = await file.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            logger.info("POST /analyze user=%s file=%s", identity.user_id, file.filename)
            return services.rag.answer(
                query=query,
                image_path=tmp_path,
                reranker_mode=reranker_mode,
                top_k=top_k,
                use_ollama=use_ollama,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.get("/equipment/{equipment_id}/history")
    def get_history(
        equipment_id: str,
        identity: ResolvedIdentity = Depends(get_current_identity),
    ) -> Dict[str, Any]:
        logger.info("GET /equipment/%s/history user=%s", equipment_id, identity.user_id)
        return services.mcp_client.get_equipment_history(equipment_id)

    @app.get("/equipment/{equipment_id}/tickets")
    def get_tickets(
        equipment_id: str,
        identity: ResolvedIdentity = Depends(get_current_identity),
    ) -> Dict[str, Any]:
        logger.info("GET /equipment/%s/tickets user=%s", equipment_id, identity.user_id)
        return services.mcp_client.get_open_tickets(equipment_id)

    @app.post("/tickets/draft")
    def create_ticket_draft(
        req: TicketDraftRequest,
        identity: ResolvedIdentity = Depends(get_current_identity),
    ) -> Dict[str, Any]:
        verdict = inspect_input_security(req.query)
        if not verdict.allowed:
            services.db.log_audit(
                tool_name="api_ticket_draft",
                equipment_id=req.equipment_id,
                user_id=identity.user_id,
                role=identity.role,
                outcome="DENIED",
                reason=verdict.code,
            )
            raise HTTPException(
                status_code=400,
                detail={"error_code": verdict.code, "message": verdict.reason},
            )

        thread_id = f"api-thread-{uuid.uuid4().hex[:10]}"
        graph = services.get_workflow(use_llm=req.use_ollama)
        init_state: Dict[str, Any] = {
            "user_query": req.query,
            "user_id": identity.user_id,
            "user_role": identity.role,
        }
        if req.equipment_id:
            init_state["equipment_id"] = req.equipment_id

        state = graph.invoke(init_state, config={"configurable": {"thread_id": thread_id}})
        if "__interrupt__" in state and state["__interrupt__"]:
            payload = state["__interrupt__"][0].value
            draft = payload["ticket_draft"]
            services.pending_drafts[thread_id] = {
                "owner_user_id": identity.user_id,
                "draft": draft,
                "use_ollama": req.use_ollama,
                "approved_once": False,
                "last_token": None,
            }
            return {
                "status": "AWAITING_HUMAN_APPROVAL",
                "thread_id": thread_id,
                "diagnosis": payload.get("diagnosis", ""),
                "open_tickets_count": payload.get("open_tickets_count", 0),
                "ticket_draft": draft,
                "can_user_approve": identity.can_create_tickets,
            }

        return {
            "status": "COMPLETED_WITHOUT_TICKET",
            "thread_id": thread_id,
            "diagnosis": state.get("diagnosis", ""),
            "final_response": state.get("final_response", ""),
        }

    @app.post("/tickets/approve")
    def approve_ticket_draft(
        req: TicketApproveRequest,
        identity: ResolvedIdentity = Depends(get_current_identity),
    ) -> Dict[str, Any]:
        record = services.pending_drafts.get(req.thread_id)
        if not record:
            raise HTTPException(
                status_code=404,
                detail={"error_code": "UNKNOWN_THREAD", "message": "Aucun brouillon en attente pour cet identifiant."},
            )

        draft = record["draft"]
        target_title = req.title_override if req.title_override is not None else draft["title"]
        target_desc = req.description_override if req.description_override is not None else draft["description"]

        # Si l'appelant soumet un hash attendu qui ne correspond pas au contenu soumis -> blocage intégrité
        submitted_hash = compute_content_hash(draft["equipment_id"], target_title, target_desc)
        if req.expected_content_hash and req.expected_content_hash != submitted_hash:
            services.db.log_audit(
                tool_name="api_ticket_approve",
                equipment_id=draft["equipment_id"],
                user_id=identity.user_id,
                role=identity.role,
                outcome="DENIED",
                reason="CONTENT_MISMATCH",
            )
            raise HTTPException(
                status_code=409,
                detail={
                    "error_code": "CONTENT_MISMATCH",
                    "message": "Le contenu soumis ne correspond pas au hash SHA-256 du brouillon approuvé.",
                },
            )

        # Signature cryptographique liée à l'utilisateur + contenu exact
        token = issue_approval_token(
            user_id=identity.user_id,
            role=identity.role,
            equipment_id=draft["equipment_id"],
            title=draft["title"],
            description=draft["description"],
        )

        # Rejeu idempotent si déjà approuvé une fois sur le même thread_id
        if record.get("approved_once"):
            replay = services.mcp_client.create_ticket(
                equipment_id=draft["equipment_id"],
                title=target_title,
                description=target_desc,
                approval_token=token,
            )
            if not replay.get("authorized", True):
                raise HTTPException(status_code=403, detail=replay)
            return {"status": replay.get("status"), "thread_id": req.thread_id, "ticket_result": replay}

        # Reprise du graphe LangGraph (c'est le serveur MCP qui tranche RBAC + HMAC + contenu + idempotence)
        graph = services.get_workflow(use_llm=record.get("use_ollama", False))
        resumed = graph.invoke(
            Command(
                resume={
                    "approved": True,
                    "approved_by": identity.user_id,
                    "approval_token": token,
                    "title": target_title,
                    "description": target_desc,
                }
            ),
            config={"configurable": {"thread_id": req.thread_id}},
        )
        ticket_result = resumed.get("ticket_result") or {}
        if ticket_result.get("status") == "UNAUTHORIZED":
            raise HTTPException(status_code=403, detail=ticket_result)

        record["approved_once"] = True
        record["last_token"] = token
        return {
            "status": ticket_result.get("status", "UNKNOWN"),
            "thread_id": req.thread_id,
            "ticket_result": ticket_result,
            "final_response": resumed.get("final_response", ""),
        }

    @app.post("/tickets/cancel")
    def cancel_ticket_draft(
        req: TicketCancelRequest,
        identity: ResolvedIdentity = Depends(get_current_identity),
    ) -> Dict[str, Any]:
        record = services.pending_drafts.pop(req.thread_id, None)
        if not record:
            raise HTTPException(
                status_code=404,
                detail={"error_code": "UNKNOWN_THREAD", "message": "Aucun brouillon en attente à annuler."},
            )
        if record.get("approved_once"):
            raise HTTPException(
                status_code=409,
                detail={"error_code": "ALREADY_APPROVED", "message": "Ce brouillon a déjà été approuvé."},
            )
        graph = services.get_workflow(use_llm=record.get("use_ollama", False))
        resumed = graph.invoke(
            Command(
                resume={
                    "approved": False,
                    "approved_by": identity.user_id,
                    "reason": req.reason,
                }
            ),
            config={"configurable": {"thread_id": req.thread_id}},
        )
        return {
            "status": "REJECTED_BY_HUMAN",
            "thread_id": req.thread_id,
            "ticket_result": resumed.get("ticket_result"),
            "final_response": resumed.get("final_response", ""),
        }

    @app.get("/audit")
    def get_audit(
        limit: int = 25,
        identity: ResolvedIdentity = Depends(get_current_identity),
    ) -> Dict[str, Any]:
        if not identity.can_create_tickets:
            raise HTTPException(
                status_code=403,
                detail={"error_code": "FORBIDDEN_ROLE", "message": "Accès au journal d'audit réservé aux rôles habilités."},
            )
        return {"count": limit, "logs": services.db.get_audit_logs(limit=limit)}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    from partie4_config import API_HOST, API_PORT

    uvicorn.run("api_server:app", host=API_HOST, port=API_PORT, reload=False)
