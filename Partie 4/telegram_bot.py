"""
Bot Telegram MAINTiDOC relié exclusivement à l'API FastAPI (Livrable L4.1)
— PROJET MAINTiDOC (Partie 4)

Commandes prises en charge :
  /start                          - Initialiser la session & vérifier l'identité RBAC liée
  /ask <question>                 - Question documentaire sourcée (RAG + Reranker adapté)
  /analyze (ou envoi d'une photo) - Analyse d'une photographie (VLM/CLIP + citations/clarification)
  /history <equipment_id>         - Historique d'un équipement via MCP (ex: COMP-01)
  /tickets <equipment_id>         - Tickets ouverts d'un équipement via MCP
  /create_ticket <eq> <desc>      - Préparer un brouillon de ticket (interruption HITL)
  /approve                        - Approuver le contenu exact du brouillon en attente
  /cancel                         - Annuler l'action en attente

Toute vérification d'identité, RBAC, anti-injection de prompt et idempotence est exécutée
côté serveur (FastAPI + Serveur MCP).
"""

from __future__ import annotations

import html
import logging
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

PARTIE4_DIR = Path(__file__).resolve().parent
if str(PARTIE4_DIR) not in sys.path:
    sys.path.insert(0, str(PARTIE4_DIR))

from partie4_config import API_BASE_URL, TELEGRAM_BOT_TOKEN

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("maintidoc.telegram")


def _headers_for_update(update: Update) -> Dict[str, str]:
    user = update.effective_user
    tg_id = str(user.id) if user else ""
    return {"X-Telegram-Id": tg_id}


def _extract_error_message(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        detail = data.get("detail", data)
        if isinstance(detail, dict):
            code = detail.get("error_code", resp.status_code)
            msg = detail.get("message", str(detail))
            return f"🛡️ Action bloquée (`{code}`) : {msg}"
        return f"⚠️ Erreur ({resp.status_code}) : {detail}"
    except Exception:
        return f"⚠️ Erreur serveur ({resp.status_code})."


_EXPLICIT_FOLLOWUP_PATTERNS = (
    r"\bpas compris\b",
    r"\bcomprends? pas\b",
    r"\brien compris\b",
    r"\bsimplifie\b",
    r"\bplus simple(ment)?\b",
    r"\breformule\b",
    r"\bexplique\s*(moi)?\s*(ca|cela|mieux|plus\s+simplement|simplement|encore)?\s*\??$",
    r"\bdetaille\s*(plus|moi|ca|cela)?\s*\??$",
    r"\b(ca|cela)\s+veut\s+dire\s+quoi\b",
    r"\ben\s+francais\s+simple\b",
    r"\ben\s+bref\b",
    r"\ben\s+resume\b",
    r"\bpeux[\s-]tu\s+(re)?expliquer\b",
)

_SHORT_FOLLOWUP_PATTERNS = (
    r"^pourquoi\b",
    r"^comment\s+ca\b",
    r"^c'?est\s+quoi\s+(ca|cela|\?|$)",
    r"^plus\s+de\s+details?\b",
    r"^hein\b",
)


def _normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).strip()


def _is_followup_clarification(text: str) -> bool:
    norm = _normalize_text(text)
    if len(norm) > 120:
        return False
    if any(re.search(pat, norm) for pat in _EXPLICIT_FOLLOWUP_PATTERNS):
        return True
    if len(norm.split()) <= 5 and any(re.search(pat, norm) for pat in _SHORT_FOLLOWUP_PATTERNS):
        return True
    return False


def _markdown_to_telegram_html(text: str) -> str:
    """Convertit proprement le Markdown courant d'un LLM en HTML sûr pour Telegram."""
    escaped = html.escape(text.strip())
    escaped = re.sub(r"^#{1,6}\s+(.+)$", r"<b>\1</b>", escaped, flags=re.MULTILINE)
    escaped = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", escaped)
    # Gras (**...**) puis nettoyage de tout ** orphelin si troncature
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped, flags=re.DOTALL)
    escaped = escaped.replace("**", "")
    escaped = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"<i>\1</i>", escaped)
    escaped = re.sub(r"^(?:[-*])\s+", "• ", escaped, flags=re.MULTILINE)
    return escaped


def format_rag_reply(data: Dict[str, Any]) -> str:
    """Formate la réponse RAG en HTML élégant façon assistant LLM (gras, puces, sources dédupliquées)."""
    parts = []
    ia = data.get("image_analysis")
    if ia:
        title = "⚠️ Ambiguïté visuelle" if ia.get("is_ambiguous") else "🖼️ Analyse visuelle"
        summary = html.escape(str(ia.get("visual_summary", "")).strip())
        parts.append(f"<b>{title}</b>\n{summary}")

    if data.get("needs_clarification") and data.get("clarification_request"):
        clarif = _markdown_to_telegram_html(str(data["clarification_request"]))
        parts.append(f"<b>❓ Précision nécessaire</b>\n{clarif}")
    else:
        answer_html = _markdown_to_telegram_html(str(data.get("answer", "")))
        parts.append(answer_html)

    citations = data.get("citations") or []
    unique_sources = []
    seen = set()
    for c in citations[:4]:
        key = (c.get("source_file"), c.get("page_number"))
        if key not in seen:
            seen.add(key)
            unique_sources.append(f"{html.escape(str(c['source_file']))} (p. {c['page_number']})")

    footer_lines = []
    if unique_sources:
        label = "Source" if len(unique_sources) == 1 else "Sources"
        footer_lines.append(f"📄 <b>{label} :</b> " + " · ".join(unique_sources))

    conf = data.get("confidence", 0.0)
    lat_s = float(data.get("latency_ms", 0.0)) / 1000.0
    footer_lines.append(f"<i>Confiance {conf:.0%} · {lat_s:.1f} s</i>")

    parts.append("──────────────\n" + "\n".join(footer_lines))
    return "\n\n".join(parts)


def format_history_reply(data: Dict[str, Any]) -> str:
    if not data.get("found"):
        return f"❌ {data.get('error', 'Équipement introuvable.')}"
    eq = data.get("equipment", {})
    hist = data.get("history", [])
    lines = [
        f"🏭 {eq.get('equipment_id')} — {eq.get('name')}",
        f"Modèle : {eq.get('model')} | Statut : {eq.get('status')} | {eq.get('operating_hours')} h",
        f"\n📜 Historique ({len(hist)} intervention(s)) :",
    ]
    for h in hist[:5]:
        lines.append(f"• [{h['intervention_date']}] ({h['intervention_type']}) {h['summary']}")
    return "\n".join(lines)


def format_tickets_reply(data: Dict[str, Any]) -> str:
    if not data.get("found"):
        return f"❌ {data.get('error', 'Équipement introuvable.')}"
    tickets = data.get("open_tickets", [])
    if not tickets:
        return f"✅ Aucun ticket ouvert pour {data.get('equipment_id')}."
    lines = [f"🎫 Tickets ouverts pour {data.get('equipment_id')} ({len(tickets)}) :"]
    for t in tickets:
        lines.append(f"• {t['ticket_id']} [{t['status']} / {t['priority']}] — {t['title']}")
    return "\n".join(lines)


def format_draft_reply(data: Dict[str, Any]) -> str:
    draft = data["ticket_draft"]
    return (
        "⏸️ BROUILLON DE TICKET PRÊT — VALIDATION HUMAINE REQUISE\n\n"
        f"🏭 Équipement : {draft['equipment_id']}\n"
        f"📌 Titre : {draft['title']}\n"
        f"📝 Description :\n{draft['description']}\n\n"
        f"🔐 SHA-256 : {draft['content_hash'][:20]}...\n"
        f"♻️ Clé idempotence : {draft['idempotency_key']}\n\n"
        "Utilisez /approve pour confirmer la création exacte ou /cancel pour annuler."
    )


class MaintidocTelegramBot:
    """Encapsule les handlers Telegram et les appels HTTP vers FastAPI."""

    def __init__(self, api_base_url: str = API_BASE_URL):
        self.api_base_url = api_base_url.rstrip("/")
        self._http = httpx.AsyncClient(
            timeout=60.0,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )

    async def _get(self, path: str, headers: Dict[str, str]) -> httpx.Response:
        return await self._http.get(f"{self.api_base_url}{path}", headers=headers)

    async def _post_json(self, path: str, payload: Dict[str, Any], headers: Dict[str, str]) -> httpx.Response:
        return await self._http.post(f"{self.api_base_url}{path}", json=payload, headers=headers)

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        headers = _headers_for_update(update)
        resp = await self._get("/me", headers=headers)
        if resp.status_code != 200:
            await update.message.reply_text(
                f"{_extract_error_message(resp)}\n"
                f"Votre ID Telegram (`{headers['X-Telegram-Id']}`) doit être associé côté serveur (`TELEGRAM_IDENTITY_MAP`)."
            )
            return
        me = resp.json()
        role_note = "Création de tickets autorisée ✅" if me["can_create_tickets"] else "Lecture seule uniquement 🔒"
        await update.message.reply_text(
            f"👋 Bienvenue {me['display_name']} sur MAINTiDOC !\n"
            f"Identité liée : {me['user_id']} (rôle : {me['role']} — {role_note})\n\n"
            "Commandes disponibles :\n"
            "• /ask <question> — Question documentaire sourcée\n"
            "• /analyze (ou envoyez une photo) — Analyse visuelle VLM/CLIP\n"
            "• /history <ID> — Historique GMAO (ex: /history COMP-01)\n"
            "• /tickets <ID> — Tickets ouverts (ex: /tickets COMP-01)\n"
            "• /create_ticket <ID> <description> — Préparer un brouillon HITL\n"
            "• /approve — Approuver le brouillon en attente\n"
            "• /cancel — Annuler le brouillon en attente"
        )

    async def _answer_query(self, update: Update, context: ContextTypes.DEFAULT_TYPE, query: str) -> None:
        try:
            await update.message.chat.send_action("typing")
        except Exception:
            pass

        last_exchange = context.user_data.get("last_exchange")
        payload: Dict[str, Any] = {
            "query": query,
            "reranker_mode": "finetuned",
            "top_k": 3,
            "use_ollama": True,
        }

        is_followup = bool(last_exchange and _is_followup_clarification(query))
        if is_followup:
            payload["query"] = last_exchange["query"]
            payload["followup_instruction"] = (
                "L'utilisateur souhaite une explication plus simple, claire et vulgarisée de chaque terme technique "
                f"(message utilisateur : {query})."
            )

        resp = await self._post_json("/ask", payload, headers=_headers_for_update(update))
        if resp.status_code != 200:
            await update.message.reply_text(_extract_error_message(resp))
            return

        data = resp.json()
        if not data.get("needs_clarification"):
            context.user_data["last_exchange"] = {
                "query": payload["query"],
                "answer": data.get("answer", ""),
            }
        formatted = format_rag_reply(data)
        try:
            await update.message.reply_text(formatted, parse_mode=ParseMode.HTML)
        except Exception:
            await update.message.reply_text(re.sub(r"<[^>]+>", "", formatted))

    async def cmd_ask(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = " ".join(context.args).strip()
        if not query:
            await update.message.reply_text(
                "Posez votre question directement (avec ou sans /ask), ex :\n"
                "/ask Quel est le couple de serrage de la culasse HP du CPX-450 ?"
            )
            return
        await self._answer_query(update, context, query)

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return
        query = update.message.text.strip()
        if query:
            await self._answer_query(update, context, query)

    async def cmd_analyze(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(
            "📷 Envoyez directement une photographie de l'équipement ou du schéma "
            "(avec une légende optionnelle) pour lancer l'analyse VLM/CLIP et obtenir des citations sourcées."
        )

    async def handle_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.photo:
            return
        try:
            await update.message.chat.send_action("typing")
        except Exception:
            pass
        tg_file = await update.message.photo[-1].get_file()
        img_bytes = await tg_file.download_as_bytearray()
        caption = (update.message.caption or "").strip()

        resp = await self._http.post(
            f"{self.api_base_url}/analyze",
            headers=_headers_for_update(update),
            files={"file": ("telegram_photo.jpg", bytes(img_bytes), "image/jpeg")},
            data={"query": caption, "reranker_mode": "finetuned", "top_k": "3", "use_ollama": "true"},
        )
        if resp.status_code != 200:
            await update.message.reply_text(_extract_error_message(resp))
            return
        data = resp.json()
        if not data.get("needs_clarification"):
            ia = data.get("image_analysis") or {}
            remembered_q = caption or ia.get("equipment_family") or data.get("query") or ""
            if remembered_q:
                context.user_data["last_exchange"] = {
                    "query": remembered_q,
                    "answer": data.get("answer", ""),
                }
        formatted = format_rag_reply(data)
        try:
            await update.message.reply_text(formatted, parse_mode=ParseMode.HTML)
        except Exception:
            await update.message.reply_text(re.sub(r"<[^>]+>", "", formatted))

    async def cmd_history(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        eq_id = context.args[0].upper() if context.args else "COMP-01"
        resp = await self._get(f"/equipment/{eq_id}/history", headers=_headers_for_update(update))
        if resp.status_code != 200:
            await update.message.reply_text(_extract_error_message(resp))
            return
        await update.message.reply_text(format_history_reply(resp.json()))

    async def cmd_tickets(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        eq_id = context.args[0].upper() if context.args else "COMP-01"
        resp = await self._get(f"/equipment/{eq_id}/tickets", headers=_headers_for_update(update))
        if resp.status_code != 200:
            await update.message.reply_text(_extract_error_message(resp))
            return
        await update.message.reply_text(format_tickets_reply(resp.json()))

    async def cmd_create_ticket(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not context.args:
            await update.message.reply_text(
                "Usage : /create_ticket <COMP-01|PUMP-02|MOT-03> <description de l'anomalie>"
            )
            return
        eq_id = context.args[0].upper()
        desc = " ".join(context.args[1:]).strip() or f"Demande de maintenance préventive sur {eq_id}."
        resp = await self._post_json(
            "/tickets/draft",
            {"query": desc, "equipment_id": eq_id, "use_ollama": False},
            headers=_headers_for_update(update),
        )
        if resp.status_code != 200:
            await update.message.reply_text(_extract_error_message(resp))
            return

        data = resp.json()
        if data.get("status") != "AWAITING_HUMAN_APPROVAL":
            await update.message.reply_text(data.get("final_response", "Workflow terminé sans brouillon."))
            return

        thread_id = data["thread_id"]
        content_hash = data["ticket_draft"]["content_hash"]
        context.user_data["pending_thread_id"] = thread_id
        context.user_data["pending_content_hash"] = content_hash

        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Approuver", callback_data=f"approve:{thread_id}"),
                    InlineKeyboardButton("❌ Annuler", callback_data=f"cancel:{thread_id}"),
                ]
            ]
        )
        await update.message.reply_text(format_draft_reply(data), reply_markup=keyboard)

    async def _do_approve(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        thread_id: Optional[str] = None,
    ) -> str:
        tid = thread_id or context.user_data.get("pending_thread_id")
        if not tid:
            return "ℹ️ Aucun brouillon de ticket en attente. Utilisez d'abord /create_ticket."
        resp = await self._post_json(
            "/tickets/approve",
            {
                "thread_id": tid,
                "expected_content_hash": context.user_data.get("pending_content_hash"),
            },
            headers=_headers_for_update(update),
        )
        if resp.status_code != 200:
            return _extract_error_message(resp)
        res = resp.json().get("ticket_result", {})
        if res.get("created"):
            t = res.get("ticket", {})
            return (
                f"✅ Ticket créé avec succès : {t.get('ticket_id')}\n"
                f"Équipement : {t.get('equipment_id')} | Approuvé par : {t.get('created_by')}\n"
                f"Clé idempotence : {t.get('idempotency_key')}"
            )
        if res.get("idempotent_replay"):
            return f"♻️ {res.get('message')}"
        return str(res.get("message", "Réponse reçue."))

    async def _do_cancel(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        thread_id: Optional[str] = None,
    ) -> str:
        tid = thread_id or context.user_data.get("pending_thread_id")
        if not tid:
            return "ℹ️ Aucune action en attente à annuler."
        resp = await self._post_json(
            "/tickets/cancel",
            {"thread_id": tid, "reason": "Annulé depuis Telegram."},
            headers=_headers_for_update(update),
        )
        context.user_data.pop("pending_thread_id", None)
        context.user_data.pop("pending_content_hash", None)
        if resp.status_code != 200:
            return _extract_error_message(resp)
        return "❌ Brouillon annulé proprement. Aucun ticket n'a été créé."

    async def cmd_approve(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        msg = await self._do_approve(update, context)
        await update.message.reply_text(msg)

    async def cmd_cancel(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        msg = await self._do_cancel(update, context)
        await update.message.reply_text(msg)

    async def handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not query:
            return
        await query.answer()
        data = query.data or ""
        if data.startswith("approve:"):
            tid = data.split(":", 1)[1]
            msg = await self._do_approve(update, context, thread_id=tid)
            await query.edit_message_text(msg)
        elif data.startswith("cancel:"):
            tid = data.split(":", 1)[1]
            msg = await self._do_cancel(update, context, thread_id=tid)
            await query.edit_message_text(msg)

    def build_application(self, token: str) -> Application:
        app = Application.builder().token(token).build()
        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("ask", self.cmd_ask))
        app.add_handler(CommandHandler("analyze", self.cmd_analyze))
        app.add_handler(CommandHandler("history", self.cmd_history))
        app.add_handler(CommandHandler("tickets", self.cmd_tickets))
        app.add_handler(CommandHandler("create_ticket", self.cmd_create_ticket))
        app.add_handler(CommandHandler("approve", self.cmd_approve))
        app.add_handler(CommandHandler("cancel", self.cmd_cancel))
        app.add_handler(MessageHandler(filters.PHOTO, self.handle_photo))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text))
        app.add_handler(CallbackQueryHandler(self.handle_callback))
        return app


def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        print(
            "[!] Variable d'environnement TELEGRAM_BOT_TOKEN absente.\n"
            "    Créez un bot via @BotFather puis définissez :\n"
            '      $env:TELEGRAM_BOT_TOKEN="123456:ABC-..."\n'
            '      $env:TELEGRAM_ADMIN_ID="<votre_id_telegram>"\n'
            "    Avant de relancer `python telegram_bot.py`."
        )
        sys.exit(1)

    bot = MaintidocTelegramBot(api_base_url=API_BASE_URL)
    logger.info("Démarrage du Bot Telegram MAINTiDOC (API=%s)...", API_BASE_URL)
    application = bot.build_application(TELEGRAM_BOT_TOKEN)
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
