"""
Client MCP Intégré — Communication JSON-RPC stdio avec le Serveur MCP Maintenance
— PROJET MAINTiDOC (Étape 3 / Livrable L3.3)

Utilise le SDK officiel `mcp` (`ClientSession`, `stdio_client`, `StdioServerParameters`)
pour invoquer les outils distants :
  - list_equipments()
  - get_equipment_history(equipment_id)
  - get_open_tickets(equipment_id)
  - create_ticket(equipment_id, title, description, approval_token)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from etape3_config import CMMS_DB_PATH, MCP_SERVER_SCRIPT


class MaintenanceMCPClient:
    """
    Client MCP encapsulant la connexion au serveur `mcp_maintenance_server.py`
    en mode asynchrone et synchrone (compatible LangGraph & Streamlit).
    """

    def __init__(
        self,
        server_script: Path | str = MCP_SERVER_SCRIPT,
        db_path: Optional[Path | str] = None,
    ):
        self.server_script = Path(server_script)
        self.db_path = Path(db_path) if db_path else CMMS_DB_PATH

    def _server_params(self) -> StdioServerParameters:
        env = os.environ.copy()
        env["MAINTIDOC_CMMS_DB"] = str(self.db_path)
        env["PYTHONIOENCODING"] = "utf-8"
        return StdioServerParameters(
            command=sys.executable,
            args=[str(self.server_script)],
            env=env,
        )

    @staticmethod
    def _extract_json_content(call_result: Any) -> Dict[str, Any]:
        """Extrait et parse le contenu JSON retourné par un outil MCP."""
        content_blocks = getattr(call_result, "content", None) or []
        texts: List[str] = []
        for block in content_blocks:
            text = getattr(block, "text", None)
            if text is not None:
                texts.append(text)
        raw = "\n".join(texts).strip()
        if not raw:
            return {"raw": ""}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}

    async def alist_tools(self) -> List[Dict[str, Any]]:
        """Liste les outils découverts dynamiquement sur le serveur MCP."""
        async with stdio_client(self._server_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": (t.description or "").strip(),
                        "input_schema": getattr(t, "inputSchema", {}),
                    }
                    for t in tools_resp.tools
                ]

    async def acall_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Appelle un outil MCP via une session JSON-RPC stdio."""
        async with stdio_client(self._server_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                return self._extract_json_content(result)

    async def alist_equipments(self) -> Dict[str, Any]:
        return await self.acall_tool("list_equipments", {})

    async def aget_equipment_history(self, equipment_id: str) -> Dict[str, Any]:
        return await self.acall_tool("get_equipment_history", {"equipment_id": equipment_id})

    async def aget_open_tickets(self, equipment_id: str) -> Dict[str, Any]:
        return await self.acall_tool("get_open_tickets", {"equipment_id": equipment_id})

    async def acreate_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
    ) -> Dict[str, Any]:
        return await self.acall_tool(
            "create_ticket",
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "approval_token": approval_token,
            },
        )

    @staticmethod
    def _run_sync(coro):
        """Exécute proprement une coroutine depuis un contexte synchrone ou Streamlit."""
        try:
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        except RuntimeError:
            return asyncio.run(coro)

    def list_tools(self) -> List[Dict[str, Any]]:
        return self._run_sync(self.alist_tools())

    def list_equipments(self) -> Dict[str, Any]:
        return self._run_sync(self.alist_equipments())

    def get_equipment_history(self, equipment_id: str) -> Dict[str, Any]:
        return self._run_sync(self.aget_equipment_history(equipment_id))

    def get_open_tickets(self, equipment_id: str) -> Dict[str, Any]:
        return self._run_sync(self.aget_open_tickets(equipment_id))

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
    ) -> Dict[str, Any]:
        return self._run_sync(
            self.acreate_ticket(
                equipment_id=equipment_id,
                title=title,
                description=description,
                approval_token=approval_token,
            )
        )
