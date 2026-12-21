"""
Model Context Protocol (MCP) Bridge & Lightweight Stdio Server.

Exposes ``AgentToolbox`` over MCP without requiring third-party MCP packages:
- In-process bridge (`MCPToolBridge.list_tools()`, `MCPToolBridge.call_tool()`)
- Optional binding helper (`register_with_mcp_server(server)`) for official ``mcp`` SDK
- Built-in JSON-RPC 2.0 stdio transport (`handle_jsonrpc_message()`, `run_stdio_server()`)
  used by ``ctxforge mcp-server``.
"""
from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Dict, List, Optional, TextIO

from ctxforge.core.agent_identity import AgentIdentity
from ctxforge.tools.spec import ToolPreset
from ctxforge.tools.toolbox import AgentToolbox

MCP_PROTOCOL_VERSION = "2024-11-05"


class MCPToolBridge:
    """In-process and stdio JSON-RPC bridge exposing ``AgentToolbox`` as an MCP server."""

    def __init__(
        self,
        toolbox: AgentToolbox,
        default_identity: AgentIdentity,
        *,
        preset: ToolPreset = ToolPreset.FULL,
        server_name: str = "ctxforge",
        server_version: str = "0.1.0",
    ) -> None:
        self._toolbox = toolbox
        self._default_identity = default_identity
        self._preset = preset
        self._server_name = server_name
        self._server_version = server_version

    def list_tools(
        self,
        *,
        identity: Optional[AgentIdentity] = None,
    ) -> List[Dict[str, Any]]:
        """Return MCP-formatted tool descriptors permitted for ``identity``."""
        eff_identity = identity or self._default_identity
        return self._toolbox.get_tools(
            preset=self._preset,
            identity=eff_identity,
            format="mcp",
        )

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        identity: Optional[AgentIdentity] = None,
    ) -> Dict[str, Any]:
        """Execute a tool and format the response as an MCP CallToolResult dict."""
        eff_identity = identity or self._default_identity
        res = await self._toolbox.execute_tool(name, arguments or {}, eff_identity)
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(res.to_dict(), default=str),
                }
            ],
            "isError": not res.ok,
        }

    async def handle_jsonrpc_message(
        self, message: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Handle a single JSON-RPC 2.0 MCP request and return a response dict (or None for notifications)."""
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}

        # Notifications (no id) require no response
        if req_id is None and method in ("notifications/initialized", "notifications/cancelled"):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": self._server_name,
                        "version": self._server_version,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Missing or invalid tool name"},
                }
            tool_args = params.get("arguments")
            if tool_args is not None and not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Tool arguments must be an object"},
                }
            result = await self.call_tool(tool_name, tool_args or {})
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    async def run_stdio_server(
        self,
        *,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
    ) -> None:
        """Run a newline-delimited JSON-RPC 2.0 MCP server over stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        while True:
            line = await asyncio.to_thread(in_stream.readline)
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err_resp) + "\n")
                out_stream.flush()
                continue

            if not isinstance(msg, dict):
                continue

            response = await self.handle_jsonrpc_message(msg)
            if response is not None:
                out_stream.write(json.dumps(response, default=str) + "\n")
                out_stream.flush()

    def register_with_mcp_server(self, server: Any) -> None:
        """Register ``list_tools`` and ``call_tool`` handlers on an official ``mcp.server.Server``."""
        @server.list_tools()
        async def _list() -> List[Dict[str, Any]]:
            return self.list_tools()

        @server.call_tool()
        async def _call(name: str, arguments: Dict[str, Any]) -> List[Dict[str, Any]]:
            res = await self.call_tool(name, arguments)
            return list(res["content"])
