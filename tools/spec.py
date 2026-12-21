"""
Tool specification and execution result models for AgentToolbox.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Optional

from ctxforge.core.agent_identity import AgentIdentity, AgentPermission


class ToolPreset(str, Enum):
    """Curated capability presets controlling which tools are exposed to an agent."""

    READER = "reader"
    WORKER = "worker"
    ORCHESTRATOR = "orchestrator"
    EVOLVER = "evolver"
    FULL = "full"


ToolHandler = Callable[[Dict[str, Any], AgentIdentity], Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for an agent-callable ctxforge tool."""

    name: str
    description: str
    parameters: Dict[str, Any]
    permission: AgentPermission
    presets: FrozenSet[ToolPreset]
    handler: ToolHandler
    mutating: bool = False
    approval_gated: bool = False

    def to_json_schema(self) -> Dict[str, Any]:
        """Export as a plain JSON Schema tool descriptor."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def to_openai_schema(self) -> Dict[str, Any]:
        """Export in OpenAI Chat Completions ``tools`` format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_schema(self) -> Dict[str, Any]:
        """Export in Anthropic Messages API ``tools`` format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }

    def to_mcp_schema(self) -> Dict[str, Any]:
        """Export in Model Context Protocol (MCP) ``Tool`` format."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.parameters,
        }


@dataclass
class ToolExecutionResult:
    """Structured, JSON-serializable result from executing an agent tool."""

    tool_name: str
    ok: bool
    data: Any = None
    error: Optional[str] = None
    status: str = "ok"  # "ok" | "error" | "permission_denied" | "validation_error" | "pending_approval"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "ok": self.ok,
            "status": self.status,
            "data": self.data,
            "error": self.error,
            "metadata": dict(self.metadata),
        }
