"""
Agent-callable tool surface and Model Context Protocol (MCP) adapter for ctxforge.
"""
from ctxforge.tools.mcp_adapter import MCP_PROTOCOL_VERSION, MCPToolBridge
from ctxforge.tools.spec import ToolExecutionResult, ToolPreset, ToolSpec
from ctxforge.tools.toolbox import AgentToolbox

__all__ = [
    "AgentToolbox",
    "MCP_PROTOCOL_VERSION",
    "MCPToolBridge",
    "ToolExecutionResult",
    "ToolPreset",
    "ToolSpec",
]
