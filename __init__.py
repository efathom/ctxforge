"""
ctxforge - A highly extensible and configurable context engine framework for LLM agents.

This framework provides:
- Modular architecture with pluggable components
- Protocol-based extensibility for custom implementations
- Configuration-driven setup via YAML/JSON
- Comprehensive middleware pipeline
- Multi-provider LLM support
- Flexible storage backends
- Advanced retrieval strategies
"""

__version__ = "0.1.0"
__author__ = "ctxforge Team"

# Attach a NullHandler so importing ctxforge never emits "no handlers found"
# warnings when the application has not configured logging. Applications should
# call ctxforge.utils.logging.setup_logging() to enable output.
import logging as _logging

_logging.getLogger(__name__).addHandler(_logging.NullHandler())

from ctxforge.core.agent_identity import (
    AgentIdentity,
    AgentPermission,
    AgentRole,
)
from ctxforge.core.context import Context
from ctxforge.core.events import Event, EventType
from ctxforge.core.exceptions import (
    ConfigurationError,
    ContextEngineError,
    LLMError,
    StorageError,
    ValidationError,
)
from ctxforge.core.memory import MemoryItem, MemoryType
from ctxforge.core.session import Session, SessionState
from ctxforge.engine.context_engine import CtxForge
from ctxforge.engine.facades import (
    BlackboardEntry,
    EvolutionCycle,
    ForkedSessionResult,
    MergeSessionResult,
    SleepCycleReport,
)
from ctxforge.engine.services.context_delegator_service import DelegatedTask
from ctxforge.tools import (
    AgentToolbox,
    MCPToolBridge,
    ToolExecutionResult,
    ToolPreset,
    ToolSpec,
)

__all__ = [
    # Engine entrypoint
    "CtxForge",
    # Agent identity & permissions
    "AgentIdentity",
    "AgentPermission",
    "AgentRole",
    # Multi-agent & RSI models
    "BlackboardEntry",
    "DelegatedTask",
    "EvolutionCycle",
    "ForkedSessionResult",
    "MergeSessionResult",
    "SleepCycleReport",
    # Agent toolbox & MCP
    "AgentToolbox",
    "MCPToolBridge",
    "ToolExecutionResult",
    "ToolPreset",
    "ToolSpec",
    # Core data structures
    "Event",
    "EventType",
    "Session",
    "SessionState",
    "MemoryItem",
    "MemoryType",
    "Context",
    # Exceptions
    "ContextEngineError",
    "ConfigurationError",
    "StorageError",
    "LLMError",
    "ValidationError",
]

