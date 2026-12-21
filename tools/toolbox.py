"""
Agent Toolbox.

Exposes ctxforge's memory, session, graph, skill, expertise, multi-agent, and
recursive self-improvement (RSI) facades as role-scoped, permission-enforced,
agent-callable tools across OpenAI, Anthropic, JSON Schema, LangChain, and MCP.

Security invariants:
- Fail-closed permission enforcement via ``AgentIdentity``.
- Tenant-scoping fields (``user_id``, ``agent_id``, ``project_id``, ``team_id``,
  ``session_id``) are ALWAYS sourced from ``AgentIdentity`` rather than LLM
  arguments, preventing cross-tenant prompt injection.
- Optional approval gating for high-impact / self-modifying tools.
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional

from ctxforge.core.agent_identity import AgentIdentity, AgentPermission
from ctxforge.core.events import EventType
from ctxforge.core.expertise import TurnOutcome
from ctxforge.core.memory import MemoryType
from ctxforge.core.scoped_memory import MemoryCategory
from ctxforge.core.skill import SkillScope
from ctxforge.engine.services.context_delegator_service import DelegatedTask
from ctxforge.middleware.approval.models import ApprovalRequest
from ctxforge.tools.spec import ToolExecutionResult, ToolPreset, ToolSpec

if TYPE_CHECKING:
    from ctxforge.engine.context_engine import CtxForge
    from ctxforge.middleware.approval.store import ApprovalStore

logger = logging.getLogger(__name__)

# Fields that MUST NOT be spoofed via untrusted LLM tool arguments
_PROTECTED_TENANT_FIELDS = frozenset({"user_id"})


def _json_safe(value: Any) -> Any:
    """Convert Pydantic models, dataclasses, enums, and nested containers to JSON-safe values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _json_safe(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def _validate_arguments(
    schema: Dict[str, Any], arguments: Dict[str, Any]
) -> Optional[str]:
    """Lightweight JSON-Schema type & required-field validation (zero external deps)."""
    if not isinstance(arguments, dict):
        return "Tool arguments must be a JSON object"

    for key in _PROTECTED_TENANT_FIELDS:
        if key in arguments:
            return (
                f"Argument '{key}' is controlled by AgentIdentity and cannot be "
                "supplied by the caller"
            )

    required = schema.get("required", [])
    for req in required:
        if req not in arguments or arguments[req] is None:
            return f"Missing required argument: '{req}'"

    properties = schema.get("properties", {})
    type_map = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    for name, val in arguments.items():
        if val is None or name not in properties:
            continue
        prop = properties[name]
        expected = prop.get("type")
        if expected == "integer" and isinstance(val, bool):
            return f"Argument '{name}' must be an integer, got boolean"
        if expected == "number" and isinstance(val, bool):
            return f"Argument '{name}' must be a number, got boolean"
        py_type = type_map.get(expected)
        if py_type is not None and not isinstance(val, py_type):
            return f"Argument '{name}' must be of type '{expected}'"
        enum_vals = prop.get("enum")
        if enum_vals is not None and val not in enum_vals:
            return f"Argument '{name}' must be one of {enum_vals}"

    return None


class AgentToolbox:
    """Registry and fail-closed dispatcher for agent-callable ctxforge tools."""

    def __init__(
        self,
        engine: CtxForge,
        *,
        approval_store: Optional[ApprovalStore] = None,
        require_approval_for_mutating: bool = False,
    ) -> None:
        self._engine = engine
        self._approval_store = approval_store or engine.approval_store
        self._require_approval_for_mutating = require_approval_for_mutating
        self._tools: Dict[str, ToolSpec] = {}
        self._register_builtin_tools()

    def register_tool(self, spec: ToolSpec) -> None:
        """Register or replace a tool specification."""
        self._tools[spec.name] = spec

    def get_spec(self, name: str) -> Optional[ToolSpec]:
        """Look up a registered tool specification by name."""
        return self._tools.get(name)

    def list_specs(
        self,
        *,
        preset: Optional[ToolPreset] = None,
        identity: Optional[AgentIdentity] = None,
    ) -> List[ToolSpec]:
        """List registered tool specs filtered by preset and/or caller identity."""
        specs = list(self._tools.values())
        if preset is not None and preset != ToolPreset.FULL:
            specs = [s for s in specs if preset in s.presets]
        if identity is not None:
            specs = [s for s in specs if identity.has_permission(s.permission)]
        return specs

    def get_tools(
        self,
        *,
        preset: ToolPreset = ToolPreset.FULL,
        identity: Optional[AgentIdentity] = None,
        format: str = "openai",
    ) -> List[Dict[str, Any]]:
        """Export tool schemas in ``openai``, ``anthropic``, ``json_schema``, or ``mcp`` format."""
        specs = self.list_specs(preset=preset, identity=identity)
        if format == "openai":
            return [s.to_openai_schema() for s in specs]
        if format == "anthropic":
            return [s.to_anthropic_schema() for s in specs]
        if format == "mcp":
            return [s.to_mcp_schema() for s in specs]
        if format == "json_schema":
            return [s.to_json_schema() for s in specs]
        raise ValueError(
            f"Unsupported tool format {format!r}. Expected 'openai', 'anthropic', 'mcp', or 'json_schema'."
        )

    def to_langchain_tools(
        self,
        identity: AgentIdentity,
        *,
        preset: ToolPreset = ToolPreset.FULL,
    ) -> List[Any]:
        """Export permitted tools as LangChain ``StructuredTool`` instances (optional dependency)."""
        try:
            from langchain_core.tools import StructuredTool
        except ImportError:
            raise ImportError(
                "langchain-core is required for to_langchain_tools(). "
                "Install with: pip install ctxforge[langchain]"
            ) from None

        specs = self.list_specs(preset=preset, identity=identity)
        lc_tools: List[Any] = []
        for spec in specs:
            async def _coro(_spec_name: str = spec.name, **kwargs: Any) -> str:
                res = await self.execute_tool(_spec_name, kwargs, identity)
                return json.dumps(res.to_dict(), default=str)

            lc_tools.append(
                StructuredTool.from_function(
                    coroutine=_coro,
                    name=spec.name,
                    description=spec.description,
                )
            )
        return lc_tools

    async def execute_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]],
        identity: AgentIdentity,
    ) -> ToolExecutionResult:
        """Validate, authorize, optionally approval-gate, and execute a tool call."""
        spec = self._tools.get(name)
        if spec is None:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                status="error",
                error=f"Unknown tool: '{name}'",
            )

        if not identity.has_permission(spec.permission):
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                status="permission_denied",
                error=(
                    f"Agent '{identity.agent_id}' (role={identity.role.value}) lacks "
                    f"permission '{spec.permission.value}' required for '{name}'"
                ),
            )

        args = dict(arguments or {})
        validation_err = _validate_arguments(spec.parameters, args)
        if validation_err is not None:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                status="validation_error",
                error=validation_err,
            )

        # Approval gate for high-impact / self-modifying operations
        if (
            self._require_approval_for_mutating
            and spec.approval_gated
            and self._approval_store is not None
        ):
            req = ApprovalRequest(
                session_id=identity.session_id or "global",
                user_id=identity.user_id,
                knowledge_type=f"tool:{name}",
                proposed_content=json.dumps(args, sort_keys=True, default=str),
                proposed_metadata={
                    "tool_name": name,
                    "arguments": args,
                    **identity.to_provenance(),
                },
                reasoning=f"Agent '{identity.agent_id}' requested approval-gated tool '{name}'",
            )
            await self._approval_store.save_request(req)
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                status="pending_approval",
                data={"request_id": req.request_id, "tool_name": name},
                error=f"Tool '{name}' requires approval (request_id={req.request_id})",
            )

        try:
            raw_result = await spec.handler(args, identity)
            return ToolExecutionResult(
                tool_name=name,
                ok=True,
                status="ok",
                data=_json_safe(raw_result),
                metadata={"agent_id": identity.agent_id, "role": identity.role.value},
            )
        except PermissionError as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                status="permission_denied",
                error=str(exc),
            )
        except Exception as exc:
            logger.warning("Agent tool '%s' failed: %s", name, exc)
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                status="error",
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Built-in Tool Registrations
    # ------------------------------------------------------------------

    def _register_builtin_tools(self) -> None:
        all_read: FrozenSet[ToolPreset] = frozenset({
            ToolPreset.READER,
            ToolPreset.WORKER,
            ToolPreset.ORCHESTRATOR,
            ToolPreset.EVOLVER,
            ToolPreset.FULL,
        })
        worker_plus: FrozenSet[ToolPreset] = frozenset({
            ToolPreset.WORKER,
            ToolPreset.ORCHESTRATOR,
            ToolPreset.EVOLVER,
            ToolPreset.FULL,
        })
        orch_only: FrozenSet[ToolPreset] = frozenset({
            ToolPreset.ORCHESTRATOR,
            ToolPreset.FULL,
        })
        evolver_only: FrozenSet[ToolPreset] = frozenset({
            ToolPreset.EVOLVER,
            ToolPreset.FULL,
        })

        # ----- Memory Tools -----
        self.register_tool(ToolSpec(
            name="ctx_search_memories",
            description="Search the user's long-term memories by query text, optional memory types, or tags.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query text."},
                    "limit": {"type": "integer", "description": "Max results (default 10)."},
                    "memory_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional memory types (semantic, episodic, procedural, preference).",
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query"],
            },
            permission=AgentPermission.MEMORY_READ,
            presets=all_read,
            handler=self._h_search_memories,
        ))

        self.register_tool(ToolSpec(
            name="ctx_search_unified",
            description="Search across all configured context stores (memory, expertise, graph, intent notes).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
            permission=AgentPermission.MEMORY_READ,
            presets=all_read,
            handler=self._h_search_unified,
        ))

        self.register_tool(ToolSpec(
            name="ctx_remember",
            description="Store a new long-term memory for the current user with agent provenance.",
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Fact, preference, or insight to remember."},
                    "memory_type": {
                        "type": "string",
                        "enum": ["semantic", "episodic", "procedural", "preference", "tool"],
                    },
                    "importance": {"type": "number"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["content"],
            },
            permission=AgentPermission.MEMORY_WRITE,
            presets=worker_plus,
            mutating=True,
            handler=self._h_remember,
        ))

        self.register_tool(ToolSpec(
            name="ctx_update_memory",
            description="Update content, importance, or tags of an existing memory belonging to the current user.",
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                    "content": {"type": "string"},
                    "importance": {"type": "number"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["memory_id"],
            },
            permission=AgentPermission.MEMORY_WRITE,
            presets=worker_plus,
            mutating=True,
            handler=self._h_update_memory,
        ))

        self.register_tool(ToolSpec(
            name="ctx_supersede_memory",
            description="Replace an outdated memory with a new memory while preserving change history.",
            parameters={
                "type": "object",
                "properties": {
                    "old_memory_id": {"type": "string"},
                    "new_content": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["old_memory_id", "new_content"],
            },
            permission=AgentPermission.MEMORY_WRITE,
            presets=worker_plus,
            mutating=True,
            handler=self._h_supersede_memory,
        ))

        self.register_tool(ToolSpec(
            name="ctx_forget_memory",
            description="Deactivate (soft-delete) or permanently delete a memory belonging to the current user.",
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                    "hard_delete": {"type": "boolean"},
                },
                "required": ["memory_id"],
            },
            permission=AgentPermission.MEMORY_DELETE,
            presets=evolver_only,
            mutating=True,
            approval_gated=True,
            handler=self._h_forget_memory,
        ))

        # ----- Session & Context Health Tools -----
        self.register_tool(ToolSpec(
            name="ctx_get_context_health",
            description="Inspect token usage, section breakdown, and compaction recommendations for the session.",
            parameters={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "current_query": {"type": "string"},
                },
            },
            permission=AgentPermission.SESSION_READ,
            presets=all_read,
            handler=self._h_get_context_health,
        ))

        self.register_tool(ToolSpec(
            name="ctx_query_timeline",
            description="Query recent events or conversation turns from the active session.",
            parameters={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "hours": {"type": "number"},
                    "last_n_turns": {"type": "integer"},
                    "event_types": {"type": "array", "items": {"type": "string"}},
                    "include_tools": {"type": "boolean"},
                    "max_events": {"type": "integer"},
                },
            },
            permission=AgentPermission.SESSION_READ,
            presets=all_read,
            handler=self._h_query_timeline,
        ))

        self.register_tool(ToolSpec(
            name="ctx_manage_context",
            description="Actively compact or prune session history (keep_recent_turns, summarize_history, drop_first_turns).",
            parameters={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "strategy": {
                        "type": "string",
                        "enum": ["keep_recent_turns", "summarize_history", "drop_first_turns"],
                    },
                    "n": {"type": "integer"},
                },
                "required": ["strategy"],
            },
            permission=AgentPermission.SESSION_MANAGE,
            presets=worker_plus,
            mutating=True,
            handler=self._h_manage_context,
        ))

        # ----- Knowledge Graph Tools -----
        self.register_tool(ToolSpec(
            name="ctx_search_graph",
            description="Search nodes, edges, or episodes in the user's knowledge graph, or inspect a node neighborhood.",
            parameters={
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["nodes", "edges", "episodes", "neighborhood"],
                    },
                    "query": {"type": "string"},
                    "node_id": {"type": "string"},
                    "limit": {"type": "integer"},
                    "valid_only": {"type": "boolean"},
                },
            },
            permission=AgentPermission.GRAPH_READ,
            presets=all_read,
            handler=self._h_search_graph,
        ))

        # ----- Multi-Agent Coordination Tools -----
        self.register_tool(ToolSpec(
            name="ctx_publish_blackboard",
            description="Publish a shared finding, decision, or artifact to the team/project blackboard for peer agents.",
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "content": {"type": "string"},
                    "category": {"type": "string"},
                    "priority": {"type": "integer"},
                    "project_id": {"type": "string"},
                },
                "required": ["key", "content"],
            },
            permission=AgentPermission.BLACKBOARD_WRITE,
            presets=worker_plus,
            mutating=True,
            handler=self._h_publish_blackboard,
        ))

        self.register_tool(ToolSpec(
            name="ctx_read_blackboard",
            description="Read shared findings and decisions from the team/project blackboard.",
            parameters={
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "agent_id": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
            permission=AgentPermission.BLACKBOARD_READ,
            presets=all_read,
            handler=self._h_read_blackboard,
        ))

        self.register_tool(ToolSpec(
            name="ctx_delegate_context",
            description="Build a curated, token-budgeted context package for a subagent task.",
            parameters={
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "description": {"type": "string"},
                    "full_task_text": {"type": "string"},
                    "scene_setting": {"type": "string"},
                    "dependencies": {"type": "array", "items": {"type": "string"}},
                    "token_budget": {"type": "integer"},
                    "max_memories": {"type": "integer"},
                    "skill_names": {"type": "array", "items": {"type": "string"}},
                    "include_blackboard": {"type": "boolean"},
                },
                "required": ["task_id", "description", "full_task_text"],
            },
            permission=AgentPermission.DELEGATE_CONTEXT,
            presets=orch_only,
            handler=self._h_delegate_context,
        ))

        self.register_tool(ToolSpec(
            name="ctx_fork_session",
            description="Fork the parent session into an isolated child session for a subagent.",
            parameters={
                "type": "object",
                "properties": {
                    "child_agent_id": {"type": "string"},
                    "parent_session_id": {"type": "string"},
                    "branch_name": {"type": "string"},
                    "seed_mode": {
                        "type": "string",
                        "enum": ["summary_and_recent", "summary_only", "full", "empty"],
                    },
                    "keep_recent_events": {"type": "integer"},
                },
                "required": ["child_agent_id"],
            },
            permission=AgentPermission.SESSION_FORK,
            presets=orch_only,
            mutating=True,
            handler=self._h_fork_session,
        ))

        self.register_tool(ToolSpec(
            name="ctx_merge_session",
            description="Merge a child subagent session's summary, events, or observations back into the parent session.",
            parameters={
                "type": "object",
                "properties": {
                    "child_session_id": {"type": "string"},
                    "parent_session_id": {"type": "string"},
                    "strategy": {
                        "type": "string",
                        "enum": ["summary", "events", "observations"],
                    },
                    "publish_to_blackboard": {"type": "boolean"},
                },
                "required": ["child_session_id"],
            },
            permission=AgentPermission.SESSION_MERGE,
            presets=orch_only,
            mutating=True,
            handler=self._h_merge_session,
        ))

        # ----- Skills Tools -----
        self.register_tool(ToolSpec(
            name="ctx_list_skills",
            description="List available skills (metadata only) or match skills for a query.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "category": {"type": "string"},
                    "threshold": {"type": "number"},
                },
            },
            permission=AgentPermission.SKILL_READ,
            presets=all_read,
            handler=self._h_list_skills,
        ))

        self.register_tool(ToolSpec(
            name="ctx_load_skill",
            description="Load full workflow instructions for a specific skill by name.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                },
                "required": ["name"],
            },
            permission=AgentPermission.SKILL_READ,
            presets=all_read,
            handler=self._h_load_skill,
        ))

        self.register_tool(ToolSpec(
            name="ctx_record_skill_outcome",
            description="Record whether an activated skill succeeded or failed to improve future ranking.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "success": {"type": "boolean"},
                    "scope": {"type": "string", "enum": ["base", "user", "project"]},
                    "confidence": {"type": "number"},
                },
                "required": ["name", "success"],
            },
            permission=AgentPermission.MEMORY_WRITE,
            presets=worker_plus,
            mutating=True,
            handler=self._h_record_skill_outcome,
        ))

        self.register_tool(ToolSpec(
            name="ctx_propose_skill",
            description="Author or register a candidate project skill, or extract reusable skills from a session.",
            parameters={
                "type": "object",
                "properties": {
                    "from_session_id": {"type": "string"},
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "content": {"type": "string"},
                    "triggers": {"type": "array", "items": {"type": "string"}},
                    "category": {"type": "string"},
                },
            },
            permission=AgentPermission.SKILL_PROPOSE,
            presets=evolver_only,
            mutating=True,
            handler=self._h_propose_skill,
        ))

        self.register_tool(ToolSpec(
            name="ctx_execute_skill",
            description="Execute a skill's script inside the configured runtime sandbox.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "args": {"type": "object"},
                    "script_name": {"type": "string"},
                },
                "required": ["name"],
            },
            permission=AgentPermission.SKILL_EXECUTE,
            presets=evolver_only,
            mutating=True,
            approval_gated=True,
            handler=self._h_execute_skill,
        ))

        self.register_tool(ToolSpec(
            name="ctx_promote_skill",
            description="Promote a proven skill from project scope to user scope (or user to base).",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "from_scope": {"type": "string", "enum": ["project", "user"]},
                    "to_scope": {"type": "string", "enum": ["user", "base"]},
                },
                "required": ["name", "from_scope", "to_scope"],
            },
            permission=AgentPermission.SKILL_PROMOTE,
            presets=evolver_only,
            mutating=True,
            approval_gated=True,
            handler=self._h_promote_skill,
        ))

        self.register_tool(ToolSpec(
            name="ctx_retire_skills",
            description="Retire underperforming project skills that fall below a minimum success rate.",
            parameters={
                "type": "object",
                "properties": {
                    "min_success_rate": {"type": "number"},
                    "min_usage_count": {"type": "integer"},
                },
            },
            permission=AgentPermission.SKILL_RETIRE,
            presets=evolver_only,
            mutating=True,
            approval_gated=True,
            handler=self._h_retire_skills,
        ))

        # ----- Expertise & RSI Evolution Tools -----
        self.register_tool(ToolSpec(
            name="ctx_retrieve_expertise",
            description="Retrieve relevant strategies, heuristics, or pitfall warnings from an expertise domain.",
            parameters={
                "type": "object",
                "properties": {
                    "expertise_id": {"type": "string"},
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["expertise_id", "query"],
            },
            permission=AgentPermission.EXPERTISE_READ,
            presets=all_read,
            handler=self._h_retrieve_expertise,
        ))

        self.register_tool(ToolSpec(
            name="ctx_reflect_and_curate",
            description="Run reflection and curation on a completed turn to evolve an expertise knowledge base.",
            parameters={
                "type": "object",
                "properties": {
                    "expertise_id": {"type": "string"},
                    "user_input": {"type": "string"},
                    "assistant_response": {"type": "string"},
                    "expertise_items_used": {"type": "array", "items": {"type": "string"}},
                    "outcome": {"type": "string", "enum": ["success", "failure", "partial", "unknown"]},
                    "ground_truth": {"type": "string"},
                },
                "required": ["expertise_id", "user_input", "assistant_response", "outcome"],
            },
            permission=AgentPermission.EXPERTISE_EVOLVE,
            presets=evolver_only,
            mutating=True,
            handler=self._h_reflect_and_curate,
        ))

        self.register_tool(ToolSpec(
            name="ctx_snapshot_expertise",
            description="Create a versioned checkpoint snapshot of an expertise knowledge base.",
            parameters={
                "type": "object",
                "properties": {
                    "expertise_id": {"type": "string"},
                    "version": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["expertise_id", "version"],
            },
            permission=AgentPermission.EXPERTISE_EVOLVE,
            presets=evolver_only,
            mutating=True,
            handler=self._h_snapshot_expertise,
        ))

        self.register_tool(ToolSpec(
            name="ctx_rollback_expertise",
            description="Restore an expertise knowledge base to a prior checkpoint snapshot version.",
            parameters={
                "type": "object",
                "properties": {
                    "expertise_id": {"type": "string"},
                    "version": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["expertise_id", "version"],
            },
            permission=AgentPermission.EXPERTISE_ROLLBACK,
            presets=evolver_only,
            mutating=True,
            approval_gated=True,
            handler=self._h_rollback_expertise,
        ))

        self.register_tool(ToolSpec(
            name="ctx_begin_evolution_cycle",
            description="Begin a transactional RSI evolution cycle by snapshotting expertise baseline state.",
            parameters={
                "type": "object",
                "properties": {
                    "expertise_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "baseline_metrics": {"type": "object"},
                },
                "required": ["expertise_id"],
            },
            permission=AgentPermission.EXPERTISE_EVOLVE,
            presets=evolver_only,
            mutating=True,
            handler=self._h_begin_evolution_cycle,
        ))

        self.register_tool(ToolSpec(
            name="ctx_commit_evolution_cycle",
            description="Commit an active RSI evolution cycle and compute diff + metric deltas.",
            parameters={
                "type": "object",
                "properties": {
                    "cycle_id": {"type": "string"},
                    "post_metrics": {"type": "object"},
                },
                "required": ["cycle_id"],
            },
            permission=AgentPermission.EXPERTISE_EVOLVE,
            presets=evolver_only,
            mutating=True,
            handler=self._h_commit_evolution_cycle,
        ))

        self.register_tool(ToolSpec(
            name="ctx_rollback_evolution_cycle",
            description="Roll back an active RSI evolution cycle to its pre-cycle snapshot.",
            parameters={
                "type": "object",
                "properties": {
                    "cycle_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["cycle_id"],
            },
            permission=AgentPermission.EXPERTISE_ROLLBACK,
            presets=evolver_only,
            mutating=True,
            approval_gated=True,
            handler=self._h_rollback_evolution_cycle,
        ))

        self.register_tool(ToolSpec(
            name="ctx_consolidate_memories",
            description="Run memory decay, deduplication, and low-importance pruning for the current user.",
            parameters={"type": "object", "properties": {}},
            permission=AgentPermission.CONSOLIDATE,
            presets=evolver_only,
            mutating=True,
            handler=self._h_consolidate_memories,
        ))

        self.register_tool(ToolSpec(
            name="ctx_run_sleep_cycle",
            description="Run an offline maintenance cycle combining memory consolidation and skill curation.",
            parameters={
                "type": "object",
                "properties": {
                    "auto_retire_skills": {"type": "boolean"},
                    "auto_promote_skills": {"type": "boolean"},
                },
            },
            permission=AgentPermission.CONSOLIDATE,
            presets=evolver_only,
            mutating=True,
            approval_gated=True,
            handler=self._h_run_sleep_cycle,
        ))

    # ------------------------------------------------------------------
    # Tool Handlers (always scoped by trusted AgentIdentity)
    # ------------------------------------------------------------------

    async def _h_search_memories(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        raw_types = args.get("memory_types")
        mem_types = [MemoryType(t) for t in raw_types] if raw_types else None
        items = await self._engine.memory.search(
            user_id=identity.user_id,
            query=args["query"],
            limit=int(args.get("limit", 10)),
            memory_types=mem_types,
            tags=args.get("tags"),
        )
        return [
            {
                "memory_id": m.memory_id,
                "content": m.content,
                "type": m.type.value,
                "importance": m.importance,
                "tags": m.tags,
            }
            for m in items
        ]

    async def _h_search_unified(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        return await self._engine.memory.search_unified(
            query=args["query"],
            user_id=identity.user_id,
            sources=args.get("sources"),
            max_results=int(args.get("max_results", 10)),
        )

    async def _h_remember(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        mtype = MemoryType(args["memory_type"]) if args.get("memory_type") else MemoryType.SEMANTIC
        item = await self._engine.memory.remember(
            user_id=identity.user_id,
            content=args["content"],
            memory_type=mtype,
            importance=float(args.get("importance", 0.5)),
            tags=args.get("tags"),
            metadata=identity.to_provenance(),
            agent_id=identity.agent_id,
            session_id=identity.session_id,
        )
        return {"memory_id": item.memory_id, "content": item.content, "type": item.type.value}

    async def _h_update_memory(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        updated = await self._engine.memory.update(
            memory_id=args["memory_id"],
            user_id=identity.user_id,
            content=args.get("content"),
            importance=args.get("importance"),
            tags=args.get("tags"),
            agent_id=identity.agent_id,
        )
        if updated is None:
            return {"updated": False, "memory_id": args["memory_id"]}
        return {"updated": True, "memory_id": updated.memory_id, "content": updated.content}

    async def _h_supersede_memory(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        new_mem = await self._engine.memory.supersede(
            user_id=identity.user_id,
            old_memory_id=args["old_memory_id"],
            new_content=args["new_content"],
            rationale=args.get("rationale"),
            agent_id=identity.agent_id,
        )
        return {
            "new_memory_id": new_mem.memory_id,
            "old_memory_id": args["old_memory_id"],
            "content": new_mem.content,
        }

    async def _h_forget_memory(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        ok = await self._engine.memory.forget(
            memory_id=args["memory_id"],
            user_id=identity.user_id,
            hard_delete=bool(args.get("hard_delete", False)),
        )
        return {"forgotten": ok, "memory_id": args["memory_id"]}

    async def _h_get_context_health(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        sid = args.get("session_id") or identity.session_id
        if not sid:
            raise ValueError("session_id must be set on AgentIdentity or provided in arguments")
        return await self._engine.sessions.get_health(
            session_id=sid,
            user_id=identity.user_id,
            current_query=args.get("current_query", ""),
        )

    async def _h_query_timeline(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        sid = args.get("session_id") or identity.session_id
        if not sid:
            raise ValueError("session_id must be set on AgentIdentity or provided in arguments")
        raw_types = args.get("event_types")
        etypes = [EventType(t) for t in raw_types] if raw_types else None
        res = await self._engine.sessions.query_timeline(
            session_id=sid,
            user_id=identity.user_id,
            hours=args.get("hours"),
            last_n_turns=args.get("last_n_turns"),
            event_types=etypes,
            include_tools=bool(args.get("include_tools", True)),
            max_events=int(args.get("max_events", 50)),
        )
        return {
            "count": len(res.events),
            "events": [
                {"event_id": e.event_id, "type": e.type.value, "content": e.content}
                for e in res.events
            ],
        }

    async def _h_manage_context(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        sid = args.get("session_id") or identity.session_id
        if not sid:
            raise ValueError("session_id must be set on AgentIdentity or provided in arguments")
        return await self._engine.sessions.manage_context(
            session_id=sid,
            user_id=identity.user_id,
            strategy=args["strategy"],
            n=args.get("n"),
        )

    async def _h_search_graph(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        scope = args.get("scope", "nodes")
        query = args.get("query", "")
        limit = int(args.get("limit", 20))
        valid_only = bool(args.get("valid_only", True))
        if scope == "neighborhood":
            node_id = args.get("node_id")
            if not node_id:
                raise ValueError("node_id is required when scope='neighborhood'")
            return await self._engine.graph.get_neighborhood(
                user_id=identity.user_id,
                node_id=node_id,
                limit=limit,
                valid_only=valid_only,
            )
        if scope == "edges":
            return await self._engine.graph.search_edges(
                user_id=identity.user_id,
                query=query,
                limit=limit,
                valid_only=valid_only,
                center_node_id=args.get("node_id"),
            )
        if scope == "episodes":
            return await self._engine.graph.search_episodes(
                user_id=identity.user_id,
                query=query,
                limit=limit,
            )
        return await self._engine.graph.search_nodes(
            user_id=identity.user_id,
            query=query,
            limit=limit,
        )

    async def _h_publish_blackboard(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        project_id = identity.project_id or args.get("project_id") or "default"
        raw_cat = args.get("category")
        category = MemoryCategory(raw_cat) if raw_cat else MemoryCategory.CONTEXT
        return await self._engine.agents.publish_to_blackboard(
            project_id=project_id,
            key=args["key"],
            content=args["content"],
            agent_id=identity.agent_id,
            category=category,
            team_id=identity.team_id,
            priority=int(args.get("priority", 5)),
        )

    async def _h_read_blackboard(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        project_id = identity.project_id or args.get("project_id") or "default"
        return await self._engine.agents.read_blackboard(
            project_id=project_id,
            team_id=identity.team_id,
            agent_id=args.get("agent_id"),
            limit=int(args.get("limit", 50)),
        )

    async def _h_delegate_context(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        task = DelegatedTask(
            task_id=args["task_id"],
            description=args["description"],
            full_task_text=args["full_task_text"],
            scene_setting=args.get("scene_setting", ""),
            dependencies=args.get("dependencies"),
        )
        ctx = await self._engine.agents.delegate_context(
            user_id=identity.user_id,
            task=task,
            parent_session_id=identity.session_id,
            token_budget=args.get("token_budget"),
            max_memories=args.get("max_memories"),
            include_blackboard=bool(args.get("include_blackboard", True)),
            project_id=identity.project_id,
            team_id=identity.team_id,
            skill_names=args.get("skill_names"),
        )
        return {
            "session_id": ctx.session_id,
            "prompt": ctx.to_prompt(),
            "section_names": [s.name for s in ctx.sections],
            "memory_count": len(ctx.memories),
        }

    async def _h_fork_session(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        parent_sid = args.get("parent_session_id") or identity.session_id
        if not parent_sid:
            raise ValueError("parent_session_id must be set on AgentIdentity or provided in arguments")
        return await self._engine.agents.fork_session(
            parent_session_id=parent_sid,
            user_id=identity.user_id,
            child_agent_id=args["child_agent_id"],
            branch_name=args.get("branch_name"),
            seed_mode=args.get("seed_mode", "summary_and_recent"),
            keep_recent_events=int(args.get("keep_recent_events", 4)),
        )

    async def _h_merge_session(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        parent_sid = args.get("parent_session_id") or identity.session_id
        if not parent_sid:
            raise ValueError("parent_session_id must be set on AgentIdentity or provided in arguments")
        return await self._engine.agents.merge_session(
            child_session_id=args["child_session_id"],
            parent_session_id=parent_sid,
            user_id=identity.user_id,
            strategy=args.get("strategy", "summary"),
            publish_to_blackboard=bool(args.get("publish_to_blackboard", False)),
            project_id=identity.project_id,
            team_id=identity.team_id,
        )

    async def _h_list_skills(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        query = args.get("query")
        if query:
            matches = await self._engine.skills.match(
                query=query,
                user_id=identity.user_id,
                project_id=identity.project_id,
                threshold=float(args.get("threshold", 0.7)),
            )
            return [
                {
                    "name": m.skill.name,
                    "description": m.skill.description,
                    "confidence": m.confidence,
                    "reason": m.match_reason,
                }
                for m in matches
            ]
        skills = await self._engine.skills.list_available(
            user_id=identity.user_id,
            project_id=identity.project_id,
            category=args.get("category"),
        )
        return [
            {
                "name": s.name,
                "description": s.description,
                "scope": s.scope.value,
                "category": s.category,
                "triggers": s.triggers,
            }
            for s in skills
        ]

    async def _h_load_skill(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        skill = await self._engine.skills.load(
            name=args["name"],
            user_id=identity.user_id,
            project_id=identity.project_id,
        )
        if skill is None:
            return None
        return {
            "name": skill.name,
            "description": skill.description,
            "scope": skill.scope.value,
            "content": skill.content,
            "triggers": skill.triggers,
            "prerequisites": skill.prerequisites,
        }

    async def _h_record_skill_outcome(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        scope = SkillScope(args.get("scope", "project"))
        if scope == SkillScope.PROJECT:
            scope_id = identity.project_id or "default"
        elif scope == SkillScope.USER:
            scope_id = identity.user_id
        else:
            scope_id = "system"
        return await self._engine.skills.record_outcome(
            name=args["name"],
            scope=scope,
            scope_id=scope_id,
            success=bool(args["success"]),
            confidence=float(args.get("confidence", 0.8)),
            session_id=identity.session_id,
        )

    async def _h_propose_skill(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        project_id = identity.project_id or "default"
        from_sid = args.get("from_session_id")
        if from_sid:
            skills = await self._engine.skills.propose_from_session(
                session_id=from_sid,
                user_id=identity.user_id,
                project_id=project_id,
            )
            return [{"name": s.name, "description": s.description} for s in skills]
        if not args.get("name") or not args.get("content"):
            raise ValueError("Provide either 'from_session_id' or both 'name' and 'content'")
        skill = await self._engine.skills.register(
            name=args["name"],
            description=args.get("description", args["name"]),
            content=args["content"],
            scope="project",
            scope_id=project_id,
            triggers=args.get("triggers"),
            category=args.get("category"),
        )
        return {"name": skill.name, "scope": skill.scope.value, "scope_id": skill.scope_id}

    async def _h_execute_skill(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        res = await self._engine.skills.execute(
            name=args["name"],
            args=args.get("args"),
            script_name=args.get("script_name"),
            user_id=identity.user_id,
            project_id=identity.project_id,
        )
        return {
            "skill_name": res.skill_name,
            "status": res.status,
            "return_value": res.return_value,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "detail": res.detail,
        }

    async def _h_promote_skill(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        from_scope = SkillScope(args["from_scope"])
        to_scope = SkillScope(args["to_scope"])
        from_id = (
            (identity.project_id or "default")
            if from_scope == SkillScope.PROJECT
            else identity.user_id
        )
        to_id = identity.user_id if to_scope == SkillScope.USER else "system"
        promoted = await self._engine.skills.promote(
            name=args["name"],
            from_scope=from_scope,
            from_scope_id=from_id,
            to_scope=to_scope,
            to_scope_id=to_id,
        )
        if promoted is None:
            return {"promoted": False, "name": args["name"]}
        return {
            "promoted": True,
            "name": promoted.name,
            "scope": promoted.scope.value,
            "scope_id": promoted.scope_id,
        }

    async def _h_retire_skills(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        project_id = identity.project_id or "default"
        retired = await self._engine.skills.retire_underperforming(
            scope=SkillScope.PROJECT,
            scope_id=project_id,
            min_success_rate=float(args.get("min_success_rate", 0.3)),
            min_usage_count=int(args.get("min_usage_count", 5)),
        )
        return {"retired": retired}

    async def _h_retrieve_expertise(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        items = await self._engine.expertise.retrieve(
            expertise_id=args["expertise_id"],
            query=args["query"],
            limit=int(args.get("limit", 10)),
        )
        return [
            {
                "item_id": i.item_id,
                "section": i.section.value,
                "content": i.content,
                "effectiveness_score": i.effectiveness_score,
            }
            for i in items
        ]

    async def _h_reflect_and_curate(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        updated = await self._engine.expertise.reflect_and_curate(
            session_id=identity.session_id or "evo-session",
            user_input=args["user_input"],
            assistant_response=args["assistant_response"],
            expertise_items_used=list(args.get("expertise_items_used") or []),
            outcome=TurnOutcome(args["outcome"]),
            expertise_id=args["expertise_id"],
            ground_truth=args.get("ground_truth"),
        )
        return {
            "curated": updated is not None,
            "expertise_id": args["expertise_id"],
            "version": updated.version if updated is not None else None,
        }

    async def _h_snapshot_expertise(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        snap = await self._engine.expertise.snapshot(
            expertise_id=args["expertise_id"],
            version=args["version"],
            created_by=identity.agent_id,
            description=args.get("description", ""),
        )
        return {
            "snapshot_id": snap.snapshot_id,
            "expertise_id": snap.expertise_id,
            "version": snap.version,
            "item_count": len(snap.items),
        }

    async def _h_rollback_expertise(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        restored = await self._engine.expertise.rollback(
            expertise_id=args["expertise_id"],
            version=args["version"],
            reason=args.get("reason", ""),
            agent_id=identity.agent_id,
        )
        return {
            "expertise_id": restored.expertise_id,
            "version": restored.version,
            "item_count": len(restored.items),
            "rolled_back_to_snapshot": args["version"],
        }

    async def _h_begin_evolution_cycle(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        return await self._engine.evolution.begin_cycle(
            expertise_id=args["expertise_id"],
            agent_id=identity.agent_id,
            reason=args.get("reason", ""),
            baseline_metrics=args.get("baseline_metrics"),
        )

    async def _h_commit_evolution_cycle(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        return await self._engine.evolution.commit_cycle(
            cycle_id=args["cycle_id"],
            post_metrics=args.get("post_metrics"),
        )

    async def _h_rollback_evolution_cycle(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        restored = await self._engine.evolution.rollback_cycle(
            cycle_id=args["cycle_id"],
            reason=args.get("reason", ""),
        )
        return {
            "cycle_id": args["cycle_id"],
            "expertise_id": restored.expertise_id,
            "version": restored.version,
            "item_count": len(restored.items),
        }

    async def _h_consolidate_memories(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        report = await self._engine.memory.consolidate(user_id=identity.user_id)
        return {
            "decayed": report.decayed,
            "merged": report.merged,
            "pruned": report.pruned,
            "errors": report.errors,
        }

    async def _h_run_sleep_cycle(self, args: Dict[str, Any], identity: AgentIdentity) -> Any:
        return await self._engine.evolution.run_sleep_cycle(
            user_id=identity.user_id,
            project_id=identity.project_id,
            auto_retire_skills=bool(args.get("auto_retire_skills", False)),
            auto_promote_skills=bool(args.get("auto_promote_skills", False)),
        )
