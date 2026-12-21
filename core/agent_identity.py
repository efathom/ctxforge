"""
Agent Identity and Permission Model.

Provides trusted caller identity, role-based permission presets, and provenance
tracking for multi-agent coordination, recursive self-improving (RSI) loops,
and agent-callable tool execution.

Security invariant:
    Tenant scoping fields (``user_id``, ``project_id``, ``session_id``,
    ``agent_id``, ``team_id``) are supplied by the host via ``AgentIdentity``
    and MUST NEVER be overridden by untrusted LLM tool arguments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Optional


class AgentRole(str, Enum):
    """Built-in capability roles for agents interacting with ctxforge."""

    READER = "reader"
    WORKER = "worker"
    ORCHESTRATOR = "orchestrator"
    EVOLVER = "evolver"
    ADMIN = "admin"


class AgentPermission(str, Enum):
    """Fine-grained permissions governing facade and toolbox operations."""

    # Memory
    MEMORY_READ = "memory:read"
    MEMORY_WRITE = "memory:write"
    MEMORY_DELETE = "memory:delete"

    # Sessions & context window
    SESSION_READ = "session:read"
    SESSION_MANAGE = "session:manage"
    SESSION_FORK = "session:fork"
    SESSION_MERGE = "session:merge"

    # Multi-agent coordination
    DELEGATE_CONTEXT = "agent:delegate"
    BLACKBOARD_READ = "blackboard:read"
    BLACKBOARD_WRITE = "blackboard:write"

    # Knowledge graph
    GRAPH_READ = "graph:read"

    # Skills
    SKILL_READ = "skill:read"
    SKILL_PROPOSE = "skill:propose"
    SKILL_EXECUTE = "skill:execute"
    SKILL_PROMOTE = "skill:promote"
    SKILL_RETIRE = "skill:retire"

    # Expertise & evolution
    EXPERTISE_READ = "expertise:read"
    EXPERTISE_EVOLVE = "expertise:evolve"
    EXPERTISE_ROLLBACK = "expertise:rollback"
    CONSOLIDATE = "evolution:consolidate"


_READER_PERMISSIONS: FrozenSet[AgentPermission] = frozenset({
    AgentPermission.MEMORY_READ,
    AgentPermission.SESSION_READ,
    AgentPermission.BLACKBOARD_READ,
    AgentPermission.GRAPH_READ,
    AgentPermission.SKILL_READ,
    AgentPermission.EXPERTISE_READ,
})

_WORKER_PERMISSIONS: FrozenSet[AgentPermission] = _READER_PERMISSIONS | frozenset({
    AgentPermission.MEMORY_WRITE,
    AgentPermission.SESSION_MANAGE,
    AgentPermission.BLACKBOARD_WRITE,
})

_ORCHESTRATOR_PERMISSIONS: FrozenSet[AgentPermission] = _WORKER_PERMISSIONS | frozenset({
    AgentPermission.SESSION_FORK,
    AgentPermission.SESSION_MERGE,
    AgentPermission.DELEGATE_CONTEXT,
})

_EVOLVER_PERMISSIONS: FrozenSet[AgentPermission] = _WORKER_PERMISSIONS | frozenset({
    AgentPermission.MEMORY_DELETE,
    AgentPermission.SKILL_PROPOSE,
    AgentPermission.SKILL_EXECUTE,
    AgentPermission.SKILL_PROMOTE,
    AgentPermission.SKILL_RETIRE,
    AgentPermission.EXPERTISE_EVOLVE,
    AgentPermission.EXPERTISE_ROLLBACK,
    AgentPermission.CONSOLIDATE,
})

_ALL_PERMISSIONS: FrozenSet[AgentPermission] = frozenset(AgentPermission)

ROLE_PERMISSIONS: Dict[AgentRole, FrozenSet[AgentPermission]] = {
    AgentRole.READER: _READER_PERMISSIONS,
    AgentRole.WORKER: _WORKER_PERMISSIONS,
    AgentRole.ORCHESTRATOR: _ORCHESTRATOR_PERMISSIONS,
    AgentRole.EVOLVER: _EVOLVER_PERMISSIONS,
    AgentRole.ADMIN: _ALL_PERMISSIONS,
}


@dataclass(frozen=True)
class AgentIdentity:
    """Trusted identity and permission scope for an agent invocation.

    Attributes:
        user_id: Tenant / end-user identifier (required).
        agent_id: Logical identifier of the calling agent (used for provenance).
        role: Capability role determining default permissions.
        session_id: Active session identifier, if bound to a session.
        project_id: Active project identifier for scoped memories, blackboard,
            and project-scoped skills.
        team_id: Optional team/swarm namespace for isolating blackboard entries
            among collaborating agents within the same project.
        parent_agent_id: Optional parent agent identifier for hierarchical
            multi-agent delegation.
        extra_permissions: Additional permissions granted beyond ``role``.
        denied_permissions: Explicit denials that override both ``role`` and
            ``extra_permissions``.
        metadata: Arbitrary caller metadata (e.g. trace_id, model name).
    """

    user_id: str
    agent_id: str = "default-agent"
    role: AgentRole = AgentRole.WORKER
    session_id: Optional[str] = None
    project_id: Optional[str] = None
    team_id: Optional[str] = None
    parent_agent_id: Optional[str] = None
    extra_permissions: FrozenSet[AgentPermission] = field(default_factory=frozenset)
    denied_permissions: FrozenSet[AgentPermission] = field(default_factory=frozenset)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.user_id or not self.user_id.strip():
            raise ValueError("AgentIdentity.user_id must be a non-empty string")
        if not self.agent_id or not self.agent_id.strip():
            raise ValueError("AgentIdentity.agent_id must be a non-empty string")

    @property
    def effective_permissions(self) -> FrozenSet[AgentPermission]:
        """Return effective permissions after applying extra grants and denials."""
        base = ROLE_PERMISSIONS.get(self.role, frozenset())
        return (base | self.extra_permissions) - self.denied_permissions

    def has_permission(self, permission: AgentPermission) -> bool:
        """Return True if this identity holds ``permission``."""
        return permission in self.effective_permissions

    def require_permission(self, permission: AgentPermission) -> None:
        """Raise PermissionError if this identity lacks ``permission``."""
        if not self.has_permission(permission):
            raise PermissionError(
                f"Agent '{self.agent_id}' (role={self.role.value}) lacks "
                f"required permission '{permission.value}'"
            )

    def with_child_agent(
        self,
        agent_id: str,
        *,
        role: AgentRole = AgentRole.WORKER,
        session_id: Optional[str] = None,
        extra_permissions: FrozenSet[AgentPermission] = frozenset(),
        denied_permissions: FrozenSet[AgentPermission] = frozenset(),
    ) -> "AgentIdentity":
        """Derive a child identity scoped to the same tenant/project/team.

        Note: To prevent privilege escalation, a child identity inherits the
        parent's explicit ``denied_permissions`` in addition to any child denials.
        """
        return AgentIdentity(
            user_id=self.user_id,
            agent_id=agent_id,
            role=role,
            session_id=session_id if session_id is not None else self.session_id,
            project_id=self.project_id,
            team_id=self.team_id,
            parent_agent_id=self.agent_id,
            extra_permissions=extra_permissions,
            denied_permissions=self.denied_permissions | denied_permissions,
            metadata=dict(self.metadata),
        )

    def to_provenance(self) -> Dict[str, Any]:
        """Return a compact provenance dict suitable for attaching to stored items."""
        prov: Dict[str, Any] = {
            "created_by_agent": self.agent_id,
            "agent_role": self.role.value,
        }
        if self.parent_agent_id:
            prov["parent_agent_id"] = self.parent_agent_id
        if self.team_id:
            prov["team_id"] = self.team_id
        if self.project_id:
            prov["project_id"] = self.project_id
        return prov
