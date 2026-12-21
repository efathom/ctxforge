"""
Multi-Agent Facade.

Provides first-class coordination primitives for multi-agent systems:
- Scoped context delegation (via ContextDelegator + blackboard + skills)
- Session forking with lineage tracking (default seed mode: ``summary_and_recent``)
- Session merging back into a parent session (``summary``, ``events``, ``observations``)
- Shared team/project blackboard backed by ScopedMemoryService
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ctxforge.core.context import Context, ContextSection
from ctxforge.core.events import Event, EventType
from ctxforge.core.scoped_memory import MemoryCategory, MemoryScope, ScopedMemory
from ctxforge.core.session import Session
from ctxforge.engine.services.context_delegator_service import (
    ContextDelegator,
    DelegatedTask,
)
from ctxforge.engine.services.scoped_memory_service import ScopedMemoryService
from ctxforge.storage.memory.scoped_memory import InMemoryScopedMemoryStore

if TYPE_CHECKING:
    from ctxforge.engine.context_engine import CtxForge

logger = logging.getLogger(__name__)


@dataclass
class ForkedSessionResult:
    """Result of forking a parent session for a child subagent."""

    child_session_id: str
    parent_session_id: str
    agent_id: str
    branch_name: Optional[str] = None
    seed_mode: str = "summary_and_recent"
    seeded_event_count: int = 0
    forked_from_event_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "child_session_id": self.child_session_id,
            "parent_session_id": self.parent_session_id,
            "agent_id": self.agent_id,
            "branch_name": self.branch_name,
            "seed_mode": self.seed_mode,
            "seeded_event_count": self.seeded_event_count,
            "forked_from_event_id": self.forked_from_event_id,
        }


@dataclass
class MergeSessionResult:
    """Result of merging a child subagent session back into its parent."""

    child_session_id: str
    parent_session_id: str
    strategy: str
    events_merged: int = 0
    summary_added: Optional[str] = None
    blackboard_entries_saved: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "child_session_id": self.child_session_id,
            "parent_session_id": self.parent_session_id,
            "strategy": self.strategy,
            "events_merged": self.events_merged,
            "summary_added": self.summary_added,
            "blackboard_entries_saved": self.blackboard_entries_saved,
        }


@dataclass
class BlackboardEntry:
    """A shared artifact or finding published on a project/team blackboard."""

    key: str
    content: str
    category: str
    agent_id: str
    project_id: str
    team_id: Optional[str] = None
    priority: int = 5
    metadata: Dict[str, Any] = field(default_factory=dict)
    updated_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "content": self.content,
            "category": self.category,
            "agent_id": self.agent_id,
            "project_id": self.project_id,
            "team_id": self.team_id,
            "priority": self.priority,
            "metadata": dict(self.metadata),
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class MultiAgentFacade:
    """Typed facade for multi-agent context delegation, session fork/merge, and blackboard."""

    def __init__(
        self,
        engine: CtxForge,
        *,
        context_delegator: Optional[ContextDelegator] = None,
    ) -> None:
        self._engine = engine
        self._delegator = context_delegator
        self._fallback_scoped_service: Optional[ScopedMemoryService] = None

    def _get_delegator(self) -> ContextDelegator:
        if self._delegator is not None:
            return self._delegator
        delegator = getattr(self._engine, "_context_delegator", None)
        if delegator is not None:
            return delegator
        self._delegator = ContextDelegator(
            retriever=getattr(self._engine, "_retriever", None),
            memory_store=self._engine.memory_store,
        )
        return self._delegator

    def _get_scoped_service(self) -> ScopedMemoryService:
        svc = self._engine.scoped_memory_service
        if svc is not None:
            return svc
        if self._fallback_scoped_service is None:
            self._fallback_scoped_service = ScopedMemoryService(
                InMemoryScopedMemoryStore()
            )
        return self._fallback_scoped_service

    @staticmethod
    def _blackboard_storage_key(key: str, team_id: Optional[str]) -> str:
        prefix = f"bb:{team_id}:" if team_id else "bb:"
        return key if key.startswith(prefix) else f"{prefix}{key}"

    @staticmethod
    def _strip_blackboard_key(storage_key: str, team_id: Optional[str]) -> str:
        prefix = f"bb:{team_id}:" if team_id else "bb:"
        if storage_key.startswith(prefix):
            return storage_key[len(prefix):]
        if storage_key.startswith("bb:"):
            return storage_key[3:]
        return storage_key

    # ------------------------------------------------------------------
    # Context Delegation
    # ------------------------------------------------------------------

    async def delegate_context(
        self,
        *,
        user_id: str,
        task: DelegatedTask,
        parent_session_id: Optional[str] = None,
        system_instructions: str = "",
        include_memories: bool = True,
        max_memories: Optional[int] = None,
        token_budget: Optional[int] = None,
        include_blackboard: bool = True,
        project_id: Optional[str] = None,
        team_id: Optional[str] = None,
        skill_names: Optional[List[str]] = None,
        extra_sections: Optional[List[ContextSection]] = None,
    ) -> Context:
        """Prepare a focused, token-budgeted context package for a subagent."""
        parent_session: Optional[Session] = None
        if parent_session_id:
            parent_session = await self._engine.get_session(
                session_id=parent_session_id, user_id=user_id
            )

        sections: List[ContextSection] = list(extra_sections or [])

        # Inject team/project blackboard entries when requested
        if include_blackboard and project_id:
            entries = await self.read_blackboard(
                project_id=project_id, team_id=team_id, limit=20
            )
            if entries:
                bb_lines = [
                    f"- [{e.category}] ({e.agent_id}) {e.key}: {e.content}"
                    for e in entries
                ]
                sections.append(
                    ContextSection(
                        name="shared_blackboard",
                        content="## Shared Team Blackboard\n\n" + "\n".join(bb_lines),
                        priority=75,
                        is_required=False,
                    )
                )

        # Inject explicitly requested skill workflows
        if skill_names and self._engine.skill_service is not None:
            skill_parts: List[str] = []
            for sname in skill_names:
                loaded = await self._engine.load_skill(
                    name=sname, user_id=user_id, project_id=project_id
                )
                if loaded is not None:
                    workflow = self._engine.skill_service.format_skill_workflow(loaded)
                    skill_parts.append(f"### Skill: {loaded.name}\n{workflow}")
            if skill_parts:
                sections.append(
                    ContextSection(
                        name="delegated_skills",
                        content="\n\n".join(skill_parts),
                        priority=70,
                        is_required=False,
                    )
                )

        delegator = self._get_delegator()
        return await delegator.prepare_delegated_context(
            task=task,
            user_id=user_id,
            parent_session=parent_session,
            system_instructions=system_instructions,
            include_memories=include_memories,
            max_memories=max_memories,
            token_budget=token_budget,
            extra_sections=sections or None,
        )

    # ------------------------------------------------------------------
    # Session Fork & Merge
    # ------------------------------------------------------------------

    async def fork_session(
        self,
        *,
        parent_session_id: str,
        user_id: str,
        child_agent_id: str,
        branch_name: Optional[str] = None,
        seed_mode: str = "summary_and_recent",
        keep_recent_events: int = 4,
        child_session_id: Optional[str] = None,
    ) -> ForkedSessionResult:
        """Fork a parent session into an isolated child session for a subagent.

        Args:
            parent_session_id: Session ID of the parent/orchestrator session.
            user_id: Tenant user ID (child is strictly scoped to the same user).
            child_agent_id: Logical ID of the child subagent.
            branch_name: Optional human-readable branch label.
            seed_mode: ``"summary_and_recent"`` (default — copies parent summary
                and last ``keep_recent_events`` events), ``"summary_only"``,
                ``"full"``, or ``"empty"``.
            keep_recent_events: Number of trailing parent events to seed when
                ``seed_mode == "summary_and_recent"``.
            child_session_id: Optional explicit session ID for the child.
        """
        valid_modes = {"summary_and_recent", "summary_only", "full", "empty"}
        if seed_mode not in valid_modes:
            raise ValueError(
                f"Invalid seed_mode {seed_mode!r}. Expected one of {sorted(valid_modes)}"
            )

        parent = await self._engine.get_session(
            session_id=parent_session_id, user_id=user_id
        )
        new_child_id = child_session_id or f"{parent_session_id}::fork::{child_agent_id}::{uuid.uuid4().hex[:8]}"

        forked_from_event_id = (
            parent.events[-1].event_id if parent.events else None
        )

        child = Session(session_id=new_child_id, user_id=user_id)
        seeded_events: List[Event] = []

        if seed_mode == "summary_and_recent":
            if parent.summary:
                child.summary = parent.summary
            if keep_recent_events > 0 and parent.events:
                seeded_events = [
                    ev.model_copy(deep=True) for ev in parent.events[-keep_recent_events:]
                ]
        elif seed_mode == "summary_only":
            if parent.summary:
                child.summary = parent.summary
        elif seed_mode == "full":
            if parent.summary:
                child.summary = parent.summary
            seeded_events = [ev.model_copy(deep=True) for ev in parent.events]
        # seed_mode == "empty": clean slate

        for ev in seeded_events:
            child.events.append(ev)

        seeded_ids = [ev.event_id for ev in seeded_events]
        child.state.set("parent_session_id", parent_session_id)
        child.state.set("agent_id", child_agent_id)
        child.state.set("branch_name", branch_name or child_agent_id)
        child.state.set("forked_from_event_id", forked_from_event_id)
        child.state.set("seeded_event_ids", seeded_ids)
        child.state.set("forked_at", datetime.now(timezone.utc).isoformat())

        await self._engine.session_store.save(child)

        # Track child lineage on parent session
        children = list(parent.state.get("child_sessions", []))
        if new_child_id not in children:
            children.append(new_child_id)
            parent.state.set("child_sessions", children)
            await self._engine.session_store.save(parent)

        return ForkedSessionResult(
            child_session_id=new_child_id,
            parent_session_id=parent_session_id,
            agent_id=child_agent_id,
            branch_name=branch_name or child_agent_id,
            seed_mode=seed_mode,
            seeded_event_count=len(seeded_events),
            forked_from_event_id=forked_from_event_id,
        )

    async def merge_session(
        self,
        *,
        child_session_id: str,
        parent_session_id: str,
        user_id: str,
        strategy: str = "summary",
        publish_to_blackboard: bool = False,
        project_id: Optional[str] = None,
        team_id: Optional[str] = None,
    ) -> MergeSessionResult:
        """Merge a child subagent session's outputs back into the parent session.

        Strategies:
            - ``"summary"``: Appends a concise attributed summary event to parent.
            - ``"events"``: Appends post-fork child events (attributed with
              ``source_agent_id`` and ``source_session_id``) to parent.
            - ``"observations"``: Saves a structured finding on the project
              blackboard (when ``project_id`` is set) and appends a brief
              handoff event to parent.
        """
        valid_strategies = {"summary", "events", "observations"}
        if strategy not in valid_strategies:
            raise ValueError(
                f"Invalid merge strategy {strategy!r}. Expected one of {sorted(valid_strategies)}"
            )

        if not await self._engine.session_store.exists(child_session_id):
            raise ValueError(f"Child session '{child_session_id}' not found")
        child = await self._engine.session_store.load(child_session_id, user_id)
        if child.user_id != user_id:
            raise PermissionError(
                f"Child session '{child_session_id}' does not belong to user '{user_id}'"
            )

        parent = await self._engine.get_session(
            session_id=parent_session_id, user_id=user_id
        )

        child_agent_id = str(child.state.get("agent_id", "subagent"))
        seeded_ids = set(child.state.get("seeded_event_ids", []))
        new_events = [ev for ev in child.events if ev.event_id not in seeded_ids]

        events_merged = 0
        summary_text: Optional[str] = None
        bb_saved = 0

        if strategy == "events":
            for ev in new_events:
                merged_custom = {
                    **ev.metadata.custom,
                    "source_agent_id": child_agent_id,
                    "source_session_id": child_session_id,
                }
                cloned = ev.model_copy(
                    deep=True,
                    update={"event_id": str(uuid.uuid4())},
                ).with_metadata(custom=merged_custom)
                parent.add_event(cloned)
                events_merged += 1
        else:
            # Build concise handoff summary from child summary or new events
            if child.summary:
                summary_text = f"[{child_agent_id}] {child.summary}"
            elif new_events:
                snippets = [
                    f"{ev.type.value}: {ev.content[:240]}" for ev in new_events[-6:]
                ]
                summary_text = f"[{child_agent_id} handoff]\n" + "\n".join(snippets)
            else:
                summary_text = f"[{child_agent_id}] Completed with no new events."

            handoff_event = Event(
                type=EventType.SUMMARY,
                content=summary_text,
            ).with_metadata(
                custom={
                    "source_agent_id": child_agent_id,
                    "source_session_id": child_session_id,
                    "merge_strategy": strategy,
                }
            )
            parent.add_event(handoff_event)
            events_merged = 1

            if strategy == "observations" and project_id:
                await self.publish_to_blackboard(
                    project_id=project_id,
                    key=f"merge_{child_agent_id}_{child_session_id[-8:]}",
                    content=summary_text,
                    agent_id=child_agent_id,
                    category=MemoryCategory.DISCOVERY,
                    team_id=team_id,
                    metadata={"source_session_id": child_session_id},
                )
                bb_saved += 1

        if publish_to_blackboard and project_id and bb_saved == 0:
            bb_content = summary_text or "\n".join(
                f"{ev.type.value}: {ev.content[:240]}" for ev in new_events[-6:]
            )
            if bb_content:
                await self.publish_to_blackboard(
                    project_id=project_id,
                    key=f"handoff_{child_agent_id}_{child_session_id[-8:]}",
                    content=bb_content,
                    agent_id=child_agent_id,
                    category=MemoryCategory.CONTEXT,
                    team_id=team_id,
                    metadata={"source_session_id": child_session_id},
                )
                bb_saved += 1

        # Record merge metadata on both parent and child
        merged_children = list(parent.state.get("merged_child_sessions", []))
        if child_session_id not in merged_children:
            merged_children.append(child_session_id)
            parent.state.set("merged_child_sessions", merged_children)
        await self._engine.session_store.save(parent)

        child.state.set("merged_into", parent_session_id)
        child.state.set("merged_at", datetime.now(timezone.utc).isoformat())
        await self._engine.session_store.save(child)

        return MergeSessionResult(
            child_session_id=child_session_id,
            parent_session_id=parent_session_id,
            strategy=strategy,
            events_merged=events_merged,
            summary_added=summary_text,
            blackboard_entries_saved=bb_saved,
        )

    # ------------------------------------------------------------------
    # Shared Team / Project Blackboard
    # ------------------------------------------------------------------

    async def publish_to_blackboard(
        self,
        *,
        project_id: str,
        key: str,
        content: str,
        agent_id: str,
        category: MemoryCategory = MemoryCategory.CONTEXT,
        team_id: Optional[str] = None,
        priority: int = 5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BlackboardEntry:
        """Publish or update a shared finding/decision on the project/team blackboard."""
        scoped_svc = self._get_scoped_service()
        storage_key = self._blackboard_storage_key(key, team_id)
        meta: Dict[str, Any] = dict(metadata or {})
        meta["blackboard"] = True
        meta["agent_id"] = agent_id
        meta["original_key"] = key
        if team_id:
            meta["team_id"] = team_id

        saved: ScopedMemory = await scoped_svc.save_project(
            project_id=project_id,
            key=storage_key,
            content=content,
            category=category,
            priority=priority,
            metadata=meta,
        )
        return BlackboardEntry(
            key=key,
            content=saved.content,
            category=saved.category.value,
            agent_id=agent_id,
            project_id=project_id,
            team_id=team_id,
            priority=saved.priority,
            metadata=dict(saved.metadata),
            updated_at=saved.updated_at,
        )

    async def read_blackboard(
        self,
        *,
        project_id: str,
        team_id: Optional[str] = None,
        categories: Optional[List[MemoryCategory]] = None,
        agent_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[BlackboardEntry]:
        """Read entries from a project/team blackboard."""
        scoped_svc = self._get_scoped_service()
        raw_items = await scoped_svc.list_by_scope(
            scope=MemoryScope.PROJECT,
            scope_id=project_id,
        )
        cat_set = set(categories) if categories else None
        entries: List[BlackboardEntry] = []

        for mem in raw_items:
            if not mem.metadata.get("blackboard"):
                continue
            item_team = mem.metadata.get("team_id")
            if team_id is not None and item_team != team_id:
                continue
            if cat_set is not None and mem.category not in cat_set:
                continue
            item_agent = str(mem.metadata.get("agent_id", "unknown"))
            if agent_id is not None and item_agent != agent_id:
                continue
            entries.append(
                BlackboardEntry(
                    key=str(
                        mem.metadata.get("original_key")
                        or self._strip_blackboard_key(mem.key, team_id)
                    ),
                    content=mem.content,
                    category=mem.category.value,
                    agent_id=item_agent,
                    project_id=project_id,
                    team_id=item_team,
                    priority=mem.priority,
                    metadata=dict(mem.metadata),
                    updated_at=mem.updated_at,
                )
            )

        entries.sort(
            key=lambda e: (e.priority, e.updated_at.timestamp() if e.updated_at else 0.0),
            reverse=True,
        )
        return entries[:limit]

    async def delete_blackboard_entry(
        self,
        *,
        project_id: str,
        key: str,
        team_id: Optional[str] = None,
    ) -> bool:
        """Delete a blackboard entry by key."""
        scoped_svc = self._get_scoped_service()
        storage_key = self._blackboard_storage_key(key, team_id)
        return await scoped_svc.delete(
            scope=MemoryScope.PROJECT,
            scope_id=project_id,
            key=storage_key,
        )
