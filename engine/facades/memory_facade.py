"""
Memory Facade.

Provides an active, ownership-enforced memory API for agents:
search, unified search, remember (with provenance), update, supersede,
forget, consolidation, validated knowledge, and preference history.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ctxforge.core.memory import MemoryItem, MemoryQuery, MemoryType
from ctxforge.engine.services.consolidation_service import ConsolidationReport

if TYPE_CHECKING:
    from ctxforge.engine.context_engine import CtxForge

logger = logging.getLogger(__name__)


class MemoryFacade:
    """Typed agent-facing facade for active memory operations."""

    def __init__(self, engine: CtxForge) -> None:
        self._engine = engine

    async def search(
        self,
        *,
        user_id: str,
        query: str,
        limit: int = 10,
        memory_types: Optional[List[MemoryType]] = None,
        tags: Optional[List[str]] = None,
        min_confidence: float = 0.0,
    ) -> List[MemoryItem]:
        """Search a user's long-term memories."""
        if memory_types or tags or min_confidence > 0.0:
            mq = MemoryQuery(
                user_id=user_id,
                query_text=query,
                types=memory_types,
                tags=tags,
                min_confidence=min_confidence,
                limit=limit,
            )
            return await self._engine.search_memories_by_query(mq)
        return await self._engine.search_memories(
            user_id=user_id,
            query=query,
            limit=limit,
        )

    async def search_unified(
        self,
        *,
        query: str,
        user_id: Optional[str] = None,
        sources: Optional[List[str]] = None,
        max_results: int = 10,
    ) -> List[Any]:
        """Search across all configured retrieval sources (memory, expertise, graph, intent)."""
        return await self._engine.search_unified(
            query=query,
            user_id=user_id,
            sources=sources,
            max_results=max_results,
        )

    async def remember(
        self,
        *,
        user_id: str,
        content: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        importance: float = 0.5,
        confidence_score: float = 0.85,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> MemoryItem:
        """Explicitly store a new memory item with optional agent provenance."""
        meta = dict(metadata or {})
        if agent_id:
            meta.setdefault("created_by_agent", agent_id)
        if session_id:
            meta.setdefault("source_session_id", session_id)
        item = MemoryItem(
            user_id=user_id,
            content=content,
            type=memory_type,
            importance=max(0.0, min(1.0, importance)),
            confidence_score=max(0.0, min(1.0, confidence_score)),
            tags=list(tags or []),
            metadata=meta,
        )
        await self._engine.add_memory(item)
        return item

    async def update(
        self,
        *,
        memory_id: str,
        user_id: str,
        content: Optional[str] = None,
        importance: Optional[float] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[MemoryItem]:
        """Update an existing memory item after verifying tenant ownership."""
        existing = await self._engine.get_memory(memory_id)
        if existing is None:
            return None
        if existing.user_id != user_id:
            raise PermissionError(
                f"Memory '{memory_id}' does not belong to user '{user_id}'"
            )

        if content is not None:
            existing.update_content(content)
        if importance is not None:
            existing.importance = max(0.0, min(1.0, importance))
        if tags is not None:
            existing.tags = list(tags)
        if metadata:
            existing.metadata.update(metadata)
        if agent_id:
            existing.metadata["updated_by_agent"] = agent_id
        existing.updated_at = datetime.now(timezone.utc)

        ok = await self._engine.update_memory(existing)
        return existing if ok else None

    async def supersede(
        self,
        *,
        user_id: str,
        old_memory_id: str,
        new_content: str,
        rationale: Optional[str] = None,
        agent_id: Optional[str] = None,
        importance_decay: float = 0.5,
    ) -> MemoryItem:
        """Supersede an existing memory with updated information and track history."""
        old_mem = await self._engine.get_memory(old_memory_id)
        if old_mem is None:
            raise ValueError(f"Memory '{old_memory_id}' not found")
        if old_mem.user_id != user_id:
            raise PermissionError(
                f"Memory '{old_memory_id}' does not belong to user '{user_id}'"
            )

        now = datetime.now(timezone.utc)
        new_meta: Dict[str, Any] = dict(old_mem.metadata or {})
        changes = list(new_meta.get("preference_changes", []))
        changes.append({
            "from": old_mem.content,
            "to": new_content,
            "changed_at": now.isoformat(),
            "old_memory_id": old_mem.memory_id,
            "change_type": "supersede",
            "rationale": rationale,
        })
        new_meta["preference_changes"] = changes
        new_meta["preference_version"] = int(new_meta.get("preference_version", 0)) + 1
        if agent_id:
            new_meta["created_by_agent"] = agent_id

        new_mem = MemoryItem(
            user_id=user_id,
            content=new_content,
            type=old_mem.type,
            importance=old_mem.importance,
            confidence_score=old_mem.confidence_score,
            tags=list(old_mem.tags),
            metadata=new_meta,
            related_memory_ids=list(set(old_mem.related_memory_ids) | {old_mem.memory_id}),
        )

        # Mark old memory as superseded and decay its importance
        old_mem.superseded_by = new_mem.memory_id
        old_mem.importance = max(0.0, old_mem.importance * importance_decay)
        old_mem.is_active = False
        if new_mem.memory_id not in old_mem.related_memory_ids:
            old_mem.related_memory_ids.append(new_mem.memory_id)
        old_mem.updated_at = now

        await self._engine.update_memory(old_mem)
        await self._engine.add_memory(new_mem)
        return new_mem

    async def forget(
        self,
        *,
        memory_id: str,
        user_id: str,
        hard_delete: bool = False,
    ) -> bool:
        """Deactivate (soft delete) or permanently delete a user's memory."""
        existing = await self._engine.get_memory(memory_id)
        if existing is None:
            return False
        if existing.user_id != user_id:
            raise PermissionError(
                f"Memory '{memory_id}' does not belong to user '{user_id}'"
            )
        if hard_delete:
            return await self._engine.delete_memory(memory_id)
        return await self._engine.deactivate_memory(memory_id)

    async def list_by_user(
        self,
        *,
        user_id: str,
        limit: int = 100,
    ) -> List[MemoryItem]:
        """List active memories belonging to a user."""
        return await self._engine.get_user_memories(user_id=user_id, limit=limit)

    async def consolidate(self, *, user_id: str) -> ConsolidationReport:
        """Run decay, deduplication/merge, and low-importance pruning for a user."""
        svc = getattr(self._engine, "_consolidation_service", None)
        if svc is not None:
            return await svc.consolidate(user_id)

        # Lightweight fallback when no embedding provider/ConsolidationService is configured:
        # run decay + prune passes directly using config.consolidation settings.
        from datetime import timedelta

        report = ConsolidationReport()
        cfg = self._engine.config.consolidation
        memories = await self._engine.memory_store.get_by_user(
            user_id, limit=10000, include_inactive=False
        )
        if not memories:
            return report

        now_utc = datetime.now(timezone.utc)
        cutoff_utc = now_utc - timedelta(days=cfg.max_age_days)
        cutoff_naive = cutoff_utc.replace(tzinfo=None)

        for mem in memories:
            cutoff = cutoff_utc if mem.created_at.tzinfo is not None else cutoff_naive
            if mem.created_at < cutoff and mem.importance > 0.0:
                new_imp = mem.importance * cfg.decay_factor
                if new_imp != mem.importance:
                    mem.importance = new_imp
                    mem.updated_at = now_utc
                    await self._engine.update_memory(mem)
                    report.decayed += 1
            if mem.importance < cfg.min_importance:
                mem.superseded_by = "__pruned__"
                mem.is_active = False
                mem.updated_at = now_utc
                await self._engine.update_memory(mem)
                report.pruned += 1

        return report

    async def get_preference_history(
        self,
        *,
        user_id: str,
        topic: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve preference evolution history for a user."""
        svc = getattr(self._engine, "_preference_evolution_service", None)
        if svc is not None:
            changes = await svc.get_preference_history(user_id=user_id, topic=topic)
            return [
                {
                    "old_memory_id": c.old_memory_id,
                    "from": c.old_content,
                    "to": c.new_content,
                    "changed_at": c.changed_at.isoformat(),
                    "change_type": c.change_type,
                    "rationale": c.rationale,
                }
                for c in changes
            ]

        # Fallback: scan memory metadata directly
        memories = await self._engine.memory_store.get_by_user(
            user_id, limit=1000, include_inactive=True
        )
        history: List[Dict[str, Any]] = []
        topic_lower = topic.lower() if topic else None
        for mem in memories:
            for pc in mem.metadata.get("preference_changes", []):
                old_c = str(pc.get("from", ""))
                new_c = str(pc.get("to", ""))
                if topic_lower and topic_lower not in old_c.lower() and topic_lower not in new_c.lower():
                    continue
                history.append(dict(pc))
        return history

    async def save_validated(
        self,
        *,
        content: str,
        name: str,
        user_id: Optional[str] = None,
        expertise_id: Optional[str] = None,
        section: Optional[str] = None,
        source_question: Optional[str] = None,
        summary: str = "",
        notes: str = "",
        tags: Optional[List[str]] = None,
    ) -> Any:
        """Save validated knowledge via ValidatedKnowledgeService."""
        return await self._engine.save_validated_knowledge(
            content=content,
            name=name,
            expertise_id=expertise_id,
            user_id=user_id,
            section=section,
            source_question=source_question,
            summary=summary,
            notes=notes,
            tags=tags,
        )
