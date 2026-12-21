"""
Expertise Facade.

Exposes expertise retrieval, reflection/curation, versioning snapshots,
diffing, and atomic rollback for recursive self-improving (RSI) agents.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ctxforge.core.expertise import (
    Expertise,
    ExpertiseItem,
    ExpertiseSection,
    TurnOutcome,
)
from ctxforge.engine.services.expertise_snapshot_service import (
    ExpertiseDiff,
    ExpertiseSnapshot,
    ExpertiseSnapshotService,
    InMemorySnapshotStore,
)

if TYPE_CHECKING:
    from ctxforge.engine.context_engine import CtxForge


class ExpertiseFacade:
    """Typed agent-facing facade for expertise inspection, evolution, and rollback."""

    def __init__(self, engine: CtxForge) -> None:
        self._engine = engine
        self._fallback_snapshot_service: Optional[ExpertiseSnapshotService] = None

    def _get_snapshot_service(self) -> ExpertiseSnapshotService:
        svc = self._engine.snapshot_service
        if svc is not None:
            return svc
        if self._fallback_snapshot_service is None:
            self._fallback_snapshot_service = ExpertiseSnapshotService(
                InMemorySnapshotStore()
            )
        return self._fallback_snapshot_service

    async def create(
        self,
        *,
        expertise_id: str,
        name: str,
        domain: Optional[str] = None,
        description: str = "",
    ) -> Expertise:
        """Create and persist a new expertise knowledge base."""
        exp = await self._engine.create_expertise(
            expertise_id=expertise_id,
            name=name,
            domain=domain,
        )
        if description:
            exp.description = description
            await self._engine.save_expertise(exp)
        return exp

    async def load(self, *, expertise_id: str) -> Optional[Expertise]:
        """Load an expertise knowledge base by ID."""
        return await self._engine.load_expertise(expertise_id)

    async def add_item(
        self,
        *,
        expertise_id: str,
        section: ExpertiseSection,
        content: str,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ExpertiseItem:
        """Add an item to an expertise knowledge base."""
        item = await self._engine.add_expertise_item(
            expertise_id=expertise_id,
            section=section,
            content=content,
            source=source,
        )
        if item is None:
            raise ValueError(f"Expertise '{expertise_id}' not found")
        if metadata:
            item.metadata.update(metadata)
            exp = await self._engine.load_expertise(expertise_id)
            if exp is not None:
                stored = exp.get_item(item.item_id)
                if stored is not None:
                    stored.metadata.update(metadata)
                    await self._engine.save_expertise(exp)
        return item

    async def retrieve(
        self,
        *,
        expertise_id: str,
        query: str,
        limit: int = 10,
    ) -> List[ExpertiseItem]:
        """Retrieve relevant expertise items for a query."""
        return await self._engine.retrieve_expertise_items(
            expertise_id=expertise_id,
            query=query,
            limit=limit,
        )

    async def reflect_and_curate(
        self,
        *,
        session_id: str,
        user_input: str,
        assistant_response: str,
        expertise_items_used: List[str],
        outcome: TurnOutcome,
        expertise_id: str,
        ground_truth: Optional[str] = None,
    ) -> Optional[Expertise]:
        """Run expertise reflection and optional curation on a completed turn."""
        return await self._engine._expertise_service.reflect_and_curate(
            session_id=session_id,
            user_input=user_input,
            assistant_response=assistant_response,
            expertise_items_used=expertise_items_used,
            outcome=outcome,
            expertise_id=expertise_id,
            ground_truth=ground_truth,
        )

    async def snapshot(
        self,
        *,
        expertise_id: str,
        version: str,
        created_by: Optional[str] = None,
        description: str = "",
    ) -> ExpertiseSnapshot:
        """Create a versioned snapshot of an expertise knowledge base."""
        expertise = await self._engine.load_expertise(expertise_id)
        if expertise is None:
            raise ValueError(f"Expertise '{expertise_id}' not found")
        svc = self._get_snapshot_service()
        return await svc.create_snapshot(
            expertise=expertise,
            version=version,
            created_by=created_by,
            description=description,
        )

    async def list_versions(self, *, expertise_id: str) -> List[str]:
        """List all snapshot versions for an expertise knowledge base."""
        svc = self._get_snapshot_service()
        return await svc.list_versions(expertise_id)

    async def diff(
        self,
        *,
        expertise_id: str,
        from_version: str,
        to_version: str,
    ) -> Optional[ExpertiseDiff]:
        """Compare two snapshot versions of an expertise knowledge base."""
        svc = self._get_snapshot_service()
        return await svc.diff_versions(expertise_id, from_version, to_version)

    async def rollback(
        self,
        *,
        expertise_id: str,
        version: str,
        reason: str = "",
        agent_id: Optional[str] = None,
    ) -> Expertise:
        """Restore an expertise knowledge base to a prior snapshot version.

        Preserves top-level metadata (name, domain, description, token_budget),
        replaces items with the snapshot's items, increments the expertise
        version counter, saves to the store, and re-indexes if an indexer is
        configured.
        """
        svc = self._get_snapshot_service()
        snap = await svc.get_snapshot(expertise_id, version)
        if snap is None:
            raise ValueError(
                f"Snapshot version '{version}' not found for expertise '{expertise_id}'"
            )

        current = await self._engine.load_expertise(expertise_id)
        restored_items = [ExpertiseItem.model_validate(d) for d in snap.items]

        if current is not None:
            previous_version = current.version
            current.items = restored_items
            current.version = previous_version + 1
            current.updated_at = datetime.now(timezone.utc)
            current.metadata["rolled_back_to_snapshot"] = version
            current.metadata["rolled_back_from_version"] = previous_version
            if reason:
                current.metadata["rollback_reason"] = reason
            if agent_id:
                current.metadata["rolled_back_by_agent"] = agent_id
            restored = current
        else:
            restored = snap.to_expertise()
            restored.updated_at = datetime.now(timezone.utc)
            restored.metadata["rolled_back_to_snapshot"] = version
            if reason:
                restored.metadata["rollback_reason"] = reason
            if agent_id:
                restored.metadata["rolled_back_by_agent"] = agent_id

        await self._engine.save_expertise(restored)

        # Re-index into expertise vector store if configured
        indexer = self._engine.expertise_indexer
        if indexer is not None:
            try:
                await indexer.remove_all(expertise_id)
                await indexer.index_all(restored, only_active=True)
            except Exception:
                pass

        return restored
