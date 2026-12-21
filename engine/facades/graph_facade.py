"""
Graph Facade.

Exposes direct read-only knowledge graph search and entity neighborhood
traversal for agents.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ctxforge.protocols.graph import (
    GraphEdge,
    GraphEpisode,
    GraphNode,
    GraphSearchFilters,
)

if TYPE_CHECKING:
    from ctxforge.engine.context_engine import CtxForge


class GraphFacade:
    """Typed agent-facing facade for knowledge graph search and traversal."""

    def __init__(self, engine: CtxForge) -> None:
        self._engine = engine

    def _require_store(self) -> Any:
        store = getattr(self._engine, "_graph_store", None)
        if store is None:
            graph_svc = self._engine.graph_service
            store = getattr(graph_svc, "_store", None) if graph_svc is not None else None
        if store is None:
            raise ValueError(
                "Graph store is not configured. Enable config.graph.enabled to use graph APIs."
            )
        return store

    @property
    def is_available(self) -> bool:
        """Whether a graph store is configured on this engine."""
        if getattr(self._engine, "_graph_store", None) is not None:
            return True
        graph_svc = self._engine.graph_service
        return graph_svc is not None and getattr(graph_svc, "_store", None) is not None

    async def search_nodes(
        self,
        *,
        user_id: str,
        query: str = "",
        limit: int = 20,
        node_labels: Optional[List[str]] = None,
    ) -> List[GraphNode]:
        """Search entity nodes in a user's knowledge graph."""
        store = self._require_store()
        filters = GraphSearchFilters(node_labels=node_labels)
        res = await store.search(
            user_id,
            query,
            scope="nodes",
            limit=limit,
            filters=filters,
        )
        return list(res.nodes or [])

    async def search_edges(
        self,
        *,
        user_id: str,
        query: str = "",
        limit: int = 20,
        edge_types: Optional[List[str]] = None,
        valid_only: bool = True,
        center_node_id: Optional[str] = None,
    ) -> List[GraphEdge]:
        """Search relationship edges in a user's knowledge graph."""
        store = self._require_store()
        filters = GraphSearchFilters(
            edge_types=edge_types,
            valid_only=valid_only,
        )
        res = await store.search(
            user_id,
            query,
            scope="edges",
            limit=limit,
            filters=filters,
            center_node_id=center_node_id,
        )
        return list(res.edges or [])

    async def search_episodes(
        self,
        *,
        user_id: str,
        query: str = "",
        limit: int = 10,
    ) -> List[GraphEpisode]:
        """Search raw conversational episodes stored in the graph."""
        store = self._require_store()
        res = await store.search(
            user_id,
            query,
            scope="episodes",
            limit=limit,
        )
        return list(res.episodes or [])

    async def get_neighborhood(
        self,
        *,
        user_id: str,
        node_id: str,
        limit: int = 20,
        valid_only: bool = True,
    ) -> Dict[str, Any]:
        """Return the center node, connected edges, and neighboring nodes."""
        store = self._require_store()
        center_res = await store.search(
            user_id,
            "",
            scope="nodes",
            limit=1,
            filters=GraphSearchFilters(node_ids=[node_id]),
        )
        center = center_res.nodes[0] if center_res.nodes else None

        edge_res = await store.search(
            user_id,
            "",
            scope="edges",
            limit=limit,
            filters=GraphSearchFilters(valid_only=valid_only),
            center_node_id=node_id,
        )
        edges = list(edge_res.edges or [])

        neighbor_ids = list({
            e.target_node_id if e.source_node_id == node_id else e.source_node_id
            for e in edges
        })
        neighbors: List[GraphNode] = []
        if neighbor_ids:
            neigh_res = await store.search(
                user_id,
                "",
                scope="nodes",
                limit=len(neighbor_ids),
                filters=GraphSearchFilters(node_ids=neighbor_ids),
            )
            neighbors = list(neigh_res.nodes or [])

        return {
            "center": center,
            "edges": edges,
            "neighbors": neighbors,
        }

    async def build_context_section(
        self,
        *,
        user_id: str,
        query: str,
    ) -> Optional[str]:
        """Build a formatted knowledge-graph context section for a query."""
        graph_svc = self._engine.graph_service
        if graph_svc is None:
            return None
        return await graph_svc.build_section(user_id=user_id, query=query)
