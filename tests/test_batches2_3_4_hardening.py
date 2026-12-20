"""
Regression tests for Batches 2, 3, and 4 fixes:
- SQL/Redis/Neo4j storage hardening & identifier validation
- Vectorstore content preservation, deterministic UUIDs, dot-product scoring & PPR speed
- EngineFactory credential isolation & partial-init cleanup, CtxForge kwargs forwarding,
  Session.prune_events(0), MemoryService loop guard, Context.to_messages() pairing
- Graph tie-breaker & DFS bounding, HTML color escaping, dangling snapshot symlink,
  ToolOutputCompressor length cap, NaN/zero-division math, AsyncToSyncAdapter in event loop
- ExpertiseService.record_turn_feedback CompletedTurn signature fix
"""
from __future__ import annotations

import os
import sys
import types
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import pytest

from ctxforge.compression.tool_compressor import ToolOutputCompressor
from ctxforge.config.base import EngineConfig, GraphPathMiningConfig
from ctxforge.core.context import Context
from ctxforge.core.events import Event, EventFactory, EventType
from ctxforge.core.expertise import (
    Expertise,
    ExpertiseItem,
    ExpertiseSection,
    TurnOutcome,
)
from ctxforge.core.memory import MemoryItem, MemoryQuery, MemoryType
from ctxforge.core.session import Session
from ctxforge.engine.context_engine import CtxForge
from ctxforge.engine.factory import EngineFactory
from ctxforge.engine.services.expertise_service import ExpertiseService
from ctxforge.engine.services.expertise_snapshot_service import (
    ExpertiseSnapshot,
    FileBasedSnapshotStore,
)
from ctxforge.engine.services.memory_service import MemoryService
from ctxforge.expertise.reflector import ReflectionResult
from ctxforge.graph.retrieval.pagerank import personalized_pagerank
from ctxforge.graph.retrieval.path_miner import discover_reasoning_paths
from ctxforge.graph.retrieval.utils import order_ids_by_score
from ctxforge.middleware.base import BaseMiddleware, MiddlewareChain
from ctxforge.middleware.protocol import MiddlewareContext, NextFunction
from ctxforge.protocols.graph import GraphEdge, GraphNode
from ctxforge.protocols.retriever import RetrievalResult
from ctxforge.retrieval.rerankers.expertise import UsageRecencyReranker
from ctxforge.retrieval.rerankers.memory import RecencyReranker
from ctxforge.retrieval.retrievers.expertise import ExpertiseRetrievalResult
from ctxforge.retrieval.retrievers.salience import compute_salience_score
from ctxforge.retrieval.retrievers.temporal import compute_recency_weight
from ctxforge.retrieval.retrievers.vectorstore_temporal import (
    _compute_recency_weight,
)
from ctxforge.storage.connection import MySQLConfig, PostgresConfig
from ctxforge.storage.memory.expertise import InMemoryExpertiseStore
from ctxforge.storage.memory.memory import InMemoryMemoryStore
from ctxforge.storage.memory.session import InMemorySessionStore
from ctxforge.storage.mysql.memory import MySQLMemoryStore
from ctxforge.storage.mysql.skill import MySQLSkillStore
from ctxforge.storage.postgres.expertise import PostgresExpertiseStore
from ctxforge.storage.postgres.memory import PostgresMemoryStore
from ctxforge.storage.postgres.skill import PostgresSkillStore
from ctxforge.storage.redis.expertise import RedisExpertiseStore
from ctxforge.storage.redis.memory import RedisMemoryStore
from ctxforge.storage.redis.session import RedisSessionStore
from ctxforge.utils.math import clamp_unit, cosine_similarity
from ctxforge.utils.similarity import AsyncToSyncAdapter
from ctxforge.vectorstores.chroma_store import ChromaConfig, ChromaDBStore
from ctxforge.vectorstores.pinecone_store import PineconeConfig, PineconeStore
from ctxforge.vectorstores.protocol import DistanceMetric, VectorRecord
from ctxforge.vectorstores.weaviate_store import WeaviateConfig, WeaviateStore
from ctxforge.visualization.extraction_viz import HighlightedSpan, _build_html

# =============================================================================
# Batch 2: Storage, Vectorstores & Graph Fixes
# =============================================================================


class TestBatch2StorageAndVectorstoreFixes:
    def test_sql_identifier_validation_blocks_injection(self):
        with pytest.raises(ValueError, match="Invalid SQL identifier"):
            PostgresConfig(memories_table="memories; DROP TABLE users--")
        with pytest.raises(ValueError, match="Invalid SQL identifier"):
            MySQLConfig(sessions_table="sessions` OR 1=1--")
        with pytest.raises(ValueError, match="Invalid SQL identifier"):
            PostgresSkillStore(table_name="skills; DELETE FROM skills")
        with pytest.raises(ValueError, match="Invalid SQL identifier"):
            MySQLSkillStore(table_name="bad-table-name")

    @pytest.mark.asyncio
    async def test_postgres_memory_search_by_embedding_falls_back_to_python_cosine(self):
        mem_close = MemoryItem(
            memory_id="m1", user_id="u1", content="close",
            type=MemoryType.SEMANTIC, embedding=[1.0, 0.0],
        )
        mem_far = MemoryItem(
            memory_id="m2", user_id="u1", content="far",
            type=MemoryType.SEMANTIC, embedding=[0.0, 1.0],
        )

        mgr = MagicMock()
        mgr.is_connected = True

        async def fake_fetch(sql: str, *args: Any):
            if "<=>" in sql:
                raise RuntimeError("operator does not exist: double precision[] <=> vector")
            return [
                {"data": mem_far.model_dump_json(), "embedding": [0.0, 1.0]},
                {"data": mem_close.model_dump_json(), "embedding": [1.0, 0.0]},
            ]

        mgr.fetch = AsyncMock(side_effect=fake_fetch)
        store = PostgresMemoryStore(connection_manager=mgr)
        store._initialized = True

        results = await store.search_by_embedding("u1", [1.0, 0.0], limit=5, min_similarity=0.5)
        assert [m.memory_id for m in results] == ["m1"]

    def test_postgres_expertise_parse_json_dict_handles_dict_and_str(self):
        assert PostgresExpertiseStore._parse_json_dict({"a": 1}) == {"a": 1}
        assert PostgresExpertiseStore._parse_json_dict('{"b": 2}') == {"b": 2}
        assert PostgresExpertiseStore._parse_json_dict(None) == {}

    @pytest.mark.asyncio
    async def test_mysql_memory_search_tag_or_semantics_and_escaped_like(self):
        captured: Dict[str, Any] = {}
        mgr = MagicMock()
        mgr.is_connected = True

        async def fake_fetchall(sql: str, params: tuple):
            captured["sql"] = sql
            captured["params"] = params
            return []

        mgr.fetchall = AsyncMock(side_effect=fake_fetchall)
        store = MySQLMemoryStore(connection_manager=mgr)
        store._initialized = True

        await store.search(MemoryQuery(
            user_id="u1",
            query_text="100%_done\\now",
            tags=["food", "travel"],
        ))
        assert "(JSON_CONTAINS(tags, %s) OR JSON_CONTAINS(tags, %s))" in captured["sql"]
        assert "ESCAPE '\\\\'" in captured["sql"]
        assert r"%100\%\_done\\now%" in captured["params"]

    @pytest.mark.asyncio
    async def test_redis_expertise_preserves_description_and_cleans_stale_domain(self):
        kv: Dict[str, str] = {}
        zsets: Dict[str, Dict[str, float]] = {}
        sets: Dict[str, set] = {}

        class FakePipe:
            def __init__(self):
                self._ops: List[Any] = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def set(self, k, v):
                self._ops.append(lambda: kv.__setitem__(k, v))

            def zadd(self, k, mapping):
                self._ops.append(lambda: zsets.setdefault(k, {}).update(mapping))

            def zrem(self, k, *members):
                self._ops.append(lambda: [zsets.get(k, {}).pop(m, None) for m in members])

            def sadd(self, k, m):
                self._ops.append(lambda: sets.setdefault(k, set()).add(m))

            def delete(self, k):
                self._ops.append(lambda: (kv.pop(k, None), sets.pop(k, None)))

            async def execute(self):
                for op in self._ops:
                    op()

        client = MagicMock()
        client.pipeline = lambda: FakePipe()
        client.get = AsyncMock(side_effect=lambda k: kv.get(k))
        client.smembers = AsyncMock(side_effect=lambda k: set(sets.get(k, set())))
        client.mget = AsyncMock(side_effect=lambda ks: [kv.get(k) for k in ks])

        mgr = MagicMock()
        mgr.is_connected = True
        mgr.client = client

        store = RedisExpertiseStore(connection_manager=mgr)
        exp = Expertise(
            expertise_id="e1", name="SQL", domain="db", description="SQL tips",
        )
        await store.save(exp)
        loaded = await store.load("e1")
        assert loaded is not None
        assert loaded.description == "SQL tips"
        assert "e1" in zsets[store._domain_index_key("db")]

        # Change domain -> old domain index entry must be removed
        exp.domain = "analytics"
        await store.save(exp)
        assert "e1" not in zsets.get(store._domain_index_key("db"), {})
        assert "e1" in zsets[store._domain_index_key("analytics")]

    @pytest.mark.asyncio
    async def test_redis_session_list_prunes_expired_zset_entries(self):
        s_live = Session(session_id="live-1", user_id="u1")
        zset_order = ["expired-1", "expired-2", "live-1"]
        kv = {}
        removed: List[str] = []

        client = MagicMock()
        client.zrevrange = AsyncMock(
            side_effect=lambda k, start, end: zset_order[start:end + 1]
        )
        client.mget = AsyncMock(side_effect=lambda ks: [kv.get(k) for k in ks])

        async def fake_zrem(k, *members):
            removed.extend(members)
            return len(members)

        client.zrem = AsyncMock(side_effect=fake_zrem)

        mgr = MagicMock()
        mgr.is_connected = True
        mgr.client = client

        store = RedisSessionStore(connection_manager=mgr)
        kv[store._session_key("live-1")] = store._serialize_session(s_live)

        sessions = await store.list_sessions("u1", limit=1, offset=0)
        assert [s.session_id for s in sessions] == ["live-1"]
        assert set(removed) == {"expired-1", "expired-2"}

    @pytest.mark.asyncio
    async def test_redis_memory_get_by_user_count_and_keyword_search(self):
        m_inactive = MemoryItem(
            memory_id="m_old", user_id="u1", content="inactive item",
            type=MemoryType.SEMANTIC, is_active=False,
        )
        m_active = MemoryItem(
            memory_id="m_live", user_id="u1", content="Alice loves Tokyo ramen",
            type=MemoryType.SEMANTIC, is_active=True,
            keywords=["tokyo", "ramen"], metadata={"persons": ["Alice"]},
        )
        zset_order = ["m_old", "m_live"]
        kv: Dict[str, str] = {}

        client = MagicMock()
        client.zrevrange = AsyncMock(
            side_effect=lambda k, start, end: zset_order if end == -1 else zset_order[start:end + 1]
        )
        client.mget = AsyncMock(side_effect=lambda ks: [kv.get(k) for k in ks])
        client.zrem = AsyncMock(return_value=0)
        client.zcard = AsyncMock(return_value=2)

        mgr = MagicMock()
        mgr.is_connected = True
        mgr.client = client

        store = RedisMemoryStore(connection_manager=mgr)
        kv[store._memory_key("m_old")] = store._serialize_memory(m_inactive)
        kv[store._memory_key("m_live")] = store._serialize_memory(m_active)

        got = await store.get_by_user("u1", limit=1, include_inactive=False)
        assert [m.memory_id for m in got] == ["m_live"]
        assert await store.count("u1") == 1

        kw_hits = await store.keyword_search(
            "u1", ["ramen"], limit=5, filters={"persons": ["Alice"]},
        )
        assert [m.memory_id for m in kw_hits] == ["m_live"]
        kw_miss = await store.keyword_search(
            "u1", ["ramen"], limit=5, filters={"persons": ["Bob"]},
        )
        assert kw_miss == []

    @pytest.mark.asyncio
    async def test_neo4j_lucene_escape_and_delete_scope_deletes_communities(self, monkeypatch):
        fake_neo4j = types.ModuleType("neo4j")
        queries_run: List[str] = []

        class FakeResult:
            async def single(self):
                return {"n": 1}

        class FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def run(self, cypher, **params):
                queries_run.append(cypher)
                return FakeResult()

        class FakeDriver:
            def session(self, database=None):
                return FakeSession()

            async def close(self):
                pass

        fake_neo4j.AsyncGraphDatabase = MagicMock(driver=MagicMock(return_value=FakeDriver()))
        monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)

        from ctxforge.config.base import Neo4jGraphStoreConfig
        from ctxforge.graph.stores.neo4j import Neo4jGraphStore

        escaped = Neo4jGraphStore._escape_lucene_query('foo:bar + (baz && "qux")')
        assert r"\:" in escaped and r"\+" in escaped and r"\&&" in escaped

        store = Neo4jGraphStore(Neo4jGraphStoreConfig(create_indexes=False))
        deleted = await store.delete_scope("u1")
        assert deleted == 3  # episodes + entities + communities
        assert any("__Community__" in q for q in queries_run)

    @pytest.mark.asyncio
    async def test_vectorstores_content_uuid_and_dot_product_scoring(self, monkeypatch):
        # 1. Pinecone preserves content in metadata._content without mutating user metadata
        p_store = PineconeStore(PineconeConfig(api_key="k", index_name="idx"))
        p_store._initialized = True
        upserted_payload: List[Dict[str, Any]] = []
        fake_index = MagicMock()

        def fake_upsert(vectors, namespace=""):
            upserted_payload.extend(vectors)
            r = MagicMock()
            r.upserted_count = len(vectors)
            return r

        fake_index.upsert = fake_upsert
        p_store._index = fake_index

        user_meta = {"tag": "a"}
        await p_store.upsert([
            VectorRecord(id="v1", embedding=[1.0, 0.0], metadata=user_meta, content="hello")
        ])
        assert "_content" not in user_meta
        assert upserted_payload[0]["metadata"]["_content"] == "hello"

        match = MagicMock(id="v1", score=0.9, values=[1.0, 0.0], metadata={"tag": "a", "_content": "hello"})
        fake_index.query = MagicMock(return_value=MagicMock(matches=[match]))
        qres = await p_store.query([1.0, 0.0], top_k=5)
        assert qres[0].content == "hello"
        assert "_content" not in qres[0].metadata

        # 2. Weaviate deterministic UUIDv5 for non-UUID IDs & dot product score = -distance
        w_store = WeaviateStore(WeaviateConfig(metric=DistanceMetric.DOT_PRODUCT))
        u1 = w_store._to_weaviate_uuid("mem_123", "tenant-a")
        u2 = w_store._to_weaviate_uuid("mem_123", "tenant-a")
        u3 = w_store._to_weaviate_uuid("mem_123", "tenant-b")
        assert u1 == u2
        assert u1 != u3
        assert w_store._is_valid_uuid(u1)

        # 3. ChromaDB DOT_PRODUCT converts inner-product distance (1 - dot) to similarity
        c_store = ChromaDBStore(ChromaConfig(metric=DistanceMetric.DOT_PRODUCT))
        c_store._initialized = True
        fake_col = MagicMock()
        fake_col.query = MagicMock(return_value={
            "ids": [["v1", "v2"]],
            "distances": [[0.1, 0.8]],
            "metadatas": [[{}, {}]],
            "documents": [["close", "far"]],
        })
        c_store._get_collection = AsyncMock(return_value=fake_col)
        cres = await c_store.query([1.0, 0.0], top_k=2)
        assert cres[0].score == pytest.approx(0.9)
        assert cres[1].score == pytest.approx(0.2)
        assert cres[0].score > cres[1].score

    def test_pagerank_push_optimization_ranks_connected_nodes_accurately(self):
        nodes = [
            GraphNode(node_id="a", scope_id="u1", name="A"),
            GraphNode(node_id="b", scope_id="u1", name="B"),
            GraphNode(node_id="c", scope_id="u1", name="C"),
            GraphNode(node_id="isolated", scope_id="u1", name="Iso"),
        ]
        edges = [
            GraphEdge(edge_id="e1", scope_id="u1", source_node_id="a", target_node_id="b", edge_type="REL"),
            GraphEdge(edge_id="e2", scope_id="u1", source_node_id="b", target_node_id="c", edge_type="REL"),
        ]
        scores = personalized_pagerank(nodes, edges, seed_scores={"a": 1.0})
        assert scores["a"] > scores["b"] > scores["c"] > scores["isolated"]
        assert sum(scores.values()) == pytest.approx(1.0, abs=1e-4)


# =============================================================================
# Batch 3 & 4: Engine, Config, Math, Security & Static Check Fixes
# =============================================================================


class TestBatch3And4EngineMathSecurityFixes:
    @pytest.mark.asyncio
    async def test_factory_llm_cache_isolates_api_keys_and_cleans_up_on_partial_failure(self):
        factory = EngineFactory()
        cfg1 = EngineConfig.model_validate({
            "llm": {"provider": "mock", "model": "m1", "api_key": "secret-tenant-a"},
        })
        cfg2 = EngineConfig.model_validate({
            "llm": {"provider": "mock", "model": "m1", "api_key": "secret-tenant-b"},
        })
        p1 = factory._create_llm_provider(cfg1)
        p2 = factory._create_llm_provider(cfg2)
        assert p1 is not p2

        # Partial create() failure must close already-initialized owned stores
        closed: List[str] = []

        class TrackedSessionStore(InMemorySessionStore):
            async def close(self):
                closed.append("session_store")

        factory_fail = EngineFactory()
        factory_fail._create_session_store = MagicMock(return_value=TrackedSessionStore())
        factory_fail._create_memory_store = MagicMock(side_effect=RuntimeError("db down"))

        with pytest.raises(RuntimeError, match="db down"):
            await factory_fail.create(EngineConfig())
        assert closed == ["session_store"]

    @pytest.mark.asyncio
    async def test_ctxforge_create_forwards_overrides_and_prepare_context_forwards_options(self):
        custom_session_store = InMemorySessionStore()
        engine = await CtxForge.create(session_store=custom_session_store)
        assert engine.session_store is custom_session_store

        seen_project_ids: List[Any] = []

        class CaptureMetaMiddleware(BaseMiddleware):
            @property
            def name(self) -> str:
                return "capture_meta"

            async def _do_process(
                self, context: MiddlewareContext, next: NextFunction
            ) -> MiddlewareContext:
                if context.phase == "prepare_input":
                    seen_project_ids.append(context.get_metadata("project_id"))
                return await next(context)

        chain = MiddlewareChain()
        chain.add(CaptureMetaMiddleware())
        engine._prepare_chain = chain

        await engine.prepare_context(
            session_id="s1",
            user_id="u1",
            user_input="hello",
            project_id="proj-42",
        )
        assert seen_project_ids == ["proj-42"]
        await engine.close()

    @pytest.mark.asyncio
    async def test_session_prune_events_zero_and_delete_all_memories_loop_guard(self):
        session = Session(session_id="s1", user_id="u1")
        session.add_user_message("one")
        session.add_agent_message("two")
        pruned = session.prune_events(0)
        assert len(pruned) == 2
        assert session.events == []

        # Store where delete() always returns False must not infinite-loop
        store = InMemoryMemoryStore()
        await store.add(MemoryItem(
            memory_id="m1", user_id="u1", content="stuck", type=MemoryType.SEMANTIC,
        ))
        store.delete = AsyncMock(return_value=False)  # type: ignore[method-assign]
        svc = MemoryService(memory_store=store)
        deleted = await svc.delete_all_user_memories(user_id="u1", batch_size=1)
        assert deleted == 0

    def test_context_to_messages_emits_summary_and_pairs_tool_calls(self):
        ctx = Context(session_id="s1", user_id="u1", current_query="next?")
        ctx.events.append(Event(type=EventType.SUMMARY, content="Earlier summary"))
        call_ev = EventFactory.tool_call("lookup", {"id": 1})
        out_ev = EventFactory.tool_output(
            "found", tool_name="lookup", parent_id=call_ev.event_id,
        )
        orphan_out = EventFactory.tool_output("orphan", tool_name="other")
        ctx.events.extend([call_ev, out_ev, orphan_out])

        msgs = ctx.to_messages()
        assert any(m["role"] == "system" and "Earlier summary" in m["content"] for m in msgs)
        tool_call_msg = next(m for m in msgs if m["role"] == "assistant" and m.get("tool_calls"))
        tool_msg = next(m for m in msgs if m["role"] == "tool")
        assert tool_msg["tool_call_id"] == tool_call_msg["tool_calls"][0]["id"]
        # Orphan tool_output must NOT emit an unpaired role="tool" message
        assert sum(1 for m in msgs if m["role"] == "tool") == 1
        assert any(m["role"] == "assistant" and "orphan" in m["content"] for m in msgs)

    @pytest.mark.asyncio
    async def test_expertise_service_record_turn_feedback_completed_turn_fix(self):
        exp_store = InMemoryExpertiseStore()
        exp = Expertise(expertise_id="exp-1", name="Test")
        item = ExpertiseItem(
            item_id="strat-00001",
            section=ExpertiseSection.STRATEGIES,
            content="Check inputs",
        )
        exp.items.append(item)
        await exp_store.save(exp)

        reflector = MagicMock()
        reflector.reflect = AsyncMock(return_value=ReflectionResult(
            item_feedback={}, insights="ok",
        ))
        cfg = EngineConfig.model_validate({"expertise": {"enabled": True}})
        svc = ExpertiseService(
            config=cfg,
            expertise_store_provider=lambda: exp_store,
            expertise_retriever_provider=lambda: None,
            reflector_provider=lambda: reflector,
            curator_provider=lambda: None,
            memory_service_provider=lambda: None,
        )

        # Must not raise TypeError: unexpected keyword argument 'turn_id'
        await svc.reflect_and_curate(
            session_id="s1",
            user_input="hi",
            assistant_response="hello",
            expertise_items_used=["strat-00001"],
            outcome=TurnOutcome.SUCCESS,
            expertise_id="exp-1",
        )
        reflector.reflect.assert_awaited_once()
        turn = reflector.reflect.call_args.kwargs["turn"]
        assert "turn_id" in turn.metadata

    def test_graph_tie_breaker_and_bounded_path_miner(self):
        ordered = order_ids_by_score({"a": 1.0, "b": 1.0, "c": 1.0}, tie_breaker=["b", "a"])
        assert ordered == ["b", "a", "c"]

        # Complete graph K_12 with max_depth=6 would explore >600k paths unbounded
        nodes = [GraphNode(node_id=f"n{i}", scope_id="u1", name=f"N{i}") for i in range(12)]
        edges = [
            GraphEdge(
                edge_id=f"e_{i}_{j}",
                scope_id="u1",
                source_node_id=f"n{i}",
                target_node_id=f"n{j}",
                edge_type="LINK",
            )
            for i in range(12)
            for j in range(i + 1, 12)
        ]
        paths = discover_reasoning_paths(
            nodes=nodes,
            edges=edges,
            config=GraphPathMiningConfig(max_path_depth=6, min_path_length=2, max_paths=5),
        )
        assert len(paths) == 5

    def test_extraction_viz_escapes_malicious_color(self):
        html_out = _build_html(
            "hello world",
            [HighlightedSpan(
                start_pos=0,
                end_pos=5,
                label="L",
                color='red" onmouseover="alert(1)',
                tooltip="tip",
                data={},
            )],
            title="Test",
            color_map={"L": 'blue" onclick="evil()'},
        )
        assert 'onmouseover="alert(1)"' not in html_out
        assert 'onclick="evil()"' not in html_out
        assert "&quot;" in html_out

    @pytest.mark.asyncio
    async def test_file_snapshot_store_overwrites_dangling_latest_symlink(self, tmp_path):
        store = FileBasedSnapshotStore(str(tmp_path), use_symlinks=True)
        exp_dir = tmp_path / "exp-1"
        exp_dir.mkdir()
        # Create a dangling symlink at latest.json
        os.symlink("nonexistent_v0.json", exp_dir / "latest.json")
        assert os.path.lexists(exp_dir / "latest.json")
        assert not os.path.exists(exp_dir / "latest.json")

        snap = ExpertiseSnapshot(
            expertise_id="exp-1",
            version="v1.0.0",
            expertise_data={"expertise_id": "exp-1", "name": "Test", "items": []},
        )
        await store.save_snapshot(snap)
        assert os.path.exists(exp_dir / "latest.json")

    def test_tool_output_compressor_respects_small_max_output_chars(self):
        content = "\n".join(f"line {i}: " + ("a" * 30) for i in range(50))
        for limit in (20, 60, 120):
            comp = ToolOutputCompressor(max_output_chars=limit, compression_threshold=10)
            res = comp.compress(content, tool_name="read_file")
            assert len(res.compressed_content) <= limit

    @pytest.mark.asyncio
    async def test_math_nan_zero_half_life_and_async_to_sync_adapter_in_running_loop(self):
        assert clamp_unit(float("nan")) == 0.0
        assert clamp_unit(1.5) == 1.0
        assert clamp_unit(-0.5) == 0.0
        assert cosine_similarity([float("nan"), 1.0], [1.0, 1.0]) == 0.0

        past = datetime.now(timezone.utc) - timedelta(days=5)
        assert compute_recency_weight(past, half_life_days=0.0) == 0.0
        assert _compute_recency_weight(past, half_life_days=0.0) == 0.0
        assert compute_salience_score(0.9, access_count=2, accessed_at=past, half_life_days=0.0) == 0.0

        mem = MemoryItem(memory_id="m1", user_id="u1", content="hi", type=MemoryType.SEMANTIC, created_at=past)
        rr = RecencyReranker(recency_boost=0.2, max_age_days=0.0)
        assert rr._calculate_boost(
            RetrievalResult(memory=mem, score=0.5, retrieval_method="semantic"), "hi"
        ) == 0.0

        exp_item = ExpertiseItem(
            item_id="strat-00001", section=ExpertiseSection.STRATEGIES,
            content="hi", updated_at=past,
        )
        ur = UsageRecencyReranker(recency_boost=0.2, max_age_days=0.0)
        assert ur._calculate_boost(ExpertiseRetrievalResult(item=exp_item, score=0.5), "hi") == 0.0

        class FakeAsyncCalc:
            async def calculate(self, t1: str, t2: str) -> float:
                return 0.75

        adapter = AsyncToSyncAdapter(FakeAsyncCalc())
        # Called inside an active asyncio event loop -> must return 0.75, not 0.0!
        assert adapter.calculate("hello", "world") == 0.75
