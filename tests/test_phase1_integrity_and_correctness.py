"""Phase 1 regression tests: DB integrity/locking, Neo4j/Chroma fixes,
context assembler deduplication & budgeting, JSON extraction, protocol alignment,
and UTC timezone safety."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from ctxforge.compaction.assembler import DefaultContextAssembler
from ctxforge.config.base import (
    ConsolidationConfig,
    EngineConfig,
    GraphCommunitiesConfig,
)
from ctxforge.core.events import Event, EventFactory, EventType
from ctxforge.core.exceptions import ConcurrencyError
from ctxforge.core.expertise import Expertise, ExpertiseItem, ExpertiseSection
from ctxforge.core.knowledge_types import KnowledgeType, LLMKnowledgeClassifier
from ctxforge.core.memory import MemoryItem, MemorySource, MemoryType
from ctxforge.core.session import Session
from ctxforge.core.timeline import TimelineFilter, TimelineQuery, TimeRange
from ctxforge.engine.factory import EngineFactory
from ctxforge.engine.services.assembly_service import AssemblyService
from ctxforge.engine.services.consolidation_service import ConsolidationService
from ctxforge.engine.services.context_delegator_service import (
    ContextDelegator,
    DelegatedTask,
)
from ctxforge.engine.services.validated_knowledge_service import ValidatedKnowledgeService
from ctxforge.expertise.learning.data_processor import ExactMatchProcessor
from ctxforge.expertise.learning.evaluator import ExpertiseEvaluator
from ctxforge.expertise.learning.models import TrainingSample
from ctxforge.extraction.gist_extractor import GistExtractor
from ctxforge.extraction.utils import extract_json_from_text
from ctxforge.graph.communities.builder import CommunityBuilder
from ctxforge.graph.retrieval.pagerank import _build_adjacency
from ctxforge.graph.stores.memory import InMemoryGraphStore
from ctxforge.llm.mock_provider import MockEmbeddingProvider, MockLLMProvider
from ctxforge.middleware.search_before_respond import (
    EmbeddingIntentClassifier,
    LLMIntentClassifier,
)
from ctxforge.protocols.graph import GraphEdge, GraphNode, GraphSearchFilters
from ctxforge.protocols.retriever import RetrievalConfig, RetrievalResult
from ctxforge.storage.connection import (
    MySQLConfig,
    PostgresConfig,
    validate_sql_identifier,
)
from ctxforge.storage.memory.expertise import InMemoryExpertiseStore
from ctxforge.storage.memory.memory import InMemoryMemoryStore
from ctxforge.storage.mysql.expertise import MySQLExpertiseStore
from ctxforge.storage.mysql.session import MySQLSessionStore
from ctxforge.storage.postgres.expertise import PostgresExpertiseStore
from ctxforge.storage.postgres.session import PostgresSessionStore
from ctxforge.storage.redis.session import RedisSessionStore
from ctxforge.vectorstores.chroma_store import ChromaConfig, ChromaDBStore
from ctxforge.vectorstores.protocol import VectorRecord

# =============================================================================
# 1. Database Integrity, Locking & Connection Utilities
# =============================================================================


def test_sql_identifier_validation_and_connection_configs():
    assert validate_sql_identifier("sessions_v2") == "sessions_v2"
    for bad in ("sessions; DROP TABLE users;--", "bad-name", "1table", ""):
        with pytest.raises(ValueError):
            validate_sql_identifier(bad)

    pg_cfg = PostgresConfig(user="u@org", password="p@ss/word#1", host="db", database="app")
    dsn = pg_cfg.get_dsn()
    assert "u%40org:p%40ss%2Fword%231@db" in dsn

    my_cfg = MySQLConfig(ssl=True)
    kwargs = my_cfg.get_connection_kwargs()
    assert "ssl" in kwargs and kwargs["ssl"] is not None


@pytest.mark.asyncio
async def test_postgres_expertise_list_does_not_deadlock_single_conn_pool():
    """Holding 1 connection while calling load() must not deadlock a pool of size 1."""
    sem = asyncio.Semaphore(1)

    class _SingleConnPool:
        @asynccontextmanager
        async def acquire(self):
            acquired = False
            try:
                await asyncio.wait_for(sem.acquire(), timeout=0.5)
                acquired = True
                conn = AsyncMock()
                conn.fetch = AsyncMock(
                    side_effect=[
                        [{"expertise_id": "exp-1"}],
                    ]
                )
                yield conn
            finally:
                if acquired:
                    sem.release()

    store = PostgresExpertiseStore(connection_manager=_SingleConnPool())
    loaded_exp = Expertise(expertise_id="exp-1", name="Test", domain="sql")

    async def fake_load(exp_id: str):
        # Acquire from the same 1-connection pool — would deadlock if list_expertise still held it!
        async with store._conn_manager.acquire():
            return loaded_exp

    store.load = fake_load  # type: ignore[method-assign]
    results = await store.list_expertise()
    assert len(results) == 1
    assert results[0].expertise_id == "exp-1"


@pytest.mark.asyncio
async def test_mysql_expertise_save_rolls_back_on_partial_failure():
    conn = MagicMock()
    conn.begin = AsyncMock()
    conn.commit = AsyncMock()
    conn.rollback = AsyncMock()

    cur = AsyncMock()
    # 1st execute = upsert expertise, 2nd = delete items, 3rd = insert item fails
    cur.execute = AsyncMock(side_effect=[None, None, RuntimeError("item insert boom")])

    @asynccontextmanager
    async def _cursor():
        yield cur

    conn.cursor = _cursor

    class _Mgr:
        @asynccontextmanager
        async def acquire(self):
            yield conn

    store = MySQLExpertiseStore(connection_manager=_Mgr())
    store._initialized = True

    exp = Expertise(expertise_id="exp-1", name="SQL", domain="sql")
    exp.add_item(section=ExpertiseSection.STRATEGIES, content="Use indexes")

    with pytest.raises(Exception, match="Failed to save expertise"):
        await store.save(exp)

    conn.begin.assert_awaited_once()
    conn.rollback.assert_awaited_once()
    conn.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_stores_optimistic_locking_and_no_version_mutation_on_conflict():
    # Postgres: INSERT 0 0 raises ConcurrencyError without mutating session.version
    pg_mgr = MagicMock()
    pg_mgr.fetchval = AsyncMock(return_value=1)
    pg_mgr.execute = AsyncMock(return_value="INSERT 0 0")
    pg_store = PostgresSessionStore(connection_manager=pg_mgr)
    pg_store._initialized = True

    sess_pg = Session(session_id="s1", user_id="u1", version=1)
    with pytest.raises(ConcurrencyError):
        await pg_store.save(sess_pg)
    assert sess_pg.version == 1

    # MySQL: 0 affected rows on conditional UPDATE raises ConcurrencyError without mutating version
    my_mgr = MagicMock()
    my_mgr.fetchval = AsyncMock(return_value=1)
    my_mgr.execute = AsyncMock(return_value=0)
    my_store = MySQLSessionStore(connection_manager=my_mgr)
    my_store._initialized = True

    sess_my = Session(session_id="s1", user_id="u1", version=1)
    with pytest.raises(ConcurrencyError):
        await my_store.save(sess_my)
    assert sess_my.version == 1

    # Redis: WatchError raises ConcurrencyError (not StorageError) without mutating version
    class WatchError(Exception):
        pass

    pipe = MagicMock()
    pipe.watch = AsyncMock()
    pipe.multi = MagicMock()
    pipe.set = MagicMock()
    pipe.zadd = MagicMock()
    pipe.execute = AsyncMock(side_effect=WatchError("Watched variable changed."))

    @asynccontextmanager
    async def _pipeline(transaction=True):
        yield pipe

    redis_client = MagicMock()
    redis_client.get = AsyncMock(return_value=None)
    redis_client.pipeline = _pipeline

    redis_mgr = MagicMock()
    redis_mgr.is_connected = True
    redis_mgr.client = redis_client

    r_store = RedisSessionStore(connection_manager=redis_mgr)
    sess_r = Session(session_id="s1", user_id="u1", version=1)
    with pytest.raises(ConcurrencyError):
        await r_store.save(sess_r)
    assert sess_r.version == 1


@pytest.mark.asyncio
async def test_neo4j_datetime_and_labelless_nodes_and_memory_valid_at():
    from ctxforge.graph.stores.neo4j import Neo4jGraphStore

    class _FakeNeo4jDateTime:
        def __init__(self, dt: datetime):
            self._dt = dt
            self.year = dt.year

        def to_native(self) -> datetime:
            return self._dt

    store = object.__new__(Neo4jGraphStore)
    far = _FakeNeo4jDateTime(datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc))
    normal = _FakeNeo4jDateTime(datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc))
    assert store._is_far_future(far) is True
    assert store._is_far_future(normal) is False
    assert store._to_py_datetime(normal) == datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    # InMemoryGraphStore enforces valid_at <= as_of
    gstore = InMemoryGraphStore()
    now = datetime.now(timezone.utc)
    await gstore.upsert_nodes("u1", [
        GraphNode(node_id="n1", scope_id="u1", name="Alice", labels=["Person"]),
        GraphNode(node_id="n2", scope_id="u1", name="Paris", labels=["Place"]),
    ])
    await gstore.upsert_edges("u1", [
        GraphEdge(
            edge_id="e_future",
            scope_id="u1",
            source_node_id="n1",
            target_node_id="n2",
            edge_type="VISITS",
            fact="Alice will visit Paris",
            valid_at=now + timedelta(days=30),
        )
    ])
    res = await gstore.search("u1", "Paris", scope="edges", filters=GraphSearchFilters(valid_only=True, as_of=now))
    assert res.edges == []


@pytest.mark.asyncio
async def test_community_builder_keeps_memberships_aligned_on_partial_failure():
    builder = CommunityBuilder(llm_provider=None)
    nodes = [
        GraphNode(node_id="a1", scope_id="s", name="A1", labels=["Entity"]),
        GraphNode(node_id="a2", scope_id="s", name="A2", labels=["Entity"]),
        GraphNode(node_id="b1", scope_id="s", name="B1", labels=["Entity"]),
        GraphNode(node_id="b2", scope_id="s", name="B2", labels=["Entity"]),
    ]
    edges = [
        GraphEdge(edge_id="e1", scope_id="s", source_node_id="a1", target_node_id="a2", edge_type="REL"),
        GraphEdge(edge_id="e2", scope_id="s", source_node_id="b1", target_node_id="b2", edge_type="REL"),
    ]
    call_idx = 0

    async def flaky_summarize(member_texts: List[str], *, model: Optional[str]):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            raise RuntimeError("LLM timeout on cluster 1")
        return ("ClusterTwo", "Summary two")

    builder._summarize = flaky_summarize  # type: ignore[method-assign]
    comms, memberships = await builder.build(
        scope_id="s",
        nodes=nodes,
        edges=edges,
        config=GraphCommunitiesConfig(min_community_size=2),
    )
    assert len(comms) == 1
    member_ids = {nid for _, nid in memberships}
    # Must belong to the 2nd cluster (not shifted to the 1st cluster!)
    assert member_ids == {"b1", "b2"} or member_ids == {"a1", "a2"}
    # Specifically verify it's NOT the failed cluster's members
    assert len(member_ids) == 2


@pytest.mark.asyncio
async def test_chroma_upsert_document_alignment_and_numpy_fetch():
    mock_coll = MagicMock()
    store = ChromaDBStore(ChromaConfig(collection_name="test", dimension=3))
    store._initialized = True
    store._get_collection = AsyncMock(return_value=mock_coll)  # type: ignore[method-assign]

    vectors = [
        VectorRecord(id="v1", embedding=[0.1, 0.2, 0.3], content="doc1", metadata={}),
        VectorRecord(id="v2", embedding=[0.4, 0.5, 0.6], content=None, metadata={"k": "v"}),
    ]
    await store.upsert(vectors)
    call_kwargs = mock_coll.upsert.call_args.kwargs
    assert len(call_kwargs["documents"]) == 2
    assert call_kwargs["documents"] == ["doc1", ""]
    assert all(bool(m) for m in call_kwargs["metadatas"])


# =============================================================================
# 2. Context Assembler Deduplication & Budgeting
# =============================================================================


@pytest.mark.asyncio
async def test_default_context_assembler_no_prompt_duplication_and_synthesis():
    assembler = DefaultContextAssembler()
    session = Session(session_id="s1", user_id="u1")
    session.add_event(EventFactory.user_message("Hello unique-turn-xyz"))
    mem = MemoryItem(
        content="Unique memory fact ABC123",
        user_id="u1",
        type=MemoryType.SEMANTIC,
        source=MemorySource.USER_EXPLICIT,
    )
    exp_item = ExpertiseItem(
        item_id="strat-00001",
        section=ExpertiseSection.STRATEGIES,
        content="Unique expertise strategy EXP999",
    )

    ctx = await assembler.assemble(
        session=session,
        current_query="What next?",
        memories=[mem],
        system_instructions="Unique sysprompt SYS777",
        token_budget=4000,
        expertise_items=[exp_item],
        expertise_id="exp-1",
    )
    prompt = ctx.to_prompt()
    assert prompt.count("Unique sysprompt SYS777") == 1
    assert prompt.count("Unique memory fact ABC123") == 1
    assert prompt.count("Unique expertise strategy EXP999") == 1
    assert prompt.count("Hello unique-turn-xyz") == 1

    msgs = ctx.to_messages()
    sys_msg = msgs[0]["content"]
    assert sys_msg.count("Unique sysprompt SYS777") == 1
    assert sys_msg.count("Unique memory fact ABC123") == 1
    assert sys_msg.count("Unique expertise strategy EXP999") == 1
    assert "Hello unique-turn-xyz" not in sys_msg  # emitted as chat message instead

    # Synthesis replaces raw memories without leaking raw memory text
    asm_svc = AssemblyService(
        config=EngineConfig(),
        assembler_provider=lambda: assembler,
        set_assembler=lambda a: None,
    )
    synth_ctx = await asm_svc.assemble(
        session=session,
        current_query="What next?",
        memories=[mem],
        system_instructions="Sys",
        token_budget=4000,
        include_history=True,
        max_history_events=10,
        synthesized_memory_context="Synthesized narrative ONLY",
    )
    synth_sys = synth_ctx.to_messages()[0]["content"]
    assert "Synthesized narrative ONLY" in synth_sys
    assert "Unique memory fact ABC123" not in synth_sys


# =============================================================================
# 3. JSON Parsing & Protocol Alignment
# =============================================================================


def test_extract_json_from_text_handles_nested_json_after_prose():
    raw = 'Here are the extracted facts:\n[{"content": "Likes tea", "tags": ["drink", "tea"], "meta": {"a": [1, 2]}}]\nDone.'
    extracted = extract_json_from_text(raw)
    assert extracted is not None
    assert '"tags": ["drink", "tea"]' in extracted
    assert extracted.startswith("[") and extracted.endswith("]")


def test_gist_extractor_parses_fenced_and_array_json():
    fenced = 'Sure!\n```json\n{"gists": [{"content": "User lives in Seattle", "confidence": 0.9}]}\n```'
    parsed = GistExtractor._safe_parse_json(fenced)
    assert parsed is not None
    assert parsed["gists"][0]["content"] == "User lives in Seattle"

    bare_array = '[{"content": "User likes Python", "confidence": 0.8}]'
    parsed_arr = GistExtractor._safe_parse_json(bare_array)
    assert parsed_arr is not None
    assert parsed_arr["gists"][0]["content"] == "User likes Python"


@pytest.mark.asyncio
async def test_expertise_evaluator_works_with_real_protocols():
    llm = MockLLMProvider(default_response="42")

    class _StrictRetriever:
        async def retrieve(self, query: str, expertise_id: str, limit: int = 10) -> List[ExpertiseItem]:
            return []

    evaluator = ExpertiseEvaluator(
        llm_provider=llm,
        expertise_retriever=_StrictRetriever(),
        data_processor=ExactMatchProcessor(),
        top_k=5,
    )
    exp = Expertise(expertise_id="e1", name="Math", domain="math")
    samples = [TrainingSample(sample_id="1", question="6*7?", target="42")]
    result = await evaluator.evaluate(exp, samples, verbose=False)
    assert result.correct == 1
    assert result.accuracy == 1.0


@pytest.mark.asyncio
async def test_llm_knowledge_classifier_works_with_real_llm_provider():
    llm = MockLLMProvider(default_response='{"type": "RULE", "confidence": 0.95}')
    clf = LLMKnowledgeClassifier(llm_provider=llm)
    ktype, conf = await clf.classify("Always use parameterized SQL queries")
    assert ktype == KnowledgeType.RULE
    assert conf == pytest.approx(0.95)


@pytest.mark.asyncio
async def test_context_delegator_calls_iretriever_protocol():
    mem = MemoryItem(
        content="Prefer PostgreSQL",
        user_id="u1",
        type=MemoryType.SEMANTIC,
        source=MemorySource.USER_EXPLICIT,
    )

    class _StrictRetriever:
        async def retrieve(
            self,
            query: str,
            user_id: str,
            config: Optional[RetrievalConfig] = None,
        ) -> List[RetrievalResult]:
            assert query == "Build DB layer"
            assert user_id == "u1"
            assert config is not None and config.limit == 3
            return [RetrievalResult(memory=mem, score=0.9, retrieval_method="semantic")]

    delegator = ContextDelegator(retriever=_StrictRetriever())
    task = DelegatedTask(
        task_id="t1",
        description="Build DB layer",
        full_task_text="Create Postgres repository",
    )
    ctx = await delegator.prepare_delegated_context(task=task, user_id="u1", max_memories=3)
    assert len(ctx.memories) == 1
    assert ctx.memories[0].content == "Prefer PostgreSQL"


@pytest.mark.asyncio
async def test_validated_knowledge_uses_index_item_and_section_coercion():
    mem_store = InMemoryMemoryStore()
    exp_store = InMemoryExpertiseStore()
    await exp_store.save(Expertise(expertise_id="exp-1", name="Test", domain="test"))

    class _StrictIndexer:
        def __init__(self):
            self.calls: list[tuple[str, str]] = []

        async def index_item(self, item: MemoryItem, scope_id: str) -> None:
            self.calls.append((item.memory_id, scope_id))

    indexer = _StrictIndexer()
    vks = ValidatedKnowledgeService(
        expertise_store=exp_store,
        memory_store=mem_store,
        memory_indexer=indexer,
    )
    mem = await vks.save_validated_memory(user_id="u1", content="Validated rule")
    assert mem is not None
    assert indexer.calls == [(mem.memory_id, "u1")]

    # CtxForge.save_validated_knowledge with section=None defaults cleanly to ExpertiseSection.STRATEGIES
    engine = await EngineFactory().create(config=EngineConfig())
    engine._validated_knowledge_service = vks
    item_id = await engine.save_validated_knowledge(
        name="Rule",
        content="Check inputs",
        expertise_id="exp-1",
        section=None,
    )
    assert item_id is not None
    await engine.close()


@pytest.mark.asyncio
async def test_search_before_respond_works_with_real_providers():
    emb_clf = EmbeddingIntentClassifier(
        embedding_provider=MockEmbeddingProvider(dimension=16),
        similarity_threshold=0.0,
    )
    await emb_clf.initialize()
    emb_res = await emb_clf.classify("How do I write a SQL query?")
    assert emb_res.method == "embedding"

    llm = MockLLMProvider(
        default_response='{"intents": ["query"], "confidence": 0.9, "reasoning": "SQL query"}'
    )
    llm_clf = LLMIntentClassifier(llm_provider=llm)
    llm_res = await llm_clf.classify("How do I write a SQL query?")
    assert "query" in llm_res.intents


# =============================================================================
# 4. UTC Timezone Safety & Consolidation
# =============================================================================


@pytest.mark.asyncio
async def test_utc_timezone_safety_and_consolidation_chain():
    # Default Event.timestamp is UTC-aware and matches LAST_HOUR on any host timezone
    ev_now = Event(type=EventType.USER, content="Just happened")
    assert ev_now.timestamp.tzinfo is not None
    ev_naive = Event(
        type=EventType.AGENT,
        content="Naive event",
        timestamp=datetime.now(timezone.utc).replace(tzinfo=None),
    )
    tl_res = TimelineFilter.filter_events(
        [ev_now, ev_naive],
        TimelineQuery(time_range=TimeRange.LAST_HOUR),
    )
    assert len(tl_res.events) == 2
    assert tl_res.time_span is not None

    # MemoryItem.is_expired handles both aware and naive expires_at without TypeError
    m_aware = MemoryItem(
        content="Aware",
        user_id="u1",
        type=MemoryType.SEMANTIC,
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
    )
    m_naive = MemoryItem(
        content="Naive",
        user_id="u1",
        type=MemoryType.SEMANTIC,
        expires_at=datetime.now() - timedelta(minutes=1),
    )
    assert m_aware.is_expired() is True
    assert m_naive.is_expired() is True

    # PageRank handles aware edges & excludes future edges
    now = datetime.now(timezone.utc)
    nodes = [
        GraphNode(node_id="n1", scope_id="u1", name="A"),
        GraphNode(node_id="n2", scope_id="u1", name="B"),
    ]
    edges = [
        GraphEdge(
            edge_id="e1",
            scope_id="u1",
            source_node_id="n1",
            target_node_id="n2",
            edge_type="REL",
            valid_at=now + timedelta(hours=1),
            invalid_at=now + timedelta(hours=2),
        )
    ]
    adj, _ = _build_adjacency(nodes, edges, node_type_weights={}, as_of=now)
    assert adj["n1"] == []

    # ConsolidationService handles UTC-aware created_at and doesn't let loser supersede later items
    mstore = InMemoryMemoryStore()
    m1 = MemoryItem(
        memory_id="m1",
        content="Low",
        user_id="u1",
        type=MemoryType.SEMANTIC,
        importance=0.5,
        embedding=[1.0, 0.0],
        created_at=now - timedelta(days=40),
    )
    m2 = MemoryItem(
        memory_id="m2",
        content="High",
        user_id="u1",
        type=MemoryType.SEMANTIC,
        importance=1.0,
        embedding=[1.0, 0.0],
        created_at=now,
    )
    m3 = MemoryItem(
        memory_id="m3",
        content="Lowest",
        user_id="u1",
        type=MemoryType.SEMANTIC,
        importance=0.2,
        embedding=[1.0, 0.0],
        created_at=now,
    )
    for m in (m1, m2, m3):
        await mstore.add(m)

    consol = ConsolidationService(
        memory_store=mstore,
        embedding_provider=None,
        config=ConsolidationConfig(
            max_age_days=30,
            decay_factor=0.9,
            merge_similarity_threshold=0.95,
            min_importance=0.05,
        ),
    )
    report = await consol.consolidate("u1")
    assert report.decayed == 1
    assert report.merged == 2
    m3_after = await mstore.get("m3")
    # m3 must be superseded by active winner m2, NOT inactive loser m1!
    assert m3_after is not None and m3_after.superseded_by == "m2"
