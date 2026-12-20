"""Phase 0 regression tests: pluggable registry wiring, middleware enforcement,
multi-tenant isolation, and code-execution / file-access hardening."""

from __future__ import annotations

import os
import zipfile
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from ctxforge.config.base import EngineConfig, RetrievalFastPathConfig
from ctxforge.core.memory import MemoryItem, MemorySource, MemoryType
from ctxforge.core.semantic_model import FileBasedSemanticModelStore, SemanticModel
from ctxforge.core.skill import Skill, SkillContent, SkillScope
from ctxforge.engine.factory import EngineFactory
from ctxforge.engine.registry import ComponentRegistry
from ctxforge.engine.services.document_skill_creator import DocumentSkillCreator
from ctxforge.engine.services.github_skill_creator import GitHubSkillCreator
from ctxforge.engine.services.memory_update_service import MemoryUpdateService
from ctxforge.engine.services.script_runner import ScriptRunner, ScriptRunnerConfig
from ctxforge.engine.services.skill_content_loader import SkillContentLoader
from ctxforge.engine.services.skill_execution_service import (
    ExecutableRuntimeConfig,
    SkillExecutionService,
)
from ctxforge.engine.services.skill_service import SkillService
from ctxforge.graph.stores.memory import InMemoryGraphStore
from ctxforge.llm.mock_provider import MockLLMProvider
from ctxforge.middleware.approval.models import ApprovalRequest, ApprovalStatus
from ctxforge.middleware.approval.store import InMemoryApprovalStore
from ctxforge.middleware.audit.middleware import AuditMiddleware
from ctxforge.middleware.base import BaseMiddleware, MiddlewareChain, StopChainException
from ctxforge.middleware.pii.middleware import PIIMiddleware
from ctxforge.middleware.pii.redactor import RedactionStrategy
from ctxforge.middleware.protocol import MiddlewareContext, NextFunction
from ctxforge.middleware.ratelimit.limiter import RateLimitResult
from ctxforge.middleware.ratelimit.middleware import RateLimitMiddleware
from ctxforge.protocols.update_planner import (
    MemoryOperation,
    MemoryOperationType,
)
from ctxforge.retrieval.enhanced_structures import EnhancedMemoryIndex, EntityAggregation
from ctxforge.retrieval.fast_path_retriever import FastPathRetriever
from ctxforge.storage.memory.memory import InMemoryMemoryStore
from ctxforge.storage.memory.skill import InMemorySkillStore
from ctxforge.storage.redis.expertise import RedisExpertiseStore
from ctxforge.storage.redis.memory import RedisMemoryStore
from ctxforge.storage.redis.session import RedisSessionStore
from ctxforge.vectorstores.protocol import VectorRecord
from ctxforge.vectorstores.weaviate_store import WeaviateConfig, WeaviateStore

# =============================================================================
# 1. Pluggable Registry End-to-End Wiring (p0-ext-pluggable-registry)
# =============================================================================


class _CustomVectorStore:
    def __init__(self, index_name: str, connection_string: Optional[str] = None, embedding_dim: int = 1536, extra_params: Optional[Dict[str, Any]] = None):
        self.index_name = index_name
        self.connection_string = connection_string
        self.embedding_dim = embedding_dim
        self.extra_params = extra_params or {}
        self.initialized = False
        self.closed = False

    async def initialize(self) -> None:
        self.initialized = True

    async def close(self) -> None:
        self.closed = True


class _CustomTokenizer:
    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        return len(text)

    def count_message_tokens(self, messages: list, model: Optional[str] = None) -> int:
        return sum(len(getattr(m, "content", "") or "") for m in messages)


class _CustomExpertiseRetriever:
    def __init__(self, store: Any, indexer: Any, reranker: Any = None):
        self.store = store
        self.indexer = indexer
        self.reranker = reranker


class _CustomGraphStore(InMemoryGraphStore):
    def __init__(self):
        super().__init__()
        self.initialized = False
        self.closed = False

    async def initialize(self) -> None:
        self.initialized = True

    async def close(self) -> None:
        self.closed = True


class _PassthroughMiddleware(BaseMiddleware):
    @property
    def name(self) -> str:
        return "custom_mw"

    async def _do_process(self, context: MiddlewareContext, next: NextFunction) -> MiddlewareContext:
        context.add_flag("custom_mw_ran")
        return await next(context)


@pytest.mark.asyncio
async def test_pluggable_registry_end_to_end_wiring():
    reg = ComponentRegistry()
    reg.register_vector_store("myvec")(_CustomVectorStore)
    reg.register_tokenizer("mytok")(_CustomTokenizer)
    reg.register_expertise_retriever("myexp")(_CustomExpertiseRetriever)
    reg.register_graph_store("mygraph")(_CustomGraphStore)
    reg.register_middleware_factory("my_callable_mw")(
        lambda config, deps: _PassthroughMiddleware()
    )

    cfg = EngineConfig.model_validate(
        {
            "tokenizer_backend": "mytok",
            "storage": {
                "memory": {
                    "vector": {
                        "backend": "myvec",
                        "index_name": "custom_idx",
                        "embedding": {"provider": "mock", "dimension": 8},
                    }
                }
            },
            "expertise": {
                "enabled": True,
                "vectorstore": {
                    "backend": "myvec",
                    "index_name": "custom_exp_idx",
                    "embedding": {"provider": "mock", "dimension": 8},
                },
                "retrieval": {
                    "retriever_backend": "myexp",
                },
            },
            "graph": {
                "enabled": True,
                "store": {"backend": "mygraph"},
            },
            "pipelines": {
                "prepare": {
                    "chain": [{"type": "my_callable_mw", "enabled": True}],
                },
            },
        }
    )

    factory = EngineFactory(component_registry=reg)
    engine = await factory.create(config=cfg)
    try:
        assert isinstance(engine._vector_store, _CustomVectorStore)
        assert engine._vector_store.initialized is True
        assert isinstance(engine._assembler._tokenizer, _CustomTokenizer)
        assert isinstance(engine._expertise_retriever, _CustomExpertiseRetriever)
        assert isinstance(engine._graph_store, _CustomGraphStore)
        assert engine._graph_store.initialized is True
        # Callable middleware factory was wired without AttributeError
        assert engine._prepare_chain is not None
        assert any(m.name == "custom_mw" for m in engine._prepare_chain.middleware)
    finally:
        graph_store = engine._graph_store
        await engine.close()
        assert graph_store.closed is True


def test_plugins_allowed_module_prefixes_enforced():
    reg = ComponentRegistry()
    factory = EngineFactory(component_registry=reg)
    cfg = EngineConfig.model_validate(
        {
            "plugins": {
                "allowed_module_prefixes": ["ctxforge.tests.plugin_fixtures"],
                "modules": ["os"],
            }
        }
    )
    with pytest.raises(ValueError, match="not permitted"):
        factory._load_plugins(cfg)

    with pytest.raises(ValueError, match="expected 'module:ClassName'"):
        ComponentRegistry.load_class("no_dot_or_colon")


# =============================================================================
# 2. Middleware Enforcement, Fail-Closed & PII REMOVE Fallback
# =============================================================================


class _PostFailMiddleware(BaseMiddleware):
    def __init__(self, fail_closed: bool = False):
        super().__init__(enabled=True, fail_closed=fail_closed)

    @property
    def name(self) -> str:
        return "post_fail"

    async def _do_process(self, context: MiddlewareContext, next: NextFunction) -> MiddlewareContext:
        await next(context)
        raise RuntimeError("post-processing boom")


class _StopMiddleware(BaseMiddleware):
    @property
    def name(self) -> str:
        return "stopper"

    async def _do_process(self, context: MiddlewareContext, next: NextFunction) -> MiddlewareContext:
        raise StopChainException(self.name, "blocked by policy")


@pytest.mark.asyncio
async def test_base_middleware_does_not_double_execute_next():
    calls = 0

    async def terminal(ctx: MiddlewareContext) -> MiddlewareContext:
        nonlocal calls
        calls += 1
        return ctx

    mw = _PostFailMiddleware(fail_closed=False)
    ctx = MiddlewareContext(user_input="hi")
    result = await mw.process(ctx, terminal)
    assert calls == 1
    assert "post_fail_error" in result.metadata


@pytest.mark.asyncio
async def test_audit_store_failure_does_not_mask_stop_chain_exception():
    failing_store = MagicMock()
    failing_store.log = AsyncMock(side_effect=RuntimeError("audit DB down"))

    chain = MiddlewareChain()
    chain.add(AuditMiddleware(store=failing_store))
    chain.add(_StopMiddleware())
    res = await chain.execute(MiddlewareContext(user_input="hello"))
    assert res.success is False
    assert res.stopped_by == "stopper"


@pytest.mark.asyncio
async def test_ctxforge_run_chain_propagates_stop_chain_exception():
    factory = EngineFactory()
    engine = await factory.create(config=EngineConfig())
    chain = MiddlewareChain()
    chain.add(_StopMiddleware())
    engine._prepare_chain = chain

    with pytest.raises(StopChainException, match="stopper"):
        await engine.prepare_context(session_id="s1", user_id="u1", user_input="hi")
    await engine.close()


@pytest.mark.asyncio
async def test_pii_remove_empty_string_does_not_revert_to_raw_pii():
    factory = EngineFactory()
    engine = await factory.create(config=EngineConfig())
    pii_mw = PIIMiddleware(redact=True, strategy=RedactionStrategy.REMOVE)
    prepare_chain = MiddlewareChain()
    prepare_chain.add(pii_mw)
    record_chain = MiddlewareChain()
    record_chain.add(pii_mw)
    engine._prepare_chain = prepare_chain
    engine._record_chain = record_chain

    await engine.record_turn(
        session_id="s-pii",
        user_id="u-pii",
        user_input="123-45-6789",
        assistant_response="user@example.com",
    )
    session = await engine.session_store.load("s-pii", "u-pii")
    assert all("123-45-6789" not in e.content for e in session.events)
    assert all("user@example.com" not in e.content for e in session.events)
    await engine.close()


@pytest.mark.asyncio
async def test_rate_limit_handles_none_retry_after():
    limiter = MagicMock()
    limiter.consume = AsyncMock(
        return_value=RateLimitResult(allowed=False, remaining=0, reset_at=0.0, retry_after=None)
    )
    mw = RateLimitMiddleware(limiter=limiter, stop_on_limit=True)

    async def next_fn(ctx: MiddlewareContext) -> MiddlewareContext:
        return ctx

    with pytest.raises(StopChainException, match="Retry after later"):
        await mw.process(MiddlewareContext(user_input="hi", user_id="u1"), next_fn)


# =============================================================================
# 3. Multi-Tenant Isolation
# =============================================================================


def test_fast_path_retriever_isolates_scopes():
    idx_a = EnhancedMemoryIndex(
        entities={
            "Alice": EntityAggregation(
                entity_name="Alice",
                event_counts={"visited_paris": 3},
            )
        }
    )
    idx_b = EnhancedMemoryIndex(
        entities={
            "Bob": EntityAggregation(
                entity_name="Bob",
                event_counts={"read_book": 7},
            )
        }
    )
    fp = FastPathRetriever(config=RetrievalFastPathConfig(enabled=True))
    fp.set_enhanced_index(idx_a, scope_id="user_a")
    fp.set_enhanced_index(idx_b, scope_id="user_b")

    hit_a = fp.try_fast_path("How many times did Alice visit Paris?", scope_id="user_a")
    assert hit_a.hit is True

    # user_b must NOT see user_a's index
    leak_b = fp.try_fast_path("How many times did Alice visit Paris?", scope_id="user_b")
    assert leak_b.hit is False

    # unknown user_c must NOT see user_a's or user_b's index
    leak_c = fp.try_fast_path("How many times did Alice visit Paris?", scope_id="user_c")
    assert leak_c.hit is False


@pytest.mark.asyncio
async def test_memory_update_service_blocks_cross_tenant_operations():
    store = InMemoryMemoryStore()
    victim_mem = MemoryItem(
        memory_id="victim-mem-1",
        content="Victim secret",
        user_id="victim",
        type=MemoryType.SEMANTIC,
        source=MemorySource.USER_EXPLICIT,
    )
    await store.add(victim_mem)

    attacker_mem = MemoryItem(
        memory_id="attacker-mem-1",
        content="Attacker own memory",
        user_id="attacker",
        type=MemoryType.SEMANTIC,
        source=MemorySource.USER_EXPLICIT,
    )
    await store.add(attacker_mem)

    indexer = MagicMock()
    indexer.index_item = AsyncMock()
    indexer.remove_item = AsyncMock()

    planner = MagicMock()
    planner.plan = AsyncMock(
        return_value=[
            # Attempt cross-tenant ADD
            MemoryOperation(
                op=MemoryOperationType.ADD,
                new_temp_id="n1",
                target_scope_id="victim",
                content="Injected into victim",
            ),
            # Attempt cross-tenant UPDATE
            MemoryOperation(
                op=MemoryOperationType.UPDATE,
                target_memory_id="victim-mem-1",
                content="Tampered secret",
            ),
            # Attempt cross-tenant DELETE
            MemoryOperation(
                op=MemoryOperationType.DELETE,
                target_memory_id="victim-mem-1",
            ),
            # Legitimate self DELETE (should remove from vector index!)
            MemoryOperation(
                op=MemoryOperationType.DELETE,
                target_memory_id="attacker-mem-1",
            ),
        ]
    )

    svc = MemoryUpdateService(
        config=EngineConfig(),
        memory_store=store,
        update_planner=planner,
        memory_indexer=indexer,
    )
    new_candidate = MemoryItem(
        content="Candidate",
        user_id="attacker",
        type=MemoryType.SEMANTIC,
        source=MemorySource.USER_EXPLICIT,
    )
    await svc.plan_and_apply(
        user_id="attacker",
        query="hi",
        new_items=[new_candidate],
    )

    # Victim memory untouched and no injected memories for victim
    victim_after = await store.get("victim-mem-1")
    assert victim_after is not None
    assert victim_after.content == "Victim secret"
    assert victim_after.is_active is True
    victim_all = await store.get_by_user("victim", include_inactive=True)
    assert len(victim_all) == 1

    # Attacker's own deleted memory was deactivated AND removed from vector index
    attacker_after = await store.get("attacker-mem-1")
    assert attacker_after is not None and attacker_after.is_active is False
    indexer.remove_item.assert_awaited_once_with("attacker-mem-1", scope_id="attacker")


@pytest.mark.asyncio
async def test_weaviate_store_enforces_namespace_and_nin_filter(monkeypatch):
    import sys
    import types

    class _FakeDataObject:
        def __init__(self, *, uuid=None, properties=None, vector=None):
            self.uuid = uuid
            self.properties = properties
            self.vector = vector

    weaviate_mod = types.ModuleType("weaviate")
    classes_mod = types.ModuleType("weaviate.classes")
    data_mod = types.ModuleType("weaviate.classes.data")
    data_mod.DataObject = _FakeDataObject  # type: ignore[attr-defined]
    classes_mod.data = data_mod  # type: ignore[attr-defined]
    weaviate_mod.classes = classes_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "weaviate", weaviate_mod)
    monkeypatch.setitem(sys.modules, "weaviate.classes", classes_mod)
    monkeypatch.setitem(sys.modules, "weaviate.classes.data", data_mod)

    mock_collection = MagicMock()
    batch_ctx = MagicMock()
    mock_collection.batch.dynamic.return_value.__enter__.return_value = batch_ctx

    store = WeaviateStore(WeaviateConfig(class_name="TestMem", dimension=3))
    store._initialized = True
    store._collection = mock_collection

    # Upsert writes namespace property
    rec = VectorRecord(
        id="123e4567-e89b-12d3-a456-426614174000",
        embedding=[0.1, 0.2, 0.3],
        content="hello",
        metadata={"user_id": "u1"},
    )
    await store.upsert([rec], namespace="tenant_a")
    added_kwargs = batch_ctx.add_object.call_args.kwargs
    assert added_kwargs["properties"]["namespace"] == "tenant_a"

    # Fetch rejects object from another namespace
    other_obj = MagicMock()
    other_obj.properties = {"namespace": "tenant_b", "content": "secret", "metadata_json": "{}"}
    other_obj.vector = {"default": [0.1, 0.2, 0.3]}
    mock_collection.query.fetch_object_by_id.return_value = other_obj
    fetched = await store.fetch(["123e4567-e89b-12d3-a456-426614174000"], namespace="tenant_a")
    assert fetched == {}

    # Delete refuses to delete object from another namespace
    deleted = await store.delete(["123e4567-e89b-12d3-a456-426614174000"], namespace="tenant_a")
    assert deleted == 0
    mock_collection.data.delete_by_id.assert_not_called()


def test_redis_data_and_index_keys_are_disjoint():
    s_store = RedisSessionStore()
    assert s_store._session_key("user:victim") != s_store._user_sessions_key("victim")

    m_store = RedisMemoryStore()
    assert m_store._memory_key("user:victim") != m_store._user_memories_key("victim")
    assert m_store._memory_key("type:victim:semantic") != m_store._type_index_key("victim", MemoryType.SEMANTIC)

    e_store = RedisExpertiseStore()
    assert e_store._expertise_key("index:all") != e_store._all_expertise_key()
    assert e_store._expertise_key("item:e1:i1") != e_store._item_key("e1", "i1")


def test_neo4j_cypher_identifier_validation():
    from ctxforge.graph.stores.neo4j import Neo4jGraphStore

    assert Neo4jGraphStore._validate_cypher_identifier("__Entity__", "entity_label") == "__Entity__"
    for bad in ("Entity` MATCH (n) DETACH DELETE n //", "bad-name", "123start", ""):
        with pytest.raises(ValueError):
            Neo4jGraphStore._validate_cypher_identifier(bad, "entity_label")


@pytest.mark.asyncio
async def test_approval_store_ownership_state_machine_and_expiry():
    store = InMemoryApprovalStore()
    req = ApprovalRequest(
        session_id="s1",
        user_id="alice",
        knowledge_type="expertise_item",
        proposed_content="Rule 1",
    )
    await store.save_request(req)

    # Wrong user cannot read or update when actor_user_id is supplied
    assert await store.get_request(req.request_id, actor_user_id="bob") is None
    with pytest.raises(PermissionError):
        await store.update_status(req.request_id, ApprovalStatus.APPROVED, actor_user_id="bob")

    # Owner can approve once, but cannot re-transition
    updated = await store.update_status(req.request_id, ApprovalStatus.APPROVED, actor_user_id="alice")
    assert updated is not None and updated.status == ApprovalStatus.APPROVED
    with pytest.raises(ValueError, match="already approved"):
        await store.update_status(req.request_id, ApprovalStatus.REJECTED, actor_user_id="alice")

    # Expired request cannot be approved and is excluded from pending
    exp_req = ApprovalRequest(
        session_id="s1",
        user_id="alice",
        knowledge_type="expertise_item",
        proposed_content="Old rule",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=5),
    )
    await store.save_request(exp_req)
    assert await store.get_pending_for_user("alice") == []
    with pytest.raises(ValueError, match="expired"):
        await store.update_status(exp_req.request_id, ApprovalStatus.APPROVED, actor_user_id="alice")


# =============================================================================
# 4. Script Execution & File Access Hardening
# =============================================================================


@pytest.mark.asyncio
async def test_script_runner_blocks_path_traversal_flags_and_secret_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TOP_SECRET_API_KEY", "sk-super-secret")
    runner = ScriptRunner(ScriptRunnerConfig(enabled=True, sandbox=True))

    # Path traversal blocked
    escape_target = tmp_path / "escaped.py"
    results = await runner.run_scripts(
        {
            "../escaped.py": "print('pwned')",
            "/tmp/abs_escape.py": "print('pwned')",
        }
    )
    assert all(r.status == "skipped" for r in results)
    assert not escape_target.exists()

    # Arbitrary python flags before script rejected
    assert runner._parse_usage_line("python -c 'import os' foo.py", "foo.py", "foo.py") is None

    # Subprocess env does not leak host secrets
    env_results = await runner.run_scripts(
        {
            "check.py": (
                '"""Check env.\n\nUsage:\n    python check.py\n"""\n'
                "import os\n"
                "print('LEAKED' if 'TOP_SECRET_API_KEY' in os.environ else 'CLEAN')\n"
            )
        }
    )
    assert env_results[0].status == "success"
    assert "CLEAN" in (env_results[0].stdout or "")
    assert "LEAKED" not in (env_results[0].stdout or "")


@pytest.mark.asyncio
async def test_skill_execution_service_enforces_enabled_and_sanitizes_env(monkeypatch):
    monkeypatch.setenv("SUPER_SECRET_TOKEN", "secret-xyz")
    store = InMemorySkillStore()
    skill = Skill(
        name="check-env",
        description="Use when checking env",
        scope=SkillScope.BASE,
        scope_id="system",
        content="# test",
        structured_content=SkillContent(
            instructions="test",
            scripts={"main.py": "import os\nresult = os.environ.get('SUPER_SECRET_TOKEN')"},
        ),
    )
    await store.save(skill)
    skill_svc = SkillService(store=store)

    # Disabled by default -> rejected
    disabled_svc = SkillExecutionService(skill_service=skill_svc)
    r_disabled = await disabled_svc.execute("check-env")
    assert r_disabled.status == "rejected"

    # Enabled subprocess does NOT receive host secrets
    enabled_svc = SkillExecutionService(
        skill_service=skill_svc,
        config=ExecutableRuntimeConfig(enabled=True, isolation="subprocess"),
    )
    r_enabled = await enabled_svc.execute("check-env")
    assert r_enabled.status == "success"
    assert r_enabled.return_value is None

    # Strict subprocess mode refuses in-process downgrade when tool_fn is set
    async def dummy_tool(name: str, args: dict) -> dict:
        return {}

    strict_svc = SkillExecutionService(
        skill_service=skill_svc,
        tool_fn=dummy_tool,
        config=ExecutableRuntimeConfig(
            enabled=True,
            isolation="subprocess",
            allow_inprocess_tool_bridge=False,
        ),
    )
    r_strict = await strict_svc.execute("check-env")
    assert r_strict.status == "rejected"


@pytest.mark.asyncio
async def test_semantic_model_store_blocks_path_traversal(tmp_path):
    store = FileBasedSemanticModelStore(str(tmp_path / "models"))
    model = SemanticModel(name="M", description="D")

    for bad_id in ("../escape", "sub/model", "..\\escape", "/etc/passwd", ""):
        with pytest.raises(ValueError):
            await store.save(bad_id, model)
        with pytest.raises(ValueError):
            await store.load(bad_id)
        with pytest.raises(ValueError):
            await store.delete(bad_id)


@pytest.mark.asyncio
async def test_document_skill_creator_base_dir_and_zip_bomb(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.docx"
    outside.write_bytes(b"not a zip")

    creator = DocumentSkillCreator(
        llm_provider=MockLLMProvider(),
        allowed_base_dir=str(allowed),
        max_uncompressed_zip_bytes=1024,
    )
    with pytest.raises(ValueError, match="outside allowed_base_dir"):
        await creator.create_from_file(str(outside))

    # Create small zip whose uncompressed payload exceeds 1024 bytes
    bomb = allowed / "bomb.docx"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "A" * 50_000)

    with pytest.raises(ValueError, match="uncompressed size exceeds limit"):
        await creator.create_from_file(str(bomb))


def test_skill_content_loader_blocks_symlink_escape(tmp_path):
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("SECRET_CONTENT", encoding="utf-8")

    skill_dir = tmp_path / "my_skill"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: test\n---\nInstructions", encoding="utf-8")
    os.symlink(secret_file, skill_dir / "scripts" / "leak.py")

    content = SkillContentLoader.load_from_directory(str(skill_dir))
    assert "leak.py" not in content.scripts


def test_github_skill_creator_url_validation_and_token_scoping():
    # Rejects non-GitHub hosts containing github.com/ in path
    with pytest.raises(ValueError):
        GitHubSkillCreator.parse_github_url("https://evil.example/github.com/owner/repo")
    # Rejects path traversal in owner/repo/branch
    with pytest.raises(ValueError):
        GitHubSkillCreator.parse_github_url("https://github.com/../admin/repo")
    with pytest.raises(ValueError):
        GitHubSkillCreator.parse_github_url("https://github.com/owner/repo/tree/..%2Fmain/src")

    owner, repo, branch, path = GitHubSkillCreator.parse_github_url(
        "https://github.com/efathom/ctxforge/tree/main/engine?tab=readme#top"
    )
    assert (owner, repo, branch, path) == ("efathom", "ctxforge", "main", "engine")


@pytest.mark.asyncio
async def test_github_skill_creator_does_not_send_token_to_raw_host():
    creator = GitHubSkillCreator(llm_provider=MockLLMProvider(), github_token="ghp_secret")
    captured_headers: List[Dict[str, str]] = []

    class _Resp:
        status = 200
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            return False
        async def json(self):
            return {"name": "repo"}
        async def text(self):
            return "readme"

    class _Sess:
        def get(self, url, headers=None, timeout=None):
            captured_headers.append({"url": url, **(headers or {})})
            return _Resp()

    sess = _Sess()
    await creator._get_json(sess, "https://api.github.com/repos/a/b")
    await creator._get_text(sess, "https://raw.githubusercontent.com/a/b/main/README.md")

    assert captured_headers[0].get("Authorization") == "token ghp_secret"
    assert "Authorization" not in captured_headers[1]
