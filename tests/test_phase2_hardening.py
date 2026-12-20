"""Phase 2 regression tests: security middleware hardening, LLM provider lifecycle
& wire format, background task & close lifecycle, rerankers, and ConfigLoader."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from ctxforge.config.base import EngineConfig, StorageBackendType
from ctxforge.config.loader import ConfigLoader
from ctxforge.core.expertise import ExpertiseItem, ExpertiseSection
from ctxforge.core.memory import MemoryItem, MemorySource, MemoryType
from ctxforge.engine.factory import EngineFactory
from ctxforge.llm._openai_wire import serialize_openai_message
from ctxforge.llm.azure_openai_provider import AzureOpenAIConfig, AzureOpenAILLMProvider
from ctxforge.llm.local_embedding_provider import LocalEmbeddingProvider
from ctxforge.llm.mock_provider import MockLLMProvider
from ctxforge.llm.openai_provider import OpenAIConfig, OpenAILLMProvider
from ctxforge.llm.openrouter_provider import OpenRouterConfig
from ctxforge.middleware.content.filters import FilterAction, KeywordFilter
from ctxforge.middleware.content.middleware import ContentFilterMiddleware
from ctxforge.middleware.pii.detector import DEFAULT_PATTERNS, PIIDetector, PIIType
from ctxforge.middleware.protocol import MiddlewareContext
from ctxforge.middleware.ratelimit.limiter import (
    InMemoryRateLimiter,
    SlidingWindowLimiter,
    TokenBucketLimiter,
)
from ctxforge.protocols.context import ContextRetrievalResult
from ctxforge.protocols.llm import ChatMessage
from ctxforge.protocols.retriever import RetrievalResult
from ctxforge.retrieval.rerankers.expertise import (
    ExpertiseDiversityReranker,
    ExpertiseRetrievalResult,
)
from ctxforge.retrieval.rerankers.llm import LLMContextReranker
from ctxforge.retrieval.rerankers.memory import DiversityReranker

# =============================================================================
# 1. Security Middleware Hardening
# =============================================================================


def test_pii_detector_phone_repr_isolation_and_alternation():
    detector = PIIDetector()
    matches_us = detector.detect("Call +1-555-123-4567 today")
    assert any(m.pii_type == PIIType.PHONE for m in matches_us)

    matches_intl = detector.detect("Reach +44 20 7946 0958")
    assert any(m.pii_type == PIIType.PHONE for m in matches_intl)

    # __repr__ must not leak raw PII value
    ssn_matches = detector.detect("SSN 123-45-6789")
    assert ssn_matches
    assert "123-45-6789" not in repr(ssn_matches[0])

    # add_pattern must not mutate module-global DEFAULT_PATTERNS
    orig_len = len(DEFAULT_PATTERNS[PIIType.EMAIL])
    detector.add_pattern(PIIType.EMAIL, r"custom-\d+@example\.org")
    assert len(DEFAULT_PATTERNS[PIIType.EMAIL]) == orig_len

    # enabled_types=set() detects nothing (does not fall back to all types)
    empty_detector = PIIDetector(enabled_types=set())
    assert empty_detector.detect("user@example.com 123-45-6789") == []

    # Alternating capture groups where group 1 is None must not crash
    alt_detector = PIIDetector(enabled_types={PIIType.CUSTOM})
    alt_detector.add_pattern(PIIType.CUSTOM, r"(FOO-\d+)|(BAR-\d+)")
    alt_matches = alt_detector.detect("Token BAR-999 here")
    assert len(alt_matches) == 1
    assert alt_matches[0].value == "BAR-999"


@pytest.mark.asyncio
async def test_content_filter_case_insensitive_redact_and_nonword_keywords():
    kf = KeywordFilter()
    kf.add_keywords("xss", ["<script>"], action=FilterAction.REDACT)
    kf.add_keywords("profanity", ["badword"], action=FilterAction.REDACT)

    mw = ContentFilterMiddleware(filter=kf, stop_on_block=False, redact_on_match=False)

    async def next_fn(ctx: MiddlewareContext) -> MiddlewareContext:
        return ctx

    ctx = MiddlewareContext(user_input="Hello BADWORD and <script>alert(1)</script>")
    res = await mw.process(ctx, next_fn)
    assert "BADWORD" not in res.processed_input
    assert "<script>" not in res.processed_input
    assert "[REDACTED]" in res.processed_input


@pytest.mark.asyncio
async def test_rate_limiters_bounded_lru_monotonic_and_input_validation(monkeypatch):
    tb = TokenBucketLimiter(rate=10.0, capacity=5, max_keys=3)
    for i in range(6):
        await tb.consume(f"u{i}")
    assert len(tb._buckets) <= 3

    sw = SlidingWindowLimiter(limit=5, window_seconds=10.0, max_keys=3)
    for i in range(6):
        await sw.consume(f"u{i}")
    assert len(sw._requests) <= 3

    im = InMemoryRateLimiter(limit=5, window_seconds=10.0, max_keys=3)
    for i in range(6):
        await im.consume(f"u{i}")
    assert len(im._windows) <= 3

    # Negative tokens rejected
    with pytest.raises(ValueError):
        await tb.consume("u1", tokens=-5)
    with pytest.raises(ValueError):
        await sw.consume("u1", tokens=-1)
    with pytest.raises(ValueError):
        await im.consume("u1", tokens=-1)

    # Backward wall-clock jump does not lock out monotonic TokenBucketLimiter
    tb2 = TokenBucketLimiter(rate=10.0, capacity=5, initial_tokens=5)
    assert (await tb2.consume("u1", 1)).allowed is True
    monkeypatch.setattr("ctxforge.middleware.ratelimit.limiter.time.time", lambda: 100.0)
    assert (await tb2.consume("u1", 1)).allowed is True


# =============================================================================
# 2. LLM Providers: Secret Repr, Lifecycle, Locking & Wire Format
# =============================================================================


@pytest.mark.asyncio
async def test_llm_configs_hide_api_key_and_providers_close_cleanly():
    ocfg = OpenAIConfig(api_key="sk-secret-openai")
    acfg = AzureOpenAIConfig(api_key="az-secret-key", azure_endpoint="https://x.openai.azure.com")
    rcfg = OpenRouterConfig(api_key="sk-or-secret")

    assert "sk-secret-openai" not in repr(ocfg)
    assert "az-secret-key" not in repr(acfg)
    assert "sk-or-secret" not in repr(rcfg)

    # OpenAI close & count_message_tokens with None content
    op = OpenAILLMProvider(ocfg)
    mock_client = MagicMock()
    mock_client.close = AsyncMock()
    op._client = mock_client
    assert op.count_message_tokens([ChatMessage(role="assistant", content=None)]) == 4
    await op.close()
    mock_client.close.assert_awaited_once()
    assert op._client is None

    # Azure close closes both SDK client and custom httpx client
    ap = AzureOpenAILLMProvider(acfg)
    az_client = MagicMock()
    az_client.close = AsyncMock()
    http_client = MagicMock()
    http_client.aclose = AsyncMock()
    ap._client = az_client
    ap._http_client = http_client
    await ap.close()
    az_client.close.assert_awaited_once()
    http_client.aclose.assert_awaited_once()

    # MockLLMProvider handles None content in chat/count_message_tokens
    mp = MockLLMProvider(default_response="ok")
    resp = await mp.chat([ChatMessage(role="assistant", content=None)])
    assert resp.content == "ok"


@pytest.mark.asyncio
async def test_local_embedding_provider_locks_concurrent_model_load():
    provider = LocalEmbeddingProvider({"model": "test-model", "max_length": 256})
    load_calls = 0

    class _FakeModel:
        def __init__(self):
            self.max_seq_length = 0

        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, texts, **kwargs):
            assert "max_length" not in kwargs
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def fake_load():
        nonlocal load_calls
        import time as _t

        load_calls += 1
        _t.sleep(0.05)
        return _FakeModel()

    provider._load_model = fake_load  # type: ignore[method-assign]

    # 5 concurrent embed() calls must only load the model ONCE
    results = await asyncio.gather(*[provider.embed(["hello"]) for _ in range(5)])
    assert load_calls == 1
    assert provider._model.max_seq_length == 256
    assert all(isinstance(x, float) for x in results[0].embeddings[0])


def test_openai_wire_handles_empty_wrapped_and_tool_role():
    # Empty tool_calls omitted
    m_empty = ChatMessage(role="assistant", content="hi", function_call={"tool_calls": []})
    p_empty = serialize_openai_message(m_empty)
    assert "tool_calls" not in p_empty

    # Already-wrapped OpenAI tool_call supported + datetime serialized safely
    m_wrapped = ChatMessage(
        role="assistant",
        content=None,
        function_call={
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": {"ts": datetime(2026, 1, 1, tzinfo=timezone.utc)}},
                }
            ]
        },
    )
    p_wrapped = serialize_openai_message(m_wrapped)
    assert p_wrapped["tool_calls"][0]["function"]["name"] == "get_time"
    assert "2026" in p_wrapped["tool_calls"][0]["function"]["arguments"]

    # role="tool" preserves tool_call_id
    m_tool = ChatMessage(role="tool", content='{"ok": true}', function_call={"tool_call_id": "call_1"})
    p_tool = serialize_openai_message(m_tool)
    assert p_tool["role"] == "tool"
    assert p_tool["tool_call_id"] == "call_1"


# =============================================================================
# 3. Engine Close Lifecycle & Rerankers
# =============================================================================


@pytest.mark.asyncio
async def test_engine_close_cancels_hanging_tasks_and_deduplicates_resource_close():
    engine = await EngineFactory().create(config=EngineConfig())
    close_count = 0

    class _Owned:
        async def close(self):
            nonlocal close_count
            close_count += 1

    owned = _Owned()
    # Add twice to ensure deduplication via closed_ids
    engine._owned_resources.extend([owned, owned])

    cancelled = False

    async def hanging():
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise

    task = asyncio.create_task(hanging())
    engine._background_tasks.add(task)
    await asyncio.sleep(0)  # allow task to enter its try block before close()
    # Use a tiny wait timeout in test by monkeypatching wait_for_background_tasks
    engine.wait_for_background_tasks = AsyncMock()  # type: ignore[method-assign]

    await engine.close()
    assert task.cancelled() is True
    assert cancelled is True
    assert close_count == 1


@pytest.mark.asyncio
async def test_rerankers_promote_beyond_top_k_and_handle_nan():
    # LLMContextReranker must evaluate candidate #2 even when top_k=1
    m1 = MemoryItem(memory_id="m1", content="Weak", user_id="u1", type=MemoryType.SEMANTIC, source=MemorySource.USER_EXPLICIT)
    m2 = MemoryItem(memory_id="m2", content="Best match", user_id="u1", type=MemoryType.SEMANTIC, source=MemorySource.USER_EXPLICIT)
    llm = MockLLMProvider(default_response='[{"id": "m1", "score": 0.1}, {"id": "m2", "score": 0.99}]')
    reranker = LLMContextReranker(llm_provider=llm)
    out = await reranker.rerank(
        query="best",
        results=[
            ContextRetrievalResult(item=m1, score=0.9, retrieval_method="base"),
            ContextRetrievalResult(item=m2, score=0.2, retrieval_method="base"),
        ],
        top_k=1,
    )
    assert len(out) == 1
    assert out[0].item.item_id == "m2"

    # DiversityReranker & ExpertiseDiversityReranker must not infinite-loop on NaN scores
    div_mem = DiversityReranker()
    nan_results = [
        RetrievalResult(memory=m1, score=float("nan"), retrieval_method="base"),
        RetrievalResult(memory=m2, score=float("-inf"), retrieval_method="base"),
    ]
    res_mem = await asyncio.wait_for(div_mem.rerank("q", nan_results, top_k=2), timeout=1.0)
    assert len(res_mem) == 2
    assert await div_mem.rerank("q", nan_results, top_k=0) == []

    e1 = ExpertiseItem(item_id="strat-00001", section=ExpertiseSection.STRATEGIES, content="Rule 1")
    e2 = ExpertiseItem(item_id="strat-00002", section=ExpertiseSection.STRATEGIES, content="Rule 2")
    div_exp = ExpertiseDiversityReranker()
    nan_exp = [
        ExpertiseRetrievalResult(item=e1, score=float("nan"), retrieval_method="base"),
        ExpertiseRetrievalResult(item=e2, score=float("-inf"), retrieval_method="base"),
    ]
    res_exp = await asyncio.wait_for(div_exp.rerank("q", nan_exp, top_k=2), timeout=1.0)
    assert len(res_exp) == 2
    assert await div_exp.rerank("q", nan_exp, top_k=0) == []


# =============================================================================
# 4. ConfigLoader Env Vars, YAML Round-Trip & Legacy Persistence Translation
# =============================================================================


def test_config_loader_yaml_round_trip_and_env_overrides(tmp_path, monkeypatch):
    loader = ConfigLoader()
    cfg = EngineConfig()
    yaml_path = tmp_path / "roundtrip.yaml"
    loader.save_to_file(cfg, str(yaml_path))

    # Must load back cleanly with yaml.safe_load (no !!python/object tags!)
    reloaded = loader.load_from_file(str(yaml_path))
    assert reloaded.name == cfg.name
    assert reloaded.llm.provider == cfg.llm.provider

    # Snake_case env vars and integer "1" values must bind properly
    monkeypatch.setenv("CTXFORGE_LLM_API_KEY", "sk-env-test")
    monkeypatch.setenv("CTXFORGE_LLM_MAX_TOKENS", "2048")
    monkeypatch.setenv("CTXFORGE_LLM_MAX_RETRIES", "1")
    monkeypatch.setenv("CTXFORGE_LLM__MODEL", "gpt-4o")
    merged = loader.with_env_overrides(EngineConfig())
    assert merged.llm.api_key == "sk-env-test"
    assert merged.llm.max_tokens == 2048
    assert merged.llm.max_retries == 1 and type(merged.llm.max_retries) is int
    assert merged.llm.model == "gpt-4o"


def test_legacy_memory_store_persistence_connection_string_preserved():
    cfg = EngineConfig.model_validate(
        {
            "storage": {
                "memory": {
                    "backend": "postgres",
                    "connection_string": "postgresql://u:p@localhost:5432/db",
                    "extra_params": {"pool_size": 5},
                }
            }
        }
    )
    assert cfg.storage.memory.store_backend == StorageBackendType.POSTGRES
    assert cfg.storage.memory.store_connection_string == "postgresql://u:p@localhost:5432/db"
    assert cfg.storage.memory.store_extra_params == {"pool_size": 5}
