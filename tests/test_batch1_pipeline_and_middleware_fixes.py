"""
Regression tests for Batch 1 fixes across:
- Skills lifecycle, generation, execution, and matching
- Memory extraction, entropy gating, integration pipeline, and consolidation
- Graph entity linking, expertise retrieval/indexing/curation/reflection, and compaction
- Multi-phase and multi-tenant middleware wiring
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from ctxforge.compaction.importance import ImportanceCondenser
from ctxforge.compaction.sliding_window import SlidingWindowCondenser
from ctxforge.compaction.structured_summary import StructuredSummarizingCondenser
from ctxforge.compaction.summarizing import SummarizingCondenser
from ctxforge.compaction.view import CompactionView
from ctxforge.config.base import (
    ConsolidationQualityConfig,
    EntropyGateConfig,
    QueryRewriteConfig,
    SkillGenerationConfig,
)
from ctxforge.core.events import Event, EventType
from ctxforge.core.expertise import (
    Expertise,
    ExpertiseItem,
    ExpertiseSection,
    UsageFeedback,
)
from ctxforge.core.memory import MemoryFactory, MemoryItem, MemoryType
from ctxforge.core.session import Session
from ctxforge.core.skill import (
    EvaluationLevel,
    Skill,
    SkillContent,
    SkillEvaluation,
    SkillMetadata,
    SkillRelationship,
    SkillRelationType,
    SkillScope,
)
from ctxforge.engine.prompts.skill_generation import CANDIDATE_METADATA_SYSTEM_PROMPT
from ctxforge.engine.services.preference_evolution_service import (
    PreferenceEvolutionService,
)
from ctxforge.engine.services.query_rewriter_service import QueryRewriterService
from ctxforge.engine.services.scoped_memory_service import ScopedMemoryService
from ctxforge.engine.services.skill_effectiveness_service import (
    SkillEffectivenessService,
)
from ctxforge.engine.services.skill_evaluation_service import SkillEvaluationService
from ctxforge.engine.services.skill_execution_service import (
    ExecutableRuntimeConfig,
    SkillExecutionService,
)
from ctxforge.engine.services.skill_generator_service import SkillGeneratorService
from ctxforge.engine.services.skill_lifecycle_service import SkillLifecycleService
from ctxforge.engine.services.skill_matcher import SkillMatcher
from ctxforge.engine.services.skill_service import SkillService
from ctxforge.engine.services.skill_validator import SkillValidator
from ctxforge.expertise.curator import ExpertiseCurator, RuleBasedCurator
from ctxforge.expertise.reflector import ExpertiseReflector
from ctxforge.extraction.consolidation.conflict_aware import (
    ConflictAwareConsolidator,
    ConsolidationAction,
)
from ctxforge.extraction.entropy_gate import EntropyGate
from ctxforge.extraction.integration_config import IntegrationConfig
from ctxforge.extraction.integration_pipeline import MemoryIntegrationPipeline
from ctxforge.extraction.llm_extractor import LLMExtractor
from ctxforge.extraction.observation_extractor import ObservationExtractor
from ctxforge.extraction.pattern_extractor import DEFAULT_PATTERNS, PatternExtractor
from ctxforge.llm.mock_provider import MockLLMProvider
from ctxforge.middleware.protocol import MiddlewareContext
from ctxforge.middleware.query_rewriter import QueryRewriterMiddleware
from ctxforge.middleware.ratelimit.limiter import TokenBucketLimiter
from ctxforge.middleware.ratelimit.middleware import RateLimitMiddleware
from ctxforge.middleware.scoped_memory import ScopedMemoryMiddleware
from ctxforge.middleware.session_observation import SessionObservationMiddleware
from ctxforge.middleware.skill_effectiveness import SkillEffectivenessMiddleware
from ctxforge.middleware.skill_generation import SkillGenerationMiddleware
from ctxforge.middleware.skills import SkillRequestMiddleware, SkillsMiddleware
from ctxforge.protocols.compactor import CompactionConfig
from ctxforge.protocols.extractor import ExtractionCandidate, ExtractionConfig
from ctxforge.protocols.llm import LLMResponse
from ctxforge.retrieval.indexers.expertise import ExpertiseIndexer
from ctxforge.retrieval.retrievers.expertise import (
    ExpertiseRetrievalConfig,
    ExpertiseRetriever,
    HybridExpertiseRetriever,
)
from ctxforge.storage.memory.expertise import InMemoryExpertiseStore
from ctxforge.storage.memory.memory import InMemoryMemoryStore
from ctxforge.storage.memory.scoped_memory import InMemoryScopedMemoryStore
from ctxforge.storage.memory.skill import InMemorySkillStore
from ctxforge.vectorstores.protocol import VectorQueryResult

# =============================================================================
# Step 1: Skills Pipeline Fixes
# =============================================================================


class TestSkillsPipelineFixes:
    @pytest.mark.asyncio
    async def test_lifecycle_does_not_persist_rejected_session_skill(self):
        store = InMemorySkillStore()
        skill_service = SkillService(store)

        llm = MockLLMProvider(latency_ms=0)
        llm.set_responses([
            json.dumps([
                {
                    "name": "bad-generated-skill",
                    "description": "A skill that should fail evaluation",
                    "when_to_use": "Never",
                    "category": "debugging",
                    "triggers": ["bad skill"],
                }
            ]),
            json.dumps({
                "instructions": (
                    "# Bad Skill\n\n"
                    "1. Step one with enough detail to pass validator\n"
                    "2. Step two with enough detail to pass validator\n"
                    "3. Step three confirming completion"
                ),
                "scripts": {},
                "references": {},
            }),
            json.dumps({
                "safety": "poor",
                "safety_reason": "Unsafe",
                "completeness": "poor",
                "completeness_reason": "Incomplete",
                "executability": "poor",
                "executability_reason": "Not actionable",
                "maintainability": "poor",
                "maintainability_reason": "Poor",
                "cost_awareness": "poor",
                "cost_awareness_reason": "Costly",
            }),
        ])

        generator = SkillGeneratorService(
            llm, skill_service, config=SkillGenerationConfig(min_session_events=1),
        )
        lifecycle = SkillLifecycleService(
            generator=generator,
            validator=SkillValidator(),
            evaluator=SkillEvaluationService(llm),
            skill_service=skill_service,
            min_evaluation_score=0.5,
        )

        events = [Event(type=EventType.USER, content="Do something")]
        accepted = await lifecycle.create_from_session(events, "proj-reject")
        assert accepted == []
        # Rejected skill must NOT remain in the store
        leaked = await store.get("bad-generated-skill", SkillScope.PROJECT, "proj-reject")
        assert leaked is None

    @pytest.mark.asyncio
    async def test_lifecycle_retire_skips_skills_with_zero_recorded_outcomes(self):
        store = InMemorySkillStore()
        skill_service = SkillService(store)
        eff_service = SkillEffectivenessService(store)

        skill = Skill(
            name="used-but-unrated",
            description="Used many times without explicit outcomes",
            scope=SkillScope.PROJECT,
            scope_id="proj-1",
            content="# Instructions\n1. Step one\n2. Step two",
            triggers=["unrated"],
        )
        await store.save(skill)

        # Record 6 usages, 0 outcomes -> success_rate stays 0.0
        for i in range(6):
            await eff_service.record_usage(
                "used-but-unrated", SkillScope.PROJECT, "proj-1", 0.9, session_id=f"s{i}",
            )

        llm = MockLLMProvider(latency_ms=0)
        lifecycle = SkillLifecycleService(
            generator=SkillGeneratorService(llm, skill_service),
            validator=SkillValidator(),
            evaluator=SkillEvaluationService(llm),
            skill_service=skill_service,
        )

        retired = await lifecycle.retire_underperforming(
            SkillScope.PROJECT, "proj-1", min_success_rate=0.3, min_usage_count=5,
        )
        assert retired == []
        assert await store.get("used-but-unrated", SkillScope.PROJECT, "proj-1") is not None

    @pytest.mark.asyncio
    async def test_candidate_prompt_has_triggers_and_fallback_derives_triggers(self):
        assert '"triggers"' in CANDIDATE_METADATA_SYSTEM_PROMPT

        store = InMemorySkillStore()
        skill_service = SkillService(store)
        llm = MockLLMProvider(latency_ms=0)
        # Candidate & content intentionally omit triggers
        llm.set_responses([
            json.dumps([
                {
                    "name": "format-sql-queries",
                    "description": "Format SQL queries cleanly",
                    "when_to_use": "When formatting SQL",
                    "category": "coding",
                }
            ]),
            json.dumps({
                "instructions": (
                    "# Format SQL\n\n"
                    "1. Parse the SQL query text cleanly\n"
                    "2. Uppercase all SQL keywords consistently\n"
                    "3. Indent nested clauses for readability"
                ),
                "scripts": {},
                "references": {},
            }),
        ])
        generator = SkillGeneratorService(
            llm, skill_service, config=SkillGenerationConfig(min_session_events=1),
        )
        skills = await generator.generate_from_session(
            [Event(type=EventType.USER, content="Format this SQL")],
            project_id="proj-1",
        )
        assert len(skills) == 1
        assert skills[0].triggers == ["format sql queries"]

    @pytest.mark.asyncio
    async def test_skill_execution_stats_update_user_and_project_scopes(self):
        store = InMemorySkillStore()
        user_skill = Skill(
            name="calc-sum",
            description="User-scoped calculator",
            scope=SkillScope.USER,
            scope_id="user-42",
            content="# calc",
            structured_content=SkillContent(
                instructions="calc",
                scripts={"run.py": "result = a + b"},
            ),
        )
        await store.save(user_skill)

        skill_svc = SkillService(store=store)
        exec_svc = SkillExecutionService(
            skill_service=skill_svc,
            config=ExecutableRuntimeConfig(enabled=True, isolation="inprocess"),
        )

        res = await exec_svc.execute(
            "calc-sum", args={"a": 3, "b": 4}, user_id="user-42",
        )
        assert res.status == "success"
        assert res.return_value == 7

        saved = await store.get("calc-sum", SkillScope.USER, "user-42")
        assert saved is not None
        stats = (saved.effectiveness or {}).get("execution_stats", {})
        assert stats.get("total_executions") == 1
        assert stats.get("successful_executions") == 1

    @pytest.mark.asyncio
    async def test_skill_execution_concurrent_inprocess_stdio_isolation(self):
        store = InMemorySkillStore()
        for idx in (1, 2):
            await store.save(Skill(
                name=f"echo-{idx}",
                description=f"Echo {idx}",
                scope=SkillScope.BASE,
                scope_id="system",
                content="# echo",
                structured_content=SkillContent(
                    instructions="echo",
                    scripts={
                        "main.py": (
                            "import time\n"
                            f"for i in range(5):\n"
                            f"    print('worker-{idx}-line-' + str(i))\n"
                            f"    time.sleep(0.01)\n"
                            f"result = {idx}\n"
                        )
                    },
                ),
            ))

        exec_svc = SkillExecutionService(
            skill_service=SkillService(store=store),
            config=ExecutableRuntimeConfig(enabled=True, isolation="inprocess"),
        )

        r1, r2 = await asyncio.gather(
            exec_svc.execute("echo-1"),
            exec_svc.execute("echo-2"),
        )
        assert r1.status == "success" and r2.status == "success"
        assert "worker-1-line-0" in r1.stdout
        assert "worker-2" not in r1.stdout
        assert "worker-2-line-0" in r2.stdout
        assert "worker-1" not in r2.stdout

    @pytest.mark.asyncio
    async def test_skill_matcher_scoring_empty_query_and_scoped_lru_cache(self):
        matcher = SkillMatcher(max_cache_size=2)

        unrelated = SkillMetadata(
            name="unrelated-companion",
            description="Unrelated skill",
            scope=SkillScope.BASE,
            scope_id="system",
            triggers=["deploy kubernetes"],
        )
        rel = SkillRelationship(
            source="unrelated-companion",
            target="active-skill",
            relation_type=SkillRelationType.COMPOSE_WITH,
        )
        # Unrelated query MUST NOT match purely because of relationship boost
        matches = await matcher.match(
            query="write a poem about cats",
            available_skills=[unrelated],
            threshold=0.5,
            active_skill_names=["active-skill"],
            relationships=[rel],
        )
        assert matches == []

        # Empty query / empty trigger must not raise ZeroDivisionError
        empty_trig = SkillMetadata(
            name="empty-trig",
            description="Empty trigger",
            scope=SkillScope.BASE,
            scope_id="system",
            triggers=["", "   "],
        )
        assert await matcher.match("", [empty_trig], threshold=0.0) == []
        assert await matcher.match("hello", [empty_trig], threshold=0.0) == []

        # Top-level Skill.evaluation=0.0 (POOR) must rank BELOW eval=0.5
        poor_skill = Skill(
            name="poor-skill",
            description="Poor quality",
            scope=SkillScope.BASE,
            scope_id="system",
            content="# poor",
            triggers=["deploy"],
            evaluation=SkillEvaluation(
                safety=EvaluationLevel.POOR,
                safety_reason="poor",
                completeness=EvaluationLevel.POOR,
                completeness_reason="poor",
                executability=EvaluationLevel.POOR,
                executability_reason="poor",
                maintainability=EvaluationLevel.POOR,
                maintainability_reason="poor",
                cost_awareness=EvaluationLevel.POOR,
                cost_awareness_reason="poor",
                evaluated_at="2026-01-01T00:00:00Z",
                overall_score=0.0,
            ),
        )
        mid_skill = Skill(
            name="mid-skill",
            description="Mid quality",
            scope=SkillScope.BASE,
            scope_id="system",
            content="# mid",
            triggers=["deploy"],
            evaluation=SkillEvaluation(
                safety=EvaluationLevel.AVERAGE,
                safety_reason="average",
                completeness=EvaluationLevel.AVERAGE,
                completeness_reason="average",
                executability=EvaluationLevel.AVERAGE,
                executability_reason="average",
                maintainability=EvaluationLevel.AVERAGE,
                maintainability_reason="average",
                cost_awareness=EvaluationLevel.AVERAGE,
                cost_awareness_reason="average",
                evaluated_at="2026-01-01T00:00:00Z",
                overall_score=0.5,
            ),
        )
        ranked = await matcher.match("deploy", [poor_skill, mid_skill], threshold=0.0)
        assert [m.skill.name for m in ranked] == ["mid-skill", "poor-skill"]
        assert ranked[0].confidence > ranked[1].confidence

        # Scoped & bounded embedding cache: same skill name in different scopes
        # must not collide in _embedding_cache
        class CountingEmbedder:
            def __init__(self):
                self.calls = 0

            async def embed(self, text: str) -> List[float]:
                self.calls += 1
                if "tenant-a" in text:
                    return [1.0, 0.0]
                if "tenant-b" in text:
                    return [0.0, 1.0]
                return [1.0, 0.0]

        embedder = CountingEmbedder()
        sem_matcher = SkillMatcher(embedding_provider=embedder, max_cache_size=2)
        s_a = SkillMetadata(
            name="shared-name",
            description="tenant-a workflow",
            scope=SkillScope.USER,
            scope_id="user-a",
            triggers=[],
        )
        s_b = SkillMetadata(
            name="shared-name",
            description="tenant-b workflow",
            scope=SkillScope.USER,
            scope_id="user-b",
            triggers=[],
        )
        s_c = SkillMetadata(
            name="third-skill",
            description="tenant-c workflow",
            scope=SkillScope.USER,
            scope_id="user-c",
            triggers=[],
        )
        res_a = await sem_matcher.match("query", [s_a], threshold=0.1)
        res_b = await sem_matcher.match("query", [s_b], threshold=0.1)
        assert len(res_a) == 1
        assert len(res_b) == 0  # orthogonal vector, NOT polluted by s_a cache
        await sem_matcher.match("query", [s_c], threshold=0.1)
        assert len(sem_matcher._embedding_cache) <= 2


# =============================================================================
# Step 2: Extraction & Consolidation Fixes
# =============================================================================


class TestExtractionAndConsolidationFixes:
    @pytest.mark.asyncio
    async def test_llm_extractor_typed_extract_concurrent_no_prompt_mutation(self):
        seen_prompts: List[str] = []

        async def slow_llm(prompt: str) -> str:
            seen_prompts.append(prompt)
            await asyncio.sleep(0.01)
            return "[]"

        extractor = LLMExtractor(llm_func=slow_llm, use_typed_prompts=True)
        original = extractor._system_prompt
        cfg = ExtractionConfig(
            extract_semantic=True,
            extract_episodic=True,
            extract_preference=False,
        )
        await asyncio.gather(
            extractor.extract("User lives in Berlin", "Noted.", config=cfg),
            extractor.extract("User visited Paris last week", "Sounds fun.", config=cfg),
        )
        assert extractor._system_prompt == original
        assert len(seen_prompts) == 4

    def test_llm_extractor_merge_passes_keeps_distinct_unaligned_candidates(self):
        extractor = LLMExtractor(llm_func=AsyncMock(return_value="[]"))
        cfg = ExtractionConfig(enable_alignment=True, extraction_passes=2)

        c1 = ExtractionCandidate(
            content="User prefers Python",
            memory_type=MemoryType.PREFERENCE,
            confidence=0.9,
            source_text="I prefer Python",
            source_span=None,
        )
        c2 = ExtractionCandidate(
            content="User works at Acme Corp",
            memory_type=MemoryType.SEMANTIC,
            confidence=0.85,
            source_text="I work at Acme Corp",
            source_span=None,
        )
        c2_dup = ExtractionCandidate(
            content="user works at acme corp",
            memory_type=MemoryType.SEMANTIC,
            confidence=0.8,
            source_text="I work at Acme Corp",
            source_span=None,
        )

        merged = extractor._merge_passes([[c1], [c2, c2_dup]], cfg)
        contents = {c.content.lower() for c in merged}
        assert contents == {"user prefers python", "user works at acme corp"}

    @pytest.mark.asyncio
    async def test_entropy_gate_scope_isolation_and_zero_cache_size(self):
        class FixedEmbedder:
            async def embed_single(self, text: str) -> List[float]:
                return [1.0, 0.0, 0.0]

        cfg = EntropyGateConfig.model_construct(
            enabled=True,
            min_chars=5,
            similarity_threshold=0.9,
            recent_window_size=5,
            embedding_cache_size=0,  # must not raise IndexError
        )
        gate = EntropyGate(cfg, embedding_provider=FixedEmbedder())

        r_a1 = await gate.evaluate("Hello world", "How are you?", scope_id="user_a:s1")
        r_a2 = await gate.evaluate("Hello world", "How are you?", scope_id="user_a:s1")
        r_b1 = await gate.evaluate("Hello world", "How are you?", scope_id="user_b:s1")

        assert r_a1.should_extract is True
        assert r_a2.should_extract is False
        assert r_b1.should_extract is True  # isolated from user_a!

    def test_pattern_extractor_does_not_mutate_default_patterns(self):
        before = len(DEFAULT_PATTERNS["preferences"])
        ext = PatternExtractor()
        ext.add_pattern(
            r"i adore (\w+)",
            MemoryType.PREFERENCE,
            category="preferences",
        )
        assert len(DEFAULT_PATTERNS["preferences"]) == before

    @pytest.mark.asyncio
    async def test_integration_pipeline_applies_preference_evolution(self):
        store = InMemoryMemoryStore()
        old_mem = MemoryFactory.semantic_memory(
            user_id="u1",
            content="User prefers light mode",
        )
        old_mem.importance = 0.8
        await store.add(old_mem)

        llm = MockLLMProvider(latency_ms=0)
        # 1. summarize, 2. detect_preference_change ("Yes"), 3. integrate merge
        llm.set_responses([
            "User now prefers dark mode instead of light mode",
            "Yes",
            "User prefers dark mode",
        ])

        pref_svc = PreferenceEvolutionService(llm=llm, memory_store=store)
        pipeline = MemoryIntegrationPipeline(
            llm=llm,
            memory_store=store,
            config=IntegrationConfig(
                skip_detect_for_high_confidence=True,
                similarity_threshold=0.2,
            ),
            preference_evolution_service=pref_svc,
        )

        candidate = ExtractionCandidate(
            content="I switched to dark mode",
            memory_type=MemoryType.PREFERENCE,
            confidence=0.95,
            source_text="I switched to dark mode",
        )
        results = await pipeline.process([candidate], user_id="u1", query="theme")
        assert len(results) == 1
        assert results[0].preference_changed is True
        new_mem = results[0].memory_item
        assert new_mem is not None
        assert new_mem.memory_id != old_mem.memory_id
        assert new_mem.content == "User prefers dark mode"
        assert len(new_mem.metadata.get("preference_changes", [])) == 1

        # Old memory kept its original content and was superseded
        persisted_old = await store.get(old_mem.memory_id)
        assert persisted_old is not None
        assert persisted_old.content == "User prefers light mode"
        assert persisted_old.superseded_by == new_mem.memory_id
        assert persisted_old.importance < 0.8

        # Preference history query works end-to-end
        history = await pref_svc.get_preference_history("u1")
        assert len(history) == 1
        assert history[0].old_content == "User prefers light mode"

    @pytest.mark.asyncio
    async def test_conflict_detection_word_boundaries_and_prefer_new_policy(self):
        cfg = ConsolidationQualityConfig(
            enabled=True,
            semantic_merge_threshold=0.3,
            keyword_overlap_threshold=0.2,
            contradiction_check_enabled=True,
            contradiction_policy="prefer_new",
        )
        consolidator = ConflictAwareConsolidator(cfg)

        m_dislike_1 = MemoryItem(
            memory_id="m1", user_id="u1", content="User dislikes coffee",
            type=MemoryType.PREFERENCE, confidence_score=0.9,
        )
        m_dislike_2 = MemoryItem(
            memory_id="m2", user_id="u1", content="User dislikes coffee",
            type=MemoryType.PREFERENCE, confidence_score=0.8,
        )
        assert consolidator._heuristic_conflict_check(m_dislike_1, m_dislike_2) is False
        assert consolidator._items_conflict(m_dislike_1, m_dislike_2) is False

        m_doesnt_1 = MemoryItem(
            memory_id="m3", user_id="u1", content="User doesn't like spicy food",
            type=MemoryType.PREFERENCE, confidence_score=0.9,
        )
        m_doesnt_2 = MemoryItem(
            memory_id="m4", user_id="u1", content="User doesn't like spicy food",
            type=MemoryType.PREFERENCE, confidence_score=0.8,
        )
        assert consolidator._heuristic_conflict_check(m_doesnt_1, m_doesnt_2) is False

        # Genuine contradiction: prefer_new MUST keep new item content even if
        # existing item had higher confidence score (cosine ~0.86 is in the
        # conflict band: >= semantic_merge_threshold and < exact_duplicate_threshold)
        existing_high = MemoryItem(
            memory_id="old1", user_id="u1", content="User always drinks coffee",
            type=MemoryType.PREFERENCE, confidence_score=0.95,
            embedding=[1.0, 0.0, 0.0],
        )
        new_low = MemoryItem(
            memory_id="new1", user_id="u1", content="User never drinks coffee",
            type=MemoryType.PREFERENCE, confidence_score=0.6,
            embedding=[0.86, 0.51, 0.0],
        )
        assert consolidator._heuristic_conflict_check(new_low, existing_high) is True
        decisions = await consolidator.decide_actions([new_low], [existing_high])
        assert decisions[0].action == ConsolidationAction.CONFLICT

        consolidated = await consolidator.consolidate([new_low], [existing_high])
        assert len(consolidated) == 1
        assert consolidated[0].content == "User never drinks coffee"
        assert consolidated[0].memory_id == "new1"


# =============================================================================
# Step 3: Retrieval, Graph, Expertise & Compaction Fixes
# =============================================================================


class TestRetrievalGraphExpertiseCompactionFixes:
    @pytest.mark.asyncio
    async def test_graph_service_ingest_fetches_nodes_via_store_search_for_entity_linking(self):
        from ctxforge.config.base import EngineConfig
        from ctxforge.engine.services.graph_service import GraphService
        from ctxforge.graph.stores.memory import InMemoryGraphStore
        from ctxforge.protocols.graph import GraphNode

        graph_store = InMemoryGraphStore()
        await graph_store.upsert_nodes(
            "u1",
            [
                GraphNode(node_id="n1", scope_id="u1", name="Alice", name_embedding=[1.0, 0.0]),
                GraphNode(node_id="n2", scope_id="u1", name="Alice Smith", name_embedding=[0.99, 0.01]),
            ],
        )

        extractor = MagicMock()
        extractor.extract = AsyncMock(return_value=([], []))
        entity_linker = MagicMock()
        entity_linker.link_entities = AsyncMock(return_value=[])

        cfg = EngineConfig.model_validate({
            "graph": {
                "enabled": True,
                "entity_linking": {"enabled": True, "run_on_ingest": True},
            }
        })
        svc = GraphService(
            config=cfg,
            graph_store=graph_store,
            graph_extractor=extractor,
            graph_ontology=MagicMock(),
            entity_linker=entity_linker,
        )
        session = Session(session_id="s1", user_id="u1")
        await svc.ingest_turn(session=session, user_input="hi", assistant_response="hello")

        entity_linker.link_entities.assert_awaited_once()
        passed_nodes = entity_linker.link_entities.call_args.kwargs["nodes"]
        assert len(passed_nodes) == 2

    @pytest.mark.asyncio
    async def test_expertise_retriever_preserves_rerank_order_include_inactive_and_hybrid_sections(self):
        exp_store = InMemoryExpertiseStore()

        class FakeVectorStore:
            def __init__(self):
                self.records: dict = {}

            async def upsert(self, records, namespace=None):
                for rec in records:
                    self.records[(namespace, rec.id)] = rec
                return len(records)

            async def query(self, embedding, top_k=10, namespace=None, filters=None, include_metadata=True):
                out = []
                for (ns, _), rec in self.records.items():
                    if ns != namespace:
                        continue
                    meta = rec.metadata or {}
                    ok = True
                    for f in (filters or []):
                        if f.operator == "eq" and meta.get(f.field) != f.value:
                            ok = False
                            break
                        if f.operator == "in" and meta.get(f.field) not in f.value:
                            ok = False
                            break
                    if ok:
                        out.append(VectorQueryResult(id=rec.id, score=0.9, metadata=meta))
                return out[:top_k]

        vec_store = FakeVectorStore()

        class DummyEmbedder:
            async def embed_single(self, text: str) -> List[float]:
                return [1.0, 0.0]

            async def embed(self, texts: List[str]):
                resp = MagicMock()
                resp.embeddings = [[1.0, 0.0] for _ in texts]
                return resp

        exp = Expertise(expertise_id="exp-1", name="Test")
        i1 = ExpertiseItem(
            item_id="strat-00001", section=ExpertiseSection.STRATEGIES,
            content="Validate SQL query inputs", is_active=True,
        )
        i2 = ExpertiseItem(
            item_id="avoid-00001", section=ExpertiseSection.COMMON_MISTAKES,
            content="Avoid SQL injection via string concat", is_active=True,
        )
        i3 = ExpertiseItem(
            item_id="strat-00002", section=ExpertiseSection.STRATEGIES,
            content="Archived SQL strategy", is_active=False,
        )
        exp.items.extend([i1, i2, i3])
        await exp_store.save(exp)

        indexer = ExpertiseIndexer(
            vector_store=vec_store,
            embedding_provider=DummyEmbedder(),
        )
        await indexer.index_all(exp)
        # Also index inactive item directly to test include_inactive=True
        await indexer.index_item(i3, "exp-1")

        # 1. include_inactive=True must return inactive item
        raw_active = await indexer.search_raw("SQL", "exp-1", limit=10, include_inactive=False)
        raw_all = await indexer.search_raw("SQL", "exp-1", limit=10, include_inactive=True)
        assert "strat-00002" not in {r.id for r in raw_active}
        assert "strat-00002" in {r.id for r in raw_all}

        # 2. Reranker order must be preserved even if item scores aren't descending
        class ReverseReranker:
            name = "reverse"

            async def rerank(self, query, results, top_k=None):
                return list(reversed(results))

        retriever = ExpertiseRetriever(
            indexer=indexer,
            expertise_store=exp_store,
            reranker=ReverseReranker(),
        )
        # Stub search_raw with distinct scores so normal sort != reversed order
        indexer.search_raw = AsyncMock(return_value=[
            VectorQueryResult(id="strat-00001", score=0.95, metadata={"is_active": True}),
            VectorQueryResult(id="avoid-00001", score=0.50, metadata={"is_active": True}),
        ])
        reranked = await retriever.retrieve_detailed(
            query="SQL",
            expertise_id="exp-1",
            config=ExpertiseRetrievalConfig(limit=2, rerank=True, boost_high_performing=False),
        )
        assert [r.item.item_id for r in reranked] == ["avoid-00001", "strat-00001"]

        # 3. HybridExpertiseRetriever enforces sections filter on keyword results too
        indexer.search_raw = AsyncMock(return_value=[])
        hybrid = HybridExpertiseRetriever(indexer=indexer, expertise_store=exp_store)
        filtered = await hybrid.retrieve(
            query="SQL",
            expertise_id="exp-1",
            limit=10,
            sections=[ExpertiseSection.STRATEGIES],
        )
        assert all(item.section == ExpertiseSection.STRATEGIES for item in filtered)
        assert "avoid-00001" not in {item.item_id for item in filtered}

    def test_curator_and_reflector_edge_cases(self):
        # 1. RuleBasedCurator._extract_item_id matches 5-char prefixes like strat-00001
        rb = RuleBasedCurator()
        assert rb._extract_item_id("Remove [strat-00001] because outdated") == "strat-00001"
        assert rb._extract_item_id("Delete avoid-00042") == "avoid-00042"
        assert rb._extract_item_id("Drop code-00009") == "code-00009"

        # 2. LLMCurator guards null JSON fields, non-dict root, and soft-deleted items
        exp = Expertise(expertise_id="e1", name="Test")
        exp.items.extend([
            ExpertiseItem(
                item_id="strat-00001", section=ExpertiseSection.STRATEGIES,
                content="Active item", is_active=True,
            ),
            ExpertiseItem(
                item_id="strat-00002", section=ExpertiseSection.STRATEGIES,
                content="Soft-deleted item", is_active=False,
            ),
        ])
        curator = ExpertiseCurator(llm_func=AsyncMock(return_value="{}"))

        assert curator._parse_response("[1, 2, 3]", exp).operations == []
        malformed_ops = json.dumps({
            "reasoning": None,
            "operations": [
                {"type": None, "item_ids": None},
                {"type": "DELETE", "item_id": "strat-00002"},  # inactive -> ignored
                {"type": "DELETE", "item_id": "strat-00001"},  # active -> kept
            ],
        })
        plan = curator._parse_response(malformed_ops, exp)
        assert len(plan.operations) == 1
        assert plan.operations[0].item_ids == ["strat-00001"]

        # 3. LLMReflector guards null/NaN confidence, null tag, non-dict root
        reflector = ExpertiseReflector(llm_func=AsyncMock(return_value="{}"))
        items = [exp.items[0]]
        assert reflector._parse_response("[1, 2]", items).confidence >= 0.0

        weird_json = json.dumps({
            "bullet_tags": [
                {"id": "strat-00001", "tag": None},
                {"id": "strat-00001", "tag": "helpful"},
            ],
            "insights": None,
            "confidence": None,
        })
        res_null = reflector._parse_response(weird_json, items)
        assert res_null.confidence == 0.7
        assert res_null.item_feedback["strat-00001"] == UsageFeedback.HELPFUL

        nan_json = json.dumps({"bullet_tags": [], "confidence": "NaN"})
        res_nan = reflector._parse_response(nan_json, items)
        assert res_nan.confidence == 0.7

    @pytest.mark.asyncio
    async def test_compaction_keep_recent_zero_and_token_threshold_progress(self):
        now = datetime.now(timezone.utc)
        session = Session(session_id="s1", user_id="u1")
        for i in range(4):
            session.add_event(Event(
                event_id=f"e{i}",
                type=EventType.USER,
                content=f"Event {i} " + ("x" * 200),
                timestamp=now + timedelta(seconds=i),
            ))
        view = CompactionView.from_session(session)

        # keep_recent=0 must remove all non-system events (not return all via [-0:])
        cfg_zero = CompactionConfig(keep_recent=0, token_threshold=10000)
        sw_res = await SlidingWindowCondenser().condense(view, cfg_zero)
        assert len(sw_res.view.to_context_events()) == 0

        sum_res = await SummarizingCondenser().condense(view, cfg_zero)
        assert len(sum_res.view.to_context_events()) == 0
        assert sum_res.summary_generated is True

        # StructuredSummarizingCondenser with keep_last=0 must not slice events[-0:]
        struct = StructuredSummarizingCondenser(keep_first=1, keep_last=0)
        struct_res = await struct.condense(view)
        assert struct_res.summary_generated is True
        assert [e.event_id for e in struct_res.view.to_context_events()] == ["e0"]

        # Token threshold exceeded even when len(events) <= keep_recent must make progress
        cfg_tok = CompactionConfig(keep_recent=10, token_threshold=80)
        for condenser in (
            SlidingWindowCondenser(),
            SummarizingCondenser(),
            ImportanceCondenser(),
        ):
            assert condenser.should_condense(view, cfg_tok) is True
            res = await condenser.condense(view, cfg_tok)
            assert len(res.view.to_context_events()) < len(view.events)


# =============================================================================
# Step 4: Middleware Phase & Multi-Tenant Wiring Fixes
# =============================================================================


class TestMiddlewarePhaseAndMultiTenantFixes:
    @pytest.mark.asyncio
    async def test_query_rewriter_runs_on_prepare_session_loaded_with_processed_input(self):
        llm = MagicMock()
        llm.generate = AsyncMock(return_value=LLMResponse(
            content=(
                "<rewrite_response>"
                "<rewritten_query>Tell me about John's [REDACTED] account</rewritten_query>"
                "<reason>pronoun</reason>"
                "<confidence>0.9</confidence>"
                "<resolved_entities>John</resolved_entities>"
                "</rewrite_response>"
            ),
            model="test",
        ))
        rewriter_svc = QueryRewriterService(llm, QueryRewriteConfig(enabled=True))
        mw = QueryRewriterMiddleware(rewriter_service=rewriter_svc)

        async def passthrough(ctx: MiddlewareContext) -> MiddlewareContext:
            return ctx

        ctx = MiddlewareContext(
            user_input="Tell me about his 123-45-6789 account",
            user_id="u1",
            session_id="s1",
        )
        # Upstream PII filter already redacted processed_input
        ctx.processed_input = "Tell me about his [REDACTED] account"

        # Phase 1: prepare_input (no session yet)
        ctx.phase = "prepare_input"
        await mw.process(ctx, passthrough)

        # Phase 2: prepare_session_loaded (session attached)
        session = Session(session_id="s1", user_id="u1")
        session.add_event(Event(type=EventType.USER, content="My friend John opened an account"))
        ctx.session = session
        ctx.phase = "prepare_session_loaded"
        await mw.process(ctx, passthrough)

        assert ctx.get_metadata("query_rewriter.was_rewritten") is True
        assert "[REDACTED]" in ctx.processed_input
        assert "123-45-6789" not in ctx.processed_input

        # Calling prepare_session_loaded again must not double-rewrite
        calls_before = llm.generate.await_count
        await mw.process(ctx, passthrough)
        assert llm.generate.await_count == calls_before

    @pytest.mark.asyncio
    async def test_session_observation_runs_once_on_record_persisted_and_accepts_flag(self):
        llm = AsyncMock()
        resp = MagicMock()
        resp.content = json.dumps([
            {"type": "decision", "summary": "Adopt PostgreSQL", "confidence": 0.9},
        ])
        llm.chat = AsyncMock(return_value=resp)

        store = InMemoryScopedMemoryStore()
        scoped_svc = ScopedMemoryService(store)
        mw = SessionObservationMiddleware(
            observation_extractor=ObservationExtractor(llm),
            scoped_memory_service=scoped_svc,
            project_id="default-proj",
        )

        async def passthrough(ctx: MiddlewareContext) -> MiddlewareContext:
            return ctx

        session = Session(session_id="s1", user_id="u1")
        session.add_event(Event(type=EventType.USER, content="Let's use Postgres"))
        ctx = MiddlewareContext(
            user_input="bye",
            agent_response="done",
            session=session,
            user_id="u1",
            session_id="s1",
            metadata={"project_id": "tenant-proj"},
        )
        ctx.add_flag("session_complete")

        for phase in ("record_input_output", "record_pre_persist", "record_persisted"):
            ctx.phase = phase
            await mw.process(ctx, passthrough)

        assert llm.chat.await_count == 1
        assert ctx.get_metadata("observations_saved") == 1
        from ctxforge.core.scoped_memory import ScopedMemoryQuery

        saved = await store.query(ScopedMemoryQuery(
            project_id="tenant-proj", include_global=False, include_session=False,
        ))
        assert len(saved) == 1

    @pytest.mark.asyncio
    async def test_skills_and_scoped_memory_multi_phase_and_multi_tenant(self):
        skill_store = InMemorySkillStore()
        skill_svc = SkillService(skill_store)
        await skill_svc.register_skill(Skill(
            name="alice-skill",
            description="Only for Alice",
            scope=SkillScope.USER,
            scope_id="alice",
            content="# Alice Skill",
            triggers=["rewritten trigger"],
        ))
        await skill_svc.register_skill(Skill(
            name="proj-x-skill",
            description="Only for Project X",
            scope=SkillScope.PROJECT,
            scope_id="proj-x",
            content="# Proj X",
            triggers=["project x"],
        ))

        from ctxforge.core.scoped_memory import MemoryCategory

        mem_store = InMemoryScopedMemoryStore()
        mem_svc = ScopedMemoryService(mem_store)
        await mem_svc.save_project(
            project_id="proj-x",
            key="stack",
            content="Use Rust",
            category=MemoryCategory.ARCHITECTURE,
        )

        # Factory-wired (user_id=None, project_id=None)
        skills_mw = SkillsMiddleware(skill_service=skill_svc)
        req_mw = SkillRequestMiddleware(skill_service=skill_svc)
        mem_mw = ScopedMemoryMiddleware(memory_service=mem_svc)

        async def passthrough(ctx: MiddlewareContext) -> MiddlewareContext:
            return ctx

        ctx = MiddlewareContext(
            user_input="ambiguous raw query",
            user_id="alice",
            session_id="s1",
            metadata={"project_id": "proj-x"},
        )
        ctx.processed_input = "please run rewritten trigger now"

        # Simulate all 5 ContextEngine prepare_* phases
        for phase in (
            "prepare_input",
            "prepare_session_loaded",
            "prepare_retrieval",
            "prepare_assembly",
            "prepare_done",
        ):
            ctx.phase = phase
            await skills_mw.process(ctx, passthrough)
            await req_mw.process(ctx, passthrough)
            await mem_mw.process(ctx, passthrough)

        # Each section injected EXACTLY ONCE (not 5x)
        section_names = [s.name for s in ctx.context_sections]
        assert section_names.count("skills_index") == 1
        assert section_names.count("activated_skills") == 1
        assert section_names.count("scoped_memories") == 1

        # Multi-tenant skills and project memories resolved from context
        index_sec = next(s for s in ctx.context_sections if s.name == "skills_index")
        assert "alice-skill" in index_sec.content
        assert "proj-x-skill" in index_sec.content
        mem_sec = next(s for s in ctx.context_sections if s.name == "scoped_memories")
        assert "Use Rust" in mem_sec.content

    @pytest.mark.asyncio
    async def test_skill_generation_and_effectiveness_run_once_on_record_phases(self):
        skill_store = InMemorySkillStore()
        await skill_store.save(Skill(
            name="my-skill",
            description="My skill",
            scope=SkillScope.BASE,
            scope_id="system",
            content="# content",
            triggers=["my"],
        ))
        eff_svc = SkillEffectivenessService(skill_store)
        eff_mw = SkillEffectivenessMiddleware(effectiveness_service=eff_svc)

        gen_svc = MagicMock()
        gen_svc.generate_from_session = AsyncMock(return_value=[])
        gen_mw = SkillGenerationMiddleware(
            generator_service=gen_svc,
            config=SkillGenerationConfig(
                auto_generate_from_sessions=True,
                min_session_events=1,
            ),
        )

        async def passthrough(ctx: MiddlewareContext) -> MiddlewareContext:
            return ctx

        session = Session(session_id="s1", user_id="u1")
        session.add_event(Event(type=EventType.USER, content="hi"))
        ctx = MiddlewareContext(
            user_input="hi",
            agent_response="hello",
            session=session,
            user_id="u1",
            session_id="s1",
            metadata={"session_complete": True, "project_id": "proj-9"},
        )
        ctx.add_flag("skills_auto_activated")
        ctx.record_modification("skills", {"activated_skills": ["my-skill"]})

        for phase in ("record_input_output", "record_pre_persist", "record_persisted"):
            ctx.phase = phase
            await eff_mw.process(ctx, passthrough)
            await gen_mw.process(ctx, passthrough)

        eff = await eff_svc.get_effectiveness("my-skill", SkillScope.BASE, "system")
        assert eff["usage_count"] == 1
        assert eff["success_count"] == 1
        gen_svc.generate_from_session.assert_awaited_once()
        assert gen_svc.generate_from_session.call_args.args[1] == "proj-9"

    @pytest.mark.asyncio
    async def test_rate_limit_middleware_consumes_once_across_multi_phase_context(self):
        limiter = TokenBucketLimiter(rate=0.001, capacity=2, initial_tokens=2)
        mw = RateLimitMiddleware(limiter=limiter, stop_on_limit=True)

        async def passthrough(ctx: MiddlewareContext) -> MiddlewareContext:
            return ctx

        # First request: 5 prepare phases on the same context -> consumes ONLY 1 token
        ctx1 = MiddlewareContext(user_input="first", user_id="u1")
        for phase in (
            "prepare_input",
            "prepare_session_loaded",
            "prepare_retrieval",
            "prepare_assembly",
            "prepare_done",
        ):
            ctx1.phase = phase
            await mw.process(ctx1, passthrough)

        # Second request: consumes 2nd token cleanly (would have failed if ctx1 burned 5!)
        ctx2 = MiddlewareContext(user_input="second", user_id="u1", phase="prepare_input")
        await mw.process(ctx2, passthrough)
        assert not ctx2.has_flag("rate_limited")
