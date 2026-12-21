"""Tests for AgentIdentity and all 7 domain facades on CtxForge."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, List, Optional

import pytest

from ctxforge import (
    AgentIdentity,
    AgentPermission,
    AgentRole,
    CtxForge,
    DelegatedTask,
)
from ctxforge.config import EngineConfig
from ctxforge.core.events import EventType
from ctxforge.core.expertise import ExpertiseSection
from ctxforge.core.memory import MemoryType
from ctxforge.core.skill import Skill, SkillScope
from ctxforge.engine.factory import EngineFactory
from ctxforge.engine.services.expertise_snapshot_service import (
    ExpertiseSnapshotService,
    InMemorySnapshotStore,
)
from ctxforge.engine.services.scoped_memory_service import ScopedMemoryService
from ctxforge.engine.services.skill_evaluation_service import SkillEvaluationService
from ctxforge.engine.services.skill_execution_service import (
    ExecutableRuntimeConfig,
    SkillExecutionService,
)
from ctxforge.engine.services.skill_service import SkillService
from ctxforge.graph.stores.memory import InMemoryGraphStore
from ctxforge.protocols.graph import GraphEdge, GraphEpisode, GraphNode
from ctxforge.protocols.llm import ChatMessage, LLMResponse
from ctxforge.storage.memory.expertise import InMemoryExpertiseStore
from ctxforge.storage.memory.memory import InMemoryMemoryStore
from ctxforge.storage.memory.scoped_memory import InMemoryScopedMemoryStore
from ctxforge.storage.memory.session import InMemorySessionStore
from ctxforge.storage.memory.skill import InMemorySkillStore


class _FakeEvalLLM:
    """Minimal offline LLM returning a valid 5-dimension skill evaluation JSON."""

    @property
    def name(self) -> str:
        return "fake-eval"

    @property
    def default_model(self) -> str:
        return "fake-eval-model"

    def _payload(self) -> str:
        return json.dumps(
            {
                "safety": "good",
                "safety_reason": "No unsafe operations",
                "completeness": "good",
                "completeness_reason": "Clear steps",
                "executability": "good",
                "executability_reason": "Deterministic instructions",
                "maintainability": "good",
                "maintainability_reason": "Well-structured",
                "cost_awareness": "good",
                "cost_awareness_reason": "Concise",
            }
        )

    async def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=self._payload(), model=self.default_model)

    async def chat(self, messages: List[ChatMessage], **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=self._payload(), model=self.default_model)

    async def stream(self, messages: List[ChatMessage], **kwargs: Any) -> AsyncIterator[str]:
        yield self._payload()

    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        return len(text.split())

    def count_message_tokens(self, messages: List[ChatMessage], model: Optional[str] = None) -> int:
        return sum(len(m.content.split()) for m in messages)


def _make_full_engine(
    *,
    enable_script_exec: bool = False,
    skill_lifecycle_service: Any = None,
) -> CtxForge:
    """Create a rich in-memory CtxForge with all domain services wired."""
    session_store = InMemorySessionStore()
    memory_store = InMemoryMemoryStore()
    expertise_store = InMemoryExpertiseStore()
    skill_store = InMemorySkillStore()
    scoped_store = InMemoryScopedMemoryStore()
    graph_store = InMemoryGraphStore()

    skill_service = SkillService(store=skill_store)
    scoped_memory_service = ScopedMemoryService(store=scoped_store)
    snapshot_service = ExpertiseSnapshotService(store=InMemorySnapshotStore())
    skill_eval_service = SkillEvaluationService(llm_provider=_FakeEvalLLM())
    skill_exec_service = SkillExecutionService(
        skill_service=skill_service,
        config=ExecutableRuntimeConfig(enabled=enable_script_exec),
    )

    config = EngineConfig()
    config.consolidation.max_age_days = 7
    config.consolidation.decay_factor = 0.5
    config.consolidation.min_importance = 0.2

    return CtxForge(
        config=config,
        session_store=session_store,
        memory_store=memory_store,
        expertise_store=expertise_store,
        graph_store=graph_store,
        skill_service=skill_service,
        scoped_memory_service=scoped_memory_service,
        snapshot_service=snapshot_service,
        skill_evaluation_service=skill_eval_service,
        skill_execution_service=skill_exec_service,
        skill_lifecycle_service=skill_lifecycle_service,
    )


# =============================================================================
# 1. AgentIdentity
# =============================================================================


class TestAgentIdentity:
    def test_role_default_permissions(self):
        reader = AgentIdentity(user_id="u1", agent_id="reader-1", role=AgentRole.READER)
        worker = AgentIdentity(user_id="u1", agent_id="worker-1", role=AgentRole.WORKER)
        orch = AgentIdentity(user_id="u1", agent_id="orch-1", role=AgentRole.ORCHESTRATOR)
        evolver = AgentIdentity(user_id="u1", agent_id="evo-1", role=AgentRole.EVOLVER)
        admin = AgentIdentity(user_id="u1", agent_id="admin-1", role=AgentRole.ADMIN)

        assert reader.has_permission(AgentPermission.MEMORY_READ)
        assert not reader.has_permission(AgentPermission.MEMORY_WRITE)

        assert worker.has_permission(AgentPermission.MEMORY_WRITE)
        assert worker.has_permission(AgentPermission.BLACKBOARD_WRITE)
        assert not worker.has_permission(AgentPermission.SESSION_FORK)
        assert not worker.has_permission(AgentPermission.EXPERTISE_ROLLBACK)

        assert orch.has_permission(AgentPermission.SESSION_FORK)
        assert orch.has_permission(AgentPermission.SESSION_MERGE)
        assert not orch.has_permission(AgentPermission.EXPERTISE_EVOLVE)

        assert evolver.has_permission(AgentPermission.EXPERTISE_EVOLVE)
        assert evolver.has_permission(AgentPermission.CONSOLIDATE)
        assert evolver.has_permission(AgentPermission.EXPERTISE_ROLLBACK)
        assert evolver.has_permission(AgentPermission.SKILL_PROMOTE)

        assert admin.effective_permissions == frozenset(AgentPermission)

    def test_denial_overrides_extra_and_role_permissions(self):
        ident = AgentIdentity(
            user_id="u1",
            agent_id="a1",
            role=AgentRole.ADMIN,
            extra_permissions=frozenset({AgentPermission.MEMORY_DELETE}),
            denied_permissions=frozenset({AgentPermission.MEMORY_DELETE}),
        )
        assert not ident.has_permission(AgentPermission.MEMORY_DELETE)
        with pytest.raises(PermissionError, match="memory:delete"):
            ident.require_permission(AgentPermission.MEMORY_DELETE)

    def test_with_child_agent_inherits_tenant_scope_and_denials(self):
        parent = AgentIdentity(
            user_id="u1",
            agent_id="orch-1",
            role=AgentRole.ORCHESTRATOR,
            project_id="proj-x",
            team_id="team-alpha",
            denied_permissions=frozenset({AgentPermission.SKILL_EXECUTE}),
        )
        child = parent.with_child_agent(
            agent_id="worker-sub-1",
            role=AgentRole.WORKER,
            session_id="child-sess-1",
        )
        assert child.user_id == "u1"
        assert child.project_id == "proj-x"
        assert child.team_id == "team-alpha"
        assert child.parent_agent_id == "orch-1"
        assert child.session_id == "child-sess-1"
        assert not child.has_permission(AgentPermission.SKILL_EXECUTE)

        prov = child.to_provenance()
        assert prov["created_by_agent"] == "worker-sub-1"
        assert prov["parent_agent_id"] == "orch-1"
        assert prov["team_id"] == "team-alpha"


# =============================================================================
# 2. MemoryFacade
# =============================================================================


class TestMemoryFacade:
    async def test_remember_search_update_and_tenant_isolation(self):
        engine = _make_full_engine()

        mem = await engine.memory.remember(
            user_id="u1",
            content="User prefers pytest over unittest",
            memory_type=MemoryType.SEMANTIC,
            importance=0.9,
            tags=["testing", "python"],
            agent_id="worker-1",
            session_id="s1",
        )
        assert mem.metadata["created_by_agent"] == "worker-1"
        assert mem.metadata["source_session_id"] == "s1"

        found = await engine.memory.search(user_id="u1", query="pytest", limit=5)
        assert any(m.memory_id == mem.memory_id for m in found)

        # Cross-user update must raise PermissionError
        with pytest.raises(PermissionError):
            await engine.memory.update(
                memory_id=mem.memory_id,
                user_id="u2",
                content="Hijacked content",
            )

        updated = await engine.memory.update(
            memory_id=mem.memory_id,
            user_id="u1",
            content="User strongly prefers pytest with asyncio_mode=auto",
            agent_id="worker-2",
        )
        assert updated is not None
        assert "asyncio_mode=auto" in updated.content
        assert updated.metadata["updated_by_agent"] == "worker-2"

    async def test_supersede_tracks_preference_history_and_decays_old(self):
        engine = _make_full_engine()

        old = await engine.memory.remember(
            user_id="u1",
            content="User prefers dark mode",
            importance=0.8,
            agent_id="agent-a",
        )
        new = await engine.memory.supersede(
            user_id="u1",
            old_memory_id=old.memory_id,
            new_content="User switched to solarized light mode",
            rationale="Explicitly changed preference",
            agent_id="agent-b",
        )

        stored_old = await engine.get_memory(old.memory_id)
        assert stored_old is not None
        assert stored_old.is_active is False
        assert stored_old.superseded_by == new.memory_id
        assert stored_old.importance == pytest.approx(0.4)

        history = await engine.memory.get_preference_history(user_id="u1", topic="mode")
        assert len(history) == 1
        assert history[0]["from"] == "User prefers dark mode"
        assert history[0]["to"] == "User switched to solarized light mode"
        assert history[0]["rationale"] == "Explicitly changed preference"

    async def test_forget_soft_and_hard_with_ownership_check(self):
        engine = _make_full_engine()
        m1 = await engine.memory.remember(user_id="u1", content="Secret token note")
        m2 = await engine.memory.remember(user_id="u1", content="Old draft note")

        with pytest.raises(PermissionError):
            await engine.memory.forget(memory_id=m1.memory_id, user_id="u2")

        assert await engine.memory.forget(memory_id=m1.memory_id, user_id="u1", hard_delete=False)
        still_there = await engine.get_memory(m1.memory_id)
        assert still_there is not None and still_there.is_active is False

        assert await engine.memory.forget(memory_id=m2.memory_id, user_id="u1", hard_delete=True)
        assert await engine.get_memory(m2.memory_id) is None

    async def test_consolidate_fallback_decays_and_prunes(self):
        engine = _make_full_engine()
        old_mem = await engine.memory.remember(
            user_id="u1", content="Stale low-importance note", importance=0.3
        )
        # Backdate created_at beyond max_age_days=7 so decay (0.3 * 0.5 = 0.15 < 0.2) prunes it
        old_mem.created_at = datetime.now(timezone.utc) - timedelta(days=30)
        await engine.update_memory(old_mem)

        fresh_mem = await engine.memory.remember(
            user_id="u1", content="Fresh critical architecture decision", importance=0.95
        )

        report = await engine.memory.consolidate(user_id="u1")
        assert report.decayed == 1
        assert report.pruned == 1

        reloaded_old = await engine.get_memory(old_mem.memory_id)
        reloaded_fresh = await engine.get_memory(fresh_mem.memory_id)
        assert reloaded_old is not None and reloaded_old.is_active is False
        assert reloaded_fresh is not None and reloaded_fresh.is_active is True


# =============================================================================
# 3. SessionFacade
# =============================================================================


class TestSessionFacade:
    async def test_session_health_manage_context_and_timeline(self):
        engine = _make_full_engine()

        for i in range(4):
            await engine.record_turn(
                session_id="sess-1",
                user_id="u1",
                user_input=f"Question number {i} about distributed locks",
                assistant_response=f"Detailed answer number {i} explaining fencing tokens",
            )

        sessions = await engine.sessions.list(user_id="u1", limit=10, offset=0)
        assert len(sessions) == 1
        assert sessions[0].session_id == "sess-1"

        health = await engine.sessions.get_health(
            session_id="sess-1", user_id="u1", current_query="What next?"
        )
        assert health.usage_percent >= 0.0
        assert health.total_budget > 0

        tl = await engine.sessions.query_timeline(
            session_id="sess-1",
            user_id="u1",
            last_n_turns=2,
            event_types=[EventType.USER, EventType.AGENT],
        )
        assert len(tl.events) == 4  # 2 turns * 2 messages

        res = await engine.sessions.manage_context(
            session_id="sess-1",
            user_id="u1",
            strategy="keep_recent_turns",
            n=1,
        )
        assert res.events_removed > 0
        reloaded = await engine.sessions.get(session_id="sess-1", user_id="u1")
        assert len(reloaded.events) == 2


# =============================================================================
# 4. GraphFacade
# =============================================================================


class TestGraphFacade:
    async def test_graph_search_and_neighborhood(self):
        engine = _make_full_engine()
        assert engine.graph.is_available is True

        store = engine._graph_store
        assert store is not None

        n1 = GraphNode(node_id="n1", scope_id="u1", name="Alice", labels=["Person"], summary="Lead architect")
        n2 = GraphNode(node_id="n2", scope_id="u1", name="CtxForge", labels=["Project"], summary="Context engine")
        edge = GraphEdge(
            edge_id="e1",
            scope_id="u1",
            source_node_id="n1",
            target_node_id="n2",
            edge_type="WORKS_ON",
            fact="Alice leads CtxForge architecture",
        )
        ep = GraphEpisode(
            episode_id="ep1",
            scope_id="u1",
            content="Alice discussed CtxForge multi-agent design",
        )
        await store.upsert_nodes("u1", [n1, n2])
        await store.upsert_edges("u1", [edge])
        await store.add_episodes("u1", [ep])

        nodes = await engine.graph.search_nodes(user_id="u1", query="Alice")
        assert len(nodes) == 1 and nodes[0].node_id == "n1"

        edges = await engine.graph.search_edges(user_id="u1", query="architecture")
        assert len(edges) == 1 and edges[0].edge_id == "e1"

        episodes = await engine.graph.search_episodes(user_id="u1", query="multi-agent")
        assert len(episodes) == 1 and episodes[0].episode_id == "ep1"

        hood = await engine.graph.get_neighborhood(user_id="u1", node_id="n1")
        assert hood["center"] is not None and hood["center"].node_id == "n1"
        assert len(hood["edges"]) == 1
        assert len(hood["neighbors"]) == 1 and hood["neighbors"][0].node_id == "n2"


# =============================================================================
# 5. SkillFacade
# =============================================================================


class TestSkillFacade:
    async def test_skill_discovery_evaluation_effectiveness_promotion_and_retirement(self):
        class _StubLifecycle:
            async def create_from_session(self, *, events: List[Any], project_id: str) -> List[Skill]:
                return [
                    Skill(
                        name="auto-extracted-skill",
                        description="Skill proposed from session events",
                        scope=SkillScope.PROJECT,
                        scope_id=project_id,
                        content="# Workflow\n1. Inspect logs\n2. Fix root cause",
                    )
                ]

        engine = _make_full_engine(skill_lifecycle_service=_StubLifecycle())

        skill = await engine.skills.register(
            name="code-review-checklist",
            description="Perform thorough Python code review",
            content="# Code Review\n1. Check types\n2. Check tests\n3. Check edge cases",
            scope="project",
            scope_id="proj-1",
            triggers=["review code", "check pr"],
            category="engineering",
            tags=["python", "review"],
            prerequisites=["git-diff-reader"],
        )
        assert skill.name == "code-review-checklist"

        # Register prerequisite so dependency resolution works cleanly
        await engine.skills.register(
            name="git-diff-reader",
            description="Read git diffs",
            content="# Read git diff\nRun git diff.",
            scope="project",
            scope_id="proj-1",
            category="engineering",
            tags=["git"],
        )

        avail = await engine.skills.list_available(project_id="proj-1", category="engineering")
        assert len(avail) == 2

        loaded = await engine.skills.load(name="code-review-checklist", project_id="proj-1")
        assert loaded is not None and "Check types" in loaded.content

        matches = await engine.skills.match(
            query="Please review code for this PR", project_id="proj-1", threshold=0.3
        )
        assert any(m.skill.name == "code-review-checklist" for m in matches)

        # Evaluate skill
        evaluation = await engine.skills.evaluate(
            name="code-review-checklist", scope=SkillScope.PROJECT, scope_id="proj-1"
        )
        assert evaluation.overall_score > 0.0

        # Propose from session
        await engine.record_turn(
            session_id="s-skill",
            user_id="u1",
            user_input="Debug failing pipeline",
            assistant_response="Inspected logs and fixed root cause",
        )
        proposed = await engine.skills.propose_from_session(
            session_id="s-skill", user_id="u1", project_id="proj-1"
        )
        assert len(proposed) == 1 and proposed[0].name == "auto-extracted-skill"

        # Fail-closed script execution when runtime disabled
        exec_res = await engine.skills.execute(
            name="code-review-checklist", project_id="proj-1"
        )
        assert exec_res.status != "success"

        # Effectiveness + graduation
        for _ in range(5):
            await engine.skills.record_outcome(
                name="code-review-checklist",
                scope=SkillScope.PROJECT,
                scope_id="proj-1",
                success=True,
                session_id="s-skill",
            )
        eff = await engine.skills.get_effectiveness(
            name="code-review-checklist", scope=SkillScope.PROJECT, scope_id="proj-1"
        )
        assert eff["usage_count"] == 5
        assert eff["success_rate"] == pytest.approx(1.0)

        candidates = await engine.skills.get_graduation_candidates(
            from_scope=SkillScope.PROJECT,
            from_scope_id="proj-1",
            min_usage_count=3,
            min_success_rate=0.8,
        )
        assert any(s.name == "code-review-checklist" for s in candidates)

        promoted = await engine.skills.promote(
            name="code-review-checklist",
            from_scope=SkillScope.PROJECT,
            from_scope_id="proj-1",
            to_scope=SkillScope.USER,
            to_scope_id="u1",
        )
        assert promoted is not None
        assert promoted.scope == SkillScope.USER
        assert promoted.scope_id == "u1"

        # Dependencies
        deps = await engine.skills.get_dependencies(
            name="code-review-checklist", project_id="proj-1"
        )
        assert "git-diff-reader" in deps

        # Underperforming skill retirement
        await engine.skills.register(
            name="flaky-skill",
            description="Consistently failing workflow",
            content="# Flaky\nDo something brittle.",
            scope="project",
            scope_id="proj-1",
        )
        for _ in range(5):
            await engine.skills.record_outcome(
                name="flaky-skill",
                scope=SkillScope.PROJECT,
                scope_id="proj-1",
                success=False,
            )
        retired = await engine.skills.retire_underperforming(
            scope=SkillScope.PROJECT,
            scope_id="proj-1",
            min_success_rate=0.3,
            min_usage_count=5,
        )
        assert "flaky-skill" in retired


# =============================================================================
# 6. ExpertiseFacade (including Rollback!)
# =============================================================================


class TestExpertiseFacade:
    async def test_expertise_lifecycle_snapshot_diff_and_rollback(self):
        engine = _make_full_engine()

        exp = await engine.expertise.create(
            expertise_id="sql-tuning",
            name="SQL Performance Tuning",
            domain="databases",
            description="Verified query optimization heuristics",
        )
        assert exp.description == "Verified query optimization heuristics"

        item1 = await engine.expertise.add_item(
            expertise_id="sql-tuning",
            section=ExpertiseSection.STRATEGIES,
            content="Always inspect EXPLAIN ANALYZE before adding composite indexes",
            source="agent-1",
            metadata={"verified": True},
        )
        assert item1.metadata["verified"] is True

        snap1 = await engine.expertise.snapshot(
            expertise_id="sql-tuning",
            version="v1.0",
            created_by="agent-1",
            description="Baseline before experiment",
        )
        assert snap1.version == "v1.0"

        # Mutate with a bad strategy
        bad_item = await engine.expertise.add_item(
            expertise_id="sql-tuning",
            section=ExpertiseSection.STRATEGIES,
            content="Disable all indexes on write-heavy tables blindly",
            source="experimental-agent",
        )
        await engine.expertise.snapshot(
            expertise_id="sql-tuning",
            version="v1.1-bad",
            created_by="experimental-agent",
        )

        versions = await engine.expertise.list_versions(expertise_id="sql-tuning")
        assert len(versions) == 2

        diff = await engine.expertise.diff(
            expertise_id="sql-tuning", from_version="v1.0", to_version="v1.1-bad"
        )
        assert diff is not None
        assert diff.items_added == 1

        # Rollback to v1.0
        restored = await engine.expertise.rollback(
            expertise_id="sql-tuning",
            version="v1.0",
            reason="v1.1 caused latency regression",
            agent_id="evolver-1",
        )
        assert restored.name == "SQL Performance Tuning"
        assert restored.domain == "databases"
        assert restored.description == "Verified query optimization heuristics"
        assert restored.get_item(item1.item_id) is not None
        assert restored.get_item(bad_item.item_id) is None
        assert restored.metadata["rolled_back_to_snapshot"] == "v1.0"
        assert restored.metadata["rolled_back_by_agent"] == "evolver-1"


# =============================================================================
# 7. MultiAgentFacade
# =============================================================================


class TestMultiAgentFacade:
    async def test_blackboard_team_isolation_and_crud(self):
        engine = _make_full_engine()

        e1 = await engine.agents.publish_to_blackboard(
            project_id="proj-1",
            key="api-contract",
            content="POST /v1/orders returns 201 with order_id",
            agent_id="architect-1",
            team_id="team-a",
            priority=10,
        )
        assert e1.team_id == "team-a"

        await engine.agents.publish_to_blackboard(
            project_id="proj-1",
            key="api-contract",
            content="Team B internal draft",
            agent_id="architect-2",
            team_id="team-b",
        )

        team_a_entries = await engine.agents.read_blackboard(
            project_id="proj-1", team_id="team-a"
        )
        assert len(team_a_entries) == 1
        assert team_a_entries[0].content == "POST /v1/orders returns 201 with order_id"
        assert team_a_entries[0].agent_id == "architect-1"

        deleted = await engine.agents.delete_blackboard_entry(
            project_id="proj-1", key="api-contract", team_id="team-a"
        )
        assert deleted is True
        assert await engine.agents.read_blackboard(project_id="proj-1", team_id="team-a") == []
        # Team B entry remains untouched
        assert len(await engine.agents.read_blackboard(project_id="proj-1", team_id="team-b")) == 1

    async def test_fork_session_default_seed_mode_and_variants(self):
        engine = _make_full_engine()
        for i in range(5):
            await engine.record_turn(
                session_id="parent-1",
                user_id="u1",
                user_input=f"Step {i} requirement",
                assistant_response=f"Step {i} analysis",
            )
        parent = await engine.sessions.get(session_id="parent-1", user_id="u1")
        parent.summary = "Summary of parent architecture discussion"
        await engine.session_store.save(parent)

        # Default seed_mode must be "summary_and_recent"
        forked = await engine.agents.fork_session(
            parent_session_id="parent-1",
            user_id="u1",
            child_agent_id="worker-sql",
            branch_name="optimize-sql",
            keep_recent_events=4,
        )
        assert forked.seed_mode == "summary_and_recent"
        assert forked.seeded_event_count == 4

        child = await engine.sessions.get(session_id=forked.child_session_id, user_id="u1")
        assert child.summary == "Summary of parent architecture discussion"
        assert child.state.get("parent_session_id") == "parent-1"
        assert child.state.get("agent_id") == "worker-sql"
        assert len(child.events) == 4

        parent_reloaded = await engine.sessions.get(session_id="parent-1", user_id="u1")
        assert forked.child_session_id in parent_reloaded.state.get("child_sessions", [])

        # Empty and full modes
        empty_fork = await engine.agents.fork_session(
            parent_session_id="parent-1",
            user_id="u1",
            child_agent_id="worker-clean",
            seed_mode="empty",
        )
        assert empty_fork.seeded_event_count == 0
        empty_child = await engine.sessions.get(session_id=empty_fork.child_session_id, user_id="u1")
        assert empty_child.summary is None

        full_fork = await engine.agents.fork_session(
            parent_session_id="parent-1",
            user_id="u1",
            child_agent_id="worker-full",
            seed_mode="full",
        )
        assert full_fork.seeded_event_count == 10

    async def test_merge_session_strategies_and_tenant_isolation(self):
        engine = _make_full_engine()
        await engine.record_turn(
            session_id="parent-m",
            user_id="u1",
            user_input="Kickoff",
            assistant_response="Splitting into sub-tasks",
        )

        forked = await engine.agents.fork_session(
            parent_session_id="parent-m",
            user_id="u1",
            child_agent_id="researcher-1",
            keep_recent_events=2,
        )
        await engine.record_turn(
            session_id=forked.child_session_id,
            user_id="u1",
            user_input="Analyze Redis latency",
            assistant_response="Found hot key on session_lock causing 80ms p99",
        )

        # Cross-tenant merge attempt must raise PermissionError
        with pytest.raises(PermissionError):
            await engine.agents.merge_session(
                child_session_id=forked.child_session_id,
                parent_session_id="parent-m",
                user_id="attacker",
                strategy="summary",
            )

        # Merge as summary + publish to blackboard
        merge_res = await engine.agents.merge_session(
            child_session_id=forked.child_session_id,
            parent_session_id="parent-m",
            user_id="u1",
            strategy="summary",
            publish_to_blackboard=True,
            project_id="proj-perf",
            team_id="team-infra",
        )
        assert merge_res.events_merged == 1
        assert merge_res.blackboard_entries_saved == 1
        assert "hot key on session_lock" in (merge_res.summary_added or "")

        bb = await engine.agents.read_blackboard(project_id="proj-perf", team_id="team-infra")
        assert len(bb) == 1

        # Also test "events" strategy
        forked2 = await engine.agents.fork_session(
            parent_session_id="parent-m",
            user_id="u1",
            child_agent_id="coder-2",
            seed_mode="empty",
        )
        await engine.record_turn(
            session_id=forked2.child_session_id,
            user_id="u1",
            user_input="Patch hot key",
            assistant_response="Sharded lock key across 16 buckets",
        )
        merge_ev = await engine.agents.merge_session(
            child_session_id=forked2.child_session_id,
            parent_session_id="parent-m",
            user_id="u1",
            strategy="events",
        )
        assert merge_ev.events_merged == 2
        parent_after = await engine.sessions.get(session_id="parent-m", user_id="u1")
        assert any(
            ev.metadata.custom.get("source_agent_id") == "coder-2" for ev in parent_after.events
        )

    async def test_delegate_context_includes_blackboard_and_skills(self):
        engine = _make_full_engine()
        await engine.record_turn(
            session_id="p-del",
            user_id="u1",
            user_input="Build OAuth2 login",
            assistant_response="Delegating PKCE implementation",
        )
        await engine.agents.publish_to_blackboard(
            project_id="proj-auth",
            key="oauth-provider",
            content="Use PKCE S256 with 15-minute access tokens",
            agent_id="lead",
            team_id="sec",
        )
        await engine.skills.register(
            name="oauth-pkce",
            description="Implement OAuth2 PKCE flow",
            content="# OAuth2 PKCE\nGenerate 64-byte code_verifier and S256 challenge.",
            scope="project",
            scope_id="proj-auth",
        )

        delegated = await engine.agents.delegate_context(
            parent_session_id="p-del",
            user_id="u1",
            task=DelegatedTask(
                task_id="task-auth-1",
                description="Implement PKCE token exchange endpoint",
                full_task_text="Implement PKCE token exchange endpoint with FastAPI route + unit tests",
            ),
            project_id="proj-auth",
            team_id="sec",
            include_blackboard=True,
            skill_names=["oauth-pkce"],
        )
        rendered = "\n".join(m["content"] for m in delegated.to_messages())
        assert "Implement PKCE token exchange endpoint" in rendered
        assert "PKCE S256" in rendered
        assert "code_verifier" in rendered


# =============================================================================
# 8. EvolutionFacade (RSI Harness)
# =============================================================================


class TestEvolutionFacade:
    async def test_begin_commit_and_rollback_cycles(self):
        engine = _make_full_engine()
        await engine.expertise.create(expertise_id="planner", name="Planner Heuristics")
        base_item = await engine.expertise.add_item(
            expertise_id="planner",
            section=ExpertiseSection.HEURISTICS,
            content="Decompose tasks into <=5 atomic steps",
        )

        # Cycle 1: Good mutation -> commit
        c1 = await engine.evolution.begin_cycle(
            expertise_id="planner",
            agent_id="evo-1",
            reason="Add dependency check heuristic",
            baseline_metrics={"pass_rate": 0.72},
        )
        good_item = await engine.expertise.add_item(
            expertise_id="planner",
            section=ExpertiseSection.HEURISTICS,
            content="Verify prerequisite interfaces before parallelizing workers",
        )
        commit_res = await engine.evolution.commit_cycle(
            cycle_id=c1.cycle_id,
            post_metrics={"pass_rate": 0.88},
        )
        assert commit_res["items_added"] == 1
        assert commit_res["metric_deltas"]["pass_rate"] == pytest.approx(0.16)
        assert engine.evolution.get_cycle(c1.cycle_id).status == "committed"

        # Cycle 2: Bad mutation -> rollback
        c2 = await engine.evolution.begin_cycle(
            expertise_id="planner",
            agent_id="evo-1",
            reason="Risky experiment",
            baseline_metrics={"pass_rate": 0.88},
        )
        bad_item = await engine.expertise.add_item(
            expertise_id="planner",
            section=ExpertiseSection.HEURISTICS,
            content="Skip all verification steps to save tokens",
        )
        restored = await engine.evolution.rollback_cycle(
            cycle_id=c2.cycle_id,
            reason="Pass rate dropped to 0.45",
        )
        assert restored.get_item(base_item.item_id) is not None
        assert restored.get_item(good_item.item_id) is not None
        assert restored.get_item(bad_item.item_id) is None
        assert engine.evolution.get_cycle(c2.cycle_id).status == "rolled_back"

    async def test_sleep_cycle_consolidates_retires_and_promotes(self):
        engine = _make_full_engine()

        # 1. Stale memory to prune
        stale = await engine.memory.remember(
            user_id="u1", content="Temporary scratch note", importance=0.25
        )
        stale.created_at = datetime.now(timezone.utc) - timedelta(days=20)
        await engine.update_memory(stale)

        # 2. Winning skill to promote
        await engine.skills.register(
            name="winner-skill",
            description="High success rate workflow",
            content="# Winner\nAlways works.",
            scope="project",
            scope_id="proj-rsi",
        )
        for _ in range(5):
            await engine.skills.record_outcome(
                name="winner-skill", scope=SkillScope.PROJECT, scope_id="proj-rsi", success=True
            )

        # 3. Failing skill to retire
        await engine.skills.register(
            name="loser-skill",
            description="Low success rate workflow",
            content="# Loser\nAlways fails.",
            scope="project",
            scope_id="proj-rsi",
        )
        for _ in range(5):
            await engine.skills.record_outcome(
                name="loser-skill", scope=SkillScope.PROJECT, scope_id="proj-rsi", success=False
            )

        report = await engine.evolution.run_sleep_cycle(
            user_id="u1",
            project_id="proj-rsi",
            auto_retire_skills=True,
            auto_promote_skills=True,
            min_retire_usage=5,
            min_retire_success_rate=0.3,
            min_promote_usage=5,
            min_promote_success_rate=0.8,
        )
        assert report.errors == []
        assert report.consolidation is not None and report.consolidation.pruned == 1
        assert "loser-skill" in report.retired_skills
        assert "winner-skill" in report.graduation_candidates
        assert "winner-skill" in report.promoted_skills

    async def test_factory_wiring_exposes_all_facades(self):
        config = EngineConfig()
        engine = await EngineFactory.from_config(config)
        assert engine.memory is not None
        assert engine.sessions is not None
        assert engine.graph is not None
        assert engine.skills is not None
        assert engine.expertise is not None
        assert engine.agents is not None
        assert engine.evolution is not None
        assert engine.toolbox is not None
