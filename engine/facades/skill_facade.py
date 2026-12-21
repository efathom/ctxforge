"""
Skill Facade.

Exposes the full agent skill lifecycle: discovery, matching, loading,
authoring/generation, evaluation, sandboxed execution, effectiveness tracking,
cross-scope promotion (graduation), retirement, and dependency resolution.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ctxforge.core.skill import (
    Skill,
    SkillEvaluation,
    SkillMatch,
    SkillMetadata,
    SkillScope,
)
from ctxforge.engine.services.skill_effectiveness_service import (
    SkillEffectivenessService,
)
from ctxforge.engine.services.skill_execution_service import (
    ExecutableRuntimeConfig,
    SkillExecutionResult,
    SkillExecutionService,
)
from ctxforge.engine.services.skill_inheritance_service import (
    SkillInheritanceService,
)

if TYPE_CHECKING:
    from ctxforge.engine.context_engine import CtxForge


class SkillFacade:
    """Typed agent-facing facade for skill discovery, execution, and self-evolution."""

    def __init__(self, engine: CtxForge) -> None:
        self._engine = engine

    def _require_skill_service(self) -> Any:
        svc = self._engine.skill_service
        if svc is None:
            raise ValueError(
                "SkillService is not configured. Enable config.skills.enabled to use skill APIs."
            )
        return svc

    def _get_effectiveness_service(self) -> SkillEffectivenessService:
        svc = getattr(self._engine, "_skill_effectiveness_service", None)
        if svc is not None:
            return svc
        skill_svc = self._require_skill_service()
        return SkillEffectivenessService(skill_store=skill_svc._store)

    def _get_inheritance_service(self) -> SkillInheritanceService:
        svc = getattr(self._engine, "_skill_inheritance_service", None)
        if svc is not None:
            return svc
        skill_svc = self._require_skill_service()
        return SkillInheritanceService(skill_store=skill_svc._store)

    def _get_execution_service(self) -> SkillExecutionService:
        svc = getattr(self._engine, "_skill_execution_service", None)
        if svc is not None:
            return svc
        skill_svc = self._require_skill_service()
        # Fail-closed default (enabled=False unless explicitly configured)
        return SkillExecutionService(
            skill_service=skill_svc,
            config=ExecutableRuntimeConfig(enabled=False),
        )

    async def list_available(
        self,
        *,
        user_id: Optional[str] = None,
        project_id: Optional[str] = None,
        category: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> List[SkillMetadata]:
        """List available skill metadata (progressive disclosure)."""
        skill_svc = self._require_skill_service()
        if category:
            return await skill_svc.search_by_category(
                category=category, user_id=user_id, project_id=project_id
            )
        if tags:
            return await skill_svc.search_by_tags(
                tags=tags, user_id=user_id, project_id=project_id
            )
        return await skill_svc.get_available_skills(
            user_id=user_id, project_id=project_id
        )

    async def match(
        self,
        *,
        query: str,
        user_id: Optional[str] = None,
        project_id: Optional[str] = None,
        threshold: float = 0.7,
    ) -> List[SkillMatch]:
        """Match a natural-language query against available skills."""
        return await self._engine.match_skills(
            query=query,
            user_id=user_id,
            project_id=project_id,
            threshold=threshold,
        )

    async def load(
        self,
        *,
        name: str,
        user_id: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> Optional[Skill]:
        """Load the full content and workflow for a skill by name."""
        return await self._engine.load_skill(
            name=name, user_id=user_id, project_id=project_id
        )

    async def register(
        self,
        *,
        name: str,
        description: str,
        content: str,
        scope: str = "project",
        scope_id: str = "default",
        triggers: Optional[List[str]] = None,
        when_to_use: Optional[str] = None,
        category: Optional[str] = None,
        tags: Optional[List[str]] = None,
        prerequisites: Optional[List[str]] = None,
    ) -> Skill:
        """Register or update a skill."""
        skill_svc = self._require_skill_service()
        skill_scope = SkillScope(scope)
        skill = Skill(
            name=name,
            description=description,
            content=content,
            scope=skill_scope,
            scope_id=scope_id,
            triggers=list(triggers or []),
            when_to_use=when_to_use,
            category=category,
            tags=list(tags or []),
            prerequisites=list(prerequisites or []),
        )
        await skill_svc.register_skill(skill)
        return skill

    async def propose_from_session(
        self,
        *,
        session_id: str,
        user_id: str,
        project_id: str,
    ) -> List[Skill]:
        """Generate, validate, evaluate, and persist reusable skills from a session."""
        lifecycle = self._engine.skill_lifecycle_service
        if lifecycle is None:
            raise ValueError(
                "SkillLifecycleService is not configured. Provide an LLM provider "
                "and enable skills lifecycle to propose skills from sessions."
            )
        session = await self._engine.get_session(session_id=session_id, user_id=user_id)
        return await lifecycle.create_from_session(
            events=list(session.events),
            project_id=project_id,
        )

    async def evaluate(
        self,
        *,
        name: str,
        scope: SkillScope = SkillScope.PROJECT,
        scope_id: str = "default",
    ) -> SkillEvaluation:
        """Evaluate a skill across safety, completeness, executability, maintainability, and cost."""
        evaluator = getattr(self._engine, "_skill_evaluation_service", None)
        if evaluator is None:
            lifecycle = self._engine.skill_lifecycle_service
            evaluator = getattr(lifecycle, "_evaluator", None) if lifecycle else None
        if evaluator is None:
            raise ValueError("SkillEvaluationService is not configured.")

        skill_svc = self._require_skill_service()
        skill = await skill_svc._store.get(name, scope, scope_id)
        if skill is None:
            raise ValueError(f"Skill '{name}' not found in {scope.value}/{scope_id}")

        evaluation = await evaluator.evaluate(skill)
        skill.evaluation = evaluation
        await skill_svc._store.save(skill)
        return evaluation

    async def execute(
        self,
        *,
        name: str,
        args: Optional[Dict[str, Any]] = None,
        script_name: Optional[str] = None,
        user_id: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> SkillExecutionResult:
        """Execute a skill's script inside the configured runtime sandbox."""
        exec_svc = self._get_execution_service()
        return await exec_svc.execute(
            name=name,
            args=args,
            script_name=script_name,
            user_id=user_id,
            project_id=project_id,
        )

    async def record_outcome(
        self,
        *,
        name: str,
        scope: SkillScope,
        scope_id: str,
        success: bool,
        confidence: float = 0.8,
        session_id: Optional[str] = None,
        record_usage: bool = True,
    ) -> Dict[str, Any]:
        """Record usage and success/failure outcome for a skill."""
        eff_svc = self._get_effectiveness_service()
        if record_usage:
            await eff_svc.record_usage(
                skill_name=name,
                scope=scope,
                scope_id=scope_id,
                confidence=confidence,
                session_id=session_id,
            )
        await eff_svc.record_outcome(
            skill_name=name,
            scope=scope,
            scope_id=scope_id,
            success=success,
        )
        return await eff_svc.get_effectiveness(name, scope, scope_id)

    async def get_effectiveness(
        self,
        *,
        name: str,
        scope: SkillScope,
        scope_id: str,
    ) -> Dict[str, Any]:
        """Get effectiveness metrics for a skill."""
        eff_svc = self._get_effectiveness_service()
        return await eff_svc.get_effectiveness(name, scope, scope_id)

    async def get_graduation_candidates(
        self,
        *,
        from_scope: SkillScope,
        from_scope_id: str,
        min_usage_count: Optional[int] = None,
        min_success_rate: Optional[float] = None,
    ) -> List[Skill]:
        """List skills eligible for promotion to a broader scope."""
        inh_svc = self._get_inheritance_service()
        return await inh_svc.get_graduation_candidates(
            from_scope=from_scope,
            from_scope_id=from_scope_id,
            min_usage_count=min_usage_count,
            min_success_rate=min_success_rate,
        )

    async def promote(
        self,
        *,
        name: str,
        from_scope: SkillScope,
        from_scope_id: str,
        to_scope: SkillScope,
        to_scope_id: str,
    ) -> Optional[Skill]:
        """Promote (graduate) a proven skill from a narrower scope to a broader scope."""
        inh_svc = self._get_inheritance_service()
        graduated = await inh_svc.graduate_skill(
            name=name,
            from_scope=from_scope,
            from_scope_id=from_scope_id,
            to_scope=to_scope,
            to_scope_id=to_scope_id,
        )
        skill_svc = self._require_skill_service()
        skill_svc.invalidate_cache()
        return graduated

    async def retire_underperforming(
        self,
        *,
        scope: SkillScope,
        scope_id: str,
        min_success_rate: float = 0.3,
        min_usage_count: int = 5,
    ) -> List[str]:
        """Retire skills with recorded outcomes below ``min_success_rate``."""
        lifecycle = self._engine.skill_lifecycle_service
        if lifecycle is not None and hasattr(lifecycle, "retire_underperforming"):
            return await lifecycle.retire_underperforming(
                scope=scope,
                scope_id=scope_id,
                min_success_rate=min_success_rate,
                min_usage_count=min_usage_count,
            )

        # Direct fallback using SkillService when full lifecycle service isn't wired
        skill_svc = self._require_skill_service()
        all_meta = await skill_svc._store.list_metadata(scope, scope_id)
        retired: List[str] = []
        for meta in all_meta:
            skill = await skill_svc._store.get(meta.name, scope, scope_id)
            if skill is None:
                continue
            eff = skill.effectiveness or {}
            usage_count = eff.get("usage_count", 0)
            success_count = eff.get("success_count")
            failure_count = eff.get("failure_count")
            if success_count is not None or failure_count is not None:
                if (success_count or 0) + (failure_count or 0) == 0:
                    continue
            success_rate = eff.get("success_rate", 0.0)
            if usage_count >= min_usage_count and success_rate < min_success_rate:
                if await skill_svc.delete_skill(meta.name, scope, scope_id):
                    retired.append(meta.name)
        return retired

    async def get_dependencies(
        self,
        *,
        name: str,
        user_id: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> List[str]:
        """Resolve topological dependency chain for a skill."""
        rel_svc = getattr(self._engine, "_skill_relationship_service", None)
        if rel_svc is not None:
            return await rel_svc.resolve_dependency_chain(name)
        skill_svc = self._engine.skill_service
        if skill_svc is not None:
            loaded = await skill_svc.load_skill_content(
                name=name, user_id=user_id, project_id=project_id
            )
            if loaded is not None and loaded.prerequisites:
                return [*loaded.prerequisites, name]
        return [name]

    async def get_companions(self, *, name: str) -> List[str]:
        """Find composable companion skills for a skill."""
        rel_svc = getattr(self._engine, "_skill_relationship_service", None)
        if rel_svc is not None:
            return await rel_svc.find_composable_skills(name)
        return []
