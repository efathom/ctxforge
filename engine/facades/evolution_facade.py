"""
Evolution Facade (Recursive Self-Improvement Safety Harness).

Provides transactional checkpoint / evaluate / commit-or-rollback semantics
around self-modifying expertise updates, plus an offline sleep/maintenance
cycle combining memory consolidation, skill graduation, and retirement.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ctxforge.core.expertise import Expertise
from ctxforge.core.skill import SkillScope
from ctxforge.engine.services.consolidation_service import ConsolidationReport

if TYPE_CHECKING:
    from ctxforge.engine.context_engine import CtxForge

logger = logging.getLogger(__name__)


@dataclass
class EvolutionCycle:
    """Handle tracking an in-progress self-improvement cycle."""

    cycle_id: str
    expertise_id: str
    baseline_snapshot_version: str
    agent_id: str
    reason: str = ""
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    baseline_metrics: Dict[str, float] = field(default_factory=dict)
    post_metrics: Dict[str, float] = field(default_factory=dict)
    status: str = "active"  # "active" | "committed" | "rolled_back"
    post_snapshot_version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "expertise_id": self.expertise_id,
            "baseline_snapshot_version": self.baseline_snapshot_version,
            "post_snapshot_version": self.post_snapshot_version,
            "agent_id": self.agent_id,
            "reason": self.reason,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "baseline_metrics": dict(self.baseline_metrics),
            "post_metrics": dict(self.post_metrics),
            "status": self.status,
        }


@dataclass
class SleepCycleReport:
    """Summary of an offline memory & skill maintenance cycle."""

    user_id: str
    project_id: Optional[str] = None
    consolidation: Optional[ConsolidationReport] = None
    retired_skills: List[str] = field(default_factory=list)
    graduation_candidates: List[str] = field(default_factory=list)
    promoted_skills: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "project_id": self.project_id,
            "consolidation": (
                {
                    "decayed": self.consolidation.decayed,
                    "merged": self.consolidation.merged,
                    "pruned": self.consolidation.pruned,
                    "errors": list(self.consolidation.errors),
                }
                if self.consolidation is not None
                else None
            ),
            "retired_skills": list(self.retired_skills),
            "graduation_candidates": list(self.graduation_candidates),
            "promoted_skills": list(self.promoted_skills),
            "errors": list(self.errors),
        }


class EvolutionFacade:
    """Safe recursive self-improvement (RSI) harness for agents."""

    def __init__(self, engine: CtxForge) -> None:
        self._engine = engine
        self._cycles: Dict[str, EvolutionCycle] = {}

    def get_cycle(self, cycle_id: str) -> Optional[EvolutionCycle]:
        """Look up an active or completed evolution cycle by ID."""
        return self._cycles.get(cycle_id)

    def list_cycles(self, expertise_id: Optional[str] = None) -> List[EvolutionCycle]:
        """List tracked evolution cycles (optionally filtered by expertise_id)."""
        cycles = list(self._cycles.values())
        if expertise_id is not None:
            cycles = [c for c in cycles if c.expertise_id == expertise_id]
        return cycles

    async def begin_cycle(
        self,
        *,
        expertise_id: str,
        agent_id: str,
        reason: str = "",
        baseline_metrics: Optional[Dict[str, float]] = None,
    ) -> EvolutionCycle:
        """Start an evolution cycle by snapshotting the current expertise state."""
        cycle_id = f"evo-{uuid.uuid4().hex[:10]}"
        snap_version = f"pre-{cycle_id}"

        await self._engine.expertise.snapshot(
            expertise_id=expertise_id,
            version=snap_version,
            created_by=agent_id,
            description=f"Pre-cycle baseline ({reason})" if reason else "Pre-cycle baseline",
        )

        cycle = EvolutionCycle(
            cycle_id=cycle_id,
            expertise_id=expertise_id,
            baseline_snapshot_version=snap_version,
            agent_id=agent_id,
            reason=reason,
            baseline_metrics=dict(baseline_metrics or {}),
        )
        self._cycles[cycle_id] = cycle
        return cycle

    async def commit_cycle(
        self,
        *,
        cycle_id: str,
        post_metrics: Optional[Dict[str, float]] = None,
        create_post_snapshot: bool = True,
    ) -> Dict[str, Any]:
        """Finalize a successful evolution cycle and return its diff and metric deltas."""
        cycle = self._cycles.get(cycle_id)
        if cycle is None:
            raise ValueError(f"Evolution cycle '{cycle_id}' not found")
        if cycle.status != "active":
            raise ValueError(
                f"Evolution cycle '{cycle_id}' is already {cycle.status}"
            )

        post_snap_version: Optional[str] = None
        diff_summary = "No changes"
        items_added = 0
        items_removed = 0
        items_modified = 0

        if create_post_snapshot:
            post_snap_version = f"post-{cycle.cycle_id}"
            await self._engine.expertise.snapshot(
                expertise_id=cycle.expertise_id,
                version=post_snap_version,
                created_by=cycle.agent_id,
                description=f"Post-cycle commit ({cycle.reason})" if cycle.reason else "Post-cycle commit",
            )
            diff = await self._engine.expertise.diff(
                expertise_id=cycle.expertise_id,
                from_version=cycle.baseline_snapshot_version,
                to_version=post_snap_version,
            )
            if diff is not None:
                diff_summary = diff.to_summary()
                items_added = diff.items_added
                items_removed = diff.items_removed
                items_modified = diff.items_modified

        cycle.post_metrics = dict(post_metrics or {})
        cycle.post_snapshot_version = post_snap_version
        cycle.completed_at = datetime.now(timezone.utc)
        cycle.status = "committed"

        metric_deltas: Dict[str, float] = {}
        for k, v in cycle.post_metrics.items():
            if k in cycle.baseline_metrics:
                metric_deltas[k] = round(v - cycle.baseline_metrics[k], 6)

        return {
            "cycle": cycle.to_dict(),
            "diff_summary": diff_summary,
            "items_added": items_added,
            "items_removed": items_removed,
            "items_modified": items_modified,
            "metric_deltas": metric_deltas,
        }

    async def rollback_cycle(
        self,
        *,
        cycle_id: str,
        reason: str = "",
    ) -> Expertise:
        """Roll back an active evolution cycle to its pre-cycle expertise snapshot."""
        cycle = self._cycles.get(cycle_id)
        if cycle is None:
            raise ValueError(f"Evolution cycle '{cycle_id}' not found")
        if cycle.status == "rolled_back":
            raise ValueError(f"Evolution cycle '{cycle_id}' was already rolled back")

        restored = await self._engine.expertise.rollback(
            expertise_id=cycle.expertise_id,
            version=cycle.baseline_snapshot_version,
            reason=reason or f"Rollback evolution cycle {cycle_id}",
            agent_id=cycle.agent_id,
        )
        cycle.completed_at = datetime.now(timezone.utc)
        cycle.status = "rolled_back"
        return restored

    async def run_sleep_cycle(
        self,
        *,
        user_id: str,
        project_id: Optional[str] = None,
        auto_retire_skills: bool = False,
        auto_promote_skills: bool = False,
        min_retire_usage: int = 5,
        min_retire_success_rate: float = 0.3,
        min_promote_usage: Optional[int] = None,
        min_promote_success_rate: Optional[float] = None,
    ) -> SleepCycleReport:
        """Run an offline maintenance cycle: memory consolidation + skill curation."""
        report = SleepCycleReport(user_id=user_id, project_id=project_id)

        # 1. Consolidate user memories
        try:
            report.consolidation = await self._engine.memory.consolidate(user_id=user_id)
        except Exception as exc:
            report.errors.append(f"consolidation: {exc}")

        # 2. Evaluate project skills for retirement and graduation (if skills enabled)
        if project_id and self._engine.skill_service is not None:
            if auto_retire_skills:
                try:
                    report.retired_skills = await self._engine.skills.retire_underperforming(
                        scope=SkillScope.PROJECT,
                        scope_id=project_id,
                        min_success_rate=min_retire_success_rate,
                        min_usage_count=min_retire_usage,
                    )
                except Exception as exc:
                    report.errors.append(f"retire_skills: {exc}")

            try:
                candidates = await self._engine.skills.get_graduation_candidates(
                    from_scope=SkillScope.PROJECT,
                    from_scope_id=project_id,
                    min_usage_count=min_promote_usage,
                    min_success_rate=min_promote_success_rate,
                )
                report.graduation_candidates = [s.name for s in candidates]

                if auto_promote_skills:
                    for skill in candidates:
                        promoted = await self._engine.skills.promote(
                            name=skill.name,
                            from_scope=SkillScope.PROJECT,
                            from_scope_id=project_id,
                            to_scope=SkillScope.USER,
                            to_scope_id=user_id,
                        )
                        if promoted is not None:
                            report.promoted_skills.append(promoted.name)
            except Exception as exc:
                report.errors.append(f"promote_skills: {exc}")

        return report
