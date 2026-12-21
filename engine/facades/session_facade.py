"""
Session Facade.

Exposes active session inspection, context-window health monitoring,
self-managed compaction strategies, and timeline queries for agents.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional

from ctxforge.compaction.view import CondensationResult
from ctxforge.core.events import EventType
from ctxforge.core.session import Session
from ctxforge.core.timeline import TimelineQuery, TimelineResult
from ctxforge.engine.services.context_health_service import (
    ContextHealthReport,
    ContextHealthService,
    ManageContextResult,
)
from ctxforge.engine.services.context_window_service import ContextWindowService
from ctxforge.engine.services.timeline_service import TimelineService
from ctxforge.protocols.llm import ChatMessage
from ctxforge.protocols.tokenizer import ITokenizerProvider

if TYPE_CHECKING:
    from ctxforge.engine.context_engine import CtxForge


class _HeuristicTokenizer:
    """Lightweight character-based fallback tokenizer (~4 chars/token)."""

    @property
    def name(self) -> str:
        return "heuristic_char_4"

    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        if not text:
            return 0
        return max(1, (len(text) + 3) // 4)

    def count_message_tokens(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
    ) -> int:
        return sum(self.count_tokens(m.content, model=model) + 4 for m in messages)


def _resolve_tokenizer(engine: CtxForge) -> ITokenizerProvider:
    tok = getattr(engine, "_tokenizer_provider", None)
    if tok is not None:
        return tok
    llm = getattr(engine, "_llm_provider", None)
    if llm is not None:
        from ctxforge.llm.tokenizer_provider import LLMTokenizerProvider

        return LLMTokenizerProvider(llm)
    return _HeuristicTokenizer()


class SessionFacade:
    """Typed agent-facing facade for session & context-window self-management."""

    def __init__(
        self,
        engine: CtxForge,
        *,
        context_health_service: Optional[ContextHealthService] = None,
        timeline_service: Optional[TimelineService] = None,
    ) -> None:
        self._engine = engine
        self._health_service = context_health_service or ContextHealthService(
            context_window_service=ContextWindowService(
                tokenizer=_resolve_tokenizer(engine)
            )
        )
        self._timeline_service = timeline_service or TimelineService()

    async def get(self, *, session_id: str, user_id: str) -> Session:
        """Load or create a session for ``(session_id, user_id)``."""
        return await self._engine.get_session(session_id=session_id, user_id=user_id)

    async def list(
        self,
        *,
        user_id: str,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Session]:
        """List sessions for a user."""
        return await self._engine.session_store.list_sessions(
            user_id=user_id, limit=limit, offset=offset
        )

    async def update_state(
        self,
        *,
        session_id: str,
        user_id: str,
        key: str,
        value: Any,
    ) -> None:
        """Update a single key in session state."""
        await self._engine.update_session_state(
            session_id=session_id, user_id=user_id, key=key, value=value
        )

    async def compact(self, *, session_id: str, user_id: str) -> CondensationResult:
        """Trigger configured compaction on a session."""
        return await self._engine.compact_session(
            session_id=session_id, user_id=user_id
        )

    async def get_health(
        self,
        *,
        session_id: str,
        user_id: str,
        current_query: str = "",
    ) -> ContextHealthReport:
        """Compute an actionable context-window health report for a session."""
        context = await self._engine.prepare_context(
            session_id=session_id,
            user_id=user_id,
            user_input=current_query,
            include_memories=False,
            include_graph=False,
        )
        assert not isinstance(context, tuple)
        return self._health_service.get_report(context)  # type: ignore[arg-type]

    async def manage_context(
        self,
        *,
        session_id: str,
        user_id: str,
        strategy: str,
        n: Optional[int] = None,
    ) -> ManageContextResult:
        """Apply a self-management strategy (keep_recent_turns, summarize_history, drop_first_turns)."""
        session = await self._engine.get_session(session_id=session_id, user_id=user_id)
        condenser = getattr(self._engine, "_condenser", None)
        result = await self._health_service.apply_strategy(
            strategy=strategy,
            session=session,
            condenser=condenser,
            n=n,
        )
        await self._engine.session_store.save(session)
        return result

    async def query_timeline(
        self,
        *,
        session_id: str,
        user_id: str,
        hours: Optional[float] = None,
        last_n_turns: Optional[int] = None,
        event_types: Optional[List[EventType]] = None,
        include_tools: bool = True,
        max_events: int = 50,
    ) -> TimelineResult:
        """Query session events by time window, recent turns, or event types."""
        session = await self._engine.get_session(session_id=session_id, user_id=user_id)

        if last_n_turns is not None:
            return self._timeline_service.get_last_n_turns(
                session, n=last_n_turns, include_tools=include_tools
            )
        if hours is not None:
            return self._timeline_service.get_recent_context(
                session,
                hours=hours,
                include_tools=include_tools,
                max_events=max_events,
            )
        if event_types is not None:
            return self._timeline_service.get_events_by_type(
                session, event_types=event_types, max_events=max_events
            )
        query = TimelineQuery(
            include_tool_events=include_tools,
            max_events=max_events,
        )
        return self._timeline_service.query_session(session, query)
