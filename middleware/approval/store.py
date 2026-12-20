"""
Approval store implementations.
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Dict, List, Optional

from ctxforge.middleware.approval.models import ApprovalRequest, ApprovalStatus


class ApprovalStore(ABC):
    """
    Abstract store for approval requests.

    Implementations should persist pending requests and support
    retrieval by user/session for async approval workflows.
    """

    @abstractmethod
    async def save_request(self, request: ApprovalRequest) -> None:
        """Save an approval request."""
        ...

    @abstractmethod
    async def get_request(
        self,
        request_id: str,
        actor_user_id: Optional[str] = None,
    ) -> Optional[ApprovalRequest]:
        """Get an approval request by ID (optionally enforcing owner check)."""
        ...

    @abstractmethod
    async def get_pending_for_user(self, user_id: str) -> List[ApprovalRequest]:
        """Get all pending requests for a user."""
        ...

    @abstractmethod
    async def get_pending_for_session(
        self, session_id: str
    ) -> List[ApprovalRequest]:
        """Get all pending requests for a session."""
        ...

    @abstractmethod
    async def update_status(
        self,
        request_id: str,
        status: ApprovalStatus,
        modified_content: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        actor_user_id: Optional[str] = None,
    ) -> Optional[ApprovalRequest]:
        """Update the status of a pending approval request."""
        ...

    @abstractmethod
    async def cleanup_expired(self) -> int:
        """Mark/remove expired requests. Returns count affected."""
        ...


class InMemoryApprovalStore(ApprovalStore):
    """In-memory implementation for development/testing."""

    def __init__(self, max_requests: int = 10_000):
        self._requests: Dict[str, ApprovalRequest] = {}
        self._max_requests = max(1, max_requests)
        self._lock = asyncio.Lock()

    @staticmethod
    def _is_expired(request: ApprovalRequest, now: datetime) -> bool:
        return bool(request.expires_at and request.expires_at < now)

    async def save_request(self, request: ApprovalRequest) -> None:
        async with self._lock:
            if len(self._requests) >= self._max_requests and request.request_id not in self._requests:
                # Evict oldest resolved/expired entry first, else oldest entry
                resolved = [
                    rid
                    for rid, r in self._requests.items()
                    if r.status != ApprovalStatus.PENDING
                ]
                evict_id = resolved[0] if resolved else next(iter(self._requests))
                self._requests.pop(evict_id, None)
            self._requests[request.request_id] = request

    async def get_request(
        self,
        request_id: str,
        actor_user_id: Optional[str] = None,
    ) -> Optional[ApprovalRequest]:
        async with self._lock:
            request = self._requests.get(request_id)
            if request is None:
                return None
            if actor_user_id is not None and request.user_id != actor_user_id:
                return None
            return request

    async def get_pending_for_user(self, user_id: str) -> List[ApprovalRequest]:
        async with self._lock:
            now = datetime.now(timezone.utc)
            return [
                r
                for r in self._requests.values()
                if r.user_id == user_id
                and r.status == ApprovalStatus.PENDING
                and not self._is_expired(r, now)
            ]

    async def get_pending_for_session(
        self, session_id: str
    ) -> List[ApprovalRequest]:
        async with self._lock:
            now = datetime.now(timezone.utc)
            return [
                r
                for r in self._requests.values()
                if r.session_id == session_id
                and r.status == ApprovalStatus.PENDING
                and not self._is_expired(r, now)
            ]

    async def update_status(
        self,
        request_id: str,
        status: ApprovalStatus,
        modified_content: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        actor_user_id: Optional[str] = None,
    ) -> Optional[ApprovalRequest]:
        async with self._lock:
            request = self._requests.get(request_id)
            if not request:
                return None

            if actor_user_id is not None and request.user_id != actor_user_id:
                raise PermissionError(
                    f"User {actor_user_id!r} is not authorized to update approval request {request_id!r}"
                )

            now = datetime.now(timezone.utc)
            if request.status != ApprovalStatus.PENDING:
                raise ValueError(
                    f"Approval request {request_id!r} is already {request.status.value} and cannot transition to {status.value}"
                )

            if self._is_expired(request, now):
                request.status = ApprovalStatus.EXPIRED
                raise ValueError(f"Approval request {request_id!r} has expired")

            request.status = status
            request.resolved_at = now
            if modified_content is not None:
                request.modified_content = modified_content
            if rejection_reason is not None:
                request.rejection_reason = rejection_reason

            return request

    async def cleanup_expired(self) -> int:
        async with self._lock:
            now = datetime.now(timezone.utc)
            expired = [
                rid
                for rid, r in self._requests.items()
                if self._is_expired(r, now) and r.status == ApprovalStatus.PENDING
            ]
            for rid in expired:
                self._requests[rid].status = ApprovalStatus.EXPIRED
            return len(expired)

    async def clear(self) -> None:
        """Clear all requests (for testing)."""
        async with self._lock:
            self._requests.clear()
