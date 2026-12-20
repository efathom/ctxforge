"""
Rate Limiter implementations.

Provides various rate limiting algorithms.
"""

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable


@dataclass
class RateLimitResult:
    """
    Result of a rate limit check.
    
    Attributes:
        allowed: Whether the request is allowed
        remaining: Number of requests remaining in window
        reset_at: Timestamp when the limit resets
        retry_after: Seconds until retry is allowed (if not allowed)
    """
    allowed: bool
    remaining: int
    reset_at: float
    retry_after: Optional[float] = None


@runtime_checkable
class IRateLimiter(Protocol):
    """Protocol for rate limiter implementations."""
    
    async def check(self, key: str) -> RateLimitResult:
        """
        Check if a request is allowed.
        
        Args:
            key: Identifier for the rate limit bucket (e.g., user_id)
            
        Returns:
            RateLimitResult with decision and metadata
        """
        ...
    
    async def consume(self, key: str, tokens: int = 1) -> RateLimitResult:
        """
        Consume tokens and check if allowed.
        
        Args:
            key: Identifier for the rate limit bucket
            tokens: Number of tokens to consume
            
        Returns:
            RateLimitResult with decision
        """
        ...
    
    async def reset(self, key: str) -> None:
        """
        Reset the rate limit for a key.
        
        Args:
            key: Identifier to reset
        """
        ...


class TokenBucketLimiter(IRateLimiter):
    """
    Token bucket rate limiter.
    
    Tokens are added at a fixed rate up to a maximum.
    Each request consumes tokens. When empty, requests are denied.
    
    Good for allowing bursts while maintaining average rate.
    
    Example:
        # 10 requests per second, burst of 20
        limiter = TokenBucketLimiter(
            rate=10.0,       # tokens per second
            capacity=20,     # max tokens
        )
    """
    
    def __init__(
        self,
        rate: float,
        capacity: int,
        initial_tokens: Optional[int] = None,
        max_keys: int = 10_000,
    ):
        """
        Initialize the limiter.
        
        Args:
            rate: Tokens added per second (must be > 0)
            capacity: Maximum token capacity (must be > 0)
            initial_tokens: Starting tokens (defaults to capacity)
            max_keys: Maximum distinct keys tracked in memory (LRU eviction)
        """
        if rate <= 0:
            raise ValueError("rate must be positive")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._rate = float(rate)
        self._capacity = capacity
        self._initial_tokens = initial_tokens if initial_tokens is not None else capacity
        self._max_keys = max(1, max_keys)
        
        # State per key: key -> (tokens, last_monotonic)
        self._buckets: "OrderedDict[str, tuple[float, float]]" = OrderedDict()
        self._lock = asyncio.Lock()

    def _evict_if_needed(self) -> None:
        while len(self._buckets) >= self._max_keys:
            self._buckets.popitem(last=False)

    def _get_or_create_refilled(self, key: str, *, mutate: bool = True) -> tuple[float, float]:
        now_mono = time.monotonic()
        if key in self._buckets:
            tokens, last_mono = self._buckets[key]
            elapsed = max(0.0, now_mono - last_mono)
            tokens = min(float(self._capacity), tokens + elapsed * self._rate)
            if mutate:
                self._buckets[key] = (tokens, now_mono)
                self._buckets.move_to_end(key)
            return tokens, now_mono
        tokens = float(self._initial_tokens)
        if mutate:
            self._evict_if_needed()
            self._buckets[key] = (tokens, now_mono)
        return tokens, now_mono
    
    async def check(self, key: str) -> RateLimitResult:
        """Check without consuming tokens (bounded by max_keys LRU eviction)."""
        async with self._lock:
            tokens, _ = self._get_or_create_refilled(key, mutate=True)
            now_wall = time.time()
            return RateLimitResult(
                allowed=tokens >= 1,
                remaining=int(tokens),
                reset_at=now_wall + (self._capacity - tokens) / self._rate,
                retry_after=None if tokens >= 1 else (1 - tokens) / self._rate,
            )
    
    async def consume(self, key: str, tokens: int = 1) -> RateLimitResult:
        """Consume tokens from the bucket."""
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        async with self._lock:
            current, now_mono = self._get_or_create_refilled(key, mutate=True)
            now_wall = time.time()
            
            if current >= tokens:
                remaining = current - tokens
                self._buckets[key] = (remaining, now_mono)
                return RateLimitResult(
                    allowed=True,
                    remaining=int(remaining),
                    reset_at=now_wall + (self._capacity - remaining) / self._rate,
                )
            else:
                needed = tokens - current
                retry_after = needed / self._rate
                return RateLimitResult(
                    allowed=False,
                    remaining=0,
                    reset_at=now_wall + retry_after,
                    retry_after=retry_after,
                )
    
    async def reset(self, key: str) -> None:
        """Reset bucket to full capacity."""
        async with self._lock:
            if key not in self._buckets:
                self._evict_if_needed()
            self._buckets[key] = (float(self._capacity), time.monotonic())
            self._buckets.move_to_end(key)


class SlidingWindowLimiter(IRateLimiter):
    """
    Sliding window rate limiter.
    
    Tracks requests within a time window and limits the count.
    Uses monotonic clock and bounded LRU key storage.
    """
    
    def __init__(
        self,
        limit: int,
        window_seconds: float,
        max_keys: int = 10_000,
    ):
        """
        Initialize the limiter.
        
        Args:
            limit: Maximum requests in window (must be > 0)
            window_seconds: Window size in seconds (must be > 0)
            max_keys: Maximum distinct keys tracked in memory (LRU eviction)
        """
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._limit = limit
        self._window = float(window_seconds)
        self._max_keys = max(1, max_keys)
        
        # Track monotonic request timestamps per key
        self._requests: "OrderedDict[str, list[float]]" = OrderedDict()
        self._lock = asyncio.Lock()

    def _evict_if_needed(self) -> None:
        while len(self._requests) >= self._max_keys:
            self._requests.popitem(last=False)

    def _cleanup(self, key: str, now_mono: float) -> list[float]:
        if key not in self._requests:
            return []
        cutoff = now_mono - self._window
        active = [ts for ts in self._requests[key] if ts > cutoff]
        if active:
            self._requests[key] = active
            self._requests.move_to_end(key)
        else:
            del self._requests[key]
        return active

    def _retry_and_reset(self, active: list[float], now_mono: float) -> tuple[float, float]:
        now_wall = time.time()
        if not active:
            return 0.0, now_wall
        retry = max(0.0, active[0] + self._window - now_mono)
        return retry, now_wall + retry
    
    async def check(self, key: str) -> RateLimitResult:
        """Check without recording a request."""
        async with self._lock:
            now_mono = time.monotonic()
            active = self._cleanup(key, now_mono)
            count = len(active)
            retry, reset_at = self._retry_and_reset(active, now_mono)
            
            return RateLimitResult(
                allowed=count < self._limit,
                remaining=max(0, self._limit - count),
                reset_at=reset_at,
                retry_after=retry if count >= self._limit else None,
            )
    
    async def consume(self, key: str, tokens: int = 1) -> RateLimitResult:
        """Record request(s) and check limit."""
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        async with self._lock:
            now_mono = time.monotonic()
            active = self._cleanup(key, now_mono)
            count = len(active)
            
            if count + tokens <= self._limit:
                if key not in self._requests:
                    self._evict_if_needed()
                    self._requests[key] = []
                self._requests[key].extend([now_mono] * tokens)
                self._requests.move_to_end(key)
                _, reset_at = self._retry_and_reset(self._requests[key], now_mono)
                
                return RateLimitResult(
                    allowed=True,
                    remaining=self._limit - len(self._requests[key]),
                    reset_at=reset_at,
                )
            else:
                retry, reset_at = self._retry_and_reset(active, now_mono)
                if not active and tokens > self._limit:
                    retry = self._window
                    reset_at = time.time() + self._window
                return RateLimitResult(
                    allowed=False,
                    remaining=0,
                    reset_at=reset_at,
                    retry_after=retry,
                )
    
    async def reset(self, key: str) -> None:
        """Clear all requests for a key."""
        async with self._lock:
            self._requests.pop(key, None)


class InMemoryRateLimiter(IRateLimiter):
    """
    Simple in-memory rate limiter.
    
    Fixed window counter using monotonic clock and bounded LRU key tracking.
    """
    
    def __init__(
        self,
        limit: int,
        window_seconds: float = 60.0,
        max_keys: int = 10_000,
    ):
        """
        Initialize the limiter.
        
        Args:
            limit: Max requests per window (must be > 0)
            window_seconds: Window size (must be > 0)
            max_keys: Maximum distinct keys tracked in memory (LRU eviction)
        """
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._limit = limit
        self._window = float(window_seconds)
        self._max_keys = max(1, max_keys)
        
        # key -> (count, window_end_monotonic)
        self._windows: "OrderedDict[str, tuple[int, float]]" = OrderedDict()
        self._lock = asyncio.Lock()

    def _evict_if_needed(self) -> None:
        while len(self._windows) >= self._max_keys:
            self._windows.popitem(last=False)

    def _get_window(self, key: str, now_mono: float, *, create: bool) -> tuple[int, float]:
        if key in self._windows:
            count, end_mono = self._windows[key]
            if now_mono >= end_mono:
                if create:
                    end_mono = now_mono + self._window
                    self._windows[key] = (0, end_mono)
                    self._windows.move_to_end(key)
                    return 0, end_mono
                del self._windows[key]
                return 0, now_mono + self._window
            if create:
                self._windows.move_to_end(key)
            return count, end_mono
        end_mono = now_mono + self._window
        if create:
            self._evict_if_needed()
            self._windows[key] = (0, end_mono)
        return 0, end_mono
    
    async def check(self, key: str) -> RateLimitResult:
        """Check without incrementing."""
        async with self._lock:
            now_mono = time.monotonic()
            count, end_mono = self._get_window(key, now_mono, create=False)
            remaining_sec = max(0.0, end_mono - now_mono)
            return RateLimitResult(
                allowed=count < self._limit,
                remaining=max(0, self._limit - count),
                reset_at=time.time() + remaining_sec,
                retry_after=remaining_sec if count >= self._limit else None,
            )
    
    async def consume(self, key: str, tokens: int = 1) -> RateLimitResult:
        """Increment counter and check."""
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        async with self._lock:
            now_mono = time.monotonic()
            count, end_mono = self._get_window(key, now_mono, create=True)
            remaining_sec = max(0.0, end_mono - now_mono)
            reset_at = time.time() + remaining_sec
            
            if count + tokens <= self._limit:
                new_count = count + tokens
                self._windows[key] = (new_count, end_mono)
                return RateLimitResult(
                    allowed=True,
                    remaining=self._limit - new_count,
                    reset_at=reset_at,
                )
            else:
                return RateLimitResult(
                    allowed=False,
                    remaining=0,
                    reset_at=reset_at,
                    retry_after=remaining_sec,
                )
    
    async def reset(self, key: str) -> None:
        """Reset counter for a key."""
        async with self._lock:
            self._windows.pop(key, None)

