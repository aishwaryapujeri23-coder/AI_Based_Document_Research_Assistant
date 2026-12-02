"""In-memory sliding-window rate limiter (per process; use Redis or a gateway to share limits across replicas)."""

import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Request

from app.core.exceptions import RateLimitedError

_MAX_KEYS = 10_000


class SlidingWindowRateLimiter:
    def __init__(self, limit: int, window_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window, self._clock = limit, window_seconds, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> int | None:
        """Record a hit. Returns None if allowed, else the seconds until the client may retry."""
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(1, int(hits[0] + self.window - now) + 1)
            hits.append(now)
            if len(self._hits) > _MAX_KEYS:  # bound memory under key-churn attacks
                self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > now - self.window}
            return None


def client_key(request: Request, trust_proxy_headers: bool) -> str:
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


def rate_limit(name: str) -> Callable[[Request], None]:
    """FastAPI dependency factory: limiters live on app.state so tests/ops can configure them."""

    def dependency(request: Request) -> None:
        limiter: SlidingWindowRateLimiter = request.app.state.limiters[name]
        retry_after = limiter.check(f"{name}:{client_key(request, request.app.state.settings.trust_proxy_headers)}")
        if retry_after is not None:
            raise RateLimitedError(retry_after)

    return dependency
