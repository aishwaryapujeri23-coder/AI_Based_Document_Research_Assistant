"""Lightweight in-process request counters exposed by /metrics (reset on restart)."""

import threading
import time
from collections import defaultdict


class ProcessMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._count: dict[tuple[str, str], int] = defaultdict(int)
        self._total_ms: dict[tuple[str, str], float] = defaultdict(float)
        self._status: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def record(self, method: str, route: str, status: int, duration_ms: float) -> None:
        key = (method, route)
        with self._lock:
            self._count[key] += 1
            self._total_ms[key] += duration_ms
            self._status[key][f"{status // 100}xx"] += 1

    def snapshot(self) -> dict:
        with self._lock:
            routes = [
                {"method": m, "route": r, "requests": n, "avg_ms": round(self._total_ms[(m, r)] / n, 2),
                 "status_classes": dict(self._status[(m, r)])}
                for (m, r), n in sorted(self._count.items())
            ]
            return {"uptime_seconds": round(time.monotonic() - self._started, 1), "requests_total": sum(self._count.values()), "routes": routes}
