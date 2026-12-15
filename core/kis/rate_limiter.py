"""
Per-account token-bucket rate limiter for KIS API (R8).
"""
from __future__ import annotations

import threading
import time
from typing import Dict, Tuple


class AccountRateLimiter:
    """Thread-safe minimum-interval rate limiter bound to a single KIS AppKey."""

    def __init__(self, calls_per_second: float = 5.0) -> None:
        self.min_interval = 1.0 / max(0.1, float(calls_per_second))
        self._lock = threading.Lock()
        self._last_call = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()


_REGISTRY_LOCK = threading.Lock()
_SHARED_LIMITERS: Dict[Tuple[str, bool], AccountRateLimiter] = {}


def get_shared_rate_limiter(app_key: str, is_mock: bool, calls_per_second: float) -> AccountRateLimiter:
    """Return a process-wide AccountRateLimiter shared across all KISClient instances for the same AppKey."""
    cleaned_key = str(app_key or "").strip()
    if not cleaned_key:
        return AccountRateLimiter(calls_per_second=calls_per_second)
    cache_key = (cleaned_key, bool(is_mock))
    with _REGISTRY_LOCK:
        limiter = _SHARED_LIMITERS.get(cache_key)
        if limiter is None:
            limiter = AccountRateLimiter(calls_per_second=calls_per_second)
            _SHARED_LIMITERS[cache_key] = limiter
        return limiter
