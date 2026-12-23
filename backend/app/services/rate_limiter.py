import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    """Lightweight in-memory per-client rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(bucket[0] + self.window_seconds - now) + 1)
                return False, retry_after
            bucket.append(now)
            if len(self._hits) > 5000:
                stale_keys = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for stale in stale_keys:
                    self._hits.pop(stale, None)
            return True, 0
