import threading, time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    """In-memory, per client key. One API process: fine for this stage. Behind a proxy, key on the trusted client IP."""

    def __init__(self, limit: int, window_s: float):
        self.limit, self.window = limit, window_s
        self.hits = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str):
        """Returns (allowed, retry_after_seconds)."""
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False, max(1, int(self.window - (now - q[0])) + 1)
            q.append(now)
            return True, 0
