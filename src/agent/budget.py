import time
from collections import Counter
from threading import Lock

from src.utils.config_loader import BudgetSettings


class Stop(Exception):
    """Stable codes only. Provider exceptions may contain sensitive data."""


class Budget:
    def __init__(self, limits=None, max_searches=8, cancelled=lambda: False):
        self.config = BudgetSettings.model_validate(limits or {}).model_dump()
        self.ceilings = {
            k[4:]: v
            for k, v in self.config.items()
            if k.startswith("max_") and not k.endswith("per_call")
        }
        self.ceilings["search_actions"] = max_searches
        self.used = Counter(
            dict.fromkeys([*self.ceilings, "expanded_queries", "cache_hits", "new_sources"], 0)
        )
        self.start = time.perf_counter()
        self.deadline = self.start + self.config["deadline_s"]
        self.cancelled = cancelled
        self.lock = Lock()

    def remaining(self):
        return max(0.0, self.deadline - time.perf_counter())

    def check(self):
        if self.cancelled():
            raise Stop("cancel_requested")
        if not self.remaining():
            raise Stop("deadline_exceeded")

    def reserve(self, key):
        with self.lock:
            self.check()
            if key in self.ceilings and self.used[key] >= self.ceilings[key]:
                raise Stop("budget_exhausted")
            self.used[key] += 1
            return self.used[key]

    def left(self):
        with self.lock:
            return {key: n - self.used[key] for key, n in self.ceilings.items()}

    def backoff(self, n):
        end = time.perf_counter() + min(2, self.config["backoff_s"] * 2**n)
        while (delay := end - time.perf_counter()) > 0:
            self.check()
            time.sleep(min(0.05, delay, self.remaining()))
