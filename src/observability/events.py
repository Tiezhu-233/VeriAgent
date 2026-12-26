import time
from threading import Lock


class Events:
    def __init__(self, run_id, budget, sink=None):
        self.run_id = run_id
        self.budget = budget
        self.sink = sink
        self.items = []
        self.lock = Lock()

    def emit(
        self,
        event_type,
        tool="",
        outcome="ok",
        error_code="",
        evidence_ids=(),
        start=None,
        parent_id=None,
        **metadata,
    ):
        with self.lock:
            event = dict(
                run_id=self.run_id,
                step=len(self.items) + 1,
                parent_id=parent_id,
                event_type=event_type,
                tool=tool,
                duration_ms=round(1000 * (time.perf_counter() - start), 3) if start else 0,
                outcome=outcome,
                error_code=error_code,
                evidence_ids=list(evidence_ids),
                budget_left=self.budget.left(),
                **metadata,
            )
            self.items.append(event)
            if self.sink:
                self.sink(event)
            return event["step"]
