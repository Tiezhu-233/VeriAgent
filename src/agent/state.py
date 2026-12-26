import re
from dataclasses import dataclass, field
from uuid import uuid4

from src.data.manifest import fingerprint
from src.data.records import ClaimInput
from src.observability.events import Events

from .budget import Budget
from .evidence import EvidenceStore


@dataclass
class AgentTurn:
    role: str
    content: str
    tool_call: dict | None = None
    tool_result: dict | None = None


@dataclass
class AgentEpisode:
    claim: str
    image_path: str | None = None
    turns: list = field(default_factory=list)
    verdict: str | None = None
    justification: str = ""
    confidence: float | None = None
    num_searches: int = 0
    finished: bool = False
    status: str = "failed"
    stop_reason: str = ""
    raw_prediction: str | None = None
    citations: list = field(default_factory=list)
    missing_facts: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    image_used: bool = False
    events: list = field(default_factory=list)
    run_id: str = ""
    evidence: list = field(default_factory=list)


@dataclass
class RunState:
    case: ClaimInput
    cfg: dict
    cancelled: object = lambda: False
    sink: object = None
    run_id: str = field(default_factory=lambda: uuid4().hex)
    phase: str = "PLAN"
    turns: list = field(default_factory=list)
    queries: set = field(default_factory=set)
    attempts: set = field(default_factory=set)
    history: set = field(default_factory=set)
    query_cache: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    focus: str = "main"
    gaps: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    successful_checks: int = 0
    followups: int = 0
    stalled: int = 0
    repairs: int = 0
    candidate: object = None
    candidate_call: int = 0
    image_used: bool = False
    last_error: str = ""
    stop_reason: str = ""
    feedback: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self):
        self.agent = self.cfg["agent"]
        self.mode = self.agent["verdict_prompt_style"]
        self.budget = Budget(self.cfg["budget"], self.agent["max_searches"], self.cancelled)
        self.events = Events(self.run_id, self.budget, self.sink)
        self.store = EvidenceStore(
            self.case.claim_id,
            self.case.as_of,
            self.cfg["rerank"] or self.cfg["query_engine"].get("rerank"),
        )

        self.store.require_date = self.cfg["retrieval"]["require_date"] or bool(
            re.search(r"\b(?:19|20)\d{2}\b", self.case.text)
        )
        self.images = (
            {}
            if self.cfg["input"]["image_policy"] == "disabled"
            else {
                "im" + fingerprint([self.case.claim_id, i])[:12]: path
                for i, path in enumerate(self.case.image_refs)
            }
        )
