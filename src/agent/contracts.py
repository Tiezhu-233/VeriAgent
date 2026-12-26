from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.data.labels import normalize_label

Text = Annotated[str, Field(min_length=1, max_length=4096)]


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Search(Contract):
    query: Text
    num_results: int = Field(default=5, ge=1, le=10)
    subclaim_id: Text = "main"
    missing_fact: str = ""


class Fetch(Contract):
    source_id: Text | None = None
    url: Text | None = None
    subclaim_id: Text = "main"

    @model_validator(mode="after")
    def single_target(self):
        if bool(self.source_id) == bool(self.url):
            raise ValueError("one target required")
        return self


class VerifyImage(Contract):
    image_id: Text | None = None
    focus: Text
    subclaim_id: Text = "main"


class Citation(Contract):
    evidence_id: Text
    quote: Text
    subclaim_id: Text = "main"


class VerdictCandidate(Contract):
    verdict: Literal["True", "False", "Mixture", "Unverifiable"]
    justification: Text
    confidence: float | None = Field(None, ge=0, le=1)
    citations: list[Citation] = Field(default_factory=list, max_length=20)
    missing_facts: list[Text] = Field(default_factory=list)
    subclaim_id: Text = "main"
    conflict_resolution: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def canonical(cls, value):
        return normalize_label(value)


class RequestEvidence(Contract):
    subclaim_id: Text = "main"
    missing_fact: Text
    queries: list[Text] = Field(default_factory=list, max_length=3)


PARAMETERS = {
    "web_search": Search,
    "fetch_page_content": Fetch,
    "verify_image": VerifyImage,
    "submit_verdict": VerdictCandidate,
}
TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": model.model_json_schema()}}
    for name, model in PARAMETERS.items()
]


class Action(Contract):
    name: Literal[
        "web_search", "fetch_page_content", "verify_image", "submit_verdict", "needs_more_info"
    ]
    arguments: dict
    source: Literal["json", "legacy", "text", "scheduler"] = "json"

    @model_validator(mode="after")
    def validate_args(self):
        schema = PARAMETERS.get(self.name, RequestEvidence)
        self.arguments = schema.model_validate(self.arguments).model_dump(exclude_none=True)
        return self


class ToolResult(Contract):
    tool_name: str
    success: bool
    data: Any = None
    error: str = ""
    new_evidence: int = 0
