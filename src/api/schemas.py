from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = Field(min_length=1, max_length=2048)
    image_id: str | None = Field(default=None, pattern="^[0-9a-f]{32}$")
    as_of: date | None = None
    mode: Literal["react", "direct", "react_rag", "single_rag", "no_retrieval"] = "react_rag"
