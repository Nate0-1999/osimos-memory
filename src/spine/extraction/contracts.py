"""A segment from a host, or a reference to a stored conversation."""

from typing import Any, Literal
from uuid import UUID

from pydantic import Field, model_validator

from spine.contracts import ContractModel
from spine.ids import conversation_id
from spine.queue.contracts import ExtractionResponse


class SegmentMessage(ContractModel):
    id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    text: str
    location: str | None = None
    image: dict[str, Any] | None = None
    events: list[dict[str, Any]] | None = None


class ConversationExtraction(ContractModel):
    principal_id: str = Field(min_length=1)
    host: str = Field(min_length=1)
    thread: str = Field(min_length=1)
    reason: Literal["close", "idle", "compaction"]
    messages: list[SegmentMessage] | None = None
    tail: str | None = None
    machine_id: str | None = None
    project_key: str | None = None
    location: str | None = None
    instructions: str | None = None
    fallback_instructions: str | None = None
    manual_instructions: bool = False
    memory_size: int | None = Field(default=None, gt=0)
    clarification: str | None = None

    @model_validator(mode="after")
    def unique_ids(self):
        if self.host == "harness":
            UUID(self.thread)
        ids = [m.id for m in self.messages or []]
        if len(ids) != len(set(ids)):
            raise ValueError("Message IDs must identify distinct messages in a segment.")
        return self

    @property
    def thread_id(self) -> UUID:
        return conversation_id(self.principal_id, self.host, self.thread)


class ConversationResult(ExtractionResponse):
    thread: str
    tail: str | None
    working_summary: str = ""
    open_loops: list[str] = Field(default_factory=list)
    already_extracted: bool = False
    facts: list[dict[str, Any]] = Field(default_factory=list)
    policy: dict[str, Any] | None = None
    model: str | None = None
    fallback_from: str | None = None
