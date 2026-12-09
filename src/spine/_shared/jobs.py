"""Definitions validated by both workflow clients and the service."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from croniter import croniter
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_MAX_PIECES = 12
DEFAULT_MAX_ATTEMPTS = 2


class BundleTool(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    summary: str = Field(min_length=1)


class BundleRecord(BaseModel):
    """A-084: what save read from a bundle folder; recorded on the job, never authored."""

    model_config = ConfigDict(extra="forbid")

    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    tools: list[BundleTool] = []
    keys: list[str] = []


class WorkflowDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    folder: str = Field(min_length=1)
    model_policy: str = Field(min_length=1)
    tools: Literal["pydantic", "none"] = "pydantic"
    memory_scope: Literal["workspace", "none"] = "workspace"
    budget_usd: Decimal = Field(gt=0)
    exit_condition: str = Field(min_length=1)
    request_timeout_seconds: int | None = Field(default=None, gt=0, exclude_if=lambda v: v is None)
    max_pieces: int = Field(default=DEFAULT_MAX_PIECES, gt=0)
    max_attempts: int = Field(default=DEFAULT_MAX_ATTEMPTS, gt=0)
    cron: str | None = None
    trigger: Literal["file", "queue", "palace"] | None = None
    trigger_path: str | None = None
    allow: list[str] = []
    bundle: BundleRecord | None = None

    def check_request_scope(self) -> None:
        if self.request_timeout_seconds:
            if self.memory_scope != "none":
                raise ValueError(
                    "Set memory_scope to none. Unattended requests cannot pause for memory review."
                )
            if self.allow or self.bundle:
                raise ValueError(
                    "Text-only requests cannot use unattended wall grants or a tool bundle."
                )

    @field_validator("allow")
    @classmethod
    def boundary_classes(cls, value: list[str]) -> list[str]:
        for wall in value:
            if wall not in {"remote", "credentials"} and not wall.startswith("workspace:/"):
                raise ValueError(
                    'allow names "remote", "credentials" or "workspace:<absolute folder>".'
                )
        return value

    @field_validator("name", "prompt", "folder", "model_policy", "exit_condition")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Workflow fields cannot be blank.")
        return value

    @field_validator("cron")
    @classmethod
    def cron_line(cls, value: str | None) -> str | None:
        if value is not None:
            if len(value.split()) != 5 or not croniter.is_valid(value):
                raise ValueError("Use a five-field cron line in UTC.")
            croniter(value, datetime.now(UTC)).get_next(datetime)
        return value

    @model_validator(mode="after")
    def schedule_shape(self):
        if self.request_timeout_seconds and (self.cron or self.trigger):
            raise ValueError("A request workflow starts when its input arrives.")
        if self.cron and self.trigger:
            raise ValueError("Choose a cron line or an event trigger.")
        if (self.trigger == "file") != bool(self.trigger_path):
            raise ValueError("A file trigger requires its file path.")
        return self
