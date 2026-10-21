"""Serializable contracts shared by built-in tools and future tool adapters."""

from __future__ import annotations

import json
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .artifact_store import ArtifactRef


class ToolModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ToolSpec(ToolModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    read_only: bool = False


class ToolCall(ToolModel):
    call_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    run_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolError(ToolModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class ToolResult(ToolModel):
    call_id: str
    tool_name: str
    status: Literal["success", "error", "timeout"]
    output: dict[str, Any] = Field(default_factory=dict)
    error: ToolError | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    duration_sec: float = Field(default=0.0, ge=0)
    truncated: bool = False

    @model_validator(mode="after")
    def consistent_error(self) -> ToolResult:
        if self.status == "success" and self.error is not None:
            raise ValueError("Successful tools cannot include an error")
        if self.status != "success" and self.error is None:
            raise ValueError("Failed tools must include an error")
        return self

    def observation(self) -> str:
        """A machine-readable observation including errors and artifact IDs."""
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False)
