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


def compact_artifact_refs(artifacts: list[ArtifactRef]) -> list[dict[str, Any]]:
    """Keep only prompt-useful artifact identifiers; host validates sha256/paths."""
    return [
        {
            "artifact_id": ref.artifact_id,
            "kind": ref.kind,
            "size_bytes": ref.size_bytes,
        }
        for ref in artifacts
    ]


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
        """Concise, native-text observation avoiding double JSON-escaping overhead."""
        header = f"Tool: {self.tool_name} | call_id={self.call_id} | status={self.status}"
        if self.truncated:
            header += " | truncated=true"
        lines: list[str] = [header]
        if self.error is not None:
            err_line = f"Error [{self.error.code}]: {self.error.message}"
            if self.error.details:
                err_line += " " + json.dumps(self.error.details, ensure_ascii=False, separators=(",", ":"))
            lines.append(err_line)

        out = self.output or {}
        if self.tool_name == "read_file" and "content" in out:
            path = out.get("path", "")
            start = out.get("start_line", 1)
            end = out.get("end_line", start)
            total = out.get("total_lines")
            span = f"{start}-{end}/{total}" if total is not None else f"{start}-{end}"
            lines.append(f"File: {path} (lines {span})")
            lines.append(str(out.get("content") or ""))
        elif self.tool_name == "edit_file" and "diff" in out:
            lines.append(
                f"Edited: {out.get('path', '')} "
                f"(replacements={out.get('replacements', 0)}, size_bytes={out.get('size_bytes', 0)})"
            )
            diff = str(out.get("diff") or "")
            if diff:
                lines.append(diff)
        elif self.tool_name == "write_file" and "path" in out:
            lines.append(
                f"Wrote: {out.get('path', '')} "
                f"(size_bytes={out.get('size_bytes', 0)}, replaced={bool(out.get('replaced'))})"
            )
        elif self.tool_name == "read_artifact" and "text" in out:
            lines.append(
                f"Artifact: {out.get('artifact_id', '')} "
                f"(offset={out.get('offset', 0)}/{out.get('total_chars', 0)}, has_more={bool(out.get('has_more'))})"
            )
            lines.append(str(out.get("text") or ""))
        elif self.tool_name == "load_skill" and isinstance(out.get("skill"), dict):
            skill = out["skill"]
            label = skill.get("id", "unknown")
            if skill.get("resource"):
                label += f" ({skill['resource']})"
            lines.append(f"Loaded skill: {label}")
            body = skill.get("content") if "content" in skill else skill.get("body", "")
            if body:
                lines.append(str(body))
        elif out:
            lines.append(json.dumps(out, ensure_ascii=False, separators=(",", ":")))

        if self.artifacts:
            lines.append(
                "Artifacts (use read_artifact for full output): "
                + json.dumps(compact_artifact_refs(self.artifacts), ensure_ascii=False, separators=(",", ":"))
            )
        return "\n".join(lines)
