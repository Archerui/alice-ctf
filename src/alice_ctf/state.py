"""Serializable graph state. state.json is an inspection copy of checkpoints."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .artifact_store import ArtifactRef
from .tool_protocol import ToolCall, ToolResult


class ToolRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    name: str
    phase: str
    step: int
    status: str
    artifact_ids: list[str] = Field(default_factory=list)


class RunState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    workspace_id: str
    challenge: dict[str, Any]
    phase: Literal["initializing", "planning", "solve", "finished"] = "initializing"
    status: str = "running"
    step: int = 0
    planning_step: int = 0
    plan: dict[str, Any] | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)
    planning_history: list[dict[str, Any]] = Field(default_factory=list)
    last_observation: str = ""
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    command_counts: dict[str, int] = Field(default_factory=dict)
    repeated_command_skips: int = 0
    passive_inspection_streak: int = 0
    live_protocol_seen: bool = False
    validated_candidate_revisions: list[tuple[str, int]] = Field(default_factory=list)
    pending_tool_call: ToolCall | None = None
    pending_tool_calls: list[ToolCall] = Field(default_factory=list)
    pending_tool_slots: list[dict[str, Any]] = Field(default_factory=list)
    last_tool_result: ToolResult | None = None
    last_tool_call: ToolCall | None = None
    last_tool_calls: list[ToolCall] = Field(default_factory=list)
    last_tool_results: list[ToolResult] = Field(default_factory=list)
    challenge_id: str | None = None
    environment_id: str | None = None
    attachment_hashes: dict[str, str] = Field(default_factory=dict)
    memory_items: list[dict[str, Any]] = Field(default_factory=list)
    active_skills: dict[str, dict[str, Any]] = Field(default_factory=dict)
    skill_catalog: list[dict[str, Any]] | None = None
    knowledge_queries: list[dict[str, Any]] = Field(default_factory=list)
    team_config: dict[str, Any] | None = None
    team_tasks: dict[str, dict[str, Any]] = Field(default_factory=dict)
    team_task_states: dict[str, str] = Field(default_factory=dict)
    team_results: dict[str, dict[str, Any]] = Field(default_factory=dict)
    team_verifications: dict[str, dict[str, Any]] = Field(default_factory=dict)
    team_verification_subjects: dict[str, list[str]] = Field(default_factory=dict)
    team_shared_facts: list[dict[str, Any]] = Field(default_factory=list)
    team_batch: list[str] = Field(default_factory=list)
    team_verifier_task: dict[str, Any] | None = None
    team_pending_results: list[dict[str, Any]] = Field(default_factory=list)
    team_remote_blocked: bool = False
    tool_history: list[ToolRecord] = Field(default_factory=list)
    artifacts: dict[str, ArtifactRef] = Field(default_factory=dict)
    flag: str | None = None
    stop_reason: str | None = None
    next_node: str = "initialize"
    pending_action: dict[str, Any] | None = None
    pending_messages: list[dict[str, Any]] = Field(default_factory=list)
    pending_plan: dict[str, Any] | None = None
    validation_candidates: list[str] = Field(default_factory=list)
    environment_issue_streak: int = 0
    environment_issue_reason: str | None = None
    finish_status: str | None = None
    finish_reason: str | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    initial_file_tree: str | None = None
    epoch_system_prompt: str | None = None
    epoch_anchor_message: str | None = None
    epoch_phase: str | None = None
    epoch_start_step: int = 0
    conversation_turns: list[dict[str, Any]] = Field(default_factory=list)
    compaction_count: int = 0
    last_assistant_response: str | None = None
    last_assistant_reasoning: str | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_case_cache(cls, value: Any) -> Any:
        # Early v1 checkpoints included this transient cache. Leave the graph's
        # input untouched and keep rejecting all other unknown fields.
        if isinstance(value, dict) and value.get("schema_version", 1) == 1 and "retrieved_cases" in value:
            value = value.copy()
            del value["retrieved_cases"]
        return value

    def save(self, path: Path) -> None:
        """Atomically publish a JSON snapshot; never expose a half-written state."""
        self.updated_at = datetime.now(UTC)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                handle.write(self.model_dump_json(indent=2))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "RunState":
        """Read a snapshot for inspection; this does not execute or resume tools."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
