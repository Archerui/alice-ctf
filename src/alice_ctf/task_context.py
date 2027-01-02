"""Connect checkpoint state to knowledge loading and evidence-linked memory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from .context import ContextBuilder
from .environment import NC_RE, extract_targets_from_challenge, URL_RE
from .memory import MemoryArchive, MemoryManager, atomic_memory_write
from .persistence import RunManifest, executor_identity
from .state import RunState
from .tool_protocol import ToolCall, ToolResult

if TYPE_CHECKING:
    from .loop import AgentLoop


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def initialize_memory(loop: AgentLoop, manifest: RunManifest, *, import_archive: bool) -> None:
    state = loop.state
    if state.challenge_id is not None:
        return
    targets = extract_targets_from_challenge(loop.challenge)

    def without_targets(value: str) -> str:
        def normalize_url(match):
            parts = urlsplit(match.group(0))
            return urlunsplit((parts.scheme, "<target>", parts.path, parts.query, parts.fragment))
        value = URL_RE.sub(normalize_url, value)
        value = NC_RE.sub("nc <target> <port>", value)
        for target in sorted(targets, key=len, reverse=True):
            value = value.replace(target, "<target>")
        return value

    state.attachment_hashes = dict(manifest.attachments)
    state.challenge_id = _fingerprint({
        "directory": str(loop.challenge_dir), "name": loop.challenge.name,
        "category": loop.challenge.category.value,
        "description": without_targets(loop.challenge.description or ""),
        "hints": [without_targets(hint) for hint in loop.challenge.hints],
        "flag_format": loop.challenge.flag_format,
        "attachments": state.attachment_hashes,
    })
    state.environment_id = _fingerprint({
        "remote": loop.challenge.remote.as_prompt_value(), "targets": targets,
        "executor": executor_identity(loop.executor),
    })
    if import_archive:
        state.memory_items = [item.model_dump(mode="json") for item in MemoryArchive(
            loop.challenge_dir / ".alice" / "memory.json"
        ).load(challenge_id=state.challenge_id, environment_id=state.environment_id,
               attachment_hashes=state.attachment_hashes)]


def memory_manager(loop: AgentLoop) -> MemoryManager:
    state = loop.state
    if not state.challenge_id or not state.environment_id:
        raise ValueError("Task memory must be initialized before use")
    return MemoryManager(
        challenge_id=state.challenge_id, run_id=state.run_id,
        environment_id=state.environment_id, items=state.memory_items,
        known_calls=[record.call_id for record in state.tool_history],
        artifacts=state.artifacts, attachment_hashes=state.attachment_hashes,
    )


def build_context(
    loop: AgentLoop,
    *,
    include_frame: bool = False,
    exclude_auto_step: int | None = None,
) -> dict[str, Any]:
    return ContextBuilder().build(
        challenge=loop.challenge, plan=loop.current_plan, memory=memory_manager(loop),
        active_skills=list(loop.state.active_skills.values()),
        history=loop.state.history, last_observation=loop.state.last_observation,
        include_frame=include_frame, exclude_auto_step=exclude_auto_step,
    )


def observe_tool(loop: AgentLoop) -> None:
    """Apply a durable result in the same graph transaction as observation."""
    state = loop.state
    call, result = state.last_tool_call, state.last_tool_result
    if call is None or result is None:
        # Checkpoints from stage 2 did not retain the original ToolCall.
        return
    observe_tool_result(loop, call, result)


def observe_tool_result(loop: AgentLoop, call: ToolCall, result: ToolResult) -> None:
    """Apply one durable tool result to task memory and active knowledge."""
    state = loop.state
    if call.call_id != result.call_id:
        raise ValueError("Observation call and result disagree")
    manager = memory_manager(loop)
    if result.status == "success":
        if call.name in {"record_memory", "revise_memory"}:
            manager.apply_item(result.output["item"])
        elif call.name == "load_skill":
            payload = result.output["skill"]
            key = payload["id"] + (":" + payload["resource"] if payload.get("resource") else "")
            # Preserve insertion order for prefix-cache stability when refreshing a skill.
            state.active_skills[key] = payload
        elif call.name == "search_skills":
            state.knowledge_queries.append({
                "call_id": call.call_id, "tool": call.name,
                "query": call.arguments, "results": result.output["results"],
            })
    if call.name == "read_file":
        # Only attach original-file identity when the read workspace file still
        # matches that original. Commands may have changed it since copying.
        relative = str(call.arguments.get("path", "")).removeprefix("/work/")
        if relative in manager.attachment_hashes:
            path = loop.logger.work_dir / relative
            try:
                resolved = path.resolve(strict=True)
                resolved.relative_to(loop.logger.work_dir.resolve())
                if path.is_symlink() or not resolved.is_file():
                    raise ValueError("Not an original regular file")
                with resolved.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != manager.attachment_hashes[relative]:
                    manager.attachment_hashes.pop(relative)
            except (OSError, ValueError):
                manager.attachment_hashes.pop(relative)
    manager.observe(call, result, step=state.step)
    state.memory_items = manager.snapshot()


def export_committed_memory(loop: AgentLoop, payload: dict[str, Any]) -> None:
    """Export only a committed checkpoint, never the possibly failed node state."""
    state = RunState.model_validate(payload)
    if not state.challenge_id:
        return
    manifest = RunManifest.load(loop.logger.run_dir)
    if manifest.run_id != state.run_id or Path(manifest.challenge_dir).resolve() != loop.challenge_dir:
        raise ValueError("Cannot publish memory for a mismatched run")
    atomic_memory_write(loop.logger.run_dir / "memory.json", {
        "schema_version": 1, "run_id": state.run_id,
        "challenge_id": state.challenge_id, "environment_id": state.environment_id,
        "attachment_hashes": state.attachment_hashes, "items": state.memory_items,
    })
    MemoryArchive(loop.challenge_dir / ".alice" / "memory.json").merge(state.memory_items)
    loop.notebook.sync_memory(state.memory_items)
