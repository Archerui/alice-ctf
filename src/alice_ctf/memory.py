"""Evidence-linked task memory; graph checkpoints remain the source of truth.

An observation says what a tool returned, not that every statement in that
output is true. Model-authored conclusions never become verified merely by
being written to memory. Archive files are reusable views, not checkpoints.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .artifact_store import ArtifactRef
from .tool_protocol import ToolCall, ToolResult


MemoryKind = Literal["fact", "hypothesis", "failed_attempt", "artifact"]
MemoryStatus = Literal["inferred", "reported", "observed", "verified", "rejected", "failed", "stale"]
MemoryScope = Literal["remote", "local", "challenge"]
ModelMemoryStatus = Literal["inferred", "reported", "rejected", "failed"]


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str | None = None
    artifact_id: str | None = None
    source_run_id: str | None = None
    artifact_sha256: str | None = None
    attachment_path: str | None = None
    attachment_sha256: str | None = None

    @model_validator(mode="after")
    def has_reference(self) -> "EvidenceRef":
        if not any((self.call_id, self.artifact_id, self.attachment_path)):
            raise ValueError("Evidence requires a call, artifact, or attachment reference")
        if bool(self.attachment_path) != bool(self.attachment_sha256):
            raise ValueError("Attachment evidence requires both path and SHA-256")
        return self


class MemoryRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    text: str
    status: MemoryStatus
    evidence: list[EvidenceRef] = Field(default_factory=list)
    reason: str
    step: int = 0


class MemoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: MemoryKind
    text: str = Field(min_length=1)
    status: MemoryStatus
    challenge_id: str
    run_id: str
    environment_id: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    step: int = Field(default=0, ge=0)
    scope: MemoryScope = "remote"
    origin: Literal["model", "tool", "verifier"] = "model"
    source_call_id: str
    revisions: list[MemoryRevision] = Field(default_factory=list)
    stale_reason: str | None = None


class RecordMemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: MemoryKind
    text: str = Field(min_length=1, max_length=16000)
    status: ModelMemoryStatus = "inferred"
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=50)
    tags: list[str] = Field(default_factory=list, max_length=30)
    scope: MemoryScope = "remote"


class ReviseMemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    memory_id: str
    reason: str = Field(min_length=1, max_length=4000)
    text: str | None = Field(default=None, min_length=1, max_length=16000)
    status: ModelMemoryStatus | None = None
    evidence: list[EvidenceRef] | None = Field(default=None, max_length=50)


class MemoryManager:
    """Rebuild this object from RunState on every graph-node hydration.

    Tool handlers must mutate a clone and return the resulting item; the
    graph's observe node applies that item after the durable tool ledger has
    recorded it. This makes tool replay independent of in-process mutation.
    """

    def __init__(
        self,
        *,
        challenge_id: str,
        run_id: str,
        environment_id: str,
        items: Iterable[MemoryItem | dict[str, Any]] = (),
        known_calls: Iterable[str] = (),
        artifacts: Mapping[str, ArtifactRef | dict[str, Any]] | None = None,
        attachment_hashes: Mapping[str, str] | None = None,
    ) -> None:
        self.challenge_id = challenge_id
        self.run_id = run_id
        self.environment_id = environment_id
        self.known_calls = set(known_calls)
        self.artifacts = {
            key: value if isinstance(value, ArtifactRef) else ArtifactRef.model_validate(value)
            for key, value in (artifacts or {}).items()
        }
        self.attachment_hashes = dict(attachment_hashes or {})
        self._items: dict[str, MemoryItem] = {}
        for item in items:
            self.apply_item(item)

    @property
    def items(self) -> list[MemoryItem]:
        return list(self._items.values())

    def snapshot(self) -> list[dict[str, Any]]:
        return [item.model_dump(mode="json") for item in self.items]

    def clone(self) -> "MemoryManager":
        return MemoryManager(
            challenge_id=self.challenge_id, run_id=self.run_id,
            environment_id=self.environment_id, items=self.snapshot(),
            known_calls=self.known_calls, artifacts=self.artifacts,
            attachment_hashes=self.attachment_hashes,
        )

    def apply_item(self, item: MemoryItem | dict[str, Any]) -> MemoryItem:
        value = MemoryItem.model_validate(item).model_copy(deep=True)
        if value.challenge_id != self.challenge_id:
            raise ValueError("Cannot import memory from another challenge")
        self._items[value.id] = value
        return value

    def record(
        self, *, call_id: str, kind: MemoryKind, text: str,
        status: ModelMemoryStatus = "inferred",
        evidence: list[EvidenceRef | dict[str, Any]] | None = None,
        tags: list[str] | None = None, scope: MemoryScope = "remote", step: int = 0,
    ) -> MemoryItem:
        arguments = RecordMemoryInput.model_validate({
            "kind": kind, "text": text, "status": status,
            "evidence": evidence or [], "tags": tags or [], "scope": scope,
        })
        refs = self._validate_evidence(arguments.evidence)
        if arguments.status == "reported" and not refs:
            raise ValueError("Reported memory requires existing evidence; use inferred for a hypothesis")
        if arguments.scope == "local" and not any(ref.attachment_path for ref in refs):
            raise ValueError("Local memory requires an original attachment path and SHA-256")
        scope = self._evidence_scope(arguments.scope, refs)
        item_id = stable_memory_id(self.run_id, call_id, "record")
        if item_id in self._items:
            return self._items[item_id]
        return self.apply_item(MemoryItem(
            id=item_id, kind=arguments.kind, text=arguments.text,
            status=arguments.status, challenge_id=self.challenge_id,
            run_id=self.run_id, environment_id=self.environment_id,
            evidence=refs, tags=arguments.tags, scope=scope,
            step=step, source_call_id=call_id,
        ))

    def revise(
        self, memory_id: str, *, call_id: str, reason: str,
        text: str | None = None, status: ModelMemoryStatus | None = None,
        evidence: list[EvidenceRef | dict[str, Any]] | None = None, step: int = 0,
    ) -> MemoryItem:
        arguments = ReviseMemoryInput.model_validate({
            "memory_id": memory_id, "reason": reason, "text": text,
            "status": status, "evidence": evidence,
        })
        if memory_id not in self._items:
            raise ValueError(f"Unknown memory ID: {memory_id}")
        item = self._items[memory_id].model_copy(deep=True)
        if any(revision.call_id == call_id for revision in item.revisions):
            return item
        refs = self._validate_evidence(arguments.evidence) if arguments.evidence is not None else None
        # Changing a tool observation creates a model interpretation, not a
        # fresh observation or verification. Keep original text in revisions.
        next_status = arguments.status or "inferred"
        next_evidence = refs if refs is not None else item.evidence
        if next_status == "reported" and not next_evidence:
            raise ValueError("Reported memory requires existing evidence")
        if item.scope == "local" and not any(ref.attachment_path for ref in next_evidence):
            raise ValueError("Local memory must retain original attachment evidence")
        item.revisions.append(MemoryRevision(
            call_id=call_id, text=item.text, status=item.status,
            evidence=item.evidence, reason=arguments.reason, step=step,
        ))
        item.text = arguments.text if arguments.text is not None else item.text
        item.status = next_status
        item.evidence = next_evidence
        item.scope = self._evidence_scope(item.scope, next_evidence)
        item.origin = "model"
        item.step = step
        # A conclusion from a previous run or environment cannot be refreshed
        # by merely editing its prose; record a new conclusion with new evidence.
        if item.run_id != self.run_id or item.environment_id != self.environment_id:
            item.status = "stale"
            item.stale_reason = "Historical memory was revised; record new evidence to revalidate it"
        return self.apply_item(item)

    def _evidence_scope(self, requested: MemoryScope, refs: list[EvidenceRef]) -> MemoryScope:
        """Evidence can shorten lifetime; a model label cannot make it broader."""
        if requested == "remote":
            return "remote"
        calls = {ref.call_id for ref in refs if ref.call_id}
        if not calls:
            return requested
        if requested == "challenge":
            # A dynamic observation is not invariant challenge metadata. The
            # model can still record generic unsupported hypotheses without
            # laundering a remote result into an environment-independent fact.
            return "remote"
        for call_id in calls:
            observations = [item for item in self.items if item.origin == "tool" and item.source_call_id == call_id]
            if not any(
                item.scope == "local"
                and any(ref.attachment_path and self.attachment_hashes.get(ref.attachment_path) == ref.attachment_sha256 for ref in item.evidence)
                for item in observations
            ):
                return "remote"
        return "local"

    def observe(self, call: ToolCall, result: ToolResult, *, step: int = 0) -> MemoryItem | None:
        if call.run_id != self.run_id or result.call_id != call.call_id:
            raise ValueError("Tool observation does not belong to this run/call")
        if result.status == "success" and call.name in {"record_memory", "revise_memory", "search_skills", "load_skill"}:
            return None
        self.known_calls.add(call.call_id)
        for ref in result.artifacts:
            self.artifacts[ref.artifact_id] = ref
        refs = [EvidenceRef(call_id=call.call_id, source_run_id=self.run_id)]
        refs.extend(EvidenceRef(
            call_id=call.call_id, source_run_id=self.run_id,
            artifact_id=ref.artifact_id, artifact_sha256=ref.sha256,
        ) for ref in result.artifacts)
        scope: MemoryScope = "remote"
        if call.name in {"read_file", "search_files", "list_files"}:
            scope = "local"
            path = str(call.arguments.get("path", ".")).removeprefix("/work/")
            if path in self.attachment_hashes:
                refs.append(EvidenceRef(
                    attachment_path=path, attachment_sha256=self.attachment_hashes[path],
                    source_run_id=self.run_id,
                ))
        failed = result.status != "success" or result.output.get("exit_code", 0) not in (0, None)
        detail = _summarize_tool_observation(call, result)
        return self.apply_item(MemoryItem(
            id=stable_memory_id(self.run_id, call.call_id, "observe"),
            kind="failed_attempt" if failed else "fact",
            text=f"Tool {call.name} returned {result.status}: {detail}",
            status="failed" if failed else "observed", origin="tool",
            challenge_id=self.challenge_id, run_id=self.run_id,
            environment_id=self.environment_id, evidence=refs, scope=scope,
            tags=[call.name], step=step, source_call_id=call.call_id,
        ))

    def _validate_evidence(self, evidence: list[EvidenceRef | dict[str, Any]]) -> list[EvidenceRef]:
        refs: list[EvidenceRef] = []
        for raw in evidence:
            ref = EvidenceRef.model_validate(raw)
            if ref.source_run_id not in (None, self.run_id):
                raise ValueError("New memory may reference evidence only from the current run")
            if ref.call_id and ref.call_id not in self.known_calls:
                raise ValueError(f"Unknown current-run evidence call: {ref.call_id}")
            updates: dict[str, Any] = {"source_run_id": self.run_id}
            if ref.artifact_id:
                artifact = self.artifacts.get(ref.artifact_id)
                if artifact is None:
                    raise ValueError(f"Unknown current-run evidence artifact: {ref.artifact_id}")
                if ref.call_id and artifact.source_call_id != ref.call_id:
                    raise ValueError("Artifact evidence does not belong to the referenced call")
                if ref.artifact_sha256 and artifact.sha256 != ref.artifact_sha256:
                    raise ValueError("Artifact evidence SHA-256 does not match")
                updates.update(call_id=artifact.source_call_id, artifact_sha256=artifact.sha256)
            if ref.attachment_path:
                if self.attachment_hashes.get(ref.attachment_path) != ref.attachment_sha256:
                    raise ValueError("Attachment evidence is not in the current attachment manifest")
            refs.append(ref.model_copy(update=updates))
        return refs


class MemoryArchive:
    """Atomic, challenge-local cross-run memory view; never used for resume."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(
        self, *, challenge_id: str, environment_id: str,
        attachment_hashes: Mapping[str, str] | None = None,
    ) -> list[MemoryItem]:
        attachments = dict(attachment_hashes or {})
        imported: list[MemoryItem] = []
        for item in self._read():
            if item.challenge_id != challenge_id:
                continue
            if item.scope == "remote" and item.environment_id != environment_id:
                item.status = "stale"
                item.stale_reason = "Remote environment changed; original observations require revalidation"
            elif item.scope == "local":
                sources = [ref for ref in item.evidence if ref.attachment_path]
                if not sources or any(attachments.get(ref.attachment_path or "") != ref.attachment_sha256 for ref in sources):
                    item.status = "stale"
                    item.stale_reason = "Original attachment evidence is missing or changed"
            imported.append(item)
        return imported

    def merge(self, items: Iterable[MemoryItem | dict[str, Any]]) -> None:
        # Separate runs can finish concurrently. Lock read/merge/publication,
        # while retaining atomic replacement for lock-free view readers.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_name(f".{self.path.name}.lock")
        lock_fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            values = {item.id: item for item in self._read()}
            for raw in items:
                item = MemoryItem.model_validate(raw)
                previous = values.get(item.id)
                # Imported memory may be a stale view or an older checkpoint.
                # Neither may overwrite a later explicit revision. Equal
                # revision counts keep the already published source record;
                # this also prevents environment-local staleness from being
                # written back onto otherwise unchanged source evidence.
                if previous is None or len(item.revisions) > len(previous.revisions):
                    values[item.id] = item
            atomic_memory_write(self.path, {"schema_version": 1, "items": [
                item.model_dump(mode="json") for item in values.values()
            ]})
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def _read(self) -> list[MemoryItem]:
        if self.path.is_symlink():
            raise ValueError("Memory archive cannot be a symlink")
        if not self.path.exists():
            return []
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or not isinstance(payload.get("items"), list):
            raise ValueError("Invalid task memory archive")
        return [MemoryItem.model_validate(raw) for raw in payload["items"]]


def stable_memory_id(run_id: str, call_id: str, intent: str) -> str:
    return "mem_" + hashlib.sha256(f"{run_id}\0{call_id}\0{intent}".encode()).hexdigest()[:24]


MAX_TOOL_OBSERVATION_MEMORY_CHARS = 1200


def _clip_head_tail(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    if max_chars <= 40:
        return text[:max_chars]
    marker = " ...[excerpt]... "
    keep = max_chars - len(marker)
    head = keep // 2
    tail = keep - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()


def _summarize_tool_observation(
    call: ToolCall,
    result: ToolResult,
    max_chars: int = MAX_TOOL_OBSERVATION_MEMORY_CHARS,
) -> str:
    """Keep tool memory entries indexed and concise; full text lives in artifacts."""
    output = result.output if isinstance(result.output, dict) else {}
    parts: list[str] = []
    if result.error:
        parts.append(result.error.message)

    name = call.name
    if name == "run_command":
        command = output.get("command") or call.arguments.get("command") or ""
        if command:
            parts.append(f"cmd={_clip_head_tail(' '.join(str(command).split()), 180)}")
        if "exit_code" in output:
            parts.append(f"exit={output['exit_code']}")
        if output.get("timed_out"):
            parts.append("timed_out=true")
        stdout = str(output.get("stdout") or "").strip()
        stderr = str(output.get("stderr") or "").strip()
        if stdout:
            parts.append(f"stdout={_clip_head_tail(stdout, 500)}")
        if stderr:
            parts.append(f"stderr={_clip_head_tail(stderr, 300)}")
        artifact_ids = [
            f"{label}={output[key]}"
            for label, key in (("stdout_artifact", "stdout_artifact_id"), ("stderr_artifact", "stderr_artifact_id"))
            if output.get(key)
        ]
        if artifact_ids:
            parts.append(" ".join(artifact_ids))
    elif name == "read_file":
        path = output.get("path") or call.arguments.get("path") or ""
        if path:
            parts.append(f"path={path}")
        if "start_line" in output and "end_line" in output:
            total = output.get("total_lines")
            span = f"{output['start_line']}-{output['end_line']}"
            parts.append(f"lines={span}/{total}" if total is not None else f"lines={span}")
        body = output.get("content") if "content" in output else output.get("text")
        if body:
            parts.append(f"preview={_clip_head_tail(str(body), 350)}")
        if output.get("content_artifact_id"):
            parts.append(f"artifact={output['content_artifact_id']}")
    elif name == "write_file":
        path = output.get("path") or call.arguments.get("path") or ""
        if path:
            parts.append(f"path={path}")
        if "size_bytes" in output:
            parts.append(f"size_bytes={output['size_bytes']}")
        if "replaced" in output:
            parts.append(f"replaced={str(bool(output['replaced'])).lower()}")
        if output.get("artifact_id"):
            parts.append(f"artifact={output['artifact_id']}")
    elif name == "edit_file":
        path = output.get("path") or call.arguments.get("path") or ""
        if path:
            parts.append(f"path={path}")
        if "replacements" in output:
            parts.append(f"replacements={output['replacements']}")
        if "size_bytes" in output:
            parts.append(f"size_bytes={output['size_bytes']}")
        if output.get("artifact_id"):
            parts.append(f"artifact={output['artifact_id']}")
    elif name == "list_files":
        path = output.get("path") or call.arguments.get("path") or "."
        entries = output.get("entries")
        parts.append(f"path={path}")
        if isinstance(entries, list):
            sample = ", ".join(
                str(entry.get("path", "")) for entry in entries[:10] if isinstance(entry, dict)
            )
            parts.append(f"entries={len(entries)}")
            if sample:
                parts.append(f"sample=[{sample}]")
        if output.get("truncated"):
            parts.append("truncated=true")
        if output.get("output_artifact_id"):
            parts.append(f"artifact={output['output_artifact_id']}")
    elif name == "search_files":
        query = output.get("query") or call.arguments.get("query") or ""
        matches = output.get("matches")
        if query:
            parts.append(f"query={_clip_head_tail(str(query), 120)}")
        if isinstance(matches, list):
            parts.append(f"matches={len(matches)}")
            sample = "; ".join(
                f"{m.get('path')}:{m.get('line_number')}:{_clip_head_tail(str(m.get('text', '')), 70)}"
                for m in matches[:5]
                if isinstance(m, dict)
            )
            if sample:
                parts.append(f"sample=[{sample}]")
        if output.get("truncated"):
            parts.append("truncated=true")
        if output.get("output_artifact_id"):
            parts.append(f"artifact={output['output_artifact_id']}")
    elif name == "read_artifact":
        if output.get("artifact_id"):
            parts.append(f"artifact={output['artifact_id']}")
        if "offset" in output and "total_chars" in output:
            parts.append(f"offset={output['offset']}/{output['total_chars']}")
        if output.get("text"):
            parts.append(f"preview={_clip_head_tail(str(output['text']), 400)}")
    elif not result.error and output:
        parts.append(json.dumps(output, ensure_ascii=False, sort_keys=True))

    summary = "; ".join(part for part in parts if part) or "(no output)"
    if len(summary) > max_chars:
        suffix = "\n[observation excerpt; read referenced artifacts for complete output]"
        summary = _clip_head_tail(summary, max(120, max_chars - len(suffix))) + suffix
    return summary


def atomic_memory_write(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError("Memory view cannot be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
