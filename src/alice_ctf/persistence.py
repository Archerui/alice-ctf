"""Durable tool execution records and conservative run environment checks.

A graph checkpoint and an external tool effect cannot be committed together.
Completed ledger entries are replayable; an entry left running requires review.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .artifact_store import ArtifactRef, ArtifactStore
from .files import EXCLUDED_NAMES
from .model_interface import get_api_style, get_base_url
from .schema import Challenge, load_challenge
from .tool_protocol import ToolCall, ToolResult


class UncertainToolExecution(RuntimeError):
    """The process stopped after dispatch but before recording its outcome."""

    def __init__(self, call_id: str) -> None:
        self.call_id = call_id
        super().__init__(
            f"Tool call {call_id} was started without a recorded result. "
            "Its external effects are unknown; inspect the workspace and target "
            "before starting a new run. It will not be automatically repeated."
        )


class ToolCallConflictError(ValueError):
    """A stable call ID was reused with different arguments or ownership."""


class RunLockedError(RuntimeError):
    pass


class EnvironmentMismatchError(RuntimeError):
    pass


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_artifacts(run_dir: Path, refs: Iterable[ArtifactRef]) -> None:
    """Check saved provenance against the manifest and the complete file digest."""
    references = list(refs)
    if not references:
        return
    try:
        store = ArtifactStore(run_dir)
        for ref in references:
            if store.get(ref.artifact_id) != ref:
                raise ValueError(f"Artifact metadata changed: {ref.artifact_id}")
            store.read_text(ref.artifact_id, limit=0)
    except (OSError, ValueError, KeyError) as exc:
        raise EnvironmentMismatchError(f"Saved artifact evidence is unavailable or changed: {exc}") from exc


class ExecutionLedger:
    """SQLite records persist independently of the graph's checkpointer."""

    def __init__(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "executions.sqlite"
        self._lock = threading.Lock()
        with self._connection() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS tool_executions ("
                "call_id TEXT PRIMARY KEY, call_json TEXT NOT NULL, "
                "status TEXT NOT NULL CHECK(status IN ('prepared', 'running', 'completed')), "
                "result_json TEXT, "
                "CHECK ((status = 'completed') = (result_json IS NOT NULL)))"
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA synchronous=FULL")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _prepare(self, connection: sqlite3.Connection, call: ToolCall) -> sqlite3.Row:
        call_json = _canonical(call.model_dump(mode="json"))
        connection.execute(
            "INSERT OR IGNORE INTO tool_executions(call_id, call_json, status) "
            "VALUES (?, ?, 'prepared')",
            (call.call_id, call_json),
        )
        row = connection.execute(
            "SELECT * FROM tool_executions WHERE call_id = ?", (call.call_id,)
        ).fetchone()
        if row["call_json"] != call_json:
            raise ToolCallConflictError(f"Tool call {call.call_id} does not match its recorded request")
        return row

    def prepare(self, call: ToolCall) -> None:
        """Record intent without dispatching; such an entry is safe to execute."""
        with self._lock:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                self._prepare(connection, call)

    def execute(self, call: ToolCall, execute_callback: Callable[[], ToolResult]) -> ToolResult:
        with self._lock:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = self._prepare(connection, call)
                if row["status"] == "completed":
                    result = ToolResult.model_validate_json(row["result_json"])
                    validate_artifacts(self.path.parent, result.artifacts)
                    return result
                if row["status"] == "running":
                    raise UncertainToolExecution(call.call_id)
                connection.execute(
                    "UPDATE tool_executions SET status = 'running' WHERE call_id = ?", (call.call_id,)
                )

        # Exceptions (including KeyboardInterrupt) intentionally leave 'running'.
        result = execute_callback()
        if not isinstance(result, ToolResult):
            raise TypeError("Tool execution must return ToolResult")
        if result.call_id != call.call_id or result.tool_name != call.name:
            raise ToolCallConflictError("Tool result does not match the dispatched call")
        with self._lock:
            with self._connection() as connection:
                connection.execute(
                    "UPDATE tool_executions SET status = 'completed', result_json = ? WHERE call_id = ?",
                    (result.model_dump_json(), call.call_id),
                )
        return result

    def status(self, call_id: str) -> str | None:
        with self._lock:
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT status FROM tool_executions WHERE call_id = ?", (call_id,)
                ).fetchone()
        return row["status"] if row else None


class RunLock:
    """An advisory process lock held for the entire execution of one run."""

    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir / ".run.lock"
        self._fd: int | None = None

    def __enter__(self) -> RunLock:
        if self._fd is not None:
            raise RunLockedError("This run lock is already held")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise RunLockedError(f"Run is already active: {self.path.parent}") from exc
        except BaseException:
            os.close(fd)
            raise
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def __exit__(self, *_args: Any) -> None:
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
        # Never unlink: another process may already be waiting on this inode.


def _challenge_config(challenge: Challenge) -> dict[str, Any]:
    result = challenge.model_dump(mode="json")
    # Challenge deliberately excludes this field from prompts, not persistence.
    result["flag_regex"] = challenge.flag_regex
    return result


def _model_identity(challenge: Challenge) -> dict[str, Any]:
    """Resolve the selected provider without reading or persisting credentials."""
    model = challenge.model
    return {
        "provider": model.name,
        "api_model": model.api_model,
        "api_style": get_api_style(model.name),
        "reasoning_effort": model.reasoning_effort,
        "temperature": model.temperature,
        # A configured URL can contain credentials; retain only a fingerprint.
        "base_url_sha256": hashlib.sha256(
            (get_base_url(model.name) or "").encode("utf-8")
        ).hexdigest(),
    }


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def executor_identity(executor: Any) -> dict[str, Any]:
    """Custom executors may expose credential-free persistence_identity()."""
    identity = {
        "type": f"{type(executor).__module__}.{type(executor).__qualname__}",
    }
    provider = getattr(executor, "persistence_identity", None)
    if provider is not None:
        identity["configuration"] = provider()
    elif hasattr(executor, "image_name"):
        identity["image_name"] = str(executor.image_name)
    return identity


def _attachments(challenge_dir: Path, run_dir: Path, source_schema_path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for root, directories, filenames in os.walk(challenge_dir, followlinks=False):
        root_path = Path(root)
        directories[:] = sorted(
            name for name in directories
            if name not in EXCLUDED_NAMES and root_path / name != run_dir
        )
        for name in directories:
            if (root_path / name).is_symlink():
                raise EnvironmentMismatchError(f"Attachment directory is a symlink: {root_path / name}")
        for name in sorted(filenames):
            path = root_path / name
            if name in EXCLUDED_NAMES or path == source_schema_path:
                continue
            if path == challenge_dir / "writeup.md":
                continue
            if path.is_symlink() or not path.is_file():
                raise EnvironmentMismatchError(f"Attachment is not a regular file: {path}")
            result[path.relative_to(challenge_dir).as_posix()] = _digest_file(path)
    return result


class RunManifest(BaseModel):
    """Immutable run inputs; mutable work files are preserved, not recopied.

    Only files present at capture are checked later. New files in the challenge
    directory are ignored and are not imported into the resumed workspace.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    run_dir: str
    challenge_dir: str
    work_dir: str
    challenge: dict[str, Any]
    model_identity: dict[str, Any]
    source_schema_path: str
    source_schema_sha256: str | None = None
    source_challenge: dict[str, Any] | None = None
    attachments: dict[str, str] = Field(default_factory=dict)
    executor_identity: dict[str, Any]
    executor_bound: bool = False
    language: Literal["en", "zh"]
    planning_steps: int
    team_config: dict[str, Any] | None = None

    @classmethod
    def create(
        cls, *, run_dir: Path, run_id: str, challenge: Challenge,
        challenge_dir: Path, work_dir: Path, executor: Any, language: str,
        planning_steps: int, source_schema_path: Path | None = None,
        team_config: dict[str, Any] | None = None,
    ) -> RunManifest:
        if work_dir.is_symlink() or not work_dir.is_dir():
            raise EnvironmentMismatchError("Run workspace must exist and must not be a symlink")
        run_dir, challenge_dir, work_dir = run_dir.resolve(), challenge_dir.resolve(), work_dir.resolve()
        schema_path = (source_schema_path or challenge_dir / "challenge.yml").absolute()
        manifest = cls(
            run_id=run_id, run_dir=str(run_dir), challenge_dir=str(challenge_dir),
            work_dir=str(work_dir), challenge=_challenge_config(challenge),
            model_identity=_model_identity(challenge),
            source_schema_path=str(schema_path),
            source_schema_sha256=_digest_file(schema_path) if schema_path.exists() else None,
            source_challenge=(
                _challenge_config(load_challenge(challenge_dir, schema_path))
                if schema_path.exists() else None
            ),
            attachments=_attachments(challenge_dir, run_dir, schema_path),
            executor_identity=executor_identity(executor), language=language,
            planning_steps=planning_steps,
            team_config=team_config,
        )
        manifest.save()
        return manifest

    def save(self) -> None:
        destination = Path(self.run_dir) / "manifest.json"
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                handle.write(self.model_dump_json(indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, run_dir: Path) -> RunManifest:
        manifest = cls.model_validate_json((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if run_dir.resolve() != Path(manifest.run_dir):
            raise EnvironmentMismatchError("Run directory moved since its manifest was saved")
        return manifest

    def bind_executor(self, executor: Any) -> None:
        """Freeze the resolved image identity immediately before first dispatch."""
        identity = executor_identity(executor)
        previous = self.executor_identity.get("configuration", {})
        current = identity.get("configuration", {})
        if "image_id" in current and current["image_id"] is None:
            raise EnvironmentMismatchError("Cannot bind executor: sandbox image identity is unresolved")
        if not self.executor_bound and "image_id" in previous:
            allowed = dict(self.executor_identity)
            allowed["configuration"] = {**previous, "image_id": current.get("image_id"),
                                        "image_context_hash": current.get("image_context_hash")}
            if allowed != identity:
                raise EnvironmentMismatchError("Executor configuration changed before dispatch")
            self.executor_identity = identity
            self.executor_bound = True
            self.save()
        elif identity != self.executor_identity:
            raise EnvironmentMismatchError("Executor identity changed before dispatch")
        elif not self.executor_bound:
            self.executor_bound = True
            self.save()

    def validate(
        self, *, executor: Any, challenge: Challenge | None = None,
        challenge_dir: Path | None = None, work_dir: Path | None = None,
        language: str | None = None, planning_steps: int | None = None,
    ) -> None:
        for label, supplied, recorded in (
            ("Challenge directory", challenge_dir, self.challenge_dir),
            ("Workspace", work_dir, self.work_dir),
        ):
            candidate = supplied if supplied is not None else Path(recorded)
            if candidate.is_symlink() or not candidate.is_dir() or candidate.resolve() != Path(recorded):
                raise EnvironmentMismatchError(f"{label} is missing or its path changed")
        if challenge is not None and _challenge_config(challenge) != self.challenge:
            raise EnvironmentMismatchError("Effective challenge configuration changed")
        if _model_identity(challenge or Challenge.model_validate(self.challenge)) != self.model_identity:
            raise EnvironmentMismatchError("Resolved model provider configuration changed")
        if language is not None and language != self.language:
            raise EnvironmentMismatchError("Run language changed")
        if planning_steps is not None and planning_steps != self.planning_steps:
            raise EnvironmentMismatchError("Planning step limit changed")
        schema_path = Path(self.source_schema_path)
        current_schema_hash = _digest_file(schema_path) if schema_path.is_file() else None
        if current_schema_hash != self.source_schema_sha256:
            raise EnvironmentMismatchError("Source challenge configuration changed (including remote settings)")
        base = Path(self.challenge_dir)
        for relative, digest in self.attachments.items():
            path = base / relative
            if path.is_symlink() or not path.is_file() or path.resolve().is_relative_to(base) is False:
                raise EnvironmentMismatchError(f"Original attachment missing or redirected: {relative}")
            if _digest_file(path) != digest:
                raise EnvironmentMismatchError(f"Original attachment changed: {relative}")
        current_identity = executor_identity(executor)
        previous = self.executor_identity.get("configuration", {})
        if "image_id" in previous and not self.executor_bound:
            # No sandbox command has run yet: a newly available image is allowed.
            current_config = current_identity.get("configuration", {})
            current_identity["configuration"] = {
                **current_config, "image_id": previous.get("image_id"),
                "image_context_hash": previous.get("image_context_hash"),
            }
        if current_identity != self.executor_identity:
            raise EnvironmentMismatchError("Executor image or configuration changed")
