"""Validated, workspace-scoped tools without host-shell file operations."""

from __future__ import annotations

import difflib
import os
import stat
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError, model_validator

from .artifact_store import ArtifactRef, ArtifactStore
from .executor import DockerExecutor
from .schema import Remote
from .tool_protocol import ToolCall, ToolError, ToolModel, ToolResult, ToolSpec


MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_SCAN_ENTRIES = 10000
MAX_SCAN_BYTES = 16 * 1024 * 1024


class RunCommandInput(ToolModel):
    command: str = Field(min_length=1, max_length=100000)


class RunCommandOutput(ToolModel):
    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    guard_warnings: list[str] = Field(default_factory=list)
    stdout_artifact_id: str | None = None
    stderr_artifact_id: str | None = None


class ListFilesInput(ToolModel):
    path: str = Field(default=".", min_length=1, max_length=4096)
    max_depth: int = Field(default=2, ge=1, le=20)
    max_entries: int = Field(default=200, ge=1, le=1000)


class FileEntry(ToolModel):
    path: str
    type: str
    size_bytes: int


class ListFilesOutput(ToolModel):
    path: str
    entries: list[FileEntry]
    truncated: bool = False
    skipped_unsafe: int = 0
    output_artifact_id: str | None = None


class ReadFileInput(ToolModel):
    path: str = Field(min_length=1, max_length=4096)
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def valid_range(self) -> ReadFileInput:
        if self.end_line is not None:
            if self.end_line < self.start_line:
                raise ValueError("end_line must be greater than or equal to start_line")
            if self.end_line - self.start_line >= 2000:
                raise ValueError("A read may request at most 2000 lines")
        return self


class ReadFileOutput(ToolModel):
    path: str
    content: str
    start_line: int
    end_line: int
    total_lines: int
    truncated: bool
    content_artifact_id: str | None = None


class WriteFileInput(ToolModel):
    path: str = Field(min_length=1, max_length=4096)
    content: str = Field(max_length=MAX_FILE_BYTES)
    overwrite: bool = False
    create_parents: bool = False


class WriteFileOutput(ToolModel):
    path: str
    size_bytes: int
    replaced: bool
    artifact_id: str


class EditOperation(ToolModel):
    old_text: str = Field(min_length=1, max_length=MAX_FILE_BYTES)
    new_text: str = Field(max_length=MAX_FILE_BYTES)
    replace_all: bool = False


class EditFileInput(ToolModel):
    path: str = Field(min_length=1, max_length=4096)
    old_text: str | None = Field(default=None, min_length=1, max_length=MAX_FILE_BYTES)
    new_text: str | None = Field(default=None, max_length=MAX_FILE_BYTES)
    replace_all: bool = False
    edits: list[EditOperation] | None = Field(default=None, min_length=1, max_length=50)

    @model_validator(mode="after")
    def valid_edit_spec(self) -> EditFileInput:
        if self.edits is not None:
            if self.old_text is not None or self.new_text is not None or self.replace_all:
                raise ValueError("Specify either edits or old_text/new_text, not both")
            return self
        if self.old_text is None or self.new_text is None:
            raise ValueError("Provide old_text and new_text, or a non-empty edits list")
        return self


class EditFileOutput(ToolModel):
    path: str
    replacements: int
    size_bytes: int
    diff: str
    truncated: bool = False
    artifact_id: str


class SearchFilesInput(ToolModel):
    query: str = Field(min_length=1, max_length=1000)
    path: str = Field(default=".", min_length=1, max_length=4096)
    max_results: int = Field(default=50, ge=1, le=500)
    max_files: int = Field(default=200, ge=1, le=2000)
    max_depth: int = Field(default=5, ge=1, le=20)
    case_sensitive: bool = True


class SearchMatch(ToolModel):
    path: str
    line_number: int
    text: str


class SearchFilesOutput(ToolModel):
    query: str
    matches: list[SearchMatch]
    scanned_files: int
    scanned_bytes: int
    skipped_files: int
    truncated: bool
    output_artifact_id: str | None = None


class ReadArtifactInput(ToolModel):
    artifact_id: str = Field(min_length=1, max_length=256)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10000, ge=1, le=100000)


class ReadArtifactOutput(ToolModel):
    artifact_id: str
    text: str
    offset: int
    total_chars: int
    truncated: bool
    has_more: bool


class ToolFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class ToolExecution:
    output: BaseModel
    artifacts: list[ArtifactRef]
    truncated: bool = False
    error: ToolError | None = None
    timed_out: bool = False


@dataclass
class _RegisteredTool:
    spec: ToolSpec
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[Any, ToolCall], ToolExecution]


class ToolRegistry:
    """Dispatch built-ins through one validation and result boundary.

    File paths are relative to the current work directory, or use its container
    alias /work. Directory descriptors and O_NOFOLLOW prevent symlink traversal
    even when a tool changes directory entries during a read or write.
    """

    def __init__(
        self,
        executor: DockerExecutor,
        work_dir: Path,
        artifact_store: ArtifactStore,
        remote: Remote,
        timeout_sec: int = 600,
        max_output_chars: int = 50000,
    ) -> None:
        self.executor = executor
        self.work_dir = Path(work_dir).absolute()
        self.artifact_store = artifact_store
        self.remote = remote
        self.timeout_sec = timeout_sec
        if timeout_sec < 1 or max_output_chars < 1:
            raise ValueError("Tool timeout and output limits must be positive")
        self.max_output_chars = max_output_chars
        self._tools: dict[str, _RegisteredTool] = {}
        self.register(
            "run_command", "Run a shell command in the configured Docker sandbox at /work.",
            RunCommandInput, RunCommandOutput, self._run_command, False,
        )
        self.register(
            "list_files", "List regular files and directories under /work; "
            "symlinks and special files are skipped.",
            ListFilesInput, ListFilesOutput, self._list_files, True,
        )
        self.register(
            "read_file", "Read UTF-8 text under /work (up to 2 MiB). "
            "Lines are 1-based and inclusive; default window is 200 lines.",
            ReadFileInput, ReadFileOutput, self._read_file, True,
        )
        self.register(
            "write_file", "Write UTF-8 text atomically under /work (up to 2 MiB). "
            "Existing files require overwrite=true.",
            WriteFileInput, WriteFileOutput, self._write_file, False,
        )
        self.register(
            "edit_file", "Apply exact local text replacements atomically to an existing "
            "UTF-8 file under /work (up to 2 MiB). Provide old_text/new_text (unique match "
            "unless replace_all=true) or an ordered edits list. Fails cleanly without "
            "modifying the file if any target is missing or ambiguous.",
            EditFileInput, EditFileOutput, self._edit_file, False,
        )
        self.register(
            "search_files", "Search UTF-8 files for a literal substring, with bounded "
            "depth, scanned files, matches, and 16 MiB total input. "
            "Binary and oversized files are skipped.",
            SearchFilesInput, SearchFilesOutput, self._search_files, True,
        )
        self.register(
            "read_artifact", "Read a character window from an immutable output "
            "artifact belonging to this run.",
            ReadArtifactInput, ReadArtifactOutput, self._read_artifact, True,
        )

    def register(
        self,
        name: str,
        description: str,
        input_model: type[BaseModel],
        output_model: type[BaseModel],
        handler: Callable,
        read_only: bool,
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        self._tools[name] = _RegisteredTool(
            spec=ToolSpec(
                name=name, description=description,
                input_schema=input_model.model_json_schema(),
                output_schema=output_model.model_json_schema(), read_only=read_only,
            ),
            input_model=input_model,
            output_model=output_model,
            handler=handler,
        )

    def specs(self) -> list[ToolSpec]:
        return [registered.spec.model_copy(deep=True) for registered in self._tools.values()]

    def is_read_only(self, name: str) -> bool:
        registered = self._tools.get(name)
        return bool(registered and registered.spec.read_only)

    def execute(self, call: ToolCall) -> ToolResult:
        started = time.monotonic()
        try:
            registered = self._tools.get(call.name)
            if registered is None:
                raise ToolFailure("unknown_tool", f"Unknown tool: {call.name}")
            try:
                arguments = registered.input_model.model_validate(call.arguments)
            except ValidationError as exc:
                # Do not duplicate potentially huge write_file contents in errors.
                issues = [
                    {"loc": list(issue["loc"]), "msg": issue["msg"], "type": issue["type"]}
                    for issue in exc.errors(
                        include_url=False, include_context=False, include_input=False,
                    )
                ]
                return ToolResult(
                    call_id=call.call_id, tool_name=call.name, status="error",
                    error=ToolError(
                        code="invalid_arguments", message="Tool arguments do not match its schema",
                        details={"issues": issues},
                    ),
                    duration_sec=time.monotonic() - started,
                )
            execution = registered.handler(arguments, call)
            output = registered.output_model.model_validate(
                execution.output.model_dump()
            ).model_dump(mode="json")
            status = "timeout" if execution.timed_out else "error" if execution.error else "success"
            return ToolResult(
                call_id=call.call_id, tool_name=call.name, status=status, output=output,
                error=execution.error, artifacts=execution.artifacts,
                duration_sec=time.monotonic() - started, truncated=execution.truncated,
            )
        except ToolFailure as exc:
            error = ToolError(code=exc.code, message=str(exc))
        except FileNotFoundError:
            error = ToolError(code="not_found", message="Requested file, directory, or artifact does not exist")
        except FileExistsError:
            error = ToolError(
                code="already_exists",
                message="Destination exists; set overwrite=true to replace a regular file",
            )
        except PermissionError:
            error = ToolError(code="permission_denied", message="Permission denied for the requested operation")
        except (NotADirectoryError, IsADirectoryError):
            error = ToolError(code="invalid_path", message="Path has the wrong type or traverses a symlink")
        except UnicodeError:
            error = ToolError(code="not_text", message="File is not valid UTF-8 text")
        except OSError as exc:
            error = ToolError(
                code="filesystem_error",
                message=f"Filesystem operation failed ({exc.strerror or type(exc).__name__})",
            )
        except (KeyError, ValueError) as exc:
            error = ToolError(
                code="artifact_error" if call.name == "read_artifact" else "tool_error",
                message=str(exc)[:1000] or type(exc).__name__,
            )
        except Exception as exc:
            error = ToolError(
                code="execution_error",
                message=f"Tool execution failed: {type(exc).__name__}: {str(exc)[:1000]}",
            )
        return ToolResult(
            call_id=call.call_id, tool_name=call.name, status="error", error=error,
            duration_sec=time.monotonic() - started,
        )

    def _parts(self, path: str) -> tuple[str, ...]:
        if "\x00" in path or "\\" in path:
            raise ToolFailure("invalid_path", "Use a relative POSIX path or /work path")
        value = PurePosixPath(path)
        if value.is_absolute():
            if not value.parts or value.parts[0:2] != ("/", "work"):
                raise ToolFailure("path_outside_workspace", "Absolute paths must begin with /work")
            parts = value.parts[2:]
        else:
            parts = value.parts
        if ".." in parts:
            raise ToolFailure("path_outside_workspace", "Parent-directory traversal is not allowed")
        return tuple(part for part in parts if part != ".")

    @contextmanager
    def _directory(self, parts: tuple[str, ...], create: bool = False) -> Iterator[int]:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor = os.open(self.work_dir, flags)
        try:
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, mode=0o755, dir_fd=descriptor)
                    except FileExistsError:
                        pass
                child = os.open(part, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            yield descriptor
        finally:
            os.close(descriptor)

    def _read_text(self, parts: tuple[str, ...]) -> str:
        if not parts:
            raise ToolFailure("invalid_path", "A regular file is required")
        with self._directory(parts[:-1]) as parent:
            metadata = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(metadata.st_mode):
                raise ToolFailure("unsafe_file", "Only regular files may be read")
            descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(descriptor, "rb") as handle:
                metadata = os.fstat(handle.fileno())
                if not stat.S_ISREG(metadata.st_mode):
                    raise ToolFailure("unsafe_file", "Only regular files may be read")
                if metadata.st_size > MAX_FILE_BYTES:
                    raise ToolFailure("file_too_large", "Text tools accept files up to 2 MiB")
                data = handle.read(MAX_FILE_BYTES + 1)
                if len(data) > MAX_FILE_BYTES:
                    raise ToolFailure("file_too_large", "Text tools accept files up to 2 MiB")
        if b"\0" in data:
            raise ToolFailure("not_text", "Binary files are not supported by this text tool")
        return data.decode("utf-8")

    def _preview(self, text: str) -> tuple[str, bool]:
        if len(text) <= self.max_output_chars:
            return text, False
        return text[: self.max_output_chars], True

    def _save(self, text: str, call: ToolCall, kind: str, media_type: str = "text/plain") -> ArtifactRef:
        return self.artifact_store.put_text(text, source_call_id=call.call_id, kind=kind, media_type=media_type)

    def _run_command(self, args: RunCommandInput, call: ToolCall) -> ToolExecution:
        result = self.executor.run(
            args.command, self.work_dir, self.remote, self.timeout_sec, self.max_output_chars,
        )
        stdout = getattr(result, "raw_stdout", None)
        stderr = getattr(result, "raw_stderr", None)
        stdout = result.stdout if stdout is None else stdout
        stderr = result.stderr if stderr is None else stderr
        stdout_preview, stdout_truncated = self._preview(stdout)
        stderr_preview, stderr_truncated = self._preview(stderr)
        artifacts: list[ArtifactRef] = []
        stdout_ref = self._save(stdout, call, "stdout") if stdout else None
        stderr_ref = self._save(stderr, call, "stderr") if stderr else None
        artifacts.extend(ref for ref in (stdout_ref, stderr_ref) if ref is not None)
        error = None
        if result.timed_out:
            error = ToolError(
                code="command_timeout", message="Command exceeded its execution timeout",
                retryable=True,
            )
        elif result.exit_code != 0:
            error = ToolError(
                code="command_failed", message=f"Command exited with status {result.exit_code}",
                details={"exit_code": result.exit_code},
            )
        output = RunCommandOutput(
            command=result.command, exit_code=result.exit_code, stdout=stdout_preview,
            stderr=stderr_preview, timed_out=result.timed_out,
            guard_warnings=result.guard_warnings or [],
            stdout_artifact_id=stdout_ref.artifact_id if stdout_ref else None,
            stderr_artifact_id=stderr_ref.artifact_id if stderr_ref else None,
        )
        return ToolExecution(
            output, artifacts, truncated=result.truncated or stdout_truncated or stderr_truncated,
            error=error, timed_out=result.timed_out,
        )

    def _walk(
        self,
        root: tuple[str, ...],
        max_depth: int,
        scan: dict[str, int | bool],
    ) -> Iterator[tuple[tuple[str, ...], os.stat_result]]:
        def visit(parts: tuple[str, ...], depth: int) -> Iterator[tuple[tuple[str, ...], os.stat_result]]:
            with self._directory(parts) as directory:
                with os.scandir(directory) as iterator:
                    for entry in iterator:
                        scan["seen"] += 1
                        if scan["seen"] > MAX_SCAN_ENTRIES:
                            scan["truncated"] = True
                            return
                        try:
                            metadata = entry.stat(follow_symlinks=False)
                        except FileNotFoundError:
                            continue
                        if not (stat.S_ISREG(metadata.st_mode) or stat.S_ISDIR(metadata.st_mode)):
                            scan["skipped"] += 1
                            continue
                        child = (*parts, entry.name)
                        yield child, metadata
                        if stat.S_ISDIR(metadata.st_mode):
                            if depth < max_depth:
                                yield from visit(child, depth + 1)
                            else:
                                scan["truncated"] = True
                        if scan["seen"] > MAX_SCAN_ENTRIES:
                            return
        yield from visit(root, 1)

    def _bound_records(self, output: BaseModel, key: str, call: ToolCall, artifacts: list[ArtifactRef]) -> bool:
        text = output.model_dump_json()
        if len(text) <= self.max_output_chars:
            return False
        reference = self._save(text, call, "tool_output", "application/json")
        artifacts.append(reference)
        output.output_artifact_id = reference.artifact_id
        output.truncated = True
        records = getattr(output, key)
        while records and len(output.model_dump_json()) > self.max_output_chars:
            records.pop()
        return True

    def _list_files(self, args: ListFilesInput, call: ToolCall) -> ToolExecution:
        parts = self._parts(args.path)
        scan = {"seen": 0, "skipped": 0, "truncated": False}
        entries: list[FileEntry] = []
        iterator = self._walk(parts, args.max_depth, scan)
        try:
            for child, metadata in iterator:
                if len(entries) == args.max_entries:
                    scan["truncated"] = True
                    break
                entries.append(FileEntry(
                    path="/".join(child),
                    type="directory" if stat.S_ISDIR(metadata.st_mode) else "file",
                    size_bytes=metadata.st_size,
                ))
        finally:
            iterator.close()
        output = ListFilesOutput(
            path="/".join(parts) or ".", entries=entries,
            truncated=bool(scan["truncated"]), skipped_unsafe=int(scan["skipped"]),
        )
        artifacts: list[ArtifactRef] = []
        self._bound_records(output, "entries", call, artifacts)
        return ToolExecution(output, artifacts, truncated=output.truncated)

    def _read_file(self, args: ReadFileInput, call: ToolCall) -> ToolExecution:
        parts = self._parts(args.path)
        text = self._read_text(parts)
        lines = text.splitlines(keepends=True)
        end = min(args.end_line or args.start_line + 199, len(lines))
        content, clipped = self._preview("".join(lines[args.start_line - 1 : end]))
        truncated = clipped or args.start_line > 1 or end < len(lines)
        reference = self._save(text, call, "file_content") if truncated else None
        output = ReadFileOutput(
            path="/".join(parts), content=content, start_line=args.start_line, end_line=end,
            total_lines=len(lines), truncated=truncated,
            content_artifact_id=reference.artifact_id if reference else None,
        )
        return ToolExecution(output, [reference] if reference else [], truncated=truncated)

    def _write_file(self, args: WriteFileInput, call: ToolCall) -> ToolExecution:
        parts = self._parts(args.path)
        if not parts:
            raise ToolFailure("invalid_path", "A file path is required")
        data = args.content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise ToolFailure("file_too_large", "Writes accept at most 2 MiB of UTF-8 content")
        with self._directory(parts[:-1], create=args.create_parents) as parent:
            try:
                metadata = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                metadata = None
            if metadata is not None:
                if not stat.S_ISREG(metadata.st_mode):
                    raise ToolFailure("unsafe_file", "Only regular files may be replaced")
                if not args.overwrite:
                    raise FileExistsError(parts[-1])
            temporary = f".alice-write-{uuid4().hex}"
            descriptor = os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o644, dir_fd=parent,
            )
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    if metadata is not None:
                        os.fchmod(handle.fileno(), metadata.st_mode & 0o777)
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                if args.overwrite:
                    os.replace(temporary, parts[-1], src_dir_fd=parent, dst_dir_fd=parent)
                else:
                    # Atomic no-clobber publication, including concurrent writers.
                    os.link(temporary, parts[-1], src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            finally:
                try:
                    os.unlink(temporary, dir_fd=parent)
                except FileNotFoundError:
                    pass
        reference = self._save(args.content, call, "written_file")
        output = WriteFileOutput(
            path="/".join(parts), size_bytes=len(data), replaced=metadata is not None,
            artifact_id=reference.artifact_id,
        )
        return ToolExecution(output, [reference])

    def _edit_file(self, args: EditFileInput, call: ToolCall) -> ToolExecution:
        parts = self._parts(args.path)
        if not parts:
            raise ToolFailure("invalid_path", "A file path is required")
        original = self._read_text(parts)
        rel_path = "/".join(parts)
        operations = (
            list(args.edits)
            if args.edits is not None
            else [
                EditOperation(
                    old_text=args.old_text or "",
                    new_text=args.new_text if args.new_text is not None else "",
                    replace_all=args.replace_all,
                )
            ]
        )
        updated = original
        total_replacements = 0
        for index, op in enumerate(operations, 1):
            count = updated.count(op.old_text)
            if count == 0:
                raise ToolFailure(
                    "edit_not_found",
                    f"Edit {index} target text was not found in {rel_path}; no changes were written",
                )
            if not op.replace_all and count > 1:
                raise ToolFailure(
                    "edit_ambiguous",
                    f"Edit {index} matched {count} times in {rel_path}; provide more surrounding context or set replace_all=true",
                )
            if op.replace_all:
                updated = updated.replace(op.old_text, op.new_text)
                total_replacements += count
            else:
                updated = updated.replace(op.old_text, op.new_text, 1)
                total_replacements += 1

        data = updated.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise ToolFailure("file_too_large", "Edited file exceeds the 2 MiB text limit")

        with self._directory(parts[:-1]) as parent:
            metadata = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(metadata.st_mode):
                raise ToolFailure("unsafe_file", "Only regular files may be edited")
            temporary = f".alice-edit-{uuid4().hex}"
            descriptor = os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o644, dir_fd=parent,
            )
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    os.fchmod(handle.fileno(), metadata.st_mode & 0o777)
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, parts[-1], src_dir_fd=parent, dst_dir_fd=parent)
            finally:
                try:
                    os.unlink(temporary, dir_fd=parent)
                except FileNotFoundError:
                    pass

        diff_text = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                n=3,
            )
        )
        diff_preview, diff_truncated = self._preview(diff_text)
        reference = self._save(updated, call, "edited_file")
        output = EditFileOutput(
            path=rel_path,
            replacements=total_replacements,
            size_bytes=len(data),
            diff=diff_preview,
            truncated=diff_truncated,
            artifact_id=reference.artifact_id,
        )
        return ToolExecution(output, [reference], truncated=diff_truncated)

    def _search_files(self, args: SearchFilesInput, call: ToolCall) -> ToolExecution:
        parts = self._parts(args.path)
        scan = {"seen": 0, "skipped": 0, "truncated": False}
        needle = args.query if args.case_sensitive else args.query.casefold()
        matches: list[SearchMatch] = []
        scanned_files = skipped_files = scanned_bytes = 0
        exhausted = False
        iterator = self._walk(parts, args.max_depth, scan)
        try:
            for child, metadata in iterator:
                if not stat.S_ISREG(metadata.st_mode):
                    continue
                if scanned_files + skipped_files >= args.max_files:
                    exhausted = True
                    break
                if metadata.st_size <= MAX_FILE_BYTES and scanned_bytes + metadata.st_size > MAX_SCAN_BYTES:
                    exhausted = True
                    break
                try:
                    text = self._read_text(child)
                except (ToolFailure, OSError, UnicodeError):
                    skipped_files += 1
                    continue
                scanned_files += 1
                scanned_bytes += len(text.encode("utf-8"))
                for number, line in enumerate(text.splitlines(), 1):
                    if needle in (line if args.case_sensitive else line.casefold()):
                        if len(matches) == args.max_results:
                            exhausted = True
                            break
                        matches.append(SearchMatch(path="/".join(child), line_number=number, text=line))
                if exhausted:
                    break
        finally:
            iterator.close()
        output = SearchFilesOutput(
            query=args.query, matches=matches, scanned_files=scanned_files,
            scanned_bytes=scanned_bytes, skipped_files=skipped_files + int(scan["skipped"]),
            truncated=exhausted or bool(scan["truncated"]),
        )
        artifacts: list[ArtifactRef] = []
        self._bound_records(output, "matches", call, artifacts)
        return ToolExecution(output, artifacts, truncated=output.truncated)

    def _read_artifact(self, args: ReadArtifactInput, call: ToolCall) -> ToolExecution:
        reference = self.artifact_store.get(args.artifact_id)
        content = self.artifact_store.read_text(
            args.artifact_id, offset=args.offset, limit=min(args.limit, self.max_output_chars),
        )
        output = ReadArtifactOutput(
            artifact_id=args.artifact_id,
            **{key: content[key] for key in ("text", "offset", "total_chars", "truncated", "has_more")},
        )
        return ToolExecution(output, [reference], truncated=output.truncated)
