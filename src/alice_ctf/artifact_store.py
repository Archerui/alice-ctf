"""Immutable, addressable text evidence stored outside the solver workspace."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
from typing import Any, Iterator, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ArtifactIntegrityError(ValueError):
    """An artifact or its storage location failed an integrity check."""


class ArtifactRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)
    media_type: str = Field(min_length=1)
    source_call_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_path(self) -> Self:
        if self.path != f"artifacts/{self.artifact_id}.txt":
            raise ValueError("Artifact path must match its ID inside artifacts/")
        return self


class ArtifactStore:
    """Persist UTF-8 tool output and its provenance in a run's artifacts folder.

    Offsets and limits count Unicode characters, while sizes and hashes refer to
    UTF-8 bytes. The manifest is replaced atomically after each successful write.
    Writes to a given run should be serialized by the caller.
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(os.path.abspath(run_dir))
        self.artifacts_dir = self.run_dir / "artifacts"
        self._lock = threading.RLock()
        self._check_directories()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self._directory_fd() as directory_fd:
                self._load_manifest(directory_fd)

    def put_text(
        self,
        text: str,
        *,
        source_call_id: str,
        kind: str,
        media_type: str = "text/plain",
    ) -> ArtifactRef:
        data = text.encode("utf-8")
        artifact_id = uuid4().hex
        ref = ArtifactRef(
            artifact_id=artifact_id,
            path=f"artifacts/{artifact_id}.txt",
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            media_type=media_type,
            source_call_id=source_call_id,
            kind=kind,
        )
        filename = f"{artifact_id}.txt"
        with self._lock:
            with self._directory_fd() as directory_fd:
                refs = self._load_manifest(directory_fd)
                self._write_new_file(directory_fd, filename, data)
                try:
                    refs[artifact_id] = ref
                    self._write_manifest(directory_fd, refs)
                except Exception:
                    os.unlink(filename, dir_fd=directory_fd)
                    raise
        return ref

    def get(self, artifact_id: str) -> ArtifactRef:
        self._validate_id(artifact_id)
        with self._lock:
            with self._directory_fd() as directory_fd:
                refs = self._load_manifest(directory_fd)
        if artifact_id not in refs:
            raise KeyError(f"Unknown artifact ID: {artifact_id}")
        return refs[artifact_id]

    def read_text(
        self, artifact_id: str, *, offset: int = 0, limit: int = 10000
    ) -> dict[str, Any]:
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        ref = self.get(artifact_id)
        with self._directory_fd() as directory_fd:
            try:
                data = self._read_bytes(directory_fd, f"{artifact_id}.txt")
            except FileNotFoundError as exc:
                raise ArtifactIntegrityError(f"Artifact file is missing: {artifact_id}") from exc
        if len(data) != ref.size_bytes or hashlib.sha256(data).hexdigest() != ref.sha256:
            raise ArtifactIntegrityError(f"Artifact content failed SHA-256/size verification: {artifact_id}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ArtifactIntegrityError(f"Artifact is not UTF-8 text: {artifact_id}") from exc
        fragment = text[offset : offset + limit]
        return {
            "artifact": ref.model_dump(mode="json"),
            "text": fragment,
            "offset": offset,
            "limit": limit,
            "total_chars": len(text),
            "truncated": len(fragment) < len(text),
            "has_more": offset + len(fragment) < len(text),
        }

    @staticmethod
    def _validate_id(artifact_id: str) -> None:
        if not isinstance(artifact_id, str) or not re.fullmatch(r"[0-9a-f]{32}", artifact_id):
            raise ValueError("Invalid artifact ID: expected 32 lowercase hexadecimal characters")

    def _check_directories(self) -> None:
        for path in (*reversed(self.artifacts_dir.parents), self.artifacts_dir):
            if path.is_symlink():
                raise ArtifactIntegrityError(f"Artifact storage cannot use a symlink: {path}")
            if path.exists() and not path.is_dir():
                raise ArtifactIntegrityError(f"Artifact storage requires a directory: {path}")

    @contextmanager
    def _directory_fd(self) -> Iterator[int]:
        self._check_directories()
        directory_fd = os.open(self.artifacts_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            yield directory_fd
        finally:
            os.close(directory_fd)

    @staticmethod
    def _read_bytes(directory_fd: int, filename: str) -> bytes:
        try:
            fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise ArtifactIntegrityError(f"Cannot safely read artifact file: {filename}") from exc
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ArtifactIntegrityError(f"Artifact is not a regular file: {filename}")
            return stream.read()

    @staticmethod
    def _write_new_file(directory_fd: int, filename: str, data: bytes) -> None:
        fd = os.open(
            filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600, dir_fd=directory_fd,
        )
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    def _load_manifest(self, directory_fd: int) -> dict[str, ArtifactRef]:
        try:
            data = self._read_bytes(directory_fd, "manifest.json")
        except FileNotFoundError:
            return {}
        try:
            payload = json.loads(data)
            if payload["version"] != 1 or not isinstance(payload["artifacts"], list):
                raise ValueError("Invalid manifest version or artifacts list")
            refs = [ArtifactRef.model_validate(item) for item in payload["artifacts"]]
            if len({ref.artifact_id for ref in refs}) != len(refs):
                raise ValueError("Duplicate artifact ID")
            return {ref.artifact_id: ref for ref in refs}
        except (KeyError, TypeError, ValueError) as exc:
            raise ArtifactIntegrityError("Invalid artifact manifest") from exc

    def _write_manifest(self, directory_fd: int, refs: dict[str, ArtifactRef]) -> None:
        payload = {"version": 1, "artifacts": [ref.model_dump(mode="json") for ref in refs.values()]}
        data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        temporary_name = f".manifest-{uuid4().hex}.tmp"
        try:
            self._write_new_file(directory_fd, temporary_name, data)
            os.replace(temporary_name, "manifest.json", src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
            os.fsync(directory_fd)
        finally:
            try:
                os.unlink(temporary_name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
