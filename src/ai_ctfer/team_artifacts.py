"""Publish a selected team solution while retaining child-run provenance."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any
from uuid import uuid4

from .artifact_store import ArtifactStore
from .files import RESTORABLE_WORK_FILENAMES
from .memory import atomic_memory_write
from .team_protocol import VerificationResult, WorkerResult


def _directory(path: Path) -> Path:
    path = path.absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"Team publication directories cannot be symlinks: {path}")
    if not path.is_dir():
        raise ValueError(f"Team publication directory is missing: {path}")
    return path.resolve()


def _regular_bytes(path: Path) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError(f"Cannot safely read team publication file: {path}") from exc
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Team publication requires a regular file: {path}")
        return stream.read()


def _write_bytes(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_team_success(
    parent_run_dir: Path,
    worker_run_dir: Path,
    verifier_run_dir: Path,
    worker_result: WorkerResult,
    verification: VerificationResult,
    flag: str,
) -> dict[str, Any]:
    """Export selected scripts and the already checked reports, never new proof.

    The caller must have validated all report evidence against committed tool
    records. Publication checks the chosen reports, immutable artifact contents,
    and filesystem paths again. It does not infer success from model confidence.
    """
    parent = _directory(parent_run_dir)
    worker = _directory(worker_run_dir)
    verifier = _directory(verifier_run_dir)
    if (worker == verifier or worker == parent or verifier == parent
            or not worker.is_relative_to(parent) or not verifier.is_relative_to(parent)):
        raise ValueError("Selected worker and verifier must be distinct child runs of the parent")
    if worker_result.run_id == verification.run_id:
        raise ValueError("Verification must belong to an independent run")
    if (worker_result.status != "completed" or verification.status != "completed"
            or verification.verdict != "supported"
            or flag not in worker_result.candidate_flags or flag not in verification.candidate_flags):
        raise ValueError("Team publication requires a completed, independently supported candidate")

    worker_work = _directory(worker / "work")
    destination = parent / "work"
    if destination.is_symlink():
        raise ValueError("Parent publication workspace cannot be a symlink")
    destination.mkdir(exist_ok=True)
    destination = _directory(destination)
    copies: dict[str, bytes] = {}
    scripts: list[dict[str, Any]] = []
    for name in sorted(RESTORABLE_WORK_FILENAMES):
        source = worker_work / name
        target = destination / name
        if source.is_symlink() or target.is_symlink():
            raise ValueError(f"Team publication cannot copy or replace a symlink: {name}")
        if not source.exists():
            continue
        data = _regular_bytes(source)
        if target.exists():
            _regular_bytes(target)
        copies[name] = data
        scripts.append({
            "name": name,
            "source_run_id": worker_result.run_id,
            "source_task_id": worker_result.task_id,
            "source_path": str(source.relative_to(parent)),
            "published_path": f"work/{name}",
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        })

    # Store evidence addresses and content hashes, preserving child namespaces.
    # Actual evidence remains in the immutable child artifact stores.
    artifact_entries: dict[tuple[str, str], dict[str, Any]] = {}
    locations = {
        worker_result.run_id: (worker, worker_result.task_id),
        verification.run_id: (verifier, verification.task_id),
    }
    references = [*worker_result.evidence, *verification.evidence]
    references += [ref for finding in worker_result.findings for ref in finding.evidence]
    references += [ref for check in verification.checks for ref in check.evidence]
    artifact_ids = {(ref.run_id, ref.artifact_id) for ref in references if ref.artifact_id}
    artifact_ids.update((ref.run_id, ref.artifact.artifact_id) for ref in worker_result.artifacts)
    for run_id, artifact_id in sorted(artifact_ids):
        if run_id not in locations:
            # Imported evidence keeps its original address in the reports. The
            # caller owns that cross-task validation; never guess a host path.
            continue
        run_dir, task_id = locations[run_id]
        store = ArtifactStore(run_dir)
        artifact = store.get(artifact_id)
        store.read_text(artifact_id, limit=0)
        artifact_entries[(run_id, artifact_id)] = {
            "run_id": run_id,
            "task_id": task_id,
            "source_path": str((run_dir / artifact.path).relative_to(parent)),
            "artifact": artifact.model_dump(mode="json"),
        }

    payload = {
        "schema_version": 1,
        "flag": flag,
        "worker_run_dir": str(worker.relative_to(parent)),
        "verifier_run_dir": str(verifier.relative_to(parent)),
        "worker_result": worker_result.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "scripts": scripts,
        "evidence_artifacts": list(artifact_entries.values()),
        "reproduction_status": (
            "scripts_available" if any(name in copies for name in ("solve.py", "solve.sage", "exploit.py"))
            else "no_reproduction_script"
        ),
        "verification_scope": "independent_tool_checks; not competition acceptance unless explicitly evidenced",
    }
    record = parent / "team_success.json"
    already_published = record.exists() or record.is_symlink()
    if already_published:
        saved = json.loads(_regular_bytes(record))
        if saved != payload:
            raise ValueError("Published team success differs from the selected reports or source files")
        for name, data in copies.items():
            target = destination / name
            if target.exists() and _regular_bytes(target) != data:
                raise ValueError(f"Published team script changed: {name}")

    for name, data in copies.items():
        target = destination / name
        if not target.exists() or _regular_bytes(target) != data:
            _write_bytes(target, data)
    if not already_published:
        atomic_memory_write(record, payload)
    return payload
