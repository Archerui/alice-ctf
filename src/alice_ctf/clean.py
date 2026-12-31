from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .executor import ALL_SANDBOX_IMAGE_NAMES, DEFAULT_IMAGE_NAME
from .notebook import NOTEBOOK_FILENAME


@dataclass
class CleanResult:
    messages: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


class RunCleanupError(RuntimeError):
    """Run files cannot safely be removed while they may still be in use."""


def _docker_output(command: list[str], *, missing_container: str | None = None) -> str | None:
    try:
        completed = subprocess.run(
            command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RunCleanupError(f"Cannot check running Docker containers: {exc}") from exc
    if completed.returncode:
        # An --rm container can disappear after `docker ps`. Only ignore an
        # explicit not-found response for the exact ID being inspected; an
        # inaccessible daemon or an ambiguous/malformed response is not safe.
        if missing_container is not None and completed.returncode == 1:
            expected_errors = {
                f"{prefix}No such {kind}: {missing_container}"
                for prefix in ("", "Error: ", "Error response from daemon: ")
                for kind in ("container", "object")
            }
            if completed.stderr.strip() in expected_errors and completed.stdout.strip() in {"", "[]"}:
                return None
        detail = (completed.stderr or completed.stdout).strip()
        raise RunCleanupError(
            f"Cannot check running Docker containers: {detail or 'Docker command failed'}. "
            "Restore Docker access before cleaning run files."
        )
    return completed.stdout


def _active_run_containers(runs_dir: Path) -> list[str]:
    """Find old and new sandboxes by their workspace mount, not image/name."""
    ids = (_docker_output(["docker", "ps", "--quiet"]) or "").split()
    if not ids:
        return []
    try:
        matches = []
        for container_id in ids:
            output = _docker_output(
                ["docker", "inspect", "--type", "container", container_id],
                missing_container=container_id,
            )
            if output is None:
                continue
            containers = json.loads(output)
            if not isinstance(containers, list) or len(containers) != 1:
                raise ValueError("unexpected container inspection response")
            container = containers[0]
            # A container may finish between ps and inspect.
            if not container["State"]["Running"]:
                continue
            for mount in container["Mounts"]:
                if mount.get("Type") != "bind":
                    continue
                source = Path(mount["Source"]).resolve()
                if source == runs_dir or runs_dir in source.parents:
                    matches.append(f"{container['Id'][:12]} ({container['Name'].lstrip('/')})")
                    break
        return matches
    except (ValueError, TypeError, KeyError) as exc:
        raise RunCleanupError(f"Cannot check running Docker containers: invalid inspection data ({exc})") from exc


@contextmanager
def _guard_run_cleanup(runs_dir: Path, result: CleanResult) -> Iterator[None]:
    """Hold existing run locks while checking Docker and removing saved files.

    This checks current users of the files; callers must not start a new solve
    concurrently with clean (which could create a run after this scan).
    """
    with ExitStack() as stack:
        for path in sorted(runs_dir.rglob(".run.lock")):
            try:
                fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            except FileNotFoundError:
                continue
            stack.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RunCleanupError(
                    f"Run is still active: {path.parent}. Stop it before cleaning; run files were kept."
                ) from exc
            stack.callback(fcntl.flock, fd, fcntl.LOCK_UN)
        if shutil.which("docker"):
            active = _active_run_containers(runs_dir)
            if active:
                raise RunCleanupError(
                    "Run files are still mounted by running Docker containers: "
                    + ", ".join(active)
                    + ". Stop the listed containers before cleaning; run files were kept."
                )
        else:
            result.messages.append(
                "docker command not found; checked run locks only (container use could not be checked)"
            )
        yield


def clean_alice(
    *,
    workdir: Path,
    runs: bool = False,
    image: bool = False,
    docker_cache: bool = False,
    all_targets: bool = False,
) -> CleanResult:
    if all_targets or not any([runs, image, docker_cache]):
        runs = image = docker_cache = True

    result = CleanResult()

    if runs:
        workdir = workdir.resolve()
        runs_dir = workdir / ".alice"
        try:
            with _guard_run_cleanup(runs_dir, result):
                if runs_dir.exists():
                    shutil.rmtree(runs_dir)
                    result.messages.append(f"removed {runs_dir}")
                else:
                    result.messages.append(f"not found: {runs_dir}")
                notes_path = workdir / NOTEBOOK_FILENAME
                if notes_path.exists():
                    notes_path.unlink()
                    result.messages.append(f"removed {notes_path}")
                else:
                    result.messages.append(f"not found: {notes_path}")
        except (RunCleanupError, OSError) as exc:
            result.errors.append(str(exc))
            return result

    if image:
        for image_name in ALL_SANDBOX_IMAGE_NAMES:
            run_docker_cleanup(["docker", "rmi", image_name], result)

    if docker_cache:
        run_docker_cleanup(["docker", "builder", "prune", "-f"], result)

    return result


def run_docker_cleanup(command: list[str], result: CleanResult) -> None:
    if not shutil.which("docker"):
        result.errors.append("docker command not found")
        return
    completed = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    output = (completed.stdout or completed.stderr).strip()
    if completed.returncode == 0:
        result.messages.append(output or " ".join(command))
    elif command[:2] == ["docker", "rmi"] and "no such image" in output.lower():
        result.messages.append(f"not found: {command[-1]}")
    else:
        result.errors.append(output or f"{' '.join(command)} failed")
