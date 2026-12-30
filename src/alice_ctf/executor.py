from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from uuid import uuid4

from .remote_guard import check_remote_guard
from .schema import Remote


DEFAULT_IMAGE_NAME = "alice-sandbox:latest"
SANDBOX_HASH_LABEL = "alice.sandbox_hash"
MANAGED_CONTAINER_LABEL = "alice.managed=true"
BUILD_CACHE_PRUNE_UNTIL = "24h"
LOGGER = logging.getLogger(__name__)
_CUSTOM_NETWORK_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")


def validate_network_mode(network_mode: str) -> str:
    value = network_mode.strip()
    if value in {"bridge", "none"}:
        return value
    if value.lower() == "host" or value.lower().startswith("container:") or not _CUSTOM_NETWORK_RE.fullmatch(value):
        raise ValueError(
            "network_mode must be 'bridge', 'none', or a safe custom Docker network name (not 'host' or 'container:...')"
        )
    return value


def docker_network_mode(_remote: Remote) -> str:
    return "bridge"


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool = False
    truncated: bool = False
    guard_warnings: list[str] | None = None
    raw_stdout: str | None = None
    raw_stderr: str | None = None

    def observation(self) -> str:
        status = "timed out" if self.timed_out else f"exit {self.exit_code}"
        warning_text = ""
        if self.guard_warnings:
            warning_text = "\nGuard warnings:\n" + "\n".join(self.guard_warnings)
        return (
            f"Command: {self.command}\n"
            f"Status: {status} in {self.duration_sec:.2f}s\n"
            f"Stdout:\n{self.stdout or '(empty)'}\n"
            f"Stderr:\n{self.stderr or '(empty)'}"
            f"{warning_text}"
        )


def truncate_text(text: str | bytes | None, max_chars: int) -> tuple[str, bool]:
    if text is None:
        return "", False
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if len(text) <= max_chars:
        return text, False
    marker = f"\n... truncated to {max_chars} characters ...\n"
    keep = max(0, max_chars - len(marker))
    return text[:keep] + marker, True


class DockerExecutor:
    def __init__(self, image_name: str = DEFAULT_IMAGE_NAME, *, network_mode: str = "bridge") -> None:
        self.image_name = image_name
        self.network_mode = validate_network_mode(network_mode)
        self._image_ready = False

    def persistence_identity(self) -> dict[str, object]:
        """Inspect identity without building an image or starting a container."""
        with resources.as_file(resources.files("alice_ctf").joinpath("sandbox")) as sandbox_dir:
            context_hash = sandbox_context_hash(sandbox_dir)
        image_id: str | None = None
        image_context_hash: str | None = None
        if shutil.which("docker"):
            inspected = subprocess.run(
                ["docker", "image", "inspect", "-f", "{{.Id}}", self.image_name],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                check=False, timeout=10,
            )
            if inspected.returncode == 0:
                image_id = inspected.stdout.strip() or None
                image_context_hash = inspect_image_context_hash(self.image_name)
        return {
            "image_name": self.image_name,
            "image_id": image_id,
            "image_context_hash": image_context_hash,
            "sandbox_context_hash": context_hash,
            "network": self.network_mode,
            "memory": "1g", "cpus": "2", "pids_limit": 256,
            "uid": os.getuid(), "gid": os.getgid(),
        }

    def ensure_available(self) -> None:
        if not shutil.which("docker"):
            raise RuntimeError("docker command not found. Install Docker Engine first.")

    def ensure_image(self) -> None:
        if self._image_ready:
            return
        self.ensure_available()
        _reap_stale_managed_containers()
        with resources.as_file(resources.files("alice_ctf").joinpath("sandbox")) as sandbox_dir:
            context_hash = sandbox_context_hash(sandbox_dir)
            image_hash = inspect_image_context_hash(self.image_name)
            if image_hash != context_hash:
                previous_image_id = _inspect_image_id(self.image_name)
                build = subprocess.run(
                    [
                        "docker",
                        "build",
                        "-t",
                        self.image_name,
                        "--label",
                        f"{SANDBOX_HASH_LABEL}={context_hash}",
                        "-f",
                        str(sandbox_dir / "Dockerfile"),
                        str(sandbox_dir),
                    ],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                if build.returncode != 0:
                    output = (build.stdout or "") + (build.stderr or "")
                    output, _ = truncate_text(output, 4000)
                    raise RuntimeError(f"docker build failed:\n{output}")
                new_image_id = _inspect_image_id(self.image_name)
                _cleanup_after_image_rebuild(
                    previous_image_id=previous_image_id,
                    new_image_id=new_image_id,
                )
        self._image_ready = True

    def run(
        self,
        command: str,
        workdir: Path,
        remote: Remote,
        timeout_sec: int,
        max_output_chars: int,
    ) -> CommandResult:
        guard = check_remote_guard(command, remote)
        if not guard.allowed:
            return CommandResult(
                command=command,
                exit_code=126,
                stdout="",
                stderr="\n".join(guard.warnings),
                duration_sec=0.0,
                guard_warnings=guard.warnings,
            )

        self.ensure_image()
        network = self.network_mode
        # Create before starting: interrupting a combined `docker run` while
        # the daemon is still creating can race cleanup and start a late orphan.
        container_name = f"alice-command-{uuid4().hex}"
        docker_command = [
            "docker",
            "create",
            "--rm",
            "--name",
            container_name,
            "--label",
            MANAGED_CONTAINER_LABEL,
            "--label",
            f"alice.workspace={workdir.resolve()}",
            "--network",
            network,
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--memory",
            "1g",
            "--cpus",
            "2",
            "--pids-limit",
            "256",
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            "-v",
            f"{workdir.resolve()}:/work:rw",
            "-w",
            "/work",
            self.image_name,
            "bash",
            "-lc",
            command,
        ]

        started = time.monotonic()
        pending_error: BaseException | None = None
        try:
            created = subprocess.run(
                docker_command,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_sec,
                check=False,
            )
            completed = created
            if created.returncode == 0:
                completed = subprocess.run(
                    ["docker", "start", "--attach", container_name],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    timeout=max(0.001, timeout_sec - (time.monotonic() - started)),
                    check=False,
                )
            duration = time.monotonic() - started
            stdout, stdout_truncated = truncate_text(
                completed.stdout, max_output_chars
            )
            stderr, stderr_truncated = truncate_text(
                completed.stderr, max_output_chars
            )
            return CommandResult(
                command=command,
                exit_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                duration_sec=duration,
                truncated=stdout_truncated or stderr_truncated,
                guard_warnings=guard.warnings,
                raw_stdout=completed.stdout,
                raw_stderr=completed.stderr,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            stdout, stdout_truncated = truncate_text(exc.stdout, max_output_chars)
            stderr, stderr_truncated = truncate_text(exc.stderr, max_output_chars)
            return CommandResult(
                command=command,
                exit_code=124,
                stdout=stdout,
                stderr=stderr,
                duration_sec=duration,
                timed_out=True,
                truncated=stdout_truncated or stderr_truncated,
                guard_warnings=guard.warnings,
                raw_stdout=_output_text(exc.stdout),
                raw_stderr=_output_text(exc.stderr),
            )
        except BaseException as exc:
            pending_error = exc
            raise
        finally:
            try:
                _remove_command_container(container_name)
            except Exception as cleanup_error:
                if pending_error is None:
                    # Do not report a successful command if its container may
                    # still be executing and changing the workspace.
                    raise
                pending_error.add_note(str(cleanup_error))
                LOGGER.warning("%s", cleanup_error)


def _remove_command_container(name: str) -> None:
    """Reap only this invocation, including after timeout or Ctrl-C."""
    for attempt in range(3):
        try:
            removed = subprocess.run(
                ["docker", "rm", "--force", name],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(
                f"Cannot clean up sandbox container {name}; it may still be running. "
                f"Inspect it with docker inspect {name}."
            ) from exc
        detail = (removed.stderr or removed.stdout or "").strip()
        if removed.returncode == 0 or "no such container:" in detail.lower():
            return
        # --rm may already be removing a normally exited container.
        if "removal" in detail.lower() and "already in progress" in detail.lower() and attempt < 2:
            time.sleep(0.1)
            continue
        raise RuntimeError(f"Cannot clean up sandbox container {name}: {detail}")


def _output_text(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _inspect_image_id(image_name: str) -> str | None:
    try:
        completed = subprocess.run(
            ["docker", "image", "inspect", "-f", "{{.Id}}", image_name],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    return value or None


def _reap_stale_managed_containers() -> None:
    """Best-effort cleanup of exited/dead alice containers left by hard kills."""
    try:
        listed = subprocess.run(
            [
                "docker",
                "ps",
                "-aq",
                "--filter",
                f"label={MANAGED_CONTAINER_LABEL}",
                "--filter",
                "status=exited",
                "--filter",
                "status=dead",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=10,
        )
        if listed.returncode != 0:
            return
        ids = listed.stdout.split()
        if not ids:
            return
        subprocess.run(
            ["docker", "rm", "--force", *ids],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.debug("Best-effort stale container cleanup skipped: %s", exc)


def _cleanup_after_image_rebuild(
    *, previous_image_id: str | None, new_image_id: str | None
) -> None:
    """Best-effort removal of superseded sandbox image and stale build cache."""
    if previous_image_id and previous_image_id != new_image_id:
        try:
            subprocess.run(
                ["docker", "rmi", previous_image_id],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            LOGGER.debug("Best-effort old image removal skipped: %s", exc)
    try:
        subprocess.run(
            [
                "docker",
                "builder",
                "prune",
                "-f",
                "--filter",
                f"until={BUILD_CACHE_PRUNE_UNTIL}",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.debug("Best-effort build cache prune skipped: %s", exc)


def inspect_image_context_hash(image_name: str) -> str | None:
    completed = subprocess.run(
        [
            "docker",
            "image",
            "inspect",
            "-f",
            f"{{{{ index .Config.Labels \"{SANDBOX_HASH_LABEL}\" }}}}",
            image_name,
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=10,
    )
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    if not value or value == "<no value>":
        return None
    return value


def sandbox_context_hash(sandbox_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in sandbox_dir.rglob("*") if p.is_file()):
        relative = path.relative_to(sandbox_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
