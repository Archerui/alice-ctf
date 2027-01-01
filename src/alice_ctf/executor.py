from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from uuid import uuid4

from .remote_guard import check_remote_guard
from .schema import Category, Remote


DEFAULT_PROFILE_NAME = "base"
DEFAULT_IMAGE_NAME = "alice-sandbox:base"
LEGACY_IMAGE_NAME = "alice-sandbox:latest"
SANDBOX_HASH_LABEL = "alice.sandbox_hash"
SANDBOX_PROFILE_LABEL = "alice.sandbox_profile"
MANAGED_CONTAINER_LABEL = "alice.managed=true"
BUILD_CACHE_PRUNE_UNTIL = "24h"
LOGGER = logging.getLogger(__name__)
_CUSTOM_NETWORK_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_IMAGE_BUILD_LOCK = threading.Lock()


@dataclass(frozen=True)
class SandboxProfile:
    name: str
    dockerfile: str
    image_name: str
    base_profile: str | None = "base"
    memory: str = "1g"
    cpus: str = "2"
    pids_limit: int = 256
    context_files: tuple[str, ...] = ()
    tools_summary: str = ""


SANDBOX_PROFILES: dict[str, SandboxProfile] = {
    "base": SandboxProfile(
        name="base",
        dockerfile="Dockerfile.base",
        image_name="alice-sandbox:base",
        base_profile=None,
        memory="1g",
        tools_summary=(
            "Python 3, `pwntools`, `pycryptodome`, `requests`, `curl`, `wget`, "
            "`netcat`, `jq`, `file`, `git`, and archive tools"
        ),
    ),
    "crypto": SandboxProfile(
        name="crypto",
        dockerfile="Dockerfile.crypto",
        image_name="alice-sandbox:crypto",
        base_profile="base",
        memory="2g",
        context_files=("rsa_factordb.py",),
        tools_summary=(
            "Python 3, `sage` (SageMath 10.x with `cuso`, `pwntools`, `pycryptodome`, "
            "`z3`, `python-flint`, `ecdsa`, `xxhash`), `fpylll`, `flatter`, "
            "`msolve`, `python-flint`, `gmpy2`, `sympy`, `numpy`, `z3-solver`, "
            "`argon2-cffi`, `flintqs`, `gmp-ecm`, `gcc`/`g++`, `pwntools`, "
            "`pycryptodome`, `curl`, and `netcat`"
        ),
    ),
    "pwn": SandboxProfile(
        name="pwn",
        dockerfile="Dockerfile.pwn",
        image_name="alice-sandbox:pwn",
        base_profile="base",
        memory="1g",
        tools_summary=(
            "Python 3, `pwntools`, `checksec`, `gdb`, `gdb-multiarch`, "
            "`binutils`, `patchelf`, `strace`, `ltrace`, `gcc`/`g++`, "
            "`capstone`, `ROPgadget`, `z3-solver`, `file`, and `netcat`"
        ),
    ),
    "web": SandboxProfile(
        name="web",
        dockerfile="Dockerfile.web",
        image_name="alice-sandbox:web",
        base_profile="base",
        memory="1g",
        tools_summary=(
            "Python 3, `requests`, `httpx`, `beautifulsoup4`, `pyjwt`, "
            "`pycryptodome`, `curl`, `wget`, `nmap`, `sqlmap`, `nodejs`, "
            "`sqlite3`, `openssl`, `jq`, and `netcat`"
        ),
    ),
    "forensics": SandboxProfile(
        name="forensics",
        dockerfile="Dockerfile.forensics",
        image_name="alice-sandbox:forensics",
        base_profile="base",
        memory="1g",
        tools_summary=(
            "Python 3, `pillow`, `scapy`, `pycryptodome`, `exiftool`, "
            "`binwalk`, `foremost`, `tshark`, `steghide`, `binutils`, "
            "`file`, `jq`, and archive tools"
        ),
    ),
}

CATEGORY_TO_SANDBOX_PROFILE: dict[Category, str] = {
    Category.CRYPTO: "crypto",
    Category.PWN: "pwn",
    Category.REV: "pwn",
    Category.WEB: "web",
    Category.FORENSICS: "forensics",
    Category.MISC: "base",
    Category.UNKNOWN: "base",
}

ALL_SANDBOX_IMAGE_NAMES: tuple[str, ...] = tuple(
    p.image_name for p in SANDBOX_PROFILES.values()
) + (LEGACY_IMAGE_NAME,)


def resolve_sandbox_profile(profile: str | SandboxProfile | None) -> SandboxProfile:
    if profile is None:
        return SANDBOX_PROFILES[DEFAULT_PROFILE_NAME]
    if isinstance(profile, SandboxProfile):
        return profile
    key = profile.strip().lower()
    if key not in SANDBOX_PROFILES:
        valid = ", ".join(sorted(SANDBOX_PROFILES))
        raise ValueError(f"Unknown sandbox profile {profile!r}; expected one of: {valid}")
    return SANDBOX_PROFILES[key]


def sandbox_profile_for_category(category: Category | str | None) -> SandboxProfile:
    if isinstance(category, str):
        try:
            category = Category(category.strip().lower())
        except ValueError:
            category = Category.UNKNOWN
    if category is None:
        category = Category.UNKNOWN
    profile_name = CATEGORY_TO_SANDBOX_PROFILE.get(category, DEFAULT_PROFILE_NAME)
    return SANDBOX_PROFILES[profile_name]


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
    def __init__(
        self,
        image_name: str | None = None,
        *,
        profile: str | SandboxProfile | None = None,
        network_mode: str = "bridge",
    ) -> None:
        self.profile = resolve_sandbox_profile(profile)
        self.image_name = image_name or self.profile.image_name
        self.network_mode = validate_network_mode(network_mode)
        self._image_ready = False

    @classmethod
    def for_category(
        cls,
        category: Category | str | None,
        *,
        network_mode: str = "bridge",
    ) -> DockerExecutor:
        return cls(profile=sandbox_profile_for_category(category), network_mode=network_mode)

    def persistence_identity(self) -> dict[str, object]:
        """Inspect identity without building an image or starting a container."""
        with resources.as_file(resources.files("alice_ctf").joinpath("sandbox")) as sandbox_dir:
            context_hash = sandbox_context_hash(sandbox_dir, profile=self.profile)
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
            "profile": self.profile.name,
            "image_name": self.image_name,
            "image_id": image_id,
            "image_context_hash": image_context_hash,
            "sandbox_context_hash": context_hash,
            "network": self.network_mode,
            "memory": self.profile.memory,
            "cpus": self.profile.cpus,
            "pids_limit": self.profile.pids_limit,
            "uid": os.getuid(), "gid": os.getgid(),
        }

    def ensure_available(self) -> None:
        if not shutil.which("docker"):
            raise RuntimeError("docker command not found. Install Docker Engine first.")

    def _ensure_profile_image(
        self,
        sandbox_dir: Path,
        profile: SandboxProfile,
        image_name: str,
    ) -> None:
        if profile.base_profile:
            base = SANDBOX_PROFILES[profile.base_profile]
            self._ensure_profile_image(sandbox_dir, base, base.image_name)

        context_hash = sandbox_context_hash(sandbox_dir, profile=profile)
        image_hash = inspect_image_context_hash(image_name)
        if image_hash == context_hash:
            return

        previous_image_id = _inspect_image_id(image_name)
        build = subprocess.run(
            [
                "docker",
                "build",
                "-t",
                image_name,
                "--label",
                f"{SANDBOX_HASH_LABEL}={context_hash}",
                "--label",
                f"{SANDBOX_PROFILE_LABEL}={profile.name}",
                "-f",
                str(sandbox_dir / profile.dockerfile),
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
            raise RuntimeError(f"docker build failed ({image_name}):\n{output}")
        new_image_id = _inspect_image_id(image_name)
        _cleanup_after_image_rebuild(
            previous_image_id=previous_image_id,
            new_image_id=new_image_id,
        )

    def ensure_image(self) -> None:
        if self._image_ready:
            return
        self.ensure_available()
        with _IMAGE_BUILD_LOCK:
            if self._image_ready:
                return
            _reap_stale_managed_containers()
            with resources.as_file(resources.files("alice_ctf").joinpath("sandbox")) as sandbox_dir:
                self._ensure_profile_image(sandbox_dir, self.profile, self.image_name)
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
            self.profile.memory,
            "--cpus",
            self.profile.cpus,
            "--pids-limit",
            str(self.profile.pids_limit),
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


def sandbox_profile_files(profile: SandboxProfile) -> list[str]:
    files: list[str] = []
    if profile.base_profile:
        base = SANDBOX_PROFILES[profile.base_profile]
        files.extend(sandbox_profile_files(base))
    files.append(profile.dockerfile)
    files.extend(profile.context_files)
    seen: set[str] = set()
    ordered: list[str] = []
    for item in files:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def sandbox_context_hash(
    sandbox_dir: Path,
    profile: str | SandboxProfile | None = None,
) -> str:
    digest = hashlib.sha256()
    if profile is not None:
        resolved = resolve_sandbox_profile(profile)
        digest.update(f"profile:{resolved.name}\0".encode("utf-8"))
        for relative in sandbox_profile_files(resolved):
            path = sandbox_dir / relative
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    for path in sorted(p for p in sandbox_dir.rglob("*") if p.is_file()):
        relative = path.relative_to(sandbox_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
