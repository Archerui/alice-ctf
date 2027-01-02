from __future__ import annotations

import atexit
import hashlib
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import weakref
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
SESSION_CONTAINER_LABEL = "alice.session=true"
HOST_PID_LABEL = "alice.host_pid"
BUILD_CACHE_PRUNE_UNTIL = "24h"
MAX_SANDBOX_MEMORY_MIB = 4096
LOGGER = logging.getLogger(__name__)
_CUSTOM_NETWORK_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_MEMORY_LIMIT_RE = re.compile(r"^([1-9][0-9]*)\s*([mMgG])$")
_IMAGE_BUILD_LOCK = threading.Lock()
_ACTIVE_EXECUTORS: weakref.WeakSet[DockerExecutor] = weakref.WeakSet()


@dataclass(frozen=True)
class SandboxProfile:
    name: str
    dockerfile: str
    image_name: str
    base_profile: str | None = "base"
    memory: str = "1g"
    cpus: str = "2"
    pids_limit: int = 256
    tmpfs_size: str = "512m"
    context_files: tuple[str, ...] = ()
    tools_summary: str = ""


SANDBOX_PROFILES: dict[str, SandboxProfile] = {
    "base": SandboxProfile(
        name="base",
        dockerfile="Dockerfile.base",
        image_name="alice-sandbox:base",
        base_profile=None,
        memory="1g",
        cpus="2",
        pids_limit=256,
        tmpfs_size="512m",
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
        memory="4g",
        cpus="4",
        pids_limit=512,
        tmpfs_size="1g",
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
        cpus="2",
        pids_limit=256,
        tmpfs_size="512m",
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
        cpus="2",
        pids_limit=256,
        tmpfs_size="512m",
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
        cpus="2",
        pids_limit=256,
        tmpfs_size="512m",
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


def validate_memory_limit(memory: str) -> str:
    match = _MEMORY_LIMIT_RE.fullmatch(memory.strip())
    if not match:
        raise ValueError("memory must be a positive integer followed by 'm' or 'g' (e.g. '1g', '4g', '512m')")
    amount = int(match.group(1))
    unit = match.group(2).lower()
    mib = amount * 1024 if unit == "g" else amount
    if mib < 128 or mib > MAX_SANDBOX_MEMORY_MIB:
        raise ValueError(f"memory must be between 128m and {MAX_SANDBOX_MEMORY_MIB // 1024}g (got {memory!r})")
    return f"{amount}{unit}"


def validate_cpus_limit(cpus: str) -> str:
    raw = str(cpus).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"cpus must be a positive number (got {cpus!r})") from exc
    if value <= 0 or value > 64:
        raise ValueError(f"cpus must be between 0.1 and 64 (got {cpus!r})")
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _clamp_cpus_to_host(cpus: str) -> str:
    host_cpus = os.cpu_count()
    if not host_cpus or host_cpus < 1:
        return cpus
    requested = float(cpus)
    clamped = min(requested, float(host_cpus))
    if clamped.is_integer():
        return str(int(clamped))
    return f"{clamped:g}"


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
        memory: str | None = None,
        cpus: str | None = None,
        persistent: bool = True,
    ) -> None:
        self.profile = resolve_sandbox_profile(profile)
        self.image_name = image_name or self.profile.image_name
        self.network_mode = validate_network_mode(network_mode)
        self.memory = validate_memory_limit(memory if memory is not None else self.profile.memory)
        self.cpus = validate_cpus_limit(cpus if cpus is not None else self.profile.cpus)
        self.persistent = bool(persistent)
        self._image_ready = False
        self._session_lock = threading.Lock()
        self._session_container: str | None = None
        self._session_workdir: Path | None = None
        _ACTIVE_EXECUTORS.add(self)

    @classmethod
    def for_category(
        cls,
        category: Category | str | None,
        *,
        network_mode: str = "bridge",
        memory: str | None = None,
        cpus: str | None = None,
        persistent: bool = True,
    ) -> DockerExecutor:
        return cls(
            profile=sandbox_profile_for_category(category),
            network_mode=network_mode,
            memory=memory,
            cpus=cpus,
            persistent=persistent,
        )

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
            "memory": self.memory,
            "cpus": self.cpus,
            "pids_limit": self.profile.pids_limit,
            "persistent": self.persistent,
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

    def close(self) -> None:
        """Stop and remove any active persistent session container."""
        with self._session_lock:
            container_name = self._session_container
            self._session_container = None
            self._session_workdir = None
        if container_name is not None:
            _remove_command_container(container_name)

    def _effective_cpus(self) -> str:
        return _clamp_cpus_to_host(self.cpus)

    def _effective_tmpfs_size(self) -> str:
        mem_match = _MEMORY_LIMIT_RE.fullmatch(self.memory)
        tmp_match = _MEMORY_LIMIT_RE.fullmatch(self.profile.tmpfs_size)
        if not mem_match or not tmp_match:
            return self.profile.tmpfs_size
        mem_mib = int(mem_match.group(1)) * (1024 if mem_match.group(2).lower() == "g" else 1)
        tmp_mib = int(tmp_match.group(1)) * (1024 if tmp_match.group(2).lower() == "g" else 1)
        capped = min(tmp_mib, max(128, mem_mib // 2))
        if capped % 1024 == 0:
            return f"{capped // 1024}g"
        return f"{capped}m"

    def _start_session_container(self, workdir: Path) -> str:
        resolved_workdir = workdir.resolve()
        container_name = f"alice-session-{uuid4().hex}"
        create_command = [
            "docker",
            "create",
            "--init",
            "--rm",
            "--name",
            container_name,
            "--label",
            MANAGED_CONTAINER_LABEL,
            "--label",
            SESSION_CONTAINER_LABEL,
            "--label",
            f"{HOST_PID_LABEL}={os.getpid()}",
            "--label",
            f"alice.workspace={resolved_workdir}",
            "--network",
            self.network_mode,
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--memory",
            self.memory,
            "--cpus",
            self._effective_cpus(),
            "--pids-limit",
            str(self.profile.pids_limit),
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            "--tmpfs",
            f"/tmp:rw,exec,nosuid,nodev,size={self._effective_tmpfs_size()}",
            "-e",
            "HOME=/tmp/alice-home",
            "-e",
            "SAGE_DOT_SAGE=/tmp/alice-home/.sage",
            "-e",
            "PIP_CACHE_DIR=/tmp/alice-home/.cache/pip",
            "-e",
            "XDG_CACHE_HOME=/tmp/alice-home/.cache",
            "-e",
            "MPLCONFIGDIR=/tmp/alice-home/.cache/matplotlib",
            "-v",
            f"{resolved_workdir}:/work:rw",
            "-w",
            "/work",
            self.image_name,
            "sh",
            "-c",
            (
                "mkdir -p /tmp/alice-home/.sage /tmp/alice-home/.cache/pip "
                "/tmp/alice-home/.cache/matplotlib && exec sleep infinity"
            ),
        ]
        created = subprocess.run(
            create_command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        if created.returncode != 0:
            detail = (created.stderr or created.stdout or "").strip()
            raise RuntimeError(f"Cannot create persistent sandbox container {container_name}: {detail}")
        try:
            started = subprocess.run(
                ["docker", "start", container_name],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            if started.returncode != 0:
                detail = (started.stderr or started.stdout or "").strip()
                raise RuntimeError(f"Cannot start persistent sandbox container {container_name}: {detail}")
        except BaseException:
            _remove_command_container(container_name)
            raise
        return container_name

    def _ensure_session_container(self, workdir: Path) -> str:
        resolved = workdir.resolve()
        stale_name: str | None = None
        with self._session_lock:
            if self._session_container is not None and self._session_workdir == resolved:
                return self._session_container
            stale_name = self._session_container
            self._session_container = None
            self._session_workdir = None
        if stale_name is not None:
            _remove_command_container(stale_name)
        new_name = self._start_session_container(resolved)
        with self._session_lock:
            self._session_container = new_name
            self._session_workdir = resolved
        return new_name

    def _reset_session_container(self, container_name: str) -> None:
        with self._session_lock:
            if self._session_container == container_name:
                self._session_container = None
                self._session_workdir = None
        _remove_command_container(container_name)

    def _kill_exec_process_group(self, container_name: str, pgid_file: str) -> None:
        """Kill the entire process group of one timed-out/interrupted exec without destroying the session."""
        kill_script = (
            'pgid=$(cat "$1" 2>/dev/null || true); '
            'rm -f "$1" 2>/dev/null || true; '
            'if [ -z "$pgid" ]; then exit 1; fi; '
            'kill -TERM -"$pgid" 2>/dev/null || true; '
            'sleep 0.2; '
            'kill -KILL -"$pgid" 2>/dev/null || true; '
            'sleep 0.05; '
            'if kill -0 -"$pgid" 2>/dev/null; then exit 1; fi'
        )
        try:
            killed = subprocess.run(
                ["docker", "exec", container_name, "bash", "-c", kill_script, "_", pgid_file],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
                check=False,
            )
            if killed.returncode == 0:
                return
            detail = (killed.stderr or killed.stdout or "").strip()
            LOGGER.debug("Process-group kill failed in %s (%s); resetting container", container_name, detail)
        except (OSError, subprocess.TimeoutExpired) as exc:
            LOGGER.debug("Process-group kill timed out in %s (%s); resetting container", container_name, exc)
        # Fallback: destroy the whole session container so no runaway process can survive.
        self._reset_session_container(container_name)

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
        if not self.persistent:
            return self._run_ephemeral(
                command=command,
                workdir=workdir,
                timeout_sec=timeout_sec,
                max_output_chars=max_output_chars,
                guard_warnings=guard.warnings,
            )
        return self._run_persistent(
            command=command,
            workdir=workdir,
            timeout_sec=timeout_sec,
            max_output_chars=max_output_chars,
            guard_warnings=guard.warnings,
        )

    def _run_persistent(
        self,
        *,
        command: str,
        workdir: Path,
        timeout_sec: int,
        max_output_chars: int,
        guard_warnings: list[str] | None,
    ) -> CommandResult:
        started = time.monotonic()
        for attempt in range(2):
            container_name = self._ensure_session_container(workdir)
            pgid_file = f"/tmp/.alice-pgid-{uuid4().hex[:16]}"
            exec_command = [
                "docker",
                "exec",
                "-w",
                "/work",
                container_name,
                "setsid",
                "bash",
                "-c",
                (
                    'pgid_file="$1"; cmd="$2"; '
                    'printf "%s" "$$" > "$pgid_file"; '
                    'trap \'rm -f "$pgid_file"\' EXIT; '
                    'bash -lc "$cmd"'
                ),
                "_",
                pgid_file,
                command,
            ]
            pending_error: BaseException | None = None
            needs_pgid_cleanup = False
            try:
                completed = subprocess.run(
                    exec_command,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=max(0.001, timeout_sec - (time.monotonic() - started)),
                    check=False,
                )
                if attempt == 0 and _is_dead_container_exec_error(completed):
                    self._reset_session_container(container_name)
                    continue
                duration = time.monotonic() - started
                stdout, stdout_truncated = truncate_text(completed.stdout, max_output_chars)
                stderr, stderr_truncated = truncate_text(completed.stderr, max_output_chars)
                return CommandResult(
                    command=command,
                    exit_code=completed.returncode,
                    stdout=stdout,
                    stderr=stderr,
                    duration_sec=duration,
                    truncated=stdout_truncated or stderr_truncated,
                    guard_warnings=guard_warnings,
                    raw_stdout=completed.stdout,
                    raw_stderr=completed.stderr,
                )
            except subprocess.TimeoutExpired as exc:
                needs_pgid_cleanup = True
                duration = time.monotonic() - started
                stdout, stdout_truncated = truncate_text(exc.stdout, max_output_chars)
                stderr, stderr_truncated = truncate_text(exc.stderr, max_output_chars)
                result = CommandResult(
                    command=command,
                    exit_code=124,
                    stdout=stdout,
                    stderr=stderr,
                    duration_sec=duration,
                    timed_out=True,
                    truncated=stdout_truncated or stderr_truncated,
                    guard_warnings=guard_warnings,
                    raw_stdout=_output_text(exc.stdout),
                    raw_stderr=_output_text(exc.stderr),
                )
                self._kill_exec_process_group(container_name, pgid_file)
                needs_pgid_cleanup = False
                return result
            except BaseException as exc:
                pending_error = exc
                needs_pgid_cleanup = True
                raise
            finally:
                if needs_pgid_cleanup:
                    try:
                        self._kill_exec_process_group(container_name, pgid_file)
                    except Exception as cleanup_error:
                        if pending_error is None:
                            raise
                        pending_error.add_note(str(cleanup_error))
                        LOGGER.warning("%s", cleanup_error)
        raise RuntimeError("Persistent sandbox container could not execute command after restart")

    def _run_ephemeral(
        self,
        *,
        command: str,
        workdir: Path,
        timeout_sec: int,
        max_output_chars: int,
        guard_warnings: list[str] | None,
    ) -> CommandResult:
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
            self.memory,
            "--cpus",
            self._effective_cpus(),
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
                guard_warnings=guard_warnings,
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
                guard_warnings=guard_warnings,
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


def _close_active_executors() -> None:
    for executor in list(_ACTIVE_EXECUTORS):
        try:
            executor.close()
        except Exception as exc:
            LOGGER.debug("Best-effort atexit container cleanup skipped: %s", exc)


atexit.register(_close_active_executors)


def _is_dead_container_exec_error(completed: subprocess.CompletedProcess | object) -> bool:
    returncode = getattr(completed, "returncode", 0)
    if returncode not in {1, 125, 126}:
        return False
    detail = f"{getattr(completed, 'stderr', '') or ''}\n{getattr(completed, 'stdout', '') or ''}".lower()
    markers = (
        "is not running",
        "no such container",
        "is restarting",
        "cannot exec in a stopped state",
        "container is marked for removal",
    )
    return any(marker in detail for marker in markers)


def _pid_is_dead(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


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
    """Best-effort cleanup of exited/dead containers and orphaned session containers."""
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
        ids: list[str] = list(listed.stdout.split()) if listed.returncode == 0 else []

        sessions = subprocess.run(
            [
                "docker",
                "ps",
                "--filter",
                f"label={MANAGED_CONTAINER_LABEL}",
                "--filter",
                f"label={SESSION_CONTAINER_LABEL}",
                "--format",
                f"{{{{.ID}}}} {{{{.Label \"{HOST_PID_LABEL}\"}}}}",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=10,
        )
        if sessions.returncode == 0:
            for line in sessions.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) != 2:
                    continue
                cid, raw_pid = parts
                if raw_pid.isdigit() and _pid_is_dead(int(raw_pid)):
                    ids.append(cid)

        unique_ids = list(dict.fromkeys(ids))
        if not unique_ids:
            return
        subprocess.run(
            ["docker", "rm", "--force", *unique_ids],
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
