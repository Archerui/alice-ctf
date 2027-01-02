from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from alice_ctf.executor import (
    BUILD_CACHE_PRUNE_UNTIL,
    DockerExecutor,
    HOST_PID_LABEL,
    MANAGED_CONTAINER_LABEL,
    SANDBOX_HASH_LABEL,
    SANDBOX_PROFILE_LABEL,
    SESSION_CONTAINER_LABEL,
    docker_network_mode,
    sandbox_context_hash,
    sandbox_profile_for_category,
    truncate_text,
    validate_cpus_limit,
    validate_memory_limit,
)
from alice_ctf.schema import Category, Remote


def test_truncate_text_marks_long_output() -> None:
    text, truncated = truncate_text("a" * 50, 20)

    assert truncated
    assert len(text) >= 20
    assert "truncated" in text


def test_truncate_text_keeps_short_output() -> None:
    text, truncated = truncate_text("hello", 20)

    assert text == "hello"
    assert not truncated


def test_docker_network_mode_is_bridge_with_or_without_remote() -> None:
    assert docker_network_mode(Remote()) == "bridge"
    assert docker_network_mode(Remote(host="chall.test", port=31337)) == "bridge"


def test_memory_limit_caps_at_4g_and_validates_format() -> None:
    assert validate_memory_limit("512m") == "512m"
    assert validate_memory_limit("1G") == "1g"
    assert validate_memory_limit("4g") == "4g"
    assert validate_memory_limit("4096m") == "4096m"
    for bad in ("8g", "5g", "4097m", "64m", "0g", "abc", "4gb"):
        with pytest.raises(ValueError, match="memory"):
            validate_memory_limit(bad)


def test_cpus_limit_validation_and_host_clamping(monkeypatch, tmp_path: Path) -> None:
    assert validate_cpus_limit("2") == "2"
    assert validate_cpus_limit("4.0") == "4"
    assert validate_cpus_limit("1.5") == "1.5"
    for bad in ("0", "-1", "abc", "128"):
        with pytest.raises(ValueError, match="cpus"):
            validate_cpus_limit(bad)

    monkeypatch.setattr("alice_ctf.executor.os.cpu_count", lambda: 2)
    executor = DockerExecutor.for_category(Category.CRYPTO)
    assert executor.cpus == "4"
    assert executor._effective_cpus() == "2"


def test_docker_executor_runs_as_host_user_and_reuses_persistent_session(monkeypatch, tmp_path: Path) -> None:
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr("alice_ctf.executor.os.getuid", lambda: 1234)
    monkeypatch.setattr("alice_ctf.executor.os.getgid", lambda: 5678)
    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)

    executor = DockerExecutor()
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    try:
        res1 = executor.run("echo one", tmp_path, Remote(), 10, 1000)
        res2 = executor.run("echo two", tmp_path, Remote(), 10, 1000)
    finally:
        executor.close()

    assert res1.stdout == "ok\n" and res2.stdout == "ok\n"
    # create + start once, then 2x exec, then 1x rm on close().
    assert [cmd[:2] for cmd in commands] == [
        ["docker", "create"],
        ["docker", "start"],
        ["docker", "exec"],
        ["docker", "exec"],
        ["docker", "rm"],
    ]
    create_cmd = commands[0]
    name = create_cmd[create_cmd.index("--name") + 1]
    assert name.startswith("alice-session-")
    assert "--init" in create_cmd
    assert "--user" in create_cmd and "1234:5678" in create_cmd
    assert SESSION_CONTAINER_LABEL in create_cmd
    assert any(arg.startswith(f"{HOST_PID_LABEL}=") for arg in create_cmd)
    assert any(arg.startswith("/tmp:rw,exec,nosuid,nodev,size=") for arg in create_cmd)
    assert "HOME=/tmp/alice-home" in create_cmd
    assert "SAGE_DOT_SAGE=/tmp/alice-home/.sage" in create_cmd
    assert commands[1] == ["docker", "start", name]
    assert commands[2][commands[2].index(name) + 1] == "setsid"
    assert commands[4] == ["docker", "rm", "--force", name]


@pytest.mark.parametrize("network_mode", ["none", "bridge", "alice-blind-net"])
def test_docker_dispatch_enforces_configured_network_in_ephemeral_mode(monkeypatch, tmp_path, network_mode):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor(network_mode=network_mode, persistent=False)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    executor.run("true", tmp_path, Remote(host="chall.test", port=31337), 1, 1000)

    assert len(commands) == 3
    command = commands[0]
    name = command[command.index("--name") + 1]
    assert commands[1] == ["docker", "start", "--attach", name]
    assert commands[2] == ["docker", "rm", "--force", name]
    assert "--label" in command
    assert MANAGED_CONTAINER_LABEL in command
    assert command[command.index("--network") + 1] == network_mode
    assert f"{tmp_path.resolve()}:/work:rw" in command


@pytest.mark.parametrize("network_mode", ["none", "bridge", "alice-blind-net"])
def test_docker_persistent_session_enforces_configured_network(monkeypatch, tmp_path, network_mode):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor(network_mode=network_mode, persistent=True)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    try:
        executor.run("true", tmp_path, Remote(host="chall.test", port=31337), 1, 1000)
    finally:
        executor.close()

    create_cmd = commands[0]
    assert MANAGED_CONTAINER_LABEL in create_cmd
    assert SESSION_CONTAINER_LABEL in create_cmd
    assert create_cmd[create_cmd.index("--network") + 1] == network_mode
    assert f"{tmp_path.resolve()}:/work:rw" in create_cmd


def test_persistent_timeout_kills_process_group_and_keeps_session_or_resets_on_kill_failure(monkeypatch, tmp_path: Path) -> None:
    # Case 1: PGID kill succeeds -> session stays alive for next command.
    commands = []
    exec_count = 0

    def fake_run_keep(command, **kwargs):
        nonlocal exec_count
        commands.append(command)
        if command[:2] == ["docker", "exec"] and "setsid" in command:
            exec_count += 1
            if exec_count == 1:
                raise subprocess.TimeoutExpired(command, 1, output=b"partial")
        return SimpleNamespace(returncode=0, stdout="next-ok", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run_keep)
    executor = DockerExecutor(persistent=True)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    try:
        r1 = executor.run("sleep 30", tmp_path, Remote(), 1, 1000)
        r2 = executor.run("echo hi", tmp_path, Remote(), 1, 1000)
    finally:
        executor.close()

    assert r1.timed_out is True and r1.stdout == "partial"
    assert r2.stdout == "next-ok"
    # Only ONE create/start happened even after the timeout!
    assert sum(1 for c in commands if c[:2] == ["docker", "create"]) == 1
    assert any(c[:2] == ["docker", "exec"] and "kill -TERM" in " ".join(c) for c in commands)

    # Case 2: PGID kill fails -> session container is force-removed and recreated on next command.
    commands2 = []
    exec_count2 = 0

    def fake_run_reset(command, **kwargs):
        nonlocal exec_count2
        commands2.append(command)
        if command[:2] == ["docker", "exec"] and "setsid" in command:
            exec_count2 += 1
            if exec_count2 == 1:
                raise subprocess.TimeoutExpired(command, 1, output=b"hung")
        elif command[:2] == ["docker", "exec"] and "kill -TERM" in " ".join(command):
            return SimpleNamespace(returncode=1, stdout="", stderr="container unresponsive")
        return SimpleNamespace(returncode=0, stdout="fresh-ok", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run_reset)
    executor2 = DockerExecutor(persistent=True)
    monkeypatch.setattr(executor2, "ensure_image", lambda: None)
    try:
        r3 = executor2.run("sleep 30", tmp_path, Remote(), 1, 1000)
        r4 = executor2.run("echo hi", tmp_path, Remote(), 1, 1000)
    finally:
        executor2.close()

    assert r3.timed_out is True
    assert r4.stdout == "fresh-ok"
    assert sum(1 for c in commands2 if c[:2] == ["docker", "create"]) == 2
    assert sum(1 for c in commands2 if c[:2] == ["docker", "rm"]) == 2


def test_persistent_session_auto_recovers_when_container_dies_between_commands(monkeypatch, tmp_path: Path) -> None:
    commands = []
    exec_calls = 0

    def fake_run(command, **kwargs):
        nonlocal exec_calls
        commands.append(command)
        if command[:2] == ["docker", "exec"] and "setsid" in command:
            exec_calls += 1
            if exec_calls == 2:
                return SimpleNamespace(returncode=1, stdout="", stderr="Error response from daemon: Container xyz is not running")
        return SimpleNamespace(returncode=0, stdout=f"ok-{exec_calls}", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor(persistent=True)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    try:
        r1 = executor.run("echo 1", tmp_path, Remote(), 5, 1000)
        r2 = executor.run("echo 2", tmp_path, Remote(), 5, 1000)
    finally:
        executor.close()

    assert r1.stdout == "ok-1"
    assert r2.stdout == "ok-3"
    assert sum(1 for c in commands if c[:2] == ["docker", "create"]) == 2


def test_docker_build_output_is_captured(monkeypatch) -> None:
    calls = []

    class Completed:
        def __init__(self, returncode: int) -> None:
            self.returncode = returncode
            self.stdout = ""
            self.stderr = ""

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[:3] == ["docker", "image", "inspect"]:
            return Completed(1)
        if command[:2] == ["docker", "build"]:
            return Completed(0)
        return Completed(0)

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    monkeypatch.setattr(DockerExecutor, "ensure_available", lambda _self: None)

    executor = DockerExecutor()
    executor.ensure_image()

    build_call = next((cmd, kw) for cmd, kw in calls if cmd[:2] == ["docker", "build"])
    build_command, build_kwargs = build_call
    assert "--label" in build_command
    assert any(part.startswith(f"{SANDBOX_HASH_LABEL}=") for part in build_command)
    assert build_kwargs["stdout"] is not None
    assert build_kwargs["stderr"] is not None
    assert build_kwargs["check"] is False


def test_ensure_image_reaps_stale_exited_and_dead_host_session_containers(monkeypatch) -> None:
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[:2] == ["docker", "ps"] and "-aq" in command:
            return SimpleNamespace(returncode=0, stdout="dead1\ndead2\n", stderr="")
        if command[:2] == ["docker", "ps"] and f"label={SESSION_CONTAINER_LABEL}" in command:
            return SimpleNamespace(returncode=0, stdout="orphan-sess 999999\nalive-sess 12345\n", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            from importlib import resources
            with resources.as_file(resources.files("alice_ctf").joinpath("sandbox")) as sandbox_dir:
                return SimpleNamespace(returncode=0, stdout=sandbox_context_hash(sandbox_dir, profile="base") + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    monkeypatch.setattr("alice_ctf.executor._pid_is_dead", lambda pid: pid == 999999)
    monkeypatch.setattr(DockerExecutor, "ensure_available", lambda _self: None)

    executor = DockerExecutor()
    executor.ensure_image()

    assert ["docker", "rm", "--force", "dead1", "dead2", "orphan-sess"] in commands
    assert not any("alive-sess" in cmd for cmd in commands if cmd[:2] == ["docker", "rm"])
    assert not any(cmd[:2] == ["docker", "build"] for cmd in commands)


def test_ensure_image_cleans_superseded_image_and_stale_cache_on_rebuild(monkeypatch) -> None:
    commands = []
    built = {"done": False}

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[:2] == ["docker", "ps"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            if "{{.Id}}" in command:
                image_id = "sha256:new-image" if built["done"] else "sha256:old-image"
                return SimpleNamespace(returncode=0, stdout=image_id + "\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="stale-hash\n", stderr="")
        if command[:2] == ["docker", "build"]:
            built["done"] = True
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    monkeypatch.setattr(DockerExecutor, "ensure_available", lambda _self: None)

    executor = DockerExecutor()
    executor.ensure_image()

    assert ["docker", "rmi", "sha256:old-image"] in commands
    assert [
        "docker", "builder", "prune", "-f", "--filter", f"until={BUILD_CACHE_PRUNE_UNTIL}",
    ] in commands


def test_ensure_image_ignores_best_effort_cleanup_failures(monkeypatch) -> None:
    def fake_run(command, **kwargs):
        if command[:2] == ["docker", "ps"]:
            raise subprocess.TimeoutExpired(command, 10)
        if command[:3] == ["docker", "image", "inspect"]:
            if "{{.Id}}" in command:
                return SimpleNamespace(returncode=0, stdout="sha256:img\n", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        if command[:2] == ["docker", "build"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[:2] in (["docker", "rmi"], ["docker", "builder"]):
            raise subprocess.TimeoutExpired(command, 15)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    monkeypatch.setattr(DockerExecutor, "ensure_available", lambda _self: None)

    executor = DockerExecutor()
    executor.ensure_image()
    assert executor._image_ready is True


def test_sandbox_context_hash_changes_when_file_changes(tmp_path: Path) -> None:
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    first = sandbox_context_hash(tmp_path)

    (tmp_path / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    second = sandbox_context_hash(tmp_path)

    assert first != second


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("timeout", [False, True])
def test_executor_preserves_full_output_for_artifacts(monkeypatch, tmp_path, persistent, timeout):
    stdout = "line\n" * 1000
    stderr = "details\n" * 300

    def fake_run(command, **kwargs):
        if command[:2] in (["docker", "rm"], ["docker", "create"]):
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if persistent and command[:2] == ["docker", "start"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if persistent and command[:2] == ["docker", "exec"] and "kill -TERM" in " ".join(command):
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if timeout:
            raise subprocess.TimeoutExpired(command, 1, output=stdout.encode(), stderr=stderr.encode())
        return SimpleNamespace(returncode=0, stdout=stdout, stderr=stderr)

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor(persistent=persistent)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    try:
        result = executor.run("example", tmp_path, Remote(), 1, 100)
    finally:
        executor.close()

    assert result.truncated
    assert result.timed_out is timeout
    assert len(result.stdout) < len(stdout)
    assert result.raw_stdout == stdout
    assert result.raw_stderr == stderr


@pytest.mark.parametrize("outcome", ["success", "timeout", "interrupt", "error"])
def test_ephemeral_command_container_is_reaped_on_every_exit(monkeypatch, tmp_path, outcome):
    containers = {"another-active-run"}
    names = []

    def fake_run(command, **kwargs):
        if command[:2] == ["docker", "create"]:
            name = command[command.index("--name") + 1]
            names.append(name)
            containers.add(name)
            return SimpleNamespace(returncode=0, stdout="container-id", stderr="")
        if command[:2] == ["docker", "start"]:
            assert command[-1] in containers
            if outcome == "timeout":
                raise subprocess.TimeoutExpired(command, 1, output=b"partial")
            if outcome == "interrupt":
                raise KeyboardInterrupt()
            if outcome == "error":
                raise ConnectionError("docker transport disconnected")
            return SimpleNamespace(returncode=0, stdout="done", stderr="")
        assert command[:3] == ["docker", "rm", "--force"]
        assert kwargs["timeout"] == 10
        containers.remove(command[-1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor(persistent=False)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    for _ in range(2):
        if outcome in {"interrupt", "error"}:
            with pytest.raises(KeyboardInterrupt if outcome == "interrupt" else ConnectionError):
                executor.run("sleep 30", tmp_path, Remote(), 1, 1000)
        else:
            result = executor.run("sleep 30", tmp_path, Remote(), 1, 1000)
            assert result.timed_out is (outcome == "timeout")
        assert containers == {"another-active-run"}
    assert len(set(names)) == 2


def test_already_auto_removed_container_is_not_an_error(monkeypatch, tmp_path):
    def fake_run(command, **kwargs):
        if command[:2] == ["docker", "rm"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="Error: No such container: " + command[-1])
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor(persistent=False)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    assert executor.run("true", tmp_path, Remote(), 1, 1000).stdout == "done"


@pytest.mark.parametrize("interrupted", [False, True])
def test_cleanup_failure_is_reported_without_losing_interrupt(monkeypatch, tmp_path, caplog, interrupted):
    def fake_run(command, **kwargs):
        if command[:2] == ["docker", "rm"]:
            raise subprocess.TimeoutExpired(command, 10)
        if interrupted and command[:2] == ["docker", "start"]:
            raise KeyboardInterrupt()
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor(persistent=False)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    if interrupted:
        with pytest.raises(KeyboardInterrupt) as error:
            executor.run("true", tmp_path, Remote(), 1, 1000)
        assert "alice-command-" in error.value.__notes__[0]
        assert "Cannot clean up sandbox" in caplog.text
    else:
        try:
            raise ValueError("unrelated caller exception")
        except ValueError:
            with pytest.raises(RuntimeError, match="Cannot clean up sandbox container alice-command-"):
                executor.run("true", tmp_path, Remote(), 1, 1000)


@pytest.mark.parametrize("bad_network", ["", "   ", "host", "HOST", "container:target", "--privileged", "bad name"])
def test_docker_executor_rejects_unsafe_network_modes(bad_network: str) -> None:
    with pytest.raises(ValueError, match="network_mode"):
        DockerExecutor(network_mode=bad_network)


@pytest.mark.parametrize(
    ("category", "expected_profile", "expected_image"),
    [
        (Category.CRYPTO, "crypto", "alice-sandbox:crypto"),
        (Category.PWN, "pwn", "alice-sandbox:pwn"),
        (Category.REV, "pwn", "alice-sandbox:pwn"),
        (Category.WEB, "web", "alice-sandbox:web"),
        (Category.FORENSICS, "forensics", "alice-sandbox:forensics"),
        (Category.MISC, "base", "alice-sandbox:base"),
        (Category.UNKNOWN, "base", "alice-sandbox:base"),
        (None, "base", "alice-sandbox:base"),
    ],
)
def test_sandbox_profile_for_category_mapping(category, expected_profile, expected_image) -> None:
    profile = sandbox_profile_for_category(category)
    assert profile.name == expected_profile
    assert profile.image_name == expected_image


def test_for_category_crypto_lazy_builds_base_then_crypto_and_sets_4g_memory(monkeypatch, tmp_path: Path) -> None:
    build_commands = []
    create_commands = []

    def fake_run(command, **kwargs):
        if command[:2] == ["docker", "ps"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        if command[:2] == ["docker", "build"]:
            build_commands.append(command)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[:2] == ["docker", "create"]:
            create_commands.append(command)
            return SimpleNamespace(returncode=0, stdout="cid", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    monkeypatch.setattr(DockerExecutor, "ensure_available", lambda _self: None)

    executor = DockerExecutor.for_category(Category.CRYPTO)
    assert executor.profile.name == "crypto"
    assert executor.image_name == "alice-sandbox:crypto"
    assert executor.profile.memory == "4g"
    assert executor.memory == "4g"
    assert executor.profile.pids_limit == 512
    assert executor.persistence_identity()["profile"] == "crypto"
    assert executor.persistence_identity()["memory"] == "4g"
    assert executor.persistence_identity()["persistent"] is True

    try:
        executor.run("sage --version", tmp_path, Remote(), 1, 1000)
    finally:
        executor.close()

    assert len(build_commands) == 2
    assert build_commands[0][build_commands[0].index("-t") + 1] == "alice-sandbox:base"
    assert build_commands[0][build_commands[0].index("-f") + 1].endswith("Dockerfile.base")
    assert f"{SANDBOX_PROFILE_LABEL}=base" in build_commands[0]
    assert build_commands[1][build_commands[1].index("-t") + 1] == "alice-sandbox:crypto"
    assert build_commands[1][build_commands[1].index("-f") + 1].endswith("Dockerfile.crypto")
    assert f"{SANDBOX_PROFILE_LABEL}=crypto" in build_commands[1]
    assert create_commands[0][create_commands[0].index("--memory") + 1] == "4g"
    assert "alice-sandbox:crypto" in create_commands[0]


def test_sandbox_context_hash_is_isolated_per_profile(tmp_path: Path) -> None:
    (tmp_path / "Dockerfile.base").write_text("FROM ubuntu:24.04\n")
    (tmp_path / "Dockerfile.crypto").write_text("FROM alice-sandbox:base\n")
    (tmp_path / "Dockerfile.pwn").write_text("FROM alice-sandbox:base\n")
    (tmp_path / "rsa_factordb.py").write_text("print('v1')\n")

    crypto_hash_1 = sandbox_context_hash(tmp_path, profile="crypto")
    pwn_hash_1 = sandbox_context_hash(tmp_path, profile="pwn")

    # Editing Dockerfile.pwn must not invalidate crypto, and vice versa.
    (tmp_path / "Dockerfile.pwn").write_text("FROM alice-sandbox:base\nRUN echo pwn\n")
    assert sandbox_context_hash(tmp_path, profile="crypto") == crypto_hash_1
    assert sandbox_context_hash(tmp_path, profile="pwn") != pwn_hash_1

    # Editing shared Dockerfile.base must invalidate both derived profiles.
    (tmp_path / "Dockerfile.base").write_text("FROM ubuntu:24.04\nRUN echo base\n")
    assert sandbox_context_hash(tmp_path, profile="crypto") != crypto_hash_1
    assert sandbox_context_hash(tmp_path, profile="pwn") != pwn_hash_1


def test_concurrent_ensure_image_serializes_docker_build(monkeypatch) -> None:
    import threading
    import time

    from alice_ctf.executor import SANDBOX_HASH_LABEL

    state_lock = threading.Lock()
    built_hashes: dict[str, str] = {}
    build_commands: list[list[str]] = []
    active_builds = 0
    max_active_builds = 0

    def fake_run(command, **kwargs):
        nonlocal active_builds, max_active_builds
        if command[:2] == ["docker", "ps"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            image_name = command[-1]
            fmt = command[command.index("-f") + 1]
            with state_lock:
                stored = built_hashes.get(image_name)
            if stored is None:
                return SimpleNamespace(returncode=1, stdout="", stderr="")
            out = f"sha256:{stored}" if fmt == "{{.Id}}" else stored
            return SimpleNamespace(returncode=0, stdout=out + "\n", stderr="")
        if command[:2] == ["docker", "build"]:
            with state_lock:
                active_builds += 1
                max_active_builds = max(max_active_builds, active_builds)
                build_commands.append(command)
            try:
                time.sleep(0.05)
                image_name = command[command.index("-t") + 1]
                hash_label = next(
                    arg.split("=", 1)[1]
                    for arg in command
                    if arg.startswith(f"{SANDBOX_HASH_LABEL}=")
                )
                with state_lock:
                    built_hashes[image_name] = hash_label
            finally:
                with state_lock:
                    active_builds -= 1
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    monkeypatch.setattr(DockerExecutor, "ensure_available", lambda _self: None)

    executors = [DockerExecutor.for_category(Category.CRYPTO) for _ in range(4)]
    barrier = threading.Barrier(len(executors))
    errors: list[BaseException] = []

    def worker(ex: DockerExecutor) -> None:
        try:
            barrier.wait(timeout=5)
            ex.ensure_image()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(ex,)) for ex in executors]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    assert max_active_builds == 1
    assert [cmd[cmd.index("-t") + 1] for cmd in build_commands] == [
        "alice-sandbox:base",
        "alice-sandbox:crypto",
    ]
    assert all(ex._image_ready for ex in executors)


def test_graph_runtime_closes_persistent_executor_on_exit(tmp_path: Path) -> None:
    from alice_ctf.executor import CommandResult
    from alice_ctf.loop import AgentLoop
    from alice_ctf.schema import Challenge, Limits

    class ClosingExecutor:
        def __init__(self) -> None:
            self.closed = 0

        def run(self, command, *_args, **_kwargs):
            return CommandResult(command, 0, "ok\n", "", 0.01)

        def close(self) -> None:
            self.closed += 1

    class OneStepLLM:
        def __init__(self) -> None:
            self.items = [
                '{"action":"run_command","command":"echo hi"}',
                '{"action":"finish","status":"done","rationale":"Done."}',
            ]

        def complete(self, _messages, **_kwargs):
            return self.items.pop(0)

    executor = ClosingExecutor()
    loop = AgentLoop(
        challenge=Challenge(name="close-test", limits=Limits(max_steps=3)),
        challenge_dir=tmp_path,
        llm=OneStepLLM(),
        executor=executor,
        planning_steps=0,
    )
    assert loop.run().status == "done"
    assert executor.closed == 1
