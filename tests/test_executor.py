from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from alice_ctf.executor import (
    BUILD_CACHE_PRUNE_UNTIL,
    DockerExecutor,
    MANAGED_CONTAINER_LABEL,
    SANDBOX_HASH_LABEL,
    SANDBOX_PROFILE_LABEL,
    docker_network_mode,
    sandbox_context_hash,
    sandbox_profile_for_category,
    truncate_text,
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


def test_docker_executor_runs_as_host_user(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_ensure_image() -> None:
        return None

    def fake_run(command, **kwargs):
        if command[:2] == ["docker", "create"]:
            captured["command"] = command

        class Completed:
            returncode = 0
            stdout = ""
            stderr = ""

        return Completed()

    monkeypatch.setattr("alice_ctf.executor.os.getuid", lambda: 1234)
    monkeypatch.setattr("alice_ctf.executor.os.getgid", lambda: 5678)
    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)

    executor = DockerExecutor()
    executor.ensure_image = fake_ensure_image
    executor.run("true", tmp_path, Remote(), 1, 1000)

    assert "--user" in captured["command"]
    assert "1234:5678" in captured["command"]


@pytest.mark.parametrize("network_mode", ["none", "bridge", "alice-blind-net"])
def test_docker_dispatch_enforces_configured_network(monkeypatch, tmp_path, network_mode):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor(network_mode=network_mode)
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


def test_ensure_image_reaps_stale_exited_managed_containers(monkeypatch) -> None:
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[:2] == ["docker", "ps"]:
            return SimpleNamespace(returncode=0, stdout="dead1\ndead2\n", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            # Return matching context hash so no rebuild is needed.
            from importlib import resources
            with resources.as_file(resources.files("alice_ctf").joinpath("sandbox")) as sandbox_dir:
                return SimpleNamespace(returncode=0, stdout=sandbox_context_hash(sandbox_dir, profile="base") + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    monkeypatch.setattr(DockerExecutor, "ensure_available", lambda _self: None)

    executor = DockerExecutor()
    executor.ensure_image()

    assert [
        "docker", "ps", "-aq",
        "--filter", f"label={MANAGED_CONTAINER_LABEL}",
        "--filter", "status=exited",
        "--filter", "status=dead",
    ] in commands
    assert ["docker", "rm", "--force", "dead1", "dead2"] in commands
    assert not any(cmd[:2] == ["docker", "build"] for cmd in commands)
    assert not any(cmd[:2] == ["docker", "builder"] for cmd in commands)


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


@pytest.mark.parametrize("timeout", [False, True])
def test_executor_preserves_full_output_for_artifacts(monkeypatch, tmp_path, timeout):
    stdout = "line\n" * 1000
    stderr = "details\n" * 300

    def fake_run(command, **kwargs):
        if command[:2] in (["docker", "rm"], ["docker", "create"]):
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if timeout:
            raise subprocess.TimeoutExpired(command, 1, output=stdout.encode(), stderr=stderr.encode())
        return SimpleNamespace(returncode=0, stdout=stdout, stderr=stderr)

    monkeypatch.setattr("alice_ctf.executor.subprocess.run", fake_run)
    executor = DockerExecutor()
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    result = executor.run("example", tmp_path, Remote(), 1, 100)

    assert result.truncated
    assert result.timed_out is timeout
    assert len(result.stdout) < len(stdout)
    assert result.raw_stdout == stdout
    assert result.raw_stderr == stderr


@pytest.mark.parametrize("outcome", ["success", "timeout", "interrupt", "error"])
def test_command_container_is_reaped_on_every_exit(monkeypatch, tmp_path, outcome):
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
    executor = DockerExecutor()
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
    executor = DockerExecutor()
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
    executor = DockerExecutor()
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    if interrupted:
        with pytest.raises(KeyboardInterrupt) as error:
            executor.run("true", tmp_path, Remote(), 1, 1000)
        assert "alice-command-" in error.value.__notes__[0]
        assert "Cannot clean up sandbox" in caplog.text
    else:
        # An exception being handled by the caller must not hide this failure.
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


def test_for_category_crypto_lazy_builds_base_then_crypto_and_sets_memory(monkeypatch, tmp_path: Path) -> None:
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
    assert executor.profile.memory == "2g"
    assert executor.persistence_identity()["profile"] == "crypto"

    executor.run("sage --version", tmp_path, Remote(), 1, 1000)

    assert len(build_commands) == 2
    assert build_commands[0][build_commands[0].index("-t") + 1] == "alice-sandbox:base"
    assert build_commands[0][build_commands[0].index("-f") + 1].endswith("Dockerfile.base")
    assert f"{SANDBOX_PROFILE_LABEL}=base" in build_commands[0]
    assert build_commands[1][build_commands[1].index("-t") + 1] == "alice-sandbox:crypto"
    assert build_commands[1][build_commands[1].index("-f") + 1].endswith("Dockerfile.crypto")
    assert f"{SANDBOX_PROFILE_LABEL}=crypto" in build_commands[1]
    assert create_commands[0][create_commands[0].index("--memory") + 1] == "2g"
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
