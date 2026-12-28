from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from alice_ctf.executor import (
    DockerExecutor,
    SANDBOX_HASH_LABEL,
    docker_network_mode,
    sandbox_context_hash,
    truncate_text,
)
from alice_ctf.schema import Remote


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


@pytest.mark.parametrize("network_mode", ["none", "bridge"])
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

    build_kwargs = calls[1][1]
    build_command = calls[1][0]
    assert "--label" in build_command
    assert any(part.startswith(f"{SANDBOX_HASH_LABEL}=") for part in build_command)
    assert build_kwargs["stdout"] is not None
    assert build_kwargs["stderr"] is not None
    assert build_kwargs["check"] is False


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
