from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from ai_ctfer.executor import (
    DockerExecutor,
    SANDBOX_HASH_LABEL,
    docker_network_mode,
    sandbox_context_hash,
    truncate_text,
)
from ai_ctfer.schema import Remote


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
        captured["command"] = command

        class Completed:
            returncode = 0
            stdout = ""
            stderr = ""

        return Completed()

    monkeypatch.setattr("ai_ctfer.executor.os.getuid", lambda: 1234)
    monkeypatch.setattr("ai_ctfer.executor.os.getgid", lambda: 5678)
    monkeypatch.setattr("ai_ctfer.executor.subprocess.run", fake_run)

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

    monkeypatch.setattr("ai_ctfer.executor.subprocess.run", fake_run)
    executor = DockerExecutor(network_mode=network_mode)
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    executor.run("true", tmp_path, Remote(host="chall.test", port=31337), 1, 1000)

    assert len(commands) == 1
    command = commands[0]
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

    monkeypatch.setattr("ai_ctfer.executor.subprocess.run", fake_run)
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
        if timeout:
            raise subprocess.TimeoutExpired(command, 1, output=stdout.encode(), stderr=stderr.encode())
        return SimpleNamespace(returncode=0, stdout=stdout, stderr=stderr)

    monkeypatch.setattr("ai_ctfer.executor.subprocess.run", fake_run)
    executor = DockerExecutor()
    monkeypatch.setattr(executor, "ensure_image", lambda: None)
    result = executor.run("example", tmp_path, Remote(), 1, 100)

    assert result.truncated
    assert result.timed_out is timeout
    assert len(result.stdout) < len(stdout)
    assert result.raw_stdout == stdout
    assert result.raw_stderr == stderr
