import json
import subprocess
from pathlib import Path

import pytest

import ai_ctfer.clean as clean_module
from ai_ctfer.clean import clean_ai_ctfer
from ai_ctfer.persistence import RunLock


@pytest.fixture
def saved_run(tmp_path: Path) -> Path:
    run = tmp_path / ".ai-ctfer" / "runs" / "old-run"
    (run / "work").mkdir(parents=True)
    (run / "state.json").write_text('{"status":"success"}')
    (tmp_path / "ai-ctfer-notes.md").write_text("saved evidence")
    return run


def _mock_containers(monkeypatch, containers: list[dict]) -> list[list[str]]:
    commands = []
    monkeypatch.setattr(clean_module.shutil, "which", lambda _name: "/usr/bin/docker")

    def run(command, **kwargs):
        commands.append(command)
        if command == ["docker", "ps", "--quiet"]:
            output = "\n".join(container["Id"] for container in containers)
        elif command[:4] == ["docker", "inspect", "--type", "container"]:
            assert len(command) == 5
            output = json.dumps([container for container in containers if container["Id"] == command[-1]])
        else:
            raise AssertionError(f"Unexpected Docker mutation: {command}")
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(clean_module.subprocess, "run", run)
    return commands


def _container(source: Path, *, running: bool = True, mount_type: str = "bind") -> dict:
    return {
        "Id": "abcdef0123456789",
        "Name": "/old-sandbox",
        "State": {"Running": running},
        "Mounts": [{"Type": mount_type, "Source": str(source), "Destination": "/work"}],
    }


@pytest.mark.parametrize("workspace", ["work", "agents/solver-1/run/work"])
def test_clean_refuses_orphan_container_before_deleting_anything(saved_run, monkeypatch, workspace):
    challenge = saved_run.parents[2]
    commands = _mock_containers(monkeypatch, [_container(saved_run / workspace)])

    result = clean_ai_ctfer(workdir=challenge)

    assert not result.ok
    assert "abcdef012345 (old-sandbox)" in result.errors[0]
    assert (saved_run / "state.json").exists()
    assert (challenge / "ai-ctfer-notes.md").exists()
    assert len(commands) == 2  # No image/cache cleanup on a blocked run cleanup.


@pytest.mark.parametrize("workspace", [".", "agents/solver-1/run"])
def test_clean_refuses_active_run_even_between_docker_calls(saved_run, monkeypatch, workspace):
    monkeypatch.setattr(clean_module.shutil, "which", lambda _name: None)
    with RunLock(saved_run / workspace):
        result = clean_ai_ctfer(workdir=saved_run.parents[2], runs=True)

    assert not result.ok
    assert "Run is still active" in result.errors[0]
    assert (saved_run / "state.json").exists()


def test_offline_cleanup_removes_stale_unlocked_run(saved_run, monkeypatch):
    monkeypatch.setattr(clean_module.shutil, "which", lambda _name: None)
    with RunLock(saved_run):
        pass
    challenge = saved_run.parents[2]
    (challenge / "writeup.md").write_text("keep")
    (challenge / "solve.py").write_text("keep")

    result = clean_ai_ctfer(workdir=challenge, runs=True)

    assert result.ok
    assert any("checked run locks only" in message for message in result.messages)
    assert not (challenge / ".ai-ctfer").exists()
    assert not (challenge / "ai-ctfer-notes.md").exists()
    assert (challenge / "writeup.md").exists()
    assert (challenge / "solve.py").exists()


@pytest.mark.parametrize("kind", ["other-challenge", "same-prefix", "exited", "volume"])
def test_clean_ignores_unrelated_or_exited_containers(saved_run, monkeypatch, kind):
    source = saved_run / "work"
    if kind == "other-challenge":
        source = saved_run.parents[3] / "other" / ".ai-ctfer" / "runs" / "one" / "work"
    if kind == "same-prefix":
        source = saved_run.parents[2] / ".ai-ctfer-other" / "runs" / "one" / "work"
    container = _container(source, running=kind != "exited", mount_type="volume" if kind == "volume" else "bind")
    _mock_containers(monkeypatch, [container])

    result = clean_ai_ctfer(workdir=saved_run.parents[2], runs=True)

    assert result.ok
    assert not saved_run.exists()


def test_clean_checks_orphan_mount_even_after_run_directory_was_removed(tmp_path, monkeypatch):
    (tmp_path / "ai-ctfer-notes.md").write_text("keep")
    _mock_containers(monkeypatch, [_container(tmp_path / ".ai-ctfer" / "runs" / "missing" / "work")])

    result = clean_ai_ctfer(workdir=tmp_path, runs=True)

    assert not result.ok
    assert (tmp_path / "ai-ctfer-notes.md").exists()


@pytest.mark.parametrize("failure", ["permission", "timeout", "missing-command", "invalid-inspect"])
def test_clean_preserves_records_when_docker_check_fails(saved_run, monkeypatch, failure):
    monkeypatch.setattr(clean_module.shutil, "which", lambda _name: "/usr/bin/docker")

    def run(command, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 10)
        if failure == "missing-command":
            raise FileNotFoundError("docker vanished")
        if failure == "permission":
            return subprocess.CompletedProcess(command, 1, "", "permission denied")
        return subprocess.CompletedProcess(command, 0, "abc\n" if command[1] == "ps" else "{}", "")

    monkeypatch.setattr(clean_module.subprocess, "run", run)

    result = clean_ai_ctfer(workdir=saved_run.parents[2], runs=True)

    assert not result.ok
    assert "Cannot check running Docker containers" in result.errors[0]
    assert (saved_run / "state.json").exists()
    assert (saved_run.parents[2] / "ai-ctfer-notes.md").exists()


def test_cleanup_releases_locks_after_container_check_failure(saved_run, monkeypatch):
    with RunLock(saved_run):
        pass
    _mock_containers(monkeypatch, [_container(saved_run / "work")])

    assert not clean_ai_ctfer(workdir=saved_run.parents[2], runs=True).ok

    with RunLock(saved_run):
        assert (saved_run / "state.json").exists()


def test_image_only_cleanup_does_not_check_or_delete_run_files(saved_run, monkeypatch):
    commands = []
    monkeypatch.setattr(clean_module, "run_docker_cleanup", lambda command, _result: commands.append(command))
    monkeypatch.setattr(clean_module, "_active_run_containers", lambda _path: pytest.fail("unexpected check"))

    result = clean_ai_ctfer(workdir=saved_run.parents[2], image=True)

    assert result.ok
    assert commands == [["docker", "rmi", clean_module.DEFAULT_IMAGE_NAME]]
    assert (saved_run / "state.json").exists()


@pytest.mark.parametrize("still_active", [False, True])
@pytest.mark.parametrize("error_prefix", ["Error: No such object: ", "Error response from daemon: No such container: "])
def test_clean_handles_container_removed_between_ps_and_inspect(saved_run, monkeypatch, still_active, error_prefix):
    gone_id = "123456789abc"
    live = _container(saved_run / "work" if still_active else saved_run.parents[3] / "unrelated")
    monkeypatch.setattr(clean_module.shutil, "which", lambda _name: "/usr/bin/docker")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command == ["docker", "ps", "--quiet"]:
            return subprocess.CompletedProcess(command, 0, f"{gone_id}\n{live['Id']}\n", "")
        assert command[:4] == ["docker", "inspect", "--type", "container"]
        assert len(command) == 5
        if command[-1] == gone_id:
            return subprocess.CompletedProcess(command, 1, "[]\n", f"{error_prefix}{gone_id}\n")
        assert command[-1] == live["Id"]
        return subprocess.CompletedProcess(command, 0, json.dumps([live]), "")

    monkeypatch.setattr(clean_module.subprocess, "run", run)

    result = clean_ai_ctfer(workdir=saved_run.parents[2], runs=True)

    assert len(commands) == 3  # A disappeared container must not skip remaining IDs.
    assert result.ok is not still_active
    assert saved_run.exists() is still_active
    if still_active:
        assert "abcdef012345 (old-sandbox)" in result.errors[0]


@pytest.mark.parametrize(
    ("stdout", "stderr"),
    [
        ("", "permission denied while trying to connect to the Docker daemon socket"),
        ("", "Cannot connect to the Docker daemon"),
        ("[]", "Error: No such container: another-id"),
        ("[]", "Error: No such container: abc\npermission denied"),
        ("malformed data", "Error: No such container: abc"),
    ],
)
def test_clean_does_not_ignore_other_inspection_failures(saved_run, monkeypatch, stdout, stderr):
    monkeypatch.setattr(clean_module.shutil, "which", lambda _name: "/usr/bin/docker")

    def run(command, **kwargs):
        if command == ["docker", "ps", "--quiet"]:
            return subprocess.CompletedProcess(command, 0, "abc\n", "")
        assert command == ["docker", "inspect", "--type", "container", "abc"]
        return subprocess.CompletedProcess(command, 1, stdout, stderr)

    monkeypatch.setattr(clean_module.subprocess, "run", run)

    result = clean_ai_ctfer(workdir=saved_run.parents[2], runs=True)

    assert not result.ok
    assert "Cannot check running Docker containers" in result.errors[0]
    assert (saved_run / "state.json").exists()
    assert (saved_run.parents[2] / "ai-ctfer-notes.md").exists()
