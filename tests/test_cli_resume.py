from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import ai_ctfer.cli as cli
from ai_ctfer.loop import SolveResult
from ai_ctfer.schema import Challenge


runner = CliRunner()


@pytest.fixture
def saved_run(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    run_dir = tmp_path / ".ai-ctfer" / "runs" / "saved-run"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "checkpoints.sqlite").touch()
    challenge = Challenge(name="saved challenge")
    challenge.limits.max_steps = 17
    manifest = SimpleNamespace(
        challenge=challenge.model_dump(mode="json"),
        challenge_dir=str(tmp_path),
        language="en",
        planning_steps=3,
        run_id="stable-run-id",
    )
    monkeypatch.setattr(cli.RunManifest, "load", lambda _path: manifest)
    calls = []

    class StubLoop:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.logger = kwargs["logger"]

        def run(self):
            return SolveResult(status="done", run_dir=self.logger.run_dir)

    monkeypatch.setattr(cli, "AgentLoop", StubLoop)
    return SimpleNamespace(root=tmp_path, run_dir=run_dir, manifest=manifest, calls=calls, loop=StubLoop)


def test_resume_missing_run_has_actionable_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    result = runner.invoke(cli.app, ["resume", "missing", "--workdir", str(tmp_path)])

    assert result.exit_code == 1
    assert "Run not found" in result.output
    assert ".ai-ctfer" in result.output


def test_resume_rejects_stage_one_snapshot(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    run_dir = tmp_path / "legacy-run"
    run_dir.mkdir()
    (run_dir / "state.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "create_llm_client", lambda _: pytest.fail("No model should be initialized"))

    result = runner.invoke(cli.app, ["resume", str(run_dir)])

    assert result.exit_code == 1
    assert "stage 1" in result.output
    assert "cannot be resumed" in result.output


def test_resume_rejects_missing_checkpoint(saved_run) -> None:
    (saved_run.run_dir / "checkpoints.sqlite").unlink()

    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)])

    assert result.exit_code == 1
    assert "no recovery manifest/checkpoint" in result.output
    assert saved_run.calls == []


def test_resume_invalid_manifest_does_not_start_loop(saved_run, monkeypatch) -> None:
    def invalid_manifest(_path):
        raise ValueError("Unsupported manifest version")

    monkeypatch.setattr(cli.RunManifest, "load", invalid_manifest)
    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)])

    assert result.exit_code == 1
    assert "Unsupported manifest version" in result.output
    assert saved_run.calls == []


@pytest.mark.parametrize("reference", ["saved-run", "stable-run-id"])
def test_resume_resolves_names_and_ids_in_selected_challenge(saved_run, reference) -> None:
    result = runner.invoke(cli.app, ["resume", reference, "--workdir", str(saved_run.root)])

    assert result.exit_code == 0, result.output
    assert saved_run.calls[0]["logger"].run_dir == saved_run.run_dir
    assert saved_run.calls[0]["resume"] is True
    assert len(list((saved_run.root / ".ai-ctfer" / "runs").iterdir())) == 1


def test_resume_ambiguous_run_id_requires_directory(saved_run) -> None:
    (saved_run.run_dir.parent / "duplicate").mkdir()

    result = runner.invoke(cli.app, ["resume", "stable-run-id", "--workdir", str(saved_run.root)])

    assert result.exit_code == 1
    assert "Multiple runs" in result.output
    assert saved_run.calls == []


def test_resume_run_id_lookup_skips_invalid_manifests(saved_run, monkeypatch) -> None:
    invalid = saved_run.run_dir.parent / "invalid"
    invalid.mkdir()

    def load(path):
        if path == invalid:
            raise cli.EnvironmentMismatchError("Unsupported manifest version")
        return saved_run.manifest

    monkeypatch.setattr(cli.RunManifest, "load", load)
    result = runner.invoke(cli.app, ["resume", "stable-run-id", "--workdir", str(saved_run.root)])

    assert result.exit_code == 0, result.output
    assert saved_run.calls[0]["logger"].run_dir == saved_run.run_dir


def test_resume_uses_saved_configuration_and_language(saved_run) -> None:
    saved_run.manifest.language = "zh"
    (saved_run.root / "challenge.yml").write_text("name: changed on disk\n", encoding="utf-8")

    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)])

    assert result.exit_code == 0, result.output
    call = saved_run.calls[0]
    assert call["challenge"].name == "saved challenge"
    assert call["challenge"].limits.max_steps == 17
    assert call["planning_steps"] == 3
    assert call["language"] == "zh"
    assert "恢复运行" in result.output


def test_completed_resume_does_not_initialize_model(saved_run, monkeypatch) -> None:
    monkeypatch.setattr(cli, "create_llm_client", lambda _: pytest.fail("Completed run must not need an API key"))

    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)])

    assert result.exit_code == 0, result.output


def test_resume_initializes_model_only_when_requested(saved_run, monkeypatch) -> None:
    initialized = []

    class Client:
        def complete(self, messages, **kwargs):
            assert messages == []
            assert kwargs["model"] == "test-model"
            return "response"

    def create(config):
        initialized.append(config)
        return Client()

    monkeypatch.setattr(cli, "create_llm_client", create)

    def execute(loop):
        llm = saved_run.calls[0]["llm"]
        assert llm.complete([], model="test-model", temperature=None) == "response"
        assert llm.complete([], model="test-model", temperature=None) == "response"
        return SolveResult(status="done", run_dir=loop.logger.run_dir)

    monkeypatch.setattr(saved_run.loop, "run", execute)
    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)])

    assert result.exit_code == 0, result.output
    assert len(initialized) == 1


@pytest.mark.parametrize("error", [KeyboardInterrupt(), RuntimeError("workspace fingerprint changed")])
def test_resume_interruption_and_errors_keep_run_and_print_hint(saved_run, monkeypatch, error) -> None:
    def fail(_loop):
        raise error

    monkeypatch.setattr(saved_run.loop, "run", fail)
    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)], terminal_width=240)

    assert result.exit_code == (130 if isinstance(error, KeyboardInterrupt) else 1)
    assert "ai-ctfer resume" in result.output
    assert str(saved_run.run_dir) in result.output
    assert len(list(saved_run.run_dir.parent.iterdir())) == 1
    if isinstance(error, RuntimeError):
        assert "workspace fingerprint changed" in result.output


def test_resume_blocked_explains_uncertain_side_effects(saved_run, monkeypatch) -> None:
    monkeypatch.setattr(
        saved_run.loop,
        "run",
        lambda loop: SolveResult(status="recovery_blocked", run_dir=loop.logger.run_dir, reason="Unknown result for call 123"),
    )

    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)])

    assert result.exit_code == 1
    assert "Unknown result for call 123" in result.output
    assert "not replayed automatically" in result.output


def test_resume_success_preserves_writeup_flow(saved_run, monkeypatch) -> None:
    monkeypatch.setattr(
        saved_run.loop,
        "run",
        lambda loop: SolveResult(status="success", run_dir=loop.logger.run_dir, flag="flag{restored}"),
    )
    writes = []

    def write_artifacts(**kwargs):
        writes.append(kwargs)
        return SimpleNamespace(writeup_path=saved_run.root / "writeup.md", solve_path=saved_run.root / "solve.py")

    monkeypatch.setattr(cli, "write_success_artifacts", write_artifacts)
    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)])

    assert result.exit_code == 0, result.output
    assert "flag{restored}" in result.output
    assert writes[0]["challenge_dir"] == saved_run.root
    assert writes[0]["run_dir"] == saved_run.run_dir
    assert writes[0]["flag"] == "flag{restored}"


def test_already_completed_success_does_not_rewrite_artifacts(saved_run, monkeypatch) -> None:
    def completed(loop):
        saved_run.calls[0]["on_event"](
            "run_resumed", {"phase": "finished", "step": 9, "next_nodes": [], "completed": True},
        )
        return SolveResult(status="success", run_dir=loop.logger.run_dir, flag="flag{saved}")

    monkeypatch.setattr(saved_run.loop, "run", completed)
    monkeypatch.setattr(cli, "write_success_artifacts", lambda **_: pytest.fail("Existing artifacts must not be rewritten"))

    result = runner.invoke(cli.app, ["resume", str(saved_run.run_dir)])

    assert result.exit_code == 0, result.output
    assert "Checkpoint:" in result.output
    assert "step=9" in result.output
    assert "already complete" in result.output


def test_cli_resumes_real_checkpoint_after_interruption_without_repeating_tool(tmp_path: Path, monkeypatch) -> None:
    """Exercise the actual graph/manifest/ledger through separate CLI invocations."""
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.DockerExecutor, "persistence_identity", lambda _self: {"executor": "test"})
    monkeypatch.setattr(cli.DockerExecutor, "run", lambda *_: pytest.fail("This fixture uses only file tools"))

    class InterruptedModel:
        calls = 0

        def complete(self, _messages, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return json.dumps({"action": "call_tool", "tool": "write_file", "arguments": {"path": "evidence.txt", "content": "saved evidence"}})
            raise KeyboardInterrupt

    model = InterruptedModel()
    monkeypatch.setattr(cli, "create_llm_client", lambda _: model)
    first = runner.invoke(cli.app, ["solve", str(tmp_path), "--planning-steps", "0"])

    assert first.exit_code == 130, first.output
    assert "ai-ctfer r" in first.output
    run_dir, = (tmp_path / ".ai-ctfer" / "runs").iterdir()
    before = (run_dir / "tools.jsonl").read_text(encoding="utf-8")
    assert (run_dir / "work" / "evidence.txt").read_text(encoding="utf-8") == "saved evidence"

    resumed = runner.invoke(cli.app, [
        "r", "--fake-llm-response", '{"action":"finish","status":"done"}',
    ])

    assert resumed.exit_code == 0, resumed.output
    assert "Checkpoint:" in resumed.output
    assert "next=decide" in resumed.output
    assert (run_dir / "tools.jsonl").read_text(encoding="utf-8") == before
    assert len(list(run_dir.parent.iterdir())) == 1

    monkeypatch.setattr(cli, "create_llm_client", lambda _: pytest.fail("Completed checkpoint must not initialize a model"))
    completed = runner.invoke(cli.app, ["resume"])

    assert completed.exit_code == 0, completed.output
    assert (run_dir / "tools.jsonl").read_text(encoding="utf-8") == before


@pytest.mark.parametrize("command", ["resume", "r"])
@pytest.mark.parametrize("location", ["cwd", "option", "argument"])
def test_resume_latest_without_a_run_path(saved_run, monkeypatch, command, location) -> None:
    arguments = [command]
    if location == "cwd":
        monkeypatch.chdir(saved_run.root)
    elif location == "option":
        arguments += ["--workdir", str(saved_run.root)]
    else:
        arguments.append(str(saved_run.root))

    result = runner.invoke(cli.app, arguments)

    assert result.exit_code == 0, result.output
    assert saved_run.calls[0]["logger"].run_dir == saved_run.run_dir


def test_resume_empty_challenge_explains_how_to_start(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(cli.app, ["r"])

    assert result.exit_code == 1
    assert "No saved runs" in result.output
    assert "ai-ctfer s" in result.output


def test_latest_run_uses_creation_name_and_numeric_suffix(tmp_path) -> None:
    runs = tmp_path / ".ai-ctfer" / "runs"
    older = runs / "20261020_120000"
    older.mkdir(parents=True)
    for suffix in ["", "_2", "_9", "_10"]:
        (runs / f"20261021_120000{suffix}").mkdir()
    # Touching an older run must not make it the latest run.
    os.utime(older, (2000000000, 2000000000))
    (runs / "20991021_120000").write_text("not a run directory")

    assert cli._latest_run_dir(tmp_path) == runs / "20261021_120000_10"


@pytest.mark.parametrize("problem", ["missing_checkpoint", "legacy_snapshot", "invalid_manifest"])
def test_latest_invalid_run_does_not_fall_back_to_older_run(saved_run, monkeypatch, problem) -> None:
    latest = saved_run.run_dir.parent / "20991021_120000"
    latest.mkdir()
    (latest / "manifest.json").write_text("{}")
    (latest / "checkpoints.sqlite").touch()
    if problem == "missing_checkpoint":
        (latest / "checkpoints.sqlite").unlink()
    elif problem == "legacy_snapshot":
        (latest / "manifest.json").unlink()
        (latest / "checkpoints.sqlite").unlink()
        (latest / "state.json").write_text("{}")
    else:
        def load(path):
            if path == latest:
                raise ValueError("broken latest manifest")
            return saved_run.manifest
        monkeypatch.setattr(cli.RunManifest, "load", load)

    result = runner.invoke(cli.app, ["r", "-w", str(saved_run.root)])

    assert result.exit_code == 1
    assert saved_run.calls == []
    assert "broken latest manifest" in result.output if problem == "invalid_manifest" else "cannot be resumed" in result.output
