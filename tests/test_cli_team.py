from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console
from typer.testing import CliRunner

import alice_ctf.cli as cli
from alice_ctf.logger import RunLogger
from alice_ctf.loop import SolveResult
from alice_ctf.schema import Challenge


runner = CliRunner()


@pytest.fixture
def loops(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ALICE_CONFIG_DIR", str(tmp_path / "config"))
    calls = []
    monkeypatch.setattr(cli, "create_llm_client", lambda _config: object())

    def make_loop(kind):
        class StubLoop:
            def __init__(self, **kwargs):
                calls.append((kind, kwargs))
                self.challenge_dir = kwargs["challenge_dir"]
                self.logger = kwargs.get("logger") or RunLogger(tmp_path / "run")

            def run(self):
                return SolveResult(status="done", run_dir=self.logger.run_dir)

        return StubLoop

    monkeypatch.setattr(cli, "AgentLoop", make_loop("single"))
    monkeypatch.setattr(cli, "_create_team_loop", make_loop("team"))
    return calls


@pytest.mark.parametrize(
    ("arguments", "kind", "workers"),
    [
        ([], "single", None),
        (["--multi-agent"], "team", 2),
        (["--workers", "1"], "team", 1),
        (["--multi-agent", "--workers", "4"], "team", 4),
    ],
)
def test_solve_selects_single_or_team_mode(tmp_path: Path, loops, arguments, kind, workers) -> None:
    result = runner.invoke(cli.app, ["s", str(tmp_path), *arguments])

    assert result.exit_code == 0, result.output
    assert len(loops) == 1
    actual_kind, kwargs = loops[0]
    assert actual_kind == kind
    assert kwargs.get("workers") == workers
    assert "llm_factory" not in kwargs


@pytest.mark.parametrize("workers", ["0", "5", "-1"])
def test_invalid_worker_count_is_rejected_before_start(tmp_path: Path, loops, workers) -> None:
    result = runner.invoke(cli.app, ["solve", str(tmp_path), "--workers", workers])

    assert result.exit_code == 2, result.output
    assert loops == []


def test_team_passes_effective_configuration(tmp_path: Path, loops) -> None:
    schema = tmp_path / "custom.yml"
    schema.write_text("name: custom challenge\n", encoding="utf-8")

    result = runner.invoke(
        cli.app,
        ["solve", str(tmp_path), "--multi-agent", "--schema", str(schema),
         "--planning-steps", "3", "--max-steps", "8", "--model", "deepseek"],
    )

    assert result.exit_code == 0, result.output
    kind, kwargs = loops[0]
    assert kind == "team"
    assert kwargs["source_schema_path"] == schema
    assert kwargs["planning_steps"] == 3
    assert kwargs["challenge"].limits.max_steps == 8
    assert kwargs["challenge"].model.name == "deepseek"


def test_fake_response_reaches_every_team_role(tmp_path: Path, loops, monkeypatch) -> None:
    monkeypatch.setattr(cli, "create_llm_client", lambda _config: pytest.fail("Must remain offline"))
    response = '{"action":"finish","reason":"offline fixture"}'

    result = runner.invoke(
        cli.app, ["s", str(tmp_path), "--multi-agent", "--fake-llm-response", response],
    )

    assert result.exit_code == 0, result.output
    _, kwargs = loops[0]
    assert kwargs["llm"].complete([], model="test", temperature=None) == response
    for role in ("solver", "verifier"):
        client = kwargs["llm_factory"](role=role)
        assert client.complete([], model="test", temperature=None) == response


@pytest.fixture
def team_run(tmp_path: Path, loops, monkeypatch):
    run_dir = tmp_path / ".alice" / "runs" / "saved-team"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "checkpoints.sqlite").touch()
    challenge = Challenge(name="saved team challenge")
    challenge.limits.max_steps = 11
    manifest = SimpleNamespace(
        challenge=challenge.model_dump(mode="json"),
        challenge_dir=str(tmp_path),
        language="zh",
        planning_steps=7,
        run_id="team-run-id",
        team_config={"workers": 3},
    )
    monkeypatch.setattr(cli.RunManifest, "load", lambda _path: manifest)
    monkeypatch.setattr(cli, "create_llm_client", lambda _config: pytest.fail("Resume must initialize lazily"))
    return SimpleNamespace(root=tmp_path, run_dir=run_dir, manifest=manifest, calls=loops)


@pytest.mark.parametrize("reference", ["directory", "name", "id", "latest"])
def test_resume_restores_saved_team_mode_without_new_flags(team_run, reference) -> None:
    arguments = {
        "directory": ["--run", str(team_run.run_dir)],
        "name": [str(team_run.root), "--run", "saved-team"],
        "id": [str(team_run.root), "--run", "team-run-id"],
        "latest": [str(team_run.root)],
    }[reference]

    result = runner.invoke(cli.app, ["s", *arguments])

    assert result.exit_code == 0, result.output
    assert len(team_run.calls) == 1
    kind, kwargs = team_run.calls[0]
    assert kind == "team"
    assert kwargs["workers"] == 3
    assert kwargs["resume"] is True
    assert kwargs["logger"].run_dir == team_run.run_dir
    assert kwargs["language"] == "zh"
    assert kwargs["planning_steps"] == 7
    assert kwargs["challenge"].name == "saved team challenge"
    assert kwargs["challenge"].limits.max_steps == 11
    assert "llm_factory" not in kwargs


def test_fake_team_resume_does_not_create_real_worker_clients(team_run) -> None:
    response = '{"action":"finish","reason":"offline resume"}'
    result = runner.invoke(
        cli.app, ["solve", "--run", str(team_run.run_dir), "--fake-llm-response", response],
    )

    assert result.exit_code == 0, result.output
    _, kwargs = team_run.calls[0]
    assert kwargs["llm_factory"]().complete([], model="test", temperature=None) == response


@pytest.mark.parametrize("team_config", [None, "absent"])
def test_single_run_resume_remains_compatible(team_run, team_config) -> None:
    if team_config == "absent":
        del team_run.manifest.team_config
    else:
        team_run.manifest.team_config = team_config

    result = runner.invoke(cli.app, ["solve", "--run", str(team_run.run_dir)])

    assert result.exit_code == 0, result.output
    assert team_run.calls[0][0] == "single"
    assert "workers" not in team_run.calls[0][1]


def test_team_options_are_documented_in_solve_help() -> None:
    result = runner.invoke(cli.app, ["s", "--help"], terminal_width=240)

    assert result.exit_code == 0, result.output
    assert "--multi-agent" in result.output
    assert "--workers" in result.output
    assert "Maximum concurrent Solvers" in result.output


def test_child_progress_identifies_its_role_and_task_without_changing_single_agent_output(monkeypatch) -> None:
    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=240, color_system=None, highlight=False))

    cli._print_event("llm_wait", {"phase": "solve"}, "en")
    single_message = output.getvalue().strip()
    output.seek(0)
    output.truncate()
    cli._print_event("llm_wait", {"phase": "solve", "role": "solver", "task_id": "factor-a"}, "en")
    cli._print_event("tool_start", {
        "phase": "solve", "role": "verifier", "task_id": "verify-2", "tool": "read_file",
        "rationale": "Inspect the original input",
    }, "en")
    cli._print_event("tool_done", {
        "phase": "solve", "role": "solver", "task_id": "factor-b", "status": "error",
    }, "en")
    # Successful tool events are intentionally quiet and must not leave a label.
    cli._print_event("tool_done", {
        "phase": "solve", "role": "solver", "task_id": "silent-task", "status": "success",
    }, "en")

    lines = output.getvalue().splitlines()
    assert lines[0] == f"[solver:factor-a] {single_message}"
    assert lines[1].startswith("[verifier:verify-2] solve: Inspect the original input")
    assert lines[2].startswith("[solver:factor-b] ")
    assert len(lines) == 3


@pytest.fixture
def offline_team(tmp_path: Path, monkeypatch):
    """Exercise the real CLI, team graph and saved manifest without Docker/API calls."""
    monkeypatch.setenv("ALICE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(cli.DockerExecutor, "ensure_image", lambda _self: None)
    monkeypatch.setattr(
        cli.DockerExecutor,
        "persistence_identity",
        lambda ex: {"image_id": "cli-team-fixture", "image_context_hash": "fixture-v1",
                    "network": ex.network_mode, "profile": ex.profile.name},
    )
    monkeypatch.setattr(cli.DockerExecutor, "run", lambda *_args, **_kwargs: pytest.fail("No tool was requested"))
    return tmp_path


def test_real_team_cli_completed_run_resumes_without_model_or_new_run(offline_team, monkeypatch) -> None:
    monkeypatch.setattr(cli, "create_llm_client", lambda _config: pytest.fail("Must remain offline"))
    response = '{"action":"finish","status":"give_up","summary":"No candidate in this offline fixture."}'

    started = runner.invoke(
        cli.app, ["s", str(offline_team), "--workers", "3", "--fake-llm-response", response],
    )

    assert started.exit_code == 1, started.output
    assert "Finished with status: give_up" in started.output
    run_dir, = (offline_team / ".alice" / "runs").iterdir()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["team_config"]["workers"] == 3
    assert (run_dir / "checkpoints.sqlite").is_file()

    resumed = runner.invoke(cli.app, ["s", "--run", str(run_dir)])

    assert resumed.exit_code == 1, resumed.output
    assert "Checkpoint:" in resumed.output
    assert "Finished with status: give_up" in resumed.output
    assert list(run_dir.parent.iterdir()) == [run_dir]


def test_real_team_cli_resumes_interrupted_supervisor_in_original_run(offline_team, monkeypatch) -> None:
    class InterruptedClient:
        def complete(self, *_args, **_kwargs):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "create_llm_client", lambda _config: InterruptedClient())
    interrupted = runner.invoke(cli.app, ["s", str(offline_team), "--multi-agent", "--network", "none"])

    assert interrupted.exit_code == 130, interrupted.output
    assert "Resume with:" in interrupted.output
    run_dir, = (offline_team / ".alice" / "runs").iterdir()
    original_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert original_manifest["executor_identity"]["configuration"]["network"] == "none"

    monkeypatch.setattr(cli, "create_llm_client", lambda _config: pytest.fail("Must remain offline"))
    response = '{"action":"finish","status":"give_up","summary":"Recovered; no independently verified candidate."}'
    resumed = runner.invoke(cli.app, ["s", str(offline_team), "--fake-llm-response", response])

    assert resumed.exit_code == 1, resumed.output
    assert "Checkpoint:" in resumed.output
    assert "Finished with status: give_up" in resumed.output
    assert list(run_dir.parent.iterdir()) == [run_dir]
    assert json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")) == original_manifest
