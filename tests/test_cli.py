from pathlib import Path

from typer.testing import CliRunner

import ai_ctfer.clean as clean_module
from ai_ctfer.cli import _command_summary, _llm_key_status, app
from ai_ctfer.loop import DEFAULT_PLANNING_STEPS
from ai_ctfer.model_interface import default_model_provider, model_names_help
from ai_ctfer.executor import CommandResult


runner = CliRunner()


def test_cli_init_writes_challenge_yml(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    result = runner.invoke(app, ["init", str(tmp_path)])

    assert result.exit_code == 0
    schema_text = (tmp_path / "challenge.yml").read_text(encoding="utf-8")
    assert "# category options: pwn, rev, crypto, web, forensics, misc, unknown" in schema_text
    assert f"# name options: {model_names_help()}" in schema_text
    assert f"name: {default_model_provider()}" in schema_text
    assert "description: |-" in schema_text
    assert "Flag format: flag{...}" in schema_text
    assert "flag_format:" not in schema_text
    assert "remote:" not in schema_text
    assert "temperature:" not in schema_text


def test_cli_doctor_runs_without_strict_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr("ai_ctfer.cli.shutil.which", lambda _name: None)
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert "ai-ctfer doctor" in result.output


def test_llm_key_status_accepts_openai_only() -> None:
    assert _llm_key_status(False, True, "en") == "OpenAI available"


def test_cli_language_persists(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))

    result = runner.invoke(app, ["language", "中文"])

    assert result.exit_code == 0
    assert "语言已设置为中文" in result.output
    assert (tmp_path / "config" / "config.yml").exists()

    result = runner.invoke(app, ["language"])

    assert result.exit_code == 0
    assert "当前语言：中文" in result.output


def test_cli_solve_with_fake_flag(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr("ai_ctfer.cli.DockerExecutor.ensure_image", lambda _self: None)
    monkeypatch.setattr(
        "ai_ctfer.cli.DockerExecutor.persistence_identity",
        lambda _self: {"image_id": "fake-cli-image", "image_context_hash": "fake-cli-context"},
    )
    monkeypatch.setattr(
        "ai_ctfer.cli.DockerExecutor.run",
        lambda _self, command, *_args: CommandResult(
            command=command, exit_code=0, stdout="flag{unit_test}\n", stderr="", duration_sec=0.01,
        ),
    )
    result = runner.invoke(
        app,
        [
            "solve",
            str(tmp_path),
            "--max-steps",
            "1",
            "--fake-llm-response",
            '{"action":"run_command","command":"printf \\"flag{unit_test}\\\\n\\"","rationale":"test"}',
        ],
    )

    assert result.exit_code == 0
    assert "flag{unit_test}" in result.output
    assert "Elapsed:" in result.output
    assert (tmp_path / ".ai-ctfer").exists()
    assert (tmp_path / "writeup.md").exists()
    assert (tmp_path / "solve.py").exists()


def test_cli_clean_runs_keeps_writeup_and_solve(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(clean_module, "_active_run_containers", lambda _runs_dir: [])
    (tmp_path / ".ai-ctfer" / "runs" / "unit").mkdir(parents=True)
    (tmp_path / "ai-ctfer-notes.md").write_text("intermediate notes\n", encoding="utf-8")
    (tmp_path / "writeup.md").write_text("keep\n", encoding="utf-8")
    (tmp_path / "solve.py").write_text("print('keep')\n", encoding="utf-8")

    result = runner.invoke(app, ["clean", str(tmp_path), "--runs"])

    assert result.exit_code == 0
    assert not (tmp_path / ".ai-ctfer").exists()
    assert not (tmp_path / "ai-ctfer-notes.md").exists()
    assert (tmp_path / "writeup.md").exists()
    assert (tmp_path / "solve.py").exists()


def test_cli_clean_defaults_to_all_targets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(clean_module, "_active_run_containers", lambda _runs_dir: [])
    docker_commands: list[list[str]] = []

    def fake_docker_cleanup(command: list[str], result: clean_module.CleanResult) -> None:
        docker_commands.append(command)
        result.messages.append(" ".join(command))

    monkeypatch.setattr(clean_module, "run_docker_cleanup", fake_docker_cleanup)
    (tmp_path / ".ai-ctfer" / "runs" / "unit").mkdir(parents=True)
    (tmp_path / "ai-ctfer-notes.md").write_text("intermediate notes\n", encoding="utf-8")
    (tmp_path / "writeup.md").write_text("keep\n", encoding="utf-8")
    (tmp_path / "solve.py").write_text("print('keep')\n", encoding="utf-8")

    result = runner.invoke(app, ["clean", str(tmp_path)])

    assert result.exit_code == 0
    assert not (tmp_path / ".ai-ctfer").exists()
    assert not (tmp_path / "ai-ctfer-notes.md").exists()
    assert (tmp_path / "writeup.md").exists()
    assert (tmp_path / "solve.py").exists()
    assert ["docker", "rmi", "ai-ctfer-sandbox:latest"] in docker_commands
    assert ["docker", "builder", "prune", "-f"] in docker_commands


def test_cli_short_aliases(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CTFER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(clean_module, "_active_run_containers", lambda _runs_dir: [])

    result = runner.invoke(app, ["i", str(tmp_path)])
    assert result.exit_code == 0
    assert (tmp_path / "challenge.yml").exists()

    result = runner.invoke(app, ["s", "--help"])
    assert result.exit_code == 0
    assert "--max-steps" in result.output

    (tmp_path / ".ai-ctfer" / "runs" / "unit").mkdir(parents=True)
    (tmp_path / "ai-ctfer-notes.md").write_text("intermediate notes\n", encoding="utf-8")
    result = runner.invoke(app, ["c", str(tmp_path), "--runs"])
    assert result.exit_code == 0
    assert not (tmp_path / ".ai-ctfer").exists()
    assert not (tmp_path / "ai-ctfer-notes.md").exists()


def test_command_summary_hides_exact_commands() -> None:
    summary = _command_summary(
        "cat /work/task.py",
        "运行 cat /work/task.py 查看源码",
        "zh",
    )

    assert summary == "检查题目附件"
    assert "cat" not in summary
    assert "/work" not in summary


def test_planning_default_is_fifty_steps() -> None:
    assert DEFAULT_PLANNING_STEPS == 50
