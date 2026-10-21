"""Exercise the shell entry points without installing packages or using the network."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    project = tmp_path / "project with spaces"
    (project / "scripts").mkdir(parents=True)
    for relative in ("ai-ctfer", "scripts/install_cli.sh"):
        shutil.copy2(PROJECT_ROOT / relative, project / relative)
    return project


def fake_python(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, shutil, sys\n"
        "args = sys.argv[1:]\n"
        "record = {'args': args, 'cwd': os.getcwd()}\n"
        "with open(os.environ['FAKE_PYTHON_LOG'], 'a') as log:\n"
        "    log.write(json.dumps(record) + '\\n')\n"
        "if args[:2] == ['-m', 'venv']:\n"
        "    target = pathlib.Path(args[2]) / 'bin' / 'python'\n"
        "    target.parent.mkdir(parents=True)\n"
        "    shutil.copy2(__file__, target)\n"
        "if args[:1] == ['-c'] and os.environ.get('FAKE_PYTHON_TOO_OLD'):\n"
        "    sys.exit(1)\n"
        "if args[:2] == ['-m', 'ai_ctfer']:\n"
        "    sys.exit(int(os.environ.get('FAKE_PYTHON_EXIT', '0')))\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def environment(tmp_path: Path) -> dict[str, str]:
    return {**os.environ, "FAKE_PYTHON_LOG": str(tmp_path / "python-log.jsonl")}


def records(env: dict[str, str]) -> list[dict]:
    log = Path(env["FAKE_PYTHON_LOG"])
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def run_installer(checkout: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(checkout / "scripts/install_cli.sh"), *args],
        cwd=checkout.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_launcher_preserves_cwd_arguments_and_exit_status(checkout: Path, tmp_path: Path) -> None:
    fake_python(checkout / ".venv/bin/python")
    env = environment(tmp_path)
    env["FAKE_PYTHON_EXIT"] = "7"
    result = subprocess.run(
        [str(checkout / "ai-ctfer"), "solve", "a challenge", "--description", "$(literal)"],
        cwd=tmp_path,
        env=env,
        check=False,
    )
    assert result.returncode == 7
    assert records(env) == [{
        "args": ["-m", "ai_ctfer", "solve", "a challenge", "--description", "$(literal)"],
        "cwd": str(tmp_path),
    }]


def test_launcher_follows_relative_symlink_chain(checkout: Path, tmp_path: Path) -> None:
    fake_python(checkout / ".venv/bin/python")
    bin_dir = tmp_path / "user bin"
    bin_dir.mkdir()
    (bin_dir / "intermediate").symlink_to(os.path.relpath(checkout / "ai-ctfer", bin_dir))
    (bin_dir / "ai-ctfer").symlink_to("intermediate")
    env = environment(tmp_path)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = subprocess.run(["ai-ctfer", "resume", "."], cwd=tmp_path, env=env, check=False)
    assert result.returncode == 0
    assert records(env)[0] == {"args": ["-m", "ai_ctfer", "resume", "."], "cwd": str(tmp_path)}


def test_launcher_missing_environment_explains_setup(checkout: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [str(checkout / "ai-ctfer"), "--help"], cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "environment is missing" in result.stderr
    assert "scripts/install_cli.sh" in result.stderr
    assert not (checkout / ".venv").exists()


def test_installer_reuses_environment_and_is_idempotent(checkout: Path, tmp_path: Path) -> None:
    fake_python(checkout / ".venv/bin/python")
    env = environment(tmp_path)
    bin_dir = tmp_path / "user bin"
    for _ in range(2):
        result = run_installer(checkout, env, "--bin-dir", str(bin_dir))
        assert result.returncode == 0, result.stderr
        assert 'export PATH=' in result.stdout
        assert result.stdout.count('export PATH=') == 1
    assert (bin_dir / "ai-ctfer").resolve() == checkout / "ai-ctfer"
    assert [item["args"] for item in records(env)] == [
        ["-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)"],
        ["-m", "pip", "install", "-e", str(checkout)],
    ] * 2


def test_installer_creates_one_project_environment(checkout: Path, tmp_path: Path) -> None:
    bootstrap = tmp_path / "python 3.13"
    fake_python(bootstrap)
    env = environment(tmp_path)
    result = run_installer(checkout, env, "--bin-dir", "commands", "--python", str(bootstrap))
    assert result.returncode == 0, result.stderr
    assert (checkout / ".venv/bin/python").is_file()
    assert (tmp_path / "commands/ai-ctfer").resolve() == checkout / "ai-ctfer"
    calls = [item["args"] for item in records(env)]
    assert ["-m", "venv", str(checkout / ".venv")] in calls
    assert calls[-1] == ["-m", "pip", "install", "-e", str(checkout)]


@pytest.mark.parametrize("kind", ["file", "symlink", "broken_symlink"])
def test_installer_refuses_unrelated_command(checkout: Path, tmp_path: Path, kind: str) -> None:
    fake_python(checkout / ".venv/bin/python")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    command = bin_dir / "ai-ctfer"
    if kind == "file":
        command.write_text("existing command")
    else:
        target = tmp_path / "another-launcher"
        if kind == "symlink":
            target.write_text("other command")
        command.symlink_to(target)
    env = environment(tmp_path)
    result = run_installer(checkout, env, "--bin-dir", str(bin_dir))
    assert result.returncode == 1
    assert "Refusing to overwrite" in result.stderr
    assert not records(env)
    if kind == "file":
        assert command.read_text() == "existing command"
    else:
        assert command.readlink() == tmp_path / "another-launcher"


def test_installer_checks_python_version_before_creating_environment(checkout: Path, tmp_path: Path) -> None:
    bootstrap = tmp_path / "old-python"
    fake_python(bootstrap)
    env = {**environment(tmp_path), "FAKE_PYTHON_TOO_OLD": "1"}
    result = run_installer(checkout, env, "--bin-dir", str(tmp_path / "bin"), "--python", str(bootstrap))
    assert result.returncode == 1
    assert "Python 3.13 or newer is required" in result.stderr
    assert not (checkout / ".venv").exists()
    assert not (tmp_path / "bin").exists()


def test_installer_leaves_broken_environment_for_manual_repair(checkout: Path, tmp_path: Path) -> None:
    (checkout / ".venv").mkdir()
    env = environment(tmp_path)
    result = run_installer(checkout, env, "--bin-dir", str(tmp_path / "bin"))
    assert result.returncode == 1
    assert "Repair this environment" in result.stderr
    assert not records(env)


def test_installer_omits_path_hint_if_directory_is_on_path(checkout: Path, tmp_path: Path) -> None:
    fake_python(checkout / ".venv/bin/python")
    env = environment(tmp_path)
    bin_dir = tmp_path / "bin"
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = run_installer(checkout, env, "--bin-dir", str(bin_dir))
    assert result.returncode == 0, result.stderr
    assert 'export PATH=' not in result.stdout
    assert "hash -r" in result.stdout


def test_installer_reports_command_shadowed_earlier_on_path(checkout: Path, tmp_path: Path) -> None:
    fake_python(checkout / ".venv/bin/python")
    old_bin = tmp_path / "old environment" / "bin"
    old_bin.mkdir(parents=True)
    old_command = old_bin / "ai-ctfer"
    old_command.write_text("#!/usr/bin/env bash\nexit 7\n")
    old_command.chmod(0o755)
    bin_dir = tmp_path / "bin"
    env = environment(tmp_path)
    env["PATH"] = f"{old_bin}:{bin_dir}:{env['PATH']}"
    result = run_installer(checkout, env, "--bin-dir", str(bin_dir))
    assert result.returncode == 0, result.stderr
    assert f"currently takes precedence: {old_command}" in result.stdout
    assert f'export PATH={bin_dir}:"$PATH"' in result.stdout
    assert "hash -r" in result.stdout
    assert "ai-ctfer s\n  ai-ctfer r" in result.stdout
    assert old_command.read_text() == "#!/usr/bin/env bash\nexit 7\n"
    assert (bin_dir / "ai-ctfer").resolve() == checkout / "ai-ctfer"


def test_installer_help_and_unknown_options_do_not_install(checkout: Path, tmp_path: Path) -> None:
    env = environment(tmp_path)
    help_result = run_installer(checkout, env, "--help")
    assert help_result.returncode == 0
    assert "Usage:" in help_result.stdout
    invalid_result = run_installer(checkout, env, "--surprise")
    assert invalid_result.returncode == 2
    assert "Unknown option" in invalid_result.stderr
    assert not records(env)
