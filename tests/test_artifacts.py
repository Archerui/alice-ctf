import json
from pathlib import Path

import pytest

from ai_ctfer.artifacts import write_success_artifacts
from ai_ctfer.artifacts import failed_event_reason
from ai_ctfer.schema import Category, Challenge


def test_write_success_artifacts_copies_existing_solve_script(tmp_path: Path) -> None:
    run_dir = tmp_path / ".ai-ctfer" / "runs" / "unit"
    work = run_dir / "work"
    work.mkdir(parents=True)
    (work / "solve.py").write_text("print('flag{ok}')\n", encoding="utf-8")
    (run_dir / "summary.md").write_text("# summary\n", encoding="utf-8")
    (run_dir / "trace.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-05-24T09:00:00+00:00",
                "event": "command_result",
                "action": {"command": "python3 solve.py", "rationale": "run solver"},
                "result": {"exit_code": 0, "stdout": "flag{ok}\n", "stderr": ""},
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": "2026-05-24T09:01:10+00:00",
                "event": "command_result",
                "action": {"command": "curl http://target/missing", "rationale": "check hidden path"},
                "result": {"exit_code": 0, "stdout": "HTTP/1.1 404 Not Found\n", "stderr": ""},
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": "2026-05-24T09:02:05+00:00",
                "event": "success",
                "flag": "flag{ok}",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    artifacts = write_success_artifacts(
        challenge_dir=tmp_path,
        run_dir=run_dir,
        challenge=Challenge(name="unit", category=Category.CRYPTO, description="demo"),
        flag="flag{ok}",
        language="en",
    )

    assert artifacts.writeup_path.exists()
    assert artifacts.solve_path.name == "solve.py"
    assert "Final flag: flag{ok}" in artifacts.solve_path.read_text(encoding="utf-8")
    writeup = artifacts.writeup_path.read_text(encoding="utf-8")
    assert "flag{ok}" in writeup
    assert "Elapsed: 2m 5s" in writeup
    assert "Brief Failed Attempts" in writeup
    assert "404" in writeup


def test_write_success_artifacts_generates_fallback_script(tmp_path: Path) -> None:
    run_dir = tmp_path / ".ai-ctfer" / "runs" / "unit"
    run_dir.mkdir(parents=True)

    artifacts = write_success_artifacts(
        challenge_dir=tmp_path,
        run_dir=run_dir,
        challenge=Challenge(name="unit", description="demo"),
        flag="flag{fallback}",
        language="zh",
    )

    solve_text = artifacts.solve_path.read_text(encoding="utf-8")
    writeup = artifacts.writeup_path.read_text(encoding="utf-8")
    assert "最终 flag: flag{fallback}" in solve_text
    assert "耗时：未知" in writeup
    assert "print(FLAG)" in solve_text


def test_failed_attempt_does_not_treat_hex_404_as_http_404() -> None:
    reason = failed_event_reason(
        {"event": "command_result"},
        {"exit_code": 0, "stdout": "encrypted flag hex: 0a4040ff", "stderr": ""},
        "zh",
    )

    assert reason is None


def export_with_commands(tmp_path: Path, events: list[dict]):
    run_dir = tmp_path / ".ai-ctfer" / "runs" / "unit"
    work = run_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "solve.py").write_text("raise RuntimeError('stale failed solver')\n", encoding="utf-8")
    (work / "solve_flag.py").write_text("print('flag{ok}')  # successful solver\n", encoding="utf-8")
    (run_dir / "trace.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    return write_success_artifacts(
        challenge_dir=tmp_path, run_dir=run_dir,
        challenge=Challenge(name="unit"), flag="flag{ok}", language="en",
    )


def command_event(command: str, *, exit_code=0, timed_out=False, stdout="flag{ok}\n") -> dict:
    return {
        "event": "command_result",
        "action": {"command": command},
        "result": {"exit_code": exit_code, "timed_out": timed_out, "stdout": stdout, "stderr": ""},
    }


@pytest.mark.parametrize("command", [
    "python3 solve_flag.py",
    "python3 -u /work/solve_flag.py",
    "env OPENBLAS_NUM_THREADS=1 python3 solve_flag.py",
    "./solve_flag.py",
    # The command used in the reported Static-Diffie-Cult run. The older
    # solve.py timed out, then this differently named script actually succeeded.
    "cd /work && head -3 solve_flag.py && echo '---run---' && "
    "timeout 550 ./venv/bin/python solve_flag.py 2>&1 | tail -80; echo EXIT:${PIPESTATUS[0]}",
])
def test_export_selects_script_from_successful_command_not_fixed_filename(tmp_path: Path, command: str) -> None:
    output = export_with_commands(tmp_path, [
        command_event("python3 solve.py", exit_code=124, timed_out=True, stdout=""),
        command_event(command, stdout="flag{ok}\nEXIT:0\n"),
        command_event("cat solve.py"),  # A later source inspection is not execution.
    ])

    assert output.solve_path.name == "solve_flag.py"
    assert "successful solver" in output.solve_path.read_text()
    assert "stale failed solver" not in output.solve_path.read_text()
    assert not (tmp_path / "solve.py").exists()


@pytest.mark.parametrize("event", [
    command_event("python3 solve.py", exit_code=124, timed_out=True),
    command_event("python3 solve.py", exit_code=1),
    command_event("python3 solve.py", timed_out=True),
    command_event("python3 solve.py; echo EXIT:$?", stdout="flag{ok}\nEXIT:1\n"),
    command_event("cat solve.py"),
    command_event("grep flag solve.py"),
    command_event("python3 solve.py 'flag{ok}'"),
    command_event("python3 solve.py && python3 solve_flag.py"),
    command_event("python3 missing.py"),
    command_event("python3 solve.py", stdout="no solution yet"),
    command_event("python3 solve.py || echo recovered"),
])
def test_export_without_unambiguous_success_evidence_is_result_only(tmp_path: Path, event: dict) -> None:
    output = export_with_commands(tmp_path, [event])

    assert output.solve_path.name == "solve.py"
    text = output.solve_path.read_text()
    assert "stale failed solver" not in text
    assert "printing it is not a reproduction" in text
    assert "subprocess" not in text
    assert "Reproduction: result only" in output.writeup_path.read_text()


def test_export_without_logs_does_not_guess_from_script_names(tmp_path: Path) -> None:
    output = export_with_commands(tmp_path, [])

    assert "stale failed solver" not in output.solve_path.read_text()
    assert "print(FLAG)" in output.solve_path.read_text()


def test_export_resolves_relative_script_after_cd(tmp_path: Path) -> None:
    work = tmp_path / ".ai-ctfer" / "runs" / "unit" / "work"
    (work / "solution dir").mkdir(parents=True)
    (work / "solution dir" / "recover.py").write_text("# actual script\n")
    output = export_with_commands(tmp_path, [command_event("cd 'solution dir' && python3 recover.py")])

    assert output.solve_path.name == "recover.py"
    assert "# actual script" in output.solve_path.read_text()


@pytest.mark.parametrize("command", ["python3 linked.py", "python3 ../outside.py", "python3 /tmp/outside.py"])
def test_export_never_follows_script_outside_workspace(tmp_path: Path, command: str) -> None:
    run_dir = tmp_path / ".ai-ctfer" / "runs" / "unit"
    work = run_dir / "work"
    work.mkdir(parents=True)
    outside = run_dir / "outside.py"
    outside.write_text("# private unrelated file\n")
    (work / "linked.py").symlink_to(outside)
    output = export_with_commands(tmp_path, [command_event(command)])

    assert "private unrelated file" not in output.solve_path.read_text()
    assert "print(FLAG)" in output.solve_path.read_text()
