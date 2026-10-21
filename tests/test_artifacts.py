import json
from pathlib import Path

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
