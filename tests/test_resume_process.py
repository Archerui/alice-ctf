"""Exercise on-disk recovery after abrupt process exit, without Docker or an API."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


WORKER = r'''
import json
import os
from pathlib import Path
import sys

from ai_ctfer.executor import CommandResult
from ai_ctfer.logger import RunLogger
from ai_ctfer.loop import AgentLoop
from ai_ctfer.persistence import ExecutionLedger, UncertainToolExecution
from ai_ctfer.schema import Challenge, Limits

challenge_dir = Path(sys.argv[1])
mode = sys.argv[2]
run_dir = challenge_dir / ".ai-ctfer" / "runs" / "process-recovery"

class FakeExecutor:
    def run(self, command, workdir, *args, **kwargs):
        counter = workdir / "executions.txt"
        with counter.open("a", encoding="utf-8") as handle:
            handle.write("executed\n")
            handle.flush()
            os.fsync(handle.fileno())
        if mode == "crash_unknown":
            os._exit(86)
        return CommandResult(command, 0, "observed evidence\n", "", 0.01)

class FakeLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        if mode == "resume":
            return '{"action":"finish","status":"done","rationale":"Recovered."}'
        if self.calls == 1:
            return '{"action":"run_command","command":"python3 investigate.py"}'
        os._exit(86)

if mode == "crash_completed":
    original_execute = ExecutionLedger.execute
    def execute_then_exit(self, *args, **kwargs):
        original_execute(self, *args, **kwargs)
        os._exit(86)
    ExecutionLedger.execute = execute_then_exit

loop = AgentLoop(
    challenge=Challenge(name="process-recovery", limits=Limits(max_steps=2)),
    challenge_dir=challenge_dir,
    llm=FakeLLM(),
    executor=FakeExecutor(),
    logger=RunLogger(run_dir),
    planning_steps=0,
    resume=mode == "resume",
)
try:
    result = loop.run()
except UncertainToolExecution as exc:
    print(json.dumps({"status": "recovery_blocked", "reason": str(exc)}))
else:
    print(json.dumps({"status": result.status, "reason": result.reason}))
'''


def run_worker(challenge_dir: Path, mode: str) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    environment["AI_CTFER_CONFIG_DIR"] = str(challenge_dir / ".ai-ctfer" / "config")
    return subprocess.run(
        [sys.executable, "-c", WORKER, str(challenge_dir), mode],
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize("crash_mode", ["crash_completed", "crash_model"])
def test_new_process_recovers_without_reexecuting_completed_tool(tmp_path: Path, crash_mode: str) -> None:
    (tmp_path / "input.txt").write_text("original attachment", encoding="utf-8")
    first = run_worker(tmp_path, crash_mode)
    assert first.returncode == 86, first.stderr

    resumed = run_worker(tmp_path, "resume")
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout)["status"] == "done"

    run_dir = tmp_path / ".ai-ctfer" / "runs" / "process-recovery"
    assert (run_dir / "work" / "executions.txt").read_text() == "executed\n"
    state = json.loads((run_dir / "state.json").read_text())
    assert state["step"] == 2
    assert len(state["tool_history"]) == 1
    assert len([entry for entry in state["history"] if entry["action"] == "run_command"]) == 1
    assert state["artifacts"]
    assert state["status"] == "done"


def test_new_process_refuses_to_replay_unknown_external_effect(tmp_path: Path) -> None:
    first = run_worker(tmp_path, "crash_unknown")
    assert first.returncode == 86, first.stderr

    resumed = run_worker(tmp_path, "resume")
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout)["status"] == "recovery_blocked"
    run_dir = tmp_path / ".ai-ctfer" / "runs" / "process-recovery"
    assert (run_dir / "work" / "executions.txt").read_text() == "executed\n"
