import json
from pathlib import Path
from typing import Callable

import pytest

from alice_ctf.artifact_store import ArtifactStore
from alice_ctf.executor import CommandResult
from alice_ctf.loop import AgentLoop
from alice_ctf.schema import Category, Challenge, Limits
from alice_ctf.state import RunState


class FakeExecutor:
    def __init__(self, result: CommandResult | BaseException | None = None) -> None:
        self.result = result
        self.calls: list[str] = []

    def run(self, command: str, *_args, **_kwargs) -> CommandResult:
        self.calls.append(command)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result or CommandResult(command, 0, "", "", 0.01)


class SequenceLLM:
    def __init__(self, responses: list[str | BaseException | Callable]) -> None:
        self.responses = list(responses)
        self.messages: list[list[dict[str, str]]] = []

    def complete(self, messages, **_kwargs) -> str:
        self.messages.append(messages)
        if not self.responses:
            raise AssertionError("No fake model response remains")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response(messages) if callable(response) else response


def tool(name: str, **arguments) -> str:
    return json.dumps({"action": "call_tool", "tool": name, "arguments": arguments})


def journal(loop: AgentLoop) -> list[dict]:
    return [json.loads(line) for line in loop.logger.tools_path.read_text(encoding="utf-8").splitlines()]


def test_planning_and_solve_use_file_tools_with_consistent_state_and_journal(tmp_path: Path) -> None:
    llm = SequenceLLM([
        tool("write_file", path="planning.txt", content="inspect input\n"),
        tool("read_file", path="planning.txt"),
        tool("list_files"),
        json.dumps({"action": "set_plan", "summary": "Inspect and prepare", "chosen_strategy": "write a solver", "steps": ["prepare solver"]}),
        tool("write_file", path="solve.py", content="print('ready')\n"),
        tool("read_file", path="solve.py"),
        tool("list_files"),
        '{"action":"finish","status":"done","rationale":"prepared"}',
    ])
    executor = FakeExecutor()
    loop = AgentLoop(
        challenge=Challenge(name="files", limits=Limits(max_steps=4)), challenge_dir=tmp_path,
        llm=llm, executor=executor, planning_steps=4,
    )

    result = loop.run()
    saved = RunState.load(loop.logger.state_path)
    entries = journal(loop)
    calls = [entry["call"] for entry in entries if entry["event"] == "tool_call"]
    results = [entry["result"] for entry in entries if entry["event"] == "tool_result"]
    history = [entry for entry in saved.history if entry["action"] == "call_tool"]

    assert result.status == saved.status == "done"
    assert saved.phase == "finished"
    assert saved.pending_tool_call is None
    assert executor.calls == []
    assert len(history) == len(calls) == len(results) == len(saved.tool_history) == 6
    assert [entry["phase"] for entry in history] == ["planning"] * 3 + ["solve"] * 3
    assert len(saved.planning_history) == 3
    assert [entry["call_id"] for entry in calls] == [entry["call_id"] for entry in results]
    assert [entry["call_id"] for entry in history] == [record.call_id for record in saved.tool_history]
    assert all(entry["status"] == "success" for entry in results)
    assert all(entry["run_id"] == saved.run_id and entry["workspace_id"] == saved.workspace_id for entry in calls)
    assert saved.artifacts
    store = ArtifactStore(result.run_dir)
    expected_artifact_ids = set()
    for record, tool_result in zip(saved.tool_history, results, strict=True):
        assert record.artifact_ids == [ref["artifact_id"] for ref in tool_result["artifacts"]]
        for ref in tool_result["artifacts"]:
            expected_artifact_ids.add(ref["artifact_id"])
            assert saved.artifacts[ref["artifact_id"]].model_dump(mode="json") == ref
            assert store.get(ref["artifact_id"]).source_call_id == record.call_id
    assert set(saved.artifacts) == expected_artifact_ids
    assert (loop.logger.work_dir / "solve.py").read_text(encoding="utf-8") == "print('ready')\n"
    assert not (tmp_path / "solve.py").exists()
    assert "read_file" in llm.messages[0][-1]["content"]
    assert not llm.responses


@pytest.mark.parametrize(
    ("name", "arguments", "error_code"),
    [
        ("missing_tool", {}, "unknown_tool"),
        ("run_command", {"command": 7}, "invalid_arguments"),
        ("run_command", {"command": ""}, "invalid_arguments"),
        ("run_command", {"command": "pwd", "unexpected": True}, "invalid_arguments"),
    ],
)
def test_invalid_tool_calls_never_reach_executor(tmp_path: Path, name: str, arguments: dict, error_code: str) -> None:
    executor = FakeExecutor()
    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=1)), challenge_dir=tmp_path,
        llm=SequenceLLM([tool(name, **arguments)]), executor=executor, planning_steps=0,
    )

    result = loop.run()
    saved = RunState.load(loop.logger.state_path)
    assert result.status == "max_steps"
    assert executor.calls == []
    assert saved.last_tool_result.status == "error"
    assert saved.last_tool_result.error.code == error_code
    assert saved.history[0]["status"] == "error"
    assert [entry["event"] for entry in journal(loop)] == ["tool_call", "tool_result"]


@pytest.mark.parametrize("use_call_tool", [False, True])
def test_command_protocol_preserves_candidate_validation(tmp_path: Path, use_call_tool: bool) -> None:
    command = "curl http://challenge/flag.txt"
    action = tool("run_command", command=command) if use_call_tool else json.dumps({"action": "run_command", "command": command})
    def verify_snapshot(_messages):
        snapshot = RunState.load(loop.logger.state_path)
        assert snapshot.last_tool_result.status == "success"
        assert snapshot.history[-1]["call_id"] == snapshot.last_tool_result.call_id
        assert "flag{from_endpoint}" in snapshot.last_observation
        assert snapshot.candidates[0]["value"] == "flag{from_endpoint}"
        return '{"verdict":"trusted","confidence":92,"rationale":"The candidate is the endpoint response.","risk":""}'

    llm = SequenceLLM([action, verify_snapshot])
    executor = FakeExecutor(CommandResult(command, 0, "flag{from_endpoint}\n", "", 0.01))
    loop = AgentLoop(
        challenge=Challenge(category=Category.WEB, limits=Limits(max_steps=1)),
        challenge_dir=tmp_path, llm=llm, executor=executor, planning_steps=0,
    )

    result = loop.run()
    saved = RunState.load(loop.logger.state_path)
    assert result.status == saved.status == "success"
    assert result.flag == saved.flag == "flag{from_endpoint}"
    assert executor.calls == [command]
    assert saved.candidates[0]["status"] == "accepted"
    assert saved.history[0]["action"] == "run_command"
    assert saved.history[0]["call_id"] == saved.tool_history[0].call_id
    assert saved.history[0]["artifact_ids"] == saved.tool_history[0].artifact_ids
    assert (result.run_dir / "final_flag.txt").read_text(encoding="utf-8").strip() == result.flag


def test_command_repetition_limit_is_shared_by_legacy_and_tool_actions(tmp_path: Path) -> None:
    command = "python3 inspect.py"
    llm = SequenceLLM([
        json.dumps({"action": "run_command", "command": command}),
        tool("run_command", command=command),
        tool("run_command", command=command),
    ])
    executor = FakeExecutor()
    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=3)), challenge_dir=tmp_path,
        llm=llm, executor=executor, planning_steps=0,
    )

    result = loop.run()
    saved = RunState.load(loop.logger.state_path)
    assert result.status == "max_steps"
    assert executor.calls == [command, command]
    assert len(saved.tool_history) == 2
    assert saved.repeated_command_skips == 1
    assert saved.history[-1]["action"] == "run_command_skipped"
    assert saved.history[-1]["reason"] == "repeated_command"
    assert len(journal(loop)) == 4


@pytest.mark.parametrize(("failure", "status"), [(RuntimeError("model unavailable"), "error"), (KeyboardInterrupt("stopped"), "interrupted")])
def test_model_failure_keeps_completed_tools_in_state(tmp_path: Path, failure: BaseException, status: str) -> None:
    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=2)), challenge_dir=tmp_path,
        llm=SequenceLLM([tool("write_file", path="partial.py", content="partial work"), failure]),
        executor=FakeExecutor(), planning_steps=0,
    )

    with pytest.raises(type(failure)):
        loop.run()

    saved = RunState.load(loop.logger.state_path)
    assert saved.status == status
    assert type(failure).__name__ in saved.stop_reason
    assert saved.pending_tool_call is None
    assert saved.last_tool_result.tool_name == "write_file"
    assert len(saved.tool_history) == len(saved.history) == 1
    assert (loop.logger.work_dir / "partial.py").read_text(encoding="utf-8") == "partial work"


def test_keyboard_interrupt_during_tool_preserves_pending_call(tmp_path: Path) -> None:
    executor = FakeExecutor(KeyboardInterrupt("stopped during command"))
    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=1)), challenge_dir=tmp_path,
        llm=SequenceLLM([tool("run_command", command="python3 long_task.py")]),
        executor=executor, planning_steps=0,
    )

    with pytest.raises(KeyboardInterrupt):
        loop.run()

    saved = RunState.load(loop.logger.state_path)
    entries = journal(loop)
    assert saved.status == "interrupted"
    assert saved.phase == "solve"
    assert saved.pending_tool_call.name == "run_command"
    assert saved.pending_tool_call.arguments == {"command": "python3 long_task.py"}
    assert saved.pending_tool_call.call_id == entries[0]["call"]["call_id"]
    assert saved.last_tool_result is None
    assert saved.tool_history == []
    assert [entry["event"] for entry in entries] == ["tool_call"]


def test_read_file_flag_is_observation_and_requires_explicit_submission(tmp_path: Path) -> None:
    (tmp_path / "answer.txt").write_text("flag{unverified_file_text}\n", encoding="utf-8")
    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=1)), challenge_dir=tmp_path,
        llm=SequenceLLM([tool("read_file", path="answer.txt")]), executor=FakeExecutor(), planning_steps=0,
    )

    result = loop.run()
    saved = RunState.load(loop.logger.state_path)
    assert result.status == "max_steps"
    assert result.flag is None
    assert "flag{unverified_file_text}" in saved.last_observation
    assert saved.candidates == []
    assert not (result.run_dir / "final_flag.txt").exists()


def test_file_observation_can_be_explicitly_submitted_to_candidate_validator(tmp_path: Path) -> None:
    (tmp_path / "answer.txt").write_text("flag{file_candidate}\n", encoding="utf-8")
    llm = SequenceLLM([
        tool("read_file", path="answer.txt"),
        '{"action":"submit_flag","flag":"flag{file_candidate}","rationale":"Submit for verification."}',
        '{"verdict":"trusted","confidence":92,"rationale":"Fake verifier accepted the submitted evidence.","risk":""}',
    ])
    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=2)), challenge_dir=tmp_path,
        llm=llm, executor=FakeExecutor(), planning_steps=0,
    )

    result = loop.run()
    assert result.status == "success"
    assert result.flag == "flag{file_candidate}"
    assert len(llm.messages) == 3


def test_complete_raw_stdout_is_retrievable_after_preview_truncation(tmp_path: Path) -> None:
    prefix = "x" * 1500
    tail = "critical evidence after the preview\n"
    raw_stdout = prefix + tail
    executor = FakeExecutor(CommandResult(
        command="python3 inspect.py", exit_code=0, stdout="short executor preview", stderr="",
        duration_sec=0.01, truncated=True, raw_stdout=raw_stdout, raw_stderr="",
    ))

    def read_tail(messages) -> str:
        reference = next(ref for ref in loop.state.artifacts.values() if ref.kind == "stdout")
        assert reference.artifact_id in messages[-1]["content"]
        assert tail.strip() not in messages[-1]["content"]
        return tool("read_artifact", artifact_id=reference.artifact_id, offset=len(prefix), limit=200)

    llm = SequenceLLM([tool("run_command", command="python3 inspect.py"), read_tail])
    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=2, max_output_chars=1000)), challenge_dir=tmp_path,
        llm=llm, executor=executor, planning_steps=0,
    )

    result = loop.run()
    saved = RunState.load(loop.logger.state_path)
    results = [entry["result"] for entry in journal(loop) if entry["event"] == "tool_result"]
    assert result.status == "max_steps"
    assert results[0]["truncated"] is True
    assert len(results[0]["output"]["stdout"]) <= 1000
    assert results[1]["output"]["text"] == tail
    assert results[1]["output"]["total_chars"] == len(raw_stdout)
    reference_id = results[0]["output"]["stdout_artifact_id"]
    assert reference_id == results[1]["output"]["artifact_id"]
    assert saved.last_tool_result.output["text"] == tail
    assert ArtifactStore(result.run_dir).read_text(reference_id)["text"] == raw_stdout


def test_call_tools_runs_readonly_wave_in_parallel_and_preserves_order(tmp_path: Path, monkeypatch) -> None:
    import threading

    (tmp_path / "a.txt").write_text("alpha " * 300 + "\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta " * 300 + "\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("gamma " * 300 + "\n", encoding="utf-8")

    barrier = threading.Barrier(3, timeout=3)
    observed_threads: list[int] = []
    lock = threading.Lock()

    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=2, max_output_chars=1000)),
        challenge_dir=tmp_path,
        llm=SequenceLLM([
            json.dumps({
                "action": "call_tools",
                "calls": [
                    {"tool": "read_file", "arguments": {"path": "a.txt"}},
                    {"tool": "read_file", "arguments": {"path": "b.txt"}},
                    {"tool": "read_file", "arguments": {"path": "c.txt"}},
                ],
                "rationale": "Read all three files concurrently.",
            }),
            '{"action":"finish","status":"done","rationale":"Done reading."}',
        ]),
        executor=FakeExecutor(),
        planning_steps=0,
    )

    original_execute = loop.tools.execute

    def synchronized_execute(call):
        if call.name == "read_file":
            with lock:
                observed_threads.append(threading.get_ident())
            barrier.wait()
        return original_execute(call)

    monkeypatch.setattr(loop.tools, "execute", synchronized_execute)

    result = loop.run()
    saved = RunState.load(loop.logger.state_path)
    assert result.status == "done"
    assert len(set(observed_threads)) == 3
    assert len(saved.tool_history) == 3
    assert saved.passive_inspection_streak == 1
    assert "[1/3] read_file" in saved.last_observation
    assert "[2/3] read_file" in saved.last_observation
    assert "[3/3] read_file" in saved.last_observation
    assert saved.last_observation.index("[1/3]") < saved.last_observation.index("[2/3]") < saved.last_observation.index("[3/3]")
    store = ArtifactStore(result.run_dir)
    assert len(saved.artifacts) == 3
    for ref in saved.artifacts.values():
        assert store.get(ref.artifact_id) == ref


def test_call_tools_edit_then_run_command_executes_in_order_and_validates_flag(tmp_path: Path) -> None:
    (tmp_path / "solve.py").write_text("FLAG = 'wrong'\nprint(FLAG)\n", encoding="utf-8")

    class ReadingExecutor:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def run(self, command: str, workdir: Path, *_args, **_kwargs) -> CommandResult:
            self.calls.append(command)
            content = (workdir / "solve.py").read_text(encoding="utf-8")
            out = "flag{edited_and_ran}\n" if "flag{edited_and_ran}" in content else "wrong\n"
            return CommandResult(command, 0, out, "", 0.01)

    executor = ReadingExecutor()
    llm = SequenceLLM([
        json.dumps({
            "action": "call_tools",
            "calls": [
                {"tool": "read_file", "arguments": {"path": "solve.py"}},
                {
                    "tool": "edit_file",
                    "arguments": {
                        "path": "solve.py",
                        "old_text": "FLAG = 'wrong'",
                        "new_text": "FLAG = 'flag{edited_and_ran}'",
                    },
                },
                {"tool": "run_command", "arguments": {"command": "python3 solve.py"}},
            ],
            "rationale": "Read, patch solve.py, and execute it.",
        }),
        '{"verdict":"trusted","confidence":95,"rationale":"Command printed verified flag after edit.","risk":""}',
    ])
    loop = AgentLoop(
        challenge=Challenge(category=Category.CRYPTO, limits=Limits(max_steps=2)),
        challenge_dir=tmp_path,
        llm=llm,
        executor=executor,
        planning_steps=0,
    )

    result = loop.run()
    saved = RunState.load(loop.logger.state_path)
    assert result.status == "success"
    assert result.flag == "flag{edited_and_ran}"
    assert executor.calls == ["python3 solve.py"]
    assert [r.name for r in saved.tool_history] == ["read_file", "edit_file", "run_command"]
    assert saved.passive_inspection_streak == 0
    assert "flag{edited_and_ran}" in (loop.logger.work_dir / "solve.py").read_text(encoding="utf-8")


def test_call_tools_resume_reuses_completed_ledger_entries_without_repeating(tmp_path: Path, monkeypatch) -> None:
    from alice_ctf.logger import RunLogger
    from alice_ctf.persistence import ExecutionLedger

    (tmp_path / "a.txt").write_text("file-a\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("file-b\n", encoding="utf-8")

    batch_action = json.dumps({
        "action": "call_tools",
        "calls": [
            {"tool": "read_file", "arguments": {"path": "a.txt"}},
            {"tool": "edit_file", "arguments": {"path": "a.txt", "old_text": "file-a", "new_text": "edited-a"}},
            {"tool": "run_command", "arguments": {"command": "python3 check.py"}},
        ],
        "rationale": "Read, edit, then run check.",
    })
    executor = FakeExecutor(CommandResult("python3 check.py", 0, "ok\n", "", 0.01))
    loop = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=2)),
        challenge_dir=tmp_path,
        llm=SequenceLLM([batch_action]),
        executor=executor,
        planning_steps=0,
    )

    original_ledger_execute = ExecutionLedger.execute
    completed_count = 0

    def fail_after_second(ledger, call, callback):
        nonlocal completed_count
        res = original_ledger_execute(ledger, call, callback)
        completed_count += 1
        if completed_count == 2:
            raise KeyboardInterrupt("interrupted mid-batch")
        return res

    monkeypatch.setattr(ExecutionLedger, "execute", fail_after_second)
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    assert executor.calls == []
    assert (loop.logger.work_dir / "a.txt").read_text(encoding="utf-8") == "edited-a\n"

    monkeypatch.setattr(ExecutionLedger, "execute", original_ledger_execute)
    resumed = AgentLoop(
        challenge=Challenge(limits=Limits(max_steps=2)),
        challenge_dir=tmp_path,
        llm=SequenceLLM(['{"action":"finish","status":"done","rationale":"Resumed cleanly."}']),
        executor=executor,
        logger=RunLogger(loop.logger.run_dir),
        planning_steps=0,
        resume=True,
    )
    result = resumed.run()
    assert result.status == "done"
    assert executor.calls == ["python3 check.py"]
    assert [r.name for r in resumed.state.tool_history] == ["read_file", "edit_file", "run_command"]


def test_team_worker_allows_edit_file_and_blocks_disallowed_command_in_call_tools(tmp_path: Path) -> None:
    from alice_ctf.team_protocol import Subtask
    from alice_ctf.team_worker import WorkerRunner

    source_dir = tmp_path / "challenge_src"
    source_dir.mkdir()
    (source_dir / "note.txt").write_text("hello world\n", encoding="utf-8")
    executor_calls: list[str] = []

    class GuardedExecutor:
        def ensure_image(self):
            raise AssertionError("ensure_image must not run when run_command is disallowed")

        def run(self, command, *_args, **_kwargs):
            executor_calls.append(command)
            return CommandResult(command, 0, "ran\n", "", 0.01)

    worker_llm = SequenceLLM([
        json.dumps({
            "action": "call_tools",
            "calls": [
                {"tool": "edit_file", "arguments": {"path": "note.txt", "old_text": "hello", "new_text": "hi"}},
                {"tool": "run_command", "arguments": {"command": "id"}},
            ],
            "rationale": "Edit file and attempt command.",
        }),
        json.dumps({
            "action": "finish_worker",
            "status": "completed",
            "summary": "Edited file; command was denied.",
            "findings": [],
            "evidence": [],
            "candidate_flags": [],
        }),
    ])
    runner = WorkerRunner(
        parent_run_dir=tmp_path / "parent_run",
        source_dir=source_dir,
        challenge=Challenge(name="worker-batch"),
        llm_factory=lambda *_args: worker_llm,
        executor_factory=lambda _remote: GuardedExecutor(),
    )
    subtask = Subtask(
        id="edit-only",
        goal="Edit note.txt without running shell commands",
        allowed_tools=["read_file", "edit_file"],
        remote_access="none",
    )
    report = runner.run_solver(subtask)
    assert report.status == "completed"
    assert executor_calls == []
    assert (runner.task_run_dir("edit-only") / "work" / "note.txt").read_text(encoding="utf-8") == "hi world\n"
