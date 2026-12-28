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
