"""Fault injection at graph boundaries, without Docker or a model endpoint."""

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from alice_ctf.executor import CommandResult
from alice_ctf.graph_runtime import GraphRuntime
from alice_ctf.logger import RunLogger
from alice_ctf.loop import AgentLoop
from alice_ctf.persistence import ExecutionLedger
from alice_ctf.schema import Category, Challenge, Limits
from alice_ctf.state import RunState


class SequenceLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def complete(self, _messages, **_kwargs):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeExecutor:
    def __init__(self, stdout=""):
        self.calls = []
        self.stdout = stdout

    def run(self, command, *_args, **_kwargs):
        self.calls.append(command)
        return CommandResult(command, 0, self.stdout, "", 0.01)


FINISH = '{"action":"finish","status":"done","rationale":"Finished inspection."}'
COMMAND = '{"action":"run_command","command":"python3 inspect.py"}'
PLAN = '{"action":"set_plan","summary":"Inspect the input","chosen_strategy":"Use a local script","steps":["Run the script"]}'


def make_loop(
    tmp_path,
    llm,
    executor=None,
    *,
    resume_from=None,
    planning_steps=0,
    category=Category.UNKNOWN,
):
    return AgentLoop(
        challenge=Challenge(
            name="resume-fixture", category=category, limits=Limits(max_steps=3)
        ),
        challenge_dir=tmp_path,
        llm=llm,
        executor=executor or FakeExecutor(),
        planning_steps=planning_steps,
        logger=RunLogger(resume_from) if resume_from else None,
        resume=resume_from is not None,
    )


def checkpoint(loop):
    runtime = GraphRuntime(loop)
    with SqliteSaver.from_conn_string(
        str(loop.logger.run_dir / "checkpoints.sqlite")
    ) as saver:
        return runtime.build(saver).get_state(runtime.config)


def test_resume_uses_checkpoint_instead_of_snapshot_and_preserves_work(tmp_path):
    (tmp_path / "input.txt").write_text("original input", encoding="utf-8")
    write = json.dumps(
        {
            "action": "call_tool",
            "tool": "write_file",
            "arguments": {
                "path": "input.txt",
                "content": "modified in workspace",
                "overwrite": True,
            },
        }
    )
    loop = make_loop(
        tmp_path, SequenceLLM(PLAN, write, KeyboardInterrupt()), planning_steps=1
    )
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    before = checkpoint(loop)
    assert before.next == ("decide",)
    assert before.values["run"]["step"] == 2
    assert before.values["run"]["planning_step"] == 1
    run_id = loop.state.run_id
    # state.json is not an execution authority.
    loop.logger.state_path.write_text('{"tampered":true}', encoding="utf-8")
    model = SequenceLLM(FINISH)
    resumed = make_loop(
        tmp_path, model, resume_from=loop.logger.run_dir, planning_steps=1
    )
    result = resumed.run()
    assert result.status == "done"
    assert model.calls == 1
    assert resumed.state.run_id == run_id
    assert resumed.state.step == 2
    assert resumed.state.planning_step == 1
    assert (
        resumed.logger.work_dir / "input.txt"
    ).read_text() == "modified in workspace"
    assert (tmp_path / "input.txt").read_text() == "original input"
    assert (
        len([item for item in resumed.state.history if item["action"] == "set_plan"])
        == 1
    )
    assert len(resumed.state.tool_history) == 1


@pytest.mark.parametrize("extra_field", ["retrieved_cases", "unsupported_field"])
def test_resume_version_one_checkpoint_preserves_progress(tmp_path, extra_field):
    loop = make_loop(tmp_path, SequenceLLM(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    before = loop.logger.state_path.read_bytes()
    runtime = GraphRuntime(loop)
    with SqliteSaver.from_conn_string(str(loop.logger.run_dir / "checkpoints.sqlite")) as saver:
        graph = runtime.build(saver)
        saved = graph.get_state(runtime.config).values["run"]
        graph.update_state(runtime.config, {"run": {**saved, extra_field: []}}, as_node="context")

    resumed = make_loop(tmp_path, SequenceLLM(FINISH), resume_from=loop.logger.run_dir)
    result = resumed.run()
    if extra_field == "unsupported_field":
        assert result.status == "recovery_blocked"
        assert resumed.llm.calls == 0
        assert loop.logger.state_path.read_bytes() == before
    else:
        assert result.status == "done"
        assert resumed.state.run_id == saved["run_id"]
        assert resumed.state.step == saved["step"] == 1
        assert extra_field not in checkpoint(resumed).values["run"]


def test_call_id_is_checkpointed_before_dispatch(tmp_path, monkeypatch):
    original = GraphRuntime.execute_tool

    def interrupt(_runtime):
        raise KeyboardInterrupt("before dispatch")

    monkeypatch.setattr(GraphRuntime, "execute_tool", interrupt)
    executor = FakeExecutor()
    loop = make_loop(tmp_path, SequenceLLM(COMMAND), executor)
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    saved = checkpoint(loop)
    call_id = saved.values["run"]["pending_tool_call"]["call_id"]
    assert saved.next == ("execute_tool",)
    assert executor.calls == []
    monkeypatch.setattr(GraphRuntime, "execute_tool", original)
    resumed = make_loop(
        tmp_path, SequenceLLM(FINISH), executor, resume_from=loop.logger.run_dir
    )
    assert resumed.run().status == "done"
    assert executor.calls == ["python3 inspect.py"]
    assert resumed.state.tool_history[0].call_id == call_id


def test_completed_ledger_result_survives_missing_graph_checkpoint(
    tmp_path, monkeypatch
):
    original = ExecutionLedger.execute

    def complete_then_interrupt(ledger, call, callback):
        original(ledger, call, callback)
        raise KeyboardInterrupt("after ledger commit")

    monkeypatch.setattr(ExecutionLedger, "execute", complete_then_interrupt)
    executor = FakeExecutor()
    loop = make_loop(tmp_path, SequenceLLM(COMMAND), executor)
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    saved = checkpoint(loop)
    call_id = saved.values["run"]["pending_tool_call"]["call_id"]
    assert ExecutionLedger(loop.logger.run_dir).status(call_id) == "completed"
    assert executor.calls == ["python3 inspect.py"]
    monkeypatch.setattr(ExecutionLedger, "execute", original)
    resumed = make_loop(
        tmp_path, SequenceLLM(FINISH), executor, resume_from=loop.logger.run_dir
    )
    assert resumed.run().status == "done"
    assert executor.calls == ["python3 inspect.py"]
    assert resumed.state.tool_history[0].call_id == call_id
    assert len(resumed.state.history) == 1


def test_resume_before_observation_does_not_repeat_tool(tmp_path, monkeypatch):
    original = GraphRuntime.observe
    monkeypatch.setattr(
        GraphRuntime,
        "observe",
        lambda _runtime: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    executor = FakeExecutor()
    loop = make_loop(tmp_path, SequenceLLM(COMMAND), executor)
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    assert checkpoint(loop).next == ("observe",)
    monkeypatch.setattr(GraphRuntime, "observe", original)
    resumed = make_loop(
        tmp_path, SequenceLLM(FINISH), executor, resume_from=loop.logger.run_dir
    )
    assert resumed.run().status == "done"
    assert executor.calls == ["python3 inspect.py"]
    assert len(resumed.state.history) == 1
    assert resumed.command_counts == {"python3 inspect.py": 1}


@pytest.mark.parametrize(
    "failure", [KeyboardInterrupt(), TimeoutError("validator unavailable")]
)
def test_candidate_evidence_is_restored_before_verification(tmp_path, failure):
    executor = FakeExecutor("flag{needs_verification}\n")
    command = '{"action":"run_command","command":"curl http://challenge/flag"}'
    loop = make_loop(
        tmp_path, SequenceLLM(command, failure), executor, category=Category.WEB
    )
    with pytest.raises(type(failure)):
        loop.run()
    saved = checkpoint(loop)
    assert saved.next == ("verify",)
    assert saved.values["run"]["candidates"][0]["seen_count"] == 1
    verifier = '{"verdict":"trusted","confidence":95,"rationale":"Confirmed evidence.","risk":""}'
    resumed = make_loop(
        tmp_path,
        SequenceLLM(verifier),
        executor,
        resume_from=loop.logger.run_dir,
        category=Category.WEB,
    )
    result = resumed.run()
    assert result.flag == "flag{needs_verification}"
    assert executor.calls == ["curl http://challenge/flag"]
    assert resumed.state.candidates[0]["seen_count"] == 1
    assert len(resumed.state.history) == 1


def test_environment_changes_block_resume_before_model_or_tool(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("original", encoding="utf-8")
    loop = make_loop(tmp_path, SequenceLLM(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    source.write_text("changed", encoding="utf-8")
    model = SequenceLLM(FINISH)
    executor = FakeExecutor()
    resumed = make_loop(tmp_path, model, executor, resume_from=loop.logger.run_dir)
    result = resumed.run()
    assert result.status == "recovery_blocked"
    assert model.calls == 0
    assert executor.calls == []
    assert (resumed.logger.work_dir / "input.txt").read_text() == "original"


def test_terminal_checkpoint_is_returned_without_reexecution(tmp_path):
    loop = make_loop(tmp_path, SequenceLLM(FINISH))
    first = loop.run()
    events = []
    resumed = make_loop(tmp_path, SequenceLLM(), resume_from=loop.logger.run_dir)
    resumed.on_event = lambda event, payload: events.append((event, payload))
    second = resumed.run()
    assert second == first
    assert resumed.llm.calls == 0
    assert events == [
        (
            "run_resumed",
            {
                "run_dir": loop.logger.run_dir,
                "phase": "finished",
                "step": 1,
                "next_nodes": [],
                "completed": True,
            },
        )
    ]


def test_partial_initialization_without_manifest_preserves_workspace(tmp_path):
    loop = make_loop(tmp_path, SequenceLLM(FINISH))
    loop.logger.work_dir.mkdir()
    (loop.logger.work_dir / "partial.txt").write_text("keep", encoding="utf-8")
    assert loop.run().status == "recovery_blocked"
    assert (loop.logger.work_dir / "partial.txt").read_text() == "keep"
    assert RunState.load(loop.logger.state_path).status == "recovery_blocked"


def test_model_finish_error_still_resolves_existing_candidates(tmp_path):
    executor = FakeExecutor("check passed flag{candidate} trailing diagnostics\n")
    model = SequenceLLM(
        COMMAND,
        '{"verdict":"uncertain","confidence":60,"rationale":"Review final evidence.","risk":""}',
        '{"action":"finish","status":"error","rationale":"Cannot continue."}',
        '{"action":"submit_flag","flag":"flag{candidate}","rationale":"Supported by the verification output."}',
    )
    loop = make_loop(tmp_path, model, executor)
    result = loop.run()
    assert result.status == "success"
    assert result.flag == "flag{candidate}"
    assert model.calls == 4


def test_manifest_ownership_mismatch_blocks_resume(tmp_path):
    loop = make_loop(tmp_path, SequenceLLM(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    path = loop.logger.run_dir / "manifest.json"
    payload = json.loads(path.read_text())
    payload["run_id"] = "different-run"
    path.write_text(json.dumps(payload), encoding="utf-8")
    resumed = make_loop(tmp_path, SequenceLLM(FINISH), resume_from=loop.logger.run_dir)
    assert resumed.run().status == "recovery_blocked"
    assert resumed.llm.calls == 0


def test_corrupted_evidence_blocks_resume(tmp_path):
    write = json.dumps(
        {
            "action": "call_tool",
            "tool": "write_file",
            "arguments": {"path": "solve.py", "content": "print('hello')"},
        }
    )
    loop = make_loop(tmp_path, SequenceLLM(write, KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    artifact = next(iter(loop.state.artifacts.values()))
    (loop.logger.run_dir / artifact.path).write_text("modified", encoding="utf-8")
    resumed = make_loop(tmp_path, SequenceLLM(FINISH), resume_from=loop.logger.run_dir)
    assert resumed.run().status == "recovery_blocked"
    assert resumed.llm.calls == 0
