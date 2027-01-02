"""Child graphs use real checkpoints/ledgers and fake models/executors."""

import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from alice_ctf.executor import CommandResult
from alice_ctf.prompt import parse_sections
from alice_ctf.schema import Challenge
from alice_ctf.team_protocol import Subtask, WorkerResult
from alice_ctf.team_worker import WorkerRunner, validate_saved_result


class FakeExecutor:
    def __init__(self, stdout="checked flag{verified}", interrupt=False, cancel=None):
        self.calls = []
        self.stdout, self.interrupt, self.cancel = stdout, interrupt, cancel

    def run(self, command, workdir, remote, timeout_sec, max_output_chars):
        self.calls.append((command, workdir, timeout_sec))
        if self.interrupt:
            raise KeyboardInterrupt("lost command outcome")
        if self.cancel:
            self.cancel.set()
        return CommandResult(command, 0, self.stdout, "", 0.01)


def _parse_worker_messages(messages):
    """Extract current_run_id and latest call/artifact IDs from sectioned multi-turn messages."""
    anchor = parse_sections(messages[1]["content"])
    latest = parse_sections(messages[-1]["content"])
    obs = latest.get("observation") or latest.get("last_observation") or ""
    call_match = re.search(r"call_id=([a-zA-Z0-9_-]+)", obs)
    artifact_id = None
    art_match = re.search(r'"artifact_id":"([^"]+)"', obs)
    if art_match:
        artifact_id = art_match.group(1)
    recent_history = []
    if call_match:
        recent_history.append({
            "call_id": call_match.group(1),
            "artifact_ids": [artifact_id] if artifact_id else [],
        })
    return {
        "role": anchor.get("role"),
        "current_run_id": anchor.get("current_run_id"),
        "allowed_actions": anchor.get("allowed_actions", ""),
        "available_tools": json.loads(anchor["available_tools"]) if "available_tools" in anchor else [],
        "worker_results": json.loads(anchor["worker_results"]) if "worker_results" in anchor else [],
        "recent_history": recent_history,
        "observation": obs,
    }


class ScriptedModel:
    def __init__(self, *actions):
        self.actions, self.messages = list(actions), []

    def complete(self, messages, **kwargs):
        self.messages.append(messages)
        assert self.actions, "Unexpected model call"
        action = self.actions.pop(0)
        if callable(action):
            action = action(_parse_worker_messages(messages))
        if isinstance(action, BaseException):
            raise action
        return json.dumps(action)


def finish_worker(payload):
    evidence = evidence_for(payload)
    return {"action": "finish_worker", "status": "completed", "summary": "Inspection finished.",
            "findings": [{"text": "The file contains useful evidence.", "evidence": evidence}],
            "evidence": evidence, "candidate_flags": ["flag{verified}"]}


def evidence_for(payload):
    history = payload["recent_history"]
    if not history:
        return []
    recent = history[-1]
    return [{"run_id": payload["current_run_id"], "call_id": recent["call_id"],
             "artifact_id": (recent.get("artifact_ids") or [None])[0]}]


def finish_verification(payload):
    evidence = evidence_for(payload)
    return {"action": "finish_verification", "verdict": "supported", "summary": "Reproduced the result.",
            "checks": [{"method": "Run the verification script against the original input.",
                        "call_id": evidence[0]["call_id"], "result": "supported", "evidence": evidence}],
            "evidence": evidence, "candidate_flags": ["flag{verified}"]}


def runner(tmp_path, model, executor=None, sources=None):
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    (source / "input.txt").write_text("original evidence", encoding="utf-8")
    return WorkerRunner(
        parent_run_dir=tmp_path / "parent", source_dir=source,
        challenge=Challenge(name="worker-fixture"),
        llm_factory=lambda role, task_id: model,
        executor_factory=lambda remote_access: executor or FakeExecutor(),
        artifact_sources=sources,
    )


def task(task_id="inspect", **kwargs):
    return Subtask(id=task_id, goal="Inspect the fixture", remote_access="none", max_steps=5, **kwargs)


def test_solver_isolates_files_memory_and_persists_report(tmp_path):
    model = ScriptedModel(
        {"action": "call_tool", "tool": "write_file", "arguments": {"path": "solve.py", "content": "print('private')"}},
        {"action": "call_tool", "tool": "read_file", "arguments": {"path": "input.txt"}},
        finish_worker,
    )
    worker = runner(tmp_path, model)
    result = worker.run_solver(task())
    assert result.status == "completed"
    assert result.candidate_flags == ["flag{verified}"]
    assert len(result.evidence) == 1
    assert result.evidence[0].run_id == result.run_id
    run_dir = worker.task_run_dir("inspect")
    assert (run_dir / "work" / "solve.py").exists()
    assert not (tmp_path / "source" / "solve.py").exists()
    assert not (tmp_path / "source" / ".alice").exists()
    assert (run_dir / "checkpoints.sqlite").exists()
    assert (run_dir / "executions.sqlite").exists()
    assert (run_dir / "memory.json").exists()
    assert not (run_dir / "final_flag.txt").exists()
    assert json.loads((run_dir.parent / "result.json").read_text())["run_id"] == result.run_id
    payload = _parse_worker_messages(model.messages[0])
    assert payload["role"] == "solver"
    assert payload["current_run_id"] == result.run_id
    assert "finish_worker" in payload["allowed_actions"]


def test_completed_worker_resumes_without_model_or_tool_calls(tmp_path):
    model = ScriptedModel({"action": "call_tool", "tool": "read_file", "arguments": {"path": "input.txt"}}, finish_worker)
    worker = runner(tmp_path, model)
    first = worker.run_solver(task())
    initial_calls = len(model.messages)
    resumed = worker.run_solver(task())
    assert resumed == first
    assert len(model.messages) == initial_calls


def test_worker_permission_is_enforced_at_dispatch(tmp_path):
    executor = FakeExecutor()
    model = ScriptedModel(
        {"action": "run_command", "command": "python3 solve.py"},
        {"action": "finish_worker", "summary": "Tool was denied."},
    )
    worker = runner(tmp_path, model, executor)
    result = worker.run_solver(task(allowed_tools=["read_file"]))
    assert result.status == "completed"
    assert executor.calls == []
    available = _parse_worker_messages(model.messages[0])["available_tools"]
    assert [spec["name"] for spec in available] == ["read_file"]
    with sqlite3.connect(worker.task_run_dir("inspect") / "executions.sqlite") as connection:
        saved = json.loads(connection.execute("SELECT result_json FROM tool_executions").fetchone()[0])
    assert saved["error"]["code"] == "tool_not_allowed"


def test_verifier_requires_its_own_successful_command_evidence(tmp_path):
    model = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, finish_verification)
    worker = runner(tmp_path, model)
    source_result = WorkerResult(task_id="solver", run_id="other-run", status="completed", summary="Claim", candidate_flags=["flag{verified}"])
    result = worker.run_verifier(task("verify"), [source_result])
    assert result.verdict == "supported"
    assert result.candidate_flags == ["flag{verified}"]
    assert result.evidence[0].run_id == result.run_id
    payload = _parse_worker_messages(model.messages[0])
    assert payload["role"] == "verifier"
    assert payload["worker_results"][0]["run_id"] == "other-run"


@pytest.mark.parametrize("command", ["echo flag{verified}", "printf '%s' flag{verified}", "cat handoff/solver/report.txt", "python3 -c \"print('flag{verified}')\""])
def test_verifier_downgrades_answer_repetition(tmp_path, command):
    model = ScriptedModel({"action": "run_command", "command": command}, finish_verification)
    result = runner(tmp_path, model).run_verifier(task("verify"), [])
    assert result.verdict == "uncertain"
    assert result.candidate_flags == []
    assert result.checks[0].result == "uncertain"


def test_verifier_cannot_cite_another_run_or_unobserved_flag(tmp_path):
    def forged(payload):
        report = finish_verification(payload)
        report["checks"][0]["evidence"][0]["run_id"] = "solver-run"
        return report
    model = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, forged)
    result = runner(tmp_path, model).run_verifier(task("verify"), [])
    assert result.verdict == "uncertain"
    assert not result.evidence
    model2 = ScriptedModel({"action": "run_command", "command": "python3 verify.py flag{verified}"}, finish_verification)
    result2 = runner(tmp_path, model2, FakeExecutor(stdout="no verified answer")).run_verifier(task("verify-other"), [])
    assert result2.verdict == "uncertain"
    assert not result2.candidate_flags


def test_cancel_after_dispatch_records_completed_tool_before_stopping(tmp_path):
    cancellation = Event()
    executor = FakeExecutor(cancel=cancellation)
    model = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, finish_worker)
    worker = runner(tmp_path, model, executor)
    result = worker.run_solver(task(), cancellation)
    assert result.status == "cancelled"
    with sqlite3.connect(worker.task_run_dir("inspect") / "executions.sqlite") as connection:
        assert connection.execute("SELECT status FROM tool_executions").fetchone() == ("completed",)
    cancellation.clear()
    executor.cancel = None
    resumed = worker.run_solver(task(), cancellation)
    assert resumed.status == "completed"
    assert len(executor.calls) == 1


def test_uncertain_tool_dispatch_is_never_repeated(tmp_path):
    executor = FakeExecutor(interrupt=True)
    model = ScriptedModel({"action": "run_command", "command": "python3 mutate.py"})
    worker = runner(tmp_path, model, executor)
    with pytest.raises(KeyboardInterrupt):
        worker.run_solver(task())
    executor.interrupt = False
    result = worker.run_solver(task())
    assert result.status == "blocked"
    assert len(executor.calls) == 1
    assert "unknown" in result.failure_reason


def test_new_task_cannot_overwrite_existing_worker_identity(tmp_path):
    model = ScriptedModel({"action": "finish_worker", "summary": "Nothing else needed."})
    worker = runner(tmp_path, model)
    worker.run_solver(task())
    changed = task().model_copy(update={"goal": "Different goal"})
    with pytest.raises(ValueError, match="identity"):
        worker.run_solver(changed)


def test_handoff_copies_only_registered_immutable_artifacts(tmp_path):
    first = ScriptedModel({"action": "call_tool", "tool": "write_file", "arguments": {"path": "export.txt", "content": "original evidence"}}, finish_worker)
    worker = runner(tmp_path, first)
    source = worker.run_solver(task("source"))
    handoff = source.artifacts[0]
    second = ScriptedModel({"action": "finish_worker", "summary": "Received evidence."})
    worker.llm_factory = lambda role, task_id: second
    result = worker.run_solver(task("consumer", input_artifacts=[handoff]))
    assert result.status == "completed"
    copy = worker.task_run_dir("consumer") / "work" / "handoff" / "source" / f"{handoff.artifact.artifact_id}.txt"
    assert copy.read_text() == "original evidence"
    forged = handoff.model_copy(update={"run_id": "not-registered"})
    with pytest.raises(ValueError, match="Unknown artifact source"):
        worker.run_solver(task("bad-consumer", input_artifacts=[forged]))


def test_verifier_timeout_has_uncertain_status_and_no_model_call(tmp_path, monkeypatch):
    from alice_ctf import team_worker
    original = team_worker._Control.__init__
    def expired(self, timeout_sec, cancel_event):
        original(self, timeout_sec, cancel_event)
        self.deadline = 0
    monkeypatch.setattr(team_worker._Control, "__init__", expired)
    model = ScriptedModel()
    result = runner(tmp_path, model).run_verifier(task("verify"), [])
    assert result.status == "timeout"
    assert result.verdict == "uncertain"
    assert not model.messages


def test_parallel_workers_do_not_share_script_or_memory_paths(tmp_path):
    models = {name: ScriptedModel(
        {"action": "call_tool", "tool": "write_file", "arguments": {"path": "solve.py", "content": name}},
        {"action": "finish_worker", "summary": "Private script saved."},
    ) for name in ("first", "second")}
    worker = runner(tmp_path, None)
    worker.llm_factory = lambda role, task_id: models[task_id]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda name: worker.run_solver(task(name)), models))
    assert {result.status for result in results} == {"completed"}
    assert len({result.run_id for result in results}) == 2
    for name in models:
        assert (worker.task_run_dir(name) / "work" / "solve.py").read_text() == name
        assert (worker.task_run_dir(name) / "memory.json").exists()
    assert not (tmp_path / "source" / "solve.py").exists()


def test_ledger_completion_survives_failure_before_worker_checkpoint(tmp_path, monkeypatch):
    from alice_ctf.persistence import ExecutionLedger
    original = ExecutionLedger.execute
    def completed_then_failed(self, call, callback):
        original(self, call, callback)
        raise RuntimeError("checkpoint not committed")
    monkeypatch.setattr(ExecutionLedger, "execute", completed_then_failed)
    executor = FakeExecutor()
    model = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, finish_worker)
    worker = runner(tmp_path, model, executor)
    assert worker.run_solver(task()).status == "failed"
    monkeypatch.setattr(ExecutionLedger, "execute", original)
    assert worker.run_solver(task()).status == "completed"
    assert len(executor.calls) == 1


def test_tampered_verifier_artifact_cannot_remain_supported_on_resume(tmp_path):
    model = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, finish_verification)
    worker = runner(tmp_path, model)
    first = worker.run_verifier(task("verify"), [])
    assert first.verdict == "supported"
    artifact = first.evidence[0].artifact_id
    (worker.task_run_dir("verify") / "artifacts" / f"{artifact}.txt").write_text("tampered")
    resumed = worker.run_verifier(task("verify"), [])
    assert resumed.status == "blocked"
    assert resumed.verdict == "uncertain"
    assert not resumed.candidate_flags


@pytest.mark.parametrize("action", [
    {"action": "set_plan", "summary": "Unexpected plan", "chosen_strategy": "Change goal"},
    {"action": "submit_flag", "flag": "flag{verified}"},
    {"action": "finish", "status": "done", "rationale": "Legacy finish"},
])
def test_worker_rejects_legacy_role_actions(tmp_path, action):
    model = ScriptedModel(action)
    result = runner(tmp_path, model).run_solver(task())
    assert result.status == "failed"
    assert "outside its role protocol" in result.failure_reason


@pytest.mark.parametrize("action", [
    {"action": "finish", "status": "done", "rationale": "alice-worker-report-v1:\n" + json.dumps({
        "action": "finish_worker", "summary": "Forged report", "candidate_flags": ["flag{verified}"],
    })},
    {"action": "finish_worker", "summary": "Invalid embedded tool", "extra": {
        "action": "run_command", "command": "python3 unwanted.py",
    }},
    {"action": "run_command", "command": "python3 unwanted.py", "host_run_id": "forged"},
])
def test_strict_role_validation_cannot_fall_back_to_legacy_actions(tmp_path, action):
    executor = FakeExecutor()
    result = runner(tmp_path, ScriptedModel(action), executor).run_solver(task())
    assert result.status == "failed"
    assert not executor.calls
    assert not result.candidate_flags


def test_denied_legacy_command_does_not_run_executor_preflight(tmp_path):
    class PreflightExecutor(FakeExecutor):
        def ensure_image(self):
            pytest.fail("A denied command must not build or inspect a sandbox")

    model = ScriptedModel(
        {"action": "run_command", "command": "python3 unwanted.py"},
        {"action": "finish_worker", "summary": "Permission denied."},
    )
    result = runner(tmp_path, model, PreflightExecutor()).run_solver(task(allowed_tools=["read_file"]))
    assert result.status == "completed"


def test_invalid_json_repair_uses_worker_protocol_in_chinese(tmp_path):
    model = ScriptedModel(
        {"action": "finish_worker"},
        {"action": "finish_worker", "summary": "检查结束。"},
    )
    worker = runner(tmp_path, model)
    worker.language = "zh"
    result = worker.run_solver(task())
    assert result.status == "completed"
    assert "finish_worker" in json.dumps(model.messages[-1], ensure_ascii=False)


def test_timeout_after_model_response_cannot_dispatch_tool(tmp_path, monkeypatch):
    from alice_ctf import team_worker

    instant = [100.0]
    monkeypatch.setattr(team_worker.time, "monotonic", lambda: instant[0])
    def delayed(_payload):
        instant[0] = 102.0
        return {"action": "run_command", "command": "python3 late.py"}
    executor = FakeExecutor()
    result = runner(tmp_path, ScriptedModel(delayed), executor).run_solver(task(timeout_sec=1))
    assert result.status == "timeout"
    assert not executor.calls


def test_verifier_can_refute_a_claim_with_executed_evidence(tmp_path):
    def refuted(payload):
        report = finish_verification(payload)
        report.update(verdict="refuted", summary="The independent calculation contradicts the claim.", candidate_flags=[])
        report["checks"][0]["result"] = "refuted"
        return report
    model = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, refuted)
    worker = runner(tmp_path, model, FakeExecutor(stdout="computed 4; supplied answer was 5"))
    result = worker.run_verifier(task("verify"), [])
    assert result.verdict == "refuted"
    assert result.checks[0].evidence
    validate_saved_result(worker.task_run_dir("verify"), result)


@pytest.mark.parametrize("role", ["solver", "verifier"])
def test_saved_report_revalidation_does_not_run_models_or_tools(tmp_path, role):
    model = ScriptedModel(
        {"action": "run_command", "command": "python3 verify.py"},
        finish_worker if role == "solver" else finish_verification,
    )
    executor = FakeExecutor()
    worker = runner(tmp_path, model, executor)
    result = worker.run_solver(task()) if role == "solver" else worker.run_verifier(task(), [])
    validate_saved_result(worker.task_run_dir("inspect"), result)
    assert len(model.messages) == 2
    assert len(executor.calls) == 1
    edited = result.model_copy(update={"candidate_flags": ["flag{forged}"]})
    with pytest.raises(ValueError, match="differs"):
        validate_saved_result(worker.task_run_dir("inspect"), edited)


def test_saved_report_rejects_missing_or_changed_tool_evidence(tmp_path):
    model = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, finish_verification)
    worker = runner(tmp_path, model)
    result = worker.run_verifier(task("verify"), [])
    run_dir = worker.task_run_dir("verify")
    with sqlite3.connect(run_dir / "executions.sqlite") as connection:
        connection.execute("UPDATE tool_executions SET status='running', result_json=NULL")
    with pytest.raises(ValueError, match="differs"):
        validate_saved_result(run_dir, result)


def test_saved_report_rejects_a_missing_run_manifest(tmp_path):
    worker = runner(tmp_path, ScriptedModel({"action": "finish_worker", "summary": "Finished."}))
    result = worker.run_solver(task())
    run_dir = worker.task_run_dir("inspect")
    (run_dir / "manifest.json").unlink()
    with pytest.raises(ValueError, match="missing its run manifest"):
        validate_saved_result(run_dir, result)


def test_cancelled_worker_report_can_be_validated_before_resuming(tmp_path):
    cancellation = Event()
    worker = runner(tmp_path, ScriptedModel({"action": "run_command", "command": "python3 inspect.py"}), FakeExecutor(cancel=cancellation))
    result = worker.run_solver(task(), cancellation)
    assert result.status == "cancelled"
    validate_saved_result(worker.task_run_dir("inspect"), result)


@pytest.mark.parametrize("remote_access", ["exclusive", "none"])
@pytest.mark.parametrize("failure", ["timeout", "exception", "connection"])
def test_uncertain_remote_command_stops_child_before_another_dispatch(tmp_path, remote_access, failure):
    class UncertainExecutor(FakeExecutor):
        def run(self, command, workdir, remote, timeout_sec, max_output_chars):
            self.calls.append(command)
            if command == "python3 mutate.py":
                if failure == "exception":
                    raise RuntimeError("Remote response was lost after dispatch")
                if failure == "connection":
                    raise ConnectionError("Remote connection was lost after dispatch")
                return CommandResult(command, 124, "", "Timed out", 0.01, timed_out=True)
            return CommandResult(command, 0, "checked", "", 0.01)

    executor = UncertainExecutor()
    model = ScriptedModel(
        {"action": "run_command", "command": "python3 mutate.py"},
        {"action": "run_command", "command": "python3 followup.py"},
        {"action": "finish_worker", "summary": "Finished."},
    )
    worker = runner(tmp_path, model, executor)
    assigned = Subtask(id="inspect", goal="Check the operation", remote_access=remote_access)
    result = worker.run_solver(assigned)
    if remote_access == "exclusive":
        assert result.status == "blocked"
        assert "unknown" in result.failure_reason
        assert executor.calls == ["python3 mutate.py"]
        validate_saved_result(worker.task_run_dir("inspect"), result)
        assert worker.run_solver(assigned) == result
        assert len(model.messages) == 1
    else:
        assert result.status == "completed"
        assert executor.calls == ["python3 mutate.py", "python3 followup.py"]
