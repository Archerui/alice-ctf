"""Team orchestration exercised with real child checkpoints and local fixtures."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Barrier, Event, Lock

import pytest

from alice_ctf.executor import CommandResult
from alice_ctf.logger import RunLogger
from alice_ctf.prompt import parse_sections
from alice_ctf.schema import Challenge, Limits
from alice_ctf.team_runtime import TeamLoop
from alice_ctf.team_worker import WorkerRunner


FLAG = "flag{local_check}"
COMMAND = {"action": "run_command", "command": "python3 solve.py"}
FINISH = {"action": "finish", "status": "give_up", "summary": "Investigation recorded."}


def _parse_prompt_messages(messages):
    anchor = parse_sections(messages[1]["content"])
    latest = parse_sections(messages[-1]["content"])
    obs = latest.get("observation") or latest.get("last_observation") or ""
    call_match = re.search(r"call_id=([a-zA-Z0-9_-]+)", obs)
    art_match = re.search(r'"artifact_id":"([^"]+)"', obs)
    recent_history = []
    if call_match:
        recent_history.append({
            "call_id": call_match.group(1),
            "artifact_ids": [art_match.group(1)] if art_match else [],
        })
    parsed = {
        "role": anchor.get("role"),
        "current_run_id": anchor.get("current_run_id"),
        "recent_history": recent_history,
        "observation": obs,
    }
    for json_key in ("worker_results", "shared_facts", "tasks", "verification_results"):
        if json_key in anchor:
            parsed[json_key] = json.loads(anchor[json_key])
    return parsed


class ScriptedModel:
    def __init__(self, *actions):
        self.actions = list(actions)
        self.messages = []

    def complete(self, messages, **_kwargs):
        self.messages.append(messages)
        assert self.actions, "Unexpected model call"
        action = self.actions.pop(0)
        if callable(action):
            action = action(_parse_prompt_messages(messages))
        if isinstance(action, BaseException):
            raise action
        return json.dumps(action)


class LocalFixtureExecutor:
    """Run only the two known Python fixtures; no Docker/model/network needed."""

    def __init__(self, barrier=None):
        self.barrier = barrier
        self.calls = []
        self.lock = Lock()

    def run(self, command, workdir, remote, timeout_sec, max_output_chars):
        assert command in {"python3 solve.py", "python3 verify.py"}
        with self.lock:
            self.calls.append((command, Path(workdir)))
        if self.barrier is not None and command == "python3 solve.py":
            self.barrier.wait(timeout=10)
        result = subprocess.run(
            [sys.executable, command.split()[1]], cwd=workdir,
            capture_output=True, text=True, timeout=timeout_sec, check=False,
        )
        return CommandResult(command, result.returncode, result.stdout, result.stderr, 0.01)


def subtask(task_id, **overrides):
    return {
        "id": task_id, "goal": "Derive the answer from the local input.",
        "remote_access": "none", "max_steps": 6,
        "completion_criteria": ["Report a candidate and the actual tool evidence."],
        **overrides,
    }


def dispatch(*tasks):
    return {"action": "dispatch", "plan": "Investigate independent local approaches.", "tasks": list(tasks)}


def write_script(label="first"):
    content = (
        f"# {label} private workspace\n"
        "from pathlib import Path\n"
        "print(bytes.fromhex(Path('input.txt').read_text().strip()).decode())\n"
    )
    return {"action": "call_tool", "tool": "write_file", "arguments": {"path": "solve.py", "content": content}}


def evidence_for(payload):
    latest = payload["recent_history"][-1]
    return [{
        "run_id": payload["current_run_id"], "call_id": latest["call_id"],
        "artifact_id": (latest.get("artifact_ids") or [None])[0],
    }]


def finish_worker(payload):
    evidence = evidence_for(payload)
    return {
        "action": "finish_worker", "summary": "Decoded the original local input.",
        "findings": [{"text": "The input decodes to the candidate.", "evidence": evidence}],
        "evidence": evidence, "candidate_flags": [FLAG],
    }


def finish_verification(payload):
    evidence = evidence_for(payload)
    return {
        "action": "finish_verification", "verdict": "supported", "summary": "The local fixture reproduced the candidate.",
        "checks": [{"method": "Decode the original input with the fixture checker.",
                    "call_id": evidence[0]["call_id"], "result": "supported", "evidence": evidence}],
        "evidence": evidence, "candidate_flags": [FLAG],
    }


def write_fixture(tmp_path):
    (tmp_path / "input.txt").write_text(FLAG.encode().hex(), encoding="utf-8")
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "value = bytes.fromhex(Path('input.txt').read_text().strip()).decode()\n"
        "assert value.startswith('flag{') and value.endswith('}')\n"
        "print('independent local check:', value)\n",
        encoding="utf-8",
    )


def make_loop(tmp_path, supervisor, worker_factory, executor=None, *, resume_from=None, workers=2):
    return TeamLoop(
        challenge=Challenge(name="team-fixture", limits=Limits(max_steps=12)),
        challenge_dir=tmp_path, llm=supervisor,
        executor=executor or LocalFixtureExecutor(),
        llm_factory=worker_factory,
        executor_factory=lambda _remote_access: executor or LocalFixtureExecutor(),
        planning_steps=0, workers=workers,
        logger=RunLogger(resume_from) if resume_from else None,
        resume=resume_from is not None,
    )


def child_dir(loop, task_id):
    return loop.logger.run_dir / "agents" / task_id / "run"


def test_split_parallel_isolated_files_merge_and_independent_verification(tmp_path):
    write_fixture(tmp_path)
    executor = LocalFixtureExecutor(Barrier(2))
    models = {
        "left": ScriptedModel(write_script("left"), COMMAND, finish_worker),
        "right": ScriptedModel(write_script("right"), COMMAND, finish_worker),
    }
    verifier = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, finish_verification)
    supervisor = ScriptedModel(
        dispatch(subtask("left"), subtask("right")),
        {"action": "verify", "task_ids": ["left", "right"]},
        {"action": "finish", "status": "done", "summary": "The candidate has independent local support.", "flag": FLAG},
    )
    loop = make_loop(tmp_path, supervisor, lambda role, task_id: verifier if role == "verifier" else models[task_id], executor)

    result = loop.run()

    assert result.status == "done"
    assert result.flag == FLAG
    assert set(loop.state.team_results) == {"left", "right"}
    assert len(loop.state.team_verifications) == 1
    verification = next(iter(loop.state.team_verifications.values()))
    assert verification["verdict"] == "supported"
    assert verification["candidate_flags"] == [FLAG]
    assert verification["checks"][0]["evidence"]
    run_ids = {report["run_id"] for report in loop.state.team_results.values()}
    assert len(run_ids) == 2
    assert verification["run_id"] not in run_ids
    for task_id in ("left", "right"):
        run_dir = child_dir(loop, task_id)
        assert (run_dir / "work" / "solve.py").read_text().startswith(f"# {task_id} private workspace")
        assert (run_dir / "checkpoints.sqlite").exists()
        assert (run_dir / "executions.sqlite").exists()
        report = loop.state.team_results[task_id]
        assert report["status"] == "completed"
        assert report["evidence"][0]["run_id"] == report["run_id"]
        assert all(ref["task_id"] == task_id for ref in report["artifacts"])
    assert len([command for command, _ in executor.calls if command == "python3 solve.py"]) == 2
    assert len([command for command, _ in executor.calls if command == "python3 verify.py"]) == 1
    merged_context = _parse_prompt_messages(supervisor.messages[1])
    assert {report["task_id"] for report in merged_context["worker_results"]} == {"left", "right"}
    assert merged_context["shared_facts"]
    assert all("history" not in report for report in merged_context["worker_results"])
    publication = json.loads((loop.logger.run_dir / "team_success.json").read_text())
    assert publication["flag"] == FLAG
    assert publication["verification"]["run_id"] == verification["run_id"]
    completed = make_loop(
        tmp_path, ScriptedModel(),
        lambda role, task_id: pytest.fail("Completed team must not create a worker"),
        executor, resume_from=loop.logger.run_dir,
    )
    assert completed.run().flag == FLAG
    publication["flag"] = "flag{edited_publication}"
    (loop.logger.run_dir / "team_success.json").write_text(json.dumps(publication), encoding="utf-8")
    damaged = make_loop(
        tmp_path, ScriptedModel(),
        lambda role, task_id: pytest.fail("Publication checks must not create a worker"),
        executor, resume_from=loop.logger.run_dir,
    )
    assert damaged.run().status == "recovery_blocked"
    assert not (loop.logger.run_dir / "case_draft.yaml").exists()


def test_failed_branch_keeps_other_result_and_can_be_reassigned(tmp_path):
    write_fixture(tmp_path)
    models = {
        "broken": ScriptedModel(RuntimeError("unavailable model")),
        "healthy": ScriptedModel(write_script("healthy"), COMMAND, finish_worker),
        "retry": ScriptedModel(write_script("retry"), COMMAND, finish_worker),
    }
    supervisor = ScriptedModel(
        dispatch(subtask("broken"), subtask("healthy")),
        dispatch(subtask("retry", supersedes="broken")),
        FINISH,
    )
    loop = make_loop(tmp_path, supervisor, lambda role, task_id: models[task_id])

    assert loop.run().status == "give_up"

    assert loop.state.team_results["broken"]["status"] == "failed"
    assert "unavailable model" in loop.state.team_results["broken"]["failure_reason"]
    assert loop.state.team_results["healthy"]["status"] == "completed"
    assert loop.state.team_results["retry"]["status"] == "completed"
    assert loop.state.team_tasks["retry"]["supersedes"] == "broken"
    assert loop.state.team_results["healthy"]["evidence"]
    assert not (loop.logger.run_dir / "final_flag.txt").exists()


def test_solver_candidate_cannot_finish_without_independent_verifier(tmp_path):
    write_fixture(tmp_path)
    solver = ScriptedModel(write_script(), COMMAND, finish_worker)
    supervisor = ScriptedModel(
        dispatch(subtask("inspect")),
        {"action": "finish", "status": "done", "summary": "I believe this candidate.", "flag": FLAG},
        FINISH,
    )
    loop = make_loop(tmp_path, supervisor, lambda role, task_id: solver)

    result = loop.run()

    assert result.flag is None
    assert result.status != "done"
    assert loop.state.team_results["inspect"]["candidate_flags"] == [FLAG]
    assert loop.state.team_verifications == {}
    assert not (loop.logger.run_dir / "final_flag.txt").exists()
    assert not (loop.logger.run_dir / "team_success.json").exists()


def test_verifier_refutes_a_constructed_wrong_candidate_with_a_real_check(tmp_path):
    write_fixture(tmp_path)
    wrong_flag = "flag{incorrect}"
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "actual = bytes.fromhex(Path('input.txt').read_text().strip()).decode()\n"
        f"assert actual != {wrong_flag!r}\n"
        f"print('REFUTED: {wrong_flag} does not match', actual)\n",
        encoding="utf-8",
    )

    def wrong_report(payload):
        report = finish_worker(payload)
        report["candidate_flags"] = [wrong_flag]
        return report

    def refute(payload):
        evidence = evidence_for(payload)
        evidence[0]["quote"] = f"REFUTED: {wrong_flag}"
        return {
            "action": "finish_verification", "verdict": "refuted",
            "summary": "The claimed candidate differs from the decoded original input.",
            "checks": [{"method": "Compare the claim against the decoded original input.",
                        "call_id": evidence[0]["call_id"], "result": "refuted", "evidence": evidence}],
            "evidence": evidence,
        }

    solver = ScriptedModel(write_script(), COMMAND, wrong_report)
    verifier = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, refute)
    supervisor = ScriptedModel(
        dispatch(subtask("incorrect")),
        {"action": "verify", "task_ids": ["incorrect"]},
        FINISH,
    )
    loop = make_loop(tmp_path, supervisor, lambda role, task_id: verifier if role == "verifier" else solver)

    result = loop.run()

    assert result.status == "give_up"
    assert result.flag is None
    assert loop.state.team_results["incorrect"]["candidate_flags"] == [wrong_flag]
    verification = next(iter(loop.state.team_verifications.values()))
    assert verification["verdict"] == "refuted"
    assert verification["checks"][0]["result"] == "refuted"
    assert verification["checks"][0]["evidence"][0]["quote"] == f"REFUTED: {wrong_flag}"
    assert verification["candidate_flags"] == []
    assert not (loop.logger.run_dir / "final_flag.txt").exists()


def test_resume_parent_uses_completed_children_without_more_worker_calls(tmp_path):
    write_fixture(tmp_path)
    executor = LocalFixtureExecutor()
    solver = ScriptedModel(write_script(), COMMAND, finish_worker)
    loop = make_loop(
        tmp_path, ScriptedModel(dispatch(subtask("inspect")), KeyboardInterrupt("pause supervisor")),
        lambda role, task_id: solver, executor,
    )
    with pytest.raises(KeyboardInterrupt, match="pause supervisor"):
        loop.run()
    parent_run_id = loop.state.run_id
    saved_result = dict(loop.state.team_results["inspect"])
    worker_calls = len(solver.messages)
    # The graph checkpoint, not this editable diagnostic snapshot, owns recovery.
    loop.logger.state_path.write_text('{"tampered":true}', encoding="utf-8")
    resumed = make_loop(
        tmp_path, ScriptedModel(FINISH),
        lambda role, task_id: pytest.fail("Completed child must not need a new model"),
        executor, resume_from=loop.logger.run_dir,
    )

    assert resumed.run().status == "give_up"

    assert resumed.state.run_id == parent_run_id
    assert resumed.state.team_results["inspect"] == saved_result
    assert resumed.state.team_tasks["inspect"]["id"] == "inspect"
    assert len(executor.calls) == 1
    assert len(solver.messages) == worker_calls


def test_resume_interrupted_child_keeps_identity_and_completed_tool_result(tmp_path):
    write_fixture(tmp_path)
    executor = LocalFixtureExecutor()
    interrupted = ScriptedModel(write_script(), COMMAND, KeyboardInterrupt("pause child"))
    loop = make_loop(
        tmp_path, ScriptedModel(dispatch(subtask("inspect"))),
        lambda role, task_id: interrupted, executor,
    )
    with pytest.raises(KeyboardInterrupt, match="pause child"):
        loop.run()
    child_state = json.loads((child_dir(loop, "inspect") / "state.json").read_text())
    before_run_id = child_state["run_id"]
    completion = ScriptedModel(finish_worker)
    resumed = make_loop(
        tmp_path, ScriptedModel(FINISH), lambda role, task_id: completion,
        executor, resume_from=loop.logger.run_dir,
    )

    assert resumed.run().status == "give_up"

    report = resumed.state.team_results["inspect"]
    assert report["status"] == "completed"
    assert report["run_id"] == before_run_id
    assert len(completion.messages) == 1
    assert len(executor.calls) == 1
    assert report["evidence"][0]["call_id"] in {item["call_id"] for item in child_state["tool_history"]}


def test_interrupted_batch_reuses_sibling_completed_before_parent_merge(tmp_path, monkeypatch):
    write_fixture(tmp_path)
    completed = Event()
    original = WorkerRunner.run_solver

    def mark_completed(runner, subtask, *args, **kwargs):
        result = original(runner, subtask, *args, **kwargs)
        if subtask.id == "finished":
            assert result.status == "completed"
            completed.set()
        return result

    def interrupt_after_sibling(_payload):
        assert completed.wait(timeout=10), "The independent sibling never finished"
        raise KeyboardInterrupt("pause batch before merge")

    monkeypatch.setattr(WorkerRunner, "run_solver", mark_completed)
    models = {
        "finished": ScriptedModel(write_script("finished"), COMMAND, finish_worker),
        "interrupted": ScriptedModel(write_script("interrupted"), COMMAND, interrupt_after_sibling),
    }
    executor = LocalFixtureExecutor()
    loop = make_loop(
        tmp_path, ScriptedModel(dispatch(subtask("finished"), subtask("interrupted"))),
        lambda role, task_id: models[task_id], executor,
    )
    with pytest.raises(KeyboardInterrupt, match="pause batch before merge"):
        loop.run()
    completed_result = json.loads((child_dir(loop, "finished").parent / "result.json").read_text())
    unused = ScriptedModel()
    resumed_models = {"finished": unused, "interrupted": ScriptedModel(finish_worker)}
    resumed = make_loop(
        tmp_path, ScriptedModel(FINISH), lambda role, task_id: resumed_models[task_id],
        executor, resume_from=loop.logger.run_dir,
    )

    assert resumed.run().status == "give_up"

    assert resumed.state.team_results["finished"] == completed_result
    assert resumed.state.team_results["interrupted"]["status"] == "completed"
    assert not unused.messages
    assert len(executor.calls) == 2


def test_remote_tasks_are_serialized_even_with_different_resource_labels(tmp_path):
    write_fixture(tmp_path)

    class RemoteExecutor(LocalFixtureExecutor):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.max_active = 0
            self.overlapped = Event()

        def run(self, *args, **kwargs):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                if self.active > 1:
                    self.overlapped.set()
            try:
                # Hold the first operation open long enough that an incorrectly
                # parallel second operation would reach the same fake remote.
                self.overlapped.wait(timeout=0.5)
                return super().run(*args, **kwargs)
            finally:
                with self.lock:
                    self.active -= 1

    executor = RemoteExecutor()
    models = {
        name: ScriptedModel(write_script(name), COMMAND, finish_worker)
        for name in ("remote-one", "remote-two")
    }
    supervisor = ScriptedModel(
        dispatch(
            subtask("remote-one", remote_access="exclusive", remote_resource="label-one"),
            subtask("remote-two", remote_access="exclusive", remote_resource="label-two"),
        ),
        FINISH,
    )
    loop = make_loop(tmp_path, supervisor, lambda role, task_id: models[task_id], executor)

    assert loop.run().status == "give_up"

    assert executor.max_active == 1
    assert len(executor.calls) == 2
    assert {result["status"] for result in loop.state.team_results.values()} == {"completed"}


def test_unknown_remote_outcome_blocks_other_remote_work_but_allows_local_work(tmp_path):
    write_fixture(tmp_path)

    class InterruptedRemoteExecutor(LocalFixtureExecutor):
        interrupt = True

        def run(self, command, workdir, *args, **kwargs):
            if self.interrupt:
                self.calls.append((command, Path(workdir)))
                raise KeyboardInterrupt("remote result unknown")
            return super().run(command, workdir, *args, **kwargs)

    executor = InterruptedRemoteExecutor()
    first_model = ScriptedModel(write_script(), COMMAND)
    loop = make_loop(
        tmp_path,
        ScriptedModel(dispatch(subtask("remote-first", remote_access="exclusive"))),
        lambda role, task_id: first_model, executor,
    )
    with pytest.raises(KeyboardInterrupt, match="remote result unknown"):
        loop.run()
    interrupted_state = json.loads((child_dir(loop, "remote-first") / "state.json").read_text())
    executor.interrupt = False
    local_model = ScriptedModel(write_script("local"), COMMAND, finish_worker)
    local_verifier = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, finish_verification)
    unused_remote_model = ScriptedModel()

    def resumed_factory(role, task_id):
        if role == "verifier":
            return local_verifier
        if task_id == "remote-first":
            return unused_remote_model
        assert task_id == "local", "Unknown remote effects must block before model execution"
        return local_model

    supervisor = ScriptedModel(
        dispatch(
            subtask("remote-new", remote_access="exclusive", remote_resource="different-label"),
            subtask("local"),
        ),
        {"action": "verify", "task_ids": ["remote-first"], "remote_access": "none"},
        FINISH,
    )
    resumed = make_loop(
        tmp_path, supervisor, resumed_factory, executor, resume_from=loop.logger.run_dir,
    )

    assert resumed.run().status == "give_up"

    assert resumed.state.team_remote_blocked is True
    assert resumed.state.team_results["remote-first"]["status"] == "blocked"
    assert resumed.state.team_results["remote-first"]["run_id"] == interrupted_state["run_id"]
    assert resumed.state.team_results["remote-new"]["status"] == "blocked"
    assert "unknown" in resumed.state.team_results["remote-new"]["failure_reason"]
    assert resumed.state.team_results["local"]["status"] == "completed"
    verification = next(iter(resumed.state.team_verifications.values()))
    assert verification["verdict"] == "supported"
    assert resumed.state.team_tasks[verification["task_id"]]["remote_access"] == "none"
    assert len(executor.calls) == 3, "Only the uncertain old command and two local checks may run"
    assert not unused_remote_model.messages
    assert not child_dir(resumed, "remote-new").exists()


@pytest.mark.parametrize("failure", ["timeout", "executor_exception", "known_nonzero_exit"])
def test_recorded_remote_transport_failures_block_followup_but_known_exit_does_not(tmp_path, failure):
    write_fixture(tmp_path)

    class FailingRemoteExecutor(LocalFixtureExecutor):
        def run(self, command, workdir, *args, **kwargs):
            if "remote-first" in Path(workdir).parts:
                self.calls.append((command, Path(workdir)))
                if failure == "executor_exception":
                    raise RuntimeError("remote transport lost")
                return CommandResult(
                    command, 124 if failure == "timeout" else 1, "", "remote failure", 0.01,
                    timed_out=failure == "timeout",
                )
            return super().run(command, workdir, *args, **kwargs)

    executor = FailingRemoteExecutor()
    first = ScriptedModel(COMMAND, {"action": "finish_worker", "summary": "The command exited unsuccessfully."})
    next_model = ScriptedModel(write_script(), COMMAND, finish_worker)
    supervisor = ScriptedModel(
        dispatch(subtask("remote-first", remote_access="exclusive")),
        dispatch(subtask("remote-next", remote_access="exclusive")),
        FINISH,
    )
    loop = make_loop(tmp_path, supervisor, lambda role, task_id: first if task_id == "remote-first" else next_model, executor)

    assert loop.run().status == "give_up"

    uncertain = failure != "known_nonzero_exit"
    assert loop.state.team_remote_blocked is uncertain
    assert loop.state.team_results["remote-next"]["status"] == ("blocked" if uncertain else "completed")
    assert len(executor.calls) == (1 if uncertain else 2)
    if uncertain:
        assert loop.state.team_results["remote-first"]["status"] == "blocked"
        assert len(first.messages) == 1, "A remote transport failure must stop the current worker immediately"
        assert not next_model.messages


def test_interrupted_remote_verifier_recovers_its_identity_without_replaying_command(tmp_path):
    write_fixture(tmp_path)

    class VerifierInterruptionExecutor(LocalFixtureExecutor):
        interrupt = True

        def run(self, command, workdir, *args, **kwargs):
            if command == "python3 verify.py" and self.interrupt:
                self.calls.append((command, Path(workdir)))
                raise KeyboardInterrupt("verifier remote outcome unknown")
            return super().run(command, workdir, *args, **kwargs)

    executor = VerifierInterruptionExecutor()
    solver = ScriptedModel(write_script(), COMMAND, finish_worker)
    verifier = ScriptedModel({"action": "run_command", "command": "python3 verify.py"})
    supervisor = ScriptedModel(
        dispatch(subtask("inspect")),
        {"action": "verify", "task_ids": ["inspect"], "remote_access": "exclusive"},
    )
    loop = make_loop(tmp_path, supervisor, lambda role, task_id: verifier if role == "verifier" else solver, executor)
    with pytest.raises(KeyboardInterrupt, match="verifier remote outcome unknown"):
        loop.run()
    verifier_task_id = loop.state.team_verifier_task["id"]
    saved_child = json.loads((child_dir(loop, verifier_task_id) / "state.json").read_text())
    executor.interrupt = False
    unused = ScriptedModel()

    def recovery_factory(role, task_id):
        assert role == "verifier" and task_id == verifier_task_id
        return unused

    resumed = make_loop(
        tmp_path, ScriptedModel(FINISH), recovery_factory, executor,
        resume_from=loop.logger.run_dir,
    )

    assert resumed.run().status == "give_up"

    report = resumed.state.team_verifications[verifier_task_id]
    assert report["run_id"] == saved_child["run_id"]
    assert report["status"] == "blocked"
    assert report["verdict"] == "uncertain"
    assert report["candidate_flags"] == []
    assert resumed.state.team_remote_blocked is True
    assert not unused.messages
    assert len(executor.calls) == 2


@pytest.mark.parametrize("tampered", [False, True])
def test_finished_parent_resume_rechecks_child_evidence_without_running_agents(tmp_path, tampered):
    write_fixture(tmp_path)
    solver = ScriptedModel(write_script(), COMMAND, finish_worker)
    verifier = ScriptedModel({"action": "run_command", "command": "python3 verify.py"}, finish_verification)
    supervisor = ScriptedModel(
        dispatch(subtask("inspect")),
        {"action": "verify", "task_ids": ["inspect"]},
        {"action": "finish", "status": "done", "summary": "Independently checked.", "flag": FLAG},
    )
    executor = LocalFixtureExecutor()
    loop = make_loop(tmp_path, supervisor, lambda role, task_id: verifier if role == "verifier" else solver, executor)
    assert loop.run().flag == FLAG
    if tampered:
        report = loop.state.team_results["inspect"]
        evidence_id = report["evidence"][0]["artifact_id"]
        artifact = next(ref["artifact"] for ref in report["artifacts"] if ref["artifact"]["artifact_id"] == evidence_id)
        (child_dir(loop, "inspect") / artifact["path"]).write_text("corrupted evidence", encoding="utf-8")
    idle_supervisor = ScriptedModel()
    resumed = make_loop(
        tmp_path, idle_supervisor,
        lambda role, task_id: pytest.fail("Completed parent must not execute child agents"),
        executor, resume_from=loop.logger.run_dir,
    )

    result = resumed.run()

    assert result.status == ("recovery_blocked" if tampered else "done")
    if tampered:
        assert "evidence" in result.reason.lower()
        assert "changed" in result.reason.lower()
    else:
        assert result.flag == FLAG
    assert not idle_supervisor.messages
    assert len(executor.calls) == 2


@pytest.mark.parametrize("workers", [0, 5])
def test_worker_limit_is_validated_before_start(tmp_path, workers):
    with pytest.raises(ValueError, match="worker|between|1.*4"):
        make_loop(tmp_path, ScriptedModel(), lambda role, task_id: ScriptedModel(), workers=workers)


def test_worker_executor_preserves_parent_sandbox_profile_and_enforces_network(tmp_path):
    from alice_ctf.executor import DockerExecutor
    from alice_ctf.schema import Category

    parent_executor = DockerExecutor.for_category(Category.CRYPTO, network_mode="restricted-lab")
    loop = TeamLoop(
        challenge=Challenge(name="team-crypto", category=Category.CRYPTO, limits=Limits(max_steps=4)),
        challenge_dir=tmp_path,
        llm=ScriptedModel(),
        executor=parent_executor,
        planning_steps=0,
        workers=2,
    )

    local_worker = loop._new_worker_executor("none")
    remote_worker = loop._new_worker_executor("exclusive")

    assert local_worker.profile == parent_executor.profile
    assert local_worker.profile.name == "crypto"
    assert local_worker.profile.memory == "4g"
    assert local_worker.memory == "4g"
    assert local_worker.image_name == "alice-sandbox:crypto"
    assert local_worker.network_mode == "none"

    assert remote_worker.profile == parent_executor.profile
    assert remote_worker.profile.name == "crypto"
    assert remote_worker.profile.memory == "4g"
    assert remote_worker.memory == "4g"
    assert remote_worker.image_name == "alice-sandbox:crypto"
    assert remote_worker.network_mode == "restricted-lab"
