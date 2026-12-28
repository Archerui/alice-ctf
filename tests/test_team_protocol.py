import json

import pytest
from pydantic import ValidationError

from alice_ctf.artifact_store import ArtifactRef
from alice_ctf.team_protocol import (
    CancelAction,
    DispatchAction,
    EvidenceRef,
    FinishVerificationAction,
    FinishWorkerAction,
    Subtask,
    TeamArtifactRef,
    TeamRunCommandAction,
    VerificationCheck,
    VerificationResult,
    WorkerResult,
    parse_supervisor_action,
    parse_verifier_action,
    parse_worker_action,
)


def artifact() -> ArtifactRef:
    return ArtifactRef(
        artifact_id="a" * 32, path="artifacts/" + "a" * 32 + ".txt",
        sha256="b" * 64, size_bytes=7, media_type="text/plain",
        source_call_id="observed-call", kind="stdout",
    )


def test_subtask_defaults_keep_remote_operations_exclusive() -> None:
    task = Subtask(id="factor-n", goal="Recover a nontrivial factor of n")
    assert task.remote_access == "exclusive"
    assert task.max_steps == 12
    assert task.timeout_sec == 300
    assert "read_file" in task.allowed_tools
    assert "load_skill" in task.allowed_tools


@pytest.mark.parametrize("task_id", ["../other", "/host", "a/b", ".", "a b", "a" * 65])
def test_task_ids_cannot_escape_child_namespace(task_id: str) -> None:
    with pytest.raises(ValidationError):
        Subtask(id=task_id, goal="inspect")


@pytest.mark.parametrize("updates", [
    {"max_steps": "12"}, {"max_steps": True}, {"timeout_sec": 0},
    {"remote_access": "shared"}, {"allowed_tools": ["read_file", "read_file"]},
    {"allowed_tools": [""]}, {"supersedes": "inspect"},
    {"remote_access": "none", "remote_resource": "same-server"},
    {"directory": "/arbitrary/host/path"},
])
def test_subtask_rejects_ambiguous_permissions_and_coerced_limits(updates: dict) -> None:
    with pytest.raises(ValidationError):
        Subtask.model_validate({"id": "inspect", "goal": "inspect", **updates})


def test_artifact_handoff_preserves_child_namespace_and_hash() -> None:
    ref = TeamArtifactRef(run_id="solver-run-a", task_id="factor-n", artifact=artifact())
    task = Subtask(id="check-factor", goal="Check recovered factor", input_artifacts=[ref])
    restored = Subtask.model_validate_json(task.model_dump_json())
    assert restored.input_artifacts[0].artifact.sha256 == "b" * 64
    assert restored.input_artifacts[0].run_id == "solver-run-a"
    assert restored.input_artifacts[0].task_id == "factor-n"
    with pytest.raises(ValidationError, match="duplicate references"):
        Subtask(id="check", goal="check", input_artifacts=[ref, ref])


def test_dispatch_bounded_batch_and_unique_ids() -> None:
    task = Subtask(id="factor", goal="factor n")
    with pytest.raises(ValidationError, match="unique"):
        DispatchAction(action="dispatch", tasks=[task, task])
    with pytest.raises(ValidationError):
        DispatchAction(action="dispatch", tasks=[Subtask(id=f"a{i}", goal="inspect") for i in range(5)])
    action = parse_supervisor_action(json.dumps({
        "action": "dispatch", "plan": "Compare two independent hypotheses",
        "tasks": [{"id": "factor-again", "supersedes": "factor", "goal": "Try new evidence"}],
    }))
    assert action.tasks[0].supersedes == "factor"


def test_supervisor_cancel_is_explicit_and_verification_is_bounded() -> None:
    action = parse_supervisor_action('{"action":"cancel","task_ids":["blocked-task"],"reason":"Reassigned"}')
    assert isinstance(action, CancelAction)
    with pytest.raises(ValidationError):
        parse_supervisor_action(json.dumps({"action": "verify", "task_ids": [f"t{i}" for i in range(5)]}))


def test_role_parsers_reject_cross_role_actions_and_host_identity_fields() -> None:
    with pytest.raises(ValidationError):
        parse_worker_action('{"action":"submit_flag","flag":"flag{candidate}"}')
    with pytest.raises(ValidationError):
        parse_worker_action('{"action":"dispatch","tasks":[]}')
    with pytest.raises(ValidationError):
        parse_verifier_action('{"action":"finish_worker","summary":"done"}')
    with pytest.raises(ValidationError):
        parse_worker_action('{"action":"finish_worker","summary":"done","run_id":"invented"}')
    with pytest.raises(ValidationError):
        parse_supervisor_action('{"action":"run_command","command":"pwd"}')


def test_tool_actions_support_fences_and_preserve_arguments() -> None:
    parsed = parse_worker_action('Here is the action:\n```json\n{"action":"run_command","command":"python3 check.py"}\n```')
    assert isinstance(parsed, TeamRunCommandAction)
    assert parsed.command == "python3 check.py"
    parsed = parse_verifier_action('{"action":"call_tool","tool":"read_file","arguments":{"path":"input.json"}}')
    assert parsed.arguments == {"path": "input.json"}


def test_invalid_outer_report_cannot_trigger_an_embedded_tool_action() -> None:
    text = json.dumps({
        "action": "finish_worker", "summary": "done",
        "unexpected": {"action": "run_command", "command": "unintended"},
    })
    with pytest.raises(ValidationError):
        parse_worker_action(text)


def test_worker_report_keeps_candidates_unverified() -> None:
    report = parse_worker_action(json.dumps({
        "action": "finish_worker", "summary": "Recovered a candidate",
        "findings": [{"text": "n has factor p", "evidence": [{"run_id": "child-a", "call_id": "call-a"}]}],
        "candidate_flags": ["flag{candidate}"],
    }))
    assert isinstance(report, FinishWorkerAction)
    result = WorkerResult(task_id="factor", run_id="child-a", **report.model_dump(exclude={"action"}))
    assert result.status == "completed"
    assert "verdict" not in result.model_dump()
    assert "confidence" not in result.model_dump()


def test_verifier_cannot_replace_executed_checks_with_confidence() -> None:
    with pytest.raises(ValidationError):
        parse_verifier_action('{"action":"finish_verification","verdict":"supported","summary":"Sure","confidence":100}')
    with pytest.raises(ValidationError, match="matching independent tool check"):
        FinishVerificationAction(action="finish_verification", verdict="supported", summary="No checks")
    uncertain = parse_verifier_action('{"action":"finish_verification","verdict":"uncertain","summary":"No reliable check is available"}')
    assert uncertain.checks == []


def test_verifier_check_outcome_must_match_final_verdict() -> None:
    refuted = VerificationCheck(method="Check p divides n", call_id="fresh-call", result="refuted")
    with pytest.raises(ValidationError):
        FinishVerificationAction(action="finish_verification", verdict="supported", summary="Mismatch", checks=[refuted])
    result = VerificationResult(task_id="verify-factor", run_id="verifier-run", verdict="refuted", summary="Nonzero remainder", checks=[refuted])
    assert result.checks[0].call_id == "fresh-call"
    with pytest.raises(ValidationError, match="incomplete verification"):
        VerificationResult.model_validate({**result.model_dump(), "status": "timeout"})


def test_evidence_requires_valid_artifact_address() -> None:
    with pytest.raises(ValidationError):
        EvidenceRef(run_id="child-a", call_id="call-a", artifact_id="../../flag.txt")
