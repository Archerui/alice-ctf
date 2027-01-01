import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from alice_ctf.artifact_store import ArtifactStore
from alice_ctf.state import RunState, ToolRecord
from alice_ctf.tool_protocol import ToolCall, ToolResult


def test_run_state_round_trip_preserves_tool_provenance_and_pending_call(tmp_path: Path) -> None:
    reference = ArtifactStore(tmp_path / "run").put_text(
        "完整输出", source_call_id="completed-call", kind="stdout"
    )
    result = ToolResult(
        call_id="completed-call", tool_name="run_command", status="success",
        output={"stdout": "完整输出", "exit_code": 0}, artifacts=[reference],
    )
    state = RunState(
        run_id="run-1", workspace_id="work-1", challenge={"name": "demo"},
        phase="solve", status="interrupted", step=2,
        history=[{"action": "run_command", "call_id": "completed-call"}],
        pending_tool_call=ToolCall(
            call_id="pending-call", run_id="run-1", workspace_id="work-1",
            name="read_file", arguments={"path": "solve.py"},
        ),
        last_tool_result=result,
        tool_history=[ToolRecord(
            call_id="completed-call", name="run_command", phase="solve", step=1,
            status="success", artifact_ids=[reference.artifact_id],
        )],
        artifacts={reference.artifact_id: reference},
        validated_candidate_revisions=[("flag{candidate}", 2)],
    )
    snapshot = tmp_path / "run" / "state.json"
    state.save(snapshot)

    restored = RunState.load(snapshot)
    assert restored == state
    assert restored.pending_tool_call.arguments == {"path": "solve.py"}
    assert restored.last_tool_result.artifacts[0] == reference
    assert restored.artifacts[reference.artifact_id].source_call_id == "completed-call"
    assert restored.updated_at.tzinfo is not None


def test_legacy_case_cache_is_dropped_without_mutating_the_checkpoint(tmp_path: Path) -> None:
    state = RunState(run_id="r", workspace_id="w", challenge={}, step=7)
    legacy = {**state.model_dump(mode="json"), "retrieved_cases": [{"id": "old"}]}
    snapshot = tmp_path / "state.json"
    snapshot.write_text(json.dumps(legacy), encoding="utf-8")

    assert RunState.load(snapshot) == RunState.model_validate(legacy) == state
    assert legacy["retrieved_cases"] == [{"id": "old"}]
    with pytest.raises(ValidationError, match="unknown_field"):
        RunState.model_validate({**legacy, "unknown_field": True})


def test_snapshot_rejects_unsupported_schema_version(tmp_path: Path) -> None:
    snapshot = tmp_path / "state.json"
    snapshot.write_text(json.dumps({
        "schema_version": 2, "run_id": "run-1", "workspace_id": "work-1", "challenge": {},
    }), encoding="utf-8")

    with pytest.raises(ValidationError, match="schema_version"):
        RunState.load(snapshot)


def test_atomic_publish_preserves_previous_snapshot_until_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.json"
    state = RunState(run_id="run", workspace_id="work", challenge={})
    state.save(path)
    original_replace = Path.replace
    replacements = []

    def inspect_replacement(temporary: Path, destination: Path) -> Path:
        assert destination == path
        assert RunState.load(path).step == 0
        assert RunState.load(temporary).step == 3
        replacements.append(temporary)
        return original_replace(temporary, destination)

    monkeypatch.setattr(Path, "replace", inspect_replacement)
    state.step = 3
    state.save(path)

    assert len(replacements) == 1
    assert RunState.load(path).step == 3
    assert not list(tmp_path.glob(".state.json.*.tmp"))


def test_failed_snapshot_publish_keeps_previous_json_and_removes_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.json"
    state = RunState(run_id="run", workspace_id="work", challenge={})
    state.save(path)
    previous = path.read_bytes()

    def fail_replace(_temporary: Path, _destination: Path) -> Path:
        raise OSError("simulated publication failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    state.step = 4
    with pytest.raises(OSError, match="simulated publication failure"):
        state.save(path)

    assert path.read_bytes() == previous
    assert RunState.load(path).step == 0
    assert not list(tmp_path.glob(".state.json.*.tmp"))
