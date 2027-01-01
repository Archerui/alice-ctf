from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from alice_ctf.artifact_store import ArtifactStore
from alice_ctf.memory import EvidenceRef, MemoryArchive, MemoryManager
from alice_ctf.tool_protocol import ToolCall, ToolError, ToolResult


def manager(**kwargs) -> MemoryManager:
    return MemoryManager(challenge_id="challenge-a", run_id="run-a", environment_id="env-a", **kwargs)


def test_recorded_conclusion_is_inference_and_replays_idempotently() -> None:
    memory = manager()
    first = memory.record(call_id="record-1", kind="hypothesis", text="The RSA moduli may share a prime")
    replay = memory.record(call_id="record-1", kind="hypothesis", text="The RSA moduli may share a prime")
    assert first.id == replay.id
    assert first.status == "inferred"
    assert len(memory.items) == 1


@pytest.mark.parametrize("status", ["verified", "observed"])
def test_model_cannot_self_promote_to_system_status(status: str) -> None:
    with pytest.raises(ValidationError):
        manager().record(call_id="fake", kind="fact", text="I am confident", status=status)


@pytest.mark.parametrize("evidence", [
    {"call_id": "missing"},
    {"call_id": "known", "source_run_id": "another-run"},
    {"artifact_id": "f" * 32},
    {"attachment_path": "source.py", "attachment_sha256": "wrong"},
])
def test_unavailable_or_cross_run_evidence_is_rejected(evidence: dict) -> None:
    with pytest.raises(ValueError):
        manager(known_calls=["known"]).record(
            call_id="record", kind="fact", text="Claim", status="reported", evidence=[evidence],
        )


def test_reported_requires_evidence_and_is_never_verified() -> None:
    memory = manager(known_calls=["read-1"])
    with pytest.raises(ValueError, match="requires existing evidence"):
        memory.record(call_id="record-1", kind="fact", text="Result", status="reported")
    item = memory.record(call_id="record-1", kind="fact", text="Result", status="reported", evidence=[{"call_id": "read-1"}])
    assert item.status == "reported"
    assert item.evidence[0].source_run_id == "run-a"


def test_artifact_evidence_has_its_original_call_and_hash(tmp_path: Path) -> None:
    artifact = ArtifactStore(tmp_path / "run").put_text("n=17", source_call_id="read-1", kind="stdout")
    memory = manager(known_calls=["read-1"], artifacts={artifact.artifact_id: artifact})
    item = memory.record(call_id="record", kind="fact", text="n=17", evidence=[{"artifact_id": artifact.artifact_id}])
    assert item.evidence[0].artifact_sha256 == artifact.sha256
    assert item.evidence[0].call_id == "read-1"
    with pytest.raises(ValueError, match="does not belong"):
        memory.known_calls.add("other")
        memory.record(call_id="bad", kind="fact", text="n=17", evidence=[{"artifact_id": artifact.artifact_id, "call_id": "other"}])


def test_clone_and_apply_allow_durable_tool_result_replay() -> None:
    memory = manager()
    returned = memory.clone().record(call_id="tool-record", kind="hypothesis", text="Try gcd")
    assert memory.items == []
    persisted_tool_output = returned.model_dump(mode="json")
    restarted = manager(items=memory.snapshot())
    restarted.apply_item(persisted_tool_output)
    restarted.apply_item(persisted_tool_output)
    assert len(restarted.items) == 1
    assert restarted.items[0].text == "Try gcd"


def test_rejection_preserves_original_hypothesis_and_deduplicates_revision() -> None:
    memory = manager(known_calls=["gcd"])
    hypothesis = memory.record(call_id="record", kind="hypothesis", text="These moduli share a prime")
    updated = memory.revise(hypothesis.id, call_id="revise", reason="gcd is one", status="rejected", evidence=[{"call_id": "gcd"}], step=4)
    assert updated.status == "rejected"
    assert updated.revisions[0].text == "These moduli share a prime"
    assert updated.revisions[0].status == "inferred"
    replay = memory.revise(hypothesis.id, call_id="revise", reason="gcd is one", status="rejected", evidence=[{"call_id": "gcd"}], step=4)
    assert len(replay.revisions) == 1
    assert len(memory.items) == 1


def test_tool_observations_preserve_evidence_and_failures() -> None:
    memory = manager()
    call = ToolCall(run_id="run-a", workspace_id="work", call_id="call-1", name="run_command", arguments={"command": "python3 solve.py"})
    result = ToolResult(call_id=call.call_id, tool_name=call.name, status="success", output={"stdout": "gcd=1", "exit_code": 0})
    item = memory.observe(call, result, step=1)
    assert item.status == "observed"
    assert item.origin == "tool"
    assert "gcd=1" in item.text
    memory.observe(call, result, step=1)
    assert len(memory.items) == 1
    result.output["exit_code"] = 1
    failed = memory.observe(call, result, step=1)
    assert failed.kind == "failed_attempt"
    assert failed.status == "failed"


def test_timeout_observation_keeps_error_reason() -> None:
    call = ToolCall(run_id="run-a", workspace_id="work", call_id="timeout", name="run_command", arguments={})
    result = ToolResult(call_id="timeout", tool_name="run_command", status="timeout", error=ToolError(code="timeout", message="Service did not respond"))
    item = manager().observe(call, result)
    assert item.status == "failed"
    assert "Service did not respond" in item.text


def test_cross_challenge_memories_cannot_be_applied() -> None:
    item = manager().record(call_id="record", kind="hypothesis", text="Try RSA")
    other = MemoryManager(challenge_id="challenge-b", run_id="run-b", environment_id="env-a")
    with pytest.raises(ValueError, match="another challenge"):
        other.apply_item(item)


def test_archive_environment_change_preserves_old_target_and_marks_stale(tmp_path: Path) -> None:
    memory = manager(known_calls=["curl"])
    item = memory.record(call_id="record", kind="fact", text="http://old.example/ returned 404", status="reported", evidence=[{"call_id": "curl"}])
    archive = MemoryArchive(tmp_path / ".alice" / "memory.json")
    archive.merge(memory.items)
    imported = archive.load(challenge_id="challenge-a", environment_id="env-b")
    assert len(imported) == 1
    assert imported[0].id == item.id
    assert imported[0].text == "http://old.example/ returned 404"
    assert imported[0].status == "stale"
    assert imported[0].environment_id == "env-a"
    assert imported[0].evidence[0].source_run_id == "run-a"
    assert archive.load(challenge_id="other", environment_id="env-a") == []


def test_local_memory_reuse_requires_matching_attachment_hash(tmp_path: Path) -> None:
    memory = manager(attachment_hashes={"source.py": "abc"})
    memory.record(call_id="record", kind="fact", text="source.py uses RSA", scope="local", evidence=[{"attachment_path": "source.py", "attachment_sha256": "abc"}])
    archive = MemoryArchive(tmp_path / "memory.json")
    archive.merge(memory.items)
    unchanged = archive.load(challenge_id="challenge-a", environment_id="env-b", attachment_hashes={"source.py": "abc"})
    changed = archive.load(challenge_id="challenge-a", environment_id="env-b", attachment_hashes={"source.py": "def"})
    assert unchanged[0].status == "inferred"
    assert changed[0].status == "stale"
    with pytest.raises(ValueError, match="original attachment"):
        memory.record(call_id="bad", kind="fact", text="Untracked generated file", scope="local")


def test_local_observation_without_attachment_provenance_is_stale_on_next_run(tmp_path: Path) -> None:
    memory = manager()
    call = ToolCall(run_id="run-a", workspace_id="work", call_id="read", name="read_file", arguments={"path": "generated.py"})
    memory.observe(call, ToolResult(call_id="read", tool_name="read_file", status="success", output={"text": "print(1)"}))
    archive = MemoryArchive(tmp_path / "memory.json")
    archive.merge(memory.items)
    assert archive.load(challenge_id="challenge-a", environment_id="env-a")[0].status == "stale"


def test_archive_merges_concurrent_runs_without_losing_entries(tmp_path: Path) -> None:
    path = tmp_path / "memory.json"

    def export(index: int) -> None:
        memory = MemoryManager(challenge_id="challenge-a", run_id=f"run-{index}", environment_id="env-a")
        item = memory.record(call_id="record", kind="hypothesis", text=f"hypothesis {index}")
        MemoryArchive(path).merge([item])

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(export, range(15)))
    assert len(MemoryArchive(path).load(challenge_id="challenge-a", environment_id="env-a")) == 15


def test_revision_cannot_revalidate_historical_environment() -> None:
    original = manager().record(call_id="old", kind="hypothesis", text="Old remote uses RSA")
    new = MemoryManager(challenge_id="challenge-a", run_id="run-b", environment_id="env-b", items=[original])
    revised = new.revise(original.id, call_id="new", text="Maybe this still applies", reason="Reuse")
    assert revised.status == "stale"
    assert revised.environment_id == "env-a"


def test_empty_evidence_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EvidenceRef()


def test_old_checkpoint_export_cannot_erase_newer_revision(tmp_path: Path) -> None:
    original = manager()
    item = original.record(call_id="record", kind="hypothesis", text="Shared prime hypothesis")
    archive = MemoryArchive(tmp_path / "memory.json")
    archive.merge(original.items)
    revised = original.clone()
    revised.revise(item.id, call_id="reject", status="rejected", reason="gcd equals one")
    archive.merge(revised.items)
    archive.merge(original.items)
    result = archive.load(challenge_id="challenge-a", environment_id="env-a")
    assert result[0].status == "rejected"
    assert len(result[0].revisions) == 1


def test_imported_staleness_does_not_corrupt_original_archive_record(tmp_path: Path) -> None:
    memory = manager()
    memory.record(call_id="record", kind="hypothesis", text="Old environment hypothesis")
    archive = MemoryArchive(tmp_path / "memory.json")
    archive.merge(memory.items)
    changed_environment_view = archive.load(challenge_id="challenge-a", environment_id="env-b")
    assert changed_environment_view[0].status == "stale"
    archive.merge(changed_environment_view)
    original_environment_view = archive.load(challenge_id="challenge-a", environment_id="env-a")
    assert original_environment_view[0].status == "inferred"


@pytest.mark.parametrize("requested", ["challenge", "local"])
def test_remote_evidence_cannot_be_relabelled_as_environment_independent(requested: str) -> None:
    memory = manager(known_calls=["curl"], attachment_hashes={"source.py": "abc"})
    item = memory.record(
        call_id="record", kind="fact", text="Remote banner says RSA", status="reported", scope=requested,
        evidence=[{"call_id": "curl"}, {"attachment_path": "source.py", "attachment_sha256": "abc"}],
    )
    assert item.scope == "remote"


def test_revising_task_hypothesis_with_dynamic_evidence_narrows_lifetime() -> None:
    memory = manager(known_calls=["curl"])
    item = memory.record(call_id="record", kind="hypothesis", text="May be RSA", scope="challenge")
    revised = memory.revise(item.id, call_id="revise", reason="Remote confirmed an RSA banner", evidence=[{"call_id": "curl"}], status="reported")
    assert revised.scope == "remote"


def test_original_file_observation_supports_local_conclusion() -> None:
    memory = manager(attachment_hashes={"source.py": "abc"})
    call = ToolCall(run_id="run-a", workspace_id="work", call_id="read", name="read_file", arguments={"path": "source.py"})
    memory.observe(call, ToolResult(call_id="read", tool_name="read_file", status="success", output={"text": "RSA"}))
    conclusion = memory.record(call_id="record", kind="fact", text="Source uses RSA", scope="local", evidence=[
        {"call_id": "read"}, {"attachment_path": "source.py", "attachment_sha256": "abc"},
    ])
    assert conclusion.scope == "local"


@pytest.mark.parametrize("tool", ["record_memory", "revise_memory", "search_skills", "load_skill"])
def test_knowledge_and_memory_tool_errors_are_retained_as_failed_attempts(tool: str) -> None:
    memory = manager()
    call = ToolCall(run_id="run-a", workspace_id="work", call_id="failed-call", name=tool, arguments={})
    result = ToolResult(call_id=call.call_id, tool_name=tool, status="error", error=ToolError(code="invalid_arguments", message="Unknown current-run evidence or knowledge identifier"))
    item = memory.observe(call, result)
    assert item.kind == "failed_attempt"
    assert item.status == "failed"
    assert item.origin == "tool"
    assert item.evidence[0].call_id == call.call_id
    assert "Unknown current-run evidence or knowledge identifier" in item.text
    memory.observe(call, result)
    assert len(memory.items) == 1


@pytest.mark.parametrize("tool", ["record_memory", "revise_memory", "search_skills", "load_skill"])
def test_successful_knowledge_and_memory_tools_do_not_duplicate_observations(tool: str) -> None:
    memory = manager()
    call = ToolCall(run_id="run-a", workspace_id="work", call_id="success-call", name=tool, arguments={})
    result = ToolResult(call_id=call.call_id, tool_name=tool, status="success", output={})
    assert memory.observe(call, result) is None
    assert memory.items == []


def test_large_tool_outputs_are_summarized_compactly_with_artifact_refs() -> None:
    memory = manager()
    cmd_call = ToolCall(
        run_id="run-a", workspace_id="work", call_id="cmd-1", name="run_command",
        arguments={"command": "python3 solve.py"},
    )
    cmd_result = ToolResult(
        call_id="cmd-1", tool_name="run_command", status="success",
        output={
            "command": "python3 solve.py",
            "exit_code": 0,
            "stdout": "START_MARKER\n" + ("A" * 30000) + "\nEND_MARKER",
            "stderr": "WARN_MARKER\n" + ("B" * 10000),
            "stdout_artifact_id": "a" * 32,
            "stderr_artifact_id": "b" * 32,
        },
    )
    cmd_item = memory.observe(cmd_call, cmd_result, step=1)
    assert len(cmd_item.text) <= 1350
    assert "START_MARKER" in cmd_item.text
    assert "END_MARKER" in cmd_item.text
    assert "a" * 32 in cmd_item.text

    read_call = ToolCall(
        run_id="run-a", workspace_id="work", call_id="read-1", name="read_file",
        arguments={"path": "chall.py"},
    )
    read_result = ToolResult(
        call_id="read-1", tool_name="read_file", status="success",
        output={
            "path": "chall.py",
            "start_line": 1,
            "end_line": 200,
            "total_lines": 500,
            "content": "def encrypt():\n" + ("x = 1\n" * 4000),
            "content_artifact_id": "c" * 32,
        },
    )
    read_item = memory.observe(read_call, read_result, step=2)
    assert len(read_item.text) <= 1350
    assert "path=chall.py" in read_item.text
    assert "lines=1-200/500" in read_item.text
    assert "c" * 32 in read_item.text
