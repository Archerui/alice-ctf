from pathlib import Path
import os

import pytest
from pydantic import ValidationError

from alice_ctf.artifact_store import ArtifactStore
from alice_ctf.executor import CommandResult
from alice_ctf.schema import Remote
from alice_ctf.tool_protocol import ToolCall, ToolError, ToolResult
from alice_ctf.tools import MAX_FILE_BYTES, ToolRegistry


class FakeExecutor:
    def __init__(self, result=None):
        self.result = result or CommandResult("echo ok", 0, "ok\n", "", 0.1)
        self.calls = []

    def run(self, *args):
        self.calls.append(args)
        return self.result


@pytest.fixture
def registry(tmp_path: Path):
    work = tmp_path / "run" / "work"
    work.mkdir(parents=True)
    return ToolRegistry(FakeExecutor(), work, ArtifactStore(work.parent), Remote(), max_output_chars=1000)


def invoke(registry, name, **arguments):
    return registry.execute(ToolCall(run_id="run", workspace_id="work", name=name, arguments=arguments))


def test_registry_publishes_strict_real_schemas(registry):
    specs = {spec.name: spec for spec in registry.specs()}
    assert set(specs) == {
        "run_command", "list_files", "read_file", "write_file",
        "edit_file", "search_files", "read_artifact",
    }
    assert specs["read_file"].input_schema["required"] == ["path"]
    assert specs["read_file"].read_only
    assert not specs["write_file"].read_only
    assert not specs["edit_file"].read_only
    assert all(spec.input_schema["additionalProperties"] is False for spec in specs.values())
    specs["read_file"].input_schema.clear()
    assert registry.specs()[2].input_schema


@pytest.mark.parametrize("name,arguments,code", [
    ("no_tool", {}, "unknown_tool"),
    ("run_command", {"command": "x", "extra": 1}, "invalid_arguments"),
    ("read_file", {"path": "x", "start_line": "1"}, "invalid_arguments"),
    ("read_file", {"path": "x", "start_line": 5, "end_line": 4}, "invalid_arguments"),
    ("read_file", {"path": "x", "end_line": 2001}, "invalid_arguments"),
])
def test_bad_calls_are_structured_errors(registry, name, arguments, code):
    result = invoke(registry, name, **arguments)
    assert result.status == "error"
    assert result.error.code == code
    assert registry.executor.calls == []


def test_results_require_consistent_error_status():
    with pytest.raises(ValidationError):
        ToolResult(call_id="a", tool_name="read_file", status="error")
    with pytest.raises(ValidationError):
        ToolResult(call_id="a", tool_name="read_file", status="success", error=ToolError(code="x", message="x"))


def test_write_read_search_and_list_round_trip(registry):
    written = invoke(registry, "write_file", path="/work/nested/solve.py", content="first\nneedle.*here\nlast\n", create_parents=True)
    assert written.status == "success"
    assert written.output["path"] == "nested/solve.py"
    assert written.artifacts[0].artifact_id == written.output["artifact_id"]
    read = invoke(registry, "read_file", path="nested/solve.py", start_line=2, end_line=2)
    assert read.output["content"] == "needle.*here\n"
    assert read.output["total_lines"] == 3
    assert read.truncated and read.artifacts
    search = invoke(registry, "search_files", query=".*")
    assert search.output["matches"] == [{"path": "nested/solve.py", "line_number": 2, "text": "needle.*here"}]
    listing = invoke(registry, "list_files")
    assert {entry["path"] for entry in listing.output["entries"]} == {"nested", "nested/solve.py"}
    assert registry.executor.calls == []


def test_write_requires_explicit_overwrite_and_publishes_new_artifact(registry):
    first = invoke(registry, "write_file", path="solve.py", content="first")
    error = invoke(registry, "write_file", path="solve.py", content="second")
    assert error.error.code == "already_exists"
    assert (registry.work_dir / "solve.py").read_text() == "first"
    second = invoke(registry, "write_file", path="solve.py", content="second", overwrite=True)
    assert second.status == "success" and second.output["replaced"]
    assert registry.artifact_store.read_text(first.artifacts[0].artifact_id)["text"] == "first"
    assert registry.artifact_store.read_text(second.artifacts[0].artifact_id)["text"] == "second"
    assert not list(registry.work_dir.glob(".alice-write-*"))


@pytest.mark.parametrize("path", ["../outside", "/etc/passwd", "/work/../../outside", "/worker/x", "a/../outside", "a\\outside"])
def test_paths_cannot_escape_workspace(registry, path):
    for name, arguments in [("read_file", {}), ("write_file", {"content": "no"}), ("list_files", {}), ("search_files", {"query": "x"})]:
        result = invoke(registry, name, path=path, **arguments)
        assert result.status == "error"
        assert result.error.code in {"invalid_path", "path_outside_workspace"}


def test_symlinks_and_special_files_are_not_followed(registry, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret"
    secret.write_text("original")
    (registry.work_dir / "link").symlink_to(secret)
    (registry.work_dir / "linked_dir").symlink_to(outside, target_is_directory=True)
    os.mkfifo(registry.work_dir / "pipe")
    for path in ("link", "linked_dir/secret", "pipe"):
        assert invoke(registry, "read_file", path=path).status == "error"
        assert invoke(registry, "write_file", path=path, content="overwrite", overwrite=True).status == "error"
    assert secret.read_text() == "original"
    listing = invoke(registry, "list_files")
    assert listing.status == "success"
    assert listing.output["entries"] == []
    assert listing.output["skipped_unsafe"] == 3
    assert invoke(registry, "search_files", query="original").output["matches"] == []


def test_large_read_is_recoverable_via_immutable_artifact(registry):
    text = "a" * 5000 + "TAIL"
    (registry.work_dir / "large.txt").write_text(text)
    read = invoke(registry, "read_file", path="large.txt")
    assert read.truncated and len(read.output["content"]) == 1000
    artifact_id = read.output["content_artifact_id"]
    (registry.work_dir / "large.txt").write_text("changed")
    tail = invoke(registry, "read_artifact", artifact_id=artifact_id, offset=5000, limit=100)
    assert tail.status == "success"
    assert tail.output["text"] == "TAIL"
    assert tail.output["total_chars"] == len(text)
    assert tail.output["has_more"] is False


def test_text_read_rejects_binary_oversize_and_missing(registry):
    (registry.work_dir / "binary").write_bytes(b"hello\0world")
    (registry.work_dir / "large").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    assert invoke(registry, "read_file", path="binary").error.code == "not_text"
    assert invoke(registry, "read_file", path="large").error.code == "file_too_large"
    assert invoke(registry, "read_file", path="missing").error.code == "not_found"


def test_command_outputs_are_preserved_and_nonzero_is_error(registry):
    result = CommandResult("demo", 3, "short", "failure", 0.1)
    result.raw_stdout = "x" * 4000
    registry.executor.result = result
    execution = invoke(registry, "run_command", command="demo")
    assert execution.status == "error"
    assert execution.error.code == "command_failed"
    assert execution.output["exit_code"] == 3
    assert len(execution.output["stdout"]) == 1000
    assert execution.truncated
    assert registry.artifact_store.read_text(execution.output["stdout_artifact_id"])["text"] == "x" * 4000
    assert registry.executor.calls == [("demo", registry.work_dir, registry.remote, registry.timeout_sec, registry.max_output_chars)]


def test_command_timeout_is_distinct_and_retains_partial_output(registry):
    registry.executor.result = CommandResult("sleep", 124, "partial", "", 1.0, timed_out=True)
    result = invoke(registry, "run_command", command="sleep")
    assert result.status == "timeout"
    assert result.error.code == "command_timeout"
    assert result.output["stdout"] == "partial"


def test_executor_exceptions_are_structured_errors(registry):
    def fail(*args):
        raise RuntimeError("docker build failed: missing build dependency\n" + "x" * 5000)
    registry.executor.run = fail
    result = invoke(registry, "run_command", command="true")
    assert result.status == "error"
    assert result.error.code == "execution_error"
    assert "docker build failed: missing build dependency" in result.error.message
    assert len(result.error.message) < 1100


def test_search_and_listing_limits_are_explicit(registry):
    for index in range(5):
        (registry.work_dir / f"{index}.txt").write_text("match\nmatch\n")
    search = invoke(registry, "search_files", query="MATCH", max_results=1, case_sensitive=False)
    assert len(search.output["matches"]) == 1
    assert search.truncated
    listing = invoke(registry, "list_files", max_entries=2)
    assert len(listing.output["entries"]) == 2
    assert listing.truncated


def test_large_search_records_have_full_json_artifact(registry):
    (registry.work_dir / "large.txt").write_text("match" + "x" * 5000)
    result = invoke(registry, "search_files", query="match")
    assert result.status == "success" and result.truncated
    assert result.output["output_artifact_id"]
    full = registry.artifact_store.read_text(result.output["output_artifact_id"])["text"]
    assert "x" * 5000 in full


def test_artifact_lookup_does_not_accept_paths_or_unknown_ids(registry):
    assert invoke(registry, "read_artifact", artifact_id="../work/secret").status == "error"
    assert invoke(registry, "read_artifact", artifact_id="0" * 32).status == "error"


def test_edit_file_single_multi_and_replace_all(registry):
    target = registry.work_dir / "solve.py"
    target.write_text("p = 17\nq = 19\nprint(p, p)\n", encoding="utf-8")
    os.chmod(target, 0o750)

    edited = invoke(registry, "edit_file", path="/work/solve.py", old_text="q = 19", new_text="q = 23")
    assert edited.status == "success"
    assert edited.output["path"] == "solve.py"
    assert edited.output["replacements"] == 1
    assert "-q = 19" in edited.output["diff"]
    assert "+q = 23" in edited.output["diff"]
    assert (target.stat().st_mode & 0o777) == 0o750
    assert target.read_text(encoding="utf-8") == "p = 17\nq = 23\nprint(p, p)\n"
    assert registry.artifact_store.read_text(edited.output["artifact_id"])["text"] == target.read_text(encoding="utf-8")
    assert not list(registry.work_dir.glob(".alice-edit-*"))

    multi = invoke(
        registry,
        "edit_file",
        path="solve.py",
        edits=[
            {"old_text": "p = 17", "new_text": "p = 29"},
            {"old_text": "p", "new_text": "x", "replace_all": True},
        ],
    )
    assert multi.status == "success"
    assert multi.output["replacements"] == 5
    assert target.read_text(encoding="utf-8") == "x = 29\nq = 23\nxrint(x, x)\n"


def test_edit_file_is_atomic_on_missing_or_ambiguous_targets(registry):
    target = registry.work_dir / "chall.py"
    original = "val = 1\nval = 1\nend = 2\n"
    target.write_text(original, encoding="utf-8")

    ambiguous = invoke(registry, "edit_file", path="chall.py", old_text="val = 1", new_text="val = 3")
    assert ambiguous.status == "error"
    assert ambiguous.error.code == "edit_ambiguous"
    assert target.read_text(encoding="utf-8") == original

    missing = invoke(registry, "edit_file", path="chall.py", old_text="nonexistent", new_text="x")
    assert missing.status == "error"
    assert missing.error.code == "edit_not_found"
    assert target.read_text(encoding="utf-8") == original

    partial_fail = invoke(
        registry,
        "edit_file",
        path="chall.py",
        edits=[
            {"old_text": "end = 2", "new_text": "end = 9"},
            {"old_text": "missing_line", "new_text": "nope"},
        ],
    )
    assert partial_fail.status == "error"
    assert partial_fail.error.code == "edit_not_found"
    assert target.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("arguments", [
    {"path": "a.py"},
    {"path": "a.py", "old_text": "x"},
    {"path": "a.py", "new_text": "y"},
    {"path": "a.py", "old_text": "x", "new_text": "y", "edits": [{"old_text": "x", "new_text": "y"}]},
    {"path": "a.py", "replace_all": True, "edits": [{"old_text": "x", "new_text": "y"}]},
    {"path": "a.py", "edits": []},
])
def test_edit_file_rejects_invalid_argument_combinations(registry, arguments):
    (registry.work_dir / "a.py").write_text("x\n", encoding="utf-8")
    result = invoke(registry, "edit_file", **arguments)
    assert result.status == "error"
    assert result.error.code == "invalid_arguments"


def test_edit_file_blocks_symlinks_and_path_escape(registry, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    (registry.work_dir / "link.txt").symlink_to(outside)

    assert invoke(registry, "edit_file", path="link.txt", old_text="secret", new_text="pwn").status == "error"
    assert invoke(registry, "edit_file", path="../outside.txt", old_text="secret", new_text="pwn").status == "error"
    assert outside.read_text(encoding="utf-8") == "secret\n"
