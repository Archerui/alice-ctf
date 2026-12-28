import json
import multiprocessing
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from alice_ctf.executor import DockerExecutor
from alice_ctf.artifact_store import ArtifactStore
from alice_ctf.persistence import (
    EnvironmentMismatchError,
    ExecutionLedger,
    RunLock,
    RunLockedError,
    RunManifest,
    ToolCallConflictError,
    UncertainToolExecution,
    validate_artifacts,
)
from alice_ctf.schema import Challenge, load_challenge
from alice_ctf.tool_protocol import ToolCall, ToolError, ToolResult


class FakeExecutor:
    pass


class ImageExecutor:
    def __init__(self, image_id=None):
        self.image_id = image_id
        self.recipe = "recipe-1"

    def persistence_identity(self):
        return {
            "image_id": self.image_id,
            "image_context_hash": self.recipe if self.image_id else None,
            "sandbox_context_hash": self.recipe,
            "image_name": "sandbox:test",
        }


def call(**updates):
    return ToolCall(
        **{
            "call_id": "stable-call", "run_id": "run-1", "workspace_id": "run-1:work",
            "name": "run_command", "arguments": {"command": "true"}, **updates,
        }
    )


def result(request, **updates):
    return ToolResult(
        **{"call_id": request.call_id, "tool_name": request.name, "status": "success", **updates}
    )


def test_completed_result_replayed_across_reopen_without_dispatch(tmp_path):
    request = call()
    dispatched = []

    def execute():
        dispatched.append("side effect")
        return result(request, output={"text": "preserved output"})

    first = ExecutionLedger(tmp_path).execute(request, execute)
    second = ExecutionLedger(tmp_path).execute(request, execute)
    assert first == second
    assert dispatched == ["side effect"]
    assert ExecutionLedger(tmp_path).status(request.call_id) == "completed"


def test_prepared_request_can_be_executed_once(tmp_path):
    request = call()
    ledger = ExecutionLedger(tmp_path)
    ledger.prepare(request)
    assert ledger.status(request.call_id) == "prepared"
    ledger.execute(request, lambda: result(request))
    assert ledger.status(request.call_id) == "completed"


@pytest.mark.parametrize("change", ["content", "missing", "metadata"])
def test_completed_ledger_does_not_reuse_corrupted_or_missing_artifact(tmp_path, change):
    request = call()
    ref = ArtifactStore(tmp_path).put_text("original", source_call_id=request.call_id, kind="stdout")
    expected = result(request, artifacts=[ref])
    ledger = ExecutionLedger(tmp_path)
    ledger.execute(request, lambda: expected)
    validate_artifacts(tmp_path, [ref])
    if change == "content":
        (tmp_path / ref.path).write_text("modified", encoding="utf-8")
    elif change == "missing":
        (tmp_path / ref.path).unlink()
    else:
        manifest_path = tmp_path / "artifacts" / "manifest.json"
        payload = json.loads(manifest_path.read_text())
        payload["artifacts"][0]["source_call_id"] = "different-call"
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EnvironmentMismatchError, match="artifact evidence"):
        ledger.execute(request, lambda: pytest.fail("Never repeat completed side effect"))
    assert ledger.status(request.call_id) == "completed"


@pytest.mark.parametrize("exception", [KeyboardInterrupt, SystemExit, RuntimeError])
def test_interrupted_dispatch_stays_unknown_and_never_retries(tmp_path, exception):
    request = call()

    def interrupted():
        raise exception("injected crash")

    with pytest.raises(exception):
        ExecutionLedger(tmp_path).execute(request, interrupted)
    ledger = ExecutionLedger(tmp_path)
    assert ledger.status(request.call_id) == "running"
    with pytest.raises(UncertainToolExecution) as raised:
        ledger.execute(request, lambda: pytest.fail("Must never redispatch"))
    assert raised.value.call_id == request.call_id


@pytest.mark.parametrize("changed", [
    {"arguments": {"command": "false"}}, {"name": "read_file"},
    {"run_id": "another-run"}, {"workspace_id": "other:work"},
])
def test_stable_id_rejects_different_request(tmp_path, changed):
    request = call()
    ledger = ExecutionLedger(tmp_path)
    ledger.execute(request, lambda: result(request))
    with pytest.raises(ToolCallConflictError):
        ledger.execute(call(**changed), lambda: pytest.fail("Conflict must not dispatch"))


def test_argument_dictionary_order_does_not_change_identity(tmp_path):
    request = call(arguments={"path": "x", "offset": 2})
    ledger = ExecutionLedger(tmp_path)
    ledger.prepare(request)
    reordered = call(arguments={"offset": 2, "path": "x"})
    assert ledger.execute(reordered, lambda: result(reordered)).status == "success"


@pytest.mark.parametrize("status", ["error", "timeout"])
def test_failed_tool_result_is_completed_and_not_automatically_retried(tmp_path, status):
    request = call()
    expected = result(request, status=status, error=ToolError(code="failed", message="reason"))
    ledger = ExecutionLedger(tmp_path)
    ledger.execute(request, lambda: expected)
    assert ledger.execute(request, lambda: pytest.fail("Do not repeat")) == expected


def test_mismatched_result_leaves_execution_uncertain(tmp_path):
    request = call()
    ledger = ExecutionLedger(tmp_path)
    with pytest.raises(ToolCallConflictError):
        ledger.execute(request, lambda: result(call(call_id="wrong-call")))
    assert ledger.status(request.call_id) == "running"


def _try_lock_in_process(run_dir, queue):
    try:
        with RunLock(Path(run_dir)):
            queue.put("acquired")
    except RunLockedError:
        queue.put("locked")


def test_run_lock_excludes_other_process_and_releases(tmp_path):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    with RunLock(tmp_path):
        process = context.Process(target=_try_lock_in_process, args=(str(tmp_path), queue))
        process.start()
        try:
            assert queue.get(timeout=10) == "locked"
        finally:
            process.join(timeout=10)
        assert process.exitcode == 0
    with RunLock(tmp_path):
        pass


def test_run_lock_releases_when_exception_escapes(tmp_path):
    with pytest.raises(RuntimeError):
        with RunLock(tmp_path):
            raise RuntimeError("failure")
    with RunLock(tmp_path):
        with pytest.raises(RunLockedError):
            with RunLock(tmp_path):
                pytest.fail("Concurrent run acquired lock")


def create_manifest(tmp_path, executor=None, with_schema=True, **overrides):
    challenge_dir = tmp_path / "challenge"
    challenge_dir.mkdir(exist_ok=True)
    run_dir = challenge_dir / ".alice" / "runs" / "example"
    work_dir = run_dir / "work"
    work_dir.mkdir(parents=True)
    if with_schema:
        (challenge_dir / "challenge.yml").write_text(
            'name: test\nflag_regex: "flag\\\\{[^}]+\\\\}"\nremote: "nc challenge.test 1234"\n',
            encoding="utf-8",
        )
    (challenge_dir / "attachment.txt").write_text("original challenge input", encoding="utf-8")
    (challenge_dir / "alice-notes.md").write_text("mutable notes", encoding="utf-8")
    (challenge_dir / "writeup.md").write_text("mutable writeup", encoding="utf-8")
    challenge = load_challenge(challenge_dir)
    arguments = {
        "run_dir": run_dir, "run_id": "run-1", "challenge": challenge,
        "challenge_dir": challenge_dir, "work_dir": work_dir,
        "executor": executor or FakeExecutor(), "language": "zh", "planning_steps": 3,
    }
    arguments.update(overrides)
    return RunManifest.create(**arguments)


def test_manifest_round_trip_includes_regex_and_preserves_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "do-not-persist-this-secret")
    manifest = create_manifest(tmp_path)
    restored = RunManifest.load(Path(manifest.run_dir))
    assert restored == manifest
    assert restored.challenge["flag_regex"] == r"flag\{[^}]+\}"
    work_file = Path(manifest.work_dir) / "progress.py"
    work_file.write_text("progress", encoding="utf-8")
    restored.validate(executor=FakeExecutor())
    assert work_file.read_text() == "progress"
    assert "do-not-persist-this-secret" not in (Path(manifest.run_dir) / "manifest.json").read_text()


def test_manifest_accepts_generated_outputs_and_does_not_import_new_attachments(tmp_path):
    manifest = create_manifest(tmp_path)
    challenge_dir = Path(manifest.challenge_dir)
    (challenge_dir / "alice-notes.md").write_text("new notes", encoding="utf-8")
    (challenge_dir / "writeup.md").write_text("new writeup", encoding="utf-8")
    (challenge_dir / "new-file.txt").write_text("new input", encoding="utf-8")
    manifest.validate(executor=FakeExecutor())
    assert not (Path(manifest.work_dir) / "new-file.txt").exists()


@pytest.mark.parametrize("change", ["edit", "delete", "symlink"])
def test_manifest_rejects_original_attachment_changes(tmp_path, change):
    manifest = create_manifest(tmp_path)
    attachment = Path(manifest.challenge_dir) / "attachment.txt"
    if change == "edit":
        attachment.write_text("different input", encoding="utf-8")
    else:
        attachment.unlink()
        if change == "symlink":
            target = tmp_path / "replacement"
            target.write_text("original challenge input", encoding="utf-8")
            attachment.symlink_to(target)
    with pytest.raises(EnvironmentMismatchError, match="attachment"):
        manifest.validate(executor=FakeExecutor())


def test_manifest_rejects_source_remote_change_even_when_using_saved_effective_config(tmp_path):
    manifest = create_manifest(tmp_path)
    schema = Path(manifest.source_schema_path)
    schema.write_text(schema.read_text().replace("1234", "5678"), encoding="utf-8")
    with pytest.raises(EnvironmentMismatchError, match="Source challenge configuration"):
        manifest.validate(executor=FakeExecutor(), challenge=Challenge.model_validate(manifest.challenge))


def test_manifest_stores_effective_cli_overrides_without_false_drift(tmp_path):
    effective = Challenge(name="override", limits={"max_steps": 7}, flag_regex=r"custom\{.*\}")
    manifest = create_manifest(tmp_path, challenge=effective)
    assert manifest.source_challenge["name"] == "test"
    assert manifest.challenge["name"] == "override"
    manifest.validate(executor=FakeExecutor(), challenge=effective)
    changed = effective.model_copy(deep=True)
    changed.limits.max_steps = 8
    with pytest.raises(EnvironmentMismatchError, match="Effective"):
        manifest.validate(executor=FakeExecutor(), challenge=changed)


def test_missing_schema_is_supported_for_programmatic_challenges(tmp_path):
    manifest = create_manifest(tmp_path, with_schema=False, challenge=Challenge(name="programmatic"))
    assert manifest.source_challenge is None
    manifest.validate(executor=FakeExecutor())


def test_custom_schema_is_captured_and_checked(tmp_path):
    custom = tmp_path / "custom.yml"
    custom.write_text("name: external-schema\n", encoding="utf-8")
    manifest = create_manifest(tmp_path, source_schema_path=custom)
    assert manifest.source_challenge["name"] == "external-schema"
    custom.write_text("name: changed-schema\n", encoding="utf-8")
    with pytest.raises(EnvironmentMismatchError, match="Source challenge configuration"):
        manifest.validate(executor=FakeExecutor())


@pytest.mark.parametrize("change", ["missing", "symlink", "different"])
def test_workspace_must_still_exist_at_original_path(tmp_path, change):
    manifest = create_manifest(tmp_path)
    work = Path(manifest.work_dir)
    supplied = work
    if change in {"missing", "symlink"}:
        work.rmdir()
    if change in {"symlink", "different"}:
        replacement = tmp_path / "other-work"
        replacement.mkdir()
        if change == "symlink":
            work.symlink_to(replacement, target_is_directory=True)
        else:
            supplied = replacement
    with pytest.raises(EnvironmentMismatchError, match="Workspace"):
        manifest.validate(executor=FakeExecutor(), work_dir=supplied)


def test_moved_run_is_rejected(tmp_path):
    manifest = create_manifest(tmp_path)
    destination = tmp_path / "moved-run"
    shutil.move(manifest.run_dir, destination)
    with pytest.raises(EnvironmentMismatchError, match="moved"):
        RunManifest.load(destination)


def test_unbound_image_can_be_built_then_identity_freezes(tmp_path):
    executor = ImageExecutor("old-image")
    manifest = create_manifest(tmp_path, executor=executor)
    executor.image_id = "built-image"
    manifest.validate(executor=executor)
    manifest.bind_executor(executor)
    assert RunManifest.load(Path(manifest.run_dir)).executor_bound is True
    manifest.validate(executor=executor)
    executor.image_id = "different-image"
    with pytest.raises(EnvironmentMismatchError, match="Executor image"):
        manifest.validate(executor=executor)
    with pytest.raises(EnvironmentMismatchError, match="identity"):
        manifest.bind_executor(executor)


def test_recipe_change_is_rejected_before_first_command(tmp_path):
    executor = ImageExecutor()
    manifest = create_manifest(tmp_path, executor=executor)
    executor.recipe = "changed-recipe"
    with pytest.raises(EnvironmentMismatchError):
        manifest.validate(executor=executor)
    with pytest.raises(EnvironmentMismatchError):
        manifest.bind_executor(executor)


def test_unresolved_image_cannot_be_bound_for_dispatch(tmp_path):
    executor = ImageExecutor()
    manifest = create_manifest(tmp_path, executor=executor)
    with pytest.raises(EnvironmentMismatchError, match="unresolved"):
        manifest.bind_executor(executor)


def test_model_provider_configuration_drift_detected_without_saving_api_keys(tmp_path, monkeypatch):
    from alice_ctf import model_interface

    manifest = create_manifest(tmp_path)
    provider = manifest.challenge["model"]["name"]
    changed = {**model_interface.MODEL_PROVIDERS[provider], "api_model": "changed-model"}
    monkeypatch.setitem(model_interface.MODEL_PROVIDERS, provider, changed)
    with pytest.raises(EnvironmentMismatchError, match="model provider"):
        manifest.validate(executor=FakeExecutor())


def test_provider_url_is_only_stored_as_hash(tmp_path, monkeypatch):
    monkeypatch.setattr("alice_ctf.persistence.get_base_url", lambda _: "https://user:secret@example.test/api")
    manifest = create_manifest(tmp_path)
    serialized = (Path(manifest.run_dir) / "manifest.json").read_text()
    assert "secret" not in serialized
    assert "example.test/api" not in serialized
    assert len(manifest.model_identity["base_url_sha256"]) == 64


def test_docker_identity_never_builds_and_supports_missing_docker(monkeypatch):
    monkeypatch.setattr("alice_ctf.executor.shutil.which", lambda _: None)
    monkeypatch.setattr("alice_ctf.executor.subprocess.run", lambda *_args, **_kwargs: pytest.fail("No Docker"))
    identity = DockerExecutor().persistence_identity()
    assert identity["image_id"] is None
    assert len(identity["sandbox_context_hash"]) == 64


def test_docker_identity_captures_image_and_recipe_without_running_container(monkeypatch):
    commands = []

    def inspect(command, **_kwargs):
        commands.append(command)
        assert command[:3] == ["docker", "image", "inspect"]
        return SimpleNamespace(returncode=0, stdout="sha256:image\n" if command[4] == "{{.Id}}" else "recipe\n")

    monkeypatch.setattr("alice_ctf.executor.shutil.which", lambda _: "/mock/docker")
    monkeypatch.setattr("alice_ctf.executor.subprocess.run", inspect)
    identity = DockerExecutor().persistence_identity()
    assert identity["image_id"] == "sha256:image"
    assert identity["image_context_hash"] == "recipe"
    assert len(commands) == 2
