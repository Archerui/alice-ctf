"""Isolated, resumable solver and verifier workers.

Workers reuse the single-agent graph and execution ledger. Their plans, notebooks,
memories and tools live under their own input/run directories; only typed results
cross the supervisor boundary. Cancellation is cooperative: an in-flight tool is
allowed to finish recording its result before the next node stops.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
import stat
import time
from pathlib import Path
from threading import Event
from typing import Any, Callable, Mapping
from uuid import uuid4

from .artifact_store import ArtifactStore
from .executor import CommandResult
from .files import EXCLUDED_NAMES
from .graph_runtime import GraphRuntime
from .logger import RunLogger
from .loop import AgentLoop
from .memory import atomic_memory_write
from .persistence import RunLock
from .schema import Challenge
from .tool_protocol import ToolCall, ToolError, ToolResult
from .team_protocol import (
    EvidenceRef,
    FinishVerificationAction,
    FinishWorkerAction,
    Subtask,
    TeamArtifactRef,
    VerificationResult,
    WorkerResult,
    parse_verifier_action,
    parse_worker_action,
    verifier_action_schema_hint,
    worker_action_schema_hint,
)
from .team_prompt import (
    build_solver_messages,
    build_verifier_messages,
    build_worker_epoch_messages,
    build_worker_turn_message,
)


_REPORT_PREFIX = "alice-worker-report-v1:\n"
_EVIDENCE_TOOLS = {"run_command", "read_file", "search_files", "list_files", "read_artifact"}


def remote_tool_outcome_uncertain(result: ToolResult) -> bool:
    """A recorded transport failure does not establish a remote operation's end."""
    return result.tool_name == "run_command" and (
        result.status == "timeout" or bool(result.output.get("timed_out"))
        or bool(result.error and result.error.code in {"execution_error", "filesystem_error", "tool_error"})
    )


class WorkerStopped(RuntimeError):
    def __init__(self, status: str, reason: str) -> None:
        self.status = status
        super().__init__(reason)


class _Control:
    def __init__(self, timeout_sec: int, cancel_event: Event | None) -> None:
        self.deadline = time.monotonic() + timeout_sec
        self.cancel_event = cancel_event or Event()

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise WorkerStopped("cancelled", "Worker cancellation requested.")
        if time.monotonic() >= self.deadline:
            raise WorkerStopped("timeout", "Worker time limit reached.")

    def remaining(self) -> int:
        return max(0, math.ceil(self.deadline - time.monotonic()))


class _BoundedExecutor:
    """Bound command execution without changing the stable executor identity."""

    def __init__(self, delegate: Any, control: _Control) -> None:
        self.delegate, self.control = delegate, control

    def persistence_identity(self) -> dict[str, Any]:
        from .persistence import executor_identity

        identity = executor_identity(self.delegate)
        return {"executor_type": identity["type"], **identity.get("configuration", {}),
                **{key: value for key, value in identity.items() if key not in {"type", "configuration"}}}

    def ensure_image(self) -> None:
        if hasattr(self.delegate, "ensure_image"):
            self.delegate.ensure_image()

    def close(self) -> None:
        close = getattr(self.delegate, "close", None)
        if callable(close):
            close()

    def run(self, command, workdir, remote, timeout_sec, max_output_chars):
        remaining = self.control.remaining()
        if self.control.cancel_event.is_set() or remaining <= 0:
            # This is already inside the ledger callback. Return a recorded
            # non-execution result instead of leaving a misleading running row.
            return CommandResult(command, 124, "", "Worker stopped before command dispatch.", 0, timed_out=True)
        return self.delegate.run(
            command, workdir, remote,
            timeout_sec=min(timeout_sec, remaining),
            max_output_chars=max_output_chars,
        )


class _RestrictedTools:
    def __init__(self, delegate, allowed_tools: list[str]) -> None:
        self.delegate = delegate
        self.allowed_tools = frozenset(allowed_tools)
        unknown = self.allowed_tools - {spec.name for spec in delegate.specs()}
        if unknown:
            raise ValueError(f"Unknown worker tool permissions: {', '.join(sorted(unknown))}")

    def specs(self):
        return [spec for spec in self.delegate.specs() if spec.name in self.allowed_tools]

    def is_read_only(self, name: str) -> bool:
        if name not in self.allowed_tools:
            return False
        checker = getattr(self.delegate, "is_read_only", None)
        if callable(checker):
            return bool(checker(name))
        return any(spec.name == name and spec.read_only for spec in self.specs())

    def execute(self, call: ToolCall) -> ToolResult:
        if call.name not in self.allowed_tools:
            return ToolResult(
                call_id=call.call_id, tool_name=call.name, status="error",
                error=ToolError(code="tool_not_allowed", message=f"Tool {call.name} is not allowed for this subtask."),
            )
        return self.delegate.execute(call)


class _RoleLLM:
    def __init__(self, delegate, role: str, control: _Control) -> None:
        self.delegate, self.role, self.control = delegate, role, control
        self.role_error: str | None = None
        self.last_usage: dict[str, int] | None = None
        self.last_reasoning_content: str | None = None

    def complete(self, messages, **kwargs):
        self.control.check()
        self.role_error = None
        self.last_usage = None
        self.last_reasoning_content = None
        response = self.delegate.complete(messages, **kwargs)
        self.last_usage = getattr(self.delegate, "last_usage", None)
        self.last_reasoning_content = getattr(self.delegate, "last_reasoning_content", None)
        self.control.check()
        parser = parse_worker_action if self.role == "solver" else parse_verifier_action
        try:
            action = parser(response)
        except (ValueError, TypeError) as exc:
            # The existing graph's bounded JSON repair path will handle this.
            # Its legacy parser can salvage nested actions and ignores extra
            # fields, so decide() must also enforce this stricter role parser.
            self.role_error = str(exc)
            return response
        if isinstance(action, (FinishWorkerAction, FinishVerificationAction)):
            return json.dumps({
                "action": "finish", "status": "done",
                "rationale": _REPORT_PREFIX + action.model_dump_json(),
            }, ensure_ascii=False)
        return action.model_dump_json()


class _RolePrompt:
    def __init__(self, loop, subtask, role, worker_results):
        self.loop, self.subtask, self.role = loop, subtask, role
        self.worker_results = worker_results

    def build_epoch_messages(self, **kwargs):
        return build_worker_epoch_messages(
            role=self.role,
            challenge=kwargs["challenge"],
            subtask=self.subtask,
            initial_observation=kwargs["initial_observation"],
            remaining_steps=kwargs["remaining_steps"],
            tool_specs=kwargs.get("tool_specs"),
            language=kwargs.get("language", "en"),
            file_tree=kwargs.get("file_tree", ""),
            structured_context=kwargs.get("structured_context"),
            skill_catalog=kwargs.get("skill_catalog"),
            run_id=self.loop.state.run_id,
            worker_results=self.worker_results if self.role == "verifier" else None,
            compacted_summary=kwargs.get("compacted_summary"),
        )

    def build_turn_message(self, **kwargs):
        return build_worker_turn_message(
            observation=kwargs["observation"],
            step=kwargs["step"],
            remaining_steps=kwargs["remaining_steps"],
            workspace_changes=kwargs.get("workspace_changes", ""),
        )

    def build_messages(self, **kwargs):
        common = {
            "challenge": kwargs["challenge"], "subtask": self.subtask,
            "history": kwargs["history"], "last_observation": kwargs["last_observation"],
            "remaining_steps": kwargs["remaining_steps"], "tool_specs": kwargs["tool_specs"],
            "language": kwargs["language"], "file_tree": kwargs["file_tree"],
            "initial_file_tree": kwargs.get("initial_file_tree"),
            "structured_context": kwargs.get("structured_context"),
            "skill_catalog": kwargs.get("skill_catalog"), "run_id": self.loop.state.run_id,
        }
        if self.role == "verifier":
            return build_verifier_messages(**common, worker_results=self.worker_results)
        return build_solver_messages(**common)


class _WorkerGraphRuntime(GraphRuntime):
    def decide(self) -> None:
        super().decide()
        state = self.loop.state
        action = state.pending_action or {}
        if self.loop.llm.role_error is not None or action.get("action") in {"set_plan", "submit_flag"} or (
            action.get("action") == "finish" and
            not str(action.get("rationale", "")).startswith(_REPORT_PREFIX)
        ):
            state.finish_status = "error"
            state.finish_reason = "Worker returned an action outside its role protocol."
            state.next_node = "finalize"
        elif action.get("action") == "run_command" and "run_command" not in self.loop.tools.allowed_tools:
            # The native command action performs executor preflight before the
            # registry checks permission. Route a forbidden command through the
            # generic tool action so even sandbox builds cannot bypass denial.
            state.pending_action = {
                "action": "call_tool", "tool": "run_command",
                "arguments": {"command": action["command"]},
                "rationale": action.get("rationale", ""),
            }

    def verify(self) -> None:
        # FlagCandidateStore has heuristic auto-acceptance as well as the model
        # validator. Neither may end a worker or bypass its typed hand-off.
        self.loop.state.next_node = "context"

    def observe(self) -> None:
        super().observe()
        state = self.loop.state
        observed_results = list(state.last_tool_results)
        if state.last_tool_result is not None and state.last_tool_result not in observed_results:
            observed_results.append(state.last_tool_result)
        if (
            self.loop.worker_remote_access == "exclusive"
            and any(remote_tool_outcome_uncertain(res) for res in observed_results)
        ):
            # The tool result is durably recorded, but its remote process or
            # side effects may still be in progress. Do not let this child
            # dispatch another command before the supervisor sees the block.
            state.finish_status = "recovery_blocked"
            state.finish_reason = "Remote command outcome is unknown after timeout or executor failure; further remote access is blocked."
            state.next_node = "finalize"

    def _node(self, name):
        execute = super()._node(name)

        def controlled(data):
            self.loop.worker_control.check()
            return execute(data)

        return controlled


class _WorkerLoop(AgentLoop):
    """Worker conclusions are reports, never single-agent flag acceptance."""

    worker_control: _Control
    worker_remote_access: str

    def run(self):
        return _WorkerGraphRuntime(self).run()

    def _try_validate_candidates(self, **_kwargs):
        return None

    def _try_resolve_candidates(self, **_kwargs):
        return None

    def _repair_action(self, response, error, schema_hint=None):
        hint = verifier_action_schema_hint() if self.llm.role == "verifier" else worker_action_schema_hint()
        return super()._repair_action(response, error, schema_hint=hint)

    def _action_language_error(self, action):
        if str(getattr(action, "rationale", "")).startswith(_REPORT_PREFIX):
            # Evidence quotes retain their original language inside the report.
            return None
        return super()._action_language_error(action)

    def _repair_language_if_needed(self, response, action, **_kwargs):
        # A report's English JSON keys and artifact identifiers are protocol,
        # not prose that should trigger the single-agent language rewrite.
        return action


class WorkerRunner:
    """Run bounded child graphs; the supervisor owns scheduling and resource locks.

    ``llm_factory(role, task_id)`` returns a separate client for every worker.
    ``executor_factory(remote_access)`` must disable networking for ``none``.
    Artifact sources are registered by the host, never accepted from model paths.
    """

    def __init__(
        self, *, parent_run_dir: Path, challenge: Challenge,
        llm_factory: Callable[[str, str], Any], executor_factory: Callable[[str], Any],
        source_dir: Path | None = None, challenge_dir: Path | None = None,
        language: str = "en", on_event: Callable | None = None,
        artifact_sources: Mapping[str, Path] | None = None,
    ) -> None:
        self.parent_run_dir = Path(parent_run_dir).resolve()
        self.source_dir = Path(source_dir or challenge_dir or parent_run_dir / "work").resolve()
        self.challenge = challenge.model_copy(deep=True)
        self.llm_factory, self.executor_factory = llm_factory, executor_factory
        self.language, self.on_event = language, on_event
        self.artifact_sources = {key: Path(value).resolve() for key, value in (artifact_sources or {}).items()}

    def register_artifact_source(self, run_id: str, run_dir: Path) -> None:
        resolved = Path(run_dir).resolve()
        previous = self.artifact_sources.get(run_id)
        if previous is not None and previous != resolved:
            raise ValueError("A worker run ID cannot refer to multiple directories")
        self.artifact_sources[run_id] = resolved

    def task_run_dir(self, task_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", task_id):
            raise ValueError("Unsafe worker task ID")
        return self.parent_run_dir / "agents" / task_id / "run"

    def run_solver(self, subtask: Subtask, cancel_event: Event | None = None) -> WorkerResult:
        return self._run(subtask, "solver", [], cancel_event)

    def run_verifier(self, subtask: Subtask, worker_results: list[WorkerResult], cancel_event: Event | None = None) -> VerificationResult:
        return self._run(subtask, "verifier", worker_results, cancel_event)

    def _run(self, subtask, role, worker_results, cancel_event):
        subtask = Subtask.model_validate(subtask)
        run_dir = self.task_run_dir(subtask.id)
        task_dir = run_dir.parent
        if task_dir.is_symlink() or task_dir.parent.is_symlink() or run_dir.is_symlink():
            raise ValueError("Worker directories cannot use symlinks")
        task_dir.mkdir(parents=True, exist_ok=True)
        control = _Control(subtask.timeout_sec, cancel_event)
        with RunLock(task_dir):
            self._prepare_input(task_dir, role, subtask, worker_results)
            challenge = self.challenge.model_copy(deep=True)
            challenge.limits.max_steps = subtask.max_steps
            challenge.limits.command_timeout_sec = min(challenge.limits.command_timeout_sec, subtask.timeout_sec)
            executor = self.executor_factory(subtask.remote_access)
            if subtask.remote_access == "none":
                # Enforce the built-in executor's local-only contract even if a
                # custom host factory accidentally retains the default network.
                from .executor import DockerExecutor
                if isinstance(executor, DockerExecutor):
                    executor.network_mode = "none"
            loop = _WorkerLoop(
                challenge=challenge, challenge_dir=task_dir / "input",
                llm=_RoleLLM(self.llm_factory(role, subtask.id), role, control),
                executor=_BoundedExecutor(executor, control), logger=RunLogger(run_dir),
                planning_steps=0, language=self.language, resume=_has_checkpoint(run_dir),
                on_event=lambda event, payload: self._event(event, role, subtask.id, payload),
            )
            loop.worker_control = control
            loop.worker_remote_access = subtask.remote_access
            loop.tools = _RestrictedTools(loop.tools, subtask.allowed_tools)
            loop.prompt_builder = _RolePrompt(loop, subtask, role, worker_results)
            outcome, failure = "completed", None
            try:
                result = loop.run()
                if result.status == "recovery_blocked":
                    outcome, failure = "blocked", result.reason
                elif result.status != "done":
                    outcome, failure = "failed", result.reason
            except WorkerStopped as exc:
                outcome, failure = exc.status, str(exc)
            except Exception as exc:
                outcome, failure = "failed", f"{type(exc).__name__}: {exc}"
            finally:
                close = getattr(executor, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            # Only the graph checkpoint may certify evidence. state.json can be
            # ahead of the checkpoint after a failed node and is not read here.
            state = _committed_state(loop)
            self.register_artifact_source(state.run_id, run_dir)
            report = self._result(role, subtask, state, run_dir, outcome, failure)
            atomic_memory_write(task_dir / "result.json", report.model_dump(mode="json"))
            return report

    def _event(self, event, role, task_id, payload):
        if self.on_event:
            self.on_event(event, {**payload, "role": role, "task_id": task_id})

    def _prepare_input(self, task_dir, role, subtask, worker_results):
        binding = {
            "schema_version": 1, "role": role, "subtask": subtask.model_dump(mode="json"),
            "challenge": {**self.challenge.model_dump(mode="json"), "flag_regex": self.challenge.flag_regex},
            "worker_results": [item.model_dump(mode="json") if hasattr(item, "model_dump") else item for item in worker_results],
            "source_dir": str(self.source_dir), "language": self.language,
        }
        binding_path = task_dir / "task.json"
        if binding_path.is_symlink():
            raise ValueError("Worker task metadata cannot use symlinks")
        if binding_path.exists():
            if json.loads(binding_path.read_text(encoding="utf-8")) != binding:
                raise ValueError("Worker task identity or inputs changed; use a new task ID")
        else:
            atomic_memory_write(binding_path, binding)
        destination = task_dir / "input"
        if destination.exists():
            if destination.is_symlink() or not destination.is_dir():
                raise ValueError("Worker inputs must be a real directory")
            return
        temporary = task_dir / (".input-" + uuid4().hex)
        try:
            _copy_regular_tree(self.source_dir, temporary)
            for ref in subtask.input_artifacts:
                source = self.artifact_sources.get(ref.run_id)
                if source is None:
                    raise ValueError(f"Unknown artifact source run: {ref.run_id}")
                store = ArtifactStore(source)
                if store.get(ref.artifact.artifact_id) != ref.artifact:
                    raise ValueError("Handoff artifact metadata does not match its source")
                content = store.read_text(ref.artifact.artifact_id, limit=ref.artifact.size_bytes + 1)["text"]
                relative = Path("handoff") / ref.task_id / f"{ref.artifact.artifact_id}.txt"
                if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", ref.task_id):
                    raise ValueError("Unsafe artifact source task ID")
                output = temporary / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(content, encoding="utf-8")
            temporary.replace(destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def _result(self, role, subtask, state, run_dir, outcome, failure):
        report = None
        if state.phase == "finished" and (state.stop_reason or "").startswith(_REPORT_PREFIX):
            raw = state.stop_reason.removeprefix(_REPORT_PREFIX)
            try:
                report = (FinishWorkerAction if role == "solver" else FinishVerificationAction).model_validate_json(raw)
            except ValueError:
                failure = "Saved worker report is invalid."
        ledger = _completed_calls(run_dir, state)
        artifacts = [TeamArtifactRef(run_id=state.run_id, task_id=subtask.id, artifact=artifact) for artifact in state.artifacts.values()]
        if role == "solver":
            return _solver_result(subtask, state, report, ledger, artifacts, outcome, failure)
        return _verifier_result(subtask, state, report, ledger, outcome, failure)


def _copy_regular_tree(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True)
    for path in source.iterdir():
        if path.name in EXCLUDED_NAMES or path.is_symlink():
            continue
        mode = path.stat(follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode):
            _copy_regular_tree(path, destination / path.name)
        elif stat.S_ISREG(mode):
            shutil.copy2(path, destination / path.name)


def _has_checkpoint(run_dir: Path) -> bool:
    path = run_dir / "checkpoints.sqlite"
    if not path.exists():
        return False
    with sqlite3.connect(path) as connection:
        try:
            return bool(connection.execute("SELECT 1 FROM checkpoints LIMIT 1").fetchone())
        except sqlite3.OperationalError:
            return False


def _committed_state(loop):
    from langgraph.checkpoint.sqlite import SqliteSaver
    from .state import RunState

    with SqliteSaver.from_conn_string(str(loop.logger.run_dir / "checkpoints.sqlite")) as saver:
        runtime = _WorkerGraphRuntime(loop)
        snapshot = runtime.build(saver).get_state(runtime.config)
        if snapshot.values and "run" in snapshot.values:
            return RunState.model_validate(snapshot.values["run"])
    return RunState(run_id=loop.state.run_id, workspace_id=loop.state.workspace_id, challenge=loop.challenge.as_prompt_dict())


def validate_saved_result(run_dir: Path, report: WorkerResult | VerificationResult) -> None:
    """Revalidate a parent hand-off without running its child or calling a model.

    Parent checkpoints contain convenient copies, not new proof. Rebuild the
    report from the child's committed report, ledger and immutable artifacts so
    stale or edited parent evidence cannot certify success after a restart.
    """
    from langgraph.checkpoint.sqlite import SqliteSaver
    from .persistence import RunManifest, validate_artifacts
    from .state import RunState

    run_dir = Path(run_dir).absolute()
    if any(path.is_symlink() for path in (run_dir, *run_dir.parents)):
        raise ValueError("Worker result directories cannot use symlinks")
    binding_path = run_dir.parent / "task.json"
    checkpoint_path = run_dir / "checkpoints.sqlite"
    if binding_path.is_symlink() or checkpoint_path.is_symlink():
        raise ValueError("Worker result metadata cannot use symlinks")
    if not checkpoint_path.is_file():
        raise ValueError("Worker result has no durable checkpoint")
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    subtask = Subtask.model_validate(binding["subtask"])
    role = "solver" if isinstance(report, WorkerResult) else "verifier"
    if binding["role"] != role or subtask.id != report.task_id:
        raise ValueError("Worker result does not match its task identity")
    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        checkpoint = saver.get({"configurable": {"thread_id": run_dir.name}})
    if not checkpoint or "run" not in checkpoint.get("channel_values", {}):
        raise ValueError("Worker result has no committed run state")
    state = RunState.model_validate(checkpoint["channel_values"]["run"])
    if state.run_id != report.run_id or state.workspace_id != f"{state.run_id}:work":
        raise ValueError("Worker result does not match its committed run identity")
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("Worker run manifest cannot use symlinks")
    if manifest_path.exists():
        if RunManifest.load(run_dir).run_id != state.run_id:
            raise ValueError("Worker result does not match its run manifest")
    elif state.next_node != "initialize":
        raise ValueError("Worker result is missing its run manifest")
    validate_artifacts(run_dir, state.artifacts.values())
    stored = None
    if state.phase == "finished" and (state.stop_reason or "").startswith(_REPORT_PREFIX):
        raw = state.stop_reason.removeprefix(_REPORT_PREFIX)
        stored = (FinishWorkerAction if role == "solver" else FinishVerificationAction).model_validate_json(raw)
    if report.status == "completed" and (stored is None or state.status != "done"):
        raise ValueError("Worker completion was not committed")
    calls = _completed_calls(run_dir, state)
    if role == "solver":
        artifacts = [TeamArtifactRef(run_id=state.run_id, task_id=subtask.id, artifact=artifact) for artifact in state.artifacts.values()]
        rebuilt = _solver_result(subtask, state, stored, calls, artifacts, report.status, report.failure_reason)
    else:
        rebuilt = _verifier_result(subtask, state, stored, calls, report.status, report.summary if stored is None else None)
    if rebuilt != report:
        raise ValueError("Saved worker result differs from its committed report or evidence")


class _ValidatedCalls(dict):
    def __init__(self):
        super().__init__()
        self.artifact_texts: dict[tuple[str, str], str] = {}


def _completed_calls(run_dir, state):
    known = {item.call_id: item for item in state.tool_history}
    calls = _ValidatedCalls()
    path = run_dir / "executions.sqlite"
    if not path.exists():
        return calls
    with sqlite3.connect(path) as connection:
        for call_json, result_json in connection.execute("SELECT call_json,result_json FROM tool_executions WHERE status='completed'"):
            call, result = ToolCall.model_validate_json(call_json), ToolResult.model_validate_json(result_json)
            if call.call_id not in known or call.run_id != state.run_id or call.workspace_id != state.workspace_id:
                continue
            record = known[call.call_id]
            if (result.call_id != call.call_id or result.tool_name != call.name
                    or record.name != call.name or result.status != record.status
                    or record.artifact_ids != [ref.artifact_id for ref in result.artifacts]):
                continue
            try:
                store = ArtifactStore(run_dir)
                for ref in result.artifacts:
                    if state.artifacts.get(ref.artifact_id) != ref or store.get(ref.artifact_id) != ref:
                        raise ValueError("Evidence artifact identity changed")
                    calls.artifact_texts[(call.call_id, ref.artifact_id)] = store.read_text(
                        ref.artifact_id, limit=ref.size_bytes + 1,
                    )["text"]
            except (ValueError, KeyError, OSError):
                continue
            calls[call.call_id] = (call, result)
    return calls


def _valid_evidence(ref: EvidenceRef, state, calls):
    if ref.run_id != state.run_id or ref.call_id not in calls:
        return False
    call, result = calls[ref.call_id]
    if result.status != "success" or call.name not in _EVIDENCE_TOOLS:
        return False
    if ref.artifact_id and ref.artifact_id not in {item.artifact_id for item in result.artifacts}:
        return False
    source_text = (
        calls.artifact_texts.get((ref.call_id, ref.artifact_id), "")
        if ref.artifact_id else _result_text(result)
    )
    if ref.quote and ref.quote not in source_text:
        return False
    return True


def _result_text(result):
    return "\n".join(str(value) for value in result.output.values())


def _solver_result(subtask, state, report, calls, artifacts, outcome, failure):
    evidence, findings, flags = [], [], []
    if report is not None:
        evidence = [ref for ref in report.evidence if _valid_evidence(ref, state, calls)]
        for finding in report.findings:
            valid = [ref for ref in finding.evidence if _valid_evidence(ref, state, calls)]
            findings.append(finding.model_copy(update={"evidence": valid}))
        flags = list(dict.fromkeys(report.candidate_flags))
        if outcome == "completed":
            outcome = report.status
            failure = report.failure_reason
    elif outcome == "completed":
        outcome, failure = "failed", "Worker ended without a structured report."
    return WorkerResult(
        task_id=subtask.id, run_id=state.run_id, status=outcome,
        summary=report.summary if report else failure or "Worker did not finish.",
        findings=findings, evidence=evidence, artifacts=artifacts,
        candidate_flags=flags, failure_reason=failure,
    )


def _independent_check(call, result):
    if call.name != "run_command" or result.status != "success":
        return False
    if result.output.get("exit_code") != 0 or result.output.get("timed_out"):
        return False
    command = call.arguments.get("command", "")
    # Merely echoing a supplied answer, printing a constant, or displaying
    # transferred logs does not reproduce a solution. This structural filter is
    # deliberately conservative; it is not a proof of arbitrary shell semantics.
    if re.search(r"(?:^|[;&|\n])\s*(?:echo|printf)\b", command):
        return False
    if re.search(r"\b(?:cat|head|tail|less|more)\b", command) and "handoff/" in command:
        return False
    if re.search(r"\bpython\w*\s+-c\s+['\"]\s*print\s*\(", command):
        return False
    return True


def _verifier_result(subtask, state, report, calls, outcome, failure):
    evidence, checks, flags = [], [], []
    verdict = "uncertain"
    summary = failure or "Verifier ended without a structured report."
    if report is None and outcome == "completed":
        outcome = "failed"
    if report is not None:
        summary = report.summary
        evidence = [ref for ref in report.evidence if _valid_evidence(ref, state, calls)]
        for check in report.checks:
            valid = [ref for ref in check.evidence if _valid_evidence(ref, state, calls) and ref.call_id == check.call_id]
            pair = calls.get(check.call_id)
            independent = bool(pair and _independent_check(*pair) and valid)
            checks.append(check.model_copy(update={"evidence": valid, "result": check.result if independent else "uncertain"}))
        independent_checks = [check for check in checks if check.result == report.verdict and report.verdict != "uncertain"]
        if outcome == "completed" and independent_checks:
            verdict = report.verdict
            supporting = {check.call_id for check in independent_checks}
            observed = "\n".join(
                str(calls[call_id][1].output.get("stdout", "")) + "\n" +
                str(calls[call_id][1].output.get("stderr", ""))
                for call_id in supporting
            )
            observed += "\n" + "\n".join(
                calls.artifact_texts.get((call_id, artifact.artifact_id), "")
                for call_id in supporting for artifact in calls[call_id][1].artifacts
                if artifact.kind in {"stdout", "stderr"}
            )
            flags = [flag for flag in report.candidate_flags if flag in observed] if verdict == "supported" else []
            if report.candidate_flags and verdict == "supported" and len(flags) != len(report.candidate_flags):
                verdict, flags = "uncertain", []
        if verdict != report.verdict:
            summary += " [Host validation: independent tool evidence was insufficient; verdict is uncertain.]"
    return VerificationResult(
        task_id=subtask.id, run_id=state.run_id, status=outcome, verdict=verdict,
        summary=summary[:24000], checks=checks, evidence=evidence, candidate_flags=flags,
    )
