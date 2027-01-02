"""Checkpointed supervisor orchestration over isolated, resumable child graphs.

The parent commits task identities before dispatch. Each child owns its own
checkpoint and tool ledger, so replaying a batch reuses completed work. Only
structured reports cross the boundary; model conversations remain private.
"""

from __future__ import annotations

import copy
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from typing import Any, Callable

from .executor import DockerExecutor
from .files import render_file_tree
from .graph_runtime import GraphRuntime
from .llm import StaticLLMClient, create_llm_client
from .loop import AgentLoop, PlanResult, SolveResult
from .persistence import EnvironmentMismatchError, RunManifest
from .team_artifacts import publish_team_success
from .team_prompt import build_supervisor_messages
from .team_protocol import (
    CancelAction, DispatchAction, Subtask, SupervisorFinishAction,
    VerificationResult, VerifyAction, WorkerResult, parse_supervisor_action,
    supervisor_action_schema_hint,
)
from .team_worker import WorkerRunner, remote_tool_outcome_uncertain
from .tool_protocol import ToolResult


class TeamLoop(AgentLoop):
    def __init__(
        self, *, workers: int = 2,
        llm_factory: Callable[[str, str], Any] | None = None,
        executor_factory: Callable[[str], Any] | None = None,
        cancel_event: Event | None = None, **kwargs: Any,
    ) -> None:
        if type(workers) is not int or not 1 <= workers <= 4:
            raise ValueError("workers must be an integer between 1 and 4")
        super().__init__(**kwargs)
        self.workers = workers
        self.team_config = {"workers": workers}
        self.state.team_config = self.team_config.copy()
        self.llm_factory = llm_factory or self._new_worker_llm
        self.executor_factory = executor_factory or self._new_worker_executor
        self.cancel_event = cancel_event or Event()

    def _new_worker_llm(self, role: str, task_id: str):
        if isinstance(self.llm, StaticLLMClient):
            return StaticLLMClient(self.llm.response)
        return create_llm_client(self.challenge.model)

    def _new_worker_executor(self, remote_access: str):
        if isinstance(self.executor, DockerExecutor):
            return DockerExecutor(
                self.executor.image_name,
                profile=self.executor.profile,
                network_mode="none" if remote_access == "none" else self.executor.network_mode,
                memory=self.executor.memory,
                cpus=self.executor.cpus,
                persistent=self.executor.persistent,
            )
        # Embedders can supply an explicit factory for non-Docker executors;
        # they own equivalent isolation/network enforcement for those tools.
        return copy.copy(self.executor)

    def run(self) -> SolveResult:
        return TeamGraphRuntime(self).run()


class TeamGraphRuntime(GraphRuntime):
    ROUTES = {
        "initialize": ("context",),
        "context": ("decide", "finalize"),
        "decide": ("dispatch", "verify", "context", "finalize"),
        "dispatch": ("merge",),
        "merge": ("context",),
        "verify": ("context",),
        "finalize": ("end",),
    }

    def initialize(self) -> None:
        super().initialize()
        self.loop.state.phase = "solve"
        self.loop.state.team_config = self.loop.team_config.copy()
        self.loop._emit("team_started", workers=self.loop.workers)

    def validate_ownership(self, manifest: RunManifest) -> None:
        super().validate_ownership(manifest)
        state = self.loop.state
        if manifest.team_config != self.loop.team_config or state.team_config != self.loop.team_config:
            raise EnvironmentMismatchError("Saved team mode or worker limit changed")
        # Even a finished parent must not certify damaged child evidence. Read
        # child checkpoints directly: no model calls or child graph execution.
        self._validate_reports()
        if state.phase == "finished" and state.status == "done":
            self._publish_success()

    def _validate_reports(self) -> None:
        from .team_worker import validate_saved_result

        state = self.loop.state
        reports = [WorkerResult.model_validate(raw) for raw in state.team_results.values()]
        reports += [VerificationResult.model_validate(raw) for raw in state.team_verifications.values()]
        reports += [WorkerResult.model_validate(raw) for raw in state.team_pending_results]
        for report in reports:
            run_dir = self._task_dir(report.task_id)
            try:
                # An initialization/scheduling failure can legitimately have no
                # child checkpoint and cannot contribute evidence or success.
                if report.run_id == self._unstarted_id(report.task_id):
                    if report.status == "completed" or report.evidence or report.candidate_flags:
                        raise ValueError("Unstarted task cannot contain completed findings")
                    continue
                validate_saved_result(run_dir, report)
                binding = json.loads((run_dir.parent / "task.json").read_text(encoding="utf-8"))
                if binding["subtask"] != state.team_tasks[report.task_id]:
                    raise ValueError("Child binding differs from its parent subtask")
            except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
                raise EnvironmentMismatchError(f"Child {report.task_id} evidence or identity changed: {exc}") from exc

    def _task_dir(self, task_id: str) -> Path:
        # Task IDs come only from the strict protocol, including on restore.
        Subtask.model_validate(self.loop.state.team_tasks[task_id])
        return self.loop.logger.run_dir / "agents" / task_id / "run"

    def _unstarted_id(self, task_id: str) -> str:
        return f"{self.loop.state.run_id}:{task_id}:unstarted"

    def _runner(self) -> WorkerRunner:
        runner = WorkerRunner(
            parent_run_dir=self.loop.logger.run_dir,
            source_dir=self.loop.logger.work_dir,
            challenge=self.loop.challenge,
            llm_factory=self.loop.llm_factory,
            executor_factory=self.loop.executor_factory,
            language=self.loop.language,
            on_event=lambda event, payload: self.loop._emit(event, **payload),
        )
        for task_id, raw in self.loop.state.team_results.items():
            result = WorkerResult.model_validate(raw)
            if result.run_id != self._unstarted_id(task_id):
                runner.register_artifact_source(result.run_id, self._task_dir(task_id))
        return runner

    def context(self) -> None:
        loop, state = self.loop, self.loop.state
        state.pending_action = None
        state.pending_messages = []
        if loop.cancel_event.is_set():
            state.finish_status, state.finish_reason = "cancelled", "Team cancellation requested."
            state.next_node = "finalize"
            return
        if state.step >= loop.challenge.limits.max_steps:
            state.finish_status = "max_steps"
            state.finish_reason = f"Supervisor reached max_steps={loop.challenge.limits.max_steps}; candidates remain unaccepted."
            state.next_node = "finalize"
            return
        if state.skill_catalog is None:
            state.skill_catalog = loop.knowledge.catalog()
        state.step += 1
        state.pending_messages = build_supervisor_messages(
            challenge=loop.challenge,
            plan=loop.current_plan.to_markdown(loop.language) if loop.current_plan else "",
            tasks=list(state.team_tasks.values()), task_states=state.team_task_states,
            worker_results=list(state.team_results.values()),
            verification_results=list(state.team_verifications.values()),
            shared_facts=state.team_shared_facts, history=state.history,
            last_observation=state.last_observation,
            remaining_rounds=loop.challenge.limits.max_steps - state.step + 1,
            max_workers=loop.workers, file_tree=render_file_tree(loop.logger.work_dir),
            skill_catalog=state.skill_catalog, language=loop.language,
        )
        state.next_node = "decide"

    def decide(self) -> None:
        loop, state = self.loop, self.loop.state
        loop._emit("llm_wait", phase="solve", role="supervisor", step=state.step,
                   remaining_steps=loop.challenge.limits.max_steps - state.step + 1)
        messages = state.pending_messages
        action = None
        for attempt in range(2):
            response = loop.llm.complete(
                messages, model=loop.challenge.model.api_model,
                temperature=loop.challenge.model.temperature,
                reasoning_effort=loop.challenge.model.reasoning_effort,
            )
            loop._record_llm_usage("supervisor_repair" if attempt else "supervisor_decide")
            loop.logger.log("supervisor_response", step=state.step, response=response, repair=bool(attempt))
            try:
                action = parse_supervisor_action(response)
                break
            except ValueError as exc:
                state.last_observation = f"Invalid supervisor action: {exc}"
                messages = [*state.pending_messages, {"role": "assistant", "content": response},
                            {"role": "user", "content": state.last_observation + "\n" + supervisor_action_schema_hint()}]
        state.pending_messages = []
        state.next_node = "context"
        if action is None:
            return
        try:
            self._validate_action(action)
        except ValueError as exc:
            state.last_observation = f"Supervisor action rejected: {exc}"
            loop.logger.log("supervisor_action_rejected", step=state.step, reason=str(exc))
            return
        state.pending_action = action.model_dump(mode="json")
        state.history.append({"step": state.step, **state.pending_action})
        if isinstance(action, DispatchAction):
            state.team_batch = [task.id for task in action.tasks]
            for task in action.tasks:
                state.team_tasks[task.id] = task.model_dump(mode="json")
                state.team_task_states[task.id] = "pending"
            if action.plan:
                loop.current_plan = PlanResult(
                    summary=action.plan, chosen_strategy=action.rationale or action.plan,
                    steps=[task.goal for task in action.tasks], alternatives=[],
                )
                loop.logger.write_plan(loop.current_plan.to_markdown(loop.language))
                if loop.on_plan:
                    loop.on_plan(loop.current_plan)
            state.next_node = "dispatch"
        elif isinstance(action, VerifyAction):
            task = self._verification_task(action)
            state.team_tasks[task.id] = task.model_dump(mode="json")
            state.team_task_states[task.id] = "pending"
            state.team_verifier_task = task.model_dump(mode="json")
            state.team_verification_subjects[task.id] = action.task_ids
            state.next_node = "verify"
        elif isinstance(action, CancelAction):
            for task_id in action.task_ids:
                state.team_task_states[task_id] = "cancelled"
            state.last_observation = f"Cancelled {', '.join(action.task_ids)}: {action.reason}"
        elif isinstance(action, SupervisorFinishAction):
            state.finish_status, state.finish_reason = action.status, action.summary
            state.flag = action.flag
            state.next_node = "finalize"

    def _validate_action(self, action) -> None:
        state = self.loop.state
        if isinstance(action, DispatchAction):
            if len(action.tasks) > self.loop.workers:
                raise ValueError(f"Dispatch at most {self.loop.workers} tasks per batch")
            allowed = {spec.name for spec in self.loop.tools.specs()}
            for task in action.tasks:
                if task.id in state.team_tasks:
                    raise ValueError(f"Task ID already exists: {task.id}; use a new ID with supersedes")
                if task.supersedes is not None and (
                    task.supersedes not in state.team_results
                    or state.team_task_states[task.supersedes] in {"pending", "running"}
                ):
                    raise ValueError("supersedes must identify an existing finished/blocked Solver")
                if set(task.allowed_tools) - allowed:
                    raise ValueError(f"Unknown worker tools: {sorted(set(task.allowed_tools) - allowed)}")
                for artifact in task.input_artifacts:
                    raw = state.team_results.get(artifact.task_id)
                    if raw is None or artifact not in WorkerResult.model_validate(raw).artifacts:
                        raise ValueError("Input artifact must exactly match an existing worker result")
        elif isinstance(action, VerifyAction):
            if any(task_id not in state.team_results for task_id in action.task_ids):
                raise ValueError("Verification requires existing Solver reports")
            # Construct and validate budgets/inputs before mutating state.
            self._verification_task(action)
        elif isinstance(action, CancelAction):
            if any(state.team_task_states.get(task_id) not in {"pending", "blocked"} for task_id in action.task_ids):
                raise ValueError("Only pending or blocked tasks can be cancelled between batches")
        elif isinstance(action, SupervisorFinishAction):
            if action.status == "done":
                if action.flag is None or self._supported_candidate(action.flag) is None:
                    raise ValueError("done requires an exact candidate supported by independent verification; otherwise verify or give_up")
            elif action.flag is not None:
                raise ValueError("Only independently verified done results may publish a flag")

    def _verification_task(self, action: VerifyAction) -> Subtask:
        state = self.loop.state
        task_id = f"verify-{state.step}"
        while task_id in state.team_tasks:
            task_id += "-v"
        results = [WorkerResult.model_validate(state.team_results[key]) for key in action.task_ids]
        artifacts = { (ref.run_id, ref.artifact.artifact_id): ref for result in results for ref in result.artifacts }
        remote = any(
            state.team_tasks[key]["remote_access"] == "exclusive" for key in action.task_ids
        )
        return Subtask(
            id=task_id, goal=action.goal, input_artifacts=list(artifacts.values())[:100],
            remote_access=action.remote_access or ("exclusive" if remote else "none"),
            completion_criteria=["Execute independent checks; retain uncertainty where evidence is insufficient."],
            max_steps=min(500, max(12, *(state.team_tasks[key]["max_steps"] for key in action.task_ids))),
            timeout_sec=max(state.team_tasks[key]["timeout_sec"] for key in action.task_ids),
        )

    def _unknown_remote_tasks(self) -> set[str]:
        unknown = set()
        for task_id, raw in self.loop.state.team_tasks.items():
            if raw["remote_access"] != "exclusive":
                continue
            ledger = self._task_dir(task_id) / "executions.sqlite"
            if ledger.exists():
                with sqlite3.connect(ledger) as connection:
                    rows = connection.execute("SELECT status, result_json FROM tool_executions").fetchall()
                for status, raw_result in rows:
                    if status == "running":
                        unknown.add(task_id)
                    elif status == "completed":
                        result = ToolResult.model_validate_json(raw_result)
                        if remote_tool_outcome_uncertain(result):
                            # A timed-out Docker CLI or failed executor need not
                            # have stopped its container or remote operation.
                            unknown.add(task_id)
        return unknown

    def _remote_uncertain(self) -> bool:
        return self.loop.state.team_remote_blocked or bool(self._unknown_remote_tasks())

    def _failed(self, task: Subtask, status: str, reason: str) -> WorkerResult:
        return WorkerResult(task_id=task.id, run_id=self._unstarted_id(task.id),
                            status=status, summary=reason[:24000], failure_reason=reason[:12000])

    def dispatch(self) -> None:
        loop, state = self.loop, self.loop.state
        runner, remote_lock = self._runner(), Lock()
        loop._emit("team_dispatch", task_ids=state.team_batch, workers=loop.workers)
        # One lock for the entire remote environment; model-supplied resource
        # labels cannot evade serialization. Local workers have network=none.
        def execute(task: Subtask) -> WorkerResult:
            def run():
                if loop.cancel_event.is_set():
                    return self._failed(task, "cancelled", "Team cancellation requested before dispatch.")
                try:
                    return runner.run_solver(task, loop.cancel_event)
                except Exception as exc:
                    return self._failed(task, "failed", f"{type(exc).__name__}: {exc}")
            if task.remote_access == "none":
                return run()
            with remote_lock:
                unknown = self._unknown_remote_tasks()
                if (state.team_remote_blocked or unknown) and task.id not in unknown:
                    return self._failed(task, "blocked", "Remote tool outcome is unknown; further remote access is blocked. Inspect the target before starting a new run.")
                # The interrupted owner resumes its durable node to report the
                # blocked ledger entry, retaining its real run ID and evidence.
                # Its command is never replayed by the worker execution ledger.
                return run()

        pool = ThreadPoolExecutor(max_workers=loop.workers, thread_name_prefix="alice-solver")
        futures = [pool.submit(execute, Subtask.model_validate(state.team_tasks[key])) for key in state.team_batch]
        try:
            # Preserve task order, independent of scheduling/completion order.
            results = [future.result() for future in futures]
        except BaseException:
            loop.cancel_event.set()
            for future in futures:
                future.cancel()
            raise
        finally:
            # Allow in-flight tools to record their result before unwinding.
            pool.shutdown(wait=True, cancel_futures=True)
        state.team_pending_results = [result.model_dump(mode="json") for result in results]
        state.team_remote_blocked = self._remote_uncertain()
        state.next_node = "merge"

    def merge(self) -> None:
        state = self.loop.state
        for raw in state.team_pending_results:
            result = WorkerResult.model_validate(raw)
            state.team_results[result.task_id] = result.model_dump(mode="json")
            state.team_task_states[result.task_id] = result.status
            for finding in result.findings:
                state.team_shared_facts.append({
                    "task_id": result.task_id, "run_id": result.run_id,
                    "text": finding.text, "evidence": [ref.model_dump(mode="json") for ref in finding.evidence],
                    "status": "reported", "verification_ids": [],
                })
            self.loop.logger.log("team_worker_done", **result.model_dump(mode="json"))
            self.loop._emit("team_worker_done", task_id=result.task_id, status=result.status)
        state.last_observation = "Merged structured worker reports: " + ", ".join(
            f"{raw['task_id']}={raw['status']}" for raw in state.team_pending_results
        )
        state.team_pending_results = []
        state.team_batch = []
        state.next_node = "context"

    def verify(self) -> None:
        loop, state = self.loop, self.loop.state
        task = Subtask.model_validate(state.team_verifier_task)
        results = [WorkerResult.model_validate(state.team_results[key]) for key in state.team_verification_subjects[task.id]]
        status, reason = "failed", ""
        if (task.remote_access == "exclusive" and self._remote_uncertain()
                and task.id not in self._unknown_remote_tasks()):
            status, reason = "blocked", "Remote tool outcome is unknown; remote verification is blocked."
        elif loop.cancel_event.is_set():
            status, reason = "cancelled", "Team cancellation requested."
        else:
            try:
                report = self._runner().run_verifier(task, results, loop.cancel_event)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
        if reason:
            report = VerificationResult(task_id=task.id, run_id=self._unstarted_id(task.id),
                                        status=status, verdict="uncertain", summary=reason[:24000])
        state.team_verifications[task.id] = report.model_dump(mode="json")
        state.team_task_states[task.id] = report.status
        state.team_remote_blocked = self._remote_uncertain()
        for fact in state.team_shared_facts:
            if fact["task_id"] in state.team_verification_subjects[task.id]:
                # A verifier checks a focused goal, not necessarily every claim
                # in these reports. Attach its address without blanket promotion.
                fact["verification_ids"].append(task.id)
        loop.logger.log("team_verified", **report.model_dump(mode="json"))
        loop._emit("team_verified", task_id=task.id, status=report.status, verdict=report.verdict)
        state.last_observation = f"Verifier {task.id}: {report.verdict}. {report.summary}"
        state.team_verifier_task = None
        state.next_node = "context"

    def _supported_candidate(self, flag: str):
        state = self.loop.state
        latest = {}
        for verifier_id, raw in state.team_verifications.items():
            for task_id in state.team_verification_subjects[verifier_id]:
                latest[task_id] = VerificationResult.model_validate(raw)
        selected = None
        for task_id, raw in state.team_results.items():
            worker = WorkerResult.model_validate(raw)
            if worker.status != "completed" or flag not in worker.candidate_flags:
                continue
            verification = latest.get(task_id)
            if verification is None:
                continue
            if verification.verdict == "refuted":
                return None
            if (verification.status == "completed" and verification.verdict == "supported"
                    and flag in verification.candidate_flags and verification.run_id != worker.run_id):
                selected = worker, verification
        return selected

    def finalize(self) -> None:
        loop, state = self.loop, self.loop.state
        status, reason = state.finish_status or "error", state.finish_reason or "Team run ended."
        flag = None
        if status == "done":
            self._validate_reports()
            self._publish_success()
            flag = state.flag
            loop.logger.write_final_flag(flag)
        loop.logger.write_summary(status, reason, language=loop.language)
        loop.logger.log("finished", status=status, flag=flag, reason=reason)
        loop.notebook.record_finish(status, reason)
        self.complete(SolveResult(status, loop.logger.run_dir, flag=flag, reason=reason))

    def _publish_success(self) -> None:
        state = self.loop.state
        selected = self._supported_candidate(state.flag) if state.flag else None
        if selected is None:
            raise EnvironmentMismatchError("No independent verification supports the selected flag")
        worker, verifier = selected
        try:
            publish_team_success(self.loop.logger.run_dir, self._task_dir(worker.task_id),
                                 self._task_dir(verifier.task_id), worker, verifier, state.flag)
        except (OSError, ValueError, KeyError) as exc:
            raise EnvironmentMismatchError(f"Published team solution changed: {exc}") from exc
