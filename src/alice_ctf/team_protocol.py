"""Typed hand-offs between the supervisor, solver and independent verifier.

Reports describe claims and their provenance.  A syntactically valid report is
never proof that a check ran: the host resolves its references against the
child run's committed tool records and immutable artifacts.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from .actions import MAX_PARALLEL_TOOL_CALLS, extract_json_object, iter_json_objects, parse_dsml_action
from .artifact_store import ArtifactRef


class TeamModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


TaskId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]


class EvidenceRef(TeamModel):
    """An address in one child run, with an optional exact evidence excerpt."""

    run_id: str = Field(min_length=1, max_length=256)
    call_id: str = Field(min_length=1, max_length=256)
    artifact_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    quote: str = Field(default="", max_length=12000)


class TeamArtifactRef(TeamModel):
    """Preserve a child artifact's namespace instead of using host file paths."""

    run_id: str = Field(min_length=1, max_length=256)
    task_id: TaskId
    artifact: ArtifactRef


DEFAULT_WORKER_TOOLS = (
    "run_command", "list_files", "read_file", "write_file", "edit_file",
    "search_files", "read_artifact", "search_skills", "load_skill",
    "record_memory", "revise_memory",
)


class Subtask(TeamModel):
    id: TaskId
    supersedes: TaskId | None = None
    goal: str = Field(min_length=1, max_length=12000)
    known_facts: list[str] = Field(default_factory=list, max_length=100)
    input_artifacts: list[TeamArtifactRef] = Field(default_factory=list, max_length=100)
    allowed_tools: list[str] = Field(default_factory=lambda: list(DEFAULT_WORKER_TOOLS), max_length=100)
    completion_criteria: list[str] = Field(default_factory=list, max_length=30)
    # Conservative by default.  The host must isolate a "none" worker from the
    # network; a prompt or an endpoint string is not a network access control.
    remote_access: Literal["none", "exclusive"] = "exclusive"
    remote_resource: str | None = Field(default=None, min_length=1, max_length=512)
    max_steps: int = Field(default=12, ge=1, le=500)
    timeout_sec: int = Field(default=300, ge=1, le=3600)

    @model_validator(mode="after")
    def distinct_inputs(self) -> Subtask:
        if self.supersedes == self.id:
            raise ValueError("A replacement task must have a new task ID")
        if len(set(self.allowed_tools)) != len(self.allowed_tools):
            raise ValueError("allowed_tools must not contain duplicates")
        if any(not name.strip() for name in self.allowed_tools):
            raise ValueError("allowed_tools must contain non-empty tool names")
        keys = [(ref.run_id, ref.artifact.artifact_id) for ref in self.input_artifacts]
        if len(set(keys)) != len(keys):
            raise ValueError("input_artifacts must not contain duplicate references")
        if self.remote_access == "none" and self.remote_resource is not None:
            raise ValueError("A local-only task cannot reserve a remote resource")
        return self


class Finding(TeamModel):
    text: str = Field(min_length=1, max_length=12000)
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=100)


class WorkerResult(TeamModel):
    task_id: TaskId
    run_id: str = Field(min_length=1, max_length=256)
    status: Literal["completed", "failed", "timeout", "cancelled", "blocked"]
    summary: str = Field(min_length=1, max_length=24000)
    findings: list[Finding] = Field(default_factory=list, max_length=100)
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=200)
    artifacts: list[TeamArtifactRef] = Field(default_factory=list)
    candidate_flags: list[str] = Field(default_factory=list, max_length=100)
    failure_reason: str | None = Field(default=None, max_length=12000)


class VerificationCheck(TeamModel):
    """A model's interpretation of one independently executed tool check."""

    method: str = Field(min_length=1, max_length=12000)
    call_id: str = Field(min_length=1, max_length=256)
    result: Literal["supported", "uncertain", "refuted"]
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=100)


class VerificationResult(TeamModel):
    task_id: TaskId
    run_id: str = Field(min_length=1, max_length=256)
    status: Literal["completed", "failed", "timeout", "cancelled", "blocked"] = "completed"
    verdict: Literal["supported", "uncertain", "refuted"]
    summary: str = Field(min_length=1, max_length=24000)
    checks: list[VerificationCheck] = Field(default_factory=list, max_length=100)
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=200)
    candidate_flags: list[str] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def checks_required(self) -> VerificationResult:
        _require_checks(self.verdict, self.checks)
        if self.status != "completed" and self.verdict != "uncertain":
            raise ValueError("An incomplete verification must have an uncertain verdict")
        return self


class TeamCallToolAction(TeamModel):
    action: Literal["call_tool"]
    tool: str = Field(min_length=1, max_length=256)
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(default="", max_length=12000)


class TeamToolInvocation(TeamModel):
    tool: str = Field(min_length=1, max_length=256)
    arguments: dict[str, Any] = Field(default_factory=dict)


class TeamCallToolsAction(TeamModel):
    action: Literal["call_tools"]
    calls: list[TeamToolInvocation] = Field(min_length=1, max_length=MAX_PARALLEL_TOOL_CALLS)
    rationale: str = Field(default="", max_length=12000)


class TeamRunCommandAction(TeamModel):
    action: Literal["run_command"]
    command: str = Field(min_length=1)
    rationale: str = Field(default="", max_length=12000)


class FinishWorkerAction(TeamModel):
    action: Literal["finish_worker"]
    status: Literal["completed", "failed", "blocked"] = "completed"
    summary: str = Field(min_length=1, max_length=24000)
    findings: list[Finding] = Field(default_factory=list, max_length=100)
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=200)
    candidate_flags: list[str] = Field(default_factory=list, max_length=100)
    failure_reason: str | None = Field(default=None, max_length=12000)


class FinishVerificationAction(TeamModel):
    action: Literal["finish_verification"]
    verdict: Literal["supported", "uncertain", "refuted"]
    summary: str = Field(min_length=1, max_length=24000)
    checks: list[VerificationCheck] = Field(default_factory=list, max_length=100)
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=200)
    candidate_flags: list[str] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def checks_required(self) -> FinishVerificationAction:
        _require_checks(self.verdict, self.checks)
        return self


def _require_checks(verdict: str, checks: list[VerificationCheck]) -> None:
    if verdict != "uncertain" and not any(check.result == verdict for check in checks):
        raise ValueError("A supported/refuted verdict requires a matching independent tool check")


class DispatchAction(TeamModel):
    action: Literal["dispatch"]
    tasks: list[Subtask] = Field(min_length=1, max_length=4)
    plan: str = Field(default="", max_length=24000)
    rationale: str = Field(default="", max_length=12000)

    @model_validator(mode="after")
    def distinct_tasks(self) -> DispatchAction:
        if len({task.id for task in self.tasks}) != len(self.tasks):
            raise ValueError("Dispatched task IDs must be unique")
        return self


class VerifyAction(TeamModel):
    action: Literal["verify"]
    task_ids: list[TaskId] = Field(min_length=1, max_length=4)
    goal: str = Field(default="Independently check the reported findings and candidate flags.", min_length=1)
    remote_access: Literal["none", "exclusive"] | None = None
    rationale: str = Field(default="", max_length=12000)

    @model_validator(mode="after")
    def distinct_tasks(self) -> VerifyAction:
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("Verification task IDs must be unique")
        return self


class SupervisorFinishAction(TeamModel):
    action: Literal["finish"]
    status: Literal["done", "give_up", "error"] = "give_up"
    summary: str = Field(min_length=1, max_length=24000)
    flag: str | None = Field(default=None, min_length=1)


class CancelAction(TeamModel):
    action: Literal["cancel"]
    task_ids: list[TaskId] = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=1, max_length=12000)


SupervisorAction = Annotated[DispatchAction | VerifyAction | CancelAction | SupervisorFinishAction, Field(discriminator="action")]
TeamAction = SupervisorAction
WorkerAction = Annotated[TeamCallToolAction | TeamCallToolsAction | TeamRunCommandAction | FinishWorkerAction, Field(discriminator="action")]
VerifierAction = Annotated[TeamCallToolAction | TeamCallToolsAction | TeamRunCommandAction | FinishVerificationAction, Field(discriminator="action")]

SUPERVISOR_ACTION_ADAPTER = TypeAdapter(SupervisorAction)
WORKER_ACTION_ADAPTER = TypeAdapter(WorkerAction)
VERIFIER_ACTION_ADAPTER = TypeAdapter(VerifierAction)


def _parse(text: str, adapter: TypeAdapter[Any]) -> Any:
    stripped = text.strip()
    if not stripped.startswith("{"):
        dsml = parse_dsml_action(text)
        if dsml is not None:
            return adapter.validate_python(dsml)
    try:
        value = json.loads(extract_json_object(text))
    except json.JSONDecodeError as original_error:
        for value in iter_json_objects(text):
            if "action" in value:
                return adapter.validate_python(value)
        raise original_error
    # Do not salvage an embedded action from a well-formed but invalid outer
    # report.  That would turn report data into an unintended tool execution.
    return adapter.validate_python(value)


def parse_supervisor_action(text: str) -> SupervisorAction:
    return _parse(text, SUPERVISOR_ACTION_ADAPTER)


def parse_worker_action(text: str) -> WorkerAction:
    return _parse(text, WORKER_ACTION_ADAPTER)


def parse_verifier_action(text: str) -> VerifierAction:
    return _parse(text, VERIFIER_ACTION_ADAPTER)


def supervisor_action_schema_hint() -> str:
    return (
        'Return exactly one JSON object: {"action":"dispatch","plan":"...",'
        '"tasks":[{"id":"inspect-local","goal":"...","known_facts":[],"input_artifacts":[], '
        '"allowed_tools":["read_file","run_command"],"completion_criteria":["..."],'
        '"remote_access":"none","max_steps":12,"timeout_sec":300}]}, '
        '{"action":"verify","task_ids":["inspect-local"],"goal":"...","remote_access":"none"}, or '
        '{"action":"cancel","task_ids":["blocked-task"],"reason":"..."}, or '
        '{"action":"finish","status":"done|give_up|error","summary":"...","flag":null}. '
        'Use unique task IDs; dispatch at most max_workers tasks per batch. '
        'To reassign work, dispatch a new ID with supersedes set to its prior task ID. '
        'Cancel only pending or blocked work; active batches finish before the next supervisor decision. '
        'remote_access is none for network-disabled local tasks, exclusive for remote tasks. '
        'Verification may choose remote_access explicitly; omitting it inherits access from its subject tasks. '
        'Only the host assigns run IDs, workspaces and artifact paths. '
        'Finish with a flag only after independent verification supports that exact candidate.'
    )


def _tool_action_hint() -> str:
    return (
        '{"action":"call_tool","tool":"read_file","arguments":{"path":"chall.py"},"rationale":"..."}, '
        '{"action":"call_tools","calls":[{"tool":"read_file","arguments":{"path":"a.py"}},'
        '{"tool":"read_file","arguments":{"path":"b.py"}}],"rationale":"..."}, '
        '{"action":"run_command","command":"...","rationale":"..."}'
    )


def worker_action_schema_hint() -> str:
    return (
        'Return exactly one JSON object: ' + _tool_action_hint() + ', or '
        '{"action":"finish_worker","status":"completed|failed|blocked","summary":"...",'
        '"findings":[{"text":"...","evidence":[{"run_id":"current run ID","call_id":"observed call ID",'
        '"artifact_id":null,"quote":"exact observed excerpt"}]}],"evidence":[],"candidate_flags":[],"failure_reason":null}. '
        'Return candidate flags as unverified claims. Do not use submit_flag, set_plan or finish. '
        'Do not invent call/artifact IDs or include host-owned task_id, run_id or artifacts on the finish action.'
    )


def verifier_action_schema_hint() -> str:
    return (
        'Return exactly one JSON object: ' + _tool_action_hint() + ', or '
        '{"action":"finish_verification","verdict":"supported|uncertain|refuted","summary":"...",'
        '"checks":[{"method":"...","call_id":"your executed call ID","result":"supported|uncertain|refuted",'
        '"evidence":[{"run_id":"current verifier run ID","call_id":"your executed call ID",'
        '"artifact_id":null,"quote":"exact observed excerpt"}]}],"evidence":[],"candidate_flags":[]}. '
        'supported/refuted requires at least one matching actual independent tool check. '
        'When there is no adequate check, return uncertain with an explanation. '
        'Do not use confidence scores, submit_flag, set_plan or finish.'
    )
