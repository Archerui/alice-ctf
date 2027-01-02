"""Durable orchestration with explicit model, tool and observation boundaries.

SQLite graph checkpoints own control state. The separate execution ledger owns
tool completion: a result recorded there survives failure before a checkpoint.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from .actions import (
    CallToolAction,
    CallToolsAction,
    MAX_PARALLEL_TOOL_CALLS,
    RunCommandAction,
    SetPlanAction,
    SubmitFlagAction,
    parse_action,
    planning_action_schema_hint,
)
from .candidates import candidate_is_finalizable
from .executor import CommandResult
from .files import (
    copy_challenge_files,
    render_file_tree,
    render_file_tree_changes,
    restore_previous_work_files,
)
from .i18n import t
from .model_interface import is_context_overflow_error
from .persistence import (
    EnvironmentMismatchError,
    ExecutionLedger,
    RunLock,
    RunManifest,
    UncertainToolExecution,
    validate_artifacts,
)
from .prompt import MAX_PROMPT_OBSERVATION_CHARS, compact_text, prune_observation
from .state import ToolRecord
from .task_context import (
    build_context,
    export_committed_memory,
    initialize_memory,
    observe_tool,
    observe_tool_result,
)
from .tool_protocol import ToolCall, ToolResult, compact_artifact_refs

COMPACTION_CHAR_THRESHOLD = 100_000
COMPACTION_MAX_TURNS = 16
COMPACTION_KEEP_RECENT_TURNS = 2


def _strip_reasoning_content(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in turns:
        if isinstance(msg, dict) and "reasoning_content" in msg:
            cleaned.append({k: v for k, v in msg.items() if k != "reasoning_content"})
        else:
            cleaned.append(dict(msg) if isinstance(msg, dict) else msg)
    return cleaned


def _turns_char_count(turns: list[dict[str, Any]]) -> int:
    total = 0
    for msg in turns:
        if isinstance(msg, dict):
            # DeepSeek drops prior turns' reasoning_content across user turns, so only
            # visible content counts toward active prompt budget / compaction triggers.
            total += len(str(msg.get("content") or ""))
    return total

if TYPE_CHECKING:
    from .loop import AgentLoop, SolveResult


class GraphState(TypedDict):
    run: dict[str, Any]


class GraphRuntime:
    ROUTES = {
        "initialize": ("context",),
        "context": ("decide", "plan", "finalize"),
        "decide": ("context", "prepare_tool", "plan", "observe", "finalize"),
        "prepare_tool": ("context", "plan", "execute_tool"),
        "execute_tool": ("observe",),
        "observe": ("context", "verify", "plan", "finalize"),
        "verify": ("context", "plan", "end"),
        "plan": ("context", "end"),
        "finalize": ("end",),
    }

    def __init__(self, loop: AgentLoop) -> None:
        self.loop = loop
        self.ledger = ExecutionLedger(loop.logger.run_dir)
        # Directory names are stable across restart; run_id remains globally unique
        # inside all tool and artifact records.
        self.config = {
            "configurable": {"thread_id": loop.logger.run_dir.name},
            "recursion_limit": max(
                100, (loop.planning_steps + loop.challenge.limits.max_steps + 1) * 10
            ),
        }

    def build(self, saver: SqliteSaver):
        builder = StateGraph(GraphState)
        for name, destinations in self.ROUTES.items():
            builder.add_node(name, self._node(name))
            builder.add_conditional_edges(
                name,
                lambda data: data["run"]["next_node"],
                {node: END if node == "end" else node for node in destinations},
            )
        builder.add_edge(START, "initialize")
        return builder.compile(checkpointer=saver)

    def _node(self, name: str):
        def execute(data: GraphState) -> GraphState:
            # Never rely on mutations from a failed/replayed node.
            self.loop._hydrate_state(data["run"])
            if name != "initialize" and self.loop.state.challenge_id is None:
                # Stage 2 checkpoints can adopt additive memory state. Never
                # import a later run's shared archive while resuming this one.
                initialize_memory(self.loop, RunManifest.load(self.loop.logger.run_dir), import_archive=False)
            self.loop.state.status = "running"
            self.loop.state.stop_reason = None
            getattr(self, name)()
            self.loop._save_state()
            return {"run": self.loop.state.model_dump(mode="json")}

        execute.__name__ = name
        return execute

    def run(self) -> SolveResult:
        from .loop import SolveResult

        loop = self.loop
        checkpoint_path = loop.logger.run_dir / "checkpoints.sqlite"
        with RunLock(loop.logger.run_dir):
            if loop.resume and not checkpoint_path.exists():
                return SolveResult(
                    "recovery_blocked",
                    loop.logger.run_dir,
                    reason="No durable checkpoint exists for this run.",
                )
            with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
                graph = self.build(saver)
                # Until the checkpoint is hydrated, the loop holds a fresh
                # run ID. Never publish that placeholder over a saved snapshot.
                if loop.resume:
                    snapshot = graph.get_state(self.config)
                    if not snapshot.values or "run" not in snapshot.values:
                        return SolveResult(
                            "recovery_blocked",
                            loop.logger.run_dir,
                            reason="No recoverable graph state exists for this run.",
                        )
                    try:
                        loop._hydrate_state(snapshot.values["run"])
                    except ValidationError as exc:
                        error = exc.errors(include_input=False, include_url=False)[0]
                        field = ".".join(map(str, error["loc"])) or "run"
                        return SolveResult(
                            "recovery_blocked",
                            loop.logger.run_dir,
                            reason=f"Invalid saved checkpoint at {field}: {error['msg']}",
                        )
                publish_memory = False
                try:
                    if loop.resume:
                        manifest = None
                        if (loop.logger.run_dir / "manifest.json").exists():
                            manifest = RunManifest.load(loop.logger.run_dir)
                            self.validate_ownership(manifest)
                        elif loop.state.next_node != "initialize":
                            raise EnvironmentMismatchError(
                                "Run environment manifest is missing."
                            )
                        validate_artifacts(
                            loop.logger.run_dir, loop.state.artifacts.values()
                        )
                        loop._emit(
                            "run_resumed",
                            run_dir=loop.logger.run_dir,
                            phase=loop.state.phase,
                            step=loop.state.step,
                            next_nodes=list(snapshot.next),
                            completed=not snapshot.next,
                        )
                        if not snapshot.next:
                            publish_memory = True
                            loop._save_state()
                            return SolveResult(
                                loop.state.status,
                                loop.logger.run_dir,
                                loop.state.flag,
                                loop.state.stop_reason,
                            )
                        if manifest is not None:
                            manifest.validate(
                                executor=loop.executor,
                                challenge=loop.challenge,
                                challenge_dir=loop.challenge_dir,
                                work_dir=loop.logger.work_dir,
                                language=loop.language,
                                planning_steps=loop.planning_steps,
                            )
                        loop.logger.log(
                            "run_resumed",
                            run_id=loop.state.run_id,
                            next_nodes=list(snapshot.next),
                        )
                        payload = None
                    else:
                        if graph.get_state(self.config).values:
                            raise ValueError(
                                "Run already has checkpoints; use resume=True"
                            )
                        loop._save_state()
                        payload = {"run": loop.state.model_dump(mode="json")}
                    publish_memory = True
                    output = graph.invoke(payload, self.config, durability="sync")
                    loop._hydrate_state(output["run"])
                    loop._save_state()
                    return SolveResult(
                        loop.state.status,
                        loop.logger.run_dir,
                        loop.state.flag,
                        loop.state.stop_reason,
                    )
                except (UncertainToolExecution, EnvironmentMismatchError) as exc:
                    loop.state.status = "recovery_blocked"
                    loop.state.stop_reason = str(exc)
                    loop.logger.log("recovery_blocked", reason=str(exc))
                    loop.logger.write_summary(
                        "recovery_blocked", str(exc), language=loop.language
                    )
                    loop._save_state()
                    return SolveResult(
                        "recovery_blocked", loop.logger.run_dir, reason=str(exc)
                    )
                except BaseException as exc:
                    loop.state.status = (
                        "interrupted"
                        if isinstance(exc, (KeyboardInterrupt, SystemExit))
                        else "error"
                    )
                    loop.state.stop_reason = f"{type(exc).__name__}: {exc}"
                    loop._save_state()
                    raise
                finally:
                    close = getattr(loop.executor, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception as exc:
                            loop.logger.log("sandbox_close_error", reason=f"{type(exc).__name__}: {exc}")
                    if publish_memory:
                        try:
                            committed = graph.get_state(self.config)
                            if committed.values and "run" in committed.values:
                                export_committed_memory(loop, committed.values["run"])
                        except Exception as exc:
                            # Inspection/export failures must not replace a
                            # model error or damage the authoritative checkpoint.
                            loop.logger.log("memory_export_error", reason=f"{type(exc).__name__}: {exc}")

    def initialize(self) -> None:
        loop, state = self.loop, self.loop.state
        manifest_path = loop.logger.run_dir / "manifest.json"
        if manifest_path.exists():
            # Initialization can be replayed after its filesystem writes but
            # before its checkpoint. Never overwrite an initialized workspace.
            manifest = RunManifest.load(loop.logger.run_dir)
            self.validate_ownership(manifest)
            manifest.validate(
                executor=loop.executor,
                challenge=loop.challenge,
                challenge_dir=loop.challenge_dir,
                work_dir=loop.logger.work_dir,
                language=loop.language,
                planning_steps=loop.planning_steps,
            )
            restored = []
        else:
            if loop.logger.work_dir.exists() and any(loop.logger.work_dir.iterdir()):
                raise EnvironmentMismatchError(
                    "Initialization was interrupted before the environment manifest was saved. Existing work files are preserved; start a new run after inspecting them."
                )
            copy_challenge_files(loop.challenge_dir, loop.logger.work_dir)
            restored = restore_previous_work_files(
                loop.challenge_dir, loop.logger.run_dir, loop.logger.work_dir
            )
            manifest = RunManifest.create(
                run_dir=loop.logger.run_dir,
                run_id=state.run_id,
                challenge=loop.challenge,
                challenge_dir=loop.challenge_dir,
                work_dir=loop.logger.work_dir,
                executor=loop.executor,
                language=loop.language,
                planning_steps=loop.planning_steps,
                source_schema_path=loop.source_schema_path,
                team_config=getattr(loop, "team_config", None),
            )
        initialize_memory(loop, manifest, import_archive=True)
        loop.notebook.ensure_loaded_and_synced()
        loop.notebook.start_run(loop.logger.run_dir.name)
        loop._emit(
            "run_started",
            run_dir=loop.logger.run_dir,
            work_dir=loop.logger.work_dir,
            phase="planning" if loop.planning_steps > 0 else "solve",
        )
        loop.logger.log(
            "run_started",
            run_id=state.run_id,
            workspace_id=state.workspace_id,
            challenge=loop.challenge.as_prompt_dict(),
            source_dir=loop.challenge_dir,
            work_dir=loop.logger.work_dir,
            restored_files=[
                path.relative_to(loop.logger.work_dir) for path in restored
            ],
        )
        state.last_observation = self.message(
            "No commands have been run yet.", "尚未运行任何命令。"
        )
        if restored:
            names = ", ".join(
                str(path.relative_to(loop.logger.work_dir)) for path in restored
            )
            state.last_observation += "\n" + self.message(
                f"Restored previous work-in-progress file(s): {names}. Inspect or run them before rebuilding from scratch.",
                f"已恢复上次运行的半成品文件：{names}。重新从零开始前，请先检查或运行它们。",
            )
        state.phase = "planning" if loop.planning_steps > 0 else "solve"
        state.initial_file_tree = render_file_tree(loop.logger.work_dir)
        state.next_node = "context"

    def validate_ownership(self, manifest: RunManifest) -> None:
        state = self.loop.state
        if (
            manifest.run_id != state.run_id
            or state.workspace_id != f"{state.run_id}:work"
        ):
            raise EnvironmentMismatchError(
                "Checkpoint run/workspace identity does not match its manifest."
            )
        call = state.pending_tool_call
        if call and (
            call.run_id != state.run_id or call.workspace_id != state.workspace_id
        ):
            raise EnvironmentMismatchError(
                "Pending tool call belongs to a different run or workspace."
            )
        for pending in state.pending_tool_calls:
            if pending.run_id != state.run_id or pending.workspace_id != state.workspace_id:
                raise EnvironmentMismatchError(
                    "Pending tool call belongs to a different run or workspace."
                )

    def message(self, en: str, zh: str) -> str:
        return zh if self.loop.language == "zh" else en

    def _start_new_epoch(
        self,
        *,
        remaining: int,
        compacting: bool,
        keep_recent_turns: int = 0,
        aggressive_obs_chars: int | None = None,
    ) -> None:
        loop, state = self.loop, self.loop.state
        current_tree = render_file_tree(loop.logger.work_dir)
        state.initial_file_tree = current_tree
        kept_turns: list[dict[str, Any]] = []
        compacted_summary: str | None = None
        if compacting:
            dropped_count = len(state.conversation_turns)
            if keep_recent_turns > 0 and state.conversation_turns:
                kept_turns = _strip_reasoning_content(
                    state.conversation_turns[-(keep_recent_turns * 2) :]
                )
                dropped_count = max(0, len(state.conversation_turns) - len(kept_turns))
            state.compaction_count += 1
            compacted_summary = self.message(
                f"Compacted epoch #{state.compaction_count} (steps {state.epoch_start_step}..{max(state.epoch_start_step, state.step - 1)}) "
                "into structured_memory and active_skills. Raw logs and artifacts remain on disk.",
                f"已将第 {state.compaction_count} 轮会话窗口（第 {state.epoch_start_step}..{max(state.epoch_start_step, state.step - 1)} 步）"
                "折叠到 structured_memory 与 active_skills；完整日志与产物仍保存在磁盘。",
            )
            loop.logger.log(
                "context_compacted",
                step=state.step,
                phase=state.phase,
                compaction_count=state.compaction_count,
                dropped_messages=dropped_count,
                kept_messages=len(kept_turns),
            )
        initial_obs = "" if kept_turns else state.last_observation
        if aggressive_obs_chars is not None and initial_obs:
            initial_obs = prune_observation(initial_obs, max_chars=aggressive_obs_chars)
        structured_ctx = build_context(
            loop,
            exclude_auto_step=(state.step - 1) if (state.step > 1 and not kept_turns and not compacting) else None,
        )
        tool_specs = [spec.model_dump(mode="json") for spec in loop.tools.specs()]
        system_prompt, anchor_message = loop.prompt_builder.build_epoch_messages(
            challenge=loop.challenge,
            file_tree=current_tree,
            initial_observation=initial_obs,
            remaining_steps=remaining,
            phase=state.phase,
            active_plan=loop.current_plan if state.phase != "planning" else None,
            flag_candidates=loop.candidates.prompt_items(),
            structured_context=structured_ctx,
            skill_catalog=state.skill_catalog,
            tool_specs=tool_specs,
            language=loop.language,
            compacted_summary=compacted_summary,
        )
        state.epoch_system_prompt = system_prompt
        state.epoch_anchor_message = anchor_message
        state.epoch_phase = state.phase
        state.epoch_start_step = state.step
        state.conversation_turns = kept_turns
        state.last_assistant_response = None
        state.last_assistant_reasoning = None

    def _assemble_epoch_messages(self) -> list[dict[str, Any]]:
        state = self.loop.state
        return [
            {"role": "system", "content": state.epoch_system_prompt or ""},
            {"role": "user", "content": state.epoch_anchor_message or ""},
            *state.conversation_turns,
        ]

    def _should_compact_epoch(self) -> bool:
        turns = self.loop.state.conversation_turns
        if not turns:
            return False
        if len(turns) // 2 >= COMPACTION_MAX_TURNS:
            return True
        return _turns_char_count(turns) >= COMPACTION_CHAR_THRESHOLD

    def context(self) -> None:
        loop, state = self.loop, self.loop.state
        state.pending_action = None
        state.validation_candidates = []
        state.pending_messages = []
        if state.skill_catalog is None:
            state.skill_catalog = loop.knowledge.catalog()
        if state.initial_file_tree is None:
            state.initial_file_tree = render_file_tree(loop.logger.work_dir)
        if state.phase == "planning":
            if state.planning_step >= loop.planning_steps:
                self.fallback(
                    self.message(
                        "Planning step budget exhausted.", "规划步骤预算已耗尽。"
                    )
                )
                return
            state.planning_step += 1
            state.step = state.planning_step
            remaining = loop.planning_steps - state.planning_step + 1
        else:
            if state.step >= loop.challenge.limits.max_steps:
                state.finish_status = "max_steps"
                state.finish_reason = self.message(
                    f"Reached max_steps={loop.challenge.limits.max_steps} without a flag.",
                    f"达到 max_steps={loop.challenge.limits.max_steps} 后仍未找到 flag。",
                )
                state.next_node = "finalize"
                return
            state.step += 1
            remaining = loop.challenge.limits.max_steps - state.step + 1

        supports_epochs = hasattr(loop.prompt_builder, "build_epoch_messages") and hasattr(
            loop.prompt_builder, "build_turn_message"
        )
        if not supports_epochs:
            current_tree = render_file_tree(loop.logger.work_dir)
            tool_specs = [spec.model_dump(mode="json") for spec in loop.tools.specs()]
            if state.phase == "planning":
                messages = loop.prompt_builder.build_planning_messages(
                    challenge=loop.challenge,
                    file_tree=current_tree,
                    initial_file_tree=state.initial_file_tree,
                    history=state.planning_history,
                    last_observation=state.last_observation,
                    remaining_planning_steps=remaining,
                    flag_candidates=loop.candidates.prompt_items(),
                    structured_context=build_context(loop, exclude_auto_step=state.step - 1),
                    skill_catalog=state.skill_catalog,
                    tool_specs=tool_specs,
                    language=loop.language,
                )
            else:
                messages = loop.prompt_builder.build_messages(
                    challenge=loop.challenge,
                    file_tree=current_tree,
                    initial_file_tree=state.initial_file_tree,
                    history=state.history,
                    last_observation=state.last_observation,
                    remaining_steps=remaining,
                    active_plan=loop.current_plan,
                    flag_candidates=loop.candidates.prompt_items(),
                    structured_context=build_context(loop, exclude_auto_step=state.step - 1),
                    skill_catalog=state.skill_catalog,
                    tool_specs=tool_specs,
                    language=loop.language,
                )
            state.pending_messages = messages
            state.next_node = "decide"
            return

        if (
            state.epoch_anchor_message is None
            or state.epoch_system_prompt is None
            or state.epoch_phase != state.phase
        ):
            self._start_new_epoch(remaining=remaining, compacting=False)
        else:
            if state.last_assistant_response is not None:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": state.last_assistant_response,
                }
                if state.last_assistant_reasoning:
                    assistant_msg["reasoning_content"] = state.last_assistant_reasoning
                current_tree = render_file_tree(loop.logger.work_dir)
                workspace_changes = render_file_tree_changes(state.initial_file_tree, current_tree)
                plan_just_updated = (
                    loop.current_plan
                    if state.history and state.history[-1].get("action") == "set_plan"
                    else None
                )
                turn_content = loop.prompt_builder.build_turn_message(
                    observation=state.last_observation,
                    step=state.step,
                    remaining_steps=remaining,
                    phase=state.phase,
                    workspace_changes=workspace_changes,
                    active_plan_update=plan_just_updated,
                    flag_candidates=loop.candidates.prompt_items(),
                    language=loop.language,
                )
                state.conversation_turns.append(assistant_msg)
                state.conversation_turns.append({"role": "user", "content": turn_content})
                state.last_assistant_response = None
                state.last_assistant_reasoning = None
            if self._should_compact_epoch():
                self._start_new_epoch(
                    remaining=remaining,
                    compacting=True,
                    keep_recent_turns=COMPACTION_KEEP_RECENT_TURNS,
                )
        state.pending_messages = self._assemble_epoch_messages()
        state.next_node = "decide"

    def decide(self) -> None:
        loop, state = self.loop, self.loop.state
        planning = state.phase == "planning"
        remaining = (
            (loop.planning_steps - state.planning_step + 1)
            if planning
            else (loop.challenge.limits.max_steps - state.step + 1)
        )
        loop._emit(
            "llm_wait", phase=state.phase, step=state.step, remaining_steps=remaining
        )
        try:
            response = loop.llm.complete(
                state.pending_messages,
                model=loop.challenge.model.api_model,
                temperature=loop.challenge.model.temperature,
                reasoning_effort=loop.challenge.model.reasoning_effort,
            )
        except Exception as exc:
            supports_epochs = hasattr(loop.prompt_builder, "build_epoch_messages")
            if is_context_overflow_error(exc) and supports_epochs and state.conversation_turns:
                loop.logger.log(
                    "context_overflow_recovery",
                    step=state.step,
                    phase=state.phase,
                    error=str(exc),
                )
                self._start_new_epoch(
                    remaining=remaining,
                    compacting=True,
                    keep_recent_turns=0,
                    aggressive_obs_chars=4000,
                )
                state.pending_messages = self._assemble_epoch_messages()
                response = loop.llm.complete(
                    state.pending_messages,
                    model=loop.challenge.model.api_model,
                    temperature=loop.challenge.model.temperature,
                    reasoning_effort=loop.challenge.model.reasoning_effort,
                )
            else:
                raise
        loop._record_llm_usage("planning_decide" if planning else "decide")
        state.last_assistant_reasoning = getattr(loop.llm, "last_reasoning_content", None)
        loop.logger.log(
            "planning_llm_response" if planning else "llm_response",
            step=state.step,
            response=response,
        )
        hint = planning_action_schema_hint() if planning else None
        try:
            action = parse_action(response)
        except (ValueError, ValidationError) as exc:
            action = loop._repair_action(response, str(exc), schema_hint=hint)
        else:
            action = loop._repair_language_if_needed(response, action, schema_hint=hint)
        state.pending_messages = []
        if action is None:
            state.last_assistant_response = None
            state.last_assistant_reasoning = None
            if planning:
                loop.logger.log(
                    "planning_parse_failed", planning_step=state.planning_step
                )
                state.next_node = "context"
            else:
                state.finish_status = "error"
                state.finish_reason = self.message(
                    f"Could not parse a valid model action at step {state.step}.",
                    f"第 {state.step} 步无法解析有效模型 action。",
                )
                state.next_node = "finalize"
            return
        action = loop._legacy_command_action(action)
        # Store canonical compact JSON as the assistant turn so raw DSML/prose
        # never pollutes subsequent turns or causes repeated repair loops.
        state.last_assistant_response = action.model_dump_json()
        state.pending_action = action.model_dump()
        if isinstance(action, (CallToolAction, CallToolsAction, RunCommandAction)):
            state.next_node = "prepare_tool"
        elif isinstance(action, SetPlanAction):
            from .loop import plan_from_action

            state.pending_plan = asdict(plan_from_action(action))
            state.next_node = "plan"
        elif isinstance(action, SubmitFlagAction):
            state.next_node = "observe"
        elif planning:
            self.fallback(action.rationale)
        else:
            state.finish_status = action.status
            state.finish_reason = action.rationale or action.status
            state.next_node = "finalize"

    def action(self):
        return parse_action(
            json.dumps(self.loop.state.pending_action, ensure_ascii=False)
        )

    def _tool_is_allowed(self, tool_name: str) -> bool:
        allowed = getattr(self.loop.tools, "allowed_tools", None)
        if allowed is not None:
            return tool_name in allowed
        return True

    def _tool_is_read_only(self, tool_name: str) -> bool:
        if not self._tool_is_allowed(tool_name):
            return False
        checker = getattr(self.loop.tools, "is_read_only", None)
        if callable(checker):
            return bool(checker(tool_name))
        return any(spec.name == tool_name and spec.read_only for spec in self.loop.tools.specs())

    @staticmethod
    def _is_valid_command_invocation(tool_name: str, arguments: dict[str, Any]) -> bool:
        return (
            tool_name == "run_command"
            and set(arguments) == {"command"}
            and isinstance(arguments["command"], str)
            and bool(arguments["command"])
        )

    def _partition_tool_waves(self, calls: list[ToolCall]) -> list[tuple[bool, list[ToolCall]]]:
        """Group consecutive read-only calls into parallel waves while keeping mutations ordered."""
        waves: list[tuple[bool, list[ToolCall]]] = []
        for call in calls:
            read_only = self._tool_is_read_only(call.name)
            if read_only and waves and waves[-1][0]:
                waves[-1][1].append(call)
            else:
                waves.append((read_only, [call]))
        return waves

    def prepare_tool(self) -> None:
        loop, state, action = self.loop, self.loop.state, self.action()
        if isinstance(action, CallToolsAction):
            self._prepare_tool_batch(action)
            return
        state.pending_tool_calls = []
        state.pending_tool_slots = []
        if isinstance(action, RunCommandAction):
            reason = "repeated_command"
            observation = loop._repeated_command_observation(action.command)
            if observation:
                loop.repeated_command_skips += 1
            else:
                observation = loop._passive_inspection_limit_observation(action.command)
                reason = "passive_inspection_streak"
            if observation:
                state.last_observation = observation
                record = {
                    "phase": state.phase,
                    "step": state.step,
                    "action": "run_command_skipped",
                    "command": action.command,
                    "reason": reason,
                    "rationale": action.rationale,
                }
                self.append_history(record)
                loop.logger.log("command_skipped", **record)
                loop._emit("command_skipped", phase=state.phase, step=state.step)
                if state.phase == "planning" and loop.repeated_command_skips >= 3:
                    self.fallback(
                        self.message(
                            "Planning stopped early because the model repeated the same command.",
                            "模型反复请求同一命令，规划阶段已提前收敛。",
                        )
                    )
                else:
                    state.next_node = "context"
                return
            loop._record_command(action.command)
            name, arguments = "run_command", {"command": action.command}
        else:
            name, arguments = action.tool, action.arguments
        call = ToolCall(
            run_id=state.run_id,
            workspace_id=state.workspace_id,
            name=name,
            arguments=arguments,
        )
        state.pending_tool_call = call
        loop.logger.log_tool("tool_call", call=call, phase=state.phase, step=state.step)
        state.next_node = "execute_tool"

    def _prepare_tool_batch(self, action: CallToolsAction) -> None:
        loop, state = self.loop, self.loop.state
        state.pending_tool_call = None
        calls: list[ToolCall] = []
        slots: list[dict[str, Any]] = []
        skipped_sections: list[str] = []
        run_command_allowed = self._tool_is_allowed("run_command")

        for index, invocation in enumerate(action.calls):
            is_command = run_command_allowed and self._is_valid_command_invocation(
                invocation.tool, invocation.arguments
            )
            if is_command:
                command = invocation.arguments["command"]
                reason = "repeated_command"
                observation = loop._repeated_command_observation(command)
                if observation:
                    loop.repeated_command_skips += 1
                else:
                    observation = loop._passive_inspection_limit_observation(command)
                    reason = "passive_inspection_streak"
                if observation:
                    record = {
                        "phase": state.phase,
                        "step": state.step,
                        "action": "run_command_skipped",
                        "command": command,
                        "reason": reason,
                        "rationale": action.rationale,
                    }
                    loop.logger.log("command_skipped", **record)
                    loop._emit("command_skipped", phase=state.phase, step=state.step)
                    slots.append({
                        "index": index,
                        "tool": "run_command",
                        "arguments": {"command": command},
                        "skipped": True,
                        "reason": reason,
                        "observation": observation,
                        "is_command": True,
                    })
                    skipped_sections.append(
                        f"[{index + 1}/{len(action.calls)}] run_command (skipped: {reason})\n{observation}"
                    )
                    continue
                loop._record_command(command)

            call = ToolCall(
                run_id=state.run_id,
                workspace_id=state.workspace_id,
                name=invocation.tool,
                arguments=invocation.arguments,
            )
            calls.append(call)
            slots.append({
                "index": index,
                "tool": invocation.tool,
                "arguments": invocation.arguments,
                "call_id": call.call_id,
                "skipped": False,
                "is_command": is_command,
            })

        if not calls:
            state.pending_tool_calls = []
            state.pending_tool_slots = []
            state.last_observation = "\n\n".join(skipped_sections)
            self.append_history({
                "phase": state.phase,
                "step": state.step,
                "action": "call_tools",
                "rationale": action.rationale,
                "calls": [
                    {
                        "tool": slot["tool"],
                        "arguments": slot["arguments"],
                        "status": "skipped",
                        "reason": slot["reason"],
                    }
                    for slot in slots
                ],
                "observation_excerpt": self.excerpt(state.last_observation),
            })
            if state.phase == "planning" and loop.repeated_command_skips >= 3:
                self.fallback(
                    self.message(
                        "Planning stopped early because the model repeated the same command.",
                        "模型反复请求同一命令，规划阶段已提前收敛。",
                    )
                )
            else:
                state.next_node = "context"
            return

        state.pending_tool_calls = calls
        state.pending_tool_slots = slots
        for call in calls:
            loop.logger.log_tool("tool_call", call=call, phase=state.phase, step=state.step)
        state.next_node = "execute_tool"

    def execute_tool(self) -> None:
        loop, state, action = self.loop, self.loop.state, self.action()
        if isinstance(action, CallToolsAction):
            self._execute_tool_batch(action)
            return
        call = state.pending_tool_call
        if call is None:
            raise ValueError("execute_tool checkpoint has no pending call")
        if isinstance(action, RunCommandAction):
            loop._emit(
                "command_start",
                phase=state.phase,
                step=state.step,
                command=action.command,
                rationale=action.rationale,
                timeout_sec=loop.challenge.limits.command_timeout_sec,
            )
        else:
            loop._emit(
                "tool_start",
                phase=state.phase,
                step=state.step,
                tool=action.tool,
                rationale=action.rationale,
            )
        # Building/validating the sandbox is not dispatch. Keep preflight
        # failures retryable and avoid rebuilding for a recorded result.
        if isinstance(action, RunCommandAction) and self.ledger.status(
            call.call_id
        ) in {None, "prepared"}:
            manifest = RunManifest.load(loop.logger.run_dir)
            if hasattr(loop.executor, "ensure_image"):
                loop.executor.ensure_image()
            manifest.bind_executor(loop.executor)
        result = self.ledger.execute(call, lambda: loop.tools.execute(call))
        state.last_tool_result = result
        state.last_tool_call = call
        state.last_tool_calls = []
        state.last_tool_results = []
        state.pending_tool_call = None
        state.tool_history.append(
            ToolRecord(
                call_id=call.call_id,
                name=call.name,
                phase=state.phase,
                step=state.step,
                status=result.status,
                artifact_ids=[ref.artifact_id for ref in result.artifacts],
            )
        )
        state.artifacts.update({ref.artifact_id: ref for ref in result.artifacts})
        loop.logger.log_tool(
            "tool_result", result=result, phase=state.phase, step=state.step
        )
        state.next_node = "observe"

    def _execute_tool_batch(self, action: CallToolsAction) -> None:
        loop, state = self.loop, self.loop.state
        calls = list(state.pending_tool_calls)
        if not calls:
            raise ValueError("execute_tool checkpoint has no pending calls")
        loop._emit(
            "tool_batch_start",
            phase=state.phase,
            step=state.step,
            tools=[call.name for call in calls],
            count=len(calls),
            rationale=action.rationale,
        )
        slot_by_call_id = {
            slot["call_id"]: slot
            for slot in state.pending_tool_slots
            if not slot.get("skipped") and slot.get("call_id")
        }
        needs_sandbox_preflight = any(
            slot_by_call_id.get(call.call_id, {}).get("is_command")
            and self._tool_is_allowed("run_command")
            and self.ledger.status(call.call_id) in {None, "prepared"}
            for call in calls
        )
        if needs_sandbox_preflight:
            manifest = RunManifest.load(loop.logger.run_dir)
            if hasattr(loop.executor, "ensure_image"):
                loop.executor.ensure_image()
            manifest.bind_executor(loop.executor)

        results_by_id: dict[str, ToolResult] = {}
        for parallel_safe, wave in self._partition_tool_waves(calls):
            if parallel_safe and len(wave) > 1:
                max_workers = min(len(wave), MAX_PARALLEL_TOOL_CALLS)
                pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="alice-tool")
                futures = [
                    (call, pool.submit(self.ledger.execute, call, lambda c=call: loop.tools.execute(c)))
                    for call in wave
                ]
                try:
                    for call, future in futures:
                        results_by_id[call.call_id] = future.result()
                except BaseException:
                    for _, future in futures:
                        future.cancel()
                    raise
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
            else:
                for call in wave:
                    results_by_id[call.call_id] = self.ledger.execute(
                        call, lambda c=call: loop.tools.execute(c)
                    )

        ordered_results = [results_by_id[call.call_id] for call in calls]
        for call, result in zip(calls, ordered_results, strict=True):
            state.tool_history.append(
                ToolRecord(
                    call_id=call.call_id,
                    name=call.name,
                    phase=state.phase,
                    step=state.step,
                    status=result.status,
                    artifact_ids=[ref.artifact_id for ref in result.artifacts],
                )
            )
            state.artifacts.update({ref.artifact_id: ref for ref in result.artifacts})
            loop.logger.log_tool(
                "tool_result", result=result, phase=state.phase, step=state.step
            )

        state.last_tool_calls = calls
        state.last_tool_results = ordered_results
        state.last_tool_call = calls[-1]
        state.last_tool_result = ordered_results[-1]
        state.pending_tool_calls = []
        state.next_node = "observe"

    def append_history(self, record: dict[str, Any]) -> None:
        self.loop.state.history.append(record)
        if self.loop.state.phase == "planning":
            self.loop.state.planning_history.append(record)

    def observe(self) -> None:
        loop, state, action = self.loop, self.loop.state, self.action()
        planning = state.phase == "planning"
        candidate_step = -state.step if planning else state.step
        if isinstance(action, SubmitFlagAction):
            loop._emit(
                "flag_submitted", phase=state.phase, step=state.step, flag=action.flag
            )
            loop.logger.log(
                "flag_submitted", step=state.step, action=action.model_dump()
            )
            candidate = loop.candidates.add(
                action.flag,
                source="submit_flag",
                step=candidate_step,
                context=action.rationale,
            )
            loop.notebook.record_submit(
                step=candidate_step, flag=action.flag, rationale=action.rationale
            )
            if candidate and candidate.changed_in_last_update:
                loop.logger.log_candidate(candidate)
                loop.logger.log(
                    "flag_candidate", step=candidate_step, candidate=candidate
                )
            state.validation_candidates = (
                [candidate.normalized_value] if candidate else []
            )
            if planning:
                if (
                    candidate
                    and candidate.status == "accepted"
                    and candidate_is_finalizable(candidate)
                ):
                    state.pending_plan = asdict(
                        loop._planning_submitted_candidate_plan(action.rationale)
                    )
                    state.next_node = "plan"
                    return
                if (
                    candidate
                    and candidate.source == "submit_flag"
                    and candidate.seen_count >= 3
                    and not candidate_is_finalizable(candidate)
                ):
                    self.fallback(
                        self.message(
                            "Planning stopped early because the model repeatedly submitted an unsupported flag candidate.",
                            "模型反复提交缺少证据的 flag 候选，规划阶段已提前收敛。",
                        )
                    )
                    return
                state.planning_history.append(
                    {
                        "phase": "planning",
                        "planning_step": state.step,
                        "action": "submit_flag",
                        "candidate": candidate.prompt_dict() if candidate else None,
                    }
                )
                state.next_node = "context"
            else:
                state.next_node = "verify"
            return
        if isinstance(action, CallToolsAction):
            self._observe_tool_batch(action)
            return
        result = state.last_tool_result
        if result is None:
            raise ValueError("observe checkpoint has no tool result")
        observe_tool(loop)
        if isinstance(action, CallToolAction):
            state.last_observation = result.observation()
            record = {
                "phase": state.phase,
                "step": state.step,
                "action": "call_tool",
                "tool": action.tool,
                "arguments": action.arguments,
                "call_id": result.call_id,
                "status": result.status,
                "rationale": action.rationale,
                "artifact_ids": [ref.artifact_id for ref in result.artifacts],
                "observation_excerpt": self.excerpt(state.last_observation),
            }
            self.append_history(record)
            loop.logger.log("tool_observation", **record)
            loop.notebook.record_tool(
                phase=state.phase,
                step=state.step,
                tool=action.tool,
                rationale=action.rationale,
                result=result,
            )
            if action.tool in {
                "list_files",
                "read_file",
                "search_files",
                "read_artifact",
            }:
                loop.passive_inspection_streak += 1
            elif action.tool in {"write_file", "edit_file"} and result.status == "success":
                loop.passive_inspection_streak = 0
            loop._emit(
                "tool_done",
                phase=state.phase,
                step=state.step,
                tool=action.tool,
                status=result.status,
            )
            state.next_node = "context"
            return
        output = result.output
        command_result = CommandResult(
            command=action.command,
            exit_code=output.get("exit_code", 124 if result.status == "timeout" else 1),
            stdout=output.get("stdout", ""),
            stderr=output.get("stderr", result.error.message if result.error else ""),
            duration_sec=result.duration_sec,
            timed_out=result.status == "timeout",
            truncated=result.truncated,
            guard_warnings=output.get("guard_warnings"),
        )
        state.last_observation = (
            f"Tool: run_command | call_id={result.call_id} | status={result.status}\n"
            + command_result.observation()
            + loop._tool_references()
        )
        issue, abort_for_environment = loop._track_environment_issue(command_result)
        candidates = loop._collect_command_candidates(
            step=candidate_step,
            command=action.command,
            stdout=command_result.stdout,
            stderr=command_result.stderr,
        )
        state.validation_candidates = [
            candidate.normalized_value for candidate in candidates
        ]
        record = {
            "phase": state.phase,
            "step": state.step,
            "action": "run_command",
            "command": action.command,
            "call_id": result.call_id,
            "artifact_ids": [ref.artifact_id for ref in result.artifacts],
            "exit_code": command_result.exit_code,
            "timed_out": command_result.timed_out,
            "rationale": action.rationale,
            "candidate_count": len(candidates),
            "observation_excerpt": self.excerpt(state.last_observation),
        }
        if planning:
            record["planning_step"] = state.step
        self.append_history(record)
        loop.logger.log(
            "planning_command_result" if planning else "command_result",
            step=state.step,
            action=action.model_dump(),
            result=command_result,
            call_id=result.call_id,
            detected_flags=[candidate.value for candidate in candidates],
            flag_candidates=[candidate.prompt_dict() for candidate in candidates],
        )
        loop._emit(
            "command_done",
            phase=state.phase,
            step=state.step,
            command=action.command,
            exit_code=command_result.exit_code,
            timed_out=command_result.timed_out,
            duration_sec=result.duration_sec,
            candidate_count=len(candidates),
        )
        loop.notebook.record_command(
            phase=state.phase,
            step=state.step,
            command=action.command,
            rationale=action.rationale,
            result=command_result,
            candidate_values=[candidate.value for candidate in candidates],
            environment_issue=issue,
        )
        from .loop import is_passive_inspection_command

        if not is_passive_inspection_command(action.command):
            loop._record_observation_kind(state.last_observation)
        loop._record_command_kind(action.command)
        if candidates:
            state.last_observation += (
                "\n\n"
                + t(loop.language, "flag_candidates")
                + "\n"
                + loop._candidate_summary()
            )
        if abort_for_environment and issue:
            loop.environment_issue_reason = issue
            state.finish_status, state.finish_reason, state.next_node = (
                "environment_error",
                issue,
                "finalize",
            )
        else:
            if issue:
                from .loop import MAX_CONSECUTIVE_ENVIRONMENT_ISSUES

                loop.logger.log(
                    "environment_issue_warning",
                    step=state.step,
                    streak=loop.environment_issue_streak,
                    threshold=MAX_CONSECUTIVE_ENVIRONMENT_ISSUES,
                    reason=issue,
                )
                state.last_observation += "\n\n" + loop._environment_issue_warning(issue)
            state.next_node = "verify"

    def _observe_tool_batch(self, action: CallToolsAction) -> None:
        from .loop import MAX_CONSECUTIVE_ENVIRONMENT_ISSUES, is_passive_inspection_command

        loop, state = self.loop, self.loop.state
        planning = state.phase == "planning"
        candidate_step = -state.step if planning else state.step
        calls_by_id = {call.call_id: call for call in state.last_tool_calls}
        results_by_id = {result.call_id: result for result in state.last_tool_results}
        slots = list(state.pending_tool_slots)
        if not slots and state.last_tool_calls:
            slots = [
                {
                    "index": idx,
                    "tool": call.name,
                    "arguments": call.arguments,
                    "call_id": call.call_id,
                    "skipped": False,
                    "is_command": self._is_valid_command_invocation(call.name, call.arguments)
                    and self._tool_is_allowed("run_command"),
                }
                for idx, call in enumerate(state.last_tool_calls)
            ]
        if not slots:
            raise ValueError("observe checkpoint has no batch tool results")

        total = len(slots)
        per_item_budget = max(2000, MAX_PROMPT_OBSERVATION_CHARS // max(1, total))
        sections: list[str] = []
        history_items: list[dict[str, Any]] = []
        all_candidates: list[Any] = []
        seen_candidates: set[str] = set()
        any_command = False
        has_active = False
        has_passive = False
        abort_issue: str | None = None
        env_warnings: list[str] = []

        for slot in slots:
            index = int(slot.get("index", 0))
            if slot.get("skipped"):
                reason = str(slot.get("reason", "skipped"))
                obs = str(slot.get("observation", ""))
                sections.append(f"[{index + 1}/{total}] {slot['tool']} (skipped: {reason})\n{obs}")
                history_items.append({
                    "tool": slot["tool"],
                    "arguments": slot.get("arguments", {}),
                    "status": "skipped",
                    "reason": reason,
                })
                continue

            call_id = slot["call_id"]
            call = calls_by_id.get(call_id)
            result = results_by_id.get(call_id)
            if call is None or result is None:
                raise ValueError(f"observe checkpoint missing result for batch call {call_id}")
            observe_tool_result(loop, call, result)

            if slot.get("is_command"):
                any_command = True
                command = str(call.arguments.get("command", ""))
                output = result.output
                command_result = CommandResult(
                    command=command,
                    exit_code=output.get("exit_code", 124 if result.status == "timeout" else 1),
                    stdout=output.get("stdout", ""),
                    stderr=output.get("stderr", result.error.message if result.error else ""),
                    duration_sec=result.duration_sec,
                    timed_out=result.status == "timeout",
                    truncated=result.truncated,
                    guard_warnings=output.get("guard_warnings"),
                )
                artifact_suffix = (
                    "\nArtifacts (use read_artifact for full output): "
                    + json.dumps(
                        compact_artifact_refs(result.artifacts),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    if result.artifacts
                    else ""
                )
                cmd_obs = command_result.observation() + artifact_suffix
                issue, abort_for_environment = loop._track_environment_issue(command_result)
                candidates = loop._collect_command_candidates(
                    step=candidate_step,
                    command=command,
                    stdout=command_result.stdout,
                    stderr=command_result.stderr,
                )
                for candidate in candidates:
                    if candidate.normalized_value not in seen_candidates:
                        seen_candidates.add(candidate.normalized_value)
                        all_candidates.append(candidate)
                if not is_passive_inspection_command(command):
                    loop._record_observation_kind(cmd_obs)
                    has_active = True
                else:
                    has_passive = True
                loop.logger.log(
                    "planning_command_result" if planning else "command_result",
                    step=state.step,
                    action={"action": "run_command", "command": command, "rationale": action.rationale},
                    result=command_result,
                    call_id=result.call_id,
                    detected_flags=[candidate.value for candidate in candidates],
                    flag_candidates=[candidate.prompt_dict() for candidate in candidates],
                )
                loop._emit(
                    "command_done",
                    phase=state.phase,
                    step=state.step,
                    command=command,
                    exit_code=command_result.exit_code,
                    timed_out=command_result.timed_out,
                    duration_sec=result.duration_sec,
                    candidate_count=len(candidates),
                )
                loop.notebook.record_command(
                    phase=state.phase,
                    step=state.step,
                    command=command,
                    rationale=action.rationale,
                    result=command_result,
                    candidate_values=[candidate.value for candidate in candidates],
                    environment_issue=issue,
                )
                if abort_for_environment and issue and abort_issue is None:
                    abort_issue = issue
                elif issue:
                    loop.logger.log(
                        "environment_issue_warning",
                        step=state.step,
                        streak=loop.environment_issue_streak,
                        threshold=MAX_CONSECUTIVE_ENVIRONMENT_ISSUES,
                        reason=issue,
                    )
                    env_warnings.append(loop._environment_issue_warning(issue))
                sections.append(
                    f"[{index + 1}/{total}] run_command (call_id={result.call_id}, status={result.status})\n"
                    + prune_observation(cmd_obs, max_chars=per_item_budget)
                )
                history_items.append({
                    "tool": "run_command",
                    "command": command,
                    "call_id": result.call_id,
                    "status": result.status,
                    "exit_code": command_result.exit_code,
                    "timed_out": command_result.timed_out,
                    "artifact_ids": [ref.artifact_id for ref in result.artifacts],
                    "candidate_count": len(candidates),
                })
            else:
                obs_text = result.observation()
                tool_record = {
                    "phase": state.phase,
                    "step": state.step,
                    "action": "call_tool",
                    "tool": call.name,
                    "arguments": call.arguments,
                    "call_id": result.call_id,
                    "status": result.status,
                    "rationale": action.rationale,
                    "artifact_ids": [ref.artifact_id for ref in result.artifacts],
                    "observation_excerpt": self.excerpt(obs_text),
                }
                loop.logger.log("tool_observation", **tool_record)
                loop.notebook.record_tool(
                    phase=state.phase,
                    step=state.step,
                    tool=call.name,
                    rationale=action.rationale,
                    result=result,
                )
                if call.name in {"write_file", "edit_file"} and result.status == "success":
                    has_active = True
                elif call.name in {"list_files", "read_file", "search_files", "read_artifact"}:
                    has_passive = True
                loop._emit(
                    "tool_done",
                    phase=state.phase,
                    step=state.step,
                    tool=call.name,
                    status=result.status,
                )
                sections.append(
                    f"[{index + 1}/{total}] {call.name} (call_id={result.call_id}, status={result.status})\n"
                    + prune_observation(obs_text, max_chars=per_item_budget)
                )
                history_items.append({
                    "tool": call.name,
                    "arguments": call.arguments,
                    "call_id": result.call_id,
                    "status": result.status,
                    "artifact_ids": [ref.artifact_id for ref in result.artifacts],
                })

        if has_active:
            loop.passive_inspection_streak = 0
        elif has_passive:
            loop.passive_inspection_streak += 1

        combined = "\n\n".join(sections)
        if all_candidates:
            combined += (
                "\n\n"
                + t(loop.language, "flag_candidates")
                + "\n"
                + loop._candidate_summary()
            )
        for warning in env_warnings:
            combined += "\n\n" + warning

        state.last_observation = combined
        state.validation_candidates = [candidate.normalized_value for candidate in all_candidates]
        state.pending_tool_slots = []
        batch_record: dict[str, Any] = {
            "phase": state.phase,
            "step": state.step,
            "action": "call_tools",
            "rationale": action.rationale,
            "calls": history_items,
            "observation_excerpt": self.excerpt(combined),
        }
        if planning:
            batch_record["planning_step"] = state.step
        self.append_history(batch_record)

        if abort_issue:
            loop.environment_issue_reason = abort_issue
            state.finish_status, state.finish_reason, state.next_node = (
                "environment_error",
                abort_issue,
                "finalize",
            )
        elif any_command:
            state.next_node = "verify"
        else:
            state.next_node = "context"

    def excerpt(self, text: str) -> str:
        from .loop import _observation_excerpt

        return _observation_excerpt(text)

    def verify(self) -> None:
        loop, state, action = self.loop, self.loop.state, self.action()
        candidates = [
            candidate
            for candidate in loop.candidates.all
            if candidate.normalized_value in state.validation_candidates
        ]
        submitted = isinstance(action, SubmitFlagAction)
        history = state.history
        if submitted:
            history = history + [
                {
                    "step": state.step,
                    "action": "submit_flag",
                    "candidate": candidates[0].prompt_dict() if candidates else None,
                    "rationale": action.rationale,
                }
            ]
        accepted = loop.candidates.accepted_candidate()
        if accepted is None:
            accepted = loop._try_validate_candidates(
                candidates=candidates,
                history=history,
                last_observation=state.last_observation,
                allow_submit_only=submitted,
            )
        if accepted:
            if state.phase == "planning":
                state.pending_plan = asdict(loop._planning_found_candidate_plan())
                state.next_node = "plan"
            else:
                self.complete(
                    loop._candidate_success(
                        accepted,
                        self.message(
                            f"Accepted verified flag candidate at step {state.step}.",
                            f"第 {state.step} 步已接受经过校验的 flag 候选。",
                        ),
                    )
                )
            return
        if submitted:
            state.last_observation = self.message(
                "The submitted flag has been recorded as a candidate, but it is not accepted from model submission alone. Provide independent evidence: target output, a verification script, re-encryption check, oracle acceptance, or a sole final command output.",
                "提交的 flag 已记录为候选，但不能仅凭模型提交就接受。请继续提供独立证据：目标输出、验证脚本、重新加密校验、oracle 接受结果，或单独的最终命令输出。",
            )
            state.history.append(
                {
                    "step": state.step,
                    "action": "submit_flag",
                    "accepted": False,
                    "candidate": candidates[0].prompt_dict() if candidates else None,
                    "rationale": action.rationale,
                }
            )
        state.next_node = "context"

    def fallback(self, reason: str) -> None:
        state = self.loop.state
        state.pending_plan = asdict(
            self.loop._fallback_plan(state.planning_history, reason)
        )
        state.next_node = "plan"

    def plan(self) -> None:
        from .loop import PlanResult

        loop, state = self.loop, self.loop.state
        if state.pending_plan is None:
            raise ValueError("plan checkpoint has no pending plan")
        plan = PlanResult(**state.pending_plan)
        loop.current_plan = plan
        loop.logger.write_plan(plan.to_markdown(loop.language))
        planning = state.phase == "planning"
        loop.logger.log(
            "plan_set" if planning else "plan_updated_during_solve",
            step=state.step,
            plan=plan,
        )
        loop.notebook.record_plan(plan)
        state.history.append(
            {
                "phase": state.phase,
                "step": state.step,
                "action": "set_plan",
                "summary": plan.summary,
                "chosen_strategy": plan.chosen_strategy,
                "steps": plan.steps,
                "alternatives": plan.alternatives,
            }
        )
        if loop.on_plan:
            loop.on_plan(plan)
        if planning:
            loop._emit("plan_ready", phase="planning", step=state.step)
            if accepted := loop.candidates.accepted_candidate():
                self.complete(
                    loop._candidate_success(
                        accepted,
                        self.message(
                            "Accepted high-confidence flag candidate during planning.",
                            "规划阶段已接受高置信度 flag 候选。",
                        ),
                    )
                )
                return
            state.phase = "solve"
            state.step = 0
        else:
            state.last_observation = self.message(
                "Plan was updated during solve. Continue by executing the highest-priority concrete step.",
                "解题过程中计划已更新。继续执行优先级最高的具体步骤。",
            )
        state.pending_plan = None
        state.next_node = "context"

    def finalize(self) -> None:
        from .loop import SolveResult

        loop, state = self.loop, self.loop.state
        status, reason = (
            state.finish_status or "error",
            state.finish_reason or "Run ended.",
        )
        model_finish = (
            state.pending_action is not None
            and state.pending_action.get("action") == "finish"
        )
        if status != "environment_error" and (status != "error" or model_finish):
            if resolution := loop._try_resolve_candidates(
                history=state.history,
                last_observation=state.last_observation,
                reason=reason,
            ):
                self.complete(resolution)
                return
        loop.logger.log(
            "environment_issue" if status == "environment_error" else "finished",
            step=state.step,
            status=status,
            reason=reason,
        )
        loop.logger.write_summary(status, reason, language=loop.language)
        loop.notebook.record_finish(status, reason)
        self.complete(SolveResult(status, loop.logger.run_dir, reason=reason))

    def complete(self, result: SolveResult) -> None:
        state = self.loop.state
        state.status, state.flag, state.stop_reason = (
            result.status,
            result.flag,
            result.reason,
        )
        state.phase, state.next_node = "finished", "end"
