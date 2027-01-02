from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from pydantic import ValidationError

from .actions import (
    CallToolAction,
    CallToolsAction,
    FinishAction,
    RunCommandAction,
    SetPlanAction,
    SubmitFlagAction,
    parse_action,
)
from .artifact_store import ArtifactStore
from .candidates import (
    FINAL_ACCEPT_CONFIDENCE,
    FlagCandidate,
    FlagCandidateStore,
    candidate_is_finalizable,
)
from .config import Language
from .environment import (
    command_mentions_target,
    detect_environment_issue,
    extract_targets_from_challenge,
)
from .executor import DockerExecutor
from .flag import matches_flag
from .i18n import plan_markdown, t
from .llm import LLMClient
from .logger import RunLogger
from .knowledge import KnowledgeStore
from .knowledge_tools import register_knowledge_tools
from .model_interface import is_retryable_model_error
from .notebook import NOTEBOOK_FILENAME, Notebook
from .prompt import (
    PromptBuilder,
    build_candidate_adjudication_messages,
    build_candidate_validation_messages,
    build_repair_messages,
)
from .schema import Challenge
from .state import RunState
from .tool_protocol import compact_artifact_refs
from .tools import ToolRegistry
from .task_context import memory_manager
from .validation import CandidateValidationResult, parse_candidate_validation

DEFAULT_PLANNING_STEPS = 0
MAX_EXACT_COMMAND_REPEATS = 2
MAX_PASSIVE_INSPECTION_STREAK = 8
MAX_LIVE_PROTOCOL_PASSIVE_STREAK = 2
MAX_CONSECUTIVE_ENVIRONMENT_ISSUES = 3
_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_VISIBLE_TEXT_RE = re.compile(r"[\w\u3400-\u9fff]", re.UNICODE)


@dataclass
class SolveResult:
    status: str
    run_dir: Path
    flag: str | None = None
    reason: str | None = None


@dataclass
class PlanResult:
    summary: str
    chosen_strategy: str
    steps: list[str]
    alternatives: list[str]
    rationale: str = ""
    fallback: bool = False

    def to_markdown(self, language: Language = "en") -> str:
        return plan_markdown(
            language,
            summary=self.summary,
            chosen_strategy=self.chosen_strategy,
            steps=self.steps,
            alternatives=self.alternatives,
            rationale=self.rationale,
            fallback=self.fallback,
        )


class AgentLoop:
    def __init__(
        self,
        *,
        challenge: Challenge,
        challenge_dir: Path,
        llm: LLMClient,
        executor: DockerExecutor,
        logger: RunLogger | None = None,
        planning_steps: int = DEFAULT_PLANNING_STEPS,
        on_plan: Callable[[PlanResult], None] | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        language: Language = "en",
        resume: bool = False,
        source_schema_path: Path | None = None,
    ) -> None:
        if resume and logger is None:
            raise ValueError("resume requires a RunLogger for an existing run")
        self.resume = resume
        self.source_schema_path = source_schema_path
        self.challenge = challenge
        self.challenge_dir = challenge_dir.resolve()
        self.llm = llm
        self.executor = executor
        self.logger = logger or RunLogger.create(self.challenge_dir)
        run_id = uuid4().hex
        self.state = RunState(
            run_id=run_id,
            workspace_id=f"{run_id}:work",
            challenge=self.challenge.as_prompt_dict(),
        )
        self.artifact_store = ArtifactStore(self.logger.run_dir)
        self.tools = ToolRegistry(
            executor=self.executor,
            work_dir=self.logger.work_dir,
            artifact_store=self.artifact_store,
            remote=self.challenge.remote,
            timeout_sec=self.challenge.limits.command_timeout_sec,
            max_output_chars=self.challenge.limits.max_output_chars,
        )
        self.knowledge = KnowledgeStore(self.logger.run_dir / "knowledge.sqlite")
        register_knowledge_tools(
            self.tools, self.knowledge, lambda: memory_manager(self), lambda: self.state.step,
        )
        self.prompt_builder = PromptBuilder()
        self.candidates = FlagCandidateStore(self.challenge.flag_regex, category=self.challenge.category)
        self.planning_steps = planning_steps
        self.on_plan = on_plan
        self.on_event = on_event
        self.language = language
        self.command_counts = self.state.command_counts
        self.repeated_command_skips = 0
        self.passive_inspection_streak = 0
        self.live_protocol_seen = False
        self.validated_candidate_revisions: set[tuple[str, int]] = set()
        # Opening a resumable run must not rewrite shared notes before its
        # environment has been validated and its run lock acquired.
        self.notebook = Notebook(self.challenge_dir / NOTEBOOK_FILENAME, self.challenge, self.language)
        self.environment_issue_streak = 0
        self.environment_issue_reason: str | None = None
        self.current_plan: PlanResult | None = None

    def _emit(self, event: str, **payload: Any) -> None:
        if self.on_event:
            self.on_event(event, payload)

    def _record_llm_usage(self, purpose: str, *, step: int | None = None) -> None:
        usage = getattr(self.llm, "last_usage", None)
        if not isinstance(usage, dict) or not usage:
            return
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
        cache_hit = int(usage.get("cache_hit_tokens", 0) or 0)
        cache_miss = int(usage.get("cache_miss_tokens", max(0, prompt_tokens - cache_hit)) or 0)
        reasoning_tokens = int(usage.get("reasoning_tokens", 0) or 0)
        hit_rate = round(cache_hit / prompt_tokens, 4) if prompt_tokens > 0 else 0.0

        totals = self.state.token_usage
        totals["calls"] = int(totals.get("calls", 0)) + 1
        totals["prompt_tokens"] = int(totals.get("prompt_tokens", 0)) + prompt_tokens
        totals["completion_tokens"] = int(totals.get("completion_tokens", 0)) + completion_tokens
        totals["total_tokens"] = int(totals.get("total_tokens", 0)) + total_tokens
        totals["cache_hit_tokens"] = int(totals.get("cache_hit_tokens", 0)) + cache_hit
        totals["cache_miss_tokens"] = int(totals.get("cache_miss_tokens", 0)) + cache_miss
        totals["reasoning_tokens"] = int(totals.get("reasoning_tokens", 0)) + reasoning_tokens

        self.logger.log(
            "llm_usage",
            purpose=purpose,
            step=self.state.step if step is None else step,
            model=self.challenge.model.api_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cache_hit_tokens=cache_hit,
            cache_miss_tokens=cache_miss,
            cache_hit_rate=hit_rate,
            reasoning_tokens=reasoning_tokens,
        )

    def run(self) -> SolveResult:
        """Execute or resume the durable graph; snapshots are inspection copies."""
        from .graph_runtime import GraphRuntime

        return GraphRuntime(self).run()

    def _hydrate_state(self, payload: dict[str, Any]) -> None:
        self.state = RunState.model_validate(payload)
        self.current_plan = PlanResult(**self.state.plan) if self.state.plan else None
        self.candidates.restore(self.state.candidates)
        self.command_counts = self.state.command_counts
        self.repeated_command_skips = self.state.repeated_command_skips
        self.passive_inspection_streak = self.state.passive_inspection_streak
        self.live_protocol_seen = self.state.live_protocol_seen
        self.validated_candidate_revisions = set(self.state.validated_candidate_revisions)
        self.environment_issue_streak = self.state.environment_issue_streak
        self.environment_issue_reason = self.state.environment_issue_reason

    def _save_state(self) -> None:
        self.state.plan = asdict(self.current_plan) if self.current_plan else None
        self.state.candidates = self.candidates.snapshot()
        self.state.repeated_command_skips = self.repeated_command_skips
        self.state.passive_inspection_streak = self.passive_inspection_streak
        self.state.live_protocol_seen = self.live_protocol_seen
        self.state.validated_candidate_revisions = sorted(self.validated_candidate_revisions)
        self.state.environment_issue_streak = self.environment_issue_streak
        self.state.environment_issue_reason = self.environment_issue_reason
        self.state.save(self.logger.state_path)

    def _tool_references(self) -> str:
        result = self.state.last_tool_result
        if result is None or not result.artifacts:
            return ""
        return "\nArtifacts (use read_artifact for full output): " + json.dumps(
            compact_artifact_refs(result.artifacts), ensure_ascii=False, separators=(",", ":")
        )

    @staticmethod
    def _legacy_command_action(action: Any) -> Any:
        # Normalize single-call call_tools to the single-tool path so existing
        # single-call behaviors and anti-loop policies apply uniformly.
        if isinstance(action, CallToolsAction) and len(action.calls) == 1:
            only = action.calls[0]
            action = CallToolAction(
                action="call_tool",
                tool=only.tool,
                arguments=only.arguments,
                rationale=action.rationale,
            )
        # Valid command calls retain the existing candidate/anti-loop policies.
        # Invalid arguments go through the registry to get a structured error.
        if (
            isinstance(action, CallToolAction)
            and action.tool == "run_command"
            and set(action.arguments) == {"command"}
            and isinstance(action.arguments["command"], str)
            and action.arguments["command"]
        ):
            return RunCommandAction(action="run_command", command=action.arguments["command"], rationale=action.rationale)
        return action

    def _fallback_plan(self, planning_history: list[dict[str, Any]], rationale: str) -> PlanResult:
        inspected = [item.get("command", "") for item in planning_history if item.get("command")]
        if self.language == "zh":
            alternatives = [
                "本地附件初步分析",
                "如果题目提供远程信息，则探测远程协议",
                "基于题目类别和元数据编写专项解题脚本",
            ]
        else:
            alternatives = [
                "Local artifact triage",
                "Remote protocol probing if a remote is declared",
                "Category-specific solve script based on challenge metadata",
            ]
        if self.challenge.category.value != "unknown":
            alternatives.insert(
                0,
                _message(
                    self.language,
                    en=f"{self.challenge.category.value} playbook",
                    zh=f"{self.challenge.category.value} 类题目 playbook",
                ),
            )
        if self.language == "zh":
            steps = [
                "使用规划历史里最强的线索，选择第一个具体解题路径。",
                "把重复的手工操作整理成 /work/solve.py 或 /work/exploit.py。",
                "将每个有希望的输出交给 flag 候选系统检查。",
                "同一假设连续两次失败后及时切换方向。",
            ]
            summary = "利用规划观察结果，从最有希望的类别专项路径开始。"
        else:
            steps = [
                "Use the strongest clue from planning history to choose the first concrete solve path.",
                "Turn repeated manual work into /work/solve.py or /work/exploit.py.",
                "Check every promising output against the flag candidate system.",
                "Pivot after two failed attempts on the same hypothesis.",
            ]
            summary = "Use planning observations to start the most promising category-specific path."
        if inspected:
            summary = _message(
                self.language,
                en=f"Planning inspected {len(inspected)} command result(s); start from the best-supported hypothesis.",
                zh=f"规划阶段已检查 {len(inspected)} 个命令结果；从证据最充分的假设开始。",
            )
        return PlanResult(
            summary=summary,
            chosen_strategy=_message(
                self.language,
                en="Proceed with evidence-driven solve loop using the current observations.",
                zh="基于当前观察结果，进入证据驱动的自动解题循环。",
            ),
            steps=steps,
            alternatives=alternatives,
            rationale=rationale,
            fallback=True,
        )

    def _record_command(self, command: str) -> None:
        fingerprint = _command_fingerprint(command)
        self.command_counts[fingerprint] = self.command_counts.get(fingerprint, 0) + 1

    def _record_command_kind(self, command: str) -> None:
        if is_passive_inspection_command(command):
            self.passive_inspection_streak += 1
        else:
            self.passive_inspection_streak = 0

    def _record_observation_kind(self, observation: str) -> None:
        if has_live_protocol_observation(observation):
            self.live_protocol_seen = True

    def _passive_inspection_limit_observation(self, command: str) -> str | None:
        if not is_passive_inspection_command(command):
            return None
        if (
            self.live_protocol_seen
            and self.passive_inspection_streak >= MAX_LIVE_PROTOCOL_PASSIVE_STREAK
        ):
            return _message(
                self.language,
                en=(
                    "A live protocol transcript has already been observed. Stop broad "
                    "source rereads and use the captured identifiers/messages to update "
                    "the interaction script, keep reading asynchronous responses, or test "
                    "one protocol hypothesis."
                ),
                zh=(
                    "已经观察到 live protocol transcript。请停止泛读源码，改用已捕获的"
                    "标识符和消息更新交互脚本，继续读取异步响应，或测试一个协议假设。"
                ),
            )
        if self.passive_inspection_streak < MAX_PASSIVE_INSPECTION_STREAK:
            return None
        return _message(
            self.language,
            en=(
                "The last several commands were passive source/file inspection. "
                "Stop rereading the same surface. Use the existing observations "
                "and active plan to write or run a concrete script, connect to the "
                "service, test a hypothesis, or produce a focused verifier. If one "
                "specific line range is truly missing, explain why it changes the "
                "next implementation step."
            ),
            zh=(
                "最近连续多条命令都只是被动阅读源码或文件。请停止重复阅读同一层信息。"
                "使用已有观察和当前计划，改为编写或运行具体脚本、连接服务、验证假设，"
                "或产出聚焦的校验命令。如果确实缺某个特定行范围，请说明它为什么会"
                "改变下一步实现。"
            ),
        )

    def _repeated_command_observation(self, command: str) -> str | None:
        fingerprint = _command_fingerprint(command)
        count = self.command_counts.get(fingerprint, 0)
        if count < MAX_EXACT_COMMAND_REPEATS:
            return None
        return _message(
            self.language,
            en=(
                "This exact command has already been run twice. Do not repeat it; "
                "use the existing observations, inspect a different file/range, "
                "write a verifier, or pivot to another hypothesis."
            ),
            zh=(
                "这条完全相同的命令已经运行过两次。不要重复执行；请使用已有观察结果，"
                "改查不同文件或不同范围，编写验证脚本，或切换到其他假设。"
            ),
        )

    def _planning_found_candidate_plan(self) -> PlanResult:
        return PlanResult(
            summary=_message(
                self.language,
                en="Planning found a high-confidence flag candidate.",
                zh="规划阶段找到了高置信度 flag 候选。",
            ),
            chosen_strategy=_message(
                self.language,
                en="Accept the verified candidate and finish.",
                zh="接受已验证的候选并结束。",
            ),
            steps=[
                _message(
                    self.language,
                    en="Record the candidate as the final flag.",
                    zh="将该候选记录为最终 flag。",
                )
            ],
            alternatives=[
                _message(
                    self.language,
                    en="Continue deeper analysis if the candidate is later rejected.",
                    zh="如果候选后续被拒绝，再继续深入分析。",
                )
            ],
            rationale=_message(
                self.language,
                en="A command run during planning produced strong flag evidence.",
                zh="规划阶段运行的命令产生了强 flag 证据。",
            ),
        )

    def _planning_submitted_candidate_plan(self, rationale: str) -> PlanResult:
        return PlanResult(
            summary=_message(
                self.language,
                en="Planning received a high-confidence submitted flag candidate.",
                zh="规划阶段收到了高置信度提交型 flag 候选。",
            ),
            chosen_strategy=_message(
                self.language,
                en="Accept the submitted candidate and finish.",
                zh="接受提交的候选并结束。",
            ),
            steps=[
                _message(
                    self.language,
                    en="Record the candidate as the final flag.",
                    zh="将该候选记录为最终 flag。",
                )
            ],
            alternatives=[
                _message(
                    self.language,
                    en="Continue if the candidate is later rejected.",
                    zh="如果候选后续被拒绝，再继续分析。",
                )
            ],
            rationale=rationale,
        )

    def _repair_action(
        self,
        response: str,
        error: str,
        schema_hint: str | None = None,
    ) -> CallToolAction | CallToolsAction | RunCommandAction | SubmitFlagAction | FinishAction | SetPlanAction | None:
        repair_response = self.llm.complete(
            build_repair_messages(
                response,
                error,
                schema_hint=schema_hint,
                language=self.language,
            ),
            model=self.challenge.model.api_model,
            reasoning_effort=self.challenge.model.reasoning_effort,
            temperature=0.0,
        )
        self._record_llm_usage("repair")
        self.logger.log("repair_response", response=repair_response)
        try:
            action = parse_action(repair_response)
        except (ValueError, ValidationError):
            return None
        if language_error := self._action_language_error(action):
            self.logger.log(
                "repair_language_validation_failed",
                error=language_error,
                response=repair_response,
            )
            return None
        return action

    def _repair_language_if_needed(
        self,
        response: str,
        action: CallToolAction | CallToolsAction | RunCommandAction | SubmitFlagAction | FinishAction | SetPlanAction,
        schema_hint: str | None = None,
    ) -> CallToolAction | CallToolsAction | RunCommandAction | SubmitFlagAction | FinishAction | SetPlanAction | None:
        language_error = self._action_language_error(action)
        if not language_error:
            return action
        self.logger.log("language_validation_failed", error=language_error, response=response)
        return self._repair_action(response, language_error, schema_hint=schema_hint)

    def _action_language_error(
        self,
        action: CallToolAction | CallToolsAction | RunCommandAction | SubmitFlagAction | FinishAction | SetPlanAction,
    ) -> str | None:
        fields = _natural_language_fields(action)
        if not fields:
            return None
        if self.language == "en":
            if any(_CJK_RE.search(field) for field in fields):
                return (
                    "Language mismatch: every natural-language field must be English. "
                    "Keep commands, code, paths, and flag values unchanged."
                )
            return None

        offenders: list[str] = []
        for field in fields:
            if _CJK_RE.search(field):
                continue
            if _VISIBLE_TEXT_RE.search(field):
                offenders.append(field)
        if offenders:
            return (
                "语言不一致：所有自然语言字段必须使用简体中文。"
                "命令、代码、路径和 flag 值保持原样。"
            )
        return None

    def _collect_command_candidates(
        self,
        *,
        step: int,
        command: str,
        stdout: str,
        stderr: str,
    ) -> list[FlagCandidate]:
        candidates: list[FlagCandidate] = []
        candidates.extend(
            self.candidates.add_from_text(
                stdout,
                source="stdout",
                step=step,
                command=command,
            )
        )
        candidates.extend(
            self.candidates.add_from_text(
                stderr,
                source="stderr",
                step=step,
                command=command,
            )
        )
        seen: set[str] = set()
        unique: list[FlagCandidate] = []
        for candidate in candidates:
            if candidate.normalized_value in seen:
                continue
            seen.add(candidate.normalized_value)
            unique.append(candidate)
            self.logger.log_candidate(candidate)
            self.logger.log("flag_candidate", step=step, candidate=candidate)
        return unique

    def _candidate_summary(self) -> str:
        lines = []
        for candidate in self.candidates.visible():
            lines.append(
                "- "
                f"{candidate.value} "
                f"(confidence={candidate.confidence}, status={candidate.status}, "
                f"source={candidate.source}, seen={candidate.seen_count})"
            )
        return "\n".join(lines)

    def _try_validate_candidates(
        self,
        *,
        candidates: list[FlagCandidate],
        history: list[dict[str, Any]],
        last_observation: str,
        allow_submit_only: bool = False,
    ) -> FlagCandidate | None:
        ordered = sorted(
            candidates,
            key=lambda candidate: (
                candidate.confidence,
                candidate.seen_count,
                candidate.first_seen_step,
            ),
            reverse=True,
        )
        for candidate in ordered:
            revision_key = (candidate.normalized_value, candidate.revision)
            if revision_key in self.validated_candidate_revisions:
                continue
            if not allow_submit_only and not any(source != "submit_flag" for source in candidate.sources):
                continue
            validation = self._validate_candidate(
                candidate=candidate,
                history=history,
                last_observation=last_observation,
            )
            if validation is None:
                continue
            self.validated_candidate_revisions.add(revision_key)
            if validation.verdict == "trusted" and validation.confidence >= 75:
                accepted = self.candidates.mark_accepted(
                    candidate.value,
                    _message(
                        self.language,
                        en=f"accepted by candidate validator: {validation.rationale}",
                        zh=f"由候选校验 agent 接受：{validation.rationale}",
                    ),
                )
                if accepted:
                    self.logger.log_candidate(accepted, event="candidate_validated")
                    return accepted
            if validation.verdict == "decoy" and validation.confidence >= 85:
                rejected = self.candidates.mark_rejected(
                    candidate.value,
                    _message(
                        self.language,
                        en=f"rejected by candidate validator: {validation.rationale}",
                        zh=f"由候选校验 agent 拒绝：{validation.rationale}",
                    ),
                )
                if rejected:
                    self.logger.log_candidate(rejected, event="candidate_rejected")
        return None

    def _validate_candidate(
        self,
        *,
        candidate: FlagCandidate,
        history: list[dict[str, Any]],
        last_observation: str,
    ) -> CandidateValidationResult | None:
        try:
            response = self.llm.complete(
                build_candidate_validation_messages(
                    challenge=self.challenge,
                    candidate=candidate.prompt_dict(),
                    candidates=self.candidates.prompt_items(),
                    history=history,
                    last_observation=last_observation,
                    language=self.language,
                ),
                model=self.challenge.model.api_model,
                reasoning_effort=self.challenge.model.reasoning_effort,
                temperature=0.0,
            )
            self._record_llm_usage("candidate_validation")
        except Exception as exc:
            self.logger.log(
                "candidate_validation_failed",
                candidate=candidate.prompt_dict(),
                error=str(exc),
            )
            if isinstance(exc, (TimeoutError, ConnectionError)) or is_retryable_model_error(exc):
                raise
            return None
        self.logger.log(
            "candidate_validation_response",
            candidate=candidate.prompt_dict(),
            response=response,
        )
        try:
            validation = parse_candidate_validation(response)
        except (ValueError, ValidationError) as exc:
            self.logger.log(
                "candidate_validation_failed",
                candidate=candidate.prompt_dict(),
                error=str(exc),
            )
            return None
        self.logger.log(
            "candidate_validation_result",
            candidate=candidate.prompt_dict(),
            validation=validation.model_dump(),
        )
        self.notebook.record_candidate_validation(
            flag=candidate.value,
            verdict=validation.verdict,
            confidence=validation.confidence,
            rationale=validation.rationale,
        )
        return validation

    def _try_resolve_candidates(
        self,
        *,
        history: list[dict[str, Any]],
        last_observation: str,
        reason: str,
    ) -> SolveResult | None:
        if accepted := self.candidates.accepted_candidate():
            return self._candidate_success(accepted, reason)

        best = self.candidates.best_candidate()
        if not best:
            return None

        ordered = sorted(
            self.candidates.visible(),
            key=lambda candidate: candidate.confidence,
            reverse=True,
        )
        second_score = ordered[1].confidence if len(ordered) > 1 else -1
        if (
            best.confidence >= FINAL_ACCEPT_CONFIDENCE
            and best.confidence - second_score >= 10
            and candidate_is_finalizable(best)
        ):
            self.candidates.mark_accepted(
                best.value,
                _message(
                    self.language,
                    en="accepted as strongest candidate at final resolution",
                    zh="在最终判定中作为最强候选被接受",
                ),
            )
            self.logger.log_candidate(best, event="candidate_accepted")
            return self._candidate_success(best, reason)

        try:
            response = self.llm.complete(
                build_candidate_adjudication_messages(
                    challenge=self.challenge,
                    candidates=self.candidates.prompt_items(),
                    history=history,
                    last_observation=last_observation,
                    language=self.language,
                ),
                model=self.challenge.model.api_model,
                reasoning_effort=self.challenge.model.reasoning_effort,
                temperature=0.0,
            )
            self._record_llm_usage("candidate_adjudication")
        except Exception as exc:
            self.logger.log("candidate_adjudication_failed", error=str(exc))
            if isinstance(exc, (TimeoutError, ConnectionError)) or is_retryable_model_error(exc):
                raise
            return None
        self.logger.log("candidate_adjudication_response", response=response)
        try:
            action = parse_action(response)
        except (ValueError, ValidationError) as exc:
            self.logger.log("candidate_adjudication_failed", error=str(exc))
            return None
        action = self._repair_language_if_needed(response, action)
        if action is None:
            self.logger.log("candidate_adjudication_language_failed")
            return None

        if isinstance(action, SubmitFlagAction):
            normalized = action.flag.strip().strip("`'\"")
            if (
                self.candidates.has_candidate(normalized)
                and matches_flag(normalized, self.challenge.flag_regex)
            ):
                target = next(
                    (
                        item
                        for item in self.candidates.visible()
                        if item.normalized_value == normalized
                    ),
                    None,
                )
                if target is None or not candidate_is_finalizable(target):
                    self.logger.log(
                        "candidate_adjudication_rejected",
                        submitted=action.flag,
                        reason=_message(
                            self.language,
                            en="candidate lacks independent finalizable evidence",
                            zh="候选缺少可最终确认的独立证据",
                        ),
                    )
                    return None
                candidate = self.candidates.mark_accepted(
                    normalized,
                    _message(
                        self.language,
                        en="accepted by final candidate adjudication",
                        zh="由最终候选裁判接受",
                    ),
                )
                if candidate:
                    self.logger.log_candidate(candidate, event="candidate_accepted")
                    return self._candidate_success(candidate, reason)
            self.logger.log(
                "candidate_adjudication_rejected",
                submitted=action.flag,
                reason=_message(
                    self.language,
                    en="adjudicator submitted a value outside the candidate set or invalid pattern",
                    zh="裁判提交了候选集合之外的值，或该值不符合 flag 模式",
                ),
            )
        return None

    def _candidate_success(self, candidate: FlagCandidate, details: str) -> SolveResult:
        self.logger.log_candidate(candidate, event="candidate_accepted")
        return self._success(candidate.value, details)

    def _detect_environment_issue(self, result: Any) -> str | None:
        issue = detect_environment_issue(result, self.challenge)
        if issue is None:
            return None
        target_text = f" ({issue.target})" if issue.target else ""
        return _message(
            self.language,
            en=(
                f"Possible challenge environment problem{target_text}: {issue.reason}. "
                "Check or restart the remote environment, update challenge.yml with the "
                "new address if it changed, then run solve again. Notebook targets from "
                "older runs are not authoritative."
            ),
            zh=(
                f"题目环境可能异常{target_text}：{issue.reason}。请检查或重启远程环境；"
                "如果地址变化，请先更新 challenge.yml 后再重新运行 solve。旧笔记里的"
                "历史地址不会作为当前目标。"
            ),
        )

    def _track_environment_issue(self, result: Any) -> tuple[str | None, bool]:
        issue = self._detect_environment_issue(result)
        if issue is not None:
            self.environment_issue_streak += 1
            return issue, self.environment_issue_streak >= MAX_CONSECUTIVE_ENVIRONMENT_ISSUES
        targets = extract_targets_from_challenge(self.challenge)
        if targets and command_mentions_target(getattr(result, "command", ""), targets):
            self.environment_issue_streak = 0
        return None, False

    def _environment_issue_warning(self, issue: str) -> str:
        remaining = max(0, MAX_CONSECUTIVE_ENVIRONMENT_ISSUES - self.environment_issue_streak)
        return _message(
            self.language,
            en=(
                f"Remote target issue observed ({self.environment_issue_streak}/"
                f"{MAX_CONSECUTIVE_ENVIRONMENT_ISSUES}): {issue} "
                "This may be transient (for example a crash, reset, or rate limit); "
                "retry or adjust the probe/script. The run will stop with "
                f"environment_error after {remaining} more consecutive remote failure(s)."
            ),
            zh=(
                f"检测到远程目标异常（{self.environment_issue_streak}/"
                f"{MAX_CONSECUTIVE_ENVIRONMENT_ISSUES}）：{issue}"
                "这可能是偶发断连、服务端崩溃或限流导致；请调整脚本或重新探测。"
                f"若再连续失败 {remaining} 次，本次运行将以 environment_error 终止。"
            ),
        )

    def _environment_issue(self, reason: str) -> SolveResult:
        self.logger.log("environment_issue", reason=reason)
        self.logger.write_summary("environment_error", reason, language=self.language)
        self.notebook.record_finish("environment_error", reason)
        return SolveResult("environment_error", self.logger.run_dir, reason=reason)

    def _success(self, flag: str, details: str) -> SolveResult:
        self.logger.write_final_flag(flag)
        candidate_text = ""
        if self.candidates.visible():
            rendered = "\n".join(
                f"- `{candidate.value}` confidence={candidate.confidence} "
                f"status={candidate.status} source={candidate.source} "
                f"seen={candidate.seen_count}"
                for candidate in self.candidates.visible()
            )
            candidate_text = f"\n\n## {t(self.language, 'summary_flag_candidates_heading')}\n\n{rendered}"
        self.logger.write_summary(
            "success",
            f"{details}\n\nFlag: `{flag}`{candidate_text}",
            language=self.language,
        )
        self.logger.log("success", flag=flag, details=details)
        self.notebook.record_finish("success", f"{details}\nFlag: {flag}")
        return SolveResult("success", self.logger.run_dir, flag=flag, reason=details)


def plan_from_action(action: SetPlanAction) -> PlanResult:
    return PlanResult(
        summary=action.summary,
        chosen_strategy=action.chosen_strategy,
        steps=action.steps,
        alternatives=action.alternatives,
        rationale=action.rationale,
    )


def _natural_language_fields(
    action: CallToolAction | CallToolsAction | RunCommandAction | SubmitFlagAction | FinishAction | SetPlanAction,
) -> list[str]:
    fields: list[str] = []
    if isinstance(action, SetPlanAction):
        fields.extend([action.summary, action.chosen_strategy, action.rationale])
        fields.extend(action.steps)
        fields.extend(action.alternatives)
    elif isinstance(action, (CallToolAction, CallToolsAction, RunCommandAction, SubmitFlagAction, FinishAction)):
        fields.append(action.rationale)
    return [field.strip() for field in fields if field and field.strip()]


def _message(language: Language, *, en: str, zh: str) -> str:
    return zh if language == "zh" else en


def _observation_excerpt(observation: str, max_chars: int = 1600) -> str:
    observation = observation.strip()
    if len(observation) <= max_chars:
        return observation
    head = observation[: max_chars // 2].rstrip()
    tail = observation[-max_chars // 2 :].lstrip()
    return f"{head}\n...[truncated]...\n{tail}"


def _command_fingerprint(command: str) -> str:
    return " ".join(command.split())


def is_passive_inspection_command(command: str) -> bool:
    lower = command.lower()
    active_markers = (
        "cat >",
        "tee ",
        "> /work/",
        "python3 solve",
        "python solve",
        "cargo run",
        "cargo build",
        "ncat",
        " nc ",
        "openssl s_client",
        "socket.",
        "pwntools",
        "requests.",
        "pip install",
        "python3 -m venv",
        "curl -ssl",
    )
    if any(marker in lower for marker in active_markers):
        return False
    passive_markers = (
        "sed -n",
        "nl -ba",
        "grep -r",
        "rg ",
        "find ",
        "strings ",
        "file ",
        "readelf ",
        "objdump ",
        "head ",
        "cat ",
        ".read_text",
    )
    if not any(marker in lower for marker in passive_markers):
        return False
    source_markers = (
        ".rs",
        ".py",
        ".c",
        ".h",
        ".cpp",
        ".go",
        ".js",
        ".ts",
        ".java",
        ".php",
        "cargo.toml",
        "dockerfile",
        "challenge.yml",
        "src/",
        "common/",
        "client/",
        "network/",
        "orchestrator/",
    )
    return any(marker in lower for marker in source_markers)


def has_live_protocol_observation(observation: str) -> bool:
    lower = observation.lower()
    markers = (
        "what do you do?",
        "msgfrom ",
        "welcome\n",
        "joined ",
        "users ",
        "ack\n",
        "solution? correct",
    )
    return any(marker in lower for marker in markers)
