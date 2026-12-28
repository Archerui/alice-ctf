from pathlib import Path

from alice_ctf.actions import RunCommandAction, SetPlanAction
from alice_ctf.executor import CommandResult
from alice_ctf.llm import StaticLLMClient
from alice_ctf.loop import AgentLoop, PlanResult
from alice_ctf.schema import Challenge


class FakeExecutor:
    def run(self, *args, **kwargs) -> CommandResult:
        return CommandResult(
            command="true",
            exit_code=0,
            stdout="",
            stderr="",
            duration_sec=0.01,
        )


def test_plan_markdown_uses_selected_language() -> None:
    plan = PlanResult(
        summary="检查附件并优先验证已知线索。",
        chosen_strategy="先做本地分析。",
        steps=["列出文件。"],
        alternatives=["远程探测。"],
        rationale="规划阶段信息足够。",
    )

    assert "# alice 计划" in plan.to_markdown("zh")
    assert "选定策略：" in plan.to_markdown("zh")


def test_language_validator_rejects_english_plan_in_chinese_mode(tmp_path: Path) -> None:
    loop = AgentLoop(
        challenge=Challenge(name="unit"),
        challenge_dir=tmp_path,
        llm=StaticLLMClient('{"action":"finish","status":"give_up","rationale":"done"}'),
        executor=FakeExecutor(),  # type: ignore[arg-type]
        language="zh",
    )
    action = SetPlanAction(
        action="set_plan",
        summary="Inspect files first",
        chosen_strategy="Use local analysis",
        steps=["Run file and strings"],
        alternatives=[],
    )

    assert loop._action_language_error(action) is not None


def test_language_validator_allows_commands_without_translating(tmp_path: Path) -> None:
    loop = AgentLoop(
        challenge=Challenge(name="unit"),
        challenge_dir=tmp_path,
        llm=StaticLLMClient('{"action":"finish","status":"give_up","rationale":"done"}'),
        executor=FakeExecutor(),  # type: ignore[arg-type]
        language="zh",
    )
    action = RunCommandAction(
        action="run_command",
        command="python3 solve.py && nc example.com 31337",
        rationale="运行解题脚本并连接远程服务。",
    )

    assert loop._action_language_error(action) is None
