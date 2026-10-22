from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import Language
from .schema import Challenge


WRITEUP_NAME = "writeup.md"
DEFAULT_SOLVE_NAME = "solve.py"
SCRIPT_CANDIDATE_NAMES = (
    "solve.py",
    "solve.sage",
    "solve.sage.py",
    "exploit.py",
    "solve.sh",
    "exploit.sh",
)


@dataclass
class SuccessArtifacts:
    writeup_path: Path
    solve_path: Path


def write_success_artifacts(
    *,
    challenge_dir: Path,
    run_dir: Path,
    challenge: Challenge,
    flag: str,
    language: Language,
) -> SuccessArtifacts:
    challenge_dir = challenge_dir.resolve()
    writeup_path = challenge_dir / WRITEUP_NAME
    solve_path = write_solve_artifact(challenge_dir=challenge_dir, run_dir=run_dir, flag=flag, language=language)
    writeup_path.write_text(
        build_writeup(
            challenge_dir=challenge_dir,
            run_dir=run_dir,
            challenge=challenge,
            flag=flag,
            solve_path=solve_path,
            language=language,
        ),
        encoding="utf-8",
    )
    return SuccessArtifacts(writeup_path=writeup_path, solve_path=solve_path)


def write_solve_artifact(
    *,
    challenge_dir: Path,
    run_dir: Path,
    flag: str,
    language: Language,
) -> Path:
    source = find_solution_script(run_dir, flag)
    if source is not None:
        target = challenge_dir / source.name
        text = source.read_text(encoding="utf-8", errors="replace")
        target.write_text(script_header(flag, language, source.suffix) + text, encoding="utf-8")
        return target

    target = challenge_dir / DEFAULT_SOLVE_NAME
    # A historical shell command may depend on files, paths or side effects that
    # are not exported. Do not silently replay it, or substitute a stale script.
    target.write_text(build_fallback_solve(flag=flag, language=language), encoding="utf-8")
    return target


def find_solution_script(run_dir: Path, flag: str | None = None) -> Path | None:
    team_success = _load_team_success(run_dir)
    if team_success is not None:
        # A team export must use the selected worker's published script, never
        # an unrelated original attachment that happens to have a script name.
        published = {entry["name"]: entry for entry in team_success["scripts"]}
        for name in SCRIPT_CANDIDATE_NAMES:
            if name not in published:
                continue
            entry = published[name]
            if entry.get("published_path") != f"work/{name}":
                raise ValueError("Invalid published team script path")
            path = run_dir / "work" / name
            if (run_dir / "work").is_symlink() or path.is_symlink() or not path.is_file():
                raise ValueError("Published team script is missing or redirected")
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("sha256"):
                raise ValueError("Published team script content changed")
            return path
        return None
    work_dir = run_dir / "work"
    if not work_dir.is_dir() or work_dir.is_symlink() or not flag:
        return None
    for command in successful_flag_commands(run_dir, flag):
        script = command_script(command, work_dir)
        if script is not None:
            return script
    return None


def command_script(command: str, work_dir: Path) -> Path | None:
    """Resolve one executed script, never a script merely mentioned in arguments.

    This deliberately supports a small subset of shell syntax, including the
    common ``cd /work && timeout ... python solve.py 2>&1 | tail -80`` wrapper.
    Ambiguous pipelines, inline programs and shell substitutions are not an
    independent script export; retain the result-only fallback for those.
    """
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    segments: list[tuple[list[str], str]] = []
    segment: list[str] = []
    for token in tokens:
        if token in {"&&", ";", "|"}:
            segments.append((segment, token))
            segment = []
        elif token in {"&", "||"}:
            return None
        else:
            segment.append(token)
    segments.append((segment, ""))
    cwd = work_dir
    scripts: list[Path] = []
    for args, separator in segments:
        if not args:
            return None
        # This redirection does not change the command's input or output files.
        if args[-3:] in (["2", ">&", "1"], ["1", ">&", "2"]):
            args = args[:-3]
        if not args or any(set(token) <= set(";&|<>") for token in args):
            return None
        if args[0] == "cd":
            if len(args) != 2 or separator != "&&":
                return None
            resolved = workspace_path(args[1], cwd, work_dir)
            if resolved is None or not resolved.is_dir():
                return None
            cwd = resolved
            continue
        if args[0] == "env":
            args = args[1:]
        while args and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*=.*", args[0]):
            args = args[1:]
        if args and Path(args[0]).name == "timeout":
            args = args[1:]
            if not args or not re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", args[0]):
                return None
            args = args[1:]
        if not args:
            return None
        executable = Path(args[0]).name
        if re.fullmatch(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?", executable):
            args = args[1:]
            while args and args[0] in {"-u", "-B", "-O", "-OO", "-E", "-s", "-S", "-I"}:
                args = args[1:]
        elif executable in {"sage", "bash", "sh"}:
            args = args[1:]
        elif executable in {"head", "tail", "echo", "printf", "pwd", "ls"}:
            continue
        elif Path(args[0]).suffix not in {".py", ".sage", ".sh"}:
            return None
        if not args or args[0].startswith("-"):
            return None
        script = workspace_path(args[0], cwd, work_dir)
        if script is None or not script.is_file() or script.suffix not in {".py", ".sage", ".sh"}:
            return None
        scripts.append(script)
    return scripts[0] if len(scripts) == 1 else None


def workspace_path(value: str, cwd: Path, work_dir: Path) -> Path | None:
    if any(char in value for char in "$`~\n"):
        return None
    path = Path(value)
    if path.is_absolute():
        if not path.is_relative_to("/work"):
            return None
        path = work_dir / path.relative_to("/work")
    else:
        path = cwd / path
    # Reject redirects outside the workspace, including symlinked parents.
    if any(part.is_symlink() for part in (path, *path.parents)):
        return None
    resolved = path.resolve()
    return resolved if resolved.is_relative_to(work_dir.resolve()) else None


def script_header(flag: str, language: Language, suffix: str) -> str:
    if suffix not in {".py", ".sage", ".sh"}:
        return ""
    if language == "zh":
        return (
            f"# 由 ai-ctfer 在解题成功后整理。\n"
            f"# 最终 flag: {flag}\n"
            "# 详细过程见 writeup.md。\n\n"
        )
    return (
        "# Organized by ai-ctfer after a successful solve.\n"
        f"# Final flag: {flag}\n"
        "# See writeup.md for the detailed process.\n\n"
    )


def build_fallback_solve(*, flag: str, language: Language) -> str:
    if language == "zh":
        intro = (
            "#!/usr/bin/env python3\n"
            "# 由 ai-ctfer 在解题成功后生成。\n"
            f"# 最终 flag: {flag}\n"
            "# 未能依据成功命令确定独立解题脚本；此文件仅保存最终结果。\n"
            "# 打印该 flag 不代表复现了解题过程。详细过程见 writeup.md。\n"
        )
    else:
        intro = (
            "#!/usr/bin/env python3\n"
            "# Generated by ai-ctfer after a successful solve.\n"
            f"# Final flag: {flag}\n"
            "# No standalone script could be identified from successful command evidence.\n"
            "# This file preserves the final result; printing it is not a reproduction.\n"
            "# See writeup.md for the detailed process.\n"
        )

    return (
        intro
        + "\n"
        + f"FLAG = {flag!r}\n\n"
        + "def main() -> None:\n"
        + "    print(FLAG)\n\n"
        + "if __name__ == '__main__':\n"
        + "    main()\n"
    )


def build_writeup(
    *,
    challenge_dir: Path,
    run_dir: Path,
    challenge: Challenge,
    flag: str,
    solve_path: Path,
    language: Language,
) -> str:
    trace_events = load_trace_events(run_dir)
    plan = read_text(run_dir / "plan.md")
    summary = read_text(run_dir / "summary.md")
    candidate_log = read_text(run_dir / "flag_candidates.jsonl")
    run_duration = summarize_run_duration(trace_events, language)
    commands = summarize_commands(trace_events, language)
    candidate_summary = summarize_candidates(candidate_log)
    failed_attempts = summarize_failed_attempts(trace_events, candidate_log, language)
    team_summary = summarize_team_success(run_dir, language)
    result_only = find_solution_script(run_dir, flag) is None

    if language == "zh":
        return "\n".join(
            [
                f"# {challenge.display_name} Writeup",
                "",
                "## 结果",
                "",
                f"- Flag: `{flag}`",
                f"- 类别：`{challenge.category.value}`",
                f"- 解题脚本：`{solve_path.name}`",
                "- 复现状态：仅保存最终 flag，未确定有成功执行依据的独立脚本。" if result_only else "",
                f"- 耗时：{run_duration}",
                "",
                "## 题目信息",
                "",
                code_block(challenge.description or "（无 description）", "text"),
                "",
                "## 解题计划",
                "",
                plan or "（没有保存计划）",
                "",
                "## 关键尝试与结果",
                "",
                commands or "（没有可汇总的命令记录）",
                "",
                "## Flag 候选与校验",
                "",
                candidate_summary or "（没有候选日志）",
                "",
                team_summary,
                "",
                "## 运行摘要",
                "",
                summary or "（没有 summary）",
                "",
                "## 失败尝试简记",
                "",
                failed_attempts or "（没有明显失败尝试）",
                "",
            ]
        )

    return "\n".join(
        [
            f"# {challenge.display_name} Writeup",
            "",
            "## Result",
            "",
            f"- Flag: `{flag}`",
            f"- Category: `{challenge.category.value}`",
            f"- Solve script: `{solve_path.name}`",
            "- Reproduction: result only; no standalone script identified from successful execution evidence." if result_only else "",
            f"- Elapsed: {run_duration}",
            "",
            "## Challenge Information",
            "",
            code_block(challenge.description or "(no description)", "text"),
            "",
            "## Solve Plan",
            "",
            plan or "(no saved plan)",
            "",
            "## Key Attempts And Results",
            "",
            commands or "(no command records to summarize)",
            "",
            "## Flag Candidates And Validation",
            "",
            candidate_summary or "(no candidate log)",
            "",
            team_summary,
            "",
            "## Run Summary",
            "",
            summary or "(no summary)",
            "",
            "## Brief Failed Attempts",
            "",
            failed_attempts or "(no obvious failed attempts)",
            "",
        ]
    )


def _load_team_success(run_dir: Path) -> dict | None:
    path = run_dir / "team_success.json"
    if path.is_symlink():
        raise ValueError("Team success record cannot be a symlink")
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or payload.get("schema_version") != 1
            or not isinstance(payload.get("worker_result"), dict)
            or not isinstance(payload.get("verification"), dict)
            or not isinstance(payload.get("scripts"), list)):
        raise ValueError("Invalid team success record")
    return payload


def summarize_team_success(run_dir: Path, language: Language) -> str:
    payload = _load_team_success(run_dir)
    if payload is None:
        return ""
    worker = payload["worker_result"]
    verification = payload["verification"]
    zh = language == "zh"
    lines = [
        "## 多 Agent 来源与独立检查" if zh else "## Team Provenance and Independent Checks",
        "",
        f"- Solver: task={worker.get('task_id')}, run={worker.get('run_id')}, path={payload.get('worker_run_dir')}",
        f"- Verifier: task={verification.get('task_id')}, run={verification.get('run_id')}, path={payload.get('verifier_run_dir')}",
        f"- {'结论' if zh else 'Verdict'}: {verification.get('verdict')}",
        f"- {'原始报告' if zh else 'Saved reports'}: `{run_dir / 'team_success.json'}`",
        "",
        str(verification.get("summary", "")),
        "",
    ]
    for check in verification.get("checks", []):
        lines.append(f"- {check.get('result')}: {check.get('method')} (call={check.get('call_id')})")
        for ref in check.get("evidence", []):
            lines.append(
                f"  - run={ref.get('run_id')}, call={ref.get('call_id')}, artifact={ref.get('artifact_id') or '(none)'}"
            )
            if ref.get("quote"):
                lines.append(f"    {'证据摘录' if zh else 'Evidence excerpt'}: {shorten(str(ref['quote']), 1000)}")
    lines.append("")
    if payload.get("reproduction_status") == "no_reproduction_script":
        lines.append(
            "未选出独立解题脚本；生成的 solve.py 仅保存最终 flag，打印该值不代表复现了解题过程。"
            if zh else
            "No standalone solve script was selected. The generated solve.py preserves the final flag; printing it is not a reproduction."
        )
    for script in payload["scripts"]:
        lines.append(
            f"- {script.get('source_path')} → {script.get('published_path')}, SHA-256: {script.get('sha256')}"
        )
    for ref in payload.get("evidence_artifacts", []):
        lines.append(
            f"- {'证据' if zh else 'Evidence'}: {ref.get('source_path')}, SHA-256: {ref.get('artifact', {}).get('sha256')}"
        )
    lines.extend([
        "",
        "验证范围以上述实际检查为准；平台接受状态只有在对应证据明确记录时才能确认。"
        if zh else
        "Verification is limited to the recorded checks; competition acceptance requires corresponding evidence.",
    ])
    return "\n".join(lines)


def summarize_run_duration(events: list[dict[str, object]], language: Language) -> str:
    timestamps = [
        parsed
        for event in events
        if (parsed := parse_timestamp(event.get("ts"))) is not None
    ]
    if len(timestamps) < 2:
        return "未知" if language == "zh" else "unknown"

    start = timestamps[0]
    end = None
    for event in reversed(events):
        if event.get("event") == "success":
            end = parse_timestamp(event.get("ts"))
            if end is not None:
                break
    if end is None:
        end = timestamps[-1]

    elapsed = max(0, int(round((end - start).total_seconds())))
    return format_duration(elapsed, language)


def parse_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def format_duration(total_seconds: int, language: Language) -> str:
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if language == "zh":
        parts = []
        if hours:
            parts.append(f"{hours} 小时")
        if minutes:
            parts.append(f"{minutes} 分钟")
        if seconds or not parts:
            parts.append(f"{seconds} 秒")
        return " ".join(parts)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def successful_flag_commands(run_dir: Path, flag: str) -> Iterator[str]:
    """Commands whose successful recorded output contains the accepted flag."""
    if not flag:
        return
    for event in reversed(load_trace_events(run_dir)):
        if event.get("event") not in {"command_result", "planning_command_result"}:
            continue
        result = event.get("result")
        if not isinstance(result, dict) or result.get("exit_code") != 0 or result.get("timed_out"):
            continue
        output = f"{result.get('stdout', '')}\n{result.get('stderr', '')}"
        # Shell wrappers sometimes hide the interpreter's failure with a final
        # successful echo. Honor the explicit status when one was recorded.
        statuses = re.findall(r"(?m)^EXIT:(\d+)\s*$", output)
        if any(int(status) != 0 for status in statuses):
            continue
        if flag in output:
            action = event.get("action") if isinstance(event.get("action"), dict) else {}
            command = action.get("command") or result.get("command")
            if isinstance(command, str) and command.strip() and flag not in command:
                yield command


def find_reproduction_command(run_dir: Path, flag: str) -> str | None:
    return next(successful_flag_commands(run_dir, flag), None)


def summarize_commands(events: list[dict[str, object]], language: Language, max_items: int = 30) -> str:
    lines: list[str] = []
    for event in events:
        if event.get("event") not in {"command_result", "planning_command_result"}:
            continue
        action = event.get("action") if isinstance(event.get("action"), dict) else {}
        result = event.get("result") if isinstance(event.get("result"), dict) else {}
        command = str(action.get("command") or result.get("command") or "")
        rationale = str(action.get("rationale") or "")
        stdout = str(result.get("stdout") or "").strip()
        stderr = str(result.get("stderr") or "").strip()
        exit_code = result.get("exit_code")
        if language == "zh":
            lines.append(f"- 意图：{rationale or '（无）'}")
            lines.append(f"  - 命令：`{shorten(command, 220)}`")
            lines.append(f"  - 结果：exit={exit_code}")
        else:
            lines.append(f"- Intent: {rationale or '(none)'}")
            lines.append(f"  - Command: `{shorten(command, 220)}`")
            lines.append(f"  - Result: exit={exit_code}")
        excerpt = shorten(stdout or stderr, 500)
        if excerpt:
            label = "输出摘录" if language == "zh" else "Output excerpt"
            lines.append(f"  - {label}: `{escape_backticks(excerpt)}`")
        if len([line for line in lines if line.startswith("- ")]) >= max_items:
            break
    return "\n".join(lines)


def summarize_candidates(candidate_log: str) -> str:
    if not candidate_log.strip():
        return ""
    lines: list[str] = []
    for raw in candidate_log.splitlines()[-20:]:
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue
        candidate = record.get("candidate") or {}
        if not isinstance(candidate, dict):
            continue
        value = candidate.get("value")
        status = candidate.get("status")
        confidence = candidate.get("confidence")
        source = candidate.get("source")
        event = record.get("event")
        lines.append(f"- `{value}` event={event} status={status} confidence={confidence} source={source}")
    return "\n".join(lines)


def summarize_failed_attempts(
    events: list[dict[str, object]],
    candidate_log: str,
    language: Language,
    max_items: int = 10,
) -> str:
    items: list[str] = []
    for event in events:
        if event.get("event") not in {"command_result", "planning_command_result", "command_skipped"}:
            continue
        action = event.get("action") if isinstance(event.get("action"), dict) else {}
        result = event.get("result") if isinstance(event.get("result"), dict) else {}
        command = str(action.get("command") or result.get("command") or event.get("command") or "")
        rationale = str(action.get("rationale") or event.get("rationale") or "")
        reason = failed_event_reason(event, result, language)
        if not reason:
            continue
        if language == "zh":
            items.append(f"- {reason}：{rationale or shorten(command, 160)}")
        else:
            items.append(f"- {reason}: {rationale or shorten(command, 160)}")
        if len(items) >= max_items:
            break

    for raw in candidate_log.splitlines():
        if len(items) >= max_items:
            break
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if record.get("event") != "candidate_rejected":
            continue
        candidate = record.get("candidate") or {}
        if not isinstance(candidate, dict):
            continue
        value = candidate.get("value")
        reasons = candidate.get("reasons") or []
        reason = str(reasons[-1]) if reasons else "candidate rejected"
        if language == "zh":
            items.append(f"- 拒绝候选 `{value}`：{shorten(reason, 220)}")
        else:
            items.append(f"- Rejected candidate `{value}`: {shorten(reason, 220)}")

    return "\n".join(items)


def failed_event_reason(event: dict[str, object], result: dict[str, object], language: Language) -> str | None:
    zh = language == "zh"
    if event.get("event") == "command_skipped":
        return "跳过重复命令" if zh else "skipped repeated command"
    if result.get("timed_out"):
        return "命令超时" if zh else "command timed out"
    exit_code = result.get("exit_code")
    if isinstance(exit_code, int) and exit_code != 0:
        return f"命令退出码 {exit_code}" if zh else f"command exited with {exit_code}"
    output = f"{result.get('stdout', '')}\n{result.get('stderr', '')}".lower()
    if re.search(r"\b(?:http/\S+\s+)?404\b", output) or "not found" in output:
        return "目标路径不存在或返回 404" if zh else "target path missing or returned 404"
    if "missing" in output or "warning" in output:
        return "输出提示缺少信息" if zh else "output indicated missing information"
    if "connection refused" in output or "failed to connect" in output:
        return "连接失败" if zh else "connection failed"
    return None


def load_trace_events(run_dir: Path) -> list[dict[str, object]]:
    path = run_dir / "trace.jsonl"
    if not path.exists():
        return []
    events: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict):
            events.append(raw)
    return events


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").strip()


def code_block(text: str, language: str = "") -> str:
    return f"```{language}\n{text.strip()}\n```"


def truncate_markdown(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars // 2].rstrip() + "\n\n...[truncated]...\n\n" + text[-max_chars // 2 :].lstrip()


def shorten(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return escape_backticks(text)
    return escape_backticks(text[: max_chars - 3].rstrip() + "...")


def escape_backticks(text: str) -> str:
    return text.replace("`", "'")
